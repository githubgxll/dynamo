// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime bindings for libjpeg-turbo's TurboJPEG decode API.
//!
//! The shared library is loaded with `dlopen` instead of linked at build time so
//! Dynamo keeps working in images that do not install libturbojpeg. JPEG inputs
//! use this fast path by default and fall back to the pure-Rust `image` decoder
//! when the library is unavailable.

#![allow(unsafe_code)]

use std::{
    os::raw::{c_int, c_uchar, c_ulong, c_void},
    ptr::NonNull,
    sync::OnceLock,
};

use anyhow::{Result, bail};
use dynamo_runtime::error::{DynamoError, ErrorType};
use libloading::{Library, Symbol};

type TjHandle = *mut c_void;
const TJCS_GRAY: c_int = 2;
const TJCS_CMYK: c_int = 3;
const TJCS_YCCK: c_int = 4;
const TJPF_RGB: c_int = 0;
const TJPF_GRAY: c_int = 6;
const TJFLAG_LIMITSCANS: c_int = 32_768;

type TjInitDecompress = unsafe extern "C" fn() -> TjHandle;
type TjDecompressHeader3 = unsafe extern "C" fn(
    TjHandle,
    *const c_uchar,
    c_ulong,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
) -> c_int;
type TjDecompress2 = unsafe extern "C" fn(
    TjHandle,
    *const c_uchar,
    c_ulong,
    *mut c_uchar,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;
type TjDestroy = unsafe extern "C" fn(TjHandle) -> c_int;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TjScalingFactor {
    num: c_int,
    denom: c_int,
}
type TjGetScalingFactors = unsafe extern "C" fn(*mut c_int) -> *const TjScalingFactor;

struct TurboJpeg {
    _lib: Library,
    init: TjInitDecompress,
    header: TjDecompressHeader3,
    decompress: TjDecompress2,
    destroy: TjDestroy,
    scaling_factors: Option<TjGetScalingFactors>,
}

struct TurboJpegHandle<'a> {
    api: &'a TurboJpeg,
    handle: NonNull<c_void>,
}

impl<'a> TurboJpegHandle<'a> {
    fn new(api: &'a TurboJpeg) -> Option<Self> {
        // SAFETY: `init` is the resolved tjInitDecompress symbol.
        let handle = NonNull::new(unsafe { (api.init)() })?;
        Some(Self { api, handle })
    }

    fn as_ptr(&self) -> TjHandle {
        self.handle.as_ptr()
    }
}

impl Drop for TurboJpegHandle<'_> {
    fn drop(&mut self) {
        // SAFETY: This guard uniquely owns the non-null handle, and borrowing
        // `api` keeps the library and tjDestroy symbol alive through this call.
        unsafe {
            (self.api.destroy)(self.handle.as_ptr());
        }
    }
}

#[derive(Debug)]
pub(crate) struct DecodedJpeg {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) channels: usize,
    pub(crate) data: Vec<u8>,
}

fn load_turbojpeg() -> Option<TurboJpeg> {
    const CANDIDATES: &[&str] = &[
        "libturbojpeg.so.0",
        "libturbojpeg.so",
        "libturbojpeg.0.dylib",
        "libturbojpeg.dylib",
    ];

    // SAFETY: Load the documented TurboJPEG shared library by soname and only
    // resolve the four symbols below.
    let lib = CANDIDATES
        .iter()
        .find_map(|name| unsafe { Library::new(name) }.ok())?;

    // SAFETY: The symbol signatures match the TurboJPEG C API. We copy bare
    // function pointers while keeping `lib` alive in TurboJpeg.
    let (init, header, decompress, destroy, scaling_factors) = unsafe {
        let init: Symbol<TjInitDecompress> = lib.get(b"tjInitDecompress\0").ok()?;
        let header: Symbol<TjDecompressHeader3> = lib.get(b"tjDecompressHeader3\0").ok()?;
        let decompress: Symbol<TjDecompress2> = lib.get(b"tjDecompress2\0").ok()?;
        let destroy: Symbol<TjDestroy> = lib.get(b"tjDestroy\0").ok()?;
        let scaling_factors = lib
            .get::<TjGetScalingFactors>(b"tjGetScalingFactors\0")
            .ok()
            .map(|sym| *sym);
        (*init, *header, *decompress, *destroy, scaling_factors)
    };

    Some(TurboJpeg {
        _lib: lib,
        init,
        header,
        decompress,
        destroy,
        scaling_factors,
    })
}

fn turbojpeg() -> Option<&'static TurboJpeg> {
    static TJ: OnceLock<Option<TurboJpeg>> = OnceLock::new();
    TJ.get_or_init(load_turbojpeg).as_ref()
}

pub(crate) fn available() -> bool {
    turbojpeg().is_some()
}

pub(crate) fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

/// The buffer is within the configured limits, so failing to reserve it is a host
/// fault (memory pressure), not bad client input; keep it a 500.
fn reserve_error(nbytes: usize, error: std::collections::TryReserveError) -> anyhow::Error {
    DynamoError::builder()
        .error_type(ErrorType::Internal)
        .message(format!(
            "Image allocation {nbytes} bytes could not be reserved: {error:?}"
        ))
        .build()
        .into()
}

fn tj_scaled(dim: u32, factor: TjScalingFactor) -> Option<u32> {
    if factor.num <= 0 || factor.denom <= 0 {
        return None;
    }
    let num = u64::from(factor.num as u32);
    let denom = u64::from(factor.denom as u32);
    let scaled = u64::from(dim)
        .checked_mul(num)?
        .checked_add(denom - 1)?
        / denom;
    u32::try_from(scaled).ok().filter(|&v| v > 0)
}

/// Choose the smallest supported TurboJPEG IDCT scaling factor whose scaled
/// long edge is still at least `min_long_edge`.
fn pick_scaled_dims(
    width: u32,
    height: u32,
    min_long_edge: u32,
    factors: &[TjScalingFactor],
) -> Option<(u32, u32)> {
    if min_long_edge == 0 || width.max(height) <= min_long_edge {
        return None;
    }
    factors
        .iter()
        .copied()
        .filter(|f| f.num > 0 && f.denom > 0 && f.num < f.denom)
        .filter_map(|f| {
            let sw = tj_scaled(width, f)?;
            let sh = tj_scaled(height, f)?;
            (sw.max(sh) >= min_long_edge).then_some((sw, sh))
        })
        .min_by_key(|&(sw, sh)| u64::from(sw) * u64::from(sh))
}

/// Decode JPEG bytes to HWC UINT8 using libjpeg-turbo defaults.
///
/// Returns `Ok(None)` for non-JPEG inputs, missing libturbojpeg, or decoder
/// failures that the caller should pass to the standard `image` fallback.
/// Configured resource limits return `Err` because falling back should not
/// bypass them.
pub(crate) fn decode_jpeg(
    bytes: &[u8],
    max_width: Option<u32>,
    max_height: Option<u32>,
    max_alloc: Option<u64>,
) -> Result<Option<DecodedJpeg>> {
    decode_jpeg_scaled(bytes, None, max_width, max_height, max_alloc)
}

/// Decode JPEG bytes to HWC UINT8, optionally using libjpeg-turbo IDCT scaling
/// so the decoded long edge stays at least `min_long_edge` (preserving detail
/// for a final high-quality downscale while avoiding full-resolution decode).
pub(crate) fn decode_jpeg_scaled(
    bytes: &[u8],
    min_long_edge: Option<u32>,
    max_width: Option<u32>,
    max_height: Option<u32>,
    max_alloc: Option<u64>,
) -> Result<Option<DecodedJpeg>> {
    if !is_jpeg(bytes) {
        return Ok(None);
    }
    let Some(tj) = turbojpeg() else {
        return Ok(None);
    };

    // SAFETY:
    // - TurboJpegHandle owns the non-null handle and destroys it on every exit.
    // - `bytes` is a valid immutable input buffer for the duration of each C call.
    // - `buf` reserves out_width * out_height * channels after checked arithmetic
    //   and configured limits; a successful decode initializes that full layout.
    unsafe {
        let Some(handle) = TurboJpegHandle::new(tj) else {
            return Ok(None);
        };

        let (mut w, mut h, mut subsamp, mut colorspace) = (0_i32, 0_i32, 0_i32, 0_i32);
        let hdr = (tj.header)(
            handle.as_ptr(),
            bytes.as_ptr(),
            bytes.len() as c_ulong,
            &mut w,
            &mut h,
            &mut subsamp,
            &mut colorspace,
        );
        if hdr != 0 || w <= 0 || h <= 0 {
            return Ok(None);
        }
        // TurboJPEG cannot convert CMYK/YCCK JPEGs directly to TJPF_RGB.
        // Decline before allocating the RGB output so ImageReader handles them.
        if matches!(colorspace, TJCS_CMYK | TJCS_YCCK) {
            return Ok(None);
        }

        let (width, height) = (w as u32, h as u32);
        if max_width.is_some_and(|limit| width > limit)
            || max_height.is_some_and(|limit| height > limit)
        {
            bail!("Image dimensions exceed configured limits: {width}x{height}");
        }

        let (out_width, out_height) = min_long_edge
            .and_then(|min_edge| {
                let get_factors = tj.scaling_factors?;
                let mut count = 0_i32;
                let ptr = get_factors(&mut count);
                if ptr.is_null() || count <= 0 {
                    return None;
                }
                let factors = std::slice::from_raw_parts(ptr, count as usize);
                pick_scaled_dims(width, height, min_edge, factors)
            })
            .unwrap_or((width, height));

        let (pixel_format, channels) = if colorspace == TJCS_GRAY {
            (TJPF_GRAY, 1_usize)
        } else {
            (TJPF_RGB, 3_usize)
        };
        let nbytes = match u64::from(out_width)
            .checked_mul(u64::from(out_height))
            .and_then(|p| p.checked_mul(channels as u64))
        {
            Some(n) => n,
            None => {
                bail!("Image allocation size overflow for dimensions: {out_width}x{out_height}");
            }
        };
        if let Some(limit) = max_alloc
            && nbytes > limit
        {
            bail!("Image allocation {nbytes} bytes exceeds configured limit {limit} bytes");
        }

        let nbytes = match usize::try_from(nbytes) {
            Ok(n) => n,
            Err(_) => {
                bail!("Image allocation size does not fit in usize: {nbytes} bytes");
            }
        };
        let mut buf = Vec::new();
        if let Err(err) = buf.try_reserve_exact(nbytes) {
            return Err(reserve_error(nbytes, err));
        }
        let rc = (tj.decompress)(
            handle.as_ptr(),
            bytes.as_ptr(),
            bytes.len() as c_ulong,
            buf.as_mut_ptr(),
            out_width as c_int,
            0,
            out_height as c_int,
            pixel_format,
            TJFLAG_LIMITSCANS,
        );
        if rc != 0 {
            return Ok(None);
        }
        buf.set_len(nbytes);

        Ok(Some(DecodedJpeg {
            width: out_width,
            height: out_height,
            channels,
            data: buf,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_failure_is_internal() {
        let err = Vec::<u8>::new()
            .try_reserve_exact(usize::MAX)
            .expect_err("reserving usize::MAX bytes must fail");
        let error = reserve_error(usize::MAX, err);
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("reserve failure is classified");
        assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
    }

    #[test]
    fn pick_scaled_dims_selects_smallest_factor_meeting_min_edge() {
        let factors = [
            TjScalingFactor { num: 2, denom: 1 },
            TjScalingFactor { num: 1, denom: 1 },
            TjScalingFactor { num: 7, denom: 8 },
            TjScalingFactor { num: 3, denom: 4 },
            TjScalingFactor { num: 5, denom: 8 },
            TjScalingFactor { num: 1, denom: 2 },
            TjScalingFactor { num: 3, denom: 8 },
            TjScalingFactor { num: 1, denom: 4 },
            TjScalingFactor { num: 1, denom: 8 },
        ];
        assert_eq!(
            pick_scaled_dims(8192, 4096, 2048, &factors),
            Some((2048, 1024))
        );
        assert_eq!(
            pick_scaled_dims(2048, 8192, 2048, &factors),
            Some((512, 2048))
        );
        assert_eq!(
            pick_scaled_dims(4096, 2048, 2048, &factors),
            Some((2048, 1024))
        );
        assert_eq!(
            pick_scaled_dims(3000, 2000, 2048, &factors),
            Some((2250, 1500))
        );
        assert_eq!(pick_scaled_dims(2048, 1024, 2048, &factors), None);
        assert_eq!(pick_scaled_dims(1024, 768, 2048, &factors), None);
    }
}
