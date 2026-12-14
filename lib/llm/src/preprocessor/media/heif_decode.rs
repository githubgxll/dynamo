// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime bindings for libheif's HEIC/HEIF decode API.
//!
//! The shared library is loaded with `dlopen` (`libloading`) instead of linked
//! at build time so Dynamo compiles and passes offline tests on hosts without
//! `libheif-dev`, while runtime images shipping `libheif1` +
//! `libheif-plugin-libde265` decode HEIC/HEIF reference images natively.

#![allow(unsafe_code)]

use std::{
    ffi::CStr,
    marker::PhantomData,
    os::raw::{c_char, c_int, c_void},
    ptr::{self, NonNull},
    sync::OnceLock,
};

use libloading::{Library, Symbol};

const HEIF_ERROR_OK: c_int = 0;
const HEIF_COMPRESSION_HEVC: c_int = 1;
const HEIF_COLORSPACE_RGB: c_int = 1;
const HEIF_CHROMA_INTERLEAVED_RGB: c_int = 10;
const HEIF_CHANNEL_INTERLEAVED: c_int = 10;
const DEFAULT_DECODE_THREADS: c_int = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct HeifError {
    code: c_int,
    subcode: c_int,
    message: *const c_char,
}

impl HeifError {
    fn into_result(self) -> Result<(), String> {
        if self.code == HEIF_ERROR_OK {
            return Ok(());
        }
        let msg = if self.message.is_null() {
            "unknown libheif error".to_owned()
        } else {
            // SAFETY: libheif error messages are static NUL-terminated strings.
            unsafe { CStr::from_ptr(self.message) }
                .to_string_lossy()
                .into_owned()
        };
        Err(format!("libheif error ({}/{}): {msg}", self.code, self.subcode))
    }
}

type HeifContextAlloc = unsafe extern "C" fn() -> *mut c_void;
type HeifContextFree = unsafe extern "C" fn(*mut c_void);
type HeifContextSetMaxSize = unsafe extern "C" fn(*mut c_void, c_int);
type HeifContextSetMaxThreads = unsafe extern "C" fn(*mut c_void, c_int);
type HeifContextReadMemoryNoCopy =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, *const c_void) -> HeifError;
type HeifContextGetPrimaryHandle =
    unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> HeifError;
type HeifImageHandleRelease = unsafe extern "C" fn(*const c_void);
type HeifImageHandleGetDim = unsafe extern "C" fn(*const c_void) -> c_int;
type HeifDecodeImage = unsafe extern "C" fn(
    *const c_void,
    *mut *mut c_void,
    c_int,
    c_int,
    *const c_void,
) -> HeifError;
type HeifImageRelease = unsafe extern "C" fn(*const c_void);
type HeifImageGetPlaneReadonly =
    unsafe extern "C" fn(*const c_void, c_int, *mut c_int) -> *const u8;
type HeifImageGetDim = unsafe extern "C" fn(*const c_void, c_int) -> c_int;
type HeifHaveDecoderForFormat = unsafe extern "C" fn(c_int) -> c_int;

struct LibHeif {
    _lib: Library,
    context_alloc: HeifContextAlloc,
    context_free: HeifContextFree,
    set_max_size: Option<HeifContextSetMaxSize>,
    set_max_threads: Option<HeifContextSetMaxThreads>,
    read_memory_no_copy: HeifContextReadMemoryNoCopy,
    get_primary_handle: HeifContextGetPrimaryHandle,
    handle_release: HeifImageHandleRelease,
    handle_get_width: HeifImageHandleGetDim,
    handle_get_height: HeifImageHandleGetDim,
    decode_image: HeifDecodeImage,
    image_release: HeifImageRelease,
    image_get_plane_readonly: HeifImageGetPlaneReadonly,
    image_get_width: HeifImageGetDim,
    image_get_height: HeifImageGetDim,
    have_decoder: Option<HeifHaveDecoderForFormat>,
}

struct ContextGuard<'a> {
    api: &'a LibHeif,
    ptr: NonNull<c_void>,
    _borrowed: PhantomData<&'a [u8]>,
}

impl<'a> ContextGuard<'a> {
    fn new(api: &'a LibHeif) -> Result<Self, HeifDecodeError> {
        // SAFETY: `context_alloc` is the resolved `heif_context_alloc` symbol.
        let ptr = NonNull::new(unsafe { (api.context_alloc)() })
            .ok_or_else(|| HeifDecodeError::Decode("heif_context_alloc failed".into()))?;
        Ok(Self {
            api,
            ptr,
            _borrowed: PhantomData,
        })
    }
}

impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `ptr` is uniquely owned and `api` keeps the shared library loaded.
        unsafe {
            (self.api.context_free)(self.ptr.as_ptr());
        }
    }
}

struct HandleGuard<'a> {
    api: &'a LibHeif,
    ptr: NonNull<c_void>,
}

impl Drop for HandleGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `ptr` is uniquely owned and `api` keeps the shared library loaded.
        unsafe {
            (self.api.handle_release)(self.ptr.as_ptr());
        }
    }
}

struct ImageGuard<'a> {
    api: &'a LibHeif,
    ptr: NonNull<c_void>,
}

impl Drop for ImageGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `ptr` is uniquely owned and `api` keeps the shared library loaded.
        unsafe {
            (self.api.image_release)(self.ptr.as_ptr());
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum HeifDecodeError {
    Unavailable,
    LimitExceeded(String),
    Decode(String),
}

#[derive(Debug)]
pub(crate) struct DecodedHeif {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) rgb: Vec<u8>,
}

fn load_libheif() -> Option<LibHeif> {
    const CANDIDATES: &[&str] = &[
        "libheif.so.1",
        "libheif.so",
        "libheif.1.dylib",
        "libheif.dylib",
    ];
    // SAFETY: Load libheif by documented soname and resolve its stable C API symbols.
    let lib = CANDIDATES
        .iter()
        .find_map(|name| unsafe { Library::new(name) }.ok())?;

    unsafe {
        let context_alloc: Symbol<HeifContextAlloc> = lib.get(b"heif_context_alloc\0").ok()?;
        let context_free: Symbol<HeifContextFree> = lib.get(b"heif_context_free\0").ok()?;
        let set_max_size = lib
            .get::<HeifContextSetMaxSize>(b"heif_context_set_maximum_image_size_limit\0")
            .ok()
            .map(|s| *s);
        let set_max_threads = lib
            .get::<HeifContextSetMaxThreads>(b"heif_context_set_max_decoding_threads\0")
            .ok()
            .map(|s| *s);
        let read_memory_no_copy: Symbol<HeifContextReadMemoryNoCopy> = lib
            .get(b"heif_context_read_from_memory_without_copy\0")
            .ok()?;
        let get_primary_handle: Symbol<HeifContextGetPrimaryHandle> =
            lib.get(b"heif_context_get_primary_image_handle\0").ok()?;
        let handle_release: Symbol<HeifImageHandleRelease> =
            lib.get(b"heif_image_handle_release\0").ok()?;
        let handle_get_width: Symbol<HeifImageHandleGetDim> =
            lib.get(b"heif_image_handle_get_width\0").ok()?;
        let handle_get_height: Symbol<HeifImageHandleGetDim> =
            lib.get(b"heif_image_handle_get_height\0").ok()?;
        let decode_image: Symbol<HeifDecodeImage> = lib.get(b"heif_decode_image\0").ok()?;
        let image_release: Symbol<HeifImageRelease> = lib.get(b"heif_image_release\0").ok()?;
        let image_get_plane_readonly: Symbol<HeifImageGetPlaneReadonly> =
            lib.get(b"heif_image_get_plane_readonly\0").ok()?;
        let image_get_width: Symbol<HeifImageGetDim> = lib.get(b"heif_image_get_width\0").ok()?;
        let image_get_height: Symbol<HeifImageGetDim> = lib.get(b"heif_image_get_height\0").ok()?;
        let have_decoder = lib
            .get::<HeifHaveDecoderForFormat>(b"heif_have_decoder_for_format\0")
            .ok()
            .map(|s| *s);

        let api = LibHeif {
            context_alloc: *context_alloc,
            context_free: *context_free,
            set_max_size,
            set_max_threads,
            read_memory_no_copy: *read_memory_no_copy,
            get_primary_handle: *get_primary_handle,
            handle_release: *handle_release,
            handle_get_width: *handle_get_width,
            handle_get_height: *handle_get_height,
            decode_image: *decode_image,
            image_release: *image_release,
            image_get_plane_readonly: *image_get_plane_readonly,
            image_get_width: *image_get_width,
            image_get_height: *image_get_height,
            have_decoder,
            _lib: lib,
        };
        if let Some(check) = api.have_decoder {
            if check(HEIF_COMPRESSION_HEVC) == 0 {
                tracing::warn!(
                    "libheif loaded without an HEVC decoder plugin (install libheif-plugin-libde265)"
                );
                return None;
            }
        }
        Some(api)
    }
}

fn libheif() -> Option<&'static LibHeif> {
    static HEIF: OnceLock<Option<LibHeif>> = OnceLock::new();
    HEIF.get_or_init(load_libheif).as_ref()
}

pub(crate) fn available() -> bool {
    libheif().is_some()
}

fn is_heif_brand(brand: &[u8]) -> bool {
    matches!(
        brand,
        b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs"
    )
}

/// Detect static HEIC/HEIF ISO-BMFF containers via their `ftyp` box without decoding.
pub(crate) fn is_heif_container(bytes: &[u8]) -> bool {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let major = &bytes[8..12];
    if is_heif_brand(major) {
        return true;
    }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let end = if box_size >= 16 {
        box_size.min(bytes.len()).min(128)
    } else {
        bytes.len().min(64)
    };
    let mut has_heif_compat = false;
    let mut has_avif_compat = false;
    let mut off = 16;
    while off + 4 <= end {
        let brand = &bytes[off..off + 4];
        if is_heif_brand(brand) {
            has_heif_compat = true;
        } else if matches!(brand, b"avif" | b"avis") {
            has_avif_compat = true;
        }
        off += 4;
    }
    if has_heif_compat {
        return true;
    }
    // Generic `mif1` HEIF container (exclude pure AVIF-only `mif1` containers).
    major == b"mif1" && !has_avif_compat
}

/// Return the canonical MIME type (`image/heic` or `image/heif`) for an ISO-BMFF HEIF input.
pub(crate) fn heif_mime(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && matches!(&bytes[8..12], b"heic" | b"heix" | b"hevc" | b"hevx") {
        "image/heic"
    } else {
        "image/heif"
    }
}

fn open_primary<'a>(
    api: &'a LibHeif,
    bytes: &'a [u8],
    max_side: u32,
) -> Result<(ContextGuard<'a>, HandleGuard<'a>), HeifDecodeError> {
    let ctx = ContextGuard::new(api)?;
    unsafe {
        if let Some(set_max) = api.set_max_size {
            set_max(ctx.ptr.as_ptr(), max_side as c_int);
        }
        if let Some(set_threads) = api.set_max_threads {
            set_threads(ctx.ptr.as_ptr(), DEFAULT_DECODE_THREADS);
        }
        (api.read_memory_no_copy)(
            ctx.ptr.as_ptr(),
            bytes.as_ptr().cast::<c_void>(),
            bytes.len(),
            ptr::null(),
        )
        .into_result()
        .map_err(HeifDecodeError::Decode)?;
        let mut handle_ptr: *mut c_void = ptr::null_mut();
        (api.get_primary_handle)(ctx.ptr.as_ptr(), &mut handle_ptr)
            .into_result()
            .map_err(HeifDecodeError::Decode)?;
        let handle = NonNull::new(handle_ptr)
            .ok_or_else(|| HeifDecodeError::Decode("null primary image handle".into()))?;
        Ok((ctx, HandleGuard { api, ptr: handle }))
    }
}

/// Probe display dimensions (already reflecting `irot`/`imir` container transforms)
/// without decoding pixel planes.
pub(crate) fn probe_dimensions(
    bytes: &[u8],
    max_side: u32,
) -> Result<(u32, u32), HeifDecodeError> {
    let api = libheif().ok_or(HeifDecodeError::Unavailable)?;
    let (_ctx, handle) = open_primary(api, bytes, max_side)?;
    let (w, h) = unsafe {
        (
            (api.handle_get_width)(handle.ptr.as_ptr()),
            (api.handle_get_height)(handle.ptr.as_ptr()),
        )
    };
    if w <= 0 || h <= 0 {
        return Err(HeifDecodeError::Decode(
            "HEIF image reported non-positive dimensions".into(),
        ));
    }
    let (w, h) = (w as u32, h as u32);
    if w.max(h) > max_side {
        return Err(HeifDecodeError::LimitExceeded(format!(
            "HEIF dimensions {w}x{h} exceed max side {max_side}"
        )));
    }
    Ok((w, h))
}

/// Decode the primary image of a HEIC/HEIF container into interleaved 8-bit RGB.
/// libheif automatically applies container rotation/mirror transforms (`irot`/`imir`).
pub(crate) fn decode_rgb8(
    bytes: &[u8],
    max_side: u32,
    max_decode_bytes: u64,
) -> Result<DecodedHeif, HeifDecodeError> {
    let api = libheif().ok_or(HeifDecodeError::Unavailable)?;
    let (_ctx, handle) = open_primary(api, bytes, max_side)?;
    let (hw, hh) = unsafe {
        (
            (api.handle_get_width)(handle.ptr.as_ptr()),
            (api.handle_get_height)(handle.ptr.as_ptr()),
        )
    };
    if hw <= 0 || hh <= 0 {
        return Err(HeifDecodeError::Decode(
            "HEIF image reported non-positive dimensions".into(),
        ));
    }
    let (hw, hh) = (hw as u32, hh as u32);
    if hw.max(hh) > max_side || u64::from(hw) * u64::from(hh) * 4 > max_decode_bytes {
        return Err(HeifDecodeError::LimitExceeded(format!(
            "HEIF dimensions {hw}x{hh} exceed decode budget"
        )));
    }

    let img_guard = unsafe {
        let mut img_ptr: *mut c_void = ptr::null_mut();
        (api.decode_image)(
            handle.ptr.as_ptr(),
            &mut img_ptr,
            HEIF_COLORSPACE_RGB,
            HEIF_CHROMA_INTERLEAVED_RGB,
            ptr::null(),
        )
        .into_result()
        .map_err(HeifDecodeError::Decode)?;
        let ptr = NonNull::new(img_ptr)
            .ok_or_else(|| HeifDecodeError::Decode("heif_decode_image returned null".into()))?;
        ImageGuard { api, ptr }
    };

    let (w, h, stride, plane_ptr) = unsafe {
        let w = (api.image_get_width)(img_guard.ptr.as_ptr(), HEIF_CHANNEL_INTERLEAVED);
        let h = (api.image_get_height)(img_guard.ptr.as_ptr(), HEIF_CHANNEL_INTERLEAVED);
        let mut stride: c_int = 0;
        let ptr = (api.image_get_plane_readonly)(
            img_guard.ptr.as_ptr(),
            HEIF_CHANNEL_INTERLEAVED,
            &mut stride,
        );
        (w, h, stride, ptr)
    };
    if w <= 0 || h <= 0 || stride <= 0 || plane_ptr.is_null() {
        return Err(HeifDecodeError::Decode(
            "HEIF decoded RGB plane was empty".into(),
        ));
    }
    let (w, h, stride) = (w as usize, h as usize, stride as usize);
    let row_bytes = w
        .checked_mul(3)
        .ok_or_else(|| HeifDecodeError::LimitExceeded("row byte overflow".into()))?;
    if stride < row_bytes
        || w.max(h) > max_side as usize
        || (w as u64).saturating_mul(h as u64).saturating_mul(4) > max_decode_bytes
    {
        return Err(HeifDecodeError::LimitExceeded(
            "HEIF decoded buffer exceeds safety bounds".into(),
        ));
    }
    let total = row_bytes
        .checked_mul(h)
        .ok_or_else(|| HeifDecodeError::LimitExceeded("buffer size overflow".into()))?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(total)
        .map_err(|_| HeifDecodeError::LimitExceeded("failed to allocate RGB buffer".into()))?;

    // SAFETY: libheif guarantees at least `stride * h` readable bytes in `plane_ptr`
    // for the lifetime of `img_guard`.
    let src = unsafe { std::slice::from_raw_parts(plane_ptr, stride * h) };
    if stride == row_bytes {
        rgb.extend_from_slice(src);
    } else {
        for y in 0..h {
            let start = y * stride;
            rgb.extend_from_slice(&src[start..start + row_bytes]);
        }
    }

    Ok(DecodedHeif {
        width: w as u32,
        height: h as u32,
        rgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heif_container_detection_accepts_heic_and_rejects_avif_or_jpeg() {
        assert!(is_heif_container(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1"));
        assert!(is_heif_container(b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1heic"));
        assert!(is_heif_container(b"\x00\x00\x00\x14ftypmif1\x00\x00\x00\x00mif1"));
        assert!(!is_heif_container(b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1"));
        assert!(!is_heif_container(b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1avif"));
        assert!(!is_heif_container(b"\xFF\xD8\xFF\xE0\x00\x10JFIF"));
        assert!(!is_heif_container(b"short"));
    }

    #[test]
    fn corrupt_heif_bytes_fail_cleanly() {
        if !available() {
            return;
        }
        let bogus = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1garbage";
        assert!(probe_dimensions(bogus, 8192).is_err());
        assert!(decode_rgb8(bogus, 8192, 512 << 20).is_err());
    }

    #[test]
    fn real_heic_sample_probes_and_decodes_when_provided() {
        let Ok(path) = std::env::var("DYN_TEST_HEIC_PATH") else {
            return;
        };
        assert!(available(), "libheif.so.1 with HEVC plugin must be available");
        let bytes = std::fs::read(&path).expect("read DYN_TEST_HEIC_PATH");
        assert!(is_heif_container(&bytes));
        assert!(matches!(heif_mime(&bytes), "image/heic" | "image/heif"));
        let (pw, ph) = probe_dimensions(&bytes, 8192).expect("probe HEIC dimensions");
        assert!(pw >= 128 && ph >= 128, "unexpected dims {pw}x{ph}");
        let decoded = decode_rgb8(&bytes, 8192, 512 << 20).expect("decode HEIC RGB8");
        assert_eq!((decoded.width, decoded.height), (pw, ph));
        assert_eq!(decoded.rgb.len(), (pw as usize) * (ph as usize) * 3);
        // Ensure non-trivial decoded pixels (not all zeros).
        assert!(decoded.rgb.iter().any(|&b| b != 0));
        if let Ok(out_jpg) = std::env::var("DYN_TEST_HEIC_OUT_JPG") {
            use image::ImageEncoder as _;
            let mut buf = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 92)
                .write_image(
                    &decoded.rgb,
                    decoded.width,
                    decoded.height,
                    image::ExtendedColorType::Rgb8,
                )
                .expect("encode decoded HEIC to JPEG");
            std::fs::write(out_jpg, buf).expect("write decoded JPEG");
        }
    }
}
