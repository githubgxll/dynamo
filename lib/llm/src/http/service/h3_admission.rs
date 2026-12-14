// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    io::Cursor,
    sync::{
        LazyLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use axum::http::StatusCode;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures::stream::{self, StreamExt};
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, ImageFormat, ImageReader, metadata::Orientation,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

use super::{
    h3_image,
    image_edits::{Limits, check_serialized_size, error, malformed, remaining_serialized_bytes},
    openai::{ErrorMessage, ErrorResponse},
};
use crate::{preprocessor::media::MediaFetcher, protocols::openai::images::NvCreateImageRequest};

const RAW_BYTES: usize = 64 << 20;
const MAX_SIDE: u32 = 8192;
// Older profiles retain their calibrated transport budget.
const fn default_normalized_file_bytes() -> usize {
    32 << 20
}
const MAX_DECODE_BYTES: u64 = 512 << 20;
const MAX_PREVIEW_EDGE: u32 = 1024;
// Short-edge 1024 previews for ultra-wide 4:1 inputs (4096x1024) can exceed 1 MiB at q=90.
const MAX_PREVIEW_BYTES: usize = 2 << 20;
// Total visual-token budget across all Edit PE previews in one request.
// 38,500 covers up to 16 x 21:9 (38,432 tokens) at exact short-edge 1024 with zero compression,
// while leaving ~27k tokens inside a 65,536-token Edit PE context window for template + output.
const DEFAULT_PREVIEW_MAX_VISUAL_TOKENS: u64 = 38_500;
const MIN_PREVIEW_SHORT_EDGE: u32 = 256;
const DEFAULT_PREVIEW_WORKERS: usize = 4;
const MAX_PREVIEW_WORKERS: usize = 16;
const REMOTE_FETCH_CONCURRENCY: usize = 4;
pub(super) const PROFILE_KEY: &str = "h3_edit_profile";

#[derive(Deserialize)]
struct Profile {
    id: String,
    #[serde(default = "default_normalized_file_bytes")]
    normalized_file_bytes: usize,
    reference_request_bytes: Option<usize>,
    max_effective_reference_pixels: Option<u64>,
    tiers: Vec<Tier>,
}
#[derive(Deserialize)]
struct Tier {
    name: String,
    max_images: usize,
    max_ratio: u32,
    max_long_edge: u32,
    budget_fallback_long_edge: Option<u32>,
    max_output_pixels: u64,
    native_quota: Option<NativeQuota>,
}

/// Allow a measured number of extra long references in upload order.
/// References within the exempt aspect ratio can use the full native edge.
#[derive(Deserialize)]
struct NativeQuota {
    exempt_ratio: u32,
    max_extra: usize,
    max_long_edge: u32,
}

impl Tier {
    fn consumes_native_slot(&self, [w, h]: [u32; 2]) -> bool {
        w.max(h) > self.max_long_edge
            && self
                .native_quota
                .as_ref()
                .is_some_and(|q| w.max(h) > q.exempt_ratio * w.min(h))
    }

    fn reference_edge(&self, dims: [u32; 2], retained: usize) -> u32 {
        if let Some(q) = &self.native_quota
            && (!self.consumes_native_slot(dims) || retained < q.max_extra)
        {
            return q.max_long_edge;
        }
        self.max_long_edge
    }
}
struct Deployment {
    profile: Profile,
    digest: String,
    policy: MediaFetcher,
    client: reqwest::Client,
    preprocessors: Semaphore,
    preview_workers: usize,
    preview_pool: Option<rayon::ThreadPool>,
}
static DEPLOYMENT: LazyLock<Result<Option<Deployment>, String>> = LazyLock::new(|| {
    let path = match std::env::var("DYN_H3_EDIT_PROFILE") {
        Ok(p) => p,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let profile: Profile = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    let valid_name = |s: &str| {
        !s.is_empty()
            && s.len() <= 80
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    if !(1..=RAW_BYTES).contains(&profile.normalized_file_bytes)
        || profile.max_effective_reference_pixels.is_some_and(|n| {
            !(67_108_864..=268_435_456).contains(&n) || profile.reference_request_bytes.is_none()
        })
        || !valid_name(&profile.id)
        || profile.tiers.is_empty()
        || profile.tiers.iter().any(|t| {
            !valid_name(&t.name)
                || !(1..=16).contains(&t.max_images)
                || !(1..=4).contains(&t.max_ratio)
                || !(128..=MAX_SIDE).contains(&t.max_long_edge)
                || t.native_quota.as_ref().is_some_and(|q| {
                    !(1..t.max_ratio).contains(&q.exempt_ratio)
                        || q.max_extra >= t.max_images
                        || q.max_long_edge <= t.max_long_edge
                        || q.max_long_edge > MAX_SIDE
                })
                || t.budget_fallback_long_edge
                    .is_some_and(|edge| !(128..t.max_long_edge).contains(&edge))
                || !(655360..=20000000).contains(&t.max_output_pixels)
        })
    {
        return Err("Invalid H3 editing capability table".into());
    }
    let digest = capability_digest(
        &data,
        profile.reference_request_bytes.is_some(),
        profile.max_effective_reference_pixels.is_some(),
    );
    let mut policy = MediaFetcher::from_env();
    policy.allow_remote_urls = false;
    policy.timeout = Some(Duration::from_secs(20));
    let client = policy.build_http_client().map_err(|e| e.to_string())?;
    let workers = preview_workers(std::env::var("DYN_H3_EDIT_PREVIEW_WORKERS"))?;
    let preview_pool = build_preview_pool(workers)?;
    Ok(Some(Deployment {
        profile,
        digest,
        policy,
        client,
        preprocessors: preprocessors(std::env::var("DYN_H3_EDIT_PREPROCESS_CONCURRENCY"))?,
        preview_workers: workers,
        preview_pool,
    }))
});
// At the smallest legal aspect-preserving size (short edge 128 and ratio <=4),
// even RGBA16 is at most 512*128*8 raw bytes. One MiB also covers PNG row
// filters, uncompressed DEFLATE blocks and chunk framing.
const SAFE_FILE_BYTES: usize = 1 << 20;
const MAX_URI_PREFIX: usize = "data:image/jpeg;base64,".len();
const FIELD_SLACK: usize = 4096; // generated defaults, JSON punctuation, profile and child seed
const FRAME_SLACK: usize = 1 << 20; // request-plane framing and tracing headers

// The Worker verifies this digest before loading references. Include the
// transport or pixel policy version so incompatible validations hash differently.
fn capability_digest(data: &[u8], bounded_transport: bool, pixel_budget: bool) -> String {
    let mut hash = Sha256::new();
    if pixel_budget {
        hash.update(b"h3-reference-pixels-v1\0");
    } else if bounded_transport {
        hash.update(b"h3-reference-transport-v1\0");
    }
    hash.update(data);
    format!("{:x}", hash.finalize())
}

fn uri_bytes(file_bytes: usize) -> usize {
    MAX_URI_PREFIX + file_bytes.div_ceil(3) * 4
}

pub(super) fn validate_config(limits: &Limits) -> anyhow::Result<()> {
    let deployment = DEPLOYMENT
        .as_ref()
        .map_err(|e| anyhow::anyhow!(e.clone()))?;
    if let Some(deploy) = deployment
        && let Some(wire) = deploy.profile.reference_request_bytes
    {
        let body = super::openai::get_body_limit();
        let n = limits.images.min(16);
        // JSON metadata can occupy the entire HTTP body for remote references;
        // multipart text can expand (e.g. a literal control byte becomes six).
        let text = body.min(limits.text_bytes).saturating_mul(6);
        let metadata = body.max(text).saturating_add(FIELD_SLACK);
        let minimum = metadata.saturating_add(n * uri_bytes(SAFE_FILE_BYTES));
        let multipart = uri_bytes(RAW_BYTES.min(limits.total_bytes).min(body))
            .saturating_add(n * (MAX_URI_PREFIX + 4))
            .saturating_add(text)
            .saturating_add(FIELD_SLACK);
        anyhow::ensure!(
            deploy.profile.normalized_file_bytes >= SAFE_FILE_BYTES
                && wire >= minimum.max(multipart)
                && limits.request_bytes >= wire,
            "H3 transport limits cannot carry admitted requests (minimum {} bytes)",
            minimum.max(multipart)
        );
        // The v6 contract is for the TCP request plane (also the runtime default).
        let plane = std::env::var("DYN_REQUEST_PLANE").unwrap_or_else(|_| "tcp".into());
        anyhow::ensure!(
            plane.eq_ignore_ascii_case("tcp"),
            "The H3 bounded reference transport profile requires TCP"
        );
        let frame = std::env::var("DYN_TCP_MAX_MESSAGE_SIZE")
            .map_or(Ok(32usize << 20), |value| value.parse::<usize>())?;
        anyhow::ensure!(
            frame.saturating_sub(FRAME_SLACK) >= wire,
            "H3 TCP frame is smaller than the request plus framing"
        );
        anyhow::ensure!(
            deploy
                .profile
                .tiers
                .iter()
                .all(|t| t.max_long_edge >= 128 * t.max_ratio),
            "H3 tier cannot preserve the minimum reference edge"
        );
    }
    Ok(())
}
fn deployment() -> Result<Option<&'static Deployment>, ErrorResponse> {
    DEPLOYMENT
        .as_ref()
        .map(Option::as_ref)
        .map_err(|e| ErrorMessage::internal_server_error_with_details("H3 profile unavailable", e))
}

fn preprocessors(config: Result<String, std::env::VarError>) -> Result<Semaphore, String> {
    let count = match config {
        Ok(value) => value.parse::<u32>().ok(),
        Err(std::env::VarError::NotPresent) => Some(16),
        Err(_) => None,
    };
    count
        .filter(|&n| n > 0 && n as usize <= Semaphore::MAX_PERMITS)
        .map(|n| Semaphore::new(n as usize))
        .ok_or_else(|| {
            "DYN_H3_EDIT_PREPROCESS_CONCURRENCY must be a positive supported permit count".into()
        })
}

fn preview_workers(config: Result<String, std::env::VarError>) -> Result<usize, String> {
    let count = match config {
        Ok(value) => value.parse::<usize>().ok(),
        Err(std::env::VarError::NotPresent) => Some(DEFAULT_PREVIEW_WORKERS),
        Err(_) => None,
    };
    count
        .filter(|&n| (1..=MAX_PREVIEW_WORKERS).contains(&n))
        .ok_or_else(|| {
            format!("DYN_H3_EDIT_PREVIEW_WORKERS must be an integer in 1..={MAX_PREVIEW_WORKERS}")
        })
}

fn build_preview_pool(workers: usize) -> Result<Option<rayon::ThreadPool>, String> {
    if workers <= 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .thread_name(|i| format!("h3-preview-{i}"))
        .build()
        .map(Some)
        .map_err(|e| format!("Failed to create H3 preview worker pool: {e}"))
}

fn map_owned_parallel<T, U, F>(
    pool: Option<&rayon::ThreadPool>,
    items: Vec<T>,
    f: F,
) -> Result<Vec<U>, ErrorResponse>
where
    T: Send,
    U: Send,
    F: Fn(T) -> Result<U, ErrorResponse> + Sync + Send,
{
    if items.len() <= 1 {
        return items.into_iter().map(f).collect();
    }
    let Some(pool) = pool else {
        return items.into_iter().map(f).collect();
    };
    let results: Vec<Result<U, ErrorResponse>> =
        pool.install(|| items.into_par_iter().map(f).collect());
    results.into_iter().collect()
}

fn map_slice_parallel<T, U, F>(
    pool: Option<&rayon::ThreadPool>,
    items: &[T],
    f: F,
) -> Result<Vec<U>, ErrorResponse>
where
    T: Sync,
    U: Send,
    F: Fn(&T) -> Result<U, ErrorResponse> + Sync + Send,
{
    if items.len() <= 1 {
        return items.iter().map(f).collect();
    }
    let Some(pool) = pool else {
        return items.iter().map(f).collect();
    };
    let results: Vec<Result<U, ErrorResponse>> =
        pool.install(|| items.par_iter().map(f).collect());
    results.into_iter().collect()
}

#[derive(Serialize)]
pub(super) struct Receipt {
    preprocess_ms: u64,
    profile: String,
    digest: String,
    tier: String,
    images: Vec<Change>,
    #[serde(skip_serializing_if = "Option::is_none")]
    effective_pixel_budget: Option<PixelBudget>,
}

impl Receipt {
    /// Reference-encoder image tokens for all admitted references dispatched to the worker.
    pub(super) fn reference_image_tokens(&self) -> u64 {
        self.images
            .iter()
            .map(|change| reference_pixels(change.effective).div_ceil(1024))
            .sum()
    }
}
#[derive(Serialize)]
struct Change {
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    reasons: Vec<&'static str>,
    action: &'static str,
    orientation: u8,
    original: [u32; 2],
    effective: [u32; 2],
}

fn reserve_upload_budget(remaining: &AtomicUsize, amount: usize) -> bool {
    remaining
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            cur.checked_sub(amount)
        })
        .is_ok()
}

async fn read_reference_shared(
    reference: String,
    remaining: &AtomicUsize,
    deploy: &Deployment,
) -> Result<Vec<u8>, ErrorResponse> {
    let oversized = || {
        error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "H3 reference bytes exceed upload budget",
        )
    };
    if reference.starts_with("data:") {
        let (meta, b64) = reference
            .split_once(',')
            .ok_or_else(|| malformed("Invalid image data URI"))?;
        if !matches!(
            meta,
            "data:image/png;base64"
                | "data:image/jpeg;base64"
                | "data:image/webp;base64"
                | "data:image/heic;base64"
                | "data:image/heif;base64"
        ) {
            return Err(malformed(
                "Expected an inline PNG, JPEG, WebP, HEIC or HEIF image",
            ));
        }
        let budget = remaining.load(Ordering::Acquire);
        if b64.len() > budget.div_ceil(3) * 4 {
            return Err(oversized());
        }
        let bytes = STANDARD
            .decode(b64)
            .map_err(|_| malformed("Invalid image Base64"))?;
        return if reserve_upload_budget(remaining, bytes.len()) {
            Ok(bytes)
        } else {
            Err(oversized())
        };
    }
    if !deploy.policy.allow_remote_urls {
        return Err(malformed(
            "HTTP(S) reference URLs are disabled; use data:image/ base64",
        ));
    }
    let url = reqwest::Url::parse(&reference).map_err(|_| malformed("Invalid reference URL"))?;
    deploy
        .policy
        .check_if_url_allowed_with_dns(&url)
        .await
        .map_err(|_| malformed("Reference URL denied"))?;
    let mut resp = deploy
        .client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|_| malformed("Could not fetch reference image"))?;
    if resp
        .content_length()
        .is_some_and(|n| n > remaining.load(Ordering::Acquire) as u64)
    {
        return Err(oversized());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|_| malformed("Could not read reference image"))?
    {
        if !reserve_upload_budget(remaining, chunk.len()) {
            return Err(oversized());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn read_reference(
    reference: String,
    remaining: usize,
    deploy: &Deployment,
) -> Result<Vec<u8>, ErrorResponse> {
    let budget = AtomicUsize::new(remaining);
    read_reference_shared(reference, &budget, deploy).await
}

/// Checked originals retained across the edit PE call.
pub(super) struct PreparedReferences {
    sources: Vec<Source>,
    preprocess_ms: u64,
}

pub(super) struct Preview {
    pub(super) image_url: String,
    pub(super) displayed_size: [u32; 2],
    pub(super) preview_size: [u32; 2],
}

struct Source {
    encoded_dims: [u32; 2],
    bytes: Vec<u8>,
    format: ImageFormat,
    orientation: Orientation,
    dims: [u32; 2],
    transcoded_from_heif: bool,
}
fn inspect(bytes: Vec<u8>) -> Result<Source, ErrorResponse> {
    if crate::preprocessor::media::heif_decode::is_heif_container(&bytes) {
        use crate::preprocessor::media::heif_decode::{
            HeifDecodeError, decode_rgb8, probe_dimensions,
        };
        let (w, h) = probe_dimensions(&bytes, MAX_SIDE).map_err(|e| match e {
            HeifDecodeError::Unavailable => error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "HEIC/HEIF decoding is unavailable on this deployment",
            ),
            HeifDecodeError::LimitExceeded(_) => error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Reference exceeds raw decode budget",
            ),
            HeifDecodeError::Decode(_) => malformed("Invalid HEIC/HEIF reference image header"),
        })?;
        if u64::from(w) * u64::from(h) * 4 > MAX_DECODE_BYTES {
            return Err(error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Reference exceeds raw decode budget",
            ));
        }
        if w.min(h) < 128 || w.max(h) > 4 * w.min(h) {
            return Err(malformed(
                "Reference edges must be 128..8192 and aspect ratio at most 4:1",
            ));
        }
        let decoded = decode_rgb8(&bytes, MAX_SIDE, MAX_DECODE_BYTES).map_err(|e| match e {
            HeifDecodeError::Unavailable => error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "HEIC/HEIF decoding is unavailable on this deployment",
            ),
            HeifDecodeError::LimitExceeded(_) => error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Reference exceeds raw decode budget",
            ),
            HeifDecodeError::Decode(_) => malformed("Could not decode HEIC/HEIF reference image"),
        })?;
        let rgb = image::RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb)
            .ok_or_else(|| malformed("Invalid HEIC/HEIF decoded buffer"))?;
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95)
            .write_image(
                rgb.as_raw(),
                decoded.width,
                decoded.height,
                image::ExtendedColorType::Rgb8,
            )
            .map_err(|_| malformed("Could not transcode HEIC/HEIF reference image"))?;
        return Ok(Source {
            encoded_dims: [decoded.width, decoded.height],
            bytes: jpeg,
            format: ImageFormat::Jpeg,
            orientation: Orientation::NoTransforms,
            dims: [decoded.width, decoded.height],
            transcoded_from_heif: true,
        });
    }
    let format = image::guess_format(&bytes)
        .ok()
        .filter(|f| matches!(f, ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP))
        .ok_or_else(|| {
            error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Expected PNG, JPEG, WebP, HEIC or HEIF image",
            )
        })?;
    let mut dec = ImageReader::with_format(Cursor::new(&bytes), format)
        .into_decoder()
        .map_err(|_| malformed("Invalid reference image header"))?;
    let (w, h) = dec.dimensions();
    if w.max(h) > MAX_SIDE || dec.total_bytes() > MAX_DECODE_BYTES {
        return Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Reference exceeds raw decode budget",
        ));
    }
    if w.min(h) < 128 || w.max(h) > 4 * w.min(h) {
        return Err(malformed(
            "Reference edges must be 128..8192 and aspect ratio at most 4:1",
        ));
    }
    let orientation = dec
        .orientation()
        .map_err(|_| malformed("Invalid image orientation"))?;
    use Orientation::*;
    let dims = if matches!(
        orientation,
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH
    ) {
        [h, w]
    } else {
        [w, h]
    };
    drop(dec);
    Ok(Source {
        encoded_dims: [w, h],
        bytes,
        format,
        orientation,
        dims,
        transcoded_from_heif: false,
    })
}

fn fit([w, h]: [u32; 2], max_edge: u32) -> [u32; 2] {
    let long = w.max(h);
    if long <= max_edge {
        return [w, h];
    }
    [
        (w * max_edge + long / 2) / long,
        (h * max_edge + long / 2) / long,
    ]
}

fn file_budget(mime: &str, remaining_wire: usize, file_limit: usize) -> usize {
    let prefix_len = "data:;base64,".len() + mime.len();
    file_limit.min(remaining_wire.saturating_sub(prefix_len) / 4 * 3)
}

/// A bounded encoder sink. Stop as soon as an encoding cannot fit.
struct EncodedFile {
    bytes: Vec<u8>,
    limit: usize,
    full: bool,
}
impl std::io::Write for EncodedFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit - self.bytes.len() {
            self.full = true;
            return Err(std::io::Error::other("reference encoding exceeds budget"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn encode_reference(
    image: &DynamicImage,
    quality: Option<u8>,
    at_minimum: bool,
    limit: usize,
) -> Result<Option<Vec<u8>>, ErrorResponse> {
    use image::codecs::{
        jpeg::JpegEncoder,
        png::{CompressionType, FilterType, PngEncoder},
    };
    let mut file = EncodedFile {
        bytes: Vec::new(),
        limit,
        full: false,
    };
    let result = if let Some(quality) = quality {
        JpegEncoder::new_with_quality(&mut file, quality).write_image(
            image.as_bytes(),
            image.width(),
            image.height(),
            image.color().into(),
        )
    } else {
        let compression = if at_minimum {
            CompressionType::Uncompressed
        } else {
            CompressionType::Fast
        };
        PngEncoder::new_with_quality(
            &mut file,
            compression,
            if at_minimum {
                FilterType::NoFilter
            } else {
                FilterType::Adaptive
            },
        )
        .write_image(
            image.as_bytes(),
            image.width(),
            image.height(),
            image.color().into(),
        )
    };
    if file.full {
        return Ok(None);
    }
    result.map_err(|_| malformed("Could not encode normalized reference"))?;
    Ok(Some(file.bytes))
}

struct Packed {
    bytes: Vec<u8>,
    mime: &'static str,
    dims: [u32; 2],
}

fn pack_transformed(
    image: &DynamicImage,
    initial: [u32; 2],
    jpeg: bool,
    tier: &Tier,
    wire: usize,
    max_file: usize,
    cap_pixels: bool,
) -> Result<Packed, ErrorResponse> {
    let source = [image.width(), image.height()];
    let long = source[0].max(source[1]);
    let short = source[0].min(source[1]);
    let minimum = (long * 128 + short / 2) / short;
    let mut dims = initial;
    loop {
        let edge = dims[0].max(dims[1]);
        let at_minimum = edge <= minimum;
        let resized;
        let pixels = if dims == source {
            image
        } else {
            resized = image.thumbnail_exact(dims[0], dims[1]);
            &resized
        };
        if jpeg {
            let limit = file_budget("image/jpeg", wire, max_file);
            for quality in [95, 80, 60] {
                if let Some(bytes) = encode_reference(pixels, Some(quality), false, limit)? {
                    return Ok(Packed {
                        bytes,
                        mime: "image/jpeg",
                        dims,
                    });
                }
            }
        }
        // PNG stays lossless, including transparency and 16-bit components.
        // The last size has a hard upper byte bound independent of image entropy.
        let png_limit = file_budget("image/png", wire, max_file);
        if let Some(bytes) = encode_reference(pixels, None, false, png_limit)? {
            return Ok(Packed {
                bytes,
                mime: "image/png",
                dims,
            });
        }
        if at_minimum && let Some(bytes) = encode_reference(pixels, None, true, png_limit)? {
            return Ok(Packed {
                bytes,
                mime: "image/png",
                dims,
            });
        }
        if at_minimum {
            return Err(error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "No legal reference representation fits the worker budget",
            ));
        }
        let next = tier
            .budget_fallback_long_edge
            .filter(|hint| *hint < edge)
            .unwrap_or(edge / 2)
            .max(minimum);
        dims = fit(source, next);
        let short_axis = usize::from(source[0] > source[1]);
        dims[short_axis] = dims[short_axis].max(128).max(next.div_ceil(tier.max_ratio));
        if cap_pixels && reference_pixels(dims) > reference_pixels(initial) {
            // A file-size fallback below short edge 1024 can round to a
            // wider aspect ratio; keep its normalized area within its share.
            dims = with_short_edge(initial, dims[short_axis]);
        }
    }
}

/// Reserve untouched files when possible, plus an independently attainable
/// minimum for every later file. A large early transcode cannot starve the tail.
fn reservations(source: &Source, tier: &Tier, file_limit: usize) -> (usize, usize) {
    let raw = source.bytes.len();
    let always_native = source.orientation == Orientation::NoTransforms
        && source.dims[0].max(source.dims[1]) <= tier.max_long_edge
        && raw <= file_limit;
    let floor = if always_native {
        raw.min(SAFE_FILE_BYTES)
    } else {
        SAFE_FILE_BYTES
    };
    (uri_bytes(floor), uri_bytes(raw.max(floor).min(file_limit)))
}

fn decode_turbo_jpeg(
    source: &Source,
    min_long_edge: Option<u32>,
) -> Result<Option<DynamicImage>, ErrorResponse> {
    if source.format != ImageFormat::Jpeg {
        return Ok(None);
    }
    let decoded = crate::preprocessor::media::jpeg_turbo::decode_jpeg_scaled(
        &source.bytes,
        min_long_edge,
        Some(MAX_SIDE),
        Some(MAX_SIDE),
        Some(MAX_DECODE_BYTES),
    )
    .map_err(|_| malformed("Could not decode reference image"))?;
    let Some(decoded) = decoded else {
        return Ok(None);
    };
    let image = match decoded.channels {
        1 => image::GrayImage::from_raw(decoded.width, decoded.height, decoded.data)
            .map(DynamicImage::ImageLuma8),
        3 => image::RgbImage::from_raw(decoded.width, decoded.height, decoded.data)
            .map(DynamicImage::ImageRgb8),
        _ => None,
    };
    Ok(image)
}

fn decode_reference_scaled(
    source: &Source,
    min_long_edge: Option<u32>,
) -> Result<DynamicImage, ErrorResponse> {
    if let Some(image) = decode_turbo_jpeg(source, min_long_edge)? {
        return Ok(image);
    }
    let mut reader = ImageReader::with_format(Cursor::new(&source.bytes), source.format);
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|_| malformed("Could not decode reference image"))
}

fn decode_reference(source: &Source) -> Result<DynamicImage, ErrorResponse> {
    decode_reference_scaled(source, None)
}

// Scores use the bounded short edge seen by the H3 reference encoder.
fn reference_pixels([w, h]: [u32; 2]) -> u64 {
    let short = u64::from(w.min(h));
    let effective = short.clamp(1024, 2048);
    effective * (u64::from(w.max(h)) * effective).div_ceil(short)
}

fn with_short_edge([w, h]: [u32; 2], short: u32) -> [u32; 2] {
    let long = w.max(h) * short / w.min(h);
    if w > h { [long, short] } else { [short, long] }
}

fn plan_pixels(dims: &mut [[u32; 2]], budget: u64) {
    let original = dims.to_vec();
    let mut total = dims.iter().copied().map(reference_pixels).sum::<u64>();
    for floor in [1536, 1280, 1024] {
        if total <= budget {
            return;
        }
        let mut candidates = Vec::new();
        for (i, &[w, h]) in dims.iter().enumerate() {
            if w.min(h) > floor {
                let target = with_short_edge(original[i], floor);
                let gain = reference_pixels([w, h]).saturating_sub(reference_pixels(target));
                if gain > 0 {
                    candidates.push((i, gain));
                }
            }
        }
        use std::cmp::Reverse;
        candidates.sort_unstable_by_key(|&(i, gain)| (i == 0, Reverse(gain), Reverse(i)));
        for (i, gain) in candidates {
            let need = total - budget;
            let prior = reference_pixels(dims[i]);
            let mut short = floor;
            if gain > need {
                let mut hi = dims[i][0].min(dims[i][1]).min(2048);
                while short < hi {
                    let mid = (short + hi).div_ceil(2);
                    if reference_pixels(with_short_edge(original[i], mid)) <= prior - need {
                        short = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
            dims[i] = with_short_edge(original[i], short);
            total -= prior - reference_pixels(dims[i]);
            if total <= budget {
                return;
            }
        }
    }
}

#[derive(Serialize)]
struct PixelBudget {
    limit: u64,
    before: u64,
    after: u64,
}

// Geometry/byte normalization can already save enough pixels on its own.
// Only revisit the selected references, except when a byte reservation for
// a later reference requires another byte fit. Always resize from the source.
fn apply_pixel_budget(
    sources: &[Source],
    tier: &Tier,
    refs: &mut [String],
    changes: &mut [Change],
    budget: u64,
    wire: usize,
    max_file: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Result<PixelBudget, ErrorResponse> {
    let mut targets: Vec<_> = changes.iter().map(|c| c.effective).collect();
    let before = targets.iter().copied().map(reference_pixels).sum();
    if before <= budget {
        return Ok(PixelBudget {
            limit: budget,
            before,
            after: before,
        });
    }
    plan_pixels(&mut targets, budget);
    let resize_indices: Vec<usize> = changes
        .iter()
        .zip(&targets)
        .enumerate()
        .filter_map(|(i, (change, target))| (*target != change.effective).then_some(i))
        .collect();
    let mut prepacked: Vec<Option<Packed>> = (0..sources.len()).map(|_| None).collect();
    if resize_indices.len() > 1 && pool.is_some() {
        let packed_list = map_slice_parallel(pool, &resize_indices, |&i| {
            let src = &sources[i];
            let mut decoded = decode_reference(src)?;
            decoded.apply_orientation(src.orientation);
            pack_transformed(
                &decoded,
                targets[i],
                src.format == ImageFormat::Jpeg,
                tier,
                wire,
                max_file,
                true,
            )
        })?;
        for (i, packed) in resize_indices.into_iter().zip(packed_list) {
            prepacked[i] = Some(packed);
        }
    }
    let floors: Vec<_> = refs
        .iter()
        .zip(changes.iter())
        .zip(&targets)
        .map(|((uri, change), target)| {
            let floor = uri_bytes(SAFE_FILE_BYTES);
            if change.effective == *target {
                uri.len().min(floor)
            } else {
                floor
            }
        })
        .collect();
    let mut tail: usize = floors.iter().sum();
    let mut preferred_tail: usize = floors
        .iter()
        .zip(refs.iter())
        .map(|(f, r)| (*f).max(r.len()))
        .sum();
    let mut available = wire;
    for (i, (uri, change)) in refs.iter_mut().zip(changes.iter_mut()).enumerate() {
        tail -= floors[i];
        preferred_tail -= floors[i].max(uri.len());
        let allowance = available
            .saturating_sub(preferred_tail)
            .max(floors[i])
            .min(available.saturating_sub(tail));
        let resize = targets[i] != change.effective;
        if resize || uri.len() > allowance {
            let src = &sources[i];
            let packed = match prepacked[i]
                .take()
                .filter(|p| p.bytes.len() <= file_budget(p.mime, allowance, max_file))
            {
                Some(packed) => packed,
                None => {
                    let mut decoded = decode_reference(src)?;
                    decoded.apply_orientation(src.orientation);
                    pack_transformed(
                        &decoded,
                        targets[i],
                        src.format == ImageFormat::Jpeg,
                        tier,
                        allowance,
                        max_file,
                        true,
                    )?
                }
            };
            if let Some(reason) = change.reason {
                change.reasons.push(reason);
            }
            if resize {
                change.reasons.push("total_reference_pixels");
            }
            if (!resize || targets[i] != packed.dims)
                && !change.reasons.contains(&"worker_byte_budget")
            {
                change.reasons.push("worker_byte_budget");
            }
            change.reason = if resize {
                Some("total_reference_pixels")
            } else {
                Some("worker_byte_budget")
            };
            change.effective = packed.dims;
            change.action = if src.dims != packed.dims {
                "resize"
            } else {
                "reencode"
            };
            *uri = format!("data:{};base64,", packed.mime);
            STANDARD.encode_string(&packed.bytes, uri);
        }
        available -= uri.len();
    }
    let after = changes.iter().map(|c| reference_pixels(c.effective)).sum();
    if after > budget {
        return Err(malformed(
            "Reference pixel budget exceeded after normalization",
        ));
    }
    Ok(PixelBudget {
        limit: budget,
        before,
        after,
    })
}

#[cfg(test)]
fn normalize(
    sources: Vec<Vec<u8>>,
    area: u64,
    deploy: &Deployment,
    wire_limit: usize,
) -> Result<(Vec<String>, Receipt), ErrorResponse> {
    normalize_sources(
        sources.into_iter().map(inspect).collect::<Result<_, _>>()?,
        area,
        deploy,
        wire_limit,
    )
}

fn normalize_sources(
    sources: Vec<Source>,
    area: u64,
    deploy: &Deployment,
    wire_limit: usize,
) -> Result<(Vec<String>, Receipt), ErrorResponse> {
    let tier = deploy.profile.tiers.iter().filter(|tier| {
        sources.len() <= tier.max_images && area <= tier.max_output_pixels
            && sources.iter().all(|source| {
                let [width, height] = source.dims;
                width.max(height) <= tier.max_ratio * width.min(height)
            })
    }).max_by_key(|tier| tier.max_long_edge).ok_or_else(|| {
        let allowed = deploy.profile.tiers.iter().map(|tier| format!(
            "{}: up to {} references, ratio <= {}:1, long edge after resize <= {}, output <= {} pixels",
            tier.name, tier.max_images, tier.max_ratio, tier.max_long_edge, tier.max_output_pixels
        )).collect::<Vec<_>>().join("; ");
        error(StatusCode::UNPROCESSABLE_ENTITY, format!(
            "No validated H3 edit tier in {} for this combination. Adjust your inputs to fit: {allowed}", deploy.profile.id))
    })?;
    let mut images = Vec::with_capacity(sources.len());
    let mut refs = Vec::with_capacity(sources.len());
    let mut used = 0usize;
    let mut retained = 0usize;
    let max_file = deploy.profile.normalized_file_bytes;
    let (mut minimum_tail, mut preferred_tail) = sources
        .iter()
        .map(|s| reservations(s, tier, max_file))
        .fold((0usize, 0usize), |(a, b), (lo, hi)| (a + lo, b + hi));
    for source in &sources {
        let (floor, preferred) = reservations(&source, tier, max_file);
        minimum_tail -= floor;
        preferred_tail -= preferred;
        let cap = tier.reference_edge(source.dims, retained);
        let planned = fit(source.dims, cap);
        let available = wire_limit.saturating_sub(used);
        let remaining = available
            .saturating_sub(preferred_tail)
            .max(floor)
            .min(available.saturating_sub(minimum_tail));
        let mime = source.format.to_mime_type();
        let keep = planned == source.dims && source.orientation == Orientation::NoTransforms;
        let original_fits = source.bytes.len() <= file_budget(mime, remaining, max_file);
        let packed;
        let (bytes, mime, effective) = if keep && original_fits {
            (source.bytes.as_slice(), mime, planned)
        } else {
            let mut decoded = decode_reference(source)?;
            decoded.apply_orientation(source.orientation);
            packed = pack_transformed(
                &decoded,
                planned,
                source.format == ImageFormat::Jpeg,
                tier,
                remaining,
                max_file,
                false,
            )?;
            (packed.bytes.as_slice(), packed.mime, packed.dims)
        };
        let repacked = keep && !original_fits;
        let reason = if effective != planned || (keep && !original_fits) {
            Some("worker_byte_budget")
        } else if planned != source.dims {
            Some(
                if tier.consumes_native_slot(source.dims) && cap == tier.max_long_edge {
                    "wide_reference_quota"
                } else {
                    "tier_long_edge"
                },
            )
        } else if source.transcoded_from_heif {
            Some("heif_transcode")
        } else {
            None
        };
        // A reference reduced again by the transport budget frees its native slot.
        retained += usize::from(tier.consumes_native_slot(effective));
        let prefix = format!("data:{mime};base64,");
        let len = prefix.len() + bytes.len().div_ceil(3) * 4;
        used += len;
        let mut uri = String::with_capacity(len);
        uri.push_str(&prefix);
        STANDARD.encode_string(&bytes, &mut uri);
        refs.push(uri);
        images.push(Change {
            reason,
            reasons: Vec::new(),
            action: if effective != source.dims {
                "resize"
            } else if source.orientation != Orientation::NoTransforms {
                "orient"
            } else if repacked || source.transcoded_from_heif {
                "reencode"
            } else {
                "keep"
            },
            orientation: source.orientation.to_exif(),
            original: source.encoded_dims,
            effective,
        });
    }
    let effective_pixel_budget = deploy
        .profile
        .max_effective_reference_pixels
        .map(|budget| {
            apply_pixel_budget(
                &sources,
                tier,
                &mut refs,
                &mut images,
                budget,
                wire_limit,
                max_file,
                deploy.preview_pool.as_ref(),
            )
        })
        .transpose()?;
    Ok((
        refs,
        Receipt {
            preprocess_ms: 0,
            profile: deploy.profile.id.clone(),
            digest: deploy.digest.clone(),
            tier: tier.name.clone(),
            effective_pixel_budget,
            images,
        },
    ))
}

/// With empty reference strings, serde counts exactly the whole envelope,
/// including string delimiters and the Images protocol's one-or-many shape.
fn reference_space(
    request: &mut NvCreateImageRequest,
    count: usize,
    limit: usize,
) -> Result<usize, ErrorResponse> {
    request.input_reference = Some(vec![String::new(); count]);
    let parent = remaining_serialized_bytes(request, limit);
    let budget = if request.n.unwrap_or(1) > 1 || request.stream == Some(true) {
        let n = request.n.replace(1);
        let stream = request.stream.replace(false);
        let had_ext = request.nvext.is_some();
        let seed = request
            .nvext
            .get_or_insert_with(Default::default)
            .seed
            .replace(i64::MIN);
        let child = remaining_serialized_bytes(request, limit);
        request.n = n;
        request.stream = stream;
        if had_ext {
            request.nvext.as_mut().unwrap().seed = seed;
        } else {
            request.nvext = None;
        }
        parent.and_then(|a| child.map(|b| a.min(b)))
    } else {
        parent
    };
    request.input_reference = None;
    budget
}

async fn fetch_references(
    refs: Vec<String>,
    deploy: &Deployment,
) -> Result<Vec<Vec<u8>>, ErrorResponse> {
    tokio::time::timeout(Duration::from_secs(60), async {
        let remaining = AtomicUsize::new(RAW_BYTES);
        if refs.len() > 1 && refs.iter().any(|r| !r.starts_with("data:")) {
            let mut results = stream::iter(refs)
                .map(|reference| read_reference_shared(reference, &remaining, deploy))
                .buffered(REMOTE_FETCH_CONCURRENCY);
            let mut sources = Vec::new();
            while let Some(item) = results.next().await {
                sources.push(item?);
            }
            return Ok(sources);
        }
        let mut sources = Vec::with_capacity(refs.len());
        for reference in refs {
            sources.push(read_reference_shared(reference, &remaining, deploy).await?);
        }
        Ok(sources)
    })
    .await
    .map_err(|_| malformed("Reference fetch time budget exceeded"))?
}

#[derive(Clone, Copy, Debug)]
enum PreviewResizeMode {
    TwoStageLanczos3,
    #[cfg(test)]
    TwoStageCatmullRom,
    #[cfg(test)]
    Lanczos3Single,
    #[cfg(test)]
    ThumbnailExact,
}

#[derive(Default)]
struct PreviewTiming {
    decode_us: u64,
    resize_us: u64,
    encode_us: u64,
    b64_us: u64,
    fast_path: bool,
}

fn resize_for_preview(
    image: DynamicImage,
    target: [u32; 2],
    mode: PreviewResizeMode,
) -> DynamicImage {
    let cur = [image.width(), image.height()];
    if cur == target {
        return image;
    }
    let [w, h] = target;
    match mode {
        PreviewResizeMode::TwoStageLanczos3 => {
            let pre_edge = w.max(h).saturating_mul(2);
            let staged = if cur[0].max(cur[1]) > pre_edge {
                let [mw, mh] = fit(cur, pre_edge);
                image.thumbnail_exact(mw, mh)
            } else {
                image
            };
            staged.resize_exact(w, h, image::imageops::FilterType::Lanczos3)
        }
        #[cfg(test)]
        PreviewResizeMode::TwoStageCatmullRom => {
            let pre_edge = w.max(h).saturating_mul(2);
            let staged = if cur[0].max(cur[1]) > pre_edge {
                let [mw, mh] = fit(cur, pre_edge);
                image.thumbnail_exact(mw, mh)
            } else {
                image
            };
            staged.resize_exact(w, h, image::imageops::FilterType::CatmullRom)
        }
        #[cfg(test)]
        PreviewResizeMode::Lanczos3Single => {
            image.resize_exact(w, h, image::imageops::FilterType::Lanczos3)
        }
        #[cfg(test)]
        PreviewResizeMode::ThumbnailExact => image.thumbnail_exact(w, h),
    }
}

fn preview_short_edge_mode() -> bool {
    std::env::var("DYN_H3_EDIT_PREVIEW_SHORT_EDGE")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
        .unwrap_or(true)
}

fn preview_max_visual_tokens() -> u64 {
    std::env::var("DYN_H3_EDIT_PREVIEW_MAX_VISUAL_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1026)
        .unwrap_or(DEFAULT_PREVIEW_MAX_VISUAL_TOKENS)
}

fn preview_tokens_for_dims([w, h]: [u32; 2]) -> u64 {
    u64::from(w.div_ceil(32))
        .saturating_mul(u64::from(h.div_ceil(32)))
        .saturating_add(2)
}

fn with_short_edge_rounded([w, h]: [u32; 2], short: u32) -> [u32; 2] {
    let lo = u64::from(w.min(h));
    let hi = u64::from(w.max(h));
    let s = u64::from(short);
    let long = ((hi * s + lo / 2) / lo).max(s) as u32;
    if w > h { [long, short] } else { [short, long] }
}

/// Plan per-image Edit PE preview dimensions.
///
/// In default short-edge mode, every reference targets short edge = 1024 (matching the official
/// MiniMax Edit PE visual-token contract). If the batch sum exceeds `max_visual_tokens` (e.g.
/// 16 x 3:1/4:1 ultra-wide references), progressively step down the highest-token ultra-wide
/// previews first until the total fits within budget while keeping normal-aspect references sharp.
fn plan_preview_targets(
    dims: &[[u32; 2]],
    short_edge_mode: bool,
    max_visual_tokens: u64,
) -> Vec<[u32; 2]> {
    if !short_edge_mode {
        return dims.iter().copied().map(|d| fit(d, MAX_PREVIEW_EDGE)).collect();
    }
    let mut targets: Vec<[u32; 2]> = dims
        .iter()
        .copied()
        .map(|d| with_short_edge_rounded(d, MAX_PREVIEW_EDGE))
        .collect();
    let mut total: u64 = targets.iter().copied().map(preview_tokens_for_dims).sum();
    if total <= max_visual_tokens {
        return targets;
    }
    for floor in [896, 768, 640, 512, 384, MIN_PREVIEW_SHORT_EDGE] {
        if total <= max_visual_tokens {
            return targets;
        }
        let mut candidates = Vec::new();
        for (i, &[w, h]) in targets.iter().enumerate() {
            if w.min(h) > floor {
                let cur_tok = preview_tokens_for_dims([w, h]);
                let floored = with_short_edge_rounded(dims[i], floor);
                let gain = cur_tok.saturating_sub(preview_tokens_for_dims(floored));
                if gain > 0 {
                    candidates.push((i, cur_tok, gain));
                }
            }
        }
        use std::cmp::Reverse;
        // Prioritize compressing the highest visual-token (ultra-wide) references first.
        candidates.sort_unstable_by_key(|&(i, cur_tok, gain)| {
            (Reverse(cur_tok), Reverse(gain), Reverse(i))
        });
        for (i, prior, gain) in candidates {
            let need = total - max_visual_tokens;
            let mut short = floor;
            if gain > need {
                let mut hi = targets[i][0].min(targets[i][1]);
                while short < hi {
                    let mid = (short + hi).div_ceil(2);
                    let cand = with_short_edge_rounded(dims[i], mid);
                    if preview_tokens_for_dims(cand) <= prior - need {
                        short = mid;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
            targets[i] = with_short_edge_rounded(dims[i], short);
            total -= prior.saturating_sub(preview_tokens_for_dims(targets[i]));
            if total <= max_visual_tokens {
                return targets;
            }
        }
    }
    targets
}

fn make_preview_with_target(
    source: &Source,
    target: [u32; 2],
    mode: PreviewResizeMode,
) -> Result<(Preview, PreviewTiming), ErrorResponse> {
    // Small, orientation-free JPEGs already matching the planned preview target
    // pass through without decode/resize/re-encode overhead or loss.
    if source.format == ImageFormat::Jpeg
        && source.orientation == Orientation::NoTransforms
        && source.dims == target
        && source.bytes.len() <= MAX_PREVIEW_BYTES
    {
        let tb = Instant::now();
        let image_url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&source.bytes));
        return Ok((
            Preview {
                image_url,
                displayed_size: source.dims,
                preview_size: source.dims,
            },
            PreviewTiming {
                b64_us: tb.elapsed().as_micros() as u64,
                fast_path: true,
                ..Default::default()
            },
        ));
    }

    let td = Instant::now();
    let decode_min_long = target[0].max(target[1]).saturating_mul(2);
    let mut image = decode_reference_scaled(source, Some(decode_min_long))?;
    image.apply_orientation(source.orientation);
    let decode_us = td.elapsed().as_micros() as u64;

    let tr = Instant::now();
    let pixels = resize_for_preview(image, target, mode);
    let pixels = match pixels {
        DynamicImage::ImageRgb8(_) => pixels,
        other => DynamicImage::ImageRgb8(other.into_rgb8()),
    };
    let resize_us = tr.elapsed().as_micros() as u64;

    let te = Instant::now();
    for quality in [90, 75, 55] {
        if let Some(bytes) = encode_reference(&pixels, Some(quality), false, MAX_PREVIEW_BYTES)? {
            let encode_us = te.elapsed().as_micros() as u64;
            let tb = Instant::now();
            let image_url = format!("data:image/jpeg;base64,{}", STANDARD.encode(bytes));
            let b64_us = tb.elapsed().as_micros() as u64;
            return Ok((
                Preview {
                    image_url,
                    displayed_size: source.dims,
                    preview_size: target,
                },
                PreviewTiming {
                    decode_us,
                    resize_us,
                    encode_us,
                    b64_us,
                    fast_path: false,
                },
            ));
        }
    }
    Err(error(
        StatusCode::PAYLOAD_TOO_LARGE,
        "H3 editing PE preview exceeds its byte budget",
    ))
}

fn make_preview_with_mode(
    source: &Source,
    mode: PreviewResizeMode,
) -> Result<(Preview, PreviewTiming), ErrorResponse> {
    let targets = plan_preview_targets(
        &[source.dims],
        preview_short_edge_mode(),
        preview_max_visual_tokens(),
    );
    make_preview_with_target(source, targets[0], mode)
}

fn make_preview(source: &Source) -> Result<Preview, ErrorResponse> {
    Ok(make_preview_with_mode(source, PreviewResizeMode::TwoStageLanczos3)?.0)
}

fn build_previews(
    sources: &[Source],
    pool: Option<&rayon::ThreadPool>,
    mode: PreviewResizeMode,
) -> Result<(Vec<Preview>, Vec<PreviewTiming>), ErrorResponse> {
    let dims: Vec<[u32; 2]> = sources.iter().map(|s| s.dims).collect();
    let targets = plan_preview_targets(
        &dims,
        preview_short_edge_mode(),
        preview_max_visual_tokens(),
    );
    let indexed: Vec<(usize, [u32; 2])> = targets.into_iter().enumerate().collect();
    let pairs = map_slice_parallel(pool, &indexed, |&(i, target)| {
        make_preview_with_target(&sources[i], target, mode)
    })?;
    Ok(pairs.into_iter().unzip())
}

pub(super) async fn preview_references(
    request: &mut NvCreateImageRequest,
) -> Result<(PreparedReferences, Vec<Preview>), ErrorResponse> {
    let refs = request
        .input_reference
        .take()
        .filter(|refs| !refs.is_empty())
        .ok_or_else(|| malformed("H3 editing PE requires reference images"))?;
    preview_reference_list(refs).await
}

pub(super) async fn preview_reference_urls(refs: Vec<String>) -> Result<Vec<Preview>, ErrorResponse> {
    if refs.is_empty() {
        return Err(malformed("H3 editing PE requires reference images"));
    }
    Ok(preview_reference_list(refs).await?.1)
}

async fn preview_reference_list(
    refs: Vec<String>,
) -> Result<(PreparedReferences, Vec<Preview>), ErrorResponse> {
    let deploy = deployment()?.ok_or_else(|| {
        super::openai::prompt_enhancement_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "H3 editing PE requires reference admission configuration",
        )
    })?;
    let compute = deploy
        .preprocessors
        .acquire()
        .await
        .expect("H3 preprocessor semaphore is open");
    let start = Instant::now();
    let bytes = fetch_references(refs, deploy).await?;
    let fetch_ms = start.elapsed().as_millis() as u64;
    tokio::task::spawn_blocking(move || {
        let _permit = compute;
        let pool = deploy.preview_pool.as_ref();
        let inspect_start = Instant::now();
        let sources = map_owned_parallel(pool, bytes, inspect)?;
        let inspect_ms = inspect_start.elapsed().as_millis() as u64;

        let preview_start = Instant::now();
        let (previews, timings) =
            build_previews(&sources, pool, PreviewResizeMode::TwoStageLanczos3)?;
        let preview_ms = preview_start.elapsed().as_millis() as u64;

        let decode_cpu_ms = timings.iter().map(|t| t.decode_us).sum::<u64>() / 1000;
        let resize_cpu_ms = timings.iter().map(|t| t.resize_us).sum::<u64>() / 1000;
        let encode_cpu_ms = timings.iter().map(|t| t.encode_us).sum::<u64>() / 1000;
        let b64_cpu_ms = timings.iter().map(|t| t.b64_us).sum::<u64>() / 1000;
        let fast_path_count = timings.iter().filter(|t| t.fast_path).count();
        let preview_visual_tokens: u64 = previews
            .iter()
            .map(|p| preview_tokens_for_dims(p.preview_size))
            .sum();
        let budget_compressed_count = previews
            .iter()
            .filter(|p| p.preview_size[0].min(p.preview_size[1]) < MAX_PREVIEW_EDGE)
            .count();
        let total_ms = start.elapsed().as_millis() as u64;
        tracing::info!(
            count = sources.len(),
            workers = deploy.preview_workers,
            fast_path_count,
            preview_visual_tokens,
            budget_compressed_count,
            turbojpeg = crate::preprocessor::media::libjpeg_turbo_available(),
            fetch_ms,
            inspect_ms,
            preview_ms,
            decode_cpu_ms,
            resize_cpu_ms,
            encode_cpu_ms,
            b64_cpu_ms,
            total_ms,
            "H3 editing PE previews prepared"
        );
        Ok((
            PreparedReferences {
                sources,
                preprocess_ms: total_ms,
            },
            previews,
        ))
    })
    .await
    .map_err(|e| ErrorMessage::internal_server_error_with_details("H3 previews failed", e))?
}

pub(super) fn check_child_wire_size(request: &NvCreateImageRequest) -> Result<(), ErrorResponse> {
    if request.input_reference.is_none() {
        return Ok(());
    }
    let Some(deploy) = deployment()? else {
        return Ok(());
    };
    let wire_limit = super::image_edits::wire_limit()?;
    let wire_limit = deploy
        .profile
        .reference_request_bytes
        .unwrap_or(wire_limit)
        .min(wire_limit);
    check_serialized_size(request, wire_limit)
}

pub(super) async fn apply(
    request: &mut NvCreateImageRequest,
    prepared: Option<PreparedReferences>,
) -> Result<Option<Receipt>, ErrorResponse> {
    apply_with_prompt_headroom(request, prepared, 0).await
}

pub(super) async fn apply_with_prompt_headroom(
    request: &mut NvCreateImageRequest,
    prepared: Option<PreparedReferences>,
    prompt_headroom: usize,
) -> Result<Option<Receipt>, ErrorResponse> {
    if !h3_image::matches(request.model.as_deref())
        || (request.input_reference.is_none() && prepared.is_none())
    {
        return Ok(None);
    }
    let Some(deploy) = deployment()? else {
        return Ok(None);
    };
    let size = request
        .size
        .as_deref()
        .and_then(|s| s.split_once('x'))
        .and_then(|(w, h)| Some(w.parse::<u32>().ok()? as u64 * h.parse::<u32>().ok()? as u64))
        .ok_or_else(|| malformed("Expected resolved H3 output dimensions"))?;
    // The deployment lives for the lifetime of this process and the semaphore
    // is never closed. Keep the permit inside the blocking task on cancellation.
    let compute = deploy
        .preprocessors
        .acquire()
        .await
        .expect("H3 preprocessor semaphore is open");
    let start = std::time::Instant::now();
    let wire_limit = super::image_edits::wire_limit()?;
    let refs = request.input_reference.take().unwrap_or_default();
    let count = prepared.as_ref().map_or(refs.len(), |p| p.sources.len());
    let already_preprocessed = prepared.as_ref().map_or(0, |p| p.preprocess_ms);
    request
        .extra_args
        .get_or_insert_with(Default::default)
        .insert(
            PROFILE_KEY.into(),
            serde_json::Value::String(deploy.digest.clone()),
        );
    let wire_limit = deploy
        .profile
        .reference_request_bytes
        .unwrap_or(wire_limit)
        .min(wire_limit);
    let space = reference_space(request, count, wire_limit)?.saturating_sub(prompt_headroom);
    let raw = if prepared.is_none() {
        fetch_references(refs, deploy).await?
    } else {
        Vec::new()
    };
    let (refs, mut receipt) = tokio::task::spawn_blocking(move || {
        let _permit = compute;
        let sources = match prepared {
            Some(prepared) => prepared.sources,
            None => map_owned_parallel(deploy.preview_pool.as_ref(), raw, inspect)?,
        };
        normalize_sources(sources, size, deploy, space)
    })
    .await
    .map_err(|e| {
        ErrorMessage::internal_server_error_with_details("H3 preprocessing failed", e)
    })??;
    request.input_reference = Some(refs);
    check_serialized_size(request, wire_limit)?;
    let admit_ms = start.elapsed().as_millis() as u64;
    let resized = receipt
        .images
        .iter()
        .filter(|c| c.action == "resize")
        .count();
    tracing::info!(
        count = receipt.images.len(),
        workers = deploy.preview_workers,
        resized,
        admit_ms,
        "H3 reference admission completed"
    );
    receipt.preprocess_ms = already_preprocessed + admit_ms;
    Ok(Some(receipt))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(w: u32, h: u32, color: u8) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image::GrayImage::from_pixel(w, h, image::Luma([color]))
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }
    fn profile_with_workers(resident_encoder: bool, workers: usize) -> Deployment {
        let mut profile: Profile = serde_json::from_str(include_str!(
            "../../../../../examples/backends/vllm/omni/minimax-h3-image/tp2.json"
        ))
        .unwrap();
        if !resident_encoder {
            profile.max_effective_reference_pixels = None;
        }
        let mut policy = MediaFetcher::default();
        policy.allow_remote_urls = false;
        Deployment {
            profile,
            digest: "fixture".into(),
            policy,
            client: reqwest::Client::new(),
            preprocessors: Semaphore::new(16),
            preview_workers: workers,
            preview_pool: build_preview_pool(workers).unwrap(),
        }
    }
    fn profile(resident_encoder: bool) -> Deployment {
        profile_with_workers(resident_encoder, DEFAULT_PREVIEW_WORKERS)
    }
    #[test]
    fn pe_preview_keeps_the_original_reference_for_image_dispatch() {
        let original = fixture(1536, 768, 75);
        let source = inspect(original.clone()).unwrap();
        let preview = make_preview(&source).unwrap();
        assert_eq!(preview.displayed_size, [1536, 768]);
        assert_eq!(preview.preview_size, [2048, 1024]);
        let encoded = preview.image_url.strip_prefix("data:image/jpeg;base64,").unwrap();
        let jpeg = STANDARD.decode(encoded).unwrap();
        let pixels = image::load_from_memory(&jpeg).unwrap();
        assert_eq!((pixels.width(), pixels.height()), (2048, 1024));

        let (refs, _) =
            normalize_sources(vec![source], 1_048_576, &profile(false), 96 << 20).unwrap();
        let encoded = refs[0].strip_prefix("data:image/png;base64,").unwrap();
        assert_eq!(STANDARD.decode(encoded).unwrap(), original);
    }

    #[test]
    fn resident_budget_preserves_the_wide_boundary_and_limits_mixed_inputs() {
        let limit = profile(true)
            .profile
            .max_effective_reference_pixels
            .unwrap();
        assert_eq!(limit, 167_772_160);
        let mut boundary = [[8192, 2048]; 16];
        boundary[8..].fill([4096, 1024]);
        let old = boundary;
        plan_pixels(&mut boundary, limit);
        assert_eq!(boundary, old);
        let mut mixed = [[8192, 2048], [8192, 4096], [2048, 8192], [4096, 8192]].repeat(4);
        let original = mixed.clone();
        plan_pixels(&mut mixed, limit);
        assert_eq!(mixed[6], [1773, 7092]);
        assert_eq!(mixed[8], [6144, 1536]);
        assert_eq!(
            mixed.iter().zip(&original).filter(|(a, b)| a != b).count(),
            5
        );
        assert_eq!(
            mixed.iter().copied().map(reference_pixels).sum::<u64>(),
            167_763_364
        );
        assert_eq!(
            reference_pixels([3072, 768]),
            reference_pixels([4096, 1024])
        );
        assert_ne!(
            capability_digest(b"v7", true, true),
            capability_digest(b"v7", true, false)
        );
    }
    #[test]
    fn byte_fitting_satisfies_pixel_budget_without_touching_another_image() {
        let mut deploy = profile(true);
        deploy.profile.normalized_file_bytes = SAFE_FILE_BYTES;
        deploy.profile.max_effective_reference_pixels = Some(5_500_000);
        let mut state = 41u32;
        let noise = image::GrayImage::from_fn(1536, 1536, |_, _| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            image::Luma([(state >> 24) as u8])
        });
        let mut encoded = Cursor::new(Vec::new());
        DynamicImage::ImageLuma8(noise)
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        assert!(encoded.get_ref().len() > SAFE_FILE_BYTES);
        let stable = fixture(2048, 2048, 90);
        let (refs, receipt) = normalize(
            vec![encoded.into_inner(), stable.clone()],
            20_000_000,
            &deploy,
            96 << 20,
        )
        .unwrap();
        assert_eq!(receipt.images[0].reason, Some("worker_byte_budget"));
        assert_eq!(receipt.images[1].action, "keep");
        assert_eq!(
            STANDARD.decode(refs[1].split_once(',').unwrap().1).unwrap(),
            stable
        );
        let budget = receipt.effective_pixel_budget.unwrap();
        assert_eq!(budget.before, budget.after);
        assert!(budget.after <= budget.limit);
    }
    #[test]
    fn total_budget_reencodes_only_the_selected_reference_from_source() {
        let mut deploy = profile(true);
        // A small test budget exercises the full encode path with two square images.
        deploy.profile.max_effective_reference_pixels = Some(7_000_000);
        let first = fixture(2048, 2048, 10);
        let last = fixture(2048, 2048, 130);
        let (refs, receipt) =
            normalize(vec![first.clone(), last], 20_000_000, &deploy, 96 << 20).unwrap();
        assert_eq!(
            STANDARD.decode(refs[0].split_once(',').unwrap().1).unwrap(),
            first
        );
        let bytes = STANDARD.decode(refs[1].split_once(',').unwrap().1).unwrap();
        let image = image::load_from_memory(&bytes).unwrap().into_luma8();
        assert_eq!(image.dimensions(), (1675, 1675));
        assert_eq!(receipt.images[1].effective, [1675, 1675]);
        assert_eq!(receipt.images[1].reason, Some("total_reference_pixels"));
        let budget = receipt.effective_pixel_budget.unwrap();
        assert_eq!(budget.before, 2 * 2048u64.pow(2));
        assert_eq!(budget.after, 2048u64.pow(2) + 1675u64.pow(2));
        assert!(budget.after <= budget.limit);
    }
    #[test]
    fn native_squares_preserve_bytes_and_upload_order() {
        let small = fixture(256, 256, 33);
        let large = fixture(2100, 2100, 170);
        let (refs, receipt) = normalize(
            vec![small.clone(), large.clone()],
            20_000_000,
            &profile(false),
            96 << 20,
        )
        .unwrap();
        for ((reference, change), original) in refs.iter().zip(&receipt.images).zip([small, large])
        {
            assert_eq!(change.action, "keep");
            assert_eq!(
                STANDARD
                    .decode(reference.split_once(',').unwrap().1)
                    .unwrap(),
                original
            );
        }
    }
    #[test]
    fn passthrough_defers_pixel_decoding_but_resize_requires_valid_pixels() {
        let mut bytes = fixture(1024, 256, 33);
        let idat = bytes.windows(4).position(|tag| tag == b"IDAT").unwrap();
        // Break the compressed pixels while preserving the PNG header.
        bytes[idat + 4..idat + 6].fill(0);
        let src = inspect(bytes.clone()).unwrap();
        assert!(decode_reference(&src).is_err());

        let mut deploy = profile(false);
        let (refs, receipt) = normalize(vec![bytes.clone()], 1_048_576, &deploy, 96 << 20).unwrap();
        assert_eq!(receipt.images[0].action, "keep");
        assert_eq!(
            STANDARD.decode(refs[0].split_once(',').unwrap().1).unwrap(),
            bytes
        );

        for tier in &mut deploy.profile.tiers {
            tier.max_long_edge = 512;
            tier.native_quota = None;
        }
        assert!(matches!(
            normalize(vec![bytes], 1_048_576, &deploy, 96 << 20),
            Err((StatusCode::BAD_REQUEST, _))
        ));
    }

    #[test]
    fn wide_quota_keeps_order_and_exempts_regular_and_small_references() {
        let mut deploy = profile(false);
        deploy.profile.tiers = serde_json::from_value(serde_json::json!([{
            "name": "wide", "max_images": 16, "max_ratio": 4, "max_long_edge": 512,
            "max_output_pixels": 20_000_000,
            "native_quota": {"max_extra": 2, "exempt_ratio": 2, "max_long_edge": 1024}
        }]))
        .unwrap();
        let dims = [
            (1024, 256),
            (1024, 512),
            (128, 512),
            (256, 1024),
            (1024, 1024),
            (1024, 256),
            (1024, 512),
            (256, 1024),
        ];
        let files: Vec<_> = dims
            .iter()
            .enumerate()
            .map(|(i, &(w, h))| fixture(w, h, i as u8))
            .collect();
        let (refs, receipt) = normalize(files.clone(), 20_000_000, &deploy, 96 << 20).unwrap();
        let expected = [
            [1024, 256],
            [1024, 512],
            [128, 512],
            [256, 1024],
            [1024, 1024],
            [512, 128],
            [1024, 512],
            [128, 512],
        ];
        for (i, (change, size)) in receipt.images.iter().zip(expected).enumerate() {
            assert_eq!(change.effective, size);
            let raw = STANDARD.decode(refs[i].split_once(',').unwrap().1).unwrap();
            assert_eq!(
                image::load_from_memory(&raw).unwrap().to_luma8()[(0, 0)][0],
                i as u8
            );
            if change.original == size {
                assert_eq!(files[i], raw);
                assert_eq!(change.action, "keep");
            } else {
                assert_eq!(change.action, "resize");
                assert_eq!(change.reason, Some("wide_reference_quota"));
            }
        }
    }

    #[test]
    fn single_file_budget_tracks_profile_and_base64_envelope() {
        let file = 64usize << 20;
        let url_len = "data:image/jpeg;base64,".len() + file.div_ceil(3) * 4;
        for resident_encoder in [false, true] {
            let current = profile(resident_encoder).profile;
            assert_eq!(current.normalized_file_bytes, file);
            assert_eq!(
                file_budget("image/jpeg", current.reference_request_bytes.unwrap(), file),
                file
            );
        }
        assert_eq!(file_budget("image/jpeg", url_len, file), file);
        assert!(file_budget("image/jpeg", url_len - 1, file) < file);
    }

    #[test]
    fn native_square_prefers_original_then_lossless_bytes_before_resizing() {
        let deploy = profile(false);
        let width = 2304;
        let pixels = image::GrayImage::from_pixel(width, width, image::Luma([50]));
        let mut original = Vec::new();
        image::codecs::png::PngEncoder::new_with_quality(
            &mut original,
            image::codecs::png::CompressionType::Uncompressed,
            image::codecs::png::FilterType::NoFilter,
        )
        .write_image(pixels.as_raw(), width, width, image::ExtendedColorType::L8)
        .unwrap();

        let (refs, receipt) =
            normalize(vec![original.clone()], 1_048_576, &deploy, 96 << 20).unwrap();
        assert_eq!(receipt.images[0].action, "keep");
        assert_eq!(receipt.images[0].effective, [width, width]);
        assert_eq!(
            STANDARD.decode(refs[0].split_once(',').unwrap().1).unwrap(),
            original
        );

        let (refs, receipt) =
            normalize(vec![original.clone()], 1_048_576, &deploy, 1 << 20).unwrap();
        assert_eq!(receipt.images[0].action, "reencode");
        assert_eq!(receipt.images[0].reason, Some("worker_byte_budget"));
        let smaller_budget = refs[0].len() - 16;
        let decoded = STANDARD.decode(refs[0].split_once(',').unwrap().1).unwrap();
        assert_eq!(
            image::load_from_memory(&decoded).unwrap().into_luma8(),
            pixels
        );
        let (_, receipt) =
            normalize(vec![original.clone()], 1_048_576, &deploy, smaller_budget).unwrap();
        assert_eq!(receipt.images[0].action, "resize");
        assert_eq!(receipt.images[0].effective, [2048, 2048]);
        assert_eq!(receipt.images[0].reason, Some("worker_byte_budget"));
        assert_eq!(
            normalize(vec![original], 1_048_576, &deploy, 24)
                .err()
                .unwrap()
                .0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[test]
    fn checks_all_shapes_and_output_before_resizing() {
        let deploy = profile(false);
        for refs in [
            vec![fixture(513, 128, 0)],
            vec![fixture(256, 256, 10), fixture(128, 513, 50)],
        ] {
            assert_eq!(
                normalize(refs, 20_000_000, &deploy, 96 << 20)
                    .err()
                    .unwrap()
                    .0,
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            normalize(vec![fixture(256, 256, 0)], 20_000_001, &deploy, 96 << 20)
                .err()
                .unwrap()
                .0,
            StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            normalize(vec![fixture(64, 64, 0)], 1_048_576, &deploy, 96 << 20)
                .err()
                .unwrap()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            normalize(vec![fixture(256, 256, 0)], 1_048_576, &deploy, 20)
                .err()
                .unwrap()
                .0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }
    #[test]
    fn only_transport_aware_workers_match_the_guaranteed_profile() {
        let raw = b"same mounted profile";
        assert_eq!(
            capability_digest(raw, false, false),
            format!("{:x}", Sha256::digest(raw))
        );
        assert_ne!(
            capability_digest(raw, false, false),
            capability_digest(raw, true, false)
        );
    }

    #[test]
    fn exact_image_budget_includes_metadata_and_largest_candidate() {
        for count in [1, 16] {
            let mut req: NvCreateImageRequest = serde_json::from_value(serde_json::json!({
                "model":"minimax-h3-image", "prompt":"a", "n":10, "stream":true,
                "nvext":{"negative_prompt": r#"a"b\c"#.repeat(128)}
            }))
            .unwrap();
            req.extra_args = Some(serde_json::Map::from_iter([(
                PROFILE_KEY.to_string(),
                "digest".into(),
            )]));
            let available = reference_space(&mut req, count, 8192).unwrap();
            assert!(req.input_reference.is_none());
            assert_eq!(req.n, Some(10));
            assert_eq!(req.stream, Some(true));
            assert!(req.nvext.as_ref().unwrap().seed.is_none());
            let mut refs = vec!["x".to_string(); count];
            refs[0] = "x".repeat(available - count + 1);
            req.input_reference = Some(refs);
            check_serialized_size(&req, 8192).unwrap();
            req.n = Some(1);
            req.stream = Some(false);
            req.nvext.as_mut().unwrap().seed = Some(i64::MIN);
            assert_eq!(remaining_serialized_bytes(&req, 8192).unwrap(), 0);
        }
    }

    #[test]
    fn minimum_png_preserves_sixteen_bit_alpha_and_fits_any_entropy() {
        use image::{ImageBuffer, Rgba};
        let mut rng = 0x13572468u32;
        let image: ImageBuffer<Rgba<u16>, _> = ImageBuffer::from_fn(2048, 512, |_, _| {
            Rgba(std::array::from_fn(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 16) as u16
            }))
        });
        let image = DynamicImage::ImageRgba16(image);
        let mut deploy = profile(false);
        let tier = &mut deploy.profile.tiers[0];
        tier.max_ratio = 4;
        tier.budget_fallback_long_edge = Some(1024);
        let encoded = pack_transformed(
            &image,
            [2048, 512],
            false,
            tier,
            uri_bytes(SAFE_FILE_BYTES),
            SAFE_FILE_BYTES,
            false,
        )
        .unwrap();
        assert_eq!(encoded.dims, [512, 128]);
        assert!(encoded.bytes.len() <= SAFE_FILE_BYTES);
        let pixels = image::load_from_memory(&encoded.bytes).unwrap();
        assert_eq!(pixels.color(), image::ColorType::Rgba16);
        assert_eq!(
            pixels.to_rgba16(),
            image.thumbnail_exact(512, 128).to_rgba16()
        );
    }

    #[test]
    fn growing_first_image_reserves_intact_later_reference_bytes() {
        let mut deploy = profile(false);
        deploy.profile.tiers[0].max_long_edge = 2048;
        let side = 1024;
        let mut rng = 0x8a56bc4du32;
        let pixels = image::RgbImage::from_fn(side, side, |_, _| {
            image::Rgb(std::array::from_fn(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                (rng >> 24) as u8
            }))
        });
        let mut jpeg = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 15);
        encoder
            .set_exif_metadata(vec![
                73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
            ])
            .unwrap();
        encoder.encode_image(&pixels).unwrap();
        let mut last = Vec::new();
        image::codecs::png::PngEncoder::new_with_quality(
            &mut last,
            image::codecs::png::CompressionType::Uncompressed,
            image::codecs::png::FilterType::NoFilter,
        )
        .write_image(pixels.as_raw(), side, side, image::ExtendedColorType::Rgb8)
        .unwrap();
        let wire = uri_bytes(last.len()) + uri_bytes(SAFE_FILE_BYTES);
        let (refs, receipt) =
            normalize(vec![jpeg, last.clone()], 1_048_576, &deploy, wire).unwrap();
        assert_eq!(receipt.images[0].action, "orient");
        assert!(refs[0].starts_with("data:image/jpeg;base64,"));
        assert_eq!(receipt.images[1].action, "keep");
        assert_eq!(
            STANDARD.decode(refs[1].split_once(',').unwrap().1).unwrap(),
            last
        );
        assert!(refs.iter().map(String::len).sum::<usize>() <= wire);
    }

    #[test]
    fn applies_exif_before_emitting_an_orientation_free_jpeg() {
        let mut jpeg = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new(&mut jpeg);
        // TIFF IFD0 contains orientation 6 (rotate 90 degrees clockwise).
        enc.set_exif_metadata(vec![
            73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ])
        .unwrap();
        let original = image::GrayImage::from_fn(128, 128, |x, _| {
            image::Luma([if x < 64 { 20 } else { 220 }])
        });
        enc.write_image(original.as_raw(), 128, 128, image::ExtendedColorType::L8)
            .unwrap();
        let (refs, receipt) = normalize(vec![jpeg], 1_048_576, &profile(false), 96 << 20).unwrap();
        assert_eq!(receipt.images[0].action, "orient");
        assert_eq!(receipt.images[0].orientation, 6);
        let raw = STANDARD
            .decode(refs[0].strip_prefix("data:image/jpeg;base64,").unwrap())
            .unwrap();
        let output = image::load_from_memory(&raw).unwrap().into_luma8();
        assert!(output[(32, 16)][0] < 30 && output[(32, 110)][0] > 200);
    }

    #[tokio::test]
    async fn fetches_a_reference_once_and_passes_the_worker_inline_bytes() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bytes = fixture(160, 160, 75);
        let served = bytes.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0; 1024];
            stream.read(&mut request).await.unwrap();
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        served.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            stream.write_all(&served).await.unwrap();
        });
        let mut deploy = profile(false);
        // Default H3 deployment disables outbound HTTP(S) reference fetching.
        assert_eq!(
            read_reference(format!("http://{addr}/swatch.png"), RAW_BYTES, &deploy)
                .await
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        // Explicitly enable remote URLs only for this local loopback transport test.
        deploy.policy.allow_remote_urls = true;
        deploy.policy.allow_direct_ip = true;
        deploy.policy.allow_direct_port = true;
        deploy.policy.allow_private_ips = true;
        deploy.client = deploy.policy.build_http_client().unwrap();
        let fetched = read_reference(format!("http://{addr}/swatch.png"), RAW_BYTES, &deploy)
            .await
            .unwrap();
        server.await.unwrap();
        let (refs, _) = normalize(vec![fetched], 1_048_576, &deploy, 96 << 20).unwrap();
        assert_eq!(
            STANDARD
                .decode(refs[0].strip_prefix("data:image/png;base64,").unwrap())
                .unwrap(),
            bytes
        );
    }

    #[tokio::test]
    async fn unfinished_uploads_do_not_limit_other_image_requests() {
        use axum::{body::Body, http::Request};
        use bytes::Bytes;
        use tower::ServiceExt;

        let service = super::super::service_v2::HttpService::builder()
            .build()
            .unwrap();
        let (_, router) = super::super::openai::images_router(service.state_clone(), None);
        let mut uploads = Vec::new();
        // Poll each handler until it is waiting for body bytes. Keep the futures
        // alive while sending the next request, without relying on scheduler timing.
        for (path, content_type) in [
            ("/v1/images/generations", "application/json"),
            ("/v1/images/edits", "application/json"),
            ("/v1/images/edits", "multipart/form-data; boundary=test"),
            ("/v1/images/generations", "application/json"),
            ("/v1/images/edits", "application/json"),
        ] {
            let stream = futures::stream::pending::<Result<Bytes, std::io::Error>>();
            let request = Request::post(path)
                .header("content-type", content_type)
                .body(Body::from_stream(stream))
                .unwrap();
            let mut upload = Box::pin(router.clone().oneshot(request));
            assert!(futures::poll!(&mut upload).is_pending());
            uploads.push(upload);
        }

        // The test frontend is ready but its model registry is empty. A 404
        // means the request reached model lookup after admission.
        let profile = deployment().unwrap();
        let mut busy = profile.map(|deploy| {
            let count = u32::try_from(deploy.preprocessors.available_permits()).unwrap();
            deploy.preprocessors.try_acquire_many(count).unwrap()
        });
        for (path, body) in [
            (
                "/v1/images/generations",
                r#"{"model":"other","prompt":"draw"}"#,
            ),
            (
                "/v1/images/edits",
                r#"{"model":"other","prompt":"edit","input_reference":"https://example.test/ref.png"}"#,
            ),
            (
                "/v1/images/generations",
                r#"{"model":"minimax-h3-image","prompt":"draw","size":"1024x1024"}"#,
            ),
        ] {
            let request = Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap();
            // This must also fail if a reader queue is introduced instead of a 429.
            let response =
                tokio::time::timeout(Duration::from_secs(5), router.clone().oneshot(request))
                    .await
                    .unwrap()
                    .unwrap();
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path} {body}");
        }

        // With an enabled profile, a valid edit waits for any one slot and
        // finishes preprocessing while every other slot remains occupied.
        if let Some(occupied) = busy.as_mut() {
            let image = format!(
                "data:image/png;base64,{}",
                STANDARD.encode(fixture(128, 128, 4))
            );
            let mut edit = h3_image::normalize(
                serde_json::json!({
                    "model": h3_image::MODEL, "prompt": "edit", "size": "1024x1024", "input_reference": [image]
                })
                .as_object()
                .unwrap()
                .clone(),
            )
            .unwrap();
            let mut pending = Box::pin(apply(&mut edit, None));
            assert!(futures::poll!(&mut pending).is_pending());
            drop(occupied.split(1).unwrap());
            let receipt = tokio::time::timeout(Duration::from_secs(5), pending)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(receipt.images.len(), 1);
        }
    }

    #[test]
    fn preprocessing_concurrency_accepts_positive_counts_and_defaults_to_16() {
        let slots = preprocessors(Err(std::env::VarError::NotPresent)).unwrap();
        let all = slots.try_acquire_many(16).unwrap();
        assert!(slots.try_acquire().is_err());
        drop(all);
        assert_eq!(
            preprocessors(Ok("3".into())).unwrap().available_permits(),
            3
        );
        for invalid in ["", "0", "-1", "abc", "4294967296"] {
            assert!(preprocessors(Ok(invalid.into())).is_err());
        }
    }

    #[test]
    fn preview_workers_accepts_bounded_positive_counts_and_defaults_to_4() {
        assert_eq!(
            preview_workers(Err(std::env::VarError::NotPresent)).unwrap(),
            DEFAULT_PREVIEW_WORKERS
        );
        for valid in ["1", "2", "4", "16"] {
            assert_eq!(
                preview_workers(Ok(valid.into())).unwrap(),
                valid.parse::<usize>().unwrap()
            );
        }
        for invalid in ["", "0", "-1", "17", "abc"] {
            assert!(preview_workers(Ok(invalid.into())).is_err());
        }
    }

    #[test]
    fn small_jpeg_preview_uses_passthrough_fast_path_without_reencoding() {
        let img = image::RgbImage::from_fn(1365, 1024, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 88)
            .encode_image(&img)
            .unwrap();
        let source = inspect(jpeg.clone()).unwrap();
        let (preview, timing) =
            make_preview_with_mode(&source, PreviewResizeMode::TwoStageLanczos3).unwrap();
        assert!(timing.fast_path);
        assert_eq!(preview.displayed_size, [1365, 1024]);
        assert_eq!(preview.preview_size, [1365, 1024]);
        let decoded = STANDARD
            .decode(preview.image_url.strip_prefix("data:image/jpeg;base64,").unwrap())
            .unwrap();
        assert_eq!(decoded, jpeg);
    }

    #[test]
    fn exif_rotated_small_jpeg_preview_still_applies_orientation() {
        let mut jpeg = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 90);
        // TIFF IFD0 orientation 6 (rotate 90 degrees clockwise).
        enc.set_exif_metadata(vec![
            73, 73, 42, 0, 8, 0, 0, 0, 1, 0, 18, 1, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ])
        .unwrap();
        let original = image::RgbImage::from_fn(256, 128, |x, _| {
            if x < 128 {
                image::Rgb([20, 20, 20])
            } else {
                image::Rgb([230, 230, 230])
            }
        });
        enc.encode_image(&original).unwrap();
        let source = inspect(jpeg).unwrap();
        assert_eq!(source.dims, [128, 256]);
        let (preview, timing) =
            make_preview_with_mode(&source, PreviewResizeMode::TwoStageLanczos3).unwrap();
        assert!(!timing.fast_path);
        assert_eq!(preview.displayed_size, [128, 256]);
        assert_eq!(preview.preview_size, [1024, 2048]);
        let raw = STANDARD
            .decode(preview.image_url.strip_prefix("data:image/jpeg;base64,").unwrap())
            .unwrap();
        let output = image::load_from_memory(&raw).unwrap().into_rgb8();
        assert_eq!(output.dimensions(), (1024, 2048));
        assert!(output[(512, 256)][0] < 40 && output[(512, 1792)][0] > 210);
    }

    #[test]
    fn short_edge_preview_matches_official_visual_tokens_across_ratios() {
        let cases = [
            ([512, 512], [1024, 1024], 1026),
            ([768, 512], [1536, 1024], 1538),
            ([1024, 768], [1365, 1024], 1378),
            ([2048, 1024], [2048, 1024], 2050),
            ([4096, 1024], [4096, 1024], 4098),
            ([4096, 4096], [1024, 1024], 1026),
        ];
        for (input, expected_dims, expected_tokens) in cases {
            let planned = plan_preview_targets(&[input], true, DEFAULT_PREVIEW_MAX_VISUAL_TOKENS);
            assert_eq!(planned[0], expected_dims, "input={input:?}");
            assert_eq!(
                preview_tokens_for_dims(planned[0]),
                expected_tokens,
                "input={input:?}"
            );
        }
    }

    #[test]
    fn preview_budget_preserves_sixteen_21x9_and_bounds_ultrawide_batches() {
        // 16 x 21:9 (2389x1024 = 2402 tok each, sum = 38,432 <= 38,500) -> 0 compression.
        let wide_21x9 = vec![[2389, 1024]; 16];
        let planned_21x9 =
            plan_preview_targets(&wide_21x9, true, DEFAULT_PREVIEW_MAX_VISUAL_TOKENS);
        assert_eq!(planned_21x9, wide_21x9);
        assert_eq!(
            planned_21x9
                .iter()
                .copied()
                .map(preview_tokens_for_dims)
                .sum::<u64>(),
            38_432
        );

        // 16 x 4:1 (65,568 raw tok) -> compressed strictly <= 38,500 while keeping >= 256 short edge.
        let extreme_4x1 = vec![[4096, 1024]; 16];
        let planned_4x1 =
            plan_preview_targets(&extreme_4x1, true, DEFAULT_PREVIEW_MAX_VISUAL_TOKENS);
        let total_4x1: u64 = planned_4x1
            .iter()
            .copied()
            .map(preview_tokens_for_dims)
            .sum();
        assert!(total_4x1 <= DEFAULT_PREVIEW_MAX_VISUAL_TOKENS, "total={total_4x1}");
        assert!(total_4x1 >= 36_000, "should not over-compress: total={total_4x1}");
        assert!(planned_4x1.iter().all(|d| d[0].min(d[1]) >= MIN_PREVIEW_SHORT_EDGE));

        // Mixed 8 x 4:3 + 8 x 4:1 (43,808 raw tok) -> compresses ONLY the 4:1 ultra-wide refs,
        // preserving all 8 normal 4:3 refs untouched at 1365x1024.
        let mut mixed = vec![[1024, 768]; 8];
        mixed.extend(vec![[4096, 1024]; 8]);
        let planned_mixed =
            plan_preview_targets(&mixed, true, DEFAULT_PREVIEW_MAX_VISUAL_TOKENS);
        let total_mixed: u64 = planned_mixed
            .iter()
            .copied()
            .map(preview_tokens_for_dims)
            .sum();
        assert!(total_mixed <= DEFAULT_PREVIEW_MAX_VISUAL_TOKENS, "total={total_mixed}");
        for (idx, dims) in planned_mixed.iter().take(8).enumerate() {
            assert_eq!(*dims, [1365, 1024], "normal 4:3 image {idx} should stay untouched");
        }
        assert!(
            planned_mixed.iter().skip(8).any(|d| d[1] < 1024),
            "ultra-wide 4:1 images should absorb the budget reduction"
        );
    }

    #[test]
    fn parallel_previews_preserve_upload_order_across_workers() {
        let sources: Vec<Source> = (0..16u8)
            .map(|i| inspect(fixture(1536, 768, i * 15)).unwrap())
            .collect();
        let (serial, _) = build_previews(&sources, None, PreviewResizeMode::TwoStageLanczos3)
            .unwrap();
        for workers in [2, 4] {
            let pool = build_preview_pool(workers).unwrap();
            let (parallel, _) =
                build_previews(&sources, pool.as_ref(), PreviewResizeMode::TwoStageLanczos3)
                    .unwrap();
            assert_eq!(parallel.len(), serial.len());
            for (idx, (a, b)) in serial.iter().zip(&parallel).enumerate() {
                assert_eq!(a.displayed_size, b.displayed_size, "mismatch at index {idx}");
                assert_eq!(a.image_url, b.image_url, "order/content mismatch at index {idx}");
            }
        }
    }

    #[test]
    fn parallel_pixel_budget_matches_serial_output_exactly() {
        let mut deploy_serial = profile_with_workers(true, 1);
        let mut deploy_parallel = profile_with_workers(true, 4);
        deploy_serial.profile.max_effective_reference_pixels = Some(7_000_000);
        deploy_parallel.profile.max_effective_reference_pixels = Some(7_000_000);
        let files = vec![
            fixture(2048, 2048, 20),
            fixture(2048, 2048, 100),
            fixture(2048, 2048, 180),
        ];
        let (refs_s, receipt_s) =
            normalize(files.clone(), 20_000_000, &deploy_serial, 96 << 20).unwrap();
        let (refs_p, receipt_p) =
            normalize(files, 20_000_000, &deploy_parallel, 96 << 20).unwrap();
        assert_eq!(refs_s, refs_p);
        assert_eq!(
            receipt_s.images.iter().map(|c| c.effective).collect::<Vec<_>>(),
            receipt_p.images.iter().map(|c| c.effective).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore = "Manual release benchmark for H3 preview & admission latency"]
    fn bench_preview_and_admission_fixtures() {
        use std::path::PathBuf;

        let dir = PathBuf::from(
            std::env::var("H3_BENCH_FIXTURE_DIR")
                .expect("Set H3_BENCH_FIXTURE_DIR to fixture directory"),
        );
        let mode = std::env::var("H3_BENCH_MODE").unwrap_or_else(|_| "workers".into());
        let workers: usize = std::env::var("H3_BENCH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        let sample_dir = std::env::var("H3_BENCH_SAMPLE_DIR").ok().map(PathBuf::from);
        if let Some(ref sdir) = sample_dir {
            std::fs::create_dir_all(sdir).unwrap();
        }

        let raw_16: Vec<Vec<u8>> = (1..=16)
            .map(|i| std::fs::read(dir.join(format!("ref-{i:02}.jpg"))).unwrap())
            .collect();
        let small_1k = std::fs::read(dir.join("small-1k.jpg")).unwrap();
        let big_4k_png = std::fs::read(dir.join("big-4k.png")).unwrap();

        let rss_mib = || -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        l.strip_prefix("VmHWM:")
                            .and_then(|v| v.split_whitespace().next())
                            .and_then(|n| n.parse::<f64>().ok())
                            .map(|kb| kb / 1024.0)
                    })
                })
                .unwrap_or(0.0)
        };

        let decode_preview_rgb = |preview: &Preview| -> image::RgbImage {
            let b64 = preview
                .image_url
                .strip_prefix("data:image/jpeg;base64,")
                .unwrap();
            let raw = STANDARD.decode(b64).unwrap();
            image::load_from_memory(&raw).unwrap().into_rgb8()
        };

        let psnr_mae = |a: &image::RgbImage, b: &image::RgbImage| -> (f64, f64) {
            assert_eq!(a.dimensions(), b.dimensions());
            let mut mse_sum = 0.0f64;
            let mut mae_sum = 0.0f64;
            let n = (a.as_raw().len()) as f64;
            for (&pa, &pb) in a.as_raw().iter().zip(b.as_raw().iter()) {
                let diff = (pa as f64) - (pb as f64);
                mse_sum += diff * diff;
                mae_sum += diff.abs();
            }
            let mse = mse_sum / n;
            let psnr = if mse <= 1e-12 {
                99.99
            } else {
                10.0 * (255.0_f64 * 255.0 / mse).log10()
            };
            (psnr, mae_sum / n)
        };

        if mode == "algo" {
            let sources: Vec<Source> = raw_16
                .iter()
                .cloned()
                .map(inspect)
                .collect::<Result<_, _>>()
                .unwrap();
            let png_src = inspect(big_4k_png).unwrap();
            let modes = [
                ("lanczos3_single", PreviewResizeMode::Lanczos3Single),
                ("two_stage_lanczos3", PreviewResizeMode::TwoStageLanczos3),
                ("two_stage_catmull_rom", PreviewResizeMode::TwoStageCatmullRom),
                ("thumbnail_exact", PreviewResizeMode::ThumbnailExact),
            ];
            let mut ref_16_rgb: Vec<image::RgbImage> = Vec::new();
            let mut ref_png_rgb: Option<image::RgbImage> = None;
            let mut report = Vec::new();
            for (name, rmode) in modes {
                let t0 = Instant::now();
                let (previews, timings) = build_previews(&sources, None, rmode).unwrap();
                let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let decode_ms = timings.iter().map(|t| t.decode_us).sum::<u64>() as f64 / 1000.0;
                let resize_ms = timings.iter().map(|t| t.resize_us).sum::<u64>() as f64 / 1000.0;
                let encode_ms = timings.iter().map(|t| t.encode_us).sum::<u64>() as f64 / 1000.0;
                let b64_ms = timings.iter().map(|t| t.b64_us).sum::<u64>() as f64 / 1000.0;
                let jpeg_bytes: usize = previews
                    .iter()
                    .map(|p| {
                        STANDARD
                            .decode(p.image_url.strip_prefix("data:image/jpeg;base64,").unwrap())
                            .unwrap()
                            .len()
                    })
                    .sum();

                let tp = Instant::now();
                let (png_prev, png_t) = make_preview_with_mode(&png_src, rmode).unwrap();
                let png_ms = tp.elapsed().as_secs_f64() * 1000.0;

                if let Some(ref sdir) = sample_dir {
                    let ref01_bytes = STANDARD
                        .decode(
                            previews[0]
                                .image_url
                                .strip_prefix("data:image/jpeg;base64,")
                                .unwrap(),
                        )
                        .unwrap();
                    std::fs::write(sdir.join(format!("ref-01-{name}.jpg")), ref01_bytes).unwrap();
                    let png_bytes = STANDARD
                        .decode(
                            png_prev
                                .image_url
                                .strip_prefix("data:image/jpeg;base64,")
                                .unwrap(),
                        )
                        .unwrap();
                    std::fs::write(sdir.join(format!("big-4k-{name}.jpg")), png_bytes).unwrap();
                }

                let decoded_16: Vec<image::RgbImage> =
                    previews.iter().map(decode_preview_rgb).collect();
                let decoded_png = decode_preview_rgb(&png_prev);
                let (avg_psnr_16, min_psnr_16, avg_mae_16, png_psnr, png_mae) =
                    if ref_16_rgb.is_empty() {
                        ref_16_rgb = decoded_16;
                        ref_png_rgb = Some(decoded_png);
                        (99.99, 99.99, 0.0, 99.99, 0.0)
                    } else {
                        let mut psnrs = Vec::with_capacity(16);
                        let mut maes = Vec::with_capacity(16);
                        for (a, b) in ref_16_rgb.iter().zip(&decoded_16) {
                            let (p, m) = psnr_mae(a, b);
                            psnrs.push(p);
                            maes.push(m);
                        }
                        let avg_p = psnrs.iter().sum::<f64>() / psnrs.len() as f64;
                        let min_p = psnrs.iter().copied().fold(f64::INFINITY, f64::min);
                        let avg_m = maes.iter().sum::<f64>() / maes.len() as f64;
                        let (pp, pm) = psnr_mae(ref_png_rgb.as_ref().unwrap(), &decoded_png);
                        (avg_p, min_p, avg_m, pp, pm)
                    };

                report.push(serde_json::json!({
                    "mode": name,
                    "preview_16x8k_total_ms": total_ms,
                    "decode_ms": decode_ms,
                    "resize_ms": resize_ms,
                    "encode_ms": encode_ms,
                    "b64_ms": b64_ms,
                    "jpeg_bytes": jpeg_bytes,
                    "psnr_16x8k_avg_db": avg_psnr_16,
                    "psnr_16x8k_min_db": min_psnr_16,
                    "mae_16x8k_avg": avg_mae_16,
                    "big_4k_png_total_ms": png_ms,
                    "big_4k_png_resize_ms": png_t.resize_us as f64 / 1000.0,
                    "big_4k_png_psnr_db": png_psnr,
                    "big_4k_png_mae": png_mae,
                }));
            }
            println!(
                "BENCH_ALGO_JSON={}",
                serde_json::json!({
                    "turbojpeg_available": crate::preprocessor::media::libjpeg_turbo_available(),
                    "modes": report,
                    "vm_hwm_mib": rss_mib(),
                })
            );
            return;
        }

        // Concurrency sweep mode (clean per-process VmHWM)
        let deploy = profile_with_workers(true, workers);
        let pool = deploy.preview_pool.as_ref();

        let t0 = Instant::now();
        let sources = map_owned_parallel(pool, raw_16, inspect).unwrap();
        let inspect_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t_prev = Instant::now();
        let (previews, timings) =
            build_previews(&sources, pool, PreviewResizeMode::TwoStageLanczos3).unwrap();
        let preview_wall_ms = t_prev.elapsed().as_secs_f64() * 1000.0;

        // Verify order preservation via displayed_size sequence
        let expected_sizes: Vec<[u32; 2]> = sources.iter().map(|s| s.dims).collect();
        let actual_sizes: Vec<[u32; 2]> = previews.iter().map(|p| p.displayed_size).collect();
        assert_eq!(expected_sizes, actual_sizes);

        let small_src = inspect(small_1k).unwrap();
        let ts = Instant::now();
        let (_, small_t) =
            make_preview_with_mode(&small_src, PreviewResizeMode::TwoStageLanczos3).unwrap();
        let small_ms = ts.elapsed().as_secs_f64() * 1000.0;

        let png_src = inspect(big_4k_png).unwrap();
        let tp = Instant::now();
        let _ = make_preview_with_mode(&png_src, PreviewResizeMode::TwoStageLanczos3).unwrap();
        let png_ms = tp.elapsed().as_secs_f64() * 1000.0;

        let tn = Instant::now();
        let (_, receipt) = normalize_sources(sources, 20_000_000, &deploy, 96 << 20).unwrap();
        let admit_ms = tn.elapsed().as_secs_f64() * 1000.0;
        let resized_count = receipt.images.iter().filter(|c| c.action == "resize").count();

        println!(
            "BENCH_WORKERS_JSON={}",
            serde_json::json!({
                "workers": workers,
                "turbojpeg_available": crate::preprocessor::media::libjpeg_turbo_available(),
                "inspect_16x8k_ms": inspect_ms,
                "preview_16x8k_wall_ms": preview_wall_ms,
                "preview_16x8k_decode_cpu_ms": timings.iter().map(|t| t.decode_us).sum::<u64>() as f64 / 1000.0,
                "preview_16x8k_resize_cpu_ms": timings.iter().map(|t| t.resize_us).sum::<u64>() as f64 / 1000.0,
                "preview_16x8k_encode_cpu_ms": timings.iter().map(|t| t.encode_us).sum::<u64>() as f64 / 1000.0,
                "preview_16x8k_b64_cpu_ms": timings.iter().map(|t| t.b64_us).sum::<u64>() as f64 / 1000.0,
                "preview_small_1k_ms": small_ms,
                "preview_small_1k_fast_path": small_t.fast_path,
                "preview_big_4k_png_ms": png_ms,
                "admit_16x8k_ms": admit_ms,
                "admit_resized_count": resized_count,
                "vm_hwm_mib": rss_mib(),
            })
        );
    }
}
