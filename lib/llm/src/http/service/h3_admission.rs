// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{io::Cursor, sync::LazyLock, time::Duration};

use axum::http::StatusCode;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{
    DynamicImage, ImageDecoder, ImageEncoder, ImageFormat, ImageReader, metadata::Orientation,
};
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
    policy.timeout = Some(Duration::from_secs(20));
    let client = policy.build_http_client().map_err(|e| e.to_string())?;
    Ok(Some(Deployment {
        profile,
        digest,
        policy,
        client,
        preprocessors: preprocessors(std::env::var("DYN_H3_EDIT_PREPROCESS_CONCURRENCY"))?,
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

async fn read_reference(
    reference: String,
    remaining: usize,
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
            "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
        ) {
            return Err(malformed("Expected an inline PNG, JPEG or WebP image"));
        }
        if b64.len() > remaining.div_ceil(3) * 4 {
            return Err(oversized());
        }
        let bytes = STANDARD
            .decode(b64)
            .map_err(|_| malformed("Invalid image Base64"))?;
        return if bytes.len() <= remaining {
            Ok(bytes)
        } else {
            Err(oversized())
        };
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
    if resp.content_length().is_some_and(|n| n > remaining as u64) {
        return Err(oversized());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|_| malformed("Could not read reference image"))?
    {
        if chunk.len() > remaining - bytes.len() {
            return Err(oversized());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

struct Source {
    encoded_dims: [u32; 2],
    bytes: Vec<u8>,
    format: ImageFormat,
    orientation: Orientation,
    dims: [u32; 2],
}
fn inspect(bytes: Vec<u8>) -> Result<Source, ErrorResponse> {
    let format = image::guess_format(&bytes)
        .ok()
        .filter(|f| matches!(f, ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP))
        .ok_or_else(|| {
            error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Expected PNG, JPEG or WebP image",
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

fn decode_reference(source: &Source) -> Result<DynamicImage, ErrorResponse> {
    let mut reader = ImageReader::with_format(Cursor::new(&source.bytes), source.format);
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits);
    reader
        .decode()
        .map_err(|_| malformed("Could not decode reference image"))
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
            let mut decoded = decode_reference(src)?;
            decoded.apply_orientation(src.orientation);
            let packed = pack_transformed(
                &decoded,
                targets[i],
                src.format == ImageFormat::Jpeg,
                tier,
                allowance,
                max_file,
                true,
            )?;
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

fn normalize(
    sources: Vec<Vec<u8>>,
    area: u64,
    deploy: &Deployment,
    wire_limit: usize,
) -> Result<(Vec<String>, Receipt), ErrorResponse> {
    let sources: Vec<Source> = sources.into_iter().map(inspect).collect::<Result<_, _>>()?;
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
            } else if repacked {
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

pub(super) async fn apply(
    request: &mut NvCreateImageRequest,
) -> Result<Option<Receipt>, ErrorResponse> {
    if !h3_image::matches(request.model.as_deref()) || request.input_reference.is_none() {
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
    let space = reference_space(request, refs.len(), wire_limit)?;
    let sources = tokio::time::timeout(Duration::from_secs(60), async {
        let mut sources = Vec::new();
        let mut remaining = RAW_BYTES;
        for reference in refs {
            let bytes = read_reference(reference, remaining, deploy).await?;
            remaining -= bytes.len();
            sources.push(bytes);
        }
        Ok::<_, ErrorResponse>(sources)
    })
    .await
    .map_err(|_| malformed("Reference fetch time budget exceeded"))??;
    let (refs, mut receipt) = tokio::task::spawn_blocking(move || {
        let _permit = compute;
        normalize(sources, size, deploy, space)
    })
    .await
    .map_err(|e| {
        ErrorMessage::internal_server_error_with_details("H3 preprocessing failed", e)
    })??;
    request.input_reference = Some(refs);
    check_serialized_size(request, wire_limit)?;
    receipt.preprocess_ms = start.elapsed().as_millis() as u64;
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
    fn profile(resident_encoder: bool) -> Deployment {
        let mut profile: Profile = serde_json::from_str(include_str!(
            "../../../../../examples/backends/vllm/omni/minimax-h3-image/tp2.json"
        ))
        .unwrap();
        if !resident_encoder {
            profile.max_effective_reference_pixels = None;
        }
        Deployment {
            profile,
            digest: "fixture".into(),
            policy: MediaFetcher::default(),
            client: reqwest::Client::new(),
            preprocessors: Semaphore::new(16),
        }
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
        // This test owns the loopback origin; keep the deployed fetch policy intact.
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
            let mut pending = Box::pin(apply(&mut edit));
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
}
