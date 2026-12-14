// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public image contract for the MiniMax-H3-Image deployment.
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::image_edits::malformed;
use super::openai::ErrorResponse;
use crate::protocols::openai::images::NvCreateImageRequest;

pub(super) const MODEL: &str = "minimax-h3-image";
pub(super) const AIGC_WATERMARK_KEY: &str = "h3_aigc_watermark";

pub(super) fn matches(model: Option<&str>) -> bool {
    model.is_some_and(|id| id.eq_ignore_ascii_case(MODEL))
}

pub(super) fn multipart_option(key: &str) -> bool {
    matches!(
        key,
        "area"
            | "aspect_ratio"
            | "disable_prompt_enhanced"
            | "seed"
            | "output_compression"
            | "stream"
            | "partial_images"
            | "aigc_watermark"
    )
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Options {
    size: Option<String>,
    area: Option<String>,
    aspect_ratio: Option<String>,
    disable_prompt_enhanced: Option<bool>,
    aigc_watermark: bool,
    seed: Option<i64>,
}

fn pair(text: &str, separator: char) -> Option<(u32, u32)> {
    let (left, right) = text.split_once(separator)?;
    let positive = |v: &str| {
        if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        v.parse::<u32>().ok().filter(|n| *n > 0)
    };
    Some((positive(left)?, positive(right)?))
}

pub(super) fn parse_explicit_size(size: &str) -> Result<(u32, u32), ErrorResponse> {
    let dims = pair(size, 'x').ok_or_else(|| malformed("size must be WIDTHxHEIGHT"))?;
    let (w, h) = (u64::from(dims.0), u64::from(dims.1));
    if !(655_360..=20_000_000).contains(&(w * h)) || w.max(h) > 3 * w.min(h) {
        return Err(malformed(
            "H3 size requires 655360..20000000 pixels and aspect ratio 1:3..3:1",
        ));
    }
    Ok(dims)
}

pub(super) fn parse_aspect_ratio(ratio: &str) -> Result<(u32, u32), ErrorResponse> {
    pair(ratio, ':')
        .filter(|&(x, y)| x <= 300 && y <= 300 && x.max(y) <= 3 * x.min(y))
        .ok_or_else(|| malformed("aspect_ratio must be X:Y (1..300, 1:3 to 3:1)"))
}

fn dimensions(options: &Options) -> Result<(u32, u32), ErrorResponse> {
    if let Some(size) = options.size.as_deref().filter(|s| *s != "auto") {
        if options.area.is_some() || options.aspect_ratio.is_some() {
            return Err(malformed(
                "Explicit size cannot be combined with area or aspect_ratio",
            ));
        }
        return parse_explicit_size(size);
    }
    let (x, y) = options
        .aspect_ratio
        .as_deref()
        .and_then(|r| pair(r, ':'))
        .filter(|&(x, y)| x <= 300 && y <= 300 && x.max(y) <= 3 * x.min(y))
        .ok_or_else(|| {
            malformed(
                "Without prompt enhancement, supply size or an explicit X:Y ratio (1..300, 1:3 to 3:1)",
            )
        })?;
    // Official 1K presets use exact 2K / 2 dimensions (16px grid) so every aspect
    // ratio matches official MiniMax-H3-Image pixel dimensions and output_tokens.
    dimensions_from_ratio(options.area.as_deref(), x, y)
}

fn dimensions_from_ratio(area: Option<&str>, x: u32, y: u32) -> Result<(u32, u32), ErrorResponse> {
    if x == 0 || y == 0 || u64::from(x.max(y)) > 3 * u64::from(x.min(y)) {
        return Err(malformed(
            "H3 size requires 655360..20000000 pixels and aspect ratio 1:3..3:1",
        ));
    }
    let (side, half) = match area.unwrap_or("4K") {
        "1K" => (2048.0, true),
        "2K" => (2048.0, false),
        "4K" => (4096.0, false),
        _ => return Err(malformed("area must be 1K, 2K, or 4K")),
    };
    let grid = |a, b| ((side * (f64::from(a) / f64::from(b)).sqrt() / 32.0).round() as u32) * 32;
    let (w, h) = (grid(x, y), grid(y, x));
    let (w, h) = (w.min(3 * h), h.min(3 * w));
    let dims = if half { (w / 2, h / 2) } else { (w, h) };
    let (w, h) = (u64::from(dims.0), u64::from(dims.1));
    if !(655_360..=20_000_000).contains(&(w * h)) || w.max(h) > 3 * w.min(h) {
        return Err(malformed(
            "H3 size requires 655360..20000000 pixels and aspect ratio 1:3..3:1",
        ));
    }
    Ok(dims)
}

pub(super) fn preset_size(area: String, aspect_ratio: String) -> Result<String, ErrorResponse> {
    let (w, h) = dimensions(&Options {
        area: Some(area),
        aspect_ratio: Some(aspect_ratio),
        ..Default::default()
    })?;
    Ok(format!("{w}x{h}"))
}

pub(super) fn preset_size_from_ratio(
    area: &str,
    x: u32,
    y: u32,
) -> Result<String, ErrorResponse> {
    let (w, h) = dimensions_from_ratio(Some(area), x, y)?;
    Ok(format!("{w}x{h}"))
}

pub(super) fn normalize(
    mut fields: Map<String, Value>,
) -> Result<NvCreateImageRequest, ErrorResponse> {
    let mut options = Map::new();
    for name in [
        "size",
        "area",
        "aspect_ratio",
        "disable_prompt_enhanced",
        "aigc_watermark",
        "seed",
    ] {
        if let Some(value) = fields.remove(name) {
            if value.is_null() {
                return Err(malformed("H3 parameters cannot be null"));
            }
            options.insert(name.to_owned(), value);
        }
    }
    let options: Options = serde_json::from_value(Value::Object(options))
        .map_err(|_| malformed("Invalid H3 parameter type"))?;
    if options.disable_prompt_enhanced == Some(false) {
        return Err(malformed(
            "Prompt enhancement is unavailable; omit disable_prompt_enhanced or set it to true",
        ));
    }
    let (w, h) = dimensions(&options)?;
    fields.insert("size".into(), json!(format!("{w}x{h}")));
    fields.insert("model".into(), json!(MODEL));
    if let Some(images) = fields.remove("images") {
        if fields.contains_key("input_reference") {
            return Err(malformed("Use either images or input_reference"));
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Reference {
            image_url: String,
        }
        let refs: Vec<Reference> = serde_json::from_value(images)
            .map_err(|_| malformed("images must be an array of image_url objects"))?;
        fields.insert(
            "input_reference".into(),
            Value::Array(
                refs.into_iter()
                    .map(|r| Value::String(r.image_url))
                    .collect(),
            ),
        );
    }
    for (key, default) in [
        ("output_format", json!("jpeg")),
        ("response_format", json!("b64_json")),
        ("output_compression", json!(95)),
    ] {
        fields.entry(key).or_insert(default);
    }
    if fields.get("output_format") == Some(&json!("jpg")) {
        fields.insert("output_format".into(), json!("jpeg"));
    }
    if fields.get("response_format") != Some(&json!("b64_json")) {
        return Err(malformed("H3 image responses require b64_json"));
    }
    if fields.iter().any(|(key, value)| {
        value.is_null()
            || !matches!(
                key.as_str(),
                "model"
                    | "prompt"
                    | "size"
                    | "n"
                    | "stream"
                    | "partial_images"
                    | "input_reference"
                    | "output_format"
                    | "response_format"
                    | "output_compression"
                    | "nvext"
            )
    }) {
        return Err(malformed("Unknown, unsupported or null H3 image parameter"));
    }
    if let Some(nvext) = fields.get("nvext") {
        let ext = nvext
            .as_object()
            .ok_or_else(|| malformed("nvext must be an object"))?;
        if ext.keys().any(|k| {
            !matches!(
                k.as_str(),
                "annotations"
                    | "negative_prompt"
                    | "num_inference_steps"
                    | "guidance_scale"
                    | "seed"
            )
        }) {
            return Err(malformed("Unsupported H3 nvext parameter"));
        }
    }
    if let Some(seed) = options.seed {
        let nvext = fields
            .entry("nvext")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| malformed("nvext must be an object"))?;
        if nvext.insert("seed".into(), json!(seed)).is_some() {
            return Err(malformed("Use either seed or nvext.seed"));
        }
    }
    let mut request: NvCreateImageRequest = serde_json::from_value(Value::Object(fields))
        .map_err(|_| malformed("Invalid H3 image request field or value"))?;
    let prompt = request.prompt.trim();
    if prompt.is_empty() || prompt.chars().count() > 32_000 {
        return Err(malformed("prompt must contain 1..32000 Unicode characters"));
    }
    if prompt.len() != request.prompt.len() {
        request.prompt = prompt.to_owned();
    }
    super::openai::validate_request_fields_generic(&request, "images")?;
    let count = request.n.unwrap_or(1);
    if request.partial_images.unwrap_or(0) != 0 {
        return Err(malformed("H3 requires partial_images=0"));
    }
    if request
        .nvext
        .as_ref()
        .and_then(|ext| ext.seed)
        .is_some_and(|seed| seed.checked_add(i64::from(count - 1)).is_none())
    {
        return Err(malformed("seed plus the last candidate index exceeds i64"));
    }
    let explicit_size = options.size.as_deref().is_some_and(|s| s != "auto");
    let area = if explicit_size {
        u64::from(w) * u64::from(h)
    } else {
        match options.area.as_deref().unwrap_or("4K") {
            "1K" => 1024u64.pow(2),
            "2K" => 2048u64.pow(2),
            _ => 4096u64.pow(2),
        }
    };
    let budget = if matches!(
        request.output_format,
        Some(crate::protocols::openai::images::ImageOutputFormat::Png)
    ) {
        20_000_000
    } else {
        80_000_000
    };
    if area * u64::from(count) > budget {
        return Err(malformed(
            "The requested candidates exceed the aggregate output pixel budget",
        ));
    }
    if let Some(refs) = &request.input_reference {
        if refs.len() > 16 || refs.iter().any(|r| !r.starts_with("data:image/")) {
            return Err(malformed(
                "Expected up to 16 data:image/ references; HTTP(S) URLs are disabled",
            ));
        }
    }
    if options.aigc_watermark {
        request
            .extra_args
            .get_or_insert_with(Default::default)
            .insert(AIGC_WATERMARK_KEY.into(), json!(true));
    }
    Ok(request)
}

/// H3-Image token usage emitted exclusively for `minimax-h3-image` responses
/// (single-image sync, multi-image sync, and SSE `*.completed` terminal event).
/// Other image models keep the standard `NvImagesResponse` wire format unchanged.
#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Usage {
    pub(super) generated_images: u32,
    pub(super) input_tokens: u64,
    pub(super) output_tokens: u64,
    pub(super) total_tokens: u64,
    pub(super) input_tokens_details: UsageDetails,
    pub(super) output_tokens_details: UsageDetails,
}

#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UsageDetails {
    pub(super) text_tokens: u64,
    pub(super) image_tokens: u64,
}

/// Input token totals accumulated before image generation across PE and reference admission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct InputUsage {
    pub(super) text_tokens: u64,
    pub(super) image_tokens: u64,
}

const MIN_OUTPUT_BILLING_AREA: u64 = 2048 * 2048;

fn round_half_even_div32(dim: u32) -> u64 {
    let q = u64::from(dim / 32);
    let r = dim % 32;
    if r > 16 || (r == 16 && q % 2 == 1) {
        q + 1
    } else {
        q
    }
}

/// Output image tokens for one delivered image at `WIDTHxHEIGHT`, aligned with
/// official MiniMax-H3-Image billing:
/// - `W * H >= 2048 * 2048` (2K and above): `round_half_even(W / 32) * round_half_even(H / 32)`.
/// - `W * H < 2048 * 2048` (e.g. 1K): proportionally scale `(W, H)` up to
///   area `2048 * 2048` first, then compute `round_half_even(W' / 32) * round_half_even(H' / 32)`
///   (`1024x1024` -> `4096`, `1408x768` -> `87 * 47 = 4089`).
pub(super) fn output_image_tokens_for_size(size: &str) -> u64 {
    let Some((w, h)) = pair(size, 'x') else {
        return 0;
    };
    let area = u64::from(w).saturating_mul(u64::from(h));
    if area == 0 {
        return 0;
    }
    if area < MIN_OUTPUT_BILLING_AREA {
        let scale = (MIN_OUTPUT_BILLING_AREA as f64 / area as f64).sqrt();
        let rw = (f64::from(w) * scale / 32.0).round_ties_even() as u64;
        let rh = (f64::from(h) * scale / 32.0).round_ties_even() as u64;
        return rw.saturating_mul(rh);
    }
    round_half_even_div32(w).saturating_mul(round_half_even_div32(h))
}

impl Usage {
    pub(super) fn from_totals(
        generated_images: u32,
        input_text: u64,
        input_image: u64,
        output_image: u64,
    ) -> Self {
        let input_tokens = input_text.saturating_add(input_image);
        Self {
            generated_images,
            input_tokens,
            output_tokens: output_image,
            total_tokens: input_tokens.saturating_add(output_image),
            input_tokens_details: UsageDetails {
                text_tokens: input_text,
                image_tokens: input_image,
            },
            output_tokens_details: UsageDetails {
                text_tokens: 0,
                image_tokens: output_image,
            },
        }
    }
}

pub(super) fn build_usage(input: InputUsage, size: &str, generated_images: u32) -> Usage {
    let output_image_tokens =
        u64::from(generated_images).saturating_mul(output_image_tokens_for_size(size));
    Usage::from_totals(
        generated_images,
        input.text_tokens,
        input.image_tokens,
        output_image_tokens,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocols::openai::{MediaDelivery, images::ImageOutputFormat};

    fn request(extra: Value) -> Result<NvCreateImageRequest, ErrorResponse> {
        let mut fields = Map::from_iter([
            ("model".into(), json!(MODEL)),
            ("prompt".into(), json!(" 猫 ")),
        ]);
        fields.extend(extra.as_object().unwrap().clone());
        normalize(fields)
    }

    #[test]
    fn direct_and_area_sizes() {
        for (fields, expected) in [
            (json!({"size":"5000x4000"}), "5000x4000"),
            (json!({"aspect_ratio":"16:9","area":"2K"}), "2720x1536"),
            (json!({"aspect_ratio":"16:9","size":"auto"}), "5472x3072"),
            (json!({"aspect_ratio":"1:1","area":"1K"}), "1024x1024"),
            (json!({"aspect_ratio":"16:9","area":"1K"}), "1360x768"),
            (json!({"aspect_ratio":"5:4","area":"1K"}), "1152x912"),
            (json!({"aspect_ratio":"4:3","area":"1K"}), "1184x880"),
        ] {
            let req = request(fields).unwrap();
            assert_eq!(req.size.as_deref(), Some(expected));
            assert_eq!(req.prompt, "猫");
            assert_eq!(req.response_format, Some(MediaDelivery::B64Json));
            assert_eq!(req.output_format, Some(ImageOutputFormat::Jpeg));
            assert_eq!(req.output_compression, Some(95));
        }

        // All 10 official 1K ratios match exact 2K/2 pixels and output_tokens.
        for (ratio, expected_size, expected_tokens) in [
            ("1:1", "1024x1024", 4096),
            ("5:4", "1152x912", 4104),
            ("4:3", "1184x880", 4070),
            ("3:2", "1248x832", 4056),
            ("16:9", "1360x768", 4080),
            ("21:9", "1568x672", 4116),
            ("4:5", "912x1152", 4104),
            ("3:4", "880x1184", 4070),
            ("2:3", "832x1248", 4056),
            ("9:16", "768x1360", 4080),
        ] {
            let actual = preset_size("1K".into(), ratio.into()).unwrap();
            assert_eq!(actual, expected_size);
            assert_eq!(output_image_tokens_for_size(&actual), expected_tokens);
        }
    }

    #[test]
    fn rejects_invalid_single_image_options() {
        for bad in [
            json!({"size":"5001x4000"}),
            json!({"size":"4096x1024"}),
            json!({"size":"1x1"}),
            json!({"size":"2048x2048","aspect_ratio":"auto"}),
            json!({"size":"2048x2048","area":"2K"}),
            json!({"area":"1K"}),
            json!({"aspect_ratio":"301:300"}),
            json!({"aspect_ratio":"3:0"}),
            json!({"size":"2048x2048","response_format":"url"}),
            json!({"size":"2048x2048","output_compression":101}),
            json!({"size":"2048x2048","disable_prompt_enhanced":false}),
            json!({"size":"2048x2048","n":11}),
            json!({"size":"2048x2048","n":0}),
            json!({"size":"2048x2048","partial_images":1}),
            json!({"size":"2048x2048","seed":1,"nvext":{"seed":1}}),
            json!({"size":"2048x2048","prompt":"猫".repeat(32001)}),
            json!({"size":"2048x2048","images":[{"file_id":"file1"}]}),
            json!({"size":"2048x2048","images":[{"image_url":"https://example.org/1.png"}]}),
            json!({"size":"2048x2048","images":[{"image_url":"http://example.org/1.png"}]}),
            json!({"size":"2048x2048","input_reference":["https://example.org/1.png"]}),
        ] {
            assert!(request(bad).is_err());
        }
    }

    #[test]
    fn candidate_count_pixel_budget_and_seed() {
        for n in [1, 2, 5, 10] {
            assert!(request(json!({"size":"1024x1024","n":n,"stream":true})).is_ok());
        }
        for fields in [
            json!({"size":"4096x4096","n":5}),
            json!({"size":"2048x2048","output_format":"png","n":5}),
            json!({"aspect_ratio":"2:1","area":"4K","n":5}),
            json!({"size":"2048x2048","seed":i64::MAX,"n":2}),
        ] {
            assert!(request(fields).is_err());
        }
        assert!(request(json!({"size":"5000x4000","output_format":"jpeg","n":4})).is_ok());
    }

    #[test]
    fn prompt_boundary_counts_unicode_characters() {
        let text = "猫".repeat(32_000);
        let result = request(json!({"size":"1280x512","prompt":format!(" {text} ")})).unwrap();
        assert_eq!(result.prompt, text);
    }

    #[test]
    fn other_image_models_keep_their_wire_contract() {
        use crate::http::service::openai::parse_image_json;
        let req = parse_image_json(
            "images",
            br#"{"model":"other","prompt":"x","size":"256x256","custom":1}"#,
        )
        .unwrap();
        assert_eq!(req.size.as_deref(), Some("256x256"));
        assert_eq!(req.response_format, None);
        assert_eq!(req.output_format, None);
        assert_eq!(req.passthrough["custom"], 1);
        assert!(
            parse_image_json(
                "images",
                br#"{"model":"other","prompt":"x","output_format":"jpg"}"#
            )
            .is_err()
        );
    }

    #[test]
    fn h3_json_preserves_fields_and_rejects_duplicate_keys_at_any_depth() {
        use crate::http::service::openai::parse_image_json;

        let body =
            r#"{"prompt":"draw","size":"1024x1024","nvext":{"seed":7},"model":"MiniMax-H3-Image"}"#;
        let parsed = parse_image_json("images", body.as_bytes()).unwrap();
        assert_eq!(parsed.nvext.unwrap().seed, Some(7));
        for duplicate in [
            body.replace(r#""prompt":"draw""#, r#""prompt":"draw","prompt":"edit""#),
            body.replace(r#""seed":7"#, r#""seed":7,"seed":8"#),
            body.replace(r#""nvext":{"seed":7}"#, r#""images":[{"image_url":"https://example.org/1","image_url":"https://example.org/2"}]"#),
        ] {
            assert_eq!(parse_image_json("images", duplicate.as_bytes()).unwrap_err().0, axum::http::StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn h3_aigc_watermark_propagates_to_extra_args_and_validates_type() {
        let on = request(json!({"size":"1024x1024","aigc_watermark":true})).unwrap();
        assert_eq!(
            on.extra_args
                .as_ref()
                .and_then(|m| m.get(AIGC_WATERMARK_KEY)),
            Some(&json!(true))
        );
        let off = request(json!({"size":"1024x1024","aigc_watermark":false})).unwrap();
        assert!(
            off.extra_args
                .as_ref()
                .and_then(|m| m.get(AIGC_WATERMARK_KEY))
                .is_none()
        );
        let omitted = request(json!({"size":"1024x1024"})).unwrap();
        assert!(omitted.extra_args.is_none());
        for bad in [
            json!({"size":"1024x1024","aigc_watermark":null}),
            json!({"size":"1024x1024","aigc_watermark":"true"}),
            json!({"size":"1024x1024","aigc_watermark":1}),
            json!({"size":"1024x1024","h3_aigc_watermark":true}),
        ] {
            assert!(request(bad).is_err());
        }
    }

    #[test]
    fn h3_aliases_and_order() {
        let req = request(json!({"size":"2048x2048","output_format":"jpg","seed":42,
            "images":[{"image_url":"data:image/png;base64,AAA="},{"image_url":"data:image/jpeg;base64,BBB="}]})).unwrap();
        assert_eq!(req.output_format, Some(ImageOutputFormat::Jpeg));
        assert_eq!(req.nvext.unwrap().seed, Some(42));
        assert_eq!(
            req.input_reference.unwrap(),
            ["data:image/png;base64,AAA=", "data:image/jpeg;base64,BBB="]
        );
        assert!(!matches(Some("MiniMax-H3-Image-Highspeed")));
    }

    #[test]
    fn h3_usage_computes_exact_pixel_tokens_and_emits_expected_fields() {
        assert_eq!(output_image_tokens_for_size("1024x1024"), 4096);
        assert_eq!(output_image_tokens_for_size("1408x768"), 4089);
        assert_eq!(output_image_tokens_for_size("2048x2048"), 4096);
        assert_eq!(output_image_tokens_for_size("2720x1536"), 4080);
        assert_eq!(output_image_tokens_for_size("3520x1184"), 4070);
        assert_eq!(output_image_tokens_for_size("2500x2000"), 4836);
        assert_eq!(output_image_tokens_for_size("4096x4096"), 16384);
        assert_eq!(output_image_tokens_for_size("5632x3072"), 16896);
        assert_eq!(output_image_tokens_for_size("5504x3096"), 16684);
        assert_eq!(output_image_tokens_for_size("4752x3608"), 16724);
        assert_eq!(output_image_tokens_for_size("5000x4000"), 19500);

        let usage = build_usage(
            InputUsage {
                text_tokens: 3593,
                image_tokens: 5508,
            },
            "1024x1024",
            2,
        );
        let value = serde_json::to_value(usage).unwrap();
        assert_eq!(
            value,
            json!({
                "generated_images": 2,
                "input_tokens": 9101,
                "output_tokens": 8192,
                "total_tokens": 17293,
                "input_tokens_details": {
                    "text_tokens": 3593,
                    "image_tokens": 5508
                },
                "output_tokens_details": {
                    "text_tokens": 0,
                    "image_tokens": 8192
                }
            })
        );

        // Verify H3 single-image serialization emits H3 usage while non-H3 stays unchanged.
        let mut resp = crate::protocols::openai::images::NvImagesResponse::empty();
        resp.created = 1;
        resp.size = Some("1024x1024".into());
        resp.output_format = Some(ImageOutputFormat::Jpeg);
        resp.data.push(crate::protocols::openai::images::ImageData {
            url: None,
            b64_json: Some("YWJj".into()),
            revised_prompt: Some("p".into()),
        });
        let non_h3: Value = serde_json::from_slice(&resp.to_json_vec().unwrap()).unwrap();
        assert!(non_h3["usage"].is_null());
        let h3_single: Value = serde_json::from_slice(
            &resp
                .to_json_vec_with_overrides(resp.size.as_deref(), Some(&usage))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(h3_single["usage"]["generated_images"], 2);
        assert_eq!(h3_single["usage"]["output_tokens_details"]["image_tokens"], 8192);
        assert_eq!(h3_single["data"][0]["size"], "1024x1024");
    }
}
