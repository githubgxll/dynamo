// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standalone MiniMax-H3-Image Context-IR endpoint (`POST /v1/h3_image_context_ir`).
//!
//! Runs the same T2I or Edit prompt enhancement model used by `/v1/images/generations`
//! and `/v1/images/edits`, returning `revised_prompt`, optional `aspect_ratio`,
//! and equivalent input-text token `usage` synchronously without invoking diffusion.

use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{
    h3_edit_pe, h3_image, h3_pe,
    image_edits::malformed,
    openai::{ErrorResponse, parse_json_request},
    service_v2,
};
use crate::protocols::common::metadata_upload::UniqueJsonValue;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ContextIrRequest {
    pub(super) prompt: String,
    pub(super) images: Option<Vec<String>>,
    pub(super) include_aspect_ratio: bool,
    pub(super) edit_target: String,
}

#[derive(Serialize, Debug, PartialEq, Eq)]
pub(super) struct ContextIrUsage {
    pub(super) total_tokens: u64,
    pub(super) input_tokens: u64,
}

#[derive(Serialize, Debug, PartialEq, Eq)]
pub(super) struct ContextIrResponse {
    pub(super) created: u64,
    pub(super) revised_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) aspect_ratio: Option<String>,
    pub(super) usage: ContextIrUsage,
    pub(super) request_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageInput {
    image_url: String,
}

pub(super) fn parse_request(body: &[u8]) -> Result<ContextIrRequest, ErrorResponse> {
    let UniqueJsonValue(Value::Object(fields)) =
        parse_json_request::<UniqueJsonValue>("h3_image_context_ir", body)
            .map_err(|_| malformed("Expected H3 Context-IR JSON object with unique keys"))?
    else {
        return Err(malformed("Expected an H3 Context-IR JSON object"));
    };
    validate_fields(fields)
}

fn validate_fields(mut fields: Map<String, Value>) -> Result<ContextIrRequest, ErrorResponse> {
    if fields.iter().any(|(key, value)| {
        value.is_null()
            || !matches!(
                key.as_str(),
                "model" | "prompt" | "images" | "size" | "aspect_ratio" | "area"
            )
    }) {
        return Err(malformed(
            "Unknown, unsupported or null H3 Context-IR parameter",
        ));
    }

    let model = fields
        .remove("model")
        .and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .ok_or_else(|| malformed("model is required and must be MiniMax-H3-Image"))?;
    if !h3_image::matches(Some(&model)) {
        return Err(malformed(
            "Unsupported model for /v1/h3_image_context_ir; only MiniMax-H3-Image is supported",
        ));
    }

    let raw_prompt = fields
        .remove("prompt")
        .and_then(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .ok_or_else(|| malformed("prompt is required and must be a string"))?;
    let trimmed = raw_prompt.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 32_000 {
        return Err(malformed("prompt must contain 1..32000 Unicode characters"));
    }
    let prompt = trimmed.to_owned();

    let images = if let Some(raw_images) = fields.remove("images") {
        let refs: Vec<ImageInput> = serde_json::from_value(raw_images)
            .map_err(|_| malformed("images must be an array of {image_url} objects"))?;
        if refs.is_empty() || refs.len() > 16 {
            return Err(malformed("images must contain 1..16 reference images"));
        }
        let urls: Vec<String> = refs.into_iter().map(|r| r.image_url).collect();
        if urls.iter().any(|u| !u.starts_with("data:image/")) {
            return Err(malformed(
                "Expected data:image/ base64 references; HTTP(S) URLs are disabled",
            ));
        }
        Some(urls)
    } else {
        None
    };

    let size = match fields.remove("size") {
        None => None,
        Some(Value::String(s)) => Some(s),
        Some(_) => return Err(malformed("size must be a string")),
    };
    let aspect_ratio = match fields.remove("aspect_ratio") {
        None => None,
        Some(Value::String(s)) => Some(s),
        Some(_) => return Err(malformed("aspect_ratio must be a string")),
    };
    let area = match fields.remove("area") {
        None => None,
        Some(Value::String(s)) => Some(s),
        Some(_) => return Err(malformed("area must be a string")),
    };

    let (include_aspect_ratio, edit_target) =
        if let Some(explicit_size) = size.as_deref().filter(|s| *s != "auto") {
            if aspect_ratio.is_some() || area.is_some() {
                return Err(malformed(
                    "Explicit size cannot be combined with area or aspect_ratio",
                ));
            }
            let (w, h) = h3_image::parse_explicit_size(explicit_size)?;
            (false, h3_edit_pe::canonical_ratio(w, h))
        } else {
            if let Some(level) = area.as_deref()
                && !matches!(level, "1K" | "2K" | "4K")
            {
                return Err(malformed("area must be 1K, 2K, or 4K"));
            }
            match aspect_ratio.as_deref() {
                None | Some("auto") => (true, "adaptive".to_owned()),
                Some(explicit_ratio) => {
                    h3_image::parse_aspect_ratio(explicit_ratio)?;
                    (false, explicit_ratio.to_owned())
                }
            }
        };

    Ok(ContextIrRequest {
        prompt,
        images,
        include_aspect_ratio,
        edit_target,
    })
}

fn build_response(
    output: h3_pe::ContextIrOutput,
    include_aspect_ratio: bool,
    request_id: String,
    created: u64,
) -> ContextIrResponse {
    ContextIrResponse {
        created,
        revised_prompt: output.revised_prompt,
        aspect_ratio: include_aspect_ratio.then_some(output.aspect_ratio),
        usage: ContextIrUsage {
            total_tokens: output.billable_input_tokens,
            input_tokens: output.billable_input_tokens,
        },
        request_id,
    }
}

pub(super) async fn execute(
    state: Arc<service_v2::State>,
    headers: &HeaderMap,
    request_id: String,
    req: ContextIrRequest,
) -> Result<Response, ErrorResponse> {
    let output = match req.images {
        None => h3_pe::expand_context_ir(state, headers, &request_id, &req.prompt).await?,
        Some(references) => {
            h3_edit_pe::expand_context_ir(
                state,
                headers,
                &request_id,
                &req.prompt,
                &req.edit_target,
                references,
            )
            .await?
        }
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let payload = build_response(output, req.include_aspect_ratio, request_id, created);
    Ok(Json(payload).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use serde_json::json;

    fn parse(value: Value) -> Result<ContextIrRequest, ErrorResponse> {
        parse_request(&serde_json::to_vec(&value).unwrap())
    }

    #[test]
    fn parses_t2i_and_edit_requests_with_ratio_rules() {
        let t2i_auto = parse(json!({
            "model": "MiniMax-H3-Image",
            "prompt": "  一只橘猫在窗台晒太阳  "
        }))
        .unwrap();
        assert_eq!(t2i_auto.prompt, "一只橘猫在窗台晒太阳");
        assert!(t2i_auto.images.is_none());
        assert!(t2i_auto.include_aspect_ratio);
        assert_eq!(t2i_auto.edit_target, "adaptive");

        let t2i_auto_explicit = parse(json!({
            "model": "minimax-h3-image",
            "prompt": "a cat",
            "size": "auto",
            "aspect_ratio": "auto",
            "area": "2K"
        }))
        .unwrap();
        assert!(t2i_auto_explicit.include_aspect_ratio);
        assert_eq!(t2i_auto_explicit.edit_target, "adaptive");

        let edit_ratio = parse(json!({
            "model": "MiniMax-H3-Image",
            "prompt": "replace cat with dog",
            "images": [
                {"image_url": "data:image/jpeg;base64,AAAA"},
                {"image_url": "data:image/png;base64,BBBB"}
            ],
            "aspect_ratio": "16:9",
            "area": "1K"
        }))
        .unwrap();
        assert_eq!(edit_ratio.images.as_ref().unwrap().len(), 2);
        assert!(!edit_ratio.include_aspect_ratio);
        assert_eq!(edit_ratio.edit_target, "16:9");

        let edit_size = parse(json!({
            "model": "MiniMax-H3-Image",
            "prompt": "keep background",
            "images": [{"image_url": "data:image/jpeg;base64,AAAA"}],
            "size": "2048x1024"
        }))
        .unwrap();
        assert!(!edit_size.include_aspect_ratio);
        assert_eq!(edit_size.edit_target, "2:1");
    }

    #[test]
    fn rejects_invalid_models_prompts_images_and_parameter_conflicts() {
        for bad in [
            json!({"model": "MiniMax-H3-Image-Highspeed", "prompt": "cat"}),
            json!({"model": "other", "prompt": "cat"}),
            json!({"prompt": "cat"}),
            json!({"model": "MiniMax-H3-Image"}),
            json!({"model": "MiniMax-H3-Image", "prompt": "   "}),
            json!({"model": "MiniMax-H3-Image", "prompt": "猫".repeat(32_001)}),
            json!({"model": "MiniMax-H3-Image", "prompt": "cat", "images": []}),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "images": vec![json!({"image_url": "data:image/jpeg;base64,AAAA"}); 17]
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "images": [{"image_url": "https://example.com/a.jpg"}]
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "images": [{"image_url": "http://example.com/a.jpg"}]
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "images": [{"image_url": "ftp://example.com/a.jpg"}]
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "images": [{"file_id": "123"}]
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "size": "2048x2048",
                "aspect_ratio": "auto"
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "size": "2048x2048",
                "area": "4K"
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "size": "512x512"
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "aspect_ratio": "4:1"
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "area": "8K"
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "n": 2
            }),
            json!({
                "model": "MiniMax-H3-Image",
                "prompt": "cat",
                "area": null
            }),
        ] {
            let err = parse(bad.clone()).expect_err(&format!("expected error for {bad}"));
            assert_eq!(err.0, StatusCode::BAD_REQUEST, "for {bad}");
        }

        // Duplicate keys must also be rejected.
        let dup = br#"{"model":"MiniMax-H3-Image","prompt":"a","prompt":"b"}"#;
        assert_eq!(parse_request(dup).unwrap_err().0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn response_serializes_aspect_ratio_only_when_auto() {
        let with_ratio = serde_json::to_value(build_response(
            h3_pe::ContextIrOutput {
                revised_prompt: "expanded prompt".into(),
                aspect_ratio: "3:2".into(),
                billable_input_tokens: 3489,
            },
            true,
            "req-123".into(),
            1_794_023_743,
        ))
        .unwrap();
        assert_eq!(
            with_ratio,
            json!({
                "created": 1_794_023_743,
                "revised_prompt": "expanded prompt",
                "aspect_ratio": "3:2",
                "usage": {
                    "total_tokens": 3489,
                    "input_tokens": 3489
                },
                "request_id": "req-123"
            })
        );

        let without_ratio = serde_json::to_value(build_response(
            h3_pe::ContextIrOutput {
                revised_prompt: "expanded prompt".into(),
                aspect_ratio: "16:9".into(),
                billable_input_tokens: 2100,
            },
            false,
            "req-456".into(),
            1_794_023_744,
        ))
        .unwrap();
        assert!(without_ratio.get("aspect_ratio").is_none());
        assert_eq!(without_ratio["usage"]["total_tokens"], 2100);
        assert_eq!(without_ratio["usage"]["input_tokens"], 2100);
    }
}
