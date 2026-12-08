// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Text-to-image prompt expansion, configured only on H3 frontends.
use super::{
    h3_image,
    image_edits::malformed,
    openai::{self, ErrorResponse, prompt_enhancement_error as gateway},
    service_v2,
};
use crate::protocols::openai::images::NvCreateImageRequest;
use anyhow::{Context as _, ensure};
use axum::{
    body::{Body, to_bytes},
    extract::State,
    http::{HeaderMap, HeaderValue, StatusCode},
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::{env, fs, path::PathBuf, sync::LazyLock, time::Duration};

pub(super) struct Config {
    model: String,
    system: String,
    prefix: String,
    suffix: String,
    params: Value,
    tokenizer: &'static tokenizers::Tokenizer,
}
static CONFIG: LazyLock<anyhow::Result<Option<Config>>> = LazyLock::new(|| {
    let Some(model) = env::var_os("DYN_H3_PE_MODEL") else {
        return Ok(None);
    };
    let model = model
        .into_string()
        .map_err(|_| anyhow::anyhow!("Invalid PE model ID"))?;
    ensure!(!model.trim().is_empty(), "Empty PE model ID");
    let dir = PathBuf::from(env::var("DYN_H3_PE_PROMPT_DIR")?);
    let system = fs::read_to_string(dir.join("system_prompt.txt"))?;
    let task = fs::read_to_string(dir.join("task_prompt.txt"))?;
    let (prefix, suffix) = task
        .split_once("{}")
        .context("PE task prompt requires {}")?;
    ensure!(
        !suffix.contains("{}"),
        "PE task prompt requires one user placeholder"
    );
    let unescape = |s: &str| s.replace("{{", "{").replace("}}", "}");
    let params: Value = serde_json::from_slice(&fs::read(dir.join("request_params.json"))?)?;
    ensure!(
        params
            .pointer("/response_format/json_schema/schema/properties/aspect_ratio/enum")
            .is_some_and(Value::is_array),
        "PE request parameters require aspect_ratio enum"
    );
    let tokenizer = image_tokenizer()?;
    Ok(Some(Config {
        model,
        system: system.trim_end_matches('\n').into(),
        prefix: unescape(prefix),
        suffix: unescape(suffix),
        params,
        tokenizer,
    }))
});
static IMAGE_TOKENIZER: LazyLock<anyhow::Result<tokenizers::Tokenizer>> = LazyLock::new(|| {
    let mut tokenizer = tokenizers::Tokenizer::from_file(env::var("DYN_H3_IMAGE_TOKENIZER_FILE")?)
        .map_err(anyhow::Error::msg)?;
    tokenizer
        .with_truncation(None)
        .map_err(anyhow::Error::msg)?;
    tokenizer.with_padding(None);
    Ok(tokenizer)
});

pub(super) fn image_tokenizer() -> anyhow::Result<&'static tokenizers::Tokenizer> {
    IMAGE_TOKENIZER
        .as_ref()
        .map_err(|e| anyhow::anyhow!("Invalid H3 image tokenizer: {e}"))
}

pub(super) fn count_prompt_tokens(prompt: &str) -> u64 {
    if let Ok(tokenizer) = image_tokenizer()
        && let Ok(encoding) = tokenizer.encode(prompt, true)
    {
        return encoding.len().min(4096) as u64;
    }
    prompt.chars().count().min(4096) as u64
}

pub(super) struct PeCompletion {
    pub(super) content: String,
    pub(super) prompt_tokens: u64,
    pub(super) cached_tokens: u64,
    pub(super) completion_tokens: u64,
}

pub(super) fn validate_config() -> anyhow::Result<()> {
    CONFIG
        .as_ref()
        .map(|_| ())
        .map_err(|e| anyhow::anyhow!("Invalid H3 PE configuration: {e}"))
}
#[derive(Clone)]
pub(super) struct Expansion {
    config: &'static Config,
    recommended_area: Option<String>,
}
/// Normalize all user fields before spending a PE slot. Preset pixel budgets
/// use the nominal area, so a provisional square can validate them before PE.
pub(super) fn prepare(fields: &mut Map<String, Value>) -> Result<Option<Expansion>, ErrorResponse> {
    if fields.contains_key("images")
        || fields.contains_key("input_reference")
        || fields.get("disable_prompt_enhanced") == Some(&Value::Bool(true))
    {
        return Ok(None);
    }
    let Some(config) = CONFIG
        .as_ref()
        .map_err(|_| {
            gateway(
                StatusCode::SERVICE_UNAVAILABLE,
                "Invalid H3 PE configuration",
            )
        })?
        .as_ref()
    else {
        return Ok(None);
    };
    if let Some(flag) = fields.remove("disable_prompt_enhanced")
        && flag != Value::Bool(false)
    {
        return Err(malformed("disable_prompt_enhanced must be a boolean"));
    }
    let recommend = fields
        .get("aspect_ratio")
        .is_none_or(|v| v.as_str() == Some("auto"))
        && fields
            .get("size")
            .is_none_or(|v| v.as_str() == Some("auto"));
    let recommended_area = if recommend {
        fields.insert("aspect_ratio".into(), json!("1:1"));
        Some(
            fields
                .get("area")
                .and_then(Value::as_str)
                .unwrap_or("4K")
                .to_owned(),
        )
    } else {
        None
    };
    Ok(Some(Expansion {
        config,
        recommended_area,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    expanded_caption: String,
    aspect_ratio: String,
}

impl Expansion {
    pub(super) fn require_ready(&self, state: &service_v2::State) -> Result<(), ErrorResponse> {
        require_model(state, &self.config.model)
    }

    pub(super) async fn apply(
        &self,
        state: Arc<service_v2::State>,
        headers: &HeaderMap,
        id: &str,
        req: &mut NvCreateImageRequest,
    ) -> Result<h3_image::InputUsage, ErrorResponse> {
        let cfg = self.config;
        require_model(&state, &cfg.model)?;
        let start = std::time::Instant::now();
        let mut body = cfg.params.clone();
        body["model"] = json!(cfg.model);
        body["stream"] = json!(false);
        body["messages"] = json!([{"role":"system","content":cfg.system},{"role":"user","content":format!("{}{}{}",cfg.prefix,req.prompt,cfg.suffix)}]);
        let completion = complete(state, headers, id, &cfg.model, body).await?;
        let answer: Answer =
            serde_json::from_str(&completion.content).map_err(|_| invalid_expansion())?;
        let caption = answer.expanded_caption.trim();
        if caption.is_empty()
            || !cfg.params["response_format"]["json_schema"]["schema"]["properties"]["aspect_ratio"]
                ["enum"]
                .as_array()
                .unwrap()
                .contains(&json!(answer.aspect_ratio))
        {
            return Err(invalid_expansion());
        }
        let caption_tokens = validate_caption(cfg.tokenizer, caption)?;
        if let Some(area) = self.recommended_area.clone() {
            req.size = Some(h3_image::preset_size(area, answer.aspect_ratio)?);
        }
        req.prompt = caption.to_owned();
        let pe_text_tokens = completion
            .prompt_tokens
            .saturating_add(completion.completion_tokens);
        tracing::info!(parent_id=%id,elapsed_ms=start.elapsed().as_millis() as u64,caption_tokens,pe_prompt_tokens=completion.prompt_tokens,pe_completion_tokens=completion.completion_tokens,size=?req.size,"H3 PE completed");
        Ok(h3_image::InputUsage {
            text_tokens: (caption_tokens as u64).saturating_add(pe_text_tokens),
            image_tokens: 0,
        })
    }
}

pub(super) fn require_model(
    state: &service_v2::State,
    model: &str,
) -> Result<(), ErrorResponse> {
    if state.manager().get_committed_model(model).is_none() {
        return Err(gateway(
            StatusCode::SERVICE_UNAVAILABLE,
            "H3 prompt enhancer is unavailable",
        ));
    }
    Ok(())
}

pub(super) fn invalid_expansion() -> ErrorResponse {
    gateway(
        StatusCode::BAD_GATEWAY,
        "Incomplete or invalid H3 prompt expansion",
    )
}

pub(super) fn validate_caption(
    tokenizer: &tokenizers::Tokenizer,
    caption: &str,
) -> Result<usize, ErrorResponse> {
    let encoding = tokenizer.encode(caption, true).map_err(|_| invalid_expansion())?;
    if encoding.len() > 4096 {
        return Err(gateway(
            StatusCode::BAD_GATEWAY,
            "Expanded caption exceeds H3 image token budget",
        ));
    }
    Ok(encoding.len())
}

pub(super) async fn complete(
    state: Arc<service_v2::State>,
    headers: &HeaderMap,
    id: &str,
    model: &str,
    body: Value,
) -> Result<PeCompletion, ErrorResponse> {
    // Child routing is selected by the PE model. Image-worker routing hints
    // and body encoding headers belong only to the parent request.
    let mut child_headers = HeaderMap::new();
    for name in ["traceparent", "tracestate", "x-request-id"] {
        if let Some(value) = headers.get(name) {
            child_headers.insert(name, value.clone());
        }
    }
    child_headers.insert("content-type", HeaderValue::from_static("application/json"));

    let child_id = format!("{id}-pe");
    tracing::info!(parent_id=%id,request_id=%child_id,%model,"H3 PE started");
    let response = tokio::time::timeout(Duration::from_secs(300), async {
        let res = openai::chat_with_id(
            State((state, None)),
            child_headers,
            Body::from(body.to_string()),
            child_id,
        )
        .await
        .map_err(|(status, _)| {
            gateway(
                if matches!(
                    status,
                    StatusCode::NOT_FOUND
                        | StatusCode::SERVICE_UNAVAILABLE
                        | StatusCode::TOO_MANY_REQUESTS
                ) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_GATEWAY
                },
                "H3 prompt enhancer request failed",
            )
        })?;
        if !res.status().is_success() {
            return Err(gateway(
                StatusCode::BAD_GATEWAY,
                "Unsuccessful H3 prompt enhancer response",
            ));
        }
        let bytes = to_bytes(res.into_body(), 1 << 20)
            .await
            .map_err(|_| gateway(StatusCode::BAD_GATEWAY, "Invalid H3 PE response body"))?;
        serde_json::from_slice::<Value>(&bytes)
            .map_err(|_| gateway(StatusCode::BAD_GATEWAY, "Malformed H3 PE response"))
    })
    .await
    .map_err(|_| {
        gateway(
            StatusCode::GATEWAY_TIMEOUT,
            "H3 prompt enhancement timed out",
        )
    })??;
    let choices = response["choices"].as_array().ok_or_else(invalid_expansion)?;
    if choices.len() != 1 || choices[0]["finish_reason"] != "stop" {
        return Err(invalid_expansion());
    }
    let content = choices[0]["message"]["content"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(invalid_expansion)?;
    let prompt_tokens = response["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let cached_tokens = response["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let completion_tokens = response["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    Ok(PeCompletion {
        content,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontend_pe_errors_preserve_the_stage_and_http_status() {
        for status in [
            StatusCode::BAD_GATEWAY,
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::GATEWAY_TIMEOUT,
        ] {
            let (actual, body) = gateway(status, "H3 prompt enhancement failed");
            assert_eq!(actual, status);
            assert_eq!(body.message(), "H3 prompt enhancement failed");
        }
    }
}
