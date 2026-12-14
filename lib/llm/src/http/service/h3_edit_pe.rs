// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend-owned prompt enhancement for H3 reference edits.

use std::{
    env, fs,
    sync::{Arc, LazyLock},
    time::Instant,
};

use anyhow::ensure;
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{
    h3_admission::{self, PreparedReferences, Preview},
    h3_image, h3_pe,
    image_edits::malformed,
    openai::{ErrorResponse, prompt_enhancement_error},
    service_v2,
};
use crate::protocols::openai::images::NvCreateImageRequest;

const DEFAULT_REASONING_EFFORT: &str = "medium";

struct Config {
    model: String,
    task: String,
    reasoning_effort: String,
    tokenizer: &'static tokenizers::Tokenizer,
}

fn parse_reasoning_effort(config: Result<String, env::VarError>) -> anyhow::Result<String> {
    let effort = match config {
        Ok(value) => value.trim().to_ascii_lowercase(),
        Err(env::VarError::NotPresent) => return Ok(DEFAULT_REASONING_EFFORT.into()),
        Err(e) => return Err(anyhow::anyhow!("Invalid DYN_H3_EDIT_PE_REASONING_EFFORT: {e}")),
    };
    ensure!(
        matches!(effort.as_str(), "low" | "medium" | "high" | "xhigh"),
        "DYN_H3_EDIT_PE_REASONING_EFFORT must be one of low, medium, high, xhigh"
    );
    Ok(effort)
}

static CONFIG: LazyLock<anyhow::Result<Option<Config>>> = LazyLock::new(|| {
    let Some(model) = env::var_os("DYN_H3_EDIT_PE_MODEL") else {
        return Ok(None);
    };
    let model = model
        .into_string()
        .map_err(|_| anyhow::anyhow!("Invalid editing PE model ID"))?;
    ensure!(!model.trim().is_empty(), "Empty editing PE model ID");
    let task = fs::read_to_string(env::var("DYN_H3_EDIT_PE_PROMPT_FILE")?)?;
    ensure!(!task.trim().is_empty(), "Empty H3 editing PE task template");
    let reasoning_effort = parse_reasoning_effort(env::var("DYN_H3_EDIT_PE_REASONING_EFFORT"))?;
    Ok(Some(Config {
        model,
        task,
        reasoning_effort,
        tokenizer: h3_pe::image_tokenizer()?,
    }))
});

pub(super) fn validate_config() -> anyhow::Result<()> {
    CONFIG
        .as_ref()
        .map(|_| ())
        .map_err(|e| anyhow::anyhow!("Invalid H3 editing PE configuration: {e}"))
}

#[derive(Clone)]
enum Target {
    Adaptive(String),
    Explicit(Option<String>),
}

#[derive(Clone)]
pub(super) struct Expansion {
    config: &'static Config,
    target: Target,
}

#[derive(Clone)]
pub(super) struct PreparedExpansion {
    config: &'static Config,
    target: Target,
    previews: Arc<Vec<Preview>>,
    preview_image_tokens: u64,
}

/// Editing PE is enabled by default whenever configured; pass
/// `disable_prompt_enhanced=true` to bypass it. Validate the remaining fields
/// with the ordinary H3 normalizer, using a square only for the adaptive case.
pub(super) fn prepare(fields: &mut Map<String, Value>) -> Result<Option<Expansion>, ErrorResponse> {
    let unavailable = || {
        prompt_enhancement_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "H3 editing PE is unavailable",
        )
    };
    let config = CONFIG.as_ref().map_err(|_| unavailable())?.as_ref();
    prepare_with_config(fields, config)
}

fn prepare_with_config(
    fields: &mut Map<String, Value>,
    config: Option<&'static Config>,
) -> Result<Option<Expansion>, ErrorResponse> {
    if fields.get("disable_prompt_enhanced") == Some(&Value::Bool(true)) {
        return Ok(None);
    }
    let Some(config) = config else {
        if fields.get("disable_prompt_enhanced") == Some(&Value::Bool(false)) {
            return Err(prompt_enhancement_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "H3 editing PE is unavailable",
            ));
        }
        return Ok(None);
    };
    if let Some(flag) = fields.remove("disable_prompt_enhanced")
        && flag != Value::Bool(false)
    {
        return Err(malformed("disable_prompt_enhanced must be a boolean"));
    }
    let target = if fields
        .get("size")
        .is_none_or(|v| v.as_str() == Some("auto"))
        && fields
            .get("aspect_ratio")
            .is_none_or(|v| v.as_str() == Some("auto"))
    {
        fields.insert("aspect_ratio".into(), json!("1:1"));
        Target::Adaptive(
            fields
                .get("area")
                .and_then(Value::as_str)
                .unwrap_or("4K")
                .to_owned(),
        )
    } else {
        Target::Explicit(
            fields
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .map(str::to_owned),
        )
    };
    Ok(Some(Expansion { config, target }))
}

const MAX_CANONICAL_RATIO_TERM: u32 = 300;

pub(super) fn canonical_ratio(w: u32, h: u32) -> String {
    bounded_ratio(w, h)
}

fn reduce(w: u32, h: u32) -> (u32, u32) {
    let (mut a, mut b) = (w, h);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (w / a, h / a)
}

/// Reduce `w:h` to lowest terms and, when either term still exceeds the public
/// `1..=300` aspect-ratio contract (e.g. `1280x854` -> `640:427`), scale down
/// proportionally into `1..=300` so Context-IR outputs and PE hints stay valid
/// across two-stage `/v1/h3_image_context_ir` -> `/v1/images/edits` calls.
fn bounded_ratio(w: u32, h: u32) -> String {
    let (rw, rh) = reduce(w, h);
    if rw.max(rh) <= MAX_CANONICAL_RATIO_TERM {
        return format!("{rw}:{rh}");
    }
    let (sw, sh) = if rw >= rh {
        let scaled = ((f64::from(rh) * f64::from(MAX_CANONICAL_RATIO_TERM)) / f64::from(rw))
            .round()
            .max(1.0) as u32;
        (MAX_CANONICAL_RATIO_TERM, scaled)
    } else {
        let scaled = ((f64::from(rw) * f64::from(MAX_CANONICAL_RATIO_TERM)) / f64::from(rh))
            .round()
            .max(1.0) as u32;
        (scaled, MAX_CANONICAL_RATIO_TERM)
    };
    let (bw, bh) = reduce(sw, sh);
    format!("{bw}:{bh}")
}

fn parse_pair(value: &str, delimiter: char) -> Option<(u32, u32)> {
    let (left, right) = value.split_once(delimiter)?;
    let positive = |v: &str| {
        if !v.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        v.parse::<u32>().ok().filter(|n| *n > 0)
    };
    Some((positive(left)?, positive(right)?))
}

impl Target {
    fn as_template_value(&self, size: Option<&str>) -> Result<String, ErrorResponse> {
        match self {
            Self::Adaptive(_) => Ok("adaptive".into()),
            Self::Explicit(Some(value)) => Ok(value.clone()),
            Self::Explicit(None) => size
                .and_then(|v| parse_pair(v, 'x'))
                .map(|(w, h)| bounded_ratio(w, h))
                .ok_or_else(h3_pe::invalid_expansion),
        }
    }

    fn resolve(
        &self,
        answer: &str,
        request: &mut NvCreateImageRequest,
    ) -> Result<(), ErrorResponse> {
        let (w, h) = parse_pair(answer, ':').ok_or_else(h3_pe::invalid_expansion)?;
        if u64::from(w.max(h)) > 3 * u64::from(w.min(h)) {
            return Err(h3_pe::invalid_expansion());
        }
        if let Self::Adaptive(area) = self {
            request.size = Some(
                h3_image::preset_size_from_ratio(area, w, h)
                    .map_err(|_| h3_pe::invalid_expansion())?,
            );
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    expanded_caption: String,
    target_aspect_ratio: String,
}

fn request_body(
    task: &str,
    model: &str,
    reasoning_effort: &str,
    prompt: &str,
    target: &str,
    previews: &[Preview],
    diverse: bool,
) -> Value {
    let count = previews.len();
    let mut parts = Vec::with_capacity(3 + 2 * count);
    parts.push(json!({"type": "text", "text": task}));
    parts.push(json!({"type": "text", "text": format!(
        "Reference Image Count:\n{count} input image(s), labeled <Picture 1> through <Picture {count}>."
    )}));
    for (index, preview) in previews.iter().enumerate() {
        let [w, h] = preview.displayed_size;
        parts.push(json!({"type": "text", "text": format!(
            "Reference Media:\n- <Picture {}> [aspect_ratio {}]", index + 1, bounded_ratio(w, h)
        )}));
        parts.push(json!({"type": "image_url", "image_url": {"url": preview.image_url}}));
    }
    parts.push(json!({"type": "text", "text": format!(
        "\nUser Editing Instruction (JSON string):\n{}\n\nUser Aspect Ratio Selection:\n{target}\n\nApply the instructions above to the supplied inputs and reference images. Output only the required two-field JSON object.",
        json!(prompt)
    )}));
    let mut body = json!({
        "model": model,
        "stream": false,
        "temperature": if diverse { 0.7 } else { 0.0 },
        "max_tokens": 12288,
        "thinking_token_budget": 6144,
        "chat_template_kwargs": {
            "enable_thinking": true,
            "reasoning_effort": reasoning_effort,
        },
        "messages": [{"role": "user", "content": parts}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "h3_image_edit_expansion",
            "strict": true,
            "schema": {"type": "object", "additionalProperties": false,
                "required": ["expanded_caption", "target_aspect_ratio"],
                "properties": {
                    "expanded_caption": {"type": "string"},
                    "target_aspect_ratio": {"type": "string", "pattern": "^[1-9][0-9]*:[1-9][0-9]*$"}
                }
            }
        }}
    });
    if diverse {
        body["top_p"] = json!(0.95);
    }
    body
}

fn preview_visual_tokens(previews: &[Preview]) -> u64 {
    previews
        .iter()
        .map(|p| {
            let [w, h] = p.preview_size;
            u64::from(w.div_ceil(32))
                .saturating_mul(u64::from(h.div_ceil(32)))
                .saturating_add(2)
        })
        .sum()
}

fn split_edit_pe_usage(
    caption_tokens: usize,
    pe_prompt_tokens: u64,
    pe_cached_tokens: u64,
    pe_completion_tokens: u64,
    preview_image_tokens: u64,
) -> h3_image::InputUsage {
    let pe_image_tokens = preview_image_tokens.min(pe_prompt_tokens);
    let pe_text_prompt_raw = pe_prompt_tokens.saturating_sub(pe_image_tokens);
    let pe_text_prompt_tokens =
        h3_pe::billable_pe_prompt_tokens(pe_text_prompt_raw, pe_cached_tokens);
    let pe_text_tokens = pe_text_prompt_tokens.saturating_add(pe_completion_tokens);
    h3_image::InputUsage {
        text_tokens: (caption_tokens as u64).saturating_add(pe_text_tokens),
        image_tokens: pe_image_tokens,
    }
}

fn edit_context_ir_billable_tokens(
    pe_prompt_tokens: u64,
    pe_cached_tokens: u64,
    pe_completion_tokens: u64,
    preview_image_tokens: u64,
) -> (u64, u64) {
    let pe_image_tokens = preview_image_tokens.min(pe_prompt_tokens);
    let pe_text_prompt_raw = pe_prompt_tokens.saturating_sub(pe_image_tokens);
    let pe_text_tokens =
        h3_pe::billable_pe_prompt_tokens(pe_text_prompt_raw, pe_cached_tokens)
            .saturating_add(pe_completion_tokens);
    // Convert enhancement image tokens at the official unit-price ratio (10 / 15 = 2 / 3)
    // into equivalent input text tokens for Context-IR usage reporting.
    let equivalent_image_text_tokens = pe_image_tokens.saturating_mul(2) / 3;
    (
        pe_text_tokens.saturating_add(equivalent_image_text_tokens),
        pe_image_tokens,
    )
}

pub(super) async fn expand_context_ir(
    state: Arc<service_v2::State>,
    headers: &HeaderMap,
    id: &str,
    prompt: &str,
    target: &str,
    references: Vec<String>,
) -> Result<h3_pe::ContextIrOutput, ErrorResponse> {
    let unavailable = || {
        prompt_enhancement_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "H3 editing PE is unavailable",
        )
    };
    let config = CONFIG
        .as_ref()
        .map_err(|_| unavailable())?
        .as_ref()
        .ok_or_else(unavailable)?;
    h3_pe::require_model(&state, &config.model)?;
    let previews = h3_admission::preview_reference_urls(references).await?;
    let preview_image_tokens = preview_visual_tokens(&previews);
    let start = Instant::now();
    let body = request_body(
        &config.task,
        &config.model,
        &config.reasoning_effort,
        prompt,
        target,
        &previews,
        false,
    );
    let completed = h3_pe::complete(state, headers, id, &config.model, body).await?;
    let answer: Answer =
        serde_json::from_str(&completed.content).map_err(|_| h3_pe::invalid_expansion())?;
    let caption = answer.expanded_caption.trim();
    if caption.is_empty() {
        return Err(h3_pe::invalid_expansion());
    }
    let caption_tokens = h3_pe::validate_caption(config.tokenizer, caption)?;
    let (w, h) = parse_pair(&answer.target_aspect_ratio, ':').ok_or_else(h3_pe::invalid_expansion)?;
    if u64::from(w.max(h)) > 3 * u64::from(w.min(h)) {
        return Err(h3_pe::invalid_expansion());
    }
    let aspect_ratio = bounded_ratio(w, h);
    let (billable_input_tokens, pe_image_tokens) = edit_context_ir_billable_tokens(
        completed.prompt_tokens,
        completed.cached_tokens,
        completed.completion_tokens,
        preview_image_tokens,
    );
    tracing::info!(
        parent_id = %id,
        elapsed_ms = start.elapsed().as_millis() as u64,
        caption_tokens,
        pe_prompt_tokens = completed.prompt_tokens,
        pe_cached_tokens = completed.cached_tokens,
        pe_completion_tokens = completed.completion_tokens,
        pe_image_tokens,
        billable_input_tokens,
        target,
        aspect_ratio = %aspect_ratio,
        "H3 Context-IR Edit completed"
    );
    Ok(h3_pe::ContextIrOutput {
        revised_prompt: caption.to_owned(),
        aspect_ratio,
        billable_input_tokens,
    })
}

impl Expansion {
    /// Prepare reference previews once per parent request so multi-candidate
    /// requests can run independent PE calls without re-decoding or re-resizing.
    pub(super) async fn prepare_batch(
        self,
        state: &service_v2::State,
        request: &mut NvCreateImageRequest,
    ) -> Result<(PreparedReferences, PreparedExpansion), ErrorResponse> {
        h3_pe::require_model(state, &self.config.model)?;
        let (references, previews) = h3_admission::preview_references(request).await?;
        let preview_image_tokens = preview_visual_tokens(&previews);
        Ok((
            references,
            PreparedExpansion {
                config: self.config,
                target: self.target,
                previews: Arc::new(previews),
                preview_image_tokens,
            },
        ))
    }

    pub(super) async fn apply(
        self,
        state: Arc<service_v2::State>,
        headers: &HeaderMap,
        id: &str,
        request: &mut NvCreateImageRequest,
    ) -> Result<(PreparedReferences, h3_image::InputUsage), ErrorResponse> {
        let (references, prepared) = self.prepare_batch(&state, request).await?;
        let pe_usage = prepared
            .apply_candidate(state, headers, id, request, false)
            .await?;
        Ok((references, pe_usage))
    }
}

impl PreparedExpansion {
    pub(super) async fn apply_candidate(
        &self,
        state: Arc<service_v2::State>,
        headers: &HeaderMap,
        id: &str,
        request: &mut NvCreateImageRequest,
        diverse: bool,
    ) -> Result<h3_image::InputUsage, ErrorResponse> {
        let config = self.config;
        h3_pe::require_model(&state, &config.model)?;
        let target = self.target.as_template_value(request.size.as_deref())?;
        let start = Instant::now();
        let body = request_body(
            &config.task,
            &config.model,
            &config.reasoning_effort,
            &request.prompt,
            &target,
            &self.previews,
            diverse,
        );
        let completed = h3_pe::complete(state, headers, id, &config.model, body).await?;
        let answer: Answer =
            serde_json::from_str(&completed.content).map_err(|_| h3_pe::invalid_expansion())?;
        let caption = answer.expanded_caption.trim();
        if caption.is_empty() {
            return Err(h3_pe::invalid_expansion());
        }
        let caption_tokens = h3_pe::validate_caption(config.tokenizer, caption)?;
        self.target.resolve(&answer.target_aspect_ratio, request)?;
        request.prompt = caption.to_owned();
        let pe_usage = split_edit_pe_usage(
            caption_tokens,
            completed.prompt_tokens,
            completed.cached_tokens,
            completed.completion_tokens,
            self.preview_image_tokens,
        );
        tracing::info!(parent_id=%id,elapsed_ms=start.elapsed().as_millis() as u64,caption_tokens,pe_prompt_tokens=completed.prompt_tokens,pe_cached_tokens=completed.cached_tokens,pe_completion_tokens=completed.completion_tokens,pe_image_tokens=pe_usage.image_tokens,diverse,size=?request.size,"H3 editing PE completed");
        Ok(pe_usage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_ordered_previews_and_keeps_the_validated_reasoning_budget() {
        let previews = vec![
            Preview {
                image_url: "first".into(),
                displayed_size: [640, 480],
                preview_size: [640, 480],
            },
            Preview {
                image_url: "second".into(),
                displayed_size: [640, 1280],
                preview_size: [512, 1024],
            },
        ];
        let body = request_body(
            "official task",
            "editor",
            "medium",
            "Keep \"A-7\"",
            "adaptive",
            &previews,
            false,
        );
        let parts = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts[0]["text"], "official task");
        assert_eq!(
            parts[2]["text"],
            "Reference Media:\n- <Picture 1> [aspect_ratio 4:3]"
        );
        assert_eq!(parts[3]["image_url"]["url"], "first");
        assert_eq!(
            parts[4]["text"],
            "Reference Media:\n- <Picture 2> [aspect_ratio 1:2]"
        );
        assert_eq!(parts[5]["image_url"]["url"], "second");
        let instruction = parts[6]["text"].as_str().unwrap();
        assert!(instruction.contains("Keep \\\"A-7\\\""));
        assert!(instruction.contains("User Aspect Ratio Selection:\nadaptive"));
        assert_eq!(body["thinking_token_budget"], 6144);
        assert_eq!(body["max_tokens"], 12288);
        assert_eq!(body["temperature"], 0.0);
        assert!(body.get("top_p").is_none());
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(body["chat_template_kwargs"]["reasoning_effort"], "medium");

        let diverse_body = request_body(
            "official task",
            "editor",
            "medium",
            "Keep \"A-7\"",
            "adaptive",
            &previews,
            true,
        );
        assert_eq!(diverse_body["temperature"], 0.7);
        assert_eq!(diverse_body["top_p"], 0.95);
    }

    #[test]
    fn reasoning_effort_defaults_to_medium_and_validates_values() {
        assert_eq!(
            parse_reasoning_effort(Err(env::VarError::NotPresent)).unwrap(),
            "medium"
        );
        for effort in ["low", "medium", "high", "xhigh", "MEDIUM"] {
            assert_eq!(
                parse_reasoning_effort(Ok(effort.into())).unwrap(),
                effort.to_ascii_lowercase()
            );
        }
        for invalid in ["", "minimal", "ultra"] {
            assert!(parse_reasoning_effort(Ok(invalid.into())).is_err());
        }
    }

    #[test]
    fn edit_pe_defaults_enabled_when_configured_and_skips_when_disabled() {
        static TEST_TOK: LazyLock<tokenizers::Tokenizer> = LazyLock::new(|| {
            tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default())
        });
        static TEST_CFG: LazyLock<Config> = LazyLock::new(|| Config {
            model: "minimax-h3-image-edit-pe".into(),
            task: "task".into(),
            reasoning_effort: "medium".into(),
            tokenizer: &TEST_TOK,
        });

        let mut omitted = json!({"prompt": "edit"}).as_object().unwrap().clone();
        assert!(prepare_with_config(&mut omitted, Some(&TEST_CFG)).unwrap().is_some());
        assert_eq!(omitted.get("aspect_ratio"), Some(&json!("1:1")));

        let mut explicit_on = json!({"prompt": "edit", "disable_prompt_enhanced": false})
            .as_object()
            .unwrap()
            .clone();
        assert!(prepare_with_config(&mut explicit_on, Some(&TEST_CFG)).unwrap().is_some());
        assert!(!explicit_on.contains_key("disable_prompt_enhanced"));

        let mut disabled = json!({"prompt": "edit", "disable_prompt_enhanced": true})
            .as_object()
            .unwrap()
            .clone();
        assert!(prepare_with_config(&mut disabled, Some(&TEST_CFG)).unwrap().is_none());

        let mut bad_flag = json!({"prompt": "edit", "disable_prompt_enhanced": "no"})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            prepare_with_config(&mut bad_flag, Some(&TEST_CFG)).err().unwrap().0,
            StatusCode::BAD_REQUEST
        );

        let mut unconfigured_omitted = json!({"prompt": "edit"}).as_object().unwrap().clone();
        assert!(prepare_with_config(&mut unconfigured_omitted, None).unwrap().is_none());

        let mut unconfigured_opt_in = json!({"prompt": "edit", "disable_prompt_enhanced": false})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(
            prepare_with_config(&mut unconfigured_opt_in, None).err().unwrap().0,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn explicit_size_has_priority_and_adaptive_ratio_is_validated() {
        let mut req: NvCreateImageRequest = serde_json::from_value(json!({
            "prompt":"edit", "size":"2048x1024",
        }))
        .unwrap();
        let explicit = Target::Explicit(None);
        assert_eq!(
            explicit.as_template_value(req.size.as_deref()).unwrap(),
            "2:1"
        );
        explicit.resolve("1:1", &mut req).unwrap();
        assert_eq!(req.size.as_deref(), Some("2048x1024"));
        let adaptive = Target::Adaptive("2K".into());
        adaptive.resolve("4:4", &mut req).unwrap();
        assert_eq!(req.size.as_deref(), Some("2048x2048"));
        let adaptive = Target::Adaptive("2K".into());
        assert_eq!(
            adaptive.resolve("10:1", &mut req).unwrap_err().0,
            StatusCode::BAD_GATEWAY
        );
    }

    #[test]
    fn adaptive_ratio_and_bounded_ratio_handle_coprime_real_photo_dimensions() {
        // Real photo 1280x854 reduces to 640:427 (>300); bounded_ratio maps it cleanly
        // into 1..=300 (3:2) so Context-IR responses stay reusable in two-stage calls.
        assert_eq!(bounded_ratio(1280, 854), "3:2");
        for (w, h) in [
            (1280, 854),
            (1921, 1001),
            (2999, 1000),
            (1000, 2999),
            (1080, 1439),
        ] {
            let r = bounded_ratio(w, h);
            h3_image::parse_aspect_ratio(&r)
                .unwrap_or_else(|e| panic!("bounded_ratio({w}, {h})={r} rejected: {e:?}"));
        }

        // Even if Edit PE returns a raw >300 ratio directly, Target::Adaptive resolves
        // exact grid dimensions instead of failing with 502.
        let mut req: NvCreateImageRequest =
            serde_json::from_value(json!({"prompt": "edit"})).unwrap();
        Target::Adaptive("1K".into()).resolve("640:427", &mut req).unwrap();
        assert_eq!(req.size.as_deref(), Some("1248x832"));
        Target::Adaptive("2K".into()).resolve("640:427", &mut req).unwrap();
        assert_eq!(req.size.as_deref(), Some("2496x1664"));
        Target::Adaptive("4K".into()).resolve("1921:1001", &mut req).unwrap();
        assert!(req.size.is_some());
    }

    #[test]
    fn split_edit_pe_usage_conserves_tokens_without_double_counting_images() {
        let previews = vec![
            Preview {
                image_url: "a".into(),
                displayed_size: [8192, 8192],
                preview_size: [1024, 1024],
            },
            Preview {
                image_url: "b".into(),
                displayed_size: [1024, 512],
                preview_size: [1024, 512],
            },
        ];
        // 1024x1024 -> 32*32+2 = 1026; 1024x512 -> 32*16+2 = 514; sum = 1540
        let visual = preview_visual_tokens(&previews);
        assert_eq!(visual, 1540);
        // Uncached request: conserves total tokens cleanly.
        let uncached = split_edit_pe_usage(250, 5000, 0, 1200, visual);
        assert_eq!(uncached.image_tokens, 1540);
        assert_eq!(uncached.text_tokens, 250 + (5000 - 1540) + 1200);
        assert_eq!(uncached.text_tokens + uncached.image_tokens, 250 + 5000 + 1200);
        // Cached prefix request: bills cached template tokens at 1/4 without touching image_tokens.
        let cached = split_edit_pe_usage(250, 9000, 6656, 1200, visual);
        assert_eq!(cached.image_tokens, 1540);
        assert_eq!(cached.text_tokens, 250 + (9000 - 1540 - 6656) + 6656 / 4 + 1200);
        // Cached tokens exceeding text prompt clamps to text prompt * 1/4 without reducing image_tokens.
        let over_cached = split_edit_pe_usage(250, 9000, 8000, 1200, visual);
        assert_eq!(over_cached.image_tokens, 1540);
        assert_eq!(over_cached.text_tokens, 250 + (9000 - 1540) / 4 + 1200);

        // Context-IR equivalent text tokens convert visual tokens at 2/3 unit price
        // and omit diffusion caption_tokens.
        let (eq_tokens, img_tokens) = edit_context_ir_billable_tokens(9000, 6656, 1200, visual);
        assert_eq!(img_tokens, 1540);
        assert_eq!(
            eq_tokens,
            (9000 - 1540 - 6656) + 6656 / 4 + 1200 + (1540 * 2 / 3)
        );
    }
}
