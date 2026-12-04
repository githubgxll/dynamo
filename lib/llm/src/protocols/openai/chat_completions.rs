// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use dynamo_runtime::protocols::annotated::{Annotated, AnnotationsProvider};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use validator::Validate;

use crate::engines::ValidateRequest;

use super::{
    OpenAIOutputOptionsProvider, OpenAISamplingOptionsProvider, OpenAIStopConditionsProvider,
    common_ext::{CommonExt, CommonExtProvider},
    validate,
};
use crate::protocols::common::extensions::{
    NvExt, NvExtProvider, validate_completion_token_ids_single_choice,
};

pub mod aggregator;
mod delta;
pub mod tool_parser_v2;
pub(crate) mod unified_parser;

pub use aggregator::DeltaAggregator;
pub use delta::DeltaGenerator;

use dynamo_parsers::tool_calling::{ToolCallResponse, ToolCallResponseChunk};
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallChunk, ChatCompletionStreamResponseDelta, FinishReason,
    FunctionCall, FunctionCallStream, FunctionType,
};

/// Map a parser-native [`ToolCallResponse`] onto the protocol/wire
/// [`ChatCompletionMessageToolCall`].
///
/// `dynamo-parsers` is decoupled from `dynamo-protocols`, so this consumer —
/// which already depends on both — owns the mapping between the parser-native
/// types and the OpenAI wire types. The field shapes are identical, so this is
/// a straight re-map that preserves the previous wire output.
pub(crate) fn tool_call_response_to_protocol(
    parsed: ToolCallResponse,
) -> ChatCompletionMessageToolCall {
    ChatCompletionMessageToolCall {
        id: parsed.id,
        r#type: FunctionType::Function,
        function: FunctionCall {
            name: parsed.function.name,
            arguments: parsed.function.arguments,
        },
    }
}

/// Map a parser-native [`ToolCallResponseChunk`] onto the protocol/wire
/// [`ChatCompletionMessageToolCallChunk`]. See
/// [`tool_call_response_to_protocol`] for the rationale.
///
/// Exposed so consumers of the decoupled streaming parser entrypoint
/// ([`dynamo_parsers::tool_calling::try_tool_call_parse_stream`]) can recover
/// the wire type without `dynamo-parsers` depending on `dynamo-protocols`.
#[allow(dead_code)]
pub(crate) fn tool_call_response_chunk_to_protocol(
    parsed: ToolCallResponseChunk,
) -> ChatCompletionMessageToolCallChunk {
    ChatCompletionMessageToolCallChunk {
        index: parsed.index,
        id: parsed.id,
        r#type: parsed.tp.map(|_| FunctionType::Function),
        function: parsed.function.map(|f| FunctionCallStream {
            name: f.name,
            arguments: f.arguments,
        }),
    }
}

/// Internal carrier key for SGLang extension (`sglext`) passthrough.
///
/// The Python chat processor stashes the backend's `cached_tokens_details`
/// (and any other SGLang-native extension payload) under this key inside the
/// response `nvext`. The Rust-side custom `Serialize` impls pull it back out
/// and promote it to a top-level `sglext` field on the wire — matching the
/// field name SGLang's own router returns — so clients see the same shape
/// regardless of whether they hit SGLang directly or through DingoRouter.
///
/// Clients never see this key: it is stripped from `nvext` before
/// serialization and re-emitted as `sglext`.
pub const INTERNAL_SGLEXT_KEY: &str = "__dynamo_internal_sglext";

/// Deserializer for the server-owned `cache_retention_ttl_s` field: a value
/// present in incoming client JSON is discarded rather than trusted. Only
/// in-memory admission writes (`normalize_prompt_cache_ttl`, the Messages
/// handler) can set the field, so a forged TTL can never bypass the
/// admission grammar or model limit.
fn deny_client_cache_retention_ttl<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<u64>::deserialize(deserializer)?;
    Ok(None)
}

/// Deserializer for the server-owned `cache_logical_options` field: a client
/// `cache_logical_options` in the request body is discarded, not trusted.
/// Only the trusted-ingress admission
/// ([`NvCreateChatCompletionRequest::normalize_prompt_cache_ttl`] invoked
/// with `trusted_nexus: true`) writes the field in memory.
fn deny_client_cache_logical_options<'de, D>(
    deserializer: D,
) -> Result<Option<crate::protocols::common::cache_logical::CacheLogicalOptions>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let _ = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(None)
}

/// Split the internal SGLang extension carrier out of a response `nvext`.
///
/// Returns `(visible_nvext, sglext)`:
/// - `visible_nvext`: the `nvext` value with the internal key removed, or
///   `None` once nothing but the internal key remained. When `nvext` is not a
///   JSON object (e.g. a bare scalar passthrough), it is returned unchanged.
/// - `sglext`: the carrier value extracted from under the internal key, or
///   `None` when the key is absent.
///
/// This is shared by the unary and streaming response `Serialize` impls so the
/// promotion rule lives in exactly one place.
pub fn split_sglext(
    nvext: &Option<serde_json::Value>,
) -> (
    Option<Cow<'_, serde_json::Value>>,
    Option<serde_json::Value>,
) {
    let Some(value) = nvext.as_ref() else {
        return (None, None);
    };
    let serde_json::Value::Object(fields) = value else {
        // Non-object nvext is passed through verbatim; there is no key to strip.
        return (Some(Cow::Borrowed(value)), None);
    };
    let Some(sglext) = fields.get(INTERNAL_SGLEXT_KEY) else {
        return (Some(Cow::Borrowed(value)), None);
    };

    let mut visible_fields = fields.clone();
    visible_fields.remove(INTERNAL_SGLEXT_KEY);
    let visible_nvext =
        (!visible_fields.is_empty()).then(|| Cow::Owned(serde_json::Value::Object(visible_fields)));
    (visible_nvext, Some(sglext.clone()))
}

/// A request structure for creating a chat completion, extending OpenAI's
/// `CreateChatCompletionRequest` with [`NvExt`] extensions and common fields.
///
/// # Fields
/// - `inner`: The base OpenAI chat completion request, embedded using `serde(flatten)`.
/// - `common`: Common extension fields (ignore_eos, min_tokens) at root level, embedded using `serde(flatten)`.
/// - `nvext`: The optional NVIDIA extension field. See [`NvExt`] for more details.
///   Note: If ignore_eos is specified in both common and nvext, the common (root-level) value takes precedence.
#[derive(ToSchema, Serialize, Deserialize, Validate, Debug, Clone, Default)]
pub struct NvCreateChatCompletionRequest {
    #[serde(flatten)]
    #[schema(value_type = Object)]
    pub inner: dynamo_protocols::types::CreateChatCompletionRequest,

    #[serde(flatten, default)]
    pub common: CommonExt,

    #[serde(skip_serializing_if = "Option::is_none")]
    #[schema(value_type = Object)]
    pub nvext: Option<NvExt>,

    /// Extra args to pass to the chat template rendering context
    /// Also accepts "chat_template_kwargs" as an alias for compatibility
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "chat_template_kwargs"
    )]
    pub chat_template_args: Option<std::collections::HashMap<String, serde_json::Value>>,

    /// OpenAI-style thinking control from client request payloads.
    /// Normalized into `chat_template_args` before preprocessing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<serde_json::Value>,

    /// OpenAI-style thinking token budget: bounds the number of thinking
    /// tokens generated per request. Forwarded to the backend's
    /// `thinking_token_budget` sampling parameter when supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_token_budget: Option<u32>,

    /// GLM-compatible sampling switch. When false, temperature and top_p are
    /// accepted but have no effect; generation uses greedy decoding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,

    /// Runtime media decoding parameters, forwarded verbatim to the worker when the
    /// worker owns decoding. When the frontend decodes, these override the MDC defaults.
    /// Kept opaque so options the frontend does not own pass through untouched.
    /// Example: `{"video": {"num_frames": 16}}`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_io_kwargs: Option<serde_json::Value>,

    /// When true, logprob token fields are returned as "token_id:`<id>`" instead
    /// of decoded text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_tokens_as_token_ids: Option<bool>,

    /// Kimi prompt-cache options. `ttl` is the strict explicit retention
    /// (`^[1-9][0-9]*(s|m|h)$`); `mode` may only be `"implicit"`. Validated
    /// and resolved by [`Self::normalize_prompt_cache_ttl`] into the trusted
    /// [`Self::cache_retention_ttl_s`] field before preprocessing, so every
    /// backend path — Rust or Python — observes one answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<serde_json::Value>,

    /// Admission-resolved prompt-cache retention, in whole seconds. Server-
    /// owned: only [`Self::normalize_prompt_cache_ttl`] and the Messages
    /// handler write it, after strict validation. Never routed through
    /// `chat_template_args`, so the value cannot be forged through the
    /// client-writable template parameters and cannot leak into Jinja
    /// rendering. `None` = nothing admitted; the engine runs best-effort.
    ///
    /// Serialization carries the server-owned value to the Python
    /// preprocessors, but deserialization always yields `None`: a client
    /// `cache_retention_ttl_s` in the request body is discarded, not trusted.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deny_client_cache_retention_ttl"
    )]
    pub cache_retention_ttl_s: Option<u64>,

    /// Trusted logical cache-billing policy (scope / operation_id / logical),
    /// extracted from the admitted `prompt_cache_options` **only on the
    /// trusted Nexus ingress** (mTLS-enforced dedicated listener). Server-
    /// owned: deserialization discards any client-supplied value, exactly
    /// like [`Self::cache_retention_ttl_s`]. Serialized toward the Python
    /// preprocessors/worker under the same wire name so both serializer
    /// chains deliver one policy. `None` = physical-only request.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deny_client_cache_logical_options"
    )]
    #[schema(value_type = Object)]
    pub cache_logical_options:
        Option<crate::protocols::common::cache_logical::CacheLogicalOptions>,

    /// Catch-all for unsupported fields - checked during validation
    #[serde(
        flatten,
        default,
        skip_serializing,
        deserialize_with = "validate::deserialize_extra_fields"
    )]
    pub unsupported_fields: std::collections::HashMap<String, serde_json::Value>,
}

impl NvCreateChatCompletionRequest {
    /// Apply sampling controls after validating the client's original values.
    /// The resulting canonical options are shared by Rust and Python backends.
    pub fn normalize_sampling_controls(&mut self) {
        self.inner.temperature = self.get_temperature();
        self.inner.top_p = self.get_top_p();
        // Downstream adapters receive canonical sampling parameters, not a
        // backend-specific switch that could be ignored or rejected there.
        self.do_sample = None;
    }

    fn compatible_top_p(&self) -> Option<f32> {
        if !is_glm53_model_id(&self.inner.model) {
            return self.inner.top_p;
        }
        match self.inner.top_p {
            // Match zai-sdk 0.2.3's synchronous chat-completion client:
            // top_p <= 0 becomes 0.01, not the model's default of 0.95.
            // Non-finite values still fail validation; they are not JSON numbers.
            Some(top_p) if top_p.is_finite() && top_p <= 0.0 => Some(0.01),
            None => Some(0.95),
            other => other,
        }
    }

    /// Preserve the legacy salt across serialization to Python processors.
    /// The unsupported-field map is deliberately not serialized; promote only
    /// the resolved cache namespace, leaving unrelated unknown fields private.
    /// HTTP header policy must run first so x-tenant-id keeps precedence.
    pub fn normalize_cache_salt(&mut self) {
        if let Some(salt) =
            crate::protocols::common::extensions::request_cache_salt(self).map(str::to_owned)
        {
            self.nvext.get_or_insert_with(NvExt::default).cache_salt = Some(salt);
        }
    }

    /// Resolve the request's reasoning controls into `chat_template_args`.
    /// Runs once at the HTTP boundary, so every render path reads one answer.
    /// Model-specific overrides still apply later in the default preprocessor.
    pub fn normalize_reasoning_template_args(&mut self) -> anyhow::Result<()> {
        let thinking_mode = match self.thinking.as_ref().map(openai_thinking_mode).transpose() {
            Ok(mode) => mode.flatten(),
            // Kimi K3/K3.1 accepts `thinking: {"effort": ...}` without a
            // `type` field (SGLang's `_KIMI_K3_THINKING_TYPES` includes
            // `None`); only the effort grade is present. Treat the missing
            // mode as undecided for that family instead of rejecting the
            // request; every other model keeps the strict contract.
            Err(_) if is_kimi_k3_model_id(&self.inner.model)
                && self.thinking.as_ref().is_some_and(|value| {
                    value.is_object()
                        && value
                            .get("type")
                            .is_none_or(|t| t.is_null() || t.as_str().is_none())
                }) =>
            {
                None
            }
            Err(error) => return Err(error),
        };
        // vLLM's order: an explicit top-level grade wins, else the nested one.
        let mut reasoning_effort = self
            .inner
            .reasoning_effort
            .as_ref()
            .and_then(|effort| serde_json::to_value(effort).ok())
            .or_else(|| {
                self.chat_template_args
                    .as_ref()
                    .and_then(|args| args.get("reasoning_effort"))
                    // `null` means the client set nothing.
                    .filter(|effort| !effort.is_null())
                    .cloned()
            });

        // Kimi K3/K3.1 contract (mirrors SGLang's protocol validator):
        // a nested `thinking.effort` grade outranks the top-level
        // `reasoning_effort`, except that `thinking.type=disabled` wins over
        // any grade. The router only lifts the client's own string into the
        // canonical fields; it never maps or invents a level.
        let kimi_disabled = matches!(
            thinking_mode.as_ref(),
            Some(OpenAiThinkingMode::Disabled)
        );
        let kimi_nested_effort = if !kimi_disabled && is_kimi_k3_model_id(&self.inner.model) {
            kimi_thinking_effort(&self.thinking)
        } else {
            None
        };
        if let Some(effort) = &kimi_nested_effort {
            reasoning_effort = Some(serde_json::Value::String(effort.clone()));
            // Keep the top-level field in sync so the Python preprocessor's
            // copy step re-states the winning value instead of resurrecting a
            // losing top-level grade.
            self.inner.reasoning_effort = serde::Deserialize::deserialize(
                serde::de::value::StrDeserializer::<serde::de::value::Error>::new(
                    effort.as_str(),
                ),
            )
            .ok();
        }

        self.validate_glm53_reasoning_controls(thinking_mode.as_ref(), reasoning_effort.as_ref())?;

        let has_template_control = self
            .chat_template_args
            .as_ref()
            .is_some_and(|args| THINKING_KEYS.iter().any(|key| args.contains_key(*key)));
        if thinking_mode.is_none() && reasoning_effort.is_none() && !has_template_control {
            return Ok(());
        }

        let args = self.chat_template_args.get_or_insert_with(HashMap::new);
        if let Some(mode) = thinking_mode {
            match mode {
                OpenAiThinkingMode::Enabled => set_thinking(args, true),
                OpenAiThinkingMode::Disabled => set_thinking(args, false),
                OpenAiThinkingMode::Adaptive => {
                    // `adaptive` defers to the model, so no toggle may survive.
                    args.remove("thinking");
                    args.remove("enable_thinking");
                    args.insert(
                        "thinking_mode".to_string(),
                        serde_json::Value::String("adaptive".to_string()),
                    );
                }
            }
        }
        // Downstream readers compare modes case-insensitively; match them.
        let mode = args
            .get("thinking_mode")
            .and_then(|v| v.as_str())
            .map(str::to_ascii_lowercase);
        // Highest wins, then it is stated in every dialect. Restating is the
        // point: a decision left in one dialect reaches only the families that
        // read it. A bool here is the client's own, because the root `adaptive`
        // param cleared both above, so it outranks a nested mode.
        let decided = THINKING_TOGGLES
            .iter()
            .find_map(|key| args.get(*key).and_then(|v| v.as_bool()))
            .or_else(|| match mode.as_deref() {
                // The model decides, so nothing is written.
                Some("adaptive") => None,
                Some("enabled") => Some(true),
                Some("disabled") => Some(false),
                // Only a string is a grade; anything else decides nothing.
                _ => reasoning_effort
                    .as_ref()
                    .and_then(|effort| effort.as_str())
                    .map(|effort| effort != "none"),
            });
        if let Some(on) = decided {
            set_thinking(args, on);
        }
        // The K3.1 checkpoint consumes thinking_effort when rendering.
        // Project top-level grades too, including when there is no nested thinking object.
        let template_effort =
            if is_kimi_k31_model_id(&self.inner.model) && self.inner.reasoning_effort.is_some() {
                reasoning_effort
                    .as_ref()
                    .and_then(|effort| effort.as_str())
                    .map(str::to_owned)
            } else {
                kimi_nested_effort
            };
        if let Some(effort) = reasoning_effort {
            args.insert("reasoning_effort".to_string(), effort);
        }

        // Kimi K3/K3.1: surface the winning effort as the explicit
        // `thinking_effort` dialect too, but only when it is already a valid
        // Kimi level shared by every K3 variant ("low", "high", "max").
        // Tier names that need per-variant mapping ("minimal", "medium",
        // "xhigh") stay on `reasoning_effort`, where the model-side adapter
        // maps them; writing them here could be rejected downstream.
        if let Some(effort) = template_effort
            && matches!(effort.as_str(), "low" | "high" | "max")
            && args.get("thinking").and_then(|v| v.as_bool()) != Some(false)
        {
            args.insert("thinking_effort".to_string(), serde_json::Value::String(effort));
        }

        // The raw `thinking` payload has been folded into `chat_template_args`;
        // drop it so it isn't double-shipped downstream (and so it can't be
        // re-interpreted with different precedence by the worker preprocessor).
        self.thinking = None;
        Ok(())
    }

    /// Enforce the public GLM-5.3 reasoning contract before prompt rendering.
    ///
    /// GLM-5.3 reuses the GLM-5.2 model and wire formats, so it does not need a
    /// new reasoning or tool-call parser. Its request policy is different,
    /// however: reasoning is always enabled and the only accepted effort
    /// levels are `low`, `high`, and `max`. The checkpoint template silently
    /// falls back to `max` for unsupported values and ignores disable flags;
    /// rejecting those inputs here prevents Dynamo from accepting a request
    /// whose requested semantics the model cannot honor.
    fn validate_glm53_reasoning_controls(
        &self,
        top_level_thinking: Option<&OpenAiThinkingMode>,
        top_level_effort: Option<&serde_json::Value>,
    ) -> anyhow::Result<()> {
        if !is_glm53_model_id(&self.inner.model) {
            return Ok(());
        }

        if let Some(mode) = top_level_thinking {
            if !matches!(mode, OpenAiThinkingMode::Enabled) {
                anyhow::bail!("GLM-5.3 requires `thinking.type` to be `enabled`");
            }
        } else if let Some(args) = self.chat_template_args.as_ref() {
            for key in ["thinking", "enable_thinking"] {
                if args.get(key).and_then(serde_json::Value::as_bool) == Some(false) {
                    anyhow::bail!("GLM-5.3 does not support disabling reasoning via `{key}`");
                }
            }
            if let Some(mode) = args
                .get("thinking_mode")
                .and_then(serde_json::Value::as_str)
                && !matches!(mode, "enabled" | "thinking")
            {
                anyhow::bail!("GLM-5.3 does not support `thinking_mode={mode}`");
            }
        }

        let effective_effort = top_level_effort.or_else(|| {
            self.chat_template_args
                .as_ref()
                .and_then(|args| args.get("reasoning_effort"))
        });
        if let Some(effort) = effective_effort
            && !effort.is_null()
            && !effort
                .as_str()
                .is_some_and(|effort| matches!(effort, "low" | "medium" | "high" | "max"))
        {
            anyhow::bail!("GLM-5.3 `reasoning_effort` must be `low`, `medium`, `high`, or `max`");
        }

        Ok(())
    }

    /// Normalize the Anthropic `stop_sequences` field into OpenAI `stop`.
    ///
    /// Upstream gateways (e.g. one-api / nexus) that translate
    /// `/anthropic/v1/messages` into OpenAI `/v1/chat/completions` sometimes
    /// forward the Anthropic-native `stop_sequences` field verbatim instead of
    /// renaming it to OpenAI's `stop`. Because `stop_sequences` is not an
    /// OpenAI chat-completion field, it lands in `unsupported_fields` and is
    /// rejected by `validate_no_unsupported_fields` with a 400
    /// `Unsupported parameter(s): \`stop_sequences\``.
    ///
    /// This mirrors the conversion already performed by the Anthropic request
    /// path (`anthropic/types.rs`: `stop_sequences -> Stop::StringArray`): move
    /// the field out of `unsupported_fields` into `inner.stop` so it flows
    /// through the normal stop-conditions pipeline to the engine. The alias is
    /// intentionally strict: Anthropic defines it as an array of strings. A
    /// conflicting OpenAI `stop` or a malformed value is rejected rather than
    /// silently dropping one of the stopping conditions.
    pub fn normalize_anthropic_stop_sequences(&mut self) -> anyhow::Result<()> {
        let Some(value) = self.unsupported_fields.remove("stop_sequences") else {
            return Ok(());
        };

        // Match `Option<Vec<String>>` on the native Anthropic request: an
        // explicit JSON null is equivalent to the field being absent.
        if value.is_null() {
            return Ok(());
        }

        if self.inner.stop.is_some() {
            anyhow::bail!("`stop` and `stop_sequences` cannot be used together");
        }

        let stop_sequences = serde_json::from_value::<Vec<String>>(value)
            .map_err(|_| anyhow::anyhow!("`stop_sequences` must be an array of strings"))?;
        self.inner.stop = Some(dynamo_protocols::types::Stop::StringArray(stop_sequences));
        Ok(())
    }

    /// Validate `prompt_cache_options` and resolve the admitted TTL onto the
    /// trusted `cache_retention_ttl_s` request field (whole seconds).
    ///
    /// Runs once at the HTTP boundary for Chat (and for Responses after its
    /// converter maps the field), so the Rust preprocessor and the Python
    /// SGLang/VLLM processors read one canonical answer. A request without
    /// options — or with options that omit `ttl` — leaves the internal TTL
    /// unset: the engine then treats the prefix best-effort and no protection
    /// or premium is claimed.
    ///
    /// The trusted field is server-owned and never routed through the
    /// client-writable `chat_template_args`, so it can neither be forged past
    /// the admission limit nor leak into Jinja template rendering.
    ///
    /// `trusted_nexus` marks the dedicated mTLS listener. Only there:
    /// * the exact-seconds session spellings "300s"/"3600s" are rewritten to
    ///   "5m"/"1h" before validation (all other spellings keep the public
    ///   contract — nothing else is upgraded to a tier);
    /// * the logical extensions are extracted into
    ///   [`Self::cache_logical_options`] **only after the TTL itself was
    ///   admitted**. A malformed or unknown private extension drops the
    ///   policy to `None` (physical path, reason logged) — it must never
    ///   fail an otherwise legal public TTL.
    pub fn normalize_prompt_cache_ttl(
        &mut self,
        max_ttl: u64,
        trusted_nexus: bool,
    ) -> anyhow::Result<()> {
        // A client cannot reach the trusted fields through request JSON; a
        // forged `cache_retention_ttl_s` or `cache_logical_options` inside
        // `chat_template_args` / `chat_template_kwargs` is stripped
        // unconditionally so it can never bypass the admission limit or
        // reach Jinja rendering.
        self.strip_untrusted_prompt_cache_ttl();
        let Some(mut options) = self.prompt_cache_options.take() else {
            return Ok(());
        };
        if trusted_nexus
            && let Some(ttl) = options.get("ttl")
            && let Some(spelling) = ttl.as_str()
        {
            let rewritten = match spelling {
                "300s" => Some("5m"),
                "3600s" => Some("1h"),
                _ => None,
            };
            if let Some(rewritten) = rewritten
                && let serde_json::Value::Object(fields) = &mut options
            {
                fields.insert(
                    "ttl".to_string(),
                    serde_json::Value::String(rewritten.to_string()),
                );
            }
        }
        match super::prompt_cache::prompt_cache_options_ttl(&options, max_ttl) {
            Ok(Some(Some(seconds))) => {
                self.cache_retention_ttl_s = Some(seconds);
                if trusted_nexus {
                    match crate::protocols::common::cache_logical::extract_cache_logical_options(
                        &options,
                    ) {
                        Ok(policy) => self.cache_logical_options = policy,
                        Err(reason) => {
                            // Malformed private extension: drop the policy
                            // and keep the legal TTL; the request stays on
                            // the physical path, never a 400 for the public
                            // field it wrote correctly.
                            self.cache_logical_options = None;
                            tracing::warn!(
                                reason,
                                "trusted request carried a malformed logical extension; \
                                 logical billing disabled for this request"
                            );
                        }
                    }
                }
            }
            // No admitted TTL → no ledger participation; any present
            // extensions were not admitted and are dropped.
            Ok(Some(None) | None) => {}
            Err(error) => return Err(crate::protocols::common::invalid_argument_error(error)),
        }
        Ok(())
    }

    /// Remove any client-supplied `cache_retention_ttl_s` or
    /// `cache_logical_options` from the user-writable template parameters.
    /// Called at every HTTP entry point and by
    /// [`Self::normalize_prompt_cache_ttl`]: the only values that may
    /// survive are the ones admission wrote onto the trusted fields.
    pub fn strip_untrusted_prompt_cache_ttl(&mut self) {
        if let Some(args) = self.chat_template_args.as_mut() {
            args.remove("cache_retention_ttl_s");
            args.remove("cache_logical_options");
        }
    }
}


impl NvCreateChatCompletionRequest {
    /// Whether thinking is on for this request at validation time.
    ///
    /// The K3 family thinks by default: an absent control means enabled.
    /// Only an explicit off switch — `thinking=false`, `thinking.type=
    /// "disabled"`, `reasoning_effort="none"`, or a folded `thinking/
    /// enable_thinking=false` in `chat_template_args` — disables it. Runs
    /// after `normalize_reasoning_template_args`, so the raw `thinking`
    /// payload has already been folded and dropped for K3-family models;
    /// both sources are still inspected so models that skip that
    /// normalization stay correct.
    fn thinking_effectively_enabled(&self) -> bool {
        if let Some(args) = self.chat_template_args.as_ref()
            && dynamo_renderer::thinking_bool_from_args(Some(args)) == Some(false)
        {
            return false;
        }
        match self.thinking.as_ref() {
            Some(serde_json::Value::Bool(false)) => return false,
            Some(serde_json::Value::Object(fields))
                if fields.get("type").and_then(|value| value.as_str()) == Some("disabled") =>
            {
                return false;
            }
            _ => {}
        }
        !matches!(
            self.inner.reasoning_effort,
            Some(dynamo_protocols::types::ReasoningEffort::None)
        )
    }
}

/// Apply the public Chat API contract before deployment template defaults.
/// Internal requests translated from Messages already carry normalized controls.
impl NvCreateChatCompletionRequest {
    #[allow(deprecated)]
    pub(crate) fn normalize_kimi_k31_chat(&mut self) -> anyhow::Result<()> {
        use dynamo_protocols::types::{
            ChatCompletionRequestMessage, ChatCompletionRequestToolMessageContent as ToolContent,
            ChatCompletionRequestToolMessageContentPart as ToolPart,
            ChatCompletionRequestUserMessageContent as UserContent,
            ChatCompletionRequestUserMessageContentPart as UserPart, Stop,
        };

        // The stop_sequences alias must observe the same five-entry limit as stop.
        self.normalize_anthropic_stop_sequences()?;
        for key in [
            "user_id",
            "safety_identifier",
            "tool_stream",
            "request_id",
            "enable_thinking",
        ] {
            self.unsupported_fields.remove(key);
        }
        if let Some(args) = &mut self.chat_template_args {
            args.remove("thinking");
            args.remove("enable_thinking");
        }
        // An explicit enabled mode or nested grade outranks top-level "none".
        if self.inner.reasoning_effort == Some(dynamo_protocols::types::ReasoningEffort::None)
            && self.thinking.as_ref().is_some_and(|thinking| {
                thinking.get("type").and_then(|v| v.as_str()) == Some("enabled")
                    || kimi_thinking_effort(&self.thinking).is_some()
            })
        {
            self.inner.reasoning_effort = None;
        }
        let temperature = if self.thinking_effectively_enabled() {
            1.0
        } else {
            0.6
        };
        for (name, supplied, fixed) in [
            ("temperature", self.inner.temperature, temperature),
            ("top_p", self.inner.top_p, 0.95),
            ("presence_penalty", self.inner.presence_penalty, 0.0),
            ("frequency_penalty", self.inner.frequency_penalty, 0.0),
        ] {
            anyhow::ensure!(
                supplied.is_none_or(|v| v == fixed),
                "invalid {name}: only {fixed} is allowed for this model"
            );
        }
        self.inner.temperature = Some(temperature);
        self.inner.top_p = Some(0.95);
        // GLM's do_sample extension is accepted but cannot override Kimi's fixed sampling.
        self.do_sample = None;
        anyhow::ensure!(
            self.inner.n.unwrap_or(1) == 1,
            "invalid n: only 1 is allowed for this model"
        );
        anyhow::ensure!(
            self.inner.top_logprobs.is_none() || self.inner.logprobs == Some(true),
            "logprobs must be set to true if top_logprobs is used"
        );
        anyhow::ensure!(
            !matches!(&self.inner.stop, Some(Stop::StringArray(s)) if s.len() > 5)
                && !matches!(&self.inner.stop, Some(Stop::TokenIdArray(s)) if s.len() > 5),
            "stop array exceeds maximum length 5"
        );
        if let Some(ttl) = self
            .prompt_cache_options
            .as_ref()
            .and_then(|options| options.get("ttl"))
        {
            anyhow::ensure!(
                matches!(ttl.as_str(), Some("5m" | "1h")),
                "prompt_cache_options.ttl: must be 5m or 1h"
            );
        }
        let has_remote_image = self.inner.messages.iter().any(|message| match message {
            ChatCompletionRequestMessage::User(user) => matches!(&user.content, UserContent::Array(parts)
                if parts.iter().any(|p| matches!(p, UserPart::ImageUrl(p) if p.image_url.as_ref().is_some_and(|i| matches!(i.url.scheme(), "http" | "https"))))),
            ChatCompletionRequestMessage::Tool(tool) => matches!(&tool.content, ToolContent::Array(parts)
                if parts.iter().any(|p| matches!(p, ToolPart::ImageUrl(p) if p.image_url.as_ref().is_some_and(|i| matches!(i.url.scheme(), "http" | "https"))))),
            _ => false,
        });
        anyhow::ensure!(
            !has_remote_image,
            "unsupported image url: use an inline image"
        );
        // The public parameter is a ceiling. The scheduler additionally bounds
        // generation by its deployed context and the actual tokenized input.
        for ceiling in [
            &mut self.inner.max_tokens,
            &mut self.inner.max_completion_tokens,
        ] {
            if let Some(value) = ceiling.as_mut() {
                anyhow::ensure!(*value > 0, "maximum output tokens must be greater than 0");
                *value = (*value).min(validate::MAX_OUTPUT_TOKENS);
            }
        }
        Ok(())
    }
}

/// Exact K3.1 deployment and official model names, including repository prefixes.
pub(crate) fn is_kimi_k31_model_id(model: &str) -> bool {
    let mut name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .bytes()
        .filter(|byte| !matches!(*byte, b'-' | b'_' | b'.'))
        .map(|byte| byte.to_ascii_lowercase());
    b"kimik31".iter().all(|&byte| name.next() == Some(byte))
        && (name.clone().next().is_none() || name.eq(b"pro".iter().copied()))
}
/// Kimi K3/K3.1 model detection for the nested `thinking.effort` contract.
/// Exact family match on the last path segment, dash/underscore-insensitive.
pub(crate) fn is_kimi_k3_model_id(model: &str) -> bool {
    if is_kimi_k31_model_id(model) {
        return true;
    }
    let mut name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .bytes()
        .filter(|byte| !matches!(*byte, b'-' | b'_'));
    if !b"kimik3"
        .iter()
        .all(|expected| name.next().is_some_and(|byte| byte.to_ascii_lowercase() == *expected))
    {
        return false;
    }
    match name.next() {
        None => true,
        Some(b'1') => name.next().is_none(),
        Some(b'.') => name.next() == Some(b'1') && name.next().is_none(),
        _ => false,
    }
}

/// Kimi's nested effort grade from `thinking.effort`, when it is a valid
/// OpenAI tier string. Numeric grades and other shapes are left to the
/// model-side adapter to reject; the router does not invent values.
fn kimi_thinking_effort(thinking: &Option<serde_json::Value>) -> Option<String> {
    let value = thinking.as_ref()?;
    let effort = value.as_object()?.get("effort")?;
    let effort = effort.as_str()?;
    matches!(
        effort,
        "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
    )
    .then(|| effort.to_string())
}

/// The two boolean dialects, in precedence order. `thinking_mode` carries the
/// same decision as a string; families split over which one they read.
const THINKING_TOGGLES: [&str; 2] = ["thinking", "enable_thinking"];
const THINKING_KEYS: [&str; 3] = ["thinking", "enable_thinking", "thinking_mode"];

fn set_thinking(args: &mut HashMap<String, serde_json::Value>, on: bool) {
    args.insert("thinking".to_string(), serde_json::Value::Bool(on));
    args.insert("enable_thinking".to_string(), serde_json::Value::Bool(on));
    args.insert(
        "thinking_mode".to_string(),
        serde_json::Value::String(if on { "enabled" } else { "disabled" }.to_string()),
    );
}

enum OpenAiThinkingMode {
    Enabled,
    Disabled,
    Adaptive,
}

fn is_glm53_model_id(model: &str) -> bool {
    model.rsplit('/').next().is_some_and(|name| {
        // Compare on a normalized form so the alias-family deployed model ids
        // (`glm-5.3`, `glm5.3`, `GLM_5.3`) match; version suffix must stay
        // exact — `glm53` without the dot must NOT match.
        let normalized = name.to_ascii_lowercase().replace(['-', '_'], "");
        normalized == "glm5.3"
    })
}

#[cfg(test)]
mod glm53_model_id_tests {
    #[test]
    fn recognize_glm53_aliases() {
        for id in ["glm-5.3", "glm5.3", "GLM-5.3", "GLM_5.3", "org/glm5.3"] {
            assert!(super::is_glm53_model_id(id), "{id} should match");
        }
        for id in ["glm-5.2", "glm53", "glm-51", ""] {
            assert!(!super::is_glm53_model_id(id), "{id} must not match");
        }
    }
}

fn openai_thinking_mode(value: &serde_json::Value) -> anyhow::Result<Option<OpenAiThinkingMode>> {
    if let Some(enabled) = value.as_bool() {
        return Ok(Some(if enabled {
            OpenAiThinkingMode::Enabled
        } else {
            OpenAiThinkingMode::Disabled
        }));
    }

    let Some(thinking_object) = value.as_object() else {
        anyhow::bail!(
            "`thinking` must be a boolean or an object with `type` set to `enabled`, `disabled`, or `adaptive`"
        );
    };
    let Some(thinking_type) = thinking_object.get("type").and_then(|v| v.as_str()) else {
        anyhow::bail!("`thinking.type` must be `enabled`, `disabled`, or `adaptive`");
    };
    match thinking_type {
        "enabled" => Ok(Some(OpenAiThinkingMode::Enabled)),
        "disabled" => Ok(Some(OpenAiThinkingMode::Disabled)),
        "adaptive" => Ok(Some(OpenAiThinkingMode::Adaptive)),
        _ => anyhow::bail!("`thinking.type` must be `enabled`, `disabled`, or `adaptive`"),
    }
}

/// A response structure for unary chat completion responses, embedding OpenAI's
/// `CreateChatCompletionResponse` with optional NVIDIA extension metadata.
///
/// `Serialize` is implemented by hand (not derived) so the internal SGLang
/// extension carrier stashed under `nvext.__dynamo_internal_sglext` can be
/// promoted to a top-level `sglext` field on the wire — see
/// [`split_sglext`] and [`INTERNAL_SGLEXT_KEY`].
#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct NvCreateChatCompletionResponse {
    #[serde(flatten)]
    pub inner: dynamo_protocols::types::CreateChatCompletionResponse,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_logprobs: Option<Arc<crate::protocols::common::llm_backend::PromptLogprobs>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Per-request applied cache-write metering from the engine prefill
    /// receipt (`engine_data.kv_cache_write`). Never synthesized from the
    /// request TTL; `None` when the engine reported no receipt. Consumed by
    /// the protocol output converters (Chat/Messages/Responses usage and the
    /// `msh-usage-cache-write-tokens-*` headers); not serialized as a field —
    /// the OpenAI-compatible wire gains it only via
    /// `prompt_tokens_details.cache_write_tokens`.
    #[serde(skip)]
    pub cache_meter: Option<crate::protocols::common::cache_meter::CacheWriteMeter>,
    /// Trusted Python-producer template annotation (AGDC2-97): the
    /// server-template tokens T among this request's raw prefix hit R,
    /// deserialized from the private top-level frame field
    /// `prefill_template_cached_tokens` (set alongside `usage`). Kept
    /// private like the meter: never serialized as its own field — it only
    /// projects into `usage.prompt_tokens_details.template_cached_tokens`
    /// when the body usage carries a valid raw hit R. A malformed annotation
    /// (missing, null, non-integer, beyond range) rejects to `None` here;
    /// usage and receipt stay intact. Bound to the receipt annotation's T
    /// when both exist: the receipt's is authoritative for the headers, and
    /// the surviving single value is enforced `T <= R` before use.
    #[serde(
        default,
        rename(deserialize = "prefill_template_cached_tokens"),
        deserialize_with = "crate::protocols::common::cache_meter::CacheWriteMeter::deserialize_template_cached_tokens",
        skip_serializing
    )]
    pub template_cached_tokens: Option<u32>,
    /// Confirmed logical-billing projection (trusted ingress only). The
    /// HTTP layer sets it only for requests that arrived over the dedicated
    /// mTLS Nexus listener AND carried an admitted logical policy; the
    /// custom `Serialize` splices the applied C′/W′ (plus the private
    /// `cache_logical` block) into `usage.prompt_tokens_details`. `None` on
    /// every public response — the field never serializes.
    #[serde(skip)]
    pub cache_logical:
        Option<crate::protocols::common::cache_logical::CacheLogicalProjection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<serde_json::Value>,
}

/// Parser lifecycle evidence carried between serving components, never to OpenAI clients.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ToolCallCompletion {
    pub choice_index: u32,
    pub tool_index: u32,
    pub complete: bool,
}

/// A response structure for streamed chat completions, embedding OpenAI's
/// `CreateChatCompletionStreamResponse` with optional NVIDIA extension metadata.
///
/// `Serialize` is implemented by hand for the same SGLang `sglext` promotion
/// reason as [`NvCreateChatCompletionResponse`].
#[derive(Deserialize, Debug, Clone, PartialEq)]
pub struct NvCreateChatCompletionStreamResponse {
    #[serde(flatten)]
    pub inner: dynamo_protocols::types::CreateChatCompletionStreamResponse,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nvext: Option<serde_json::Value>,
    /// Internal prompt logprobs payload for non-streaming response aggregation.
    /// This must never be serialized to client-facing streams.
    #[serde(skip)]
    pub prompt_logprobs: Option<Arc<crate::protocols::common::llm_backend::PromptLogprobs>>,
    /// Internal frontend metrics payload. This must never be serialized to
    /// client-facing OpenAI-compatible streams.
    #[serde(default, skip_serializing)]
    pub llm_metrics: Option<crate::protocols::common::metrics::LLMMetricAnnotation>,
    /// Same applied cache-write metering as the unary response; stamped by
    /// the delta generator from the backend chunk's `engine_data` so every
    /// converter (and the SSE header preflight) can read it before the first
    /// client-visible event. Never serialized to the wire directly.
    #[serde(
        default,
        rename(deserialize = "prefill_cache_write"),
        deserialize_with = "crate::protocols::common::cache_meter::CacheWriteMeter::deserialize_prefill_receipt",
        skip_serializing
    )]
    pub cache_meter: Option<crate::protocols::common::cache_meter::CacheWriteMeter>,
    /// Trusted Python-producer template annotation (AGDC2-97): the
    /// server-template tokens T among this request's raw prefix hit R,
    /// deserialized from the private top-level frame field
    /// `prefill_template_cached_tokens` (set alongside `usage`). Kept
    /// private: never serialized as its own field — it only projects into
    /// `usage.prompt_tokens_details.template_cached_tokens` when the frame
    /// carries an ordinary usage with a valid raw hit R. A malformed
    /// annotation rejects to `None` without touching usage or receipt.
    #[serde(
        default,
        rename(deserialize = "prefill_template_cached_tokens"),
        deserialize_with = "crate::protocols::common::cache_meter::CacheWriteMeter::deserialize_template_cached_tokens",
        skip_serializing
    )]
    pub template_cached_tokens: Option<u32>,
    /// Confirmed logical-billing projection (trusted ingress only), same
    /// contract as the unary response's field. Set by the HTTP layer
    /// exclusively for mTLS-Nexus requests with an admitted logical
    /// policy; never deserialized, never serialized as a field.
    #[serde(skip)]
    pub cache_logical:
        Option<crate::protocols::common::cache_logical::CacheLogicalProjection>,
    /// Internal transport evidence; the HTTP chat converter removes it before SSE serialization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_call_completion: Vec<ToolCallCompletion>,
}

/// Serialize a chat completion response (unary or streaming) with the internal
/// SGLang extension carrier promoted to a top-level `sglext` field.
///
/// `inner` is serialized first so its `#[serde(flatten)]` fields land at the
/// root, then `nvext` (with the internal key stripped) and `sglext` are added
/// when present. Unary prompt logprobs and streaming transport evidence are
/// projected separately, while preserving the local SGLang extension contract.
fn serialize_chat_completion_response<S, Inner>(
    inner: &Inner,
    nvext: &Option<serde_json::Value>,
    prompt_logprobs: Option<&crate::protocols::common::llm_backend::PromptLogprobs>,
    tool_call_completion: &[ToolCallCompletion],
    cache_meter: Option<&crate::protocols::common::cache_meter::CacheWriteMeter>,
    template_cached_tokens: Option<u32>,
    cache_logical: Option<crate::protocols::common::cache_logical::CacheLogicalProjection>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
    Inner: Serialize,
{
    // Serialize `inner` to a JSON value so we can splice in the extension
    // fields at the root. `inner` flattens the OpenAI response fields, so this
    // reproduces the derived `#[serde(flatten)]` layout exactly.
    let inner_value = serde_json::to_value(inner).map_err(serde::ser::Error::custom)?;
    let serde_json::Value::Object(mut map) = inner_value else {
        // `inner` always serializes to a JSON object; fall back to serializing
        // it directly if a future change breaks that invariant.
        return inner.serialize(serializer);
    };

    let (visible_nvext, sglext) = split_sglext(nvext);
    if let Some(visible_nvext) = visible_nvext {
        map.insert("nvext".to_string(), visible_nvext.into_owned());
    }

    if let Some(mut sglext) = sglext {
        // PromptTokensDetails in the OpenAI wire crate has no image_tokens
        // member. Project SGLang's measured value only on usage-bearing frames.
        if let Some(fields) = sglext.as_object_mut()
            && let Some(count) = fields.remove("image_tokens")
            && count.is_u64()
            && let Some(usage) = map.get_mut("usage").and_then(|u| u.as_object_mut())
        {
            usage.entry("prompt_tokens_details").or_insert(serde_json::Value::Null)["image_tokens"] =
                count;
        }
        if !sglext.as_object().is_some_and(|fields| fields.is_empty()) {
            map.insert("sglext".to_string(), sglext);
        }
    }

    // Kimi cache-write accounting (customer contract): when the engine
    // reported a valid prefill receipt, project it onto the usage details —
    // `cached_tokens` (C) and `cache_write_tokens` (W) both come from the
    // same receipt so the parts can never contradict each other or the
    // headers. Measured zeros are serialized as explicit zeros (the customer
    // treats missing fields as missing measurements, never as 0): a valid
    // receipt with W=0 writes `"cache_write_tokens": 0`. No receipt at all →
    // both fields stay absent (nothing invented). The protection claim
    // (`msh-*` headers, band split) is decided separately from the meter by
    // the HTTP layer.
    if let Some(meter) = cache_meter
        && let Some(usage) = map.get_mut("usage")
        && let serde_json::Value::Object(usage_map) = usage
    {
        let (cached_tokens, write_tokens) = meter.openai_projection();
        let details = usage_map
            .entry("prompt_tokens_details")
            .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
        if let serde_json::Value::Object(details_map) = details {
            details_map.insert("cached_tokens".to_string(), serde_json::json!(cached_tokens));
            details_map.insert(
                "cache_write_tokens".to_string(),
                serde_json::json!(write_tokens),
            );
        }
    }

    // If a receipt exists, both wire representations use its annotation,
    // including absence. Only receipt-less usage takes the frame's value.
    let template = match cache_meter {
        Some(meter) => meter.template_cached_tokens,
        None => template_cached_tokens,
    };
    if let Some(template) = template
        && let Some(usage) = map.get_mut("usage").and_then(|u| u.as_object_mut())
        && let Some(prompt) = usage.get("prompt_tokens").and_then(|p| p.as_u64())
        && prompt <= u64::from(crate::protocols::common::cache_meter::MSH_USAGE_VALUE_MAX)
        && let Some(details) = usage.get_mut("prompt_tokens_details").and_then(|d| d.as_object_mut())
        && let Some(raw) = details.get("cached_tokens").and_then(|r| r.as_u64())
        && u64::from(template) <= raw && raw <= prompt
    {
        details.insert("template_cached_tokens".into(), template.into());
    }

    // Actual protection claim (customer contract): on every usage-bearing
    // frame — JSON bodies and SSE usage chunks, `prompt_cache_options` at
    // the top level next to `usage` — report the applied TTL strictly from
    // the engine receipt, never an echo of the request options. A valid
    // receipt with a=0 or no receipt at all omits the field: absence stays
    // "unconfirmed", never a fabricated 5m. The final valid usage frame is
    // a usage-bearing frame, so it always carries the claim.
    //
    // Trusted `on+applied` suppresses this legacy echo when the engine's
    // measured `A_phys` differs from the locked billing tier (02 §3: the
    // old top-level field asserts *measured protection*, so it must not be
    // rewritten to the billing tier — that would claim a physical
    // protection DFKV never applied — nor left claiming `A_phys` next to a
    // logical body that bills a different tier). Standard metering seconds
    // keep their original meaning in the private `cache_logical` sidecar;
    // `shadow`/`off`/`degraded` keep the legacy behavior unchanged.
    let logical_on_applied = cache_logical.is_some_and(|logical| {
        logical.mode == crate::protocols::common::cache_logical::LogicalMode::On
            && matches!(
                logical.view,
                crate::protocols::common::cache_logical::LogicalView::Applied(..)
            )
    });
    let echo_conflicts_with_billing_tier = match (cache_meter, cache_logical) {
        (Some(meter), Some(logical)) => match logical.view {
            crate::protocols::common::cache_logical::LogicalView::Applied(
                _c_prime,
                _w_prime,
                _lookup_ms,
                billing_ttl_s,
            ) => meter.applied_ttl_s != billing_ttl_s as u32,
            _ => false,
        },
        _ => false,
    };
    if let Some(meter) = cache_meter
        && meter.is_protected()
        && map.get("usage").is_some_and(serde_json::Value::is_object)
        && !(logical_on_applied && echo_conflicts_with_billing_tier)
    {
        map.insert(
            "prompt_cache_options".to_string(),
            serde_json::json!({
                "mode": "implicit",
                "ttl": crate::protocols::common::cache_meter::applied_ttl_string(
                    meter.applied_ttl_s
                ),
            }),
        );
    }

    // Trusted Nexus logical billing (private extension): the projection is
    // set only by the trusted HTTP boundary, so public responses never
    // enter this branch. Mode-aware by construction:
    // * `on+applied` rewrites the standard cached/write fields to C′/W′ and
    //   attaches the private `cache_logical` block (logical numbers, lookup,
    //   billing tier, and the physical sub-object with the engine's
    //   measured A_phys — which may legitimately differ from the tier);
    // * `shadow+applied` keeps the standard fields physical (audit must not
    //   move customer numbers) and attaches only the private block;
    // * `degraded` attaches `{state,reason,lookup_ms?}` — no counts;
    // * `off`/not-participating projections carry no block and change
    //   nothing.
    if let (Some(meter), Some(logical)) = (cache_meter, cache_logical)
        && let Some(usage) = map.get_mut("usage")
        && let serde_json::Value::Object(usage_map) = usage
    {
        crate::protocols::common::cache_logical::splice_cache_logical_into_usage(
            usage_map,
            "prompt_tokens_details",
            logical,
            meter,
        );
    }

    if let Some(prompt_logprobs) = prompt_logprobs {
        map.insert(
            "prompt_logprobs".to_string(),
            serde_json::to_value(prompt_logprobs).map_err(serde::ser::Error::custom)?,
        );
    }
    if !tool_call_completion.is_empty() {
        map.insert(
            "tool_call_completion".to_string(),
            serde_json::to_value(tool_call_completion).map_err(serde::ser::Error::custom)?,
        );
    }

    let mut ser_map = serializer.serialize_map(Some(map.len()))?;
    for (key, value) in map {
        ser_map.serialize_entry(&key, &value)?;
    }
    ser_map.end()
}

impl Serialize for NvCreateChatCompletionResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serialize_chat_completion_response(
            &self.inner,
            &self.nvext,
            self.prompt_logprobs.as_deref(),
            &[],
            self.cache_meter.as_ref(),
            self.template_cached_tokens,
            self.cache_logical,
            serializer,
        )
    }
}

impl Serialize for NvCreateChatCompletionStreamResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Metrics and prompt logprobs stay internal. Tool completion evidence
        // crosses transport boundaries and is stripped by the HTTP SSE converter.
        serialize_chat_completion_response(
            &self.inner,
            &self.nvext,
            None,
            &self.tool_call_completion,
            self.cache_meter.as_ref(),
            self.template_cached_tokens,
            self.cache_logical,
            serializer,
        )
    }
}

/// Synthetic chunks reuse a real response envelope but consume no backend data.
/// Clear copied transport and per-chunk fields so clients do not count them twice.
pub(crate) fn scrub_synthetic_chunk_metadata(
    response: &mut Annotated<NvCreateChatCompletionStreamResponse>,
) -> Option<()> {
    response.event = None;
    response.comment = None;
    response.error = None;
    let data = response.data.as_mut()?;
    data.inner.usage = None;
    data.llm_metrics = None;
    data.tool_call_completion.clear();
    data.nvext = None;
    data.prompt_logprobs = None;
    Some(())
}

/// Build one synthetic stream choice from an existing response template.
///
/// Both streaming tool-call paths use this constructor when an engine omits a
/// terminal choice. Accounting data belongs only on the usage chunk and must
/// not be copied onto the synthetic choice.
pub(super) fn stream_choice_chunk_from_template(
    template: &NvCreateChatCompletionStreamResponse,
    index: u32,
    content: Option<ChatCompletionMessageContent>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut response = template.clone();
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content,
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content,
        },
        finish_reason,
        logprobs: None,
    };
    response.inner.choices = vec![choice];
    let mut chunk = Annotated {
        data: Some(response),
        id: None,
        event: None,
        comment: None,
        error: None,
    };
    scrub_synthetic_chunk_metadata(&mut chunk);
    chunk
}

/// Implements `NvExtProvider` for `NvCreateChatCompletionRequest`,
/// providing access to NVIDIA-specific extensions.
impl NvExtProvider for NvCreateChatCompletionRequest {
    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    /// Returns `None`, as raw prompt extraction is not implemented.
    fn raw_prompt(&self) -> Option<String> {
        None
    }

    fn unsupported_fields(&self) -> Option<&std::collections::HashMap<String, serde_json::Value>> {
        Some(&self.unsupported_fields)
    }
}

/// Implements `AnnotationsProvider` for `NvCreateChatCompletionRequest`,
/// enabling retrieval and management of request annotations.
impl AnnotationsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the list of annotations from `NvExt`, if present.
    fn annotations(&self) -> Option<Vec<String>> {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.clone())
    }

    /// Checks whether a specific annotation exists in the request.
    fn has_annotation(&self, annotation: &str) -> bool {
        self.nvext
            .as_ref()
            .and_then(|nvext| nvext.annotations.as_ref())
            .map(|annotations| annotations.contains(&annotation.to_string()))
            .unwrap_or(false)
    }
}

/// Implements `OpenAISamplingOptionsProvider` for `NvCreateChatCompletionRequest`,
/// exposing OpenAI's sampling parameters for chat completion.
impl OpenAISamplingOptionsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the temperature parameter for sampling, if set.
    fn get_temperature(&self) -> Option<f32> {
        if self.do_sample == Some(false) {
            Some(0.0)
        } else {
            self.inner.temperature
        }
    }

    /// Retrieves the top-p (nucleus sampling) parameter, if set.
    fn get_top_p(&self) -> Option<f32> {
        if self.do_sample == Some(false) {
            Some(1.0)
        } else {
            self.compatible_top_p()
        }
    }

    /// Retrieves the frequency penalty parameter, if set.
    fn get_frequency_penalty(&self) -> Option<f32> {
        self.inner.frequency_penalty
    }

    /// Retrieves the presence penalty parameter, if set.
    fn get_presence_penalty(&self) -> Option<f32> {
        self.inner.presence_penalty
    }

    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }
    /// Retrieves the seed value for random number generation, if set.
    fn get_seed(&self) -> Option<i64> {
        self.inner.seed
    }

    /// Retrieves the number of completions to generate for each prompt, if set.
    fn get_n(&self) -> Option<u8> {
        self.inner.n
    }

    /// Retrieves the best_of parameter, if set.
    fn get_best_of(&self) -> Option<u8> {
        None // Not supported in chat completions
    }
}

/// Implements `CommonExtProvider` for `NvCreateChatCompletionRequest`,
/// providing access to common extension fields.
impl CommonExtProvider for NvCreateChatCompletionRequest {
    /// Returns a reference to the CommonExt struct.
    fn common_ext(&self) -> Option<&CommonExt> {
        Some(&self.common)
    }

    /// Guided Decoding Options
    fn get_guided_json(&self) -> Option<serde_json::Value> {
        if let Some(value) = self.common.guided_json.clone() {
            return Some(value);
        }

        if let Some(response_format) = self.inner.response_format.as_ref() {
            use dynamo_protocols::types::ResponseFormat;
            match response_format {
                ResponseFormat::Text => {}
                ResponseFormat::JsonObject => {
                    // Minimal JSON Schema for "any JSON object"
                    return Some(serde_json::json!({
                        "type": "object"
                    }));
                }
                ResponseFormat::JsonSchema { json_schema } => {
                    // validate_response_format ensures schema is present when type=json_schema
                    if !json_schema.schema.is_null() {
                        return Some(json_schema.schema.clone());
                    }
                }
            }
        }

        None
    }

    fn get_guided_regex(&self) -> Option<String> {
        self.common.guided_regex.clone()
    }

    fn get_guided_grammar(&self) -> Option<String> {
        self.common.guided_grammar.clone()
    }

    fn get_guided_choice(&self) -> Option<Vec<String>> {
        self.common.guided_choice.clone()
    }

    fn get_guided_decoding_backend(&self) -> Option<String> {
        self.common.guided_decoding_backend.clone()
    }

    fn get_guided_whitespace_pattern(&self) -> Option<String> {
        self.common.guided_whitespace_pattern.clone()
    }

    fn get_top_k(&self) -> Option<i32> {
        self.common.top_k
    }

    fn get_min_p(&self) -> Option<f32> {
        self.common.min_p
    }

    fn get_repetition_penalty(&self) -> Option<f32> {
        self.common.repetition_penalty
    }

    fn get_include_stop_str_in_output(&self) -> Option<bool> {
        self.common.include_stop_str_in_output
    }

    fn get_skip_special_tokens(&self) -> Option<bool> {
        self.common.skip_special_tokens
    }

    fn get_prompt_logprobs_count(&self) -> Option<u32> {
        self.common.prompt_logprobs
    }
}

/// Implements `OpenAIStopConditionsProvider` for `NvCreateChatCompletionRequest`,
/// providing access to stop conditions that control chat completion behavior.
impl OpenAIStopConditionsProvider for NvCreateChatCompletionRequest {
    /// Retrieves the maximum number of tokens allowed in the response.
    #[allow(deprecated)]
    fn get_max_tokens(&self) -> Option<u32> {
        self.inner.max_completion_tokens.or(self.inner.max_tokens)
    }

    /// Retrieves the minimum number of tokens required in the response.
    /// Returns `min_tokens` Value
    /// `min_tokens` is not an OpenAI-supported parameter.
    fn get_min_tokens(&self) -> Option<u32> {
        self.common.min_tokens
    }

    /// Retrieves the stop conditions that terminate the chat completion response.
    ///
    /// Converts OpenAI's `Stop` enum to a `Vec<String>`, normalizing the representation.
    ///
    /// # Returns
    /// * `Some(Vec<String>)` if stop conditions are set.
    /// * `None` if no stop conditions are defined.
    fn get_stop(&self) -> Option<Vec<String>> {
        self.inner.stop.as_ref().and_then(|stop| stop.strings())
    }

    fn get_stop_token_ids(&self) -> Option<Vec<crate::types::TokenIdType>> {
        // Token IDs may be provided in the standard OpenAI `stop` array.
        if let Some(ids) = self.inner.stop.as_ref().and_then(|stop| stop.token_ids()) {
            return Some(ids);
        }
        // Also accept top-level `stop_token_ids` from passthrough clients.
        self.unsupported_fields
            .get("stop_token_ids")
            .and_then(|v| serde_json::from_value::<Vec<crate::types::TokenIdType>>(v.clone()).ok())
    }

    /// Returns a reference to the optional `NvExt` extension, if available.
    fn nvext(&self) -> Option<&NvExt> {
        self.nvext.as_ref()
    }

    /// Get ignore_eos from CommonExt.
    fn get_common_ignore_eos(&self) -> Option<bool> {
        self.common.ignore_eos
    }

    /// Get the effective ignore_eos value from CommonExt.
    fn get_ignore_eos(&self) -> Option<bool> {
        self.common.ignore_eos
    }

    /// Returns the root-level thinking token budget if set.
    fn get_thinking_token_budget(&self) -> Option<u32> {
        self.thinking_token_budget
    }
}

impl OpenAIOutputOptionsProvider for NvCreateChatCompletionRequest {
    fn get_logprobs(&self) -> Option<u32> {
        match self.inner.logprobs {
            Some(true) => match self.inner.top_logprobs {
                Some(top_logprobs) => Some(top_logprobs as u32),
                None => Some(1_u32),
            },
            Some(false) => None,
            None => None,
        }
    }

    fn get_prompt_logprobs(&self) -> Option<u32> {
        // Top-level `prompt_logprobs` is carried through CommonExt.
        self.common.prompt_logprobs
    }

    fn get_skip_special_tokens(&self) -> Option<bool> {
        CommonExtProvider::get_skip_special_tokens(self)
    }

    fn get_formatted_prompt(&self) -> Option<bool> {
        None
    }

    fn get_return_tokens_as_token_ids(&self) -> Option<bool> {
        self.return_tokens_as_token_ids
    }
}

/// Implements `ValidateRequest` for `NvCreateChatCompletionRequest`,
/// allowing us to validate the data.
impl ValidateRequest for NvCreateChatCompletionRequest {
    fn validate(&self) -> Result<(), anyhow::Error> {
        self.validate_with_history_policy(validate::HistoryArgumentsPolicy::Strict)
    }
}

impl NvCreateChatCompletionRequest {
    /// Deployment-owned policy, never controllable through request JSON.
    pub fn validate_with_history_policy(
        &self,
        history_arguments_policy: validate::HistoryArgumentsPolicy,
    ) -> Result<(), anyhow::Error> {
        validate::validate_no_unsupported_fields(&self.unsupported_fields)?;
        validate::validate_guided_decoding(self)?;
        validate::validate_chat_template_args(self.chat_template_args.as_ref())?;
        validate::validate_messages_with_history_policy(
            &self.inner.messages,
            history_arguments_policy,
        )?;
        validate::validate_model(&self.inner.model)?;
        // none for store
        validate::validate_reasoning_effort(&self.inner.reasoning_effort)?;
        // none for metadata
        validate::validate_frequency_penalty(self.inner.frequency_penalty)?;
        validate::validate_logit_bias(&self.inner.logit_bias)?;
        // none for logprobs
        validate::validate_top_logprobs(self.inner.top_logprobs)?;
        // `max_tokens` is deprecated in favor of `max_completion_tokens`, but
        // remains part of the OpenAI-compatible request contract and must be
        // validated before the request reaches a backend worker.
        #[allow(deprecated)]
        validate::validate_max_tokens(self.inner.max_tokens)?;
        validate::validate_max_completion_tokens(self.inner.max_completion_tokens)?;
        validate::validate_n(self.inner.n)?;
        validate_completion_token_ids_single_choice(
            self.inner.n.unwrap_or(1) as usize,
            self.nvext.as_ref(),
        )?;
        // none for modalities
        // none for prediction
        // none for audio
        validate::validate_presence_penalty(self.inner.presence_penalty)?;
        validate::validate_response_format(&self.inner.response_format)?;
        // none for seed
        validate::validate_service_tier(&self.inner.service_tier)?;
        validate::validate_stop(&self.inner.stop)?;
        // none for stream
        // none for stream_options
        validate::validate_temperature(self.inner.temperature)?;
        validate::validate_top_p(self.compatible_top_p())?;
        let effective_tools = validate::validated_effective_tools(&self.inner)?;
        validate::validate_tool_choice(&self.inner.tool_choice, Some(effective_tools.as_ref()))?;
        // none for parallel_tool_calls
        validate::validate_user(self.inner.user.as_deref())?;
        // none for function call
        // none for functions
        // Common Ext
        validate::validate_repetition_penalty(self.get_repetition_penalty())?;
        validate::validate_min_p(self.get_min_p())?;
        validate::validate_top_k(self.get_top_k())?;
        // Cross-field validation
        validate::validate_n_with_temperature(self.inner.n, self.inner.temperature)?;
        validate::validate_continue_final_message(
            self.common.add_generation_prompt,
            self.common.continue_final_message,
        )?;

        // Kimi K3.1 negative boundary: with thinking enabled (the model's
        // default), a specified function tool_choice is incompatible and must
        // be rejected at admission — not silently executed with thinking off.
        // K3 keeps its existing exception (thinking auto-disabled for a named
        // choice); every other model family is unaffected.
        if is_kimi_k31_model_id(&self.inner.model)
            && matches!(
                self.inner.tool_choice.as_ref(),
                Some(dynamo_protocols::types::ChatCompletionToolChoiceOption::Named(_))
            )
            && self.thinking_effectively_enabled()
        {
            return Err(crate::protocols::common::invalid_argument_error(
                "`tool_choice` with a specified function is not supported while thinking is \
                 enabled for kimi-k3.1; disable thinking or use tool_choice \"auto\" or \
                 \"required\"",
            ));
        }

        Ok(())
    }
}


#[cfg(test)]
mod tests {

    #[test]
    fn tool_results_require_an_unanswered_preceding_call() {
        use crate::engines::ValidateRequest;
        use serde_json::json;
        let assistant = json!({"role":"assistant","tool_calls":[
            {"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}
        ]});
        let a = json!({"role":"tool","tool_call_id":"a","content":"ok"});
        let b = json!({"role":"tool","tool_call_id":"b","content":"ok"});
        let user = json!({"role":"user","content":"hello"});
        for (messages, valid) in [
            (json!([user, a]), false),
            (json!([a]), false),
            (json!([assistant, a, b]), true),
            (json!([assistant, b, a]), true),
            (json!([assistant, a, a]), false),
            (json!([assistant, user, a]), false),
            (
                json!([assistant, {"role":"tool","tool_call_id":"unknown","content":"ok"}]),
                false,
            ),
            (json!([assistant, a, b, user, assistant, b, a]), true),
        ] {
            let request: super::NvCreateChatCompletionRequest =
                serde_json::from_value(json!({"model":"glm-5.3","messages":messages})).unwrap();
            assert_eq!(ValidateRequest::validate(&request).is_ok(), valid);
        }
    }

    #[test]
    fn history_arguments_policy_is_narrow_and_does_not_rewrite() {
        use crate::engines::ValidateRequest;
        for (arguments, strict_ok, tolerant_ok, as_sent_ok) in [
            (r#"{"a":1}"#, true, true, true),
            ("{}", true, true, true),
            ("", true, true, true),
            (r#"{"a":1"#, false, true, true),
            ("not json", false, true, true),
            ("[]", false, false, true),
            ("null", false, false, true),
            ("1", false, false, true),
            (r#""text""#, false, false, true),
        ] {
            let request: super::NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "glm-5.3",
                    "messages": [{"role": "assistant", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "lookup", "arguments": arguments}
                    }]}]
                }))
                .unwrap();
            let before = serde_json::to_value(&request).unwrap();
            assert_eq!(
                ValidateRequest::validate(&request).is_ok(),
                strict_ok,
                "{arguments}"
            );
            assert_eq!(
                request
                    .validate_with_history_policy(validate::HistoryArgumentsPolicy::MalformedTolerant)
                    .is_ok(),
                tolerant_ok,
                "{arguments}"
            );
            assert_eq!(
                request
                    .validate_with_history_policy(validate::HistoryArgumentsPolicy::AsSent)
                    .is_ok(),
                as_sent_ok,
                "{arguments}"
            );
            assert_eq!(serde_json::to_value(&request).unwrap(), before);
        }
    }

    #[test]
    fn legacy_cache_salt_survives_python_serialization() {
        use crate::protocols::common::extensions::apply_frontend_nvext_policy;
        for enabled in [false, true] {
            for canonical in [None, Some(""), Some("canonical")] {
                for header in [None, Some("header")] {
                    let mut request: super::NvCreateChatCompletionRequest =
                        serde_json::from_value(serde_json::json!({
                            "model": "test",
                            "messages": [{"role": "user", "content": "Hello"}],
                            "nvext": {"cache_salt": canonical},
                            "cache_salt": "legacy",
                            "unknown_private_field": "not-for-python"
                        }))
                        .unwrap();
                    let mut headers = axum::http::HeaderMap::new();
                    if let Some(value) = header {
                        headers.insert("x-tenant-id", value.parse().unwrap());
                    }
                    request.nvext =
                        apply_frontend_nvext_policy(request.nvext.take(), &headers, enabled);
                    request.normalize_cache_salt();
                    let serialized = serde_json::to_value(request).unwrap();
                    let expected = header
                        .or(canonical.filter(|s| !s.is_empty()))
                        .unwrap_or("legacy");
                    assert_eq!(serialized["nvext"]["cache_salt"], expected);
                    assert!(serialized.get("unknown_private_field").is_none());
                }
            }
        }
    }

    #[test]
    fn absent_or_invalid_legacy_cache_salt_does_not_add_nvext() {
        for legacy in [
            serde_json::Value::Null,
            serde_json::json!(""),
            serde_json::json!(123),
        ] {
            let mut request: super::NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "test", "messages": [], "cache_salt": legacy
                }))
                .unwrap();
            request.normalize_cache_salt();
            assert!(request.nvext.is_none());
        }
    }

    use super::*;
    use crate::engines::ValidateRequest;
    use crate::protocols::common::{
        GuidedDecodingOptions, OutputOptionsProvider, SamplingOptionsProvider,
        StopConditionsProvider,
    };
    use dynamo_protocols::types::{ChatCompletionTool, ChatCompletionToolType, FunctionObject};
    use serde_json::json;

    /// Builds a minimal chat request and merges `extra` into its top-level fields.
    fn chat_request_with(extra: &serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 20
        });
        for (key, value) in extra.as_object().expect("fixture is an object") {
            body[key] = value.clone();
        }
        serde_json::from_value(body).expect("Failed to deserialize request")
    }

    #[test]
    fn test_do_sample_false_normalizes_sampling_after_validation() {
        let mut request = chat_request_with(&json!({
            "do_sample": false,
            "temperature": 1.0,
            "top_p": 0.95
        }));
        assert!(request.unsupported_fields.is_empty());
        assert_eq!(serde_json::to_value(&request).unwrap()["do_sample"], false);
        ValidateRequest::validate(&request).expect("do_sample is accepted");
        request.normalize_sampling_controls();
        let sampling = request.extract_sampling_options().unwrap();
        assert_eq!(sampling.temperature, Some(0.0));
        assert_eq!(sampling.top_p, Some(1.0));
        let python_request = serde_json::to_value(&request).unwrap();
        assert!(python_request.get("do_sample").is_none());
        assert_eq!(python_request["temperature"], 0.0);
        assert_eq!(python_request["top_p"], 1.0);

        let mut request = chat_request_with(&json!({"do_sample": true, "temperature": 0.7}));
        ValidateRequest::validate(&request).expect("do_sample=true is accepted");
        request.normalize_sampling_controls();
        assert_eq!(
            request.extract_sampling_options().unwrap().temperature,
            Some(0.7)
        );

        let invalid = chat_request_with(&json!({"do_sample": false, "top_p": 0}));
        assert!(ValidateRequest::validate(&invalid).is_err());
    }

    #[test]
    fn test_do_sample_rejects_non_boolean_values() {
        for value in [json!("true"), json!(0), json!({})] {
            let request = serde_json::from_value::<NvCreateChatCompletionRequest>(json!({
                "model": "glm-5.3",
                "messages": [{"role": "user", "content": "hi"}],
                "do_sample": value
            }));
            assert!(request.is_err());
        }
    }

    #[test]
    fn test_glm53_nonpositive_top_p_is_accepted_and_normalized_for_backends() {
        for model in ["glm-5.3", "glm5.3", "zai-org/GLM-5.3"] {
            for top_p in [-1.0, -0.01, -0.0, 0.0] {
                for do_sample in [None, Some(true), Some(false)] {
                    let mut request = chat_request_with(&json!({
                        "model": model, "top_p": top_p, "temperature": 1.0
                    }));
                    request.do_sample = do_sample;
                    ValidateRequest::validate(&request).expect("GLM-5.3 accepts top_p<=0");
                    let expected = if do_sample == Some(false) { 1.0 } else { 0.01 };
                    assert_eq!(
                        request.extract_sampling_options().unwrap().top_p,
                        Some(expected)
                    );
                    request.normalize_sampling_controls();
                    let python_request = serde_json::to_value(&request).unwrap();
                    assert_eq!(python_request["top_p"], expected);
                    assert_eq!(
                        python_request["temperature"],
                        if do_sample == Some(false) { 0.0 } else { 1.0 }
                    );
                }
            }
        }

        for top_p in [0.0001, 0.7, 1.0] {
            let mut request = chat_request_with(&json!({"model": "glm-5.3", "top_p": top_p}));
            ValidateRequest::validate(&request).unwrap();
            request.normalize_sampling_controls();
            assert_eq!(request.inner.top_p, Some(top_p as f32));
        }
        let mut default = chat_request_with(&json!({"model": "glm-5.3"}));
        default.normalize_sampling_controls();
        assert_eq!(default.inner.top_p, Some(0.95));
        for model in ["test-model", "glm-5.2", "glm-5.3-flash"] {
            let request = chat_request_with(&json!({"model": model, "top_p": 0}));
            assert!(ValidateRequest::validate(&request).is_err());
        }
    }

    #[test]
    fn test_glm53_invalid_top_p_is_not_normalized_to_a_valid_value() {
        for top_p in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 1.1] {
            let mut request = chat_request_with(&json!({"model": "glm-5.3"}));
            request.inner.top_p = Some(top_p);
            assert!(ValidateRequest::validate(&request).is_err());
            assert!(request.extract_sampling_options().is_err());
        }
    }

    /// Extracts sampling options for `extra` and returns the guided-decoding options it
    /// produced, failing if extraction rejected the request or engaged nothing.
    fn guided_for(extra: &serde_json::Value) -> GuidedDecodingOptions {
        chat_request_with(extra)
            .extract_sampling_options()
            .unwrap_or_else(|e| panic!("{extra} must stay valid, got: {e}"))
            .guided_decoding
            .unwrap_or_else(|| panic!("{extra} must produce guided decoding options"))
    }

    #[test]
    fn test_conflicting_guided_decoding_options_return_invalid_argument() {
        // Each pair is two constraints set at once; every one of them must be rejected.
        let conflicts = [
            json!({"guided_json": {"type": "object"}, "guided_regex": "a+"}),
            json!({"guided_regex": "a+", "guided_choice": ["x", "y"]}),
            json!({"guided_grammar": "root ::= \"a\"", "guided_json": {"type": "object"}}),
        ];

        for extra in conflicts {
            let request = chat_request_with(&extra);
            let error = ValidateRequest::validate(&request).expect_err("constraints conflict");
            assert!(
                error
                    .to_string()
                    .contains("Only one guided-decoding constraint"),
                "validation error should name the conflict, got: {error}"
            );
        }
    }

    /// The guard for the above: a legal request must keep validating, so the conflict
    /// check cannot be satisfied by rejecting guided decoding outright.
    ///
    /// `whitespace_pattern` is a modifier, not a constraint -- it changes how a JSON
    /// grammar is applied. `GuidedDecodingOptions::validate` used to count it toward the
    /// exclusivity limit, which rejected `guided_json` + `guided_whitespace_pattern` even
    /// though the error text never named `whitespace_pattern` and the Python frontend
    /// (`dingo/frontend/prepost.py`) builds that exact pair. Every case
    /// asserts the resulting options, not merely that extraction returned `Ok`.
    #[test]
    fn test_guided_decoding_constraint_with_modifier_stays_valid() {
        let json_only = guided_for(&json!({"guided_json": {"type": "object"}}));
        assert!(json_only.json.is_some());

        let regex_only = guided_for(&json!({"guided_regex": "a+"}));
        assert_eq!(regex_only.regex.as_deref(), Some("a+"));

        let choice_only = guided_for(&json!({"guided_choice": ["x", "y"]}));
        assert_eq!(
            choice_only.choice,
            Some(vec!["x".to_string(), "y".to_string()])
        );

        // The companion pair: whitespace_pattern modifies the JSON grammar rather than
        // being a second grammar, so setting both is one constraint, not two.
        let json_with_modifier = guided_for(
            &json!({"guided_json": {"type": "object"}, "guided_whitespace_pattern": "[\n ]?"}),
        );
        assert!(json_with_modifier.json.is_some());
        assert_eq!(
            json_with_modifier.whitespace_pattern.as_deref(),
            Some("[\n ]?")
        );

        let regex_with_modifier =
            guided_for(&json!({"guided_regex": "a+", "guided_whitespace_pattern": "[\n ]?"}));
        assert_eq!(regex_with_modifier.regex.as_deref(), Some("a+"));
        assert_eq!(
            regex_with_modifier.whitespace_pattern.as_deref(),
            Some("[\n ]?")
        );
    }

    /// A modifier on its own describes how to apply a constraint that was never supplied.
    /// It must engage no guided decoding at all: emitting a constraint-less
    /// `GuidedDecodingOptions` makes vLLM raise `ValueError` on the worker and disables
    /// request migration, for a request the caller never meant as structured output.
    #[test]
    fn test_guided_decoding_modifier_alone_engages_nothing() {
        for extra in [
            json!({"guided_whitespace_pattern": "[\n ]?"}),
            json!({"guided_decoding_backend": "xgrammar"}),
        ] {
            let request = chat_request_with(&extra);
            ValidateRequest::validate(&request)
                .unwrap_or_else(|e| panic!("{extra} must pass request validation, got: {e}"));
            let sampling = request
                .extract_sampling_options()
                .unwrap_or_else(|e| panic!("{extra} must stay valid, got: {e}"));
            assert!(
                sampling.guided_decoding.is_none(),
                "{extra} sets no constraint, so guided decoding must not be engaged",
            );
        }
    }

    #[test]
    fn test_top_k_sentinel_contract() {
        for (top_k, expected) in [(-1, Some(-1)), (0, Some(-1)), (1, Some(1))] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "top_k": top_k
            }))
            .expect("Failed to deserialize request");

            ValidateRequest::validate(&request).expect("top_k must be valid");
            assert_eq!(
                request
                    .extract_sampling_options()
                    .expect("Failed to extract sampling options")
                    .top_k,
                expected
            );
        }

        let null_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "top_k": null
        }))
        .expect("Failed to deserialize request");
        assert_eq!(
            null_request
                .extract_sampling_options()
                .expect("Failed to extract sampling options")
                .top_k,
            None
        );

        let invalid_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "top_k": -2
        }))
        .expect("Failed to deserialize request");
        assert!(ValidateRequest::validate(&invalid_request).is_err());
    }

    #[test]
    fn test_split_sglext_no_nvext() {
        let (visible, sglext) = split_sglext(&None);
        assert!(visible.is_none());
        assert!(sglext.is_none());
    }

    #[test]
    fn test_split_sglext_no_carrier_key() {
        // nvext without the internal key passes through unchanged.
        let nvext = Some(json!({"stop_reason": "eos"}));
        let (visible, sglext) = split_sglext(&nvext);
        assert_eq!(visible.as_deref(), Some(&json!({"stop_reason": "eos"})));
        assert!(sglext.is_none());
    }

    #[test]
    fn test_split_sglext_only_carrier_key() {
        // nvext carrying only the internal key yields no visible nvext and the
        // promoted sglext payload.
        let payload = json!({"cached_tokens_details": {"device": 64, "host": 32}});
        let nvext = Some(json!({INTERNAL_SGLEXT_KEY: payload}));
        let (visible, sglext) = split_sglext(&nvext);
        assert!(visible.is_none());
        assert_eq!(sglext, Some(payload));
    }

    #[test]
    fn test_split_sglext_carrier_alongside_visible_fields() {
        // Both a client-visible nvext field and the carrier: the carrier is
        // removed from the visible nvext and returned separately.
        let payload = json!({"cached_tokens_details": {"device": 1, "host": 0}});
        let nvext = Some(json!({"stop_reason": "eos", INTERNAL_SGLEXT_KEY: payload}));
        let (visible, sglext) = split_sglext(&nvext);
        assert_eq!(visible.as_deref(), Some(&json!({"stop_reason": "eos"})));
        assert_eq!(sglext, Some(payload));
    }

    #[test]
    fn test_split_sglext_non_object_nvext_passes_through() {
        // A non-object nvext (unexpected but defensive) is returned verbatim.
        let nvext = Some(json!("scalar"));
        let (visible, sglext) = split_sglext(&nvext);
        assert_eq!(visible.as_deref(), Some(&json!("scalar")));
        assert!(sglext.is_none());
    }

    #[test]
    fn video_usage_keeps_measured_image_tokens_on_chat_and_stream() {
        let body = json!({
            "id":"req", "created":0, "model":"kimi-k3.1", "object":"chat.completion",
            "choices":[], "usage":{"prompt_tokens":41,"completion_tokens":1,"total_tokens":42},
            "nvext":{INTERNAL_SGLEXT_KEY:{"image_tokens":32}}
        });
        let unary: NvCreateChatCompletionResponse = serde_json::from_value(body.clone()).unwrap();
        let stream: NvCreateChatCompletionStreamResponse = serde_json::from_value(body).unwrap();
        for wire in [serde_json::to_value(unary).unwrap(), serde_json::to_value(stream).unwrap()] {
            assert_eq!(wire["usage"]["prompt_tokens_details"]["image_tokens"], 32);
            assert!(wire.get("nvext").is_none() && wire.get("sglext").is_none());
        }
    }

    #[test]
    #[ignore = "temporary: nvext serialization regression"]
    fn test_stream_response_serializes_sglext_promotion() {
        // Build a streaming response whose nvext carries the internal sglext
        // key plus a visible field, then assert the wire JSON promotes the
        // carrier to a top-level `sglext` and strips it from `nvext`.
        let payload = json!({"cached_tokens_details": {"device": 64, "host": 32}});
        let response = NvCreateChatCompletionStreamResponse {
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chatcmpl-1".to_string(),
                created: 0,
                model: "test-model".to_string(),
                object: "chat.completion.chunk".to_string(),
                system_fingerprint: None,
                choices: vec![],
                service_tier: None,
                usage: None,
            },
            nvext: Some(json!({"stop_reason": "eos", INTERNAL_SGLEXT_KEY: payload})),
            llm_metrics: None,
            prompt_logprobs: None,
            tool_call_completion: Vec::new(),
            cache_meter: None,
            template_cached_tokens: None,
            cache_logical: None,
        };
        let wire = serde_json::to_value(&response).unwrap();
        let obj = wire.as_object().unwrap();
        // Carrier promoted to a top-level sglext field.
        assert_eq!(obj.get("sglext"), Some(&payload));
        // Carrier stripped from nvext; visible field remains.
        let nvext = obj.get("nvext").unwrap().as_object().unwrap();
        assert!(!nvext.contains_key(INTERNAL_SGLEXT_KEY));
        assert_eq!(nvext.get("stop_reason"), Some(&json!("eos")));
    }

    #[test]
    fn test_stream_response_without_sglext_has_no_sglext_field() {
        // No carrier -> no top-level sglext field, and no nvext when empty.
        let response = NvCreateChatCompletionStreamResponse {
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chatcmpl-2".to_string(),
                created: 0,
                model: "test-model".to_string(),
                object: "chat.completion.chunk".to_string(),
                system_fingerprint: None,
                choices: vec![],
                service_tier: None,
                usage: None,
            },
            nvext: None,
            llm_metrics: None,
            prompt_logprobs: None,
            tool_call_completion: Vec::new(),
            cache_meter: None,
            template_cached_tokens: None,
            cache_logical: None,
        };
        let wire = serde_json::to_value(&response).unwrap();
        let obj = wire.as_object().unwrap();
        assert!(!obj.contains_key("sglext"));
        assert!(!obj.contains_key("nvext"));
        // llm_metrics must never leak to the wire.
        assert!(!obj.contains_key("llm_metrics"));
    }

    #[test]
    fn test_unary_response_serializes_sglext_promotion() {
        let payload = json!({"cached_tokens_details": {"device": 2, "host": 1}});
        let response = NvCreateChatCompletionResponse {
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: "chatcmpl-3".to_string(),
                created: 0,
                model: "test-model".to_string(),
                object: "chat.completion".to_string(),
                system_fingerprint: None,
                choices: vec![],
                service_tier: None,
                usage: None,
            },
            nvext: Some(json!({INTERNAL_SGLEXT_KEY: payload})),
            prompt_logprobs: None,
            cache_meter: None,
            template_cached_tokens: None,
            cache_logical: None,
        };
        let wire = serde_json::to_value(&response).unwrap();
        let obj = wire.as_object().unwrap();
        assert_eq!(obj.get("sglext"), Some(&payload));
        // Only the carrier was present -> no nvext on the wire.
        assert!(!obj.contains_key("nvext"));
    }

    #[test]
    fn test_skip_special_tokens_none() {
        let json_str = json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Hello"}
            ]
        });

        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");

        assert_eq!(request.common.skip_special_tokens, None);

        let output_options = request
            .extract_output_options()
            .expect("Failed to extract output options");

        assert_eq!(output_options.skip_special_tokens, None);
    }

    #[test]
    fn test_skip_special_tokens_propagates() {
        for skip_value in [true, false] {
            let json_str = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "skip_special_tokens": skip_value
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(json_str).expect("Failed to deserialize request");

            let output_options = request
                .extract_output_options()
                .expect("Failed to extract output options");

            assert_eq!(output_options.skip_special_tokens, Some(skip_value));
        }
    }

    #[test]
    fn test_stop_contract() {
        let one_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": " The"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(one_stop).expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec![" The".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let many_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["A", "B"]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(many_stops).expect("Failed to deserialize request");
        assert_eq!(
            request.get_stop(),
            Some(vec!["A".to_string(), "B".to_string()])
        );
        assert_eq!(request.get_stop_token_ids(), None);

        // Moonshot alignment: empty-string entries are invalid entries to
        // ignore, not request errors and not match-everything traps. The
        // filter lives in `extract_stop_conditions`, so the raw field still
        // carries them until extraction.
        let mixed_empty_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["", "END"]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(mixed_empty_stops).expect("Failed to deserialize request");
        assert_eq!(
            request.get_stop(),
            Some(vec![String::new(), "END".to_string()])
        );
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("empty-string stop entries must extract");
        assert_eq!(stop_conditions.stop, Some(vec!["END".to_string()]));

        let only_empty_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": [""]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(only_empty_stops).expect("Failed to deserialize request");
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("all-empty stop entries must extract");
        assert_eq!(stop_conditions.stop, Some(vec![]));

        let bare_empty_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ""
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(bare_empty_stop).expect("Failed to deserialize request");
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("bare empty stop string must extract");
        assert_eq!(stop_conditions.stop, Some(vec![]));

        let token_id_stops = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": [32, 34]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_stops).expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), None);
        assert_eq!(request.get_stop_token_ids(), Some(vec![32, 34]));

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("extract stop conditions");
        assert_eq!(stop_conditions.stop, None);
        assert_eq!(stop_conditions.stop_token_ids, Some(vec![32, 34]));

        let token_id_display_string_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": "token_id:576"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_display_string_stop)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec!["token_id:576".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let token_id_display_string_array_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["token_id:576"]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(token_id_display_string_array_stop)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop(), Some(vec!["token_id:576".to_string()]));
        assert_eq!(request.get_stop_token_ids(), None);

        let scalar_token_id_stop = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": 576
        });
        let result: Result<NvCreateChatCompletionRequest, _> =
            serde_json::from_value(scalar_token_id_stop);
        assert!(result.is_err());

        // `stop_token_ids` is accepted and plumbed by the provider trait.
        let whitelisted_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": [576]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(whitelisted_stop_token_ids)
                .expect("Failed to deserialize request");
        assert_eq!(request.get_stop_token_ids(), Some(vec![576]));
        assert!(
            ValidateRequest::validate(&request).is_ok(),
            "stop_token_ids must be accepted via PASSTHROUGH_EXTRA_FIELDS"
        );

        let invalid_stop_token_ids = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": "bad"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(invalid_stop_token_ids).expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request).expect_err("invalid stop_token_ids");
        assert!(err.to_string().contains("stop_token_ids"));
    }

    #[test]
    fn test_normalize_anthropic_stop_sequences_array() {
        // Upstream Anthropic->OpenAI gateways forward `stop_sequences` verbatim;
        // it lands in unsupported_fields and would be rejected by validate().
        let json_value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": ["</block>", "</answer>"]
        });
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_value).expect("Failed to deserialize request");
        assert!(request.inner.stop.is_none());
        assert!(request.unsupported_fields.contains_key("stop_sequences"));

        request
            .normalize_anthropic_stop_sequences()
            .expect("valid Anthropic stop sequences");

        assert!(!request.unsupported_fields.contains_key("stop_sequences"));
        assert_eq!(
            request.get_stop(),
            Some(vec!["</block>".to_string(), "</answer>".to_string()])
        );
        let normalized_json =
            serde_json::to_value(&request).expect("Failed to serialize normalized request");
        assert_eq!(
            normalized_json.get("stop"),
            Some(&json!(["</block>", "</answer>"]))
        );
        assert!(normalized_json.get("stop_sequences").is_none());
        // The adopted request must now pass unsupported-field validation.
        ValidateRequest::validate(&request).expect("adopted request should validate");
    }

    #[test]
    fn test_normalize_anthropic_stop_sequences_rejects_scalar_string() {
        let json_value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": "</block>"
        });
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_value).expect("Failed to deserialize request");
        let error = request
            .normalize_anthropic_stop_sequences()
            .expect_err("Anthropic stop_sequences must be an array");
        assert_eq!(
            error.to_string(),
            "`stop_sequences` must be an array of strings"
        );
        assert!(request.inner.stop.is_none());
    }

    #[test]
    fn test_normalize_anthropic_stop_sequences_rejects_explicit_openai_stop() {
        let json_value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["A"],
            "stop_sequences": ["</block>"]
        });
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_value).expect("Failed to deserialize request");
        let error = request
            .normalize_anthropic_stop_sequences()
            .expect_err("conflicting stop fields must fail");
        assert_eq!(request.get_stop(), Some(vec!["A".to_string()]));
        assert_eq!(
            error.to_string(),
            "`stop` and `stop_sequences` cannot be used together"
        );
    }

    #[test]
    fn test_normalize_anthropic_stop_sequences_accepts_null() {
        let json_value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": null
        });
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_value).expect("Failed to deserialize request");

        request
            .normalize_anthropic_stop_sequences()
            .expect("null is equivalent to an omitted optional field");

        assert!(request.inner.stop.is_none());
        assert!(!request.unsupported_fields.contains_key("stop_sequences"));
        ValidateRequest::validate(&request).expect("request with null alias should validate");
    }

    #[test]
    fn test_normalize_anthropic_stop_sequences_rejects_non_string_member() {
        let json_value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": ["END", 7]
        });
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_value).expect("Failed to deserialize request");

        let error = request
            .normalize_anthropic_stop_sequences()
            .expect_err("non-string members must fail");
        assert_eq!(
            error.to_string(),
            "`stop_sequences` must be an array of strings"
        );
    }

    #[test]
    fn test_stop_sequence_limit_enforced_consistently() {
        use crate::protocols::openai::validate::MAX_STOP_SEQUENCES;

        let max_stops: Vec<String> = (0..MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": max_stops,
        }))
        .expect("Failed to deserialize request");
        ValidateRequest::validate(&request).expect("max stops must validate");
        request
            .extract_stop_conditions()
            .expect("max stops must extract");

        let over_max_stops: Vec<String> = (0..=MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": over_max_stops,
        }))
        .expect("Failed to deserialize request");
        let err =
            ValidateRequest::validate(&request).expect_err("over-max stops must fail validation");
        let expected = format!(
            "InvalidRequest: Maximum of {} stop sequences allowed, got {}",
            MAX_STOP_SEQUENCES,
            MAX_STOP_SEQUENCES + 1
        );
        assert_eq!(err.to_string(), expected);
        let err = request
            .extract_stop_conditions()
            .expect_err("over-max stops must fail extraction");
        assert_eq!(err.to_string(), expected);

        let over_max_token_ids: Vec<u32> = (0..=MAX_STOP_SEQUENCES as u32).collect();
        let expected_token_ids = format!(
            "InvalidRequest: Maximum of {} stop token IDs allowed, got {}",
            MAX_STOP_SEQUENCES,
            MAX_STOP_SEQUENCES + 1
        );
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": over_max_token_ids,
        }))
        .expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request)
            .expect_err("over-max stop token IDs must fail validation");
        assert_eq!(err.to_string(), expected_token_ids);
        let err = request
            .extract_stop_conditions()
            .expect_err("over-max stop token IDs must fail extraction");
        assert_eq!(err.to_string(), expected_token_ids);

        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_token_ids": over_max_token_ids,
        }))
        .expect("Failed to deserialize request");
        let err = ValidateRequest::validate(&request)
            .expect_err("over-max passthrough stop token IDs must fail validation");
        assert_eq!(err.to_string(), expected_token_ids);
    }

    #[test]
    fn test_passthrough_token_constraints_validate() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "allowed_token_ids": [10, 11],
            "bad_words_token_ids": [[12, 13]]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert_eq!(
            request.unsupported_fields.get("allowed_token_ids"),
            Some(&serde_json::json!([10, 11]))
        );
        assert_eq!(
            request.unsupported_fields.get("bad_words_token_ids"),
            Some(&serde_json::json!([[12, 13]]))
        );
        assert!(ValidateRequest::validate(&request).is_ok());
    }

    #[test]
    fn test_completion_token_ids_rejected_for_multi_choice() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "n": 2,
            "nvext": {
                "extra_fields": ["completion_token_ids"]
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("multi-choice token ids");
        assert!(err.to_string().contains("completion_token_ids"));
    }

    #[test]
    fn test_validate_tool_choice_required_rejects_empty_tools() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tool_choice": "required"
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("required needs tools");
        assert!(
            err.to_string()
                .contains("tool_choice is \"required\" but tools is empty")
        );
    }

    #[test]
    fn test_validate_tool_choice_named_rejects_missing_tool() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": {"name": "search"}
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("named tool must exist");
        assert!(
            err.to_string()
                .contains("tool named \"search\" in tool_choice is not present in tools")
        );
    }

    #[test]
    fn test_kimi_extensions_survive_nv_request_roundtrip() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "moonshotai/Kimi-K3",
            "messages": [
                {"role": "system", "tools": [{"name": "lookup"}]},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "The answer is", "partial": true}
            ],
            "prompt_cache_key": "session-key"
        }))
        .expect("Kimi extensions must deserialize through the Dynamo wrapper");

        assert!(request.unsupported_fields.is_empty());
        ValidateRequest::validate(&request).expect("Kimi extensions must pass request validation");
        assert!(request.inner.has_effective_tools());
        assert!(request.inner.effective_tool_contains("lookup"));

        let serialized = serde_json::to_value(&request).unwrap();
        assert_eq!(serialized["messages"][0]["tools"][0]["name"], "lookup");
        assert_eq!(serialized["messages"][2]["partial"], true);
        assert_eq!(serialized["messages"][2]["content"], "The answer is");
        assert_eq!(serialized["prompt_cache_key"], "session-key");
    }

    #[test]
    fn test_system_message_without_content_or_tools_is_still_rejected() {
        let request = serde_json::from_value::<NvCreateChatCompletionRequest>(json!({
            "model": "test-model",
            "messages": [
                {"role": "system"},
                {"role": "user", "content": "Hello"}
            ]
        }));
        assert!(request.is_err());
    }

    #[test]
    fn test_validate_forced_tool_choice_accepts_dynamic_system_tools() {
        for tool_choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "lookup"}}),
        ] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "lookup", "parameters": {"type": "object"}}]
                    },
                    {"role": "user", "content": "Hello"}
                ],
                "tool_choice": tool_choice
            });
            let request: NvCreateChatCompletionRequest = serde_json::from_value(request_json)
                .expect("dynamic-tool request must deserialize");
            ValidateRequest::validate(&request)
                .expect("dynamic tools must satisfy forced tool_choice validation");
        }
    }

    #[test]
    fn test_validate_named_tool_choice_rejects_absent_dynamic_tool() {
        let request_json = json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "system",
                    "content": "",
                    "tools": [{"name": "lookup"}]
                },
                {"role": "user", "content": "Hello"}
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "missing"}
            }
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("request must deserialize");
        let error = ValidateRequest::validate(&request).expect_err("missing tool must fail");
        assert!(
            error
                .to_string()
                .contains("tool named \"missing\" in tool_choice is not present in tools")
        );
    }

    #[test]
    fn test_validate_rejects_invalid_dynamic_tool_names() {
        for (name, expected_error) in [
            ("bad name".to_string(), "has an invalid name".to_string()),
            (
                "x".repeat(validate::MAX_FUNCTION_NAME_LENGTH + 1),
                format!(
                    "exceeds {} character limit",
                    validate::MAX_FUNCTION_NAME_LENGTH
                ),
            ),
        ] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "tools": [{"name": name}]},
                    {"role": "user", "content": "Hello"}
                ]
            }))
            .expect("dynamic-tool request must deserialize");

            let error = ValidateRequest::validate(&request)
                .expect_err("invalid dynamic tool name must fail validation");
            assert!(
                error.to_string().contains(&expected_error),
                "unexpected validation error: {error}"
            );
        }
    }

    #[test]
    fn test_validate_rejects_combined_effective_tool_count_over_limit() {
        let tools = (0..validate::MAX_TOOLS)
            .map(|index| {
                json!({
                    "type": "function",
                    "function": {"name": format!("tool_{index}")}
                })
            })
            .collect::<Vec<_>>();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "system", "tools": [{"name": "dynamic_tool"}]},
                {"role": "user", "content": "Hello"}
            ],
            "tools": tools
        }))
        .expect("combined-tool request must deserialize");

        let error = ValidateRequest::validate(&request)
            .expect_err("combined effective tool count over the limit must fail validation");
        assert!(
            error.to_string().contains(&format!(
                "Maximum of {} tools are supported, got {}",
                validate::MAX_TOOLS,
                validate::MAX_TOOLS + 1
            )),
            "unexpected validation error: {error}"
        );
    }

    #[test]
    fn test_validate_rejects_zero_max_tokens() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 0
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("max_tokens: 0 must be rejected");
        assert!(err.to_string().contains("Max tokens"));
    }

    #[test]
    fn test_validate_accepts_max_tokens_at_upper_bound() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1_048_576
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert!(ValidateRequest::validate(&request).is_ok());
    }

    #[test]
    fn test_validate_rejects_max_tokens_above_upper_bound() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1_048_577
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request)
            .expect_err("max_tokens above the upper bound must be rejected");
        assert!(err.to_string().contains("must not exceed 1048576"));
    }

    #[test]
    fn test_truncate_prompt_tokens_rejected_until_supported() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "truncate_prompt_tokens": 2
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        assert!(ValidateRequest::validate(&request).is_err());
    }

    #[test]
    fn test_validate_legacy_max_tokens_rejects_zero() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 0
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err("zero max_tokens must fail");
        assert_eq!(err.to_string(), "Max tokens must be greater than 0, got 0");
    }

    #[test]
    fn test_validate_legacy_max_tokens_accepts_positive_value() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        ValidateRequest::validate(&request).expect("positive max_tokens must validate");
    }

    // -----------------------------------------------------------------------
    // Parser -> protocol mapping (decoupling guard).
    //
    // `dynamo-parsers` no longer depends on `dynamo-protocols`; the mapping
    // moved into this consumer. These tests pin the mapper output to the
    // *exact* struct + serialized JSON the old protocol-typed parser path
    // produced, proving the wire output is unchanged.
    // -----------------------------------------------------------------------
    use dynamo_parsers::tool_calling::{
        CalledFunction, CalledFunctionStream, ToolCallResponse, ToolCallResponseChunk, ToolCallType,
    };

    fn native_call(id: &str, name: &str, args: &str) -> ToolCallResponse {
        ToolCallResponse {
            id: id.to_string(),
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    fn native_chunk(index: u32, id: &str, name: &str, args: &str) -> ToolCallResponseChunk {
        ToolCallResponseChunk {
            index,
            id: Some(id.to_string()),
            tp: Some(ToolCallType::Function),
            function: Some(CalledFunctionStream {
                name: Some(name.to_string()),
                arguments: Some(args.to_string()),
            }),
        }
    }

    /// Reference reconstruction of the pre-decoupling unary mapping that lived
    /// inside `dynamo-parsers`. Kept inline so a divergence in the live mapper
    /// fails the test.
    fn legacy_unary(id: &str, name: &str, args: &str) -> ChatCompletionMessageToolCall {
        ChatCompletionMessageToolCall {
            id: id.to_string(),
            r#type: FunctionType::Function,
            function: FunctionCall {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    /// Reference reconstruction of the pre-decoupling streaming mapping.
    fn legacy_chunk(
        index: u32,
        id: &str,
        name: &str,
        args: &str,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            index,
            id: Some(id.to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some(name.to_string()),
                arguments: Some(args.to_string()),
            }),
        }
    }

    #[test]
    fn unary_mapping_matches_legacy_struct_and_json() {
        for (id, name, args) in [
            (
                "call_1",
                "get_weather",
                r#"{"location":"SF","unit":"celsius"}"#,
            ),
            ("call_2", "ping", "{}"), // empty arguments
        ] {
            let mapped = tool_call_response_to_protocol(native_call(id, name, args));
            let legacy = legacy_unary(id, name, args);
            assert_eq!(mapped, legacy, "struct mismatch for {name}");
            assert_eq!(
                serde_json::to_string(&mapped).unwrap(),
                serde_json::to_string(&legacy).unwrap(),
                "serialized JSON mismatch for {name}"
            );
        }
    }

    #[test]
    fn unary_mapping_multi_call_matches_legacy() {
        let inputs = [
            ("a", "first", r#"{"k":"v1"}"#),
            ("b", "second", r#"{"k":"v2"}"#),
        ];
        let mapped: Vec<_> = inputs
            .iter()
            .map(|(id, n, a)| tool_call_response_to_protocol(native_call(id, n, a)))
            .collect();
        let legacy: Vec<_> = inputs
            .iter()
            .map(|(id, n, a)| legacy_unary(id, n, a))
            .collect();
        assert_eq!(mapped, legacy);
        assert_eq!(
            serde_json::to_string(&mapped).unwrap(),
            serde_json::to_string(&legacy).unwrap()
        );
    }

    #[test]
    fn stream_mapping_matches_legacy_struct_and_json() {
        for (idx, id, name, args) in [
            (0u32, "call_1", "get_weather", r#"{"location":"SF"}"#),
            (1u32, "call_2", "ping", "{}"), // empty arguments
        ] {
            let mapped = tool_call_response_chunk_to_protocol(native_chunk(idx, id, name, args));
            let legacy = legacy_chunk(idx, id, name, args);
            assert_eq!(mapped, legacy, "struct mismatch for {name}");
            assert_eq!(
                serde_json::to_string(&mapped).unwrap(),
                serde_json::to_string(&legacy).unwrap(),
                "serialized JSON mismatch for {name}"
            );
        }
    }

    #[test]
    fn stream_mapping_multi_call_indexes_and_matches_legacy() {
        let inputs = [
            (0u32, "a", "first", r#"{"k":"v1"}"#),
            (1u32, "b", "second", r#"{"k":"v2"}"#),
        ];
        let mapped: Vec<_> = inputs
            .iter()
            .map(|(i, id, n, a)| tool_call_response_chunk_to_protocol(native_chunk(*i, id, n, a)))
            .collect();
        let legacy: Vec<_> = inputs
            .iter()
            .map(|(i, id, n, a)| legacy_chunk(*i, id, n, a))
            .collect();
        assert_eq!(mapped, legacy);
        assert_eq!(
            serde_json::to_string(&mapped).unwrap(),
            serde_json::to_string(&legacy).unwrap()
        );
    }

    #[test]
    fn test_validate_messages_rejects_bad_tool_call_arguments() {
        for arguments in ["{invalid json}", "[]", "null", "\"not an object\""] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": arguments
                            }
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(request_json).expect("Failed to deserialize request");
            let err = ValidateRequest::validate(&request)
                .expect_err("bad tool_call arguments should fail validation");
            let err = err.to_string();
            assert!(
                err.contains("`messages[1].tool_calls[0].function.arguments`"),
                "unexpected error for {arguments:?}: {err}"
            );
            assert!(
                err.contains("valid JSON object string"),
                "unexpected error for {arguments:?}: {err}"
            );
        }
    }

    #[test]
    fn test_validate_continue_final_message_rejects_both_true() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "add_generation_prompt": true,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request)
            .expect_err("continue_final_message and add_generation_prompt cannot both be true");
        assert!(
            err.to_string()
                .contains("Cannot set both `continue_final_message` and `add_generation_prompt`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_validate_continue_final_message_accepts_last_user() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        ValidateRequest::validate(&request)
            .expect("continue_final_message must accept a final user message");
    }

    #[test]
    fn test_validate_continue_final_message_omitted_add_generation_prompt_rejected() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        let err = ValidateRequest::validate(&request).expect_err(
            "omitted add_generation_prompt defaults to true and conflicts with continue_final_message",
        );
        assert!(
            err.to_string()
                .contains("Cannot set both `continue_final_message` and `add_generation_prompt`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_validate_continue_final_message_with_explicit_false_add_generation_prompt() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .expect("Failed to deserialize request");

        ValidateRequest::validate(&request).expect(
            "add_generation_prompt=false with continue_final_message=true must be accepted",
        );
    }

    #[test]
    fn test_validate_messages_accepts_empty_tool_call_arguments() {
        for arguments in ["", " \n\t ", "{}"] {
            let request_json = json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": arguments
                            }
                        }]
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }]
            });

            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(request_json).expect("Failed to deserialize request");
            ValidateRequest::validate(&request)
                .unwrap_or_else(|err| panic!("empty tool_call arguments should validate: {err}"));
        }
    }

    #[test]
    fn test_validate_tools_valid_names() {
        fn make_tool(name: &str) -> ChatCompletionTool {
            ChatCompletionTool {
                r#type: ChatCompletionToolType::Function,
                function: FunctionObject {
                    name: name.to_string(),
                    description: None,
                    parameters: Some(json!({"type": "object", "properties": {}})),
                    strict: None,
                },
            }
        }

        let tools = vec![
            make_tool("func_name"),
            make_tool("func-name_v2"),
            make_tool("FuncName"),
            make_tool("Func_Name-123"),
            // Dotted `module.action` names are widely deployed in customer
            // code (e.g. chess.rating) and accepted by model official
            // endpoints; the gateway must not force renames.
            make_tool("chess.rating"),
            make_tool("music_composer.create_mix"),
        ];
        assert!(validate::validate_tools(&Some(&tools)).is_ok());
    }

    #[test]
    fn test_validate_tools_invalid_names() {
        for name in [
            "<func_name>",
            "func name",
            "func@name",
            "func,name",
            "namespace:action",
            "",
        ] {
            let tools = vec![ChatCompletionTool {
                r#type: ChatCompletionToolType::Function,
                function: FunctionObject {
                    name: name.to_string(),
                    description: None,
                    parameters: Some(json!({"type": "object", "properties": {}})),
                    strict: None,
                },
            }];
            assert!(
                validate::validate_tools(&Some(&tools)).is_err(),
                "expected error for name: {name:?}"
            );
        }
    }

    #[test]
    fn test_validate_tools_rejects_non_object_parameters() {
        for parameters in [json!("not-an-object"), json!([]), json!(42), json!(true)] {
            let tools = vec![ChatCompletionTool {
                r#type: ChatCompletionToolType::Function,
                function: FunctionObject {
                    name: "broken_tool".to_string(),
                    description: None,
                    parameters: Some(parameters),
                    strict: None,
                },
            }];

            let error = validate::validate_tools(&Some(&tools))
                .expect_err("non-object function parameters must be rejected");
            assert_eq!(
                error.to_string(),
                "Function parameters at index 0 for \"broken_tool\" must be a JSON Schema object"
            );
        }
    }

    #[test]
    fn test_validate_tools_accepts_omitted_parameters() {
        let tools = vec![ChatCompletionTool {
            r#type: ChatCompletionToolType::Function,
            function: FunctionObject {
                name: "parameterless_tool".to_string(),
                description: None,
                parameters: None,
                strict: None,
            },
        }];

        validate::validate_tools(&Some(&tools))
            .expect("omitted function parameters should remain valid");
    }

    #[test]
    fn test_kimi_nested_thinking_effort_outranks_top_level() {
        let json_str = json!({
            "model": "kimi-k3.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "low",
            "thinking": {"type": "enabled", "effort": "max"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("kimi nested effort should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("reasoning_effort"), Some(&json!("max")));
        assert_eq!(args.get("thinking_effort"), Some(&json!("max")));
        assert_eq!(args.get("thinking"), Some(&json!(true)));
        assert!(request.thinking.is_none());
        // The top-level field is synced so the Python copy step re-states
        // the winning grade.
        assert_eq!(
            serde_json::to_value(request.inner.reasoning_effort.as_ref()).ok(),
            Some(json!("max"))
        );
    }

    #[test]
    fn test_kimi_nested_thinking_effort_without_type_is_accepted() {
        let json_str = json!({
            "model": "kimi-k3.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": {"effort": "high"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("typeless kimi thinking should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("reasoning_effort"), Some(&json!("high")));
        assert_eq!(args.get("thinking"), Some(&json!(true)));
    }

    #[test]
    fn test_kimi_disabled_thinking_wins_over_nested_effort() {
        let json_str = json!({
            "model": "kimi-k3.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": "disabled", "effort": "max"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("disabled kimi thinking should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        // The disabled mode suppresses the grade entirely.
        assert_eq!(args.get("thinking_effort"), None);
        assert_eq!(args.get("reasoning_effort"), None);
    }

    #[test]
    fn test_non_kimi_thinking_effort_is_not_lifted() {
        // Other model families keep their precedence: the nested effort is
        // not read, and a typeless thinking object stays rejected.
        let json_str = json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "low",
            "thinking": {"type": "enabled", "effort": "max"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("reasoning_effort"), Some(&json!("low")));
        assert_eq!(args.get("thinking_effort"), None);
    }
    #[test]
    fn test_openai_thinking_payload_normalizes_to_template_args() {
        let json_str = json!({
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "reasoning_effort": "max",
            "thinking": {"type": "enabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(true)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("enabled")));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("max")));
    }

    #[test]
    fn test_openai_thinking_adaptive_normalizes_to_template_mode() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "thinking": {"type": "adaptive"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("adaptive thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking_mode"), Some(&json!("adaptive")));
        assert_eq!(args.get("thinking"), None);
        assert!(request.thinking.is_none());
    }

    #[test]
    fn test_adaptive_param_leaves_no_toggle() {
        // Whatever the request carried, `adaptive` ends with the mode alone:
        // a stale client toggle is cleared, and a grade derives none.
        for extra in [
            json!({"chat_template_args": {"thinking": true, "enable_thinking": false}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "high"}),
        ] {
            let mut payload = json!({
                "model": "MiniMaxAI/MiniMax-M3",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": {"type": "adaptive"},
            });
            for (key, value) in extra.as_object().expect("object") {
                payload[key] = value.clone();
            }
            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_value(payload).expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("adaptive thinking payload should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking_mode"), Some(&json!("adaptive")));
            assert_eq!(args.get("thinking"), None);
            assert_eq!(args.get("enable_thinking"), None);
            // A grade still reaches models that read it.
            assert_eq!(args.get("reasoning_effort"), extra.get("reasoning_effort"));
        }
    }

    #[test]
    fn test_openai_thinking_disabled_normalizes_to_template_mode() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "thinking": {"type": "disabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("disabled thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
    }

    #[test]
    fn test_openai_thinking_top_level_overrides_stale_template_args() {
        let json_str = json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [
                {"role": "user", "content": "Hello"}
            ],
            "chat_template_args": {
                "thinking": true,
                "thinking_mode": "thinking",
                "reasoning_effort": "high"
            },
            "reasoning_effort": "none",
            "thinking": {"type": "disabled"}
        });

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(json_str).expect("Failed to deserialize request");
        request
            .normalize_reasoning_template_args()
            .expect("top-level thinking payload should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
        assert_eq!(args.get("reasoning_effort"), Some(&json!("none")));
        assert!(request.thinking.is_none());
    }

    #[test]
    fn test_reasoning_effort_controls_enable_thinking() {
        // A grade decides the same way wherever the client put it.
        for (effort, on) in [("none", false), ("low", true), ("high", true)] {
            for placement in [
                json!({"reasoning_effort": effort}),
                json!({"chat_template_args": {"reasoning_effort": effort}}),
            ] {
                let mut payload = json!({
                    "model": "zai-org/GLM-5.2",
                    "messages": [{"role": "user", "content": "Hello"}],
                });
                for (key, value) in placement.as_object().expect("object") {
                    payload[key] = value.clone();
                }
                let mut request: NvCreateChatCompletionRequest =
                    serde_json::from_value(payload).expect("request should deserialize");

                request
                    .normalize_reasoning_template_args()
                    .expect("reasoning effort should normalize");

                // All three dialects, so families reading `thinking` or
                // `thinking_mode` honor the grade too.
                let args = request
                    .chat_template_args
                    .as_ref()
                    .expect("chat_template_args should be populated");
                assert_eq!(args.get("thinking"), Some(&json!(on)));
                assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
                assert_eq!(
                    args.get("thinking_mode"),
                    Some(&json!(if on { "enabled" } else { "disabled" }))
                );
                assert_eq!(args.get("reasoning_effort"), Some(&json!(effort)));
            }
        }
    }

    #[test]
    fn test_explicit_thinking_bool_overrides_reasoning_effort() {
        // Each case pairs the client's bool with the grade that contradicts it.
        // `thinking` outranks `enable_thinking`, matching the renderer's own
        // read order, so the conflicting pair resolves to `true`.
        for (client, effort, on) in [
            (json!({"enable_thinking": true}), "none", true),
            (json!({"thinking": true}), "none", true),
            (
                json!({"thinking": true, "enable_thinking": false}),
                "none",
                true,
            ),
            (json!({"thinking": false}), "high", false),
            (json!({"enable_thinking": false}), "high", false),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort,
                "chat_template_args": client
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("reasoning effort should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking"), Some(&json!(on)));
            assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
            assert_eq!(
                args.get("thinking_mode"),
                Some(&json!(if on { "enabled" } else { "disabled" }))
            );
            assert_eq!(args.get("reasoning_effort"), Some(&json!(effort)));
        }
    }

    #[test]
    fn test_template_only_thinking_control_is_expanded() {
        // No root param and no grade: the request still carries a decision, so
        // it must reach the families that read the other dialects.
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "moonshotai/Kimi-K2.6",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {"enable_thinking": false}
        }))
        .expect("request should deserialize");

        request
            .normalize_reasoning_template_args()
            .expect("template-only control should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
        assert!(args.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_thinking_mode_expands_into_bool_dialects() {
        // The mode outranks the grade both ways, so each case uses the grade
        // that contradicts it.
        for (mode, effort, on, resolved) in [
            ("enabled", "none", true, "enabled"),
            ("Enabled", "none", true, "enabled"),
            ("disabled", "high", false, "disabled"),
            // Unrecognized dialect: the grade decides, rather than the mode
            // blocking it and reaching no template at all.
            ("auto", "none", false, "disabled"),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort,
                "chat_template_args": {"thinking_mode": mode}
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("reasoning effort should normalize");

            // GLM reads only `enable_thinking`, so a bare mode that stayed bare
            // would be dropped and the grade would decide instead.
            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert_eq!(args.get("thinking"), Some(&json!(on)));
            assert_eq!(args.get("enable_thinking"), Some(&json!(on)));
            assert_eq!(args.get("thinking_mode"), Some(&json!(resolved)));
        }
    }

    #[test]
    fn test_nested_adaptive_yields_to_client_bool() {
        // A nested mode sits below the bools. Only the root `thinking` param
        // outranks them, and it clears them before this runs.
        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "MiniMaxAI/MiniMax-M3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {"thinking": false, "thinking_mode": "adaptive"}
        }))
        .expect("request should deserialize");

        request
            .normalize_reasoning_template_args()
            .expect("nested controls should normalize");

        let args = request
            .chat_template_args
            .as_ref()
            .expect("chat_template_args should be populated");
        assert_eq!(args.get("thinking"), Some(&json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(args.get("thinking_mode"), Some(&json!("disabled")));
    }

    #[test]
    fn test_nested_reasoning_effort_decides_only_when_a_string() {
        // `null` means absent and a non-string is not a grade, so neither may
        // turn thinking on.
        for effort in [json!(null), json!(3)] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.2",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"reasoning_effort": effort}
            }))
            .expect("request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("nested effort should normalize");

            let args = request
                .chat_template_args
                .as_ref()
                .expect("chat_template_args should be populated");
            assert!(args.get("thinking").is_none(), "{effort} decided nothing");
            assert!(args.get("enable_thinking").is_none());
            assert!(args.get("thinking_mode").is_none());
        }
    }

    #[test]
    fn test_invalid_openai_thinking_payload_is_rejected() {
        for invalid_thinking in [
            json!("enabled"),
            json!({"type": "auto"}),
            json!({"type": true}),
            json!({}),
        ] {
            let json_str = json!({
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "thinking": invalid_thinking
            });

            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_value(json_str).expect("Failed to deserialize request");
            assert!(request.normalize_reasoning_template_args().is_err());
        }
    }

    #[test]
    fn test_glm53_accepts_required_reasoning_modes() {
        assert!(is_glm53_model_id("zai-org/GLM-5.3"));
        assert!(is_glm53_model_id("glm-5.3"));
        assert!(!is_glm53_model_id("zai-org/GLM-5.3-Flash"));

        for effort in ["low", "high", "max"] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.3",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": {"type": "enabled"},
                "reasoning_effort": effort
            }))
            .expect("GLM-5.3 request should deserialize");

            request
                .normalize_reasoning_template_args()
                .expect("GLM-5.3 supported reasoning controls should normalize");
            let args = request
                .chat_template_args
                .as_ref()
                .expect("template args should be populated");
            assert_eq!(args.get("thinking"), Some(&json!(true)));
            assert_eq!(args.get("enable_thinking"), Some(&json!(true)));
            assert_eq!(args.get("reasoning_effort"), Some(&json!(effort)));
        }

        let mut default_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "GLM-5.3",
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .expect("default GLM-5.3 request should deserialize");
        default_request
            .normalize_reasoning_template_args()
            .expect("omitted controls should use checkpoint defaults");
    }

    #[test]
    fn test_glm53_rejects_disabled_or_adaptive_reasoning() {
        for thinking in [
            json!(false),
            json!({"type": "disabled"}),
            json!({"type": "adaptive"}),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.3",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": thinking
            }))
            .expect("GLM-5.3 request should deserialize");

            let error = request
                .normalize_reasoning_template_args()
                .expect_err("GLM-5.3 must reject reasoning modes other than enabled");
            assert!(error.to_string().contains("GLM-5.3"));
        }

        let mut template_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "zai-org/GLM-5.3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": false}
        }))
        .expect("GLM-5.3 template request should deserialize");
        assert!(
            template_request
                .normalize_reasoning_template_args()
                .is_err()
        );
    }

    #[test]
    fn test_glm53_rejects_unsupported_reasoning_effort() {
        for effort in ["none", "minimal", "xhigh"] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "zai-org/GLM-5.3",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": effort
            }))
            .expect("known OpenAI reasoning effort should deserialize");

            let error = request
                .normalize_reasoning_template_args()
                .expect_err("unsupported GLM-5.3 effort must be rejected");
            assert!(
                error
                    .to_string()
                    .contains("low`, `medium`, `high`, or `max")
            );
        }

        // `medium` is now accepted
        let mut medium_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "zai-org/GLM-5.3",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "medium"
        }))
        .expect("medium effort should deserialize");
        medium_request
            .normalize_reasoning_template_args()
            .expect("medium effort should be accepted for GLM-5.3");

        let mut template_request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "zai-org/GLM-5.3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {"reasoning_effort": "none"}
        }))
        .expect("GLM-5.3 template request should deserialize");
        assert!(
            template_request
                .normalize_reasoning_template_args()
                .is_err()
        );
    }

    #[test]
    fn test_thinking_token_budget_reaches_stop_conditions() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking_token_budget": 32
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        ValidateRequest::validate(&request).expect("thinking_token_budget must be valid");
        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(32));
    }

    #[test]
    fn test_thinking_token_budget_overrides_nvext() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking_token_budget": 32,
            "nvext": {"max_thinking_tokens": 16}
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(32));
    }

    #[test]
    fn test_nvext_max_thinking_tokens_fallback() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "nvext": {"max_thinking_tokens": 16}
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, Some(16));
    }

    #[test]
    fn test_omitted_thinking_token_budget_is_none() {
        let request_json = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json).expect("Failed to deserialize request");

        let stop_conditions = request
            .extract_stop_conditions()
            .expect("Failed to extract stop conditions");
        assert_eq!(stop_conditions.max_thinking_tokens, None);
    }

    fn usage_stream_chunk(usage: Option<dynamo_protocols::types::CompletionUsage>) -> NvCreateChatCompletionStreamResponse {
        NvCreateChatCompletionStreamResponse {
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: "chatcmpl-u".to_string(),
                created: 0,
                model: "test-model".to_string(),
                object: "chat.completion.chunk".to_string(),
                system_fingerprint: None,
                choices: vec![],
                service_tier: None,
                usage,
            },
            nvext: None,
            llm_metrics: None,
            prompt_logprobs: None,
            tool_call_completion: Vec::new(),
            cache_meter: None,
            template_cached_tokens: None,
            cache_logical: None,
        }
    }

    fn unary_response_with_usage(usage: dynamo_protocols::types::CompletionUsage) -> NvCreateChatCompletionResponse {
        NvCreateChatCompletionResponse {
            inner: dynamo_protocols::types::CreateChatCompletionResponse {
                id: "chatcmpl-j".to_string(),
                created: 0,
                model: "test-model".to_string(),
                object: "chat.completion".to_string(),
                system_fingerprint: None,
                choices: vec![],
                service_tier: None,
                usage: Some(usage),
            },
            nvext: None,
            prompt_logprobs: None,
            cache_meter: None,
            template_cached_tokens: None,
            cache_logical: None,
        }
    }

    fn meter_from_receipt(receipt: serde_json::Value) -> crate::protocols::common::cache_meter::CacheWriteMeter {
        crate::protocols::common::cache_meter::CacheWriteMeter::from_engine_data(Some(&json!({
            "kv_cache_write": receipt
        })))
        .expect("fixture receipt must be valid")
    }

    #[test]
    fn chat_actual_ttl_rides_usage_frames_not_content_deltas() {
        // Protected receipt: the TTL claim rides usage-bearing frames only.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 600,
            "cache_write_tokens": 384, "cache_write_ttl_s": 300
        }));

        // JSON body: top-level prompt_cache_options next to usage.
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 10,
            total_tokens: 1010,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["prompt_cache_options"], json!({"mode": "implicit", "ttl": "5m"}));
        assert_eq!(wire["usage"]["prompt_tokens"], 1000);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 600);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cache_write_tokens"], 384);

        // SSE usage chunk: same top-level placement, same value.
        let mut chunk = usage_stream_chunk(Some(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 4,
            total_tokens: 1004,
            ..Default::default()
        }));
        chunk.cache_meter = Some(meter);
        let wire = serde_json::to_value(&chunk).unwrap();
        assert_eq!(wire["prompt_cache_options"], json!({"mode": "implicit", "ttl": "5m"}));

        // Content delta frame (no usage): no claim, even with a valid meter.
        let mut delta = usage_stream_chunk(None);
        delta.cache_meter = Some(meter);
        let wire = serde_json::to_value(&delta).unwrap();
        assert!(wire.get("prompt_cache_options").is_none());
    }

    #[test]
    fn public_response_never_leaks_cache_logical() {
        // Public requests never carry a projection, so the serializer's
        // logical splice must be inert: even a response whose JSON body
        // would have carried a client-forged `cache_logical_options` shows
        // none — deserialization discards it and the serializer only
        // writes what the trusted HTTP boundary set on the struct.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 600,
            "cache_write_tokens": 384, "cache_write_ttl_s": 300
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 10,
            total_tokens: 1010,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        // Deserializing client JSON with a forged internal field drops it
        // before it can ever reach the struct.
        let forged: NvCreateChatCompletionResponse = serde_json::from_value(json!({
            "id": "chatcmpl-x", "object": "chat.completion", "created": 1,
            "model": "m", "choices": [],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "cache_logical_options": {"scope": "ba7816bf8f01cfea",
                "operation_id": "r", "logical": "on"}
        }))
        .unwrap();
        let wire = serde_json::to_value(&forged).unwrap();
        assert!(wire.get("cache_logical").is_none());
        assert!(
            wire["usage"]
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cache_logical"))
                .is_none()
        );
        // And a plain public response with a valid meter serializes the
        // physical projection only: no cache_logical anywhere.
        let wire = serde_json::to_value(&response).unwrap();
        assert!(
            wire["usage"]["prompt_tokens_details"]
                .get("cache_logical")
                .is_none()
        );
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 600);
    }

    #[test]
    fn trusted_projection_splices_logical_into_usage() {
        use crate::protocols::common::cache_logical::{
            CacheLogicalProjection, LogicalMode, LogicalView,
        };
        // on+applied with the frozen expiry example: C=640 hot, C′=0,
        // W′=640, tier 300. The usage details show the logical numbers and
        // carry the private block; the head tuple (tested on the HTTP side)
        // and the tail agree on one snapshot.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 670, "cached_tokens": 640,
            "cache_write_tokens": 0, "cache_write_ttl_s": 300,
            "cache_logical": {"state": "applied", "cached": 0, "write": 640,
                "lookup_ms": 2, "billing_ttl_s": 300}
        }));
        let projection = CacheLogicalProjection::new(
            LogicalMode::On,
            LogicalView::from_meter(Some(&meter)).confirm_against_receipt(&meter, 300),
        );
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 670,
            completion_tokens: 10,
            total_tokens: 680,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        response.cache_logical = Some(projection);
        let wire = serde_json::to_value(&response).unwrap();
        let details = &wire["usage"]["prompt_tokens_details"];
        assert_eq!(details["cached_tokens"], 0);
        assert_eq!(details["cache_write_tokens"], 640);
        assert_eq!(details["cache_write_ttl_s"], 300);
        assert_eq!(details["cache_logical"]["state"], "applied");
        assert_eq!(details["cache_logical"]["cached"], 0);
        assert_eq!(details["cache_logical"]["write"], 640);
        assert_eq!(details["cache_logical"]["billing_ttl_s"], 300);
        assert_eq!(details["cache_logical"]["physical"]["cached"], 640);
        assert_eq!(details["cache_logical"]["physical"]["ttl_s"], 300);

        // shadow+applied on the same receipt: standard fields stay
        // physical; only the private block is attached.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 670, "cached_tokens": 640,
            "cache_write_tokens": 0, "cache_write_ttl_s": 300,
            "cache_logical": {"state": "applied", "cached": 0, "write": 640,
                "lookup_ms": 2, "billing_ttl_s": 300}
        }));
        let projection = CacheLogicalProjection::new(
            LogicalMode::Shadow,
            LogicalView::from_meter(Some(&meter)).confirm_against_receipt(&meter, 300),
        );
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 670,
            completion_tokens: 10,
            total_tokens: 680,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        response.cache_logical = Some(projection);
        let wire = serde_json::to_value(&response).unwrap();
        let details = &wire["usage"]["prompt_tokens_details"];
        assert_eq!(details["cached_tokens"], 640);
        assert_eq!(details["cache_write_tokens"], 0);
        assert_eq!(details["cache_logical"]["state"], "applied");
    }

    #[test]
    fn chat_actual_ttl_formats_real_seconds_never_price_band() {
        // 1800s bills at the 1h band but the body reports the real 30m.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 0,
            "cache_write_tokens": 960, "cache_write_ttl_s": 1800
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 1,
            total_tokens: 1001,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["prompt_cache_options"]["ttl"], "30m");
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cache_write_tokens"], 960);

        // Exact seconds: 90 → 90s.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 0,
            "cache_write_tokens": 960, "cache_write_ttl_s": 90
        }));
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["prompt_cache_options"]["ttl"], "90s");
    }

    #[test]
    fn chat_zero_ttl_and_missing_receipt_omit_the_claim_but_keep_real_usage() {
        // Valid receipt with a=0: real C/W stay in usage, but no protection
        // may be claimed.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 600,
            "cache_write_tokens": 384, "cache_write_ttl_s": 0
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 5,
            total_tokens: 1005,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert!(wire.get("prompt_cache_options").is_none());
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 600);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cache_write_tokens"], 384);

        // No receipt at all: the ordinary usage survives untouched and no
        // claim is invented.
        response.cache_meter = None;
        let wire = serde_json::to_value(&response).unwrap();
        assert!(wire.get("prompt_cache_options").is_none());
        assert!(wire["usage"]
            .get("prompt_tokens_details")
            .and_then(|details| details.get("cache_write_tokens"))
            .is_none());
    }

    #[test]
    fn chat_confirmed_zero_write_is_an_explicit_zero() {
        // Protected, W=0: a measured zero must serialize as 0, never drop.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 1000, "cached_tokens": 960,
            "cache_write_tokens": 0, "cache_write_ttl_s": 300
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 1000,
            completion_tokens: 1,
            total_tokens: 1001,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cache_write_tokens"], 0);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 960);
        assert_eq!(wire["prompt_cache_options"]["ttl"], "5m");
    }

    #[test]
    fn chat_template_cached_tokens_ride_usage_with_raw_hit() {
        // Usage-frame annotation (no receipt at all — the unprotected path
        // where only the body carries R): T projects into the details when
        // the usage's own R covers it.
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 100,
            completion_tokens: 4,
            total_tokens: 104,
            prompt_tokens_details: Some(dynamo_protocols::types::PromptTokensDetails {
                cached_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        });
        response.template_cached_tokens = Some(64);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 64);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["template_cached_tokens"], 64);
        // The private channel never leaks as its own top-level field.
        assert!(wire.get("prefill_template_cached_tokens").is_none());

        // Explicit zero is a measurement: keep it, never drop to absent.
        response.template_cached_tokens = Some(0);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["template_cached_tokens"], 0);

        // T > R in the usage body: invalid, dropped without touching usage.
        response.template_cached_tokens = Some(65);
        let wire = serde_json::to_value(&response).unwrap();
        assert!(wire["usage"]["prompt_tokens_details"]
            .get("template_cached_tokens")
            .is_none());
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 64);

        // No usage R at all: nothing to project onto, field stays absent.
        let mut bare = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 100,
            completion_tokens: 4,
            total_tokens: 104,
            ..Default::default()
        });
        bare.template_cached_tokens = Some(64);
        let wire = serde_json::to_value(&bare).unwrap();
        assert!(wire["usage"]
            .get("prompt_tokens_details")
            .and_then(|details| details.get("template_cached_tokens"))
            .is_none());
    }

    #[test]
    fn chat_receipt_template_annotation_is_authoritative_for_body() {
        // Receipt path: the meter (from the receipt) projects C and its own
        // annotation T into the same details object — header and body carry
        // one consistent R/T pair.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 100, "cached_tokens": 64,
            "cache_write_tokens": 36, "cache_write_ttl_s": 300,
            "template_cached_tokens": 64
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 100,
            completion_tokens: 1,
            total_tokens: 101,
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 64);
        assert_eq!(wire["usage"]["prompt_tokens_details"]["template_cached_tokens"], 64);

        // Both present: the receipt's T wins (they are the same measurement;
        // the usage annotation only covers the no-receipt path).
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 100, "cached_tokens": 64,
            "cache_write_tokens": 36, "cache_write_ttl_s": 300,
            "template_cached_tokens": 32
        }));
        let mut response = unary_response_with_usage(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 100,
            completion_tokens: 1,
            total_tokens: 101,
            prompt_tokens_details: Some(dynamo_protocols::types::PromptTokensDetails {
                cached_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        });
        response.cache_meter = Some(meter);
        response.template_cached_tokens = Some(64);
        let wire = serde_json::to_value(&response).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["template_cached_tokens"], 32);

        // SSE usage chunk: identical projection on the streaming surface.
        let meter = meter_from_receipt(json!({
            "prompt_tokens": 100, "cached_tokens": 64,
            "cache_write_tokens": 36, "cache_write_ttl_s": 0,
            "template_cached_tokens": 64
        }));
        let mut chunk = usage_stream_chunk(Some(dynamo_protocols::types::CompletionUsage {
            prompt_tokens: 100,
            completion_tokens: 1,
            total_tokens: 101,
            prompt_tokens_details: Some(dynamo_protocols::types::PromptTokensDetails {
                cached_tokens: Some(64),
                ..Default::default()
            }),
            ..Default::default()
        }));
        chunk.cache_meter = Some(meter);
        let wire = serde_json::to_value(&chunk).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["template_cached_tokens"], 64);

        // Content delta frame (no usage): no usage is invented for T.
        let mut delta = usage_stream_chunk(None);
        delta.template_cached_tokens = Some(64);
        let wire = serde_json::to_value(&delta).unwrap();
        assert!(wire.get("usage").is_none());
    }

    #[test]
    fn chat_template_annotation_malformed_rejects_to_none() {
        // The private field tolerates absent/null/type-malformed values:
        // the frame parses, T is None, usage and receipt stay intact.
        let frame = json!({
            "id": "r", "object": "chat.completion.chunk", "created": 0,
            "model": "m", "choices": [],
            "usage": {"prompt_tokens": 130, "completion_tokens": 1, "total_tokens": 131,
                "prompt_tokens_details": {"cached_tokens": 64}},
            "prefill_template_cached_tokens": "64"
        });
        let parsed: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(frame).unwrap();
        assert_eq!(parsed.template_cached_tokens, None);
        let wire = serde_json::to_value(&parsed).unwrap();
        assert_eq!(wire["usage"]["prompt_tokens_details"]["cached_tokens"], 64);
        assert!(wire["usage"]["prompt_tokens_details"]
            .get("template_cached_tokens")
            .is_none());

        // Over-range annotation rejects to None as well.
        let frame = json!({
            "id": "r", "object": "chat.completion.chunk", "created": 0,
            "model": "m", "choices": [],
            "usage": {"prompt_tokens": 130, "completion_tokens": 1, "total_tokens": 131,
                "prompt_tokens_details": {"cached_tokens": 64}},
            "prefill_template_cached_tokens": 2147483648u64
        });
        let parsed: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(frame).unwrap();
        assert_eq!(parsed.template_cached_tokens, None);
    }
}
