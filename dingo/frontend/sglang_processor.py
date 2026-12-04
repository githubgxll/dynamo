#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

#
# Use SGLang for input and output processing
#

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncGenerator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait as _futures_wait
from dataclasses import dataclass
from typing import Any, cast

from dynamo._internal import ModelDeploymentCard
from dynamo.llm import ModelCardInstanceId, PythonAsyncEngine, RoutedEngine
from dynamo.llm.exceptions import HttpError, InvalidArgument, RoutedError, Unknown
from sglang.srt.parser.conversation import chat_template_exists
from sglang.srt.hf_transformers import (
    get_config,
    get_generation_config,
    get_tokenizer,
)

from dingo.common.cache_logical import project_receipt_public_prompt_tokens
from dingo.common.multimodal.cache_uuid import reject_unsupported_multimodal_uuids
from dingo.common.utils.input_params import resolve_thinking_token_budget
from dingo.frontend.cache_salt import (
    project_cache_logical_options,
    project_cache_salt,
    project_cache_retention_ttl_s,
    resolve_cache_salt,
)
from dingo.frontend.frontend_args import FrontendConfig

from .sglang_prepost import (
    ReasoningParser,
    SglangStreamingPostProcessor,
    ToolCallParserType,
    _client_wants_separate_reasoning,
    _get_history_tool_calls_count,
    _guided_output_requires_reasoning as _guided_output_requires_reasoning,
    convert_tools,
    create_parsers,
    detect_force_reasoning_from_template,
    preprocess_chat_request,
    resolve_skip_special_tokens,
)
from .structural_tag_policy import runtime_structural_tag_options
from .thinking import runtime_default_thinking_mode
from .utils import (
    PreprocessError,
    as_error_envelope,
    extract_mm_urls,
    handle_engine_error,
    make_internal_error,
    nvext_extra_field_requested,
    random_uuid,
    read_jinja_chat_template,
    resolve_chat_template,
    worker_warmup,
)

logger = logging.getLogger(__name__)

DEFAULT_SGLANG_STREAM_INTERVAL: int = 1
# Bound reasoning and answer tokens together when the client omits both limits.
DEFAULT_SGLANG_MAX_TOKENS: int = 8192

# Internal carrier key mirroring the Rust constant in
# lib/llm/src/protocols/openai/chat_completions.rs (INTERNAL_SGLEXT_KEY).
# The Python processor stashes SGLang's cached_tokens_details under this key
# inside the response nvext; the Rust serializer promotes it to a top-level
# `sglext` field on the wire. Clients never see this key.
_INTERNAL_SGLEXT_KEY = "__dynamo_internal_sglext"

# Only this Decode admission error is safe to expose. Other ValueErrors from
# the routed stream can contain private backend diagnostics.
_CONTEXT_OVERFLOW = re.compile(
    r"InvalidRequest: ValueError: Requested token count exceeds the model's "
    r"maximum context length of ([0-9]{1,20}) tokens\. "
    r"You requested a total of ([0-9]{1,20}) tokens: "
    r"([0-9]{1,20}) tokens from the input messages and "
    r"([0-9]{1,20}) tokens for the completion\. "
    r"Please reduce the number of tokens in the input messages or the "
    r"completion to fit within the limit\."
)


def _public_context_overflow(exc: ValueError) -> str | None:
    match = _CONTEXT_OVERFLOW.fullmatch(str(exc))
    if match is None:
        return None
    limit, total, prompt, budget = map(int, match.groups())
    if total != prompt + budget or total <= limit:
        return None
    return (
        f"Requested {total} tokens ({prompt} input + {budget} completion); "
        f"the model context limit is {limit}. Reduce the input or completion budget."
    )


def _check_media_timeout(message: str) -> None:
    # The media loader wraps the timeout as ValueError across the worker RPC.
    # Match that whole diagnostic, including the repeated URL, and never
    # expose the URL (it may contain a signed query) in the public response.
    if re.fullmatch(
        r"InvalidRequest: ValueError: Could not load media (https?://\S+): "
        r"Timed out while downloading media URL: \1",
        message,
    ):
        raise HttpError(504, "Timed out downloading the remote media URL.")


def _cached_tokens_details_from_engine_data(
    engine_data: Any,
) -> dict[str, Any] | None:
    """Extract and normalize cached_tokens_details from engine_data.

    The decode handler copies sglang's ``meta_info.cached_tokens_details`` into
    ``engine_data.cached_tokens_details`` on usage-bearing chunks. This normalizes
    the shape so the carrier payload matches sglang's native ``sglext`` field.
    Returns ``None`` when the detail is absent or malformed.
    """
    if not isinstance(engine_data, dict):
        return None
    details = engine_data.get("cached_tokens_details")
    if not isinstance(details, dict):
        return None

    normalized: dict[str, Any] = {
        "device": details.get("device", 0),
        "host": details.get("host", 0),
    }
    if "storage" in details:
        normalized["storage"] = details.get("storage", 0)
        normalized["storage_backend"] = details.get("storage_backend")
    return normalized


def _cached_tokens_from_usage(usage: dict[str, Any] | None) -> int | None:
    if not isinstance(usage, dict):
        return None
    prompt_details = usage.get("prompt_tokens_details")
    if not isinstance(prompt_details, dict):
        return None
    cached_tokens = prompt_details.get("cached_tokens")
    return cached_tokens if isinstance(cached_tokens, int) else None


def _template_prefix_hits(ranges: tuple[tuple[int, int], ...], cached: int) -> int:
    """Intersect ordered, disjoint template spans with the actual prefix hit."""
    total = 0
    for start, end in ranges:
        if start >= cached:
            break
        total += min(end, cached) - start
    return total


def _deduct_uncounted_prompt_tokens(
    usage: dict[str, Any],
    uncounted_prompt_tokens: int,
) -> dict[str, Any]:
    """Deduct the model's uncounted prompt-stub tokens from reported usage.

    Models with a native encoding contract (Kimi K3's ``GENERATION_STUB_TOKENS``)
    prepend generation-scaffold tokens the encoder itself never counts toward
    usage. The physical prompt sent to the worker and its internal cached-token
    statistics are untouched; only the reported ``prompt_tokens`` and the
    derived ``total_tokens`` reflect the model's counting contract.

    Mirrors sglang's ``reported_prompt_tokens`` (``max(0, prompt - uncounted)``).
    The engine dict is copied so the raw engine value stays observable upstream.
    """
    if uncounted_prompt_tokens <= 0:
        return usage
    prompt_tokens = usage.get("prompt_tokens")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool):
        return usage
    reported = max(0, prompt_tokens - uncounted_prompt_tokens)
    adjusted = dict(usage)
    adjusted["prompt_tokens"] = reported
    if isinstance(usage.get("total_tokens"), int) and not isinstance(
        usage.get("total_tokens"), bool
    ):
        adjusted["total_tokens"] = reported + usage.get("completion_tokens", 0)
    return adjusted


def _project_receipt_public_prompt_tokens(
    receipt: Any,
    uncounted_prompt_tokens: int,
) -> Any:
    """Project the prefill receipt onto the public prompt-token metric.

    Thin wrapper over the shared frozen contract in
    ``dingo.common.cache_logical.project_receipt_public_prompt_tokens``:
    only the public P is projected (C/W stay the engine's raw measurements),
    and an attached ``applied`` logical group is re-validated against the
    shrunk public P — a logical overflow is dropped, never clamped, and the
    ``uncached`` remainder is recomputed so an invalid receipt never
    reaches old consumers.
    """
    return project_receipt_public_prompt_tokens(receipt, uncounted_prompt_tokens)


def _continuous_usage_requested(request: dict[str, Any]) -> bool:
    options = request.get("stream_options") or {}
    return bool(
        request.get("stream")
        and options.get("include_usage")
        and options.get("continuous_usage_stats")
    )


def _normalize_eos_token_ids(value: Any) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, (list, tuple, set)):
        token_ids: list[int] = []
        seen: set[int] = set()
        for token_id in value:
            if isinstance(token_id, int) and not isinstance(token_id, bool):
                if token_id not in seen:
                    token_ids.append(token_id)
                    seen.add(token_id)
        return token_ids
    return []


def _request_stop_strings(
    request: dict[str, Any], *, match_visible: bool = False
) -> set[str]:
    if request.get("include_stop_str_in_output") is True and not match_visible:
        return set()
    stop = request.get("stop")
    if isinstance(stop, str):
        return {stop} if stop else set()
    if isinstance(stop, list):
        return {item for item in stop if isinstance(item, str) and item}
    return set()


def _merge_eos_token_ids(*values: Any) -> list[int]:
    """Normalize, merge, and stably deduplicate EOS token ID sources."""
    token_ids: list[int] = []
    seen: set[int] = set()
    for value in values:
        for token_id in _normalize_eos_token_ids(value):
            if token_id not in seen:
                token_ids.append(token_id)
                seen.add(token_id)
    return token_ids


_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1
_U32_MAX = 2**32 - 1


def _is_i32(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and _I32_MIN <= value <= _I32_MAX
    )


def _is_u32(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= _U32_MAX
    )


def _finite_float(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _routing_from_agent_hints(nvext: dict[str, Any]) -> dict[str, Any] | None:
    agent_hints = nvext.get("agent_hints")
    if not isinstance(agent_hints, dict):
        return None

    routing: dict[str, Any] = {}
    priority = agent_hints.get("priority")
    if _is_i32(priority):
        priority_value = cast(int, priority)
        routing["priority"] = priority_value
        routing["priority_jump"] = float(max(priority_value, 0))
    else:
        latency_sensitivity = _finite_float(agent_hints.get("latency_sensitivity"))
        if latency_sensitivity is not None:
            routing["priority_jump"] = latency_sensitivity

    strict_priority = agent_hints.get("strict_priority")
    if _is_u32(strict_priority):
        routing["strict_priority"] = strict_priority

    expected_output_tokens = agent_hints.get("osl")
    if _is_u32(expected_output_tokens):
        routing["expected_output_tokens"] = expected_output_tokens

    return routing or None


def _request_stop_token_ids(request: dict[str, Any]) -> list[int]:
    """Merge ``stop_token_ids`` with the legacy integer-valued ``stop`` form."""
    values: list[Any] = list(request.get("stop_token_ids") or [])
    stop = request.get("stop")
    if isinstance(stop, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in stop
    ):
        values.extend(stop)
    return _normalize_eos_token_ids(values)


def _tokenizer_eos_token_ids(tokenizer: Any) -> list[int]:
    return _merge_eos_token_ids(
        getattr(tokenizer, "eos_token_ids", None),
        getattr(tokenizer, "eos_token_id", None),
    )


def _resolve_model_eos_token_ids(
    *,
    tokenizer: Any,
    source_path: str,
    trust_remote_code: bool,
) -> list[int]:
    """Resolve every model EOS ID used by SGLang and the tokenizer.

    A Hugging Face tokenizer commonly exposes only its primary EOS token,
    while model ``config.json`` and ``generation_config.json`` can declare
    additional stop tokens. SGLang unions both model-level sources, so Dingo's
    post-processor must do the same or those control tokens can leak when tool
    parsing requires ``skip_special_tokens=False``.

    Config-loading failures retain the previous tokenizer-only behavior rather
    than preventing the frontend from starting.
    """
    config_eos_token_ids: list[int] = []
    generation_eos_token_ids: list[int] = []
    tokenizer_eos_token_ids = _tokenizer_eos_token_ids(tokenizer)

    try:
        config = get_config(
            source_path,
            trust_remote_code=trust_remote_code,
        )
        config_eos_token_ids = _normalize_eos_token_ids(
            getattr(config, "eos_token_id", None)
        )
    except Exception as exc:
        logger.warning(
            "Failed to load model config EOS token IDs from %s; "
            "falling back to remaining sources: %s",
            source_path,
            exc,
        )

    try:
        generation_config = get_generation_config(
            source_path,
            trust_remote_code=trust_remote_code,
        )
        if generation_config is not None:
            generation_eos_token_ids = _normalize_eos_token_ids(
                getattr(generation_config, "eos_token_id", None)
            )
    except Exception as exc:
        logger.warning(
            "Failed to load generation config EOS token IDs from %s; "
            "falling back to remaining sources: %s",
            source_path,
            exc,
        )

    eos_token_ids = _merge_eos_token_ids(
        config_eos_token_ids,
        generation_eos_token_ids,
        tokenizer_eos_token_ids,
    )
    logger.info(
        "Resolved SGLang EOS token IDs for %s: %s "
        "(model_config=%s generation_config=%s tokenizer=%s)",
        source_path,
        eos_token_ids,
        config_eos_token_ids,
        generation_eos_token_ids,
        tokenizer_eos_token_ids,
    )
    return eos_token_ids


def _model_eos_token_ids(tokenizer: Any, source_path: str) -> list[int]:
    """Merge tokenizer EOS IDs with the model generation configuration.

    SGLang mode detokenizes in the frontend, bypassing both Dynamo's Rust EOS
    resolution and SGLang's own ``trim_matched_stop``, so the merge is redone here.
    For most models the tokenizer's EOS is already the real terminal token and this
    is a no-op. Kimi-K3 splits them: it closes messages with the XTML protocol token
    163586 ``<|end_of_msg|>``, declared only in generation config, while the
    tokenizer reports a different token, 163585 ``[EOS]``.
    Strips the trailing token only; splitting reasoning is ``force_reasoning``'s job.
    """
    token_ids = _tokenizer_eos_token_ids(tokenizer)
    generation_config_path = os.path.join(source_path, "generation_config.json")
    try:
        with open(generation_config_path, encoding="utf-8") as config_file:
            generation_config = json.load(config_file)
    except FileNotFoundError:
        return token_ids
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Could not read EOS IDs from %s: %s",
            generation_config_path,
            exc,
        )
        return token_ids

    configured_ids = _normalize_eos_token_ids(
        generation_config.get("eos_token_id")
        if isinstance(generation_config, dict)
        else None
    )
    seen = set(token_ids)
    token_ids.extend(token_id for token_id in configured_ids if token_id not in seen)
    return token_ids


def _load_tokenizer(source_path: str, trust_remote_code: bool):
    """Load the SGLang tokenizer, falling back to an on-disk chat template
    (e.g. chat_template.json) when the tokenizer defines none."""
    tokenizer = get_tokenizer(source_path, trust_remote_code=trust_remote_code)
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = resolve_chat_template(source_path, backend="sglang")
    return tokenizer


def _runtime_config_parser_name(
    mdc: ModelDeploymentCard,
    key: str,
) -> str | None:
    runtime_config = mdc.runtime_config()
    if not isinstance(runtime_config, dict):
        return None
    value = runtime_config.get(key)
    return value if isinstance(value, str) and value else None


def _guided_json_is_content(preproc: dict[str, Any]) -> bool:
    return (
        "json" in (preproc["sampling_options"]["guided_decoding"] or {})
        and not preproc["require_reasoning"]
    )


def _infer_reasoning_parser_name(
    source_path: str, chat_template: str | None
) -> str | None:
    """Infer known think-tag parsers from the discovered model, not its alias."""
    if not detect_force_reasoning_from_template(chat_template):
        return None
    try:
        with open(os.path.join(source_path, "config.json"), encoding="utf-8") as f:
            model_config = json.load(f)
    except (OSError, ValueError):
        logger.warning("Cannot infer reasoning parser from %s/config.json", source_path)
        return None
    parser = {
        "glm_moe_dsa": "glm45",
        "glm5_next": "glm45",
    }.get(model_config.get("model_type"))
    if parser is None:
        logger.warning(
            "Thinking template detected for model_type=%r without a reasoning parser; "
            "configure --dyn-reasoning-parser to separate reasoning and answer stops",
            model_config.get("model_type"),
        )
    return parser


def _unsupported_n_message(n: int) -> str:
    return f"Unsupported value: 'n={n}'. This endpoint currently supports only n=1."


_FINISH_REASON_MAP: dict[str, str] = {
    "eos": "stop",
    "stop": "stop",
    "length": "length",
    "error": "error",
    "abort": "stop",
    "cancelled": "stop",
    "content_filter": "stop",
}


def _map_finish_reason(raw: str | None) -> str | None:
    """Map Dynamo router finish reasons to OpenAI finish reasons.

    Exact matches use the dict.  Prefixed variants (``error:timeout``,
    ``abort:cancelled``) are handled by ``startswith`` fallbacks.
    """
    if raw is None:
        return None
    mapped = _FINISH_REASON_MAP.get(raw)
    if mapped is not None:
        return mapped
    if raw.startswith("error"):
        return "error"
    if raw.startswith("abort"):
        return "stop"
    return raw


# ---------------------------------------------------------------------------
# Worker process globals (initialized once per process by _init_worker)
# ---------------------------------------------------------------------------
_w_tokenizer: Any = None
_w_tool_call_parser_name: str | None = None
_w_reasoning_parser_name: str | None = None
_w_exclude_tools_when_tool_choice_none: bool = True
_w_template_force_reasoning: bool = False
_w_default_thinking_mode: str | None = None
_w_structural_tag_mode: str = "off"
_w_structural_tag_scope: str = "auto"
_w_structural_tag_schema: str = "auto"


def _load_chat_template(chat_template: str | None) -> str | None:
    """Load a chat template override from a Jinja template file."""
    if not chat_template:
        return None
    if chat_template_exists(chat_template):
        raise ValueError(
            "SGLang built-in chat template names are not supported by "
            "Dynamo's SGLang chat processor; pass a .jinja template file path."
        )
    expanded_template = os.path.expanduser(os.path.expandvars(chat_template))
    if not os.path.exists(expanded_template):
        raise FileNotFoundError(f"Chat template file not found: {expanded_template}")
    if not os.path.isfile(expanded_template):
        raise FileNotFoundError(
            f"Chat template path is not a file: {expanded_template}"
        )
    if not expanded_template.endswith(".jinja"):
        raise ValueError(
            "Dynamo's SGLang chat processor supports only .jinja chat template "
            f"files, got: {expanded_template}"
        )
    return read_jinja_chat_template(expanded_template, backend="sglang")


@dataclass
class SglangPreprocessWorkerResult:
    """Picklable return value from the SGLang preprocess worker."""

    prompt_token_ids: list[int]
    dynamo_preproc: dict[str, Any]
    request: dict[str, Any]
    force_reasoning: bool = False
    response_format_guided_active: bool = False
    tool_guided_active: bool = False
    named_zero_arg_tool: str | None = None
    # ``effective_reasoning_parser_name`` is None when the request opted out
    # via ``separate_reasoning=False``; the main process must skip creating
    # a reasoning parser in that case so the pool path matches the inline
    # path byte-for-byte.
    effective_reasoning_parser_name: str | None = None
    # Effective tools for parser initialization: top-level ``tools`` merged
    # with validated per-message dynamic tools (Kimi path). ``None`` means
    # "use convert_tools(request.tools)" — i.e. no dynamic tools were
    # declared, so the caller keeps its legacy fallback.
    effective_tools: Any = None
    # Prompt tokens the bound model's encoder does not count toward the
    # reported usage (e.g. the Kimi generation-stub scaffold). Reported by
    # ``preprocess_chat_request``; the processor deducts it from usage only,
    # never from the physical prompt sent to the worker.
    uncounted_prompt_tokens: int = 0
    template_token_ranges: tuple[tuple[int, int], ...] | None = None


def _init_worker(
    model_path: str,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    exclude_tools_when_tool_choice_none: bool = True,
    trust_remote_code: bool = False,
    template_force_reasoning: bool = False,
    chat_template: str | None = None,
    default_thinking_mode: str | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
) -> None:
    """Initialize a worker process with its own tokenizer."""
    global _w_tokenizer, _w_tool_call_parser_name, _w_reasoning_parser_name
    global _w_exclude_tools_when_tool_choice_none, _w_template_force_reasoning
    global _w_default_thinking_mode, _w_structural_tag_mode
    global _w_structural_tag_scope, _w_structural_tag_schema
    _w_tokenizer = _load_tokenizer(model_path, trust_remote_code)
    if chat_template is not None:
        _w_tokenizer.chat_template = chat_template
    _w_tool_call_parser_name = tool_call_parser_name
    _w_reasoning_parser_name = reasoning_parser_name
    _w_exclude_tools_when_tool_choice_none = exclude_tools_when_tool_choice_none
    _w_template_force_reasoning = template_force_reasoning
    _w_default_thinking_mode = default_thinking_mode
    _w_structural_tag_mode = structural_tag_mode
    _w_structural_tag_scope = structural_tag_scope
    _w_structural_tag_schema = structural_tag_schema


def _preprocess_worker(
    request: dict[str, Any],
    model_name: str,
    eos_token_ids: list[int] | None,
) -> SglangPreprocessWorkerResult:
    """Preprocess a request in a worker process and return a picklable result."""
    pre = preprocess_chat_request(
        request,
        tokenizer=_w_tokenizer,
        tool_call_parser_name=_w_tool_call_parser_name,
        reasoning_parser_name=_w_reasoning_parser_name,
        exclude_tools_when_tool_choice_none=_w_exclude_tools_when_tool_choice_none,
        template_force_reasoning=_w_template_force_reasoning,
        default_thinking_mode=_w_default_thinking_mode,
        structural_tag_mode=_w_structural_tag_mode,
        structural_tag_scope=_w_structural_tag_scope,
        structural_tag_schema=_w_structural_tag_schema,
    )

    n = request.get("n", 1)
    if n != 1:
        raise PreprocessError(_unsupported_n_message(n))

    dynamo_preproc = _build_dynamo_preproc(
        request,
        pre.prompt_token_ids,
        model_name,
        eos_token_ids,
        pre.guided_decoding,
        pre.tool_call_parser,
        pre.reasoning_parser,
        require_reasoning=pre.require_reasoning,
        force_reasoning=pre.force_reasoning,
    )

    effective_reasoning_parser_name = (
        _w_reasoning_parser_name if _client_wants_separate_reasoning(request) else None
    )

    return SglangPreprocessWorkerResult(
        prompt_token_ids=pre.prompt_token_ids,
        dynamo_preproc=dynamo_preproc,
        request=request,
        force_reasoning=pre.force_reasoning,
        response_format_guided_active=pre.response_format_guided_active,
        tool_guided_active=pre.tool_guided_active,
        effective_reasoning_parser_name=effective_reasoning_parser_name,
        named_zero_arg_tool=pre.named_zero_arg_tool,
        effective_tools=pre.effective_tools,
        uncounted_prompt_tokens=pre.uncounted_prompt_tokens,
        template_token_ranges=pre.template_token_ranges,
    )


_BASE64_IMAGE_HEADER = re.compile(r"data:[^,]*;base64,", re.IGNORECASE | re.ASCII)
_BASE64_ALPHABET = re.compile(r"[A-Za-z0-9+/]+")


def _validate_inline_image_url(url: str) -> None:
    header = _BASE64_IMAGE_HEADER.match(url)
    if header is None:
        return  # Remote URLs and non-Base64 media stay on the existing path.
    start = header.end()
    size = len(url) - start
    padding = 2 if url.endswith("==") else int(url.endswith("="))
    # Check standard Base64 without copying or decoding the image payload.
    if size % 4 or not _BASE64_ALPHABET.fullmatch(url, start, len(url) - padding):
        raise PreprocessError("image_url contains invalid Base64 data")


def _build_dynamo_preproc(
    request: dict[str, Any],
    prompt_token_ids: list[int],
    model_name: str,
    eos_token_ids: int | list[int] | None,
    guided_decoding: dict[str, Any] | None = None,
    tool_call_parser: ToolCallParserType | None = None,
    reasoning_parser: ReasoningParser | None = None,
    require_reasoning: bool = False,
    force_reasoning: bool = False,
) -> dict[str, Any]:
    """Build the Dynamo preprocessed request dict from request fields."""
    thinking_token_budget = resolve_thinking_token_budget(request)
    require_reasoning = require_reasoning or (
        thinking_token_budget is not None and force_reasoning
    )
    max_tokens = request.get("max_completion_tokens")
    if max_tokens is None:
        max_tokens = request.get("max_tokens")
    if max_tokens is None:
        max_tokens = DEFAULT_SGLANG_MAX_TOKENS

    frequency_penalty = request.get("frequency_penalty", 0.0)
    # GLM-5.3 compatibility policy: accept negative values without rewarding
    # repetition. Official API probes complete normally with -2; this is our
    # compatibility choice, not a claim about the provider's implementation.
    # Match the exact model ID (also accepting a repository-qualified ID),
    # rather than applying the policy to every model using the GLM parser.
    if (
        model_name.rsplit("/", 1)[-1].lower() == "glm-5.3"
        and isinstance(frequency_penalty, (int, float))
        and frequency_penalty < 0
    ):
        frequency_penalty = 0.0

    stop = request.get("stop")
    stop_token_ids = _request_stop_token_ids(request)
    if isinstance(stop, str):
        stop = [stop]
    elif isinstance(stop, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in stop
    ):
        stop = []
    elif stop is None:
        stop = []

    # The worker sees the unsplit reasoning/answer stream. String stops belong
    # to the frontend when a reasoning parser is active; token stops and EOS
    # remain backend-owned.
    if reasoning_parser is not None:
        stop = []

    # Handle logprobs
    logprobs_val = None
    logprobs = request.get("logprobs")
    top_logprobs = request.get("top_logprobs")
    if logprobs is True:
        logprobs_val = top_logprobs if top_logprobs is not None else 1
    elif isinstance(logprobs, int) and not isinstance(logprobs, bool):
        logprobs_val = logprobs
    elif top_logprobs not in (None, 0):
        logprobs_val = top_logprobs

    nvext = request.get("nvext") or {}
    routing = request.get("routing")
    nvext_routing = (
        _routing_from_agent_hints(nvext) if isinstance(nvext, dict) else None
    )
    if isinstance(nvext, dict):
        # Preserve explicit targets for the router to resolve in the current phase.
        # Rank zero is a valid target; only absent/null values are omitted.
        worker_routing = {
            key: nvext[key]
            for key in (
                "backend_instance_id",
                "decode_worker_id",
                "prefill_worker_id",
                "dp_rank",
                "prefill_dp_rank",
            )
            if nvext.get(key) is not None
        }
        if worker_routing:
            nvext_routing = {**(nvext_routing or {}), **worker_routing}
    if isinstance(routing, dict):
        if nvext_routing:
            routing = {**nvext_routing, **routing}
    else:
        routing = nvext_routing

    preproc = {
        "model": model_name,
        "token_ids": prompt_token_ids,
        "require_reasoning": require_reasoning,
        "stop_conditions": {
            "max_tokens": max_tokens,
            "stop": stop,
            "stop_token_ids": stop_token_ids,
            "min_tokens": request.get("min_tokens", 0),
            "ignore_eos": request.get("ignore_eos", False),
            "max_thinking_tokens": thinking_token_budget,
        },
        "sampling_options": {
            "n": request.get("n", 1),
            "presence_penalty": request.get("presence_penalty", 0.0),
            "frequency_penalty": frequency_penalty,
            "repetition_penalty": request.get("repetition_penalty", 1.0),
            "temperature": request.get("temperature", 1.0),
            "top_p": request.get("top_p", 1.0),
            # SGLang uses -1 for "disabled", OpenAI/vLLM use 0
            "top_k": request.get("top_k", 0) or -1,
            "min_p": request.get("min_p", 0.0),
            "seed": request.get("seed"),
            "include_stop_str_in_output": request.get(
                "include_stop_str_in_output", False
            ),
            "guided_decoding": guided_decoding,
        },
        "output_options": {
            "logprobs": logprobs_val,
            "prompt_logprobs": None,
            # Preserve special tokens when a parser is active so delimiters
            # remain visible. Mirrors the post-processor's decode behavior.
            "skip_special_tokens": resolve_skip_special_tokens(
                request.get("skip_special_tokens"),
                has_parser=tool_call_parser is not None or reasoning_parser is not None,
            ),
            "return_tokens_as_token_ids": request.get("return_tokens_as_token_ids"),
            "continuous_usage_stats": _continuous_usage_requested(request),
        },
        "eos_token_ids": _normalize_eos_token_ids(eos_token_ids),
        "annotations": [],
        "routing": routing,
    }
    project_cache_retention_ttl_s(preproc, request)
    project_cache_logical_options(preproc, request)

    try:
        # Forward multimodal URLs so the backend handler can load the media.
        mm_data, mm_uuids = extract_mm_urls(request.get("messages", []))
        reject_unsupported_multimodal_uuids(mm_uuids)
    except ValueError as exc:
        raise PreprocessError(str(exc)) from exc
    if mm_data:
        for image in mm_data.get("image_url", ()):
            _validate_inline_image_url(image["Url"])
        preproc["multi_modal_data"] = mm_data

    nvext_passthrough = {
        key: nvext[key] for key in ("metadata_upload", "extra_fields") if key in nvext
    }
    if nvext_passthrough:
        preproc["extra_args"] = {"nvext": nvext_passthrough}

    try:
        project_cache_salt(preproc, resolve_cache_salt(request))
    except ValueError as exc:
        raise PreprocessError(str(exc)) from exc

    return preproc


class SglangProcessor:
    def __init__(
        self,
        tokenizer,
        routed_engine: RoutedEngine,
        tool_call_parser_name: str | None,
        reasoning_parser_name: str | None,
        eos_token_ids: list[int] | None,
        debug_perf: bool = False,
        preprocess_pool: ProcessPoolExecutor | None = None,
        preprocess_workers: int = 0,
        stream_interval: int = 1,
        default_thinking_mode: str | None = None,
        structural_tag_mode: str = "off",
        structural_tag_scope: str = "auto",
        structural_tag_schema: str = "auto",
        kimi_completion_limit: int | None = None,
    ):
        self.kimi_completion_limit = kimi_completion_limit
        self.tokenizer = tokenizer
        # Detect force_reasoning once from the chat template, matching
        # sglang's template_manager. Per-request overrides still apply
        # (see resolve_request_force_reasoning).
        self.template_force_reasoning = detect_force_reasoning_from_template(
            getattr(tokenizer, "chat_template", None)
        )
        if self.template_force_reasoning:
            logger.info(
                "Detected force-reasoning pattern in chat template; "
                "thinking tokens will route to delta.reasoning_content by "
                "default (clients can opt out via "
                "separate_reasoning=false or "
                "chat_template_kwargs.enable_thinking=false)."
            )
        self.routed_engine = routed_engine
        self.tool_call_parser_name = tool_call_parser_name
        self.reasoning_parser_name = reasoning_parser_name
        self.exclude_tools_when_tool_choice_none = True
        self.eos_token_ids = _normalize_eos_token_ids(eos_token_ids)
        self.debug_perf = debug_perf
        self.stream_interval = stream_interval
        self.default_thinking_mode = default_thinking_mode
        self.structural_tag_mode = structural_tag_mode
        self.structural_tag_scope = structural_tag_scope
        self.structural_tag_schema = structural_tag_schema
        self.preprocess_pool = preprocess_pool
        if preprocess_pool is not None:
            self._worker_semaphore: asyncio.Semaphore | None = asyncio.Semaphore(
                preprocess_workers + 2
            )
        else:
            self._worker_semaphore = None

    async def generator(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Main entry point: preprocess, route, post-process a chat request."""
        if self.debug_perf:
            from .perf_instrumentation import (  # type: ignore[import-not-found, import-untyped]
                enter_generator,
                exit_generator,
            )

            active = enter_generator()
            t_start = time.monotonic()
            logger.info("[perf] sglang generator enter: active_requests=%d", active)

        try:
            if self.preprocess_pool is None:
                async for item in self._generator_inner(request, context=context):
                    yield item
            else:
                async for item in self._generator_inner_pool(request, context=context):
                    yield item
        finally:
            if self.debug_perf:
                active = exit_generator()
                elapsed_ms = (time.monotonic() - t_start) * 1000.0
                logger.info(
                    "[perf] sglang generator exit: total=%.2fms active_requests=%d",
                    elapsed_ms,
                    active,
                )

    async def _generator_inner(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Single-process path: preprocess, dispatch, stream post-process."""
        request_id = random_uuid()

        try:
            if self.debug_perf:
                t0 = time.monotonic()

            pre = preprocess_chat_request(
                request,
                tokenizer=self.tokenizer,
                tool_call_parser_name=self.tool_call_parser_name,
                reasoning_parser_name=self.reasoning_parser_name,
                exclude_tools_when_tool_choice_none=self.exclude_tools_when_tool_choice_none,
                template_force_reasoning=self.template_force_reasoning,
                default_thinking_mode=self.default_thinking_mode,
                structural_tag_mode=self.structural_tag_mode,
                structural_tag_scope=self.structural_tag_scope,
                structural_tag_schema=self.structural_tag_schema,
            )

            if self.debug_perf:
                t1 = time.monotonic()
                logger.info(
                    "[perf] sglang preprocess: %.2fms (request=%s)",
                    (t1 - t0) * 1000.0,
                    request_id,
                )

            tokens = pre.prompt_token_ids

            n = request.get("n", 1)
            if n != 1:
                logger.error("Unsupported n=%d, only n=1 is supported", n)
                raise InvalidArgument(_unsupported_n_message(n))

            dynamo_preproc = _build_dynamo_preproc(
                request,
                tokens,
                request["model"],
                self.eos_token_ids,
                pre.guided_decoding,
                pre.tool_call_parser,
                pre.reasoning_parser,
                require_reasoning=pre.require_reasoning,
                force_reasoning=pre.force_reasoning,
            )
        except PreprocessError as exc:
            raise InvalidArgument(str(exc)) from exc
        except InvalidArgument:
            raise
        except Exception as exc:
            logger.exception("SGLang preprocessing failed for request %s", request_id)
            raise Unknown(f"Preprocessing error: {exc}") from exc

        post = SglangStreamingPostProcessor(
            tokenizer=self.tokenizer,
            tool_call_parser=pre.tool_call_parser,
            reasoning_parser=pre.reasoning_parser,
            history_tool_calls_count=_get_history_tool_calls_count(
                request.get("messages", [])
            ),
            sglang_tools=pre.effective_tools
            if pre.effective_tools is not None
            else convert_tools(request.get("tools")),
            tool_call_parser_name=self.tool_call_parser_name,
            reasoning_parser_name=self.reasoning_parser_name,
            named_zero_arg_tool=pre.named_zero_arg_tool,
            guided_json_is_content=_guided_json_is_content(dynamo_preproc),
            eos_token_ids=self.eos_token_ids,
            stop_strings=_request_stop_strings(
                request, match_visible=pre.reasoning_parser is not None
            ),
            include_stop_str_in_output=request.get("include_stop_str_in_output", False),
            min_tokens=request.get("min_tokens", 0),
            guided_decoding=pre.guided_decoding,
            response_format_guided_active=pre.response_format_guided_active,
            tool_guided_active=pre.tool_guided_active,
            forced_tool_choice=request.get("tool_choice") == "required"
            or isinstance(request.get("tool_choice"), dict),
            logprobs_enabled=(
                (dynamo_preproc.get("output_options") or {}).get("logprobs") is not None
            ),
            return_tokens_as_token_ids=bool(
                (dynamo_preproc.get("output_options") or {}).get(
                    "return_tokens_as_token_ids"
                )
            ),
            prompt_token_ids=pre.prompt_token_ids,
            skip_special_tokens=request.get("skip_special_tokens"),
            stop_token_ids=set(_request_stop_token_ids(request)),
        )

        async for item in self._generate_and_stream(
            request_id,
            request,
            dynamo_preproc,
            tokens,
            post,
            context=context,
            uncounted_prompt_tokens=pre.uncounted_prompt_tokens,
            template_token_ranges=pre.template_token_ranges,
        ):
            yield item

    async def _generator_inner_pool(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Pool path: preprocess in worker, stream in main process."""
        request_id = random_uuid()

        # --- Phase 1: Preprocess (semaphore held) ---
        assert self._worker_semaphore is not None
        assert self.preprocess_pool is not None
        try:
            async with self._worker_semaphore:
                future = self.preprocess_pool.submit(
                    _preprocess_worker,
                    request,
                    request["model"],
                    self.eos_token_ids,
                )
                preproc_result: SglangPreprocessWorkerResult = (
                    await asyncio.wrap_future(future)
                )
        except InvalidArgument:
            raise
        except PreprocessError as exc:
            raise InvalidArgument(str(exc)) from exc
        except Exception as exc:
            logger.exception(
                "SGLang worker preprocessing failed for request %s", request_id
            )
            raise Unknown(f"Worker error: {exc}") from exc

        # --- Phase 2: Recreate parsers in main process (not picklable) ---
        # The worker already decided effective_reasoning_parser_name based on
        # the request's separate_reasoning flag and computed force_reasoning;
        # we mirror those choices to keep pool- and inline-path outputs
        # identical.
        tool_call_parser, reasoning_parser = create_parsers(
            request,
            tool_call_parser_name=self.tool_call_parser_name,
            reasoning_parser_name=preproc_result.effective_reasoning_parser_name,
            sglang_tools=preproc_result.effective_tools,
            force_reasoning=preproc_result.force_reasoning,
            response_format_guided_active=(
                preproc_result.response_format_guided_active
            ),
            guided_decoding=preproc_result.dynamo_preproc["sampling_options"][
                "guided_decoding"
            ],
            tokenizer=self.tokenizer,
        )

        post = SglangStreamingPostProcessor(
            tokenizer=self.tokenizer,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            history_tool_calls_count=_get_history_tool_calls_count(
                request.get("messages", [])
            ),
            sglang_tools=preproc_result.effective_tools
            if preproc_result.effective_tools is not None
            else convert_tools(request.get("tools")),
            tool_call_parser_name=self.tool_call_parser_name,
            reasoning_parser_name=self.reasoning_parser_name,
            named_zero_arg_tool=preproc_result.named_zero_arg_tool,
            guided_json_is_content=_guided_json_is_content(
                preproc_result.dynamo_preproc
            ),
            eos_token_ids=self.eos_token_ids,
            stop_strings=_request_stop_strings(
                request, match_visible=reasoning_parser is not None
            ),
            include_stop_str_in_output=request.get("include_stop_str_in_output", False),
            min_tokens=request.get("min_tokens", 0),
            guided_decoding=preproc_result.dynamo_preproc.get(
                "sampling_options", {}
            ).get("guided_decoding"),
            response_format_guided_active=(
                preproc_result.response_format_guided_active
            ),
            tool_guided_active=preproc_result.tool_guided_active,
            forced_tool_choice=request.get("tool_choice") == "required"
            or isinstance(request.get("tool_choice"), dict),
            logprobs_enabled=bool(
                (preproc_result.dynamo_preproc.get("output_options") or {}).get(
                    "logprobs"
                )
                is not None
            ),
            return_tokens_as_token_ids=bool(
                (preproc_result.dynamo_preproc.get("output_options") or {}).get(
                    "return_tokens_as_token_ids"
                )
            ),
            prompt_token_ids=preproc_result.prompt_token_ids,
            skip_special_tokens=request.get("skip_special_tokens"),
            stop_token_ids=set(_request_stop_token_ids(request)),
        )

        async for item in self._generate_and_stream(
            request_id,
            request,
            preproc_result.dynamo_preproc,
            preproc_result.prompt_token_ids,
            post,
            context=context,
            uncounted_prompt_tokens=preproc_result.uncounted_prompt_tokens,
            template_token_ranges=preproc_result.template_token_ranges,
        ):
            yield item

    async def _generate_and_stream(
        self,
        request_id: str,
        request: dict[str, Any],
        dynamo_preproc: dict[str, Any],
        tokens: list[int],
        post: SglangStreamingPostProcessor,
        context: Any | None = None,
        uncounted_prompt_tokens: int = 0,
        template_token_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Shared streaming logic for both single-process and pool paths."""
        token_count = 0
        post_proc_total_ms = 0.0
        created_ts = int(time.time())
        stream_interval = self.stream_interval
        continuous_usage = _continuous_usage_requested(request)
        dynamo_stream = None
        terminal_items: list[dict[str, Any]] = []

        try:
            if self.kimi_completion_limit is not None:
                remaining = self.kimi_completion_limit - len(tokens)
                stop = dynamo_preproc["stop_conditions"]
                if remaining > 0 and stop.get("max_tokens") is not None:
                    stop["max_tokens"] = min(stop["max_tokens"], remaining)
            dynamo_stream = await self.routed_engine.generate(
                dynamo_preproc, context=context
            )

            # Accumulate tokens for batched detokenization when
            # stream_interval > 1.  Flush every N tokens or on
            # finish_reason.  Use si=1 for the first chunk to minimize
            # TTFT, then switch to the configured interval.
            pending_token_ids: list[int] = []
            pending_log_probs: list[float] | None = None
            pending_top_logprobs: list[list[dict[str, Any]]] | None = None
            pending_usage: dict[str, Any] | None = None
            prefill_cache_write = None
            receipt_sent = False
            first_chunk = True
            input_tokens = len(tokens)
            cumulative_output_tokens = 0
            # Rust postprocessor is bypassed on this path, so emit the multimodal
            # content-part counts here too (else frontend metrics report zero media).
            _mm_counts, _ = extract_mm_urls(request.get("messages", []))
            _mm_counts = _mm_counts or {}
            image_count = len(_mm_counts.get("image_url", []))
            video_count = len(_mm_counts.get("video_url", []))
            audio_count = len(_mm_counts.get("audio_url", []))
            measured_image_tokens: int | None = None
            measured_video_prompt: int | None = None
            last_raw_hit: int | None = None
            last_template_hit: int | None = None

            def template_hit(prompt: Any, raw: Any) -> int | None:
                nonlocal last_raw_hit, last_template_hit
                if (
                    template_token_ranges is None
                    or type(raw) is not int
                    or type(prompt) is not int
                    or not 0 <= raw <= prompt <= 2147483647
                    or prompt + uncounted_prompt_tokens != input_tokens
                ):
                    return None
                if raw != last_raw_hit:
                    last_template_hit = _template_prefix_hits(template_token_ranges, raw)
                    last_raw_hit = raw
                return last_template_hit

            def flush_pending(
                *,
                finish_reason: str | None,
                stop_reason: Any | None,
                stop_terminated: bool,
                engine_data: Any | None,
            ) -> dict[str, Any]:
                nonlocal pending_token_ids
                nonlocal pending_log_probs
                nonlocal pending_top_logprobs
                nonlocal pending_usage
                nonlocal first_chunk
                nonlocal receipt_sent
                nonlocal post_proc_total_ms
                nonlocal token_count

                chunk_token_count = len(pending_token_ids)
                mapped_response: dict[str, Any] = {
                    "token_ids": pending_token_ids,
                    "finish_reason": finish_reason,
                    "stop_reason": stop_reason,
                    "stop_terminated": stop_terminated,
                }
                if pending_log_probs is not None:
                    mapped_response["log_probs"] = pending_log_probs
                if pending_top_logprobs is not None:
                    mapped_response["top_logprobs"] = pending_top_logprobs

                if self.debug_perf:
                    t_pp0 = time.monotonic()

                choice = post.process_output(mapped_response)

                if post.locally_finished and pending_usage is None:
                    reported_prompt = (
                        prefill_cache_write.get("prompt_tokens")
                        if isinstance(prefill_cache_write, dict) else None
                    )
                    if type(reported_prompt) is not int:
                        # A video slot is not its expanded length. Without a
                        # worker measurement, omit usage rather than underbill.
                        reported_prompt = measured_video_prompt if video_count else max(
                            0, input_tokens - uncounted_prompt_tokens
                        )
                    if reported_prompt is not None:
                        pending_usage = {
                            "prompt_tokens": reported_prompt,
                            "completion_tokens": cumulative_output_tokens,
                            "total_tokens": reported_prompt + cumulative_output_tokens,
                        }
                usage_for_metrics = pending_usage

                if self.debug_perf:
                    t_pp1 = time.monotonic()
                    post_proc_total_ms += (t_pp1 - t_pp0) * 1000.0
                    token_count += chunk_token_count

                envelope: dict[str, Any] = {"_dynamo_annotated": True}
                terminal = post.locally_finished or finish_reason is not None
                if choice or (continuous_usage and pending_usage):
                    dynamo_out: dict[str, Any] = {
                        "id": request_id,
                        "choices": [choice] if choice else [],
                        "created": created_ts,
                        "model": request["model"],
                        "object": "chat.completion.chunk",
                    }
                    if (
                        terminal
                        and pending_usage
                        and "completion_tokens_details" not in pending_usage
                    ):
                        reasoning_tokens = post.pop_reasoning_token_count()
                        if reasoning_tokens is not None:
                            pending_usage["completion_tokens_details"] = {
                                "reasoning_tokens": reasoning_tokens
                            }
                    if pending_usage and (terminal or continuous_usage):
                        dynamo_out["usage"] = pending_usage
                        if template_token_ranges is not None:
                            hits = template_hit(
                                pending_usage.get("prompt_tokens"),
                                _cached_tokens_from_usage(pending_usage),
                            )
                            if hits is not None:
                                dynamo_out["prefill_template_cached_tokens"] = hits
                    if prefill_cache_write is not None and (
                        not receipt_sent or terminal or "usage" in dynamo_out
                    ):
                        dynamo_out["prefill_cache_write"] = prefill_cache_write
                        receipt_sent = True
                    response_nvext: dict[str, Any] = {}
                    effective_stop_reason = (
                        stop_reason
                        if stop_reason is not None
                        else post.local_stop_reason
                    )
                    if (
                        effective_stop_reason is not None
                        and nvext_extra_field_requested(request, "stop_reason")
                    ):
                        response_nvext["stop_reason"] = effective_stop_reason
                    if engine_data is not None and nvext_extra_field_requested(
                        request, "engine_data"
                    ):
                        response_nvext["engine_data"] = engine_data
                    if terminal or continuous_usage:
                        cached_tokens_details = _cached_tokens_details_from_engine_data(
                            engine_data
                        )
                        if cached_tokens_details is not None:
                            response_nvext[_INTERNAL_SGLEXT_KEY] = {
                                "cached_tokens_details": cached_tokens_details
                            }
                        if pending_usage is not None and measured_image_tokens is not None:
                            response_nvext.setdefault(_INTERNAL_SGLEXT_KEY, {})[
                                "image_tokens"
                            ] = measured_image_tokens
                    if response_nvext:
                        dynamo_out["nvext"] = response_nvext

                    envelope["data"] = dynamo_out

                metrics: dict[str, Any] = {
                    "input_tokens": input_tokens,
                    "output_tokens": cumulative_output_tokens,
                    "chunk_tokens": chunk_token_count,
                }
                # Include nonzero counts on every frame (text-only carries nothing).
                if image_count:
                    metrics["image_count"] = image_count
                if video_count:
                    metrics["video_count"] = video_count
                    if measured_video_prompt is not None:
                        metrics["input_tokens"] = measured_video_prompt
                    if measured_image_tokens is not None:
                        metrics["image_tokens"] = measured_image_tokens
                if audio_count:
                    metrics["audio_count"] = audio_count
                cached_tokens = _cached_tokens_from_usage(usage_for_metrics)
                if cached_tokens is not None:
                    metrics["cached_tokens"] = cached_tokens
                # Attach metrics to data when available; otherwise use an annotation.
                if data := envelope.get("data"):
                    data["llm_metrics"] = metrics
                else:
                    envelope["event"] = "llm_metrics"
                    envelope["comment"] = [json.dumps(metrics)]

                pending_token_ids = []
                pending_log_probs = None
                pending_top_logprobs = None
                pending_usage = None
                first_chunk = False
                return envelope

            def split_terminal_tool_payload(envelope: dict[str, Any]):
                data = envelope.get("data") or {}
                choices = data.get("choices") or []
                choice = choices[0] if choices else None
                if (
                    choice
                    and choice.get("finish_reason") is not None
                    and choice.get("delta", {}).get("tool_calls")
                ):
                    payload = {
                        key: value
                        for key, value in data.items()
                        if key not in ("usage", "nvext")
                    }
                    if continuous_usage and "usage" in data:
                        payload["usage"] = data["usage"]
                        if "nvext" in data:
                            payload["nvext"] = data["nvext"]
                    payload["choices"] = [{**choice, "finish_reason": None}]
                    terminal = {
                        **data,
                        "choices": [{**choice, "delta": {}, "logprobs": None}],
                    }
                    # The payload owns this segment's token metrics. The empty
                    # finish frame must not count those tokens a second time.
                    terminal.pop("llm_metrics", None)
                    yield {**envelope, "data": payload}
                    yield {"_dynamo_annotated": True, "data": terminal}
                else:
                    yield envelope

            iterator = aiter(dynamo_stream)
            first_read = True
            while True:
                try:
                    dynamo_response = await anext(iterator)
                except StopAsyncIteration:
                    break
                except ValueError as exc:
                    if first_read:
                        message = _public_context_overflow(exc)
                        if message is not None:
                            raise InvalidArgument(message) from exc
                    raise
                first_read = False
                if dynamo_response.is_error():
                    comments = dynamo_response.comments() or []
                    message = "; ".join(comments) or "unknown routed_engine error"
                    _check_media_timeout(message)
                    logger.error(
                        "routed_engine error for request %s: %s",
                        request_id,
                        message,
                    )
                    yield as_error_envelope(make_internal_error(request_id, message))
                    break
                engine_response = dynamo_response.data()

                if engine_response is None:
                    # No data or error fields, means we may have a comment or other kind of event.
                    # Skip for now.
                    continue

                if (
                    not isinstance(engine_response, dict)
                    or "token_ids" not in engine_response
                ):
                    if (
                        isinstance(engine_response, dict)
                        and engine_response.get("status") == "error"
                    ):
                        _check_media_timeout(str(engine_response.get("message", "")))
                    yield as_error_envelope(
                        handle_engine_error(engine_response, request_id, logger)
                    )
                    break

                # PD can send a metadata-only frame before the first token. The
                # HTTP layer needs the receipt on the first emitted data frame,
                # not just on the final usage frame or an opt-in nvext field.
                # The first verified final prefill receipt decides the public
                # P shared by the headers and the final usage: project its
                # prompt_tokens onto the model's public counting contract
                # (Kimi's uncounted generation stub) here, once. Later
                # frames never revise it — a producer that changes the
                # receipt after the first frame is out of contract, not
                # re-projected.
                if prefill_cache_write is None:
                    data = engine_response.get("engine_data")
                    if isinstance(data, dict):
                        prefill_cache_write = _project_receipt_public_prompt_tokens(
                            data.get("kv_cache_write"),
                            uncounted_prompt_tokens,
                        )
                        if template_token_ranges is not None and isinstance(
                            prefill_cache_write, dict
                        ):
                            hits = template_hit(
                                prefill_cache_write.get("prompt_tokens"),
                                prefill_cache_write.get("cached_tokens"),
                            )
                            if hits is not None:
                                prefill_cache_write = {
                                    **prefill_cache_write,
                                    "template_cached_tokens": hits,
                                }
                                # The logical view reuses the same template
                                # ranges but measures against the logical
                                # readable prefix C′ (cache_logical.cached):
                                # a template span inside the physical hit is
                                # only logically visible when it also falls
                                # within C′. Never assume the old physical
                                # T<=C′ proves visibility; the block rides
                                # the same frozen first-frame receipt.
                                logical = prefill_cache_write.get("cache_logical")
                                if (
                                    isinstance(logical, dict)
                                    and logical.get("state") == "applied"
                                    and type(logical.get("cached")) is int
                                ):
                                    prefill_cache_write = {
                                        **prefill_cache_write,
                                        "cache_logical": {
                                            **logical,
                                            "template_cached_tokens": (
                                                _template_prefix_hits(
                                                    template_token_ranges,
                                                    logical["cached"],
                                                )
                                            ),
                                        },
                                    }

                new_ids = engine_response["token_ids"]
                log_probs = engine_response.get("log_probs")
                top_logprobs = engine_response.get("top_logprobs")

                if new_ids and pending_token_ids:
                    pending_logprob_shape = (
                        pending_log_probs is not None,
                        pending_top_logprobs is not None,
                    )
                    chunk_logprob_shape = (
                        log_probs is not None,
                        top_logprobs is not None,
                    )
                    if pending_logprob_shape != chunk_logprob_shape:
                        envelope = flush_pending(
                            finish_reason=None,
                            stop_reason=None,
                            stop_terminated=False,
                            engine_data=None,
                        )
                        if post.locally_finished:
                            terminal_items = list(split_terminal_tool_payload(envelope))
                            break
                        for emitted in split_terminal_tool_payload(envelope):
                            yield emitted

                chunk_tokens = len(new_ids)
                cumulative_output_tokens += chunk_tokens
                raw_finish_reason = engine_response.get("finish_reason")
                finish_reason = _map_finish_reason(raw_finish_reason)
                stop_reason = engine_response.get("stop_reason")
                engine_data = engine_response.get("engine_data")
                if video_count and isinstance(engine_data, dict):
                    count = engine_data.get("image_tokens")
                    if type(count) is int and count >= 0:
                        measured_image_tokens = count
                stop_terminated = raw_finish_reason in {"eos", "stop"}

                if usage := engine_response.get("completion_usage"):
                    pending_usage = _deduct_uncounted_prompt_tokens(
                        usage, uncounted_prompt_tokens
                    )
                    if video_count and type(pending_usage.get("prompt_tokens")) is int:
                        measured_video_prompt = pending_usage["prompt_tokens"]
                pending_token_ids.extend(new_ids)
                if log_probs is not None:
                    if pending_log_probs is None:
                        pending_log_probs = []
                    pending_log_probs.extend(log_probs)
                if top_logprobs is not None:
                    if pending_top_logprobs is None:
                        pending_top_logprobs = []
                    pending_top_logprobs.extend(top_logprobs)

                # Flush on finish or when we've accumulated enough tokens.
                # First chunk flushes immediately (si=1) to minimize TTFT.
                flush_threshold = (
                    1 if first_chunk or post.has_pending_stop_text else stream_interval
                )
                if (
                    finish_reason
                    or len(pending_token_ids) >= flush_threshold
                    or (continuous_usage and pending_usage and not pending_token_ids)
                ):
                    envelope = flush_pending(
                        finish_reason=finish_reason,
                        stop_reason=stop_reason,
                        stop_terminated=stop_terminated,
                        engine_data=engine_data,
                    )
                    if post.locally_finished:
                        terminal_items = list(split_terminal_tool_payload(envelope))
                        break
                    for emitted in split_terminal_tool_payload(envelope):
                        yield emitted

            # Close generation before exposing the local stop's terminal frame.
            # This releases the child stream without cancelling HTTP completion.
            if dynamo_stream is not None:
                close = getattr(dynamo_stream, "aclose", None)
                if close is not None:
                    await close()
                dynamo_stream = None
            for item in terminal_items:
                yield item
        except (HttpError, InvalidArgument, RoutedError):
            raise
        except Exception as e:
            _check_media_timeout(str(e))
            if isinstance(e, Unknown):
                raise
            logger.exception("Error generating response for request %s", request_id)
            raise Unknown(
                f"Error generating response for request {request_id}: {e}"
            ) from e
        finally:
            if dynamo_stream is not None:
                close = getattr(dynamo_stream, "aclose", None)
                if close is not None:
                    await close()
                dynamo_stream = None
            if self.debug_perf and token_count > 0:
                logger.info(
                    "[perf] sglang stream done: request=%s tokens=%d "
                    "post_processor_total=%.2fms (%.3fms/tok)",
                    request_id,
                    token_count,
                    post_proc_total_ms,
                    post_proc_total_ms / token_count,
                )


class SglangEngineFactory:
    def __init__(
        self,
        config: FrontendConfig,
        debug_perf: bool = False,
        tool_call_parser_name: str | None = None,
        reasoning_parser_name: str | None = None,
        chat_template: str | None = None,
    ):
        self.config = config
        self.debug_perf = debug_perf
        self.tool_call_parser_name = tool_call_parser_name
        self.reasoning_parser_name = reasoning_parser_name
        self.chat_template = chat_template

        self.trust_remote_code = config.trust_remote_code
        # Streaming is latency-sensitive by default. Buffering 20 decode tokens here
        # turns a ~15 ms backend decode cadence into ~300 ms client-visible SSE ITL.
        # Operators can still trade latency for fewer frontend writes via the env var.
        self.stream_interval = DEFAULT_SGLANG_STREAM_INTERVAL
        raw_stream_interval = os.getenv("DYN_SGLANG_STREAM_INTERVAL")
        if raw_stream_interval:
            try:
                self.stream_interval = max(1, int(raw_stream_interval))
            except ValueError:
                logger.warning(
                    "Invalid DYN_SGLANG_STREAM_INTERVAL=%r, using default=%d",
                    raw_stream_interval,
                    self.stream_interval,
                )

    async def chat_engine_factory(
        self,
        instance_id: ModelCardInstanceId,
        mdc: ModelDeploymentCard,
        routed_engine: RoutedEngine,
    ) -> PythonAsyncEngine:
        """Called by Rust when a model is discovered."""
        model_type = mdc.model_type()
        if not model_type.supports_chat():
            raise RuntimeError(
                f"model type {model_type} is not supported by this factory"
            )
        loop = asyncio.get_running_loop()

        local_dir = mdc.local_dir()
        if not os.path.isdir(local_dir):
            raise RuntimeError(
                f"MDC local_dir {local_dir!r} not populated for model {mdc.name()!r}; "
                f"download_config must run before the engine factory."
            )

        logger.info("Loading SGLang tokenizer from %s", local_dir)
        tokenizer = _load_tokenizer(local_dir, self.trust_remote_code)
        chat_template = _load_chat_template(self.chat_template)
        if chat_template is not None:
            logger.info("Using custom chat template override")
            tokenizer.chat_template = chat_template

        if mdc.name() in self.config.glm_history_arguments_models:
            from .glm_history import adapt_glm_history_template

            chat_template = adapt_glm_history_template(tokenizer.chat_template)
            tokenizer.chat_template = chat_template
            logger.info("Enabled GLM history arguments compatibility for %s", mdc.name())

        eos_token_ids = _resolve_model_eos_token_ids(
            tokenizer=tokenizer,
            source_path=local_dir,
            trust_remote_code=self.trust_remote_code,
        )

        # Static reasoning-template scan (mirrors sglang's template_manager).
        # Shared with worker-pool processes via initargs so they compute the
        # same per-request force_reasoning flag as the main process.
        template_force_reasoning = detect_force_reasoning_from_template(
            getattr(tokenizer, "chat_template", None)
        )

        tool_call_parser_name = (
            self.tool_call_parser_name
            or _runtime_config_parser_name(mdc, "tool_call_parser")
        )
        reasoning_parser_name = (
            self.reasoning_parser_name
            or _runtime_config_parser_name(mdc, "reasoning_parser")
            or _infer_reasoning_parser_name(
                local_dir, getattr(tokenizer, "chat_template", None)
            )
        )
        default_thinking_mode = runtime_default_thinking_mode(mdc.runtime_config())
        (
            structural_tag_mode,
            structural_tag_scope,
            structural_tag_schema,
        ) = runtime_structural_tag_options(mdc.runtime_config())

        if tool_call_parser_name:
            logger.info("SGLang tool call parser: %s", tool_call_parser_name)
        if reasoning_parser_name:
            logger.info("SGLang reasoning parser: %s", reasoning_parser_name)
        if default_thinking_mode:
            logger.info("SGLang default thinking mode: %s", default_thinking_mode)

        preprocess_pool = None
        preprocess_workers = self.config.preprocess_workers
        if preprocess_workers > 0:
            logger.info(
                "Creating SGLang preprocess worker pool with %d workers for %s",
                preprocess_workers,
                local_dir,
            )
            preprocess_pool = ProcessPoolExecutor(
                max_workers=preprocess_workers,
                initializer=_init_worker,
                initargs=(
                    local_dir,
                    tool_call_parser_name,
                    reasoning_parser_name,
                    self.config.exclude_tools_when_tool_choice_none,
                    self.trust_remote_code,
                    template_force_reasoning,
                    chat_template,
                    default_thinking_mode,
                    structural_tag_mode,
                    structural_tag_scope,
                    structural_tag_schema,
                ),
            )
            futures = [
                preprocess_pool.submit(worker_warmup) for _ in range(preprocess_workers)
            ]
            done, not_done = _futures_wait(futures, timeout=120)
            if not_done:
                for f in not_done:
                    f.cancel()
                preprocess_pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(
                    "Timed out waiting for SGLang preprocess worker pool warmup"
                )
            try:
                for f in done:
                    f.result()
            except Exception:
                preprocess_pool.shutdown(wait=False, cancel_futures=True)
                raise
            logger.info(
                "SGLang preprocess worker pool ready (%d workers)", preprocess_workers
            )

        logger.info("SGLang processor stream_interval=%d", self.stream_interval)

        kimi_completion_limit = None
        if re.fullmatch(
            r"kimi[-_]?k3[._-]?1(?:[-_]?pro)?", mdc.name().rsplit("/", 1)[-1], re.I
        ):
            runtime = mdc.runtime_config()
            runtime = runtime if isinstance(runtime, dict) else {}
            data = runtime.get("runtime_data")
            budget = data.get("token_budget") if isinstance(data, dict) else None
            limit = budget.get("combined_limit") if isinstance(budget, dict) else None
            if limit is None:
                limit = runtime.get("context_length")
            if type(limit) is int and limit > 0:
                kimi_completion_limit = limit
        gen = SglangProcessor(
            tokenizer,
            routed_engine,
            tool_call_parser_name,
            reasoning_parser_name,
            eos_token_ids,
            debug_perf=self.debug_perf,
            kimi_completion_limit=kimi_completion_limit,
            preprocess_pool=preprocess_pool,
            preprocess_workers=preprocess_workers,
            stream_interval=self.stream_interval,
            default_thinking_mode=default_thinking_mode,
            structural_tag_mode=structural_tag_mode,
            structural_tag_scope=structural_tag_scope,
            structural_tag_schema=structural_tag_schema,
        )
        gen.exclude_tools_when_tool_choice_none = (
            self.config.exclude_tools_when_tool_choice_none
        )

        return PythonAsyncEngine(gen.generator, loop)
