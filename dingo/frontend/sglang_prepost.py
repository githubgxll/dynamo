#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import inspect
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, TypeAlias

from dynamo.llm.exceptions import InvalidArgument
from jinja2.exceptions import TemplateError
from sglang.srt.entrypoints.openai.kimi_k3_wire import GENERATION_STUB_TOKENS
from sglang.srt.entrypoints.openai.protocol import Function as SglangFunction
from sglang.srt.entrypoints.openai.protocol import Tool as SglangTool
from sglang.srt.entrypoints.openai.protocol import ToolChoice as SglangToolChoice
from sglang.srt.entrypoints.openai.protocol import (
    ToolChoiceFuncName as SglangToolChoiceFuncName,
)
from sglang.srt.environ import ToolStrictLevel, envs
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.kimi_schema_canonical import (
    KimiSchemaCanonicalError,
    validate_kimi_tool_schema,
)
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from sglang.srt.function_call.utils import get_json_schema_constraint
from sglang.srt.parser.jinja_template_utils import (
    detect_jinja_template_content_format,
    process_content_for_template_format,
)
from sglang.srt.parser.reasoning_parser import GptOssDetector, ReasoningParser

from dingo.common.utils.engine_response import trailing_stop_prefix_len
from dingo.common.utils.guided_json import admits_only_empty_object

from .kimi_k3 import (
    KIMI_K3_LEVEL_BY_TIER,
    KIMI_K31_LEVEL_BY_TIER,
    kimi_k3_template_kwargs,
    normalize_kimi_k3_request,
)
from .structural_tag_policy import (
    ToolChoiceKind,
    effective_tool_strict,
    should_attempt_structural_tag,
)
from .kimi_k31_partial_guidance import partial_guidance
from .kimi_tool_guidance import (
    check_argument_fragment,
    harden_forced_tool_tag,
    validate_tool_arguments,
)
from .kimi_k3_provenance import (
    KIMI_K3_VIDEO_SLOT,
    render_kimi_k3_prompt_with_provenance,
    render_kimi_k31_partial_prompt,
)
from .thinking import apply_default_thinking_mode_to_template_kwargs
from .utils import (
    PreprocessError,
    extract_mm_urls,
    legacy_guided_decoding,
    random_call_id,
)

logger = logging.getLogger(__name__)

# Union of parser types used for tool call detection.
# - FunctionCallParser: model-specific format detection (tool_choice="auto")
# - JsonArrayParser: direct JSON array parsing under constrained decoding
#   (tool_choice="required" or named function)
ToolCallParserType: TypeAlias = FunctionCallParser | JsonArrayParser


def _trailing_stop_prefix_len(text: str, stop_strings: set[str]) -> int:
    if not text or not stop_strings:
        return 0
    max_len = min(len(text), max(len(stop) for stop in stop_strings))
    for suffix_len in range(max_len, 0, -1):
        suffix = text[-suffix_len:]
        if any(stop.startswith(suffix) for stop in stop_strings):
            return suffix_len
    return 0


@dataclass
class SglangPreprocessResult:
    """Result of SGLang preprocessing."""

    prompt_token_ids: list[int]
    tool_call_parser: ToolCallParserType | None
    reasoning_parser: ReasoningParser | None
    guided_decoding: dict[str, Any] | None
    request: dict[str, Any]
    force_reasoning: bool = False
    response_format_guided_active: bool = False
    tool_guided_active: bool = False
    require_reasoning: bool = False
    named_zero_arg_tool: str | None = None
    effective_tools: list[SglangTool] | None = None
    uncounted_prompt_tokens: int = 0
    # Half-open [start, end) ranges into prompt_token_ids covering the
    # server-template tokens (Kimi K3/K3.1 only). ``None`` = not measured;
    # consumers must treat it as "missing", never zero.
    template_token_ranges: tuple[tuple[int, int], ...] | None = None

# --- force_reasoning detection (mirrors sglang's template_manager) -------
#
# sglang's template_manager sets ``_force_reasoning`` once at startup by
# scanning the chat template for ``<|im_start|>assistant\n<think>\n``
# (the qwen3 pattern). We broaden that to also catch GLM-4.5/5 templates
# which open a thinking block right before the generation prompt.
#
# A static, per-server boolean is plenty: per-request decoding of prompt
# tails adds latency on the hot path with nothing to show for it. The
# per-request reasoning knobs live downstream, matching sglang's API.
_FORCE_REASONING_PATTERNS = (
    # qwen3-family: <|im_start|>assistant\n<think>\n
    re.compile(r"<\|im_start\|>assistant\\n<think>\\n"),
    # GLM-4.5/5 and similar: <|assistant|> followed by an opening <think>
    # within the generation-prompt block. The template often has Jinja
    # expressions (including a '</think>' literal) between the two, so we
    # match the opening tag literally -- '<think>' never matches
    # '</think>' because the '/' breaks the literal prefix.
    re.compile(r"<\|assistant\|>[\s\S]{0,400}?<think>"),
    # generic fallback for non-delimiter-style templates
    re.compile(r"\bassistant\b[\s\S]{0,200}?<think>"),
)


def detect_force_reasoning_from_template(chat_template: str | None) -> bool:
    """Return True if the chat template auto-opens a reasoning block.

    Intended to be called once at processor startup with
    ``tokenizer.chat_template`` and cached on the processor.
    """
    if not chat_template or not isinstance(chat_template, str):
        return False
    for pat in _FORCE_REASONING_PATTERNS:
        if pat.search(chat_template):
            return True
    return False


# Reasoning parsers that default to "thinking on" unless the client
# explicitly opts out via chat_template_kwargs. Mirrors sglang's
# serving_chat._get_reasoning_from_request table.
_THINKING_BY_DEFAULT = {
    "qwen3",
    "glm45",
    "nemotron_3",
    "interns1",
    "kimi_k2",
    "kimi_k3",
}
_THINKING_OPT_IN = {"deepseek-v3", "deepseek-v4", "gemma4"}

_SGLANG_PARSER_NAME_ALIASES = {
    # Dynamo's Rust parser registry accepts these MiniMax-M3 aliases. SGLang
    # builds that include MiniMax-M3 expose the parser as "minimax-m3".
    "minimax_m3": "minimax-m3",
    "minimax_m3_nom": "minimax-m3",
    "minimax-m3-nom": "minimax-m3",
    "kimi-k3": "kimi_k3",
    "gemma-4": "gemma4",
}

_KIMI_K3_THINK_OPEN = "<|open|>think<|sep|>"
_KIMI_K3_THINK_CLOSE = "<|close|>think<|sep|>"
_KIMI_K3_THINK_CLOSE_WITHOUT_SEP = "<|close|>think"
_KIMI_K3_RESPONSE_OPEN = "<|open|>response<|sep|>"
_KIMI_K3_RESPONSE_CLOSE = "<|close|>response<|sep|>"
_KIMI_K3_MESSAGE_CLOSE = "<|close|>message<|sep|>"
_KIMI_K3_CONTROL_MARKERS = (
    _KIMI_K3_THINK_OPEN,
    _KIMI_K3_THINK_CLOSE,
    _KIMI_K3_RESPONSE_OPEN,
    _KIMI_K3_RESPONSE_CLOSE,
    _KIMI_K3_MESSAGE_CLOSE,
    _KIMI_K3_THINK_CLOSE_WITHOUT_SEP,
)


def _strip_kimi_k3_control_markers(text: str | None) -> str:
    """Remove Kimi-K3 XTML markers that escaped the upstream parser."""
    if not text:
        return ""
    for marker in _KIMI_K3_CONTROL_MARKERS:
        text = text.replace(marker, "")
    return text


def _recover_kimi_k3_response(text: str) -> str:
    """Recover a response body misclassified as reasoning by malformed XTML.

    Kimi-K3 occasionally omits ``<|sep|>`` after the think close marker. The
    SGLang detector then keeps the following response in reasoning until EOS.
    Only recover when a response boundary is still present; a bare marker-only
    completion is intentionally left empty instead of exposing protocol noise.
    """
    think_close_idx = text.find(_KIMI_K3_THINK_CLOSE_WITHOUT_SEP)
    if think_close_idx == -1:
        return ""

    tail = text[think_close_idx + len(_KIMI_K3_THINK_CLOSE_WITHOUT_SEP) :]
    if tail.startswith("<|sep|>"):
        tail = tail[len("<|sep|>") :]

    response_open_idx = tail.find(_KIMI_K3_RESPONSE_OPEN)
    response_close_idx = tail.find(_KIMI_K3_RESPONSE_CLOSE)
    if response_open_idx != -1:
        tail = tail[response_open_idx + len(_KIMI_K3_RESPONSE_OPEN) :]
        response_close_idx = tail.find(_KIMI_K3_RESPONSE_CLOSE)
    elif response_close_idx == -1:
        return ""

    if response_close_idx != -1:
        tail = tail[:response_close_idx]
    return _strip_kimi_k3_control_markers(tail).strip()


def _normalize_sglang_parser_name(parser_name: str | None) -> str | None:
    if not parser_name:
        return parser_name
    return _SGLANG_PARSER_NAME_ALIASES.get(parser_name, parser_name)


def resolve_request_force_reasoning(
    request: dict[str, Any],
    reasoning_parser_name: str | None,
    template_default: bool,
) -> bool:
    """Resolve the effective force_reasoning flag for a single request.

    Mirrors sglang.srt.entrypoints.openai.serving_chat._get_reasoning_from_request
    combined with template_manager.force_reasoning:

      * opt-out families (``glm45``/``qwen3``/``kimi_k2``/``kimi_k3``/...): on by
        default, ``chat_template_kwargs.enable_thinking=False`` (or
        ``thinking=False`` for Kimi) disables it.
      * MiniMax-M3 defaults to adaptive, but SGLang still enables the
        reasoning parser unless ``chat_template_kwargs.thinking_mode`` is
        explicitly ``"disabled"``.
      * Mistral is enabled only when ``reasoning_effort`` is present and not
        ``"none"``.
      * opt-in families (``deepseek-v3``/``gemma4``): off by default,
        enabled by ``chat_template_kwargs.{thinking,enable_thinking}=True``.
      * anything else: follow the statically-detected template default.
    """
    reasoning_parser_name = _normalize_sglang_parser_name(reasoning_parser_name)
    if not reasoning_parser_name:
        return False

    # SGLang forces Harmony reasoning regardless of the template's <think> tags.
    if reasoning_parser_name == "gpt-oss":
        return True

    kwargs = (
        request.get("chat_template_kwargs") or request.get("chat_template_args") or {}
    )

    if reasoning_parser_name == "minimax-m3":
        return kwargs.get("thinking_mode") != "disabled"

    if reasoning_parser_name == "mistral":
        reasoning_effort = request.get("reasoning_effort")
        if reasoning_effort is None:
            reasoning_effort = kwargs.get("reasoning_effort")
        return reasoning_effort is not None and reasoning_effort != "none"

    if reasoning_parser_name in _THINKING_BY_DEFAULT:
        flag_key = (
            "thinking"
            if reasoning_parser_name in {"kimi_k2", "kimi_k3"}
            else "enable_thinking"
        )
        return kwargs.get(flag_key) is not False

    if reasoning_parser_name in _THINKING_OPT_IN:
        flag_key = (
            "thinking"
            if reasoning_parser_name in {"deepseek-v3", "deepseek-v4"}
            else "enable_thinking"
        )
        return kwargs.get(flag_key) is True

    return template_default


def _client_wants_separate_reasoning(request: dict[str, Any]) -> bool:
    """Honor the client's ``separate_reasoning`` flag (default True).

    Matches sglang's ChatCompletionRequest.separate_reasoning: a client
    sending ``separate_reasoning=False`` asks for thinking text to land in
    ``delta.content`` instead of ``delta.reasoning_content``. We implement
    that by skipping reasoning-parser creation entirely for the request.
    """
    value = request.get("separate_reasoning", True)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() not in ("0", "false", "no", "off")
    return bool(value)


def convert_tools(
    tools: list[dict[str, Any]] | None,
    *,
    structural_tag_schema: str | None = None,
) -> list[SglangTool] | None:
    """Convert OpenAI tool dicts to SGLang Tool objects.

    ``structural_tag_schema`` is set only for the guidance copy. Prompt and
    parser copies retain SGLang's existing omitted-strict representation.
    """
    if not tools:
        return None

    # GLM47 uses xgrammar's native structural-tag path when available. That
    # path returns before FunctionCallParser's legacy level-2 schema upgrade,
    # so a global PARAMETER setting would otherwise enable the tag while still
    # leaving non-strict tools with a permissive ``json_schema: true`` body.
    # Promote each copied tool here so both native and legacy paths receive the
    # parameter schema. The caller-owned request remains unchanged.
    force_parameter_strict = (
        envs.SGLANG_TOOL_STRICT_LEVEL.get() >= ToolStrictLevel.PARAMETER
    )

    sglang_tools: list[SglangTool] = []
    for tool in tools:
        func = tool.get("function", {})
        strict = func.get("strict", False)
        if structural_tag_schema is not None:
            strict = effective_tool_strict(func.get("strict"), structural_tag_schema)
        elif force_parameter_strict:
            strict = True
        sglang_tools.append(
            SglangTool(
                type=tool.get("type", "function"),
                function=SglangFunction(
                    name=func.get("name", ""),
                    description=func.get("description"),
                    parameters=func.get("parameters"),
                    strict=strict,
                ),
            )
        )
    return sglang_tools


def _materialize_messages(
    messages: list[Any], *, parse_tool_arguments: bool = True
) -> list[dict[str, Any]]:
    """Convert message objects to plain dicts for apply_chat_template.

    Returns deep-copied dicts so subsequent in-place normalization (e.g.
    _normalize_assistant_tool_call_arguments) does not leak back into
    the caller-owned request object.
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if hasattr(msg, "model_dump"):
            # model_dump() already returns a fresh dict tree.
            normalized.append(msg.model_dump(exclude_none=False))
        elif isinstance(msg, dict):
            normalized.append(copy.deepcopy(msg))
        else:
            normalized.append(copy.deepcopy(dict(msg)))
    if parse_tool_arguments:
        _normalize_assistant_tool_call_arguments(normalized)
    return normalized


def _normalize_assistant_tool_call_arguments(messages: list[dict[str, Any]]) -> None:
    """Parse assistant tool_call ``arguments`` from JSON string to dict in place.

    Some chat templates call ``arguments | items`` on assistant tool_calls,
    which requires ``arguments`` to be a mapping rather than the JSON string
    carried by the OpenAI wire format.  Mirror SGLang native's behaviour
    (``serving_chat.py``) so multi-turn conversations containing prior tool
    calls render correctly.

    Malformed JSON is left untouched. HTTP admission rejects it by default;
    explicitly enabled GLM deployments render it verbatim as historical text.
    Never repair or silently replace it with an empty object.
    """
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if not isinstance(args, str) or not args:
                continue
            try:
                fn["arguments"] = json.loads(args)
            except (json.JSONDecodeError, ValueError, TypeError):
                continue


def create_parsers(
    request: dict[str, Any],
    *,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    sglang_tools: list[SglangTool] | None = None,
    force_reasoning: bool = False,
    response_format_guided_active: bool = False,
    guided_decoding: dict[str, Any] | None = None,
    tokenizer: Any | None = None,
) -> tuple[ToolCallParserType | None, ReasoningParser | None]:
    """Create tool call and reasoning parsers for a request.

    Shared by both the single-process preprocessing path and the pool path
    (which must recreate non-picklable parsers in the main process).

    If ``sglang_tools`` is provided, reuses them; otherwise converts from
    the request's ``tools`` field.

    Required and named choices use the model-specific :class:`FunctionCallParser`
    when the effective guidance is a structural tag. Their JSON fallback keeps
    :class:`JsonArrayParser`. Automatic choices use :class:`FunctionCallParser`.
    """
    if sglang_tools is None:
        sglang_tools = convert_tools(request.get("tools"))
    tool_choice = request.get("tool_choice", "auto")

    tool_call_parser: ToolCallParserType | None = None
    if not response_format_guided_active and sglang_tools and tool_choice != "none":
        if (tool_choice == "required" or _is_named_tool_choice(tool_choice)) and not (
            guided_decoding is not None and "structural_tag" in guided_decoding
        ):
            tool_call_parser = JsonArrayParser()
        elif tool_call_parser_name:
            tool_call_parser_name = _normalize_sglang_parser_name(tool_call_parser_name)
            tool_call_parser = FunctionCallParser(
                tools=sglang_tools,
                tool_call_parser=tool_call_parser_name,
                **_parser_tokenizer_kwargs(FunctionCallParser, tokenizer),
            )

    reasoning_parser = None
    guided_decoding_active = not response_format_guided_active and (
        tool_choice == "required" or _is_named_tool_choice(tool_choice)
    )
    if reasoning_parser_name and (not guided_decoding_active or force_reasoning):
        reasoning_parser_name = _normalize_sglang_parser_name(reasoning_parser_name)
        reasoning_parser = ReasoningParser(
            model_type=reasoning_parser_name,
            stream_reasoning=True,
            force_reasoning=force_reasoning,
            **_parser_tokenizer_kwargs(ReasoningParser, tokenizer),
        )

    return tool_call_parser, reasoning_parser


def _is_named_tool_choice(tool_choice: Any) -> bool:
    return (
        isinstance(tool_choice, dict)
        and tool_choice.get("type") == "function"
        and isinstance(tool_choice.get("function"), dict)
        and bool(tool_choice["function"].get("name"))
    )


def _effective_guidance_requires_reasoning(
    *,
    force_reasoning: bool,
    reasoning_parser_name: str | None,
    response_format_guided_active: bool,
    tool_guided_active: bool,
) -> bool:
    """Return whether SGLang must reason before applying a grammar.

    This mirrors the current Rust preprocessor semantics without replacing its
    newer structured-response logic.  Tool-call grammars support the gate for
    every configured reasoning parser.  GPT-OSS/Harmony is excluded only for
    response-format grammars because SGLang currently produces malformed
    Harmony output for that combination.
    """
    if not force_reasoning or reasoning_parser_name is None:
        return False

    normalized_parser_name = (
        _normalize_sglang_parser_name(reasoning_parser_name) or reasoning_parser_name
    )
    response_format_requires_reasoning = (
        response_format_guided_active
        and normalized_parser_name.replace("-", "_") != "gpt_oss"
    )
    return tool_guided_active or response_format_requires_reasoning


def _guided_json_start_chars(
    guided_decoding: dict[str, Any] | None,
    *,
    response_format_guided_active: bool,
    tool_guided_active: bool,
) -> frozenset[str]:
    """Return unambiguous JSON root characters for guided output.

    The set is used only to distinguish a bare JSON response from a reasoning
    opener.  Object and array roots are safe to release as soon as they diverge
    from the parser's opener; primitive JSON roots remain on the normal parser
    path because they overlap too easily with natural-language reasoning.
    """
    if not isinstance(guided_decoding, dict):
        return frozenset()

    if response_format_guided_active:
        schema = guided_decoding.get("json")
        if not isinstance(schema, dict):
            return frozenset()
        schema_type = schema.get("type")
        schema_types = (
            {schema_type}
            if isinstance(schema_type, str)
            else {item for item in schema_type if isinstance(item, str)}
            if isinstance(schema_type, list)
            else set()
        )
        starts: set[str] = set()
        if "object" in schema_types:
            starts.add("{")
        if "array" in schema_types:
            starts.add("[")
        return frozenset(starts)

    if tool_guided_active and "json" in guided_decoding:
        # SGLang's required/named tool constraints use a JSON array root.
        return frozenset({"["})

    return frozenset()


def named_closed_zero_arg_tool(request: dict[str, Any]) -> str | None:
    """Return the named tool when its only valid argument value is ``{}``."""
    tool_choice = request.get("tool_choice", "auto")
    if not _is_named_tool_choice(tool_choice):
        return None
    chosen_name = tool_choice["function"]["name"]
    for tool in convert_tools(request.get("tools")) or []:
        if tool.function.name == chosen_name and admits_only_empty_object(
            tool.function.parameters
        ):
            return chosen_name
    return None


def _guided_output_requires_reasoning(
    request: dict[str, Any],
    force_reasoning: bool,
    reasoning_parser_name: str | None = None,
    guided_decoding: dict[str, Any] | None = None,
) -> bool:
    """Return whether SGLang should reason before guided output."""
    if not force_reasoning:
        return False

    tool_choice = request.get("tool_choice", "auto")
    if tool_choice == "required" or _is_named_tool_choice(tool_choice):
        return True

    # Explicit legacy constraints take precedence over response_format.
    if legacy_guided_decoding(request):
        return False

    response_format = request.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") != "text":
        return reasoning_parser_name != "gpt-oss"

    # An auto tool-call grammar forbids the end-of-thinking marker, so it must
    # also wait for thinking to finish.
    return guided_decoding is not None and "structural_tag" in guided_decoding


def _normalize_deepseek_v4_hint(value: Any) -> str:
    return str(value or "").lower().replace("-", "").replace("_", "")


def _should_use_deepseek_v4_encoding(
    request: dict[str, Any],
    *,
    tokenizer,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
) -> bool:
    if getattr(tokenizer, "chat_template", None) is not None:
        return False

    return any(
        "deepseekv4" in _normalize_deepseek_v4_hint(value)
        for value in (
            request.get("model"),
            tool_call_parser_name,
            reasoning_parser_name,
        )
    )


def _normalize_kimi_k3_hint(value: Any) -> str:
    return str(value or "").lower().replace("-", "_")


def _is_kimi_k3_request(
    request: dict[str, Any],
    *,
    tokenizer: Any,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
) -> bool:
    return any(
        "kimi_k3" in _normalize_kimi_k3_hint(value)
        for value in (
            request.get("model"),
            tool_call_parser_name,
            reasoning_parser_name,
            getattr(tokenizer, "name_or_path", None),
        )
    )


def _kimi_k3_media_template_view(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build the ordered template view of a Kimi-K3(.1) conversation.

    The K3(.1) checkpoint renders every media part -- image or video -- as
    one ``image_url`` part, consuming one entry of the checkpoint's
    ``image_prompts`` list in message/part order: images take the
    ``<|media_pad|>`` slot, videos the ``<|media_content|>`` slot (mirrors
    sglang's ``serving_kimi_k3._prepare_messages``). The original messages
    stay untouched: the worker's ``multi_modal_data`` channel
    (``extract_mm_urls()`` over the request) keeps reading the raw
    ``video_url``/``image_url`` URLs, so slot order and media modality stay
    in sync only because both views walk the same parts in the same order.

    Only messages containing a video part are copied (message dict and its
    content list; all other parts and every other message are reused as
    is); image-only and text-only conversations return the input unchanged
    with an empty slot list.
    """
    template_messages: list[dict[str, Any]] = messages
    image_prompts: list[str] = []
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = None
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type == "image_url":
                image_prompts.append("<|media_pad|>")
            elif part_type == "video_url":
                if parts is None:
                    parts = list(content)
                parts[part_index] = {
                    "type": "image_url",
                    "image_url": {"url": ""},
                }
                image_prompts.append(KIMI_K3_VIDEO_SLOT)
        if parts is not None:
            if template_messages is messages:
                template_messages = list(messages)
            template_messages[message_index] = {**message, "content": parts}
    return template_messages, image_prompts


def _reject_kimi_k3_reserved_image_placeholder(
    messages: list[dict[str, Any]],
) -> None:
    for msg in messages:
        content = msg.get("content")
        parts = (
            content
            if isinstance(content, list)
            else [{"type": "text", "text": content}]
        )
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") not in ("text", "input_text"):
                continue
            text = part.get("text")
            if isinstance(text, str) and "<|kimi_image_placeholder|>" in text:
                raise ValueError(
                    "<|kimi_image_placeholder|> is reserved for Kimi-K3 image input"
                )


def _validate_kimi_k31_partial_tail(messages: list[dict[str, Any]]) -> None:
    """User-facing validation of the partial continuation tail (AGDC2-104).

    ``kimi_k3_partial_content`` already decided this is a K3.1 body
    continuation (final assistant, exact-boolean ``partial: true``). Here the
    shapes the checkpoint's open-boundary renderer cannot serve become
    explicit 400s instead of a later internal error: a content-parts array on
    the continued message, tool calls in the continued message, or a
    non-boolean ``partial`` value on any message. History messages keep their
    existing protocol validation; nothing else is rewritten.
    """
    for index, message in enumerate(messages):
        partial = message.get("partial") if isinstance(message, dict) else None
        if partial is not None and not isinstance(partial, bool):
            raise PreprocessError(
                f"messages[{index}]: 'partial' must be a JSON boolean, got "
                f"{type(partial).__name__}"
            )
    last = messages[-1]
    content = last.get("content")
    if content is not None and not isinstance(content, str):
        raise PreprocessError(
            "messages[-1]: a partial assistant message supports string "
            "content only"
        )
    if last.get("tool_calls"):
        raise PreprocessError(
            "messages[-1]: a partial assistant message cannot carry tool_calls"
        )



def _filter_template_tools(
    request: dict[str, Any],
    *,
    sglang_tools: list[SglangTool] | None,
    exclude_tools_when_tool_choice_none: bool,
) -> list[dict[str, Any]] | None:
    if not sglang_tools:
        return None

    tool_choice = request.get("tool_choice", "auto")
    if exclude_tools_when_tool_choice_none and tool_choice == "none":
        return None

    if _is_named_tool_choice(tool_choice):
        chosen_name = tool_choice["function"]["name"]
        return [
            tool.model_dump()
            for tool in sglang_tools
            if tool.function.name == chosen_name
        ]

    return [tool.model_dump() for tool in sglang_tools]


def _flatten_message_content(content: Any) -> Any:
    """Flatten an OpenAI content-parts array to a plain string for the DSv4 encoder.

    SGLang's DeepSeek-V4 encoder (``encoding_dsv4.encode_messages``) consumes
    string content; SGLang's own OpenAI server flattens parts-list content before
    calling it (``serving_chat._process_messages`` runs the ``"string"`` content
    format over each message). Dynamo invokes ``encode_messages`` directly, so it
    must do the same flattening or the standard structured form
    ``[{"type": "text", "text": "..."}]`` crashes the encoder with
    ``TypeError: sequence item 0: expected str instance, list found``.

    Replicate SGLang's ``"string"``-format behaviour for byte-parity with native
    SGLang serving: join the text parts with a single space and drop non-text
    parts (DSv4 is text-only). Non-list content (``str``/``None``) is returned
    unchanged.
    """
    if not isinstance(content, list):
        return content
    text_parts = [
        part["text"]
        for part in content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    ]
    return " ".join(text_parts)


def _with_thinking_template_kwargs(
    request: dict[str, Any],
    default_thinking_mode: str | None = None,
) -> dict[str, Any]:
    request = copy.copy(request)
    chat_template_kwargs = dict(
        request.get("chat_template_kwargs") or request.get("chat_template_args") or {}
    )

    # Rust normalization already resolved every thinking control into these
    # kwargs, so nothing here decides one; the deployment default below only
    # applies when the request set none.
    reasoning_effort = request.get("reasoning_effort")
    if reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort

    chat_template_kwargs = apply_default_thinking_mode_to_template_kwargs(
        chat_template_kwargs,
        default_thinking_mode,
        request_has_root_thinking=request.get("thinking") is not None,
    )

    if chat_template_kwargs:
        request["chat_template_kwargs"] = chat_template_kwargs
    return request


def _render_deepseek_v4_prompt_token_ids(
    request: dict[str, Any],
    *,
    messages: list[dict[str, Any]],
    tokenizer,
    template_tools: list[dict[str, Any]] | None,
) -> list[int]:
    """Render DeepSeek-V4 prompt token ids via SGLang's ``encoding_dsv4``.

    DeepSeek-V4 ships no HF ``chat_template``; SGLang builds the prompt with
    ``encode_messages`` instead. Flatten each message's content to plain text,
    re-serialize tool_call ``arguments`` to the JSON string the V4 encoder
    expects, attach the tool schemas to the system message, then tokenize the
    rendered prompt.
    """
    try:
        from sglang.srt.entrypoints.openai.encoding_dsv4 import encode_messages
    except ImportError as exc:
        raise ValueError(
            "DeepSeek-V4 preprocessing requires SGLang's "
            "sglang.srt.entrypoints.openai.encoding_dsv4 encoder. "
            "Install an SGLang build that includes the DeepSeek-V4 integration."
        ) from exc

    encoding_messages = copy.deepcopy(messages)
    for msg in encoding_messages:
        content = msg.get("content")
        if content is None:
            msg["content"] = ""
        else:
            msg["content"] = _flatten_message_content(content)

        # encoding_dsv4.encode_arguments_to_dsml expects tool_call.arguments as
        # the OpenAI-wire JSON *string* (it json.loads() internally).
        # _normalize_assistant_tool_call_arguments parses arguments to a dict for
        # Jinja chat templates, but a dict reaching this V4 encoder trips its
        # json.loads() fallback into a single name="arguments" parameter wrapping
        # the whole object — which the model then imitates, emitting a spurious
        # nested {"arguments": {...}} on its next call. SGLang native keeps this
        # path string-typed (serving_chat.py only dict-parses for the Jinja
        # branch); mirror that by re-serializing here.
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), (dict, list)):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)

    if template_tools:
        if not encoding_messages or encoding_messages[0].get("role") != "system":
            encoding_messages.insert(0, {"role": "system", "content": ""})
        encoding_messages[0]["tools"] = template_tools

    chat_template_kwargs = dict(
        request.get("chat_template_kwargs") or request.get("chat_template_args") or {}
    )
    thinking_mode = "thinking" if chat_template_kwargs.get("thinking") else "chat"
    reasoning_effort = (
        request.get("reasoning_effort")
        or chat_template_kwargs.get("reasoning_effort")
        or None
    )
    if reasoning_effort not in ("max", "high", None):
        reasoning_effort = None

    prompt = encode_messages(
        encoding_messages,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
    )
    return _normalize_prompt_token_ids(tokenizer.encode(prompt))


@lru_cache(maxsize=64)
def _callable_accepts_kwarg(func: Any, kwarg: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False

    for name, param in signature.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _call_with_optional_parallel_tool_calls(
    func: Any,
    *args: Any,
    parallel_tool_calls: Any,
) -> Any:
    """Call SGLang helpers across versions with/without parallel_tool_calls."""
    if _callable_accepts_kwarg(func, "parallel_tool_calls"):
        return func(*args, parallel_tool_calls=parallel_tool_calls)
    return func(*args)


def _escape_pointer_token(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _unescape_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


# Keywords whose values are literal instance data, not subschemas (JSON
# Schema spec: const/enum hold instance values, default/examples are
# annotations carrying instance values).  Reference rewriting must skip
# them; see _rewrite_def_refs.
_LITERAL_VALUE_KEYWORDS = frozenset({"const", "enum", "default", "examples"})

# Keywords whose values are maps from an arbitrary, user-defined name to a
# subschema.  The map keys are names, not schema keywords, so the
# literal-value skip must not apply while iterating them: a property named
# "default" still holds a subschema that may contain a ``$ref`` (review
# 20260928 finding 1).
_SCHEMA_MAP_KEYWORDS = frozenset(
    {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
        "dependencies",
    }
)


def _rewrite_def_refs(
    value: Any, names: dict[str, str], *, _inside_schema_map: bool = False
) -> None:
    """Rewrite ``#/$defs/...`` references in-place according to ``names``.

    Only the leading definition token is remapped; any JSON-pointer suffix
    below the definition is preserved.
    """
    if isinstance(value, dict):
        if not _inside_schema_map:
            ref = value.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                pointer = ref[len("#/$defs/") :]
                old_token, separator, suffix = pointer.partition("/")
                old_name = _unescape_pointer_token(old_token)
                new_name = names.get(old_name)
                if new_name is not None and new_name != old_name:
                    value["$ref"] = f"#/$defs/{_escape_pointer_token(new_name)}" + (
                        f"/{suffix}" if separator else ""
                    )
        for key, child in value.items():
            if _inside_schema_map:
                # Map keys are user-defined names; every value is a
                # subschema and must be traversed whatever it is called.
                _rewrite_def_refs(child, names)
            elif key in _LITERAL_VALUE_KEYWORDS:
                # Literal instance data (const/enum/default/examples), not
                # a subschema: a {"$ref": ...} object here is data the
                # model must produce and must never be rewritten (review
                # 20260924 v2).
                continue
            elif key in _SCHEMA_MAP_KEYWORDS:
                _rewrite_def_refs(child, names, _inside_schema_map=True)
            else:
                _rewrite_def_refs(child, names)
    elif isinstance(value, list):
        for child in value:
            _rewrite_def_refs(child, names)


def _namespace_tool_parameter_defs(tools: list[Any]) -> list[Any]:
    """Isolate each tool's parameter ``$defs`` into a unique namespace.

    SGLang's constraint builders collect all tools' ``$defs`` up front and
    raise ``ValueError`` when two tools define the same name with different
    schemas — before any post-builder processing can run.  When two or more
    tools carry ``$defs``, deep-copy the tools and rename every definition
    to ``{tool_name}__{def_name}``, rewriting that tool's internal
    ``#/$defs/...`` references to match.  Generated names are reserved
    globally up front so they cannot collide with each other (e.g. tool
    ``a`` defining ``b__X`` vs tool ``a__b`` defining ``X``).  Requests
    where at most one tool carries ``$defs`` are returned unchanged: no
    cross-tool conflict is possible and original definition names (and
    their established behaviour) are preserved.
    """

    def _params_of(tool: Any) -> Any:
        fn = getattr(tool, "function", None)
        return getattr(fn, "parameters", None) if fn is not None else None

    tools_with_defs = [
        t
        for t in tools
        if isinstance(_params_of(t), dict)
        and isinstance(_params_of(t).get("$defs"), dict)
    ]
    if len(tools_with_defs) < 2:
        return tools

    new_tools = copy.deepcopy(tools)

    # Pass 1: reserve every generated name up front.
    taken: set[str] = set()
    plans: list[tuple[dict[str, Any], dict[str, str]]] = []
    for tool in new_tools:
        params = _params_of(tool)
        if not (isinstance(params, dict) and isinstance(params.get("$defs"), dict)):
            continue
        tool_name = getattr(tool.function, "name", "") or ""
        names: dict[str, str] = {}
        for old_name in params["$defs"]:
            base = f"{tool_name}__{old_name}"
            new_name = base
            suffix = 2
            while new_name in taken:
                new_name = f"{base}_{suffix}"
                suffix += 1
            taken.add(new_name)
            names[old_name] = new_name
        plans.append((params, names))

    # Pass 2: rewrite references and rename the definition keys.
    for params, names in plans:
        nested_defs = params.pop("$defs")
        _rewrite_def_refs(params, names)
        for definition in nested_defs.values():
            _rewrite_def_refs(definition, names)
        params["$defs"] = {names[old]: d for old, d in nested_defs.items()}
    return new_tools


def _hoist_tool_parameter_defs(schema: Any) -> Any:
    """Hoist tool parameter ``$defs`` to the guided schema's document root.

    SGLang wraps named/required tool parameters in an outer tool-call schema.
    A parameter schema's local ``#/$defs/...`` references then point at the
    outer document root, while its ``$defs`` would otherwise remain nested
    below ``items.properties.parameters``. Move those definitions to the
    outer root and rename on collision.

    Allocation is done in two passes: every final name is reserved up front
    — against the existing root ``$defs``, against names allocated earlier
    in this pass, and against original names not yet processed — and all
    references are rewritten only after every name is known.  Definitions
    are never deduplicated by dict equality: two definitions with identical
    literals can still differ semantically once their own ``$ref``
    dependencies are resolved (review 20260924 finding 3).
    """
    if not isinstance(schema, dict):
        return schema

    schema = copy.deepcopy(schema)
    had_root_defs = "$defs" in schema
    root_defs = schema.get("$defs")
    if root_defs is None:
        root_defs = {}
        schema["$defs"] = root_defs
    elif not isinstance(root_defs, dict):
        return schema

    # Pass 1: collect every parameters node carrying $defs, in visit order.
    entries: list[tuple[dict[str, Any], str, dict[str, Any]]] = []

    def collect_entries(node: Any) -> None:
        if isinstance(node, list):
            for child in node:
                collect_entries(child)
            return
        if not isinstance(node, dict):
            return

        properties = node.get("properties")
        if isinstance(properties, dict) and "name" in properties:
            parameters = properties.get("parameters")
            if isinstance(parameters, dict):
                name_schema = properties["name"]
                names = (
                    name_schema.get("enum", []) if isinstance(name_schema, dict) else []
                )
                tool_name = names[0] if isinstance(names, list) and names else ""
                nested_defs = parameters.get("$defs")
                if isinstance(nested_defs, dict):
                    entries.append((parameters, tool_name, nested_defs))

        for keyword in ("items", "anyOf", "oneOf", "allOf", "prefixItems"):
            if keyword in node:
                collect_entries(node[keyword])

    collect_entries(schema)

    # Pass 2: allocate a unique final name per definition.  A definition
    # keeps its original name only when no root definition and no earlier
    # allocation already holds it; otherwise it is renamed with a
    # ``{tool_name}__`` prefix and a numeric suffix until free.  Because
    # allocations are sequential and never deduplicated, a renamed
    # definition can shadow a not-yet-processed original name only by
    # taking it first — the later original is then renamed instead, and
    # both keep their own rewritten references.
    used: set[str] = set(root_defs)
    allocations: list[tuple[dict[str, Any], dict[str, Any], dict[str, str]]] = []
    for parameters, tool_name, nested_defs in entries:
        names: dict[str, str] = {}
        for old_name in nested_defs:
            new_name = old_name
            if new_name in used:
                base_name = f"{tool_name}__{old_name}" if tool_name else old_name
                new_name = base_name
                suffix = 2
                while new_name in used:
                    new_name = f"{base_name}_{suffix}"
                    suffix += 1
            used.add(new_name)
            names[old_name] = new_name
        allocations.append((parameters, nested_defs, names))

    # Pass 3: detach $defs, rewrite references, and write to the root.
    for parameters, nested_defs, names in allocations:
        parameters.pop("$defs", None)
        _rewrite_def_refs(parameters, names)
        for definition in nested_defs.values():
            _rewrite_def_refs(definition, names)
        for old_name, definition in nested_defs.items():
            root_defs[names[old_name]] = definition

    if not had_root_defs and not root_defs:
        schema.pop("$defs", None)
    return schema


def _call_structure_constraint(
    func: Any,
    *args: Any,
    parallel_tool_calls: Any,
    thinking_mode: bool,
) -> Any:
    """Call SGLang parser APIs across supported signature versions."""
    kwargs: dict[str, Any] = {}
    if _callable_accepts_kwarg(func, "parallel_tool_calls"):
        kwargs["parallel_tool_calls"] = parallel_tool_calls
    if _callable_accepts_kwarg(func, "thinking_mode"):
        kwargs["thinking_mode"] = thinking_mode
    return func(*args, **kwargs)


def _enforce_function_strict_level(parser: FunctionCallParser) -> None:
    """Keep SGLang's native tool envelope active for policy-selected requests."""
    current_level = getattr(parser, "tool_strict_level", None)
    function_level = getattr(type(current_level), "FUNCTION", None)
    if function_level is not None and current_level < function_level:
        parser.tool_strict_level = function_level


def _parser_tokenizer_kwargs(parser: Any, tokenizer: Any) -> dict[str, Any]:
    if tokenizer is not None and _callable_accepts_kwarg(parser, "tokenizer"):
        return {"tokenizer": tokenizer}
    return {}


def build_tool_call_guided_decoding(
    request: dict[str, Any],
    *,
    tool_call_parser_name: str | None,
    tokenizer: Any | None = None,
    sglang_tools: list[SglangTool] | None,
    raw_tools: list[dict[str, Any]] | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
) -> dict[str, Any] | None:
    """Build native-SGLang-like tool call constraints for guided decoding."""
    if not sglang_tools:
        return None

    tool_choice = request.get("tool_choice", "auto")
    if tool_choice == "none":
        return None

    # Isolate per-tool parameter $defs BEFORE handing tools to SGLang's
    # constraint builders: their _get_tool_schema_defs() raises ValueError
    # on same-name/different-schema definitions, which would otherwise
    # fire before the post-builder hoisting below can run (review 20260924
    # finding 2).  At most one tool with $defs passes through unchanged.
    sglang_tools = _namespace_tool_parameter_defs(sglang_tools)

    parallel_tool_calls = request.get("parallel_tool_calls")
    if parallel_tool_calls is None:
        # OpenAI defaults parallel tool calls to enabled. SGLang 0.5.21 also
        # requires this argument to be a concrete bool rather than None.
        parallel_tool_calls = True
    constraint: Any = None

    is_named_choice = _is_named_tool_choice(tool_choice)
    is_forced_choice = tool_choice == "required" or is_named_choice
    sglang_tool_choice: Any = tool_choice
    if is_named_choice:
        sglang_tool_choice = SglangToolChoice(
            type="function",
            function=SglangToolChoiceFuncName(
                name=tool_choice["function"]["name"],
            ),
        )
    tool_choice_kind: ToolChoiceKind = (
        "required"
        if tool_choice == "required"
        else "named"
        if is_named_choice
        else "auto"
        if tool_choice == "auto"
        else "other"
    )
    if raw_tools is None:
        raw_tools = request.get("tools") or []
    attempt_structural_tag = should_attempt_structural_tag(
        mode=structural_tag_mode,
        scope=structural_tag_scope,
        tool_choice_kind=tool_choice_kind,
        has_tools=bool(raw_tools),
        any_explicit_strict=any(
            tool.get("function", {}).get("strict") is True for tool in raw_tools
        ),
        parallel_tool_calls_explicitly_false=(
            "parallel_tool_calls" in request and parallel_tool_calls is False
        ),
    )

    if attempt_structural_tag and tool_call_parser_name:
        guidance_tools = convert_tools(
            raw_tools,
            structural_tag_schema=structural_tag_schema,
        )
        if is_named_choice:
            # SGLang's legacy tag builder ignores the name in tool_choice.
            guidance_tools = [
                tool
                for tool in guidance_tools or []
                if tool.function.name == sglang_tool_choice.function.name
            ]
        tool_call_parser_name = _normalize_sglang_parser_name(tool_call_parser_name)
        try:
            parser = FunctionCallParser(
                tools=guidance_tools,
                tool_call_parser=tool_call_parser_name,
                **_parser_tokenizer_kwargs(FunctionCallParser, tokenizer),
            )
            # SGLang's AUTO level returns no structural tag when every tool is
            # strict:false. Dynamo's policy still requires the function envelope;
            # per-tool strict flags continue to control argument enforcement.
            _enforce_function_strict_level(parser)
            constraint = _call_structure_constraint(
                parser.get_structure_constraint,
                sglang_tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                # The backend's reasoning gate consumes the reasoning prefix;
                # this grammar starts with the tool payload after that boundary.
                thinking_mode=False,
            )
        except (
            AttributeError,
            KeyError,
            NotImplementedError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            # This is a third-party capability probe. Unsupported parser/schema
            # combinations retain the existing forced-choice JSON fallback or,
            # for auto, unconstrained generation.
            constraint = None

    guided_decoding = _serialize_tool_constraint(constraint)
    if guided_decoding is not None:
        if is_forced_choice and tool_call_parser_name == "kimi_k3":
            harden_forced_tool_tag(guided_decoding.get("structural_tag"), guidance_tools)
        return guided_decoding

    if is_forced_choice:
        if attempt_structural_tag and tool_call_parser_name == "kimi_k3":
            logger.warning("Kimi forced tool call falling back from native XTML guidance")
        if named_closed_zero_arg_tool(request) is not None:
            return {"regex": r"\{\}"}

        # get_json_schema_constraint branches on isinstance(tool_choice,
        # ToolChoice) for the named-function case — passing our raw dict
        # would silently fall through and return None, disabling guided
        # decoding and letting the model omit required fields.
        constraint = (
            "json_schema",
            _call_with_optional_parallel_tool_calls(
                get_json_schema_constraint,
                sglang_tools,
                sglang_tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            ),
        )
    return _serialize_tool_constraint(constraint)


def _serialize_tool_constraint(constraint: Any) -> dict[str, Any] | None:
    if not (isinstance(constraint, tuple) and len(constraint) == 2):
        return None
    if constraint[0] == "json_schema":
        return {"json": _hoist_tool_parameter_defs(constraint[1])}
    if constraint[0] != "structural_tag":
        return None

    tag_value = constraint[1]
    # SGLang returns a Pydantic model (LegacyStructuralTagResponseFormat)
    # here. Convert to a plain dict before it hits the RPC layer because
    # msgpack/serde_json cannot serialize BaseModel instances.
    if hasattr(tag_value, "model_dump"):
        tag_value = tag_value.model_dump()
    return {"structural_tag": tag_value}


def build_response_format_guided_decoding(
    request: dict[str, Any],
) -> dict[str, Any] | None:
    """Build Dynamo guided decoding from OpenAI chat response_format.

    Mirrors sglang's ChatCompletionRequest.to_sampling_params() handling of
    ``response_format``: ``json_object`` constrains to any JSON object,
    ``json_schema`` constrains to the given schema, ``structural_tag`` passes
    the tag through. ``text`` means no constraint.
    """
    response_format = request.get("response_format")
    if not isinstance(response_format, dict):
        return None

    response_format_type = response_format.get("type")
    if response_format_type == "json_object":
        return {"json": {"type": "object"}}
    if response_format_type == "structural_tag":
        return {"structural_tag": response_format}
    if response_format_type != "json_schema":
        return None

    json_schema = response_format.get("json_schema")
    if isinstance(json_schema, dict):
        schema = json_schema.get("schema")
    else:
        schema = response_format.get("schema")
    if schema is None:
        raise PreprocessError(
            "schema is required for json_schema response format request."
        )
    if not isinstance(schema, dict):
        raise PreprocessError(
            "schema must be a JSON object for json_schema response format request."
        )
    if not isinstance(json_schema, dict):
        # This only mirrors the effective schema mutation from SGLang's
        # ChatCompletionRequest.set_json_schema(), not the full response_format
        # normalization into {"json_schema": {"name", "schema", "strict"}}.
        schema = copy.deepcopy(schema)
        properties = schema.get("properties")
        if isinstance(properties, dict):
            properties.pop("strict", None)
    return {"json": schema}


def _normalize_prompt_token_ids(prompt_token_ids: Any) -> list[int]:
    """Flatten ``apply_chat_template`` output to ``list[int]``.

    On transformers v5 the default ``TokenizersBackend`` returns a
    ``BatchEncoding`` from ``apply_chat_template(..., tokenize=True)``;
    unwrap to ``.input_ids`` (a flat list for a single conversation).
    """
    ids = getattr(prompt_token_ids, "input_ids", prompt_token_ids)
    if isinstance(ids, dict):
        ids = ids.get("input_ids", prompt_token_ids)
    return list(ids)


def _normalize_messages_for_template(
    messages: list[dict[str, Any]], tokenizer: Any
) -> list[dict[str, Any]]:
    """Normalize OpenAI media chunks (``image_url``/``video_url``/``audio_url``)
    to the simple ``image``/``video``/``audio`` types most VLM chat templates
    branch on. Without this, templates that gate placeholder emission on
    ``item.type == 'image'`` never fire for raw OpenAI input, and the
    rendered prompt has no slot for the media bytes that
    ``extract_mm_urls()`` forwards in parallel. Mirrors the equivalent
    step in sglang's own OpenAI server and dynamo's Rust default path.
    """
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    content_format = detect_jinja_template_content_format(chat_template)
    # The media-data side outputs are discarded: dynamo's separate
    # ``extract_mm_urls()`` channel is the source of truth for the worker.
    image_sink: list = []
    video_sink: list = []
    audio_sink: list = []
    modality_sink: list = []
    return [
        process_content_for_template_format(
            msg,
            content_format,
            image_data=image_sink,
            video_data=video_sink,
            audio_data=audio_sink,
            modalities=modality_sink,
        )
        for msg in messages
    ]


def preprocess_chat_request(
    request: dict[str, Any],
    *,
    tokenizer,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    exclude_tools_when_tool_choice_none: bool = True,
    template_force_reasoning: bool = False,
    default_thinking_mode: str | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
) -> SglangPreprocessResult:
    """Preprocess a chat request using SGLang tokenizer and parser APIs.

    ``template_force_reasoning`` is the static per-server flag derived from
    the chat template (see :func:`detect_force_reasoning_from_template`);
    the effective per-request value combines it with the configured parser and
    request-level thinking controls.

    Synchronous -- suitable for both main-process and worker-process execution.
    """
    request = _with_thinking_template_kwargs(request, default_thinking_mode)
    legacy_guidance = legacy_guided_decoding(request)
    is_kimi = _is_kimi_k3_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name=tool_call_parser_name,
        reasoning_parser_name=reasoning_parser_name,
    )
    messages = _materialize_messages(
        request.get("messages", []), parse_tool_arguments=not is_kimi
    )
    kimi = None
    if is_kimi:
        # Keep declaration positions and field presence separate from guidance.
        request["messages"] = messages
        if request.get("tools") is not None:
            request["tools"] = copy.deepcopy(request["tools"])
        model_hint = str(
            request.get("model") or getattr(tokenizer, "name_or_path", "")
        ).lower().replace("-", "_").replace(".", "")
        kimi = normalize_kimi_k3_request(
            request,
            level_by_tier=(
                KIMI_K31_LEVEL_BY_TIER
                if "k31" in model_hint
                else KIMI_K3_LEVEL_BY_TIER
            ),
        )
        # Input rejection must not be swallowed by the grammar capability probe.
        for tool in kimi.effective_tools:
            function = tool["function"]
            if "parameters" in function:
                try:
                    function["parameters"] = validate_kimi_tool_schema(
                        function["parameters"]
                    )
                except KimiSchemaCanonicalError as exc:
                    raise PreprocessError(str(exc)) from exc
    partial_render = kimi is not None and kimi.partial_content
    if partial_render:
        _validate_kimi_k31_partial_tail(messages)

    # Generation mode is independent from response placement.  A client can
    # request separate_reasoning=False while SGLang still needs the reasoning
    # gate before applying a guided-decoding grammar.
    force_reasoning = not partial_render and resolve_request_force_reasoning(
        request, reasoning_parser_name, template_force_reasoning
    )
    effective_reasoning_parser_name = (
        reasoning_parser_name if _client_wants_separate_reasoning(request) else None
    )

    # Convert tools to SGLang format (done once, shared with parser creation)
    sglang_tools = convert_tools(
        kimi.effective_tools if kimi is not None else request.get("tools")
    )

    # Reject a forced tool_choice that cannot be satisfied by the provided tools.
    # Otherwise the chat template and guided decoding cannot enforce the request.
    tool_choice = request.get("tool_choice", "auto")
    forced_tool_choice = tool_choice == "required" or _is_named_tool_choice(tool_choice)
    if tool_choice == "required" and not sglang_tools:
        raise PreprocessError('tool_choice is "required" but tools is empty')
    if _is_named_tool_choice(tool_choice):
        chosen_name = tool_choice["function"]["name"]
        available_names = {t.function.name for t in (sglang_tools or [])}
        if chosen_name not in available_names:
            raise ValueError(
                f"tool_choice names function {chosen_name!r}, but it is not "
                f"present in tools (available: {sorted(available_names) or 'none'})"
            )

    response_format = request.get("response_format")
    if (
        forced_tool_choice
        and isinstance(response_format, dict)
        and response_format.get("type") == "structural_tag"
    ):
        raise PreprocessError(
            "tool_choice forces a tool call and cannot be combined with a "
            "structural_tag response format"
        )

    template_tools = (
        kimi.raw_global_tools
        if kimi is not None
        else _filter_template_tools(
            request,
            sglang_tools=sglang_tools,
            exclude_tools_when_tool_choice_none=exclude_tools_when_tool_choice_none,
        )
    )

    template_token_ranges = None
    if (
        not partial_render
        and _should_use_deepseek_v4_encoding(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name=reasoning_parser_name,
        )
    ):
        prompt_token_ids = _render_deepseek_v4_prompt_token_ids(
            request,
            messages=messages,
            tokenizer=tokenizer,
            template_tools=template_tools,
        )
    else:
        # Build template kwargs -- single call for rendering + tokenization
        template_kwargs: dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if template_tools:
            template_kwargs["tools"] = template_tools

        chat_template_kwargs = (
            request.get("chat_template_kwargs")
            or request.get("chat_template_args")
            or {}
        )
        if chat_template_kwargs:
            template_kwargs.update(chat_template_kwargs)

        if (reasoning_effort := request.get("reasoning_effort")) is not None:
            template_kwargs["reasoning_effort"] = reasoning_effort

        if is_kimi:
            template_kwargs.update(kimi_k3_template_kwargs(kimi))
            template_kwargs["add_generation_prompt"] = not partial_render
            template_kwargs["tokenize"] = True
            _reject_kimi_k3_reserved_image_placeholder(messages)
            template_messages, image_prompts = _kimi_k3_media_template_view(
                messages
            )
            # Slots are server-owned: a client-supplied image_prompts is
            # always overridden (an empty list keeps the key absent so the
            # checkpoint's own default cannot be silently replaced by []).
            if image_prompts:
                template_kwargs["image_prompts"] = image_prompts
            else:
                template_kwargs.pop("image_prompts", None)
        else:
            template_messages = _normalize_messages_for_template(messages, tokenizer)

        if partial_render:
            partial_result = render_kimi_k31_partial_prompt(
                tokenizer, template_messages, template_kwargs
            )
            if partial_result is None:
                raise PreprocessError(
                    "partial message continuation is not supported by this "
                    "model's tokenizer; refusing to fall back to a full "
                    "response generation"
                )
            prompt_token_ids, template_token_ranges, partial_uncounted_prompt_tokens = partial_result
        else:
            try:
                provenance = (
                    render_kimi_k3_prompt_with_provenance(
                        tokenizer, template_messages, template_kwargs
                    )
                    if is_kimi
                    else None
                )
            except Exception:  # noqa: BLE001 - measurement must never break serving
                logger.exception("Kimi-K3 template provenance failed; serving continues")
                provenance = None
            if provenance is not None:
                prompt_token_ids, template_token_ranges = provenance
            else:
                try:
                    rendered = tokenizer.apply_chat_template(
                        template_messages, **template_kwargs
                    )
                except (TemplateError, TypeError) as exc:
                    # Jinja filters such as tojson can raise TypeError for invalid inputs.
                    raise PreprocessError(str(exc)) from exc
                prompt_token_ids = _normalize_prompt_token_ids(rendered)

    response_format_guided_decoding = build_response_format_guided_decoding(request)
    tool_call_guided_decoding = build_tool_call_guided_decoding(
        request,
        tool_call_parser_name=tool_call_parser_name,
        sglang_tools=sglang_tools,
        raw_tools=kimi.effective_tools if kimi is not None else None,
        structural_tag_mode=structural_tag_mode,
        structural_tag_scope=structural_tag_scope,
        structural_tag_schema=structural_tag_schema,
        tokenizer=tokenizer,
    )
    # This path also never reads the legacy guided_json / guided_regex /
    # guided_grammar / guided_choice fields at all, so those are dropped silently
    # while both other paths honor them (and reject them against a forced choice).
    if (
        response_format_guided_decoding is not None
        and tool_call_guided_decoding is not None
    ):
        if forced_tool_choice:
            logger.warning(
                "response_format guided decoding will be ignored because tool_choice is forced."
            )
        else:
            logger.warning(
                "Tool-call guided decoding will be ignored because response_format already exists."
            )

    # A forced tool choice and a legacy guided_* constrain the same token stream,
    # so honoring the guided_* would drop the tool constraint while the forced-tool
    # parser stays selected. Reject that rather than drop one silently, matching
    # prepost.py and preprocessor/tool_choice.rs.
    #
    # Only when they actually differ. A named zero-argument tool builds
    # {"regex": r"\{\}"} above, and a caller may send exactly that as
    # guided_regex; nothing is displaced, and named_zero_arg_tool below still
    # recognizes it. Rejecting an identical constraint would refuse a request the
    # two paths agree on.
    if (
        legacy_guidance
        and tool_call_guided_decoding is not None
        and legacy_guidance != tool_call_guided_decoding
        and forced_tool_choice
    ):
        raise InvalidArgument(
            "tool_choice forces a tool call and cannot be combined with an "
            "explicit guided_* constraint."
        )

    guided_decoding = (
        tool_call_guided_decoding
        if forced_tool_choice
        else legacy_guidance
        or response_format_guided_decoding
        or tool_call_guided_decoding
    )

    # Active-source flags are decided from the ORIGINAL constraint, before the
    # AGDC2-104 suffix rewrite below replaces it with an equivalent grammar:
    # after that, dict equality against the candidates would no longer
    # recognize which request field chose the guidance.
    response_format_guided_active = (
        response_format_guided_decoding is not None
        and guided_decoding == response_format_guided_decoding
        and not forced_tool_choice
    )
    tool_guided_active = (
        tool_call_guided_decoding is not None
        and guided_decoding == tool_call_guided_decoding
        and not response_format_guided_active
    )

    if partial_render and guided_decoding is not None:
        # AGDC2-104: the worker's grammar FSM only advances over generated
        # tokens, so the original constraint must be rewritten to one that
        # starts after the customer prefix (empty prefix keeps the original
        # guidance; ValueError becomes a user-facing 400). The active-source
        # flags above were computed before the rewrite, so the selection
        # semantics stay the stock ones.
        try:
            guided_decoding = partial_guidance(
                guided_decoding, messages[-1].get("content") or ""
            )
        except ValueError as exc:
            raise PreprocessError(str(exc)) from exc

    tool_call_parser, reasoning_parser = create_parsers(
        request,
        tool_call_parser_name=tool_call_parser_name,
        reasoning_parser_name=effective_reasoning_parser_name,
        sglang_tools=sglang_tools,
        force_reasoning=force_reasoning,
        response_format_guided_active=response_format_guided_active,
        guided_decoding=guided_decoding,
        tokenizer=tokenizer,
    )
    require_reasoning = _effective_guidance_requires_reasoning(
        force_reasoning=force_reasoning,
        reasoning_parser_name=reasoning_parser_name,
        response_format_guided_active=response_format_guided_active,
        tool_guided_active=tool_guided_active,
    )
    if partial_render:
        # No new think channel is opened for a continuation; guidance-gated
        # reasoning (a think-before-grammar requirement) can never trigger.
        require_reasoning = False

    return SglangPreprocessResult(
        prompt_token_ids=prompt_token_ids,
        tool_call_parser=tool_call_parser,
        reasoning_parser=reasoning_parser,
        guided_decoding=guided_decoding,
        request=request,
        template_token_ranges=template_token_ranges,
        force_reasoning=force_reasoning,
        response_format_guided_active=response_format_guided_active,
        tool_guided_active=tool_guided_active,
        require_reasoning=require_reasoning,
        effective_tools=sglang_tools,
        uncounted_prompt_tokens=(
            partial_uncounted_prompt_tokens
            if partial_render
            else GENERATION_STUB_TOKENS
            if is_kimi
            else 0
        ),
        named_zero_arg_tool=(
            named_closed_zero_arg_tool(request)
            if guided_decoding == {"regex": r"\{\}"}
            else None
        ),
    )


def _random_call_id() -> str:
    return random_call_id()


def _get_history_tool_calls_count(messages: list[dict[str, Any]]) -> int:
    """Count prior assistant tool calls for parser-specific ID generation."""
    count = 0
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            count += len(tool_calls)
    return count


def _tool_call_id_for_parser(
    parser_name: str | None,
    name: str,
    index: int,
    history_tool_calls_count: int,
) -> str:
    """Match native SGLang tool-call ID behavior for parser-specific formats.

    ``index`` is the sequential position of this call within the current
    response — callers must pass the same index they use as the dict key
    for the call, so the ID stays consistent with the emitted ``index``
    field.  For ``parse_non_stream`` output, ``ToolCallItem.tool_index``
    can instead reflect the tool-definition position, so it is not safe
    to read here directly.
    """
    if parser_name != "kimi_k2":
        return _random_call_id()
    return f"functions.{name or ''}:{history_tool_calls_count + index}"


def _parse_json_array_buffer(buffer: str) -> list[ToolCallItem]:
    """Parse a JSON array buffer from constrained decoding into ToolCallItems.

    Used as the fallback when JsonArrayParser's streaming parsing missed
    arguments (same chunking-sensitivity issue as FunctionCallParser).
    Mirrors SGLang native's ``orjson.loads`` path in ``_process_tool_calls``.

    The buffer may contain trailing special tokens (e.g. ``<|endoftext|>``)
    from incremental detokenization with ``skip_special_tokens=False``.
    If the full buffer is not valid JSON, we extract the substring between
    the first ``[`` and last ``]`` and retry.
    """
    data = _try_parse_json_array(buffer)
    if data is None:
        return []
    calls: list[ToolCallItem] = []
    for i, tool in enumerate(data):
        if not isinstance(tool, dict):
            continue
        name = tool.get("name", "")
        params = tool.get("parameters")
        if params is None:
            params = tool.get("arguments")
        if params is not None and not isinstance(params, str):
            params = json.dumps(params, ensure_ascii=False)
        calls.append(
            ToolCallItem(
                tool_index=i,
                name=name,
                parameters=params if params is not None else "",
            )
        )
    return calls


def _try_parse_json_array(text: str) -> list | None:
    """Try to parse a JSON array from *text*, tolerating surrounding noise."""
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, TypeError):
        pass
    # Retry: extract the outermost [...] substring (handles trailing
    # special tokens or leading content text).
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def resolve_skip_special_tokens(requested: bool | None, *, has_parser: bool) -> bool:
    """Honor explicit decoding options without hiding parser delimiters."""
    if has_parser:
        return False
    return True if requested is None else requested


class SglangStreamingPostProcessor:
    """Streaming post-processor using SGLang parsers and HF tokenizer detokenization.

    Handles:
    - Incremental detokenization via sliding-window decode (6-token lookback)
    - Reasoning content extraction via SGLang ReasoningParser
    - Tool call parsing via SGLang FunctionCallParser or JsonArrayParser

    Tool calls are streamed incrementally (id+name first, then argument
    fragments) so clients see the first tool_call delta as soon as the
    parser detects it — buffering the whole call until finish would make
    the client-side TTFT of pure tool-call responses equal to the full
    generation time.  The finish-time full-text re-parse remains as the
    authoritative safety net for calls or argument suffixes the
    streaming parser missed.
    """

    # Lookback window size for incremental detokenization.  UTF-8 characters
    # can span up to 4 bytes, each potentially its own token.  A lookback of
    # 6 covers the worst case (4-token char) plus margin for BPE merges that
    # cross the old/new boundary.
    LOOKBACK = 6
    GUIDED_REASONING_PREFIX_LIMIT = 64

    def __init__(
        self,
        *,
        tokenizer,
        tool_call_parser: ToolCallParserType | None,
        reasoning_parser: ReasoningParser | None,
        history_tool_calls_count: int = 0,
        sglang_tools: list[SglangTool] | None = None,
        tool_call_parser_name: str | None = None,
        reasoning_parser_name: str | None = None,
        named_zero_arg_tool: str | None = None,
        prompt_token_ids: list[int] | None = None,
        stop_token_ids: set[int] | None = None,
        skip_special_tokens: bool | None = None,
        eos_token_ids: list[int] | None = None,
        stop_strings: set[str] | None = None,
        include_stop_str_in_output: bool = False,
        min_tokens: int = 0,
        guided_decoding: dict[str, Any] | None = None,
        response_format_guided_active: bool = False,
        tool_guided_active: bool = False,
        forced_tool_choice: bool = False,
        logprobs_enabled: bool = False,
        return_tokens_as_token_ids: bool = False,
        guided_json_is_content: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser
        self.history_tool_calls_count = history_tool_calls_count
        self._sglang_tools = sglang_tools or []
        self._tool_call_parser_name = _normalize_sglang_parser_name(
            tool_call_parser_name
        )
        self._reasoning_parser_name = _normalize_sglang_parser_name(
            reasoning_parser_name
        )
        self._is_kimi_k3 = "kimi_k3" in {
            self._tool_call_parser_name,
            self._reasoning_parser_name,
        }
        self._named_zero_arg_tool = named_zero_arg_tool
        self._validate_kimi_calls = forced_tool_choice and self._is_kimi_k3
        self._kimi_argument_tails: dict[int, str] = {}
        self._fast_plain_text = tool_call_parser is None and reasoning_parser is None
        # Preserve special tokens whenever either parser is active so reasoning
        # and tool delimiters remain visible during incremental decoding.
        self._skip_special_tokens = resolve_skip_special_tokens(
            skip_special_tokens, has_parser=not self._fast_plain_text
        )
        # Bare answer JSON is already structured by generation. Keep the original
        # decoding policy, and retain the parser for forced tool-call JSON arrays.
        if guided_json_is_content and not isinstance(tool_call_parser, JsonArrayParser):
            self.tool_call_parser = tool_call_parser = None
            # GPT-OSS still uses Harmony channels without the reasoning gate.
            if reasoning_parser is None or not isinstance(
                reasoning_parser.detector, GptOssDetector
            ):
                self.reasoning_parser = reasoning_parser = None
            self._fast_plain_text = reasoning_parser is None
        # Parsers must see their closing delimiters before display trimming.
        # Prefer the complete declaration over the legacy single-tool closer.
        if isinstance(tool_call_parser, JsonArrayParser):
            detector = tool_call_parser
        elif tool_call_parser is not None:
            detector = tool_call_parser.detector
        else:
            detector = None
        closers = getattr(detector, "tool_close_literals", None)
        if closers is None:
            eot_token = getattr(detector, "eot_token", "")
            closers = [eot_token] if isinstance(eot_token, str) and eot_token else []
        self._tool_close_literals = set(closers)
        # Preserve existing explicit opt-ins, including reasoning-only parsers.
        self._no_stop_trim = any(
            getattr(getattr(parser, "detector", None), "no_stop_trim", False) is True
            for parser in (tool_call_parser, reasoning_parser)
        )
        self._is_json_array_parser = isinstance(tool_call_parser, JsonArrayParser)
        self._guided_tool_array = (
            tool_guided_active and not response_format_guided_active
        )
        self._guided_json_start_chars = _guided_json_start_chars(
            guided_decoding,
            response_format_guided_active=response_format_guided_active,
            tool_guided_active=tool_guided_active,
        )
        if named_zero_arg_tool is not None:
            self._guided_json_start_chars = frozenset({"{"})
        self._logprobs_enabled = logprobs_enabled
        self._return_tokens_as_token_ids = return_tokens_as_token_ids
        self._pending_guided_reasoning_prefix: str | None = (
            ""
            if reasoning_parser is not None and self._guided_json_start_chars
            else None
        )
        self._pending_guided_reasoning_token_count = 0
        self._pending_glm_reasoning_ids: list[int] = []
        self._glm_token_reasoning = None
        if self._reasoning_parser_name == "glm45" and reasoning_parser is not None:
            from .glm_reasoning import GlmTokenReasoningSplitter

            self._glm_token_reasoning = GlmTokenReasoningSplitter.from_tokenizer(
                tokenizer,
                force_reasoning=bool(reasoning_parser.detector._in_reasoning),
            )
        self._bypass_reasoning_for_bare_json = False
        self._eos_token_ids = set(eos_token_ids or [])
        self._stop_strings = {stop for stop in (stop_strings or set()) if stop}
        self._pending_stop_text = ""
        self._include_stop_str_in_output = include_stop_str_in_output
        self._min_tokens = min_tokens
        self._generated_token_count = 0
        self.matched_stop: str | None = None

        self._request_stop_token_ids = set(stop_token_ids or [])
        self._locally_finished = False
        self._local_stop_reason: str | None = None
        self._decode_context_ids = list((prompt_token_ids or [])[-5:])
        self._pending_decode_ids: list[int] = []
        self._logprob_context_ids: list[int] = []
        self._pending_logprobs_content: list[dict[str, Any]] = []
        self._has_emitted_role = False
        # Logprob records built for chunks that emit no visible delta (e.g.
        # a withheld partial UTF-8 character).  They are prepended to the
        # next emitted choice so probabilities are never dropped with the
        # suppressed text (review 20260928 finding 2).
        self._withheld_logprobs: list[dict[str, Any]] = []
        # Tool call accumulation.  SGLang's streaming parser returns
        # deltas (name in one chunk, argument fragments across subsequent
        # chunks).  However, the base detector processes at most one event
        # per call (a name OR an argument diff), and the post-processor
        # calls it only once per token batch.  When multiple tool calls
        # arrive together, later calls may not be detected during streaming.
        # We accumulate all text fed to the parser and, on finish, re-parse
        # the full text to recover any missed tool calls or arguments.
        # Token count attributed to reasoning_content. Tokens are counted
        # per process_output batch: every token of a chunk whose delta
        # carries reasoning_content counts toward thinking; the `` token
        # can misattribute at most a handful of tokens on the single
        # boundary chunk.
        self._reasoning_token_count = 0
        self._tool_call_ids: dict[int, str] = {}  # tool_index -> call_id
        self._tool_call_names: dict[int, str] = {}  # tool_index -> name
        self._tool_call_args: dict[int, list[str]] = {}  # tool_index -> arg chunks
        # Full text accumulator for robust finish-time re-parse.
        self._tool_text_parts: list[str] = []
        self._kimi_k3_raw_text_parts: list[str] = []
        self._saw_normal_output = False

        # Incremental tool-call streaming state (TTFT fix).  Parsed events
        # are emitted as OpenAI deltas as they arrive instead of being
        # buffered until finish: confirmed names go out immediately,
        # argument fragments stream as they come, and
        # the finish-time re-parse only patches what streaming missed.
        # Guards retained from the buffered design:
        # - without a request tool list, require an argument fragment
        #   before emitting a name that cannot be independently confirmed;
        # - names not present in the request's tool list are suppressed
        #   entirely and purged at finish, exactly as before.
        self._known_tool_names = (
            {t.function.name for t in self._sglang_tools}
            if self._sglang_tools
            else set()
        )
        if named_zero_arg_tool is not None:
            self._known_tool_names = {named_zero_arg_tool}
        # Indices whose id+name delta was sent.
        self._emitted_tool_names: set[int] = set()
        self._suppressed_tool_indices: set[int] = set()  # unknown-name indices withheld
        self._emitted_args_len: dict[int, int] = {}  # index -> args length already sent

    def _strip_matched_stop_token_ids(
        self, token_ids: list[int], stop_reason: Any
    ) -> list[int]:
        """Remove only the engine-reported token-stop suffix from display IDs."""
        if not token_ids or self._no_stop_trim:
            return token_ids

        known_stop_ids = self._eos_token_ids | self._request_stop_token_ids
        if isinstance(stop_reason, int) and not isinstance(stop_reason, bool):
            matched_ids = [stop_reason] if stop_reason in known_stop_ids else []
        elif (
            isinstance(stop_reason, list)
            and stop_reason
            and all(
                isinstance(token_id, int)
                and not isinstance(token_id, bool)
                and token_id in known_stop_ids
                for token_id in stop_reason
            )
        ):
            matched_ids = stop_reason
        elif stop_reason is None and token_ids[-1] in self._eos_token_ids:
            # Model EOS is intentionally omitted from the public stop_reason.
            matched_ids = [token_ids[-1]]
        else:
            matched_ids = []

        if (
            matched_ids
            and token_ids[-len(matched_ids) :] == matched_ids
            and (
                not self._tool_close_literals
                or self.tokenizer.decode(matched_ids, skip_special_tokens=False)
                not in self._tool_close_literals
            )
        ):
            del token_ids[-len(matched_ids) :]
        return token_ids

    def _decode_ids(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=self._skip_special_tokens,
        )

    def _with_initial_role(self, delta: dict[str, Any]) -> dict[str, Any]:
        if not self._has_emitted_role:
            delta["role"] = "assistant"
            self._has_emitted_role = True
        return delta

    def _incremental_decode(
        self,
        new_token_ids: list[int],
        *,
        flush: bool = False,
        finished: bool | None = None,
    ) -> str:
        """Decode generated tokens without splitting a byte-fallback sequence."""
        flush = flush or bool(finished)
        self._pending_decode_ids.extend(new_token_ids)
        if not self._pending_decode_ids:
            return ""

        context_text = self._decode_ids(self._decode_context_ids)
        decoded_text = self._decode_ids(
            self._decode_context_ids + self._pending_decode_ids
        )
        delta_text = decoded_text[len(context_text) :]

        if not flush and (not delta_text or delta_text.endswith("\ufffd")):
            return ""

        self._decode_context_ids = self._pending_decode_ids
        self._pending_decode_ids = []
        return delta_text

    def _build_openai_logprobs(
        self,
        log_probs: list[float],
        top_logprobs: list[list[dict[str, Any]]] | None,
        token_ids: list[int],
    ) -> dict[str, Any] | None:
        if not self._logprobs_enabled or len(log_probs) != len(token_ids):
            return None

        content: list[dict[str, Any]] = []
        for index, (token_id, logprob) in enumerate(zip(token_ids, log_probs)):
            context_token_ids = (self._logprob_context_ids + token_ids[:index])[-4:]
            token = self._decode_logprob_token(token_id, None, context_token_ids)
            candidates = (
                top_logprobs[index]
                if top_logprobs and index < len(top_logprobs)
                else []
            )
            openai_top_logprobs = []
            for candidate in candidates:
                candidate_token = self._decode_logprob_token(
                    candidate.get("token_id"),
                    candidate.get("token"),
                    context_token_ids,
                )
                candidate_bytes = candidate.get("bytes")
                if candidate_bytes is None:
                    candidate_bytes = (
                        list(candidate_token.encode("utf-8"))
                        if candidate_token
                        else None
                    )
                openai_top_logprobs.append(
                    {
                        "token": candidate_token,
                        "logprob": float(candidate["logprob"]),
                        "bytes": candidate_bytes,
                    }
                )
            content.append(
                {
                    "token": token,
                    "logprob": float(logprob),
                    "bytes": list(token.encode("utf-8")) if token else None,
                    "top_logprobs": openai_top_logprobs,
                }
            )

        return {"content": content, "refusal": None} if content else None

    def _decode_logprob_token(
        self,
        token_id: int | None,
        token: str | None,
        context_token_ids: list[int],
    ) -> str:
        if self._return_tokens_as_token_ids and token_id is not None:
            return f"token_id:{token_id}"
        if token is None:
            if token_id is None:
                return ""
            token = self.tokenizer.decode([token_id], skip_special_tokens=False)

        if not token.endswith("\ufffd") or token_id is None:
            return token

        for context_size in range(1, min(len(context_token_ids), 4) + 1):
            context = context_token_ids[-context_size:]
            decoded = self.tokenizer.decode(
                context + [token_id], skip_special_tokens=False
            )
            if decoded.endswith("\ufffd"):
                continue

            clean_end = len(context)
            for context_index in range(len(context) - 1, -1, -1):
                context_token = self.tokenizer.decode(
                    [context[context_index]], skip_special_tokens=False
                )
                if context_token.endswith("\ufffd"):
                    clean_end = context_index
                else:
                    break

            clean_prefix = (
                self.tokenizer.decode(context[:clean_end], skip_special_tokens=False)
                if clean_end
                else ""
            )
            if decoded.startswith(clean_prefix):
                return decoded[len(clean_prefix) :]

            common_prefix_length = 0
            for prefix_char, decoded_char in zip(clean_prefix, decoded):
                if prefix_char != decoded_char:
                    break
                common_prefix_length += 1
            return decoded[common_prefix_length:]

        return ""

    def _trailing_logprobs_count(self, text: str) -> int:
        if not text:
            return 0
        decoded = ""
        count = 0
        for entry in reversed(self._pending_logprobs_content):
            token = entry.get("token")
            if not isinstance(token, str):
                return 0
            decoded = token + decoded
            count += 1
            if len(decoded) >= len(text):
                if not decoded.endswith(text):
                    return 0
                while (
                    count < len(self._pending_logprobs_content)
                    and self._pending_logprobs_content[-count - 1].get("token") == ""
                ):
                    count += 1
                return count
        return 0

    def _take_pending_logprobs(self) -> dict[str, Any] | None:
        if not self._pending_logprobs_content:
            return None

        pending_count = self._trailing_logprobs_count(self._pending_stop_text)
        if pending_count:
            content = self._pending_logprobs_content[:-pending_count]
            self._pending_logprobs_content = self._pending_logprobs_content[
                -pending_count:
            ]
        else:
            content = self._pending_logprobs_content
            self._pending_logprobs_content = []
        if not content:
            return None
        return {"content": content, "refusal": None}

    @property
    def locally_finished(self) -> bool:
        return self._locally_finished

    @property
    def local_stop_reason(self) -> str | None:
        return self._local_stop_reason

    @property
    def has_pending_stop_text(self) -> bool:
        return bool(self._pending_stop_text)

    def _matched_stop_string(self, stop_reason: Any) -> str | None:
        if isinstance(stop_reason, str):
            return stop_reason if stop_reason in self._stop_strings else None

        if isinstance(stop_reason, int) and not isinstance(stop_reason, bool):
            matched_ids = [stop_reason]
        elif (
            isinstance(stop_reason, list)
            and stop_reason
            and all(
                isinstance(token_id, int) and not isinstance(token_id, bool)
                for token_id in stop_reason
            )
        ):
            matched_ids = stop_reason
        else:
            return None

        matched = self.tokenizer.decode(matched_ids, skip_special_tokens=False)
        return matched if matched in self._stop_strings else None

    def _find_stop_string(self, text: str, stop_reason: Any) -> tuple[int, str] | None:
        matched = self._matched_stop_string(stop_reason)
        candidates = self._stop_strings
        if matched is not None:
            candidates = {matched, *candidates}

        matches = (
            (index, stop != matched, -len(stop), stop)
            for stop in candidates
            if (index := text.find(stop)) >= 0
        )
        first = min(matches, default=None)
        return (first[0], first[3]) if first is not None else None

    def _filter_stop_string_delta(
        self,
        text: str,
        finish_reason: str | None,
        stop_reason: Any,
    ) -> tuple[str, bool]:
        text = self._pending_stop_text + text
        self._pending_stop_text = ""

        match = self._find_stop_string(text, stop_reason)
        if match is not None:
            match_index, matched_stop_string = match
            retained_end = match_index
            if self._no_stop_trim or matched_stop_string in self._tool_close_literals:
                retained_end += len(matched_stop_string)
            suppressed_text = text[retained_end:]
            suppressed_count = self._trailing_logprobs_count(suppressed_text)
            if suppressed_count:
                del self._pending_logprobs_content[-suppressed_count:]
            self._locally_finished = True
            self._local_stop_reason = matched_stop_string
            return text[:retained_end], True

        if finish_reason or not text or not self._stop_strings:
            return text, False

        pending_len = trailing_stop_prefix_len(text, self._stop_strings)
        if pending_len:
            self._pending_stop_text = text[-pending_len:]
            return text[:-pending_len], False
        return text, False

    def pop_reasoning_token_count(self) -> int | None:
        """Consume the reasoning token count accumulated across the stream.

        Returns ``None`` when the reasoning parser never claimed any tokens
        (plain-text response); otherwise the count of generated tokens
        """
        count = self._reasoning_token_count
        self._reasoning_token_count = 0
        return count if count > 0 else None

    def _tool_call_id(self, name: str, index: int) -> str:
        return _tool_call_id_for_parser(
            self._tool_call_parser_name,
            name,
            index,
            self.history_tool_calls_count,
        )

    def _streaming_tool_deltas(self, tool_calls: list[Any]) -> list[dict[str, Any]]:
        """Build incremental OpenAI tool_call deltas from parser events.

        Emission rules (TTFT fix: stream tool calls instead of buffering
        them until finish):

        - Names confirmed by the request's tool list are emitted immediately,
          even when the parser needs to buffer arguments (e.g. GLM47 union
          schemas). Without that confirmation, wait for an argument fragment.
        - Names not present in the request's tool list are suppressed
          entirely (mirrors the finish-time known-name purge).
        - Argument fragments stream as they arrive.  The not-yet-emitted
          tail of the accumulated arguments is the source of truth, so
          event granularity (name and args in one event vs. split across
          invocations) cannot produce duplicates.
        """
        deltas: list[dict[str, Any]] = []
        for tc in tool_calls:
            idx = tc.tool_index
            if idx in self._suppressed_tool_indices:
                continue
            name = tc.name or self._tool_call_names.get(idx)
            if (
                name
                and (tc.parameters or name in self._known_tool_names)
                and idx not in self._emitted_tool_names
            ):
                if self._known_tool_names and name not in self._known_tool_names:
                    # Unknown tool name: withhold the whole call.  The
                    # accumulated state is purged at finish as before.
                    self._suppressed_tool_indices.add(idx)
                    continue
                deltas.append(
                    {
                        "index": idx,
                        "id": self._tool_call_ids[idx],
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }
                )
                self._emitted_tool_names.add(idx)
            if tc.parameters and idx in self._emitted_tool_names:
                accumulated = "".join(self._tool_call_args.get(idx, []))
                sent = self._emitted_args_len.get(idx, 0)
                if len(accumulated) > sent:
                    deltas.append(
                        {
                            "index": idx,
                            "function": {"arguments": accumulated[sent:]},
                        }
                    )
                    self._emitted_args_len[idx] = len(accumulated)
        return deltas

    def _filter_answer_stop(self, text: str, finish_reason: str | None) -> str:
        """Match strings after reasoning separation, including split chunks."""
        text = self._pending_stop_text + text
        self._pending_stop_text = ""
        if self._generated_token_count < self._min_tokens:
            return text
        matches = [
            (pos, -len(stop), stop)
            for stop in self._stop_strings
            if (pos := text.find(stop)) >= 0
        ]
        if matches:
            pos, _, self.matched_stop = min(matches)
            end = (
                pos + len(self.matched_stop)
                if self._include_stop_str_in_output
                else pos
            )
            suppressed_count = self._trailing_logprobs_count(text[end:])
            if suppressed_count:
                del self._pending_logprobs_content[-suppressed_count:]
            self._locally_finished = True
            self._local_stop_reason = self.matched_stop
            return text[:end]
        if not finish_reason:
            pending_len = _trailing_stop_prefix_len(text, self._stop_strings)
            if pending_len:
                self._pending_stop_text = text[-pending_len:]
                return text[:-pending_len]
        return text

    def _parse_reasoning_delta(
        self,
        delta_text: str,
        finish_reason: str | None,
        token_count: int,
    ) -> tuple[str | None, str, int]:
        """Classify a reasoning/content delta with bounded prefix buffering.

        Force-reasoning parsers treat marker-less leading text as reasoning.
        SGLang guided decoding can instead emit bare JSON from token zero.  We
        therefore retain only the short prefix needed to distinguish the
        parser's opening marker from an object/array root, then permanently
        choose either the reasoning parser or direct content streaming.
        """
        assert self.reasoning_parser is not None

        if self._bypass_reasoning_for_bare_json:
            return None, delta_text, 0

        pending = self._pending_guided_reasoning_prefix
        if pending is None:
            if not delta_text:
                return None, "", 0
            reasoning_text, normal_text = self.reasoning_parser.parse_stream_chunk(
                delta_text
            )
            reasoning_text = reasoning_text or None
            normal_text = normal_text or ""
            reasoning_tokens = (
                token_count
                if reasoning_text
                or (
                    normal_text
                    and not self._saw_normal_output
                    and self._reasoning_token_count > 0
                )
                else 0
            )
            return reasoning_text, normal_text, reasoning_tokens

        pending += delta_text
        self._pending_guided_reasoning_prefix = pending
        self._pending_guided_reasoning_token_count += token_count
        stripped = pending.lstrip()

        detector = getattr(self.reasoning_parser, "detector", None)
        think_start = getattr(detector, "think_start_token", "") or ""
        starts_reasoning = bool(think_start and stripped.startswith(think_start))
        could_be_partial_start = bool(
            stripped
            and think_start
            and len(stripped) < len(think_start)
            and think_start.startswith(stripped)
        )

        # A tool grammar emits an array of objects. A bare '[' is still
        # ambiguous with reasoning such as '[check the request]'; wait only
        # for its first non-whitespace member, within the same prefix bound.
        tool_array_tail = (
            stripped[1:].lstrip()
            if self._guided_tool_array and stripped.startswith("[")
            else None
        )
        incomplete_tool_array = tool_array_tail == ""
        valid_tool_array = tool_array_tail is None or tool_array_tail.startswith(
            ("{", "]")
        )

        if (
            not finish_reason
            and (not stripped or could_be_partial_start or incomplete_tool_array)
            and len(pending) < self.GUIDED_REASONING_PREFIX_LIMIT
        ):
            return None, "", 0

        buffered_token_count = self._pending_guided_reasoning_token_count
        self._pending_guided_reasoning_prefix = None
        self._pending_guided_reasoning_token_count = 0

        if (
            stripped
            and stripped[0] in self._guided_json_start_chars
            and not starts_reasoning
            and not could_be_partial_start
            and valid_tool_array
        ):
            self._bypass_reasoning_for_bare_json = True
            return None, pending, 0

        if not pending:
            return None, "", 0
        reasoning_text, normal_text = self.reasoning_parser.parse_stream_chunk(pending)
        reasoning_text = reasoning_text or None
        normal_text = normal_text or ""
        reasoning_tokens = (
            buffered_token_count
            if reasoning_text
            or (
                normal_text
                and not self._saw_normal_output
                and self._reasoning_token_count > 0
            )
            else 0
        )
        return reasoning_text, normal_text, reasoning_tokens

    def _split_glm_reasoning_tokens(
        self, token_ids: list[int], *, finished: bool
    ) -> tuple[str | None, str, int]:
        """Resolve bare JSON without losing the token identities of reasoning.

        Structural tags do not enter this prefix probe. JSON constraints may
        start with bare JSON or with reasoning; buffer IDs until that choice is
        known, then keep using control IDs for the entire reasoning stream.
        """
        splitter = self._glm_token_reasoning
        assert splitter is not None
        if self._pending_guided_reasoning_prefix is not None:
            self._pending_glm_reasoning_ids.extend(token_ids)
            token_ids = self._pending_glm_reasoning_ids
            prefix = self.tokenizer.decode(token_ids, skip_special_tokens=False)
            stripped = prefix.lstrip()
            array_tail = (
                stripped[1:].lstrip()
                if self._guided_tool_array and stripped.startswith("[")
                else None
            )
            if (
                not finished
                and (not stripped or array_tail == "" or prefix.endswith("\ufffd"))
                and len(prefix) < self.GUIDED_REASONING_PREFIX_LIMIT
            ):
                return None, "", 0
            self._pending_guided_reasoning_prefix = None
            self._pending_glm_reasoning_ids = []
            if (
                stripped
                and stripped[0] in self._guided_json_start_chars
                and (array_tail is None or array_tail.startswith(("{", "]")))
            ):
                splitter.in_reasoning = False
                splitter.ended = True
        return splitter.split(token_ids, self._incremental_decode, finished=finished)

    def process_output(self, engine_response: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single engine response chunk into an OpenAI SSE choice dict.

        Args:
            engine_response: Dict with ``token_ids`` and optional ``finish_reason``.

        Returns:
            OpenAI choice dict or ``None`` if nothing to emit yet.
        """
        if self._locally_finished:
            return None

        raw_ids = engine_response.get("token_ids")
        token_ids = raw_ids if isinstance(raw_ids, list) else list(raw_ids or [])
        self._generated_token_count += len(token_ids)
        finish_reason = engine_response.get("finish_reason")
        stop_reason = engine_response.get("stop_reason")
        log_probs = engine_response.get("log_probs")
        top_logprobs = engine_response.get("top_logprobs")
        stop_terminated = engine_response.get(
            "stop_terminated", finish_reason == "stop"
        )
        if stop_terminated:
            raw_token_count = len(token_ids)
            token_ids = self._strip_matched_stop_token_ids(list(token_ids), stop_reason)
            retained_token_count = len(token_ids)
            if log_probs is not None and len(log_probs) == raw_token_count:
                log_probs = log_probs[:retained_token_count]
            if top_logprobs is not None and len(top_logprobs) == raw_token_count:
                top_logprobs = top_logprobs[:retained_token_count]

        glm_reasoning = None
        if self._glm_token_reasoning is not None:
            glm_reasoning = self._split_glm_reasoning_tokens(
                token_ids,
                finished=finish_reason is not None,
            )
        delta_text = (
            self._incremental_decode(token_ids, flush=finish_reason is not None)
            if glm_reasoning is None and (token_ids or finish_reason is not None)
            else ""
        )
        openai_logprobs = None
        if log_probs is not None:
            openai_logprobs = self._build_openai_logprobs(
                log_probs, top_logprobs, token_ids
            )
            if openai_logprobs is not None:
                self._pending_logprobs_content.extend(openai_logprobs["content"])
        self._logprob_context_ids = (self._logprob_context_ids + token_ids)[-4:]
        if self.reasoning_parser is None:
            delta_text, locally_finished = self._filter_stop_string_delta(
                delta_text, finish_reason, stop_reason
            )
            if locally_finished:
                finish_reason = "stop"

        if self._is_kimi_k3 and delta_text:
            self._kimi_k3_raw_text_parts.append(delta_text)

        if self._fast_plain_text:
            if delta_text:
                return {
                    "index": 0,
                    "delta": self._with_initial_role({"content": delta_text}),
                    "finish_reason": finish_reason,
                    "logprobs": self._take_pending_logprobs(),
                }
            elif finish_reason:
                return {
                    "index": 0,
                    "delta": self._with_initial_role({}),
                    "finish_reason": finish_reason,
                    "logprobs": self._take_pending_logprobs(),
                }
            return None

        # -- Reasoning parsing --
        reasoning_text = None
        normal_text = delta_text
        if glm_reasoning is not None:
            reasoning_text, normal_text, reasoning_tokens = glm_reasoning
            self._reasoning_token_count += reasoning_tokens
        elif self.reasoning_parser and (delta_text or finish_reason):
            reasoning_text, normal_text, reasoning_tokens = self._parse_reasoning_delta(
                delta_text,
                finish_reason,
                len(token_ids),
            )
            self._reasoning_token_count += reasoning_tokens
        if self.reasoning_parser is not None:
            normal_text = self._filter_answer_stop(normal_text, finish_reason)
            if self.matched_stop is not None:
                finish_reason = "stop"
        if self._is_kimi_k3:
            reasoning_text = _strip_kimi_k3_control_markers(reasoning_text) or None

        # -- Tool call parsing (accumulate deltas) --
        content_text = normal_text
        incremental_tool_deltas: list[dict[str, Any]] = []

        if self.tool_call_parser and normal_text:
            # Accumulate raw text for finish-time re-parse.
            self._tool_text_parts.append(normal_text)

            if self._is_json_array_parser:
                result = self.tool_call_parser.parse_streaming_increment(
                    normal_text, self._sglang_tools
                )
                parsed_text, tool_calls = result.normal_text, result.calls
            else:
                parsed_text, tool_calls = self.tool_call_parser.parse_stream_chunk(
                    normal_text
                )
            content_text = parsed_text
            if self._named_zero_arg_tool is not None:
                content_text = ""

            for tc in tool_calls:
                idx = tc.tool_index
                if idx not in self._tool_call_ids:
                    self._tool_call_ids[idx] = self._tool_call_id(tc.name or "", idx)
                if tc.name:
                    self._tool_call_names[idx] = tc.name
                if tc.parameters:
                    if self._validate_kimi_calls:
                        self._kimi_argument_tails[idx] = check_argument_fragment(
                            self._kimi_argument_tails.get(idx, ""), tc.parameters
                        )
                    self._tool_call_args.setdefault(idx, []).append(tc.parameters)

            # Forced Kimi calls can be reparsed differently at finish. Hold
            # these tool deltas until validation; reasoning still streams.
            if not self._validate_kimi_calls:
                incremental_tool_deltas = self._streaming_tool_deltas(tool_calls)

        if self._is_kimi_k3:
            content_text = _strip_kimi_k3_control_markers(content_text)
        if content_text:
            self._saw_normal_output = True

        # -- Assemble delta --
        delta: dict[str, Any] = {}
        has_content = False

        if content_text:
            delta["content"] = content_text
            has_content = True
        if reasoning_text:
            delta["reasoning_content"] = reasoning_text
            has_content = True
        if incremental_tool_deltas:
            delta["tool_calls"] = incremental_tool_deltas
            has_content = True

        # Argument suffixes recovered by the finish-time re-parse for calls
        # whose identity was already streamed (patch-only emissions).
        arg_patches: dict[int, str] = {}

        # On finish, re-parse the full accumulated text to recover tool
        # calls or arguments that the streaming parser missed.
        #
        # The streaming parser (BaseFormatDetector.parse_streaming_increment)
        # processes at most one event per invocation — a tool name OR an
        # argument diff — and the post-processor calls it once per token
        # batch.  When multiple tool calls arrive together or the complete
        # JSON lands in a single chunk, later calls (or arguments) may
        # never be detected during streaming.
        #
        # The re-parse uses the accumulated text (not the parser's internal
        # _buffer, which is consumed during streaming) and assigns
        # sequential indices to match the OpenAI API convention.  When
        # incremental deltas were already streamed, the re-parse runs in
        # merge mode: it patches argument suffixes for streamed calls and
        # appends calls the streaming parser missed under fresh indices,
        # keeping the streamed indices stable.
        if (
            finish_reason
            and self.tool_call_parser is not None
            and self._tool_text_parts
        ):
            # Purge streaming results that don't match any known tool.
            # When guided decoding is not enforced the streaming parser
            # can misidentify words in the prompt (e.g. a person's name)
            # as function names.  Unknown names were already withheld
            # from the incremental stream, so purging them here can never
            # retract anything the client saw.
            known_names = self._known_tool_names
            if known_names:
                for idx in list(self._tool_call_names):
                    if self._tool_call_names[idx] not in known_names:
                        self._suppressed_tool_indices.add(idx)
                        del self._tool_call_names[idx]
                        self._tool_call_ids.pop(idx, None)
                        self._tool_call_args.pop(idx, None)

            # Discard malformed (non-JSON) argument fragments that the
            # streaming parser accumulated from mixed content.  For calls
            # whose arguments were already streamed the fragments cannot
            # be retracted; log them and let the re-parse below attempt to
            # recover the authoritative arguments and patch the suffix.
            for idx in list(self._tool_call_args):
                combined = "".join(self._tool_call_args[idx])
                if combined:
                    try:
                        json.loads(combined)
                    except (json.JSONDecodeError, ValueError):
                        if idx in self._emitted_tool_names:
                            logger.warning(
                                "Tool call %s was streamed with malformed "
                                "arguments; attempting finish-time recovery",
                                self._tool_call_ids.get(idx),
                            )
                            continue
                        del self._tool_call_args[idx]

            # Complete arguments for observed calls do not prove that every
            # call was observed: a streaming detector can miss an entire later
            # call in a token batch. Reconcile all marked tool-call responses
            # at finish, including when every streamed call is already valid.
            full_text = "".join(self._tool_text_parts)
            # Plain text still skips recovery, avoiding unnecessary parsing
            # and detectors that reject input without tool-call markers.
            should_reparse = bool(full_text) and self.tool_call_parser.has_tool_call(
                full_text
            )

            if should_reparse:
                if self._is_json_array_parser:
                    if (
                        self._named_zero_arg_tool is not None
                        and full_text.strip() == "{}"
                    ):
                        final_calls = [
                            ToolCallItem(
                                tool_index=0,
                                name=self._named_zero_arg_tool,
                                parameters="{}",
                            )
                        ]
                    else:
                        final_calls = _parse_json_array_buffer(full_text)
                    # Secondary fallback: when guided decoding did not
                    # constrain the output (e.g. the backend doesn't
                    # support it), the model may have produced tool calls
                    # in its native format.  Try the model-specific
                    # parser so we don't silently drop them.
                    if (
                        not final_calls
                        and self._tool_call_parser_name
                        and self._sglang_tools
                    ):
                        try:
                            fcp = FunctionCallParser(
                                tools=self._sglang_tools,
                                tool_call_parser=self._tool_call_parser_name,
                                **_parser_tokenizer_kwargs(
                                    FunctionCallParser, self.tokenizer
                                ),
                            )
                            _, final_calls = fcp.parse_non_stream(full_text)
                        except (
                            ValueError,
                            KeyError,
                            json.JSONDecodeError,
                            IndexError,
                        ) as e:
                            # Fallback path: model-native tool-call text is
                            # malformed. Log and return no tool calls rather
                            # than crashing the whole response — the primary
                            # JSON-array path has already failed, and the
                            # normal text is still usable.
                            logger.warning(
                                "Native tool-call fallback parse failed (parser=%r): %s",
                                self._tool_call_parser_name,
                                e,
                            )
                            final_calls = []
                else:
                    _, final_calls = self.tool_call_parser.parse_non_stream(full_text)
                # Filter to known tool names (reuse set from above).
                if known_names:
                    self._suppressed_tool_indices.update(
                        tc.tool_index
                        for tc in final_calls
                        if tc.name not in known_names
                    )
                    final_calls = [tc for tc in final_calls if tc.name in known_names]
                # Re-index sequentially so repeated calls to the same
                # tool get distinct indices (parse_non_stream may assign
                # indices based on the tool-definition position instead).
                if final_calls and not self._emitted_tool_names:
                    # Nothing was streamed (e.g. all tokens arrived in one
                    # batch): the re-parse is authoritative.  Clear
                    # streaming state first so we don't mix a name from
                    # the re-parse with args from streaming at the same
                    # index.
                    self._tool_call_ids.clear()
                    self._tool_call_names.clear()
                    self._tool_call_args.clear()
                    for seq_idx, tc in enumerate(final_calls):
                        self._tool_call_ids[seq_idx] = self._tool_call_id(
                            tc.name or "", seq_idx
                        )
                        if tc.name:
                            self._tool_call_names[seq_idx] = tc.name
                        if tc.parameters:
                            self._tool_call_args[seq_idx] = [tc.parameters]
                elif final_calls:
                    # Merge mode: incremental deltas already went out, so
                    # streamed indices must stay stable.  Match recovered
                    # calls to streamed ones by name (in order) and emit
                    # only the missing argument suffix; calls the
                    # streaming parser missed entirely are appended under
                    # fresh indices.
                    streamed_by_name: dict[str, list[int]] = {}
                    for idx in sorted(self._emitted_tool_names):
                        nm = self._tool_call_names.get(idx)
                        if nm:
                            streamed_by_name.setdefault(nm, []).append(idx)
                    next_idx = max(self._emitted_tool_names) + 1
                    for tc in final_calls:
                        candidates = streamed_by_name.get(tc.name or "")
                        if candidates:
                            idx = candidates.pop(0)
                            final_args = tc.parameters or ""
                            accumulated = "".join(self._tool_call_args.get(idx, []))
                            if (
                                final_args
                                and len(final_args) > len(accumulated)
                                and final_args.startswith(accumulated)
                            ):
                                arg_patches[idx] = final_args[len(accumulated) :]
                                self._tool_call_args[idx] = [final_args]
                            elif final_args and final_args != accumulated:
                                logger.warning(
                                    "Re-parsed arguments for tool call %s do "
                                    "not extend the streamed fragments; "
                                    "keeping the streamed version",
                                    self._tool_call_ids.get(idx),
                                )
                        else:
                            while next_idx in self._tool_call_names:
                                next_idx += 1
                            self._tool_call_ids[next_idx] = self._tool_call_id(
                                tc.name or "", next_idx
                            )
                            if tc.name:
                                self._tool_call_names[next_idx] = tc.name
                            if tc.parameters:
                                self._tool_call_args[next_idx] = [tc.parameters]
                            next_idx += 1

            # Drop incomplete calls only when their identity was never sent.
            # A confirmed name may already be visible while its arguments are
            # buffered; it cannot be retracted if final recovery fails. Keep
            # its identity and tool_calls finish reason, without fabricating
            # arguments for an incomplete model output.
            dropped_names = []
            for idx in list(self._tool_call_names):
                if idx not in self._emitted_tool_names and not "".join(
                    self._tool_call_args.get(idx, [])
                ):
                    dropped_names.append(self._tool_call_names[idx])
                    del self._tool_call_names[idx]
                    self._tool_call_ids.pop(idx, None)
                    self._tool_call_args.pop(idx, None)
            if dropped_names:
                logger.warning(
                    "Dropping incomplete SGLang tool calls with no valid arguments: %s",
                    dropped_names,
                )

        if (
            finish_reason
            and self._named_zero_arg_tool is not None
            and not self._tool_call_names
        ):
            fallback_content = "".join(self._tool_text_parts)
            if fallback_content.strip() != "{}":
                delta["content"] = fallback_content
                has_content = True

        if (
            finish_reason
            and self._is_kimi_k3
            and self.matched_stop is None
            and not self._saw_normal_output
            and not self._tool_call_names
        ):
            recovered_content = _recover_kimi_k3_response(
                "".join(self._kimi_k3_raw_text_parts)
            )
            if recovered_content:
                delta["content"] = recovered_content
                has_content = True
                self._saw_normal_output = True

        # On finish, emit only what the incremental stream has not sent:
        # complete calls recovered by the re-parse (never streamed) and
        # argument suffix patches for streamed calls whose arguments the
        # streaming parser only partially detected.
        if finish_reason and (self._tool_call_names or arg_patches):
            if self._validate_kimi_calls:
                parameters = {
                    tool.function.name: tool.function.parameters for tool in self._sglang_tools
                }
                for idx, name in self._tool_call_names.items():
                    validate_tool_arguments(
                        "".join(self._tool_call_args.get(idx, [])), parameters.get(name)
                    )
            tool_calls_out: list[dict[str, Any]] = []
            for idx in sorted(self._tool_call_names):
                if idx in self._emitted_tool_names:
                    continue  # identity and arguments already streamed
                tool_calls_out.append(
                    {
                        "index": idx,
                        "id": self._tool_call_ids[idx],
                        "type": "function",
                        "function": {
                            "name": self._tool_call_names[idx],
                            "arguments": "".join(self._tool_call_args.get(idx, [])),
                        },
                    }
                )
            for idx in sorted(arg_patches):
                tool_calls_out.append(
                    {"index": idx, "function": {"arguments": arg_patches[idx]}}
                )
            if tool_calls_out:
                # This terminal batch may already contain argument deltas or
                # identities. Preserve them before appending recovery output:
                # _emitted_* tracks constructed deltas, not yet-yielded bytes.
                delta.setdefault("tool_calls", []).extend(tool_calls_out)
                has_content = True

        # An undeclared model-generated call is not a successful empty answer.
        # Keep withholding unknown tools, but surface the failure so callers
        # can retry instead of accepting an empty assistant turn. The processor
        # maps this exception to the standard generation error (also for SSE).
        if (
            finish_reason
            and self._suppressed_tool_indices
            and not self._tool_call_names
            and not self._saw_normal_output
        ):
            raise ValueError(
                "Model generated a tool call not declared in request.tools; "
                "no valid tool call or answer could be returned"
            )

        if (
            self._validate_kimi_calls
            and finish_reason in ("stop", "tool_calls")
            and self.matched_stop is None
            and not self._tool_call_names
        ):
            raise ValueError("Kimi finished without a valid forced tool call")

        # Rewrite finish_reason "stop" → "tool_calls" when tool calls were
        # detected, matching the OpenAI API spec and official SGLang behaviour.
        effective_finish = finish_reason
        if finish_reason == "stop" and self._tool_call_names:
            effective_finish = "tool_calls"

        if has_content or effective_finish:
            return {
                "index": 0,
                "delta": self._with_initial_role(delta if has_content else {}),
                "finish_reason": effective_finish,
                "logprobs": self._take_pending_logprobs(),
            }

        return None
