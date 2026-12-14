# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 V2 ContextIR (/v2/h3_context_ir) request/response translators."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.context_ir.models import ContextIRTask
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.form_parser import ParsedMultipart
from dingo.video_gateway.minimax_api.config import MinimaxApiConfig
from dingo.video_gateway.minimax_api.errors import ok_base_resp
from dingo.video_gateway.minimax_api.media_resolver import MediaSourceResolver
from dingo.video_gateway.minimax_api.v2 import (
    _extract_media_ref,
    check_unsupported_flags,
    parse_bool_strict,
    parse_bool_text,
    parse_int_strict,
    parse_int_text,
    resolve_public_route,
    single_text,
)

_V2_CIR_ALLOWED_KEYS = frozenset(
    {
        "model",
        "content",
        "duration",
        "ratio",
        "callback_url",
        # Optional Dingo ContextIR pass-through extensions
        "creativity",
        "dialogue",
        "silent",
        "context_ir_seed",
    }
)
_V2_CIR_FLAT_TEXT_KEYS = frozenset(
    {
        "model",
        "prompt",
        "duration",
        "ratio",
        "callback_url",
        "creativity",
        "dialogue",
        "silent",
        "context_ir_seed",
    }
)
_V2_CIR_STATUS_TO_INTERNAL = {
    "queued": {"queued"},
    "running": {"in_progress", "running", "dispatching"},
    "succeeded": {"completed"},
    "failed": {"failed", "expired"},
    "cancelled": {"cancelled"},
}


@dataclass(slots=True)
class TranslatedContextIR:
    public_model: str
    parsed: ParsedMultipart


def _append_extension_fields(
    fields: dict[str, list[str]],
    *,
    creativity: Any = None,
    dialogue: Any = None,
    silent: Any = None,
    context_ir_seed: Any = None,
) -> None:
    if creativity is not None:
        if not isinstance(creativity, str) or not creativity.strip():
            raise GatewayError(
                400, "invalid_creativity", "creativity must be a non-empty string", "creativity"
            )
        fields["creativity"] = [creativity.strip()]
    if dialogue is not None:
        if isinstance(dialogue, str):
            fields["dialogue"] = [dialogue]
        elif isinstance(dialogue, list):
            fields["dialogue"] = [json.dumps(dialogue, ensure_ascii=False)]
        else:
            raise GatewayError(
                400, "invalid_dialogue", "dialogue must be a JSON array", "dialogue"
            )
    if silent is not None:
        if isinstance(silent, str):
            silent_val = parse_bool_text(silent, "silent")
        else:
            silent_val = parse_bool_strict(silent, "silent")
        fields["silent"] = ["true" if silent_val else "false"]
    if context_ir_seed is not None:
        if isinstance(context_ir_seed, str):
            seed_val = parse_int_text(context_ir_seed, "context_ir_seed")
        else:
            seed_val = parse_int_strict(context_ir_seed, "context_ir_seed")
        fields["context_ir_seed"] = [str(seed_val)]


def _build_context_ir_fields(
    *,
    target_model: str,
    prompt: str,
    duration: Any,
    ratio: Any,
    reference_options: list[dict[str, Any]],
    default_duration: int | None,
    creativity: Any = None,
    dialogue: Any = None,
    silent: Any = None,
    context_ir_seed: Any = None,
) -> dict[str, list[str]]:
    if duration is None:
        if default_duration is None:
            raise GatewayError(
                400, "missing_required_field", "duration is required", "duration"
            )
        resolved_duration = default_duration
    else:
        resolved_duration = parse_int_strict(duration, "duration")
    if not 4 <= resolved_duration <= 15:
        raise GatewayError(
            400, "invalid_duration", "duration must be an integer between 4 and 15", "duration"
        )

    fields: dict[str, list[str]] = {
        "model": [target_model],
        "prompt": [prompt],
        "seconds": [str(resolved_duration)],
    }
    if ratio is not None:
        if not isinstance(ratio, str) or not ratio.strip():
            raise GatewayError(400, "invalid_ratio", "ratio must be a non-empty string", "ratio")
        fields["ratio"] = [ratio.strip()]
    if reference_options:
        fields["reference_options"] = [json.dumps(reference_options, ensure_ascii=False)]

    _append_extension_fields(
        fields,
        creativity=creativity,
        dialogue=dialogue,
        silent=silent,
        context_ir_seed=context_ir_seed,
    )
    return fields


async def translate_v2_context_ir_json(
    payload: Mapping[str, Any],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
    multipart_parts: Mapping[str, list[UploadedArtifact]] | None = None,
    initial_used_bytes: int = 0,
) -> TranslatedContextIR:
    unknown = sorted(set(payload) - _V2_CIR_ALLOWED_KEYS)
    if unknown:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported parameters: {', '.join(unknown)}",
            unknown[0],
        )
    route = resolve_public_route(cfg, payload.get("model"))
    check_unsupported_flags(
        payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )

    content = payload.get("content")
    if not isinstance(content, list) or not content:
        raise GatewayError(
            400,
            "missing_required_field",
            "content must be a non-empty list",
            "content",
        )

    texts: list[str] = []
    # (role, url, file_id, param, note, soundtrack_policy)
    keyframe_items: list[tuple[str, str | None, str | None, str, str | None]] = []
    reference_items: list[tuple[str, str | None, str | None, str, str | None, str | None]] = []
    has_first = False
    has_last = False

    for index, raw_item in enumerate(content):
        param = f"content[{index}]"
        if not isinstance(raw_item, Mapping):
            raise GatewayError(400, "invalid_content", f"{param} must be an object", param)
        item_type = raw_item.get("type")
        if item_type == "text":
            unknown_item = sorted(set(raw_item) - {"type", "text"})
            if unknown_item:
                raise GatewayError(
                    400,
                    "unsupported_parameter",
                    f"{param} contains unsupported keys: {', '.join(unknown_item)}",
                    param,
                )
            text = raw_item.get("text")
            if not isinstance(text, str) or not text.strip():
                raise GatewayError(
                    400, "invalid_prompt", f"{param}.text must be a non-empty string", param
                )
            texts.append(text.strip())
            continue

        if item_type == "image_url":
            unknown_item = sorted(set(raw_item) - {"type", "image_url", "role", "file_id", "note"})
            if unknown_item:
                raise GatewayError(
                    400,
                    "unsupported_parameter",
                    f"{param} contains unsupported keys: {', '.join(unknown_item)}",
                    param,
                )
            role = raw_item.get("role")
            if role is None:
                if reference_items or has_first:
                    raise GatewayError(
                        400,
                        "missing_required_field",
                        f"{param}.role is required (first_frame, last_frame, or reference_image)",
                        param,
                    )
                role = "first_frame"
            if role not in {"first_frame", "last_frame", "reference_image"}:
                raise GatewayError(
                    400,
                    "invalid_role",
                    f"{param}.role must be first_frame, last_frame, or reference_image",
                    param,
                )
            note = raw_item.get("note")
            if note is not None and not isinstance(note, str):
                raise GatewayError(400, "invalid_reference_options", f"{param}.note must be a string", param)
            url, file_id = _extract_media_ref(raw_item, "image_url", param)
            if role == "first_frame":
                if has_first:
                    raise GatewayError(
                        400, "duplicate_role", "first_frame may appear at most once", param
                    )
                has_first = True
                keyframe_items.append((role, url, file_id, param, note))
            elif role == "last_frame":
                if has_last:
                    raise GatewayError(
                        400, "duplicate_role", "last_frame may appear at most once", param
                    )
                has_last = True
                keyframe_items.append((role, url, file_id, param, note))
            else:
                reference_items.append((role, url, file_id, param, note, None))
            continue

        if item_type == "video_url":
            unknown_item = sorted(
                set(raw_item) - {"type", "video_url", "role", "file_id", "note", "soundtrack_policy"}
            )
            if unknown_item:
                raise GatewayError(
                    400,
                    "unsupported_parameter",
                    f"{param} contains unsupported keys: {', '.join(unknown_item)}",
                    param,
                )
            role = raw_item.get("role", "reference_video")
            if role != "reference_video":
                raise GatewayError(
                    400,
                    "invalid_role",
                    f"{param}.role for video_url must be reference_video",
                    param,
                )
            note = raw_item.get("note")
            if note is not None and not isinstance(note, str):
                raise GatewayError(400, "invalid_reference_options", f"{param}.note must be a string", param)
            policy = raw_item.get("soundtrack_policy")
            if policy is not None and not isinstance(policy, str):
                raise GatewayError(
                    400,
                    "invalid_soundtrack_policy",
                    f"{param}.soundtrack_policy must be a string",
                    param,
                )
            url, file_id = _extract_media_ref(raw_item, "video_url", param)
            reference_items.append((role, url, file_id, param, note, policy))
            continue

        if item_type == "audio_url":
            unknown_item = sorted(set(raw_item) - {"type", "audio_url", "role", "file_id", "note"})
            if unknown_item:
                raise GatewayError(
                    400,
                    "unsupported_parameter",
                    f"{param} contains unsupported keys: {', '.join(unknown_item)}",
                    param,
                )
            role = raw_item.get("role", "reference_audio")
            if role != "reference_audio":
                raise GatewayError(
                    400,
                    "invalid_role",
                    f"{param}.role for audio_url must be reference_audio",
                    param,
                )
            note = raw_item.get("note")
            if note is not None and not isinstance(note, str):
                raise GatewayError(400, "invalid_reference_options", f"{param}.note must be a string", param)
            url, file_id = _extract_media_ref(raw_item, "audio_url", param)
            reference_items.append((role, url, file_id, param, note, None))
            continue

        raise GatewayError(
            400,
            "invalid_content_type",
            f"{param}.type must be text, image_url, video_url, or audio_url",
            param,
        )

    if len(texts) != 1:
        raise GatewayError(
            400,
            "invalid_prompt",
            "content must contain exactly one non-empty text prompt item",
            "content",
        )
    if keyframe_items and reference_items:
        raise GatewayError(
            400,
            "conflicting_media_roles",
            "first_frame/last_frame cannot be mixed with reference_image/reference_video/reference_audio",
            "content",
        )

    budget = resolver.new_budget(used_bytes=initial_used_bytes)
    consumed_parts: set[tuple[str, int]] = set()
    uploads: list[UploadedArtifact] = []
    reference_options: list[dict[str, Any]] = []

    if reference_items:
        if route.ref2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_reference",
                f"model {route.public_model!r} is not configured for reference-to-video",
                "model",
            )
        target_model = route.ref2va_model
        for ordinal, (role, url, file_id, param, note, policy) in enumerate(reference_items):
            artifact = await resolver.resolve_url_or_file_id(
                url=url,
                file_id=file_id,
                ordinal=ordinal,
                field_name="input_references",
                upload_root=upload_root,
                budget=budget,
                param=param,
                multipart_parts=multipart_parts,
                consumed_parts=consumed_parts,
            )
            if role == "reference_image":
                artifact = await resolver.maybe_transcode_image(
                    artifact, budget=budget, param=param
                )
            elif role == "reference_audio":
                artifact = await resolver.maybe_transcode_audio(
                    artifact, budget=budget, param=param
                )
            uploads.append(artifact)
            # Intentionally omit "role" on Ref2VA so role_stated stays False and
            # open-h3-ir intent_resolution can infer voice_timbre/bgm,
            # edit_source/motion_reference, and soundtrack_policy from prompt prose.
            opt: dict[str, Any] = {"index": ordinal}
            if note is not None:
                opt["note"] = note
            if policy is not None:
                opt["soundtrack_policy"] = policy
            if len(opt) > 1:
                reference_options.append(opt)
    else:
        if route.fl2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_fl2va",
                f"model {route.public_model!r} is not configured for text/frame-to-video",
                "model",
            )
        target_model = route.fl2va_model
        ordered_keyframes: list[tuple[str, str | None, str | None, str, str | None]] = []
        for desired_role in ("first_frame", "last_frame"):
            for entry in keyframe_items:
                if entry[0] == desired_role:
                    ordered_keyframes.append(entry)
        for ordinal, (role, url, file_id, param, note) in enumerate(ordered_keyframes):
            artifact = await resolver.resolve_url_or_file_id(
                url=url,
                file_id=file_id,
                ordinal=ordinal,
                field_name="input_references",
                upload_root=upload_root,
                budget=budget,
                param=param,
                multipart_parts=multipart_parts,
                consumed_parts=consumed_parts,
            )
            artifact = await resolver.maybe_transcode_image(
                artifact, budget=budget, param=param
            )
            uploads.append(artifact)
            opt = {
                "index": ordinal,
                "role": "frame_anchor_first" if role == "first_frame" else "frame_anchor_last",
            }
            if note is not None:
                opt["note"] = note
            reference_options.append(opt)

    if multipart_parts is not None:
        unused = [
            name
            for name, items in multipart_parts.items()
            for item in items
            if (name, item.ordinal) not in consumed_parts
        ]
        if unused:
            raise GatewayError(
                400,
                "unused_multipart_file",
                f"uploaded multipart file parts were not referenced in payload: {', '.join(sorted(set(unused)))}",
                unused[0],
            )

    fields = _build_context_ir_fields(
        target_model=target_model,
        prompt=texts[0],
        duration=payload.get("duration"),
        ratio=payload.get("ratio"),
        reference_options=reference_options,
        default_duration=cfg.defaults.v2_duration,
        creativity=payload.get("creativity"),
        dialogue=payload.get("dialogue"),
        silent=payload.get("silent"),
        context_ir_seed=payload.get("context_ir_seed"),
    )
    total_bytes = sum(item.size for item in uploads)
    return TranslatedContextIR(
        public_model=route.public_model,
        parsed=ParsedMultipart(
            fields=fields,
            uploads=uploads,
            upload_root=upload_root,
            total_bytes=total_bytes,
        ),
    )


async def translate_v2_context_ir_flat_multipart(
    form_fields: Mapping[str, list[str]],
    multipart_parts: Mapping[str, list[UploadedArtifact]],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
    initial_used_bytes: int,
) -> TranslatedContextIR:
    unknown_text = sorted(set(form_fields) - _V2_CIR_FLAT_TEXT_KEYS)
    if unknown_text:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported form fields: {', '.join(unknown_text)}",
            unknown_text[0],
        )
    allowed_file_fields = {
        "first_frame",
        "first_frame_image",
        "last_frame",
        "last_frame_image",
        "reference_image",
        "reference_video",
        "reference_audio",
    }
    unknown_files = sorted(set(multipart_parts) - allowed_file_fields)
    if unknown_files:
        raise GatewayError(
            400,
            "unsupported_file_field",
            f"unsupported file fields: {', '.join(unknown_files)}",
            unknown_files[0],
        )

    route = resolve_public_route(cfg, single_text(form_fields, "model"))
    prompt = single_text(form_fields, "prompt")
    if prompt is None or not prompt.strip():
        raise GatewayError(400, "missing_required_field", "prompt is required", "prompt")

    flags_payload: dict[str, Any] = {}
    callback_raw = single_text(form_fields, "callback_url")
    if callback_raw is not None:
        flags_payload["callback_url"] = callback_raw
    check_unsupported_flags(
        flags_payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )

    first_parts = list(multipart_parts.get("first_frame", ())) + list(
        multipart_parts.get("first_frame_image", ())
    )
    last_parts = list(multipart_parts.get("last_frame", ())) + list(
        multipart_parts.get("last_frame_image", ())
    )
    if len(first_parts) > 1:
        raise GatewayError(400, "duplicate_role", "first_frame may appear at most once", "first_frame")
    if len(last_parts) > 1:
        raise GatewayError(400, "duplicate_role", "last_frame may appear at most once", "last_frame")

    ref_parts = (
        list(multipart_parts.get("reference_image", ()))
        + list(multipart_parts.get("reference_video", ()))
        + list(multipart_parts.get("reference_audio", ()))
    )
    ref_parts.sort(key=lambda item: item.ordinal)

    if (first_parts or last_parts) and ref_parts:
        raise GatewayError(
            400,
            "conflicting_media_roles",
            "first_frame/last_frame cannot be mixed with reference_image/reference_video/reference_audio",
        )

    budget = resolver.new_budget(used_bytes=initial_used_bytes)
    uploads: list[UploadedArtifact] = []
    reference_options: list[dict[str, Any]] = []

    if ref_parts:
        if route.ref2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_reference",
                f"model {route.public_model!r} is not configured for reference-to-video",
                "model",
            )
        target_model = route.ref2va_model
        for ordinal, part in enumerate(ref_parts):
            converted = UploadedArtifact(
                field_name="input_references",
                ordinal=ordinal,
                filename=part.filename,
                content_type=part.content_type,
                path=part.path,
                size=part.size,
                sha256=part.sha256,
            )
            if part.field_name == "reference_image":
                converted = await resolver.maybe_transcode_image(
                    converted, budget=budget, param="reference_image"
                )
            elif part.field_name == "reference_audio":
                converted = await resolver.maybe_transcode_audio(
                    converted, budget=budget, param="reference_audio"
                )
            uploads.append(converted)
    else:
        if route.fl2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_fl2va",
                f"model {route.public_model!r} is not configured for text/frame-to-video",
                "model",
            )
        target_model = route.fl2va_model
        ordered: list[tuple[str, UploadedArtifact]] = [
            ("frame_anchor_first", part) for part in first_parts
        ] + [("frame_anchor_last", part) for part in last_parts]
        for ordinal, (anchor_role, part) in enumerate(ordered):
            converted = UploadedArtifact(
                field_name="input_references",
                ordinal=ordinal,
                filename=part.filename,
                content_type=part.content_type,
                path=part.path,
                size=part.size,
                sha256=part.sha256,
            )
            converted = await resolver.maybe_transcode_image(
                converted, budget=budget, param=part.field_name
            )
            uploads.append(converted)
            reference_options.append({"index": ordinal, "role": anchor_role})

    duration_raw = single_text(form_fields, "duration")
    duration = parse_int_text(duration_raw, "duration") if duration_raw is not None else None
    ratio = single_text(form_fields, "ratio")
    fields = _build_context_ir_fields(
        target_model=target_model,
        prompt=prompt.strip(),
        duration=duration,
        ratio=ratio.strip() if ratio is not None else None,
        reference_options=reference_options,
        default_duration=cfg.defaults.v2_duration,
        creativity=single_text(form_fields, "creativity"),
        dialogue=single_text(form_fields, "dialogue"),
        silent=single_text(form_fields, "silent"),
        context_ir_seed=single_text(form_fields, "context_ir_seed"),
    )
    total_bytes = sum(item.size for item in uploads)
    return TranslatedContextIR(
        public_model=route.public_model,
        parsed=ParsedMultipart(
            fields=fields,
            uploads=uploads,
            upload_root=upload_root,
            total_bytes=total_bytes,
        ),
    )


def v2_context_ir_status(status: str) -> str:
    if status == "queued":
        return "queued"
    if status in {"in_progress", "running", "dispatching"}:
        return "running"
    if status == "completed":
        return "succeeded"
    if status == "cancelled":
        return "cancelled"
    return "failed"


def parse_v2_context_ir_status_filter(raw: str | None) -> set[str] | None:
    if raw is None or not raw.strip():
        return None
    key = raw.strip()
    if key not in _V2_CIR_STATUS_TO_INTERNAL:
        raise GatewayError(
            400,
            "invalid_status",
            f"status must be one of {sorted(_V2_CIR_STATUS_TO_INTERNAL)}",
            "status",
        )
    return _V2_CIR_STATUS_TO_INTERNAL[key]


def render_v2_context_ir_task(
    task: ContextIRTask,
    public_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    status = v2_context_ir_status(task.status)
    updated_ms = (
        task.expired_at_ms
        or task.terminal_at_ms
        or task.started_at_ms
        or task.created_at_ms
    )
    body: dict[str, Any] = {
        "id": task.id,
        "model": task.public_model_alias or task.model,
        "status": status,
        "task_type": "h3_context_ir",
        "created_at": task.created_at_ms // 1000,
        "updated_at": updated_ms // 1000,
    }
    if task.status == "completed" and public_payload is not None:
        if isinstance(public_payload.get("content"), Mapping):
            body["content"] = dict(public_payload["content"])
        if isinstance(public_payload.get("generation_parameters"), Mapping):
            body["generation_parameters"] = dict(public_payload["generation_parameters"])
        warnings = public_payload.get("warnings")
        if isinstance(warnings, list) and warnings:
            body["warnings"] = list(warnings)
    elif task.status == "expired":
        body["error"] = {
            "code": "context_ir_expired",
            "message": "compiler task has expired",
        }
    elif task.status == "failed":
        if isinstance(task.error, Mapping):
            body["error"] = {
                "code": str(task.error.get("code") or "context_ir_failed"),
                "message": str(task.error.get("message") or "context_ir compilation failed"),
            }
        else:
            body["error"] = {
                "code": "context_ir_failed",
                "message": "context_ir compilation failed",
            }
    if task.usage is not None:
        body["usage"] = dict(task.usage)
    return body


def render_v2_context_ir_query_response(
    task: ContextIRTask,
    public_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task": render_v2_context_ir_task(task, public_payload),
        "base_resp": ok_base_resp(),
    }
