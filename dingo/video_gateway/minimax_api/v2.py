# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 V2 video_generation, video_regeneration, query, list and delete translators."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.minimax_api.config import MinimaxApiConfig, MinimaxModelRoute
from dingo.video_gateway.minimax_api.media_resolver import MediaSourceResolver
from dingo.video_gateway.models import TaskStatus, VideoTask

_V2_GEN_ALLOWED_KEYS = frozenset(
    {
        "model",
        "content",
        "duration",
        "resolution",
        "ratio",
        "generate_audio",
        "seed",
        "callback_url",
        "aigc_watermark",
        "response_format",
    }
)
_V2_GEN_FLAT_TEXT_KEYS = frozenset(
    {
        "model",
        "prompt",
        "duration",
        "resolution",
        "ratio",
        "generate_audio",
        "seed",
        "callback_url",
        "aigc_watermark",
        "response_format",
    }
)
_V2_REGEN_ALLOWED_KEYS = frozenset(
    {
        "model",
        "source_task_id",
        "resolution",
        "generate_audio",
        "base_video",
        "callback_url",
        "aigc_watermark",
        "response_format",
    }
)
_V2_REGEN_FLAT_TEXT_KEYS = frozenset(
    {
        "model",
        "source_task_id",
        "resolution",
        "generate_audio",
        "callback_url",
        "aigc_watermark",
        "response_format",
    }
)
_VALID_RESOLUTIONS = frozenset({"768P", "1080P", "2K"})
_VALID_REGEN_RESOLUTIONS = frozenset({"1080P", "2K"})
_KEYFRAME_ROLES = frozenset({"first_frame", "last_frame"})
_REFERENCE_ROLES = frozenset({"reference_image", "reference_video", "reference_audio"})
_V2_STATUS_TO_INTERNAL = {
    "queued": {TaskStatus.QUEUED},
    "running": {TaskStatus.DISPATCHING, TaskStatus.IN_PROGRESS, TaskStatus.FINALIZING},
    "succeeded": {TaskStatus.COMPLETED},
    "failed": {TaskStatus.FAILED, TaskStatus.EXPIRED},
    "cancelled": {TaskStatus.CANCELLED},
}


@dataclass(slots=True)
class TranslatedGeneration:
    public_model: str
    fields: dict[str, list[str]]
    uploads: list[UploadedArtifact]
    aigc_watermark: bool = False


@dataclass(slots=True)
class TranslatedRegeneration:
    public_model: str
    fields: dict[str, list[str]]
    uploads: list[UploadedArtifact]
    caption: str | None = None
    generate_sound: bool | None = None
    source_duration_s: int | None = None
    from_source_task: bool = False
    aigc_watermark: bool = False


def parse_bool_strict(value: Any, param: str) -> bool:
    if isinstance(value, bool):
        return value
    raise GatewayError(400, "invalid_boolean", f"{param} must be a boolean", param)


def parse_bool_text(value: str, param: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise GatewayError(400, "invalid_boolean", f"{param} must be a boolean", param)


def parse_int_strict(value: Any, param: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GatewayError(400, "invalid_integer", f"{param} must be an integer", param)
    return value


def parse_int_text(value: str, param: str) -> int:
    try:
        return int(value.strip())
    except ValueError as exc:
        raise GatewayError(400, "invalid_integer", f"{param} must be an integer", param) from exc


def single_text(fields: Mapping[str, list[str]], key: str) -> str | None:
    values = fields.get(key)
    if not values:
        return None
    if len(values) > 1:
        raise GatewayError(400, "duplicate_field", f"{key} may appear only once", key)
    return values[0]


def check_unsupported_flags(
    payload: Mapping[str, Any],
    *,
    ignore_unsupported: bool,
    extra_bool_flags: tuple[str, ...] = (),
    allow_watermark: bool = False,
) -> None:
    callback = payload.get("callback_url")
    if callback is not None:
        if not isinstance(callback, str):
            raise GatewayError(
                400, "invalid_parameter", "callback_url must be a string", "callback_url"
            )
        if callback.strip() and not ignore_unsupported:
            raise GatewayError(
                400,
                "unsupported_parameter",
                "callback_url is not supported in this phase",
                "callback_url",
            )
    bool_flags = extra_bool_flags if allow_watermark else ("aigc_watermark", *extra_bool_flags)
    for flag in bool_flags:
        if flag not in payload or payload[flag] is None:
            continue
        enabled = parse_bool_strict(payload[flag], flag)
        if enabled and not ignore_unsupported:
            raise GatewayError(
                400,
                "unsupported_parameter",
                f"{flag}=true is not supported in this phase",
                flag,
            )


def resolve_aigc_watermark(payload: Mapping[str, Any], *, cfg: MinimaxApiConfig) -> bool:
    if "aigc_watermark" not in payload or payload["aigc_watermark"] is None:
        return False
    requested = parse_bool_strict(payload["aigc_watermark"], "aigc_watermark")
    if requested and not cfg.watermark.enabled:
        if cfg.defaults.ignore_unsupported_flags:
            return False
        raise GatewayError(
            400,
            "unsupported_parameter",
            "aigc_watermark=true is not enabled on this gateway",
            "aigc_watermark",
        )
    return requested


def validate_response_format(value: Any) -> None:
    if value is None:
        return
    if not isinstance(value, str) or value.strip() != "task":
        raise GatewayError(
            400,
            "unsupported_parameter",
            "only response_format='task' is supported; 'flat' is not supported",
            "response_format",
        )


def resolve_public_route(cfg: MinimaxApiConfig, raw_model: Any) -> MinimaxModelRoute:
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise GatewayError(400, "missing_required_field", "model is required", "model")
    public_model = raw_model.strip()
    route = cfg.resolve_model(public_model)
    if route is None:
        raise GatewayError(
            404,
            "model_not_found",
            f"MiniMax API model {public_model!r} is not configured",
            "model",
        )
    return route


def _extract_media_ref(item: Mapping[str, Any], key: str, param: str) -> str:
    nested = item.get(key)
    url: Any = None
    if isinstance(nested, Mapping):
        unknown = sorted(set(nested) - {"url"})
        if unknown:
            raise GatewayError(
                400,
                "unsupported_parameter",
                f"{param}.{key} contains unsupported keys: {', '.join(unknown)}",
                param,
            )
        url = nested.get("url")
    elif isinstance(nested, str):
        url = nested
    elif nested is not None:
        raise GatewayError(
            400, "invalid_media_url", f"{param}.{key} must be an object with 'url'", param
        )
    if not isinstance(url, str) or not url.strip():
        raise GatewayError(
            400,
            "missing_required_field",
            f"{param} requires a non-empty {key}.url",
            param,
        )
    return url


async def translate_v2_generation_json(
    payload: Mapping[str, Any],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
    multipart_parts: Mapping[str, list[UploadedArtifact]] | None = None,
    initial_used_bytes: int = 0,
) -> TranslatedGeneration:
    unknown = sorted(set(payload) - _V2_GEN_ALLOWED_KEYS)
    if unknown:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported parameters: {', '.join(unknown)}",
            unknown[0],
        )
    route = resolve_public_route(cfg, payload.get("model"))
    validate_response_format(payload.get("response_format"))
    check_unsupported_flags(
        payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(payload, cfg=cfg)

    content = payload.get("content")
    if not isinstance(content, list) or not content:
        raise GatewayError(
            400,
            "missing_required_field",
            "content must be a non-empty list",
            "content",
        )

    texts: list[str] = []
    keyframe_items: list[tuple[str, str, str]] = []
    reference_items: list[tuple[str, str, str]] = []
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
            unknown_item = sorted(set(raw_item) - {"type", "image_url", "role"})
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
            url = _extract_media_ref(raw_item, "image_url", param)
            if role == "first_frame":
                if has_first:
                    raise GatewayError(
                        400, "duplicate_role", "first_frame may appear at most once", param
                    )
                has_first = True
                keyframe_items.append((role, url, param))
            elif role == "last_frame":
                if has_last:
                    raise GatewayError(
                        400, "duplicate_role", "last_frame may appear at most once", param
                    )
                has_last = True
                keyframe_items.append((role, url, param))
            else:
                reference_items.append((role, url, param))
            continue

        if item_type == "video_url":
            unknown_item = sorted(set(raw_item) - {"type", "video_url", "role"})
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
            url = _extract_media_ref(raw_item, "video_url", param)
            reference_items.append((role, url, param))
            continue

        if item_type == "audio_url":
            unknown_item = sorted(set(raw_item) - {"type", "audio_url", "role"})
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
            url = _extract_media_ref(raw_item, "audio_url", param)
            reference_items.append((role, url, param))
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
    frame_indices: list[int] | None = None

    if reference_items:
        if route.ref2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_reference",
                f"model {route.public_model!r} is not configured for reference-to-video",
                "model",
            )
        target_model = route.ref2va_model
        for ordinal, (role, url, param) in enumerate(reference_items):
            artifact = await resolver.resolve_url_or_file_id(
                url=url,
                file_id=None,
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
    else:
        if route.fl2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_fl2va",
                f"model {route.public_model!r} is not configured for text/frame-to-video",
                "model",
            )
        target_model = route.fl2va_model
        ordered_keyframes: list[tuple[str, str, str]] = []
        for desired_role in ("first_frame", "last_frame"):
            for entry in keyframe_items:
                if entry[0] == desired_role:
                    ordered_keyframes.append(entry)
        if ordered_keyframes:
            frame_indices = [
                0 if entry[0] == "first_frame" else -1 for entry in ordered_keyframes
            ]
            for ordinal, (_role, url, param) in enumerate(ordered_keyframes):
                artifact = await resolver.resolve_url_or_file_id(
                    url=url,
                    file_id=None,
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

    fields = _build_generation_fields(
        target_model=target_model,
        prompt=texts[0],
        duration=payload.get("duration"),
        resolution=payload.get("resolution"),
        ratio=payload.get("ratio"),
        generate_audio=payload.get("generate_audio"),
        seed=payload.get("seed"),
        frame_indices=frame_indices,
        default_duration=None,
        default_resolution=None,
        default_t2v_ratio=None,
        has_media=bool(uploads),
    )
    return TranslatedGeneration(
        public_model=route.public_model,
        fields=fields,
        uploads=uploads,
        aigc_watermark=aigc_watermark,
    )


async def translate_v2_generation_flat_multipart(
    form_fields: Mapping[str, list[str]],
    multipart_parts: Mapping[str, list[UploadedArtifact]],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    initial_used_bytes: int,
) -> TranslatedGeneration:
    unknown_text = sorted(set(form_fields) - _V2_GEN_FLAT_TEXT_KEYS)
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
    validate_response_format(single_text(form_fields, "response_format"))
    prompt = single_text(form_fields, "prompt")
    if prompt is None or not prompt.strip():
        raise GatewayError(400, "missing_required_field", "prompt is required", "prompt")

    flags_payload: dict[str, Any] = {}
    callback_raw = single_text(form_fields, "callback_url")
    if callback_raw is not None:
        flags_payload["callback_url"] = callback_raw
    watermark_raw = single_text(form_fields, "aigc_watermark")
    if watermark_raw is not None:
        flags_payload["aigc_watermark"] = parse_bool_text(watermark_raw, "aigc_watermark")
    check_unsupported_flags(
        flags_payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(flags_payload, cfg=cfg)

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
    frame_indices: list[int] | None = None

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
        ordered = [*first_parts, *last_parts]
        if ordered:
            frame_indices = [0] * len(first_parts) + [-1] * len(last_parts)
            for ordinal, part in enumerate(ordered):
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

    duration_raw = single_text(form_fields, "duration")
    duration = parse_int_text(duration_raw, "duration") if duration_raw is not None else None
    resolution = single_text(form_fields, "resolution")
    ratio = single_text(form_fields, "ratio")
    audio_raw = single_text(form_fields, "generate_audio")
    generate_audio = parse_bool_text(audio_raw, "generate_audio") if audio_raw is not None else None
    seed_raw = single_text(form_fields, "seed")
    seed = parse_int_text(seed_raw, "seed") if seed_raw is not None else None

    fields = _build_generation_fields(
        target_model=target_model,
        prompt=prompt.strip(),
        duration=duration,
        resolution=resolution.strip() if resolution is not None else None,
        ratio=ratio.strip() if ratio is not None else None,
        generate_audio=generate_audio,
        seed=seed,
        frame_indices=frame_indices,
        default_duration=None,
        default_resolution=None,
        default_t2v_ratio=None,
        has_media=bool(uploads),
    )
    return TranslatedGeneration(
        public_model=route.public_model,
        fields=fields,
        uploads=uploads,
        aigc_watermark=aigc_watermark,
    )


def _build_generation_fields(
    *,
    target_model: str,
    prompt: str,
    duration: Any,
    resolution: Any,
    ratio: Any,
    generate_audio: Any,
    seed: Any,
    frame_indices: list[int] | None,
    default_duration: int | None,
    default_resolution: str | None,
    default_t2v_ratio: str | None,
    has_media: bool,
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

    if resolution is None:
        if default_resolution is None:
            raise GatewayError(
                400, "missing_required_field", "resolution is required", "resolution"
            )
        resolved_resolution = default_resolution
    else:
        if not isinstance(resolution, str) or resolution not in _VALID_RESOLUTIONS:
            raise GatewayError(
                400,
                "invalid_resolution",
                "resolution must be 768P, 1080P, or 2K",
                "resolution",
            )
        resolved_resolution = resolution

    fields: dict[str, list[str]] = {
        "model": [target_model],
        "prompt": [prompt],
        "seconds": [str(resolved_duration)],
        "resolution": [resolved_resolution],
    }

    if ratio is not None:
        if not isinstance(ratio, str) or not ratio.strip():
            raise GatewayError(400, "invalid_ratio", "ratio must be a non-empty string", "ratio")
        fields["ratio"] = [ratio.strip()]
    elif not has_media and default_t2v_ratio is not None:
        fields["ratio"] = [default_t2v_ratio]

    if generate_audio is not None:
        sound = parse_bool_strict(generate_audio, "generate_audio")
        fields["generate_sound"] = ["true" if sound else "false"]
    else:
        fields["generate_sound"] = ["true"]

    if seed is not None:
        seed_int = parse_int_strict(seed, "seed")
        if not 0 <= seed_int <= 2**32 - 1:
            raise GatewayError(
                400, "invalid_seed", "seed must be an unsigned 32-bit integer", "seed"
            )
        fields["seed"] = [str(seed_int)]

    if frame_indices is not None:
        fields["frame_indices"] = [json.dumps(frame_indices)]

    return fields


def _source_task_nominal_duration_s(source_task: VideoTask) -> int | None:
    nominal = source_task.normalized_request.get("_v2_nominal_duration_s")
    if isinstance(nominal, int) and not isinstance(nominal, bool):
        return nominal
    seconds = source_task.normalized_request.get("seconds")
    if seconds is not None and not isinstance(seconds, bool):
        fval = float(seconds)
        if fval.is_integer():
            return int(fval)
    frames = source_task.normalized_request.get("num_frames")
    if isinstance(frames, int) and not isinstance(frames, bool) and frames > 0:
        return frames // 24
    if seconds is not None and not isinstance(seconds, bool):
        return int(round(float(seconds)))
    return None


async def translate_v2_regeneration_json(
    payload: Mapping[str, Any],
    *,
    service,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
    initial_used_bytes: int = 0,
) -> TranslatedRegeneration:
    unknown = sorted(set(payload) - _V2_REGEN_ALLOWED_KEYS)
    if unknown:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported parameters: {', '.join(unknown)}",
            unknown[0],
        )
    route = resolve_public_route(cfg, payload.get("model"))
    if route.regeneration_model is None:
        raise GatewayError(
            400,
            "regeneration_not_supported",
            f"model {route.public_model!r} has no configured regeneration route",
            "model",
        )
    validate_response_format(payload.get("response_format"))
    check_unsupported_flags(
        payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(payload, cfg=cfg)

    resolution = payload.get("resolution")
    if not isinstance(resolution, str) or resolution not in _VALID_REGEN_RESOLUTIONS:
        raise GatewayError(
            400,
            "invalid_resolution",
            "regeneration resolution must be 1080P or 2K",
            "resolution",
        )

    explicit_audio: bool | None = None
    if "generate_audio" in payload and payload["generate_audio"] is not None:
        explicit_audio = parse_bool_strict(payload["generate_audio"], "generate_audio")

    source_task_id = payload.get("source_task_id")
    has_base_video = "base_video" in payload and payload["base_video"] is not None
    if source_task_id is not None and has_base_video:
        raise GatewayError(
            400,
            "conflicting_media_source",
            "provide either source_task_id or base_video, not both",
            "source_task_id",
        )
    if source_task_id is None and not has_base_video:
        raise GatewayError(
            400,
            "missing_required_field",
            "provide source_task_id or base_video",
            "source_task_id",
        )

    caption: str | None = None
    generate_sound: bool | None = explicit_audio
    source_duration_s: int | None = None
    budget = resolver.new_budget(used_bytes=initial_used_bytes)

    if source_task_id is not None:
        if not isinstance(source_task_id, str) or not source_task_id.strip():
            raise GatewayError(
                400, "invalid_source_task_id", "source_task_id must be a non-empty string", "source_task_id"
            )
        artifact, source_task = await resolver.stage_source_task_artifact(
            service,
            source_task_id.strip(),
            upload_root=upload_root,
            field_name="base_video",
        )
        source_prompt = source_task.normalized_request.get("prompt")
        if isinstance(source_prompt, str) and source_prompt.strip():
            caption = source_prompt.strip()
        if generate_sound is None:
            generate_sound = bool(source_task.normalized_request.get("generate_sound", True))
        source_duration_s = _source_task_nominal_duration_s(source_task)
    else:
        raw_bv = payload["base_video"]
        if not isinstance(raw_bv, str) or not raw_bv.strip():
            raise GatewayError(
                400,
                "invalid_source_video",
                "base_video must be a non-empty data URI string",
                "base_video",
            )
        artifact = await resolver.resolve_url_or_file_id(
            url=raw_bv,
            file_id=None,
            ordinal=0,
            field_name="base_video",
            upload_root=upload_root,
            budget=budget,
            param="base_video",
        )

    return TranslatedRegeneration(
        public_model=route.public_model,
        fields={
            "model": [route.regeneration_model],
            "resolution": [resolution],
        },
        uploads=[artifact],
        caption=caption,
        generate_sound=generate_sound,
        source_duration_s=source_duration_s,
        from_source_task=source_task_id is not None,
        aigc_watermark=aigc_watermark,
    )


async def translate_v2_regeneration_flat_multipart(
    form_fields: Mapping[str, list[str]],
    multipart_parts: Mapping[str, list[UploadedArtifact]],
    *,
    service,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
) -> TranslatedRegeneration:
    unknown_text = sorted(set(form_fields) - _V2_REGEN_FLAT_TEXT_KEYS)
    if unknown_text:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported form fields: {', '.join(unknown_text)}",
            unknown_text[0],
        )
    unknown_files = sorted(set(multipart_parts) - {"base_video"})
    if unknown_files:
        raise GatewayError(
            400,
            "unsupported_file_field",
            f"unsupported file fields: {', '.join(unknown_files)}",
            unknown_files[0],
        )
    route = resolve_public_route(cfg, single_text(form_fields, "model"))
    if route.regeneration_model is None:
        raise GatewayError(
            400,
            "regeneration_not_supported",
            f"model {route.public_model!r} has no configured regeneration route",
            "model",
        )
    validate_response_format(single_text(form_fields, "response_format"))
    flags_payload: dict[str, Any] = {}
    callback_raw = single_text(form_fields, "callback_url")
    if callback_raw is not None:
        flags_payload["callback_url"] = callback_raw
    watermark_raw = single_text(form_fields, "aigc_watermark")
    if watermark_raw is not None:
        flags_payload["aigc_watermark"] = parse_bool_text(watermark_raw, "aigc_watermark")
    check_unsupported_flags(
        flags_payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(flags_payload, cfg=cfg)

    resolution_raw = single_text(form_fields, "resolution")
    resolution = resolution_raw.strip() if resolution_raw is not None else None
    if resolution not in _VALID_REGEN_RESOLUTIONS:
        raise GatewayError(
            400,
            "invalid_resolution",
            "regeneration resolution must be 1080P or 2K",
            "resolution",
        )
    audio_raw = single_text(form_fields, "generate_audio")
    generate_sound = parse_bool_text(audio_raw, "generate_audio") if audio_raw is not None else None
    caption: str | None = None
    source_duration_s: int | None = None

    source_task_id = single_text(form_fields, "source_task_id")
    base_videos = list(multipart_parts.get("base_video", ()))
    if source_task_id is not None and base_videos:
        raise GatewayError(
            400,
            "conflicting_media_source",
            "provide either source_task_id or base_video, not both",
            "source_task_id",
        )
    if source_task_id is not None:
        if not source_task_id.strip():
            raise GatewayError(
                400, "invalid_source_task_id", "source_task_id must be a non-empty string", "source_task_id"
            )
        artifact, source_task = await resolver.stage_source_task_artifact(
            service,
            source_task_id.strip(),
            upload_root=upload_root,
            field_name="base_video",
        )
        source_prompt = source_task.normalized_request.get("prompt")
        if isinstance(source_prompt, str) and source_prompt.strip():
            caption = source_prompt.strip()
        if generate_sound is None:
            generate_sound = bool(source_task.normalized_request.get("generate_sound", True))
        source_duration_s = _source_task_nominal_duration_s(source_task)
    else:
        if len(base_videos) != 1:
            raise GatewayError(
                400, "invalid_source_video", "upload exactly one base_video MP4", "base_video"
            )
        part = base_videos[0]
        artifact = UploadedArtifact(
            field_name="base_video",
            ordinal=0,
            filename=part.filename,
            content_type=part.content_type,
            path=part.path,
            size=part.size,
            sha256=part.sha256,
        )

    return TranslatedRegeneration(
        public_model=route.public_model,
        fields={
            "model": [route.regeneration_model],
            "resolution": [resolution],
        },
        uploads=[artifact],
        caption=caption,
        generate_sound=generate_sound,
        source_duration_s=source_duration_s,
        from_source_task=source_task_id is not None,
        aigc_watermark=aigc_watermark,
    )


def v2_status(status: TaskStatus) -> str:
    if status == TaskStatus.QUEUED:
        return "queued"
    if status in {TaskStatus.DISPATCHING, TaskStatus.IN_PROGRESS, TaskStatus.FINALIZING}:
        return "running"
    if status == TaskStatus.COMPLETED:
        return "succeeded"
    if status == TaskStatus.CANCELLED:
        return "cancelled"
    return "failed"


def _v2_video_duration_seconds(task: VideoTask, *, task_type: str) -> int | None:
    nominal = task.normalized_request.get("_v2_nominal_duration_s")
    if isinstance(nominal, int) and not isinstance(nominal, bool):
        return nominal
    if task_type == "regeneration":
        frames = task.normalized_request.get("num_frames")
        if not isinstance(frames, int) or isinstance(frames, bool) or frames <= 0:
            source_media = task.normalized_request.get("source_media") or {}
            frames = source_media.get("frames")
        if isinstance(frames, int) and not isinstance(frames, bool) and frames > 0:
            return frames // 24
        seconds = task.normalized_request.get("seconds")
        if seconds is not None and not isinstance(seconds, bool):
            return int(float(seconds))
        return None
    seconds = task.normalized_request.get("seconds")
    if seconds is not None and not isinstance(seconds, bool):
        return int(round(float(seconds)))
    return None


def _v2_video_usage(
    task: VideoTask, *, task_type: str, duration_s: int | None
) -> dict[str, int]:
    output_seconds = int(duration_s) if duration_s is not None else 0
    if task_type == "regeneration":
        return {
            "total_seconds": output_seconds,
            "input_seconds": 0,
            "output_seconds": output_seconds,
            "input_image_count": 0,
            "input_audio_seconds": 0,
        }
    refs = task.normalized_request.get("reference_metadata") or ()
    input_video_s = 0.0
    input_audio_s = 0.0
    input_image_count = 0
    for entry in refs:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("kind")
        if kind == "image":
            input_image_count += 1
        elif kind == "video":
            dur = entry.get("duration_s")
            if dur is not None and not isinstance(dur, bool):
                input_video_s += float(dur)
        elif kind == "audio":
            dur = entry.get("duration_s")
            if dur is not None and not isinstance(dur, bool):
                input_audio_s += float(dur)
    input_seconds = int(round(input_video_s))
    input_audio_seconds = int(round(input_audio_s))
    return {
        "total_seconds": input_seconds + output_seconds,
        "input_seconds": input_seconds,
        "output_seconds": output_seconds,
        "input_image_count": input_image_count,
        "input_audio_seconds": input_audio_seconds,
    }


def render_v2_task(task: VideoTask, cfg: MinimaxApiConfig) -> dict[str, Any]:
    public = task.public_dict()
    status = v2_status(task.status)
    operation = task.normalized_request.get("operation")
    task_type = "regeneration" if operation in {"sr_only", "regenerate_ic"} else "generation"
    public_model = task.normalized_request.get("_public_model_alias") or task.model
    updated_ms = (
        task.expired_at_ms
        or task.completed_at_ms
        or task.started_at_ms
        or task.assigned_at_ms
        or task.created_at_ms
    )

    body: dict[str, Any] = {
        "id": task.id,
        "model": public_model,
        "status": status,
        "task_type": task_type,
        "modality": "video",
        "created_at": task.created_at_ms // 1000,
        "updated_at": updated_ms // 1000,
    }
    if "resolution" in public:
        body["resolution"] = public["resolution"]
    if "ratio" in public:
        body["ratio"] = public["ratio"]
    duration_s = _v2_video_duration_seconds(task, task_type=task_type)
    if duration_s is not None:
        body["duration"] = duration_s
    width = task.normalized_request.get("width")
    height = task.normalized_request.get("height")
    if width is not None and height is not None:
        body["video_width"] = int(width)
        body["video_height"] = int(height)

    if task.status == TaskStatus.COMPLETED:
        body["content"] = {
            "url": cfg.content_url(task.id),
        }
        body["usage"] = _v2_video_usage(task, task_type=task_type, duration_s=duration_s)
    elif task.status == TaskStatus.EXPIRED:
        body["error"] = {
            "code": "video_expired",
            "message": "video result has expired",
        }
    elif task.status == TaskStatus.FAILED:
        if task.error is not None:
            body["error"] = {
                "code": task.error.code,
                "message": task.error.message,
            }
        else:
            body["error"] = {
                "code": "video_generation_failed",
                "message": "video generation failed",
            }
    return body


def render_v2_query_response(task: VideoTask, cfg: MinimaxApiConfig) -> dict[str, Any]:
    return {
        "task": render_v2_task(task, cfg),
    }


def parse_v2_status_filter(raw: str | None) -> set[TaskStatus] | None:
    if raw is None or not raw.strip():
        return None
    key = raw.strip()
    if key not in _V2_STATUS_TO_INTERNAL:
        raise GatewayError(
            400,
            "invalid_status",
            f"status must be one of {sorted(_V2_STATUS_TO_INTERNAL)}",
            "status",
        )
    return _V2_STATUS_TO_INTERNAL[key]
