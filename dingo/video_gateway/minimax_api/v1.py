# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Legacy MiniMax V1 video_generation, query/video_generation, and files/retrieve translators."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.minimax_api.config import MinimaxApiConfig
from dingo.video_gateway.minimax_api.errors import minimax_status_code, ok_base_resp
from dingo.video_gateway.minimax_api.media_resolver import MediaSourceResolver
from dingo.video_gateway.minimax_api.v2 import (
    TranslatedGeneration,
    _build_generation_fields,
    check_unsupported_flags,
    parse_bool_text,
    parse_int_text,
    resolve_aigc_watermark,
    resolve_public_route,
    single_text,
)
from dingo.video_gateway.models import TaskStatus, VideoTask

_V1_GEN_ALLOWED_KEYS = frozenset(
    {
        "model",
        "prompt",
        "first_frame_image",
        "last_frame_image",
        "subject_reference",
        "duration",
        "resolution",
        "ratio",
        "generate_audio",
        "seed",
        "prompt_optimizer",
        "fast_pretreatment",
        "callback_url",
        "aigc_watermark",
    }
)
_V1_GEN_FLAT_TEXT_KEYS = frozenset(
    {
        "model",
        "prompt",
        "duration",
        "resolution",
        "ratio",
        "generate_audio",
        "seed",
        "prompt_optimizer",
        "fast_pretreatment",
        "callback_url",
        "aigc_watermark",
    }
)


def _extract_v1_image_ref(value: Any, param: str) -> tuple[str | None, str | None]:
    if isinstance(value, str):
        return value, None
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - {"url", "file_id"})
        if unknown:
            raise GatewayError(
                400,
                "unsupported_parameter",
                f"{param} contains unsupported keys: {', '.join(unknown)}",
                param,
            )
        return value.get("url"), value.get("file_id")
    raise GatewayError(
        400, "invalid_media_url", f"{param} must be a data URI/URL string or object", param
    )


def _extract_subject_references(raw: Any) -> list[tuple[str | None, str | None, str]]:
    if not isinstance(raw, list) or not raw:
        raise GatewayError(
            400,
            "invalid_subject_reference",
            "subject_reference must be a non-empty list",
            "subject_reference",
        )
    extracted: list[tuple[str | None, str | None, str]] = []
    for index, item in enumerate(raw):
        param = f"subject_reference[{index}]"
        if not isinstance(item, Mapping):
            raise GatewayError(
                400, "invalid_subject_reference", f"{param} must be an object", param
            )
        ref_type = item.get("type", "character")
        if ref_type != "character":
            raise GatewayError(
                400,
                "invalid_subject_reference",
                f"{param}.type must be 'character'",
                param,
            )
        images = item.get("image")
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list) or not images:
            raise GatewayError(
                400,
                "invalid_subject_reference",
                f"{param}.image must be a non-empty list of image references",
                param,
            )
        for img_idx, image_entry in enumerate(images):
            img_param = f"{param}.image[{img_idx}]"
            url, file_id = _extract_v1_image_ref(image_entry, img_param)
            extracted.append((url, file_id, img_param))
    return extracted


async def translate_v1_generation_json(
    payload: Mapping[str, Any],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver,
    upload_root: Path,
    multipart_parts: Mapping[str, list[UploadedArtifact]] | None = None,
    initial_used_bytes: int = 0,
) -> TranslatedGeneration:
    unknown = sorted(set(payload) - _V1_GEN_ALLOWED_KEYS)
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
        extra_bool_flags=("prompt_optimizer", "fast_pretreatment"),
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(payload, cfg=cfg)

    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise GatewayError(400, "missing_required_field", "prompt is required", "prompt")

    has_first = payload.get("first_frame_image") is not None
    has_last = payload.get("last_frame_image") is not None
    has_subject = payload.get("subject_reference") is not None
    if (has_first or has_last) and has_subject:
        raise GatewayError(
            400,
            "conflicting_media_roles",
            "first_frame_image/last_frame_image cannot be combined with subject_reference",
            "subject_reference",
        )

    budget = resolver.new_budget(used_bytes=initial_used_bytes)
    consumed_parts: set[tuple[str, int]] = set()
    uploads: list[UploadedArtifact] = []
    frame_indices: list[int] | None = None

    if has_subject:
        if route.ref2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_reference",
                f"model {route.public_model!r} is not configured for subject_reference",
                "model",
            )
        target_model = route.ref2va_model
        refs = _extract_subject_references(payload["subject_reference"])
        for ordinal, (url, file_id, param) in enumerate(refs):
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
    else:
        if route.fl2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_fl2va",
                f"model {route.public_model!r} is not configured for text/frame-to-video",
                "model",
            )
        target_model = route.fl2va_model
        keyframes: list[tuple[int, Any, str]] = []
        if has_first:
            keyframes.append((0, payload["first_frame_image"], "first_frame_image"))
        if has_last:
            keyframes.append((-1, payload["last_frame_image"], "last_frame_image"))
        if keyframes:
            frame_indices = [idx for idx, _, _ in keyframes]
            for ordinal, (_idx, raw_ref, param) in enumerate(keyframes):
                url, file_id = _extract_v1_image_ref(raw_ref, param)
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
        prompt=prompt.strip(),
        duration=payload.get("duration"),
        resolution=payload.get("resolution"),
        ratio=payload.get("ratio"),
        generate_audio=payload.get("generate_audio"),
        seed=payload.get("seed"),
        frame_indices=frame_indices,
        default_duration=cfg.defaults.v1_duration,
        default_resolution=cfg.defaults.v1_resolution,
        default_t2v_ratio=cfg.defaults.v1_t2v_ratio,
        has_media=bool(uploads),
    )
    return TranslatedGeneration(
        public_model=route.public_model,
        fields=fields,
        uploads=uploads,
        aigc_watermark=aigc_watermark,
    )


async def translate_v1_generation_flat_multipart(
    form_fields: Mapping[str, list[str]],
    multipart_parts: Mapping[str, list[UploadedArtifact]],
    *,
    cfg: MinimaxApiConfig,
    resolver: MediaSourceResolver | None = None,
    initial_used_bytes: int = 0,
) -> TranslatedGeneration:
    unknown_text = sorted(set(form_fields) - _V1_GEN_FLAT_TEXT_KEYS)
    if unknown_text:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unsupported form fields: {', '.join(unknown_text)}",
            unknown_text[0],
        )
    allowed_files = {
        "first_frame_image",
        "first_frame",
        "last_frame_image",
        "last_frame",
        "subject_reference",
        "reference_image",
    }
    unknown_files = sorted(set(multipart_parts) - allowed_files)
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
    for flag in ("aigc_watermark", "prompt_optimizer", "fast_pretreatment"):
        raw_val = single_text(form_fields, flag)
        if raw_val is not None:
            flags_payload[flag] = parse_bool_text(raw_val, flag)
    check_unsupported_flags(
        flags_payload,
        ignore_unsupported=cfg.defaults.ignore_unsupported_flags,
        extra_bool_flags=("prompt_optimizer", "fast_pretreatment"),
        allow_watermark=True,
    )
    aigc_watermark = resolve_aigc_watermark(flags_payload, cfg=cfg)

    first_parts = list(multipart_parts.get("first_frame_image", ())) + list(
        multipart_parts.get("first_frame", ())
    )
    last_parts = list(multipart_parts.get("last_frame_image", ())) + list(
        multipart_parts.get("last_frame", ())
    )
    subject_parts = list(multipart_parts.get("subject_reference", ())) + list(
        multipart_parts.get("reference_image", ())
    )
    subject_parts.sort(key=lambda item: item.ordinal)

    if len(first_parts) > 1:
        raise GatewayError(
            400, "duplicate_role", "first_frame_image may appear at most once", "first_frame_image"
        )
    if len(last_parts) > 1:
        raise GatewayError(
            400, "duplicate_role", "last_frame_image may appear at most once", "last_frame_image"
        )
    if (first_parts or last_parts) and subject_parts:
        raise GatewayError(
            400,
            "conflicting_media_roles",
            "first_frame_image/last_frame_image cannot be combined with subject_reference",
        )

    budget = resolver.new_budget(used_bytes=initial_used_bytes) if resolver is not None else None
    uploads: list[UploadedArtifact] = []
    frame_indices: list[int] | None = None
    if subject_parts:
        if route.ref2va_model is None:
            raise GatewayError(
                400,
                "model_does_not_support_reference",
                f"model {route.public_model!r} is not configured for subject_reference",
                "model",
            )
        target_model = route.ref2va_model
        for ordinal, part in enumerate(subject_parts):
            converted = UploadedArtifact(
                field_name="input_references",
                ordinal=ordinal,
                filename=part.filename,
                content_type=part.content_type,
                path=part.path,
                size=part.size,
                sha256=part.sha256,
            )
            if resolver is not None and budget is not None:
                converted = await resolver.maybe_transcode_image(
                    converted, budget=budget, param=part.field_name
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
                if resolver is not None and budget is not None:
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
        default_duration=cfg.defaults.v1_duration,
        default_resolution=cfg.defaults.v1_resolution,
        default_t2v_ratio=cfg.defaults.v1_t2v_ratio,
        has_media=bool(uploads),
    )
    return TranslatedGeneration(
        public_model=route.public_model,
        fields=fields,
        uploads=uploads,
        aigc_watermark=aigc_watermark,
    )


def v1_status(status: TaskStatus) -> str:
    if status == TaskStatus.QUEUED:
        return "Queueing"
    if status in {TaskStatus.DISPATCHING, TaskStatus.IN_PROGRESS, TaskStatus.FINALIZING}:
        return "Processing"
    if status == TaskStatus.COMPLETED:
        return "Success"
    return "Fail"


def render_v1_query_response(task: VideoTask) -> dict[str, Any]:
    status = v1_status(task.status)
    payload: dict[str, Any] = {
        "task_id": task.id,
        "status": status,
    }
    if task.status == TaskStatus.COMPLETED:
        payload["file_id"] = task.id
        width = task.normalized_request.get("width")
        height = task.normalized_request.get("height")
        if width is not None and height is not None:
            payload["video_width"] = int(width)
            payload["video_height"] = int(height)
        payload["base_resp"] = ok_base_resp()
    elif task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.EXPIRED}:
        if task.status == TaskStatus.EXPIRED:
            msg = "video result has expired"
            code = minimax_status_code(410, "video_expired")
        elif task.status == TaskStatus.CANCELLED:
            msg = "video task was cancelled"
            code = minimax_status_code(400, "cancelled")
        elif task.error is not None:
            msg = task.error.message
            code = minimax_status_code(500, task.error.code)
        else:
            msg = "video generation failed"
            code = minimax_status_code(500, "video_generation_failed")
        payload["base_resp"] = {"status_code": code, "status_msg": msg}
    else:
        payload["base_resp"] = ok_base_resp()
    return payload


def render_v1_file_retrieve_response(task: VideoTask, cfg: MinimaxApiConfig) -> dict[str, Any]:
    if task.status == TaskStatus.EXPIRED:
        raise GatewayError(410, "video_expired", "video result has expired")
    if task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}:
        raise GatewayError(422, "video_generation_failed", f"video task is {task.status.value}")
    if task.status != TaskStatus.COMPLETED or task.result_path is None:
        raise GatewayError(409, "video_not_ready", "video result is not ready")
    created_at = (task.completed_at_ms or task.created_at_ms) // 1000
    return {
        "file": {
            "file_id": task.id,
            "bytes": int(task.result_bytes or 0),
            "created_at": created_at,
            "filename": f"{task.id}.mp4",
            "purpose": "video_generation",
            "download_url": cfg.content_url(task.id),
        },
        "base_resp": ok_base_resp(),
    }
