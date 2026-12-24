# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 FL2VA/Ref2VA request and response compatibility adapter."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dingo.common.video_sr_timings import normalize_sr_timings
from dingo.common.video_result_file import (
    normalize_output_frame_count,
    validate_descriptor,
)
from dingo.common.video_super_resolution import SR_PAYLOAD_KEY, H3_SR_PROFILE_V2, H3_SR_PROFILE_V3
from dingo.common.h3_reference_order import group_references
from dingo.common.video_timing_schemas import normalize_model_execution
from dingo.video_gateway.adapters.base import UploadedArtifact, WorkerVideoResult
from dingo.video_gateway.adapters.h3_output_policy import (
    H3OutputPlan,
    H3_SR_BASE_SIZES,
    H3_SR_V3_PRESETS,
    plan_h3_output,
)
from dingo.video_gateway.adapters.h3_resolution import (
    BASE_CANVASES, RESOLUTION_CANVASES, classify_resolution, plan_fl2va_adaptive, restore_sr_plan,
)
from dingo.video_gateway.adapters.h3_shape import (
    align_frame_count,
    relative_ratio_error,
    resolve_output_shape,
)
from dingo.video_gateway.config import PoolConfig
from dingo.video_gateway.errors import GatewayError, worker_execution_error

_IMAGE_TYPE_ALIASES = {
    "image/jpeg": "image/jpeg",
    "image/jpg": "image/jpeg",
    "image/png": "image/png",
    "image/webp": "image/webp",
}
_VIDEO_TYPE_ALIASES = {
    "video/mp4": "video/mp4",
    "video/quicktime": "video/quicktime",
}
_AUDIO_TYPE_ALIASES = {
    "audio/wav": "audio/wav",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
}
_GENERIC_BINARY_TYPES = {"", "application/octet-stream", "binary/octet-stream"}
_MEDIA_TIMING_ENABLED = os.environ.get("DINGO_VIDEO_MEDIA_TIMING") == "1"
_LOGGER = logging.getLogger(__name__)


def _record_media_timing(
    timings: dict[str, Any] | None, stage: str, started: float
) -> None:
    if timings is not None:
        timings[f"{stage}_s"] = round(time.perf_counter() - started, 6)


@contextmanager
def _open_artifact_metadata(path: Path, timings: dict[str, Any] | None = None):
    """Avoid pixel reconstruction while probing indexed H.264/AAC results.

    This is metadata validation, not a full bitstream/decode integrity scan.
    Incomplete/unsupported metadata falls back to the original probe. Restore
    normal decode settings before callers can use the frame-count fallback.
    """
    import av

    container = None
    try:
        try:
            started = time.perf_counter()
            try:
                container = av.open(str(path), options={"skip_frame": "all"})
            finally:
                _record_media_timing(timings, "indexed_open", started)
            started = time.perf_counter()
            videos = list(container.streams.video)
            audios = list(container.streams.audio)
            complete = (
                len(videos) == 1
                and len(container.streams) == len(videos) + len(audios)
                and videos[0].codec_context.name == "h264"
                and bool(videos[0].codec_context.extradata)
                and videos[0].width > 0
                and videos[0].height > 0
                and bool(videos[0].average_rate)
                and int(videos[0].frames or 0) > 0
                and all(
                    a.codec_context.name == "aac"
                    and a.codec_context.extradata
                    and a.duration
                    and a.time_base
                    for a in audios
                )
            )
            _record_media_timing(timings, "indexed_metadata", started)
        except av.error.FFmpegError:
            complete = False
        if timings is not None:
            timings["indexed_fast_path"] = complete
        if not complete:
            if container is not None:
                started = time.perf_counter()
                container.close()
                _record_media_timing(timings, "indexed_close", started)
            started = time.perf_counter()
            try:
                container = av.open(str(path))
            finally:
                _record_media_timing(timings, "fallback_open", started)
        else:
            started = time.perf_counter()
            for stream in container.streams:
                stream.codec_context.options.pop("skip_frame", None)
                stream.codec_context.skip_frame = "DEFAULT"
            _record_media_timing(timings, "decode_flags_reset", started)
        yield container
    finally:
        if container is not None:
            started = time.perf_counter()
            container.close()
            _record_media_timing(timings, "container_close", started)


_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"}
_ALLOWED_FIELDS = {
    "model",
    "prompt",
    "seconds",
    "size",
    "resolution",
    "ratio",
    "width",
    "height",
    "num_frames",
    "fps",
    "steps",
    "num_inference_steps",
    "guidance_scale",
    "seed",
    "negative_prompt",
    "response_format",
    "output_format",
    "task",
    "frame_indices",
    "flow_shift",
    "audio_flow_shift",
    "aspect_ratio",
    "short_edge",
    "num_outputs_per_prompt",
    "extra_params",
    "user",
    "generate_sound",
}
_KNOWN_UNSUPPORTED_FIELDS = {
    "start_time_seconds",
    "quality",
    "guidance_scale_2",
    "boundary_ratio",
    "true_cfg_scale",
    "sound_duration",
    "frame_interpolation",
    "lora",
    "image_reference",
    "video_reference",
    "audio_reference",
}
_FL2VA_MAX_RATIO_ERROR = 0.03
_MAX_PROMPT_BYTES = 32 * 1024
_MAX_IMAGE_BYTES = 30 * 1024 * 1024
_MAX_VIDEO_BYTES = 50 * 1024 * 1024
_MAX_AUDIO_BYTES = 15 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _MediaProbe:
    kind: str
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration_s: float | None = None
    content_type: str | None = None


@dataclass(frozen=True, slots=True)
class _MiniMaxH3Limits:
    max_prompt_bytes: int = _MAX_PROMPT_BYTES
    max_image_bytes: int = _MAX_IMAGE_BYTES
    max_video_bytes: int = _MAX_VIDEO_BYTES
    max_audio_bytes: int = _MAX_AUDIO_BYTES


_LIMIT_HARD_CAPS = {
    "max_prompt_bytes": _MAX_PROMPT_BYTES,
    "max_image_bytes": _MAX_IMAGE_BYTES,
    "max_video_bytes": _MAX_VIDEO_BYTES,
    "max_audio_bytes": _MAX_AUDIO_BYTES,
}


def _one(
    fields: Mapping[str, list[str]], key: str, *, required: bool = False
) -> str | None:
    values = fields.get(key, [])
    if len(values) > 1:
        raise GatewayError(400, "duplicate_field", f"{key} may appear only once", key)
    if not values:
        if required:
            raise GatewayError(400, "missing_required_field", f"{key} is required", key)
        return None
    value = values[0].strip()
    if required and not value:
        raise GatewayError(400, "missing_required_field", f"{key} is required", key)
    return value


def _integer(value: str | None, key: str, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise GatewayError(
            400, "invalid_integer", f"{key} must be an integer", key
        ) from exc


def _number(value: str | None, key: str, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        result = float(value)
    except ValueError as exc:
        raise GatewayError(
            400, "invalid_number", f"{key} must be a number", key
        ) from exc
    if not math.isfinite(result):
        raise GatewayError(400, "invalid_number", f"{key} must be finite", key)
    return result


def _boolean_value(value: str | None, key: str, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise GatewayError(400, "invalid_boolean", f"{key} must be true or false", key)


def _extra_number(value: Any, key: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise GatewayError(400, "invalid_number", f"{key} must be a number", key)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise GatewayError(
            400, "invalid_number", f"{key} must be a number", key
        ) from exc
    if not math.isfinite(result):
        raise GatewayError(400, "invalid_number", f"{key} must be finite", key)
    return result


def _coalesce(
    direct: Any, extra: Mapping[str, Any], key: str, *, param: str | None = None
) -> Any:
    if direct is not None and key in extra:
        raise GatewayError(
            400,
            "conflicting_parameter",
            f"{param or key} was provided both directly and in extra_params",
            param or key,
        )
    return direct if direct is not None else extra.get(key)


def _parse_dimensions(fields: Mapping[str, list[str]]) -> tuple[int, int]:
    size = _one(fields, "size")
    width = _integer(_one(fields, "width"), "width")
    height = _integer(_one(fields, "height"), "height")
    if (width is None) != (height is None):
        raise GatewayError(
            400,
            "incomplete_size",
            "width and height must be provided together",
            "size",
        )
    if size is not None and width is not None:
        raise GatewayError(
            400,
            "conflicting_size",
            "provide either size or width and height, not both",
            "size",
        )
    if size is not None:
        try:
            size_width, size_height = (int(part) for part in size.lower().split("x", 1))
        except (ValueError, TypeError) as exc:
            raise GatewayError(
                400, "invalid_size", "size must use WIDTHxHEIGHT", "size"
            ) from exc
        width, height = size_width, size_height
    elif width is None or height is None:
        raise GatewayError(
            400,
            "missing_size",
            "provide size or both width and height",
            "size",
        )
    assert width is not None and height is not None
    return width, height


def _parse_size(
    fields: Mapping[str, list[str]], *, sr_profile: str | None = None
) -> tuple[int, int]:
    width, height = _parse_dimensions(fields)
    try:
        plan_h3_output(width, height, sr_profile=sr_profile)
    except ValueError as exc:
        raise GatewayError(
            400,
            "invalid_size",
            str(exc),
            "size",
        ) from exc
    return width, height


def _resolve_request_shape(fields, probes, *, workflow, sr_profile, allow_ref2va_adaptive=False):
    resolution = _one(fields, "resolution")
    ratio = _one(fields, "ratio")
    legacy_ratio = _one(fields, "aspect_ratio")
    if resolution is not None and resolution not in RESOLUTION_CANVASES:
        raise GatewayError(400, "invalid_resolution", "resolution must be 768P, 1080P or 2K", "resolution")
    if ratio is not None and ratio not in (*RESOLUTION_CANVASES["768P"], "adaptive"):
        raise GatewayError(400, "invalid_aspect_ratio", "ratio is not supported", "ratio")
    if ratio is not None and legacy_ratio is not None and ratio != legacy_ratio:
        raise GatewayError(400, "conflicting_parameter", "ratio and aspect_ratio must agree", "ratio")
    requested_ratio = ratio if ratio is not None else legacy_ratio
    explicit = any(_one(fields, key) is not None for key in ("size", "width", "height"))
    if workflow == "ref2va" and allow_ref2va_adaptive and not explicit and requested_ratio in (None, "adaptive"):
        source = next((p for kind in ("video", "image") for p in probes if p.kind == kind), None)
        if source is None:
            requested_ratio = "16:9"  # Reference combination validation rejects audio-only.
        else:
            source_ratio = source.width / source.height
            requested_ratio = min(
                BASE_CANVASES,
                key=lambda name: relative_ratio_error(*BASE_CANVASES[name], source_ratio),
            )
    adaptive = requested_ratio == "adaptive" or (not explicit and requested_ratio is None and workflow == "fl2va" and probes)
    if adaptive:
        if workflow != "fl2va" or not probes or any(p.kind != "image" for p in probes):
            raise GatewayError(400, "unsupported_adaptive_ratio", "adaptive requires FL2VA keyframe images; Ref2VA requires a concrete ratio", "ratio")
        if not explicit:
            first = probes[0]
            assert first.width is not None and first.height is not None
            if resolution is None:
                raise GatewayError(400, "missing_size", "provide resolution for FL2VA adaptive dimensions", "size")
            try:
                plan = plan_fl2va_adaptive(
                    first.width, first.height, resolution, sr_profile=sr_profile
                )
            except ValueError as exc:
                raise GatewayError(400, "reference_aspect_ratio_mismatch", str(exc), "ratio") from exc
            return plan.output_width, plan.output_height, plan
        if len({(p.width, p.height) for p in probes}) != 1:
            raise GatewayError(400, "reference_shape_mismatch", "FL2VA keyframe images must have identical dimensions", "input_references")
        # Match actual delivery geometry, including nominal rounded aspect ratios.
        canvases = RESOLUTION_CANVASES[resolution or "768P"]
        source_ratio = probes[0].width / probes[0].height
        requested_ratio = min(canvases, key=lambda name: relative_ratio_error(*canvases[name], source_ratio))
        if not explicit and relative_ratio_error(*canvases[requested_ratio], source_ratio) > _FL2VA_MAX_RATIO_ERROR:
            raise GatewayError(400, "reference_aspect_ratio_mismatch", "no preset matches the keyframe aspect ratio within 3%; provide a compatible image or explicit size", "ratio")
    if explicit:
        width, height = _parse_size(fields, sr_profile=sr_profile)
    else:
        if resolution is None:
            raise GatewayError(400, "missing_size", "provide size, width and height, or resolution with a concrete/adaptive ratio", "size")
        if requested_ratio not in RESOLUTION_CANVASES[resolution]:
            raise GatewayError(400, "invalid_aspect_ratio", "a concrete ratio is required without FL2VA keyframes", "ratio")
        width, height = RESOLUTION_CANVASES[resolution][requested_ratio]
    try:
        plan = plan_h3_output(width, height, requested_aspect_ratio=requested_ratio, sr_profile=sr_profile)
    except ValueError as exc:
        raise GatewayError(400, "invalid_aspect_ratio", str(exc), "ratio" if ratio is not None else "aspect_ratio") from exc
    if resolution is not None and classify_resolution(width, height, super_resolution=plan.sr_profile is not None) != resolution:
        raise GatewayError(400, "conflicting_resolution", "explicit size does not belong to the requested resolution tier", "resolution")
    return width, height, plan



def _resolve_compilation_shape(fields, probes, *, workflow):
    """Choose compiler-local geometry without consulting generation/SR configuration.

    Resolution is a checked compatibility input. Only aspect semantics affect
    compilation; physical delivery dimensions are decided by video generation.
    """
    resolution = _one(fields, "resolution")
    ratio, alias = _one(fields, "ratio"), _one(fields, "aspect_ratio")
    if resolution is not None and resolution not in RESOLUTION_CANVASES:
        raise GatewayError(400, "invalid_resolution", "resolution must be 768P, 1080P or 2K", "resolution")
    for value in (ratio, alias):
        if value is not None and value not in (*BASE_CANVASES, "adaptive"):
            raise GatewayError(400, "invalid_aspect_ratio", "ratio is not supported", "ratio")
    if ratio is not None and alias is not None and ratio != alias:
        raise GatewayError(400, "conflicting_parameter", "ratio and aspect_ratio must agree", "ratio")
    requested = ratio if ratio is not None else alias
    explicit = any(_one(fields, key) is not None for key in ("size", "width", "height"))
    if explicit:
        width, height = _parse_dimensions(fields)
        known = next((name for canvases in RESOLUTION_CANVASES.values()
                      for name, size in canvases.items() if size == (width, height)), None)
        if known is not None:
            if requested not in (None, "adaptive", known):
                raise GatewayError(400, "invalid_aspect_ratio", "ratio conflicts with the supplied size", "ratio")
            width, height = BASE_CANVASES[known]
            return width, height, H3OutputPlan(width, height, width, height, known), False
        try:
            shape = resolve_output_shape(width, height,
                requested_aspect_ratio=None if requested == "adaptive" else requested)
        except ValueError as exc:
            raise GatewayError(400, "invalid_size", str(exc), "size") from exc
        return width, height, H3OutputPlan(width, height, width, height, shape.aspect_ratio), False

    if workflow == "fl2va" and probes:
        # The documented ContextIR first/last-frame contract always follows the
        # image; a supplied valid concrete ratio is ignored in this workflow.
        if any(p.kind != "image" for p in probes):
            raise GatewayError(400, "invalid_reference_type", "FL2VA requires image keyframes", "input_references")
        plan = plan_fl2va_adaptive(probes[0].width, probes[0].height, "768P", sr_profile=None)
        return plan.output_width, plan.output_height, plan, True

    if workflow == "ref2va" and requested in (None, "adaptive"):
        # Deterministic local policy: prefer the first video, then first image.
        # The hosted implementation's complete adaptive algorithm is not public.
        source = next((p for kind in ("video", "image") for p in probes if p.kind == kind), None)
        if source is None:
            requested = "16:9"  # Existing reference validation checks combinations.
        else:
            source_ratio = source.width / source.height
            requested = min(BASE_CANVASES, key=lambda name: relative_ratio_error(*BASE_CANVASES[name], source_ratio))
    if requested not in BASE_CANVASES:
        raise GatewayError(400, "invalid_aspect_ratio", "a concrete ratio is required for text-to-video compilation", "ratio")
    width, height = BASE_CANVASES[requested]
    return width, height, H3OutputPlan(width, height, width, height, requested), False


def _stream_duration(container: Any, stream: Any) -> float:
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        import av

        return float(container.duration / av.time_base)
    return 0.0


def _iso_bmff_brands(header: bytes) -> set[bytes]:
    if len(header) < 16 or header[4:8] != b"ftyp":
        return set()
    brands = {header[8:12]}
    brands.update(
        header[offset : offset + 4] for offset in range(16, len(header) - 3, 4)
    )
    return brands


def _sniff_content_type(header: bytes) -> str | None:
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    if header.startswith(b"RIFF") and header[8:12] == b"WAVE":
        return "audio/wav"
    brands = _iso_bmff_brands(header)
    if not brands:
        return None
    if brands & {b"avif", b"avis"}:
        return None
    if brands & _HEIF_BRANDS:
        if brands & {b"heic", b"heix", b"hevc", b"hevx"}:
            return "image/heic"
        return "image/heif"
    if b"qt  " in brands:
        return "video/quicktime"
    return "video/mp4"


def _canonical_content_type(upload: UploadedArtifact, header: bytes) -> str:
    declared = upload.content_type.lower().split(";", 1)[0].strip()
    aliases = {
        **_IMAGE_TYPE_ALIASES,
        **_VIDEO_TYPE_ALIASES,
        **_AUDIO_TYPE_ALIASES,
    }
    canonical_declared = aliases.get(declared)
    detected = _sniff_content_type(header)
    if declared in _GENERIC_BINARY_TYPES:
        if detected is None:
            raise GatewayError(
                415,
                "unsupported_media_format",
                "reference media format could not be identified",
                upload.field_name,
            )
        return detected
    if canonical_declared is None:
        raise GatewayError(
            415,
            "unsupported_media_format",
            f"unsupported reference content type: {upload.content_type}",
            upload.field_name,
        )
    if detected is None:
        raise GatewayError(
            415,
            "media_type_mismatch",
            "reference MIME and file signature do not match",
            upload.field_name,
        )
    if canonical_declared != detected:
        raise GatewayError(
            415,
            "media_type_mismatch",
            "reference MIME and file signature do not match",
            upload.field_name,
        )
    return canonical_declared


def _validate_image_dimensions(
    width: int, height: int, upload: UploadedArtifact
) -> None:
    try:
        from PIL import Image

        max_pixels = int(Image.MAX_IMAGE_PIXELS or 89_478_485)
    except ImportError:
        max_pixels = 89_478_485
    if width <= 0 or height <= 0 or width * height > max_pixels:
        raise GatewayError(
            400,
            "invalid_reference_image",
            "reference image dimensions exceed the safe decode limit",
            upload.field_name,
        )
    if min(width, height) < 256 or max(width, height) > 5760:
        raise GatewayError(
            400,
            "invalid_reference_image",
            "reference image dimensions must each be between 256 and 5760",
            upload.field_name,
        )
    if not 0.4 <= width / height <= 2.5:
        raise GatewayError(
            400,
            "invalid_reference_image",
            "reference image aspect ratio must be between 0.4 and 2.5",
            upload.field_name,
        )


def _validate_reference_audio_codec(
    codec_name: str | None, upload: UploadedArtifact
) -> None:
    if codec_name is None or not codec_name.startswith("pcm_"):
        raise GatewayError(
            415,
            "unsupported_media_format",
            "reference WAV audio codec must be PCM",
            upload.field_name,
        )


def _probe_image(
    upload: UploadedArtifact,
    content_type: str,
    max_image_bytes: int,
) -> _MediaProbe:
    if upload.size > max_image_bytes:
        raise GatewayError(
            413,
            "file_too_large",
            f"image exceeds {max_image_bytes} bytes",
            upload.field_name,
        )
    try:
        from PIL import Image

        with Image.open(upload.path) as image:
            image.verify()
        with Image.open(upload.path) as image:
            width, height = image.size
    except Exception as exc:
        raise GatewayError(
            400, "invalid_media", "image could not be decoded", upload.field_name
        ) from exc
    _validate_image_dimensions(width, height, upload)
    return _MediaProbe("image", width=width, height=height, content_type=content_type)


def _probe_av(upload: UploadedArtifact, kind: str, content_type: str) -> _MediaProbe:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(
            "MiniMax-H3 reference validation requires the video-gateway optional extra"
        ) from exc
    try:
        with av.open(str(upload.path)) as container:
            if kind == "video":
                streams = list(container.streams.video)
                if not streams:
                    raise ValueError("missing video stream")
                stream = streams[0]
                if next(container.decode(stream), None) is None:
                    raise ValueError("video stream has no decodable frames")
                if stream.codec_context.name not in {"h264", "hevc"}:
                    raise GatewayError(
                        415,
                        "unsupported_media_format",
                        "reference video codec must be H.264 or H.265",
                        upload.field_name,
                    )
                for audio_stream in container.streams.audio:
                    if audio_stream.codec_context.name != "aac":
                        raise GatewayError(
                            415,
                            "unsupported_media_format",
                            "reference video audio codec must be AAC",
                            upload.field_name,
                        )
                fps = float(stream.average_rate) if stream.average_rate else 0.0
                return _MediaProbe(
                    kind,
                    width=int(stream.width),
                    height=int(stream.height),
                    fps=fps,
                    duration_s=_stream_duration(container, stream),
                    content_type=content_type,
                )
            streams = list(container.streams.audio)
            if not streams:
                raise ValueError("missing audio stream")
            _validate_reference_audio_codec(streams[0].codec_context.name, upload)
            if next(container.decode(streams[0]), None) is None:
                raise ValueError("audio stream has no decodable frames")
            return _MediaProbe(
                kind,
                duration_s=_stream_duration(container, streams[0]),
                content_type=content_type,
            )
    except GatewayError:
        raise
    except Exception as exc:
        raise GatewayError(
            400, "invalid_media", f"{kind} could not be decoded", upload.field_name
        ) from exc


def _probe_upload(upload: UploadedArtifact, limits: _MiniMaxH3Limits) -> _MediaProbe:
    with upload.path.open("rb") as stream:
        header = stream.read(64)
    content_type = _canonical_content_type(upload, header)
    if content_type in set(_IMAGE_TYPE_ALIASES.values()):
        return _probe_image(upload, content_type, limits.max_image_bytes)
    if content_type in set(_VIDEO_TYPE_ALIASES.values()):
        if upload.size > limits.max_video_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                f"video exceeds {limits.max_video_bytes} bytes",
                upload.field_name,
            )
        probe = _probe_av(upload, "video", content_type)
        if (
            probe.width is None
            or probe.height is None
            or not (256 <= probe.width <= 5760 and 256 <= probe.height <= 5760)
        ):
            raise GatewayError(
                400,
                "invalid_reference_video",
                "reference video dimensions must each be between 256 and 5760",
                upload.field_name,
            )
        if not 0.4 <= probe.width / probe.height <= 2.5:
            raise GatewayError(
                400,
                "invalid_reference_video",
                "reference video aspect ratio must be between 0.4 and 2.5",
                upload.field_name,
            )
        if probe.fps is None or not (23.976 - 0.01 <= probe.fps <= 60.0 + 0.01):
            raise GatewayError(
                400,
                "invalid_reference_video",
                "reference video FPS must be between 23.976 and 60",
                upload.field_name,
            )
        if probe.duration_s is None or not 2.0 <= probe.duration_s <= 15.0:
            raise GatewayError(
                400,
                "invalid_reference_video",
                "reference video duration must be between 2 and 15 seconds",
                upload.field_name,
            )
        return probe
    if content_type in set(_AUDIO_TYPE_ALIASES.values()):
        if upload.size > limits.max_audio_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                f"audio exceeds {limits.max_audio_bytes} bytes",
                upload.field_name,
            )
        probe = _probe_av(upload, "audio", content_type)
        if probe.duration_s is None or not 2.0 <= probe.duration_s <= 15.0:
            raise GatewayError(
                400,
                "invalid_reference_audio",
                "reference audio duration must be between 2 and 15 seconds",
                upload.field_name,
            )
        return probe
    raise GatewayError(
        415,
        "unsupported_media_format",
        f"unsupported reference content type: {upload.content_type}",
        upload.field_name,
    )


def _data_url(
    path: Path, content_type: str, *, expected_bytes: int, expected_sha256: str
) -> str:
    payload = path.read_bytes()
    if len(payload) != expected_bytes:
        raise RuntimeError("persisted reference size changed before Worker dispatch")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise RuntimeError(
            "persisted reference checksum changed before Worker dispatch"
        )
    return f"data:{content_type.split(';', 1)[0]};base64," + base64.b64encode(
        payload
    ).decode("ascii")


class _MiniMaxH3WorkerStreamConsumer:
    """Keep only the unique terminal MiniMax-H3 response."""

    def __init__(self) -> None:
        self._terminal: Mapping[str, Any] | None = None

    def consume(self, chunk: Any) -> None:
        if isinstance(chunk, str):
            try:
                chunk = json.loads(chunk)
            except json.JSONDecodeError:
                return
        if not isinstance(chunk, Mapping):
            return
        if chunk.get("status") not in {"completed", "failed", "cancelled"}:
            return
        if self._terminal is not None:
            raise RuntimeError("Worker returned multiple terminal responses")
        self._terminal = chunk

    def finish(self) -> WorkerVideoResult:
        terminal = self._terminal
        if terminal is None:
            raise RuntimeError("Worker stream ended without a terminal response")
        # Transfer ownership out of the consumer.  In particular, do not keep
        # the terminal mapping (and its potentially large Base64 MP4) alive
        # while the Gateway validates and publishes the decoded artifact.
        self._terminal = None
        if terminal.get("status") == "failed":
            raise worker_execution_error(terminal.get("error"))
        data = terminal.get("data")
        if (
            terminal.get("status") != "completed"
            or not isinstance(data, list)
            or len(data) != 1
        ):
            raise RuntimeError(
                "Worker response must contain exactly one completed video"
            )
        first = data[0]
        if not isinstance(first, Mapping):
            raise TypeError("Worker video data has an invalid shape")
        output_format = str(first.get("output_format") or "")
        b64_json = first.get("b64_json")
        artifact = first.get("artifact")
        if artifact is not None:
            artifact = validate_descriptor(artifact)
            if b64_json is not None or output_format != "mp4":
                raise RuntimeError("ambiguous binary Worker result")
            b64_json = ""
        elif output_format != "mp4" or not isinstance(b64_json, str) or not b64_json:
            raise RuntimeError("Worker must return output_format=mp4 with b64_json")
        inference_time_raw = terminal.get("inference_time_s")
        inference_time = (
            float(inference_time_raw) if inference_time_raw is not None else None
        )
        if inference_time is not None and (
            not math.isfinite(inference_time) or inference_time < 0
        ):
            raise RuntimeError("Worker returned an invalid inference_time_s")
        stage_durations_raw = terminal.get("stage_durations")
        stage_durations: dict[str, float] | None = None
        if stage_durations_raw is not None:
            if not isinstance(stage_durations_raw, Mapping):
                raise RuntimeError("Worker returned invalid stage_durations")
            stage_durations = {}
            for name, raw_duration in stage_durations_raw.items():
                if not isinstance(name, str) or isinstance(raw_duration, bool):
                    raise RuntimeError("Worker returned invalid stage_durations")
                try:
                    duration = float(raw_duration)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        "Worker returned invalid stage_durations"
                    ) from exc
                if not math.isfinite(duration) or duration < 0:
                    raise RuntimeError("Worker returned invalid stage_durations")
                stage_durations[name] = duration
        return WorkerVideoResult(
            b64_json=b64_json,
            artifact=artifact,
            output_format=output_format,
            inference_time_s=inference_time,
            stage_durations=stage_durations,
            model_execution=normalize_model_execution(terminal.get("model_execution")),
            super_resolution_timings=normalize_sr_timings(terminal.get("super_resolution_timings")),
            output_num_frames=normalize_output_frame_count(
                terminal.get("output_num_frames")
            ),
        )


class MiniMaxH3VideoAdapter:
    """Translate stable external multipart requests to the current H3 wire shape."""

    def __init__(self, pool: PoolConfig) -> None:
        if pool.adapter.workflow not in {"fl2va", "ref2va", "combined"}:
            raise ValueError(
                "minimax_h3 workflow must be 'fl2va', 'ref2va', or 'combined'"
            )
        self.pool = pool
        self.workflow = pool.adapter.workflow
        self.options = dict(pool.adapter.options)
        missing_media_dependencies = [
            name
            for name, module in (("Pillow", "PIL"), ("PyAV", "av"))
            if importlib.util.find_spec(module) is None
        ]
        if missing_media_dependencies:
            raise RuntimeError(
                "MiniMax-H3 video Gateway requires ai-dingo[video-gateway]; "
                "missing " + ", ".join(missing_media_dependencies)
            )
        supported_options = {
            "flow_shift",
            "audio_flow_shift",
            "validate_media",
            "max_encoded_reference_bytes",
            "limits",
            "super_resolution",
            "reference_transport",
            "shared_storage_id",
            "model_workflows",
        }
        unknown_options = sorted(set(self.options) - supported_options)
        if unknown_options:
            raise ValueError(
                "unknown MiniMax-H3 adapter options: " + ", ".join(unknown_options)
            )
        if self.workflow == "combined":
            mapping = self.options.get("model_workflows")
            if not isinstance(mapping, Mapping) or set(mapping) != set(pool.served_models):
                raise ValueError(
                    "minimax_h3 combined workflow requires model_workflows matching served_models"
                )
            if not all(value in {"fl2va", "ref2va"} for value in mapping.values()):
                raise ValueError(
                    "minimax_h3 model_workflows values must be 'fl2va' or 'ref2va'"
                )
        elif "model_workflows" in self.options:
            raise ValueError(
                "minimax_h3 model_workflows is only valid when workflow is 'combined'"
            )
        transport = self.options.get("reference_transport", "inline")
        if transport not in {"inline", "shared_files_v1"}:
            raise ValueError("unsupported H3 reference transport")
        if transport == "shared_files_v1" and (self.pool.execution_mode != "detached" or not isinstance(self.options.get("shared_storage_id"), str) or not 1 <= len(self.options["shared_storage_id"]) <= 160):
            raise ValueError("shared H3 inputs require detached mode and storage identity")
        # Media-content reads can exhibit large shared-filesystem tails. Keep
        # them opt-in; descriptor/path/stat/size publication checks remain in
        # the artifact store when this is disabled.
        if not isinstance(self.options.setdefault("validate_media", False), bool):
            raise TypeError("MiniMax-H3 validate_media must be a boolean")
        raw_limits = self.options.get("limits", {})
        if not isinstance(raw_limits, Mapping):
            raise TypeError("MiniMax-H3 adapter limits must be a mapping")
        unknown_limits = sorted(set(raw_limits) - set(_LIMIT_HARD_CAPS))
        if unknown_limits:
            raise ValueError(
                "unknown MiniMax-H3 adapter limits: " + ", ".join(unknown_limits)
            )
        configured_limits: dict[str, int] = {}
        for name, hard_cap in _LIMIT_HARD_CAPS.items():
            value = raw_limits.get(name, hard_cap)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"MiniMax-H3 {name} must be a positive integer")
            if value > hard_cap:
                raise ValueError(
                    f"MiniMax-H3 {name} may not exceed adapter capability {hard_cap}"
                )
            configured_limits[name] = value
        self.limits = _MiniMaxH3Limits(**configured_limits)
        max_encoded = self.options.get("max_encoded_reference_bytes", 384 * 1024 * 1024)
        if (
            not isinstance(max_encoded, int)
            or isinstance(max_encoded, bool)
            or max_encoded <= 0
        ):
            raise ValueError(
                "MiniMax-H3 max_encoded_reference_bytes must be a positive integer"
            )
        flow_shift = float(self.options.get("flow_shift", 12.0))
        audio_flow_shift = float(self.options.get("audio_flow_shift", 3.0))
        if flow_shift != 12.0 or audio_flow_shift != 3.0:
            raise ValueError(
                "MiniMax-H3 requires flow_shift=12.0 and audio_flow_shift=3.0"
            )

    @property
    def max_encoded_reference_bytes(self) -> int:
        return int(self.options.get("max_encoded_reference_bytes", 384 * 1024 * 1024))

    def capabilities(
        self, *, max_result_bytes: int, model: str | None = None
    ) -> dict[str, Any]:
        workflow = (
            self.pool.workflow_for_model(model)
            if self.workflow == "combined"
            else self.workflow
        )
        supports_reference_media = workflow == "ref2va"
        capabilities = {
            "workflow": workflow,
            "image_formats": ["jpeg", "png", "webp"],
            "video_formats": ["mp4", "mov"] if supports_reference_media else [],
            "audio_formats": ["wav"] if supports_reference_media else [],
            "max_prompt_bytes": self.limits.max_prompt_bytes,
            "max_image_bytes": self.limits.max_image_bytes,
            "max_video_bytes": (
                self.limits.max_video_bytes if supports_reference_media else 0
            ),
            "max_audio_bytes": (
                self.limits.max_audio_bytes if supports_reference_media else 0
            ),
            "max_result_bytes": max_result_bytes,
            "max_outputs_per_prompt": 1,
            "max_references": 2 if workflow == "fl2va" else 12,
        }
        presets = {}
        for tier, canvases in RESOLUTION_CANVASES.items():
            admitted = {}
            for ratio, (width, height) in canvases.items():
                try:
                    plan_h3_output(width, height, sr_profile=self.pool.sr_profile)
                except ValueError:
                    continue
                admitted[ratio] = f"{width}x{height}"
            if admitted:
                presets[tier] = admitted
        capabilities["resolution_presets"] = presets
        capabilities["supports_adaptive_ratio"] = workflow == "fl2va"
        if self.pool.sr_profile:
            capabilities["super_resolution"] = {
                "profile": self.pool.sr_profile,
                "output_sizes": [f"{w}x{h}" for w, h in (H3_SR_V3_PRESETS if self.pool.sr_profile == H3_SR_PROFILE_V3 else [(1800, 1080), (2400, 1440)] if self.pool.sr_profile == H3_SR_PROFILE_V2 else H3_SR_BASE_SIZES)],
                "requires_ready_worker": True,
            }
        return capabilities

    def estimate_encoded_reference_bytes(
        self, manifest: Sequence[Mapping[str, Any]]
    ) -> int:
        return sum(((int(entry["bytes"]) + 2) // 3) * 4 for entry in manifest)

    def normalize_request(
        self,
        fields: Mapping[str, list[str]],
        uploads: Sequence[UploadedArtifact],
        public_model: str,
        *,
        _compiling: bool = False,
        allow_ref2va_adaptive: bool = False,
    ) -> dict[str, Any]:
        unknown = sorted(set(fields) - _ALLOWED_FIELDS - _KNOWN_UNSUPPORTED_FIELDS)
        if unknown:
            raise GatewayError(
                400,
                "unsupported_parameter",
                f"unsupported parameters: {', '.join(unknown)}",
                unknown[0],
            )
        recognized_unsupported = sorted(set(fields) & _KNOWN_UNSUPPORTED_FIELDS)
        if recognized_unsupported:
            raise GatewayError(
                400,
                "unsupported_parameter",
                f"unsupported parameters: {', '.join(recognized_unsupported)}",
                recognized_unsupported[0],
            )
        reference_fields = {upload.field_name for upload in uploads}
        if {"input_reference", "input_references"} <= reference_fields:
            raise GatewayError(
                400,
                "conflicting_reference_fields",
                "input_reference and input_references cannot be used together",
                "input_reference",
            )
        if sum(upload.field_name == "input_reference" for upload in uploads) > 1:
            raise GatewayError(
                400,
                "duplicate_field",
                "input_reference accepts only one file; use input_references for many",
                "input_reference",
            )
        for upload in uploads:
            if upload.field_name not in {"input_reference", "input_references"}:
                raise GatewayError(
                    400,
                    "unsupported_file_field",
                    f"unsupported file field: {upload.field_name}",
                    upload.field_name,
                )

        prompt = _one(fields, "prompt", required=True)
        model = _one(fields, "model")
        assert prompt is not None
        if len(prompt.encode("utf-8")) > self.limits.max_prompt_bytes:
            raise GatewayError(
                400,
                "prompt_too_long",
                f"prompt must not exceed {self.limits.max_prompt_bytes} UTF-8 bytes",
                "prompt",
            )
        if model is not None and model != public_model:
            raise GatewayError(
                400, "model_mismatch", "model changed while parsing", "model"
            )

        extra_raw = _one(fields, "extra_params")
        extra: dict[str, Any] = {}
        if extra_raw:
            try:
                decoded = json.loads(extra_raw)
            except json.JSONDecodeError as exc:
                raise GatewayError(
                    400,
                    "invalid_extra_params",
                    "extra_params must be JSON",
                    "extra_params",
                ) from exc
            if not isinstance(decoded, dict):
                raise GatewayError(
                    400,
                    "invalid_extra_params",
                    "extra_params must be a JSON object",
                    "extra_params",
                )
            allowed_extra = {
                "task",
                "duration",
                "frame_indices",
                "flow_shift",
                "audio_flow_shift",
            }
            unknown_extra = sorted(set(decoded) - allowed_extra)
            if unknown_extra:
                raise GatewayError(
                    400,
                    "unsupported_parameter",
                    f"unsupported extra_params: {', '.join(unknown_extra)}",
                    "extra_params",
                )
            extra = decoded

        fps = _integer(_one(fields, "fps"), "fps", 24)
        if fps != 24:
            raise GatewayError(400, "invalid_fps", "MiniMax-H3 requires fps=24", "fps")

        seconds_direct = _number(_one(fields, "seconds"), "seconds")
        duration_extra = _extra_number(extra.get("duration"), "extra_params.duration")
        num_frames = _integer(_one(fields, "num_frames"), "num_frames")
        duration_sources = sum(
            value is not None for value in (seconds_direct, duration_extra, num_frames)
        )
        if duration_sources != 1:
            raise GatewayError(
                400,
                "conflicting_duration",
                "provide exactly one of seconds, num_frames, or extra_params.duration",
                "seconds",
            )
        if num_frames is None:
            seconds = seconds_direct if seconds_direct is not None else duration_extra
            assert seconds is not None
            if not 4.0 <= seconds <= 15.0:
                raise GatewayError(
                    400,
                    "invalid_duration",
                    "seconds must be between 4 and 15",
                    "seconds",
                )
            num_frames = round(seconds * 24)
        else:
            if num_frames < 96 or num_frames > 360:
                raise GatewayError(
                    400,
                    "invalid_num_frames",
                    "num_frames must represent 4 to 15 seconds at 24 fps",
                    "num_frames",
                )
            seconds = num_frames / 24.0

        workflow = self.pool.workflow_for_model(public_model)
        probes = [_probe_upload(upload, self.limits) for upload in uploads]
        kinds = [probe.kind for probe in probes]
        compilation_adaptive = False
        shape_probes = probes
        shape_indices = _coalesce(_one(fields, "frame_indices"), extra, "frame_indices")
        if isinstance(shape_indices, str):
            try:
                shape_indices = json.loads(shape_indices)
            except json.JSONDecodeError:
                pass  # The existing frame_indices validator gives the public error.
        if workflow == "fl2va" and shape_indices == [-1, 0] and len(probes) == 2:
            shape_probes = list(reversed(probes))
        if _compiling:
            width, height, resolved_shape, compilation_adaptive = _resolve_compilation_shape(
                fields, shape_probes, workflow=workflow
            )
        else:
            width, height, resolved_shape = _resolve_request_shape(
                fields,
                shape_probes,
                workflow=workflow,
                sr_profile=self.pool.sr_profile,
                allow_ref2va_adaptive=allow_ref2va_adaptive,
            )
        short_edge = _integer(_one(fields, "short_edge"), "short_edge")
        if short_edge is not None and short_edge != 768:
            raise GatewayError(
                400,
                "unsupported_parameter",
                "short_edge must be 768 when provided",
                "short_edge",
            )
        outputs = _integer(
            _one(fields, "num_outputs_per_prompt"), "num_outputs_per_prompt", 1
        )
        if outputs != 1:
            raise GatewayError(
                400,
                "unsupported_parameter",
                "num_outputs_per_prompt must be 1",
                "num_outputs_per_prompt",
            )

        steps_primary = _one(fields, "num_inference_steps")
        steps_alias = _one(fields, "steps")
        if steps_primary is not None and steps_alias is not None:
            raise GatewayError(
                400,
                "conflicting_parameter",
                "provide only one of num_inference_steps or steps",
                "num_inference_steps",
            )
        steps_value = steps_primary if steps_primary is not None else steps_alias
        steps = _integer(steps_value, "num_inference_steps", 50)
        # MiniMax-H3's denoise loop derives adjacent sigma pairs, so a
        # one-entry schedule cannot execute. Reject it at the public boundary
        # instead of consuming a Worker lease only to fail inside vLLM-Omni.
        if steps is None or not 2 <= steps <= 200:
            raise GatewayError(
                400,
                "invalid_num_inference_steps",
                "num_inference_steps must be between 2 and 200",
                "num_inference_steps",
            )
        guidance_scale = _number(_one(fields, "guidance_scale"), "guidance_scale")
        if guidance_scale is not None and not 0.0 <= guidance_scale <= 20.0:
            raise GatewayError(
                400,
                "invalid_guidance_scale",
                "guidance_scale must be between 0 and 20",
                "guidance_scale",
            )
        seed = _integer(_one(fields, "seed"), "seed")
        if seed is not None and not 0 <= seed <= 2**32 - 1:
            raise GatewayError(
                400, "invalid_seed", "seed must be an unsigned 32-bit integer", "seed"
            )

        response_format = _one(fields, "response_format")
        if response_format not in {None, "b64_json"}:
            raise GatewayError(
                400,
                "unsupported_response_format",
                "asynchronous video tasks support response_format=b64_json internally",
                "response_format",
            )
        output_format = _one(fields, "output_format")
        if output_format not in {None, "mp4"}:
            raise GatewayError(
                400,
                "unsupported_output_format",
                "only MP4 output is supported",
                "output_format",
            )

        frame_indices_raw: Any = _coalesce(
            _one(fields, "frame_indices"), extra, "frame_indices"
        )
        if isinstance(frame_indices_raw, str):
            try:
                frame_indices_raw = json.loads(frame_indices_raw)
            except json.JSONDecodeError as exc:
                raise GatewayError(
                    400,
                    "invalid_frame_indices",
                    "frame_indices must be a JSON array",
                    "frame_indices",
                ) from exc

        expected_task = (
            "t2va" if workflow == "fl2va" and not uploads else workflow
        )
        task = _coalesce(_one(fields, "task"), extra, "task") or expected_task
        if task != expected_task:
            raise GatewayError(
                400,
                "invalid_task",
                f"pool {self.pool.pool_id} requires task={expected_task}",
                "task",
            )
        adaptive_dimensions = (
            workflow == "fl2va"
            and bool(probes)
            and not any(_one(fields, key) is not None for key in ("size", "width", "height"))
            and (_one(fields, "ratio") or _one(fields, "aspect_ratio")) in (None, "adaptive")
        )
        if _compiling:
            adaptive_dimensions = compilation_adaptive
        self._validate_references(
            kinds, shape_probes, frame_indices_raw, width, height,
            adaptive_dimensions=adaptive_dimensions,
            workflow=workflow,
        )

        direct_flow_shift = _number(_one(fields, "flow_shift"), "flow_shift")
        direct_audio_shift = _number(
            _one(fields, "audio_flow_shift"), "audio_flow_shift"
        )
        requested_flow_shift = _extra_number(
            _coalesce(direct_flow_shift, extra, "flow_shift"), "flow_shift"
        )
        requested_audio_shift = _extra_number(
            _coalesce(direct_audio_shift, extra, "audio_flow_shift"),
            "audio_flow_shift",
        )
        if requested_flow_shift is not None and requested_flow_shift != 12.0:
            raise GatewayError(
                400,
                "unsupported_runtime_override",
                "flow_shift must match Worker startup value 12.0",
                "flow_shift",
            )
        if requested_audio_shift is not None and requested_audio_shift != 3.0:
            raise GatewayError(
                400,
                "unsupported_runtime_override",
                "audio_flow_shift must match checkpoint value 3.0",
                "audio_flow_shift",
            )

        if workflow == "fl2va":
            frame_indices = frame_indices_raw
            if frame_indices is None:
                frame_indices = (
                    [] if not uploads else ([0] if len(uploads) == 1 else [0, -1])
                )
        else:
            frame_indices = None

        negative_prompt = _one(fields, "negative_prompt")
        generate_sound = _boolean_value(
            _one(fields, "generate_sound"), "generate_sound", True
        )
        if (
            negative_prompt is not None
            and len(negative_prompt.encode("utf-8")) > self.limits.max_prompt_bytes
        ):
            raise GatewayError(
                400,
                "negative_prompt_too_long",
                "negative_prompt must not exceed "
                f"{self.limits.max_prompt_bytes} UTF-8 bytes",
                "negative_prompt",
            )
        normalized = {
            "prompt": prompt,
            "public_model": public_model,
            "backend_model": self.pool.backend_model,
            "workflow": workflow,
            "width": width,
            "height": height,
            "fps": 24,
            "seconds": seconds,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "negative_prompt": negative_prompt,
            "frame_indices": frame_indices,
            "reference_kinds": kinds,
            "reference_metadata": [
                {
                    "ordinal": upload.ordinal,
                    "kind": probe.kind,
                    "width": probe.width,
                    "height": probe.height,
                    "fps": probe.fps,
                    "duration_s": probe.duration_s,
                    "bytes": upload.size,
                    "content_type": probe.content_type or upload.content_type,
                }
                for upload, probe in zip(uploads, probes)
            ],
            "aspect_ratio": resolved_shape.aspect_ratio,
            "task": expected_task,
            "user": _one(fields, "user"),
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
            "generate_sound": generate_sound,
        }
        if adaptive_dimensions and classify_resolution(width, height, super_resolution=resolved_shape.sr_profile is not None) is None:
            # Carry provenance only for non-preset canvases. Existing preset
            # requests retain their canonical/idempotent representation.
            normalized["adaptive_resolution"] = "768P"
        if seed is not None:
            normalized.update(seed=seed, seed_generated=False)
        if (uploads and self.options.get("reference_transport") == "shared_files_v1"
                and not (workflow == "fl2va" and frame_indices == [-1, 0])):
            normalized["shared_inputs"] = {"storage_id": self.options["shared_storage_id"], "protocol": "shared_files_v1"}
        if resolved_shape.sr_profile:
            normalized["super_resolution"] = {
                "schema_version": 1,
                "profile": resolved_shape.sr_profile,
                "base_width": resolved_shape.base_width,
                "base_height": resolved_shape.base_height,
                "output_width": width,
                "output_height": height,
                "sr_width": resolved_shape.sr_width,
                "sr_height": resolved_shape.sr_height,
            }
            if resolved_shape.adaptive_keyframe:
                normalized["super_resolution"]["adaptive_keyframe"] = list(resolved_shape.adaptive_keyframe)
                normalized["adaptive_resolution"] = resolved_shape.adaptive_keyframe[2]
        return normalized

    def normalize_context_ir_request(self, fields, uploads, public_model):
        """Reuse media and duration validation with a compiler-only shape policy."""
        return self.normalize_request(fields, uploads, public_model, _compiling=True)

    def _validate_references(
        self,
        kinds: list[str],
        probes: Sequence[_MediaProbe],
        frame_indices: Any,
        width: int,
        height: int,
        *,
        adaptive_dimensions: bool = False,
        workflow: str | None = None,
    ) -> None:
        effective_workflow = workflow if workflow is not None else self.workflow
        if effective_workflow == "fl2va":
            if any(kind != "image" for kind in kinds) or len(kinds) > 2:
                raise GatewayError(
                    400,
                    "unsupported_reference_combination",
                    "FL2VA accepts zero, one, or two images",
                    "input_references",
                )
            if frame_indices is not None:
                if not isinstance(frame_indices, list):
                    raise GatewayError(
                        400,
                        "invalid_frame_indices",
                        "frame_indices must be a JSON array",
                        "frame_indices",
                    )
                allowed: list[list[int]]
                if not kinds:
                    allowed = []
                elif len(kinds) == 1:
                    allowed = [[0], [-1]]
                else:
                    allowed = [[0, -1], [-1, 0]]
                if frame_indices not in allowed:
                    raise GatewayError(
                        400,
                        "invalid_frame_indices",
                        "frame_indices do not match the FL2VA reference count",
                        "frame_indices",
                    )
            if probes and not adaptive_dimensions:
                dimensions = {(probe.width, probe.height) for probe in probes}
                if len(dimensions) != 1:
                    raise GatewayError(
                        400,
                        "reference_shape_mismatch",
                        "FL2VA keyframe images must have identical dimensions",
                        "input_references",
                    )
                reference_width, reference_height = next(iter(dimensions))
                assert reference_width is not None and reference_height is not None
                if (
                    relative_ratio_error(
                        width, height, reference_width / reference_height
                    )
                    > _FL2VA_MAX_RATIO_ERROR
                ):
                    raise GatewayError(
                        400,
                        "reference_aspect_ratio_mismatch",
                        "output size must match the FL2VA reference aspect ratio",
                        "size",
                    )
            return

        image_count = kinds.count("image")
        if frame_indices is not None:
            raise GatewayError(
                400,
                "unsupported_parameter",
                "frame_indices is only supported by FL2VA",
                "frame_indices",
            )
        video_count = kinds.count("video")
        audio_count = kinds.count("audio")
        if image_count > 9 or video_count > 3 or audio_count > 3 or len(kinds) > 12:
            raise GatewayError(
                400,
                "too_many_references",
                "Ref2VA reference count exceeds MiniMax-H3 limits",
                "input_references",
            )
        if image_count + video_count == 0:
            raise GatewayError(
                400,
                "unsupported_reference_combination",
                "Ref2VA requires at least one image or video reference; "
                "audio cannot be used alone",
                "input_references",
            )
        total_video_duration = sum(
            probe.duration_s or 0.0 for probe in probes if probe.kind == "video"
        )
        total_audio_duration = sum(
            probe.duration_s or 0.0 for probe in probes if probe.kind == "audio"
        )
        if total_video_duration > 15.0 + 1e-6 or total_audio_duration > 15.0 + 1e-6:
            raise GatewayError(
                400,
                "reference_duration_exceeded",
                "total reference video and audio duration must each not exceed 15 seconds",
                "input_references",
            )

    def build_worker_payload(
        self,
        normalized: Mapping[str, Any],
        manifest: Sequence[Mapping[str, Any]],
        task_root: Path,
    ) -> dict[str, Any]:
        sr = normalized.get("super_resolution")
        if sr is not None:
            # Reconstruct the plan rather than trusting persisted/user fields.
            plan = restore_sr_plan(sr, self.pool.sr_profile)
            if (normalized["width"], normalized["height"]) != (plan.output_width, plan.output_height):
                raise ValueError("persisted SR output dimensions changed")
            expected = {
                "schema_version": 1,
                "profile": plan.sr_profile,
                "base_width": plan.base_width,
                "base_height": plan.base_height,
                "output_width": plan.output_width,
                "output_height": plan.output_height,
                "sr_width": plan.sr_width,
                "sr_height": plan.sr_height,
            }
            if plan.adaptive_keyframe:
                expected["adaptive_keyframe"] = list(plan.adaptive_keyframe)
            if plan.sr_profile is None or sr != expected:
                raise ValueError("persisted SR plan does not match model output policy")
        payload: dict[str, Any] = {
            "model": normalized["backend_model"],
            "prompt": normalized["prompt"],
            "size": f"{sr['base_width']}x{sr['base_height']}"
            if sr
            else f"{normalized['width']}x{normalized['height']}",
            "response_format": "b64_json",
            "output_format": "mp4",
            "nvext": {
                "fps": normalized["fps"],
                "num_frames": normalized["num_frames"],
                "num_inference_steps": normalized["num_inference_steps"],
            },
        }
        if normalized.get("seed") is not None:
            payload["nvext"]["seed"] = normalized["seed"]
        if sr is not None:
            payload[SR_PAYLOAD_KEY] = dict(sr)
        if normalized.get("negative_prompt") is not None:
            payload["nvext"]["negative_prompt"] = normalized["negative_prompt"]
        if normalized.get("guidance_scale") is not None:
            payload["nvext"]["guidance_scale"] = normalized["guidance_scale"]

        effective_workflow = str(normalized.get("workflow") or self.workflow)
        if effective_workflow not in {"fl2va", "ref2va"}:
            raise ValueError(
                f"MiniMax-H3 worker payload requires fl2va or ref2va workflow, got {effective_workflow!r}"
            )
        if self.workflow != "combined" and effective_workflow != self.workflow:
            raise ValueError(
                f"MiniMax-H3 task workflow {effective_workflow!r} does not match pool workflow {self.workflow!r}"
            )
        if self.workflow == "combined":
            payload["nvext"]["task"] = (
                "t2va" if effective_workflow == "fl2va" and not manifest else effective_workflow
            )

        reverse_anchors = effective_workflow == "fl2va" and normalized.get("frame_indices") == [-1, 0]
        if normalized.get("shared_inputs") and manifest and not reverse_anchors:
            raw_manifest = (task_root / "input-manifest.json").read_bytes()
            artifact = json.loads((task_root / "_artifact.json").read_bytes())
            envelope = {
                "type": "dingo_h3_shared_inputs_v1", "schema_version": 1,
                "storage_id": normalized["shared_inputs"]["storage_id"],
                "workflow": effective_workflow,
                **{key: artifact[key] for key in ("deployment_id", "pool_id", "task_id")},
                "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
                "frame_indices": normalized.get("frame_indices"),
                "entries": [{key: entry[key] for key in ("ordinal", "path", "content_type", "bytes", "sha256")}
                            for entry in sorted(manifest, key=lambda e: int(e["ordinal"]))],
            }
            payload["input_reference"] = json.dumps(envelope, separators=(",", ":"))
            return payload

        estimated_encoded_bytes = self.estimate_encoded_reference_bytes(manifest)
        if estimated_encoded_bytes > self.max_encoded_reference_bytes:
            raise RuntimeError(
                "encoded Worker reference payload exceeds configured maximum"
            )

        references = []
        root = task_root.resolve()
        for entry in sorted(manifest, key=lambda item: int(item["ordinal"])):
            relative = Path(str(entry["path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError("reference path escaped task root")
            cursor = root
            for component in relative.parts:
                cursor /= component
                if cursor.is_symlink():
                    raise RuntimeError("persisted reference path contains a symlink")
            path = cursor.resolve()
            if root not in path.parents or not path.is_file():
                raise RuntimeError("reference path escaped task root")
            references.append(
                (
                    str(entry["content_type"]),
                    _data_url(
                        path,
                        str(entry["content_type"]),
                        expected_bytes=int(entry["bytes"]),
                        expected_sha256=str(entry["sha256"]),
                    ),
                )
            )

        if effective_workflow == "fl2va":
            if reverse_anchors:
                references.reverse()
            indices = normalized.get("frame_indices") or []
            if len(references) == 1 and indices == [0]:
                payload["input_reference"] = references[0][1]
            elif len(references) == 1 and indices == [-1]:
                payload["input_reference"] = json.dumps(
                    {
                        "type": "fl2va_keyframes_v1",
                        "images": [references[0][1]],
                        "frame_indices": [-1],
                    },
                    separators=(",", ":"),
                )
            elif len(references) == 2:
                payload["input_reference"] = json.dumps(
                    [references[0][1], references[1][1]], separators=(",", ":")
                )
        elif len(references) == 1:
            payload["input_reference"] = references[0][1]
        elif references:
            grouped = group_references(references, lambda item: item[0].split("/", 1)[0])
            envelope = {"type": "ref2va_mixed_v1",
                        **{kind + "s": [value for mime, value in items]
                           for kind, items in grouped.items()}}
            payload["input_reference"] = json.dumps(envelope, separators=(",", ":"))
        return payload

    def create_worker_stream_consumer(self) -> _MiniMaxH3WorkerStreamConsumer:
        return _MiniMaxH3WorkerStreamConsumer()

    def consume_worker_stream(self, chunks: Sequence[Any]) -> WorkerVideoResult:
        consumer = self.create_worker_stream_consumer()
        for chunk in chunks:
            consumer.consume(chunk)
        return consumer.finish()

    def inspect_artifact_for_publication(
        self, path: Path, normalized: Mapping[str, Any]
    ) -> tuple[bool, dict[str, Any] | None]:
        """Probe once; return reusable validation only for unchanged output.

        The caller may reuse this media result only when publishing the same
        checked inode. Copies and transformed outputs must be validated anew.
        """
        timings: dict[str, Any] | None = {} if _MEDIA_TIMING_ENABLED else None
        started_total = time.perf_counter()
        generate_sound = bool(normalized.get("generate_sound", True))
        aigc_watermark = bool(normalized.get("aigc_watermark", False))
        needs_processing: bool | None = None
        outcome = "completed"
        try:
            if aigc_watermark:
                needs_processing = True
                return True, None
            if generate_sound:
                needs_processing = False
                if not bool(self.options.get("validate_media", False)):
                    return False, {"container": "mp4"}
                return False, self.validate_artifact(
                    path, normalized, diagnostic_timings=timings
                )
            started = time.perf_counter()
            try:
                import av  # noqa: F401 - fail early with the optional-extra diagnostic
            except ImportError as exc:
                raise RuntimeError(
                    "MiniMax-H3 media inspection requires the video-gateway optional extra"
                ) from exc
            _record_media_timing(timings, "av_import", started)
            started = time.perf_counter()
            with path.open("rb") as stream:
                header = stream.read(32)
            _record_media_timing(timings, "header_read", started)
            with _open_artifact_metadata(path, timings) as container:
                started = time.perf_counter()
                needs_processing = not (
                    len(container.streams) == 1
                    and len(container.streams.video) == 1
                    and len(header) >= 12
                    and header[4:8] == b"ftyp"
                )
                _record_media_timing(timings, "stream_topology", started)
                if needs_processing:
                    return True, None
                return False, self._validate_open_artifact(
                    container, normalized, diagnostic_timings=timings
                )
        except BaseException as exc:
            outcome = type(exc).__name__
            raise
        finally:
            if timings is not None:
                try:
                    timings.update(
                        task_id=next(
                            (
                                part
                                for part in path.parts
                                if part.startswith("video-") and len(part) == 32
                            ),
                            None,
                        ),
                        generate_sound=generate_sound,
                        validate_media=bool(self.options.get("validate_media", False)),
                        needs_processing=needs_processing,
                        outcome=outcome,
                        total_s=round(time.perf_counter() - started_total, 6),
                    )
                    _LOGGER.info(
                        "video_media_inspection_timing %s",
                        json.dumps(timings, sort_keys=True, separators=(",", ":")),
                    )
                except Exception:
                    # Even a broken diagnostic must not change result publication.
                    pass

    def artifact_requires_processing(
        self, path: Path, normalized: Mapping[str, Any]
    ) -> bool:
        if bool(normalized.get("aigc_watermark", False)):
            return True
        if bool(normalized.get("generate_sound", True)):
            return False
        import av

        with av.open(str(path)) as source:
            with path.open("rb") as stream:
                header = stream.read(12)
            return not (
                len(source.streams) == 1
                and len(source.streams.video) == 1
                and len(header) == 12
                and header[4:8] == b"ftyp"
            )

    def prepare_artifact(self, path: Path, normalized: Mapping[str, Any]) -> None:
        """Match vLLM-Omni's generate_sound=false response semantics.

        MiniMax-H3 always computes the audio branch in the currently supported
        Worker path. Remuxing only the H.264 packets avoids a second video encode
        and therefore does not change image quality. An already video-only MP4
        needs no rewrite; the normal artifact validator still runs afterwards.
        """

        if bool(normalized.get("aigc_watermark", False)):
            from dingo.video_gateway.watermark import apply_watermark

            apply_watermark(path, normalized)
            return
        if bool(normalized.get("generate_sound", True)):
            return
        try:
            import av
        except ImportError as exc:
            raise RuntimeError(
                "MiniMax-H3 audio stripping requires the video-gateway optional extra"
            ) from exc
        remuxed = path.with_name(f"{path.name}.video-only.mp4")
        remux_started = False
        try:
            with av.open(str(path)) as source:
                video_streams = list(source.streams.video)
                if not video_streams:
                    raise RuntimeError("Worker MP4 is missing a video stream")
                # Preserve the old stripping behavior for additional streams
                # and non-MP4 inputs. Do not bypass the caller's media validator.
                if len(source.streams) == 1:
                    with path.open("rb") as stream:
                        header = stream.read(12)
                    if len(header) == 12 and header[4:8] == b"ftyp":
                        return
                source_video = video_streams[0]
                remux_started = True
                with av.open(str(remuxed), mode="w", format="mp4") as output:
                    output_video = output.add_stream_from_template(source_video)
                    for packet in source.demux(source_video):
                        if packet.dts is None:
                            continue
                        packet.stream = output_video
                        output.mux(packet)
            with remuxed.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(remuxed, path)
        finally:
            if remux_started and remuxed.exists():
                remuxed.unlink()

    def validate_artifact(
        self,
        path: Path,
        normalized: Mapping[str, Any],
        diagnostic_timings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not bool(self.options.get("validate_media", False)):
            return {"container": "mp4"}
        started = time.perf_counter()
        with path.open("rb") as stream:
            header = stream.read(32)
        _record_media_timing(diagnostic_timings, "header_read", started)
        if len(header) < 12 or header[4:8] != b"ftyp":
            raise RuntimeError("Worker result is not an ISO BMFF/MP4 file")
        started = time.perf_counter()
        try:
            import av  # noqa: F401 - fail early with the optional-extra diagnostic
        except ImportError as exc:
            raise RuntimeError(
                "MiniMax-H3 media validation requires the video-gateway optional extra"
            ) from exc
        _record_media_timing(diagnostic_timings, "av_import", started)
        with _open_artifact_metadata(path, diagnostic_timings) as container:
            return self._validate_open_artifact(
                container, normalized, diagnostic_timings=diagnostic_timings
            )

    def _validate_open_artifact(
        self,
        container,
        normalized: Mapping[str, Any],
        diagnostic_timings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not bool(self.options.get("validate_media", False)):
            return {"container": "mp4"}
        import av

        started_validation = time.perf_counter()
        started = time.perf_counter()
        video_streams = list(container.streams.video)
        audio_streams = list(container.streams.audio)
        _record_media_timing(diagnostic_timings, "validation_streams", started)
        if not video_streams or video_streams[0].codec_context.name != "h264":
            raise RuntimeError("MP4 must contain an H.264 video stream")
        generate_sound = bool(normalized.get("generate_sound", True))
        if generate_sound:
            if not audio_streams or audio_streams[0].codec_context.name != "aac":
                raise RuntimeError("MP4 must contain an AAC audio stream")
        elif audio_streams:
            raise RuntimeError("MP4 must not contain audio when generate_sound=false")
        video = video_streams[0]
        if video.width != normalized["width"] or video.height != normalized["height"]:
            raise RuntimeError(
                f"MP4 dimensions {video.width}x{video.height} do not match request"
            )
        average_rate = float(video.average_rate) if video.average_rate else 0.0
        if abs(average_rate - 24.0) > 0.05:
            raise RuntimeError(f"MP4 frame rate {average_rate} does not match 24 fps")
        frame_count = int(video.frames or 0)
        if frame_count <= 0:
            started = time.perf_counter()
            frame_count = sum(1 for _frame in container.decode(video=0))
            _record_media_timing(diagnostic_timings, "frame_count_decode", started)
        expected_frames = align_frame_count(int(normalized["num_frames"]))
        if frame_count != expected_frames:
            raise RuntimeError(
                f"MP4 frame count {frame_count} does not match expected "
                f"MiniMax-H3 aligned count {expected_frames}"
            )
        video_duration = frame_count / average_rate
        container_duration = (
            float(container.duration / av.time_base)
            if container.duration is not None
            else 0.0
        )
        audio_duration: float | None = None
        if generate_sound:
            audio = audio_streams[0]
            started = time.perf_counter()
            audio_duration = _stream_duration(container, audio)
            _record_media_timing(diagnostic_timings, "audio_duration", started)
            if audio_duration <= 0:
                raise RuntimeError("MP4 AAC stream has no measurable duration")
            if abs(video_duration - audio_duration) > 0.1:
                raise RuntimeError(
                    "MP4 audio/video duration difference exceeds 100 milliseconds"
                )
        result = {
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac" if generate_sound else None,
            "width": video.width,
            "height": video.height,
            "fps": average_rate,
            "frames": frame_count,
            "duration_s": max(
                video_duration, audio_duration or 0.0, container_duration
            ),
            "video_duration_s": video_duration,
            "audio_duration_s": audio_duration,
        }
        _record_media_timing(diagnostic_timings, "validation_total", started_validation)
        return result
