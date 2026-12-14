# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit corner watermark overlay and implicit AIGC MP4 metadata writer."""

from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache
from math import lcm
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dingo.video_gateway._default_watermark import DEFAULT_WATERMARK_PNG_B64

_FRAME_TIME = Fraction(1, 24)
_DEFAULT_PRODUCER = "Dingo"
_VALID_POSITIONS = frozenset(
    {"bottom_right", "top_right", "bottom_left", "top_left", "center"}
)


def _load_font(font_path: str | None, pixel_size: int):
    if font_path:
        return ImageFont.truetype(font_path, size=max(12, pixel_size))
    try:
        return ImageFont.load_default(size=max(12, pixel_size))
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=64)
def _render_overlay_rgba(
    video_width: int,
    video_height: int,
    *,
    image_path: str | None,
    text: str | None,
    font_path: str | None,
    scale_ratio: float,
    opacity: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached (rgb_float32, alpha_float32) overlay arrays sized by the video short edge.

    Priority:
    1. Explicit ``image_path`` custom PNG/WebP badge;
    2. Explicit ``text`` string rendered as a high-contrast pill;
    3. Built-in high-resolution ``"AI生成"`` RGBA PNG badge (shared with H3-Image,
       zero CJK font dependency, GB 45438-2025 compliant).
    """
    short_edge = min(video_width, video_height)
    if image_path:
        with Image.open(image_path) as raw:
            rgba = raw.convert("RGBA")
        if rgba.width <= 0 or rgba.height <= 0:
            raise ValueError("watermark image has invalid dimensions")
        aspect = rgba.width / rgba.height
        target_h = max(24, int(round(short_edge * scale_ratio)))
        target_w = max(24, int(round(target_h * aspect)))
        rgba = rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
    elif text is not None and text.strip():
        label = text.strip()
        font_size = max(18, int(round(short_edge * 0.055)))
        font = _load_font(font_path, font_size)
        probe_img = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
        probe_draw = ImageDraw.Draw(probe_img)
        left, top, right, bottom = probe_draw.textbbox((0, 0), label, font=font)
        text_w = max(1, right - left)
        text_h = max(1, bottom - top)
        pad_x = max(12, int(round(font_size * 0.40)))
        pad_y = max(6, int(round(font_size * 0.24)))
        canvas_w = text_w + 2 * pad_x
        canvas_h = text_h + 2 * pad_y
        rgba = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(rgba)
        radius = max(4, canvas_h // 4)
        draw.rounded_rectangle(
            [(0, 0), (canvas_w - 1, canvas_h - 1)],
            radius=radius,
            fill=(16, 18, 24, 155),
            outline=(255, 255, 255, 95),
            width=max(1, font_size // 20),
        )
        draw.text(
            (pad_x - left, pad_y - top),
            label,
            font=font,
            fill=(255, 255, 255, 245),
        )
    else:
        raw_png = base64.b64decode(DEFAULT_WATERMARK_PNG_B64)
        with Image.open(BytesIO(raw_png)) as built_in:
            rgba = built_in.convert("RGBA")
        aspect = rgba.width / max(1, rgba.height)
        target_h = max(24, int(round(short_edge * scale_ratio)))
        target_w = max(24, int(round(target_h * aspect)))
        rgba = rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Clamp overlay to at most 45% of width or 25% of height so wide logos never overflow portrait frames.
    max_w = max(24, int(video_width * 0.45))
    max_h = max(24, int(video_height * 0.25))
    if rgba.width > max_w or rgba.height > max_h:
        ratio = min(max_w / rgba.width, max_h / rgba.height)
        rgba = rgba.resize(
            (max(16, int(rgba.width * ratio)), max(16, int(rgba.height * ratio))),
            Image.Resampling.LANCZOS,
        )

    arr = np.asarray(rgba, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = (arr[:, :, 3:4] / 255.0) * float(opacity)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(alpha)


def _overlay_origin(
    video_width: int,
    video_height: int,
    overlay_width: int,
    overlay_height: int,
    *,
    position: str,
    margin_ratio: float,
) -> tuple[int, int]:
    margin_x = max(8, int(round(min(video_width, video_height) * margin_ratio)))
    margin_y = margin_x
    if position == "bottom_right":
        x = video_width - overlay_width - margin_x
        y = video_height - overlay_height - margin_y
    elif position == "top_right":
        x = video_width - overlay_width - margin_x
        y = margin_y
    elif position == "bottom_left":
        x = margin_x
        y = video_height - overlay_height - margin_y
    elif position == "top_left":
        x = margin_x
        y = margin_y
    elif position == "center":
        x = (video_width - overlay_width) // 2
        y = (video_height - overlay_height) // 2
    else:
        raise ValueError(f"unsupported watermark position: {position!r}")
    x = max(0, min(video_width - overlay_width, x))
    y = max(0, min(video_height - overlay_height, y))
    return x, y


def _resolve_produce_id(path: Path, normalized: Mapping[str, Any]) -> str:
    child_meta = normalized.get("_pipeline_child")
    if isinstance(child_meta, Mapping):
        parent_id = child_meta.get("parent_id")
        if isinstance(parent_id, str) and parent_id.strip():
            return parent_id.strip()
    explicit = normalized.get("_task_id")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    for part in reversed(path.parts[:-1]):
        if part.startswith("video-") and len(part) >= 12 and "." not in part:
            return part
    return ""


def build_aigc_metadata(
    path: Path,
    normalized: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> dict[str, str]:
    """Build the GB 45438-2025 / TC260-PG-20253A 7-field AIGC metadata payload."""
    producer = str(spec.get("producer") or _DEFAULT_PRODUCER)
    model_name = str(
        spec.get("model_override")
        or normalized.get("_public_model_alias")
        or normalized.get("public_model")
        or "minimax-h3"
    )
    payload: dict[str, str] = {
        "Label": "1",
        "ContentProducer": producer,
        "ProduceID": _resolve_produce_id(path, normalized),
        "ReservedCode1": model_name,
        "ContentPropagator": "",
        "PropagateID": "",
        "ReservedCode2": "",
    }
    extra = spec.get("aigc_metadata")
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            if isinstance(k, str) and k.strip() and isinstance(v, str):
                payload[k.strip()] = v
    return payload


def apply_watermark(
    path: Path,
    normalized: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
) -> None:
    """Burn corner AIGC watermark, apply audio policy, and optionally embed MP4 metadata in-place."""
    import av

    spec = dict(normalized.get("_watermark_config") or {})
    image_path = spec.get("image_path")
    raw_text = spec.get("text")
    text = str(raw_text) if raw_text is not None else None
    font_path = spec.get("font_path")
    position = str(spec.get("position") or "bottom_right")
    if position not in _VALID_POSITIONS:
        raise ValueError(f"unsupported watermark position: {position!r}")
    scale_ratio = float(spec.get("scale_ratio", 0.06))
    margin_ratio = float(spec.get("margin_ratio", 0.025))
    opacity = float(spec.get("opacity", 0.78))
    preset = str(spec.get("preset") or "veryfast")
    crf = str(int(spec.get("crf", 18)))
    threads = int(spec.get("threads", 4))
    embed_metadata = bool(spec.get("embed_metadata", False))
    keep_audio = bool(normalized.get("generate_sound", True))

    temporary = path.with_name(f"{path.name}.watermarked.mp4")
    started = False
    try:
        with av.open(str(path)) as source:
            video_streams = list(source.streams.video)
            if not video_streams:
                raise RuntimeError("Worker MP4 is missing a video stream")
            src_video = video_streams[0]
            src_video.codec_context.thread_count = max(1, min(threads, 4))
            src_audio = (
                source.streams.audio[0]
                if keep_audio and source.streams.audio
                else None
            )

            width, height = int(src_video.width), int(src_video.height)
            overlay_rgb, overlay_alpha = _render_overlay_rgba(
                width,
                height,
                image_path=image_path,
                text=text,
                font_path=font_path,
                scale_ratio=scale_ratio,
                opacity=opacity,
            )
            ov_h, ov_w = overlay_rgb.shape[:2]
            ox, oy = _overlay_origin(
                width,
                height,
                ov_w,
                ov_h,
                position=position,
                margin_ratio=margin_ratio,
            )
            inv_alpha = 1.0 - overlay_alpha
            premul_rgb = overlay_rgb * overlay_alpha

            fps = 24
            if src_video.average_rate and int(round(float(src_video.average_rate))) > 0:
                fps = int(round(float(src_video.average_rate)))
            frame_time = Fraction(1, fps)
            clock = (
                lcm(src_audio.time_base.denominator, fps)
                if src_audio is not None and src_audio.time_base is not None
                else fps
            )
            container_options = {
                "movflags": (
                    "+faststart+use_metadata_tags" if embed_metadata else "+faststart"
                ),
                "movie_timescale": str(clock),
            }

            started = True
            with av.open(
                str(temporary), mode="w", format="mp4", options=container_options
            ) as output:
                if embed_metadata:
                    encoded_meta = json.dumps(
                        build_aigc_metadata(path, normalized, spec),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    output.metadata["AIGC"] = encoded_meta
                    output.metadata["comment"] = f"AIGC:{encoded_meta}"

                out_video = output.add_stream("libx264", rate=fps)
                out_video.width = width
                out_video.height = height
                out_video.pix_fmt = "yuv420p"
                out_video.codec_context.thread_count = max(1, threads)
                out_video.codec_context.sample_aspect_ratio = Fraction(1)
                out_video.options = {"preset": preset, "crf": crf}

                out_audio = (
                    output.add_stream_from_template(src_audio)
                    if src_audio is not None
                    else None
                )

                frame_index = 0
                streams = (src_video, src_audio) if src_audio is not None else (src_video,)
                for packet in source.demux(*streams):
                    if packet.stream == src_video:
                        for frame in packet.decode():
                            rgb = frame.to_ndarray(format="rgb24")
                            roi = rgb[oy : oy + ov_h, ox : ox + ov_w].astype(np.float32)
                            blended = roi * inv_alpha + premul_rgb
                            rgb[oy : oy + ov_h, ox : ox + ov_w] = np.clip(
                                blended, 0.0, 255.0
                            ).astype(np.uint8)
                            new_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                            new_frame = new_frame.reformat(format="yuv420p")
                            new_frame.pts = frame_index
                            new_frame.time_base = frame_time
                            frame_index += 1
                            for encoded in out_video.encode(new_frame):
                                output.mux(encoded)
                    elif out_audio is not None and packet.dts is not None:
                        packet.stream = out_audio
                        output.mux(packet)

                for encoded in out_video.encode(None):
                    output.mux(encoded)

        if max_bytes is not None and temporary.stat().st_size > max_bytes:
            raise RuntimeError("watermarked MP4 exceeds configured max_result_bytes")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if started and temporary.exists():
            temporary.unlink(missing_ok=True)
