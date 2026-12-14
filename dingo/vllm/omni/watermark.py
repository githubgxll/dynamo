# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configurable visible AIGC watermark overlay for MiniMax-H3-Image outputs.

Controlled by request-level ``aigc_watermark: true`` (propagated from DingoRouter
via ``extra_args["h3_aigc_watermark"]``) and deployment-level environment variables:

- ``DYN_H3_WATERMARK_IMAGE_PATH``: Optional path to a custom transparent PNG/WebP
  logo/badge. When unset, uses the built-in high-resolution ``"AI生成"`` badge.
- ``DYN_H3_WATERMARK_POSITION``: One of ``bottom_right`` (default),
  ``bottom_left``, ``top_right``, ``top_left``, ``center``.
- ``DYN_H3_WATERMARK_OPACITY``: Alpha multiplier in ``[0.05, 1.0]`` (default ``0.78``).
- ``DYN_H3_WATERMARK_HEIGHT_RATIO``: Target watermark height as a fraction of
  ``min(width, height)`` in ``[0.01, 0.25]`` (default ``0.05`` = 5%).
- ``DYN_H3_WATERMARK_MARGIN_RATIO``: Edge margin as a fraction of
  ``min(width, height)`` in ``[0.0, 0.15]`` (default ``0.025``).
- ``DYN_H3_WATERMARK_METADATA``: ``false`` (default) or ``true``; when enabled,
  embeds a lightweight AIGC JSON marker (``Label``, ``ContentProducer``,
  ``ProduceID``, ``ReservedCode1``, etc.) in PNG ``iTXt``, JPEG ``EXIF``/``COM``,
  and WebP ``XMP``/``EXIF``.
- ``DYN_H3_WATERMARK_PRODUCER``: Producer / organization name written to
  ``ContentProducer`` in metadata (default ``"Dingo"``).
- ``DYN_H3_WATERMARK_MODEL``: Optional model name override written to ``Model``
  in metadata (defaults to the served model name).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
import logging
import os
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from dingo.vllm.omni._default_watermark import DEFAULT_WATERMARK_PNG_B64

logger = logging.getLogger(__name__)

DEFAULT_PRODUCER = "Dingo"
VALID_POSITIONS = frozenset(
    {"bottom_right", "bottom_left", "top_right", "top_left", "center"}
)


@dataclass(frozen=True)
class WatermarkConfig:
    image_path: str
    position: str
    opacity: float
    height_ratio: float
    margin_ratio: float
    embed_metadata: bool
    producer: str = DEFAULT_PRODUCER
    model_override: str = ""


def _parse_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default
    return max(lo, min(hi, val))


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    logger.warning("Invalid %s=%r; using default %s", name, raw, default)
    return default


def load_watermark_config() -> WatermarkConfig:
    image_path = os.environ.get("DYN_H3_WATERMARK_IMAGE_PATH", "").strip()
    position = (
        os.environ.get("DYN_H3_WATERMARK_POSITION", "bottom_right").strip().lower()
        or "bottom_right"
    )
    if position not in VALID_POSITIONS:
        logger.warning(
            "Invalid DYN_H3_WATERMARK_POSITION=%r; falling back to bottom_right",
            position,
        )
        position = "bottom_right"
    opacity = _parse_float("DYN_H3_WATERMARK_OPACITY", 0.78, 0.05, 1.0)
    height_ratio = _parse_float("DYN_H3_WATERMARK_HEIGHT_RATIO", 0.05, 0.01, 0.25)
    margin_ratio = _parse_float("DYN_H3_WATERMARK_MARGIN_RATIO", 0.025, 0.0, 0.15)
    embed_metadata = _parse_bool("DYN_H3_WATERMARK_METADATA", False)
    producer = os.environ.get("DYN_H3_WATERMARK_PRODUCER", "").strip() or DEFAULT_PRODUCER
    model_override = os.environ.get("DYN_H3_WATERMARK_MODEL", "").strip()
    return WatermarkConfig(
        image_path=image_path,
        position=position,
        opacity=opacity,
        height_ratio=height_ratio,
        margin_ratio=margin_ratio,
        embed_metadata=embed_metadata,
        producer=producer,
        model_override=model_override,
    )


@lru_cache(maxsize=8)
def _load_base_badge(image_path: str) -> Image.Image:
    if image_path:
        with Image.open(image_path) as custom:
            return custom.convert("RGBA")
    raw = base64.b64decode(DEFAULT_WATERMARK_PNG_B64)
    with Image.open(BytesIO(raw)) as built_in:
        return built_in.convert("RGBA")


@lru_cache(maxsize=64)
def _scaled_badge(
    image_path: str,
    target_w: int,
    target_h: int,
    opacity: float,
) -> Image.Image:
    base = _load_base_badge(image_path)
    scaled = base.resize((target_w, target_h), Image.Resampling.LANCZOS)
    if opacity < 1.0:
        r, g, b, a = scaled.split()
        a = a.point(lambda p: int(round(p * opacity)))
        scaled = Image.merge("RGBA", (r, g, b, a))
    return scaled


def apply_aigc_watermark(
    image: Image.Image,
    config: WatermarkConfig | None = None,
) -> Image.Image:
    """Composite the configured visible AIGC watermark image onto ``image``."""
    cfg = config or load_watermark_config()
    base = _load_base_badge(cfg.image_path)
    w, h = image.size
    short = min(w, h)
    margin = int(round(short * cfg.margin_ratio))
    target_h = max(16, int(round(short * cfg.height_ratio)))
    target_w = max(1, int(round(base.width * (target_h / max(1, base.height)))))

    max_w = max(1, w - margin * 2)
    max_h = max(1, h - margin * 2)
    if target_w > max_w or target_h > max_h:
        scale = min(max_w / target_w, max_h / target_h)
        target_w = max(1, int(round(target_w * scale)))
        target_h = max(1, int(round(target_h * scale)))

    overlay = _scaled_badge(cfg.image_path, target_w, target_h, cfg.opacity)

    if cfg.position == "bottom_left":
        xy = (margin, h - target_h - margin)
    elif cfg.position == "top_right":
        xy = (w - target_w - margin, margin)
    elif cfg.position == "top_left":
        xy = (margin, margin)
    elif cfg.position == "center":
        xy = ((w - target_w) // 2, (h - target_h) // 2)
    else:
        xy = (w - target_w - margin, h - target_h - margin)

    orig_mode = image.mode
    rgba = image.convert("RGBA")
    rgba.alpha_composite(overlay, dest=xy)
    if orig_mode == "RGBA":
        return rgba
    if orig_mode in ("RGB", "L"):
        return rgba.convert(orig_mode)
    return rgba.convert("RGB")


def build_aigc_metadata(
    *,
    model_name: str = "minimax-h3-image",
    request_id: str = "",
    config: WatermarkConfig | None = None,
) -> dict[str, str]:
    """Build the GB 45438-2025 / TC260-PG-20253A 7-field AIGC metadata payload."""
    cfg = config or load_watermark_config()
    return {
        "Label": "1",
        "ContentProducer": cfg.producer,
        "ProduceID": request_id,
        "ReservedCode1": cfg.model_override or model_name,
        "ContentPropagator": "",
        "PropagateID": "",
        "ReservedCode2": "",
    }


def _build_exif_bytes(payload: dict[str, str]) -> bytes:
    exif = Image.Exif()
    # EXIF 2.32 UserComment (0x9286): 8-byte ASCII header + JSON with \uXXXX escapes
    # so any EXIF reader and JSON parser recovers non-ASCII producer names losslessly.
    ascii_wrapped = json.dumps(
        {"AIGC": payload}, ensure_ascii=True, separators=(",", ":")
    ).encode("ascii")
    exif[0x9286] = b"ASCII\x00\x00\x00" + ascii_wrapped
    return exif.tobytes()


def _build_xmp_bytes(marker_utf8: str) -> bytes:
    escaped = xml_escape(marker_utf8, {'"': "&quot;"})
    return (
        '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description xmlns:aigc="http://aigc.meta/1.0/" aigc:AIGC="{escaped}"/>'
        "</rdf:RDF>"
        "</x:xmpmeta>"
        '<?xpacket end="w"?>'
    ).encode("utf-8")


def watermark_save_kwargs(
    image_encoder: str,
    *,
    model_name: str = "minimax-h3-image",
    request_id: str = "",
    config: WatermarkConfig | None = None,
) -> dict[str, Any]:
    """Return optional GB 45438-2025 implicit AIGC metadata kwargs for Pillow ``Image.save``."""
    cfg = config or load_watermark_config()
    if not cfg.embed_metadata:
        return {}
    payload = build_aigc_metadata(
        model_name=model_name, request_id=request_id, config=cfg
    )
    marker_utf8 = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if image_encoder == "PNG":
        pnginfo = PngInfo()
        # Use iTXt (UTF-8) so non-ASCII Chinese producer names serialize without error.
        pnginfo.add_itxt("AIGC", marker_utf8)
        return {"pnginfo": pnginfo}
    if image_encoder == "JPEG":
        wrapped_utf8 = json.dumps(
            {"AIGC": payload}, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return {
            "exif": _build_exif_bytes(payload),
            "comment": wrapped_utf8,
        }
    if image_encoder == "WEBP":
        return {
            "exif": _build_exif_bytes(payload),
            "xmp": _build_xmp_bytes(marker_utf8),
        }
    return {}
