# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for configurable visible AIGC image watermark overlay."""

from __future__ import annotations

from io import BytesIO
import json

from PIL import Image
import pytest

from dingo.vllm.omni.watermark import (
    WatermarkConfig,
    apply_aigc_watermark,
    load_watermark_config,
    watermark_save_kwargs,
)


def _pixel_diff_count(a: Image.Image, b: Image.Image) -> int:
    assert a.size == b.size
    da = a.convert("RGB").tobytes()
    db = b.convert("RGB").tobytes()
    return sum(1 for x, y in zip(da, db) if abs(x - y) > 2)


def test_default_watermark_renders_on_light_and_dark_images():
    for color in ((250, 250, 250), (15, 15, 20)):
        base = Image.new("RGB", (1024, 1024), color)
        out = apply_aigc_watermark(base)
        assert out.size == base.size
        assert out.mode == "RGB"
        assert (
            _pixel_diff_count(
                base.crop((700, 900, 1024, 1024)), out.crop((700, 900, 1024, 1024))
            )
            > 500
        )
        assert _pixel_diff_count(base.crop((0, 0, 300, 300)), out.crop((0, 0, 300, 300))) == 0


def test_watermark_positions_and_modes():
    for mode in ("RGB", "RGBA", "L"):
        base = Image.new(
            mode, (640, 480), 40 if mode == "L" else (40, 40, 40, 255)[: len(mode)]
        )
        for pos, region in (
            ("bottom_right", (400, 380, 640, 480)),
            ("bottom_left", (0, 380, 240, 480)),
            ("top_right", (400, 0, 640, 100)),
            ("top_left", (0, 0, 240, 100)),
            ("center", (200, 180, 440, 300)),
        ):
            cfg = WatermarkConfig(
                image_path="",
                position=pos,
                opacity=0.8,
                height_ratio=0.06,
                margin_ratio=0.025,
                embed_metadata=True,
            )
            out = apply_aigc_watermark(base, config=cfg)
            assert out.size == base.size
            assert out.mode == mode
            assert _pixel_diff_count(base.crop(region), out.crop(region)) > 100


def test_custom_watermark_image_path_and_env_config(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    logo_path = tmp_path / "brand_logo.png"
    logo = Image.new("RGBA", (120, 40), (255, 0, 0, 200))
    logo.save(logo_path, format="PNG")

    monkeypatch.setenv("DYN_H3_WATERMARK_IMAGE_PATH", str(logo_path))
    monkeypatch.setenv("DYN_H3_WATERMARK_POSITION", "top_left")
    monkeypatch.setenv("DYN_H3_WATERMARK_OPACITY", "0.5")
    monkeypatch.setenv("DYN_H3_WATERMARK_HEIGHT_RATIO", "0.08")
    monkeypatch.setenv("DYN_H3_WATERMARK_MARGIN_RATIO", "0.02")
    monkeypatch.setenv("DYN_H3_WATERMARK_METADATA", "false")

    cfg = load_watermark_config()
    assert cfg.image_path == str(logo_path)
    assert cfg.position == "top_left"
    assert cfg.opacity == pytest.approx(0.5)
    assert cfg.height_ratio == pytest.approx(0.08)
    assert cfg.margin_ratio == pytest.approx(0.02)
    assert cfg.embed_metadata is False

    base = Image.new("RGB", (512, 512), (0, 0, 0))
    out = apply_aigc_watermark(base)
    r, g, b = out.getpixel((25, 25))
    assert r > 50 and g == 0 and b == 0
    assert watermark_save_kwargs("PNG") == {}


def test_implicit_aigc_metadata(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DYN_H3_WATERMARK_IMAGE_PATH", raising=False)
    monkeypatch.delenv("DYN_H3_WATERMARK_PRODUCER", raising=False)
    monkeypatch.delenv("DYN_H3_WATERMARK_MODEL", raising=False)
    monkeypatch.delenv("DYN_H3_WATERMARK_METADATA", raising=False)

    # Disabled by default: visible watermark only, no file metadata written.
    assert load_watermark_config().embed_metadata is False
    assert (
        watermark_save_kwargs(
            "PNG", model_name="minimax-h3-image", request_id="task-default-off"
        )
        == {}
    )

    monkeypatch.setenv("DYN_H3_WATERMARK_METADATA", "true")

    out = apply_aigc_watermark(Image.new("RGB", (640, 480), (20, 30, 40)))
    expected_default = {
        "Label": "1",
        "ContentProducer": "Dingo",
        "ProduceID": "task-20261214-001",
        "ReservedCode1": "minimax-h3-image",
        "ContentPropagator": "",
        "PropagateID": "",
        "ReservedCode2": "",
    }

    buf = BytesIO()
    out.save(
        buf,
        format="PNG",
        **watermark_save_kwargs(
            "PNG", model_name="minimax-h3-image", request_id="task-20261214-001"
        ),
    )
    buf.seek(0)
    with Image.open(buf) as reopened:
        assert json.loads(reopened.info["AIGC"]) == expected_default

    # Non-ASCII Chinese + XML-special organization name across PNG iTXt, JPEG EXIF+COM, WebP XMP+EXIF
    monkeypatch.setenv("DYN_H3_WATERMARK_PRODUCER", "测试机构 & Dingo")
    expected_custom = {
        "Label": "1",
        "ContentProducer": "测试机构 & Dingo",
        "ProduceID": "task-20261214-002",
        "ReservedCode1": "minimax-h3-image",
        "ContentPropagator": "",
        "PropagateID": "",
        "ReservedCode2": "",
    }

    pbuf = BytesIO()
    out.save(
        pbuf,
        format="PNG",
        **watermark_save_kwargs(
            "PNG", model_name="minimax-h3-image", request_id="task-20261214-002"
        ),
    )
    pbuf.seek(0)
    with Image.open(pbuf) as reopened_png:
        assert json.loads(reopened_png.info["AIGC"]) == expected_custom

    jbuf = BytesIO()
    out.save(
        jbuf,
        format="JPEG",
        quality=95,
        **watermark_save_kwargs(
            "JPEG", model_name="minimax-h3-image", request_id="task-20261214-002"
        ),
    )
    jbuf.seek(0)
    with Image.open(jbuf) as reopened_jpg:
        assert json.loads(reopened_jpg.info["comment"].decode("utf-8")) == {
            "AIGC": expected_custom
        }
        uc = reopened_jpg.getexif().get(0x9286)
        assert uc.startswith(b"ASCII\x00\x00\x00")
        assert json.loads(uc[8:].decode("ascii")) == {"AIGC": expected_custom}

    wbuf = BytesIO()
    out.save(
        wbuf,
        format="WEBP",
        quality=95,
        **watermark_save_kwargs(
            "WEBP", model_name="minimax-h3-image", request_id="task-20261214-002"
        ),
    )
    wbuf.seek(0)
    with Image.open(wbuf) as reopened_webp:
        xmp_text = reopened_webp.info["xmp"].decode("utf-8")
        assert "测试机构 &amp; Dingo" in xmp_text
        assert "task-20261214-002" in xmp_text
        assert "minimax-h3-image" in xmp_text
        uc_w = reopened_webp.getexif().get(0x9286)
        assert json.loads(uc_w[8:].decode("ascii")) == {"AIGC": expected_custom}
