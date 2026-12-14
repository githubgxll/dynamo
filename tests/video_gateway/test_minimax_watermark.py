# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and HTTP tests for aigc_watermark (explicit overlay + implicit MP4 metadata)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import aiohttp
import av
import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from dingo.video_gateway.adapters.h3_ic import ICVideoAdapter
from dingo.video_gateway.adapters.minimax_h3 import MiniMaxH3VideoAdapter
from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from dingo.video_gateway.watermark import _render_overlay_rgba, apply_watermark
from tests.video_gateway.test_minimax_media_resolver import (
    SimpleFakeClient,
    build_stack,
    make_minimax_raw_config,
    make_mp4_bytes,
)


def _decode_first_rgb(path: Path) -> np.ndarray:
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24")
    raise AssertionError("video has no frames")


def _read_metadata(path: Path) -> dict[str, str]:
    with av.open(str(path)) as container:
        return dict(container.metadata)


def _probe_streams(path: Path) -> tuple[int, int, int, bool]:
    with av.open(str(path)) as container:
        v = container.streams.video[0]
        frames = sum(1 for _ in container.decode(video=0))
        return v.width, v.height, frames, bool(container.streams.audio)


def _make_logo_png(path: Path, width: int = 120, height: int = 40) -> Path:
    img = Image.new("RGBA", (width, height), (255, 255, 255, 220))
    img.save(path, format="PNG")
    return path


async def _make_watermark_client(
    tmp_path: Path,
    *,
    watermark_cfg: dict[str, Any] | None = None,
    fl_client: SimpleFakeClient | None = None,
    ic_client: SimpleFakeClient | None = None,
    unified_pipeline: bool = False,
):
    artifacts_root = tmp_path / "artifacts"
    minimax_cfg: dict[str, Any] = {
        "enabled": True,
        "models": {
            "MiniMax-H3": {
                "fl2va_model": "minimax-h3",
                "ref2va_model": "minimax-h3-ref2va",
                "regeneration_model": "minimax-h3",
            }
        },
    }
    if watermark_cfg is not None:
        minimax_cfg["watermark"] = watermark_cfg

    raw = make_minimax_raw_config(artifacts_root, minimax_api=minimax_cfg)
    raw["pools"][0]["adapter"]["validate_media"] = True
    if unified_pipeline:
        raw["pools"][0]["execution_mode"] = "detached"
        raw["pools"][0]["adapter"]["super_resolution"] = {
            "enabled": True,
            "profile": "minimax_h3_seedvr2.v3",
        }
        raw["pools"][0]["pipeline"] = {"sr_pool": "ic-pool"}
    cfg = parse_config(raw)
    clients = {
        "fl-pool": fl_client
        or SimpleFakeClient(
            detached=unified_pipeline,
            result_root=artifacts_root if unified_pipeline else None,
        ),
        "ref-pool": SimpleFakeClient(),
        "ic-pool": ic_client or SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    store, artifacts, dispatcher, service = build_stack(cfg, clients)
    app = create_app(service)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, clients, store, service


async def _wait_v2_terminal(client: TestClient, task_id: str) -> dict[str, Any]:
    for _ in range(400):
        resp = await client.get(f"/v2/query/video_generation/{task_id}")
        assert resp.status == 200
        body = await resp.json()
        if body["task"]["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        await asyncio.sleep(0.02)
    raise AssertionError(f"V2 task {task_id} did not reach terminal state")


def test_watermark_config_defaults(tmp_path: Path):
    cfg = parse_config(make_minimax_raw_config(tmp_path / "artifacts"))
    wm = cfg.minimax_api.watermark
    assert wm.enabled is False
    assert wm.text is None
    assert wm.position == "bottom_right"
    assert wm.scale_ratio == 0.06
    assert wm.margin_ratio == 0.025
    assert wm.opacity == 0.78
    assert wm.image_path is None
    assert wm.embed_metadata is False
    assert wm.producer == "Dingo"
    assert wm.model_override is None
    assert dict(wm.aigc_metadata) == {}


def test_builtin_cjk_badge_and_custom_png_scale_by_short_edge(tmp_path: Path):
    # Built-in 532x205 "AI生成" PNG badge (image_path=None, text=None)
    bi_land, bi_alpha = _render_overlay_rgba(
        1344, 768, image_path=None, text=None, font_path=None, scale_ratio=0.06, opacity=0.78
    )
    bi_port, _ = _render_overlay_rgba(
        768, 1344, image_path=None, text=None, font_path=None, scale_ratio=0.06, opacity=0.78
    )
    assert bi_land.shape[:2] == bi_port.shape[:2]
    assert bi_land.shape[0] == 46  # round(768 * 0.06)
    assert float(bi_alpha.max()) > 0.5

    logo = _make_logo_png(tmp_path / "badge_640x160.png", width=640, height=160)
    rgb_land, _ = _render_overlay_rgba(
        1344, 768, image_path=str(logo), text=None, font_path=None, scale_ratio=0.075, opacity=0.8
    )
    rgb_port, _ = _render_overlay_rgba(
        768, 1344, image_path=str(logo), text=None, font_path=None, scale_ratio=0.075, opacity=0.8
    )
    rgb_2k, _ = _render_overlay_rgba(
        2560, 1440, image_path=str(logo), text=None, font_path=None, scale_ratio=0.075, opacity=0.8
    )
    # 768 * 0.075 = 58 px height for both landscape 1344x768 and portrait 768x1344
    assert rgb_land.shape[:2] == (58, 232)
    assert rgb_port.shape[:2] == (58, 232)
    # 1440 * 0.075 = 108 px height for 2K
    assert rgb_2k.shape[:2] == (108, 432)


def test_apply_watermark_default_text_bottom_right_and_metadata(tmp_path: Path):
    raw_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    task_dir = tmp_path / "video-01M9TESTTASKID00000000000001"
    task_dir.mkdir()
    video_path = task_dir / "sample.mp4"
    video_path.write_bytes(raw_mp4)
    before = _decode_first_rgb(video_path)

    # 1. Default embed_metadata=False: burns visible badge WITHOUT writing AIGC metadata.
    normalized_no_meta = {
        "width": 1344,
        "height": 768,
        "fps": 24,
        "num_frames": 107,
        "generate_sound": True,
        "aigc_watermark": True,
        "_public_model_alias": "MiniMax-H3",
        "_watermark_config": {
            "image_path": None,
            "text": None,
            "position": "bottom_right",
            "scale_ratio": 0.06,
            "margin_ratio": 0.025,
            "opacity": 0.78,
            "preset": "ultrafast",
            "crf": 18,
            "threads": 2,
            "embed_metadata": False,
        },
    }
    apply_watermark(video_path, normalized_no_meta)
    meta_off = _read_metadata(video_path)
    assert "AIGC" not in meta_off and "aigc" not in {k.lower() for k in meta_off}
    assert "comment" not in meta_off

    # 2. embed_metadata=True: burns visible badge AND writes GB 45438-2025 7-field AIGC JSON.
    video_path.write_bytes(raw_mp4)
    normalized = {
        **normalized_no_meta,
        "_watermark_config": {
            **normalized_no_meta["_watermark_config"],
            "embed_metadata": True,
            "producer": "Dingo",
        },
    }
    apply_watermark(video_path, normalized)

    # Bottom-right ROI pixels must change noticeably; top-left stays essentially untouched.
    after = _decode_first_rgb(video_path)
    br_region = np.abs(after[-140:, -320:].astype(np.float32) - before[-140:, -320:].astype(np.float32))
    tl_region = np.abs(after[:140, :320].astype(np.float32) - before[:140, :320].astype(np.float32))
    assert float(br_region.mean()) > 1.5
    assert float(br_region.max()) > 80.0
    assert float(tl_region.mean()) < 1.0

    # Audio preserved, 24fps CFR & exact frame count preserved, passes both adapters' validators.
    w, h, frames, has_audio = _probe_streams(video_path)
    assert (w, h, frames, has_audio) == (1344, 768, 107, True)

    raw_cfg = make_minimax_raw_config(tmp_path / "artifacts")
    raw_cfg["pools"][0]["adapter"]["validate_media"] = True
    cfg = parse_config(raw_cfg)
    h3_adapter = MiniMaxH3VideoAdapter(cfg.pools_by_id["fl-pool"])
    validated = h3_adapter.validate_artifact(video_path, normalized)
    assert validated["video_codec"] == "h264"
    assert validated["audio_codec"] == "aac"
    assert validated["frames"] == 107

    ic_adapter = ICVideoAdapter(cfg.pools_by_id["ic-pool"])
    ic_validated = ic_adapter.validate_artifact(video_path, normalized)
    assert ic_validated["frames"] == 107
    assert ic_validated["audio"] is True

    # MP4 container metadata includes GB 45438-2025 7-field AIGC JSON with dynamic ProduceID.
    meta = _read_metadata(video_path)
    raw_aigc = meta.get("AIGC") or meta.get("aigc")
    assert raw_aigc is not None
    parsed = json.loads(raw_aigc)
    assert parsed == {
        "Label": "1",
        "ContentProducer": "Dingo",
        "ProduceID": "video-01M9TESTTASKID00000000000001",
        "ReservedCode1": "MiniMax-H3",
        "ContentPropagator": "",
        "PropagateID": "",
        "ReservedCode2": "",
    }
    assert meta.get("comment") == f"AIGC:{raw_aigc}"


def test_apply_watermark_combined_with_silent_and_custom_logo(tmp_path: Path):
    raw_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    video_path = tmp_path / "silent_logo.mp4"
    video_path.write_bytes(raw_mp4)
    logo = _make_logo_png(tmp_path / "logo.png")
    before = _decode_first_rgb(video_path)

    normalized = {
        "width": 1344,
        "height": 768,
        "fps": 24,
        "num_frames": 107,
        "generate_sound": False,
        "aigc_watermark": True,
        "_watermark_config": {
            "image_path": str(logo),
            "text": "AI Generated",
            "position": "top_left",
            "scale_ratio": 0.14,
            "margin_ratio": 0.03,
            "opacity": 0.85,
            "preset": "ultrafast",
            "crf": 18,
            "threads": 2,
            "aigc_metadata": {"Label": "1", "ContentProducer": "custom-org"},
        },
    }
    apply_watermark(video_path, normalized)

    after = _decode_first_rgb(video_path)
    tl_diff = float(np.abs(after[:160, :300].astype(np.float32) - before[:160, :300].astype(np.float32)).mean())
    assert tl_diff > 10.0

    w, h, frames, has_audio = _probe_streams(video_path)
    assert (w, h, frames, has_audio) == (1344, 768, 107, False)

    raw_cfg = make_minimax_raw_config(tmp_path / "artifacts")
    raw_cfg["pools"][0]["adapter"]["validate_media"] = True
    cfg = parse_config(raw_cfg)
    h3_adapter = MiniMaxH3VideoAdapter(cfg.pools_by_id["fl-pool"])
    validated = h3_adapter.validate_artifact(video_path, normalized)
    assert validated["audio_codec"] is None

    ic_adapter = ICVideoAdapter(cfg.pools_by_id["ic-pool"])
    ic_validated = ic_adapter.validate_artifact(video_path, normalized)
    assert ic_validated["audio"] is False


async def test_v2_watermark_disabled_rejected_and_enabled_burns_end_to_end(tmp_path: Path):
    # 1. Disabled by default -> 400 unsupported_parameter
    client_off, _, _, _ = await _make_watermark_client(tmp_path / "off")
    try:
        bad = await client_off.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "test"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "aigc_watermark": True,
            },
        )
        assert bad.status == 400
        body = await bad.json()
        assert body["error"]["code"] == "unsupported_parameter"
    finally:
        await client_off.close()

    # 2. Enabled -> generates watermarked MP4 + idempotency differentiates flag
    raw_mp4 = make_mp4_bytes(width=1344, height=768, frames=124, audio=True)
    fl_client = SimpleFakeClient(mp4_bytes=raw_mp4)
    client_on, _, store, _ = await _make_watermark_client(
        tmp_path / "on",
        watermark_cfg={
            "enabled": True,
            "preset": "ultrafast",
            "threads": 2,
        },
        fl_client=fl_client,
    )
    try:
        resp = await client_on.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "sunset ocean"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "aigc_watermark": True,
            },
            headers={"Idempotency-Key": "wm-idem-1"},
        )
        assert resp.status == 200
        task_id = (await resp.json())["task_id"]

        # Same Idempotency-Key without aigc_watermark must conflict (distinct digest)
        conflict = await client_on.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "sunset ocean"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "aigc_watermark": False,
            },
            headers={"Idempotency-Key": "wm-idem-1"},
        )
        assert conflict.status == 409

        terminal = await _wait_v2_terminal(client_on, task_id)
        assert terminal["task"]["status"] == "succeeded"

        dl = await client_on.get(terminal["task"]["content"]["url"])
        assert dl.status == 200
        out_path = tmp_path / "downloaded_wm.mp4"
        out_path.write_bytes(await dl.read())

        meta = _read_metadata(out_path)
        assert "AIGC" not in meta and "comment" not in meta
        assert out_path.read_bytes() != raw_mp4

        # V1 compat also supports aigc_watermark=true
        v1_resp = await client_on.post(
            "/v1/video_generation",
            json={
                "model": "MiniMax-H3",
                "prompt": "v1 watermark test",
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "aigc_watermark": True,
            },
        )
        assert v1_resp.status == 200
        v1_tid = (await v1_resp.json())["task_id"]
        v1_stored = await store.get_task(v1_tid)
        assert v1_stored is not None
        assert v1_stored.task.normalized_request.get("aigc_watermark") is True
    finally:
        await client_on.close()


async def test_v2_regeneration_silent_plus_watermark(tmp_path: Path):
    base_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    sr_mp4 = make_mp4_bytes(width=2560, height=1440, frames=107, audio=True)
    ic_client = SimpleFakeClient(
        mp4_bytes=sr_mp4, detached=True, result_root=tmp_path / "artifacts"
    )
    client, _, _, _ = await _make_watermark_client(
        tmp_path,
        watermark_cfg={
            "enabled": True,
            "embed_metadata": True,
            "producer": "Dingo",
            "preset": "ultrafast",
            "threads": 2,
        },
        ic_client=ic_client,
    )
    try:
        form = aiohttp.FormData()
        form.add_field("model", "MiniMax-H3")
        form.add_field("resolution", "2K")
        form.add_field("generate_audio", "false")
        form.add_field("aigc_watermark", "true")
        form.add_field("base_video", base_mp4, filename="base.mp4", content_type="video/mp4")
        resp = await client.post("/v2/video_regeneration", data=form)
        assert resp.status == 200
        task_id = (await resp.json())["task_id"]

        terminal = await _wait_v2_terminal(client, task_id)
        assert terminal["task"]["status"] == "succeeded"

        dl = await client.get(terminal["task"]["content"]["url"])
        out_path = tmp_path / "regen_wm_silent.mp4"
        out_path.write_bytes(await dl.read())
        w, h, frames, has_audio = _probe_streams(out_path)
        assert (w, h, frames, has_audio) == (2560, 1440, 107, False)
        meta = _read_metadata(out_path)
        parsed = json.loads(meta["AIGC"])
        assert parsed["ContentProducer"] == "Dingo"
        assert parsed["ProduceID"] == task_id
        assert parsed["ReservedCode1"] == "MiniMax-H3"
    finally:
        await client.close()


async def test_two_stage_pipeline_watermarks_sr_child_only(tmp_path: Path):
    base_mp4 = make_mp4_bytes(width=1344, height=768, frames=124, audio=True)
    sr_mp4 = make_mp4_bytes(width=2560, height=1440, frames=124, audio=True)
    fl_client = SimpleFakeClient(
        mp4_bytes=base_mp4, detached=True, result_root=tmp_path / "artifacts"
    )
    ic_client = SimpleFakeClient(
        mp4_bytes=sr_mp4, detached=True, result_root=tmp_path / "artifacts"
    )
    client, _, store, _ = await _make_watermark_client(
        tmp_path,
        watermark_cfg={
            "enabled": True,
            "embed_metadata": True,
            "producer": "Dingo",
            "preset": "ultrafast",
            "threads": 2,
        },
        fl_client=fl_client,
        ic_client=ic_client,
        unified_pipeline=True,
    )
    try:
        resp = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "2K pipeline watermark"}],
                "duration": 5,
                "resolution": "2K",
                "ratio": "16:9",
                "aigc_watermark": True,
            },
        )
        assert resp.status == 200
        parent_id = (await resp.json())["task_id"]

        terminal = await _wait_v2_terminal(client, parent_id)
        assert terminal["task"]["status"] == "succeeded"

        parent_stored = await store.get_task(parent_id)
        assert parent_stored is not None
        children = parent_stored.task.normalized_request["_pipeline"]["children"]
        base_child = await store.get_task(children["base"])
        sr_child = await store.get_task(children["sr"])
        assert base_child is not None and sr_child is not None

        # Base 768P child must NOT have watermark flags or metadata!
        assert not base_child.task.normalized_request.get("aigc_watermark")
        assert "_watermark_config" not in base_child.task.normalized_request
        assert base_child.task.result_path is not None
        base_meta = _read_metadata(Path(base_child.task.result_path))
        assert "AIGC" not in base_meta

        # SR 2K child MUST have watermark flags and parent's ProduceID in GB 45438-2025 metadata!
        assert sr_child.task.normalized_request.get("aigc_watermark") is True
        assert parent_stored.task.result_path is not None
        final_meta = _read_metadata(Path(parent_stored.task.result_path))
        parsed_final = json.loads(final_meta["AIGC"])
        assert parsed_final == {
            "Label": "1",
            "ContentProducer": "Dingo",
            "ProduceID": parent_id,
            "ReservedCode1": "MiniMax-H3",
            "ContentPropagator": "",
            "PropagateID": "",
            "ReservedCode2": "",
        }
    finally:
        await client.close()
