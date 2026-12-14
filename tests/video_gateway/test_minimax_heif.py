# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and HTTP tests for HEIC/HEIF detection and libheif-backed transcode to JPEG."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import pytest

from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from dingo.video_gateway.minimax_api.heif_decode import (
    DecodedHeif,
    HeifDecodeError,
    HeifLimitExceededError,
    HeifUnavailableError,
    available as heif_available,
    decode_rgb8,
    heif_mime,
    is_heif_container,
)
from tests.video_gateway.test_minimax_media_resolver import (
    SimpleFakeClient,
    build_stack,
    data_uri,
    make_minimax_raw_config,
    make_mp4_bytes,
)

_FAKE_HEIC_BYTES = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1" + b"\x00" * 64


def _make_decoded_rgb(width: int = 1344, height: int = 768) -> DecodedHeif:
    rgb = bytes([40, 120, 200]) * (width * height)
    return DecodedHeif(width=width, height=height, rgb=rgb)


def test_heif_container_detection_matches_h3_image_rules():
    assert is_heif_container(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1")
    assert is_heif_container(b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1heic")
    assert is_heif_container(b"\x00\x00\x00\x14ftypmif1\x00\x00\x00\x00mif1")
    assert not is_heif_container(b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1")
    assert not is_heif_container(b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1avif")
    assert not is_heif_container(b"\xff\xd8\xff\xe0\x00\x10JFIF")
    assert not is_heif_container(b"short")

    assert heif_mime(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00heicmif1") == "image/heic"
    assert heif_mime(b"\x00\x00\x00\x14ftypmif1\x00\x00\x00\x00mif1") == "image/heif"


def test_real_libheif_rejects_corrupt_heic_cleanly():
    if not heif_available():
        pytest.skip("libheif.so.1 with HEVC plugin not installed on test host")
    with pytest.raises(HeifDecodeError):
        decode_rgb8(_FAKE_HEIC_BYTES)


async def _make_client(tmp_path: Path):
    artifacts_root = tmp_path / "artifacts"
    cfg = parse_config(
        make_minimax_raw_config(
            artifacts_root,
            minimax_api={
                "enabled": True,
                "v1_compat_enabled": True,
                "models": {
                    "MiniMax-H3": {
                        "fl2va_model": "minimax-h3",
                        "ref2va_model": "minimax-h3-ref2va",
                        "regeneration_model": "minimax-h3",
                    }
                },
            },
        )
    )
    clients = {
        "fl-pool": SimpleFakeClient(
            mp4_bytes=make_mp4_bytes(width=1344, height=768, frames=124, audio=True)
        ),
        "ref-pool": SimpleFakeClient(
            mp4_bytes=make_mp4_bytes(width=1344, height=768, frames=124, audio=True)
        ),
        "ic-pool": SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    store, artifacts, _dispatcher, service = build_stack(cfg, clients)
    app = create_app(service)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, store, artifacts


async def test_v2_and_v1_heic_base64_and_multipart_transcode_to_jpeg(tmp_path: Path):
    client, store, artifacts = await _make_client(tmp_path)
    try:
        with patch(
            "dingo.video_gateway.minimax_api.media_resolver.decode_heif_rgb8",
            return_value=_make_decoded_rgb(1344, 768),
        ) as mock_decode:
            # 1. V2 JSON Base64 data:image/heic;base64,...
            resp = await client.post(
                "/v2/video_generation",
                json={
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "Animate this iPhone HEIC photo"},
                        {
                            "type": "image_url",
                            "role": "first_frame",
                            "image_url": {"url": data_uri("image/heic", _FAKE_HEIC_BYTES)},
                        },
                    ],
                    "duration": 5,
                    "resolution": "768P",
                },
            )
            assert resp.status == 200, await resp.text()
            tid = (await resp.json())["task_id"]
            assert mock_decode.call_count == 1
            stored = await store.get_task(tid)
            assert stored is not None
            manifest = await artifacts.read_json(Path(stored.task.input_manifest_path))
            assert manifest[0]["content_type"] == "image/jpeg"
            task_root = await artifacts.resolve_task_root(
                stored.task.deployment_id, stored.task.pool_id, stored.task.id
            )
            with Image.open(task_root / manifest[0]["path"]) as decoded_img:
                assert decoded_img.format == "JPEG"
                assert decoded_img.size == (1344, 768)

            # 2. V2 Multipart flat form with octet-stream magic detection
            form = aiohttp.FormData()
            form.add_field("model", "MiniMax-H3")
            form.add_field("prompt", "Multipart HEIC reference")
            form.add_field("duration", "5")
            form.add_field("resolution", "768P")
            form.add_field("ratio", "16:9")
            form.add_field(
                "reference_image",
                _FAKE_HEIC_BYTES,
                filename="photo.heic",
                content_type="application/octet-stream",
            )
            mp_resp = await client.post("/v2/video_generation", data=form)
            assert mp_resp.status == 200, await mp_resp.text()
            assert mock_decode.call_count == 2

            # 3. V1 compat JSON with data:image/heif;base64,...
            v1_resp = await client.post(
                "/v1/video_generation",
                json={
                    "model": "MiniMax-H3",
                    "prompt": "V1 HEIF first frame",
                    "first_frame_image": data_uri("image/heif", _FAKE_HEIC_BYTES),
                },
            )
            assert v1_resp.status == 200, await v1_resp.text()
            assert mock_decode.call_count == 3
    finally:
        await client.close()


async def test_heic_graceful_errors_when_unavailable_or_too_large(tmp_path: Path):
    client, _store, _artifacts = await _make_client(tmp_path)
    try:
        with patch(
            "dingo.video_gateway.minimax_api.media_resolver.decode_heif_rgb8",
            side_effect=HeifUnavailableError("not installed"),
        ):
            r415 = await client.post(
                "/v2/video_generation",
                json={
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "HEIC unavailable"},
                        {
                            "type": "image_url",
                            "role": "first_frame",
                            "image_url": {"url": data_uri("image/heic", _FAKE_HEIC_BYTES)},
                        },
                    ],
                    "duration": 5,
                    "resolution": "768P",
                },
            )
            assert r415.status == 415
            body = await r415.json()
            assert body["error"]["code"] == "unsupported_media_format"

        with patch(
            "dingo.video_gateway.minimax_api.media_resolver.decode_heif_rgb8",
            side_effect=HeifLimitExceededError("too large"),
        ):
            r413 = await client.post(
                "/v2/video_generation",
                json={
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "HEIC oversized"},
                        {
                            "type": "image_url",
                            "role": "first_frame",
                            "image_url": {"url": data_uri("image/heic", _FAKE_HEIC_BYTES)},
                        },
                    ],
                    "duration": 5,
                    "resolution": "768P",
                },
            )
            assert r413.status == 413
            assert (await r413.json())["error"]["code"] == "invalid_reference_image"
    finally:
        await client.close()
