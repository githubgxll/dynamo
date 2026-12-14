# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end HTTP tests for MiniMax-H3 V2 compatible video APIs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from tests.video_gateway.test_minimax_media_resolver import (
    MockAssetFetcher,
    SimpleFakeClient,
    build_stack,
    data_uri,
    make_minimax_raw_config,
    make_mp3_bytes,
    make_mp4_bytes,
    make_png_bytes,
)


async def _make_client(
    tmp_path: Path,
    *,
    minimax_overrides: dict[str, Any] | None = None,
    fl_client: SimpleFakeClient | None = None,
    ref_client: SimpleFakeClient | None = None,
    ic_client: SimpleFakeClient | None = None,
    asset_fetcher=None,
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
    if minimax_overrides:
        minimax_cfg.update(minimax_overrides)
    cfg = parse_config(
        make_minimax_raw_config(artifacts_root, minimax_api=minimax_cfg)
    )
    clients = {
        "fl-pool": fl_client or SimpleFakeClient(),
        "ref-pool": ref_client or SimpleFakeClient(),
        "ic-pool": ic_client
        or SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    store, _artifacts, _dispatcher, service = build_stack(cfg, clients)
    app = create_app(service, asset_fetcher=asset_fetcher)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client, clients, store


async def _wait_v2_terminal(client: TestClient, task_id: str) -> dict[str, Any]:
    for _ in range(300):
        resp = await client.get(f"/v2/query/video_generation/{task_id}")
        assert resp.status == 200
        body = await resp.json()
        if body["task"]["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(f"V2 task {task_id} did not reach terminal state")


async def test_v2_t2v_generation_query_relative_url_and_download(tmp_path: Path):
    expected_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    fl_client = SimpleFakeClient(mp4_bytes=expected_mp4)
    client, _clients, _store = await _make_client(tmp_path, fl_client=fl_client)
    try:
        resp = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "A sunrise over snow mountains"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "generate_audio": True,
                "seed": 42,
            },
            headers={"Idempotency-Key": "v2-t2v-001"},
        )
        assert resp.status == 200
        created = await resp.json()
        task_id = created["task_id"]
        assert task_id.startswith("video-")
        assert created["base_resp"] == {"status_code": 0, "status_msg": "success"}
        assert resp.headers["Location"] == f"/v2/query/video_generation/{task_id}"

        # Idempotent replay returns same task_id
        replay = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "A sunrise over snow mountains"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "generate_audio": True,
                "seed": 42,
            },
            headers={"Idempotency-Key": "v2-t2v-001"},
        )
        assert replay.status == 200
        assert (await replay.json())["task_id"] == task_id

        # Conflicting idempotency key returns 409 with base_resp
        conflict = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Different prompt"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
            headers={"Idempotency-Key": "v2-t2v-001"},
        )
        assert conflict.status == 409
        conflict_body = await conflict.json()
        assert conflict_body["base_resp"]["status_code"] == 2013
        assert conflict_body["error"]["code"] == "idempotency_conflict"

        terminal = await _wait_v2_terminal(client, task_id)
        task = terminal["task"]
        assert task["id"] == task_id
        assert task["model"] == "MiniMax-H3"
        assert task["status"] == "succeeded"
        assert task["task_type"] == "generation"
        assert task["modality"] == "video"
        assert task["resolution"] == "768P"
        assert task["duration"] == 5
        assert task["ratio"] == "16:9"
        assert task["video_width"] == 1344
        assert task["video_height"] == 768
        # Default content.url is relative (no guessed Host)
        assert task["content"]["url"] == f"/v2/video_generation/{task_id}/content"

        # Query param variant also works
        q_resp = await client.get(f"/v2/query/video_generation?task_id={task_id}")
        assert q_resp.status == 200
        assert (await q_resp.json())["task"]["id"] == task_id

        # HEAD + GET + Range download via returned relative content.url
        head = await client.head(task["content"]["url"])
        assert head.status == 200
        assert int(head.headers["Content-Length"]) == len(expected_mp4)
        dl = await client.get(task["content"]["url"])
        assert dl.status == 200
        assert await dl.read() == expected_mp4
        partial = await client.get(
            task["content"]["url"], headers={"Range": "bytes=0-15"}
        )
        assert partial.status == 206
        assert await partial.read() == expected_mp4[:16]

        # Existing /v1/videos/{id}/diagnostics remains accessible for V2 tasks
        diag = await client.get(f"/v1/videos/{task_id}/diagnostics")
        assert diag.status == 200
        assert (await diag.json())["id"] == task_id
    finally:
        await client.close()


async def test_v2_fl2va_and_ref2va_auto_routing_json_and_multipart(tmp_path: Path):
    fl_client = SimpleFakeClient()
    ref_client = SimpleFakeClient()
    client, _clients, store = await _make_client(
        tmp_path, fl_client=fl_client, ref_client=ref_client
    )
    png1 = make_png_bytes(1344, 768, (10, 20, 30))
    png2 = make_png_bytes(1344, 768, (200, 100, 50))
    mp3 = make_mp3_bytes(duration_s=2.5)
    try:
        # 1) JSON Base64 FL2VA first + last frame -> fl-pool with frame_indices=[0, -1]
        r_fl = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Smooth scene transition"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", png2)},
                        "role": "last_frame",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", png1)},
                        "role": "first_frame",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
            },
        )
        assert r_fl.status == 200
        fl_id = (await r_fl.json())["task_id"]
        await _wait_v2_terminal(client, fl_id)
        fl_stored = await store.get_task(fl_id)
        assert fl_stored is not None
        assert fl_stored.task.pool_id == "fl-pool"
        assert fl_stored.task.normalized_request["frame_indices"] == [0, -1]
        assert len(fl_client.requests) == 1

        # 2) Multipart Mode A (payload JSON + file:// refs) for Ref2VA with image + MP3 audio
        form_a = aiohttp.MultipartWriter("form-data")
        payload_part = form_a.append(
            json.dumps(
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "Keep subject and voice style"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "file://ref_img"},
                            "role": "reference_image",
                        },
                        {
                            "type": "audio_url",
                            "audio_url": {"url": "file://ref_mp3"},
                            "role": "reference_audio",
                        },
                    ],
                    "duration": 5,
                    "resolution": "768P",
                    "ratio": "16:9",
                }
            ),
            {"Content-Type": "application/json"},
        )
        payload_part.set_content_disposition("form-data", name="payload")
        img_part = form_a.append(png1, {"Content-Type": "image/png"})
        img_part.set_content_disposition("form-data", name="ref_img", filename="ref.png")
        aud_part = form_a.append(mp3, {"Content-Type": "audio/mpeg"})
        aud_part.set_content_disposition("form-data", name="ref_mp3", filename="voice.mp3")

        r_ref = await client.post("/v2/video_generation", data=form_a)
        assert r_ref.status == 200
        ref_id = (await r_ref.json())["task_id"]
        await _wait_v2_terminal(client, ref_id)
        ref_stored = await store.get_task(ref_id)
        assert ref_stored is not None
        assert ref_stored.task.pool_id == "ref-pool"
        assert ref_stored.task.normalized_request["reference_kinds"] == ["image", "audio"]
        assert len(ref_client.requests) == 1

        # 3) Multipart Mode B (flat form + role-named file parts) for FL2VA last_frame only
        form_b = aiohttp.MultipartWriter("form-data")
        for k, v in (
            ("model", "MiniMax-H3"),
            ("prompt", "Ending on this exact frame"),
            ("duration", "5"),
            ("resolution", "768P"),
        ):
            p = form_b.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        lf_part = form_b.append(png2, {"Content-Type": "image/png"})
        lf_part.set_content_disposition("form-data", name="last_frame", filename="last.png")

        r_flat = await client.post("/v2/video_generation", data=form_b)
        assert r_flat.status == 200
        flat_id = (await r_flat.json())["task_id"]
        await _wait_v2_terminal(client, flat_id)
        flat_stored = await store.get_task(flat_id)
        assert flat_stored is not None
        assert flat_stored.task.pool_id == "fl-pool"
        assert flat_stored.task.normalized_request["frame_indices"] == [-1]
    finally:
        await client.close()


async def test_v2_regeneration_source_task_id_and_direct_upload(tmp_path: Path):
    source_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    fl_client = SimpleFakeClient(mp4_bytes=source_mp4)
    ic_client = SimpleFakeClient(
        detached=True, result_root=tmp_path / "artifacts"
    )
    client, _clients, store = await _make_client(
        tmp_path, fl_client=fl_client, ic_client=ic_client
    )
    try:
        # Step 1: Create & complete a 768P base task
        gen = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Golden hour coastal highway"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert gen.status == 200
        base_id = (await gen.json())["task_id"]
        await _wait_v2_terminal(client, base_id)

        # Step 2: Regenerate to 2K via source_task_id with generate_audio=False
        regen = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": base_id,
                "resolution": "2K",
                "generate_audio": False,
            },
        )
        assert regen.status == 200
        regen_id = (await regen.json())["task_id"]
        regen_done = await _wait_v2_terminal(client, regen_id)
        assert regen_done["task"]["status"] == "succeeded"
        assert regen_done["task"]["task_type"] == "regeneration"
        assert regen_done["task"]["model"] == "MiniMax-H3"
        assert regen_done["task"]["resolution"] == "2K"
        assert regen_done["task"]["video_width"] == 2560
        assert regen_done["task"]["video_height"] == 1440

        regen_stored = await store.get_task(regen_id)
        assert regen_stored is not None
        assert regen_stored.task.normalized_request["ic_caption"] == "Golden hour coastal highway"
        assert regen_stored.task.normalized_request["generate_sound"] is False

        # Step 3: Direct regeneration via Multipart base_video to 1080P
        form = aiohttp.MultipartWriter("form-data")
        for k, v in (("model", "MiniMax-H3"), ("resolution", "1080P")):
            p = form.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        vp = form.append(source_mp4, {"Content-Type": "video/mp4"})
        vp.set_content_disposition("form-data", name="base_video", filename="source.mp4")

        regen_direct = await client.post("/v2/video_regeneration", data=form)
        assert regen_direct.status == 200
        direct_id = (await regen_direct.json())["task_id"]
        direct_done = await _wait_v2_terminal(client, direct_id)
        assert direct_done["task"]["status"] == "succeeded"
        assert direct_done["task"]["resolution"] == "1080P"
        assert direct_done["task"]["video_width"] == 1920
        assert direct_done["task"]["video_height"] == 1080

        # Step 4: Direct regeneration via JSON Base64 content array
        regen_b64 = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Sharper rock textures"},
                    {
                        "type": "video_url",
                        "video_url": {"url": data_uri("video/mp4", source_mp4)},
                        "role": "base_video",
                    },
                ],
                "resolution": "2K",
            },
        )
        assert regen_b64.status == 200
        b64_id = (await regen_b64.json())["task_id"]
        b64_done = await _wait_v2_terminal(client, b64_id)
        assert b64_done["task"]["status"] == "succeeded"
        b64_stored = await store.get_task(b64_id)
        assert b64_stored is not None
        assert b64_stored.task.normalized_request["ic_caption"] == "Sharper rock textures"
    finally:
        await client.close()


async def test_v2_list_cancel_delete_and_mm_file_fetcher(tmp_path: Path):
    gate = asyncio.Event()
    fl_client = SimpleFakeClient(block_event=gate)
    png = make_png_bytes(1344, 768)
    fetcher = MockAssetFetcher({"file_99": ("first.png", "image/png", png)})
    client, _clients, _store = await _make_client(
        tmp_path,
        fl_client=fl_client,
        minimax_overrides={
            "media_sources": {
                "asset_storage": {"enabled": True, "provider": "mock"}
            }
        },
        asset_fetcher=fetcher,
    )
    try:
        # First task occupies the single worker slot
        r1 = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Task one via mm_file"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "mm_file://file_99"},
                        "role": "first_frame",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
            },
        )
        assert r1.status == 200
        id1 = (await r1.json())["task_id"]
        assert fetcher.fetched_ids == ["file_99"]

        # Wait until task 1 is running
        for _ in range(100):
            q1 = await (await client.get(f"/v2/query/video_generation/{id1}")).json()
            if q1["task"]["status"] == "running":
                break
            await asyncio.sleep(0.01)

        # Second task stays queued
        r2 = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Task two queued"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert r2.status == 200
        id2 = (await r2.json())["task_id"]

        # Running task cannot be cancelled (409)
        c1 = await client.delete(f"/v2/video_generation/{id1}")
        assert c1.status == 409
        assert (await c1.json())["error"]["code"] == "video_not_cancellable"

        # Queued task can be cancelled
        c2 = await client.delete(f"/v2/video_generation/{id2}")
        assert c2.status == 200
        assert (await c2.json())["status"] == "cancelled"

        # Release worker so task 1 finishes
        gate.set()
        await _wait_v2_terminal(client, id1)

        # List endpoint pagination + status filter
        listed = await client.get("/v2/query/video_generation?page_num=1&page_size=10&model=MiniMax-H3")
        assert listed.status == 200
        listed_body = await listed.json()
        assert {item["id"] for item in listed_body["tasks"]} == {id1, id2}
        assert listed_body["base_resp"]["status_code"] == 0

        only_cancelled = await client.get("/v2/query/video_generation?status=cancelled")
        assert [item["id"] for item in (await only_cancelled.json())["tasks"]] == [id2]

        # Delete completed task expires its artifact
        d1 = await client.delete(f"/v2/video_generation/{id1}")
        assert d1.status == 200
        assert (await d1.json())["status"] == "deleted"
        after_del = await (await client.get(f"/v2/query/video_generation/{id1}")).json()
        assert after_del["task"]["status"] == "failed"
        assert after_del["task"]["error"]["code"] == "video_expired"
    finally:
        gate.set()
        await client.close()


async def test_v2_negative_cases_and_v1_videos_isolation(tmp_path: Path):
    client, _clients, _store = await _make_client(tmp_path)
    png = make_png_bytes(1344, 768)
    try:
        # Mixed first_frame + reference_image rejected
        mixed = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "conflict"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", png)},
                        "role": "first_frame",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", png)},
                        "role": "reference_image",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
            },
        )
        assert mixed.status == 400
        assert (await mixed.json())["error"]["code"] == "conflicting_media_roles"

        # callback_url rejected in phase 1
        cb = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "hello"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "callback_url": "https://webhook.example.com/cb",
            },
        )
        assert cb.status == 400
        assert (await cb.json())["error"]["code"] == "unsupported_parameter"

        # Unknown model -> 404 with base_resp 2049
        unknown = await client.post(
            "/v2/video_generation",
            json={
                "model": "NoSuchModel",
                "content": [{"type": "text", "text": "hello"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert unknown.status == 404
        unknown_body = await unknown.json()
        assert unknown_body["base_resp"]["status_code"] == 2049

        # Regeneration with invalid resolution 768P -> 400
        bad_regen = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": "video-missing",
                "resolution": "768P",
            },
        )
        assert bad_regen.status == 400
        assert (await bad_regen.json())["error"]["code"] == "invalid_resolution"

        # Regeneration with missing source_task_id -> 404
        miss_regen = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": "video-missing",
                "resolution": "2K",
            },
        )
        assert miss_regen.status == 404
        assert (await miss_regen.json())["error"]["code"] == "source_task_not_found"

        # Existing /v1/videos error shape remains untouched (no base_resp)
        v1_bad = await client.post("/v1/videos", json={"prompt": "wrong content type"})
        assert v1_bad.status == 415
        v1_bad_body = await v1_bad.json()
        assert "base_resp" not in v1_bad_body
        assert v1_bad_body["error"]["code"] == "unsupported_media_type"
    finally:
        await client.close()


async def test_minimax_routes_absent_when_disabled(tmp_path: Path):
    cfg = parse_config(make_minimax_raw_config(tmp_path / "artifacts"))
    clients = {
        "fl-pool": SimpleFakeClient(),
        "ref-pool": SimpleFakeClient(),
        "ic-pool": SimpleFakeClient(detached=True, result_root=tmp_path / "artifacts"),
    }
    _store, _artifacts, _dispatcher, service = build_stack(cfg, clients)
    client = TestClient(TestServer(create_app(service)))
    await client.start_server()
    try:
        r_v2 = await client.post("/v2/video_generation", json={})
        r_v1 = await client.post("/v1/video_generation", json={})
        assert r_v2.status == 404
        assert r_v1.status == 404
    finally:
        await client.close()
