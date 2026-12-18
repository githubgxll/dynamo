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

from dingo.video_gateway.adapters.h3_ic import DEFAULT_CAPTION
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
        assert "base_resp" not in body
        if body["task"]["status"] in {"succeeded", "failed", "cancelled"}:
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(f"V2 task {task_id} did not reach terminal state")


def _assert_v2_error(
    body: dict[str, Any],
    *,
    http_status: int,
    error_type: str,
    code: str,
    request_id: str | None = None,
) -> None:
    assert "base_resp" not in body
    assert set(body) == {"type", "error", "request_id"}
    assert body["type"] == "error"
    err = body["error"]
    assert set(err) == {"type", "code", "message", "http_code"}
    assert err["type"] == error_type
    assert err["code"] == code
    assert err["http_code"] == str(http_status)
    assert isinstance(err["message"], str) and err["message"]
    if request_id is not None:
        assert body["request_id"] == request_id
    else:
        assert isinstance(body["request_id"], str) and body["request_id"].startswith("req-")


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
        assert set(created) == {"task_id"}
        assert resp.headers["Location"] == f"/v2/query/video_generation/{task_id}"

        # Idempotent replay returns same task_id without base_resp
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
        replay_body = await replay.json()
        assert replay_body == {"task_id": task_id}

        # Conflicting idempotency key returns 409 in official V2 error format
        conflict = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Different prompt"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
            headers={
                "Idempotency-Key": "v2-t2v-001",
                "X-Request-Id": "req-custom-conflict-1",
            },
        )
        assert conflict.status == 409
        conflict_body = await conflict.json()
        _assert_v2_error(
            conflict_body,
            http_status=409,
            error_type="conflict_error",
            code="idempotency_conflict",
            request_id="req-custom-conflict-1",
        )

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
        assert task["usage"] == {
            "total_seconds": 5,
            "input_seconds": 0,
            "output_seconds": 5,
            "input_image_count": 0,
            "input_audio_seconds": 0,
        }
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
        fl_done = await _wait_v2_terminal(client, fl_id)
        assert fl_done["task"]["usage"] == {
            "total_seconds": 5,
            "input_seconds": 0,
            "output_seconds": 5,
            "input_image_count": 2,
            "input_audio_seconds": 0,
        }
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
        ref_done = await _wait_v2_terminal(client, ref_id)
        assert ref_done["task"]["usage"]["total_seconds"] == 5
        assert ref_done["task"]["usage"]["input_seconds"] == 0
        assert ref_done["task"]["usage"]["output_seconds"] == 5
        assert ref_done["task"]["usage"]["input_image_count"] == 1
        assert ref_done["task"]["usage"]["input_audio_seconds"] in {2, 3}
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
        regen_created = await regen.json()
        assert set(regen_created) == {"task_id"}
        regen_id = regen_created["task_id"]
        assert regen.headers["Location"] == f"/v2/query/video_generation/{regen_id}"
        regen_done = await _wait_v2_terminal(client, regen_id)
        assert regen_done["task"]["status"] == "succeeded"
        assert regen_done["task"]["task_type"] == "regeneration"
        assert regen_done["task"]["model"] == "MiniMax-H3"
        assert regen_done["task"]["resolution"] == "2K"
        assert regen_done["task"]["duration"] == 5
        assert regen_done["task"]["video_width"] == 2560
        assert regen_done["task"]["video_height"] == 1440
        assert regen_done["task"]["usage"] == {
            "total_seconds": 5,
            "input_seconds": 0,
            "output_seconds": 5,
            "input_image_count": 0,
            "input_audio_seconds": 0,
        }

        regen_stored = await store.get_task(regen_id)
        assert regen_stored is not None
        assert regen_stored.task.normalized_request["ic_caption"] == "Golden hour coastal highway"
        assert regen_stored.task.normalized_request["generate_sound"] is False

        # Step 3: Direct regeneration via flat Multipart base_video to 1080P (107 frames -> 4s)
        form = aiohttp.MultipartWriter("form-data")
        for k, v in (("model", "MiniMax-H3"), ("resolution", "1080P"), ("response_format", "task")):
            p = form.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        vp = form.append(source_mp4, {"Content-Type": "video/mp4"})
        vp.set_content_disposition("form-data", name="base_video", filename="source.mp4")

        regen_direct = await client.post("/v2/video_regeneration", data=form)
        assert regen_direct.status == 200
        direct_created = await regen_direct.json()
        assert set(direct_created) == {"task_id"}
        direct_id = direct_created["task_id"]
        direct_done = await _wait_v2_terminal(client, direct_id)
        assert direct_done["task"]["status"] == "succeeded"
        assert direct_done["task"]["resolution"] == "1080P"
        assert direct_done["task"]["duration"] == 4
        assert direct_done["task"]["video_width"] == 1920
        assert direct_done["task"]["video_height"] == 1080
        assert direct_done["task"]["usage"] == {
            "total_seconds": 4,
            "input_seconds": 0,
            "output_seconds": 4,
            "input_image_count": 0,
            "input_audio_seconds": 0,
        }
        direct_stored = await store.get_task(direct_id)
        assert direct_stored is not None
        assert direct_stored.task.normalized_request["ic_caption"] == DEFAULT_CAPTION

        # Step 4: Direct regeneration via JSON top-level base_video Data URI string
        regen_b64 = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "base_video": data_uri("video/mp4", source_mp4),
                "resolution": "2K",
                "response_format": "task",
            },
        )
        assert regen_b64.status == 200
        b64_created = await regen_b64.json()
        assert set(b64_created) == {"task_id"}
        b64_id = b64_created["task_id"]
        b64_done = await _wait_v2_terminal(client, b64_id)
        assert b64_done["task"]["status"] == "succeeded"
        assert b64_done["task"]["duration"] == 4
        assert b64_done["task"]["usage"] == {
            "total_seconds": 4,
            "input_seconds": 0,
            "output_seconds": 4,
            "input_image_count": 0,
            "input_audio_seconds": 0,
        }
        b64_stored = await store.get_task(b64_id)
        assert b64_stored is not None
        assert b64_stored.task.normalized_request["ic_caption"] == DEFAULT_CAPTION

        # Step 5: Removed/invalid regeneration fields rejected with V2 error format
        rej_content = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {
                        "type": "video_url",
                        "video_url": {"url": data_uri("video/mp4", source_mp4)},
                        "role": "base_video",
                    }
                ],
                "resolution": "2K",
            },
        )
        assert rej_content.status == 400
        _assert_v2_error(
            await rej_content.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

        rej_prompt = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": base_id,
                "prompt": "do not accept external prompt",
                "resolution": "2K",
            },
        )
        assert rej_prompt.status == 400
        _assert_v2_error(
            await rej_prompt.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

        rej_both = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": base_id,
                "base_video": data_uri("video/mp4", source_mp4),
                "resolution": "2K",
            },
        )
        assert rej_both.status == 400
        _assert_v2_error(
            await rej_both.json(),
            http_status=400,
            error_type="bad_request_error",
            code="conflicting_media_source",
        )

        rej_obj_bv = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "base_video": {"url": data_uri("video/mp4", source_mp4)},
                "resolution": "2K",
            },
        )
        assert rej_obj_bv.status == 400
        _assert_v2_error(
            await rej_obj_bv.json(),
            http_status=400,
            error_type="bad_request_error",
            code="invalid_source_video",
        )

        form_payload = aiohttp.MultipartWriter("form-data")
        pp = form_payload.append(
            json.dumps({"model": "MiniMax-H3", "resolution": "2K"}),
            {"Content-Type": "application/json"},
        )
        pp.set_content_disposition("form-data", name="payload")
        vp2 = form_payload.append(source_mp4, {"Content-Type": "video/mp4"})
        vp2.set_content_disposition("form-data", name="base_video", filename="source.mp4")
        rej_mp_payload = await client.post("/v2/video_regeneration", data=form_payload)
        assert rej_mp_payload.status == 400
        _assert_v2_error(
            await rej_mp_payload.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

        form_prompt = aiohttp.MultipartWriter("form-data")
        for k, v in (("model", "MiniMax-H3"), ("resolution", "2K"), ("prompt", "nope")):
            p = form_prompt.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        vp3 = form_prompt.append(source_mp4, {"Content-Type": "video/mp4"})
        vp3.set_content_disposition("form-data", name="base_video", filename="source.mp4")
        rej_mp_prompt = await client.post("/v2/video_regeneration", data=form_prompt)
        assert rej_mp_prompt.status == 400
        _assert_v2_error(
            await rej_mp_prompt.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )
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
        _assert_v2_error(
            await c1.json(),
            http_status=409,
            error_type="conflict_error",
            code="video_not_cancellable",
        )

        # Queued task can be cancelled
        c2 = await client.delete(f"/v2/video_generation/{id2}")
        assert c2.status == 200
        c2_body = await c2.json()
        assert c2_body == {"task_id": id2, "status": "cancelled"}

        # Release worker so task 1 finishes
        gate.set()
        await _wait_v2_terminal(client, id1)

        # List endpoint pagination + status filter (no base_resp)
        listed = await client.get("/v2/query/video_generation?page_num=1&page_size=10&model=MiniMax-H3")
        assert listed.status == 200
        listed_body = await listed.json()
        assert {item["id"] for item in listed_body["tasks"]} == {id1, id2}
        assert set(listed_body) == {"tasks", "page_num", "page_size", "has_more"}

        only_cancelled = await client.get("/v2/query/video_generation?status=cancelled")
        assert [item["id"] for item in (await only_cancelled.json())["tasks"]] == [id2]

        # Delete completed task expires its artifact
        d1 = await client.delete(f"/v2/video_generation/{id1}")
        assert d1.status == 200
        assert await d1.json() == {"task_id": id1, "status": "deleted"}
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

        # Unknown model -> 404 in official V2 error format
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
        _assert_v2_error(
            await unknown.json(),
            http_status=404,
            error_type="not_found_error",
            code="model_not_found",
        )

        # Missing required duration / resolution -> 400 (no server fallback)
        no_dur = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "hello"}],
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert no_dur.status == 400
        _assert_v2_error(
            await no_dur.json(),
            http_status=400,
            error_type="bad_request_error",
            code="missing_required_field",
        )

        no_res = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "hello"}],
                "duration": 5,
                "ratio": "16:9",
            },
        )
        assert no_res.status == 400
        _assert_v2_error(
            await no_res.json(),
            http_status=400,
            error_type="bad_request_error",
            code="missing_required_field",
        )

        # Standalone file_id key in content item is rejected on V2
        standalone_fid = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": "image_url",
                        "image_url": {"file_id": "file_123"},
                        "role": "first_frame",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
            },
        )
        assert standalone_fid.status == 400
        _assert_v2_error(
            await standalone_fid.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

        # response_format="flat" rejected on generation and regeneration
        bad_fmt = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "hello"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
                "response_format": "flat",
            },
        )
        assert bad_fmt.status == 400
        _assert_v2_error(
            await bad_fmt.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

        bad_regen_fmt = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": "video-missing",
                "resolution": "2K",
                "response_format": "flat",
            },
        )
        assert bad_regen_fmt.status == 400
        _assert_v2_error(
            await bad_regen_fmt.json(),
            http_status=400,
            error_type="bad_request_error",
            code="unsupported_parameter",
        )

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


async def test_v2_ref2va_adaptive_ratio_usage_and_v1_isolation(tmp_path: Path):
    ref_client = SimpleFakeClient()
    client, _clients, store = await _make_client(tmp_path, ref_client=ref_client)
    portrait_png = make_png_bytes(360, 640, (40, 80, 120))
    landscape_mp4 = make_mp4_bytes(width=1344, height=768, frames=96, audio=False)
    try:
        # 1) Ref2VA with explicit ratio="adaptive" and portrait image -> snaps to 9:16
        r_img = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Portrait subject walking"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", portrait_png)},
                        "role": "reference_image",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
                "ratio": "adaptive",
                "response_format": "task",
            },
        )
        assert r_img.status == 200
        img_id = (await r_img.json())["task_id"]
        img_done = await _wait_v2_terminal(client, img_id)
        assert img_done["task"]["status"] == "succeeded"
        assert img_done["task"]["ratio"] == "9:16"
        assert img_done["task"]["video_width"] == 768
        assert img_done["task"]["video_height"] == 1344
        assert img_done["task"]["usage"] == {
            "total_seconds": 5,
            "input_seconds": 0,
            "output_seconds": 5,
            "input_image_count": 1,
            "input_audio_seconds": 0,
        }
        img_stored = await store.get_task(img_id)
        assert img_stored is not None
        assert img_stored.task.pool_id == "ref-pool"

        # 2) Ref2VA with omitted ratio + landscape 4s video + portrait image -> video takes priority (16:9)
        r_vid = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Combine motion and portrait subject"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", portrait_png)},
                        "role": "reference_image",
                    },
                    {
                        "type": "video_url",
                        "video_url": {"url": data_uri("video/mp4", landscape_mp4)},
                        "role": "reference_video",
                    },
                ],
                "duration": 5,
                "resolution": "768P",
            },
        )
        assert r_vid.status == 200
        vid_id = (await r_vid.json())["task_id"]
        vid_done = await _wait_v2_terminal(client, vid_id)
        assert vid_done["task"]["status"] == "succeeded"
        assert vid_done["task"]["ratio"] == "16:9"
        assert vid_done["task"]["video_width"] == 1344
        assert vid_done["task"]["video_height"] == 768
        assert vid_done["task"]["usage"] == {
            "total_seconds": 9,
            "input_seconds": 4,
            "output_seconds": 5,
            "input_image_count": 1,
            "input_audio_seconds": 0,
        }

        # 3) Native /v1/videos Ref2VA still rejects ratio="adaptive"
        form = aiohttp.FormData()
        form.add_field("model", "minimax-h3-ref2va")
        form.add_field("prompt", "v1 ref2va adaptive should fail")
        form.add_field("seconds", "5")
        form.add_field("resolution", "768P")
        form.add_field("ratio", "adaptive")
        form.add_field(
            "input_references",
            portrait_png,
            filename="portrait.png",
            content_type="image/png",
        )
        v1_resp = await client.post("/v1/videos", data=form)
        assert v1_resp.status == 400
        assert (await v1_resp.json())["error"]["code"] == "unsupported_adaptive_ratio"
    finally:
        await client.close()


async def test_v2_regeneration_ic_source_task_silent_and_adaptive_and_isolation(tmp_path: Path):
    from dingo.video_gateway.adapters.h3_resolution import plan_fl2va_adaptive
    from dingo.common.video_super_resolution import H3_SR_PROFILE_V3
    from dingo.video_gateway.adapters.seedvr2 import probe_source

    silent_base_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=False)
    adaptive_base_mp4 = make_mp4_bytes(width=1152, height=768, frames=107, audio=True)

    fl_client = SimpleFakeClient(mp4_bytes=silent_base_mp4)
    ic_client = SimpleFakeClient(detached=True, result_root=tmp_path / "artifacts")
    client, _clients, store = await _make_client(
        tmp_path, fl_client=fl_client, ic_client=ic_client
    )
    try:
        # 1) Create silent 768P task (generate_audio=False)
        r_silent = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Silent studio lighting loop"}],
                "duration": 4,
                "resolution": "768P",
                "ratio": "16:9",
                "generate_audio": False,
            },
        )
        assert r_silent.status == 200
        silent_base_id = (await r_silent.json())["task_id"]
        silent_base_done = await _wait_v2_terminal(client, silent_base_id)
        assert silent_base_done["task"]["status"] == "succeeded"

        # 1a) source_task_id on silent 768P (omitting generate_audio) -> succeeds with silent 1080P
        r_silent_regen = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": silent_base_id,
                "resolution": "1080P",
            },
        )
        assert r_silent_regen.status == 200
        silent_regen_id = (await r_silent_regen.json())["task_id"]
        silent_regen_done = await _wait_v2_terminal(client, silent_regen_id)
        assert silent_regen_done["task"]["status"] == "succeeded"
        assert silent_regen_done["task"]["video_width"] == 1920
        assert silent_regen_done["task"]["video_height"] == 1080
        assert silent_regen_done["task"]["duration"] == 4
        dl_silent = await client.get(silent_regen_done["task"]["content"]["url"])
        assert dl_silent.status == 200
        silent_out = tmp_path / "silent_regen_out.mp4"
        silent_out.write_bytes(await dl_silent.read())
        probed_silent = probe_source(silent_out, require_cfr=True)
        assert probed_silent["audio"] is False
        assert (probed_silent["width"], probed_silent["height"]) == (1920, 1080)
        ic_env_silent = json.loads(ic_client.requests[-1]["payload"]["input_reference"])
        assert ic_env_silent["geometry"]["audio"] is False

        # 1b) source_task_id on silent 768P with explicit generate_audio=True -> 400
        r_silent_audio_true = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": silent_base_id,
                "resolution": "1080P",
                "generate_audio": True,
            },
        )
        assert r_silent_audio_true.status == 400
        _assert_v2_error(
            await r_silent_audio_true.json(),
            http_status=400,
            error_type="bad_request_error",
            code="invalid_source_video",
        )

        # 2) Create FL2VA non-standard adaptive 768P task (3:2 -> 1152x768)
        fl_client.mp4_bytes = adaptive_base_mp4
        png_3x2 = make_png_bytes(1500, 1000, (120, 90, 60))
        r_adapt = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Warm 3:2 vintage film harbor scene"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", png_3x2)},
                        "role": "first_frame",
                    },
                ],
                "duration": 4,
                "resolution": "768P",
                "ratio": "adaptive",
            },
        )
        assert r_adapt.status == 200
        adapt_base_id = (await r_adapt.json())["task_id"]
        adapt_base_done = await _wait_v2_terminal(client, adapt_base_id)
        assert adapt_base_done["task"]["status"] == "succeeded"
        assert adapt_base_done["task"]["video_width"] == 1152
        assert adapt_base_done["task"]["video_height"] == 768
        assert adapt_base_done["task"]["ratio"] == "3:2"

        # 2a) JSON source_task_id -> 1080P adaptive (1620x1080, ratio="3:2")
        r_adapt_1080 = await client.post(
            "/v2/video_regeneration",
            json={
                "model": "MiniMax-H3",
                "source_task_id": adapt_base_id,
                "resolution": "1080P",
            },
        )
        assert r_adapt_1080.status == 200
        adapt_1080_id = (await r_adapt_1080.json())["task_id"]
        adapt_1080_done = await _wait_v2_terminal(client, adapt_1080_id)
        assert adapt_1080_done["task"]["status"] == "succeeded"
        assert adapt_1080_done["task"]["resolution"] == "1080P"
        assert adapt_1080_done["task"]["ratio"] == "3:2"
        assert adapt_1080_done["task"]["video_width"] == 1620
        assert adapt_1080_done["task"]["video_height"] == 1080
        ic_env_1080 = json.loads(ic_client.requests[-1]["payload"]["input_reference"])
        assert ic_env_1080["geometry"]["source"] == [1152, 768]
        assert ic_env_1080["geometry"]["delivery"] == [1620, 1080]
        assert ic_env_1080["geometry"]["audio"] is True

        # 2b) Flat multipart source_task_id -> 2K adaptive
        plan_2k = plan_fl2va_adaptive(1152, 768, "2K", sr_profile=H3_SR_PROFILE_V3)
        form_2k = aiohttp.MultipartWriter("form-data")
        for k, v in (
            ("model", "MiniMax-H3"),
            ("source_task_id", adapt_base_id),
            ("resolution", "2K"),
        ):
            p = form_2k.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        r_adapt_2k = await client.post("/v2/video_regeneration", data=form_2k)
        assert r_adapt_2k.status == 200
        adapt_2k_id = (await r_adapt_2k.json())["task_id"]
        adapt_2k_done = await _wait_v2_terminal(client, adapt_2k_id)
        assert adapt_2k_done["task"]["status"] == "succeeded"
        assert adapt_2k_done["task"]["resolution"] == "2K"
        assert adapt_2k_done["task"]["video_width"] == plan_2k.output_width
        assert adapt_2k_done["task"]["video_height"] == plan_2k.output_height
        assert adapt_2k_done["task"]["ratio"] == plan_2k.aspect_ratio

        # 3) Isolation: direct base_video still rejects silent & non-standard 3:2
        for label, raw_mp4 in (("silent", silent_base_mp4), ("adaptive_3x2", adaptive_base_mp4)):
            rej = await client.post(
                "/v2/video_regeneration",
                json={
                    "model": "MiniMax-H3",
                    "base_video": data_uri("video/mp4", raw_mp4),
                    "resolution": "1080P",
                },
            )
            assert rej.status == 400, f"expected 400 for direct base_video {label}"
            _assert_v2_error(
                await rej.json(),
                http_status=400,
                error_type="bad_request_error",
                code="invalid_source_video",
            )

            # Native /v1/videos/regenerate also still rejects silent & 3:2
            v1_form = aiohttp.FormData()
            v1_form.add_field("model", "minimax-h3")
            v1_form.add_field("resolution", "1080P")
            v1_form.add_field(
                "base_video",
                raw_mp4,
                filename=f"{label}.mp4",
                content_type="video/mp4",
            )
            v1_rej = await client.post("/v1/videos/regenerate", data=v1_form)
            assert v1_rej.status == 400, f"expected 400 for /v1/videos/regenerate {label}"
            assert (await v1_rej.json())["error"]["code"] == "invalid_source_video"
    finally:
        await client.close()


async def test_v2_regeneration_seedvr2_still_rejects_silent_and_adaptive_source_task(
    tmp_path: Path,
):
    artifacts_root = tmp_path / "artifacts"
    raw_cfg = make_minimax_raw_config(
        artifacts_root,
        minimax_api={
            "enabled": True,
            "models": {
                "MiniMax-H3": {
                    "fl2va_model": "minimax-h3",
                    "ref2va_model": "minimax-h3-ref2va",
                    "regeneration_model": "minimax-h3",
                }
            },
        },
        include_ic_regen=False,
    )
    raw_cfg["pools"].append(
        {
            "pool_id": "seedvr2-pool",
            "served_models": ["seedvr2-sr"],
            "backend_model": "seedvr2-sr",
            "backend_target": "dyn://scope.sr.generate",
            "execution_mode": "detached",
            "adapter": {
                "name": "seedvr2",
                "workflow": "sr_only",
                "storage_id": "test-store",
            },
            "scheduling": {
                "worker_capacity": 1,
                "worker_prefetch_capacity": 0,
                "queue_limit": 32,
                "accept_without_workers": False,
                "execution_timeout_s": 10,
                "abort_grace_s": 0.1,
                "discovery_interval_s": 0.01,
                "dispatch_interval_s": 0.01,
            },
        }
    )
    raw_cfg["upscale_routes"] = {"minimax-h3": "seedvr2-pool"}
    cfg = parse_config(raw_cfg)
    silent_mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=False)
    adaptive_mp4 = make_mp4_bytes(width=1152, height=768, frames=107, audio=True)
    fl_client = SimpleFakeClient(mp4_bytes=silent_mp4)
    clients = {
        "fl-pool": fl_client,
        "ref-pool": SimpleFakeClient(),
        "seedvr2-pool": SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    _store, _artifacts, _dispatcher, service = build_stack(cfg, clients)
    client = TestClient(TestServer(create_app(service)))
    await client.start_server()
    try:
        r_silent = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "Silent base for SeedVR2 guard"}],
                "duration": 4,
                "resolution": "768P",
                "ratio": "16:9",
                "generate_audio": False,
            },
        )
        assert r_silent.status == 200
        silent_id = (await r_silent.json())["task_id"]
        assert (await _wait_v2_terminal(client, silent_id))["task"]["status"] == "succeeded"

        rej_silent = await client.post(
            "/v2/video_regeneration",
            json={"model": "MiniMax-H3", "source_task_id": silent_id, "resolution": "1080P"},
        )
        assert rej_silent.status == 400
        _assert_v2_error(
            await rej_silent.json(),
            http_status=400,
            error_type="bad_request_error",
            code="invalid_source_video",
        )

        fl_client.mp4_bytes = adaptive_mp4
        r_adapt = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "3:2 adaptive base for SeedVR2 guard"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri("image/png", make_png_bytes(1500, 1000))},
                        "role": "first_frame",
                    },
                ],
                "duration": 4,
                "resolution": "768P",
                "ratio": "adaptive",
            },
        )
        assert r_adapt.status == 200
        adapt_id = (await r_adapt.json())["task_id"]
        assert (await _wait_v2_terminal(client, adapt_id))["task"]["status"] == "succeeded"

        rej_adapt = await client.post(
            "/v2/video_regeneration",
            json={"model": "MiniMax-H3", "source_task_id": adapt_id, "resolution": "1080P"},
        )
        assert rej_adapt.status == 400
        _assert_v2_error(
            await rej_adapt.json(),
            http_status=400,
            error_type="bad_request_error",
            code="invalid_source_video",
        )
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
