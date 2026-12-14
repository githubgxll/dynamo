# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end HTTP tests for legacy MiniMax V1 compatible video APIs."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp.test_utils import TestClient, TestServer

from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from tests.video_gateway.test_minimax_media_resolver import (
    SimpleFakeClient,
    build_stack,
    data_uri,
    make_minimax_raw_config,
    make_mp4_bytes,
    make_png_bytes,
)


async def _make_v1_client(
    tmp_path: Path,
    *,
    fl_client: SimpleFakeClient | None = None,
    ref_client: SimpleFakeClient | None = None,
    v1_compat_enabled: bool = True,
    public_base_url: str | None = None,
):
    artifacts_root = tmp_path / "artifacts"
    cfg = parse_config(
        make_minimax_raw_config(
            artifacts_root,
            minimax_api={
                "enabled": True,
                "public_base_url": public_base_url,
                "v1_compat_enabled": v1_compat_enabled,
                "models": {
                    "MiniMax-H3": {
                        "fl2va_model": "minimax-h3",
                        "ref2va_model": "minimax-h3-ref2va",
                    },
                    "MiniMax-Hailuo-2.3": {
                        "fl2va_model": "minimax-h3",
                        "ref2va_model": "minimax-h3-ref2va",
                    },
                    "S2V-01": {
                        "ref2va_model": "minimax-h3-ref2va",
                    },
                },
            },
        )
    )
    clients = {
        "fl-pool": fl_client or SimpleFakeClient(),
        "ref-pool": ref_client or SimpleFakeClient(),
        "ic-pool": SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    store, _artifacts, _dispatcher, service = build_stack(cfg, clients)
    client = TestClient(TestServer(create_app(service)))
    await client.start_server()
    return client, clients, store


async def _wait_v1_terminal(client: TestClient, task_id: str) -> dict[str, Any]:
    for _ in range(300):
        resp = await client.get(f"/v1/query/video_generation?task_id={task_id}")
        assert resp.status == 200
        body = await resp.json()
        if body["status"] in {"Success", "Fail"}:
            return body
        await asyncio.sleep(0.01)
    raise AssertionError(f"V1 task {task_id} did not reach terminal state")


async def test_v1_t2v_defaults_query_and_files_retrieve(tmp_path: Path):
    mp4 = make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
    fl_client = SimpleFakeClient(mp4_bytes=mp4)
    client, _clients, store = await _make_v1_client(tmp_path, fl_client=fl_client)
    try:
        # V1 defaults fill resolution=768P, duration=6, ratio=16:9
        resp = await client.post(
            "/v1/video_generation",
            json={
                "model": "MiniMax-Hailuo-2.3",
                "prompt": "A boat drifting through foggy pines",
            },
        )
        assert resp.status == 200
        body = await resp.json()
        task_id = body["task_id"]
        assert body["base_resp"] == {"status_code": 0, "status_msg": "success"}

        done = await _wait_v1_terminal(client, task_id)
        assert done["task_id"] == task_id
        assert done["status"] == "Success"
        assert done["file_id"] == task_id
        assert done["video_width"] == 1344
        assert done["video_height"] == 768
        assert done["base_resp"]["status_code"] == 0

        stored = await store.get_task(task_id)
        assert stored is not None
        assert stored.task.normalized_request["seconds"] == 6.0

        # Retrieve file metadata and download via relative download_url
        ret = await client.get(f"/v1/files/retrieve?file_id={done['file_id']}")
        assert ret.status == 200
        ret_body = await ret.json()
        assert ret_body["base_resp"]["status_code"] == 0
        file_obj = ret_body["file"]
        assert file_obj["file_id"] == task_id
        assert file_obj["bytes"] == len(mp4)
        assert file_obj["filename"] == f"{task_id}.mp4"
        assert file_obj["purpose"] == "video_generation"
        assert file_obj["download_url"] == f"/v2/video_generation/{task_id}/content"

        dl = await client.get(file_obj["download_url"])
        assert dl.status == 200
        assert await dl.read() == mp4
    finally:
        await client.close()


async def test_v1_subject_reference_and_multipart_keyframes(tmp_path: Path):
    fl_client = SimpleFakeClient()
    ref_client = SimpleFakeClient()
    client, _clients, store = await _make_v1_client(
        tmp_path, fl_client=fl_client, ref_client=ref_client
    )
    png = make_png_bytes(1344, 768)
    try:
        # S2V-01 with subject_reference routes to ref-pool
        r_s2v = await client.post(
            "/v1/video_generation",
            json={
                "model": "S2V-01",
                "prompt": "Character walking in rain",
                "ratio": "16:9",
                "subject_reference": [
                    {
                        "type": "character",
                        "image": [data_uri("image/png", png)],
                    }
                ],
            },
        )
        assert r_s2v.status == 200
        s2v_id = (await r_s2v.json())["task_id"]
        done = await _wait_v1_terminal(client, s2v_id)
        assert done["status"] == "Success"
        stored = await store.get_task(s2v_id)
        assert stored is not None
        assert stored.task.pool_id == "ref-pool"
        assert stored.task.normalized_request["reference_kinds"] == ["image"]

        # Multipart flat form with first_frame_image + last_frame_image -> fl-pool
        form = aiohttp.MultipartWriter("form-data")
        for k, v in (
            ("model", "MiniMax-H3"),
            ("prompt", "Morph from frame 1 to frame 2"),
            ("duration", "5"),
            ("resolution", "768P"),
        ):
            p = form.append(v, {"Content-Type": "text/plain; charset=utf-8"})
            p.set_content_disposition("form-data", name=k)
        p1 = form.append(png, {"Content-Type": "image/png"})
        p1.set_content_disposition("form-data", name="first_frame_image", filename="f1.png")
        p2 = form.append(png, {"Content-Type": "image/png"})
        p2.set_content_disposition("form-data", name="last_frame_image", filename="f2.png")

        r_mp = await client.post("/v1/video_generation", data=form)
        assert r_mp.status == 200
        mp_id = (await r_mp.json())["task_id"]
        await _wait_v1_terminal(client, mp_id)
        mp_stored = await store.get_task(mp_id)
        assert mp_stored is not None
        assert mp_stored.task.pool_id == "fl-pool"
        assert mp_stored.task.normalized_request["frame_indices"] == [0, -1]
    finally:
        await client.close()


async def test_v1_failure_status_and_file_retrieve_errors(tmp_path: Path):
    fl_client = SimpleFakeClient(fail_message="synthetic worker boom")
    client, _clients, _store = await _make_v1_client(tmp_path, fl_client=fl_client)
    try:
        r = await client.post(
            "/v1/video_generation",
            json={"model": "MiniMax-H3", "prompt": "will fail"},
        )
        assert r.status == 200
        tid = (await r.json())["task_id"]
        failed = await _wait_v1_terminal(client, tid)
        assert failed["status"] == "Fail"
        assert failed["base_resp"]["status_code"] != 0
        assert failed["base_resp"]["status_msg"] == "video Worker execution or result validation failed"

        # Retrieve failed file -> 422
        ret_fail = await client.get(f"/v1/files/retrieve?file_id={tid}")
        assert ret_fail.status == 422

        # Retrieve missing file -> 404
        ret_miss = await client.get("/v1/files/retrieve?file_id=video-missing")
        assert ret_miss.status == 404
        assert (await ret_miss.json())["base_resp"]["status_code"] == 2049

        # Unsupported prompt_optimizer=true -> 400
        opt = await client.post(
            "/v1/video_generation",
            json={
                "model": "MiniMax-H3",
                "prompt": "test",
                "prompt_optimizer": True,
            },
        )
        assert opt.status == 400
        assert (await opt.json())["error"]["code"] == "unsupported_parameter"
    finally:
        await client.close()


async def test_v1_compat_toggle_off_keeps_v2_active(tmp_path: Path):
    client, _clients, _store = await _make_v1_client(
        tmp_path, v1_compat_enabled=False
    )
    try:
        v1_resp = await client.post(
            "/v1/video_generation",
            json={"model": "MiniMax-H3", "prompt": "disabled v1"},
        )
        assert v1_resp.status == 404

        v2_resp = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "v2 still active"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert v2_resp.status == 200
    finally:
        await client.close()
