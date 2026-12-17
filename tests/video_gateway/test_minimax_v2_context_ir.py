# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end HTTP tests for MiniMax-H3 V2 ContextIR (/v2/h3_context_ir) and unified queries."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import aiohttp
import av
from aiohttp.test_utils import TestClient, TestServer

from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from dingo.video_gateway.context_ir.api import KEY as CONTEXT_IR_KEY
from dingo.video_gateway.context_ir.service import ContextIRService
from tests.video_gateway.test_etcd_task_store import FakeEtcd
from tests.video_gateway.test_minimax_media_resolver import (
    SimpleFakeClient,
    build_stack,
    data_uri,
    make_minimax_raw_config,
    make_mp3_bytes,
    make_mp4_bytes,
    make_png_bytes,
)


async def _make_ctx_client(
    tmp_path: Path,
    *,
    enable_context_ir: bool = True,
):
    artifacts_root = tmp_path / "artifacts"
    raw = make_minimax_raw_config(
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
    )
    if enable_context_ir:
        raw["context_ir"] = {
            "enabled": True,
            "backends": {
                "stub-http": {
                    "transport": "http",
                    "url": "http://127.0.0.1:1/unused",
                    "epoch": "test-epoch-1",
                    "max_inflight": 2,
                    "queue_limit": 16,
                    "queue_timeout_s": 120,
                }
            },
            "model_bindings": {
                "minimax-h3": "stub-http",
                "minimax-h3-ref2va": "stub-http",
            },
        }
    cfg = parse_config(raw)
    clients = {
        "fl-pool": SimpleFakeClient(
            mp4_bytes=make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
        ),
        "ref-pool": SimpleFakeClient(
            mp4_bytes=make_mp4_bytes(width=1344, height=768, frames=107, audio=True)
        ),
        "ic-pool": SimpleFakeClient(detached=True, result_root=artifacts_root),
    }
    store, _artifacts, _dispatcher, service = build_stack(cfg, clients)
    ctx_service: ContextIRService | None = None
    if enable_context_ir:
        fake_etcd = FakeEtcd()
        with patch(
            "dingo.video_gateway.context_ir.service.EtcdHttpClient",
            return_value=fake_etcd,
        ):
            app = create_app(service)
        ctx_service = app[CONTEXT_IR_KEY]
        # Prevent background dispatcher from attempting real HTTP calls; mark backend ready.
        ctx_service.dispatcher.accepting = True
        ctx_service.dispatcher.owner = "gw-test-owner"
        ctx_service.dispatcher.backend_ready.add("stub-http")
        await ctx_service.store.ensure_backend("stub-http", cfg.context_ir.backends["stub-http"])
        app.cleanup_ctx[:] = [
            hook for hook in app.cleanup_ctx if getattr(hook, "__name__", "") != "compiler_context"
        ]
    else:
        app = create_app(service)

    client = TestClient(TestServer(app))
    await client.start_server()
    return client, store, ctx_service


async def _complete_context_ir_task(
    ctx_service: ContextIRService,
    task_id: str,
    compiled_prompt: str,
    *,
    generation_parameters: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
) -> None:
    stored = await ctx_service.store.get_task(task_id)
    assert stored is not None
    task = stored.task
    result_payload = {
        "content": {"prompt": compiled_prompt},
        "generation_parameters": generation_parameters or {"seconds": 5, "fps": 24, "ratio": "16:9"},
        "target": {"frames": 107, "fps": 24},
        "references": [],
        "warnings": [],
    }
    task_root = ctx_service.artifacts.task_root(task.deployment_id, "", task.id)
    result_file = task_root / "result.json"
    result_file.write_text(json.dumps(result_payload, ensure_ascii=False), encoding="utf-8")
    raw_bytes = result_file.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    from dingo.video_gateway.models import now_ms
    from dingo.video_gateway.task_runtime.transactions import encode

    stamp = now_ms()
    completed = replace(
        task,
        status="completed",
        phase="finished",
        terminal_at_ms=stamp,
        expires_at_ms=stamp + 3600_000,
        result_path=ctx_service.artifacts.relative(result_file),
        result_sha256=sha,
        result_bytes=len(raw_bytes),
        usage=usage
        or {
            "prompt_tokens": 120,
            "completion_tokens": 80,
            "total_tokens": 200,
            "llm_requests": 1,
            "requests_with_usage": 1,
            "requests_without_usage": 0,
            "complete": True,
        },
    )
    ok, _ = await ctx_service.store.client.txn(
        [
            ctx_service.store.client.compare_mod(
                ctx_service.store.task_key(task.id), stored.revision
            )
        ],
        [
            ctx_service.store.client.put(
                ctx_service.store.task_key(task.id), encode(completed.to_dict())
            )
        ],
    )
    assert ok


async def test_v2_context_ir_disabled_returns_503(tmp_path: Path):
    client, _store, _ctx = await _make_ctx_client(tmp_path, enable_context_ir=False)
    try:
        resp = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "A quiet mountain lake"}],
                "duration": 5,
                "ratio": "16:9",
            },
        )
        assert resp.status == 503
        body = await resp.json()
        assert "base_resp" not in body
        assert body["type"] == "error"
        assert set(body) == {"type", "error", "request_id"}
        assert set(body["error"]) == {"type", "code", "message", "http_code"}
        assert body["error"]["type"] == "service_unavailable_error"
        assert body["error"]["code"] == "context_ir_disabled"
        assert body["error"]["http_code"] == "503"
        assert body["request_id"].startswith("req-")

        q = await client.get("/v2/query/video_generation/context-ir-missing")
        assert q.status == 404
        q_body = await q.json()
        assert "base_resp" not in q_body
        assert q_body["type"] == "error"
        assert q_body["error"]["type"] == "not_found_error"
        assert q_body["error"]["http_code"] == "404"
    finally:
        await client.close()


async def test_v2_context_ir_t2v_json_submit_query_complete_and_delete(tmp_path: Path):
    client, _store, ctx = await _make_ctx_client(tmp_path, enable_context_ir=True)
    assert ctx is not None
    try:
        resp = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "A red ceramic mug on a wooden desk, slow push-in."}
                ],
                "duration": 5,
                "ratio": "16:9",
                "creativity": "balanced",
                "context_ir_seed": 7,
                "response_format": "task",
            },
            headers={"Idempotency-Key": "cir-t2v-1"},
        )
        assert resp.status == 200
        created = await resp.json()
        task_id = created["task_id"]
        assert task_id.startswith("context-ir-")
        assert set(created) == {"task_id"}
        assert resp.headers["Location"] == f"/v2/query/video_generation/{task_id}"

        # Idempotent replay returns same task_id without base_resp
        replay = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "A red ceramic mug on a wooden desk, slow push-in."}
                ],
                "duration": 5,
                "ratio": "16:9",
                "creativity": "balanced",
                "context_ir_seed": 7,
                "response_format": "task",
            },
            headers={"Idempotency-Key": "cir-t2v-1"},
        )
        assert replay.status == 200
        assert await replay.json() == {"task_id": task_id}

        # Query while queued (both path and ?task_id= forms)
        q1 = await client.get(f"/v2/query/video_generation/{task_id}")
        assert q1.status == 200
        b1 = await q1.json()
        assert "base_resp" not in b1
        assert b1["task"]["id"] == task_id
        assert b1["task"]["model"] == "MiniMax-H3"
        assert b1["task"]["modality"] == "text"
        assert b1["task"]["task_type"] == "h3_context_ir"
        assert b1["task"]["status"] == "queued"

        q1_alt = await client.get(f"/v2/query/video_generation?task_id={task_id}")
        assert q1_alt.status == 200
        assert (await q1_alt.json())["task"]["id"] == task_id

        # Complete task and verify compiled prompt, modality & trimmed 3-field usage in official V2 shape
        compiled = "[Shot 1] Slow push-in on a red ceramic mug resting on warm walnut wood."
        await _complete_context_ir_task(ctx, task_id, compiled)

        q2 = await client.get(f"/v2/query/video_generation/{task_id}")
        assert q2.status == 200
        b2 = await q2.json()
        assert "base_resp" not in b2
        assert b2["task"]["status"] == "succeeded"
        assert b2["task"]["modality"] == "text"
        assert b2["task"]["task_type"] == "h3_context_ir"
        assert b2["task"]["content"]["prompt"] == compiled
        assert "generation_parameters" not in b2["task"]
        assert "warnings" not in b2["task"]
        assert b2["task"]["usage"] == {
            "prompt_tokens": 120,
            "completion_tokens": 80,
            "total_tokens": 200,
        }

        # Delete completed task -> expires cleanly (no base_resp)
        d = await client.delete(f"/v2/video_generation/{task_id}")
        assert d.status == 200
        db = await d.json()
        assert db == {"task_id": task_id, "status": "deleted"}

        q3 = await client.get(f"/v2/query/video_generation/{task_id}")
        assert q3.status == 200
        b3 = await q3.json()
        assert b3["task"]["status"] == "failed"
        assert b3["task"]["error"]["code"] == "context_ir_expired"
    finally:
        await client.close()


async def test_v2_context_ir_fl2va_and_ref2va_mp3_and_role_omission(tmp_path: Path):
    client, _store, ctx = await _make_ctx_client(tmp_path, enable_context_ir=True)
    assert ctx is not None
    try:
        # 1. FL2VA JSON Base64 first_frame + last_frame
        img1 = make_png_bytes(640, 360, (200, 40, 40))
        img2 = make_png_bytes(640, 360, (40, 40, 200))
        fl_resp = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "Smoothly transition from red room to blue room"},
                    {"type": "image_url", "role": "last_frame", "image_url": {"url": data_uri("image/png", img2)}},
                    {"type": "image_url", "role": "first_frame", "image_url": {"url": data_uri("image/png", img1)}},
                ],
                "duration": 6,
            },
        )
        assert fl_resp.status == 200
        fl_tid = (await fl_resp.json())["task_id"]
        fl_stored = await ctx.store.get_task(fl_tid)
        assert fl_stored is not None
        assert fl_stored.task.model == "minimax-h3"
        fl_req = await ctx.artifacts.read_bounded(fl_stored.task.request_path, ctx.config.result_max_bytes)
        assert fl_req["mode"] == "fl2va"
        assert [r["role"] for r in fl_req["references"]] == [
            "frame_anchor_first",
            "frame_anchor_last",
        ]
        assert all(r["role_stated"] is True for r in fl_req["references"])

        # 2. Ref2VA Multipart Mode B (reference_image + reference_audio MP3 -> WAV + role_stated=False!)
        ref_img = make_png_bytes(640, 360, (30, 160, 80))
        mp3 = make_mp3_bytes(duration_s=3.0)
        form = aiohttp.FormData()
        form.add_field("model", "MiniMax-H3")
        form.add_field("prompt", "The character speaks calmly using the reference voice.")
        form.add_field("duration", "5")
        form.add_field("ratio", "16:9")
        form.add_field("reference_image", ref_img, filename="char.png", content_type="image/png")
        form.add_field("reference_audio", mp3, filename="voice.mp3", content_type="audio/mpeg")
        ref_resp = await client.post("/v2/h3_context_ir", data=form)
        assert ref_resp.status == 200, await ref_resp.text()
        ref_tid = (await ref_resp.json())["task_id"]
        ref_stored = await ctx.store.get_task(ref_tid)
        assert ref_stored is not None
        assert ref_stored.task.model == "minimax-h3-ref2va"
        ref_req = await ctx.artifacts.read_bounded(ref_stored.task.request_path, ctx.config.result_max_bytes)
        assert ref_req["mode"] == "ref2va"
        assert len(ref_req["references"]) == 2
        # Crucial invariant: Ref2VA omits explicit role so intent_resolution stays active!
        assert all(r["role_stated"] is False for r in ref_req["references"])
        audio_entry = next(r for r in ref_req["references"] if r["kind"] == "audio")
        task_root = ctx.artifacts.task_root(ref_stored.task.deployment_id, "", ref_tid)
        with av.open(str(task_root / audio_entry["path"])) as container:
            assert container.streams.audio[0].codec_context.name.startswith("pcm_")

        # 3. Ref2VA Multipart Mode A (payload JSON + file:// part)
        form_a = aiohttp.FormData()
        form_a.add_field(
            "payload",
            json.dumps(
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "Use the image as hero character"},
                        {"type": "image_url", "role": "reference_image", "image_url": {"url": "file://hero"}},
                    ],
                    "duration": 5,
                    "ratio": "16:9",
                }
            ),
        )
        form_a.add_field("hero", ref_img, filename="hero.png", content_type="image/png")
        mode_a_resp = await client.post("/v2/h3_context_ir", data=form_a)
        assert mode_a_resp.status == 200
        assert (await mode_a_resp.json())["task_id"].startswith("context-ir-")

        # 4. Cancel queued ContextIR task via DELETE /v2/video_generation/{task_id}
        cancel_resp = await client.delete(f"/v2/video_generation/{fl_tid}")
        assert cancel_resp.status == 200
        cancel_body = await cancel_resp.json()
        assert cancel_body["status"] == "cancelled"
        q_cancel = await client.get(f"/v2/query/video_generation/{fl_tid}")
        assert (await q_cancel.json())["task"]["status"] == "cancelled"

        # 5. Negative cases: mixed roles & callback_url
        mixed = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [
                    {"type": "text", "text": "mixed"},
                    {"type": "image_url", "role": "first_frame", "image_url": {"url": data_uri("image/png", img1)}},
                    {"type": "image_url", "role": "reference_image", "image_url": {"url": data_uri("image/png", img2)}},
                ],
                "duration": 5,
            },
        )
        assert mixed.status == 400
        assert (await mixed.json())["error"]["code"] == "conflicting_media_roles"

        cb = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "cb"}],
                "duration": 5,
                "ratio": "16:9",
                "callback_url": "https://example.com/hook",
            },
        )
        assert cb.status == 400
        cb_body = await cb.json()
        assert "base_resp" not in cb_body
        assert cb_body["type"] == "error"
        assert cb_body["error"]["code"] == "unsupported_parameter"

        # 6. Removed/trimmed ContextIR parameters & invalid response_format rejected with 400
        for bad_payload, expected_code in (
            (
                {
                    "model": "MiniMax-H3",
                    "content": [{"type": "text", "text": "x"}],
                    "duration": 5,
                    "ratio": "16:9",
                    "silent": True,
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [{"type": "text", "text": "x"}],
                    "duration": 5,
                    "ratio": "16:9",
                    "dialogue": [{"speaker": "A", "line": "Hi"}],
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "x"},
                        {
                            "type": "image_url",
                            "role": "reference_image",
                            "image_url": {"url": data_uri("image/png", img1)},
                            "note": "lead actor",
                        },
                    ],
                    "duration": 5,
                    "ratio": "16:9",
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "x"},
                        {
                            "type": "image_url",
                            "role": "reference_image",
                            "image_url": {"url": data_uri("image/png", img1)},
                            "soundtrack_policy": "keep",
                        },
                    ],
                    "duration": 5,
                    "ratio": "16:9",
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [
                        {"type": "text", "text": "x"},
                        {
                            "type": "image_url",
                            "role": "reference_image",
                            "image_url": {"file_id": "file_123"},
                        },
                    ],
                    "duration": 5,
                    "ratio": "16:9",
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [{"type": "text", "text": "x"}],
                    "duration": 5,
                    "ratio": "16:9",
                    "response_format": "flat",
                },
                "unsupported_parameter",
            ),
            (
                {
                    "model": "MiniMax-H3",
                    "content": [{"type": "text", "text": "x"}],
                    "ratio": "16:9",
                },
                "missing_required_field",
            ),
        ):
            bad_resp = await client.post("/v2/h3_context_ir", json=bad_payload)
            assert bad_resp.status == 400
            bad_body = await bad_resp.json()
            assert "base_resp" not in bad_body
            assert bad_body["type"] == "error"
            assert bad_body["error"]["type"] == "bad_request_error"
            assert bad_body["error"]["code"] == expected_code
            assert bad_body["error"]["http_code"] == "400"
            assert "param" not in bad_body["error"]
    finally:
        await client.close()


async def test_v2_unified_list_merges_and_filters_video_and_context_ir(tmp_path: Path):
    client, _store, ctx = await _make_ctx_client(tmp_path, enable_context_ir=True)
    assert ctx is not None
    try:
        # Submit 1 video task and 1 context-ir task
        v_resp = await client.post(
            "/v2/video_generation",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "sunrise"}],
                "duration": 5,
                "resolution": "768P",
                "ratio": "16:9",
            },
        )
        assert v_resp.status == 200
        v_tid = (await v_resp.json())["task_id"]

        c_resp = await client.post(
            "/v2/h3_context_ir",
            json={
                "model": "MiniMax-H3",
                "content": [{"type": "text", "text": "sunrise prompt"}],
                "duration": 5,
                "ratio": "16:9",
            },
        )
        assert c_resp.status == 200
        c_tid = (await c_resp.json())["task_id"]
        await _complete_context_ir_task(ctx, c_tid, "Compiled sunrise prompt")

        # Unfiltered list contains both tasks
        all_resp = await client.get("/v2/query/video_generation?page_num=1&page_size=20")
        assert all_resp.status == 200
        all_tasks = (await all_resp.json())["tasks"]
        ids = {t["id"] for t in all_tasks}
        assert {v_tid, c_tid}.issubset(ids)

        # task_type=h3_context_ir returns only ContextIR task with prompt content
        cir_only = await client.get("/v2/query/video_generation?task_type=h3_context_ir")
        assert cir_only.status == 200
        cir_tasks = (await cir_only.json())["tasks"]
        assert [t["id"] for t in cir_tasks] == [c_tid]
        assert cir_tasks[0]["content"]["prompt"] == "Compiled sunrise prompt"

        # task_type=generation returns only video task
        gen_only = await client.get("/v2/query/video_generation?task_type=generation")
        assert gen_only.status == 200
        gen_tasks = (await gen_only.json())["tasks"]
        assert [t["id"] for t in gen_tasks] == [v_tid]

        # Invalid task_type returns 400
        bad_type = await client.get("/v2/query/video_generation?task_type=unknown")
        assert bad_type.status == 400
    finally:
        await client.close()
