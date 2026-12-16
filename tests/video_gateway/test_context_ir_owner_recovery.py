# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ContextIRDispatcher owner lease recovery, fencing, sweep safety, and /ready."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from dingo.context_ir.runtime import create_task_manager
from dingo.video_gateway.adapters.minimax_h3 import MiniMaxH3VideoAdapter
from dingo.video_gateway.api import error_middleware, install_state, ready
from dingo.video_gateway.context_ir.api import KEY, register
from dingo.video_gateway.context_ir.config import BackendConfig, ContextIRConfig
from dingo.video_gateway.context_ir.service import ContextIRService
from dingo.video_gateway.errors import EtcdLeaseNotFound, StoreUnavailable
from tests.video_gateway.test_context_ir_http import form
from tests.video_gateway.test_etcd_task_store import FakeEtcd


async def _wait_for(predicate, *, timeout: float = 5.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if asyncio.iscoroutine(value):
            value = await value
        if value:
            return value
        await asyncio.sleep(interval)
    raise AssertionError("timed out waiting for condition")


async def _wait_terminal(client: TestClient, task_id: str, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        resp = await client.get(f"/v1/context-ir/{task_id}")
        last = await resp.json()
        if last.get("status") in {"completed", "failed", "cancelled"}:
            return last
        await asyncio.sleep(0.05)
    raise AssertionError(f"task did not reach terminal state: {last}")


def _build_stack(
    make_gateway_config,
    *,
    etcd: FakeEtcd | None = None,
    owner_lease_ttl_s: int = 1,
    owner_heartbeat_s: float = 0.05,
    sweeper_interval_s: float = 0.08,
):
    cfg = make_gateway_config()
    backend = BackendConfig(
        transport="worker",
        worker_pool="compiler",
        backend_target="dyn://test.compiler.compile",
        storage_id="shared",
    )
    cfg = replace(
        cfg,
        context_ir=ContextIRConfig(
            enabled=True,
            backends={"h3": backend},
            model_bindings={"public-fl": "h3"},
            owner_lease_ttl_s=owner_lease_ttl_s,
            owner_heartbeat_s=owner_heartbeat_s,
            sweeper_interval_s=sweeper_interval_s,
        ),
    )
    gate = asyncio.Event()
    gate.set()
    calls = {"count": 0}

    class Handler:
        async def execute(self, request, root, cancelled):
            calls["count"] += 1
            await gate.wait()
            return {
                "result": {"content": {"prompt": "A bird flies."}, "warnings": []},
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "complete": True,
                },
            }

    manager = create_task_manager(
        Handler(),
        cfg.artifact_store.root / "_context_ir" / cfg.deployment_id,
        deployment_id=cfg.deployment_id,
        pool_id="compiler",
        instance_id="1",
        capacity_domain="qwen",
        storage_id="shared",
    )

    class Client:
        def instance_ids(self):
            return [1]

        async def direct(self, payload, instance_id, context):
            return manager.generate(payload)

    async def noop(*_args, **_kwargs):
        return None

    fake_store = SimpleNamespace(health=noop)
    fake_artifacts = SimpleNamespace(health=noop)
    video = SimpleNamespace(
        config=cfg,
        store=fake_store,
        artifacts=fake_artifacts,
        dispatcher=SimpleNamespace(
            draining=False,
            ready=True,
            live=True,
            context_factory=lambda *a: SimpleNamespace(stop_generating=lambda: None),
        ),
        resolve_pool=cfg.pool_for_model,
        adapters={cfg.pools[0].pool_id: MiniMaxH3VideoAdapter(cfg.pools[0])},
        ensure_submission_capacity=noop,
        context_ir_clients={"h3": Client()},
    )
    client_etcd = etcd if etcd is not None else FakeEtcd()
    service = ContextIRService(video, client=client_etcd)
    app = web.Application(middlewares=[error_middleware])
    install_state(app, video)
    app[KEY] = service
    register(app)
    app.router.add_get("/ready", ready)
    return service, manager, app, client_etcd, gate, calls


async def test_transient_keepalive_error_recovers_without_losing_owner(make_gateway_config):
    etcd = FakeEtcd()
    real_keepalive = etcd.lease_keepalive
    state = {"failures_left": 2, "calls": 0}

    async def flaky_keepalive(lease_id):
        state["calls"] += 1
        if state["failures_left"] > 0:
            state["failures_left"] -= 1
            raise StoreUnavailable("transient etcd blip")
        return await real_keepalive(lease_id)

    etcd.lease_keepalive = flaky_keepalive
    service, manager, app, _, _, _ = _build_stack(
        make_gateway_config, etcd=etcd, owner_lease_ttl_s=2, owner_heartbeat_s=0.04
    )
    await manager.start()
    http = TestClient(TestServer(app))
    await http.start_server()
    await service.start()
    try:
        orig_owner = service.dispatcher.owner
        orig_gen = service.dispatcher.generation
        orig_lease = service.dispatcher.lease_id

        await _wait_for(lambda: state["calls"] >= 4, timeout=3.0)
        assert service.dispatcher.accepting is True
        assert service.dispatcher.owner == orig_owner
        assert service.dispatcher.generation == orig_gen
        assert service.dispatcher.lease_id == orig_lease
        assert service.dispatcher.ready is True

        metrics_text = "\n".join(await service.metrics())
        assert "dingo_context_ir_owner_healthy 1" in metrics_text
        assert "dingo_context_ir_owner_lease_lost_total" not in metrics_text
    finally:
        await service.stop()
        await manager.shutdown(2)
        await http.close()


async def test_lease_revoke_reacquires_owner_rotates_identity_and_cleans_expired_tasks(
    make_gateway_config,
):
    etcd = FakeEtcd()
    service, manager, app, _, _, _ = _build_stack(
        make_gateway_config, etcd=etcd, owner_lease_ttl_s=1, owner_heartbeat_s=0.05, sweeper_interval_s=0.08
    )
    await manager.start()
    http = TestClient(TestServer(app))
    await http.start_server()
    await service.start()
    try:
        # 1. Create, complete, and expire a task so sweep() has real GC work to do.
        resp = await http.post("/v1/context-ir", data=form())
        assert resp.status == 202
        first_id = (await resp.json())["id"]
        assert (await _wait_terminal(http, first_id))["status"] == "completed"

        old_owner = service.dispatcher.owner
        old_gen = service.dispatcher.generation
        old_lease = service.dispatcher.lease_id

        # 2. Mark task expired and revoke owner lease immediately (reproducing prod fault).
        del_resp = await http.delete(f"/v1/context-ir/{first_id}")
        assert del_resp.status == 204
        await etcd.lease_revoke(old_lease)

        # 3. Verify dispatcher automatically re-acquires a brand-new identity & lease.
        await _wait_for(
            lambda: (
                service.dispatcher.accepting
                and service.dispatcher.owner != old_owner
                and service.dispatcher.lease_id not in (None, old_lease)
            ),
            timeout=5.0,
        )
        new_owner = service.dispatcher.owner
        new_gen = service.dispatcher.generation
        new_lease = service.dispatcher.lease_id
        assert new_gen != old_gen
        assert service.dispatcher.worker.repo.owner == new_owner
        assert service.dispatcher.worker.repo.generation == new_gen
        assert await etcd.get(service.store.key(f"owners/{old_owner}")) is None
        owner_val = await etcd.get(service.store.key(f"owners/{new_owner}"))
        assert owner_val is not None and owner_val.value.decode() == new_gen

        # 4. Verify sweep() cleans up the expired task cleanly using the new lease.
        await _wait_for(
            lambda: _task_cleaned(service, first_id),
            timeout=5.0,
        )

        # 5. Verify new ContextIR submissions succeed immediately after recovery.
        resp2 = await http.post("/v1/context-ir", data=form())
        assert resp2.status == 202, await resp2.text()
        second_id = (await resp2.json())["id"]
        res2 = await _wait_terminal(http, second_id)
        assert res2["status"] == "completed"
        assert res2["content"]["prompt"] == "A bird flies."

        stored2 = await service.store.get_task(second_id)
        assert stored2.task.owner_id == new_owner
        assert stored2.task.owner_generation == new_gen

        metrics_text = "\n".join(await service.metrics())
        assert "dingo_context_ir_owner_healthy 1" in metrics_text
        assert "dingo_context_ir_owner_lease_lost_total 1" in metrics_text
        assert "dingo_context_ir_owner_lease_reacquired_total 1" in metrics_text
    finally:
        await service.stop()
        await manager.shutdown(2)
        await http.close()


async def _task_cleaned(service: ContextIRService, task_id: str) -> bool:
    stored = await service.store.get_task(task_id)
    return stored is None or (stored.task.status == "expired" and not stored.task.cleanup_pending)


async def test_inflight_task_adopted_without_duplicate_compile_after_reacquire(
    make_gateway_config,
):
    etcd = FakeEtcd()
    service, manager, app, _, gate, calls = _build_stack(
        make_gateway_config, etcd=etcd, owner_lease_ttl_s=1, owner_heartbeat_s=0.05, sweeper_interval_s=0.08
    )
    await manager.start()
    http = TestClient(TestServer(app))
    await http.start_server()
    await service.start()
    try:
        gate.clear()
        resp = await http.post("/v1/context-ir", data=form())
        assert resp.status == 202
        task_id = (await resp.json())["id"]
        await _wait_for(lambda: calls["count"] == 1, timeout=5.0)

        old_owner = service.dispatcher.owner
        old_lease = service.dispatcher.lease_id
        await etcd.lease_revoke(old_lease)

        # Wait until owner rotates to a new identity.
        await _wait_for(
            lambda: service.dispatcher.accepting and service.dispatcher.owner != old_owner,
            timeout=5.0,
        )
        # Release the worker; the new owner adopts and settles the in-flight attempt once.
        gate.set()
        terminal = await _wait_terminal(http, task_id, timeout=8.0)
        assert terminal["status"] == "completed", terminal
        assert calls["count"] == 1
        stored = await service.store.get_task(task_id)
        assert stored.task.owner_id == service.dispatcher.owner
    finally:
        gate.set()
        await service.stop()
        await manager.shutdown(2)
        await http.close()


async def test_sweep_error_is_throttled_and_does_not_spin_when_lease_lost(
    make_gateway_config,
):
    etcd = FakeEtcd()
    real_grant = etcd.lease_grant
    block_reacquire = {"blocked": False}

    async def gated_grant(ttl):
        if block_reacquire["blocked"]:
            raise StoreUnavailable("etcd still down")
        return await real_grant(ttl)

    etcd.lease_grant = gated_grant
    service, manager, app, _, _, _ = _build_stack(
        make_gateway_config,
        etcd=etcd,
        owner_lease_ttl_s=1,
        owner_heartbeat_s=0.05,
        sweeper_interval_s=5.0,
    )
    sweep_calls = {"count": 0}
    orig_sweep = service.sweep

    async def failing_sweep():
        sweep_calls["count"] += 1
        raise RuntimeError("transient sweep error")

    service.sweep = failing_sweep
    await manager.start()
    http = TestClient(TestServer(app))
    await http.start_server()
    await service.start()
    try:
        # Even when sweep() raises, next_sweep must advance by sweeper_interval_s (5s)
        # rather than spinning at 250ms.
        await _wait_for(lambda: sweep_calls["count"] >= 1, timeout=2.0)
        await asyncio.sleep(0.8)
        assert sweep_calls["count"] == 1

        # Restore sweep and block lease_grant; once lease is revoked, sweep must not run
        # while accepting is False.
        service.sweep = orig_sweep
        sweep_after_revoke = {"count": 0}

        async def count_sweep():
            sweep_after_revoke["count"] += 1
            raise EtcdLeaseNotFound("should not be called without lease")

        service.sweep = count_sweep
        block_reacquire["blocked"] = True
        await etcd.lease_revoke(service.dispatcher.lease_id)
        await _wait_for(lambda: not service.dispatcher.accepting, timeout=2.0)
        before = sweep_after_revoke["count"]
        await asyncio.sleep(0.6)
        assert sweep_after_revoke["count"] == before
    finally:
        block_reacquire["blocked"] = False
        await service.stop()
        await manager.shutdown(2)
        await http.close()


async def test_ready_endpoint_degrades_after_sustained_owner_loss_and_recovers(
    make_gateway_config,
):
    etcd = FakeEtcd()
    real_grant = etcd.lease_grant
    block_reacquire = {"blocked": False}

    async def gated_grant(ttl):
        if block_reacquire["blocked"]:
            raise StoreUnavailable("etcd unavailable for reacquire")
        return await real_grant(ttl)

    etcd.lease_grant = gated_grant
    service, manager, app, _, _, _ = _build_stack(
        make_gateway_config,
        etcd=etcd,
        owner_lease_ttl_s=1,
        owner_heartbeat_s=0.05,
        sweeper_interval_s=0.1,
    )
    await manager.start()
    http = TestClient(TestServer(app))
    await http.start_server()
    await service.start()
    try:
        assert (await http.get("/ready")).status == 200

        # Revoke lease while blocking re-acquisition.
        block_reacquire["blocked"] = True
        await etcd.lease_revoke(service.dispatcher.lease_id)
        await _wait_for(lambda: not service.dispatcher.accepting, timeout=2.0)

        # Within grace window (< 2 * owner_lease_ttl_s = 2s), /ready stays 200.
        assert (await http.get("/ready")).status == 200
        # POST /v1/context-ir fails closed with 503 immediately.
        post_resp = await http.post("/v1/context-ir", data=form())
        assert post_resp.status == 503
        assert (await post_resp.json())["error"]["code"] == "context_ir_unavailable"

        # Simulate sustained outage (> 2 * owner_lease_ttl_s) -> /ready returns 503.
        service.dispatcher.owner_lost_since = time.monotonic() - (
            service.config.owner_lease_ttl_s * 2 + 1
        )
        ready_fail = await http.get("/ready")
        assert ready_fail.status == 503
        assert (await ready_fail.json())["error"]["code"] == "not_ready"

        # Unblock etcd -> heartbeat re-acquires automatically and /ready returns 200.
        block_reacquire["blocked"] = False
        await _wait_for(lambda: service.dispatcher.accepting, timeout=5.0)
        assert (await http.get("/ready")).status == 200
    finally:
        block_reacquire["blocked"] = False
        await service.stop()
        await manager.shutdown(2)
        await http.close()
