# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from dingo.video_gateway.errors import GatewayError, StoreConflict
from dingo.video_gateway.models import TaskStatus, now_ms
from dingo.video_gateway.task_store import EtcdTaskStore, MemoryTaskStore
from tests.video_gateway.test_etcd_task_store import FakeEtcd
from tests.video_gateway.test_task_store import _lease, _task


@pytest.fixture(params=["memory", "etcd"])
async def store(request):
    if request.param == "memory":
        return MemoryTaskStore()
    result = EtcdTaskStore(FakeEtcd(), prefix="/queue-cancel", deployment_id="deployment")
    await result.register_gateway("generation", ttl_s=15)
    return result


async def create(store, task, *, parent=None):
    stored, _ = await store.create_task(
        task, principal_hash="p", idempotency_hash=None, queue_limit=8,
        pipeline_parent=parent,
    )
    return stored


async def pipeline(store, *, with_child=True):
    parent = _task("parent", pool_id="pipeline")
    parent.status = TaskStatus.IN_PROGRESS
    parent.normalized_request = {"_pipeline": {"phase": "sr", "children": {"base": "base"}}}
    stored = await create(store, parent)
    child = _task("sr-job", pool_id="ic-r2")
    child.normalized_request = {"_pipeline_child": {"parent_id": parent.id, "phase": "sr"}}
    if with_child:
        return await create(store, child, parent=stored)
    return stored, child


async def reserve(store, stored):
    lease = _lease(stored.task)
    lease.execution_token = "c" * 32
    return await store.reserve(stored, lease, deadline_at_ms=now_ms() + 60_000)


async def cancel(store, task_id):
    return await store.request_queued_cancel(task_id, terminal_expires_at_ms=now_ms() + 60_000)


@pytest.mark.parametrize("pool", ["fl2va", "ref2va", "ic-r2"])
async def test_standalone_queue_cancels_but_running_task_keeps_lease(store, pool):
    queued = await create(store, _task("queued", pool_id=pool))
    assert (await cancel(store, queued.task.id)).task.status == TaskStatus.CANCELLED
    active = await reserve(store, await create(store, _task("active", pool_id=pool)))
    active = await store.transition(
        active.task.id, expected={TaskStatus.DISPATCHING}, patch={"status": TaskStatus.IN_PROGRESS}
    )
    with pytest.raises(GatewayError) as raised:
        await cancel(store, active.task.id)
    assert (raised.value.status, raised.value.code) == (409, "video_not_cancellable")
    assert (await store.get_task(active.task.id)).revision == active.revision
    assert (await store.list_leases(pool))[0].task_id == active.task.id


async def test_cancelling_second_stage_updates_parent_and_queue_together(store):
    queued = await pipeline(store)
    public_before = (await store.get_task("parent")).task.public_dict()
    assert (public_before["status"], public_before["pipeline_stage"]) == ("in_progress", "sr")
    cancelled = await cancel(store, "parent")
    child = await store.get_task(queued.task.id)
    assert cancelled.task.status == child.task.status == TaskStatus.CANCELLED
    assert cancelled.revision == child.revision
    assert await store.queue_depth("ic-r2") == 0
    assert await reserve(store, queued) is None
    assert not await store.list_leases("ic-r2")


async def test_second_stage_dispatch_wins_race_with_parent_cancellation(store, monkeypatch):
    queued = await pipeline(store)
    original = store._cancel_queued_pipeline_child

    async def dispatch_first(parent, child, patch):
        assert await reserve(store, queued) is not None
        return await original(parent, child, patch)

    monkeypatch.setattr(store, "_cancel_queued_pipeline_child", dispatch_first)
    with pytest.raises(GatewayError) as raised:
        await cancel(store, "parent")
    assert (raised.value.status, raised.value.code) == (409, "video_not_cancellable")
    parent = (await store.get_task("parent")).task
    child = (await store.get_task(queued.task.id)).task
    assert parent.status == TaskStatus.IN_PROGRESS and parent.cancel_requested_at_ms is None
    assert child.status == TaskStatus.DISPATCHING and child.cancel_requested_at_ms is None
    assert len(await store.list_leases("ic-r2")) == 1


async def test_cancellation_fences_second_stage_before_admission(store):
    stored, child = await pipeline(store, with_child=False)
    assert (await cancel(store, stored.task.id)).task.status == TaskStatus.CANCELLED
    with pytest.raises(StoreConflict):
        await create(store, child, parent=stored)
    assert await store.get_task(child.id) is None
