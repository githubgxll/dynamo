# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent task, FIFO queue, idempotency and Worker lease operations."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dingo.common.video_sr_timings import SR_TIMINGS_KEY
from dingo.common.video_timing_schemas import MODEL_EXECUTION_KEY
from dingo.video_gateway.errors import (
    GatewayError,
    HandoffReservationLost,
    StoreConflict,
)
from dingo.video_gateway.etcd_http import EtcdHttpClient, EtcdValue
from dingo.video_gateway.models import (
    ACTIVE_STATUSES,
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    StoredTask,
    TaskError,
    TaskStatus,
    VideoTask,
    WorkerLease,
    now_ms,
)
from dingo.video_gateway.result_handoff import read_handoff, validate_handoff_transition
from dingo.video_gateway.task_runtime import transactions as task_transactions
from dingo.video_gateway.task_runtime.records import RecordRepository

_INDEX_SCHEMA_VERSION = 3
_SEQUENCE_WIDTH = 20


@dataclass(frozen=True, slots=True)
class LeaseWatchEvent:
    revision: int
    worker_key: str | None
    lease: WorkerLease | None
    created: bool = False


@dataclass(frozen=True, slots=True)
class TaskWatchEvent:
    revision: int
    task_id: str | None
    deleted: bool = False
    created: bool = False


def worker_key(backend_target: str, instance_id: int | str, slot_id: int = 0) -> str:
    """Opaque lease identity; slot zero preserves every existing persisted key."""
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
        raise ValueError("slot_id must be a non-negative integer")
    physical = hashlib.sha256(
        backend_target.encode() + b"\0" + str(instance_id).encode()
    ).hexdigest()
    if slot_id == 0:
        return physical
    return hashlib.sha256(f"{physical}\0slot\0{slot_id}".encode()).hexdigest()


def retry_excludes_worker(
    task: VideoTask, backend_target: str, instance_id: int | str
) -> bool:
    """A retry must leave the entire failed instance, not merely its busy slot."""
    if task.attempt == 0:
        return False
    if task.worker_instance_id is None:
        # Missing physical identity is not permission to reuse an unknown
        # failed process. Well-formed historical records include this field.
        return True
    return worker_key(task.backend_target, task.worker_instance_id) == worker_key(
        backend_target, instance_id
    )


def _clone_task(task: VideoTask) -> VideoTask:
    return VideoTask.from_dict(task.to_dict())


def _not_cancellable() -> GatewayError:
    return GatewayError(
        409, "video_not_cancellable", "only tasks waiting in the Gateway can be cancelled"
    )


def _link_pipeline_child(parent: VideoTask, child: VideoTask) -> VideoTask:
    """Called inside the child admission transaction; fence cancellation/races."""
    state = copy.deepcopy(parent.normalized_request.get("_pipeline"))
    link = child.normalized_request.get("_pipeline_child", {})
    phase = link.get("phase")
    if (
        parent.status != TaskStatus.IN_PROGRESS
        or parent.cancel_requested_at_ms is not None
        or not isinstance(state, dict)
        or phase not in {"base", "sr"}
        or link.get("parent_id") != parent.id
        or state.get("phase") != phase
        or state.get("children", {}).get(phase)
    ):
        raise StoreConflict("pipeline parent no longer permits child admission")
    state.setdefault("children", {})[phase] = child.id
    return _apply_patch(
        parent,
        {"normalized_request": {**parent.normalized_request, "_pipeline": state}},
    )


def _validate_fenced_release(before: VideoTask, after: VideoTask) -> None:
    if after.status == TaskStatus.FINALIZING:
        validate_handoff_transition(before, after)
        return
    if before.status != TaskStatus.IN_PROGRESS or after.status not in {
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    }:
        raise ValueError("fenced terminal release requires an in_progress execution")
    for name in (
        "id",
        "pool_id",
        "backend_target",
        "worker_key",
        "worker_instance_id",
        "owner_generation",
        "attempt",
        "execution_token",
    ):
        if getattr(before, name) != getattr(after, name):
            raise ValueError("fenced terminal release cannot change execution identity")


def _apply_patch(task: VideoTask, patch: Mapping[str, Any]) -> VideoTask:
    result = _clone_task(task)
    for key, value in patch.items():
        if not hasattr(result, key):
            raise ValueError(f"unknown task field {key!r}")
        if key == "status" and not isinstance(value, TaskStatus):
            value = TaskStatus(value)
        if key == "error" and isinstance(value, Mapping):
            value = TaskError(**value)
        setattr(result, key, value)
    if (
        result.status != task.status
        and result.status not in ALLOWED_TRANSITIONS[task.status]
    ):
        raise StoreConflict(
            f"illegal task transition {task.status.value} -> {result.status.value}"
        )
    return result


class TaskStore(ABC):
    async def start_pipeline_parent(
        self, stored: StoredTask, *, max_active: int, deadline_at_ms: int
    ) -> StoredTask | None:
        """Atomically admit a parent against its pool's active-parent limit."""
        raise NotImplementedError("this TaskStore cannot admit pipeline parents")

    async def claim_finalizing(
        self, stored: StoredTask, *, new_owner_generation: str
    ) -> StoredTask | None:
        """Take over durable postprocessing without acquiring any Worker slot."""
        raise NotImplementedError("this TaskStore cannot take over finalization")

    async def request_queued_cancel(
        self, task_id: str, *, terminal_expires_at_ms: int
    ) -> StoredTask:
        """Public cancellation wins only while the current stage is in the Gateway."""
        for _ in range(8):
            stored = await self.get_task(task_id)
            if stored is None:
                raise KeyError(task_id)
            task = stored.task
            if task.status in TERMINAL_STATUSES:
                return stored
            pipeline = task.normalized_request.get("_pipeline")
            child = None
            if task.status != TaskStatus.QUEUED:
                if (
                    pipeline is None
                    or task.status not in {TaskStatus.DISPATCHING, TaskStatus.IN_PROGRESS}
                    or task.cancel_requested_at_ms is not None
                ):
                    raise _not_cancellable()
                phase = pipeline["phase"]
                child_id = pipeline["children"].get(phase)
                if child_id is not None:
                    child = await self.get_task(child_id)
                    if child is None:
                        raise _not_cancellable()
                    if (
                        phase == "base"
                        and child.task.status == TaskStatus.COMPLETED
                        and "super_resolution" in task.normalized_request
                    ):
                        # Admission for the next stage also compares the parent revision.
                        child = None
                    elif child.task.status != TaskStatus.QUEUED:
                        raise _not_cancellable()
            timestamp = now_ms()
            patch = {
                "status": TaskStatus.CANCELLED,
                "cancel_requested_at_ms": timestamp,
                "completed_at_ms": timestamp,
                "expires_at_ms": terminal_expires_at_ms,
                "error": TaskError("cancelled", "video task was cancelled"),
            }
            try:
                if child is not None:
                    return await self._cancel_queued_pipeline_child(stored, child, patch)
                return await self.transition(
                    task_id,
                    expected={task.status},
                    expected_revision=stored.revision,
                    patch=patch,
                )
            except StoreConflict:
                continue
        raise GatewayError(503, "service_unavailable", "task changed during cancellation")

    async def _cancel_queued_pipeline_child(
        self, parent: StoredTask, child: StoredTask, patch: Mapping[str, Any]
    ) -> StoredTask:
        raise NotImplementedError("this TaskStore cannot cancel a queued pipeline stage")

    @abstractmethod
    async def health(self) -> None:
        ...

    @abstractmethod
    async def close(self) -> None:
        ...

    async def prepare(self) -> None:
        """Prepare optional indexes before the Gateway becomes ready."""

        return None

    @property
    def lease_watch_supported(self) -> bool:
        return False

    @property
    def task_watch_supported(self) -> bool:
        return False

    @property
    def gateway_owner_supported(self) -> bool:
        return False

    @property
    def discovery_truth_supported(self) -> bool:
        return False

    async def discovery_instance_snapshot(
        self, backend_targets: Iterable[str]
    ) -> dict[str, set[int]]:
        del backend_targets
        raise NotImplementedError(
            "this TaskStore cannot read Dynamo discovery instance truth"
        )

    async def try_acquire_discovery_recovery(
        self, gateway_id: str, *, ttl_s: int
    ) -> bool:
        del gateway_id, ttl_s
        raise NotImplementedError(
            "this TaskStore does not support discovery recovery fencing"
        )

    async def lease_snapshot(self, pool_id: str) -> tuple[dict[str, WorkerLease], int]:
        leases = await self.list_leases(pool_id)
        return {lease.worker_key: lease for lease in leases}, 0

    async def watch_leases(
        self, pool_id: str, *, start_revision: int
    ) -> AsyncIterator[LeaseWatchEvent]:
        del pool_id, start_revision
        raise NotImplementedError("this TaskStore does not support lease watches")

    async def task_watch_revision(self) -> int:
        raise NotImplementedError("this TaskStore does not support task watches")

    async def watch_tasks(
        self, *, start_revision: int
    ) -> AsyncIterator[TaskWatchEvent]:
        del start_revision
        raise NotImplementedError("this TaskStore does not support task watches")

    async def register_gateway(self, gateway_id: str, *, ttl_s: int) -> int:
        del gateway_id, ttl_s
        raise NotImplementedError("this TaskStore does not support Gateway owners")

    async def keepalive_gateway(self, lease_id: int) -> None:
        del lease_id
        raise NotImplementedError("this TaskStore does not support Gateway owners")

    async def unregister_gateway(self, lease_id: int) -> None:
        del lease_id
        raise NotImplementedError("this TaskStore does not support Gateway owners")

    async def iter_orphaned_active_tasks(self) -> AsyncIterator[StoredTask]:
        raise NotImplementedError("this TaskStore does not support Gateway owners")

    async def claim_orphaned_active(
        self, stored: StoredTask, *, new_owner_generation: str
    ) -> StoredTask | None:
        del stored, new_owner_generation
        raise NotImplementedError("this TaskStore does not support Gateway owners")

    @abstractmethod
    async def create_task(
        self,
        task: VideoTask,
        *,
        principal_hash: str,
        idempotency_hash: str | None,
        queue_limit: int,
        pipeline_parent: StoredTask | None = None,
        initial_parent: VideoTask | None = None,
    ) -> tuple[StoredTask, bool]:
        ...

    @abstractmethod
    async def get_task(self, task_id: str) -> StoredTask | None:
        ...

    @abstractmethod
    async def get_idempotent(
        self, principal_hash: str, idempotency_hash: str
    ) -> StoredTask | None:
        ...

    @abstractmethod
    async def list_tasks(
        self,
        *,
        pool_id: str | None = None,
        status: TaskStatus | None = None,
        after: str | None = None,
        limit: int = 100,
        descending: bool = False,
    ) -> list[StoredTask]:
        ...

    @abstractmethod
    async def list_all_tasks(self) -> list[StoredTask]:
        ...

    @abstractmethod
    async def list_queued(self, pool_id: str, *, limit: int = 100) -> list[StoredTask]:
        ...

    @abstractmethod
    async def queue_depth(self, pool_id: str) -> int:
        ...

    @abstractmethod
    async def task_counts(self, pool_id: str) -> Mapping[TaskStatus, int]:
        ...

    @abstractmethod
    async def list_due_tasks(
        self, before_ms: int, *, limit: int = 256
    ) -> list[StoredTask]:
        ...

    @abstractmethod
    async def reserve(
        self,
        stored: StoredTask,
        lease: WorkerLease,
        *,
        deadline_at_ms: int,
    ) -> StoredTask | None:
        ...

    @abstractmethod
    async def transition(
        self,
        task_id: str,
        *,
        expected: Iterable[TaskStatus],
        patch: Mapping[str, Any],
        expected_revision: int | None = None,
        release_lease: bool = False,
        release_execution: bool = False,
        quarantine_until_ms: int | None = None,
    ) -> StoredTask:
        ...

    @abstractmethod
    async def request_cancel(
        self, task_id: str, *, terminal_expires_at_ms: int | None = None
    ) -> StoredTask:
        ...

    @abstractmethod
    async def list_leases(self, pool_id: str) -> list[WorkerLease]:
        ...

    @abstractmethod
    async def release_lease(self, pool_id: str, worker_key_value: str) -> None:
        ...

    @abstractmethod
    async def heartbeat_lease(
        self,
        pool_id: str,
        worker_key_value: str,
        task_id: str,
        lease_id: int | None = None,
    ) -> None:
        ...

    @abstractmethod
    async def delete_expired(self, stored: StoredTask) -> bool:
        ...

    @abstractmethod
    async def reconcile_pool(self, pool_id: str) -> None:
        ...


class MemoryTaskStore(TaskStore):
    """Deterministic in-process implementation used by core unit tests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._tasks: dict[str, tuple[VideoTask, int]] = {}
        self._queue: dict[str, list[str]] = {}
        self._idempotency: dict[tuple[str, str], tuple[str, str]] = {}
        self._leases: dict[tuple[str, str], WorkerLease] = {}
        self._revision = 0
        self._created_seq = 0
        self._task_watchers: set[asyncio.Queue[TaskWatchEvent]] = set()

    async def start_pipeline_parent(self, stored, *, max_active, deadline_at_ms):
        if (
            isinstance(max_active, bool)
            or not isinstance(max_active, int)
            or max_active < 1
        ):
            raise ValueError("max_active must be a positive integer")
        async with self._lock:
            current = self._tasks.get(stored.task.id)
            if (
                current is None
                or current[1] != stored.revision
                or current[0].status != TaskStatus.QUEUED
            ):
                return None
            active = sum(
                t.pool_id == stored.task.pool_id and t.status in ACTIVE_STATUSES
                for t, _ in self._tasks.values()
            )
            if active >= max_active:
                return None
            updated = _apply_patch(
                current[0],
                {
                    "status": TaskStatus.DISPATCHING,
                    "started_at_ms": now_ms(),
                    "deadline_at_ms": deadline_at_ms,
                    "queue_wait_s": max(0, (now_ms() - current[0].queued_at_ms) / 1000),
                },
            )
            queue = self._queue.setdefault(updated.pool_id, [])
            if updated.id in queue:
                queue.remove(updated.id)
            revision = self._next_revision()
            self._tasks[updated.id] = (updated, revision)
            self._publish_task_event(updated.id, revision)
            return StoredTask(_clone_task(updated), revision)

    async def _cancel_queued_pipeline_child(self, parent, child, patch):
        async with self._lock:
            for stored in (parent, child):
                current = self._tasks.get(stored.task.id)
                if current is None or current[1] != stored.revision:
                    raise StoreConflict("pipeline task changed during cancellation")
            updated_parent = _apply_patch(parent.task, patch)
            updated_child = _apply_patch(child.task, patch)
            self._queue[child.task.pool_id].remove(child.task.id)
            revision = self._next_revision()
            for task in (updated_parent, updated_child):
                self._tasks[task.id] = (task, revision)
                self._publish_task_event(task.id, revision)
            return StoredTask(_clone_task(updated_parent), revision)

    def _next_revision(self) -> int:
        self._revision += 1
        return self._revision

    def _publish_task_event(
        self, task_id: str, revision: int, *, deleted: bool = False
    ) -> None:
        event = TaskWatchEvent(revision, task_id, deleted=deleted)
        for watcher in self._task_watchers:
            watcher.put_nowait(event)

    @property
    def task_watch_supported(self) -> bool:
        return True

    async def task_watch_revision(self) -> int:
        async with self._lock:
            return self._revision

    async def watch_tasks(
        self, *, start_revision: int
    ) -> AsyncIterator[TaskWatchEvent]:
        queue: asyncio.Queue[TaskWatchEvent] = asyncio.Queue()
        async with self._lock:
            self._task_watchers.add(queue)
            revision = self._revision
        try:
            yield TaskWatchEvent(revision, None, created=True)
            while True:
                event = await queue.get()
                if event.revision >= start_revision:
                    yield event
        finally:
            async with self._lock:
                self._task_watchers.discard(queue)

    def _stored(self, task_id: str) -> StoredTask | None:
        item = self._tasks.get(task_id)
        if item is None:
            return None
        return StoredTask(_clone_task(item[0]), item[1])

    async def health(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def create_task(
        self,
        task: VideoTask,
        *,
        principal_hash: str,
        idempotency_hash: str | None,
        queue_limit: int,
        pipeline_parent: StoredTask | None = None,
        initial_parent: VideoTask | None = None,
    ) -> tuple[StoredTask, bool]:
        task = _apply_patch(
            task,
            {
                "principal_hash": principal_hash,
                "idempotency_hash": None if initial_parent is not None else idempotency_hash,
            },
        )
        request = initial_parent or task
        async with self._lock:
            if idempotency_hash is not None:
                existing = self._idempotency.get((principal_hash, idempotency_hash))
                if existing is not None:
                    task_id, digest = existing
                    if digest != request.request_digest:
                        raise GatewayError(
                            409,
                            "idempotency_conflict",
                            "Idempotency-Key was already used with another request",
                        )
                    stored = self._stored(task_id)
                    if stored is None:
                        raise RuntimeError("idempotency index points to a missing task")
                    return stored, False
            linked_parent = None
            if initial_parent is not None:
                if pipeline_parent is not None or initial_parent.pool_id != task.pool_id:
                    raise ValueError("initial pipeline must use the same execution pool")
                if initial_parent.id in self._tasks:
                    raise StoreConflict("pipeline parent already exists")
                linked_parent = _link_pipeline_child(initial_parent, task)
            if pipeline_parent is not None:
                current_parent = self._tasks.get(pipeline_parent.task.id)
                if (
                    current_parent is None
                    or current_parent[1] != pipeline_parent.revision
                ):
                    raise StoreConflict(
                        "pipeline parent changed before child admission"
                    )
                linked_parent = _link_pipeline_child(pipeline_parent.task, task)
            queue = self._queue.setdefault(task.pool_id, [])
            if len(queue) >= queue_limit:
                raise GatewayError(429, "queue_full", "video queue is full")
            if task.id in self._tasks:
                raise StoreConflict(f"task already exists: {task.id}")
            self._created_seq += 1
            task = _apply_patch(task, {"created_seq": self._created_seq})
            revision = self._next_revision()
            self._tasks[task.id] = (_clone_task(task), revision)
            if linked_parent is not None:
                self._tasks[linked_parent.id] = (
                    _apply_patch(linked_parent, {"created_seq": self._created_seq})
                    if initial_parent is not None else linked_parent,
                    revision,
                )
                self._publish_task_event(linked_parent.id, revision)
            self._publish_task_event(task.id, revision)
            queue.append(task.id)
            if idempotency_hash is not None:
                self._idempotency[(principal_hash, idempotency_hash)] = (
                    request.id,
                    request.request_digest,
                )
            stored = self._stored(request.id)
            assert stored is not None
            return stored, True

    async def get_task(self, task_id: str) -> StoredTask | None:
        async with self._lock:
            return self._stored(task_id)

    async def get_idempotent(
        self, principal_hash: str, idempotency_hash: str
    ) -> StoredTask | None:
        async with self._lock:
            existing = self._idempotency.get((principal_hash, idempotency_hash))
            return self._stored(existing[0]) if existing is not None else None

    async def list_tasks(
        self,
        *,
        pool_id: str | None = None,
        status: TaskStatus | None = None,
        after: str | None = None,
        limit: int = 100,
        descending: bool = False,
    ) -> list[StoredTask]:
        async with self._lock:
            ordered_ids = [
                task_id
                for task_id, _item in sorted(
                    self._tasks.items(),
                    key=lambda item: (item[1][0].created_seq, item[0]),
                )
            ]
            values = [self._stored(task_id) for task_id in ordered_ids]
            filtered = [value for value in values if value is not None]
            if pool_id is not None:
                filtered = [
                    value for value in filtered if value.task.pool_id == pool_id
                ]
            if status is not None:
                filtered = [value for value in filtered if value.task.status == status]
            if after is not None:
                after_item = self._tasks.get(after)
                if after_item is None:
                    return []
                after_sequence = after_item[0].created_seq
                filtered = [
                    value
                    for value in filtered
                    if (
                        value.task.created_seq < after_sequence
                        if descending
                        else value.task.created_seq > after_sequence
                    )
                ]
            if descending:
                filtered.reverse()
            return filtered[:limit]

    async def list_all_tasks(self) -> list[StoredTask]:
        async with self._lock:
            ordered_ids = [
                task_id
                for task_id, _item in sorted(
                    self._tasks.items(),
                    key=lambda item: (item[1][0].created_seq, item[0]),
                )
            ]
            values = [self._stored(task_id) for task_id in ordered_ids]
            return [value for value in values if value is not None]

    async def list_queued(self, pool_id: str, *, limit: int = 100) -> list[StoredTask]:
        async with self._lock:
            result: list[StoredTask] = []
            for task_id in self._queue.get(pool_id, []):
                stored = self._stored(task_id)
                if stored is not None and stored.task.status == TaskStatus.QUEUED:
                    result.append(stored)
                    if len(result) >= limit:
                        break
            return result

    async def queue_depth(self, pool_id: str) -> int:
        async with self._lock:
            return len(self._queue.get(pool_id, []))

    async def task_counts(self, pool_id: str) -> Mapping[TaskStatus, int]:
        async with self._lock:
            counts = {status: 0 for status in TaskStatus}
            for task, _revision in self._tasks.values():
                if task.pool_id == pool_id:
                    counts[task.status] += 1
            return counts

    async def list_due_tasks(
        self, before_ms: int, *, limit: int = 256
    ) -> list[StoredTask]:
        if limit <= 0:
            return []
        async with self._lock:
            values = [
                self._stored(task_id)
                for task_id, (task, _revision) in sorted(
                    self._tasks.items(),
                    key=lambda item: (
                        item[1][0].expires_at_ms,
                        item[1][0].created_seq,
                        item[0],
                    ),
                )
                if task.expires_at_ms <= before_ms
            ]
            return [value for value in values if value is not None][:limit]

    async def reserve(
        self,
        stored: StoredTask,
        lease: WorkerLease,
        *,
        deadline_at_ms: int,
    ) -> StoredTask | None:
        async with self._lock:
            current = self._tasks.get(stored.task.id)
            if (
                current is None
                or current[1] != stored.revision
                or current[0].status != TaskStatus.QUEUED
            ):
                return None
            lease_key = (lease.pool_id, lease.worker_key)
            existing_lease = self._leases.get(lease_key)
            if existing_lease is not None:
                if (
                    existing_lease.reuse_after_ms is None
                    or existing_lease.reuse_after_ms > now_ms()
                ):
                    return None
                del self._leases[lease_key]
            queue = self._queue.setdefault(stored.task.pool_id, [])
            if stored.task.id not in queue:
                return None
            queue.remove(stored.task.id)
            updated = _apply_patch(
                current[0],
                {
                    "status": TaskStatus.DISPATCHING,
                    "attempt": current[0].attempt + 1,
                    "worker_instance_id": lease.worker_instance_id,
                    "worker_key": lease.worker_key,
                    "owner_generation": lease.owner_generation,
                    "execution_token": lease.execution_token,
                    "assigned_at_ms": now_ms(),
                    "deadline_at_ms": deadline_at_ms,
                },
            )
            revision = self._next_revision()
            self._tasks[stored.task.id] = (updated, revision)
            self._publish_task_event(stored.task.id, revision)
            self._leases[lease_key] = copy.deepcopy(lease)
            return StoredTask(_clone_task(updated), revision)

    async def transition(
        self,
        task_id: str,
        *,
        expected: Iterable[TaskStatus],
        patch: Mapping[str, Any],
        expected_revision: int | None = None,
        release_lease: bool = False,
        release_execution: bool = False,
        quarantine_until_ms: int | None = None,
    ) -> StoredTask:
        expected_set = set(expected)
        async with self._lock:
            current = self._tasks.get(task_id)
            if current is None:
                raise KeyError(task_id)
            if expected_revision is not None and current[1] != expected_revision:
                raise StoreConflict("task revision changed")
            if current[0].status not in expected_set:
                raise StoreConflict(
                    f"task status is {current[0].status.value}, expected "
                    + ", ".join(sorted(status.value for status in expected_set))
                )
            updated = _apply_patch(current[0], patch)
            if release_execution:
                _validate_fenced_release(current[0], updated)
                lease = self._leases.get((current[0].pool_id, current[0].worker_key))
                if (
                    not release_lease
                    or quarantine_until_ms is not None
                    or lease is None
                    or (lease.task_id, lease.owner_generation, lease.execution_token)
                    != (
                        task_id,
                        current[0].owner_generation,
                        current[0].execution_token,
                    )
                ):
                    raise HandoffReservationLost(
                        "result handoff lost its Worker reservation"
                    )
            if (
                current[0].status == TaskStatus.QUEUED
                and updated.status != TaskStatus.QUEUED
            ):
                queue = self._queue.setdefault(current[0].pool_id, [])
                if task_id in queue:
                    queue.remove(task_id)
            if release_lease and current[0].worker_key:
                key = (current[0].pool_id, current[0].worker_key)
                lease = self._leases.get(key)
                owns_lease = lease is not None and lease.task_id == task_id
                if owns_lease and quarantine_until_ms is not None:
                    assert lease is not None
                    lease.state = "quarantined"
                    lease.reuse_after_ms = quarantine_until_ms
                    lease.heartbeat_at_ms = now_ms()
                elif owns_lease:
                    self._leases.pop(key, None)
                elif lease is None and quarantine_until_ms is not None:
                    if current[0].worker_instance_id is None:
                        raise StoreConflict(
                            "cannot quarantine a task without a Worker instance"
                        )
                    self._leases[key] = WorkerLease(
                        pool_id=current[0].pool_id,
                        worker_key=current[0].worker_key,
                        worker_instance_id=current[0].worker_instance_id,
                        backend_target=current[0].backend_target,
                        task_id=current[0].id,
                        owner_generation=current[0].owner_generation or "unknown",
                        execution_token=current[0].execution_token,
                        state="quarantined",
                        heartbeat_at_ms=now_ms(),
                        reuse_after_ms=quarantine_until_ms,
                    )
            revision = self._next_revision()
            self._tasks[task_id] = (updated, revision)
            self._publish_task_event(task_id, revision)
            return StoredTask(_clone_task(updated), revision)

    async def request_cancel(
        self, task_id: str, *, terminal_expires_at_ms: int | None = None
    ) -> StoredTask:
        for _ in range(8):
            stored = await self.get_task(task_id)
            if stored is None:
                raise KeyError(task_id)
            if stored.task.status == TaskStatus.QUEUED:
                patch = {
                    "status": TaskStatus.CANCELLED,
                    "cancel_requested_at_ms": now_ms(),
                    "completed_at_ms": now_ms(),
                    "expires_at_ms": terminal_expires_at_ms
                    or now_ms() + 60 * 60 * 1000,
                    "error": TaskError(
                        code="cancelled", message="video task was cancelled"
                    ),
                }
                expected = {TaskStatus.QUEUED}
            elif stored.task.status in ACTIVE_STATUSES:
                if stored.task.cancel_requested_at_ms is not None:
                    return stored
                patch = {"cancel_requested_at_ms": now_ms()}
                expected = ACTIVE_STATUSES
            else:
                return stored
            try:
                return await self.transition(
                    task_id,
                    expected=expected,
                    expected_revision=stored.revision,
                    patch=patch,
                )
            except StoreConflict:
                continue
        raise StoreConflict("cancel lost repeated in-memory CAS races")

    async def list_leases(self, pool_id: str) -> list[WorkerLease]:
        async with self._lock:
            return [
                copy.deepcopy(lease)
                for (lease_pool, _), lease in self._leases.items()
                if lease_pool == pool_id
            ]

    async def release_lease(self, pool_id: str, worker_key_value: str) -> None:
        async with self._lock:
            self._leases.pop((pool_id, worker_key_value), None)

    async def heartbeat_lease(
        self,
        pool_id: str,
        worker_key_value: str,
        task_id: str,
        lease_id: int | None = None,
    ) -> None:
        del lease_id
        async with self._lock:
            lease = self._leases.get((pool_id, worker_key_value))
            if lease is None or lease.task_id != task_id:
                raise StoreConflict("Worker execution lease ownership was lost")
            lease.heartbeat_at_ms = now_ms()
            lease.owner_expires_at_ms = now_ms() + 15_000

    async def delete_expired(self, stored: StoredTask) -> bool:
        async with self._lock:
            current = self._tasks.get(stored.task.id)
            if (
                current is None
                or current[1] != stored.revision
                or current[0].status != TaskStatus.EXPIRED
            ):
                return False
            del self._tasks[stored.task.id]
            for key, value in list(self._idempotency.items()):
                if value[0] == stored.task.id:
                    del self._idempotency[key]
            revision = self._next_revision()
            self._publish_task_event(stored.task.id, revision, deleted=True)
            return True

    async def reconcile_pool(self, pool_id: str) -> None:
        async with self._lock:
            queued = [
                task_id
                for task_id, (task, _revision) in sorted(
                    self._tasks.items(),
                    key=lambda item: (item[1][0].created_seq, item[0]),
                )
                if task.pool_id == pool_id and task.status == TaskStatus.QUEUED
            ]
            self._queue[pool_id] = queued


class EtcdTaskStore(TaskStore):
    """etcd-backed multi-Gateway task state with leases and optimistic CAS."""

    def __init__(
        self,
        client: EtcdHttpClient,
        *,
        prefix: str,
        deployment_id: str,
        execution_lease_ttl_s: int = 15,
    ) -> None:
        if execution_lease_ttl_s < 5:
            raise ValueError("execution lease TTL must be at least 5 seconds")
        self.client = client
        self.root = f"{prefix.rstrip('/')}/deployments/{deployment_id}"
        self.execution_lease_ttl_s = execution_lease_ttl_s
        # All pools share the sequence counter; serialize only admission here.
        # Other Gateways still synchronize through the existing etcd transaction.
        self._create_task_lock = asyncio.Lock()

    @property
    def lease_watch_supported(self) -> bool:
        return True

    @property
    def task_watch_supported(self) -> bool:
        return True

    @property
    def gateway_owner_supported(self) -> bool:
        return True

    @property
    def discovery_truth_supported(self) -> bool:
        return True

    def _task_key(self, task_id: str) -> str:
        return f"{self.root}/tasks/{task_id}"

    def _queue_key(self, pool_id: str, task_id: str) -> str:
        return f"{self.root}/pools/{pool_id}/queue/{task_id}"

    def _queue_prefix(self, pool_id: str) -> str:
        return f"{self.root}/pools/{pool_id}/queue/"

    def _ordered_queue_key(self, task: VideoTask) -> str:
        return (
            f"{self.root}/indexes/queue/{task.pool_id}/"
            f"{self._sequence_token(task.created_seq)}/{task.id}"
        )

    def _ordered_queue_prefix(self, pool_id: str) -> str:
        return f"{self.root}/indexes/queue/{pool_id}/"

    def _counter_key(self, pool_id: str) -> str:
        return f"{self.root}/pools/{pool_id}/counters/queued"

    def _retry_counter_key(self, pool_id: str, kind: str) -> str:
        return f"{self.root}/pools/{pool_id}/counters/retry-{kind}"

    def _retry_credit_key(self, task: VideoTask) -> str:
        return f"{self.root}/pools/{task.pool_id}/retry-credits/{task.id}"

    @staticmethod
    def _is_retry_waiting(task: VideoTask) -> bool:
        return (
            task.status == TaskStatus.QUEUED
            and task.attempt == 1
            and task.worker_key is not None
        )

    async def _retry_counter(
        self, pool_id: str, kind: str
    ) -> tuple[int, EtcdValue | None]:
        value = await self.client.get(self._retry_counter_key(pool_id, kind))
        count = int(value.value) if value is not None else 0
        if count < 0:
            raise RuntimeError(f"negative retry {kind} counter")
        return count, value

    async def retry_queue_depth(self, pool_id: str) -> int:
        return (await self._retry_counter(pool_id, "waiting"))[0]

    async def retry_budget_used(self, pool_id: str) -> int:
        return (await self._retry_counter(pool_id, "credits"))[0]

    async def _require_retry_counter(
        self, stored: StoredTask, count: int, kind: str
    ) -> None:
        if count > 0:
            return
        current = await self.get_task(stored.task.id)
        if current is None or current.revision != stored.revision:
            raise StoreConflict("task changed while reading retry accounting")
        raise RuntimeError(f"retry {kind} counter is inconsistent")

    def _lease_key(self, pool_id: str, worker_key_value: str) -> str:
        return f"{self.root}/pools/{pool_id}/worker-leases/{worker_key_value}"

    def _lease_prefix(self, pool_id: str) -> str:
        return f"{self.root}/pools/{pool_id}/worker-leases/"

    def _lease_heartbeat_key(self, pool_id: str, worker_key_value: str) -> str:
        return f"{self.root}/pools/{pool_id}/worker-heartbeats/{worker_key_value}"

    def _gateway_key(self, gateway_id: str) -> str:
        return f"{self.root}/gateways/{gateway_id}"

    def _gateway_prefix(self) -> str:
        return f"{self.root}/gateways/"

    def _discovery_recovery_lock_key(self) -> str:
        return self._meta_key("discovery-recovery-lock")

    def _owner_task_key(self, gateway_id: str, task_id: str) -> str:
        return f"{self.root}/gateway-owners/{gateway_id}/tasks/{task_id}"

    def _owner_task_prefix(self) -> str:
        return f"{self.root}/gateway-owners/"

    def _idempotency_key(self, principal_hash: str, key_hash: str) -> str:
        return f"{self.root}/idempotency/{principal_hash}/{key_hash}"

    def _meta_key(self, name: str) -> str:
        return f"{self.root}/meta/{name}"

    def _sequence_key(self) -> str:
        return self._meta_key("task-sequence")

    def _index_schema_key(self) -> str:
        return self._meta_key("task-index-schema")

    _sequence_token = staticmethod(task_transactions.sequence_token)

    def _task_index_prefix(
        self,
        *,
        pool_id: str | None,
        status: TaskStatus | None,
    ) -> str:
        pool = pool_id if pool_id is not None else "_all"
        status_value = status.value if status is not None else "_all"
        return f"{self.root}/indexes/tasks/{pool}/{status_value}/"

    def _task_index_key(
        self,
        task: VideoTask,
        *,
        pool_id: str | None,
        status: TaskStatus | None,
    ) -> str:
        return (
            self._task_index_prefix(pool_id=pool_id, status=status)
            + f"{self._sequence_token(task.created_seq)}/{task.id}"
        )

    def _all_task_index_keys(self, task: VideoTask) -> tuple[str, ...]:
        return (
            self._task_index_key(task, pool_id=None, status=None),
            self._task_index_key(task, pool_id=None, status=task.status),
            self._task_index_key(task, pool_id=task.pool_id, status=None),
            self._task_index_key(
                task,
                pool_id=task.pool_id,
                status=task.status,
            ),
        )

    def _status_task_index_keys(
        self, task: VideoTask, status: TaskStatus
    ) -> tuple[str, str]:
        return (
            self._task_index_key(task, pool_id=None, status=status),
            self._task_index_key(task, pool_id=task.pool_id, status=status),
        )

    def _expiry_index_key(self, task: VideoTask) -> str:
        return (
            f"{self.root}/indexes/expiry/{task.expires_at_ms:013d}/"
            f"{self._sequence_token(task.created_seq)}/{task.id}"
        )

    _encode = staticmethod(task_transactions.encode)

    @staticmethod
    def _task(value: EtcdValue) -> StoredTask:
        return StoredTask(
            VideoTask.from_dict(json.loads(value.value)), value.mod_revision
        )

    async def health(self) -> None:
        await self.client.range(self.root, prefix=True, limit=1, keys_only=True)

    async def close(self) -> None:
        await self.client.close()

    async def prepare(self) -> None:
        """Backfill v2 task indexes before this Gateway becomes ready."""

        marker_key = self._index_schema_key()
        marker = await self.client.get(marker_key)
        if marker is not None:
            try:
                marker_version = int(marker.value.decode())
            except (UnicodeDecodeError, ValueError) as exc:
                raise RuntimeError("invalid task index schema marker") from exc
            if marker_version == _INDEX_SCHEMA_VERSION:
                return
            if not 1 <= marker_version < _INDEX_SCHEMA_VERSION:
                raise RuntimeError("unsupported task index schema marker")

        # The Gateway calls prepare before it accepts traffic. Multiple new
        # Gateways may run this deterministic migration concurrently; every
        # task write is protected by its own mod revision and is idempotent.
        for _ in range(8):
            values, _snapshot_revision = await self.client.range_all(
                f"{self.root}/tasks/",
                prefix=True,
            )
            tasks = [self._task(value) for value in values]
            tasks.sort(key=lambda item: (item.task.created_at_ms, item.task.id))
            sequence, sequence_value = await self._sequence()
            next_sequence = max([sequence, *(item.task.created_seq for item in tasks)])
            conflicted = False
            for stored in tasks:
                task = stored.task
                task_changed = False
                if task.created_seq <= 0:
                    next_sequence += 1
                    task = _apply_patch(task, {"created_seq": next_sequence})
                    task_changed = True
                success = [
                    *[
                        self.client.put(key, task.id)
                        for key in self._all_task_index_keys(task)
                    ],
                    self.client.put(self._expiry_index_key(task), task.id),
                ]
                if task_changed:
                    success.insert(
                        0,
                        self.client.put(
                            self._task_key(task.id), self._encode(task.to_dict())
                        ),
                    )
                if task.status == TaskStatus.QUEUED:
                    success.append(
                        self.client.put(self._ordered_queue_key(task), task.id)
                    )
                if task.status in ACTIVE_STATUSES and task.owner_generation:
                    success.append(
                        self.client.put(
                            self._owner_task_key(task.owner_generation, task.id),
                            task.id,
                        )
                    )
                succeeded, _revision = await self.client.txn(
                    [self.client.compare_mod(self._task_key(task.id), stored.revision)],
                    success,
                )
                if not succeeded:
                    conflicted = True
                    break
            if conflicted:
                continue

            current_sequence, current_sequence_value = await self._sequence()
            target_sequence = max(current_sequence, next_sequence)
            compare = self._counter_compare(
                self._sequence_key(), current_sequence_value
            )
            success = [self.client.put(self._sequence_key(), str(target_sequence))]
            if (
                current_sequence == target_sequence
                and current_sequence_value is not None
            ):
                success = []
            if success:
                succeeded, _revision = await self.client.txn(compare, success)
                if not succeeded:
                    continue

            marker_compare = (
                [self.client.compare_version(marker_key, 0)]
                if marker is None
                else [self.client.compare_mod(marker_key, marker.mod_revision)]
            )
            succeeded, _revision = await self.client.txn(
                marker_compare,
                [self.client.put(marker_key, str(_INDEX_SCHEMA_VERSION))],
            )
            if succeeded:
                return
            marker = await self.client.get(marker_key)
            if (
                marker is not None
                and marker.value == str(_INDEX_SCHEMA_VERSION).encode()
            ):
                return
        raise StoreConflict("unable to prepare task indexes after repeated races")

    async def _counter(self, pool_id: str) -> tuple[int, EtcdValue | None]:
        value = await self.client.get(self._counter_key(pool_id))
        if value is None:
            return 0, None
        try:
            count = int(value.value.decode())
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(f"invalid queue counter for pool {pool_id}") from exc
        if count < 0:
            raise RuntimeError(f"negative queue counter for pool {pool_id}")
        return count, value

    async def _sequence(self) -> tuple[int, EtcdValue | None]:
        key = self._sequence_key()
        value = await self.client.get(key)
        if value is None:
            return 0, None
        try:
            sequence = int(value.value.decode())
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError("invalid task sequence counter") from exc
        if sequence < 0 or sequence >= 10**_SEQUENCE_WIDTH - 1:
            raise RuntimeError("task sequence counter is outside the supported range")
        return sequence, value

    def _counter_compare(self, key: str, value: EtcdValue | None) -> list[dict]:
        return task_transactions.compare_snapshot(self.client, key, value)

    async def create_task(
        self,
        task: VideoTask,
        *,
        principal_hash: str,
        idempotency_hash: str | None,
        queue_limit: int,
        pipeline_parent: StoredTask | None = None,
        initial_parent: VideoTask | None = None,
    ) -> tuple[StoredTask, bool]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        try:
            await asyncio.wait_for(self._create_task_lock.acquire(), timeout=5.0)
        except asyncio.TimeoutError as exc:
            raise GatewayError(
                503,
                "store_busy",
                "task admission is busy; retry with the same Idempotency-Key",
                error_type="service_unavailable_error",
                headers={"Retry-After": "1"},
            ) from exc
        try:
            return await self._create_task_serialized(
                task,
                principal_hash=principal_hash,
                idempotency_hash=idempotency_hash,
                queue_limit=queue_limit,
                deadline=deadline,
                pipeline_parent=pipeline_parent,
                initial_parent=initial_parent,
            )
        finally:
            self._create_task_lock.release()

    async def _create_task_serialized(
        self,
        task: VideoTask,
        *,
        principal_hash: str,
        idempotency_hash: str | None,
        queue_limit: int,
        deadline: float,
        pipeline_parent: StoredTask | None = None,
        initial_parent: VideoTask | None = None,
    ) -> tuple[StoredTask, bool]:
        task = _apply_patch(
            task,
            {
                "principal_hash": principal_hash,
                "idempotency_hash": None if initial_parent is not None else idempotency_hash,
            },
        )
        request = initial_parent or task
        task_key = self._task_key(task.id)
        queue_key = self._queue_key(task.pool_id, task.id)
        counter_key = self._counter_key(task.pool_id)
        idem_key = (
            self._idempotency_key(principal_hash, idempotency_hash)
            if idempotency_hash is not None
            else None
        )
        attempt = 0
        while asyncio.get_running_loop().time() < deadline:
            if idem_key is not None:
                existing = await task_transactions.get_idempotent(
                    self.client, idem_key, request.request_digest, self.get_task
                )
                if existing is not None:
                    return existing, False

            count, counter = await self._counter(task.pool_id)
            retry_count, retry_counter = await self._retry_counter(
                task.pool_id, "waiting"
            )
            sequence, sequence_value = await self._sequence()
            if count - retry_count >= queue_limit:
                raise GatewayError(429, "queue_full", "video queue is full")
            assigned = _apply_patch(task, {"created_seq": sequence + 1})
            compare, success = task_transactions.admission_transaction(
                self.client,
                task_key=task_key,
                task_json=assigned.to_dict(),
                sequence_key=self._sequence_key(),
                sequence=sequence,
                sequence_value=sequence_value,
                queue_counter_key=counter_key,
                queue_count=count,
                queue_counter_value=counter,
                queue_writes=[
                    self.client.put(queue_key, str(assigned.queued_at_ms)),
                    self.client.put(self._ordered_queue_key(assigned), assigned.id),
                ],
                index_writes=[
                    *[
                        self.client.put(key, assigned.id)
                        for key in self._all_task_index_keys(assigned)
                    ],
                    self.client.put(self._expiry_index_key(assigned), assigned.id),
                ],
                idempotency_key=idem_key,
                task_id=request.id,
                request_digest=request.request_digest,
                compares=[
                    self.client.compare_version(queue_key, 0),
                    *self._counter_compare(
                        self._retry_counter_key(task.pool_id, "waiting"), retry_counter
                    ),
                ],
            )
            linked_initial = None
            if initial_parent is not None:
                if pipeline_parent is not None or initial_parent.pool_id != assigned.pool_id:
                    raise ValueError("initial pipeline must use the same execution pool")
                linked_initial = _link_pipeline_child(initial_parent, assigned)
                linked_initial = _apply_patch(linked_initial, {"created_seq": sequence + 1})
                compare.append(self.client.compare_version(self._task_key(initial_parent.id), 0))
                success.extend([
                    self.client.put(self._task_key(initial_parent.id), self._encode(linked_initial.to_dict())),
                    *[self.client.put(k, initial_parent.id) for k in self._all_task_index_keys(linked_initial)],
                    self.client.put(self._expiry_index_key(linked_initial), initial_parent.id),
                ])
            if pipeline_parent is not None:
                linked_parent = _link_pipeline_child(pipeline_parent.task, assigned)
                compare.append(
                    self.client.compare_mod(
                        self._task_key(pipeline_parent.task.id),
                        pipeline_parent.revision,
                    )
                )
                success.append(
                    self.client.put(
                        self._task_key(linked_parent.id),
                        self._encode(linked_parent.to_dict()),
                    )
                )
            succeeded, revision = await self.client.txn(compare, success)
            if succeeded:
                return StoredTask(linked_initial or assigned, revision), True
            if pipeline_parent is not None:
                current_parent = await self.get_task(pipeline_parent.task.id)
                if (
                    current_parent is None
                    or current_parent.revision != pipeline_parent.revision
                ):
                    raise StoreConflict(
                        "pipeline parent changed before child admission"
                    )
            # Do not cancel an in-flight txn: its commit result may be ambiguous.
            # The existing client bounds each RPC; this deadline bounds retries.
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            delay = random.uniform(0.001, min(0.05, 0.002 * (2 ** min(attempt, 5))))
            await asyncio.sleep(min(delay, remaining))
            attempt += 1
        raise GatewayError(
            503,
            "store_busy",
            "task admission contention timed out; retry with the same Idempotency-Key",
            error_type="service_unavailable_error",
            headers={"Retry-After": "1"},
        )

    async def requeue_failed_attempt(
        self,
        stored: StoredTask,
        *,
        queue_limit: int,
        quarantine_until_ms: int | None = None,
        retry_wait_timeout_s: float = 600,
    ) -> StoredTask | None:
        """Atomically admit one retry without reopening a terminal task.

        Preserve the original FIFO sequence and idempotency identity. The old
        worker key is retained only to exclude that instance on the retry.
        This dedicated transition intentionally does not broaden the generic
        state machine's allowed transitions.
        """
        task = stored.task
        if (
            task.status not in {TaskStatus.DISPATCHING, TaskStatus.IN_PROGRESS}
            or task.attempt != 1
            or task.cancel_requested_at_ms is not None
            or not task.owner_generation
            or not task.worker_key
            or not task.execution_token
        ):
            return None
        count, counter = await self._counter(task.pool_id)
        credit = await self.client.get(self._retry_credit_key(task))
        if credit is None:
            return None
        waiting, waiting_value = await self._retry_counter(task.pool_id, "waiting")
        lease_key = self._lease_key(task.pool_id, task.worker_key)
        lease_value = await self.client.get(lease_key)
        if lease_value is None:
            return None
        lease = WorkerLease.from_dict(json.loads(lease_value.value))
        if (
            lease.task_id != task.id
            or lease.owner_generation != task.owner_generation
            or lease.execution_token != task.execution_token
        ):
            return None
        updated = _clone_task(task)
        updated.status = TaskStatus.QUEUED
        updated.queued_at_ms = now_ms()
        updated.owner_generation = None
        updated.execution_token = None
        updated.worker_lease_id = None
        updated.assigned_at_ms = None
        updated.started_at_ms = None
        updated.deadline_at_ms = now_ms() + int(retry_wait_timeout_s * 1000)
        updated.expires_at_ms = min(task.expires_at_ms, updated.deadline_at_ms)
        updated.completed_at_ms = None
        updated.queue_wait_s = None
        updated.inference_time_s = None
        updated.finalize_time_s = None
        updated.stage_durations = None
        updated.normalized_request = dict(updated.normalized_request)
        updated.normalized_request.pop(MODEL_EXECUTION_KEY, None)
        updated.normalized_request.pop(SR_TIMINGS_KEY, None)
        updated.error = None
        counter_key = self._counter_key(task.pool_id)
        queue_key = self._queue_key(task.pool_id, task.id)
        compare = [
            self.client.compare_mod(self._task_key(task.id), stored.revision),
            self.client.compare_mod(lease_key, lease_value.mod_revision),
            self.client.compare_mod(self._retry_credit_key(task), credit.mod_revision),
            self.client.compare_version(queue_key, 0),
            self.client.compare_version(
                self._gateway_key(task.owner_generation), 0, result="GREATER"
            ),
            *self._counter_compare(counter_key, counter),
            *self._counter_compare(
                self._retry_counter_key(task.pool_id, "waiting"), waiting_value
            ),
        ]
        success = [
            self.client.put(self._task_key(task.id), self._encode(updated.to_dict())),
            self.client.put(queue_key, str(updated.queued_at_ms)),
            self.client.put(self._ordered_queue_key(updated), task.id),
            self.client.put(counter_key, str(count + 1)),
            self.client.put(
                self._retry_counter_key(task.pool_id, "waiting"), str(waiting + 1)
            ),
            self.client.delete(self._expiry_index_key(task)),
            self.client.put(self._expiry_index_key(updated), task.id),
            self.client.delete(self._owner_task_key(task.owner_generation, task.id)),
            self.client.delete(
                self._lease_heartbeat_key(task.pool_id, task.worker_key)
            ),
            *[
                self.client.delete(key)
                for key in self._status_task_index_keys(task, task.status)
            ],
            *[
                self.client.put(key, task.id)
                for key in self._status_task_index_keys(updated, updated.status)
            ],
        ]
        if quarantine_until_ms is None:
            success.append(self.client.delete(lease_key))
        else:
            lease.state = "quarantined"
            lease.reuse_after_ms = quarantine_until_ms
            lease.heartbeat_at_ms = now_ms()
            success.append(self.client.put(lease_key, self._encode(lease.to_dict())))
        committed = await self._commit_task_update(updated, compare, success)
        if committed is None:
            raise StoreConflict("retry admission lost an etcd CAS race")
        return committed

    async def get_task(self, task_id: str) -> StoredTask | None:
        return await RecordRepository(self.client, self._task_key, self._task).load(
            task_id
        )

    async def get_idempotent(
        self, principal_hash: str, idempotency_hash: str
    ) -> StoredTask | None:
        value = await self.client.get(
            self._idempotency_key(principal_hash, idempotency_hash)
        )
        if value is None:
            return None
        try:
            task_id = json.loads(value.value)["task_id"]
        except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("invalid idempotency index record") from exc
        stored = await self.get_task(task_id)
        if stored is None:
            raise RuntimeError("idempotency index points to a missing task")
        return stored

    async def _list_indexed(
        self,
        prefix: str,
        *,
        after_task: VideoTask | None,
        limit: int,
        descending: bool,
        pool_id: str | None = None,
        status: TaskStatus | None = None,
    ) -> list[StoredTask]:
        if limit <= 0:
            return []
        if limit > 10_000:
            raise ValueError("task list limit must not exceed 10000")
        range_end = self.client.prefix_end(prefix)
        cursor = prefix.encode()
        if after_task is not None:
            after_key = (
                prefix
                + f"{self._sequence_token(after_task.created_seq)}/"
                + after_task.id
            ).encode()
            if descending:
                range_end = after_key
            else:
                cursor = after_key + b"\0"

        snapshot_revision = 0
        result: list[StoredTask] = []
        while len(result) < limit and cursor < range_end:
            page = await self.client.range_page(
                cursor,
                range_end=range_end,
                limit=min(128, limit - len(result)),
                keys_only=False,
                descending=descending,
                revision=snapshot_revision,
            )
            if snapshot_revision == 0:
                snapshot_revision = page.revision
                if snapshot_revision <= 0:
                    raise RuntimeError("task index response omitted its revision")
            if not page.values:
                break
            task_ids = [value.value.decode() for value in page.values]
            values, _revision = await self.client.get_many(
                [self._task_key(task_id) for task_id in task_ids],
                revision=snapshot_revision,
            )
            for value in values:
                if value is None:
                    raise RuntimeError("task index points to a missing task")
                stored = self._task(value)
                if pool_id is not None and stored.task.pool_id != pool_id:
                    raise RuntimeError("task pool index is inconsistent")
                if status is not None and stored.task.status != status:
                    raise RuntimeError("task status index is inconsistent")
                result.append(stored)
            last_key = page.values[-1].key.encode()
            if descending:
                if last_key >= range_end:
                    raise RuntimeError("descending task index cursor did not advance")
                range_end = last_key
            else:
                next_cursor = last_key + b"\0"
                if next_cursor <= cursor:
                    raise RuntimeError("ascending task index cursor did not advance")
                cursor = next_cursor
            if not page.more:
                break
        return result[:limit]

    async def list_tasks(
        self,
        *,
        pool_id: str | None = None,
        status: TaskStatus | None = None,
        after: str | None = None,
        limit: int = 100,
        descending: bool = False,
    ) -> list[StoredTask]:
        after_task: VideoTask | None = None
        if after is not None:
            stored = await self.get_task(after)
            if stored is None:
                return []
            after_task = stored.task
        prefix = self._task_index_prefix(pool_id=pool_id, status=status)
        return await self._list_indexed(
            prefix,
            after_task=after_task,
            limit=limit,
            descending=descending,
            pool_id=pool_id,
            status=status,
        )

    async def list_all_tasks(self) -> list[StoredTask]:
        values, _revision = await self.client.range_all(
            f"{self.root}/tasks/",
            prefix=True,
        )
        return [self._task(value) for value in values]

    async def list_queued(self, pool_id: str, *, limit: int = 100) -> list[StoredTask]:
        return await self._list_indexed(
            self._ordered_queue_prefix(pool_id),
            after_task=None,
            limit=limit,
            descending=False,
            pool_id=pool_id,
            status=TaskStatus.QUEUED,
        )

    async def queue_depth(self, pool_id: str) -> int:
        count, _ = await self._counter(pool_id)
        return count

    async def task_counts(self, pool_id: str) -> Mapping[TaskStatus, int]:
        values = await asyncio.gather(
            *(
                self.client.count_prefix(
                    self._task_index_prefix(pool_id=pool_id, status=status)
                )
                for status in TaskStatus
            )
        )
        return dict(zip(TaskStatus, values, strict=True))

    async def start_pipeline_parent(self, stored, *, max_active, deadline_at_ms):
        if (
            isinstance(max_active, bool)
            or not isinstance(max_active, int)
            or max_active < 1
        ):
            raise ValueError("max_active must be a positive integer")
        # Every parent start changes this per-pool fence in the SAME txn as
        # dequeue and status transition. Count existing status indexes at one
        # MVCC revision; no active-counter bootstrap or terminal cleanup is
        # needed, and in-flight parents from older code remain countable.
        key = f"{self.root}/pools/{stored.task.pool_id}/pipeline-start-fence"
        for _ in range(32):
            values, revision = await self.client.get_many([key])
            fence = values[0]
            counts = await asyncio.gather(
                *[
                    self.client.count_prefix(
                        self._task_index_prefix(
                            pool_id=stored.task.pool_id, status=status
                        ),
                        revision=revision,
                    )
                    for status in ACTIVE_STATUSES
                ]
            )
            if sum(counts) >= max_active:
                return None
            try:
                return await self._transition_once(
                    stored.task.id,
                    expected={TaskStatus.QUEUED},
                    expected_revision=stored.revision,
                    patch={
                        "status": TaskStatus.DISPATCHING,
                        "started_at_ms": now_ms(),
                        "deadline_at_ms": deadline_at_ms,
                        "queue_wait_s": max(
                            0, (now_ms() - stored.task.queued_at_ms) / 1000
                        ),
                    },
                    extra_compares=task_transactions.compare_snapshot(
                        self.client, key, fence
                    ),
                    extra_writes=[self.client.put(key, uuid.uuid4().hex)],
                )
            except StoreConflict:
                current = await self.get_task(stored.task.id)
                if current is None or current.revision != stored.revision:
                    return None
                await asyncio.sleep(0)
        return None

    async def list_due_tasks(
        self, before_ms: int, *, limit: int = 256
    ) -> list[StoredTask]:
        if limit <= 0:
            return []
        if limit > 10_000:
            raise ValueError("due task list limit must not exceed 10000")
        prefix = f"{self.root}/indexes/expiry/"
        range_end = (prefix + f"{before_ms + 1:013d}/").encode()
        page = await self.client.range_page(
            prefix,
            range_end=range_end,
            limit=limit,
        )
        if not page.values:
            return []
        task_ids = [value.value.decode() for value in page.values]
        values, _revision = await self.client.get_many(
            [self._task_key(task_id) for task_id in task_ids],
            revision=page.revision,
        )
        result: list[StoredTask] = []
        for value in values:
            if value is None:
                raise RuntimeError("expiry index points to a missing task")
            stored = self._task(value)
            if stored.task.expires_at_ms > before_ms:
                raise RuntimeError("expiry index is inconsistent")
            result.append(stored)
        return result

    async def _commit_task_update(self, updated, compare, writes):
        return await task_transactions.execute_fenced_transaction(
            self.client,
            compare,
            writes,
            committed=lambda revision: StoredTask(updated, revision),
            confirm=lambda: task_transactions.confirm_record_write(
                self.client,
                self._task_key(updated.id),
                self._encode(updated.to_dict()),
                self._task,
            ),
        )

    def _task_transition_writes(self, before: VideoTask, after: VideoTask) -> list[dict]:
        writes = [self.client.put(self._task_key(after.id), self._encode(after.to_dict()))]
        if before.status != after.status:
            writes.extend(
                self.client.delete(key)
                for key in self._status_task_index_keys(before, before.status)
            )
            writes.extend(
                self.client.put(key, after.id)
                for key in self._status_task_index_keys(after, after.status)
            )
        if (
            before.owner_generation
            and before.status not in TERMINAL_STATUSES
            and after.status in TERMINAL_STATUSES
        ):
            writes.append(self.client.delete(self._owner_task_key(before.owner_generation, before.id)))
        if before.expires_at_ms != after.expires_at_ms:
            writes.extend([
                self.client.delete(self._expiry_index_key(before)),
                self.client.put(self._expiry_index_key(after), after.id),
            ])
        return writes

    async def _cancel_queued_pipeline_child(self, parent, child, patch):
        updated_parent = _apply_patch(parent.task, patch)
        cancelled_child = await self._transition_once(
            child.task.id,
            expected={TaskStatus.QUEUED},
            expected_revision=child.revision,
            patch=patch,
            extra_compares=[self.client.compare_mod(self._task_key(parent.task.id), parent.revision)],
            extra_writes=self._task_transition_writes(parent.task, updated_parent),
        )
        return StoredTask(updated_parent, cancelled_child.revision)

    async def _confirm_reservation(self, updated, lease):
        task_key = self._task_key(updated.id)
        lease_key = self._lease_key(lease.pool_id, lease.worker_key)
        heartbeat_key = self._lease_heartbeat_key(lease.pool_id, lease.worker_key)
        values, _ = await self.client.get_many(
            [
                task_key,
                lease_key,
                heartbeat_key,
                self._gateway_key(lease.owner_generation),
            ]
        )
        task_value, held, heartbeat, owner = values
        if task_value is None or held is None or owner is None:
            return None
        current = self._task(task_value)
        identity = (
            "id",
            "pool_id",
            "backend_target",
            "attempt",
            "owner_generation",
            "execution_token",
            "worker_instance_id",
            "worker_key",
            "worker_lease_id",
        )
        if any(getattr(current.task, k) != getattr(updated, k) for k in identity):
            return None
        if held.value != self._encode(lease.to_dict()).encode():
            return None
        if heartbeat is not None and (
            heartbeat.lease != updated.worker_lease_id
            or json.loads(heartbeat.value)
            != {"task_id": updated.id, "lease_id": updated.worker_lease_id}
        ):
            return None
        # The persistent task + guard prove commitment even if an outage
        # expired the heartbeat. _run_reserved checks the heartbeat before
        # reading inputs or submitting a model, then settles the original
        # attempt safely instead of silently dropping an owned task.
        return current

    async def reserve(
        self,
        stored: StoredTask,
        lease: WorkerLease,
        *,
        deadline_at_ms: int,
        reserve_retry: bool = False,
        retry_limit: int = 32,
    ) -> StoredTask | None:
        task_key = self._task_key(stored.task.id)
        queue_key = self._queue_key(stored.task.pool_id, stored.task.id)
        counter_key = self._counter_key(stored.task.pool_id)
        lease_key = self._lease_key(lease.pool_id, lease.worker_key)
        heartbeat_key = self._lease_heartbeat_key(lease.pool_id, lease.worker_key)
        count, counter = await self._counter(stored.task.pool_id)
        if count <= 0:
            return None
        retry_waiting = self._is_retry_waiting(stored.task)
        if retry_waiting and (
            stored.task.expires_at_ms <= now_ms()
            or retry_excludes_worker(
                stored.task, lease.backend_target, lease.worker_instance_id
            )
        ):
            return None
        accounting_compare, accounting_success = [], []
        credit_key = self._retry_credit_key(stored.task)
        if retry_waiting or (reserve_retry and stored.task.attempt == 0):
            used, used_value = await self._retry_counter(stored.task.pool_id, "credits")
            used_key = self._retry_counter_key(stored.task.pool_id, "credits")
            accounting_compare.extend(self._counter_compare(used_key, used_value))
            if retry_waiting:
                waiting, waiting_value = await self._retry_counter(
                    stored.task.pool_id, "waiting"
                )
                await self._require_retry_counter(stored, waiting, "waiting")
                await self._require_retry_counter(stored, used, "credits")
                credit = await self.client.get(credit_key)
                if credit is None:
                    return None
                accounting_compare.extend(
                    [
                        self.client.compare_mod(credit_key, credit.mod_revision),
                        *self._counter_compare(
                            self._retry_counter_key(stored.task.pool_id, "waiting"),
                            waiting_value,
                        ),
                    ]
                )
                accounting_success.extend(
                    [
                        self.client.delete(credit_key),
                        self.client.put(used_key, str(used - 1)),
                        self.client.put(
                            self._retry_counter_key(stored.task.pool_id, "waiting"),
                            str(waiting - 1),
                        ),
                    ]
                )
            else:
                if used >= retry_limit:
                    return None
                accounting_compare.append(self.client.compare_version(credit_key, 0))
                accounting_success.extend(
                    [
                        self.client.put(credit_key, stored.task.id),
                        self.client.put(used_key, str(used + 1)),
                    ]
                )
        native_lease = await self.client.lease_grant(self.execution_lease_ttl_s)
        lease = copy.deepcopy(lease)
        lease.etcd_lease_id = native_lease.lease_id
        updated = _apply_patch(
            stored.task,
            {
                "status": TaskStatus.DISPATCHING,
                "attempt": stored.task.attempt + 1,
                "worker_instance_id": lease.worker_instance_id,
                "worker_key": lease.worker_key,
                "worker_lease_id": native_lease.lease_id,
                "owner_generation": lease.owner_generation,
                "execution_token": lease.execution_token,
                "assigned_at_ms": now_ms(),
                "deadline_at_ms": deadline_at_ms,
                "expires_at_ms": max(stored.task.expires_at_ms, deadline_at_ms)
                if retry_waiting
                else stored.task.expires_at_ms,
            },
        )
        compare = [
            *accounting_compare,
            self.client.compare_mod(task_key, stored.revision),
            self.client.compare_version(queue_key, 0, result="GREATER"),
            self.client.compare_version(lease_key, 0),
            self.client.compare_version(heartbeat_key, 0),
            self.client.compare_version(
                self._gateway_key(lease.owner_generation), 0, result="GREATER"
            ),
            *self._counter_compare(counter_key, counter),
        ]
        success = [
            *accounting_success,
            self.client.put(task_key, self._encode(updated.to_dict())),
            self.client.put(
                lease_key,
                self._encode(lease.to_dict()),
            ),
            self.client.put(
                heartbeat_key,
                self._encode(
                    {
                        "task_id": updated.id,
                        "lease_id": native_lease.lease_id,
                    }
                ),
                lease_id=native_lease.lease_id,
            ),
            self.client.delete(queue_key),
            self.client.delete(self._ordered_queue_key(stored.task)),
            self.client.put(counter_key, str(count - 1)),
            self.client.put(
                self._owner_task_key(lease.owner_generation, updated.id), updated.id
            ),
            *[
                self.client.delete(key)
                for key in self._status_task_index_keys(stored.task, stored.task.status)
            ],
            *[
                self.client.put(key, updated.id)
                for key in self._status_task_index_keys(updated, updated.status)
            ],
        ]
        if updated.expires_at_ms != stored.task.expires_at_ms:
            success.extend(
                [
                    self.client.delete(self._expiry_index_key(stored.task)),
                    self.client.put(self._expiry_index_key(updated), updated.id),
                ]
            )
        reserved = await task_transactions.execute_fenced_transaction(
            self.client,
            compare,
            success,
            committed=lambda revision: StoredTask(updated, revision),
            confirm=lambda: self._confirm_reservation(updated, lease),
        )
        # Only a definite conflict permits revocation. A lost ACK may already
        # have attached this lease to a live execution guard.
        if reserved is None:
            try:
                await self.client.lease_revoke(native_lease.lease_id)
            except Exception:
                pass
        return reserved

    async def transition(
        self,
        task_id: str,
        *,
        expected: Iterable[TaskStatus],
        patch: Mapping[str, Any],
        expected_revision: int | None = None,
        release_lease: bool = False,
        release_execution: bool = False,
        quarantine_until_ms: int | None = None,
    ) -> StoredTask:
        # A transition also compares shared queue/retry counters and the Worker
        # lease. Losing one of those comparisons does not mean this task changed.
        # Pin its original revision: never retry across cancellation or takeover.
        stored = await self.get_task(task_id)
        if stored is None:
            raise KeyError(task_id)
        revision = stored.revision if expected_revision is None else expected_revision
        expected = tuple(expected)
        for attempt in range(32):
            try:
                return await self._transition_once(
                    task_id,
                    expected=expected,
                    patch=patch,
                    expected_revision=revision,
                    release_lease=release_lease,
                    release_execution=release_execution,
                    quarantine_until_ms=quarantine_until_ms,
                    task_hint=stored,
                )
            except HandoffReservationLost:
                # This is a definitive fencing result, not shared-ledger CAS
                # contention. Retrying cannot restore ownership of a reused
                # Worker reservation and only delays the caller's safe
                # task-only failure path.
                raise
            except StoreConflict:
                current = await self.get_task(task_id)
                if (
                    current is None
                    or current.revision != revision
                    or current.task.status not in expected
                    or attempt == 31
                ):
                    raise
                await asyncio.sleep(
                    random.uniform(0.001, min(0.05, 0.002 * 2 ** min(attempt, 5)))
                )
        raise AssertionError("unreachable")

    async def _transition_once(
        self,
        task_id: str,
        *,
        expected: Iterable[TaskStatus],
        patch: Mapping[str, Any],
        expected_revision: int | None = None,
        release_lease: bool = False,
        release_execution: bool = False,
        quarantine_until_ms: int | None = None,
        task_hint: StoredTask | None = None,
        extra_compares=(),
        extra_writes=(),
    ) -> StoredTask:
        ledger_snapshot: dict[str, EtcdValue | None] | None = None
        # The hint only identifies keys. Re-read the task and its dependent
        # ledger/lease records in one MVCC snapshot, then validate its pinned
        # revision before using any of them. Never authorize a write from a
        # caller's possibly stale task object.
        if (
            task_hint is not None
            and task_hint.task.id == task_id
            and expected_revision is not None
            and task_hint.task.status in ACTIVE_STATUSES
            and patch.get("status") in TERMINAL_STATUSES
        ):
            hint = task_hint.task
            keys = [
                self._task_key(task_id),
                self._retry_credit_key(hint),
                self._retry_counter_key(hint.pool_id, "credits"),
            ]
            if release_lease and hint.worker_key is not None:
                keys.append(self._lease_key(hint.pool_id, hint.worker_key))
            values, _snapshot_revision = await self.client.get_many(keys)
            ledger_snapshot = dict(zip(keys, values, strict=True))
            task_value = values[0]
            stored = None if task_value is None else self._task(task_value)
        else:
            stored = await self.get_task(task_id)
        if stored is None:
            raise KeyError(task_id)
        expected_set = set(expected)
        if stored.task.status not in expected_set:
            raise StoreConflict(
                f"task status is {stored.task.status.value}, expected "
                + ", ".join(sorted(status.value for status in expected_set))
            )
        if expected_revision is not None and stored.revision != expected_revision:
            raise StoreConflict("task revision changed")
        updated = _apply_patch(stored.task, patch)
        if release_execution:
            _validate_fenced_release(stored.task, updated)
            if not release_lease or quarantine_until_ms is not None:
                raise ValueError(
                    "fenced execution transition must release, never quarantine"
                )
        task_key = self._task_key(task_id)
        compare: list[dict] = [
            self.client.compare_mod(task_key, stored.revision),
            *extra_compares,
        ]
        success = self._task_transition_writes(stored.task, updated)
        success.extend(extra_writes)

        if (
            stored.task.status == TaskStatus.QUEUED
            and updated.status != TaskStatus.QUEUED
        ):
            queue_key = self._queue_key(stored.task.pool_id, task_id)
            counter_key = self._counter_key(stored.task.pool_id)
            count, counter = await self._counter(stored.task.pool_id)
            if count <= 0:
                # Task and counter are separate reads. A concurrent reservation
                # or cancellation may have dequeued this task between them.
                # Let callers retry that race, but keep detecting a genuinely
                # inconsistent counter when the queued task is unchanged.
                current = await self.get_task(task_id)
                if current is None or current.revision != stored.revision:
                    raise StoreConflict("task changed while reading queue counter")
                raise RuntimeError("queue counter is inconsistent")
            compare.extend(
                [
                    self.client.compare_version(queue_key, 0, result="GREATER"),
                    *self._counter_compare(counter_key, counter),
                ]
            )
            success.extend(
                [
                    self.client.delete(queue_key),
                    self.client.delete(self._ordered_queue_key(stored.task)),
                    self.client.put(counter_key, str(count - 1)),
                ]
            )

        if self._is_retry_waiting(stored.task) and updated.status != TaskStatus.QUEUED:
            waiting, waiting_value = await self._retry_counter(
                stored.task.pool_id, "waiting"
            )
            await self._require_retry_counter(stored, waiting, "waiting")
            key = self._retry_counter_key(stored.task.pool_id, "waiting")
            compare.extend(self._counter_compare(key, waiting_value))
            success.append(self.client.put(key, str(waiting - 1)))
        if (
            updated.status in TERMINAL_STATUSES or release_execution
        ) and stored.task.status not in TERMINAL_STATUSES:
            credit_key = self._retry_credit_key(stored.task)
            credit = (
                ledger_snapshot[credit_key]
                if ledger_snapshot is not None
                else await self.client.get(credit_key)
            )
            if credit is not None:
                key = self._retry_counter_key(stored.task.pool_id, "credits")
                if ledger_snapshot is None:
                    used, used_value = await self._retry_counter(
                        stored.task.pool_id, "credits"
                    )
                else:
                    used_value = ledger_snapshot[key]
                    used = int(used_value.value) if used_value is not None else 0
                    if used < 0:
                        raise RuntimeError("negative retry credits counter")
                await self._require_retry_counter(stored, used, "credits")
                compare.extend(
                    [
                        self.client.compare_mod(credit_key, credit.mod_revision),
                        *self._counter_compare(key, used_value),
                    ]
                )
                success.extend(
                    [
                        self.client.delete(credit_key),
                        self.client.put(key, str(used - 1)),
                    ]
                )

        if release_lease and stored.task.worker_key is not None:
            lease_key = self._lease_key(stored.task.pool_id, stored.task.worker_key)
            heartbeat_key = self._lease_heartbeat_key(
                stored.task.pool_id, stored.task.worker_key
            )
            lease_value = (
                ledger_snapshot[lease_key]
                if ledger_snapshot is not None
                else await self.client.get(lease_key)
            )
            if release_execution:
                if lease_value is None:
                    raise HandoffReservationLost(
                        "result handoff lost its Worker reservation"
                    )
                held = WorkerLease.from_dict(json.loads(lease_value.value))
                if (held.task_id, held.owner_generation, held.execution_token) != (
                    task_id,
                    stored.task.owner_generation,
                    stored.task.execution_token,
                ):
                    raise HandoffReservationLost(
                        "result handoff lost its Worker reservation"
                    )
            if lease_value is not None:
                lease = WorkerLease.from_dict(json.loads(lease_value.value))
                if lease.task_id == task_id:
                    compare.append(
                        self.client.compare_mod(lease_key, lease_value.mod_revision)
                    )
                if lease.task_id == task_id and quarantine_until_ms is None:
                    success.extend(
                        [
                            self.client.delete(lease_key),
                            self.client.delete(heartbeat_key),
                        ]
                    )
                elif lease.task_id == task_id:
                    lease.state = "quarantined"
                    lease.reuse_after_ms = quarantine_until_ms
                    lease.heartbeat_at_ms = now_ms()
                    success.append(
                        self.client.put(lease_key, self._encode(lease.to_dict()))
                    )
                    success.append(self.client.delete(heartbeat_key))
            elif quarantine_until_ms is not None:
                if stored.task.worker_instance_id is None:
                    raise StoreConflict(
                        "cannot quarantine a task without a Worker instance"
                    )
                quarantine = WorkerLease(
                    pool_id=stored.task.pool_id,
                    worker_key=stored.task.worker_key,
                    worker_instance_id=stored.task.worker_instance_id,
                    backend_target=stored.task.backend_target,
                    task_id=stored.task.id,
                    owner_generation=stored.task.owner_generation or "unknown",
                    execution_token=stored.task.execution_token,
                    state="quarantined",
                    heartbeat_at_ms=now_ms(),
                    reuse_after_ms=quarantine_until_ms,
                )
                compare.append(self.client.compare_version(lease_key, 0))
                success.extend(
                    [
                        self.client.put(lease_key, self._encode(quarantine.to_dict())),
                        self.client.delete(heartbeat_key),
                    ]
                )

        committed = await self._commit_task_update(updated, compare, success)
        if committed is None:
            raise StoreConflict("task transition lost an etcd CAS race")
        return committed

    async def request_cancel(
        self, task_id: str, *, terminal_expires_at_ms: int | None = None
    ) -> StoredTask:
        for _ in range(8):
            stored = await self.get_task(task_id)
            if stored is None:
                raise KeyError(task_id)
            if stored.task.status == TaskStatus.QUEUED:
                patch = {
                    "status": TaskStatus.CANCELLED,
                    "cancel_requested_at_ms": now_ms(),
                    "completed_at_ms": now_ms(),
                    "expires_at_ms": terminal_expires_at_ms
                    or now_ms() + 60 * 60 * 1000,
                    "error": TaskError(
                        code="cancelled", message="video task was cancelled"
                    ),
                }
                expected: Iterable[TaskStatus] = {TaskStatus.QUEUED}
            elif stored.task.status in ACTIVE_STATUSES:
                if stored.task.cancel_requested_at_ms is not None:
                    return stored
                patch = {"cancel_requested_at_ms": now_ms()}
                expected = ACTIVE_STATUSES
            else:
                return stored
            try:
                return await self.transition(
                    task_id,
                    expected=expected,
                    expected_revision=stored.revision,
                    patch=patch,
                )
            except StoreConflict:
                continue
        raise StoreConflict("cancel lost repeated etcd CAS races")

    async def list_leases(self, pool_id: str) -> list[WorkerLease]:
        values = await self.client.range(self._lease_prefix(pool_id), prefix=True)
        return [WorkerLease.from_dict(json.loads(value.value)) for value in values]

    async def lease_snapshot(self, pool_id: str) -> tuple[dict[str, WorkerLease], int]:
        values, revision = await self.client.range_all(
            self._lease_prefix(pool_id),
            prefix=True,
        )
        leases = [WorkerLease.from_dict(json.loads(value.value)) for value in values]
        return {lease.worker_key: lease for lease in leases}, revision

    async def watch_leases(
        self, pool_id: str, *, start_revision: int
    ) -> AsyncIterator[LeaseWatchEvent]:
        prefix = self._lease_prefix(pool_id)
        async for response in self.client.watch_prefix(
            prefix,
            start_revision=start_revision,
            progress_notify=True,
        ):
            if not response.events:
                yield LeaseWatchEvent(
                    revision=response.revision,
                    worker_key=None,
                    lease=None,
                    created=response.created,
                )
                continue
            for event in response.events:
                key = event.value.key.rsplit("/", 1)[-1]
                lease = None
                if event.event_type != "DELETE":
                    lease = WorkerLease.from_dict(json.loads(event.value.value))
                    if lease.pool_id != pool_id or lease.worker_key != key:
                        raise RuntimeError("Worker lease watch index is inconsistent")
                yield LeaseWatchEvent(
                    revision=max(response.revision, event.value.mod_revision),
                    worker_key=key,
                    lease=lease,
                )

    async def task_watch_revision(self) -> int:
        page = await self.client.range_page(
            f"{self.root}/tasks/",
            prefix=True,
            limit=1,
            keys_only=True,
        )
        if page.revision <= 0:
            raise RuntimeError("task watch snapshot omitted its etcd revision")
        return page.revision

    async def watch_tasks(
        self, *, start_revision: int
    ) -> AsyncIterator[TaskWatchEvent]:
        prefix = f"{self.root}/tasks/"
        async for response in self.client.watch_prefix(
            prefix,
            start_revision=start_revision,
            progress_notify=True,
        ):
            if not response.events:
                yield TaskWatchEvent(
                    revision=response.revision,
                    task_id=None,
                    created=response.created,
                )
                continue
            for event in response.events:
                yield TaskWatchEvent(
                    revision=max(response.revision, event.value.mod_revision),
                    task_id=event.value.key.rsplit("/", 1)[-1],
                    deleted=event.event_type == "DELETE",
                )

    async def register_gateway(self, gateway_id: str, *, ttl_s: int) -> int:
        native_lease = await self.client.lease_grant(ttl_s)
        key = self._gateway_key(gateway_id)
        succeeded, _revision = await self.client.txn(
            [self.client.compare_version(key, 0)],
            [
                self.client.put(
                    key,
                    self._encode(
                        {
                            "gateway_id": gateway_id,
                            "lease_id": native_lease.lease_id,
                            "registered_at_ms": now_ms(),
                        }
                    ),
                    lease_id=native_lease.lease_id,
                )
            ],
        )
        if not succeeded:
            await self.client.lease_revoke(native_lease.lease_id)
            raise StoreConflict(f"Gateway owner already exists: {gateway_id}")
        return native_lease.lease_id

    async def keepalive_gateway(self, lease_id: int) -> None:
        await self.client.lease_keepalive(lease_id)

    async def unregister_gateway(self, lease_id: int) -> None:
        await self.client.lease_revoke(lease_id)

    async def discovery_instance_snapshot(
        self, backend_targets: Iterable[str]
    ) -> dict[str, set[int]]:
        snapshots: dict[str, set[int]] = {}
        for target in dict.fromkeys(backend_targets):
            endpoint_path = target.removeprefix("dyn://")
            parts = endpoint_path.split(".")
            if len(parts) != 3 or any(not part for part in parts):
                raise ValueError(f"invalid Dynamo backend target: {target!r}")
            namespace, component, endpoint = parts
            prefix = f"v1/instances/{namespace}/{component}/{endpoint}/"
            values, _revision = await self.client.range_all(prefix, prefix=True)
            instances: set[int] = set()
            for value in values:
                try:
                    payload = json.loads(value.value)
                    if not isinstance(payload, Mapping):
                        raise TypeError("discovery value must be an object")
                    instance_id = int(payload["instance_id"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise RuntimeError(
                        f"invalid Dynamo discovery value at {value.key!r}"
                    ) from exc
                if (
                    payload.get("namespace") != namespace
                    or payload.get("component") != component
                    or payload.get("endpoint") != endpoint
                ):
                    raise RuntimeError(
                        f"Dynamo discovery value does not match key {value.key!r}"
                    )
                instances.add(instance_id)
            snapshots[target] = instances
        return snapshots

    async def try_acquire_discovery_recovery(
        self, gateway_id: str, *, ttl_s: int
    ) -> bool:
        if ttl_s <= 0:
            raise ValueError("discovery recovery lock ttl must be positive")
        gateways, _revision = await self.client.range_all(
            self._gateway_prefix(), prefix=True, keys_only=True
        )
        # A single live Gateway must stay available and surface the mismatch;
        # only an HA deployment can repair replicas one at a time.
        if len(gateways) < 2:
            return False
        native_lease = await self.client.lease_grant(ttl_s)
        lock_key = self._discovery_recovery_lock_key()
        succeeded, _revision = await self.client.txn(
            [self.client.compare_version(lock_key, 0)],
            [
                self.client.put(
                    lock_key,
                    self._encode(
                        {
                            "gateway_id": gateway_id,
                            "acquired_at_ms": now_ms(),
                            "lease_id": native_lease.lease_id,
                        }
                    ),
                    lease_id=native_lease.lease_id,
                )
            ],
        )
        if not succeeded:
            await self.client.lease_revoke(native_lease.lease_id)
        return succeeded

    async def iter_orphaned_active_tasks(self) -> AsyncIterator[StoredTask]:
        prefix = self._owner_task_prefix()
        cursor = prefix.encode()
        range_end = self.client.prefix_end(prefix)
        snapshot_revision = 0
        while cursor < range_end:
            page = await self.client.range_page(
                cursor,
                range_end=range_end,
                limit=128,
                revision=snapshot_revision,
            )
            if snapshot_revision == 0:
                snapshot_revision = page.revision
            if not page.values:
                break
            gateway_ids: list[str] = []
            task_ids: list[str] = []
            for value in page.values:
                relative = value.key.removeprefix(prefix)
                parts = relative.split("/")
                if len(parts) != 3 or parts[1] != "tasks":
                    raise RuntimeError("invalid Gateway owner task index key")
                gateway_ids.append(parts[0])
                task_ids.append(parts[2])
            gateway_values, _revision = await self.client.get_many(
                [self._gateway_key(gateway_id) for gateway_id in gateway_ids],
                revision=snapshot_revision,
            )
            task_values, _revision = await self.client.get_many(
                [self._task_key(task_id) for task_id in task_ids],
                revision=snapshot_revision,
            )
            for gateway_id, task_id, gateway_value, task_value in zip(
                gateway_ids,
                task_ids,
                gateway_values,
                task_values,
                strict=True,
            ):
                if gateway_value is not None:
                    continue
                if task_value is None:
                    continue
                stored = self._task(task_value)
                if (
                    stored.task.status in ACTIVE_STATUSES
                    and stored.task.owner_generation == gateway_id
                    and stored.task.id == task_id
                ):
                    yield stored
            last_key = page.values[-1].key.encode()
            next_cursor = last_key + b"\0"
            if next_cursor <= cursor:
                raise RuntimeError("Gateway owner index cursor did not advance")
            cursor = next_cursor
            if not page.more:
                break

    async def claim_orphaned_active(
        self, stored: StoredTask, *, new_owner_generation: str
    ) -> StoredTask | None:
        task = stored.task
        if task.status == TaskStatus.FINALIZING and read_handoff(task) is not None:
            return await self.claim_finalizing(
                stored, new_owner_generation=new_owner_generation
            )
        if (
            task.status not in ACTIVE_STATUSES
            or not task.owner_generation
            or not task.worker_key
            or task.worker_instance_id is None
            or not task.execution_token
        ):
            return None
        native_lease = await self.client.lease_grant(self.execution_lease_ttl_s)
        lease = WorkerLease(
            pool_id=task.pool_id,
            worker_key=task.worker_key,
            worker_instance_id=task.worker_instance_id,
            backend_target=task.backend_target,
            task_id=task.id,
            owner_generation=new_owner_generation,
            execution_token=task.execution_token,
            state="running",
            heartbeat_at_ms=now_ms(),
            owner_expires_at_ms=now_ms() + self.execution_lease_ttl_s * 1000,
            etcd_lease_id=native_lease.lease_id,
        )
        updated = _apply_patch(
            task,
            {
                "owner_generation": new_owner_generation,
                "worker_lease_id": native_lease.lease_id,
            },
        )
        task_key = self._task_key(task.id)
        lease_key = self._lease_key(task.pool_id, task.worker_key)
        heartbeat_key = self._lease_heartbeat_key(task.pool_id, task.worker_key)
        existing_lease_value = await self.client.get(lease_key)
        if existing_lease_value is None:
            lease_compare = self.client.compare_version(lease_key, 0)
        else:
            existing_lease = WorkerLease.from_dict(
                json.loads(existing_lease_value.value)
            )
            if (
                existing_lease.task_id != task.id
                or existing_lease.owner_generation != task.owner_generation
            ):
                try:
                    await self.client.lease_revoke(native_lease.lease_id)
                except Exception:
                    pass
                return None
            lease_compare = self.client.compare_mod(
                lease_key, existing_lease_value.mod_revision
            )
        compare = [
            self.client.compare_mod(task_key, stored.revision),
            self.client.compare_version(self._gateway_key(task.owner_generation), 0),
            self.client.compare_version(
                self._gateway_key(new_owner_generation), 0, result="GREATER"
            ),
            lease_compare,
            self.client.compare_version(heartbeat_key, 0),
        ]
        success = [
            self.client.put(task_key, self._encode(updated.to_dict())),
            self.client.put(
                lease_key,
                self._encode(lease.to_dict()),
            ),
            self.client.put(
                heartbeat_key,
                self._encode(
                    {
                        "task_id": task.id,
                        "lease_id": native_lease.lease_id,
                    }
                ),
                lease_id=native_lease.lease_id,
            ),
            self.client.delete(self._owner_task_key(task.owner_generation, task.id)),
            self.client.put(
                self._owner_task_key(new_owner_generation, task.id), task.id
            ),
        ]
        claimed = await task_transactions.execute_fenced_transaction(
            self.client,
            compare,
            success,
            committed=lambda revision: StoredTask(updated, revision),
            confirm=lambda: self._confirm_reservation(updated, lease),
        )
        if claimed is None:
            try:
                await self.client.lease_revoke(native_lease.lease_id)
            except Exception:
                pass
        return claimed

    async def claim_finalizing(
        self, stored: StoredTask, *, new_owner_generation: str
    ) -> StoredTask | None:
        task = stored.task
        if task.status != TaskStatus.FINALIZING or read_handoff(task) is None:
            return None
        if not task.owner_generation or task.owner_generation == new_owner_generation:
            return None
        updated = _apply_patch(
            task, {"owner_generation": new_owner_generation, "worker_lease_id": None}
        )
        comparisons = [
            self.client.compare_mod(self._task_key(task.id), stored.revision),
            self.client.compare_version(self._gateway_key(task.owner_generation), 0),
            self.client.compare_version(
                self._gateway_key(new_owner_generation), 0, result="GREATER"
            ),
        ]
        success = [
            self.client.put(self._task_key(task.id), self._encode(updated.to_dict())),
            self.client.delete(self._owner_task_key(task.owner_generation, task.id)),
            self.client.put(
                self._owner_task_key(new_owner_generation, task.id), task.id
            ),
        ]
        succeeded, revision = await self.client.txn(comparisons, success)
        return StoredTask(updated, revision) if succeeded else None

    async def release_lease(self, pool_id: str, worker_key_value: str) -> None:
        key = self._lease_key(pool_id, worker_key_value)
        heartbeat_key = self._lease_heartbeat_key(pool_id, worker_key_value)
        value = await self.client.get(key)
        if value is None:
            return
        await self.client.txn(
            [self.client.compare_mod(key, value.mod_revision)],
            [self.client.delete(key), self.client.delete(heartbeat_key)],
        )

    async def heartbeat_lease(
        self,
        pool_id: str,
        worker_key_value: str,
        task_id: str,
        lease_id: int | None = None,
    ) -> None:
        key = self._lease_key(pool_id, worker_key_value)
        value = await self.client.get(key)
        if value is None:
            raise StoreConflict("Worker execution lease no longer exists")
        lease = WorkerLease.from_dict(json.loads(value.value))
        if lease.task_id != task_id:
            raise StoreConflict("Worker execution lease belongs to another task")
        if lease_id is not None:
            if lease.etcd_lease_id != lease_id:
                raise StoreConflict("Worker execution lease identity changed")
            # Rolling upgrades may still encounter the legacy representation,
            # where the logical Worker guard itself is attached to the native
            # lease. Keep it alive until that task reaches a terminal state.
            if value.lease == lease_id:
                await self.client.lease_keepalive(lease_id)
                return
            if value.lease != 0:
                raise StoreConflict("Worker execution guard has an invalid lease")
            heartbeat_value = await self.client.get(
                self._lease_heartbeat_key(pool_id, worker_key_value)
            )
            if heartbeat_value is None or heartbeat_value.lease != lease_id:
                raise StoreConflict("Worker execution heartbeat no longer exists")
            try:
                heartbeat = json.loads(heartbeat_value.value)
            except (TypeError, ValueError) as exc:
                raise StoreConflict("Worker execution heartbeat is invalid") from exc
            if (
                heartbeat.get("task_id") != task_id
                or heartbeat.get("lease_id") != lease_id
            ):
                raise StoreConflict("Worker execution heartbeat identity changed")
            await self.client.lease_keepalive(lease_id)
            return
        lease.heartbeat_at_ms = now_ms()
        lease.owner_expires_at_ms = now_ms() + 15_000
        succeeded, _revision = await self.client.txn(
            [self.client.compare_mod(key, value.mod_revision)],
            [self.client.put(key, self._encode(lease.to_dict()))],
        )
        if not succeeded:
            raise StoreConflict("Worker execution lease changed during heartbeat")

    async def delete_expired(self, stored: StoredTask) -> bool:
        if stored.task.status != TaskStatus.EXPIRED:
            return False
        task_key = self._task_key(stored.task.id)
        compare = [self.client.compare_mod(task_key, stored.revision)]
        success = [
            self.client.delete(task_key),
            *[
                self.client.delete(key)
                for key in self._all_task_index_keys(stored.task)
            ],
            self.client.delete(self._expiry_index_key(stored.task)),
        ]
        if stored.task.owner_generation:
            success.append(
                self.client.delete(
                    self._owner_task_key(stored.task.owner_generation, stored.task.id)
                )
            )
        if stored.task.principal_hash and stored.task.idempotency_hash:
            idem_key = self._idempotency_key(
                stored.task.principal_hash, stored.task.idempotency_hash
            )
            value = await self.client.get(idem_key)
            if value is not None:
                try:
                    points_to_task = (
                        json.loads(value.value).get("task_id") == stored.task.id
                    )
                except (
                    AttributeError,
                    TypeError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                ):
                    points_to_task = False
                if points_to_task:
                    compare.append(
                        self.client.compare_mod(idem_key, value.mod_revision)
                    )
                    success.append(self.client.delete(idem_key))
        succeeded, _ = await self.client.txn(compare, success)
        return succeeded

    async def reconcile_pool(self, pool_id: str) -> None:
        await self.prepare()
        for _ in range(8):
            index_values, snapshot_revision = await self.client.range_all(
                self._task_index_prefix(pool_id=pool_id, status=TaskStatus.QUEUED),
                prefix=True,
            )
            task_ids = [value.value.decode() for value in index_values]
            task_records: list[EtcdValue | None] = []
            for offset in range(0, len(task_ids), 128):
                values, _revision = await self.client.get_many(
                    [
                        self._task_key(task_id)
                        for task_id in task_ids[offset : offset + 128]
                    ],
                    revision=snapshot_revision,
                )
                task_records.extend(values)
            expected: dict[str, StoredTask] = {}
            for value in task_records:
                if value is None:
                    raise RuntimeError("queued task index points to a missing task")
                stored = self._task(value)
                if (
                    stored.task.pool_id != pool_id
                    or stored.task.status != TaskStatus.QUEUED
                ):
                    raise RuntimeError("queued task index is inconsistent")
                expected[stored.task.id] = stored
            queue_values, _ = await self.client.range_all(
                self._queue_prefix(pool_id),
                prefix=True,
                revision=snapshot_revision,
            )
            existing = {value.key.rsplit("/", 1)[-1]: value for value in queue_values}
            ordered_values, _ = await self.client.range_all(
                self._ordered_queue_prefix(pool_id),
                prefix=True,
                revision=snapshot_revision,
            )
            ordered = {value.value.decode(): value for value in ordered_values}
            conflicted = False
            for task_id in sorted(set(existing) - set(expected)):
                task_record = await self.client.get(self._task_key(task_id))
                if task_record is not None:
                    current = self._task(task_record)
                    if (
                        current.task.pool_id == pool_id
                        and current.task.status == TaskStatus.QUEUED
                    ):
                        succeeded, _ = await self.client.txn(
                            [
                                self.client.compare_mod(
                                    task_record.key, task_record.mod_revision
                                )
                            ],
                            [
                                *[
                                    self.client.put(key, task_id)
                                    for key in self._all_task_index_keys(current.task)
                                ],
                                self.client.put(
                                    self._ordered_queue_key(current.task), task_id
                                ),
                                self.client.put(
                                    self._expiry_index_key(current.task), task_id
                                ),
                            ],
                        )
                        conflicted = True
                        if not succeeded:
                            continue
                        continue
                count, counter = await self._counter(pool_id)
                task_compare = (
                    self.client.compare_mod(task_record.key, task_record.mod_revision)
                    if task_record is not None
                    else self.client.compare_version(self._task_key(task_id), 0)
                )
                succeeded, _ = await self.client.txn(
                    [
                        self.client.compare_mod(
                            existing[task_id].key,
                            existing[task_id].mod_revision,
                        ),
                        task_compare,
                        *self._counter_compare(self._counter_key(pool_id), counter),
                    ],
                    [
                        self.client.delete(existing[task_id].key),
                        self.client.put(
                            self._counter_key(pool_id), str(max(0, count - 1))
                        ),
                    ],
                )
                conflicted = conflicted or not succeeded
            for task_id in sorted(set(expected) - set(existing)):
                count, counter = await self._counter(pool_id)
                succeeded, _ = await self.client.txn(
                    [
                        self.client.compare_mod(
                            self._task_key(task_id), expected[task_id].revision
                        ),
                        self.client.compare_version(
                            self._queue_key(pool_id, task_id), 0
                        ),
                        *self._counter_compare(self._counter_key(pool_id), counter),
                    ],
                    [
                        self.client.put(
                            self._queue_key(pool_id, task_id),
                            str(expected[task_id].task.queued_at_ms),
                        ),
                        self.client.put(self._counter_key(pool_id), str(count + 1)),
                    ],
                )
                conflicted = conflicted or not succeeded
            for task_id in sorted(set(ordered) - set(expected)):
                task_record = await self.client.get(self._task_key(task_id))
                if task_record is not None:
                    current = self._task(task_record)
                    if (
                        current.task.pool_id == pool_id
                        and current.task.status == TaskStatus.QUEUED
                    ):
                        expected_ordered_key = self._ordered_queue_key(current.task)
                        repair = [
                            *[
                                self.client.put(key, task_id)
                                for key in self._all_task_index_keys(current.task)
                            ],
                            self.client.put(expected_ordered_key, task_id),
                            self.client.put(
                                self._expiry_index_key(current.task), task_id
                            ),
                        ]
                        if ordered[task_id].key != expected_ordered_key:
                            repair.append(self.client.delete(ordered[task_id].key))
                        await self.client.txn(
                            [
                                self.client.compare_mod(
                                    task_record.key, task_record.mod_revision
                                ),
                                self.client.compare_mod(
                                    ordered[task_id].key,
                                    ordered[task_id].mod_revision,
                                ),
                            ],
                            repair,
                        )
                        conflicted = True
                        continue
                task_compare = (
                    self.client.compare_mod(task_record.key, task_record.mod_revision)
                    if task_record is not None
                    else self.client.compare_version(self._task_key(task_id), 0)
                )
                succeeded, _ = await self.client.txn(
                    [
                        self.client.compare_mod(
                            ordered[task_id].key,
                            ordered[task_id].mod_revision,
                        ),
                        task_compare,
                    ],
                    [self.client.delete(ordered[task_id].key)],
                )
                conflicted = conflicted or not succeeded
            for task_id in sorted(set(expected) - set(ordered)):
                task = expected[task_id]
                ordered_key = self._ordered_queue_key(task.task)
                succeeded, _ = await self.client.txn(
                    [
                        self.client.compare_mod(self._task_key(task_id), task.revision),
                        self.client.compare_version(ordered_key, 0),
                    ],
                    [self.client.put(ordered_key, task_id)],
                )
                conflicted = conflicted or not succeeded
            if conflicted:
                continue

            counter_key = self._counter_key(pool_id)
            _count, counter = await self._counter(pool_id)
            current_queue, _ = await self.client.range_all(
                self._queue_prefix(pool_id),
                prefix=True,
                keys_only=True,
            )
            succeeded, _ = await self.client.txn(
                self._counter_compare(counter_key, counter),
                [self.client.put(counter_key, str(len(current_queue)))],
            )
            if succeeded:
                return
        raise StoreConflict(
            "unable to reconcile queue after repeated etcd CAS conflicts"
        )


def terminal_error(code: str, message: str, *, retryable: bool = False) -> TaskError:
    return TaskError(code=code, message=message, retryable=retryable)
