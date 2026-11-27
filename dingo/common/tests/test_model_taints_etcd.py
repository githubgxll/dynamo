# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from dingo.common import model_taints
from dingo.common.model_taints_etcd import (
    EtcdJsonClient,
    EtcdTaintStore,
    ModelTaintSync,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


class _Etcd:
    def __init__(self):
        self.record = None
        self.revision = 0
        self.conflict = False

    def read(self, key):
        return copy.deepcopy(self.record), str(self.revision)

    def write(self, key, revision, value):
        if self.conflict:
            self.conflict = False
            self.record["taints"].append("capacity/concurrent")
            self.revision += 1
        if revision != str(self.revision):
            return False
        self.record = copy.deepcopy(value)
        self.revision += 1
        return True


def _store(initial=None):
    pod = SimpleNamespace(metadata=SimpleNamespace(uid="uid-1", labels={"lane": "S"}))
    pods = Mock()
    pods.read_namespaced_pod.side_effect = lambda *a, **kw: pod
    etcd = _Etcd()
    store = EtcdTaintStore(
        etcd, pods, "/test/worker-0", "worker-0", "test", "uid-1", initial
    )
    return store, pod, etcd


def test_labels_persist_and_preserve_unrelated_taints():
    store, pod, etcd = _store('["capacity/fast"]')
    assert store.reconcile() == ["capacity/fast", "lane/S"]
    pod.metadata.labels["lane"] = "GL"
    assert store.reconcile() == ["capacity/fast", "lane/GL"]
    assert etcd.record["taints"] == ["capacity/fast", "lane/GL"]
    pod.metadata.labels.clear()
    assert store.reconcile() == ["capacity/fast"]


def test_post_survives_unchanged_label_and_recreated_pod():
    store, pod, etcd = _store()
    store.reconcile()
    assert store.reconcile(["lane/BL"]) == ["lane/BL"]
    assert store.reconcile() == ["lane/BL"]  # Old lane=S cannot undo the POST.
    pod.metadata.uid = "uid-2"
    with pytest.raises(RuntimeError, match="identity changed"):
        store.reconcile()  # The old process cannot write as the replacement Pod.
    replacement = EtcdTaintStore(
        etcd, store.pods, store.key, "worker-0", "test", "uid-2", "@/missing.json"
    )
    assert replacement.reconcile() == ["lane/BL"]  # Ignore stale startup files/labels.
    pod.metadata.labels["lane"] = "GL"
    assert replacement.reconcile() == ["lane/GL"]


def test_conflicting_update_rereads_and_preserves_concurrent_taints():
    store, pod, etcd = _store()
    store.reconcile()
    pod.metadata.labels["lane"] = "GL"
    etcd.conflict = True
    assert store.reconcile() == ["capacity/concurrent", "lane/GL"]


def test_stale_label_snapshot_cannot_overwrite_a_newer_post():
    store, pod, etcd = _store()
    store.reconcile()
    old_pod = copy.deepcopy(pod)

    def racing_pod_get(*args, **kwargs):
        # While a Pod GET is in flight, a POST sees lane=GL and saves BL.
        pod.metadata.labels["lane"] = "GL"
        etcd.record.update(taints=["lane/BL"], observed_lane="GL")
        etcd.revision += 1
        store.pods.read_namespaced_pod.side_effect = lambda *a, **kw: pod
        return old_pod

    store.pods.read_namespaced_pod.side_effect = racing_pod_get
    store.reconcile()
    assert etcd.record["taints"] == ["lane/BL"]
    assert store.reconcile() == ["lane/BL"]


def test_old_pod_cannot_overwrite_new_owner_during_a_racing_get():
    store, pod, etcd = _store()
    store.reconcile()
    old_pod = copy.deepcopy(pod)

    def racing_pod_get(*args, **kwargs):
        pod.metadata.uid = "uid-2"
        etcd.record.update(pod_uid="uid-2", taints=["lane/GL"])
        etcd.revision += 1
        store.pods.read_namespaced_pod.side_effect = lambda *a, **kw: pod
        return old_pod

    store.pods.read_namespaced_pod.side_effect = racing_pod_get
    with pytest.raises(RuntimeError, match="identity changed"):
        store.reconcile(["lane/BL"])
    assert etcd.record["pod_uid"] == "uid-2"
    assert etcd.record["taints"] == ["lane/GL"]


def test_invalid_persisted_state_fails_instead_of_resetting():
    store, _, etcd = _store()
    etcd.record = {"version": 99}
    with pytest.raises(ValueError, match="Invalid persisted"):
        store.reconcile()


def test_etcd_transaction_is_revision_guarded_and_has_no_lease():
    client = object.__new__(EtcdJsonClient)
    client.request = Mock(return_value={"succeeded": True})
    assert client.write("/pool/pod", "42", {"taints": ["lane/GL"]})
    path, body = client.request.call_args.args
    assert path == "/v3/kv/txn"
    assert body["compare"] == [
        {
            "key": client.encode("/pool/pod"),
            "result": "EQUAL",
            "target": "MOD",
            "modRevision": "42",
        }
    ]
    assert "lease" not in body["success"][0]["requestPut"]
    client.write("/pool/pod", "0", {})
    assert client.request.call_args.args[1]["compare"][0]["target"] == "VERSION"


def test_post_persistence_failure_never_updates_runtime(monkeypatch):
    update = AsyncMock()
    monkeypatch.setattr(model_taints, "update_model_taints", update)

    async def scenario():
        ready = asyncio.Event()
        ready.set()
        store = Mock()
        store.reconcile.side_effect = RuntimeError("etcd unavailable")
        sync = ModelTaintSync(store, object(), ready)
        with pytest.raises(RuntimeError, match="etcd unavailable"):
            await sync.apply(["lane/GL"])
        update.assert_not_awaited()

    asyncio.run(scenario())


def test_persisted_post_retries_runtime_failure(monkeypatch):
    update = AsyncMock(side_effect=[RuntimeError("publish failed"), None])
    monkeypatch.setattr(model_taints, "update_model_taints", update)

    async def scenario():
        ready = asyncio.Event()
        ready.set()
        store, _, etcd = _store()
        sync = ModelTaintSync(store, object(), ready)
        with pytest.raises(RuntimeError, match="publish failed"):
            await sync.apply(["lane/GL"])
        assert etcd.record["taints"] == ["lane/GL"]
        await sync.reconcile_once()
        assert sync.applied == ["lane/GL"]
        assert update.await_count == 2

    asyncio.run(scenario())


def test_sync_waits_for_registration_and_closes_client(monkeypatch):
    async def scenario():
        ready = asyncio.Event()
        applied = asyncio.Event()
        store = Mock()
        store.reconcile.return_value = ["lane/S"]

        async def update(*args):
            applied.set()

        monkeypatch.setattr(model_taints, "update_model_taints", update)
        sync = ModelTaintSync(store, object(), ready)
        sync.start()
        await asyncio.sleep(0)
        store.reconcile.assert_not_called()
        ready.set()
        await asyncio.wait_for(applied.wait(), 2)
        await sync.close()
        store.close.assert_called_once()

    asyncio.run(scenario())


def test_post_waiting_on_lock_does_not_write_after_shutdown(monkeypatch):
    update = AsyncMock()
    monkeypatch.setattr(model_taints, "update_model_taints", update)

    async def scenario():
        ready = asyncio.Event()
        ready.set()
        store = Mock()
        sync = ModelTaintSync(store, object(), ready)
        await sync.lock.acquire()
        post = asyncio.create_task(sync.apply(["lane/GL"]))
        await asyncio.sleep(0)
        close = asyncio.create_task(sync.close())
        await asyncio.sleep(0)
        sync.lock.release()
        with pytest.raises(RuntimeError, match="retry after readiness"):
            await post
        await close
        store.reconcile.assert_not_called()
        store.close.assert_called_once()
        update.assert_not_awaited()

    asyncio.run(scenario())
