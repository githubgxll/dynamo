# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in durable per-Pod taints, using the existing etcd and Pod label API."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import ssl
import tempfile
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote, urlsplit

from dingo.common import model_taints

logger = logging.getLogger(__name__)
_POLL_SECONDS = 5


class EtcdJsonClient:
    """Small client for etcd's v3 JSON gateway, with revision-based writes.

    Uses the same ETCD_ENDPOINTS and ETCD_AUTH_* settings as discovery, but
    deliberately never attaches the discovery lease to persisted taint keys.
    """

    def __init__(self) -> None:
        endpoints = os.environ.get("ETCD_ENDPOINTS", "").split(",")
        self.endpoints = []
        for endpoint in endpoints:
            endpoint = endpoint.strip()
            if not endpoint:
                continue
            if "://" not in endpoint:
                endpoint = "http://" + endpoint
            parsed = urlsplit(endpoint)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                raise ValueError("ETCD_ENDPOINTS must contain HTTP(S) client URLs")
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError("Use ETCD_AUTH_* for etcd credentials")
            self.endpoints.append(endpoint.rstrip("/"))
        if not self.endpoints:
            raise ValueError("ETCD_ENDPOINTS is required for durable model taints")
        ca = os.environ.get("ETCD_AUTH_CA")
        cert = os.environ.get("ETCD_AUTH_CLIENT_CERT")
        key = os.environ.get("ETCD_AUTH_CLIENT_KEY")
        if bool(cert) != bool(key):
            raise ValueError(
                "ETCD_AUTH_CLIENT_CERT and ETCD_AUTH_CLIENT_KEY must be paired"
            )
        if any((ca, cert, key)) and any(
            e.startswith("http://") for e in self.endpoints
        ):
            raise ValueError("ETCD_AUTH TLS settings require https:// endpoints")
        context = ssl.create_default_context(cadata=ca)
        if cert and key:
            # Discovery's TLS settings contain PEM contents, not file paths.
            with tempfile.TemporaryDirectory() as directory:
                cert_path = Path(directory) / "cert.pem"
                key_path = Path(directory) / "key.pem"
                cert_path.write_text(cert)
                key_path.write_text(key)
                context.load_cert_chain(cert_path, key_path)
        # Match a direct cluster client rather than sending credentials via a proxy.
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=context),
        )
        self.username = os.environ.get("ETCD_AUTH_USERNAME")
        self.password = os.environ.get("ETCD_AUTH_PASSWORD")
        if (self.username is None) != (self.password is None):
            raise ValueError("ETCD_AUTH_USERNAME and ETCD_AUTH_PASSWORD must be paired")
        self.token: str | None = None

    @staticmethod
    def encode(value: str) -> str:
        return base64.b64encode(value.encode()).decode()

    def _call(self, endpoint: str, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = self.token
        request = urllib.request.Request(
            endpoint + path, data=json.dumps(body).encode(), headers=headers
        )
        with self.opener.open(request, timeout=5) as response:
            result = json.load(response)
        if "error" in result:
            raise RuntimeError(f"etcd gateway rejected {path}")
        return result

    def request(self, path: str, body: dict) -> dict:
        for endpoint in self.endpoints:
            for attempt in range(2):
                try:
                    if self.username is not None and self.token is None:
                        self.token = self._call(
                            endpoint,
                            "/v3/auth/authenticate",
                            {"name": self.username, "password": self.password},
                        )["token"]
                    return self._call(endpoint, path, body)
                except urllib.error.HTTPError as exc:
                    if exc.code == 401 and self.username is not None and attempt == 0:
                        self.token = None
                        continue
                    if exc.code < 500:
                        raise RuntimeError(
                            f"etcd {path} returned HTTP {exc.code}; check gateway and permissions"
                        ) from None
                    break
                except (urllib.error.URLError, TimeoutError, OSError):
                    break
        raise RuntimeError(f"etcd {path} unavailable on all configured endpoints")

    def read(self, key: str) -> tuple[dict | None, str]:
        rows = self.request("/v3/kv/range", {"key": self.encode(key)}).get("kvs", [])
        if not rows:
            return None, "0"
        row = rows[0]
        return json.loads(base64.b64decode(row["value"])), str(row["mod_revision"])

    def write(self, key: str, revision: str, value: dict) -> bool:
        encoded_key = self.encode(key)
        compare = {"key": encoded_key, "result": "EQUAL"}
        if revision == "0":
            compare.update(target="VERSION", version="0")
        else:
            compare.update(target="MOD", modRevision=revision)
        return self.request(
            "/v3/kv/txn",
            {
                "compare": [compare],
                "success": [
                    {
                        "requestPut": {
                            "key": encoded_key,
                            "value": self.encode(json.dumps(value)),
                        }
                    }
                ],
            },
        ).get("succeeded", False)


class EtcdTaintStore:
    """Persist one stable Pod's desired taints and last observed label together.

    Recreated Pods restore the saved taints, even when their template brings
    back an old lane label. Unchanged labels never override a newer POST.
    """

    def __init__(
        self,
        etcd,
        pods,
        key: str,
        pod_name: str,
        namespace: str,
        pod_uid: str,
        initial: str | None = None,
        label: str = "lane",
    ) -> None:
        self.etcd = etcd
        self.pods = pods
        self.key = key
        self.pod_name = pod_name
        self.namespace = namespace
        self.pod_uid = pod_uid
        self.initial = initial
        self.label = label

    @classmethod
    def from_env(cls, initial=None, namespace=None) -> EtcdTaintStore | None:
        if not model_taints.etcd_taint_sync_enabled():
            return None
        settings = {
            "pod_name": os.environ.get("POD_NAME"),
            "namespace": os.environ.get("POD_NAMESPACE"),
            "pod_uid": os.environ.get("POD_UID"),
            "pool": namespace or os.environ.get("DYN_NAMESPACE"),
        }
        if not all(settings.values()):
            raise ValueError(
                "Durable model taints require POD_NAME, POD_NAMESPACE, POD_UID "
                "and Dynamo namespace"
            )
        etcd = EtcdJsonClient()
        from kubernetes import client, config

        configuration = client.Configuration()
        config.load_incluster_config(client_configuration=configuration)
        configuration.retries = 0
        pods = client.CoreV1Api(client.ApiClient(configuration))
        key = "/dingo/model-taints/v1/" + "/".join(
            quote(settings[field], safe="")
            for field in ("pool", "namespace", "pod_name")
        )
        return cls(
            etcd,
            pods,
            key,
            settings["pod_name"],
            settings["namespace"],
            settings["pod_uid"],
            initial,
            os.environ.get("DYN_MODEL_TAINTS_LANE_LABEL", "lane"),
        )

    def close(self) -> None:
        self.pods.api_client.close()

    def reconcile(self, requested: list[str] | None = None) -> list[str]:
        if requested is not None:
            requested = model_taints._validate_taints(requested)
        for _ in range(5):
            # Read the CAS revision before observing labels. Reading etcd after
            # a slow Pod GET could pair an old label with a newer POST's state
            # and overwrite it without a revision conflict.
            record, revision = self.etcd.read(self.key)
            pod = self.pods.read_namespaced_pod(
                self.pod_name, self.namespace, _request_timeout=(3, 5)
            )
            if pod.metadata.uid != self.pod_uid:
                raise RuntimeError(
                    "Pod identity changed; refusing stale worker taint writes"
                )
            lane = (
                (pod.metadata.labels or {}).get(self.label) or None
                if self.label
                else None
            )
            if record is None:
                taints = model_taints._resolve_initial_model_taints(self.initial) or []
            else:
                if (
                    not isinstance(record, dict)
                    or record.get("version") != 1
                    or not isinstance(record.get("pod_uid"), str)
                    or (
                        record.get("observed_lane") is not None
                        and not isinstance(record["observed_lane"], str)
                    )
                ):
                    raise ValueError(
                        f"Invalid persisted taint state for {self.pod_name}"
                    )
                taints = model_taints._validate_taints(record.get("taints"))
            desired = taints
            if requested is not None:
                desired = requested
            elif self.label and (
                (record is None and lane is not None)
                or (
                    record is not None
                    and record["pod_uid"] == pod.metadata.uid
                    and record.get("observed_lane") != lane
                )
            ):
                desired = [t for t in taints if not t.startswith("lane/")]
                if lane is not None:
                    desired.append("lane/" + lane)
                desired = sorted(set(desired))
            updated = {
                "version": 1,
                "taints": desired,
                "pod_uid": pod.metadata.uid,
                "observed_lane": lane,
            }
            if updated == record or self.etcd.write(self.key, revision, updated):
                return desired
        raise RuntimeError(
            "Persisted model taints changed repeatedly; retry the operation"
        )


class ModelTaintSync:
    """Serialize local POST and reconciliation; retry failed runtime updates."""

    def __init__(self, store, endpoint, readiness_gate: asyncio.Event) -> None:
        self.store = store
        self.endpoint = endpoint
        self.readiness_gate = readiness_gate
        self.lock = asyncio.Lock()
        self.applied: list[str] | None = None
        self.task: asyncio.Task | None = None
        self.closed = False

    def start(self) -> None:
        self.task = asyncio.create_task(self._run(), name="model-taint-sync")

    async def _io(self, operation, *args):
        # Cancellation must not release the lock while a CAS thread is still
        # retrying an older write. Calls have bounded network timeouts.
        task = asyncio.create_task(asyncio.to_thread(operation, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(Exception):
                await task
            raise

    async def apply(self, taints: list[str]) -> None:
        async with self.lock:
            if self.closed or not self.readiness_gate.is_set():
                raise RuntimeError("Model is not registered yet; retry after readiness")
            # Persist first. Failure never reports a successful volatile switch.
            desired = await self._io(self.store.reconcile, taints)
            await model_taints.update_model_taints(self.endpoint, set(desired))
            self.applied = desired

    async def reconcile_once(self) -> None:
        async with self.lock:
            desired = await self._io(self.store.reconcile)
            if desired != self.applied:
                await model_taints.update_model_taints(self.endpoint, set(desired))
                self.applied = desired
                logger.info("Reconciled persisted model routing taints: %s", desired)

    async def _run(self) -> None:
        await self.readiness_gate.wait()
        while True:
            try:
                await self.reconcile_once()
            except Exception:
                logger.exception("Model taint reconciliation failed; retrying")
            await asyncio.sleep(_POLL_SECONDS)

    async def close(self) -> None:
        self.closed = True
        try:
            if self.task is not None:
                self.task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.task
        finally:
            # Finish any already-running POST before closing its API client;
            # waiting POSTs recheck closed under the same lock and fail.
            async with self.lock:
                await asyncio.to_thread(self.store.close)
