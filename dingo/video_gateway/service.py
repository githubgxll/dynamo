# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Application service joining HTTP input, persistent state and dispatch."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace as replace_artifact
from pathlib import Path

from dingo.video_gateway.adapters.base import UploadedArtifact, VideoBackendAdapter
from dingo.video_gateway.artifact_store import FileArtifactStore
from dingo.video_gateway.config import GatewayConfig, PoolConfig
from dingo.video_gateway.dispatcher import VideoDispatcher
from dingo.video_gateway.errors import GatewayError, StoreConflict
from dingo.video_gateway.file_io import run_file_io
from dingo.video_gateway.ids import new_video_id
from dingo.video_gateway.memory_budget import task_memory_bytes
from dingo.video_gateway.models import StoredTask, TaskStatus, VideoTask, now_ms
from dingo.video_gateway.performance_cache import PerformanceCache
from dingo.video_gateway.task_store import TaskStore


@dataclass(frozen=True, slots=True)
class Submission:
    stored: StoredTask
    created: bool


class VideoGatewayService:
    def __init__(
        self,
        config: GatewayConfig,
        store: TaskStore,
        artifacts: FileArtifactStore,
        dispatcher: VideoDispatcher,
        adapters: Mapping[str, VideoBackendAdapter],
    ) -> None:
        self.config = config
        self.store = store
        self.artifacts = artifacts
        self.dispatcher = dispatcher
        self.telemetry = dispatcher.telemetry
        self.performance_cache = (
            PerformanceCache(config.performance_cache)
            if config.performance_cache.enabled
            else None
        )
        self.telemetry.performance_cache = self.performance_cache
        self.adapters = adapters
        self.upstream_models: list[dict] = []

    def resolve_pool(self, model: str) -> PoolConfig:
        pool = self.config.pool_for_model(model)
        if pool is None:
            raise GatewayError(
                404,
                "model_not_found",
                f"video model {model!r} is not configured",
                "model",
            )
        return pool

    async def ensure_submission_capacity(self, required_bytes: int) -> None:
        watermarks = self.config.artifact_store
        capacity = await self.artifacts.capacity()
        remaining = capacity.free_bytes - required_bytes
        if remaining < watermarks.hard_min_free_bytes or (
            watermarks.soft_min_free_bytes > 0
            and remaining < watermarks.soft_min_free_bytes
        ):
            await self.dispatcher.sweep_now()
            capacity = await self.artifacts.capacity()
            remaining = capacity.free_bytes - required_bytes
        if remaining < watermarks.hard_min_free_bytes:
            raise GatewayError(
                507,
                "insufficient_artifact_storage",
                "video artifact storage has insufficient free capacity",
                error_type="server_error",
            )

    def resolve_request_model(self, fields: Mapping[str, list[str]]) -> str:
        values = fields.get("model", [])
        if len(values) > 1:
            raise GatewayError(
                400, "duplicate_field", "model may appear only once", "model"
            )
        if values and values[0].strip():
            return values[0].strip()
        if self.config.http.default_model is not None:
            return self.config.http.default_model
        if len(self.config.pools_by_model) == 1:
            return next(iter(self.config.pools_by_model))
        raise GatewayError(
            400,
            "missing_required_field",
            "model is required when multiple video models are configured",
            "model",
        )

    async def submit(
        self,
        *,
        fields: Mapping[str, list[str]],
        uploads: Sequence[UploadedArtifact],
        upload_root: Path,
        delivery_mode: str,
        idempotency_key: str | None,
        principal: str = "validation",
        pipeline_parent: StoredTask | None = None,
        pipeline_phase: str | None = None,
        prepared_request: Mapping | None = None,
        request_operation: str | None = None,
        public_model_alias: str | None = None,
        regeneration_caption: str | None = None,
        regeneration_generate_sound: bool | None = None,
        regeneration_source_duration_s: int | None = None,
        regeneration_from_source_task: bool = False,
        allow_ref2va_adaptive: bool = False,
        aigc_watermark: bool = False,
        watermark_config: Mapping[str, object] | None = None,
    ) -> Submission:
        if request_operation == "regenerate" and not fields.get("model", [""])[0].strip():
            raise GatewayError(400, "missing_required_field", "model is required", "model")
        model = self.resolve_request_model(fields)
        pool = self.resolve_pool(model)
        if request_operation == "regenerate":
            unsupported = set(fields) - {"model", "resolution"}
            if unsupported:
                name = min(unsupported)
                raise GatewayError(400, "unsupported_parameter",
                                   f"regeneration does not accept parameter {name!r}", name)
            target = self.config.upscale_routes.get(model)
            if target is None:
                raise GatewayError(400, "regeneration_not_supported",
                                   "model has no configured regeneration route", "model")
            pool = self.config.pools_by_id[target]
            if len(uploads) != 1 or uploads[0].field_name != "base_video":
                raise GatewayError(400, "invalid_source_video", "upload exactly one base_video MP4", "base_video")
            # The shared SR adapter and internal pipeline retain their existing contract.
            fields = {**fields, "operation": ["sr_only"]}
            uploads = [replace_artifact(uploads[0], field_name="input_references")]
        elif request_operation == "generate":
            if pool.adapter.name in {"seedvr2", "h3_ic"} or set(fields.get("operation", [])) & {"sr_only", "regenerate_ic"}:
                raise GatewayError(400, "unsupported_operation",
                                   "video regeneration uses POST /v1/videos/regenerate", "model")
        elif request_operation is not None:
            raise ValueError("unknown submission operation")
        if idempotency_key is not None:
            if not idempotency_key or len(idempotency_key.encode()) > 256:
                await self.artifacts.discard(upload_root)
                raise GatewayError(
                    400,
                    "invalid_idempotency_key",
                    "Idempotency-Key must be between 1 and 256 bytes",
                )
            idempotency_hash = hashlib.sha256(idempotency_key.encode()).hexdigest()
        else:
            idempotency_hash = None
        principal_hash = hashlib.sha256(principal.encode()).hexdigest()

        adapter = self.adapters[pool.pool_id]
        normalized_fields = {key: list(values) for key, values in fields.items()}
        normalized_fields["model"] = [model]
        try:
            if prepared_request is not None:
                if pipeline_parent is None or pipeline_phase not in ("base", "sr"):
                    raise ValueError("prepared input requires internal pipeline admission")
                normalized = dict(prepared_request)
            else:
                normalize_kwargs: dict[str, object] = {}
                if request_operation == "regenerate":
                    normalize_kwargs["independent_upload"] = True
                    if regeneration_generate_sound is not None:
                        normalize_kwargs["generate_sound"] = regeneration_generate_sound
                    if pool.adapter.name == "h3_ic":
                        if regeneration_caption is not None:
                            normalize_kwargs["caption"] = regeneration_caption
                        if regeneration_from_source_task:
                            normalize_kwargs["allow_silent_source"] = True
                            normalize_kwargs["allow_adaptive_canvas"] = True
                elif allow_ref2va_adaptive and pool.adapter.name == "minimax_h3":
                    normalize_kwargs["allow_ref2va_adaptive"] = True
                normalized = await run_file_io(
                    adapter.normalize_request, normalized_fields, uploads, model,
                    **normalize_kwargs,
                )
            if public_model_alias is not None:
                normalized["_public_model_alias"] = public_model_alias
            if regeneration_source_duration_s is not None:
                normalized["_v2_nominal_duration_s"] = int(regeneration_source_duration_s)
            if aigc_watermark:
                normalized["aigc_watermark"] = True
                if watermark_config is not None:
                    normalized["_watermark_config"] = dict(watermark_config)
            if pipeline_parent is not None:
                normalized["_pipeline_child"] = {
                    "parent_id": pipeline_parent.task.id, "phase": pipeline_phase}
            if pool.pipeline is not None and pipeline_parent is None and (not pool.unified_pipeline or "super_resolution" in normalized):
                normalized["_pipeline"] = {
                    "version": 1, "phase": "base", "children": {},
                    **pool.pipeline,
                    "base_revision": self.config.pools_by_id[pool.pipeline["base_pool"]].configuration_revision,
                    "sr_revision": self.config.pools_by_id[pool.pipeline["sr_pool"]].configuration_revision,
                }
        except Exception:
            await self.artifacts.discard(upload_root)
            raise

        metadata = {
            int(item["ordinal"]): item
            for item in normalized.get("reference_metadata", [])
        }
        manifest = []
        for upload in uploads:
            entry = upload.manifest_entry(relative_to=upload_root)
            entry.update(metadata.get(upload.ordinal, {}))
            manifest.append(entry)
        encoded_reference_bytes = adapter.estimate_encoded_reference_bytes(manifest)
        encoded_reference_limit = min(
            self.config.media.max_encoded_reference_bytes,
            adapter.max_encoded_reference_bytes,
        )
        if not normalized.get("shared_inputs") and encoded_reference_bytes > encoded_reference_limit:
            await self.artifacts.discard(upload_root)
            raise GatewayError(
                413,
                "encoded_references_too_large",
                "encoded Worker reference payload exceeds the configured limit",
                "input_references",
            )
        if not normalized.get("shared_inputs"):
            self.dispatcher.record_legacy_input(encoded_reference_bytes)
        estimated_payload_bytes = task_memory_bytes(
            self.config.media, normalized,
            encoded_reference_bytes=encoded_reference_bytes,
        )
        digest_request = dict(normalized)
        # Internal input transport and server-side watermark rendering parameters
        # must not perturb the client's request digest; keep the boolean
        # aigc_watermark flag so watermarked vs unwatermarked stay distinct.
        digest_request.pop("shared_inputs", None)
        digest_request.pop("_watermark_config", None)
        digest_request.pop("_v2_nominal_duration_s", None)
        # Match legacy unseeded requests whose Gateway generated a seed before
        # persistence; that random seed was never part of the request digest.
        if digest_request.pop("seed_generated", False):
            digest_request.pop("seed", None)
        digest_request.pop("seed_source", None)
        digest_payload = {
            "model": model,
            "pool_id": pool.pool_id,
            "configuration_revision": pool.request_configuration_revision(normalized),
            "normalized_request": digest_request,
            "references": [
                {
                    "ordinal": entry["ordinal"],
                    "bytes": entry["bytes"],
                    "sha256": entry["sha256"],
                    "content_type": entry["content_type"],
                }
                for entry in manifest
            ],
            "compatibility_version": pool.adapter.compatibility_version,
            "gateway_protocol_version": 1,
        }
        request_digest = (
            "sha256:"
            + hashlib.sha256(
                json.dumps(
                    digest_payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
            ).hexdigest()
        )

        try:
            if idempotency_hash is not None:
                existing = await self.store.get_idempotent(
                    principal_hash, idempotency_hash
                )
                if existing is not None:
                    if existing.task.request_digest != request_digest:
                        raise GatewayError(
                            409,
                            "idempotency_conflict",
                            "Idempotency-Key was already used with another request",
                        )
                    await self.artifacts.discard(upload_root)
                    return Submission(stored=existing, created=False)
            if "super_resolution" in normalized and not self.dispatcher.has_sr_admission_workers(
                pool.pool_id, normalized
            ):
                raise GatewayError(
                    503,
                    "super_resolution_unavailable",
                    "no compatible super-resolution Worker can accept queued requests",
                    "size",
                    error_type="service_unavailable_error",
                )
            if (
                not pool.scheduling.accept_without_workers
                and not self.dispatcher.has_admission_workers(pool.pool_id)
            ):
                raise GatewayError(
                    503,
                    "no_worker_available",
                    f"no Worker is registered for model {model!r}",
                    "model",
                    error_type="service_unavailable_error",
                )
            if (
                await self.store.queue_depth(pool.pool_id)
                >= pool.scheduling.queue_limit
            ):
                self.telemetry.record_submission(
                    pool.pool_id, "queue_full", delivery_mode
                )
                raise GatewayError(429, "queue_full", "video queue is full")
        except Exception:
            # discard is idempotent and performs its existence check off-loop.
            await self.artifacts.discard(upload_root)
            raise

        task_root: Path | None = None
        try:
            if request_operation == "regenerate":
                original = uploads[0]
                prepared, normalized = await run_file_io(
                    adapter.prepare_upscale_source, original, normalized,
                    max_bytes=min(self.config.media.max_single_file_bytes,
                                  self.config.media.max_total_file_bytes),
                )
                entry = prepared.manifest_entry(relative_to=upload_root)
                entry.update(normalized["reference_metadata"][0])
                manifest = [entry]
            # Resolve defaults only for a new H3 task, after the client digest and
            # replay check. Persist once; dispatch/recovery never resample seeds.
            if pool.adapter.name == "minimax_h3":
                if normalized.get("seed") is not None:
                    normalized["seed_source"] = (
                        "default_random" if normalized.get("seed_generated") else "request"
                    )
                elif self.config.seed_defaults is not None:
                    defaults = self.config.seed_defaults
                    random_seed = defaults.strategy == "random"
                    normalized.update(
                        seed=secrets.randbits(32) if random_seed else defaults.value,
                        seed_generated=random_seed,
                        seed_source="default_random" if random_seed else "default_fixed",
                    )
            task_id = new_video_id()
            created_at = now_ms()
            expires_at_ms = created_at + int(self.config.lifecycle.queue_ttl_s * 1000)
            task_root = await self.artifacts.commit_upload(
                upload_root,
                self.config.deployment_id,
                pool.pool_id,
                task_id,
                artifact_manifest={
                    "schema_version": 1,
                    "task_id": task_id,
                    "deployment_id": self.config.deployment_id,
                    "pool_id": pool.pool_id,
                    "created_at_ms": created_at,
                    "expires_at_ms": expires_at_ms,
                },
            )
            request_path = task_root / "request.json"
            manifest_path = task_root / "input-manifest.json"
            await self.artifacts.write_json(request_path, normalized)
            await self.artifacts.write_json(manifest_path, manifest)
            task = VideoTask(
                schema_version=1,
                id=task_id,
                deployment_id=self.config.deployment_id,
                pool_id=pool.pool_id,
                model=model,
                backend_model=pool.backend_model,
                backend_target=pool.backend_target,
                configuration_revision=pool.request_configuration_revision(normalized),
                delivery_mode=delivery_mode,
                status=TaskStatus.QUEUED,
                request_digest=request_digest,
                request_path=str(request_path),
                input_manifest_path=str(manifest_path),
                created_at_ms=created_at,
                queued_at_ms=created_at,
                expires_at_ms=expires_at_ms,
                principal_hash=principal_hash,
                idempotency_hash=idempotency_hash,
                estimated_payload_bytes=estimated_payload_bytes,
                normalized_request=normalized,
            )
            if pool.unified_pipeline and "_pipeline" in normalized:
                from dataclasses import replace
                from dingo.video_gateway.unified_pipeline import admit_base
                task = replace(task, status=TaskStatus.IN_PROGRESS, started_at_ms=created_at,
                    queue_wait_s=0.0, deadline_at_ms=created_at+int(pool.scheduling.execution_timeout_s*1000))
                stored, created = await admit_base(self, task, pool)
            else:
                stored, created = await self.store.create_task(
                    task,
                    principal_hash=principal_hash,
                    idempotency_hash=idempotency_hash,
                    queue_limit=pool.scheduling.queue_limit,
                    **({"pipeline_parent": pipeline_parent} if pipeline_parent is not None else {}),
                )
        except Exception as exc:
            if (pipeline_parent is not None or pool.unified_pipeline) and task_root is not None:
                # A timed-out etcd transaction may have committed child+parent.
                # Preserve files if even the read-back is unavailable.
                existing = (await self.store.get_task(task_id)
                            if pool.unified_pipeline else None)
                if existing is None and idempotency_hash is not None:
                    existing = await self.store.get_idempotent(principal_hash, idempotency_hash)
                if existing is not None and existing.task.id == task_id:
                    self.dispatcher.notify(pool.pool_id)
                    return Submission(stored=existing, created=False)
                if not isinstance(exc, (StoreConflict, GatewayError)):
                    # An earlier timed-out write can still arrive after this
                    # read. Orphan GC, not this request, owns its file cleanup.
                    raise
            await self.artifacts.discard(task_root or upload_root)
            raise
        if not created and task_root is not None:
            await self.artifacts.discard(task_root)
        else:
            self.dispatcher.notify(pool.pool_id)
        if pipeline_parent is None:
            self.telemetry.record_submission(
                pool.pool_id,
                "created" if created else "idempotent_replay",
                delivery_mode,
            )
        self.telemetry.audit_task(
            "submitted" if created else "idempotent_replay",
            stored.task,
            gateway_generation=self.dispatcher.generation,
            revision=stored.revision,
        )
        return Submission(stored=stored, created=created)

    async def expire(self, stored: StoredTask) -> StoredTask:
        for _ in range(8):
            if stored.task.status not in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
                TaskStatus.EXPIRED,
            }:
                return await self.dispatcher.cancel(stored.task.id)
            try:
                return await self.dispatcher.expire_terminal(stored)
            except StoreConflict:
                latest = await self.store.get_task(stored.task.id)
                if latest is None:
                    raise KeyError(stored.task.id) from None
                stored = latest
        raise StoreConflict("delete lost repeated task state races")
