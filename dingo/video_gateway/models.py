# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent task and lease records for asynchronous video generation."""

from __future__ import annotations

import time
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from dingo.common.video_sr_timings import SR_TIMINGS_KEY, normalize_sr_timings
from dingo.common.video_timing_schemas import (
    MODEL_EXECUTION_KEY,
    normalize_model_execution,
)


def input_usage(request: Mapping[str, Any]) -> dict[str, Any]:
    """Uploaded reference usage, independent of generation attempts and output."""
    metadata = request.get("reference_metadata")
    references = metadata if isinstance(metadata, list) else []
    kinds = request.get("reference_kinds")
    if not isinstance(kinds, list):
        kinds = [r.get("kind") if isinstance(r, Mapping) else None for r in references] if isinstance(metadata, list) else None
    if kinds is None or any(k not in ("image", "video", "audio") for k in kinds):
        return {"image_count": None, "video_duration_seconds": None}
    videos = [r for r in references if isinstance(r, Mapping) and r.get("kind") == "video"]
    durations = [r.get("duration_s") for r in videos]
    seconds = None
    if not kinds.count("video") and not videos:
        seconds = 0.0
    elif len(videos) == kinds.count("video"):
        try:
            if all(type(v) in (int, float) and v >= 0 and math.isfinite(v) for v in durations):
                total = math.fsum(durations)
                if math.isfinite(total):
                    seconds = total
        except (OverflowError, ValueError):
            pass
    return {"image_count": kinds.count("image"), "video_duration_seconds": seconds}


def now_ms() -> int:
    return int(time.time() * 1000)


class TaskStatus(str, Enum):
    QUEUED = "queued"
    DISPATCHING = "dispatching"
    IN_PROGRESS = "in_progress"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


TERMINAL_STATUSES = {
    TaskStatus.COMPLETED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.EXPIRED,
}
ACTIVE_STATUSES = {
    TaskStatus.DISPATCHING,
    TaskStatus.IN_PROGRESS,
    TaskStatus.FINALIZING,
}
ALLOWED_TRANSITIONS = {
    TaskStatus.QUEUED: {
        TaskStatus.DISPATCHING,
        TaskStatus.CANCELLED,
        TaskStatus.FAILED,
    },
    TaskStatus.DISPATCHING: {
        TaskStatus.IN_PROGRESS,
        TaskStatus.CANCELLED,
        TaskStatus.FAILED,
    },
    TaskStatus.IN_PROGRESS: {
        TaskStatus.FINALIZING,
        TaskStatus.CANCELLED,
        TaskStatus.FAILED,
    },
    TaskStatus.FINALIZING: {
        TaskStatus.COMPLETED,
        TaskStatus.CANCELLED,
        TaskStatus.FAILED,
    },
    TaskStatus.COMPLETED: {TaskStatus.FAILED, TaskStatus.EXPIRED},
    TaskStatus.FAILED: {TaskStatus.EXPIRED},
    TaskStatus.CANCELLED: {TaskStatus.EXPIRED},
    TaskStatus.EXPIRED: set(),
}


@dataclass(slots=True)
class TaskError:
    code: str
    message: str
    retryable: bool = False


@dataclass(slots=True)
class VideoTask:
    schema_version: int
    id: str
    deployment_id: str
    pool_id: str
    model: str
    backend_model: str
    backend_target: str
    configuration_revision: str
    delivery_mode: str
    status: TaskStatus
    request_digest: str
    request_path: str
    input_manifest_path: str
    created_at_ms: int
    queued_at_ms: int
    expires_at_ms: int
    created_seq: int = 0
    principal_hash: str | None = None
    idempotency_hash: str | None = None
    attempt: int = 0
    worker_instance_id: int | str | None = None
    worker_key: str | None = None
    worker_lease_id: int | None = None
    owner_generation: str | None = None
    execution_token: str | None = None
    assigned_at_ms: int | None = None
    started_at_ms: int | None = None
    deadline_at_ms: int | None = None
    cancel_requested_at_ms: int | None = None
    completed_at_ms: int | None = None
    expired_at_ms: int | None = None
    artifact_deleted_at_ms: int | None = None
    result_path: str | None = None
    result_bytes: int | None = None
    result_sha256: str | None = None
    inference_time_s: float | None = None
    finalize_time_s: float | None = None
    queue_wait_s: float | None = None
    stage_durations: dict[str, float] | None = None
    error: TaskError | None = None
    internal_error: dict[str, Any] | None = None
    estimated_payload_bytes: int = 0
    normalized_request: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> VideoTask:
        data = dict(value)
        data["status"] = TaskStatus(data["status"])
        error = data.get("error")
        if isinstance(error, Mapping):
            data["error"] = TaskError(**error)
        return cls(**data)

    def result_fps(self) -> float | None:
        media = self.normalized_request.get("_result_media") or {}
        fps = media.get("fps")
        if fps is not None:
            return fps
        # H3 always encodes at 24 FPS, including when the Worker only reports frames.
        return 24 if self.normalized_request.get("fps") == 24 else None

    def result_duration_s(self) -> float | None:
        media = self.normalized_request.get("_result_media") or {}
        duration = media.get("duration_s", media.get("video_duration_s"))
        if duration is not None:
            return duration
        # H3 Worker metadata can provide an encoded frame count when strict
        # media validation was skipped. H3 encodes at a fixed 24 FPS.
        frames = media.get("frames")
        fps = media.get("fps", self.normalized_request.get("fps"))
        if type(frames) is int and frames > 0 and fps == 24:
            return frames / 24
        return None

    def public_dict(self) -> dict[str, Any]:
        public_status = self.status
        if public_status in {TaskStatus.DISPATCHING, TaskStatus.FINALIZING}:
            public_status = TaskStatus.IN_PROGRESS
        result: dict[str, Any] = {
            "id": self.id,
            "object": "video",
            "model": self.model,
            "task": self.normalized_request.get("task"),
            "input_usage": input_usage(self.normalized_request),
            "status": public_status.value,
            "progress": 100 if self.status == TaskStatus.COMPLETED else 0,
            "created_at": self.created_at_ms // 1000,
            "expires_at": self.expires_at_ms // 1000,
        }
        if self.normalized_request.get("operation") in {"sr_only", "regenerate_ic"}:
            result["operation"] = self.normalized_request["operation"]
        pipeline = self.normalized_request.get("_pipeline")
        if pipeline is not None:
            result["pipeline_stage"] = (
                "completed" if self.status == TaskStatus.COMPLETED else pipeline["phase"])
        if self.cancel_requested_at_ms is not None:
            result["cancel_requested"] = True
            result["cancel_requested_at"] = self.cancel_requested_at_ms // 1000
        width = self.normalized_request.get("width")
        height = self.normalized_request.get("height")
        if width is not None and height is not None:
            result["size"] = f"{width}x{height}"
        if width is not None and height is not None:
            from dingo.video_gateway.adapters.h3_resolution import classify_resolution

            resolution = classify_resolution(
                width, height,
                super_resolution=(
                    "super_resolution" in self.normalized_request
                    or self.normalized_request.get("operation") == "sr_only"
                ),
            )
            if resolution is None:
                resolution = self.normalized_request.get("adaptive_resolution")
            if resolution is not None:
                result["resolution"] = resolution
            if self.normalized_request.get("aspect_ratio") is not None:
                result["ratio"] = self.normalized_request["aspect_ratio"]
        if self.normalized_request.get("seconds") is not None:
            result["seconds"] = self.normalized_request["seconds"]
        if self.normalized_request.get("num_frames") is not None:
            result["num_frames"] = self.normalized_request["num_frames"]
        if self.normalized_request.get("fps") is not None:
            result["fps"] = self.normalized_request["fps"]
        if self.normalized_request.get("seed") is not None:
            # Preserve legacy tasks without inventing missing provenance.
            result["seed"] = self.normalized_request["seed"]
            result["seed_generated"] = bool(
                self.normalized_request.get("seed_generated", False)
            )
            if self.normalized_request.get("seed_source") is not None:
                result["seed_source"] = self.normalized_request["seed_source"]
        if self.completed_at_ms is not None:
            result["completed_at"] = self.completed_at_ms // 1000
        if self.status == TaskStatus.COMPLETED:
            result.update(
                {
                    "media_type": "video/mp4",
                    "file_name": f"{self.id}.mp4",
                    "bytes": self.result_bytes,
                    "sha256": self.result_sha256,
                }
            )
            # Keep additive result metadata inside the existing request map so
            # an older Gateway in a rolling deployment can still deserialize
            # the task and simply ignore fields it does not understand.
            media = dict(self.normalized_request.get("_result_media") or {})
            actual_frames = media.get("frames")
            actual_fps = media.get("fps")
            if actual_frames is not None:
                result["requested_num_frames"] = self.normalized_request.get(
                    "num_frames"
                )
                result["num_frames"] = actual_frames
            if actual_fps is not None:
                result["fps"] = actual_fps
            if "seconds" in result:
                result["requested_seconds"] = result["seconds"]
            duration = self.result_duration_s()
            if duration is not None:
                result["duration_s"] = duration
            if media.get("video_duration_s") is not None:
                result["video_duration_s"] = media["video_duration_s"]
            if media.get("audio_duration_s") is not None:
                result["audio_duration_s"] = media["audio_duration_s"]
        durations = dict(self.stage_durations or {})
        worker_queue_wait_s = durations.get("worker_queue_wait")
        if any(
            value is not None
            for value in (
                self.queue_wait_s,
                worker_queue_wait_s,
                self.inference_time_s,
                self.finalize_time_s,
            )
        ):
            result["metrics"] = {
                "queue_wait_s": self.queue_wait_s,
                "worker_queue_wait_s": worker_queue_wait_s,
                "inference_time_s": self.inference_time_s,
                "finalize_time_s": self.finalize_time_s,
            }
        if self.completed_at_ms is not None:
            # vLLM-Omni defines inference_time_s as end-to-end server time,
            # including time spent queued. Keep Worker execution time in metrics
            # while exposing the native-compatible task total here.
            result["inference_time_s"] = max(
                0.0, (self.completed_at_ms - self.created_at_ms) / 1000.0
            )
        model_execution = normalize_model_execution(
            self.normalized_request.get(MODEL_EXECUTION_KEY)
        )
        if model_execution is not None:
            result.setdefault("metrics", {})["model_execution"] = model_execution
        sr_timings = normalize_sr_timings(self.normalized_request.get(SR_TIMINGS_KEY))
        if sr_timings is not None:
            result.setdefault("metrics", {})["super_resolution"] = sr_timings
        if self.normalized_request.get("_pipeline_metrics") is not None:
            result.setdefault("metrics", {})["pipeline"] = self.normalized_request["_pipeline_metrics"]
        if self.error is not None:
            result["error"] = asdict(self.error)
        return result

    def diagnostics_dict(self) -> dict[str, Any]:
        """Public task fields plus bounded persisted diagnostics for this attempt."""
        result = self.public_dict()
        result["diagnostics"] = {
            "schema_version": 1,
            "internal_status": self.status.value,
            "attempt": self.attempt,
            "pool_id": self.pool_id,
            "worker_instance_id": self.worker_instance_id,
            "scope": "current_attempt",
            "stage_durations": dict(self.stage_durations or {}),
        }
        return result


@dataclass(slots=True)
class StoredTask:
    task: VideoTask
    revision: int


@dataclass(slots=True)
class WorkerLease:
    pool_id: str
    worker_key: str
    worker_instance_id: int | str
    backend_target: str
    task_id: str
    owner_generation: str
    state: str
    heartbeat_at_ms: int
    execution_token: str | None = None
    owner_expires_at_ms: int | None = None
    reuse_after_ms: int | None = None
    etcd_lease_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WorkerLease:
        return cls(**dict(value))
