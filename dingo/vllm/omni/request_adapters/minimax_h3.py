# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 FL2VA and Ref2VA request compatibility adapter.

The adapter is loaded only when explicitly selected by the Omni worker. It
translates validation-era string envelopes into the native vLLM-Omni
``multi_modal_data`` contract without patching global classes.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import threading
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_FL2VA_KEYFRAME_COUNT = 2
_FL2VA_KEYFRAME_ENVELOPE_TYPE = "fl2va_keyframes_v1"
_REF2VA_MIXED_ENVELOPE_TYPE = "ref2va_mixed_v1"
_MAX_VIDEO_BYTES = 50 * 1024 * 1024
_MAX_AUDIO_BYTES = 15 * 1024 * 1024
_MEDIA_DATA_URLS = {
    "data:video/mp4;base64,": ("video", ".mp4", _MAX_VIDEO_BYTES),
    "data:video/quicktime;base64,": ("video", ".mov", _MAX_VIDEO_BYTES),
    "data:audio/wav;base64,": ("audio", ".wav", _MAX_AUDIO_BYTES),
}
# vLLM-Omni abort can return before its diffusion subprocess has finished
# opening Ref2VA paths. Keep cancelled-request inputs briefly so a detached
# task cannot unlink them underneath that late preprocessing work.
_CANCELLED_CLEANUP_GRACE_S = 30.0
_ASPECT_RATIOS = {
    "21:9": 21.0 / 9.0,
    "16:9": 16.0 / 9.0,
    "4:3": 4.0 / 3.0,
    "1:1": 1.0,
    "3:4": 3.0 / 4.0,
    "9:16": 9.0 / 16.0,
}
@dataclasses.dataclass(frozen=True)
class _StoredMedia:
    kind: str
    path: str
    bytes: int
    sha256: str


@dataclasses.dataclass(frozen=True)
class _MixedReference:
    images: tuple[Any, ...]
    videos: tuple[_StoredMedia, ...]
    audios: tuple[_StoredMedia, ...]


@dataclasses.dataclass(frozen=True)
class _KeyframeReference:
    images: tuple[Any, ...]
    frame_indices: tuple[int, ...]


class _MediaCapacity:
    """Bound bytes owned by all live request scopes in one Worker process."""

    def __init__(self, limit: int, initial_bytes: int = 0):
        self.limit = limit
        self._used = initial_bytes
        self._lock = threading.Lock()

    def reserve(self, amount: int) -> None:
        with self._lock:
            if self._used > self.limit - amount:
                raise ValueError(
                    "Ref2VA media cache capacity exceeded: "
                    f"current={self._used}, requested={amount}, limit={self.limit}"
                )
            self._used += amount

    def release(self, amount: int) -> None:
        with self._lock:
            self._used = max(0, self._used - amount)


def _managed_media_size(root: Path) -> int:
    """Count regular files without following links below the managed root."""
    if not root.is_dir() or root.is_symlink():
        return 0
    total = 0
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = [
            name for name in directories if not (current_path / name).is_symlink()
        ]
        for name in files:
            try:
                metadata = (current_path / name).lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(metadata.st_mode):
                total += metadata.st_size
    return total


@dataclasses.dataclass
class _RequestMediaScope:
    """Own Ref2VA files for exactly one request."""

    request_id: str
    requests_root: Path
    capacity: _MediaCapacity
    root: Path | None = None
    owned_bytes: int = 0
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def _media_dir_locked(self, kind: str) -> Path:
        if kind not in {"video", "audio"}:
            raise ValueError(f"unsupported Ref2VA media kind: {kind}")
        if self.root is None:
            self.requests_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.requests_root.chmod(0o700)
            request_hash = hashlib.sha256(self.request_id.encode()).hexdigest()[:16]
            self.root = Path(
                tempfile.mkdtemp(prefix=f"{request_hash}-", dir=self.requests_root)
            )
            self.root.chmod(0o700)
        directory = self.root / kind
        directory.mkdir(mode=0o700, exist_ok=True)
        directory.chmod(0o700)
        return directory

    def persist(self, payload: bytes, kind: str, suffix: str) -> _StoredMedia:
        digest = hashlib.sha256(payload).hexdigest()
        with self.lock:
            media_dir = self._media_dir_locked(kind)
            path = media_dir / f"{digest}{suffix}"
            if path.exists() or path.is_symlink():
                existing = path.lstat()
                if not stat.S_ISREG(existing.st_mode) or existing.st_size != len(
                    payload
                ):
                    raise ValueError(f"Ref2VA request media entry is invalid: {path}")
                path.chmod(0o600)
                return _StoredMedia(kind, str(path), len(payload), digest)

            self.capacity.reserve(len(payload))
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=media_dir,
                    prefix=f".{digest}.",
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    temporary = Path(stream.name)
                    stream.write(payload)
                temporary.chmod(0o600)
                os.replace(temporary, path)
                self.owned_bytes += len(payload)
            except Exception:
                self.capacity.release(len(payload))
                raise
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            return _StoredMedia(kind, str(path), len(payload), digest)

    def cleanup(self) -> None:
        with self.lock:
            root = self.root
            if root is None:
                return
            requests_root = self.requests_root.resolve()
            if root.is_symlink() or root.parent.resolve() != requests_root:
                raise RuntimeError(f"unsafe Ref2VA request media root: {root}")
            shutil.rmtree(root)
            released = self.owned_bytes
            self.root = None
            self.owned_bytes = 0
            self.capacity.release(released)


def _nearest_aspect_ratio(width: int, height: int) -> str:
    requested = float(width) / float(height)
    name, supported = min(
        _ASPECT_RATIOS.items(), key=lambda item: abs(requested - item[1])
    )
    relative_error = abs(requested - supported) / supported
    if relative_error > 0.05:
        raise ValueError(
            "MiniMax-H3 requested size does not match a supported aspect ratio: "
            f"size={width}x{height}, ratio={requested:.6f}, nearest={name} "
            f"({supported:.6f}), relative_error={relative_error:.2%}"
        )
    return name


def _decode_data_url(reference: str, prefix: str, limit: int, label: str) -> bytes:
    encoded = reference[len(prefix) :]
    max_encoded_bytes = ((limit + 2) // 3) * 4
    if not encoded or len(encoded) > max_encoded_bytes:
        raise ValueError(f"{label} reference is empty or exceeds the validation limit")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise ValueError(f"{label} reference has invalid base64 data") from exc
    if len(payload) > limit:
        raise ValueError(f"{label} reference exceeds the validation limit")
    return payload


def _persist_data_url(
    reference: str,
    *,
    prefix: str,
    limit: int,
    scope: _RequestMediaScope,
    kind: str,
    suffix: str,
) -> _StoredMedia:
    label = f"Ref2VA {suffix.removeprefix('.').upper()}"
    payload = _decode_data_url(reference, prefix, limit, label)
    if kind == "video" and b"ftyp" not in payload[:64]:
        raise ValueError("Ref2VA video reference is not an ISO BMFF file")
    if suffix == ".wav" and (
        len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE"
    ):
        raise ValueError("Ref2VA audio reference is not a WAV file")
    return scope.persist(payload, kind, suffix)


def _media_data_url_spec(reference: str) -> tuple[str, str, int, str] | None:
    for prefix, (kind, suffix, limit) in _MEDIA_DATA_URLS.items():
        if reference.startswith(prefix):
            return kind, suffix, limit, prefix
    return None


_TASK_TO_WORKFLOW = {
    "t2va": "fl2va",
    "fl2va": "fl2va",
    "ref2va": "ref2va",
}
_UNSET = object()


def _infer_envelope_workflow(req: Any) -> str | None:
    reference = getattr(req, "input_reference", None)
    if not isinstance(reference, str):
        return None
    stripped = reference.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    envelope_type = parsed.get("type")
    if envelope_type == _FL2VA_KEYFRAME_ENVELOPE_TYPE:
        return "fl2va"
    if envelope_type == _REF2VA_MIXED_ENVELOPE_TYPE:
        return "ref2va"
    return None


class MiniMaxH3RequestAdapter:
    """Translate one explicitly selected MiniMax-H3 checkpoint workflow."""

    def __init__(self, workflow: str | None, media_dir: str, media_max_bytes: int):
        if workflow not in {"fl2va", "ref2va", "combined"}:
            raise ValueError(
                "MiniMax-H3 request adapter requires fl2va, ref2va, or combined"
            )
        self.workflow = workflow
        if media_max_bytes <= 0:
            raise ValueError("MiniMax-H3 request adapter media limit must be > 0")
        root = Path(media_dir)
        self.media_root = root
        self.media_max_bytes = media_max_bytes
        self.requests_root = root / "ref2va-requests"
        self._media_capacity = _MediaCapacity(
            media_max_bytes, _managed_media_size(self.requests_root)
        )
        self._deferred_cleanups: set[asyncio.Task[None]] = set()
        self.image_preprocess_profile = os.getenv("DINGO_H3_IMAGE_PREPROCESS_PROFILE", "off")
        if self.image_preprocess_profile not in {"off", "fit_1080p_v1"}:
            raise ValueError("invalid H3 image preprocessing profile")
        self.image_preprocess_parallelism = int(os.getenv("DINGO_H3_IMAGE_PREPROCESS_CONCURRENCY", "1"))
        if not 1 <= self.image_preprocess_parallelism <= 3:
            raise ValueError("H3 image preprocessing concurrency must be in [1, 3]")
        self.image_prepare_slots = asyncio.Semaphore(self.image_preprocess_parallelism)
        self.image_prepare_group_lock = asyncio.Lock()
        self.shared_inputs_enabled = os.getenv("DINGO_H3_SHARED_INPUTS_ENABLED") == "1"
        self.shared_storage_id = os.getenv("DINGO_H3_SHARED_INPUTS_STORAGE_ID", "")
        if self.shared_inputs_enabled and (not self.shared_storage_id or len(self.shared_storage_id) > 160):
            raise ValueError("shared H3 inputs require a storage identity")

    @staticmethod
    def release_input_payload(request: dict[str, Any]) -> None:
        """Drop encoded references after engine inputs own decoded media."""
        request.pop("input_reference", None)
        request.pop("input_references", None)

    async def _cleanup_scope(
        self, scope: _RequestMediaScope, request_id: str
    ) -> None:
        try:
            await asyncio.to_thread(scope.cleanup)
        except Exception:
            logger.exception(
                "Failed to remove Ref2VA request media for request_id=%s root=%s",
                request_id,
                scope.root,
            )

    def _defer_cancelled_cleanup(
        self, scope: _RequestMediaScope, request_id: str
    ) -> None:
        async def _cleanup_after_grace() -> None:
            try:
                await asyncio.sleep(_CANCELLED_CLEANUP_GRACE_S)
            finally:
                await self._cleanup_scope(scope, request_id)

        cleanup = asyncio.create_task(
            _cleanup_after_grace(),
            name=f"ref2va-media-cleanup-{request_id}",
        )
        self._deferred_cleanups.add(cleanup)
        cleanup.add_done_callback(self._deferred_cleanups.discard)
        logger.info(
            "Deferred Ref2VA request media cleanup for %.1fs after cancellation: "
            "request_id=%s root=%s",
            _CANCELLED_CLEANUP_GRACE_S,
            request_id,
            scope.root,
        )

    @asynccontextmanager
    async def request_scope(
        self, request_id: str, context: Any | None = None
    ) -> AsyncIterator[_RequestMediaScope | None]:
        """Clean request-owned Ref2VA files on every generator terminal path."""
        if self.workflow not in {"ref2va", "combined"}:
            yield None
            return
        scope = _RequestMediaScope(
            request_id=request_id,
            requests_root=self.requests_root,
            capacity=self._media_capacity,
        )
        task_cancelled = False
        try:
            yield scope
        except asyncio.CancelledError:
            task_cancelled = True
            raise
        finally:
            context_stopped = False
            if context is not None:
                is_stopped = getattr(context, "is_stopped", None)
                if callable(is_stopped):
                    try:
                        context_stopped = bool(is_stopped())
                    except Exception:
                        logger.exception(
                            "Failed to inspect request cancellation state: %s",
                            request_id,
                        )
            if (task_cancelled or context_stopped) and scope.root is not None:
                self._defer_cancelled_cleanup(scope, request_id)
            else:
                await self._cleanup_scope(scope, request_id)

    def _resolve_effective_workflow(
        self,
        req: Any,
        shared: Mapping[str, Any] | None = None,
        *,
        reference: Any = _UNSET,
    ) -> tuple[str, str]:
        nvext = getattr(req, "nvext", None)
        raw_task = getattr(nvext, "task", None)
        if raw_task is not None:
            if raw_task not in _TASK_TO_WORKFLOW:
                raise ValueError(f"unsupported MiniMax-H3 task: {raw_task!r}")
            task_workflow: str | None = _TASK_TO_WORKFLOW[raw_task]
        else:
            task_workflow = None

        shared_workflow: str | None = None
        if shared is not None:
            raw_shared_wf = shared.get("workflow")
            if raw_shared_wf not in {"fl2va", "ref2va"}:
                raise ValueError(
                    f"unsupported MiniMax-H3 shared input workflow: {raw_shared_wf!r}"
                )
            shared_workflow = raw_shared_wf

        if (
            task_workflow is not None
            and shared_workflow is not None
            and task_workflow != shared_workflow
        ):
            raise ValueError(
                f"request task {raw_task!r} conflicts with shared input workflow {shared_workflow!r}"
            )

        if reference is not _UNSET:
            if isinstance(reference, _KeyframeReference):
                ref_workflow: str | None = "fl2va"
            elif isinstance(reference, (_MixedReference, _StoredMedia)):
                ref_workflow = "ref2va"
            else:
                ref_workflow = _infer_envelope_workflow(req)
            has_ref = reference is not None
        else:
            ref_workflow = _infer_envelope_workflow(req)
            has_ref = (
                shared is not None
                or getattr(req, "input_reference", None) is not None
                or getattr(req, "input_references", None) is not None
            )

        if self.workflow != "combined":
            if task_workflow is not None and task_workflow != self.workflow:
                raise ValueError(
                    f"request task {raw_task!r} does not match worker workflow {self.workflow!r}"
                )
            if shared_workflow is not None and shared_workflow != self.workflow:
                raise ValueError(
                    f"shared input workflow {shared_workflow!r} does not match worker workflow {self.workflow!r}"
                )
            effective_workflow = self.workflow
        else:
            if (
                task_workflow is not None
                and ref_workflow is not None
                and task_workflow != ref_workflow
            ):
                raise ValueError(
                    f"request task {raw_task!r} conflicts with reference workflow {ref_workflow!r}"
                )
            if (
                shared_workflow is not None
                and ref_workflow is not None
                and shared_workflow != ref_workflow
            ):
                raise ValueError(
                    f"shared input workflow {shared_workflow!r} conflicts with reference workflow {ref_workflow!r}"
                )
            effective_workflow = task_workflow or shared_workflow or ref_workflow
            if effective_workflow is None:
                raise ValueError(
                    "MiniMax-H3 combined worker requires explicit nvext.task or workflow-scoped reference input"
                )

        if raw_task == "t2va" and has_ref:
            raise ValueError("MiniMax-H3 task='t2va' cannot include reference media")
        if raw_task == "fl2va" and not has_ref:
            raise ValueError("MiniMax-H3 task='fl2va' requires keyframe reference media")
        if raw_task == "ref2va" and not has_ref:
            raise ValueError("MiniMax-H3 task='ref2va' requires reference media")

        if raw_task is not None:
            resolved_task = raw_task
        elif effective_workflow == "ref2va":
            resolved_task = "ref2va"
        else:
            resolved_task = "t2va" if not has_ref else "fl2va"
        return effective_workflow, resolved_task

    async def load_reference(
        self,
        req: Any,
        loader: Any,
        request_scope: _RequestMediaScope | None = None,
    ) -> Any | None:
        if self.image_preprocess_profile != "off":
            from dingo.vllm.omni.h3_image_preprocess import SizingLoader
            loader = SizingLoader(loader, self.image_prepare_slots)
        from dingo.vllm.omni.h3_shared_inputs import CURRENT, descriptor
        shared = descriptor({"input_reference": req.input_reference,
                             "input_references": req.input_references})
        effective_workflow, _ = self._resolve_effective_workflow(req, shared)
        if shared is not None:
            session = CURRENT.get()
            if not self.shared_inputs_enabled or session is None or session.adapter is not self or session.value != shared:
                raise ValueError("shared inputs require a bound detached request")
            images, videos, audios = [], [], []
            for entry in shared["entries"]:
                path = session.path(entry["ordinal"])
                kind = entry["content_type"].split("/", 1)[0]
                if kind == "image":
                    def load(path=path):
                        with path.open("rb") as stream:
                            return loader._open_image_sync(stream)
                    images.append(await asyncio.to_thread(load))
                else:
                    item = _StoredMedia(kind, str(path), entry["bytes"], entry["sha256"])
                    (videos if kind == "video" else audios).append(item)
            if effective_workflow == "fl2va":
                return _KeyframeReference(tuple(images), tuple(shared["frame_indices"]))
            return _MixedReference(tuple(images), tuple(videos), tuple(audios))
        if req.input_reference is not None and req.input_references is not None:
            raise ValueError(
                "input_reference and input_references are mutually exclusive"
            )
        if req.input_references is not None:
            if not req.input_references:
                raise ValueError("input_references must not be empty")
            if effective_workflow == "fl2va" and len(req.input_references) != 2:
                raise ValueError(
                    "MiniMax-H3 FL2VA requires exactly two ordered keyframes"
                )
            return list(
                await asyncio.gather(
                    *(loader.load_image(item) for item in req.input_references)
                )
            )
        if req.input_reference is None:
            return None

        reference = req.input_reference
        stripped = reference.lstrip()
        if effective_workflow == "fl2va":
            return await self._load_fl2va_reference(stripped, loader)
        return await self._load_ref2va_reference(stripped, loader, request_scope)

    async def _load_fl2va_reference(self, reference: str, loader: Any) -> Any:
        if reference.startswith(("data:video/", "data:audio/")):
            raise ValueError(
                "MiniMax-H3 FL2VA worker accepts only image references"
            )
        if reference.startswith("{"):
            try:
                envelope = json.loads(reference)
            except json.JSONDecodeError as exc:
                raise ValueError("input_reference is not valid JSON") from exc
            if not isinstance(envelope, Mapping):
                raise ValueError("FL2VA keyframe envelope must be a JSON object")
            return await self._decode_keyframe_envelope(envelope, loader)
        if not reference.startswith("["):
            return await loader.load_image(reference)
        try:
            references = json.loads(reference)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "input_reference starts with '[' but is not a valid JSON array"
            ) from exc
        if (
            not isinstance(references, list)
            or len(references) != _FL2VA_KEYFRAME_COUNT
            or not all(isinstance(item, str) and item for item in references)
        ):
            raise ValueError(
                "MiniMax-H3 FL2VA input_reference must encode exactly two "
                "non-empty image URL strings"
            )
        return list(await asyncio.gather(*(loader.load_image(x) for x in references)))

    async def _decode_keyframe_envelope(
        self, envelope: Mapping[str, Any], loader: Any
    ) -> _KeyframeReference:
        if envelope.get("type") != _FL2VA_KEYFRAME_ENVELOPE_TYPE:
            raise ValueError(
                "FL2VA keyframe envelope type must be "
                f"{_FL2VA_KEYFRAME_ENVELOPE_TYPE!r}"
            )
        allowed = {"type", "images", "frame_indices"}
        unknown = set(envelope) - allowed
        if unknown:
            raise ValueError(
                f"FL2VA keyframe envelope has unknown keys: {sorted(unknown)}"
            )
        images = envelope.get("images")
        if (
            not isinstance(images, list)
            or len(images) != 1
            or not all(isinstance(item, str) and item for item in images)
        ):
            raise ValueError(
                "FL2VA single-tail envelope requires exactly one image URL"
            )
        if envelope.get("frame_indices") != [-1]:
            raise ValueError("FL2VA single-tail envelope requires frame_indices=[-1]")
        if not images[0].lstrip().startswith("data:image/"):
            raise ValueError("FL2VA single-tail image must use an image data URL")
        decoded = await loader.load_image(images[0])
        return _KeyframeReference((decoded,), (-1,))

    async def _load_ref2va_reference(
        self,
        reference: str,
        loader: Any,
        request_scope: _RequestMediaScope | None,
    ) -> Any:
        media_spec = _media_data_url_spec(reference)
        if media_spec is not None:
            if request_scope is None:
                raise RuntimeError(
                    "Ref2VA media persistence requires an active request scope"
                )
            kind, suffix, limit, prefix = media_spec
            if kind == "audio":
                raise ValueError(
                    "MiniMax-H3 Ref2VA standalone audio requires an image or "
                    "video reference"
                )
            return await asyncio.to_thread(
                _persist_data_url,
                reference,
                prefix=prefix,
                limit=limit,
                scope=request_scope,
                kind=kind,
                suffix=suffix,
            )
        if reference.startswith(("data:video/", "data:audio/")):
            raise ValueError("MiniMax-H3 Ref2VA media data URL type is unsupported")
        if reference.startswith("["):
            raise ValueError(
                "MiniMax-H3 Ref2VA worker does not accept FL2VA keyframe arrays"
            )
        if not reference.startswith("{"):
            return await loader.load_image(reference)
        return await self._decode_mixed_envelope(reference, loader, request_scope)

    async def _decode_mixed_envelope(
        self,
        reference: str,
        loader: Any,
        request_scope: _RequestMediaScope | None,
    ) -> _MixedReference:
        try:
            envelope = json.loads(reference)
        except json.JSONDecodeError as exc:
            raise ValueError("Ref2VA mixed input_reference is not valid JSON") from exc
        if not isinstance(envelope, dict):
            raise ValueError("Ref2VA mixed input_reference must be a JSON object")
        allowed = {"type", "images", "videos", "audios"}
        unknown = set(envelope) - allowed
        if unknown:
            raise ValueError(
                "Ref2VA mixed input_reference has unknown keys: " f"{sorted(unknown)}"
            )
        if envelope.get("type") != _REF2VA_MIXED_ENVELOPE_TYPE:
            raise ValueError(
                "Ref2VA mixed input_reference type must be "
                f"{_REF2VA_MIXED_ENVELOPE_TYPE!r}"
            )
        images = envelope.get("images", [])
        videos = envelope.get("videos", [])
        audios = envelope.get("audios", [])
        for name, values in (
            ("images", images),
            ("videos", videos),
            ("audios", audios),
        ):
            if not isinstance(values, list) or not all(
                isinstance(item, str) and item for item in values
            ):
                raise ValueError(
                    f"Ref2VA mixed {name} must be a list of non-empty strings"
                )
        if not images and not videos:
            raise ValueError(
                "Ref2VA mixed references require at least one image or video"
            )
        if len(images) > 9 or len(videos) > 3 or len(audios) > 3:
            raise ValueError(
                "Ref2VA mixed reference counts exceed the "
                "9 image/3 video/3 audio limits"
            )
        if len(images) + len(videos) + len(audios) > 12:
            raise ValueError("Ref2VA mixed references exceed the 12 item total limit")
        if not all(item.lstrip().startswith("data:image/") for item in images):
            raise ValueError("Ref2VA mixed images must use image data URLs")
        video_specs = [_media_data_url_spec(item.lstrip()) for item in videos]
        if not all(spec is not None and spec[0] == "video" for spec in video_specs):
            raise ValueError("Ref2VA mixed videos must use MP4 or MOV data URLs")
        validated_video_specs = [spec for spec in video_specs if spec is not None]
        audio_specs = [_media_data_url_spec(item.lstrip()) for item in audios]
        if not all(spec is not None and spec[0] == "audio" for spec in audio_specs):
            raise ValueError("Ref2VA mixed audios must use WAV data URLs")
        validated_audio_specs = [spec for spec in audio_specs if spec is not None]
        if request_scope is None:
            raise RuntimeError(
                "Ref2VA media persistence requires an active request scope"
            )

        decoded_images, decoded_videos, decoded_audios = await asyncio.gather(
            asyncio.gather(*(loader.load_image(item) for item in images)),
            asyncio.gather(
                *(
                    asyncio.to_thread(
                        _persist_data_url,
                        item.lstrip(),
                        prefix=validated_video_specs[index][3],
                        limit=validated_video_specs[index][2],
                        scope=request_scope,
                        kind="video",
                        suffix=validated_video_specs[index][1],
                    )
                    for index, item in enumerate(videos)
                )
            ),
            asyncio.gather(
                *(
                    asyncio.to_thread(
                        _persist_data_url,
                        item.lstrip(),
                        prefix=validated_audio_specs[index][3],
                        limit=validated_audio_specs[index][2],
                        scope=request_scope,
                        kind="audio",
                        suffix=validated_audio_specs[index][1],
                    )
                    for index, item in enumerate(audios)
                )
            ),
        )
        return _MixedReference(
            tuple(decoded_images), tuple(decoded_videos), tuple(decoded_audios)
        )

    def build_engine_inputs(
        self, req: Any, reference: Any, generic_builder: Callable[..., Any]
    ) -> Any:
        from dingo.vllm.omni.h3_shared_inputs import descriptor

        shared = None
        if getattr(req, "input_reference", None) is not None or getattr(
            req, "input_references", None
        ) is not None:
            try:
                shared = descriptor(
                    {
                        "input_reference": getattr(req, "input_reference", None),
                        "input_references": getattr(req, "input_references", None),
                    }
                )
            except ValueError:
                shared = None
        effective_workflow, resolved_task = self._resolve_effective_workflow(
            req, shared, reference=reference
        )
        if isinstance(reference, _KeyframeReference):
            inputs = generic_builder(req, image=None)
            inputs.prompt["multi_modal_data"] = {"image": list(reference.images)}
            self._set_diffusion_arg(
                inputs, "frame_indices", list(reference.frame_indices)
            )
        elif isinstance(reference, _MixedReference):
            inputs = generic_builder(req, image=None)
            multi_modal_data: dict[str, Any] = {}
            if reference.images:
                multi_modal_data["image"] = list(reference.images)
            if reference.videos:
                multi_modal_data["video"] = [
                    item.path for item in reference.videos
                ]
            if reference.audios:
                multi_modal_data["audio"] = [
                    item.path for item in reference.audios
                ]
            inputs.prompt["multi_modal_data"] = multi_modal_data
        elif isinstance(reference, _StoredMedia):
            inputs = generic_builder(req, image=None)
            inputs.prompt["multi_modal_data"] = {reference.kind: reference.path}
        else:
            inputs = generic_builder(req, image=reference)

        raw_task = getattr(getattr(req, "nvext", None), "task", None)
        if self.workflow == "combined" or raw_task is not None:
            self._set_diffusion_arg(inputs, "task", resolved_task, overwrite=True)

        if effective_workflow == "fl2va" and reference is None:
            sampling = next(
                (
                    item
                    for item in inputs.sampling_params_list or []
                    if getattr(item, "width", None) and getattr(item, "height", None)
                ),
                None,
            )
            if sampling is None:
                raise ValueError(
                    "MiniMax-H3 T2VA request has no diffusion sampling parameters"
                )
            self._set_diffusion_arg(
                inputs,
                "aspect_ratio",
                _nearest_aspect_ratio(sampling.width, sampling.height),
                overwrite=False,
            )
        return inputs

    @staticmethod
    def _set_diffusion_arg(
        inputs: Any, key: str, value: Any, *, overwrite: bool = True
    ) -> None:
        patched = 0
        for sampling in inputs.sampling_params_list or []:
            if not getattr(sampling, "width", None) or not getattr(
                sampling, "height", None
            ):
                continue
            extra_args = getattr(sampling, "extra_args", None)
            if not isinstance(extra_args, dict):
                continue
            if overwrite:
                extra_args[key] = value
            else:
                extra_args.setdefault(key, value)
            patched += 1
        if patched == 0:
            raise ValueError(
                f"MiniMax-H3 request found no diffusion sampling params for {key}"
            )
