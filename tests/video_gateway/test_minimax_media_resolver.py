# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MiniMax API config parsing and unified media source resolution."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import pytest
from PIL import Image

from dingo.video_gateway.adapters import create_adapter
from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.artifact_store import ArtifactCapacity, FileArtifactStore
from dingo.video_gateway.config import MediaConfig, parse_config
from dingo.video_gateway.dispatcher import VideoDispatcher
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.minimax_api.config import (
    AssetStorageConfig,
    MediaSourcesConfig,
)
from dingo.video_gateway.minimax_api.media_resolver import (
    FetchedMedia,
    MediaSourceResolver,
    parse_mm_file_id,
    parse_multipart_part_ref,
)
from dingo.video_gateway.service import VideoGatewayService
from dingo.video_gateway.task_store import MemoryTaskStore


def make_png_bytes(width: int = 1344, height: int = 768, color=(40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def make_mp3_bytes(duration_s: float = 2.5, sample_rate: int = 32000) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=sample_rate)
        stream.layout = "stereo"
        total_samples = int(duration_s * sample_rate)
        chunk = 1152
        pts = 0
        while pts < total_samples:
            n = min(chunk, total_samples - pts)
            data = np.zeros((2, n), dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(data, format="fltp", layout="stereo")
            frame.sample_rate = sample_rate
            frame.pts = pts
            frame.time_base = Fraction(1, sample_rate)
            for packet in stream.encode(frame):
                container.mux(packet)
            pts += n
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def make_mp4_bytes(
    *,
    width: int = 1344,
    height: int = 768,
    frames: int = 107,
    audio: bool = True,
) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as media:
        video = media.add_stream("libx264", rate=24)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        video.options = {"preset": "ultrafast"}
        video.codec_context.thread_count = 2
        sound = media.add_stream("aac", rate=48000) if audio else None
        if sound is not None:
            sound.layout = "mono"
        image = np.zeros((height * 3 // 2, width), dtype=np.uint8)
        image[height:] = 128
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(image, format="yuv420p")
            frame.pts, frame.time_base = index, Fraction(1, 24)
            for packet in video.encode(frame):
                media.mux(packet)
        for packet in video.encode():
            media.mux(packet)
        if sound is not None:
            samples = av.AudioFrame.from_ndarray(
                np.zeros((1, frames * 2000), dtype=np.float32),
                format="fltp",
                layout="mono",
            )
            samples.pts, samples.time_base, samples.sample_rate = (
                0,
                Fraction(1, 48000),
                48000,
            )
            for packet in sound.encode(samples):
                media.mux(packet)
            for packet in sound.encode():
                media.mux(packet)
    return buf.getvalue()


def data_uri(mime: str, payload: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


class SimpleFakeContext:
    def __init__(self, task_id: str, metadata: dict[str, str]) -> None:
        self.task_id = task_id
        self.metadata = metadata

    def stop_generating(self) -> None:
        pass


class SimpleFakeClient:
    """Lightweight worker RPC stub with no vllm import dependency."""

    def __init__(
        self,
        *,
        mp4_bytes: bytes | None = None,
        fail_message: str | None = None,
        delay_s: float = 0.0,
        block_event: asyncio.Event | None = None,
        worker_ids: tuple[int, ...] = (1,),
        detached: bool = False,
        storage_id: str = "test-store",
        result_root: Path | None = None,
    ) -> None:
        self.mp4_bytes = mp4_bytes or b"\x00\x00\x00\x18ftypisomfake-video"
        self.fail_message = fail_message
        self.delay_s = delay_s
        self.block_event = block_event
        self.worker_ids = list(worker_ids)
        self.detached = detached
        self.storage_id = storage_id
        self.result_root = result_root
        self.requests: list[dict[str, Any]] = []
        self._detached_tasks: dict[str, dict[str, Any]] = {}

    def instance_ids(self) -> list[int]:
        return list(self.worker_ids)

    async def direct(self, payload: dict[str, Any], instance_id: int, context=None):
        del instance_id, context
        from dingo.common.video_task_protocol import ENVELOPE_KEY, detached_attempt_root

        envelope = payload.get(ENVELOPE_KEY)
        if isinstance(envelope, dict):
            control = envelope.get("op")
            if control == "capabilities":
                return _OneChunkStream(
                    {
                        "schema_version": 1,
                        "detached_tasks": True,
                        "binary_results": True,
                        "storage_id": self.storage_id,
                        "execution_capacity": 1,
                        "prefetch_capacity": 0,
                        "super_resolution_profiles": ["minimax_h3_seedvr2.v3"],
                        "ic_r2": True,
                    }
                )
            identity = {
                "schema_version": 1,
                "deployment_id": envelope["deployment_id"],
                "pool_id": envelope["pool_id"],
                "task_id": envelope["task_id"],
                "attempt": int(envelope["attempt"]),
                "execution_token": envelope["execution_token"],
            }
            task_id = identity["task_id"]
            if control == "submit":
                self.requests.append(envelope)
                inner = envelope["payload"]
                if self.fail_message:
                    self._detached_tasks[task_id] = {
                        **identity,
                        "state": "failed",
                        "response": {
                            "status": "failed",
                            "error": {"code": "worker_failed", "message": self.fail_message},
                        },
                    }
                else:
                    assert self.result_root is not None
                    attempt_root = detached_attempt_root(
                        self.result_root,
                        identity["deployment_id"],
                        identity["pool_id"],
                        task_id,
                        identity["attempt"],
                        identity["execution_token"],
                    )
                    attempt_root.mkdir(parents=True, exist_ok=True)
                    from dingo.common.video_result_file import INLINE_RESULT_FORMAT

                    filename = f"worker-video-{identity['execution_token'][:32]}.mp4"
                    out_file = attempt_root / filename
                    out_bytes = self.mp4_bytes
                    if "input_reference" in inner and isinstance(inner["input_reference"], str):
                        try:
                            env = json.loads(inner["input_reference"])
                        except Exception:
                            env = None
                        if isinstance(env, dict) and env.get("type") == "dingo_h3_ic_v1":
                            assert env["geometry"]["audio"] is env["source"]["media"]["audio"]
                            dw, dh = env["geometry"]["delivery"]
                            audio_flag = bool(env["geometry"]["audio"])
                            frames = int(inner["nvext"]["num_frames"])
                            out_bytes = make_mp4_bytes(
                                width=dw, height=dh, frames=frames, audio=audio_flag
                            )
                    out_file.write_bytes(out_bytes)
                    sha = hashlib.sha256(out_bytes).hexdigest()
                    self._detached_tasks[task_id] = {
                        **identity,
                        "state": "completed",
                        "result_format": INLINE_RESULT_FORMAT,
                        "inline_result": {
                            "status": "completed",
                            "inference_time_s": 0.1,
                            "data": [
                                {
                                    "output_format": "mp4",
                                    "artifact": {
                                        "schema_version": 1,
                                        "filename": filename,
                                        "bytes": len(out_bytes),
                                        "sha256": sha,
                                    },
                                }
                            ],
                        },
                    }
                return _OneChunkStream(self._detached_tasks[task_id])
            if control in {"status", "poll", "wait"}:
                entry = self._detached_tasks.get(task_id)
                if entry is None:
                    return _OneChunkStream({**identity, "state": "not_found"})
                return _OneChunkStream(entry)
            if control in {"ack", "cancel"}:
                self._detached_tasks.pop(task_id, None)
                return _OneChunkStream({**identity, "state": "acked"})

        self.requests.append(payload)
        return _InlineStream(self)


class _OneChunkStream:
    def __init__(self, chunk: dict[str, Any]) -> None:
        self._chunk = chunk

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        yield self._chunk


class _InlineStream:
    def __init__(self, client: SimpleFakeClient) -> None:
        self._client = client

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        if self._client.block_event is not None:
            await self._client.block_event.wait()
        if self._client.delay_s:
            await asyncio.sleep(self._client.delay_s)
        if self._client.fail_message:
            yield {
                "status": "failed",
                "error": {"code": "worker_failed", "message": self._client.fail_message},
            }
            return
        yield {
            "status": "completed",
            "inference_time_s": 0.05,
            "data": [
                {
                    "output_format": "mp4",
                    "b64_json": base64.b64encode(self._client.mp4_bytes).decode("ascii"),
                }
            ],
        }


def make_minimax_raw_config(
    root: Path,
    *,
    minimax_api: dict[str, Any] | None = None,
    include_ic_regen: bool = True,
    accept_without_workers: bool = False,
) -> dict[str, Any]:
    pools: list[dict[str, Any]] = [
        {
            "pool_id": "fl-pool",
            "served_models": ["minimax-h3"],
            "backend_model": "worker-fl",
            "backend_target": "dyn://scope.fl.generate",
            "adapter": {
                "name": "minimax_h3",
                "workflow": "fl2va",
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "validate_media": False,
            },
            "scheduling": {
                "worker_capacity": 1,
                "queue_limit": 32,
                "accept_without_workers": accept_without_workers,
                "execution_timeout_s": 10,
                "abort_grace_s": 0.1,
                "discovery_interval_s": 0.01,
                "dispatch_interval_s": 0.01,
            },
        },
        {
            "pool_id": "ref-pool",
            "served_models": ["minimax-h3-ref2va"],
            "backend_model": "worker-ref",
            "backend_target": "dyn://scope.ref.generate",
            "adapter": {
                "name": "minimax_h3",
                "workflow": "ref2va",
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "validate_media": False,
            },
            "scheduling": {
                "worker_capacity": 1,
                "queue_limit": 32,
                "accept_without_workers": accept_without_workers,
                "execution_timeout_s": 10,
                "abort_grace_s": 0.1,
                "discovery_interval_s": 0.01,
                "dispatch_interval_s": 0.01,
            },
        },
    ]
    upscale_routes: dict[str, str] = {}
    if include_ic_regen:
        pools.append(
            {
                "pool_id": "ic-pool",
                "served_models": ["internal-ic"],
                "backend_model": "worker-ic",
                "backend_target": "dyn://scope.ic.generate",
                "execution_mode": "detached",
                "adapter": {
                    "name": "h3_ic",
                    "workflow": "regenerate_ic",
                    "storage_id": "test-store",
                },
                "scheduling": {
                    "worker_capacity": 1,
                    "queue_limit": 32,
                    "accept_without_workers": accept_without_workers,
                    "execution_timeout_s": 10,
                    "abort_grace_s": 0.1,
                    "discovery_interval_s": 0.01,
                    "dispatch_interval_s": 0.01,
                },
            }
        )
        upscale_routes["minimax-h3"] = "ic-pool"

    cfg: dict[str, Any] = {
        "schema_version": 1,
        "deployment_id": "minimax-test",
        "runtime": {
            "discovery_backend": "etcd",
            "request_plane": "tcp",
            "event_plane": "zmq",
        },
        "http": {"host": "127.0.0.1", "port": 18000, "sync_timeout_s": 2},
        "media": {},
        "task_store": {"kind": "memory"},
        "artifact_store": {"kind": "filesystem", "root": str(root)},
        "pools": pools,
        "upscale_routes": upscale_routes,
    }
    if minimax_api is not None:
        cfg["minimax_api"] = minimax_api
    return cfg


def build_stack(config, clients: dict[str, SimpleFakeClient]):
    store = MemoryTaskStore()
    artifacts = FileArtifactStore(config.artifact_store.root)

    async def fake_capacity():
        return ArtifactCapacity(total_bytes=10 * 1024**3, used_bytes=0, free_bytes=10 * 1024**3)

    artifacts.capacity = fake_capacity  # type: ignore[method-assign]
    adapters = {pool.pool_id: create_adapter(pool) for pool in config.pools}

    dispatcher = VideoDispatcher(
        config,
        store,
        artifacts,
        clients,
        adapters,
        context_factory=SimpleFakeContext,
    )
    service = VideoGatewayService(config, store, artifacts, dispatcher, adapters)
    return store, artifacts, dispatcher, service


class MockAssetFetcher:
    def __init__(self, assets: dict[str, tuple[str, str, bytes]]) -> None:
        self.assets = assets
        self.fetched_ids: list[str] = []

    async def fetch(self, file_id: str, destination: Path, *, max_bytes: int) -> FetchedMedia:
        self.fetched_ids.append(file_id)
        if file_id not in self.assets:
            raise GatewayError(404, "file_not_found", f"asset {file_id!r} not found", "file_id")
        filename, content_type, data = self.assets[file_id]
        if len(data) > max_bytes:
            raise GatewayError(413, "file_too_large", "asset exceeds limit", "file_id")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return FetchedMedia(
            filename=filename,
            content_type=content_type,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
        )


def test_minimax_config_disabled_by_default(tmp_path: Path):
    cfg = parse_config(make_minimax_raw_config(tmp_path / "artifacts"))
    assert cfg.minimax_api.enabled is False
    assert cfg.minimax_api.public_base_url is None
    assert cfg.minimax_api.content_url("video-123") == "/v2/video_generation/video-123/content"


def test_minimax_config_validation_and_public_base_url(tmp_path: Path):
    raw = make_minimax_raw_config(
        tmp_path / "artifacts",
        minimax_api={
            "enabled": True,
            "public_base_url": "https://api.example.com/proxy/",
            "models": {
                "MiniMax-H3": {
                    "fl2va_model": "minimax-h3",
                    "ref2va_model": "minimax-h3-ref2va",
                }
            },
        },
    )
    cfg = parse_config(raw)
    assert cfg.minimax_api.enabled is True
    assert cfg.minimax_api.public_base_url == "https://api.example.com/proxy"
    assert (
        cfg.minimax_api.content_url("video-abc")
        == "https://api.example.com/proxy/v2/video_generation/video-abc/content"
    )
    # regeneration_model auto-derived from fl2va_model when in upscale_routes
    assert cfg.minimax_api.models["MiniMax-H3"].regeneration_model == "minimax-h3"

    # Reject unknown internal pool model
    bad = make_minimax_raw_config(
        tmp_path / "artifacts",
        minimax_api={
            "enabled": True,
            "models": {"MiniMax-H3": {"fl2va_model": "does-not-exist"}},
        },
    )
    with pytest.raises(ValueError, match="fl2va_model"):
        parse_config(bad)

    # Reject enabled with empty models
    empty_models = make_minimax_raw_config(
        tmp_path / "artifacts",
        minimax_api={"enabled": True, "models": {}},
    )
    with pytest.raises(ValueError, match="at least one model"):
        parse_config(empty_models)

    # Reject invalid public_base_url
    bad_url = make_minimax_raw_config(
        tmp_path / "artifacts",
        minimax_api={
            "enabled": True,
            "public_base_url": "ftp://invalid",
            "models": {"MiniMax-H3": {"fl2va_model": "minimax-h3"}},
        },
    )
    with pytest.raises(ValueError, match="public_base_url"):
        parse_config(bad_url)

    # Reject enabled asset_storage without provider
    bad_asset = make_minimax_raw_config(
        tmp_path / "artifacts",
        minimax_api={
            "enabled": True,
            "media_sources": {"asset_storage": {"enabled": True}},
            "models": {"MiniMax-H3": {"fl2va_model": "minimax-h3"}},
        },
    )
    with pytest.raises(ValueError, match="provider"):
        parse_config(bad_asset)

    # Reject removed V2 default fallback keys (duration / resolution are strict required on V2)
    for removed_key, val in (("v2_duration", 5), ("v2_resolution", "768P")):
        bad_defaults = make_minimax_raw_config(
            tmp_path / "artifacts",
            minimax_api={
                "enabled": True,
                "defaults": {removed_key: val},
                "models": {"MiniMax-H3": {"fl2va_model": "minimax-h3"}},
            },
        )
        with pytest.raises(ValueError, match=removed_key):
            parse_config(bad_defaults)


def test_uri_scheme_parsers():
    assert parse_mm_file_id("mm_file://file_12345", param="p") == "file_12345"
    assert parse_mm_file_id("https://example.com/a.png", param="p") is None
    with pytest.raises(GatewayError) as exc:
        parse_mm_file_id("mm_file://../escape", param="p")
    assert exc.value.code == "invalid_file_id"

    assert parse_multipart_part_ref("file://first_frame", param="p") == "first_frame"
    assert parse_multipart_part_ref("data:image/png;base64,AA==", param="p") is None
    with pytest.raises(GatewayError) as exc2:
        parse_multipart_part_ref("file://bad/path", param="p")
    assert exc2.value.code == "invalid_part_reference"


async def test_resolver_base64_and_limits(tmp_path: Path):
    png = make_png_bytes(64, 64)
    resolver = MediaSourceResolver(
        MediaConfig(max_single_file_bytes=len(png) + 10, max_total_file_bytes=len(png) * 2),
        MediaSourcesConfig(allow_base64=True),
    )
    upload_root = tmp_path / "upload"
    budget = resolver.new_budget()

    artifact = await resolver.resolve_url_or_file_id(
        url=data_uri("image/png", png),
        file_id=None,
        ordinal=0,
        field_name="input_references",
        upload_root=upload_root,
        budget=budget,
        param="content[1]",
    )
    assert artifact.size == len(png)
    assert artifact.content_type == "image/png"
    assert artifact.path.read_bytes() == png
    assert artifact.sha256 == hashlib.sha256(png).hexdigest()

    # Reject malformed base64
    with pytest.raises(GatewayError) as bad_b64:
        await resolver.resolve_url_or_file_id(
            url="data:image/png;base64,!!!not-base64!!!",
            file_id=None,
            ordinal=1,
            field_name="input_references",
            upload_root=upload_root,
            budget=budget,
            param="content[2]",
        )
    assert bad_b64.value.status == 400
    assert bad_b64.value.code == "invalid_base64"

    # Reject oversize single file
    with pytest.raises(GatewayError) as too_big:
        await resolver.resolve_url_or_file_id(
            url=data_uri("image/png", b"\x00" * (len(png) + 20)),
            file_id=None,
            ordinal=2,
            field_name="input_references",
            upload_root=upload_root,
            budget=budget,
            param="content[3]",
        )
    assert too_big.value.status == 413
    assert too_big.value.code == "file_too_large"

    # Reject HTTP URL when disabled
    with pytest.raises(GatewayError) as no_http:
        await resolver.resolve_url_or_file_id(
            url="https://example.com/a.png",
            file_id=None,
            ordinal=3,
            field_name="input_references",
            upload_root=upload_root,
            budget=budget,
            param="content[4]",
        )
    assert no_http.value.status == 400
    assert no_http.value.code == "unsupported_media_source"


async def test_resolver_mm_file_disabled_and_pluggable_fetcher(tmp_path: Path):
    png = make_png_bytes(64, 64)
    upload_root = tmp_path / "upload"

    # Disabled by default -> clear 400
    disabled_resolver = MediaSourceResolver(MediaConfig(), MediaSourcesConfig())
    with pytest.raises(GatewayError) as exc:
        await disabled_resolver.resolve_url_or_file_id(
            url="mm_file://asset-001",
            file_id=None,
            ordinal=0,
            field_name="input_references",
            upload_root=upload_root,
            budget=disabled_resolver.new_budget(),
            param="content[1]",
        )
    assert exc.value.status == 400
    assert exc.value.code == "unsupported_media_source"

    # Enabled with injected AssetFetcher -> resolves cleanly
    fetcher = MockAssetFetcher({"asset-001": ("hero.png", "image/png", png)})
    enabled_resolver = MediaSourceResolver(
        MediaConfig(),
        MediaSourcesConfig(
            asset_storage=AssetStorageConfig(enabled=True, provider="mock")
        ),
        asset_fetcher=fetcher,
    )
    artifact = await enabled_resolver.resolve_url_or_file_id(
        url="mm_file://asset-001",
        file_id=None,
        ordinal=0,
        field_name="input_references",
        upload_root=upload_root,
        budget=enabled_resolver.new_budget(),
        param="content[1]",
    )
    assert fetcher.fetched_ids == ["asset-001"]
    assert artifact.filename == "hero.png"
    assert artifact.path.read_bytes() == png


async def test_resolver_mp3_transcode_to_pcm_wav(tmp_path: Path):
    mp3 = make_mp3_bytes(duration_s=2.5)
    resolver = MediaSourceResolver(MediaConfig(), MediaSourcesConfig())
    upload_root = tmp_path / "upload"
    budget = resolver.new_budget()
    raw = await resolver.resolve_url_or_file_id(
        url=data_uri("audio/mpeg", mp3),
        file_id=None,
        ordinal=0,
        field_name="input_references",
        upload_root=upload_root,
        budget=budget,
        param="content[1]",
    )
    converted = await resolver.maybe_transcode_audio(
        raw, budget=budget, param="content[1]"
    )
    assert converted.content_type == "audio/wav"
    assert converted.filename.endswith(".wav")
    header = converted.path.read_bytes()[:12]
    assert header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    with av.open(str(converted.path)) as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.name == "pcm_s16le"
        duration = float(stream.duration * stream.time_base)
        assert 2.3 <= duration <= 2.7
