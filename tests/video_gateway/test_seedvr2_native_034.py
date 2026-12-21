# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for native vllm-omni >=0.34 SeedVR2 Worker adaptation (Plan A)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dingo.common.video_result_file import BINARY_RESULT_WRITER, BinaryResultWriter
from dingo.common.video_sr_only import SOURCE_KEY
from dingo.common.video_super_resolution import H3_SR_PROFILE_V3, SR_PAYLOAD_KEY
from dingo.video_gateway.adapters.h3_output_policy import H3_SR_V3_PRESETS, plan_h3_output
from dingo.vllm.omni import seedvr2_media as media
from dingo.vllm.omni.seedvr2_execution import SeedVR2Execution
from dingo.vllm.omni.seedvr2_handler import SeedVR2Handler
from dingo.vllm.omni.seedvr2_process import (
    measurement_source_hashes,
    native_vllm_omni_supports_single_encode,
)
from dingo.vllm.omni.sr_only_handler import SROnlyHandler


# Exact crop/scale expectations for all 14 H3_SR_V3_PRESETS
_EXPECTED_FILTERS = {
    # 4 direct stream-copy sizes
    (1920, 1440): None,
    (1440, 1440): None,
    (1440, 1920): None,
    (2400, 1440): None,
    # 8 center-crop sizes (>=97% per axis)
    (2560, 1440): "crop=2560:1440:8:16,setsar=1",
    (2208, 936): "crop=2208:936:24:12,setsar=1",
    (2944, 1248): "crop=2944:1248:32:16,setsar=1",
    (1440, 1080): "crop=1440:1080:16:12,setsar=1",
    (1080, 1080): "crop=1080:1080:4:4,setsar=1",
    (1080, 1440): "crop=1080:1440:12:16,setsar=1",
    (1440, 2560): "crop=1440:2560:16:8,setsar=1",
    (1800, 1080): "crop=1800:1080:20:12,setsar=1",
    # 2 1080P crop-then-Lanczos exceptions
    (1920, 1080): "crop=2016:1134:0:9,scale=1920:1080:flags=lanczos,setsar=1",
    (1080, 1920): "crop=1134:2016:9:0,scale=1080:1920:flags=lanczos,setsar=1",
}


def test_native_034_detection_and_source_hashes(tmp_path):
    native_files = [
        "vllm_omni/diffusion/models/seedvr2/pipeline_seedvr2.py",
        "vllm_omni/diffusion/ipc.py",
        "vllm_omni/diffusion/models/seedvr2/long_video.py",
        "dingo/vllm/omni/seedvr2_handler.py",
        "dingo/video_gateway/adapters/h3_output_policy.py",
        "dingo/common/video_super_resolution.py",
        "dingo/common/video_sr_only.py",
        "dingo/video_gateway/adapters/h3_resolution.py",
        "dingo/video_gateway/adapters/h3_shape.py",
        "dingo/vllm/omni/seedvr2_media.py",
    ]
    for rel in native_files:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel)

    assert native_vllm_omni_supports_single_encode(tmp_path) is False
    hashes = measurement_source_hashes(
        tmp_path, include_geometry=True, native_single_encode=False
    )
    assert set(hashes) == set(native_files)
    assert "vllm_omni/diffusion/models/seedvr2/sr_telemetry.py" not in hashes
    assert "vllm_omni/diffusion/models/seedvr2/long_video_support.py" not in hashes

    # Once legacy 0.32 patch files exist, detection switches to True.
    for rel in (
        "vllm_omni/diffusion/models/seedvr2/sr_telemetry.py",
        "vllm_omni/diffusion/models/seedvr2/long_video_support.py",
    ):
        (tmp_path / rel).write_text(rel)
    assert native_vllm_omni_supports_single_encode(tmp_path) is True


@pytest.mark.parametrize("output_size", sorted(H3_SR_V3_PRESETS))
def test_plan_delivery_filter_matches_all_14_v3_presets(output_size):
    plan = plan_h3_output(*output_size, sr_profile=H3_SR_PROFILE_V3)
    vf = media.plan_delivery_filter(
        plan.sr_width, plan.sr_height, plan.output_width, plan.output_height
    )
    assert vf == _EXPECTED_FILTERS[output_size]


def test_plan_delivery_filter_adaptive_and_rejects_excessive_crop():
    assert (
        media.plan_delivery_filter(1632, 1088, 1620, 1080, geometry_mode="full_frame_resize")
        == "scale=1620:1080:flags=lanczos,setsar=1"
    )
    with pytest.raises(ValueError, match="aspect ratio"):
        media.plan_delivery_filter(2048, 1024, 1800, 1000)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_size,expected_mode,expected_vf",
    [
        ((1440, 1440), "stream_copy", None),
        ((2560, 1440), "encode", "crop=2560:1440:8:16,setsar=1"),
        ((1920, 1080), "encode", "crop=2016:1134:0:9,scale=1920:1080:flags=lanczos,setsar=1"),
    ],
)
async def test_native_034_finalize_uses_copy_or_exact_v3_filter(
    monkeypatch, tmp_path, output_size, expected_mode, expected_vf
):
    plan = plan_h3_output(*output_size, sr_profile=H3_SR_PROFILE_V3)
    base, raw, out = (tmp_path / n for n in ("base.mp4", "raw.mp4", "out.mp4"))
    base.write_bytes(b"base")
    raw.write_bytes(b"raw")

    common = {"frames": 107, "audio": None, "start_time": "0", "copy_compatible": True, "probe_timings": {}}
    base_info = dict(common, width=plan.base_width, height=plan.base_height, sha256=media.file_sha256(base))
    raw_info = dict(common, width=plan.sr_width, height=plan.sr_height, sha256=media.file_sha256(raw))
    final_info = dict(common, width=plan.output_width, height=plan.output_height, sha256="out")

    commands = []

    async def fake_probe(path):
        assert path == out
        return final_info

    async def fake_command(args):
        commands.append(args)
        out.write_bytes(b"out")
        return b""

    monkeypatch.setattr(media, "probe", fake_probe)
    monkeypatch.setattr(media, "command", fake_command)

    result = await media.finalize(
        raw,
        base,
        out,
        width=plan.output_width,
        height=plan.output_height,
        expected_base_size=(plan.base_width, plan.base_height),
        expected_raw_size=(plan.sr_width, plan.sr_height),
        base_info=base_info,
        raw_info=raw_info,
    )
    assert result["postprocess_mode"] == expected_mode
    args = commands[0]
    if expected_vf is None:
        assert args[args.index("-c:v") + 1] == "copy"
        assert "-vf" not in args
    else:
        assert args[args.index("-c:v") + 1] == "libx264"
        assert args[args.index("-vf") + 1] == expected_vf


@pytest.mark.asyncio
async def test_native_034_sr_only_handler_skips_manifest_metrics_and_precrops_uploaded(
    monkeypatch, tmp_path
):
    """Native 0.34 SROnlyHandler submits plain 0.34 fields, pre-crops 16:9 upload to 7:4, and skips /manifest & /metrics."""
    submit_calls = []

    class Native034Client:
        job_route = staticmethod(lambda j: f"/v1/seedvr2/restore-long/{j}")

        async def submit(self, source, **kwargs):
            submit_calls.append((source.name, kwargs))
            assert "options" not in kwargs, "native 0.34 must not send legacy 0.32 options"
            return "b" * 32

        async def status(self, job):
            return {"status": "completed", "frames": 107}

        async def download(self, job, destination):
            destination.write_bytes(b"sr-raw")

        async def manifest(self, job):
            raise AssertionError("native 0.34 must not call /manifest")

        async def metrics(self, job):
            raise AssertionError("native 0.34 must not call /metrics")

    # Stage a task directory with a 1280x720 (16:9) uploaded video targeting 1920x1080 (sr=2016x1152, 7:4)
    task_root = tmp_path / "video-01M00000000000000000000001"
    inputs_dir = task_root / "inputs"
    attempt_root = task_root / "attempts" / "1-aabbccddeeff00112233445566778899"
    inputs_dir.mkdir(parents=True)
    attempt_root.mkdir(parents=True)

    src_bytes = b"uploaded-1280x720"
    (inputs_dir / "source.mp4").write_bytes(src_bytes)
    entry = {
        "ordinal": 0,
        "path": "inputs/source.mp4",
        "content_type": "video/mp4",
        "bytes": len(src_bytes),
        "sha256": hashlib.sha256(src_bytes).hexdigest(),
    }
    manifest_bytes = Path(task_root / "input-manifest.json")
    import json

    raw_manifest = json.dumps([entry]).encode()
    manifest_bytes.write_bytes(raw_manifest)

    crop_calls = []

    async def fake_crop(src, dst, *, left, top, width, height):
        crop_calls.append((left, top, width, height))
        dst.write_bytes(b"cropped-source")
        return dst

    async def fake_probe(path):
        if path.name == "sr-raw.mp4":
            return {
                "width": 2016,
                "height": 1152,
                "frames": 107,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "audio": None,
                "copy_compatible": True,
                "probe_timings": {},
            }
        return {
            "width": 1280,
            "height": 720,
            "frames": 107,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "audio": None,
            "copy_compatible": True,
            "probe_timings": {},
        }

    finalize_calls = []

    async def fake_finalize(raw, base, out, **kwargs):
        finalize_calls.append(kwargs)
        out.write_bytes(b"final-1080p")
        return {
            "postprocess_mode": "encode",
            "postprocess_timings": {"mux_or_encode_s": 0.1},
        }

    monkeypatch.setattr(media, "crop_source", fake_crop)
    monkeypatch.setattr(media, "probe", fake_probe)
    monkeypatch.setattr(media, "finalize", fake_finalize)

    exec_engine = SeedVR2Execution(
        Native034Client(), owner="0" * 32, quarantine=lambda _: None, poll_s=0.001
    )
    composite = SeedVR2Handler(
        None,
        exec_engine,
        engine_identity="standalone-sr-034",
        profile=H3_SR_PROFILE_V3,
        native_single_encode=False,
    )
    handler = SROnlyHandler(composite, storage_id="h3-elm-artifacts-r01")

    payload = {
        "operation": "sr_only",
        "size": "1280x720",
        "nvext": {"fps": 24},
        SOURCE_KEY: {
            "schema_version": 1,
            "storage_id": "h3-elm-artifacts-r01",
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
            "media": {"width": 1280, "height": 720, "frames": 107, "fps": 24, "audio": False},
            "entry": entry,
        },
        SR_PAYLOAD_KEY: {
            "schema_version": 1,
            "profile": H3_SR_PROFILE_V3,
            "base_width": 1280,
            "base_height": 720,
            "output_width": 1920,
            "output_height": 1080,
            "sr_width": 2016,
            "sr_height": 1152,
        },
    }

    writer = BinaryResultWriter(attempt_root)
    token = BINARY_RESULT_WRITER.set(writer)
    try:
        chunks = [
            c
            async for c in handler.generate(
                payload, SimpleNamespace(is_stopped=lambda: False, id=lambda: "req-1")
            )
        ]
    finally:
        BINARY_RESULT_WRITER.reset(token)

    assert len(chunks) == 1 and chunks[0]["status"] == "completed"
    # Pre-crop was invoked for 1280x720 (16:9) -> 7:4 (1260x720, left=10, top=0)
    assert crop_calls == [(10, 0, 1260, 720)]
    assert submit_calls == [("sr-input.mp4", {"width": 2016, "height": 1152, "frames": 107, "seed": 7723})]
    assert finalize_calls[0]["expected_raw_size"] == (2016, 1152)
    assert finalize_calls[0]["expected_base_size"] == (1280, 720)
    assert "require_stream_copy" not in finalize_calls[0]
    assert chunks[0]["super_resolution_timings"]["stages"]["service"] >= 0


def test_encoder_threads_and_preset_env_validation(monkeypatch):
    import importlib

    assert media.ENCODER_THREADS == 16
    assert media.ENCODER_PRESET == "veryfast"

    monkeypatch.setenv("DINGO_VIDEO_SR_ENCODER_THREADS", "24")
    monkeypatch.setenv("DINGO_VIDEO_SR_ENCODER_PRESET", "fast")
    reloaded = importlib.reload(media)
    try:
        assert reloaded.ENCODER_THREADS == 24
        assert reloaded.ENCODER_PRESET == "fast"

        monkeypatch.setenv("DINGO_VIDEO_SR_ENCODER_THREADS", "0")
        with pytest.raises(ValueError, match="DINGO_VIDEO_SR_ENCODER_THREADS"):
            importlib.reload(media)

        monkeypatch.setenv("DINGO_VIDEO_SR_ENCODER_THREADS", "16")
        monkeypatch.setenv("DINGO_VIDEO_SR_ENCODER_PRESET", "bogus")
        with pytest.raises(ValueError, match="DINGO_VIDEO_SR_ENCODER_PRESET"):
            importlib.reload(media)
    finally:
        monkeypatch.delenv("DINGO_VIDEO_SR_ENCODER_THREADS", raising=False)
        monkeypatch.delenv("DINGO_VIDEO_SR_ENCODER_PRESET", raising=False)
        importlib.reload(media)


@pytest.mark.asyncio
async def test_seedvr2_process_argv_omits_removed_ulysses_a2a_permute(monkeypatch, tmp_path):
    """vLLM-Omni >=0.35 removed --no-ulysses-a2a-permute; SeedVR2Process must not pass it."""
    import asyncio
    from dingo.vllm.omni import seedvr2_process as sp

    model_dir = tmp_path / "model"
    work_dir = tmp_path / "work"
    model_dir.mkdir()
    work_dir.mkdir()
    (model_dir / "seedvr2_ema_3b_fp16.safetensors").write_bytes(b"dit")
    (model_dir / "ema_vae_fp16.safetensors").write_bytes(b"vae")

    captured_argv: list[str] = []
    captured_env: dict[str, str] = {}

    class FakeProc:
        returncode = None
        pid = 12345

    async def fake_exec(*argv, **kwargs):
        captured_argv.extend(argv)
        captured_env.update(kwargs.get("env") or {})
        return FakeProc()

    class FakeResp:
        status = 200
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

    class FakeSession:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def get(self, url, **kwargs): return FakeResp()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(sp.aiohttp, "ClientSession", FakeSession)
    monkeypatch.setattr(sp, "native_vllm_omni_supports_single_encode", lambda *a, **kw: False)
    monkeypatch.setattr(sp, "runtime_measurement_source_hashes", lambda **kw: {"ok": "1"})

    proc = sp.SeedVR2Process(
        {
            "model": str(model_dir),
            "work_root": str(work_dir),
            "gpus": 4,
            "engine_identity": "seedvr2-test",
            "profile": H3_SR_PROFILE_V3,
            "image_digest": "registry/repo:tag@" + "sha256:" + "a" * 64,
        }
    )
    await proc.start(None)
    assert "--no-ulysses-a2a-permute" not in captured_argv
    assert "--ulysses-a2a-permute" not in captured_argv
    assert "--ulysses-mode" in captured_argv
    assert captured_argv[captured_argv.index("--ulysses-mode") + 1] == "strict"
    # Native >=0.34/0.35 lets vllm-omni auto-scale clip budget up to 121-frame windows
    # while keeping frame-pixel budget high enough for 2576x1472.
    assert captured_env.get("VLLM_OMNI_SEEDVR2_SHARDED_FRAME_PIXELS") == "3850240"
    assert "VLLM_OMNI_SEEDVR2_SHARDED_CLIP_PIXELS" not in captured_env
    assert "VLLM_OMNI_SEEDVR2_MAX_FRAMES" not in captured_env
    assert "VLLM_OMNI_SEEDVR2_LONG_MAX_WINDOW" not in captured_env


@pytest.mark.parametrize("audio", [True, False])
def test_probe_source_fast_demux_matches_full_decode_and_validates_sr_artifact(
    tmp_path, monkeypatch, audio
):
    import av
    from dingo.video_gateway.adapters.minimax_h3 import MiniMaxH3VideoAdapter
    from dingo.video_gateway.adapters.seedvr2 import SeedVR2VideoAdapter, probe_source
    from tests.video_gateway.test_minimax_h3_adapter import _write_h264_aac_mp4

    sample = tmp_path / f"sr_{'audio' if audio else 'silent'}.mp4"
    _write_h264_aac_mp4(sample, frames=107, width=256, height=256)
    if not audio:
        MiniMaxH3VideoAdapter.__new__(MiniMaxH3VideoAdapter).prepare_artifact(
            sample, {"generate_sound": False}
        )

    full = probe_source(sample, require_cfr=True, decode_frames=True)

    # Strictly verify the fast demux path never falls back to full frame decode.
    real_open = av.open
    open_calls = 0

    class SpyContainer:
        def __init__(self, inner):
            self._inner = inner

        @property
        def streams(self):
            return self._inner.streams

        def demux(self, *args, **kwargs):
            return self._inner.demux(*args, **kwargs)

        def decode(self, *args, **kwargs):
            raise AssertionError("decode_frames=False must not call container.decode()")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._inner.close()

    def spy_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return SpyContainer(real_open(*args, **kwargs))

    with monkeypatch.context() as mp:
        mp.setattr(av, "open", spy_open)
        fast = probe_source(sample, require_cfr=True, decode_frames=False)
    assert open_calls == 1
    assert fast == full
    assert fast == {"width": 256, "height": 256, "frames": 107, "fps": 24, "audio": audio}

    adapter = SeedVR2VideoAdapter.__new__(SeedVR2VideoAdapter)
    normalized = {
        "width": 256,
        "height": 256,
        "fps": 24,
        "num_frames": 107,
        "generate_sound": audio,
    }
    validated = adapter.validate_artifact(sample, normalized)
    assert validated == {
        "container": "mp4",
        "width": 256,
        "height": 256,
        "frames": 107,
        "fps": 24,
        "audio": audio,
        "duration_s": 107 / 24,
    }

    # Negative: wrong frame count / geometry / audio presence rejected
    with pytest.raises(RuntimeError, match="does not match"):
        adapter.validate_artifact(sample, {**normalized, "num_frames": 124})
    with pytest.raises(RuntimeError, match="does not match"):
        adapter.validate_artifact(sample, {**normalized, "generate_sound": not audio})

    # Negative: truncated MP4 rejected
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42")
    with pytest.raises(Exception):
        probe_source(broken, decode_frames=False)


def test_probe_source_fast_demux_falls_back_when_format_metadata_missing(
    tmp_path, monkeypatch
):
    import av
    from dingo.video_gateway.adapters.seedvr2 import probe_source
    from tests.video_gateway.test_minimax_h3_adapter import _write_h264_aac_mp4

    sample = tmp_path / "fallback.mp4"
    _write_h264_aac_mp4(sample, frames=107, width=256, height=256)
    expected = probe_source(sample, decode_frames=True)

    real_open = av.open
    open_calls = 0

    def fake_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        c = real_open(*args, **kwargs)
        if open_calls > 1:
            return c
        v = c.streams.video[0]
        proxy_v = SimpleNamespace(
            width=v.width,
            height=v.height,
            average_rate=v.average_rate,
            codec_context=SimpleNamespace(name=v.codec_context.name, format=None),
        )

        class Streams:
            video = [proxy_v]
            audio = c.streams.audio

            def __len__(self):
                return len(c.streams)

        class ProxyContainer:
            streams = Streams()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                c.close()

        return ProxyContainer()

    monkeypatch.setattr(av, "open", fake_open)
    assert probe_source(sample, decode_frames=False) == expected
    assert open_calls == 2
