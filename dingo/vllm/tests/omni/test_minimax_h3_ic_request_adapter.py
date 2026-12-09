# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the unified AsyncOmni MiniMax-H3 IC request adapter and output passthrough."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import numpy as np
import pytest

from dingo.common.configuration.groups.runtime_args import DynamoRuntimeArgGroup
from dingo.common.protocols.video_protocol import NvCreateVideoRequest
from dingo.common.video_result_file import BINARY_RESULT_WRITER, BinaryResultWriter
from dingo.video_gateway.adapters.h3_ic import ICVideoAdapter
from dingo.video_gateway.config import parse_config
from dingo.vllm.omni.args import OmniArgGroup, OmniConfig
from dingo.vllm.omni.base_handler import BaseOmniHandler
from dingo.vllm.omni.h3_video_handler import H3VideoHandler
from dingo.vllm.omni.output_formatter import DiffusionFormatter
from dingo.vllm.omni.request_adapters import create_request_adapter
from dingo.vllm.omni.request_adapters.minimax_h3_ic import (
    IC_DEFAULT_SEED,
    IC_ENVELOPE_TYPE,
    MiniMaxH3ICRequestAdapter,
)
from dingo.common.utils.output_modalities import RequestType


def _parse_omni_config(argv: list[str], *, model: str = "/models/test") -> OmniConfig:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    DynamoRuntimeArgGroup().add_arguments(parser)
    OmniArgGroup().add_arguments(parser)
    args = parser.parse_args(argv)
    cfg = OmniConfig.from_cli_args(args)
    cfg.model = model
    cfg.engine_args = SimpleNamespace(
        trust_remote_code=False,
        disable_log_stats=True,
        tensor_parallel_size=1,
    )
    cfg.validate()
    return cfg


def _make_mp4(path: Path, *, width: int = 128, height: int = 96, frames: int = 6) -> bytes:
    with av.open(str(path), "w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for idx in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((height, width, 3), (idx * 30) % 255, dtype=np.uint8),
                format="rgb24",
            )
            frame.pts = idx
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path.read_bytes()


def _make_ic_task_tree(tmp_path: Path, *, storage_id: str = "test-store"):
    task_root = tmp_path / "deployments" / "d1" / "pools" / "ic-pool" / "tasks" / "video-1"
    inputs_dir = task_root / "inputs"
    attempt_root = task_root / "attempts" / "1-abc"
    inputs_dir.mkdir(parents=True)
    attempt_root.mkdir(parents=True)

    mp4_path = inputs_dir / "source.mp4"
    mp4_bytes = _make_mp4(mp4_path)
    mp4_sha = hashlib.sha256(mp4_bytes).hexdigest()
    manifest = [
        {
            "ordinal": 0,
            "path": "inputs/source.mp4",
            "content_type": "video/mp4",
            "bytes": len(mp4_bytes),
            "sha256": mp4_sha,
            "width": 1344,
            "height": 768,
            "frames": 124,
            "fps": 24,
            "audio": True,
        }
    ]
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (task_root / "input-manifest.json").write_bytes(manifest_bytes)
    return task_root, attempt_root, mp4_path, manifest


def _ic_pool(tmp_path: Path):
    cfg = parse_config(
        {
            "schema_version": 1,
            "deployment_id": "test-deploy",
            "runtime": {},
            "http": {},
            "task_store": {"kind": "memory"},
            "artifact_store": {"kind": "filesystem", "root": str(tmp_path / "artifacts")},
            "pools": [
                {
                    "pool_id": "ic-pool",
                    "served_models": ["h3-ic"],
                    "backend_model": "h3-ic",
                    "backend_target": "dyn://h3-ic.backend.generate",
                    "execution_mode": "detached",
                    "adapter": {
                        "name": "h3_ic",
                        "workflow": "regenerate_ic",
                        "storage_id": "test-store",
                    },
                    "scheduling": {"worker_capacity": 1},
                }
            ],
        }
    )
    return cfg.pools_by_id["ic-pool"]


def test_ic_args_parse_and_h3_default_isolation():
    # 1. Standard H3 worker omits all new diffusion kwargs so AsyncOmni kwargs stay identical.
    h3_cfg = _parse_omni_config(
        [
            "--request-adapter",
            "minimax_h3",
            "--request-adapter-workflow",
            "fl2va",
            "--detached-video-task-root",
            "/artifacts",
            "--max-num-seqs",
            "1",
        ],
        model="/models/h3",
    )
    assert h3_cfg.diffusion.additional_config is None
    assert h3_cfg.diffusion.diffusion_load_format is None
    assert h3_cfg.diffusion.hsdp_weight_load_strategy is None
    assert h3_cfg.diffusion.host_weight_runtime_mode is None

    h3_kwargs = BaseOmniHandler._build_omni_kwargs(object.__new__(BaseOmniHandler), h3_cfg)
    for key in (
        "additional_config",
        "diffusion_load_format",
        "hsdp_weight_load_strategy",
        "host_weight_runtime_mode",
    ):
        assert key not in h3_kwargs

    # 2. IC worker parses and forwards all 4 diffusion kwargs cleanly.
    ic_additional = {
        "ic_dit_attention_backend": "FLASH_ATTN_3_HUB",
        "ic_denoise_profile": "up2-skip-k50",
        "ic_input_profile": "rgb8-window17",
        "ic_fast_frame_transport": "rgb8",
        "ic_startup_profile": "threads4-init",
        "ic_vae_profile": "fast",
        "ic_audio_vae_path": "/models/ic/_extras/audio_vae",
    }
    ic_cfg = _parse_omni_config(
        [
            "--request-adapter",
            "minimax_h3_ic",
            "--request-adapter-workflow",
            "regenerate_ic",
            "--detached-video-task-root",
            "/artifacts",
            "--max-num-seqs",
            "1",
            "--diffusion-load-format",
            "default",
            "--hsdp-weight-load-strategy",
            "full",
            "--host-weight-runtime-mode",
            "disabled",
            "--diffusion-additional-config",
            json.dumps(ic_additional),
        ],
        model="/models/ic",
    )
    assert ic_cfg.request_adapter == "minimax_h3_ic"
    assert ic_cfg.request_adapter_workflow == "regenerate_ic"
    ic_kwargs = BaseOmniHandler._build_omni_kwargs(object.__new__(BaseOmniHandler), ic_cfg)
    assert ic_kwargs["diffusion_load_format"] == "default"
    assert ic_kwargs["hsdp_weight_load_strategy"] == "full"
    assert ic_kwargs["host_weight_runtime_mode"] == "disabled"
    assert ic_kwargs["additional_config"] == ic_additional


def test_ic_args_validation_rejects_bad_workflow_or_capacity():
    with pytest.raises(ValueError, match="regenerate_ic"):
        _parse_omni_config(
            [
                "--request-adapter",
                "minimax_h3_ic",
                "--request-adapter-workflow",
                "fl2va",
            ],
            model="/models/ic",
        )

    with pytest.raises(ValueError, match="max-num-seqs 1"):
        _parse_omni_config(
            [
                "--request-adapter",
                "minimax_h3_ic",
                "--request-adapter-workflow",
                "regenerate_ic",
                "--max-num-seqs",
                "2",
            ],
            model="/models/ic",
        )


@pytest.mark.asyncio
async def test_gateway_to_ic_adapter_roundtrip_and_zero_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("DINGO_H3_IC_STORAGE_ID", "test-store")
    task_root, attempt_root, mp4_path, manifest = _make_ic_task_tree(tmp_path)
    pool = _ic_pool(tmp_path)
    assert pool.adapter.compatibility_version == "dingo-h3-ic-omni-v1"

    gw_adapter = ICVideoAdapter(pool)
    normalized = {
        "operation": "sr_only",
        "public_model": "minimax-h3",
        "backend_model": "h3-ic",
        "workflow": "sr_only",
        "width": 2560,
        "height": 1440,
        "aspect_ratio": "16:9",
        "fps": 24,
        "num_frames": 124,
        "seconds": 124 / 24,
        "generate_sound": True,
        "source_media": {"width": 1344, "height": 768, "frames": 124, "fps": 24, "audio": True},
        "ic_geometry": {
            "schema_version": 1,
            "profile": "minimax_h3_seedvr2.v3",
            "base_width": 1344,
            "base_height": 768,
            "output_width": 2560,
            "output_height": 1440,
            "sr_width": 2576,
            "sr_height": 1472,
        },
        "ic_caption": "Preserve water pouring faithfully.\n",
    }
    payload = gw_adapter.build_worker_payload(normalized, manifest, task_root)
    parsed = NvCreateVideoRequest(**payload)
    assert parsed.model == "h3-ic"
    assert parsed.size == "2560x1440"
    assert parsed.nvext.seed == IC_DEFAULT_SEED
    envelope = json.loads(parsed.input_reference)
    assert envelope["type"] == IC_ENVELOPE_TYPE
    assert envelope["tier"] == "1440p"
    assert envelope["geometry"] == {
        "version": 1,
        "source": [1344, 768],
        "internal": [2576, 1472],
        "delivery": [2560, 1440],
        "crop": [8, 16, 2560, 1440],
        "audio": True,
    }

    worker_adapter = create_request_adapter(
        "minimax_h3_ic",
        "regenerate_ic",
        str(tmp_path / "media"),
        1024 * 1024,
        additional_config={"ic_denoise_profile": "up2-skip-k50"},
    )
    assert isinstance(worker_adapter, MiniMaxH3ICRequestAdapter)
    assert worker_adapter.denoise_steps == 2
    assert worker_adapter.denoise_sampler == "up2_skip"

    writer = BinaryResultWriter(attempt_root)
    token = BINARY_RESULT_WRITER.set(writer)
    try:
        ref = await worker_adapter.load_reference(parsed, None, None)
    finally:
        BINARY_RESULT_WRITER.reset(token)

    # Zero-copy: points directly to the immutable PVC input file.
    assert ref.source_path == mp4_path.resolve()
    assert not (attempt_root / "source.mp4").exists()

    sp = SimpleNamespace(
        width=0,
        height=0,
        num_frames=0,
        fps=0,
        seed=0,
        num_inference_steps=0,
        guidance_scale=0.0,
        num_outputs_per_prompt=0,
        extra_args={},
    )
    base_inputs = SimpleNamespace(
        prompt={"prompt": parsed.prompt},
        sampling_params_list=[sp],
        fps=16,
    )
    inputs = worker_adapter.build_engine_inputs(parsed, ref, lambda req, image=None: base_inputs)
    assert inputs.prompt["multi_modal_data"] == {"source_video": str(mp4_path.resolve())}
    assert sp.width == 2560 and sp.height == 1440
    assert sp.num_frames == 124 and sp.fps == 24
    assert sp.seed == IC_DEFAULT_SEED
    assert sp.num_inference_steps == 2
    assert sp.guidance_scale == 1.0
    assert sp.extra_args["regenerate_sampler"] == "up2_skip"
    assert sp.extra_args["sharp"] == 1.0
    assert sp.extra_args["ic_vae_profile"] == "fast"
    assert sp.extra_args["ic_delivery_geometry"] == envelope["geometry"]


@pytest.mark.asyncio
async def test_ic_adapter_rejects_tampered_source_and_storage_mismatch(tmp_path):
    task_root, attempt_root, mp4_path, manifest = _make_ic_task_tree(tmp_path)
    pool = _ic_pool(tmp_path)
    gw_adapter = ICVideoAdapter(pool)
    normalized = {
        "operation": "sr_only",
        "public_model": "minimax-h3",
        "backend_model": "h3-ic",
        "workflow": "sr_only",
        "width": 2560,
        "height": 1440,
        "aspect_ratio": "16:9",
        "fps": 24,
        "num_frames": 124,
        "seconds": 124 / 24,
        "generate_sound": True,
        "source_media": {"width": 1344, "height": 768, "frames": 124, "fps": 24, "audio": True},
        "ic_geometry": {
            "schema_version": 1,
            "profile": "minimax_h3_seedvr2.v3",
            "base_width": 1344,
            "base_height": 768,
            "output_width": 2560,
            "output_height": 1440,
            "sr_width": 2576,
            "sr_height": 1472,
        },
        "ic_caption": "caption",
    }
    parsed = NvCreateVideoRequest(**gw_adapter.build_worker_payload(normalized, manifest, task_root))

    wrong_storage = MiniMaxH3ICRequestAdapter(storage_id="other-store")
    token = BINARY_RESULT_WRITER.set(BinaryResultWriter(attempt_root))
    try:
        with pytest.raises(ValueError, match="storage/schema"):
            await wrong_storage.load_reference(parsed, None, None)

        # Corrupt source bytes on disk and confirm SHA verification catches it.
        mp4_path.write_bytes(b"X" * mp4_path.stat().st_size)
        good_adapter = MiniMaxH3ICRequestAdapter(storage_id="test-store")
        with pytest.raises(ValueError, match="checksum mismatch"):
            await good_adapter.load_reference(parsed, None, None)
    finally:
        BINARY_RESULT_WRITER.reset(token)


@pytest.mark.asyncio
async def test_output_formatter_preencoded_mp4_passthrough(tmp_path):
    mp4_bytes = _make_mp4(tmp_path / "encoded.mp4", frames=5)
    attempt_root = tmp_path / "attempt"
    attempt_root.mkdir()
    formatter = DiffusionFormatter(
        model_name="h3-ic",
        media_fs=None,
        media_http_url=None,
        default_fps=24,
    )
    formatter._video_encoder = MagicMock()

    stage_output = SimpleNamespace(
        images=[mp4_bytes],
        multimodal_output={"metadata": {"minimax_h3_ic": {"denoise_profile": "up2-skip-k50"}}},
        metrics={"stage_metrics": {"0": {"stage_gen_time_ms": 61029.0}}},
        stage_durations=None,
    )
    writer = BinaryResultWriter(attempt_root)
    token = BINARY_RESULT_WRITER.set(writer)
    try:
        result = await formatter.format(
            stage_output,
            "req-ic-1",
            request_type=RequestType.VIDEO_GENERATION,
            fps=24,
            response_format="b64_json",
            output_format="mp4",
        )
    finally:
        BINARY_RESULT_WRITER.reset(token)

    formatter._video_encoder.encode.assert_not_called()
    assert result["status"] == "completed"
    assert result["output_num_frames"] == 5
    assert result["super_resolution_timings"] == {
        "schema_version": 1,
        "unit": "seconds",
        "stages": {"service": pytest.approx(61.029)},
    }
    artifact = result["data"][0]["artifact"]
    assert (attempt_root / artifact["filename"]).read_bytes() == mp4_bytes

    # Non-MP4 bytes must fail closed.
    bad_stage = SimpleNamespace(images=[b"not-an-mp4-payload"], multimodal_output={}, metrics={})
    token = BINARY_RESULT_WRITER.set(BinaryResultWriter(attempt_root))
    try:
        bad = await formatter.format(
            bad_stage,
            "req-ic-bad",
            request_type=RequestType.VIDEO_GENERATION,
            fps=24,
            response_format="b64_json",
            output_format="mp4",
        )
    finally:
        BINARY_RESULT_WRITER.reset(token)
    assert bad["status"] == "failed"
    assert "valid MP4" in bad["error"]


def test_h3_video_handler_ic_failure_stage_quarantines_oom():
    handler = H3VideoHandler(MagicMock(), failure_stage="super_resolution")
    failure = handler._record_failure(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert failure["reason"] == "resource_exhausted"
    assert failure["stage"] == "super_resolution"
    assert handler.quarantined is True


def test_h3_video_handler_classifies_nccl_cuda_oom_and_distributed_vae_oom():
    nccl_oom = (
        "NCCL error in: /__w/pytorch/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp:3888, "
        "unhandled cuda error, NCCL version 2.30.7\n"
        "ncclUnhandledCudaError: Call to CUDA function failed.\n"
        "Last error:\n"
        "Cuda failure 2 'out of memory'"
    )
    h1 = H3VideoHandler(MagicMock(), failure_stage="super_resolution")
    f1 = h1._record_failure(RuntimeError(nccl_oom))
    assert f1["reason"] == "resource_exhausted"
    assert f1["stage"] == "super_resolution"
    assert h1.quarantined is True

    h2 = H3VideoHandler(MagicMock(), failure_stage="super_resolution")
    f2 = h2._record_failure(RuntimeError("Distributed VAE decode failed: another rank ran out of memory"))
    assert f2["reason"] == "resource_exhausted"
    assert f2["stage"] == "super_resolution"
    assert h2.quarantined is True

    h3 = H3VideoHandler(MagicMock(), failure_stage="super_resolution")
    f3 = h3._record_failure(RuntimeError("NCCL error in: ProcessGroupNCCL.cpp: communicator aborted"))
    assert f3["reason"] == "engine_unavailable"
    assert f3["stage"] == "super_resolution"
    assert h3.quarantined is True


def test_ic_video_adapter_validate_artifact_returns_media_dict(tmp_path, monkeypatch):
    import dingo.video_gateway.adapters.h3_ic as h3_ic_mod

    pool = _ic_pool(tmp_path)
    gw_adapter = ICVideoAdapter(pool)
    called = {}

    def fake_probe(path, *, require_cfr=False):
        called["path"] = path
        called["require_cfr"] = require_cfr
        return {"width": 2560, "height": 1440, "frames": 124, "fps": 24, "audio": True}

    monkeypatch.setattr(h3_ic_mod, "probe_source", fake_probe)
    normalized = {
        "width": 2560,
        "height": 1440,
        "fps": 24,
        "num_frames": 124,
        "generate_sound": True,
    }
    media = gw_adapter.validate_artifact(tmp_path / "out.mp4", normalized)
    assert called["require_cfr"] is True
    assert media == {
        "container": "mp4",
        "width": 2560,
        "height": 1440,
        "frames": 124,
        "fps": 24,
        "audio": True,
        "duration_s": 124 / 24,
    }
    needs_proc, inspected = gw_adapter.inspect_artifact_for_publication(
        tmp_path / "out.mp4", normalized
    )
    assert needs_proc is False
    assert inspected == media
