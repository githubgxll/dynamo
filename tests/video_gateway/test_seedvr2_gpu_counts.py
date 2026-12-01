# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SR worker admission for supported GPU counts."""

import pytest

from dingo.common.video_super_resolution import H3_SR_PROFILE_V3
from dingo.vllm.omni.seedvr2_process import SeedVR2Process


@pytest.mark.parametrize("count", [4, 8])
def test_v3_shared_gpu_admission(tmp_path, monkeypatch, count):
    monkeypatch.delenv("DINGO_VIDEO_SEEDVR2_CUDA_VISIBLE_DEVICES", raising=False)
    for name in ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors"):
        (tmp_path / name).touch()
    process = SeedVR2Process({
        "model": str(tmp_path), "work_root": str(tmp_path / "work"),
        "gpus": count, "engine_identity": "test", "profile": H3_SR_PROFILE_V3,
        "image_digest": "example/image@sha256:" + "a" * 64,
    })
    assert process.config["gpus"] == count


@pytest.mark.parametrize("count", [True, 0, 2, 3, 6, 16, "4"])
def test_v3_unsupported_gpu_count_rejected(tmp_path, count):
    with pytest.raises(ValueError):
        SeedVR2Process({
            "model": str(tmp_path), "work_root": str(tmp_path / "work"),
            "gpus": count, "engine_identity": "test", "profile": H3_SR_PROFILE_V3,
            "image_digest": "example/image@sha256:" + "a" * 64,
        })
