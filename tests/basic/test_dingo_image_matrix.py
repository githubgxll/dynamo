# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / ".github/scripts/prepare_dingo_image_matrix.py"
SPEC = importlib.util.spec_from_file_location("prepare_dingo_image_matrix", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare_dingo_image_matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_dingo_image_matrix)


def load_repository_inputs() -> tuple[dict, dict]:
    config = prepare_dingo_image_matrix.load_config(
        REPO_ROOT / ".github/dingo-images.json"
    )
    with (REPO_ROOT / "container/context.yaml").open(encoding="utf-8") as context_file:
        context = yaml.safe_load(context_file)
    return config, context


def test_framework_tags_use_context_runtime_image_tags() -> None:
    config, context = load_repository_inputs()
    matrix = prepare_dingo_image_matrix.build_matrix(config, "a" * 40, "all")
    images = {entry["framework"]: entry["image"] for entry in matrix}

    for framework in ("vllm", "sglang"):
        runtime_tag = context[framework]["cuda13.0"]["runtime_image_tag"]
        if framework == "sglang":
            runtime_tag += "-router"
        assert images[framework].endswith(f":{runtime_tag}-aaaaaaaaaaaa")

    dynamo_targets = {
        entry["docker_target"] for entry in matrix if entry["framework"] == "dynamo"
    }
    assert dynamo_targets == {"router", "runtime"}


def test_sglang_router_skips_cuda_builder() -> None:
    config, _ = load_repository_inputs()
    (entry,) = prepare_dingo_image_matrix.build_matrix(config, "a" * 40, "configured")
    assert entry["framework"] == "sglang"
    assert entry["render_target"] == entry["docker_target"] == "router"
    assert entry["builder_image"] == ""


def test_sglang_runtime_and_router_can_be_built_together() -> None:
    config, context = load_repository_inputs()
    config["images"] = [
        {
            "framework": "sglang",
            "enabled": True,
            "repository": "ai-dingo-sglang",
            "docker_target": target,
        }
        for target in ("router", "pre_runtime")
    ]
    router, runtime = prepare_dingo_image_matrix.build_matrix(
        config, "a" * 40, "configured"
    )
    assert router["image"] != runtime["image"]
    assert runtime["render_target"] == "runtime"
    assert runtime["docker_target"] == "pre_runtime"
    assert runtime["builder_image"]
    tag = context["sglang"]["cuda13.0"]["runtime_image_tag"]
    assert runtime["image"].endswith(f":{tag}-aaaaaaaaaaaa")


if __name__ == "__main__":
    test_framework_tags_use_context_runtime_image_tags()
