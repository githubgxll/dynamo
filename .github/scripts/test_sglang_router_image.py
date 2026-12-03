# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


renderer = load_module("router_renderer", ROOT / "container/render.py")
exporter = load_module(
    "router_exporter", ROOT / "container/deps/sglang/export_router.py"
)


def arguments(framework="sglang", **kwargs):
    values = dict(
        framework=framework,
        target="router",
        device="cuda",
        platform="amd64",
        cuda_version="13.0",
        make_efa=False,
        builder_image="",
        variant="",
    )
    values.update(kwargs)
    return argparse.Namespace(**values)


def render(framework="sglang", target="router"):
    args = arguments(framework, target=target)
    renderer.validate_args(args)
    context = yaml.safe_load(
        (ROOT / "container/context.yaml").read_text(encoding="utf-8")
    )
    template = renderer._make_jinja_env(ROOT / "container").get_template(
        "Dockerfile.template"
    )
    return template.render(context=context, **renderer._render_context(args, context))


def test_sglang_router_does_not_inherit_framework_layers():
    dockerfile = render()
    final = dockerfile.split(" AS router\n", 1)[1]
    assert "FROM nvcr.io/nvidia/base/ubuntu:noble-20250619 AS router" in dockerfile
    assert "AS pre_runtime" not in dockerfile
    assert "AS dynamo_base" not in dockerfile
    assert "AS reusable_builder_base" not in dockerfile
    assert "COPY --chown=dynamo:0 --from=sglang_router_source" in final
    assert "site-packages /" not in final
    assert "download.pytorch.org/whl/cpu" in final
    assert "check_sglang_router.py" in final
    assert '--features "custom-policy,' in dockerfile


def test_full_runtime_and_native_router_are_preserved():
    assert "FROM ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS pre_runtime" in render(
        target="runtime"
    )
    native = render("dynamo")
    assert "sglang_router_source" not in native
    assert "download.pytorch.org" not in native
    assert '"--dyn-chat-processor", "dynamo"' in native
    assert "stage_aisimulate.py" not in native


def test_sglang_router_stages_aisimulate_for_the_runtime_python():
    builder, final = render().split(
        "FROM nvcr.io/nvidia/base/ubuntu:noble-20250619 AS router", 1
    )
    assert "ARG PYTHON_VERSION" in builder
    assert "ENV VIRTUAL_ENV=/opt/dynamo/build-venv" in builder
    assert (
        'uv venv /opt/dynamo/build-venv --python "${PYTHON_VERSION}" --seed'
        in builder
    )
    assert "container/deps/requirements.aisimulate.txt" in builder
    assert "container/deps/aisimulate-sources.json" in builder
    assert "python /opt/dynamo/container/deps/stage_aisimulate.py" in builder
    assert "/tmp/wheelhouse/aisimulate-*.whl" in final
    assert "--requirement /tmp/wheelhouse/router-extras.txt" in final
    assert "stage_aisimulate.py" not in final


@pytest.mark.parametrize("framework", ["dynamo", "sglang"])
def test_router_builder_checks_standard_protobuf_imports(framework):
    builder, final = render(framework).split(
        "FROM nvcr.io/nvidia/base/ubuntu:noble-20250619 AS router", 1
    )
    assert "libprotobuf-dev" in builder
    assert "PROTOC_INCLUDE=/usr/include" in builder
    assert "${PROTOC_INCLUDE}/google/protobuf/struct.proto" in builder
    assert builder.index("--descriptor_set_out=/tmp/router-trtllm.pb") < builder.index(
        "maturin build"
    )
    assert "libprotobuf-dev" not in final
    assert "PROTOC_INCLUDE=" not in final


@pytest.mark.parametrize("backend", ["trtllm", "sglang"])
def test_actual_sidecar_schemas_compile(tmp_path, backend):
    protoc = os.environ.get("PROTOC") or shutil.which("protoc")
    if not protoc:
        pytest.skip("protoc is needed for the real schema compilation check")
    root = ROOT / "lib/sidecar" / backend / "proto"
    files = (
        sorted(root.glob("openengine/v1/*.proto"))
        if backend == "trtllm"
        else [root / "sglang.proto"]
    )
    output = tmp_path / f"{backend}.pb"
    command = [
        protoc,
        "--experimental_allow_proto3_optional",
        "-I",
        str(root),
        "--include_imports",
        f"--descriptor_set_out={output}",
    ]
    if include := os.environ.get("PROTOC_INCLUDE"):
        command.extend(["-I", include])
    result = subprocess.run(
        [*command, *(str(path) for path in files)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert output.stat().st_size > 0


@pytest.mark.parametrize(
    "kwargs", [{"device": "xpu"}, {"platform": "arm64"}, {"make_efa": True}]
)
def test_router_rejects_unsupported_build_combinations(kwargs):
    with pytest.raises(ValueError, match="router builds require"):
        renderer.validate_args(arguments(**kwargs))


def test_cpu_versions_preserve_upstream_release_and_python_versions():
    versions = {
        "torch": "2.14.1+cu130",
        "torchvision": "0.29.1+cu130",
        "transformers": "5.19.0",
        "tokenizers": "0.23.2",
        "xgrammar": "0.2.7",
    }
    python, cpu = exporter.processor_requirements(versions)
    assert "torch==2.14.1+cpu" in cpu
    assert "torchvision==0.29.1+cpu" in cpu
    assert "xgrammar==0.2.7" in python
    assert all("cu130" not in spec for spec in cpu)
    assert versions["torch"] == "2.14.1+cu130"


def test_missing_tokenizer_dependency_fails_export():
    with pytest.raises(ValueError, match="required packages"):
        exporter.processor_requirements({"torch": "2.14.1+cu130"})


def test_export_preserves_source_data_and_metadata_without_inference_stack(
    tmp_path, monkeypatch
):
    source = tmp_path / "donor"
    package = source / "sglang"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("__version__ = 'test'\n")
    (package / "template.jinja").write_text("{{ messages }}")
    (package / "__pycache__").mkdir()
    (package / "__pycache__/ignored.pyc").write_bytes(b"cache")
    info = source / "sglang-1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: sglang\nVersion: 1\n")
    (info / "LICENSE").write_text("Apache-2.0")
    (source / "libcuda.so").write_bytes(b"must not ship")
    versions = {
        "torch": "2.14.1+cu130",
        "transformers": "5.19.0",
        "tokenizers": "0.23.2",
        "xgrammar": "0.2.7",
    }

    def version(name):
        if name not in versions:
            raise exporter.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(
        exporter.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")),
    )
    monkeypatch.setattr(exporter.metadata, "version", version)
    monkeypatch.setattr(
        exporter.metadata,
        "distribution",
        lambda name: SimpleNamespace(
            version="1",
            files=[Path("sglang-1.dist-info/METADATA")],
            locate_file=lambda p: source / p,
        ),
    )
    output = tmp_path / "export"
    exporter.export(output)
    assert (output / "python/sglang/template.jinja").read_text() == "{{ messages }}"
    assert (output / "python/sglang-1.dist-info/LICENSE").is_file()
    assert not list(output.rglob("*.pyc"))
    assert not list(output.rglob("libcuda.so"))
    assert json.loads((output / "manifest.json").read_text())["sglang"] == "1"


def test_workflow_checks_image_before_pushing():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/dingo-router-ci.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    build = next(step for step in steps if step.get("id") == "image")
    assert build["with"]["push"] == "${{ matrix.docker_target != 'router' }}"
    verify = next(
        step for step in steps if step["name"] == "Verify and publish router image"
    )
    command = verify["run"]
    assert (
        command.index("8589934592")
        < command.index("check_sglang_router.py")
        < command.index("docker push")
    )
    assert "--network none" in command


@pytest.mark.skipif(os.name != "posix", reason="image entrypoint runs on Linux")
@pytest.mark.parametrize(
    "args", [[], ["--http-port", "9000"], ["--service-name", "name with spaces"]]
)
def test_entrypoint_passes_frontend_arguments(tmp_path, args):
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    entrypoint = ROOT / "container/deps/sglang/router-entrypoint.sh"
    result = subprocess.run(
        ["/bin/sh", str(entrypoint), *args],
        env={**os.environ, "PATH": str(tmp_path)},
        check=True,
        capture_output=True,
        text=True,
    )
    expected = args or ["--dyn-chat-processor", "sglang"]
    assert result.stdout.splitlines() == ["-m", "dingo.frontend", *expected]


@pytest.mark.skipif(os.name != "posix", reason="image entrypoint runs on Linux")
def test_entrypoint_preserves_full_executable_command():
    entrypoint = ROOT / "container/deps/sglang/router-entrypoint.sh"
    result = subprocess.run(
        ["/bin/sh", str(entrypoint), "/usr/bin/printf", "%s\\n", "name with spaces"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == "name with spaces\n"
