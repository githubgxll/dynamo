# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export SGLang's Python package, not its inference environment.

Run this in the configured SGLang donor image. Parser/tokenizer versions come
from that image; torch/vision/audio use the corresponding CPU wheel releases.
The donor is a build input only and contributes no layers to the final image.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import shutil
from pathlib import Path

# SGLang imports utilities, configs and media types even for text processing.
# Keep the real libraries instead of mocking GPU modules or changing parsers.
# Only installed members are exported: different SGLang versions have different
# dependencies. The final-stage import/behavior check catches missing members.
PROCESSOR_PACKAGES = (
    "aiohttp",
    "blake3",
    "cachetools",
    "cloudpickle",
    "dill",
    "einops",
    "fastapi",
    "gguf",
    "huggingface-hub",
    "interegular",
    "jinja2",
    "jsonschema",
    "lm-format-enforcer",
    "mistral-common",
    "msgpack",
    "msgspec",
    "numpy",
    "nvidia-ml-py",
    "openai",
    "orjson",
    "outlines",
    "partial-json-parser",
    "pillow",
    "prometheus-client",
    "psutil",
    "pybase64",
    "pydantic",
    "pyzmq",
    "regex",
    "requests",
    "scipy",
    "sentencepiece",
    "setproctitle",
    "setuptools",
    "tiktoken",
    "tokenizers",
    "transformers",
    "triton",
    "typing-extensions",
    "uvicorn",
    "uvloop",
    "xgrammar",
    "zstandard",
)
CPU_PACKAGES = ("torch", "torchvision", "torchaudio")
REQUIRED_PACKAGES = {"transformers", "tokenizers", "xgrammar", "torch"}


def processor_requirements(
    versions: dict[str, str],
) -> tuple[list[str], list[str]]:
    missing = REQUIRED_PACKAGES - versions.keys()
    if missing:
        raise ValueError(f"SGLang donor lacks required packages: {sorted(missing)}")
    python = [
        f"{name}=={versions[name]}" for name in PROCESSOR_PACKAGES if name in versions
    ]
    cpu = [
        f"{name}=={versions[name].split('+', 1)[0]}+cpu"
        for name in CPU_PACKAGES
        if name in versions
    ]
    return python, cpu


def export(output: Path) -> None:
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise RuntimeError("Cannot locate the configured SGLang Python package")
    package = Path(spec.origin).parent
    output.mkdir(parents=True, exist_ok=False)
    python_dir = output / "python"
    shutil.copytree(
        package,
        python_dir / "sglang",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    dist = metadata.distribution("sglang")
    # Preserve version metadata and bundled licenses, including editable installs.
    metadata_dir = next(
        Path(dist.locate_file(file)).parent
        for file in dist.files or ()
        if Path(file).name == "METADATA"
        and Path(file).parent.name.endswith(".dist-info")
    )
    shutil.copytree(metadata_dir, python_dir / metadata_dir.name)
    versions = {}
    for name in (*PROCESSOR_PACKAGES, *CPU_PACKAGES):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    requirements, cpu = processor_requirements(versions)
    (output / "requirements.txt").write_text("\n".join(requirements) + "\n")
    (output / "cpu-requirements.txt").write_text("\n".join(cpu) + "\n")
    manifest = {"sglang": dist.version, "donor_versions": versions, "cpu_wheels": cpu}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args().output)
