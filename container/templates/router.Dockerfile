{#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#}
# === BEGIN templates/router.Dockerfile ===
#######################################################
######## CPU Dingo frontend / SGLang processor ########
#######################################################

{% if framework == "sglang" %}
# The large framework image supplies the exact parser/tokenizer source and
# version manifest only. Never inherit it or copy its site-packages wholesale.
FROM ${RUNTIME_IMAGE}:${RUNTIME_IMAGE_TAG} AS sglang_router_source
RUN --mount=type=bind,source=container/deps/sglang/export_router.py,target=/tmp/export_router.py,ro \
    python3 /tmp/export_router.py --output /opt/sglang-router-export
{% endif %}

# This builder intentionally does not inherit dynamo_base or the reusable CUDA
# Builder. It builds a text-only ai-dingo-runtime wheel with the Rust crate's
# default features disabled, which excludes KVBM, CUDA, NIXL and UCX.
FROM rust:1.96.1-slim-bookworm AS router_wheel_builder

ARG CARGO_BUILD_JOBS

ENV CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-16} \
    CARGO_TARGET_DIR=/opt/dynamo/target \
    PROTOC=/usr/bin/protoc \
    PROTOC_INCLUDE=/usr/include \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_HTTP_TIMEOUT=300 \
    UV_HTTP_RETRIES=5

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    rm -rf /var/cache/apt/archives/partial/* && \
    apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        cmake \
        curl \
        git \
        libclang-dev \
        libprotobuf-dev \
        patchelf \
        pkg-config \
        protobuf-compiler \
        python3-dev \
        python3-venv && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.7 /uv /uvx /usr/local/bin/

WORKDIR /opt/dynamo

{% if framework == "sglang" %}
# AISimulate contains Python bindings; build/download its wheel for the same
# interpreter as the final router rather than Debian's system Python 3.11.
ARG PYTHON_VERSION
ENV VIRTUAL_ENV=/opt/dynamo/build-venv \
    PATH=/opt/dynamo/build-venv/bin:${PATH}
{% endif %}

# Keep build-tool installation before application sources so it remains a
# reusable image layer when only Dingo Python/Rust source changes.
COPY .cargo/ /opt/dynamo/.cargo/
COPY Cargo.toml Cargo.lock rust-toolchain.toml pyproject.toml README.md LICENSE hatch_build.py /opt/dynamo/

RUN --mount=type=cache,target=/root/.cache/uv,sharing=shared \
{% if framework == "sglang" %}
    uv venv /opt/dynamo/build-venv --python "${PYTHON_VERSION}" --seed && \
{% else %}
    uv venv /opt/dynamo/build-venv --python python3 && \
{% endif %}
    uv pip install --python /opt/dynamo/build-venv/bin/python 'maturin>=1.0,<2.0'

COPY lib/ /opt/dynamo/lib/
COPY dingo/ /opt/dynamo/dingo/
{% if framework == "sglang" %}
# Cargo resolves all workspace members, including custom policy examples.
COPY examples/router/custom-policy-example/ /opt/dynamo/examples/router/custom-policy-example/
COPY deploy/inference-gateway/ext-proc/ /opt/dynamo/deploy/inference-gateway/ext-proc/
COPY deploy/inference-gateway/sidecar/ /opt/dynamo/deploy/inference-gateway/sidecar/
{% endif %}

# The sidecar stubs imported by the Python binding use Protobuf well-known
# types. Debian ships those schemas in libprotobuf-dev, not protobuf-compiler.
# Check the actual contracts before spending time compiling Rust.
RUN protoc --version && \
    test -f "${PROTOC_INCLUDE}/google/protobuf/struct.proto" && \
    protoc --experimental_allow_proto3_optional \
        -I "${PROTOC_INCLUDE}" -I lib/sidecar/trtllm/proto \
        --include_imports --descriptor_set_out=/tmp/router-trtllm.pb \
        lib/sidecar/trtllm/proto/openengine/v1/*.proto && \
    protoc --experimental_allow_proto3_optional \
        -I "${PROTOC_INCLUDE}" -I lib/sidecar/sglang/proto \
        --include_imports --descriptor_set_out=/tmp/router-sglang.pb \
        lib/sidecar/sglang/proto/sglang.proto

{% if framework == "sglang" %}
# Keep the exact AISimulate pin even when the general package mirror lacks its
# nightly: reuse the runtime's NVIDIA wheel / checksum-pinned source fallback.
COPY container/deps/stage_aisimulate.py container/deps/aisimulate-sources.json container/deps/requirements.aisimulate.txt /opt/dynamo/container/deps/
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=shared \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=shared \
    --mount=type=cache,target=/opt/dynamo/target,sharing=shared \
    --mount=type=cache,target=/root/.cache/uv,sharing=shared \
    python /opt/dynamo/container/deps/stage_aisimulate.py
{% endif %}

RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=shared \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=shared \
    --mount=type=cache,target=/opt/dynamo/target,sharing=shared \
    --mount=type=cache,target=/root/.cache/uv,sharing=shared \
    uv build --wheel --out-dir /opt/dynamo/dist && \
{% if framework == "sglang" %}
    python3 -c 'import tomllib; p=tomllib.load(open("pyproject.toml", "rb")); print("\n".join(d for d in p["project"]["dependencies"] if d.startswith("aisimulate")))' > /opt/dynamo/dist/router-extras.txt && \
{% endif %}
    cd /opt/dynamo/lib/bindings/python && \
    /opt/dynamo/build-venv/bin/maturin build \
        --release \
        --locked \
        --no-default-features \
{% if framework == "sglang" %}
        --features "custom-policy,kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,nvtx" \
{% endif %}
        --out /opt/dynamo/dist


FROM nvcr.io/nvidia/base/ubuntu:noble-20250619 AS router

ARG PYTHON_VERSION

USER root

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    rm -rf /var/cache/apt/archives/partial/* && \
    apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates \
        libgcc-s1 \
        libstdc++6 \
{% if framework == "sglang" %}
        libgomp1 \
        libjemalloc2 \
{% endif %}
        python${PYTHON_VERSION}-venv && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/bin/python3

# UID 1000 and group 0 work with the common Kubernetes/OpenShift security
# context while keeping the runtime non-root.
RUN userdel -r ubuntu >/dev/null 2>&1 || true && \
    useradd -m -s /bin/bash -g 0 dynamo && \
    [ "$(id -u dynamo)" -eq 1000 ] && \
    mkdir -p /home/dynamo/.cache/huggingface /home/dynamo/.cache/uv /opt/dynamo /workspace && \
    chown -R dynamo:0 /home/dynamo /opt/dynamo /workspace && \
    chmod -R g+w /home/dynamo /opt/dynamo /workspace

ENV HOME=/home/dynamo \
    HF_HOME=/home/dynamo/.cache/huggingface \
    VIRTUAL_ENV=/opt/dynamo/venv \
    PATH=/opt/dynamo/venv/bin:/usr/local/bin:${PATH} \
    PYTHONUNBUFFERED=1

USER dynamo
WORKDIR /workspace

{% if framework == "sglang" %}
COPY --chown=dynamo:0 --from=sglang_router_source /opt/sglang-router-export/python/ /opt/dynamo/sglang/
COPY --chown=dynamo:0 --from=sglang_router_source /opt/sglang-router-export/manifest.json /opt/dynamo/sglang-router-manifest.json
COPY --chown=dynamo:0 container/deps/sglang/check_router.py /opt/dynamo/check_sglang_router.py
COPY --chown=dynamo:0 --chmod=755 container/deps/sglang/router-entrypoint.sh /opt/dynamo/router-entrypoint.sh
ENV DYN_CHAT_PROCESSOR=sglang

RUN --mount=type=bind,from=ghcr.io/astral-sh/uv:0.10.7,source=/uv,target=/usr/local/bin/uv,ro \
    --mount=type=bind,from=router_wheel_builder,source=/opt/dynamo/dist,target=/tmp/wheelhouse,ro \
    --mount=type=bind,from=sglang_router_source,source=/opt/sglang-router-export,target=/tmp/sglang-router-export,ro \
    --mount=type=bind,source=container/deps/requirements.common.txt,target=/tmp/requirements.common.txt,ro \
    --mount=type=cache,target=/home/dynamo/.cache/uv,uid=1000,gid=0,mode=0775,sharing=shared \
    export UV_CACHE_DIR=/home/dynamo/.cache/uv UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 && \
    uv venv "${VIRTUAL_ENV}" --python "${PYTHON_VERSION}" && \
    python3 -c 'from pathlib import Path; import site; (Path(site.getsitepackages()[0]) / "sglang-router.pth").write_text("/opt/dynamo/sglang\n")' && \
    uv pip install --no-deps --default-index https://download.pytorch.org/whl/cpu \
        --requirement /tmp/sglang-router-export/cpu-requirements.txt && \
    uv pip install \
        --requirement /tmp/sglang-router-export/requirements.txt \
        --requirement /tmp/sglang-router-export/cpu-requirements.txt \
        --requirement /tmp/wheelhouse/router-extras.txt \
        /tmp/wheelhouse/aisimulate-*.whl \
        "$(grep -E '^nvtx==' /tmp/requirements.common.txt)" && \
    uv pip install --no-deps \
        /tmp/wheelhouse/ai_dingo_runtime*.whl \
        /tmp/wheelhouse/ai_dingo-*.whl && \
    python3 /opt/dynamo/check_sglang_router.py && \
    python3 -m dingo.frontend --dyn-chat-processor sglang --help >/dev/null && \
    core_so="$(python3 -c 'import dynamo._core; print(dynamo._core.__file__)')" && \
    if ldd "${core_so}" | grep -Eiq 'cuda|nixl|ucx|ibverbs|rdmacm'; then \
        echo "CPU router wheel unexpectedly links a GPU/RDMA library" >&2; \
        ldd "${core_so}" >&2; \
        exit 1; \
    fi
{% else %}
# The exact command uses the Rust-native Dynamo chat processor. Its Python
# import boundary is pydantic + uvloop + typing_extensions; vLLM, SGLang,
# transformers, Kubernetes client, pyzmq and NIXL wheels are intentionally not
# installed.
RUN --mount=type=bind,from=ghcr.io/astral-sh/uv:0.10.7,source=/uv,target=/usr/local/bin/uv,ro \
    --mount=type=bind,from=router_wheel_builder,source=/opt/dynamo/dist,target=/tmp/wheelhouse,ro \
    --mount=type=cache,target=/home/dynamo/.cache/uv,uid=1000,gid=0,mode=0775,sharing=shared \
    export UV_CACHE_DIR=/home/dynamo/.cache/uv UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5 && \
    uv venv "${VIRTUAL_ENV}" --python "${PYTHON_VERSION}" && \
    uv pip install \
        'pydantic>=2.10.6,<=2.13' \
        'typing_extensions>=4.10.0' \
        'uvloop>=0.21.0' && \
    uv pip install --no-deps \
        /tmp/wheelhouse/ai_dingo_runtime*.whl \
        /tmp/wheelhouse/ai_dingo-*.whl && \
    python3 -c "import dingo.frontend.__main__; from dynamo.llm import EntrypointArgs, RouterConfig, RouterMode" && \
    python3 -m dingo.frontend --help >/dev/null && \
    core_so="$(python3 -c 'import dynamo._core; print(dynamo._core.__file__)')" && \
    if ldd "${core_so}" | grep -Eiq 'cuda|nixl|ucx|ibverbs|rdmacm'; then \
        echo "text-only frontend wheel unexpectedly links a GPU/RDMA library" >&2; \
        ldd "${core_so}" >&2; \
        exit 1; \
    fi
{% endif %}

{% if framework == "sglang" %}
ENTRYPOINT ["/opt/dynamo/router-entrypoint.sh"]
CMD ["--dyn-chat-processor", "sglang", "--http-host", "0.0.0.0", "--http-port", "8000"]
{% else %}
ENTRYPOINT ["python3", "-m", "dingo.frontend"]
CMD ["--namespace-prefix", "glm51-mixed-", "--discovery-backend", "etcd", "--request-plane", "tcp", "--event-plane", "nats", "--http-host", "0.0.0.0", "--http-port", "8000", "--dyn-chat-processor", "dynamo", "--router-mode", "round-robin", "--router-min-initial-workers", "1", "--trust-remote-code", "--metrics-prefix", "sg_glm51_mixed_dingo"]
{% endif %}
