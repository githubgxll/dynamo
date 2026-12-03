# Dingo runtime image CI

The workflow in `workflows/dingo-router-ci.yml` runs whenever a commit is
pushed to a `DingoRouter-*` branch. All jobs use a Linux x64 self-hosted
runner. The checked-in configuration builds a CPU router with the SGLang
chat processor. Complete Dynamo, vLLM and SGLang runtime targets remain
available by selecting their entries in the configuration.

## Image configuration

Edit `dingo-images.json` to control the builds:

- Supported `framework` values are `dynamo`, `vllm`, and `sglang`.
- Set the image's `enabled` value to `true` or `false`.
- `repository` controls the image repository name.
- `tag_prefix` controls standalone Dynamo tags. vLLM and SGLang use
  `container/context.yaml`'s `runtime_image_tag`. SGLang router tags add
  `-router` before the commit SHA so they cannot overwrite full runtime tags.
- `docker_target: router` supports `framework: dynamo` (native processor) and
  `framework: sglang` (SGLang processor). SGLang `runtime` / `pre_runtime`
  continue to build the complete inference environment.
- `commit_sha_length` controls how many commit SHA characters are appended.
- `platform` is currently `linux/amd64` and `cuda_version` is currently `13.0`.
- `keep_buildkit_state` preserves cross-run BuildKit caches when set to
  `true`. It is enabled in the checked-in configuration.

With the checked-in defaults, commit `0123456789abcdef...` publishes:

```text
registry.hd-04.alayanew.com:8443/openclaw/ai-dingo-sglang:<runtime_image_tag>-router-0123456789ab
```

Manual workflow runs default to the checked-in image configuration.
Select `dynamo`, `vllm`, `sglang`, or `all` to override the configured
`enabled` values for one run. The default `configured` selection builds only
the enabled SGLang router image. Selecting `sglang` does not override its
`docker_target`; change that field to `pre_runtime` to build a full worker image.

## SGLang router image

```json
{
  "framework": "sglang",
  "enabled": true,
  "repository": "ai-dingo-sglang",
  "docker_target": "router"
}
```

The configured SGLang runtime image is a **build-time donor**. The export stage
copies its actual SGLang Python package, package data, licenses and version
metadata. It does not copy its virtual environment or entire site-packages.
The final stage starts from Ubuntu and installs matching CPU releases of
Torch/torchvision/torchaudio and the donor's processor dependency versions.
No parser, tokenizer or production request-processing implementation is replaced.
The version manifest is stored at `/opt/dynamo/sglang-router-manifest.json`.

The Rust wheel is compiled separately without the GPU block manager or NIXL
media transport. It retains custom router policies, KV services, multimodal
routing, AIS load modeling, NVTX and S3 request tracing. This target runs `dingo.frontend`; it is not a
replacement for a model worker. GPU media decode/transfer, GPU memory service
and inference kernels belong in the full runtime target. Deployments requiring
those features must continue using `pre_runtime` / `runtime`.

The entrypoint accepts either frontend flags or a full executable command, as
the old framework image did. `DYN_CHAT_PROCESSOR=sglang` supplies the default
even when Kubernetes `args` replace the image's command; an explicit
`--dyn-chat-processor` overrides it. The package path is registered in the
virtual environment so deployment-specific `PYTHONPATH` settings do not hide it.
Discovery, routing modes, worker endpoints and model/tokenizer mounts remain
deployment settings. Model weights are never baked into this image.

The router skips the reusable CUDA builder. CPU wheels must be available from
`https://download.pytorch.org/whl/cpu` for the donor's Torch releases; the build
fails if they are unavailable instead of falling back to CUDA packages.

AISimulate is staged as an exact-version wheel for the final router's Python
version. The builder reuses the runtime's NVIDIA wheel download and reviewed,
checksum-pinned source fallback; the final image installs the local wheel and
checks its version and AIS configuration imports before publication.

Each build checks the final image's processor import, real offline tokenizer,
tool parsing, streaming tool deltas, reasoning parsing and CPU grammar
compilation. It rejects GPU Torch, inference dependencies and GPU/RDMA-linked
Rust wheels. CI loads the image locally, checks the same behavior with networking
disabled, and enforces an **8 GiB uncompressed image budget before pushing**.
This budget is a guard, not a measured final size. Full model/worker end-to-end
parity still needs a built image and the target deployment workload.

For a local build (no push):

```bash
python3 container/render.py --framework sglang --target router --platform linux/amd64
docker buildx build --platform linux/amd64 --target router --load \
  -f container/sglang-router-cuda13.0-amd64-rendered.Dockerfile \
  -t dingo-sglang-router:local .
docker run --rm --network none --entrypoint python3 dingo-sglang-router:local \
  /opt/dynamo/check_sglang_router.py
```

The local Docker daemon needs pull access to the donor registry. Other targets
and full runtime dependency templates are unchanged. Use a different repository
for simultaneous native and SGLang router entries if desired; router tags already
distinguish SGLang routers from their full worker counterparts.

## One-time repository setup

Register the build machine at **Settings > Actions > Runners > New
self-hosted runner**. Keep the default `self-hosted`, `linux`, and `x64`
labels.

The runner account needs:

- GitHub Actions Runner `v2.327.1` or newer
- Docker Engine with permission to access the Docker daemon
- Docker Buildx
- Python 3
- Python packages `jinja2` and `pyyaml`
- Network access to GitHub, the source package registries used by the
  Dockerfiles, and `registry.hd-04.alayanew.com:8443`
- Enough free disk space for the selected multi-stage builds

Monitor the runner's available disk space and Docker image usage. The large
donor remains a build input even though its layers do not reach the router
artifact; the build host still needs space for that input and the Rust build.

Add these GitHub Actions repository secrets:

- `REGISTRY_USERNAME`
- `REGISTRY_PASSWORD`

If the private registry uses a private certificate authority, configure that
CA in the Docker daemon on the runner. Protect `DingoRouter-base` and limit
who can modify workflows because pushed workflow code executes on the local
machine.
