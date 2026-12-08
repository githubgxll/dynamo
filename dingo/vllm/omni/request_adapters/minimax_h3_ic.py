# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in MiniMax-H3 IC request adapter for unified AsyncOmni workers.

Bridges Gateway's detached ``dingo_h3_ic_v1`` envelope directly to
``MiniMaxH3RegenerateICPipeline`` via ``AsyncOmni``, validating the shared PVC
source MP4 in place without copying media or spawning a queue sidecar.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dingo.common.protocols.video_protocol import NvCreateVideoRequest
from dingo.common.video_result_file import BINARY_RESULT_WRITER
from dingo.video_gateway.adapters.h3_ic import CANVASES, FRAMES, PROMPT_MAX
from dingo.vllm.omni.h3_shared_inputs import _open_beneath

IC_ENVELOPE_TYPE = "dingo_h3_ic_v1"
IC_DEFAULT_SEED = 1766580932
_MAX_ENVELOPE_BYTES = 256 * 1024
_MAX_SOURCE_BYTES = 128 * 1024**2
_DENOISE_PROFILES: dict[str, tuple[int, str]] = {
    "up3": (3, "up3"),
    "up2-skip-k50": (2, "up2_skip"),
}


@dataclass(frozen=True)
class _ICReference:
    source_path: Path
    tier: str
    geometry: dict[str, Any] | None
    frames: int
    delivery_width: int
    delivery_height: int


def _resolve_shared_source(
    attempt_root: Path, descriptor: Mapping[str, Any], storage_id: str
) -> Path:
    """Validate task-scoped manifest and source MP4 in place without copying."""
    if (
        not isinstance(descriptor, Mapping)
        or set(descriptor)
        != {"schema_version", "storage_id", "manifest_sha256", "media", "entry"}
        or type(descriptor["schema_version"]) is not int
        or descriptor["schema_version"] != 1
        or descriptor["storage_id"] != storage_id
    ):
        raise ValueError("invalid IC source storage/schema")
    entry = descriptor["entry"]
    keys = ("ordinal", "path", "content_type", "bytes", "sha256")
    if not isinstance(entry, Mapping) or set(entry) != set(keys):
        raise ValueError("invalid IC source entry")
    relative = entry["path"]
    if not isinstance(relative, str) or len(relative) > 512 or "\\" in relative:
        raise ValueError("invalid IC source path")
    parts = relative.split("/")
    if len(parts) != 2 or parts[0] != "inputs" or parts[1] in ("", ".", ".."):
        raise ValueError("IC source path must stay in task inputs")
    if (
        entry["content_type"] != "video/mp4"
        or type(entry["bytes"]) is not int
        or not 0 < entry["bytes"] <= _MAX_SOURCE_BYTES
    ):
        raise ValueError("invalid IC source media/size")
    attempt_root = Path(attempt_root)
    if attempt_root.parent.name != "attempts":
        raise ValueError("invalid task attempt directory")
    task_root = attempt_root.parent.parent
    root_fd = os.open(task_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with os.fdopen(_open_beneath(root_fd, ["input-manifest.json"]), "rb") as fp:
            raw = fp.read(_MAX_ENVELOPE_BYTES + 1)
        if (
            len(raw) > _MAX_ENVELOPE_BYTES
            or hashlib.sha256(raw).hexdigest() != descriptor["manifest_sha256"]
        ):
            raise ValueError("IC source manifest mismatch")
        manifest = json.loads(raw)
        if (
            not isinstance(manifest, list)
            or len(manifest) != 1
            or {k: manifest[0][k] for k in keys} != dict(entry)
        ):
            raise ValueError("IC source differs from persisted upload")
        digest, size = hashlib.sha256(), 0
        with os.fdopen(_open_beneath(root_fd, parts), "rb") as src:
            if os.fstat(src.fileno()).st_size != entry["bytes"]:
                raise ValueError("IC source size mismatch")
            while chunk := src.read(1024 * 1024):
                size += len(chunk)
                if size > entry["bytes"]:
                    raise ValueError("IC source grew during read")
                digest.update(chunk)
        if size != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
            raise ValueError("IC source checksum mismatch")
    finally:
        os.close(root_fd)
    return (task_root / parts[0] / parts[1]).resolve(strict=True)


class MiniMaxH3ICRequestAdapter:
    """Adapt Gateway ``dingo_h3_ic_v1`` requests to ``MiniMaxH3RegenerateICPipeline``."""

    def __init__(
        self,
        workflow: str | None = "regenerate_ic",
        *,
        additional_config: Mapping[str, Any] | None = None,
        storage_id: str | None = None,
    ) -> None:
        if workflow != "regenerate_ic":
            raise ValueError(
                "minimax_h3_ic request adapter requires workflow='regenerate_ic'"
            )
        self.workflow = workflow
        resolved_storage = (
            storage_id
            if storage_id is not None
            else (
                os.getenv("DINGO_H3_IC_STORAGE_ID")
                or os.getenv("DINGO_H3_SHARED_STORAGE_ID")
                or ""
            )
        )
        if not isinstance(resolved_storage, str) or not resolved_storage.strip():
            raise ValueError(
                "minimax_h3_ic requires DINGO_H3_IC_STORAGE_ID or DINGO_H3_SHARED_STORAGE_ID"
            )
        self.storage_id = resolved_storage.strip()

        denoise_profile = (additional_config or {}).get("ic_denoise_profile", "up3")
        if denoise_profile not in _DENOISE_PROFILES:
            raise ValueError(f"unsupported ic_denoise_profile: {denoise_profile!r}")
        self.denoise_profile = denoise_profile
        self.denoise_steps, self.denoise_sampler = _DENOISE_PROFILES[denoise_profile]

    @staticmethod
    def release_input_payload(request: dict[str, Any]) -> None:
        # Only a small JSON descriptor crosses the request plane; nothing to drop.
        del request

    @asynccontextmanager
    async def request_scope(
        self, request_id: str, context: Any | None = None
    ) -> AsyncIterator[None]:
        del request_id, context
        yield None

    async def load_reference(
        self,
        parsed_request: NvCreateVideoRequest,
        image_loader: Any,
        request_scope: Any | None,
    ) -> _ICReference:
        del image_loader, request_scope
        prompt = parsed_request.prompt
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or "\x00" in prompt
            or len(prompt.encode("utf-8")) > PROMPT_MAX
        ):
            raise ValueError("malformed IC prompt")

        raw_ref = parsed_request.input_reference
        if not isinstance(raw_ref, str) or not raw_ref.strip():
            raise ValueError("IC requires a dingo_h3_ic_v1 input_reference descriptor")
        if len(raw_ref.encode("utf-8")) > _MAX_ENVELOPE_BYTES:
            raise ValueError("IC input_reference descriptor exceeds size limit")
        try:
            envelope = json.loads(raw_ref)
        except json.JSONDecodeError as exc:
            raise ValueError("IC input_reference must be valid JSON") from exc
        if (
            not isinstance(envelope, dict)
            or envelope.get("type") != IC_ENVELOPE_TYPE
            or type(envelope.get("schema_version")) is not int
            or envelope.get("schema_version") != 1
            or set(envelope) - {"geometry"}
            != {"type", "schema_version", "tier", "source"}
            or envelope.get("tier") not in ("1080p", "1440p")
        ):
            raise ValueError("malformed IC request envelope")

        source = envelope["source"]
        if not isinstance(source, Mapping) or not isinstance(source.get("media"), Mapping):
            raise ValueError("missing IC source metadata")
        media = source["media"]
        shape = (media.get("width"), media.get("height"))
        frames = media.get("frames")
        if (
            frames not in FRAMES
            or media.get("fps") != 24
            or type(media.get("audio")) is not bool
        ):
            raise ValueError("invalid IC source metadata")

        geometry = envelope.get("geometry")
        if geometry is None:
            if shape not in CANVASES or not media["audio"]:
                raise ValueError("invalid legacy IC source metadata")
            delivery_w, delivery_h = CANVASES[shape][
                {"1080p": "1080P", "1440p": "2K"}[envelope["tier"]]
            ]
        else:
            if (
                not isinstance(geometry, dict)
                or geometry.get("source") != list(shape)
                or geometry.get("audio") is not media["audio"]
                or not isinstance(geometry.get("delivery"), list)
                or len(geometry["delivery"]) != 2
                or not all(type(v) is int and v > 0 for v in geometry["delivery"])
            ):
                raise ValueError("IC geometry disagrees with the source descriptor")
            delivery_w, delivery_h = geometry["delivery"]

        if parsed_request.size and parsed_request.size != f"{delivery_w}x{delivery_h}":
            raise ValueError("IC request size disagrees with delivery geometry")

        writer = BINARY_RESULT_WRITER.get()
        if writer is None or writer.root.parent.name != "attempts":
            raise ValueError("IC requires a detached binary task writer")

        source_path = await asyncio.to_thread(
            _resolve_shared_source, writer.root, source, self.storage_id
        )
        return _ICReference(
            source_path=source_path,
            tier=envelope["tier"],
            geometry=geometry,
            frames=frames,
            delivery_width=delivery_w,
            delivery_height=delivery_h,
        )

    def build_engine_inputs(
        self,
        parsed_request: NvCreateVideoRequest,
        reference: Any,
        base_builder: Any,
    ) -> Any:
        if not isinstance(reference, _ICReference):
            raise ValueError("IC request requires a validated source_video reference")
        inputs = base_builder(parsed_request, image=None)
        inputs.prompt["multi_modal_data"] = {"source_video": str(reference.source_path)}
        inputs.fps = 24

        nvext = parsed_request.nvext
        seed = (
            nvext.seed
            if nvext is not None and nvext.seed is not None
            else IC_DEFAULT_SEED
        )

        for sp in inputs.sampling_params_list or ():
            if not hasattr(sp, "extra_args"):
                continue
            sp.width = reference.delivery_width
            sp.height = reference.delivery_height
            sp.num_frames = reference.frames
            sp.fps = 24
            sp.seed = seed
            sp.num_inference_steps = self.denoise_steps
            sp.guidance_scale = 1.0
            sp.num_outputs_per_prompt = 1
            extra_args = sp.extra_args
            if not isinstance(extra_args, dict):
                extra_args = {}
                sp.extra_args = extra_args
            extra_args["regenerate_sampler"] = self.denoise_sampler
            extra_args["sharp"] = 1.0
            extra_args["ic_vae_profile"] = "fast"
            if reference.geometry is not None:
                extra_args["ic_delivery_geometry"] = reference.geometry

        return inputs
