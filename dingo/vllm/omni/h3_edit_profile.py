# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Deployment-bound H3 edit capability and a final check before GPU inference."""
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from dynamo.llm.exceptions import HttpError
from dingo.common.http.media_reference import max_media_bytes
from dingo.common.http.url_validator import max_data_url_bytes


@dataclass(frozen=True)
class H3EditProfile:
    digest: str
    tiers: list[dict]
    max_effective_reference_pixels: int | None = None

    @classmethod
    def from_config(cls, config, model_class):
        path = os.getenv("DYN_H3_EDIT_PROFILE")
        if path is None:
            return None
        import torch

        data = Path(path).read_bytes()
        profile = json.loads(data)
        cache = config.diffusion.cache_config or {}
        if isinstance(cache, str):
            cache = json.loads(cache)
        offload = config.diffusion.diffusion_offload_config or {}
        if "normalized_file_bytes" in profile:
            limit = profile["normalized_file_bytes"]
            if type(limit) is not int or not 1 <= limit <= 64 * 1024**2:
                raise ValueError("Invalid H3 normalized_file_bytes")
            uri_bytes = len("data:image/jpeg;base64,") + 4 * ((limit + 2) // 3)
            if max_media_bytes() < limit or max_data_url_bytes() < uri_bytes:
                raise ValueError("H3 edit profile exceeds Worker file or Data URL budget")
        request_bytes = profile.get("reference_request_bytes")
        if request_bytes is not None:
            if type(request_bytes) is not int or request_bytes <= 0:
                raise ValueError("Invalid H3 reference request budget")
            if os.getenv("DYN_REQUEST_PLANE", "tcp").lower() != "tcp":
                raise ValueError("The H3 bounded reference transport profile requires TCP")
            frame = int(os.getenv("DYN_TCP_MAX_MESSAGE_SIZE", str(32 * 1024**2)))
            if frame < request_bytes + 1024**2:
                raise ValueError("H3 TCP frame is smaller than the request plus framing")
        pixel_limit = profile.get("max_effective_reference_pixels")
        if pixel_limit is not None and (
            type(pixel_limit) is not int or not 67_108_864 <= pixel_limit <= 268_435_456
            or request_bytes is None
        ):
            raise ValueError("Invalid H3 effective reference pixel budget")
        offload_matches = (not offload if pixel_limit is not None else
                           offload.get("mode") == "layer" and "text_encoder" in offload.get("components", []))
        for tier in profile["tiers"]:
            quota = tier.get("native_quota")
            if quota is not None and not (
                all(type(quota[k]) is int for k in ("exempt_ratio", "max_extra", "max_long_edge"))
                and 1 <= quota["exempt_ratio"] < tier["max_ratio"] <= 4
                and 0 <= quota["max_extra"] < tier["max_images"] <= 16
                and 128 <= tier["max_long_edge"] < quota["max_long_edge"] <= 8192
            ):
                raise ValueError("Invalid H3 native reference quota")
        tp = profile["tp"]
        if not (
            model_class == "MiniMaxH3ImagePipeline"
            and version("vllm-omni") == profile["engine_version"]
            and config.engine_args.tensor_parallel_size == tp
            and config.parallel.text_encoder_tp_size == tp
            and config.diffusion.max_num_seqs == 1
            and torch.cuda.device_count() == tp
            and all(torch.cuda.get_device_name(i) == profile["gpu"] for i in range(tp))
            and cache.get("minimax_h3_adaln_offload") is True
            and offload_matches
            and "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        ):
            raise ValueError("H3 edit profile does not match this worker configuration")
        # Profiles predating the transport contract keep their existing identity.
        hash_input = b"h3-reference-transport-v1\0" + data if request_bytes is not None else data
        if pixel_limit is not None:
            hash_input = b"h3-reference-pixels-v1\0" + data
        return cls(hashlib.sha256(hash_input).hexdigest(), profile["tiers"], pixel_limit)

    def verify_marker(self, extra_args, refs):
        if (extra_args or {}).get("h3_edit_profile") != self.digest:
            raise HttpError(503, "H3 edit profile mismatch")
        if any(not ref.startswith("data:image/") for ref in refs):
            raise ValueError("H3 edit references must be normalized by the router")

    @staticmethod
    def _fits_tier(images, area, tier):
        if not 1 <= len(images) <= tier["max_images"] or area > tier["max_output_pixels"]:
            return False
        quota = tier.get("native_quota")
        retained = 0
        for image in images:
            short, long = sorted(image.size)
            if short < 128 or long > tier["max_ratio"] * short:
                return False
            if long <= tier["max_long_edge"]:
                continue
            if quota is None or long > quota["max_long_edge"]:
                return False
            if long > quota["exempt_ratio"] * short:
                retained += 1
                if retained > quota["max_extra"]:
                    return False
        return True

    def verify_dimensions(self, images, output_size):
        if self.max_effective_reference_pixels is not None:
            total = 0
            for image in images:
                short, long = sorted(image.size)
                if short < 128 or long > 8192:
                    raise HttpError(422, "Invalid H3 reference dimensions")
                edge = min(2048, max(1024, short))
                total += edge * ((long * edge + short - 1) // short)
            if total > self.max_effective_reference_pixels:
                raise HttpError(422, "H3 effective reference pixel budget exceeded")
        area = output_size[0] * output_size[1]
        for tier in self.tiers:
            if self._fits_tier(images, area, tier):
                logging.getLogger(__name__).info(
                    "Verified H3 edit references before inference: profile=%s dimensions=%s",
                    self.digest, [img.size for img in images],
                )
                return
        raise HttpError(422, "Images outside the calibrated H3 edit profile")
