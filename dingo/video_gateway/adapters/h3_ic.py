"""Flow legacy H3 regeneration requests through the IC backend."""
import json
from math import gcd

from dingo.video_gateway.adapters.h3_ic_legacy import legacy_worker_payload
from dingo.video_gateway.adapters.seedvr2 import SeedVR2VideoAdapter, probe_source

# v1 payloads already persisted before the upgrade remain readable.
CANVASES = {
    (1280, 768): {"1080P": (1800, 1080), "2K": (2400, 1440)},
    (1344, 768): {"1080P": (1920, 1080), "2K": (2560, 1440)},
}
FRAMES = (*range(107, 363, 17), 360)
PROMPT_MAX = 32 * 1024
IC_ENVELOPE_TYPE = "dingo_h3_ic_v1"
IC_DEFAULT_SEED = 1766580932
DEFAULT_CAPTION = (
    "Preserve the source video's subject, framing, motion, colors, and lighting. "
    "Refine fine textures and details faithfully."
)


class ICVideoAdapter(SeedVR2VideoAdapter):
    def __init__(self, pool):
        self.pool, self.workflow = pool, "regenerate_ic"
        self.options = dict(pool.adapter.options)
        store = self.options.get("storage_id")
        if (pool.adapter.workflow != self.workflow or pool.execution_mode != "detached"
                or set(self.options) != {"storage_id"} or not isinstance(store, str) or not store.strip()
                or pool.scheduling.worker_capacity != 1):
            raise ValueError("IC requires a detached regenerate_ic pool, capacity 1 and a storage_id")

    def capabilities(self, **kwargs):
        return {**super().capabilities(**kwargs), "backend": "ic-r2"}

    def normalize_request(
        self,
        fields,
        uploads,
        public_model,
        *,
        independent_upload=False,
        pipeline_sr=None,
        caption=None,
        generate_sound=None,
        allow_silent_source=False,
        allow_adaptive_canvas=False,
    ):
        normalized = super().normalize_request(
            fields,
            uploads,
            public_model,
            independent_upload=independent_upload,
            pipeline_sr=pipeline_sr,
            generate_sound=generate_sound,
            allow_silent_source=allow_silent_source,
            allow_adaptive_canvas=allow_adaptive_canvas,
        )
        normalized["ic_geometry"] = normalized.pop("super_resolution")
        # Only pipeline children can supply an original caption. A standalone request
        # conditions on the source video plus this backend default.
        normalized["ic_caption"] = (caption or DEFAULT_CAPTION).replace("\x00", "")
        return normalized

    def prepare_upscale_source(self, upload, normalized, *, max_bytes):
        if "ic_geometry" not in normalized:  # previously stored experimental IC requests
            return upload, normalized
        request = dict(normalized, super_resolution=normalized["ic_geometry"])
        # The native FFmpeg reader must see a movie clock that represents
        # the AAC tail exactly, even when the source video canvas already matches.
        upload, request = super().prepare_upscale_source(
            upload, request, max_bytes=max_bytes, remux_matching=True,
        )
        request["ic_geometry"] = request.pop("super_resolution")
        return upload, request

    def build_worker_payload(self, normalized, manifest, task_root):
        if "ic_geometry" not in normalized:
            return legacy_worker_payload(self, normalized, manifest, task_root)
        geometry = normalized["ic_geometry"]
        # Use SeedVR2's manifest binding and source/plan validation before emitting
        # the unified Omni IC request envelope. The public operation stays sr_only.
        previous = super().build_worker_payload(
            dict(normalized, super_resolution=geometry), manifest, task_root,
        )
        from dingo.common.video_sr_only import SOURCE_KEY
        from dingo.video_gateway.adapters.h3_resolution import classify_resolution

        width, height = geometry["output_width"], geometry["output_height"]
        sw, sh = geometry["sr_width"], geometry["sr_height"]
        tier = normalized.get("adaptive_resolution") or classify_resolution(width, height, super_resolution=True)
        if "adaptive_keyframe" in geometry:
            crop_width, crop_height = sw, sh
        elif (width, height) in {(1920, 1080), (1080, 1920)}:
            divisor = gcd(width, height)
            rw, rh = width // divisor, height // divisor
            factor = min(sw // rw, sh // rh)
            crop_width, crop_height = rw * factor, rh * factor
        else:
            crop_width, crop_height = width, height
        envelope = {
            "type": IC_ENVELOPE_TYPE,
            "schema_version": 1,
            "tier": {"1080P": "1080p", "2K": "1440p"}[tier],
            "source": previous[SOURCE_KEY],
            "geometry": {
                "version": 1,
                "source": [geometry["base_width"], geometry["base_height"]],
                "internal": [sw, sh],
                "delivery": [width, height],
                "crop": [(sw - crop_width) // 2, (sh - crop_height) // 2, crop_width, crop_height],
                "audio": normalized["source_media"]["audio"],
            },
        }
        return {
            "model": self.pool.backend_model,
            "prompt": normalized["ic_caption"],
            "size": f"{width}x{height}",
            "response_format": "b64_json",
            "output_format": "mp4",
            "input_reference": json.dumps(
                envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ),
            "nvext": {
                "fps": 24,
                "num_frames": normalized["num_frames"],
                "seed": IC_DEFAULT_SEED,
            },
        }

    def validate_artifact(self, path, normalized, **kwargs):
        media = probe_source(path, require_cfr=True)
        if (
            any(media[k] != normalized[k] for k in ("width", "height", "fps"))
            or media["frames"] != normalized["num_frames"]
            or media["audio"] != normalized["generate_sound"]
        ):
            raise RuntimeError("IC result does not match source frames/audio or target geometry")
        return {"container": "mp4", **media, "duration_s": media["frames"] / 24}
        return {"container": "mp4", **media, "duration_s": media["frames"] / 24}
