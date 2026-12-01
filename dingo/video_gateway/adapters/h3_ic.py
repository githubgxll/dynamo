"""Independent IC video-to-video regeneration with the frozen R2 recipe."""
import hashlib

from dingo.video_gateway.adapters.minimax_h3 import _one
from dingo.video_gateway.adapters.seedvr2 import SeedVR2VideoAdapter, probe_source
from dingo.video_gateway.errors import GatewayError

FRAMES = (124, 158, 192, 243, 294, 360, 362)
CANVASES = {
    (1280, 768): {"1080P": (1800, 1080), "2K": (2400, 1440)},
    (1344, 768): {"1080P": (1920, 1080), "2K": (2560, 1440)},
}
MAX_VIDEO = 128 * 1024**2
PROMPT_MAX = 16 * 1024


class ICVideoAdapter(SeedVR2VideoAdapter):
    def __init__(self, pool):
        self.pool, self.workflow = pool, "regenerate_ic"
        self.options = dict(pool.adapter.options)
        store = self.options.get("storage_id")
        if (pool.adapter.workflow != self.workflow or pool.execution_mode != "detached"
                or set(self.options) != {"storage_id"} or not isinstance(store, str) or not store.strip()
                or pool.scheduling.worker_capacity != 1):
            raise ValueError("IC requires a detached regenerate_ic pool, capacity 1 and a storage_id")

    def capabilities(self, *, max_result_bytes, max_upload_bytes=MAX_VIDEO):
        return {"workflow": self.workflow, "operations": [self.workflow], "backend": "ic-r2",
                "prompt_required": True, "source_fps": 24, "audio_required": True,
                "source_frames": list(FRAMES), "max_video_bytes": min(MAX_VIDEO, max_upload_bytes),
                "max_result_bytes": max_result_bytes,
                "canvases": {f"{w}x{h}": {tier: f"{a}x{b}" for tier, (a,b) in sizes.items()}
                             for (w,h), sizes in CANVASES.items()}}

    def validate_generation(self, normalized):
        from dingo.video_gateway.adapters.h3_shape import align_frame_count

        sr = normalized["super_resolution"]
        base = (sr["base_width"], sr["base_height"])
        if (normalized["width"], normalized["height"]) not in CANVASES.get(base, {}).values():
            raise GatewayError(400, "invalid_resolution", "Unsupported IC base or delivery canvas", "size")
        if align_frame_count(normalized["num_frames"]) not in FRAMES:
            raise GatewayError(400, "invalid_num_frames", "Requested duration yields an unsupported IC frame count", "num_frames")
        if not normalized["generate_sound"]:
            raise GatewayError(400, "invalid_audio", "IC requires a base video with audio", "generate_sound")
        prompt = normalized["prompt"]
        if not prompt.strip() or "\x00" in prompt or len(prompt.encode("utf8")) > PROMPT_MAX:
            raise GatewayError(400, "invalid_prompt", "IC requires a caption up to 16 KiB", "prompt")

    def normalize_request(self, fields, uploads, public_model, *, independent_upload=False):
        if (not independent_upload or set(fields) != {"model","resolution","operation","prompt"}
                or _one(fields, "model") != public_model or _one(fields, "operation") != self.workflow):
            raise GatewayError(400, "invalid_operation", "IC requires model, resolution, prompt and base_video")
        _one(fields, "prompt", required=True)  # checks duplicates and whitespace
        prompt = fields["prompt"][0]  # preserve the model's original caption, including final LF
        if not prompt.strip() or "\x00" in prompt or len(prompt.encode("utf8")) > PROMPT_MAX:
            raise GatewayError(400, "invalid_prompt", "supply a source-matched caption up to 16 KiB", "prompt")
        tier = _one(fields, "resolution", required=True)
        if tier not in ("1080P", "2K"):
            raise GatewayError(400, "invalid_resolution", "IC resolution must be 1080P or 2K", "resolution")
        if len(uploads) != 1 or uploads[0].field_name != "input_references" or not 0 < uploads[0].size <= MAX_VIDEO:
            raise GatewayError(400, "invalid_source_video", "IC requires one MP4 up to 128 MiB", "base_video")
        item = uploads[0]
        try:
            with item.path.open("rb") as stream:
                if stream.read(12)[4:8] != b"ftyp":
                    raise ValueError("expected MP4")
            media = probe_source(item.path, enforce_input_bounds=True, require_cfr=True)
            shape = (media["width"],media["height"])
            if shape not in CANVASES or media["frames"] not in FRAMES or not media["audio"]:
                raise ValueError("source must match the IC canvas/frame profile and include AAC audio")
        except Exception as exc:
            raise GatewayError(400, "invalid_source_video", str(exc), "base_video") from exc
        w, h = CANVASES[shape][tier]
        return {"operation":self.workflow, "workflow":self.workflow, "public_model":public_model,
                "backend_model":self.pool.backend_model, "prompt":prompt, "adaptive_resolution":tier,
                "width":w, "height":h, "fps":24, "num_frames":media["frames"],
                "seconds":media["frames"]/24, "generate_sound":True, "source_media":media,
                "reference_metadata":[{"ordinal":item.ordinal,"kind":"video","content_type":"video/mp4",**media}]}

    def prepare_upscale_source(self, upload, normalized, *, max_bytes):
        if upload.size > max_bytes:
            raise GatewayError(413, "file_too_large", "source exceeds configured upload limit", "base_video")
        return upload, normalized

    def build_worker_payload(self, normalized, manifest, task_root):
        if len(manifest) != 1:
            raise ValueError("IC requires one task-scoped upload")
        entry = {k:manifest[0][k] for k in ("ordinal","path","content_type","bytes","sha256")}
        descriptor = {"schema_version":1, "entry":entry, "storage_id":self.options["storage_id"],
                      "manifest_sha256":hashlib.sha256((task_root/"input-manifest.json").read_bytes()).hexdigest(),
                      "media":normalized["source_media"]}
        return {"operation":self.workflow, "model":self.pool.backend_model, "source":descriptor,
                "tier":{"1080P":"1080p","2K":"1440p"}[normalized["adaptive_resolution"]],
                "prompt":normalized["prompt"]}
