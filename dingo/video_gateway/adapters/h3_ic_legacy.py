"""Decode the original IC wire format for tasks saved before the compatibility patch."""
import hashlib
import json


def legacy_worker_payload(adapter, normalized, manifest, task_root):
    if len(manifest) != 1:
        raise ValueError("IC requires one task-scoped upload")
    entry = {k: manifest[0][k] for k in ("ordinal", "path", "content_type", "bytes", "sha256")}
    source = {
        "schema_version": 1,
        "entry": entry,
        "storage_id": adapter.options["storage_id"],
        "manifest_sha256": hashlib.sha256((task_root / "input-manifest.json").read_bytes()).hexdigest(),
        "media": normalized["source_media"],
    }
    envelope = {
        "type": "dingo_h3_ic_v1",
        "schema_version": 1,
        "tier": {"1080P": "1080p", "2K": "1440p"}[normalized["adaptive_resolution"]],
        "source": source,
    }
    width, height = normalized["width"], normalized["height"]
    return {
        "model": adapter.pool.backend_model,
        "prompt": normalized["prompt"],
        "size": f"{width}x{height}",
        "response_format": "b64_json",
        "output_format": "mp4",
        "input_reference": json.dumps(
            envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ),
        "nvext": {
            "fps": 24,
            "num_frames": normalized["num_frames"],
            "seed": 1766580932,
        },
    }
