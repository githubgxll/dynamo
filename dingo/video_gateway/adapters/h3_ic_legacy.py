"""Decode the original IC wire format for tasks saved before the compatibility patch."""
import hashlib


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
    return {
        "operation": adapter.workflow,
        "model": adapter.pool.backend_model,
        "source": source,
        "tier": {"1080P": "1080p", "2K": "1440p"}[normalized["adaptive_resolution"]],
        "prompt": normalized["prompt"],
    }
