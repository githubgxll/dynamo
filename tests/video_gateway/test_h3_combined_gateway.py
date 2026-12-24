# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for MiniMax-H3 combined-mode Video Gateway support."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import dingo.video_gateway.adapters.minimax_h3 as h3_module
from dingo.common.protocols.video_protocol import NvCreateVideoRequest
from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.adapters.minimax_h3 import MiniMaxH3VideoAdapter
from dingo.video_gateway.app import create_app
from dingo.video_gateway.config import parse_config
from dingo.video_gateway.context_ir.validation import normalize as normalize_context_ir
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.task_runtime.video_capacity import video_worker_slots
from dingo.vllm.omni.h3_shared_inputs import CURRENT, SharedInputSession, validate
from dingo.vllm.omni.request_adapters.minimax_h3 import MiniMaxH3RequestAdapter
from tests.video_gateway.test_dispatcher import FakeClient, _stack

_MINIMAL_MP4 = b"\x00\x00\x00\x18ftypisomminimal-video"


def _combined_pool_dict(
    *,
    execution_mode: str = "detached",
    reference_transport: str | None = None,
    shared_storage_id: str | None = None,
    with_pipeline: bool = False,
) -> dict:
    adapter: dict = {
        "name": "minimax_h3",
        "workflow": "combined",
        "model_workflows": {
            "minimax-h3": "fl2va",
            "minimax-h3-ref2va": "ref2va",
        },
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
        "validate_media": False,
    }
    if reference_transport is not None:
        adapter["reference_transport"] = reference_transport
    if shared_storage_id is not None:
        adapter["shared_storage_id"] = shared_storage_id
    if with_pipeline:
        adapter["super_resolution"] = {
            "enabled": True,
            "profile": "minimax_h3_seedvr2.v3",
        }
    pool: dict = {
        "pool_id": "minimax-h3-combined",
        "served_models": ["minimax-h3", "minimax-h3-ref2va"],
        "backend_model": "minimax-h3-combined",
        "backend_target": "dyn://h3-combined.backend.generate",
        "execution_mode": execution_mode,
        "adapter": adapter,
        "scheduling": {
            "worker_capacity": 1,
            "worker_prefetch_capacity": 0,
            "queue_limit": 32,
            "execution_timeout_s": 5,
            "abort_grace_s": 0.1,
            "discovery_interval_s": 0.01,
            "dispatch_interval_s": 0.01,
        },
    }
    if with_pipeline:
        pool["pipeline"] = {
            "base_pool": "minimax-h3-combined",
            "sr_pool": "seedvr2-sr-only",
        }
    return pool


def _sr_pool_dict() -> dict:
    return {
        "pool_id": "seedvr2-sr-only",
        "served_models": ["seedvr2-sr-only-internal"],
        "backend_model": "seedvr2-sr-only",
        "backend_target": "dyn://h3-sr.backend.generate",
        "execution_mode": "detached",
        "adapter": {
            "name": "seedvr2",
            "workflow": "sr_only",
        },
    }


def _full_raw_config(tmp_path: Path, *, with_pipeline: bool = True) -> dict:
    pools = [_combined_pool_dict(with_pipeline=with_pipeline)]
    raw: dict = {
        "schema_version": 1,
        "deployment_id": "combined-test",
        "runtime": {
            "discovery_backend": "etcd",
            "request_plane": "tcp",
            "event_plane": "zmq",
        },
        "http": {"host": "127.0.0.1", "port": 18000, "sync_timeout_s": 2},
        "task_store": {"kind": "memory"},
        "artifact_store": {"kind": "filesystem", "root": str(tmp_path / "artifacts")},
        "pools": pools,
    }
    if with_pipeline:
        pools.append(_sr_pool_dict())
        raw["upscale_routes"] = {"minimax-h3": "seedvr2-sr-only"}
        raw["minimax_api"] = {
            "enabled": True,
            "models": {
                "MiniMax-Hailuo-H3": {
                    "fl2va_model": "minimax-h3",
                    "ref2va_model": "minimax-h3-ref2va",
                    "regeneration_model": "minimax-h3",
                }
            },
        }
        raw["context_ir"] = {
            "enabled": True,
            "backends": {"h3": {"url": "http://127.0.0.1:19000"}},
            "model_bindings": {
                "minimax-h3": "h3",
                "minimax-h3-ref2va": "h3",
            },
        }
    return raw


def _png_upload(tmp_path: Path, *, field: str = "input_references", ordinal: int = 0):
    path = tmp_path / f"img-{ordinal}.png"
    Image.new("RGB", (1344, 768), "green").save(path)
    raw = path.read_bytes()
    return UploadedArtifact(
        field_name=field,
        ordinal=ordinal,
        filename=path.name,
        content_type="image/png",
        path=path,
        size=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _base_fields(model: str = "minimax-h3") -> dict[str, list[str]]:
    return {
        "model": [model],
        "prompt": ["combined gateway test prompt"],
        "seconds": ["5"],
        "size": ["1344x768"],
        "fps": ["24"],
        "num_inference_steps": ["50"],
    }


def _multipart_form(model: str, *, extra: dict[str, str] | None = None):
    form = aiohttp.MultipartWriter("form-data")
    fields = {
        "model": model,
        "prompt": "combined api test",
        "seconds": "4",
        "size": "1344x768",
        "fps": "24",
        "num_inference_steps": "4",
        **(extra or {}),
    }
    for name, value in fields.items():
        part = form.append(value, {"Content-Type": "text/plain; charset=utf-8"})
        part.set_content_disposition("form-data", name=name)
    return form


def test_combined_config_parses_full_production_topology_and_hashes_mapping(tmp_path):
    raw = _full_raw_config(tmp_path, with_pipeline=True)
    cfg = parse_config(raw)
    pool = cfg.pools_by_id["minimax-h3-combined"]

    assert pool.adapter.workflow == "combined"
    assert pool.workflow_for_model("minimax-h3") == "fl2va"
    assert pool.workflow_for_model("minimax-h3-ref2va") == "ref2va"
    assert cfg.pool_for_model("minimax-h3") is pool
    assert cfg.pool_for_model("minimax-h3-ref2va") is pool
    assert pool.unified_pipeline is True
    assert cfg.minimax_api.models["MiniMax-Hailuo-H3"].fl2va_model == "minimax-h3"
    assert cfg.minimax_api.models["MiniMax-Hailuo-H3"].ref2va_model == "minimax-h3-ref2va"

    with pytest.raises(ValueError, match="no configured workflow"):
        pool.workflow_for_model("unknown-model")
    with pytest.raises(ValueError, match="no configured workflow"):
        pool.workflow_for_model(None)

    # Swapping model_workflows changes both configuration_revision and base_configuration_revision.
    raw_swapped = deepcopy(raw)
    raw_swapped["pools"][0]["adapter"]["model_workflows"] = {
        "minimax-h3": "ref2va",
        "minimax-h3-ref2va": "fl2va",
    }
    raw_swapped["minimax_api"]["models"]["MiniMax-Hailuo-H3"] = {
        "fl2va_model": "minimax-h3-ref2va",
        "ref2va_model": "minimax-h3",
        "regeneration_model": "minimax-h3",
    }
    cfg_swapped = parse_config(raw_swapped)
    swapped_pool = cfg_swapped.pools_by_id["minimax-h3-combined"]
    assert swapped_pool.configuration_revision != pool.configuration_revision
    assert swapped_pool.base_configuration_revision != pool.base_configuration_revision


@pytest.mark.parametrize(
    "mutator,pattern",
    [
        (
            lambda r: r["pools"][0]["adapter"].pop("model_workflows"),
            "model_workflows must be a non-empty mapping",
        ),
        (
            lambda r: r["pools"][0]["adapter"]["model_workflows"].pop("minimax-h3-ref2va"),
            "model_workflows keys must match served_models",
        ),
        (
            lambda r: r["pools"][0]["adapter"]["model_workflows"].update(
                {"extra-model": "fl2va"}
            ),
            "model_workflows keys must match served_models",
        ),
        (
            lambda r: r["pools"][0]["adapter"]["model_workflows"].update(
                {"minimax-h3": "combined"}
            ),
            "must be 'fl2va' or 'ref2va'",
        ),
        (
            lambda r: r["pools"][0]["adapter"].update({"workflow": "fl2va"}),
            "only allowed when workflow is 'combined'",
        ),
        (
            lambda r: r["pools"][1]["adapter"].update(
                {"workflow": "combined", "model_workflows": {"seedvr2-sr-only-internal": "fl2va"}}
            ),
            "only supported by minimax_h3",
        ),
        (
            lambda r: r["minimax_api"]["models"]["MiniMax-Hailuo-H3"].update(
                {"fl2va_model": "minimax-h3-ref2va"}
            ),
            "fl2va_model must reference a configured minimax_h3 fl2va model",
        ),
        (
            lambda r: r["minimax_api"]["models"]["MiniMax-Hailuo-H3"].update(
                {"ref2va_model": "minimax-h3"}
            ),
            "ref2va_model must reference a configured minimax_h3 ref2va model",
        ),
    ],
)
def test_combined_config_rejects_invalid_mappings_and_routes(tmp_path, mutator, pattern):
    raw = _full_raw_config(tmp_path, with_pipeline=True)
    mutator(raw)
    with pytest.raises(ValueError, match=pattern):
        parse_config(raw)


async def test_models_endpoint_exposes_distinct_capabilities_per_model_on_combined_pool(
    tmp_path,
):
    cfg = parse_config(_full_raw_config(tmp_path, with_pipeline=False))
    _store, _artifacts, _dispatcher, service = _stack(
        cfg, {"minimax-h3-combined": FakeClient()}
    )
    client = TestClient(TestServer(create_app(service)))
    await client.start_server()
    try:
        resp = await client.get("/v1/models")
        assert resp.status == 200
        body = await resp.json()
        by_id = {entry["id"]: entry for entry in body["data"]}
        assert set(by_id) == {"minimax-h3", "minimax-h3-ref2va"}

        fl_caps = by_id["minimax-h3"]["video_capabilities"]
        assert fl_caps["workflow"] == "fl2va"
        assert fl_caps["max_references"] == 2
        assert fl_caps["video_formats"] == []
        assert fl_caps["audio_formats"] == []
        assert fl_caps["supports_adaptive_ratio"] is True

        ref_caps = by_id["minimax-h3-ref2va"]["video_capabilities"]
        assert ref_caps["workflow"] == "ref2va"
        assert ref_caps["max_references"] == 12
        assert ref_caps["video_formats"] == ["mp4", "mov"]
        assert ref_caps["audio_formats"] == ["wav"]
        assert ref_caps["supports_adaptive_ratio"] is False
    finally:
        await client.close()


def test_combined_adapter_normalizes_and_builds_wire_payloads_per_model(
    tmp_path, monkeypatch
):
    pool_raw = _combined_pool_dict(
        execution_mode="detached",
        reference_transport="shared_files_v1",
        shared_storage_id="storage-combined",
    )
    raw = _full_raw_config(tmp_path, with_pipeline=False)
    raw["pools"] = [pool_raw]
    cfg = parse_config(raw)
    adapter = MiniMaxH3VideoAdapter(cfg.pools[0])

    # 1. T2VA on minimax-h3
    norm_t2v = adapter.normalize_request(_base_fields("minimax-h3"), [], "minimax-h3")
    assert norm_t2v["workflow"] == "fl2va"
    assert norm_t2v["task"] == "t2va"
    payload_t2v = adapter.build_worker_payload(norm_t2v, [], tmp_path)
    assert payload_t2v["nvext"]["task"] == "t2va"
    assert "input_reference" not in payload_t2v

    # 2. FL2VA 2 keyframes on minimax-h3 using shared_files_v1
    task_root = tmp_path / "task-fl"
    (task_root / "inputs").mkdir(parents=True)
    uploads = [_png_upload(task_root / "inputs", ordinal=0), _png_upload(task_root / "inputs", ordinal=1)]
    manifest = [u.manifest_entry(relative_to=task_root) for u in uploads]
    (task_root / "input-manifest.json").write_text(json.dumps(manifest))
    (task_root / "_artifact.json").write_text(
        json.dumps(
            {
                "deployment_id": "combined-test",
                "pool_id": "minimax-h3-combined",
                "task_id": "task-fl",
            }
        )
    )
    norm_fl = adapter.normalize_request(_base_fields("minimax-h3"), uploads, "minimax-h3")
    assert norm_fl["workflow"] == "fl2va"
    assert norm_fl["task"] == "fl2va"
    payload_fl = adapter.build_worker_payload(norm_fl, manifest, task_root)
    assert payload_fl["nvext"]["task"] == "fl2va"
    fl_env = json.loads(payload_fl["input_reference"])
    assert fl_env["type"] == "dingo_h3_shared_inputs_v1"
    assert fl_env["workflow"] == "fl2va"
    assert fl_env["frame_indices"] == [0, -1]

    # 3. FL2VA reverse anchors [-1, 0] falls back to inline with reversed order
    fields_rev = {**_base_fields("minimax-h3"), "frame_indices": ["[-1, 0]"]}
    norm_rev = adapter.normalize_request(fields_rev, uploads, "minimax-h3")
    assert "shared_inputs" not in norm_rev
    payload_rev = adapter.build_worker_payload(norm_rev, manifest, task_root)
    assert payload_rev["nvext"]["task"] == "fl2va"
    rev_list = json.loads(payload_rev["input_reference"])
    assert isinstance(rev_list, list) and len(rev_list) == 2

    # 4. Ref2VA mixed media on minimax-h3-ref2va using shared_files_v1
    probes = {
        0: h3_module._MediaProbe("image", width=512, height=512, content_type="image/png"),
        1: h3_module._MediaProbe("video", width=512, height=512, fps=24.0, duration_s=3.0, content_type="video/mp4"),
        2: h3_module._MediaProbe("audio", duration_s=3.0, content_type="audio/wav"),
    }
    monkeypatch.setattr(h3_module, "_probe_upload", lambda upload, _limits: probes[upload.ordinal])
    ref_root = tmp_path / "task-ref"
    (ref_root / "inputs").mkdir(parents=True)
    ref_uploads = []
    for idx, (fname, ctype, content) in enumerate(
        [
            ("0.png", "image/png", b"\x89PNG\r\n\x1a\npayload"),
            ("1.mp4", "video/mp4", _MINIMAL_MP4),
            ("2.wav", "audio/wav", b"RIFF\x04\x00\x00\x00WAVE"),
        ]
    ):
        p = ref_root / "inputs" / fname
        p.write_bytes(content)
        ref_uploads.append(
            UploadedArtifact("input_references", idx, fname, ctype, p, len(content), hashlib.sha256(content).hexdigest())
        )
    ref_manifest = [u.manifest_entry(relative_to=ref_root) for u in ref_uploads]
    (ref_root / "input-manifest.json").write_text(json.dumps(ref_manifest))
    (ref_root / "_artifact.json").write_text(
        json.dumps(
            {
                "deployment_id": "combined-test",
                "pool_id": "minimax-h3-combined",
                "task_id": "task-ref",
            }
        )
    )
    norm_ref = adapter.normalize_request(
        _base_fields("minimax-h3-ref2va"), ref_uploads, "minimax-h3-ref2va"
    )
    assert norm_ref["workflow"] == "ref2va"
    assert norm_ref["task"] == "ref2va"
    payload_ref = adapter.build_worker_payload(norm_ref, ref_manifest, ref_root)
    assert payload_ref["nvext"]["task"] == "ref2va"
    ref_env = json.loads(payload_ref["input_reference"])
    assert ref_env["type"] == "dingo_h3_shared_inputs_v1"
    assert ref_env["workflow"] == "ref2va"
    assert ref_env["frame_indices"] is None

    # 5. Cross-workflow negative checks on the same combined pool:
    # Video upload to minimax-h3 (FL2VA) must be rejected.
    with pytest.raises(GatewayError) as fl_err:
        adapter.normalize_request(_base_fields("minimax-h3"), ref_uploads, "minimax-h3")
    assert fl_err.value.code == "unsupported_reference_combination"

    # frame_indices to minimax-h3-ref2va must be rejected.
    with pytest.raises(GatewayError) as ref_err:
        adapter.normalize_request(
            {**_base_fields("minimax-h3-ref2va"), "frame_indices": ["[0]"]},
            [ref_uploads[0]],
            "minimax-h3-ref2va",
        )
    assert ref_err.value.code == "unsupported_parameter"


async def test_gateway_to_worker_combined_contract_end_to_end(tmp_path, monkeypatch):
    """Verify Gateway build_worker_payload output is directly accepted by Worker combined adapter."""
    monkeypatch.setenv("DINGO_H3_SHARED_INPUTS_ENABLED", "1")
    monkeypatch.setenv("DINGO_H3_SHARED_INPUTS_STORAGE_ID", "storage-e2e")

    raw = _full_raw_config(tmp_path, with_pipeline=False)
    raw["pools"] = [
        _combined_pool_dict(
            execution_mode="detached",
            reference_transport="shared_files_v1",
            shared_storage_id="storage-e2e",
        )
    ]
    cfg = parse_config(raw)
    gw_adapter = MiniMaxH3VideoAdapter(cfg.pools[0])
    worker_adapter = MiniMaxH3RequestAdapter(
        "combined", str(tmp_path / "worker-media"), 100 * 1024**2
    )

    class _Loader:
        @staticmethod
        def _open_image_sync(stream):
            with Image.open(stream) as img:
                return img.convert("RGB")

        async def load_image(self, ref):
            return Image.new("RGB", (64, 64), "red")

    def _builder(req, image=None):
        sp = SimpleNamespace(width=1344, height=768, extra_args={})
        inp = SimpleNamespace(prompt={"prompt": req.prompt}, sampling_params_list=[sp])
        if image is not None:
            inp.prompt["multi_modal_data"] = {"image": image}
        return inp

    # A) T2VA payload -> Worker combined adapter
    norm_t2v = gw_adapter.normalize_request(_base_fields("minimax-h3"), [], "minimax-h3")
    wire_t2v = gw_adapter.build_worker_payload(norm_t2v, [], tmp_path)
    req_t2v = NvCreateVideoRequest.model_validate(wire_t2v)
    loaded_t2v = await worker_adapter.load_reference(req_t2v, _Loader())
    eng_t2v = worker_adapter.build_engine_inputs(req_t2v, loaded_t2v, _builder)
    assert eng_t2v.sampling_params_list[0].extra_args["task"] == "t2va"
    assert eng_t2v.sampling_params_list[0].extra_args["aspect_ratio"] == "16:9"

    # B) Ref2VA shared payload -> Worker combined adapter
    pvc = tmp_path / "pvc"
    task_root = pvc / "combined-test/v1/pools/minimax-h3-combined/tasks/t-ref"
    (task_root / "inputs").mkdir(parents=True)
    img_upload = _png_upload(task_root / "inputs", ordinal=0)
    manifest = [img_upload.manifest_entry(relative_to=task_root)]
    (task_root / "input-manifest.json").write_text(json.dumps(manifest))
    (task_root / "_artifact.json").write_text(
        json.dumps(
            {
                "deployment_id": "combined-test",
                "pool_id": "minimax-h3-combined",
                "task_id": "t-ref",
            }
        )
    )
    norm_ref = gw_adapter.normalize_request(
        _base_fields("minimax-h3-ref2va"), [img_upload], "minimax-h3-ref2va"
    )
    wire_ref = gw_adapter.build_worker_payload(norm_ref, manifest, task_root)
    env = json.loads(wire_ref["input_reference"])
    env["attempt"] = 1
    env["execution_token"] = "a" * 32
    wire_ref["input_reference"] = json.dumps(env)

    identity = SimpleNamespace(
        deployment_id="combined-test",
        pool_id="minimax-h3-combined",
        task_id="t-ref",
        attempt=1,
        execution_token="a" * 32,
    )
    validate(env, storage_id="storage-e2e", workflow="combined", identity=identity)
    session = SharedInputSession(env, worker_adapter, pvc, identity)
    await session.prepare()
    req_ref = NvCreateVideoRequest.model_validate(wire_ref)
    tok = CURRENT.set(session)
    try:
        loaded_ref = await worker_adapter.load_reference(req_ref, _Loader())
        eng_ref = worker_adapter.build_engine_inputs(req_ref, loaded_ref, _builder)
        assert eng_ref.sampling_params_list[0].extra_args["task"] == "ref2va"
        assert len(eng_ref.prompt["multi_modal_data"]["image"]) == 1
    finally:
        CURRENT.reset(tok)
        session.cleanup()


def test_context_ir_validation_uses_model_workflow_on_combined_pool(tmp_path):
    cfg = parse_config(_full_raw_config(tmp_path, with_pipeline=True))
    pool = cfg.pools_by_id["minimax-h3-combined"]
    adapters = {pool.pool_id: MiniMaxH3VideoAdapter(pool)}
    service = SimpleNamespace(
        config=cfg,
        adapters=adapters,
        resolve_pool=lambda model: cfg.pool_for_model(model),
    )
    task_root = tmp_path / "ctx"
    (task_root / "inputs").mkdir(parents=True)
    img = _png_upload(task_root / "inputs", ordinal=0)

    # minimax-h3 -> FL2VA roles allowed
    fl_res = normalize_context_ir(
        service,
        {
            "model": ["minimax-h3"],
            "prompt": ["first frame test"],
            "seconds": ["5"],
            "reference_options": [json.dumps([{"index": 0, "role": "frame_anchor_first"}])],
        },
        [img],
    )
    assert fl_res["mode"] == "i2va"

    # minimax-h3 -> Ref2VA role rejected
    with pytest.raises(GatewayError) as fl_bad:
        normalize_context_ir(
            service,
            {
                "model": ["minimax-h3"],
                "prompt": ["wrong role"],
                "seconds": ["5"],
                "reference_options": [json.dumps([{"index": 0, "role": "subject"}])],
            },
            [img],
        )
    assert fl_bad.value.code == "invalid_reference_role"

    # minimax-h3-ref2va -> Ref2VA role allowed
    ref_res = normalize_context_ir(
        service,
        {
            "model": ["minimax-h3-ref2va"],
            "prompt": ["subject test"],
            "seconds": ["5"],
            "reference_options": [json.dumps([{"index": 0, "role": "subject"}])],
        },
        [img],
    )
    assert ref_res["mode"] == "ref2va"

    # minimax-h3-ref2va -> FL2VA role rejected
    with pytest.raises(GatewayError) as ref_bad:
        normalize_context_ir(
            service,
            {
                "model": ["minimax-h3-ref2va"],
                "prompt": ["wrong role"],
                "seconds": ["5"],
                "reference_options": [json.dumps([{"index": 0, "role": "frame_anchor_first"}])],
            },
            [img],
        )
    assert ref_bad.value.code == "invalid_reference_role"


def test_combined_pool_capacity_filter_only_accepts_combined_workers(tmp_path):
    raw = _full_raw_config(tmp_path, with_pipeline=False)
    raw["pools"] = [
        _combined_pool_dict(
            execution_mode="detached",
            reference_transport="shared_files_v1",
            shared_storage_id="storage-cap",
        )
    ]
    cfg = parse_config(raw)
    pool_state = SimpleNamespace(
        config=cfg.pools[0],
        instance_ids=[101, 102, 103],
        shared_inputs={
            101: {"storage_id": "storage-cap", "workflow": "combined"},
            102: {"storage_id": "storage-cap", "workflow": "fl2va"},
            103: {"storage_id": "storage-cap", "workflow": "ref2va"},
        },
        capacity_cache={
            101: (1, time.monotonic() + 30),
            102: (1, time.monotonic() + 30),
            103: (1, time.monotonic() + 30),
        },
    )
    slots = video_worker_slots(
        pool_state,
        {"shared_inputs": {"storage_id": "storage-cap", "protocol": "shared_files_v1"}},
    )
    assert slots == [(101, 0)]


async def test_two_replica_combined_pool_dispatches_fl2va_and_ref2va_concurrently_without_collision(
    tmp_path,
):
    class _TwoReplicaClient:
        def __init__(self):
            self.active_instances = [101, 102]
            self.calls: list[tuple[int, dict]] = []
            self.entered = asyncio.Event()
            self.release = asyncio.Event()
            self.inflight_per_instance: dict[int, int] = {}
            self.max_per_instance: dict[int, int] = {}

        def instance_ids(self):
            return list(self.active_instances)

        async def direct(self, payload, instance_id, context):
            self.calls.append((instance_id, payload))

            async def _stream():
                cur = self.inflight_per_instance.get(instance_id, 0) + 1
                self.inflight_per_instance[instance_id] = cur
                self.max_per_instance[instance_id] = max(
                    self.max_per_instance.get(instance_id, 0), cur
                )
                if len(self.calls) >= 2:
                    self.entered.set()
                try:
                    await self.release.wait()
                    yield {
                        "status": "completed",
                        "data": [
                            {
                                "output_format": "mp4",
                                "b64_json": base64.b64encode(_MINIMAL_MP4).decode(),
                            }
                        ],
                        "inference_time_s": 0.01,
                    }
                finally:
                    self.inflight_per_instance[instance_id] -= 1

            return _stream()

    raw = _full_raw_config(tmp_path, with_pipeline=False)
    raw["pools"] = [_combined_pool_dict(execution_mode="stream")]
    cfg = parse_config(raw)
    endpoint = _TwoReplicaClient()
    _store, _artifacts, _dispatcher, service = _stack(
        cfg, {"minimax-h3-combined": endpoint}
    )
    client = TestClient(TestServer(create_app(service)))
    await client.start_server()
    try:
        # Submit 1 FL2VA (T2VA) and 1 Ref2VA (with 1 PNG image) concurrently.
        form_fl = _multipart_form("minimax-h3")
        img_bytes = (tmp_path / "ref.png")
        Image.new("RGB", (512, 512), "blue").save(img_bytes)
        form_ref = _multipart_form("minimax-h3-ref2va")
        part = form_ref.append(img_bytes.read_bytes(), {"Content-Type": "image/png"})
        part.set_content_disposition(
            "form-data", name="input_reference", filename="ref.png"
        )

        r1, r2 = await asyncio.gather(
            client.post("/v1/videos", data=form_fl),
            client.post("/v1/videos", data=form_ref),
        )
        assert r1.status == 202 and r2.status == 202
        id1 = (await r1.json())["id"]
        id2 = (await r2.json())["id"]

        await asyncio.wait_for(endpoint.entered.wait(), timeout=2.0)
        # Both replicas should be busy simultaneously (no collision on a single worker).
        assert {inst for inst, _ in endpoint.calls} == {101, 102}
        assert all(m == 1 for m in endpoint.max_per_instance.values())
        tasks_sent = {payload["nvext"]["task"] for _, payload in endpoint.calls}
        assert tasks_sent == {"t2va", "ref2va"}

        endpoint.release.set()
        for tid in (id1, id2):
            for _ in range(200):
                st = await (await client.get(f"/v1/videos/{tid}")).json()
                if st["status"] == "completed":
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail(f"task {tid} did not complete")

        # Simulate replica 102 dropping out; subsequent FL2VA & Ref2VA both failover to 101.
        endpoint.active_instances = [101]
        await asyncio.sleep(0.05)
        r3 = await client.post("/v1/videos", data=_multipart_form("minimax-h3"))
        assert r3.status == 202
        id3 = (await r3.json())["id"]
        for _ in range(200):
            st = await (await client.get(f"/v1/videos/{id3}")).json()
            if st["status"] == "completed":
                break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("failover task did not complete")
        assert endpoint.calls[-1][0] == 101
        assert endpoint.calls[-1][1]["nvext"]["task"] == "t2va"
    finally:
        await client.close()
