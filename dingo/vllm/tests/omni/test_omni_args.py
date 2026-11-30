# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OmniConfig validation and omni argument parsing."""

import argparse
import contextlib
import dataclasses
import logging
import sys
from types import SimpleNamespace

import pytest

from dingo.common.configuration.groups.runtime_args import DynamoRuntimeArgGroup

try:
    import vllm.platforms as vllm_platforms
    from vllm.engine.arg_utils import _compute_kwargs
    from vllm.platforms.interface import UnspecifiedPlatform

    from dingo.vllm import main as vllm_main
    from dingo.vllm.omni.args import (
        FlexibleArgumentParser,
        OmniArgGroup,
        OmniConfig,
        OmniDiffusionKwargs,
        OmniEngineArgs,
        OmniParallelKwargs,
        parse_omni_args,
    )
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    # Building the vLLM argument parser resolves a device; on an accelerator-less
    # host that raises unless a platform is pinned first.
    pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator"),
    pytest.mark.xpu_1,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]

_DIFFUSION_FIELDS = {f.name for f in dataclasses.fields(OmniDiffusionKwargs)}

_PARALLEL_FIELDS = {f.name for f in dataclasses.fields(OmniParallelKwargs)}

_PLATFORM_UNSET = object()

try:
    import vllm.platforms as vllm_platforms
    from vllm.engine.arg_utils import _compute_kwargs
    from vllm.platforms.interface import UnspecifiedPlatform

    from dingo.vllm import main as vllm_main
    from dingo.vllm.omni.args import (
        FlexibleArgumentParser,
        OmniConfig,
        OmniDiffusionKwargs,
        OmniEngineArgs,
        OmniParallelKwargs,
        parse_omni_args,
    )
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)


def _make_omni_config(**overrides) -> OmniConfig:
    """Build a minimal OmniConfig with valid defaults, applying overrides.

    Overrides for diffusion fields (e.g. boundary_ratio) and parallel fields
    (e.g. ulysses_degree) are automatically routed to the correct nested struct.
    """
    diffusion_overrides = {k: v for k, v in overrides.items() if k in _DIFFUSION_FIELDS}
    parallel_overrides = {k: v for k, v in overrides.items() if k in _PARALLEL_FIELDS}
    flat_overrides = {
        k: v
        for k, v in overrides.items()
        if k not in _DIFFUSION_FIELDS and k not in _PARALLEL_FIELDS
    }

    flat_defaults: dict = {
        "namespace": "dynamo",
        "component": "backend",
        "endpoint": None,
        "discovery_backend": "etcd",
        "request_plane": "tcp",
        "event_plane": "nats",
        "connector": [],
        "enable_local_indexer": True,
        "dyn_tool_call_parser": None,
        "dyn_reasoning_parser": None,
        "custom_jinja_template": None,
        "endpoint_types": "chat,completions",
        "dump_config_to": None,
        "multimodal_embedding_cache_capacity_gb": 0,
        "output_modalities": None,
        "media_output_fs_url": "file:///tmp/dynamo_media",
        "media_output_http_url": None,
        "model": "test-model",
        "served_model_name": None,
        "engine_args": SimpleNamespace(),
        "stage_configs_path": None,
        "default_video_fps": 16,
        "request_adapter": None,
        "request_adapter_workflow": None,
        "request_adapter_media_dir": "/tmp/dynamo_media",
        "request_adapter_media_max_bytes": 2 * 1024 * 1024 * 1024,
        "detached_video_task_root": None,
        "detached_video_drain_timeout": 1800.0,
        "tts_max_instructions_length": 500,
        "tts_max_new_tokens_min": 1,
        "tts_max_new_tokens_max": 4096,
        "tts_ref_audio_timeout": 15,
        "tts_ref_audio_max_bytes": 50 * 1024 * 1024,
        "stage_id": None,
        "omni_router": False,
    }
    flat_defaults.update(flat_overrides)

    obj = OmniConfig.__new__(OmniConfig)
    for k, v in flat_defaults.items():
        setattr(obj, k, v)
    obj.diffusion = dataclasses.replace(OmniDiffusionKwargs(), **diffusion_overrides)
    obj.parallel = dataclasses.replace(OmniParallelKwargs(), **parallel_overrides)
    return obj


def test_omni_config_valid_defaults():
    config = _make_omni_config()
    config.validate()


@pytest.mark.parametrize(
    ("env_value", "cli_args", "expected"),
    [
        (None, [], 6),
        ("0", [], 0),
        ("9", [], 9),
        (None, ["--image-png-compression-level", "0"], 0),
        (None, ["--image-png-compression-level", "9"], 9),
        ("9", ["--image-png-compression-level", "0"], 0),
    ],
)
def test_image_png_compression_config(monkeypatch, env_value, cli_args, expected):
    monkeypatch.delenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", raising=False)
    if env_value is not None:
        monkeypatch.setenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", env_value)
    parser = argparse.ArgumentParser()
    DynamoRuntimeArgGroup().add_arguments(parser)
    OmniArgGroup().add_arguments(parser)

    config = OmniConfig.from_cli_args(parser.parse_args(cli_args))
    config.validate()

    assert config.image_png_compression_level == expected


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize("level", ["-1", "10", "1.5"])
def test_invalid_image_png_compression_rejected(monkeypatch, source, level):
    monkeypatch.delenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", raising=False)
    argv = ["--image-png-compression-level", level]
    if source == "environment":
        monkeypatch.setenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", level)
        argv = []

    with pytest.raises((ValueError, SystemExit)):
        parser = argparse.ArgumentParser()
        DynamoRuntimeArgGroup().add_arguments(parser)
        OmniArgGroup().add_arguments(parser)
        config = OmniConfig.from_cli_args(parser.parse_args(argv))
        config.validate()


def test_startup_lora_paths_parse_as_diffusion_options():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(
        ["--lora-path", "/models/fast-a.safetensors", "/models/fast-b.safetensors"]
    )

    assert args.lora_path == [
        "/models/fast-a.safetensors",
        "/models/fast-b.safetensors",
    ]


@pytest.mark.parametrize("source", ["cli", "environment", "omitted"])
def test_component_offload_reaches_diffusion_kwargs(monkeypatch, tmp_path, source):
    raw = '{"mode":"layer","components":["text_encoder"]}'
    monkeypatch.delenv("DYN_OMNI_DIFFUSION_OFFLOAD_CONFIG", raising=False)
    options = []
    if source == "environment":
        monkeypatch.setenv("DYN_OMNI_DIFFUSION_OFFLOAD_CONFIG", raw)
    elif source == "cli":
        options = ["--diffusion-offload-config", raw]

    monkeypatch.setattr(
        sys, "argv", ["dingo.vllm.omni", "--model", str(tmp_path), *options]
    )
    config = parse_omni_args()
    expected = (
        None if source == "omitted" else {"mode": "layer", "components": ["text_encoder"]}
    )
    assert config.diffusion.diffusion_offload_config == expected


@pytest.mark.parametrize("value", ['["text_encoder"]', "invalid-json"])
def test_component_offload_rejects_invalid_cli_config(value):
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--diffusion-offload-config", value])
    assert exc.value.code == 2


def test_ulysses_a2a_permute_parses_as_parallel_option():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(["--ulysses-a2a-permute"])

    assert args.ulysses_a2a_permute is True


def test_fastvideo_vsa_topk_parses_as_diffusion_option():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(["--fastvideo-vsa-topk", "64"])

    assert args.fastvideo_vsa_topk == 64


def test_diffusion_only_options_remain_unset_when_omitted():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args([])

    assert {
        "enable_layerwise_offload": args.enable_layerwise_offload,
        "layerwise_num_gpu_layers": args.layerwise_num_gpu_layers,
        "vae_use_slicing": args.vae_use_slicing,
        "vae_use_tiling": args.vae_use_tiling,
        "boundary_ratio": args.boundary_ratio,
        "enable_cache_dit_summary": args.enable_cache_dit_summary,
        "enable_cpu_offload": args.enable_cpu_offload,
    } == {
        "enable_layerwise_offload": None,
        "layerwise_num_gpu_layers": None,
        "vae_use_slicing": None,
        "vae_use_tiling": None,
        "boundary_ratio": None,
        "enable_cache_dit_summary": None,
        "enable_cpu_offload": None,
    }


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize("layers", [0, 1])
def test_removed_layerwise_gpu_layers_rejected(monkeypatch, source, layers):
    monkeypatch.delenv("DYN_OMNI_LAYERWISE_NUM_GPU_LAYERS", raising=False)
    argv = []
    if source == "environment":
        monkeypatch.setenv("DYN_OMNI_LAYERWISE_NUM_GPU_LAYERS", str(layers))
    else:
        argv = ["--layerwise-num-gpu-layers", str(layers)]
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)
    args = parser.parse_args(argv)
    config = _make_omni_config(layerwise_num_gpu_layers=args.layerwise_num_gpu_layers)

    with pytest.raises(
        ValueError,
        match="--layerwise-num-gpu-layers.*no longer supported.*--enable-layerwise-offload",
    ):
        config.validate()




def test_diffusion_bool_option_preserves_explicit_false():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(["--no-vae-use-tiling"])

    assert args.vae_use_tiling is False


def test_diffusion_bool_environment_option_is_parsed(monkeypatch):
    monkeypatch.setenv("DYN_OMNI_VAE_USE_TILING", "false")
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args([])

    assert args.vae_use_tiling is False


@pytest.mark.parametrize(
    ("env_value", "options", "expected"),
    [
        (None, [], None),
        (None, ["--no-guardrails"], {"guardrails": False}),
        ("true", [], {"guardrails": False}),
        ("false", [], None),
        ("false", ["--no-guardrails"], {"guardrails": False}),
    ],
)
def test_guardrail_option_builds_native_model_config(
    monkeypatch, tmp_path, env_value, options, expected
):
    monkeypatch.delenv("DYN_OMNI_NO_GUARDRAILS", raising=False)
    if env_value is not None:
        monkeypatch.setenv("DYN_OMNI_NO_GUARDRAILS", env_value)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dingo.vllm.omni", "--model", str(tmp_path), *options],
    )

    config = parse_omni_args()

    assert config.diffusion.model_config == expected


def test_invalid_guardrail_environment_value_rejected(monkeypatch):
    monkeypatch.setenv("DYN_OMNI_NO_GUARDRAILS", "maybe")

    with pytest.raises(argparse.ArgumentTypeError, match="expected one of"):
        OmniArgGroup().add_arguments(argparse.ArgumentParser())


def test_guardrail_option_preserves_other_model_settings(monkeypatch):
    monkeypatch.delenv("DYN_OMNI_NO_GUARDRAILS", raising=False)
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)
    args = parser.parse_args(["--no-guardrails"])
    original = {"guardrails": True, "offload_guardrail_models": True}
    args.model_config = original

    config = OmniConfig.from_cli_args(args)

    assert config.diffusion.model_config == {
        "guardrails": False,
        "offload_guardrail_models": True,
    }
    assert original == {"guardrails": True, "offload_guardrail_models": True}


@pytest.mark.parametrize("mode", ["stage_id", "omni_router", "realtime"])
def test_guardrail_option_rejected_for_other_worker_modes(tmp_path, mode):
    config = _make_omni_config(
        no_guardrails=True,
        stage_configs_path=str(tmp_path / "stages.yaml"),
        **{mode: 0 if mode == "stage_id" else True},
    )

    with pytest.raises(ValueError, match="only supported by aggregated Omni workers"):
        config.validate()


@pytest.mark.parametrize("fps", [0, -1, -100])
def test_omni_config_invalid_video_fps(fps):
    config = _make_omni_config(default_video_fps=fps)
    with pytest.raises(ValueError, match="--default-video-fps must be > 0"):
        config.validate()


@pytest.mark.parametrize(
    ("field", "flag"),
    [
        ("ulysses_degree", "--ulysses-degree"),
        ("ring_degree", "--ring-degree"),
        ("text_encoder_tp_size", "--text-encoder-tp-size"),
    ],
)
@pytest.mark.parametrize("degree", [0, -1])
def test_omni_config_invalid_parallel_degree(field, flag, degree):
    config = _make_omni_config(**{field: degree})
    with pytest.raises(ValueError, match=rf"{flag} must be > 0"):
        config.validate()


@pytest.mark.parametrize("ratio", [0, -0.1, 1.01, 2.0])
def test_omni_config_invalid_boundary_ratio(ratio):
    config = _make_omni_config(boundary_ratio=ratio)
    with pytest.raises(ValueError, match=r"--boundary-ratio must be in \(0, 1\]"):
        config.validate()


@pytest.mark.parametrize("ratio", [0.001, 0.5, 0.875, 1.0])
def test_omni_config_valid_boundary_ratio(ratio):
    config = _make_omni_config(boundary_ratio=ratio)
    config.validate()


@pytest.mark.parametrize("topk", [0, -1])
def test_omni_config_invalid_fastvideo_vsa_topk(topk):
    config = _make_omni_config(fastvideo_vsa_topk=topk)
    with pytest.raises(ValueError, match="--fastvideo-vsa-topk must be > 0"):
        config.validate()


def test_negative_stage_id_rejected():
    config = _make_omni_config(stage_id=-1, stage_configs_path="/fake/path.yaml")
    with pytest.raises(ValueError, match="--stage-id must be >= 0"):
        config.validate()


def test_stage_id_requires_stage_configs_path():
    config = _make_omni_config(stage_id=0, stage_configs_path=None)
    with pytest.raises(ValueError, match="--stage-id requires"):
        config.validate()


def test_omni_router_requires_stage_configs_path():
    config = _make_omni_config(omni_router=True, stage_configs_path=None)
    with pytest.raises(ValueError, match="--omni-router requires"):
        config.validate()


def test_stage_id_and_omni_router_mutually_exclusive(tmp_path):
    config = _make_omni_config(
        stage_id=0, omni_router=True, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        config.validate()


def test_stage_id_with_stage_configs_path_valid(tmp_path):
    config = _make_omni_config(
        stage_id=0, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    config.validate()


def test_omni_router_with_stage_configs_path_valid(tmp_path):
    config = _make_omni_config(
        omni_router=True, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    config.validate()


@contextlib.contextmanager
def _no_accelerator():
    """Pin the platform a host with no accelerator resolves to.

    Every builtin plugin declines there and vLLM falls back to
    ``UnspecifiedPlatform``, whose ``device_type`` is the empty string -- the
    state ``DeviceConfig.__post_init__`` raises on. Restores exactly the way
    ``vllm_cpu_platform_when_no_accelerator`` does: *delete* the module-dict
    entry when there was none, so the PEP 562 lazy ``__getattr__`` in
    ``vllm.platforms`` is re-armed for later tests on this worker.
    """
    previous = vllm_platforms.__dict__.get("current_platform", _PLATFORM_UNSET)
    # Cached parser defaults include DeviceConfig from the previous platform.
    _compute_kwargs.cache_clear()
    vllm_platforms.current_platform = UnspecifiedPlatform()
    try:
        yield
    finally:
        _compute_kwargs.cache_clear()
        if previous is _PLATFORM_UNSET:
            del vllm_platforms.current_platform
        else:
            vllm_platforms.current_platform = previous


def _router_argv(tmp_path, *extra):
    return [
        "dingo.vllm.omni",
        "--stage-configs-path",
        str(tmp_path / "stages.yaml"),
        "--model",
        "test-model",
        *extra,
    ]


def test_stage_router_parses_without_an_accelerator(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--omni-router"))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"
    assert config.engine_args.model == "test-model"
    assert config.engine_args.trust_remote_code is False


def test_stage_router_selected_by_environment_parses_without_an_accelerator(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"


def test_stage_router_ignores_engine_options_without_logging_values(
    monkeypatch, tmp_path, caplog
):
    secret = "secret-token-value"
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(
            tmp_path,
            "--omni-router",
            "--hf-token",
            secret,
        ),
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"
    assert "Stage router ignored 2 unrecognized engine argument tokens" in caplog.text
    assert secret not in caplog.text


def test_stage_router_honors_negated_flag_over_environment(monkeypatch, tmp_path):
    # --no-omni-router must win over a truthy DYN_OMNI_ROUTER; losing that
    # would route an engine-building worker onto the reduced parser.
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--no-omni-router"))

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


@pytest.mark.parametrize("warm_cache", [False, True])
def test_stage_worker_still_requires_an_accelerator(monkeypatch, tmp_path, warm_cache):
    _compute_kwargs.cache_clear()
    if warm_cache:
        OmniEngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))
    # Negative control: --stage-id builds an engine, so it must keep failing
    # loudly here rather than being swept up by the router's reduced parser.
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--stage-id", "0"))

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


def test_stage_router_ignores_stage_id_after_end_of_options(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv", _router_argv(tmp_path, "--omni-router", "--", "--stage-id", "0")
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.stage_id is None
    assert config.model == "test-model"


def test_stage_router_ignores_negated_flag_after_end_of_options(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--", "--no-omni-router"))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"


def test_stage_id_keeps_the_full_parser_alongside_omni_router(monkeypatch, tmp_path):
    # --stage-id outranks --omni-router in the pre-scan, so this argv must still
    # build the engine parser. The device error is what observes that choice:
    # the reduced router parser resolves no device, so it would run on to the
    # mutual-exclusion ValueError instead -- a result this argv also produces
    # when the pre-scan is wrong, which is why it is asserted elsewhere.
    monkeypatch.setattr(
        sys, "argv", _router_argv(tmp_path, "--stage-id", "0", "--omni-router")
    )

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


def test_stage_router_accepts_underscore_option_names(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(tmp_path, "--omni-router", "--served_model_name", "public-alias"),
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.served_model_name == "public-alias"
    assert config.engine_args.served_model_name == ["public-alias"]


def test_stage_router_loads_engine_options_from_config(monkeypatch, tmp_path):
    config_path = tmp_path / "router.yaml"
    config_path.write_text(
        "model: config-model\n"
        "served-model-name: [public-alias]\n"
        "trust-remote-code: true\n"
        "revision: test-revision\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dingo.vllm.omni",
            "--stage-configs-path",
            str(tmp_path / "stages.yaml"),
            "--omni-router",
            "--config",
            str(config_path),
        ],
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.model == "config-model"
    assert config.served_model_name == "public-alias"
    assert config.engine_args.served_model_name == ["public-alias"]
    assert config.engine_args.trust_remote_code is True
    assert config.engine_args.revision == "test-revision"


def test_stage_router_honors_disable_log_stats(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(tmp_path, "--omni-router", "--disable-log-stats"),
    )

    with _no_accelerator():
        config = parse_omni_args()

    registered: list[dict] = []
    monkeypatch.setattr(
        vllm_main,
        "register_engine_metrics_callback",
        lambda **kwargs: registered.append(kwargs),
    )
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)

    vllm_main.setup_metrics_collection(
        config, SimpleNamespace(), logging.getLogger(__name__)
    )

    assert config.engine_args.disable_log_stats is True
    assert not registered


def test_omni_engine_args_importable():
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    assert hasattr(OmniEngineArgs, "add_cli_args")
    assert hasattr(OmniEngineArgs, "from_cli_args")


def test_omni_engine_args_add_cli_args_no_extra_params():
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    try:
        from vllm.utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser = FlexibleArgumentParser(add_help=False)
    OmniEngineArgs.add_cli_args(parser)


def test_omni_config_imports_cleanly():
    from dingo.vllm.omni.args import OmniConfig, parse_omni_args

    assert OmniConfig is not None
    assert callable(parse_omni_args)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_rejects_invalid_diffusion_capacity(capacity):
    config = _make_omni_config(max_num_seqs=capacity)
    with pytest.raises(ValueError, match="max-num-seqs"):
        config.validate()


def test_concurrent_h3_requires_step_execution():
    config = _make_omni_config(
        request_adapter="minimax_h3", request_adapter_workflow="fl2va", max_num_seqs=2
    )
    with pytest.raises(ValueError, match="requires --step-execution"):
        config.validate()


def test_concurrent_h3_step_execution_valid():
    config = _make_omni_config(
        request_adapter="minimax_h3",
        request_adapter_workflow="fl2va",
        max_num_seqs=2,
        step_execution=True,
    )
    config.validate()


def test_step_execution_rejects_cache_backend():
    config = _make_omni_config(step_execution=True, cache_backend="cache_dit")
    with pytest.raises(ValueError, match="cannot be combined"):
        config.validate()


def test_request_adapter_is_disabled_by_default():
    config = _make_omni_config()
    assert config.request_adapter is None
    assert config.request_adapter_workflow is None
    config.validate()


@pytest.mark.parametrize("workflow", ["fl2va", "ref2va"])
def test_minimax_h3_request_adapter_requires_explicit_valid_workflow(workflow):
    config = _make_omni_config(
        request_adapter="minimax_h3", request_adapter_workflow=workflow
    )
    config.validate()


def test_minimax_h3_request_adapter_rejects_missing_workflow():
    config = _make_omni_config(request_adapter="minimax_h3")
    with pytest.raises(ValueError, match="requires.*workflow"):
        config.validate()


def test_workflow_without_request_adapter_is_rejected():
    config = _make_omni_config(request_adapter_workflow="fl2va")
    with pytest.raises(ValueError, match="requires --request-adapter"):
        config.validate()


@pytest.mark.parametrize("limit", [0, -1])
def test_request_adapter_media_limit_must_be_positive(limit):
    config = _make_omni_config(request_adapter_media_max_bytes=limit)
    with pytest.raises(ValueError, match="media-max-bytes must be > 0"):
        config.validate()


def test_detached_video_tasks_are_disabled_by_default():
    config = _make_omni_config()
    assert config.detached_video_task_root is None
    config.validate()


def test_detached_video_tasks_require_minimax_adapter():
    config = _make_omni_config(detached_video_task_root="/shared/tasks")
    with pytest.raises(ValueError, match="requires.*minimax_h3"):
        config.validate()


def test_detached_video_tasks_accept_explicit_minimax_adapter():
    config = _make_omni_config(
        request_adapter="minimax_h3",
        request_adapter_workflow="fl2va",
        detached_video_task_root="/shared/tasks",
    )
    config.validate()


@pytest.mark.parametrize("timeout", [0, -1])
def test_detached_video_drain_timeout_must_be_positive(timeout):
    config = _make_omni_config(detached_video_drain_timeout=timeout)
    with pytest.raises(ValueError, match="drain-timeout must be > 0"):
        config.validate()


def test_diffusion_kwargs_expose_runtime_wrapper_fields():
    """Fields previously injected by launch_worker._build_h3_tuned_omni_kwargs
    are now first-class OmniDiffusionKwargs members."""
    expected = {
        "diffusion_compile_dynamic",
        "enable_diffusion_pipeline_profiler",
        "diffusion_attention_backend",
        "diffusion_quantization_config",
    }
    assert expected.issubset(_DIFFUSION_FIELDS), (
        f"Missing diffusion kwargs: {expected - _DIFFUSION_FIELDS}"
    )


def test_parallel_kwargs_expose_runtime_wrapper_fields():
    """Fields previously injected by launch_worker._build_h3_tuned_omni_kwargs
    are now first-class OmniParallelKwargs members."""
    expected = {"text_encoder_tp_size", "vae_parallel_mode"}
    assert expected.issubset(_PARALLEL_FIELDS), (
        f"Missing parallel kwargs: {expected - _PARALLEL_FIELDS}"
    )


def test_diffusion_kwargs_defaults_match_vllm_omni():
    """Defaults match the vLLM-Omni AsyncOmni constructor so existing
    deployments that don't set the new flags see no behavior change."""
    defaults = OmniDiffusionKwargs()
    assert defaults.diffusion_compile_dynamic is False
    assert defaults.enable_diffusion_pipeline_profiler is False
    assert defaults.diffusion_attention_backend is None
    assert defaults.diffusion_quantization_config is None


def test_parallel_kwargs_defaults_match_vllm_omni():
    """Defaults match the vLLM-Omni DiffusionParallelConfig so existing
    deployments that don't set the new flags see no behavior change."""
    defaults = OmniParallelKwargs()
    assert defaults.text_encoder_tp_size == 1
    assert defaults.vae_parallel_mode == "tile"


def test_diffusion_quantization_config_accepts_fp8_json():
    from dingo.vllm.omni.args import _parse_diffusion_json_object

    parsed = _parse_diffusion_json_object(
        '{"method":"fp8","activation_scheme":"dynamic"}'
    )
    assert parsed == {"method": "fp8", "activation_scheme": "dynamic"}


def test_diffusion_quantization_config_empty_returns_none():
    from dingo.vllm.omni.args import _parse_diffusion_json_object

    assert _parse_diffusion_json_object("") is None


def test_diffusion_quantization_config_rejects_non_object():
    import argparse

    from dingo.vllm.omni.args import _parse_diffusion_json_object

    with pytest.raises(argparse.ArgumentTypeError, match="JSON object"):
        _parse_diffusion_json_object('["fp8"]')


def test_diffusion_quantization_config_rejects_invalid_json():
    import argparse

    from dingo.vllm.omni.args import _parse_diffusion_json_object

    with pytest.raises(argparse.ArgumentTypeError, match="valid JSON"):
        _parse_diffusion_json_object("not-json")


def test_omni_config_with_runtime_wrapper_fields_validates():
    """Config with the wrapper fields set validates cleanly."""
    config = _make_omni_config(
        diffusion_compile_dynamic=False,
        enable_diffusion_pipeline_profiler=True,
        diffusion_attention_backend="FLASH_ATTN",
        diffusion_quantization_config={"method": "fp8"},
        text_encoder_tp_size=8,
        vae_parallel_mode="tile",
    )
    config.validate()
