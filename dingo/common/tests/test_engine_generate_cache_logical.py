# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Consumer tests for the trusted logical policy on native SGLang requests.

``build_native_generate_request`` is the real function under test; only the
``sglang``/``dynamo`` import surface is stubbed so the native-request trust
boundary runs identically here and in the engine image. Two installed
engine shapes are exercised: a build whose ``GenerateReqInput`` knows
``cache_logical_options`` (new) and one that only knows the physical
``cache_retention_ttl_s`` (old) — the mixed-version upgrade path.
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
import types

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
]

NEW_ENGINE_FIELDS = {"cache_retention_ttl_s", "cache_logical_options"}
OLD_ENGINE_FIELDS = {"cache_retention_ttl_s"}

TRUSTED_POLICY = {
    "scope": "ba7816bf8f01cfea",
    "operation_id": "req-example-01",
    "logical": "shadow",
}

FORGED_POLICY = {
    "scope": "ffffffffffffffff",
    "operation_id": "smuggled",
    "logical": "on",
}


def _install_stubs(native_fields: set[str]) -> None:
    """Install minimal sglang/dynamo stubs with a configurable dataclass.

    ``native_fields`` selects the installed engine generation: the old
    build carries only the physical TTL field, the new build also carries
    ``cache_logical_options``. The stub is a real dataclass so the module
    TypeAdapter validates payloads exactly like the installed engine.
    """
    base_fields = [
        "input_ids",
        "rid",
        "stream",
        "sampling_params",
        "priority",
        "bootstrap_host",
        "bootstrap_port",
        "bootstrap_room",
        "external_trace_header",
        "routed_dp_rank",
        "lora_path",
        "cache_salt",
        "top_logprobs_num",
    ] + sorted(native_fields)

    _GenerateReqInput = dataclasses.make_dataclass(
        "GenerateReqInput",
        [(name, object, dataclasses.field(default=None)) for name in base_fields],
    )

    sglang = sys.modules.get("sglang") or types.ModuleType("sglang")
    srt = sys.modules.get("sglang.srt") or types.ModuleType("sglang.srt")
    managers = (
        sys.modules.get("sglang.srt.managers")
        or types.ModuleType("sglang.srt.managers")
    )
    io_struct = (
        sys.modules.get("sglang.srt.managers.io_struct")
        or types.ModuleType("sglang.srt.managers.io_struct")
    )
    io_struct.GenerateReqInput = _GenerateReqInput
    sglang.srt = srt
    srt.managers = managers
    sys.modules["sglang"] = sglang
    sys.modules["sglang.srt"] = srt
    sys.modules["sglang.srt.managers"] = managers
    sys.modules["sglang.srt.managers.io_struct"] = io_struct

    if "dynamo" not in sys.modules:
        dynamo = types.ModuleType("dynamo")
        core = types.ModuleType("dynamo._core")
        llm = types.ModuleType("dynamo.llm")
        backend = types.ModuleType("dynamo.llm.backend")
        sys.modules["dynamo"] = dynamo
        sys.modules["dynamo._core"] = core
        sys.modules["dynamo.llm"] = llm
        sys.modules["dynamo.llm.backend"] = backend

    # dingo.common.backend imports the full engine stack; give the shared
    # logprobs module what engine_generate reads from it.
    backend_pkg = (
        sys.modules.get("dingo.common.backend")
        or types.ModuleType("dingo.common.backend")
    )
    logprobs = types.ModuleType("dingo.common.backend.logprobs")
    logprobs.validate_sglang_top_logprobs = lambda *a, **k: None
    logprobs.sglang_top_logprobs_allowed = lambda: False
    backend_pkg.logprobs = logprobs
    sys.modules["dingo.common.backend"] = backend_pkg
    sys.modules["dingo.common.backend.logprobs"] = logprobs


def _load_engine_generate():
    import dingo.sglang.engine_generate as engine_generate

    importlib.reload(engine_generate)
    return engine_generate


def _build(engine_generate, payload=None, **kwargs):
    return engine_generate.build_native_generate_request(
        {"text": "hi"} if payload is None else payload,
        input_ids=[1, 2, 3],
        request_id="rid-1",
        priority=None,
        **kwargs,
    )


class TestNewEngine:
    """Installed engine understands cache_logical_options."""

    @pytest.fixture(autouse=True)
    def _new_engine(self):
        _install_stubs(NEW_ENGINE_FIELDS)
        self.eg = _load_engine_generate()

    def test_trusted_policy_is_injected(self):
        request = _build(self.eg, cache_logical_options=TRUSTED_POLICY)
        assert request.cache_logical_options == dict(TRUSTED_POLICY)

    def test_forged_opaque_payload_policy_is_always_stripped(self):
        """A third-party opaque payload carrying a homonymous object never
        smuggles a policy: the builder pops it unconditionally before any
        trusted re-injection, independent of Rust inbound stripping."""
        request = _build(
            self.eg,
            payload={
                "text": "hi",
                "cache_logical_options": FORGED_POLICY,
            },
        )
        # No trusted argument: the stripped field stays absent.
        assert getattr(request, "cache_logical_options", None) is None

    def test_trusted_argument_wins_over_forged_payload(self):
        request = _build(
            self.eg,
            payload={
                "text": "hi",
                "cache_logical_options": FORGED_POLICY,
            },
            cache_logical_options=TRUSTED_POLICY,
        )
        assert request.cache_logical_options == dict(TRUSTED_POLICY)

    def test_physical_ttl_compatibility_unchanged(self):
        request = _build(
            self.eg,
            cache_retention_ttl_s=1800,
            cache_logical_options=TRUSTED_POLICY,
        )
        assert request.cache_retention_ttl_s == 1800
        assert request.cache_logical_options == dict(TRUSTED_POLICY)

    def test_none_policy_forwards_nothing(self):
        request = _build(self.eg)
        assert getattr(request, "cache_logical_options", None) is None
        assert getattr(request, "cache_retention_ttl_s", None) is None


class TestOldEngine:
    """Installed engine predates cache_logical_options (TTL-only build)."""

    @pytest.fixture(autouse=True)
    def _old_engine(self):
        _install_stubs(OLD_ENGINE_FIELDS)
        self.eg = _load_engine_generate()

    def test_policy_request_degrades_to_physical_not_error(self):
        """The optional logical object is simply not delivered to an old
        engine: inference proceeds on the physical path, and a capability
        request is not a request failure."""
        request = _build(
            self.eg,
            cache_retention_ttl_s=1800,
            cache_logical_options=TRUSTED_POLICY,
        )
        assert getattr(request, "cache_logical_options", None) is None
        # The physical TTL path is untouched by the capability drop.
        assert request.cache_retention_ttl_s == 1800

    def test_old_engine_warning_logs_once_per_process(self, caplog):
        """The capability warning fires on the first request only — a
        mixed fleet must not flood logs at high QPS. Three consecutive
        policy requests on the same module instance yield exactly one
        warning."""
        import logging

        caplog.set_level(logging.WARNING, logger="dingo.sglang.engine_generate")
        for _ in range(3):
            _build(self.eg, cache_logical_options=TRUSTED_POLICY)
        warnings = [
            record
            for record in caplog.records
            if record.levelno == logging.WARNING
            and "cache_logical_options" in record.getMessage()
        ]
        assert len(warnings) == 1

    def test_forged_opaque_payload_policy_is_stripped_on_old_engine(self):
        request = _build(
            self.eg,
            payload={
                "text": "hi",
                "cache_logical_options": FORGED_POLICY,
            },
        )
        assert getattr(request, "cache_logical_options", None) is None

    def test_physical_ttl_still_raises_on_ttl_less_build(self):
        """The pre-existing fail-closed behavior for the physical TTL on
        builds without cache_retention_ttl_s is unchanged."""
        _install_stubs(set())  # TTL-less build
        eg = _load_engine_generate()
        with pytest.raises(ValueError, match="cache_retention_ttl_s"):
            _build(eg, cache_retention_ttl_s=1800)
