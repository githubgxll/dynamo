# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Consumer tests for the shared cache_logical contract.

These run without SGLang or Dynamo installed: the contract module is
dependency-free by design so the frontend processor and the SGLang
workers cannot drift.
"""

import pytest

from dingo.common.cache_logical import (
    CACHE_LOGICAL_DEGRADED_REASONS,
    build_kv_cache_write_receipt,
    project_receipt_public_prompt_tokens,
    validate_cache_logical_options,
    validate_cache_logical_receipt,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
]


VALID_POLICY = {
    "scope": "ba7816bf8f01cfea",
    "operation_id": "req-example-01",
    "logical": "shadow",
}

APPLIED = {
    "state": "applied",
    "cached": 0,
    "write": 640,
    "lookup_ms": 2,
    "billing_ttl_s": 300,
}


class TestPolicyValidation:
    """The request side: admission-resolved cache_logical_options."""

    @pytest.mark.parametrize(
        "policy",
        [
            VALID_POLICY,
            {**VALID_POLICY, "logical": "off"},
            {**VALID_POLICY, "logical": "on"},
            {**VALID_POLICY, "operation_id": "x" * 128},
            # Unknown extensions are dropped, not authorization failures.
            {**VALID_POLICY, "extra": "ignored"},
        ],
    )
    def test_valid_policies_pass(self, policy):
        assert validate_cache_logical_options(policy) == {
            "scope": policy["scope"],
            "operation_id": policy["operation_id"],
            "logical": policy["logical"],
        }

    @pytest.mark.parametrize(
        "policy",
        [
            None,
            "not-a-mapping",
            42,
            {},
            # scope: exactly 16 lowercase hex chars.
            {**VALID_POLICY, "scope": "ba7816bf8f01cfe"},
            {**VALID_POLICY, "scope": "ba7816bf8f01cfeaa"},
            {**VALID_POLICY, "scope": "BA7816BF8F01CFEA"},
            {**VALID_POLICY, "scope": "zz7816bf8f01cfea"},
            {**VALID_POLICY, "scope": 1234567890123456},
            {**VALID_POLICY, "scope": None},
            # operation_id: non-empty, <=128 bytes.
            {**VALID_POLICY, "operation_id": ""},
            {**VALID_POLICY, "operation_id": None},
            {**VALID_POLICY, "operation_id": "x" * 129},
            {**VALID_POLICY, "operation_id": " européen" * 15},  # 135 bytes
            # logical: three modes only; bools are not strings.
            {**VALID_POLICY, "logical": "enforce"},
            {**VALID_POLICY, "logical": True},
            {**VALID_POLICY, "logical": None},
            {**VALID_POLICY, "logical": ""},
            # Missing keys.
            {"scope": "ba7816bf8f01cfea", "operation_id": "op-1"},
            {"scope": "ba7816bf8f01cfea", "logical": "on"},
            {"operation_id": "op-1", "logical": "on"},
        ],
    )
    def test_invalid_policies_are_rejected(self, policy):
        """A public request forging the wire shape gains nothing: absent
        or malformed never becomes an authorized policy."""
        assert validate_cache_logical_options(policy) is None


class TestReceiptValidation:
    """The receipt side: engine-reported cache_logical blocks."""

    def test_applied_block_passes_with_all_four_fields(self):
        assert validate_cache_logical_receipt(APPLIED) == dict(APPLIED)

    @pytest.mark.parametrize(
        "block",
        [
            None,
            "not-a-block",
            42,
            {},
            # Unknown states never pass.
            {"state": "unknown", "cached": 0, "write": 640,
             "lookup_ms": 2, "billing_ttl_s": 300},
            {"state": "off", "cached": 0},
            # Applied requires all four fields as non-negative non-bool
            # int32s; partial, negative, bool, float and overflow fail.
            {"state": "applied", "write": 640, "lookup_ms": 2,
             "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "lookup_ms": 2,
             "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "write": 640,
             "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "write": 640,
             "lookup_ms": 2},
            {"state": "applied", "cached": -1, "write": 640,
             "lookup_ms": 2, "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "write": True,
             "lookup_ms": 2, "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "write": 640,
             "lookup_ms": 2.5, "billing_ttl_s": 300},
            {"state": "applied", "cached": 0, "write": 640,
             "lookup_ms": 2, "billing_ttl_s": 2**31},
            {"state": "applied", "cached": "0", "write": 640,
             "lookup_ms": 2, "billing_ttl_s": 300},
        ],
    )
    def test_malformed_blocks_are_rejected(self, block):
        assert validate_cache_logical_receipt(block) is None

    def test_degraded_keeps_state_only_and_never_zero_fills(self):
        assert validate_cache_logical_receipt({"state": "degraded"}) == {
            "state": "degraded"
        }
        # A degraded block may carry measured numbers; they must still be
        # dropped — unknowns are not zeros and degraded is not applied.
        block = validate_cache_logical_receipt(
            {
                "state": "degraded",
                "cached": 0,
                "write": 640,
                "lookup_ms": 7,
                "billing_ttl_s": 300,
            }
        )
        assert block == {"state": "degraded", "lookup_ms": 7}

    def test_degraded_lookup_ms_is_type_checked(self):
        for bad in (None, "7", -1, True, 2.5, 2**31):
            assert validate_cache_logical_receipt(
                {"state": "degraded", "lookup_ms": bad}
            ) == {"state": "degraded"}

    def test_degraded_reason_whitelist(self):
        """Only whitelisted low-cardinality reasons ride the block; free
        text never becomes an audit label."""
        for reason in CACHE_LOGICAL_DEGRADED_REASONS:
            assert validate_cache_logical_receipt(
                {"state": "degraded", "reason": reason}
            ) == {"state": "degraded", "reason": reason}
        for bad in ("", "made-up-reason", "redis-host-10.0.0.1", None, 7):
            assert validate_cache_logical_receipt(
                {"state": "degraded", "reason": bad}
            ) == {"state": "degraded"}

    def test_reason_whitelist_is_low_cardinality_and_constant(self):
        # Guards against accidental wide labels: small, stable, lowercase.
        assert len(CACHE_LOGICAL_DEGRADED_REASONS) <= 16
        for reason in CACHE_LOGICAL_DEGRADED_REASONS:
            assert reason == reason.lower()
            assert 3 <= len(reason) <= 32

    def test_engine_reasons_normalize_to_wire_labels(self):
        """The engine's fixed reason names map to exactly one wire label so
        audit aggregation never depends on engine release phrasing."""
        engine_to_wire = {
            "receipt_timeout": "lookup_budget_exceeded",
            # The scheduler-side owner's outward-gate freeze: the receipt
            # deadline elapsed with the multi-rank quorum unconcluded.
            "quorum_pending": "lookup_budget_exceeded",
            "redis_error": "lookup_unavailable",
            "primary_changed": "lookup_unavailable",
            "primary_unavailable": "lookup_unavailable",
            "queue_full": "lookup_unavailable",
            "circuit_open": "lookup_unavailable",
            # The owner's definite-failure names.
            "cycle_unconfigured": "lookup_unavailable",
            "lookup_missing": "lookup_unavailable",
            "op_conflict": "lookup_conflict",
            "op_unavailable": "lookup_conflict",
            "inconsistent_prefix": "lookup_unknown",
            "moving_prefix": "lookup_unknown",
            "invalid_hashes": "page_evidence_conflict",
            "contradictory_evidence": "page_evidence_conflict",
            "invalid_evidence": "page_evidence_missing",
            # Engine capability degradations: no proven page evidence can
            # ever exist for the request.
            "evidence_missing": "page_evidence_missing",
            "radix_insert_skipped": "page_evidence_missing",
            "page_size_unsupported": "page_evidence_missing",
        }
        for engine_reason, wire_label in engine_to_wire.items():
            assert validate_cache_logical_receipt(
                {"state": "degraded", "reason": engine_reason}
            ) == {"state": "degraded", "reason": wire_label}, engine_reason

    def test_aborted_and_abandoned_are_silent(self):
        """A cancelled request surfaces no degraded billing reason at all."""
        for reason in ("aborted", "abandoned"):
            assert validate_cache_logical_receipt(
                {"state": "degraded", "reason": reason}
            ) == {"state": "degraded"}

    def test_unknown_engine_reason_is_dropped(self):
        for bad in (
            "new_engine_reason",
            "Redis Error",
            "receipt_timeout ",
            "redis_host_10.0.0.1_timeout",
        ):
            assert validate_cache_logical_receipt(
                {"state": "degraded", "reason": bad}
            ) == {"state": "degraded"}, bad

    def test_lone_surrogate_operation_id_is_silent_rejection(self):
        """A lone surrogate cannot cross the UTF-8 wire: the policy is
        rejected silently (None), never an exception/HTTP 500."""
        policy = {
            "scope": "ba7816bf8f01cfea",
            "operation_id": "req-\ud800",
            "logical": "on",
        }
        assert validate_cache_logical_options(policy) is None
        policy["operation_id"] = "req-\udfff-op"
        assert validate_cache_logical_options(policy) is None

    def test_scope_rejects_int16_laxness(self):
        """int(scope, 16) accepts whitespace, signs, underscores and
        Unicode digits — none of which is the [0-9a-f]{16} wire format."""
        for scope in (
            " ba7816bf8f01cfe",   # leading space (int() accepts)
            "ba7816bf8f01cfe ",   # trailing space
            "ba7816bf8f01cfe\n",  # trailing newline
            "ba7816bf8f01cfe\t",  # trailing tab
            "ba7816bf8f01cfe+",   # sign
            "+a7816bf8f01cfea",   # leading sign
            "f_f7816bf8f01cfe",   # underscore between digits
            "\uff10a7816bf8f01cf",  # fullwidth zero (16 chars)
            "ｂa7816bf8f01cfe",   # fullwidth b
            "ba7816bf8f01cfe­",    # soft hyphen (16 chars)
        ):
            assert validate_cache_logical_options(
                {"scope": scope, "operation_id": "op", "logical": "on"}
            ) is None, scope

    def test_logical_non_string_is_rejected_not_crashed(self):
        """list/dict/bytes/int/None logical values are rejected without
        exceptions; set membership over non-strings cannot 500."""
        for logical in (["on"], ["off", "on"], {"on": 1}, ("on",), 3, None, True, False, b"on", 1.5):
            assert validate_cache_logical_options(
                {"scope": "ba7816bf8f01cfea", "operation_id": "op", "logical": logical}
            ) is None, logical


PHYSICAL = {
    "prompt_tokens": 670,
    "cached_tokens": 640,
    "cache_write_tokens": 0,
    "cache_write_ttl_s": 300,
}


class TestKvCacheWriteReceipt:
    """The worker→response-layer receipt: one frozen snapshot with both
    groups, physical untouched by the logical view."""

    def test_physical_only_receipt_unchanged(self):
        """Old engine (no policy delivered): plain physical receipt."""
        assert build_kv_cache_write_receipt(dict(PHYSICAL)) == dict(PHYSICAL)

    def test_applied_logical_rides_with_uncached(self):
        """Docs example: P=670, C=640, W=0; logical expired C′=0, W′=640.
        The applied block gains the trusted uncached remainder."""
        receipt = build_kv_cache_write_receipt(
            {
                **PHYSICAL,
                "cache_logical": {
                    "state": "applied",
                    "cached": 0,
                    "write": 640,
                    "lookup_ms": 2,
                    "billing_ttl_s": 300,
                },
            }
        )
        assert receipt["cached_tokens"] == 640  # physical untouched
        assert receipt["cache_logical"] == {
            "state": "applied",
            "cached": 0,
            "write": 640,
            "lookup_ms": 2,
            "billing_ttl_s": 300,
            "uncached": 30,  # 670 - 0 - 640
        }

    def test_degraded_rides_state_only_without_zero_fill(self):
        receipt = build_kv_cache_write_receipt(
            {
                **PHYSICAL,
                "cache_logical": {
                    "state": "degraded",
                    "reason": "lookup_budget_exceeded",
                    "lookup_ms": 7,
                },
            }
        )
        assert receipt["cache_logical"] == {
            "state": "degraded",
            "reason": "lookup_budget_exceeded",
            "lookup_ms": 7,
        }

    def test_quorum_pending_freeze_keeps_physical_and_normalized_reason(self):
        """The owner's outward-gate freeze for a multi-rank group: the
        receipt deadline elapsed with the quorum unconcluded, so the engine
        emits ``degraded/quorum_pending`` with no lookup_ms and no counts.
        The worker must keep the physical group untouched, normalize the
        reason to its wire label (not drop it to a bare degraded block,
        which the Rust meter folds into lookup_unknown), and never
        zero-fill or invent a lookup latency."""
        receipt = build_kv_cache_write_receipt(
            {
                **PHYSICAL,
                "cache_logical": {"state": "degraded", "reason": "quorum_pending"},
            }
        )
        assert receipt["prompt_tokens"] == PHYSICAL["prompt_tokens"]
        assert receipt["cached_tokens"] == PHYSICAL["cached_tokens"]
        assert receipt["cache_write_tokens"] == PHYSICAL["cache_write_tokens"]
        assert receipt["cache_write_ttl_s"] == PHYSICAL["cache_write_ttl_s"]
        assert receipt["cache_logical"] == {
            "state": "degraded",
            "reason": "lookup_budget_exceeded",
        }
        # No lookup latency was measured by the freeze — none may appear.
        assert "lookup_ms" not in receipt["cache_logical"]
        # Degraded never carries counts, cached/write/billing_ttl stay absent.
        for field in ("cached", "write", "billing_ttl_s", "uncached"):
            assert field not in receipt["cache_logical"]

    @pytest.mark.parametrize(
        "logical",
        [
            None,
            "not-a-block",
            {},
            {"state": "unknown"},
            # Partial applied blocks are dropped whole.
            {"state": "applied", "cached": 0, "write": 640, "lookup_ms": 2},
            # Type violations.
            {"state": "applied", "cached": -1, "write": 1,
             "lookup_ms": 0, "billing_ttl_s": 1},
            {"state": "applied", "cached": 0, "write": True,
             "lookup_ms": 0, "billing_ttl_s": 1},
            # C′ > C: logical evidence contradicts the physical hit.
            {"state": "applied", "cached": 641, "write": 0,
             "lookup_ms": 1, "billing_ttl_s": 300},
            # C′ + W′ > P: logical overflow against the receipt's own P.
            {"state": "applied", "cached": 640, "write": 31,
             "lookup_ms": 1, "billing_ttl_s": 300},
        ],
    )
    def test_invalid_logical_drops_without_touching_physical(self, logical):
        """A malformed or out-of-contract logical block never invalidates
        the physical receipt — and never reaches engine_data either."""
        assert build_kv_cache_write_receipt(
            {**PHYSICAL, "cache_logical": logical}
        ) == dict(PHYSICAL)

    @pytest.mark.parametrize(
        "meta_info",
        [
            {},
            {"prompt_tokens": 3, "cached_tokens": 1},
            {"prompt_tokens": 3, "cached_tokens": 1,
             "cache_write_tokens": 2, "cache_write_ttl_s": None},
            {"prompt_tokens": 3, "cached_tokens": 1,
             "cache_write_tokens": "2", "cache_write_ttl_s": 90},
            {"prompt_tokens": True, "cached_tokens": 1,
             "cache_write_tokens": 2, "cache_write_ttl_s": 90},
            {"prompt_tokens": 3, "cached_tokens": -1,
             "cache_write_tokens": 2, "cache_write_ttl_s": 90},
            # C + W > P: the physical identity itself fails.
            {"prompt_tokens": 3, "cached_tokens": 2,
             "cache_write_tokens": 2, "cache_write_ttl_s": 90},
        ],
    )
    def test_invalid_physical_emits_no_receipt_at_all(self, meta_info):
        """Physical group invalid → no receipt (no logical block either),
        never zero-filled."""
        assert build_kv_cache_write_receipt(meta_info) == {}

    def test_zero_ttl_is_valid_unprotected_receipt(self):
        receipt = build_kv_cache_write_receipt(
            {
                "prompt_tokens": 300,
                "cached_tokens": 128,
                "cache_write_tokens": 160,
                "cache_write_ttl_s": 0,
            }
        )
        assert receipt["cache_write_ttl_s"] == 0


class TestPublicPromptProjection:
    """The Kimi uncounted-stub projection: public P shrink re-validates the
    logical group so an invalid receipt never reaches old consumers."""

    def _receipt_with_logical(self, *, cached, write, prompt=1002):
        return {
            "prompt_tokens": prompt,
            "cached_tokens": 600,
            "cache_write_tokens": 384,
            "cache_write_ttl_s": 3600,
            "cache_logical": {
                "state": "applied",
                "cached": cached,
                "write": write,
                "lookup_ms": 2,
                "billing_ttl_s": 3600,
                "uncached": prompt - cached - write,
            },
        }

    def test_projection_shrinks_p_and_recomputes_uncached(self):
        receipt = self._receipt_with_logical(cached=600, write=384)
        projected = project_receipt_public_prompt_tokens(receipt, 2)
        assert projected["prompt_tokens"] == 1000
        assert projected["cached_tokens"] == 600  # raw, never shrunk
        assert projected["cache_logical"]["uncached"] == 1000 - 600 - 384

    def test_logical_overflow_after_projection_is_dropped(self):
        """C′+W′ fits the physical P but not the public P: the block is
        dropped, not clamped into a billable shape; the physical group
        survives for the Rust meter to reject as out-of-contract."""
        # 600 + 401 = 1001 <= 1002 (physical) but > 1000 (public).
        receipt = self._receipt_with_logical(cached=600, write=401)
        assert 600 + 401 <= 1002
        projected = project_receipt_public_prompt_tokens(receipt, 2)
        assert projected["prompt_tokens"] == 1000
        assert 600 + 401 > 1000
        assert "cache_logical" not in projected
        assert projected["cached_tokens"] == 600

    def test_logical_cached_over_physical_is_dropped(self):
        receipt = self._receipt_with_logical(cached=601, write=0)
        projected = project_receipt_public_prompt_tokens(receipt, 2)
        # C′ > C is out of contract regardless of the P projection.
        assert "cache_logical" not in projected

    def test_degraded_block_survives_projection_untouched(self):
        receipt = {
            "prompt_tokens": 1002,
            "cached_tokens": 600,
            "cache_write_tokens": 0,
            "cache_write_ttl_s": 300,
            "cache_logical": {"state": "degraded", "reason": "lookup_unavailable"},
        }
        projected = project_receipt_public_prompt_tokens(receipt, 2)
        assert projected["cache_logical"] == {
            "state": "degraded",
            "reason": "lookup_unavailable",
        }

    def test_zero_uncounted_returns_receipt_unchanged(self):
        receipt = self._receipt_with_logical(cached=600, write=384)
        assert project_receipt_public_prompt_tokens(receipt, 0) is receipt

    def test_non_dict_receipt_forwarded_for_downstream_rejection(self):
        assert (
            project_receipt_public_prompt_tokens("not-a-receipt", 2)
            == "not-a-receipt"
        )
