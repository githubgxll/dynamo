# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared validation of the trusted logical cache-billing contract.

Both projection boundaries use this single frozen rule-set so the Python
frontend processor and the SGLang worker hand-off cannot drift:

- ``request`` side: the admission-resolved ``cache_logical_options``
  object (scope / operation_id / logical) that only a trusted Nexus
  entry may produce. A public request forging the wire shape never
  gains a policy because the server-owned field is absent.
- ``receipt`` side: the engine-reported ``cache_logical`` block that
  rides ``meta_info`` / ``engine_data.kv_cache_write``. Physical
  accounting (P, C, W_phys, A_phys) is never altered by the logical
  view; unknown degraded values are never zero-filled.

This module deliberately imports nothing beyond the standard library:
it is shared by ``dingo.frontend`` (no SGLang dependency) and
``dingo.sglang`` (SGLang workers).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# --- request side (policy) -------------------------------------------------

LOGICAL_MODES = ("off", "shadow", "on")
_SCOPE_HEX_LENGTH = 16  # SHA-256(canonical_org)[:8] as 16 lowercase hex chars
_SCOPE_HEX_RE = re.compile(r"[0-9a-f]{16}")
_OPERATION_ID_MAX_BYTES = 128

# --- receipt side (engine-reported block) -----------------------------------

CACHE_LOGICAL_APPLIED = "applied"
CACHE_LOGICAL_DEGRADED = "degraded"
_INT32_MAX = 2147483647

# Low-cardinality degraded reasons, safe for audit labels (02 §3: the
# engine's degraded state must carry a bounded reason, never prompt data,
# scope or operation IDs). These are the wire labels Dingo emits upward.
CACHE_LOGICAL_DEGRADED_REASONS = (
    "lookup_budget_exceeded",
    "lookup_unavailable",
    "lookup_conflict",
    "lookup_unknown",
    "page_evidence_conflict",
    "page_evidence_missing",
    "commit_unavailable",
    "internal_error",
)

# The engine (SGLang cache_cycle and its scheduler-side logical owner)
# reports its own fixed low-cardinality reason names. This explicit mapping
# normalizes each known engine name to exactly one wire label so audit
# aggregation never depends on engine release phrasing.
# ``aborted``/``abandoned`` map to None: a cancelled request must not
# surface a degraded billing reason at all. Any unknown or free-text value
# is dropped — it never becomes an audit label.
_ENGINE_DEGRADED_REASON_MAP = {
    "receipt_timeout": "lookup_budget_exceeded",
    # Multi-rank quorum did not conclude before the receipt deadline; the
    # same elapsed-budget condition as receipt_timeout (owner outward gate).
    "quorum_pending": "lookup_budget_exceeded",
    "redis_error": "lookup_unavailable",
    "primary_changed": "lookup_unavailable",
    "primary_unavailable": "lookup_unavailable",
    "queue_full": "lookup_unavailable",
    "circuit_open": "lookup_unavailable",
    # The owner's definite-failure names: no configured ledger, no started
    # admission lookup.
    "cycle_unconfigured": "lookup_unavailable",
    "lookup_missing": "lookup_unavailable",
    "op_conflict": "lookup_conflict",
    "op_unavailable": "lookup_conflict",
    "inconsistent_prefix": "lookup_unknown",
    "moving_prefix": "lookup_unknown",
    "invalid_hashes": "page_evidence_conflict",
    "contradictory_evidence": "page_evidence_conflict",
    "invalid_evidence": "page_evidence_missing",
    # Engine capability degradations: the request can never carry proven
    # page evidence (no published checkpoint / page size off contract).
    "evidence_missing": "page_evidence_missing",
    "radix_insert_skipped": "page_evidence_missing",
    "page_size_unsupported": "page_evidence_missing",
}
# Engine names that mean "this request will not report logical numbers at
# all" — never attach a reason for them.
_ENGINE_DEGRADED_SILENT_REASONS = frozenset({"aborted", "abandoned"})


def validate_cache_logical_options(value: Any) -> dict[str, Any] | None:
    """Return the normalized trusted policy object, or ``None``.

    Only strictly-shaped objects pass: a 16-char lowercase-hex ``scope``
    (SHA-256 of the canonical org, first 8 bytes), a non-empty bounded
    ``operation_id`` (<=128 bytes) and ``logical`` in
    {off, shadow, on}. Malformed, partial or unknown extensions never
    become an authorized policy; ``None`` means "no trusted policy was
    admitted", and the caller must forward nothing so the engine keeps
    its existing physical behavior.
    """
    if not isinstance(value, Mapping):
        return None
    scope = value.get("scope")
    operation_id = value.get("operation_id")
    logical = value.get("logical")
    if not isinstance(scope, str) or len(scope) != _SCOPE_HEX_LENGTH:
        return None
    # int(scope, 16) alone is NOT equivalent to [0-9a-f]{16}: it accepts
    # leading/trailing whitespace, +/- signs, underscores between digits
    # and non-ASCII Unicode digits. Only an ASCII fullmatch is the
    # canonical-org wire format.
    if _SCOPE_HEX_RE.fullmatch(scope) is None:
        return None
    if not isinstance(operation_id, str) or not operation_id:
        return None
    try:
        encoded_len = len(operation_id.encode("utf-8"))
    except UnicodeEncodeError:
        # Lone surrogates cannot cross the UTF-8 wire: reject the policy
        # silently (None) — never a request failure/HTTP 500 — so the
        # request keeps its existing physical behavior.
        return None
    if encoded_len > _OPERATION_ID_MAX_BYTES:
        return None
    if not isinstance(logical, str) or logical not in LOGICAL_MODES:
        return None
    return {"scope": scope, "operation_id": operation_id, "logical": logical}


def validate_cache_logical_receipt(raw: Any) -> dict[str, Any] | None:
    """Return the engine-reported logical block, or ``None``.

    Well-typed engine output only: the ``applied`` form requires all four
    logical fields (``cached``/``write``/``lookup_ms``/``billing_ttl_s``)
    as non-negative non-bool ints within int32; the ``degraded`` form is
    ``state`` + optional ``lookup_ms`` + optional whitelisted low-cardinality
    ``reason`` — its unknown logical numbers are never zero-filled.
    Cross-identity checks against the physical group or public P stay in
    the consumer that owns both groups (Rust ``CacheWriteMeter`` / the
    processor receipt projection); this only vouches for the block itself.
    """
    if not isinstance(raw, Mapping):
        return None
    state = raw.get("state")
    if state not in (CACHE_LOGICAL_APPLIED, CACHE_LOGICAL_DEGRADED):
        return None
    block: dict[str, Any] = {"state": state}
    if state == CACHE_LOGICAL_DEGRADED:
        lookup_ms = raw.get("lookup_ms")
        if _is_int32(lookup_ms):
            block["lookup_ms"] = lookup_ms
        reason = _normalize_degraded_reason(raw.get("reason"))
        if reason is not None:
            block["reason"] = reason
        return block
    for field in ("cached", "write", "lookup_ms", "billing_ttl_s"):
        value = raw.get(field)
        if not _is_int32(value):
            return None
        block[field] = value
    return block


def _normalize_degraded_reason(reason: Any) -> str | None:
    """Map an engine-reported degraded reason to its wire label.

    A wire label passes through unchanged; a known engine name is
    normalized via the explicit map (so audit aggregation never depends on
    engine release phrasing); ``aborted``/``abandoned`` mean "no logical
    report at all" and yield ``None``; anything else — unknown, empty,
    free text, non-string — is dropped and never becomes an audit label.
    """
    if not isinstance(reason, str):
        return None
    if reason in CACHE_LOGICAL_DEGRADED_REASONS:
        return reason
    if reason in _ENGINE_DEGRADED_SILENT_REASONS:
        return None
    return _ENGINE_DEGRADED_REASON_MAP.get(reason)


def build_kv_cache_write_receipt(meta_info: Mapping[str, Any]) -> dict[str, Any]:
    """Build the prefill cache-write receipt read by the response layer.

    The receipt is strictly the engine's own accounting: ``cached_tokens``
    (C, prefix hits), ``cache_write_tokens`` (W, page-aligned new
    insertions) and ``cache_write_ttl_s`` (A, post-precheck applied TTL;
    0 = unprotected), all alongside ``prompt_tokens`` (P). All four must
    be non-negative integers with C+W <= P — a receipt that violates that
    identity cannot be billed and must not be surfaced. Any missing or
    malformed field means the engine reported nothing: this returns an
    empty dict so the HTTP layer emits no protection headers and no write
    accounting — never a zero-filled or request-TTL-derived substitute.

    A strictly valid engine-reported ``cache_logical`` block may ride the
    same frozen snapshot; a malformed block is dropped without invalidating
    the physical group, and a missing block means an old engine on the
    physical path — no synthesized zero block. For an ``applied`` block the
    logical group must also fit this receipt: C′ <= C and
    C′ + W′ <= P; only then is the trusted ``uncached`` remainder
    (= P − C′ − W′) attached, recomputed against the public P whenever a
    projection shrinks it.
    """
    receipt: dict[str, Any] = {}
    for field in (
        "prompt_tokens",
        "cached_tokens",
        "cache_write_tokens",
        "cache_write_ttl_s",
    ):
        value = meta_info.get(field)
        if not _is_int32(value):
            return {}
        receipt[field] = value
    if (
        receipt["cached_tokens"] + receipt["cache_write_tokens"]
        > receipt["prompt_tokens"]
    ):
        return {}
    _attach_cache_logical(receipt, meta_info)
    return receipt


def _attach_cache_logical(
    receipt: dict[str, Any], meta_info: Mapping[str, Any]
) -> None:
    """Attach the engine-confirmed logical block to a valid physical receipt."""
    logical = validate_cache_logical_receipt(meta_info.get("cache_logical"))
    if logical is None:
        return
    if logical["state"] == CACHE_LOGICAL_APPLIED:
        # Only a logical group that fits the receipt's own P may carry the
        # uncached remainder; a logical overflow against the (public)
        # prompt is out of contract and the block is dropped — never
        # clamped into a billable shape. C′<=C is checked against the
        # physical group; C′+W′<=P uses this receipt's P (the processor
        # projects public P before the Rust meter re-validates).
        cached = logical["cached"]
        write = logical["write"]
        if cached > receipt["cached_tokens"]:
            return
        if cached + write > receipt["prompt_tokens"]:
            return
        logical["uncached"] = receipt["prompt_tokens"] - cached - write
    receipt["cache_logical"] = logical


def project_receipt_public_prompt_tokens(
    receipt: Any,
    uncounted_prompt_tokens: int,
) -> Any:
    """Project the prefill receipt onto the public prompt-token metric.

    The receipt's ``prompt_tokens`` is the physical prompt the engine
    measured; the public usage for models with an uncounted generation stub
    (Kimi K3) deducts that stub. The Rust ``CacheWriteMeter`` reads this
    receipt to decide the P header and enforce the ``C+W<=P`` identity, so
    the receipt's P must already be the public value — the same metric the
    final usage reports, not an estimate from the request.

    Only ``prompt_tokens`` is projected. ``cached_tokens`` and
    ``cache_write_tokens`` stay the engine's raw measurements (the deduction
    must not silently shrink C or W); when the stub crosses a page boundary
    the raw parts can exceed the projected P, and the downstream receipt
    validation rejects the receipt as out-of-contract instead of clamping it
    into shape. A non-dict receipt or a non-integer ``prompt_tokens`` is
    returned unchanged so the downstream validation still rejects it.

    The public P shrank, so an attached ``applied`` logical group must still
    fit it (C′+W′ <= P_public; C′ <= C): a logical overflow after the
    projection is dropped so an invalid receipt never reaches old
    consumers — never clamped — and the ``uncached`` remainder is
    recomputed against the public P.
    """
    if uncounted_prompt_tokens <= 0 or not isinstance(receipt, Mapping):
        return receipt
    prompt_tokens = receipt.get("prompt_tokens")
    if not _is_int32(prompt_tokens):
        return receipt
    projected = dict(receipt)
    projected["prompt_tokens"] = max(0, prompt_tokens - uncounted_prompt_tokens)
    logical = projected.get("cache_logical")
    if isinstance(logical, Mapping) and logical.get("state") == CACHE_LOGICAL_APPLIED:
        cached = logical.get("cached")
        write = logical.get("write")
        physical_cached = receipt.get("cached_tokens")
        if (
            not _is_int32(cached)
            or not _is_int32(write)
            or not _is_int32(physical_cached)
            or cached > physical_cached
            or cached + write > projected["prompt_tokens"]
        ):
            projected.pop("cache_logical", None)
        else:
            projected["cache_logical"] = {
                **logical,
                "uncached": projected["prompt_tokens"] - cached - write,
            }
    return projected


def _is_int32(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= _INT32_MAX
    )
