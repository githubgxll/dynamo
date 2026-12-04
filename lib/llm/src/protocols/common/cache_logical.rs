// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trusted logical cache-billing policy (K3/K3.1 TTL) — request admission and
//! response-side receipt validation.
//!
//! The logical view is only ever granted to requests that arrived over the
//! *trusted Nexus ingress*: a dedicated, mTLS-enforced listener whose client
//! CA signs only the Nexus service identity. The public listeners never set
//! the trust marker, so a client-supplied `scope`/`operation_id`/`logical` in
//! request JSON is stripped and never elevated there — regardless of headers,
//! template arguments or any other client-controlled surface.
//!
//! Wire shapes (frozen contract with the Nexus and SGLang slices):
//!
//! * request, inside the admitted `prompt_cache_options` object:
//!   `{"mode":"implicit","ttl":"300s","scope":"ba7816bf8f01cfea",
//!     "operation_id":"req-example-01","logical":"shadow"}` → the internal,
//!   server-owned [`CacheLogicalOptions`] on the request (`cache_logical_options`
//!   when serialized toward the Python processors/worker).
//! * response, inside `engine_data.kv_cache_write.cache_logical`:
//!   `{"state":"applied","cached":0,"write":640,"lookup_ms":2,"billing_ttl_s":300}`
//!   or `{"state":"degraded"}` — the second never carries invented counts.

use serde::{Deserialize, Serialize};

use super::cache_meter::{CacheWriteMeter, MSH_USAGE_VALUE_MAX};

/// Logical billing mode selected per trusted organization + model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogicalMode {
    Off,
    Shadow,
    On,
}

impl LogicalMode {
    /// Strict wire parse: unknown spellings are rejected, not defaulted.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "shadow" => Some(Self::Shadow),
            "on" => Some(Self::On),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::On => "on",
        }
    }
}

/// Byte bound for `operation_id`. Nexus mints stable per-entry IDs; anything
/// longer is treated as malformed, never truncated (a truncated ID would alias
/// distinct operations in the ledger).
pub const OPERATION_ID_MAX_BYTES: usize = 128;

/// `scope` is exactly 16 lowercase hex characters (SHA-256 of the canonical
/// org id, first 8 bytes, hex-encoded) — never a raw digest, nickname, or
/// shared constant.
pub const SCOPE_HEX_LEN: usize = 16;

fn valid_scope(scope: &str) -> bool {
    scope.len() == SCOPE_HEX_LEN
        && scope
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn valid_operation_id(operation_id: &str) -> bool {
    !operation_id.is_empty() && operation_id.len() <= OPERATION_ID_MAX_BYTES
}

/// The trusted logical policy for one request. Server-owned: populated only
/// by [`extract_cache_logical_options`] on the trusted ingress, never
/// deserialized from client JSON (the request field's deserializer discards
/// client values, mirroring `deny_client_cache_retention_ttl`).
///
/// Serialized toward the Python preprocessors/worker under
/// `cache_logical_options` so both serializer chains carry one policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLogicalOptions {
    /// 16 lowercase hex chars: `hex(SHA256(UTF8(canonical_org_id))[0..8])`.
    pub scope: String,
    /// Nexus-minted stable entry ID, constant across channel retries.
    pub operation_id: String,
    pub logical: LogicalMode,
}

impl CacheLogicalOptions {
    /// Strict field validation. No clamping, no defaults: an invalid field
    /// means the request carries no logical policy (physical path only).
    pub fn validate(&self) -> Result<(), &'static str> {
        if !valid_scope(&self.scope) {
            return Err("scope must be 16 lowercase hex characters");
        }
        if !valid_operation_id(&self.operation_id) {
            return Err("operation_id must be a non-empty string of at most 128 bytes");
        }
        Ok(())
    }
}

/// Extract and validate the logical extensions from an admitted
/// `prompt_cache_options` JSON object. Returns `Ok(None)` when the object
/// carries none of the three fields (an `off` request may omit them) and an
/// error naming the malformed field otherwise. Per-field rules:
///
/// * each of `scope`/`operation_id`/`logical` must be *absent or valid* — a
///   malformed or unknown value is an error, never a silently dropped policy;
/// * `logical: "off"` may appear with or without the other two — either way
///   the ledger is not consulted, so `None` is returned for `off`;
/// * any of the three present without `logical` → error (the producer must
///   state the mode explicitly).
///
/// This is a *structure* check only: calling it does not grant trust. Only
/// the trusted-ingress admission path invokes it.
pub fn extract_cache_logical_options(
    options: &serde_json::Value,
) -> Result<Option<CacheLogicalOptions>, String> {
    let Some(fields) = options.as_object() else {
        // The object itself was already validated by the TTL admission; a
        // non-object here cannot occur, but treat it as "no policy".
        return Ok(None);
    };
    let has_scope = fields.contains_key("scope");
    let has_operation_id = fields.contains_key("operation_id");
    let has_logical = fields.contains_key("logical");
    if !has_scope && !has_operation_id && !has_logical {
        return Ok(None);
    }
    let logical_str = match fields.get("logical") {
        Some(serde_json::Value::String(value)) => value.as_str(),
        Some(_) => {
            return Err("prompt_cache_options.logical must be a string of \"off\", \
                        \"shadow\" or \"on\""
                .to_string());
        }
        None => {
            return Err("prompt_cache_options.logical is required when logical \
                        extensions are present"
                .to_string());
        }
    };
    let Some(logical) = LogicalMode::parse(logical_str) else {
        return Err(format!(
            "prompt_cache_options.logical must be \"off\", \"shadow\" or \"on\"; got \"{logical_str}\""
        ));
    };
    if logical == LogicalMode::Off {
        // `off` never reaches the ledger; the extension fields carry no
        // billing meaning and are dropped.
        return Ok(None);
    }
    let string_field = |value: Option<&serde_json::Value>, name: &str| match value {
        Some(serde_json::Value::String(value)) => Ok(value.clone()),
        Some(_) => Err(format!("prompt_cache_options.{name} must be a string")),
        None => Err(format!(
            "prompt_cache_options.{name} is required when logical is not \"off\""
        )),
    };
    let scope = string_field(fields.get("scope"), "scope")?;
    let operation_id = string_field(fields.get("operation_id"), "operation_id")?;
    let policy = CacheLogicalOptions {
        scope,
        operation_id,
        logical,
    };
    policy
        .validate()
        .map_err(|error| format!("prompt_cache_options.{error}"))?;
    Ok(Some(policy))
}

/// Normalized low-cardinality `degraded` reason codes (Dingo Python worker
/// contract). Unknown engine text folds into `lookup_unknown`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DegradedReason {
    LookupBudgetExceeded,
    LookupUnavailable,
    LookupConflict,
    LookupUnknown,
    PageEvidenceConflict,
    PageEvidenceMissing,
    CommitUnavailable,
    InternalError,
}

impl DegradedReason {
    /// Parse the worker's snake_case wire spelling. Unknown text (including
    /// any raw engine diagnostic) folds into `lookup_unknown` — never
    /// forwarded as-is.
    pub fn parse_wire(value: &str) -> Self {
        match value {
            "lookup_budget_exceeded" => Self::LookupBudgetExceeded,
            "lookup_unavailable" => Self::LookupUnavailable,
            "lookup_conflict" => Self::LookupConflict,
            "page_evidence_conflict" => Self::PageEvidenceConflict,
            "page_evidence_missing" => Self::PageEvidenceMissing,
            "commit_unavailable" => Self::CommitUnavailable,
            "internal_error" => Self::InternalError,
            "lookup_unknown" => Self::LookupUnknown,
            _ => Self::LookupUnknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LookupBudgetExceeded => "lookup_budget_exceeded",
            Self::LookupUnavailable => "lookup_unavailable",
            Self::LookupConflict => "lookup_conflict",
            Self::LookupUnknown => "lookup_unknown",
            Self::PageEvidenceConflict => "page_evidence_conflict",
            Self::PageEvidenceMissing => "page_evidence_missing",
            Self::CommitUnavailable => "commit_unavailable",
            Self::InternalError => "internal_error",
        }
    }
}
/// Frozen state of one request's logical accounting, as reported by the
/// engine/worker in `engine_data.kv_cache_write.cache_logical`.
///
/// `applied` carries the measured logical numbers; `degraded` deliberately
/// has no counts — unknown is never zero — but keeps the normalized reason
/// code and, when measured, the lookup latency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum CacheLogicalState {
    Applied {
        /// C′ — logically valid, page-aligned cached prefix tokens.
        cached: u64,
        /// W′ = 64K − C′ — newly written logical pages.
        write: u64,
        /// Ledger lookup latency in milliseconds.
        lookup_ms: u64,
        /// The session's locked billing TTL in seconds (not the engine's
        /// physical protection `A_phys`).
        billing_ttl_s: u64,
        /// Optional, independently measured template-annotation for the
        /// **logical** read prefix: the Python producer measures T against
        /// C′ (the template tokens may sit in `[C′, C)` after logical
        /// expiry, so the physical annotation cannot be reused). `Some(0)`
        /// is a measured zero; `None` = not measured — never the physical
        /// T, never an assumed value.
        #[serde(default)]
        template_cached_tokens: Option<u64>,
    },
    Degraded {
        /// Normalized low-cardinality reason code. Raw engine text is never
        /// forwarded; unrecognized values fold into `lookup_unknown`.
        reason: DegradedReason,
        /// Ledger lookup latency in milliseconds, when measured.
        #[serde(default)]
        lookup_ms: Option<u64>,
    },
}

/// Parse one raw `cache_logical` block leniently for the meter: a
/// well-formed `applied` keeps its four integers; a well-formed `degraded`
/// keeps its normalized reason (+optional lookup_ms); **anything else —
/// malformed counts, missing `state`, non-object — folds into
/// `Degraded { lookup_unknown }`** so the trusted upstream always learns
/// that the ledger path existed but produced no billable numbers. Unknown
/// counts are never zero-filled.
pub fn parse_lenient_logical_block(block: &serde_json::Value) -> CacheLogicalState {
    let integer = |value: Option<&serde_json::Value>| {
        value
            .and_then(serde_json::Value::as_u64)
            .filter(|value| *value <= u64::from(MSH_USAGE_VALUE_MAX))
    };
    let serde_json::Value::Object(fields) = block else {
        return degraded(DegradedReason::LookupUnknown, None);
    };
    match fields.get("state").and_then(serde_json::Value::as_str) {
        Some("applied") => match (
            integer(fields.get("cached")),
            integer(fields.get("write")),
            integer(fields.get("lookup_ms")),
            integer(fields.get("billing_ttl_s")),
            integer(fields.get("template_cached_tokens")),
        ) {
            (Some(cached), Some(write), Some(lookup_ms), Some(billing_ttl_s), template) => {
                CacheLogicalState::Applied {
                    cached,
                    write,
                    lookup_ms,
                    billing_ttl_s,
                    template_cached_tokens: template,
                }
            }
            _ => degraded(DegradedReason::LookupUnknown, None),
        },
        Some("degraded") => {
            let reason = fields
                .get("reason")
                .and_then(serde_json::Value::as_str)
                .map(DegradedReason::parse_wire)
                .unwrap_or(DegradedReason::LookupUnknown);
            let lookup_ms = integer(fields.get("lookup_ms"));
            degraded(reason, lookup_ms)
        }
        _ => degraded(DegradedReason::LookupUnknown, None),
    }
}

fn degraded(reason: DegradedReason, lookup_ms: Option<u64>) -> CacheLogicalState {
    CacheLogicalState::Degraded { reason, lookup_ms }
}

/// Response-side validation outcome for the logical view of one receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogicalView {
    /// The logical numbers are confirmed billable: the four-tuple is
    /// (C′, W′, lookup_ms, billing_ttl_s).
    Applied(u64, u64, u64, u64),
    /// Ledger contacted but evidence missing/contradictory: fall back to the
    /// physical view. `degraded` is reported to the trusted upstream, never
    /// invented counts.
    Degraded,
    /// No logical claim at all — physical-only request or no policy.
    NotParticipating,
}


impl LogicalView {
    /// Derive the view from a meter that already parsed the logical block
    /// (see [`parse_lenient_logical_block`]). `None` meter = no receipt at
    /// all → `NotParticipating`; a meter whose `cache_logical` is `None`
    /// (physical-only request or worker without the extension) is also
    /// `NotParticipating`.
    pub fn from_meter(meter: Option<&CacheWriteMeter>) -> Self {
        match meter.and_then(|meter| meter.cache_logical.as_ref()) {
            None => Self::NotParticipating,
            Some(CacheLogicalState::Applied {
                cached,
                write,
                lookup_ms,
                billing_ttl_s,
                template_cached_tokens: _,
            }) => Self::Applied(*cached, *write, *lookup_ms, *billing_ttl_s),
            Some(CacheLogicalState::Degraded { .. }) => Self::Degraded,
        }
    }

    /// Parse straight from a raw `engine_data` JSON value — same contract as
    /// [`Self::from_meter`], for paths that hold the raw chunk (tests,
    /// direct transport inspection).
    pub fn from_engine_data(engine_data: Option<&serde_json::Value>) -> Self {
        let Some(logical) = engine_data
            .and_then(|data| data.get("kv_cache_write"))
            .and_then(|receipt| receipt.get("cache_logical"))
        else {
            return Self::NotParticipating;
        };
        match parse_lenient_logical_block(logical) {
            CacheLogicalState::Applied {
                cached,
                write,
                lookup_ms,
                billing_ttl_s,
                template_cached_tokens: _,
            } => Self::Applied(cached, write, lookup_ms, billing_ttl_s),
            CacheLogicalState::Degraded { .. } => Self::Degraded,
        }
    }

    /// The decisive check: confirm the logical numbers against the same
    /// request's valid physical receipt and the locked session TTL.
    ///
    /// Constraints (all from the frozen cross-repo contract):
    /// * `C′ ≤ C` — logical validity cannot exceed the physical hit;
    /// * `C′ + W′ ≤ P_public` — the two write groups are never summed and
    ///   the pair must fit the public prompt count;
    /// * C′/W′ already bounded to the public signed-32 range at parse;
    /// * `billing_ttl_s` equals the admitted session TTL **and** is one of
    ///   the two frozen K3.1 billing tiers (300s / 3600s) — the locked tier,
    ///   never the engine's `A_phys`.
    ///
    /// Any violation degrades to the physical view: no clamped substitute.
    pub fn confirm_against_receipt(self, meter: &CacheWriteMeter, admitted_ttl_s: u64) -> Self {
        match self {
            Self::Applied(c_prime, w_prime, lookup_ms, ttl) => {
                let cached = u64::from(meter.cached_tokens);
                let prompt = u64::from(meter.prompt_tokens);
                let pair_fits = c_prime
                    .checked_add(w_prime)
                    .is_some_and(|sum| sum <= prompt);
                if c_prime <= cached
                    && pair_fits
                    && ttl == admitted_ttl_s
                    && matches!(ttl, BILLING_TTL_5M_S | BILLING_TTL_1H_S)
                {
                    Self::Applied(c_prime, w_prime, lookup_ms, ttl)
                } else {
                    Self::Degraded
                }
            }
            other => other,
        }
    }
}

/// The frozen 5m billing tier, in whole seconds.
pub const BILLING_TTL_5M_S: u64 = 300;
/// The frozen 1h billing tier, in whole seconds.
pub const BILLING_TTL_1H_S: u64 = 3600;


/// HTTP response header carrying the private logical state to the trusted
/// upstream. Emitted on the trusted ingress only; Nexus strips it before any
/// customer-facing response.
pub const X_CACHE_LOGICAL_STATE_HEADER: &str = "x-cache-logical-state";

/// `on+applied` private physical receipt header: `v1,P,C,W,A[,T]`, comma
/// separated non-negative decimals, fixed order. Lets Nexus keep the physical
/// evidence even when the SSE tail is lost.
pub const X_CACHE_PHYSICAL_RECEIPT_HEADER: &str = "x-cache-physical-receipt";

/// Render the `on+applied` physical receipt header value from the validated
/// meter. Values are already bounded to the public range by the meter.
pub fn physical_receipt_header_value(meter: &CacheWriteMeter) -> String {
    match meter.template_cached_tokens {
        Some(template) => format!(
            "v1,{},{},{},{},{}",
            meter.prompt_tokens,
            meter.cached_tokens,
            meter.write_tokens,
            meter.applied_ttl_s,
            template
        ),
        None => format!(
            "v1,{},{},{},{}",
            meter.prompt_tokens,
            meter.cached_tokens,
            meter.write_tokens,
            meter.applied_ttl_s
        ),
    }
}

/// The confirmed logical projection for one response, mode-aware. Built only
/// by the trusted HTTP boundary via [`project_cache_logical`]; presence in a
/// response struct is itself the trust gate.
///
/// Frozen trusted-wire contract (per `logical` mode and post-confirmation
/// state):
///
/// * `on` + `applied`: the standard usage fields show the **logical**
///   numbers `cached_tokens=C′`, `cache_write_tokens=W′`, and the private
///   `cache_logical` block carries
///   `{state:"applied", cached:C′, write:W′, lookup_ms, billing_ttl_s,
///     physical:{cached:Cphys, write:Wphys, ttl_s:A_phys[, template_cached_tokens]}}`
///   — the physical TTL inside the block is the engine's measured `A_phys`,
///   **not** the billing tier. Head and tail are one frozen snapshot.
/// * `shadow` + `applied`: the standard usage fields and the Msh headers
///   keep the **physical** projection (auditing must not move any customer
///   number); only the private `cache_logical` block is attached.
/// * `on`/`shadow` + `degraded`: the private block is
///   `{state:"degraded", reason, lookup_ms?}` — no counts, ever.
/// * `off` / not participating / no policy: nothing at all is attached and
///   the standard fields never move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLogicalProjection {
    /// The request's admitted mode (`off` never produces a projection).
    pub mode: LogicalMode,
    /// Post-confirmation state of the ledger view.
    pub view: LogicalView,
}

impl CacheLogicalProjection {
    /// Build the projection for one response. `view` must already be the
    /// post-[`LogicalView::confirm_against_receipt`] result; `mode` comes
    /// from the admitted request policy (never from the response).
    pub fn new(mode: LogicalMode, view: LogicalView) -> Self {
        Self { mode, view }
    }

    /// Whether the *standard* usage fields (and the Msh headers) must show
    /// the logical numbers instead of the physical ones: `on` + confirmed
    /// `applied` only.
    pub fn standard_shows_logical(self) -> bool {
        self.mode == LogicalMode::On
            && matches!(self.view, LogicalView::Applied(..))
    }
}

/// The logical block's own independently measured template annotation
/// (`cache_logical.template_cached_tokens`) as `Option<u32>`. `Some(0)` is
/// a measured zero. `None` when the block did not measure it — the
/// meter's **physical** annotation must never be substituted for it: the
/// template tokens can lie in `[C′, C)` after logical expiry.
pub fn logical_template_cached_tokens(meter: &CacheWriteMeter) -> Option<u32> {
    match meter.cache_logical.as_ref() {
        Some(CacheLogicalState::Applied {
            template_cached_tokens: Some(template),
            ..
        }) => u32::try_from(*template)
            .ok()
            .filter(|template| *template <= MSH_USAGE_VALUE_MAX),
        _ => None,
    }
}

/// The Msh header tuple for a trusted `on+applied` response:
/// `(prompt, cached=C′, write_5m, write_1h, template)` where the write
/// bucket is split by the **billing tier** (`billing_ttl_s`), not by the
/// engine's `A_phys` — an `A_phys=0` request that was billed at the 5m
/// tier still reports its W′ in the 5m bucket, because the bucket is the
/// billing tier the customer contracted, never a claim that DFKV
/// physically protected anything.
///
/// The T slot of the tuple comes **only** from the logical block's own
/// independently measured `cache_logical.template_cached_tokens`
/// (`Some(0)` is a measured zero). When the producer did not measure it,
/// no template header is emitted — the meter's **physical** annotation is
/// never substituted: the template tokens can lie in `[C′, C)` after
/// logical expiry, so a stale `physical T ≤ C′` proves nothing.
///
/// This is a pure function of the projection + meter; the HTTP handlers
/// use it verbatim for the Chat, Messages, and Responses heads so all
/// three surfaces emit one identical group.
pub fn msh_tuple_on_applied(
    projection: CacheLogicalProjection,
    meter: &CacheWriteMeter,
) -> Option<(u32, u32, u32, u32, Option<u32>)> {
    let LogicalView::Applied(c_prime, w_prime, _lookup_ms, billing_ttl_s) = projection.view
    else {
        return None;
    };
    if !projection.standard_shows_logical() {
        return None;
    }
    let c_prime = u32::try_from(c_prime).ok()?;
    let w_prime = u32::try_from(w_prime).ok()?;
    let (write_5m, write_1h) = if billing_ttl_s <= super::cache_meter::CACHE_WRITE_5M_BAND_MAX_S as u64
    {
        (w_prime, 0)
    } else {
        (0, w_prime)
    };
    // T from the logical block's own measurement only (`Some(0)` is a
    // measured zero). Never the physical annotation: the template tokens
    // may lie in `[C′, C)` after logical expiry, so `physical T ≤ C′`
    // proves nothing about the billed read prefix.
    let template = logical_template_cached_tokens(meter);
    Some((meter.prompt_tokens, c_prime, write_5m, write_1h, template))
}

/// Build the private `cache_logical` JSON block for the trusted usage
/// details. Returns `None` when this response carries no logical claim
/// (`off`, no admitted policy, or a not-participating ledger path).
pub fn cache_logical_block_json(
    projection: CacheLogicalProjection,
    meter: &CacheWriteMeter,
) -> Option<serde_json::Value> {
    match (projection.mode, projection.view) {
        (LogicalMode::On | LogicalMode::Shadow, LogicalView::Applied(c_prime, w_prime, lookup_ms, billing_ttl_s)) => {
            let mut physical = serde_json::Map::new();
            physical.insert("cached".into(), serde_json::json!(meter.cached_tokens));
            physical.insert("write".into(), serde_json::json!(meter.write_tokens));
            // A_phys — the engine's measured protection, which may differ
            // from the billing tier (e.g. A_phys=0 while billing_ttl_s=300).
            physical.insert("ttl_s".into(), serde_json::json!(meter.applied_ttl_s));
            if let Some(template) = meter.template_cached_tokens {
                physical.insert(
                    "template_cached_tokens".into(),
                    serde_json::json!(template),
                );
            }
            // The applied block also carries the logical block's own
            // measured template annotation (measured zero included);
            // absent stays absent — never substituted from the physical
            // T inside `physical`.
            let mut block = serde_json::json!({
                "state": "applied",
                "cached": c_prime,
                "write": w_prime,
                "lookup_ms": lookup_ms,
                "billing_ttl_s": billing_ttl_s,
                "physical": serde_json::Value::Object(physical),
            });
            if let Some(template) = logical_template_cached_tokens(meter)
                && let serde_json::Value::Object(fields) = &mut block
            {
                fields.insert(
                    "template_cached_tokens".into(),
                    serde_json::json!(template),
                );
            }
            Some(block)
        }
        (LogicalMode::On | LogicalMode::Shadow, LogicalView::Degraded) => {
            // No counts, ever. The normalized reason and the measured
            // lookup latency ride along when the worker reported them.
            let meter_reason = meter.cache_logical.as_ref().map(|state| match state {
                CacheLogicalState::Degraded { reason, lookup_ms } => (*reason, *lookup_ms),
                CacheLogicalState::Applied { .. } => {
                    // Confirmed down from an applied block: the counts were
                    // rejected, keep the reason generic.
                    (DegradedReason::LookupUnknown, None)
                }
            });
            let (reason, lookup_ms) = meter_reason
                .unwrap_or((DegradedReason::LookupUnknown, None));
            let mut block = serde_json::Map::new();
            block.insert("state".into(), serde_json::json!("degraded"));
            block.insert("reason".into(), serde_json::json!(reason.as_str()));
            if let Some(lookup_ms) = lookup_ms {
                block.insert("lookup_ms".into(), serde_json::json!(lookup_ms));
            }
            Some(serde_json::Value::Object(block))
        }
        // Off / not participating: no block at all.
        _ => None,
    }
}

/// Project one trusted response's logical view onto its usage details map.
/// Mode-aware:
///
/// * `on+applied`: rewrite the standard `cached_tokens`/`cache_write_tokens`
///   to C′/W′, attach `cache_write_ttl_s` = billing tier, and splice the
///   private `cache_logical` block.
/// * `shadow+applied` and both-degraded: leave the standard fields exactly
///   as the physical projection wrote them; only attach the private block
///   (`degraded`: state/reason/lookup_ms, no counts).
/// * everything else: no-op.
///
/// The caller owns the trusted-only gate; the public paths never invoke
/// this.
pub fn splice_cache_logical_into_usage(
    usage_map: &mut serde_json::Map<String, serde_json::Value>,
    details_key: &str,
    projection: CacheLogicalProjection,
    meter: &CacheWriteMeter,
) {
    let Some(block) = cache_logical_block_json(projection, meter) else {
        return;
    };
    // `usage_map` is the response's `usage` object itself: the real caller
    // (`serialize_chat_completion_response`) already deepened the response
    // root one level, so a single entry into the details serves both the
    // standard-field rewrite (`on+applied` only) and the private-block
    // attachment.
    let details = usage_map
        .entry(details_key.to_string())
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    let serde_json::Value::Object(details_map) = details else {
        return;
    };
    if projection.standard_shows_logical()
        && let LogicalView::Applied(c_prime, w_prime, _lookup_ms, billing_ttl_s) = projection.view
    {
        details_map.insert("cached_tokens".into(), serde_json::json!(c_prime));
        details_map.insert("cache_write_tokens".into(), serde_json::json!(w_prime));
        details_map.insert(
            "cache_write_ttl_s".into(),
            serde_json::json!(billing_ttl_s),
        );
    }
    details_map.insert("cache_logical".into(), block);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mode_parse_is_strict() {
        assert_eq!(LogicalMode::parse("off"), Some(LogicalMode::Off));
        assert_eq!(LogicalMode::parse("shadow"), Some(LogicalMode::Shadow));
        assert_eq!(LogicalMode::parse("on"), Some(LogicalMode::On));
        assert_eq!(LogicalMode::parse("ON"), None);
        assert_eq!(LogicalMode::parse("enforce"), None);
        assert_eq!(LogicalMode::parse(""), None);
    }

    #[test]
    fn scope_must_be_16_lowercase_hex() {
        let mut policy = CacheLogicalOptions {
            scope: "ba7816bf8f01cfea".to_string(),
            operation_id: "req-1".to_string(),
            logical: LogicalMode::Shadow,
        };
        assert!(policy.validate().is_ok());
        for bad in [
            "ba7816bf8f01cfe",  // 15 chars
            "ba7816bf8f01cfea0", // 17 chars
            "BA7816BF8F01CFEA",  // uppercase
            "ba7816bf8f01cfez",  // not hex
            "",                  // empty
        ] {
            policy.scope = bad.to_string();
            assert!(policy.validate().is_err(), "scope {bad:?} must be invalid");
        }
    }

    #[test]
    fn operation_id_bounds() {
        let mut policy = CacheLogicalOptions {
            scope: "ba7816bf8f01cfea".to_string(),
            operation_id: "req-1".to_string(),
            logical: LogicalMode::On,
        };
        assert!(policy.validate().is_ok());
        policy.operation_id = String::new();
        assert!(policy.validate().is_err());
        policy.operation_id = "x".repeat(OPERATION_ID_MAX_BYTES);
        assert!(policy.validate().is_ok());
        policy.operation_id = "x".repeat(OPERATION_ID_MAX_BYTES + 1);
        assert!(policy.validate().is_err());
    }

    #[test]
    fn extract_none_when_no_extensions() {
        let options = json!({"mode": "implicit", "ttl": "5m"});
        assert_eq!(extract_cache_logical_options(&options).unwrap(), None);
    }

    #[test]
    fn extract_off_drops_policy() {
        let options = json!({
            "mode": "implicit", "ttl": "300s",
            "scope": "ba7816bf8f01cfea", "operation_id": "r1", "logical": "off"
        });
        assert_eq!(extract_cache_logical_options(&options).unwrap(), None);
        // off without scope/op is fine too.
        let options = json!({"mode": "implicit", "ttl": "300s", "logical": "off"});
        assert_eq!(extract_cache_logical_options(&options).unwrap(), None);
    }

    #[test]
    fn extract_shadow_and_on() {
        let options = json!({
            "mode": "implicit", "ttl": "3600s",
            "scope": "ba7816bf8f01cfea", "operation_id": "req-example-01",
            "logical": "shadow"
        });
        let policy = extract_cache_logical_options(&options).unwrap().unwrap();
        assert_eq!(policy.logical, LogicalMode::Shadow);
        assert_eq!(policy.scope, "ba7816bf8f01cfea");
        assert_eq!(policy.operation_id, "req-example-01");

        let options = json!({
            "mode": "implicit", "ttl": "300s",
            "scope": "ba7816bf8f01cfea", "operation_id": "r", "logical": "on"
        });
        assert_eq!(
            extract_cache_logical_options(&options)
                .unwrap()
                .unwrap()
                .logical,
            LogicalMode::On
        );
    }

    #[test]
    fn extract_rejects_malformed() {
        // Non-string scope.
        assert!(extract_cache_logical_options(&json!({
            "scope": 42, "operation_id": "r", "logical": "on"
        }))
        .is_err());
        // Bad hex scope.
        assert!(extract_cache_logical_options(&json!({
            "scope": "nothex", "operation_id": "r", "logical": "on"
        }))
        .is_err());
        // Unknown mode.
        assert!(extract_cache_logical_options(&json!({
            "scope": "ba7816bf8f01cfea", "operation_id": "r", "logical": "enforce"
        }))
        .is_err());
        // Non-off mode without scope.
        assert!(extract_cache_logical_options(&json!({
            "operation_id": "r", "logical": "shadow"
        }))
        .is_err());
        // Extensions without an explicit mode.
        assert!(extract_cache_logical_options(&json!({
            "scope": "ba7816bf8f01cfea", "operation_id": "r"
        }))
        .is_err());
        // Non-string mode.
        assert!(extract_cache_logical_options(&json!({
            "scope": "ba7816bf8f01cfea", "operation_id": "r", "logical": 1
        }))
        .is_err());
    }

    fn meter(p: u32, c: u32, w: u32, a: u32) -> CacheWriteMeter {
        CacheWriteMeter {
            prompt_tokens: p,
            cached_tokens: c,
            write_tokens: w,
            applied_ttl_s: a,
            template_cached_tokens: None,
            cache_logical: None,
        }
    }

    #[test]
    fn degraded_reason_codes_parse_and_fold() {
        for (wire, expected) in [
            ("lookup_budget_exceeded", DegradedReason::LookupBudgetExceeded),
            ("lookup_unavailable", DegradedReason::LookupUnavailable),
            ("lookup_conflict", DegradedReason::LookupConflict),
            ("lookup_unknown", DegradedReason::LookupUnknown),
            ("page_evidence_conflict", DegradedReason::PageEvidenceConflict),
            ("page_evidence_missing", DegradedReason::PageEvidenceMissing),
            ("commit_unavailable", DegradedReason::CommitUnavailable),
            ("internal_error", DegradedReason::InternalError),
        ] {
            assert_eq!(DegradedReason::parse_wire(wire), expected);
            assert_eq!(expected.as_str(), wire);
        }
        // Raw/unknown text folds into lookup_unknown, never forwarded.
        assert_eq!(
            DegradedReason::parse_wire("redis: connection refused to 10.0.0.1:6379"),
            DegradedReason::LookupUnknown
        );
    }

    #[test]
    fn degraded_keeps_reason_and_lookup_ms_but_never_counts() {
        let block = json!({
            "state": "degraded",
            "reason": "lookup_budget_exceeded",
            "lookup_ms": 21
        });
        match parse_lenient_logical_block(&block) {
            CacheLogicalState::Degraded { reason, lookup_ms } => {
                assert_eq!(reason, DegradedReason::LookupBudgetExceeded);
                assert_eq!(lookup_ms, Some(21));
            }
            other => panic!("expected degraded, got {other:?}"),
        }
        // A degraded block carrying counts must not surface them either —
        // the parse only keeps reason/lookup_ms.
        let block = json!({
            "state": "degraded", "reason": "commit_unavailable",
            "cached": 999, "write": 999
        });
        match parse_lenient_logical_block(&block) {
            CacheLogicalState::Degraded { reason, lookup_ms } => {
                assert_eq!(reason, DegradedReason::CommitUnavailable);
                assert_eq!(lookup_ms, None);
            }
            other => panic!("expected degraded, got {other:?}"),
        }
        // Missing reason folds into lookup_unknown.
        match parse_lenient_logical_block(&json!({"state": "degraded"})) {
            CacheLogicalState::Degraded { reason, .. } => {
                assert_eq!(reason, DegradedReason::LookupUnknown);
            }
            other => panic!("expected degraded, got {other:?}"),
        }
    }

    #[test]
    fn from_meter_reads_parsed_block() {
        let mut m = meter(670, 640, 0, 300);
        assert_eq!(LogicalView::from_meter(None), LogicalView::NotParticipating);
        assert_eq!(
            LogicalView::from_meter(Some(&m)),
            LogicalView::NotParticipating
        );
        m.cache_logical = Some(parse_lenient_logical_block(&json!({
            "state": "applied", "cached": 0, "write": 640,
            "lookup_ms": 2, "billing_ttl_s": 300
        })));
        assert_eq!(
            LogicalView::from_meter(Some(&m)),
            LogicalView::Applied(0, 640, 2, 300)
        );
        m.cache_logical = Some(parse_lenient_logical_block(&json!({
            "state": "degraded", "reason": "lookup_unavailable"
        })));
        assert_eq!(LogicalView::from_meter(Some(&m)), LogicalView::Degraded);
    }

    #[test]
    fn logical_parse_absent_and_degraded() {
        assert_eq!(
            LogicalView::from_engine_data(None),
            LogicalView::NotParticipating
        );
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"prompt_tokens": 10, "cached_tokens": 0,
                    "cache_write_tokens": 10, "cache_write_ttl_s": 300}
            }))),
            LogicalView::NotParticipating
        );
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"cache_logical": {"state": "degraded"}}
            }))),
            LogicalView::Degraded
        );
        // Unknown shape degrades.
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"cache_logical": {"state": "weird"}}
            }))),
            LogicalView::Degraded
        );
        // Malformed applied numbers degrade, never zero-fill.
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"cache_logical": {
                    "state": "applied", "cached": 0, "write": "640"
                }}
            }))),
            LogicalView::Degraded
        );
        // Out-of-public-range applied counts degrade.
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"cache_logical": {
                    "state": "applied", "cached": 0,
                    "write": u64::from(MSH_USAGE_VALUE_MAX) + 1,
                    "lookup_ms": 1, "billing_ttl_s": 300
                }}
            }))),
            LogicalView::Degraded
        );
    }

    #[test]
    fn logical_parse_applied() {
        assert_eq!(
            LogicalView::from_engine_data(Some(&json!({
                "kv_cache_write": {"cache_logical": {
                    "state": "applied", "cached": 0, "write": 640,
                    "lookup_ms": 2, "billing_ttl_s": 300
                }}
            }))),
            LogicalView::Applied(0, 640, 2, 300)
        );
    }

    #[test]
    fn confirm_accepts_the_frozen_example() {
        // P=670 physical hot hit C=640, logical expired: C′=0, W′=640,
        // TTL locked at 300s.
        let m = meter(670, 640, 0, 300);
        let view = LogicalView::Applied(0, 640, 2, 300);
        assert_eq!(view.confirm_against_receipt(&m, 300), view);
        // Full logical hit also fits.
        let m = meter(670, 640, 30, 300);
        let view = LogicalView::Applied(640, 0, 2, 300);
        assert_eq!(view.confirm_against_receipt(&m, 300), view);
    }

    #[test]
    fn confirm_rejects_c_prime_above_physical() {
        let m = meter(670, 0, 0, 300);
        let view = LogicalView::Applied(64, 576, 1, 300);
        // C′=64 > C=0: physical was a miss; the logical hit cannot exceed it.
        assert_eq!(
            view.confirm_against_receipt(&m, 300),
            LogicalView::Degraded
        );
    }

    #[test]
    fn confirm_rejects_writes_beyond_public_prompt() {
        let m = meter(670, 0, 0, 300);
        let view = LogicalView::Applied(0, 671, 1, 300);
        assert_eq!(
            view.confirm_against_receipt(&m, 300),
            LogicalView::Degraded
        );
        // Pair exceeding P even though each part alone would fit.
        let view = LogicalView::Applied(336, 335, 1, 300);
        assert_eq!(
            view.confirm_against_receipt(&m, 300),
            LogicalView::Degraded
        );
    }

    #[test]
    fn confirm_rejects_ttl_mismatch_and_zero() {
        let m = meter(670, 640, 0, 300);
        let mismatch = LogicalView::Applied(0, 640, 2, 3600);
        assert_eq!(
            mismatch.confirm_against_receipt(&m, 300),
            LogicalView::Degraded
        );
        let zero_ttl = LogicalView::Applied(0, 640, 2, 0);
        assert_eq!(
            zero_ttl.confirm_against_receipt(&m, 0),
            LogicalView::Degraded
        );
    }

    #[test]
    fn confirm_degraded_and_absent_pass_through() {
        let m = meter(670, 640, 0, 300);
        assert_eq!(
            LogicalView::Degraded.confirm_against_receipt(&m, 300),
            LogicalView::Degraded
        );
        assert_eq!(
            LogicalView::NotParticipating.confirm_against_receipt(&m, 300),
            LogicalView::NotParticipating
        );
    }

    #[test]
    fn physical_receipt_header_rendering() {
        let m = meter(670, 640, 0, 300);
        assert_eq!(physical_receipt_header_value(&m), "v1,670,640,0,300");
        let with_template = CacheWriteMeter {
            template_cached_tokens: Some(12),
            ..meter(670, 640, 0, 300)
        };
        assert_eq!(
            physical_receipt_header_value(&with_template),
            "v1,670,640,0,300,12"
        );
    }

    fn applied_projection_with_template(
        c_prime: u64,
        logical_template: Option<u64>,
        physical_template: Option<u32>,
    ) -> (CacheWriteMeter, CacheLogicalProjection) {
        let mut m = meter(670, 640, 0, 300);
        m.template_cached_tokens = physical_template;
        m.cache_logical = Some(parse_lenient_logical_block(&match logical_template {
            Some(template) => json!({
                "state": "applied", "cached": c_prime,
                "write": 640 - c_prime.clamp(0, 640),
                "lookup_ms": 2, "billing_ttl_s": 300,
                "template_cached_tokens": template
            }),
            None => json!({
                "state": "applied", "cached": c_prime,
                "write": 640 - c_prime.clamp(0, 640),
                "lookup_ms": 2, "billing_ttl_s": 300
            }),
        }));
        let view = LogicalView::from_meter(Some(&m)).confirm_against_receipt(&m, 300);
        (m, CacheLogicalProjection::new(LogicalMode::On, view))
    }

    #[test]
    fn msh_tuple_template_uses_logical_measurement_only() {
        use crate::protocols::common::cache_logical::msh_tuple_on_applied;

        // Logical block measured T=40 (a subset of C′=640): the tuple
        // carries it.
        let (m, projection) = applied_projection_with_template(640, Some(40), Some(500));
        let (p, c, w5, w1, t) = msh_tuple_on_applied(projection, &m).unwrap();
        assert_eq!((p, c, w5, w1), (670, 640, 0, 0));
        assert_eq!(t, Some(40));

        // Logical block did NOT measure T: no template header, even though
        // the physical annotation exists and happens to fit — a physical
        // `T ≤ C′` proves nothing about the billed read prefix, and the
        // template tokens may well lie in `[C′, C)` after logical expiry.
        let (m, projection) = applied_projection_with_template(640, None, Some(40));
        let (_, _, _, _, t) = msh_tuple_on_applied(projection, &m).unwrap();
        assert_eq!(t, None);

        // Measured zero is a real measurement: explicit Some(0).
        let (m, projection) = applied_projection_with_template(640, Some(0), Some(7));
        let (_, _, _, _, t) = msh_tuple_on_applied(projection, &m).unwrap();
        assert_eq!(t, Some(0));
    }

    #[test]
    fn applied_block_json_carries_logical_template_not_substituted() {
        // Block-level `template_cached_tokens` mirrors the logical block's
        // own measurement; `physical` keeps the physical annotation.
        let (m, projection) = applied_projection_with_template(0, Some(40), Some(500));
        let block = cache_logical_block_json(projection, &m).unwrap();
        assert_eq!(block["template_cached_tokens"], json!(40));
        assert_eq!(block["physical"]["template_cached_tokens"], json!(500));
        // No logical measurement → key absent, physical untouched.
        let (m, projection) = applied_projection_with_template(0, None, Some(500));
        let block = cache_logical_block_json(projection, &m).unwrap();
        assert!(block.get("template_cached_tokens").is_none());
        assert_eq!(block["physical"]["template_cached_tokens"], json!(500));
    }

    /// Build the `usage` object the way the chat serializer hands it to the
    /// splice: details already carry the *physical* projection. The real
    /// caller (`serialize_chat_completion_response`) passes exactly this
    /// level, having deepened the response root itself.
    fn usage_with_physical(p: u32, c: u32, w: u32) -> serde_json::Map<String, serde_json::Value> {
        let mut usage = serde_json::Map::new();
        usage.insert("prompt_tokens".into(), json!(p));
        let mut details = serde_json::Map::new();
        details.insert("cached_tokens".into(), json!(c));
        details.insert("cache_write_tokens".into(), json!(w));
        usage.insert("prompt_tokens_details".into(), serde_json::Value::Object(details));
        usage
    }



    #[test]
    fn splice_on_applied_shows_logical_and_full_block() {
        // Frozen example: P=670, physical hot hit C=640 with A_phys=300.
        // Logical expired: C′=0, W′=640, billing tier locked at 300s.
        let m = meter(670, 640, 0, 300);
        let projection = CacheLogicalProjection::new(
            LogicalMode::On,
            LogicalView::Applied(0, 640, 2, 300).confirm_against_receipt(&m, 300),
        );
        let mut usage = usage_with_physical(670, 640, 0);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        let details = &usage["prompt_tokens_details"];
        // Standard fields: the logical numbers.
        assert_eq!(details["cached_tokens"], json!(0));
        assert_eq!(details["cache_write_tokens"], json!(640));
        assert_eq!(details["cache_write_ttl_s"], json!(300));
        // Private block: logical numbers + physical sub-object.
        let block = &details["cache_logical"];
        assert_eq!(block["state"], json!("applied"));
        assert_eq!(block["cached"], json!(0));
        assert_eq!(block["write"], json!(640));
        assert_eq!(block["lookup_ms"], json!(2));
        assert_eq!(block["billing_ttl_s"], json!(300));
        assert_eq!(block["physical"]["cached"], json!(640));
        assert_eq!(block["physical"]["write"], json!(0));
        assert_eq!(block["physical"]["ttl_s"], json!(300));
    }

    #[test]
    fn splice_on_applied_distinguishes_a_phys_from_billing_ttl() {
        // A_phys=0 (engine did not protect) while the billing tier is 300:
        // the physical sub-object must report the measured 0, never the
        // tier; the billing tier lives on `billing_ttl_s`.
        let m = meter(670, 640, 30, 0);
        let projection = CacheLogicalProjection::new(
            LogicalMode::On,
            LogicalView::Applied(640, 0, 2, 300).confirm_against_receipt(&m, 300),
        );
        let mut usage = usage_with_physical(670, 640, 30);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        let details = &usage["prompt_tokens_details"];
        assert_eq!(details["cache_logical"]["billing_ttl_s"], json!(300));
        assert_eq!(details["cache_logical"]["physical"]["ttl_s"], json!(0));
    }

    #[test]
    fn splice_shadow_applied_keeps_standard_physical() {
        let m = meter(670, 640, 0, 300);
        let projection = CacheLogicalProjection::new(
            LogicalMode::Shadow,
            LogicalView::Applied(0, 640, 2, 300).confirm_against_receipt(&m, 300),
        );
        let mut usage = usage_with_physical(670, 640, 0);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        let details = &usage["prompt_tokens_details"];
        // Standard fields stay physical — audit must not move customer
        // numbers in shadow mode.
        assert_eq!(details["cached_tokens"], json!(640));
        assert_eq!(details["cache_write_tokens"], json!(0));
        // But the private logical block is attached.
        assert_eq!(details["cache_logical"]["state"], json!("applied"));
        assert_eq!(details["cache_logical"]["cached"], json!(0));
        assert_eq!(details["cache_logical"]["write"], json!(640));
    }

    #[test]
    fn splice_degraded_attaches_state_reason_without_counts() {
        let mut m = meter(670, 640, 0, 300);
        m.cache_logical = Some(parse_lenient_logical_block(&json!({
            "state": "degraded", "reason": "lookup_budget_exceeded", "lookup_ms": 21
        })));
        let projection = CacheLogicalProjection::new(LogicalMode::On, LogicalView::Degraded);
        let mut usage = usage_with_physical(670, 640, 0);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        let details = &usage["prompt_tokens_details"];
        // Standard fields untouched (physical).
        assert_eq!(details["cached_tokens"], json!(640));
        let block = &details["cache_logical"];
        assert_eq!(block["state"], json!("degraded"));
        assert_eq!(block["reason"], json!("lookup_budget_exceeded"));
        assert_eq!(block["lookup_ms"], json!(21));
        // No counts, ever.
        assert!(block.get("cached").is_none());
        assert!(block.get("write").is_none());
        assert!(block.get("billing_ttl_s").is_none());
        assert!(block.get("physical").is_none());
    }

    #[test]
    fn splice_not_participating_is_no_op() {
        let m = meter(670, 640, 0, 300);
        let projection = CacheLogicalProjection::new(LogicalMode::On, LogicalView::NotParticipating);
        let mut usage = usage_with_physical(670, 640, 0);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        let details = &usage["prompt_tokens_details"];
        assert_eq!(details["cached_tokens"], json!(640));
        assert!(details.get("cache_logical").is_none());
        // Off mode: same no-op even with an applied view (cannot happen
        // through admission, but the projector stays mode-aware).
        let projection = CacheLogicalProjection::new(
            LogicalMode::Off,
            LogicalView::Applied(0, 640, 2, 300),
        );
        let mut usage = usage_with_physical(670, 640, 0);
        splice_cache_logical_into_usage(&mut usage, "prompt_tokens_details", projection, &m);
        assert!(usage["prompt_tokens_details"].get("cache_logical").is_none());
    }
}
