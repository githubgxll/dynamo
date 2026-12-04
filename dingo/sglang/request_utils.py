# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted request-field readers for the SGLang workers."""

import logging
from collections.abc import Mapping
from typing import Any

from dingo.common.cache_logical import validate_cache_logical_options
from dingo.sglang._compat import filter_supported_async_generate_kwargs


def request_cache_salt(request: Mapping[str, Any]) -> str | None:
    """Return the first non-empty cache salt, preferring resolved routing hints."""
    extra_args = request.get("extra_args") or {}
    for source in (
        request.get("routing"),
        extra_args.get("nvext") if isinstance(extra_args, Mapping) else None,
        request.get("nvext"),
        request,
    ):
        if isinstance(source, Mapping):
            salt = source.get("cache_salt")
            if salt:
                return salt
    return None


def request_cache_retention_ttl_s(request: Mapping[str, Any]) -> int | None:
    """Return the admission-resolved prompt-cache retention TTL in seconds.

    The frontend sets ``cache_retention_ttl_s`` (whole seconds; 0 = no
    protection) as a top-level request field during admission. Absent or
    ``None`` means no protection was requested or admitted; transport then
    forwards nothing and the engine runs unprotected.
    """
    value = request.get("cache_retention_ttl_s")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def request_cache_logical_options(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the admission-resolved logical cache policy, or ``None``.

    Mirrors [`request_cache_retention_ttl_s`]: reads only the typed
    server-owned ``cache_logical_options`` request field set during trusted
    admission (never raw client JSON, template args or opaque native
    payloads). Absent or malformed values yield ``None`` so the worker
    forwards nothing and the engine runs its existing physical path.
    ``logical=off`` is returned as-is; the engine then skips all ledger
    traffic and the response keeps the old physical projection.
    """
    return validate_cache_logical_options(request.get("cache_logical_options"))


def cache_logical_options_kwargs(
    engine: Any, cache_logical_options: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Forward the trusted logical policy, best-effort like the TTL kwarg.

    The kwarg reaches the scheduler only on SGLang builds that accept
    ``cache_logical_options``. An older engine drops it with a warning and
    the request still runs physical-only; without the policy delivered
    there is no ``applied`` logical receipt downstream, so accepting kwargs
    alone never implies logical accounting.
    """
    if cache_logical_options is None:
        return {}
    kwargs = filter_supported_async_generate_kwargs(
        engine, {"cache_logical_options": dict(cache_logical_options)}
    )
    if "cache_logical_options" not in kwargs:
        logging.warning(
            "cache_logical_options was requested but the installed SGLang "
            "engine does not support logical cache policy; continuing with "
            "physical-only cache accounting"
        )
        return {}
    return kwargs
