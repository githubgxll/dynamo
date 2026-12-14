# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-compatible error formatting isolated from /v1/videos error responses."""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any

from aiohttp import web

from dingo.video_gateway.errors import GatewayError, StoreUnavailable

logger = logging.getLogger(__name__)


def ok_base_resp() -> dict[str, Any]:
    return {"status_code": 0, "status_msg": "success"}


def minimax_status_code(http_status: int, error_code: str | None = None) -> int:
    """Map Gateway HTTP status / error code to MiniMax base_resp.status_code."""
    if error_code in {"queue_full", "rate_limited"} or http_status == 429:
        return 1002
    if http_status in {401, 403}:
        return 1004
    if http_status in {404, 410}:
        return 2049
    if http_status in {400, 409, 413, 415, 422}:
        return 2013
    return 1000


def error_payload(
    *,
    http_status: int,
    code: str,
    message: str,
    param: str | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if param is not None:
        err["param"] = param
    return {
        "base_resp": {
            "status_code": minimax_status_code(http_status, code),
            "status_msg": message,
        },
        "error": err,
    }


def minimax_error_boundary(handler):
    """Wrap MiniMax route handlers so errors render with base_resp without touching /v1/videos."""

    @wraps(handler)
    async def wrapped(request: web.Request) -> web.StreamResponse:
        try:
            return await handler(request)
        except GatewayError as exc:
            return web.json_response(
                error_payload(
                    http_status=exc.status,
                    code=exc.code,
                    message=exc.message,
                    param=exc.param,
                ),
                status=exc.status,
                headers=exc.headers,
            )
        except StoreUnavailable as exc:
            return web.json_response(
                error_payload(
                    http_status=503,
                    code="service_unavailable",
                    message=str(exc),
                ),
                status=503,
            )
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(
                error_payload(
                    http_status=413,
                    code="payload_too_large",
                    message="request body is too large",
                ),
                status=413,
            )
        except web.HTTPException as exc:
            headers = {"Allow": exc.headers["Allow"]} if "Allow" in exc.headers else None
            return web.json_response(
                error_payload(
                    http_status=exc.status,
                    code="http_request_error",
                    message=exc.reason or "HTTP request failed",
                ),
                status=exc.status,
                headers=headers,
            )
        except Exception:
            logger.exception("unhandled MiniMax API request error")
            return web.json_response(
                error_payload(
                    http_status=500,
                    code="internal_error",
                    message="internal video Gateway error",
                ),
                status=500,
            )

    return wrapped
