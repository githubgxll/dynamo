# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-compatible error formatting isolated from /v1/videos error responses."""

from __future__ import annotations

import logging
from functools import wraps
from typing import Any

from aiohttp import web

from dingo.video_gateway.errors import GatewayError, StoreUnavailable
from dingo.video_gateway.ids import new_video_id

logger = logging.getLogger(__name__)


def _v2_error_type(http_status: int) -> str:
    return {
        400: "bad_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        408: "request_timeout_error",
        409: "conflict_error",
        410: "gone_error",
        413: "payload_too_large_error",
        415: "unsupported_media_type_error",
        416: "range_not_satisfiable_error",
        422: "unprocessable_entity_error",
        429: "rate_limit_error",
        503: "service_unavailable_error",
        507: "service_unavailable_error",
    }.get(http_status, "server_error")


def _v2_request_id(request: web.Request) -> str:
    raw = request.headers.get("X-Request-Id")
    if raw is not None:
        cleaned = raw.strip()
        if 1 <= len(cleaned) <= 128:
            return cleaned
    return new_video_id().replace("video-", "req-", 1)


def v2_error_payload(
    *,
    http_status: int,
    code: str,
    message: str,
    request_id: str,
) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": _v2_error_type(http_status),
            "code": code,
            "message": message,
            "http_code": str(http_status),
        },
        "request_id": request_id,
    }


def v2_error_boundary(handler):
    """Wrap MiniMax V2 route handlers with official V2 error envelope + Gateway code."""

    @wraps(handler)
    async def wrapped(request: web.Request) -> web.StreamResponse:
        request_id = _v2_request_id(request)
        try:
            return await handler(request)
        except GatewayError as exc:
            return web.json_response(
                v2_error_payload(
                    http_status=exc.status,
                    code=exc.code,
                    message=exc.message,
                    request_id=request_id,
                ),
                status=exc.status,
                headers=exc.headers,
            )
        except StoreUnavailable as exc:
            return web.json_response(
                v2_error_payload(
                    http_status=503,
                    code="service_unavailable",
                    message=str(exc),
                    request_id=request_id,
                ),
                status=503,
            )
        except web.HTTPRequestEntityTooLarge:
            return web.json_response(
                v2_error_payload(
                    http_status=413,
                    code="payload_too_large",
                    message="request body is too large",
                    request_id=request_id,
                ),
                status=413,
            )
        except web.HTTPException as exc:
            headers = {"Allow": exc.headers["Allow"]} if "Allow" in exc.headers else None
            return web.json_response(
                v2_error_payload(
                    http_status=exc.status,
                    code="http_request_error",
                    message=exc.reason or "HTTP request failed",
                    request_id=request_id,
                ),
                status=exc.status,
                headers=headers,
            )
        except Exception:
            logger.exception("unhandled MiniMax V2 API request error request_id=%s", request_id)
            return web.json_response(
                v2_error_payload(
                    http_status=500,
                    code="internal_error",
                    message="internal video Gateway error",
                    request_id=request_id,
                ),
                status=500,
            )

    return wrapped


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
