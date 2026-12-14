# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""aiohttp routes for MiniMax V2 and V1 compatible video APIs."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from aiohttp import web

from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.api import (
    _SERVICE_KEY,
    _content_response,
    _gateway_draining_error,
    _keep_upload_active,
)
from dingo.video_gateway.artifact_store import UPLOAD_HEARTBEAT_NAME
from dingo.video_gateway.context_ir.api import KEY as _CONTEXT_IR_KEY
from dingo.video_gateway.errors import GatewayError, StoreConflict, StoreUnavailable
from dingo.video_gateway.file_io import _drain_on_cancel, opened_file
from dingo.video_gateway.form_parser import parse_multipart
from dingo.video_gateway.minimax_api.config import MinimaxApiConfig
from dingo.video_gateway.minimax_api.context_ir import (
    parse_v2_context_ir_status_filter,
    render_v2_context_ir_query_response,
    render_v2_context_ir_task,
    translate_v2_context_ir_flat_multipart,
    translate_v2_context_ir_json,
)
from dingo.video_gateway.minimax_api.errors import minimax_error_boundary, ok_base_resp
from dingo.video_gateway.minimax_api.media_resolver import AssetFetcher, MediaSourceResolver
from dingo.video_gateway.minimax_api.v1 import (
    render_v1_file_retrieve_response,
    render_v1_query_response,
    translate_v1_generation_flat_multipart,
    translate_v1_generation_json,
)
from dingo.video_gateway.minimax_api.v2 import (
    parse_v2_status_filter,
    render_v2_query_response,
    render_v2_task,
    single_text,
    translate_v2_generation_flat_multipart,
    translate_v2_generation_json,
    translate_v2_regeneration_flat_multipart,
    translate_v2_regeneration_json,
)
from dingo.video_gateway.models import TERMINAL_STATUSES, TaskStatus
from dingo.video_gateway.service import Submission, VideoGatewayService

_RESOLVER_KEY = web.AppKey("minimax_media_resolver", MediaSourceResolver)
_CONTEXT_IR_PREFIX = "context-ir-"
_VALID_V2_TASK_TYPES = frozenset({"generation", "regeneration", "h3_context_ir"})


def _service(request: web.Request) -> VideoGatewayService:
    return request.app[_SERVICE_KEY]


def _context_ir_service(request: web.Request, *, required: bool = True):
    value = request.app.get(_CONTEXT_IR_KEY)
    if value is None and required:
        raise GatewayError(503, "context_ir_disabled", "ContextIR is not enabled")
    return value


def _config(request: web.Request) -> MinimaxApiConfig:
    return _service(request).config.minimax_api


def _resolver(request: web.Request) -> MediaSourceResolver:
    return request.app[_RESOLVER_KEY]


async def _read_json_body(request: web.Request, *, limit: int) -> dict[str, Any]:
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.content.iter_chunked(64 * 1024):
        size += len(chunk)
        if size > limit:
            raise GatewayError(
                413,
                "payload_too_large",
                f"JSON request body exceeds {limit} bytes",
            )
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw.strip():
        raise GatewayError(400, "invalid_json", "request body must be a JSON object")
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GatewayError(400, "invalid_json", "request body is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise GatewayError(400, "invalid_json", "request body must be a JSON object")
    return decoded


def _parse_multipart_payload_json(
    fields: dict[str, list[str]],
) -> dict[str, Any] | None:
    has_payload = "payload" in fields
    has_metadata = "metadata" in fields
    if has_payload and has_metadata:
        raise GatewayError(
            400,
            "conflicting_parameter",
            "provide only one of 'payload' or 'metadata' in multipart/form-data",
            "payload",
        )
    if not has_payload and not has_metadata:
        return None
    key = "payload" if has_payload else "metadata"
    extra_text = sorted(set(fields) - {key})
    if extra_text:
        raise GatewayError(
            400,
            "unsupported_parameter",
            f"unexpected text fields alongside {key}: {', '.join(extra_text)}",
            extra_text[0],
        )
    raw = single_text(fields, key)
    if raw is None or not raw.strip():
        raise GatewayError(400, "invalid_json", f"{key} must be a JSON object", key)
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GatewayError(400, "invalid_json", f"{key} is not valid JSON", key) from exc
    if not isinstance(decoded, dict):
        raise GatewayError(400, "invalid_json", f"{key} must be a JSON object", key)
    return decoded


def _group_multipart_uploads(
    uploads: list[UploadedArtifact],
) -> dict[str, list[UploadedArtifact]]:
    grouped: dict[str, list[UploadedArtifact]] = {}
    for item in uploads:
        grouped.setdefault(item.field_name, []).append(item)
    return grouped


async def _run_with_upload_lifecycle(
    request: web.Request,
    operation_fn: Callable[[Path], Awaitable[Submission]],
) -> Submission:
    service = _service(request)
    if service.dispatcher.draining:
        raise _gateway_draining_error()
    anticipated_input = request.content_length or service.config.media.max_total_file_bytes
    await service.ensure_submission_capacity(
        anticipated_input + service.config.media.max_result_bytes
    )
    upload_root = await service.artifacts.create_upload()
    try:
        async with opened_file(
            (upload_root / UPLOAD_HEARTBEAT_NAME).open, "rb"
        ) as marker:
            operation = asyncio.create_task(
                operation_fn(upload_root), name="minimax-upload-submit"
            )
            heartbeat = asyncio.create_task(
                _keep_upload_active(
                    marker.fileno(), service.config.lifecycle.upload_grace_s
                ),
                name="minimax-upload-heartbeat",
            )
            try:
                done, _ = await asyncio.wait(
                    {operation, heartbeat}, return_when=asyncio.FIRST_COMPLETED
                )
                if operation in done:
                    return await operation
                try:
                    await heartbeat
                except Exception as exc:
                    raise GatewayError(
                        503,
                        "upload_heartbeat_failed",
                        "upload storage heartbeat could not be maintained",
                        error_type="service_unavailable_error",
                    ) from exc
                raise RuntimeError("upload heartbeat stopped unexpectedly")
            finally:
                operation.cancel()
                heartbeat.cancel()
                await _drain_on_cancel(
                    asyncio.gather(operation, heartbeat, return_exceptions=True)
                )
    finally:
        await service.artifacts.discard(upload_root)


@minimax_error_boundary
async def v2_create_video_generation(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    resolver = _resolver(request)
    content_type = request.content_type

    async def _do(upload_root: Path) -> Submission:
        if content_type == "application/json":
            payload = await _read_json_body(request, limit=cfg.max_json_body_bytes)
            translated = await translate_v2_generation_json(
                payload,
                cfg=cfg,
                resolver=resolver,
                upload_root=upload_root,
            )
        elif content_type == "multipart/form-data":
            if not cfg.media_sources.allow_multipart:
                raise GatewayError(
                    415,
                    "unsupported_media_source",
                    "multipart/form-data is disabled for MiniMax API routes",
                )
            parsed = await parse_multipart(
                request,
                service.artifacts,
                service.config.media,
                upload_root=upload_root,
            )
            grouped = _group_multipart_uploads(parsed.uploads)
            payload = _parse_multipart_payload_json(parsed.fields)
            if payload is not None:
                translated = await translate_v2_generation_json(
                    payload,
                    cfg=cfg,
                    resolver=resolver,
                    upload_root=upload_root,
                    multipart_parts=grouped,
                    initial_used_bytes=parsed.total_bytes,
                )
            else:
                translated = await translate_v2_generation_flat_multipart(
                    parsed.fields,
                    grouped,
                    cfg=cfg,
                    resolver=resolver,
                    initial_used_bytes=parsed.total_bytes,
                )
        else:
            raise GatewayError(
                415,
                "unsupported_media_type",
                "use application/json or multipart/form-data",
            )
        return await service.submit(
            fields=translated.fields,
            uploads=translated.uploads,
            upload_root=upload_root,
            delivery_mode="async",
            idempotency_key=request.headers.get("Idempotency-Key"),
            request_operation="generate",
            public_model_alias=translated.public_model,
            aigc_watermark=translated.aigc_watermark,
            watermark_config=cfg.watermark.to_task_spec() if translated.aigc_watermark else None,
        )

    submission = await _run_with_upload_lifecycle(request, _do)
    task = submission.stored.task
    return web.json_response(
        {"task_id": task.id, "base_resp": ok_base_resp()},
        status=200,
        headers={"Location": f"/v2/query/video_generation/{task.id}"},
    )


@minimax_error_boundary
async def v2_create_video_regeneration(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    resolver = _resolver(request)
    content_type = request.content_type

    async def _do(upload_root: Path) -> Submission:
        if content_type == "application/json":
            payload = await _read_json_body(request, limit=cfg.max_json_body_bytes)
            translated = await translate_v2_regeneration_json(
                payload,
                service=service,
                cfg=cfg,
                resolver=resolver,
                upload_root=upload_root,
            )
        elif content_type == "multipart/form-data":
            if not cfg.media_sources.allow_multipart:
                raise GatewayError(
                    415,
                    "unsupported_media_source",
                    "multipart/form-data is disabled for MiniMax API routes",
                )
            parsed = await parse_multipart(
                request,
                service.artifacts,
                service.config.media,
                upload_root=upload_root,
            )
            grouped = _group_multipart_uploads(parsed.uploads)
            payload = _parse_multipart_payload_json(parsed.fields)
            if payload is not None:
                translated = await translate_v2_regeneration_json(
                    payload,
                    service=service,
                    cfg=cfg,
                    resolver=resolver,
                    upload_root=upload_root,
                    multipart_parts=grouped,
                    initial_used_bytes=parsed.total_bytes,
                )
            else:
                translated = await translate_v2_regeneration_flat_multipart(
                    parsed.fields,
                    grouped,
                    service=service,
                    cfg=cfg,
                    resolver=resolver,
                    upload_root=upload_root,
                )
        else:
            raise GatewayError(
                415,
                "unsupported_media_type",
                "use application/json or multipart/form-data",
            )
        return await service.submit(
            fields=translated.fields,
            uploads=translated.uploads,
            upload_root=upload_root,
            delivery_mode="async",
            idempotency_key=request.headers.get("Idempotency-Key"),
            request_operation="regenerate",
            public_model_alias=translated.public_model,
            regeneration_caption=translated.caption,
            regeneration_generate_sound=translated.generate_sound,
            aigc_watermark=translated.aigc_watermark,
            watermark_config=cfg.watermark.to_task_spec() if translated.aigc_watermark else None,
        )

    submission = await _run_with_upload_lifecycle(request, _do)
    task = submission.stored.task
    return web.json_response(
        {"task_id": task.id, "base_resp": ok_base_resp()},
        status=200,
        headers={"Location": f"/v2/query/video_generation/{task.id}"},
    )


async def _get_public_task(service: VideoGatewayService, task_id: str):
    stored = await service.store.get_task(task_id)
    if stored is None or stored.task.normalized_request.get("_pipeline_child"):
        raise GatewayError(404, "video_not_found", "video task was not found")
    return stored


async def _load_context_ir_query_response(
    request: web.Request, task_id: str, *, principal: str = "validation"
) -> dict[str, Any]:
    ctx_service = _context_ir_service(request, required=False)
    if ctx_service is None:
        raise GatewayError(404, "context_ir_not_found", "compiler task was not found")
    stored = await ctx_service.store.get_task(task_id)
    principal_hash = hashlib.sha256(principal.encode()).hexdigest()
    if stored is None or stored.task.principal_hash != principal_hash:
        raise GatewayError(404, "context_ir_not_found", "compiler task was not found")
    public_payload: dict[str, Any] | None = None
    if stored.task.status == "completed":
        try:
            public_payload = await ctx_service.public(stored)
        except GatewayError as exc:
            if exc.code == "context_ir_expired":
                latest = await ctx_service.store.get_task(task_id)
                if latest is not None:
                    stored = latest
            else:
                raise
    return render_v2_context_ir_query_response(stored.task, public_payload)


@minimax_error_boundary
async def v2_create_context_ir(request: web.Request) -> web.Response:
    ctx_service = _context_ir_service(request, required=True)
    cfg = _config(request)
    resolver = _resolver(request)
    content_type = request.content_type
    root, task_id, reservation = await ctx_service.begin_upload()
    ambiguous = False
    try:
        async with asyncio.timeout(ctx_service.config.upload_timeout_s):
            if content_type == "application/json":
                payload = await _read_json_body(request, limit=cfg.max_json_body_bytes)
                translated = await translate_v2_context_ir_json(
                    payload,
                    cfg=cfg,
                    resolver=resolver,
                    upload_root=root,
                )
            elif content_type == "multipart/form-data":
                if not cfg.media_sources.allow_multipart:
                    raise GatewayError(
                        415,
                        "unsupported_media_source",
                        "multipart/form-data is disabled for MiniMax API routes",
                    )
                parsed = await parse_multipart(
                    request,
                    ctx_service.artifacts,
                    ctx_service.video.config.media,
                    upload_root=root,
                )
                grouped = _group_multipart_uploads(parsed.uploads)
                payload = _parse_multipart_payload_json(parsed.fields)
                if payload is not None:
                    translated = await translate_v2_context_ir_json(
                        payload,
                        cfg=cfg,
                        resolver=resolver,
                        upload_root=root,
                        multipart_parts=grouped,
                        initial_used_bytes=parsed.total_bytes,
                    )
                else:
                    translated = await translate_v2_context_ir_flat_multipart(
                        parsed.fields,
                        grouped,
                        cfg=cfg,
                        resolver=resolver,
                        upload_root=root,
                        initial_used_bytes=parsed.total_bytes,
                    )
            else:
                raise GatewayError(
                    415,
                    "unsupported_media_type",
                    "use application/json or multipart/form-data",
                )
            stored, _created = await ctx_service.submit(
                translated.parsed,
                task_id,
                reservation,
                request.headers.get("Idempotency-Key"),
                public_model_alias=translated.public_model,
            )
        return web.json_response(
            {"task_id": stored.task.id, "base_resp": ok_base_resp()},
            status=200,
            headers={"Location": f"/v2/query/video_generation/{stored.task.id}"},
        )
    except StoreUnavailable:
        ambiguous = True
        raise
    except TimeoutError as exc:
        raise GatewayError(
            408, "context_ir_upload_timeout", "compiler upload deadline exceeded"
        ) from exc
    except StoreConflict as exc:
        raise GatewayError(
            503,
            "context_ir_store_busy",
            "compiler admission is busy; retry with the same Idempotency-Key",
        ) from exc
    finally:
        ctx_service.uploading.discard(root.name)
        if not ambiguous:
            await asyncio.shield(ctx_service.abandon_upload(root))


@minimax_error_boundary
async def v2_query_task(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    task_id = request.match_info["task_id"]
    if task_id.startswith(_CONTEXT_IR_PREFIX):
        return web.json_response(await _load_context_ir_query_response(request, task_id))
    stored = await _get_public_task(service, task_id)
    return web.json_response(render_v2_query_response(stored.task, cfg))


@minimax_error_boundary
async def v2_list_or_query_tasks(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    if "task_id" in request.query:
        task_id = request.query.get("task_id", "").strip()
        if not task_id:
            raise GatewayError(
                400, "missing_required_field", "task_id must not be empty", "task_id"
            )
        if task_id.startswith(_CONTEXT_IR_PREFIX):
            return web.json_response(await _load_context_ir_query_response(request, task_id))
        stored = await _get_public_task(service, task_id)
        return web.json_response(render_v2_query_response(stored.task, cfg))

    try:
        page_num = int(request.query.get("page_num", "1"))
    except ValueError as exc:
        raise GatewayError(400, "invalid_page_num", "page_num must be an integer", "page_num") from exc
    if page_num < 1:
        raise GatewayError(400, "invalid_page_num", "page_num must be >= 1", "page_num")

    try:
        page_size = int(request.query.get("page_size", "20"))
    except ValueError as exc:
        raise GatewayError(
            400, "invalid_page_size", "page_size must be an integer", "page_size"
        ) from exc
    if not 1 <= page_size <= 100:
        raise GatewayError(
            400, "invalid_page_size", "page_size must be between 1 and 100", "page_size"
        )

    raw_status = request.query.get("status")
    statuses = parse_v2_status_filter(raw_status)
    cir_statuses = parse_v2_context_ir_status_filter(raw_status)
    task_type_filter = request.query.get("task_type")
    if task_type_filter is not None:
        task_type_filter = task_type_filter.strip()
        if not task_type_filter:
            task_type_filter = None
        elif task_type_filter not in _VALID_V2_TASK_TYPES:
            raise GatewayError(
                400,
                "invalid_task_type",
                f"task_type must be one of {sorted(_VALID_V2_TASK_TYPES)}",
                "task_type",
            )
    model_filter = request.query.get("model")
    if model_filter is not None:
        model_filter = model_filter.strip()
        if not model_filter:
            model_filter = None

    needed = page_num * page_size + 1
    entries: list[tuple[int, str, str, Any]] = []

    if task_type_filter in {None, "generation", "regeneration"}:
        matched_video = 0
        cursor = None
        while matched_video < needed:
            batch = await service.store.list_tasks(
                pool_id=None, status=None, after=cursor, limit=max(64, page_size + 1), descending=True
            )
            if not batch:
                break
            for stored in batch:
                task = stored.task
                if task.normalized_request.get("_pipeline_child"):
                    continue
                if statuses is not None and task.status not in statuses:
                    continue
                operation = task.normalized_request.get("operation")
                current_type = "regeneration" if operation in {"sr_only", "regenerate_ic"} else "generation"
                if task_type_filter is not None and current_type != task_type_filter:
                    continue
                if model_filter is not None:
                    alias = task.normalized_request.get("_public_model_alias")
                    if model_filter not in {alias, task.model}:
                        continue
                entries.append((task.created_at_ms, task.id, "video", task))
                matched_video += 1
                if matched_video >= needed:
                    break
            cursor = batch[-1].task.id
            if len(batch) < max(64, page_size + 1):
                break

    ctx_service = _context_ir_service(request, required=False)
    if ctx_service is not None and task_type_filter in {None, "h3_context_ir"}:
        principal_hash = hashlib.sha256(b"validation").hexdigest()
        for raw_record in await ctx_service.store.records("tasks/"):
            stored_cir = ctx_service.store.decode(raw_record)
            cir_task = stored_cir.task
            if cir_task.principal_hash != principal_hash:
                continue
            if cir_statuses is not None and cir_task.status not in cir_statuses:
                continue
            if model_filter is not None and model_filter not in {
                cir_task.public_model_alias,
                cir_task.model,
            }:
                continue
            entries.append((cir_task.created_at_ms, cir_task.id, "context_ir", stored_cir))

    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    offset = (page_num - 1) * page_size
    page_items = entries[offset : offset + page_size]
    has_more = len(entries) > offset + page_size

    rendered: list[dict[str, Any]] = []
    for _created_ms, _tid, kind, obj in page_items:
        if kind == "video":
            rendered.append(render_v2_task(obj, cfg))
        else:
            stored_cir = obj
            public_payload: dict[str, Any] | None = None
            if stored_cir.task.status == "completed" and ctx_service is not None:
                try:
                    public_payload = await ctx_service.public(stored_cir)
                except GatewayError as exc:
                    if exc.code != "context_ir_expired":
                        raise
            rendered.append(render_v2_context_ir_task(stored_cir.task, public_payload))

    return web.json_response(
        {
            "tasks": rendered,
            "page_num": page_num,
            "page_size": page_size,
            "has_more": has_more,
            "base_resp": ok_base_resp(),
        }
    )


@minimax_error_boundary
async def v2_delete_task(request: web.Request) -> web.Response:
    service = _service(request)
    task_id = request.match_info["task_id"]
    if task_id.startswith(_CONTEXT_IR_PREFIX):
        ctx_service = _context_ir_service(request, required=False)
        if ctx_service is None:
            raise GatewayError(404, "context_ir_not_found", "compiler task was not found")
        try:
            stored_cir = await ctx_service.delete(task_id)
        except StoreConflict as exc:
            raise GatewayError(
                503, "context_ir_store_busy", "compiler cancellation contention; please retry"
            ) from exc
        action_status = (
            "cancelled"
            if stored_cir is not None and stored_cir.task.status == "cancelled"
            else "deleted"
        )
        return web.json_response(
            {
                "task_id": task_id,
                "status": action_status,
                "base_resp": ok_base_resp(),
            }
        )
    stored = await _get_public_task(service, task_id)
    action_status = "deleted"
    try:
        if stored.task.status in TERMINAL_STATUSES:
            await service.expire(stored)
        else:
            stored = await service.dispatcher.cancel(task_id, queued_only=True)
            if stored.task.status == TaskStatus.CANCELLED:
                action_status = "cancelled"
            else:
                await service.expire(stored)
    except KeyError as exc:
        raise GatewayError(404, "video_not_found", "video task was not found") from exc
    return web.json_response(
        {
            "task_id": task_id,
            "status": action_status,
            "base_resp": ok_base_resp(),
        }
    )


@minimax_error_boundary
async def v2_get_content(request: web.Request) -> web.StreamResponse:
    service = _service(request)
    stored = await _get_public_task(service, request.match_info["task_id"])
    return await _content_response(request, service, stored.task)


@minimax_error_boundary
async def v1_create_video_generation(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    resolver = _resolver(request)
    content_type = request.content_type

    async def _do(upload_root: Path) -> Submission:
        if content_type == "application/json":
            payload = await _read_json_body(request, limit=cfg.max_json_body_bytes)
            translated = await translate_v1_generation_json(
                payload,
                cfg=cfg,
                resolver=resolver,
                upload_root=upload_root,
            )
        elif content_type == "multipart/form-data":
            if not cfg.media_sources.allow_multipart:
                raise GatewayError(
                    415,
                    "unsupported_media_source",
                    "multipart/form-data is disabled for MiniMax API routes",
                )
            parsed = await parse_multipart(
                request,
                service.artifacts,
                service.config.media,
                upload_root=upload_root,
            )
            grouped = _group_multipart_uploads(parsed.uploads)
            payload = _parse_multipart_payload_json(parsed.fields)
            if payload is not None:
                translated = await translate_v1_generation_json(
                    payload,
                    cfg=cfg,
                    resolver=resolver,
                    upload_root=upload_root,
                    multipart_parts=grouped,
                    initial_used_bytes=parsed.total_bytes,
                )
            else:
                translated = await translate_v1_generation_flat_multipart(
                    parsed.fields,
                    grouped,
                    cfg=cfg,
                    resolver=resolver,
                    initial_used_bytes=parsed.total_bytes,
                )
        else:
            raise GatewayError(
                415,
                "unsupported_media_type",
                "use application/json or multipart/form-data",
            )
        return await service.submit(
            fields=translated.fields,
            uploads=translated.uploads,
            upload_root=upload_root,
            delivery_mode="async",
            idempotency_key=request.headers.get("Idempotency-Key"),
            request_operation="generate",
            public_model_alias=translated.public_model,
            aigc_watermark=translated.aigc_watermark,
            watermark_config=cfg.watermark.to_task_spec() if translated.aigc_watermark else None,
        )

    submission = await _run_with_upload_lifecycle(request, _do)
    task = submission.stored.task
    return web.json_response(
        {"task_id": task.id, "base_resp": ok_base_resp()},
        status=200,
    )


@minimax_error_boundary
async def v1_query_video_generation(request: web.Request) -> web.Response:
    service = _service(request)
    task_id = request.query.get("task_id", "").strip()
    if not task_id:
        raise GatewayError(
            400, "missing_required_field", "task_id query parameter is required", "task_id"
        )
    stored = await _get_public_task(service, task_id)
    return web.json_response(render_v1_query_response(stored.task))


@minimax_error_boundary
async def v1_files_retrieve(request: web.Request) -> web.Response:
    service = _service(request)
    cfg = _config(request)
    file_id = request.query.get("file_id", "").strip()
    if not file_id:
        raise GatewayError(
            400, "missing_required_field", "file_id query parameter is required", "file_id"
        )
    stored = await service.store.get_task(file_id)
    if stored is None or stored.task.normalized_request.get("_pipeline_child"):
        raise GatewayError(404, "file_not_found", f"file {file_id!r} was not found", "file_id")
    return web.json_response(render_v1_file_retrieve_response(stored.task, cfg))


def register(
    app: web.Application,
    service: VideoGatewayService,
    *,
    asset_fetcher: AssetFetcher | None = None,
) -> None:
    cfg = service.config.minimax_api
    if not cfg.enabled:
        return
    app[_RESOLVER_KEY] = MediaSourceResolver(
        service.config.media,
        cfg.media_sources,
        asset_fetcher=asset_fetcher,
    )
    app.router.add_post("/v2/video_generation", v2_create_video_generation)
    app.router.add_post("/v2/video_regeneration", v2_create_video_regeneration)
    app.router.add_post("/v2/h3_context_ir", v2_create_context_ir)
    app.router.add_get("/v2/query/video_generation", v2_list_or_query_tasks)
    app.router.add_get("/v2/query/video_generation/{task_id}", v2_query_task)
    app.router.add_delete("/v2/video_generation/{task_id}", v2_delete_task)
    app.router.add_get(
        "/v2/video_generation/{task_id}/content", v2_get_content, allow_head=True
    )
    if cfg.v1_compat_enabled:
        app.router.add_post("/v1/video_generation", v1_create_video_generation)
        app.router.add_get("/v1/query/video_generation", v1_query_video_generation)
        app.router.add_get("/v1/files/retrieve", v1_files_retrieve)
