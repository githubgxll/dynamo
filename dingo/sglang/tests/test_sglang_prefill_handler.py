# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from dingo.sglang.request_handlers import cancellation
from dingo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.fault_tolerance,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("ordered_cancellation", [False, True])
@pytest.mark.parametrize(
    "phase", ["before_registration", "before_dispatch", "after_dispatch"]
)
async def test_prefill_cancellation_waits_for_dispatch_and_drains(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    native: bool,
    ordered_cancellation: bool,
):
    request_id = "native-request-id" if native else "request-id"
    engine_request_id = "internal-request-id"
    registry = {}
    abort_calls = []
    started = asyncio.Event()
    registered = asyncio.Event()
    dispatched = asyncio.Event()
    aborted = asyncio.Event()
    drained = asyncio.Event()
    cancelled = asyncio.Event()
    polling = asyncio.Event()
    allow_registration = asyncio.Event()
    allow_dispatch = asyncio.Event()
    if phase != "before_registration":
        allow_registration.set()
    if phase == "after_dispatch":
        allow_dispatch.set()

    async def results(rid):
        started.set()
        try:
            await allow_registration.wait()
            state = SimpleNamespace(
                time_stats=SimpleNamespace(api_server_dispatch_finish_time=0.0)
            )
            registry[rid] = state
            registered.set()
            await allow_dispatch.wait()
            state.time_stats.api_server_dispatch_finish_time = 1.0
            dispatched.set()
            response = {"meta_info": {"id": rid}}
            yield response
            await aborted.wait()
        finally:
            registry.pop(rid, None)
            drained.set()

    def abort_request(*, rid, abort_all):
        abort_calls.append((rid, abort_all))
        if rid in registry and dispatched.is_set():
            aborted.set()

    def generate_request(request, _context):
        return results(request.rid)

    class _Engine:
        tokenizer_manager = SimpleNamespace(
            rid_to_state=registry,
            abort_request=abort_request,
            generate_request=generate_request,
        )

        async def async_generate(self, **kwargs):
            return results(kwargs["rid"])

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = _Engine()
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(pp_size=1, enable_dp_attention=False)
    )
    handler.shutdown_event = None
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler.enable_trace = False
    handler._abort_tasks = set()
    handler._consume_tasks = set()
    handler._supports_ordered_cancellation = ordered_cancellation
    handler._generate_bootstrap_room = lambda: 17
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.require_reasoning_kwargs",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        cancellation, "resolved_server_args", lambda server_args: server_args
    )
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.new_sglang_request_id",
        lambda: engine_request_id,
    )
    real_sleep = asyncio.sleep

    async def observed_sleep(delay):
        polling.set()
        await real_sleep(0)

    monkeypatch.setattr(
        cancellation,
        "asyncio",
        SimpleNamespace(**{**vars(asyncio), "sleep": observed_sleep}),
    )
    context = SimpleNamespace(
        id=lambda: request_id,
        trace_id=None,
        trace_headers=lambda: {},
        async_killed_or_stopped=lambda: asyncio.create_task(cancelled.wait()),
    )
    inner_request = {"token_ids": [1, 2, 3], "routing": {}}
    if native:
        inner_request["extra_args"] = {"sglang_tito": {"rid": request_id}}
    stream = handler.generate(
        {
            "request": inner_request,
            "sampling_params": {},
        },
        context,
    )
    await anext(stream)
    consumer = asyncio.create_task(_drain(stream))
    await asyncio.wait_for(started.wait(), timeout=1)
    if phase != "before_registration":
        await asyncio.wait_for(registered.wait(), timeout=1)
    if phase == "after_dispatch":
        await asyncio.wait_for(dispatched.wait(), timeout=1)

    cancelled.set()
    if phase != "after_dispatch":
        if ordered_cancellation:
            await asyncio.wait_for(polling.wait(), timeout=1)
        else:
            await asyncio.sleep(0)
        assert not abort_calls
        allow_registration.set()
        allow_dispatch.set()

    assert await asyncio.wait_for(consumer, timeout=1) == []
    assert abort_calls == [(engine_request_id, False)]
    assert dispatched.is_set()
    assert aborted.is_set()
    assert drained.is_set()
    assert not registry


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_native_batched_prefill_disables_ordered_cancellation(monkeypatch):
    captured_submitted_id = None
    captured_native_request = None

    async def native_results():
        if False:
            yield None

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = SimpleNamespace()
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler.enable_trace = False
    handler._consume_tasks = set()
    handler._supports_ordered_cancellation = True
    handler._generate_bootstrap_room = lambda: 17
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}

    async def capture_consume(_results, submitted_request_id, _context):
        nonlocal captured_submitted_id
        captured_submitted_id = submitted_request_id

    def capture_native_stream(_engine, request):
        nonlocal captured_native_request
        captured_native_request = request
        return native_results()

    handler._consume_results = capture_consume
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.new_sglang_request_id",
        lambda: "internal-request-id",
    )
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.native_generate_stream",
        capture_native_stream,
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )
    stream = handler.generate(
        {
            "request": {
                "token_ids": [[1], [2]],
                "routing": {},
                "extra_args": {"sglang_tito": {}},
            },
            "sampling_params": {},
        },
        context,
    )

    await anext(stream)
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert captured_submitted_id is None
    assert captured_native_request.input_ids == [[1], [2]]


def _kv_hit_prefill_handler(monkeypatch, responses, *, cancelled):
    async def results():
        for response in responses:
            yield response

    class _Engine:
        async def async_generate(self, **kwargs):
            return results()

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = _Engine()
    handler.config = SimpleNamespace(server_args=SimpleNamespace())
    handler.shutdown_event = None
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler.enable_trace = False
    handler._consume_tasks = set()
    handler._generate_bootstrap_room = lambda: 17
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}

    @asynccontextmanager
    async def cancellation_monitor(*args, **kwargs):
        async def fire_or_wait():
            if not cancelled:
                await asyncio.Future()

        task = asyncio.create_task(fire_or_wait())
        if cancelled:
            await task
        try:
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    handler._cancellation_monitor = cancellation_monitor
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.require_reasoning_kwargs",
        lambda engine, request, **kwargs: {},
    )
    return handler


@pytest.fixture
def prefill_responses():
    return [
        {
            "meta_info": {
                "id": "request-id",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 3,
                "cached_tokens": 2,
            }
        }
    ]


@pytest.fixture
def prefill_responses_with_write_receipt():
    return [
        {
            "meta_info": {
                "id": "request-id",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 300,
                "cached_tokens": 128,
                "cache_write_tokens": 160,
                "cache_write_ttl_s": 1800,
            }
        }
    ]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_reports_kv_cache_write_with_hit(
    monkeypatch, prefill_responses_with_write_receipt
):
    handler = _kv_hit_prefill_handler(
        monkeypatch, prefill_responses_with_write_receipt, cancelled=False
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    chunks = await _drain(
        handler.generate(
            {"request": {"token_ids": list(range(300)), "routing": {}}, "sampling_params": {}},
            context,
        )
    )

    assert len(chunks) == 2
    assert chunks[1] == {
        "token_ids": [],
        "engine_data": {
            "kv_cache_hit": {"prompt_tokens": 300, "reused_tokens": 128},
            "kv_cache_write": {
                "prompt_tokens": 300,
                "cached_tokens": 128,
                "cache_write_tokens": 160,
                "cache_write_ttl_s": 1800,
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_omits_receipt_when_engine_reports_no_write_fields(
    monkeypatch, prefill_responses
):
    """No engine write receipt → no kv_cache_write key, never zero-filled."""
    handler = _kv_hit_prefill_handler(monkeypatch, prefill_responses, cancelled=False)
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    chunks = await _drain(
        handler.generate(
            {"request": {"token_ids": [1, 2, 3], "routing": {}}, "sampling_params": {}},
            context,
        )
    )

    assert "kv_cache_write" not in chunks[1]["engine_data"]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_forwards_ttl_into_engine(
    monkeypatch, prefill_responses_with_write_receipt
):
    captured_kwargs = {}

    async def results():
        for response in prefill_responses_with_write_receipt:
            yield response

    class _Engine:
        async def async_generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return results()

    handler = _kv_hit_prefill_handler(
        monkeypatch, prefill_responses_with_write_receipt, cancelled=False
    )
    handler.engine = _Engine()
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.cache_retention_ttl_s_kwargs",
        lambda engine, ttl: {"cache_retention_ttl_s": ttl} if ttl is not None else {},
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    await _drain(
        handler.generate(
            {
                "request": {
                    "token_ids": list(range(300)),
                    "routing": {},
                    "cache_retention_ttl_s": 1800,
                },
                "sampling_params": {},
            },
            context,
        )
    )

    assert captured_kwargs["cache_retention_ttl_s"] == 1800


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_forwards_logical_policy_into_engine(monkeypatch):
    """The trusted admission-resolved policy reaches the engine on the PD
    prefill call — both worker roles may carry the policy, but only the
    prefill worker is the ledger owner; the kwarg is not filtered here."""
    captured_kwargs = {}

    async def results():
        for response in [
            {
                "meta_info": {
                    "id": "request-id",
                    "finish_reason": {"type": "length"},
                    "prompt_tokens": 3,
                    "cached_tokens": 2,
                }
            }
        ]:
            yield response

    class _Engine:
        async def async_generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return results()

    handler = _kv_hit_prefill_handler(monkeypatch, [], cancelled=False)
    handler.engine = _Engine()
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.cache_retention_ttl_s_kwargs",
        lambda engine, ttl: {"cache_retention_ttl_s": ttl} if ttl is not None else {},
    )
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.cache_logical_options_kwargs",
        lambda engine, policy: (
            {"cache_logical_options": policy} if policy is not None else {}
        ),
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    policy = {
        "scope": "ba7816bf8f01cfea",
        "operation_id": "req-example-01",
        "logical": "shadow",
    }
    await _drain(
        handler.generate(
            {
                "request": {
                    "token_ids": list(range(300)),
                    "routing": {},
                    "cache_retention_ttl_s": 1800,
                    "cache_logical_options": policy,
                },
                "sampling_params": {},
            },
            context,
        )
    )

    assert captured_kwargs["cache_logical_options"] == policy


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_drops_client_forged_policy(monkeypatch):
    """A malformed client-writable object never becomes a policy: without
    trusted admission the worker forwards nothing and the engine runs the
    physical path."""
    captured_kwargs = {}

    async def results():
        for response in [
            {
                "meta_info": {
                    "id": "request-id",
                    "finish_reason": {"type": "length"},
                    "prompt_tokens": 3,
                    "cached_tokens": 2,
                }
            }
        ]:
            yield response

    class _Engine:
        async def async_generate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return results()

    handler = _kv_hit_prefill_handler(monkeypatch, [], cancelled=False)
    handler.engine = _Engine()
    monkeypatch.setattr(
        "dingo.sglang.request_handlers.llm.prefill_handler.cache_logical_options_kwargs",
        lambda engine, policy: (
            {"cache_logical_options": policy} if policy is not None else {}
        ),
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    await _drain(
        handler.generate(
            {
                "request": {
                    "token_ids": list(range(300)),
                    "routing": {},
                    # Forged shapes: wrong scope length, unknown mode, raw
                    # string — all rejected by the admission validator.
                    "cache_logical_options": {
                        "scope": "short",
                        "operation_id": "",
                        "logical": "enforce",
                    },
                },
                "sampling_params": {},
            },
            context,
        )
    )

    assert "cache_logical_options" not in captured_kwargs


@pytest.fixture
def prefill_responses_with_logical_receipt():
    return [
        {
            "meta_info": {
                "id": "request-id",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 670,
                "cached_tokens": 640,
                "cache_write_tokens": 0,
                "cache_write_ttl_s": 300,
                "cache_logical": {
                    "state": "applied",
                    "cached": 0,
                    "write": 640,
                    "lookup_ms": 2,
                    "billing_ttl_s": 300,
                },
            }
        }
    ]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_receipt_carries_logical_snapshot(
    monkeypatch, prefill_responses_with_logical_receipt
):
    """The engine-confirmed cache_logical block rides the same trailing
    metadata-only frame as the physical receipt — one frozen snapshot for
    the Rust handoff; reused_tokens stays physical C."""
    handler = _kv_hit_prefill_handler(
        monkeypatch, prefill_responses_with_logical_receipt, cancelled=False
    )
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    chunks = await _drain(
        handler.generate(
            {
                "request": {"token_ids": list(range(670)), "routing": {}},
                "sampling_params": {},
            },
            context,
        )
    )

    assert len(chunks) == 2
    engine_data = chunks[1]["engine_data"]
    # Physical hit report is untouched by the logical view.
    assert engine_data["kv_cache_hit"] == {
        "prompt_tokens": 670,
        "reused_tokens": 640,
    }
    assert engine_data["kv_cache_write"] == {
        "prompt_tokens": 670,
        "cached_tokens": 640,
        "cache_write_tokens": 0,
        "cache_write_ttl_s": 300,
        "cache_logical": {
            "state": "applied",
            "cached": 0,
            "write": 640,
            "lookup_ms": 2,
            "billing_ttl_s": 300,
            "uncached": 30,  # 670 - 0 - 640
        },
    }


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_reports_kv_cache_hit_after_bootstrap(
    monkeypatch, prefill_responses
):
    handler = _kv_hit_prefill_handler(monkeypatch, prefill_responses, cancelled=False)
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    chunks = await _drain(
        handler.generate(
            {"request": {"token_ids": [1, 2, 3], "routing": {}}, "sampling_params": {}},
            context,
        )
    )

    assert len(chunks) == 2
    assert "disaggregated_params" in chunks[0]
    assert chunks[1] == {
        "token_ids": [],
        "engine_data": {"kv_cache_hit": {"prompt_tokens": 3, "reused_tokens": 2}},
    }


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_omits_kv_cache_hit_after_cancellation(
    monkeypatch, prefill_responses
):
    handler = _kv_hit_prefill_handler(monkeypatch, prefill_responses, cancelled=True)
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )

    chunks = await _drain(
        handler.generate(
            {"request": {"token_ids": [1, 2, 3], "routing": {}}, "sampling_params": {}},
            context,
        )
    )

    assert len(chunks) == 1
    assert "disaggregated_params" in chunks[0]


async def _drain(stream):
    return [item async for item in stream]


def _multimodal_engine(captured_kwargs, responses):
    class _Engine:
        tokenizer_manager = SimpleNamespace(
            model_config=SimpleNamespace(is_multimodal=True)
        )

        async def async_generate(self, **kwargs):
            captured_kwargs.update(kwargs)

            async def results():
                for response in responses:
                    yield response

            return results()

    return _Engine()


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_passes_ordered_raw_media_to_engine(monkeypatch):
    """Chat path: video A, image B, video C reach the engine as raw URLs in
    order — the token layout the transferred KV depends on."""
    video_a = "https://example.com/a.mp4"
    image_b = "https://example.com/b.jpg"
    video_c = "data:video/mp4;base64,AAAA"
    captured: dict = {}
    responses = [
        {
            "meta_info": {
                "id": "request-id",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 3,
                "cached_tokens": 0,
                "image_tokens": 4096,
                "video_tokens": 2048,
            }
        }
    ]
    handler = _kv_hit_prefill_handler(monkeypatch, responses, cancelled=False)
    handler.engine = _multimodal_engine(captured, responses)
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )
    request = {
        "token_ids": [1, 2, 3],
        "routing": {},
        "multi_modal_data": {
            "video_url": [{"Url": video_a}, {"Url": video_c}],
            "image_url": [{"Url": image_b}],
        },
        "extra_args": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": video_a}},
                        {"type": "image_url", "image_url": {"url": image_b}},
                        {"type": "video_url", "video_url": {"url": video_c}},
                    ],
                }
            ]
        },
    }

    await _drain(handler.generate({"request": request, "sampling_params": {}}, context))

    assert captured["video_data"] == [video_a, video_c]
    assert captured["image_data"] == [image_b]
    assert captured["audio_data"] is None


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_maps_client_media_error_to_invalid_argument(monkeypatch):
    """A media-load failure the engine raises in-stream surfaces as a public
    4xx, not the worker's generic 500."""
    from dynamo.llm.exceptions import InvalidArgument

    async def results():
        raise ValueError(
            "An exception occurred while loading VIDEO data at index 0: "
            "Could not decode video: container is corrupt"
        )
        yield None

    class _Engine:
        tokenizer_manager = SimpleNamespace(
            model_config=SimpleNamespace(is_multimodal=True)
        )

        async def async_generate(self, **kwargs):
            return results()

    handler = _kv_hit_prefill_handler(monkeypatch, [], cancelled=False)
    handler.engine = _Engine()
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )
    request = {
        "token_ids": [1, 2, 3],
        "routing": {},
        "multi_modal_data": {
            "video_url": [{"Url": "https://example.com/bad.mp4"}]
        },
        "extra_args": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/bad.mp4"},
                        }
                    ],
                }
            ]
        },
    }

    with pytest.raises(InvalidArgument, match="^Invalid media input$"):
        await _drain(
            handler.generate({"request": request, "sampling_params": {}}, context)
        )


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_prefill_keeps_server_fault_as_is(monkeypatch):
    """OOM/GPU faults stay non-4xx: the mapping must not swallow them."""

    async def results():
        raise RuntimeError("CUDA out of memory")
        yield None

    class _Engine:
        tokenizer_manager = SimpleNamespace(
            model_config=SimpleNamespace(is_multimodal=True)
        )

        async def async_generate(self, **kwargs):
            return results()

    handler = _kv_hit_prefill_handler(monkeypatch, [], cancelled=False)
    handler.engine = _Engine()
    context = SimpleNamespace(
        id=lambda: "request-id", trace_id=None, trace_headers=lambda: {}
    )
    request = {
        "token_ids": [1, 2, 3],
        "routing": {},
        "multi_modal_data": {"video_url": [{"Url": "https://example.com/v.mp4"}]},
        "extra_args": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "https://example.com/v.mp4"},
                        }
                    ],
                }
            ]
        },
    }

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        await _drain(
            handler.generate({"request": request, "sampling_params": {}}, context)
        )
