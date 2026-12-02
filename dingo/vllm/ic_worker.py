# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register a dedicated resident eight-H100 IC worker with the existing Video Gateway."""
import argparse
import asyncio
from contextlib import suppress
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--served-model-name", default="ic-r2")
    p.add_argument("--namespace", required=True)
    p.add_argument("--artifact-root", required=True, type=Path)
    p.add_argument("--work-root", default="/work/ic-r2", type=Path)
    p.add_argument(
        "--queue-cli",
        default=Path("/app/vllm-omni/deploy/regenerate-ic/worker/queue_cli.py"),
        type=Path,
    )
    p.add_argument("--storage-id", required=True)
    p.add_argument("--readiness-port", type=int, default=8001)
    return p


async def worker(args):
    import os
    from aiohttp import web
    from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from dingo.common.utils.graceful_shutdown import install_signal_handlers
    from dingo.common.utils.runtime import create_runtime
    from dingo.common.utils.runtime_termination import run_with_runtime_termination_guard
    from dingo.common.video_task_protocol import ENVELOPE_KEY, SCHEMA_VERSION
    from dingo.vllm.omni.detached_tasks import DetachedOmniTaskManager
    from dingo.vllm.omni.ic_queue_handler import ICHandler, NativeQueue
    from dingo.worker.config import load_worker_settings

    settings = load_worker_settings(os.getenv("DINGO_WORKER_CONFIG"),
        adapter="h3_ic", execution_capacity=1,max_execution_capacity=1)
    runtime, loop = create_runtime(discovery_backend="etcd",request_plane="tcp",event_plane="zmq")
    endpoint = runtime.endpoint(args.namespace+".backend.generate")
    stop = asyncio.Event()
    install_signal_handlers(loop,runtime,[endpoint],stop)
    queue = NativeQueue(args.work_root,args.queue_cli)
    handler = ICHandler(queue, storage_id=args.storage_id, backend_model=args.served_model_name)
    manager = DetachedOmniTaskManager(handler, args.artifact_root, execution_capacity=settings.execution_capacity,
        prefetch_capacity=0, binary_results=True, inline_results=True, drain_timeout_s=900)
    registered = False

    async def ready(_):
        ok = registered and manager.accepting and handler.video_ready
        return web.json_response({"ready":ok}, status=200 if ok else 503)
    async def health(_):
        return web.json_response({"healthy":not stop.is_set()},status=503 if stop.is_set() else 200)
    async def metrics(_):
        return web.Response(body=generate_latest(), headers={"Content-Type":CONTENT_TYPE_LATEST})
    app = web.Application()
    app.router.add_get("/ready", ready)
    app.router.add_get("/health", health)
    app.router.add_get("/metrics", metrics)
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server,"0.0.0.0",args.readiness_port).start()

    async def serve():
        nonlocal registered
        while not stop.is_set():
            state = await queue.invoke("health")
            if state.get("status") == "ready" and state.get("epoch"):
                break
            if state.get("status") == "failed":
                raise RuntimeError("IC resident failed initialization")
            await asyncio.sleep(2)
        if stop.is_set():
            return
        epoch = state["epoch"]
        handler.video_ready = True
        await register_model(ModelInput.Text,ModelType.Videos,endpoint,args.model,args.served_model_name,
                             kv_cache_block_size=16,worker_type=WorkerType.Aggregated,needs=[])
        registered = True
        serving = asyncio.ensure_future(endpoint.serve_endpoint(manager.generate,graceful_shutdown=True,
            health_check_payload={ENVELOPE_KEY:{"schema_version":SCHEMA_VERSION,"op":"capabilities"}}))
        try:
            while not serving.done() and not stop.is_set():
                await asyncio.sleep(2)
                state = await queue.invoke("health")
                if not handler.video_ready or state.get("status") != "ready" or state.get("epoch") != epoch:
                    raise RuntimeError("IC resident no longer matches registered epoch")
            if serving.done():
                await serving
        finally:
            handler.video_ready = registered = False
            with suppress(Exception):
                await endpoint.unregister_endpoint_instance()
            serving.cancel()
            await asyncio.gather(serving,return_exceptions=True)
    try:
        await run_with_runtime_termination_guard(serve(),runtime,stop,component="standalone IC R2 worker")
    finally:
        await manager.shutdown()
        await server.cleanup()


if __name__ == "__main__":
    import uvloop
    uvloop.run(worker(parser().parse_args()))
