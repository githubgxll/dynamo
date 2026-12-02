"""Bridge the Gateway's attempt-scoped binary protocol to a resident R2 queue."""
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from dingo.common.video_result_file import BINARY_RESULT_WRITER, validate_descriptor

LOG = logging.getLogger(__name__)
JOURNAL = "ic-native-receipt.json"


class NativeQueue:
    def __init__(self, root, cli):
        self.root, self.cli = Path(root), Path(cli)

    async def invoke(self, *args):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(self.cli), "--root", str(self.root), *args,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), 120)
        except BaseException:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            raise
        if len(stdout) > 128*1024:
            raise RuntimeError("unexpected IC queue reply size")
        value = json.loads(stdout)
        if not isinstance(value, dict) or (proc.returncode and args[0] != "health"
                                          and value.get("status") not in ("failed","not_found")):
            raise RuntimeError("IC queue operation failed")
        return value


def prepare_inputs(root, key, payload, writer_root, storage_id):
    from dingo.vllm.omni.sr_only_handler import stage_source
    source = stage_source(writer_root, payload["source"], storage_id)
    parent = root/"uploads"
    parent.mkdir(exist_ok=True, parents=True)
    target = parent/key
    temp = Path(tempfile.mkdtemp(prefix=".stage-", dir=parent))
    geometry = payload.get("geometry")
    plan = json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode() if geometry is not None else None
    try:
        shutil.copyfile(source, temp/"source.mp4")
        (temp/"prompt.txt").write_bytes(payload["prompt"].encode("utf-8"))
        if plan is not None:
            (temp/"geometry.json").write_bytes(plan)
        try:
            temp.rename(target)
        except OSError:
            # A new Gateway attempt for the same task can see the original upload.
            if not target.is_dir() or target.is_symlink():
                raise
            with (target/"source.mp4").open("rb") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != payload["source"]["entry"]["sha256"]:
                    raise RuntimeError("IC task input changed across attempts")
            if (target/"prompt.txt").read_bytes() != payload["prompt"].encode("utf-8"):
                raise RuntimeError("IC task caption changed across attempts")
            existing_plan = target/"geometry.json"
            if (existing_plan.read_bytes() if existing_plan.exists() else None) != plan:
                raise RuntimeError("IC task geometry changed across attempts")
    finally:
        if temp.exists():
            shutil.rmtree(temp)
        source.unlink(missing_ok=True)


def checked_output(root, key, receipt, limit):
    relative = f"jobs/{key}/output.mp4"
    if receipt.get("output") != relative:
        raise RuntimeError("unexpected IC output receipt")
    with (root/relative).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size != receipt["bytes"] or not 0 < size <= limit:
            raise RuntimeError("IC output exceeds result limit or differs from receipt")
        data = stream.read(size+1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != receipt["sha256"]:
        raise RuntimeError("IC output checksum mismatch")
    return data


def prior_delivery(writer, key, fingerprint):
    """Restore an acknowledged result on Gateway takeover, without rerunning the GPU."""
    from dingo.vllm.omni.seedvr2_execution import read_journal
    for attempt in writer.root.parent.iterdir():
        if not attempt.is_dir() or attempt.is_symlink():
            continue
        record = read_journal(attempt/JOURNAL)
        if not record or record.get("queue_id") != key or record.get("fingerprint") != fingerprint:
            continue
        if record.get("status") != "succeeded":
            continue
        descriptor = validate_descriptor(record["artifact"])
        path = attempt/descriptor["filename"]
        if (path.is_symlink() or not path.is_file() or path.stat().st_size != descriptor["bytes"]
                or descriptor["bytes"] > writer.max_bytes):
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != descriptor["sha256"]:
            raise RuntimeError("durable IC result differs from receipt")
        return record, data
    return None


class ICHandler:
    def __init__(self, queue, *, storage_id, backend_model):
        self.queue, self.storage_id, self.backend_model = queue, storage_id, backend_model
        self.video_ready = False

    async def execute(self, key, payload, writer, context):
        from dingo.video_gateway.adapters.h3_ic import CANVASES, FRAMES, PROMPT_MAX
        if (set(payload) - {"geometry"} != {"operation","model","source","tier","prompt"}
                or payload["model"] != self.backend_model or payload["operation"] != "regenerate_ic"
                or payload["tier"] not in ("1080p", "1440p")
                or not isinstance(payload["prompt"],str) or not payload["prompt"].strip()
                or "\x00" in payload["prompt"] or len(payload["prompt"].encode("utf8")) > PROMPT_MAX):
            raise ValueError("malformed IC payload")
        source = payload["source"]["media"]
        shape = (source["width"],source["height"])
        if source["frames"] not in FRAMES or source["fps"] != 24 or type(source["audio"]) is not bool:
            raise ValueError("invalid IC source metadata")
        geometry = payload.get("geometry")
        if geometry is None:
            if shape not in CANVASES or not source["audio"]:
                raise ValueError("invalid original IC source metadata")
            expected_size = CANVASES[shape][{"1080p":"1080P","1440p":"2K"}[payload["tier"]]]
        else:
            if not isinstance(geometry, dict) or geometry.get("source") != list(shape) or geometry.get("audio") is not source["audio"]:
                raise ValueError("IC geometry disagrees with the source descriptor")
            expected_size = tuple(geometry["delivery"])
        if context.is_stopped():
            return None
        fingerprint = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode("utf8")).hexdigest()
        previous = await asyncio.to_thread(prior_delivery,writer,key,fingerprint)
        if previous:
            rec, data = previous
            artifact = await writer.write(data)
            await self.persist_and_ack(writer, dict(rec,artifact=artifact))
            return artifact
        await asyncio.to_thread(prepare_inputs,self.queue.root,key,payload,writer.root,self.storage_id)
        try:
            reply = await self.queue.invoke("submit","--id",key,"--tier",payload["tier"])
            if reply.get("id") != key:
                raise RuntimeError("IC submit receipt differs from task")
            next_health_check = time.monotonic() + 10
            while True:
                reply = await self.queue.invoke("status","--id",key)
                if reply.get("id") != key or reply.get("status") not in ("queued","running","failed","succeeded"):
                    raise RuntimeError("IC job lost its authoritative receipt")
                if reply["status"] in ("failed","succeeded"):
                    break
                if time.monotonic() >= next_health_check:
                    health = await self.queue.invoke("health")
                    if health.get("status") not in {"ready","draining"}:
                        raise RuntimeError("IC resident unavailable before job settlement")
                    next_health_check = time.monotonic() + 10
                await asyncio.sleep(2)
        except Exception:
            # Unknown execution ownership: retire this registration until a fresh
            # resident boot/queue scan establishes an authoritative state.
            self.video_ready = False
            raise
        if reply["status"] == "failed":
            from dingo.vllm.omni.seedvr2_execution import write_journal
            failed = {"status":"failed","queue_id":key,"fingerprint":fingerprint, "epoch":reply.get("epoch"),
                      "reason":str(reply.get("reason",""))[:1024]}
            await asyncio.to_thread(write_journal,writer.root/JOURNAL,failed)
            raise RuntimeError("resident IC request failed")
        if (reply.get("width"),reply.get("height")) != expected_size or (
                reply.get("frames"),reply.get("fps")) != (source["frames"],24):
            raise RuntimeError("IC result differs from the request")
        data = await asyncio.to_thread(checked_output, self.queue.root, key, reply, writer.max_bytes)
        artifact = await writer.write(data)
        await self.persist_and_ack(writer, {"status":"succeeded","queue_id":key,"epoch":reply["epoch"],
            "fingerprint":fingerprint,"artifact":artifact,"source_sha256":payload["source"]["entry"]["sha256"],
            "prompt_sha256":hashlib.sha256(payload["prompt"].encode("utf8")).hexdigest(),
            "width":reply["width"],"height":reply["height"],"frames":reply["frames"],"fps":reply["fps"]})
        return artifact

    async def persist_and_ack(self,writer,receipt):
        from dingo.vllm.omni.seedvr2_execution import write_journal
        await asyncio.to_thread(write_journal,writer.root/JOURNAL,receipt)
        # Failure to reclaim local files must never invalidate a proven, durable result.
        try:
            await self.queue.invoke("ack","--id",receipt["queue_id"],"--sha256",receipt["artifact"]["sha256"])
        except Exception:
            LOG.warning("IC media cleanup pending, use receipt %s",writer.root/JOURNAL,exc_info=True)

    async def generate(self, payload, context):
        writer = BINARY_RESULT_WRITER.get()
        if writer is None or writer.root.parent.name != "attempts" or not self.video_ready:
            raise RuntimeError("IC requires a ready detached binary worker")
        key = hashlib.sha256(str(writer.root.parent.parent).encode("utf8")).hexdigest()
        started = time.monotonic()
        work = asyncio.create_task(self.execute(key,payload,writer,context))
        interrupted = False
        while True:
            try:
                artifact = await asyncio.shield(work)
                break
            except asyncio.CancelledError:
                interrupted = True
                if work.done():
                    work.result()
                    raise
        if interrupted or artifact is None or context.is_stopped():
            raise asyncio.CancelledError
        elapsed = time.monotonic() - started
        yield {"status":"completed","data":[{"output_format":"mp4","artifact":artifact}],
               "inference_time_s":elapsed,
               "super_resolution_timings":{"schema_version":1,"unit":"seconds","stages":{"service":elapsed}}}
