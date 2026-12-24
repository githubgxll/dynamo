# SPDX-License-Identifier: Apache-2.0
"""Durable H3 -> independent SR orchestration, with fenced child admission.

Coordinators may run in multiple Gateways. Every state change is a CAS; creating
a child and linking it to its parent is one TaskStore transaction. No in-memory
coroutine owns the only copy of the execution plan or a completed base result.
"""
import asyncio
import copy
import hashlib
import logging
import os
import time
from pathlib import Path
import uuid

from dingo.common.video_sr_timings import SR_TIMINGS_KEY
from dingo.common.video_timing_schemas import MODEL_EXECUTION_KEY
from dingo.video_gateway.adapters.h3_resolution import adaptive_base_metadata
from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.adapters.h3_resolution import classify_resolution
from dingo.video_gateway.errors import GatewayError, StoreConflict
from dingo.video_gateway.file_io import run_file_io
from dingo.video_gateway.pipeline_timings import aggregate, complete_sum
from dingo.video_gateway.models import TaskStatus, TaskError, TERMINAL_STATUSES, now_ms

LOG = logging.getLogger(__name__)


def copy_checked(source, destination, size, sha256):
    """Create a private immutable copy; never trust a stale size/hash alone."""
    digest = hashlib.sha256()
    count = 0
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        with os.fdopen(fd, 'rb') as src, Path(destination).open('xb') as dst:
            if os.fstat(src.fileno()).st_size != size:
                raise ValueError('pipeline source size changed')
            while chunk := src.read(1024 * 1024):
                count += len(chunk)
                if count > size:
                    raise ValueError('pipeline source grew')
                digest.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        if count != size or digest.hexdigest() != sha256:
            raise ValueError('pipeline source checksum changed')
    except BaseException:
        Path(destination).unlink(missing_ok=True)
        raise


class VideoPipelineCoordinator:
    def __init__(self, service):
        self.service = service
        self.store = service.store
        self.artifacts = service.artifacts
        self.config = service.config
        self.dispatcher = service.dispatcher
        self.pools = [p for p in self.config.pools if p.pipeline is not None]

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception:
                LOG.exception('pipeline scan temporarily unavailable')
            await asyncio.sleep(.5)

    async def tick(self):
        if not self.dispatcher.draining:
            for pool in self.pools:
                for status in (TaskStatus.QUEUED, TaskStatus.DISPATCHING,
                               TaskStatus.IN_PROGRESS, TaskStatus.FINALIZING):
                    after = None
                    while True:
                        tasks = await self.store.list_tasks(pool_id=pool.pool_id,
                            status=status, after=after, limit=64)
                        if not tasks:
                            break
                        for stored in tasks:
                            try:
                                await self.advance(stored, pool)
                            except (StoreConflict, KeyError):
                                pass
                            except GatewayError as exc:
                                # Queue pressure / temporarily absent workers are retryable.
                                LOG.warning('pipeline admission deferred task=%s error=%s', stored.task.id, exc)
                            except Exception:
                                LOG.exception('pipeline reconciliation deferred task=%s', stored.task.id)
                        after = tasks[-1].task.id

    async def transition(self, stored, patch, event):
        updated = await self.store.transition(stored.task.id,
            expected={stored.task.status}, expected_revision=stored.revision, patch=patch)
        self.service.telemetry.record_transition(event, stored.task, updated.task,
            gateway_generation=self.dispatcher.generation, revision=updated.revision)
        return updated

    async def finish(self, stored, status, error=None, *, internal_error=None):
        ttl = (self.config.lifecycle.cancelled_ttl_s if status == TaskStatus.CANCELLED
               else self.config.lifecycle.failed_ttl_s)
        return await self.transition(stored, {'status':status, 'error':error, 'internal_error':internal_error,
            'completed_at_ms':now_ms(), 'expires_at_ms':now_ms()+int(ttl*1000)}, status.value)

    async def advance(self, stored, pool):
        task = stored.task
        if "_pipeline" not in task.normalized_request:
            return
        state = task.normalized_request['_pipeline']
        if task.status == TaskStatus.QUEUED:
            started = await self.store.start_pipeline_parent(
                stored, max_active=pool.pipeline['max_active_parents'],
                deadline_at_ms=now_ms()+int(pool.scheduling.execution_timeout_s*1000),
            )
            if started is not None:
                self.service.telemetry.record_transition('pipeline_started',
                    stored.task, started.task, gateway_generation=self.dispatcher.generation,
                    revision=started.revision)
            return started
        if task.status == TaskStatus.DISPATCHING:
            return await self.transition(stored, {'status':TaskStatus.IN_PROGRESS}, 'pipeline_started')

        children = {}
        for phase, child_id in state['children'].items():
            child = await self.store.get_task(child_id)
            if child is None:
                return await self.finish(stored, TaskStatus.FAILED,
                    TaskError('pipeline_child_missing', 'persisted stage task is missing'))
            children[phase] = child
        timed_out = task.deadline_at_ms is not None and task.deadline_at_ms <= now_ms()
        if task.cancel_requested_at_ms is not None or timed_out:
            active = [c for c in children.values() if c.task.status not in TERMINAL_STATUSES]
            for child in active:
                await self.dispatcher.cancel(child.task.id)
            if active:
                return
            status = TaskStatus.CANCELLED if task.cancel_requested_at_ms is not None else TaskStatus.FAILED
            return await self.finish(stored, status, TaskError(
                'cancelled' if status == TaskStatus.CANCELLED else 'pipeline_timeout',
                'video task was cancelled' if status == TaskStatus.CANCELLED else 'pipeline execution deadline exceeded'))

        # Refuse semantic drift across a restart. Existing children are never regenerated.
        for phase in ('base', 'sr'):
            actual = self.config.pools_by_id.get(state[phase+'_pool'])
            if actual is None or actual.configuration_revision != state[phase+'_revision']:
                for child in children.values():
                    if child.task.status not in TERMINAL_STATUSES:
                        await self.dispatcher.cancel(child.task.id)
                        return
                return await self.finish(stored, TaskStatus.FAILED,
                    TaskError('configuration_changed', 'pipeline stage configuration changed'))
        phase = state['phase']
        if task.status == TaskStatus.FINALIZING:
            return await self.publish(stored, children[phase].task)
        child = children.get(phase)
        if child is None:
            return await self.create_child(stored, phase, children)
        if child.task.status not in TERMINAL_STATUSES:
            return
        if child.task.status != TaskStatus.COMPLETED:
            return await self.finish(stored, TaskStatus.FAILED,
                child.task.error or TaskError('pipeline_stage_failed', phase+' stage failed'),
                internal_error=child.task.internal_error)
        if phase == 'base' and 'super_resolution' in task.normalized_request:
            state = copy.deepcopy(state)
            state['phase'] = 'sr'
            return await self.transition(stored, {'normalized_request':{
                **task.normalized_request, '_pipeline':state}}, 'pipeline_sr_queued')

        base = children['base'].task
        normalized = dict(task.normalized_request)
        for key, source in ((MODEL_EXECUTION_KEY, base), (SR_TIMINGS_KEY, child.task)):
            if key in source.normalized_request:
                normalized[key] = source.normalized_request[key]
        metrics, stages = aggregate(task, {name: c.task for name, c in children.items()})
        normalized['_pipeline_metrics'] = metrics
        return await self.transition(stored, {'status':TaskStatus.FINALIZING,
            'normalized_request':normalized, 'queue_wait_s':stages.get('queue'),
            'inference_time_s':stages.get('execution'),
            'stage_durations':{**stages, **({'worker_queue_wait':stages['worker_queue']}
                if 'worker_queue' in stages else {})}}, 'finalization_started')

    async def create_child(self, parent, phase, children):
        task = parent.task
        state = task.normalized_request['_pipeline']
        pool = self.config.pools_by_id[state[phase+'_pool']]
        # Avoid reading/copying files on every tick while a stage is unavailable.
        if not self.dispatcher.has_admission_workers(pool.pool_id):
            return
        if await self.store.queue_depth(pool.pool_id) >= pool.scheduling.queue_limit:
            return
        root = await self.artifacts.create_upload()
        uploads = []
        prepared = None
        try:
            if phase == 'base':
                manifest = await self.artifacts.read_json(Path(task.input_manifest_path))
                parent_root = await self.artifacts.resolve_task_root(task.deployment_id, task.pool_id, task.id)
                for entry in manifest:
                    source = self.artifacts.result_path(parent_root / entry['path'])
                    destination = root / 'inputs' / (str(entry['ordinal'])+'-'+Path(entry['path']).name)
                    await run_file_io(copy_checked, source, destination, entry['bytes'], entry['sha256'])
                    uploads.append(UploadedArtifact(entry['field_name'],entry['ordinal'],entry['filename'],
                        entry['content_type'],destination,entry['bytes'],entry['sha256']))
                prepared = copy.deepcopy(task.normalized_request)
                prepared.pop('_pipeline', None)
                # Never burn explicit watermark onto the intermediate 768P base
                # stage; the SR child applies watermark once to the final video.
                prepared.pop('aigc_watermark', None)
                prepared.pop('_watermark_config', None)
                sr = prepared.pop('super_resolution', None)
                if sr:
                    prepared.update(width=sr['base_width'],height=sr['base_height'], **adaptive_base_metadata(sr))
                base_model = task.model if task.model in pool.served_models else pool.served_models[0]
                prepared.update(public_model=base_model, backend_model=pool.backend_model)
                # Transport is selected by the actual base pool, not the parent.
                prepared.pop('shared_inputs', None)
                if pool.adapter.options.get('reference_transport') == 'shared_files_v1':
                    prepared['shared_inputs']={'storage_id':pool.adapter.options['shared_storage_id']}
                fields = {'model':[base_model]}
            else:
                base = children['base'].task
                source = self.artifacts.result_path(base.result_path)
                destination = root / 'inputs' / 'base.mp4'
                await run_file_io(copy_checked, source, destination, base.result_bytes, base.result_sha256)
                uploads=[UploadedArtifact('input_references',0,'base.mp4','video/mp4',destination,
                    base.result_bytes,base.result_sha256)]
                tier = classify_resolution(task.normalized_request['width'], task.normalized_request['height'], super_resolution=True)
                parent_sr = task.normalized_request['super_resolution']
                if 'adaptive_keyframe' in parent_sr:
                    tier = task.normalized_request['adaptive_resolution']
                fields={'model':[pool.served_models[0]],'operation':['sr_only'],'resolution':[tier]}
                # The SR adapter must agree with the already admitted parent canvas.
                kwargs = {'pipeline_sr': parent_sr} if 'adaptive_keyframe' in parent_sr else {}
                if pool.adapter.name == "h3_ic":
                    kwargs = {"pipeline_sr": parent_sr, "caption": task.normalized_request["prompt"]}
                adapter = self.service.adapters[pool.pool_id]
                normalized = await run_file_io(adapter.normalize_request, fields, uploads, pool.served_models[0], **kwargs)
                if pool.adapter.name == "h3_ic" and normalized["generate_sound"]:
                    upload, normalized = await run_file_io(
                        adapter.prepare_upscale_source, uploads[0], normalized,
                        max_bytes=self.config.media.max_result_bytes,
                    )
                    uploads = [upload]
                if task.normalized_request.get("aigc_watermark"):
                    normalized["aigc_watermark"] = True
                    if "_public_model_alias" in task.normalized_request:
                        normalized["_public_model_alias"] = task.normalized_request["_public_model_alias"]
                    if "_watermark_config" in task.normalized_request:
                        normalized["_watermark_config"] = copy.deepcopy(
                            task.normalized_request["_watermark_config"]
                        )
                    prepared = normalized
                elif kwargs:
                    prepared = normalized
                if (normalized['width'],normalized['height']) != (task.normalized_request['width'],task.normalized_request['height']):
                    raise ValueError('SR source selects a different canvas than the admitted parent')
        except Exception as exc:
            await self.artifacts.discard(root)
            return await self.finish(parent, TaskStatus.FAILED,
                TaskError('pipeline_input_invalid', str(exc)))
        # TaskStore atomically checks this parent revision and cancellation bit,
        # admits the child, and records its ID in the parent. Losers cannot launch work.
        await self.service.submit(fields=fields,uploads=uploads,upload_root=root,
            delivery_mode='async',idempotency_key=phase,principal='pipeline:'+task.id,
            pipeline_parent=parent,pipeline_phase=phase,prepared_request=prepared)

    async def publish(self, stored, child):
        task = stored.task
        root = await self.artifacts.resolve_task_root(task.deployment_id,task.pool_id,task.id)
        destination = root / ('result-pipeline-'+uuid.uuid4().hex+'.mp4')
        try:
            started = time.monotonic()
            source = self.artifacts.result_path(child.result_path)
            await run_file_io(copy_checked,source,destination,child.result_bytes,child.result_sha256)
            elapsed = time.monotonic() - started
            metrics = dict(task.normalized_request.get('_pipeline_metrics', {}))
            metrics['publish_s'] = elapsed
            phases = task.normalized_request['_pipeline']['children']
            finalizing = complete_sum([metrics.get(f'{p}_finalize_s') for p in phases] + [elapsed])
            updated = await self.transition(stored, {'status':TaskStatus.COMPLETED,
                'finalize_time_s':finalizing,
                'result_path':str(destination),'result_bytes':child.result_bytes,'result_sha256':child.result_sha256,
                'completed_at_ms':now_ms(),'expires_at_ms':now_ms()+int(self.config.lifecycle.completed_ttl_s*1000),
                'normalized_request':{**task.normalized_request,'_pipeline_metrics':metrics,'_result_media':child.normalized_request.get('_result_media',{})}},
                'completed')
            return updated
        except StoreConflict:
            destination.unlink(missing_ok=True)
            raise
        except Exception:
            # Preserve a candidate after an ambiguous store write; next tick
            # reads the durable task before deciding whether another copy is needed.
            raise
