# SPDX-License-Identifier: Apache-2.0
"""Real multipart Gateway -> runtime control -> durable Worker integration."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from dingo.video_gateway.adapters.minimax_h3 import MiniMaxH3VideoAdapter
from dingo.video_gateway.api import error_middleware
from dingo.video_gateway.context_ir.api import KEY, register
from dingo.video_gateway.context_ir.config import BackendConfig, ContextIRConfig
from dingo.video_gateway.context_ir.service import ContextIRService
from dingo.context_ir.runtime import create_task_manager
from tests.video_gateway.test_context_ir_http import form
from tests.video_gateway.test_etcd_task_store import FakeEtcd


@pytest.fixture
async def worker_stack(make_gateway_config):
 cfg=make_gateway_config()
 backend=BackendConfig(transport='worker',worker_pool='compiler',backend_target='dyn://test.compiler.compile',storage_id='shared')
 cfg=replace(cfg,context_ir=ContextIRConfig(enabled=True,backends={'h3':backend},model_bindings={'public-fl':'h3'},sweeper_interval_s=.1))
 gate=asyncio.Event();gate.set()
 class Handler:
  async def execute(self,request,root,cancelled):
   await gate.wait()
   return {'result':{'content':{'prompt':'A bird flies.'},'warnings':[]},'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15,'complete':True}}
 manager=create_task_manager(Handler(),cfg.artifact_store.root/'_context_ir'/cfg.deployment_id,
      deployment_id=cfg.deployment_id,pool_id='compiler',instance_id='1',capacity_domain='qwen',storage_id='shared')
 await manager.start()
 class Client:
  def instance_ids(self):return [1]
  async def direct(self,payload,instance_id,context):return manager.generate(payload)
 async def capacity(required):pass
 video=SimpleNamespace(config=cfg,dispatcher=SimpleNamespace(draining=False,context_factory=lambda *a:SimpleNamespace(stop_generating=lambda:None)),
   resolve_pool=cfg.pool_for_model,adapters={cfg.pools[0].pool_id:MiniMaxH3VideoAdapter(cfg.pools[0])},
   ensure_submission_capacity=capacity,context_ir_clients={'h3':Client()})
 service=ContextIRService(video,client=FakeEtcd())
 app=web.Application(middlewares=[error_middleware]);app[KEY]=service;register(app)
 client=TestClient(TestServer(app));await client.start_server();await service.start()
 yield service,manager,client,gate
 gate.set();await manager.shutdown(2);await service.stop();await client.close()

async def wait_terminal(client,task_id):
 for _ in range(80):
  data=await (await client.get('/v1/context-ir/'+task_id)).json()
  if data['status'] in {'completed','failed','cancelled'}:return data
  await asyncio.sleep(.1)
 raise AssertionError(data)

async def test_worker_transport_public_result_and_usage(worker_stack):
 _service,manager,client,_gate=worker_stack
 response=await client.post('/v1/context-ir',data=form())
 assert response.status==202,await response.text()
 created=await response.json()
 result=await wait_terminal(client,created['id'])
 assert result['status']=='completed',result
 assert result['content']['prompt']=='A bird flies.'
 assert result['usage']['total_tokens']==15
 assert set(result)-set(created)=={'completed_at','expires_at','content','warnings'}-{'completed_at','expires_at'}
 assert not manager.jobs

async def test_worker_cancel_keeps_slot_until_physical_completion(worker_stack):
 service,manager,client,gate=worker_stack
 gate.clear()
 response=await client.post('/v1/context-ir',data=form())
 created=await response.json();task_id=created['id']
 for _ in range(40):
  if manager.jobs:break
  await asyncio.sleep(.1)
 assert manager.jobs
 await client.delete('/v1/context-ir/'+task_id)
 assert (await wait_terminal(client,task_id))['status']=='cancelled'
 assert manager.jobs
 gate.set()
 for _ in range(50):
  active=await service.store.client.range('/dingo/task-runtime/v2/'+service.video.config.deployment_id+'/active/',prefix=True)
  if not active:break
  await asyncio.sleep(.1)
 assert not active

async def test_terminal_worker_releases_unused_storage_reservation(worker_stack):
 service,manager,client,gate=worker_stack
 response=await client.post("/v1/context-ir",data=form())
 created=await response.json()
 result=await wait_terminal(client,created["id"])
 assert result["status"]=="completed"
 for _ in range(20):
  stored=await service.store.get_task(created["id"])
  if stored.task.reserved_bytes < 1024*1024:break
  await asyncio.sleep(.1)
 assert stored.task.reserved_bytes<1024*1024
 reserved=await service.store.client.get(service.store.key("counters/h3/reserved_bytes"))
 assert int(reserved.value)==stored.task.reserved_bytes

async def test_worker_prometheus_terminal_and_timings_are_recorded_once(worker_stack):
 service,manager,client,gate=worker_stack
 response=await client.post('/v1/context-ir',data=form())
 tid=(await response.json())['id']
 result=await wait_terminal(client,tid)
 assert result['status']=='completed'
 lines='\n'.join(await service.metrics())
 assert 'dingo_context_ir_terminal_total{backend="h3",model="public-fl",state="completed"} 1' in lines
 for stage in ['execution_time_s','queue_wait_s']:
  assert f'dingo_context_ir_stage_duration_seconds_count{{backend="h3",model="public-fl",stage="{stage}"}} 1' in lines
 for _ in range(3):
  await client.get('/v1/context-ir/'+tid)
 assert lines=='\n'.join(await service.metrics())

async def test_worker_cancel_is_counted_before_settlement_without_double_count(worker_stack):
 service,manager,client,gate=worker_stack
 gate.clear()
 response=await client.post('/v1/context-ir',data=form())
 tid=(await response.json())['id']
 for _ in range(40):
  if manager.jobs:break
  await asyncio.sleep(.01)
 await client.delete('/v1/context-ir/'+tid)
 assert (await wait_terminal(client,tid))['status']=='cancelled'
 gate.set()
 for _ in range(80):
  slots,_=await service.store.client.range_all('/dingo/task-runtime/v2/'+service.video.config.deployment_id+'/slots/',prefix=True)
  if not slots:break
  await asyncio.sleep(.01)
 lines='\n'.join(await service.metrics())
 assert 'dingo_context_ir_terminal_total{backend="h3",model="public-fl",state="cancelled"} 1' in lines
 assert 'state="completed"' not in lines

async def test_metrics_separate_queue_limit_occupied_and_free_slots(worker_stack):
 import time
 from prometheus_client.parser import text_string_to_metric_families
 service,manager,client,gate=worker_stack
 async def values():
  return {s.name:s.value for f in text_string_to_metric_families('\n'.join(await service.metrics())) for s in f.samples}
 await service.dispatcher.worker.refresh()
 idle=await values()
 assert idle['dingo_context_ir_queue_limit']==32
 assert idle['dingo_context_ir_queued']==0
 assert idle['dingo_context_ir_inflight']==0
 assert idle['dingo_context_ir_available_execution_slots']>0
 gate.clear()
 created=await (await client.post('/v1/context-ir',data=form())).json()
 for _ in range(50):
  active=await values()
  if active['dingo_context_ir_inflight']==1:break
  await asyncio.sleep(.05)
 assert active['dingo_context_ir_inflight']==1
 assert active['dingo_context_ir_available_execution_slots']==idle['dingo_context_ir_available_execution_slots']-1
 gate.set();await wait_terminal(client,created['id'])


async def _build_multi_worker_stack(make_gateway_config, tmp_path):
 cfg = make_gateway_config()
 backend = BackendConfig(
     transport="worker",
     worker_pool="compiler",
     backend_target="dyn://test.compiler.compile",
     storage_id="shared",
 )
 cfg = replace(
     cfg,
     context_ir=ContextIRConfig(
         enabled=True,
         backends={"h3": backend},
         model_bindings={"public-fl": "h3"},
         sweeper_interval_s=0.1,
     ),
 )
 root = cfg.artifact_store.root / "_context_ir" / cfg.deployment_id
 workers = {}
 gates = {}

 def make_worker(instance_id, domain, lock_dir, *, engine_idle=None):
  gate = asyncio.Event()
  gate.set()
  gates[instance_id] = gate

  class Handler:
   async def execute(self, request, attempt_root, cancelled):
    await gate.wait()
    return {
        "result": {
            "content": {"prompt": f"compiled-by-{instance_id}"},
            "warnings": [],
        },
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "complete": True,
        },
    }

  mgr = create_task_manager(
      Handler(),
      root,
      deployment_id=cfg.deployment_id,
      pool_id="compiler",
      instance_id=str(instance_id),
      capacity_domain=domain,
      storage_id="shared",
      lock_dir=lock_dir,
      engine_idle=engine_idle,
  )
  workers[int(instance_id)] = mgr
  return mgr, gate

 state = {"fail_discovery": False}

 class MultiClient:
  def instance_ids(self):
   if state["fail_discovery"]:
    raise RuntimeError("discovery unavailable")
   return sorted(workers)

  async def direct(self, payload, instance_id, context):
   mgr = workers.get(int(instance_id))
   if mgr is None:
    raise ConnectionError(f"worker {instance_id} gone")
   return mgr.generate(payload)

 async def capacity(required):
  pass

 video = SimpleNamespace(
     config=cfg,
     dispatcher=SimpleNamespace(
         draining=False,
         context_factory=lambda *a: SimpleNamespace(stop_generating=lambda: None),
     ),
     resolve_pool=cfg.pool_for_model,
     adapters={cfg.pools[0].pool_id: MiniMaxH3VideoAdapter(cfg.pools[0])},
     ensure_submission_capacity=capacity,
     context_ir_clients={"h3": MultiClient()},
 )
 service = ContextIRService(video, client=FakeEtcd())
 app = web.Application(middlewares=[error_middleware])
 app[KEY] = service
 register(app)
 client = TestClient(TestServer(app))
 await client.start_server()
 return cfg, service, client, workers, gates, state, make_worker


async def test_two_context_ir_replicas_share_backend_and_double_slots(
    make_gateway_config, tmp_path
):
 from prometheus_client.parser import text_string_to_metric_families

 _cfg, service, client, workers, gates, _state, make_worker = (
     await _build_multi_worker_stack(make_gateway_config, tmp_path)
 )
 m1, g1 = make_worker(1, "pod-1111", tmp_path / "lock-1")
 m2, g2 = make_worker(2, "pod-2222", tmp_path / "lock-2")
 await m1.start()
 await m2.start()
 await service.start()
 try:
  service.dispatcher.worker.refresh_interval_s = 0.05
  service.dispatcher.worker.poll_interval_s = 0.05
  await service.dispatcher.worker.refresh()
  samples = {
      s.name: s.value
      for f in text_string_to_metric_families("\n".join(await service.metrics()))
      for s in f.samples
  }
  assert samples["dingo_context_ir_available_execution_slots"] == 32

  g1.clear()
  g2.clear()
  t1 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  t2 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  for _ in range(60):
   if len(m1.jobs) == 1 and len(m2.jobs) == 1:
    break
   await asyncio.sleep(0.05)
  assert len(m1.jobs) == 1 and len(m2.jobs) == 1
  g1.set()
  g2.set()
  r1 = await wait_terminal(client, t1)
  r2 = await wait_terminal(client, t2)
  assert r1["status"] == "completed" and r2["status"] == "completed"
  assert {r1["content"]["prompt"], r2["content"]["prompt"]} == {
      "compiled-by-1",
      "compiled-by-2",
  }
 finally:
  g1.set()
  g2.set()
  await m1.shutdown(2)
  await m2.shutdown(2)
  await service.stop()
  await client.close()


async def test_lost_worker_pod_settles_task_and_releases_slot_after_grace(
    make_gateway_config, tmp_path
):
 cfg, service, client, workers, gates, _state, make_worker = (
     await _build_multi_worker_stack(make_gateway_config, tmp_path)
 )
 m1, g1 = make_worker(1, "pod-aaaa", tmp_path / "lock-a")
 await m1.start()
 await service.start()
 m2 = None
 try:
  service.dispatcher.worker.refresh_interval_s = 0.05
  service.dispatcher.worker.poll_interval_s = 0.05
  service.dispatcher.worker.worker_loss_grace_s = 0.15
  g1.clear()
  t1 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  for _ in range(60):
   if m1.jobs:
    break
   await asyncio.sleep(0.05)
  assert m1.jobs

  # Simulate Pod A disappearing and replacement Pod B starting with a new POD_UID.
  workers.pop(1)
  m2, g2 = make_worker(2, "pod-bbbb", tmp_path / "lock-b")
  await m2.start()

  result = await wait_terminal(client, t1)
  assert result["status"] == "failed"
  assert result["error"]["code"] == "context_ir_worker_lost"
  slots, _ = await service.store.client.range_all(
      f"/dingo/task-runtime/v2/{cfg.deployment_id}/slots/", prefix=True
  )
  active, _ = await service.store.client.range_all(
      f"/dingo/task-runtime/v2/{cfg.deployment_id}/active/", prefix=True
  )
  assert not slots and not active

  # Replacement Pod B serves subsequent requests cleanly.
  t2 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  r2 = await wait_terminal(client, t2)
  assert r2["status"] == "completed"
  assert r2["content"]["prompt"] == "compiled-by-2"
 finally:
  g1.set()
  await m1.shutdown(2)
  if m2 is not None:
   await m2.shutdown(2)
  await service.stop()
  await client.close()


async def test_same_pod_restart_uses_domain_recovery_instead_of_worker_lost(
    make_gateway_config, tmp_path
):
 _cfg, service, client, workers, gates, _state, make_worker = (
     await _build_multi_worker_stack(make_gateway_config, tmp_path)
 )
 m1, g1 = make_worker(1, "pod-same", tmp_path / "lock-same")
 await m1.start()
 await service.start()
 m2 = None
 try:
  service.dispatcher.worker.refresh_interval_s = 0.05
  service.dispatcher.worker.poll_interval_s = 0.05
  service.dispatcher.worker.worker_loss_grace_s = 0.15
  g1.clear()
  t1 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  for _ in range(60):
   if m1.jobs:
    break
   await asyncio.sleep(0.05)
  assert m1.jobs

  # Simulate contextir crash inside the SAME Pod: lock released, new instance_id
  # starts with the SAME capacity_domain while local Qwen is still busy.
  workers.pop(1)
  await m1.recovery.close()
  qwen_idle = asyncio.Event()

  async def idle_proof():
   return qwen_idle.is_set()

  m2, _g2 = make_worker(
      2, "pod-same", tmp_path / "lock-same", engine_idle=idle_proof
  )
  await m2.start()
  assert m2.recovering and not m2.accepting

  # Wait longer than worker_loss_grace_s: Gateway must NOT settle as worker_lost.
  await asyncio.sleep(0.35)
  mid = await (await client.get("/v1/context-ir/" + t1)).json()
  assert mid["status"] == "in_progress"

  # Once local Qwen proves idle, same-Pod recovery publishes execution_unknown.
  qwen_idle.set()
  await asyncio.wait_for(m2.recovery_task, 5)
  result = await wait_terminal(client, t1)
  assert result["status"] == "failed"
  assert result["error"]["code"] == "context_ir_execution_unknown"
 finally:
  g1.set()
  for task in list(m1.executions.records.values()):
   task.execution.cancel()
  await asyncio.sleep(0)
  if m2 is not None:
   await m2.shutdown(2)
  await service.stop()
  await client.close()


async def test_discovery_outage_does_not_falsely_settle_inflight_task(
    make_gateway_config, tmp_path
):
 _cfg, service, client, workers, gates, state, make_worker = (
     await _build_multi_worker_stack(make_gateway_config, tmp_path)
 )
 m1, g1 = make_worker(1, "pod-healthy", tmp_path / "lock-h")
 await m1.start()
 await service.start()
 try:
  service.dispatcher.worker.refresh_interval_s = 0.05
  service.dispatcher.worker.poll_interval_s = 0.05
  service.dispatcher.worker.worker_loss_grace_s = 0.15
  g1.clear()
  t1 = (await (await client.post("/v1/context-ir", data=form())).json())["id"]
  for _ in range(60):
   if m1.jobs:
    break
   await asyncio.sleep(0.05)
  assert m1.jobs

  # Simulate discovery outage longer than worker_loss_grace_s.
  state["fail_discovery"] = True
  await asyncio.sleep(0.35)
  mid = await (await client.get("/v1/context-ir/" + t1)).json()
  assert mid["status"] == "in_progress"

  # Restore discovery and finish execution.
  state["fail_discovery"] = False
  g1.set()
  result = await wait_terminal(client, t1)
  assert result["status"] == "completed"
 finally:
  g1.set()
  await m1.shutdown(2)
  await service.stop()
  await client.close()


async def test_hanging_replica_probe_does_not_drop_healthy_replica_slots(
    make_gateway_config, tmp_path
):
 from prometheus_client.parser import text_string_to_metric_families

 _cfg, service, client, workers, _gates, _state, make_worker = (
     await _build_multi_worker_stack(make_gateway_config, tmp_path)
 )
 m1, g1 = make_worker(1, "pod-dead-hang", tmp_path / "lock-hang")
 m2, g2 = make_worker(2, "pod-healthy-peer", tmp_path / "lock-peer")
 await m1.start()
 await m2.start()
 await service.start()
 try:
  coord = service.dispatcher.worker
  coord.capability_probe_timeout_s = 0.25
  await coord.refresh()

  # Simulate instance 1 hanging on RPC while still listed in discovery.
  orig_direct = service.video.context_ir_clients["h3"].direct

  async def hanging_direct(payload, instance_id, context):
   if int(instance_id) == 1:
    await asyncio.sleep(5)
   return await orig_direct(payload, instance_id, context)

  service.video.context_ir_clients["h3"].direct = hanging_direct

  refresh_task = asyncio.create_task(coord.refresh())
  await asyncio.sleep(0.05)
  # Mid-refresh, metrics must still report healthy slots (no transient drop to 0).
  mid_samples = {
      s.name: s.value
      for f in text_string_to_metric_families("\n".join(await service.metrics()))
      for s in f.samples
  }
  assert mid_samples["dingo_context_ir_available_execution_slots"] >= 16

  await refresh_task
  after_samples = {
      s.name: s.value
      for f in text_string_to_metric_families("\n".join(await service.metrics()))
      for s in f.samples
  }
  assert after_samples["dingo_context_ir_available_execution_slots"] == 16
 finally:
  g1.set()
  g2.set()
  await m1.shutdown(2)
  await m2.shutdown(2)
  await service.stop()
  await client.close()
