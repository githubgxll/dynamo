<!-- # SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# SGLang

See [docs/backends/sglang/](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/sglang/overview.md) for documentation.

## Restore routing lanes on worker startup

SGLang workers accept `--model-taints` (environment: `DYN_MODEL_TAINTS`). The
value is a JSON array of routing taints, a JSON object mapping exact Pod names
to arrays, or `@/path/to/taints.json`. CLI takes precedence over the environment.
Workers validate this configuration before creating the engine and include the
resolved taints in their first model registration. No post-readiness POST is
needed to restore the configured lane after a restart or Pod recreation.

For a workload whose replicas all serve one lane, set:

```bash
--model-taints '["lane/GL"]'
```

For three lanes in one StatefulSet, persist the assignments in a ConfigMap.
Replace the names below with the actual StatefulSet Pod names:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: pool-model-taints
data:
  prefill.json: |
    {
      "pool-prefill-0": ["lane/S"],
      "pool-prefill-1": ["lane/GL"],
      "pool-prefill-2": ["lane/BL"]
    }
  decode.json: |
    ["lane/S", "lane/GL", "lane/BL"]
```

Add the following fields to the **existing** prefill Pod template, retaining
its resource, scheduling, storage and other environment settings:

```yaml
spec:
  containers:
    - name: worker  # Use the existing worker container name.
      env:
        - name: POD_NAME
          valueFrom:
            fieldRef:
              fieldPath: metadata.name
        - name: DYN_MODEL_TAINTS
          value: "@/etc/dingo/model-taints/prefill.json"
      volumeMounts:
        - name: model-taints
          mountPath: /etc/dingo/model-taints
          readOnly: true
  volumes:
    - name: model-taints
      configMap:
        name: pool-model-taints
```

Shared decode workers use the same mount and set `DYN_MODEL_TAINTS` to
`@/etc/dingo/model-taints/decode.json`, advertising all three lane taints.
Nexus still sends `nvext.routing_constraints.required_taints` to the shared
Router; for example, `["lane/S"]` selects the short lane. These are model
routing taints, separate from Kubernetes node taints and Pod labels. Requests
without required taints can still reach any otherwise eligible worker.

A per-Pod map requires `POD_NAME` and a matching entry; missing files, missing
assignments, malformed values and the reserved `dynamo.topology/` prefix fail
startup. Add assignments before scaling out. An explicit `[]` registers no
caller-managed taints; omitting the setting preserves existing behavior.

Without the etcd mode below, this remains startup-only configuration:
`POST /engine/update/model_taints` updates runtime taints without persisting
them, and a ConfigMap edit alone does not move a running worker.

## Automatic lane changes and persistent POST updates

SGLang prefill, decode and aggregated LLM workers can opt into durable taints
with `DYN_MODEL_TAINTS_ETCD=true`. No ConfigMap is needed. Reuse the existing
`ETCD_ENDPOINTS` and Dynamo namespace; add these environment fields to the
existing worker container:

```yaml
env:
  - name: DYN_MODEL_TAINTS_ETCD
    value: "true"
  - name: POD_NAME
    valueFrom:
      fieldRef:
        fieldPath: metadata.name
  - name: POD_NAMESPACE
    valueFrom:
      fieldRef:
        fieldPath: metadata.namespace
  - name: POD_UID
    valueFrom:
      fieldRef:
        fieldPath: metadata.uid
```

The Pod's service account needs `get` permission on its own Pod, for example
through a namespaced Role with `resources: [pods]`, `verbs: [get]` and a
RoleBinding to that service account. This does not require ConfigMap write
permission. Keep existing scheduling, resources and mounts.

Behavior:

- Every five seconds, check this Pod's `lane` label. A value change, such as
  `lane=S` to `lane=GL`, replaces only `lane/` taints, preserves other business
  taints, persists the result in etcd and updates the running registration.
  Removing the label removes lane taints. In-flight inference is not restarted.
- The existing `POST /engine/update/model_taints` body is unchanged. It persists
  the caller-managed taint list before updating runtime state. A successful
  response additionally contains `"persisted": true`.
- If etcd cannot save the change, POST fails rather than reporting a successful
  volatile update. If publication fails after saving, POST fails and the
  background reconciliation retries applying the saved state.
- On first use, seed from `--model-taints` / `DYN_MODEL_TAINTS` if configured,
  otherwise from an empty list; an existing lane label supplies the initial
  lane. Shared decode workers should seed all required lane taints.
- On recreation, restore the latest etcd value before registration. Old startup
  files or template labels cannot overwrite it. Subsequent label value changes
  are processed normally. An unchanged label is not a new instruction and does
  not undo a more recent POST; POST does not edit the Pod label.

For a combined three-replica StatefulSet, an inline `DYN_MODEL_TAINTS` Pod-to-list
JSON map can provide initial S/GL/BL assignments without any ConfigMap. It is
used only when etcd has no saved record. Decode can seed with
`DYN_MODEL_TAINTS='["lane/S","lane/GL","lane/BL"]'`.

Set `DYN_MODEL_TAINTS_LANE_LABEL` to use another label key, or to an empty string
to disable label following while retaining persistent POST. All selected lanes
must also be supported by the shared decode worker.

State is stored under
`/dingo/model-taints/v1/<Dynamo namespace>/<Kubernetes namespace>/<Pod name>`
with revision-based transactions and no worker lease. Stable Pod names are
required to inherit state after recreation, as with StatefulSets; a Deployment
Pod with a new random name does not inherit another Pod's record. Saved records
remain until explicitly removed; keep the auxiliary observed-label fields.

This uses etcd's [v3 JSON gateway](https://etcd.io/docs/v3.5/dev-guide/api_grpc_gateway/),
which must be enabled and reachable. The client uses the existing
`ETCD_AUTH_USERNAME` / `ETCD_AUTH_PASSWORD` and PEM-valued `ETCD_AUTH_CA`,
`ETCD_AUTH_CLIENT_CERT`, `ETCD_AUTH_CLIENT_KEY` settings when configured. The
gateway does not support authorization solely by a TLS Common Name. Etcd access
must permit the taint key prefix above, in addition to discovery keys.

## KVCR-owned inventory

KVCR inventory publication is opt-in for the in-process `python -m dynamo.sglang`
HiCacheStorage and direct linker paths. It requires a matching SGLang backend that
reports the `kvcr_inventory` capability and engine-lifetime cache-owner metadata.

For HiCacheStorage, configure the KVCR backend with
`"publish_inventory": true`, remote hints enabled, and an explicit reachable
`control_advertise_host`.

For the experimental direct linker, use TP1 and configure the worker with:

```bash
--tp-size 1 \
--enable-unified-cache-external-linker \
--unified-cache-external-linker-backend kvcr \
--hicache-storage-backend-extra-config '{"publish_inventory": true, "kvcr_service_socket_path": null, "advertise_host": "192.0.2.10"}'
```

Replace `192.0.2.10` with a non-loopback address reachable by peers. Set distinct
control and NIXL ports for colocated workers. Do not use HiCacheStorage options
such as `control_advertise_host` in the linker configuration. See the
[experimental linker quick start](https://github.com/ai-dynamo/kvcr/pull/129) for
a complete example.

For either path, enable KV events with a ZMQ publisher and `"format": "dynamo"`.
Start a state-agent host in the workers' namespace before starting the workers:

```bash
DYN_NAMESPACE=<worker-namespace> python -m dynamo.kv_state_agent
```

The worker reads the raw-event endpoint, incarnation-specific topic, cache owner,
and peer-control endpoint from SGLang startup metadata. It attaches before model
registration and uses `state_agent_v2` instead of the legacy event publisher.
The router can then distinguish framework GPU/HiCache-host residency from actual
KVCR-owned DRAM residency, even though both host caches use CPU memory.

Upgrade the Dynamo frontend, worker, and state-agent host together when enabling
this mode. Existing deployments without the capability keep the legacy path;
vLLM attachment descriptors without an ingress protocol keep their existing
default. The new attachment requires a single-host LLM engine, PP=1, and one
tokenizer worker; the direct linker additionally requires TP1 and DP1. Incomplete
source metadata is rejected at startup.

This is a live process-local inventory, not durable recovery: detaching the
engine clears its KVCR owner, and a detected raw-event sequence gap withdraws
readiness until the worker is restarted. Router hints remain advisory; storage
lookup and completed delivery still determine usable pages.
