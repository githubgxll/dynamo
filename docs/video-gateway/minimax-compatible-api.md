<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MiniMax-H3 V2 兼容视频 API 参考与官方差异说明

本文面向接口调用方与上层平台接入开发人员，说明 Dingo Video Gateway 提供的 **`/v2/*` MiniMax-H3 兼容视频接口** 的完整请求/响应契约、输入方式、错误处理，以及 **我方实现与 MiniMax-H3 官方 V2 API 的逐项差异**。

- 本接口层作为 Video Gateway 的协议外观（Protocol Facade），在 **100% 兼容现有 `/v1/videos*` 与 `/v1/context-ir*` 接口** 的基础上通过配置 `minimax_api.enabled: true` 启用。
- 后端继续复用现有 `vLLM-Omni` Worker（FL2VA、Ref2VA、IC/SR）、ContextIR Compiler Worker（`open-h3-ir`）、etcd 任务存储、排队调度、两阶段超分流水线与监控指标。
- 同一部署如需同时兼容历史 MiniMax V1 调用方，可开启 `minimax_api.v1_compat_enabled: true`（见[第 5 节](#5-附旧版-minimax-v1-兼容接口速查)）。

---

## 1. 与 MiniMax-H3 官方 API 的差异对照

> 这里的“一致”指协议路径、主要字段语义和任务流转模型一致；**不代表任意直连官方云服务的客户端仅替换 `base_url` 即可无修改运行**。对接前请逐项核对下表。

### 1.1 一致与对齐的部分

| 范围 | 一致之处 |
|---|---|
| 核心资源路径 | `POST /v2/video_generation`、`POST /v2/video_regeneration`、`POST /v2/h3_context_ir`、`GET /v2/query/video_generation/{task_id}`（兼容 `?task_id=`）、`GET /v2/query/video_generation`（列表）、`DELETE /v2/video_generation/{task_id}` |
| 多模态 `content[]` 结构 | 使用统一的 `content` 数组表达 `text`、`image_url`、`video_url`、`audio_url` 及 `role`（`first_frame`、`last_frame`、`reference_image`、`reference_video`、`reference_audio`） |
| 单模型自动路由与互斥规则 | 统一传入公开模型名（如 `MiniMax-H3`），Gateway 根据 `content[].role` 自动分流到后端 FL2VA 或 Ref2VA 池；首尾帧与参考素材混用直接返回 `400` |
| 核心生成参数 | `duration`（4–15 秒整数）、`resolution`（`768P` / `2K`）、`ratio`（6 种命名比例 + `adaptive`）、`generate_audio`（默认 `true`）、`aigc_watermark`（默认 `false`） |
| 重生成 `source_task_id` | 支持凭已完成 768P 任务的 `source_task_id` 提交 2K 重生成，且支持 `generate_audio: false` 与 `aigc_watermark: true` |
| ContextIR 提示词编译 | 支持 `POST /v2/h3_context_ir` 创建编译任务，复用统一查询端点返回 `task_type: "h3_context_ir"` 与 `task.content.prompt` |
| 任务状态枚举 | `queued`、`running`、`succeeded`、`failed`、`cancelled` |
| 响应外壳 | 统一返回 `base_resp: {status_code, status_msg}`；单查返回 `task` 对象，视频成功态提供 `task.content.url`，ContextIR 成功态提供 `task.content.prompt` |
| 参考音频格式 | 同时支持 `WAV` 与 `MP3`（Gateway 自动将 MP3 转为 PCM WAV 给后端 Worker） |

### 1.2 核心差异、限制与我方扩展

| 维度 | MiniMax-H3 官方 V2 API | Dingo Video Gateway 当前实现 | 对接建议 |
|---|---|---|---|
| **1. 输入媒体来源** | 支持公网 `https://` URL、`data:...;base64,...`、`mm_file://{file_id}`（配合 `POST /v1/files/upload`） | 一期支持 **`data:<mime>;base64,...`** 与 **`multipart/form-data`**（支持两种写法）；默认**关闭** `http(s)://` 外链拉取；已识别 `mm_file://{file_id}` 语法，但未对接对象存储时返回 `400 unsupported_media_source` | 小图可直接用 Base64；大视频/多参考优先用 Multipart；二期对接外部对象存储后开放 `mm_file://{file_id}` |
| **2. 成片 `task.content.url`** | 返回公网可直接下载的 CDN 绝对 URL | Gateway 部署在集群内网，**默认返回相对路径** `"/v2/video_generation/{task_id}/content"`，绝不根据 `Host` 请求头猜测外部域名；仅在显式配置 `minimax_api.public_base_url` 时才拼成绝对 URL | 上层平台用内网 Gateway 基址拼接 `content.url` 拉取 MP4 转存外部对象存储，再将对客的 OSS/CDN 链接回填到 `task.content.url` |
| **3. `task_id` 形态** | 纯数字字符串（如 `"424010985738631"`） | 沿用 Gateway 字符串 ID（视频任务 `video-<ULID>`、ContextIR 任务 `context-ir-<ULID>`） | 客户端必须按不透明字符串处理，切勿强转 `int64` |
| **4. `DELETE` 取消语义** | 允许取消排队中或部分进行中的任务 | 视频任务仅允许取消仍在 **排队中（`queued`）** 的任务（返回 `200`，`status: "cancelled"`），执行中返回 **`409 video_not_cancellable`**；ContextIR 任务允许取消非终态任务；终态任务调用 `DELETE` 会立即清理制品（返回 `200`，`status: "deleted"`） | 执行中视频任务不可中断，调用方需正确处理 `409` |
| **5. 制品保留期与过期态** | 任务与成片通常保留 7 天 | 按 Gateway `lifecycle` / `context_ir` 配置保留；过期后查询返回 `status: "failed"` 且 `error.code` 为 `"video_expired"` / `"context_ir_expired"`，视频下载返回 `410` | 上层平台应在任务 `succeeded` 后及时拉取并转存对象存储 |
| **6. 错误响应与 HTTP 状态码** | 部分业务错误可能以 HTTP 200 + 非零 `base_resp.status_code` 返回 | 保持语义化 **HTTP 状态码**（400/404/409/410/413/415/429/503），同时在 JSON 体中返回 `base_resp` 与 `error: {code, message, param}` | 建议同时检查 HTTP 状态码与 `base_resp.status_code == 0` |
| **7. ContextIR 底层编译器** | 官方闭源 ContextIR 服务 | 底层使用部署在集群内的 `open-h3-ir` Compiler Worker（由 `context_ir.enabled: true` 控制）；V2 契约对齐官方，但生成提示词风格和细粒度行为不等价于官方闭源服务 | Ref2VA 编译不强行写死细分 role，保留 `intent_resolution` 推断能力 |
| **8. `aigc_watermark` 水印实现** | 官方云端统一角标与隐式标识 | 当 `minimax_api.watermark.enabled: true` 时生效：Gateway 发布阶段叠加**显式角标**（默认内置与 H3-Image 同款的 `532×205` 透明底中文 `"AI生成"` PNG，按最短边等比缩放，无需中文字体，亦可通过 `image_path` 替换为自定义 PNG）；**MP4 隐式元数据（GB 45438-2025 / TC260-PG-20253A 7 字段，含动态 `ProduceID=task_id` 与 `ReservedCode1=model`）默认关闭**，通过 `embed_metadata: true` 显式开启；两阶段 `768P → 1080P/2K` 仅在最终超分成片上烧录一次，与 `generate_audio: false` 单次重编码完成 | 开启水印时建议视频池 `finalization_timeout_s >= 120`；未开启配置时传 `aigc_watermark: true` 返回 `400 unsupported_parameter` |
| **9. 暂不支持或按环境启用的官方能力** | 提供 `POST /v1/files/upload`、`callback_url`、图片 `HEIC`/`HEIF`、平台 Bearer Key 鉴权与租户隔离 | - `callback_url` 默认返回 `400 unsupported_parameter`（可配 `ignore_unsupported_flags: true` 忽略）<br>- 图片支持 `JPEG`/`PNG`/`WebP`，并已对齐 H3-Image 的 `libheif.so.1`（`libheif1` + `libheif-plugin-libde265`）运行时动态加载解码 `HEIC`/`HEIF` 自动转 JPEG-95（未装 `libheif1` 的旧镜像优雅返回 `415`）<br>- `mm_file://{file_id}` 需对接外部对象存储后启用<br>- Gateway 本身不做最终用户鉴权与租户隔离 | 鉴权与多租户由上层网关负责；轮询替代回调；新镜像按 `vllm_runtime.Dockerfile` 带上 `libheif1` + `libheif-plugin-libde265` 即可原生接收 HEIC/HEIF |
| **10. 我方新增增强能力** | 官方未提供或受限 | - **Multipart 直传**（视频生成、重生成、ContextIR 均支持，避免 Base64 33% 膨胀）<br>- 分辨率额外支持 **`1080P`**（生成与重生成均支持）<br>- `/v2/video_regeneration` 除 `source_task_id` 外还支持**直接上传 `base_video`**（Multipart / Base64）<br>- `/v2/h3_context_ir` 支持透传可选 `creativity`、`dialogue`、`silent`、`context_ir_seed`<br>- 支持 `Idempotency-Key` 幂等提交与 409 冲突检测、可选 `seed` 参数<br>- 下载端点支持 `HEAD`、`Range`（206）、`ETag`/`If-None-Match`（304）；列表支持 `task_type` 过滤<br>- 同一任务可直接调用 `GET /v1/videos/{task_id}/diagnostics` 或 `GET /v1/context-ir/{task_id}/diagnostics` 排障 | 按业务需要选用 |

---

## 2. V2 接口总览

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/v2/video_generation` | 异步提交视频生成（T2V / FL2VA 首尾帧 / Ref2VA 多模态参考），支持 `aigc_watermark` |
| `POST` | `/v2/video_regeneration` | 异步提交视频重生成（`source_task_id` 或直传 `base_video`，输出 `1080P` / `2K`），支持 `aigc_watermark` |
| `POST` | `/v2/h3_context_ir` | 异步提交 H3 ContextIR 提示词编译任务（T2V / FL2VA / Ref2VA，支持 JSON Base64 与 Multipart） |
| `GET` | `/v2/query/video_generation/{task_id}` | 统一查询单个视频或 ContextIR 任务状态与结果（兼容 `?task_id={task_id}`） |
| `GET` | `/v2/query/video_generation` | 分页查询任务列表（`page_num`、`page_size`、`status`、`model`、`task_type`） |
| `DELETE` | `/v2/video_generation/{task_id}` | 取消或清理视频/ContextIR 任务 |
| `GET` / `HEAD` | `/v2/video_generation/{task_id}/content` | 流式下载成片 MP4（支持 Range、ETag） |

> 运维与诊断接口复用现有 Gateway 路径：`/live`、`/ready`、`/health`、`/metrics`、`GET /v1/models`、`GET /v1/videos/{task_id}/diagnostics`。

---

## 3. V2 接口详细说明

### 3.1 通用请求头：幂等提交

提交接口（`/v2/video_generation`、`/v2/video_regeneration`）均支持可选的 `Idempotency-Key` 请求头（长度 1–256 字节）：

- 相同 `Idempotency-Key` + 相同规范化请求与素材内容（按字节 SHA-256 校验）：直接返回原 `task_id`（HTTP 200），不重复创建任务；
- 相同 `Idempotency-Key` + 不同请求参数或素材：返回 **`409 idempotency_conflict`**。

---

### 3.2 `POST /v2/video_generation`（创建视频生成任务）

支持两种 `Content-Type`：
1. **`application/json`**：标准 MiniMax V2 JSON，媒体使用 `data:<mime>;base64,...`（Data URI）。
2. **`multipart/form-data`**（适合大视频与多素材，零 Base64 膨胀），支持两种写法：
   - **写法 A（JSON 元数据 + `file://` 文件引用，推荐）**：文本 part 名为 `payload`（或 `metadata`），放标准 V2 JSON，其中 `url` 写成 `file://<part_name>` 指向同请求的文件 part；
   - **写法 B（扁平表单 + 角色文件 part）**：普通文本字段 `model`/`prompt`/`duration`/`resolution`/`ratio`/`generate_audio`/`seed`，文件 part 按角色命名（`first_frame`、`last_frame`、`reference_image`、`reference_video`、`reference_audio`）。

#### 顶层请求参数（JSON）

| 参数 | 类型 | 必填 | 默认值 | 说明与约束 |
|---|---|---|---|---|
| `model` | `string` | 是 | 无 | 已在 `minimax_api.models` 中配置的模型名，例如 `"MiniMax-H3"` |
| `content` | `array[object]` | 是 | 无 | 多模态输入数组，必须包含恰好 1 条非空 `type: "text"` |
| `duration` | `integer` | 是* | 无（可配默认） | 目标时长（秒），整数 `4`–`15`。未配置 `defaults.v2_duration` 时必填 |
| `resolution` | `string` | 是* | 无（可配默认） | 区分大小写：`768P`、`1080P`、`2K`。未配置 `defaults.v2_resolution` 时必填 |
| `ratio` | `string` | 条件必填 | FL2VA 有关键帧时可自适应 | `21:9`、`16:9`、`4:3`、`1:1`、`3:4`、`9:16`、`adaptive`。纯文生视频与 Ref2VA 必须传具体比例（禁止 `adaptive`） |
| `generate_audio` | `boolean` | 否 | `true` | 是否输出原生立体声音轨；`false` 时输出无声 MP4 |
| `seed` | `integer` | 否 | 不设置 | 我方扩展：无符号 32 位整数（`0`–`4294967295`） |
| `callback_url` | `string` | 否 | — | 暂不支持，非空时返回 `400 unsupported_parameter` |
| `aigc_watermark` | `boolean` | 否 | `false` | `true` 时在最终成片叠加显式角标（默认右下角内置中文 `"AI生成"` PNG，可自定义 `image_path`）并写入 MP4 `AIGC` 元数据；需开启 `minimax_api.watermark.enabled: true`，否则返回 `400 unsupported_parameter` |

#### `content[]` 元素与自动路由规则

| `type` | 内容字段 | 允许的 `role` | 路由行为 |
|---|---|---|---|
| `text` | `text`（非空 UTF-8，≤ 32 KiB） | 无 | 必填，且恰好 1 条 |
| `image_url` | `image_url.url`（或 `file_id`） | `first_frame`、`last_frame`、`reference_image`（单图省略默认 `first_frame`） | `first_frame` / `last_frame` 路由至 **FL2VA 池**（自动组装 `frame_indices`）；`reference_image` 路由至 **Ref2VA 池** |
| `video_url` | `video_url.url`（或 `file_id`） | `reference_video`（默认） | 路由至 **Ref2VA 池** |
| `audio_url` | `audio_url.url`（或 `file_id`） | `reference_audio`（默认） | 路由至 **Ref2VA 池**（MP3 自动转 PCM WAV） |

互斥与数量约束：
- **首尾帧（`first_frame`/`last_frame`）与参考素材（`reference_*`）严禁混用**，否则返回 `400 conflicting_media_roles`；
- `first_frame`、`last_frame` 各最多 1 张；
- Ref2VA 至少需 1 张图片或 1 个视频（**音频不可单独使用**），最多 9 张图、3 个视频、3 个音频，合计最多 12 个文件；参考视频总时长 ≤ 15 秒，参考音频总时长 ≤ 15 秒。

#### 媒体规格限制

| 类型 | 格式/编码 | 单文件上限 | 其他约束 |
|---|---|---:|---|
| 图片 | JPEG、PNG、WebP；HEIC/HEIF（部署含 `libheif1` + `libheif-plugin-libde265` 时自动转高质量 JPEG） | 30 MiB | 宽高 256–5760 px，宽高比 0.4–2.5 |
| 视频 | MP4/MOV（H.264 / H.265；含音轨须 AAC） | 50 MiB | 2–15 秒，23.976–60 FPS，宽高 256–5760 px |
| 音频 | WAV（PCM）或 MP3（Gateway 自动转 PCM WAV） | 15 MiB | 2–15 秒 |

#### 分辨率与比例输出尺寸对照表

| `ratio` | `768P` | `1080P` | `2K` |
|---|---|---|---|
| `16:9` | `1344×768` | `1920×1080` | `2560×1440` |
| `21:9` | `1536×672` | `2208×936` | `2944×1248` |
| `4:3` | `1024×768` | `1440×1080` | `1920×1440` |
| `1:1` | `768×768` | `1080×1080` | `1440×1440` |
| `3:4` | `768×1024` | `1080×1440` | `1440×1920` |
| `9:16` | `768×1344` | `1080×1920` | `1440×2560` |

> FL2VA 携带首/尾帧且省略 `ratio` 或传入 `ratio: "adaptive"` 时，按首帧（仅尾帧时按尾帧）实际比例自动计算画布。

#### 调用示例

**示例 1：纯文生视频（JSON）**
```bash
curl -sS -X POST "$GATEWAY_URL/v2/video_generation" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: v2-t2v-001' \
  -d '{
    "model": "MiniMax-H3",
    "content": [
      {"type": "text", "text": "A red ceramic cup resting on a wooden table in morning sunlight, slow camera push-in."}
    ],
    "duration": 5,
    "resolution": "768P",
    "ratio": "16:9",
    "generate_audio": true
  }'
```

**示例 2：首尾双帧（Multipart 写法 A：`payload` + `file://`，推荐）**
```bash
curl -sS -X POST "$GATEWAY_URL/v2/video_generation" \
  -F 'payload={"model":"MiniMax-H3","content":[{"type":"text","text":"Smooth cinematic transition between the two scenes"},{"type":"image_url","image_url":{"url":"file://f0"},"role":"first_frame"},{"type":"image_url","image_url":{"url":"file://f1"},"role":"last_frame"}],"duration":5,"resolution":"768P","ratio":"adaptive"}' \
  -F 'f0=@/path/to/first.png;type=image/png' \
  -F 'f1=@/path/to/last.png;type=image/png'
```

**示例 3：多模态参考 Ref2VA（Multipart 写法 B：扁平表单 + MP3 自动转 WAV）**
```bash
curl -sS -X POST "$GATEWAY_URL/v2/video_generation" \
  -F 'model=MiniMax-H3' \
  -F 'prompt=Keep the character appearance and ambient voice tone' \
  -F 'duration=5' \
  -F 'resolution=768P' \
  -F 'ratio=16:9' \
  -F 'reference_image=@/path/to/ref.png;type=image/png' \
  -F 'reference_audio=@/path/to/voice.mp3;type=audio/mpeg'
```

#### 创建成功响应（HTTP 200）
响应头附带 `Location: /v2/query/video_generation/{task_id}`：
```json
{
  "task_id": "video-01M9SQGZDQ6V884Q3WQ8KNWX56",
  "base_resp": {
    "status_code": 0,
    "status_msg": "success"
  }
}
```

---

### 3.3 `POST /v2/video_regeneration`（创建视频重生成任务）

将一条符合 H3 768P 规范的视频升级至 `1080P` 或 `2K`（后端由 IC / SR Worker 执行）。支持两种互斥的源视频输入方式：

#### 模式 A：通过 `source_task_id` 复用本地 768P 成片（对齐官方 V2，零重复上传）
- Gateway 从本地存储读取该已完成任务的 MP4，自动继承原任务的 `prompt` 作为 IC caption；
- `generate_audio` 省略时自动继承源任务的音频配置；显式传 `false` 时，Gateway 在发布阶段无损剥离音轨输出静音成片。

```bash
curl -sS -X POST "$GATEWAY_URL/v2/video_regeneration" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MiniMax-H3",
    "source_task_id": "video-01M9SQGZDQ6V884Q3WQ8KNWX56",
    "resolution": "2K",
    "generate_audio": false
  }'
```

#### 模式 B：直接上传源视频（我方扩展，支持 Multipart 与 JSON Base64）
- **Multipart 扁平表单**：
  ```bash
  curl -sS -X POST "$GATEWAY_URL/v2/video_regeneration" \
    -F 'model=MiniMax-H3' \
    -F 'resolution=1080P' \
    -F 'base_video=@/path/to/source-768p.mp4;type=video/mp4'
  ```
- **JSON `content[]` Base64**（可选带一条 `type: "text"` 作为重生成 caption）：
  ```json
  {
    "model": "MiniMax-H3",
    "content": [
      {"type": "text", "text": "Refine fine textures faithfully"},
      {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,..."},
        "role": "base_video"
      }
    ],
    "resolution": "2K"
  }
  ```

> 源视频需满足：MP4（H.264 / `yuv420p` + AAC 音轨）、恒定 24 FPS、107–362 帧（按 17 帧步进）、宽高 32 对齐且总像素在 `768×768` 至 `768×1344` 之间。详细规则见[独立超分 API](video-regeneration-api.md)。

响应结构与 `POST /v2/video_generation` 相同，返回新任务的 `task_id` 与 `base_resp`。同样支持可选 `"aigc_watermark": true`（需开启 `minimax_api.watermark.enabled: true`）。

---

### 3.4 `POST /v2/h3_context_ir`（创建 ContextIR 提示词编译任务）

将用户的自然语言意图与可选首尾帧/多模态参考素材编译为适合 MiniMax-H3 的结构化提示词；本接口只产出提示词，不自动触发视频生成。需在 Gateway 配置中同时启用 `context_ir.enabled: true`（未启用时返回 `503 context_ir_disabled`）。

支持与 `/v2/video_generation` 相同的三种传参方式：
- **`application/json`**：官方 V2 结构（`model`、`content[]`、`duration`、`ratio`），媒体支持 `data:<mime>;base64,...`；
- **`multipart/form-data` 写法 A**：`payload`/`metadata` JSON + `file://<part>`；
- **`multipart/form-data` 写法 B**：扁平表单（`model`、`prompt`、`duration`、`ratio`）+ 角色文件 part（`first_frame`、`last_frame`、`reference_image`、`reference_video`、`reference_audio`）。

#### 参数与路由说明
- `model`、`content[]` 角色校验与 `/v2/video_generation` 一致：首尾帧（`first_frame`/`last_frame`）路由至 FL2VA 绑定编译器并显式映射为 `frame_anchor_first`/`frame_anchor_last`；参考素材（`reference_*`）路由至 Ref2VA 绑定编译器（MP3 音频自动转 PCM WAV，且保留未显式声明细分 role 的语义以触发 `intent_resolution`）。
- `duration`：目标时长，整数 `4`–`15`（必填，除非配置了 `defaults.v2_duration`）。
- `ratio`：纯文生（T2V）必填具体比例（如 `"16:9"`）；FL2VA 首尾帧默认按图自适应；Ref2VA 省略时按首视频/首图自适应。
- 可选扩展透传字段：`creativity`（`restrained`/`balanced`/`bold`/`extreme`）、`dialogue`（JSON 数组）、`silent`（boolean）、`context_ir_seed`（整数）。

#### 调用示例（纯文本 JSON）
```bash
curl -sS -X POST "$GATEWAY_URL/v2/h3_context_ir" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MiniMax-H3",
    "content": [
      {"type": "text", "text": "生成5秒写实视频：红色陶瓷杯静置木桌，摄影机缓慢靠近，无对白。"}
    ],
    "duration": 5,
    "ratio": "16:9"
  }'
```

#### 创建响应（HTTP 200）
响应头附带 `Location: /v2/query/video_generation/{task_id}`：
```json
{
  "task_id": "context-ir-01M9SZ7Z8HCY2MYH5DC9ZWM5BN",
  "base_resp": {
    "status_code": 0,
    "status_msg": "success"
  }
}
```

#### ContextIR 成功态查询响应（`GET /v2/query/video_generation/{task_id}`）
```json
{
  "task": {
    "id": "context-ir-01M9SZ7Z8HCY2MYH5DC9ZWM5BN",
    "model": "MiniMax-H3",
    "status": "succeeded",
    "task_type": "h3_context_ir",
    "created_at": 1797241699,
    "updated_at": 1797241712,
    "content": {
      "prompt": "[Shot 1] Slow push-in on a red ceramic mug resting on a wooden table..."
    },
    "generation_parameters": {
      "seconds": 5,
      "fps": 24,
      "ratio": "16:9"
    },
    "usage": {
      "prompt_tokens": 120,
      "completion_tokens": 80,
      "total_tokens": 200,
      "llm_requests": 1,
      "requests_with_usage": 1,
      "requests_without_usage": 0,
      "complete": true
    }
  },
  "base_resp": {
    "status_code": 0,
    "status_msg": "success"
  }
}
```
拿到 `task.content.prompt` 后，直接作为 `content: [{"type": "text", "text": "..."}]` 传入 `POST /v2/video_generation` 即可生成视频。

---

### 3.5 `GET /v2/query/video_generation/{task_id}`（查询单个任务）

同时兼容路径参数（`/v2/query/video_generation/{task_id}`）与查询参数（`/v2/query/video_generation?task_id={task_id}`）。

#### 状态映射

| V2 `task.status` | 含义 |
|---|---|
| `queued` | 在 Gateway 队列等待调度 |
| `running` | 正在下发、Worker 预取/推理或 Gateway 后处理发布中 |
| `succeeded` | 已完成，`task.content.url` 可下载 |
| `failed` | 执行失败或制品已过期，查看 `task.error` |
| `cancelled` | 已取消 |

#### 成功态响应示例
```json
{
  "task": {
    "id": "video-01M9SQGZDQ6V884Q3WQ8KNWX56",
    "model": "MiniMax-H3",
    "status": "succeeded",
    "task_type": "generation",
    "modality": "video",
    "created_at": 1797233598,
    "updated_at": 1797233639,
    "resolution": "768P",
    "ratio": "16:9",
    "duration": 4,
    "video_width": 1344,
    "video_height": 768,
    "content": {
      "url": "/v2/video_generation/video-01M9SQGZDQ6V884Q3WQ8KNWX56/content"
    }
  },
  "base_resp": {
    "status_code": 0,
    "status_msg": "success"
  }
}
```
- `task_type`：生成任务返回 `"generation"`，重生成任务返回 `"regeneration"`，ContextIR 任务返回 `"h3_context_ir"`。
- 失败态下不包含 `content`，改为返回 `"error": {"code": "...", "message": "..."}`；制品过期时 `status` 为 `"failed"`、`error.code` 为 `"video_expired"` 或 `"context_ir_expired"`。

---

### 3.6 `GET /v2/query/video_generation`（分页查询任务列表）

不带 `task_id` 查询参数时返回分页列表（自动合并视频任务与 ContextIR 任务，按 `created_at` 倒序排列）：

| 查询参数 | 类型 | 默认值 | 说明 |
|---|---|---:|---|
| `page_num` | `integer` | `1` | 页码，`>= 1` |
| `page_size` | `integer` | `20` | 每页数量，`1`–`100` |
| `status` | `string` | 无 | 可选过滤：`queued`/`running`/`succeeded`/`failed`/`cancelled` |
| `model` | `string` | 无 | 可选过滤：公开别名（如 `MiniMax-H3`）或内部模型名 |
| `task_type` | `string` | 无 | 可选过滤：`generation`/`regeneration`/`h3_context_ir` |

响应示例：
```json
{
  "tasks": [ /* 同单查 task 结构 */ ],
  "page_num": 1,
  "page_size": 20,
  "has_more": false,
  "base_resp": {
    "status_code": 0,
    "status_msg": "success"
  }
}
```

---

### 3.7 `DELETE /v2/video_generation/{task_id}`（取消或清理）

- 任务处于 `queued`：取消并返回 HTTP 200：
  ```json
  {"task_id": "video-01...", "status": "cancelled", "base_resp": {"status_code": 0, "status_msg": "success"}}
  ```
- 任务已预留 Worker 槽位或执行中：返回 **HTTP 409**（`error.code: "video_not_cancellable"`）。
- 任务处于终态（`succeeded`/`failed`/`cancelled`）：立即标记过期并清理制品，返回 HTTP 200（`status: "deleted"`）。

---

### 3.8 `GET` / `HEAD /v2/video_generation/{task_id}/content`（下载成片）

与 `GET /v1/videos/{task_id}/content` 共享同一流式下载实现：
- 成功返回 `video/mp4`（HTTP 200），支持 `HEAD`、单区间 `Range`（HTTP 206）、`ETag` / `If-None-Match`（HTTP 304）；
- 响应头包含 `X-Video-Id`、`X-Video-Frames`、`X-Video-FPS`、`X-Video-Duration-Seconds`（及可选 `X-Video-Seed`）；
- 未就绪返回 `409 video_not_ready`，失败/取消返回 `422 video_generation_failed`，过期返回 `410 video_expired`。

---

## 4. 错误响应与状态码对照

所有 `/v2/*`（及 V1 兼容）接口的异常均返回统一 JSON，**不影响**原有 `/v1/videos*` 的错误体格式：

```json
{
  "base_resp": {
    "status_code": 2013,
    "status_msg": "first_frame/last_frame cannot be mixed with reference_image/reference_video/reference_audio"
  },
  "error": {
    "code": "conflicting_media_roles",
    "message": "first_frame/last_frame cannot be mixed with reference_image/reference_video/reference_audio",
    "param": "content"
  }
}
```

| HTTP | `base_resp.status_code` | 典型 `error.code` | 含义与处理 |
|---:|---:|---|---|
| `400` | `2013` | `missing_required_field`、`invalid_duration`、`invalid_resolution`、`conflicting_media_roles`、`unsupported_media_source`、`unsupported_parameter` | 参数、角色或输入来源非法，修正请求后重发 |
| `404` | `2049` | `model_not_found`、`video_not_found`、`source_task_not_found`、`file_not_found` | 模型未配置或任务/文件不存在 |
| `409` | `2013` | `idempotency_conflict`、`video_not_cancellable`、`video_not_ready`、`source_task_not_ready` | 幂等键冲突、执行中不可取消或结果尚未就绪 |
| `410` | `2049` | `video_expired` | 制品已过期或被删除 |
| `413` | `2013` | `payload_too_large`、`file_too_large` | JSON 请求体、单文件或总上传字节超限 |
| `415` | `2013` | `unsupported_media_type` | `Content-Type` 不是 `application/json` 或 `multipart/form-data` |
| `429` | `1002` | `queue_full` | 后端队列已满，建议携带原 `Idempotency-Key` 退避重试 |
| `503` / `507` | `1000` | `no_worker_available`、`super_resolution_unavailable`、`gateway_draining`、`insufficient_artifact_storage` | 暂无可用 Worker、Gateway 排空中或制品盘空间不足，可退避重试 |

---

## 5. 附：旧版 MiniMax V1 兼容接口速查

当 `minimax_api.v1_compat_enabled: true` 时同时暴露以下旧版路由（与现有 `/v1/videos*` 路径无冲突）：

| 方法与路径 | 说明 |
|---|---|
| `POST /v1/video_generation` | 支持 JSON（Base64）与 Multipart；`first_frame_image`/`last_frame_image` 路由至 FL2VA，`subject_reference` 路由至 Ref2VA；缺省按配置补齐（默认 `768P`、`6s`、纯文生 `16:9`） |
| `GET /v1/query/video_generation?task_id=...` | 返回 V1 状态枚举（`Queueing` / `Processing` / `Success` / `Fail`）；`Success` 时返回 `file_id`（等于 `task_id`）、`video_width`、`video_height` |
| `GET /v1/files/retrieve?file_id=...` | 返回 `file: {file_id, bytes, created_at, filename, purpose, download_url}`；`download_url` 同样默认返回相对路径 `"/v2/video_generation/{task_id}/content"` |

---

## 6. Gateway 配置参考

在 `video-gateway.yaml` 中添加 `minimax_api` 配置段（默认关闭）：

```yaml
minimax_api:
  enabled: true
  public_base_url: null             # null 返回相对路径（推荐）；显式配置 http(s)://... 时拼绝对 URL
  max_json_body_bytes: 134217728    # 128 MiB（不得超过 http.max_body_bytes）
  v1_compat_enabled: true
  defaults:
    v2_resolution: null             # null 表示 V2 必填；也可配 "768P" / "1080P" / "2K"
    v2_duration: null               # null 表示 V2 必填；也可配 4..15 整数
    v1_resolution: 768P
    v1_duration: 6
    v1_t2v_ratio: "16:9"
    ignore_unsupported_flags: false # true 时忽略 callback_url / aigc_watermark=true / prompt_optimizer=true
  models:
    MiniMax-H3:
      fl2va_model: minimax-h3
      ref2va_model: minimax-h3-ref2va
      regeneration_model: minimax-h3
    MiniMax-Hailuo-2.3:
      fl2va_model: minimax-h3
      ref2va_model: minimax-h3-ref2va
      regeneration_model: minimax-h3
    S2V-01:
      ref2va_model: minimax-h3-ref2va
  media_sources:
    allow_base64: true
    allow_multipart: true
    allow_http_url: false
    asset_storage:
      enabled: false                # 后续对接对象存储 mm_file://{file_id} 拉取时启用
      provider: null
  watermark:
    enabled: false                  # true 时启用 aigc_watermark=true 显式角标
    image_path: null                # 可选：挂载自定义透明 PNG（推荐 640x160 RGBA）；null 且 text=null 时使用内置 "AI生成" PNG（与 H3-Image 同款）
    text: null                      # 可选：显式指定自定义文字角标；默认 null 使用内置 "AI生成" PNG
    font_path: null                 # 可选：仅 text 非空时生效的 TrueType 字体路径
    position: bottom_right          # bottom_right | top_right | bottom_left | top_left | center
    scale_ratio: 0.06               # PNG 高度相对画面最短边的比例（默认 0.06，满足 GB 45438-2025 >= 5%）
    margin_ratio: 0.025             # 距边缘留白比例（按最短边计算）
    opacity: 0.78                   # 透明度 (0.05..1.0]
    preset: veryfast                # libx264 编码预设
    crf: 18                         # libx264 CRF 画质
    threads: 4                      # 编码线程数
    embed_metadata: false           # 默认关闭；true 时写入 GB 45438-2025 / TC260-PG-20253A 7 字段 MP4 AIGC 元数据（含动态 ProduceID=task_id）
    producer: "Dingo"               # 写入 ContentProducer（仅 embed_metadata=true 生效）
    model_override: null            # 可选：覆盖 ReservedCode1；默认使用任务公开模型名
    aigc_metadata: {}               # 可选：附加或覆盖 7 字段中的任意静态字段
```
