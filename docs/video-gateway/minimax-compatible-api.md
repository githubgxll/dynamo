<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MiniMax-H3 V2 兼容视频 API 参考与官方差异说明

本文面向接口调用方与上层平台接入开发人员，说明 Dingo Video Gateway 提供的 **`/v2/*` MiniMax-H3 兼容视频接口** 的完整请求/响应契约、输入方式、错误处理，以及 **我方实现与 MiniMax-H3 官方 V2 API 的逐项差异**（与当前 `e650c395f167` 代码实现对齐）。

- 本接口层作为 Video Gateway 的协议外观（Protocol Facade），在 **100% 兼容现有 `/v1/videos*`、`/v1/videos/regenerate` 与 `/v1/context-ir*` 接口** 的基础上通过配置 `minimax_api.enabled: true` 启用。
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
| 核心生成参数 | `duration`（4–15 秒整数，严格必填）、`resolution`（`768P` / `2K` 严格必填，我方扩展 `1080P`）、`ratio`（6 种命名比例 + 首尾帧/Ref2VA `adaptive`）、`generate_audio`（默认 `true`）、`aigc_watermark`（默认 `false`）、`response_format`（默认 `"task"`） |
| 重生成 `source_task_id` | 支持凭已完成 768P 任务的 `source_task_id` 提交 `1080P`/`2K` 重生成，且支持 `generate_audio: false` 与 `aigc_watermark: true` |
| ContextIR 提示词编译 | 独立的 `POST /v2/h3_context_ir` 异步编译端点，复用统一查询端点返回 `task_type: "h3_context_ir"`、`modality: "text"`、`task.content.prompt` 与 3 字段 Token `usage` |
| 任务状态枚举 | `queued`、`running`、`succeeded`、`failed`、`cancelled` |
| 响应外壳与错误结构 | 创建响应返回纯 `{"task_id": "..."}`（**无 `base_resp`**）；查询返回 `{"task": {...}}`；错误响应采用官方 V2 `{"type": "error", "error": {"type", "code", "message", "http_code"}, "request_id": "..."}` 结构（仅在 `error` 中附加本系统细粒度 `code`） |
| 参考音频与图片格式 | 参考音频支持 `WAV` 与 `MP3`（MP3 自动转 PCM WAV）；图片支持 `JPEG`/`PNG`/`WebP` 及 `HEIC`/`HEIF`（自动转高质量 JPEG） |

### 1.2 核心差异、限制与我方扩展

| 维度 | MiniMax-H3 官方 V2 API | Dingo Video Gateway 当前实现 | 对接建议 |
|---|---|---|---|
| **1. 输入媒体来源** | 支持公网 `https://` URL、`data:...;base64,...`、`mm_file://{file_id}`（配合 `POST /v1/files/upload`） | 支持 **`data:<mime>;base64,...`** 与 **`multipart/form-data`**；默认**关闭** `http(s)://` 外链拉取；未启用对象存储时 `mm_file://{file_id}` 返回 `400 unsupported_media_source`；不支持在 `content[]` 中传独立 `file_id` 字段（返回 `400 unsupported_parameter`） | 小图可直接用 Base64；大视频/多参考优先用 Multipart |
| **2. 成片 `task.content.url`** | 返回公网可直接下载的 CDN 绝对 URL | Gateway 部署在集群内网，**默认返回相对路径** `"/v2/video_generation/{task_id}/content"`，绝不根据 `Host` 请求头猜测外部域名；仅在显式配置 `minimax_api.public_base_url` 时才拼成绝对 URL | 上层平台用内网 Gateway 基址拼接 `content.url` 拉取 MP4 转存外部对象存储，再将公网 URL 回填给终端用户 |
| **3. `task_id` 形态与 `Location` 头** | 纯数字字符串（如 `"474906532303440"`），无 `Location` 响应头 | 沿用 Gateway 字符串 ID（视频任务 `video-<ULID>`、ContextIR 任务 `context-ir-<ULID>`）；创建成功 `200` 额外附带 `Location: /v2/query/video_generation/{task_id}` 响应头 | 客户端必须按不透明字符串处理，切勿强转 `int64` |
| **4. `task.ratio` 返回格式** | 6 档标准比例或自适应结果 | 命中 6 档标准比例（含 Ref2VA 自适应匹配结果及 FL2VA 标准画幅）时返回具名比例（如 `"16:9"`）；FL2VA 非标准自由画幅自适应时返回实际输出画布的约分整数比（`"W:H"`，如 `1152×768` / `1620×1080` 返回 `"3:2"`），**不会返回 `"adaptive"`** | 调用方按 `"W:H"` 字符串接收，切勿用 6 档硬枚举强校验 |
| **5. 计量字段 `task.usage`** | 视频任务返回秒数/图片数（云端有时附带折算 token）；ContextIR 返回 3 个 token 字段 | **视频任务**（`generation` & `regeneration`）统一返回 5 个整数计量字段：`total_seconds`、`input_seconds`、`output_seconds`、`input_image_count`、`input_audio_seconds`（不含 `*_tokens`；重生成任务的 3 个 `input_*` 字段恒为 `0`）；**ContextIR 任务**只要后端上报 3 个整数 token 字段即返回 `prompt_tokens`、`completion_tokens`、`total_tokens`（不校验 `complete == true`） | 平台侧对重生成任务对外展示时可按需裁剪恒为 `0` 的输入字段 |
| **6. 独立重生成输入与约束** | `source_task_id` 或 `content[]`（固定 `2K`） | 精简为顶层二选一：`source_task_id` 或 `base_video`（JSON Data URI 字符串 / Flat Multipart 文件），支持 `1080P` 与 `2K`；**不支持 `content` 与外部 `prompt`**（返回 `400 unsupported_parameter`）；**IC 后端 `source_task_id`** 支持静音 768P 及 FL2VA 非标 `adaptive`（如 `3:2`，长短边比 ≤ 21:9）；**直传 `base_video`** 与 SeedVR2 仍要求含 1 条 AAC 音轨且匹配 6 档标准画幅（±3%） | 站内预览后超分优先用 `source_task_id`，外部视频直传遵守 6 档标准画幅 + AAC 约束 |
| **7. `DELETE` 与 24h 过期墓碑** | 运行中不可取消；`cancelled` 不可重复删除；返回 `action` 字段 | 视频任务仅允许取消 `queued`（`200`，`status: "cancelled"`），运行中返回 `409 video_not_cancellable`；ContextIR 允许取消非终态；所有终态（含 `succeeded`/`cancelled`）调用 `DELETE` 立即删除制品并转入默认 **24h `expired` 墓碑期**（返回 `200`，`status: "deleted"`，无 `action`）。**墓碑期内单查/列表仍返回该任务且状态为 `status: "failed"` + `error.code: "video_expired"` / `"context_ir_expired"`**，下载返回 `410` | 平台拉完 MP4 主动 `DELETE` 后，切勿让后台补偿轮询把已落库的 `succeeded` 覆写成 `failed` |
| **8. 同步错误响应** | `{"type":"error","error":{"type","message","http_code"},"request_id"}` | 同结构，无 `base_resp`、无 `error.param`；仅在 `error` 中附加本系统细粒度 `code`；支持透传上游 `X-Request-Id` 到 `request_id` | 按 HTTP 状态码 + `error.code` 做精确重试与告警分支 |
| **9. `aigc_watermark` 水印实现** | 官方云端统一角标与隐式标识 | `minimax_api.watermark.enabled: true` 时生效：Gateway 发布阶段叠加**显式角标**（默认内置 `532×205` 透明底中文 `"AI生成"` PNG，按最短边等比缩放，可通过 `image_path` 替换）；**MP4 隐式元数据（GB 45438-2025）默认关闭**（`embed_metadata: false`）；两阶段 `768P → 1080P/2K` 仅在最终成片烧录一次，与 `generate_audio: false` 单次重编码完成 | 开启水印时建议视频池 `finalization_timeout_s >= 120`；未开启配置时传 `aigc_watermark: true` 返回 `400 unsupported_parameter` |
| **10. 不支持或扩展参数** | 支持 `callback_url`、`response_format: "flat"`、`480P`、`extra`、`prompt_expansion`、`filter.*` 列表参数 | - `callback_url`（非空）、`response_format: "flat"`、`extra`、`prompt_expansion` 返回 `400 unsupported_parameter`（`480P` 返回 `400 invalid_resolution`）<br>- 列表端点使用扁平查询参数 `status`/`model`/`task_type`，返回 `tasks` + `page_num` + `page_size` + `has_more`<br>- 扩展支持 `Idempotency-Key`、`seed`、Multipart 直传、`1080P`、ContextIR 可选 `creativity`/`context_ir_seed`、`HEAD`/`Range`/`ETag` 下载及 `/v1/*/diagnostics` | 鉴权与多租户由上层平台负责；使用轮询替代回调 |

---

## 2. V2 接口总览

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/v2/video_generation` | 异步提交视频生成（T2V / FL2VA 首尾帧 / Ref2VA 多模态参考），支持 `aigc_watermark` |
| `POST` | `/v2/video_regeneration` | 异步提交视频重生成（`source_task_id` 或直传 `base_video`，输出 `1080P` / `2K`），支持 `aigc_watermark` |
| `POST` | `/v2/h3_context_ir` | 独立的异步 ContextIR 提示词编译任务（T2V / FL2VA / Ref2VA，支持 JSON Base64 与 Multipart） |
| `GET` | `/v2/query/video_generation/{task_id}` | 统一查询单个视频或 ContextIR 任务状态与结果（兼容 `?task_id={task_id}`） |
| `GET` | `/v2/query/video_generation` | 分页查询任务列表（`page_num`、`page_size`、`status`、`model`、`task_type`） |
| `DELETE` | `/v2/video_generation/{task_id}` | 取消任务或清理终态制品 |
| `GET` / `HEAD` | `/v2/video_generation/{task_id}/content` | 流式下载成片 MP4（支持 `Range`、`ETag`） |

> 运维与诊断接口复用现有 Gateway 路径：`/live`、`/ready`、`/health`、`/metrics`、`GET /v1/models`、`GET /v1/videos/{task_id}/diagnostics`、`GET /v1/context-ir/{task_id}/diagnostics`。

---

## 3. V2 接口详细说明

### 3.1 通用请求头：幂等提交与请求追踪

- **`Idempotency-Key`**（可选，1–256 字节，适用于 `/v2/video_generation`、`/v2/video_regeneration`、`/v2/h3_context_ir`）：
  - 相同键 + 相同规范化请求与素材字节（SHA-256 校验）：返回原 `task_id`（HTTP `200`）；
  - 相同键 + 不同参数或素材：返回 **`409 idempotency_conflict`**。
- **`X-Request-Id`**（可选）：错误响应中将原样回显到 `request_id`。

---

### 3.2 `POST /v2/video_generation`（创建视频生成任务）

支持两种 `Content-Type`：
1. **`application/json`**：标准 MiniMax V2 JSON，媒体使用 `data:<mime>;base64,...`（Data URI）。
2. **`multipart/form-data`**（适合大视频与多素材，零 Base64 膨胀），支持两种写法：
   - **写法 A（JSON 元数据 + `file://` 文件引用，推荐）**：文本 part 名为 `payload`（或 `metadata`），放标准 V2 JSON，其中 `url` 写成 `file://<part_name>` 指向同请求的文件 part；
   - **写法 B（扁平表单 + 角色文件 part）**：普通文本字段 `model`/`prompt`/`duration`/`resolution`/`ratio`/`generate_audio`/`aigc_watermark`/`seed`/`response_format`，文件 part 按角色命名（`first_frame`、`last_frame`、`reference_image`、`reference_video`、`reference_audio`）。

#### 顶层请求参数（JSON）

| 参数 | 类型 | 必填 | 默认值 | 说明与约束 |
|---|---|---|---|---|
| `model` | `string` | 是 | 无 | 已在 `minimax_api.models` 中配置的模型名，例如 `"MiniMax-H3"` |
| `content` | `array[object]` | 是 | 无 | 多模态输入数组，必须包含恰好 1 条非空 `type: "text"` |
| `duration` | `integer` | **是** | 无 | 目标时长（秒），整数 `4`–`15`，**严格必填**（无服务端默认值） |
| `resolution` | `string` | **是** | 无 | 区分大小写：`768P`、`1080P`、`2K`，**严格必填**（不支持 `480P`） |
| `ratio` | `string` | 条件必填 | 有图/视频时默认 `adaptive` | `21:9`、`16:9`、`4:3`、`1:1`、`3:4`、`9:16`、`adaptive`。**T2V 必须传 6 档具名比例（禁止 `adaptive`）**；FL2VA 关键帧支持自由画幅自适应；**Ref2VA 传 `adaptive` 或省略时按「首视频优先于首图」匹配最近 6 档标准比例** |
| `generate_audio` | `boolean` | 否 | `true` | 是否输出原生立体声音轨；`false` 时输出无声 MP4 |
| `aigc_watermark` | `boolean` | 否 | `false` | `true` 时在最终成片叠加显式角标（及按配置可选隐式元数据）；需开启 `minimax_api.watermark.enabled: true`，否则返回 `400 unsupported_parameter` |
| `response_format` | `string` | 否 | `"task"` | 仅接受省略或 `"task"`；传 `"flat"` 或非法值返回 `400 unsupported_parameter` |
| `seed` | `integer` | 否 | 不设置 | 我方扩展：无符号 32 位整数（`0`–`4294967295`） |
| `callback_url` | `string` | 否 | — | 暂不支持，非空时返回 `400 unsupported_parameter`（`ignore_unsupported_flags: true` 时静默忽略） |

#### `content[]` 元素与自动路由规则

| `type` | 内容字段 | 允许的 `role` | 路由行为 |
|---|---|---|---|
| `text` | `text`（非空 UTF-8，≤ 32 KiB） | 无 | 必填，且恰好 1 条 |
| `image_url` | `image_url.url`（不支持独立 `file_id`） | `first_frame`、`last_frame`、`reference_image`（单图省略默认 `first_frame`） | `first_frame` / `last_frame` 路由至 **FL2VA 池**；`reference_image` 路由至 **Ref2VA 池** |
| `video_url` | `video_url.url`（不支持独立 `file_id`） | `reference_video`（默认） | 路由至 **Ref2VA 池** |
| `audio_url` | `audio_url.url`（不支持独立 `file_id`） | `reference_audio`（默认） | 路由至 **Ref2VA 池**（MP3 自动转 PCM WAV） |

互斥与数量约束：
- **首尾帧（`first_frame`/`last_frame`）与参考素材（`reference_*`）严禁混用**，否则返回 `400 conflicting_media_roles`；
- `first_frame`、`last_frame` 各最多 1 张；
- Ref2VA 至少需 1 张图片或 1 个视频（**音频不可单独使用**），最多 9 张图、3 个视频、3 个音频，合计最多 12 个文件；参考视频总时长 ≤ 15 秒，参考音频总时长 ≤ 15 秒。

#### 媒体规格限制

| 类型 | 格式/编码 | 单文件上限 | 其他约束 |
|---|---|---:|---|
| 图片 | JPEG、PNG、WebP；HEIC/HEIF（含 `libheif1` + `libheif-plugin-libde265` 时自动转高质量 JPEG） | 30 MiB | 宽高 256–5760 px，宽高比 0.4–2.5 |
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

> FL2VA 携带首/尾帧且省略 `ratio` 或传入 `ratio: "adaptive"` 时，按首帧（仅尾帧时按尾帧）实际比例自动计算画布；查询结果中 `task.ratio` 返回实际输出画布的约分整数比（如 `"3:2"`），而非字面量 `"adaptive"`。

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
  -F 'ratio=adaptive' \
  -F 'reference_image=@/path/to/ref.png;type=image/png' \
  -F 'reference_audio=@/path/to/voice.mp3;type=audio/mpeg'
```

#### 创建成功响应（HTTP `200`）
响应头附带 `Location: /v2/query/video_generation/{task_id}`（无 `base_resp`）：
```json
{
  "task_id": "video-01M9SQGZDQ6V884Q3WQ8KNWX56"
}
```

---

### 3.3 `POST /v2/video_regeneration`（创建视频重生成任务）

将一条符合 H3 768P 规范的视频升级至 `1080P` 或 `2K`（后端由 IC / SR Worker 执行）。对外仅接受顶层互斥的 **`source_task_id` 或 `base_video`**，**不支持 `content` 与外部 `prompt`**（传入返回 `400 unsupported_parameter`）。

#### 模式 A：通过 `source_task_id` 复用本地 768P 成片（对齐官方 V2，零重复上传）
- Gateway 从本地存储读取该已完成任务的 MP4；若后端为 IC Worker，内部自动继承原任务的 `prompt` 作为 caption（与两阶段直出逐像素等价）；
- `generate_audio` 省略时继承源任务音频设置；显式传 `false` 时在发布阶段剥离音轨输出静音高分 MP4。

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

#### 模式 B：直接上传 `base_video`（我方扩展，支持 Flat Multipart 与 JSON Data URI）
- **Multipart 扁平表单（推荐）**：
  ```bash
  curl -sS -X POST "$GATEWAY_URL/v2/video_regeneration" \
    -F 'model=MiniMax-H3' \
    -F 'resolution=1080P' \
    -F 'base_video=@/path/to/source-768p.mp4;type=video/mp4'
  ```
- **JSON 顶层 `base_video` Data URI**（后端 IC 自动使用默认 `DEFAULT_CAPTION`）：
  ```json
  {
    "model": "MiniMax-H3",
    "resolution": "2K",
    "base_video": "data:video/mp4;base64,AAAAIGZ0eXBpc29t..."
  }
  ```

> **源视频规格约束**：MP4（H.264 `yuv420p`，单文件默认 ≤ `50 MiB`）、恒定 `24 FPS`、`107`–`362` 帧（17 帧步进）、宽高 `256`–`2048 px`（32 倍数）：
> - **IC 后端 `source_task_id`**：支持无音轨静音 768P（显式传 `generate_audio: true` 仍报 `400`）以及 FL2VA `adaptive` 非标准自由画幅（单帧像素 `589,824`–`1,100,000`，长短边比 `≤ 21:9`，如 `3:2` `1152×768`）；
> - **直传 `base_video`（及 SeedVR2 后端）**：须包含**恰好 1 条 AAC 音轨**、单帧像素 `589,824`–`1,032,192`，且**宽高比须匹配 6 档标准画幅（`21:9`、`16:9`、`4:3`、`1:1`、`3:4`、`9:16`）之一（相对误差 ≤ 3%）**。详细规则见[独立超分 API](video-regeneration-api.md)。

响应结构与 `POST /v2/video_generation` 相同，返回 `{"task_id": "..."}` 与 `Location` 头；同样支持可选 `aigc_watermark` 与 `response_format: "task"`。

---

### 3.4 `POST /v2/h3_context_ir`（独立 ContextIR 提示词编译任务）

完全独立的异步提示词编译接口，将用户的自然语言与可选首尾帧/多模态参考素材编译为结构化 MiniMax-H3 提示词，不自动触发视频生成。需在 Gateway 配置中同时启用 `context_ir.enabled: true`（未启用时返回 `503 context_ir_disabled`）。

支持与 `/v2/video_generation` 相同的三种传参方式：
- **`application/json`**：官方 V2 结构（`model`、`content[]`、`duration`、`ratio`），媒体支持 `data:<mime>;base64,...`；
- **`multipart/form-data` 写法 A**：`payload`/`metadata` JSON + `file://<part>`；
- **`multipart/form-data` 写法 B**：扁平表单（`model`、`prompt`、`duration`、`ratio`）+ 角色文件 part（`first_frame`、`last_frame`、`reference_image`、`reference_video`、`reference_audio`）。

#### 参数与路由说明
- `model`、`content[]` 角色校验与 `/v2/video_generation` 一致：首尾帧路由至 FL2VA 绑定编译器；参考素材路由至 Ref2VA 绑定编译器（MP3 音频自动转 PCM WAV，HEIC/HEIF 自动转 JPEG）。
- `duration`：目标时长，整数 `4`–`15`，**严格必填**（无服务端默认值）。
- `ratio`：纯文生（T2V）必填 6 档具名比例（如 `"16:9"`）；FL2VA 首尾帧与 Ref2VA 省略或传 `"adaptive"` 时按素材自适应。
- `response_format`：可选，默认 `"task"`；传 `"flat"` 返回 `400 unsupported_parameter`。
- 可选我方扩展字段：仅保留 `creativity`（`restrained`/`balanced`/`bold`/`extreme`）、`context_ir_seed`（整数）。不支持 `dialogue`、`silent`、`note`、`soundtrack_policy`（传入返回 `400 unsupported_parameter`）。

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

#### 创建响应（HTTP `200`）
响应头附带 `Location: /v2/query/video_generation/{task_id}`：
```json
{
  "task_id": "context-ir-01M9SZ7Z8HCY2MYH5DC9ZWM5BN"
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
    "modality": "text",
    "created_at": 1797241699,
    "updated_at": 1797241712,
    "content": {
      "prompt": "[Shot 1] Slow push-in on a red ceramic mug resting on a wooden table..."
    },
    "usage": {
      "prompt_tokens": 120,
      "completion_tokens": 80,
      "total_tokens": 200
    }
  }
}
```
> 只要后端上报 3 个整数 token 字段即返回 `task.usage`（含部分统计，不校验 `complete == true`）；不返回内部 `generation_parameters` 或 `warnings`。

---

### 3.5 `GET /v2/query/video_generation/{task_id}`（查询单个任务）

同时兼容路径参数（`/v2/query/video_generation/{task_id}`）与查询参数（`/v2/query/video_generation?task_id={task_id}`）。

#### 状态映射

| V2 `task.status` | 含义 |
|---|---|
| `queued` | 在 Gateway 队列等待调度 |
| `running` | 正在下发、Worker 预取/推理或 Gateway 后处理发布中 |
| `succeeded` | 已完成，`task.content.url`（视频）或 `task.content.prompt`（ContextIR）可用 |
| `failed` | 执行失败或制品已过期/已删除（墓碑期），查看 `task.error` |
| `cancelled` | 已取消 |

#### 视频任务成功态响应示例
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
    },
    "usage": {
      "total_seconds": 4,
      "input_seconds": 0,
      "output_seconds": 4,
      "input_image_count": 0,
      "input_audio_seconds": 0
    }
  }
}
```
- `task_type`：生成任务返回 `"generation"`，重生成任务返回 `"regeneration"`，ContextIR 任务返回 `"h3_context_ir"`。
- `task.ratio`：FL2VA 非标准自由自适应画布返回约分整数比 `"W:H"`（如 `"3:2"`），不会返回 `"adaptive"`。
- `task.usage`：视频任务（含重生成）统一返回上述 5 个整数计量字段（重生成任务的 `input_seconds`、`input_image_count`、`input_audio_seconds` 恒为 `0`）。
- 失败或过期态下不包含 `content`，改为返回 `"error": {"code": "...", "message": "..."}`；制品过期或终态 `DELETE` 后墓碑期查询返回 `status: "failed"`、`error.code` 为 `"video_expired"` 或 `"context_ir_expired"`。

---

### 3.6 `GET /v2/query/video_generation`（分页查询任务列表）

不带 `task_id` 查询参数时返回分页列表（自动合并视频任务与 ContextIR 任务，按 `created_at` 倒序排列；自动隐藏内部两阶段子任务）：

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
  "has_more": false
}
```

---

### 3.7 `DELETE /v2/video_generation/{task_id}`（取消或清理）

- 视频任务处于 `queued`（或 ContextIR 非终态）：取消并返回 HTTP `200`：
  ```json
  {"task_id": "video-01...", "status": "cancelled"}
  ```
- 视频任务已预留 Worker 槽位或执行中（`running`）：返回 **HTTP `409`**（`error.code: "video_not_cancellable"`）。
- 任务处于终态（`succeeded`/`failed`/`cancelled`/`expired`）：立即删除磁盘制品并转入默认 **24 小时 `expired` 墓碑态**，返回 HTTP `200`：
  ```json
  {"task_id": "video-01...", "status": "deleted"}
  ```
  > 墓碑期内单查和列表仍会返回该任务，状态变为 `status: "failed"` + `error.code: "video_expired"`（ContextIR 为 `"context_ir_expired"`），`/content` 返回 `410`。平台拉完 MP4 主动 `DELETE` 后请勿用后续轮询覆盖平台侧已成功的终态。

---

### 3.8 `GET` / `HEAD /v2/video_generation/{task_id}/content`（下载成片）

与 `GET /v1/videos/{task_id}/content` 共享同一流式下载实现：
- 成功返回 `video/mp4`（HTTP `200`），支持 `HEAD`、单区间 `Range`（HTTP `206`）、`ETag` / `If-None-Match`（HTTP `304`）；
- 响应头包含 `X-Video-Id`、`X-Video-Frames`、`X-Video-FPS`、`X-Video-Duration-Seconds`（及可选 `X-Video-Seed`）；
- 未就绪返回 `409 video_not_ready`，失败/取消返回 `422 video_generation_failed`，过期或已删返回 `410 video_expired`。

---

## 4. 错误响应与状态码对照

所有 `/v2/*` 接口的异常均返回与官方 V2 对齐的错误外壳（附加我方细粒度 `error.code`，无 `base_resp`、无 `error.param`），**不影响**原有 `/v1/videos*` 的错误体格式：

```json
{
  "type": "error",
  "error": {
    "type": "bad_request_error",
    "code": "conflicting_media_roles",
    "message": "first_frame/last_frame cannot be mixed with reference_image/reference_video/reference_audio",
    "http_code": "400"
  },
  "request_id": "req-01M9SQGZDQ6V884Q3WQ8KNWX56"
}
```

| HTTP | `error.type` | 典型 `error.code` | 含义与处理 |
|---:|---|---|---|
| `400` | `bad_request_error` | `missing_required_field`、`invalid_duration`、`invalid_resolution`、`invalid_source_video`、`conflicting_media_roles`、`conflicting_media_source`、`unsupported_adaptive_ratio`、`unsupported_media_source`、`unsupported_parameter` | 参数、角色、源视频规格或输入来源非法，修正请求后重发 |
| `404` | `not_found_error` | `model_not_found`、`video_not_found`、`source_task_not_found`、`file_not_found` | 模型未配置或任务/文件不存在 |
| `408` | `request_timeout_error` | `context_ir_upload_timeout` | ContextIR 上传超时 |
| `409` | `conflict_error` | `idempotency_conflict`、`video_not_cancellable`、`video_not_ready`、`source_task_not_ready` | 幂等键冲突、执行中不可取消或结果尚未就绪 |
| `410` | `gone_error` | `video_expired`、`context_ir_expired` | 制品已过期或被删除 |
| `413` | `payload_too_large_error` | `payload_too_large`、`file_too_large`、`invalid_reference_image` | JSON 请求体、单文件、总上传或 HEIF 解码像素超限 |
| `415` | `unsupported_media_type_error` | `unsupported_media_type`、`unsupported_media_source`、`unsupported_media_format` | `Content-Type` 或媒体格式不支持 |
| `429` | `rate_limit_error` | `queue_full`（视频生成/重生成）、`context_ir_queue_full`（ContextIR） | 后端队列已满，建议携带原 `Idempotency-Key` 退避重试 |
| `500` | `server_error` | `internal_error` | Gateway 内部未捕获异常 |
| `503` / `507` | `service_unavailable_error` | `no_worker_available`、`super_resolution_unavailable`、`gateway_draining`、`context_ir_disabled`、`context_ir_unavailable`、`context_ir_worker_unavailable`、`context_ir_backend_storage_capacity_exceeded`、`context_ir_backend_quarantined`、`insufficient_artifact_storage`（`507`） | 暂无可用 Worker、Gateway 排空中、ContextIR 后端配额/隔离或制品盘空间低于硬水位 |

---

## 5. 附：旧版 MiniMax V1 兼容接口速查

当 `minimax_api.v1_compat_enabled: true` 时同时暴露以下旧版路由（保留旧版 V1 `base_resp` 结构，与现有 `/v1/videos*` 路径无冲突）：

| 方法与路径 | 说明 |
|---|---|
| `POST /v1/video_generation` | 支持 JSON（Base64）与 Multipart；`first_frame_image`/`last_frame_image` 路由至 FL2VA，`subject_reference` 路由至 Ref2VA；缺省按 `defaults.v1_*` 补齐（默认 `768P`、`6s`、纯文生 `16:9`） |
| `GET /v1/query/video_generation?task_id=...` | 返回 V1 状态枚举（`Queueing` / `Processing` / `Success` / `Fail`）；`Success` 时返回 `file_id`（等于 `task_id`）、`video_width`、`video_height` |
| `GET /v1/files/retrieve?file_id=...` | 返回 `file: {file_id, bytes, created_at, filename, purpose, download_url}`；`download_url` 同样默认返回相对路径 `"/v2/video_generation/{task_id}/content"` |

---

## 6. Gateway 配置参考

在 `video-gateway.yaml` 中添加 `minimax_api` 配置段（默认关闭；配置解析严格校验未知键，**切勿配置已移除的 `v2_resolution` / `v2_duration`**）：

```yaml
minimax_api:
  enabled: true
  public_base_url: null             # null 返回相对路径（推荐）；显式配置 http(s)://... 时拼绝对 URL
  max_json_body_bytes: 134217728    # 128 MiB（不得超过 http.max_body_bytes）
  v1_compat_enabled: true
  defaults:
    v1_resolution: 768P             # 仅用于旧版 V1 兼容入口；V2 的 resolution/duration 严格必填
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
