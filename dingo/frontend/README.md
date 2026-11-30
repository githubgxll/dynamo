<!-- # SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# Dynamo Frontend

The API gateway for serving LLM inference requests with OpenAI-compatible HTTP and KServe gRPC endpoints.

See [docs/components/frontend/](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/overview.md) for documentation.

## SGLang chat generation limits and stops

The SGLang chat processor defaults to 8192 generated tokens when both
`max_completion_tokens` and `max_tokens` are omitted. An explicit
`max_completion_tokens` takes precedence over `max_tokens`. The limit includes
reasoning and answer tokens; reaching it returns `finish_reason: "length"` and
can leave the answer empty if all tokens were spent reasoning.

For the exact model ID `glm-5.3` (case-insensitive, also repository-qualified
IDs such as `zai-org/GLM-5.3`), negative `frequency_penalty` values are accepted
but projected to `0.0` for sampling. This compatibility policy targets normal
completion, as observed with negative values on the official GLM-5.3 API; it
does not assert how that API implements the parameter. Nonnegative values and
other models retain their existing behavior. Arbitrary serving aliases do not
activate this policy. Reasoning remains enabled, and the generation limit
remains a fallback rather than a guarantee that every prompt will finish.

With an active reasoning parser, string `stop` sequences apply after reasoning
separation, to the non-reasoning output (including tool syntax). A match stops
worker generation and returns `finish_reason: "stop"` (or `"tool_calls"` when
applicable). Stops split across chunks are supported; `include_stop_str_in_output`
controls whether the matched string is retained. EOS and `stop_token_ids` remain
worker-side conditions. Without a reasoning parser, including requests that set
`separate_reasoning: false`, string stops retain their worker-side behavior.

When no reasoning parser is explicitly configured on the frontend or in worker
metadata, the frontend selects `glm45` for GLM-5.3 / GLM-5.3-Flash if their chat
template opens a thinking block. Qwen3 continues to require explicit `qwen3`
reasoning parser configuration.
Detection uses the discovered model's `config.json`, so serving aliases do not
affect it. Explicit parser settings take precedence. Unknown model types with
thinking templates produce a warning requesting explicit parser configuration.

For GLM-5.3 workers using SGLang tool constraints, configure
`--dyn-reasoning-parser glm45` on `python -m dingo.sglang`. When the native
reasoning parser is unset, this also defaults SGLang's `--reasoning-parser` to
`glm45`. An explicitly configured native parser, including `auto`, is preserved.
Other Dynamo reasoning parsers are not automatically mapped.
The Dynamo flag selects response reasoning parsing;
the SGLang flag enables the engine's reasoning gate before applying the tool
grammar. Frontend reasoning detection does not configure that engine gate.
Without the engine flag, a tool grammar that excludes `</think>` can prevent
the model from ending its thinking block and cause repeated reasoning after a
tool result. The router's reasoning parser alone does not resolve this.

When validating requests without an explicit output limit, leave room for the
8192-token default completion in the configured engine context window. An
8192-token context plus a nonempty prompt can otherwise fail SGLang's length
validation before generation starts. When Decode rejects the prompt plus the
completion budget with its total-context-length error before the first result,
the router returns HTTP 400 with the input count, completion budget and context
limit. This also applies to streaming chat: no successful SSE stream is opened.

## Kimi K3.1 assistant-prefix continuation

On `/v1/chat/completions`, send the prefix as the last message, for example
`{"role":"assistant","content":"BEGIN:","partial":true}`. The SGLang chat
processor continues that answer without starting another reasoning turn.
Only newly generated text is returned in `message.content` (or streamed in
`delta.content`); concatenate it with the supplied prefix exactly once. The
prefix counts as prompt input, not as completion or template tokens.
Omitting `partial` or setting it to `false` retains ordinary chat behavior.

A nonempty prefix with a simple closed JSON schema constrains the **suffix**,
not a second JSON root. This covers required object properties and scalar
types, including enum values. Unsupported nonempty-prefix constraints are
rejected rather than silently dropped. An empty prefix retains the original
worker constraint.

## GLM-5.3 malformed historical tool arguments

For a GLM-5.3 deployment using `--dyn-chat-processor sglang`, opt in with
`--glm-history-arguments-models glm-5.3` (environment default:
`DYN_GLM_HISTORY_ARGUMENTS_MODELS`). This is a comma-separated list of exact,
case-sensitive canonical served model names, after request alias resolution.
An empty list, including an explicit empty CLI value, keeps strict validation.

The setting applies to `/v1/chat/completions` and `/v1/responses`, including
streaming. It permits malformed JSON **syntax** in historical assistant
`tool_calls[].function.arguments` / Responses `function_call.arguments`.
Valid JSON arrays, strings, numbers, booleans and null remain invalid; the
existing acceptance of empty argument strings is unchanged. Other validation
and newly generated tool-call handling are unchanged. This does not make
malformed arguments safe to execute: the client must return a tool error and
let the model retry with valid arguments.

Rust owns admission and receives this deployment setting explicitly through
PyO3. Python preserves malformed strings and adapts the discovered GLM Jinja
in memory for the named models, including preprocessing subprocesses. Object
arguments retain the original `<arg_key>` / `<arg_value>` rendering; strings
are preserved verbatim after the tool name. No shared model files or
frontend/worker wire schemas change. Unknown template revisions fail model
initialization rather than silently applying an unverified transformation.
An explicitly supplied `--chat-template` is subject to the same check.

Use a dedicated GLM frontend and the same immutable image on frontend/workers
for initial rollout. Verify valid/invalid history, streaming, Responses and a
tool-error/retry round trip before production rollout. Removing the option
and restarting the frontend restores strict admission and the original
template. Native `sglang serve` does not use this Dingo configuration.

## Protected prompt-cache receipts

For a confirmed protected prefix, Chat, Responses, and Messages return four
HTTP headers, including on SSE responses:

- `Msh-Usage-Prompt-Tokens`: total input on the same accounting basis as usage.
- `Msh-Usage-Cached-Tokens`: input tokens read from cache.
- `Msh-Usage-Cache-Write-Tokens-5m` and `Msh-Usage-Cache-Write-Tokens-1h`:
  newly written tokens in each price band, including confirmed zeros.

Messages splits total input into uncached, read, and newly written tokens.
Its `usage.cache_creation` breakdown retains both integer buckets for a
protected read with zero writes. Chat and Responses expose the applied TTL in
`prompt_cache_options.ttl` on the response carrying usage. For Responses SSE,
this is inside the terminal event's `response`. The TTL is the protection
accepted by the backend, not a promise that resident GPU pages become
unusable at expiration. Missing receipt headers are not evidence of zero writes.

On Kimi K3.1 Chat, `Msh-Usage-Template-Cached-Tokens` reports how many of
the tokens actually read from cache belong to the server template. When
Chat already returns usage, its body representation is
`usage.prompt_tokens_details.template_cached_tokens`, including for requests
without protected-cache headers. Both representations are optional: zero is a
measurement; absence is not. Caller-supplied messages and tool definitions
are not template text. `cached_tokens` and all four receipt headers retain
their original meanings. Consumers can subtract the measured template count
from the raw read count once; never subtract a fixed page size. A stream with
`include_usage: false` does not gain a usage frame.

## SGLang Chat image inputs

Malformed Base64 in an inline `image_url` is rejected with HTTP 400 before the
request reaches Prefill. This validates the encoding, not the image contents.
Remote image URLs and backend service errors retain their existing handling.

### Kimi K3.1 video on native SGLang prefill/decode

Send `{"type":"video_url","video_url":{"url":"https://example.com/clip.mp4"}}`
or a `data:video/mp4;base64,…` URL in Chat Completions. With
`--dyn-chat-processor sglang`, the frontend renders ordered media slots;
both workers receive the original URLs and use the Kimi processor to sample
the video. Do not enable `--frontend-decoding` or use a dedicated encode worker
for this path. URLs must resolve to the same content from both workers.

Use an isolated K3.1 worker pool with SGLang PR #49458 on **both** prefill
and decode before deploying the frontend. Roll back the frontend first.
The `sglang` Python extra alone does not guarantee the patched engine.
When checking a rollout, compare a short clip with known event order through
direct SGLang and the router, in streaming and non-streaming modes. Check the
answer and measured usage, not just the HTTP status.
