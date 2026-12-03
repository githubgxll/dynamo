# MiniMax H3 Images API

DingoRouter accepts text-to-image requests at `POST /v1/images/generations` and reference-image edits at `POST /v1/images/edits`. This profile resolves the public `MiniMax-H3-Image` name to the Worker registered as `minimax-h3-image`. Deploy the H3-aware Worker and Router together to enable explicit JPEG and WebP quality settings. The Worker uses the existing internal image protocol. The Router normalizes H3 public fields before dispatch. [Request schema](single-image.schema.json)

```json
{
  "model": "MiniMax-H3-Image",
  "prompt": "A red bicycle against a white wall",
  "area": "2K",
  "aspect_ratio": "16:9",
  "output_format": "jpeg",
  "output_compression": 95
}
```

- Supply an exact `size` such as `5000x4000`, or provide an explicit `aspect_ratio` and optional `area`. An exact size must span 655,360 to 20,000,000 pixels with a ratio between 1:3 and 3:1, inclusive. Area and ratio conflict with an exact size. Area defaults to 4K. Ratio-based outputs use a 32-pixel grid. For instance, 2K at 16:9 yields 2720×1536. [MiniMax generation API](https://platform.minimax.cn/docs/api-reference/image-generation-h3-generations)
- The Router trims the prompt and accepts 1 to 32,000 Unicode characters. The deployed vLLM-Omni 0.34 H3 pipeline right-truncates each text segment at 4,096 tokens. This deployment uses the original prompt. Omit `disable_prompt_enhanced` or set it to true.
- The default result is one JPEG in `data[0].b64_json`. Supported formats are PNG, JPEG (including the `jpg` spelling), and WebP. For JPEG and WebP, quality defaults to 95 and accepts integers from 0 to 100. The Worker uses its lossless PNG encoder configuration for PNG. The response includes the actual dimensions in `data[0].size`, the submitted, trimmed prompt in `data[0].revised_prompt` and the canonical `output_format`.
- JSON edits accept ordered `input_reference` or `images` entries with an `image_url`. Multipart edits accept repeated `image` or `image[]` file parts plus the same scalar settings. Up to 16 references are subject to the deployed count, byte and pixel budgets and the registered Worker capability. [Generic image edit limits](../../../../../docs/fern/pages/reference/api/image-edits.mdx)
- The local `seed` extension maps to `nvext.seed`. Supply either spelling. Candidate `i` uses `seed+i` (zero-based). Omit the seed for random sampling. Positive `partial_images`, URL delivery, PE, hosted file IDs and visible watermarks return client errors.

## Multiple candidates and streaming

Both endpoints accept `n=1..10` and default to one result. The Router preprocesses the edit references once, sends one candidate per Worker call and uses the number of admitted workers in the selected group to bound outstanding calls. A single TP2 Worker processes them in sequence. For PNG the combined output budget is 20 million pixels. For JPEG and WebP it is 80 million. Explicit dimensions count as `n × width × height`. Area presets use `n × preset area` before grid rounding.

The default synchronous response contains `data` in candidate order. A mixed batch returns HTTP 200 with an image or error per index. If all candidates fail, the response uses the first observed error status. With `stream=true`, the response is SSE and each completed image carries its full `b64_json`, `image_index`, actual `size` and `revised_prompt`. Event names start with `image_generation.` or `image_edit.`. The suffixes are `partial_succeeded`, `partial_failed`, and one terminal `completed` or `error`. Terminal events report counts. Dropping the connection cancels outstanding child calls through the request plane. Slow consumers apply backpressure as HTTP buffers fill.

## TP2 edit admission

[TP2 reference profile](tp2.json) targets a resident text encoder and sets the aggregate effective reference budget to 167,772,160 pixels. For a deployment with layer-wise text encoder offload, omit `max_effective_reference_pixels` from a copy, give it a distinct `id`, and mount that same copy on its Router and Worker. Both modes enforce geometry, original-size quotas and transport limits.

Use two H100 80GB HBM3 GPUs with vLLM-Omni 0.34.0, TP2 for DiT and the text encoder, one active request, AdaLN CPU offload and expandable segments. For the offloaded encoder, set diffusion offload mode to `layer` with component `text_encoder`. For the resident encoder, leave diffusion encoder offload unset. Pin the Worker image in the deployment manifest using `repository@sha256:<digest>`. The tested image digest is recorded in `tp2.json`. Mount the same profile on the Router and Worker and set `DYN_H3_EDIT_PROFILE` to its path in both processes. The Worker checks the runtime configuration before advertising its capability digest. Use the same edit configuration for all Workers serving a model ID. The Router selects workers by model ID and reference count. Each profiled Worker checks the digest attached to the request before loading references. Leaving the variable unset selects the generic image path.

### Reference handling

The Router accepts 1–16 ordered references with edges of 128–8192 pixels and a long-to-short ratio up to 4:1. Shape validation applies to edits and to generation requests containing references. Among references with both a ratio greater than 2:1 and a long edge greater than 4096, the first eight may keep their original size. Later references in that category are fitted to a long edge of 4096. For sixteen 8192×2048 inputs this gives eight original images and eight at 4096×1024, subject to byte limits.

The resident profile also sums the effective areas after geometry and byte fitting, using a proportional short edge clamped to 1024–2048. Inputs at the budget pass through. Above it the Router selects references for proportional reduction, giving preference to retaining the first reference and preserving upload order. The Worker checks the final decoded dimensions before inference.

### Transport and diagnostics

Configure a 64 MiB public HTTP body limit, a 96 MiB serialized internal request limit and a 128 MiB TCP request frame on both ends. Set `DYN_MM_MAX_FILE_SIZE_MB=64` and `DYN_MM_MAX_DATA_URL_MB=96` on the Worker. Configure decoded pixel limits of 67,108,864 per image and 1,073,741,824 per request. The Router resolves references, normalizes EXIF orientation and reserves wire space for every later image. Eligible files pass through byte-for-byte after header, dimensions and byte-budget checks. The Worker decodes their pixels before inference. The Router decodes pixels when it needs to transform an image. When fitting is required, the Router tries the planned dimensions before reducing the long edge. PNG preserves transparency and channel depth.

The preprocessing receipt in `X-Dingo-Image-Preprocessing` reports the profile, digest, tier, preprocessing time, and each image's original and final dimensions, orientation and action. Reasons include `wide_reference_quota`, `worker_byte_budget` and `total_reference_pixels`. The resident profile adds `effective_pixel_budget` with `limit`, `before` and `after`. Uploads above the byte limit return 413. Unsupported shapes return 422. A reference count above the serving group’s advertised limit returns 400. A profile mismatch on the Worker returns 503.

Each Router process can preprocess 16 H3 requests with references concurrently. Set `DYN_H3_EDIT_PREPROCESS_CONCURRENCY` to a positive integer to tune CPU and memory usage. Further edits wait for the next available slot and retain their parsed input while waiting. The slot covers reference fetching and normalization and is released before dispatch to a Worker. Plain text-to-image requests and other models bypass this queue.


## Optional text-to-image prompt expansion

Set `DYN_H3_PE_MODEL` on the frontend to the discovered PE Chat model ID, `DYN_H3_PE_PROMPT_DIR` to the release's `prompt/t2i` directory, and `DYN_H3_IMAGE_TOKENIZER_FILE` to the image model's `tokenizer/tokenizer.json`. Keep both models discoverable by this frontend. On the PE Worker, configure both the Dynamo qwen3 reasoning parser and the vLLM structured output reasoning parser. The original no-PE behavior above applies when the model variable is unset.

For text-only H3 generation with PE configured, omission or false for `disable_prompt_enhanced` enables one non-streaming Chat call per parent request. A true value skips it. Explicit user dimensions or proportions take precedence; otherwise the recommended ratio sets the dimensions (including with `aspect_ratio="auto"`). All candidates reuse the final caption; it is returned in `revised_prompt`. PE errors, truncation, invalid results and captions above 4096 image tokens terminate the request before image dispatch. Edit and reference-generation paths retain their original behavior.
