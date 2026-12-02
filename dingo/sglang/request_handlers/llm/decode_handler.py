# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import time
from typing import Any, AsyncGenerator, AsyncIterator, Dict, Mapping, Optional

import numpy as np
import sglang as sgl
import torch
from dynamo._core import Context
from dynamo.llm import HttpError
from dynamo.llm.exceptions import EngineShutdown, InvalidArgument
from PIL.Image import Image as PILImage
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

from dingo.common.backend import logprobs as _shared_logprobs
from dingo.common.constants import DisaggregationMode
from dingo.common.metadata_upload import MetadataUploader
from dingo.common.multimodal.image_loader import (
    ImageLoader,
    image_cache_scope_from_request,
)
from dingo.common.multimodal.video_loader import VideoLoader
from dingo.common.utils.engine_response import normalize_finish_reason
from dingo.sglang._compat import (
    cache_retention_ttl_s_kwargs,
    cache_salt_kwargs,
    filter_supported_async_generate_kwargs,
    prefill_dp_rank_kwargs,
    require_reasoning_kwargs,
    supports_external_mm_hashes,
)
from dingo.sglang._disagg import validate_disagg_parallel_sampling
from dingo.sglang.agent_session import agent_session_kwargs
from dingo.sglang.args import Config
from dingo.sglang.engine_generate import (
    build_native_generate_request,
    native_generate_payload,
    native_generate_stream,
    new_sglang_request_id,
)
from dingo.sglang.publisher import DynamoSglangPublisher
from dingo.sglang.request_handlers.handler_base import BaseWorkerHandler
from dingo.sglang.request_handlers.llm.mm_disagg_utils import (
    AUDIO_URL_KEY,
    IMAGE_URL_KEY,
    VIDEO_URL_KEY,
    build_disagg_mm_kwargs,
    engine_consumes_media,
    extract_media_urls,
    extract_mm_hashes,
    raise_client_media_error,
    raise_if_unextracted_multimodal,
    reject_unconsumed_media,
)
from dingo.sglang.request_utils import (
    request_cache_retention_ttl_s,
    request_cache_salt,
)
from dingo.sglang.thinking_budget import (
    apply_thinking_budget,
    thinking_budget_requested,
)

_SAMPLING_OPTION_FIELDS = (
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
)
BYPASS_REMOTE_PREFILL_ANNOTATION = "x-bypass-remote-prefill"
_MAX_ABORT_MESSAGE_LENGTH = 8192


def _raise_if_sglang_error(finish_reason: dict[str, Any]) -> None:
    """Propagate error-bearing aborts before their placeholder output is emitted."""
    if finish_reason.get("type") != "abort":
        return

    status_code = finish_reason.get("status_code")
    if status_code is None and finish_reason.get("err_type") is None:
        # SGLang also uses FINISH_ABORT for ordinary cancellation. Its default
        # message is "Aborted", but both error metadata fields are absent/null.
        return

    if (
        isinstance(status_code, bool)
        or not isinstance(status_code, int)
        or not 400 <= status_code < 600
    ):
        status_code = 500

    message = finish_reason.get("message")
    if not isinstance(message, str) or not message:
        message = "SGLang aborted the request with an error"
    message = message[:_MAX_ABORT_MESSAGE_LENGTH]

    if status_code == 400:
        # Explicit InvalidArgument keeps a client-visible validation message
        # through Dynamo's Python/Rust boundary. Generic HttpError messages are
        # diagnostic-only in the semantic error protocol.
        raise InvalidArgument(message)
    raise HttpError(status_code, message)


def _raise_if_conditional_disagg_bypass(request: Dict[str, Any]) -> None:
    if BYPASS_REMOTE_PREFILL_ANNOTATION not in (request.get("annotations") or []):
        return
    raise HttpError(
        400,
        f"Detected request annotation {BYPASS_REMOTE_PREFILL_ANNOTATION!r}, but "
        "SGLang backend does not support conditional disaggregation yet. "
        "Use vLLM or TensorRT-LLM for conditional disaggregation.",
    )


class FrontendDecodedVideo(np.ndarray, VideoDecoderWrapper):
    def __new__(
        cls, video_frames: Any, video_metadata: Dict[str, Any]
    ) -> "FrontendDecodedVideo":
        video = np.ascontiguousarray(video_frames).view(cls)
        duration = float(video_metadata.get("duration") or 0)
        source_fps = float(video_metadata.get("fps") or 0)
        # TODO: SGLang does not yet provide a model-independent contract for
        # pre-sampled video inputs with source frame indices and timestamps. Use the
        # effective FPS as a best-effort workaround until SGLang video processors can
        # preserve the supplied sampling metadata and skip redundant temporal sampling.
        effective_fps = len(video_frames) / duration if duration > 0 else source_fps
        frame_indices = video_metadata.get("frames_indices")
        if (
            source_fps > 0
            and frame_indices is not None
            and len(frame_indices) == len(video_frames)
            and len(frame_indices) > 1
        ):
            span_frames = float(frame_indices[-1]) - float(frame_indices[0])
            if span_frames > 0:
                effective_fps = (len(video_frames) - 1) * source_fps / span_frames
        video._avg_fps = effective_fps
        if video._avg_fps <= 0:
            raise ValueError("Frontend-decoded video metadata must contain a valid fps")
        return video

    def __init__(self, video_frames: Any, video_metadata: Dict[str, Any]):
        pass

    def __array_finalize__(self, source: Any) -> None:
        if source is not None:
            self._avg_fps = getattr(source, "_avg_fps", 0.0)

    @property
    def avg_fps(self) -> float:
        return self._avg_fps

    def get_frames_as_tensor(self, indices: list[int]):
        return torch.from_numpy(np.asarray(self)[indices])

    def get_frames_at(self, indices: list[int]):
        return np.asarray(self)[indices]

    def close(self) -> None:
        pass


def _as_sglang_video(frames: Any, metadata: Dict[str, Any]) -> FrontendDecodedVideo:
    """Expose transferred frames through SGLang's predecoded video contract."""
    return FrontendDecodedVideo(frames, metadata)


def _nvext_extra_field_requested(request: Dict[str, Any], field: str) -> bool:
    nvext = request.get("nvext")
    extra_args = request.get("extra_args") or {}
    extra_nvext = extra_args.get("nvext") if isinstance(extra_args, dict) else None

    for source in (nvext, extra_nvext):
        if not isinstance(source, dict):
            continue
        extra_fields = source.get("extra_fields")
        if isinstance(extra_fields, list) and field in extra_fields:
            return True
    return False


def _kv_cache_hit_engine_data(meta_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the final-chunk cache-hit report read by the KV router.

    SGLang reports one ``cached_tokens`` count per request, with any HiCache
    host hits folded in, so there is no per-tier split.
    """
    prompt_tokens = meta_info.get("prompt_tokens")
    if prompt_tokens is None:
        return {}
    return {
        "prompt_tokens": prompt_tokens,
        "reused_tokens": meta_info.get("cached_tokens") or 0,
    }


def _kv_cache_write_engine_data(meta_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the prefill cache-write receipt read by the response layer.

    The receipt is strictly the engine's own accounting: ``cached_tokens``
    (C, prefix hits), ``cache_write_tokens`` (W, page-aligned new insertions)
    and ``cache_write_ttl_s`` (a, post-precheck applied TTL; 0 = unprotected),
    all alongside ``prompt_tokens`` (P). All four must be non-negative
    integers with C+W <= P — a receipt that violates that identity cannot be
    billed and must not be surfaced. Any missing or malformed field means the
    engine reported nothing: this returns an empty dict so the HTTP layer
    emits no protection headers and no write accounting — never a zero-filled
    or request-TTL-derived substitute.
    """
    receipt: Dict[str, Any] = {}
    for field in (
        "prompt_tokens",
        "cached_tokens",
        "cache_write_tokens",
        "cache_write_ttl_s",
    ):
        value = meta_info.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return {}
        receipt[field] = value
    if (
        receipt["cached_tokens"] + receipt["cache_write_tokens"]
        > receipt["prompt_tokens"]
    ):
        return {}
    return receipt

def _mm_prompt_token_engine_data(meta_info: Mapping[str, Any]) -> Dict[str, Any]:
    """Build the multimodal prompt-token report read by the frontend.

    SGLang populates ``meta_info.image/audio/video_tokens`` only for requests
    that actually consumed media (computed on prefill and transferred to
    decode in PD mode). These counts cannot ride ``completion_usage``:
    dynamo-protocols' PromptTokensDetails keeps only cached_tokens and
    audio_tokens, so an image_tokens field there would be dropped at the Rust
    boundary. The frontend reads them from ``engine_data`` and maps them into
    the final sglext/usage view; strictly engine-reported integers, absent
    fields emit nothing.
    """
    engine_data: Dict[str, Any] = {}
    for field in ("image_tokens", "audio_tokens", "video_tokens"):
        value = meta_info.get(field)
        if type(value) is int and value >= 0:
            engine_data[field] = value
    return engine_data


async def _map_client_media_errors(stream: AsyncIterator[Any]) -> AsyncGenerator[Any, None]:
    """Map deterministic client media failures in an engine stream to
    public ``InvalidArgument``; propagate everything else unchanged.

    SGLang loads and validates media inside the engine stream (before the
    first output frame), so a bad video URL or undecodable container aborts
    the stream with the loader's own error. Keeping that error's client
    verdict (4xx) requires mapping it here rather than letting the worker
    boundary degrade it to a generic 500.
    """
    try:
        async for item in stream:
            yield item
    except InvalidArgument:
        raise
    except Exception as exc:
        raise_client_media_error(exc)
        raise


def _has_parallel_prefix_warmup(sampling_params: Any) -> bool:
    """Whether SGLang caches the prompt with a zero-token request before sampling.

    For n > 1 every sample's cached_tokens then includes that warm-up hit, so
    none of them measures reuse from before the request.
    """
    if isinstance(sampling_params, list):
        sampling_params = sampling_params[0] if sampling_params else {}
    if not isinstance(sampling_params, Mapping):
        return False
    return (sampling_params.get("n") or 1) > 1


def _sampling_option_params(values: Dict[str, Any]) -> Dict[str, Any]:
    """Extract sampling options that SGLang accepts as sampling params."""
    params = {field: values.get(field) for field in _SAMPLING_OPTION_FIELDS}
    if values.get("seed") is not None:
        params["sampling_seed"] = values.get("seed")
    return params


def _preprocessed_stop_sampling_params(
    stop_conditions: Dict[str, Any],
    *,
    allow_string_stops: bool = True,
) -> Dict[str, Any]:
    """Map Dynamo stop conditions to SGLang sampling parameters.

    Anthropic ``stop_sequences`` is normalized to ``stop_conditions.stop`` by
    the frontend. Keep that string stop list intact when handing the request to
    SGLang; otherwise only max-token/EOS conditions reach the engine and the
    requested sequence is generated instead of terminating the request.
    """
    params: Dict[str, Any] = {}

    if allow_string_stops:
        stop = stop_conditions.get("stop")
        if isinstance(stop, str):
            if stop:
                params["stop"] = stop
        elif (
            isinstance(stop, list)
            and stop
            and all(isinstance(item, str) for item in stop)
        ):
            # Defensive Moonshot alignment: current frontends drop empty
            # string stops in `extract_stop_conditions`, but N-2 mixed-version
            # frontends may still send them, and "" would match at position 0
            # in SGLang's ``stop_str in tail_str``. Keep non-empty content
            # and order; an all-empty list means "no stop".
            strings = [item for item in stop if item]
            if strings:
                params["stop"] = strings

    hidden_stop_token_ids = stop_conditions.get("stop_token_ids_hidden") or []
    plain_stop_token_ids = stop_conditions.get("stop_token_ids") or []
    stop_token_ids = list(set(hidden_stop_token_ids).union(plain_stop_token_ids))
    if stop_token_ids:
        params["stop_token_ids"] = stop_token_ids

    return params


def _ordered_cancellation_request_id(
    request_id: str,
    sampling_params: Any,
    *,
    supported: bool,
    batched: bool = False,
) -> str | None:
    """Use pre-output cancellation only when SGLang preserves the submitted ID."""
    if not supported or batched:
        return None
    if isinstance(sampling_params, list):
        sampling_params = sampling_params[0] if sampling_params else {}
    if isinstance(sampling_params, Mapping):
        sample_count = sampling_params.get("n") or 1
        beam_width = sampling_params.get("beam_width") or 1
        # SGLang parallel sampling replaces normalized ``rid_<index>`` values
        # with unrelated UUIDs before scheduler dispatch. Until SGLang exposes
        # a group abort API, the submitted ID cannot order a safe exact abort.
        if sample_count > 1 and beam_width <= 1:
            return None
    return request_id


def _native_payload_is_batched(native_payload: Mapping[str, Any]) -> bool:
    for field in ("prompt", "text"):
        if isinstance(native_payload.get(field), list):
            return True
    input_ids = native_payload.get("input_ids")
    if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], list):
        return True
    input_embeds = native_payload.get("input_embeds")
    return bool(
        isinstance(input_embeds, list)
        and input_embeds
        and isinstance(input_embeds[0], list)
        and input_embeds[0]
        and isinstance(input_embeds[0][0], list)
    )


def _native_session_request_id(
    native_payload: Mapping[str, Any], context_id: str
) -> str | None:
    """Preserve the public node ID used by SGLang session continuations."""
    if native_payload.get("session_params") is None:
        return None
    request_id = native_payload.get("rid")
    if request_id is None or request_id == "":
        return context_id
    if not isinstance(request_id, str):
        raise ValueError("native SGLang session requests require a scalar rid")
    return request_id


def _public_native_response_id(
    engine_response_id: Any,
    response_index: Any,
    internal_request_id: str | None,
    response_request_id: str | list[str] | None,
) -> Any:
    """Map only response IDs derived from Dynamo's submitted SGLang ID."""
    if not isinstance(engine_response_id, str) or not isinstance(
        internal_request_id, str
    ):
        return engine_response_id
    if engine_response_id == internal_request_id:
        return (
            response_request_id
            if isinstance(response_request_id, str)
            else engine_response_id
        )
    if (
        not isinstance(response_index, int)
        or isinstance(response_index, bool)
        or response_index < 0
        or engine_response_id != f"{internal_request_id}_{response_index}"
    ):
        return engine_response_id
    if isinstance(response_request_id, str):
        return f"{response_request_id}_{response_index}"
    if (
        isinstance(response_request_id, list)
        and response_index < len(response_request_id)
        and isinstance(response_request_id[response_index], str)
    ):
        return response_request_id[response_index]
    return engine_response_id


def _user_stop_token_ids(request: Dict[str, Any]) -> set[int]:
    stop_conditions = request.get("stop_conditions")
    if isinstance(stop_conditions, dict):
        return {
            token_id
            for token_id in (stop_conditions.get("stop_token_ids") or [])
            if isinstance(token_id, int) and not isinstance(token_id, bool)
        }

    stop = request.get("stop")
    if isinstance(stop, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in stop
    ):
        return set(stop)

    return {
        token_id
        for token_id in (request.get("stop_token_ids") or [])
        if isinstance(token_id, int) and not isinstance(token_id, bool)
    }


def _include_stop_str_in_output(request: Dict[str, Any]) -> bool:
    sampling_options = request.get("sampling_options")
    if isinstance(sampling_options, dict):
        value = sampling_options.get("include_stop_str_in_output")
    else:
        value = request.get("include_stop_str_in_output")
    return value is True


def _suppressed_stop_token_ids(request: Dict[str, Any]) -> set[int]:
    """Return engine-generated system stop IDs that must never reach clients."""
    stop_conditions = request.get("stop_conditions") or {}
    if not isinstance(stop_conditions, dict):
        return set()

    return {
        token_id
        for token_id in (stop_conditions.get("stop_token_ids_hidden") or [])
        if isinstance(token_id, int) and not isinstance(token_id, bool)
    }


def _stop_strings(request: Dict[str, Any]) -> set[str]:
    if _include_stop_str_in_output(request):
        return set()

    stop_conditions = request.get("stop_conditions")
    stop = (
        stop_conditions.get("stop")
        if isinstance(stop_conditions, dict)
        else request.get("stop")
    )
    if isinstance(stop, str):
        return {stop} if stop else set()
    if isinstance(stop, list):
        return {item for item in stop if isinstance(item, str) and item}
    return set()


def _trailing_stop_prefix_len(text: str, stop_strings: set[str]) -> int:
    if not text or not stop_strings:
        return 0
    max_len = min(len(text), max(len(stop) for stop in stop_strings))
    for suffix_len in range(max_len, 0, -1):
        suffix = text[-suffix_len:]
        if any(stop.startswith(suffix) for stop in stop_strings):
            return suffix_len
    return 0


def _remove_suppressed_stop_tokens(
    output_ids: list[int],
    matched: Any,
    suppressed_stop_token_ids: set[int] | None,
) -> tuple[list[int], int]:
    if not output_ids or not suppressed_stop_token_ids:
        return output_ids, 0

    if isinstance(matched, int) and not isinstance(matched, bool):
        matched_ids = [matched]
    elif isinstance(matched, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in matched
    ):
        matched_ids = matched
    else:
        return output_ids, 0

    if (
        matched_ids
        and all(token_id in suppressed_stop_token_ids for token_id in matched_ids)
        and len(output_ids) >= len(matched_ids)
        and output_ids[-len(matched_ids) :] == matched_ids
    ):
        return output_ids[: -len(matched_ids)], len(matched_ids)

    return output_ids, 0


def _split_trailing_suppressed_stop_tokens(
    output_ids: list[int],
    suppressed_stop_token_ids: set[int] | None,
) -> tuple[list[int], list[int]]:
    if not output_ids or not suppressed_stop_token_ids:
        return output_ids, []

    split_at = len(output_ids)
    while split_at > 0 and output_ids[split_at - 1] in suppressed_stop_token_ids:
        split_at -= 1
    return output_ids[:split_at], output_ids[split_at:]


def _openai_stop_sampling_params(request: Dict[str, Any]) -> Dict[str, Any]:
    stop = request.get("stop")
    if isinstance(stop, str):
        # An empty scalar is an invalid stop, not a constraint (Moonshot
        # filters it server-side); drop it rather than hand "" to SGLang,
        # where ``stop_str in tail_str`` would match at position 0.
        return {"stop": stop} if stop else {}
    if isinstance(stop, list):
        if stop and all(
            isinstance(item, int) and not isinstance(item, bool) for item in stop
        ):
            return {"stop_token_ids": stop}
        if stop and all(isinstance(item, str) for item in stop):
            # Same Moonshot alignment as the Rust path: empty-string entries
            # are invalid entries to ignore; non-empty sequences keep their
            # content and order. An all-empty list means "no stop".
            strings = [item for item in stop if item]
            if strings:
                return {"stop": strings}
            return {}

    stop_token_ids = [
        token_id
        for token_id in (request.get("stop_token_ids") or [])
        if isinstance(token_id, int) and not isinstance(token_id, bool)
    ]
    if stop_token_ids:
        return {"stop_token_ids": stop_token_ids}
    return {}


def _extract_sglang_stop_reason(
    finish_reason: Dict[str, Any] | None,
    user_stop_token_ids: set[int] | None = None,
) -> Any | None:
    """Extract SGLang's matched stop value for Dynamo's stop_reason field."""

    if not finish_reason:
        return None

    matched = finish_reason.get("matched")
    if isinstance(matched, bool):
        return None
    if isinstance(matched, str):
        return matched
    if isinstance(matched, int):
        if user_stop_token_ids is not None and matched not in user_stop_token_ids:
            return None
        return matched
    if isinstance(matched, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in matched
    ):
        if user_stop_token_ids is not None and any(
            item not in user_stop_token_ids for item in matched
        ):
            return None
        return matched

    return None


class DecodeWorkerHandler(BaseWorkerHandler):
    """Handler for decode workers in both aggregated and disaggregated serving modes."""

    def __init__(
        self,
        engine: sgl.Engine,
        config: Config,
        publisher: Optional[DynamoSglangPublisher] = None,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
        enable_frontend_decoding: bool = False,
        first_token_source: Any | None = None,
    ) -> None:
        """Initialize decode worker handler.

        Args:
            engine: The SGLang engine instance.
            config: SGLang and Dynamo configuration.
            publisher: Metrics publisher for the worker.
            shutdown_event: Optional event to signal shutdown.
            generate_endpoint: The endpoint handle for discovery registration.
            enable_frontend_decoding: If True, multimodal media arrives as
                ``Decoded`` variants over NIXL RDMA from the Rust frontend
                and must be read before passing to SGLang.
                Off by default; the worker keeps the URL-string fast path.
            first_token_source: Endpoint-scoped prefill-completion source.
        """
        super().__init__(
            engine,
            config,
            publisher,
            generate_endpoint,
            shutdown_event,
        )
        # Resolve the optional return_routed_experts kwarg once. Gating on the
        # opt-in flag avoids sending the kwarg on sglang builds whose
        # Engine.async_generate does not declare it (notably the deepseek_v4
        # branch). Doing this at init keeps the per-request hot path free of
        # signature inspection.
        self._routed_experts_kwargs: Dict[str, Any] = (
            self._resolve_routed_experts_kwargs(self.engine, self.config.server_args)
        )
        self._enable_frontend_decoding = enable_frontend_decoding
        self._first_token_source = first_token_source
        self._image_loader: Optional[ImageLoader] = None
        self._video_loader: Optional[VideoLoader] = None
        if self._enable_frontend_decoding:
            # Lazy-inits a NIXL connector internally for Decoded variants.
            self._image_loader = ImageLoader(enable_frontend_decoding=True)
            self._video_loader = VideoLoader(enable_frontend_decoding=True)
        self._mm_hashes_supported: bool = self._resolve_mm_hashes_supported(self.engine)
        if self.serving_mode == DisaggregationMode.DECODE:
            logging.info(
                "Decode worker handler initialized (disaggregated decode mode)"
            )
        else:
            mode = "frontend-decoded" if self._enable_frontend_decoding else "standard"
            logging.info(f"Decode worker handler initialized (aggregated mode, {mode})")

    @staticmethod
    def _resolve_routed_experts_kwargs(engine: Any, server_args: Any) -> Dict[str, Any]:
        """Resolve the return_routed_experts kwarg for this engine.

        Returns ``{"return_routed_experts": True}`` only when the user opted in
        via ``enable_return_routed_experts=True`` AND the engine's
        ``async_generate`` signature declares the kwarg. Returns ``{}`` for the
        default-off path and for sglang builds that do not declare the kwarg
        (e.g. the ``deepseek_v4`` branch).
        """
        if not getattr(server_args, "enable_return_routed_experts", False):
            return {}
        return filter_supported_async_generate_kwargs(
            engine, {"return_routed_experts": True}
        )

    @staticmethod
    def _resolve_mm_hashes_supported(engine: Any) -> bool:
        """Prepare caller hashes when engine.async_generate accepts them.

        Older builds (and forks lacking the interop patch) raise TypeError if
        we pass it. Supported releases accept it but may apply the hash after
        constructing padded multimodal IDs; the compatibility helper repairs
        that derived data once per tokenized request.
        """
        return supports_external_mm_hashes(engine)

    def _metadata_uploader_from_request(
        self, request: Dict[str, Any]
    ) -> MetadataUploader | None:
        if not getattr(getattr(self.config, "dynamo_args", None), "enable_rl", False):
            return None
        return MetadataUploader.from_backend_request(request)

    def cleanup(self) -> None:
        """Shutdown the engine and cleanup resources."""
        super().cleanup()
        self.engine.shutdown()
        logging.info("Engine shutdown")

    def _build_sampling_params(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Build sampling params from request format.

        Args:
            request: Request dict in either token-based or OpenAI format.

        Returns:
            Dict of sampling parameters for SGLang engine.
        """
        if not self.use_sglang_tokenizer:
            # Token-based request format
            sampling_opts = request.get("sampling_options", {})
            stop_conditions = request.get("stop_conditions", {})
            sglang_has_tokenizer = not getattr(
                self.config.server_args, "skip_tokenizer_init", False
            )

            _hidden = stop_conditions.get("stop_token_ids_hidden") or []
            _plain = stop_conditions.get("stop_token_ids") or []
            _merged = list(set(_hidden).union(_plain))
            stop_token_ids = _merged if _merged else None
            # A tokenizer-free SGLang rejects positive min_new_tokens. Let
            # Dynamo's decoder enforce the floor and keep the engine running so
            # it cannot stop before Dynamo reaches it.
            min_tokens = stop_conditions.get("min_tokens")
            hold_engine_open = bool(
                min_tokens
                and min_tokens > 0
                and self.config.server_args.skip_tokenizer_init
            )
            if hold_engine_open:
                stop_token_ids = None

            param_mapping = {
                "n": sampling_opts.get("n"),
                "max_new_tokens": stop_conditions.get("max_tokens"),
                "min_new_tokens": None if hold_engine_open else min_tokens,
                "ignore_eos": True
                if hold_engine_open
                else stop_conditions.get("ignore_eos"),
                "no_stop_trim": sampling_opts.get("include_stop_str_in_output"),
                **(
                    {"stop_token_ids": None}
                    if hold_engine_open
                    else _preprocessed_stop_sampling_params(
                        stop_conditions, allow_string_stops=sglang_has_tokenizer
                    )
                ),
                **_sampling_option_params(sampling_opts),
                **self._get_guided_decoding_params(
                    sampling_opts.get("guided_decoding")
                ),
            }
        else:
            # OpenAI request format
            param_mapping = {
                "n": request.get("n"),
                "max_new_tokens": request.get("max_tokens"),
                "min_new_tokens": request.get("min_tokens"),
                "ignore_eos": request.get("ignore_eos"),
                "no_stop_trim": request.get("include_stop_str_in_output"),
                **_sampling_option_params(request),
                **_openai_stop_sampling_params(request),
                **self._get_guided_decoding_params(request.get("guided_decoding")),
            }

        # Keep max_new_tokens even when None — SGLang treats None as "generate
        # until EOS/context-length" whereas omitting it triggers a default of 128.
        keep_if_none = {"max_new_tokens"}
        sampling_params = {
            k: v for k, v in param_mapping.items() if v is not None or k in keep_if_none
        }
        return apply_thinking_budget(
            request,
            sampling_params,
            self.config.server_args,
            engine=getattr(self, "engine", None),
        )

    @staticmethod
    def _build_logprob_kwargs(request: Dict[str, Any]) -> Dict[str, Any]:
        return _shared_logprobs.build_sglang_logprob_kwargs(
            request.get("output_options", {}) or {},
            allow_top_logprobs=_shared_logprobs.sglang_top_logprobs_allowed(),
        )

    @staticmethod
    def _extract_logprobs(
        meta_info: Dict[str, Any],
        *,
        return_tokens_as_token_ids: bool = False,
    ) -> tuple:
        return _shared_logprobs.extract_from_sglang_meta(
            meta_info,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
            incremental=True,
        )

    def _native_generate_stream(
        self,
        request: Dict[str, Any],
        native_payload: Mapping[str, Any],
        input_param: Dict[str, Any],
        context: Context,
        sglang_request_id: str,
        priority: int | None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Build and dispatch one native SGLang request."""
        raise_if_unextracted_multimodal(request)
        input_ids = input_param.get("input_ids")
        if not isinstance(input_ids, list):
            raise ValueError("native SGLang Generate requires token input")

        bootstrap_info: dict[str, Any] = {}
        if self.serving_mode == DisaggregationMode.DECODE:
            bootstrap_info = request.get("bootstrap_info") or {}
            if not bootstrap_info:
                raise RuntimeError(
                    "bootstrap_info is required for disaggregated decode but was not provided"
                )

        routing = request.get("routing") or {}
        native_request = build_native_generate_request(
            native_payload,
            input_ids=input_ids,
            request_id=sglang_request_id,
            priority=self._priority_kwargs(priority).get("priority"),
            bootstrap_host=bootstrap_info.get("bootstrap_host"),
            bootstrap_port=bootstrap_info.get("bootstrap_port"),
            bootstrap_room=bootstrap_info.get("bootstrap_room"),
            external_trace_header=(
                context.trace_headers() if self.enable_trace else None
            ),
            routed_dp_rank=routing.get("dp_rank"),
            prefill_dp_rank=routing.get("prefill_dp_rank"),
            lora_path=self._resolve_lora(request),
            cache_salt=request_cache_salt(request),
        )
        return native_generate_stream(self.engine, native_request)

    @property
    def _reports_kv_cache_hit(self) -> bool:
        # Disaggregated decode copies the prefill worker's cached_tokens into its
        # own meta_info, so only the prefill attempt reports cache reuse.
        return self.serving_mode != DisaggregationMode.DECODE

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate response in aggregated or disaggregated mode.

        Args:
            request: Request dict with input and sampling parameters.
            context: Context object for cancellation handling.

        Yields:
            Response dicts with token_ids or OpenAI-formatted chunks.

        Raises:
            RuntimeError: If no bootstrap info received from prefill worker.
        """
        if self.serving_mode == DisaggregationMode.DECODE:
            validate_disagg_parallel_sampling(request)
        logging.debug(f"New Request ID: {context.id()}")
        routing = request.get("routing") or {}
        if self._first_token_source is not None:
            self._first_token_source.bind(context, routing.get("dp_rank"))
        _raise_if_conditional_disagg_bypass(request)
        sglang_request_id = new_sglang_request_id()
        input_param = self._get_input_param(request)
        priority = (request.get("routing") or {}).get("priority")
        native_payload = native_generate_payload(request)
        native_session_request_id = None
        if native_payload is not None:
            native_session_request_id = _native_session_request_id(
                native_payload, context.id()
            )
            if native_session_request_id is not None:
                sglang_request_id = native_session_request_id
        logging.info(
            "Submitted SGLang Request ID: %s, Context: %s",
            sglang_request_id,
            context.id(),
        )
        if native_payload is not None:
            submitted_request_id = _ordered_cancellation_request_id(
                sglang_request_id,
                native_payload.get("sampling_params"),
                supported=(
                    getattr(self, "_supports_ordered_cancellation", False)
                    # Session node IDs are caller-visible. Waiting for SGLang's
                    # response avoids aborting an unrelated request if a caller
                    # reuses an active node ID.
                    and native_session_request_id is None
                ),
                batched=_native_payload_is_batched(native_payload),
            )
            stream = self._native_generate_stream(
                request,
                native_payload,
                input_param,
                context,
                sglang_request_id,
                priority,
            )
            async for output in self._process_native_generate_stream(
                stream,
                context,
                submitted_request_id=submitted_request_id,
                internal_request_id=sglang_request_id,
                response_request_id=native_payload.get("rid") or context.id(),
                report_kv_cache_hit=not _has_parallel_prefix_warmup(
                    native_payload.get("sampling_params")
                ),
                report_kv_cache_write=True,
            ):
                yield output
            return

        priority_kwargs = self._priority_kwargs(priority)
        sampling_params = self._build_sampling_params(request)
        thinking_budget = sampling_params.get("custom_params", {}).get(
            "thinking_budget"
        )
        if thinking_budget is not None:
            logging.debug("SGLang thinking budget configured: %s", thinking_budget)
        submitted_request_id = _ordered_cancellation_request_id(
            sglang_request_id,
            sampling_params,
            supported=getattr(self, "_supports_ordered_cancellation", False),
        )
        logprob_kwargs = self._build_logprob_kwargs(request)
        metadata_uploader = self._metadata_uploader_from_request(request)

        output_options = request.get("output_options", {})
        return_tokens_as_token_ids = bool(
            output_options.get("return_tokens_as_token_ids")
        )
        continuous_usage_stats = output_options.get("continuous_usage_stats", False)
        user_stop_token_ids = _user_stop_token_ids(request)
        suppressed_stop_token_ids = _suppressed_stop_token_ids(request)

        lora_path = self._resolve_lora(request)
        if lora_path:
            logging.debug(f"Request {context.id()} will use LoRA adapter: {lora_path}")

        if self.serving_mode == DisaggregationMode.DECODE:
            raise_if_unextracted_multimodal(request)
            reject_unconsumed_media(
                request, consumes_media=engine_consumes_media(self.engine)
            )

            # Check if bootstrap_info is pre-computed in the request (from frontend)
            bootstrap_info = request.get("bootstrap_info")

            if not bootstrap_info:
                raise RuntimeError(
                    "bootstrap_info is required for disaggregated decode but was not provided"
                )

            logging.debug(
                f"Using bootstrap_info: "
                f"host={bootstrap_info['bootstrap_host']}, "
                f"port={bootstrap_info['bootstrap_port']}, "
                f"room={bootstrap_info['bootstrap_room']}"
            )

            trace_header = context.trace_headers() if self.enable_trace else None

            # Extract dp_rank from routing info (set by KV router)
            routing = request.get("routing") or {}
            dp_rank = routing.get("dp_rank")

            # Decode re-extracts the media so its token layout matches prefill's
            # and the transferred KV lines up.
            decode_mm_kwargs = build_disagg_mm_kwargs(request)

            decode = await self.engine.async_generate(
                **input_param,
                **decode_mm_kwargs,
                **cache_salt_kwargs(self.engine, request_cache_salt(request)),
                **cache_retention_ttl_s_kwargs(
                    self.engine, request_cache_retention_ttl_s(request)
                ),
                sampling_params=sampling_params,
                stream=True,
                **require_reasoning_kwargs(
                    self.engine,
                    request,
                    thinking_budget_requested=thinking_budget_requested(request),
                ),
                **self._routed_experts_kwargs,
                bootstrap_host=bootstrap_info["bootstrap_host"],
                bootstrap_port=bootstrap_info["bootstrap_port"],
                bootstrap_room=bootstrap_info["bootstrap_room"],
                **prefill_dp_rank_kwargs(self.engine, routing.get("prefill_dp_rank")),
                external_trace_header=trace_header,
                rid=sglang_request_id,
                data_parallel_rank=dp_rank,
                lora_path=lora_path,
                **logprob_kwargs,
                **priority_kwargs,
                **agent_session_kwargs(self.engine, request),
            )
            if not self.use_sglang_tokenizer:
                async for out in self._process_token_stream(
                    decode,
                    context,
                    return_tokens_as_token_ids,
                    user_stop_token_ids=user_stop_token_ids,
                    suppressed_stop_token_ids=suppressed_stop_token_ids,
                    metadata_uploader=metadata_uploader,
                    submitted_request_id=submitted_request_id,
                    report_kv_cache_hit=not _has_parallel_prefix_warmup(
                        sampling_params
                    ),
                    continuous_usage_stats=continuous_usage_stats,
                ):
                    yield out
            else:
                async for out in self._process_text_stream(
                    decode,
                    context,
                    request=request,
                    user_stop_token_ids=user_stop_token_ids,
                    metadata_uploader=metadata_uploader,
                    submitted_request_id=submitted_request_id,
                ):
                    yield out
        else:
            raise_if_unextracted_multimodal(request)
            reject_unconsumed_media(
                request, consumes_media=engine_consumes_media(self.engine)
            )

            # Extract media URLs for multimodal requests. SGLang's mm_data_processor
            # handles loading/preprocessing, and the scheduler does vision encoding.
            mm_data = request.get("multi_modal_data", {})
            audio_data = extract_media_urls(mm_data, AUDIO_URL_KEY)
            image_data: list[str] | list[PILImage] | None
            video_data: list[str] | list[FrontendDecodedVideo] | None
            if self._enable_frontend_decoding:
                # Invariant from __init__: _image_loader is non-None iff
                # _enable_frontend_decoding is True. Assert narrows the
                # Optional for the type checker without runtime branching.
                assert self._image_loader is not None
                image_items = mm_data.get(IMAGE_URL_KEY) or []
                if image_items:
                    image_data = await self._image_loader.load_image_batch(
                        image_items,
                        cache_scope=image_cache_scope_from_request(request),
                    )
                else:
                    image_data = None

                video_items = mm_data.get(VIDEO_URL_KEY) or []
                if video_items:
                    assert self._video_loader is not None
                    decoded_videos = await self._video_loader.load_video_batch(
                        video_items
                    )
                    video_data = [
                        _as_sglang_video(frames, metadata)
                        for frames, metadata in decoded_videos
                    ]
                else:
                    video_data = None
            else:
                image_data = extract_media_urls(mm_data, IMAGE_URL_KEY)
                video_data = extract_media_urls(mm_data, VIDEO_URL_KEY)

            trace_header = context.trace_headers() if self.enable_trace else None

            # Extract dp_rank from routing info (set by KV router)
            routing = request.get("routing") or {}
            dp_rank = routing.get("dp_rank")

            mm_hashes_kwargs: Dict[str, Any] = {}
            if self._mm_hashes_supported:
                forwarded = extract_mm_hashes(request)
                if forwarded is not None:
                    mm_hashes_kwargs["mm_hashes"] = forwarded

            agg = await self.engine.async_generate(
                **input_param,
                **cache_salt_kwargs(self.engine, request_cache_salt(request)),
                **cache_retention_ttl_s_kwargs(
                    self.engine, request_cache_retention_ttl_s(request)
                ),
                image_data=image_data,
                audio_data=audio_data,
                video_data=video_data,
                sampling_params=sampling_params,
                stream=True,
                **require_reasoning_kwargs(
                    self.engine,
                    request,
                    thinking_budget_requested=thinking_budget_requested(request),
                ),
                **self._routed_experts_kwargs,
                **mm_hashes_kwargs,
                external_trace_header=trace_header,
                rid=sglang_request_id,
                data_parallel_rank=dp_rank,
                lora_path=lora_path,
                **logprob_kwargs,
                **priority_kwargs,
                **agent_session_kwargs(self.engine, request),
            )
            if not self.use_sglang_tokenizer:
                async for out in self._process_token_stream(
                    agg,
                    context,
                    return_tokens_as_token_ids,
                    user_stop_token_ids=user_stop_token_ids,
                    suppressed_stop_token_ids=suppressed_stop_token_ids,
                    metadata_uploader=metadata_uploader,
                    submitted_request_id=submitted_request_id,
                    report_kv_cache_hit=not _has_parallel_prefix_warmup(
                        sampling_params
                    ),
                    report_kv_cache_write=True,
                    continuous_usage_stats=continuous_usage_stats,
                ):
                    yield out
            else:
                async for out in self._process_text_stream(
                    agg,
                    context,
                    request=request,
                    user_stop_token_ids=user_stop_token_ids,
                    metadata_uploader=metadata_uploader,
                    submitted_request_id=submitted_request_id,
                ):
                    yield out

    async def _process_native_generate_stream(
        self,
        stream_source: AsyncIterator[Dict[str, Any]],
        context: Context,
        submitted_request_id: str | None = None,
        internal_request_id: str | None = None,
        response_request_id: str | list[str] | None = None,
        report_kv_cache_hit: bool = True,
        report_kv_cache_write: bool = False,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Forward opaque SGLang chunks while retaining engine cancellation."""
        request_id_future: asyncio.Future[str] = asyncio.Future()
        request_ids: set[str] = set()
        first_output_seen = False
        async with self._cancellation_monitor(
            request_id_future,
            context,
            submitted_request_id,
            request_ids=request_ids,
        ) as cancellation_task:
            async for chunk in self._stream_until_cancelled(
                stream_source, cancellation_task
            ):
                native_response = chunk["engine_data"]["sglang_response"]
                output = chunk
                meta_info = native_response.get("meta_info", {})
                sglang_request_id = meta_info.get("id")
                if sglang_request_id:
                    request_ids.add(sglang_request_id)
                    if not request_id_future.done():
                        request_id_future.set_result(sglang_request_id)
                        logging.debug(f"New SGLang Request ID: {sglang_request_id}")
                    if meta_info.get("finish_reason"):
                        request_ids.discard(sglang_request_id)
                if context.is_stopped():
                    if submitted_request_id is None:
                        self._abort_requests(request_ids, context)
                    continue
                if not first_output_seen and (
                    native_response.get("output_ids") or native_response.get("text")
                ):
                    first_output_seen = True
                    context.notify_first_token()
                if response_request_id is not None and isinstance(meta_info, dict):
                    engine_response_id = meta_info.get("id")
                    public_response_id = _public_native_response_id(
                        engine_response_id,
                        native_response.get("index"),
                        internal_request_id,
                        response_request_id,
                    )
                    if public_response_id != engine_response_id:
                        public_response = {
                            **native_response,
                            "meta_info": {**meta_info, "id": public_response_id},
                        }
                        output = {
                            **chunk,
                            "engine_data": {
                                **chunk["engine_data"],
                                "sglang_response": public_response,
                            },
                        }
                if report_kv_cache_write and isinstance(meta_info, dict):
                    # Same receipt contract as the token stream: the router
                    # reads engine_data.kv_cache_write; the native response
                    # keeps only sglang_response for the client.
                    kv_cache_write = _kv_cache_write_engine_data(meta_info)
                    if kv_cache_write:
                        output = {
                            **output,
                            "engine_data": {
                                **output["engine_data"],
                                "kv_cache_write": kv_cache_write,
                            },
                        }
                if (
                    report_kv_cache_hit
                    and self._reports_kv_cache_hit
                    and isinstance(meta_info, dict)
                    and meta_info.get("finish_reason")
                ):
                    # Native Generate is routed too; the frontend forwards only
                    # sglang_response, so this sibling key stays router-only.
                    kv_cache_hit = _kv_cache_hit_engine_data(meta_info)
                    if kv_cache_hit:
                        output = {
                            **output,
                            "engine_data": {
                                **output["engine_data"],
                                "kv_cache_hit": kv_cache_hit,
                            },
                        }
                if not context.is_stopped():
                    yield output

    async def _process_token_stream(
        self,
        stream_source: AsyncIterator[Dict[str, Any]],
        context: Context,
        return_tokens_as_token_ids: bool = False,
        user_stop_token_ids: set[int] | None = None,
        suppressed_stop_token_ids: set[int] | None = None,
        metadata_uploader: MetadataUploader | None = None,
        submitted_request_id: str | None = None,
        report_kv_cache_hit: bool = True,
        report_kv_cache_write: bool = False,
        continuous_usage_stats: bool = False,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Process token-based stream output.

        With stream_output=True (enforced by Dynamo), SGLang sends disjoint segments
        containing only new tokens since the last output. We pass these through directly.

        Args:
            stream_source: Async generator from engine.async_generate.
            context: Context object for cancellation handling.
            continuous_usage_stats: Emit engine cumulative usage on every update,
                including updates whose tokens are buffered as possible stops.

        Yields:
            Dict with token_ids and optional finish_reason.
        """
        # Use Future pattern for request ID - will be set when first response arrives
        request_id_future: asyncio.Future[str] = asyncio.Future()
        # Launcher-enforced incremental output aligns token IDs and logprobs.
        pending_stop_tokens_per_choice: dict[int, list[int]] = {}
        pending_log_probs_per_choice: dict[int, list[Any]] = {}
        pending_top_logprobs_per_choice: dict[int, list[Any]] = {}
        # Keep the latest cache breakdown per choice for the terminal chunk,
        # and expose it on intermediate chunks only in continuous-usage mode.
        cached_tokens_details_per_choice: dict[int, dict[str, Any]] = {}
        # Emit the first valid receipt once per choice, even on a tokenless frame.
        cache_write_reported: set[int] = set()
        cached_tokens_per_choice: dict[int, int] = {}
        request_ids: set[str] = set()
        first_output_seen = False
        async with self._cancellation_monitor(
            request_id_future,
            context,
            submitted_request_id,
            request_ids=request_ids,
        ) as cancellation_task:
            # SGLang loads media inside this stream, before any output frame;
            # deterministic client media failures must keep the loader's 4xx
            # verdict instead of surfacing as a generic 500.
            stream_source = _map_client_media_errors(stream_source)
            async for res in self._stream_until_cancelled(
                stream_source, cancellation_task
            ):

                meta_info = res.get("meta_info", {})
                sglang_request_id = meta_info.get("id")
                if sglang_request_id:
                    request_ids.add(sglang_request_id)
                    if not request_id_future.done():
                        request_id_future.set_result(sglang_request_id)
                        logging.debug(f"New SGLang Request ID: {sglang_request_id}")
                    if meta_info.get("finish_reason"):
                        request_ids.discard(sglang_request_id)
                if context.is_stopped():
                    if submitted_request_id is None:
                        # A choice's first chunk can arrive after the monitor fired.
                        self._abort_requests(request_ids, context)
                    continue

                # SGLang omits index for non-n/legacy chunks; treat those as
                # choice 0 while preserving explicit indices for n>1.
                output_idx = res.get("index") or 0

                # Capture SGLang's per-dimension cache hit breakdown. SGLang
                # populates this on every chunk once the radix-tree lookup is
                # known; keep the latest per choice for usage-bearing chunks.
                # Requested via return_cached_tokens_details (sglang patch
                # forces it on for all requests).
                cached_tokens_details = meta_info.get("cached_tokens_details")
                if isinstance(cached_tokens_details, dict):
                    cached_tokens_details_per_choice[output_idx] = cached_tokens_details
                cached_tokens = meta_info.get("cached_tokens")
                if continuous_usage_stats:
                    if cached_tokens is not None:
                        cached_tokens_per_choice[output_idx] = cached_tokens
                    else:
                        cached_tokens = cached_tokens_per_choice.get(output_idx)

                out: dict[str, Any] = {"index": output_idx}
                finish_reason = meta_info["finish_reason"]
                if finish_reason:
                    shutdown_abort = finish_reason.get("type") == "abort"
                    if (
                        shutdown_abort
                        and self.shutdown_event
                        and self.shutdown_event.is_set()
                    ):
                        raise EngineShutdown(
                            "Engine was shut down during token generation"
                        )
                    _raise_if_sglang_error(finish_reason)
                    out["finish_reason"] = normalize_finish_reason(
                        finish_reason["type"]
                    )
                    stop_reason = _extract_sglang_stop_reason(
                        finish_reason, user_stop_token_ids
                    )
                    if stop_reason is not None:
                        out["stop_reason"] = stop_reason

                # Token IDs are deltas, but engine usage is already cumulative.
                # Missing intermediate counters must not become invented zeros.
                has_usage = (
                    meta_info.get("prompt_tokens") is not None
                    and meta_info.get("completion_tokens") is not None
                )
                cache_write_receipt = None
                if report_kv_cache_write and output_idx not in cache_write_reported:
                    cache_write_receipt = _kv_cache_write_engine_data(meta_info) or None
                # The receipt chunk also carries the Chat-usage view of the
                # engine's cached_tokens so the response layer sees C on the
                # same early chunk as W and the applied TTL. Only the early
                # (non-terminal) receipt chunk adds this; the terminal chunk
                # keeps its original usage semantics untouched.
                early_receipt_chunk = not finish_reason and cache_write_receipt is not None
                usage_chunk = (
                    finish_reason or continuous_usage_stats or early_receipt_chunk
                )
                if has_usage and usage_chunk:
                    input_tokens = meta_info["prompt_tokens"]
                    completion_tokens = meta_info["completion_tokens"]
                    prefill_prompt_tokens_details = None
                    if cached_tokens is not None and (
                        continuous_usage_stats or cached_tokens > 0
                    ):
                        prefill_prompt_tokens_details = {"cached_tokens": cached_tokens}
                    elif early_receipt_chunk:
                        prefill_prompt_tokens_details = {
                            "cached_tokens": cache_write_receipt["cached_tokens"]
                        }
                    out["completion_usage"] = {
                        "prompt_tokens": input_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": input_tokens + completion_tokens,
                        "prompt_tokens_details": prefill_prompt_tokens_details,
                    }

                # With stream_output=True, output_ids contains only new tokens (disjoint).
                raw_output_ids = list(res.get("output_ids", []))
                if raw_output_ids and not first_output_seen:
                    first_output_seen = True
                    context.notify_first_token()
                log_probs = None
                top_logprobs = None
                if metadata_uploader is None:
                    log_probs, top_logprobs = self._extract_logprobs(
                        meta_info,
                        return_tokens_as_token_ids=return_tokens_as_token_ids,
                    )
                    # Advance over SGLang's original segment even if a hidden
                    # stop suffix is buffered or suppressed before emission.

                output_ids = pending_stop_tokens_per_choice.pop(output_idx, [])
                output_ids.extend(raw_output_ids)

                pending_log_probs = pending_log_probs_per_choice.pop(output_idx, None)
                if pending_log_probs is not None:
                    log_probs = pending_log_probs + list(log_probs or [])
                elif log_probs is not None:
                    log_probs = list(log_probs)

                pending_top_logprobs = pending_top_logprobs_per_choice.pop(
                    output_idx, None
                )
                if pending_top_logprobs is not None:
                    top_logprobs = pending_top_logprobs + list(top_logprobs or [])
                elif top_logprobs is not None:
                    top_logprobs = list(top_logprobs)

                matched = finish_reason.get("matched") if finish_reason else None
                output_ids, removed_count = _remove_suppressed_stop_tokens(
                    output_ids, matched, suppressed_stop_token_ids
                )
                if removed_count:
                    if log_probs is not None:
                        log_probs = log_probs[:-removed_count]
                    if top_logprobs is not None:
                        top_logprobs = top_logprobs[:-removed_count]
                elif not finish_reason:
                    output_ids, pending_stop_tokens = (
                        _split_trailing_suppressed_stop_tokens(
                            output_ids, suppressed_stop_token_ids
                        )
                    )
                    if pending_stop_tokens:
                        pending_stop_tokens_per_choice[output_idx] = pending_stop_tokens
                        if log_probs is not None:
                            pending_log_probs_per_choice[output_idx] = log_probs[
                                -len(pending_stop_tokens) :
                            ]
                            log_probs = log_probs[: -len(pending_stop_tokens)]
                        if top_logprobs is not None:
                            pending_top_logprobs_per_choice[output_idx] = top_logprobs[
                                -len(pending_stop_tokens) :
                            ]
                            top_logprobs = top_logprobs[: -len(pending_stop_tokens)]

                # Preserve real usage even when a possible stop suffix hides
                # every token. Legacy streams still wait for visible output.
                if (
                    not output_ids
                    and not finish_reason
                    and "completion_usage" not in out
                    and cache_write_receipt is None
                ):
                    continue

                out["token_ids"] = output_ids
                if log_probs is not None:
                    out["log_probs"] = log_probs
                if top_logprobs is not None:
                    out["top_logprobs"] = top_logprobs

                engine_data: dict[str, Any] = dict(res.get("engine_data") or {})
                routed_experts = meta_info.get("routed_experts")
                if routed_experts is not None and metadata_uploader is None:
                    engine_data["routed_experts"] = routed_experts
                if report_kv_cache_write and cache_write_receipt is not None:
                    # Aggregated serving: the receipt rides exactly one chunk —
                    # the earliest for this choice — so the HTTP layer can emit
                    # protection headers before the first SSE event and any
                    # consumer can take it exactly once without summing across
                    # chunks. The receipt was validated and latched above;
                    # absent engine fields latch and emit nothing.
                    engine_data["kv_cache_write"] = cache_write_receipt
                    cache_write_reported.add(output_idx)
                if (
                    finish_reason or continuous_usage_stats
                ) and output_idx in cached_tokens_details_per_choice:
                    out_cache_details = cached_tokens_details_per_choice[output_idx]
                    engine_data["cached_tokens_details"] = out_cache_details
                    if finish_reason:
                        cached_tokens_details_per_choice.pop(output_idx)
                if finish_reason or continuous_usage_stats:
                    # Multimodal prompt-token counts ride the same frames as
                    # the other usage details; like cached_tokens_details they
                    # are per-prompt (input side) and therefore not per-choice.
                    mm_prompt_tokens = _mm_prompt_token_engine_data(meta_info)
                    if mm_prompt_tokens:
                        engine_data.update(mm_prompt_tokens)
                if engine_data:
                    out["engine_data"] = engine_data
                if finish_reason:
                    prompt_payload = (
                        _shared_logprobs.extract_prompt_logprobs_from_sglang_meta(
                            meta_info
                        )
                    )
                    if prompt_payload is not None and metadata_uploader is None:
                        engine_data["prompt_logprobs"] = prompt_payload
                    # Router-facing, so kept even when metadata is uploaded instead.
                    kv_cache_hit = (
                        _kv_cache_hit_engine_data(meta_info)
                        if report_kv_cache_hit and self._reports_kv_cache_hit
                        else {}
                    )
                    if kv_cache_hit:
                        engine_data["kv_cache_hit"] = kv_cache_hit
                    cached_tokens_per_choice.pop(output_idx, None)
                    if metadata_uploader is not None:
                        try:
                            await metadata_uploader.upload_choice(output_idx, meta_info)
                        finally:
                            meta_info.clear()
                        if (
                            shutdown_abort
                            and self.shutdown_event
                            and self.shutdown_event.is_set()
                        ):
                            raise EngineShutdown(
                                "Engine was shut down during token generation"
                            )
                elif metadata_uploader is not None:
                    meta_info.clear()
                if engine_data:
                    out["engine_data"] = engine_data
                if not context.is_stopped():
                    yield out

    async def _process_text_stream(
        self,
        stream_source: AsyncGenerator[Dict[str, Any], None],
        context: Context,
        request: Dict[str, Any] | None = None,
        user_stop_token_ids: set[int] | None = None,
        metadata_uploader: MetadataUploader | None = None,
        submitted_request_id: str | None = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Process text-based stream output in OpenAI format.

        Args:
            stream_source: Async generator from engine.async_generate.
            context: Context object for cancellation handling.

        Yields:
            OpenAI-formatted chat completion chunk dicts.
        """
        request = request or {}
        stop_strings = _stop_strings(request)
        # SGLang text chunks are cumulative per choice. Keep independent text
        # offsets so interleaved n>1 choices do not compute deltas from each
        # other's previous text.
        text_counts_per_choice: dict[int, int] = {}
        text_per_choice: dict[int, str] = {}

        # Use Future pattern for request ID - will be set when first response arrives
        request_id_future: asyncio.Future[str] = asyncio.Future()
        request_ids: set[str] = set()
        first_output_seen = False
        async with self._cancellation_monitor(
            request_id_future,
            context,
            submitted_request_id,
            request_ids=request_ids,
        ) as cancellation_task:
            # Same client-media mapping as the token stream: the engine loads
            # media inside this stream, before any output frame.
            stream_source = _map_client_media_errors(stream_source)
            async for res in self._stream_until_cancelled(
                stream_source, cancellation_task
            ):
                meta_info = res.get("meta_info", {})
                sglang_request_id = meta_info.get("id")
                if sglang_request_id:
                    request_ids.add(sglang_request_id)
                    if not request_id_future.done():
                        request_id_future.set_result(sglang_request_id)
                        logging.debug(f"New SGLang Request ID: {sglang_request_id}")
                    if meta_info.get("finish_reason"):
                        request_ids.discard(sglang_request_id)
                if context.is_stopped():
                    if submitted_request_id is None:
                        self._abort_requests(request_ids, context)
                    continue

                # Check cancellation before yielding to allow proper cleanup.
                # This lets SGLang proceed to the second token generation, which will
                # async context switch and allow the abort monitor to signal cancellation.
                # The loop should exit by itself when context.is_stopped() returns True.

                # Same defaulting as token mode: non-n chunks are choice 0.
                index = res.get("index") or 0

                # Dynamo forces incremental_streaming_output=True, so SGLang
                # has already produced the client-facing disjoint text delta.
                # Its default detokenizer also buffers and trims stop markers.
                text = res.get("text", "")
                if getattr(
                    self.config.server_args, "incremental_streaming_output", True
                ):
                    text = text_per_choice.get(index, "") + text
                text_per_choice[index] = text

                finish_reason = meta_info["finish_reason"]
                if finish_reason:
                    # Keep shutdown aborts retryable by the frontend.
                    shutdown_abort = finish_reason.get("type") == "abort"
                    if (
                        shutdown_abort
                        and self.shutdown_event
                        and self.shutdown_event.is_set()
                    ):
                        raise EngineShutdown(
                            "Engine was shut down during token generation"
                        )
                    _raise_if_sglang_error(finish_reason)
                    finish_reason_type = normalize_finish_reason(finish_reason["type"])
                else:
                    finish_reason_type = None
                if res.get("output_ids") and not first_output_seen:
                    first_output_seen = True
                    context.notify_first_token()
                next_count = len(text)
                count = text_counts_per_choice.get(index, 0)
                visible_text_len = next_count
                matched = finish_reason.get("matched") if finish_reason else None
                if (
                    isinstance(matched, str)
                    and matched in stop_strings
                    and text.endswith(matched)
                ):
                    visible_text_len = len(text) - len(matched)
                elif not finish_reason:
                    visible_text_len -= _trailing_stop_prefix_len(text, stop_strings)

                delta = text[count:visible_text_len] if visible_text_len > count else ""

                choice_data = {
                    "index": index,
                    "delta": {"role": "assistant", "content": delta},
                    "finish_reason": finish_reason_type,
                }
                stop_reason = _extract_sglang_stop_reason(
                    finish_reason, user_stop_token_ids
                )

                response = {
                    "id": context.id(),
                    "created": int(time.time()),
                    "choices": [choice_data],
                    "model": self.config.server_args.served_model_name,
                    "object": "chat.completion.chunk",
                }
                response_nvext: dict[str, Any] = {}
                if stop_reason is not None and _nvext_extra_field_requested(
                    request, "stop_reason"
                ):
                    response_nvext["stop_reason"] = stop_reason
                routed_experts = meta_info.get("routed_experts")
                if routed_experts is not None and metadata_uploader is None:
                    # sglang >= 0.5.11 base64-encodes routed_experts upstream.
                    response_nvext["routed_experts"] = routed_experts
                if finish_reason and metadata_uploader is not None:
                    try:
                        await metadata_uploader.upload_choice(index, meta_info)
                    finally:
                        meta_info.clear()
                    if (
                        shutdown_abort
                        and self.shutdown_event
                        and self.shutdown_event.is_set()
                    ):
                        raise EngineShutdown(
                            "Engine was shut down during token generation"
                        )
                elif metadata_uploader is not None:
                    meta_info.clear()
                if response_nvext:
                    response["nvext"] = response_nvext
                if not context.is_stopped():
                    yield response
                text_counts_per_choice[index] = visible_text_len
