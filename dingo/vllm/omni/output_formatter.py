# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Modality-specific output formatters for vLLM-Omni.

Extracted from OmniHandler and AudioGenerationHandler so that any consumer
(aggregated handler, disaggregated router, test harness) can format engine
output without creating an engine or loading model weights.
"""

import asyncio
import base64
import json
import logging
import time
import uuid
from io import BytesIO
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
import torch

from dingo.common.protocols.audio_protocol import AudioData, NvAudioSpeechResponse
from dingo.common.protocols.image_protocol import ImageData, NvImagesResponse
from dingo.common.protocols.video_protocol import NvVideosResponse, VideoData
from dingo.common.storage import upload_to_fs
from dingo.common.utils.engine_response import normalize_finish_reason
from dingo.common.utils.output_modalities import RequestType
from dingo.common.utils.video_utils import normalize_video_frames
from dingo.common.video_encoding import VideoEncoder, frame_conversion_workers
from dingo.common.video_result_file import BINARY_RESULT_WRITER, read_mp4_frame_count
from dingo.vllm.omni.minimax_h3_timings import extract_model_execution

logger = logging.getLogger(__name__)


def get_text_request_output(stage_output: Any) -> Any:
    """Return legacy nested or 0.31 flattened RequestOutput content."""
    request_output = getattr(stage_output, "request_output", None)
    if request_output is not None:
        return request_output
    if hasattr(stage_output, "outputs"):
        return stage_output
    return None


class TextFormatter:
    """Formats LLM text output as OpenAI chat completion chunks."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name

    def format(
        self,
        request_output: Any,
        request_id: str,
        *,
        previous_text: str = "",
    ) -> Dict[str, Any] | None:
        if not request_output.outputs:
            return _error_chunk(request_id, self._model_name, "No outputs from engine")

        output = request_output.outputs[0]
        delta_text = output.text[len(previous_text) :]

        chunk: Dict[str, Any] = {
            "id": request_id,
            "created": int(time.time()),
            "object": "chat.completion.chunk",
            "model": self._model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": delta_text},
                    "finish_reason": (
                        normalize_finish_reason(output.finish_reason)
                        if output.finish_reason
                        else None
                    ),
                }
            ],
        }

        if output.finish_reason:
            chunk["usage"] = _build_completion_usage(request_output)

        return chunk


class DiffusionFormatter:
    """Formats diffusion output (images/video frames) for the frontend.

    Handles both image and video. Older vllm-omni reports "image" for video;
    0.29 also reports the explicit final_output_type="video".
    """

    def __init__(
        self,
        model_name: str,
        media_fs: Any,
        media_http_url: Optional[str],
        default_fps: int = 16,
    ) -> None:
        self._model_name = model_name
        self._media_fs = media_fs
        self._media_http_url = media_http_url
        self._default_fps = default_fps
        self._video_encoder = VideoEncoder(frame_conversion_workers())

    def close(self) -> None:
        self._video_encoder.close()

    async def format(
        self, stage_output: Any, request_id: str, *, request_type: Any, **ctx: Any
    ) -> Dict[str, Any] | None:
        images = (
            stage_output.images if hasattr(stage_output, "images") else stage_output
        )
        if not images:
            return None

        if request_type == RequestType.VIDEO_GENERATION:
            preencoded = (
                isinstance(images, list)
                and len(images) == 1
                and isinstance(images[0], (bytes, bytearray))
            )
            audio, audio_sample_rate = (
                (None, None) if preencoded else self._extract_audio(stage_output)
            )
            sr_service_s = self._extract_ic_service_seconds(stage_output)
            return await self._encode_video(
                images,
                request_id,
                fps=ctx.get("fps", self._default_fps),
                response_format=ctx.get("response_format"),
                output_format=ctx.get("output_format"),
                audio=audio,
                audio_sample_rate=audio_sample_rate,
                model_execution=extract_model_execution(
                    getattr(stage_output, "stage_durations", None)
                ),
                **({"sr_service_s": sr_service_s} if sr_service_s is not None else {}),
            )
        return await self._encode_image(
            images,
            request_id,
            request_type=request_type,
            response_format=ctx.get("response_format"),
        )

    @staticmethod
    def _extract_audio(stage_output: Any) -> tuple[Any, Optional[int]]:
        """Extract audio tensor and sample rate from stage_output.multimodal_output.

        vLLM-Omni's diffusion post-process returns a dict-like
        ``multimodal_output`` containing the generated audio and its sample
        rate. Returns ``(None, None)`` when the stage produced no audio, so the
        caller falls back to the audio-less MP4 path.
        """
        mm_output = getattr(stage_output, "multimodal_output", None)
        if not isinstance(mm_output, dict):
            request_output = getattr(stage_output, "request_output", None)
            if request_output is not None:
                mm_output = getattr(request_output, "multimodal_output", None)
        if not isinstance(mm_output, dict):
            return None, None

        audio = mm_output.get("audio")
        if audio is None:
            return None, None

        metadata = mm_output.get("metadata")
        audio_metadata = metadata.get("audio") if isinstance(metadata, dict) else None
        for candidate in (
            mm_output.get("audio_sample_rate"),
            mm_output.get("sr"),
            audio_metadata.get("sample_rate")
            if isinstance(audio_metadata, dict)
            else None,
        ):
            if candidate is None:
                continue
            if hasattr(candidate, "item"):
                candidate = candidate.item()
            try:
                value = int(candidate)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return audio, value
        logger.warning(
            "Audio output did not include a sample rate; falling back to 24000 Hz"
        )
        return audio, 24000

    @staticmethod
    def _extract_ic_service_seconds(stage_output: Any) -> Optional[float]:
        """Return stage generation seconds when an IC pipeline returns pre-encoded MP4."""
        mm_output = getattr(stage_output, "multimodal_output", None)
        if not isinstance(mm_output, dict):
            return None
        metadata = mm_output.get("metadata")
        if not isinstance(metadata, dict) or "minimax_h3_ic" not in metadata:
            return None
        metrics = getattr(stage_output, "metrics", None)
        if isinstance(metrics, dict):
            stage_metrics = metrics.get("stage_metrics")
            if isinstance(stage_metrics, dict):
                stage0 = stage_metrics.get("0") or stage_metrics.get(0)
                if isinstance(stage0, dict):
                    gen_ms = stage0.get("stage_gen_time_ms")
                    if isinstance(gen_ms, (int, float)) and gen_ms >= 0:
                        return float(gen_ms) / 1000.0
        return None

    async def _encode_video(
        self,
        images: list,
        request_id: str,
        fps: int,
        response_format: Optional[str] = None,
        output_format: Optional[str] = None,
        audio: Any = None,
        audio_sample_rate: Optional[int] = None,
        model_execution: Optional[Dict[str, Any]] = None,
        sr_service_s: Optional[float] = None,
    ) -> Dict[str, Any] | None:
        output_format = output_format or "mp4"
        response_format = response_format or "url"
        if response_format not in ("url", "b64_json"):
            raise ValueError(
                f"Unsupported response_format: {response_format!r}; expected 'url' or 'b64_json'"
            )
        if output_format != "mp4":
            raise ValueError(
                f"Unsupported output_format: {output_format!r}; only 'mp4' is supported"
            )
        try:
            start_time = time.time()
            output_started = time.perf_counter()
            stages: Dict[str, float] = {}
            binary_writer = BINARY_RESULT_WRITER.get()

            if (
                isinstance(images, list)
                and len(images) == 1
                and isinstance(images[0], (bytes, bytearray))
            ):
                video_bytes = bytes(images[0])
                if len(video_bytes) < 12 or video_bytes[4:8] != b"ftyp":
                    raise ValueError("Pre-encoded video payload must be a valid MP4")
                frame_count = (
                    await asyncio.to_thread(read_mp4_frame_count, video_bytes)
                    if binary_writer is not None or response_format == "b64_json"
                    else None
                )
            else:
                frame_list = normalize_video_frames(images)

                encode_kwargs: Dict[str, Any] = {
                    "video_codec_options": {"preset": "ultrafast", "threads": "0"},
                }
                if audio is not None:
                    if audio_sample_rate is None or audio_sample_rate <= 0:
                        raise ValueError(
                            "audio_sample_rate must be a positive integer when audio "
                            "is provided"
                        )
                    encode_kwargs["audio"] = audio
                    encode_kwargs["audio_sample_rate"] = audio_sample_rate

                # vllm-omni's _encode_video_bytes muxes H.264 video and (optional)
                # AAC audio into an MP4 byte string. It handles the conversion from
                # normalized frame tensors to the byte format expected by the
                # frontend, including audio sample rate negotiation for AAC encoding.
                from vllm_omni.entrypoints.openai import video_api_utils
                from vllm_omni.entrypoints.openai.serving_video import (
                    OmniOpenAIServingVideo,
                )

                normalized = OmniOpenAIServingVideo._normalize_video_outputs(frame_list)
                if len(normalized) != 1:
                    raise ValueError(
                        f"Expected exactly one video, got {len(normalized)}; "
                        f"video encoding requires a single normalized video tensor"
                    )

                stages["output_normalize_s"] = time.perf_counter() - output_started
                submitted = time.perf_counter()

                def encode():
                    began = time.perf_counter()
                    stages["encode_queue_s"] = began - submitted
                    try:
                        encoded = self._video_encoder.encode(
                            video_api_utils, normalized[0], fps=fps, **encode_kwargs
                        )
                        count = (
                            read_mp4_frame_count(encoded)
                            if binary_writer is not None or response_format == "b64_json"
                            else None
                        )
                        return encoded, count
                    finally:
                        stages["encode_work_s"] = time.perf_counter() - began

                video_bytes, frame_count = await asyncio.to_thread(encode)
                stages["encode_resume_s"] = max(
                    0.0,
                    time.perf_counter()
                    - submitted
                    - stages["encode_queue_s"]
                    - stages["encode_work_s"],
                )

            frame_metadata = (
                {"output_num_frames": frame_count} if frame_count is not None else {}
            )
            sr_timings_field = (
                {
                    "super_resolution_timings": {
                        "schema_version": 1,
                        "unit": "seconds",
                        "stages": {"service": sr_service_s},
                    }
                }
                if sr_service_s is not None
                else {}
            )

            if binary_writer is not None:
                artifact = await binary_writer.write(video_bytes)
                stages.update(binary_writer.stage_durations)
                stages["output_total_s"] = time.perf_counter() - output_started
                logger.info(
                    "video_output_timing request_id=%s stages=%s",
                    request_id,
                    json.dumps(stages, sort_keys=True),
                )
                return {
                    "id": request_id,
                    "object": "video",
                    "model": self._model_name,
                    "status": "completed",
                    "progress": 100,
                    "data": [{"output_format": "mp4", "artifact": artifact}],
                    "inference_time_s": time.time() - start_time,
                    "stage_durations": stages,
                    **frame_metadata,
                    **sr_timings_field,
                    **({"model_execution": model_execution} if model_execution else {}),
                }
            if response_format == "b64_json":
                video_data = VideoData(
                    output_format=output_format,
                    b64_json=base64.b64encode(video_bytes).decode("utf-8"),
                )
            else:
                video_url = await upload_to_fs(
                    self._media_fs,
                    f"videos/{request_id}.{output_format}",
                    video_bytes,
                    self._media_http_url,
                )
                video_data = VideoData(output_format=output_format, url=video_url)

            response = NvVideosResponse(
                id=request_id,
                object="video",
                model=self._model_name,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=[video_data],
                inference_time_s=time.time() - start_time,
            ).model_dump()
            if model_execution:
                response["model_execution"] = model_execution
            if sr_timings_field:
                response.update(sr_timings_field)
            if response_format == "b64_json":
                response.update(frame_metadata)
            return response
        except Exception as e:
            logger.error("Failed to encode video for request %s: %s", request_id, e)
            return NvVideosResponse(
                id=request_id,
                object="video",
                model=self._model_name,
                status="failed",
                progress=0,
                created=int(time.time()),
                data=[],
                error=str(e),
            ).model_dump()

    async def _encode_image(
        self,
        images: list,
        request_id: str,
        *,
        request_type: Any,
        response_format: Optional[str] = None,
    ) -> Dict[str, Any] | None:
        if not images:
            return _error_chunk(request_id, self._model_name, "No images generated")

        data_urls = await self._prepare_images(images, request_id, response_format)

        if request_type == RequestType.CHAT_COMPLETION:
            return {
                "id": request_id,
                "created": int(time.time()),
                "object": "chat.completion.chunk",
                "model": self._model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": [
                                {"type": "image_url", "image_url": {"url": u}}
                                for u in data_urls
                            ],
                        },
                        "finish_reason": "stop",
                    }
                ],
            }

        if request_type == RequestType.IMAGE_GENERATION:
            image_data_list = []
            for data_url in data_urls:
                if response_format == "url":
                    image_data_list.append(ImageData(url=data_url))
                elif response_format == "b64_json" or response_format is None:
                    b64 = (
                        data_url.split(",", 1)[1]
                        if data_url.startswith("data:")
                        else data_url
                    )
                    image_data_list.append(ImageData(b64_json=b64))
                else:
                    raise ValueError(f"Invalid response format: {response_format}")
            return NvImagesResponse(
                created=int(time.time()), data=image_data_list
            ).model_dump()

        return None

    async def _prepare_images(
        self, images: list, request_id: str, response_format: Optional[str] = None
    ) -> list:
        outlist = []
        for img in images:
            buf = BytesIO()
            img.save(buf, format="PNG")
            image_bytes = buf.getvalue()
            if response_format == "url":
                url = await upload_to_fs(
                    self._media_fs,
                    f"images/{request_id}/{uuid.uuid4()}.png",
                    image_bytes,
                    self._media_http_url,
                )
                outlist.append(url)
            elif response_format == "b64_json" or response_format is None:
                outlist.append(
                    f"data:image/png;base64,{base64.b64encode(image_bytes).decode()}"
                )
            else:
                raise ValueError(f"Invalid response format: {response_format}")
        return outlist


class AudioFormatter:
    """Formats audio multimodal_output → NvAudioSpeechResponse."""

    def __init__(
        self, model_name: str, media_fs: Any, media_http_url: Optional[str]
    ) -> None:
        self._model_name = model_name
        self._media_fs = media_fs
        self._media_http_url = media_http_url
        self._AudioData = AudioData  # stored for use in format()

    async def format(
        self, stage_output: Any, request_id: str, **ctx: Any
    ) -> Dict[str, Any] | None:
        mm_output = (
            stage_output.multimodal_output
            if hasattr(stage_output, "multimodal_output")
            else stage_output
        )
        if not mm_output:
            return self._error_response(request_id, "No audio generated")

        response_format = ctx.get("response_format")
        output_format = ctx.get("output_format")
        speed = ctx.get("speed", 1.0)

        try:
            start_time = time.time()
            audio_np, sample_rate = self._extract_audio_tensor(mm_output)

            encode_fmt = "wav" if output_format is None else output_format
            assert encode_fmt is not None
            audio_bytes, media_type = await asyncio.to_thread(
                self._encode_audio, audio_np, sample_rate, encode_fmt, speed
            )

            logger.info(
                "Audio encoded for request %s: %d samples, sr=%d, %d bytes %s",
                request_id,
                len(audio_np),
                sample_rate,
                len(audio_bytes),
                encode_fmt,
            )

            if response_format == "url":
                ext = encode_fmt if encode_fmt != "opus" else "ogg"
                url = await upload_to_fs(
                    self._media_fs,
                    f"audios/{request_id}/{uuid.uuid4()}.{ext}",
                    audio_bytes,
                    self._media_http_url,
                )
                audio_data_obj = self._AudioData(output_format=encode_fmt, url=url)
            else:
                audio_data_obj = self._AudioData(
                    output_format=encode_fmt,
                    b64_json=base64.b64encode(audio_bytes).decode(),
                )

            return NvAudioSpeechResponse(
                id=request_id,
                object="audio.speech",
                model=self._model_name,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=[audio_data_obj],
                inference_time_s=time.time() - start_time,
            ).model_dump()

        except Exception as e:
            logger.error("Failed to process audio for request %s: %s", request_id, e)
            return self._error_response(request_id, str(e))

    def _extract_audio_tensor(self, mm_output: Dict[str, Any]) -> tuple:
        audio_key = "audio" if "audio" in mm_output else "model_outputs"
        audio_val = mm_output.get(audio_key)
        if audio_val is None:
            raise ValueError(
                f"No audio data in multimodal_output. Keys: {list(mm_output.keys())}"
            )

        if isinstance(audio_val, list):
            audio_val = torch.cat(audio_val, dim=-1)

        if hasattr(audio_val, "float"):
            audio_np = audio_val.float().detach().cpu().numpy()
        elif isinstance(audio_val, np.ndarray):
            audio_np = audio_val.astype(np.float32)
        else:
            audio_np = np.array(audio_val, dtype=np.float32)

        if audio_np.ndim > 1:
            audio_np = audio_np.squeeze()

        sr_raw = mm_output.get("sr", 24000)
        if isinstance(sr_raw, list):
            sr_raw = sr_raw[-1] if sr_raw else 24000
        sample_rate = sr_raw.item() if hasattr(sr_raw, "item") else int(sr_raw)

        return audio_np, sample_rate

    def _encode_audio(
        self, audio_np: Any, sample_rate: int, fmt: str = "wav", speed: float = 1.0
    ) -> tuple:
        if speed != 1.0:
            try:
                import librosa

                audio_np = librosa.effects.time_stretch(y=audio_np, rate=speed)
            except ImportError:
                logger.warning("librosa not installed, ignoring speed adjustment")

        fmt = (fmt or "wav").lower()
        format_map = {
            "wav": ("WAV", "audio/wav", {}),
            "pcm": ("RAW", "audio/pcm", {"subtype": "PCM_16"}),
            "flac": ("FLAC", "audio/flac", {}),
            "mp3": ("MP3", "audio/mpeg", {}),
            "aac": ("AAC", "audio/aac", {}),
            "opus": ("OGG", "audio/ogg", {"subtype": "OPUS"}),
        }

        if fmt not in format_map:
            logger.warning("Unsupported format '%s', defaulting to wav", fmt)
            fmt = "wav"

        sf_format, media_type, kwargs = format_map[fmt]

        buf = BytesIO()
        sf.write(buf, audio_np, sample_rate, format=sf_format, **kwargs)
        return buf.getvalue(), media_type

    def _error_response(self, request_id: str, error: str) -> Dict[str, Any]:
        return NvAudioSpeechResponse(
            id=request_id,
            model=self._model_name,
            status="failed",
            created=int(time.time()),
            error=error,
        ).model_dump()


def _error_chunk(
    request_id: str, model_name: str, error_message: str
) -> Dict[str, Any]:
    """Error response in OpenAI chat.completion.chunk format."""
    return {
        "id": request_id,
        "created": int(time.time()),
        "object": "chat.completion.chunk",
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": f"Error: {error_message}"},
                "finish_reason": "error",
            }
        ],
    }


def _build_completion_usage(request_output: Any) -> Dict[str, Any]:
    """Build completion usage stats from a vLLM RequestOutput."""
    prompt_tokens = (
        len(request_output.prompt_token_ids)
        if getattr(request_output, "prompt_token_ids", None)
        else None
    )
    completion_tokens = len(request_output.outputs[0].token_ids)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (
            prompt_tokens + completion_tokens if prompt_tokens is not None else None
        ),
        "prompt_tokens_details": (
            {"cached_tokens": num_cached}
            if (num_cached := getattr(request_output, "num_cached_tokens", None))
            else None
        ),
    }


class OutputFormatter:
    """Dispatches raw engine output to modality-specific formatters.

    Shared by OmniHandler (aggregated) and any future disaggregated router.
    """

    def __init__(
        self,
        model_name: str,
        media_fs: Any = None,
        media_http_url: Optional[str] = None,
        default_fps: int = 16,
    ) -> None:
        diffusion = DiffusionFormatter(
            model_name, media_fs, media_http_url, default_fps
        )
        self._formatters: Dict[str, Any] = {
            "text": TextFormatter(model_name),
            "image": diffusion,
            "video": diffusion,
            "audio": AudioFormatter(model_name, media_fs, media_http_url),
        }

    def close(self) -> None:
        self._formatters["video"].close()

    async def format(
        self,
        stage_output: Any,
        request_id: str,
        *,
        request_type: Any = None,
        **ctx: Any,
    ) -> Dict[str, Any] | None:
        fmt_type = getattr(stage_output, "final_output_type", None)
        formatter = self._formatters.get(fmt_type) if fmt_type else None
        if formatter is None:
            return None

        # Omni 0.31 is itself a RequestOutput; older versions wrap one.
        if fmt_type == "text":
            ro = get_text_request_output(stage_output)
            if ro is None:
                return None
            return formatter.format(
                ro, request_id, previous_text=ctx.get("previous_text", "")
            )

        return await formatter.format(
            stage_output, request_id, request_type=request_type, **ctx
        )
