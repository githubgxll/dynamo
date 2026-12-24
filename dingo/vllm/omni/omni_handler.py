# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
import random
from dingo.common.video_worker_error import classify_worker_error

from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, Optional, Union, cast

import PIL.Image
from fsspec.implementations.dirfs import DirFileSystem
from vllm.sampling_params import SamplingParams
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

from dynamo._core import Context
from dingo.common.multimodal import ImageLoader
from dingo.common.protocols.audio_protocol import NvCreateAudioSpeechRequest
from dingo.common.protocols.image_protocol import ImageNvExt, NvCreateImageRequest
from dingo.common.protocols.video_protocol import NvCreateVideoRequest, VideoNvExt
from dingo.common.utils.output_modalities import RequestType, parse_request_type
from dingo.common.utils.video_utils import compute_num_frames, parse_size
from dynamo.llm.exceptions import EngineShutdown
from dingo.vllm.omni.audio_handler import AudioGenerationHandler
from dingo.vllm.omni.base_handler import BaseOmniHandler
from dingo.vllm.omni.output_formatter import OutputFormatter, get_text_request_output
from dingo.vllm.omni.request_adapters import (
    create_request_adapter,
    request_adapter_scope,
)
from dingo.vllm.omni.utils import (
    build_image_generation_prompt,
    image_generation_negative_prompt_from_request,
    image_generation_sampling_overrides,
    image_generation_size_from_request,
)

logger = logging.getLogger(__name__)

DEFAULT_VIDEO_FPS = 16


@dataclass
class EngineInputs:
    """Parsed engine inputs ready for AsyncOmni.generate().

    Attributes:
        prompt: OmniTextPrompt dict for the engine.
        sampling_params_list: Per-stage sampling parameters, or None for defaults.
        request_type: The resolved request type (may differ from the initial parse
            when a chat completion request carries video params).
        fps: Frames per second, only meaningful for video requests.
        response_format: Desired response format (e.g. "url" or "b64_json" for
            image requests). None means use the default for the request type.
        output_format: The output format to use for the response.
            None means use the default for the request type.
    """

    prompt: Union[OmniTextPrompt, Dict[str, Any]]
    sampling_params_list: list | None = None
    request_type: RequestType = RequestType.CHAT_COMPLETION
    fps: int = 0
    speed: float = 1.0
    response_format: str | None = None
    output_format: str | None = None


class OmniHandler(BaseOmniHandler):
    """Unified handler for multi-stage pipelines using vLLM-Omni.

    Handles text-to-image, text-to-video, image-to-video, and text-to-audio generation.
    Audio/TTS logic is delegated to AudioGenerationHandler via composition.
    """

    def __init__(
        self,
        runtime,
        config,
        default_sampling_params: Dict[str, Any],
        shutdown_event: asyncio.Event | None = None,
        media_output_fs: Optional[DirFileSystem] = None,
        media_output_http_url: Optional[str] = None,
    ):
        """Initialize the unified Omni handler.

        Args:
            runtime: Dynamo distributed runtime.
            component: Dynamo component handle.
            config: Parsed Config object from args.py.
            default_sampling_params: Default sampling parameters dict.
            shutdown_event: Optional asyncio event for graceful shutdown.
            media_output_fs: Filesystem for storing generated images/videos.
            media_output_http_url: Base URL for rewriting media paths in responses.
        """
        super().__init__(
            runtime=runtime,
            config=config,
            default_sampling_params=default_sampling_params,
            shutdown_event=shutdown_event,
        )
        self.media_output_fs = media_output_fs
        self.media_output_http_url = media_output_http_url
        self._image_loader = ImageLoader()
        adapter_kwargs: Dict[str, Any] = {}
        if getattr(config, "request_adapter", None) == "minimax_h3_ic":
            adapter_kwargs["additional_config"] = getattr(
                getattr(config, "diffusion", None), "additional_config", None
            )
        self.request_adapter = create_request_adapter(
            getattr(config, "request_adapter", None),
            getattr(config, "request_adapter_workflow", None),
            getattr(config, "request_adapter_media_dir", "/tmp/dynamo_media"),
            getattr(
                config,
                "request_adapter_media_max_bytes",
                2 * 1024 * 1024 * 1024,
            ),
            **adapter_kwargs,
        )
        if self.request_adapter is not None:
            logger.info(
                "Enabled Omni request adapter %s for workflow %s",
                config.request_adapter,
                config.request_adapter_workflow,
            )

        self.output_formatter = OutputFormatter(
            model_name=config.served_model_name or config.model,
            media_fs=media_output_fs,
            media_http_url=media_output_http_url,
            default_fps=getattr(config, "default_video_fps", 16),
        )

        # Audio/TTS handler — composition, not inheritance.
        self.audio = AudioGenerationHandler(
            config=config,
            engine_client=self.engine_client,
            media_output_fs=media_output_fs,
            media_output_http_url=media_output_http_url,
        )

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate outputs via the unified OpenAI mode.

        Args:
            request: Raw request dictionary from the Rust frontend.
            context: Dynamo context for request tracking.

        Yields:
            Response dictionaries.
        """
        request_id = context.id()
        assert request_id is not None, "Request ID is required"
        logger.debug(f"Omni Request ID: {request_id}")

        async with request_adapter_scope(
            self.request_adapter, request_id, context=context
        ) as scope:
            async for chunk in self._generate_openai_mode(
                request, context, request_id, request_scope=scope
            ):
                yield chunk

    async def _generate_openai_mode(
        self,
        request: Dict[str, Any],
        context: Context,
        request_id: str,
        request_scope: Any | None = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Single generation path for all request protocols and output modalities."""

        parsed_request_raw, request_type = parse_request_type(
            request, self.config.output_modalities
        )
        parsed_request = cast(
            Union[NvCreateImageRequest, NvCreateVideoRequest, Dict[str, Any]],
            parsed_request_raw,
        )

        # Pre-load input image for I2V requests (async I/O before sync build)
        image: Union[PIL.Image.Image, list[PIL.Image.Image], None] = None
        if request_type == RequestType.VIDEO_GENERATION and isinstance(
            parsed_request, NvCreateVideoRequest
        ):
            if (
                parsed_request.input_reference is not None
                and parsed_request.input_references is not None
            ):
                yield self._error_chunk(
                    request_id,
                    "input_reference and input_references are mutually exclusive",
                    request_type,
                )
                return

            if self.request_adapter is not None:
                try:
                    image = await self.request_adapter.load_reference(
                        parsed_request, self._image_loader, request_scope
                    )
                except Exception as e:
                    logger.warning("Failed to adapt video input reference: %s", e)
                    chunk = self._error_chunk(request_id, str(e), request_type)
                    chunk["_internal_error"] = {"schema_version": 1, "reason": "input_processing_failed", "stage": "input_processing"}
                    yield chunk
                    return
            elif parsed_request.input_reference is not None:
                try:
                    image = await self._image_loader.load_image(
                        parsed_request.input_reference
                    )
                except Exception as e:
                    logger.warning("Failed to load I2V input_reference: %s", e)
                    yield self._error_chunk(
                        request_id,
                        f"Failed to load input_reference: {e}",
                        request_type,
                    )
                    return
            elif parsed_request.input_references is not None:
                references = parsed_request.input_references
                if not references:
                    yield self._error_chunk(
                        request_id,
                        "input_references must not be empty",
                        request_type,
                    )
                    return
                try:
                    loaded = await asyncio.gather(
                        *(
                            self._image_loader.load_image(reference)
                            for reference in references
                        )
                    )
                    image = list(loaded)
                except Exception as e:
                    logger.warning("Failed to load I2V input_references: %s", e)
                    yield self._error_chunk(
                        request_id,
                        f"Failed to load input_references: {e}",
                        request_type,
                    )
                    return

        try:
            inputs = await self.build_engine_inputs(
                parsed_request, request_type, image=image
            )
        except (ValueError, NotImplementedError) as e:
            logger.error(f"Invalid request {request_id}: {e}")
            chunk = self._error_chunk(request_id, str(e), request_type)
            chunk["_internal_error"] = classify_worker_error(e, stage="input_processing")
            yield chunk
            return

        if (
            self.request_adapter is not None
            and request_type == RequestType.VIDEO_GENERATION
            and isinstance(parsed_request, NvCreateVideoRequest)
        ):
            # EngineInputs now owns the decoded images or request-scoped media
            # paths needed by MiniMax-H3.  Remove the original Data URLs from
            # both the detached manager's shared payload dict and this frame,
            # so they do not remain resident for the full diffusion run.
            self.request_adapter.release_input_payload(request)
            del parsed_request_raw
            del parsed_request
            image = None

        generate_kwargs: Dict[str, Any] = {
            "prompt": inputs.prompt,
            "request_id": request_id,
        }
        if inputs.sampling_params_list is not None:
            generate_kwargs["sampling_params_list"] = inputs.sampling_params_list

        previous_text = ""

        async with self._abort_monitor(context, request_id):
            try:
                async for stage_output in self.engine_client.generate(
                    **generate_kwargs,
                ):
                    chunk = await self.output_formatter.format(
                        stage_output,
                        request_id,
                        request_type=inputs.request_type,
                        fps=inputs.fps,
                        response_format=inputs.response_format,
                        output_format=inputs.output_format,
                        previous_text=previous_text,
                        speed=inputs.speed,
                    )
                    if chunk:
                        # Track text state for streaming delta
                        if stage_output.final_output_type == "text":
                            text_output = get_text_request_output(stage_output)
                            if text_output is not None and text_output.outputs:
                                previous_text = text_output.outputs[0].text
                        yield chunk

            except EngineShutdown:
                logger.info(f"Request {request_id} aborted due to shutdown")
                raise
            except Exception as e:
                logger.error(f"Error during generation for request {request_id}: {e}")
                chunk = self._error_chunk(request_id, str(e), inputs.request_type)
                error_stage = (
                    "super_resolution"
                    if getattr(self.config, "request_adapter", None) == "minimax_h3_ic"
                    else "base_generation"
                )
                chunk["_internal_error"] = classify_worker_error(e, stage=error_stage)
                yield chunk

    async def build_engine_inputs(
        self,
        parsed_request: Union[
            NvCreateImageRequest,
            NvCreateVideoRequest,
            NvCreateAudioSpeechRequest,
            Dict[str, Any],
        ],
        request_type: RequestType,
        image: PIL.Image.Image | None = None,
    ) -> EngineInputs:
        """Convert a parsed request into AsyncOmni engine inputs.

        Args:
            parsed_request: Output from parse_request_type -- a Pydantic model
                for image/video/audio requests, or a raw dict for chat completions.
            request_type: The RequestType determined by parse_request_type.
            image: Pre-loaded PIL Image for I2V requests (from input_reference).

        Returns:
            EngineInputs ready for engine_client.generate().
        """
        if request_type == RequestType.CHAT_COMPLETION:
            assert isinstance(parsed_request, dict)
            return self._engine_inputs_from_chat(parsed_request)
        elif request_type == RequestType.IMAGE_GENERATION:
            assert isinstance(parsed_request, NvCreateImageRequest)
            return self._engine_inputs_from_image(parsed_request)
        elif request_type == RequestType.VIDEO_GENERATION:
            assert isinstance(parsed_request, NvCreateVideoRequest)
            adapter = getattr(self, "request_adapter", None)
            if adapter is not None:
                return adapter.build_engine_inputs(
                    parsed_request, image, self._engine_inputs_from_video
                )
            return self._engine_inputs_from_video(parsed_request, image=image)
        elif request_type == RequestType.AUDIO_GENERATION:
            assert isinstance(parsed_request, NvCreateAudioSpeechRequest)
            return await self.audio.build_engine_inputs(parsed_request)

        raise ValueError(f"Unknown request type: {request_type}")

    def _engine_inputs_from_chat(self, request: Dict[str, Any]) -> EngineInputs:
        """Build engine inputs from a chat completions request dict."""

        text_prompt = self._extract_text_prompt(request)
        if text_prompt is None:
            raise ValueError("No user message found in chat completion request")

        output_modalities = {
            str(modality).lower() for modality in (self.config.output_modalities or [])
        }
        if "image" in output_modalities:
            width, height = image_generation_size_from_request(request)
            prompt = build_image_generation_prompt(
                text_prompt,
                height,
                width,
                negative_prompt=image_generation_negative_prompt_from_request(request),
                multi_modal_data=request.get("multi_modal_data"),
            )
            sp = OmniDiffusionSamplingParams(height=height, width=width)
            for arg, value in image_generation_sampling_overrides(
                request, height, width
            ).items():
                if hasattr(sp, arg):
                    setattr(sp, arg, value)
            sampling_params_list = self._build_sampling_params_list(sp)
        else:
            prompt = OmniTextPrompt(prompt=text_prompt)
            sampling_params_list = None

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=sampling_params_list,
            request_type=RequestType.CHAT_COMPLETION,
            fps=0,
        )

    @staticmethod
    def _update_if_not_none(object: Any, key: str, val: Any) -> None:
        if val is not None:
            setattr(object, key, val)

    def _build_sampling_params_list(
        self, diffusion_sp: OmniDiffusionSamplingParams
    ) -> list:
        # This is in sync with how vllm-omni builds sampling params currently.
        defaults = list(self.engine_client.default_sampling_params_list or [])
        result = []
        for i, default in enumerate(defaults):
            metadata = self.engine_client.engine.get_stage_metadata(i)
            stage_type = getattr(metadata, "stage_type", "llm")
            if stage_type == "diffusion":
                result.append(diffusion_sp)
            else:
                result.append(
                    default.clone() if hasattr(default, "clone") else SamplingParams()
                )
        return result if result else [diffusion_sp]

    def _engine_inputs_from_image(self, req: NvCreateImageRequest) -> EngineInputs:
        """Build engine inputs from an NvCreateImageRequest."""
        width, height = parse_size(req.size, default_w=1024, default_h=1024)
        nvext = req.nvext or ImageNvExt()

        prompt = build_image_generation_prompt(
            req.prompt,
            height,
            width,
            negative_prompt=nvext.negative_prompt,
        )

        sp = OmniDiffusionSamplingParams(
            height=height,
            width=width,
        )

        # TODO: Apply LoRA Request params here and move to shared utilities for disaggregated stages to use as well.

        self._update_if_not_none(sp, "num_outputs_per_prompt", req.n)

        self._update_if_not_none(sp, "num_inference_steps", nvext.num_inference_steps)
        self._update_if_not_none(sp, "guidance_scale", nvext.guidance_scale)
        # If seed is not provided, generate a random one to ensure
        # a proper generator is initialized in the backend.
        # This fixes issues where using the default global generator
        # might produce blurry images in some environments.
        sp.seed = (
            nvext.seed if nvext.seed is not None else random.randint(0, 2**32 - 1)
        )

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=self._build_sampling_params_list(sp),
            request_type=RequestType.IMAGE_GENERATION,
            response_format=req.response_format,
        )

    def _engine_inputs_from_video(
        self,
        req: NvCreateVideoRequest,
        image: Union[PIL.Image.Image, list[PIL.Image.Image], None] = None,
    ) -> EngineInputs:
        """Build engine inputs from an NvCreateVideoRequest.

        Args:
            req: Parsed video generation request.
            image: Pre-loaded PIL Image for I2V, or an ordered list of images
                for FL2VA-style multi-keyframe generation. When provided, the
                image(s) are attached to the prompt via ``multi_modal_data`` so
                vllm-omni's I2V pipeline pre-process can use them.
        """
        if req.input_reference is not None and req.input_references is not None:
            raise ValueError(
                "input_reference and input_references are mutually exclusive"
            )

        width, height = parse_size(req.size)
        nvext = req.nvext or VideoNvExt()

        num_frames = compute_num_frames(
            num_frames=nvext.num_frames,
            seconds=req.seconds,
            fps=nvext.fps,
            default_fps=DEFAULT_VIDEO_FPS,
        )
        fps = nvext.fps if nvext.fps is not None else DEFAULT_VIDEO_FPS

        prompt = OmniTextPrompt(prompt=req.prompt)
        if nvext.negative_prompt is not None:
            prompt["negative_prompt"] = nvext.negative_prompt

        if isinstance(image, list):
            if not image:
                raise ValueError("input_references resolved to an empty image list")
            prompt["multi_modal_data"] = {"image": list(image)}
            logger.info(
                "I2V: attached %d image(s) to multi_modal_data (first %dx%d, "
                "last %dx%d)",
                len(image),
                image[0].size[0],
                image[0].size[1],
                image[-1].size[0],
                image[-1].size[1],
            )
        elif image is not None:
            prompt["multi_modal_data"] = {"image": image}
            logger.info(
                "I2V: attached image (%dx%d) to multi_modal_data",
                image.size[0],
                image.size[1],
            )

        sp = OmniDiffusionSamplingParams(
            height=height,
            width=width,
            num_frames=num_frames,
        )
        self._update_if_not_none(sp, "num_inference_steps", nvext.num_inference_steps)
        self._update_if_not_none(sp, "guidance_scale", nvext.guidance_scale)
        sp.seed = (
            nvext.seed if nvext.seed is not None else random.randint(0, 2**32 - 1)
        )
        self._update_if_not_none(sp, "boundary_ratio", nvext.boundary_ratio)
        self._update_if_not_none(sp, "guidance_scale_2", nvext.guidance_scale_2)
        self._update_if_not_none(sp, "fps", fps)

        # Forward named aspect_ratio and per-keyframe frame_indices to the
        # diffusion sampling params. Both are optional vLLM-Omni extension
        # fields; models that require them (e.g. MiniMax-H3 T2VA/FL2VA) read
        # them from ``extra_args``. When ``aspect_ratio`` is not provided the
        # request is still passed through so models that can derive it from
        # size (or that do not require it) keep working.
        extra_args = getattr(sp, "extra_args", None)
        if extra_args is None:
            extra_args = {}
            sp.extra_args = extra_args
        if nvext.aspect_ratio is not None:
            extra_args["aspect_ratio"] = nvext.aspect_ratio
        if nvext.frame_indices is not None:
            extra_args["frame_indices"] = list(nvext.frame_indices)
        if nvext.task is not None:
            extra_args["task"] = nvext.task

        logger.info(
            f"Video diffusion request: prompt='{req.prompt[:50]}...', "
            f"size={width}x{height}, frames={num_frames}, fps={fps}"
        )

        return EngineInputs(
            prompt=prompt,
            sampling_params_list=self._build_sampling_params_list(sp),
            request_type=RequestType.VIDEO_GENERATION,
            fps=fps,
            response_format=req.response_format,
            output_format=req.output_format,
        )
