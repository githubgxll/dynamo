# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified media ingestion for MiniMax V2/V1 APIs (Base64, Multipart, task artifact, mm_file)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

from dingo.video_gateway.adapters.base import UploadedArtifact
from dingo.video_gateway.config import MediaConfig
from dingo.video_gateway.errors import GatewayError
from dingo.video_gateway.file_io import run_file_io
from dingo.video_gateway.minimax_api.config import MediaSourcesConfig
from dingo.video_gateway.minimax_api.heif_decode import (
    HeifDecodeError,
    HeifLimitExceededError,
    HeifUnavailableError,
    decode_rgb8 as decode_heif_rgb8,
    is_heif_container,
)
from dingo.video_gateway.models import TaskStatus, VideoTask
from dingo.video_gateway.pipeline import copy_checked

_MM_FILE_PREFIX = "mm_file://"
_PART_REF_PREFIX = "file://"
_SAFE_FILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SAFE_PART_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_B64_CHUNK_CHARS = 1024 * 1024  # multiple of 4
_MIME_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/vnd.wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
}
_MP3_CONTENT_TYPES = frozenset({"audio/mpeg", "audio/mp3", "audio/x-mpeg"})
_HEIF_CONTENT_TYPES = frozenset(
    {"image/heic", "image/heif", "image/heic-sequence", "image/heif-sequence"}
)
_MAX_AUDIO_BYTES = 15 * 1024 * 1024
_MAX_IMAGE_BYTES = 30 * 1024 * 1024
_MAX_HEIF_SIDE = 5760
_MAX_HEIF_DECODE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FetchedMedia:
    """Result returned by an external object-storage AssetFetcher."""

    filename: str
    content_type: str
    size: int
    sha256: str


@runtime_checkable
class AssetFetcher(Protocol):
    """Pluggable object-storage fetcher for mm_file://{file_id} references."""

    async def fetch(
        self,
        file_id: str,
        destination: Path,
        *,
        max_bytes: int,
    ) -> FetchedMedia: ...


@dataclass(slots=True)
class MediaBudget:
    """Track aggregate media bytes across all resolved inputs for a single request."""

    max_single_bytes: int
    max_total_bytes: int
    used_bytes: int = 0

    def remaining_for_single(self, *, cap: int | None = None) -> int:
        limit = min(self.max_single_bytes, self.max_total_bytes - self.used_bytes)
        if cap is not None:
            limit = min(limit, cap)
        return max(0, limit)

    def charge(self, size: int, param: str) -> None:
        if size > self.max_single_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                f"media input {param!r} exceeds {self.max_single_bytes} bytes",
                param,
            )
        if self.used_bytes + size > self.max_total_bytes:
            raise GatewayError(
                413,
                "payload_too_large",
                "reference files exceed the aggregate upload limit",
                param,
            )
        self.used_bytes += size


def parse_mm_file_id(url: str, *, param: str) -> str | None:
    if not url.startswith(_MM_FILE_PREFIX):
        return None
    file_id = url[len(_MM_FILE_PREFIX) :].strip()
    if not file_id or ".." in file_id or not _SAFE_FILE_ID.fullmatch(file_id):
        raise GatewayError(
            400,
            "invalid_file_id",
            f"{param} contains an invalid mm_file:// identifier",
            param,
        )
    return file_id


def parse_multipart_part_ref(url: str, *, param: str) -> str | None:
    if not url.startswith(_PART_REF_PREFIX):
        return None
    part_name = url[len(_PART_REF_PREFIX) :].strip()
    if not part_name or not _SAFE_PART_NAME.fullmatch(part_name):
        raise GatewayError(
            400,
            "invalid_part_reference",
            f"{param} contains an invalid file:// multipart reference",
            param,
        )
    return part_name


def _decode_data_uri_to_file(
    data_uri: str,
    destination: Path,
    *,
    max_single_bytes: int,
    max_remaining_total: int,
    param: str,
) -> tuple[str, int, str]:
    if not data_uri.startswith("data:"):
        raise GatewayError(400, "invalid_media_url", f"{param} must be a valid data URI", param)
    comma = data_uri.find(",")
    if comma <= 5:
        raise GatewayError(400, "invalid_media_url", f"{param} is missing data URI payload", param)
    header = data_uri[5:comma]
    parts = [part.strip() for part in header.split(";") if part.strip()]
    if not parts or parts[-1].lower() != "base64":
        raise GatewayError(
            400,
            "invalid_media_url",
            f"{param} data URI must specify ';base64,' encoding",
            param,
        )
    content_type = parts[0].lower()
    if "/" not in content_type:
        raise GatewayError(
            400,
            "invalid_media_url",
            f"{param} data URI must include a valid MIME type",
            param,
        )
    encoded = data_uri[comma + 1 :]
    if not encoded:
        raise GatewayError(400, "invalid_media_url", f"{param} base64 payload is empty", param)

    temporary = destination.with_suffix(".part")
    digest = hashlib.sha256()
    size = 0
    carry = ""
    effective_single = max_single_bytes
    effective_total = max_remaining_total
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("xb") as output:
            index = 0
            total_len = len(encoded)
            while index < total_len:
                piece = encoded[index : index + _B64_CHUNK_CHARS]
                index += _B64_CHUNK_CHARS
                if any(ch.isspace() for ch in piece):
                    piece = "".join(piece.split())
                chunk_text = carry + piece
                usable = (len(chunk_text) // 4) * 4
                carry = chunk_text[usable:]
                if usable:
                    try:
                        decoded = base64.b64decode(chunk_text[:usable], validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise GatewayError(
                            400,
                            "invalid_base64",
                            f"{param} contains malformed base64 data",
                            param,
                        ) from exc
                    size += len(decoded)
                    if size > effective_single:
                        raise GatewayError(
                            413,
                            "file_too_large",
                            f"media input {param!r} exceeds {effective_single} bytes",
                            param,
                        )
                    if size > effective_total:
                        raise GatewayError(
                            413,
                            "payload_too_large",
                            "reference files exceed the aggregate upload limit",
                            param,
                        )
                    digest.update(decoded)
                    output.write(decoded)
            if carry:
                try:
                    decoded = base64.b64decode(carry, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise GatewayError(
                        400,
                        "invalid_base64",
                        f"{param} contains malformed base64 data",
                        param,
                    ) from exc
                size += len(decoded)
                if size > effective_single:
                    raise GatewayError(
                        413,
                        "file_too_large",
                        f"media input {param!r} exceeds {effective_single} bytes",
                        param,
                    )
                if size > effective_total:
                    raise GatewayError(
                        413,
                        "payload_too_large",
                        "reference files exceed the aggregate upload limit",
                        param,
                    )
                digest.update(decoded)
                output.write(decoded)
            if size == 0:
                raise GatewayError(
                    400,
                    "invalid_media_url",
                    f"{param} decoded to an empty file",
                    param,
                )
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        return content_type, size, digest.hexdigest()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _looks_like_heif(path: Path, content_type: str) -> bool:
    base_type = content_type.split(";", 1)[0].strip().lower()
    with path.open("rb") as stream:
        header = stream.read(128)
    if is_heif_container(header):
        return True
    return base_type in _HEIF_CONTENT_TYPES


def _transcode_heif_to_jpeg_sync(
    upload: UploadedArtifact,
    *,
    max_bytes: int,
    param: str,
) -> UploadedArtifact:
    if not _looks_like_heif(upload.path, upload.content_type):
        return upload

    from PIL import Image

    if upload.size > _MAX_IMAGE_BYTES:
        raise GatewayError(
            413,
            "file_too_large",
            f"image exceeds {_MAX_IMAGE_BYTES} bytes",
            param,
        )
    raw = upload.path.read_bytes()
    try:
        decoded = decode_heif_rgb8(
            raw,
            max_side=_MAX_HEIF_SIDE,
            max_decode_bytes=_MAX_HEIF_DECODE_BYTES,
        )
    except HeifUnavailableError as exc:
        raise GatewayError(
            415,
            "unsupported_media_format",
            "HEIC/HEIF decoding is unavailable on this deployment",
            param,
        ) from exc
    except HeifLimitExceededError as exc:
        raise GatewayError(
            413,
            "invalid_reference_image",
            str(exc),
            param,
        ) from exc
    except HeifDecodeError as exc:
        raise GatewayError(
            400,
            "invalid_media",
            f"HEIC/HEIF image could not be decoded: {exc}",
            param,
        ) from exc

    img = Image.frombytes("RGB", (decoded.width, decoded.height), decoded.rgb)
    target_path = upload.path.with_suffix(".jpg")
    if target_path == upload.path:
        target_path = upload.path.with_name(f"{upload.path.stem}.heif.jpg")
    temporary = target_path.with_name(f"{target_path.name}.tmp")
    try:
        img.save(temporary, format="JPEG", quality=95, subsampling=0)
        size = temporary.stat().st_size
        if size <= 0:
            raise GatewayError(400, "invalid_media", "transcoded JPEG image is empty", param)
        if size > max_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                f"transcoded JPEG exceeds {max_bytes} bytes",
                param,
            )
        digest = hashlib.sha256()
        with temporary.open("rb") as stream:
            while chunk := stream.read(64 * 1024):
                digest.update(chunk)
            os.fsync(stream.fileno())
        os.replace(temporary, target_path)
    finally:
        temporary.unlink(missing_ok=True)

    if target_path != upload.path:
        upload.path.unlink(missing_ok=True)
    stem = Path(upload.filename).stem if upload.filename else f"image-{upload.ordinal}"
    return UploadedArtifact(
        field_name=upload.field_name,
        ordinal=upload.ordinal,
        filename=f"{stem}.jpg",
        content_type="image/jpeg",
        path=target_path,
        size=size,
        sha256=digest.hexdigest(),
    )


def _looks_like_mp3(path: Path, content_type: str) -> bool:
    base_type = content_type.split(";", 1)[0].strip().lower()
    with path.open("rb") as stream:
        header = stream.read(16)
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return False
    if base_type in _MP3_CONTENT_TYPES:
        return True
    if header.startswith(b"ID3"):
        return True
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return True
    return False


def _transcode_mp3_to_wav_sync(
    upload: UploadedArtifact,
    *,
    max_bytes: int,
    param: str,
) -> UploadedArtifact:
    if not _looks_like_mp3(upload.path, upload.content_type):
        return upload
    import av

    temporary = upload.path.with_suffix(".wav.part")
    try:
        with av.open(str(upload.path)) as source:
            audio_streams = list(source.streams.audio)
            if not audio_streams:
                raise GatewayError(
                    400,
                    "invalid_reference_audio",
                    "MP3 audio input does not contain an audio stream",
                    param,
                )
            src_stream = audio_streams[0]
            sample_rate = int(src_stream.rate or 32000)
            layout = src_stream.layout.name if src_stream.layout else "stereo"
            with av.open(str(temporary), mode="w", format="wav") as output:
                out_stream = output.add_stream("pcm_s16le", rate=sample_rate, layout=layout)
                resampler = av.AudioResampler(
                    format="s16",
                    layout=layout,
                    rate=sample_rate,
                )
                decoded_frames = 0
                for frame in source.decode(audio=0):
                    decoded_frames += 1
                    for resampled in resampler.resample(frame):
                        for packet in out_stream.encode(resampled):
                            output.mux(packet)
                for resampled in resampler.resample(None):
                    for packet in out_stream.encode(resampled):
                        output.mux(packet)
                for packet in out_stream.encode(None):
                    output.mux(packet)
                if decoded_frames == 0:
                    raise GatewayError(
                        400,
                        "invalid_reference_audio",
                        "MP3 audio input contains no decodable audio frames",
                        param,
                    )
        size = temporary.stat().st_size
        if size > max_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                f"transcoded WAV audio exceeds {max_bytes} bytes",
                param,
            )
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            os.fsync(stream.fileno())
        os.replace(temporary, upload.path)
        stem = Path(upload.filename).stem or f"audio-{upload.ordinal}"
        return replace(
            upload,
            filename=f"{stem}.wav",
            content_type="audio/wav",
            size=size,
            sha256=digest,
        )
    except GatewayError:
        raise
    except Exception as exc:
        raise GatewayError(
            400,
            "invalid_reference_audio",
            f"failed to decode MP3 reference audio: {exc}",
            param,
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)


class MediaSourceResolver:
    """Resolve MiniMax media inputs (Base64, Multipart, mm_file://, task artifact) to disk."""

    def __init__(
        self,
        media_config: MediaConfig,
        sources_config: MediaSourcesConfig,
        *,
        asset_fetcher: AssetFetcher | None = None,
    ) -> None:
        self.media_config = media_config
        self.sources_config = sources_config
        self.asset_fetcher = asset_fetcher

    def new_budget(self, *, used_bytes: int = 0) -> MediaBudget:
        return MediaBudget(
            max_single_bytes=self.media_config.max_single_file_bytes,
            max_total_bytes=self.media_config.max_total_file_bytes,
            used_bytes=used_bytes,
        )

    async def resolve_url_or_file_id(
        self,
        *,
        url: str | None,
        file_id: str | None,
        ordinal: int,
        field_name: str,
        upload_root: Path,
        budget: MediaBudget,
        param: str,
        multipart_parts: Mapping[str, list[UploadedArtifact]] | None = None,
        consumed_parts: set[tuple[str, int]] | None = None,
    ) -> UploadedArtifact:
        if url is not None and file_id is not None:
            raise GatewayError(
                400,
                "conflicting_media_source",
                f"{param} may not specify both url and file_id",
                param,
            )
        if file_id is not None:
            if not isinstance(file_id, str) or not file_id.strip():
                raise GatewayError(
                    400, "invalid_file_id", f"{param}.file_id must be a non-empty string", param
                )
            cleaned_id = file_id.strip()
            if ".." in cleaned_id or not _SAFE_FILE_ID.fullmatch(cleaned_id):
                raise GatewayError(
                    400, "invalid_file_id", f"{param}.file_id has an invalid format", param
                )
            return await self._fetch_asset(
                cleaned_id,
                ordinal=ordinal,
                field_name=field_name,
                upload_root=upload_root,
                budget=budget,
                param=param,
            )

        if not isinstance(url, str) or not url.strip():
            raise GatewayError(
                400, "invalid_media_url", f"{param} requires a non-empty url or file_id", param
            )
        raw_url = url.strip()

        mm_file_id = parse_mm_file_id(raw_url, param=param)
        if mm_file_id is not None:
            return await self._fetch_asset(
                mm_file_id,
                ordinal=ordinal,
                field_name=field_name,
                upload_root=upload_root,
                budget=budget,
                param=param,
            )

        part_name = parse_multipart_part_ref(raw_url, param=param)
        if part_name is not None:
            if multipart_parts is None:
                raise GatewayError(
                    400,
                    "invalid_part_reference",
                    f"{param} uses file:// reference outside multipart/form-data",
                    param,
                )
            candidates = multipart_parts.get(part_name)
            if not candidates:
                raise GatewayError(
                    400,
                    "missing_multipart_file",
                    f"referenced multipart file part {part_name!r} was not uploaded",
                    param,
                )
            if len(candidates) > 1:
                raise GatewayError(
                    400,
                    "ambiguous_multipart_file",
                    f"multipart file part {part_name!r} was uploaded multiple times; use unique part names",
                    param,
                )
            source = candidates[0]
            key = (part_name, source.ordinal)
            if consumed_parts is not None and key in consumed_parts:
                # Copy when the same uploaded part is referenced more than once so each ordinal owns its file.
                budget.charge(source.size, param)
                destination = upload_root / "inputs" / f"resolved-{ordinal:03d}.bin"
                await run_file_io(
                    copy_checked, source.path, destination, source.size, source.sha256
                )
                return replace(
                    source,
                    field_name=field_name,
                    ordinal=ordinal,
                    path=destination,
                )
            if consumed_parts is not None:
                consumed_parts.add(key)
            return replace(source, field_name=field_name, ordinal=ordinal)

        if raw_url.startswith("data:"):
            if not self.sources_config.allow_base64:
                raise GatewayError(
                    400,
                    "unsupported_media_source",
                    "base64 data URI media inputs are disabled on this deployment",
                    param,
                )
            destination = upload_root / "inputs" / f"b64-{ordinal:03d}.bin"
            content_type, size, sha256 = await run_file_io(
                _decode_data_uri_to_file,
                raw_url,
                destination,
                max_single_bytes=budget.max_single_bytes,
                max_remaining_total=max(0, budget.max_total_bytes - budget.used_bytes),
                param=param,
            )
            budget.used_bytes += size
            ext = _MIME_EXTENSIONS.get(content_type, ".bin")
            return UploadedArtifact(
                field_name=field_name,
                ordinal=ordinal,
                filename=f"inline-{ordinal}{ext}",
                content_type=content_type,
                path=destination,
                size=size,
                sha256=sha256,
            )

        if raw_url.startswith(("http://", "https://")):
            raise GatewayError(
                400,
                "unsupported_media_source",
                "HTTP(S) media URLs are not supported; pass multipart file, base64 data URI, or mm_file://{file_id}",
                param,
            )

        raise GatewayError(
            400,
            "invalid_media_url",
            f"unsupported media reference scheme in {param}; use data:<mime>;base64,..., file://<part>, or mm_file://<file_id>",
            param,
        )

    async def _fetch_asset(
        self,
        file_id: str,
        *,
        ordinal: int,
        field_name: str,
        upload_root: Path,
        budget: MediaBudget,
        param: str,
    ) -> UploadedArtifact:
        if not self.sources_config.asset_storage.enabled or self.asset_fetcher is None:
            raise GatewayError(
                400,
                "unsupported_media_source",
                "mm_file://{file_id} references require asset_storage to be configured and enabled",
                param,
            )
        max_bytes = budget.remaining_for_single()
        if max_bytes <= 0:
            raise GatewayError(
                413,
                "payload_too_large",
                "reference files exceed the aggregate upload limit",
                param,
            )
        destination = upload_root / "inputs" / f"asset-{ordinal:03d}.bin"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fetched = await self.asset_fetcher.fetch(file_id, destination, max_bytes=max_bytes)
        if fetched.size <= 0:
            destination.unlink(missing_ok=True)
            raise GatewayError(
                400, "invalid_file_id", f"fetched asset {file_id!r} is empty", param
            )
        budget.charge(fetched.size, param)
        return UploadedArtifact(
            field_name=field_name,
            ordinal=ordinal,
            filename=Path(fetched.filename).name or f"asset-{ordinal}.bin",
            content_type=fetched.content_type or "application/octet-stream",
            path=destination,
            size=fetched.size,
            sha256=fetched.sha256,
        )

    async def maybe_transcode_image(
        self,
        upload: UploadedArtifact,
        *,
        budget: MediaBudget,
        param: str,
    ) -> UploadedArtifact:
        """Transcode HEIC/HEIF images to high-quality JPEG via libheif so downstream Workers stay untouched."""
        old_size = upload.size
        max_image = min(
            _MAX_IMAGE_BYTES,
            budget.max_single_bytes,
            budget.max_total_bytes - max(0, budget.used_bytes - old_size),
        )
        converted = await run_file_io(
            _transcode_heif_to_jpeg_sync,
            upload,
            max_bytes=max(0, max_image),
            param=param,
        )
        if converted.size != old_size:
            budget.used_bytes = max(0, budget.used_bytes - old_size) + converted.size
        return converted

    async def maybe_transcode_audio(
        self,
        upload: UploadedArtifact,
        *,
        budget: MediaBudget,
        param: str,
    ) -> UploadedArtifact:
        """Transcode MP3 reference audio to PCM WAV so downstream Ref2VA Worker stays untouched."""
        old_size = upload.size
        max_audio = min(
            _MAX_AUDIO_BYTES,
            budget.max_single_bytes,
            budget.max_total_bytes - max(0, budget.used_bytes - old_size),
        )
        converted = await run_file_io(
            _transcode_mp3_to_wav_sync,
            upload,
            max_bytes=max(0, max_audio),
            param=param,
        )
        if converted.size != old_size:
            budget.used_bytes = max(0, budget.used_bytes - old_size) + converted.size
        return converted

    async def stage_source_task_artifact(
        self,
        service,
        source_task_id: str,
        *,
        upload_root: Path,
        field_name: str = "base_video",
    ) -> tuple[UploadedArtifact, VideoTask]:
        """Copy an already-completed local 768P task artifact for /v2/video_regeneration."""
        stored = await service.store.get_task(source_task_id)
        if stored is None or stored.task.normalized_request.get("_pipeline_child"):
            raise GatewayError(
                404,
                "source_task_not_found",
                f"source task {source_task_id!r} was not found",
                "source_task_id",
            )
        source_task = stored.task
        if source_task.status == TaskStatus.EXPIRED:
            raise GatewayError(
                410,
                "video_expired",
                f"source task {source_task_id!r} artifact has expired",
                "source_task_id",
            )
        if source_task.status != TaskStatus.COMPLETED:
            raise GatewayError(
                409,
                "source_task_not_ready",
                f"source task {source_task_id!r} is in status {source_task.status.value!r}, expected completed",
                "source_task_id",
            )
        if (
            not source_task.result_path
            or not source_task.result_bytes
            or not source_task.result_sha256
        ):
            raise GatewayError(
                410,
                "video_expired",
                f"source task {source_task_id!r} artifact metadata is unavailable",
                "source_task_id",
            )
        max_bytes = min(
            self.media_config.max_single_file_bytes,
            self.media_config.max_total_file_bytes,
        )
        if source_task.result_bytes > max_bytes:
            raise GatewayError(
                413,
                "file_too_large",
                "source task video exceeds the configured upload limit",
                "source_task_id",
            )
        destination = upload_root / "inputs" / "000.bin"
        try:
            source_path = service.artifacts.result_path(source_task.result_path)
            await run_file_io(
                copy_checked,
                source_path,
                destination,
                source_task.result_bytes,
                source_task.result_sha256,
            )
        except FileNotFoundError as exc:
            raise GatewayError(
                410,
                "video_expired",
                f"source task {source_task_id!r} artifact file is unavailable",
                "source_task_id",
            ) from exc
        except (OSError, ValueError, RuntimeError) as exc:
            raise GatewayError(
                410,
                "video_expired",
                f"source task {source_task_id!r} artifact could not be read: {exc}",
                "source_task_id",
            ) from exc
        artifact = UploadedArtifact(
            field_name=field_name,
            ordinal=0,
            filename=f"{source_task.id}.mp4",
            content_type="video/mp4",
            path=destination,
            size=source_task.result_bytes,
            sha256=source_task.result_sha256,
        )
        return artifact, source_task
