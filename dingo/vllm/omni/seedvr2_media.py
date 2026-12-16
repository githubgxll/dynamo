# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only bounded media verification and exact-ratio finalization."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import signal
import time
from fractions import Fraction
from pathlib import Path

MAX_BYTES = 128 * 1024**2
PROBE_VIDEO_THREADS = int(os.environ.get("DINGO_VIDEO_SR_PROBE_THREADS", "16"))
if not 1 <= PROBE_VIDEO_THREADS <= 32:
    raise ValueError("DINGO_VIDEO_SR_PROBE_THREADS must be between 1 and 32")
ENCODER_THREADS = int(os.environ.get("DINGO_VIDEO_SR_ENCODER_THREADS", "16"))
if not 1 <= ENCODER_THREADS <= 64:
    raise ValueError("DINGO_VIDEO_SR_ENCODER_THREADS must be between 1 and 64")
_ALLOWED_X264_PRESETS = frozenset(
    {
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
        "slower",
        "veryslow",
    }
)
ENCODER_PRESET = os.environ.get("DINGO_VIDEO_SR_ENCODER_PRESET", "veryfast").strip()
if ENCODER_PRESET not in _ALLOWED_X264_PRESETS:
    raise ValueError(
        f"DINGO_VIDEO_SR_ENCODER_PRESET must be one of {sorted(_ALLOWED_X264_PRESETS)}"
    )


def file_sha256(path: Path) -> str:
    if (
        path.is_symlink()
        or not path.is_file()
        or not 0 < path.stat().st_size <= MAX_BYTES
    ):
        raise ValueError("invalid or oversized SR media file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def command(argv: list[str], timeout_s: float = 300) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        async with asyncio.timeout(timeout_s):
            stdout, stderr = await proc.communicate()
        if proc.returncode:
            raise RuntimeError(
                f"media command failed: {stderr[-2048:].decode(errors='replace')}"
            )
        if len(stdout) > 8 * 1024**2:
            raise RuntimeError("media metadata exceeds limit")
        return stdout
    finally:
        if proc.returncode is None:
            # This group contains only the child launched above; never kill by
            # name, namespace, shared port, or unrelated process enumeration.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()


async def probe(path: Path) -> dict:
    mark = time.perf_counter()
    digest = await asyncio.to_thread(file_sha256, path)
    timings = {"hash_s": time.perf_counter() - mark}
    mark = time.perf_counter()
    raw = await command(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads:v:0",
            str(PROBE_VIDEO_THREADS),
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(raw)["streams"]
    timings["video_scan_s"] = time.perf_counter() - mark
    videos = [s for s in streams if s["codec_type"] == "video"]
    audios = [s for s in streams if s["codec_type"] == "audio"]
    if len(videos) != 1 or len(audios) > 1:
        raise ValueError("SR media requires one video and at most one audio stream")
    video = videos[0]
    frames = int(video["nb_read_frames"])
    if not 0 < frames <= 7200 or Fraction(video["avg_frame_rate"]) != 24:
        raise ValueError("SeedVR2 long-video profile requires 24 FPS")
    # Hash compressed audio packets, not a re-encoded waveform. Capture timing
    # too, so a mux that shifts sound is not mistaken for preservation.
    audio = None
    mark = time.perf_counter()
    if audios:
        packets = json.loads(
            await command(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_packets",
                    "-show_data_hash",
                    "sha256",
                    "-show_entries",
                    "packet=pts_time,dts_time,duration_time,data_hash",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )["packets"]
        audio = {"codec": audios[0]["codec_name"], "packets": packets}
    timings["audio_scan_s"] = time.perf_counter() - mark if audios else 0.0
    return {
        "width": video["width"],
        "height": video["height"],
        "frames": frames,
        "sha256": digest,
        "audio": audio,
        "audio_time_base": audios[0].get("time_base") if audios else None,
        "start_time": video.get("start_time", "0"),
        "probe_timings": timings,
        "copy_compatible": (
            video.get("codec_name") == "h264"
            and video.get("pix_fmt") == "yuv420p"
            and video.get("sample_aspect_ratio") in {None, "0:1", "1:1"}
            and str(video.get("tags", {}).get("rotate", "0")) == "0"
            and not any(
                s.get("rotation", 0) != 0 for s in video.get("side_data_list", [])
            )
        ),
    }


async def _verified_probe(path: Path, cached: dict | None) -> dict:
    """Reuse an in-process full probe only while the file's bytes still match."""
    if cached is None:
        return await probe(path)
    started = time.perf_counter()
    digest = await asyncio.to_thread(file_sha256, path)
    if digest != cached.get("sha256"):
        raise ValueError("SR media changed after its complete probe")
    return dict(cached, probe_timings={
        "hash_s": time.perf_counter() - started,
        "video_scan_s": 0.0, "audio_scan_s": 0.0,
    })


# Two 1080P exceptions whose 16-aligned internal canvas exceeds the 3%
# single-axis crop bound: crop to exact 16:9 / 9:16 first, then Lanczos scale.
_CROP_THEN_SCALE_PRESETS: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {
    (2016, 1152, 1920, 1080): (2016, 1134, 0, 9),
    (1152, 2016, 1080, 1920): (1134, 2016, 9, 0),
}


def plan_delivery_filter(
    raw_width: int,
    raw_height: int,
    width: int,
    height: int,
    *,
    geometry_mode: str | None = None,
) -> str | None:
    """Compute the FFmpeg video filter mapping SeedVR2 internal canvas to delivery size.

    Returns ``None`` when dimensions already match (allowing zero-reencode
    ``-c:v copy``). Enforces the V3 crop/scale contract:
    - ``geometry_mode == "full_frame_resize"`` (adaptive keyframes): Lanczos resize.
    - 1920x1080 / 1080x1920 exceptions: exact aspect crop then Lanczos scale.
    - Center crop retaining >= 97% per axis (8 V3 presets).
    - Exact aspect-ratio match (legacy V1 scale).
    """
    if (raw_width, raw_height) == (width, height):
        return None
    if geometry_mode == "full_frame_resize":
        return f"scale={width}:{height}:flags=lanczos,setsar=1"
    crop_box = _CROP_THEN_SCALE_PRESETS.get((raw_width, raw_height, width, height))
    if crop_box is not None:
        cw, ch, cx, cy = crop_box
        return f"crop={cw}:{ch}:{cx}:{cy},scale={width}:{height}:flags=lanczos,setsar=1"
    if (
        raw_width >= width
        and raw_height >= height
        and width * 100 >= raw_width * 97
        and height * 100 >= raw_height * 97
    ):
        cx = (raw_width - width) // 2
        cy = (raw_height - height) // 2
        return f"crop={width}:{height}:{cx}:{cy},setsar=1"
    if raw_width * height == raw_height * width:
        return f"scale={width}:{height}:flags=lanczos,setsar=1"
    raise ValueError("SR changed frame count or exact aspect ratio")


async def crop_source(
    source: Path,
    destination: Path,
    *,
    left: int,
    top: int,
    width: int,
    height: int,
) -> Path:
    """Aspect-preserving pre-crop for uploaded SR-only sources on native 0.34 SeedVR2."""
    await command(
        [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-v",
            "error",
            "-xerror",
            "-noautorotate",
            "-threads",
            str(ENCODER_THREADS),
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"crop={width}:{height}:{left}:{top},setsar=1",
            "-c:v",
            "libx264",
            "-threads",
            str(ENCODER_THREADS),
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-fps_mode",
            "passthrough",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    return destination


async def finalize(
    raw: Path, base: Path, output: Path, *, width: int, height: int,
    require_stream_copy: bool = False,
    expected_base_size: tuple[int, int] | None = None,
    expected_raw_size: tuple[int, int] | None = None,
    geometry_mode: str | None = None,
    base_info: dict | None = None, raw_info: dict | None = None,
) -> dict:
    started = time.perf_counter()
    if base_info is None and raw_info is None:
        original, restored = await probe(base), await probe(raw)
    else:
        original, restored = await asyncio.gather(
            _verified_probe(base, base_info), _verified_probe(raw, raw_info)
        )
    timings = {"input_probe_s": time.perf_counter() - started}
    if restored["frames"] != original["frames"] or (
        (original["width"], original["height"]) != expected_base_size
        if expected_base_size is not None
        else original["width"] * height != original["height"] * width
    ):
        raise ValueError("SR changed frame count or exact aspect ratio")
    if expected_raw_size is not None:
        if (restored["width"], restored["height"]) != expected_raw_size:
            raise ValueError("SR changed frame count or exact aspect ratio")
        vf = plan_delivery_filter(
            restored["width"],
            restored["height"],
            width,
            height,
            geometry_mode=geometry_mode,
        )
    else:
        if restored["width"] * height != restored["height"] * width:
            raise ValueError("SR changed frame count or exact aspect ratio")
        vf = (
            None
            if (restored["width"], restored["height"]) == (width, height)
            else f"scale={width}:{height}:flags=lanczos,setsar=1"
        )
    copy_video = vf is None and restored.get("copy_compatible") is True
    if require_stream_copy and not copy_video:
        raise ValueError("single_encode SR output must support stream copy at delivery size")
    args = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-v",
        "error",
        "-xerror",
        "-copyts",
        "-noautorotate",
    ]
    if not copy_video:
        args += ["-threads", str(ENCODER_THREADS)]
    args += [
        "-i",
        str(raw),
        "-noautorotate",
        "-i",
        str(base),
        "-map",
        "0:v:0",
    ]
    args += ["-map", "1:a:0", "-c:a", "copy"] if original["audio"] else ["-an"]
    if original.get("audio_time_base"):
        # The MP4 edit list uses the movie clock, which defaults to 1 ms.
        # Keep AAC tail edits exact while also representing whole 24 fps frames.
        audio_ticks = Fraction(original["audio_time_base"]).denominator
        args += ["-movie_timescale", str(math.lcm(audio_ticks, 24))]
    if copy_video:
        args += ["-c:v", "copy"]
    else:
        args += [
            "-vf",
            vf or f"scale={width}:{height}:flags=lanczos,setsar=1",
            "-c:v",
            "libx264",
            "-threads",
            str(ENCODER_THREADS),
            "-preset",
            ENCODER_PRESET,
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    args += [
        "-fps_mode",
        "passthrough",
        "-avoid_negative_ts",
        "disabled",
        "-map_metadata",
        "1",
        "-movflags",
        "+faststart",
        str(output),
    ]
    mark = time.perf_counter()
    await command(args)
    timings["mux_or_encode_s"] = time.perf_counter() - mark
    if base_info is not None or raw_info is not None:
        mark = time.perf_counter()
        base_digest, raw_digest = await asyncio.gather(
            asyncio.to_thread(file_sha256, base),
            asyncio.to_thread(file_sha256, raw),
        )
        if base_digest != original["sha256"] or raw_digest != restored["sha256"]:
            raise ValueError("SR input media changed during finalization")
        timings["input_recheck_s"] = time.perf_counter() - mark
    mark = time.perf_counter()
    result = await probe(output)
    timings["output_probe_s"] = time.perf_counter() - mark
    if (result["width"], result["height"], result["frames"]) != (
        width,
        height,
        original["frames"],
    ):
        raise ValueError("final video geometry/frame count mismatch")
    if (
        result["audio"] != original["audio"]
        or result["start_time"] != original["start_time"]
    ):
        raise ValueError("final video changed original audio or start time")
    result["postprocess_mode"] = "stream_copy" if copy_video else "encode"
    for label, info in (("base", original), ("raw", restored), ("final", result)):
        for key, value in info.get("probe_timings", {}).items():
            timings[f"{label}_{key}"] = value
    timings["total_s"] = time.perf_counter() - started
    result["postprocess_timings"] = timings
    return result
