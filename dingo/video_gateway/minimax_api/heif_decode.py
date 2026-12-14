# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime ctypes bindings for libheif's HEIC/HEIF decode API.

Mirrors ``lib/llm/src/preprocessor/media/heif_decode.rs`` from H3-Image:
loads ``libheif.so.1`` via ``dlopen`` at runtime (with ``libheif-plugin-libde265``
providing HEVC decoding) so Video Gateway requires zero compile-time or Python
package dependencies and degrades gracefully to HTTP 415 when ``libheif1`` is
not installed in the runtime image.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import logging
import struct
from typing import Final

_LOGGER = logging.getLogger(__name__)

_HEIF_ERROR_OK: Final[int] = 0
_HEIF_COMPRESSION_HEVC: Final[int] = 1
_HEIF_COLORSPACE_RGB: Final[int] = 1
_HEIF_CHROMA_INTERLEAVED_RGB: Final[int] = 10
_HEIF_CHANNEL_INTERLEAVED: Final[int] = 10
_DEFAULT_DECODE_THREADS: Final[int] = 2

_HEIF_BRANDS: Final[frozenset[bytes]] = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"}
)
_AVIF_BRANDS: Final[frozenset[bytes]] = frozenset({b"avif", b"avis"})
_HEIC_MAJOR_BRANDS: Final[frozenset[bytes]] = frozenset({b"heic", b"heix", b"hevc", b"hevx"})
_LIBHEIF_CANDIDATES: Final[tuple[str, ...]] = (
    "libheif.so.1",
    "libheif.so",
    "libheif.1.dylib",
    "libheif.dylib",
)


class HeifUnavailableError(RuntimeError):
    """Raised when libheif.so.1 (or its HEVC decoder plugin) is unavailable."""


class HeifLimitExceededError(ValueError):
    """Raised when HEIF image dimensions or decoded buffer exceed safety bounds."""


class HeifDecodeError(ValueError):
    """Raised when a HEIC/HEIF container or bitstream cannot be decoded."""


@dataclass(frozen=True, slots=True)
class DecodedHeif:
    width: int
    height: int
    rgb: bytes


class _HeifError(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("subcode", ctypes.c_int),
        ("message", ctypes.c_char_p),
    ]

    def check(self) -> None:
        if self.code == _HEIF_ERROR_OK:
            return
        msg = (
            self.message.decode("utf-8", errors="replace")
            if self.message
            else "unknown libheif error"
        )
        raise HeifDecodeError(f"libheif error ({self.code}/{self.subcode}): {msg}")


class _LibHeif:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

        self.context_alloc = lib.heif_context_alloc
        self.context_alloc.argtypes = []
        self.context_alloc.restype = ctypes.c_void_p

        self.context_free = lib.heif_context_free
        self.context_free.argtypes = [ctypes.c_void_p]
        self.context_free.restype = None

        self.set_max_size = getattr(lib, "heif_context_set_maximum_image_size_limit", None)
        if self.set_max_size is not None:
            self.set_max_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.set_max_size.restype = None

        self.set_max_threads = getattr(lib, "heif_context_set_max_decoding_threads", None)
        if self.set_max_threads is not None:
            self.set_max_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.set_max_threads.restype = None

        self.read_memory_no_copy = lib.heif_context_read_from_memory_without_copy
        self.read_memory_no_copy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self.read_memory_no_copy.restype = _HeifError

        self.get_primary_handle = lib.heif_context_get_primary_image_handle
        self.get_primary_handle.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.get_primary_handle.restype = _HeifError

        self.handle_release = lib.heif_image_handle_release
        self.handle_release.argtypes = [ctypes.c_void_p]
        self.handle_release.restype = None

        self.handle_get_width = lib.heif_image_handle_get_width
        self.handle_get_width.argtypes = [ctypes.c_void_p]
        self.handle_get_width.restype = ctypes.c_int

        self.handle_get_height = lib.heif_image_handle_get_height
        self.handle_get_height.argtypes = [ctypes.c_void_p]
        self.handle_get_height.restype = ctypes.c_int

        self.decode_image = lib.heif_decode_image
        self.decode_image.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.decode_image.restype = _HeifError

        self.image_release = lib.heif_image_release
        self.image_release.argtypes = [ctypes.c_void_p]
        self.image_release.restype = None

        self.image_get_plane_readonly = lib.heif_image_get_plane_readonly
        self.image_get_plane_readonly.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self.image_get_plane_readonly.restype = ctypes.c_void_p

        self.image_get_width = lib.heif_image_get_width
        self.image_get_width.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.image_get_width.restype = ctypes.c_int

        self.image_get_height = lib.heif_image_get_height
        self.image_get_height.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.image_get_height.restype = ctypes.c_int

        self.have_decoder = getattr(lib, "heif_have_decoder_for_format", None)
        if self.have_decoder is not None:
            self.have_decoder.argtypes = [ctypes.c_int]
            self.have_decoder.restype = ctypes.c_int


@lru_cache(maxsize=1)
def _load_libheif() -> _LibHeif | None:
    for candidate in _LIBHEIF_CANDIDATES:
        try:
            lib = ctypes.CDLL(candidate)
        except OSError:
            continue
        try:
            api = _LibHeif(lib)
        except AttributeError:
            continue
        if api.have_decoder is not None and api.have_decoder(_HEIF_COMPRESSION_HEVC) == 0:
            _LOGGER.warning(
                "libheif loaded (%s) without an HEVC decoder plugin (install libheif-plugin-libde265)",
                candidate,
            )
            return None
        return api
    return None


def available() -> bool:
    """Return True when libheif.so.1 with HEVC decoding support is loaded."""
    return _load_libheif() is not None


def is_heif_container(data: bytes) -> bool:
    """Detect static HEIC/HEIF ISO-BMFF containers via their ``ftyp`` box without decoding."""
    if len(data) < 12 or data[4:8] != b"ftyp":
        return False
    major = data[8:12]
    if major in _HEIF_BRANDS:
        return True
    box_size = struct.unpack(">I", data[0:4])[0]
    end = min(box_size, len(data), 128) if box_size >= 16 else min(len(data), 64)
    has_heif_compat = False
    has_avif_compat = False
    off = 16
    while off + 4 <= end:
        brand = data[off : off + 4]
        if brand in _HEIF_BRANDS:
            has_heif_compat = True
        elif brand in _AVIF_BRANDS:
            has_avif_compat = True
        off += 4
    if has_heif_compat:
        return True
    return major == b"mif1" and not has_avif_compat


def heif_mime(data: bytes) -> str:
    """Return canonical MIME type (``image/heic`` or ``image/heif``) for an ISO-BMFF HEIF input."""
    if len(data) >= 12 and data[8:12] in _HEIC_MAJOR_BRANDS:
        return "image/heic"
    return "image/heif"


def decode_rgb8(
    data: bytes,
    *,
    max_side: int = 5760,
    max_decode_bytes: int = 256 * 1024 * 1024,
) -> DecodedHeif:
    """Decode the primary image of a HEIC/HEIF container into packed 8-bit RGB.

    ``libheif`` automatically applies container rotation/mirror transforms
    (``irot``/``imir``) and stitches Apple tiled-grid HEIC images.
    """
    api = _load_libheif()
    if api is None:
        raise HeifUnavailableError("HEIC/HEIF decoding is unavailable on this deployment")

    ctx = api.context_alloc()
    if not ctx:
        raise HeifDecodeError("heif_context_alloc failed")

    handle = ctypes.c_void_p()
    img = ctypes.c_void_p()
    # Keep a dedicated ctypes buffer alive across libheif's no-copy read lifetime.
    buf = ctypes.create_string_buffer(data, len(data))
    try:
        if api.set_max_size is not None:
            api.set_max_size(ctx, int(max_side))
        if api.set_max_threads is not None:
            api.set_max_threads(ctx, _DEFAULT_DECODE_THREADS)
        api.read_memory_no_copy(ctx, ctypes.cast(buf, ctypes.c_void_p), len(data), None).check()
        api.get_primary_handle(ctx, ctypes.byref(handle)).check()
        if not handle.value:
            raise HeifDecodeError("null primary image handle")

        hw = int(api.handle_get_width(handle.value))
        hh = int(api.handle_get_height(handle.value))
        if hw <= 0 or hh <= 0:
            raise HeifDecodeError("HEIF image reported non-positive dimensions")
        if max(hw, hh) > max_side or hw * hh * 4 > max_decode_bytes:
            raise HeifLimitExceededError(
                f"HEIF dimensions {hw}x{hh} exceed decode safety bounds"
            )

        api.decode_image(
            handle.value,
            ctypes.byref(img),
            _HEIF_COLORSPACE_RGB,
            _HEIF_CHROMA_INTERLEAVED_RGB,
            None,
        ).check()
        if not img.value:
            raise HeifDecodeError("heif_decode_image returned null")

        w = int(api.image_get_width(img.value, _HEIF_CHANNEL_INTERLEAVED))
        h = int(api.image_get_height(img.value, _HEIF_CHANNEL_INTERLEAVED))
        stride_c = ctypes.c_int(0)
        plane_ptr = api.image_get_plane_readonly(
            img.value, _HEIF_CHANNEL_INTERLEAVED, ctypes.byref(stride_c)
        )
        stride = int(stride_c.value)
        if w <= 0 or h <= 0 or stride <= 0 or not plane_ptr:
            raise HeifDecodeError("HEIF decoded RGB plane was empty")
        row_bytes = w * 3
        if stride < row_bytes or max(w, h) > max_side or w * h * 4 > max_decode_bytes:
            raise HeifLimitExceededError("HEIF decoded buffer exceeds safety bounds")

        raw_plane = ctypes.string_at(plane_ptr, stride * h)
        if stride == row_bytes:
            rgb = raw_plane
        else:
            rgb = b"".join(
                raw_plane[y * stride : y * stride + row_bytes] for y in range(h)
            )
        return DecodedHeif(width=w, height=h, rgb=rgb)
    finally:
        if img.value:
            api.image_release(img.value)
        if handle.value:
            api.handle_release(handle.value)
        api.context_free(ctx)
