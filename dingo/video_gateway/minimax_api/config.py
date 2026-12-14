# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration model and strict validation for MiniMax-compatible API routes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from dingo.video_gateway.config import HttpConfig, PoolConfig

_VALID_RESOLUTIONS = frozenset({"768P", "1080P", "2K"})
_VALID_RATIOS = frozenset({"21:9", "16:9", "4:3", "1:1", "3:4", "9:16"})
_VALID_WATERMARK_POSITIONS = frozenset(
    {"bottom_right", "top_right", "bottom_left", "top_left", "center"}
)
_VALID_X264_PRESETS = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}
)
_DEFAULT_MAX_JSON_BODY_BYTES = 128 * 1024 * 1024


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _only(data: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown keys: {', '.join(unknown)}")


def _bool(data: Mapping[str, Any], key: str, default: bool, name: str) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise TypeError(f"{name}.{key} must be a boolean")
    return value


def _optional_str(data: Mapping[str, Any], key: str, name: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}.{key} must be a non-empty string or null")
    return value.strip()


def _optional_resolution(
    data: Mapping[str, Any], key: str, default: str | None, name: str
) -> str | None:
    if key not in data:
        return default
    value = data[key]
    if value is None:
        return None
    if not isinstance(value, str) or value not in _VALID_RESOLUTIONS:
        raise ValueError(
            f"{name}.{key} must be one of {sorted(_VALID_RESOLUTIONS)} or null"
        )
    return value


def _optional_duration(
    data: Mapping[str, Any], key: str, default: int | None, name: str
) -> int | None:
    if key not in data:
        return default
    value = data[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 4 <= value <= 15:
        raise ValueError(f"{name}.{key} must be an integer between 4 and 15 or null")
    return value


def _optional_ratio(
    data: Mapping[str, Any], key: str, default: str | None, name: str
) -> str | None:
    if key not in data:
        return default
    value = data[key]
    if value is None:
        return None
    if not isinstance(value, str) or value not in _VALID_RATIOS:
        raise ValueError(f"{name}.{key} must be one of {sorted(_VALID_RATIOS)} or null")
    return value


@dataclass(frozen=True, slots=True)
class AssetStorageConfig:
    """Extension hook for resolving mm_file://{file_id} from external object storage."""

    enabled: bool = False
    provider: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MediaSourcesConfig:
    allow_base64: bool = True
    allow_multipart: bool = True
    allow_http_url: bool = False
    asset_storage: AssetStorageConfig = field(default_factory=AssetStorageConfig)


@dataclass(frozen=True, slots=True)
class MinimaxDefaultsConfig:
    v2_resolution: str | None = None
    v2_duration: int | None = None
    v1_resolution: str | None = "768P"
    v1_duration: int | None = 6
    v1_t2v_ratio: str | None = "16:9"
    ignore_unsupported_flags: bool = False


@dataclass(frozen=True, slots=True)
class MinimaxModelRoute:
    public_model: str
    fl2va_model: str | None = None
    ref2va_model: str | None = None
    regeneration_model: str | None = None


@dataclass(frozen=True, slots=True)
class WatermarkConfig:
    enabled: bool = False
    image_path: str | None = None
    text: str | None = None
    font_path: str | None = None
    position: str = "bottom_right"
    scale_ratio: float = 0.06
    margin_ratio: float = 0.025
    opacity: float = 0.78
    preset: str = "veryfast"
    crf: int = 18
    threads: int = 4
    embed_metadata: bool = False
    producer: str = "Dingo"
    model_override: str | None = None
    aigc_metadata: Mapping[str, str] = field(default_factory=dict)

    def to_task_spec(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "text": self.text,
            "font_path": self.font_path,
            "position": self.position,
            "scale_ratio": self.scale_ratio,
            "margin_ratio": self.margin_ratio,
            "opacity": self.opacity,
            "preset": self.preset,
            "crf": self.crf,
            "threads": self.threads,
            "embed_metadata": self.embed_metadata,
            "producer": self.producer,
            "model_override": self.model_override,
            "aigc_metadata": dict(self.aigc_metadata),
        }


@dataclass(frozen=True, slots=True)
class MinimaxApiConfig:
    enabled: bool = False
    public_base_url: str | None = None
    max_json_body_bytes: int = _DEFAULT_MAX_JSON_BODY_BYTES
    v1_compat_enabled: bool = True
    defaults: MinimaxDefaultsConfig = field(default_factory=MinimaxDefaultsConfig)
    media_sources: MediaSourcesConfig = field(default_factory=MediaSourcesConfig)
    watermark: WatermarkConfig = field(default_factory=WatermarkConfig)
    models: Mapping[str, MinimaxModelRoute] = field(default_factory=dict)

    def content_url(self, task_id: str) -> str:
        """Return relative content path by default; only prepend explicit public_base_url."""
        relative = f"/v2/video_generation/{task_id}/content"
        if self.public_base_url:
            return f"{self.public_base_url}{relative}"
        return relative

    def resolve_model(self, public_model: str) -> MinimaxModelRoute | None:
        return self.models.get(public_model)


def _parse_asset_storage(raw: Any) -> AssetStorageConfig:
    if raw is None:
        return AssetStorageConfig()
    data = _mapping(raw, "minimax_api.media_sources.asset_storage")
    _only(data, {"enabled", "provider", "options"}, "minimax_api.media_sources.asset_storage")
    enabled = _bool(data, "enabled", False, "minimax_api.media_sources.asset_storage")
    provider = _optional_str(data, "provider", "minimax_api.media_sources.asset_storage")
    options = data.get("options", {})
    if not isinstance(options, Mapping):
        raise TypeError("minimax_api.media_sources.asset_storage.options must be a mapping")
    if enabled and provider is None:
        raise ValueError(
            "minimax_api.media_sources.asset_storage.provider is required when enabled"
        )
    return AssetStorageConfig(enabled=enabled, provider=provider, options=dict(options))


def _parse_media_sources(raw: Any) -> MediaSourcesConfig:
    if raw is None:
        return MediaSourcesConfig()
    data = _mapping(raw, "minimax_api.media_sources")
    _only(
        data,
        {"allow_base64", "allow_multipart", "allow_http_url", "asset_storage"},
        "minimax_api.media_sources",
    )
    return MediaSourcesConfig(
        allow_base64=_bool(data, "allow_base64", True, "minimax_api.media_sources"),
        allow_multipart=_bool(data, "allow_multipart", True, "minimax_api.media_sources"),
        allow_http_url=_bool(data, "allow_http_url", False, "minimax_api.media_sources"),
        asset_storage=_parse_asset_storage(data.get("asset_storage")),
    )


def _parse_defaults(raw: Any) -> MinimaxDefaultsConfig:
    if raw is None:
        return MinimaxDefaultsConfig()
    data = _mapping(raw, "minimax_api.defaults")
    _only(
        data,
        {
            "v2_resolution",
            "v2_duration",
            "v1_resolution",
            "v1_duration",
            "v1_t2v_ratio",
            "ignore_unsupported_flags",
        },
        "minimax_api.defaults",
    )
    return MinimaxDefaultsConfig(
        v2_resolution=_optional_resolution(data, "v2_resolution", None, "minimax_api.defaults"),
        v2_duration=_optional_duration(data, "v2_duration", None, "minimax_api.defaults"),
        v1_resolution=_optional_resolution(data, "v1_resolution", "768P", "minimax_api.defaults"),
        v1_duration=_optional_duration(data, "v1_duration", 6, "minimax_api.defaults"),
        v1_t2v_ratio=_optional_ratio(data, "v1_t2v_ratio", "16:9", "minimax_api.defaults"),
        ignore_unsupported_flags=_bool(
            data, "ignore_unsupported_flags", False, "minimax_api.defaults"
        ),
    )


def _parse_watermark(raw: Any) -> WatermarkConfig:
    if raw is None:
        return WatermarkConfig()
    data = _mapping(raw, "minimax_api.watermark")
    _only(
        data,
        {
            "enabled",
            "image_path",
            "text",
            "font_path",
            "position",
            "scale_ratio",
            "margin_ratio",
            "opacity",
            "preset",
            "crf",
            "threads",
            "embed_metadata",
            "producer",
            "model_override",
            "aigc_metadata",
        },
        "minimax_api.watermark",
    )
    enabled = _bool(data, "enabled", False, "minimax_api.watermark")
    image_path = _optional_str(data, "image_path", "minimax_api.watermark")
    text = _optional_str(data, "text", "minimax_api.watermark")
    font_path = _optional_str(data, "font_path", "minimax_api.watermark")
    position = data.get("position", "bottom_right")
    if not isinstance(position, str) or position not in _VALID_WATERMARK_POSITIONS:
        raise ValueError(
            f"minimax_api.watermark.position must be one of {sorted(_VALID_WATERMARK_POSITIONS)}"
        )
    scale_ratio = data.get("scale_ratio", 0.06)
    if isinstance(scale_ratio, bool) or not isinstance(scale_ratio, (int, float)) or not 0.02 <= float(scale_ratio) <= 0.25:
        raise ValueError("minimax_api.watermark.scale_ratio must be between 0.02 and 0.25")
    margin_ratio = data.get("margin_ratio", 0.025)
    if isinstance(margin_ratio, bool) or not isinstance(margin_ratio, (int, float)) or not 0.0 <= float(margin_ratio) <= 0.2:
        raise ValueError("minimax_api.watermark.margin_ratio must be between 0.0 and 0.2")
    opacity = data.get("opacity", 0.78)
    if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not 0.05 <= float(opacity) <= 1.0:
        raise ValueError("minimax_api.watermark.opacity must be between 0.05 and 1.0")
    preset = data.get("preset", "veryfast")
    if not isinstance(preset, str) or preset not in _VALID_X264_PRESETS:
        raise ValueError(
            f"minimax_api.watermark.preset must be one of {sorted(_VALID_X264_PRESETS)}"
        )
    crf = data.get("crf", 18)
    if isinstance(crf, bool) or not isinstance(crf, int) or not 10 <= crf <= 35:
        raise ValueError("minimax_api.watermark.crf must be an integer between 10 and 35")
    threads = data.get("threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 16:
        raise ValueError("minimax_api.watermark.threads must be an integer between 1 and 16")
    embed_metadata = _bool(data, "embed_metadata", False, "minimax_api.watermark")
    producer = _optional_str(data, "producer", "minimax_api.watermark") or "Dingo"
    model_override = _optional_str(data, "model_override", "minimax_api.watermark")
    raw_meta = data.get("aigc_metadata")
    if raw_meta is None:
        aigc_metadata: dict[str, str] = {}
    else:
        meta_map = _mapping(raw_meta, "minimax_api.watermark.aigc_metadata")
        aigc_metadata = {}
        for k, v in meta_map.items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str):
                raise ValueError("minimax_api.watermark.aigc_metadata must map non-empty strings to strings")
            aigc_metadata[k.strip()] = v
    return WatermarkConfig(
        enabled=enabled,
        image_path=image_path,
        text=text,
        font_path=font_path,
        position=position,
        scale_ratio=float(scale_ratio),
        margin_ratio=float(margin_ratio),
        opacity=float(opacity),
        preset=preset,
        crf=crf,
        threads=threads,
        embed_metadata=embed_metadata,
        producer=producer,
        model_override=model_override,
        aigc_metadata=aigc_metadata,
    )


def _validate_public_base_url(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError(
            "minimax_api.public_base_url must be an http(s) origin/path without query or fragment"
        )
    return value.rstrip("/")


def parse_minimax_api(
    raw: Any,
    pools_by_model: Mapping[str, PoolConfig],
    upscale_routes: Mapping[str, str],
    http: HttpConfig,
) -> MinimaxApiConfig:
    if raw is None:
        return MinimaxApiConfig()
    data = _mapping(raw, "minimax_api")
    _only(
        data,
        {
            "enabled",
            "public_base_url",
            "max_json_body_bytes",
            "v1_compat_enabled",
            "defaults",
            "media_sources",
            "watermark",
            "models",
        },
        "minimax_api",
    )
    enabled = _bool(data, "enabled", False, "minimax_api")
    public_base_url = _validate_public_base_url(
        _optional_str(data, "public_base_url", "minimax_api")
    )
    v1_compat_enabled = _bool(data, "v1_compat_enabled", True, "minimax_api")
    default_json_cap = min(_DEFAULT_MAX_JSON_BODY_BYTES, http.max_body_bytes)
    max_json_body_bytes = data.get("max_json_body_bytes", default_json_cap)
    if (
        isinstance(max_json_body_bytes, bool)
        or not isinstance(max_json_body_bytes, int)
        or max_json_body_bytes <= 0
    ):
        raise ValueError("minimax_api.max_json_body_bytes must be a positive integer")
    if max_json_body_bytes > http.max_body_bytes:
        raise ValueError(
            "minimax_api.max_json_body_bytes must not exceed http.max_body_bytes"
        )
    defaults = _parse_defaults(data.get("defaults"))
    media_sources = _parse_media_sources(data.get("media_sources"))
    watermark = _parse_watermark(data.get("watermark"))

    raw_models = data.get("models", {})
    if not isinstance(raw_models, Mapping):
        raise TypeError("minimax_api.models must be a mapping")
    models: dict[str, MinimaxModelRoute] = {}
    for public_name, entry in raw_models.items():
        if not isinstance(public_name, str) or not public_name.strip():
            raise ValueError("minimax_api.models keys must be non-empty strings")
        key = public_name.strip()
        if key in models:
            raise ValueError(f"duplicate minimax_api model alias: {key!r}")
        route_data = _mapping(entry, f"minimax_api.models.{key}")
        _only(
            route_data,
            {"fl2va_model", "ref2va_model", "regeneration_model"},
            f"minimax_api.models.{key}",
        )
        fl2va_model = _optional_str(route_data, "fl2va_model", f"minimax_api.models.{key}")
        ref2va_model = _optional_str(route_data, "ref2va_model", f"minimax_api.models.{key}")
        regen_explicit = "regeneration_model" in route_data
        regeneration_model = _optional_str(
            route_data, "regeneration_model", f"minimax_api.models.{key}"
        )
        if fl2va_model is None and ref2va_model is None and regeneration_model is None:
            raise ValueError(
                f"minimax_api.models.{key} must configure at least one target model"
            )
        if fl2va_model is not None:
            pool = pools_by_model.get(fl2va_model)
            if pool is None or pool.adapter.name != "minimax_h3" or pool.adapter.workflow != "fl2va":
                raise ValueError(
                    f"minimax_api.models.{key}.fl2va_model must reference a configured minimax_h3 fl2va model"
                )
        if ref2va_model is not None:
            pool = pools_by_model.get(ref2va_model)
            if pool is None or pool.adapter.name != "minimax_h3" or pool.adapter.workflow != "ref2va":
                raise ValueError(
                    f"minimax_api.models.{key}.ref2va_model must reference a configured minimax_h3 ref2va model"
                )
        if not regen_explicit and fl2va_model is not None and fl2va_model in upscale_routes:
            regeneration_model = fl2va_model
        if regeneration_model is not None and regeneration_model not in upscale_routes:
            raise ValueError(
                f"minimax_api.models.{key}.regeneration_model must reference a model in upscale_routes"
            )
        models[key] = MinimaxModelRoute(
            public_model=key,
            fl2va_model=fl2va_model,
            ref2va_model=ref2va_model,
            regeneration_model=regeneration_model,
        )

    if enabled and not models:
        raise ValueError("minimax_api.models must configure at least one model when enabled")

    return MinimaxApiConfig(
        enabled=enabled,
        public_base_url=public_base_url,
        max_json_body_bytes=max_json_body_bytes,
        v1_compat_enabled=v1_compat_enabled,
        defaults=defaults,
        media_sources=media_sources,
        watermark=watermark,
        models=models,
    )
