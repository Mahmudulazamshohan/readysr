"""Load and merge configuration: default → environment → local → env vars."""

import json
import logging
import os
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Optional, Type, TypeVar

from config.settings import (
    AppConfig,
    AppMeta,
    DeviceSettings,
    FeatureSettings,
    LoggingSettings,
    PathSettings,
    ProcessingSettings,
    UISettings,
)
from paths import get_project_root

T = TypeVar("T")

_CONFIG: Optional[AppConfig] = None

_VALID_ENVIRONMENTS = frozenset({"development", "production", "dev", "prod"})


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_environment() -> str:
    """Active profile: READYSR_ENV or APP_ENV (development | production)."""
    raw = (
        os.environ.get("READYSR_ENV")
        or os.environ.get("APP_ENV")
        or "development"
    ).strip().lower()
    if raw in ("dev", "development"):
        return "development"
    if raw in ("prod", "production"):
        return "production"
    if raw not in _VALID_ENVIRONMENTS:
        logging.getLogger("readysr.config").warning(
            "Unknown environment %r, using development", raw
        )
        return "development"
    return raw


def get_config_dir_override() -> Path:
    """Directory containing JSON profile files (bootstrap path, no get_config())."""
    override = os.environ.get("READYSR_CONFIG_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return get_project_root() / "config"


def load_config_dict(environment: Optional[str] = None) -> Dict[str, Any]:
    """
    Merge configuration layers:
    1. config/default.json
    2. config/{environment}.json
    3. config/local.json (optional, gitignored)
    4. Environment variable overrides
    """
    env = environment or resolve_environment()
    config_root = get_config_dir_override()

    data = _load_json(config_root / "default.json")
    data = _deep_merge(data, _load_json(config_root / f"{env}.json"))
    data = _deep_merge(data, _load_json(config_root / "local.json"))

    data["environment"] = env

    if os.environ.get("READYSR_DEBUG", "").lower() in ("1", "true", "yes"):
        data["debug"] = True

    _apply_env_overrides(data)
    return data


def _apply_env_overrides(data: Dict[str, Any]) -> None:
    """Map READYSR_* environment variables onto config dict."""
    mapping = {
        "READYSR_DEVICE": ("device", "prefer"),
        "READYSR_FORCE_CPU": ("device", "force_cpu", _as_bool),
        "READYSR_MODELS_DIR": ("paths", "models_dir"),
        "READYSR_OUTPUTS_DIR": ("paths", "outputs_dir"),
        "READYSR_LOG_LEVEL": ("logging", "level"),
        "READYSR_MPS_MEMORY_PERCENT": ("processing", "mps_memory_limit_percent", float),
    }
    for env_key, spec in mapping.items():
        value = os.environ.get(env_key)
        if value is None or value == "":
            continue
        section, key = spec[0], spec[1]
        converter = spec[2] if len(spec) > 2 else str
        data.setdefault(section, {})[key] = converter(value)


def _as_bool(value: str) -> bool:
    return value.lower() in ("1", "true", "yes", "on")


def _dict_to_dataclass(cls: Type[T], data: Dict[str, Any]) -> T:
    if not data:
        return cls()  # type: ignore[call-arg]
    field_names = {f.name for f in fields(cls)}
    kwargs = {k: v for k, v in data.items() if k in field_names}
    return cls(**kwargs)  # type: ignore[call-arg]


def dict_to_app_config(data: Dict[str, Any]) -> AppConfig:
    return AppConfig(
        environment=data.get("environment", "development"),
        debug=bool(data.get("debug", False)),
        app=_dict_to_dataclass(AppMeta, data.get("app", {})),
        paths=_dict_to_dataclass(PathSettings, data.get("paths", {})),
        ui=_dict_to_dataclass(UISettings, data.get("ui", {})),
        processing=_dict_to_dataclass(ProcessingSettings, data.get("processing", {})),
        device=_dict_to_dataclass(DeviceSettings, data.get("device", {})),
        logging=_dict_to_dataclass(LoggingSettings, data.get("logging", {})),
        features=_dict_to_dataclass(FeatureSettings, data.get("features", {})),
    )


def get_config(reload: bool = False) -> AppConfig:
    """Return cached application configuration."""
    global _CONFIG
    if _CONFIG is None or reload:
        _CONFIG = dict_to_app_config(load_config_dict())
    return _CONFIG


def setup_logging(config: Optional[AppConfig] = None) -> None:
    """Configure stdlib logging from config."""
    cfg = config or get_config()
    root = get_project_root()
    log_dir = root / cfg.paths.logs_dir
    if cfg.logging.log_to_file:
        log_dir.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = []
    if cfg.logging.console:
        handlers.append(logging.StreamHandler())
    if cfg.logging.log_to_file:
        log_path = log_dir / cfg.logging.log_file
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    level = getattr(logging, cfg.logging.level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or [logging.StreamHandler()],
        force=True,
    )

    if cfg.debug:
        logging.getLogger("readysr").setLevel(logging.DEBUG)
