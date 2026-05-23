"""Project root and runtime data paths (models, outputs, config, themes)."""

import os
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
_DEFAULT_ROOT = _SRC_DIR.parent


def get_project_root() -> Path:
    """Repository root (directory containing pyproject.toml)."""
    for candidate in (_DEFAULT_ROOT, *_DEFAULT_ROOT.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    return _DEFAULT_ROOT


def _path_from_config(relative: str) -> Path:
    root = get_project_root()
    path = root / relative
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    from config import get_config

    return _path_from_config(get_config().paths.models_dir)


def get_outputs_root() -> Path:
    from config import get_config

    return _path_from_config(get_config().paths.outputs_dir)


def get_config_dir() -> Path:
    """Config directory (bootstrap; does not load AppConfig)."""
    override = os.environ.get("READYSR_CONFIG_DIR")
    if override:
        path = Path(override).expanduser().resolve()
    else:
        path = get_project_root() / "config"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_settings_path() -> Path:
    return get_config_dir() / "settings.json"


def get_theme_path() -> Path:
    from config import get_config

    root = get_project_root()
    return root / get_config().paths.themes_dir / get_config().ui.theme_file


def get_logs_dir() -> Path:
    from config import get_config

    return _path_from_config(get_config().paths.logs_dir)
