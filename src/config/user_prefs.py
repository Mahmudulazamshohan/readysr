"""Per-user preferences persisted across sessions (settings.json)."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

from paths import get_config_dir  # bootstrap path only


@dataclass
class UserPreferences:
    last_output_dir: str = ""
    auto_save: bool = True
    show_notifications: bool = True
    enable_monitoring: bool = True
    auto_load_model: bool = False
    last_model: str = ""
    theme: str = "green_theme.json"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UserPreferences":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _user_defaults_path() -> Path:
    return get_config_dir() / "user.defaults.json"


def _user_settings_path() -> Path:
    return get_config_dir() / "settings.json"


def load_user_preferences() -> UserPreferences:
    """Load user prefs from settings.json, merged over user.defaults.json."""
    defaults: Dict[str, Any] = {}
    if _user_defaults_path().exists():
        with open(_user_defaults_path(), "r", encoding="utf-8") as f:
            defaults = json.load(f)

    merged = dict(defaults)
    path = _user_settings_path()
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            merged.update(json.load(f))

    return UserPreferences.from_dict(merged)


def save_user_preferences(prefs: UserPreferences) -> None:
    """Persist user preferences to settings.json."""
    path = _user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prefs.to_dict(), f, indent=2)
