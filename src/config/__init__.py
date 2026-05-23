"""Application configuration (dev / production profiles + user preferences)."""

from config.bind import app_config, processing_settings, reload_app_config, ui_settings
from config.loader import (
    get_config,
    load_config_dict,
    resolve_environment,
    setup_logging,
)
from config.settings import AppConfig
from config.user_prefs import UserPreferences, load_user_preferences, save_user_preferences

__all__ = [
    "AppConfig",
    "UserPreferences",
    "app_config",
    "get_config",
    "reload_app_config",
    "load_config_dict",
    "load_user_preferences",
    "processing_settings",
    "resolve_environment",
    "save_user_preferences",
    "setup_logging",
    "ui_settings",
]
