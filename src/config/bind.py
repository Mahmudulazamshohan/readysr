"""Helpers to read config values from application code."""

from config.loader import get_config
from config.settings import AppConfig, ProcessingSettings, UISettings


def app_config() -> AppConfig:
    return get_config()


def processing_settings() -> ProcessingSettings:
    return get_config().processing


def ui_settings() -> UISettings:
    return get_config().ui


def reload_app_config() -> AppConfig:
    """Reload config from disk and return fresh instance."""
    return get_config(reload=True)
