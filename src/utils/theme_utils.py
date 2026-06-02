"""CustomTkinter color themes (discovery, apply, accent colors)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import customtkinter as ctk

from paths import get_project_root

# Display label -> theme JSON filename
THEME_CHOICES: Dict[str, str] = {
    "ReadySR Green": "green_theme.json",
    "Dracula": "dracula_theme.json",
}

THEME_ACCENTS: Dict[str, str] = {
    "green_theme.json": "#08CB00",
    "dracula_theme.json": "#bd93f9",
}

DEFAULT_THEME_FILE = "green_theme.json"


def get_themes_dir() -> Path:
    from config import get_config

    return get_project_root() / get_config().paths.themes_dir


def list_theme_filenames() -> List[str]:
    """All ``*.json`` theme files in the themes directory."""
    themes_dir = get_themes_dir()
    if not themes_dir.is_dir():
        return [DEFAULT_THEME_FILE]
    files = sorted(p.name for p in themes_dir.glob("*.json"))
    return files or [DEFAULT_THEME_FILE]


def list_theme_options() -> List[Tuple[str, str]]:
    """(display label, filename) pairs for UI selectors."""
    known = {filename: label for label, filename in THEME_CHOICES.items()}
    options: List[Tuple[str, str]] = []
    for filename in list_theme_filenames():
        label = known.get(filename, _label_from_filename(filename))
        options.append((label, filename))
    return options


def _label_from_filename(filename: str) -> str:
    stem = Path(filename).stem.replace("_", " ")
    return stem.title()


def theme_display_name(theme_file: str) -> str:
    for label, filename in THEME_CHOICES.items():
        if filename == theme_file:
            return label
    return _label_from_filename(theme_file)


def resolve_theme_file(theme_file: str | None) -> str:
    """Return a valid theme filename, falling back to default."""
    if not theme_file:
        return DEFAULT_THEME_FILE
    path = get_themes_dir() / theme_file
    if path.is_file():
        return theme_file
    return DEFAULT_THEME_FILE


def get_theme_path(theme_file: str | None = None) -> Path:
    if theme_file is None:
        from config import get_config

        theme_file = get_config().ui.theme_file
    filename = resolve_theme_file(theme_file)
    return get_themes_dir() / filename


def get_accent_color(theme_file: str | None = None) -> str:
    filename = resolve_theme_file(theme_file)
    return THEME_ACCENTS.get(filename, "#08CB00")


def apply_theme(theme_file: str | None = None) -> str:
    """Apply a CustomTkinter color theme. Returns the resolved filename."""
    filename = resolve_theme_file(theme_file)
    ctk.set_default_color_theme(str(get_themes_dir() / filename))
    return filename
