#!/usr/bin/env python3
"""First-time project setup: venv hint, directories, FFmpeg check."""

import subprocess
import sys
from pathlib import Path

from paths import get_config_dir, get_models_dir, get_outputs_root, get_project_root


def check_python_version():
    if sys.version_info < (3, 8):
        print("[ERROR] Python 3.8+ is required")
        sys.exit(1)
    print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor}")


def check_ffmpeg():
    try:
        subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT)
        print("[OK] FFmpeg is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[WARN] FFmpeg not found — video audio mux will be skipped")


def create_directories():
    root = get_project_root()
    for name in ("assets", "test_files"):
        (root / name).mkdir(exist_ok=True)
    get_models_dir()
    get_outputs_root()
    get_config_dir()
    print("[OK] Created models/, outputs/, config/")


def main():
    print("[INFO] Setting up ReadySR...")
    check_python_version()
    check_ffmpeg()
    create_directories()
    print("\n[OK] Setup complete. Run: ./run.sh")


if __name__ == "__main__":
    main()
