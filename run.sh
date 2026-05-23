#!/usr/bin/env bash
# Launch ReadySR: setup venv/deps only when missing, otherwise run the app
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

VENV="${VENV:-$ROOT/venv}"
PYTHON="${PYTHON:-python3}"
VENV_PYTHON="$VENV/bin/python"
PYPROJECT="$ROOT/pyproject.toml"
MARKER="$VENV/.readysr_deps_installed"

export READYSR_ENV="${READYSR_ENV:-development}"

run_app() {
  exec "$VENV_PYTHON" -m main "$@"
}

needs_setup() {
  [[ ! -x "$VENV_PYTHON" ]] && return 0
  [[ ! -f "$MARKER" ]] && return 0
  [[ "$PYPROJECT" -nt "$MARKER" ]] && return 0
  return 1
}

if ! needs_setup; then
  run_app "$@"
fi

if ! command -v "$PYTHON" &>/dev/null; then
  echo "[ERROR] $PYTHON not found. Install Python 3.8+ or set PYTHON=python3.12"
  exit 1
fi

if [[ ! -d "$VENV" ]]; then
  echo "[INFO] Creating virtual environment at $VENV"
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck source=/dev/null
source "$VENV/bin/activate"

echo "[INFO] Installing package (editable) and dependencies"
pip install -q --upgrade pip
pip install -q -e .
touch "$MARKER"

run_app "$@"
