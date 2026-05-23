# AGENTS.md - ReadySR AI Assistant Guide

## Project Identity

ReadySR is an AI-powered image and video restoration **desktop application** (CustomTkinter GUI). Spandrel loads super-resolution, face restoration, and denoising models. **GUI only** — no CLI enhancement pipeline in this repo.

## Repository Layout

Python **src layout** with code directly under `src/` (no `src/readysr/` package folder). Runtime assets and JSON profiles stay at the **repository root**.

```
readysr/                          # repo root (pyproject.toml lives here)
├── pyproject.toml                # distribution name: readysr
├── run.sh                        # venv + pip install -e . + python -m main
├── app.py                        # shim → main.main()
├── requirements.txt
│
├── src/                          # on PYTHONPATH (editable install)
│   ├── __main__.py               # python -m main
│   ├── main.py                   # ReadySrApp, bootstrap()
│   ├── paths.py                  # get_project_root(), models/, outputs/, themes
│   ├── config/                   # Python: loader, settings, user_prefs (NOT JSON)
│   ├── core/
│   │   ├── model_manager.py
│   │   └── processing.py         # ImageProcessor, VideoProcessor, BatchProcessor
│   ├── ui/
│   │   ├── components/
│   │   └── dialogs/
│   └── utils/
│       ├── device_utils.py
│       ├── file_utils.py
│       └── image_utils.py
│
├── config/                       # JSON profiles (committed + gitignored)
│   ├── default.json
│   ├── development.json
│   ├── production.json
│   ├── user.defaults.json
│   ├── local.json.example
│   └── settings.json             # gitignored user prefs
│
├── tests/
├── scripts/                      # setup.py, benchmark.py
├── docs/                         # AGENTS.md, CLAUDE.md, CONFIG.md, guides
├── themes/                       # CustomTkinter JSON (e.g. green_theme.json)
├── models/                       # gitignored .pth / .safetensors
├── outputs/                      # gitignored; outputs/YYYY-MM-DD/
└── openspec/
```

### Import convention

With `pip install -e .` or `pythonpath = ["src"]`, use **top-level modules under `src/`**:

```python
from core import ModelManager, ImageProcessor, VideoProcessor
from config import get_config, load_user_preferences, setup_logging
from paths import get_project_root, get_models_dir, get_dated_output_dir
from utils.file_utils import build_output_path, get_dated_output_dir
from utils.device_utils import get_optimal_device, cleanup_gpu_memory
```

Do **not** use `from readysr.*` — that package folder was removed.

| Path | Meaning |
|------|---------|
| `config/` (repo root) | JSON files merged by `src/config/loader.py` |
| `src/config/` | Python package `config` (import `from config import ...`) |

### Entry points

| Command | Purpose |
|---------|---------|
| `./run.sh` | Recommended; sets `READYSR_ENV=development`, runs `python -m main` |
| `python -m main` | GUI after `pip install -e .` |
| `readysr` | Console script → `main:main` (same GUI) |
| `python app.py` | Root shim |

## Output Files (required convention)

All enhanced media → **`outputs/YYYY-MM-DD/`** at repo root.

| Rule | Detail |
|------|--------|
| Root | `outputs/` (from `paths.get_outputs_root()` / config `paths.outputs_dir`) |
| Subfolder | `outputs/YYYY-MM-DD/` — default GUI output directory |
| Naming | `{stem}_upscaled.{ext}` or `{stem}_{random6}_upscaled.{ext}` on collision |
| Git | `outputs/*` gitignored; `outputs/.gitkeep` tracked |

**Helpers** (`utils.file_utils`, `paths`):

- `get_outputs_root()` — ensures `outputs/` exists
- `get_dated_output_dir()` — today's folder under outputs
- `build_output_path(input_path, output_directory=None, media_type='image'|'video')`

**GUI:** `ProcessingControlPanel` defaults to `get_dated_output_dir()`; user prefs restore `last_output_dir`.

## Configuration

Layered JSON: `config/default.json` → `config/{development|production}.json` → `config/local.json` (gitignored) → `READYSR_*` env vars.

User UI state: `config/user.defaults.json` + `config/settings.json` (gitignored).

Full key reference: [CONFIG.md](CONFIG.md).

```python
from config import get_config, processing_settings, ui_settings, setup_logging
from config import load_user_preferences, save_user_preferences

setup_logging()
cfg = get_config()
cfg.processing.default_fidelity
cfg.should_preserve_video_audio()
```

**Wired in code:** processors (`ImageProcessor` / `VideoProcessor`), `device_utils`, `model_manager` (`test_mps_on_load`), `ProgressPanel`, `ProcessingControlPanel`, `main.py` (window, theme, features, auto-load model).

```bash
READYSR_ENV=development ./run.sh   # default in run.sh
READYSR_ENV=production ./run.sh
```

## Data Flow

```
GUI (main.py) → ModelManager.load_model(key|path) → ImageProcessor|VideoProcessor → outputs/YYYY-MM-DD/
```

1. User selects model key (e.g. `RealESRGAN_4x`) or custom `.pth` path
2. `ModelManager` resolves key → `models/{file_name}`, loads via Spandrel, device + optional MPS test
3. Processor: preprocess → tensor → inference (tile / CPU fallback on error) → postprocess → save
4. `cleanup_gpu_memory()` after operations

## Core Classes

### ModelManager (`src/core/model_manager.py`)

- `get_popular_models()` — registry: super_resolution, face_restore, denoise, …
- `download_model(model_key, progress_callback)` — HTTP / gdown → `models/`
- `load_model(model_path, device='auto')` — key or path; respects `device.test_mps_on_load`
- `scan_local_models()` — `models/*.pth`, `.safetensors`, etc.

### ImageProcessor (`src/core/processing.py`)

- `process_image(..., fidelity=None)` — uses `processing.default_fidelity` from config when omitted
- Tile path when memory > `processing.tile_memory_threshold_gb` (not for `face_restore`)
- Face category: resize/pad to `processing.face_input_size`; CodeFormer `model.model.w = fidelity`
- Save quality from `processing.image_save_quality`

### VideoProcessor (`src/core/processing.py`)

- Frame-by-frame; preview every `video_preview_interval_frames`; GPU cleanup interval from config
- FFmpeg audio mux when `should_preserve_video_audio()` and FFmpeg available
- Codec fallback: avc1 → H264 → XVID → mp4v (dimension limit `max_mp4v_dimension`)

### BatchProcessor (`src/core/processing.py`)

- Sequential files; delegates to image/video processors

## Model Registry (examples)

| Key | Category | Scale | File |
|-----|----------|-------|------|
| RealESRGAN_4x | super_resolution | 4x | RealESRGAN_x4plus.pth |
| RealESRGAN_2x | super_resolution | 2x | RealESRGAN_x2plus.pth |
| UltraSharp_4x | super_resolution | 4x | 4x-UltraSharp.pth |
| CodeFormer | face_restore | 1x | codeformer.pth |
| GFPGAN_1_4 | face_restore | 1x | GFPGANv1.4.pth |
| NAFNet_SIDD | denoise | 1x | NAFNet-SIDD-width64.pth |

## Device Handling

Priority: MPS > CUDA > CPU (`utils.device_utils.get_optimal_device()`, config `device.prefer` / `force_cpu`).

- `handle_mps_fallback()`, `is_mps_error()`, `is_memory_error()`
- `calculate_safe_tile_size()` — uses `max_tile_memory_gb`, `max_mps_tile_dimension`
- `optimize_for_macos()` — `processing.mps_memory_limit_percent`

## Error Recovery

1. Direct GPU inference  
2. Memory error → tiled processing  
3. MPS error → CPU fallback  
4. Other → raise to caller  

## Dependencies

**Core:** torch, torchvision, spandrel, spandrel_extra_arches, opencv-python, Pillow, customtkinter, numpy, scipy, tqdm, psutil, gdown, requests (`requirements.txt` + `pyproject.toml`).

**External:** FFmpeg for video audio (`brew install ffmpeg` on macOS).

## Development Commands

```bash
./run.sh
pip install -e ".[dev]"
python -m main
readysr                    # console script, same as main

python -c "from core import ModelManager, ImageProcessor; print('[OK]')"
python -m pytest tests/ -v
python scripts/setup.py
```

## Coding Conventions

1. No emoji in logs — `[OK]`, `INFO:`, `[ERROR]`
2. Device fallback on all inference paths
3. `cleanup_gpu_memory()` after processing batches/tiles
4. Optional `progress_callback` on long operations
5. ModelManager: registry **keys** and file paths
6. Tiles when estimated memory > config threshold (except `face_restore`)
7. Video: attempt FFmpeg audio mux per config
8. Outputs only under `outputs/` (prefer dated subdirs)
9. Repo paths via `paths` + config — not hardcoded `models/` at cwd
10. Edits under `src/`; JSON profiles under root `config/`

## Adding a New Model

In `src/core/model_manager.py` → `get_popular_models()`: `name`, `description`, `category`, `scale`, `url`, `file_name`. Must be Spandrel-compatible. Update `ui/components/model_selection_panel.py` category filter if needed.

## Adding a UI Component

1. `src/ui/components/<name>.py` (subclass `ctk.CTkFrame`)
2. Export in `ui/components/__init__.py`
3. Wire in `src/main.py`

## Testing

- `tests/` — unittest/pytest; no GPU inference required for most tests
- `pythonpath = ["src"]` in `pyproject.toml`

## Known Constraints

- MPS: limited ops; some models need CPU fallback
- Face models: `face_input_size` (default 512) padded input
- Video: frame-by-frame, no temporal model in GUI
- GUI needs display (no headless mode)
- `docs/CLAUDE.md` is gitignored locally but should stay in sync with this file
