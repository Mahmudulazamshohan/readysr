# Configuration

ReadySR uses layered JSON configuration for **application setup** (dev/production) and a separate file for **user preferences**.

## Application config (environment profiles)

| File | Committed | Purpose |
|------|-----------|---------|
| `config/default.json` | Yes | Base settings for all environments |
| `config/development.json` | Yes | Dev overrides (debug logging, relaxed limits) |
| `config/production.json` | Yes | Prod overrides (file logging, stricter video) |
| `config/local.json` | No (gitignored) | Machine-specific overrides — copy from `local.json.example` |

**Load order:** `default.json` → `{environment}.json` → `local.json` → environment variables

### Environment selection

```bash
# Development (default in run.sh)
READYSR_ENV=development ./run.sh

# Production profile
READYSR_ENV=production ./run.sh
```

Aliases: `dev` / `development`, `prod` / `production`

### Environment variable overrides

| Variable | Effect |
|----------|--------|
| `READYSR_ENV` | Profile: `development` or `production` |
| `READYSR_DEBUG=1` | Force debug mode |
| `READYSR_CONFIG_DIR` | Alternate directory for JSON profiles |
| `READYSR_DEVICE` | `auto`, `mps`, `cuda`, `cpu` |
| `READYSR_FORCE_CPU=1` | Force CPU inference |
| `READYSR_MODELS_DIR` | Override models path |
| `READYSR_OUTPUTS_DIR` | Override outputs path |
| `READYSR_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, … |
| `READYSR_MPS_MEMORY_PERCENT` | MPS memory cap (e.g. `90`) |

### Config sections

- **paths** — `models_dir`, `outputs_dir`, `logs_dir`, …
- **ui** — window size, theme, appearance, preview size, debounce
- **processing** — MPS limit, tile/memory thresholds, face input size, video intervals, fidelity, FFmpeg
- **device** — GPU preference, `test_mps_on_load`
- **logging** — level, console/file output
- **features** — performance monitor

#### Processing keys (wired in code)

| Key | Default | Used by |
|-----|---------|---------|
| `tile_memory_threshold_gb` | 1.0 | `ImageProcessor` — when to use tiled inference |
| `max_tile_memory_gb` | 1.5 | `calculate_safe_tile_size`, tiled processing |
| `max_mps_tile_dimension` | 768 | `device_utils.calculate_safe_tile_size` |
| `face_input_size` | 512 | Face restore preprocess (image + video) |
| `default_fidelity` | 0.5 | CodeFormer weight; GUI single-image runs |
| `image_save_quality` | 95 | JPEG/PNG save quality |
| `video_preview_interval_frames` | 10 | Video preview callback |
| `video_gpu_cleanup_interval_frames` | 50 | Periodic `cleanup_gpu_memory` |
| `preserve_video_audio` | true | FFmpeg audio mux when available |
| `require_ffmpeg_for_video` | false | Fail if FFmpeg missing (prod profile) |
| `ffmpeg_timeout_seconds` | 300 | FFmpeg subprocess timeout |
| `max_output_dimension_warning` | 4096 | Large output warning |
| `max_mp4v_dimension` | 2048 | mp4v codec fallback limit |

#### UI keys (wired in code)

| Key | Default | Used by |
|-----|---------|---------|
| `preview_width` / `preview_height` | 640 / 360 | `ProgressPanel`, video preview resize |
| `processing_debounce_seconds` | 1.0 | Start Processing button debounce |

### Code usage

```python
from config import get_config, processing_settings, setup_logging

setup_logging()
cfg = get_config()
print(cfg.processing.mps_memory_limit_percent)
print(processing_settings().face_input_size)
print(cfg.should_preserve_video_audio())
```

Modules read config at runtime via `get_config()` or helpers in `config.bind` (`app_config`, `processing_settings`, `ui_settings`).

## User preferences (per user, persisted)

| File | Committed | Purpose |
|------|-----------|---------|
| `config/user.defaults.json` | Yes | Default UI preferences |
| `config/settings.json` | No (gitignored) | Saved user choices |

Fields: `last_output_dir`, `auto_save`, `show_notifications`, `enable_monitoring`, `auto_load_model`, `last_model`

```python
from config import load_user_preferences, save_user_preferences

prefs = load_user_preferences()
prefs.last_output_dir = "/path/to/outputs/2026-05-21"
save_user_preferences(prefs)
```

## Local setup example

```bash
cp config/local.json.example config/local.json
# Edit config/local.json for your machine
```

```json
{
  "paths": { "models_dir": "/data/readysr/models" },
  "processing": { "mps_memory_limit_percent": 85 }
}
```
