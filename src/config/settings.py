"""Typed application configuration (environment profiles)."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class AppMeta:
    name: str = "ReadySr"
    title: str = "ReadySr - Enhanced video & images"


@dataclass
class PathSettings:
    models_dir: str = "models"
    outputs_dir: str = "outputs"
    config_dir: str = "config"
    themes_dir: str = "themes"
    assets_dir: str = "assets"
    logs_dir: str = "logs"


@dataclass
class UISettings:
    appearance_mode: str = "dark"
    theme_file: str = "green_theme.json"
    window_width: int = 1200
    window_height: int = 800
    min_width: int = 1000
    min_height: int = 600
    preview_width: int = 640
    preview_height: int = 360
    processing_debounce_seconds: float = 1.0


@dataclass
class ProcessingSettings:
    mps_memory_limit_percent: float = 95.0
    tile_memory_threshold_gb: float = 1.0
    max_tile_memory_gb: float = 1.5
    max_mps_tile_dimension: int = 768
    face_input_size: int = 512
    video_preview_interval_frames: int = 10
    video_gpu_cleanup_interval_frames: int = 50
    default_fidelity: float = 0.5
    image_save_quality: int = 95
    require_ffmpeg_for_video: bool = False
    preserve_video_audio: bool = True
    ffmpeg_timeout_seconds: int = 300
    max_output_dimension_warning: int = 4096
    max_mp4v_dimension: int = 2048


@dataclass
class DeviceSettings:
    prefer: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    force_cpu: bool = False
    test_mps_on_load: bool = True


@dataclass
class LoggingSettings:
    level: str = "INFO"
    log_to_file: bool = False
    log_file: str = "readysr.log"
    console: bool = True


@dataclass
class FeatureSettings:
    performance_monitor: bool = True


@dataclass
class AppConfig:
    """Merged runtime configuration for the application."""

    environment: str = "development"
    debug: bool = False
    app: AppMeta = field(default_factory=AppMeta)
    paths: PathSettings = field(default_factory=PathSettings)
    ui: UISettings = field(default_factory=UISettings)
    processing: ProcessingSettings = field(default_factory=ProcessingSettings)
    device: DeviceSettings = field(default_factory=DeviceSettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)
    features: FeatureSettings = field(default_factory=FeatureSettings)

    def should_preserve_video_audio(self) -> bool:
        """Whether to mux original audio when FFmpeg is available."""
        return self.processing.preserve_video_audio

    def should_attempt_ffmpeg(self) -> bool:
        """Whether video pipeline should use FFmpeg (audio mux / temp file)."""
        if not self.processing.preserve_video_audio:
            return False
        if self.processing.require_ffmpeg_for_video:
            return True
        return True
