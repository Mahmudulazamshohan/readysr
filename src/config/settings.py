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
    # Tile overlap: each tile is expanded by this many pixels on every edge before
    # inference, then the padding is cropped out.  Prevents seam artifacts at tile
    # boundaries (official RealESRGAN recommendation: 10).
    tile_pad: int = 10
    # Pre-padding: add this many pixels around the whole image before inference and
    # crop back afterwards to avoid border/edge artifacts (set 0 to disable).
    pre_pad: int = 0
    face_input_size: int = 512
    video_preview_interval_frames: int = 10
    video_gpu_cleanup_interval_frames: int = 50
    # Topaz Iris / Face Recovery — region-based face enhancement
    # Detect faces after SR and apply CLAHE + sharpening only to those regions,
    # then blend back seamlessly with feathered elliptical masks.
    face_enhance_after_sr: bool = False
    # Strength 0–1: maps to CLAHE clip limit + unsharp mask intensity.
    # 0.7 matches Topaz's default "Auto" face enhancement range.
    face_enhance_strength: float = 0.7
    # Minimum face bounding-box dimension (px) to enhance; smaller faces are
    # ignored to avoid artifacts on noise mistaken for a face.
    face_min_detection_size_px: int = 30
    # Topaz-inspired video quality pipeline
    # Mild deblock/denoise on each frame before SR to remove codec blocking artifacts
    video_preprocess_deblock: bool = True
    # Blend this fraction of bicubic-upscaled original back into the SR output.
    # 0.0 = pure SR; 0.1 = subtle; 0.2 = noticeable.  Prevents over-hallucination.
    video_recover_original_detail: float = 0.0
    # Number of frames to hold in the rolling brightness window for temporal consistency.
    # Higher = smoother but slower to adapt to lighting changes.
    video_temporal_consistency_frames: int = 20
    # How aggressively to correct per-frame brightness toward the rolling mean (0-1).
    # 0.0 = off; 0.3 = gentle (Topaz default range); 1.0 = full correction.
    video_temporal_consistency_strength: float = 0.3
    # Scene-change brightness deviation threshold (fraction). Reset rolling window above this.
    video_scene_change_threshold: float = 0.30
    # Match per-frame colour histogram to previous frame for temporal consistency.
    video_histogram_matching: bool = True
    # Topaz-Proteus-style detail enhancement (iter 2+ only).
    # 0.0 = off; 0.35 = balanced realistic default; 1.0 = aggressive.
    # Detail amplification compounds across iterations — keep low for natural look.
    topaz_detail_strength: float = 0.35
    # Deprecated: retained for backward compatibility with older configs.
    topaz_microcontrast_clip: float = 1.5
    default_fidelity: float = 0.5
    image_save_quality: int = 98
    require_ffmpeg_for_video: bool = False
    preserve_video_audio: bool = True
    ffmpeg_timeout_seconds: int = 300
    max_output_dimension_warning: int = 4096
    max_mp4v_dimension: int = 2048
    max_iterations: int = 10
    default_iterations: int = 1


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
