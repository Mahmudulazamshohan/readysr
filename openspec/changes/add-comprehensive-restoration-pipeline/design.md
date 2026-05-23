# Design Document: Comprehensive Restoration Pipeline

**Change ID**: `add-comprehensive-restoration-pipeline`
**Version**: 1.0
**Date**: 2025-12-31

## Architecture Overview

This document describes the technical architecture for the comprehensive video/image restoration pipeline that adds colorization, detail enhancement, and advanced GUI controls to ReadySR.

## System Architecture

### Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     ReadySR Application                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐         ┌──────────────────────────────┐     │
│  │  GUI Layer   │────────>│  Advanced Pipeline Panel      │     │
│  │  (app.py)    │         │  - Stage controls             │     │
│  └──────────────┘         │  - Preview pane               │     │
│         │                 │  - Quality metrics            │     │
│         │                 └──────────────────────────────┘     │
│         ▼                                                       │
│  ┌──────────────────────────────────────────────────────┐     │
│  │           Model Manager (Extended)                    │     │
│  │  - Current: RealESRGAN, CodeFormer, GFPGAN           │     │
│  │  - New: DDColor, DeOldify, HAT                       │     │
│  │  - Auto-download, compatibility check                │     │
│  └──────────────────────────────────────────────────────┘     │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────────────────────────────────────────┐     │
│  │           Processing Layer                            │     │
│  ├──────────────────────────────────────────────────────┤     │
│  │ ImageProcessor │ VideoProcessor │ ColorizationProcessor │  │
│  │  (current)     │  (current)     │      (new)           │  │
│  └──────────────────────────────────────────────────────┘     │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────────────────────────────────────────┐     │
│  │         Enhanced Pipeline Orchestrator                │     │
│  ├──────────────────────────────────────────────────────┤     │
│  │ Stage 1: Input Analysis (new)                        │     │
│  │ Stage 2: Colorization (new)                          │     │
│  │ Stage 3: Detail Enhancement (new)                    │     │
│  │ Stage 4: Deblurring (enhanced)                       │     │
│  │ Stage 5: Denoising (enhanced)                        │     │
│  │ Stage 6: Face Restoration (current)                  │     │
│  │ Stage 7: Super-Resolution (enhanced)                 │     │
│  │ Stage 8: Assembly (current)                          │     │
│  └──────────────────────────────────────────────────────┘     │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────────────────────────────────────────┐     │
│  │              CLI Modules (Extended)                   │     │
│  │  cli/colorize_module.py (new)                        │     │
│  │  cli/detail_module.py (new)                          │     │
│  │  cli/analysis_module.py (new)                        │     │
│  │  cli/deblur_module.py (enhanced)                     │     │
│  │  cli/denoise_module.py (enhanced)                    │     │
│  └──────────────────────────────────────────────────────┘     │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Data Flow

### Image Processing Flow

```
Input Image
    │
    ▼
┌─────────────────┐
│ 1. Analysis     │ → Detect: B&W/Color, Blur, Noise, Quality
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 2. Colorization │ → DDColor/DeOldify (if B&W detected)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 3. Detail       │ → HAT model for texture recovery
│    Enhancement  │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 4. Deblur       │ → Wiener deconvolution (if blur detected)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 5. Denoise      │ → NL-means/bilateral (if noise detected)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 6. Face Restore │ → CodeFormer/GFPGAN (if faces detected)
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ 7. Super-Res    │ → RealESRGAN/HAT for upscaling
└─────────────────┘
    │
    ▼
Output Image
```

### Video Processing Flow

```
Input Video
    │
    ▼
┌──────────────────┐
│ Extract Frames + │
│ Audio (FFmpeg)   │
└──────────────────┘
    │
    ├─→ Frame sequence → [Apply Image Pipeline to each frame]
    │
    └─→ Audio track (preserved separately)
    │
    ▼
┌──────────────────┐
│ Assemble Video + │
│ Mux Audio        │
│ (FFmpeg)         │
└──────────────────┘
    │
    ▼
Output Video
```

## Module Designs

### 1. Colorization Module

**File**: `cli/colorize_module.py`

**Class**: `VideoColorizer`

**Responsibilities**:
- Load DDColor and/or DeOldify models
- Detect grayscale vs color content
- Apply colorization to grayscale frames
- Temporal smoothing for video to reduce flicker
- Hybrid mode combining both models

**Key Methods**:
```python
class VideoColorizer:
    def __init__(self, model_name='ddcolor', device='auto', hybrid=False):
        """Initialize colorizer with specified model."""

    def load_model(self) -> None:
        """Load colorization model(s)."""

    def is_grayscale(self, image: np.ndarray) -> bool:
        """Detect if image is grayscale/B&W."""

    def colorize_image(self, image: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Colorize single image."""

    def colorize_video_sequence(
        self,
        frames_dir: Path,
        output_dir: Path,
        temporal_smoothing: bool = True
    ) -> int:
        """Colorize video frame sequence with temporal consistency."""

    def _temporal_smooth(
        self,
        current_frame: np.ndarray,
        previous_frames: List[np.ndarray],
        window_size: int = 3
    ) -> np.ndarray:
        """Apply temporal smoothing to reduce color flicker."""
```

**Model Integration**:
- **DDColor**: Primary model, best photo-realistic results
  - Input: RGB image (grayscale will be converted)
  - Output: Colorized RGB image
  - Resolution: Supports up to 4K with tiling

- **DeOldify**: Fallback for video, better temporal consistency
  - Input: LAB color space
  - Output: Colorized RGB image
  - Video-optimized: Reduced flicker through temporal consistency

**Hybrid Mode**:
```python
def _hybrid_colorize(self, image: np.ndarray) -> np.ndarray:
    """Combine DDColor and DeOldify results."""
    ddcolor_result = self.ddcolor_model(image)
    deoldify_result = self.deoldify_model(image)

    # Weighted blend: DDColor 70%, DeOldify 30%
    # DDColor for quality, DeOldify for natural tones
    return 0.7 * ddcolor_result + 0.3 * deoldify_result
```

### 2. Detail Enhancement Module

**File**: `cli/detail_module.py`

**Class**: `DetailEnhancer`

**Responsibilities**:
- Load HAT model for detail recovery
- Adaptive sharpening based on content
- Dark scene illumination enhancement
- Edge-aware filtering to prevent artifacts

**Key Methods**:
```python
class DetailEnhancer:
    def __init__(self, model_name='hat', device='auto', strength=0.7):
        """Initialize detail enhancer."""

    def load_model(self) -> None:
        """Load HAT or other detail enhancement model."""

    def analyze_detail_quality(self, image: np.ndarray) -> dict:
        """Measure detail quality metrics."""

    def enhance_image(
        self,
        image: np.ndarray,
        adaptive: bool = True,
        preserve_dark: bool = True
    ) -> np.ndarray:
        """Enhance image details."""

    def process_frame_sequence(
        self,
        frames_dir: Path,
        output_dir: Path,
        skip_threshold: float = 0.8
    ) -> int:
        """Process video frame sequence."""
```

**Enhancement Techniques**:

1. **HAT Model Enhancement** (Primary)
   - Hybrid Attention Transformer for extreme detail recovery
   - Best for recovering fine textures (hair, fabric, foliage)
   - GPU-intensive, use tile-based processing for large images

2. **Adaptive Sharpening** (Secondary)
   - Content-aware unsharp masking
   - Edge detection to avoid over-sharpening
   - Strength varies by local contrast

3. **Dark Scene Enhancement** (Optional)
   - Gamma correction with adaptive histogram equalization
   - Illuminate dark regions without amplifying noise
   - Preserve overall tone mapping

### 3. Analysis Module

**File**: `cli/analysis_module.py`

**Class**: `VideoAnalyzer`

**Responsibilities**:
- Detect degradation types
- Measure quality metrics
- Recommend processing stages
- Estimate processing time

**Key Methods**:
```python
class VideoAnalyzer:
    def __init__(self):
        """Initialize analyzer."""

    def analyze_image(self, image: np.ndarray) -> dict:
        """Analyze single image for degradations."""

    def analyze_video_sample(
        self,
        frames_dir: Path,
        sample_count: int = 10
    ) -> dict:
        """Analyze video sample frames."""

    def detect_color_space(self, image: np.ndarray) -> str:
        """Detect if grayscale, color, or sepia."""

    def measure_blur(self, image: np.ndarray) -> float:
        """Measure blur level (Laplacian variance)."""

    def measure_noise(self, image: np.ndarray) -> float:
        """Measure noise level (std of high-freq components)."""

    def measure_quality(self, image: np.ndarray) -> dict:
        """Calculate quality metrics (BRISQUE, NIQE)."""

    def recommend_pipeline(self, analysis: dict) -> dict:
        """Recommend processing stages and strengths."""
```

**Degradation Detection**:

1. **Color Space Detection**:
   ```python
   def detect_color_space(self, image: np.ndarray) -> str:
       # Convert to LAB color space
       lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
       a_channel = lab[:, :, 1]
       b_channel = lab[:, :, 2]

       # Check color saturation
       a_std = np.std(a_channel)
       b_std = np.std(b_channel)

       if a_std < 5 and b_std < 5:
           return 'grayscale'
       elif a_std < 15 and b_std < 15:
           return 'sepia'  # Faded color
       else:
           return 'color'
   ```

2. **Blur Detection** (Laplacian variance):
   - Score < 100: Severely blurred → deblur strength 0.9
   - Score 100-300: Moderately blurred → deblur strength 0.5
   - Score > 300: Sharp → skip deblurring

3. **Noise Detection** (High-frequency std):
   - Score > 20: Very noisy → denoise strength 0.9
   - Score 10-20: Moderately noisy → denoise strength 0.5
   - Score < 10: Clean → skip denoising

4. **Quality Metrics**:
   - **BRISQUE** (Blind/Referenceless Image Spatial Quality Evaluator)
   - **NIQE** (Natural Image Quality Evaluator)
   - Lower scores = better quality

### 4. Enhanced Pipeline Orchestrator

**File**: `cli/pipeline.py` (modifications)

**Current Stages**:
```python
STAGE_ORDER = [
    'extract',      # Frame and audio extraction
    'stabilize',    # Video stabilization (optional)
    'deblur',       # Motion deblurring
    'denoise',      # Noise reduction
    'face',         # Face restoration
    'upscale',      # Super-resolution
    'assemble'      # Video assembly and audio muxing
]
```

**New Stages** (inserted):
```python
STAGE_ORDER = [
    'extract',      # Frame and audio extraction
    'analyze',      # NEW: Degradation analysis
    'colorize',     # NEW: Colorization
    'detail',       # NEW: Detail enhancement
    'stabilize',    # Video stabilization (optional)
    'deblur',       # Motion deblurring (enhanced)
    'denoise',      # Noise reduction (enhanced)
    'face',         # Face restoration
    'upscale',      # Super-resolution (enhanced)
    'assemble'      # Video assembly and audio muxing
]
```

**New Methods**:
```python
def _run_analysis(self) -> None:
    """Stage 0: Analyze input and recommend processing."""

def _run_colorization(self) -> None:
    """Stage 1: Colorize grayscale content."""

def _run_detail_enhancement(self) -> None:
    """Stage 2: Enhance details and textures."""
```

**Adaptive Processing Logic**:
```python
def _should_run_stage(self, stage: str) -> bool:
    """Enhanced with automatic skip logic."""
    # Check user configuration
    if not self.config.get(stage, True):
        return False

    # Check analysis recommendations
    analysis = self.checkpoint.get('analysis', {})

    if stage == 'colorize':
        # Only run if grayscale detected
        return analysis.get('color_space') == 'grayscale'

    if stage == 'deblur':
        # Only run if blur detected
        return analysis.get('blur_score', 999) < 300

    if stage == 'denoise':
        # Only run if noise detected
        return analysis.get('noise_score', 0) > 10

    # Default: run stage
    return True
```

### 5. Advanced GUI Panel

**File**: `ui/components/advanced_pipeline_panel.py`

**Class**: `AdvancedPipelinePanel`

**Layout Structure**:
```python
class AdvancedPipelinePanel(ctk.CTkFrame):
    def __init__(self, parent, model_manager, processors):
        super().__init__(parent)

        # Components
        self.analysis_section = None      # Auto-analyze toggle + button
        self.stage_controls = {}          # Dict of stage control widgets
        self.preview_panel = None         # Before/after preview
        self.metrics_display = None       # Quality metrics
        self.preset_manager = None        # Save/load presets
        self.batch_queue = None           # Batch processing queue
        self.progress_tracker = None      # Multi-stage progress

        self.create_layout()
```

**Stage Control Widget**:
```python
class StageControlWidget(ctk.CTkFrame):
    """Individual stage control with enable toggle and strength slider."""

    def __init__(self, parent, stage_name, default_enabled=True, default_strength=0.5):
        super().__init__(parent)

        # Checkbox
        self.enabled_var = ctk.BooleanVar(value=default_enabled)
        self.checkbox = ctk.CTkCheckBox(
            self,
            text=stage_name,
            variable=self.enabled_var,
            command=self.on_toggle
        )

        # Model selector (dropdown)
        self.model_var = ctk.StringVar(value="auto")
        self.model_selector = ctk.CTkOptionMenu(
            self,
            variable=self.model_var,
            values=self.get_model_options(stage_name)
        )

        # Strength slider
        self.strength_var = ctk.DoubleVar(value=default_strength)
        self.strength_slider = ctk.CTkSlider(
            self,
            from_=0.0,
            to=1.0,
            variable=self.strength_var,
            command=self.on_strength_change
        )

        # Strength label
        self.strength_label = ctk.CTkLabel(
            self,
            text=f"{int(default_strength * 100)}%"
        )

    def get_config(self) -> dict:
        """Get current stage configuration."""
        return {
            'enabled': self.enabled_var.get(),
            'model': self.model_var.get(),
            'strength': self.strength_var.get()
        }
```

**Preview Panel**:
```python
class PreviewPanel(ctk.CTkFrame):
    """Side-by-side before/after comparison."""

    def __init__(self, parent):
        super().__init__(parent)

        # Before image
        self.before_label = ctk.CTkLabel(self, text="Before")
        self.before_image = ctk.CTkLabel(self, text="")

        # After image
        self.after_label = ctk.CTkLabel(self, text="After")
        self.after_image = ctk.CTkLabel(self, text="")

        # Zoom controls
        self.zoom_slider = ctk.CTkSlider(
            self,
            from_=1.0,
            to=4.0,
            command=self.on_zoom_change
        )

    def update_preview(self, before_img: Image, after_img: Image):
        """Update before/after images."""
        # Resize for display
        display_size = (400, 300)
        before_display = before_img.resize(display_size, Image.LANCZOS)
        after_display = after_img.resize(display_size, Image.LANCZOS)

        # Convert to PhotoImage
        self.before_photo = ctk.CTkImage(before_display, size=display_size)
        self.after_photo = ctk.CTkImage(after_display, size=display_size)

        # Update labels
        self.before_image.configure(image=self.before_photo)
        self.after_image.configure(image=self.after_photo)
```

**Metrics Display**:
```python
class MetricsDisplay(ctk.CTkFrame):
    """Display quality metrics before and after."""

    def __init__(self, parent):
        super().__init__(parent)

        self.metrics = {
            'PSNR': {'before': 0, 'after': 0, 'unit': 'dB'},
            'SSIM': {'before': 0, 'after': 0, 'unit': ''},
            'BRISQUE': {'before': 0, 'after': 0, 'unit': ''},
        }

        self.create_metrics_labels()

    def update_metrics(self, metric_name: str, before: float, after: float):
        """Update a specific metric."""
        self.metrics[metric_name]['before'] = before
        self.metrics[metric_name]['after'] = after
        self.refresh_display()
```

## Model Manager Extensions

**File**: `model_manager.py` (modifications)

**New Model Entries**:
```python
def get_popular_models(self):
    """Extended with colorization and detail enhancement models."""
    models = {
        # ... existing models ...

        # Colorization models
        "DDColor": {
            "name": "DDColor Colorization",
            "description": "Photo-realistic colorization via dual decoders (ICCV 2023)",
            "category": "colorization",
            "scale": 1,
            "url": "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth",
            "file_name": "ddcolor_modelscope.pth"
        },
        "DeOldify": {
            "name": "DeOldify Colorization",
            "description": "Video colorization with temporal consistency (NoGAN)",
            "category": "colorization",
            "scale": 1,
            "url": "https://data.deepai.org/deoldify/ColorizeVideo_gen.pth",
            "file_name": "deoldify_video.pth"
        },

        # Detail enhancement
        "HAT_L_SR4x": {
            "name": "HAT Large 4x Super-Resolution",
            "description": "Hybrid Attention Transformer for extreme detail (410 MB)",
            "category": "super_resolution",
            "scale": 4,
            "url": "https://github.com/XPixelGroup/HAT/releases/download/v1.0/HAT-L_SRx4.pth",
            "file_name": "HAT-L_SRx4.pth"
        },
    }
    return models
```

**Memory Estimation**:
```python
def estimate_memory_usage(self, model_key: str) -> dict:
    """Estimate GPU/CPU memory requirements for a model."""
    model_info = self.get_popular_models().get(model_key)

    # Model size on disk
    file_size_mb = {
        'DDColor': 140,
        'DeOldify': 123,
        'HAT_L_SR4x': 410,
        'RealESRGAN_4x': 64,
        'CodeFormer': 376,
    }.get(model_key, 100)

    # Runtime memory (typically 1.5-2x model size)
    runtime_mb = file_size_mb * 1.8

    # Peak memory (includes activations, typically 3-4x)
    peak_mb = runtime_mb * 2.5

    return {
        'disk_mb': file_size_mb,
        'runtime_mb': runtime_mb,
        'peak_mb': peak_mb,
        'recommended_vram_gb': peak_mb / 1024
    }
```

## Processing Strategy

### Memory Management

**Challenge**: Multiple large models (DDColor 140MB, HAT 410MB, RealESRGAN 64MB, CodeFormer 376MB) may exceed available GPU memory.

**Strategy**: Unload models between stages

```python
class PipelineWithMemoryManagement:
    def __init__(self):
        self.loaded_models = {}
        self.max_loaded_models = 1  # Only keep 1 model in memory at a time

    def load_model_for_stage(self, stage: str):
        """Load model for specific stage, unloading others."""
        # Unload all other models
        for model_name in list(self.loaded_models.keys()):
            if model_name != stage:
                self.unload_model(model_name)

        # Load required model
        if stage not in self.loaded_models:
            model = self.model_manager.load_model(stage)
            self.loaded_models[stage] = model

    def unload_model(self, model_name: str):
        """Unload model from memory."""
        if model_name in self.loaded_models:
            del self.loaded_models[model_name]
            cleanup_gpu_memory()
```

### Tile-Based Processing

For large images (>4K), use tile-based processing with overlap:

```python
def process_large_image_tiled(
    image: np.ndarray,
    model: Any,
    tile_size: int = 512,
    overlap: int = 32
) -> np.ndarray:
    """Process large image in tiles with overlapping."""
    h, w = image.shape[:2]
    output = np.zeros_like(image)

    # Calculate tile positions
    y_positions = range(0, h - overlap, tile_size - overlap)
    x_positions = range(0, w - overlap, tile_size - overlap)

    for y in y_positions:
        for x in x_positions:
            # Extract tile with overlap
            tile = image[y:y+tile_size, x:x+tile_size]

            # Process tile
            processed_tile = model(tile)

            # Blend into output (feather edges)
            output[y:y+tile_size, x:x+tile_size] = blend_tile(
                output[y:y+tile_size, x:x+tile_size],
                processed_tile,
                overlap
            )

    return output
```

### Temporal Smoothing for Video

To prevent color flicker in video colorization:

```python
def temporal_smooth_color(
    current_frame: np.ndarray,
    previous_frames: List[np.ndarray],
    alpha: float = 0.3
) -> np.ndarray:
    """Apply temporal smoothing to colorized video frames."""
    if not previous_frames:
        return current_frame

    # Convert to LAB color space (only smooth AB channels)
    current_lab = cv2.cvtColor(current_frame, cv2.COLOR_RGB2LAB)

    # Average AB channels from previous frames
    prev_abs = []
    for prev in previous_frames[-3:]:  # Last 3 frames
        prev_lab = cv2.cvtColor(prev, cv2.COLOR_RGB2LAB)
        prev_abs.append(prev_lab[:, :, 1:])

    avg_ab = np.mean(prev_abs, axis=0)

    # Blend current with average of previous
    current_lab[:, :, 1:] = (
        alpha * avg_ab +
        (1 - alpha) * current_lab[:, :, 1:]
    )

    # Convert back to RGB
    return cv2.cvtColor(current_lab, cv2.COLOR_LAB2RGB)
```

## Configuration Schema

**File**: `config/settings.json` (extended)

```json
{
  "pipeline": {
    "auto_analyze": true,
    "auto_skip_stages": true,
    "unload_models_between_stages": true,

    "analysis": {
      "sample_frames": 10,
      "quality_metrics": ["brisque", "niqe"]
    },

    "colorization": {
      "enabled": true,
      "model": "ddcolor",
      "strength": 0.8,
      "hybrid_mode": false,
      "temporal_smoothing": true,
      "temporal_window": 3,
      "skip_color_content": true
    },

    "detail_enhancement": {
      "enabled": true,
      "model": "hat",
      "strength": 0.7,
      "adaptive": true,
      "dark_scene_enhancement": true,
      "skip_threshold": 0.8
    },

    "deblur": {
      "enabled": true,
      "strength": 0.5,
      "adaptive": true,
      "blur_threshold": 100.0
    },

    "denoise": {
      "enabled": true,
      "model": "fastnlmeans",
      "strength": 0.5,
      "adaptive": true,
      "noise_threshold": 15.0,
      "temporal_denoising": true
    },

    "face_restore": {
      "enabled": true,
      "model": "codeformer",
      "fidelity_weight": 0.7,
      "detection_threshold": 0.5
    },

    "super_resolution": {
      "enabled": true,
      "model": "RealESRGAN_4x",
      "scale": 4
    },

    "quality_thresholds": {
      "blur_threshold": 100.0,
      "noise_threshold": 15.0,
      "detail_threshold": 0.5
    }
  },

  "gui": {
    "mode": "simple",
    "advanced_mode_enabled": false,
    "show_previews": true,
    "show_metrics": true,
    "preview_size": [400, 300],
    "auto_preview_interval": 5
  },

  "performance": {
    "max_loaded_models": 1,
    "tile_size": 512,
    "tile_overlap": 32,
    "gpu_cleanup_frequency": 5
  }
}
```

## Error Handling

### Graceful Degradation

```python
class PipelineErrorHandler:
    """Handle errors with graceful degradation."""

    def handle_stage_error(self, stage: str, error: Exception):
        """Handle errors in pipeline stages."""

        if stage == 'colorize':
            # If colorization fails, copy original frames
            self.console.print(f"[yellow]Colorization failed: {error}[/yellow]")
            self.console.print("[yellow]Continuing with original grayscale frames[/yellow]")
            self._copy_frames_to_next_stage(stage)

        elif stage == 'detail':
            # If detail enhancement fails, skip it
            self.console.print(f"[yellow]Detail enhancement failed: {error}[/yellow]")
            self.console.print("[yellow]Skipping detail enhancement[/yellow]")
            self._copy_frames_to_next_stage(stage)

        elif stage in ['deblur', 'denoise']:
            # If deblur/denoise fails, try with reduced strength
            self.console.print(f"[yellow]{stage} failed: {error}[/yellow]")
            self.console.print(f"[yellow]Retrying {stage} with reduced strength[/yellow]")
            self.config[f'{stage}_strength'] *= 0.5
            self._retry_stage(stage)

        else:
            # Critical stages (upscale, assemble) should fail
            raise
```

## Testing Strategy

### Unit Tests

1. **Colorization Module**:
   - Test grayscale detection accuracy
   - Test colorization on known B&W images
   - Test temporal smoothing effectiveness
   - Test hybrid mode blending

2. **Detail Enhancement Module**:
   - Test detail quality measurement
   - Test HAT model integration
   - Test adaptive sharpening
   - Test dark scene enhancement

3. **Analysis Module**:
   - Test blur detection accuracy
   - Test noise detection accuracy
   - Test color space detection
   - Test quality metrics calculation

### Integration Tests

1. **Full Pipeline**:
   - Test complete pipeline on B&W video
   - Test complete pipeline on color video
   - Test pipeline with various degradations
   - Test checkpoint/resume functionality

2. **GUI Integration**:
   - Test stage control widgets
   - Test preview updates
   - Test metrics display
   - Test preset saving/loading

### Performance Tests

1. **Memory Usage**:
   - Measure peak memory per stage
   - Test model unloading effectiveness
   - Test tile-based processing memory

2. **Processing Speed**:
   - Benchmark each stage individually
   - Measure total pipeline throughput
   - Compare with/without auto-skip logic

## Deployment Considerations

### Model Distribution

**Options**:

1. **On-Demand Download** (Recommended):
   - Models downloaded when first used
   - Saves bandwidth for users who don't need all features
   - Progress bar with cancellation support

2. **Full Package**:
   - All models included in installer
   - ~1.5 GB download size
   - No internet required for first use

3. **Hybrid**:
   - Core models (RealESRGAN, CodeFormer) included
   - Advanced models (DDColor, HAT) downloaded on-demand

### Backward Compatibility

Ensure existing workflows continue to work:

```python
# Old usage (still works)
processor = ImageProcessor(model_manager)
processor.process_image('input.jpg', 'output.jpg')

# New usage (advanced pipeline)
pipeline = VideoPipeline(config)
pipeline.run()
```

### Configuration Migration

Auto-migrate old configs to new schema:

```python
def migrate_config(old_config: dict) -> dict:
    """Migrate old config format to new schema."""
    new_config = {
        'pipeline': {
            'colorization': {
                'enabled': False  # Disabled by default for backward compatibility
            },
            'detail_enhancement': {
                'enabled': False
            },
            # Copy existing settings
            'deblur': old_config.get('deblur', {}),
            'denoise': old_config.get('denoise', {}),
            # ...
        }
    }
    return new_config
```

## Security Considerations

### Model Download Security

- Verify model checksums (SHA256)
- Use HTTPS for all downloads
- Validate file types before loading
- Sandbox model loading (catch exceptions)

### User Input Validation

- Validate file paths (no path traversal)
- Limit file sizes (prevent DoS)
- Validate configuration values (range checks)
- Sanitize user-provided preset names

## Performance Optimization

### Parallel Processing

Where possible, parallelize operations:

```python
# Process multiple frames in parallel
from concurrent.futures import ThreadPoolExecutor

def process_frames_parallel(frames: List[Path], model, max_workers=4):
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(
            lambda f: process_single_frame(f, model),
            frames
        ))
    return results
```

### Caching

Cache analysis results to avoid re-computation:

```python
class AnalysisCache:
    def __init__(self, cache_file: Path):
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def get_analysis(self, file_hash: str) -> Optional[dict]:
        return self.cache.get(file_hash)

    def set_analysis(self, file_hash: str, analysis: dict):
        self.cache[file_hash] = analysis
        self._save_cache()
```

## Monitoring & Telemetry

Track pipeline performance (with user consent):

```python
class PipelineMetrics:
    def __init__(self):
        self.metrics = {
            'stages_run': [],
            'processing_times': {},
            'memory_usage': {},
            'quality_improvements': {},
        }

    def record_stage_completion(self, stage: str, duration: float, memory_mb: float):
        self.metrics['stages_run'].append(stage)
        self.metrics['processing_times'][stage] = duration
        self.metrics['memory_usage'][stage] = memory_mb

    def record_quality_improvement(self, metric: str, before: float, after: float):
        improvement = after - before
        self.metrics['quality_improvements'][metric] = improvement

    def generate_report(self) -> str:
        """Generate human-readable performance report."""
        # ...
```

## Future Extension Points

### Plugin Architecture

Design allows for future plugins:

```python
class PipelineStage(ABC):
    """Abstract base class for pipeline stages."""

    @abstractmethod
    def process(self, input_dir: Path, output_dir: Path, config: dict) -> int:
        """Process frames from input_dir to output_dir."""
        pass

# Future plugin example
class CustomDenoiseStage(PipelineStage):
    def process(self, input_dir, output_dir, config):
        # Custom denoising logic
        pass
```

### Model Registry API

Future: Fetch models from remote registry:

```python
class ModelRegistry:
    def __init__(self, registry_url: str):
        self.registry_url = registry_url

    def list_models(self, category: str = None) -> List[dict]:
        """Fetch available models from remote registry."""

    def download_model(self, model_id: str, progress_callback=None):
        """Download model from registry."""
```

## Glossary

- **DDColor**: Dual Decoder Colorization model (ICCV 2023)
- **DeOldify**: NoGAN-based colorization with temporal consistency
- **HAT**: Hybrid Attention Transformer for detail enhancement
- **BRISQUE**: Blind/Referenceless Image Spatial Quality Evaluator
- **NIQE**: Natural Image Quality Evaluator
- **Temporal Smoothing**: Blending frames over time to reduce flicker
- **Tile-Based Processing**: Split large images into smaller tiles for memory efficiency
- **Adaptive Processing**: Automatically adjust parameters based on content analysis
