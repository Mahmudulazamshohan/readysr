# ReadySR Project Specification

## Overview

ReadySR is an AI-powered image and video enhancement application that provides super-resolution upscaling, denoising, face restoration, and related capabilities via a CustomTkinter GUI. A multi-stage CLI pipeline is not part of the repository.

## Architecture

### Core Components

1. **ModelManager** (`model_manager.py`)
   - Downloads and manages AI models via Spandrel
   - Supports RealESRGAN, CodeFormer, GFPGAN, and other restoration models
   - Handles model loading with device selection (MPS/CUDA/CPU)

2. **ImageProcessor** (`processing.py`)
   - Single image processing with tile-based support for large images
   - Automatic memory management and device fallback
   - Preprocessing (padding) and postprocessing (cropping/resizing)

3. **VideoProcessor** (`processing.py`)
   - Frame-by-frame video processing
   - Audio preservation via FFmpeg
   - Progress tracking and preview generation

4. **GUI Application** (`app.py`)
   - CustomTkinter-based dark mode interface
   - Modular component architecture
   - Real-time performance monitoring

### Processing Pipeline

```
Input → Preprocessing → Model Inference → Postprocessing → Output
```

For videos:
```
Extract Frames → [Stabilize] → [Deblur] → [Denoise] → [Face Restore] → Upscale → Assemble + Audio
```

## Current Capabilities

- **Super-Resolution**: 2x, 4x upscaling with multiple model options
- **Face Restoration**: CodeFormer, GFPGAN with fidelity control
- **Denoising**: OpenCV filters (bilateral, NL-means, fast NL-means)
- **Deblurring**: Wiener deconvolution
- **Stabilization**: FFmpeg vid.stab
- **Device Support**: Automatic MPS/CUDA/CPU selection with fallback
- **Memory Management**: Tile-based processing for large images/videos
- **Batch Processing**: Multiple file support

## Technology Stack

- **Framework**: PyTorch with Spandrel model loader
- **GUI**: CustomTkinter
- **Video Processing**: OpenCV, FFmpeg
- **CLI**: Click with Rich progress display
- **Models**: RealESRGAN, CodeFormer, GFPGAN, SwinIR, and others

## File Organization

```
readysr/
├── src/                    # application code (main, core, ui, config, utils)
│   ├── main.py             # GUI entry
│   ├── core/               # model_manager, processing
│   └── ui/                 # components
├── ui/                     # UI components
├── utils/                  # Utilities
├── models/                 # AI model storage
└── config/                 # User settings
```

## Quality Standards

- Code must handle MPS/CUDA/CPU with automatic fallback
- Memory errors trigger tile-based processing automatically
- All video processing must preserve audio
- GPU cleanup required after batch operations
- Progress callbacks for UI responsiveness
