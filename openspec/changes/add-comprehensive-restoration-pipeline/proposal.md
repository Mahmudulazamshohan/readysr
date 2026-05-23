# Proposal: Add Comprehensive Video/Image Restoration Pipeline

**Change ID**: `add-comprehensive-restoration-pipeline`
**Status**: Draft
**Created**: 2025-12-31
**Author**: AI Assistant

## Executive Summary

This proposal introduces a comprehensive, multi-stage restoration pipeline that transforms low-quality, degraded, or black & white videos/images into high-quality, colorized outputs. The pipeline integrates cutting-edge AI models for colorization, detail enhancement, deblurring, denoising, face restoration, and super-resolution, orchestrated through an advanced GUI with granular manual controls.

## Problem Statement

Currently, ReadySR provides excellent super-resolution and face restoration capabilities but lacks:

1. **Colorization**: Cannot convert black & white content to color
2. **Comprehensive Workflow**: No integrated pipeline that addresses all degradation types
3. **Advanced GUI Controls**: Limited manual control over individual processing stages
4. **Detail Enhancement**: Missing dedicated detail recovery stage
5. **Quality Optimization**: No automatic degradation analysis and adaptive processing

Users working with historical footage, old family videos, or severely degraded content need a complete restoration solution that can handle multiple degradation types in a single, optimized workflow.

## Proposed Solution

### High-Level Architecture

Add a comprehensive restoration pipeline with the following stages:

```
Input Analysis → Colorization → Detail Enhancement → Deblurring →
Denoising → Face Restoration → Super-Resolution → Output
```

### Key Components

1. **Colorization Module** (`cli/colorize_module.py`, `processing_colorization.py`)
   - DDColor model integration (primary, best photo-realistic results)
   - DeOldify model support (fallback, better for video temporal consistency)
   - Hybrid mode combining both models
   - Automatic detection of grayscale vs color content

2. **Detail Enhancement Module** (`cli/detail_module.py`)
   - Adaptive sharpening based on content analysis
   - Texture recovery using HAT (Hybrid Attention Transformer)
   - Unsharp masking with edge-aware filtering
   - Dark scene illumination enhancement

3. **Enhanced Pipeline Orchestrator** (`cli/pipeline.py` updates)
   - Add colorization and detail enhancement stages
   - Degradation analysis with automatic stage selection
   - Quality metrics tracking throughout pipeline
   - Stage-specific quality thresholds

4. **Advanced GUI Controls** (`ui/components/advanced_pipeline_panel.py`)
   - Individual stage enable/disable toggles
   - Strength sliders for each processing stage
   - Real-time parameter preview
   - Before/after comparison view
   - Batch processing with per-stage monitoring

5. **Model Manager Extensions** (`model_manager.py` updates)
   - Add DDColor, DeOldify, HAT model definitions
   - Automatic model downloading
   - Model compatibility checking
   - Memory footprint estimation

### Processing Stages Detail

#### Stage 1: Input Analysis (New)
- Detect color space (grayscale/color/sepia)
- Analyze degradation types (blur, noise, compression, low resolution)
- Measure quality metrics (BRISQUE, NIQE)
- Recommend processing stages and strengths

#### Stage 2: Colorization (New)
- **For black & white content**:
  - Primary: DDColor (photo-realistic, dual decoder architecture)
  - Fallback: DeOldify (better temporal consistency for video)
  - Hybrid: Combine both with weighted blending
- **Skip if**: Content already in color
- **Output**: RGB colorized frames

#### Stage 3: Detail Enhancement (New)
- **HAT Model**: State-of-the-art detail recovery
- **Adaptive Sharpening**: Content-aware enhancement
- **Dark Scene Enhancement**: Illumination improvement without noise amplification
- **Skip if**: Detail quality score > threshold

#### Stage 4: Deblurring (Enhanced)
- Current: OpenCV Wiener deconvolution
- **New**: Add GoPro blur kernel estimation
- **New**: Motion blur vs defocus blur detection
- Adaptive strength based on blur analysis

#### Stage 5: Denoising (Enhanced)
- Current: bilateral, NL-means, fast NL-means
- **New**: Add temporal denoising for video (frame correlation)
- **New**: Noise profile estimation
- Adaptive strength based on noise analysis

#### Stage 6: Face Restoration (Current)
- CodeFormer, GFPGAN (no changes)
- Already excellent implementation

#### Stage 7: Super-Resolution (Enhanced)
- Current: RealESRGAN 2x/4x
- **New**: Add HAT for extreme detail preservation
- **New**: Add UltraSharp for sharper results
- Model selection based on content type

#### Stage 8: Assembly (Current)
- FFmpeg video compilation + audio muxing (no changes)

### GUI Enhancements

#### New Component: Advanced Pipeline Panel

Location: `ui/components/advanced_pipeline_panel.py`

Features:
- **Stage Control Grid**: 7x2 grid (stage name, enable toggle, strength slider)
- **Live Preview**: Side-by-side before/after with zoom
- **Quality Metrics Display**: PSNR, SSIM, BRISQUE scores per stage
- **Preset Manager**: Save/load custom processing presets
- **Batch Queue**: Drag-drop multiple files with individual settings
- **Progress Tracker**: Multi-stage progress bar with time estimates

```
┌─────────────────────────────────────────────────────────┐
│ Advanced Restoration Pipeline                           │
├─────────────────────────────────────────────────────────┤
│ [ ] Auto-Analyze Input                        [Analyze]   │
│                                                          │
│ Stage Controls:                                          │
│ [x] Colorization        [DDColor ▼]  ######### 50%       │
│ [x] Detail Enhancement  [HAT ▼]      ######### 70%       │
│ [x] Deblur              [Wiener ▼]   ######### 50%       │
│ [x] Denoise             [NLMeans ▼]  ######### 50%       │
│ [x] Face Restore        [CodeFormer] ######### 80%       │
│ [x] Super-Resolution    [RealESR 4x] ########## 100%     │
│                                                          │
│ Presets: [Maximum Quality ▼] [Save] [Load]             │
│                                                          │
│ Preview:                                                 │
│ ┌──────────────┬──────────────┐                         │
│ │   Before     │    After     │                         │
│ │              │              │                         │
│ └──────────────┴──────────────┘                         │
│                                                          │
│ Quality Metrics:                                         │
│ PSNR: 28.5 dB → 35.2 dB  SSIM: 0.76 → 0.92             │
│                                                          │
│ [Process] [Batch Process] [Cancel]                      │
└─────────────────────────────────────────────────────────┘
```

#### Updated Component: Processing Control Panel

Location: `ui/components/processing_control_panel.py`

Changes:
- Add "Advanced Mode" toggle
- When enabled, show Advanced Pipeline Panel
- When disabled, show simplified preset-based interface
- Integrate with new pipeline stages

### Model Integration

#### New Models to Add

1. **DDColor** (Primary Colorization)
   - **URL**: `https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth`
   - **Size**: ~140 MB
   - **Architecture**: Dual decoder with transformer backbone
   - **Strength**: Photo-realistic colorization

2. **DeOldify** (Fallback Colorization)
   - **URL**: `https://data.deepai.org/deoldify/ColorizeVideo_gen.pth`
   - **Size**: ~123 MB
   - **Architecture**: NoGAN with temporal consistency
   - **Strength**: Video colorization with reduced flickering

3. **HAT** (Detail Enhancement & Super-Resolution)
   - **URL**: `https://github.com/XPixelGroup/HAT/releases/download/v1.0/HAT-L_SRx4.pth`
   - **Size**: ~410 MB
   - **Architecture**: Hybrid Attention Transformer
   - **Strength**: State-of-the-art detail recovery

### Configuration Updates

#### New Settings

Add to `config/settings.json`:

```json
{
  "pipeline": {
    "auto_analyze": true,
    "default_preset": "balanced",
    "colorization": {
      "enabled": true,
      "model": "ddcolor",
      "strength": 0.8,
      "skip_color_content": true
    },
    "detail_enhancement": {
      "enabled": true,
      "model": "hat",
      "strength": 0.7,
      "adaptive": true
    },
    "quality_thresholds": {
      "blur_threshold": 100.0,
      "noise_threshold": 15.0,
      "detail_threshold": 0.5
    }
  },
  "gui": {
    "advanced_mode": false,
    "show_previews": true,
    "show_metrics": true
  }
}
```

## Implementation Plan

See `tasks.md` for detailed implementation steps.

## Benefits

1. **Comprehensive Restoration**: Single tool for all restoration needs
2. **Maximum Quality**: Best-in-class models for each stage
3. **User Control**: Granular control over every processing aspect
4. **Intelligent Processing**: Automatic analysis with adaptive parameters
5. **Time Efficiency**: Optimized pipeline with skip logic for unnecessary stages
6. **Professional Results**: Quality comparable to commercial tools like Topaz Video AI

## Risks & Mitigation

### Risks

1. **Model Size**: Adding 3+ new models increases download requirements (~700 MB total)
   - **Mitigation**: On-demand downloading, compress models, offer "lite" versions

2. **Processing Time**: More stages = longer processing
   - **Mitigation**: Skip logic, parallel processing where possible, GPU optimization

3. **Memory Usage**: Multiple large models may exceed available memory
   - **Mitigation**: Unload models between stages, tile-based processing, memory monitoring

4. **Complexity**: Advanced UI may overwhelm beginners
   - **Mitigation**: Default to simple mode, progressive disclosure, good presets

### Technical Challenges

1. **DDColor Integration**: Different architecture than current Spandrel models
   - **Solution**: Add DDColor wrapper to Spandrel or create custom loader

2. **Temporal Consistency**: Video colorization may flicker
   - **Solution**: Use DeOldify for video, add temporal smoothing filters

3. **Color/Grayscale Detection**: Need reliable auto-detection
   - **Solution**: Analyze color saturation statistics, user override option

## Success Metrics

1. **Quality**: PSNR improvement > 5 dB, SSIM improvement > 0.15
2. **User Adoption**: >60% of users try colorization on B&W content
3. **Performance**: Complete pipeline processes 1080p video at >0.5 fps (with GPU)
4. **Reliability**: <5% failure rate across diverse content types

## Alternatives Considered

### Alternative 1: Preset-Only Interface
- **Pros**: Simpler, faster to implement
- **Cons**: Less user control, doesn't meet "advanced manual control" requirement
- **Decision**: Rejected in favor of hybrid approach

### Alternative 2: Cloud-Based Processing
- **Pros**: No local compute requirements, faster processing
- **Cons**: Privacy concerns, ongoing costs, internet dependency
- **Decision**: Rejected, maintain local-first architecture

### Alternative 3: Plugin Architecture
- **Pros**: Extensible, community contributions
- **Cons**: More complex, harder to test, fragmented experience
- **Decision**: Deferred to future enhancement

## Future Enhancements

Post-implementation opportunities:

1. **Video Frame Interpolation**: AI-generated slow motion
2. **Audio Enhancement**: Denoise, upscale audio alongside video
3. **3D Enhancement**: Depth estimation and 3D conversion
4. **Style Transfer**: Apply artistic styles to restored content
5. **Automated Preset Generation**: Learn optimal settings from user preferences
6. **Cloud Sync**: Optional cloud backup and sharing

## References

- [DDColor: Towards Photo-Realistic Image Colorization](https://github.com/piddnad/DDColor)
- [DeOldify: Colorizing and Restoring Old Images](https://github.com/jantic/DeOldify)
- [HAT: Hybrid Attention Transformer](https://github.com/XPixelGroup/HAT)
- [vs-deoldify: Vapoursynth Filter Combining DDColor and DeOldify](https://github.com/dan64/vs-deoldify)
- [Spandrel: Universal Model Loader](https://github.com/chaiNNer-org/spandrel)
- [Best AI Video Enhancers 2025 Comparison](https://www.aiarty.com/ai-video-enhancer/best-ai-video-enhancer.htm)
- [Top AI Video Upscalers 2025](https://www.digitalcitizen.life/best-ai-video-enhancer/)

## Approval

This proposal requires review and approval before implementation begins.

**Questions for stakeholders:**
1. Are the proposed models (DDColor, DeOldify, HAT) acceptable?
2. Is the 700 MB total model download size acceptable?
3. Should we prioritize image or video colorization first?
4. Any concerns about the advanced GUI complexity?
