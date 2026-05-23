# Colorization Capability Specification

**Capability**: Colorization
**Version**: 1.0
**Status**: Proposed

## Overview

This specification defines the colorization capability that converts grayscale (black & white) images and videos to realistic color outputs using state-of-the-art AI models (DDColor, DeOldify).

## ADDED Requirements

### Requirement COL-001: Grayscale Detection

The system MUST automatically detect whether input content is grayscale, color, or sepia-toned.

#### Scenario: Detect pure black & white image

**Given** a user provides a grayscale JPEG image
**When** the colorization processor analyzes the image
**Then** it MUST detect color_space as "grayscale"
**And** it MUST recommend colorization processing

#### Scenario: Detect color image and skip

**Given** a user provides a full-color RGB image
**When** the colorization processor analyzes the image
**Then** it MUST detect color_space as "color"
**And** it MUST skip colorization processing by default
**And** the user MAY override to force colorization

#### Scenario: Detect sepia-toned image

**Given** a user provides a sepia-toned historical image
**When** the colorization processor analyzes the image
**Then** it MUST detect color_space as "sepia"
**And** it SHOULD recommend colorization with "faded color" handling

### Requirement COL-002: DDColor Model Integration

The system MUST support DDColor model for photo-realistic colorization.

#### Scenario: Load DDColor model

**Given** DDColor model is not yet downloaded
**When** user requests colorization with DDColor
**Then** system MUST download ddcolor_modelscope.pth (~140 MB)
**And** system MUST load model into memory
**And** system MUST place model on optimal device (MPS/CUDA/CPU)

#### Scenario: Colorize single image with DDColor

**Given** a grayscale 1920x1080 image
**And** DDColor model is loaded
**When** user processes image with colorization enabled
**Then** system MUST output colorized RGB image
**And** output MUST maintain original resolution
**And** output MUST have realistic color tones
**And** processing MUST complete within 10 seconds on GPU

#### Scenario: Handle large image with tiling

**Given** a grayscale 7680x4320 (8K) image
**And** DDColor model is loaded
**When** user processes image with colorization
**Then** system MUST use tile-based processing
**And** tiles MUST overlap by at least 32 pixels
**And** tile blending MUST be seamless (no visible boundaries)

### Requirement COL-003: DeOldify Model Support

The system MUST support DeOldify model as fallback for video colorization with better temporal consistency.

#### Scenario: Load DeOldify model

**Given** DeOldify model is not yet downloaded
**When** user requests colorization with DeOldify
**Then** system MUST download deoldify_video.pth (~123 MB)
**And** system MUST load model into memory

#### Scenario: Colorize video with temporal consistency

**Given** a grayscale video with 300 frames
**And** DeOldify model is loaded
**When** user processes video with colorization
**Then** system MUST colorize all frames
**And** system MUST apply temporal smoothing
**And** color transitions between frames MUST be smooth
**And** output MUST have minimal color flicker

### Requirement COL-004: Hybrid Colorization Mode

The system SHOULD support hybrid mode combining DDColor and DeOldify for best results.

#### Scenario: Blend DDColor and DeOldify results

**Given** both DDColor and DeOldify models are loaded
**And** hybrid mode is enabled
**When** user processes an image
**Then** system MUST run both models
**And** system MUST blend outputs with 70% DDColor, 30% DeOldify
**And** blended output MUST combine DDColor's quality with DeOldify's natural tones

### Requirement COL-005: Temporal Smoothing for Video

The system MUST apply temporal smoothing to video colorization to prevent flicker.

#### Scenario: Smooth color transitions across frames

**Given** a video frame sequence being colorized
**And** temporal smoothing is enabled (default)
**When** processing frame N
**Then** system MUST consider colors from frames N-2, N-1, N, N+1, N+2
**And** system MUST blend AB channels in LAB color space
**And** system MUST use alpha=0.3 for temporal weight
**And** result MUST maintain temporal consistency

#### Scenario: User disables temporal smoothing

**Given** temporal smoothing is disabled
**When** processing video frames
**Then** system MUST process each frame independently
**And** system MAY display warning about potential flicker

### Requirement COL-006: Colorization Strength Control

The system MUST allow users to control colorization strength/intensity.

#### Scenario: Apply partial colorization

**Given** a grayscale image
**And** colorization strength is set to 50%
**When** user processes the image
**Then** system MUST blend colorized output 50% with original grayscale
**And** result MUST appear as subtle colorization

#### Scenario: Apply full colorization

**Given** a grayscale image
**And** colorization strength is set to 100%
**When** user processes the image
**Then** system MUST output fully saturated colorized image

### Requirement COL-007: Memory Management

The system MUST manage memory efficiently during colorization.

#### Scenario: Process large batch with limited memory

**Given** a batch of 100 images to colorize
**And** GPU memory is 4GB
**When** processing the batch
**Then** system MUST unload colorization model after batch completion
**And** system MUST call cleanup_gpu_memory() every 10 images
**And** system MUST NOT exceed memory limits

### Requirement COL-008: Performance Requirements

The system MUST meet performance targets for colorization.

#### Scenario: Real-time-ish colorization on GPU

**Given** a 1920x1080 grayscale image
**And** DDColor model on RTX 3080 or M1 Pro MPS
**When** user processes the image
**Then** processing MUST complete within 5 seconds
**And** GPU utilization MUST be >70%

#### Scenario: Batch processing efficiency

**Given** 50 grayscale images (1920x1080)
**When** user runs batch colorization
**Then** average processing time MUST be <3 seconds per image (GPU)
**And** system MUST provide progress updates every 10%

### Requirement COL-009: Error Handling

The system MUST handle colorization errors gracefully.

#### Scenario: Handle model loading failure

**Given** DDColor model download fails
**When** user attempts colorization
**Then** system MUST display error message "Failed to load DDColor model"
**And** system SHOULD offer to retry download
**And** system SHOULD suggest DeOldify as fallback

#### Scenario: Handle out-of-memory error

**Given** colorization encounters GPU memory error
**When** processing large image
**Then** system MUST switch to tile-based processing automatically
**And** system MUST notify user "Using tiled processing due to memory constraints"
**And** processing MUST complete successfully

### Requirement COL-010: Configuration Persistence

The system MUST persist colorization settings across sessions.

#### Scenario: Save colorization preferences

**Given** user sets colorization model to "DDColor"
**And** user sets strength to 80%
**And** user enables temporal smoothing
**When** user closes and reopens application
**Then** settings MUST be restored from config/settings.json
**And** colorization model MUST still be "DDColor"
**And** strength MUST be 80%
**And** temporal smoothing MUST be enabled

## Quality Metrics

### Colorization Quality
- **Color realism**: Subjective evaluation, colors should match expected real-world colors
- **Temporal consistency**: For video, frame-to-frame color variation < 5% in LAB color space
- **Processing accuracy**: 100% of grayscale images should be colorized without crashes

### Performance Metrics
- **Throughput**: >0.3 images/second on GPU for 1080p images
- **Memory efficiency**: Peak memory < 2x model size
- **Temporal smoothing overhead**: <10% additional processing time

## Dependencies

- **Model Files**: DDColor (~140 MB), DeOldify (~123 MB)
- **Libraries**: PyTorch, OpenCV, NumPy
- **Spandrel**: Version >=0.3.4 (may need custom loader for DDColor)
- **Hardware**: NVIDIA GPU with CUDA, or Apple Silicon with MPS, or CPU fallback

## Related Specifications

- **Analysis Capability**: Provides grayscale detection
- **Pipeline Orchestration**: Integrates colorization as stage 2
- **GUI Advanced Controls**: Provides UI for colorization settings

## References

- [DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders](https://github.com/piddnad/DDColor)
- [DeOldify: Colorizing and Restoring Old Images](https://github.com/jantic/DeOldify)
- [Hugging Face DDColor Models](https://huggingface.co/piddnad/DDColor-models)
