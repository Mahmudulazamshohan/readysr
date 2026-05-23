# Analysis Capability Specification

**Capability**: Input Analysis
**Version**: 1.0
**Status**: Proposed

## Overview

This specification defines the automated analysis capability that detects degradation types, measures quality metrics, and recommends optimal processing stages with appropriate strength settings.

## ADDED Requirements

### Requirement ANA-001: Color Space Detection

The system MUST automatically detect whether content is grayscale, color, or sepia-toned.

#### Scenario: Detect grayscale image via LAB color space

**Given** a pure black & white image
**When** analyzer checks color space
**Then** system MUST convert to LAB color space
**And** system MUST measure standard deviation of A and B channels
**And** IF std(A) <5 AND std(B) <5, THEN return "grayscale"

#### Scenario: Detect color image

**Given** a full-color RGB image
**When** analyzer checks color space
**Then** system MUST measure LAB A and B channel std
**And** IF std(A) >15 OR std(B) >15, THEN return "color"

#### Scenario: Detect sepia-toned image

**Given** a faded sepia photograph
**When** analyzer checks color space
**Then** IF std(A) is 5-15 AND std(B) is 5-15, THEN return "sepia"

### Requirement ANA-002: Blur Detection

The system MUST measure blur levels using Laplacian variance method.

#### Scenario: Detect severely blurred image

**Given** a motion-blurred image
**When** analyzer calculates blur score
**Then** system MUST apply Laplacian filter
**And** system MUST calculate variance of Laplacian
**And** IF variance <100, THEN classify as "severely blurred"
**And** system MUST recommend deblur strength 0.9

#### Scenario: Detect moderately blurred image

**Given** a slightly out-of-focus image
**When** analyzer calculates blur score
**Then** IF variance is 100-300, THEN classify as "moderately blurred"
**And** system MUST recommend deblur strength 0.5

#### Scenario: Detect sharp image

**Given** a sharp, well-focused image
**When** analyzer calculates blur score
**Then** IF variance >300, THEN classify as "sharp"
**And** system MUST recommend skipping deblurring

### Requirement ANA-003: Noise Detection

The system MUST measure noise levels using high-frequency component analysis.

#### Scenario: Detect very noisy image

**Given** an image with heavy ISO noise
**When** analyzer calculates noise score
**Then** system MUST extract high-frequency components
**And** system MUST calculate standard deviation
**And** IF std >20, THEN classify as "very noisy"
**And** system MUST recommend denoise strength 0.9

#### Scenario: Detect moderately noisy image

**Given** an image with moderate grain
**When** analyzer calculates noise score
**Then** IF std is 10-20, THEN classify as "moderately noisy"
**And** system MUST recommend denoise strength 0.5

#### Scenario: Detect clean image

**Given** a clean, noise-free image
**When** analyzer calculates noise score
**Then** IF std <10, THEN classify as "clean"
**And** system MUST recommend skipping denoising

### Requirement ANA-004: Quality Metrics Calculation

The system SHOULD calculate blind quality metrics (BRISQUE, NIQE).

#### Scenario: Calculate BRISQUE score

**Given** an image of any quality
**When** analyzer calculates BRISQUE
**Then** system MUST use BRISQUE algorithm
**And** score MUST be in range 0-100
**And** lower scores MUST indicate better quality
**And** calculation MUST complete within 2 seconds for 1080p image

#### Scenario: Calculate NIQE score

**Given** an image of any quality
**When** analyzer calculates NIQE
**Then** system MUST use NIQE algorithm
**And** score MUST be in range 0-100
**And** lower scores MUST indicate better quality

### Requirement ANA-005: Video Sample Analysis

The system MUST analyze a sample of video frames rather than all frames for efficiency.

#### Scenario: Analyze video with 300 frames

**Given** a video with 300 frames
**When** analyzer is configured for sample_count=10
**Then** system MUST select 10 evenly distributed frames
**And** system MUST analyze each sample frame
**And** system MUST aggregate results (mean, min, max)
**And** analysis MUST complete within 30 seconds

#### Scenario: Handle very short videos

**Given** a video with only 5 frames
**When** analyzer is configured for sample_count=10
**Then** system MUST analyze all 5 available frames
**And** system MUST NOT error due to insufficient samples

### Requirement ANA-006: Degradation Recommendation Engine

The system MUST recommend which processing stages to enable based on analysis.

#### Scenario: Recommend full restoration for degraded B&W video

**Given** analysis detects:
- color_space: "grayscale"
- blur_score: 85 (severely blurred)
- noise_score: 22 (very noisy)
- detail_quality: 0.3 (low detail)
**When** recommendation engine runs
**Then** system MUST recommend enabling:
- Colorization: strength 0.8
- Detail Enhancement: strength 0.7
- Deblurring: strength 0.9
- Denoising: strength 0.9
- Face Restoration: strength 0.7
- Super-Resolution: 4x

#### Scenario: Recommend minimal processing for high-quality color video

**Given** analysis detects:
- color_space: "color"
- blur_score: 450 (sharp)
- noise_score: 6 (clean)
- detail_quality: 0.85 (high detail)
**When** recommendation engine runs
**Then** system MUST recommend:
- Skip colorization (already color)
- Skip detail enhancement (already detailed)
- Skip deblurring (already sharp)
- Skip denoising (already clean)
- Optional: Face Restoration if faces detected
- Optional: Super-Resolution if upscaling desired

### Requirement ANA-007: Face Detection Integration

The system SHOULD detect presence of faces to recommend face restoration.

#### Scenario: Detect faces in portrait video

**Given** a video with close-up portraits
**When** analyzer checks for faces in sample frames
**Then** system MUST use OpenCV Haar Cascade or similar
**And** IF faces detected in >30% of samples, THEN recommend face restoration
**And** system MUST estimate face size distribution

#### Scenario: Skip face restoration for landscape video

**Given** a landscape/scenery video with no people
**When** analyzer checks for faces
**Then** IF faces detected in <10% of samples, THEN recommend skipping face restoration

### Requirement ANA-008: Processing Time Estimation

The system SHOULD estimate total processing time based on analysis.

#### Scenario: Estimate processing time for 1080p video

**Given** a 1080p video, 60 seconds, 30 fps (1800 frames)
**And** analysis recommends 5 stages enabled
**And** user has RTX 3080 GPU
**When** time estimator calculates
**Then** system MUST estimate:
- Colorization: 1800 * 2s = 3600s
- Detail Enhancement: 1800 * 4s = 7200s
- Deblur: 1800 * 1s = 1800s
- Denoise: 1800 * 1.5s = 2700s
- Upscale 4x: 1800 * 3s = 5400s
- Total: ~5.8 hours
**And** system MUST display estimate to user
**And** user MUST be able to adjust stages to reduce time

### Requirement ANA-009: Analysis Caching

The system SHOULD cache analysis results to avoid re-computation.

#### Scenario: Cache analysis by file hash

**Given** user analyzes same video file twice
**When** second analysis request is made
**Then** system MUST calculate file hash (SHA256)
**And** system MUST check cache for existing analysis
**And** IF found AND file hasn't changed, THEN return cached results
**And** analysis MUST complete in <1 second (cache hit)

#### Scenario: Invalidate cache on file modification

**Given** cached analysis exists for video file
**When** file is modified (different hash)
**Then** system MUST detect hash mismatch
**And** system MUST re-run analysis
**And** system MUST update cache with new results

### Requirement ANA-010: Batch Analysis

The system SHOULD efficiently analyze multiple files in batch.

#### Scenario: Analyze 20 videos for batch processing

**Given** user adds 20 videos to batch queue
**When** user clicks "Analyze All"
**Then** system MUST analyze each video with sample_count=5 (fast mode)
**And** system SHOULD run analyses in parallel (4 workers)
**And** system MUST display progress "Analyzing 12/20..."
**And** batch analysis MUST complete in <5 minutes

### Requirement ANA-011: Analysis Report Generation

The system SHOULD generate human-readable analysis reports.

#### Scenario: Generate text report

**Given** analysis is complete for a video
**When** user requests analysis report
**Then** system MUST generate report with:
```
Video Analysis Report
=====================
File: old_family_video.mp4
Duration: 120 seconds
Resolution: 720x480
Frames: 3600

Degradation Analysis:
- Color Space: Grayscale (B&W)
- Blur Level: Severe (score: 95)
- Noise Level: High (score: 18)
- Detail Quality: Low (score: 0.35)
- Faces Detected: Yes (12 instances)

Recommendations:
[x] Enable Colorization (DDColor, strength: 80%)
[x] Enable Detail Enhancement (HAT, strength: 70%)
[x] Enable Deblurring (Wiener, strength: 90%)
[x] Enable Denoising (NL-means, strength: 80%)
[x] Enable Face Restoration (CodeFormer, fidelity: 0.7)
[x] Enable Super-Resolution (RealESRGAN 4x)

Estimated Processing Time: 3.5 hours (GPU)
```
**And** report MUST be saved to work_*/analysis_report.txt

## MODIFIED Requirements

### Requirement ANA-012: Integration with Pipeline

The analysis capability MUST integrate with the pipeline orchestrator.

#### Scenario: Auto-configure pipeline from analysis

**Given** user enables "Auto-Analyze" in GUI
**And** user selects input file
**When** processing starts
**Then** analysis MUST run first
**And** pipeline MUST auto-enable stages per recommendations
**And** user MUST see "Auto-configured based on analysis" notification
**And** user MAY override recommendations

## Quality Metrics

### Analysis Accuracy
- **Color space detection**: >98% accuracy on test dataset
- **Blur detection**: Correlation >0.85 with subjective blur ratings
- **Noise detection**: Correlation >0.80 with subjective noise ratings
- **Face detection**: >90% recall, >80% precision

### Performance Metrics
- **Single image analysis**: <2 seconds for 1080p image
- **Video sample analysis**: <30 seconds for 10 samples
- **Batch analysis**: <15 seconds per video (5 samples, parallel)

### Recommendation Quality
- **User acceptance**: >70% of users accept recommendations without modification
- **Processing time accuracy**: Time estimates within ±30% of actual

## Dependencies

- **OpenCV**: For Laplacian, high-frequency analysis, face detection
- **NumPy**: For statistical calculations
- **Optional**: scikit-image for BRISQUE/NIQE if available
- **Related Capabilities**: All processing stages use analysis results

## Related Specifications

- **Colorization Capability**: Uses color space detection
- **Detail Enhancement Capability**: Uses detail quality measurement
- **Pipeline Orchestration**: Uses recommendations for auto-configuration

## References

- [Laplacian Variance Blur Detection](https://www.pyimagesearch.com/2015/09/07/blur-detection-with-opencv/)
- [BRISQUE: Blind Image Quality Assessment](https://live.ece.utexas.edu/research/Quality/index.htm)
- [OpenCV Face Detection](https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html)
