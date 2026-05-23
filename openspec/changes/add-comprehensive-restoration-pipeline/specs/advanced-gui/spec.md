# Advanced GUI Controls Capability Specification

**Capability**: Advanced GUI Controls
**Version**: 1.0
**Status**: Proposed

## Overview

This specification defines the advanced GUI interface that provides granular manual control over all processing stages, including colorization, detail enhancement, deblurring, denoising, face restoration, and super-resolution.

## ADDED Requirements

### Requirement GUI-001: Simple/Advanced Mode Toggle

The system MUST provide both Simple and Advanced operation modes.

#### Scenario: Default to Simple mode for beginners

**Given** a new user launches the application
**Then** GUI MUST start in Simple mode by default
**And** Simple mode MUST show preset-based interface only
**And** Advanced controls MUST be hidden

#### Scenario: Switch to Advanced mode

**Given** user is in Simple mode
**When** user clicks "Advanced Mode" toggle
**Then** GUI MUST display Advanced Pipeline Panel
**And** all stage controls MUST become visible
**And** mode preference MUST be saved in config/settings.json

#### Scenario: Switch back to Simple mode

**Given** user is in Advanced mode
**When** user clicks "Simple Mode" toggle
**Then** GUI MUST hide Advanced Pipeline Panel
**And** GUI MUST show Simple preset interface
**And** current pipeline settings MUST be preserved

### Requirement GUI-002: Stage Control Widgets

The system MUST provide individual control widgets for each pipeline stage.

#### Scenario: Display all pipeline stages

**Given** user is in Advanced mode
**Then** GUI MUST display 7 stage control widgets:
- Colorization
- Detail Enhancement
- Deblurring
- Denoising
- Face Restoration
- Super-Resolution
- (Stabilization if applicable)
**And** widgets MUST be arranged vertically in processing order

#### Scenario: Enable/disable individual stage

**Given** user views the Colorization stage control
**When** user unchecks the "Colorization" checkbox
**Then** colorization MUST be disabled for processing
**And** widget controls MUST become visually dimmed/disabled
**And** setting MUST persist in session

#### Scenario: Adjust stage strength

**Given** Denoising stage is enabled
**When** user drags the strength slider to 70%
**Then** slider value label MUST update to "70%"
**And** denoising strength MUST be set to 0.7
**And** processing MUST use this strength value
**And** slider MUST provide smooth dragging (50 steps minimum)

#### Scenario: Select model for stage

**Given** Face Restoration stage is enabled
**When** user clicks model dropdown
**Then** dropdown MUST show available models: ["CodeFormer", "GFPGAN 1.4", "GFPGAN 1.3"]
**And** user CAN select different model
**And** selected model MUST be used for processing

### Requirement GUI-003: Live Preview Panel

The system MUST provide before/after preview with zoom and comparison features.

#### Scenario: Display before/after preview

**Given** user has processed an image
**When** processing completes
**Then** preview panel MUST show side-by-side before and after images
**And** images MUST be scaled to fit 400x300 display area
**And** aspect ratio MUST be preserved

#### Scenario: Zoom into preview

**Given** before/after preview is displayed
**When** user drags zoom slider to 2.0x
**Then** both images MUST zoom to 200%
**And** user MUST be able to pan zoomed images
**And** pan positions MUST be synchronized between before/after

#### Scenario: Update preview during processing

**Given** user is processing a video
**When** processing reaches every 10th frame
**Then** preview MUST update to show current frame progress
**And** update MUST occur within 2 seconds of frame completion
**And** GUI MUST remain responsive during update

### Requirement GUI-004: Quality Metrics Display

The system MUST display quality metrics before and after processing.

#### Scenario: Display PSNR improvement

**Given** an image is processed
**When** quality metrics are calculated
**Then** metrics display MUST show:
- "PSNR: 28.5 dB → 35.2 dB"
**And** improvement arrow MUST be colored green for improvement
**And** improvement MUST be highlighted visually

#### Scenario: Display SSIM improvement

**Given** an image is processed
**Then** metrics display MUST show SSIM:
- "SSIM: 0.76 → 0.92"
**And** improvement MUST be clearly visible

#### Scenario: Calculate metrics efficiently

**Given** user processes a 4K image
**When** metrics calculation begins
**Then** PSNR and SSIM MUST be calculated within 1 second
**And** calculation MUST NOT block GUI updates

### Requirement GUI-005: Preset Manager

The system MUST allow users to save, load, and manage processing presets.

#### Scenario: Save custom preset

**Given** user has configured 7 stages with custom settings
**When** user clicks "Save Preset" button
**And** enters preset name "My B&W Restoration"
**Then** system MUST save all stage settings to JSON file
**And** preset MUST appear in preset dropdown
**And** file MUST be saved to config/presets/my_bw_restoration.json

#### Scenario: Load saved preset

**Given** user has saved preset "My B&W Restoration"
**When** user selects preset from dropdown
**Then** system MUST load all stage settings
**And** all stage controls MUST update to reflect loaded settings
**And** user MUST see confirmation "Preset loaded successfully"

#### Scenario: Delete preset

**Given** user has saved preset "My B&W Restoration"
**When** user clicks delete button next to preset
**Then** system MUST prompt for confirmation
**And** IF confirmed, preset file MUST be deleted
**And** preset MUST be removed from dropdown

#### Scenario: Export/import presets

**Given** user has multiple saved presets
**When** user clicks "Export Presets" button
**Then** system MUST create a ZIP file with all preset JSON files
**And** user MUST be able to share ZIP with others
**When** user imports preset ZIP
**Then** all presets MUST be extracted to config/presets/
**And** presets MUST appear in dropdown

### Requirement GUI-006: Batch Processing Queue

The system MUST support batch processing with visual queue management.

#### Scenario: Add files to batch queue via drag-drop

**Given** user is in Advanced mode
**When** user drags 10 video files onto the batch queue area
**Then** all files MUST be added to queue
**And** each file MUST show thumbnail preview
**And** each file MUST show filename and duration

#### Scenario: Reorder queue items

**Given** batch queue contains 5 files
**When** user drags item 3 to position 1
**Then** queue order MUST update
**And** processing MUST respect new order

#### Scenario: Remove files from queue

**Given** batch queue contains 10 files
**When** user clicks "X" button on file 5
**Then** file 5 MUST be removed from queue
**And** remaining 9 files MUST stay in order

#### Scenario: Process batch with progress tracking

**Given** batch queue contains 5 files
**When** user clicks "Process Batch" button
**Then** system MUST process files sequentially
**And** current file MUST be highlighted
**And** completed files MUST show green checkmark
**And** failed files MUST show red X with error tooltip
**And** overall progress MUST show "3/5 complete"

#### Scenario: Batch processing doesn't block UI

**Given** batch processing is running
**When** user interacts with other GUI elements
**Then** GUI MUST remain responsive
**And** user MUST be able to cancel batch
**And** user SHOULD be able to add more files to queue

### Requirement GUI-007: Real-Time Progress Tracking

The system MUST provide detailed progress information during processing.

#### Scenario: Display multi-stage progress

**Given** user is processing video with 7 stages enabled
**When** processing is at stage 3 (Deblurring), frame 45/200
**Then** progress display MUST show:
- "Stage 3/7: Deblurring"
- "Frame 45/200 (22%)"
- "Estimated time remaining: 8 minutes"
**And** progress bar MUST fill proportionally

#### Scenario: Update progress smoothly

**Given** processing is ongoing
**When** each frame completes
**Then** progress MUST update within 500ms
**And** updates MUST NOT cause UI flicker
**And** time estimates MUST be reasonably accurate (±20%)

### Requirement GUI-008: Responsive Layout

The system MUST provide a responsive layout that adapts to window size.

#### Scenario: Resize window to smaller size

**Given** window is 1200x800 (default)
**When** user resizes to 1000x600 (minimum)
**Then** Advanced Pipeline Panel MUST scale controls
**And** preview images MUST resize proportionally
**And** no controls MUST be cut off or inaccessible

#### Scenario: Expand window to larger size

**Given** window is 1200x800
**When** user resizes to 1920x1080
**Then** preview images MUST enlarge
**And** quality metrics MUST use larger font
**And** controls MUST spread out for better spacing

### Requirement GUI-009: Keyboard Shortcuts

The system SHOULD provide keyboard shortcuts for common actions.

#### Scenario: Toggle modes with keyboard

**Given** user is in Simple mode
**When** user presses Ctrl+Shift+A (Cmd+Shift+A on Mac)
**Then** GUI MUST switch to Advanced mode

#### Scenario: Start processing with Enter

**Given** user has configured settings
**When** user presses Enter key
**Then** processing MUST start (same as clicking Process button)

### Requirement GUI-010: Error Display and Handling

The system MUST display errors clearly and provide recovery options.

#### Scenario: Display stage failure

**Given** Colorization stage fails due to model error
**Then** error dialog MUST appear:
- Title: "Colorization Failed"
- Message: "Failed to load DDColor model. Check internet connection and retry."
- Buttons: [Retry] [Skip Stage] [Cancel Processing]
**And** user MUST be able to choose recovery action

#### Scenario: Display validation errors

**Given** user enables Super-Resolution but no model is selected
**When** user clicks Process
**Then** validation error MUST appear:
- "Please select a super-resolution model before processing"
**And** Super-Resolution control MUST be highlighted in red
**And** processing MUST NOT start

## MODIFIED Requirements

### Requirement GUI-011: Integration with Existing Components

The Advanced GUI MUST integrate seamlessly with existing ReadySR components.

#### Scenario: Maintain Simple mode compatibility

**Given** existing users have Simple mode workflows
**When** they update to version with Advanced mode
**Then** Simple mode MUST work identically to before
**And** default MUST remain Simple mode
**And** no existing functionality MUST be broken

#### Scenario: Share processors with existing code

**Given** Advanced mode uses ImageProcessor, VideoProcessor
**When** processing starts
**Then** same processor instances MUST be used as Simple mode
**And** model_manager MUST be shared between modes
**And** no code duplication MUST exist

## Quality Metrics

### Usability Metrics
- **Task completion**: Users can configure and run pipeline in <3 minutes
- **Error recovery**: Users can recover from errors without restart >90% of time
- **Learning curve**: Users understand Advanced mode after <10 minutes

### Performance Metrics
- **UI responsiveness**: All interactions respond within 100ms
- **Preview update**: Preview updates within 2 seconds of processing milestone
- **Memory usage**: GUI components use <200 MB RAM

### Visual Quality
- **Layout consistency**: No overlapping elements at any window size
- **Color scheme**: Matches existing dark theme
- **Font readability**: All text readable at 1920x1080 and 1024x768

## Dependencies

- **CustomTkinter**: >=5.2.0 for GUI framework
- **Pillow**: For image display in previews
- **Processors**: ImageProcessor, VideoProcessor, ColorizationProcessor, DetailEnhancer
- **Model Manager**: For model selection dropdowns

## Related Specifications

- **Colorization Capability**: Provides colorization stage control
- **Detail Enhancement Capability**: Provides detail enhancement stage control
- **Pipeline Orchestration**: Backend for multi-stage processing

## References

- [CustomTkinter Documentation](https://customtkinter.tomschimansky.com/)
- [Material Design Guidelines for Advanced Controls](https://m3.material.io/)
