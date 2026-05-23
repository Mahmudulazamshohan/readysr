# Implementation Tasks: Comprehensive Restoration Pipeline

**Change ID**: `add-comprehensive-restoration-pipeline`
**Estimated Effort**: 5-7 days
**Priority**: High

## Phase 1: Foundation (Day 1-2)

### Task 1.1: Model Manager Extensions
**Dependencies**: None
**Effort**: 4 hours

- [ ] Add DDColor model entry to `model_manager.py:get_popular_models()`
- [ ] Add DeOldify model entry to model registry
- [ ] Add HAT model entry to model registry
- [ ] Implement `estimate_memory_usage()` method
- [ ] Test model downloading for new models
- [ ] Verify Spandrel compatibility with DDColor and HAT

**Validation**:
```bash
python -c "
from model_manager import ModelManager
mm = ModelManager()
mm.download_model('DDColor')
mm.download_model('HAT_L_SR4x')
print('[OK] Models downloaded')
"
```

### Task 1.2: Analysis Module
**Dependencies**: None
**Effort**: 6 hours

- [ ] Create `cli/analysis_module.py`
- [ ] Implement `VideoAnalyzer` class
- [ ] Implement `detect_color_space()` method (grayscale/color/sepia detection)
- [ ] Implement `measure_blur()` using Laplacian variance
- [ ] Implement `measure_noise()` using high-frequency std
- [ ] Implement `measure_quality()` with BRISQUE/NIQE
- [ ] Implement `recommend_pipeline()` based on analysis
- [ ] Add unit tests for all detection methods

**Validation**:
```bash
python -c "
from cli.analysis_module import VideoAnalyzer
import cv2
analyzer = VideoAnalyzer()
image = cv2.imread('test_files/test_bw.jpg')
analysis = analyzer.analyze_image(image)
print(f'Color space: {analysis[\"color_space\"]}')
print(f'Blur score: {analysis[\"blur_score\"]}')
print(f'Noise score: {analysis[\"noise_score\"]}')
"
```

### Task 1.3: Configuration Schema Extension
**Dependencies**: None
**Effort**: 2 hours

- [ ] Update `config/settings.json` with new pipeline settings
- [ ] Add colorization configuration section
- [ ] Add detail enhancement configuration section
- [ ] Add analysis configuration section
- [ ] Add performance settings (max_loaded_models, tile_size)
- [ ] Create configuration migration function for backward compatibility
- [ ] Test configuration loading and migration

**Validation**:
```bash
python -c "
import json
with open('config/settings.json') as f:
    config = json.load(f)
assert 'pipeline' in config
assert 'colorization' in config['pipeline']
print('[OK] Configuration updated')
"
```

## Phase 2: Colorization (Day 2-3)

### Task 2.1: DDColor Integration
**Dependencies**: Task 1.1
**Effort**: 8 hours

- [ ] Research DDColor model API and input/output format
- [ ] Create `processing_colorization.py` module
- [ ] Implement `ColorizationProcessor` class
- [ ] Implement DDColor model loader (custom or Spandrel adapter)
- [ ] Implement `is_grayscale()` detection method
- [ ] Implement `colorize_image()` for single images
- [ ] Add preprocessing (grayscale → RGB conversion if needed)
- [ ] Add postprocessing (color space conversion, normalization)
- [ ] Test on sample B&W images
- [ ] Handle memory errors with tile-based processing

**Validation**:
```bash
python -c "
from processing_colorization import ColorizationProcessor
from model_manager import ModelManager
mm = ModelManager()
mm.load_model('DDColor')
cp = ColorizationProcessor(mm)
cp.process_image('test_files/bw_image.jpg', 'output_colorized.jpg')
print('[OK] Colorization works')
"
```

### Task 2.2: Video Colorization Module
**Dependencies**: Task 2.1
**Effort**: 6 hours

- [ ] Create `cli/colorize_module.py`
- [ ] Implement `VideoColorizer` class
- [ ] Implement `colorize_video_sequence()` for frame-by-frame processing
- [ ] Implement temporal smoothing (`_temporal_smooth()` method)
- [ ] Add progress tracking with callbacks
- [ ] Add GPU cleanup every N frames
- [ ] Test on short B&W video clip
- [ ] Measure and optimize temporal consistency

**Validation**:
```bash
readysr-enhance enhance test_bw_video.mp4 --colorize --scale 1 --keep-frames
# Check work_*/colorized/ for smooth color transitions
```

### Task 2.3: DeOldify Fallback (Optional)
**Dependencies**: Task 2.1
**Effort**: 4 hours (optional, can parallelize)

- [ ] Integrate DeOldify model
- [ ] Implement hybrid mode (DDColor + DeOldify blending)
- [ ] Add model selection in configuration
- [ ] Test hybrid vs single-model results
- [ ] Document when to use each model

## Phase 3: Detail Enhancement (Day 3-4)

### Task 3.1: HAT Model Integration
**Dependencies**: Task 1.1
**Effort**: 6 hours

- [ ] Research HAT model API and input/output format
- [ ] Create `cli/detail_module.py`
- [ ] Implement `DetailEnhancer` class
- [ ] Implement HAT model loader via Spandrel
- [ ] Implement `enhance_image()` method
- [ ] Add tile-based processing for large images
- [ ] Test on low-detail sample images
- [ ] Measure quality improvement (PSNR, SSIM)

**Validation**:
```bash
python -c "
from cli.detail_module import DetailEnhancer
from model_manager import ModelManager
mm = ModelManager()
mm.load_model('HAT_L_SR4x')
de = DetailEnhancer(mm)
de.enhance_image('test_files/low_detail.jpg', 'output_enhanced.jpg')
print('[OK] Detail enhancement works')
"
```

### Task 3.2: Adaptive Sharpening
**Dependencies**: Task 3.1
**Effort**: 4 hours

- [ ] Implement `analyze_detail_quality()` method
- [ ] Implement adaptive unsharp masking
- [ ] Add edge-aware filtering to prevent halos
- [ ] Implement content-based strength adjustment
- [ ] Test on various image types (portraits, landscapes, architecture)

### Task 3.3: Dark Scene Enhancement
**Dependencies**: Task 3.1
**Effort**: 3 hours

- [ ] Implement dark region detection
- [ ] Implement adaptive histogram equalization
- [ ] Add gamma correction with tone mapping
- [ ] Prevent noise amplification in dark areas
- [ ] Test on low-light sample images

## Phase 4: Pipeline Integration (Day 4-5)

### Task 4.1: Enhanced Pipeline Orchestrator
**Dependencies**: Tasks 1.2, 2.2, 3.1
**Effort**: 8 hours

- [ ] Update `cli/pipeline.py` STAGE_ORDER to include new stages
- [ ] Implement `_run_analysis()` method
- [ ] Implement `_run_colorization()` method
- [ ] Implement `_run_detail_enhancement()` method
- [ ] Update `_should_run_stage()` with auto-skip logic
- [ ] Implement model unloading between stages
- [ ] Update checkpoint system for new stages
- [ ] Test complete pipeline on sample video

**Validation**:
```bash
readysr-enhance enhance test_bw_video.mp4 --preset maximum --keep-frames
# Verify all stages run in correct order
# Check checkpoint.json for stage completion
```

### Task 4.2: Enhanced Deblur/Denoise Modules
**Dependencies**: Task 1.2
**Effort**: 4 hours

- [ ] Update `cli/deblur_module.py` with adaptive strength
- [ ] Update `cli/denoise_module.py` with adaptive strength
- [ ] Add temporal denoising for video (frame correlation)
- [ ] Integrate with analysis results for auto-tuning
- [ ] Test improved adaptive processing

### Task 4.3: CLI Command Extensions
**Dependencies**: Task 4.1
**Effort**: 2 hours

- [ ] Add `--colorize` flag to CLI
- [ ] Add `--detail-enhance` flag to CLI
- [ ] Add `--auto-analyze` flag to CLI
- [ ] Update presets to include new stages
- [ ] Update help text and documentation

**Validation**:
```bash
readysr-enhance enhance --help | grep colorize
readysr-enhance enhance --help | grep detail-enhance
```

## Phase 5: GUI Implementation (Day 5-6)

### Task 5.1: Advanced Pipeline Panel Component
**Dependencies**: Task 4.1
**Effort**: 10 hours

- [ ] Create `ui/components/advanced_pipeline_panel.py`
- [ ] Implement `AdvancedPipelinePanel` class
- [ ] Create `StageControlWidget` for individual stage controls
- [ ] Add enable/disable toggles for each stage
- [ ] Add model selection dropdowns
- [ ] Add strength sliders (0-100%)
- [ ] Add stage order indicator
- [ ] Test widget interactions and layout

### Task 5.2: Preview Panel
**Dependencies**: Task 5.1
**Effort**: 6 hours

- [ ] Create `PreviewPanel` class
- [ ] Implement before/after side-by-side view
- [ ] Add zoom controls (1x-4x)
- [ ] Add pan/drag support for zoomed view
- [ ] Implement live preview updates during processing
- [ ] Add preview refresh button
- [ ] Test preview performance with large images

### Task 5.3: Metrics Display
**Dependencies**: Task 5.1
**Effort**: 4 hours

- [ ] Create `MetricsDisplay` class
- [ ] Implement PSNR calculation and display
- [ ] Implement SSIM calculation and display
- [ ] Implement BRISQUE display (if available)
- [ ] Add before/after comparison arrows
- [ ] Add metric improvement highlighting (green for improvement)
- [ ] Test metric calculations accuracy

### Task 5.4: Preset Manager
**Dependencies**: Task 5.1
**Effort**: 4 hours

- [ ] Create `PresetManager` class
- [ ] Implement save preset functionality
- [ ] Implement load preset functionality
- [ ] Implement delete preset functionality
- [ ] Add preset import/export (JSON)
- [ ] Create default presets (Quick, Balanced, Quality, Maximum, B&W Restoration)
- [ ] Test preset persistence across sessions

### Task 5.5: Batch Queue
**Dependencies**: Task 5.1
**Effort**: 6 hours

- [ ] Create `BatchQueue` class
- [ ] Implement drag-and-drop file addition
- [ ] Add file list with thumbnails
- [ ] Add per-file status tracking
- [ ] Implement queue reordering
- [ ] Add remove/clear queue functions
- [ ] Implement batch processing loop
- [ ] Test batch processing with multiple files

### Task 5.6: Main App Integration
**Dependencies**: Tasks 5.1-5.5
**Effort**: 4 hours

- [ ] Update `app.py` to include Advanced Pipeline Panel
- [ ] Add "Simple/Advanced" mode toggle
- [ ] Update `ProcessingControlPanel` to switch between modes
- [ ] Connect panel callbacks to processors
- [ ] Test mode switching
- [ ] Test integration with existing GUI components

**Validation**:
```bash
python app.py
# Test:
# 1. Switch to Advanced mode
# 2. Enable colorization, detail enhancement
# 3. Adjust strength sliders
# 4. Process test image
# 5. Verify preview and metrics update
```

## Phase 6: Testing & Polish (Day 6-7)

### Task 6.1: Unit Tests
**Dependencies**: All previous tasks
**Effort**: 8 hours

- [ ] Write unit tests for `VideoAnalyzer` (analysis_module.py)
- [ ] Write unit tests for `ColorizationProcessor`
- [ ] Write unit tests for `DetailEnhancer`
- [ ] Write unit tests for enhanced pipeline logic
- [ ] Write unit tests for GUI components (widget interactions)
- [ ] Achieve >80% code coverage for new modules
- [ ] Set up CI/CD test automation

**Validation**:
```bash
pytest tests/ -v --cov=ui --cov=processing_colorization
```

### Task 6.2: Integration Tests
**Dependencies**: Task 6.1
**Effort**: 6 hours

- [ ] Test complete pipeline on diverse content (B&W, color, noisy, blurry)
- [ ] Test checkpoint/resume functionality with new stages
- [ ] Test memory management (model unloading)
- [ ] Test tile-based processing for large images (8K+)
- [ ] Test batch processing with mixed content types
- [ ] Test GUI preset saving/loading
- [ ] Test error handling and graceful degradation

### Task 6.3: Performance Optimization
**Dependencies**: Task 6.2
**Effort**: 6 hours

- [ ] Profile each pipeline stage for bottlenecks
- [ ] Optimize tile size for different GPUs
- [ ] Optimize temporal smoothing window size
- [ ] Add parallel processing where possible
- [ ] Benchmark vs Topaz Video AI (if available)
- [ ] Document performance on different hardware

### Task 6.4: Documentation
**Dependencies**: All previous tasks
**Effort**: 4 hours

- [ ] Update CLAUDE.md with new features
- [ ] Add colorization section to README
- [ ] Add detail enhancement section to README
- [ ] Update CLI usage examples
- [ ] Add GUI advanced mode screenshots
- [ ] Create tutorial video (optional)
- [ ] Update troubleshooting guide

### Task 6.5: User Testing
**Dependencies**: Task 6.4
**Effort**: 4 hours

- [ ] Recruit 3-5 beta testers
- [ ] Collect feedback on GUI usability
- [ ] Collect feedback on output quality
- [ ] Identify common user errors
- [ ] Fix critical UX issues
- [ ] Iterate based on feedback

## Optional Tasks (Future Enhancements)

### Task 7.1: Video Frame Interpolation
**Effort**: 8 hours

- [ ] Research RIFE or other interpolation models
- [ ] Integrate frame interpolation model
- [ ] Add slow-motion option to CLI/GUI
- [ ] Test temporal smoothness

### Task 7.2: Audio Enhancement
**Effort**: 6 hours

- [ ] Research audio denoising models
- [ ] Integrate audio enhancement in video pipeline
- [ ] Add audio quality preview

### Task 7.3: Cloud Sync (Optional)
**Effort**: 10 hours

- [ ] Design cloud storage integration
- [ ] Implement preset sync
- [ ] Implement result sharing
- [ ] Add privacy controls

## Task Dependencies Graph

```
Phase 1 (Foundation)
├── 1.1 Model Manager ────────────┐
├── 1.2 Analysis Module ──────────┤
└── 1.3 Configuration ────────────┤
                                  │
Phase 2 (Colorization)            │
├── 2.1 DDColor ──────────────────┤
├── 2.2 Video Colorization ───────┤
└── 2.3 DeOldify (optional) ──────┤
                                  │
Phase 3 (Detail)                  │
├── 3.1 HAT Model ────────────────┤
├── 3.2 Adaptive Sharpening ──────┤
└── 3.3 Dark Scene ───────────────┤
                                  │
Phase 4 (Pipeline)                │
├── 4.1 Pipeline Orchestrator ────┼── Depends on all above
├── 4.2 Enhanced Deblur/Denoise ──┤
└── 4.3 CLI Extensions ───────────┤
                                  │
Phase 5 (GUI)                     │
├── 5.1 Advanced Panel ───────────┼── Depends on Phase 4
├── 5.2 Preview ──────────────────┤
├── 5.3 Metrics ──────────────────┤
├── 5.4 Presets ──────────────────┤
├── 5.5 Batch Queue ──────────────┤
└── 5.6 App Integration ──────────┤
                                  │
Phase 6 (Testing & Polish)        │
├── 6.1 Unit Tests ───────────────┼── Depends on all above
├── 6.2 Integration Tests ────────┤
├── 6.3 Performance ──────────────┤
├── 6.4 Documentation ────────────┤
└── 6.5 User Testing ─────────────┘
```

## Parallelization Opportunities

Tasks that can be done in parallel:

1. **Phase 1**: All tasks can run in parallel (independent)
2. **Phase 2 & 3**: Can run in parallel after Phase 1 completes
3. **Phase 5**: Tasks 5.1-5.5 can run in parallel (5.6 waits for all)

## Success Criteria

### Functional Requirements
- [ ] All 8 pipeline stages execute successfully
- [ ] Colorization works on B&W content
- [ ] Detail enhancement improves perceived quality
- [ ] GUI advanced mode provides granular control
- [ ] Presets work for common use cases
- [ ] Batch processing handles 10+ files
- [ ] Error recovery works (checkpoint/resume)

### Quality Requirements
- [ ] PSNR improvement >5 dB on test set
- [ ] SSIM improvement >0.15 on test set
- [ ] No color flicker in video output
- [ ] No visible tile boundaries in large images
- [ ] Faces remain recognizable after restoration

### Performance Requirements
- [ ] 1080p video processes at >0.5 fps (GPU)
- [ ] 4K image processes in <30 seconds (GPU)
- [ ] Memory usage <8GB (with model unloading)
- [ ] GUI remains responsive during processing

### Usability Requirements
- [ ] Beginners can use Simple mode successfully
- [ ] Advanced users can access all controls
- [ ] Preview updates within 2 seconds
- [ ] Batch processing doesn't block UI
- [ ] Error messages are clear and actionable

## Risk Mitigation

### Risk: DDColor Integration Difficulty
**Mitigation**: Start with extensive research, create proof-of-concept, consider wrapper approach

### Risk: Performance Too Slow
**Mitigation**: Profile early, optimize hot paths, add parallel processing, offer quality/speed tradeoffs

### Risk: Memory Exhaustion
**Mitigation**: Implement strict model unloading, reduce tile sizes dynamically, add memory monitoring

### Risk: Temporal Flicker in Video
**Mitigation**: Test temporal smoothing parameters, use DeOldify fallback, add manual smoothing controls

### Risk: GUI Complexity Overwhelming Users
**Mitigation**: Default to Simple mode, add tooltips, create tutorial, test with real users

## Rollback Plan

If implementation fails or has critical issues:

1. **Revert GUI Changes**: Remove Advanced Pipeline Panel, keep Simple mode only
2. **Disable New Stages**: Set colorization and detail enhancement to `enabled: false` by default
3. **Keep Core Pipeline**: Existing deblur, denoise, face restore, upscale still work
4. **Partial Rollback**: Can disable individual stages while keeping others

## Post-Implementation

After successful deployment:

1. **Monitor Usage**: Track which stages are most used
2. **Collect Metrics**: Gather quality improvement statistics
3. **User Feedback**: Solicit reviews and feature requests
4. **Bug Fixes**: Address issues based on real-world usage
5. **Optimization**: Fine-tune based on performance data
6. **Next Features**: Plan frame interpolation, audio enhancement, etc.
