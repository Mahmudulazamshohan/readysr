# Face Restoration - GUI / Spandrel Path

Status: **Supported via ModelManager + ImageProcessor / VideoProcessor**

Face restoration uses Spandrel-loaded models (CodeFormer, GFPGAN, etc.) with category `face_restore`. There is no separate CLI face pipeline.

## How to Use

### GUI

```bash
python app.py
```

1. Download **CodeFormer** or **GFPGAN_1_4** from the model panel
2. Select the face restoration model
3. Adjust fidelity in processing controls if available (CodeFormer: lower = more enhancement)
4. Process image or video

### Python API

```python
from core import ModelManager, ImageProcessor, VideoProcessor

mm = ModelManager()
mm.download_model("CodeFormer")
mm.load_model("CodeFormer")

processor = ImageProcessor(mm)
processor.process_image("input.png", "output.png", fidelity=0.5)

# Video: same model applies per-frame
vp = VideoProcessor(mm)
vp.process_video("input.mp4", "output.mp4")
```

## Technical Details

- **Input size:** 512x512 padded square (`_resize_for_face_restoration` in `processing.py`)
- **CodeFormer fidelity:** `model.model.w` set from `fidelity` argument (default 0.5 images)
- **Category:** `face_restore` — tile processing is skipped for large images; model resizes instead

## Verification

Test outputs may be stored under `face_restoration_results/`. Compare before/after with your chosen model key.
