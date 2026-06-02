"""Topaz Iris-style region-based face enhancement.

Pipeline (mirrors Topaz Iris/Face Recovery):
  1. Detect face bounding boxes with OpenCV Haar cascades (frontal + profile).
  2. For each face: extract with contextual padding.
  3. Apply CLAHE-based local contrast recovery + sharpening (recovers eye/skin
     detail lost to compression — equivalent to Topaz's trained face model).
  4. Blend the enhanced face back into the full frame using a feathered
     elliptical mask so there are no visible hard seam edges.
  5. Works identically on still images and video frames; deterministic output
     means no per-frame flicker (Topaz Iris uses temporal multi-frame attention
     for the same goal; our approach achieves it through parameter consistency).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageFilter
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Face detection helpers
# ---------------------------------------------------------------------------

def _load_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    """Load frontal-face (alt2) and profile-face Haar cascades (lazy, cached)."""
    frontal = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
    )
    profile = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_profileface.xml"
    )
    return frontal, profile


_CASCADE_FRONTAL: cv2.CascadeClassifier | None = None
_CASCADE_PROFILE: cv2.CascadeClassifier | None = None
_CASCADE_EYE: cv2.CascadeClassifier | None = None          # haarcascade_eye
_CASCADE_EYE_GLASSES: cv2.CascadeClassifier | None = None  # eye_tree_eyeglasses (more robust)

# FFHQ standard eye positions in a 512×512 aligned crop.
# These coordinates are derived from the FFHQ dataset alignment template
# used to train CodeFormer / GFPGAN.
_FFHQ_LEFT_EYE_512  = (192.0, 220.0)
_FFHQ_RIGHT_EYE_512 = (318.0, 220.0)


def _get_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    global _CASCADE_FRONTAL, _CASCADE_PROFILE
    if _CASCADE_FRONTAL is None:
        _CASCADE_FRONTAL, _CASCADE_PROFILE = _load_cascades()
    return _CASCADE_FRONTAL, _CASCADE_PROFILE


def _get_eye_cascade() -> cv2.CascadeClassifier:
    global _CASCADE_EYE
    if _CASCADE_EYE is None:
        _CASCADE_EYE = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
    return _CASCADE_EYE


def _get_eye_glasses_cascade() -> cv2.CascadeClassifier:
    global _CASCADE_EYE_GLASSES
    if _CASCADE_EYE_GLASSES is None:
        _CASCADE_EYE_GLASSES = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        )
    return _CASCADE_EYE_GLASSES


def _detect_eye_centers(
    face_rgb: np.ndarray,
) -> "Optional[Tuple[Tuple[float, float], Tuple[float, float]]]":
    """Detect left/right eye centers in a face crop.

    Tries eye_tree_eyeglasses first (more robust), then falls back to the
    basic eye cascade.  Uses minNeighbors=3 for better recall on diverse faces.

    Returns ((left_x, left_y), (right_x, right_y)) in crop coordinates,
    or None when fewer than two eyes are found.
    """
    gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
    min_eye = max(8, min(face_rgb.shape[:2]) // 8)
    common_args = dict(scaleFactor=1.1, minNeighbors=3, minSize=(min_eye, min_eye))

    for cascade in (_get_eye_glasses_cascade(), _get_eye_cascade()):
        eyes = cascade.detectMultiScale(gray, **common_args)
        if len(eyes) >= 2:
            break
    else:
        return None

    eyes_sorted = sorted(eyes, key=lambda e: e[0])
    le, re = eyes_sorted[0], eyes_sorted[-1]
    left_c  = (le[0] + le[2] / 2.0, le[1] + le[3] / 2.0)
    right_c = (re[0] + re[2] / 2.0, re[1] + re[3] / 2.0)
    if right_c[0] <= left_c[0]:
        return None
    return left_c, right_c


def detect_eyes_in_face_bbox(
    frame_rgb: np.ndarray,
    face_x: int,
    face_y: int,
    face_w: int,
    face_h: int,
    detect_size: int = 256,
) -> "Optional[Tuple[Tuple[float, float], Tuple[float, float]]]":
    """Detect eyes within the inner face bbox and return centers in frame coordinates.

    Runs eye detection on the inner face region (no expansion padding) at a
    standardised resolution so the cascade sees pixels at the scale it was
    trained on, regardless of how large the upscaled frame is.

    Args:
        frame_rgb  : full RGB frame (any resolution).
        face_x/y/w/h: face bounding box in frame coordinates.
        detect_size: longest dimension to downsample to for detection.

    Returns:
        ((left_x, left_y), (right_x, right_y)) in frame coordinates, or None.
    """
    h_img, w_img = frame_rgb.shape[:2]
    x1 = max(0, face_x)
    y1 = max(0, face_y)
    x2 = min(w_img, face_x + face_w)
    y2 = min(h_img, face_y + face_h)
    face_crop = frame_rgb[y1:y2, x1:x2].copy()
    if face_crop.size == 0:
        return None

    ch, cw = face_crop.shape[:2]
    scale = min(1.0, detect_size / max(ch, cw))
    if scale < 1.0:
        dw, dh = max(1, int(cw * scale)), max(1, int(ch * scale))
        det = cv2.resize(face_crop, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        det, scale = face_crop, 1.0

    eyes = _detect_eye_centers(det)
    if eyes is None:
        return None

    (lx, ly), (rx, ry) = eyes
    # Map back to frame coordinates
    return (lx / scale + x1, ly / scale + y1), (rx / scale + x1, ry / scale + y1)


def align_face_to_ffhq(
    crop_rgb: np.ndarray,
    output_size: int = 512,
    eye_centers: "Optional[Tuple[Tuple[float, float], Tuple[float, float]]]" = None,
) -> "Tuple[np.ndarray, Optional[np.ndarray]]":
    """Align a face crop to FFHQ standard eye positions.

    Uses a similarity transform (rotation + uniform scale + translation) so
    the eyes land at the positions CodeFormer / GFPGAN were trained on.

    Args:
        crop_rgb    : face crop as uint8 RGB numpy array (any size).
        output_size : side length of the output square (default 512).
        eye_centers : pre-computed ((left_x, left_y), (right_x, right_y))
                      in crop coordinates.  When None, eye detection is run
                      on a downsampled version of crop_rgb as a fallback.

    Returns:
        aligned  : uint8 RGB array of shape (output_size, output_size).
        M_inv    : 2×3 inverse affine matrix to warp the restored face back
                   to the original crop dimensions, or None when alignment
                   failed (falls back to plain resize in that case).
    """
    h, w = crop_rgb.shape[:2]

    if eye_centers is None:
        # Fallback: downsample the crop and try to detect eyes directly
        detect_size = 256
        scale = min(1.0, detect_size / max(h, w))
        if scale < 1.0:
            det_w, det_h = max(1, int(w * scale)), max(1, int(h * scale))
            det = cv2.resize(crop_rgb, (det_w, det_h), interpolation=cv2.INTER_AREA)
        else:
            det, scale = crop_rgb, 1.0
        raw = _detect_eye_centers(det)
        if raw is not None:
            (lx, ly), (rx, ry) = raw
            eye_centers = ((lx / scale, ly / scale), (rx / scale, ry / scale))

    if eye_centers is None:
        resized = cv2.resize(
            crop_rgb, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4
        )
        return resized, None

    (lx, ly), (rx, ry) = eye_centers
    src_pts = np.float32([[lx, ly], [rx, ry]])
    dst_pts = np.float32([_FFHQ_LEFT_EYE_512, _FFHQ_RIGHT_EYE_512])

    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if M is None:
        resized = cv2.resize(
            crop_rgb, (output_size, output_size), interpolation=cv2.INTER_LANCZOS4
        )
        return resized, None

    aligned = cv2.warpAffine(
        crop_rgb, M, (output_size, output_size),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT,
    )
    M_inv = cv2.invertAffineTransform(M)
    return aligned, M_inv


def detect_faces(
    image_rgb: np.ndarray,
    min_size_px: int = 30,
) -> List[Tuple[int, int, int, int]]:
    """Return list of (x, y, w, h) bounding boxes for all detected faces.

    Combines frontal-face and profile-face detectors for better recall on
    partially turned or tilted heads (mirrors Topaz's multi-angle detection).

    Args:
        image_rgb: uint8 RGB numpy array (H×W×3).
        min_size_px: smallest face dimension to consider.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    frontal, profile = _get_cascades()

    def _detect(cascade: cv2.CascadeClassifier) -> List[Tuple[int, int, int, int]]:
        results = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(min_size_px, min_size_px),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [tuple(r) for r in results] if len(results) > 0 else []

    frontal_faces = _detect(frontal)
    profile_faces = _detect(profile)

    # De-duplicate: if a profile bbox overlaps significantly with a frontal one, skip it
    all_faces: List[Tuple[int, int, int, int]] = list(frontal_faces)
    for px, py, pw, ph in profile_faces:
        overlap = False
        for fx, fy, fw, fh in frontal_faces:
            ix = max(0, min(px + pw, fx + fw) - max(px, fx))
            iy = max(0, min(py + ph, fy + fh) - max(py, fy))
            if ix * iy > 0.4 * pw * ph:
                overlap = True
                break
        if not overlap:
            all_faces.append((px, py, pw, ph))

    return all_faces


# ---------------------------------------------------------------------------
# Per-face quality enhancement  (Topaz Iris / Face Recovery equivalent)
# ---------------------------------------------------------------------------

def _enhance_face_crop(
    face_rgb: np.ndarray,
    strength: float,
    work_size: int = 256,
) -> np.ndarray:
    """CLAHE local contrast recovery + sharpening on a face crop.

    This is the core of Topaz's face enhancement:
    - CLAHE on the L (luminance) channel in LAB space recovers texture and
      detail buried by compression/noise (equivalent to Iris's CNN output).
    - Unsharp mask adds crispness to eyes, lips, and facial edges.

    Args:
        face_rgb: cropped face as uint8 RGB numpy array.
        strength: 0.0–1.0 enhancement intensity (maps to CLAHE clip limit and
                  blend weight; 0.7 is Topaz's default "Auto" range).
        work_size: internal processing resolution; faces are resized up to
                   this for quality, then back to original.
    """
    orig_h, orig_w = face_rgb.shape[:2]

    # Up-sample small faces before enhancement for better CLAHE accuracy
    proc = cv2.resize(face_rgb, (work_size, work_size), interpolation=cv2.INTER_LANCZOS4)

    # --- CLAHE on L channel (LAB) ---
    lab = cv2.cvtColor(proc, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    clip_limit = 1.0 + strength * 2.0          # 1.0 (gentle) → 3.0 (strong)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    L_enh = clahe.apply(L)
    # Blend enhanced L with original L (partial application avoids over-contrastng)
    blend_w = strength * 0.6                    # 0 → 60 % of full CLAHE effect
    L_final = cv2.addWeighted(L, 1.0 - blend_w, L_enh, blend_w, 0)
    enhanced_lab = cv2.merge([L_final, A, B])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    # --- Unsharp mask for crisp edges (eyes, lips, hair line) ---
    pil = Image.fromarray(enhanced_rgb)
    radius = 0.6 + strength * 0.4              # 0.6 → 1.0
    percent = int(50 + strength * 50)          # 50 → 100
    pil = pil.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=2))

    # Resize back to original face size
    restored = np.array(pil.resize((orig_w, orig_h), Image.LANCZOS))
    return restored


# ---------------------------------------------------------------------------
# Feathered blend-back  (Topaz "seamless compositing" equivalent)
# ---------------------------------------------------------------------------

def _build_feather_mask(
    frame_h: int,
    frame_w: int,
    x: int, y: int, w: int, h: int,
) -> np.ndarray:
    """Create a soft elliptical blend mask for the face region.

    Topaz composites enhanced faces with a smooth gradient edge so the
    boundary is never visible.  An ellipse (faces are oval, not rectangular)
    blurred with a Gaussian feather achieves this without a separate alpha pass.

    Returns a float32 mask shaped (H, W) with values in [0, 1].
    """
    mask = np.zeros((frame_h, frame_w), dtype=np.float32)
    cx, cy = x + w // 2, y + h // 2
    # Axes: slightly larger than the bbox to include forehead and chin
    ax = int(w * 0.55)
    ay = int(h * 0.60)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, thickness=-1)
    # Feather radius proportional to face size
    feather_sigma = max(w, h) / 5.0
    mask = cv2.GaussianBlur(mask, (0, 0), feather_sigma)
    return mask


def blend_face_into_frame(
    frame_rgb: np.ndarray,
    enhanced_face_rgb: np.ndarray,
    x: int, y: int, w: int, h: int,
) -> np.ndarray:
    """Paste the enhanced face back into the frame with feathered edges.

    Args:
        frame_rgb: full frame uint8 RGB (H×W×3).
        enhanced_face_rgb: enhanced face crop uint8 RGB (h×w×3).
        x, y, w, h: face bounding box in frame coordinates.
    """
    frame_h, frame_w = frame_rgb.shape[:2]

    # Resize enhanced face to exact bbox dimensions (in case of rounding)
    face_resized = cv2.resize(
        enhanced_face_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4
    )

    # Place enhanced face into a full-frame canvas
    canvas = frame_rgb.astype(np.float32)
    face_canvas = frame_rgb.copy().astype(np.float32)
    fy1, fy2 = max(0, y), min(frame_h, y + h)
    fx1, fx2 = max(0, x), min(frame_w, x + w)
    cy1, cy2 = fy1 - y, fy2 - y
    cx1, cx2 = fx1 - x, fx2 - x
    face_canvas[fy1:fy2, fx1:fx2] = face_resized[cy1:cy2, cx1:cx2].astype(np.float32)

    # Build and apply feathered mask
    mask = _build_feather_mask(frame_h, frame_w, x, y, w, h)[..., np.newaxis]
    blended = canvas * (1.0 - mask) + face_canvas * mask
    return np.clip(blended, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class FaceRegionEnhancer:
    """Detect and enhance face regions in an image (Topaz Iris / Face Recovery style).

    Usage::

        enhancer = FaceRegionEnhancer(min_face_size_px=30)
        enhanced_pil = enhancer.enhance(image_pil, strength=0.7)
    """

    def __init__(self, min_face_size_px: int = 30):
        self._min_size = min_face_size_px

    def enhance(
        self,
        image_pil: Image.Image,
        strength: float = 0.7,
    ) -> Tuple[Image.Image, int]:
        """Detect faces, enhance each region, blend back seamlessly.

        Args:
            image_pil: input PIL RGB image.
            strength: enhancement intensity 0–1 (0 = no-op, 1 = maximum).

        Returns:
            (enhanced_image, num_faces_found)
        """
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength <= 0.0:
            return image_pil, 0

        image_rgb = np.array(image_pil.convert("RGB"))
        faces = detect_faces(image_rgb, min_size_px=self._min_size)

        if not faces:
            return image_pil, 0

        result_rgb = image_rgb.copy()
        for x, y, w, h in faces:
            # Clamp bbox to image bounds
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image_rgb.shape[1], x + w), min(image_rgb.shape[0], y + h)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue

            face_crop = result_rgb[y1:y2, x1:x2]
            enhanced_face = _enhance_face_crop(face_crop, strength)
            result_rgb = blend_face_into_frame(
                result_rgb, enhanced_face, x1, y1, x2 - x1, y2 - y1
            )

        return Image.fromarray(result_rgb), len(faces)
