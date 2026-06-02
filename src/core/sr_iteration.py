"""Helpers for multi-pass super-resolution (resolution then quality-only passes)."""

from __future__ import annotations

from typing import Tuple

from PIL import Image, ImageFilter


def get_model_scale(model_info: dict) -> int:
    """Effective upscale factor for the loaded model (minimum 1)."""
    raw = model_info.get("scale", 4)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 4


def prepare_sr_input(
    image: Image.Image,
    model_info: dict,
    *,
    quality_only: bool,
    upscale_factor: int = 0,
) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
    """
    Prepare an image for the SR network.

    Args:
        image: source PIL image
        model_info: dict from ModelManager (scale, category, architecture)
        quality_only: when True, downscale input so model output matches current size
        upscale_factor: when > 0 and not quality_only, force the output to be exactly
            this multiple of the *original* image size regardless of the model's native
            scale (e.g. 2 → always produce a 2x output even with a 4x model).  0 means
            use the model's native scale unchanged.

    Returns:
        image_for_model: tensor source image (possibly pre-resized)
        model_input_size: spatial size fed to the model (for post-process math)
        target_output_size: final width/height after this pass
    """
    orig_size = image.size
    scale = get_model_scale(model_info)
    category = model_info.get("category", "").lower()
    architecture = model_info.get("architecture", "").lower()

    is_face = category == "face_restore" or "codeformer" in architecture or "gfpgan" in architecture

    if quality_only:
        if is_face or scale <= 1:
            return image, image.size, orig_size

        down_w = max(1, orig_size[0] // scale)
        down_h = max(1, orig_size[1] // scale)
        working = image.resize((down_w, down_h), Image.LANCZOS)
        return working, working.size, orig_size

    if is_face:
        return image, orig_size, orig_size

    if upscale_factor > 0:
        # Desired output = upscale_factor × original; pre-resize input so the model's
        # native scale produces exactly that.  When upscale_factor == scale no resize
        # is needed.
        target_output_size = (orig_size[0] * upscale_factor, orig_size[1] * upscale_factor)
        if upscale_factor != scale:
            pre_w = max(1, orig_size[0] * upscale_factor // scale)
            pre_h = max(1, orig_size[1] * upscale_factor // scale)
            working = image.resize((pre_w, pre_h), Image.LANCZOS)
            return working, working.size, target_output_size
        return image, orig_size, target_output_size

    target_output_size = (orig_size[0] * scale, orig_size[1] * scale)
    return image, orig_size, target_output_size


def enhance_upscale_details(image: Image.Image) -> Image.Image:
    """Apply tuned unsharp masking to an upscaled image.

    Parameters chosen from official RealESRGAN post-processing guidance:
    - radius=0.8  — tight blur radius avoids halo fringing around hard edges
    - percent=80  — assertive enough to recover detail lost in the resize step
    - threshold=3 — catches more edge detail than a higher threshold would skip

    Intended for the first-pass 2x upscale only; quality-only passes run on the
    already-sharpened image so they do not need this step.
    """
    return image.filter(ImageFilter.UnsharpMask(radius=0.8, percent=80, threshold=3))


def finalize_sr_output(
    enhanced_image: Image.Image,
    model_input_size: Tuple[int, int],
    target_output_size: Tuple[int, int],
    model_info: dict,
) -> Image.Image:
    """Crop/resize network output to the expected dimensions for this pass."""
    category = model_info.get("category", "").lower()
    architecture = model_info.get("architecture", "").lower()
    scale = get_model_scale(model_info)

    is_face = category == "face_restore" or "codeformer" in architecture or "gfpgan" in architecture

    if is_face:
        if enhanced_image.size != target_output_size:
            enhanced_image = enhanced_image.resize(target_output_size, Image.LANCZOS)
        return enhanced_image

    expected = (model_input_size[0] * scale, model_input_size[1] * scale)

    if enhanced_image.size != expected:
        crop_w = min(enhanced_image.size[0], expected[0])
        crop_h = min(enhanced_image.size[1], expected[1])
        enhanced_image = enhanced_image.crop((0, 0, crop_w, crop_h))
        if enhanced_image.size != expected:
            enhanced_image = enhanced_image.resize(expected, Image.LANCZOS)

    if enhanced_image.size != target_output_size:
        enhanced_image = enhanced_image.resize(target_output_size, Image.LANCZOS)

    return enhanced_image
