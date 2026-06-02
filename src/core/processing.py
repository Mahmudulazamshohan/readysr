import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
import os
import subprocess
import tempfile
from collections import deque
from typing import Optional, Callable, Deque, Tuple, Union
from PIL import Image as PILImage

PreviewCallback = Callable[[Union[PILImage.Image, np.ndarray]], None]
from core.model_manager import ModelManager
from core.sr_iteration import enhance_upscale_details, finalize_sr_output, prepare_sr_input
from core.topaz_detail import topaz_detail_enhance
from utils.device_utils import (
    handle_mps_fallback,
    is_mps_error,
    cleanup_gpu_memory,
    calculate_safe_tile_size,
    is_memory_error,
)
from config import get_config
from utils.face_utils import (
    FaceRegionEnhancer,
    detect_faces,
    blend_face_into_frame,
    align_face_to_ffhq,
    detect_eyes_in_face_bbox,
)
from utils.file_utils import build_output_path, ensure_directory_exists


def _run_model_on_image(model, image: Image.Image) -> Image.Image:
    """Run any loaded Spandrel model on a PIL image; MPS-safe. Returns PIL RGB."""
    device = next(model.model.parameters()).device
    image_np = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        try:
            out = model(tensor)
        except Exception as e:
            if is_mps_error(e):
                out, model = handle_mps_fallback(model, tensor, device)
            else:
                raise
    out_np = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((out_np * 255).clip(0, 255).astype(np.uint8))


def _apply_denoise(model, image: Image.Image) -> Image.Image:
    """Run a denoise model on a full image at original resolution.

    Pads to even dimensions (required by some denoise architectures),
    runs inference, then crops back to the original size.
    """
    orig_w, orig_h = image.size
    pw = (2 - orig_w % 2) % 2
    ph = (2 - orig_h % 2) % 2
    if pw or ph:
        padded = Image.new("RGB", (orig_w + pw, orig_h + ph))
        padded.paste(image, (0, 0))
        working = padded
    else:
        working = image
    try:
        result = _run_model_on_image(model, working)
    except Exception as e:
        print(f"Denoise stage failed, skipping: {e}")
        return image
    if pw or ph:
        result = result.crop((0, 0, orig_w, orig_h))
    return result


def _make_side_by_side(
    left: Image.Image,
    right: Image.Image,
    max_height: int = 1080,
) -> Image.Image:
    """Comparison image: left=original/previous, right=current iteration output.

    Both halves are scaled to the same display height; a 4-pixel white divider
    separates them so the boundary is always visible regardless of content.
    """
    disp_h = min(left.size[1], right.size[1], max_height)

    def _scale_h(img: Image.Image, h: int) -> Image.Image:
        w = max(1, round(img.size[0] * h / img.size[1]))
        return img.resize((w, h), Image.LANCZOS)

    l = _scale_h(left, disp_h)
    r = _scale_h(right, disp_h)
    divider = 4
    out = Image.new("RGB", (l.size[0] + divider + r.size[0], disp_h), (255, 255, 255))
    out.paste(l, (0, 0))
    out.paste(r, (l.size[0] + divider, 0))
    return out


def _apply_deep_face_restore(
    image: Image.Image,
    model,
    face_model_info: dict,
    min_size_px: int = 30,
    fidelity: float = 0.5,
) -> Image.Image:
    """Detect faces, run deep face model per crop, blend back with feathered mask.

    Each detected face is:
      1. Expanded by 40% for forehead/chin context.
      2. Resized to 512×512 (standard input for CodeFormer/GFPGAN).
      3. Enhanced by the face model.
      4. Resized back and composited with a feathered elliptical mask.
    Falls back gracefully if no faces are detected or inference fails.
    """
    arch = face_model_info.get("architecture", "").lower()
    if "codeformer" in arch:
        try:
            model.model.w = float(fidelity)
        except Exception:
            pass

    image_rgb = np.array(image.convert("RGB"))
    h_img, w_img = image_rgb.shape[:2]
    faces = detect_faces(image_rgb, min_size_px=min_size_px)
    if not faces:
        return image

    result = image_rgb.copy()
    face_size = 512

    for x, y, w, h in faces:
        expand = int(max(w, h) * 0.4)
        x1 = max(0, x - expand)
        y1 = max(0, y - expand)
        x2 = min(w_img, x + w + expand)
        y2 = min(h_img, y + h + expand)
        cw, ch = x2 - x1, y2 - y1
        if cw < 4 or ch < 4:
            continue
        try:
            # Detect eyes on the inner face bbox (clean face region, no background
            # padding) so the cascade sees the face at a controlled scale.
            # The returned centers are in frame coordinates → translate to crop coords.
            eye_frame = detect_eyes_in_face_bbox(result, x, y, w, h)
            eye_crop = None
            if eye_frame is not None:
                (lex, ley), (rex, rey) = eye_frame
                eye_crop = ((lex - x1, ley - y1), (rex - x1, rey - y1))

            crop_arr = result[y1:y2, x1:x2].copy()

            # Align to FFHQ eye positions so CodeFormer's codebook lookup is correct.
            # Falls back to plain resize when eyes cannot be detected.
            aligned_arr, M_inv = align_face_to_ffhq(crop_arr, face_size, eye_centers=eye_crop)
            if eye_crop is not None:
                print(f"  Face alignment: eyes at {tuple(round(v,1) for v in eye_crop[0])} / {tuple(round(v,1) for v in eye_crop[1])}")
            else:
                print("  Face alignment: eye detection failed, using plain resize")

            enhanced_arr = np.array(_run_model_on_image(model, Image.fromarray(aligned_arr)))

            if M_inv is not None:
                # Inverse-warp the restored face back to the original crop geometry.
                enhanced_crop = cv2.warpAffine(
                    enhanced_arr, M_inv, (cw, ch),
                    flags=cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_REFLECT,
                )
            else:
                enhanced_crop = np.array(
                    Image.fromarray(enhanced_arr).resize((cw, ch), Image.LANCZOS)
                )

            result = blend_face_into_frame(result, enhanced_crop, x1, y1, cw, ch)
        except Exception as e:
            print(f"Face restore failed for one face, skipping: {e}")
            continue

    print(f"Deep face restore applied to {len(faces)} face(s)")
    return Image.fromarray(result)


class ImageProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self._proc = get_config().processing

    def _run_quality_sr_pass(self, image: Image.Image) -> Image.Image:
        """Inject the quality model's learned texture into the current image.

        Runs the quality model (e.g. RealESRGAN) in quality_only mode to
        produce a texture-rich candidate, then uses a bilateral base/detail
        decomposition to extract only its high-frequency detail layer and add
        that on top of the current image's structure.

        This gives the best of both models:
          - Large-scale structure from the primary SR (UltraSharpV2/DAT)
          - Fine-grained texture from the quality model (RealESRGAN/ESRGAN)

        Returns the original image unchanged if no quality model is loaded or
        if inference fails.
        """
        pipeline = self.model_manager.get_pipeline()
        if pipeline is None or pipeline.quality_model is None:
            return image

        model      = pipeline.quality_model
        model_info = pipeline.quality_model_info or {}
        scale      = max(1, int(model_info.get("scale", 4)))
        arch       = model_info.get("architecture", "quality")

        orig_w, orig_h = image.size
        down_w = max(1, orig_w // scale)
        down_h = max(1, orig_h // scale)

        try:
            # Run quality model on a downscaled input (quality-only pass)
            downscaled  = image.resize((down_w, down_h), Image.LANCZOS)
            quality_out = _run_model_on_image(model, downscaled)
            if quality_out.size != (orig_w, orig_h):
                quality_out = quality_out.resize((orig_w, orig_h), Image.LANCZOS)

            # Detail-layer blend: keep current structure, inject quality texture
            curr_np = np.array(image).astype(np.float32)
            qual_np = np.array(quality_out).astype(np.float32)

            # Bilateral base/detail decomposition for both images
            curr_base = cv2.bilateralFilter(
                curr_np.astype(np.uint8), d=5, sigmaColor=30, sigmaSpace=5
            ).astype(np.float32)
            qual_base = cv2.bilateralFilter(
                qual_np.astype(np.uint8), d=5, sigmaColor=30, sigmaSpace=5
            ).astype(np.float32)

            curr_detail = curr_np - curr_base
            qual_detail = qual_np - qual_base

            # Inject quality model detail at 60% weight alongside the current detail
            blended = curr_base + curr_detail + 0.6 * qual_detail

            # Preserve per-channel mean so blending doesn't shift brightness
            for c in range(3):
                m_in  = curr_np[..., c].mean()
                m_out = blended[..., c].mean()
                if m_out > 1e-6:
                    blended[..., c] *= m_in / m_out

            result = np.clip(blended, 0, 255).astype(np.uint8)
            print(f"  Quality SR pass: {arch} {scale}x detail inject "
                  f"({down_w}x{down_h} -> {orig_w}x{orig_h})")
            return Image.fromarray(result)
        except Exception as e:
            print(f"  Quality SR pass failed ({e}), skipping")
            return image

    def _apply_topaz_detail(
        self, frame_pil: Image.Image, reference_pil: Optional[Image.Image]
    ) -> Image.Image:
        """Topaz-Proteus-style per-frame detail enhancement (image iter 2+)."""
        strength = float(getattr(self._proc, "topaz_detail_strength", 0.0))
        if strength <= 0.0:
            return frame_pil
        frame_np = np.array(frame_pil.convert("RGB"))
        if reference_pil.size != frame_pil.size:
            reference_pil = reference_pil.resize(frame_pil.size, Image.LANCZOS)
        ref_np = np.array(reference_pil.convert("RGB"))
        enhanced_np = topaz_detail_enhance(
            frame_np,
            ref_np,
            strength=strength,
            microcontrast_clip=float(getattr(self._proc, "topaz_microcontrast_clip", 1.5)),
        )
        return Image.fromarray(enhanced_np)

    def _apply_face_enhance(self, image: Image.Image) -> Image.Image:
        """Face stage: deep model (CodeFormer/GFPGAN) if loaded, else CLAHE fallback."""
        pipeline = self.model_manager.get_pipeline()
        if pipeline is not None and pipeline.face_model is not None:
            return _apply_deep_face_restore(
                image,
                pipeline.face_model,
                pipeline.face_model_info or {},
                min_size_px=int(getattr(self._proc, "face_min_detection_size_px", 30)),
                fidelity=float(getattr(self._proc, "default_fidelity", 0.5)),
            )
        if not getattr(self._proc, "face_enhance_after_sr", False):
            return image
        strength = float(getattr(self._proc, "face_enhance_strength", 0.7))
        min_size = int(getattr(self._proc, "face_min_detection_size_px", 30))
        enhancer = FaceRegionEnhancer(min_face_size_px=min_size)
        enhanced, n_faces = enhancer.enhance(image, strength=strength)
        if n_faces > 0:
            print(f"Face enhancement applied to {n_faces} face(s) (strength={strength:.2f})")
        return enhanced

    def _save_image(self, image: Image.Image, output_path: str) -> None:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            ensure_directory_exists(parent)
        image.save(output_path, quality=self._proc.image_save_quality)
        if not os.path.isfile(output_path):
            raise OSError(f"Failed to write output file: {output_path}")

    @staticmethod
    def _emit_preview(
        preview_callback: Optional[PreviewCallback],
        image: Image.Image,
    ) -> None:
        if preview_callback:
            preview_callback(image)

    def process_image(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
        preview_callback: Optional[PreviewCallback] = None,
        fidelity: Optional[float] = None,
        *,
        quality_only: bool = False,
        num_iterations: int = 1,
        upscale_factor: int = 0,
    ) -> bool:
        """Process a single image (optionally with multiple refinement passes).

        Preview callback always receives a side-by-side PIL image:
        left = original input, right = current iteration output.
        Face restoration only runs on the final iteration so per-iteration
        SR quality refinement stays fast.
        """
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")

        max_iter = getattr(self._proc, "max_iterations", 10)
        num_iterations = max(1, min(max_iter, int(num_iterations)))

        # Load original once for the side-by-side comparison preview
        original_img: Optional[Image.Image] = None
        if preview_callback:
            try:
                original_img = Image.open(input_path).convert("RGB")
            except Exception:
                pass

        def _comparison_preview(current: Image.Image) -> None:
            if preview_callback:
                if original_img is not None:
                    preview_callback(_make_side_by_side(original_img, current))
                else:
                    preview_callback(current)

        if num_iterations == 1:
            return self._process_image_single(
                input_path,
                output_path,
                progress_callback=progress_callback,
                preview_callback=_comparison_preview,
                fidelity=fidelity,
                quality_only=quality_only,
                upscale_factor=upscale_factor,
                apply_face=True,
            )

        parent_dir = os.path.dirname(os.path.abspath(output_path)) or "."
        ensure_directory_exists(parent_dir)
        current_input = input_path
        temp_paths: list[str] = []
        # Load source image once; used as the Topaz HF reference (resized to
        # upscaled dimensions) on every quality iteration.
        try:
            source_image_for_topaz = Image.open(input_path).convert("RGB")
        except Exception:
            source_image_for_topaz = None

        try:
            # ── Iteration 1: full SR upscale via the loaded model ──
            if num_iterations == 1:
                iter1_path = os.path.abspath(output_path)
            else:
                fd, iter1_path = tempfile.mkstemp(
                    suffix=os.path.splitext(input_path)[1] or ".png",
                    prefix="readysr_iter_",
                    dir=parent_dir,
                )
                os.close(fd)
                temp_paths.append(iter1_path)

            def _iter1_progress(p: float):
                if progress_callback:
                    progress_callback(p / num_iterations)

            # For multi-iteration: use the requested upscale_factor for iter1.
            # Default to 2 if unspecified — keeps iter1 at half the model's
            # native scale so quality iterations have head-room to refine.
            iter1_factor = upscale_factor if upscale_factor > 0 else 2
            print(f"Image iteration 1/{num_iterations} ({iter1_factor}x upscale)")
            ok = self._process_image_single(
                input_path,
                iter1_path,
                progress_callback=_iter1_progress if progress_callback else None,
                preview_callback=_comparison_preview,
                fidelity=fidelity,
                quality_only=False,
                upscale_factor=iter1_factor,
                apply_face=(num_iterations == 1),
            )
            if not ok:
                return False
            current_input = iter1_path

            # ── Iterations 2+: quality SR pass → Topaz detail refinement ──
            # If a quality model is loaded (e.g. RealESRGAN) it runs first in
            # quality_only mode (downscale → infer → resize back) to recover
            # texture/structure.  Topaz bilateral amplification follows to lift
            # micro-contrast and add film grain.  Running the quality model in
            # quality_only mode avoids resolution increase and the compounded
            # over-sharpening seen when repeating a full SR pass.
            has_quality_model = (
                self.model_manager.get_pipeline() is not None
                and self.model_manager.get_pipeline().quality_model is not None
            )
            for iteration in range(1, num_iterations):
                is_last = iteration == num_iterations - 1
                if is_last:
                    out_path = os.path.abspath(output_path)
                else:
                    fd, out_path = tempfile.mkstemp(
                        suffix=".png",
                        prefix="readysr_iter_",
                        dir=parent_dir,
                    )
                    os.close(fd)
                    temp_paths.append(out_path)

                stage_label = "QualitySR + Topaz" if has_quality_model else "Topaz detail refine"
                print(
                    f"Image iteration {iteration + 1}/{num_iterations} "
                    f"({stage_label})"
                )

                pil_in = Image.open(current_input).convert("RGB")

                # Stage A: quality SR pass (texture / structure recovery)
                pil_out = self._run_quality_sr_pass(pil_in)

                # Stage B: Topaz bilateral detail amplification
                topaz_ref = None
                if source_image_for_topaz is not None:
                    topaz_ref = source_image_for_topaz.resize(
                        pil_out.size, Image.LANCZOS
                    )
                pil_out = self._apply_topaz_detail(pil_out, topaz_ref)

                if is_last:
                    pil_out = self._apply_face_enhance(pil_out)
                self._save_image(pil_out, out_path)
                _comparison_preview(pil_out)

                if progress_callback:
                    progress_callback((iteration + 1) / num_iterations)

                current_input = out_path

            final_path = os.path.abspath(output_path)
            if not os.path.isfile(final_path):
                print(f"ERROR: output missing after {num_iterations} iteration(s): {final_path}")
                return False
            print(f"Saved final output ({num_iterations} iteration(s)): {final_path}")
            return True
        finally:
            final_path = os.path.abspath(output_path)
            for path in temp_paths:
                if os.path.abspath(path) == final_path:
                    continue
                if os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass

    def _process_image_single(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
        preview_callback: Optional[PreviewCallback] = None,
        fidelity: Optional[float] = None,
        *,
        quality_only: bool = False,
        upscale_factor: int = 0,
        apply_face: bool = True,
        topaz_reference: Optional[Image.Image] = None,
    ) -> bool:
        """Run one super-resolution pass on an image.

        Args:
            quality_only: when True, output keeps the current image size (quality
                refinement without resolution change).
            upscale_factor: when > 0 and not quality_only, force output to this
                multiple of the original size regardless of the model's native scale.
                0 = use the model's native scale.
            apply_face: when False, skip the face-restore stage (used on intermediate
                iterations to keep per-pass cost low; only the final pass applies it).
        """
        if fidelity is None:
            fidelity = self._proc.default_fidelity

        try:
            if progress_callback:
                progress_callback(0.1)

            image = Image.open(input_path).convert("RGB")

            # --- Stage 1: Denoise (at original resolution, before SR) ---
            pipeline = self.model_manager.get_pipeline()
            if pipeline is not None and pipeline.denoise_model is not None:
                print("Applying denoise stage...")
                image = _apply_denoise(pipeline.denoise_model, image)

            model_info = self.model_manager.get_model_info()
            image, model_input_size, target_output_size = prepare_sr_input(
                image, model_info, quality_only=quality_only, upscale_factor=upscale_factor
            )

            if quality_only:
                pass_label = "quality refine"
            elif upscale_factor > 0:
                pass_label = f"{upscale_factor}x upscale"
            else:
                pass_label = "upscale"
            print(
                f"Processing image: {os.path.basename(input_path)} "
                f"({model_input_size[0]}x{model_input_size[1]} -> "
                f"{target_output_size[0]}x{target_output_size[1]}, {pass_label})"
            )
            
            if progress_callback:
                progress_callback(0.3)

            model = self.model_manager.get_model()
            print(f"Using model: {model_info.get('architecture', 'Unknown')} (scale: {model_info.get('scale', '?')}x)")

            if "codeformer" in model_info.get("architecture", "").lower():
                model.model.w = fidelity

            scale = model_info.get("scale", 4)
            width, height = image.size
            
            # Estimate memory requirement
            estimated_memory = (width * height * 3 * 4 * (1 + scale**2)) / (1024**3)  # GB
            
            print(f"Estimated memory requirement: {estimated_memory:.2f} GB")
            
            # Check if we can use tile-based processing (not for face restoration models)
            category = model_info.get('category', '').lower()
            
            # If image is too large, use tile-based processing (except for face restoration)
            threshold = self._proc.tile_memory_threshold_gb
            if estimated_memory > threshold and category != 'face_restore':
                print(f"Large image detected ({width}x{height}). Using tile-based processing...")

                enhanced_image = self.process_large_image_tiled(
                    image,
                    model,
                    model_info,
                    progress_callback,
                    target_output_size=target_output_size,
                    preview_callback=preview_callback,
                )

                if not quality_only and upscale_factor > 0:
                    enhanced_image = enhance_upscale_details(enhanced_image)

                if quality_only:
                    enhanced_image = self._apply_topaz_detail(enhanced_image, topaz_reference)

                if apply_face:
                    enhanced_image = self._apply_face_enhance(enhanced_image)

                self._save_image(enhanced_image, output_path)
                print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
                self._emit_preview(preview_callback, enhanced_image)

                if progress_callback:
                    progress_callback(1.0)

                cleanup_gpu_memory()

                return True
            elif category == 'face_restore' and estimated_memory > threshold:
                face_size = self._proc.face_input_size
                print(
                    f"Large image with face restoration model - "
                    f"will process at {face_size}x{face_size} resolution"
                )
            
            # Preprocess image for model compatibility
            processed_image = self._preprocess_image(image, model_info)
            
            # Convert PIL image to tensor
            image_np = np.array(processed_image).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
            
            # Move to same device as model
            device = next(model.model.parameters()).device
            image_tensor = image_tensor.to(device)
            
            print(f"Input tensor shape: {image_tensor.shape}")
            
            # Process with model - handle MPS compatibility and memory issues
            with torch.inference_mode():
                try:
                    enhanced_tensor = model(image_tensor)
                except Exception as e:
                    if is_memory_error(e):
                        print(f"Memory error detected: {str(e)}")
                        print("Switching to tile-based processing...")
                        
                        # Use tile-based processing for large images
                        enhanced_image = self.process_large_image_tiled(
                            image,
                            model,
                            model_info,
                            progress_callback,
                            target_output_size=target_output_size,
                            preview_callback=preview_callback,
                        )

                        if not quality_only and upscale_factor > 0:
                            enhanced_image = enhance_upscale_details(enhanced_image)

                        if quality_only:
                            enhanced_image = self._apply_topaz_detail(
                                enhanced_image, topaz_reference
                            )

                        if apply_face:
                            enhanced_image = self._apply_face_enhance(enhanced_image)

                        self._save_image(enhanced_image, output_path)
                        print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
                        self._emit_preview(preview_callback, enhanced_image)

                        if progress_callback:
                            progress_callback(1.0)

                        cleanup_gpu_memory()

                        return True

                    elif is_mps_error(e):
                        print(f"MPS backend error detected: {str(e)}")
                        enhanced_tensor, model = handle_mps_fallback(model, image_tensor, device)
                    else:
                        raise
            
            print(f"Output tensor shape: {enhanced_tensor.shape}")
            
            # Convert back to PIL image
            enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
            enhanced_image = Image.fromarray(enhanced_np)
            
            enhanced_image = finalize_sr_output(
                enhanced_image, model_input_size, target_output_size, model_info
            )

            if not quality_only and upscale_factor > 0:
                enhanced_image = enhance_upscale_details(enhanced_image)

            if quality_only:
                enhanced_image = self._apply_topaz_detail(enhanced_image, topaz_reference)

            if apply_face:
                enhanced_image = self._apply_face_enhance(enhanced_image)

            if progress_callback:
                progress_callback(0.8)

            self._save_image(enhanced_image, output_path)
            print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
            self._emit_preview(preview_callback, enhanced_image)
            
            if progress_callback:
                progress_callback(1.0)
            
            # Clean up memory after processing
            cleanup_gpu_memory()
            
            return True
            
        except Exception as e:
            print(f"Error processing image {os.path.basename(input_path)}: {str(e)}")
            print(f"Image size: {image.size if 'image' in locals() else 'unknown'}")
            print(f"Model: {model_info.get('architecture', 'unknown') if 'model_info' in locals() else 'unknown'}")
            return False

    def _preprocess_image(self, image, model_info):
        """Preprocess image for model compatibility"""
        architecture = model_info.get('architecture', '').lower()
        category = model_info.get('category', '').lower()

        if category == 'face_restore' or 'codeformer' in architecture or 'gfpgan' in architecture:
            return self._resize_for_face_restoration(image, self._proc.face_input_size)

        # SwinIR models need dimensions divisible by window size (usually 8)
        if 'swinir' in architecture:
            return self._pad_to_multiple(image, 8)
        
        # HAT models might need specific alignment
        elif 'hat' in architecture:
            return self._pad_to_multiple(image, 8)
        
        # ESRGAN models are usually more flexible
        elif 'esrgan' in architecture or 'rrdb' in architecture:
            return self._pad_to_multiple(image, 4)
        
        # Default: ensure dimensions are even
        else:
            return self._pad_to_multiple(image, 2)
    
    def _pad_to_multiple(self, image, multiple):
        """Pad image to make dimensions divisible by multiple using edge-replication."""
        width, height = image.size

        pad_width = (multiple - (width % multiple)) % multiple
        pad_height = (multiple - (height % multiple)) % multiple

        if pad_width == 0 and pad_height == 0:
            return image

        arr = np.array(image)  # H x W x C
        # np.pad with 'edge' mode replicates border pixels — equivalent to the
        # old pixel-by-pixel loop but ~100x faster via numpy's C implementation.
        padded_arr = np.pad(arr, ((0, pad_height), (0, pad_width), (0, 0)), mode="edge")
        return Image.fromarray(padded_arr)

    def _resize_for_face_restoration(self, image, target_size):
        """Resize image for face restoration models (maintain aspect ratio with padding)"""
        original_size = image.size

        scale = min(target_size / original_size[0], target_size / original_size[1])
        new_width = int(original_size[0] * scale)
        new_height = int(original_size[1] * scale)

        resized = image.resize((new_width, new_height), Image.LANCZOS)

        if new_width != target_size or new_height != target_size:
            square_image = Image.new("RGB", (target_size, target_size), (0, 0, 0))
            offset_x = (target_size - new_width) // 2
            offset_y = (target_size - new_height) // 2
            square_image.paste(resized, (offset_x, offset_y))
            return square_image

        return resized

    def process_large_image_tiled(
        self,
        image,
        model,
        model_info,
        progress_callback=None,
        target_output_size: Optional[Tuple[int, int]] = None,
        preview_callback: Optional[PreviewCallback] = None,
    ):
        """Process large images using tile-based approach to avoid memory issues.

        Each tile is expanded by ``tile_pad`` pixels on every edge before inference
        so the model has context at tile boundaries; the padding is cropped out of
        the enhanced tile before pasting.  This eliminates visible seam artifacts
        (official RealESRGAN recommendation).
        """
        width, height = image.size
        scale = model_info.get("scale", 4)
        if target_output_size is None:
            target_output_size = (width * scale, height * scale)

        tile_pad = getattr(self._proc, "tile_pad", 10)

        print(f"Image too large for direct processing ({width}x{height}). Using tile-based processing...")

        tile_w, tile_h = calculate_safe_tile_size(
            (width, height), scale, max_memory_gb=self._proc.max_tile_memory_gb
        )
        print(f"Using tile size: {tile_w}x{tile_h}  tile_pad: {tile_pad}")

        output_width, output_height = target_output_size
        output_image = Image.new("RGB", (output_width, output_height))

        tiles_x = (width + tile_w - 1) // tile_w
        tiles_y = (height + tile_h - 1) // tile_h
        total_tiles = tiles_x * tiles_y

        print(f"Processing {total_tiles} tiles ({tiles_x}x{tiles_y})...")

        # Resolve device once — not inside the tile loop
        device = next(model.model.parameters()).device
        processed_tiles = 0
        use_cpu_fallback = False
        # Flush GPU cache every N tiles to avoid accumulating dead buffers
        gpu_cleanup_every = max(4, total_tiles // 8)

        for y in range(tiles_y):
            for x in range(tiles_x):
                # Core tile boundaries (content we want to paste)
                x1 = x * tile_w
                y1 = y * tile_h
                x2 = min(x1 + tile_w, width)
                y2 = min(y1 + tile_h, height)

                # Expanded boundaries (adds overlap context to suppress seam artifacts)
                x1e = max(0, x1 - tile_pad)
                y1e = max(0, y1 - tile_pad)
                x2e = min(width, x2 + tile_pad)
                y2e = min(height, y2 + tile_pad)

                # Where the content sits inside the expanded tile in output-scale coords
                left_crop = (x1 - x1e) * scale
                top_crop  = (y1 - y1e) * scale
                content_w = (x2 - x1) * scale
                content_h = (y2 - y1) * scale

                # Crop with overlap context and preprocess for model alignment
                tile = image.crop((x1e, y1e, x2e, y2e))
                processed_tile = self._preprocess_image(tile, model_info)

                tile_np = np.array(processed_tile).astype(np.float32) / 255.0

                if use_cpu_fallback:
                    tile_tensor = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0)
                    model_cpu = model.cpu()
                    with torch.inference_mode():
                        enhanced_tensor = model_cpu(tile_tensor)
                    model = model.to(device)
                else:
                    tile_tensor = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0).to(device)
                    try:
                        with torch.inference_mode():
                            enhanced_tensor = model(tile_tensor)
                    except Exception as e:
                        if is_mps_error(e) or is_memory_error(e):
                            print(f"MPS/Memory error on tile {processed_tiles + 1}: switching to CPU for remaining tiles")
                            use_cpu_fallback = True
                            tile_tensor_cpu = tile_tensor.cpu()
                            model_cpu = model.cpu()
                            with torch.inference_mode():
                                enhanced_tensor = model_cpu(tile_tensor_cpu)
                            model = model.to(device)
                        else:
                            raise

                enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
                enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
                enhanced_tile = Image.fromarray(enhanced_np)

                # Step 1: crop alignment padding (added by _preprocess_image at right/bottom)
                padded_w = (x2e - x1e) * scale
                padded_h = (y2e - y1e) * scale
                if enhanced_tile.size[0] > padded_w or enhanced_tile.size[1] > padded_h:
                    enhanced_tile = enhanced_tile.crop((0, 0, padded_w, padded_h))

                # Step 2: crop tile_pad overlap → only the content region remains
                enhanced_tile = enhanced_tile.crop(
                    (left_crop, top_crop, left_crop + content_w, top_crop + content_h)
                )

                output_x = x1 * scale
                output_y = y1 * scale
                output_image.paste(enhanced_tile, (output_x, output_y))

                processed_tiles += 1

                if progress_callback:
                    progress_callback(processed_tiles / total_tiles)

                if preview_callback and (
                    processed_tiles == total_tiles
                    or processed_tiles % max(1, total_tiles // 4) == 0
                ):
                    self._emit_preview(preview_callback, output_image.copy())

                del tile_tensor, enhanced_tensor, enhanced_tile

                # Flush GPU cache periodically, not every tile (empty_cache causes MPS sync)
                if processed_tiles % gpu_cleanup_every == 0:
                    cleanup_gpu_memory()

                print(f"  Processed tile {processed_tiles}/{total_tiles}")

        if output_image.size != target_output_size:
            output_image = output_image.resize(target_output_size, Image.LANCZOS)

        return output_image

class VideoProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.should_stop = False
        cfg = get_config()
        self._cfg = cfg
        self._proc = cfg.processing
        self._ui = cfg.ui

    def stop_processing(self):
        """Signal to stop video processing"""
        self.should_stop = True

    def _apply_face_enhance(self, image: Image.Image) -> Image.Image:
        """Face stage: deep model (CodeFormer/GFPGAN) if loaded, else CLAHE fallback."""
        pipeline = self.model_manager.get_pipeline()
        if pipeline is not None and pipeline.face_model is not None:
            return _apply_deep_face_restore(
                image,
                pipeline.face_model,
                pipeline.face_model_info or {},
                min_size_px=int(getattr(self._proc, "face_min_detection_size_px", 30)),
                fidelity=float(getattr(self._proc, "default_fidelity", 0.5)),
            )
        if not getattr(self._proc, "face_enhance_after_sr", False):
            return image
        strength = float(getattr(self._proc, "face_enhance_strength", 0.7))
        min_size = int(getattr(self._proc, "face_min_detection_size_px", 30))
        enhancer = FaceRegionEnhancer(min_face_size_px=min_size)
        enhanced, n_faces = enhancer.enhance(image, strength=strength)
        if n_faces > 0:
            print(f"Face enhancement applied to {n_faces} face(s) (strength={strength:.2f})")
        return enhanced

    def _preprocess_frame(self, frame, model_info):
        """Preprocess video frame for model compatibility (same logic as ImageProcessor)"""
        architecture = model_info.get('architecture', '').lower()
        category = model_info.get('category', '').lower()
        
        # Face restoration models (CodeFormer, GFPGAN) need specific input size
        if category == 'face_restore' or 'codeformer' in architecture or 'gfpgan' in architecture:
            return self._resize_for_face_restoration(frame, self._proc.face_input_size)
        
        # SwinIR models need dimensions divisible by window size (usually 8)
        elif 'swinir' in architecture:
            return self._pad_to_multiple(frame, 8)
        
        # HAT models might need specific alignment
        elif 'hat' in architecture:
            return self._pad_to_multiple(frame, 8)
        
        # ESRGAN models are usually more flexible
        elif 'esrgan' in architecture or 'rrdb' in architecture:
            return self._pad_to_multiple(frame, 4)
        
        # Default: ensure dimensions are even
        else:
            return self._pad_to_multiple(frame, 2)
    
    def _pad_to_multiple(self, image, multiple):
        """Pad image to make dimensions divisible by multiple using edge-replication."""
        width, height = image.size

        pad_width = (multiple - (width % multiple)) % multiple
        pad_height = (multiple - (height % multiple)) % multiple

        if pad_width == 0 and pad_height == 0:
            return image

        arr = np.array(image)
        padded_arr = np.pad(arr, ((0, pad_height), (0, pad_width), (0, 0)), mode="edge")
        return Image.fromarray(padded_arr)

    def _resize_for_face_restoration(self, image, target_size):
        """Resize image for face restoration models (maintain aspect ratio with padding)"""
        original_size = image.size

        scale = min(target_size / original_size[0], target_size / original_size[1])
        new_width = int(original_size[0] * scale)
        new_height = int(original_size[1] * scale)

        resized = image.resize((new_width, new_height), Image.LANCZOS)

        if new_width != target_size or new_height != target_size:
            square_image = Image.new("RGB", (target_size, target_size), (0, 0, 0))
            offset_x = (target_size - new_width) // 2
            offset_y = (target_size - new_height) // 2
            square_image.paste(resized, (offset_x, offset_y))
            return square_image

        return resized

    def _deblock_frame(self, frame: Image.Image) -> Image.Image:
        """Remove codec blocking/compression artifacts before SR (Topaz-style pre-processing).

        A very mild Gaussian blur (radius=0.3) softens JPEG/codec block edges, then a
        tight UnsharpMask restores structural edges without bringing back the blocking.
        The net effect is cleaner input for the SR model with reduced DCT grid noise.
        """
        blurred = frame.filter(ImageFilter.GaussianBlur(radius=0.3))
        return blurred.filter(ImageFilter.UnsharpMask(radius=0.5, percent=50, threshold=5))

    def _recover_original_detail(
        self,
        enhanced_np: np.ndarray,
        original_pil: Image.Image,
        alpha: float,
        target_size: Tuple[int, int],
    ) -> np.ndarray:
        """Blend back a fraction of bicubic-upscaled original into the SR output.

        Inspired by Topaz's "Recover Original Detail" slider.  Prevents the SR model
        from over-hallucinating texture that wasn't in the source.

        Args:
            enhanced_np: SR output as uint8 RGB numpy array (H x W x 3).
            original_pil: Original (pre-SR) frame as a PIL image.
            alpha: Blend weight for the bicubic reference (0 = pure SR, 1 = pure bicubic).
            target_size: (width, height) of the output frame.
        """
        if alpha <= 0.0:
            return enhanced_np
        bicubic = original_pil.resize(target_size, Image.LANCZOS)
        bicubic_np = np.array(bicubic, dtype=np.float32)
        blended = (1.0 - alpha) * enhanced_np.astype(np.float32) + alpha * bicubic_np
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _match_histogram(
        self,
        source: np.ndarray,
        reference: np.ndarray,
        strength: float = 0.3,
    ) -> np.ndarray:
        """Match color histogram of source to reference frame for temporal consistency.

        Uses per-channel cumulative distribution function matching, blended with
        original at the given strength to avoid over-correction.

        Args:
            source: Current frame as uint8 RGB numpy array (H x W x 3).
            reference: Previous frame as uint8 RGB numpy array (H x W x 3).
            strength: Blend weight (0 = no change, 1 = fully matched).
        """
        if strength <= 0.0:
            return source
        if source.shape != reference.shape:
            # Resize reference if dimensions differ (e.g. first upscaled frame)
            reference = cv2.resize(reference, (source.shape[1], source.shape[0]))

        matched = np.empty_like(source)
        for c in range(3):
            src_ch = source[:, :, c]
            ref_ch = reference[:, :, c]

            src_hist, _ = np.histogram(src_ch.flatten(), bins=256, range=(0, 256))
            ref_hist, _ = np.histogram(ref_ch.flatten(), bins=256, range=(0, 256))
            src_cdf = np.cumsum(src_hist).astype(np.float64)
            src_cdf /= src_cdf[-1] if src_cdf[-1] > 0 else 1.0
            ref_cdf = np.cumsum(ref_hist).astype(np.float64)
            ref_cdf /= ref_cdf[-1] if ref_cdf[-1] > 0 else 1.0

            # Vectorised mapping via searchsorted (replaces the Python for-loop)
            mapping = np.searchsorted(ref_cdf, src_cdf, side="left").clip(0, 255).astype(np.uint8)
            matched[:, :, c] = mapping[src_ch]

        # Blend matched result with original at given strength
        blended = (1.0 - strength) * source.astype(np.float32) + strength * matched.astype(np.float32)
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _check_ffmpeg_available(self):
        """Check if FFmpeg is available for audio processing"""
        try:
            result = subprocess.run(['ffmpeg', '-version'], 
                                  capture_output=True, text=True, timeout=10)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            return False
    
    def _combine_video_audio(self, video_path, original_path, output_path):
        """Combine processed video with original audio using FFmpeg"""
        try:
            # Check if original video has audio
            probe_cmd = [
                'ffprobe', '-v', 'quiet', '-select_streams', 'a:0', 
                '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', 
                original_path
            ]
            
            probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
            has_audio = probe_result.returncode == 0 and probe_result.stdout.strip()
            
            if not has_audio:
                print("Original video has no audio track, keeping video-only output")
                # Just rename the video file
                if video_path != output_path:
                    os.rename(video_path, output_path)
                return True
            
            print(f"Original video has audio ({probe_result.stdout.strip()}), combining with processed video...")
            
            # Combine video and audio
            ffmpeg_cmd = [
                'ffmpeg', '-y',  # -y to overwrite output file
                '-i', video_path,        # Processed video (no audio)
                '-i', original_path,     # Original video (for audio)
                '-c:v', 'copy',          # Copy video stream as-is
                '-c:a', 'aac',           # Re-encode audio to AAC for compatibility
                '-map', '0:v:0',         # Take video from first input
                '-map', '1:a:0',         # Take audio from second input
                '-shortest',             # End when shortest stream ends
                output_path
            ]
            
            result = subprocess.run(
                ffmpeg_cmd,
                capture_output=True,
                text=True,
                timeout=self._proc.ffmpeg_timeout_seconds,
            )
            
            if result.returncode == 0:
                print("[OK] Successfully combined video and audio")
                # Clean up temporary video file
                if os.path.exists(video_path) and video_path != output_path:
                    os.remove(video_path)
                return True
            else:
                print(f"[ERROR] FFmpeg error: {result.stderr}")
                # Fallback: keep video-only output
                if video_path != output_path:
                    os.rename(video_path, output_path)
                print("Keeping video-only output as fallback")
                return True
                
        except Exception as e:
            print(f"[ERROR] Error combining audio: {str(e)}")
            # Fallback: keep video-only output  
            if os.path.exists(video_path) and video_path != output_path:
                try:
                    os.rename(video_path, output_path)
                    print("Keeping video-only output as fallback")
                except:
                    pass
            return True
    
    def _run_sr_inference(self, working: Image.Image, model, model_info: dict, device):
        """Run the SR model on a preprocessed PIL image and return raw enhanced PIL."""
        processed = self._preprocess_frame(working, model_info)
        image_np = np.array(processed).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            try:
                enhanced_tensor = model(image_tensor)
            except Exception as e:
                if is_mps_error(e):
                    enhanced_tensor, model = handle_mps_fallback(model, image_tensor, device)
                else:
                    raise
        enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(enhanced_np)

    # ── 1x quality model — lazy-loaded once, reused for all quality passes ──
    _quality_model_cache: dict = {}

    def _load_quality_model(self, device):
        """Lazy-load the 1x SuperScale SPAN model used for quality iterations.

        The model is cached in a class-level dict keyed by device string so it
        is loaded at most once per process regardless of how many VideoProcessor
        instances exist.  Falls back to None if the file is not present.
        """
        key = str(device)
        if key in VideoProcessor._quality_model_cache:
            return VideoProcessor._quality_model_cache[key]

        from paths import get_models_dir
        model_path = os.path.join(str(get_models_dir()), "1x-SuperScale_SPAN.safetensors")
        if not os.path.isfile(model_path):
            print("[quality pass] 1x-SuperScale_SPAN.safetensors not found — falling back to HF injection")
            VideoProcessor._quality_model_cache[key] = None
            return None

        try:
            from spandrel import ModelLoader
            q_model = ModelLoader().load_from_file(model_path)
            q_model = q_model.eval().to(device)
            print(f"[quality pass] Loaded 1x-SuperScale SPAN on {device}")
            VideoProcessor._quality_model_cache[key] = q_model
            return q_model
        except Exception as exc:
            print(f"[quality pass] Could not load 1x model ({exc}) — using HF injection fallback")
            VideoProcessor._quality_model_cache[key] = None
            return None

    def _apply_topaz_detail(
        self, frame_pil: Image.Image, reference_pil: Optional[Image.Image]
    ) -> Image.Image:
        """Run Topaz-Proteus-style detail enhancement on a single PIL frame.

        ``reference_pil`` is the HF donor (usually the upscaled original source).
        Falls through unchanged when ``topaz_detail_strength`` is 0.
        """
        strength = float(getattr(self._proc, "topaz_detail_strength", 0.0))
        if strength <= 0.0:
            return frame_pil
        frame_np = np.array(frame_pil.convert("RGB"))
        ref_np = None
        if reference_pil is not None:
            if reference_pil.size != frame_pil.size:
                reference_pil = reference_pil.resize(frame_pil.size, Image.LANCZOS)
            ref_np = np.array(reference_pil.convert("RGB"))
        enhanced_np = topaz_detail_enhance(
            frame_np,
            ref_np,
            strength=strength,
            microcontrast_clip=float(getattr(self._proc, "topaz_microcontrast_clip", 1.5)),
        )
        return Image.fromarray(enhanced_np)

    def _apply_quality_pass(
        self,
        pil_frame: Image.Image,
        model,
        model_info: dict,
        device,
        *,
        reference_pil: Optional[Image.Image] = None,
    ) -> Image.Image:
        """Quality refinement for iteration 2+ using the 1x SuperScale SPAN model.

        The dedicated 1x model (Kim2091/1x-SuperScale, SPAN architecture) was
        trained on 8-12k real-world photos specifically for detail restoration
        and anti-aliasing at the same resolution.  Input and output are both the
        same size — no LANCZOS needed, no blur accumulation, no halos.

        After the SPAN/HF step, Topaz-Proteus-style detail enhancement is applied
        with ``reference_pil`` as the HF donor (usually the upscaled original
        source).  This is the per-frame "detail improvement" stage requested for
        iter 2+.

        Fallback (if the SPAN model file is absent): SR model inference + HF
        detail reinjection (previous behaviour) before the Topaz step.
        """
        q_model = self._load_quality_model(device)

        if q_model is not None:
            # ── Fast path: 1x SPAN model, input size = output size ─────────
            image_np = np.array(pil_frame.convert("RGB")).astype(np.float32) / 255.0
            image_tensor = (
                torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
            )
            with torch.inference_mode():
                try:
                    out_tensor = q_model(image_tensor)
                except Exception as e:
                    if is_mps_error(e):
                        out_tensor, q_model = handle_mps_fallback(q_model, image_tensor, device)
                        VideoProcessor._quality_model_cache[str(device)] = q_model
                    else:
                        raise
            out_np = out_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_np = (out_np * 255).clip(0, 255).astype(np.uint8)

            # Blend SPAN output with the current frame (35 % SPAN, 65 % input).
            # This acts as a damped step toward SPAN's ideal output and
            # guarantees convergence across all content types: each iteration
            # applies 35 % of the remaining quality delta, so the series
            # converges to SPAN's fixed point without runaway sharpening or
            # compounding softening.  The blended output visibly improves on
            # every iteration until SPAN's output matches its input (convergence).
            orig_f = np.array(pil_frame, dtype=np.float32)
            blended = 0.65 * orig_f + 0.35 * out_np.astype(np.float32)
            span_out = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
            return self._apply_topaz_detail(span_out, reference_pil)

        # ── Fallback: main SR model + HF detail reinjection ──────────────
        working, model_input_size, target_output_size = prepare_sr_input(
            pil_frame, model_info, quality_only=True
        )
        raw_enhanced = self._run_sr_inference(working, model, model_info, device)
        sr_output = finalize_sr_output(raw_enhanced, model_input_size, target_output_size, model_info)

        orig_f = np.array(pil_frame, dtype=np.float32)
        blur_f = cv2.GaussianBlur(np.array(pil_frame), (0, 0), sigmaX=1.0).astype(np.float32)
        hf_detail = orig_f - blur_f
        sr_f = np.array(sr_output, dtype=np.float32)
        enhanced_f = sr_f + 0.65 * hf_detail
        fallback_out = Image.fromarray(np.clip(enhanced_f, 0, 255).astype(np.uint8))
        return self._apply_topaz_detail(fallback_out, reference_pil)

    def _apply_sr_pass_to_frame(
        self,
        pil_frame: Image.Image,
        model,
        model_info: dict,
        device,
        *,
        quality_only: bool = False,
        upscale_factor: int = 0,
        reference_pil: Optional[Image.Image] = None,
    ) -> Image.Image:
        """One processing pass on a PIL frame.

        * quality_only=False  → SR upscale pass (iteration 1).
        * quality_only=True   → SR quality pass with HF detail preservation (iter 2+).
            ``reference_pil`` is the HF donor for Topaz-style detail enhancement.
        """
        if quality_only:
            return self._apply_quality_pass(
                pil_frame, model, model_info, device, reference_pil=reference_pil
            )

        working, model_input_size, target_output_size = prepare_sr_input(
            pil_frame, model_info,
            quality_only=False,
            upscale_factor=upscale_factor,
        )
        raw_enhanced = self._run_sr_inference(working, model, model_info, device)
        return finalize_sr_output(raw_enhanced, model_input_size, target_output_size, model_info)

    def _emit_iter_preview(
        self,
        preview_callback: Optional[Callable[[np.ndarray], None]],
        original_pil: Image.Image,
        iter_outputs: list,
        iteration: int,
        num_iterations: int,
        *,
        quality_only: bool = True,
    ) -> None:
        """Emit a preview showing the original frame and all completed iteration outputs.

        Layout (left to right):
          original | iter 1 | iter 2 | … | iter N (current)

        Each panel is scaled to the same height so the improvement 1→2→…→N is
        visible side-by-side in the preview widget without needing extra UI code.
        The ``status_text`` kwarg is forwarded to the UI's update_preview so the
        caption below the preview heading shows which iteration is active.
        """
        if preview_callback is None:
            return

        # Always two panels: original (left) and latest iteration output (right).
        # The right panel updates in place after every iteration so the user sees
        # the improvement without the layout growing wider each step.
        current_output = iter_outputs[-1]
        target_h = min(360, original_pil.size[1])

        def _scale_to_h(img: Image.Image) -> Image.Image:
            w = max(1, round(img.size[0] * target_h / img.size[1]))
            return img.resize((w, target_h), Image.LANCZOS)

        left  = _scale_to_h(original_pil)
        right = _scale_to_h(current_output)

        divider = 4
        canvas = Image.new("RGB", (left.size[0] + divider + right.size[0], target_h), (30, 30, 30))
        canvas.paste(left,  (0, 0))
        canvas.paste(right, (left.size[0] + divider, 0))

        preview_bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)

        iter_num = len(iter_outputs)
        iter_label = "upscale" if iter_num == 1 else f"quality refine (iter {iter_num})"
        status_text = f"Original  |  Iter {iter_num}: {iter_label}"

        # Forward status_text to the UI preview callback when supported.
        # Callbacks that only accept a positional frame arg (e.g. test lambdas)
        # receive just the frame via the TypeError fallback.
        try:
            preview_callback(preview_bgr, status_text=status_text)
        except TypeError:
            preview_callback(preview_bgr)

    def process_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        preview_callback: Optional[Callable[[np.ndarray], None]] = None,
        *,
        quality_only: bool = False,
        num_iterations: int = 1,
    ) -> bool:
        """Process a video with per-frame SR iteration.

        Each frame is refined ``num_iterations`` times before moving to the next
        frame — iteration 1 upscales, iterations 2+ refine quality at full
        resolution.  The preview shows original | iter1 | iter2 | … updating
        after every iteration so the improvement is visible in real time.
        """
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")

        self.should_stop = False
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            ensure_directory_exists(parent)

        max_iter = getattr(self._proc, "max_iterations", 10)
        num_iterations = max(1, min(max_iter, int(num_iterations)))

        return self._process_video_single(
            input_path,
            output_path,
            progress_callback=progress_callback,
            preview_callback=preview_callback,
            quality_only=quality_only,
            num_iterations=num_iterations,
        )

    def _process_video_single(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        preview_callback: Optional[Callable[[np.ndarray], None]] = None,
        *,
        quality_only: bool = False,
        num_iterations: int = 1,
        apply_face: bool = True,
    ) -> bool:
        """Process a video frame-by-frame with per-frame SR iteration.

        For each frame:
          - Iteration 1: full model-scale upscale (or quality-only pass).
          - Iterations 2+: quality refinement at the upscaled resolution.
          - Preview emitted after every iteration so the user sees 1→2→3
            improvement live without waiting for the whole frame batch.

        This replaces the old approach of re-encoding the whole video N times,
        which required N temporary files and N full disk-read passes.
        """
        self.should_stop = False

        use_ffmpeg = self._cfg.should_attempt_ffmpeg()
        ffmpeg_available = use_ffmpeg and self._check_ffmpeg_available()
        if use_ffmpeg and not ffmpeg_available:
            if self._proc.require_ffmpeg_for_video:
                raise RuntimeError(
                    "FFmpeg is required for video processing but was not found. "
                    "Install FFmpeg: https://ffmpeg.org/"
                )
            print("INFO: FFmpeg not found - audio will not be preserved in output video")
            print("      Install FFmpeg to enable audio preservation: https://ffmpeg.org/")

        try:
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {input_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if ffmpeg_available:
                temp_video_fd, temp_video_path = tempfile.mkstemp(
                    suffix="_temp.mp4", prefix="readysr_"
                )
                os.close(temp_video_fd)
                video_output_path = temp_video_path
                print(f"Using temporary file for video processing: {video_output_path}")
            else:
                video_output_path = output_path

            model_info = self.model_manager.get_model_info()
            scale = model_info.get("scale", 4)

            # Output dimensions are fixed by the first iteration (upscale)
            if quality_only:
                output_width, output_height = width, height
            else:
                output_width = width * scale
                output_height = height * scale

            pass_label = "quality refine" if quality_only else f"{scale}x upscale"
            print(
                f"Processing video ({pass_label}, {num_iterations} iter/frame): "
                f"{width}x{height} -> {output_width}x{output_height}"
            )
            print(f"Total frames: {frame_count}  FPS: {fps}")

            warn_dim = self._proc.max_output_dimension_warning
            if output_width > warn_dim or output_height > warn_dim:
                print(
                    f"Warning: Large output dimensions ({output_width}x{output_height}). "
                    "Consider a smaller scale factor if encoding fails."
                )

            # --- Setup VideoWriter with codec fallback chain ---
            out = None
            for codec in ("avc1", "H264", "XVID"):
                fourcc = cv2.VideoWriter_fourcc(*codec)
                candidate = cv2.VideoWriter(
                    video_output_path, fourcc, fps, (output_width, output_height)
                )
                if candidate.isOpened():
                    out = candidate
                    print(f"Video writer: {codec}")
                    break
                candidate.release()

            if out is None:
                mp4v_limit = self._proc.max_mp4v_dimension
                if output_width <= mp4v_limit and output_height <= mp4v_limit:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out = cv2.VideoWriter(
                        video_output_path, fourcc, fps, (output_width, output_height)
                    )
                    if not out.isOpened():
                        raise ValueError(
                            f"Cannot create output video file: {video_output_path}"
                        )
                    print("Video writer: mp4v")
                else:
                    raise ValueError(
                        f"Dimensions {output_width}x{output_height} exceed all codec limits."
                    )

            # --- Video quality settings ---
            do_deblock    = getattr(self._proc, "video_preprocess_deblock", True)
            recover_alpha = float(getattr(self._proc, "video_recover_original_detail", 0.0))
            tc_frames     = int(getattr(self._proc, "video_temporal_consistency_frames", 20))
            tc_strength   = float(getattr(self._proc, "video_temporal_consistency_strength", 0.3))
            sc_threshold  = float(getattr(self._proc, "video_scene_change_threshold", 0.30))
            use_histogram = bool(getattr(self._proc, "video_histogram_matching", True))
            preview_every = self._proc.video_preview_interval_frames
            cleanup_every = self._proc.video_gpu_cleanup_interval_frames

            brightness_history: Deque[float] = deque(maxlen=tc_frames)
            prev_frame_np: Optional[np.ndarray] = None

            model = self.model_manager.get_model()
            pipeline = self.model_manager.get_pipeline()
            processed_frames = 0
            device = next(model.model.parameters()).device

            while not self.should_stop:
                ret, frame = cap.read()
                if not ret:
                    break

                try:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    original_pil = Image.fromarray(frame_rgb)

                    # --- Pre-processing: deblock + denoise (only before iteration 1) ---
                    pre_pil = original_pil
                    if do_deblock:
                        pre_pil = self._deblock_frame(pre_pil)
                    if pipeline is not None and pipeline.denoise_model is not None:
                        pre_pil = _apply_denoise(pipeline.denoise_model, pre_pil)

                    # --- Per-frame iteration loop: 1 → 2 → … → num_iterations ---
                    current_pil = pre_pil
                    iter_outputs: list = []  # collects each iteration's PIL for preview
                    # HF donor for Topaz-style detail enhancement on iter 2+.
                    # Captured once at the end of iter 1 so detail strength stays
                    # stable as the working image smooths across passes.
                    topaz_reference: Optional[Image.Image] = None

                    for i in range(num_iterations):
                        is_first = i == 0
                        is_last  = i == num_iterations - 1

                        # Iteration 1: upscale to full resolution.
                        # Iteration 2+: keep the upscaled size, run quality-refine pass
                        #   (prepare_sr_input pre-downscales by 1/scale so the model's
                        #    native upscale brings it back to the same size).
                        iter_quality_only = False if is_first and not quality_only else True
                        iter_label = "upscale" if not iter_quality_only else "quality refine + detail"

                        current_pil = self._apply_sr_pass_to_frame(
                            current_pil, model, model_info, device,
                            quality_only=iter_quality_only,
                            upscale_factor=0,
                            reference_pil=topaz_reference,
                        )

                        # Sharpening after the upscale pass only — quality passes run
                        # on the already-sharp image and don't need it.
                        if not iter_quality_only:
                            current_pil = enhance_upscale_details(current_pil)
                            # Capture the upscaled source as the stable HF donor.
                            # Resized from the source frame (not the SR output) so
                            # the reference holds source-grade detail across iter 2+.
                            topaz_reference = original_pil.resize(
                                current_pil.size, Image.LANCZOS
                            )

                        # Face restore only on the final iteration (most expensive stage)
                        if is_last and apply_face:
                            current_pil = self._apply_face_enhance(current_pil)

                        iter_outputs.append(current_pil)

                        # --- Per-iteration progress update ---
                        # Advances the progress bar smoothly within each frame so the
                        # user sees continuous movement rather than a jump per frame.
                        if progress_callback:
                            frame_frac = (processed_frames + (i + 1) / num_iterations) / max(frame_count, 1)
                            iter_status = (
                                f"Frame {processed_frames + 1}/{frame_count} "
                                f"| Iter {i + 1}/{num_iterations}: {iter_label}"
                                if num_iterations > 1
                                else f"Frame {processed_frames + 1}/{frame_count}: {iter_label}"
                            )
                            progress_callback(frame_frac, iter_status)

                        # --- Per-iteration preview ---
                        # For multi-iteration: always emit so user sees 1→2→3 live.
                        # For single iteration: emit on the normal preview interval.
                        emit_preview = num_iterations > 1 or (
                            processed_frames % preview_every == 0 and is_last
                        )
                        if emit_preview:
                            self._emit_iter_preview(
                                preview_callback,
                                original_pil,
                                iter_outputs,
                                i,
                                num_iterations,
                                quality_only=iter_quality_only,
                            )

                        print(
                            f"  Frame {processed_frames + 1}/{frame_count} "
                            f"| Iter {i + 1}/{num_iterations}: {iter_label}"
                        )

                    # --- Post-processing on final enhanced frame ---
                    final_np = np.array(current_pil)

                    if recover_alpha > 0.0:
                        target_size = (output_width, output_height)
                        final_np = self._recover_original_detail(
                            final_np, pre_pil, recover_alpha, target_size
                        )

                    # Temporal consistency (brightness + histogram)
                    frame_brightness = float(np.mean(final_np))
                    is_scene_change = False
                    if len(brightness_history) >= 3 and frame_brightness > 1.0:
                        rolling_mean = float(np.mean(brightness_history))
                        deviation = abs(frame_brightness - rolling_mean) / max(rolling_mean, 1.0)
                        if deviation >= sc_threshold:
                            is_scene_change = True
                            brightness_history.clear()
                            prev_frame_np = None

                    if not is_scene_change and tc_strength > 0.0:
                        if use_histogram and prev_frame_np is not None:
                            final_np = self._match_histogram(
                                final_np, prev_frame_np, strength=tc_strength
                            )
                        frame_brightness = float(np.mean(final_np))
                        if len(brightness_history) >= 3 and frame_brightness > 1.0:
                            rolling_mean = float(np.mean(brightness_history))
                            ratio = rolling_mean / frame_brightness
                            correction = 1.0 + (ratio - 1.0) * tc_strength * 0.5
                            final_np = np.clip(
                                final_np.astype(np.float32) * correction, 0, 255
                            ).astype(np.uint8)

                    brightness_history.append(float(np.mean(final_np)))
                    prev_frame_np = final_np.copy()

                    enhanced_bgr = cv2.cvtColor(final_np, cv2.COLOR_RGB2BGR)
                    out.write(enhanced_bgr)
                    processed_frames += 1

                    # Snap progress to exact frame boundary after all iterations complete
                    if progress_callback:
                        progress_callback(
                            processed_frames / max(frame_count, 1),
                            f"Frame {processed_frames}/{frame_count} done",
                        )

                    if processed_frames % cleanup_every == 0:
                        cleanup_gpu_memory()

                except Exception as e:
                    print(f"Error processing frame {processed_frames}: {str(e)}")
                    continue

            cap.release()
            out.release()

            if self.should_stop:
                if ffmpeg_available and os.path.exists(video_output_path):
                    os.remove(video_output_path)
                if os.path.exists(output_path):
                    os.remove(output_path)
                return False

            print(f"Video processing completed: {processed_frames} frames × {num_iterations} iter.")

            if ffmpeg_available and self._cfg.should_preserve_video_audio():
                print("Combining processed video with original audio...")
                success = self._combine_video_audio(video_output_path, input_path, output_path)
                if not success:
                    print("Failed to combine audio, but video processing was successful")
            else:
                print("Video processing completed (no audio preservation)")

            cleanup_gpu_memory()
            return True

        except Exception as e:
            print(f"Error processing video: {str(e)}")
            if ffmpeg_available and "video_output_path" in locals() and os.path.exists(video_output_path):
                try:
                    os.remove(video_output_path)
                except Exception:
                    pass
            return False

class BatchProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.image_processor = ImageProcessor(model_manager)
        self.video_processor = VideoProcessor(model_manager)
        self.should_stop = False
    
    def stop_processing(self):
        """Stop all processing"""
        self.should_stop = True
        self.video_processor.stop_processing()
    
    def process_files(
        self,
        input_files: list,
        output_dir: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        preview_callback: Optional[PreviewCallback] = None,
        *,
        num_iterations: int = 1,
        upscale_factor: int = 0,
    ) -> bool:
        """Process multiple files (images or videos)"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")
        
        self.should_stop = False
        ensure_directory_exists(output_dir)
        total_files = len(input_files)
        processed_files = 0
        
        for i, input_file in enumerate(input_files):
            if self.should_stop:
                break
            
            try:
                file_name = os.path.basename(input_file)
                _, ext = os.path.splitext(file_name)
                
                # Determine file type
                if ext.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                    output_file = build_output_path(
                        input_file, output_dir, media_type="image"
                    )
                    success = self.image_processor.process_image(
                        input_file,
                        output_file,
                        num_iterations=num_iterations,
                        preview_callback=preview_callback,
                        upscale_factor=upscale_factor,
                    )
                elif ext.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                    output_file = build_output_path(
                        input_file, output_dir, media_type="video"
                    )
                    success = self.video_processor.process_video(
                        input_file,
                        output_file,
                        num_iterations=num_iterations,
                        preview_callback=preview_callback,
                    )
                else:
                    print(f"Unsupported file type: {ext}")
                    continue
                
                if success:
                    processed_files += 1
                
                # Update progress
                file_progress = (i + 1) / total_files
                if progress_callback:
                    status = f"Processed {processed_files}/{total_files} files"
                    progress_callback(file_progress, status)
                    
            except Exception as e:
                print(f"Error processing {input_file}: {str(e)}")
                continue
        
        return not self.should_stop and processed_files > 0