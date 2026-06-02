"""RIFE (Real-Time Intermediate Flow Estimation) frame interpolation.

Provides frame interpolation for video FPS upscaling (2x/4x/8x).
RIFE uses its own IFNet architecture (not Spandrel-compatible) and requires
a dedicated model loader.

References:
- https://github.com/megvii-research/ECCV2022-RIFE
- https://github.com/hzwer/Practical-RIFE (v4.22+)
"""

import os
import tempfile
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch

from paths import get_models_dir
from utils.device_utils import get_optimal_device, cleanup_gpu_memory


# RIFE model download URLs (Practical-RIFE v4.26 - latest stable)
RIFE_MODEL_URL = "https://github.com/hzwer/Practical-RIFE/raw/main/train_log/flownet.pkl"
RIFE_MODEL_FILENAME = "rife_flownet_v4.pkl"


class RIFEInterpolator:
    """Frame interpolation using RIFE (Real-Time Intermediate Flow Estimation).

    Supports 2x, 4x, and 8x FPS multiplication by recursively generating
    intermediate frames between each pair of source frames.
    """

    def __init__(self, device: str = "auto"):
        self.device = device if device != "auto" else get_optimal_device()
        self.model = None
        self._models_dir = str(get_models_dir())

    def get_model_path(self) -> str:
        return os.path.join(self._models_dir, RIFE_MODEL_FILENAME)

    def is_model_available(self) -> bool:
        return os.path.isfile(self.get_model_path())

    def download_model(self, progress_callback: Optional[Callable[[float], None]] = None) -> bool:
        """Download the RIFE flownet model."""
        import requests

        model_path = self.get_model_path()
        if os.path.isfile(model_path):
            return True

        os.makedirs(self._models_dir, exist_ok=True)
        try:
            print(f"Downloading RIFE model to: {model_path}")
            response = requests.get(RIFE_MODEL_URL, stream=True)
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0

            with open(model_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback and total_size > 0:
                            progress_callback(downloaded / total_size)

            print("RIFE model downloaded successfully")
            return True
        except Exception as e:
            print(f"Failed to download RIFE model: {e}")
            if os.path.exists(model_path):
                os.remove(model_path)
            return False

    def load_model(self) -> bool:
        """Load the RIFE IFNet model from disk."""
        model_path = self.get_model_path()
        if not os.path.isfile(model_path):
            print(f"RIFE model not found: {model_path}")
            return False

        try:
            from core.rife_arch import IFNet

            self.model = IFNet()
            state_dict = torch.load(model_path, map_location="cpu", weights_only=False)

            # Handle different state dict formats
            if "model" in state_dict:
                state_dict = state_dict["model"]

            # Remove 'module.' prefix if present (from DataParallel training)
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k.replace("module.", "").replace("flownet.", "")
                new_state_dict[name] = v

            self.model.load_state_dict(new_state_dict, strict=False)
            self.model = self.model.to(self.device)
            self.model.eval()
            print(f"RIFE model loaded on {self.device}")
            return True
        except ImportError:
            print("RIFE architecture module not found. Using fallback optical flow interpolation.")
            self.model = None
            return False
        except Exception as e:
            print(f"Failed to load RIFE model: {e}")
            self.model = None
            return False

    def unload_model(self):
        """Free RIFE model from memory."""
        self.model = None
        cleanup_gpu_memory()

    def interpolate_pair(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray,
        num_mid: int = 1,
    ) -> list:
        """Generate intermediate frame(s) between two frames.

        Args:
            frame1: First frame (RGB uint8 numpy array).
            frame2: Second frame (RGB uint8 numpy array).
            num_mid: Number of intermediate frames to generate (1 for 2x, 3 for 4x).

        Returns:
            List of intermediate frame(s) as RGB uint8 numpy arrays.
        """
        if self.model is not None:
            return self._rife_interpolate(frame1, frame2, num_mid)
        else:
            return self._optical_flow_interpolate(frame1, frame2, num_mid)

    def _rife_interpolate(
        self, frame1: np.ndarray, frame2: np.ndarray, num_mid: int
    ) -> list:
        """Use RIFE neural network for interpolation."""
        h, w, _ = frame1.shape
        # RIFE requires dimensions divisible by 32
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32

        # Normalize to [0, 1] and convert to tensor
        img1 = torch.from_numpy(frame1.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        img2 = torch.from_numpy(frame2.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)

        # Pad if needed
        if pad_h > 0 or pad_w > 0:
            img1 = torch.nn.functional.pad(img1, (0, pad_w, 0, pad_h), mode="replicate")
            img2 = torch.nn.functional.pad(img2, (0, pad_w, 0, pad_h), mode="replicate")

        img1 = img1.to(self.device)
        img2 = img2.to(self.device)

        results = []
        with torch.no_grad():
            for i in range(num_mid):
                timestep = (i + 1) / (num_mid + 1)
                t = torch.tensor([timestep], dtype=torch.float32, device=self.device)
                mid = self.model(img1, img2, timestep=t)

                # Remove padding and convert back
                mid = mid[:, :, :h, :w]
                mid_np = (mid.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                results.append(mid_np)

        return results

    def _optical_flow_interpolate(
        self, frame1: np.ndarray, frame2: np.ndarray, num_mid: int
    ) -> list:
        """Fallback: use OpenCV optical flow for frame interpolation when RIFE unavailable."""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)

        # Farneback dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )

        h, w = frame1.shape[:2]
        results = []
        for i in range(num_mid):
            alpha = (i + 1) / (num_mid + 1)
            # Warp frame1 forward and frame2 backward, blend
            flow_map_fwd = np.column_stack([
                (np.arange(w)[np.newaxis, :] + flow[:, :, 0] * alpha).flatten(),
                (np.arange(h)[:, np.newaxis] + flow[:, :, 1] * alpha).flatten(),
            ]).reshape(h, w, 2).astype(np.float32)

            flow_map_bwd = np.column_stack([
                (np.arange(w)[np.newaxis, :] - flow[:, :, 0] * (1 - alpha)).flatten(),
                (np.arange(h)[:, np.newaxis] - flow[:, :, 1] * (1 - alpha)).flatten(),
            ]).reshape(h, w, 2).astype(np.float32)

            warped_fwd = cv2.remap(
                frame1, flow_map_fwd[:, :, 0], flow_map_fwd[:, :, 1],
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_bwd = cv2.remap(
                frame2, flow_map_bwd[:, :, 0], flow_map_bwd[:, :, 1],
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

            # Blend forward and backward warps
            blended = ((1 - alpha) * warped_fwd.astype(np.float32) +
                       alpha * warped_bwd.astype(np.float32))
            results.append(np.clip(blended, 0, 255).astype(np.uint8))

        return results

    def interpolate_video(
        self,
        input_path: str,
        output_path: str,
        multiplier: int = 2,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> bool:
        """Interpolate an entire video to increase FPS.

        Args:
            input_path: Path to input video file.
            output_path: Path to output video file.
            multiplier: FPS multiplier (2, 4, or 8).
            progress_callback: Optional (progress, status) callback.

        Returns:
            True if successful.
        """
        if multiplier not in (2, 4, 8):
            raise ValueError(f"Multiplier must be 2, 4, or 8, got {multiplier}")

        num_mid = multiplier - 1  # e.g. 2x → 1 mid frame per pair

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_fps = fps * multiplier

        print(f"Frame interpolation: {fps:.2f} FPS → {target_fps:.2f} FPS ({multiplier}x)")
        print(f"Frames: {frame_count} → ~{frame_count * multiplier}")

        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
        if not out.isOpened():
            raise ValueError(f"Cannot create output video: {output_path}")

        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            return False

        prev_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
        out.write(prev_frame)  # Write first frame

        processed = 0
        try:
            while True:
                ret, curr_frame = cap.read()
                if not ret:
                    break

                curr_rgb = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)

                # Generate intermediate frames
                mid_frames = self.interpolate_pair(prev_rgb, curr_rgb, num_mid=num_mid)
                for mid in mid_frames:
                    mid_bgr = cv2.cvtColor(mid, cv2.COLOR_RGB2BGR)
                    out.write(mid_bgr)

                # Write the current frame
                out.write(curr_frame)

                prev_rgb = curr_rgb
                processed += 1

                if progress_callback:
                    progress = processed / max(frame_count - 1, 1)
                    progress_callback(progress, f"Interpolating frame {processed}/{frame_count - 1}")

                # Periodic GPU cleanup
                if processed % 50 == 0:
                    cleanup_gpu_memory()

        finally:
            cap.release()
            out.release()
            cleanup_gpu_memory()

        print(f"Frame interpolation complete: {output_path}")
        return True

    def upscale_and_interpolate(
        self,
        input_path: str,
        output_path: str,
        model_manager,
        multiplier: int = 2,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> bool:
        """Combined pipeline: upscale frames then interpolate for higher FPS.

        First upscales the video using the loaded SR model, then applies
        frame interpolation to increase the FPS.

        Args:
            input_path: Path to input video.
            output_path: Path to final output video.
            model_manager: ModelManager with a loaded SR model.
            multiplier: FPS multiplier for interpolation.
            progress_callback: Optional callback.
        """
        from core.processing import VideoProcessor

        # Step 1: Upscale video
        fd, temp_upscaled = tempfile.mkstemp(suffix="_upscaled.mp4", prefix="readysr_")
        os.close(fd)

        try:
            def sr_progress(p, status):
                if progress_callback:
                    progress_callback(p * 0.6, f"[Upscale] {status}")

            vp = VideoProcessor(model_manager)
            ok = vp.process_video(
                input_path, temp_upscaled,
                progress_callback=sr_progress,
            )
            if not ok:
                return False

            # Step 2: Interpolate upscaled video
            def interp_progress(p, status):
                if progress_callback:
                    progress_callback(0.6 + p * 0.4, f"[Interpolate] {status}")

            ok = self.interpolate_video(
                temp_upscaled, output_path,
                multiplier=multiplier,
                progress_callback=interp_progress,
            )
            return ok
        finally:
            if os.path.exists(temp_upscaled):
                os.unlink(temp_upscaled)
