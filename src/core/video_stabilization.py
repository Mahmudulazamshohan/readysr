"""Video stabilization using OpenCV feature tracking + Kalman smoothing.

Implements a lightweight video stabilizer that:
1. Detects good features (corners) in each frame
2. Tracks them with Lucas-Kanade optical flow
3. Estimates affine transforms between consecutive frames
4. Smooths the cumulative trajectory with a Kalman filter
5. Applies corrective warps to remove jitter

Can be used as a pre-processing step before SR or as a standalone tool.
"""

import os
import tempfile
from typing import Callable, Optional, Tuple

import cv2
import numpy as np


class KalmanSmoother:
    """1D Kalman filter for smoothing a single trajectory component."""

    def __init__(self, process_noise: float = 0.03, measurement_noise: float = 0.5):
        self.kf = cv2.KalmanFilter(2, 1, 0)
        self.kf.transitionMatrix = np.array([[1, 1], [0, 1]], dtype=np.float32)
        self.kf.measurementMatrix = np.array([[1, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(2, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.array([[measurement_noise]], dtype=np.float32)
        self.kf.statePost = np.zeros((2, 1), dtype=np.float32)
        self.kf.errorCovPost = np.eye(2, dtype=np.float32)

    def update(self, measurement: float) -> float:
        self.kf.predict()
        estimated = self.kf.correct(np.array([[measurement]], dtype=np.float32))
        return float(estimated[0])


class VideoStabilizer:
    """Feature-based video stabilization with Kalman trajectory smoothing.

    Args:
        smoothing_radius: Number of frames to smooth over (higher = smoother but more crop).
        border_mode: How to handle borders after stabilization:
            'crop' - auto-crop to remove black borders
            'replicate' - fill borders by replicating edge pixels
            'reflect' - fill borders with reflected content
        max_shift_percent: Maximum allowed shift as % of frame dimension (safety clamp).
    """

    def __init__(
        self,
        smoothing_radius: int = 30,
        border_mode: str = "crop",
        max_shift_percent: float = 0.1,
    ):
        self.smoothing_radius = smoothing_radius
        self.border_mode = border_mode
        self.max_shift_percent = max_shift_percent

        # Feature detection parameters (Shi-Tomasi corners)
        self.feature_params = dict(
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=30,
            blockSize=3,
        )

        # Lucas-Kanade optical flow parameters
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    def _estimate_transforms(self, cap: cv2.VideoCapture) -> list:
        """First pass: estimate inter-frame transforms."""
        transforms = []
        ret, prev_frame = cap.read()
        if not ret:
            return transforms

        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break

            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

            # Detect features in previous frame
            prev_pts = cv2.goodFeaturesToTrack(prev_gray, **self.feature_params)

            if prev_pts is None or len(prev_pts) < 4:
                # Not enough features - assume no motion
                transforms.append((0.0, 0.0, 0.0))
                prev_gray = curr_gray
                continue

            # Track features to current frame
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, prev_pts, None, **self.lk_params
            )

            # Filter only successfully tracked points
            good_mask = status.flatten() == 1
            if np.sum(good_mask) < 4:
                transforms.append((0.0, 0.0, 0.0))
                prev_gray = curr_gray
                continue

            prev_good = prev_pts[good_mask]
            curr_good = curr_pts[good_mask]

            # Estimate rigid transform (translation + rotation)
            mat, _ = cv2.estimateAffinePartial2D(prev_good, curr_good)
            if mat is None:
                transforms.append((0.0, 0.0, 0.0))
            else:
                dx = mat[0, 2]
                dy = mat[1, 2]
                da = np.arctan2(mat[1, 0], mat[0, 0])
                transforms.append((dx, dy, da))

            prev_gray = curr_gray

        return transforms

    def _smooth_trajectory(self, transforms: list) -> list:
        """Smooth the cumulative trajectory using Kalman filters."""
        # Compute cumulative trajectory
        trajectory = []
        cum_x, cum_y, cum_a = 0.0, 0.0, 0.0
        for dx, dy, da in transforms:
            cum_x += dx
            cum_y += dy
            cum_a += da
            trajectory.append((cum_x, cum_y, cum_a))

        # Smooth with Kalman filters
        kf_x = KalmanSmoother()
        kf_y = KalmanSmoother()
        kf_a = KalmanSmoother(process_noise=0.01, measurement_noise=1.0)

        smoothed_trajectory = []
        for x, y, a in trajectory:
            sx = kf_x.update(x)
            sy = kf_y.update(y)
            sa = kf_a.update(a)
            smoothed_trajectory.append((sx, sy, sa))

        # Compute smoothed transforms (difference between smoothed and original trajectory)
        smoothed_transforms = []
        cum_x, cum_y, cum_a = 0.0, 0.0, 0.0
        for i, (dx, dy, da) in enumerate(transforms):
            cum_x += dx
            cum_y += dy
            cum_a += da

            sx, sy, sa = smoothed_trajectory[i]
            diff_x = sx - cum_x
            diff_y = sy - cum_y
            diff_a = sa - cum_a
            smoothed_transforms.append((diff_x, diff_y, diff_a))

        return smoothed_transforms

    def stabilize_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> bool:
        """Stabilize a video file.

        Args:
            input_path: Path to input video.
            output_path: Path to output stabilized video.
            progress_callback: Optional (progress, status) callback.

        Returns:
            True if successful.
        """
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video stabilization: {width}x{height}, {frame_count} frames @ {fps:.2f} FPS")

        # First pass: estimate transforms
        if progress_callback:
            progress_callback(0.0, "Analyzing motion...")

        transforms = self._estimate_transforms(cap)
        if not transforms:
            cap.release()
            return False

        # Smooth trajectory
        smoothed = self._smooth_trajectory(transforms)

        # Second pass: apply stabilization
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # Determine output dimensions
        if self.border_mode == "crop":
            # Calculate crop based on max observed shift
            max_dx = max(abs(t[0]) for t in smoothed) if smoothed else 0
            max_dy = max(abs(t[1]) for t in smoothed) if smoothed else 0
            crop_x = min(int(max_dx) + 10, int(width * self.max_shift_percent))
            crop_y = min(int(max_dy) + 10, int(height * self.max_shift_percent))
            out_w = width - 2 * crop_x
            out_h = height - 2 * crop_y
        else:
            out_w, out_h = width, height
            crop_x, crop_y = 0, 0

        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
        if not out.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
        if not out.isOpened():
            cap.release()
            raise ValueError(f"Cannot create output video: {output_path}")

        # Write first frame (no transform for frame 0)
        ret, first_frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            return False

        if self.border_mode == "crop":
            first_frame = first_frame[crop_y:crop_y + out_h, crop_x:crop_x + out_w]
        out.write(first_frame)

        # Apply transforms to remaining frames
        for i, (diff_x, diff_y, diff_a) in enumerate(smoothed):
            ret, frame = cap.read()
            if not ret:
                break

            # Clamp shifts
            max_shift_x = width * self.max_shift_percent
            max_shift_y = height * self.max_shift_percent
            diff_x = np.clip(diff_x, -max_shift_x, max_shift_x)
            diff_y = np.clip(diff_y, -max_shift_y, max_shift_y)

            # Build stabilization transform
            cx, cy = width / 2, height / 2
            rot_mat = cv2.getRotationMatrix2D((cx, cy), np.degrees(diff_a), 1.0)
            rot_mat[0, 2] += diff_x
            rot_mat[1, 2] += diff_y

            # Apply warp
            if self.border_mode == "replicate":
                stabilized = cv2.warpAffine(frame, rot_mat, (width, height),
                                            borderMode=cv2.BORDER_REPLICATE)
            elif self.border_mode == "reflect":
                stabilized = cv2.warpAffine(frame, rot_mat, (width, height),
                                            borderMode=cv2.BORDER_REFLECT)
            else:
                stabilized = cv2.warpAffine(frame, rot_mat, (width, height),
                                            borderMode=cv2.BORDER_REPLICATE)

            # Crop if needed
            if self.border_mode == "crop":
                stabilized = stabilized[crop_y:crop_y + out_h, crop_x:crop_x + out_w]

            out.write(stabilized)

            if progress_callback:
                progress = (i + 1) / len(smoothed)
                progress_callback(0.5 + progress * 0.5, f"Stabilizing frame {i + 1}/{len(smoothed)}")

        cap.release()
        out.release()
        print(f"Stabilization complete: {output_path} ({out_w}x{out_h})")
        return True
