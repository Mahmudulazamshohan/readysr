"""Tests for Topaz-Proteus-style detail enhancement."""

import unittest

import cv2
import numpy as np

from core.topaz_detail import topaz_detail_enhance


def _laplacian_var(img: np.ndarray) -> float:
    """Edge-energy proxy.  Higher = sharper image."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _make_test_frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = (rng.integers(60, 200, size=(120, 160, 3), dtype=np.int16)).astype(np.uint8)
    # Add a few hard edges so detail recovery has something to amplify
    cv2.rectangle(base, (30, 30), (90, 90), (240, 240, 240), thickness=2)
    cv2.circle(base, (110, 60), 18, (40, 40, 200), thickness=2)
    return base


class TestTopazDetailEnhance(unittest.TestCase):
    def test_strength_zero_is_identity(self):
        frame = _make_test_frame(1)
        ref = _make_test_frame(2)
        result = topaz_detail_enhance(frame, ref, strength=0.0)
        np.testing.assert_array_equal(result, frame)

    def test_output_shape_and_dtype_preserved(self):
        frame = _make_test_frame(1)
        ref = _make_test_frame(2)
        result = topaz_detail_enhance(frame, ref, strength=0.5)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_reference_none_still_applies_microcontrast(self):
        """With reference=None, HF inject is skipped but CLAHE + unsharp still run."""
        frame = _make_test_frame(3)
        result = topaz_detail_enhance(frame, None, strength=0.6)
        self.assertEqual(result.shape, frame.shape)
        # CLAHE + unsharp should change at least some pixels
        self.assertGreater(np.sum(np.abs(result.astype(int) - frame.astype(int))), 0)

    def test_increases_sharpness(self):
        """Detail-enhanced output should have higher Laplacian variance."""
        # Use a softened frame so there is room to add detail
        sharp = _make_test_frame(4)
        soft = cv2.GaussianBlur(sharp, (0, 0), sigmaX=2.0)
        enhanced = topaz_detail_enhance(soft, sharp, strength=0.7)
        self.assertGreater(_laplacian_var(enhanced), _laplacian_var(soft))

    def test_reference_resize(self):
        """Reference at a different size should be resized internally."""
        frame = _make_test_frame(5)
        small_ref = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))
        result = topaz_detail_enhance(frame, small_ref, strength=0.5)
        self.assertEqual(result.shape, frame.shape)

    def test_strength_monotonic(self):
        """Higher strength should produce larger deltas from input."""
        frame = _make_test_frame(6)
        soft = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.5)
        mild = topaz_detail_enhance(soft, frame, strength=0.2)
        strong = topaz_detail_enhance(soft, frame, strength=0.9)
        mild_delta = np.mean(np.abs(mild.astype(int) - soft.astype(int)))
        strong_delta = np.mean(np.abs(strong.astype(int) - soft.astype(int)))
        self.assertGreater(strong_delta, mild_delta)


if __name__ == "__main__":
    unittest.main()
