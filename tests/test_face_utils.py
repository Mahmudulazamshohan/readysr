"""Tests for the Topaz Iris-style face enhancement utilities."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from PIL import Image

from utils.face_utils import (
    FaceRegionEnhancer,
    _build_feather_mask,
    _enhance_face_crop,
    blend_face_into_frame,
    detect_faces,
)


# ---------------------------------------------------------------------------
# Unit tests for individual helpers
# ---------------------------------------------------------------------------

class TestEnhanceFaceCrop:
    def test_shape_preserved(self):
        crop = np.random.randint(100, 200, (64, 64, 3), dtype=np.uint8)
        out = _enhance_face_crop(crop, strength=0.5)
        assert out.shape == crop.shape

    def test_dtype_uint8(self):
        crop = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        out = _enhance_face_crop(crop, strength=0.7)
        assert out.dtype == np.uint8

    def test_pixels_changed_at_nonzero_strength(self):
        crop = np.full((64, 64, 3), 128, dtype=np.uint8)
        # Uniform image — CLAHE won't change it much but unsharp may
        # use a textured patch
        rng = np.random.default_rng(42)
        crop = rng.integers(50, 200, (128, 128, 3), dtype=np.uint8)
        out = _enhance_face_crop(crop, strength=0.8)
        assert not np.array_equal(crop, out), "Enhancement should modify at least some pixels"

    def test_zero_strength_minimal_change(self):
        rng = np.random.default_rng(1)
        crop = rng.integers(80, 180, (64, 64, 3), dtype=np.uint8)
        out = _enhance_face_crop(crop, strength=0.0)
        # At 0 strength, CLAHE blend weight = 0 and unsharp percent = 50 (mild)
        diff = np.abs(crop.astype(int) - out.astype(int)).max()
        assert diff < 50, "Very low strength should not drastically alter the image"


class TestBlendFaceIntoFrame:
    def test_output_shape_unchanged(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = np.full((100, 80, 3), 200, dtype=np.uint8)
        out = blend_face_into_frame(frame, face, x=50, y=60, w=80, h=100)
        assert out.shape == frame.shape

    def test_dtype_uint8(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        face = np.ones((50, 50, 3), dtype=np.uint8) * 255
        out = blend_face_into_frame(frame, face, x=75, y=75, w=50, h=50)
        assert out.dtype == np.uint8

    def test_face_region_influenced(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        face = np.full((60, 60, 3), 200, dtype=np.uint8)
        out = blend_face_into_frame(frame, face, x=70, y=70, w=60, h=60)
        # Centre of the face bbox should have a non-zero value after blending
        assert out[100, 100, 0] > 0, "Face region centre should be influenced"

    def test_edge_pixels_feathered(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        face = np.full((60, 60, 3), 255, dtype=np.uint8)
        out = blend_face_into_frame(frame, face, x=70, y=70, w=60, h=60)
        # Pixel right on the bbox edge should be less than 255 (feathered)
        assert out[70, 70, 0] < 255, "Bbox edge pixels should be feathered (< 255)"


class TestBuildFeatherMask:
    def test_mask_shape(self):
        mask = _build_feather_mask(480, 640, x=100, y=80, w=100, h=120)
        assert mask.shape == (480, 640)

    def test_mask_range(self):
        mask = _build_feather_mask(200, 200, x=50, y=50, w=80, h=80)
        assert mask.min() >= 0.0
        assert mask.max() <= 1.0

    def test_mask_centre_high(self):
        mask = _build_feather_mask(200, 200, x=50, y=50, w=80, h=80)
        # Centre of face region should have the highest weight
        cx, cy = 50 + 40, 50 + 40
        assert mask[cy, cx] > 0.5


# ---------------------------------------------------------------------------
# Integration test for FaceRegionEnhancer
# ---------------------------------------------------------------------------

class TestFaceRegionEnhancer:
    def setup_method(self):
        self.enhancer = FaceRegionEnhancer(min_face_size_px=10)

    def test_no_face_returns_same_size(self):
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(80, 180, (200, 200, 3), dtype=np.uint8))
        out, n = self.enhancer.enhance(img, strength=0.7)
        assert out.size == img.size

    def test_zero_faces_returns_input_unchanged(self):
        # Haar won't detect anything in a random image
        rng = np.random.default_rng(7)
        img = Image.fromarray(rng.integers(100, 200, (200, 200, 3), dtype=np.uint8))
        out, n = self.enhancer.enhance(img, strength=0.7)
        assert n == 0
        assert np.array_equal(np.array(img), np.array(out))

    def test_forced_face_modifies_pixels(self):
        """Patch detect_faces to simulate a detected face and verify pixels change."""
        import utils.face_utils as fu
        orig = fu.detect_faces
        fu.detect_faces = lambda arr, **kw: [(20, 20, 100, 100)]
        try:
            rng = np.random.default_rng(99)
            img = Image.fromarray(rng.integers(80, 200, (200, 200, 3), dtype=np.uint8))
            out, n = self.enhancer.enhance(img, strength=0.7)
            assert n == 1
            diff = np.abs(np.array(img).astype(float) - np.array(out).astype(float))
            assert diff.max() > 0, "Enhancement must change at least one pixel"
        finally:
            fu.detect_faces = orig

    def test_zero_strength_no_change(self):
        """At strength=0.0, enhance() should return unchanged image."""
        rng = np.random.default_rng(5)
        img = Image.fromarray(rng.integers(80, 200, (200, 200, 3), dtype=np.uint8))
        out, _ = self.enhancer.enhance(img, strength=0.0)
        assert np.array_equal(np.array(img), np.array(out))
