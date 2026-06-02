"""Tests for multi-pass SR iteration helpers."""

import unittest

from PIL import Image

from core.sr_iteration import finalize_sr_output, get_model_scale, prepare_sr_input


class TestSrIteration(unittest.TestCase):
    def test_get_model_scale_minimum_one(self):
        self.assertEqual(get_model_scale({"scale": 0}), 1)
        self.assertEqual(get_model_scale({"scale": 4}), 4)

    def test_first_pass_increases_resolution(self):
        image = Image.new("RGB", (100, 80))
        info = {"scale": 4, "category": "super_resolution", "architecture": "ESRGAN"}
        working, model_in, target = prepare_sr_input(image, info, quality_only=False)
        self.assertEqual(working.size, (100, 80))
        self.assertEqual(model_in, (100, 80))
        self.assertEqual(target, (400, 320))

    def test_quality_pass_preserves_resolution(self):
        image = Image.new("RGB", (400, 320))
        info = {"scale": 4, "category": "super_resolution", "architecture": "ESRGAN"}
        working, model_in, target = prepare_sr_input(image, info, quality_only=True)
        self.assertEqual(target, (400, 320))
        self.assertEqual(working.size, (100, 80))
        self.assertEqual(model_in, (100, 80))

    def test_finalize_resizes_to_target(self):
        info = {"scale": 4, "category": "super_resolution", "architecture": "ESRGAN"}
        enhanced = Image.new("RGB", (404, 324))
        result = finalize_sr_output(enhanced, (100, 80), (400, 320), info)
        self.assertEqual(result.size, (400, 320))

    def test_quality_roundtrip_sizes(self):
        """Simulate two-pass size chain: upscale then refine at same size."""
        info = {"scale": 4, "category": "super_resolution", "architecture": "ESRGAN"}
        original = Image.new("RGB", (64, 48))

        _, model_in1, target1 = prepare_sr_input(original, info, quality_only=False)
        self.assertEqual(target1, (256, 192))

        upscaled = Image.new("RGB", target1)
        _, model_in2, target2 = prepare_sr_input(upscaled, info, quality_only=True)
        self.assertEqual(target2, target1)
        self.assertEqual(model_in2, (64, 48))


if __name__ == "__main__":
    unittest.main()
