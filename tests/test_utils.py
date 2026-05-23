"""Tests for utility modules."""

import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

from utils.device_utils import get_device_info, get_optimal_device
from utils.file_utils import (
    build_output_path,
    ensure_directory_exists,
    get_dated_output_dir,
    get_output_filename,
    is_supported_image,
    is_supported_video,
)


class TestFileUtils(unittest.TestCase):
    """Test file utility functions."""

    def test_supported_image_formats(self):
        """Test image format detection."""
        self.assertTrue(is_supported_image("test.png"))
        self.assertTrue(is_supported_image("test.jpg"))
        self.assertFalse(is_supported_image("test.mp4"))

    def test_supported_video_formats(self):
        """Test video format detection."""
        self.assertTrue(is_supported_video("test.mp4"))
        self.assertFalse(is_supported_video("test.png"))

    def test_output_filename_generation(self):
        """Test output filename generation uses unique upscaled names."""
        input_path = "/path/to/image.png"
        output_path = get_output_filename(input_path)
        self.assertTrue(output_path.endswith("_upscaled.png"))

    def test_dated_output_dir(self):
        """Test dated outputs directory under outputs/."""
        dated = get_dated_output_dir()
        self.assertTrue(dated.endswith(date.today().isoformat()))
        self.assertIn("outputs", dated)
        self.assertTrue(os.path.isdir(dated))

    def test_build_output_path(self):
        """Test building output path in a directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            input_file = os.path.join(temp_dir, "sample.png")
            Path(input_file).touch()
            out = build_output_path(input_file, temp_dir, media_type="image")
            self.assertTrue(out.startswith(temp_dir))
            self.assertTrue(out.endswith("_upscaled.png"))

    def test_ensure_directory_exists(self):
        """Test directory creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_dir = os.path.join(temp_dir, "test_subdir")
            ensure_directory_exists(test_dir)
            self.assertTrue(os.path.exists(test_dir))


class TestDeviceUtils(unittest.TestCase):
    """Test device utility functions."""

    def test_get_optimal_device(self):
        """Test optimal device detection."""
        device = get_optimal_device()
        self.assertIn(device, ["mps", "cuda", "cpu"])

    def test_get_device_info(self):
        """Test device information retrieval."""
        info = get_device_info()
        self.assertIn("mps_available", info)
        self.assertIn("cuda_available", info)


if __name__ == "__main__":
    unittest.main()
