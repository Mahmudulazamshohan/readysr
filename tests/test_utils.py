"""Tests for utility modules."""

import unittest
import tempfile
import os
from pathlib import Path

from utils.file_utils import (
    is_supported_image, is_supported_video, is_supported_file,
    get_output_filename, ensure_directory_exists
)
from utils.device_utils import get_optimal_device, get_device_info


class TestFileUtils(unittest.TestCase):
    """Test file utility functions."""
    
    def test_supported_image_formats(self):
        """Test image format detection."""
        self.assertTrue(is_supported_image("test.png"))
        self.assertTrue(is_supported_image("test.jpg"))
        self.assertTrue(is_supported_image("test.jpeg"))
        self.assertFalse(is_supported_image("test.txt"))
        self.assertFalse(is_supported_image("test.mp4"))
    
    def test_supported_video_formats(self):
        """Test video format detection."""
        self.assertTrue(is_supported_video("test.mp4"))
        self.assertTrue(is_supported_video("test.avi"))
        self.assertTrue(is_supported_video("test.mov"))
        self.assertFalse(is_supported_video("test.png"))
        self.assertFalse(is_supported_video("test.txt"))
    
    def test_output_filename_generation(self):
        """Test output filename generation."""
        input_path = "/path/to/image.png"
        output_path = get_output_filename(input_path)
        self.assertEqual(output_path, "/path/to/image_enhanced.png")
        
        custom_suffix = get_output_filename(input_path, "_4x")
        self.assertEqual(custom_suffix, "/path/to/image_4x.png")
    
    def test_ensure_directory_exists(self):
        """Test directory creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            test_dir = os.path.join(temp_dir, "test_subdir")
            self.assertFalse(os.path.exists(test_dir))
            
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
        self.assertIn("optimal_device", info)
        self.assertIsInstance(info["mps_available"], bool)
        self.assertIsInstance(info["cuda_available"], bool)


if __name__ == "__main__":
    unittest.main()