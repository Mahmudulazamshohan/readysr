"""Tests for processing module."""

import unittest
import tempfile
import os
from pathlib import Path
import sys
from PIL import Image
import numpy as np

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from processing import ImageProcessor, VideoProcessor, BatchProcessor
from model_manager import ModelManager


class TestProcessors(unittest.TestCase):
    """Test processing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.model_manager = ModelManager()
        self.image_processor = ImageProcessor(self.model_manager)
        self.video_processor = VideoProcessor(self.model_manager)
        self.batch_processor = BatchProcessor(self.model_manager)
    
    def test_image_processor_initialization(self):
        """Test image processor initialization."""
        self.assertIsNotNone(self.image_processor)
        self.assertEqual(self.image_processor.model_manager, self.model_manager)
    
    def test_video_processor_initialization(self):
        """Test video processor initialization."""
        self.assertIsNotNone(self.video_processor)
        self.assertEqual(self.video_processor.model_manager, self.model_manager)
        self.assertFalse(self.video_processor.should_stop)
    
    def test_batch_processor_initialization(self):
        """Test batch processor initialization."""
        self.assertIsNotNone(self.batch_processor)
        self.assertEqual(self.batch_processor.model_manager, self.model_manager)
        self.assertFalse(self.batch_processor.should_stop)
    
    def test_image_processing_without_model(self):
        """Test image processing when no model is loaded."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_input:
            # Create a simple test image
            test_image = Image.new("RGB", (100, 100), color="red")
            test_image.save(temp_input.name)
            
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_output:
                result = self.image_processor.process_image(
                    temp_input.name, 
                    temp_output.name
                )
                self.assertFalse(result)
            
            # Cleanup
            os.unlink(temp_input.name)
            if os.path.exists(temp_output.name):
                os.unlink(temp_output.name)
    
    def test_video_processor_stop_functionality(self):
        """Test video processor stop functionality."""
        self.assertFalse(self.video_processor.should_stop)
        self.video_processor.stop_processing()
        self.assertTrue(self.video_processor.should_stop)
    
    def test_batch_processor_stop_functionality(self):
        """Test batch processor stop functionality."""
        self.assertFalse(self.batch_processor.should_stop)
        self.batch_processor.stop_processing()
        self.assertTrue(self.batch_processor.should_stop)
    
    def test_batch_processing_empty_file_list(self):
        """Test batch processing with empty file list."""
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.batch_processor.process_files([], temp_dir)
            self.assertFalse(result)
    
    def test_create_test_image(self):
        """Test creating a simple test image."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            # Create a test image
            test_image = Image.new("RGB", (64, 64), color="blue")
            test_image.save(temp_file.name)
            
            # Verify the image was created and can be opened
            self.assertTrue(os.path.exists(temp_file.name))
            
            with Image.open(temp_file.name) as img:
                self.assertEqual(img.size, (64, 64))
                self.assertEqual(img.mode, "RGB")
            
            # Cleanup
            os.unlink(temp_file.name)


if __name__ == "__main__":
    unittest.main()