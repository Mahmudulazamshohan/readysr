"""Tests for processing module."""

import os
import tempfile
import unittest

from PIL import Image

from config import get_config
from core import BatchProcessor, ImageProcessor, ModelManager, VideoProcessor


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
        cfg = get_config()
        self.assertEqual(
            self.image_processor._proc.tile_memory_threshold_gb,
            cfg.processing.tile_memory_threshold_gb,
        )
        self.assertEqual(
            self.video_processor._proc.face_input_size,
            cfg.processing.face_input_size,
        )

    def test_video_processor_initialization(self):
        """Test video processor initialization."""
        self.assertIsNotNone(self.video_processor)
        self.assertFalse(self.video_processor.should_stop)

    def test_batch_processor_initialization(self):
        """Test batch processor initialization."""
        self.assertIsNotNone(self.batch_processor)

    def test_image_processing_without_model(self):
        """Test that processing fails gracefully without a loaded model."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_input:
            test_image = Image.new("RGB", (64, 64), color="red")
            test_image.save(temp_input.name)

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_output:
                with self.assertRaises(ValueError):
                    self.image_processor.process_image(temp_input.name, temp_output.name)

            if os.path.exists(temp_input.name):
                os.unlink(temp_input.name)
            if os.path.exists(temp_output.name):
                os.unlink(temp_output.name)

    def test_batch_processing_empty_file_list(self):
        """Test batch processing with empty file list."""
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                self.batch_processor.process_files([], temp_dir)

    def test_stop_processing_flags(self):
        """Test stop processing functionality."""
        self.video_processor.stop_processing()
        self.assertTrue(self.video_processor.should_stop)

        self.batch_processor.stop_processing()
        self.assertTrue(self.batch_processor.should_stop)


if __name__ == "__main__":
    unittest.main()
