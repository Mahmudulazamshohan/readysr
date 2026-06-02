"""Tests for model manager module."""

import unittest

from core.model_manager import CURATED_MODEL_KEYS, DEFAULT_MODEL_KEY, ModelManager


class TestModelManager(unittest.TestCase):
    """Test model manager functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.model_manager = ModelManager()

    def test_initialization(self):
        """Test model manager initialization."""
        self.assertIsNotNone(self.model_manager)
        self.assertFalse(self.model_manager.is_model_loaded())

    def test_get_popular_models(self):
        """Test getting popular models list."""
        models = self.model_manager.get_popular_models()
        self.assertIsInstance(models, dict)
        self.assertGreater(len(models), 0)

        for model_name, model_info in models.items():
            self.assertIn("name", model_info)
            self.assertIn("description", model_info)
            self.assertIn("file_name", model_info)
            self.assertIn("url", model_info)

    def test_model_info_when_no_model_loaded(self):
        """Test model info when no model is loaded."""
        info = self.model_manager.get_model_info()
        self.assertEqual(info, {})

    def test_models_directory_exists(self):
        """Test that models directory is created."""
        self.assertTrue(self.model_manager.models_dir)

    def test_curated_models_subset(self):
        curated = self.model_manager.get_curated_models()
        self.assertEqual(list(curated.keys()), list(CURATED_MODEL_KEYS))
        self.assertIn(DEFAULT_MODEL_KEY, curated)

    def test_default_model_key(self):
        self.assertEqual(self.model_manager.get_default_model_key(), "NMKD_Siax_4x")

    def test_is_model_downloaded_real_esrgan(self):
        path = self.model_manager.get_model_file_path("RealESRGAN_4x")
        self.assertTrue(path.endswith("RealESRGAN_x4plus.pth"))
        # May or may not exist on disk in CI; method should not raise
        self.assertIsInstance(self.model_manager.is_model_downloaded("RealESRGAN_4x"), bool)


if __name__ == "__main__":
    unittest.main()
