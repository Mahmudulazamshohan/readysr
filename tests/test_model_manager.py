"""Tests for model manager module."""

import unittest
import tempfile
import os
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from model_manager import ModelManager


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
        
        # Check that each model has required fields
        for model_name, model_info in models.items():
            self.assertIn("name", model_info)
            self.assertIn("description", model_info)
            self.assertIn("file_name", model_info)
            self.assertIn("url", model_info)
    
    def test_model_info_when_no_model_loaded(self):
        """Test getting model info when no model is loaded."""
        info = self.model_manager.get_model_info()
        self.assertIsInstance(info, dict)
    
    def test_load_nonexistent_model(self):
        """Test loading a non-existent model file."""
        result = self.model_manager.load_model("nonexistent_model.pth")
        self.assertFalse(result)
        self.assertFalse(self.model_manager.is_model_loaded())
    
    def test_models_directory_creation(self):
        """Test that models directory is created."""
        models_dir = Path("models")
        # The directory should exist (created during setup)
        self.assertTrue(models_dir.exists())
        self.assertTrue(models_dir.is_dir())


if __name__ == "__main__":
    unittest.main()