"""Tests for configuration loading."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from config import get_config, load_config_dict, resolve_environment
from config.loader import _deep_merge, dict_to_app_config
from config.user_prefs import UserPreferences, load_user_preferences, save_user_preferences


class TestConfigLoader(unittest.TestCase):
    def test_deep_merge_nested(self):
        base = {"a": 1, "logging": {"level": "INFO", "console": True}}
        override = {"logging": {"level": "DEBUG"}}
        merged = _deep_merge(base, override)
        self.assertEqual(merged["logging"]["level"], "DEBUG")
        self.assertTrue(merged["logging"]["console"])

    def test_load_development_config(self):
        os.environ["READYSR_ENV"] = "development"
        data = load_config_dict("development")
        self.assertEqual(data["environment"], "development")
        self.assertTrue(data.get("debug", False))

    def test_load_production_config(self):
        data = load_config_dict("production")
        self.assertEqual(data["environment"], "production")
        self.assertFalse(data.get("debug", True))

    def test_env_override_debug(self):
        os.environ["READYSR_DEBUG"] = "1"
        data = load_config_dict("production")
        self.assertTrue(data["debug"])
        del os.environ["READYSR_DEBUG"]

    def test_get_config_cached(self):
        cfg = get_config(reload=True)
        self.assertIsNotNone(cfg.app.name)
        self.assertGreater(cfg.ui.window_width, 0)
        self.assertEqual(cfg.ui.preview_width, 640)
        self.assertEqual(cfg.processing.face_input_size, 512)
        self.assertTrue(cfg.processing.preserve_video_audio)

    def test_app_config_helpers(self):
        from config import app_config, processing_settings, ui_settings

        cfg = app_config()
        self.assertEqual(processing_settings().default_fidelity, cfg.processing.default_fidelity)
        self.assertEqual(ui_settings().preview_height, cfg.ui.preview_height)

    def test_should_preserve_video_audio(self):
        cfg = dict_to_app_config(load_config_dict("development"))
        self.assertTrue(cfg.should_preserve_video_audio())
        self.assertTrue(cfg.should_attempt_ffmpeg())

    def test_resolve_environment_aliases(self):
        os.environ["READYSR_ENV"] = "prod"
        self.assertEqual(resolve_environment(), "production")
        os.environ["READYSR_ENV"] = "dev"
        self.assertEqual(resolve_environment(), "development")


class TestUserPreferences(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            defaults = {"last_output_dir": "", "auto_save": True}
            (config_dir / "user.defaults.json").write_text(
                json.dumps(defaults), encoding="utf-8"
            )

            prefs = UserPreferences(last_output_dir="/tmp/out", auto_save=False)
            settings_path = config_dir / "settings.json"
            with open(settings_path, "w", encoding="utf-8") as f:
                json.dump(prefs.to_dict(), f)

            loaded = UserPreferences.from_dict(
                {**defaults, **json.loads(settings_path.read_text())}
            )
            self.assertEqual(loaded.last_output_dir, "/tmp/out")
            self.assertFalse(loaded.auto_save)


if __name__ == "__main__":
    unittest.main()
