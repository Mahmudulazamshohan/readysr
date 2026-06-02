"""Tests for theme discovery and resolution."""

import unittest

from utils.theme_utils import (
    DEFAULT_THEME_FILE,
    get_accent_color,
    get_theme_path,
    list_theme_options,
    resolve_theme_file,
)


class TestThemeUtils(unittest.TestCase):
    def test_list_theme_options_includes_dracula(self):
        filenames = [filename for _, filename in list_theme_options()]
        self.assertIn("green_theme.json", filenames)
        self.assertIn("dracula_theme.json", filenames)

    def test_resolve_theme_file_unknown_falls_back(self):
        self.assertEqual(resolve_theme_file("missing.json"), DEFAULT_THEME_FILE)

    def test_get_theme_path_dracula(self):
        path = get_theme_path("dracula_theme.json")
        self.assertTrue(path.is_file())
        self.assertEqual(path.name, "dracula_theme.json")

    def test_accent_colors(self):
        self.assertEqual(get_accent_color("green_theme.json"), "#08CB00")
        self.assertEqual(get_accent_color("dracula_theme.json"), "#bd93f9")


if __name__ == "__main__":
    unittest.main()
