"""
ReadySr - Enhanced video & images
Main application using modular UI components.
"""

import logging

import customtkinter as ctk

from config import (
    get_config,
    load_user_preferences,
    resolve_environment,
    save_user_preferences,
    setup_logging,
)
from core import BatchProcessor, ImageProcessor, ModelManager, VideoProcessor
from paths import get_theme_path
from ui.components import (
    ModeSelectionPanel,
    ModelSelectionPanel,
    PerformanceMonitor,
    ProcessingControlPanel,
    ProgressPanel,
)
from ui.dialogs import SettingsDialog
from utils.branding import (
    apply_window_icon,
    get_logo_image,
    initialize_branding_assets,
    logo_display_size,
)
from utils.file_utils import get_dated_output_dir

logger = logging.getLogger(__name__)


def bootstrap() -> None:
    """Load configuration and logging before UI starts."""
    setup_logging()
    initialize_branding_assets()
    cfg = get_config()
    logger.info(
        "ReadySR starting (env=%s, debug=%s)",
        resolve_environment(),
        cfg.debug,
    )


class ReadySrApp(ctk.CTk):
    """Main ReadySr application with modular components."""

    def __init__(self):
        super().__init__()
        self.cfg = get_config()
        self.user_prefs = load_user_preferences()

        ctk.set_appearance_mode(self.cfg.ui.appearance_mode)
        ctk.set_default_color_theme(str(get_theme_path()))

        self.title(self.cfg.app.title)
        self.geometry(f"{self.cfg.ui.window_width}x{self.cfg.ui.window_height}")
        self.minsize(self.cfg.ui.min_width, self.cfg.ui.min_height)
        apply_window_icon(self)

        self.model_manager = ModelManager()
        self.image_processor = ImageProcessor(self.model_manager)
        self.video_processor = VideoProcessor(self.model_manager)
        self.batch_processor = BatchProcessor(self.model_manager)

        self.create_layout()
        self.setup_callbacks()
        self.apply_user_preferences()

        if self.cfg.features.performance_monitor and self.user_prefs.enable_monitoring:
            self.performance_monitor.start_monitoring()

    def create_layout(self):
        """Create the main application layout."""
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.create_sidebar()
        self.create_main_content()

    def create_sidebar(self):
        """Create the sidebar with controls."""
        self.sidebar_frame = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(5, weight=1)

        logo_w, logo_h = logo_display_size()
        logo_pil = get_logo_image()
        scale = min(logo_w / logo_pil.width, logo_h / logo_pil.height, 1.0)
        display_w = max(1, int(logo_pil.width * scale))
        display_h = max(1, int(logo_pil.height * scale))
        self._logo_ctk_image = ctk.CTkImage(
            light_image=logo_pil,
            dark_image=logo_pil,
            size=(display_w, display_h),
        )
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="",
            image=self._logo_ctk_image,
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.model_panel = ModelSelectionPanel(
            self.sidebar_frame,
            self.model_manager,
            corner_radius=10,
        )
        self.model_panel.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.mode_info_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="Simple Mode: Single Model",
            font=ctk.CTkFont(size=11),
            text_color="gray70",
        )
        self.mode_info_label.grid(row=2, column=0, padx=20, pady=(0, 10))

        self.mode_panel = ModeSelectionPanel(self.sidebar_frame, corner_radius=10)
        self.mode_panel.grid(row=3, column=0, padx=20, pady=10, sticky="ew")

        self.performance_monitor = PerformanceMonitor(self.sidebar_frame, corner_radius=10)
        self.performance_monitor.grid(row=4, column=0, padx=20, pady=10, sticky="ew")

        self.settings_btn = ctk.CTkButton(
            self.sidebar_frame,
            text="Settings",
            command=self.open_settings,
            width=100,
        )
        self.settings_btn.grid(row=6, column=0, padx=20, pady=(10, 20))

    def create_main_content(self):
        """Create the main content area."""
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=1)

        self.control_panel = ProcessingControlPanel(
            self.main_frame,
            self.model_manager,
            (self.image_processor, self.video_processor, self.batch_processor),
            corner_radius=10,
        )
        self.control_panel.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))

        self.progress_panel = ProgressPanel(self.main_frame, corner_radius=10)
        self.progress_panel.grid(row=1, column=0, sticky="nsew", padx=20, pady=(10, 20))

    def setup_callbacks(self):
        """Setup callbacks between components."""
        self.model_panel.set_callbacks(
            on_model_loaded=self.on_model_loaded,
            on_progress=self.progress_panel.update_progress,
        )

        self.mode_panel.set_callback(on_mode_changed=self.control_panel.set_processing_mode)

        self.control_panel.set_callbacks(
            on_progress=self.progress_panel.update_progress,
            on_preview=self.progress_panel.update_preview,
        )

        self.control_panel.model_panel = self.model_panel

    def on_model_loaded(self):
        """Handle model loaded event."""
        logger.info("Model loaded successfully")
        selected = self.model_panel.model_var.get()
        if selected and selected != "Choose a model...":
            self.user_prefs.last_model = selected
            save_user_preferences(self.user_prefs)

    def open_settings(self):
        """Open the settings dialog."""
        dialog = SettingsDialog(self, user_prefs=self.user_prefs)
        self.wait_window(dialog)
        self.user_prefs = load_user_preferences()
        self.apply_user_preferences()

    def apply_user_preferences(self):
        """Apply persisted user preferences to the UI."""
        import os

        last_output_dir = self.user_prefs.last_output_dir
        if last_output_dir and os.path.exists(last_output_dir):
            self.control_panel.output_directory = last_output_dir
        else:
            self.control_panel.output_directory = get_dated_output_dir()
        self.control_panel._refresh_output_label()

        if self.user_prefs.auto_load_model and self.user_prefs.last_model:
            self.after(200, self._auto_load_last_model)

    def _auto_load_last_model(self):
        """Restore last selected model from user preferences."""
        self.model_panel.select_model_key(self.user_prefs.last_model)

    def save_user_preferences(self):
        """Persist user preferences."""
        self.user_prefs.last_output_dir = self.control_panel.get_output_directory()
        save_user_preferences(self.user_prefs)

    def on_closing(self):
        """Handle application closing."""
        self.save_user_preferences()
        if hasattr(self, "performance_monitor"):
            self.performance_monitor.stop_monitoring()

        if hasattr(self.control_panel, "stop_processing"):
            self.control_panel.stop_processing()

        self.destroy()


def main():
    """Main entry point."""
    bootstrap()
    app = ReadySrApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()
