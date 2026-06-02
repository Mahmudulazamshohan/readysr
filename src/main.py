"""
ReadySr - Enhanced video & images
Main application using modular UI components.
"""

import logging
import os
import sys

import customtkinter as ctk
from tkinter import messagebox

from config import (
    get_config,
    load_user_preferences,
    resolve_environment,
    save_user_preferences,
    setup_logging,
)
from core import BatchProcessor, ImageProcessor, ModelManager, VideoProcessor
from utils.theme_utils import (
    apply_theme,
    get_accent_color,
    list_theme_options,
    resolve_theme_file,
    theme_display_name,
)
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
        self.user_prefs.theme = apply_theme(self.user_prefs.theme)
        self.accent_color = get_accent_color(self.user_prefs.theme)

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
        self.sidebar_frame.grid_rowconfigure(6, weight=1)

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

        self._create_theme_selector()

        self.model_panel = ModelSelectionPanel(
            self.sidebar_frame,
            self.model_manager,
            accent_color=self.accent_color,
            corner_radius=10,
        )
        self.model_panel.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        self.mode_info_label = ctk.CTkLabel(
            self.sidebar_frame,
            text="Simple Mode: Single Model",
            font=ctk.CTkFont(size=11),
            text_color="gray70",
        )
        self.mode_info_label.grid(row=3, column=0, padx=20, pady=(0, 10))

        self.mode_panel = ModeSelectionPanel(
            self.sidebar_frame,
            accent_color=self.accent_color,
            corner_radius=10,
        )
        self.mode_panel.grid(row=4, column=0, padx=20, pady=10, sticky="ew")

        self.performance_monitor = PerformanceMonitor(
            self.sidebar_frame,
            accent_color=self.accent_color,
            corner_radius=10,
        )
        self.performance_monitor.grid(row=5, column=0, padx=20, pady=10, sticky="ew")

        self.settings_btn = ctk.CTkButton(
            self.sidebar_frame,
            text="Settings",
            command=self.open_settings,
            width=100,
        )
        self.settings_btn.grid(row=7, column=0, padx=20, pady=(10, 20))

    def _create_theme_selector(self):
        """Sidebar control to pick the application color theme."""
        theme_frame = ctk.CTkFrame(self.sidebar_frame, fg_color="transparent")
        theme_frame.grid(row=1, column=0, padx=20, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(
            theme_frame,
            text="Theme",
            font=ctk.CTkFont(size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 4))

        self._theme_labels = [label for label, _ in list_theme_options()]
        self._theme_files = {label: filename for label, filename in list_theme_options()}
        current_label = theme_display_name(self.user_prefs.theme)
        if current_label not in self._theme_labels:
            current_label = self._theme_labels[0]

        self.theme_var = ctk.StringVar(value=current_label)
        self.theme_menu = ctk.CTkOptionMenu(
            theme_frame,
            values=self._theme_labels,
            variable=self.theme_var,
            command=self._on_theme_selected,
        )
        self.theme_menu.pack(fill="x")

    def _on_theme_selected(self, display_name: str):
        """Persist theme choice and restart so CustomTkinter applies it everywhere."""
        new_theme = self._theme_files.get(display_name)
        if not new_theme or new_theme == self.user_prefs.theme:
            return

        if messagebox.askyesno(
            "Theme changed",
            f"Switch to {display_name}?\n\nReadySR will restart to apply the new theme.",
            parent=self,
        ):
            self.user_prefs.theme = resolve_theme_file(new_theme)
            save_user_preferences(self.user_prefs)
            self._restart_application()
        else:
            self.theme_var.set(theme_display_name(self.user_prefs.theme))

    def _restart_application(self):
        """Relaunch the process with the same arguments."""
        self.save_user_preferences()
        if hasattr(self, "performance_monitor"):
            self.performance_monitor.stop_monitoring()
        python = sys.executable
        os.execv(python, [python, *sys.argv])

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
            accent_color=self.accent_color,
            corner_radius=10,
        )
        self.control_panel.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))

        self.progress_panel = ProgressPanel(
            self.main_frame,
            accent_color=self.accent_color,
            corner_radius=10,
        )
        self.progress_panel.grid(row=1, column=0, sticky="nsew", padx=20, pady=(10, 20))

    def setup_callbacks(self):
        """Setup callbacks between components."""
        self.model_panel.set_callbacks(
            on_model_loaded=self.on_model_loaded,
            on_model_selected=self.on_model_selected,
            on_progress=self.progress_panel.update_progress,
        )

        self.mode_panel.set_callback(on_mode_changed=self.control_panel.set_processing_mode)

        self.control_panel.set_callbacks(
            on_progress=self.progress_panel.update_progress,
            on_preview=self._on_live_preview,
            on_input_preview=self.progress_panel.show_input_preview,
        )

        self.control_panel.model_panel = self.model_panel
        self.control_panel.mode_panel = self.mode_panel

    def _on_live_preview(self, frame, is_bgr: bool = False, status_text: str = ""):
        """Show processing output in the preview panel."""
        self.progress_panel.set_preview_status(status_text or "Live output preview")
        self.progress_panel.update_preview(frame, is_bgr=is_bgr)

    def on_model_selected(self):
        """Persist the user's model choice before processing."""
        selected = self.model_panel.get_selected_model_key()
        if selected:
            self.user_prefs.last_model = selected
            save_user_preferences(self.user_prefs)

    def on_model_loaded(self):
        """Handle model loaded event."""
        logger.info("Model loaded successfully")
        self.on_model_selected()

    def open_settings(self):
        """Open the settings dialog."""
        dialog = SettingsDialog(
            self,
            user_prefs=self.user_prefs,
            accent_color=self.accent_color,
            on_theme_change=self._on_settings_theme_saved,
        )
        self.wait_window(dialog)
        self.user_prefs = load_user_preferences()
        self.apply_user_preferences()

    def _on_settings_theme_saved(self, theme_file: str) -> None:
        """Restart after theme change from the settings dialog."""
        self.user_prefs.theme = theme_file
        self._restart_application()

    def apply_user_preferences(self):
        """Apply persisted user preferences to the UI."""
        import os

        last_output_dir = self.user_prefs.last_output_dir
        if last_output_dir and os.path.exists(last_output_dir):
            self.control_panel.output_directory = last_output_dir
        else:
            self.control_panel.output_directory = get_dated_output_dir()
        self.control_panel._refresh_output_label()

        self.after(200, self._auto_load_startup_model)

    def _auto_load_startup_model(self):
        """Restore last model choice (selection only; loads on Start Processing)."""
        model_key = self.user_prefs.last_model or self.model_manager.get_default_model_key()
        self.model_panel.select_model_key(model_key)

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
