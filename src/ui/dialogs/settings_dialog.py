"""Settings dialog for ReadySr."""

from typing import Callable, Optional

import customtkinter as ctk
from tkinter import messagebox

from config import UserPreferences, load_user_preferences, save_user_preferences
from config.loader import resolve_environment
from utils.theme_utils import (
    list_theme_options,
    resolve_theme_file,
    theme_display_name,
)


class SettingsDialog(ctk.CTkToplevel):
    """Dialog for application settings configuration."""

    def __init__(
        self,
        parent,
        user_prefs: UserPreferences = None,
        accent_color: str = "#08CB00",
        on_theme_change: Optional[Callable[[str], None]] = None,
        **kwargs,
    ):
        super().__init__(parent, **kwargs)

        self.parent = parent
        self.accent_color = accent_color
        self.on_theme_change = on_theme_change
        self.settings = user_prefs or load_user_preferences()
        self._initial_theme = self.settings.theme

        self.setup_window()
        self.create_widgets()
        self.load_current_settings()

    def setup_window(self):
        """Setup the dialog window."""
        self.title("ReadySr Settings")
        self.geometry("500x560")
        self.resizable(False, False)

        self.transient(self.parent)
        self.grab_set()

        self.update_idletasks()
        x = (self.winfo_screenwidth() // 2) - (self.winfo_width() // 2)
        y = (self.winfo_screenheight() // 2) - (self.winfo_height() // 2)
        self.geometry(f"+{x}+{y}")

    def create_widgets(self):
        """Create the settings widgets."""
        title_label = ctk.CTkLabel(
            self,
            text="ReadySr Settings",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=self.accent_color,
        )
        title_label.pack(pady=(20, 10))

        env_label = ctk.CTkLabel(
            self,
            text=f"Environment: {resolve_environment()} (set READYSR_ENV)",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
        )
        env_label.pack(pady=(0, 8))

        settings_frame = ctk.CTkFrame(self)
        settings_frame.pack(fill="both", expand=True, padx=20, pady=10)

        appearance_frame = ctk.CTkFrame(settings_frame)
        appearance_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(
            appearance_frame,
            text="Appearance:",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(10, 5))

        ctk.CTkLabel(
            appearance_frame,
            text="Color theme (restart to apply):",
            font=ctk.CTkFont(size=12),
        ).pack(anchor="w", padx=10, pady=(0, 4))

        self._theme_labels = [label for label, _ in list_theme_options()]
        self._theme_files = {label: filename for label, filename in list_theme_options()}
        current_label = theme_display_name(self.settings.theme)
        if current_label not in self._theme_labels:
            current_label = self._theme_labels[0]

        self.theme_var = ctk.StringVar(value=current_label)
        self.theme_menu = ctk.CTkOptionMenu(
            appearance_frame,
            values=self._theme_labels,
            variable=self.theme_var,
        )
        self.theme_menu.pack(fill="x", padx=10, pady=(0, 10))

        output_frame = ctk.CTkFrame(settings_frame)
        output_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(
            output_frame,
            text="Default Output Directory:",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(10, 5))

        self.output_entry = ctk.CTkEntry(
            output_frame, placeholder_text="Auto-detect from last selection"
        )
        self.output_entry.pack(fill="x", padx=10, pady=(0, 10))

        processing_frame = ctk.CTkFrame(settings_frame)
        processing_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(
            processing_frame,
            text="Processing Options:",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(10, 5))

        self.auto_save_var = ctk.BooleanVar()
        ctk.CTkCheckBox(
            processing_frame,
            text="Auto-save processed files",
            variable=self.auto_save_var,
        ).pack(anchor="w", padx=10, pady=2)

        self.notifications_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            processing_frame,
            text="Show processing notifications",
            variable=self.notifications_var,
        ).pack(anchor="w", padx=10, pady=2)

        self.monitoring_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            processing_frame,
            text="Enable performance monitoring",
            variable=self.monitoring_var,
        ).pack(anchor="w", padx=10, pady=2)

        model_frame = ctk.CTkFrame(settings_frame)
        model_frame.pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(
            model_frame,
            text="Model Options:",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(10, 5))

        self.auto_load_model_var = ctk.BooleanVar()
        ctk.CTkCheckBox(
            model_frame,
            text="Auto-load last used model on startup",
            variable=self.auto_load_model_var,
        ).pack(anchor="w", padx=10, pady=2)

        button_frame = ctk.CTkFrame(self)
        button_frame.pack(fill="x", padx=20, pady=(10, 20))

        save_btn = ctk.CTkButton(
            button_frame, text="Save", command=self.save_and_close, width=100
        )
        save_btn.pack(side="left", padx=(20, 10), pady=10)

        cancel_btn = ctk.CTkButton(
            button_frame, text="Cancel", command=self.destroy, width=100, fg_color="gray"
        )
        cancel_btn.pack(side="left", padx=10, pady=10)

        reset_btn = ctk.CTkButton(
            button_frame,
            text="Reset",
            command=self.reset_to_defaults,
            width=100,
            fg_color="transparent",
            border_width=1,
        )
        reset_btn.pack(side="left", padx=(20, 10), pady=10)

    def load_current_settings(self):
        """Load current settings into the dialog."""
        self.output_entry.insert(0, self.settings.last_output_dir)
        self.auto_save_var.set(self.settings.auto_save)
        self.notifications_var.set(self.settings.show_notifications)
        self.monitoring_var.set(self.settings.enable_monitoring)
        self.auto_load_model_var.set(self.settings.auto_load_model)

    def save_settings(self) -> bool:
        """Save settings to file."""
        self.settings.last_output_dir = self.output_entry.get().strip()
        self.settings.auto_save = self.auto_save_var.get()
        self.settings.show_notifications = self.notifications_var.get()
        self.settings.enable_monitoring = self.monitoring_var.get()
        self.settings.auto_load_model = self.auto_load_model_var.get()
        selected_label = self.theme_var.get()
        self.settings.theme = resolve_theme_file(
            self._theme_files.get(selected_label, self.settings.theme)
        )

        try:
            save_user_preferences(self.settings)
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save settings: {e}")
            return False

    def reset_to_defaults(self):
        """Reset all settings to defaults."""
        from config.user_prefs import UserPreferences

        self.settings = UserPreferences()
        self.output_entry.delete(0, "end")
        self.load_current_settings()

    def save_and_close(self):
        """Save settings and close dialog."""
        if not self.save_settings():
            return

        theme_changed = self.settings.theme != self._initial_theme
        self.destroy()

        if theme_changed and self.on_theme_change:
            self.on_theme_change(self.settings.theme)
