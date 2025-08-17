"""Settings dialog for ReadySr."""

import customtkinter as ctk
import json
import os
from tkinter import messagebox


class SettingsDialog(ctk.CTkToplevel):
    """Dialog for application settings configuration."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        
        self.parent = parent
        self.settings = self.load_settings()
        
        self.setup_window()
        self.create_widgets()
        self.load_current_settings()
        
    def setup_window(self):
        """Setup the dialog window."""
        self.title("ReadySr Settings")
        self.geometry("500x400")
        self.resizable(False, False)
        
        # Make dialog modal
        self.transient(self.parent)
        self.grab_set()
        
        # Center the dialog
        self.update_idletasks()
        x = (self.winfo_screenwidth() // 2) - (self.winfo_width() // 2)
        y = (self.winfo_screenheight() // 2) - (self.winfo_height() // 2)
        self.geometry(f"+{x}+{y}")
        
    def create_widgets(self):
        """Create the settings widgets."""
        # Title
        title_label = ctk.CTkLabel(
            self, 
            text="ReadySr Settings", 
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#08CB00"
        )
        title_label.pack(pady=(20, 10))
        
        # Settings frame
        settings_frame = ctk.CTkFrame(self)
        settings_frame.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Output directory setting
        output_frame = ctk.CTkFrame(settings_frame)
        output_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            output_frame, 
            text="Default Output Directory:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=10, pady=(10, 5))
        
        self.output_entry = ctk.CTkEntry(output_frame, placeholder_text="Auto-detect from last selection")
        self.output_entry.pack(fill="x", padx=10, pady=(0, 10))
        
        # Processing settings
        processing_frame = ctk.CTkFrame(settings_frame)
        processing_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            processing_frame, 
            text="Processing Options:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=10, pady=(10, 5))
        
        # Auto-save processed files
        self.auto_save_var = ctk.BooleanVar()
        self.auto_save_check = ctk.CTkCheckBox(
            processing_frame,
            text="Auto-save processed files",
            variable=self.auto_save_var
        )
        self.auto_save_check.pack(anchor="w", padx=10, pady=2)
        
        # Show processing notifications
        self.notifications_var = ctk.BooleanVar(value=True)
        self.notifications_check = ctk.CTkCheckBox(
            processing_frame,
            text="Show processing notifications",
            variable=self.notifications_var
        )
        self.notifications_check.pack(anchor="w", padx=10, pady=2)
        
        # Performance monitoring
        self.monitoring_var = ctk.BooleanVar(value=True)
        self.monitoring_check = ctk.CTkCheckBox(
            processing_frame,
            text="Enable performance monitoring",
            variable=self.monitoring_var
        )
        self.monitoring_check.pack(anchor="w", padx=10, pady=(2, 10))
        
        # Model settings
        model_frame = ctk.CTkFrame(settings_frame)
        model_frame.pack(fill="x", padx=20, pady=10)
        
        ctk.CTkLabel(
            model_frame, 
            text="Model Options:",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(anchor="w", padx=10, pady=(10, 5))
        
        # Auto-load last used model
        self.auto_load_model_var = ctk.BooleanVar()
        self.auto_load_model_check = ctk.CTkCheckBox(
            model_frame,
            text="Auto-load last used model on startup",
            variable=self.auto_load_model_var
        )
        self.auto_load_model_check.pack(anchor="w", padx=10, pady=(2, 10))
        
        # Buttons frame
        buttons_frame = ctk.CTkFrame(self)
        buttons_frame.pack(fill="x", padx=20, pady=(10, 20))
        
        # Cancel button
        cancel_btn = ctk.CTkButton(
            buttons_frame,
            text="Cancel",
            command=self.cancel,
            width=100
        )
        cancel_btn.pack(side="right", padx=(10, 20), pady=10)
        
        # OK button
        ok_btn = ctk.CTkButton(
            buttons_frame,
            text="OK",
            command=self.save_and_close,
            width=100
        )
        ok_btn.pack(side="right", pady=10)
        
        # Reset to defaults button
        reset_btn = ctk.CTkButton(
            buttons_frame,
            text="Reset to Defaults",
            command=self.reset_to_defaults,
            width=120
        )
        reset_btn.pack(side="left", padx=(20, 10), pady=10)
        
    def load_settings(self):
        """Load settings from file."""
        settings_path = "config/settings.json"
        default_settings = {
            "last_output_dir": "",
            "auto_save": True,
            "show_notifications": True,
            "enable_monitoring": True,
            "auto_load_model": False,
            "last_model": ""
        }
        
        try:
            if os.path.exists(settings_path):
                with open(settings_path, "r") as f:
                    settings = json.load(f)
                    # Merge with defaults for any missing keys
                    for key, value in default_settings.items():
                        if key not in settings:
                            settings[key] = value
                    return settings
            else:
                return default_settings
        except Exception as e:
            print(f"Error loading settings: {e}")
            return default_settings
            
    def load_current_settings(self):
        """Load current settings into the dialog."""
        self.output_entry.insert(0, self.settings.get("last_output_dir", ""))
        self.auto_save_var.set(self.settings.get("auto_save", True))
        self.notifications_var.set(self.settings.get("show_notifications", True))
        self.monitoring_var.set(self.settings.get("enable_monitoring", True))
        self.auto_load_model_var.set(self.settings.get("auto_load_model", False))
        
    def save_settings(self):
        """Save settings to file."""
        self.settings.update({
            "last_output_dir": self.output_entry.get(),
            "auto_save": self.auto_save_var.get(),
            "show_notifications": self.notifications_var.get(),
            "enable_monitoring": self.monitoring_var.get(),
            "auto_load_model": self.auto_load_model_var.get()
        })
        
        try:
            os.makedirs("config", exist_ok=True)
            with open("config/settings.json", "w") as f:
                json.dump(self.settings, f, indent=2)
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save settings: {e}")
            return False
            
    def reset_to_defaults(self):
        """Reset all settings to defaults."""
        self.output_entry.delete(0, "end")
        self.auto_save_var.set(True)
        self.notifications_var.set(True)
        self.monitoring_var.set(True)
        self.auto_load_model_var.set(False)
        
    def save_and_close(self):
        """Save settings and close dialog."""
        if self.save_settings():
            self.destroy()
            
    def cancel(self):
        """Cancel and close dialog without saving."""
        self.destroy()