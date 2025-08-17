"""
ReadySr - Enhanced video & images
Main application using modular GUI components.
"""

import customtkinter as ctk
import json
import os

from model_manager import ModelManager
from processing import ImageProcessor, VideoProcessor, BatchProcessor

from gui.components import (
    ModelSelectionPanel,
    ProcessingControlPanel,
    ProgressPanel,
    PerformanceMonitor,
    ModeSelectionPanel
)
from gui.dialogs import SettingsDialog

# Set appearance mode and custom color theme
ctk.set_appearance_mode("dark")  # Force dark mode always
ctk.set_default_color_theme("themes/green_theme.json")  # Custom green theme


class ReadySrApp(ctk.CTk):
    """Main ReadySr application with modular components."""
    
    def __init__(self):
        super().__init__()
        
        # Force dark mode and disable switching
        ctk.set_appearance_mode("dark")
        
        # Configure main window
        self.title("ReadySr - Enhanced video & images")
        self.geometry("1200x800")
        self.minsize(1000, 600)
        
        # Initialize core components
        self.model_manager = ModelManager()
        self.image_processor = ImageProcessor(self.model_manager)
        self.video_processor = VideoProcessor(self.model_manager)
        self.batch_processor = BatchProcessor(self.model_manager)
        
        # Create GUI layout
        self.create_layout()
        self.setup_callbacks()
        self.load_settings()
        
        # Start performance monitoring
        self.performance_monitor.start_monitoring()
        
    def create_layout(self):
        """Create the main application layout."""
        # Configure grid weights
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Create sidebar
        self.create_sidebar()
        
        # Create main content area
        self.create_main_content()
        
    def create_sidebar(self):
        """Create the sidebar with controls."""
        # Main sidebar frame
        self.sidebar_frame = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)
        
        # App title
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, 
            text="ReadySr", 
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#08CB00"
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        # Model selection panel
        self.model_panel = ModelSelectionPanel(
            self.sidebar_frame, 
            self.model_manager,
            corner_radius=10
        )
        self.model_panel.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        # Processing mode panel
        self.mode_panel = ModeSelectionPanel(
            self.sidebar_frame,
            corner_radius=10
        )
        self.mode_panel.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        
        # Performance monitor panel
        self.performance_monitor = PerformanceMonitor(
            self.sidebar_frame,
            corner_radius=10
        )
        self.performance_monitor.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        
        # Settings button
        self.settings_btn = ctk.CTkButton(
            self.sidebar_frame,
            text="Settings",
            command=self.open_settings,
            width=100
        )
        self.settings_btn.grid(row=5, column=0, padx=20, pady=(10, 20))
        
    def create_main_content(self):
        """Create the main content area."""
        # Main content frame
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(2, weight=1)
        
        # Processing control panel
        self.control_panel = ProcessingControlPanel(
            self.main_frame,
            self.model_manager,
            (self.image_processor, self.video_processor, self.batch_processor),
            corner_radius=10
        )
        self.control_panel.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        
        # Progress and preview panel
        self.progress_panel = ProgressPanel(
            self.main_frame,
            corner_radius=10
        )
        self.progress_panel.grid(row=1, column=0, sticky="nsew", padx=20, pady=(10, 20))
        
    def setup_callbacks(self):
        """Setup callbacks between components."""
        # Model panel callbacks
        self.model_panel.set_callbacks(
            on_model_loaded=self.on_model_loaded,
            on_progress=self.progress_panel.update_progress
        )
        
        # Mode panel callback
        self.mode_panel.set_callback(
            on_mode_changed=self.control_panel.set_processing_mode
        )
        
        # Control panel callbacks
        self.control_panel.set_callbacks(
            on_progress=self.progress_panel.update_progress,
            on_preview=self.progress_panel.update_preview
        )
        
        # Pass model panel reference to control panel for loading check
        self.control_panel.model_panel = self.model_panel
        
    def on_model_loaded(self):
        """Handle model loaded event."""
        print("Model loaded successfully!")
        
    def open_settings(self):
        """Open the settings dialog."""
        dialog = SettingsDialog(self)
        self.wait_window(dialog)
        
    def load_settings(self):
        """Load application settings."""
        try:
            settings_path = "config/settings.json"
            if os.path.exists(settings_path):
                with open(settings_path, "r") as f:
                    settings = json.load(f)
                    
                    # Apply settings
                    last_output_dir = settings.get("last_output_dir", "")
                    if last_output_dir and os.path.exists(last_output_dir):
                        self.control_panel.output_directory = last_output_dir
                        self.control_panel.output_label.configure(text=last_output_dir)
                        
        except Exception as e:
            print(f"Error loading settings: {e}")
    
    def save_settings(self):
        """Save application settings."""
        try:
            os.makedirs("config", exist_ok=True)
            settings = {
                "last_output_dir": self.control_panel.get_output_directory()
            }
            with open("config/settings.json", "w") as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            print(f"Error saving settings: {e}")
    
    def on_closing(self):
        """Handle application closing."""
        self.save_settings()
        self.performance_monitor.stop_monitoring()
        
        # Stop any ongoing processing
        if hasattr(self.control_panel, 'stop_processing'):
            self.control_panel.stop_processing()
            
        self.destroy()


def main():
    """Main entry point."""
    app = ReadySrApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()