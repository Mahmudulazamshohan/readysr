"""Mode selection panel component for ReadySr."""

import customtkinter as ctk
from typing import Callable, Optional


class ModeSelectionPanel(ctk.CTkFrame):
    """Panel for processing mode and media type selection."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        
        # State variables
        self.processing_mode = "single"
        self.media_type = "image"
        
        # Callbacks
        self.on_mode_changed_callback: Optional[Callable] = None
        
        self.create_widgets()
        
    def create_widgets(self):
        """Create the mode selection widgets."""
        # Title
        title_label = ctk.CTkLabel(
            self, 
            text="Processing Mode", 
            font=ctk.CTkFont(size=16, weight="bold"), 
            text_color="#08CB00"
        )
        title_label.pack(pady=(10, 5))
        
        # Processing mode selection
        self.mode_var = ctk.StringVar(value="single")
        
        self.single_radio = ctk.CTkRadioButton(
            self, 
            text="Single File", 
            variable=self.mode_var, 
            value="single",
            command=self.on_mode_changed
        )
        self.single_radio.pack(padx=10, pady=2, anchor="w")
        
        self.batch_radio = ctk.CTkRadioButton(
            self, 
            text="Batch Processing", 
            variable=self.mode_var, 
            value="batch",
            command=self.on_mode_changed
        )
        self.batch_radio.pack(padx=10, pady=(2, 10), anchor="w")
        
        # Media type selection
        media_title_label = ctk.CTkLabel(
            self, 
            text="Media Type", 
            font=ctk.CTkFont(size=14, weight="bold"), 
            text_color="#08CB00"
        )
        media_title_label.pack(pady=(5, 5))
        
        self.media_var = ctk.StringVar(value="image")
        
        self.image_radio = ctk.CTkRadioButton(
            self, 
            text="Image", 
            variable=self.media_var, 
            value="image",
            command=self.on_media_changed
        )
        self.image_radio.pack(padx=10, pady=2, anchor="w")
        
        self.video_radio = ctk.CTkRadioButton(
            self, 
            text="Video", 
            variable=self.media_var, 
            value="video",
            command=self.on_media_changed
        )
        self.video_radio.pack(padx=10, pady=(2, 10), anchor="w")
        
    def set_callback(self, on_mode_changed=None):
        """Set callback function for mode changes."""
        self.on_mode_changed_callback = on_mode_changed
        
    def on_mode_changed(self):
        """Handle processing mode change."""
        self.processing_mode = self.mode_var.get()
        if self.on_mode_changed_callback:
            self.on_mode_changed_callback(self.processing_mode, self.media_type)
            
    def on_media_changed(self):
        """Handle media type change."""
        self.media_type = self.media_var.get()
        if self.on_mode_changed_callback:
            self.on_mode_changed_callback(self.processing_mode, self.media_type)
            
    def get_processing_mode(self):
        """Get current processing mode."""
        return self.processing_mode
        
    def get_media_type(self):
        """Get current media type."""
        return self.media_type