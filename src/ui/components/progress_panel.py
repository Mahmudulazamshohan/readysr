"""Progress and preview panel component for ReadySr."""

import customtkinter as ctk
import cv2
from PIL import Image

from config import ui_settings


class ProgressPanel(ctk.CTkFrame):
    """Panel for progress tracking and preview display."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        ui = ui_settings()
        self.preview_width = ui.preview_width
        self.preview_height = ui.preview_height

        self.create_widgets()
        
    def create_widgets(self):
        """Create the progress and preview widgets."""
        # Progress section
        self.progress_frame = ctk.CTkFrame(self)
        self.progress_frame.pack(fill="x", padx=20, pady=10)
        
        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.pack(padx=20, pady=(20, 10), fill="x")
        self.progress_bar.set(0)
        
        self.progress_label = ctk.CTkLabel(self.progress_frame, text="Ready to process")
        self.progress_label.pack(padx=20, pady=(0, 20))
        
        # Preview section
        self.preview_frame = ctk.CTkFrame(self)
        self.preview_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
        
        ctk.CTkLabel(
            self.preview_frame, 
            text="Preview", 
            font=ctk.CTkFont(size=18, weight="bold"), 
            text_color="#08CB00"
        ).pack(pady=(20, 10))
        
        self.preview_label = ctk.CTkLabel(
            self.preview_frame,
            text="No preview available",
            width=self.preview_width,
            height=self.preview_height,
        )
        self.preview_label.pack(pady=10, expand=True)
        
    def update_progress(self, progress, status="Processing..."):
        """Update progress bar and status."""
        self.progress_bar.set(progress)
        self.progress_label.configure(text=status)
        
    def update_preview(self, frame):
        """Update preview image from video frame."""
        try:
            # Convert frame to PIL Image
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Resize to fit preview area while maintaining aspect ratio
            preview_size = (self.preview_width, self.preview_height)
            image.thumbnail(preview_size, Image.Resampling.LANCZOS)
            
            # Create CTkImage for proper high-DPI scaling
            ctk_image = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
            self.preview_label.configure(image=ctk_image, text="")
            self.preview_label.image = ctk_image  # Keep reference
        except Exception as e:
            print(f"Error updating preview: {e}")
            
    def clear_preview(self):
        """Clear the preview display."""
        self.preview_label.configure(image="", text="No preview available")
        if hasattr(self.preview_label, 'image'):
            delattr(self.preview_label, 'image')