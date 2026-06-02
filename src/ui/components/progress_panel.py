"""Progress and preview panel component for ReadySr."""

from __future__ import annotations

from typing import Union

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from config import ui_settings

PreviewSource = Union[Image.Image, np.ndarray]


class ProgressPanel(ctk.CTkFrame):
    """Panel for progress tracking and live preview display."""

    def __init__(self, parent, accent_color: str = "#08CB00", **kwargs):
        self.accent_color = accent_color
        super().__init__(parent, **kwargs)
        ui = ui_settings()
        self.preview_width = ui.preview_width
        self.preview_height = ui.preview_height

        self.create_widgets()

    def create_widgets(self):
        self.progress_frame = ctk.CTkFrame(self)
        self.progress_frame.pack(fill="x", padx=20, pady=10)

        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.pack(padx=20, pady=(20, 10), fill="x")
        self.progress_bar.set(0)

        self.progress_label = ctk.CTkLabel(self.progress_frame, text="Ready to process")
        self.progress_label.pack(padx=20, pady=(0, 20))

        self.preview_frame = ctk.CTkFrame(self)
        self.preview_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))

        ctk.CTkLabel(
            self.preview_frame,
            text="Preview",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(20, 4))

        self.preview_status_label = ctk.CTkLabel(
            self.preview_frame,
            text="Select a file to see a preview",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
        )
        self.preview_status_label.pack(pady=(0, 8))

        self.preview_label = ctk.CTkLabel(
            self.preview_frame,
            text="",
            width=self.preview_width,
            height=self.preview_height,
        )
        self.preview_label.pack(pady=10, expand=True)

    def update_progress(self, progress, status="Processing..."):
        """Update progress bar and status."""
        self.progress_bar.set(max(0.0, min(1.0, float(progress))))
        self.progress_label.configure(text=status)

    def _display_pil_image(self, image: Image.Image) -> None:
        """Render a PIL image in the preview area."""
        preview_size = (self.preview_width, self.preview_height)
        display = image.copy()
        display.thumbnail(preview_size, Image.Resampling.LANCZOS)
        ctk_image = ctk.CTkImage(
            light_image=display,
            dark_image=display,
            size=display.size,
        )
        self.preview_label.configure(image=ctk_image, text="")
        self.preview_label.image = ctk_image

    def update_preview(
        self,
        image_source: PreviewSource,
        *,
        is_bgr: bool = False,
        status_text: str = "",
    ) -> None:
        """
        Update preview from a video frame (BGR numpy), RGB numpy, or PIL image.
        Pass ``status_text`` to update the caption below the Preview heading.
        """
        try:
            if isinstance(image_source, Image.Image):
                image = image_source.convert("RGB")
            elif isinstance(image_source, np.ndarray):
                if is_bgr:
                    image = Image.fromarray(
                        cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB)
                    )
                else:
                    rgb = image_source
                    if rgb.ndim == 2:
                        rgb = np.stack([rgb] * 3, axis=-1)
                    image = Image.fromarray(rgb.astype(np.uint8))
            else:
                return

            self._display_pil_image(image)
            if status_text:
                self.preview_status_label.configure(text=status_text)
        except Exception as e:
            print(f"Error updating preview: {e}")

    def show_input_preview(self, file_path: str, media_type: str) -> None:
        """Show the original input (first video frame or full image)."""
        try:
            if media_type == "image":
                image = Image.open(file_path).convert("RGB")
                self.preview_status_label.configure(text="Input preview")
            else:
                cap = cv2.VideoCapture(file_path)
                if not cap.isOpened():
                    return
                ret, frame = cap.read()
                cap.release()
                if not ret:
                    return
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                self.preview_status_label.configure(text="Input preview (frame 1)")

            self._display_pil_image(image)
        except Exception as e:
            print(f"Error showing input preview: {e}")

    def set_preview_status(self, text: str) -> None:
        """Update the caption under the Preview heading."""
        self.preview_status_label.configure(text=text)

    def clear_preview(self):
        """Clear the preview display."""
        self.preview_label.configure(image="", text="")
        if hasattr(self.preview_label, "image"):
            delattr(self.preview_label, "image")
        self.preview_status_label.configure(text="Select a file to see a preview")
