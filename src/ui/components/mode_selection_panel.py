"""Mode selection panel component for ReadySr."""

import json
import math
import os
import customtkinter as ctk
from typing import Callable, Optional


class ModeSelectionPanel(ctk.CTkFrame):
    """Panel for processing mode and media type selection."""
    
    def __init__(self, parent, accent_color: str = "#08CB00", **kwargs):
        self.accent_color = accent_color
        super().__init__(parent, **kwargs)

        # State variables
        self.processing_mode = "single"
        self.media_type = "image"
        
        # Callbacks
        self.on_mode_changed_callback: Optional[Callable] = None
        
        self.create_widgets()
        
    def create_widgets(self):
        """Create the mode selection widgets inside a scrollable container."""
        # Scrollable inner frame — fills the panel and scrolls when content overflows
        self._scroll = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self._scroll.pack(fill="both", expand=True)
        s = self._scroll   # shorthand

        # Title
        ctk.CTkLabel(
            s,
            text="Processing Mode",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(10, 5))

        # Processing mode selection
        self.mode_var = ctk.StringVar(value="single")

        self.single_radio = ctk.CTkRadioButton(
            s,
            text="Single File",
            variable=self.mode_var,
            value="single",
            command=self.on_mode_changed,
        )
        self.single_radio.pack(padx=10, pady=2, anchor="w")

        self.batch_radio = ctk.CTkRadioButton(
            s,
            text="Batch Processing",
            variable=self.mode_var,
            value="batch",
            command=self.on_mode_changed,
        )
        self.batch_radio.pack(padx=10, pady=(2, 10), anchor="w")

        # Media type selection
        ctk.CTkLabel(
            s,
            text="Media Type",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(5, 5))

        self.media_var = ctk.StringVar(value="image")

        self.image_radio = ctk.CTkRadioButton(
            s,
            text="Image",
            variable=self.media_var,
            value="image",
            command=self.on_media_changed,
        )
        self.image_radio.pack(padx=10, pady=2, anchor="w")

        self.video_radio = ctk.CTkRadioButton(
            s,
            text="Video",
            variable=self.media_var,
            value="video",
            command=self.on_media_changed,
        )
        self.video_radio.pack(padx=10, pady=(2, 10), anchor="w")

        # Video options frame (hidden by default, lives inside scroll container)
        self.video_options_frame = ctk.CTkFrame(s, fg_color="transparent")
        self._create_video_options()

        # Output scale selection (always visible)
        self._create_output_scale_section()

    def _create_video_options(self):
        """Create video-specific options (preset, interpolation, stabilization)."""
        frame = self.video_options_frame

        # Video Preset selector
        ctk.CTkLabel(
            frame,
            text="Video Preset",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(8, 4), anchor="w", padx=10)

        self.preset_var = ctk.StringVar(value="None")
        presets = self._load_preset_names()
        self.preset_menu = ctk.CTkOptionMenu(
            frame,
            values=["None"] + presets,
            variable=self.preset_var,
            width=180,
        )
        self.preset_menu.pack(padx=10, pady=(0, 8), anchor="w")

        # Frame Interpolation
        ctk.CTkLabel(
            frame,
            text="Frame Interpolation",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(4, 4), anchor="w", padx=10)

        self.interpolation_var = ctk.StringVar(value="Off")
        self.interpolation_menu = ctk.CTkOptionMenu(
            frame,
            values=["Off", "2x FPS", "4x FPS", "8x FPS"],
            variable=self.interpolation_var,
            width=180,
        )
        self.interpolation_menu.pack(padx=10, pady=(0, 8), anchor="w")

        # Stabilization toggle
        self.stabilize_var = ctk.BooleanVar(value=False)
        self.stabilize_check = ctk.CTkCheckBox(
            frame,
            text="Stabilize Video",
            variable=self.stabilize_var,
        )
        self.stabilize_check.pack(padx=10, pady=(4, 10), anchor="w")

    def _create_output_scale_section(self):
        """Create output scale selection (2x / 4x / 4K)."""
        s = self._scroll

        ctk.CTkLabel(
            s,
            text="Output Scale",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.accent_color,
        ).pack(pady=(8, 4))

        self.scale_var = ctk.StringVar(value="4x")

        scale_options = [
            ("2x  — faster, moderate upscale", "2x"),
            ("4x  — full native quality", "4x"),
            ("4K  — scale to ≥3840px", "4K"),
        ]
        for label, value in scale_options:
            ctk.CTkRadioButton(
                s,
                text=label,
                variable=self.scale_var,
                value=value,
                command=self._on_scale_changed,
            ).pack(padx=10, pady=2, anchor="w")

        self._scale_hint = ctk.CTkLabel(
            s,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            wraplength=220,
        )
        self._scale_hint.pack(padx=10, pady=(2, 8), anchor="w")

    def _on_scale_changed(self):
        scale = self.scale_var.get()
        hints = {
            "2x": "Output will be 2× input resolution.",
            "4x": "Output will be 4× input resolution.",
            "4K": "Output longest edge ≥3840px. Input below ~960px may show less detail.",
        }
        self._scale_hint.configure(text=hints.get(scale, ""))

    def _load_preset_names(self) -> list:
        """Load available video preset names from config/presets/."""
        presets_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
            "config", "presets",
        )
        names = []
        if os.path.isdir(presets_dir):
            for f in sorted(os.listdir(presets_dir)):
                if f.startswith("video_") and f.endswith(".json"):
                    try:
                        with open(os.path.join(presets_dir, f)) as fp:
                            data = json.load(fp)
                        names.append(data.get("name", f.replace(".json", "")))
                    except (json.JSONDecodeError, OSError):
                        names.append(f.replace(".json", ""))
        return names
        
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
        # Show/hide video options
        if self.media_type == "video":
            self.video_options_frame.pack(fill="x", padx=5, pady=(0, 5))
        else:
            self.video_options_frame.pack_forget()
        if self.on_mode_changed_callback:
            self.on_mode_changed_callback(self.processing_mode, self.media_type)
            
    def get_processing_mode(self):
        """Get current processing mode."""
        return self.processing_mode
        
    def get_media_type(self):
        """Get current media type."""
        return self.media_type

    def get_video_preset(self) -> Optional[str]:
        """Get selected video preset name, or None if 'None' selected."""
        val = self.preset_var.get()
        return val if val != "None" else None

    def get_interpolation_multiplier(self) -> int:
        """Get frame interpolation multiplier (0 = off, 2/4/8)."""
        val = self.interpolation_var.get()
        if val == "Off":
            return 0
        return int(val.replace("x FPS", ""))

    def get_stabilize_enabled(self) -> bool:
        """Get whether video stabilization is enabled."""
        return self.stabilize_var.get()

    def get_output_scale(self) -> str:
        """Return selected output scale: '2x', '4x', or '4K'."""
        return self.scale_var.get()

    def get_upscale_factor_for_path(self, input_path: str) -> int:
        """Compute integer upscale_factor based on selected scale and (for 4K) input dimensions.

        Returns 0 when the caller should use the model's native scale.
        """
        scale = self.scale_var.get()
        if scale == "2x":
            return 2
        if scale == "4x":
            return 4
        # 4K: longest edge should reach at least 3840px
        try:
            from PIL import Image
            with Image.open(input_path) as img:
                w, h = img.size
            longest = max(w, h)
            factor = math.ceil(3840 / longest)
            return max(2, min(8, factor))
        except Exception:
            return 4