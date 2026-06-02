"""Processing control panel component for ReadySr."""

import customtkinter as ctk
import numpy as np
import threading
import os
from tkinter import filedialog, messagebox
from typing import Callable, Optional

from config import get_config
from utils.file_utils import build_output_path, get_dated_output_dir


class ProcessingControlPanel(ctk.CTkFrame):
    """Panel for file selection and processing control."""
    
    def __init__(
        self,
        parent,
        model_manager,
        processors,
        accent_color: str = "#08CB00",
        **kwargs,
    ):
        self.accent_color = accent_color
        super().__init__(parent, **kwargs)

        self.model_manager = model_manager
        self.image_processor, self.video_processor, self.batch_processor = processors
        
        # State variables
        self.is_processing = False
        self.input_files = []
        self.output_directory = get_dated_output_dir()
        self.processing_mode = "single"  # single, batch
        self.media_type = "image"  # image, video
        self.last_click_time = 0  # For debouncing
        self._debounce_seconds = get_config().ui.processing_debounce_seconds
        self._default_fidelity = get_config().processing.default_fidelity
        self._max_iterations = get_config().processing.max_iterations
        self._default_iterations = get_config().processing.default_iterations

        # Callbacks
        self.on_progress_callback: Optional[Callable] = None
        self.on_preview_callback: Optional[Callable] = None
        self.on_input_preview_callback: Optional[Callable] = None

        # Set by main.py after construction
        self.mode_panel = None

        self.create_widgets()
        self._refresh_output_label()

    def _refresh_output_label(self):
        """Update the output directory label."""
        if self.output_directory:
            display_path = self.output_directory
            if len(display_path) > 50:
                display_path = "..." + display_path[-47:]
            self.output_label.configure(text=display_path)
        else:
            self.output_label.configure(text="No output directory selected")

    def create_widgets(self):
        """Create the processing control widgets."""
        # Configure grid
        self.grid_columnconfigure(1, weight=1)
        
        # File selection section
        self.select_input_btn = ctk.CTkButton(
            self, 
            text="Select Input", 
            command=self.select_input_files,
            width=120
        )
        self.select_input_btn.grid(row=0, column=0, padx=10, pady=10)
        
        self.input_label = ctk.CTkLabel(
            self, 
            text="No file selected", 
            anchor="w"
        )
        self.input_label.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        
        self.select_output_btn = ctk.CTkButton(
            self, 
            text="Select Output", 
            command=self.select_output_directory,
            width=120
        )
        self.select_output_btn.grid(row=1, column=0, padx=10, pady=10)
        
        self.output_label = ctk.CTkLabel(
            self, 
            text="No output directory selected", 
            anchor="w"
        )
        self.output_label.grid(row=1, column=1, padx=10, pady=10, sticky="ew")

        iter_frame = ctk.CTkFrame(self, fg_color="transparent")
        iter_frame.grid(row=2, column=0, columnspan=2, padx=10, pady=(4, 0), sticky="ew")
        iter_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            iter_frame,
            text="Iterations:",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

        self.iterations_var = ctk.StringVar(value=str(self._default_iterations))
        self.iterations_entry = ctk.CTkEntry(
            iter_frame,
            width=56,
            textvariable=self.iterations_var,
            justify="center",
        )
        self.iterations_entry.grid(row=0, column=1, sticky="w", padx=(8, 0))

        ctk.CTkLabel(
            iter_frame,
            text="Iter 1: upscale · Iter 2+: quality refine at full res (max 50). Preview updates after each iteration.",
            font=ctk.CTkFont(size=11),
            text_color="gray60",
            wraplength=420,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self.process_btn = ctk.CTkButton(
            self,
            text="Start Processing",
            command=self.start_processing,
            height=40,
            font=ctk.CTkFont(size=16, weight="bold"),
        )
        self.process_btn.grid(row=3, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        
    def get_iterations(self) -> int:
        """Validated iteration count (1 = single upscale pass)."""
        try:
            value = int(self.iterations_var.get().strip())
        except ValueError:
            value = self._default_iterations
        return max(1, min(self._max_iterations, value))

    def set_callbacks(self, on_progress=None, on_preview=None, on_input_preview=None):
        """Set callback functions."""
        self.on_progress_callback = on_progress
        self.on_preview_callback = on_preview
        self.on_input_preview_callback = on_input_preview

    def _notify_input_preview(self) -> None:
        if (
            self.on_input_preview_callback
            and self.processing_mode == "single"
            and self.input_files
        ):
            self.on_input_preview_callback(self.input_files[0], self.media_type)
        
    def set_processing_mode(self, mode, media_type):
        """Set processing mode and media type."""
        self.processing_mode = mode
        self.media_type = media_type
        
        if self.processing_mode == "single":
            self.select_input_btn.configure(text="Select Input")
        else:
            self.select_input_btn.configure(text="Select Files")
        
        # Clear previous selections when mode changes
        self.input_files = []
        self.input_label.configure(text="No file selected")
    
    def select_input_files(self):
        """Select input files."""
        try:
            if self.media_type == "image":
                filetypes = [("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")]
            else:
                filetypes = [("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All files", "*.*")]
            
            if self.processing_mode == "single":
                file_path = filedialog.askopenfilename(
                    title="Select Input File", 
                    filetypes=filetypes,
                    parent=self
                )
                if file_path:
                    if os.path.exists(file_path):
                        self.input_files = [file_path]
                        display_name = os.path.basename(file_path)
                        if len(display_name) > 40:
                            display_name = display_name[:37] + "..."
                        self.input_label.configure(text=display_name)
                        self._notify_input_preview()
                        print(f"Selected input file: {file_path}")
                    else:
                        messagebox.showerror("Error", "Selected file does not exist")
                else:
                    print("No file selected")
            else:
                file_paths = filedialog.askopenfilenames(
                    title="Select Input Files", 
                    filetypes=filetypes,
                    parent=self
                )
                if file_paths:
                    # Verify all files exist
                    valid_files = [f for f in file_paths if os.path.exists(f)]
                    if valid_files:
                        self.input_files = valid_files
                        self.input_label.configure(text=f"{len(valid_files)} files selected")
                        if len(valid_files) == 1:
                            self._notify_input_preview()
                        print(f"Selected {len(valid_files)} input files")
                        if len(valid_files) != len(file_paths):
                            messagebox.showwarning("Warning", f"{len(file_paths) - len(valid_files)} files were invalid and skipped")
                    else:
                        messagebox.showerror("Error", "No valid files selected")
                else:
                    print("No files selected")
        except Exception as e:
            print(f"Error selecting files: {e}")
            messagebox.showerror("Error", f"Failed to select files: {str(e)}")
    
    def select_output_directory(self):
        """Select output directory."""
        try:
            directory = filedialog.askdirectory(
                title="Select Output Directory",
                parent=self,
                mustexist=True
            )
            if directory:
                # Normalize the path and ensure it exists
                directory = os.path.abspath(directory)
                if os.path.exists(directory) and os.path.isdir(directory):
                    self.output_directory = directory
                    self._refresh_output_label()
                    print(f"Selected output directory: {directory}")
                else:
                    messagebox.showerror("Error", "Selected directory does not exist or is not accessible")
            else:
                print("No directory selected")
        except Exception as e:
            print(f"Error selecting directory: {e}")
            messagebox.showerror("Error", f"Failed to select directory: {str(e)}")
    
    def start_processing(self):
        """Start the processing with debouncing and better state management."""
        import time
        
        # Debouncing: prevent rapid clicks
        current_time = time.time()
        if current_time - self.last_click_time < self._debounce_seconds:
            return
        self.last_click_time = current_time
        
        # Disable button temporarily to prevent multiple clicks
        self.process_btn.configure(state="disabled")
        
        def enable_button_after_delay():
            time.sleep(0.5)  # Wait 0.5 seconds
            self.after(0, lambda: self.process_btn.configure(state="normal"))
        
        threading.Thread(target=enable_button_after_delay, daemon=True).start()
        
        if hasattr(self, "model_panel") and self.model_panel and self.model_panel.is_loading():
            messagebox.showwarning(
                "Please Wait",
                "A model is downloading or loading. Wait a moment, then try again.",
            )
            return

        if not self.input_files:
            messagebox.showerror("Error", "Please select input files")
            return

        if not self.output_directory:
            messagebox.showerror("Error", "Please select output directory")
            return

        if self.is_processing:
            self.stop_processing()
            return

        if hasattr(self, "model_panel") and self.model_panel:
            self.process_btn.configure(state="disabled", text="Loading model...")
            self.model_panel.prepare_for_processing(self._on_model_ready_for_processing)
            return

        messagebox.showerror("Error", "Select an upscaler model in the sidebar.")
    
    def _on_model_ready_for_processing(self, success: bool):
        """Continue after the selected model is downloaded and loaded."""
        if not success:
            self.process_btn.configure(state="normal", text="Start Processing")
            messagebox.showerror(
                "Error",
                "Could not prepare the selected model.\n"
                "Download it from the sidebar, then try again.",
            )
            return

        self.video_processor.should_stop = False
        self.batch_processor.should_stop = False

        self.is_processing = True
        self.process_btn.configure(
            text="Stop Processing",
            state="normal",
            fg_color="#FF4444",
            hover_color="#CC3333",
        )

        def process_thread():
            try:
                if self.processing_mode == "single":
                    self.process_single_file()
                else:
                    self.process_batch_files()
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Error", f"Processing failed: {str(e)}"))
            finally:
                self.after(0, self.reset_processing_state)

        threading.Thread(target=process_thread, daemon=True).start()
    
    def process_single_file(self):
        """Process a single file."""
        input_file = self.input_files[0]
        num_iterations = self.get_iterations()

        output_file = build_output_path(
            input_file,
            self.output_directory,
            media_type=self.media_type,
        )

        if self.media_type == "image":
            upscale_factor = self._get_upscale_factor(input_file)
            success = self.image_processor.process_image(
                input_file,
                output_file,
                progress_callback=self.update_progress,
                preview_callback=self.update_preview,
                fidelity=self._default_fidelity,
                num_iterations=num_iterations,
                upscale_factor=upscale_factor,
            )
        else:
            success = self.video_processor.process_video(
                input_file,
                output_file,
                progress_callback=self.update_video_progress,
                preview_callback=self.update_preview,
                num_iterations=num_iterations,
            )
        
        stopped = self.video_processor.should_stop
        if success and not stopped:
            out_path = output_file
            self.after(
                0,
                lambda p=out_path: messagebox.showinfo(
                    "Success",
                    f"Processing completed!\nOutput:\n{p}",
                ),
            )
        elif not success and not stopped:
            self.after(
                0,
                lambda: messagebox.showerror(
                    "Error",
                    "Processing finished but the output file was not saved.\n"
                    "Check the terminal log for details.",
                ),
            )
    
    def process_batch_files(self):
        """Process multiple files."""
        upscale_factor = self._get_upscale_factor()
        success = self.batch_processor.process_files(
            self.input_files,
            self.output_directory,
            progress_callback=self.update_batch_progress,
            preview_callback=self.update_preview,
            num_iterations=self.get_iterations(),
            upscale_factor=upscale_factor,
        )
        
        if success and not self.batch_processor.should_stop:
            self.after(0, lambda: messagebox.showinfo("Success", "Batch processing completed!"))
    
    def stop_processing(self):
        """Stop processing."""
        self.video_processor.stop_processing()
        self.batch_processor.stop_processing()
    
    def reset_processing_state(self):
        """Reset processing state."""
        self.is_processing = False
        # Reset button to default colors and text
        self.process_btn.configure(
            text="Start Processing", 
            state="normal",
            fg_color=(self.accent_color, self.accent_color),
            hover_color=(self.accent_color, self.accent_color),
        )
        if self.on_progress_callback:
            self.on_progress_callback(0, "Ready to process")
    
    def _schedule_on_ui(self, callback):
        """Run a UI callback on the main Tk thread (safe from worker threads)."""
        try:
            self.after(0, callback)
        except Exception as e:
            print(f"UI schedule error: {e}")

    def update_progress(self, progress):
        """Update progress bar."""
        if not self.on_progress_callback:
            return
        pct = int(progress * 100)
        self._schedule_on_ui(
            lambda: self.on_progress_callback(progress, f"Processing: {pct}%")
        )

    def update_video_progress(self, progress, status):
        """Update video processing progress."""
        if not self.on_progress_callback:
            return
        self._schedule_on_ui(lambda: self.on_progress_callback(progress, status))

    def update_batch_progress(self, progress, status):
        """Update batch processing progress."""
        if not self.on_progress_callback:
            return
        self._schedule_on_ui(lambda: self.on_progress_callback(progress, status))

    def update_preview(self, frame, *, status_text: str = ""):
        """Update preview (PIL RGB image or OpenCV BGR frame) on the main thread."""
        if not self.on_preview_callback:
            return
        from PIL import Image

        if isinstance(frame, Image.Image):
            snapshot = np.array(frame.convert("RGB"))
            is_bgr = False
        else:
            snapshot = frame.copy()
            is_bgr = True

        captured_status = status_text

        def on_main():
            if self.on_preview_callback:
                self.on_preview_callback(snapshot, is_bgr=is_bgr, status_text=captured_status)

        self._schedule_on_ui(on_main)
    
    def _get_upscale_factor(self, input_path: Optional[str] = None) -> int:
        """Return upscale_factor from the current Output Scale selection (0 = native)."""
        if self.mode_panel is None:
            return 0
        try:
            path = input_path or (self.input_files[0] if self.input_files else "")
            return self.mode_panel.get_upscale_factor_for_path(path)
        except Exception:
            return 0

    def get_input_files(self):
        """Get selected input files."""
        return self.input_files.copy()
    
    def get_output_directory(self):
        """Get selected output directory."""
        return self.output_directory