"""Processing control panel component for ReadySr."""

import customtkinter as ctk
import threading
import os
from tkinter import filedialog, messagebox
from typing import Callable, Optional

from config import get_config
from utils.file_utils import build_output_path, get_dated_output_dir


class ProcessingControlPanel(ctk.CTkFrame):
    """Panel for file selection and processing control."""
    
    def __init__(self, parent, model_manager, processors, **kwargs):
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
        
        # Callbacks
        self.on_progress_callback: Optional[Callable] = None
        self.on_preview_callback: Optional[Callable] = None
        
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
        
        # Process button
        self.process_btn = ctk.CTkButton(
            self, 
            text="Start Processing", 
            command=self.start_processing,
            height=40,
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.process_btn.grid(row=2, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        
    def set_callbacks(self, on_progress=None, on_preview=None):
        """Set callback functions."""
        self.on_progress_callback = on_progress
        self.on_preview_callback = on_preview
        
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
        
        # Check if model is loading
        if hasattr(self, 'model_panel') and self.model_panel and self.model_panel.is_loading():
            messagebox.showwarning("Please Wait", "Model is still loading. Please wait a moment and try again.")
            return
            
        if not self.model_manager.is_model_loaded():
            messagebox.showerror("Error", "Please select and load a model first.\\n\\n1. Choose a model from the dropdown\\n2. Click 'Download Model' if needed\\n3. Wait for loading to complete")
            return
        
        if not self.input_files:
            messagebox.showerror("Error", "Please select input files")
            return
        
        if not self.output_directory:
            messagebox.showerror("Error", "Please select output directory")
            return
        
        if self.is_processing:
            # Stop processing
            self.stop_processing()
            return
        
        self.is_processing = True
        self.process_btn.configure(text="Stop Processing", fg_color="#FF4444", hover_color="#CC3333")
        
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

        output_file = build_output_path(
            input_file,
            self.output_directory,
            media_type=self.media_type,
        )

        if self.media_type == "image":
            success = self.image_processor.process_image(
                input_file,
                output_file,
                progress_callback=self.update_progress,
                fidelity=self._default_fidelity,
            )
        else:
            success = self.video_processor.process_video(
                input_file, output_file,
                progress_callback=self.update_video_progress,
                preview_callback=self.update_preview
            )
        
        if success and not self.video_processor.should_stop:
            self.after(0, lambda: messagebox.showinfo("Success", f"Processing completed!\\nOutput: {output_file}"))
    
    def process_batch_files(self):
        """Process multiple files."""
        success = self.batch_processor.process_files(
            self.input_files, self.output_directory,
            progress_callback=self.update_batch_progress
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
            fg_color=("#08CB00", "#08CB00"),
            hover_color=("#08CB00", "#08CB00")
        )
        if self.on_progress_callback:
            self.on_progress_callback(0, "Ready to process")
    
    def update_progress(self, progress):
        """Update progress bar."""
        if self.on_progress_callback:
            self.on_progress_callback(progress, f"Processing: {int(progress*100)}%")
    
    def update_video_progress(self, progress, status):
        """Update video processing progress."""
        if self.on_progress_callback:
            self.on_progress_callback(progress, status)
    
    def update_batch_progress(self, progress, status):
        """Update batch processing progress."""
        if self.on_progress_callback:
            self.on_progress_callback(progress, status)
    
    def update_preview(self, frame):
        """Update preview image."""
        if self.on_preview_callback:
            self.on_preview_callback(frame)
    
    def get_input_files(self):
        """Get selected input files."""
        return self.input_files.copy()
    
    def get_output_directory(self):
        """Get selected output directory."""
        return self.output_directory