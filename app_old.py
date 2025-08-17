import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import os
import json
from PIL import Image, ImageTk
import cv2
import psutil
import time

from model_manager import ModelManager
from processing import ImageProcessor, VideoProcessor, BatchProcessor

# Set appearance mode and custom color theme
ctk.set_appearance_mode("dark")  # Force dark mode always
ctk.set_default_color_theme("themes/green_theme.json")  # Custom green theme

class ModernSuperResolutionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        # Force dark mode and disable switching
        ctk.set_appearance_mode("dark")
        
        # Configure main window
        self.title("ReadySr - Enhanced video & images")
        self.geometry("1200x800")
        self.minsize(1000, 600)
        
        # Initialize components
        self.model_manager = ModelManager()
        self.image_processor = ImageProcessor(self.model_manager)
        self.video_processor = VideoProcessor(self.model_manager)
        self.batch_processor = BatchProcessor(self.model_manager)
        
        # State variables
        self.is_processing = False
        self.is_model_loading = False
        self.input_files = []
        self.output_directory = ""
        self.processing_mode = "single"  # single, batch
        self.media_type = "image"  # image, video
        
        # Create GUI
        self.create_layout()
        self.load_settings()
        
        # Start performance monitor
        self.start_performance_monitor()
        
    def create_layout(self):
        """Create the main application layout"""
        # Configure grid weight
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        # Create sidebar
        self.create_sidebar()
        
        # Create main content area
        self.create_main_content()
        
    def create_sidebar(self):
        """Create the sidebar with model and settings"""
        self.sidebar_frame = ctk.CTkFrame(self, width=300, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)
        
        # App title
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, 
            text="ReadySr", 
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#08CB00"  # Green accent for title
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))
        
        # Model selection section
        self.model_section = ctk.CTkFrame(self.sidebar_frame)
        self.model_section.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        ctk.CTkLabel(self.model_section, text="Model Selection", font=ctk.CTkFont(size=16, weight="bold"), text_color="#08CB00").pack(pady=(10, 5))
        
        # Popular models dropdown
        self.model_var = ctk.StringVar(value="Choose a model...")
        self.model_dropdown = ctk.CTkOptionMenu(
            self.model_section,
            variable=self.model_var,
            values=list(self.model_manager.get_popular_models().keys()),
            command=self.on_model_selected
        )
        self.model_dropdown.pack(padx=10, pady=5, fill="x")
        
        # Download button
        self.download_btn = ctk.CTkButton(
            self.model_section,
            text="Download Model",
            command=self.download_model,
            state="disabled"
        )
        self.download_btn.pack(padx=10, pady=5, fill="x")
        
        # Load custom model
        self.custom_model_btn = ctk.CTkButton(
            self.model_section,
            text="Load Custom Model",
            command=self.load_custom_model
        )
        self.custom_model_btn.pack(padx=10, pady=(5, 10), fill="x")
        
        # Model info
        self.model_info_text = ctk.CTkTextbox(self.model_section, height=80)
        self.model_info_text.pack(padx=10, pady=(0, 10), fill="x")
        self.model_info_text.insert("0.0", "No model selected\n\n1. Choose a model from dropdown\n2. Download if needed\n3. Wait for loading\n4. Start processing!")
        
        # Processing mode section
        self.mode_section = ctk.CTkFrame(self.sidebar_frame)
        self.mode_section.grid(row=2, column=0, padx=20, pady=10, sticky="ew")
        
        ctk.CTkLabel(self.mode_section, text="Processing Mode", font=ctk.CTkFont(size=16, weight="bold"), text_color="#08CB00").pack(pady=(10, 5))
        
        # Mode selection
        self.mode_var = ctk.StringVar(value="single")
        
        self.single_radio = ctk.CTkRadioButton(
            self.mode_section, text="Single File", 
            variable=self.mode_var, value="single",
            command=self.on_mode_changed
        )
        self.single_radio.pack(padx=10, pady=2, anchor="w")
        
        self.batch_radio = ctk.CTkRadioButton(
            self.mode_section, text="Batch Processing", 
            variable=self.mode_var, value="batch",
            command=self.on_mode_changed
        )
        self.batch_radio.pack(padx=10, pady=(2, 10), anchor="w")
        
        # Media type selection
        ctk.CTkLabel(self.mode_section, text="Media Type", font=ctk.CTkFont(size=14, weight="bold"), text_color="#08CB00").pack(pady=(5, 5))
        
        self.media_var = ctk.StringVar(value="image")
        
        self.image_radio = ctk.CTkRadioButton(
            self.mode_section, text="Image", 
            variable=self.media_var, value="image"
        )
        self.image_radio.pack(padx=10, pady=2, anchor="w")
        
        self.video_radio = ctk.CTkRadioButton(
            self.mode_section, text="Video", 
            variable=self.media_var, value="video"
        )
        self.video_radio.pack(padx=10, pady=(2, 10), anchor="w")
        
        # Performance monitor
        self.perf_section = ctk.CTkFrame(self.sidebar_frame)
        self.perf_section.grid(row=3, column=0, padx=20, pady=10, sticky="ew")
        
        ctk.CTkLabel(self.perf_section, text="System Monitor", font=ctk.CTkFont(size=16, weight="bold"), text_color="#08CB00").pack(pady=(10, 5))
        
        self.cpu_label = ctk.CTkLabel(self.perf_section, text="CPU: 0%")
        self.cpu_label.pack(padx=10, pady=2, anchor="w")
        
        self.memory_label = ctk.CTkLabel(self.perf_section, text="Memory: 0%")
        self.memory_label.pack(padx=10, pady=2, anchor="w")
        
        self.gpu_label = ctk.CTkLabel(self.perf_section, text="GPU: N/A")
        self.gpu_label.pack(padx=10, pady=(2, 10), anchor="w")
        
    def create_main_content(self):
        """Create the main content area"""
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=(0, 20), pady=20)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(2, weight=1)
        
        # Control panel
        self.control_panel = ctk.CTkFrame(self.main_frame)
        self.control_panel.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))
        self.control_panel.grid_columnconfigure(1, weight=1)
        
        # File selection
        self.select_input_btn = ctk.CTkButton(
            self.control_panel, text="Select Input", 
            command=self.select_input_files,
            width=120
        )
        self.select_input_btn.grid(row=0, column=0, padx=10, pady=10)
        
        self.input_label = ctk.CTkLabel(
            self.control_panel, text="No file selected", 
            anchor="w"
        )
        self.input_label.grid(row=0, column=1, padx=10, pady=10, sticky="ew")
        
        self.select_output_btn = ctk.CTkButton(
            self.control_panel, text="Select Output", 
            command=self.select_output_directory,
            width=120
        )
        self.select_output_btn.grid(row=1, column=0, padx=10, pady=10)
        
        self.output_label = ctk.CTkLabel(
            self.control_panel, text="No output directory selected", 
            anchor="w"
        )
        self.output_label.grid(row=1, column=1, padx=10, pady=10, sticky="ew")
        
        # Process button
        self.process_btn = ctk.CTkButton(
            self.control_panel, text="Start Processing", 
            command=self.start_processing,
            height=40,
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.process_btn.grid(row=2, column=0, columnspan=2, padx=10, pady=10, sticky="ew")
        
        # Progress section
        self.progress_frame = ctk.CTkFrame(self.main_frame)
        self.progress_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=10)
        
        self.progress_bar = ctk.CTkProgressBar(self.progress_frame)
        self.progress_bar.pack(padx=20, pady=(20, 10), fill="x")
        self.progress_bar.set(0)
        
        self.progress_label = ctk.CTkLabel(self.progress_frame, text="Ready to process")
        self.progress_label.pack(padx=20, pady=(0, 20))
        
        # Preview section
        self.preview_frame = ctk.CTkFrame(self.main_frame)
        self.preview_frame.grid(row=2, column=0, sticky="nsew", padx=20, pady=(10, 20))
        
        ctk.CTkLabel(self.preview_frame, text="Preview", font=ctk.CTkFont(size=18, weight="bold"), text_color="#08CB00").pack(pady=(20, 10))
        
        self.preview_label = ctk.CTkLabel(
            self.preview_frame, 
            text="No preview available",
            width=640, height=360
        )
        self.preview_label.pack(pady=10, expand=True)
        
    def on_model_selected(self, choice):
        """Handle model selection from dropdown"""
        if choice != "Choose a model...":
            models = self.model_manager.get_popular_models()
            model_info = models.get(choice, {})
            
            # Check if model file already exists
            model_file = os.path.join("models", model_info.get("file_name", ""))
            if os.path.exists(model_file):
                # Model already downloaded, show loading status and auto-load
                self.download_btn.configure(text="✅ Downloaded", state="disabled")
                self.update_model_info_display(f"Selected: {model_info.get('name', 'Unknown')}\n"
                                             f"Description: {model_info.get('description', 'N/A')}\n"
                                             f"Scale: {model_info.get('scale', 'N/A')}x\n"
                                             f"Status: Loading...")
                self.load_model_file(model_file)
            else:
                # Model not downloaded, show download button
                self.download_btn.configure(text="Download Model", state="normal")
                self.update_model_info_display(f"Selected: {model_info.get('name', 'Unknown')}\n"
                                             f"Description: {model_info.get('description', 'N/A')}\n"
                                             f"Scale: {model_info.get('scale', 'N/A')}x\n"
                                             f"Status: Ready to Download")
        
    def download_model(self):
        """Download the selected model"""
        selected = self.model_var.get()
        if selected == "Choose a model...":
            return
        
        self.download_btn.configure(text="Downloading...", state="disabled")
        
        def download_thread():
            def progress_callback(progress):
                self.after(0, lambda: self.progress_bar.set(progress))
                self.after(0, lambda: self.progress_label.configure(
                    text=f"Downloading: {int(progress*100)}%"
                ))
            
            success = self.model_manager.download_model(selected, progress_callback)
            
            self.after(0, lambda: self.progress_bar.set(0))
            self.after(0, lambda: self.progress_label.configure(text="Ready to process"))
            
            if success:
                # Update button and auto-load the downloaded model
                self.after(0, lambda: self.download_btn.configure(text="✅ Downloaded", state="disabled"))
                models = self.model_manager.get_popular_models()
                model_file = os.path.join("models", models[selected]["file_name"])
                self.after(0, lambda: self.load_model_file(model_file))
                
                # Update model info display
                model_info = models[selected]
                info_text = (f"Selected: {model_info.get('name', 'Unknown')}\n"
                           f"Description: {model_info.get('description', 'N/A')}\n"
                           f"Scale: {model_info.get('scale', 'N/A')}x\n"
                           f"Status: ✅ Ready to Process")
                self.after(0, lambda: self.update_model_info_display(info_text))
            else:
                self.after(0, lambda: self.download_btn.configure(text="Download Model", state="normal"))
                self.after(0, lambda: messagebox.showerror("Error", "Failed to download model"))
        
        threading.Thread(target=download_thread, daemon=True).start()
        
    def load_custom_model(self):
        """Load a custom model file"""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[
                ("Model files", "*.pth *.pt *.ckpt *.safetensors"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            self.load_model_file(file_path)
    
    def load_model_file(self, file_path):
        """Load a model file"""
        self.is_model_loading = True
        
        def load_thread():
            success = self.model_manager.load_model(file_path)
            
            if success:
                info = self.model_manager.get_model_info()
                info_text = (f"Model: {info.get('name', 'Unknown')}\n"
                           f"Architecture: {info.get('architecture', 'Unknown')}\n"
                           f"Scale: {info.get('scale', 'Unknown')}x\n"
                           f"Device: {info.get('device', 'Unknown')}\n"
                           f"Status: ✅ Ready to Process")
                self.after(0, lambda: self.update_model_info_display(info_text))
                self.after(0, lambda: self.progress_label.configure(text="Model loaded successfully! Ready to process."))
            else:
                self.after(0, lambda: self.update_model_info_display("Status: ❌ Failed to Load"))
                self.after(0, lambda: messagebox.showerror("Error", "Failed to load model"))
            
            self.is_model_loading = False
        
        threading.Thread(target=load_thread, daemon=True).start()
    
    def update_model_info_display(self, text):
        """Update the model info display"""
        self.model_info_text.delete("0.0", "end")
        self.model_info_text.insert("0.0", text)
    
    def on_mode_changed(self):
        """Handle processing mode change"""
        self.processing_mode = self.mode_var.get()
        if self.processing_mode == "single":
            self.select_input_btn.configure(text="Select Input")
        else:
            self.select_input_btn.configure(text="Select Files")
        
        # Clear previous selections when mode changes
        self.input_files = []
        self.input_label.configure(text="No file selected")
    
    def select_input_files(self):
        """Select input files"""
        try:
            self.media_type = self.media_var.get()
            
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
        """Select output directory"""
        try:
            # Ensure the dialog appears properly on macOS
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
                    # Show shortened path if too long
                    display_path = directory
                    if len(display_path) > 50:
                        display_path = "..." + display_path[-47:]
                    self.output_label.configure(text=display_path)
                    print(f"Selected output directory: {directory}")
                else:
                    messagebox.showerror("Error", "Selected directory does not exist or is not accessible")
            else:
                print("No directory selected")
        except Exception as e:
            print(f"Error selecting directory: {e}")
            messagebox.showerror("Error", f"Failed to select directory: {str(e)}")
    
    def start_processing(self):
        """Start the processing"""
        if self.is_model_loading:
            messagebox.showwarning("Please Wait", "Model is still loading. Please wait a moment and try again.")
            return
            
        if not self.model_manager.is_model_loaded():
            messagebox.showerror("Error", "Please select and load a model first.\n\n1. Choose a model from the dropdown\n2. Click 'Download Model' if needed\n3. Wait for loading to complete")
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
        self.process_btn.configure(text="Stop Processing")
        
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
        """Process a single file"""
        input_file = self.input_files[0]
        file_name = os.path.basename(input_file)
        name, ext = os.path.splitext(file_name)
        
        if self.media_type == "image":
            output_file = os.path.join(self.output_directory, f"{name}_upscaled{ext}")
            success = self.image_processor.process_image(
                input_file, output_file,
                progress_callback=self.update_progress
            )
        else:
            output_file = os.path.join(self.output_directory, f"{name}_upscaled.mp4")
            success = self.video_processor.process_video(
                input_file, output_file,
                progress_callback=self.update_video_progress,
                preview_callback=self.update_preview
            )
        
        if success and not self.video_processor.should_stop:
            self.after(0, lambda: messagebox.showinfo("Success", f"Processing completed!\nOutput: {output_file}"))
    
    def process_batch_files(self):
        """Process multiple files"""
        success = self.batch_processor.process_files(
            self.input_files, self.output_directory,
            progress_callback=self.update_batch_progress
        )
        
        if success and not self.batch_processor.should_stop:
            self.after(0, lambda: messagebox.showinfo("Success", "Batch processing completed!"))
    
    def stop_processing(self):
        """Stop processing"""
        self.video_processor.stop_processing()
        self.batch_processor.stop_processing()
    
    def reset_processing_state(self):
        """Reset processing state"""
        self.is_processing = False
        self.process_btn.configure(text="Start Processing")
        self.progress_bar.set(0)
        self.progress_label.configure(text="Ready to process")
    
    def update_progress(self, progress):
        """Update progress bar"""
        self.after(0, lambda: self.progress_bar.set(progress))
        self.after(0, lambda: self.progress_label.configure(text=f"Processing: {int(progress*100)}%"))
    
    def update_video_progress(self, progress, status):
        """Update video processing progress"""
        self.after(0, lambda: self.progress_bar.set(progress))
        self.after(0, lambda: self.progress_label.configure(text=status))
    
    def update_batch_progress(self, progress, status):
        """Update batch processing progress"""
        self.after(0, lambda: self.progress_bar.set(progress))
        self.after(0, lambda: self.progress_label.configure(text=status))
    
    def update_preview(self, frame):
        """Update preview image"""
        def update_ui():
            try:
                # Convert frame to PhotoImage
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                photo = ImageTk.PhotoImage(image)
                self.preview_label.configure(image=photo, text="")
                self.preview_label.image = photo  # Keep reference
            except Exception as e:
                print(f"Error updating preview: {e}")
        
        self.after(0, update_ui)
    
    def start_performance_monitor(self):
        """Start the performance monitoring thread"""
        def monitor():
            while True:
                try:
                    cpu_percent = psutil.cpu_percent(interval=1)
                    memory_percent = psutil.virtual_memory().percent
                    
                    # GPU usage monitoring
                    gpu_info = "N/A"
                    try:
                        import torch
                        if torch.backends.mps.is_available():
                            # For Apple Silicon MPS, we can't get usage percentage easily
                            # but we can show memory usage if available
                            try:
                                # Try to get MPS memory info if available
                                if hasattr(torch.mps, 'current_allocated_memory'):
                                    allocated = torch.mps.current_allocated_memory()
                                    if allocated > 0:
                                        allocated_mb = allocated / (1024 * 1024)
                                        gpu_info = f"MPS: {allocated_mb:.1f}MB"
                                    else:
                                        gpu_info = "MPS: 0%"
                                else:
                                    gpu_info = "MPS: 0%"
                            except:
                                gpu_info = "MPS: 0%"
                        elif torch.cuda.is_available():
                            # For CUDA, get GPU utilization
                            try:
                                import pynvml
                                pynvml.nvmlInit()
                                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                                gpu_info = f"GPU: {util.gpu}%"
                            except ImportError:
                                # Fallback without pynvml
                                memory_allocated = torch.cuda.memory_allocated(0)
                                memory_cached = torch.cuda.memory_reserved(0)
                                if memory_cached > 0:
                                    usage_percent = (memory_allocated / memory_cached) * 100
                                    gpu_info = f"GPU: {usage_percent:.1f}%"
                                else:
                                    gpu_info = "GPU: 0%"
                            except:
                                gpu_info = "GPU: 0%"
                        else:
                            gpu_info = "GPU: N/A"
                    except:
                        gpu_info = "GPU: N/A"
                    
                    # Update labels
                    self.after(0, lambda c=cpu_percent: self.cpu_label.configure(text=f"CPU: {c:.1f}%"))
                    self.after(0, lambda m=memory_percent: self.memory_label.configure(text=f"Memory: {m:.1f}%"))
                    self.after(0, lambda g=gpu_info: self.gpu_label.configure(text=f"GPU: {g}"))
                    
                except Exception as e:
                    print(f"Performance monitoring error: {e}")
                
                time.sleep(2)
        
        threading.Thread(target=monitor, daemon=True).start()
    
    def load_settings(self):
        """Load application settings"""
        try:
            if os.path.exists("config/settings.json"):
                with open("config/settings.json", "r") as f:
                    settings = json.load(f)
                    self.output_directory = settings.get("last_output_dir", "")
                    if self.output_directory:
                        self.output_label.configure(text=self.output_directory)
        except Exception as e:
            print(f"Error loading settings: {e}")
    
    def save_settings(self):
        """Save application settings"""
        try:
            settings = {
                "last_output_dir": self.output_directory
            }
            with open("config/settings.json", "w") as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            print(f"Error saving settings: {e}")
    
    def on_closing(self):
        """Handle application closing"""
        self.save_settings()
        self.stop_processing()
        self.destroy()

if __name__ == "__main__":
    app = ModernSuperResolutionApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()