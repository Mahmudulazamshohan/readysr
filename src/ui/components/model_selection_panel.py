"""Model selection panel component for ReadySr."""

import customtkinter as ctk
import threading
from tkinter import filedialog, messagebox
from typing import Callable, Optional


class ModelSelectionPanel(ctk.CTkFrame):
    """Panel for model selection, download, and loading."""
    
    def __init__(self, parent, model_manager, **kwargs):
        super().__init__(parent, **kwargs)
        
        self.model_manager = model_manager
        self.is_model_loading = False
        
        # Callbacks
        self.on_model_loaded_callback: Optional[Callable] = None
        self.on_progress_callback: Optional[Callable] = None
        
        self.create_widgets()
        
    def create_widgets(self):
        """Create the model selection widgets."""
        # Title
        title_label = ctk.CTkLabel(
            self, 
            text="Model Selection", 
            font=ctk.CTkFont(size=16, weight="bold"), 
            text_color="#08CB00"
        )
        title_label.pack(pady=(10, 5))
        
        # Model dropdown
        self.model_var = ctk.StringVar(value="Choose a model...")
        self.model_dropdown = ctk.CTkOptionMenu(
            self,
            variable=self.model_var,
            values=list(self.model_manager.get_popular_models().keys()),
            command=self.on_model_selected
        )
        self.model_dropdown.pack(padx=10, pady=5, fill="x")
        
        # Download button
        self.download_btn = ctk.CTkButton(
            self,
            text="Download Model",
            command=self.download_model,
            state="disabled"
        )
        self.download_btn.pack(padx=10, pady=5, fill="x")
        
        # Load custom model button
        self.custom_model_btn = ctk.CTkButton(
            self,
            text="Load Custom Model",
            command=self.load_custom_model
        )
        self.custom_model_btn.pack(padx=10, pady=(5, 10), fill="x")
        
        # Model info display
        self.model_info_text = ctk.CTkTextbox(self, height=80)
        self.model_info_text.pack(padx=10, pady=(0, 10), fill="x")
        self.model_info_text.insert(
            "0.0",
            (
                "No model selected\n\n"
                "Steps to get started:\n"
                "   1. Choose a model from the dropdown\n"
                "   2. Download if needed\n"
                "   3. Wait for loading\n"
                "   4. Start processing"
            )
        )
        
    def set_callbacks(self, on_model_loaded=None, on_progress=None):
        """Set callback functions."""
        self.on_model_loaded_callback = on_model_loaded
        self.on_progress_callback = on_progress
        
    def on_model_selected(self, choice):
        """Handle model selection from dropdown."""
        if choice != "Choose a model...":
            models = self.model_manager.get_popular_models()
            model_info = models.get(choice, {})
            
            # Check if model file already exists
            import os
            model_file = os.path.join("models", model_info.get("file_name", ""))
            if os.path.exists(model_file):
                # Model already downloaded, show loading status and auto-load
                self.download_btn.configure(text="[OK] Downloaded", state="disabled")
                self.update_model_info_display(
                    f"Selected: {model_info.get('name', 'Unknown')}\n"
                    f"Description: {model_info.get('description', 'N/A')}\n"
                    f"Scale: {model_info.get('scale', 'N/A')}x\n"
                    f"Status: Loading..."
                )
                self.load_model_file(model_file)
            else:
                # Model not downloaded, show download button
                self.download_btn.configure(text="Download Model", state="normal")
                self.update_model_info_display(
                    f"Selected: {model_info.get('name', 'Unknown')}\n"
                    f"Description: {model_info.get('description', 'N/A')}\n"
                    f"Scale: {model_info.get('scale', 'N/A')}x\n"
                    f"Status: Ready to Download"
                )
    
    def download_model(self):
        """Download the selected model."""
        selected = self.model_var.get()
        if selected == "Choose a model...":
            return
        
        self.download_btn.configure(text="Downloading...", state="disabled")
        
        def download_thread():
            def progress_callback(progress):
                if self.on_progress_callback:
                    self.after(0, lambda: self.on_progress_callback(progress, f"Downloading: {int(progress*100)}%"))
            
            success = self.model_manager.download_model(selected, progress_callback)
            
            if self.on_progress_callback:
                self.after(0, lambda: self.on_progress_callback(0, "Ready to process"))
            
            if success:
                # Update button and auto-load the downloaded model
                self.after(0, lambda: self.download_btn.configure(text="[OK] Downloaded", state="disabled"))
                models = self.model_manager.get_popular_models()
                import os
                model_file = os.path.join("models", models[selected]["file_name"])
                self.after(0, lambda: self.load_model_file(model_file))
                
                # Update model info display
                model_info = models[selected]
                info_text = (
                    f"Selected: {model_info.get('name', 'Unknown')}\n"
                    f"Description: {model_info.get('description', 'N/A')}\n"
                    f"Scale: {model_info.get('scale', 'N/A')}x\n"
                    f"Status: [OK] Ready to Process"
                )
                self.after(0, lambda: self.update_model_info_display(info_text))
            else:
                self.after(0, lambda: self.download_btn.configure(text="Download Model", state="normal"))
                self.after(0, lambda: messagebox.showerror("Error", "Failed to download model"))
        
        threading.Thread(target=download_thread, daemon=True).start()
        
    def load_custom_model(self):
        """Load a custom model file."""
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
        """Load a model file."""
        self.is_model_loading = True
        
        def load_thread():
            success = self.model_manager.load_model(file_path)
            
            if success:
                info = self.model_manager.get_model_info()
                info_text = (
                    f"Model: {info.get('name', 'Unknown')}\n"
                    f"Architecture: {info.get('architecture', 'Unknown')}\n"
                    f"Scale: {info.get('scale', 'Unknown')}x\n"
                    f"Device: {info.get('device', 'Unknown')}\n"
                    f"Status: [OK] Ready to Process"
                )
                self.after(0, lambda: self.update_model_info_display(info_text))
                if self.on_progress_callback:
                    self.after(0, lambda: self.on_progress_callback(0, "Model loaded successfully! Ready to process."))
                if self.on_model_loaded_callback:
                    self.after(0, self.on_model_loaded_callback)
            else:
                self.after(0, lambda: self.update_model_info_display("Status: [ERROR] Failed to Load"))
                self.after(0, lambda: messagebox.showerror("Error", "Failed to load model"))
            
            self.is_model_loading = False
        
        threading.Thread(target=load_thread, daemon=True).start()
    
    def update_model_info_display(self, text):
        """Update the model info display."""
        self.model_info_text.delete("0.0", "end")
        self.model_info_text.insert("0.0", text)
    
    def is_loading(self):
        """Check if model is currently loading."""
        return self.is_model_loading

    def select_model_key(self, model_key: str) -> None:
        """Select a registry model key and trigger load if the file exists."""
        models = self.model_manager.get_popular_models()
        if model_key not in models:
            return
        self.model_var.set(model_key)
        self.on_model_selected(model_key)