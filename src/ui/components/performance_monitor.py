"""Performance monitor component for ReadySr."""

import customtkinter as ctk
import threading
import time
import psutil


class PerformanceMonitor(ctk.CTkFrame):
    """Panel for system performance monitoring."""
    
    def __init__(self, parent, accent_color: str = "#08CB00", **kwargs):
        self.accent_color = accent_color
        super().__init__(parent, **kwargs)

        self.monitoring = False
        self.monitor_thread = None
        
        self.create_widgets()
        
    def create_widgets(self):
        """Create the performance monitoring widgets."""
        # Title
        title_label = ctk.CTkLabel(
            self, 
            text="System Monitor", 
            font=ctk.CTkFont(size=16, weight="bold"), 
            text_color=self.accent_color
        )
        title_label.pack(pady=(10, 5))
        
        # Performance metrics
        self.cpu_label = ctk.CTkLabel(self, text="CPU: 0%")
        self.cpu_label.pack(padx=10, pady=2, anchor="w")
        
        self.memory_label = ctk.CTkLabel(self, text="Memory: 0%")
        self.memory_label.pack(padx=10, pady=2, anchor="w")
        
        self.gpu_label = ctk.CTkLabel(self, text="GPU: N/A")
        self.gpu_label.pack(padx=10, pady=(2, 10), anchor="w")
        
    def start_monitoring(self):
        """Start the performance monitoring."""
        if not self.monitoring:
            self.monitoring = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
            
    def stop_monitoring(self):
        """Stop the performance monitoring."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread = None
            
    def _monitor_loop(self):
        """Main monitoring loop."""
        while self.monitoring:
            try:
                cpu_percent = psutil.cpu_percent(interval=1)
                memory_percent = psutil.virtual_memory().percent
                
                # GPU usage monitoring
                gpu_info = self._get_gpu_info()
                
                # Update labels on main thread
                self.after(0, lambda c=cpu_percent: self.cpu_label.configure(text=f"CPU: {c:.1f}%"))
                self.after(0, lambda m=memory_percent: self.memory_label.configure(text=f"Memory: {m:.1f}%"))
                self.after(0, lambda g=gpu_info: self.gpu_label.configure(text=f"GPU: {g}"))
                
            except Exception as e:
                print(f"Performance monitoring error: {e}")
            
            time.sleep(2)
    
    def _get_gpu_info(self):
        """Get GPU usage information."""
        try:
            import torch
            if torch.backends.mps.is_available():
                # For Apple Silicon MPS
                try:
                    if hasattr(torch.mps, 'current_allocated_memory'):
                        allocated = torch.mps.current_allocated_memory()
                        if allocated > 0:
                            allocated_mb = allocated / (1024 * 1024)
                            return f"MPS: {allocated_mb:.1f}MB"
                        else:
                            return "MPS: 0%"
                    else:
                        return "MPS: 0%"
                except:
                    return "MPS: 0%"
            elif torch.cuda.is_available():
                # For CUDA
                try:
                    try:
                        import pynvml
                        pynvml.nvmlInit()
                        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                        return f"{util.gpu}%"
                    except ImportError:
                        # Fallback without pynvml
                        memory_allocated = torch.cuda.memory_allocated(0)
                        memory_cached = torch.cuda.memory_reserved(0)
                        if memory_cached > 0:
                            usage_percent = (memory_allocated / memory_cached) * 100
                            return f"{usage_percent:.1f}%"
                        else:
                            return "0%"
                except:
                    return "0%"
            else:
                return "N/A"
        except:
            return "N/A"