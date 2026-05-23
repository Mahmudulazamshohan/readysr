import os
import requests
from typing import Dict, List, Optional
import torch
from spandrel import MAIN_REGISTRY, ModelLoader, ImageModelDescriptor
from spandrel_extra_arches import EXTRA_REGISTRY
from paths import get_models_dir
from utils.device_utils import test_mps_compatibility, optimize_for_macos, cleanup_gpu_memory
try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False

# Add extra architectures
MAIN_REGISTRY.add(*EXTRA_REGISTRY)

class ModelManager:
    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = str(models_dir) if models_dir else str(get_models_dir())
        self.ensure_models_dir()
        self.available_models = {}
        self.loaded_model = None
        self.model_info = {}
        
        # Apply macOS optimizations
        optimize_for_macos()
        
    def ensure_models_dir(self):
        """Create models directory if it doesn't exist"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
    
    def get_popular_models(self) -> Dict[str, Dict]:
        """Get a curated list of popular AI models with verified URLs organized by category"""
        return {
            # Super Resolution Models
            "RealESRGAN_4x": {
                "name": "Real-ESRGAN 4x Plus",
                "description": "Official Real-ESRGAN model for general images",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                "file_name": "RealESRGAN_x4plus.pth"
            },
            "RealESRGAN_Anime": {
                "name": "Real-ESRGAN 4x Anime",
                "description": "Optimized for anime and cartoon images", 
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                "file_name": "RealESRGAN_x4plus_anime_6B.pth"
            },
            "UltraSharp_4x": {
                "name": "4x-UltraSharp",
                "description": "High quality upscaler with sharp details",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://huggingface.co/datasets/BlodyTraveler/4x-UltraSharp/resolve/main/4x-UltraSharp.pth",
                "file_name": "4x-UltraSharp.pth"
            },
            "ESRGAN_4x": {
                "name": "ESRGAN 4x",
                "description": "Classic ESRGAN model for general purpose",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://huggingface.co/databuzzword/esrgan/resolve/main/RRDB_ESRGAN_x4.pth",
                "file_name": "RRDB_ESRGAN_x4.pth"
            },
            "RealESRGAN_2x": {
                "name": "Real-ESRGAN 2x Plus", 
                "description": "Faster 2x upscaling for quick results",
                "category": "super_resolution",
                "scale": 2,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
                "file_name": "RealESRGAN_x2plus.pth"
            },
            "SwinIR_4x": {
                "name": "SwinIR 4x Real-World",
                "description": "SwinIR for real-world image super-resolution",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
                "file_name": "SwinIR_realSR_x4.pth"
            },
            "RealESRNet_4x": {
                "name": "RealESRNet 4x Plus",
                "description": "RealESRNet without GAN for cleaner upscaling",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
                "file_name": "RealESRNet_x4plus.pth"
            },
            "RealESRGAN_AnimeVideo": {
                "name": "RealESR AnimeVideo v3",
                "description": "Optimized for anime videos with temporal consistency",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
                "file_name": "realesr-animevideov3.pth"
            },
            "RealESRGAN_General": {
                "name": "RealESRGAN General v3",
                "description": "General purpose model for diverse image types",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
                "file_name": "realesr-general-x4v3.pth"
            },
            "BSRGAN": {
                "name": "BSRGAN",
                "description": "Blind super-resolution for real-world degradations",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://github.com/cszn/KAIR/releases/download/v1.0/BSRGAN.pth",
                "file_name": "BSRGAN.pth"
            },

            # Face Restoration Models
            "CodeFormer": {
                "name": "CodeFormer",
                "description": "Robust blind face restoration with codebook lookup transformer",
                "category": "face_restore",
                "scale": 1,
                "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
                "file_name": "codeformer.pth"
            },
            "GFPGAN_1_4": {
                "name": "GFPGAN v1.4",
                "description": "Real-world blind face restoration using GANs",
                "category": "face_restore",
                "scale": 1,
                "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
                "file_name": "GFPGANv1.4.pth"
            },
            "GFPGAN_1_3": {
                "name": "GFPGAN v1.3",
                "description": "Earlier GFPGAN version, good balance of speed and quality",
                "category": "face_restore",
                "scale": 1,
                "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
                "file_name": "GFPGANv1.3.pth"
            },
            "RestoreFormer": {
                "name": "RestoreFormer",
                "description": "High-quality blind face restoration from undegraded key-value pairs",
                "category": "face_restore",
                "scale": 1,
                "url": "https://github.com/wzhouxiff/RestoreFormer/releases/download/v1.0.0/RestoreFormer.ckpt",
                "file_name": "RestoreFormer.ckpt"
            },
            "RestoreFormerPlusPlus": {
                "name": "RestoreFormer++",
                "description": "SOTA real-world blind face restoration with enhanced quality and fidelity",
                "category": "face_restore",
                "scale": 1,
                "url": "https://github.com/wzhouxiff/RestoreFormerPlusPlus/releases/download/v1.0.0/RestoreFormer++.ckpt",
                "file_name": "RestoreFormerPlusPlus.ckpt"
            },
            "GPEN_BFR_512": {
                "name": "GPEN-BFR-512",
                "description": "GAN Prior Embedded Network for blind face restoration (512x512)",
                "category": "face_restore",
                "scale": 1,
                "url": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-512.pth",
                "file_name": "GPEN-BFR-512.pth"
            },
            "GPEN_BFR_256": {
                "name": "GPEN-BFR-256",
                "description": "GAN Prior Embedded Network for blind face restoration (256x256)",
                "category": "face_restore",
                "scale": 1,
                "url": "https://public-vigen-video.oss-cn-shanghai.aliyuncs.com/robin/models/GPEN-BFR-256.pth",
                "file_name": "GPEN-BFR-256.pth"
            },

            # Denoising Models
            "DnCNN_Color": {
                "name": "DnCNN Color Blind",
                "description": "Deep CNN for blind color image denoising",
                "category": "denoise",
                "scale": 1,
                "url": "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth",
                "file_name": "dncnn_color_blind.pth"
            },
            "SCUNet_Real": {
                "name": "SCUNet Real Denoising",
                "description": "Practical blind denoising via Swin-Conv-UNet",
                "category": "denoise",
                "scale": 1,
                "url": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
                "file_name": "scunet_color_real_psnr.pth"
            },
            "SCUNet_GAN": {
                "name": "SCUNet GAN",
                "description": "SCUNet with GAN for more realistic denoising",
                "category": "denoise",
                "scale": 1,
                "url": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_gan.pth",
                "file_name": "scunet_color_real_gan.pth"
            },
            "DnCNN_Gray": {
                "name": "DnCNN Grayscale Blind",
                "description": "DnCNN for grayscale image denoising",
                "category": "denoise",
                "scale": 1,
                "url": "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_gray_blind.pth",
                "file_name": "dncnn_gray_blind.pth"
            },

            # Additional Enhancement Models
            "NAFNet_SIDD": {
                "name": "NAFNet SIDD Denoising",
                "description": "State-of-the-art image denoising (already downloaded)",
                "category": "denoise",
                "scale": 1,
                "url": "https://github.com/megvii-research/NAFNet/releases/download/v1.0/NAFNet-SIDD-width64.pth",
                "file_name": "NAFNet-SIDD-width64.pth"
            },
            "FaceUpDAT": {
                "name": "4x-FaceUpDAT",
                "description": "Specialized 4x face upscaling with DAT architecture (already downloaded)",
                "category": "face_restore",
                "scale": 4,
                "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.8/4x-FaceUpDAT.pth",
                "file_name": "4x-FaceUpDAT.pth"
            }
        }
    
    def download_model(self, model_key: str, progress_callback=None) -> bool:
        """Download a model from the popular models list"""
        models = self.get_popular_models()
        if model_key not in models:
            return False
        
        model_info = models[model_key]
        file_path = os.path.join(self.models_dir, model_info["file_name"])
        
        # Skip if already downloaded
        if os.path.exists(file_path):
            print(f"Model {model_info['name']} already exists")
            return True
        
        try:
            print(f"Downloading {model_info['name']}...")
            
            # Check if it's a Google Drive URL
            if "drive.google.com" in model_info["url"]:
                if not GDOWN_AVAILABLE:
                    print("Warning: gdown not available for Google Drive downloads")
                    print("Install with: pip install gdown")
                    return False
                
                # Use gdown for Google Drive
                try:
                    gdown.download(model_info["url"], file_path, quiet=False)
                    print(f"Successfully downloaded {model_info['name']}")
                    return True
                except Exception as e:
                    print(f"gdown failed: {e}")
                    print("Trying alternative method...")
                    # Fall back to requests
            
            # Use requests with progress tracking for direct URLs
            response = requests.get(model_info["url"], stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback and total_size > 0:
                            progress = downloaded / total_size
                            progress_callback(progress)
            
            print(f"Successfully downloaded {model_info['name']}")
            return True
            
        except Exception as e:
            print(f"Failed to download {model_info['name']}: {str(e)}")
            if os.path.exists(file_path):
                os.remove(file_path)
            return False
    
    def scan_local_models(self) -> List[str]:
        """Scan for local model files"""
        model_files = []
        if os.path.exists(self.models_dir):
            for file in os.listdir(self.models_dir):
                if file.lower().endswith(('.pth', '.pt', '.ckpt', '.safetensors')):
                    model_files.append(os.path.join(self.models_dir, file))
        return model_files
    
    def load_model(self, model_path: str, device: str = "auto") -> bool:
        """Load a model using Spandrel

        Args:
            model_path: Either a full path to model file or a model key (e.g., 'RealESRGAN_4x')
            device: Device to load model on ('auto', 'cuda', 'mps', 'cpu')
        """
        try:
            # Resolve model key to file path if needed
            if not os.path.exists(model_path):
                # Check if it's a model key
                popular_models = self.get_popular_models()
                if model_path in popular_models:
                    model_info = popular_models[model_path]
                    resolved_path = os.path.join(self.models_dir, model_info['file_name'])
                    if os.path.exists(resolved_path):
                        model_path = resolved_path
                    else:
                        raise FileNotFoundError(f"Model file not found: {resolved_path}. Please download the model first.")
                else:
                    raise FileNotFoundError(f"Model not found: {model_path}")

            if device == "auto":
                from utils.device_utils import get_optimal_device

                device = get_optimal_device()
                if device == "mps":
                    print("Note: Using MPS backend with optimized fallback handling.")

            print(f"Loading model from: {model_path}")
            print(f"Using device: {device}")

            # Load model with Spandrel
            model = ModelLoader().load_from_file(model_path)
            
            # Ensure it's an image model
            if not isinstance(model, ImageModelDescriptor):
                raise ValueError("Model is not an image-to-image model")
            
            mps_compatible = None
            if device == "mps":
                model = model.to(torch.device("mps"))
                model = model.eval()

                from config import get_config

                if get_config().device.test_mps_on_load:
                    print("Testing MPS compatibility...")
                    if test_mps_compatibility(model, model.input_channels):
                        print("[OK] MPS compatibility confirmed")
                        mps_compatible = True
                    else:
                        print(
                            "INFO: Model incompatible with MPS. Switching to CPU for better performance..."
                        )
                        model = model.cpu()
                        device = "cpu"
                        mps_compatible = False
                else:
                    mps_compatible = True
            elif device == "cuda":
                model = model.cuda()
                model = model.eval()
            else:
                model = model.cpu()
                model = model.eval()
            
            # Store model and info
            self.loaded_model = model
            self.model_info = {
                "path": model_path,
                "name": os.path.basename(model_path),
                "architecture": model.architecture.name,
                "scale": model.scale,
                "input_channels": model.input_channels,
                "output_channels": model.output_channels,
                "device": device,
                "tags": getattr(model, 'tags', []),
            }
            if mps_compatible is not None:
                self.model_info["mps_compatible"] = mps_compatible
            
            print(f"Model loaded successfully!")
            print(f"Architecture: {self.model_info['architecture']}")
            print(f"Scale: {self.model_info['scale']}x")
            print(f"Channels: {self.model_info['input_channels']} -> {self.model_info['output_channels']}")
            
            return True
            
        except Exception as e:
            print(f"Failed to load model: {str(e)}")
            self.loaded_model = None
            self.model_info = {}
            return False
    
    def get_model_info(self) -> Dict:
        """Get information about the currently loaded model"""
        return self.model_info.copy()
    
    def is_model_loaded(self) -> bool:
        """Check if a model is currently loaded"""
        return self.loaded_model is not None
    
    def get_model(self) -> Optional[ImageModelDescriptor]:
        """Get the currently loaded model"""
        return self.loaded_model
    
    def unload_model(self):
        """Unload the current model"""
        self.loaded_model = None
        self.model_info = {}
        # Clean up GPU memory
        cleanup_gpu_memory()
    
    def get_models_by_category(self, category: str = None) -> Dict[str, Dict]:
        """Get models filtered by category"""
        models = self.get_popular_models()
        if category is None:
            return models
        return {k: v for k, v in models.items() if v.get("category") == category}
    
    def get_available_categories(self) -> List[str]:
        """Get list of available model categories"""
        models = self.get_popular_models()
        categories = set(model.get("category", "unknown") for model in models.values())
        return sorted(list(categories))
    
    def get_category_display_name(self, category: str) -> str:
        """Get display name for category"""
        category_names = {
            "super_resolution": "Super Resolution",
            "face_restore": "Face Restoration",
            "denoise": "Denoising",
            "deblur": "Deblurring",
            "colorize": "Colorization",
            "frame_interpolation": "Frame Interpolation",
            "video_sr": "Video Super-Resolution",
            "video_deblur": "Video Deblurring",
            "video_denoise": "Video Denoising",
            "video_face": "Video Face Restoration"
        }
        return category_names.get(category, f"{category.title()}")
    
    def get_category_description(self, category: str) -> str:
        """Get description for category"""
        descriptions = {
            "super_resolution": "Upscale images with AI for higher resolution",
            "face_restore": "Enhance and restore human faces in photos",
            "denoise": "Remove noise and grain from images",
            "deblur": "Remove motion blur and camera shake",
            "colorize": "Add realistic color to black & white images",
            "frame_interpolation": "Increase video framerate with smooth motion",
            "video_sr": "Upscale videos with temporal consistency",
            "video_deblur": "Remove motion blur from videos with temporal awareness",
            "video_denoise": "Remove noise from videos with temporal consistency",
            "video_face": "Restore faces in videos with temporal coherence"
        }
        return descriptions.get(category, f"Apply {category} processing to images")

    def estimate_memory_usage(self, model_key: str) -> Dict[str, float]:
        """Estimate GPU/CPU memory requirements for a model

        Args:
            model_key: Model key from get_popular_models()

        Returns:
            Dictionary with memory estimates in MB and recommended VRAM in GB
        """
        # Model size on disk (approximate, in MB)
        model_sizes = {
            # Super-resolution models
            'RealESRGAN_4x': 64,
            'RealESRGAN_2x': 64,
            'RealESRGAN_Anime': 65,
            'RealESRGAN_AnimeVideo': 17,
            'RealESRGAN_General': 17,
            'UltraSharp_4x': 67,
            'ESRGAN_4x': 67,
            'SwinIR_4x': 140,
            'RealESRNet_4x': 64,
            'BSRGAN': 67,

            # Face restoration models
            'CodeFormer': 376,
            'GFPGAN_1_4': 349,
            'GFPGAN_1_3': 349,
            'FaceUpDAT': 209,

            # Denoising models
            'DnCNN_Color': 5,
            'DnCNN_Gray': 5,
            'SCUNet_Real': 60,
            'SCUNet_GAN': 60,
            'NAFNet_SIDD': 68,
        }

        # Get model info if available
        model_info = self.get_popular_models().get(model_key, {})

        # Disk size (from table or estimate)
        disk_mb = model_sizes.get(model_key, 100)  # Default to 100 MB if unknown

        # Runtime memory (typically 1.5-2x model size due to buffers, etc.)
        runtime_mb = disk_mb * 1.8

        # Peak memory during inference (includes activations, typically 2.5-4x runtime)
        # This depends on input size, but we estimate for typical 1080p image
        peak_mb = runtime_mb * 2.5

        # Recommended VRAM (add safety margin)
        recommended_vram_gb = peak_mb / 1024 * 1.3  # 30% safety margin

        return {
            'disk_mb': disk_mb,
            'runtime_mb': runtime_mb,
            'peak_mb': peak_mb,
            'recommended_vram_gb': round(recommended_vram_gb, 2),
            'model_name': model_info.get('name', model_key),
            'category': model_info.get('category', 'unknown')
        }