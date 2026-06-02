import os
import requests
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch
from spandrel import MAIN_REGISTRY, ModelLoader, ImageModelDescriptor
from spandrel_extra_arches import EXTRA_REGISTRY
from paths import get_models_dir
from utils.device_utils import (
    cleanup_gpu_memory,
    optimize_for_macos,
    test_mps_compatibility,
    warmup_mps,
)
try:
    import gdown
    GDOWN_AVAILABLE = True
except ImportError:
    GDOWN_AVAILABLE = False

# Add extra architectures
MAIN_REGISTRY.add(*EXTRA_REGISTRY)


@dataclass
class ProcessingPipeline:
    """All models active for a single processing run.

    sr_model is required; all others are optional.

    Execution order per frame / iteration:
      denoise → SR (iter 1 upscale) → [quality_model quality-only pass] → Topaz → face-restore
    """
    sr_model: ImageModelDescriptor
    sr_model_info: dict
    denoise_model: Optional[ImageModelDescriptor] = field(default=None)
    denoise_model_info: Optional[dict] = field(default=None)
    face_model: Optional[ImageModelDescriptor] = field(default=None)
    face_model_info: Optional[dict] = field(default=None)
    # Quality/detail model: run in quality_only mode on iterations 2+ to recover
    # texture and structure that the first SR pass may have softened.
    quality_model: Optional[ImageModelDescriptor] = field(default=None)
    quality_model_info: Optional[dict] = field(default=None)

# Curated super-resolution models shown in the UI (default first).
DEFAULT_MODEL_KEY = "NMKD_Siax_4x"
CURATED_MODEL_KEYS = (
    "NMKD_Siax_4x",
    "UltraSharpV2_4x",
    "RealESRGAN_4x",
    "RealESRGAN_2x",
    "ESRGAN_4x",
    "SwinIR_4x",
)

# Video-optimized models shown in video mode UI
CURATED_VIDEO_MODEL_KEYS = (
    "NMKD_Siax_4x",
    "RealESRGAN_Video_4x",
    "RealESRGAN_AnimeVideo_4x",
    "RealESRGAN_Video_2x",
    "SwinIR_Video_4x",
)


class ModelManager:
    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = str(models_dir) if models_dir else str(get_models_dir())
        self.ensure_models_dir()
        self.available_models = {}
        self.loaded_model = None
        self.model_info = {}
        self.pipeline: Optional[ProcessingPipeline] = None

        # Apply macOS optimizations
        optimize_for_macos()
        
    def ensure_models_dir(self):
        """Create models directory if it doesn't exist"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
    
    def get_curated_models(self) -> Dict[str, Dict]:
        """Super-resolution models offered in the download panel."""
        popular = self.get_popular_models()
        return {key: popular[key] for key in CURATED_MODEL_KEYS if key in popular}

    def get_default_model_key(self) -> str:
        return DEFAULT_MODEL_KEY

    def get_model_file_path(self, model_key: str) -> str:
        """Absolute path to a curated model file on disk."""
        model_info = self.get_popular_models().get(model_key)
        if not model_info:
            return ""
        return os.path.join(self.models_dir, model_info["file_name"])

    def is_model_downloaded(self, model_key: str) -> bool:
        path = self.get_model_file_path(model_key)
        return bool(path) and os.path.isfile(path)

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

            # 1x Quality / Detail Enhancement Models
            "SuperScale_1x": {
                "name": "1x SuperScale (SPAN)",
                "description": "Detail/quality refinement at original resolution — sharper textures, minimal artifacts. Used for quality-pass iterations.",
                "category": "quality_enhance",
                "scale": 1,
                "url": "https://github.com/Kim2091/Kim2091-Models/releases/download/1x-SuperScale/1x-SuperScale_SPAN.safetensors",
                "file_name": "1x-SuperScale_SPAN.safetensors"
            },
            "NMKD_Siax_4x": {
                "name": "4x NMKD-Siax CX (Topaz-Proteus alt)",
                "description": "Photo-realistic 4x upscaler with strong fine-detail recovery. Opensource analogue to Topaz Proteus.",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://huggingface.co/uwg/upscaler/resolve/main/ESRGAN/4x_NMKD-Siax_200k.pth",
                "file_name": "4x_NMKD-Siax_200k.pth"
            },
            "UltraSharpV2_4x": {
                "name": "4x-UltraSharpV2 (DAT2)",
                "description": "State-of-the-art 4x upscaler for photos, anime, and artwork. Use quality_only=True for a post-upscale detail pass at original resolution.",
                "category": "super_resolution",
                "scale": 4,
                "url": "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.safetensors",
                "file_name": "4x-UltraSharpV2.safetensors",
                "tags": ["photo", "anime", "artwork", "quality_pass"]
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
            },

            # Video-Optimized Super Resolution Models
            "RealESRGAN_Video_4x": {
                "name": "Real-ESRGAN x4 Video",
                "description": "RealESRGAN trained for video frames with reduced flickering",
                "category": "video_sr",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
                "file_name": "realesr-general-wdn-x4v3.pth",
                "tags": ["video", "sr", "4x", "general"]
            },
            "RealESRGAN_AnimeVideo_4x": {
                "name": "RealESR AnimeVideo v3 4x",
                "description": "Optimized for anime/cartoon video upscaling with temporal stability",
                "category": "video_sr",
                "scale": 4,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
                "file_name": "realesr-animevideov3.pth",
                "tags": ["video", "anime", "sr", "4x"]
            },
            "RealESRGAN_Video_2x": {
                "name": "Real-ESRGAN x2 Video",
                "description": "Fast 2x video upscaling with temporal consistency",
                "category": "video_sr",
                "scale": 2,
                "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
                "file_name": "RealESRGAN_x2plus.pth",
                "tags": ["video", "sr", "2x", "fast"]
            },
            "SwinIR_Video_4x": {
                "name": "SwinIR 4x (Video Quality)",
                "description": "SwinIR for highest quality video frames - slower but superior detail",
                "category": "video_sr",
                "scale": 4,
                "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
                "file_name": "SwinIR_realSR_x4.pth",
                "tags": ["video", "sr", "4x", "quality"]
            },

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
                        # Pre-compile Metal shaders so first real inference is fast
                        warmup_mps(model, input_channels=model.input_channels)
                    else:
                        print(
                            "INFO: Model incompatible with MPS. Switching to CPU for better performance..."
                        )
                        model = model.cpu()
                        device = "cpu"
                        mps_compatible = False
                else:
                    mps_compatible = True
                    warmup_mps(model, input_channels=model.input_channels)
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
            # Build a single-SR pipeline for backward compat with load_model callers
            self.pipeline = ProcessingPipeline(
                sr_model=self.loaded_model,
                sr_model_info=self.model_info,
            )
            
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
        self.pipeline = None
        cleanup_gpu_memory(verbose=True)
    
    def get_models_by_category(self, category: str = None) -> Dict[str, Dict]:
        """Get models filtered by category"""
        models = self.get_popular_models()
        if category is None:
            return models
        return {k: v for k, v in models.items() if v.get("category") == category}

    def get_video_models(self) -> Dict[str, Dict]:
        """Get video-optimized models for the video processing UI"""
        popular = self.get_popular_models()
        return {key: popular[key] for key in CURATED_VIDEO_MODEL_KEYS if key in popular}

    def get_pipeline(self) -> Optional[ProcessingPipeline]:
        """Return the active processing pipeline (SR + optional denoise/face models)."""
        return self.pipeline

    def _resolve_model_path(self, model_path: str) -> str:
        """Resolve a model key or file path to an absolute file path."""
        if os.path.exists(model_path):
            return model_path
        popular = self.get_popular_models()
        if model_path in popular:
            resolved = os.path.join(self.models_dir, popular[model_path]["file_name"])
            if os.path.exists(resolved):
                return resolved
            raise FileNotFoundError(
                f"Model '{model_path}' not downloaded. Run download first."
            )
        raise FileNotFoundError(f"Model not found: {model_path}")

    def _load_model_file(
        self, model_path: str, device: str
    ) -> Tuple[ImageModelDescriptor, dict]:
        """Load one model file and return (model, model_info). Raises on failure."""
        model = ModelLoader().load_from_file(model_path)
        if not isinstance(model, ImageModelDescriptor):
            raise ValueError(f"Not an image-to-image model: {model_path}")

        if device == "mps":
            model = model.to(torch.device("mps")).eval()
            from config import get_config
            if get_config().device.test_mps_on_load:
                if test_mps_compatibility(model, model.input_channels):
                    warmup_mps(model, input_channels=model.input_channels)
                else:
                    model = model.cpu()
                    device = "cpu"
            else:
                warmup_mps(model, input_channels=model.input_channels)
        elif device == "cuda":
            model = model.cuda().eval()
        else:
            model = model.cpu().eval()

        model_info = {
            "path": model_path,
            "name": os.path.basename(model_path),
            "architecture": model.architecture.name,
            "scale": model.scale,
            "input_channels": model.input_channels,
            "output_channels": model.output_channels,
            "device": device,
            "tags": getattr(model, "tags", []),
        }
        return model, model_info

    def load_pipeline(
        self,
        sr_path: str,
        denoise_path: Optional[str] = None,
        face_path: Optional[str] = None,
        quality_path: Optional[str] = None,
        device: str = "auto",
    ) -> bool:
        """Load SR model + optional denoise / face / quality models as a full pipeline.

        Execution order per frame:
          denoise → SR (iter 1) → quality_only pass (iters 2+) → Topaz → face-restore

        Pass model keys (e.g. 'RealESRGAN_4x') or absolute file paths.
        quality_path: model run in quality_only mode on detail iterations (iter 2+)
            to recover texture the primary SR pass may have softened.
        """
        try:
            if device == "auto":
                from utils.device_utils import get_optimal_device
                device = get_optimal_device()

            sr_model, sr_info = self._load_model_file(
                self._resolve_model_path(sr_path), device
            )

            denoise_model = denoise_info = None
            if denoise_path:
                denoise_model, denoise_info = self._load_model_file(
                    self._resolve_model_path(denoise_path), device
                )
                print(
                    f"Denoise stage: {denoise_info['architecture']} "
                    f"({denoise_info['name']})"
                )

            face_model = face_info = None
            if face_path:
                face_model, face_info = self._load_model_file(
                    self._resolve_model_path(face_path), device
                )
                print(
                    f"Face stage: {face_info['architecture']} "
                    f"({face_info['name']})"
                )

            quality_model = quality_info = None
            if quality_path:
                quality_model, quality_info = self._load_model_file(
                    self._resolve_model_path(quality_path), device
                )
                print(
                    f"Quality stage: {quality_info['architecture']} "
                    f"({quality_info['name']}) — quality-only pass on iter 2+"
                )

            self.pipeline = ProcessingPipeline(
                sr_model=sr_model,
                sr_model_info=sr_info,
                denoise_model=denoise_model,
                denoise_model_info=denoise_info,
                face_model=face_model,
                face_model_info=face_info,
                quality_model=quality_model,
                quality_model_info=quality_info,
            )
            # Keep backward-compat references pointing at the SR model
            self.loaded_model = sr_model
            self.model_info = sr_info

            stages = ["SR"]
            if denoise_model:
                stages.insert(0, "Denoise")
            if quality_model:
                stages.append("QualitySR")
            if face_model:
                stages.append("FaceRestore")
            print(f"Pipeline loaded: {' → '.join(stages)}")
            return True

        except Exception as e:
            print(f"Failed to load pipeline: {e}")
            self.pipeline = None
            self.loaded_model = None
            self.model_info = {}
            return False

