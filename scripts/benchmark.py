#!/usr/bin/env python3
"""Benchmark script for ReadySr - Enhanced video & images performance testing."""

import time
import torch
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.device_utils import get_optimal_device, get_device_info
from model_manager import ModelManager
from processing import ImageProcessor


def benchmark_device_performance():
    """Benchmark device capabilities."""
    print("🔍 Device Performance Benchmark")
    print("=" * 40)
    
    device_info = get_device_info()
    optimal_device = get_optimal_device()
    
    print(f"Optimal Device: {optimal_device}")
    print(f"MPS Available: {device_info['mps_available']}")
    print(f"CUDA Available: {device_info['cuda_available']}")
    
    if device_info['cuda_available']:
        print(f"CUDA Device Count: {device_info['cuda_device_count']}")
        print(f"CUDA Device Name: {device_info['cuda_device_name']}")
    
    # Test tensor operations
    print("\n📊 Tensor Operation Speed Test")
    test_tensor = torch.randn(1, 3, 512, 512)
    
    if optimal_device != "cpu":
        test_tensor = test_tensor.to(optimal_device)
        
        start_time = time.time()
        for _ in range(100):
            _ = torch.matmul(test_tensor, test_tensor.transpose(-2, -1))
        end_time = time.time()
        
        print(f"100 matrix operations on {optimal_device}: {end_time - start_time:.3f}s")
    else:
        print("CPU-only mode detected")


def benchmark_model_loading():
    """Benchmark model loading times."""
    print("\n🔄 Model Loading Benchmark")
    print("=" * 40)
    
    model_manager = ModelManager()
    
    # Test model loading if models are available
    models_dir = Path("models")
    if models_dir.exists():
        model_files = list(models_dir.glob("*.pth"))
        
        if model_files:
            test_model = model_files[0]
            print(f"Testing with: {test_model.name}")
            
            start_time = time.time()
            try:
                model_manager.load_model(str(test_model))
                end_time = time.time()
                print(f"Model loading time: {end_time - start_time:.3f}s")
            except Exception as e:
                print(f"Model loading failed: {e}")
        else:
            print("No model files found in models/ directory")
    else:
        print("Models directory not found")


def benchmark_image_processing():
    """Benchmark image processing if test images are available."""
    print("\n🖼️  Image Processing Benchmark")
    print("=" * 40)
    
    # Check for test images
    test_images_dir = Path("assets/images")
    if test_images_dir.exists():
        image_files = list(test_images_dir.glob("*.png")) + list(test_images_dir.glob("*.jpg"))
        
        if image_files:
            test_image = image_files[0]
            print(f"Testing with: {test_image.name}")
            
            processor = ImageProcessor()
            
            try:
                start_time = time.time()
                processor.process_image(str(test_image), "output_test.png")
                end_time = time.time()
                print(f"Image processing time: {end_time - start_time:.3f}s")
                
                # Clean up test output
                if Path("output_test.png").exists():
                    Path("output_test.png").unlink()
                    
            except Exception as e:
                print(f"Image processing failed: {e}")
        else:
            print("No test images found in assets/images/")
    else:
        print("Test images directory not found")


def main():
    """Run all benchmarks."""
    print("🏁 ReadySr - Enhanced video & images Benchmark Suite")
    print("=" * 50)
    
    try:
        benchmark_device_performance()
        benchmark_model_loading()
        benchmark_image_processing()
        
        print("\n✅ Benchmark completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Benchmark interrupted by user")
    except Exception as e:
        print(f"\n❌ Benchmark failed: {e}")


if __name__ == "__main__":
    main()