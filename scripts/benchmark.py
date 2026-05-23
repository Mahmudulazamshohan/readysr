#!/usr/bin/env python3
"""Benchmark script for ReadySr performance testing."""

import time
from pathlib import Path

import torch

from core import ImageProcessor, ModelManager
from utils.device_utils import get_device_info, get_optimal_device
from utils.file_utils import get_dated_output_dir


def benchmark_device_performance():
    """Benchmark device capabilities."""
    print("Device Performance Benchmark")
    print("=" * 40)

    device_info = get_device_info()
    optimal_device = get_optimal_device()

    print(f"Optimal Device: {optimal_device}")
    print(f"MPS Available: {device_info['mps_available']}")
    print(f"CUDA Available: {device_info['cuda_available']}")


def benchmark_model_loading():
    """Benchmark model loading if models are available."""
    print("\nModel Loading Benchmark")
    print("=" * 40)

    mm = ModelManager()
    models = mm.get_popular_models()
    print(f"Available models in registry: {len(models)}")


def benchmark_image_processing():
    """Benchmark image processing if test images exist."""
    print("\nImage Processing Benchmark")
    print("=" * 40)

    test_images_dir = Path(__file__).resolve().parent.parent / "assets" / "images"
    if not test_images_dir.exists():
        print("Test images directory not found")
        return

    image_files = list(test_images_dir.glob("*.png")) + list(test_images_dir.glob("*.jpg"))
    if not image_files:
        print("No test images found")
        return

    test_image = image_files[0]
    print(f"Testing with: {test_image.name}")

    mm = ModelManager()
    processor = ImageProcessor(mm)

    try:
        start_time = time.time()
        out_path = Path(get_dated_output_dir()) / "benchmark_test_upscaled.png"
        processor.process_image(str(test_image), str(out_path))
        end_time = time.time()
        print(f"Image processing time: {end_time - start_time:.3f}s")
        if out_path.exists():
            out_path.unlink()
    except Exception as e:
        print(f"Image processing skipped: {e}")


def main():
    """Run all benchmarks."""
    print(f"PyTorch version: {torch.__version__}")
    benchmark_device_performance()
    benchmark_model_loading()
    benchmark_image_processing()


if __name__ == "__main__":
    main()
