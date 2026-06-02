"""Device detection utilities for optimal hardware acceleration in ReadySr."""

from typing import Optional

import torch


def get_optimal_device():
    """
    Detect and return the optimal device for PyTorch operations.

    Returns:
        str: Device string ('mps', 'cuda', or 'cpu')
    """
    try:
        from config import get_config

        cfg = get_config().device
        if cfg.force_cpu:
            return "cpu"
        if cfg.prefer != "auto":
            return cfg.prefer
    except Exception:
        pass

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_device_info():
    """
    Get detailed information about available devices.

    Returns:
        dict: Device information including availability and capabilities
    """
    info = {
        "mps_available": torch.backends.mps.is_available(),
        "mps_built": torch.backends.mps.is_built(),
        "cuda_available": torch.cuda.is_available(),
        "optimal_device": get_optimal_device(),
    }

    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)

    if torch.backends.mps.is_available():
        try:
            info["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
            info["mps_driver_bytes"] = torch.mps.driver_allocated_memory()
        except Exception:
            pass

    return info


def handle_mps_fallback(model, input_tensor, original_device):
    """
    Handle MPS fallback for incompatible operations.

    Args:
        model: The PyTorch model
        input_tensor: Input tensor for processing
        original_device: Original device the model was on

    Returns:
        tuple: (result_tensor, model) with model restored to original device
    """
    print("Performing CPU fallback for MPS incompatible operation...")

    # Ensure float32 — CPU does not support fp16 for most SR ops
    cpu_tensor = input_tensor.cpu().float()
    model_cpu = model.cpu()

    with torch.inference_mode():
        result = model_cpu(cpu_tensor)

    model = model.to(original_device)

    if original_device != "cpu":
        result = result.to(original_device)

    return result, model


def warmup_mps(model, input_channels: int = 3, test_size: int = 64) -> None:
    """
    Run a dummy forward pass to pre-compile Metal shaders.

    The first MPS inference is significantly slower because Metal compiles
    the compute kernels on-demand.  Running a small warmup pass before real
    processing hides that latency.

    Args:
        model: Spandrel-wrapped model already on MPS.
        input_channels: Channel count for the dummy tensor.
        test_size: Spatial size of the dummy tensor.
    """
    if not torch.backends.mps.is_available():
        return
    try:
        dummy = torch.zeros(1, input_channels, test_size, test_size, device="mps")
        with torch.inference_mode():
            _ = model(dummy)
        torch.mps.synchronize()
        del dummy
    except Exception:
        pass


def test_mps_compatibility(model, input_channels=3, test_size=32):
    """
    Test if a model is compatible with MPS backend.

    Args:
        model: PyTorch model to test
        input_channels: Number of input channels for test tensor
        test_size: Size of test tensor (test_size x test_size)

    Returns:
        bool: True if compatible, False otherwise
    """
    if not torch.backends.mps.is_available():
        return False

    try:
        test_tensor = torch.randn(1, input_channels, test_size, test_size).to("mps")
        with torch.inference_mode():
            _ = model(test_tensor)
        return True

    except NotImplementedError as e:
        if "convolution_overrideable not implemented" in str(e):
            return False
        raise
    except Exception:
        return False


def is_mps_error(error):
    """
    Check if an error is related to MPS backend incompatibility.

    Args:
        error: Exception object

    Returns:
        bool: True if it's an MPS incompatibility error
    """
    error_str = str(error).lower()
    mps_error_patterns = [
        "convolution_overrideable not implemented",
        "mps backend",
        "metal performance shaders",
    ]

    return any(pattern in error_str for pattern in mps_error_patterns)


def calculate_safe_tile_size(image_size, model_scale=4, max_memory_gb=None):
    """
    Calculate safe tile size for processing large images without running out of memory.

    Args:
        image_size: (width, height) tuple
        model_scale: Model upscaling factor
        max_memory_gb: Maximum memory to use in GB

    Returns:
        tuple: (tile_width, tile_height) for safe processing
    """
    if max_memory_gb is None:
        from config import get_config

        proc = get_config().processing
        max_memory_gb = proc.max_tile_memory_gb
        max_mps_dimension = proc.max_mps_tile_dimension
    else:
        from config import get_config

        max_mps_dimension = get_config().processing.max_mps_tile_dimension

    width, height = image_size

    channels = 3
    bytes_per_pixel = 4  # float32
    safety_factor = 1.5  # Reduced from 2.0 — actual overhead is closer to 1.5×

    def estimate_memory(tile_w, tile_h):
        input_size = tile_w * tile_h * channels * bytes_per_pixel
        output_size = (tile_w * model_scale) * (tile_h * model_scale) * channels * bytes_per_pixel
        return (input_size + output_size) * safety_factor / (1024**3)

    if width <= max_mps_dimension and height <= max_mps_dimension:
        if estimate_memory(width, height) <= max_memory_gb:
            return width, height

    max_pixels = int(
        (max_memory_gb * (1024**3))
        / (channels * bytes_per_pixel * (1 + model_scale**2) * safety_factor)
    )
    max_dimension = int(max_pixels**0.5)
    max_dimension = min(max_dimension, max_mps_dimension)

    tile_w = min(width, max_dimension)
    tile_h = min(height, max_dimension)

    # Divisible by 16 works for all common SR architectures (8 or 4 alignment)
    tile_w = (tile_w // 16) * 16
    tile_h = (tile_h // 16) * 16

    tile_w = max(tile_w, 256)
    tile_h = max(tile_h, 256)

    print(
        f"Calculated tile size: {tile_w}x{tile_h} "
        f"(estimated memory: {estimate_memory(tile_w, tile_h):.2f}GB)"
    )

    return tile_w, tile_h


def is_memory_error(error):
    """Check if an error is related to memory issues"""
    error_str = str(error).lower()
    memory_error_patterns = [
        "out of memory",
        "mps allocated",
        "tried to allocate",
        "memory allocation",
        "insufficient memory",
        "invalid buffer size",
        "buffer size:",
        "gib",
    ]

    return any(pattern in error_str for pattern in memory_error_patterns)


def set_mps_memory_limit(max_percentage=85):
    """
    Set MPS memory usage limit to prevent system lag.

    Args:
        max_percentage: Maximum percentage of GPU memory to use (default 85%)
    """
    if torch.backends.mps.is_available():
        try:
            torch.mps.set_per_process_memory_fraction(max_percentage / 100.0)
            print(f"MPS memory limit set to {max_percentage}%")
        except AttributeError:
            print("MPS memory limiting not available in this PyTorch version")
        except Exception as e:
            print(f"Could not set MPS memory limit: {e}")


def cleanup_gpu_memory(verbose: bool = False) -> None:
    """
    Release cached (but unused) GPU memory.

    Args:
        verbose: When True, print confirmation.  Keep False on hot paths
                 (per-tile / per-frame) to avoid log spam and sync overhead.
    """
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
            if verbose:
                print("MPS memory cache cleared")
        except Exception as e:
            if verbose:
                print(f"Could not clear MPS cache: {e}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if verbose:
            print("CUDA memory cache cleared")


def get_memory_info():
    """Get memory usage information for debugging."""
    info = {}

    if torch.backends.mps.is_available():
        try:
            info["mps_allocated"] = torch.mps.current_allocated_memory()
            info["mps_cached"] = torch.mps.driver_allocated_memory()
        except Exception as e:
            info["mps_error"] = str(e)

    if torch.cuda.is_available():
        info["cuda_allocated"] = torch.cuda.memory_allocated()
        info["cuda_cached"] = torch.cuda.memory_reserved()
        info["cuda_max_allocated"] = torch.cuda.max_memory_allocated()

    return info


def optimize_for_macos(mps_memory_limit_percent: Optional[float] = None) -> None:
    """
    Apply macOS-specific MPS optimizations.

    Only adjusts the MPS memory cap — does NOT halve the CPU thread count
    because CPU threads are used for pre/post-processing and the fallback path.
    """
    if mps_memory_limit_percent is None:
        try:
            from config import get_config

            mps_memory_limit_percent = get_config().processing.mps_memory_limit_percent
        except Exception:
            mps_memory_limit_percent = 85.0

    if torch.backends.mps.is_available():
        set_mps_memory_limit(mps_memory_limit_percent)
        print(f"Applied macOS optimizations (MPS memory cap: {mps_memory_limit_percent}%)")