"""Device detection utilities for optimal hardware acceleration in ReadySr."""

import torch


def get_optimal_device():
    """
    Detect and return the optimal device for PyTorch operations.
    
    Returns:
        str: Device string ('mps', 'cuda', or 'cpu')
    """
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def get_device_info():
    """
    Get detailed information about available devices.
    
    Returns:
        dict: Device information including availability and capabilities
    """
    info = {
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "optimal_device": get_optimal_device()
    }
    
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
    
    return info