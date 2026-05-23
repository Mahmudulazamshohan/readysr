"""Image processing helper utilities."""

import numpy as np
import torch
from PIL import Image
from typing import Tuple


def pil_to_tensor(image: Image.Image, device: str = "cpu") -> torch.Tensor:
    """
    Convert PIL Image to PyTorch tensor.
    
    Args:
        image: PIL Image object
        device: Target device for tensor
        
    Returns:
        torch.Tensor: Image tensor in CHW format, range [0, 1]
    """
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array and normalize to [0, 1]
    img_array = np.array(image).astype(np.float32) / 255.0
    
    # Convert HWC to CHW format
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
    
    # Add batch dimension and move to device
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    return img_tensor


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert PyTorch tensor to PIL Image.
    
    Args:
        tensor: Image tensor in BCHW or CHW format, range [0, 1]
        
    Returns:
        PIL.Image: Converted image
    """
    # Remove batch dimension if present
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # Move to CPU and convert to numpy
    img_array = tensor.cpu().detach().numpy()
    
    # Convert CHW to HWC format
    img_array = np.transpose(img_array, (1, 2, 0))
    
    # Clamp values to [0, 1] and convert to uint8
    img_array = np.clip(img_array, 0, 1)
    img_array = (img_array * 255).astype(np.uint8)
    
    return Image.fromarray(img_array)


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """
    Get image dimensions without loading full image.
    
    Args:
        image_path: Path to image file
        
    Returns:
        Tuple[int, int]: (width, height)
    """
    with Image.open(image_path) as img:
        return img.size


def resize_image_proportional(image: Image.Image, max_size: int) -> Image.Image:
    """
    Resize image proportionally to fit within max_size.
    
    Args:
        image: PIL Image object
        max_size: Maximum dimension size
        
    Returns:
        PIL.Image: Resized image
    """
    width, height = image.size
    
    if width <= max_size and height <= max_size:
        return image
    
    if width > height:
        new_width = max_size
        new_height = int((height * max_size) / width)
    else:
        new_height = max_size
        new_width = int((width * max_size) / height)
    
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)