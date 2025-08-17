"""File handling utilities for ReadySr - Enhanced video & images."""

import os
from pathlib import Path
from typing import List, Optional


SUPPORTED_IMAGE_FORMATS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'}
SUPPORTED_VIDEO_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def is_supported_image(file_path: str) -> bool:
    """Check if file is a supported image format."""
    return Path(file_path).suffix.lower() in SUPPORTED_IMAGE_FORMATS


def is_supported_video(file_path: str) -> bool:
    """Check if file is a supported video format."""
    return Path(file_path).suffix.lower() in SUPPORTED_VIDEO_FORMATS


def is_supported_file(file_path: str) -> bool:
    """Check if file is supported for processing."""
    return is_supported_image(file_path) or is_supported_video(file_path)


def get_output_filename(input_path: str, suffix: str = "_enhanced") -> str:
    """
    Generate output filename based on input path.
    
    Args:
        input_path: Original file path
        suffix: Suffix to add before file extension
        
    Returns:
        str: Output file path
    """
    path = Path(input_path)
    return str(path.parent / f"{path.stem}{suffix}{path.suffix}")


def ensure_directory_exists(directory: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)


def get_files_by_extension(directory: str, extensions: set) -> List[str]:
    """Get all files in directory with specified extensions."""
    files = []
    for ext in extensions:
        files.extend(Path(directory).glob(f"*{ext}"))
    return [str(f) for f in files]