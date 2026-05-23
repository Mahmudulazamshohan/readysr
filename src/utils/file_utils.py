"""File handling utilities for ReadySr - Enhanced video & images."""

import os
import random
import string
from datetime import date
from pathlib import Path
from typing import List, Optional

OUTPUTS_DIR_NAME = "outputs"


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


def get_project_root() -> Path:
    """Return the ReadySR repository root."""
    from paths import get_project_root as _root
    return _root()


def get_outputs_root() -> Path:
    """Return outputs/ at project root, creating it if missing."""
    from paths import get_outputs_root as _outputs
    return _outputs()


def get_dated_output_dir(for_date: Optional[date] = None) -> str:
    """
    Return outputs/YYYY-MM-DD/ and ensure the directory exists.

    All enhanced files should be written under this path (one folder per day).
    """
    day = for_date or date.today()
    dated_dir = get_outputs_root() / day.isoformat()
    dated_dir.mkdir(parents=True, exist_ok=True)
    return str(dated_dir)


def generate_random_string(length: int = 6) -> str:
    """Generate a random string of specified length."""
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))


def get_output_filename(input_path: str, suffix: str = "_enhanced") -> str:
    """
    Generate output filename based on input path with random text + 'upscaled'.
    Ensures no file overwrites by making filenames unique.
    
    Args:
        input_path: Original file path
        suffix: Legacy parameter (ignored, kept for compatibility)
        
    Returns:
        str: Output file path with format: originalname_randomtext_upscaled.ext
    """
    path = Path(input_path)
    
    # Generate unique filename with random text + upscaled
    while True:
        random_text = generate_random_string(6)
        new_filename = f"{path.stem}_{random_text}_upscaled{path.suffix}"
        output_path = path.parent / new_filename
        
        # Check if file already exists, if not, return this path
        if not output_path.exists():
            return str(output_path)
        
        # If file exists, generate a new random string (very unlikely but safe)


def get_output_filename_with_directory(
    input_path: str,
    output_directory: Optional[str] = None,
    *,
    use_dated_outputs: bool = True,
) -> str:
    """
    Generate output filename in a directory with random text + 'upscaled'.

    If output_directory is None and use_dated_outputs is True, uses outputs/YYYY-MM-DD/.
    """
    input_path_obj = Path(input_path)
    if output_directory:
        output_dir = Path(output_directory)
    elif use_dated_outputs:
        output_dir = Path(get_dated_output_dir())
    else:
        output_dir = input_path_obj.parent

    ensure_directory_exists(str(output_dir))

    while True:
        random_text = generate_random_string(6)
        new_filename = f"{input_path_obj.stem}_{random_text}_upscaled{input_path_obj.suffix}"
        output_path = output_dir / new_filename
        if not output_path.exists():
            return str(output_path)


def build_output_path(
    input_path: str,
    output_directory: Optional[str] = None,
    *,
    media_type: str = "image",
) -> str:
    """
    Build a full output file path under outputs/YYYY-MM-DD/ (or output_directory).

    Args:
        input_path: Source file path
        output_directory: Override directory; defaults to today's dated outputs folder
        media_type: 'image' or 'video' (videos always use .mp4 extension)
    """
    input_path_obj = Path(input_path)
    out_dir = output_directory or get_dated_output_dir()
    ensure_directory_exists(out_dir)

    suffix = input_path_obj.suffix if media_type == "image" else ".mp4"
    base_name = f"{input_path_obj.stem}_upscaled{suffix}"

    candidate = Path(out_dir) / base_name
    if not candidate.exists():
        return str(candidate)

    return get_output_filename_with_directory(
        str(input_path_obj.with_suffix(suffix)),
        out_dir,
        use_dated_outputs=False,
    )


def ensure_directory_exists(directory: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)


def get_files_by_extension(directory: str, extensions: set) -> List[str]:
    """Get all files in directory with specified extensions."""
    files = []
    for ext in extensions:
        files.extend(Path(directory).glob(f"*{ext}"))
    return [str(f) for f in files]