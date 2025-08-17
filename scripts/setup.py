#!/usr/bin/env python3
"""Setup script for ReadySr - Enhanced video & images."""

import subprocess
import sys
from pathlib import Path


def check_python_version():
    """Check if Python version is 3.8 or higher."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required. Current version:", sys.version)
        sys.exit(1)
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")


def install_requirements():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        sys.exit(1)


def check_ffmpeg():
    """Check if FFmpeg is available."""
    try:
        subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT)
        print("✅ FFmpeg is available")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️  FFmpeg not found. Video processing will not work.")
        print("   Install FFmpeg: https://ffmpeg.org/download.html")


def create_directories():
    """Create necessary directories."""
    directories = ["models", "config", "assets", "test_output"]
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    print("✅ Created necessary directories")


def main():
    """Main setup function."""
    print("🚀 Setting up ReadySr - Enhanced video & images...")
    
    check_python_version()
    install_requirements()
    check_ffmpeg()
    create_directories()
    
    print("\n✅ Setup completed successfully!")
    print("Run 'python app.py' to start the application")


if __name__ == "__main__":
    main()