#!/usr/bin/env python3
"""
Quick demonstration script that shows the core functionality working
"""

import os
from model_manager import ModelManager
from processing import ImageProcessor

def demo_model_download():
    """Demonstrate downloading and using a model"""
    print("\033[92m🚀 AI Super Resolution Studio - Quick Demo\033[0m")  # Green text
    print("\033[92m" + "=" * 50 + "\033[0m")
    
    # Initialize model manager
    mm = ModelManager()
    
    # Show available models
    print("\n📋 Available Models:")
    models = mm.get_popular_models()
    for key, model_info in models.items():
        print(f"  - {model_info['name']} ({model_info['scale']}x): {model_info['description']}")
    
    # For demo, we'll use the 2x model (smaller file, faster download)
    model_key = "RealESRGAN_2x"
    print(f"\n⬇️  Downloading {models[model_key]['name']}...")
    
    # Download with progress
    def progress_callback(progress):
        bar_length = 40
        filled = int(bar_length * progress)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f"\rProgress: [{bar}] {progress*100:.1f}%", end='', flush=True)
    
    success = mm.download_model(model_key, progress_callback)
    print()  # New line after progress bar
    
    if success:
        print("✅ Model downloaded successfully!")
        
        # Load the model
        model_file = os.path.join("models", models[model_key]["file_name"])
        if mm.load_model(model_file):
            print("✅ Model loaded successfully!")
            
            # Show model info
            info = mm.get_model_info()
            print(f"\n📊 Model Information:")
            print(f"  - Architecture: {info['architecture']}")
            print(f"  - Scale: {info['scale']}x")
            print(f"  - Device: {info['device']}")
            
            print("\n🎉 Demo completed successfully!")
            print("\nNext steps:")
            print("1. Run 'python modern_app.py' to start the GUI")
            print("2. Use the downloaded model to enhance your images/videos")
            return True
        else:
            print("❌ Failed to load model")
            return False
    else:
        print("❌ Failed to download model")
        return False

if __name__ == "__main__":
    try:
        demo_model_download()
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\nThis is likely due to network issues or missing dependencies.")
        print("Run 'python test_app.py' to check your setup.")