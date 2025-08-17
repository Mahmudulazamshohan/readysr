# ReadySr - Enhanced video & images

**Transform your media with cutting-edge AI upscaling technology**

ReadySr is a powerful, user-friendly desktop application that leverages state-of-the-art artificial intelligence to enhance the quality of your images and videos. Whether you're restoring old family photos, preparing content for high-resolution displays, or improving video quality for professional use, ReadySr delivers exceptional results with just a few clicks.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Spandrel](https://img.shields.io/badge/Spandrel-0.4+-green.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 🌟 Why Choose ReadySr?

### **🎯 Quality Enhancement**
- **Advanced AI Models**: Access to dozens of specialized neural networks trained on millions of images
- **Intelligent Upscaling**: Scale images 2x, 4x, or 8x while preserving and enhancing fine details
- **Content-Aware Processing**: Different models optimized for photos, anime, art, faces, and specific content types
- **Artifact Reduction**: Automatically removes compression artifacts, noise, and blur

### **🚀 Unmatched Performance**
- **GPU Acceleration**: Full support for Apple Silicon (MPS), NVIDIA CUDA, and CPU fallback
- **Memory Efficient**: Process large videos without overwhelming your system resources
- **Batch Processing**: Handle hundreds of files simultaneously with progress tracking
- **Smart Optimization**: Automatic device selection and memory management

### **💡 Intuitive User Experience**
- **Modern Dark Interface**: Professional, eye-friendly design built with CustomTkinter
- **One-Click Enhancement**: Simple workflow - select file, choose model, process
- **Real-Time Preview**: Watch your videos being enhanced frame by frame
- **Progress Monitoring**: Live system resource tracking and processing status

---

## ✨ Key Features

### **📸 Image Enhancement**
- **Format Support**: PNG, JPG, JPEG, BMP, TIFF, WebP
- **Quality Restoration**: Sharpen blurry images, reduce noise, enhance details
- **Face Enhancement**: Specialized models for portrait improvement
- **Anime & Art**: Optimized processing for illustrated content

### **🎬 Video Processing**
- **Format Support**: MP4, AVI, MOV, MKV, WebM
- **Frame-by-Frame Enhancement**: Each frame processed individually for maximum quality
- **Large File Handling**: Process hours of video content efficiently
- **Quality Preservation**: Maintain original frame rates and aspect ratios

### **🔄 Advanced Processing Modes**
- **Single File Mode**: Perfect your most important images and videos
- **Batch Processing**: Transform entire folders of content automatically
- **Custom Model Loading**: Use your own trained models or community creations
- **Multiple Output Options**: Choose quality vs. speed based on your needs

### **🎛️ Model Management**
- **OpenModelDB Integration**: Curated collection of verified, high-quality models
- **One-Click Downloads**: Instantly access specialized enhancement models
- **Model Information**: Detailed descriptions, scaling factors, and use cases
- **Universal Loading**: Support for .pth, .pt, .ckpt, and .safetensors formats

---

## 🎯 Perfect For

### **Content Creators**
- Enhance footage for YouTube, TikTok, and social media
- Improve quality of older content for modern platforms
- Create high-resolution thumbnails and promotional materials

### **Photographers & Artists**
- Restore old or damaged photographs
- Enhance scanned artwork and documents
- Prepare images for large-format printing

### **Researchers & Archivists**
- Digitize and enhance historical materials
- Improve quality of scientific imagery
- Preserve cultural heritage with enhanced clarity

### **Home Users**
- Enhance family photos and home videos
- Improve quality of screenshots and downloads
- Prepare content for high-resolution displays

---

## 🚀 Quick Start Guide

### **1. Installation**

```bash
# Clone the repository
git clone https://github.com/your-username/readysr.git
cd readysr

# Set up virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: Run setup verification
python scripts/setup.py
```

### **2. Launch ReadySr**

```bash
# Start the application
python app.py
```

### **3. Your First Enhancement**

1. **Choose a Model**: Select from the dropdown (we recommend starting with "Real-ESRGAN 4x Plus")
2. **Download**: Click "Download Model" if it's your first time using that model
3. **Select Input**: Choose your image or video file
4. **Set Output**: Choose where to save the enhanced file
5. **Process**: Click "Start Processing" and watch the magic happen!

---

## 🎯 Recommended Models & Use Cases

### **📸 For Photographs & Real Images**
- **Real-ESRGAN 4x Plus**: Best all-around choice for photos and realistic content
- **4x-UltraSharp**: Excellent detail preservation for high-quality source material
- **ESRGAN 4x**: Classic choice with proven results across various image types

### **🎨 For Anime & Illustrated Content**
- **Real-ESRGAN 4x Anime**: Specifically trained on anime and cartoon imagery
- **4x-AnimeSharp**: Superior edge preservation for line art and illustrations
- **2x-AnimeJaNai-HD**: Faster processing with excellent quality for anime content

### **👤 For Faces & Portraits**
- **4x-FaceUpDAT**: Specialized facial enhancement with natural skin texture
- **GFPGAN**: Advanced face restoration for damaged or low-quality portraits
- **CodeFormer**: Robust face enhancement for challenging source material

### **⚡ For Speed & Efficiency**
- **2x Models**: Faster processing when moderate enhancement is sufficient
- **4x-NMKD-Siax**: Good balance between quality and processing time
- **Compact Models**: Optimized for resource-constrained environments

---

## 💻 System Requirements

### **Minimum Requirements**
- **Operating System**: Windows 10, macOS 10.15 (Catalina), or Linux
- **Python**: Version 3.8 or higher
- **RAM**: 4GB (8GB recommended for video processing)
- **Storage**: 2GB free space for models and temporary files
- **Internet**: Required for initial model downloads

### **Recommended Configuration**
- **Apple Silicon Mac**: M1/M2/M3 chips with MPS acceleration
- **NVIDIA GPU**: RTX series or equivalent with CUDA support
- **RAM**: 16GB or more for processing large videos
- **SSD Storage**: Fast storage significantly improves processing speed
- **Network**: Stable connection for model downloads (models range from 50MB to 500MB)

### **Performance Notes**
- **GPU Acceleration**: 5-10x faster processing on compatible hardware
- **Apple Silicon**: Exceptional performance with Metal Performance Shaders
- **CUDA GPUs**: Excellent acceleration on Windows and Linux systems
- **CPU Mode**: Full functionality available, though slower processing times

---

## 🛠️ Usage Modes

### **🖥️ GUI Mode (Recommended)**

The graphical interface provides the most user-friendly experience:

```bash
python app.py
```

**Features:**
- Visual model selection with descriptions
- Drag-and-drop file selection
- Real-time progress tracking
- System resource monitoring
- Batch processing queue management
- Live preview during video processing

## 🔧 Technical Architecture

### **Core Processing Pipeline**
1. **Input Validation**: Format checking and file accessibility
2. **Model Loading**: Spandrel-based universal model loading
3. **Tensor Conversion**: Efficient PIL ↔ PyTorch tensor conversion
4. **AI Enhancement**: Model inference with automatic device placement
5. **Output Generation**: High-quality image/video reconstruction

### **Model Management System**
- **Spandrel Integration**: Universal compatibility with 50+ model architectures
- **OpenModelDB Catalog**: Curated, verified models with metadata
- **Lazy Loading**: Models loaded on-demand to conserve memory
- **Device Optimization**: Automatic GPU/CPU selection and placement

### **Memory Optimization**
- **Frame-by-Frame Video Processing**: Handle arbitrarily large videos
- **Automatic Cleanup**: GPU memory released after processing
- **Configurable Batch Sizes**: Prevent memory overflow during batch processing
- **Streaming Architecture**: Minimal RAM usage for large files

## 🤝 Contributing

We welcome contributions! ReadySr is designed to be extensible and community-driven.

### **Areas for Contribution**
- **New Model Integration**: Add support for latest AI enhancement models
- **UI/UX Improvements**: Enhance the user interface and experience
- **Performance Optimization**: Improve processing speed and memory usage
- **Format Support**: Add new input/output format compatibility
- **Documentation**: Improve guides, tutorials, and API documentation

### **Development Workflow**
1. Fork the repository
2. Create a feature branch: `git checkout -b feature-amazing-enhancement`
3. Make your changes with proper testing
4. Run the test suite: `python -m pytest tests/`
5. Submit a pull request with detailed description

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

ReadySr is built on the shoulders of giants. We're grateful to the open-source AI community for the foundational models and tools that make this project possible.

---

## 🙏 Acknowledgments

- **[OpenModelDB](https://openmodeldb.info/)**: Comprehensive database of AI enhancement models
- **[Spandrel](https://github.com/chaiNNer-org/spandrel)**: Universal PyTorch model loading library
- **[CustomTkinter](https://github.com/TomSchimansky/CustomTkinter)**: Modern, beautiful GUI framework
- **Real-ESRGAN Team**: Groundbreaking super-resolution research and models
- **PyTorch Community**: Robust deep learning framework and ecosystem

---

## 🔗 Related Projects & Resources

- **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)**: Original super-resolution research
- **[ESRGAN](https://github.com/xinntao/ESRGAN)**: Enhanced Super-Resolution GAN
- **[chaiNNer](https://github.com/chaiNNer-org/chaiNNer)**: Node-based image processing
- **[Upscayl](https://github.com/upscayl/upscayl)**: Cross-platform AI image upscaler

---

**⭐ If ReadySr enhances your media workflow, please consider starring the repository!**

*Transform your memories, enhance your content, and unlock the potential of AI-powered media enhancement with ReadySr.*