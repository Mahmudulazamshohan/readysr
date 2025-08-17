import cv2
import numpy as np
import torch
from PIL import Image
import os
from typing import Optional, Callable
from model_manager import ModelManager

class ImageProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
    
    def process_image(self, input_path: str, output_path: str, progress_callback: Optional[Callable[[float], None]] = None) -> bool:
        """Process a single image with super resolution"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")
        
        try:
            # Load image
            if progress_callback:
                progress_callback(0.1)
            
            image = Image.open(input_path).convert('RGB')
            original_size = image.size
            print(f"Processing image: {os.path.basename(input_path)} ({original_size[0]}x{original_size[1]})")
            
            if progress_callback:
                progress_callback(0.3)
            
            # Get model info for debugging
            model = self.model_manager.get_model()
            model_info = self.model_manager.get_model_info()
            print(f"Using model: {model_info.get('architecture', 'Unknown')} (scale: {model_info.get('scale', '?')}x)")
            
            # Preprocess image for model compatibility
            processed_image = self._preprocess_image(image, model_info)
            
            # Convert PIL image to tensor
            image_np = np.array(processed_image).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
            
            # Move to same device as model
            device = next(model.model.parameters()).device
            image_tensor = image_tensor.to(device)
            
            print(f"Input tensor shape: {image_tensor.shape}")
            
            # Process with model
            with torch.no_grad():
                enhanced_tensor = model(image_tensor)
            
            print(f"Output tensor shape: {enhanced_tensor.shape}")
            
            # Convert back to PIL image
            enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
            enhanced_image = Image.fromarray(enhanced_np)
            
            # Post-process if needed (resize back to expected output size)
            enhanced_image = self._postprocess_image(enhanced_image, original_size, model_info)
            
            if progress_callback:
                progress_callback(0.8)
            
            # Save result
            enhanced_image.save(output_path, quality=95)
            print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
            
            if progress_callback:
                progress_callback(1.0)
            
            return True
            
        except Exception as e:
            print(f"Error processing image {os.path.basename(input_path)}: {str(e)}")
            print(f"Image size: {image.size if 'image' in locals() else 'unknown'}")
            print(f"Model: {model_info.get('architecture', 'unknown') if 'model_info' in locals() else 'unknown'}")
            return False

    def _preprocess_image(self, image, model_info):
        """Preprocess image for model compatibility"""
        architecture = model_info.get('architecture', '').lower()
        
        # SwinIR models need dimensions divisible by window size (usually 8)
        if 'swinir' in architecture:
            return self._pad_to_multiple(image, 8)
        
        # HAT models might need specific alignment
        elif 'hat' in architecture:
            return self._pad_to_multiple(image, 8)
        
        # ESRGAN models are usually more flexible
        elif 'esrgan' in architecture or 'rrdb' in architecture:
            return self._pad_to_multiple(image, 4)
        
        # Default: ensure dimensions are even
        else:
            return self._pad_to_multiple(image, 2)
    
    def _pad_to_multiple(self, image, multiple):
        """Pad image to make dimensions divisible by multiple"""
        width, height = image.size
        
        # Calculate padding needed
        pad_width = (multiple - (width % multiple)) % multiple
        pad_height = (multiple - (height % multiple)) % multiple
        
        if pad_width == 0 and pad_height == 0:
            return image
        
        # Add padding
        new_width = width + pad_width
        new_height = height + pad_height
        
        # Create new image with padding (using edge pixels)
        padded = Image.new('RGB', (new_width, new_height))
        padded.paste(image, (0, 0))
        
        # Fill padding areas by extending edge pixels
        if pad_width > 0:
            # Right edge
            right_edge = image.crop((width-1, 0, width, height))
            for i in range(pad_width):
                padded.paste(right_edge, (width + i, 0))
        
        if pad_height > 0:
            # Bottom edge 
            bottom_edge = image.crop((0, height-1, width, height))
            for i in range(pad_height):
                padded.paste(bottom_edge, (0, height + i))
        
        print(f"Padded image from {width}x{height} to {new_width}x{new_height}")
        return padded
    
    def _postprocess_image(self, enhanced_image, original_size, model_info):
        """Post-process enhanced image"""
        scale = model_info.get('scale', 4)
        expected_size = (original_size[0] * scale, original_size[1] * scale)
        
        # If image was padded, crop to expected size
        if enhanced_image.size != expected_size:
            enhanced_image = enhanced_image.crop((0, 0, expected_size[0], expected_size[1]))
            print(f"Cropped output from {enhanced_image.size} to {expected_size}")
        
        return enhanced_image

class VideoProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.should_stop = False
    
    def stop_processing(self):
        """Signal to stop video processing"""
        self.should_stop = True
    
    def process_video(self, input_path: str, output_path: str, 
                     progress_callback: Optional[Callable[[float, str], None]] = None,
                     preview_callback: Optional[Callable[[np.ndarray], None]] = None) -> bool:
        """Process a video with super resolution"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")
        
        self.should_stop = False
        
        try:
            # Open input video
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise ValueError(f"Cannot open video file: {input_path}")
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            model_info = self.model_manager.get_model_info()
            scale = model_info.get('scale', 4)
            
            # Calculate output dimensions
            output_width = width * scale
            output_height = height * scale
            
            print(f"Processing video: {width}x{height} -> {output_width}x{output_height}")
            print(f"Total frames: {frame_count}")
            print(f"FPS: {fps}")
            
            # Setup output video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
            
            if not out.isOpened():
                raise ValueError(f"Cannot create output video file: {output_path}")
            
            # Process frames
            model = self.model_manager.get_model()
            processed_frames = 0
            
            while not self.should_stop:
                ret, frame = cap.read()
                if not ret:
                    break
                
                try:
                    # Convert BGR to RGB for PIL
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    
                    # Convert PIL image to tensor for spandrel model
                    image_np = np.array(pil_image).astype(np.float32) / 255.0
                    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
                    
                    # Move to same device as model
                    device = next(model.model.parameters()).device
                    image_tensor = image_tensor.to(device)
                    
                    # Process with model
                    with torch.no_grad():
                        enhanced_tensor = model(image_tensor)
                    
                    # Convert back to numpy array
                    enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
                    enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
                    
                    # Convert RGB back to BGR for OpenCV
                    enhanced_bgr = cv2.cvtColor(enhanced_np, cv2.COLOR_RGB2BGR)
                    
                    # Write frame
                    out.write(enhanced_bgr)
                    processed_frames += 1
                    
                    # Update progress
                    progress = processed_frames / frame_count
                    if progress_callback:
                        status = f"Frame {processed_frames}/{frame_count}"
                        progress_callback(progress, status)
                    
                    # Send preview every 10 frames
                    if preview_callback and processed_frames % 10 == 0:
                        preview_frame = cv2.resize(enhanced_bgr, (640, 360))
                        preview_callback(preview_frame)
                        
                except Exception as e:
                    print(f"Error processing frame {processed_frames}: {str(e)}")
                    continue
            
            # Cleanup
            cap.release()
            out.release()
            
            if self.should_stop:
                # Remove partial file if processing was stopped
                if os.path.exists(output_path):
                    os.remove(output_path)
                return False
            
            print(f"Video processing completed! Processed {processed_frames} frames.")
            return True
            
        except Exception as e:
            print(f"Error processing video: {str(e)}")
            return False

class BatchProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.image_processor = ImageProcessor(model_manager)
        self.video_processor = VideoProcessor(model_manager)
        self.should_stop = False
    
    def stop_processing(self):
        """Stop all processing"""
        self.should_stop = True
        self.video_processor.stop_processing()
    
    def process_files(self, input_files: list, output_dir: str,
                     progress_callback: Optional[Callable[[float, str], None]] = None) -> bool:
        """Process multiple files (images or videos)"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")
        
        self.should_stop = False
        total_files = len(input_files)
        processed_files = 0
        
        for i, input_file in enumerate(input_files):
            if self.should_stop:
                break
            
            try:
                file_name = os.path.basename(input_file)
                name, ext = os.path.splitext(file_name)
                
                # Determine file type
                if ext.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                    output_file = os.path.join(output_dir, f"{name}_upscaled{ext}")
                    success = self.image_processor.process_image(input_file, output_file)
                elif ext.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                    output_file = os.path.join(output_dir, f"{name}_upscaled.mp4")
                    success = self.video_processor.process_video(input_file, output_file)
                else:
                    print(f"Unsupported file type: {ext}")
                    continue
                
                if success:
                    processed_files += 1
                
                # Update progress
                file_progress = (i + 1) / total_files
                if progress_callback:
                    status = f"Processed {processed_files}/{total_files} files"
                    progress_callback(file_progress, status)
                    
            except Exception as e:
                print(f"Error processing {input_file}: {str(e)}")
                continue
        
        return not self.should_stop and processed_files > 0