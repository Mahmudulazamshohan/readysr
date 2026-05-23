import cv2
import numpy as np
import torch
from PIL import Image
import os
import subprocess
import tempfile
from typing import Optional, Callable
from core.model_manager import ModelManager
from utils.device_utils import (
    handle_mps_fallback,
    is_mps_error,
    cleanup_gpu_memory,
    calculate_safe_tile_size,
    is_memory_error,
)
from config import get_config
from utils.file_utils import build_output_path, ensure_directory_exists


class ImageProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self._proc = get_config().processing

    def _save_image(self, image: Image.Image, output_path: str) -> None:
        image.save(output_path, quality=self._proc.image_save_quality)

    def process_image(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[float], None]] = None,
        fidelity: Optional[float] = None,
    ) -> bool:
        """Process a single image with super resolution"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")

        if fidelity is None:
            fidelity = self._proc.default_fidelity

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
            
            # Set fidelity for CodeFormer
            if "codeformer" in model_info.get('architecture', '').lower():
                model.model.w = fidelity

            # Check if image is too large before processing
            scale = model_info.get('scale', 4)
            width, height = image.size
            
            # Estimate memory requirement
            estimated_memory = (width * height * 3 * 4 * (1 + scale**2)) / (1024**3)  # GB
            
            print(f"Estimated memory requirement: {estimated_memory:.2f} GB")
            
            # Check if we can use tile-based processing (not for face restoration models)
            category = model_info.get('category', '').lower()
            
            # If image is too large, use tile-based processing (except for face restoration)
            threshold = self._proc.tile_memory_threshold_gb
            if estimated_memory > threshold and category != 'face_restore':
                print(f"Large image detected ({width}x{height}). Using tile-based processing...")
                
                # Use tile-based processing for large images
                enhanced_image = self.process_large_image_tiled(image, model, model_info, progress_callback)
                
                # Save result
                self._save_image(enhanced_image, output_path)
                print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
                
                if progress_callback:
                    progress_callback(1.0)
                
                # Clean up memory after processing
                cleanup_gpu_memory()
                
                return True
            elif category == 'face_restore' and estimated_memory > threshold:
                face_size = self._proc.face_input_size
                print(
                    f"Large image with face restoration model - "
                    f"will process at {face_size}x{face_size} resolution"
                )
            
            # Preprocess image for model compatibility
            processed_image = self._preprocess_image(image, model_info)
            
            # Convert PIL image to tensor
            image_np = np.array(processed_image).astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
            
            # Move to same device as model
            device = next(model.model.parameters()).device
            image_tensor = image_tensor.to(device)
            
            print(f"Input tensor shape: {image_tensor.shape}")
            
            # Process with model - handle MPS compatibility and memory issues
            with torch.no_grad():
                try:
                    enhanced_tensor = model(image_tensor)
                except Exception as e:
                    if is_memory_error(e):
                        print(f"Memory error detected: {str(e)}")
                        print("Switching to tile-based processing...")
                        
                        # Use tile-based processing for large images
                        enhanced_image = self.process_large_image_tiled(image, model, model_info, progress_callback)
                        
                        # Save result
                        self._save_image(enhanced_image, output_path)
                        print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
                        
                        if progress_callback:
                            progress_callback(1.0)
                        
                        # Clean up memory after processing
                        cleanup_gpu_memory()
                        
                        return True
                        
                    elif is_mps_error(e):
                        print(f"MPS backend error detected: {str(e)}")
                        enhanced_tensor, model = handle_mps_fallback(model, image_tensor, device)
                    else:
                        raise
            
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
            self._save_image(enhanced_image, output_path)
            print(f"Saved enhanced image: {enhanced_image.size[0]}x{enhanced_image.size[1]}")
            
            if progress_callback:
                progress_callback(1.0)
            
            # Clean up memory after processing
            cleanup_gpu_memory()
            
            return True
            
        except Exception as e:
            print(f"Error processing image {os.path.basename(input_path)}: {str(e)}")
            print(f"Image size: {image.size if 'image' in locals() else 'unknown'}")
            print(f"Model: {model_info.get('architecture', 'unknown') if 'model_info' in locals() else 'unknown'}")
            return False

    def _preprocess_image(self, image, model_info):
        """Preprocess image for model compatibility"""
        architecture = model_info.get('architecture', '').lower()
        category = model_info.get('category', '').lower()

        if category == 'face_restore' or 'codeformer' in architecture or 'gfpgan' in architecture:
            return self._resize_for_face_restoration(image, self._proc.face_input_size)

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
    
    def _resize_for_face_restoration(self, image, target_size):
        """Resize image for face restoration models (maintain aspect ratio with padding)"""
        original_size = image.size
        
        # Calculate scale to fit within target size while maintaining aspect ratio
        scale = min(target_size / original_size[0], target_size / original_size[1])
        new_width = int(original_size[0] * scale)
        new_height = int(original_size[1] * scale)
        
        # Resize image
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        
        # Create square image with padding if needed
        if new_width != target_size or new_height != target_size:
            # Create new square image
            square_image = Image.new('RGB', (target_size, target_size), (0, 0, 0))
            
            # Center the resized image
            offset_x = (target_size - new_width) // 2
            offset_y = (target_size - new_height) // 2
            square_image.paste(resized, (offset_x, offset_y))
            
            print(f"Resized and padded image from {original_size[0]}x{original_size[1]} to {target_size}x{target_size}")
            return square_image
        else:
            print(f"Resized image from {original_size[0]}x{original_size[1]} to {target_size}x{target_size}")
            return resized
    
    def _postprocess_image(self, enhanced_image, original_size, model_info):
        """Post-process enhanced image"""
        category = model_info.get('category', '').lower()
        if category == 'face_restore':
            if enhanced_image.size != original_size:
                enhanced_image = enhanced_image.resize(original_size, Image.LANCZOS)
            return enhanced_image

        scale = model_info.get('scale', 4)
        expected_size = (original_size[0] * scale, original_size[1] * scale)
        
        # If image was padded, crop to expected size
        if enhanced_image.size != expected_size:
            enhanced_image = enhanced_image.crop((0, 0, expected_size[0], expected_size[1]))
            print(f"Cropped output from {enhanced_image.size} to {expected_size}")
        
        return enhanced_image
    
    def process_large_image_tiled(self, image, model, model_info, progress_callback=None):
        """Process large images using tile-based approach to avoid memory issues"""
        width, height = image.size
        scale = model_info.get('scale', 4)
        
        print(f"Image too large for direct processing ({width}x{height}). Using tile-based processing...")
        
        # Calculate safe tile size with more conservative settings
        tile_w, tile_h = calculate_safe_tile_size(
            (width, height), scale, max_memory_gb=self._proc.max_tile_memory_gb
        )
        print(f"Using tile size: {tile_w}x{tile_h}")
        
        # Create output image
        output_width = width * scale
        output_height = height * scale
        output_image = Image.new('RGB', (output_width, output_height))
        
        # Calculate number of tiles
        tiles_x = (width + tile_w - 1) // tile_w
        tiles_y = (height + tile_h - 1) // tile_h
        total_tiles = tiles_x * tiles_y
        
        print(f"Processing {total_tiles} tiles ({tiles_x}x{tiles_y})...")
        
        device = next(model.model.parameters()).device
        processed_tiles = 0
        use_cpu_fallback = False  # Track if we should use CPU for remaining tiles
        
        for y in range(tiles_y):
            for x in range(tiles_x):
                # Calculate tile boundaries
                x1 = x * tile_w
                y1 = y * tile_h
                x2 = min(x1 + tile_w, width)
                y2 = min(y1 + tile_h, height)
                
                # Extract tile
                tile = image.crop((x1, y1, x2, y2))
                
                # Preprocess tile
                processed_tile = self._preprocess_image(tile, model_info)
                
                # Convert to tensor - use CPU if we've had problems
                tile_np = np.array(processed_tile).astype(np.float32) / 255.0
                
                if use_cpu_fallback:
                    # Use CPU directly if we've encountered issues
                    tile_tensor = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0)
                    model_cpu = model.cpu()
                    
                    with torch.no_grad():
                        enhanced_tensor = model_cpu(tile_tensor)
                    
                    # Move model back to original device for next iterations
                    model = model.to(device)
                    
                else:
                    # Try MPS/CUDA first
                    tile_tensor = torch.from_numpy(tile_np).permute(2, 0, 1).unsqueeze(0).to(device)
                    
                    try:
                        with torch.no_grad():
                            enhanced_tensor = model(tile_tensor)
                    except Exception as e:
                        if is_mps_error(e) or is_memory_error(e):
                            print(f"MPS/Memory error on tile {processed_tiles + 1}: switching to CPU for remaining tiles")
                            use_cpu_fallback = True  # Switch to CPU for all remaining tiles
                            
                            # Process this tile with CPU
                            tile_tensor_cpu = tile_tensor.cpu()
                            model_cpu = model.cpu()
                            
                            with torch.no_grad():
                                enhanced_tensor = model_cpu(tile_tensor_cpu)
                            
                            # Move model back to original device
                            model = model.to(device)
                        else:
                            raise
                
                # Convert back to PIL
                enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
                enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
                enhanced_tile = Image.fromarray(enhanced_np)
                
                # Crop to expected size (remove padding if any)
                expected_tile_w = (x2 - x1) * scale
                expected_tile_h = (y2 - y1) * scale
                if enhanced_tile.size != (expected_tile_w, expected_tile_h):
                    enhanced_tile = enhanced_tile.crop((0, 0, expected_tile_w, expected_tile_h))
                
                # Paste into output image
                output_x = x1 * scale
                output_y = y1 * scale
                output_image.paste(enhanced_tile, (output_x, output_y))
                
                processed_tiles += 1
                
                # Update progress
                if progress_callback:
                    progress = processed_tiles / total_tiles
                    progress_callback(progress)
                
                # Clean up memory after each tile
                del tile_tensor, enhanced_tensor, enhanced_tile
                cleanup_gpu_memory()
                
                print(f"  Processed tile {processed_tiles}/{total_tiles}")
        
        return output_image

class VideoProcessor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.should_stop = False
        cfg = get_config()
        self._cfg = cfg
        self._proc = cfg.processing
        self._ui = cfg.ui

    def stop_processing(self):
        """Signal to stop video processing"""
        self.should_stop = True

    def _preprocess_frame(self, frame, model_info):
        """Preprocess video frame for model compatibility (same logic as ImageProcessor)"""
        architecture = model_info.get('architecture', '').lower()
        category = model_info.get('category', '').lower()
        
        # Face restoration models (CodeFormer, GFPGAN) need specific input size
        if category == 'face_restore' or 'codeformer' in architecture or 'gfpgan' in architecture:
            return self._resize_for_face_restoration(frame, self._proc.face_input_size)
        
        # SwinIR models need dimensions divisible by window size (usually 8)
        elif 'swinir' in architecture:
            return self._pad_to_multiple(frame, 8)
        
        # HAT models might need specific alignment
        elif 'hat' in architecture:
            return self._pad_to_multiple(frame, 8)
        
        # ESRGAN models are usually more flexible
        elif 'esrgan' in architecture or 'rrdb' in architecture:
            return self._pad_to_multiple(frame, 4)
        
        # Default: ensure dimensions are even
        else:
            return self._pad_to_multiple(frame, 2)
    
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
        
        return padded
    
    def _resize_for_face_restoration(self, image, target_size):
        """Resize image for face restoration models (maintain aspect ratio with padding)"""
        original_size = image.size
        
        # Calculate scale to fit within target size while maintaining aspect ratio
        scale = min(target_size / original_size[0], target_size / original_size[1])
        new_width = int(original_size[0] * scale)
        new_height = int(original_size[1] * scale)
        
        # Resize image
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        
        # Create square image with padding if needed
        if new_width != target_size or new_height != target_size:
            # Create new square image
            square_image = Image.new('RGB', (target_size, target_size), (0, 0, 0))
            
            # Center the resized image
            offset_x = (target_size - new_width) // 2
            offset_y = (target_size - new_height) // 2
            square_image.paste(resized, (offset_x, offset_y))
            
            return square_image
        else:
            return resized
    
    def _postprocess_frame(self, enhanced_frame, original_size, model_info):
        """Post-process enhanced video frame"""
        category = model_info.get('category', '').lower()
        scale = model_info.get('scale', 4)
        
        # Face restoration models output at same resolution as input (512x512)
        # Need to resize back to original frame dimensions
        if category == 'face_restore':
            if enhanced_frame.size != original_size:
                enhanced_frame = enhanced_frame.resize(original_size, Image.LANCZOS)
            return enhanced_frame
        
        # Regular super-resolution models
        expected_size = (original_size[0] * scale, original_size[1] * scale)
        
        # If frame was padded, crop to expected size
        if enhanced_frame.size != expected_size:
            enhanced_frame = enhanced_frame.crop((0, 0, expected_size[0], expected_size[1]))
        
        return enhanced_frame
    
    def _check_ffmpeg_available(self):
        """Check if FFmpeg is available for audio processing"""
        try:
            result = subprocess.run(['ffmpeg', '-version'], 
                                  capture_output=True, text=True, timeout=10)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            return False
    
    def _combine_video_audio(self, video_path, original_path, output_path):
        """Combine processed video with original audio using FFmpeg"""
        try:
            # Check if original video has audio
            probe_cmd = [
                'ffprobe', '-v', 'quiet', '-select_streams', 'a:0', 
                '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', 
                original_path
            ]
            
            probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=30)
            has_audio = probe_result.returncode == 0 and probe_result.stdout.strip()
            
            if not has_audio:
                print("Original video has no audio track, keeping video-only output")
                # Just rename the video file
                if video_path != output_path:
                    os.rename(video_path, output_path)
                return True
            
            print(f"Original video has audio ({probe_result.stdout.strip()}), combining with processed video...")
            
            # Combine video and audio
            ffmpeg_cmd = [
                'ffmpeg', '-y',  # -y to overwrite output file
                '-i', video_path,        # Processed video (no audio)
                '-i', original_path,     # Original video (for audio)
                '-c:v', 'copy',          # Copy video stream as-is
                '-c:a', 'aac',           # Re-encode audio to AAC for compatibility
                '-map', '0:v:0',         # Take video from first input
                '-map', '1:a:0',         # Take audio from second input
                '-shortest',             # End when shortest stream ends
                output_path
            ]
            
            result = subprocess.run(
                ffmpeg_cmd,
                capture_output=True,
                text=True,
                timeout=self._proc.ffmpeg_timeout_seconds,
            )
            
            if result.returncode == 0:
                print("[OK] Successfully combined video and audio")
                # Clean up temporary video file
                if os.path.exists(video_path) and video_path != output_path:
                    os.remove(video_path)
                return True
            else:
                print(f"[ERROR] FFmpeg error: {result.stderr}")
                # Fallback: keep video-only output
                if video_path != output_path:
                    os.rename(video_path, output_path)
                print("Keeping video-only output as fallback")
                return True
                
        except Exception as e:
            print(f"[ERROR] Error combining audio: {str(e)}")
            # Fallback: keep video-only output  
            if os.path.exists(video_path) and video_path != output_path:
                try:
                    os.rename(video_path, output_path)
                    print("Keeping video-only output as fallback")
                except:
                    pass
            return True
    
    def process_video(self, input_path: str, output_path: str, 
                     progress_callback: Optional[Callable[[float, str], None]] = None,
                     preview_callback: Optional[Callable[[np.ndarray], None]] = None) -> bool:
        """Process a video with super resolution"""
        if not self.model_manager.is_model_loaded():
            raise ValueError("No model is loaded")
        
        self.should_stop = False
        
        use_ffmpeg = self._cfg.should_attempt_ffmpeg()
        ffmpeg_available = use_ffmpeg and self._check_ffmpeg_available()
        if use_ffmpeg and not ffmpeg_available:
            if self._proc.require_ffmpeg_for_video:
                raise RuntimeError(
                    "FFmpeg is required for video processing but was not found. "
                    "Install FFmpeg: https://ffmpeg.org/"
                )
            print("INFO: FFmpeg not found - audio will not be preserved in output video")
            print("      Install FFmpeg to enable audio preservation: https://ffmpeg.org/")
        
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
            
            # Create temporary file for video processing if we need to preserve audio
            if ffmpeg_available:
                temp_video_fd, temp_video_path = tempfile.mkstemp(suffix='_temp.mp4', prefix='readysr_')
                os.close(temp_video_fd)  # Close the file descriptor, we just need the path
                video_output_path = temp_video_path
                print(f"Using temporary file for video processing: {video_output_path}")
            else:
                video_output_path = output_path
            
            model_info = self.model_manager.get_model_info()
            scale = model_info.get('scale', 4)
            
            # Calculate output dimensions
            output_width = width * scale
            output_height = height * scale
            
            print(f"Processing video: {width}x{height} -> {output_width}x{output_height}")
            print(f"Total frames: {frame_count}")
            print(f"FPS: {fps}")
            
            # Warn about very large dimensions
            warn_dim = self._proc.max_output_dimension_warning
            if output_width > warn_dim or output_height > warn_dim:
                print(f"Warning: Large output dimensions ({output_width}x{output_height}). This may cause codec compatibility issues.")
                print("Consider using a smaller scale factor if encoding fails.")
            
            # Setup output video writer with H.264 codec for better large dimension support
            print("Attempting to create video writer with H.264 (avc1) codec...")
            fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H.264 codec
            out = cv2.VideoWriter(video_output_path, fourcc, fps, (output_width, output_height))
            
            # Fallback to other codecs if H.264 fails
            if not out.isOpened():
                print("H.264 (avc1) codec failed, trying H264...")
                fourcc = cv2.VideoWriter_fourcc(*'H264')
                out = cv2.VideoWriter(video_output_path, fourcc, fps, (output_width, output_height))
            
            if not out.isOpened():
                print("H264 codec failed, trying XVID...")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(video_output_path, fourcc, fps, (output_width, output_height))
            
            if not out.isOpened():
                print("XVID codec failed, trying mp4v with dimension check...")
                # Check if dimensions are within mp4v limits
                mp4v_limit = self._proc.max_mp4v_dimension
                if output_width <= mp4v_limit and output_height <= mp4v_limit:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out = cv2.VideoWriter(video_output_path, fourcc, fps, (output_width, output_height))
                else:
                    raise ValueError(f"Video dimensions {output_width}x{output_height} too large for available codecs. Consider using a smaller scale factor.")
            
            if not out.isOpened():
                raise ValueError(f"Cannot create output video file: {video_output_path}")
            
            # Log successful codec
            codec_name = "unknown"
            if fourcc == cv2.VideoWriter_fourcc(*'avc1'):
                codec_name = "H.264 (avc1)"
            elif fourcc == cv2.VideoWriter_fourcc(*'H264'):
                codec_name = "H264"
            elif fourcc == cv2.VideoWriter_fourcc(*'XVID'):
                codec_name = "XVID"
            elif fourcc == cv2.VideoWriter_fourcc(*'mp4v'):
                codec_name = "mp4v"
            print(f"Successfully created video writer using {codec_name} codec")
            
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
                    
                    # Preprocess frame for model compatibility (important for face restoration models)
                    processed_frame = self._preprocess_frame(pil_image, model_info)
                    
                    # Convert PIL image to tensor for spandrel model
                    image_np = np.array(processed_frame).astype(np.float32) / 255.0
                    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
                    
                    # Move to same device as model
                    device = next(model.model.parameters()).device
                    image_tensor = image_tensor.to(device)
                    
                    # Process with model - handle MPS compatibility issues
                    with torch.no_grad():
                        try:
                            enhanced_tensor = model(image_tensor)
                        except Exception as e:
                            if is_mps_error(e):
                                print(f"MPS backend error detected: {str(e)}")
                                print("Falling back to CPU processing for this frame...")
                                enhanced_tensor, model = handle_mps_fallback(model, image_tensor, device)
                            else:
                                raise
                    
                    # Convert back to PIL image for postprocessing
                    enhanced_np = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
                    enhanced_np = (enhanced_np * 255).clip(0, 255).astype(np.uint8)
                    enhanced_pil = Image.fromarray(enhanced_np)
                    
                    # Postprocess frame (important for face restoration models)
                    final_frame = self._postprocess_frame(enhanced_pil, pil_image.size, model_info)
                    
                    # Convert final frame back to numpy and then BGR for OpenCV
                    final_np = np.array(final_frame)
                    enhanced_bgr = cv2.cvtColor(final_np, cv2.COLOR_RGB2BGR)

                    # Write frame
                    out.write(enhanced_bgr)
                    processed_frames += 1
                    
                    # Update progress
                    progress = processed_frames / frame_count
                    if progress_callback:
                        status = f"Frame {processed_frames}/{frame_count}"
                        progress_callback(progress, status)
                    
                    # Send preview every 10 frames
                    preview_every = self._proc.video_preview_interval_frames
                    if preview_callback and processed_frames % preview_every == 0:
                        preview_frame = cv2.resize(
                            enhanced_bgr,
                            (self._ui.preview_width, self._ui.preview_height),
                        )
                        preview_callback(preview_frame)

                    cleanup_every = self._proc.video_gpu_cleanup_interval_frames
                    if processed_frames % cleanup_every == 0:
                        cleanup_gpu_memory()
                        
                except Exception as e:
                    print(f"Error processing frame {processed_frames}: {str(e)}")
                    continue
            
            # Cleanup
            cap.release()
            out.release()
            
            if self.should_stop:
                # Remove partial files if processing was stopped
                if ffmpeg_available and os.path.exists(video_output_path):
                    os.remove(video_output_path)
                if os.path.exists(output_path):
                    os.remove(output_path)
                return False
            
            print(f"Video processing completed! Processed {processed_frames} frames.")
            
            if ffmpeg_available and self._cfg.should_preserve_video_audio():
                print("Combining processed video with original audio...")
                success = self._combine_video_audio(video_output_path, input_path, output_path)
                if not success:
                    print("Failed to combine audio, but video processing was successful")
            else:
                print("Video processing completed (no audio preservation)")
            
            # Final memory cleanup
            cleanup_gpu_memory()
            
            return True
            
        except Exception as e:
            print(f"Error processing video: {str(e)}")
            # Clean up temporary files on error
            if ffmpeg_available and 'video_output_path' in locals() and os.path.exists(video_output_path):
                try:
                    os.remove(video_output_path)
                except:
                    pass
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
        ensure_directory_exists(output_dir)
        total_files = len(input_files)
        processed_files = 0
        
        for i, input_file in enumerate(input_files):
            if self.should_stop:
                break
            
            try:
                file_name = os.path.basename(input_file)
                _, ext = os.path.splitext(file_name)
                
                # Determine file type
                if ext.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']:
                    output_file = build_output_path(
                        input_file, output_dir, media_type="image"
                    )
                    success = self.image_processor.process_image(input_file, output_file)
                elif ext.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                    output_file = build_output_path(
                        input_file, output_dir, media_type="video"
                    )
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