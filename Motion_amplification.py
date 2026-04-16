def main():
    """Main function with argument parsing and error handling"""
import cv2
import numpy as np
from scipy import signal
from collections import deque
import time
import threading
import queue

class MotionAmplifier:
    def __init__(self, camera_index=0, amplification_factor=10, pyramid_levels=4):
        """
        Initialize Motion Amplifier with enhanced features
        
        Args:
            camera_index: USB camera index (usually 0 for first camera)
            amplification_factor: How much to amplify motion (1-50)
            pyramid_levels: Number of pyramid levels (3-6 recommended)
        """
        self.camera_index = camera_index
        self.amplification_factor = amplification_factor
        self.pyramid_levels = pyramid_levels
        
        # Frequency band for motion amplification (Hz)
        self.freq_min = 0.4  # Minimum frequency
        self.freq_max = 3.0  # Maximum frequency
        
        # Buffer for temporal filtering
        self.buffer_size = 30  # frames
        self.frame_buffer = deque(maxlen=self.buffer_size)
        
        # Initialize camera and performance tracking
        self.cap = None
        self.fps = 30
        self.frame_count = 0
        
        # Pre-computed filter coefficients for better performance
        self._butter_b = None
        self._butter_a = None
        self._filter_initialized = False
        
        # Threading for better performance
        self.frame_queue = queue.Queue(maxsize=5)
        self.capture_thread = None
        self.capture_running = False
        
        # Motion detection threshold
        self.motion_threshold = 5.0
        self.show_motion_mask = False
        
    def initialize_camera(self):
        """Initialize USB camera with enhanced settings"""
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)  # DirectShow for Windows
        if not self.cap.isOpened():
            raise Exception(f"Cannot open camera {self.camera_index}")
        
        # Set camera properties for optimal performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time processing
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure for stability
        
        # Get actual camera properties
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        
        print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        
    def build_laplacian_pyramid(self, img):
        """Build optimized Laplacian pyramid"""
        pyramid = []
        current = img.astype(np.float32)
        
        for _ in range(self.pyramid_levels):
            # Downsample
            down = cv2.pyrDown(current)
            # Upsample back to original size
            up = cv2.pyrUp(down, dstsize=(current.shape[1], current.shape[0]))
            # Compute Laplacian
            laplacian = current - up
            pyramid.append(laplacian)
            current = down
        
        # Add the residual (smallest level)
        pyramid.append(current)
        return pyramid
    
    def reconstruct_from_laplacian_pyramid(self, pyramid):
        """Reconstruct image from Laplacian pyramid"""
        current = pyramid[-1]  # Start with residual
        
        for laplacian in reversed(pyramid[:-1]):
            # Upsample current level
            current = cv2.pyrUp(current, dstsize=(laplacian.shape[1], laplacian.shape[0]))
            # Add Laplacian detail
            current = current + laplacian
        
        return current
    
    def initialize_butterworth_filter(self):
        """Initialize Butterworth filter coefficients"""
        if not self._filter_initialized:
            nyquist = self.fps / 2.0
            low = max(0.01, self.freq_min / nyquist)
            high = min(0.99, self.freq_max / nyquist)
            
            try:
                self._butter_b, self._butter_a = signal.butter(4, [low, high], btype='band')
                self._filter_initialized = True
                print(f"Filter initialized: {self.freq_min:.1f}-{self.freq_max:.1f} Hz")
            except Exception as e:
                print(f"Filter initialization error: {e}")
                # Fallback to simple high-pass filter
                self._butter_b, self._butter_a = signal.butter(2, low, btype='high')
    
    def temporal_bandpass_filter(self, pyramid_buffer, level):
        """Apply optimized temporal bandpass filter"""
        if len(pyramid_buffer) < self.buffer_size:
            return np.zeros_like(pyramid_buffer[-1][level])
        
        # Stack temporal data efficiently
        temporal_data = np.stack([frame[level] for frame in pyramid_buffer], axis=0)
        
        # Initialize filter if needed
        if not self._filter_initialized:
            self.initialize_butterworth_filter()
        
        try:
            # Apply filter along temporal axis (axis=0)
            filtered = signal.filtfilt(self._butter_b, self._butter_a, temporal_data, 
                                     axis=0, padtype='odd', padlen=3)
            return filtered[-1]  # Return current filtered frame
            
        except Exception as e:
            print(f"Filter error: {e}")
            return np.zeros_like(temporal_data[-1])
    
    def detect_motion_regions(self, frame1, frame2):
        """Detect regions with significant motion"""
        if frame1 is None or frame2 is None:
            return np.ones(frame1.shape[:2], dtype=np.uint8) if frame1 is not None else None
        
        # Convert to grayscale for motion detection
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if len(frame1.shape) == 3 else frame1
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if len(frame2.shape) == 3 else frame2
        
        # Compute frame difference
        diff = cv2.absdiff(gray1, gray2)
        
        # Apply Gaussian blur to reduce noise
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        
        # Create motion mask
        motion_mask = (diff > self.motion_threshold).astype(np.uint8)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel)
        
        return motion_mask
    
    def amplify_motion(self, frame, prev_frame=None):
        """Enhanced motion amplification with selective processing"""
        # Convert to LAB color space for better processing
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        
        # Build Laplacian pyramid
        laplacian_pyramid = self.build_laplacian_pyramid(lab_frame)
        
        # Add to buffer
        self.frame_buffer.append(laplacian_pyramid)
        
        if len(self.frame_buffer) < self.buffer_size:
            return frame  # Not enough frames for filtering
        
        # Detect motion regions for selective amplification
        motion_mask = None
        if prev_frame is not None:
            motion_mask = self.detect_motion_regions(frame, prev_frame)
        
        # Apply temporal filtering and amplification
        amplified_pyramid = []
        
        for level in range(len(laplacian_pyramid)):
            # Apply temporal bandpass filter
            filtered = self.temporal_bandpass_filter(self.frame_buffer, level)
            
            # Adaptive amplification based on pyramid level
            base_alpha = self.amplification_factor
            level_decay = 0.8 ** level  # Reduce amplification for higher levels
            alpha = base_alpha * level_decay
            
            # Apply motion mask if available
            if motion_mask is not None and level < 2:  # Only for lower levels
                # Resize motion mask to match pyramid level
                h, w = laplacian_pyramid[level].shape[:2]
                resized_mask = cv2.resize(motion_mask.astype(np.float32), (w, h))
                if len(laplacian_pyramid[level].shape) == 3:
                    resized_mask = np.stack([resized_mask] * 3, axis=2)
                filtered = filtered * resized_mask
            
            # Amplify and combine
            amplified_level = laplacian_pyramid[level] + filtered * alpha
            amplified_pyramid.append(amplified_level)
        
        # Reconstruct image
        amplified_frame = self.reconstruct_from_laplacian_pyramid(amplified_pyramid)
        
        # Clip and convert back to BGR
        amplified_frame = np.clip(amplified_frame, 0, 255).astype(np.uint8)
        amplified_bgr = cv2.cvtColor(amplified_frame, cv2.COLOR_LAB2BGR)
        
        return amplified_bgr, motion_mask
    
    def capture_frames(self):
        """Threaded frame capture for better performance"""
        while self.capture_running:
            ret, frame = self.cap.read()
            if ret:
                if not self.frame_queue.full():
                    self.frame_queue.put(frame)
            else:
                time.sleep(0.01)
    
    def start_capture_thread(self):
        """Start the frame capture thread"""
        self.capture_running = True
        self.capture_thread = threading.Thread(target=self.capture_frames)
        self.capture_thread.daemon = True
        self.capture_thread.start()
    
    def stop_capture_thread(self):
        """Stop the frame capture thread"""
        self.capture_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=1.0)
    def run(self):
        """Enhanced main processing loop with threading and better UI"""
        try:
            self.initialize_camera()
            self.start_capture_thread()
            
            print("Enhanced Motion Amplification Started")
            print("==========================================")
            print("Controls:")
            print("  'q' - Quit")
            print("  '+/=' - Increase amplification")
            print("  '-' - Decrease amplification")
            print("  'r' - Reset amplification (10x)")
            print("  's' - Save current frame")
            print("  'm' - Toggle motion mask display")
            print("  'f' - Adjust frequency range")
            print("  'p' - Change pyramid levels")
            print("  'SPACE' - Pause/Resume")
            
            frame_count = 0
            start_time = time.time()
            prev_frame = None
            paused = False
            fps_counter = deque(maxlen=30)
            
            while True:
                frame_start = time.time()
                
                # Handle keyboard input first
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    paused = not paused
                    print(f"{'Paused' if paused else 'Resumed'}")
                elif key in (ord('+'), ord('=')):
                    self.amplification_factor = min(50, self.amplification_factor + 2)
                    print(f"Amplification: {self.amplification_factor}")
                elif key == ord('-'):
                    self.amplification_factor = max(1, self.amplification_factor - 2)
                    print(f"Amplification: {self.amplification_factor}")
                elif key == ord('r'):
                    self.amplification_factor = 10
                    print(f"Amplification reset: {self.amplification_factor}")
                elif key == ord('m'):
                    self.show_motion_mask = not self.show_motion_mask
                    print(f"Motion mask: {'ON' if self.show_motion_mask else 'OFF'}")
                elif key == ord('f'):
                    # Cycle through frequency ranges
                    freq_ranges = [(0.4, 3.0), (0.1, 1.0), (1.0, 5.0), (0.5, 2.0)]
                    current_idx = next((i for i, (fmin, fmax) in enumerate(freq_ranges) 
                                      if abs(fmin - self.freq_min) < 0.1 and abs(fmax - self.freq_max) < 0.1), 0)
                    new_idx = (current_idx + 1) % len(freq_ranges)
                    self.freq_min, self.freq_max = freq_ranges[new_idx]
                    self._filter_initialized = False  # Force filter re-initialization
                    print(f"Frequency range: {self.freq_min:.1f}-{self.freq_max:.1f} Hz")
                elif key == ord('p'):
                    # Cycle pyramid levels
                    self.pyramid_levels = (self.pyramid_levels % 6) + 3  # 3-6 levels
                    print(f"Pyramid levels: {self.pyramid_levels}")
                elif key == ord('s'):
                    if 'processed_frame' in locals():
                        filename = f"amplified_frame_{int(time.time())}.jpg"
                        cv2.imwrite(filename, processed_frame)
                        print(f"Frame saved: {filename}")
                
                if paused:
                    time.sleep(0.1)
                    continue
                
                # Get frame from queue
                try:
                    frame = self.frame_queue.get_nowait()
                except queue.Empty:
                    time.sleep(0.01)
                    continue
                
                # Process frame
                if frame_count > self.buffer_size:
                    result = self.amplify_motion(frame, prev_frame)
                    if isinstance(result, tuple):
                        processed_frame, motion_mask = result
                    else:
                        processed_frame = result
                        motion_mask = None
                else:
                    processed_frame = frame
                    motion_mask = None
                    # Still need to build buffer
                    lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    laplacian_pyramid = self.build_laplacian_pyramid(lab_frame)
                    self.frame_buffer.append(laplacian_pyramid)
                
                # Calculate FPS
                frame_time = time.time() - frame_start
                fps_counter.append(1.0 / max(frame_time, 0.001))
                current_fps = np.mean(fps_counter)
                
                # Display info
                info_text = f"Amp: {self.amplification_factor:.1f}x | FPS: {current_fps:.1f} | Freq: {self.freq_min:.1f}-{self.freq_max:.1f}Hz"
                cv2.putText(processed_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                status_text = f"Frame: {frame_count} | Levels: {self.pyramid_levels}"
                cv2.putText(processed_frame, status_text, (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                if frame_count <= self.buffer_size:
                    buffer_text = f"Initializing buffer... ({frame_count}/{self.buffer_size})"
                    cv2.putText(processed_frame, buffer_text, (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # Create display
                if self.show_motion_mask and motion_mask is not None:
                    # Show motion mask
                    motion_display = cv2.cvtColor(motion_mask * 255, cv2.COLOR_GRAY2BGR)
                    display_frame = np.hstack([frame, processed_frame, motion_display])
                    window_title = "Motion Amplification (Original | Amplified | Motion Mask)"
                else:
                    display_frame = np.hstack([frame, processed_frame])
                    window_title = "Motion Amplification (Original | Amplified)"
                
                # Resize for display
                display_height = 480
                aspect_ratio = display_frame.shape[1] / display_frame.shape[0]
                display_width = int(display_height * aspect_ratio)
                display_frame = cv2.resize(display_frame, (display_width, display_height))
                
                cv2.imshow(window_title, display_frame)
                
                prev_frame = frame.copy()
                frame_count += 1
                
                # Performance monitoring
                if frame_count % 60 == 0:
                    print(f"Frame {frame_count}: {current_fps:.1f} FPS, Buffer: {len(self.frame_buffer)}")
                    
        except KeyboardInterrupt:
            print("\nStopped by user")
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop_capture_thread()
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()

def main():
    """Main function with argument parsing and error handling"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Motion Amplification Video Processing')
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--amp', type=float, default=10.0, help='Initial amplification factor (default: 10)')
    parser.add_argument('--levels', type=int, default=4, help='Pyramid levels (default: 4)')
    parser.add_argument('--freq-min', type=float, default=0.4, help='Minimum frequency Hz (default: 0.4)')
    parser.add_argument('--freq-max', type=float, default=3.0, help='Maximum frequency Hz (default: 3.0)')
    parser.add_argument('--buffer-size', type=int, default=30, help='Buffer size in frames (default: 30)')
    
    args = parser.parse_args()
    
    print("Enhanced Motion Amplification Video Processing")
    print("=" * 50)
    print(f"Camera Index: {args.camera}")
    print(f"Initial Amplification: {args.amp}x")
    print(f"Pyramid Levels: {args.levels}")
    print(f"Frequency Range: {args.freq_min}-{args.freq_max} Hz")
    print(f"Buffer Size: {args.buffer_size} frames")
    print("=" * 50)
    
    try:
        # Create motion amplifier with command line arguments
        amplifier = MotionAmplifier(
            camera_index=args.camera,
            amplification_factor=args.amp,
            pyramid_levels=args.levels
        )
        
        # Set frequency range and buffer size
        amplifier.freq_min = args.freq_min
        amplifier.freq_max = args.freq_max
        amplifier.buffer_size = args.buffer_size
        amplifier.frame_buffer = deque(maxlen=amplifier.buffer_size)
        
        # Run the amplifier
        amplifier.run()
        
    except Exception as e:
        print(f"Failed to initialize motion amplifier: {e}")
        print("\nTroubleshooting tips:")
        print("1. Make sure your USB camera is connected and not used by other applications")
        print("2. Try different camera indices (0, 1, 2, etc.) with --camera parameter")
        print("3. Check if required packages are installed: pip install opencv-python numpy scipy")
        print("4. On Windows, try running as administrator if camera access is denied")
        return 1
    
    return 0

if __name__ == "__main__":
    main()
