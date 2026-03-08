"""
Vision Processing Node - Ground Station
Real-time video stream processing and fall armyworm detection

This module implements the vision system for the autonomous drone sprinkler:
1. Captures video frames from drone IP camera stream
2. Passes frames through ML pipeline for armyworm detection
3. Sends HTTP POST requests to ESP32 controller to trigger spray
4. Manages detection state and filtering to avoid over-spraying
5. Provides real-time visualization (optional)

Architecture: Heavy processing (ML inference) runs on ground station,
lightweight hardware control runs on ESP32 via HTTP communication.
"""

import cv2
import numpy as np
import requests
import time
import threading
import queue
from typing import Optional, Dict, Tuple
from datetime import datetime
import logging
from ml_pipeline import MLPipeline


# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# VISION NODE CONFIGURATION
# ============================================================================

class VisionNodeConfig:
    """Configuration parameters for vision processing node"""
    
    # Camera/Stream Configuration
    CAMERA_STREAM_URL = "http://192.168.1.50:8080/stream"  # Drone camera IP
    CAMERA_INDEX = 0  # Local camera if stream_url not available
    FRAME_RATE = 30  # Target FPS
    FRAME_WIDTH = 1280
    FRAME_HEIGHT = 720
    
    # ML Pipeline Configuration
    ML_BACKEND = "mock"  # Options: "mock", "pytorch", "onnx"
    MODEL_PATH = "models/armyworm_yolov5s.pt"  # Path to .pt or .onnx model
    MIN_DETECTION_CONFIDENCE = 0.70  # Minimum confidence for triggering spray
    
    # Spray Control Configuration
    ESP32_IP = "192.168.1.100"
    ESP32_PORT = 8080
    ESP32_SPRAY_ENDPOINT = "http://192.168.1.100:8080/spray"
    REQUEST_TIMEOUT_SEC = 5
    
    # Detection Filtering
    MIN_FRAMES_BETWEEN_SPRAY = 30  # Minimum frames between spray commands (prevents over-spraying)
    DETECTION_BUFFER_SIZE = 5  # Number of recent detections to consider
    
    # Visualization
    SHOW_LIVE_FEED = True
    SHOW_DETECTIONS = True
    SAVE_DETECTIONS = False
    DETECTION_SAVE_DIR = "detections/"


# ============================================================================
# DETECTION FILTER
# ============================================================================

class DetectionFilter:
    """
    Intelligent detection filtering to prevent over-spraying
    Tracks detection history and applies temporal filtering
    """
    
    def __init__(self, buffer_size: int = 5, min_frames_between_spray: int = 30):
        """
        Initialize detection filter
        
        Args:
            buffer_size: Number of recent detections to track
            min_frames_between_spray: Minimum frames between consecutive spray commands
        """
        self.buffer_size = buffer_size
        self.min_frames_between_spray = min_frames_between_spray
        self.detection_buffer = queue.deque(maxlen=buffer_size)
        self.last_spray_frame = -float('inf')
        self.frame_count = 0
    
    def update(self, frame_count: int) -> bool:
        """Update frame counter"""
        self.frame_count = frame_count
        return True
    
    def add_detection(self, detection: Dict) -> bool:
        """
        Add detection to buffer
        
        Args:
            detection: Detection dictionary with confidence and bbox
            
        Returns:
            True if spray should be triggered, False otherwise
        """
        confidence = detection.get("confidence", 0)
        
        # Check if enough time has passed since last spray
        frames_since_spray = self.frame_count - self.last_spray_frame
        if frames_since_spray < self.min_frames_between_spray:
            logger.debug(f"Spam filter: {frames_since_spray}ms since last spray")
            return False
        
        # Add to detection buffer
        self.detection_buffer.append(detection)
        
        # Check if we have consistent detections
        if len(self.detection_buffer) >= 2:
            avg_confidence = np.mean([d["confidence"] for d in self.detection_buffer])
            if avg_confidence >= 0.75:  # Need high confidence
                logger.info(f"Consistent detection confirmed (avg conf: {avg_confidence:.2f})")
                return True
        
        return False
    
    def confirm_spray(self):
        """Mark that spray was triggered"""
        self.last_spray_frame = self.frame_count
        logger.info(f"Spray triggered at frame {self.frame_count}")
    
    def reset(self):
        """Reset buffer"""
        self.detection_buffer.clear()


# ============================================================================
# VIDEO CAPTURE
# ============================================================================

class VideoCapture:
    """
    Handles video capture from IP camera stream or local camera
    Provides non-blocking frame acquisition
    """
    
    def __init__(self, source: Optional[str] = None, fallback_index: int = 0):
        """
        Initialize video source
        
        Args:
            source: URL for IP camera stream (e.g., "http://IP:PORT/stream")
            fallback_index: Local camera index if stream not available
        """
        self.source = source
        self.fallback_index = fallback_index
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=2)  # Buffer last 2 frames
        self.capture_thread = None
        self.running = False
        self.frame_count = 0
        self.fps = 30
        
        self._initialize_capture()
    
    def _initialize_capture(self):
        """Initialize video capture source"""
        if self.source:
            logger.info(f"Attempting to connect to IP camera stream: {self.source}")
            try:
                self.cap = cv2.VideoCapture(self.source)
                if self.cap.isOpened():
                    logger.info("IP camera stream connected successfully")
                    return
                else:
                    logger.warning("IP camera stream not available, falling back to local camera")
            except Exception as e:
                logger.warning(f"IP camera connection failed: {e}")
        
        # Fallback to local camera
        logger.info(f"Using local camera index {self.fallback_index}")
        self.cap = cv2.VideoCapture(self.fallback_index)
        
        if self.cap.isOpened():
            # Set camera resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VisionNodeConfig.FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VisionNodeConfig.FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, VisionNodeConfig.FRAME_RATE)
            logger.info("Local camera initialized successfully")
        else:
            raise RuntimeError("Failed to initialize video capture")
    
    def _capture_loop(self):
        """Background thread that continuously captures frames"""
        logger.info("Video capture thread started")
        
        while self.running:
            ret, frame = self.cap.read()
            
            if not ret:
                logger.warning("Failed to read frame from video source")
                time.sleep(0.1)
                continue
            
            self.frame_count += 1
            
            # Try to put frame in queue (drop oldest if full)
            try:
                self.frame_queue.put_nowait((frame, self.frame_count))
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()  # Drop oldest
                    self.frame_queue.put_nowait((frame, self.frame_count))
                except:
                    pass
            
            # Maintain target frame rate
            time.sleep(1.0 / self.fps)
    
    def start(self):
        """Start background capture thread"""
        if self.running:
            logger.warning("Capture already running")
            return
        
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        logger.info("Video capture started")
    
    def get_frame(self, timeout_sec: float = 1.0) -> Optional[Tuple[np.ndarray, int]]:
        """
        Get the latest frame from queue
        
        Args:
            timeout_sec: Timeout for getting frame
            
        Returns:
            Tuple of (frame, frame_count) or None if timeout
        """
        try:
            frame, frame_count = self.frame_queue.get(timeout=timeout_sec)
            return frame, frame_count
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop video capture"""
        self.running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        logger.info("Video capture stopped")
    
    def get_frame_count(self) -> int:
        """Get total frames captured"""
        return self.frame_count


# ============================================================================
# SPRAY CONTROLLER
# ============================================================================

class SprayController:
    """
    Manages HTTP communication with ESP32 to trigger spray actions
    Handles retries and connection errors
    """
    
    def __init__(self, esp32_url: str, timeout_sec: float = 5):
        """
        Initialize spray controller
        
        Args:
            esp32_url: Full URL to ESP32 spray endpoint
            timeout_sec: Request timeout in seconds
        """
        self.esp32_url = esp32_url
        self.timeout_sec = timeout_sec
        self.spray_history = []
        self.successful_sprays = 0
        self.failed_sprays = 0
    
    def trigger_spray(self, detection: Dict) -> bool:
        """
        Send spray command to ESP32
        
        Args:
            detection: Detection dictionary with confidence and bbox
            
        Returns:
            True if request was successful, False otherwise
        """
        payload = {
            "confidence": detection.get("confidence", 0),
            "bbox": detection.get("bbox", []),
            "timestamp": datetime.now().isoformat(),
            "source": "vision_node"
        }
        
        try:
            logger.info(f"Sending spray command to ESP32: {self.esp32_url}")
            response = requests.post(
                self.esp32_url,
                json=payload,
                timeout=self.timeout_sec
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get("success", False):
                    logger.info(f"Spray triggered successfully: {result.get('reason')}")
                    self.successful_sprays += 1
                    self.spray_history.append({
                        "timestamp": datetime.now(),
                        "success": True,
                        "confidence": payload["confidence"]
                    })
                    return True
                else:
                    logger.warning(f"Spray request rejected: {result.get('reason')}")
                    self.failed_sprays += 1
            else:
                logger.error(f"HTTP {response.status_code}: {response.text}")
                self.failed_sprays += 1
        
        except requests.exceptions.Timeout:
            logger.error(f"Spray request timeout ({self.timeout_sec}s)")
            self.failed_sprays += 1
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error to ESP32: {e}")
            self.failed_sprays += 1
        except Exception as e:
            logger.error(f"Error sending spray command: {e}")
            self.failed_sprays += 1
        
        return False
    
    def get_statistics(self) -> Dict:
        """Get spray controller statistics"""
        return {
            "successful_sprays": self.successful_sprays,
            "failed_sprays": self.failed_sprays,
            "total_attempts": self.successful_sprays + self.failed_sprays,
            "success_rate": self.successful_sprays / (self.successful_sprays + self.failed_sprays) if (self.successful_sprays + self.failed_sprays) > 0 else 0,
            "spray_history": self.spray_history
        }


# ============================================================================
# MAIN VISION NODE
# ============================================================================

class VisionNode:
    """
    Complete vision processing node
    Orchestrates video capture, ML inference, and spray control
    """
    
    def __init__(self, config: VisionNodeConfig = None):
        """
        Initialize vision node
        
        Args:
            config: VisionNodeConfig instance with settings
        """
        self.config = config or VisionNodeConfig()
        
        # Initialize components
        self.ml_pipeline = MLPipeline(
            model_backend=self.config.ML_BACKEND,
            model_path=self.config.MODEL_PATH
        )
        self.video_capture = VideoCapture(
            source=self.config.CAMERA_STREAM_URL,
            fallback_index=self.config.CAMERA_INDEX
        )
        self.spray_controller = SprayController(
            esp32_url=self.config.ESP32_SPRAY_ENDPOINT,
            timeout_sec=self.config.REQUEST_TIMEOUT_SEC
        )
        self.detection_filter = DetectionFilter(
            buffer_size=self.config.DETECTION_BUFFER_SIZE,
            min_frames_between_spray=self.config.MIN_FRAMES_BETWEEN_SPRAY
        )
        
        self.running = False
        self.frame_count = 0
        self.total_detections = 0
        self.start_time = None
    
    def _draw_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw detections on frame for visualization
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            Frame with drawn annotations
        """
        frame_copy = frame.copy()
        
        for detection in detections:
            bbox = detection.get("bbox", [])
            if len(bbox) >= 4:
                x, y, w, h = bbox[:4]
                x, y, w, h = int(x), int(y), int(w), int(h)
                
                # Draw bounding box
                cv2.rectangle(frame_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
                
                # Draw confidence
                confidence = detection.get("confidence", 0)
                label = f"Armyworm: {confidence:.2%}"
                cv2.putText(
                    frame_copy,
                    label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
        
        # Add frame info
        fps = self.frame_count / (time.time() - self.start_time) if self.start_time else 0
        info = f"Frame: {self.frame_count} | Detections: {self.total_detections} | FPS: {fps:.1f}"
        cv2.putText(
            frame_copy,
            info,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        return frame_copy
    
    def run(self):
        """Main vision node processing loop"""
        logger.info("Starting Vision Node")
        self.start_time = time.time()
        self.running = True
        
        # Start video capture
        self.video_capture.start()
        
        try:
            while self.running:
                # Get frame from camera
                result = self.video_capture.get_frame(timeout_sec=1.0)
                if result is None:
                    logger.debug("No frame available")
                    time.sleep(0.01)
                    continue
                
                frame, frame_id = result
                self.frame_count += 1
                self.detection_filter.update(frame_id)
                
                # Run ML inference
                ml_result = self.ml_pipeline.infer(frame)
                
                if ml_result.get("success", False):
                    detections = ml_result.get("detections", [])
                    
                    # Process detections
                    for detection in detections:
                        self.total_detections += 1
                        logger.info(
                            f"Detection: confidence={detection['confidence']:.2%}, "
                            f"inference_time={ml_result.get('inference_time_ms', 0):.1f}ms"
                        )
                        
                        # Check if we should trigger spray
                        if self.detection_filter.add_detection(detection):
                            if self.spray_controller.trigger_spray(detection):
                                self.detection_filter.confirm_spray()
                    
                    # Visualization
                    if self.config.SHOW_LIVE_FEED and self.config.SHOW_DETECTIONS:
                        display_frame = self._draw_detections(frame, detections)
                        cv2.imshow("Vision Node - Detections", display_frame)
                    
                    # Save detection if configured
                    if self.config.SAVE_DETECTIONS and detections:
                        filename = f"{self.config.DETECTION_SAVE_DIR}detection_{self.frame_count}.jpg"
                        cv2.imwrite(filename, self._draw_detections(frame, detections))
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Quit signal received")
                    break
                elif key == ord('s'):
                    # Print statistics
                    logger.info(f"ML Pipeline Stats: {self.ml_pipeline.get_statistics()}")
                    logger.info(f"Spray Controller Stats: {self.spray_controller.get_statistics()}")
        
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        except Exception as e:
            logger.error(f"Vision node error: {e}", exc_info=True)
        finally:
            self.stop()
    
    def stop(self):
        """Stop vision node gracefully"""
        logger.info("Stopping Vision Node")
        self.running = False
        self.video_capture.stop()
        cv2.destroyAllWindows()
        
        # Print final statistics
        elapsed_time = time.time() - self.start_time if self.start_time else 0
        logger.info(f"\n--- Final Statistics ---")
        logger.info(f"Total frames processed: {self.frame_count}")
        logger.info(f"Total detections: {self.total_detections}")
        logger.info(f"Elapsed time: {elapsed_time:.1f}s")
        logger.info(f"Average FPS: {self.frame_count / elapsed_time if elapsed_time > 0 else 0:.1f}")
        logger.info(f"Spray controller: {self.spray_controller.get_statistics()}")
        logger.info(f"ML pipeline: {self.ml_pipeline.get_statistics()}")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    # Create custom config if needed
    config = VisionNodeConfig()
    
    # Create and run vision node
    vision_node = VisionNode(config)
    
    try:
        vision_node.run()
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
