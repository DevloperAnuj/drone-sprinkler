#!/usr/bin/env python3
"""
Autonomous Drone Sprinkler System - Live Simulation
====================================================

This simulation script demonstrates the complete system workflow:
1. Generates mock video frames (simulating drone camera)
2. Runs ML inference to detect armyworms
3. Sends spray commands to ESP32 (simulated)
4. Displays real-time statistics and visualization

Run: python3 simulation.py
"""

import cv2
import numpy as np
import time
import requests
from datetime import datetime
from ml_pipeline import MLPipeline
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

# Simulation configuration
SIMULATION_DURATION_SEC = None  # Run indefinitely (press 'q' to quit)
FRAME_INTERVAL_MS = 100  # Process frame every 100ms (10 FPS)
ESP32_ENDPOINT = "http://192.168.1.100:8080/spray"
ENABLE_HTTP_REQUESTS = False  # Set to True if ESP32 is connected


class DemoVideoGenerator:
    """Generate synthetic video frames for demonstration"""
    
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        self.frame_count = 0
        
    def generate_frame(self):
        """Generate a realistic agricultural field frame"""
        self.frame_count += 1
        
        # Create base green field
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 1] = 80 + np.random.randint(-20, 20, (self.height, self.width))  # Green channel
        frame[:, :, 0] = 40 + np.random.randint(-10, 10, (self.height, self.width))  # Blue
        frame[:, :, 2] = 60 + np.random.randint(-15, 15, (self.height, self.width))  # Red
        
        # Add texture (simulating vegetation)
        for i in range(50):
            x = np.random.randint(0, self.width)
            y = np.random.randint(0, self.height)
            size = np.random.randint(5, 15)
            color = (30 + np.random.randint(0, 40), 
                    100 + np.random.randint(0, 40),
                    50 + np.random.randint(0, 30))
            cv2.circle(frame, (x, y), size, color, -1)
        
        # Randomly add "armyworm" (dark spots) to trigger detection
        if np.random.random() < 0.3:  # 30% chance of armyworm in frame
            num_targets = np.random.randint(1, 3)
            for _ in range(num_targets):
                x = np.random.randint(100, self.width - 100)
                y = np.random.randint(100, self.height - 100)
                size = np.random.randint(20, 40)
                # Dark brownish color (simulating insect)
                cv2.ellipse(frame, (x, y), (size, size//2), 
                           np.random.randint(0, 180), 0, 360,
                           (30, 40, 20), -1)
                # Add some detail
                cv2.circle(frame, (x-5, y), 3, (10, 15, 5), -1)
                cv2.circle(frame, (x+5, y), 3, (10, 15, 5), -1)
        
        # Add frame counter
        cv2.putText(frame, f"Frame: {self.frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame


class SimulatedESP32:
    """Simulates ESP32 responses for demo"""
    
    def __init__(self):
        self.spray_count = 0
        self.last_spray_time = 0
        
    def send_spray_command(self, detection):
        """Simulate sending spray command to ESP32"""
        current_time = time.time()
        
        # Simulate height check (random between 80-220 cm)
        simulated_height = np.random.uniform(80, 220)
        
        if 100 <= simulated_height <= 200:
            self.spray_count += 1
            self.last_spray_time = current_time
            logger.info(f"🚿 SPRAY TRIGGERED! Height: {simulated_height:.1f}cm, "
                       f"Confidence: {detection['confidence']:.2%}")
            return {
                "success": True,
                "reason": "Spray completed successfully",
                "distance_cm": simulated_height
            }
        else:
            logger.warning(f"⚠️  SPRAY REJECTED - Height: {simulated_height:.1f}cm "
                          f"(valid: 100-200cm)")
            return {
                "success": False,
                "reason": f"Height out of range: {simulated_height:.1f}cm"
            }


def run_demo():
    """Run the live demonstration"""
    
    print("\n" + "="*80)
    print(" AUTONOMOUS DRONE SPRINKLER SYSTEM - LIVE DEMONSTRATION")
    print("="*80)
    print("\nInitializing system components...")
    
    # Initialize components
    ml_pipeline = MLPipeline(model_backend="mock")
    video_gen = DemoVideoGenerator()
    esp32 = SimulatedESP32()
    
    print("✓ ML Pipeline initialized (MockYOLO backend)")
    print("✓ Video generator ready (synthetic agricultural scenes)")
    print("✓ ESP32 simulator ready")
    print("\nSimulation running indefinitely (press 'q' to quit)\n")
    print("="*80)
    print("\nStarting real-time processing...\n")
    
    # Statistics
    total_frames = 0
    total_detections = 0
    total_sprays = 0
    total_spray_attempts = 0
    start_time = time.time()
    
    try:
        while True:
            elapsed = time.time() - start_time
            
            # Check if simulation duration exceeded (optional)
            if SIMULATION_DURATION_SEC is not None and elapsed > SIMULATION_DURATION_SEC:
                logger.info(f"\n⏱️  Simulation duration reached ({SIMULATION_DURATION_SEC}s)")
                break
            
            # Generate synthetic frame
            frame = video_gen.generate_frame()
            total_frames += 1
            
            # Run ML inference
            result = ml_pipeline.infer(frame)
            
            if result["success"] and result["detections"]:
                for detection in result["detections"]:
                    total_detections += 1
                    confidence = detection["confidence"]
                    
                    logger.info(f"🔍 Detection #{total_detections}: "
                               f"confidence={confidence:.2%}, "
                               f"inference_time={result['inference_time_ms']:.1f}ms")
                    
                    # Check if confidence is high enough
                    if confidence >= 0.70:
                        total_spray_attempts += 1
                        
                        if ENABLE_HTTP_REQUESTS:
                            # Send actual HTTP request to ESP32
                            try:
                                payload = {
                                    "confidence": confidence,
                                    "bbox": detection.get("bbox", []),
                                    "timestamp": datetime.now().isoformat()
                                }
                                response = requests.post(
                                    ESP32_ENDPOINT,
                                    json=payload,
                                    timeout=2
                                )
                                result = response.json()
                                if result.get("success"):
                                    total_sprays += 1
                            except Exception as e:
                                logger.error(f"ESP32 connection error: {e}")
                        else:
                            # Use simulator
                            spray_result = esp32.send_spray_command(detection)
                            if spray_result["success"]:
                                total_sprays += 1
            
            # Display frame with detections
            display_frame = frame.copy()
            
            # Draw detections
            if result["success"] and result["detections"]:
                for detection in result["detections"]:
                    bbox = detection.get("bbox", [])
                    if len(bbox) >= 4:
                        x, y, w, h = [int(v) for v in bbox[:4]]
                        conf = detection["confidence"]
                        
                        # Draw bounding box
                        color = (0, 255, 0) if conf >= 0.70 else (0, 165, 255)
                        cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                        
                        # Draw label
                        label = f"Armyworm: {conf:.0%}"
                        cv2.putText(display_frame, label, (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Add statistics overlay
            fps = total_frames / elapsed if elapsed > 0 else 0
            stats_text = [
                f"FPS: {fps:.1f}",
                f"Detections: {total_detections}",
                f"Spray Attempts: {total_spray_attempts}",
                f"Successful Sprays: {total_sprays}",
                f"Time: {elapsed:.1f}s"
            ]
            
            y_offset = 60
            for i, text in enumerate(stats_text):
                cv2.putText(display_frame, text, (10, y_offset + i*25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show frame
            cv2.imshow("Autonomous Drone Sprinkler - Live Simulation", display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(FRAME_INTERVAL_MS) & 0xFF
            if key == ord('q'):
                logger.info("\n🛑 Simulation stopped by user")
                break
            
            # Maintain frame rate
            time.sleep(FRAME_INTERVAL_MS / 1000.0)
    
    except KeyboardInterrupt:
        logger.info("\n🛑 Simulation interrupted by user")
    
    finally:
        cv2.destroyAllWindows()
        
        # Print final statistics
        elapsed = time.time() - start_time
        print("\n" + "="*80)
        print(" SIMULATION COMPLETED - FINAL STATISTICS")
        print("="*80)
        print(f"\n⏱️  Total Runtime:        {elapsed:.1f} seconds")
        print(f"📹 Frames Processed:     {total_frames}")
        print(f"🔍 Total Detections:     {total_detections}")
        print(f"🎯 Spray Attempts:       {total_spray_attempts}")
        print(f"🚿 Successful Sprays:    {total_sprays}")
        print(f"📊 Average FPS:          {total_frames/elapsed:.1f}")
        print(f"📈 Detection Rate:       {(total_detections/total_frames*100):.1f}%")
        if total_spray_attempts > 0:
            print(f"✅ Spray Success Rate:   {(total_sprays/total_spray_attempts*100):.1f}%")
        
        # ML Pipeline stats
        ml_stats = ml_pipeline.get_statistics()
        print(f"\n📊 ML Pipeline Performance:")
        print(f"   Average Inference Time: {ml_stats['avg_inference_time_ms']:.1f}ms")
        print(f"   Total Inferences:       {ml_stats['total_inferences']}")
        
        print("\n" + "="*80)
        print("✓ Simulation completed successfully!")
        print("="*80 + "\n")


if __name__ == "__main__":
    try:
        run_demo()
    except Exception as e:
        logger.error(f"Simulation error: {e}", exc_info=True)
        print("\n❌ Simulation encountered an error. See log above for details.")
