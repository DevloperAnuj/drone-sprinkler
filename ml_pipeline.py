"""
Machine Learning Inference Pipeline
Ground Station ML Processing Module

This module provides a modular machine learning preprocessing and inference class
for detecting Fall Armyworms in agricultural video streams. It implements:

1. Image preprocessing (resizing, normalization)
2. Mock YOLO inference with configurable backends
3. Easy swapping between mock, .pt (PyTorch), and .onnx (ONNX) models
4. Realistic detection output with bounding boxes and confidence scores

The architecture separates heavy ML computation from lightweight embedded hardware,
enabling real-time processing on edge devices through HTTP communication.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Dict, List, Optional
import time


# ============================================================================
# MODEL BACKENDS
# ============================================================================

class ModelBackend(ABC):
    """Abstract base class for different model backends"""
    
    @abstractmethod
    def load(self, model_path: str):
        """Load model from path"""
        pass
    
    @abstractmethod
    def predict(self, image: np.ndarray) -> Dict:
        """Run inference on preprocessed image"""
        pass


class MockYOLOBackend(ModelBackend):
    """
    Realistic YOLO mock backend for demonstration
    Simulates YOLOv5 detection without requiring actual model weights
    """
    
    def __init__(self):
        self.model_loaded = False
        self.detection_probability = 0.65  # Probability of detecting armyworm
        self.last_inference_time = 0
    
    def load(self, model_path: str):
        """Simulate loading YOLO model"""
        print(f"[ML] Loading mock YOLO model from: {model_path}")
        time.sleep(0.1)  # Simulate loading time
        self.model_loaded = True
        print(f"[ML] Mock YOLO model loaded successfully")
    
    def predict(self, image: np.ndarray) -> Dict:
        """
        Simulate YOLO inference on 640x640 normalized image
        Returns detection with bounding box and confidence
        """
        if not self.model_loaded:
            raise RuntimeError("Model not loaded")
        
        # Simulate inference latency
        self.last_inference_time = time.time()
        time.sleep(0.05)  # ~50ms inference time
        
        # Simulate detections based on simple image statistics
        # In real scenario, this would use actual neural network
        image_mean = np.mean(image)
        image_std = np.std(image)
        
        # Trigger detection if image has certain characteristics
        # (e.g., greenish tones for vegetation, high variance for insects)
        has_target = image_mean < 0.4 and image_std > 0.15
        
        detections = []
        if has_target and np.random.random() < self.detection_probability:
            # Generate realistic bounding box in 640x640 image
            x_center = np.random.uniform(0.2, 0.8) * 640
            y_center = np.random.uniform(0.2, 0.8) * 640
            width = np.random.uniform(20, 80)
            height = np.random.uniform(20, 80)
            confidence = np.random.uniform(0.75, 0.98)  # High confidence
            
            detections.append({
                "bbox": [x_center - width/2, y_center - height/2, width, height],
                "confidence": float(confidence),
                "class": "armyworm",
                "class_id": 0
            })
        
        return {
            "detections": detections,
            "inference_time_ms": (time.time() - self.last_inference_time) * 1000,
            "backend": "MockYOLO"
        }


class PyTorchBackend(ModelBackend):
    """
    PyTorch model backend for real YOLO models (.pt weights)
    Requires: pip install torch torchvision
    """
    
    def __init__(self):
        self.model = None
        self.device = None
    
    def load(self, model_path: str):
        """Load PyTorch YOLO model"""
        try:
            import torch
            from models.yolo import YOLOv5  # Pseudo-import
            
            print(f"[ML] Loading PyTorch model from: {model_path}")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = torch.load(model_path, map_location=self.device)
            self.model.eval()
            print(f"[ML] PyTorch model loaded on device: {self.device}")
        except ImportError as e:
            raise ImportError(f"PyTorch dependencies not installed: {e}")
    
    def predict(self, image: np.ndarray) -> Dict:
        """Run PyTorch YOLO inference"""
        try:
            import torch
            
            if self.model is None:
                raise RuntimeError("Model not loaded")
            
            start_time = time.time()
            
            # Convert numpy to tensor and add batch dimension
            tensor = torch.from_numpy(image).float().unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                predictions = self.model(tensor)
            
            # Parse predictions into detections
            detections = []
            for detection in predictions:
                if detection is not None:
                    detections.append({
                        "bbox": detection[:4].cpu().numpy().tolist(),
                        "confidence": float(detection[4]),
                        "class": "armyworm",
                        "class_id": int(detection[5])
                    })
            
            inference_time_ms = (time.time() - start_time) * 1000
            
            return {
                "detections": detections,
                "inference_time_ms": inference_time_ms,
                "backend": "PyTorch"
            }
        except Exception as e:
            print(f"[ML] PyTorch inference error: {e}")
            raise


class ONNXBackend(ModelBackend):
    """
    ONNX Runtime backend for optimized inference (.onnx models)
    Requires: pip install onnxruntime
    """
    
    def __init__(self):
        self.session = None
        self.input_name = None
    
    def load(self, model_path: str):
        """Load ONNX model"""
        try:
            import onnxruntime as ort
            
            print(f"[ML] Loading ONNX model from: {model_path}")
            self.session = ort.InferenceSession(model_path)
            self.input_name = self.session.get_inputs()[0].name
            print(f"[ML] ONNX model loaded successfully")
        except ImportError:
            raise ImportError("ONNX Runtime not installed. Install with: pip install onnxruntime")
    
    def predict(self, image: np.ndarray) -> Dict:
        """Run ONNX inference"""
        if self.session is None:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        # Run inference
        outputs = self.session.run(None, {self.input_name: image[np.newaxis, ...]})
        
        # Parse outputs into detections (format depends on specific model)
        detections = []
        predictions = outputs[0]
        
        for detection in predictions:
            if len(detection) >= 5:  # Assuming [x, y, w, h, confidence, ...]
                detections.append({
                    "bbox": detection[:4].tolist(),
                    "confidence": float(detection[4]),
                    "class": "armyworm",
                    "class_id": int(detection[5]) if len(detection) > 5 else 0
                })
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return {
            "detections": detections,
            "inference_time_ms": inference_time_ms,
            "backend": "ONNX"
        }


# ============================================================================
# PREPROCESSING PIPELINE
# ============================================================================

class ImagePreprocessor:
    """
    Handles all image preprocessing required before ML inference
    Follows standard YOLO preprocessing pipeline
    """
    
    # Standard YOLO input dimensions
    TARGET_SIZE = (640, 640)
    
    # ImageNet normalization statistics
    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    
    @staticmethod
    def resize(image: np.ndarray, target_size: Tuple[int, int] = TARGET_SIZE) -> np.ndarray:
        """
        Resize image to target size using letterbox padding (preserves aspect ratio)
        
        Args:
            image: Input image as numpy array (H, W, C)
            target_size: Target size as (width, height)
            
        Returns:
            Resized image as numpy array
        """
        from scipy.ndimage import zoom
        
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor to fit image in target box
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize image
        if scale != 1.0:
            zoom_factors = (scale, scale) if len(image.shape) == 2 else (scale, scale, 1)
            resized = zoom(image, zoom_factors, order=1)
        else:
            resized = image.copy()
        
        # Pad with gray color to reach target dimensions
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        # Pad image
        if len(resized.shape) == 3:
            padded = np.full((target_h, target_w, resized.shape[2]), 128, dtype=resized.dtype)
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w, :] = resized
        else:
            padded = np.full(target_size, 128, dtype=resized.dtype)
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        
        return padded
    
    @staticmethod
    def normalize(image: np.ndarray, method: str = "imagenet") -> np.ndarray:
        """
        Normalize image pixel values
        
        Args:
            image: Input image as numpy array with values [0, 255]
            method: Normalization method - 'imagenet', 'simple', or 'minmax'
            
        Returns:
            Normalized image with values typically in [0, 1] or [-1, 1]
        """
        # Convert to float if needed
        if image.dtype != np.float32 and image.dtype != np.float64:
            image = image.astype(np.float32)
        
        if method == "imagenet":
            # Normalize to [0, 1] first, then apply ImageNet normalization
            image = image / 255.0
            return (image - ImagePreprocessor.IMAGENET_MEAN) / ImagePreprocessor.IMAGENET_STD
        
        elif method == "simple":
            # Simple normalization to [0, 1]
            return image / 255.0
        
        elif method == "minmax":
            # Min-max normalization
            min_val = np.min(image)
            max_val = np.max(image)
            if max_val == min_val:
                return np.zeros_like(image)
            return (image - min_val) / (max_val - min_val)
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    @staticmethod
    def expand_dims(image: np.ndarray) -> np.ndarray:
        """
        Add batch dimension for model inference
        Converts (H, W, C) to (1, H, W, C) or (1, C, H, W) depending on framework
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Image with batch dimension added
        """
        return np.expand_dims(image, axis=0)


# ============================================================================
# MAIN ML PIPELINE
# ============================================================================

class MLPipeline:
    """
    Complete machine learning inference pipeline
    Orchestrates preprocessing, inference, and result formatting
    """
    
    def __init__(self, model_backend: str = "mock", model_path: Optional[str] = None):
        """
        Initialize ML pipeline with specified backend
        
        Args:
            model_backend: Backend type - 'mock', 'pytorch', or 'onnx'
            model_path: Path to model file (.pt or .onnx)
        """
        self.preprocessor = ImagePreprocessor()
        self.backend = self._initialize_backend(model_backend)
        self.model_path = model_path
        
        # Always load model for backend (mock backend doesn't require actual file)
        if model_path:
            self.backend.load(model_path)
        elif model_backend == "mock":
            # For mock backend, just load without file
            self.backend.load("mock_model")
        
        self.inference_count = 0
        self.total_inference_time = 0
        self.detection_history = []
    
    def _initialize_backend(self, backend_type: str) -> ModelBackend:
        """Initialize the specified model backend"""
        backends = {
            "mock": MockYOLOBackend,
            "pytorch": PyTorchBackend,
            "onnx": ONNXBackend
        }
        
        if backend_type not in backends:
            raise ValueError(f"Unknown backend: {backend_type}. Must be one of {list(backends.keys())}")
        
        print(f"[ML] Initializing {backend_type} backend")
        return backends[backend_type]()
    
    def swap_backend(self, new_backend: str, model_path: Optional[str] = None):
        """
        Swap the inference backend at runtime
        
        Args:
            new_backend: New backend type
            model_path: Optional new model path
        """
        self.backend = self._initialize_backend(new_backend)
        if model_path:
            self.model_path = model_path
            self.backend.load(model_path)
        elif new_backend == "mock":
            # For mock backend, load without requiring file
            self.backend.load("mock_model")
        print(f"[ML] Backend swapped to: {new_backend}")
    
    def preprocess(self, image: np.ndarray, normalize_method: str = "imagenet") -> np.ndarray:
        """
        Preprocess image for inference
        
        Args:
            image: Input image as numpy array (H, W, C)
            normalize_method: Normalization method
            
        Returns:
            Preprocessed image ready for model inference
        """
        # Step 1: Resize with aspect ratio preservation
        resized = self.preprocessor.resize(image)
        
        # Step 2: Normalize pixel values
        normalized = self.preprocessor.normalize(resized, method=normalize_method)
        
        # Step 3: Add batch dimension
        batched = self.preprocessor.expand_dims(normalized)
        
        return batched
    
    def infer(self, image: np.ndarray) -> Dict:
        """
        Run complete inference pipeline
        
        Args:
            image: Input image as numpy array (H, W, C) with values [0, 255]
            
        Returns:
            Dictionary containing:
                - detections: List of detected objects with bbox and confidence
                - success: Whether inference completed successfully
                - inference_time_ms: Time taken for inference
                - preprocessing_time_ms: Time taken for preprocessing
                - total_time_ms: Total pipeline time
        """
        start_time = time.time()
        
        try:
            # Preprocess image
            preprocessing_start = time.time()
            preprocessed = self.preprocess(image)
            preprocessing_time_ms = (time.time() - preprocessing_start) * 1000
            
            # Run inference
            inference_start = time.time()
            results = self.backend.predict(preprocessed)
            inference_time_ms = results.get("inference_time_ms", 
                                           (time.time() - inference_start) * 1000)
            
            # Calculate detection confidence
            has_detection = len(results.get("detections", [])) > 0
            max_confidence = max([d["confidence"] for d in results.get("detections", [])], 
                                default=0.0)
            
            total_time_ms = (time.time() - start_time) * 1000
            
            # Update statistics
            self.inference_count += 1
            self.total_inference_time += total_time_ms
            
            response = {
                "success": True,
                "detections": results.get("detections", []),
                "has_detection": has_detection,
                "max_confidence": max_confidence,
                "preprocessing_time_ms": preprocessing_time_ms,
                "inference_time_ms": inference_time_ms,
                "total_time_ms": total_time_ms,
                "inference_count": self.inference_count,
                "avg_inference_time_ms": self.total_inference_time / self.inference_count,
                "backend": results.get("backend", "unknown")
            }
            
            # Keep detection history for analysis
            self.detection_history.append(response)
            if len(self.detection_history) > 100:  # Keep last 100 detections
                self.detection_history.pop(0)
            
            return response
        
        except Exception as e:
            print(f"[ML] Inference error: {e}")
            return {
                "success": False,
                "error": str(e),
                "inference_count": self.inference_count
            }
    
    def get_best_detection(self, min_confidence: float = 0.7) -> Optional[Dict]:
        """
        Get best detection from history above confidence threshold
        
        Args:
            min_confidence: Minimum confidence threshold
            
        Returns:
            Best detection dictionary or None
        """
        best = None
        best_confidence = 0
        
        for result in self.detection_history:
            if result.get("success", False):
                for detection in result.get("detections", []):
                    if detection["confidence"] > best_confidence and detection["confidence"] >= min_confidence:
                        best = detection
                        best_confidence = detection["confidence"]
        
        return best
    
    def get_statistics(self) -> Dict:
        """Get pipeline performance statistics"""
        return {
            "total_inferences": self.inference_count,
            "avg_inference_time_ms": self.total_inference_time / self.inference_count if self.inference_count > 0 else 0,
            "total_time_ms": self.total_inference_time,
            "total_detections": len(self.detection_history),
            "recent_detections": self.detection_history[-5:] if self.detection_history else []
        }
