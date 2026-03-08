"""
System Integration Test Suite
Test ML Pipeline, Vision Node, and ESP32 Logic

Run with: python3 test_system.py
"""

import sys
import os
import time
import numpy as np
import logging
import ast
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

# Test counters
tests_passed = 0
tests_failed = 0
tests_total = 0


# ============================================================================
# TEST UTILITIES
# ============================================================================

def assert_equal(actual, expected, msg=""):
    """Assert equality with message"""
    if actual != expected:
        raise AssertionError(f"{msg} | Expected: {expected}, Got: {actual}")


def assert_true(condition, msg=""):
    """Assert condition is true"""
    if not condition:
        raise AssertionError(f"{msg} | Expected True")


def assert_in_range(value, min_val, max_val, msg=""):
    """Assert value is within range"""
    if not (min_val <= value <= max_val):
        raise AssertionError(f"{msg} | {value} not in range [{min_val}, {max_val}]")


def run_test(test_name, test_func):
    """Run a single test"""
    global tests_passed, tests_failed, tests_total
    tests_total += 1
    try:
        test_func()
        tests_passed += 1
        logger.info(f"✓ PASSED: {test_name}")
        return True
    except AssertionError as e:
        tests_failed += 1
        logger.error(f"✗ FAILED: {test_name} - {e}")
        return False
    except Exception as e:
        tests_failed += 1
        logger.error(f"✗ ERROR: {test_name} - {e}")
        return False


# ============================================================================
# ML PIPELINE TESTS
# ============================================================================

def test_ml_import():
    """Test that ML pipeline can be imported"""
    from ml_pipeline import MLPipeline, ImagePreprocessor, MockYOLOBackend
    logger.info("✓ ML Pipeline imported successfully")


def test_ml_preprocessor_resize():
    """Test image resizing to 640x640"""
    from ml_pipeline import ImagePreprocessor
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    resized = ImagePreprocessor.resize(test_image)
    assert_equal(resized.shape[0], 640, "Height should be 640")
    assert_equal(resized.shape[1], 640, "Width should be 640")
    assert_equal(resized.shape[2], 3, "Channels should be 3")


def test_ml_preprocessor_normalize():
    """Test image normalization"""
    from ml_pipeline import ImagePreprocessor
    test_image = np.ones((640, 640, 3), dtype=np.float32) * 128
    normalized = ImagePreprocessor.normalize(test_image, method="simple")
    assert_in_range(normalized[0, 0, 0], 0.4, 0.6, "Normalized value should be around 0.5")


def test_ml_preprocessor_expand_dims():
    """Test batch dimension expansion"""
    from ml_pipeline import ImagePreprocessor
    test_image = np.random.rand(640, 640, 3)
    batched = ImagePreprocessor.expand_dims(test_image)
    assert_equal(batched.shape[0], 1, "Batch dimension should be 1")
    assert_equal(batched.shape[1], 640, "Height should be 640")


def test_mock_backend_init():
    """Test MockYOLO backend initialization"""
    from ml_pipeline import MockYOLOBackend
    backend = MockYOLOBackend()
    assert_true(not backend.model_loaded, "Model should not be loaded initially")
    backend.load("mock_model.pt")
    assert_true(backend.model_loaded, "Model should be loaded after load()")


def test_mock_backend_predict():
    """Test MockYOLO inference"""
    from ml_pipeline import MockYOLOBackend
    backend = MockYOLOBackend()
    backend.load("mock_model.pt")
    test_image = np.random.rand(1, 640, 640, 3).astype(np.float32)
    result = backend.predict(test_image)
    assert_true("detections" in result, "Result should have detections")
    assert_true("inference_time_ms" in result, "Result should have inference_time_ms")


def test_ml_pipeline_init():
    """Test MLPipeline initialization"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    assert_true(pipeline.backend is not None, "Backend should be initialized")
    assert_equal(pipeline.inference_count, 0, "Inference count should start at 0")


def test_ml_pipeline_inference():
    """Test end-to-end ML pipeline inference"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = pipeline.infer(test_image)
    assert_true(result["success"], "Inference should succeed")
    assert_true("detections" in result, "Result should have detections")
    assert_true("preprocessing_time_ms" in result, "Should have preprocessing time")


def test_ml_pipeline_stats():
    """Test ML pipeline statistics tracking"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    for i in range(3):
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pipeline.infer(test_image)
    stats = pipeline.get_statistics()
    assert_equal(stats["total_inferences"], 3, "Should have 3 inferences")
    assert_true(stats["avg_inference_time_ms"] > 0, "Average time should be positive")


def test_ml_pipeline_swap():
    """Test runtime backend swapping"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    pipeline.swap_backend("mock")
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = pipeline.infer(test_image)
    assert_true(result["success"], "Inference should work after backend swap")


# ============================================================================
# VISION NODE TESTS
# ============================================================================

def test_vision_import():
    """Test that vision node can be imported"""
    from vision_node import (
        VisionNode, VisionNodeConfig, DetectionFilter, 
        SprayController, VideoCapture
    )
    logger.info("✓ Vision Node imported successfully")


def test_vision_config():
    """Test VisionNodeConfig"""
    from vision_node import VisionNodeConfig
    config = VisionNodeConfig()
    assert_true(config.CAMERA_STREAM_URL, "Stream URL should be configured")
    assert_true(config.ESP32_SPRAY_ENDPOINT, "ESP32 endpoint should be configured")
    assert_true(config.MIN_DETECTION_CONFIDENCE > 0, "Confidence threshold should be positive")


def test_detection_filter():
    """Test DetectionFilter initialization"""
    from vision_node import DetectionFilter
    filter = DetectionFilter(buffer_size=5, min_frames_between_spray=30)
    assert_equal(filter.buffer_size, 5, "Buffer size should match")
    assert_equal(filter.min_frames_between_spray, 30, "Spray interval should match")


def test_detection_filter_spam():
    """Test detection filter spam protection"""
    from vision_node import DetectionFilter
    filter = DetectionFilter(buffer_size=5, min_frames_between_spray=30)
    filter.update(0)
    detection = {"confidence": 0.9, "bbox": [100, 100, 50, 50]}
    
    # First detection within buffer requires 2 consistent detections
    result1 = filter.add_detection(detection)
    # Might be False if we don't have enough consistent detections yet
    
    # Add another detection
    result2 = filter.add_detection(detection)
    # With 2 consistent high-confidence detections, should trigger
    assert_true(result1 or result2, "At least one detection should trigger after consistent buffer fills")
    
    # Manually confirm spray to set last_spray_frame
    filter.confirm_spray()
    
    # Try again immediately after spray (should be blocked)
    filter.frame_count = 5  # Only 5 frames after spray
    result3 = filter.add_detection(detection)
    assert_true(not result3, "Should reject detection too soon after spray")


def test_spray_controller():
    """Test SprayController initialization"""
    from vision_node import SprayController
    controller = SprayController(
        esp32_url="http://192.168.1.100:8080/spray",
        timeout_sec=5
    )
    assert_equal(controller.successful_sprays, 0, "Initial successful sprays should be 0")
    assert_equal(controller.failed_sprays, 0, "Initial failed sprays should be 0")


def test_spray_controller_stats():
    """Test SprayController statistics"""
    from vision_node import SprayController
    controller = SprayController(
        esp32_url="http://192.168.1.100:8080/spray",
        timeout_sec=5
    )
    stats = controller.get_statistics()
    assert_true("successful_sprays" in stats, "Should have successful_sprays")
    assert_true("failed_sprays" in stats, "Should have failed_sprays")


def test_vision_node_init():
    """Test VisionNode initialization"""
    from vision_node import VisionNode, VisionNodeConfig
    config = VisionNodeConfig()
    config.SHOW_LIVE_FEED = False
    node = VisionNode(config)
    assert_true(node.ml_pipeline is not None, "ML pipeline should be initialized")
    assert_true(node.detection_filter is not None, "Detection filter should be initialized")


# ============================================================================
# ESP32 CODE VALIDATION TESTS
# ============================================================================

def test_esp32_syntax():
    """Validate ESP32 main.py Python syntax"""
    with open("src/main.py", "r") as f:
        code = f.read()
    ast.parse(code)
    logger.info("✓ ESP32 main.py has valid Python syntax")


def test_esp32_imports():
    """Check ESP32 has required MicroPython imports"""
    with open("src/main.py", "r") as f:
        content = f.read()
    required_imports = ["uasyncio", "machine", "network", "ujson"]
    for imp in required_imports:
        assert_true(imp in content, f"Should import {imp}")


def test_esp32_gpio_pins():
    """Check ESP32 GPIO pin configuration"""
    with open("src/main.py", "r") as f:
        content = f.read()
    assert_true("PUMP_RELAY_PIN = 25" in content, "Pump relay should use GPIO 25")
    assert_true("I2C_SDA_PIN = 21" in content, "SDA should be GPIO 21")
    assert_true("I2C_SCL_PIN = 22" in content, "SCL should be GPIO 22")


def test_esp32_height_constraints():
    """Check ESP32 height validation constraints"""
    with open("src/main.py", "r") as f:
        content = f.read()
    assert_true("MIN_SPRAY_HEIGHT_CM = 100" in content, "Min height should be 100cm")
    assert_true("MAX_SPRAY_HEIGHT_CM = 200" in content, "Max height should be 200cm")


def test_esp32_spray_timing():
    """Check ESP32 spray duration is exactly 2 seconds"""
    with open("src/main.py", "r") as f:
        content = f.read()
    assert_true("SPRAY_DURATION_MS = 2000" in content, "Spray duration should be 2000ms")


def test_esp32_async_pattern():
    """Check ESP32 uses async/await pattern"""
    with open("src/main.py", "r") as f:
        content = f.read()
    assert_true("async def" in content, "Should use async functions")
    assert_true("await" in content, "Should use await keyword")


def test_esp32_endpoints():
    """Check ESP32 implements required HTTP endpoints"""
    with open("src/main.py", "r") as f:
        content = f.read()
    assert_true("/spray" in content, "Should implement /spray endpoint")
    assert_true("/health" in content, "Should implement /health endpoint")


def test_platformio_config():
    """Validate platformio.ini configuration"""
    with open("platformio.ini", "r") as f:
        content = f.read()
    assert_true("framework = micropython" in content, "Should specify MicroPython framework")
    assert_true("esp32-micropython" in content, "Should have esp32-micropython environment")


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

def test_ml_spray_payload():
    """Test ML output can be formatted as spray payload"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = pipeline.infer(test_image)
    for detection in result.get("detections", []):
        payload = {
            "confidence": detection.get("confidence", 0),
            "bbox": detection.get("bbox", []),
        }
        assert_true(0 <= payload["confidence"] <= 1, "Confidence should be [0, 1]")
        assert_equal(len(payload["bbox"]), 4, "BBox should have 4 values")


def test_detection_workflow():
    """Test complete detection filtering workflow"""
    from vision_node import DetectionFilter
    filter = DetectionFilter(buffer_size=5, min_frames_between_spray=3)
    detections = [
        {"confidence": 0.85, "bbox": [100, 100, 50, 50]},
        {"confidence": 0.88, "bbox": [105, 105, 50, 50]},
        {"confidence": 0.82, "bbox": [110, 110, 50, 50]},
    ]
    filter.update(0)
    for i, detection in enumerate(detections):
        filter.add_detection(detection)
        filter.update(i + 1)


# ============================================================================
# PERFORMANCE TESTS
# ============================================================================

def test_ml_latency():
    """Test ML pipeline inference latency"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    start_time = time.time()
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = pipeline.infer(test_image)
    elapsed_ms = (time.time() - start_time) * 1000
    total_time = result.get("total_time_ms", 0)
    assert_in_range(total_time, 30, 200, "Total inference latency should be 30-200ms")


def test_preprocessing_perf():
    """Test image preprocessing speed"""
    from ml_pipeline import ImagePreprocessor
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    start_time = time.time()
    resized = ImagePreprocessor.resize(test_image)
    normalized = ImagePreprocessor.normalize(resized)
    batched = ImagePreprocessor.expand_dims(normalized)
    elapsed_ms = (time.time() - start_time) * 1000
    assert_in_range(elapsed_ms, 5, 50, "Preprocessing should take 5-50ms")


def test_throughput():
    """Test throughput with multiple inferences"""
    from ml_pipeline import MLPipeline
    pipeline = MLPipeline(model_backend="mock")
    start_time = time.time()
    num_inferences = 10
    for i in range(num_inferences):
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pipeline.infer(test_image)
    elapsed_sec = time.time() - start_time
    fps = num_inferences / elapsed_sec
    logger.info(f"Throughput: {fps:.1f} FPS")
    assert_true(fps > 2, "Should achieve at least 2 FPS for mock backend")


# ============================================================================
# TEST RUNNER
# ============================================================================

def main():
    """Execute all tests"""
    global tests_passed, tests_failed, tests_total
    
    logger.info("=" * 80)
    logger.info("AUTONOMOUS DRONE SPRINKLER SYSTEM - TEST SUITE")
    logger.info("=" * 80)
    logger.info("")
    
    # Print system info
    logger.info("System Information:")
    logger.info(f"  Python version: {sys.version.split()[0]}")
    logger.info(f"  NumPy version: {np.__version__}")
    try:
        import cv2
        logger.info(f"  OpenCV version: {cv2.__version__}")
    except:
        logger.warning("  OpenCV not available")
    logger.info("")
    
    # ML Pipeline Tests
    logger.info("=" * 80)
    logger.info("ML PIPELINE TESTS")
    logger.info("=" * 80)
    run_test("ML Pipeline Import", test_ml_import)
    run_test("ML Preprocessor Resize", test_ml_preprocessor_resize)
    run_test("ML Preprocessor Normalize", test_ml_preprocessor_normalize)
    run_test("ML Preprocessor Expand Dims", test_ml_preprocessor_expand_dims)
    run_test("MockYOLO Backend Init", test_mock_backend_init)
    run_test("MockYOLO Backend Predict", test_mock_backend_predict)
    run_test("ML Pipeline Init", test_ml_pipeline_init)
    run_test("ML Pipeline Inference", test_ml_pipeline_inference)
    run_test("ML Pipeline Statistics", test_ml_pipeline_stats)
    run_test("ML Pipeline Backend Swap", test_ml_pipeline_swap)
    logger.info("")
    
    # Vision Node Tests
    logger.info("=" * 80)
    logger.info("VISION NODE TESTS")
    logger.info("=" * 80)
    run_test("Vision Node Import", test_vision_import)
    run_test("Vision Node Config", test_vision_config)
    run_test("Detection Filter Init", test_detection_filter)
    run_test("Detection Filter Spam Protection", test_detection_filter_spam)
    run_test("Spray Controller Init", test_spray_controller)
    run_test("Spray Controller Statistics", test_spray_controller_stats)
    run_test("Vision Node Initialization", test_vision_node_init)
    logger.info("")
    
    # ESP32 Code Validation
    logger.info("=" * 80)
    logger.info("ESP32 CODE VALIDATION")
    logger.info("=" * 80)
    run_test("ESP32 main.py Syntax", test_esp32_syntax)
    run_test("ESP32 Required Imports", test_esp32_imports)
    run_test("ESP32 GPIO Pin Configuration", test_esp32_gpio_pins)
    run_test("ESP32 Height Constraints", test_esp32_height_constraints)
    run_test("ESP32 Spray Duration", test_esp32_spray_timing)
    run_test("ESP32 Async Pattern", test_esp32_async_pattern)
    run_test("ESP32 HTTP Endpoints", test_esp32_endpoints)
    run_test("PlatformIO Configuration", test_platformio_config)
    logger.info("")
    
    # Integration Tests
    logger.info("=" * 80)
    logger.info("INTEGRATION TESTS")
    logger.info("=" * 80)
    run_test("ML to Spray Payload", test_ml_spray_payload)
    run_test("Detection Filtering Workflow", test_detection_workflow)
    logger.info("")
    
    # Performance Tests
    logger.info("=" * 80)
    logger.info("PERFORMANCE TESTS")
    logger.info("=" * 80)
    run_test("ML Pipeline Latency", test_ml_latency)
    run_test("Preprocessing Performance", test_preprocessing_perf)
    run_test("Throughput (10 inferences)", test_throughput)
    logger.info("")
    
    # Print summary
    logger.info("=" * 80)
    logger.info("TEST SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total Tests:  {tests_total}")
    logger.info(f"Passed:       {tests_passed} ✓")
    logger.info(f"Failed:       {tests_failed} ✗")
    if tests_total > 0:
        pass_rate = (tests_passed / tests_total) * 100
        logger.info(f"Pass Rate:    {pass_rate:.1f}%")
    logger.info("=" * 80)
    logger.info("")
    
    if tests_failed == 0:
        logger.info("✓✓✓ ALL TESTS PASSED ✓✓✓")
        return 0
    else:
        logger.error(f"✗✗✗ {tests_failed} TESTS FAILED ✗✗✗")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
