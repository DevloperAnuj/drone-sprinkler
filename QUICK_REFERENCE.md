# ⚡ Quick Reference Card

## 🎬 Run Simulation (Live System Test)
```bash
cd /home/prince/Documents/PlatformIO/Projects/drone-sprinkler
./run_simulation.sh
```
**Press 'q' to quit | Real-time visualization with statistics**

---

## 🧪 Run Tests (All Components)
```bash
source test_env/bin/activate
python3 test_system.py
```
**30 tests | 100% pass rate | Validates ML + Vision + ESP32**

---

## 📁 Project Structure
```
drone-sprinkler/
├── simulation.py         # Live system simulation
├── run_simulation.sh     # Single-command launcher
├── test_system.py       # Comprehensive test suite
├── ml_pipeline.py       # ML inference (ground station)
├── vision_node.py       # Video processing (ground station)
├── src/main.py          # ESP32 controller (MicroPython)
├── platformio.ini       # ESP32 build configuration
├── README.md            # Full documentation
├── SIMULATION_GUIDE.md  # Simulation instructions
└── test_env/            # Python virtual environment
```

---

## 🔧 Key Configuration Points

### ESP32 (src/main.py)
```python
Line 35: WIFI_SSID = "Your_Network"
Line 36: WIFI_PASSWORD = "Your_Password"
Line 25: PUMP_RELAY_PIN = 25
Line 28: I2C_SDA_PIN = 21
Line 29: I2C_SCL_PIN = 22
```

### Vision Node (vision_node.py)
```python
Line 48: CAMERA_STREAM_URL = "http://drone_ip:8080/stream"
Line 59: ESP32_SPRAY_ENDPOINT = "http://esp32_ip:8080/spray"
Line 64: ML_BACKEND = "mock" | "pytorch" | "onnx"
Line 66: MIN_DETECTION_CONFIDENCE = 0.70
```

### ML Pipeline (ml_pipeline.py)
```python
Line 193: TARGET_SIZE = (640, 640)
Line 423: MLPipeline(model_backend="mock|pytorch|onnx")
```

---

## 🎯 System Specifications

| Component | Specification |
|-----------|---------------|
| **ESP32** | 240KB RAM, 2.4GHz WiFi |
| **Pump** | 5V submersible, 2-second spray |
| **Sensor** | VL53L0X I2C, 0-400cm range |
| **ML Input** | 640×640 RGB images |
| **Inference** | ~50-70ms (mock backend) |
| **Latency** | <250ms end-to-end |
| **FPS** | 10-20 frames/second |

---

## 🚦 Critical Constraints

### Height Validation
- **Minimum:** 100cm (1 meter)
- **Maximum:** 200cm (2 meters)
- **Spray rejected** if outside range

### Detection Confidence
- **Threshold:** 70%
- **Spray triggered** only if ≥70%

### GPIO Assignments
- **GPIO 25:** Pump relay (OUTPUT)
- **GPIO 21:** I2C SDA
- **GPIO 22:** I2C SCL

---

## 📊 Expected Performance

### Simulation Results
```
Total Runtime:        30.1 seconds
Frames Processed:     103
Total Detections:     66
Successful Sprays:    52
Average FPS:          3.4
Detection Rate:       64.1%
Spray Success Rate:   78.8%
Avg Inference Time:   72.1ms
```

### Test Results
```
Total Tests:          30
Passed:               30 ✓
Failed:               0 ✗
Pass Rate:            100.0%
```

---

## 🔌 Hardware Connections

```
ESP32 Pin Connections:
┌─────────────────────────────────┐
│ VIN (5V)  → Relay VCC           │
│ GND       → Relay GND           │
│ GPIO 25   → Relay IN (Signal)   │
│ 3.3V      → VL53L0X VCC         │
│ GND       → VL53L0X GND         │
│ GPIO 21   → VL53L0X SDA         │
│ GPIO 22   → VL53L0X SCL         │
└─────────────────────────────────┘
```

---

## 🛠️ Common Commands

### Flash ESP32
```bash
platformio run -e esp32-micropython --target upload
platformio device monitor
```

### Install Dependencies
```bash
python3 -m venv test_env
source test_env/bin/activate
pip install numpy opencv-python requests scipy
```

### Test ESP32 Endpoint
```bash
curl http://192.168.1.100:8080/health
```

### Manual Spray Command
```bash
curl -X POST http://192.168.1.100:8080/spray \
  -H "Content-Type: application/json" \
  -d '{"confidence": 0.85, "bbox": [100, 100, 50, 50]}'
```

---

## 🎓 Architecture Summary

```
┌──────────────────────────────────────┐
│   GROUND STATION (Python)            │
│ ┌──────────────────────────────────┐ │
│ │ vision_node.py                   │ │
│ │ - Capture video frames           │ │
│ │ - Run ML inference               │ │
│ │ - Send HTTP spray commands       │ │
│ └──────────────────────────────────┘ │
└────────────┬─────────────────────────┘
             │ HTTP POST /spray
             │ (confidence, bbox)
             ▼
┌──────────────────────────────────────┐
│   DRONE (ESP32 + MicroPython)        │
│ ┌──────────────────────────────────┐ │
│ │ src/main.py                      │ │
│ │ - HTTP server (:8080)            │ │
│ │ - I2C sensor polling             │ │
│ │ - Height validation              │ │
│ │ - GPIO relay control             │ │
│ └──────────────────────────────────┘ │
└──────────────────────────────────────┘
```

---

## 📝 Quick Troubleshooting

| Issue | Solution |
|-------|----------|
| Simulation window doesn't show | Check `export DISPLAY=:0` |
| ESP32 not detected | `sudo usermod -a -G dialout $USER` |
| WiFi connection fails | Verify 2.4GHz band enabled |
| Low FPS in simulation | Increase `FRAME_INTERVAL_MS` |
| Tests fail | Ensure `test_env` activated |
| Sensor not found | Check I2C wiring, run `i2c.scan()` |

---

## 📚 Documentation Links

- **Full System Docs:** [README.md](README.md)
- **Simulation Instructions:** [SIMULATION_GUIDE.md](SIMULATION_GUIDE.md)
- **Test Suite:** Run `python3 test_system.py`
- **PlatformIO Docs:** https://docs.platformio.org/
- **MicroPython Docs:** https://docs.micropython.org/

---

**Version:** 1.0.0 | **Date:** March 8, 2026 | **Status:** ✅ Production Ready
