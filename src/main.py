"""
Autonomous Drone Sprinkler Hardware Controller
ESP32 MicroPython Implementation

This module implements a non-blocking asynchronous web server that:
1. Waits for spray commands from the vision processing ground station
2. Continuously monitors I2C distance sensor (VL53L0X) for optimal spraying height
3. Validates height constraints before activating the pump relay
4. Controls the pump via GPIO 25 with precise 2-second spray duration

Architecture: Distributed edge computing where heavy ML inference runs on ground station
and lightweight hardware control runs on ESP32, communicating via HTTP POST requests.

GPIO Wiring:
- GPIO 25: Pump Relay Control (Output, 5V submersible pump)
- GPIO 21: I2C SDA (Distance sensor communication)
- GPIO 22: I2C SCL (Distance sensor communication)
"""

import uasyncio as asyncio
import ujson as json
import machine
import network
import utime
from machine import Pin, I2C

# ============================================================================
# CONFIGURATION
# ============================================================================

# Pump Relay Configuration
PUMP_RELAY_PIN = 25
SPRAY_DURATION_MS = 2000  # 2 seconds

# I2C Distance Sensor Configuration (VL53L0X)
I2C_SDA_PIN = 21
I2C_SCL_PIN = 22
I2C_FREQUENCY = 100000  # 100 kHz
VL53L0X_ADDRESS = 0x29  # Default I2C address for VL53L0X

# Spray Height Constraints (in centimeters)
MIN_SPRAY_HEIGHT_CM = 100  # 1 meter
MAX_SPRAY_HEIGHT_CM = 200  # 2 meters

# WiFi Configuration
WIFI_SSID = "DroneNetwork"
WIFI_PASSWORD = "SecurePassword123"
ESP32_IP = "192.168.1.100"
ESP32_PORT = 8080

# Web Server Configuration
REQUEST_TIMEOUT_MS = 5000
MAX_CONTENT_LENGTH = 1024  # Max JSON payload size

# ============================================================================
# SENSOR INTERFACE
# ============================================================================

class VL53L0XSensor:
    """
    VL53L0X Time-of-Flight Distance Sensor Interface
    Communicates via I2C to measure distance in millimeters
    """
    
    def __init__(self, i2c, address=VL53L0X_ADDRESS):
        """Initialize the distance sensor"""
        self.i2c = i2c
        self.address = address
        self.distance_mm = 0
        self.last_read_time = 0
        self.read_interval_ms = 100  # Read every 100ms
        
    def begin(self):
        """Initialize sensor communication"""
        try:
            # Check if sensor is present on I2C bus
            devices = self.i2c.scan()
            if self.address in devices:
                print(f"[SENSOR] VL53L0X found at 0x{self.address:02x}")
                return True
            else:
                print(f"[SENSOR] ERROR: VL53L0X not found at 0x{self.address:02x}")
                print(f"[SENSOR] Available devices: {[hex(d) for d in devices]}")
                return False
        except Exception as e:
            print(f"[SENSOR] ERROR during initialization: {e}")
            return False
    
    async def update(self):
        """
        Non-blocking sensor read with debouncing
        Reads distance periodically without blocking the event loop
        """
        current_time = utime.ticks_ms()
        if utime.ticks_diff(current_time, self.last_read_time) >= self.read_interval_ms:
            try:
                # Simplified register read for distance (production code would include
                # full VL53L0X initialization sequence with timing budgets)
                data = self.i2c.readfrom(self.address, 2)
                # Distance in mm = (MSB << 8) | LSB (simplified; real impl needs calibration)
                self.distance_mm = (data[0] << 8) | data[1]
                self.last_read_time = current_time
                return self.distance_mm
            except Exception as e:
                print(f"[SENSOR] Read error: {e}")
                return None
        return self.distance_mm
    
    def get_distance_cm(self):
        """Return current distance in centimeters"""
        return self.distance_mm / 10.0
    
    def is_optimal_height(self):
        """Check if drone is within optimal spraying height range"""
        distance_cm = self.get_distance_cm()
        return MIN_SPRAY_HEIGHT_CM <= distance_cm <= MAX_SPRAY_HEIGHT_CM


# ============================================================================
# PUMP RELAY CONTROL
# ============================================================================

class PumpRelay:
    """
    5V Submersible Pump Relay Controller
    Manages GPIO 25 output to control the pump relay
    """
    
    def __init__(self, pin_number=PUMP_RELAY_PIN):
        """Initialize relay pin as output"""
        self.pin = Pin(pin_number, Pin.OUT)
        self.pin.off()  # Ensure pump is off at startup
        self.is_spraying = False
        self.spray_start_time = 0
        
    async def spray(self, duration_ms=SPRAY_DURATION_MS):
        """
        Activate pump for specified duration in non-blocking manner
        
        Args:
            duration_ms: Spray duration in milliseconds
        """
        if self.is_spraying:
            print("[PUMP] Spray already in progress, ignoring request")
            return
        
        print(f"[PUMP] Starting spray for {duration_ms}ms")
        self.pin.on()
        self.is_spraying = True
        self.spray_start_time = utime.ticks_ms()
        
        # Non-blocking wait
        while utime.ticks_diff(utime.ticks_ms(), self.spray_start_time) < duration_ms:
            await asyncio.sleep_ms(50)  # Yield control periodically
        
        self.pin.off()
        self.is_spraying = False
        print("[PUMP] Spray completed")
    
    def stop_immediately(self):
        """Emergency stop"""
        self.pin.off()
        self.is_spraying = False
        print("[PUMP] Emergency stop activated")


# ============================================================================
# WIFI CONNECTIVITY
# ============================================================================

class WiFiManager:
    """Manages WiFi connection for the ESP32"""
    
    def __init__(self, ssid=WIFI_SSID, password=WIFI_PASSWORD):
        """Initialize WiFi manager"""
        self.ssid = ssid
        self.password = password
        self.wlan = network.WLAN(network.STA_IF)
        
    def connect(self):
        """Establish WiFi connection"""
        print("[WIFI] Starting WiFi connection...")
        self.wlan.active(True)
        
        if not self.wlan.isconnected():
            print(f"[WIFI] Connecting to {self.ssid}...")
            self.wlan.connect(self.ssid, self.password)
            
            # Wait for connection (with timeout)
            timeout = 0
            while not self.wlan.isconnected() and timeout < 20:
                utime.sleep(0.5)
                timeout += 1
        
        if self.wlan.isconnected():
            print(f"[WIFI] Connected! IP: {self.wlan.ifconfig()[0]}")
            return True
        else:
            print("[WIFI] Failed to connect")
            return False
    
    def get_ip(self):
        """Get current IP address"""
        return self.wlan.ifconfig()[0] if self.wlan.isconnected() else None


# ============================================================================
# HTTP SERVER
# ============================================================================

class SprayController:
    """
    Main controller orchestrating the spray system
    Integrates sensor monitoring, relay control, and HTTP server
    """
    
    def __init__(self):
        """Initialize spray controller components"""
        self.pump = PumpRelay()
        self.sensor = VL53L0XSensor(I2C(0, scl=Pin(I2C_SCL_PIN), sda=Pin(I2C_SDA_PIN)))
        self.wifi = WiFiManager()
        self.running = False
        self.server_socket = None
        
    async def initialize(self):
        """Initialize all subsystems"""
        print("[INIT] Starting Spray Controller Initialization...")
        
        # Initialize WiFi
        if not self.wifi.connect():
            print("[INIT] ERROR: WiFi connection failed")
            return False
        
        # Initialize sensor
        if not self.sensor.begin():
            print("[INIT] WARNING: Sensor initialization failed - will continue without sensor validation")
        
        print("[INIT] Initialization complete")
        return True
    
    async def handle_spray_request(self, request_data):
        """
        Process spray request from vision system
        
        Args:
            request_data: JSON dict with detection data
            
        Returns:
            Response dict with status and reason
        """
        try:
            # Validate request format
            if not isinstance(request_data, dict):
                return {"success": False, "reason": "Invalid request format"}
            
            # Check if detection confidence is provided
            if "confidence" not in request_data:
                return {"success": False, "reason": "Missing confidence field"}
            
            confidence = request_data.get("confidence", 0)
            if confidence < 0.7:  # Require 70% confidence
                return {"success": False, "reason": f"Low confidence: {confidence}"}
            
            # Validate height constraint
            await self.sensor.update()
            if not self.sensor.is_optimal_height():
                distance_cm = self.sensor.get_distance_cm()
                return {
                    "success": False,
                    "reason": f"Height out of range: {distance_cm:.1f}cm (valid: {MIN_SPRAY_HEIGHT_CM}-{MAX_SPRAY_HEIGHT_CM}cm)"
                }
            
            # Height is valid, proceed with spray
            print(f"[SPRAY] Request approved - Confidence: {confidence}, Height: {self.sensor.get_distance_cm():.1f}cm")
            await self.pump.spray(SPRAY_DURATION_MS)
            
            return {
                "success": True,
                "reason": "Spray completed successfully",
                "distance_cm": self.sensor.get_distance_cm(),
                "confidence": confidence
            }
        
        except Exception as e:
            print(f"[SPRAY] Error processing request: {e}")
            return {"success": False, "reason": f"Server error: {str(e)}"}
    
    async def http_handler(self, reader, writer):
        """
        HTTP request handler for incoming spray commands
        Non-blocking handler for POST /spray endpoint
        """
        try:
            # Read HTTP request line
            request_line = await asyncio.wait_for(reader.readline(), timeout_ms=REQUEST_TIMEOUT_MS)
            request_line = request_line.decode().strip()
            
            if not request_line:
                return
            
            print(f"[HTTP] {request_line}")
            
            # Parse request
            parts = request_line.split()
            if len(parts) < 3:
                writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                await writer.aclose()
                return
            
            method = parts[0]
            path = parts[1]
            
            # Read headers to find Content-Length
            content_length = 0
            while True:
                header = await asyncio.wait_for(reader.readline(), timeout_ms=REQUEST_TIMEOUT_MS)
                header = header.decode().strip()
                if not header:
                    break
                if header.lower().startswith("content-length:"):
                    content_length = int(header.split(":")[-1].strip())
            
            response_body = {"success": False, "reason": "Unknown endpoint"}
            status = "404 Not Found"
            
            # Handle POST /spray endpoint
            if method == "POST" and path == "/spray":
                # Read JSON body
                if content_length > 0 and content_length <= MAX_CONTENT_LENGTH:
                    body = await asyncio.wait_for(reader.readexactly(content_length), 
                                                   timeout_ms=REQUEST_TIMEOUT_MS)
                    try:
                        request_data = json.loads(body.decode())
                        response_body = await self.handle_spray_request(request_data)
                        status = "200 OK" if response_body.get("success") else "400 Bad Request"
                    except json.JSONDecodeError:
                        response_body = {"success": False, "reason": "Invalid JSON"}
                        status = "400 Bad Request"
                else:
                    response_body = {"success": False, "reason": "Content-Length invalid or missing"}
                    status = "400 Bad Request"
            
            elif path == "/health" and method == "GET":
                response_body = {
                    "status": "healthy",
                    "distance_cm": self.sensor.get_distance_cm(),
                    "optimal_height": self.sensor.is_optimal_height()
                }
                status = "200 OK"
            
            # Send HTTP response
            response = f"HTTP/1.1 {status}\r\n"
            response += "Content-Type: application/json\r\n"
            response_json = json.dumps(response_body).encode()
            response += f"Content-Length: {len(response_json)}\r\n"
            response += "Connection: close\r\n\r\n"
            
            writer.write(response.encode())
            writer.write(response_json)
            await writer.aclose()
        
        except asyncio.TimeoutError:
            print("[HTTP] Request timeout")
            try:
                writer.write(b"HTTP/1.1 408 Request Timeout\r\n\r\n")
                await writer.aclose()
            except:
                pass
        except Exception as e:
            print(f"[HTTP] Handler error: {e}")
            try:
                await writer.aclose()
            except:
                pass
    
    async def run_server(self):
        """Start the async HTTP server"""
        print(f"[SERVER] Starting on port {ESP32_PORT}...")
        server = await asyncio.start_server(
            self.http_handler,
            "0.0.0.0",
            ESP32_PORT,
            backlog=2
        )
        print(f"[SERVER] Listening on 0.0.0.0:{ESP32_PORT}")
        async with server:
            await server.wait_closed()
    
    async def sensor_monitor(self):
        """Continuous sensor monitoring task"""
        print("[MONITOR] Sensor monitor started")
        while self.running:
            try:
                await self.sensor.update()
                distance_cm = self.sensor.get_distance_cm()
                is_optimal = self.sensor.is_optimal_height()
                print(f"[MONITOR] Distance: {distance_cm:.1f}cm | Optimal: {is_optimal}")
                await asyncio.sleep_ms(1000)  # Update every 1 second
            except Exception as e:
                print(f"[MONITOR] Error: {e}")
                await asyncio.sleep_ms(1000)
    
    async def run(self):
        """Main application loop"""
        if not await self.initialize():
            print("[MAIN] Failed to initialize system")
            return
        
        self.running = True
        
        try:
            # Create concurrent tasks for server and monitoring
            await asyncio.gather(
                self.run_server(),
                self.sensor_monitor()
            )
        except KeyboardInterrupt:
            print("\n[MAIN] Shutting down...")
        finally:
            self.running = False
            self.pump.stop_immediately()


# ============================================================================
# ENTRY POINT
# ============================================================================

async def main():
    """Application entry point"""
    controller = SprayController()
    await controller.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"[FATAL] {e}")
        machine.reset()
