# ESP32-CAM Health Vision Firmware (Production v2.0)

Dedicated capture-only firmware for the **AI-Thinker ESP32-CAM (OV2640)** module.

## Architecture & Capabilities
- **Capture & Transport Only**: Streams live JPEG previews (`SPRV`) and high-resolution on-demand frames (`SCAP`) over WebSocket (`ws://` or Azure TLS `wss://`) to `/api/v1/vision/esp32-cam/device-ws` or `scripts/vision/local_vision_gateway.py`.
- **Resilient Connectivity**: Boot-time brownout suppression, 2.4 GHz network diagnostics (detects iPhone/Android 5 GHz mismatch), dual-SSID failover, fast hotspot auto-reconnect, and automatic `172.20.10.x` subnet backend discovery.
- **Skin-True OV2640 Calibration**: Neutral white balance and gamma without chromatic distortion, with onboard white flash LED kept OFF during facial observation.
- **Local HTTP Fallback (Port 81)**: `http://<esp32-ip>:81/stream`, `/capture`, and `/status` for direct LAN verification.
- **Isolated Hardware**: Leaves `firmware/HealthMonitor_ESP8266/` and `firmware/HealthMonitor_ESP32/` completely independent.

## Arduino IDE Setup
1. Copy `config.example.h` to `config.h` (`config.h` is gitignored) and configure `WIFI_SSID`, `WIFI_PASSWORD`, `VISION_WS_HOST`, and `VISION_WS_PORT`.
   - For local FastAPI server: set `VISION_WS_USE_TLS false` and `VISION_WS_PORT 8000` (with FastAPI started on `--host 0.0.0.0`).
   - For Azure App Service: set `VISION_WS_USE_TLS true`, `VISION_WS_PORT 443`, and your `.azurewebsites.net` host (verified against embedded DigiCert Global Root G2 CA).
   - For privacy-first LAN inference: run `python scripts/vision/local_vision_gateway.py` on port `8765` and point `VISION_WS_PORT` to `8765`.
2. In Arduino IDE -> **Tools**:
   - **Board**: `AI Thinker ESP32-CAM`
   - **PSRAM**: `Enabled` (recommended for 640x480 VGA double-buffering; firmware falls back automatically if disabled)
   - **Partition Scheme**: `Huge APP (3MB No OTA/1MB SPIFFS)`
3. Install required libraries via Library Manager:
   - `ArduinoWebsockets` (by Gil Maimon)
   - `ArduinoJson` (v6.x or v7.x by Benoit Blanchon)
4. Flash and monitor Serial at `115200` baud. Once connected, `ESP32 Live` appears automatically in the **Health Vision** tab.
