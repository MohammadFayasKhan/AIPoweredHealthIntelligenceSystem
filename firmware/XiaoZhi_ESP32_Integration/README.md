# XiaoZhi AI Embedded Voice Assistant Integration

## 1. Distinction from Browser Groq Voice Mode
The **Browser Voice Assistant** captures microphone audio in the browser (`MediaRecorder`) and calls FastAPI REST endpoints backed directly by Groq Whisper STT and Canopy Labs Orpheus TTS.
By contrast, **XiaoZhi AI** (`78/xiaozhi-esp32`) is a dedicated **physical ESP32-S3 hardware voice terminal** running ESP-IDF C++ firmware with local wake-word detection (`ESP-SR`), I2S audio capture/playback, and WebSocket + JSON-RPC 2.0 MCP communication.

## 2. Recommended XiaoZhi Hardware Stack
- **MCU**: ESP32-S3-DevKitC-1 (N16R8: 16 MB Flash, 8 MB Octal PSRAM, required for Opus/WakeNet)
- **Microphone**: INMP441 I2S MEMS Microphone
- **Amplifier + Speaker**: MAX98357A I2S Class-D Amplifier + 4Ω 3W Speaker
- **Optional Display**: SSD1306 / ST7789 status display

*(Note: XiaoZhi audio firmware requires an ESP32-S3 with PSRAM + I2S mic/amp, whereas our sensor telemetry node runs on the standard ESP32 DevKit with MAX30102 + MLX90614ESF + DHT11 + SSD1306. Keeping them on two nodes prevents I2S audio DMA interrupts from starving 100 Hz optical PPG sampling.)*

## 3. Two Supported Integration Modes in Our FastAPI Backend

### Mode A: Self-Hosted XiaoZhi WebSocket Server (Default Local Mode)
1. Flash `78/xiaozhi-esp32` via ESP-IDF (`idf.py set-target esp32s3`).
2. In `idf.py menuconfig` -> `Xiaozhi Assistant` -> `OTA / WebSocket URL`, configure the custom server WebSocket endpoint:
   `ws://<YOUR_WORKSTATION_LAN_IP>:8000/api/v1/xiaozhi/ws`
3. When the XiaoZhi device connects:
   - Sends `{"type": "hello", "version": 1, "features": {"mcp": true}, "audio_params": {...}}`
   - Our FastAPI endpoint responds with `session_id` and audio configuration.
   - Voice turns (`listen` `start` -> binary audio frames -> `listen` `stop`) are transcribed via `GROQ_STT_API_KEY` (`whisper-large-v3-turbo`), routed through the **exact same RAG + Guardrail + Agent Tool Orchestrator**, synthesized via `GROQ_TTS_API_KEY` (`canopylabs/orpheus-v1-english`), and returned via `tts` `start` / `sentence_start` / binary WAV/PCM frames / `stop`.
   - Device MCP discovery (`mcp` JSON-RPC 2.0) also works bidirectionally.

### Mode B: XiaoZhi Cloud MCP Bridge (Optional Outbound Mode)
If using the official XiaoZhi Cloud server (`xiaozhi.me`), set in `.env`:
```env
XIAOZHI_CLOUD_MCP_ENABLED=true
XIAOZHI_MCP_ENDPOINT=wss://api.xiaozhi.me/mcp/
XIAOZHI_MCP_TOKEN=<your_xiaozhi_mcp_token>
```
Our backend maintains an outbound WebSocket (`XiaoZhiMCPBridge`) with exponential backoff and exposes read-only health telemetry, alerts, and RAG guideline tools via JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`, `ping`).
