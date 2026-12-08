# Hardware Design, Wiring, and Embedded Firmware Guide

## 1. ESP32 Vital Monitoring Node
- **MCU**: ESP32 DevKit v1 (`ESP-WROOM-32`, 3.3V GPIO logic, dual-core Xtensa LX6, Wi-Fi 802.11 b/g/n).
- **Sensors**:
  - **MAX30102**: Optical Red (660 nm) + IR (880 nm) pulse oximetry module (`0x57` on I2C).
  - **MLX90614ESF (GY-906)**: Non-contact IR thermometer (`0x5A` on I2C/SMBus).
  - **DHT11**: Digital ambient temperature & relative humidity sensor (`GPIO 4`).
  - **SSD1306 0.96" OLED**: 128x64 I2C patient-side display (`0x3C`).

## 2. Firmware Signal Processing Pipeline (`firmware/HealthMonitor_ESP32/HealthMonitor_ESP32.ino`)
1. **I2C Bus Stability**: Runs `Wire.begin(21, 22)` at `Wire.setClock(100000)` (100 kHz) to honor MLX90614 SMBus clock limits alongside MAX30102 FIFO reads.
2. **MAX30102 Optical Acquisition**:
   - LED pulse amplitude set to `0x1F` (~6.4 mA) at 100 Hz sample rate with 4x sample averaging to prevent 3.3V regulator brownouts.
   - Finger-presence gate: `irRaw >= 50000`. Below threshold, firmware transmits `null` for `heart_rate_bpm` and `spo2_pct` rather than `0`.
   - Heart rate: `checkForBeat(ir)` inter-beat interval (250–2000 ms, 30–240 BPM) smoothed over a 6-beat circular buffer.
   - SpO2: Exponential DC estimator ($\alpha = 0.95$) + 100-sample AC RMS calculation yielding $R = (\text{Red}_{AC}/\text{Red}_{DC}) / (\text{IR}_{AC}/\text{IR}_{DC})$ and $\text{SpO}_2 = 104 - 17R$, plus Perfusion Index ($\text{PI}\%$).
3. **Non-Blocking Loop**: Uses `millis()` timers (DHT11 every 2.5s, OLED every 500ms, HTTP POST every 2.0s) so `particleSensor.check()` drains the FIFO continuously without watchdog resets.

## 3. XiaoZhi AI Hardware Integration (`firmware/XiaoZhi_ESP32_Integration/README.md`)
XiaoZhi AI (`78/xiaozhi-esp32`) runs on an **ESP32-S3 (N16R8)** with **INMP441 I2S Microphone** and **MAX98357A I2S Amplifier**, connecting via `ws://<host>:8000/api/v1/xiaozhi/ws` to share the FastAPI RAG chatbot, Groq STT/TTS, and MCP health tools.
