# Hardware Wiring & Electrical Feasibility Guide (ESP8266 NodeMCU)

## 1. Verified Bill of Materials & Compatibility Assessment

| Component | Bus / Interface | I2C Address | Operating Voltage | Role & Clinical Distinction |
|---|---|---|---|---|
| **NodeMCU ESP8266 (ESP-12E / CP2102)** | Wi-Fi + I2C + GPIO | Controller | 3.3V Logic (5V USB `VIN`) | Edge acquisition & JSON HTTP telemetry |
| **MAX30102 Breakout (MH-ET LIVE)** | I2C | `0x57` (fixed) | `3V3` (1.8V internal core via onboard LDO) | Red (660nm) & IR (880nm) PPG for HR & SpO2 |
| **GY-906 (MLX90614ESF)** | I2C / SMBus | `0x5A` (default) | `3V3` | Non-contact IR skin surface temperature (1–3 cm) |
| **16x2 LCD (`JHD 162A`) + I2C Backpack (`HW-61` / PCF8574)** | I2C | `0x27` or `0x3F` (auto-detected) | `VIN` (5V from USB)* | Local 16x2 patient-side telemetry display |
| **DHT11 (3-pin PCB Module)** | Single-Wire Digital | N/A (`D5` / `GPIO 14`) | `3V3` | Ambient room temperature & relative humidity |

> **Note on LCD Backpack**: The black board soldered to the back of the `JHD 162A` 16x2 LCD (`HW-61`) is an **I2C** PCF8574 expander (4 pins: `GND`, `VCC`, `SDA`, `SCL`), not I2S. With `A0/A1/A2` pads open, its I2C address is `0x27` (PCF8574T) or `0x3F` (PCF8574AT); the firmware auto-detects both at boot.

## 2. Complete GPIO Mapping (Dedicated Pins per Module)

Because ESP8266 uses software I2C, each I2C module gets its own isolated pair of pins (no shared breadboard jumpers, and the 5V LCD I2C lines stay electrically separated from the 3.3V sensors):

### Quick Pin-to-Pin Table

| Module | Module Pin | NodeMCU ESP8266 Pin | GPIO |
|---|---|---|---|
| **GY-906 (MLX90614)** | `VIN`, `GND`, `SDA`, `SCL` | `3V3`, `GND`, **`D2`**, **`D1`** | `GPIO 4`, `GPIO 5` |
| **LCD 16x2 I2C (`HW-61`)** | `VCC`, `GND`, `SDA`, `SCL` | `VIN` (5V), `GND`, **`D6`**, **`D7`** | `GPIO 12`, `GPIO 13` |
| **HW-227 Optical Pulse Sensor** | `+` (`VCC`), `-` (`GND`), `S` (`Signal`) | `3V3`, `GND`, **`A0`** | `ADC0 (10-bit)` |
| **DHT11 (3-pin PCB)** | `VCC`, `DAT`, `GND` | `3V3`, **`D5`**, `GND` | `GPIO 14` |

> **Notes**:
> - Power **HW-227** from **`3V3`** (never 5V) so its analog output stays safely within NodeMCU `A0`'s `0–3.3V` input range.
> - HW-227 has a single green LED and measures **Heart Rate (BPM)** only (SpO2 is reported honestly as `null`).

## 3. Electrical Safety, I2C Bus & Power Budget

- **Total Estimated Peak Current (~280 mA)**:
  - ESP8266 Wi-Fi TX Burst: ~170–220 mA
  - 16x2 LCD + LED Backlight (powered from 5V USB `VIN`, bypassing the 3.3V regulator): ~25–35 mA
  - MAX30102 LEDs (configured at `0x1F` ~6.4 mA pulse): ~15 mA average
  - GY-906 (MLX90614) + DHT11: ~5 mA
- ***5V LCD I2C Pull-up Note**: The `HW-61` backpack pulls `SDA`/`SCL` up to its `VCC` (`5V`) via onboard 4.7 kΩ resistors. For best long-term reliability and to protect the 3.3V MAX30102, GY-906, and ESP8266 pins, either:
  1. Insert a cheap **3.3V <-> 5V bidirectional I2C logic level shifter** between the `D2`/`D1` bus and the LCD backpack, **or**
  2. Verify the blue contrast potentiometer on the back of `HW-61` is turned until characters are crisp if the screen powers on with solid blocks or looks blank.
- **I2C Clock & Clock-Stretching (Critical for ESP8266 + GY-906)**:
  - `Wire.setClock(100000)` (100 kHz) and `Wire.setClockStretchLimit(15000)` are configured in firmware because the MLX90614 SMBus spec caps at 100 kHz and uses clock stretching on ESP8266 software I2C.

## 4. Arduino IDE Setup & Flashing Steps

1. **Install ESP8266 Board Support**:
   - In Arduino IDE -> *Settings* -> *Additional Boards Manager URLs*, add:
     `https://arduino.esp8266.com/stable/package_esp8266com_index.json`
   - In *Boards Manager*, install **esp8266 by ESP8266 Community** (v3.x).
   - Select **Tools -> Board -> ESP8266 Boards -> NodeMCU 1.0 (ESP-12E Module)**.
2. **Install Libraries** (*Library Manager*):
   - `SparkFun MAX3010x Pulse and Proximity Sensor Library`
   - `Adafruit MLX90614 Library`
   - `LiquidCrystal I2C` (by Frank de Brabander)
   - `DHT sensor library` (by Adafruit, plus `Adafruit Unified Sensor`)
   - `ArduinoJson` (by Benoit Blanchon, v7.x)
3. **Verify I2C First**:
   - Flash `firmware/I2C_Bus_Scanner/I2C_Bus_Scanner.ino` and open Serial Monitor at `115200` baud.
   - Confirm you see 3 devices: `0x27` (or `0x3F`), `0x57`, and `0x5A`.
4. **Configure & Flash Main Firmware**:
   - Copy `firmware/HealthMonitor_ESP8266/config.example.h` to `firmware/HealthMonitor_ESP8266/config.h`.
   - Set `WIFI_SSID`, `WIFI_PASSWORD`, and `BACKEND_BASE_URL` (e.g., `http://<your-mac-lan-ip>:8000`).
   - Make sure FastAPI is bound to `0.0.0.0:8000` (e.g., `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`) so the ESP8266 on your Wi-Fi LAN can reach it.
   - Flash `firmware/HealthMonitor_ESP8266/HealthMonitor_ESP8266.ino` and verify `API:200` on Page 3 of the LCD!

## 5. Sensor Limitations & Measurement Semantics
1. **DHT11**: Measures ambient room environment (`0–50 °C ±2 °C`, `20–90% RH ±5%`). Never label this as human temperature.
2. **GY-906 (MLX90614ESF)**: Measures object IR emission (skin surface at 1–3 cm, `ε = 0.98`). Skin surface temperature is physiologically lower and more variable than oral/axillary/core temperature.
3. **MAX30102**: Finger motion, cold extremities (low perfusion), and ambient light leaks degrade optical PPG signals. Always gate readings using `finger_detected` and `perfusion_index_pct`.
