#ifndef CONFIG_H
#define CONFIG_H

// Copy this file to `config.h` in the same folder before compiling in Arduino IDE.
// NEVER commit `config.h` with real Wi-Fi credentials or tokens to Git.

#define WIFI_SSID               "Fayas"
#define WIFI_PASSWORD           "777888666"

// FastAPI backend HTTP endpoint on your LAN / workstation
// Replace 192.168.1.100 with your laptop/server LAN IP running `uvicorn` on port 8000
#define BACKEND_BASE_URL        "http://172.20.10.3:8000"
#define TELEMETRY_ENDPOINT      "/api/v1/iot/telemetry"
#define REGISTER_ENDPOINT       "/api/v1/iot/register"

// Optional bearer token matching IOT_DEVICE_TOKEN in backend .env (leave "" if unused)
#define IOT_DEVICE_TOKEN        ""

// Device Identity
#define DEVICE_ID               "esp8266-health-node-01"
#define FIRMWARE_VERSION        "2.0.0-esp8266"

// I2C 16x2 LCD Address (0x00 = auto-detect 0x27 or 0x3F at boot)
#define LCD_I2C_ADDR            0x00

// Timing Intervals (milliseconds)
#define TELEMETRY_INTERVAL_MS   2000UL
#define DHT_INTERVAL_MS         2500UL
#define LCD_REFRESH_MS          500UL
#define LCD_PAGE_INTERVAL_MS    3500UL
#define WIFI_RETRY_INTERVAL_MS  5000UL

// MAX30102 Finger Detection Threshold (raw IR ADC count)
#define IR_FINGER_THRESHOLD     50000UL

#endif
