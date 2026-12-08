#ifndef CONFIG_H
#define CONFIG_H

// Copy this file to `config.h` in the same folder before compiling in Arduino IDE.
// NEVER commit `config.h` with real Wi-Fi credentials or tokens to Git.

#define WIFI_SSID               "YOUR_WIFI_SSID"
#define WIFI_PASSWORD           "YOUR_WIFI_PASSWORD"

// FastAPI backend HTTP endpoint on your LAN / workstation
#define BACKEND_BASE_URL        "http://192.168.1.100:8000"
#define TELEMETRY_ENDPOINT      "/api/v1/iot/telemetry"
#define REGISTER_ENDPOINT       "/api/v1/iot/register"

// Optional bearer token matching IOT_DEVICE_TOKEN in backend .env (leave "" if unused)
#define IOT_DEVICE_TOKEN        ""

// Device Identity
#define DEVICE_ID               "esp32-health-node-01"
#define FIRMWARE_VERSION        "1.0.0"

// Timing Intervals (milliseconds)
#define TELEMETRY_INTERVAL_MS   2000UL
#define DHT_INTERVAL_MS         2500UL
#define OLED_INTERVAL_MS        500UL
#define OLED_PAGE_INTERVAL_MS   4000UL
#define WIFI_RETRY_INTERVAL_MS  5000UL

// MAX30102 Finger Detection Threshold (raw IR ADC count)
#define IR_FINGER_THRESHOLD     50000UL

#endif
