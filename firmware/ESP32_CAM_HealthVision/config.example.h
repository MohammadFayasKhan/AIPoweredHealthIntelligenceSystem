#ifndef CONFIG_H
#define CONFIG_H

/*
 * Health Vision ESP32-CAM (OV2640) Configuration Template
 * Copy this file to "config.h" in the same folder before compiling.
 * "config.h" is gitignored so credentials are never committed.
 */

// --- Camera Board Model ---
#define CAMERA_MODEL_AI_THINKER

// --- Primary + Optional Secondary 2.4 GHz Wi-Fi Credentials ---
#define WIFI_SSID               "YOUR_WIFI_SSID"
#define WIFI_PASSWORD           "YOUR_WIFI_PASSWORD"
#define WIFI_SSID_SECONDARY     ""
#define WIFI_PASS_SECONDARY     ""

// --- Destination Backend / Local Vision Gateway ---
// Option A (Azure production deployment over WSS - recommended):
#define VISION_WS_HOST          "aipoweredhealthintelligencesystem-fmedfcdwajdnfmac.centralindia-01.azurewebsites.net"
#define VISION_WS_PORT          443
#define VISION_WS_USE_TLS       true

// Option B (Local LAN workstation or scripts/vision/local_vision_gateway.py):
// #define VISION_WS_HOST       "192.168.1.50"
// #define VISION_WS_PORT       8000
// #define VISION_WS_USE_TLS    false

#define VISION_WS_PATH          "/api/v1/vision/esp32-cam/device-ws"
#define VISION_DEVICE_TOKEN     ""

// --- Device Identity ---
#define DEVICE_ID               "esp32-cam-health-01"
#define BOARD_MODEL             "AI-Thinker ESP32-CAM"
#define FIRMWARE_VER            "2.0.0-prod"

// --- OV2640 Frame Size, Quality & Stream Rate ---
#define PREVIEW_FRAME_SIZE      FRAMESIZE_VGA
#define CAPTURE_FRAME_SIZE      FRAMESIZE_VGA
#define PREVIEW_JPEG_QUALITY    14    // 10-63 (lower = higher JPEG detail)
#define CAPTURE_JPEG_QUALITY    10
#define STREAM_FPS_TARGET       5     // Balanced preview cadence (~5 FPS)

// --- Timing & Local HTTP Fallback Server ---
#define HEARTBEAT_INTERVAL_MS   8000
#define LOCAL_STREAM_PORT       81    // http://<esp32-ip>:81/stream, /capture, /status

#endif // CONFIG_H
