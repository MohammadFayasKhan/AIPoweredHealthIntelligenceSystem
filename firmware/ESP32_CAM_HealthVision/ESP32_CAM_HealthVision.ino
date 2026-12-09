/*
 * ============================================================================
 *  Health Vision Production Firmware: ESP32-CAM (OV2640) Visual Capture Node
 * ============================================================================
 *  Target Board     : AI-Thinker ESP32-CAM (OV2640 + 4MB PSRAM)
 *  Arduino Libraries:
 *    1. ArduinoWebsockets by Gil Maimon (install via Library Manager)
 *    2. ArduinoJson v6.x or v7.x by Benoit Blanchon
 *
 *  Architectural Role:
 *    - Capture and transport ONLY (never runs YOLO/LSTM neural inference on-chip).
 *    - Binary preview packets : "SPRV" + raw JPEG bytes (VGA/QVGA preview stream).
 *    - Binary capture packets : "SCAP" + raw JPEG bytes (high-res on demand).
 *    - Outbound WebSocket     : /api/v1/vision/esp32-cam/device-ws (ws:// or wss://)
 *    - Local HTTP fallback    : Port 81 (/stream, /capture, /status)
 * ============================================================================
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoWebsockets.h>
#include <ArduinoJson.h>

#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#if __has_include("config.h")
  #include "config.h"
#else
  #include "config.example.h"
#endif
#include "camera_pins.h"

#ifndef WIFI_SSID_SECONDARY
  #define WIFI_SSID_SECONDARY ""
#endif
#ifndef WIFI_PASS_SECONDARY
  #define WIFI_PASS_SECONDARY ""
#endif
#ifndef VISION_DEVICE_TOKEN
  #define VISION_DEVICE_TOKEN ""
#endif
#ifndef STREAM_FPS_TARGET
  #define STREAM_FPS_TARGET 5
#endif
#ifndef LOCAL_STREAM_PORT
  #define LOCAL_STREAM_PORT 81
#endif

using namespace websockets;

WebsocketsClient wsClient;
WebServer localServer(LOCAL_STREAM_PORT);

bool g_cameraReady = false;
bool g_streamEnabled = true;
framesize_t g_previewFrameSize = PREVIEW_FRAME_SIZE;
bool g_wifiConnecting = false;
bool g_wifiWasConnected = false;
uint8_t g_activeWifiIndex = 0;
uint8_t g_reconnectAttempts = 0;
uint8_t g_wsFailCount = 0;
String g_effectiveHost = VISION_WS_HOST;

unsigned long g_lastWiFiAttemptMs = 0;
unsigned long g_wifiRetryIntervalMs = 8000;
unsigned long g_lastWsAttemptMs = 0;
unsigned long g_lastHeartbeatMs = 0;
unsigned long g_lastFrameMs = 0;
unsigned long g_framesInSecond = 0;
unsigned long g_lastFpsCalcMs = 0;
float g_currentFps = 0.0f;
unsigned long g_totalFramesSent = 0;

const char* const WIFI_SSIDS[] = { WIFI_SSID, WIFI_SSID_SECONDARY };
const char* const WIFI_PASSES[] = { WIFI_PASSWORD, WIFI_PASS_SECONDARY };
constexpr uint8_t WIFI_COUNT = sizeof(WIFI_SSIDS) / sizeof(WIFI_SSIDS[0]);

#if VISION_WS_USE_TLS
// DigiCert Global Root G2 (trusted root for Azure App Service wss://)
const char DIGICERT_ROOT_CA[] PROGMEM =
"-----BEGIN CERTIFICATE-----\n"
"MIIDjjCCAnagAwIBAgIQAzrx5qcRqaC7KGSxHQn65TANBgkqhkiG9w0BAQsFADBh\n"
"MQswCQYDVQQGEwJVUzEVMBMGA1UEChMMRGlnaUNlcnQgSW5jMRkwFwYDVQQLExB3\n"
"d3cuZGlnaWNlcnQuY29tMSAwHgYDVQQDExdEaWdpQ2VydCBHbG9iYWwgUm9vdCBH\n"
"MjAeFw0xMzA4MDExMjAwMDBaFw0zODAxMTUxMjAwMDBaMGExCzAJBgNVBAYTAlVT\n"
"MRUwEwYDVQQKEwxEaWdpQ2VydCBJbmMxGTAXBgNVBAsTEHd3dy5kaWdpY2VydC5j\n"
"b20xIDAeBgNVBAMTF0RpZ2lDZXJ0IEdsb2JhbCBSb290IEcyMIIBIjANBgkqhkiG\n"
"9w0BAQEFAAOCAQ8AMIIBCgKCAQEAuzfNNNx7a8myaJCtSnX/RrohCgiN9RlUyfuI\n"
"2/Ou8jqJkTx65qsGGmvPrC3oXgkkRLpimn7Wo6h+4FR1IAWsULecYxpsMNzaHxmx\n"
"1x7e/dfgy5SDN67sH0NO3Xss0r0upS/kqbitOtSZpLYl6ZtrAGCSYP9PIUkY92eQ\n"
"q2EGnI/yuum06ZIya7XzV+hdG82MHauVBJVJ8zUtluNJbd134/tJS7SsVQepj5Wz\n"
"tCO7TG1F8PapspUwtP1MVYwnSlcUfIKdzXOS0xZKBgyMUNGPHgm+F6HmIcr9g+UQ\n"
"vIOlCsRnKPZzFBQ9RnbDhxSJITRNrw9FDKZJobq7nMWxM4MphQIDAQABo0IwQDAP\n"
"BgNVHRMBAf8EBTADAQH/MA4GA1UdDwEB/wQEAwIBhjAdBgNVHQ4EFgQUTiJUIBiV\n"
"5uNu5g/6+rkS7QYXjzkwDQYJKoZIhvcNAQELBQADggEBAGBnKJRvDkhj6zHd6mcY\n"
"1Yl9PMWLSn/pvtsrF9+wX3N3KjITOYFnQoQj8kVnNeyIv/iPsGEMNKSuIEyExtv4\n"
"NeF22d+mQrvHRAiGfzZ0JFrabA0UWTW98kndth/Jsw1HKj2ZL7tcu7XUIOGZX1NG\n"
"Fdtom/DzMNU+MeKNhJ7jitralj41E6Vf8PlwUHBHQRFXGU7Aj64GxJUTFy8bJZ91\n"
"8rGOmaFvE7FBcf6IKshPECBV1/MUReXgRPTqh5Uykw7+U0b6LJ3/iyK5S9kJRaTe\n"
"pLiaWN0bfVKfjllDiIGknibVb63dDcY3fe0Dkhvld1927jyNxF1WW6LZZm6zNTfl\n"
"MrY=\n"
"-----END CERTIFICATE-----\n";
#endif

static bool hasSecondaryWifi() {
  return WIFI_COUNT > 1 && WIFI_SSIDS[1][0] != '\0';
}

static uint8_t validWifiIndex() {
  if (g_activeWifiIndex >= WIFI_COUNT || WIFI_SSIDS[g_activeWifiIndex][0] == '\0') {
    g_activeWifiIndex = 0;
  }
  return g_activeWifiIndex;
}

static const char* frameSizeLabel(framesize_t fs) {
  switch (fs) {
    case FRAMESIZE_QVGA: return "QVGA";
    case FRAMESIZE_SVGA: return "SVGA";
    case FRAMESIZE_XGA:  return "XGA";
    default:             return "VGA";
  }
}

static void sendBinaryTagged(const char tag[4], const uint8_t* data, size_t len) {
  if (!wsClient.available() || !data || len == 0) return;
  size_t total = 4 + len;
  uint8_t* pkt = psramFound() ? (uint8_t*)ps_malloc(total) : (uint8_t*)malloc(total);
  if (!pkt) return;
  memcpy(pkt, tag, 4);
  memcpy(pkt + 4, data, len);
  wsClient.sendBinary((const char*)pkt, total);
  free(pkt);
}

static void sendDeviceHello() {
  JsonDocument doc;
  doc["type"] = "device_hello";
  doc["device_id"] = DEVICE_ID;
  doc["board_model"] = BOARD_MODEL;
  doc["firmware_version"] = FIRMWARE_VER;
  if (strlen(VISION_DEVICE_TOKEN) > 0) doc["token"] = VISION_DEVICE_TOKEN;
  doc["rssi"] = WiFi.RSSI();
  doc["free_heap"] = ESP.getFreeHeap();
  doc["psram_free"] = psramFound() ? ESP.getFreePsram() : 0;
  doc["framesize"] = frameSizeLabel(g_previewFrameSize);

  String out;
  serializeJson(doc, out);
  wsClient.send(out);
}

static void sendHeartbeat() {
  JsonDocument doc;
  doc["type"] = "heartbeat";
  doc["device_id"] = DEVICE_ID;
  doc["firmware_version"] = FIRMWARE_VER;
  doc["rssi"] = WiFi.RSSI();
  doc["free_heap"] = ESP.getFreeHeap();
  doc["psram_free"] = psramFound() ? ESP.getFreePsram() : 0;
  doc["fps"] = roundf(g_currentFps * 10.0f) / 10.0f;
  doc["stream_enabled"] = g_streamEnabled;
  doc["framesize"] = frameSizeLabel(g_previewFrameSize);

  String out;
  serializeJson(doc, out);
  wsClient.send(out);
}

static void handleHighResCapture() {
  if (!g_cameraReady) return;
  // Drain stale frame buffers first
  for (int i = 0; i < 2; i++) {
    camera_fb_t* stale = esp_camera_fb_get();
    if (stale) esp_camera_fb_return(stale);
  }

  sensor_t* s = esp_camera_sensor_get();
  framesize_t targetCap = psramFound() ? CAPTURE_FRAME_SIZE : FRAMESIZE_SVGA;
  if (s && targetCap != g_previewFrameSize) {
    s->set_framesize(s, targetCap);
    s->set_quality(s, CAPTURE_JPEG_QUALITY);
    for (int i = 0; i < 4; i++) {
      camera_fb_t* settle = esp_camera_fb_get();
      if (settle) esp_camera_fb_return(settle);
      delay(30);
    }
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (fb) {
    sendBinaryTagged("SCAP", fb->buf, fb->len);
    Serial.printf("[CAM] High-res SCAP transmitted (%u bytes)\n", (unsigned)fb->len);
    esp_camera_fb_return(fb);
  }

  if (s && targetCap != g_previewFrameSize) {
    s->set_framesize(s, g_previewFrameSize);
    s->set_quality(s, PREVIEW_JPEG_QUALITY);
    for (int i = 0; i < 2; i++) {
      camera_fb_t* flush = esp_camera_fb_get();
      if (flush) esp_camera_fb_return(flush);
    }
  }
}

static void onWsMessage(WebsocketsMessage msg) {
  if (!msg.isText()) return;
  JsonDocument doc;
  if (deserializeJson(doc, msg.data()) != DeserializationError::Ok) return;

  const char* msgType = doc["type"] | "";
  if (strcmp(msgType, "capture_request") == 0 || strcmp(msgType, "capture") == 0) {
    handleHighResCapture();
  } else if (strcmp(msgType, "control_stream") == 0) {
    if (!doc["stream"].isNull()) {
      g_streamEnabled = doc["stream"].as<bool>();
    } else if (!doc["active"].isNull()) {
      g_streamEnabled = doc["active"].as<bool>();
    }
    if (!doc["framesize"].isNull()) {
      const char* fs = doc["framesize"];
      sensor_t* s = esp_camera_sensor_get();
      if (s && fs) {
        if (strcmp(fs, "QVGA") == 0) g_previewFrameSize = FRAMESIZE_QVGA;
        else if (strcmp(fs, "SVGA") == 0) g_previewFrameSize = FRAMESIZE_SVGA;
        else g_previewFrameSize = FRAMESIZE_VGA;
        s->set_framesize(s, g_previewFrameSize);
      }
    }
  } else if (strcmp(msgType, "camera_config") == 0) {
    sensor_t* s = esp_camera_sensor_get();
    if (s) {
      if (!doc["brightness"].isNull()) s->set_brightness(s, doc["brightness"].as<int>());
      if (!doc["contrast"].isNull()) s->set_contrast(s, doc["contrast"].as<int>());
      if (!doc["saturation"].isNull()) s->set_saturation(s, doc["saturation"].as<int>());
      if (!doc["wb_mode"].isNull()) s->set_wb_mode(s, doc["wb_mode"].as<int>());
    }
  } else if (strcmp(msgType, "ping") == 0) {
    sendHeartbeat();
  }
}

static void onWsEvent(WebsocketsEvent event, String data) {
  (void)data;
  if (event == WebsocketsEvent::ConnectionOpened) {
    Serial.println(F("[WS] Connected to Health Vision gateway"));
    sendDeviceHello();
  } else if (event == WebsocketsEvent::ConnectionClosed) {
    Serial.println(F("[WS] Gateway link closed; reconnecting..."));
  } else if (event == WebsocketsEvent::GotPing) {
    wsClient.pong();
  }
}

static bool initCameraHardware() {
  // Power-cycle OV2640 sensor cleanly before SCCB/DMA init
  if (PWDN_GPIO_NUM >= 0) {
    pinMode(PWDN_GPIO_NUM, OUTPUT);
    digitalWrite(PWDN_GPIO_NUM, HIGH);
    delay(20);
    digitalWrite(PWDN_GPIO_NUM, LOW);
    delay(20);
  }

  bool hasPsram = psramFound();
  Serial.printf("[CAM] PSRAM=%s (free=%u B) Heap=%u B MaxAlloc=%u B\n",
                hasPsram ? "YES" : "NO",
                hasPsram ? (unsigned)ESP.getFreePsram() : 0U,
                (unsigned)ESP.getFreeHeap(),
                (unsigned)ESP.getMaxAllocHeap());
  if (!hasPsram) {
    Serial.println(F("[CAM] HINT: Enable Tools -> PSRAM: 'Enabled' in Arduino IDE for VGA double-buffering."));
  }

  camera_config_t config = {};
  memset(&config, 0, sizeof(config));
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.sccb_i2c_port = 0;
  config.jpeg_buffer_size = 0; // 0 = auto size inside cam_hal (critical in esp32-camera 3.x)
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.pixel_format = PIXFORMAT_JPEG;

  struct CamAttempt {
    framesize_t fs;
    int fbCount;
    int quality;
    int xclkHz;
    camera_fb_location_t loc;
    const char* label;
  };
  const CamAttempt attempts[] = {
    { hasPsram ? PREVIEW_FRAME_SIZE : FRAMESIZE_QVGA, hasPsram ? 2 : 1, PREVIEW_JPEG_QUALITY, 20000000, hasPsram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM, hasPsram ? "PSRAM VGAx2" : "DRAM QVGAx1" },
    { FRAMESIZE_QVGA, 1, 16, 20000000, CAMERA_FB_IN_DRAM, "DRAM QVGAx1 fallback" },
    { FRAMESIZE_HQVGA, 1, 16, 10000000, CAMERA_FB_IN_DRAM, "DRAM HQVGAx1 fallback" },
    { FRAMESIZE_QQVGA, 1, 14, 10000000, CAMERA_FB_IN_DRAM, "DRAM QQVGAx1 fallback" },
  };

  esp_err_t err = ESP_FAIL;
  for (size_t i = 0; i < sizeof(attempts) / sizeof(attempts[0]); i++) {
    const CamAttempt& a = attempts[i];
    if (i > 0) {
      esp_camera_deinit();
      delay(40);
    }
    config.xclk_freq_hz = a.xclkHz;
    config.frame_size = a.fs;
    config.jpeg_quality = a.quality;
    config.fb_count = a.fbCount;
    config.fb_location = a.loc;
    #if defined(CAMERA_GRAB_LATEST) && defined(CAMERA_GRAB_WHEN_EMPTY)
      config.grab_mode = (a.fbCount > 1) ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
    #endif
    err = esp_camera_init(&config);
    if (err == ESP_OK) {
      g_previewFrameSize = a.fs;
      Serial.printf("[CAM] Initialized (%s)\n", a.label);
      break;
    }
    Serial.printf("[CAM] Attempt '%s' failed: 0x%x\n", a.label, err);
  }
  if (err != ESP_OK) {
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    // Skin-true neutral exposure & color balance for facial expression accuracy
    s->set_framesize(s, g_previewFrameSize);
    s->set_quality(s, PREVIEW_JPEG_QUALITY);
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_wb_mode(s, 0);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_lenc(s, 1);
    s->set_raw_gma(s, 1);
    s->set_bpc(s, 1);
    s->set_wpc(s, 1);

    for (int i = 0; i < 2; i++) {
      camera_fb_t* fb = esp_camera_fb_get();
      if (fb) esp_camera_fb_return(fb);
    }
  }
  Serial.printf("[CAM] OV2640 ready (PSRAM=%s, preview=%s)\n",
                psramFound() ? "YES" : "NO", frameSizeLabel(g_previewFrameSize));
  return true;
}

static void scanNetworksDiagnostic() {
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(80);
  int n = WiFi.scanNetworks();
  bool found = false;
  Serial.printf("[WIFI] Found %d 2.4 GHz network(s)\n", n);
  for (int i = 0; i < n; i++) {
    String ssid = WiFi.SSID(i);
    if (ssid.equals(WIFI_SSID) || (hasSecondaryWifi() && ssid.equals(WIFI_SSID_SECONDARY))) {
      found = true;
    }
  }
  if (!found) {
    Serial.println(F("[WIFI] Target SSID not visible in 2.4 GHz scan (ensure hotspot is 2.4 GHz / Maximize Compatibility)."));
  }
}

static void onWifiConnected() {
  g_wifiConnecting = false;
  g_wifiWasConnected = true;
  g_wifiRetryIntervalMs = 8000;
  g_reconnectAttempts = 0;
  g_wsFailCount = 0;
  g_effectiveHost = VISION_WS_HOST;

  #if defined(STATUS_LED_PIN) && STATUS_LED_PIN >= 0
    digitalWrite(STATUS_LED_PIN, LOW); // Active-low LED ON
  #endif

  Serial.printf("[WIFI] Connected! SSID=%s IP=%s RSSI=%d dBm\n",
                WiFi.SSID().c_str(), WiFi.localIP().toString().c_str(), WiFi.RSSI());
  Serial.printf("[HTTP] Local MJPEG: http://%s:%d/stream\n",
                WiFi.localIP().toString().c_str(), LOCAL_STREAM_PORT);
}

static void connectWiFiInitial() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.persistent(false);
  WiFi.setSleep(false);
  WiFi.setTxPower(WIFI_POWER_15dBm);

  uint8_t count = hasSecondaryWifi() ? 2 : 1;
  for (uint8_t idx = 0; idx < count; idx++) {
    g_activeWifiIndex = idx;
    uint8_t i = validWifiIndex();
    Serial.printf("[WIFI] Connecting to %s...\n", WIFI_SSIDS[i]);
    WiFi.begin(WIFI_SSIDS[i], WIFI_PASSES[i]);
    g_wifiConnecting = true;
    unsigned long start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 7500) {
      delay(350);
      Serial.print(".");
    }
    Serial.println();
    if (WiFi.status() == WL_CONNECTED) {
      onWifiConnected();
      return;
    }
  }
  g_lastWiFiAttemptMs = millis();
}

static void maintainWiFi() {
  wl_status_t st = WiFi.status();
  if (st == WL_CONNECTED) {
    if (g_wifiConnecting || !g_wifiWasConnected) onWifiConnected();
    return;
  }

  unsigned long now = millis();
  if (g_wifiWasConnected) {
    g_wifiWasConnected = false;
    g_wifiConnecting = true;
    g_wifiRetryIntervalMs = 3500;
    g_lastWiFiAttemptMs = now;
    #if defined(STATUS_LED_PIN) && STATUS_LED_PIN >= 0
      digitalWrite(STATUS_LED_PIN, HIGH);
    #endif
  }

  if (now - g_lastWiFiAttemptMs >= g_wifiRetryIntervalMs) {
    g_lastWiFiAttemptMs = now;
    g_reconnectAttempts++;
    if (g_reconnectAttempts % 4 == 0 || st == WL_NO_SSID_AVAIL || st == WL_CONNECT_FAILED) {
      if (hasSecondaryWifi()) g_activeWifiIndex = (g_activeWifiIndex + 1) % 2;
      uint8_t i = validWifiIndex();
      WiFi.disconnect(false);
      WiFi.begin(WIFI_SSIDS[i], WIFI_PASSES[i]);
    } else {
      WiFi.reconnect();
    }
  }
}

static bool discoverHotspotBackend() {
  #if VISION_WS_USE_TLS
    return false;
  #endif
  IPAddress ip = WiFi.localIP();
  bool isIphoneHotspot = (ip[0] == 172 && ip[1] == 20 && ip[2] == 10);
  bool isAndroidHotspot = (ip[0] == 192 && ip[1] == 168 && ip[2] == 43);
  if (!isIphoneHotspot && !isAndroidHotspot) return false;

  Serial.printf("[DISCOVERY] Probing hotspot subnet %d.%d.%d.* for port %d...\n",
                ip[0], ip[1], ip[2], VISION_WS_PORT);
  WiFiClient probe;
  probe.setTimeout(1);
  IPAddress cand = ip;
  for (int host = 2; host <= 14; host++) {
    cand[3] = host;
    if (cand == ip) continue;
    yield();
    if (probe.connect(cand, VISION_WS_PORT, 150)) {
      probe.stop();
      g_effectiveHost = cand.toString();
      Serial.printf("[DISCOVERY] Found Health Vision backend at %s:%d\n",
                    g_effectiveHost.c_str(), VISION_WS_PORT);
      g_wsFailCount = 0;
      return true;
    }
  }
  Serial.printf("[DISCOVERY] No server on %d.%d.%d.2-14:%d. Put Mac on same Wi-Fi/hotspot or enable Azure WSS.\n",
                ip[0], ip[1], ip[2], VISION_WS_PORT);
  return false;
}

static void maintainWebSocket() {
  if (wsClient.available()) return;
  unsigned long now = millis();
  if (now - g_lastWsAttemptMs < 2500) return;
  g_lastWsAttemptMs = now;

  IPAddress ip = WiFi.localIP();
  bool wrongSubnetHint = (ip[0] == 172 && ip[1] == 20 && ip[2] == 10 && !g_effectiveHost.startsWith("172.20.10."));
  if ((wrongSubnetHint && g_wsFailCount == 1) || g_wsFailCount >= 4) {
    discoverHotspotBackend();
    if (g_wsFailCount >= 4) g_wsFailCount = 0;
  }

  #if VISION_WS_USE_TLS
    wsClient.setCACert(DIGICERT_ROOT_CA);
  #endif

  String portPart = "";
  if (VISION_WS_USE_TLS && VISION_WS_PORT != 443) portPart = ":" + String(VISION_WS_PORT);
  else if (!VISION_WS_USE_TLS && VISION_WS_PORT != 80) portPart = ":" + String(VISION_WS_PORT);

  String wsUrl = String(VISION_WS_USE_TLS ? "wss://" : "ws://") +
                 g_effectiveHost + portPart + VISION_WS_PATH +
                 "?device_id=" + DEVICE_ID;
  if (strlen(VISION_DEVICE_TOKEN) > 0) {
    wsUrl += "&token=" + String(VISION_DEVICE_TOKEN);
  }

  if (wsClient.connect(wsUrl)) {
    g_wsFailCount = 0;
  } else {
    g_wsFailCount++;
    Serial.printf("[WS] Reconnect pending (%s%s, fails=%u)\n",
                  g_effectiveHost.c_str(), portPart.c_str(), g_wsFailCount);
  }
}

static void handleLocalStream() {
  WiFiClient client = localServer.client();
  client.print("HTTP/1.1 200 OK\r\n"
               "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
               "Access-Control-Allow-Origin: *\r\n\r\n");
  while (client.connected()) {
    wsClient.poll();
    yield();
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) break;
    client.print("--frame\r\nContent-Type: image/jpeg\r\n");
    client.printf("Content-Length: %u\r\n\r\n", (unsigned)fb->len);
    client.write(fb->buf, fb->len);
    client.print("\r\n");
    esp_camera_fb_return(fb);
    delay(100);
  }
}

static void handleLocalCapture() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    localServer.send(500, "text/plain", "Camera acquisition failed");
    return;
  }
  localServer.sendHeader("Access-Control-Allow-Origin", "*");
  localServer.sendHeader("Cache-Control", "no-cache");
  localServer.setContentLength(fb->len);
  localServer.send(200, "image/jpeg", "");
  localServer.client().write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

static void handleLocalStatus() {
  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["board_model"] = BOARD_MODEL;
  doc["firmware_version"] = FIRMWARE_VER;
  doc["ws_connected"] = wsClient.available();
  doc["stream_enabled"] = g_streamEnabled;
  doc["fps"] = roundf(g_currentFps * 10.0f) / 10.0f;
  doc["rssi"] = WiFi.RSSI();
  doc["free_heap"] = ESP.getFreeHeap();
  doc["frames_sent"] = g_totalFramesSent;

  String res;
  serializeJson(doc, res);
  localServer.sendHeader("Access-Control-Allow-Origin", "*");
  localServer.send(200, "application/json", res);
}

void setup() {
  // Prevent brownout reset loops during Wi-Fi TX + OV2640 capture spikes
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.begin(115200);
  delay(250);
  Serial.printf("\n[BOOT] Health Vision ESP32-CAM (%s, %s)\n", DEVICE_ID, FIRMWARE_VER);

  #if defined(FLASH_LED_PIN) && FLASH_LED_PIN >= 0
    pinMode(FLASH_LED_PIN, OUTPUT);
    digitalWrite(FLASH_LED_PIN, LOW); // Keep blinding white flash OFF
  #endif
  #if defined(STATUS_LED_PIN) && STATUS_LED_PIN >= 0
    pinMode(STATUS_LED_PIN, OUTPUT);
    digitalWrite(STATUS_LED_PIN, HIGH);
  #endif

  g_cameraReady = initCameraHardware();
  if (!g_cameraReady) {
    Serial.println(F("[FATAL] Camera init error - check ribbon cable & 5V supply"));
  }

  wsClient.onMessage(onWsMessage);
  wsClient.onEvent(onWsEvent);

  scanNetworksDiagnostic();
  connectWiFiInitial();

  localServer.on("/stream", HTTP_GET, handleLocalStream);
  localServer.on("/capture", HTTP_GET, handleLocalCapture);
  localServer.on("/status", HTTP_GET, handleLocalStatus);
  localServer.begin();
}

void loop() {
  maintainWiFi();
  if (WiFi.status() == WL_CONNECTED) {
    maintainWebSocket();
    wsClient.poll();
  }
  localServer.handleClient();

  unsigned long now = millis();
  if (wsClient.available() && (now - g_lastHeartbeatMs >= HEARTBEAT_INTERVAL_MS)) {
    g_lastHeartbeatMs = now;
    sendHeartbeat();
  }

  if (g_cameraReady && wsClient.available() && g_streamEnabled) {
    unsigned long intervalMs = 1000UL / (STREAM_FPS_TARGET > 0 ? STREAM_FPS_TARGET : 5);
    if (now - g_lastFrameMs >= intervalMs) {
      g_lastFrameMs = now;
      camera_fb_t* fb = esp_camera_fb_get();
      if (fb) {
        sendBinaryTagged("SPRV", fb->buf, fb->len);
        esp_camera_fb_return(fb);
        g_totalFramesSent++;
        g_framesInSecond++;
      }
      if (now - g_lastFpsCalcMs >= 1000) {
        g_currentFps = g_framesInSecond * 1000.0f / (float)(now - g_lastFpsCalcMs);
        g_framesInSecond = 0;
        g_lastFpsCalcMs = now;
      }
    }
  }
  yield();
}
