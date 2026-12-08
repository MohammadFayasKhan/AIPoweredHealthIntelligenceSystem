/*
 * ═══════════════════════════════════════════════════════════════════════
 *   AI Powered Health Intilligence System - ESP8266 Firmware v3.2 (Azure HTTPS)
 *   16x2 I2C LCD + HW-227 Heart Rate + GY-906 IR Temp + DHT11 Edition
 *   Target Board: NodeMCU 1.0 (ESP-12E Module / ESP8266)
 * ═══════════════════════════════════════════════════════════════════════
 *
 *   HARDWARE MODULES & PERIPHERALS:
 *     - NodeMCU ESP8266 (ESP-12E, CP2102, 3.3V logic)
 *     - 16x2 Character LCD (JHD 162A) with HW-61 I2C backpack (D6/D7, 0x27/0x3F)
 *     - GY-906 (MLX90614ESF) Non-Contact IR Skin Temp Sensor (D2/D1, 0x5A)
 *     - HW-227 Optical Analog Heart Rate Pulse Sensor (A0)
 *     - DHT11 Ambient Room Temperature & Humidity Sensor (D5 / GPIO 14)
 *
 * ─────────────────────────────────────────────────────────────────────
 *   NODEMCU ESP8266 WIRING DIAGRAM (DEDICATED PINS PER MODULE)
 * ─────────────────────────────────────────────────────────────────────
 *   GY-906 (MLX90614)     -> SDA: D2 (GPIO 4),  SCL: D1 (GPIO 5),  VIN: 3V3, GND: GND
 *   LCD 16x2 (HW-61 I2C)  -> SDA: D6 (GPIO 12), SCL: D7 (GPIO 13), VCC: VIN (5V), GND: GND
 *   HW-227 Pulse Sensor   -> S (Signal): A0,                       VCC (+): 3V3, GND (-): GND
 *   DHT11 (3-pin PCB)     -> DAT: D5 (GPIO 14),                    VCC: 3V3, GND: GND
 *
 *   IMPORTANT FOR HW-227:
 *     - Power HW-227 from 3V3 (NOT 5V) so analog signal stays within ESP8266 A0 range!
 *     - Place fingertip gently on the green LED side (do not press hard, which restricts
 *       capillary blood flow and flattens the pulse wave).
 *     - HW-227 uses a single green LED -> measures Heart Rate (BPM) only (SpO2 is null).
 *
 * ─────────────────────────────────────────────────────────────────────
 *   REQUIRED LIBRARIES - install via Arduino IDE Library Manager
 * ─────────────────────────────────────────────────────────────────────
 *   1. ESP8266WiFi / ESP8266HTTPClient - Built-in with ESP8266 board pkg
 *   2. ArduinoJson                     - v6.x or v7.x by Benoit Blanchon
 *   3. DHT sensor library              - by Adafruit (+ Unified Sensor)
 *   4. LiquidCrystal I2C               - by Frank de Brabander
 *   5. Adafruit MLX90614 Library       - by Adafruit
 *
 * ═══════════════════════════════════════════════════════════════════════
 */

// ── Library Includes ───────────────────────────────────────────────────
#include <ArduinoJson.h>
#include <Adafruit_MLX90614.h>
#include <DHT.h>
#include <ESP8266HTTPClient.h>
#include <ESP8266WiFi.h>
#include <LiquidCrystal_I2C.h>
#include <WiFiClient.h>
#include <WiFiClientSecureBearSSL.h>
#include <Wire.h>
#include <math.h>

// Load credentials & backend URL (unique filename avoids ESP8266 core `config.h` clash)
#if __has_include("node_config.h")
  #include "node_config.h"
#else
  #include "config.example.h"
#endif

// ── Dedicated Pin Definitions per Module (NodeMCU ESP8266) ─────────────
#define MLX_SDA_PIN     D2    // GPIO 4  - GY-906 SDA
#define MLX_SCL_PIN     D1    // GPIO 5  - GY-906 SCL

#define LCD_SDA_PIN     D6    // GPIO 12 - LCD 16x2 (HW-61) SDA
#define LCD_SCL_PIN     D7    // GPIO 13 - LCD 16x2 (HW-61) SCL

#define DHT_PIN         D5    // GPIO 14 - DHT11 DATA
#define DHT_TYPE        DHT11

#define PULSE_PIN       A0    // Analog 0 (10-bit ADC 0..1023) - HW-227 Signal (S)

// ── LCD I2C Configuration ──────────────────────────────────────────────
#define LCD_COLS        16
#define LCD_ROWS        2

// ── Timing Intervals (ms) ──────────────────────────────────────────────
#define SEND_INTERVAL    6000UL  // POST telemetry every 6s (gives HW-227 ~4.5s uninterrupted 100Hz PPG between HTTPS TLS posts)
#define SCREEN_INTERVAL  4000UL  // Rotate LCD carousel every 4 seconds
#define SAMPLE_INTERVAL  2000UL  // Read DHT11 every 2 seconds
#define MLX_INTERVAL     300UL   // Read GY-906 every 300 ms
#define PULSE_SAMPLE_MS  10UL    // Sample HW-227 A0 at 100 Hz (Wi-Fi safe on ESP8266)
#define REG_RETRY_MS     15000UL // Retry /register every 15s if offline

// ── HW-227 Signal Thresholds (10-bit ESP8266 ADC: 0..1023) ─────────────
#define PULSE_MIN_DC        120.0f  // Below this = unplugged / open ground
#define PULSE_MAX_DC        940.0f  // Above this = saturated / railed
#define PULSE_MIN_AMP       8.0f    // Minimum peak-to-peak swing for valid finger pulse
#define PULSE_REFRACTORY_MS 420UL   // Ignores dicrotic notch double-triggers (~143 BPM max)
#define PULSE_TIMEOUT_MS    12000UL // Survive HTTPS TLS latency without clearing valid BPM

// ── Object Instances (Zero-Heap Static Instances for 0x27 & 0x3F LCDs) ─
DHT dht(DHT_PIN, DHT_TYPE);
LiquidCrystal_I2C lcd27(0x27, LCD_COLS, LCD_ROWS);
LiquidCrystal_I2C lcd3F(0x3F, LCD_COLS, LCD_ROWS);
LiquidCrystal_I2C* lcd = &lcd27;
Adafruit_MLX90614 mlx = Adafruit_MLX90614();
WiFiClient plainClient;
BearSSL::WiFiClientSecure secureClient;

// ── Dynamic Backend URL (supports hotspot auto-discovery on 172.20.10.x)
String g_backendBaseUrl = String(BACKEND_BASE_URL);

// ── Hardware Availability Flags ────────────────────────────────────────
bool g_lcdReady         = false;
uint8_t g_lcdAddr       = 0x27;
bool g_mlxReady         = false;
bool g_deviceRegistered = false;
bool g_serverOK         = false;
int  g_lastHttpCode     = 0;
unsigned long g_seqNo   = 0;

// ── Global Sensor State ────────────────────────────────────────────────
float g_ambientTempC    = NAN;
float g_ambientHumPct   = NAN;
bool  g_dhtValid        = false;

float g_skinTempC       = NAN;
float g_mlxAmbTempC     = NAN;
bool  g_mlxValid        = false;

// HW-227 Analog PPG State
static const byte RATE_BUF_SIZE = 6;
byte  g_rates[RATE_BUF_SIZE] = {0};
byte  g_rateSpot        = 0;
unsigned long g_lastBeatMs   = 0;
int   g_beatAvg         = 0;
int   g_lastValidBpm    = 0;
int   g_pulseRaw        = 0;
float g_pulseDc         = 512.0f;
float g_pulsePeak       = 512.0f;
float g_pulseTrough     = 512.0f;
float g_pulseAmp        = 0.0f;
bool  g_pulseAboveThresh = false;
bool  g_fingerOn        = false;

// ── Global Backend Alert State (parsed from FastAPI response) ──────────
String g_alertTitle[4];
String g_alertSev[4];
int    g_alertCount     = 0;

// ── Display & Carousel State ───────────────────────────────────────────
int g_screen            = 0;
int g_alertPage         = 0;
unsigned long g_lastSend   = 0;
unsigned long g_lastScreen = 0;
unsigned long g_lastSample = 0;
unsigned long g_lastMlx    = 0;
unsigned long g_lastPulse    = 0;
unsigned long g_lastRegTry   = 0;
unsigned long g_lastWifiTry  = 0;
unsigned long g_lastDiscover = 0;
#define WIFI_RETRY_MS     15000UL // Non-blocking Wi-Fi retry every 15s in loop()
#define DISCOVER_RETRY_MS 30000UL // Throttle subnet discovery so it never starves HW-227 100Hz PPG

// ── Active Software-I2C Bus Tracker ────────────────────────────────────
int8_t g_activeSda      = -1;
int8_t g_activeScl      = -1;

// ── Custom LCD 5x8 Characters (Pixel-Perfect Glyphs) ───────────────────
byte degreeChar[8] = {0b00110, 0b01001, 0b01001, 0b00110,
                      0b00000, 0b00000, 0b00000, 0b00000};
byte tickChar[8]   = {0b00000, 0b00001, 0b00011, 0b10110,
                      0b11100, 0b01000, 0b00000, 0b00000};
byte alertChar[8]  = {0b00100, 0b01110, 0b01110, 0b01110,
                      0b11111, 0b00000, 0b00100, 0b00000};
byte heartChar[8]  = {0b00000, 0b01010, 0b11111, 0b11111,
                      0b11111, 0b01110, 0b00100, 0b00000};

#define CHAR_DEG   0
#define CHAR_TICK  1
#define CHAR_ALERT 2
#define CHAR_HEART 3

// ── Forward Declarations ───────────────────────────────────────────────
void selectI2cBus(uint8_t sdaPin, uint8_t sclPin);
bool i2cDevicePresent(uint8_t addr);
void initI2cBusAndLcd();
void initSensors();
void showBoot();
void connectWiFi();
bool beginBackendHttp(HTTPClient &http, const String &url);
void discoverLocalBackend();
void registerDeviceWithBackend();
void pollHw227Pulse();
void readAmbientAndIrSensors();
void sendToServer();
void parseResponse(String &body);
void printSensorsToSerial();
void advanceScreen();
void drawScreen();
void screenVitals();
void screenSkinTemp();
void screenAmbient();
void screenAlerts();
void screenSystem();
void lcdStatus(String line0, String line1);

// ══════════════════════════════════════════════════════════════════════
//   SETUP
// ══════════════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println(F("\n\n=== AI Powered Health Intilligence System - ESP8266 v3.2 ==="));
  secureClient.setInsecure();
  secureClient.setBufferSizes(1024, 512);

  // 1. I2C Bus & 16x2 LCD Initialization (AgriRover HW-61 pattern on D6/D7)
  initI2cBusAndLcd();

  // 2. Boot Screen Animation
  showBoot();

  // 3. Initialize Physical Sensors (DHT11, GY-906 on D2/D1, HW-227 on A0)
  initSensors();

  // 4. Connect WiFi with LCD feedback
  connectWiFi();

  // 5. Initial Sensor Read & First Backend Sync
  readAmbientAndIrSensors();
  if (WiFi.status() == WL_CONNECTED) {
    registerDeviceWithBackend();
    sendToServer();
  }

  // 6. Draw Initial LCD Screen
  drawScreen();
}

// ══════════════════════════════════════════════════════════════════════
//   MAIN NON-BLOCKING LOOP
// ══════════════════════════════════════════════════════════════════════
void loop() {
  unsigned long now = millis();

  // 1. Sample HW-227 Analog Pulse Sensor at 100 Hz (every 10 ms)
  pollHw227Pulse();

  // 2. Non-blocking Wi-Fi reconnect (never freezes HW-227 pulse sampling or LCD!)
  if (WiFi.status() != WL_CONNECTED) {
    g_serverOK = false;
    g_deviceRegistered = false;
    if (now - g_lastWifiTry >= WIFI_RETRY_MS) {
      g_lastWifiTry = now;
      Serial.println(F("[WIFI] Retrying connection in background..."));
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
  } else if (!g_deviceRegistered && (now - g_lastRegTry >= REG_RETRY_MS)) {
    g_lastRegTry = now;
    registerDeviceWithBackend();
  }

  // 3. Periodic DHT11 & GY-906 reads
  readAmbientAndIrSensors();

  // 4. POST telemetry to FastAPI every SEND_INTERVAL
  if (now - g_lastSend >= SEND_INTERVAL || g_lastSend == 0) {
    g_lastSend = now;
    printSensorsToSerial();
    if (WiFi.status() == WL_CONNECTED) {
      sendToServer();
    }
  }

  // 5. Rotate 16x2 LCD screen carousel every SCREEN_INTERVAL
  if (now - g_lastScreen >= SCREEN_INTERVAL) {
    g_lastScreen = now;
    advanceScreen();
    drawScreen();
  }

  yield();
}

// ══════════════════════════════════════════════════════════════════════
//   DEDICATED SOFTWARE-I2C BUS SWITCHER & 16x2 LCD INITIALIZATION
// ══════════════════════════════════════════════════════════════════════
void selectI2cBus(uint8_t sdaPin, uint8_t sclPin) {
  if (g_activeSda == (int8_t)sdaPin && g_activeScl == (int8_t)sclPin) return;
  Wire.begin(sdaPin, sclPin);
  Wire.setClock(100000);
  Wire.setClockStretchLimit(15000);
  g_activeSda = (int8_t)sdaPin;
  g_activeScl = (int8_t)sclPin;
}

bool i2cDevicePresent(uint8_t addr) {
  Wire.beginTransmission(addr);
  return (Wire.endTransmission() == 0);
}

void initI2cBusAndLcd() {
  selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);

  if (i2cDevicePresent(0x27)) {
    g_lcdAddr = 0x27;
    lcd = &lcd27;
    g_lcdReady = true;
  } else if (i2cDevicePresent(0x3F)) {
    g_lcdAddr = 0x3F;
    lcd = &lcd3F;
    g_lcdReady = true;
  } else {
    g_lcdAddr = 0x27;
    lcd = &lcd27;
    g_lcdReady = false;
  }

  lcd->init();
  lcd->backlight();

  lcd->createChar(CHAR_DEG, degreeChar);
  lcd->createChar(CHAR_TICK, tickChar);
  lcd->createChar(CHAR_ALERT, alertChar);
  lcd->createChar(CHAR_HEART, heartChar);

  Serial.printf("[LCD] Bus D6/D7 init done (detected=%s at 0x%02X)\n",
                g_lcdReady ? "YES" : "NO", g_lcdAddr);
}

// ══════════════════════════════════════════════════════════════════════
//   SENSOR INITIALIZATION (DHT11, GY-906 on D2/D1, HW-227 on A0)
// ══════════════════════════════════════════════════════════════════════
void initSensors() {
  dht.begin();

  // Seed HW-227 baseline from current A0 reading
  int initialRaw = analogRead(PULSE_PIN);
  g_pulseRaw    = initialRaw;
  g_pulseDc     = (float)initialRaw;
  g_pulsePeak   = (float)initialRaw;
  g_pulseTrough = (float)initialRaw;
  Serial.printf("[ADC] HW-227 Pulse Sensor initialized on A0 (raw=%d)\n", initialRaw);

  // GY-906 (MLX90614) on dedicated bus D2 (SDA) / D1 (SCL)
  selectI2cBus(MLX_SDA_PIN, MLX_SCL_PIN);
  if (i2cDevicePresent(0x5A) && mlx.begin(0x5A, &Wire)) {
    g_mlxReady = true;
    Serial.println(F("[I2C] GY-906 (MLX90614) ready on D2/D1 at 0x5A"));
  } else {
    g_mlxReady = false;
    Serial.println(F("[WARN] GY-906 (MLX90614) not detected on D2/D1 at 0x5A"));
  }
}

// ══════════════════════════════════════════════════════════════════════
//   HW-227 ANALOG OPTICAL PULSE PROCESSING (100 Hz Smoothed Adaptive PPG)
// ══════════════════════════════════════════════════════════════════════
void pollHw227Pulse() {
  unsigned long now = millis();
  if (now - g_lastPulse < PULSE_SAMPLE_MS) return;
  g_lastPulse = now;

  int raw = analogRead(PULSE_PIN);
  g_pulseRaw = raw;

  // Reject rail-clamped finger-press/lift spikes so they never poison the beat threshold
  if (raw < 30 || raw > 990) {
    return;
  }

  static float smoothRaw = 512.0f;
  static float winPeak   = 512.0f;
  static float winTrough = 512.0f;
  static unsigned long winStartMs = 0;

  if (winStartMs == 0) {
    smoothRaw  = (float)raw;
    g_pulseDc  = (float)raw;
    winPeak    = (float)raw;
    winTrough  = (float)raw;
    winStartMs = now;
  }

  // Smooth out ESP8266 Wi-Fi ADC jitter while preserving systolic pulse peaks
  smoothRaw = 0.60f * smoothRaw + 0.40f * (float)raw;
  g_pulseDc = 0.92f * g_pulseDc + 0.08f * smoothRaw;

  if (smoothRaw > winPeak)   winPeak   = smoothRaw;
  if (smoothRaw < winTrough) winTrough = smoothRaw;

  // Refresh the active envelope every 1.5s so touch spikes clear out immediately
  if (now - winStartMs >= 1500UL) {
    g_pulsePeak   = winPeak;
    g_pulseTrough = winTrough;
    g_pulseAmp    = g_pulsePeak - g_pulseTrough;
    winPeak       = smoothRaw;
    winTrough     = smoothRaw;
    winStartMs    = now;
  } else {
    float liveAmp = winPeak - winTrough;
    if (g_pulseAmp < PULSE_MIN_AMP && liveAmp >= PULSE_MIN_AMP) {
      g_pulsePeak   = winPeak;
      g_pulseTrough = winTrough;
      g_pulseAmp    = liveAmp;
    }
  }

  bool signalInBand = (g_pulseDc >= PULSE_MIN_DC && g_pulseDc <= PULSE_MAX_DC &&
                       g_pulseAmp >= PULSE_MIN_AMP && g_pulseAmp <= 450.0f);

  if (signalInBand) {
    float mid = 0.5f * (g_pulsePeak + g_pulseTrough);
    float upperThresh = mid + 0.18f * g_pulseAmp;
    float lowerThresh = mid - 0.05f * g_pulseAmp;

    if (!g_pulseAboveThresh && smoothRaw > upperThresh) {
      g_pulseAboveThresh = true;
      unsigned long delta = now - g_lastBeatMs;

      if (g_lastBeatMs > 0 && delta >= PULSE_REFRACTORY_MS && delta <= 1500UL) {
        float bpm = 60000.0f / (float)delta;
        if (bpm >= 45.0f && bpm <= 150.0f) {
          g_rates[g_rateSpot++] = (byte)roundf(bpm);
          g_rateSpot %= RATE_BUF_SIZE;

          int sum = 0, cnt = 0;
          for (byte i = 0; i < RATE_BUF_SIZE; i++) {
            if (g_rates[i] > 0) {
              sum += g_rates[i];
              cnt++;
            }
          }
          if (cnt >= 1) {
            g_beatAvg = sum / cnt;
            g_lastValidBpm = g_beatAvg;
            g_fingerOn = true;
          }
        }
      }
      g_lastBeatMs = now;
    } else if (g_pulseAboveThresh && smoothRaw < lowerThresh) {
      g_pulseAboveThresh = false;
    }
  }

  // Only clear BPM after PULSE_TIMEOUT_MS with no valid beat
  if (g_lastBeatMs > 0 && (now - g_lastBeatMs > PULSE_TIMEOUT_MS)) {
    g_fingerOn = false;
    g_beatAvg  = 0;
    memset(g_rates, 0, sizeof(g_rates));
    g_rateSpot = 0;
  }
}

// ══════════════════════════════════════════════════════════════════════
//   READ DHT11 & GY-906 (MLX90614)
// ══════════════════════════════════════════════════════════════════════
void readAmbientAndIrSensors() {
  unsigned long now = millis();

  if (now - g_lastSample >= SAMPLE_INTERVAL || g_lastSample == 0) {
    g_lastSample = now;
    float h = dht.readHumidity();
    float t = dht.readTemperature();
    if (!isnan(h) && !isnan(t) && h >= 5.0f && h <= 100.0f && t >= -10.0f && t <= 60.0f) {
      g_ambientTempC  = t;
      g_ambientHumPct = h;
      g_dhtValid      = true;
    } else {
      g_dhtValid = false;
    }
  }

  if (g_mlxReady && (now - g_lastMlx >= MLX_INTERVAL || g_lastMlx == 0)) {
    g_lastMlx = now;
    selectI2cBus(MLX_SDA_PIN, MLX_SCL_PIN);
    Wire.setClock(50000);   // MLX90614 SMBus is most stable at 50 kHz on ESP8266
    delay(3);               // Allow SDA/SCL lines to settle after LCD bus switch

    double objT = NAN;
    double ambT = NAN;
    for (int attempt = 0; attempt < 2; attempt++) {
      objT = mlx.readObjectTempC();
      ambT = mlx.readAmbientTempC();
      if (!isnan(objT) && objT > 15.0 && objT < 45.0) break;
      delay(4);
    }

    if (!isnan(objT) && objT > 15.0 && objT < 45.0) {
      g_skinTempC   = (float)objT;
      g_mlxAmbTempC = (!isnan(ambT) && ambT > -20.0 && ambT < 70.0) ? (float)ambT : NAN;
      g_mlxValid    = true;
    } else if (isnan(g_skinTempC)) {
      g_mlxValid = false;
    }
  }
}

// ══════════════════════════════════════════════════════════════════════
//   LOCAL MAC SUBNET AUTO-DISCOVERY (For Mobile Hotspot 172.20.10.x)
// ══════════════════════════════════════════════════════════════════════
bool beginBackendHttp(HTTPClient &http, const String &url) {
  if (url.startsWith("https://")) {
    secureClient.setInsecure();
    return http.begin(secureClient, url);
  }
  return http.begin(plainClient, url);
}

void discoverLocalBackend() {
  // Never probe local hotspot IPs when configured for a cloud HTTPS backend (Azure)
  if (g_backendBaseUrl.startsWith("https://")) {
    return;
  }
  unsigned long now = millis();
  if (g_lastDiscover > 0 && (now - g_lastDiscover < DISCOVER_RETRY_MS)) {
    return; // Never block HW-227 pulse sampling on every failed HTTP call
  }
  g_lastDiscover = now;

  IPAddress localIp = WiFi.localIP();
  if (localIp[0] == 172 && localIp[1] == 20 && localIp[2] == 10) {
    Serial.println(F("[DISCOVERY] Probing hotspot subnet for FastAPI on port 8000..."));
    WiFiClient probe;
    probe.setTimeout(60);
    IPAddress candidate = localIp;
    for (int host = 2; host <= 14; host++) {
      candidate[3] = host;
      if (candidate == localIp) continue;
      if (probe.connect(candidate, 8000)) {
        probe.stop();
        g_backendBaseUrl = "http://" + candidate.toString() + ":8000";
        Serial.printf("[DISCOVERY] Found FastAPI server at %s!\n", g_backendBaseUrl.c_str());
        return;
      }
      pollHw227Pulse();
      yield();
    }
  }
}

// ══════════════════════════════════════════════════════════════════════
//   REGISTER DEVICE WITH FASTAPI BACKEND
// ══════════════════════════════════════════════════════════════════════
void registerDeviceWithBackend() {
  if (WiFi.status() != WL_CONNECTED) return;

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<384> doc;
#endif
  doc["device_id"]        = DEVICE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["board_model"]      = "ESP8266-NodeMCU";
  doc["wifi_rssi_dbm"]    = WiFi.RSSI();
  doc["ip_address"]       = WiFi.localIP().toString();

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonArray sensors = doc["sensors"].to<JsonArray>();
#else
  JsonArray sensors = doc.createNestedArray("sensors");
#endif
  sensors.add("HW227");
  if (g_mlxReady) sensors.add("MLX90614ESF");
  sensors.add("DHT11");
  if (g_lcdReady) sensors.add("LCD1602_I2C");

  String body;
  serializeJson(doc, body);

  HTTPClient http;
  String url = g_backendBaseUrl + String(REGISTER_ENDPOINT);
  if (!beginBackendHttp(http, url)) return;
  http.setTimeout(url.startsWith("https://") ? 3500 : 900);
  http.addHeader("Content-Type", "application/json");
  if (strlen(IOT_DEVICE_TOKEN) > 0) {
    http.addHeader("Authorization", String("Bearer ") + IOT_DEVICE_TOKEN);
  }

  int code = http.POST(body);
  Serial.printf("[REG] POST %s -> HTTP %d\n", url.c_str(), code);
  http.end();

  if (code >= 200 && code < 300) {
    g_deviceRegistered = true;
    g_serverOK = true;
  } else {
    discoverLocalBackend();
  }
}

// ══════════════════════════════════════════════════════════════════════
//   SEND TELEMETRY TO FASTAPI + PARSE ALERTS RESPONSE
// ══════════════════════════════════════════════════════════════════════
void sendToServer() {
#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<640> doc;
#endif
  doc["device_id"]        = DEVICE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["board_model"]      = "ESP8266-NodeMCU";
  doc["sequence_no"]      = g_seqNo++;
  doc["wifi_rssi_dbm"]    = WiFi.RSSI();
  doc["finger_detected"]  = g_fingerOn;
  doc["is_simulated"]     = false;

  if (g_dhtValid) {
    doc["ambient_temp_c"]       = roundf(g_ambientTempC * 10.0f) / 10.0f;
    doc["ambient_humidity_pct"] = roundf(g_ambientHumPct * 10.0f) / 10.0f;
  } else {
    doc["ambient_temp_c"]       = nullptr;
    doc["ambient_humidity_pct"] = nullptr;
  }

  if (g_mlxValid) {
    doc["skin_surface_temp_c"] = roundf(g_skinTempC * 100.0f) / 100.0f;
    if (!isnan(g_mlxAmbTempC)) {
      doc["mlx_ambient_temp_c"] = roundf(g_mlxAmbTempC * 100.0f) / 100.0f;
    } else {
      doc["mlx_ambient_temp_c"] = nullptr;
    }
  } else {
    doc["skin_surface_temp_c"] = nullptr;
    doc["mlx_ambient_temp_c"]  = nullptr;
  }

  // HW-227 measures Heart Rate (BPM) only; SpO2 is honestly reported as null
  if (g_fingerOn && g_beatAvg >= 40) {
    doc["heart_rate_bpm"] = (float)g_beatAvg;
  } else {
    doc["heart_rate_bpm"] = nullptr;
  }
  doc["spo2_pct"]            = nullptr;
  doc["perfusion_index_pct"] = nullptr;
  doc["ir_raw"]              = nullptr;
  doc["red_raw"]             = g_pulseRaw;

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonObject status = doc["sensor_status"].to<JsonObject>();
#else
  JsonObject status = doc.createNestedObject("sensor_status");
#endif
  status["DHT11"]       = g_dhtValid ? "OK" : "UNAVAILABLE";
  status["MLX90614ESF"] = g_mlxReady ? (g_mlxValid ? "OK" : "READ_ERR") : "NOT_FOUND";
  status["HW227"]       = g_fingerOn ? "OK" : "NO_FINGER";
  status["LCD1602_I2C"] = g_lcdReady ? "OK" : "NOT_FOUND";

  String body;
  serializeJson(doc, body);

  HTTPClient http;
  String url = g_backendBaseUrl + String(TELEMETRY_ENDPOINT);
  if (!beginBackendHttp(http, url)) {
    g_serverOK = false;
    g_lastHttpCode = -1;
    return;
  }

  http.setTimeout(url.startsWith("https://") ? 3500 : 900);
  http.addHeader("Content-Type", "application/json");
  if (strlen(IOT_DEVICE_TOKEN) > 0) {
    http.addHeader("Authorization", String("Bearer ") + IOT_DEVICE_TOKEN);
  }

  int code = http.POST(body);
  g_lastHttpCode = code;
  if (code == 200 || code == 201) {
    String resp = http.getString();
    g_serverOK = true;
    Serial.printf("[HTTP] POST %s -> %d OK\n", url.c_str(), code);
    parseResponse(resp);
  } else {
    g_serverOK = false;
    Serial.printf("[HTTP] POST %s failed (code %d: %s)\n",
                  url.c_str(), code, http.errorToString(code).c_str());
    discoverLocalBackend();
  }
  http.end();
  // Reset beat phase timer after blocking HTTPS POST so the TLS duration isn't counted as an IBI gap
  g_pulseAboveThresh = false;
}

// ══════════════════════════════════════════════════════════════════════
//   PARSE FASTAPI RESPONSE (Extracts Active Alerts for LCD Screen 3)
// ══════════════════════════════════════════════════════════════════════
void parseResponse(String &body) {
#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<1536> doc;
#endif
  if (deserializeJson(doc, body)) return;

  g_alertCount = 0;
  JsonArray arr = doc["alerts_triggered"].as<JsonArray>();
  for (JsonObject a : arr) {
    if (g_alertCount >= 4) break;
    String metric = a["metric"] | "ALERT";
    String sev    = a["severity"] | "WARNING";
    g_alertTitle[g_alertCount] = metric;
    g_alertSev[g_alertCount]   = sev;
    g_alertCount++;
  }
  g_alertPage = 0;
}

// ══════════════════════════════════════════════════════════════════════
//   SERIAL MONITOR TELEMETRY SUMMARY
// ══════════════════════════════════════════════════════════════════════
void printSensorsToSerial() {
  Serial.printf(
      "[SENSORS] HW(LCD=%s@0x%02X GY906=%s HW227=%s DHT=%s) | "
      "HR:%d BPM (A0=%d Amp=%.0f) | Skin:%sC | Room:%sC H:%s%% | API:%d\n",
      g_lcdReady ? "OK" : "NO", g_lcdAddr,
      g_mlxReady ? "OK" : "NO",
      g_fingerOn ? "OK" : "WAIT",
      g_dhtValid ? "OK" : "WAIT",
      (g_fingerOn && g_beatAvg >= 40) ? g_beatAvg : 0,
      g_pulseRaw, g_pulseAmp,
      g_mlxValid ? String(g_skinTempC, 2).c_str() : "--",
      g_dhtValid ? String(g_ambientTempC, 1).c_str() : "--",
      g_dhtValid ? String(g_ambientHumPct, 0).c_str() : "--",
      g_lastHttpCode);
}

// ══════════════════════════════════════════════════════════════════════
//   LCD SCREEN CAROUSEL ROTATION (AgriRover Style)
// ══════════════════════════════════════════════════════════════════════
void advanceScreen() {
  if (g_screen == 0) {
    g_screen = 1;
  } else if (g_screen == 1) {
    g_screen = 2;
  } else if (g_screen == 2) {
    if (g_alertCount > 0) {
      g_screen = 3;
      g_alertPage = 0;
    } else {
      g_screen = 4;
    }
  } else if (g_screen == 3) {
    g_alertPage++;
    if (g_alertPage >= g_alertCount) {
      g_screen = 4;
      g_alertPage = 0;
    }
  } else {
    g_screen = 0;
  }
}

// ── Helper: Write exactly 16 chars padded with spaces (zero flicker/ghosts)
void lcdWriteRow(uint8_t row, const char* text) {
  char buf[17];
  size_t len = strlen(text);
  for (uint8_t i = 0; i < 16; i++) {
    buf[i] = (i < len) ? text[i] : ' ';
  }
  buf[16] = '\0';
  lcd->setCursor(0, row);
  lcd->print(buf);
}

void drawScreen() {
  selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);
  switch (g_screen) {
    case 0: screenVitals();   break;
    case 1: screenSkinTemp(); break;
    case 2: screenAmbient();  break;
    case 3: screenAlerts();   break;
    case 4: screenSystem();   break;
    default: screenVitals();  break;
  }
}

// ── LCD SCREEN 0 : HW-227 HEART RATE (Live + Last Held) ───────────────
void screenVitals() {
  char r0[17];
  char r1[17];

  if (g_fingerOn && g_beatAvg >= 40) {
    lcd->setCursor(0, 0);
    lcd->write((uint8_t)CHAR_HEART);
    lcd->print(" HEART RATE  OK");

    snprintf(r1, sizeof(r1), "  %3d BPM  LIVE ", g_beatAvg);
    lcdWriteRow(1, r1);
  } else if (g_lastValidBpm >= 40) {
    lcd->setCursor(0, 0);
    lcd->write((uint8_t)CHAR_HEART);
    snprintf(r0, sizeof(r0), " LAST HR:%3dBPM", g_lastValidBpm);
    lcd->print(r0);

    lcdWriteRow(1, "Place Finger... ");
  } else {
    lcd->setCursor(0, 0);
    lcd->write((uint8_t)CHAR_HEART);
    lcd->print(" HEART RATE    ");
    lcdWriteRow(1, "Place Finger... ");
  }
}

// ── LCD SCREEN 1 : GY-906 IR SKIN TEMPERATURE ─────────────────────────
void screenSkinTemp() {
  lcdWriteRow(0, "SKIN TEMP (IR)  ");
  if (g_mlxValid) {
    char num[8];
    snprintf(num, sizeof(num), "  %4.1f", g_skinTempC);
    lcd->setCursor(0, 1);
    lcd->print(num);
    lcd->write((uint8_t)CHAR_DEG);
    lcd->print("C    ");
    lcd->write((uint8_t)CHAR_TICK);
    lcd->print("OK ");
  } else {
    lcdWriteRow(1, g_mlxReady ? "  --.- C   WAIT " : "Sensor Missing  ");
  }
}

// ── LCD SCREEN 2 : DHT11 ROOM TEMPERATURE & HUMIDITY ──────────────────
void screenAmbient() {
  if (g_dhtValid) {
    char r0[14];
    snprintf(r0, sizeof(r0), "ROOM TEMP: %2d", (int)round(g_ambientTempC));
    lcd->setCursor(0, 0);
    lcd->print(r0);
    lcd->write((uint8_t)CHAR_DEG);
    lcd->print("C ");

    char r1[17];
    snprintf(r1, sizeof(r1), "HUMIDITY : %2d%%  ", (int)round(g_ambientHumPct));
    lcdWriteRow(1, r1);
  } else {
    lcdWriteRow(0, "ROOM TEMP: -- C ");
    lcdWriteRow(1, "HUMIDITY : -- % ");
  }
}

// ── LCD SCREEN 3 : FASTAPI HEALTH ALERTS ──────────────────────────────
void screenAlerts() {
  if (g_alertCount == 0) {
    lcd->setCursor(0, 0);
    lcd->print("  ");
    lcd->write((uint8_t)CHAR_TICK);
    lcd->print(" ALL CLEAR   ");
    lcdWriteRow(1, "Vitals Nominal  ");
    return;
  }

  int i = (g_alertPage < g_alertCount) ? g_alertPage : 0;
  char r0[16];
  snprintf(r0, sizeof(r0), "%-15.15s", g_alertTitle[i].c_str());
  lcd->setCursor(0, 0);
  lcd->write((uint8_t)CHAR_ALERT);
  lcd->print(r0);

  char r1[17];
  if (g_alertCount > 1) {
    snprintf(r1, sizeof(r1), "%-11.11s %d/%d ", g_alertSev[i].c_str(), i + 1, g_alertCount);
  } else {
    snprintf(r1, sizeof(r1), "%-16.16s", g_alertSev[i].c_str());
  }
  lcdWriteRow(1, r1);
}

// ── LCD SCREEN 4 : WIFI, FASTAPI & NODE STATUS ────────────────────────
void screenSystem() {
  bool wifiOk = (WiFi.status() == WL_CONNECTED);
  char r0[17];
  char r1[17];
  snprintf(r0, sizeof(r0), "WiFi:%-3s API:%-3s", wifiOk ? "OK" : "OFF", g_serverOK ? "OK" : "OFF");
  snprintf(r1, sizeof(r1), "ESP8266  PKT#%03lu", g_seqNo % 1000UL);
  lcdWriteRow(0, r0);
  lcdWriteRow(1, r1);
}

// ══════════════════════════════════════════════════════════════════════
//   UTILITY, BOOT & WIFI ANIMATIONS (AgriRover Style)
// ══════════════════════════════════════════════════════════════════════
void lcdStatus(String line0, String line1) {
  selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);
  lcd->clear();
  lcd->setCursor(0, 0);
  lcd->print(line0.substring(0, 16));
  lcd->setCursor(0, 1);
  lcd->print(line1.substring(0, 16));
}

void showBoot() {
  selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);
  lcd->clear();
  lcd->setCursor(0, 0);
  lcd->print("HEALTH AI NODE");
  lcd->setCursor(0, 1);
  lcd->print("Initializing...");
  delay(1500);

  lcd->clear();
  lcd->setCursor(0, 0);
  lcd->print("Connecting WiFi");
  lcd->setCursor(0, 1);
  lcd->print(WIFI_SSID);
}

void connectWiFi() {
  Serial.print(F("[WIFI] Connecting to: "));
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 30) {
    delay(500);
    yield();
    Serial.print(".");
    tries++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print(F("[WIFI] Connected! IP: "));
    Serial.println(WiFi.localIP());

    selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);
    lcd->clear();
    lcd->setCursor(0, 0);
    lcd->print("WiFi Connected!");
    lcd->setCursor(0, 1);
    lcd->print(WiFi.localIP());
    delay(2000);

    lcd->clear();
    lcd->setCursor(0, 0);
    lcd->print("FastAPI Server:");
    lcd->setCursor(0, 1);
    String hostLabel = g_backendBaseUrl;
    hostLabel.replace("http://", "");
    lcd->print(hostLabel.substring(0, 16));
    delay(1500);
  } else {
    Serial.println(F("\n[WIFI] Connect FAILED!"));
    selectI2cBus(LCD_SDA_PIN, LCD_SCL_PIN);
    lcd->clear();
    lcd->setCursor(0, 0);
    lcd->print("!WiFi FAILED!");
    lcd->setCursor(0, 1);
    lcd->print("Check SSID/Pass");
    delay(2500);
  }
}
