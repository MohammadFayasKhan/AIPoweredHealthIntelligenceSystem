/*
 * ============================================================================
 * AI-Powered Health Monitoring Multimodal System: ESP32 Firmware (Arduino IDE)
 * ============================================================================
 * Target Board : ESP32 DevKit v1 (ESP-WROOM-32, 3.3V Logic)
 * Sensors      :
 *   1. MAX30102       -> I2C (0x57) : Optical Heart Rate & SpO2 (Red 660nm + IR 880nm)
 *   2. MLX90614ESF    -> I2C (0x5A) : Non-Contact IR Skin Surface & Die Temperature
 *   3. SSD1306 0.96"  -> I2C (0x3C) : 128x64 Monochrome OLED Telemetry Display
 *   4. DHT11          -> GPIO 4     : Ambient Room Temperature & Relative Humidity
 *
 * WIRING DIAGRAM (ASCII PINOUT)
 * -----------------------------
 *   ESP32 DevKit       Shared I2C Bus (100 kHz)
 *   ------------       ------------------------
 *   3.3V  -----------> VCC (MAX30102, SSD1306, DHT11, MLX90614ESF-BAA*)
 *   GND   -----------> GND (Common Ground across ALL modules)
 *   GPIO 21 (SDA) ---> SDA (MAX30102 + MLX90614ESF + SSD1306)
 *   GPIO 22 (SCL) ---> SCL (MAX30102 + MLX90614ESF + SSD1306)
 *   GPIO 4        ---> DATA (DHT11, add 10k pull-up to 3.3V if bare 4-pin module)
 *
 *   *IMPORTANT POWER NOTE FOR MLX90614:
 *    - MLX90614ESF-BAA (3V) and GY-960/GY-906 breakout boards with onboard 3.3V LDO
 *      can be powered from 3.3V (verify LDO dropout; if GY-906 uses 5V VIN with 3.3V
 *      pull-ups, confirm SDA/SCL idle voltage is <= 3.3V before connecting to ESP32).
 *    - Add external 4.7 kOhm pull-ups from SDA->3.3V and SCL->3.3V if bus wires > 15cm.
 *
 * REQUIRED ARDUINO IDE LIBRARIES (Install via Library Manager):
 *   1. "SparkFun MAX3010x Pulse and Proximity Sensor Library" (MAX30105.h, heartRate.h)
 *   2. "Adafruit MLX90614 Library"
 *   3. "Adafruit SSD1306" + "Adafruit GFX Library"
 *   4. "DHT sensor library" by Adafruit (+ "Adafruit Unified Sensor")
 *   5. "ArduinoJson" by Benoit Blanchon (v6 or v7)
 *
 * CLINICAL HONESTY & MEASUREMENT NOTES:
 *   - DHT11 measures ambient room temperature & humidity (NOT body temp).
 *   - MLX90614ESF measures non-contact skin surface IR temperature (1-3 cm distance),
 *     which is lower than internal core temperature (~32-35.5 C vs 36.5-37.5 C).
 *   - MAX30102 reports BPM & SpO2 ONLY when `irRaw > IR_FINGER_THRESHOLD`.
 *     When no finger is present, JSON sends `null` rather than 0 or fake values.
 * ============================================================================
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <math.h>
#include <DHT.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <Adafruit_MLX90614.h>
#include <MAX30105.h>
#include <heartRate.h>
#include <ArduinoJson.h>

#if __has_include("config.h")
  #include "config.h"
#else
  #include "config.example.h"
#endif

// --- Pin & Hardware Definitions ---
static const int PIN_I2C_SDA = 21;
static const int PIN_I2C_SCL = 22;
static const int PIN_DHT11   = 4;
static const int SCREEN_W    = 128;
static const int SCREEN_H    = 64;
static const uint8_t OLED_ADDR = 0x3C;

// --- Sensor Objects ---
DHT dht(PIN_DHT11, DHT11);
Adafruit_SSD1306 display(SCREEN_W, SCREEN_H, &Wire, -1);
Adafruit_MLX90614 mlx = Adafruit_MLX90614();
MAX30105 particleSensor;

// --- Sensor Availability Flags (True Hardware Probing) ---
bool oledReady     = false;
bool mlxReady      = false;
bool max30102Ready = false;

// --- Non-Blocking Timers ---
unsigned long lastDhtMs        = 0;
unsigned long lastTelemetryMs  = 0;
unsigned long lastOledMs       = 0;
unsigned long lastOledPageMs   = 0;
unsigned long lastWifiAttemptMs = 0;
uint8_t oledPage = 0;
unsigned long seqCounter = 0;

// --- DHT11 State ---
float ambientTempC = NAN;
float ambientHumidityPct = NAN;
bool dhtValid = false;

// --- MLX90614 State ---
float skinSurfaceTempC = NAN;
float mlxAmbientTempC  = NAN;
bool mlxValid = false;

// --- MAX30102 Optical Signal Processing State ---
static const byte RATE_BUF_SIZE = 6;
byte rates[RATE_BUF_SIZE];
byte rateSpot = 0;
long lastBeatMs = 0;
float beatsPerMinute = 0.0f;
int beatAvg = 0;

// DC-Removal & AC-RMS accumulators for empirical R-ratio SpO2 estimation
double redDc = 0.0;
double irDc  = 0.0;
double redAcSqSum = 0.0;
double irAcSqSum  = 0.0;
uint16_t spo2SampleCount = 0;
float spo2Pct = NAN;
float perfusionIndexPct = 0.0f;
uint32_t latestIrRaw = 0;
uint32_t latestRedRaw = 0;
bool fingerDetected = false;

// ----------------------------------------------------------------------------
// Helper: Probe an I2C address cleanly at 100kHz
// ----------------------------------------------------------------------------
bool i2cDevicePresent(uint8_t addr) {
  Wire.beginTransmission(addr);
  return (Wire.endTransmission() == 0);
}

// ----------------------------------------------------------------------------
// Helper: Maintain Wi-Fi connectivity without blocking sensor FIFO polling
// ----------------------------------------------------------------------------
void ensureWifiConnected() {
  if (WiFi.status() == WL_CONNECTED) return;
  unsigned long now = millis();
  if (now - lastWifiAttemptMs >= WIFI_RETRY_INTERVAL_MS) {
    lastWifiAttemptMs = now;
    Serial.println("[WIFI] Attempting connection...");
    WiFi.disconnect(false);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

// ----------------------------------------------------------------------------
// Helper: Register device capabilities with FastAPI backend once Wi-Fi is up
// ----------------------------------------------------------------------------
void registerDeviceWithBackend() {
  if (WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  String url = String(BACKEND_BASE_URL) + String(REGISTER_ENDPOINT);
  http.begin(url);
  http.setTimeout(4000);
  http.addHeader("Content-Type", "application/json");
  if (strlen(IOT_DEVICE_TOKEN) > 0) {
    http.addHeader("Authorization", String("Bearer ") + IOT_DEVICE_TOKEN);
  }

  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["board_model"] = "ESP32-DevKit";
  doc["wifi_rssi_dbm"] = WiFi.RSSI();
  doc["ip_address"] = WiFi.localIP().toString();
  JsonArray sensors = doc["sensors"].to<JsonArray>();
  if (max30102Ready) sensors.add("MAX30102");
  if (mlxReady)      sensors.add("MLX90614ESF");
  sensors.add("DHT11");
  if (oledReady)     sensors.add("SSD1306");

  String body;
  serializeJson(doc, body);
  int code = http.POST(body);
  Serial.printf("[REG] POST %s -> HTTP %d\n", url.c_str(), code);
  http.end();
}

// ----------------------------------------------------------------------------
// MAX30102 Sample Processing (called continuously to drain FIFO at ~100 Hz)
// ----------------------------------------------------------------------------
void pollMax30102() {
  if (!max30102Ready) return;

  particleSensor.check();
  while (particleSensor.available()) {
    uint32_t red = particleSensor.getFIFORed();
    uint32_t ir  = particleSensor.getFIFOIR();
    particleSensor.nextSample();

    latestRedRaw = red;
    latestIrRaw  = ir;

    if (ir < IR_FINGER_THRESHOLD) {
      fingerDetected = false;
      beatAvg = 0;
      spo2Pct = NAN;
      perfusionIndexPct = 0.0f;
      redAcSqSum = 0.0;
      irAcSqSum = 0.0;
      spo2SampleCount = 0;
      continue;
    }

    fingerDetected = true;

    // 1. Heart-Rate Beat Detection (IR channel)
    if (checkForBeat((long)ir)) {
      long nowMs = millis();
      long delta = nowMs - lastBeatMs;
      lastBeatMs = nowMs;

      if (delta > 250 && delta < 2000) { // 30 to 240 BPM physical range
        beatsPerMinute = 60.0f / (delta / 1000.0f);
        if (beatsPerMinute >= 35.0f && beatsPerMinute <= 220.0f) {
          rates[rateSpot++] = (byte)beatsPerMinute;
          rateSpot %= RATE_BUF_SIZE;

          int sum = 0, cnt = 0;
          for (byte i = 0; i < RATE_BUF_SIZE; i++) {
            if (rates[i] > 0) { sum += rates[i]; cnt++; }
          }
          if (cnt > 0) beatAvg = sum / cnt;
        }
      }
    }

    // 2. Exponential DC Estimator + AC RMS for R-Ratio SpO2
    if (redDc == 0.0) redDc = (double)red;
    if (irDc  == 0.0) irDc  = (double)ir;
    const double alpha = 0.95;
    redDc = alpha * redDc + (1.0 - alpha) * (double)red;
    irDc  = alpha * irDc  + (1.0 - alpha) * (double)ir;

    double redAc = (double)red - redDc;
    double irAc  = (double)ir  - irDc;
    redAcSqSum += redAc * redAc;
    irAcSqSum  += irAc * irAc;
    spo2SampleCount++;

    // Update SpO2 every 100 samples (~1 second at 100 Hz)
    if (spo2SampleCount >= 100) {
      double redRms = sqrt(redAcSqSum / spo2SampleCount);
      double irRms  = sqrt(irAcSqSum / spo2SampleCount);

      if (irDc > 1.0 && redDc > 1.0 && irRms > 0.5) {
        double ratioR = (redRms / redDc) / (irRms / irDc);
        // Standard Maxim-style quadratic empirical calibration curve
        double estSpo2 = 104.0 - 17.0 * ratioR;
        if (estSpo2 > 100.0) estSpo2 = 100.0;
        if (estSpo2 >= 70.0 && estSpo2 <= 100.0) {
          spo2Pct = (float)estSpo2;
        }
        perfusionIndexPct = (float)((irRms * 2.828 / irDc) * 100.0);
      }
      redAcSqSum = 0.0;
      irAcSqSum  = 0.0;
      spo2SampleCount = 0;
    }
  }
}

// ----------------------------------------------------------------------------
// Read DHT11 & MLX90614 Non-Blockingly
// ----------------------------------------------------------------------------
void readAmbientAndIrSensors() {
  unsigned long now = millis();
  if (now - lastDhtMs >= DHT_INTERVAL_MS) {
    lastDhtMs = now;
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t) && !isnan(h) && t >= -10.0f && t <= 60.0f && h >= 5.0f && h <= 100.0f) {
      ambientTempC = t;
      ambientHumidityPct = h;
      dhtValid = true;
    } else {
      dhtValid = false;
    }
  }

  if (mlxReady) {
    double objT = mlx.readObjectTempC();
    double ambT = mlx.readAmbientTempC();
    if (!isnan(objT) && objT > 15.0 && objT < 50.0) {
      skinSurfaceTempC = (float)objT;
      mlxAmbientTempC  = (float)ambT;
      mlxValid = true;
    } else {
      mlxValid = false;
    }
  }
}

// ----------------------------------------------------------------------------
// Update 0.96" SSD1306 OLED Carousel (4 pages, non-blocking)
// ----------------------------------------------------------------------------
void updateOledDisplay() {
  if (!oledReady) return;
  unsigned long now = millis();
  if (now - lastOledPageMs >= OLED_PAGE_INTERVAL_MS) {
    lastOledPageMs = now;
    oledPage = (oledPage + 1) % 3;
  }
  if (now - lastOledMs < OLED_INTERVAL_MS) return;
  lastOledMs = now;

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setCursor(0, 0);
  display.print(F("HEALTH NODE "));
  display.println(WiFi.status() == WL_CONNECTED ? F("[WIFI OK]") : F("[OFFLINE]"));
  display.drawLine(0, 10, 127, 10, SSD1306_WHITE);

  if (oledPage == 0) {
    display.setCursor(0, 16);
    if (fingerDetected && beatAvg > 0) {
      display.setTextSize(2);
      display.printf("HR: %d\n", beatAvg);
      display.setTextSize(1);
      display.printf("SpO2: %.1f%%\n", isnan(spo2Pct) ? 0.0f : spo2Pct);
      display.printf("PI: %.2f%%  IR:%lu", perfusionIndexPct, (unsigned long)latestIrRaw);
    } else {
      display.setTextSize(1);
      display.println(F("MAX30102: Place finger"));
      display.println(F("gently on optical LED"));
      display.printf("IR Raw: %lu", (unsigned long)latestIrRaw);
    }
  } else if (oledPage == 1) {
    display.setCursor(0, 16);
    display.println(F("MLX90614 IR Surface"));
    display.setTextSize(2);
    if (mlxValid) display.printf("%.2f C\n", skinSurfaceTempC);
    else          display.println(F("--.- C"));
    display.setTextSize(1);
    display.println(F("(Skin surface, non-core)"));
  } else {
    display.setCursor(0, 16);
    display.println(F("DHT11 Ambient Env"));
    if (dhtValid) {
      display.printf("Room Temp: %.1f C\n", ambientTempC);
      display.printf("Humidity : %.1f %%\n", ambientHumidityPct);
    } else {
      display.println(F("DHT11 reading..."));
    }
    display.printf("Seq: %lu", seqCounter);
  }
  display.display();
}

// ----------------------------------------------------------------------------
// Transmit Structured JSON Payload to FastAPI Backend
// ----------------------------------------------------------------------------
void postTelemetryToBackend() {
  if (WiFi.status() != WL_CONNECTED) return;

  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["firmware_version"] = FIRMWARE_VERSION;
  doc["sequence_no"] = seqCounter++;
  doc["wifi_rssi_dbm"] = WiFi.RSSI();
  doc["finger_detected"] = fingerDetected;
  doc["is_simulated"] = false;

  if (dhtValid) {
    doc["ambient_temp_c"] = roundf(ambientTempC * 10.0f) / 10.0f;
    doc["ambient_humidity_pct"] = roundf(ambientHumidityPct * 10.0f) / 10.0f;
  } else {
    doc["ambient_temp_c"] = nullptr;
    doc["ambient_humidity_pct"] = nullptr;
  }

  if (mlxValid) {
    doc["skin_surface_temp_c"] = roundf(skinSurfaceTempC * 100.0f) / 100.0f;
    doc["mlx_ambient_temp_c"] = roundf(mlxAmbientTempC * 100.0f) / 100.0f;
  } else {
    doc["skin_surface_temp_c"] = nullptr;
    doc["mlx_ambient_temp_c"] = nullptr;
  }

  if (fingerDetected && beatAvg >= 30) {
    doc["heart_rate_bpm"] = (float)beatAvg;
    if (!isnan(spo2Pct)) doc["spo2_pct"] = roundf(spo2Pct * 10.0f) / 10.0f;
    else                 doc["spo2_pct"] = nullptr;
    doc["perfusion_index_pct"] = roundf(perfusionIndexPct * 100.0f) / 100.0f;
  } else {
    doc["heart_rate_bpm"] = nullptr;
    doc["spo2_pct"] = nullptr;
    doc["perfusion_index_pct"] = 0.0f;
  }

  doc["ir_raw"] = latestIrRaw;
  doc["red_raw"] = latestRedRaw;

  JsonObject status = doc["sensor_status"].to<JsonObject>();
  status["DHT11"]       = dhtValid ? "OK" : "UNAVAILABLE";
  status["MLX90614ESF"] = mlxReady ? (mlxValid ? "OK" : "READ_ERR") : "NOT_FOUND";
  status["MAX30102"]    = max30102Ready ? (fingerDetected ? "OK" : "NO_FINGER") : "NOT_FOUND";
  status["SSD1306"]     = oledReady ? "OK" : "NOT_FOUND";

  String payload;
  serializeJson(doc, payload);

  HTTPClient http;
  String url = String(BACKEND_BASE_URL) + String(TELEMETRY_ENDPOINT);
  http.begin(url);
  http.setTimeout(3500);
  http.addHeader("Content-Type", "application/json");
  if (strlen(IOT_DEVICE_TOKEN) > 0) {
    http.addHeader("Authorization", String("Bearer ") + IOT_DEVICE_TOKEN);
  }

  int code = http.POST(payload);
  if (code > 0) {
    Serial.printf("[HTTP] POST telemetry -> %d\n", code);
  } else {
    Serial.printf("[HTTP] POST failed: %s\n", http.errorToString(code).c_str());
  }
  http.end();
}

// ----------------------------------------------------------------------------
// Setup
// ----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println("\n[BOOT] ESP32 Health Monitoring Multimodal Node starting...");

  // Initialize shared I2C bus at 100 kHz for MLX90614 SMBus stability
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(100000);

  dht.begin();

  if (i2cDevicePresent(OLED_ADDR) && display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR)) {
    oledReady = true;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println(F("Health Monitor v1.0"));
    display.println(F("Probing sensors..."));
    display.display();
    Serial.println("[I2C] SSD1306 OLED ready at 0x3C");
  } else {
    Serial.println("[WARN] SSD1306 OLED not found at 0x3C (headless mode)");
  }

  if (i2cDevicePresent(0x5A) && mlx.begin(0x5A, &Wire)) {
    mlxReady = true;
    Serial.println("[I2C] MLX90614ESF ready at 0x5A");
  } else {
    Serial.println("[WARN] MLX90614ESF not detected at 0x5A");
  }

  if (i2cDevicePresent(0x57) && particleSensor.begin(Wire, I2C_SPEED_STANDARD)) {
    max30102Ready = true;
    // Balanced LED brightness (0x1F ~6.4mA) prevents 3.3V rail brownout on ESP32 DevKit
    particleSensor.setup(0x1F, 4, 2, 100, 411, 4096);
    particleSensor.setPulseAmplitudeRed(0x1F);
    particleSensor.setPulseAmplitudeIR(0x1F);
    particleSensor.setPulseAmplitudeGreen(0);
    Serial.println("[I2C] MAX30102 ready at 0x57 (100Hz, 4x avg)");
  } else {
    Serial.println("[WARN] MAX30102 not detected at 0x57");
  }

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long startWait = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - startWait < 8000) {
    delay(250);
    Serial.print(".");
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("[WIFI] Connected! IP: %s\n", WiFi.localIP().toString().c_str());
    registerDeviceWithBackend();
  } else {
    Serial.println("[WIFI] Initial connect timed out; continuing with non-blocking retry.");
  }
}

// ----------------------------------------------------------------------------
// Main Non-Blocking Acquisition Loop
// ----------------------------------------------------------------------------
void loop() {
  ensureWifiConnected();
  pollMax30102();
  readAmbientAndIrSensors();
  updateOledDisplay();

  unsigned long now = millis();
  if (now - lastTelemetryMs >= TELEMETRY_INTERVAL_MS) {
    lastTelemetryMs = now;
    postTelemetryToBackend();
  }
}
