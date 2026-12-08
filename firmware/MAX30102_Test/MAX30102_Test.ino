/*
 * ============================================================================
 * Deep Diagnostic & Live Test Sketch for MAX30102 (MH-ET LIVE) - ESP8266
 * ============================================================================
 * Recommended Wiring:
 *   MAX30102 VIN  --> NodeMCU 3V3 (or VIN 5V if 3.3V LDO drops out)
 *   MAX30102 GND  --> NodeMCU GND
 *   MAX30102 SDA  --> NodeMCU D3 (GPIO 0)  [also auto-scans D2/D1 & D6/D7]
 *   MAX30102 SCL  --> NodeMCU D4 (GPIO 2)
 *
 * Diagnostics included:
 *   1. Checks raw idle voltage state (HIGH/LOW) on SDA & SCL pins
 *   2. Scans ALL I2C addresses (0x01..0x7E) at slow 50 kHz (tolerant of weak
 *      1.8V/3.3V pull-ups on MH-ET LIVE boards)
 *   3. Tests D3/D4, D4/D3, D2/D1, D1/D2, D6/D7, D7/D6 automatically
 *   4. Turns on visible red LED + prints live IR, RED, Finger, BPM & SpO2
 * ============================================================================
 */

#include <Wire.h>
#include <MAX30105.h>
#include <heartRate.h>
#include <math.h>

MAX30105 sensor;
bool sensorReady = false;

// Heart rate & SpO2 state
const byte RATE_SIZE = 4;
byte rates[RATE_SIZE] = {0};
byte rateSpot = 0;
unsigned long lastBeat = 0;
float beatsPerMinute = 0.0f;
int beatAvg = 0;

double redDc = 0.0, irDc = 0.0;
double redAcSqSum = 0.0, irAcSqSum = 0.0;
uint16_t spo2Count = 0;
float spo2Pct = NAN;
unsigned long lastPrintMs = 0;

struct PinPair {
  uint8_t sda;
  uint8_t scl;
  const char* label;
};

const PinPair BUSES[] = {
  {D3, D4, "D3(SDA)/D4(SCL)"},
  {D4, D3, "D4(SDA)/D3(SCL)"},
  {D2, D1, "D2(SDA)/D1(SCL)"},
  {D1, D2, "D1(SDA)/D2(SCL)"},
  {D6, D7, "D6(SDA)/D7(SCL)"},
  {D7, D6, "D7(SDA)/D6(SCL)"}
};

bool tryInitMaxOnBus(uint8_t sda, uint8_t scl, const char* label) {
  // Check raw idle state with internal pull-ups
  pinMode(sda, INPUT_PULLUP);
  pinMode(scl, INPUT_PULLUP);
  delay(5);
  int sdaIdle = digitalRead(sda);
  int sclIdle = digitalRead(scl);

  // Use 50 kHz slow clock + generous stretch limit for weak MH-ET LIVE pull-ups
  Wire.begin(sda, scl);
  Wire.setClock(50000);
  Wire.setClockStretchLimit(40000);
  delay(20);

  // Full bus scan so we see ANY responding device (even non-0x57)
  bool found57 = false;
  byte anyCount = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      anyCount++;
      if (addr == 0x57) found57 = true;
      Serial.printf("  [%s] idle(SDA=%d,SCL=%d) -> FOUND I2C device at 0x%02X%s\n",
                    label, sdaIdle, sclIdle, addr,
                    addr == 0x57 ? " (MAX30102!)" : "");
    }
    yield();
  }

  if (!found57) {
    if (anyCount == 0) {
      Serial.printf("  [%s] idle(SDA=%d,SCL=%d) -> 0 devices\n", label, sdaIdle, sclIdle);
    }
    return false;
  }

  // Initialize MAX30102 via SparkFun library (keep 50 kHz clock)
  if (!sensor.begin(Wire, 50000)) {
    Serial.printf("  [%s] 0x57 ACKed, but sensor.begin() failed! PartID=0x%02X\n",
                  label, sensor.readPartID());
    return false;
  }

  Serial.printf("\n[OK] MAX30102 READY on %s!\n", label);
  Serial.printf("     Part ID: 0x%02X | Revision ID: 0x%02X\n",
                sensor.readPartID(), sensor.getRevisionID());

  // Visible red + IR LED brightness (0x2A ~8.4mA)
  sensor.setup(0x2A, 4, 2, 100, 411, 4096);
  sensor.setPulseAmplitudeRed(0x2A);
  sensor.setPulseAmplitudeIR(0x2A);
  sensor.setPulseAmplitudeGreen(0);
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\n=== MAX30102 Deep Diagnostic & Live Test (ESP8266 @ 50 kHz) ===");
  Serial.println("Note: idle(SDA=0 or SCL=0) means a wire is shorted to GND.");
  Serial.println("      idle(SDA=1,SCL=1) with 0 devices means chip is unpowered or pins unsoldered.\n");
}

void loop() {
  if (!sensorReady) {
    Serial.println("[SCAN] Probing all pin pairs at 50 kHz...");
    for (size_t i = 0; i < sizeof(BUSES) / sizeof(BUSES[0]); i++) {
      if (tryInitMaxOnBus(BUSES[i].sda, BUSES[i].scl, BUSES[i].label)) {
        sensorReady = true;
        Serial.println(">>> Red LED on MAX30102 should now be GLOWING!");
        Serial.println(">>> Place fingertip gently over the optical sensor...\n");
        return;
      }
      yield();
    }
    Serial.println("[RETRY] MAX30102 (0x57) not found yet. Retrying in 2s...\n");
    delay(2000);
    return;
  }

  sensor.check();
  while (sensor.available()) {
    uint32_t red = sensor.getFIFORed();
    uint32_t ir  = sensor.getFIFOIR();
    sensor.nextSample();

    bool finger = (ir >= 50000UL);
    if (finger) {
      if (checkForBeat((long)ir)) {
        unsigned long delta = millis() - lastBeat;
        lastBeat = millis();
        if (delta > 250 && delta < 2000) {
          beatsPerMinute = 60.0f / (delta / 1000.0f);
          if (beatsPerMinute >= 35.0f && beatsPerMinute <= 220.0f) {
            rates[rateSpot++] = (byte)beatsPerMinute;
            rateSpot %= RATE_SIZE;
            int sum = 0, cnt = 0;
            for (byte i = 0; i < RATE_SIZE; i++) {
              if (rates[i] > 0) { sum += rates[i]; cnt++; }
            }
            if (cnt > 0) beatAvg = sum / cnt;
          }
        }
      }

      // Empirical SpO2
      if (redDc == 0.0) redDc = (double)red;
      if (irDc  == 0.0) irDc  = (double)ir;
      redDc = 0.95 * redDc + 0.05 * (double)red;
      irDc  = 0.95 * irDc  + 0.05 * (double)ir;
      double rAc = (double)red - redDc;
      double iAc = (double)ir  - irDc;
      redAcSqSum += rAc * rAc;
      irAcSqSum  += iAc * iAc;
      spo2Count++;

      if (spo2Count >= 100) {
        double rRms = sqrt(redAcSqSum / spo2Count);
        double iRms = sqrt(irAcSqSum / spo2Count);
        if (irDc > 1.0 && redDc > 1.0 && iRms > 0.5) {
          double ratio = (rRms / redDc) / (iRms / irDc);
          double est = 104.0 - 17.0 * ratio;
          if (est > 100.0) est = 100.0;
          if (est >= 70.0 && est <= 100.0) spo2Pct = (float)est;
        }
        redAcSqSum = 0.0;
        irAcSqSum  = 0.0;
        spo2Count  = 0;
      }
    } else {
      beatAvg = 0;
      beatsPerMinute = 0.0f;
      spo2Pct = NAN;
      redAcSqSum = 0.0;
      irAcSqSum  = 0.0;
      spo2Count  = 0;
    }

    if (millis() - lastPrintMs >= 500UL) {
      lastPrintMs = millis();
      Serial.printf("IR=%lu  RED=%lu  Finger=%s  BPM=%d  SpO2=%s%%\n",
                    (unsigned long)ir, (unsigned long)red,
                    finger ? "YES" : "NO ",
                    beatAvg,
                    (!isnan(spo2Pct) && finger) ? String(spo2Pct, 1).c_str() : "--");
    }
    yield();
  }
  yield();
}
