/*
 * Multi-Bus I2C Scanner for ESP8266 NodeMCU (Dedicated Pins per Module @ 100 kHz)
 *   Bus 1 (GY-906)   : SDA = D2 (GPIO 4),  SCL = D1 (GPIO 5)  -> Expect 0x5A
 *   Bus 2 (LCD 16x2) : SDA = D6 (GPIO 12), SCL = D7 (GPIO 13) -> Expect 0x27 or 0x3F
 *   Bus 3 (MAX30102) : SDA = D3 (GPIO 0),  SCL = D4 (GPIO 2)  -> Expect 0x57
 */

#include <Wire.h>

void scanBus(const char* name, uint8_t sda, uint8_t scl) {
  Wire.begin(sda, scl);
  Wire.setClock(100000);
#ifdef ESP8266
  Wire.setClockStretchLimit(15000);
#endif
  delay(20);

  Serial.printf("Scanning %s...\n", name);
  byte count = 0;
  for (byte addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  -> Found 0x%02X", addr);
      if (addr == 0x27 || addr == 0x3F) Serial.print(" (LCD 16x2 HW-61)");
      else if (addr == 0x57)            Serial.print(" (MAX30102)");
      else if (addr == 0x5A)            Serial.print(" (GY-906 / MLX90614)");
      Serial.println();
      count++;
    }
    yield();
  }
  if (count == 0) {
    Serial.println("  -> No devices found on this bus.");
  }
}

void setup() {
  Serial.begin(115200);
  delay(250);
  Serial.println("\n=== ESP8266 Dedicated-Pin Multi-Bus I2C Scanner ===");
}

void loop() {
  scanBus("GY-906 Bus   (SDA=D2, SCL=D1)", D2, D1);
  scanBus("LCD 16x2 Bus (SDA=D6, SCL=D7)", D6, D7);
  scanBus("MAX30102 Bus (SDA=D3, SCL=D4)", D3, D4);
  Serial.println("---------------------------------------------------\n");
  delay(3000);
}
