// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
//
// Prints motion detected from Wi-Fi CSI. Set your network in arduino_secrets.h.

#include <WiFi.h>
#include <ESPectre.h>

#include "arduino_secrets.h"

ESPectre sensor;
bool started = false;
bool reportPending = true;

void setup() {
  Serial.begin(115200);

  // The sketch owns Wi-Fi. Sensing can start while the station connects.
  WiFi.mode(WIFI_STA);
  WiFi.begin(SECRET_SSID, SECRET_PASSWORD);

  // Both callbacks can fire in one loop. Print the final state once.
  sensor.onReady([](bool) { reportPending = true; });
  sensor.onMotion([](bool) { reportPending = true; });
  sensor.onFault([](const char *message) {
    Serial.printf("ESPectre fault: %s\n", message);
  });

  started = sensor.begin();
  if (!started) {
    Serial.println("Unable to start ESPectre");
  }
}

void reportStatus() {
  if (sensor.ready()) {
    if (reportPending) {
      Serial.printf("%s  score=%.3f  threshold=%.3f\n",
                    sensor.motion() ? "Motion" : "Idle", sensor.movement(), sensor.threshold());
    }
  } else {
    // Losing CSI can also trigger onMotion(false). Only a ready sensor can report Idle.
    static bool wasConnected = false;
    static bool wasCalibrating = false;
    const bool connected = WiFi.status() == WL_CONNECTED;
    const bool calibrating = sensor.runtime().snapshot().calibrating;
    if (reportPending || connected != wasConnected || calibrating != wasCalibrating) {
      Serial.println(!connected ? "Waiting for Wi-Fi" :
                     calibrating ? "Calibrating, keep the room quiet" : "Waiting for CSI");
      wasConnected = connected;
      wasCalibrating = calibrating;
    }
  }
  reportPending = false;
}

void loop() {
  if (started) {
    sensor.loop();
    reportStatus();
  }
  delay(10);
}
