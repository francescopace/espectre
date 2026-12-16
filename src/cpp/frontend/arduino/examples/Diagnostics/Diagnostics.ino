// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
//
// Set your network in arduino_secrets.h and open Serial Monitor at 115200 baud.
// Follow traffic from the generator through CSI capture to the detector.

#include <WiFi.h>
#include <ESPectre.h>

#include "arduino_secrets.h"

ESPectre sensor;
bool started = false;
uint32_t lastReportMs = 0;

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.begin(SECRET_SSID, SECRET_PASSWORD);

  // Edit one setting at a time before begin(). The sketch keeps SDK defaults
  // unless you uncomment a line. No runtime changes are saved across reboots.
  // sensor.config().detection_algorithm = espectre::DetectionAlgorithm::HIGH_ACCURACY;
  // DNS needs a local resolver at the target IP (the gateway by default).
  // sensor.config().traffic_generator_mode = espectre::TrafficGeneratorMode::DNS;
  // sensor.config().csi_sample_spacing = espectre::TemporalCsiSpacing::DISTINCT;
  // sensor.config().motion_on_hits = 4;
  // sensor.config().motion_off_hits = 3;

  sensor.onFault([](const char *message) {
    Serial.printf("ESPectre fault: %s\n", message);
  });
  started = sensor.begin();
  if (!started) {
    Serial.println("Unable to start ESPectre");
  }
}

void suggestTrafficCheck(const espectre::RuntimeConfig &config) {
  using espectre::TrafficGeneratorMode;
  if (config.traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST) {
    Serial.println("Check the external sender. The internal generator is off by design.");
  } else if (config.traffic_generator_mode == TrafficGeneratorMode::PING) {
    Serial.println("Check ping replies. Try DNS only if the target is a local resolver.");
    const auto raw = TrafficGeneratorMode::WIFI_RAW;
    if (espectre::runtime_traffic_generator_mode_supported(raw) &&
        espectre::runtime_capture_profile_supports_traffic(config.csi_capture_policy, raw)) {
      Serial.println("You can also try WIFI_RAW with the associated access point.");
    }
  } else if (config.traffic_generator_mode == TrafficGeneratorMode::WIFI_RAW) {
    Serial.println("Check the raw destination MAC and channel.");
  } else {
    Serial.println("Check that the configured resolver answers DNS queries on the selected transport.");
  }
}

void suggestChecks(const espectre::RuntimeDiagnosticsSample &sample,
                   const espectre::RuntimeDiagnosticsSnapshot::Csi &csi) {
  const auto &runtime = sensor.runtime();
  const auto &config = runtime.effective_config();
  const bool external = config.traffic_generator_mode == espectre::TrafficGeneratorMode::EXTERNAL_HOST;
  const bool sparse = sample.csi_missing_slots_pps > 0 && csi.window_slots > 0 &&
                      csi.occupancy_slots < espectre::temporal_minimum_valid_slots(csi.window_slots);
  if (sample.csi_pending_frame_drop_pps > 0) {
    Serial.println("Queue drops: move blocking work out of loop() and callbacks.");
  } else if (sample.csi_callback_pps > 0 && sample.csi_accepted_pps == 0) {
    Serial.println("No accepted CSI: check the traffic source, capture profile, and hardware errors.");
  } else if (sample.csi_accepted_pps > 0 && sample.csi_admitted_pps == 0) {
    Serial.println("Check packet timing and the excess, stale, and out-of-order counts.");
  } else if (!sensor.ready() && (sample.csi_callback_pps == 0 || sparse) && (external || sample.generator_pps > 0)) {
    // Zero generator sends can simply be the first sample after a reconnect.
    suggestTrafficCheck(config);
  } else if (runtime.snapshot().calibrating) {
    Serial.println("Keep the room quiet while calibrating.");
  }
}

void reportStatus(bool connected) {
  const auto &runtime = sensor.runtime();
  const auto &snapshot = runtime.snapshot();
  const auto &config = runtime.effective_config();
  const auto *sample = runtime.diagnostics_sample();
  if (!connected || !sample) {
    Serial.printf("wifi=%s ready=no state=n/a score=n/a threshold=n/a\n", connected ? "up" : "down");
    Serial.println(connected ? "Waiting for diagnostics." : "Waiting for Wi-Fi. Check arduino_secrets.h.");
    return;
  }

  // Read cumulative counters once per report. Old drops do not imply current trouble.
  const auto counters = runtime.diagnostics();
  const auto &csi = counters.csi;

  // Unknown link values are INT8_MIN for RSSI and zero for the channel.
  Serial.printf("wifi=up ready=%s ", sensor.ready() ? "yes" : "no");
  if (sample->wifi_rssi_dbm == INT8_MIN) Serial.printf("rssi_dbm=n/a ");
  else Serial.printf("rssi_dbm=%d ", sample->wifi_rssi_dbm);
  if (sample->wifi_channel == 0) Serial.printf("channel=n/a ");
  else Serial.printf("channel=%u ", static_cast<unsigned>(sample->wifi_channel));

  // Only Lightweight calibrates. Its packet budget can grow during startup.
  const bool lightweight = config.detection_algorithm == espectre::DetectionAlgorithm::LIGHTWEIGHT;
  Serial.printf("calibration=%s ", lightweight ? espectre::calibration_result_name(snapshot.calibration_result) : "n/a");
  if (snapshot.calibrating) {
    Serial.printf("packets=%lu/%u ", static_cast<unsigned long>(snapshot.calibration_packets),
                  static_cast<unsigned>(snapshot.calibration_target_packets));
  }
  if (sensor.ready()) {
    Serial.printf("state=%s score=%.3f threshold=%.3f\n", sensor.motion() ? "motion" : "idle",
                  sensor.movement(), sensor.threshold());
  } else {
    Serial.println("state=n/a score=n/a threshold=n/a");
  }

  // Generator sends do not guarantee replies. Arduino has no station TX/RX counters.
  Serial.printf("detector=%s spacing=%s on_hits=%u off_hits=%u ",
                espectre::detection_algorithm_name(config.detection_algorithm),
                espectre::csi_sample_spacing_name(config.csi_sample_spacing),
                static_cast<unsigned>(config.motion_on_hits), static_cast<unsigned>(config.motion_off_hits));
  Serial.printf("source=%s target_pps=%lu generator_pps=%.1f\n",
                espectre::traffic_generator_mode_name(config.traffic_generator_mode),
                static_cast<unsigned long>(config.csi_target_pps), sample->generator_pps);
  Serial.printf("callback_pps=%.1f accepted_pps=%.1f admitted_pps=%.1f ",
                sample->csi_callback_pps, sample->csi_accepted_pps, sample->csi_admitted_pps);
  if (csi.window_slots == 0) Serial.println("occupancy=n/a");
  else Serial.printf("occupancy=%.1f%%\n", 100.0f * sample->csi_occupancy_ratio);

  Serial.printf("filtered_pps=%.1f hw_error_pps=%.1f provenance_rejected_total=%llu\n",
                sample->csi_filtered_pps, sample->csi_hw_error_pps,
                static_cast<unsigned long long>(csi.provenance_rejected_total));
  Serial.printf("missing_pps=%.1f excess_pps=%.1f stale_pps=%.1f out_of_order_pps=%.1f\n",
                sample->csi_missing_slots_pps, sample->csi_excess_pps, sample->csi_stale_pps,
                sample->csi_out_of_order_pps);
  if (csi.pending_frame_capacity == 0) Serial.printf("queue=n/a ");
  else Serial.printf("queue=%lu/%lu ", static_cast<unsigned long>(csi.pending_frames),
                     static_cast<unsigned long>(csi.pending_frame_capacity));
  Serial.printf("drop_pps=%.1f drops_total=%llu\n",
                sample->csi_pending_frame_drop_pps, static_cast<unsigned long long>(csi.pending_frame_drops_total));
  suggestChecks(*sample, csi);
}

void loop() {
  if (started) {
    sensor.loop();
    const uint32_t now = millis();
    if (now - lastReportMs >= 1000) {
      lastReportMs = now;
      reportStatus(WiFi.status() == WL_CONNECTED);
    }
  }
  delay(10);
}
