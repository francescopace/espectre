// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#include "espectre_services_sdk.h"

#include <esp_log.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <nvs_flash.h>

#include <cinttypes>
#include <cstdio>

namespace {

constexpr const char *TAG = "espectre.diagnostics";

class DiagnosticsListener : public espectre::IRuntimeListener {
 public:
  void on_runtime_fault(const char *message) override { ESP_LOGE(TAG, "Runtime fault: %s", message); }
};

DiagnosticsListener listener;
espectre::StandaloneWifiService wifi;
espectre::RuntimeFrontendController runtime;
bool wifi_connected = false;

void suggest_traffic_check(const espectre::RuntimeConfig &config) {
  using espectre::TrafficGeneratorMode;
  if (config.traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST) {
    ESP_LOGI(TAG, "Check the external sender. The internal generator is off by design.");
  } else if (config.traffic_generator_mode == TrafficGeneratorMode::PING) {
    ESP_LOGI(TAG, "Check ping replies. Try DNS only if the target is a local resolver.");
    const auto raw = TrafficGeneratorMode::WIFI_RAW;
    if (espectre::runtime_traffic_generator_mode_supported(raw) &&
        espectre::runtime_capture_profile_supports_traffic(config.csi_capture_policy, raw)) {
      ESP_LOGI(TAG, "You can also try WIFI_RAW with the associated access point.");
    }
  } else if (config.traffic_generator_mode == TrafficGeneratorMode::WIFI_RAW) {
    ESP_LOGI(TAG, "Check the raw destination MAC and channel.");
  } else {
    ESP_LOGI(TAG, "Check that the configured resolver answers DNS queries on the selected transport.");
  }
}

void suggest_checks(const espectre::RuntimeConfig &config, const espectre::RuntimeSnapshot &snapshot,
                    const espectre::RuntimeDiagnosticsSample &sample,
                    const espectre::RuntimeDiagnosticsSnapshot::Csi &csi) {
  const bool external = config.traffic_generator_mode == espectre::TrafficGeneratorMode::EXTERNAL_HOST;
  const bool sparse = sample.csi_missing_slots_pps > 0 && csi.window_slots > 0 &&
                      csi.occupancy_slots < espectre::temporal_minimum_valid_slots(csi.window_slots);
  if (sample.csi_pending_frame_drop_pps > 0) {
    ESP_LOGW(TAG, "Queue drops: move blocking work out of the main loop and callbacks.");
  } else if (sample.csi_callback_pps > 0 && sample.csi_accepted_pps == 0) {
    ESP_LOGW(TAG, "No accepted CSI: check the traffic source, capture profile, and hardware errors.");
  } else if (sample.csi_accepted_pps > 0 && sample.csi_admitted_pps == 0) {
    ESP_LOGW(TAG, "Check packet timing and the excess, stale, and out-of-order counts.");
  } else if (!snapshot.ready_to_publish && (sample.csi_callback_pps == 0 || sparse) &&
             (external || sample.generator_pps > 0)) {
    // Zero generator sends can simply be the first sample after a reconnect.
    suggest_traffic_check(config);
  } else if (snapshot.calibrating) {
    ESP_LOGI(TAG, "Keep the room quiet while calibrating.");
  }
}

void report(bool connected, const espectre::RuntimeConfig &config, const espectre::RuntimeSnapshot &snapshot,
            const espectre::RuntimeDiagnosticsSample *sample, const espectre::RuntimeDiagnosticsSnapshot &totals) {
  if (!connected || !sample) {
    ESP_LOGI(TAG, "wifi=%s ready=no state=n/a score=n/a threshold=n/a", connected ? "up" : "down");
    ESP_LOGI(TAG, "%s", connected ? "Waiting for diagnostics."
                                  : "Waiting for Wi-Fi. Check ESPectre example in menuconfig.");
    return;
  }

  // The SDK marks missing link information with INT8_MIN for RSSI and zero for the channel.
  char rssi[6] = "n/a";
  char channel[4] = "n/a";
  if (sample->wifi_rssi_dbm != INT8_MIN) {
    std::snprintf(rssi, sizeof(rssi), "%d", static_cast<int>(sample->wifi_rssi_dbm));
  }
  if (sample->wifi_channel != 0) {
    std::snprintf(channel, sizeof(channel), "%u", static_cast<unsigned>(sample->wifi_channel));
  }
  const bool lightweight = config.detection_algorithm == espectre::DetectionAlgorithm::LIGHTWEIGHT;
  ESP_LOGI(TAG, "wifi=up ready=%s rssi_dbm=%s channel=%s calibration=%s",
           snapshot.ready_to_publish ? "yes" : "no", rssi, channel,
           lightweight ? espectre::calibration_result_name(snapshot.calibration_result) : "n/a");
  if (snapshot.calibrating) {
    ESP_LOGI(TAG, "packets=%" PRIu32 "/%u",
             snapshot.calibration_packets, static_cast<unsigned>(snapshot.calibration_target_packets));
  }
  if (snapshot.ready_to_publish) {
    ESP_LOGI(TAG, "state=%s score=%.3f threshold=%.3f",
             snapshot.motion_state == espectre::MotionState::MOTION ? "motion" : "idle",
             snapshot.movement_metric, snapshot.threshold);
  } else {
    ESP_LOGI(TAG, "state=n/a score=n/a threshold=n/a");
  }

  ESP_LOGI(TAG, "detector=%s spacing=%s on_hits=%u off_hits=%u",
           espectre::detection_algorithm_name(config.detection_algorithm),
           espectre::csi_sample_spacing_name(config.csi_sample_spacing),
           static_cast<unsigned>(config.motion_on_hits), static_cast<unsigned>(config.motion_off_hits));
  ESP_LOGI(TAG, "source=%s target_pps=%" PRIu32 " generator_pps=%.1f",
           espectre::traffic_generator_mode_name(config.traffic_generator_mode), config.csi_target_pps,
           sample->generator_pps);
  const auto &csi = totals.csi;
  char occupancy[8] = "n/a";
  if (csi.window_slots > 0) {
    std::snprintf(occupancy, sizeof(occupancy), "%.1f%%", 100.0f * sample->csi_occupancy_ratio);
  }
  ESP_LOGI(TAG, "callback_pps=%.1f accepted_pps=%.1f admitted_pps=%.1f occupancy=%s",
           sample->csi_callback_pps, sample->csi_accepted_pps, sample->csi_admitted_pps, occupancy);
  ESP_LOGI(TAG, "filtered_pps=%.1f hw_error_pps=%.1f provenance_rejected_total=%" PRIu64,
           sample->csi_filtered_pps, sample->csi_hw_error_pps, csi.provenance_rejected_total);
  ESP_LOGI(TAG, "missing_pps=%.1f excess_pps=%.1f stale_pps=%.1f out_of_order_pps=%.1f",
           sample->csi_missing_slots_pps, sample->csi_excess_pps, sample->csi_stale_pps,
           sample->csi_out_of_order_pps);
  char queue[22] = "n/a";
  if (csi.pending_frame_capacity > 0) {
    std::snprintf(queue, sizeof(queue), "%" PRIu32 "/%" PRIu32, csi.pending_frames, csi.pending_frame_capacity);
  }
  ESP_LOGI(TAG, "queue=%s drop_pps=%.1f drops_total=%" PRIu64,
           queue, sample->csi_pending_frame_drop_pps, csi.pending_frame_drops_total);
  suggest_checks(config, snapshot, *sample, csi);
}

}  // namespace

extern "C" void app_main() {
  ESP_LOGI(TAG, "ESPectre SDK %s", espectre::espectre_sdk_version());
  if (CONFIG_ESPECTRE_EXAMPLE_WIFI_SSID[0] == '\0') {
    ESP_LOGE(TAG, "Set the Wi-Fi credentials under ESPectre example in menuconfig");
    return;
  }
  // A diagnostic run must not erase the board's saved settings.
  const esp_err_t nvs_error = nvs_flash_init();
  if (nvs_error != ESP_OK) {
    ESP_LOGE(TAG, "NVS initialization failed: %s", esp_err_to_name(nvs_error));
    return;
  }

  // Read the detector, traffic source, spacing, and hit counts from ESPectre Sensing.
  const auto sensing = espectre::make_runtime_sensing_config_from_kconfig_with_hit_limit(
      espectre::RUNTIME_MOTION_HITS_EXTENDED_MAX);
  espectre::StandaloneWifiConfig config;
  config.ssid = CONFIG_ESPECTRE_EXAMPLE_WIFI_SSID;
  config.password = CONFIG_ESPECTRE_EXAMPLE_WIFI_PASSWORD;
  config.bssid = CONFIG_ESPECTRE_EXAMPLE_WIFI_BSSID;
  config.band_policy = sensing.wifi_band_policy;
  config.manage_csi_lifecycle = false;  // The sensing runtime owns CSI.
  ESP_ERROR_CHECK(wifi.setup(config, []() { wifi_connected = true; }, []() { wifi_connected = false; }));
  wifi.set_radio_work_ready_callback([]() { return runtime.traffic_allows_radio_work(); });
  if (!runtime.set_config(sensing) || !runtime.setup(&listener)) {
    ESP_LOGE(TAG, "Unable to initialize sensing");
    return;
  }
  const esp_err_t error = wifi.start();
  if (error != ESP_OK) {
    runtime.shutdown();
    ESP_LOGE(TAG, "Unable to start Wi-Fi: %s", esp_err_to_name(error));
    return;
  }

  // Keep servicing Wi-Fi and sensing between reports. Both callbacks run from wifi.loop().
  uint32_t last_report_ms = espectre::monotonic_now_ms();
  while (true) {
    wifi.loop();
    runtime.hold_pending_traffic_restart(wifi.has_deferred_radio_work());
    runtime.loop();
    const uint32_t now = espectre::monotonic_now_ms();
    if (now - last_report_ms >= 1000U) {
      last_report_ms = now;
      report(wifi_connected, runtime.effective_config(), runtime.snapshot(),
             runtime.diagnostics_sample(), runtime.diagnostics());
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}
