/*
 * ESPectre - Runtime Frontend Controller Tests
 *
 * Covers the lightweight controller that wraps EspIdfRuntime for the host-side
 * frontend tests.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include "frontend_runtime_shim.h"
#include "esp_idf_runtime.h"
#include "runtime_config_utils.h"
#include "runtime_frontend_controller.h"
#include "runtime_guest_access.h"
#include "runtime_performance_diagnostics.h"
#include "frontend_bootstrap_helpers.h"
#include "device_config_store.h"
#include "nvs.h"
#include "espectre_log.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "runtime_detector_store.h"
#include "runtime_motion_hits_store.h"
#include "runtime_traffic_mode_store.h"
#include "wifi_lifecycle.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>

using namespace espectre;

namespace {

class DummyRuntimeListener : public IRuntimeListener {
 public:
  void on_sensing_readiness_changed(const RuntimeSnapshot &snapshot) override {
    readiness_count++;
    last_ready = snapshot.ready_to_publish;
    if (controller != nullptr) {
      TEST_ASSERT_EQUAL(last_ready, controller->snapshot().ready_to_publish);
      if (shutdown_on_readiness) controller->shutdown();
    }
  }

  void on_threshold_changed(const RuntimeSnapshot &snapshot) override {
    threshold_count++;
    last_threshold = snapshot.threshold;
    if (controller != nullptr) {
      cached_threshold_during_callback = controller->snapshot().threshold;
      configured_threshold_during_callback = controller->config().threshold;
      if (shutdown_on_threshold) {
        controller->shutdown();
      }
    }
  }

  void on_live_telemetry(const RuntimeSnapshot &snapshot) override {
    telemetry_count++;
    last_movement = snapshot.movement_metric;
    last_threshold = snapshot.threshold;
    last_telemetry_ready = snapshot.ready_to_publish;
  }

  void on_runtime_fault(const char *message) override {
    fault_count++;
    last_fault = message != nullptr ? message : "";
  }

  int fault_count{0};
  int readiness_count{0};
  bool last_ready{false};
  bool shutdown_on_readiness{false};
  int threshold_count{0};
  int telemetry_count{0};
  float last_threshold{0.0f};
  float last_movement{0.0f};
  bool last_telemetry_ready{false};
  float cached_threshold_during_callback{0.0f};
  float configured_threshold_during_callback{0.0f};
  RuntimeFrontendController *controller{nullptr};
  bool shutdown_on_threshold{false};
  std::string last_fault;
};

}  // namespace

void setUp(void) {
  frontend_runtime_shim::reset();
  nvs_mock_reset();
  esp_event_mock_reset();
  esp_netif_mock_reset();
  esp_wifi_mock_reset();
}

void tearDown(void) {
  clear_log_sink();
  esp_timer_mock::step_us = 1000;
}

void test_controller_notifies_readiness_edges_once_and_defers_callback_shutdown(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  listener.controller = &controller;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  TEST_ASSERT_EQUAL(0, listener.readiness_count);

  for (bool ready : {true, false, true}) {
    // A snapshot-bearing callback can update the cache before loop returns.
    frontend_runtime_shim::state.snapshot.ready_to_publish = ready;
    frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
    const int previous = listener.readiness_count;
    controller.loop();
    TEST_ASSERT_EQUAL(previous + 1, listener.readiness_count);
    TEST_ASSERT_EQUAL(ready, listener.last_ready);
    controller.loop();
    TEST_ASSERT_EQUAL(previous + 1, listener.readiness_count);
  }

  listener.shutdown_on_readiness = true;
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
  TEST_ASSERT_FALSE(controller.is_setup_complete());

  // Shutting down a ready runtime closes the availability edge exactly once.
  listener.shutdown_on_readiness = false;
  frontend_runtime_shim::state.snapshot.ready_to_publish = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  const int before_shutdown = listener.readiness_count;
  controller.shutdown();
  TEST_ASSERT_EQUAL(before_shutdown + 1, listener.readiness_count);
  TEST_ASSERT_FALSE(listener.last_ready);
  controller.shutdown();
  TEST_ASSERT_EQUAL(before_shutdown + 1, listener.readiness_count);

  // Scope exit may run while the listener is being destroyed, so it stays silent.
  frontend_runtime_shim::state.shutdown_called = false;
  {
    RuntimeFrontendController scoped;
    TEST_ASSERT_TRUE(scoped.setup(&listener));
  }
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
  TEST_ASSERT_EQUAL(before_shutdown + 1, listener.readiness_count);
}

void test_frontend_bootstrap_loads_defaults_and_preserves_runtime_identity(void) {
  FrontendDeviceConfigDefaults defaults;
  defaults.runtime_device_id = 0x1234U;
  defaults.device_label = "Default device";
  defaults.mqtt_scheme = "mqtt";
  defaults.mqtt_host = "broker.local";
  defaults.mqtt_port = 1883U;
  defaults.mqtt_username = "user";
  defaults.mqtt_password = "test-password";
  defaults.topic_prefix = "test/devices";
  auto config = load_frontend_device_config(defaults, "test", "loaded", nullptr);
  TEST_ASSERT_TRUE(defaults.runtime_device_id == config.device_id);
  TEST_ASSERT_EQUAL_STRING(defaults.device_label, config.device_label.c_str());
  TEST_ASSERT_EQUAL_STRING(defaults.mqtt_host, config.mqtt_host.c_str());
  TEST_ASSERT_EQUAL_STRING(defaults.topic_prefix, config.topic_prefix.c_str());
  config.device_label = "Stored device";
  config.device_id = 0x5678U;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_device_config(config));
  const auto loaded = load_frontend_device_config(defaults, "test", "loaded", "load failed");
  TEST_ASSERT_EQUAL_STRING("Stored device", loaded.device_label.c_str());
  TEST_ASSERT_EQUAL_STRING("test-password", loaded.mqtt_password.c_str());
  TEST_ASSERT_TRUE(defaults.runtime_device_id == loaded.device_id);

  nvs_mock_set_open_result(ESP_FAIL);
  const auto fallback = load_frontend_device_config(defaults, "test", nullptr, nullptr);
  TEST_ASSERT_EQUAL_STRING(defaults.device_label, fallback.device_label.c_str());
  TEST_ASSERT_TRUE(defaults.runtime_device_id == fallback.device_id);
}

void test_frontend_bootstrap_accepts_optional_defaults_and_validates_wifi_options(void) {
  FrontendDeviceConfigDefaults defaults;
  defaults.device_label = defaults.mqtt_scheme = defaults.mqtt_host = nullptr;
  defaults.mqtt_username = defaults.mqtt_password = defaults.topic_prefix = nullptr;
  const auto config = load_frontend_device_config(defaults, "test", nullptr, nullptr);
  TEST_ASSERT_TRUE(derive_runtime_device_id() == config.device_id);
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_DEFAULT_DEVICE_LABEL, config.device_label.c_str());
  TEST_ASSERT_TRUE(config.mqtt_host.empty());
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_TOPIC_PREFIX, config.topic_prefix.c_str());

  StandaloneWifiService wifi;
  WifiProvisioningService provisioning(&wifi);
  FrontendWifiStationOptions options;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, setup_frontend_wifi_station(nullptr, &wifi, options, "test", nullptr));
  options.start_manager = true;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, setup_frontend_wifi_station(&provisioning, nullptr, options, "test", nullptr));
  options.configured_channel = 255;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, setup_frontend_wifi_station(&provisioning, &wifi, options, "test", nullptr));
  options.configured_channel = 0;
  options.band_policy = static_cast<WifiBandPolicy>(255);
  TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, setup_frontend_wifi_station(&provisioning, &wifi, options, "test", nullptr));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
}

void test_frontend_bootstrap_sets_up_wifi_and_propagates_start_failure(void) {
  StandaloneWifiService wifi;
  WifiProvisioningService provisioning(&wifi);
  FrontendWifiStationOptions options;
  options.ssid = "TestSSID";
  options.password = "test-password";
  options.configured_channel = 6;
  options.start_manager = true;
  g_esp_wifi_mock.start_result_count = 1;
  g_esp_wifi_mock.start_results[0] = ESP_FAIL;
  TEST_ASSERT_EQUAL(ESP_FAIL, setup_frontend_wifi_station(&provisioning, &wifi, options, "test", nullptr));
  TEST_ASSERT_EQUAL_STRING(options.ssid, provisioning.config().ssid.c_str());
  TEST_ASSERT_EQUAL_UINT8(6, provisioning.config().channel);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);
  wifi.shutdown();
}

void test_runtime_frontend_controller_preserves_pre_setup_config_and_snapshot(void) {
  RuntimeFrontendController controller;
  RuntimeConfig config;
  config.threshold = 0.85f;

  controller.set_config(config);

  TEST_ASSERT_EQUAL_FLOAT(0.85f, controller.config().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.85f, controller.snapshot().threshold);

  frontend_runtime_shim::state.snapshot.threshold = 0.7f;
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  RuntimeConfig updated = controller.config();
  updated.threshold = 0.5f;
  controller.set_config(updated);
  TEST_ASSERT_EQUAL_FLOAT(0.85f, controller.config().threshold);
}

void test_runtime_frontend_controller_validates_a_combined_control_update(void) {
  RuntimeFrontendController controller;
  RuntimeConfig config;
  config.csi_capture_policy = CsiCapturePolicy::HT_VHT;
  controller.set_config(config);
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  RuntimeControlUpdate update;
  update.has_threshold = true;
  update.threshold = 0.4f;
  update.has_motion_hits = true;
  update.motion_on_hits = 3U;
  update.motion_off_hits = 3U;
  std::string message;
  TEST_ASSERT_TRUE(controller.validate_control_update(update, &message));

  update.has_traffic_generator_mode = true;
  update.traffic_generator_mode = TrafficGeneratorMode::WIFI_RAW;
  TEST_ASSERT_FALSE(controller.validate_control_update(update, &message));
  TEST_ASSERT_EQUAL_STRING(
      runtime_config_error_message(RuntimeConfigError::CSI_CAPTURE_PROFILE_TRAFFIC), message.c_str());

  RuntimeControlUpdate detector;
  detector.has_detection_algorithm = true;
  detector.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  TEST_ASSERT_FALSE(controller.validate_control_update(detector, &message));
}

void test_runtime_frontend_controller_preflight_rejects_the_station_raw_destination(void) {
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  const uint8_t station[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
  std::memcpy(g_esp_wifi_mock.mac, station, sizeof(station));
  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.setup(nullptr));

  RuntimeControlUpdate update;
  update.has_threshold = true;
  update.threshold = 0.4f;
  update.has_traffic_generator_target_mac = true;
  update.traffic_generator_target_mac = "02:11:22:33:44:55";
  std::string message;
  TEST_ASSERT_FALSE(controller.validate_control_update(update, &message));
  TEST_ASSERT_EQUAL_STRING("raw destination cannot be this device's MAC", message.c_str());

  update.traffic_generator_target_mac = "10:b4:1d:e8:ec:00";
  TEST_ASSERT_TRUE(controller.validate_control_update(update, &message));
  TEST_ASSERT_TRUE(controller.set_traffic_generator_target_mac("10:B4:1D:E8:EC:00"));
  TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", controller.config().traffic_generator_target_mac.c_str());
}

void test_runtime_frontend_controller_stages_and_gates_csi_sample_spacing(void) {
  RuntimeFrontendController staged;
  TEST_ASSERT_TRUE(staged.config().csi_sample_spacing == TemporalCsiSpacing::HALF_SLOT);
  TEST_ASSERT_TRUE(staged.set_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
  TEST_ASSERT_TRUE(staged.config().csi_sample_spacing == TemporalCsiSpacing::DISTINCT);
  TEST_ASSERT_FALSE(staged.set_csi_sample_spacing(static_cast<TemporalCsiSpacing>(0x7f)));

  RuntimeControlUpdate update;
  update.has_csi_sample_spacing = true;
  update.csi_sample_spacing = TemporalCsiSpacing::DISTINCT;
  std::string message;
  RuntimeFrontendController unsupported;
  TEST_ASSERT_TRUE(unsupported.setup(nullptr));
  TEST_ASSERT_FALSE(unsupported.validate_control_update(update, &message));
  TEST_ASSERT_FALSE(unsupported.set_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
  TEST_ASSERT_TRUE(unsupported.config().csi_sample_spacing == TemporalCsiSpacing::HALF_SLOT);
  unsupported.shutdown();

  frontend_runtime_shim::state.capabilities.supports_csi_sample_spacing = true;
  frontend_runtime_shim::state.snapshot.presence_enabled = true;
  frontend_runtime_shim::state.snapshot.presence_known = true;
  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  TEST_ASSERT_TRUE(controller.snapshot().presence_known);
  TEST_ASSERT_TRUE(controller.validate_control_update(update, &message));
  TEST_ASSERT_TRUE(controller.set_csi_sample_spacing(TemporalCsiSpacing::HALF_SLOT));
  TEST_ASSERT_TRUE(controller.snapshot().presence_known);
  TEST_ASSERT_TRUE(controller.set_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
  TEST_ASSERT_FALSE(controller.snapshot().presence_known);
  TEST_ASSERT_TRUE(controller.config().csi_sample_spacing == TemporalCsiSpacing::DISTINCT);
}

void test_runtime_frontend_controller_rejects_default_threshold_in_control_updates(void) {
  for (const bool set_up : {false, true}) {
    RuntimeFrontendController controller;
    RuntimeConfig config;
    config.runtime_detector_selection_enabled = true;
    TEST_ASSERT_TRUE(controller.set_config(config));
    if (set_up) TEST_ASSERT_TRUE(controller.setup(nullptr));

    RuntimeControlUpdate update;
    update.has_detection_algorithm = true;
    update.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
    TEST_ASSERT_TRUE(controller.validate_control_update(update));

    update.has_threshold = true;
    update.threshold = RUNTIME_THRESHOLD_DETECTOR_DEFAULT;
    std::string message;
    TEST_ASSERT_FALSE(controller.validate_control_update(update, &message));
    TEST_ASSERT_EQUAL_STRING(
        runtime_config_error_message(RuntimeConfigError::SEGMENTATION_THRESHOLD), message.c_str());
    TEST_ASSERT_TRUE(controller.config().detection_algorithm == config.detection_algorithm);
    TEST_ASSERT_FALSE(controller.set_threshold(update.threshold));

    update.threshold = runtime_default_threshold(update.detection_algorithm);
    TEST_ASSERT_TRUE(controller.validate_control_update(update));
  }
}

void test_runtime_frontend_controller_rejects_invalid_config_before_backend_setup(void) {
  RuntimeFrontendController controller;
  RuntimeConfig config;
  config.evaluation_interval_ms = 0U;
  controller.set_config(config);
  DummyRuntimeListener listener;

  TEST_ASSERT_FALSE(controller.setup(&listener));
  TEST_ASSERT_FALSE(controller.is_setup_complete());
  TEST_ASSERT_NULL(frontend_runtime_shim::state.last_instance);
  TEST_ASSERT_EQUAL(1, listener.fault_count);
  TEST_ASSERT_EQUAL_STRING("invalid evaluation interval", listener.last_fault.c_str());
}

void test_runtime_frontend_controller_reports_the_detector_subcarriers_before_and_after_setup(void) {
  RuntimeFrontendController controller;
  const SelectedSubcarriers expected = make_default_subcarriers();
  TEST_ASSERT_EQUAL_UINT8_ARRAY(expected.data(), controller.subcarriers().data(), expected.size());

  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_EQUAL_UINT8_ARRAY(expected.data(), controller.subcarriers().data(), expected.size());
  controller.shutdown();
}

void test_runtime_frontend_controller_keeps_staged_mutations_out_of_live_validation(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_runtime_threshold_updates = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  controller.config().wifi_band_policy = static_cast<WifiBandPolicy>(0x7f);
  TEST_ASSERT_TRUE(controller.set_threshold(0.55f));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL_FLOAT(0.55f, controller.snapshot().threshold);

  controller.shutdown();
  TEST_ASSERT_FALSE(controller.setup(&listener));
  TEST_ASSERT_EQUAL(1, listener.fault_count);
}

void test_runtime_frontend_controller_preserves_staged_fields_across_live_callbacks(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  controller.config().detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  controller.config().threshold = 0.77f;

  RuntimeSnapshot current = controller.snapshot();
  current.detector_name = detection_algorithm_name(DetectionAlgorithm::LIGHTWEIGHT);
  current.threshold = 0.61f;
  frontend_runtime_shim::state.last_listener->on_detector_changed(current);
  frontend_runtime_shim::state.last_listener->on_threshold_changed(current);
  frontend_runtime_shim::state.last_listener->on_calibration_finished(current, true);
  frontend_runtime_shim::state.last_listener->on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(0.4f, 0.62f));

  TEST_ASSERT_TRUE(controller.config().detection_algorithm ==
                   DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(0.77f, controller.config().threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.62f, controller.snapshot().threshold);

  controller.shutdown();
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.config().detection_algorithm ==
                   DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(0.77f, controller.config().threshold);
}

void test_runtime_frontend_controller_preserves_staged_fields_across_live_setters(void) {
  RuntimeFrontendController controller;
  RuntimeConfig initial;
  initial.runtime_detector_selection_enabled = true;
  controller.set_config(initial);
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  controller.config().detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  controller.config().threshold = 0.77f;
  controller.config().motion_on_hits = 8U;
  controller.config().motion_off_hits = 6U;
  controller.config().traffic_generator_mode = TrafficGeneratorMode::DNS_TCP;

  TEST_ASSERT_TRUE(controller.set_threshold(0.55f));
  TEST_ASSERT_TRUE(controller.set_motion_hits(5U, 2U));
  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_TRUE(controller.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));

  TEST_ASSERT_TRUE(controller.config().detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(0.77f, controller.config().threshold);
  TEST_ASSERT_EQUAL_UINT8(8U, controller.config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(6U, controller.config().motion_off_hits);
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);

  controller.shutdown();
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.config().detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(0.77f, controller.config().threshold);
  TEST_ASSERT_EQUAL_UINT8(8U, controller.config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(6U, controller.config().motion_off_hits);
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);
}

void test_runtime_frontend_controller_setup_propagates_state_and_handles_failure(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.snapshot.threshold = 3.0f;
  frontend_runtime_shim::state.capabilities.supports_manual_recalibration = false;

  controller.set_services_armed(false);
  controller.set_live_telemetry_enabled(false);

  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.is_setup_complete());
  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_listener != &listener);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
  TEST_ASSERT_EQUAL_FLOAT(3.0f, controller.snapshot().threshold);
  TEST_ASSERT_FALSE(controller.capabilities().supports_manual_recalibration);

  TEST_ASSERT_TRUE(controller.setup(&listener));

  RuntimeFrontendController failing;
  frontend_runtime_shim::reset();
  frontend_runtime_shim::state.setup_result = false;
  TEST_ASSERT_FALSE(failing.setup(&listener));
  TEST_ASSERT_FALSE(failing.is_setup_complete());
}

void test_runtime_frontend_controller_adopts_backend_effective_config(void) {
  RuntimeFrontendController controller;
  RuntimeConfig staged;
  staged.traffic_generator_mode = TrafficGeneratorMode::PING;
  controller.set_config(staged);

  frontend_runtime_shim::state.override_config_on_setup = true;
  frontend_runtime_shim::state.setup_config = staged;
  frontend_runtime_shim::state.setup_config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  frontend_runtime_shim::state.setup_config.motion_on_hits = 8U;
  frontend_runtime_shim::state.setup_config.motion_off_hits = 6U;

  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_EQUAL_UINT8(8U, controller.config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(6U, controller.config().motion_off_hits);
}

void test_runtime_frontend_controller_loop_shutdown_and_runtime_toggles_forward(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;

  controller.loop();
  controller.set_services_armed(false);
  controller.set_live_telemetry_enabled(false);

  TEST_ASSERT_TRUE(controller.setup(&listener));
  controller.loop();
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);

  controller.set_services_armed(true);
  controller.set_live_telemetry_enabled(true);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);

  controller.shutdown();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
  TEST_ASSERT_FALSE(controller.is_setup_complete());
}

void test_runtime_frontend_controller_reads_diagnostics_from_backend(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  frontend_runtime_shim::state.diagnostics.link.channel = 10U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 123U;
  const RuntimeDiagnosticsSnapshot diagnostics = controller.diagnostics();

  TEST_ASSERT_EQUAL(10U, diagnostics.link.channel);
  TEST_ASSERT_EQUAL(123U, diagnostics.csi.callbacks_total);
}

void test_runtime_frontend_controller_exposes_runtime_owned_diagnostics_sample(void) {
  RuntimeFrontendController controller;
  TEST_ASSERT_NULL(controller.diagnostics_sample());

  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  frontend_runtime_shim::state.diagnostics_sample.csi_admitted_pps = 84.0f;

  const RuntimeDiagnosticsSample *sample = controller.diagnostics_sample();
  TEST_ASSERT_NOT_NULL(sample);
  TEST_ASSERT_TRUE(sample == &frontend_runtime_shim::state.diagnostics_sample);
  TEST_ASSERT_EQUAL_FLOAT(84.0f, sample->csi_admitted_pps);
}

void test_runtime_frontend_controller_threshold_runtime_updates_config_and_snapshot(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;

  TEST_ASSERT_FALSE(controller.set_threshold(-0.5f));
  TEST_ASSERT_TRUE(controller.set_threshold(0.75f));
  TEST_ASSERT_EQUAL_FLOAT(0.75f, controller.snapshot().threshold);

  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.set_threshold(0.5f));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL_FLOAT(0.5f, frontend_runtime_shim::state.last_threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.5f, controller.snapshot().threshold);
}

void test_runtime_frontend_controller_threshold_requires_capability(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_runtime_threshold_updates = false;

  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_FALSE(controller.set_threshold(0.5f));
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL_FLOAT(RUNTIME_THRESHOLD_DEFAULT,
                          controller.config().threshold);
}

void test_runtime_frontend_controller_motion_hits_runtime_updates_config(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;

  TEST_ASSERT_FALSE(controller.set_motion_hits(0U, 3U));
  TEST_ASSERT_TRUE(controller.set_motion_hits(20U, 20U));
  TEST_ASSERT_FALSE(controller.set_motion_hits(21U, 3U));
  TEST_ASSERT_FALSE(controller.set_motion_hits(4U, 21U));
  TEST_ASSERT_EQUAL_UINT8(20U, controller.config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(20U, controller.config().motion_off_hits);
  TEST_ASSERT_TRUE(controller.set_motion_hits(6U, 4U));
  TEST_ASSERT_EQUAL_UINT8(6U, controller.config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(4U, controller.config().motion_off_hits);

  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.set_motion_hits(5U, 2U));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(5U, frontend_runtime_shim::state.last_motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(2U, frontend_runtime_shim::state.last_motion_off_hits);
}

void test_runtime_frontend_controller_uses_the_active_motion_hits_limit(void) {
  RuntimeFrontendController controller;
  RuntimeControlUpdate update;
  update.has_motion_hits = true;
  update.motion_on_hits = 21U;
  update.motion_off_hits = 255U;

  // An existing setup error must not mask an invalid control update.
  controller.config().motion_hits_max = 0U;
  TEST_ASSERT_FALSE(controller.validate_control_update(update));
  TEST_ASSERT_FALSE(controller.set_motion_hits(1U, 1U));
  TEST_ASSERT_FALSE(controller.setup(nullptr));

  controller.config().motion_hits_max = RUNTIME_MOTION_HITS_MAX;
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  controller.config().motion_hits_max = RUNTIME_MOTION_HITS_EXTENDED_MAX;
  std::string message;
  TEST_ASSERT_FALSE(controller.validate_control_update(update, &message));
  TEST_ASSERT_EQUAL_STRING(runtime_config_error_message(RuntimeConfigError::MOTION_HITS), message.c_str());
  TEST_ASSERT_FALSE(controller.set_motion_hits(21U, 255U));
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_motion_hits_calls);
  controller.shutdown();

  TEST_ASSERT_TRUE(controller.validate_control_update(update));
  TEST_ASSERT_TRUE(controller.set_motion_hits(21U, 255U));
  TEST_ASSERT_TRUE(controller.set_motion_hits(6U, 4U));
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  controller.config().motion_hits_max = RUNTIME_MOTION_HITS_MAX;
  TEST_ASSERT_TRUE(controller.validate_control_update(update));
  TEST_ASSERT_TRUE(controller.set_motion_hits(21U, 255U));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(21U, controller.effective_config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(255U, controller.effective_config().motion_off_hits);
  controller.shutdown();

  TEST_ASSERT_TRUE(controller.setup(nullptr));
  TEST_ASSERT_EQUAL_UINT8(6U, controller.effective_config().motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(4U, controller.effective_config().motion_off_hits);
  TEST_ASSERT_FALSE(controller.validate_control_update(update));
}

void test_runtime_frontend_controller_traffic_runtime_updates_config(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;

  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::DNS_TCP));
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);

  TEST_ASSERT_FALSE(controller.set_traffic_generator_mode(static_cast<TrafficGeneratorMode>(0x7f)));

  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL_HOST));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);

  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::PING));
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::PING);
}

void test_runtime_frontend_controller_rejects_incompatible_capture_profile_source(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  controller.config().csi_capture_policy = CsiCapturePolicy::HT_VHT;
  TEST_ASSERT_FALSE(controller.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
  TEST_ASSERT_TRUE(controller.config().traffic_generator_mode == TrafficGeneratorMode::PING);
  TEST_ASSERT_TRUE(controller.setup(&listener));
  // A staged build configuration must not override the running profile's constraint.
  controller.config().csi_capture_policy = CsiCapturePolicy::LLTF;
  TEST_ASSERT_FALSE(controller.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
}

void test_runtime_frontend_controller_recalibration_requires_capability_and_runtime(void) {
  RuntimeFrontendController controller;

  TEST_ASSERT_FALSE(controller.trigger_recalibration());

  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_manual_recalibration = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_FALSE(controller.is_calibrating());

  frontend_runtime_shim::state.calibrating = true;
  TEST_ASSERT_TRUE(controller.is_calibrating());
  TEST_ASSERT_TRUE(controller.trigger_recalibration());
  TEST_ASSERT_TRUE(controller.snapshot().calibrating);
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.trigger_recalibration_calls);

  controller.shutdown();
  TEST_ASSERT_FALSE(controller.is_calibrating());
}

void test_controller_keeps_a_new_cycle_visible_during_the_previous_completion(void) {
  class RetryListener : public IRuntimeListener {
   public:
    RuntimeFrontendController controller;
    bool finished{false};
    void on_threshold_changed(const RuntimeSnapshot &completed) override {
      auto &backend = frontend_runtime_shim::state;
      backend.snapshot = completed;
      backend.snapshot.calibration_id++;
      backend.snapshot.calibration_reason = CalibrationReason::MANUAL;
      backend.snapshot.calibration_result = CalibrationResult::RUNNING;
      backend.apply_snapshot_on_next_loop = true;
      backend.last_instance->loop();
      TEST_ASSERT_TRUE(controller.trigger_recalibration());
    }
    void on_calibration_finished(const RuntimeSnapshot &completed, bool success) override {
      finished = true;
      TEST_ASSERT_TRUE(success);
      TEST_ASSERT_EQUAL(1U, completed.calibration_id);
      TEST_ASSERT_EQUAL(CalibrationResult::SUCCESS, completed.calibration_result);
      TEST_ASSERT_EQUAL(2U, controller.snapshot().calibration_id);
      TEST_ASSERT_EQUAL(CalibrationResult::RUNNING, controller.snapshot().calibration_result);
      TEST_ASSERT_TRUE(controller.snapshot().calibrating);
    }
  } listener;
  auto &backend = frontend_runtime_shim::state;
  backend.capabilities.supports_manual_recalibration = true;
  TEST_ASSERT_TRUE(listener.controller.setup(&listener));
  RuntimeSnapshot completed{};
  completed.calibration_id = 1U;
  completed.calibration_reason = CalibrationReason::BOOT;
  completed.calibration_result = CalibrationResult::SUCCESS;
  backend.last_listener->on_threshold_changed(completed);
  backend.last_listener->on_calibration_finished(completed, true);
  TEST_ASSERT_TRUE(listener.finished);
  TEST_ASSERT_EQUAL(2U, listener.controller.snapshot().calibration_id);
}

void test_controller_refreshes_calibration_identity_without_a_busy_transition(void) {
  class CycleListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    uint32_t starts{0U};
    uint32_t cancellations{0U};
    void on_calibration_started(const RuntimeSnapshot &state) override {
      ++starts;
      TEST_ASSERT_EQUAL(starts + 1U, state.calibration_id);
      TEST_ASSERT_EQUAL(state.calibration_id, owner->snapshot().calibration_id);
      TEST_ASSERT_EQUAL(TrafficGeneratorMode::WIFI_RAW, owner->effective_config().traffic_generator_mode);
      if (state.calibration_id == 3U) {
        TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", owner->effective_config().traffic_generator_target_mac.c_str());
      }
    }
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      ++cancellations;
      TEST_ASSERT_FALSE(success);
      TEST_ASSERT_EQUAL(3U, state.calibration_id);
      TEST_ASSERT_EQUAL(CalibrationResult::CANCELLED, state.calibration_result);
      TEST_ASSERT_FALSE(state.calibrating);
    }
  } listener, observer;
  auto &backend = frontend_runtime_shim::state;
  backend.capabilities.supports_traffic_target_mac = true;
  backend.snapshot.calibration_id = 1U;
  backend.snapshot.calibration_reason = CalibrationReason::BOOT;
  backend.snapshot.calibration_result = CalibrationResult::RUNNING;
  backend.snapshot.calibrating = true;
  RuntimeFrontendController controller;
  listener.owner = observer.owner = &controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));
  // The backend switches to a new source without notifying another start.
  // An immediate status query must use the new ID before controller.loop().
  for (const bool target_change : {false, true}) {
    backend.snapshot.calibration_id++;
    backend.snapshot.calibration_reason = CalibrationReason::SETTINGS_CHANGE;
    backend.apply_snapshot_on_next_loop = true;
    backend.last_instance->loop();
    if (target_change) {
      TEST_ASSERT_TRUE(controller.set_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
    } else {
      TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::WIFI_RAW));
    }
    TEST_ASSERT_EQUAL(backend.snapshot.calibration_id, controller.snapshot().calibration_id);
    TEST_ASSERT_EQUAL(CalibrationReason::SETTINGS_CHANGE, controller.snapshot().calibration_reason);
    TEST_ASSERT_EQUAL(CalibrationResult::RUNNING, controller.snapshot().calibration_result);
    TEST_ASSERT_EQUAL(backend.snapshot.calibration_id - 1U, listener.starts);
    TEST_ASSERT_EQUAL(listener.starts, observer.starts);
    // Neither a repeated backend notification nor polling is a new start.
    backend.last_listener->on_calibration_started(backend.snapshot);
    controller.loop();
    TEST_ASSERT_EQUAL(backend.snapshot.calibration_id - 1U, listener.starts);
    TEST_ASSERT_EQUAL(listener.starts, observer.starts);
  }
  backend.snapshot.calibration_result = CalibrationResult::CANCELLED;
  backend.snapshot.calibrating = false;
  backend.apply_snapshot_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL(1U, listener.cancellations);
  TEST_ASSERT_EQUAL(1U, observer.cancellations);
  controller.loop();
  controller.shutdown();
  TEST_ASSERT_EQUAL(1U, listener.cancellations);
  TEST_ASSERT_EQUAL(1U, observer.cancellations);
  TEST_ASSERT_EQUAL(3U, controller.snapshot().calibration_id);
  TEST_ASSERT_EQUAL(CalibrationResult::CANCELLED, controller.snapshot().calibration_result);
  TEST_ASSERT_FALSE(controller.snapshot().calibrating);
}

void test_controller_rejects_setup_inside_shutdown_notifications(void) {
  class RestartListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    DummyRuntimeListener next;
    bool called{false};
    bool accepted{false};
    void restart() {
      called = true;
      accepted = owner->setup(&next);
    }
    void on_calibration_finished(const RuntimeSnapshot &, bool) override { restart(); }
    void on_sensing_readiness_changed(const RuntimeSnapshot &state) override {
      if (!state.ready_to_publish) restart();
    }
  };
  for (const bool calibrating : {false, true}) {
    frontend_runtime_shim::reset();
    auto &backend = frontend_runtime_shim::state;
    auto &state = backend.snapshot;
    state.ready_to_publish = !calibrating;
    state.calibrating = calibrating;
    state.calibration_id = 1U;
    state.calibration_reason = CalibrationReason::BOOT;
    state.calibration_result = calibrating ? CalibrationResult::RUNNING : CalibrationResult::SUCCESS;
    RestartListener listener;
    RuntimeFrontendController controller;
    listener.owner = &controller;
    TEST_ASSERT_TRUE(controller.setup(&listener));
    controller.shutdown();
    TEST_ASSERT_TRUE(listener.called);
    TEST_ASSERT_FALSE(listener.accepted);
    TEST_ASSERT_FALSE(controller.is_setup_complete());
    TEST_ASSERT_TRUE(controller.setup(&listener.next));
    backend.emit_threshold_on_next_loop = true;
    controller.loop();
    TEST_ASSERT_EQUAL(1, listener.next.threshold_count);
    controller.shutdown();
  }
}

void test_controller_rejects_setup_while_a_listener_shutdown_is_pending(void) {
  class RestartListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    DummyRuntimeListener next;
    bool called{false};
    bool accepted{false};
    void on_threshold_changed(const RuntimeSnapshot &) override {
      called = true;
      owner->shutdown();
      accepted = owner->setup(&next);
    }
  } listener;
  RuntimeFrontendController controller;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_TRUE(listener.called);
  TEST_ASSERT_FALSE(listener.accepted);
  TEST_ASSERT_FALSE(controller.is_setup_complete());
  TEST_ASSERT_TRUE(controller.setup(&listener.next));
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL(1, listener.next.threshold_count);
  controller.shutdown();
}

void test_controller_preserves_calibration_order_when_a_listener_disarms_sensing(void) {
  class CycleListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    const RuntimeFrontendController *observed{nullptr};
    IRuntimeListener *replacement{nullptr};
    std::string events;
    void on_calibration_started(const RuntimeSnapshot &state) override {
      TEST_ASSERT_TRUE(state.calibrating);
      if (observed) {
        TEST_ASSERT_TRUE(observed->services_armed());
        TEST_ASSERT_TRUE(observed->snapshot().calibrating);
      }
      events += "start" + std::to_string(state.calibration_id);
      if (owner == nullptr) return;
      if (replacement) {
        TEST_ASSERT_TRUE(owner->set_observer(nullptr));
        TEST_ASSERT_TRUE(owner->set_observer(replacement));
      }
      // Disarming cancels the cycle in the backend without a callback.
      auto &backend = frontend_runtime_shim::state;
      backend.snapshot.calibrating = false;
      backend.snapshot.calibration_result = CalibrationResult::CANCELLED;
      backend.apply_snapshot_on_next_loop = true;
      backend.last_instance->loop();
      owner->set_services_armed(false);
    }
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      TEST_ASSERT_FALSE(success);
      TEST_ASSERT_EQUAL(CalibrationResult::CANCELLED, state.calibration_result);
      events += "end" + std::to_string(state.calibration_id);
    }
  };
  for (const bool replace_observer : {false, true}) {
    frontend_runtime_shim::reset();
    CycleListener listener, observer, replacement;
    RuntimeFrontendController controller;
    listener.owner = &controller;
    observer.observed = &controller;
    if (replace_observer) listener.replacement = &replacement;
    TEST_ASSERT_TRUE(controller.set_observer(&observer));
    TEST_ASSERT_TRUE(controller.setup(&listener));
    auto &backend = frontend_runtime_shim::state;
    backend.snapshot.calibration_id = 1U;
    backend.snapshot.calibration_reason = CalibrationReason::BOOT;
    backend.snapshot.calibration_result = CalibrationResult::RUNNING;
    backend.snapshot.calibrating = true;
    backend.apply_snapshot_on_next_loop = true;
    controller.loop();
    controller.loop();
    TEST_ASSERT_EQUAL_STRING("start1end1", listener.events.c_str());
    TEST_ASSERT_EQUAL_STRING(replace_observer ? "" : "start1end1", observer.events.c_str());
    TEST_ASSERT_EQUAL_STRING(replace_observer ? "end1" : "", replacement.events.c_str());
    TEST_ASSERT_FALSE(controller.snapshot().calibrating);
    TEST_ASSERT_FALSE(controller.services_armed());
  }
}

void test_controller_delivers_completion_before_a_reentrant_start(void) {
  class CycleListener : public IRuntimeListener {
   public:
    bool restart{false};
    std::string events;
    void on_calibration_started(const RuntimeSnapshot &state) override {
      events += "start" + std::to_string(state.calibration_id);
    }
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      TEST_ASSERT_TRUE(success);
      TEST_ASSERT_EQUAL(CalibrationResult::SUCCESS, state.calibration_result);
      events += "end" + std::to_string(state.calibration_id);
      if (!restart) return;
      auto &backend = frontend_runtime_shim::state;
      backend.snapshot.calibration_id++;
      backend.snapshot.calibrating = true;
      backend.snapshot.calibration_result = CalibrationResult::RUNNING;
      backend.last_listener->on_calibration_started(backend.snapshot);
    }
  } listener, observer;
  listener.restart = true;
  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot.calibration_id = 1U;
  backend.snapshot.calibration_result = CalibrationResult::SUCCESS;
  backend.last_listener->on_calibration_finished(backend.snapshot, true);
  TEST_ASSERT_EQUAL_STRING("end1start2", listener.events.c_str());
  TEST_ASSERT_EQUAL_STRING("end1start2", observer.events.c_str());
  TEST_ASSERT_EQUAL(2U, controller.snapshot().calibration_id);
  TEST_ASSERT_TRUE(controller.snapshot().calibrating);
}

void test_controller_rejects_calibration_retry_during_disarm(void) {
  class RetryListener : public IRuntimeListener {
   public:
    RuntimeFrontendController controller;
    int attempts{0};
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      TEST_ASSERT_FALSE(success);
      TEST_ASSERT_EQUAL(CalibrationResult::CANCELLED, state.calibration_result);
      ++attempts;
      TEST_ASSERT_FALSE(controller.trigger_recalibration());
    }
  } listener;
  auto &backend = frontend_runtime_shim::state;
  backend.capabilities.supports_manual_recalibration = true;
  backend.snapshot.calibration_id = 1U;
  backend.snapshot.calibration_reason = CalibrationReason::BOOT;
  backend.snapshot.calibration_result = CalibrationResult::RUNNING;
  backend.snapshot.calibrating = true;
  TEST_ASSERT_TRUE(listener.controller.setup(&listener));
  backend.snapshot.calibrating = false;
  backend.snapshot.calibration_result = CalibrationResult::CANCELLED;
  backend.apply_snapshot_on_next_loop = true;
  backend.last_instance->loop();
  listener.controller.set_services_armed(false);
  TEST_ASSERT_EQUAL(1, listener.attempts);
  TEST_ASSERT_FALSE(listener.controller.snapshot().calibrating);
  TEST_ASSERT_EQUAL(1U, listener.controller.snapshot().calibration_id);
}

void test_controller_reports_cancellation_before_a_stop_listener_rearms_capture(void) {
  class RearmListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    std::string events;
    void on_motion_state_changed(const RuntimeSnapshot &) override {
      if (!owner) return;
      auto &backend = frontend_runtime_shim::state;
      backend.snapshot.calibrating = true;
      backend.snapshot.calibration_id++;
      backend.snapshot.calibration_result = CalibrationResult::RUNNING;
      backend.apply_snapshot_on_next_loop = true;
      backend.last_instance->loop();
      owner->set_services_armed(true);
    }
    void on_calibration_finished(const RuntimeSnapshot &state, bool) override {
      events += "end" + std::to_string(state.calibration_id);
    }
    void on_calibration_started(const RuntimeSnapshot &state) override {
      events += "start" + std::to_string(state.calibration_id);
    }
  } listener, observer;
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot.calibrating = true;
  backend.snapshot.calibration_id = 1U;
  backend.snapshot.calibration_result = CalibrationResult::RUNNING;
  RuntimeFrontendController controller;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));
  backend.snapshot.calibrating = false;
  backend.snapshot.calibration_result = CalibrationResult::CANCELLED;
  backend.emit_motion_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL_STRING("end1start2", listener.events.c_str());
  TEST_ASSERT_EQUAL_STRING("end1start2", observer.events.c_str());
}

void test_controller_defers_shutdown_until_both_sinks_receive_the_new_cycle(void) {
  class CycleListener : public IRuntimeListener {
   public:
    RuntimeFrontendController *owner{nullptr};
    int starts{0};
    int cancellations{0};
    void on_calibration_started(const RuntimeSnapshot &state) override {
      ++starts;
      TEST_ASSERT_EQUAL(1U, state.calibration_id);
      TEST_ASSERT_EQUAL(CalibrationResult::RUNNING, state.calibration_result);
      TEST_ASSERT_FALSE(frontend_runtime_shim::state.shutdown_called);
      if (owner != nullptr) owner->shutdown();
    }
    void on_calibration_finished(const RuntimeSnapshot &state, bool success) override {
      ++cancellations;
      TEST_ASSERT_FALSE(success);
      TEST_ASSERT_EQUAL(1U, state.calibration_id);
      TEST_ASSERT_EQUAL(CalibrationResult::CANCELLED, state.calibration_result);
    }
  } listener, observer;
  RuntimeFrontendController controller;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));

  auto &backend = frontend_runtime_shim::state;
  backend.snapshot.calibration_id = 1U;
  backend.snapshot.calibration_reason = CalibrationReason::SETTINGS_CHANGE;
  backend.snapshot.calibration_result = CalibrationResult::RUNNING;
  backend.snapshot.calibrating = true;
  backend.apply_snapshot_on_next_loop = true;
  backend.last_instance->loop();
  TEST_ASSERT_TRUE(controller.set_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_TRUE(backend.shutdown_called);
  TEST_ASSERT_EQUAL(1, listener.starts);
  TEST_ASSERT_EQUAL(1, listener.cancellations);
  TEST_ASSERT_EQUAL(1, observer.starts);
  TEST_ASSERT_EQUAL(1, observer.cancellations);
}

void test_runtime_frontend_controller_refreshes_snapshot_across_raw_collection(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  frontend_runtime_shim::state.snapshot.ready_to_publish = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  TEST_ASSERT_TRUE(controller.start_raw_collection(
      [](void *, const RawCsiPacketView &) { return true; }, nullptr));
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, controller.operation_state());
  TEST_ASSERT_FALSE(controller.snapshot().ready_to_publish);

  TEST_ASSERT_TRUE(controller.stop_raw_collection());
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, controller.operation_state());
  TEST_ASSERT_TRUE(controller.snapshot().ready_to_publish);
}

void test_controller_preserves_first_ready_snapshot_for_both_sinks_across_inline_raw_start(void) {
  struct Listener : IRuntimeListener {
    RuntimeFrontendController *owner{nullptr};
    std::string events;

    void on_motion_state_changed(const RuntimeSnapshot &event) override {
      events += "motion ";
      if (owner) {
        TEST_ASSERT_TRUE(owner->start_raw_collection(
            [](void *, const RawCsiPacketView &) { return true; }, nullptr));
        TEST_ASSERT_FALSE(owner->snapshot().ready_to_publish);
      }
      TEST_ASSERT_TRUE(event.ready_to_publish);
    }

    void on_sensing_readiness_changed(const RuntimeSnapshot &event) override {
      events += event.ready_to_publish ? "ready " : "unavailable";
    }
  } listener, observer;
  auto &backend = frontend_runtime_shim::state;
  backend.capabilities.supports_raw_csi = true;
  RuntimeFrontendController controller;
  listener.owner = &controller;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_TRUE(controller.setup(&listener));
  backend.snapshot.ready_to_publish = true;
  backend.snapshot.motion_state = MotionState::MOTION;
  backend.emit_motion_on_next_loop = true;
  controller.loop();
  controller.loop();
  TEST_ASSERT_EQUAL_STRING("motion ready unavailable", listener.events.c_str());
  TEST_ASSERT_EQUAL_STRING(listener.events.c_str(), observer.events.c_str());
  TEST_ASSERT_FALSE(controller.snapshot().ready_to_publish);
}

void test_runtime_frontend_controller_applies_armed_state_staged_during_raw_collection(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.start_raw_collection(
      [](void *, const RawCsiPacketView &) { return true; }, nullptr));

  controller.set_services_armed(false);
  TEST_ASSERT_FALSE(controller.services_armed());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, controller.operation_state());

  TEST_ASSERT_TRUE(controller.stop_raw_collection());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
}

void test_runtime_frontend_controller_quiesces_raw_collection(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.start_raw_collection(
      [](void *, const RawCsiPacketView &) { return true; }, nullptr));

  controller.quiesce();

  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, controller.operation_state());
  TEST_ASSERT_FALSE(controller.services_armed());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
}

void test_runtime_frontend_controller_caches_and_forwards_listener_events(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  listener.controller = &controller;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  RuntimeSnapshot snapshot = controller.snapshot();
  snapshot.threshold = 0.65f;
  frontend_runtime_shim::state.last_listener->on_threshold_changed(snapshot);

  TEST_ASSERT_EQUAL(1, listener.threshold_count);
  TEST_ASSERT_EQUAL_FLOAT(0.65f, listener.last_threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.65f, listener.cached_threshold_during_callback);
  TEST_ASSERT_EQUAL_FLOAT(0.65f, listener.configured_threshold_during_callback);

  RuntimeSnapshot telemetry = frontend_runtime_shim::live_telemetry_snapshot(0.4f, 0.6f);
  telemetry.ready_to_publish = true;
  frontend_runtime_shim::state.last_listener->on_live_telemetry(telemetry);
  TEST_ASSERT_EQUAL(1, listener.telemetry_count);
  TEST_ASSERT_EQUAL_FLOAT(0.4f, listener.last_movement);
  TEST_ASSERT_TRUE(listener.last_telemetry_ready);
  TEST_ASSERT_TRUE(controller.snapshot().ready_to_publish);

  telemetry.ready_to_publish = false;
  frontend_runtime_shim::state.last_listener->on_live_telemetry(telemetry);
  TEST_ASSERT_FALSE(listener.last_telemetry_ready);
  TEST_ASSERT_EQUAL_FLOAT(0.4f, controller.snapshot().movement_metric);
  TEST_ASSERT_EQUAL_FLOAT(0.6f, controller.snapshot().threshold);
}

void test_runtime_frontend_controller_rejects_set_config_while_set_up(void) {
  RuntimeFrontendController controller;
  RuntimeConfig staged;
  staged.motion_on_hits = 6U;
  TEST_ASSERT_TRUE(controller.set_config(staged));
  TEST_ASSERT_TRUE(controller.setup(nullptr));

  RuntimeConfig next;
  next.motion_on_hits = 9U;
  TEST_ASSERT_FALSE(controller.set_config(next));
  TEST_ASSERT_EQUAL_UINT8(6U, controller.config().motion_on_hits);

  controller.shutdown();
  TEST_ASSERT_TRUE(controller.set_config(next));
  TEST_ASSERT_EQUAL_UINT8(9U, controller.config().motion_on_hits);
}

void test_runtime_frontend_controller_default_threshold_follows_the_detector(void) {
  RuntimeFrontendController controller;
  RuntimeConfig config;
  config.detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  TEST_ASSERT_TRUE(controller.set_config(config));
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          controller.snapshot().threshold);

  TEST_ASSERT_TRUE(controller.setup(nullptr));
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          controller.config().threshold);
}

void test_runtime_frontend_controller_restores_the_default_threshold_at_shutdown(void) {
  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.set_config(RuntimeConfig{}));
  TEST_ASSERT_TRUE(controller.setup(nullptr));

  // Lightweight calibration lowers the session threshold.
  RuntimeSnapshot calibrated = controller.snapshot();
  calibrated.threshold = 0.12f;
  frontend_runtime_shim::state.last_listener->on_threshold_changed(calibrated);
  TEST_ASSERT_EQUAL_FLOAT(0.12f, controller.config().threshold);

  // A detector staged after shutdown gets its own default, not the calibrated value.
  controller.shutdown();
  TEST_ASSERT_EQUAL_FLOAT(RUNTIME_THRESHOLD_DETECTOR_DEFAULT, controller.config().threshold);
  controller.config().detection_algorithm = DetectionAlgorithm::HIGH_ACCURACY;
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          controller.config().threshold);

  // A threshold set through the setter survives shutdown.
  TEST_ASSERT_TRUE(controller.set_threshold(0.4f));
  controller.shutdown();
  TEST_ASSERT_EQUAL_FLOAT(0.4f, controller.config().threshold);

  // An explicit configured threshold is never replaced by the sentinel.
  RuntimeConfig explicit_config;
  explicit_config.threshold = 0.3f;
  TEST_ASSERT_TRUE(controller.set_config(explicit_config));
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  controller.shutdown();
  TEST_ASSERT_EQUAL_FLOAT(0.3f, controller.config().threshold);
}

void test_runtime_frontend_controller_defers_firmware_scans_during_sdk_recovery(void) {
  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.wifi_scan_allowed());
  TEST_ASSERT_TRUE(controller.setup(nullptr));
  TEST_ASSERT_TRUE(controller.wifi_scan_allowed());

  WiFiLifecycleManager recovery;
  TEST_ASSERT_EQUAL(ESP_OK, recovery.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_FALSE(controller.wifi_scan_allowed());

  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_EQUAL(ESP_OK, recovery.process_pending_events());
  TEST_ASSERT_EQUAL(ESP_OK, recovery.process_pending_events());
  TEST_ASSERT_TRUE(controller.wifi_scan_allowed());
}

void test_runtime_frontend_controller_clears_persisted_overrides(void) {
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_traffic_generator_target_mac("10:b4:1d:e8:ec:00"));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_csi_sample_spacing(TemporalCsiSpacing::DISTINCT));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_traffic_generator_mode(TrafficGeneratorMode::DNS));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_motion_hits(7U, 5U));
  TEST_ASSERT_EQUAL(ESP_OK, save_runtime_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));

  RuntimeFrontendController controller;
  TEST_ASSERT_TRUE(controller.clear_persisted_overrides());

  bool has_saved_value = true;
  std::string target;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_traffic_generator_target_mac(&target, &has_saved_value));
  TEST_ASSERT_FALSE(has_saved_value);
  TemporalCsiSpacing spacing = TemporalCsiSpacing::HALF_SLOT;
  has_saved_value = true;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_csi_sample_spacing(&spacing, &has_saved_value));
  TEST_ASSERT_FALSE(has_saved_value);
  TrafficGeneratorMode mode = TrafficGeneratorMode::PING;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_traffic_generator_mode(&mode, &has_saved_value));
  TEST_ASSERT_FALSE(has_saved_value);
  uint8_t motion_on_hits = 0U;
  uint8_t motion_off_hits = 0U;
  has_saved_value = true;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_motion_hits(&motion_on_hits, &motion_off_hits, &has_saved_value));
  TEST_ASSERT_FALSE(has_saved_value);
  DetectionAlgorithm algorithm = DetectionAlgorithm::LIGHTWEIGHT;
  has_saved_value = true;
  TEST_ASSERT_EQUAL(ESP_OK, load_runtime_detection_algorithm(&algorithm, &has_saved_value));
  TEST_ASSERT_FALSE(has_saved_value);

  TEST_ASSERT_TRUE(controller.clear_persisted_overrides());
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_FALSE(controller.clear_persisted_overrides());
}

void test_runtime_frontend_controller_defers_shutdown_requested_by_listener(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  listener.controller = &controller;
  listener.shutdown_on_threshold = true;
  TEST_ASSERT_TRUE(controller.setup(&listener));

  frontend_runtime_shim::state.snapshot.threshold = 0.55f;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();

  TEST_ASSERT_EQUAL(1, listener.threshold_count);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
  TEST_ASSERT_FALSE(controller.is_setup_complete());
}

void test_listener_time_excludes_time_spent_in_the_log_sink(void) {
  struct Capture {
    int64_t write_delay_us{0};
    std::string warning;
  } capture;
  auto enabled = [](void *, LogLevel, const char *) { return true; };
  auto write = [](void *context, LogLevel level, const char *, int, const char *format, va_list args) {
    auto *capture = static_cast<Capture *>(context);
    esp_timer_mock::advance(capture->write_delay_us);
    if (level != LogLevel::WARNING) {
      return;
    }
    char text[256];
    std::vsnprintf(text, sizeof(text), format, args);
    capture->warning = text;
  };
  TEST_ASSERT_TRUE(set_log_sink({&capture, enabled, write}));

  class LoggingListener : public IRuntimeListener {
   public:
    Capture *capture{nullptr};
    void on_threshold_changed(const RuntimeSnapshot &) override {
      esp_timer_mock::advance(30000);
      capture->write_delay_us = 80000;
      ESPECTRE_LOGI("test.listener", "publish");
      capture->write_delay_us = 0;
      esp_timer_mock::advance(20000);
    }
  };

  esp_timer_mock::reset(1000, 0);
  RuntimeFrontendController controller;
  LoggingListener listener;
  listener.capture = &capture;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;

  RuntimeLoopStepTimer timer;
  timer.reset();
  timer.begin();
  controller.loop();
  timer.mark("dispatch");
  timer.finish("test.listener");
  TEST_ASSERT_TRUE(capture.warning.find("dispatch 130 ms (log sink 80 ms, listener 50 ms)") !=
                   std::string::npos);
}

void test_runtime_frontend_controller_switches_detector_and_resets_threshold(void) {
  RuntimeFrontendController controller;
  RuntimeConfig config;
  config.runtime_detector_selection_enabled = true;
  config.threshold = 0.4f;
  controller.set_config(config);

  TEST_ASSERT_TRUE(controller.set_detection_algorithm(DetectionAlgorithm::HIGH_ACCURACY));
  TEST_ASSERT_TRUE(controller.config().detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(HIGH_ACCURACY_DEFAULT_THRESHOLD, controller.snapshot().threshold);

  frontend_runtime_shim::state.capabilities.supports_runtime_detector_selection = true;
  DummyRuntimeListener listener;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  TEST_ASSERT_TRUE(controller.set_detection_algorithm(DetectionAlgorithm::LIGHTWEIGHT));
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_detector_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_detector == DetectionAlgorithm::LIGHTWEIGHT);
  TEST_ASSERT_EQUAL_FLOAT(LIGHTWEIGHT_DEFAULT_THRESHOLD, controller.snapshot().threshold);
}

void test_controller_observer_follows_the_listener_across_runtime_restarts(void) {
  RuntimeFrontendController controller;
  DummyRuntimeListener listener;
  DummyRuntimeListener observer;
  DummyRuntimeListener second_observer;
  TEST_ASSERT_TRUE(controller.set_observer(&observer));
  TEST_ASSERT_FALSE(controller.set_observer(&second_observer));
  TEST_ASSERT_TRUE(controller.set_observer(&observer));

  TEST_ASSERT_TRUE(controller.setup(&listener));
  frontend_runtime_shim::state.snapshot.ready_to_publish = true;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL(1, listener.readiness_count);
  TEST_ASSERT_EQUAL(1, observer.readiness_count);
  TEST_ASSERT_EQUAL(listener.threshold_count, observer.threshold_count);
  TEST_ASSERT_TRUE(observer.last_ready);

  // The owner restarts its runtime; the observer needs no new registration.
  controller.shutdown();
  TEST_ASSERT_EQUAL(2, observer.readiness_count);
  TEST_ASSERT_FALSE(observer.last_ready);
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;
  TEST_ASSERT_TRUE(controller.setup(&listener));
  frontend_runtime_shim::state.snapshot.ready_to_publish = true;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL(3, observer.readiness_count);

  // A shutdown requested by the listener still reaches the observer first.
  listener.controller = &controller;
  listener.shutdown_on_readiness = true;
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  controller.loop();
  TEST_ASSERT_EQUAL(4, observer.readiness_count);
  TEST_ASSERT_FALSE(controller.is_setup_complete());

  TEST_ASSERT_TRUE(controller.set_observer(nullptr));
  TEST_ASSERT_TRUE(controller.set_observer(&second_observer));
}

void test_guest_access_exposes_the_first_set_up_runtime_until_it_is_destroyed(void) {
  TEST_ASSERT_NULL(RuntimeGuestAccess::runtime());
  DummyRuntimeListener observer;
  TEST_ASSERT_FALSE(RuntimeGuestAccess::set_observer(&observer));
  {
    RuntimeFrontendController owner;
    TEST_ASSERT_NULL(RuntimeGuestAccess::runtime());
    TEST_ASSERT_TRUE(owner.setup(nullptr));
    TEST_ASSERT_TRUE(RuntimeGuestAccess::runtime() == &owner);

    RuntimeFrontendController other;
    TEST_ASSERT_TRUE(other.setup(nullptr));
    TEST_ASSERT_TRUE(RuntimeGuestAccess::runtime() == &owner);

    // The view outlives a restart of the owner's runtime.
    owner.shutdown();
    TEST_ASSERT_TRUE(RuntimeGuestAccess::runtime() == &owner);
    TEST_ASSERT_FALSE(RuntimeGuestAccess::runtime()->is_setup_complete());

    TEST_ASSERT_TRUE(RuntimeGuestAccess::set_observer(&observer));
    TEST_ASSERT_TRUE(owner.setup(nullptr));
    frontend_runtime_shim::state.snapshot.ready_to_publish = true;
    frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
    owner.loop();
    TEST_ASSERT_EQUAL(1, observer.readiness_count);
  }
  TEST_ASSERT_NULL(RuntimeGuestAccess::runtime());
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_controller_notifies_readiness_edges_once_and_defers_callback_shutdown);
  RUN_TEST(test_controller_observer_follows_the_listener_across_runtime_restarts);
  RUN_TEST(test_guest_access_exposes_the_first_set_up_runtime_until_it_is_destroyed);
  RUN_TEST(test_frontend_bootstrap_loads_defaults_and_preserves_runtime_identity);
  RUN_TEST(test_frontend_bootstrap_accepts_optional_defaults_and_validates_wifi_options);
  RUN_TEST(test_frontend_bootstrap_sets_up_wifi_and_propagates_start_failure);
  RUN_TEST(test_runtime_frontend_controller_preserves_pre_setup_config_and_snapshot);
  RUN_TEST(test_runtime_frontend_controller_rejects_invalid_config_before_backend_setup);
  RUN_TEST(test_runtime_frontend_controller_validates_a_combined_control_update);
  RUN_TEST(test_runtime_frontend_controller_preflight_rejects_the_station_raw_destination);
  RUN_TEST(test_runtime_frontend_controller_stages_and_gates_csi_sample_spacing);
  RUN_TEST(test_runtime_frontend_controller_rejects_default_threshold_in_control_updates);
  RUN_TEST(test_runtime_frontend_controller_reports_the_detector_subcarriers_before_and_after_setup);
  RUN_TEST(test_runtime_frontend_controller_keeps_staged_mutations_out_of_live_validation);
  RUN_TEST(test_runtime_frontend_controller_preserves_staged_fields_across_live_callbacks);
  RUN_TEST(test_runtime_frontend_controller_preserves_staged_fields_across_live_setters);
  RUN_TEST(test_runtime_frontend_controller_setup_propagates_state_and_handles_failure);
  RUN_TEST(test_runtime_frontend_controller_adopts_backend_effective_config);
  RUN_TEST(test_runtime_frontend_controller_loop_shutdown_and_runtime_toggles_forward);
  RUN_TEST(test_runtime_frontend_controller_reads_diagnostics_from_backend);
  RUN_TEST(test_runtime_frontend_controller_exposes_runtime_owned_diagnostics_sample);
  RUN_TEST(test_runtime_frontend_controller_threshold_runtime_updates_config_and_snapshot);
  RUN_TEST(test_runtime_frontend_controller_threshold_requires_capability);
  RUN_TEST(test_runtime_frontend_controller_motion_hits_runtime_updates_config);
  RUN_TEST(test_runtime_frontend_controller_uses_the_active_motion_hits_limit);
  RUN_TEST(test_runtime_frontend_controller_traffic_runtime_updates_config);
  RUN_TEST(test_runtime_frontend_controller_rejects_incompatible_capture_profile_source);
  RUN_TEST(test_runtime_frontend_controller_recalibration_requires_capability_and_runtime);
  RUN_TEST(test_controller_refreshes_calibration_identity_without_a_busy_transition);
  RUN_TEST(test_controller_rejects_setup_inside_shutdown_notifications);
  RUN_TEST(test_controller_rejects_setup_while_a_listener_shutdown_is_pending);
  RUN_TEST(test_controller_preserves_calibration_order_when_a_listener_disarms_sensing);
  RUN_TEST(test_controller_delivers_completion_before_a_reentrant_start);
  RUN_TEST(test_controller_rejects_calibration_retry_during_disarm);
  RUN_TEST(test_controller_reports_cancellation_before_a_stop_listener_rearms_capture);
  RUN_TEST(test_controller_defers_shutdown_until_both_sinks_receive_the_new_cycle);
  RUN_TEST(test_controller_keeps_a_new_cycle_visible_during_the_previous_completion);
  RUN_TEST(test_runtime_frontend_controller_refreshes_snapshot_across_raw_collection);
  RUN_TEST(test_controller_preserves_first_ready_snapshot_for_both_sinks_across_inline_raw_start);
  RUN_TEST(test_runtime_frontend_controller_applies_armed_state_staged_during_raw_collection);
  RUN_TEST(test_runtime_frontend_controller_quiesces_raw_collection);
  RUN_TEST(test_runtime_frontend_controller_caches_and_forwards_listener_events);
  RUN_TEST(test_runtime_frontend_controller_rejects_set_config_while_set_up);
  RUN_TEST(test_runtime_frontend_controller_default_threshold_follows_the_detector);
  RUN_TEST(test_runtime_frontend_controller_restores_the_default_threshold_at_shutdown);
  RUN_TEST(test_runtime_frontend_controller_defers_firmware_scans_during_sdk_recovery);
  RUN_TEST(test_runtime_frontend_controller_clears_persisted_overrides);
  RUN_TEST(test_runtime_frontend_controller_defers_shutdown_requested_by_listener);
  RUN_TEST(test_runtime_frontend_controller_switches_detector_and_resets_threshold);
  RUN_TEST(test_listener_time_excludes_time_spent_in_the_log_sink);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  return process();
}
#endif
