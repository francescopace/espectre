/*
 * ESPectre - Frontend Controls Unit Tests
 *
 * Unit tests for Frontend Controls.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#define private public
#define protected public
#include "detector_select.h"
#include "diagnostics_button.h"
#include "espectre.h"
#include "motion_hits_number.h"
#include "raw_destination_text.h"
#include "recalibrate_button.h"
#include "sample_spacing_select.h"
#include "sensing_switch.h"
#include "threshold_number.h"
#include "traffic_mode_select.h"
#undef protected
#undef private

#include "esphome/core/hal.h"
#include "esphome/core/preferences.h"
#include "direct_http_protocol.h"
#include "driver/usb_serial_jtag.h"
#include "esp_http_server.h"
#include "esp_idf_runtime.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "frontend_runtime_shim.h"
#include "frontend/esphome/components/espectre_direct/direct_discovery.h"
#include "mdns.h"
#include "primary_console.h"
#include "runtime_direct_http_bridge.h"

using namespace esphome::espectre_component;

namespace {

struct UsbConsole {
  vprintf_like_t sink{nullptr};
  std::vector<std::string> writes;
  TickType_t max_wait{0};
  bool busy{false};
};

UsbConsole usb_console;
esphome::wifi::WiFiComponent frontend_wifi;

void emit_log(const char *format, ...) {
  va_list args;
  va_start(args, format);
  usb_console.sink(format, args);
  va_end(args);
}

class ESpectreComponentProbe : public ESpectreComponent {
 public:
  using ESpectreComponent::ESpectreComponent;
  using ESpectreComponent::on_calibration_finished;
  using ESpectreComponent::on_calibration_started;
  using ESpectreComponent::on_live_telemetry;
  using ESpectreComponent::on_motion_state_changed;
  using ESpectreComponent::on_periodic_update;
  using ESpectreComponent::on_runtime_fault;
  using ESpectreComponent::on_threshold_changed;
  using ESpectreComponent::on_detector_changed;
};

class ThresholdNumberProbe : public ESpectreThresholdNumber {
 public:
  using ESpectreThresholdNumber::control;
};

class MotionHitsNumberProbe : public ESpectreMotionHitsNumber {
 public:
  using ESpectreMotionHitsNumber::control;
};

class SensingSwitchProbe : public ESpectreSensingSwitch {
 public:
  using ESpectreSensingSwitch::write_state;
};

class RecalibrateButtonProbe : public ESpectreRecalibrateButton {
 public:
  using ESpectreRecalibrateButton::press_action;
};

class DetectorSelectProbe : public ESpectreDetectorSelect {
 public:
  using ESpectreDetectorSelect::control;
};

class TrafficModeSelectProbe : public ESpectreTrafficModeSelect {
 public:
  using ESpectreTrafficModeSelect::control;
};

class SampleSpacingSelectProbe : public ESpectreSampleSpacingSelect {
 public:
  using ESpectreSampleSpacingSelect::control;
};

class DiagnosticsButtonProbe : public ESpectreDiagnosticsButton {
 public:
  using ESpectreDiagnosticsButton::press_action;
};

void complete_wifi_bssid_reconnect(ESpectreComponentProbe *component,
                                   const std::string &associated_bssid) {
  component->wifi_associated_bssid_.clear();
  component->wifi_has_ipv4_ = true;
  component->handle_wifi_bssid_association_(associated_bssid);
}

void start_direct_bssid_change(ESpectreComponentProbe &component, SensingSwitchProbe &sensing,
                               bool initially_enabled = true) {
  sensing.set_parent(&component);
  component.set_sensing_switch(&sensing);
  component.setup();
  complete_wifi_bssid_reconnect(&component, "02:11:22:33:44:55");
  TEST_ASSERT_TRUE(sensing.state);
  if (!initially_enabled) {
    sensing.write_state(false);
    TEST_ASSERT_FALSE(sensing.state);
    TEST_ASSERT_FALSE(component.runtime_.services_armed());
  }
  auto pin = component.direct_bridge_.handle_deferred_request_(
      1U, DirectRequest{"pin", "set_wifi_bssid", R"({"bssid":"02:AA:BB:CC:DD:EE"})"});
  TEST_ASSERT_TRUE(static_cast<bool>(pin.response_sent_callback));
  pin.response_sent_callback(true);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
}

}  // namespace

vprintf_like_t esp_log_set_vprintf(vprintf_like_t func) {
  return std::exchange(usb_console.sink, func);
}

bool usb_serial_jtag_is_driver_installed() { return true; }

int usb_serial_jtag_write_bytes(const void *data, size_t size, TickType_t wait_ticks) {
  usb_console.max_wait = std::max(usb_console.max_wait, wait_ticks);
  if (usb_console.busy) return 0;
  usb_console.writes.emplace_back(static_cast<const char *>(data), size);
  return static_cast<int>(size);
}

void setUp(void) {
  frontend_runtime_shim::reset();
  httpd_mock_reset();
  mdns_mock_reset();
  esp_wifi_mock_reset();
  esphome::reset_mock_millis();
  esphome::reset_preference_store();
  esphome::global_preferences = nullptr;
  frontend_wifi = {};
  esphome::wifi::WiFiAP station;
  station.set_ssid("Mesh");
  frontend_wifi.set_sta(station);
  esphome::wifi::global_wifi_component = &frontend_wifi;
}

void tearDown(void) {}

void test_usb_console_writes_complete_lines_without_waiting_and_recovers_after_truncation(void) {
  usb_console = {};
  ::espectre::use_nonblocking_usb_log_output();
  TEST_ASSERT_TRUE(usb_console.sink != nullptr);
  emit_log("prefix ");
  emit_log("value %d", 42);
  TEST_ASSERT_TRUE(usb_console.writes.empty());
  emit_log("%s\n", LOG_ANSI_COLOR_RESET);
  TEST_ASSERT_EQUAL(1U, usb_console.writes.size());
  TEST_ASSERT_TRUE(usb_console.writes.back() == std::string("prefix value 42") + LOG_ANSI_COLOR_RESET + "\n");

  usb_console.busy = true;
  emit_log("drop while busy\n");
  usb_console.busy = false;
  const std::string long_message(1024, 'x');
  emit_log("%s", long_message.c_str());
  emit_log("discard this tail");
  emit_log("\n");
  TEST_ASSERT_EQUAL(2U, usb_console.writes.size());
  const auto &truncated = usb_console.writes.back();
  TEST_ASSERT_TRUE(truncated.size() > 1 && truncated.size() < long_message.size());
  TEST_ASSERT_EQUAL(long_message.substr(0, truncated.size() - 1) + "\n", truncated);

  emit_log("next line\n");
  TEST_ASSERT_EQUAL(3U, usb_console.writes.size());
  TEST_ASSERT_EQUAL_STRING("next line\n", usb_console.writes.back().c_str());
  TEST_ASSERT_EQUAL(0U, usb_console.max_wait);
}

void test_espectre_component_setup_uses_mock_runtime_snapshot(void) {
  frontend_runtime_shim::state.snapshot.threshold = 4.5f;

  ESpectreComponentProbe component;
  component.setup();

  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_listener != &component);
  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_instance);
  TEST_ASSERT_TRUE(component.runtime_.config().wifi_scan_results_managed_externally);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
  TEST_ASSERT_EQUAL_FLOAT(4.5f, component.get_threshold());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.start_calls);
}

void test_espectre_component_direct_api_can_be_disabled(void) {
  ESpectreComponentProbe component;
  component.set_direct_api(false);
  component.setup();

  TEST_ASSERT_FALSE(component.is_failed());
  TEST_ASSERT_EQUAL(0, g_httpd_mock.start_calls);
  TEST_ASSERT_FALSE(component.mdns_bootstrap_responder_.configured_.load());

  component.loop();

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);
  TEST_ASSERT_EQUAL(0, g_mdns_mock.service_add_call_count);
  TEST_ASSERT_EQUAL(0, g_mdns_mock.async_new_call_count);
}

void test_esphome_direct_advertises_custom_ports_without_answering_browser_bootstrap(void) {
  constexpr uint16_t default_port = ::espectre::ESPECTRE_DIRECT_HTTP_PORT;
  for (const uint16_t port : {default_port, uint16_t{62800}}) {
    ::espectre::MdnsDiscoveryService service;
    ::espectre::MdnsBootstrapResponder bootstrap;
    TEST_ASSERT_TRUE(esphome::espectre_direct::setup_browser_bootstrap(bootstrap, port));
    TEST_ASSERT_TRUE(esphome::espectre_direct::publish_direct_service(
        service, port, 0x0123456789abcdefULL, {{"device_id", "0123456789abcdef"}}));
    TEST_ASSERT_TRUE(service.service_enabled());
    TEST_ASSERT_EQUAL_STRING("_espectre", g_mdns_mock.service_type);
    TEST_ASSERT_EQUAL_STRING("_tcp", g_mdns_mock.service_proto);
    TEST_ASSERT_EQUAL(port, g_mdns_mock.service_port);
    (void) bootstrap.update(0x2a01a8c0U);
    TEST_ASSERT_EQUAL(port == default_port, bootstrap.active());
    bootstrap.shutdown();
    service.shutdown();
  }
}

void test_esphome_discovery_releases_deferred_http_request_on_ip_loss(void) {
  esp_netif_mock_reset();
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();

  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t request{};
  request.fd = -1;
  request.method = HTTP_GET;
  request.uri = "/espectre/v1/devices";
  auto discover = [&]() {
    for (int i = 0; i < g_httpd_mock.register_calls; ++i) {
      const auto &route = g_httpd_mock.registered_uris[i];
      if (route.method != request.method) continue;
      request.user_ctx = route.user_ctx;
      TEST_ASSERT_EQUAL(ESP_OK, route.handler(&request));
      break;
    }
    component.loop();
    TEST_ASSERT_TRUE(component.peer_discovery_.active());
  };
  discover();
  TEST_ASSERT_EQUAL(0, g_httpd_mock.async_complete_calls);

  // ESPHome keeps HTTP running while the station reconnects.
  const uint32_t ip = std::exchange(g_esp_netif_mock.ip_addr, 0U);
  component.loop();
  g_esp_netif_mock.ip_addr = ip;
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  TEST_ASSERT_EQUAL(1, g_httpd_mock.send_calls);
  const std::string rejection(reinterpret_cast<const char *>(g_httpd_mock.sent_payloads[0]),
                              g_httpd_mock.sent_lengths[0]);
  TEST_ASSERT_TRUE(rejection.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_TRUE(rejection.find("\"code\":\"unavailable\"") != std::string::npos);
  TEST_ASSERT_EQUAL(0U, component.direct_service_.diagnostics().queued_messages);

  // A late mDNS result cannot complete the cancelled request a second time.
  g_mdns_mock.async_get_results_finished = true;
  component.loop();
  TEST_ASSERT_FALSE(component.peer_discovery_.active());
  TEST_ASSERT_EQUAL(1, g_httpd_mock.async_complete_calls);
  discover();
  component.loop();
  TEST_ASSERT_EQUAL(2, g_httpd_mock.async_complete_calls);
  TEST_ASSERT_EQUAL(2, g_httpd_mock.send_calls);
  const std::string result(reinterpret_cast<const char *>(g_httpd_mock.sent_payloads[1]),
                           g_httpd_mock.sent_lengths[1]);
  TEST_ASSERT_TRUE(result.find("\"devices\":[") != std::string::npos);
}

void test_espectre_component_setup_marks_failed_when_runtime_setup_fails(void) {
  frontend_runtime_shim::state.setup_result = false;

  ESpectreComponentProbe component;
  component.setup();

  TEST_ASSERT_TRUE(component.is_failed());
}

void test_espectre_component_loop_and_destructor_forward_to_runtime(void) {
  {
    ESpectreComponentProbe component;
    component.setup();
    component.loop();
    TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);
  }

  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
}

void test_espectre_component_loop_does_not_poll_wifi_without_peer_discovery(void) {
  ESpectreComponentProbe component;
  component.setup();
  int wifi_snapshot_reads = 0;
  component.direct_bridge_.config_.wifi_snapshot_getter = [&wifi_snapshot_reads]() {
    wifi_snapshot_reads++;
    return DirectWifiSnapshot{};
  };

  component.loop();

  TEST_ASSERT_EQUAL(0, wifi_snapshot_reads);
  TEST_ASSERT_FALSE(component.peer_discovery_.wifi_ready_);
}

void test_espectre_component_direct_client_enables_live_telemetry(void) {
  ESpectreComponentProbe component;
  component.setup();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);

  component.direct_service_.notify_client_count_(1U);
  component.loop();
  component.loop();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);

  component.direct_service_.notify_client_count_(0U);
  component.loop();
  component.loop();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
}

void test_esphome_raw_destination_uses_shared_direct_contract(void) {
  struct Destination : public ESpectreRawDestinationText {
    using ESpectreRawDestinationText::control;
  } destination;
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  ESpectreComponentProbe component;
  ESpectreTrafficModeSelect source;
  esphome::text_sensor::TextSensor group;
  esphome::sensor::Sensor port;
  component.set_csi_traffic_multicast_group("239.4.5.6");
  auto &runtime = frontend_runtime_shim::state;
  runtime.override_config_on_setup = true;
  runtime.setup_config = component.runtime_.config();
  runtime.setup_config.device_id = derive_runtime_device_id();
  runtime.setup_config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  runtime.setup_config.csi_traffic_udp_port = 6100U;
  runtime.setup_config.traffic_generator_target_mac = "02:00:00:00:00:11";
  component.set_traffic_generator_mode_select(&source);
  component.set_multicast_group_sensor(&group);
  component.set_udp_port_sensor(&port);
  destination.set_parent(&component);
  component.set_raw_destination_text(&destination);
  component.setup();
  TEST_ASSERT_FALSE(component.is_failed());
  TEST_ASSERT_EQUAL_STRING("external", source.get_state().c_str());
  TEST_ASSERT_EQUAL_STRING("02:00:00:00:00:11", destination.state.c_str());
  TEST_ASSERT_EQUAL_STRING("239.4.5.6", group.state.c_str());
  TEST_ASSERT_EQUAL_FLOAT(6100.0f, port.get_state());
  const auto catalog = component.direct_bridge_.handle_request_(DirectRequest{"caps", "capabilities", "{}"});
  TEST_ASSERT_TRUE(catalog.find("\"traffic_generator_target_mac\":true") != std::string::npos);
  const auto result = component.direct_bridge_.handle_request_(DirectRequest{
      "raw", "update_sensing", R"({"traffic_generator_target_mac":"10:b4:1d:e8:ec:00"})"});
  TEST_ASSERT_TRUE(result.find("\"accepted\":true") != std::string::npos);
  const auto state = component.direct_bridge_.handle_request_(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(state.find("\"traffic_generator_target_mac\":\"10:b4:1d:e8:ec:00\"") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("10:b4:1d:e8:ec:00", destination.state.c_str());
  destination.control("auto");
  TEST_ASSERT_EQUAL_STRING("auto", destination.state.c_str());
  destination.control("invalid");
  TEST_ASSERT_EQUAL_STRING("auto", destination.state.c_str());
}

void test_esphome_sample_spacing_uses_shared_direct_contract(void) {
  frontend_runtime_shim::state.capabilities.supports_csi_sample_spacing = true;
  ESpectreComponentProbe component;
  component.setup();
  TEST_ASSERT_FALSE(component.is_failed());
  const auto catalog = component.direct_bridge_.handle_request_(DirectRequest{"caps", "capabilities", "{}"});
  TEST_ASSERT_TRUE(catalog.find("\"csi_sample_spacing\":true") != std::string::npos);
  const auto result = component.direct_bridge_.handle_request_(
      DirectRequest{"spacing", "update_sensing", R"({"csi_sample_spacing":"distinct"})"});
  TEST_ASSERT_TRUE(result.find("\"accepted\":true") != std::string::npos);
  const auto state = component.direct_bridge_.handle_request_(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(state.find("\"csi_sample_spacing\":\"distinct\"") != std::string::npos);
}

void test_espectre_component_raw_session_uses_shared_controller_and_recovers(void) {
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  TEST_ASSERT_FALSE(component.is_failed());
  TEST_ASSERT_EQUAL(espectre::ESPECTRE_DIRECT_HTTP_PORT, g_httpd_mock.last_config.server_port);

  const std::string capabilities = component.direct_bridge_.handle_request_(
      DirectRequest{"raw-capabilities", "capabilities", "{}"});
  TEST_ASSERT_TRUE(capabilities.find("\"csi\":true") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"endpoint\":\"/espectre/v1/csi\"") != std::string::npos);

  std::string message;
  TEST_ASSERT_TRUE(component.direct_service_.raw_session_requested_callback_(&message));
  TEST_ASSERT_TRUE(component.direct_service_.raw_diagnostics().active);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION,
                    component.runtime_.operation_state());

  const std::string busy = component.direct_bridge_.handle_request_(
      DirectRequest{"raw-busy", "update_sensing", "{\"enabled\":false}"});
  TEST_ASSERT_TRUE(busy.find("\"code\":\"busy_raw_collection\"") != std::string::npos);
  TEST_ASSERT_TRUE(component.runtime_.services_armed());

  TEST_ASSERT_TRUE(component.direct_service_.stop_raw_session(
      RawCsiStopReason::CHANNEL_CHANGED));
  TEST_ASSERT_FALSE(component.direct_service_.raw_diagnostics().active);
  component.loop();
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING,
                    component.runtime_.operation_state());
}

void test_esphome_direct_keeps_local_peer_with_long_friendly_name(void) {
  std::string friendly_name;
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  TEST_ASSERT_FALSE(component.is_failed());
  const std::string id = format_espectre_device_id(component.runtime_.config().device_id);
  const std::string generated = component.device_name_();
  // The Direct add-on reads ESPHome's friendly_name, which can exceed 63 bytes.
  component.direct_bridge_.config_.device_label_getter = [&friendly_name]() { return friendly_name; };
  g_mdns_mock.async_get_results_finished = true;
  component.peer_discovery_.set_wifi_ready(true);
  for (const size_t bytes : {46U, 47U, 63U, 64U, 120U}) {
    friendly_name.assign(bytes, 'x');
    component.direct_bridge_.publish_changes(FrontendCommandChange::DEVICE);
    PeerDiscoverySnapshot snapshot;
    TEST_ASSERT_TRUE(component.peer_discovery_.start([&](PeerDiscoverySnapshot result) {
      snapshot = std::move(result);
    }));
    component.peer_discovery_.loop();
    TEST_ASSERT_EQUAL(0U, snapshot.rejected_results);
    TEST_ASSERT_EQUAL(1U, snapshot.devices.size());
    const auto &self = snapshot.devices.front();
    TEST_ASSERT_EQUAL_STRING(id.c_str(), self.device_id.c_str());
    TEST_ASSERT_EQUAL_STRING(((bytes <= 46U ? friendly_name : "ESPectre") + " " + id).c_str(), self.instance.c_str());
    TEST_ASSERT_EQUAL_STRING((bytes <= 63U ? friendly_name : generated).c_str(), self.name.c_str());
  }
}

void test_esphome_direct_exposes_common_wifi_and_label_capabilities(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  TEST_ASSERT_FALSE(component.is_failed());
  const std::string device_id = format_espectre_device_id(component.runtime_.config().device_id);
  const std::string generated_name = espectre_device_name(component.runtime_.config().device_id, CONFIG_IDF_TARGET);
  TEST_ASSERT_EQUAL_STRING(generated_name.c_str(), component.device_name_().c_str());
  TEST_ASSERT_TRUE(component.device_label_().empty());
  TEST_ASSERT_EQUAL_STRING(generated_name.c_str(), component.display_name_().c_str());
  TEST_ASSERT_EQUAL_STRING(("ESPectre " + device_id).c_str(), component.mdns_instance_name_().c_str());
  TEST_ASSERT_EQUAL_STRING("espectre", component.peer_discovery_.local_candidate_.hostname.c_str());
  TEST_ASSERT_EQUAL_STRING(generated_name.c_str(), component.peer_discovery_.local_candidate_.name.c_str());
  TEST_ASSERT_EQUAL_STRING(("ESPectre " + device_id).c_str(),
                           component.peer_discovery_.local_candidate_.instance.c_str());

  const std::string default_info = component.direct_bridge_.handle_request_(
      DirectRequest{"default-info", "device", "{}"});
  TEST_ASSERT_TRUE(default_info.find("\"name\":\"" + generated_name + "\"") != std::string::npos);
  TEST_ASSERT_TRUE(default_info.find("\"label\":\"\"") != std::string::npos);

  const std::string capabilities = component.direct_bridge_.handle_request_(
      DirectRequest{"capabilities", "capabilities", "{}"});
  TEST_ASSERT_TRUE(capabilities.find("\"update_device\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"scan_wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"set_wifi_bssid\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"clear_wifi_bssid\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"devices\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"clear_wifi_credentials\"") == std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"update_mqtt\"") == std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"start_ota\"") == std::string::npos);

  const std::string scan = component.direct_bridge_.handle_request_(
      DirectRequest{"scan", "scan_wifi", "{}"});
  const std::string pin = component.direct_bridge_.handle_request_(
      DirectRequest{"pin", "set_wifi_bssid", "{\"bssid\":\"E6:FA:C4:20:19:DE\"}"});
  TEST_ASSERT_TRUE(pin.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(component.wifi_bssid_pin_.empty());
  complete_wifi_bssid_reconnect(&component, "E6:FA:C4:20:19:DE");
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", component.wifi_bssid_pin_.c_str());
  const std::string unpin = component.direct_bridge_.handle_request_(
      DirectRequest{"unpin", "clear_wifi_bssid", "{}"});
  complete_wifi_bssid_reconnect(&component, "11:22:33:44:55:66");
  const std::string credential_reset = component.direct_bridge_.handle_request_(
      DirectRequest{"reset", "clear_wifi_credentials", "{}"});
  TEST_ASSERT_TRUE(scan.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(pin.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(unpin.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(component.wifi_bssid_pin_.empty());
  TEST_ASSERT_TRUE(credential_reset.find("\"code\":\"unsupported\"") != std::string::npos);

  const std::string label = component.direct_bridge_.handle_request_(
      DirectRequest{"label", "update_device", "{\"label\":\"Kitchen ESPHome\"}"});
  TEST_ASSERT_TRUE(label.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING(generated_name.c_str(), component.device_name_().c_str());
  TEST_ASSERT_EQUAL_STRING("Kitchen ESPHome", component.device_label_().c_str());
  TEST_ASSERT_EQUAL_STRING("Kitchen ESPHome", component.display_name_().c_str());
  const std::string info = component.direct_bridge_.handle_request_(
      DirectRequest{"", "device", "{}", "/espectre/v1/device", "GET"});
  const std::string config = component.direct_bridge_.handle_request_(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(info.find("\"label\":\"Kitchen ESPHome\"") != std::string::npos);
  TEST_ASSERT_TRUE(config.find("Kitchen ESPHome") == std::string::npos);

  const std::string cleared = component.direct_bridge_.handle_request_(
      DirectRequest{"clear-label", "update_device", "{\"label\":\"\"}"});
  TEST_ASSERT_TRUE(cleared.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(component.device_label_().empty());
  TEST_ASSERT_EQUAL_STRING(generated_name.c_str(), component.display_name_().c_str());
}

void test_wifi_bssid_pin_applies_config_during_station_reassociation(void) {
  std::memcpy(g_esp_wifi_mock.current_config.sta.ssid, "MatterLab", 9U);
  std::string message;
  bool station_transition_started = false;

  TEST_ASSERT_TRUE(espectre::apply_wifi_bssid_pin(
      "AA:BB:CC:DD:EE:FF", &message, &station_transition_started));
  TEST_ASSERT_TRUE(station_transition_started);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.get_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.deinit_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.init_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_storage_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_mode_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.bssid_set);
  TEST_ASSERT_EQUAL_UINT8(0xAA, g_esp_wifi_mock.current_config.sta.bssid[0]);
  TEST_ASSERT_EQUAL_UINT8(0xFF, g_esp_wifi_mock.current_config.sta.bssid[5]);
}

void test_wifi_bssid_pin_reports_disconnect_failure(void) {
  std::memcpy(g_esp_wifi_mock.current_config.sta.ssid, "MatterLab", 9U);
  g_esp_wifi_mock.disconnect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.disconnect_result_count = 1;
  std::string message;
  bool station_transition_started = false;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "AA:BB:CC:DD:EE:FF", &message, &station_transition_started));
  TEST_ASSERT_FALSE(station_transition_started);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.deinit_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(message.find("disconnecting the station") != std::string::npos);
}

void test_wifi_bssid_pin_reports_no_transition_when_config_cannot_be_read(void) {
  g_esp_wifi_mock.get_config_result = ESP_FAIL;
  std::string message;
  bool station_transition_started = true;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "AA:BB:CC:DD:EE:FF", &message, &station_transition_started));
  TEST_ASSERT_FALSE(station_transition_started);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
}

void test_wifi_bssid_pin_rejects_invalid_input_before_reading_station_config(void) {
  std::string message;
  bool station_transition_started = true;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "not-a-bssid", &message, &station_transition_started));
  TEST_ASSERT_FALSE(station_transition_started);
  TEST_ASSERT_EQUAL_STRING("BSSID must contain six hexadecimal octets", message.c_str());
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.get_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
}

void test_wifi_bssid_pin_restarts_original_config_when_update_fails(void) {
  wifi_config_t original{};
  std::memcpy(original.sta.ssid, "MatterLab", 9U);
  original.sta.bssid_set = true;
  original.sta.bssid[0] = 0x11U;
  original.sta.bssid[5] = 0x66U;
  g_esp_wifi_mock.current_config = original;
  g_esp_wifi_mock.set_config_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_config_result_count = 1;
  std::string message;
  bool station_transition_started = false;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "AA:BB:CC:DD:EE:FF", &message, &station_transition_started));
  TEST_ASSERT_TRUE(station_transition_started);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, std::memcmp(&original, &g_esp_wifi_mock.current_config, sizeof(original)));
  TEST_ASSERT_TRUE(message.find("previous station association restarted") != std::string::npos);
}

void test_wifi_bssid_pin_restores_original_config_when_candidate_connect_fails(void) {
  wifi_config_t original{};
  std::memcpy(original.sta.ssid, "MatterLab", 9U);
  original.sta.bssid_set = true;
  original.sta.bssid[0] = 0x11U;
  original.sta.bssid[5] = 0x66U;
  g_esp_wifi_mock.current_config = original;
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.connect_results[1] = ESP_OK;
  g_esp_wifi_mock.connect_result_count = 2;
  std::string message;
  bool station_transition_started = false;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "AA:BB:CC:DD:EE:FF", &message, &station_transition_started));
  TEST_ASSERT_TRUE(station_transition_started);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, std::memcmp(&original, &g_esp_wifi_mock.current_config, sizeof(original)));
  TEST_ASSERT_TRUE(message.find("previous station association restarted") != std::string::npos);
}

void test_wifi_bssid_pin_rollback_restores_current_config_when_connect_fails(void) {
  wifi_config_t candidate{};
  std::memcpy(candidate.sta.ssid, "MatterLab", 9U);
  candidate.sta.bssid_set = true;
  candidate.sta.bssid[0] = 0xAAU;
  candidate.sta.bssid[5] = 0xFFU;
  g_esp_wifi_mock.current_config = candidate;
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.connect_results[1] = ESP_OK;
  g_esp_wifi_mock.connect_result_count = 2;
  std::string message;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "11:22:33:44:55:66", &message, nullptr));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.bssid_set);
  TEST_ASSERT_EQUAL_UINT8(0xAA, g_esp_wifi_mock.current_config.sta.bssid[0]);
  TEST_ASSERT_EQUAL_UINT8(0xFF, g_esp_wifi_mock.current_config.sta.bssid[5]);
}

void test_wifi_bssid_pin_rollback_restarts_current_config_when_update_fails(void) {
  wifi_config_t candidate{};
  std::memcpy(candidate.sta.ssid, "MatterLab", 9U);
  candidate.sta.bssid_set = true;
  candidate.sta.bssid[0] = 0xAAU;
  candidate.sta.bssid[5] = 0xFFU;
  g_esp_wifi_mock.current_config = candidate;
  g_esp_wifi_mock.set_config_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_config_result_count = 1;
  std::string message;

  TEST_ASSERT_FALSE(espectre::apply_wifi_bssid_pin(
      "11:22:33:44:55:66", &message, nullptr));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, std::memcmp(&candidate,
                                  &g_esp_wifi_mock.current_config,
                                  sizeof(candidate)));
}

void test_espectre_component_publishes_cached_csi_diagnostics_on_demand(void) {
  ESpectreComponentProbe component;
  esphome::sensor::Sensor generator_rate;
  esphome::sensor::Sensor traffic_rx_rate;
  esphome::sensor::Sensor traffic_rate;
  esphome::sensor::Sensor callback_rate;
  esphome::sensor::Sensor accepted_rate;
  esphome::sensor::Sensor admitted_rate;
  esphome::sensor::Sensor filtered_rate;
  esphome::sensor::Sensor missing_rate;
  esphome::sensor::Sensor excess_rate;
  esphome::sensor::Sensor stale_rate;
  esphome::sensor::Sensor out_of_order_rate;
  esphome::sensor::Sensor occupancy;
  esphome::sensor::Sensor channel;
  esphome::sensor::Sensor rssi;
  component.set_generator_rate_sensor(&generator_rate);
  component.set_traffic_rx_rate_sensor(&traffic_rx_rate);
  component.set_traffic_rate_sensor(&traffic_rate);
  component.set_csi_callback_rate_sensor(&callback_rate);
  component.set_csi_accepted_rate_sensor(&accepted_rate);
  component.set_csi_admitted_rate_sensor(&admitted_rate);
  component.set_csi_filtered_rate_sensor(&filtered_rate);
  component.set_csi_missing_rate_sensor(&missing_rate);
  component.set_csi_excess_rate_sensor(&excess_rate);
  component.set_csi_stale_rate_sensor(&stale_rate);
  component.set_csi_out_of_order_rate_sensor(&out_of_order_rate);
  component.set_csi_occupancy_sensor(&occupancy);
  component.set_wifi_channel_sensor(&channel);
  component.set_wifi_rssi_sensor(&rssi);
  frontend_runtime_shim::state.diagnostics.link.channel = 8U;
  frontend_runtime_shim::state.diagnostics.link.rssi_dbm = -60;
  frontend_runtime_shim::state.diagnostics.traffic.generator_packets_total = 100U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 100U;
  frontend_runtime_shim::state.diagnostics.csi.accepted_total = 90U;
  frontend_runtime_shim::state.diagnostics.csi.admitted_total = 80U;
  frontend_runtime_shim::state.diagnostics.csi.filtered_total = 10U;
  frontend_runtime_shim::state.diagnostics.csi.pending_frame_drops_total = 5U;
  frontend_runtime_shim::state.diagnostics.csi.missing_slots_total = 20U;
  frontend_runtime_shim::state.diagnostics.csi.excess_total = 10U;
  frontend_runtime_shim::state.diagnostics.csi.stale_total = 2U;
  frontend_runtime_shim::state.diagnostics.csi.out_of_order_total = 1U;
  frontend_runtime_shim::state.diagnostics.csi.occupancy_slots = 80U;
  frontend_runtime_shim::state.diagnostics.csi.window_slots = 100U;
  component.setup();
  RuntimeSnapshot snapshot;
  snapshot.ready_to_publish = true;

  TEST_ASSERT_FALSE(traffic_rate.has_state());
  TEST_ASSERT_FALSE(channel.has_state());
  TEST_ASSERT_FALSE(rssi.has_state());

  frontend_runtime_shim::state.diagnostics.link.channel = 10U;
  frontend_runtime_shim::state.diagnostics.link.rssi_dbm = -55;
  frontend_runtime_shim::state.diagnostics.traffic.generator_packets_total = 600U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 580U;
  frontend_runtime_shim::state.diagnostics.csi.accepted_total = 540U;
  frontend_runtime_shim::state.diagnostics.csi.admitted_total = 480U;
  frontend_runtime_shim::state.diagnostics.csi.filtered_total = 40U;
  frontend_runtime_shim::state.diagnostics.csi.pending_frame_drops_total = 15U;
  frontend_runtime_shim::state.diagnostics.csi.missing_slots_total = 120U;
  frontend_runtime_shim::state.diagnostics.csi.excess_total = 60U;
  frontend_runtime_shim::state.diagnostics.csi.stale_total = 7U;
  frontend_runtime_shim::state.diagnostics.csi.out_of_order_total = 3U;
  frontend_runtime_shim::state.diagnostics.csi.occupancy_slots = 85U;
  RuntimeDiagnosticsSample &sample = frontend_runtime_shim::state.diagnostics_sample;
  sample.generator_pps = 0.0f;
  sample.traffic_rx_pps = 120.0f;
  sample.traffic_tx_pps = 100.0f;
  sample.csi_callback_pps = 96.0f;
  sample.csi_accepted_pps = 90.0f;
  sample.csi_admitted_pps = 80.0f;
  sample.csi_filtered_pps = 6.0f;
  sample.csi_pending_frame_drop_pps = 2.0f;
  sample.csi_missing_slots_pps = 20.0f;
  sample.csi_excess_pps = 10.0f;
  sample.csi_stale_pps = 1.0f;
  sample.csi_out_of_order_pps = 0.4f;
  sample.csi_occupancy_ratio = 0.85f;
  sample.wifi_channel = 10U;
  sample.wifi_rssi_dbm = -55;
  esphome::advance_mock_millis(5000U);
  component.on_periodic_update(snapshot, 100U);

  TEST_ASSERT_FALSE(traffic_rate.has_state());
  TEST_ASSERT_FALSE(channel.has_state());
  const std::string direct_diagnostics = component.direct_bridge_.handle_request_(
      DirectRequest{"diagnostics", "read_diagnostics", R"({"fields":["*"]})"});
  TEST_ASSERT_TRUE(direct_diagnostics.find("\"traffic_tx_pps\":100") != std::string::npos);
  TEST_ASSERT_TRUE(direct_diagnostics.find("\"csi_callback_pps\":96") != std::string::npos);
  TEST_ASSERT_TRUE(direct_diagnostics.find("\"csi_pending_frame_drops_total\":15") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(direct_diagnostics.find("\"csi_pending_frame_drop_pps\":2") !=
                   std::string::npos);

  DiagnosticsButtonProbe diagnostics_button;
  diagnostics_button.press_action();
  TEST_ASSERT_FALSE(traffic_rate.has_state());
  diagnostics_button.set_parent(&component);
  diagnostics_button.press_action();

  TEST_ASSERT_EQUAL_FLOAT(100.0f, traffic_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, generator_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(120.0f, traffic_rx_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(96.0f, callback_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(90.0f, accepted_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(80.0f, admitted_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(6.0f, filtered_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(20.0f, missing_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(10.0f, excess_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(1.0f, stale_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(0.4f, out_of_order_rate.get_state());
  TEST_ASSERT_EQUAL_FLOAT(85.0f, occupancy.get_state());
  TEST_ASSERT_EQUAL_FLOAT(10.0f, channel.get_state());
  TEST_ASSERT_EQUAL_FLOAT(-55.0f, rssi.get_state());
}

void test_espectre_component_configuration_setters_update_runtime_config(void) {
  ESpectreComponentProbe component;
  esphome::sensor::Sensor movement_sensor;
  esphome::binary_sensor::BinarySensor binary_sensor;
  ThresholdNumberProbe threshold_number;
  MotionHitsNumberProbe motion_on_hits_number;
  MotionHitsNumberProbe motion_off_hits_number;
  SensingSwitchProbe sensing_switch;

  component.set_segmentation_window_size_ms(1500);
  component.set_direct_api(false);
  component.set_csi_target_pps(94);
  component.set_traffic_generator_mode("external");
  TEST_ASSERT_TRUE(component.runtime_.config().traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  component.set_traffic_generator_mode("dns_tcp");
  TEST_ASSERT_TRUE(component.runtime_.config().traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);
  component.set_traffic_generator_mode("ping");
  TEST_ASSERT_TRUE(component.runtime_.config().traffic_generator_mode == TrafficGeneratorMode::PING);
  component.set_detection_algorithm("high_accuracy");

  TEST_ASSERT_FALSE(component.direct_api_enabled_);
  TEST_ASSERT_TRUE(component.runtime_.config().detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          runtime_effective_threshold(component.runtime_.config().detection_algorithm,
                                                      component.runtime_.config().threshold));
  component.set_detection_algorithm("lightweight");
  TEST_ASSERT_TRUE(component.runtime_.config().detection_algorithm == DetectionAlgorithm::LIGHTWEIGHT);
  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::LIGHTWEIGHT),
                          runtime_effective_threshold(component.runtime_.config().detection_algorithm,
                                                      component.runtime_.config().threshold));
  component.set_evaluation_interval_ms(500);
  component.set_motion_on_hits(4);
  component.set_motion_off_hits(5);
  component.set_lowpass_enabled(true);
  component.set_lowpass_cutoff(8.5f);
  component.set_hampel_enabled(false);
  component.set_hampel_window(9);
  component.set_hampel_threshold(4.5f);
  component.set_movement_sensor(&movement_sensor);
  component.set_motion_binary_sensor(&binary_sensor);
  component.set_threshold_number(&threshold_number);
  component.set_motion_on_hits_number(&motion_on_hits_number);
  component.set_motion_off_hits_number(&motion_off_hits_number);
  component.set_sensing_switch(&sensing_switch);

  component.set_traffic_generator_mode("dns");
  component.set_detection_algorithm("high_accuracy");

  TEST_ASSERT_EQUAL_FLOAT(runtime_default_threshold(DetectionAlgorithm::HIGH_ACCURACY),
                          runtime_effective_threshold(component.runtime_.config().detection_algorithm,
                                                      component.runtime_.config().threshold));
  TEST_ASSERT_EQUAL(1500U, component.runtime_.config().window_size_ms);
  TEST_ASSERT_EQUAL(94, component.runtime_.config().csi_target_pps);
  TEST_ASSERT_TRUE(component.runtime_.config().traffic_generator_mode == TrafficGeneratorMode::DNS);
  TEST_ASSERT_TRUE(component.runtime_.config().detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_EQUAL(500, component.runtime_.config().evaluation_interval_ms);
  TEST_ASSERT_EQUAL(4, component.runtime_.config().motion_on_hits);
  TEST_ASSERT_EQUAL(5, component.runtime_.config().motion_off_hits);
  TEST_ASSERT_TRUE(component.runtime_.config().lowpass_enabled);
  TEST_ASSERT_EQUAL_FLOAT(8.5f, component.runtime_.config().lowpass_cutoff);
  TEST_ASSERT_FALSE(component.runtime_.config().hampel_enabled);
  TEST_ASSERT_EQUAL(9, component.runtime_.config().hampel_window);
  TEST_ASSERT_EQUAL_FLOAT(4.5f, component.runtime_.config().hampel_threshold);
  TEST_ASSERT_TRUE(component.sensor_publisher_.has_movement_sensor());
  TEST_ASSERT_TRUE(component.sensor_publisher_.has_motion_binary_sensor());
  TEST_ASSERT_EQUAL_FLOAT(275.0f, component.get_setup_priority());
}

void test_threshold_number_behaviors_cover_parent_and_no_parent_paths(void) {
  ESpectreComponentProbe component;
  component.setup();
  ThresholdNumberProbe number;

  number.setup();
  number.dump_config();
  number.control(1.25f);
  number.republish_state();
  TEST_ASSERT_FALSE(number.has_state());

  number.set_parent(&component);
  number.control(0.625f);
  TEST_ASSERT_EQUAL_FLOAT(0.625f, component.get_threshold());
  component.set_threshold_runtime(0.375f);
  number.republish_state();

  TEST_ASSERT_EQUAL_FLOAT(0.375f, component.get_threshold());
  TEST_ASSERT_TRUE(number.has_state());
  TEST_ASSERT_EQUAL_FLOAT(0.375f, number.get_state());
}

void test_entity_commands_validate_parameters_before_runtime_callbacks(void) {
  ESpectreComponentProbe component{20U};
  component.setup();
  const int threshold_calls = frontend_runtime_shim::state.set_threshold_calls;
  const int motion_calls = frontend_runtime_shim::state.set_motion_hits_calls;
  const int detector_calls = frontend_runtime_shim::state.set_detector_calls;
  TEST_ASSERT_FALSE(component.set_threshold_runtime(-0.1f));
  TEST_ASSERT_FALSE(component.set_threshold_runtime(1.1f));
  TEST_ASSERT_FALSE(component.set_motion_hits_runtime(0U, 1U));
  TEST_ASSERT_FALSE(component.set_motion_hits_runtime(1U, 0U));
  TEST_ASSERT_FALSE(component.set_motion_hits_runtime(21U, 1U));
  TEST_ASSERT_FALSE(component.set_motion_hits_runtime(1U, 21U));
  TEST_ASSERT_FALSE(component.set_detection_algorithm_runtime("invalid"));
  TEST_ASSERT_EQUAL(threshold_calls, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL(motion_calls, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL(detector_calls, frontend_runtime_shim::state.set_detector_calls);
}

void test_motion_hits_number_behaviors_cover_parent_and_no_parent_paths(void) {
  ESpectreComponentProbe component{255U};
  MotionHitsNumberProbe motion_on_number;
  MotionHitsNumberProbe motion_off_number;

  motion_on_number.set_motion_on(true);
  motion_off_number.set_motion_on(false);
  motion_on_number.control(6.0f);
  motion_off_number.republish_state();
  TEST_ASSERT_FALSE(motion_on_number.has_state());
  TEST_ASSERT_FALSE(motion_off_number.has_state());

  component.setup();
  motion_on_number.set_parent(&component);
  motion_off_number.set_parent(&component);
  component.set_motion_on_hits_number(&motion_on_number);
  component.set_motion_off_hits_number(&motion_off_number);

  TEST_ASSERT_EQUAL_UINT8(255U, component.get_motion_hits_max());
  motion_on_number.control(256.0f);
  motion_on_number.control(257.0f);
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_motion_hits_calls);
  motion_on_number.control(255.0f);
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(255U, frontend_runtime_shim::state.last_motion_on_hits);

  motion_off_number.control(4.0f);
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(4U, frontend_runtime_shim::state.last_motion_off_hits);
  motion_off_number.control(255.0f);
  TEST_ASSERT_EQUAL(3, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(255U, frontend_runtime_shim::state.last_motion_off_hits);

  motion_on_number.republish_state();
  motion_off_number.republish_state();
  TEST_ASSERT_TRUE(motion_on_number.has_state());
  TEST_ASSERT_TRUE(motion_off_number.has_state());
  TEST_ASSERT_EQUAL_FLOAT(component.get_motion_on_hits(), motion_on_number.get_state());
  TEST_ASSERT_EQUAL_FLOAT(component.get_motion_off_hits(), motion_off_number.get_state());
}

void test_sensing_switch_and_recalibrate_button_use_the_command_engine(void) {
  ESpectreComponentProbe component;
  frontend_runtime_shim::state.capabilities.supports_manual_recalibration = true;
  component.setup();

  SensingSwitchProbe sensing_switch;
  sensing_switch.dump_config();
  sensing_switch.write_state(false);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);

  sensing_switch.set_parent(&component);
  component.set_sensing_switch(&sensing_switch);
  sensing_switch.write_state(false);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_FALSE(sensing_switch.state);
  sensing_switch.write_state(true);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_TRUE(sensing_switch.state);

  RecalibrateButtonProbe recalibrate_button;
  recalibrate_button.dump_config();
  recalibrate_button.press_action();
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.trigger_recalibration_calls);
  recalibrate_button.set_parent(&component);
  recalibrate_button.press_action();
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.trigger_recalibration_calls);
}

void test_sensing_switch_initial_state_matches_runtime(void) {
  for (bool direct_api : {true, false}) {
    for (bool armed : {true, false}) {
      ESpectreComponentProbe component;
      SensingSwitchProbe sensing_switch;
      sensing_switch.set_parent(&component);
      component.set_sensing_switch(&sensing_switch);
      component.set_direct_api(direct_api);
      component.runtime_.set_services_armed(armed);

      component.setup();

      TEST_ASSERT_FALSE(component.is_failed());
      TEST_ASSERT_EQUAL(armed, component.is_sensing_enabled());
      TEST_ASSERT_EQUAL(armed, sensing_switch.state);
    }
  }
}

void test_motion_is_initialized_when_sensing_becomes_ready(void) {
  for (bool direct_api : {true, false}) {
    for (MotionState initial : {MotionState::IDLE, MotionState::MOTION}) {
      frontend_runtime_shim::reset();
      auto &backend = frontend_runtime_shim::state;
      esphome::binary_sensor::BinarySensor motion;
      ESpectreComponent component;
      component.set_direct_api(direct_api);
      component.set_motion_binary_sensor(&motion);
      component.setup();
      TEST_ASSERT_FALSE(component.is_failed());

      // The controller derives readiness from the backend snapshot after each loop.
      auto update = [&](bool ready, MotionState state, bool motion_changed = false) {
        backend.snapshot.ready_to_publish = ready;
        backend.snapshot.motion_state = state;
        backend.apply_snapshot_on_next_loop = true;
        backend.emit_motion_on_next_loop = motion_changed;
        component.loop();
      };

      update(false, initial);
      TEST_ASSERT_FALSE(motion.has_state());
      update(true, initial);
      TEST_ASSERT_TRUE(motion.has_state());
      TEST_ASSERT_EQUAL(initial == MotionState::MOTION, motion.get_state());

      update(false, initial);
      update(true, initial);
      TEST_ASSERT_EQUAL(1, motion.get_publish_count());

      // A real transition can arrive before the readiness callback in the same loop.
      const auto changed = initial == MotionState::IDLE ? MotionState::MOTION : MotionState::IDLE;
      update(false, initial);
      update(true, changed, true);
      TEST_ASSERT_EQUAL(changed == MotionState::MOTION, motion.get_state());
      TEST_ASSERT_EQUAL(2, motion.get_publish_count());

      // A reset during a gap can also change the state without sending an event.
      update(false, changed);
      update(true, initial);
      TEST_ASSERT_EQUAL(initial == MotionState::MOTION, motion.get_state());
      TEST_ASSERT_EQUAL(3, motion.get_publish_count());
    }
  }
}

void test_motion_reset_is_published_when_runtime_is_not_ready(void) {
  for (bool drain_motion_first : {true, false}) {
    ESpectreComponentProbe component;
    esphome::binary_sensor::BinarySensor motion_sensor;
    component.set_motion_binary_sensor(&motion_sensor);
    component.setup();

    RuntimeSnapshot snapshot{};
    snapshot.ready_to_publish = true;
    snapshot.motion_state = MotionState::MOTION;
    component.on_motion_state_changed(snapshot);
    if (drain_motion_first) {
      component.loop();
      TEST_ASSERT_TRUE(motion_sensor.get_state());
    }

    // Disarming sensing and restarting CSI both emit this reset snapshot.
    snapshot.ready_to_publish = false;
    snapshot.motion_state = MotionState::IDLE;
    component.on_motion_state_changed(snapshot);
    component.loop();

    TEST_ASSERT_TRUE(motion_sensor.has_state());
    TEST_ASSERT_FALSE(motion_sensor.get_state());
  }
}

void test_detector_select_switches_and_republishes_runtime_state(void) {
  ESpectreComponentProbe component;
  component.set_detection_algorithm("lightweight");
  component.setup();
  DetectorSelectProbe detector_select;
  ThresholdNumberProbe threshold_number;
  detector_select.set_parent(&component);
  component.set_detector_select(&detector_select);
  component.set_threshold_number(&threshold_number);

  detector_select.control("high_accuracy");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_detector_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_detector == DetectionAlgorithm::HIGH_ACCURACY);
  detector_select.republish_state();
  TEST_ASSERT_EQUAL_STRING("high_accuracy", detector_select.get_state().c_str());

  RuntimeSnapshot snapshot = component.runtime_.snapshot();
  snapshot.detector_name = "lightweight";
  snapshot.threshold = RUNTIME_THRESHOLD_DEFAULT;
  frontend_runtime_shim::state.last_listener->on_detector_changed(snapshot);
  TEST_ASSERT_EQUAL_STRING("lightweight", detector_select.get_state().c_str());
  TEST_ASSERT_EQUAL_FLOAT(LIGHTWEIGHT_MAX_THRESHOLD, threshold_number.traits.get_max_value());
}

void test_traffic_mode_selects_switch_and_republish_runtime_state(void) {
  ESpectreComponentProbe component;
  component.setup();

  TrafficModeSelectProbe generator_mode_select;
  generator_mode_select.set_parent(&component);
  component.set_traffic_generator_mode_select(&generator_mode_select);

  generator_mode_select.control("external");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  generator_mode_select.republish_state();
  TEST_ASSERT_EQUAL_STRING("external", generator_mode_select.get_state().c_str());

  generator_mode_select.control("dns_tcp");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);
  generator_mode_select.republish_state();
  TEST_ASSERT_EQUAL_STRING("dns_tcp", generator_mode_select.get_state().c_str());
}

void test_sample_spacing_select_switches_and_republishes_runtime_state(void) {
  frontend_runtime_shim::state.capabilities.supports_csi_sample_spacing = true;
  ESpectreComponentProbe component;
  component.set_csi_sample_spacing("distinct");
  component.setup();

  SampleSpacingSelectProbe spacing_select;
  spacing_select.set_parent(&component);
  component.set_csi_sample_spacing_select(&spacing_select);

  RuntimeSnapshot ready_snapshot{};
  ready_snapshot.ready_to_publish = true;
  frontend_runtime_shim::state.last_listener->on_periodic_update(ready_snapshot, 0U);
  TEST_ASSERT_EQUAL_STRING("distinct", spacing_select.get_state().c_str());

  spacing_select.control("half_slot");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_csi_sample_spacing_calls);
  TEST_ASSERT_TRUE(component.runtime_.config().csi_sample_spacing == TemporalCsiSpacing::HALF_SLOT);
  TEST_ASSERT_EQUAL_STRING("half_slot", spacing_select.get_state().c_str());

  // A rejected value restores the select to the runtime value.
  spacing_select.control("quarter_slot");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_csi_sample_spacing_calls);
  TEST_ASSERT_EQUAL_STRING("half_slot", spacing_select.get_state().c_str());

  // A command from another path also reaches the select.
  TEST_ASSERT_TRUE(component.set_csi_sample_spacing_runtime("distinct"));
  TEST_ASSERT_EQUAL_STRING("distinct", spacing_select.get_state().c_str());
}

void test_calibration_events_precede_synchronous_esphome_automations(void) {
  ESpectreComponentProbe component;
  esphome::binary_sensor::BinarySensor calibration;
  component.set_calibration_active_sensor(&calibration);
  component.setup();

  httpd_mock_set_header("Origin", "https://espectre.dev");
  httpd_req_t request{};
  request.fd = 11;
  request.method = HTTP_GET;
  request.uri = espectre::ESPECTRE_DIRECT_HTTP_EVENTS_ENDPOINT;
  for (int i = 0; i < g_httpd_mock.register_calls; ++i) {
    const auto &route = g_httpd_mock.registered_uris[i];
    if (route.method != request.method) continue;
    request.user_ctx = route.user_ctx;
    TEST_ASSERT_EQUAL(ESP_OK, route.handler(&request));
    break;
  }
  auto &service = component.direct_service_;
  TEST_ASSERT_EQUAL(1U, service.event_client_count());
  service.loop();

  // An automation triggered by the entity can synchronously change the runtime.
  calibration.add_on_state_callback([&](bool active) {
    TEST_ASSERT_TRUE(component.runtime_.set_threshold(active ? 0.3f : 0.7f));
  });
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot.calibration_id = 7U;
  backend.snapshot.calibration_reason = espectre::CalibrationReason::MANUAL;
  for (const bool active : {true, false}) {
    const int next = g_httpd_mock.send_calls;
    backend.snapshot.threshold = active ? 0.4f : 0.6f;
    backend.calibrating = backend.snapshot.calibrating = active;
    backend.snapshot.calibration_result = active ? espectre::CalibrationResult::RUNNING
                                                  : espectre::CalibrationResult::SUCCESS;
    backend.apply_snapshot_on_next_loop = true;
    backend.last_instance->loop();
    if (active) backend.last_listener->on_calibration_started(backend.snapshot);
    else backend.last_listener->on_calibration_finished(backend.snapshot, true);
    TEST_ASSERT_EQUAL_FLOAT(active ? 0.3f : 0.7f, component.get_threshold());
    service.loop();
    TEST_ASSERT_EQUAL(next + 1, g_httpd_mock.send_calls);
    const std::string frame(reinterpret_cast<const char *>(g_httpd_mock.sent_payloads[next]),
                            g_httpd_mock.sent_lengths[next]);
    TEST_ASSERT_TRUE(frame.find("event: sensing") != std::string::npos);
    TEST_ASSERT_TRUE(frame.find(R"("calibration_id":7,)") != std::string::npos);
    TEST_ASSERT_TRUE(frame.find(active ? R"("calibration_result":"running")"
                                       : R"("calibration_result":"success")") != std::string::npos);
    TEST_ASSERT_TRUE(frame.find(active ? R"("threshold":0.4)" : R"("threshold":0.6)") != std::string::npos);
  }
}

void test_motion_threshold_and_calibration_callbacks_publish_expected_state(void) {
  ESpectreComponentProbe component;
  esphome::sensor::Sensor movement_sensor;
  esphome::binary_sensor::BinarySensor binary_sensor;
  esphome::binary_sensor::BinarySensor calibration_active_sensor;
  ThresholdNumberProbe threshold_number;

  threshold_number.set_parent(&component);
  component.set_threshold_number(&threshold_number);
  component.set_calibration_active_sensor(&calibration_active_sensor);
  component.set_movement_sensor(&movement_sensor);
  component.set_motion_binary_sensor(&binary_sensor);
  component.setup();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);
  component.set_threshold_runtime(5.5f);

  component.threshold_republished_ = true;

  RuntimeSnapshot idle_snapshot{};
  idle_snapshot.ready_to_publish = false;
  idle_snapshot.motion_state = MotionState::IDLE;
  frontend_runtime_shim::state.last_listener->on_motion_state_changed(idle_snapshot);
  TEST_ASSERT_FALSE(component.threshold_republished_);
  TEST_ASSERT_FALSE(binary_sensor.has_state());
  frontend_runtime_shim::state.last_listener->on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(7.25f, 5.5f));
  TEST_ASSERT_EQUAL(0, movement_sensor.get_publish_count());

  RuntimeSnapshot motion_snapshot{};
  motion_snapshot.ready_to_publish = true;
  motion_snapshot.motion_state = MotionState::MOTION;
  motion_snapshot.threshold = 5.5f;
  motion_snapshot.movement_metric = 7.25f;
  frontend_runtime_shim::state.last_listener->on_motion_state_changed(motion_snapshot);
  TEST_ASSERT_FALSE(binary_sensor.has_state());
  TEST_ASSERT_EQUAL(0, movement_sensor.get_publish_count());

  frontend_runtime_shim::state.last_listener->on_periodic_update(idle_snapshot, 42);
  TEST_ASSERT_EQUAL(0, movement_sensor.get_publish_count());

  frontend_runtime_shim::state.last_listener->on_periodic_update(motion_snapshot, 42);
  frontend_runtime_shim::state.last_listener->on_periodic_update(motion_snapshot, 42);
  TEST_ASSERT_TRUE(threshold_number.has_state());
  TEST_ASSERT_EQUAL_FLOAT(5.5f, threshold_number.get_state());
  TEST_ASSERT_EQUAL(2, threshold_number.get_publish_count());
  TEST_ASSERT_EQUAL(0, movement_sensor.get_publish_count());

  frontend_runtime_shim::state.last_listener->on_live_telemetry(motion_snapshot);
  TEST_ASSERT_EQUAL(0, movement_sensor.get_publish_count());
  component.loop();
  TEST_ASSERT_EQUAL(1, movement_sensor.get_publish_count());
  TEST_ASSERT_EQUAL_FLOAT(7.25f, movement_sensor.get_state());
  TEST_ASSERT_EQUAL(2, binary_sensor.get_publish_count());
  TEST_ASSERT_TRUE(binary_sensor.get_state());

  RuntimeSnapshot threshold_snapshot = motion_snapshot;
  threshold_snapshot.threshold = 6.75f;
  frontend_runtime_shim::state.last_listener->on_threshold_changed(threshold_snapshot);
  TEST_ASSERT_EQUAL_FLOAT(6.75f, component.runtime_.config().threshold);
  TEST_ASSERT_EQUAL_FLOAT(5.5f, threshold_number.get_state());
  component.loop();
  TEST_ASSERT_EQUAL_FLOAT(6.75f, threshold_number.get_state());
  TEST_ASSERT_EQUAL(1, movement_sensor.get_publish_count());

  motion_snapshot.calibration_id = 8U;
  motion_snapshot.calibration_reason = espectre::CalibrationReason::AUTOMATIC;
  motion_snapshot.calibration_result = espectre::CalibrationResult::RUNNING;
  motion_snapshot.calibrating = frontend_runtime_shim::state.calibrating = true;
  frontend_runtime_shim::state.last_listener->on_calibration_started(motion_snapshot);
  TEST_ASSERT_TRUE(calibration_active_sensor.get_state());
  TEST_ASSERT_TRUE(component.sensor_publisher_.has_motion_binary_sensor());
  TEST_ASSERT_TRUE(component.sensor_publisher_.has_movement_sensor());
  motion_snapshot.calibration_result = espectre::CalibrationResult::FAILURE;
  motion_snapshot.calibrating = frontend_runtime_shim::state.calibrating = false;
  frontend_runtime_shim::state.last_listener->on_calibration_finished(motion_snapshot, false);
  TEST_ASSERT_FALSE(calibration_active_sensor.get_state());
  const auto state = component.direct_bridge_.handle_request_(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(state.find(R"("calibration_id":8,)") != std::string::npos);
  TEST_ASSERT_TRUE(state.find(R"("calibration_reason":"automatic")") != std::string::npos);
  TEST_ASSERT_TRUE(state.find(R"("calibration_result":"failure")") != std::string::npos);
}

void test_esphome_wifi_bssid_pin_persists_across_setup(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;

  {
    ESpectreComponentProbe first;
    first.runtime_.config().device_id = 0x112233445566ULL;
    first.setup();
    TEST_ASSERT_FALSE(first.is_failed());
    const std::string pin = first.direct_bridge_.handle_request_(
        DirectRequest{"pin", "set_wifi_bssid", "{\"bssid\":\"E6:FA:C4:20:19:DE\"}"});
    TEST_ASSERT_TRUE(pin.find("\"accepted\":true") != std::string::npos);
    TEST_ASSERT_TRUE(first.wifi_bssid_pin_.empty());
    TEST_ASSERT_FALSE(first.runtime_.services_armed());
    first.handle_wifi_bssid_association_("E6:FA:C4:20:19:DE");
    TEST_ASSERT_TRUE(first.wifi_bssid_pin_.empty());
    const DirectRequest wifi{"", "wifi", "{}", "/espectre/v1/wifi", "GET"};
    const auto waiting_for_ip = first.direct_bridge_.handle_request_(wifi);
    TEST_ASSERT_TRUE(waiting_for_ip.find(R"("apply_state":"verifying")") != std::string::npos);
    TEST_ASSERT_TRUE(waiting_for_ip.find(R"("pinned_bssid":"")") != std::string::npos);
    first.wifi_has_ipv4_ = true;
    first.process_wifi_bssid_apply_();
    TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", first.wifi_bssid_pin_.c_str());
    const auto saved = first.direct_bridge_.handle_request_(wifi);
    TEST_ASSERT_TRUE(saved.find(R"("apply_state":"applied")") != std::string::npos);
    TEST_ASSERT_TRUE(saved.find(R"("pinned_bssid":"E6:FA:C4:20:19:DE")") != std::string::npos);
    TEST_ASSERT_TRUE(first.runtime_.services_armed());
  }

  ESpectreComponentProbe reboot;
  reboot.runtime_.config().device_id = 0x112233445566ULL;
  reboot.setup();
  TEST_ASSERT_FALSE(reboot.is_failed());
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", reboot.wifi_bssid_pin_.c_str());
}

void test_esphome_bssid_mutation_starts_only_after_direct_acknowledgement(void) {
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  const int initial_set_config_calls = g_esp_wifi_mock.set_config_call_count;

  auto undelivered = component.direct_bridge_.handle_deferred_request_(
      1U, DirectRequest{"pin-lost", "set_wifi_bssid",
                        "{\"bssid\":\"AA:BB:CC:DD:EE:FF\"}"});
  TEST_ASSERT_TRUE(undelivered.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(initial_set_config_calls, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_TRUE(static_cast<bool>(undelivered.response_sent_callback));
  undelivered.response_sent_callback(false);
  TEST_ASSERT_EQUAL(initial_set_config_calls, g_esp_wifi_mock.set_config_call_count);

  auto delivered = component.direct_bridge_.handle_deferred_request_(
      2U, DirectRequest{"pin-ack", "set_wifi_bssid",
                        "{\"bssid\":\"AA:BB:CC:DD:EE:FF\"}"});
  TEST_ASSERT_EQUAL(initial_set_config_calls, g_esp_wifi_mock.set_config_call_count);
  auto concurrent = component.direct_bridge_.handle_deferred_request_(
      3U, DirectRequest{"pin-busy", "set_wifi_bssid",
                        "{\"bssid\":\"11:22:33:44:55:66\"}"});
  TEST_ASSERT_TRUE(concurrent.response.find("\"code\":\"unavailable\"") !=
                   std::string::npos);
  delivered.response_sent_callback(true);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_config_call_count > initial_set_config_calls);
}

void test_esphome_bssid_pause_keeps_sensing_switch_enabled(void) {
  ESpectreComponentProbe component;
  SensingSwitchProbe sensing;
  start_direct_bssid_change(component, sensing);
  TEST_ASSERT_TRUE(sensing.state);
  sensing.write_state(false);
  TEST_ASSERT_FALSE(sensing.state);
  sensing.write_state(true);
  TEST_ASSERT_TRUE(sensing.state);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  complete_wifi_bssid_reconnect(&component, "02:AA:BB:CC:DD:EE");
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
  TEST_ASSERT_TRUE(sensing.state);
}

void test_esphome_bssid_verification_respects_sensing_switch_off(void) {
  ESpectreComponentProbe component;
  SensingSwitchProbe sensing;
  start_direct_bssid_change(component, sensing);
  sensing.write_state(false);
  complete_wifi_bssid_reconnect(&component, "02:AA:BB:CC:DD:EE");
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  TEST_ASSERT_FALSE(sensing.state);
}

void test_esphome_queued_direct_enable_waits_for_bssid_verification(void) {
  ESpectreComponentProbe component;
  SensingSwitchProbe sensing;
  start_direct_bssid_change(component, sensing, false);
  // The HTTP service dispatches the pin acknowledgement before the next queued request.
  const auto enable = component.direct_bridge_.handle_deferred_request_(
      2U, DirectRequest{"enable", "update_sensing", R"({"enabled":true})"});
  TEST_ASSERT_TRUE(enable.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(sensing.state);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  const auto threshold = component.direct_bridge_.handle_request_(
      DirectRequest{"threshold", "update_sensing", R"({"threshold":0.4})"});
  TEST_ASSERT_TRUE(threshold.find("\"accepted\":true") != std::string::npos);
  const auto state = component.direct_bridge_.handle_request_(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(state.find("\"enabled\":true") != std::string::npos);
  TEST_ASSERT_TRUE(sensing.state);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  complete_wifi_bssid_reconnect(&component, "02:AA:BB:CC:DD:EE");
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
  TEST_ASSERT_TRUE(sensing.state);
}

void test_esphome_direct_disable_cancels_bssid_resume(void) {
  ESpectreComponentProbe component;
  SensingSwitchProbe sensing;
  start_direct_bssid_change(component, sensing);
  const auto disable = component.direct_bridge_.handle_deferred_request_(
      2U, DirectRequest{"disable", "update_sensing", R"({"enabled":false})"});
  TEST_ASSERT_TRUE(disable.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_FALSE(sensing.state);
  complete_wifi_bssid_reconnect(&component, "02:AA:BB:CC:DD:EE");
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
}

void test_esphome_switch_overrides_direct_enable_during_bssid_rollback(void) {
  ESpectreComponentProbe component;
  SensingSwitchProbe sensing;
  start_direct_bssid_change(component, sensing, false);
  esphome::advance_mock_millis(35000);
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
  const DirectRequest wifi{"", "wifi", "{}", "/espectre/v1/wifi", "GET"};
  const auto recovering = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(recovering.find(R"("apply_state":"rolling_back")") != std::string::npos);
  const auto enable = component.direct_bridge_.handle_deferred_request_(
      2U, DirectRequest{"enable", "update_sensing", R"({"enabled":true})"});
  TEST_ASSERT_TRUE(enable.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(sensing.state);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  sensing.write_state(false);
  complete_wifi_bssid_reconnect(&component, "02:11:22:33:44:55");
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_FALSE(component.wifi_bssid_recovery_pending_);
  const auto recovered = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(recovered.find(R"("apply_state":"rolled_back")") != std::string::npos);
  TEST_ASSERT_TRUE(recovered.find(R"("apply_message":"Wi-Fi BSSID change rolled back")") != std::string::npos);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  TEST_ASSERT_FALSE(sensing.state);
}

void test_esphome_bssid_rollback_respects_sensing_switch_even_after_timeout(void) {
  for (bool late : {false, true}) {
    ESpectreComponentProbe component;
    SensingSwitchProbe sensing;
    component.runtime_.set_services_armed(true);
    start_direct_bssid_change(component, sensing);
    esphome::advance_mock_millis(35000);
    component.process_wifi_bssid_apply_();
    TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
    sensing.republish_state();
    TEST_ASSERT_TRUE(sensing.state);
    sensing.write_state(false);
    TEST_ASSERT_FALSE(sensing.state);
    if (late) {
      esphome::advance_mock_millis(35000);
      component.process_wifi_bssid_apply_();
      TEST_ASSERT_FALSE(component.runtime_.services_armed());
      const auto timed_out = component.direct_bridge_.handle_request_(
          DirectRequest{"", "wifi", "{}", "/espectre/v1/wifi", "GET"});
      TEST_ASSERT_TRUE(timed_out.find(R"("apply_state":"recovery_required")") != std::string::npos);
      TEST_ASSERT_TRUE(timed_out.find(R"("apply_message":"Wi-Fi BSSID recovery could not be verified")") !=
                       std::string::npos);
    }
    complete_wifi_bssid_reconnect(&component, "02:11:22:33:44:55");
    component.process_wifi_bssid_apply_();
    TEST_ASSERT_FALSE(component.wifi_bssid_recovery_pending_);
    TEST_ASSERT_FALSE(component.runtime_.services_armed());
    TEST_ASSERT_FALSE(sensing.state);
  }
}

void test_esphome_bssid_force_controls_reassociation_and_ack_reports_current_bssid(void) {
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  component.handle_wifi_bssid_association_("AA:BB:CC:DD:EE:FF");
  const uint8_t current_bssid[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  std::copy(std::begin(current_bssid), std::end(current_bssid),
            g_esp_wifi_mock.current_ap_info.bssid);
  const int initial_set_config_calls = g_esp_wifi_mock.set_config_call_count;
  const DirectRequest wifi{"", "wifi", "{}", "/espectre/v1/wifi", "GET"};
  const auto initial = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(initial.find(R"("apply_state":"idle")") != std::string::npos);

  auto unchanged = component.direct_bridge_.handle_deferred_request_(
      4U, DirectRequest{"pin-same", "set_wifi_bssid",
                        "{\"bssid\":\"AA:BB:CC:DD:EE:FF\"}"});
  TEST_ASSERT_TRUE(
      unchanged.response.find("\"current_bssid\":\"AA:BB:CC:DD:EE:FF\"") !=
      std::string::npos);
  unchanged.response_sent_callback(true);
  TEST_ASSERT_EQUAL(initial_set_config_calls, g_esp_wifi_mock.set_config_call_count);
  const auto persisted = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(persisted.find(R"("apply_state":"applied")") != std::string::npos);
  TEST_ASSERT_TRUE(persisted.find(R"("pinned_bssid":"AA:BB:CC:DD:EE:FF")") != std::string::npos);

  auto forced = component.direct_bridge_.handle_deferred_request_(
      5U, DirectRequest{"pin-force", "set_wifi_bssid",
                        "{\"bssid\":\"AA:BB:CC:DD:EE:FF\",\"force\":true}"});
  TEST_ASSERT_TRUE(
      forced.response.find("\"current_bssid\":\"AA:BB:CC:DD:EE:FF\"") !=
      std::string::npos);
  forced.response_sent_callback(true);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_config_call_count > initial_set_config_calls);

  // The old association and the desired switch state can already match during the handoff.
  const auto pending = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(pending.find(R"("bssid":"AA:BB:CC:DD:EE:FF")") != std::string::npos);
  TEST_ASSERT_TRUE(pending.find(R"("apply_state":"verifying")") != std::string::npos);
  const auto sensing = component.direct_bridge_.handle_request_(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(sensing.find(R"("enabled":true)") != std::string::npos);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());

  complete_wifi_bssid_reconnect(&component, "AA:BB:CC:DD:EE:FF");
  const auto connected = component.direct_bridge_.handle_request_(wifi);
  TEST_ASSERT_TRUE(connected.find(R"("apply_state":"applied")") != std::string::npos);
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
}

void test_esphome_wifi_bssid_pin_rolls_back_once_after_enforcement_failure(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  ESpectreComponentProbe component;
  component.runtime_.config().device_id = 0x112233445566ULL;
  component.setup();
  component.handle_wifi_bssid_association_("E6:FA:C4:20:19:DE");
  const std::string pin = component.direct_bridge_.handle_request_(
      DirectRequest{"pin", "set_wifi_bssid", "{\"bssid\":\"E6:FA:C4:20:19:DE\"}"});
  TEST_ASSERT_TRUE(pin.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", component.wifi_bssid_pin_.c_str());

  const int initial_connect_calls = g_esp_wifi_mock.connect_call_count;
  component.handle_wifi_bssid_association_("11:22:33:44:55:66");
  TEST_ASSERT_EQUAL(ESpectreComponent::WifiBssidApplyMode::ENFORCE,
                    component.wifi_bssid_apply_mode_);
  TEST_ASSERT_EQUAL(initial_connect_calls + 1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  esphome::advance_mock_millis(35000);
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_EQUAL(ESpectreComponent::WifiBssidApplyMode::NONE,
                    component.wifi_bssid_apply_mode_);
  TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
  TEST_ASSERT_TRUE(component.wifi_bssid_pin_.empty());
  TEST_ASSERT_EQUAL(initial_connect_calls + 2, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());

  complete_wifi_bssid_reconnect(&component, "11:22:33:44:55:66");
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_FALSE(component.wifi_bssid_recovery_pending_);
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
  component.handle_wifi_bssid_association_("11:22:33:44:55:66");
  TEST_ASSERT_EQUAL(ESpectreComponent::WifiBssidApplyMode::NONE,
                    component.wifi_bssid_apply_mode_);
}

void test_esphome_wifi_bssid_timeout_restores_station_when_scan_has_no_match(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  auto station = frontend_wifi.get_sta();
  station.set_channel(6);
  frontend_wifi.set_sta(station);
  ESpectreComponentProbe component;
  component.setup();
  component.handle_wifi_bssid_association_("02:11:22:33:44:55");
  component.wifi_has_ipv4_ = true;
  TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("02:AA:BB:CC:DD:EE", false, nullptr));
  TEST_ASSERT_TRUE(frontend_wifi.get_sta().has_bssid());
  TEST_ASSERT_EQUAL_UINT8(0U, frontend_wifi.get_sta().get_channel());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);

  frontend_wifi.simulate_scan_without_match();
  TEST_ASSERT_TRUE(frontend_wifi.get_sta().get_ssid().empty());
  esphome::advance_mock_millis(35000);
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  const auto restored = frontend_wifi.get_sta();
  TEST_ASSERT_EQUAL_STRING("Mesh", restored.get_ssid().c_str());
  TEST_ASSERT_EQUAL_UINT8(6U, restored.get_channel());
  TEST_ASSERT_FALSE(restored.has_bssid());
  TEST_ASSERT_TRUE(component.wifi_bssid_pin_.empty());
  TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  component.handle_wifi_bssid_association_("02:11:22:33:44:55");
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_FALSE(component.runtime_.services_armed());
  component.wifi_has_ipv4_ = true;
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_FALSE(component.wifi_bssid_recovery_pending_);
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
}

void test_esphome_wifi_bssid_timeout_restores_saved_pin_when_scan_has_no_match(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  ESpectreComponentProbe component;
  component.setup();
  component.handle_wifi_bssid_association_("02:11:22:33:44:55");
  component.wifi_has_ipv4_ = true;
  // Pinning the current AP saves the pin without rewriting ESPHome's automatic station.
  TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("02:11:22:33:44:55", false, nullptr));
  TEST_ASSERT_FALSE(frontend_wifi.get_sta().has_bssid());
  TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("02:AA:BB:CC:DD:EE", false, nullptr));
  frontend_wifi.simulate_scan_without_match();
  esphome::advance_mock_millis(35000);
  component.process_wifi_bssid_apply_();

  const esphome::wifi::bssid_t previous{0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
  TEST_ASSERT_TRUE(frontend_wifi.get_sta().get_bssid() == previous);
  TEST_ASSERT_EQUAL_STRING("02:11:22:33:44:55", component.wifi_bssid_pin_.c_str());
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  complete_wifi_bssid_reconnect(&component, "02:11:22:33:44:55");
  component.process_wifi_bssid_apply_();
  TEST_ASSERT_TRUE(component.runtime_.services_armed());
}

void test_esphome_wifi_bssid_pin_rolls_back_when_persistence_fails(void) {
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  {
    ESpectreComponentProbe component;
    component.setup();
    component.handle_wifi_bssid_association_("AA:BB:CC:DD:EE:FF");
    TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("AA:BB:CC:DD:EE:FF", false, nullptr));
    TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", component.wifi_bssid_pin_.c_str());

    component.handle_wifi_bssid_association_("AA:BB:CC:DD:EE:FF");
    TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("11:22:33:44:55:66", false, nullptr));
    esphome::g_esphome_preference_save_success = false;
    complete_wifi_bssid_reconnect(&component, "11:22:33:44:55:66");
    TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", component.wifi_bssid_pin_.c_str());
    TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
    TEST_ASSERT_TRUE(component.wifi_bssid_recovery_journal_pending_);
    TEST_ASSERT_FALSE(component.runtime_.services_armed());

    component.handle_wifi_bssid_association_("AA:BB:CC:DD:EE:FF");
    TEST_ASSERT_FALSE(component.runtime_.services_armed());
    component.wifi_has_ipv4_ = true;
    component.loop();
    TEST_ASSERT_TRUE(component.wifi_bssid_recovery_pending_);
    TEST_ASSERT_TRUE(component.wifi_bssid_recovery_journal_pending_);
    TEST_ASSERT_FALSE(component.runtime_.services_armed());

    esphome::g_esphome_preference_save_success = true;
    component.loop();
    TEST_ASSERT_FALSE(component.wifi_bssid_recovery_pending_);
    TEST_ASSERT_FALSE(component.wifi_bssid_recovery_journal_pending_);
    TEST_ASSERT_TRUE(component.runtime_.services_armed());
  }
  ESpectreComponentProbe reboot;
  reboot.setup();
  TEST_ASSERT_FALSE(reboot.is_failed());
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", reboot.wifi_bssid_pin_.c_str());
}

void test_esphome_component_suppresses_roaming_scans_with_or_without_a_pin(void) {
  auto &wifi = frontend_wifi;
  esphome::ESPPreferences preferences;
  esphome::global_preferences = &preferences;
  std::string message;
  TEST_ASSERT_TRUE(wifi.roaming_allowed());
  {
    ESpectreComponentProbe component;
    component.setup();
    TEST_ASSERT_FALSE(wifi.roaming_allowed());
    component.wifi_associated_bssid_ = "AA:BB:CC:DD:EE:FF";
    component.wifi_has_ipv4_ = true;
    TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_(
        "AA:BB:CC:DD:EE:FF", false, &message));
    TEST_ASSERT_FALSE(wifi.roaming_allowed());
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
    TEST_ASSERT_TRUE(component.begin_wifi_bssid_pin_update_("", false, &message));
    complete_wifi_bssid_reconnect(&component, "11:22:33:44:55:66");
    TEST_ASSERT_TRUE(component.wifi_bssid_pin_.empty());
    TEST_ASSERT_FALSE(wifi.roaming_allowed());
    // A failed pin write leaves the suppression in place.
    esphome::g_esphome_preference_save_success = false;
    TEST_ASSERT_FALSE(component.persist_wifi_bssid_pin_("AA:BB:CC:DD:EE:FF", &message));
    esphome::g_esphome_preference_save_success = true;
    TEST_ASSERT_FALSE(wifi.roaming_allowed());
  }
  TEST_ASSERT_TRUE(wifi.roaming_allowed());

  // Another owner's suppression outlives the component's own.
  wifi.request_roaming_suppression();
  {
    ESpectreComponentProbe reboot;
    reboot.setup();
    TEST_ASSERT_FALSE(wifi.roaming_allowed());
  }
  TEST_ASSERT_FALSE(wifi.roaming_allowed());
  wifi.release_roaming_suppression();
  TEST_ASSERT_TRUE(wifi.roaming_allowed());
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_usb_console_writes_complete_lines_without_waiting_and_recovers_after_truncation);
  RUN_TEST(test_espectre_component_setup_uses_mock_runtime_snapshot);
  RUN_TEST(test_espectre_component_direct_api_can_be_disabled);
  RUN_TEST(test_esphome_direct_advertises_custom_ports_without_answering_browser_bootstrap);
  RUN_TEST(test_esphome_discovery_releases_deferred_http_request_on_ip_loss);
  RUN_TEST(test_espectre_component_setup_marks_failed_when_runtime_setup_fails);
  RUN_TEST(test_espectre_component_loop_and_destructor_forward_to_runtime);
  RUN_TEST(test_espectre_component_loop_does_not_poll_wifi_without_peer_discovery);
  RUN_TEST(test_espectre_component_direct_client_enables_live_telemetry);
  RUN_TEST(test_esphome_raw_destination_uses_shared_direct_contract);
  RUN_TEST(test_espectre_component_raw_session_uses_shared_controller_and_recovers);
  RUN_TEST(test_esphome_direct_keeps_local_peer_with_long_friendly_name);
  RUN_TEST(test_esphome_direct_exposes_common_wifi_and_label_capabilities);
  RUN_TEST(test_wifi_bssid_pin_applies_config_during_station_reassociation);
  RUN_TEST(test_wifi_bssid_pin_reports_disconnect_failure);
  RUN_TEST(test_wifi_bssid_pin_reports_no_transition_when_config_cannot_be_read);
  RUN_TEST(test_wifi_bssid_pin_rejects_invalid_input_before_reading_station_config);
  RUN_TEST(test_wifi_bssid_pin_restarts_original_config_when_update_fails);
  RUN_TEST(test_wifi_bssid_pin_restores_original_config_when_candidate_connect_fails);
  RUN_TEST(test_wifi_bssid_pin_rollback_restores_current_config_when_connect_fails);
  RUN_TEST(test_wifi_bssid_pin_rollback_restarts_current_config_when_update_fails);
  RUN_TEST(test_esphome_wifi_bssid_pin_persists_across_setup);
  RUN_TEST(test_esphome_bssid_mutation_starts_only_after_direct_acknowledgement);
  RUN_TEST(test_esphome_bssid_pause_keeps_sensing_switch_enabled);
  RUN_TEST(test_esphome_bssid_verification_respects_sensing_switch_off);
  RUN_TEST(test_esphome_queued_direct_enable_waits_for_bssid_verification);
  RUN_TEST(test_esphome_direct_disable_cancels_bssid_resume);
  RUN_TEST(test_esphome_switch_overrides_direct_enable_during_bssid_rollback);
  RUN_TEST(test_esphome_bssid_rollback_respects_sensing_switch_even_after_timeout);
  RUN_TEST(test_esphome_bssid_force_controls_reassociation_and_ack_reports_current_bssid);
  RUN_TEST(test_esphome_wifi_bssid_pin_rolls_back_once_after_enforcement_failure);
  RUN_TEST(test_esphome_wifi_bssid_timeout_restores_station_when_scan_has_no_match);
  RUN_TEST(test_esphome_wifi_bssid_timeout_restores_saved_pin_when_scan_has_no_match);
  RUN_TEST(test_esphome_wifi_bssid_pin_rolls_back_when_persistence_fails);
  RUN_TEST(test_esphome_component_suppresses_roaming_scans_with_or_without_a_pin);
  RUN_TEST(test_espectre_component_publishes_cached_csi_diagnostics_on_demand);
  RUN_TEST(test_espectre_component_configuration_setters_update_runtime_config);
  RUN_TEST(test_threshold_number_behaviors_cover_parent_and_no_parent_paths);
  RUN_TEST(test_entity_commands_validate_parameters_before_runtime_callbacks);
  RUN_TEST(test_esphome_sample_spacing_uses_shared_direct_contract);
  RUN_TEST(test_motion_hits_number_behaviors_cover_parent_and_no_parent_paths);
  RUN_TEST(test_sensing_switch_and_recalibrate_button_use_the_command_engine);
  RUN_TEST(test_sensing_switch_initial_state_matches_runtime);
  RUN_TEST(test_motion_is_initialized_when_sensing_becomes_ready);
  RUN_TEST(test_motion_reset_is_published_when_runtime_is_not_ready);
  RUN_TEST(test_detector_select_switches_and_republishes_runtime_state);
  RUN_TEST(test_traffic_mode_selects_switch_and_republish_runtime_state);
  RUN_TEST(test_sample_spacing_select_switches_and_republishes_runtime_state);
  RUN_TEST(test_calibration_events_precede_synchronous_esphome_automations);
  RUN_TEST(test_motion_threshold_and_calibration_callbacks_publish_expected_state);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
