/*
 * ESPectre - Native Frontend Lifecycle Tests
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "native_frontend_test_support.h"

#include <iterator>

#include "frontend_loop_timer.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs.h"
#include "primary_console.h"

#include <algorithm>
#include <cstdarg>
#include <string>
#include <utility>
#include <vector>

#include "driver/usb_serial_jtag.h"
#include "esp_log.h"

namespace {

struct UsbConsole {
  vprintf_like_t sink{nullptr};
  std::vector<std::string> writes;
  TickType_t max_wait{0};
  bool busy{false};
};

UsbConsole usb_console;

void emit_log(const char *format, ...) {
  va_list args;
  va_start(args, format);
  usb_console.sink(format, args);
  va_end(args);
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

void test_usb_cdc_hangup_does_not_trigger_reset_or_arm_a_stale_edge(void) {
  ::espectre::UsbCdcLineState lines;
  TEST_ASSERT_TRUE(lines.forward_change(true, true));
  TEST_ASSERT_FALSE(lines.forward_change(false, false));  // macOS closes the port.
  TEST_ASSERT_FALSE(lines.forward_change(false, false));
  TEST_ASSERT_FALSE(lines.forward_change(false, true));   // DTR rises first on reopen.
  TEST_ASSERT_TRUE(lines.forward_change(true, true));
  TEST_ASSERT_TRUE(lines.forward_change(false, true));    // Bootloader request.
}

void test_usb_cdc_explicit_reset_and_download_sequences_reach_idf(void) {
  ::espectre::UsbCdcLineState lines;
  TEST_ASSERT_TRUE(lines.forward_change(true, true));
  TEST_ASSERT_TRUE(lines.forward_change(true, false));
  TEST_ASSERT_TRUE(lines.forward_change(false, false));  // Normal reset with DTR already low.
  TEST_ASSERT_TRUE(lines.forward_change(true, false));
  TEST_ASSERT_TRUE(lines.forward_change(false, true));   // Simultaneous RTS fall and DTR rise.
}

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

void test_frontend_loop_timer_records_complete_bodies_and_excludes_idle_time(void) {
  esp_timer_mock::reset(0, 0);
  float latest_ms = 0.0f;
  const auto run_loop = [&](int64_t duration_us, bool early_return) {
    FrontendLoopTimer loop_timer(latest_ms);
    esp_timer_mock::advance(duration_us);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, latest_ms);
    if (early_return) return;
    esp_timer_mock::advance(500);
  };
  run_loop(6250, true);
  TEST_ASSERT_EQUAL_FLOAT(6.25f, latest_ms);
  esp_timer_mock::advance(2000000);
  TEST_ASSERT_EQUAL_FLOAT(6.25f, latest_ms);
  latest_ms = 0.0f;
  run_loop(1250, false);
  TEST_ASSERT_EQUAL_FLOAT(1.75f, latest_ms);
  esp_timer_mock::reset();
}

void test_native_frontend_setup_registers_runtime_listener(void) {
  frontend_runtime_shim::state.snapshot.threshold = 3.25f;

  NativeFrontend frontend;
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend.is_setup_complete());
  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_listener != &frontend);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_live_telemetry_enabled_calls);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
  TEST_ASSERT_EQUAL_FLOAT(3.25f, frontend.snapshot().threshold);
}

void test_native_frontend_setup_fails_when_runtime_setup_fails(void) {
  frontend_runtime_shim::state.setup_result = false;
  NativeFrontend frontend;
  TEST_ASSERT_FALSE(frontend.setup());
}

void test_native_frontend_loop_and_shutdown_forward_to_runtime(void) {
  {
    NativeFrontend frontend;
    TEST_ASSERT_TRUE(frontend.setup());
    frontend.loop();
    TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);
  }

  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
}

void test_native_frontend_defers_wifi_reconfigure_resume_until_after_runtime_loop(
    void) {
  NativeFrontend frontend;
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(frontend.setup());
  const int initial_set_services_armed_calls =
      frontend_runtime_shim::state.set_services_armed_calls;

  frontend.prepare_for_wifi_reconfigure();
  TEST_ASSERT_TRUE(frontend.wifi_reconfigure_quiesced_);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  frontend.resume_after_wifi_reconfigure();
  TEST_ASSERT_TRUE(frontend.wifi_reconfigure_resume_pending_);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  frontend.loop();
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);
  TEST_ASSERT_FALSE(frontend.wifi_reconfigure_resume_pending_);
  TEST_ASSERT_FALSE(frontend.wifi_reconfigure_quiesced_);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_EQUAL(initial_set_services_armed_calls + 2,
                    frontend_runtime_shim::state.set_services_armed_calls);
}

namespace {

struct NativeWifiTest {
  StandaloneWifiService station;
  WifiProvisioningService provisioning{&station};
  MockDirectHttpService direct;
  NativeFrontend frontend{nullptr, nullptr, &direct};
  WifiProvisioningDefaults defaults;

  explicit NativeWifiTest(const char *ssid = nullptr) {
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    nvs_mock_reset();
    esp_timer_mock::reset(0, 0);
    defaults.ssid = ssid;
    const auto sync = [this]() { sync_wifi(); };
    provisioning.set_change_callback(sync);
    TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(defaults, sync, sync));
    TEST_ASSERT_TRUE(frontend.setup());
    TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
    provisioning.set_reconfigure_callbacks(
        [this]() { frontend.prepare_for_wifi_reconfigure(); },
        [this]() { frontend.resume_after_wifi_reconfigure(); });
    TEST_ASSERT_EQUAL(ESP_OK, station.start());
  }

  ~NativeWifiTest() { station.shutdown(); }

  void sync_wifi() {
    NativeFrontend::WifiProvisioningInfo info;
    info.ssid = provisioning.config().ssid;
    info.has_saved_config = provisioning.config().has_saved_config;
    info.apply_state = wifi_provisioning_apply_state_name(provisioning.apply_state());
    frontend.set_wifi_provisioning_info(info);
    StandaloneWifiInfo link;
    EspectreDeviceInfo device;
    if (station.get_info(&link)) device.network.ip_address = link.ip_address;
    frontend.set_device_info(device);
  }

  void loop() {
    station.loop();
    provisioning.loop();
    frontend.loop();
  }

  void disconnect() {
    wifi_event_sta_disconnected_t event{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
    loop();
  }

  void got_ip() {
    ip_event_got_ip_t event{};
    event.ip_info.ip.addr = 0x0101A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
    loop();
  }
};

enum class WifiRetryCase { FIRST_SETUP, JOURNAL_ERROR, AFTER_CLEAR, STOPPED_BEFORE_CLEAR };

void check_wifi_retry(WifiRetryCase scenario) {
  NativeWifiTest wifi;
  auto &provisioning = wifi.provisioning;
  const auto connect = [&]() {
    TEST_ASSERT_TRUE(provisioning.begin_serial_provisioning("Lab", "", nullptr));
    wifi.loop();
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
    wifi.got_ip();
    TEST_ASSERT_TRUE(provisioning.apply_state() == WifiProvisioningApplyState::APPLIED);
  };

  const bool stopped = scenario == WifiRetryCase::STOPPED_BEFORE_CLEAR;
  if (scenario == WifiRetryCase::AFTER_CLEAR || stopped) {
    connect();
    TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
    if (stopped) {
      const auto response = wifi.direct.emit_request(
          DirectRequest{"stop", "update_sensing", R"({"enabled":false})"});
      TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
      TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
    }
    TEST_ASSERT_TRUE(provisioning.handle_command("CLEAR_WIFI", nullptr));
    wifi.disconnect();
    TEST_ASSERT_TRUE(provisioning.config().ssid.empty());
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  }

  TEST_ASSERT_TRUE(provisioning.begin_serial_provisioning("Missing", "", nullptr));
  wifi.loop();
  const bool journal_error = scenario == WifiRetryCase::JOURNAL_ERROR;
  if (journal_error) nvs_mock_set_open_result(ESP_FAIL);
  esp_timer_mock::advance(wifi.defaults.candidate_timeout_ms * 1000);
  wifi.loop();
  nvs_mock_set_open_result(ESP_OK);
  wifi.disconnect();
  const auto expected = journal_error ? WifiProvisioningApplyState::RECOVERY_REQUIRED
                                      : WifiProvisioningApplyState::ROLLED_BACK;
  TEST_ASSERT_TRUE(provisioning.apply_state() == expected);
  TEST_ASSERT_TRUE(provisioning.config().ssid.empty());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  connect();
  TEST_ASSERT_EQUAL(!stopped, frontend_runtime_shim::state.services_armed);
}

}  // namespace

void test_native_frontend_resumes_sensing_after_first_wifi_retry(void) {
  check_wifi_retry(WifiRetryCase::FIRST_SETUP);
}

void test_native_frontend_resumes_sensing_after_wifi_journal_error(void) {
  check_wifi_retry(WifiRetryCase::JOURNAL_ERROR);
}

void test_native_frontend_preserves_sensing_across_clear_and_wifi_retry(void) {
  check_wifi_retry(WifiRetryCase::AFTER_CLEAR);
}

void test_native_frontend_respects_stop_across_clear_and_wifi_retry(void) {
  check_wifi_retry(WifiRetryCase::STOPPED_BEFORE_CLEAR);
}

void test_native_frontend_waits_for_previous_network_after_wifi_save_failure(void) {
  NativeWifiTest wifi("Lab");
  wifi.got_ip();
  TEST_ASSERT_TRUE(wifi.provisioning.begin_serial_provisioning("Candidate", "", nullptr));
  wifi.loop();
  wifi.disconnect();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  // Fail only the candidate save. Rollback can still clear the pending journal.
  nvs_mock_fail_next_open();
  wifi.got_ip();
  TEST_ASSERT_TRUE(wifi.provisioning.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  wifi.got_ip();  // A queued candidate IP arrives before the driver disconnects.
  TEST_ASSERT_TRUE(wifi.provisioning.apply_pending());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  wifi.disconnect();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  wifi.got_ip();
  TEST_ASSERT_TRUE(wifi.provisioning.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_EQUAL_STRING("Lab", wifi.provisioning.config().ssid.c_str());
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_waits_for_previous_network_after_wifi_driver_rejection(void) {
  NativeWifiTest wifi("Lab");
  const int next = g_esp_wifi_mock.set_config_call_count;
  TEST_ASSERT_TRUE(static_cast<size_t>(next) < std::size(g_esp_wifi_mock.set_config_results));
  g_esp_wifi_mock.set_config_results[next] = ESP_FAIL;
  g_esp_wifi_mock.set_config_result_count = next + 1;
  TEST_ASSERT_TRUE(wifi.provisioning.begin_serial_provisioning("Candidate", "", nullptr));
  wifi.loop();
  TEST_ASSERT_TRUE(wifi.provisioning.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  wifi.got_ip();
  TEST_ASSERT_TRUE(wifi.provisioning.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_new_wifi_pause_cancels_a_queued_resume(void) {
  NativeWifiTest wifi("Lab");
  wifi.frontend.prepare_for_wifi_reconfigure();
  wifi.frontend.resume_after_wifi_reconfigure();
  wifi.frontend.prepare_for_wifi_reconfigure();
  wifi.loop();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  wifi.frontend.resume_after_wifi_reconfigure();
  wifi.loop();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_wifi_scan_respects_latest_sensing_command(void) {
  MockDirectHttpService direct;
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  frontend.set_wifi_scan_callback([&](std::string *) {
    frontend.prepare_for_wifi_reconfigure();
    wifi.scan_pending = true;
    frontend.set_wifi_provisioning_info(wifi);
    return true;
  });
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);

  const auto start_scan = [&](const char *id) {
    const auto response = direct.emit_request(DirectRequest{id, "scan_wifi", "{}"});
    TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  };
  const auto finish_scan = [&]() {
    frontend.resume_after_wifi_reconfigure();
    wifi.scan_pending = false;
    frontend.set_wifi_provisioning_info(wifi);
  };
  const auto set_sensing = [&](const char *id, bool enabled) {
    const auto response = direct.emit_request(
        DirectRequest{id, "update_sensing", enabled ? R"({"enabled":true})" : R"({"enabled":false})"});
    TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  };

  start_scan("scan-1");
  set_sensing("stop", false);
  finish_scan();
  frontend.loop();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  start_scan("scan-2");
  set_sensing("start", true);
  finish_scan();
  frontend.loop();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);

  start_scan("scan-3");
  mqtt.emit_command(R"({"command_id":"mqtt-stop","command":"update_sensing","enabled":false})");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/commands/result",
                                              "\"accepted\":true"));
  finish_scan();
  frontend.loop();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  start_scan("scan-4");
  set_sensing("restart", true);
  finish_scan();
  set_sensing("cancel", false);
  frontend.loop();
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_allows_sensing_when_mqtt_is_missing(void) {
  NativeFrontend frontend;
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  wifi.has_saved_config = true;
  frontend.set_wifi_provisioning_info(wifi);

  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}


int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_usb_cdc_hangup_does_not_trigger_reset_or_arm_a_stale_edge);
  RUN_TEST(test_usb_cdc_explicit_reset_and_download_sequences_reach_idf);
  RUN_TEST(test_usb_console_writes_complete_lines_without_waiting_and_recovers_after_truncation);
  RUN_TEST(test_frontend_loop_timer_records_complete_bodies_and_excludes_idle_time);
  RUN_TEST(test_native_frontend_setup_registers_runtime_listener);
  RUN_TEST(test_native_frontend_setup_fails_when_runtime_setup_fails);
  RUN_TEST(test_native_frontend_loop_and_shutdown_forward_to_runtime);
  RUN_TEST(test_native_frontend_defers_wifi_reconfigure_resume_until_after_runtime_loop);
  RUN_TEST(test_native_frontend_resumes_sensing_after_first_wifi_retry);
  RUN_TEST(test_native_frontend_resumes_sensing_after_wifi_journal_error);
  RUN_TEST(test_native_frontend_preserves_sensing_across_clear_and_wifi_retry);
  RUN_TEST(test_native_frontend_respects_stop_across_clear_and_wifi_retry);
  RUN_TEST(test_native_frontend_waits_for_previous_network_after_wifi_save_failure);
  RUN_TEST(test_native_frontend_waits_for_previous_network_after_wifi_driver_rejection);
  RUN_TEST(test_native_frontend_new_wifi_pause_cancels_a_queued_resume);
  RUN_TEST(test_native_frontend_wifi_scan_respects_latest_sensing_command);
  RUN_TEST(test_native_frontend_allows_sensing_when_mqtt_is_missing);
  return UNITY_END();
}
