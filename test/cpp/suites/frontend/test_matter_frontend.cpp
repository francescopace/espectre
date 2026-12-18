/*
 * ESPectre - Matter Frontend Unit Tests
 *
 * Unit tests for Matter Frontend.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"
#include "esp_mac.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "nvs.h"

#include <cstring>
#include <vector>

#define private public
#define protected public
#include "matter_frontend.h"
#undef protected
#undef private

#include "direct_http_service_mock.h"
#include "direct_http_protocol.h"
#include "frontend_runtime_shim.h"
#include "matter_bindings_mock.h"
#include "matter_discovery_startup.h"
#include "matter_surface.h"
#include "matter_wifi_startup.h"
#include "mdns.h"

using namespace espectre;
using espectre::direct_http_service_mock::MockDirectHttpService;
using espectre::matter_bindings_mock::MockMatterBindings;

namespace {

using Address = MatterDiscoveryStartup::Address;
using Action = MatterDiscoveryStartup::Action;

struct DiscoveryBackend {
  unsigned attempts{0};
  unsigned handoffs{0};
  unsigned timers{0};
  bool timer_available{true};

  bool start(MatterDiscoveryStartup &startup, bool success) {
    return startup.try_start(
        [&]() {
          ++attempts;
          return success;
        },
        [&]() { ++handoffs; },
        [&]() {
          if (!timer_available) return false;
          ++timers;
          return true;
        });
  }
};

RuntimeSnapshot make_ready_snapshot(bool motion) {
  RuntimeSnapshot snapshot{};
  snapshot.ready_to_publish = true;
  snapshot.motion_state = motion ? MotionState::MOTION : MotionState::IDLE;
  snapshot.movement_metric = 2.75f;
  snapshot.threshold = 1.5f;
  snapshot.startup_threshold = 0.42f;
  snapshot.detector_name = "lightweight";
  return snapshot;
}

void assert_prestart_listener_detached() {
  TEST_ASSERT_EQUAL(1, g_esp_event_mock.register_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_event_mock.unregister_call_count);
  for (const auto &slot : g_esp_event_mock.slots) {
    TEST_ASSERT_FALSE(slot.active);
  }
}

}  // namespace

void setUp(void) {
  nvs_mock_reset();
  g_esp_mac_mock = {};
  mdns_mock_reset();
  esp_event_mock_reset();
  g_freertos_fail_next_take = false;
  g_freertos_track_binary_semaphores = true;
  esp_wifi_mock_reset();
  esp_netif_mock_reset();
  esp_timer_mock::reset();
  frontend_runtime_shim::reset();
  direct_http_service_mock::reset();
  matter_bindings_mock::reset();
}

void tearDown(void) { g_freertos_track_binary_semaphores = false; }

void test_matter_commissioned_boot_skips_grace_even_after_a_long_wifi_outage(void) {
  std::optional<TickType_t> commissioned_at;
  TEST_ASSERT_FALSE(matter_commissioning_grace_active(commissioned_at, 0x80000000U));
  TEST_ASSERT_FALSE(matter_commissioning_grace_active(commissioned_at, UINT32_MAX));
}

void test_matter_commissioning_grace_expires_once_across_tick_wrap(void) {
  constexpr TickType_t grace = pdMS_TO_TICKS(10000);
  for (const TickType_t start : {0U, 0U - grace, UINT32_MAX}) {
    std::optional<TickType_t> commissioned_at = start;
    TEST_ASSERT_TRUE(matter_commissioning_grace_active(commissioned_at, start));
    TEST_ASSERT_TRUE(matter_commissioning_grace_active(commissioned_at, start + grace - 1U));
    TEST_ASSERT_FALSE(matter_commissioning_grace_active(commissioned_at, start + grace));
    TEST_ASSERT_FALSE(matter_commissioning_grace_active(commissioned_at, start + grace + 0x80000000U));
  }
}

void test_matter_wifi_prestart_leaves_an_unconfigured_station_to_commissioning(void) {
  TEST_ASSERT_EQUAL(ESP_OK, prestart_configured_matter_station(WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_event_mock.register_call_count);
}

void test_matter_wifi_prestart_leaves_association_and_credentials_to_matter(void) {
  g_esp_wifi_mock.current_config.sta.ssid[0] = 'a';
  g_esp_wifi_mock.start_hook = []() {
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  };
  TEST_ASSERT_EQUAL(ESP_OK, prestart_configured_matter_station(WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_storage_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  assert_prestart_listener_detached();
}

void test_matter_wifi_prestart_waits_for_sta_start_before_configuring_the_radio(void) {
  g_esp_wifi_mock.current_config.sta.ssid[0] = 'a';
  TEST_ASSERT_EQUAL(ESP_ERR_TIMEOUT, prestart_configured_matter_station(WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  assert_prestart_listener_detached();
}

void test_matter_wifi_prestart_ignores_unrelated_events(void) {
  g_esp_wifi_mock.current_config.sta.ssid[0] = 'a';
  g_esp_wifi_mock.start_hook = []() {
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, nullptr);
  };
  TEST_ASSERT_EQUAL(ESP_ERR_TIMEOUT, prestart_configured_matter_station(WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  assert_prestart_listener_detached();
}

void test_matter_wifi_prestart_detaches_listener_after_driver_error(void) {
  g_esp_wifi_mock.current_config.sta.ssid[0] = 'a';
  g_esp_wifi_mock.start_result_count = 1;
  g_esp_wifi_mock.start_results[0] = ESP_FAIL;
  TEST_ASSERT_EQUAL(ESP_FAIL, prestart_configured_matter_station(WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  assert_prestart_listener_detached();
}

void test_matter_discovery_allows_first_commissioning_without_wifi(void) {
  MatterDiscoveryStartup startup;
  DiscoveryBackend backend;
  TEST_ASSERT_TRUE(startup.on_init(false, Address::NONE) == Action::START);
  TEST_ASSERT_TRUE(backend.start(startup, true));
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::WAIT);
}

void test_matter_discovery_waits_for_station_ipv6_once_on_reboot(void) {
  MatterDiscoveryStartup startup;
  DiscoveryBackend backend;
  TEST_ASSERT_TRUE(startup.on_init(true, Address::NONE) == Action::WAIT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::ARM_TIMEOUT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::WAIT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
  TEST_ASSERT_TRUE(backend.start(startup, true));
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV6) == Action::WAIT);
  startup.disconnected();
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::WAIT);

  MatterDiscoveryStartup already_connected;
  TEST_ASSERT_TRUE(already_connected.on_init(true, Address::IPV6) == Action::START);
}

void test_matter_discovery_ipv4_fallback_requires_a_live_station(void) {
  MatterDiscoveryStartup startup;
  DiscoveryBackend backend;
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::ARM_TIMEOUT);
  startup.disconnected();
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV4_ONLY) == Action::WAIT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::ARM_TIMEOUT);
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::NONE) == Action::WAIT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::ARM_TIMEOUT);
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV4_ONLY) == Action::START);
  TEST_ASSERT_TRUE(backend.start(startup, true));
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::WAIT);
}

void test_matter_discovery_recovers_without_another_ip_event(void) {
  for (const auto address : {Address::IPV6, Address::IPV4_ONLY, Address::NONE}) {
    MatterDiscoveryStartup startup;
    DiscoveryBackend backend;
    const bool commissioned = address != Address::NONE;
    if (address == Address::IPV4_ONLY) {
      TEST_ASSERT_TRUE(startup.on_init(true, address) == Action::ARM_TIMEOUT);
      TEST_ASSERT_TRUE(startup.on_timeout(commissioned, address) == Action::START);
    } else {
      TEST_ASSERT_TRUE(startup.on_init(commissioned, address) == Action::START);
    }

    TEST_ASSERT_FALSE(backend.start(startup, false));
    TEST_ASSERT_EQUAL(0, backend.handoffs);
    TEST_ASSERT_EQUAL(1, backend.timers);
    TEST_ASSERT_TRUE(startup.on_timeout(commissioned, address) == Action::START);
    TEST_ASSERT_TRUE(backend.start(startup, true));
    TEST_ASSERT_EQUAL(2, backend.attempts);
    TEST_ASSERT_EQUAL(1, backend.handoffs);
    TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::WAIT);
    TEST_ASSERT_TRUE(startup.on_timeout(commissioned, address) == Action::WAIT);
  }
}

void test_matter_discovery_cancels_retries_on_station_loss(void) {
  MatterDiscoveryStartup startup;
  DiscoveryBackend backend;
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
  TEST_ASSERT_FALSE(backend.start(startup, false));
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::WAIT);
  startup.disconnected();
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV6) == Action::WAIT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV4_ONLY) == Action::ARM_TIMEOUT);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
  TEST_ASSERT_FALSE(backend.start(startup, false));
  TEST_ASSERT_TRUE(startup.on_timeout(true, Address::NONE) == Action::WAIT);
  TEST_ASSERT_EQUAL(0, backend.handoffs);
  TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
  TEST_ASSERT_TRUE(backend.start(startup, true));
}

void test_matter_discovery_bounds_retries_and_recovers_on_a_later_ip_event(void) {
  for (bool timer_available : {true, false}) {
    MatterDiscoveryStartup startup;
    DiscoveryBackend backend;
    backend.timer_available = timer_available;
    TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
    TEST_ASSERT_FALSE(backend.start(startup, false));
    const unsigned retries = timer_available ? MatterDiscoveryStartup::kMaxRetries : 0U;
    for (unsigned i = 0; i < retries; ++i) {
      TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV6) == Action::START);
      TEST_ASSERT_FALSE(backend.start(startup, false));
    }
    TEST_ASSERT_TRUE(startup.on_timeout(true, Address::IPV6) == Action::WAIT);
    TEST_ASSERT_EQUAL(retries, backend.timers);
    TEST_ASSERT_EQUAL(0, backend.handoffs);
    TEST_ASSERT_TRUE(startup.on_init(true, Address::IPV6) == Action::START);
    TEST_ASSERT_TRUE(backend.start(startup, true));
    TEST_ASSERT_EQUAL(1, backend.handoffs);
  }
}

void test_matter_raw_destination_uses_shared_direct_contract(void) {
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 11, &direct);
  TEST_ASSERT_TRUE(frontend.setup());
  const auto catalog = direct.emit_request(DirectRequest{"caps", "capabilities", "{}"});
  TEST_ASSERT_TRUE(catalog.find("\"traffic_generator_target_mac\":true") != std::string::npos);
  const auto result = direct.emit_request(DirectRequest{
      "raw", "update_sensing", R"({"traffic_generator_target_mac":"10:b4:1d:e8:ec:00"})"});
  TEST_ASSERT_TRUE(result.find("\"accepted\":true") != std::string::npos);
  const auto state = direct.emit_request(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(state.find("\"traffic_generator_target_mac\":\"10:b4:1d:e8:ec:00\"") != std::string::npos);
}

void test_matter_frontend_setup_registers_runtime_listener(void) {
  frontend_runtime_shim::state.snapshot.threshold = 3.25f;

  MockMatterBindings bindings;
  MatterFrontend frontend(&bindings, 7);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend.is_setup_complete());
  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_listener != &frontend);
  TEST_ASSERT_EQUAL_FLOAT(3.25f, frontend.snapshot().threshold);
}

void test_matter_frontend_setup_fails_without_bindings(void) {
  MatterFrontend frontend(nullptr, 1);
  TEST_ASSERT_FALSE(frontend.setup());
}

void test_matter_frontend_setup_fails_when_runtime_setup_fails(void) {
  frontend_runtime_shim::state.setup_result = false;

  MockMatterBindings bindings;
  MatterFrontend frontend(&bindings, 1);
  TEST_ASSERT_FALSE(frontend.setup());
  TEST_ASSERT_FALSE(frontend.is_setup_complete());
}

void test_matter_frontend_loop_and_shutdown_forward_to_runtime(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  {
    MatterFrontend frontend(&bindings, 2, &direct);
    TEST_ASSERT_TRUE(frontend.setup());
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
    direct.emit_client_count(1U);
    frontend.loop();
    TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.loop_calls);
    TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);
    direct.emit_client_count(0U);
    frontend.loop();
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
  }
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.shutdown_called);
}

void test_matter_diagnostics_report_latest_frontend_loop_separately_from_runtime_average(void) {
  class TimedBindings : public MockMatterBindings {
   public:
    int64_t duration_us{6250};
    void flush_pending() override { esp_timer_mock::advance(duration_us); }
  } bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 2, &direct);
  TEST_ASSERT_TRUE(frontend.setup());
  frontend_runtime_shim::state.diagnostics.performance.window_ready = true;
  frontend_runtime_shim::state.diagnostics.performance.loop_average_us = 75;
  esp_timer_mock::reset(0, 0);
  const auto diagnostics = [&]() {
    return direct.emit_request(DirectRequest{
        "", "read_diagnostics", R"({"fields":["loop_time_ms","loop_avg_us"]})",
        "/espectre/v1/diagnostics", "GET"});
  };
  TEST_ASSERT_TRUE(diagnostics().find("\"loop_time_ms\":0.000000") != std::string::npos);
  frontend.loop();
  esp_timer_mock::advance(2000000);
  const std::string first = diagnostics();
  TEST_ASSERT_TRUE(first.find("\"loop_time_ms\":6.250000") != std::string::npos);
  TEST_ASSERT_TRUE(first.find("\"loop_avg_us\":75") != std::string::npos);
  bindings.duration_us = 1250;
  frontend.loop();
  const std::string second = diagnostics();
  TEST_ASSERT_TRUE(second.find("\"loop_time_ms\":1.250000") != std::string::npos);
  TEST_ASSERT_TRUE(second.find("\"loop_avg_us\":75") != std::string::npos);
}

void test_matter_frontend_defers_direct_until_runtime_services_are_armed(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 2, &direct);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(0, direct_http_service_mock::state.setup_calls);

  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);

  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.shutdown_called);
  TEST_ASSERT_FALSE(direct_http_service_mock::state.running);
}

void test_matter_frontend_defers_runtime_allocation_until_services_are_armed(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 2, &direct);

  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  TEST_ASSERT_FALSE(frontend.is_setup_complete());
  TEST_ASSERT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_EQUAL(0, direct_http_service_mock::state.setup_calls);

  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_TRUE(frontend.is_setup_complete());
  TEST_ASSERT_NOT_NULL(frontend_runtime_shim::state.last_listener);
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
}

void test_matter_frontend_keeps_runtime_disarmed_when_deferred_direct_setup_fails(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 2, &direct);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  TEST_ASSERT_TRUE(frontend.setup());
  direct_http_service_mock::state.setup_result = false;

  TEST_ASSERT_FALSE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(2, direct_http_service_mock::state.setup_calls);
}

void test_matter_frontend_motion_and_periodic_callbacks_publish_bindings(void) {
  MockMatterBindings bindings;
  MatterFrontend frontend(&bindings, 3);
  TEST_ASSERT_TRUE(frontend.setup());

  RuntimeSnapshot not_ready{};
  not_ready.ready_to_publish = false;
  frontend.on_motion_state_changed(not_ready);
  TEST_ASSERT_EQUAL(0, matter_bindings_mock::state.motion_events.size());

  RuntimeSnapshot ready_motion = make_ready_snapshot(true);
  frontend.on_motion_state_changed(ready_motion);
  TEST_ASSERT_EQUAL(0, matter_bindings_mock::state.motion_events.size());
  frontend.loop();
  TEST_ASSERT_EQUAL(1, matter_bindings_mock::state.motion_events.size());
  TEST_ASSERT_TRUE(matter_bindings_mock::state.motion_events[0].motion_detected);

  RuntimeSnapshot ready_idle = make_ready_snapshot(false);
  frontend.on_periodic_update(ready_idle, 128);
  TEST_ASSERT_EQUAL(1, matter_bindings_mock::state.motion_events.size());
}

void test_matter_frontend_restores_occupancy_from_the_first_ready_snapshot(void) {
  MockMatterBindings bindings;
  MatterFrontend frontend(&bindings, 3);
  TEST_ASSERT_TRUE(frontend.setup());
  auto &backend = frontend_runtime_shim::state;
  const auto &events = matter_bindings_mock::state.motion_events;

  // The motion edge and readiness can arrive in the same loop.
  backend.snapshot = make_ready_snapshot(true);
  backend.last_listener->on_motion_state_changed(backend.snapshot);
  backend.emit_threshold_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_EQUAL(1U, events.size());
  TEST_ASSERT_TRUE(events.back().motion_detected);

  // Losing Wi-Fi resets motion while the detector cannot report occupancy.
  backend.snapshot = RuntimeSnapshot{};
  backend.last_listener->on_motion_state_changed(backend.snapshot);
  backend.emit_threshold_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_EQUAL(1U, events.size());

  // The room is idle after recalibration, so there is no new motion edge.
  backend.snapshot = make_ready_snapshot(false);
  backend.emit_threshold_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_TRUE(frontend.snapshot().ready_to_publish);
  TEST_ASSERT_EQUAL(2U, events.size());
  TEST_ASSERT_FALSE(events.back().motion_detected);
}

void test_matter_frontend_defers_live_telemetry_serialization_until_after_runtime_loop(void) {
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 3, &direct);
  frontend.set_runtime_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);
  frontend.loop();

  frontend.on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(7.5f, 2.25f));
  TEST_ASSERT_EQUAL(0, direct_http_service_mock::state.published_events.size());
  frontend.loop();
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.published_events.size());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events[0].replaceable_telemetry);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events[0].data_json.find(
                       "\"score\":7.5") != std::string::npos);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events[0].data_json.find(
                       "\"threshold\"") == std::string::npos);
}

void test_matter_frontend_threshold_and_calibration_callbacks_update_runtime_snapshot(void) {
  MockMatterBindings bindings;
  MatterFrontend frontend(&bindings, 4);
  TEST_ASSERT_TRUE(frontend.setup());

  RuntimeSnapshot threshold_snapshot = make_ready_snapshot(false);
  threshold_snapshot.threshold = 4.25f;
  frontend_runtime_shim::state.last_listener->on_threshold_changed(threshold_snapshot);
  TEST_ASSERT_EQUAL_FLOAT(4.25f, frontend.snapshot().threshold);

  RuntimeSnapshot calibrating = make_ready_snapshot(false);
  calibrating.calibrating = true;
  frontend_runtime_shim::state.last_listener->on_calibration_started(calibrating);
  TEST_ASSERT_TRUE(frontend.snapshot().calibrating);

  RuntimeSnapshot finished = make_ready_snapshot(false);
  finished.calibrating = false;
  frontend_runtime_shim::state.last_listener->on_calibration_finished(finished, false);
  TEST_ASSERT_FALSE(frontend.snapshot().calibrating);
}

void test_matter_frontend_publishes_sensing_on_both_readiness_edges(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 8, &direct);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  for (bool ready : {true, false}) {
    RuntimeSnapshot snapshot = make_ready_snapshot(false);
    snapshot.ready_to_publish = ready;
    frontend_runtime_shim::state.last_listener->on_motion_state_changed(snapshot);
    direct_http_service_mock::state.published_events.clear();
    frontend.on_sensing_readiness_changed(snapshot);
    TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.published_events.size());
    const auto &event = direct_http_service_mock::state.published_events[0];
    TEST_ASSERT_EQUAL_STRING("sensing", event.event_name.c_str());
    TEST_ASSERT_TRUE(event.data_json.find(ready ? "\"ready\":true" : "\"ready\":false") !=
                     std::string::npos);
  }
}

void test_matter_frontend_runtime_fault_is_reported(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 8, &direct);
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  frontend.set_runtime_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  frontend.on_runtime_fault("wifi disconnected");
  TEST_ASSERT_EQUAL(1, matter_bindings_mock::state.faults.size());
  TEST_ASSERT_EQUAL_STRING("wifi disconnected", matter_bindings_mock::state.faults[0].c_str());
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.published_events.size());
  const auto &event = direct_http_service_mock::state.published_events[0];
  TEST_ASSERT_EQUAL_STRING("fault", event.event_name.c_str());
  TEST_ASSERT_TRUE(event.data_json.find("\"protocol_version\"") == std::string::npos);
  TEST_ASSERT_TRUE(event.data_json.find("\"device_id\"") == std::string::npos);
  TEST_ASSERT_TRUE(event.data_json.find("\"message\":\"wifi disconnected\"") !=
                   std::string::npos);
}

void test_matter_frontend_exposes_runtime_tuning_over_direct_http(void) {
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  config.runtime_detector_selection_enabled = true;
  frontend_runtime_shim::state.diagnostics.platform.free_memory_bytes = 4096U;
  frontend_runtime_shim::state.diagnostics.platform.minimum_free_memory_bytes = 2048U;
  frontend_runtime_shim::state.diagnostics.platform.largest_free_memory_block_bytes = 1024U;
  frontend_runtime_shim::state.diagnostics.platform.cpu_frequency_mhz = 160U;
  frontend_runtime_shim::state.diagnostics.performance.window_ready = true;
  frontend_runtime_shim::state.diagnostics.performance.runtime_load_percent = 12.5f;
  frontend_runtime_shim::state.diagnostics.performance.detection_timing_supported = true;
  frontend_runtime_shim::state.diagnostics.performance.detection_samples = 4U;

  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 9, &direct);
  frontend.set_runtime_config(config);

  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
  TEST_ASSERT_EQUAL(ESPECTRE_DIRECT_HTTP_PORT, direct_http_service_mock::state.last_config.port);

  const std::string info = direct.emit_request(
      DirectRequest{"", "device", "{}", "/espectre/v1/device", "GET"});
  TEST_ASSERT_TRUE(info.find("\"frontend\":\"matter\"") != std::string::npos);
  TEST_ASSERT_TRUE(info.find("\"device_id\":\"0123456789abcdef\"") != std::string::npos);

  const std::string sensing = direct.emit_request(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(sensing.find("\"enabled\":true") != std::string::npos);

  const std::string diagnostics = direct.emit_request(
      DirectRequest{"", "read_diagnostics", R"({"fields":["*"]})", "/espectre/v1/diagnostics", "GET"});
  TEST_ASSERT_TRUE(diagnostics.find("\"generator_pps\":0") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"traffic_tx_pps\":0") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_callback_pps\":0") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"free_memory_kb\":4") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"runtime_load_percent\":12.5") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"detection_samples\":4") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"direct_event_clients\"") == std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"direct_rejected_connections\"") == std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"direct_dropped_telemetry_events\"") == std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"direct_http\":{") != std::string::npos);

  frontend_runtime_shim::state.diagnostics.traffic.generator_packets_total = 10U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 8U;
  frontend_runtime_shim::state.diagnostics_sample.traffic_tx_pps = 10.0f;
  frontend_runtime_shim::state.diagnostics_sample.csi_callback_pps = 8.0f;
  frontend.on_periodic_update(make_ready_snapshot(false), 8U);
  const std::string sampled_diagnostics = direct.emit_request(
      DirectRequest{"", "read_diagnostics", R"({"fields":["*"]})", "/espectre/v1/diagnostics", "GET"});
  TEST_ASSERT_TRUE(sampled_diagnostics.find("\"traffic_tx_pps\":0") == std::string::npos);
  TEST_ASSERT_TRUE(sampled_diagnostics.find("\"csi_callback_pps\":0") == std::string::npos);

  const std::string detector = direct.emit_request(
      DirectRequest{"detector-1", "update_sensing", "{\"detector\":\"high_accuracy\"}"});
  TEST_ASSERT_TRUE(detector.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_detector_calls);
  TEST_ASSERT_EQUAL(static_cast<int>(DetectionAlgorithm::HIGH_ACCURACY),
                    static_cast<int>(frontend_runtime_shim::state.last_detector));
}

void test_matter_frontend_raw_session_uses_shared_controller_and_recovers(void) {
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 10, &direct);
  frontend.set_runtime_config(config);
  TEST_ASSERT_TRUE(frontend.setup());

  std::string raw_message;
  TEST_ASSERT_TRUE(direct.emit_raw_session_request(&raw_message));
  TEST_ASSERT_TRUE(direct_http_service_mock::state.raw_session_active);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION,
                    frontend.runtime_.operation_state());

  const std::string busy = direct.emit_request(
      DirectRequest{"raw-busy", "update_sensing", "{\"enabled\":false}"});
  TEST_ASSERT_TRUE(busy.find("\"code\":\"busy_raw_collection\"") != std::string::npos);
  TEST_ASSERT_TRUE(frontend.runtime_.services_armed());

  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::WIFI_LOST));
  TEST_ASSERT_FALSE(direct_http_service_mock::state.raw_session_active);
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING,
                    frontend.runtime_.operation_state());
}

void test_matter_wifi_reports_the_saved_pin_and_blocks_raw_csi_until_rollback_finishes(void) {
  esp_timer_mock::reset(0, 0);
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  std::memcpy(g_esp_wifi_mock.current_ap_info.ssid, "MatterLab", sizeof("MatterLab"));
  const uint8_t ap_bssid[] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
  std::memcpy(g_esp_wifi_mock.current_ap_info.bssid, ap_bssid, sizeof(ap_bssid));

  WifiBssidPinService pins;
  WifiBssidPinServiceConfig pin_config;
  pin_config.station_state_getter = []() {
    const auto wifi = read_direct_wifi_snapshot();
    return WifiBssidPinStationState{true, wifi.connected, true, wifi.ssid, wifi.bssid};
  };
  pin_config.apply_callback = [](const std::string &, std::string *, bool *) { return true; };
  TEST_ASSERT_EQUAL(ESP_OK, pins.setup(pin_config));
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 11, &direct);
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  frontend.set_runtime_config(config);
  frontend.set_wifi_bssid_pin_service(pins);
  TEST_ASSERT_TRUE(frontend.setup());
  const auto wifi_resource = [&direct]() {
    return direct.emit_request(DirectRequest{"", "wifi", "{}", "/espectre/v1/wifi", "GET"});
  };
  const auto automatic = wifi_resource();
  TEST_ASSERT_TRUE(automatic.find(R"("bssid":"02:11:22:33:44:55")") != std::string::npos);
  TEST_ASSERT_TRUE(automatic.find(R"("pinned_bssid":"")") != std::string::npos);

  TEST_ASSERT_TRUE(pins.request_update("02:11:22:33:44:55", nullptr));
  auto request = direct.emit_deferred_request(
      1U, DirectRequest{"pin", "set_wifi_bssid", R"({"bssid":"02:AA:BB:CC:DD:EE"})"});
  TEST_ASSERT_TRUE(static_cast<bool>(request.response_sent_callback));
  request.response_sent_callback(true);
  const auto verifying = wifi_resource();
  TEST_ASSERT_TRUE(verifying.find(R"("apply_state":"verifying")") != std::string::npos);
  TEST_ASSERT_TRUE(verifying.find(R"("pinned_bssid":"02:11:22:33:44:55")") != std::string::npos);
  TEST_ASSERT_TRUE(verifying.find("\"apply_message\":\"" + pins.apply_message() + "\"") != std::string::npos);
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());

  esp_timer_mock::advance(pin_config.candidate_timeout_ms * 1000LL);
  pins.loop();
  TEST_ASSERT_TRUE(wifi_resource().find(R"("apply_state":"rolling_back")") != std::string::npos);
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());
  pins.notify_station_changed();
  pins.loop();
  TEST_ASSERT_TRUE(wifi_resource().find(R"("apply_state":"rolled_back")") != std::string::npos);
  TEST_ASSERT_TRUE(direct.emit_raw_session_request());
  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::REQUESTED));

  std::memcpy(g_esp_wifi_mock.current_ap_info.ssid, "OtherNet", sizeof("OtherNet"));
  TEST_ASSERT_TRUE(wifi_resource().find(R"("pinned_bssid":"")") != std::string::npos);
}

void test_matter_peer_discovery_includes_the_responder_without_network_answers(void) {
  const uint8_t station_mac[6] = {0x02, 0x11, 0xaa, 0xbb, 0xcc, 0x01};
  std::memcpy(g_esp_mac_mock.mac, station_mac, sizeof(station_mac));
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 11, &direct);
  frontend.set_runtime_config(config);
  TEST_ASSERT_TRUE(frontend.setup());

  const auto request = direct.emit_deferred_request(
      42U, DirectRequest{"", "devices", "{}", "/espectre/v1/devices", "GET"});
  TEST_ASSERT_TRUE(request.deferred);
  g_mdns_mock.async_get_results_finished = true;
  esp_timer_mock::advance(ESPECTRE_PEER_DISCOVERY_TIMEOUT_MS * 1000LL);
  frontend.loop();

  TEST_ASSERT_EQUAL(42U, direct_http_service_mock::state.last_completed_token);
  const auto &response = direct_http_service_mock::state.last_deferred_response;
  TEST_ASSERT_TRUE(response.find(R"("rejected_results":0)") != std::string::npos);
  TEST_ASSERT_TRUE(response.find(R"("device_id":"0123456789abcdef")") != std::string::npos);
  TEST_ASSERT_TRUE(response.find(R"("hostname":"0211AABBCC01")") != std::string::npos);
  TEST_ASSERT_TRUE(response.find(R"("frontend":"matter")") != std::string::npos);
}

void test_matter_direct_exposes_common_wifi_and_node_label_capabilities(void) {
  RuntimeConfig config;
  config.device_id = 0x0123456789abcdefULL;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 11, &direct);
  frontend.set_runtime_config(config);
  std::vector<std::string> bssid_updates;
  std::vector<bool> bssid_forces;
  frontend.set_wifi_bssid_pin_setter(
      [&bssid_updates, &bssid_forces](const std::string &bssid, bool force,
                                     std::string *message) {
        bssid_updates.push_back(bssid);
        bssid_forces.push_back(force);
        if (message != nullptr) *message = "Matter BSSID transaction started";
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());

  const std::string default_info = direct.emit_request(
      DirectRequest{"", "device", "{}", "/espectre/v1/device", "GET"});
  TEST_ASSERT_TRUE(default_info.find("\"name\":\"ESPectre ESP32 abcdef\"") != std::string::npos);
  TEST_ASSERT_TRUE(default_info.find("\"label\":\"\"") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("ESPectre ESP32 abcdef", frontend.peer_discovery_.local_candidate_.name.c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre 0123456789abcdef",
                           frontend.peer_discovery_.local_candidate_.instance.c_str());

  const std::string capabilities = direct.emit_request(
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

  const std::string scan = direct.emit_request(
      DirectRequest{"scan", "scan_wifi", "{}"});
  auto pin_request = direct.emit_deferred_request(
      77U, DirectRequest{"pin", "set_wifi_bssid",
                         "{\"bssid\":\"E6:FA:C4:20:19:DE\",\"force\":true}"});
  TEST_ASSERT_TRUE(bssid_updates.empty());
  TEST_ASSERT_TRUE(pin_request.response.find("\"accepted\":true") != std::string::npos);
  pin_request.response_sent_callback(true);
  const std::string unpin = direct.emit_request(
      DirectRequest{"unpin", "clear_wifi_bssid", "{}"});
  const std::string credential_reset = direct.emit_request(
      DirectRequest{"reset", "clear_wifi_credentials", "{}"});
  TEST_ASSERT_TRUE(scan.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(unpin.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(2, static_cast<int>(bssid_updates.size()));
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", bssid_updates[0].c_str());
  TEST_ASSERT_TRUE(bssid_updates[1].empty());
  TEST_ASSERT_TRUE(bssid_forces[0]);
  TEST_ASSERT_FALSE(bssid_forces[1]);
  TEST_ASSERT_TRUE(credential_reset.find("\"code\":\"unsupported\"") != std::string::npos);

  const std::string label = direct.emit_request(
      DirectRequest{"label", "update_device", "{\"label\":\"Kitchen Matter\"}"});
  TEST_ASSERT_TRUE(label.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("Kitchen Matter", matter_bindings_mock::state.node_label.c_str());
  const std::string info = direct.emit_request(
      DirectRequest{"", "device", "{}", "/espectre/v1/device", "GET"});
  const std::string visible_config = direct.emit_request(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(info.find("\"label\":\"Kitchen Matter\"") != std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("Kitchen Matter") == std::string::npos);
}

void test_matter_frontend_waits_for_stored_pin_before_first_operational_start(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 12, &direct);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  frontend.prepare_for_wifi_reconfigure();
  TEST_ASSERT_FALSE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_FALSE(frontend.is_setup_complete());
  TEST_ASSERT_FALSE(direct_http_service_mock::state.running);
  frontend.resume_after_wifi_reconfigure();
  frontend.loop();
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
}

static void check_late_matter_rollback(bool already_started, bool reject_rollback = false) {
  esp_timer_mock::reset(0, 0);
  WifiBssidPinStationState station{true, true, true, "MatterLab", "02:11:22:33:44:55"};
  WifiBssidPinService pins;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 12, &direct);
  WifiBssidPinServiceConfig config;
  config.station_state_getter = [&]() { return station; };
  int apply_calls = 0;
  config.apply_callback = [&](const std::string &, std::string *, bool *) {
    station.connected = station.has_ipv4 = false;
    return ++apply_calls == 1 || !reject_rollback;
  };
  config.prepare_callback = [&]() { frontend.prepare_for_wifi_reconfigure(); };
  config.resume_callback = [&]() { frontend.resume_after_wifi_reconfigure(); };
  WifiBssidPinService before_reboot;
  TEST_ASSERT_EQUAL(ESP_OK, before_reboot.setup(config));
  TEST_ASSERT_TRUE(before_reboot.request_update(station.bssid, nullptr));
  TEST_ASSERT_EQUAL(ESP_OK, pins.setup(config));
  frontend.set_wifi_bssid_pin_service(pins);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(already_started));

  // The station joined a different AP while the pinned one was offline.
  station.bssid = "02:AA:BB:CC:DD:EE";
  pins.notify_station_changed();
  pins.loop();
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  esp_timer_mock::advance(config.candidate_timeout_ms * 1000LL);
  pins.loop();
  if (!reject_rollback) {
    esp_timer_mock::advance(config.candidate_timeout_ms * 1000LL);
    pins.loop();
  }
  frontend.loop();
  TEST_ASSERT_EQUAL(2, apply_calls);
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_FALSE(pins.apply_pending());
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(already_started, direct_http_service_mock::state.running);
  if (!already_started) TEST_ASSERT_FALSE(frontend.set_runtime_services_armed(true));

  station.bssid = pins.stored_bssid();
  station.connected = station.has_ipv4 = true;
  pins.notify_station_changed();
  pins.loop();
  frontend.loop();
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::ROLLED_BACK);
  if (!already_started) {
    TEST_ASSERT_FALSE(frontend.runtime_services_armed());
    TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  }
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
}

void test_matter_frontend_resumes_after_late_rollback(void) { check_late_matter_rollback(true); }

void test_matter_frontend_starts_after_late_rollback(void) { check_late_matter_rollback(false); }

void test_matter_frontend_starts_when_the_stored_ap_returns_after_driver_failure(void) {
  check_late_matter_rollback(false, true);
}

void test_matter_direct_can_verify_the_current_ap_after_driver_failure(void) {
  esp_timer_mock::reset(0, 0);
  WifiBssidPinStationState station{true, true, true, "MatterLab", "02:11:22:33:44:55"};
  WifiBssidPinService pins;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 12, &direct);
  WifiBssidPinServiceConfig config;
  config.station_state_getter = [&]() { return station; };
  int apply_calls = 0;
  config.apply_callback = [&](const std::string &, std::string *, bool *) { return ++apply_calls == 1; };
  config.prepare_callback = [&]() { frontend.prepare_for_wifi_reconfigure(); };
  config.resume_callback = [&]() { frontend.resume_after_wifi_reconfigure(); };
  TEST_ASSERT_EQUAL(ESP_OK, pins.setup(config));
  frontend.set_wifi_bssid_pin_service(pins);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_TRUE(pins.request_update(station.bssid, nullptr));
  auto change = direct.emit_deferred_request(
      1U, DirectRequest{"pin", "set_wifi_bssid", R"({"bssid":"02:AA:BB:CC:DD:EE"})"});
  TEST_ASSERT_TRUE(static_cast<bool>(change.response_sent_callback));
  change.response_sent_callback(true);
  esp_timer_mock::advance(config.candidate_timeout_ms * 1000LL);
  pins.loop();
  pins.notify_station_changed();
  pins.loop();
  frontend.loop();
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);

  auto verify = direct.emit_deferred_request(
      2U, DirectRequest{"verify", "set_wifi_bssid", R"({"bssid":"02:11:22:33:44:55"})"});
  TEST_ASSERT_TRUE(static_cast<bool>(verify.response_sent_callback));
  verify.response_sent_callback(true);
  frontend.loop();
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::APPLIED);
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(2, apply_calls);
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
}

void test_matter_direct_stop_survives_pin_change_automatic_reapply_and_rollback(void) {
  esp_timer_mock::reset(0, 0);
  WifiBssidPinStationState station{true, true, true, "MatterLab", "02:11:22:33:44:55"};
  WifiBssidPinService pins;
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 12, &direct);
  WifiBssidPinServiceConfig config;
  config.station_state_getter = [&]() { return station; };
  config.apply_callback = [&](const std::string &, std::string *, bool *) {
    station.connected = station.has_ipv4 = false;
    return true;
  };
  config.prepare_callback = [&]() { frontend.prepare_for_wifi_reconfigure(); };
  config.resume_callback = [&]() { frontend.resume_after_wifi_reconfigure(); };
  TEST_ASSERT_EQUAL(ESP_OK, pins.setup(config));
  frontend.set_wifi_bssid_pin_service(pins);
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  const auto stop = direct.emit_request(DirectRequest{"stop", "update_sensing", R"({"enabled":false})"});
  TEST_ASSERT_TRUE(stop.find(R"("accepted":true)") != std::string::npos);
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());

  auto reconnect = [&](const char *bssid) {
    station.bssid = bssid;
    station.connected = station.has_ipv4 = true;
    pins.notify_station_changed();
    pins.loop();
    frontend.loop();
  };
  auto change = direct.emit_deferred_request(
      1U, DirectRequest{"pin", "set_wifi_bssid", R"({"bssid":"02:AA:BB:CC:DD:EE"})"});
  TEST_ASSERT_TRUE(static_cast<bool>(change.response_sent_callback));
  change.response_sent_callback(true);
  TEST_ASSERT_TRUE(pins.apply_pending());
  reconnect("02:AA:BB:CC:DD:EE");
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::APPLIED);
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());

  // Roaming away from the saved AP triggers automatic pin enforcement.
  reconnect("02:11:22:33:44:55");
  TEST_ASSERT_TRUE(pins.apply_pending());
  reconnect("02:AA:BB:CC:DD:EE");
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::APPLIED);
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());

  TEST_ASSERT_TRUE(pins.request_update("02:11:22:33:44:55", nullptr));
  esp_timer_mock::advance(config.candidate_timeout_ms * 1000LL);
  pins.loop();
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::ROLLING_BACK);
  reconnect("02:AA:BB:CC:DD:EE");
  TEST_ASSERT_TRUE(pins.apply_state() == WifiBssidPinApplyState::ROLLED_BACK);
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
  direct.emit_request(DirectRequest{"start", "update_sensing", R"({"enabled":true})"});
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
}

void test_matter_frontend_quiesces_sensing_while_wifi_is_reconfigured(void) {
  MockMatterBindings bindings;
  MockDirectHttpService direct;
  MatterFrontend frontend(&bindings, 12, &direct);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
  const int initial_set_services_armed_calls =
      frontend_runtime_shim::state.set_services_armed_calls;

  frontend.prepare_for_wifi_reconfigure();
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_EQUAL(initial_set_services_armed_calls + 1,
                    frontend_runtime_shim::state.set_services_armed_calls);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);

  // A delayed DNS-SD notification can repeat operational startup while the
  // station is still verifying the BSSID or rolling back to the previous AP.
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  frontend.loop();
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_EQUAL(initial_set_services_armed_calls + 1,
                    frontend_runtime_shim::state.set_services_armed_calls);
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);

  frontend.resume_after_wifi_reconfigure();
  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(true));
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  frontend.loop();
  TEST_ASSERT_TRUE(frontend.runtime_services_armed());
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_EQUAL(initial_set_services_armed_calls + 2,
                    frontend_runtime_shim::state.set_services_armed_calls);

  TEST_ASSERT_TRUE(frontend.set_runtime_services_armed(false));
  frontend.prepare_for_wifi_reconfigure();
  frontend.resume_after_wifi_reconfigure();
  frontend.loop();
  TEST_ASSERT_FALSE(frontend.runtime_services_armed());
}

void test_matter_station_reads_live_ipv4_without_waiting_for_an_ip_event(void) {
  g_esp_netif_mock.ip_addr = 0x6401A8C0U;
  TEST_ASSERT_EQUAL(g_esp_netif_mock.ip_addr, read_matter_station_ipv4());

  // The old lease may still be visible while the interface is down.
  g_esp_netif_mock.netif_up = false;
  TEST_ASSERT_EQUAL(0U, read_matter_station_ipv4());

  // Association can complete before DHCP on the next access point.
  g_esp_netif_mock.netif_up = true;
  g_esp_netif_mock.ip_addr = 0U;
  TEST_ASSERT_EQUAL(0U, read_matter_station_ipv4());
  g_esp_netif_mock.ip_addr = 0x6501A8C0U;
  TEST_ASSERT_EQUAL(g_esp_netif_mock.ip_addr, read_matter_station_ipv4());
}

void test_matter_station_rejects_ipv4_without_a_live_association_or_netif(void) {
  g_esp_wifi_mock.get_ap_info_result = ESP_FAIL;
  TEST_ASSERT_EQUAL(0U, read_matter_station_ipv4());
  g_esp_wifi_mock.get_ap_info_result = ESP_OK;
  g_esp_netif_mock.get_ip_info_result = ESP_FAIL;
  TEST_ASSERT_EQUAL(0U, read_matter_station_ipv4());
  g_esp_netif_mock.get_ip_info_result = ESP_OK;
  g_esp_netif_mock.handle_available = false;
  TEST_ASSERT_EQUAL(0U, read_matter_station_ipv4());
}

void test_matter_community_device_information(void) {
  TEST_ASSERT_EQUAL_STRING("Francesco Pace", kMatterVendorName);
  TEST_ASSERT_EQUAL_STRING("ESPectre", kMatterProductName);
  TEST_ASSERT_TRUE(matter_hardware_version_string("esp32") == "ESP32");
  TEST_ASSERT_TRUE(matter_hardware_version_string("esp32c3") == "ESP32_C3");
  TEST_ASSERT_TRUE(matter_hardware_version_string("esp32c5") == "ESP32_C5");
  TEST_ASSERT_TRUE(matter_hardware_version_string("esp32c6") == "ESP32_C6");
  TEST_ASSERT_TRUE(matter_hardware_version_string("esp32s3") == "ESP32_S3");
}

void test_matter_surface_mapping_helpers(void) {
  RuntimeSnapshot snapshot = make_ready_snapshot(true);

  TEST_ASSERT_TRUE(snapshot_to_motion_detected(snapshot));

  const uint8_t mac[6] = {0x10, 0xB4, 0x1D, 0xE8, 0xEC, 0x00};
  const std::string serial = matter_serial_number_from_mac(mac);
  TEST_ASSERT_EQUAL_STRING("ESPECTRE-10B41DE8EC00", serial.c_str());
  TEST_ASSERT_TRUE(serial.size() <= 32U);
}

int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_matter_commissioned_boot_skips_grace_even_after_a_long_wifi_outage);
  RUN_TEST(test_matter_commissioning_grace_expires_once_across_tick_wrap);
  RUN_TEST(test_matter_wifi_prestart_leaves_an_unconfigured_station_to_commissioning);
  RUN_TEST(test_matter_wifi_prestart_leaves_association_and_credentials_to_matter);
  RUN_TEST(test_matter_wifi_prestart_waits_for_sta_start_before_configuring_the_radio);
  RUN_TEST(test_matter_wifi_prestart_ignores_unrelated_events);
  RUN_TEST(test_matter_wifi_prestart_detaches_listener_after_driver_error);
  RUN_TEST(test_matter_discovery_allows_first_commissioning_without_wifi);
  RUN_TEST(test_matter_discovery_waits_for_station_ipv6_once_on_reboot);
  RUN_TEST(test_matter_discovery_ipv4_fallback_requires_a_live_station);
  RUN_TEST(test_matter_discovery_recovers_without_another_ip_event);
  RUN_TEST(test_matter_discovery_cancels_retries_on_station_loss);
  RUN_TEST(test_matter_discovery_bounds_retries_and_recovers_on_a_later_ip_event);
  RUN_TEST(test_matter_raw_destination_uses_shared_direct_contract);
  RUN_TEST(test_matter_frontend_setup_registers_runtime_listener);
  RUN_TEST(test_matter_frontend_setup_fails_without_bindings);
  RUN_TEST(test_matter_frontend_setup_fails_when_runtime_setup_fails);
  RUN_TEST(test_matter_frontend_loop_and_shutdown_forward_to_runtime);
  RUN_TEST(test_matter_diagnostics_report_latest_frontend_loop_separately_from_runtime_average);
  RUN_TEST(test_matter_frontend_defers_direct_until_runtime_services_are_armed);
  RUN_TEST(test_matter_frontend_defers_runtime_allocation_until_services_are_armed);
  RUN_TEST(test_matter_frontend_keeps_runtime_disarmed_when_deferred_direct_setup_fails);
  RUN_TEST(test_matter_frontend_motion_and_periodic_callbacks_publish_bindings);
  RUN_TEST(test_matter_frontend_restores_occupancy_from_the_first_ready_snapshot);
  RUN_TEST(test_matter_frontend_defers_live_telemetry_serialization_until_after_runtime_loop);
  RUN_TEST(test_matter_frontend_threshold_and_calibration_callbacks_update_runtime_snapshot);
  RUN_TEST(test_matter_frontend_runtime_fault_is_reported);
  RUN_TEST(test_matter_frontend_publishes_sensing_on_both_readiness_edges);
  RUN_TEST(test_matter_frontend_exposes_runtime_tuning_over_direct_http);
  RUN_TEST(test_matter_frontend_raw_session_uses_shared_controller_and_recovers);
  RUN_TEST(test_matter_wifi_reports_the_saved_pin_and_blocks_raw_csi_until_rollback_finishes);
  RUN_TEST(test_matter_peer_discovery_includes_the_responder_without_network_answers);
  RUN_TEST(test_matter_direct_exposes_common_wifi_and_node_label_capabilities);
  RUN_TEST(test_matter_frontend_waits_for_stored_pin_before_first_operational_start);
  RUN_TEST(test_matter_frontend_resumes_after_late_rollback);
  RUN_TEST(test_matter_frontend_starts_after_late_rollback);
  RUN_TEST(test_matter_frontend_starts_when_the_stored_ap_returns_after_driver_failure);
  RUN_TEST(test_matter_direct_can_verify_the_current_ap_after_driver_failure);
  RUN_TEST(test_matter_direct_stop_survives_pin_change_automatic_reapply_and_rollback);
  RUN_TEST(test_matter_frontend_quiesces_sensing_while_wifi_is_reconfigured);
  RUN_TEST(test_matter_station_reads_live_ipv4_without_waiting_for_an_ip_event);
  RUN_TEST(test_matter_station_rejects_ipv4_without_a_live_association_or_netif);
  RUN_TEST(test_matter_community_device_information);
  RUN_TEST(test_matter_surface_mapping_helpers);
  return UNITY_END();
}
