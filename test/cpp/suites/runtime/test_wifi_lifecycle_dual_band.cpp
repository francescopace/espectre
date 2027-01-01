/*
 * ESPectre - Dual-Band Wi-Fi Lifecycle Unit Tests
 *
 * Unit tests for the CSI radio policy on parts that can associate on either
 * band. Built with CONFIG_SOC_WIFI_SUPPORT_5G forced on, so this suite covers
 * the per-band ESP-IDF APIs the single-band suite never reaches.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include "esp_event.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "wifi_band_helpers.h"
#include "wifi_lifecycle.h"
#include "standalone_wifi_service.h"

using namespace espectre;

extern "C" esp_err_t __wrap_esp_wifi_connect(void);
extern "C" esp_err_t __real_esp_wifi_connect(void) { return esp_wifi_connect(); }

namespace {

constexpr uint16_t EXPECTED_PROTOCOL_2G =
    WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
constexpr uint16_t EXPECTED_PROTOCOL_5G =
    WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_11AC;

}  // namespace

void setUp(void) {
  esp_event_mock_reset();
  esp_netif_mock_reset();
  esp_timer_mock::reset();
  esp_wifi_mock_reset();
}

void tearDown(void) {}

void test_vht_mu_policy_follows_framework_station_replacement(void) {
  g_esp_netif_mock.ip_addr = 0U;
  auto &driver = g_esp_wifi_mock;
  auto &sta = driver.current_config.sta;
  sta.ssid[0] = 'a';
  sta.password[0] = 'p';
  sta.bssid_set = true;
  sta.bssid[5] = 37;
  sta.channel = 48;
  sta.pmf_cfg.required = true;
  sta.he_trig_cqi_feedback_disabled = 1;
  const wifi_config_t original = driver.current_config;
  WiFiLifecycleManager manager;
  // Merely linking the SDK must leave unrelated station users alone.
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.get_config_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  const int attempts = driver.connect_call_count;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  TEST_ASSERT_TRUE(driver.set_config_sequences[0] < driver.connect_sequences[attempts]);
  TEST_ASSERT_TRUE(sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_FALSE(sta.vht_su_beamformee_disabled);
  TEST_ASSERT_FALSE(sta.he_su_beamformee_disabled || sta.he_trig_su_bmforming_feedback_disabled);
  TEST_ASSERT_FALSE(sta.he_trig_mu_bmforming_partial_feedback_disabled);
  TEST_ASSERT_TRUE(sta.he_trig_cqi_feedback_disabled);
  TEST_ASSERT_EQUAL('a', sta.ssid[0]);
  TEST_ASSERT_EQUAL('p', sta.password[0]);
  TEST_ASSERT_TRUE(sta.bssid_set && sta.pmf_cfg.required);
  TEST_ASSERT_EQUAL(37, sta.bssid[5]);
  TEST_ASSERT_EQUAL(48, sta.channel);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  driver.current_config = original;
  sta.vht_su_beamformee_disabled = 1;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_TRUE(sta.vht_su_beamformee_disabled);
  TEST_ASSERT_TRUE(sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_EQUAL(2, driver.set_config_call_count);
  TEST_ASSERT_EQUAL(0, driver.set_storage_call_count);
  manager.unregister_handlers();
  driver.current_config = original;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(2, driver.set_config_call_count);
}

void test_connection_hook_preserves_empty_station_and_real_connect_result(void) {
  g_esp_netif_mock.ip_addr = 0U;
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  auto &driver = g_esp_wifi_mock;
  driver.connect_results[0] = ESP_FAIL;
  driver.connect_result_count = 1;
  TEST_ASSERT_EQUAL(ESP_FAIL, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.set_config_call_count);
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  driver.get_config_result = ESP_ERR_INVALID_STATE;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.set_config_call_count);
  driver.get_config_result = ESP_OK;
  driver.set_config_results[0] = ESP_FAIL;
  driver.set_config_result_count = 1;
  driver.connect_results[2] = ESP_ERR_WIFI_CONN;
  driver.connect_result_count = 3;
  TEST_ASSERT_EQUAL(ESP_ERR_WIFI_CONN, __wrap_esp_wifi_connect());
  TEST_ASSERT_FALSE(driver.current_config.sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(4, driver.connect_call_count);
  TEST_ASSERT_TRUE(driver.current_config.sta.vht_mu_beamformee_disabled);
  manager.unregister_handlers();
}

void test_replaced_station_configuration_restarts_once_outside_event_handler(void) {
  g_esp_netif_mock.ip_addr = 0U;
  WiFiLifecycleManager manager;
  unsigned connections = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, {}, WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  auto &driver = g_esp_wifi_mock;
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  // Both IP events precede the restart, even if the driver accepts it.
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(0, driver.get_config_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  TEST_ASSERT_EQUAL(0, connections);

  // An owner that discards the flag must not trigger a reconnect loop.
  driver.current_config.sta.vht_mu_beamformee_disabled = 0;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  manager.unregister_handlers();
}

static void check_vht_restart_waits_for_new_association(bool already_connected) {
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  g_esp_netif_mock.ip_addr = already_connected ? ip.ip_info.ip.addr : 0U;
  auto &driver = g_esp_wifi_mock;
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  driver.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  driver.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  WiFiLifecycleManager manager;
  unsigned connections = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, {}, WifiBandPolicy::AUTO));
  if (!already_connected) {
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  }
  TEST_ASSERT_TRUE(driver.current_config.sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  TEST_ASSERT_EQUAL(0, connections);

  // The old IP arrives after the restart, before the driver reports leaving.
  // At late registration this is the first IP event the manager has seen.
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connections);

  wifi_event_sta_disconnected_t disconnected{};
  disconnected.reason = WIFI_REASON_ASSOC_LEAVE;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  // The departure changes the generation but does not establish a new link.
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connections);
  disconnected.reason = WIFI_REASON_AUTH_FAIL;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  esp_timer_mock::advance(1000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(2, driver.connect_call_count);
  TEST_ASSERT_EQUAL(0, connections);

  // The new association may receive exactly the same address.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  // Exercise both normal delivery and a burst that evicts STA_CONNECTED.
  for (int i = 0; i < (already_connected ? 16 : 1); ++i) {
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  }
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  manager.unregister_handlers();
}

void test_vht_restart_ignores_duplicate_ip_in_the_next_loop(void) {
  check_vht_restart_waits_for_new_association(false);
}

void test_late_vht_registration_ignores_ip_from_previous_association(void) {
  check_vht_restart_waits_for_new_association(true);
}

void test_vht_restart_keeps_fresh_ip_when_station_roams_before_next_loop(void) {
  g_esp_netif_mock.ip_addr = 0U;
  WiFiLifecycleManager manager;
  uint32_t address = 0U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &ip) { address = ip.ip.addr; },
      [&]() { address = 0U; }, WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  g_esp_wifi_mock.primary_channel = 48;
  g_esp_wifi_mock.current_config.sta.ssid[0] = 'a';
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0U, address);

  // The new association gets an IP, then roams without another GOT_IP.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  wifi_event_sta_disconnected_t roam{};
  roam.reason = WIFI_REASON_ROAMING;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &roam);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(g_esp_netif_mock.ip_addr, address);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  manager.unregister_handlers();
}

void test_vht_reconnect_retries_synchronous_failures_without_an_ap_refusal(void) {
  g_esp_netif_mock.ip_addr = 0U;
  esp_timer_mock::reset(0, 0);
  WiFiLifecycleManager manager;
  unsigned connections = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, {}, WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  auto &driver = g_esp_wifi_mock;
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  driver.connect_results[0] = ESP_FAIL;
  driver.connect_results[1] = ESP_ERR_NO_MEM;
  driver.connect_result_count = 2;
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_FAIL, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);

  // An IP queued by the old association cannot complete the restart.
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connections);

  // The only event is our own departure. Neither rejected connect reaches the AP.
  wifi_event_sta_disconnected_t left{};
  left.reason = WIFI_REASON_ASSOC_LEAVE;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &left);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  // The first retry waits one second, and the next waits two.
  for (const int expected : {2, 2, 3}) {
    esp_timer_mock::advance(1000000);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(expected, driver.connect_call_count);
  }
  TEST_ASSERT_EQUAL(0, connections);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  esp_timer_mock::advance(60000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(3, driver.connect_call_count);
  manager.unregister_handlers();
}

static void set_connected_5g_station() {
  auto &driver = g_esp_wifi_mock;
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  driver.band_mode = WIFI_BAND_MODE_AUTO;
  driver.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  driver.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  driver.bandwidths.ghz_2g = WIFI_BW_HT20;
  driver.bandwidths.ghz_5g = WIFI_BW_HT20;
  g_esp_netif_mock.ip_addr = 0x0101A8C0U;
}

void test_late_registration_retries_a_rejected_vht_reconnect(void) {
  set_connected_5g_station();
  esp_timer_mock::reset(0, 0);
  auto &driver = g_esp_wifi_mock;
  driver.connect_results[0] = ESP_ERR_NO_MEM;
  driver.connect_result_count = 1;
  WiFiLifecycleManager manager;
  unsigned connections = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, {}, WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);

  // The rejected request produces no AP refusal. The old IP and the
  // departure we requested must neither start sensing nor cancel the retry.
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = g_esp_netif_mock.ip_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  wifi_event_sta_disconnected_t left{};
  left.reason = WIFI_REASON_ASSOC_LEAVE;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &left);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connections);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  esp_timer_mock::advance(1000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(2, driver.connect_call_count);
  TEST_ASSERT_EQUAL(0, connections);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  manager.unregister_handlers();
}

void test_late_vht_change_keeps_mandatory_bandwidth_restart_failure_fatal(void) {
  set_connected_5g_station();
  auto &driver = g_esp_wifi_mock;
  driver.bandwidths.ghz_5g = WIFI_BW_HT40;
  driver.connect_results[0] = ESP_ERR_NO_MEM;
  driver.connect_result_count = 1;
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_ERR_NO_MEM, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  TEST_ASSERT_TRUE(driver.current_config.sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(5, g_esp_event_mock.unregister_call_count);
  esp_timer_mock::advance(60000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
}

void test_late_registration_renegotiates_only_missing_station_capabilities(void) {
  set_connected_5g_station();
  auto &driver = g_esp_wifi_mock;
  WiFiLifecycleManager manager;
  for (int attempt = 0; attempt < 2; ++attempt) {
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
    TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
    TEST_ASSERT_EQUAL(1, driver.disconnect_call_count);
    TEST_ASSERT_EQUAL(1, driver.connect_call_count);
    TEST_ASSERT_TRUE(driver.current_config.sta.vht_mu_beamformee_disabled);
    manager.unregister_handlers();
  }
}

void test_failed_late_disconnect_does_not_consume_vht_renegotiation(void) {
  set_connected_5g_station();
  auto &driver = g_esp_wifi_mock;
  driver.disconnect_result_count = 1;
  driver.disconnect_results[0] = ESP_FAIL;
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_FAIL, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  TEST_ASSERT_TRUE(driver.current_config.sta.vht_mu_beamformee_disabled);
  TEST_ASSERT_EQUAL(0, driver.connect_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(2, driver.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  manager.unregister_handlers();
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
  manager.unregister_handlers();
}

void test_vht_mu_policy_skips_a_2g_connection(void) {
  g_esp_netif_mock.ip_addr = 0U;
  auto &driver = g_esp_wifi_mock;
  driver.current_config.sta.ssid[0] = 'a';
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::BAND_2G));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.get_config_call_count);
  driver.primary_channel = 6;
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, driver.set_config_call_count);
  TEST_ASSERT_EQUAL(0, driver.disconnect_call_count);
  manager.unregister_handlers();
}

void test_standalone_vht_mu_policy_respects_band_selection(void) {
  for (const auto band : {WifiBandPolicy::BAND_2G, WifiBandPolicy::BAND_5G, WifiBandPolicy::AUTO}) {
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.password = "secret";
    config.band_policy = band;
    StandaloneWifiService service;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
    const auto &sta = g_esp_wifi_mock.last_config.sta;
    TEST_ASSERT_EQUAL(band != WifiBandPolicy::BAND_2G, sta.vht_mu_beamformee_disabled);
    TEST_ASSERT_FALSE(sta.vht_su_beamformee_disabled);
    TEST_ASSERT_FALSE(sta.he_su_beamformee_disabled || sta.he_trig_su_bmforming_feedback_disabled);
    TEST_ASSERT_FALSE(sta.he_trig_mu_bmforming_partial_feedback_disabled || sta.he_trig_cqi_feedback_disabled);
  }
}

// The single-band esp_wifi_set_protocol and esp_wifi_set_bandwidth return
// ESP_ERR_NOT_SUPPORTED while the radio may use either band, so the policy must
// go through the per-band APIs and pin both bands in one call.
void test_dual_band_policy_pins_ht20_on_both_bands(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidths.ghz_2g = WIFI_BW_HT40;
  g_esp_wifi_mock.bandwidths.ghz_5g = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_2G, g_esp_wifi_mock.last_protocols.ghz_2g);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocols.ghz_5g);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidths_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidths.ghz_2g == WIFI_BW_HT20);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidths.ghz_5g == WIFI_BW_HT20);
}

// Both bands are opened explicitly rather than left to the SDK default, so the
// station and the AP decide the link between themselves on every build.
void test_dual_band_policy_opens_both_bands(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_2G_ONLY;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_band_mode_call_count);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_AUTO, g_esp_wifi_mock.last_band_mode);
}

// Ordering is load-bearing, not cosmetic: ESP-IDF ignores the inactive band's
// entry in esp_wifi_set_protocols, so pinning while the radio is still on one
// band would leave 5 GHz at its 11ax default and yield no HT20 CSI there.
void test_dual_band_policy_opens_the_bands_before_pinning_protocols(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_2G_ONLY;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_band_mode_sequence > 0);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_protocols_sequence > 0);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_band_mode_sequence < g_esp_wifi_mock.set_protocols_sequence);
}

// A radio already on both bands needs no write, so a reconnect does not churn
// the band mode.
void test_dual_band_policy_skips_a_band_mode_already_open(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_AUTO;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_band_mode_call_count);
}

// An explicit band choice must fail closed instead of associating on another
// band and silently changing the detector's physical operating conditions.
void test_dual_band_policy_reports_band_mode_failure(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_2G_ONLY;
  g_esp_wifi_mock.set_band_mode_result = ESP_FAIL;
  g_esp_wifi_mock.bandwidths.ghz_2g = WIFI_BW_HT40;
  g_esp_wifi_mock.bandwidths.ghz_5g = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                         WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

void test_dual_band_policy_skips_matching_radio_settings(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  g_esp_wifi_mock.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  g_esp_wifi_mock.bandwidths.ghz_2g = WIFI_BW_HT20;
  g_esp_wifi_mock.bandwidths.ghz_5g = WIFI_BW_HT20;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

// A 5 GHz-only protocol mismatch still has to be corrected: 11ax can replace
// the VHT20 training field the detectors read.
void test_dual_band_policy_repins_when_only_the_5ghz_band_drifts(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  g_esp_wifi_mock.protocols.ghz_5g = EXPECTED_PROTOCOL_5G | WIFI_PROTOCOL_11AX;
  g_esp_wifi_mock.bandwidths.ghz_2g = WIFI_BW_HT20;
  g_esp_wifi_mock.bandwidths.ghz_5g = WIFI_BW_HT20;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocols.ghz_5g);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

void test_dual_band_policy_reports_protocol_failure(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.set_protocols_result = ESP_FAIL;

  TEST_ASSERT_EQUAL(ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                         WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

void test_dual_band_policy_defaults_to_2g_ht20(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_AUTO;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_band_mode_call_count);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_2G_ONLY, g_esp_wifi_mock.last_band_mode);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_2G, g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == WIFI_BW_HT20);
}

void test_dual_band_policy_honors_explicit_5g_ht20(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_2G_ONLY;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::BAND_5G));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_band_mode_call_count);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_5G_ONLY, g_esp_wifi_mock.last_band_mode);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == WIFI_BW_HT20);
}

void test_dual_band_channel_lock_accepts_both_bands(void) {
  TEST_ASSERT_TRUE(wifi_channel_is_supported(0));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(14));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(36));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(64));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(100));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(144));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(149));
  TEST_ASSERT_TRUE(wifi_channel_is_supported(177));

  // Numbers between the 20 MHz centers are not channels on any band plan.
  TEST_ASSERT_FALSE(wifi_channel_is_supported(-1));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(15));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(35));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(37));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(148));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(150));
  TEST_ASSERT_FALSE(wifi_channel_is_supported(181));

  TEST_ASSERT_TRUE(wifi_channel_matches_band_policy(6, WifiBandPolicy::BAND_2G));
  TEST_ASSERT_FALSE(wifi_channel_matches_band_policy(36, WifiBandPolicy::BAND_2G));
  TEST_ASSERT_TRUE(wifi_channel_matches_band_policy(36, WifiBandPolicy::BAND_5G));
  TEST_ASSERT_FALSE(wifi_channel_matches_band_policy(6, WifiBandPolicy::BAND_5G));
  TEST_ASSERT_TRUE(wifi_channel_matches_band_policy(6, WifiBandPolicy::AUTO));
  TEST_ASSERT_TRUE(wifi_channel_matches_band_policy(36, WifiBandPolicy::AUTO));
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_vht_mu_policy_follows_framework_station_replacement);
  RUN_TEST(test_connection_hook_preserves_empty_station_and_real_connect_result);
  RUN_TEST(test_replaced_station_configuration_restarts_once_outside_event_handler);
  RUN_TEST(test_vht_restart_ignores_duplicate_ip_in_the_next_loop);
  RUN_TEST(test_late_vht_registration_ignores_ip_from_previous_association);
  RUN_TEST(test_vht_restart_keeps_fresh_ip_when_station_roams_before_next_loop);
  RUN_TEST(test_vht_reconnect_retries_synchronous_failures_without_an_ap_refusal);
  RUN_TEST(test_late_registration_retries_a_rejected_vht_reconnect);
  RUN_TEST(test_late_vht_change_keeps_mandatory_bandwidth_restart_failure_fatal);
  RUN_TEST(test_late_registration_renegotiates_only_missing_station_capabilities);
  RUN_TEST(test_failed_late_disconnect_does_not_consume_vht_renegotiation);
  RUN_TEST(test_vht_mu_policy_skips_a_2g_connection);
  RUN_TEST(test_standalone_vht_mu_policy_respects_band_selection);
  RUN_TEST(test_dual_band_policy_pins_ht20_on_both_bands);
  RUN_TEST(test_dual_band_policy_opens_both_bands);
  RUN_TEST(test_dual_band_policy_opens_the_bands_before_pinning_protocols);
  RUN_TEST(test_dual_band_policy_skips_a_band_mode_already_open);
  RUN_TEST(test_dual_band_policy_reports_band_mode_failure);
  RUN_TEST(test_dual_band_policy_skips_matching_radio_settings);
  RUN_TEST(test_dual_band_policy_repins_when_only_the_5ghz_band_drifts);
  RUN_TEST(test_dual_band_policy_reports_protocol_failure);
  RUN_TEST(test_dual_band_policy_defaults_to_2g_ht20);
  RUN_TEST(test_dual_band_policy_honors_explicit_5g_ht20);
  RUN_TEST(test_dual_band_channel_lock_accepts_both_bands);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
