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
#include "nvs.h"
#include "wifi_provisioning_service.h"
#include "wifi_band_helpers.h"
#include "wifi_lifecycle.h"
#include "standalone_wifi_service.h"

using namespace espectre;

extern "C" esp_err_t __wrap_esp_wifi_connect(void);
extern "C" esp_err_t __real_esp_wifi_connect(void) { return esp_wifi_connect(); }

namespace {

constexpr uint16_t EXPECTED_PROTOCOL_2G =
    WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
#if CONFIG_ESPECTRE_HT40_PAIRS_2G
constexpr wifi_bandwidth_t EXPECTED_WIDTH_2G = WIFI_BW_HT40;
#else
constexpr wifi_bandwidth_t EXPECTED_WIDTH_2G = WIFI_BW_HT20;
#endif
constexpr wifi_bandwidth_t OTHER_WIDTH_2G =
    EXPECTED_WIDTH_2G == WIFI_BW_HT20 ? WIFI_BW_HT40 : WIFI_BW_HT20;
#if CONFIG_SOC_WIFI_SUPPORT_5G && CONFIG_ESPECTRE_HT40_PAIRS_5G
constexpr uint16_t EXPECTED_PROTOCOL_5G = WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N;
constexpr wifi_bandwidth_t EXPECTED_WIDTH_5G = WIFI_BW_HT40;
#else
constexpr uint16_t EXPECTED_PROTOCOL_5G =
    WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_11AC;
constexpr wifi_bandwidth_t EXPECTED_WIDTH_5G = WIFI_BW_HT20;
#endif
constexpr wifi_bandwidth_t OTHER_WIDTH_5G =
    EXPECTED_WIDTH_5G == WIFI_BW_HT20 ? WIFI_BW_HT40 : WIFI_BW_HT20;

}  // namespace

void setUp(void) {
  esp_event_mock_reset();
  esp_netif_mock_reset();
  esp_timer_mock::reset();
  esp_wifi_mock_reset();
  esp_timer_mock::reset(0, 0);
  nvs_mock_reset();
}

void tearDown(void) {}

void test_sounding_policy_follows_framework_station_replacement(void) {
  g_esp_netif_mock.ip_addr = 0U;
  auto &driver = g_esp_wifi_mock;
  auto &sta = driver.current_config.sta;
  sta.ssid[0] = 'a';
  sta.password[0] = 'p';
  sta.bssid_set = true;
  sta.bssid[5] = 37;
  sta.channel = 48;
  sta.pmf_cfg.required = true;
  sta.vht_su_beamformee_disabled = 1;
  const wifi_config_t original = driver.current_config;
#ifndef ESPECTRE_DEDICATED_STATION
  WiFiLifecycleManager manager;
  // Merely linking the SDK must leave unrelated station users alone.
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.get_config_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
#endif
  const int attempts = driver.connect_call_count;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  TEST_ASSERT_TRUE(driver.set_config_sequences[0] < driver.connect_sequences[attempts]);
  TEST_ASSERT_TRUE(sta.vht_su_beamformee_disabled && sta.vht_mu_beamformee_disabled);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  TEST_ASSERT_TRUE(sta.he_su_beamformee_disabled && sta.he_trig_su_bmforming_feedback_disabled);
  TEST_ASSERT_TRUE(sta.he_trig_mu_bmforming_partial_feedback_disabled && sta.he_trig_cqi_feedback_disabled);
#else
  TEST_ASSERT_FALSE(sta.he_su_beamformee_disabled || sta.he_trig_su_bmforming_feedback_disabled);
  TEST_ASSERT_FALSE(sta.he_trig_mu_bmforming_partial_feedback_disabled || sta.he_trig_cqi_feedback_disabled);
#endif
  TEST_ASSERT_EQUAL('a', sta.ssid[0]);
  TEST_ASSERT_EQUAL('p', sta.password[0]);
  TEST_ASSERT_TRUE(sta.bssid_set && sta.pmf_cfg.required);
  TEST_ASSERT_EQUAL(37, sta.bssid[5]);
  TEST_ASSERT_EQUAL(48, sta.channel);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  driver.current_config = original;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(2, driver.set_config_call_count);
  TEST_ASSERT_EQUAL(0, driver.set_storage_call_count);
#ifndef ESPECTRE_DEDICATED_STATION
  manager.unregister_handlers();
  driver.current_config = original;
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(2, driver.set_config_call_count);
#endif
}

void test_connection_hook_preserves_empty_station_and_real_connect_result(void) {
  g_esp_netif_mock.ip_addr = 0U;
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}));
  auto &driver = g_esp_wifi_mock;
  driver.connect_results[0] = ESP_FAIL;
  driver.connect_result_count = 1;
  TEST_ASSERT_EQUAL(ESP_FAIL, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(0, driver.set_config_call_count);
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
  TEST_ASSERT_FALSE(driver.current_config.sta.vht_su_beamformee_disabled);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(4, driver.connect_call_count);
  TEST_ASSERT_TRUE(driver.current_config.sta.vht_su_beamformee_disabled);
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

  // An owner that discards the flags must not trigger a reconnect loop.
  driver.current_config.sta.vht_su_beamformee_disabled = 0;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  TEST_ASSERT_EQUAL(1, driver.connect_call_count);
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

void test_late_registration_renegotiates_only_missing_station_capabilities(void) {
  auto &driver = g_esp_wifi_mock;
  driver.current_config.sta.ssid[0] = 'a';
  driver.band_mode = WIFI_BAND_MODE_AUTO;
  driver.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  driver.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  driver.bandwidths.ghz_2g = EXPECTED_WIDTH_2G;
  driver.bandwidths.ghz_5g = EXPECTED_WIDTH_5G;
  g_esp_netif_mock.ip_addr = 0x0101A8C0U;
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

void test_failed_late_disconnect_does_not_consume_sounding_renegotiation(void) {
  auto &driver = g_esp_wifi_mock;
  driver.primary_channel = 48;
  driver.current_config.sta.ssid[0] = 'a';
  driver.band_mode = WIFI_BAND_MODE_AUTO;
  driver.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  driver.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  driver.bandwidths.ghz_2g = EXPECTED_WIDTH_2G;
  driver.bandwidths.ghz_5g = EXPECTED_WIDTH_5G;
  driver.disconnect_result_count = 1;
  driver.disconnect_results[0] = ESP_FAIL;
  g_esp_netif_mock.ip_addr = 0x0101A8C0U;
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

void test_sounding_policy_avoids_restarting_a_preconfigured_2g_connection(void) {
  g_esp_netif_mock.ip_addr = 0U;
  auto &driver = g_esp_wifi_mock;
  driver.current_config.sta.ssid[0] = 'a';
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}, WifiBandPolicy::BAND_2G));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, __wrap_esp_wifi_connect());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  driver.primary_channel = 6;
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, driver.set_config_call_count);
  TEST_ASSERT_EQUAL(0, driver.disconnect_call_count);
  manager.unregister_handlers();
}

void test_standalone_sounding_policy_applies_across_bands(void) {
  for (const auto band : {WifiBandPolicy::BAND_2G, WifiBandPolicy::BAND_5G, WifiBandPolicy::AUTO}) {
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.password = "secret";
    config.band_policy = band;
    StandaloneWifiService service;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
    const auto &sta = g_esp_wifi_mock.last_config.sta;
    TEST_ASSERT_TRUE(sta.vht_su_beamformee_disabled && sta.vht_mu_beamformee_disabled);
#if CONFIG_SOC_WIFI_HE_SUPPORT
    TEST_ASSERT_TRUE(sta.he_su_beamformee_disabled && sta.he_trig_su_bmforming_feedback_disabled);
    TEST_ASSERT_TRUE(sta.he_trig_mu_bmforming_partial_feedback_disabled && sta.he_trig_cqi_feedback_disabled);
#else
    TEST_ASSERT_FALSE(sta.he_su_beamformee_disabled || sta.he_trig_su_bmforming_feedback_disabled);
    TEST_ASSERT_FALSE(sta.he_trig_mu_bmforming_partial_feedback_disabled || sta.he_trig_cqi_feedback_disabled);
#endif
  }
}

// The single-band esp_wifi_set_protocol and esp_wifi_set_bandwidth return
// ESP_ERR_NOT_SUPPORTED while the radio may use either band, so the policy must
// go through the per-band APIs and pin both bands in one call.
void test_dual_band_policy_pins_bandwidth_per_band(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidths.ghz_2g = OTHER_WIDTH_2G;
  g_esp_wifi_mock.bandwidths.ghz_5g = OTHER_WIDTH_5G;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_2G, g_esp_wifi_mock.last_protocols.ghz_2g);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocols.ghz_5g);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidths_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidths.ghz_2g == EXPECTED_WIDTH_2G);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidths.ghz_5g == EXPECTED_WIDTH_5G);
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
  g_esp_wifi_mock.bandwidths.ghz_2g = OTHER_WIDTH_2G;
  g_esp_wifi_mock.bandwidths.ghz_5g = OTHER_WIDTH_5G;

  TEST_ASSERT_EQUAL(ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                         WifiBandPolicy::AUTO));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

void test_dual_band_policy_skips_matching_radio_settings(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  g_esp_wifi_mock.protocols.ghz_5g = EXPECTED_PROTOCOL_5G;
  g_esp_wifi_mock.bandwidths.ghz_2g = EXPECTED_WIDTH_2G;
  g_esp_wifi_mock.bandwidths.ghz_5g = EXPECTED_WIDTH_5G;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidths_call_count);
}

// A 5 GHz-only protocol mismatch still has to be corrected: 11ax can replace
// the training field the detectors read.
void test_dual_band_policy_repins_when_only_the_5ghz_band_drifts(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.protocols.ghz_2g = EXPECTED_PROTOCOL_2G;
  g_esp_wifi_mock.protocols.ghz_5g = EXPECTED_PROTOCOL_5G | WIFI_PROTOCOL_11AX;
  g_esp_wifi_mock.bandwidths.ghz_2g = EXPECTED_WIDTH_2G;
  g_esp_wifi_mock.bandwidths.ghz_5g = EXPECTED_WIDTH_5G;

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

void test_dual_band_policy_defaults_to_configured_2g_bandwidth(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_AUTO;
  g_esp_wifi_mock.bandwidth = OTHER_WIDTH_2G;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_band_mode_call_count);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_2G_ONLY, g_esp_wifi_mock.last_band_mode);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_2G, g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == EXPECTED_WIDTH_2G);
}

void test_dual_band_policy_honors_explicit_5g_bandwidth(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.band_mode = WIFI_BAND_MODE_2G_ONLY;
  g_esp_wifi_mock.bandwidth = OTHER_WIDTH_5G;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                       WifiBandPolicy::BAND_5G));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_band_mode_call_count);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_5G_ONLY, g_esp_wifi_mock.last_band_mode);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocols_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == EXPECTED_WIDTH_5G);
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

namespace {

struct BandStation {
  StandaloneWifiService station;
  WifiProvisioningService service{&station};
  int pauses{0};
  int resumes{0};
  bool traffic_quiet{true};

  void start(WifiBandPolicy policy = WifiBandPolicy::AUTO, uint8_t hint = 0, const char *bssid = nullptr) {
    WifiProvisioningDefaults defaults;
    defaults.ssid = "Test";
    defaults.password = "station-secret";
    defaults.band_policy = policy;
    defaults.channel = hint;
    defaults.bssid = bssid;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(defaults));
    service.set_reconfigure_callbacks([this]() { ++pauses; }, [this]() { ++resumes; });
    station.set_radio_work_ready_callback([this]() { return traffic_quiet; });
    TEST_ASSERT_EQUAL(ESP_OK, station.start());
    event(WIFI_EVENT_STA_START);
    got_ip(policy == WifiBandPolicy::BAND_5G ? 36 : 6);
  }

  void event(int32_t id) {
    esp_event_mock_emit(WIFI_EVENT, id, nullptr);
    station.loop();
  }

  void got_ip(uint8_t channel, uint32_t address = 0x0101A8C0U) {
    g_esp_wifi_mock.current_ap_info.primary = channel;
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = address;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    station.loop();
  }

  void advance(uint32_t ms) {
    esp_timer_mock::advance(static_cast<int64_t>(ms) * 1000);
    station.loop();
    service.loop();
  }

  void restarted(wifi_band_mode_t expected) {
    const int connects = g_esp_wifi_mock.connect_call_count;
    event(WIFI_EVENT_STA_DISCONNECTED);
    event(WIFI_EVENT_STA_STOP);
    TEST_ASSERT_FALSE(station.station_update_result().has_value());
    TEST_ASSERT_EQUAL(connects, g_esp_wifi_mock.connect_call_count);
    event(WIFI_EVENT_STA_START);
    TEST_ASSERT_TRUE(station.station_update_result() == ESP_OK);
    TEST_ASSERT_EQUAL(expected, g_esp_wifi_mock.band_mode);
    TEST_ASSERT_EQUAL(connects + 1, g_esp_wifi_mock.connect_call_count);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.deinit_call_count);
  }

  void change(const char *band, wifi_band_mode_t mode) {
    const uint32_t previous_id = service.band_change_id();
    const int stops = g_esp_wifi_mock.stop_call_count;
    TEST_ASSERT_TRUE(service.handle_command(std::string("SET_WIFI_BAND:band=") + band, nullptr));
    TEST_ASSERT_TRUE(service.band_change_id() != previous_id);
    TEST_ASSERT_EQUAL_STRING("pending", service.band_change_result());
    advance(399);
    TEST_ASSERT_EQUAL(stops, g_esp_wifi_mock.stop_call_count);
    advance(1);
    TEST_ASSERT_EQUAL(stops + 1, g_esp_wifi_mock.stop_call_count);
    restarted(mode);
  }
};

}  // namespace

void test_band_selection_restarts_station_and_confirms_policy_only_after_ip(void) {
  BandStation wifi;
  wifi.start();
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.vht_su_beamformee_disabled);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.vht_mu_beamformee_disabled);
  wifi.change("2g", WIFI_BAND_MODE_2G_ONLY);
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::AUTO);
  wifi.got_ip(6, 0U);
  TEST_ASSERT_TRUE(wifi.service.apply_pending());
  TEST_ASSERT_EQUAL(0, wifi.resumes);
  wifi.got_ip(6);
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::BAND_2G);
  TEST_ASSERT_EQUAL_STRING("applied", wifi.service.band_change_result());
  wifi.change("5g", WIFI_BAND_MODE_5G_ONLY);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.vht_su_beamformee_disabled);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.current_config.sta.vht_mu_beamformee_disabled);
  wifi.got_ip(36);
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::BAND_5G);
  wifi.change("auto", WIFI_BAND_MODE_AUTO);
  wifi.got_ip(149);
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::AUTO);
  TEST_ASSERT_EQUAL(3, wifi.pauses);
  TEST_ASSERT_EQUAL(3, wifi.resumes);
  TEST_ASSERT_EQUAL_STRING("Test", wifi.service.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("station-secret", wifi.service.config().password.c_str());
  // Neither broker connectivity nor CSI coverage contributes to Wi-Fi verification.
  wifi.advance(120000);
  wifi.event(WIFI_EVENT_STA_DISCONNECTED);
  wifi.advance(120000);
  TEST_ASSERT_EQUAL(3, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL_STRING("applied", wifi.service.band_change_result());
}

void test_band_timeout_restores_auto_only_once_even_when_the_network_stays_down(void) {
  BandStation wifi;
  wifi.start();
  esp_timer_mock::advance((static_cast<int64_t>(UINT32_MAX) - 10000) * 1000);
  wifi.change("5g", WIFI_BAND_MODE_5G_ONLY);
  const uint32_t id = wifi.service.band_change_id();
  wifi.got_ip(6);  // An IPv4 address on the wrong band does not count.
  wifi.advance(59999);
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, wifi.resumes);
  wifi.advance(1);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_EQUAL_STRING("pending", wifi.service.band_change_result());
  wifi.restarted(WIFI_BAND_MODE_AUTO);
  wifi.advance(60000);
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_EQUAL_STRING("failed", wifi.service.band_change_result());
  wifi.event(WIFI_EVENT_STA_DISCONNECTED);
  wifi.advance(120000);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.stop_call_count);
  wifi.got_ip(6);
  TEST_ASSERT_EQUAL(id, wifi.service.band_change_id());
  TEST_ASSERT_EQUAL_STRING("rolled_back", wifi.service.band_change_result());
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::AUTO);
  TEST_ASSERT_EQUAL(1, wifi.pauses);
  TEST_ASSERT_EQUAL(1, wifi.resumes);
}

void test_band_switch_keeps_the_runtime_lifecycle_and_reapplies_the_new_radio_policy(void) {
  BandStation wifi;
  WiFiLifecycleManager runtime;
  int connected = 0;
  int disconnected = 0;
  g_esp_wifi_mock.get_ap_info_result = ESP_FAIL;
  TEST_ASSERT_EQUAL(ESP_OK, runtime.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connected; }, [&]() { ++disconnected; }, WifiBandPolicy::BAND_2G));
  g_esp_wifi_mock.get_ap_info_result = ESP_OK;
  wifi.start(WifiBandPolicy::BAND_2G);
  TEST_ASSERT_EQUAL(ESP_OK, runtime.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected);
  wifi.change("auto", WIFI_BAND_MODE_AUTO);
  TEST_ASSERT_EQUAL(ESP_OK, runtime.process_pending_events());
  TEST_ASSERT_EQUAL(1, disconnected);
  wifi.event(WIFI_EVENT_STA_CONNECTED);
  wifi.got_ip(36);
  TEST_ASSERT_EQUAL(ESP_OK, runtime.process_pending_events());
  TEST_ASSERT_EQUAL(2, connected);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_AUTO, g_esp_wifi_mock.band_mode);
  TEST_ASSERT_EQUAL(EXPECTED_PROTOCOL_5G, g_esp_wifi_mock.last_protocols.ghz_5g);
  TEST_ASSERT_EQUAL_STRING("applied", wifi.service.band_change_result());
}

void test_band_failure_restores_previous_temporary_fixed_mode_without_saving_it(void) {
  BandStation wifi;
  wifi.start();
  wifi.change("5g", WIFI_BAND_MODE_5G_ONLY);
  wifi.got_ip(36);
  wifi.change("2g", WIFI_BAND_MODE_2G_ONLY);
  wifi.advance(60000);
  wifi.restarted(WIFI_BAND_MODE_5G_ONLY);
  wifi.got_ip(36);
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_EQUAL_STRING("rolled_back", wifi.service.band_change_result());
  TEST_ASSERT_TRUE(wifi.service.config().band_policy == WifiBandPolicy::BAND_5G);
  TEST_ASSERT_EQUAL(2, wifi.pauses);
  TEST_ASSERT_EQUAL(2, wifi.resumes);
  StoredWifiConfig saved;
  bool pending = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&saved));
  TEST_ASSERT_FALSE(saved.has_saved_config);
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&saved, &pending));
  TEST_ASSERT_FALSE(pending);
  // A later provisioning operation must not turn a temporary selection into a boot policy.
  TEST_ASSERT_TRUE(wifi.service.begin_serial_provisioning("Other", "test-password", nullptr));
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&saved, &pending));
  TEST_ASSERT_TRUE(pending);
  TEST_ASSERT_TRUE(saved.band_policy == WifiBandPolicy::AUTO);
  wifi.service.loop();
  wifi.event(WIFI_EVENT_STA_DISCONNECTED);
  wifi.got_ip(36);
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&saved));
  TEST_ASSERT_TRUE(saved.band_policy == WifiBandPolicy::AUTO);
  TEST_ASSERT_EQUAL_STRING("Other", saved.ssid.c_str());
}

void test_band_selection_is_serialized_and_waits_for_quiescent_traffic(void) {
  BandStation wifi;
  wifi.start();
  TEST_ASSERT_TRUE(wifi.service.handle_command("SET_WIFI_BAND:band=auto", nullptr));
  TEST_ASSERT_EQUAL(0U, wifi.service.band_change_id());
  TEST_ASSERT_FALSE(wifi.service.handle_command("SET_WIFI_BAND:band=5GHz", nullptr));
  TEST_ASSERT_TRUE(wifi.service.handle_command("SET_WIFI_BAND:band=5g", nullptr));
  const uint32_t id = wifi.service.band_change_id();
  TEST_ASSERT_TRUE(wifi.service.handle_command("SET_WIFI_BAND:band=5g", nullptr));
  TEST_ASSERT_FALSE(wifi.service.handle_command("SET_WIFI_BAND:band=2g", nullptr));
  TEST_ASSERT_FALSE(wifi.service.handle_command("SET_WIFI_BSSID:bssid=", nullptr));
  TEST_ASSERT_FALSE(wifi.service.request_access_point_scan(nullptr));
  TEST_ASSERT_FALSE(wifi.service.begin_serial_provisioning("Test", "other", nullptr));
  TEST_ASSERT_EQUAL(id, wifi.service.band_change_id());
  wifi.traffic_quiet = false;
  wifi.advance(400);
  TEST_ASSERT_EQUAL(1, wifi.pauses);
  TEST_ASSERT_TRUE(wifi.service.has_deferred_radio_work());
  wifi.got_ip(6);
  wifi.advance(29999);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  wifi.traffic_quiet = true;
  wifi.advance(1);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.stop_call_count);
  wifi.restarted(WIFI_BAND_MODE_5G_ONLY);
  wifi.got_ip(36);
  TEST_ASSERT_EQUAL(1, wifi.resumes);
  TEST_ASSERT_EQUAL_STRING("applied", wifi.service.band_change_result());
}

void test_stalled_traffic_cancels_the_band_change_before_interrupting_wifi(void) {
  BandStation wifi;
  wifi.start();
  wifi.traffic_quiet = false;
  TEST_ASSERT_TRUE(wifi.service.handle_command("SET_WIFI_BAND:band=5g", nullptr));
  wifi.advance(400);
  wifi.advance(30000);
  TEST_ASSERT_FALSE(wifi.service.apply_pending());
  TEST_ASSERT_FALSE(wifi.service.has_deferred_radio_work());
  TEST_ASSERT_EQUAL_STRING("failed", wifi.service.band_change_result());
  TEST_ASSERT_EQUAL(1, wifi.resumes);
  wifi.traffic_quiet = true;
  wifi.advance(60000);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  StandaloneWifiInfo info;
  TEST_ASSERT_TRUE(wifi.station.get_info(&info));
  TEST_ASSERT_TRUE(info.connected);
}

void test_band_rollback_retries_transient_policy_failure_before_associating(void) {
  BandStation wifi;
  wifi.start();
  wifi.change("5g", WIFI_BAND_MODE_5G_ONLY);
  wifi.advance(60000);
  const int connects = g_esp_wifi_mock.connect_call_count;
  wifi.event(WIFI_EVENT_STA_DISCONNECTED);
  wifi.event(WIFI_EVENT_STA_STOP);
  g_esp_wifi_mock.set_band_mode_result = ESP_FAIL;
  wifi.event(WIFI_EVENT_STA_START);
  TEST_ASSERT_FALSE(wifi.station.station_update_result().has_value());
  wifi.got_ip(36);  // Stale event, before the policy could be restored.
  wifi.advance(60000);
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_EQUAL(connects, g_esp_wifi_mock.connect_call_count);
  g_esp_wifi_mock.set_band_mode_result = ESP_OK;
  wifi.advance(30000);
  TEST_ASSERT_TRUE(wifi.station.station_update_result() == ESP_OK);
  TEST_ASSERT_EQUAL(WIFI_BAND_MODE_AUTO, g_esp_wifi_mock.band_mode);
  TEST_ASSERT_EQUAL(connects + 1, g_esp_wifi_mock.connect_call_count);
  wifi.got_ip(6);
  TEST_ASSERT_EQUAL_STRING("rolled_back", wifi.service.band_change_result());
  TEST_ASSERT_EQUAL(1, wifi.resumes);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.stop_call_count);
}

void test_failed_band_restore_terminates_without_false_confirmation(void) {
  BandStation wifi;
  wifi.start();
  wifi.change("5g", WIFI_BAND_MODE_5G_ONLY);
  g_esp_wifi_mock.stop_result = ESP_FAIL;
  wifi.advance(60000);
  TEST_ASSERT_FALSE(wifi.service.apply_pending());
  TEST_ASSERT_TRUE(wifi.service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_EQUAL_STRING("failed", wifi.service.band_change_result());
  wifi.advance(120000);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(1, wifi.resumes);
}

void test_band_selection_preserves_incompatible_pins_and_channel_hints(void) {
  for (const bool pin : {false, true}) {
    BandStation wifi;
    wifi.start(WifiBandPolicy::AUTO, pin ? 0 : 6, pin ? "AA:BB:CC:DD:EE:FF" : nullptr);
    std::string message;
    TEST_ASSERT_FALSE(wifi.service.handle_command("SET_WIFI_BAND:band=5g", &message));
    TEST_ASSERT_TRUE(message.find(pin ? "BSSID" : "channel") != std::string::npos);
    TEST_ASSERT_EQUAL(0, wifi.pauses);
    TEST_ASSERT_EQUAL_STRING("idle", wifi.service.band_change_result());
    TEST_ASSERT_EQUAL(pin ? 0 : 6, wifi.service.config().channel);
    TEST_ASSERT_EQUAL_STRING(pin ? "AA:BB:CC:DD:EE:FF" : "", wifi.service.config().bssid.c_str());
  }
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_sounding_policy_follows_framework_station_replacement);
  RUN_TEST(test_connection_hook_preserves_empty_station_and_real_connect_result);
  RUN_TEST(test_replaced_station_configuration_restarts_once_outside_event_handler);
  RUN_TEST(test_vht_reconnect_retries_synchronous_failures_without_an_ap_refusal);
  RUN_TEST(test_late_registration_renegotiates_only_missing_station_capabilities);
  RUN_TEST(test_failed_late_disconnect_does_not_consume_sounding_renegotiation);
  RUN_TEST(test_sounding_policy_avoids_restarting_a_preconfigured_2g_connection);
  RUN_TEST(test_standalone_sounding_policy_applies_across_bands);
  RUN_TEST(test_dual_band_policy_pins_bandwidth_per_band);
  RUN_TEST(test_dual_band_policy_opens_both_bands);
  RUN_TEST(test_dual_band_policy_opens_the_bands_before_pinning_protocols);
  RUN_TEST(test_dual_band_policy_skips_a_band_mode_already_open);
  RUN_TEST(test_dual_band_policy_reports_band_mode_failure);
  RUN_TEST(test_dual_band_policy_skips_matching_radio_settings);
  RUN_TEST(test_dual_band_policy_repins_when_only_the_5ghz_band_drifts);
  RUN_TEST(test_dual_band_policy_reports_protocol_failure);
  RUN_TEST(test_dual_band_policy_defaults_to_configured_2g_bandwidth);
  RUN_TEST(test_dual_band_policy_honors_explicit_5g_bandwidth);
  RUN_TEST(test_dual_band_channel_lock_accepts_both_bands);
  RUN_TEST(test_band_selection_restarts_station_and_confirms_policy_only_after_ip);
  RUN_TEST(test_band_timeout_restores_auto_only_once_even_when_the_network_stays_down);
  RUN_TEST(test_band_switch_keeps_the_runtime_lifecycle_and_reapplies_the_new_radio_policy);
  RUN_TEST(test_band_failure_restores_previous_temporary_fixed_mode_without_saving_it);
  RUN_TEST(test_band_selection_is_serialized_and_waits_for_quiescent_traffic);
  RUN_TEST(test_band_selection_preserves_incompatible_pins_and_channel_hints);
  RUN_TEST(test_stalled_traffic_cancels_the_band_change_before_interrupting_wifi);
  RUN_TEST(test_band_rollback_retries_transient_policy_failure_before_associating);
  RUN_TEST(test_failed_band_restore_terminates_without_false_confirmation);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
