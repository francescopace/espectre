/*
 * ESPectre - WiFi Lifecycle Unit Tests
 *
 * Unit tests for WiFi Lifecycle.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <cstring>
#include <string>

#include "esp_event.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "esp_private/wifi.h"
#include "standalone_wifi_service.h"
#include "wifi_lifecycle.h"
#include "wifi_tx_rate.h"
#include "native_wifi.h"

using namespace espectre;

constexpr bool FIXED_STA_RATE = WIFI_TX_RATE_MBPS > 0U && !CONFIG_ESP_WIFI_AMPDU_TX_ENABLED;

// The Wi-Fi bridge's frontend logging adapter is outside the radio contract.
void espectre_native_ensure_log_sink() {}

namespace espectre {

struct StandaloneWifiServiceTestAccess {
  static bool deferred_connect_fallback_pending(const StandaloneWifiService &service) {
    return service.deferred_connect_fallback_pending_;
  }

  static void expire_deferred_connect_fallback(StandaloneWifiService &service) {
    service.deferred_connect_fallback_deadline_us_ = 0U;
  }

  static bool station_reconfigure_pending(const StandaloneWifiService &service) {
    return service.station_reconfigure_pending_;
  }

  static bool station_disconnect_pending(const StandaloneWifiService &service) {
    return service.station_disconnect_pending_;
  }
};

}  // namespace espectre

void setUp(void) {
  esp_event_mock_reset();
  esp_netif_mock_reset();
  // Most lifecycle tests start before association. Tests for late setup opt
  // into an already configured station explicitly.
  g_esp_netif_mock.ip_addr = 0U;
  esp_wifi_mock_reset();
  esp_timer_mock::reset();
  g_esp_wifi_fixed_rate_mock = {};
}

void tearDown(void) {}

void test_wifi_lifecycle_applies_station_rate_before_services_and_checks_ap_capabilities(void) {
  for (unsigned phy = 0U; phy < 4U; ++phy) {
    esp_event_mock_reset();
    WiFiLifecycleManager manager;
    g_esp_wifi_fixed_rate_mock = {};
    // Model a rate retained from the previous AP before IPv4 is available.
    g_esp_wifi_fixed_rate_mock.enabled = FIXED_STA_RATE;
    g_esp_wifi_mock.current_ap_info.primary = phy == 3U ? 36U : 6U;
    g_esp_wifi_mock.current_ap_info.phy_11g = phy == 1U;
    g_esp_wifi_mock.current_ap_info.phy_11n = phy == 2U;
    const bool expected_fixed = FIXED_STA_RATE &&
        (WIFI_TX_RATE_MBPS == 6.5f ? phy == 2U : phy != 0U);
    unsigned connections = 0U;
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) {
      TEST_ASSERT_EQUAL(expected_fixed, g_esp_wifi_fixed_rate_mock.enabled);
      ++connections;
    }, []() {}));
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    TEST_ASSERT_EQUAL(0U, g_esp_wifi_fixed_rate_mock.enable_calls);
    TEST_ASSERT_EQUAL(0U, g_esp_wifi_fixed_rate_mock.disable_calls);

    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(expected_fixed, g_esp_wifi_fixed_rate_mock.enabled);
    TEST_ASSERT_EQUAL(0U, connections);

    ip_event_got_ip_t event{};
    event.ip_info.ip.addr = 0x0101A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1U, connections);
    TEST_ASSERT_EQUAL(expected_fixed ? 1U : 0U, g_esp_wifi_fixed_rate_mock.enable_calls);
    TEST_ASSERT_EQUAL(FIXED_STA_RATE && !expected_fixed ? 1U : 0U,
                      g_esp_wifi_fixed_rate_mock.disable_calls);
    if (expected_fixed) {
      TEST_ASSERT_EQUAL(WIFI_IF_STA, g_esp_wifi_fixed_rate_mock.interface);
      TEST_ASSERT_EQUAL(WIFI_STATION_TX_RATE, g_esp_wifi_fixed_rate_mock.rate);
    }
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1U, connections);
    TEST_ASSERT_EQUAL(expected_fixed ? 1U : 0U, g_esp_wifi_fixed_rate_mock.enable_calls);
    manager.unregister_handlers();
  }
}

void test_wifi_lifecycle_reapplies_station_rate_on_reconnect_and_ap_change(void) {
  WiFiLifecycleManager manager;
  unsigned connections = 0U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  // A driver restart may lose its fixed rate; the next connection reapplies it.
  g_esp_wifi_fixed_rate_mock.enabled = false;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 2U : 0U, g_esp_wifi_fixed_rate_mock.enable_calls);

  // Roaming with retained IPv4 must also reconsider an 802.11b-only AP.
  g_esp_netif_mock.ip_addr = event.ip_info.ip.addr;
  g_esp_wifi_mock.current_ap_info.phy_11g = false;
  g_esp_wifi_mock.current_ap_info.phy_11n = false;
  ++g_esp_wifi_mock.current_ap_info.bssid[5];
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_FALSE(g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 1U : 0U, g_esp_wifi_fixed_rate_mock.disable_calls);

  g_esp_wifi_mock.current_ap_info.phy_11n = true;
  ++g_esp_wifi_mock.current_ap_info.bssid[5];
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 3U : 0U, g_esp_wifi_fixed_rate_mock.enable_calls);
  TEST_ASSERT_EQUAL(4U, connections);
  manager.unregister_handlers();
}

void test_wifi_lifecycle_rate_failure_blocks_services_without_automatic_fallback(void) {
  WiFiLifecycleManager manager;
  unsigned connections = 0U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  g_esp_wifi_fixed_rate_mock.enable_result = ESP_FAIL;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_FAIL : ESP_OK, manager.process_pending_events());
  // GOT_IP must not conceal an earlier association policy failure.
  g_esp_wifi_fixed_rate_mock.enable_result = ESP_OK;
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_FAIL : ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 0U : 1U, connections);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 1U : 0U, g_esp_wifi_fixed_rate_mock.enable_calls);
  TEST_ASSERT_EQUAL(0U, g_esp_wifi_fixed_rate_mock.disable_calls);
  TEST_ASSERT_FALSE(g_esp_wifi_fixed_rate_mock.enabled);
  manager.unregister_handlers();
}

void test_wifi_lifecycle_reports_failure_to_clear_fixed_rate_for_b_only_ap(void) {
  WiFiLifecycleManager manager;
  unsigned connections = 0U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  g_esp_wifi_mock.current_ap_info.phy_11g = false;
  g_esp_wifi_mock.current_ap_info.phy_11n = false;
  g_esp_wifi_fixed_rate_mock.enabled = FIXED_STA_RATE;
  g_esp_wifi_fixed_rate_mock.disable_result = ESP_FAIL;
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_FAIL : ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 0U : 1U, connections);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 1U : 0U, g_esp_wifi_fixed_rate_mock.disable_calls);
  manager.unregister_handlers();
}

void test_wifi_lifecycle_requires_ap_info_before_applying_fixed_station_rate(void) {
  WiFiLifecycleManager manager;
  unsigned connections = 0U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  g_esp_wifi_mock.get_ap_info_result = ESP_ERR_WIFI_NOT_CONNECT;
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_ERR_WIFI_NOT_CONNECT : ESP_OK,
                    manager.process_pending_events());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 0U : 1U, connections);
  TEST_ASSERT_EQUAL(0U, g_esp_wifi_fixed_rate_mock.enable_calls);
  manager.unregister_handlers();
}

void test_micro_wifi_policy_handles_association_and_preserves_driver_errors(void) {
  g_esp_event_mock.register_results[0] = ESP_FAIL;
  g_esp_event_mock.register_result_count = 1;
  TEST_ASSERT_EQUAL(ESP_FAIL, espectre_native_wifi_prepare_tx_rate());
  TEST_ASSERT_EQUAL(ESP_OK, espectre_native_wifi_prepare_tx_rate());
  TEST_ASSERT_EQUAL(ESP_OK, espectre_native_wifi_prepare_tx_rate());
  TEST_ASSERT_EQUAL(2U, g_esp_event_mock.register_call_count);

  // The native event handler applies the rate without a generator or IPv4.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(ESP_OK, espectre_native_wifi_apply_tx_rate());

  g_esp_wifi_mock.current_ap_info.phy_11g = false;
  g_esp_wifi_mock.current_ap_info.phy_11n = false;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_FALSE(g_esp_wifi_fixed_rate_mock.enabled);

  g_esp_wifi_mock.current_ap_info.phy_11g = true;
  g_esp_wifi_mock.current_ap_info.phy_11n = true;
  g_esp_wifi_fixed_rate_mock.enable_result = ESP_FAIL;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  const unsigned enable_calls = g_esp_wifi_fixed_rate_mock.enable_calls;
  // The Python-side readiness check must report the association error,
  // even if another driver call would succeed by the time it runs.
  g_esp_wifi_fixed_rate_mock.enable_result = ESP_OK;
  TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_FAIL : ESP_OK,
                    espectre_native_wifi_apply_tx_rate());
  TEST_ASSERT_EQUAL(enable_calls, g_esp_wifi_fixed_rate_mock.enable_calls);

  TEST_ASSERT_EQUAL(ESP_OK, espectre_native_wifi_prepare_tx_rate());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, espectre_native_wifi_apply_tx_rate());
  TEST_ASSERT_EQUAL(FIXED_STA_RATE, g_esp_wifi_fixed_rate_mock.enabled);
  TEST_ASSERT_EQUAL(2U, g_esp_event_mock.register_call_count);
}

void test_wifi_lifecycle_init_configures_protocol_bandwidth_and_promiscuous(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == WIFI_BW_HT20);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(WIFI_PS_NONE, g_esp_wifi_mock.last_set_ps_type);
}

void test_wifi_lifecycle_init_reports_bgn_configuration_failure(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.set_protocol_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_protocol_result_count = 1;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_FAIL, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
}

void test_wifi_lifecycle_rejects_5g_on_single_band_targets(void) {
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED,
                    manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                              WifiBandPolicy::BAND_5G));
  TEST_ASSERT_EQUAL(0, g_esp_event_mock.register_call_count);
}

void test_wifi_lifecycle_auto_band_uses_the_2g_policy_on_single_band_targets(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {},
                                                      WifiBandPolicy::AUTO));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == WIFI_BW_HT20);
}

// STA_START can fire before the handlers are registered. If no connected
// station can be restored yet, the next real GOT_IP applies the missed policy.
// An Arduino sketch starts the station before registration, and it joins
// afterwards. Changing the radio policy on the associated station can drop the
// association without reconnecting it, so the station restarts and CSI waits
// for the fresh GOT_IP.
void test_wifi_lifecycle_restarts_station_when_late_policy_changes_at_got_ip(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  // Deliberately no WIFI_EVENT_STA_START.
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);

  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_bandwidth == WIFI_BW_HT20);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_bandwidth_sequence <
                   g_esp_wifi_mock.disconnect_sequences[0]);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.disconnect_sequences[0] <
                   g_esp_wifi_mock.connect_sequences[0]);
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);

  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
}

// The access point may refuse the first authentication after the restart, and
// the product may not retry a reconnect it did not start.
void test_wifi_lifecycle_retries_late_policy_reconnect_until_got_ip(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);

  // The restart's own leave does not trigger a retry.
  wifi_event_sta_disconnected_t disconnected{};
  disconnected.reason = WIFI_REASON_ASSOC_LEAVE;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);

  // The product gets the first chance to reconnect.
  disconnected.reason = WIFI_REASON_AUTH_FAIL;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  esp_timer_mock::time_us += 2000000;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);

  // An association in progress cancels a pending retry.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  esp_timer_mock::time_us += 2000000;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);

  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected_calls);

  // Once connected, reconnects belong to the product again.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  esp_timer_mock::time_us += 2000000;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
}

// This manager broke a working association, so it keeps retrying until the
// station rejoins, backing off so an access point that stays away is not polled.
void test_wifi_lifecycle_backs_off_late_policy_reconnect_until_got_ip(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());

  wifi_event_sta_disconnected_t disconnected{};
  disconnected.reason = WIFI_REASON_AUTH_FAIL;
  constexpr int64_t POLL_US = 100000;
  constexpr int64_t GIVE_UP_US = 600000000;
  // Returns how long the refused attempt waited for its retry.
  const auto fail_and_measure_retry = [&]() -> int64_t {
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    const int connects = g_esp_wifi_mock.connect_call_count;
    const int64_t failed_at = esp_timer_mock::time_us;
    while (g_esp_wifi_mock.connect_call_count == connects &&
           esp_timer_mock::time_us - failed_at < GIVE_UP_US) {
      esp_timer_mock::time_us += POLL_US;
      TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    }
    TEST_ASSERT_EQUAL(connects + 1, g_esp_wifi_mock.connect_call_count);
    return esp_timer_mock::time_us - failed_at;
  };

  int64_t previous_wait = fail_and_measure_retry();
  int growing = 0;
  for (int i = 0; i < 20; ++i) {
    const int64_t wait = fail_and_measure_retry();
    TEST_ASSERT_TRUE(wait >= previous_wait);
    if (wait > previous_wait + POLL_US) growing++;
    previous_wait = wait;
  }
  TEST_ASSERT_TRUE(growing >= 2);
  // The wait stops growing, so the retries never run out.
  TEST_ASSERT_TRUE(fail_and_measure_retry() <= previous_wait + POLL_US);

  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  const int connected_connects = g_esp_wifi_mock.connect_call_count;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  esp_timer_mock::time_us += GIVE_UP_US;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(connected_connects, g_esp_wifi_mock.connect_call_count);
}

// The product leaving on purpose cancels a retry that a refusal scheduled, but
// a later refusal of the product's own reconnect still gets one.
void test_wifi_lifecycle_assoc_leave_cancels_scheduled_late_policy_reconnect(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  const int restart_connects = g_esp_wifi_mock.connect_call_count;

  wifi_event_sta_disconnected_t refused{};
  refused.reason = WIFI_REASON_AUTH_FAIL;
  wifi_event_sta_disconnected_t left{};
  left.reason = WIFI_REASON_ASSOC_LEAVE;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &refused);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &left);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  esp_timer_mock::time_us += 600000000;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(restart_connects, g_esp_wifi_mock.connect_call_count);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &refused);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  esp_timer_mock::time_us += 600000000;
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(restart_connects + 1, g_esp_wifi_mock.connect_call_count);
}

void test_wifi_lifecycle_product_can_cancel_a_rejected_restart(void) {
  for (const bool stop : {false, true}) {
    esp_wifi_mock_reset();
    WiFiLifecycleManager manager;
    g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
    g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
    g_esp_wifi_mock.connect_result_count = 1;
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}));
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x0101A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_FAIL, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);

    // A stop cancels even before our own leave. A second leave belongs to the product.
    wifi_event_sta_disconnected_t left{};
    left.reason = WIFI_REASON_ASSOC_LEAVE;
    if (stop) {
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_STOP, nullptr);
    } else {
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &left);
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &left);
    }
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    esp_timer_mock::advance(60000000);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
    manager.unregister_handlers();
  }
}

void test_wifi_lifecycle_fresh_ip_cancels_retry_even_when_association_event_is_lost(void) {
  WiFiLifecycleManager manager;
  unsigned connections = 0;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.connect_result_count = 1;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &) { ++connections; }, {}));
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_FAIL, manager.process_pending_events());

  // The product rejoins first. A burst of IP events pushes STA_CONNECTED out
  // of the queue, but the surviving events still identify the new association.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  for (int i = 0; i < 16; ++i) esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connections);
  esp_timer_mock::advance(60000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  manager.unregister_handlers();
}

void test_wifi_lifecycle_keeps_station_when_late_policy_matches_at_got_ip(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);

  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
}

// A policy that was attempted and failed is a radio failure, not an ordering
// accident, so it must still propagate rather than be retried at GOT_IP.
void test_wifi_lifecycle_does_not_retry_a_policy_that_actually_failed(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.set_protocol_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_protocol_result_count = 1;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);

  TEST_ASSERT_EQUAL(ESP_FAIL, manager.process_pending_events());
  // One attempt only: the mock would have succeeded on a second call.
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
}

void test_wifi_lifecycle_started_policy_skips_matching_radio_settings(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;

  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
}

void test_wifi_lifecycle_register_handlers_dispatches_and_unregisters(void) {
  WiFiLifecycleManager manager;
  // SDK clients can store the published three-argument member function.
  const auto register_handlers = &WiFiLifecycleManager::register_handlers;
  int connected_calls = 0;
  int disconnected_calls = 0;
  std::string callback_order;
  esp_netif_ip_info_t observed_ip_info{};
  bool raw_link_ready = true;
  bool raw_allowed_at_connect = true;
  manager.set_raw_link_callback([&](bool ready) { raw_link_ready = ready; });

  TEST_ASSERT_EQUAL(ESP_OK, (manager.*register_handlers)(
      [&](const esp_netif_ip_info_t &ip_info) {
        connected_calls++;
        callback_order += "connected ";
        observed_ip_info = ip_info;
        raw_allowed_at_connect = raw_link_ready;
      },
      [&]() {
        disconnected_calls++;
        callback_order += "disconnected";
      }, WifiBandPolicy::BAND_2G));
  TEST_ASSERT_EQUAL(5, g_esp_event_mock.register_call_count);

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  event.ip_info.gw.addr = 0x0101A8C0U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, nullptr);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_STOP, nullptr);

  // Only the raw link signal runs immediately. The older IP event must not
  // allow a new sender while the owner delivers the callbacks in order.
  TEST_ASSERT_FALSE(raw_link_ready);
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(0, disconnected_calls);

  manager.process_pending_events();
  TEST_ASSERT_FALSE(raw_allowed_at_connect);
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(1, disconnected_calls);
  TEST_ASSERT_EQUAL_STRING("connected disconnected", callback_order.c_str());
  TEST_ASSERT_EQUAL(event.ip_info.gw.addr, observed_ip_info.gw.addr);

  manager.unregister_handlers();
  TEST_ASSERT_EQUAL(5, g_esp_event_mock.unregister_call_count);

  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, nullptr);

  manager.process_pending_events();
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(1, disconnected_calls);
}

void test_wifi_lifecycle_reassociation_reuses_connection_callbacks_without_got_ip(void) {
  WiFiLifecycleManager manager;
  std::string transitions;
  esp_netif_ip_info_t observed{};
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
      [&](const esp_netif_ip_info_t &ip) { transitions += "C"; observed = ip; },
      [&]() { transitions += "D"; }));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);

  // An initial association must not restore an old cached address.
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_TRUE(transitions.empty());
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = g_esp_netif_mock.ip_addr;
  ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr;
  ip.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL_STRING("C", transitions.c_str());

  // A new association restarts the session even on the same channel and IP.
  ++g_esp_wifi_mock.current_ap_info.bssid[5];
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL_STRING("C", transitions.c_str());
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL_STRING("CDC", transitions.c_str());
  TEST_ASSERT_EQUAL(ip.ip_info.ip.addr, observed.ip.addr);
  TEST_ASSERT_EQUAL(ip.ip_info.gw.addr, observed.gw.addr);

  // Roaming can report a disconnect but retain the IP stack across association.
  wifi_event_sta_disconnected_t disconnect{};
  disconnect.reason = WIFI_REASON_ROAMING;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL_STRING("CDCD", transitions.c_str());
  ++g_esp_wifi_mock.current_ap_info.bssid[5];
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL_STRING("CDCDC", transitions.c_str());

  // A later GOT_IP with unchanged addressing must not start services twice.
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL_STRING("CDCDC", transitions.c_str());
  manager.unregister_handlers();
}

void test_wifi_lifecycle_reconnect_waits_for_valid_ip(void) {
  for (const uint8_t reason : {uint8_t(WIFI_REASON_ROAMING), uint8_t(WIFI_REASON_BEACON_TIMEOUT)}) {
    WiFiLifecycleManager manager;
    int connections = 0;
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
        [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x3701A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    wifi_event_sta_disconnected_t disconnect{};
    disconnect.reason = reason;
    // Ordinary reconnects ignore cached IP; roaming waits if IP was lost.
    g_esp_netif_mock.ip_addr = reason == WIFI_REASON_ROAMING ? 0U : ip.ip_info.ip.addr;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1, connections);
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(2, connections);
    manager.unregister_handlers();
    g_esp_netif_mock.ip_addr = 0U;
  }
}

void test_wifi_lifecycle_refreshes_csi_receive_path_without_promiscuous_mode(void) {
  WiFiLifecycleManager manager;
  esp_err_t observed_result = ESP_FAIL;
  int callback_count = 0;

  TEST_ASSERT_EQUAL(
      ESP_OK,
      manager.refresh_csi_receive_path([&](esp_err_t result) {
        observed_result = result;
        callback_count++;
      }));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.promiscuous);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_scan_block);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_scan_configured);
  TEST_ASSERT_EQUAL(
      ESP_ERR_INVALID_STATE,
      manager.refresh_csi_receive_path([](esp_err_t) {}));

  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_EQUAL(0, callback_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callback_count);
  TEST_ASSERT_EQUAL(ESP_OK, observed_result);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
}

void test_wifi_lifecycle_csi_receive_refresh_requires_promiscuous_disabled(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.set_promiscuous_result = ESP_FAIL;

  TEST_ASSERT_EQUAL(
      ESP_FAIL,
      manager.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
}

void test_wifi_lifecycle_csi_refresh_stays_on_the_associated_channel(void) {
  for (const uint8_t channel : {uint8_t(3), uint8_t(36)}) {
    WiFiLifecycleManager manager;
    g_esp_wifi_mock.current_ap_info.primary = channel;
    TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([](esp_err_t) {}));
    TEST_ASSERT_TRUE(g_esp_wifi_mock.last_scan_configured);
    TEST_ASSERT_EQUAL(channel, g_esp_wifi_mock.last_scan_channel);
    TEST_ASSERT_FALSE(g_esp_wifi_mock.last_scan_block);
    manager.unregister_handlers();
  }
}

void test_wifi_lifecycle_csi_refresh_requires_a_current_association(void) {
  WiFiLifecycleManager manager;
  int callbacks = 0;
  auto callback = [&](esp_err_t) { ++callbacks; };
  g_esp_wifi_mock.get_ap_info_result = ESP_FAIL;
  TEST_ASSERT_EQUAL(ESP_FAIL, manager.refresh_csi_receive_path(callback));
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());

  g_esp_wifi_mock.get_ap_info_result = ESP_OK;
  g_esp_wifi_mock.current_ap_info.primary = 0U;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, manager.refresh_csi_receive_path(callback));
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_EQUAL(0, callbacks);

  g_esp_wifi_mock.current_ap_info.primary = 6U;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path(callback));
  manager.unregister_handlers();
}

void test_wifi_lifecycle_cancel_invalidates_pending_csi_refresh_completion(void) {
  WiFiLifecycleManager manager;
  int canceled_callback_count = 0;
  int completed_callback_count = 0;

  TEST_ASSERT_EQUAL(
      ESP_OK,
      manager.refresh_csi_receive_path(
          [&](esp_err_t) { canceled_callback_count++; }));
  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);

  manager.cancel_csi_receive_path_refresh();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, canceled_callback_count);

  TEST_ASSERT_EQUAL(
      ESP_OK,
      manager.refresh_csi_receive_path(
          [&](esp_err_t result) {
            TEST_ASSERT_EQUAL(ESP_OK, result);
            completed_callback_count++;
          }));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, completed_callback_count);
  manager.unregister_handlers();
}

void test_wifi_lifecycle_refresh_defers_to_busy_driver_and_unconsumed_results(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.scan_parameters.home_chan_dwell_time = 75U;
  g_esp_wifi_mock.set_scan_parameters_result = ESP_ERR_INVALID_STATE;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, manager.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  g_esp_wifi_mock.set_scan_parameters_result = ESP_OK;
  g_esp_wifi_mock.scan_ap_count = 3U;
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, manager.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_EQUAL(3U, g_esp_wifi_mock.scan_ap_count);
  TEST_ASSERT_EQUAL(75U, g_esp_wifi_mock.scan_parameters.home_chan_dwell_time);
}

void test_wifi_lifecycle_refresh_releases_results_and_serializes_sdk_scanners(void) {
  WiFiLifecycleManager manager;
  WiFiLifecycleManager other;
  int callbacks = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([&](esp_err_t result) {
    TEST_ASSERT_EQUAL(ESP_OK, result);
    TEST_ASSERT_TRUE(WiFiLifecycleManager::csi_receive_path_refresh_active());
    callbacks++;
  }));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, other.refresh_csi_receive_path([](esp_err_t) {}));
  g_esp_wifi_mock.scan_ap_count = 5U;
  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callbacks);
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, other.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0U, g_esp_wifi_mock.scan_ap_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(ESP_OK, other.refresh_csi_receive_path([](esp_err_t) {}));
  other.cancel_csi_receive_path_refresh();
}

void test_wifi_lifecycle_refresh_times_out_once_and_releases_owned_scan(void) {
  esp_timer_mock::reset(0, 0);
  WiFiLifecycleManager manager;
  int callbacks = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([&](esp_err_t result) {
    TEST_ASSERT_EQUAL(ESP_ERR_TIMEOUT, result);
    callbacks++;
  }));
  esp_timer_mock::advance(29999000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, callbacks);
  esp_timer_mock::advance(1000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callbacks);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  wifi_event_sta_scan_done_t late{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &late);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callbacks);
}

void test_wifi_lifecycle_aborted_refresh_does_not_stop_or_clear_a_superseding_scan(void) {
  WiFiLifecycleManager manager;
  int callbacks = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([&](esp_err_t result) {
    TEST_ASSERT_EQUAL(ESP_FAIL, result);
    callbacks++;
  }));
  g_esp_wifi_mock.scan_ap_count = 4U;
  g_esp_wifi_mock.set_scan_parameters_result = ESP_ERR_INVALID_STATE;
  wifi_event_sta_scan_done_t aborted{};
  aborted.status = 1U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &aborted);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callbacks);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_EQUAL(4U, g_esp_wifi_mock.scan_ap_count);
}

void test_wifi_lifecycle_failed_refresh_releases_partial_results(void) {
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([](esp_err_t result) {
    TEST_ASSERT_EQUAL(ESP_FAIL, result);
  }));
  g_esp_wifi_mock.scan_ap_count = 2U;
  wifi_event_sta_scan_done_t failed{};
  failed.status = 1U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &failed);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
  TEST_ASSERT_EQUAL(0U, g_esp_wifi_mock.scan_ap_count);
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
}

void test_wifi_lifecycle_refresh_cleanup_preserves_new_frontend_scan_results(void) {
  for (const bool completed : {false, true}) {
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    WiFiLifecycleManager manager;
    TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([](esp_err_t) {}));
    wifi_event_sta_scan_done_t event{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    g_esp_wifi_mock.scan_ap_count = 6U;
    if (completed) {
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    } else {
      g_esp_wifi_mock.set_scan_parameters_result = ESP_ERR_INVALID_STATE;
    }
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
    TEST_ASSERT_EQUAL(6U, g_esp_wifi_mock.scan_ap_count);
    TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  }
}

void test_wifi_lifecycle_rejected_refresh_does_not_cancel_or_clear_another_scan(void) {
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.scan_start_result = ESP_ERR_WIFI_STATE;
  TEST_ASSERT_EQUAL(ESP_ERR_WIFI_STATE, manager.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
}

void test_wifi_lifecycle_external_scan_results_survive_cleanup_before_event_dispatch(void) {
  for (const bool cancel : {false, true}) {
    esp_event_mock_reset();
    esp_wifi_mock_reset();
    WiFiLifecycleManager manager;
    TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([](esp_err_t) {}, false));
    wifi_event_sta_scan_done_t recovery{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &recovery);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());

    // The frontend starts another scan after consuming recovery's results.
    // The driver finishes it before the runtime's next loop, but SCAN_DONE
    // is still queued. The idle-driver probe therefore returns ESP_OK.
    TEST_ASSERT_EQUAL(ESP_OK, esp_wifi_scan_start(nullptr, false));
    g_esp_wifi_mock.scan_ap_count = 6U;
    if (cancel) manager.cancel_csi_receive_path_refresh();
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    wifi_event_sta_scan_done_t successor{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &successor);
    uint16_t available = 0U;
    TEST_ASSERT_EQUAL(ESP_OK, esp_wifi_scan_get_ap_num(&available));
    TEST_ASSERT_EQUAL(6U, available);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.clear_ap_list_call_count);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
    TEST_ASSERT_FALSE(WiFiLifecycleManager::csi_receive_path_refresh_active());
  }
}

void test_wifi_lifecycle_lost_scan_completion_still_times_out_and_cleans_up(void) {
  esp_timer_mock::reset(0, 0);
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers({}, {}));
  int callbacks = 0;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([&](esp_err_t result) {
    TEST_ASSERT_EQUAL(ESP_ERR_TIMEOUT, result);
    callbacks++;
  }));
  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  ip_event_got_ip_t ip{};
  ip.ip_info.ip.addr = ip.ip_info.gw.addr = 0x0101A8C0U;
  for (unsigned i = 0; i < 16; ++i) {
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
  }
  esp_timer_mock::advance(30000000);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, callbacks);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_stop_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.clear_ap_list_call_count);
  manager.unregister_handlers();
}

void test_standalone_wifi_service_defers_scans_until_csi_refresh_cleanup(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.refresh_csi_receive_path([](esp_err_t) {}));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  service.loop();
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(ESP_OK, service.request_scan({}));
  service.shutdown();
}

void test_wifi_lifecycle_restores_an_already_connected_station(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  esp_netif_ip_info_t observed_ip_info{};
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &ip_info) {
                                          connected_calls++;
                                          observed_ip_info = ip_info;
                                        },
                                        []() {}));
  TEST_ASSERT_EQUAL(0, connected_calls);

  ip_event_got_ip_t duplicate{};
  duplicate.ip_info.ip.addr = g_esp_netif_mock.ip_addr;
  duplicate.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
  duplicate.ip_info.gw.addr = g_esp_netif_mock.gw_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &duplicate);

  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(g_esp_netif_mock.ip_addr, observed_ip_info.ip.addr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_ps_call_count);
}

void test_wifi_lifecycle_failed_ip_restore_waits_for_a_new_association(void) {
  for (bool reassociated : {false, true}) {
    WiFiLifecycleManager manager;
    unsigned connections = 0U;
    bool raw_ready = false;
    manager.set_raw_link_callback([&](bool ready) { raw_ready = ready; });
    g_esp_netif_mock.ip_addr = 0x3701A8C0U;
    g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
    g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
        [&](const esp_netif_ip_info_t &) { ++connections; }, []() {}));

    // Fail either the initial restore or a subsequent roam that keeps IPv4.
    if (reassociated) {
      TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
      TEST_ASSERT_TRUE(raw_ready);
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
      TEST_ASSERT_FALSE(raw_ready);
      connections = 0U;
    }
    g_esp_wifi_fixed_rate_mock.enable_result = ESP_FAIL;
    TEST_ASSERT_EQUAL(FIXED_STA_RATE ? ESP_FAIL : ESP_OK, manager.process_pending_events());
    g_esp_wifi_fixed_rate_mock.enable_result = ESP_OK;

    const auto reads = g_esp_netif_mock.get_ip_info_call_count;
    const auto ps_calls = g_esp_wifi_mock.set_ps_call_count;
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(reads, g_esp_netif_mock.get_ip_info_call_count);
    TEST_ASSERT_EQUAL(ps_calls, g_esp_wifi_mock.set_ps_call_count);
    TEST_ASSERT_EQUAL(!FIXED_STA_RATE, raw_ready);
    TEST_ASSERT_EQUAL(FIXED_STA_RATE ? 0U : 1U, connections);

    // A real association can retry the rate without a new GOT_IP.
    const unsigned previous_connections = connections;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_TRUE(raw_ready);
    TEST_ASSERT_EQUAL(previous_connections + 1U, connections);
    manager.unregister_handlers();
  }
}

void test_wifi_lifecycle_restores_current_address_after_roam_before_first_loop(void) {
  for (bool reported_disconnect : {false, true}) {
    WiFiLifecycleManager manager;
    unsigned connections = 0U;
    uint32_t address = 0U;
    g_esp_netif_mock.ip_addr = 0x3701A8C0U;
    g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
    g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;
    TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers(
        [&](const esp_netif_ip_info_t &ip) { ++connections; address = ip.ip.addr; }, []() {}));
    if (reported_disconnect) {
      wifi_event_sta_disconnected_t event{};
      event.reason = WIFI_REASON_ROAMING;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
    }
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    g_esp_netif_mock.ip_addr = 0x3801A8C0U;
    TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
    TEST_ASSERT_EQUAL(1U, connections);
    TEST_ASSERT_EQUAL(g_esp_netif_mock.ip_addr, address);
    manager.unregister_handlers();
  }
}

void test_wifi_lifecycle_waits_for_fresh_ip_after_late_policy_change(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_bandwidth_sequence <
                   g_esp_wifi_mock.disconnect_sequences[0]);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.disconnect_sequences[0] <
                   g_esp_wifi_mock.connect_sequences[0]);

  ip_event_got_ip_t fresh{};
  fresh.ip_info.ip.addr = g_esp_netif_mock.ip_addr;
  fresh.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
  fresh.ip_info.gw.addr = g_esp_netif_mock.gw_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &fresh);
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(1, connected_calls);
}

void test_wifi_lifecycle_restarts_station_when_late_policy_getter_fails(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;
  g_esp_wifi_mock.get_protocol_result = ESP_FAIL;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
}

void test_wifi_lifecycle_restarts_station_after_nonfatal_bandwidth_failure(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  g_esp_wifi_mock.set_bandwidth_result = ESP_FAIL;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
}

void test_wifi_lifecycle_propagates_fatal_late_policy_failure(void) {
  WiFiLifecycleManager manager;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.set_protocol_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_protocol_result_count = 1;

  TEST_ASSERT_EQUAL(
      ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(5, g_esp_event_mock.unregister_call_count);
}

void test_wifi_lifecycle_propagates_late_station_restart_failure(void) {
  WiFiLifecycleManager manager;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.connect_result_count = 1;

  TEST_ASSERT_EQUAL(
      ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(5, g_esp_event_mock.unregister_call_count);
}

void test_wifi_lifecycle_does_not_restore_stale_ip_while_station_reconnects(void) {
  WiFiLifecycleManager manager;
  int connected_calls = 0;
  g_esp_netif_mock.ip_addr = 0x3701A8C0U;
  g_esp_netif_mock.netmask_addr = 0x00FFFFFFU;
  g_esp_netif_mock.gw_addr = 0x0101A8C0U;
  g_esp_wifi_mock.protocol_bitmap = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;
  g_esp_wifi_mock.get_ap_info_result = ESP_ERR_WIFI_NOT_CONNECT;

  TEST_ASSERT_EQUAL(
      ESP_OK, manager.register_handlers([&](const esp_netif_ip_info_t &) { connected_calls++; },
                                        []() {}));
  TEST_ASSERT_EQUAL(ESP_OK, manager.process_pending_events());
  TEST_ASSERT_EQUAL(0, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.get_ap_info_call_count);
}

void test_wifi_lifecycle_register_handlers_cleans_up_when_second_registration_fails(void) {
  WiFiLifecycleManager manager;
  g_esp_event_mock.register_results[0] = ESP_OK;
  g_esp_event_mock.register_results[1] = ESP_FAIL;
  g_esp_event_mock.register_result_count = 2;

  TEST_ASSERT_EQUAL(
      ESP_FAIL, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  TEST_ASSERT_EQUAL(2, g_esp_event_mock.register_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_event_mock.unregister_call_count);
}

void test_standalone_wifi_service_configures_fast_scan_bssid_and_channel(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";
  config.bssid = "aa:bb:cc:dd:ee:ff";
  config.channel = 10;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.init_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_storage_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_mode_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_config_call_count);
  const auto &sta = g_esp_wifi_mock.last_config.sta;
  TEST_ASSERT_FALSE(sta.vht_su_beamformee_disabled);
  TEST_ASSERT_FALSE(sta.vht_mu_beamformee_disabled);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  constexpr bool suppress_he = true;
#else
  constexpr bool suppress_he = false;
#endif
  TEST_ASSERT_EQUAL(suppress_he, sta.he_su_beamformee_disabled);
  TEST_ASSERT_EQUAL(suppress_he, sta.he_trig_su_bmforming_feedback_disabled);
  TEST_ASSERT_EQUAL(suppress_he, sta.he_trig_mu_bmforming_partial_feedback_disabled);
  TEST_ASSERT_EQUAL(suppress_he, sta.he_trig_cqi_feedback_disabled);
  TEST_ASSERT_EQUAL(WIFI_FAST_SCAN, g_esp_wifi_mock.last_config.sta.scan_method);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_config.sta.bssid_set);
  TEST_ASSERT_EQUAL_UINT8(10, g_esp_wifi_mock.last_config.sta.channel);
  TEST_ASSERT_EQUAL_UINT8(0xaa, g_esp_wifi_mock.last_config.sta.bssid[0]);
  TEST_ASSERT_EQUAL_UINT8(0xff, g_esp_wifi_mock.last_config.sta.bssid[5]);
}

void test_standalone_wifi_service_applies_policy_and_connects_on_start(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";
  config.manage_csi_lifecycle = true;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
}

void test_wifi_lifecycle_reapplies_policy_after_shared_driver_reinitialize(void) {
  WiFiLifecycleManager manager;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));

  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);

  TEST_ASSERT_EQUAL(
      ESP_OK,
      WiFiLifecycleManager::reinitialize_stopped_station_driver(WIFI_STORAGE_RAM));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.deinit_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.init_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_storage_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_mode_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);

  // The mock driver does not reset radio fields during init, so model the
  // post-init default explicitly and verify that the generation change makes
  // the same manager apply its CSI policy again.
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_bandwidth_call_count);
  manager.unregister_handlers();
}

void test_standalone_wifi_service_unmanaged_applies_policy_before_connect(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";
  config.manage_csi_lifecycle = false;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_protocol_call_count);
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
}

void test_standalone_wifi_service_reconnects_after_sta_stop(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  // A later STA_START without STOP must not double-connect.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  // Protocol/coexistence restarts clear the latch so association can resume.
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_STOP, nullptr);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
}

void test_standalone_wifi_service_runs_deferred_connect_fallback_once(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  service.loop();
  TEST_ASSERT_TRUE(StandaloneWifiServiceTestAccess::deferred_connect_fallback_pending(service));

  StandaloneWifiServiceTestAccess::expire_deferred_connect_fallback(service);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::deferred_connect_fallback_pending(service));

  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
}

void test_standalone_wifi_service_got_ip_cancels_due_connect_fallback(void) {
  for (const bool managed : {false, true}) {
    esp_timer_mock::reset(1000, 0);
    StandaloneWifiService service;
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.manage_csi_lifecycle = managed;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
    TEST_ASSERT_EQUAL(ESP_OK, service.start());
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    service.loop();
    const int connect_calls = g_esp_wifi_mock.connect_call_count;
    StandaloneWifiServiceTestAccess::expire_deferred_connect_fallback(service);
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x3701A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    service.loop();
    TEST_ASSERT_EQUAL(connect_calls, g_esp_wifi_mock.connect_call_count);
    TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::deferred_connect_fallback_pending(service));
    service.shutdown();
  }
}

void test_standalone_wifi_service_managed_lifecycle_dispatches_after_csi_init(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.manage_csi_lifecycle = true;
  int connected_calls = 0;
  int disconnected_calls = 0;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config,
                                         [&connected_calls]() { connected_calls++; },
                                         [&disconnected_calls]() { disconnected_calls++; }));

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  event.ip_info.gw.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  TEST_ASSERT_EQUAL(0, connected_calls);

  service.loop();
  TEST_ASSERT_EQUAL(1, connected_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(WIFI_PS_NONE, g_esp_wifi_mock.last_set_ps_type);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, nullptr);
  service.loop();
  TEST_ASSERT_EQUAL(1, disconnected_calls);
}

void test_standalone_wifi_service_get_info_reports_station_details(void) {
  StandaloneWifiService service;
  StandaloneWifiInfo info{};
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";

  TEST_ASSERT_FALSE(service.get_info(nullptr));
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  ip_event_got_ip_t event{};
  g_esp_netif_mock.ip_addr = 0x6401A8C0U;
  event.ip_info.ip.addr = g_esp_netif_mock.ip_addr;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  service.loop();
  TEST_ASSERT_TRUE(service.get_info(&info));
  TEST_ASSERT_TRUE(info.connected);
  TEST_ASSERT_EQUAL_UINT8(6, info.channel);
  TEST_ASSERT_TRUE(std::string(info.ip_address).find('.') != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("7C:2C:67:42:BB:AC", info.mac_address);
}

void test_standalone_wifi_service_restores_roaming_without_got_ip(void) {
  for (const bool managed : {false, true}) {
    StandaloneWifiService service;
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.manage_csi_lifecycle = managed;
    std::string transitions;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config, [&]() {
      StandaloneWifiInfo info{};
      TEST_ASSERT_TRUE(service.get_info(&info));
      TEST_ASSERT_TRUE(info.connected);
      transitions += "C";
    }, [&]() {
      StandaloneWifiInfo info{};
      TEST_ASSERT_TRUE(service.get_info(&info));
      TEST_ASSERT_FALSE(info.connected);
      transitions += "D";
    }));

    // esp_wifi_start() emits STA_START after setup() registers the handlers.
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x3701A8C0U;
    g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    service.loop();
    TEST_ASSERT_TRUE(transitions.empty());
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    service.loop();
    TEST_ASSERT_EQUAL_STRING("C", transitions.c_str());

    ++g_esp_wifi_mock.current_ap_info.bssid[5];
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    service.loop();
    TEST_ASSERT_EQUAL_STRING("CDC", transitions.c_str());

    const int connect_calls = g_esp_wifi_mock.connect_call_count;
    wifi_event_sta_disconnected_t disconnect{};
    disconnect.reason = WIFI_REASON_ROAMING;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
    service.loop();
    TEST_ASSERT_EQUAL_STRING("CDCD", transitions.c_str());
    TEST_ASSERT_EQUAL(connect_calls, g_esp_wifi_mock.connect_call_count);
    ++g_esp_wifi_mock.current_ap_info.bssid[5];
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    service.loop();
    TEST_ASSERT_EQUAL_STRING("CDCDC", transitions.c_str());
    service.shutdown();
    g_esp_netif_mock.ip_addr = 0U;
  }
}

void test_standalone_wifi_service_retries_retained_ipv4_and_deduplicates_got_ip(void) {
  for (const bool managed : {false, true}) {
    for (const int unavailable : {0, 1, 2}) {
      StandaloneWifiService service;
      StandaloneWifiConfig config;
      config.ssid = "TestSSID";
      config.manage_csi_lifecycle = managed;
      int connections = 0;
      TEST_ASSERT_EQUAL(ESP_OK, service.setup(config, [&]() { ++connections; }));
      // esp_wifi_start() emits STA_START after setup() registers the handlers.
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
      ip_event_got_ip_t ip{};
      ip.ip_info.ip.addr = 0x3701A8C0U;
      ip.ip_info.netmask.addr = g_esp_netif_mock.netmask_addr;
      ip.ip_info.gw.addr = g_esp_netif_mock.gw_addr;
      g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
      esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      service.loop();

      wifi_event_sta_disconnected_t disconnect{};
      disconnect.reason = WIFI_REASON_ROAMING;
      const int connect_calls = g_esp_wifi_mock.connect_call_count;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
      service.loop();
      service.loop();
      TEST_ASSERT_EQUAL(1, connections);  // Do not restore before reassociation.
      if (unavailable != 1) g_esp_netif_mock.ip_addr = 0U;
      if (unavailable == 1) g_esp_netif_mock.get_ip_info_result = ESP_FAIL;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
      service.loop();
      if (unavailable == 2) {
        // Rate configuration succeeded at association; AP information is
        // temporarily unavailable when the retained address appears later.
        g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
        g_esp_wifi_mock.get_ap_info_result = ESP_FAIL;
      }
      service.loop();
      TEST_ASSERT_EQUAL(1, connections);

      // The retained address becomes readable without another Wi-Fi/IP event.
      g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
      g_esp_netif_mock.get_ip_info_result = ESP_OK;
      g_esp_wifi_mock.get_ap_info_result = ESP_OK;
      service.loop();
      const std::string scenario = std::string(managed ? "managed" : "standalone") +
          " unavailable=" + std::to_string(unavailable);
      TEST_ASSERT_EQUAL_MESSAGE(2, connections, scenario.c_str());
      TEST_ASSERT_EQUAL(connect_calls, g_esp_wifi_mock.connect_call_count);
      esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      service.loop();
      service.loop();
      TEST_ASSERT_EQUAL(2, connections);
      ++ip.ip_info.gw.addr;
      esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      service.loop();
      TEST_ASSERT_EQUAL(3, connections);  // Changed address configuration is not a duplicate.
      service.shutdown();
      g_esp_netif_mock.ip_addr = 0U;
    }
  }
}

void test_standalone_wifi_service_cancels_pending_roam_restore_on_disconnect(void) {
  for (const bool managed : {false, true}) {
    StandaloneWifiService service;
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.manage_csi_lifecycle = managed;
    int connections = 0;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config, [&]() { ++connections; }));
    // esp_wifi_start() emits STA_START after setup() registers the handlers.
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
    ip_event_got_ip_t ip{};
    ip.ip_info.ip.addr = 0x3701A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    service.loop();
    wifi_event_sta_disconnected_t disconnect{};
    disconnect.reason = WIFI_REASON_ROAMING;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    service.loop();
    TEST_ASSERT_EQUAL(1, connections);
    disconnect.reason = WIFI_REASON_BEACON_TIMEOUT;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
    g_esp_netif_mock.ip_addr = ip.ip_info.ip.addr;
    service.loop();
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
    service.loop();
    TEST_ASSERT_EQUAL(1, connections);
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
    service.loop();
    TEST_ASSERT_EQUAL(2, connections);
    service.shutdown();
    g_esp_netif_mock.ip_addr = 0U;
  }
}

void test_standalone_wifi_service_reconnect_requires_valid_retained_ipv4(void) {
  for (const bool managed : {false, true}) {
    for (const uint8_t reason : {uint8_t(WIFI_REASON_ROAMING), uint8_t(WIFI_REASON_BEACON_TIMEOUT)}) {
      StandaloneWifiService service;
      StandaloneWifiConfig config;
      config.ssid = "TestSSID";
      config.manage_csi_lifecycle = managed;
      int connections = 0;
      TEST_ASSERT_EQUAL(ESP_OK, service.setup(config, [&]() { ++connections; }));
      // esp_wifi_start() emits STA_START after setup() registers the handlers.
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
      ip_event_got_ip_t ip{};
      ip.ip_info.ip.addr = 0x3701A8C0U;
      esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      service.loop();

      // Roaming cannot restore a lost address. An ordinary reconnect must
      // wait for GOT_IP even when the netif still exposes its old address.
      g_esp_netif_mock.ip_addr = reason == WIFI_REASON_ROAMING ? 0U : ip.ip_info.ip.addr;
      wifi_event_sta_disconnected_t disconnect{};
      disconnect.reason = reason;
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect);
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, nullptr);
      service.loop();
      StandaloneWifiInfo info{};
      TEST_ASSERT_TRUE(service.get_info(&info));
      TEST_ASSERT_FALSE(info.connected);
      TEST_ASSERT_EQUAL(1, connections);

      esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &ip);
      service.loop();
      TEST_ASSERT_TRUE(service.get_info(&info));
      TEST_ASSERT_TRUE(info.connected);
      TEST_ASSERT_EQUAL(2, connections);
      service.shutdown();
      g_esp_netif_mock.ip_addr = 0U;
    }
  }
}

void test_standalone_wifi_service_get_info_uses_cached_ip_from_got_ip_event(void) {
  StandaloneWifiService service;
  StandaloneWifiInfo info{};
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));

  StandaloneWifiInfo before_ip{};
  TEST_ASSERT_TRUE(service.get_info(&before_ip));
  TEST_ASSERT_FALSE(before_ip.connected);
  TEST_ASSERT_EQUAL_STRING("", before_ip.ip_address);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.get_ap_info_call_count);

  g_esp_netif_mock.ip_addr = 0U;

  ip_event_got_ip_t event{};
  event.ip_info.ip.addr =
      ((uint32_t)192U << 0U) | ((uint32_t)168U << 8U) | ((uint32_t)1U << 16U) | ((uint32_t)55U << 24U);
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  service.loop();

  TEST_ASSERT_TRUE(service.get_info(&info));
  TEST_ASSERT_EQUAL_STRING("192.168.1.55", info.ip_address);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.get_ap_info_call_count);

  wifi_event_sta_disconnected_t disconnect_event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect_event);
  service.loop();

  StandaloneWifiInfo after_disconnect{};
  TEST_ASSERT_TRUE(service.get_info(&after_disconnect));
  TEST_ASSERT_EQUAL_STRING("", after_disconnect.ip_address);
}

void test_standalone_wifi_service_update_station_config_handles_setup_and_reconnect_paths(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "InitialSSID";
  config.password = "secret";

  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.update_station_config(config));

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(config));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t got_ip_event{};
  got_ip_event.ip_info.ip.addr = 0x3701A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip_event);
  service.loop();
  StandaloneWifiConfig empty = config;
  empty.ssid = "";
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(empty));
  TEST_ASSERT_TRUE(StandaloneWifiServiceTestAccess::station_reconfigure_pending(service));
  TEST_ASSERT_TRUE(StandaloneWifiServiceTestAccess::station_disconnect_pending(service));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);
  wifi_event_sta_disconnected_t disconnect_event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect_event);
  service.loop();
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::station_reconfigure_pending(service));
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::station_disconnect_pending(service));
  TEST_ASSERT_EQUAL(3, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.deinit_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.init_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_promiscuous_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(config));
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::station_reconfigure_pending(service));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(4, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_config_sequences[3] <
                   g_esp_wifi_mock.connect_sequences[0]);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
}

void test_standalone_wifi_service_defers_radio_work_until_traffic_allows_it(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "InitialSSID";
  config.password = "secret";
  bool radio_ready = false;
  service.set_radio_work_ready_callback([&radio_ready]() { return radio_ready; });
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t got_ip_event{};
  got_ip_event.ip_info.ip.addr = 0x3701A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip_event);
  service.loop();

  StandaloneWifiConfig updated = config;
  updated.ssid = "UpdatedSSID";
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(updated));
  TEST_ASSERT_TRUE(service.has_deferred_radio_work());
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.update_station_config(updated));
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  radio_ready = true;
  service.loop();
  TEST_ASSERT_FALSE(service.has_deferred_radio_work());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  wifi_event_sta_disconnected_t disconnect_event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect_event);
  service.loop();

  radio_ready = false;
  int scan_callbacks = 0;
  TEST_ASSERT_EQUAL(ESP_OK, service.request_scan(
      [&scan_callbacks](esp_err_t, const std::vector<StandaloneWifiAccessPoint> &) { ++scan_callbacks; }));
  TEST_ASSERT_TRUE(service.has_deferred_radio_work());
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  radio_ready = true;
  service.loop();
  TEST_ASSERT_FALSE(service.has_deferred_radio_work());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_EQUAL(0, scan_callbacks);
  service.shutdown();
}

void test_standalone_wifi_service_update_station_config_handles_idle_station(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  StandaloneWifiConfig updated = config;
  updated.ssid = "ProvisionedSSID";
  updated.password = "secret";
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(updated));
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::station_reconfigure_pending(service));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_config_sequences[1] <
                   g_esp_wifi_mock.connect_sequences[0]);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);
}

void test_standalone_wifi_service_leaves_csi_refresh_to_shared_runtime(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.password = "secret";
  int connected_count = 0;

  TEST_ASSERT_EQUAL(
      ESP_OK,
      service.setup(config, [&connected_count]() { connected_count++; }));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t got_ip{};
  got_ip.ip_info.ip.addr = 0x3701A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
  service.loop();
  TEST_ASSERT_EQUAL(1, connected_count);

  StandaloneWifiConfig updated = config;
  updated.bssid = "AA:BB:CC:DD:EE:FF";
  updated.channel = 6U;
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(updated));
  wifi_event_sta_disconnected_t disconnected{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.stop_call_count);

  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
  service.loop();
  TEST_ASSERT_EQUAL(2, connected_count);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_promiscuous);
}

void test_standalone_wifi_service_update_station_config_rejects_invalid_bssid(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "SSID";

  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  config.bssid = "not-a-bssid";
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, service.update_station_config(config));
}

void test_standalone_wifi_service_reports_asynchronous_scan_snapshot(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  std::vector<StandaloneWifiAccessPoint> observed;
  esp_err_t observed_result = ESP_FAIL;

  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  g_esp_wifi_mock.scan_ap_count = 2U;
  std::memcpy(g_esp_wifi_mock.scan_ap_records[0].ssid, "TestSSID", 9U);
  g_esp_wifi_mock.scan_ap_records[0].rssi = -70;
  g_esp_wifi_mock.scan_ap_records[0].primary = 11U;
  const uint8_t weak[6] = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60};
  std::memcpy(g_esp_wifi_mock.scan_ap_records[0].bssid, weak, sizeof(weak));
  std::memcpy(g_esp_wifi_mock.scan_ap_records[1].ssid, "TestSSID", 9U);
  g_esp_wifi_mock.scan_ap_records[1].rssi = -40;
  g_esp_wifi_mock.scan_ap_records[1].primary = 6U;
  const uint8_t strong[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  std::memcpy(g_esp_wifi_mock.scan_ap_records[1].bssid, strong, sizeof(strong));

  TEST_ASSERT_EQUAL(ESP_OK, service.request_scan(
      [&observed_result, &observed](esp_err_t result,
                                    const std::vector<StandaloneWifiAccessPoint> &access_points) {
        observed_result = result;
        observed = access_points;
      }));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_scan_block);
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_scan_configured);
  TEST_ASSERT_EQUAL_STRING("TestSSID", g_esp_wifi_mock.last_scan_ssid);
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.last_scan_channel);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);

  wifi_event_sta_scan_done_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  TEST_ASSERT_TRUE(observed.empty());
  service.loop();

  TEST_ASSERT_EQUAL(ESP_OK, observed_result);
  TEST_ASSERT_EQUAL(2U, observed.size());
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", observed[0].bssid.c_str());
  TEST_ASSERT_EQUAL_INT8(-40, observed[0].rssi_dbm);
  TEST_ASSERT_EQUAL_UINT8(6U, observed[0].channel);
}

void test_standalone_wifi_service_setup_failure_unregisters_partial_handlers(void) {
  for (bool managed : {false, true}) {
    setUp();
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.manage_csi_lifecycle = managed;
    StandaloneWifiService probe;
    TEST_ASSERT_EQUAL(ESP_OK, probe.setup(config));
    const int registrations = g_esp_event_mock.register_call_count;
    probe.shutdown();
    for (int failed_registration = 0; failed_registration <= registrations; ++failed_registration) {
      setUp();
      StandaloneWifiService service;
      if (failed_registration < registrations) {
        g_esp_event_mock.register_result_count = registrations;
        for (int index = 0; index < registrations; ++index) {
          g_esp_event_mock.register_results[index] = index == failed_registration ? ESP_FAIL : ESP_OK;
        }
      } else {
        g_esp_wifi_mock.set_config_result_count = 1;
        g_esp_wifi_mock.set_config_results[0] = ESP_FAIL;
      }
      TEST_ASSERT_EQUAL(ESP_FAIL, service.setup(config));
      TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.start_call_count);
      for (const auto &slot : g_esp_event_mock.slots) TEST_ASSERT_FALSE(slot.active);
      TEST_ASSERT_FALSE(g_esp_netif_mock.station_created);
      TEST_ASSERT_EQUAL(1, g_esp_netif_mock.destroy_station_call_count);
      TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.deinit_call_count);
      service.shutdown();
      // Reuse the mock's bounded registration slots after verifying cleanup.
      esp_event_mock_reset();
      TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
    }
  }
}

void test_standalone_wifi_service_releases_station_and_allows_setup_again(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.start());
  for (int cycle = 1; cycle <= 2; ++cycle) {
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
    TEST_ASSERT_TRUE(g_esp_netif_mock.station_created);
    TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.setup(config));
    TEST_ASSERT_EQUAL(cycle, g_esp_netif_mock.create_station_call_count);
    TEST_ASSERT_EQUAL(ESP_OK, service.start());
    service.shutdown();
    service.shutdown();
    TEST_ASSERT_FALSE(g_esp_netif_mock.station_created);
    TEST_ASSERT_EQUAL(cycle, g_esp_netif_mock.destroy_station_call_count);
    TEST_ASSERT_EQUAL(cycle, g_esp_wifi_mock.deinit_call_count);
    TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.start());
  }
}

void test_standalone_wifi_service_releases_station_after_driver_init_failure(void) {
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  {
    StandaloneWifiService service;
    g_esp_wifi_mock.init_result = ESP_FAIL;
    TEST_ASSERT_EQUAL(ESP_FAIL, service.setup(config));
    TEST_ASSERT_FALSE(g_esp_netif_mock.station_created);
    TEST_ASSERT_EQUAL(1, g_esp_netif_mock.destroy_station_call_count);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.deinit_call_count);
    g_esp_wifi_mock.init_result = ESP_OK;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  }
  TEST_ASSERT_FALSE(g_esp_netif_mock.station_created);
  TEST_ASSERT_EQUAL(2, g_esp_netif_mock.destroy_station_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.deinit_call_count);
}

void test_standalone_wifi_service_preserves_full_width_credentials(void) {
  StandaloneWifiService service;
  const std::string ssid(32U, 's');
  const std::string password(64U, 'a');
  StandaloneWifiConfig config;
  config.ssid = ssid.c_str();
  config.password = password.c_str();
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(0, std::memcmp(ssid.data(), g_esp_wifi_mock.last_config.sta.ssid, 32U));
  TEST_ASSERT_EQUAL(0, std::memcmp(password.data(), g_esp_wifi_mock.last_config.sta.password, 64U));
  const int configured = g_esp_wifi_mock.set_config_call_count;
  const std::string oversized_ssid(33U, 's');
  const std::string oversized_password(65U, 'a');
  config.ssid = oversized_ssid.c_str();
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, service.update_station_config(config));
  config.ssid = ssid.c_str();
  config.password = oversized_password.c_str();
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, service.update_station_config(config));
  TEST_ASSERT_EQUAL(configured, g_esp_wifi_mock.set_config_call_count);
  service.shutdown();
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_ARG, service.setup(config));
  TEST_ASSERT_FALSE(g_esp_netif_mock.station_created);
}

void test_standalone_wifi_service_retries_after_exhausting_retry_burst(void) {
  esp_timer_mock::reset(1000, 0);
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.max_retry = 2;
  config.manage_csi_lifecycle = false;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  StandaloneWifiServiceTestAccess::expire_deferred_connect_fallback(service);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);

  for (int burst = 0; burst < 2; ++burst) {
    wifi_event_sta_disconnected_t disconnected{};
    for (int attempt = 0; attempt < 3; ++attempt) {
      esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
      service.loop();
    }
    const int calls_after_burst = g_esp_wifi_mock.connect_call_count;
    TEST_ASSERT_EQUAL(3 + burst * 3, calls_after_burst);
    esp_timer_mock::advance(29999999);
    service.loop();
    TEST_ASSERT_EQUAL(calls_after_burst, g_esp_wifi_mock.connect_call_count);
    esp_timer_mock::advance(1);
    service.loop();
    TEST_ASSERT_EQUAL(calls_after_burst + 1, g_esp_wifi_mock.connect_call_count);
  }

  ip_event_got_ip_t got_ip{};
  got_ip.ip_info.ip.addr = 0x3701A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
  service.loop();
  esp_timer_mock::advance(60000000);
  service.loop();
  TEST_ASSERT_EQUAL(7, g_esp_wifi_mock.connect_call_count);
  StandaloneWifiInfo info;
  TEST_ASSERT_TRUE(service.get_info(&info));
  TEST_ASSERT_TRUE(info.connected);
}

void test_standalone_wifi_service_retries_connect_error_without_disconnect_event(void) {
  esp_timer_mock::reset(1000, 0);
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  config.max_retry = 0;
  config.manage_csi_lifecycle = false;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  g_esp_wifi_mock.connect_result_count = 1;
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  StandaloneWifiServiceTestAccess::expire_deferred_connect_fallback(service);
  service.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  esp_timer_mock::advance(30000000);
  service.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);

  wifi_event_sta_disconnected_t disconnected{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  service.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  service.shutdown();
  esp_timer_mock::advance(30000000);
  service.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
}

void test_standalone_wifi_service_shutdown_clears_pending_events_and_scan(void) {
  for (bool managed : {false, true}) {
    setUp();
    StandaloneWifiService service;
    StandaloneWifiConfig config;
    config.ssid = "TestSSID";
    config.manage_csi_lifecycle = managed;
    int callbacks = 0;
    TEST_ASSERT_EQUAL(ESP_OK, service.setup(config, [&]() { callbacks++; }));
    TEST_ASSERT_EQUAL(ESP_OK, service.start());
    TEST_ASSERT_EQUAL(ESP_OK, service.request_scan(
        [&](esp_err_t, const std::vector<StandaloneWifiAccessPoint> &) { callbacks++; }));
    ip_event_got_ip_t got_ip{};
    got_ip.ip_info.ip.addr = 0x3701A8C0U;
    esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, nullptr);
    g_esp_wifi_mock.stop_result = ESP_FAIL;
    service.shutdown();
    service.shutdown();
    service.loop();
    TEST_ASSERT_EQUAL(0, callbacks);
    TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.stop_call_count);
    TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.request_scan({}));
    StandaloneWifiInfo info;
    service.get_info(&info);
    TEST_ASSERT_FALSE(info.connected);
    TEST_ASSERT_EQUAL_STRING("", info.ip_address);
  }
}

void test_standalone_wifi_service_recovers_after_scan_failures(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "TestSSID";
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  g_esp_wifi_mock.scan_start_result = ESP_FAIL;
  TEST_ASSERT_EQUAL(ESP_FAIL, service.request_scan({}));
  g_esp_wifi_mock.scan_start_result = ESP_OK;
  for (int failure = 0; failure < 4; ++failure) {
    int callbacks = 0;
    esp_err_t observed = ESP_OK;
    g_esp_wifi_mock.scan_ap_count = failure == 2 ? 1U : 0U;
    g_esp_wifi_mock.scan_get_ap_num_result = failure == 1 ? ESP_FAIL : ESP_OK;
    g_esp_wifi_mock.scan_get_ap_records_result = failure == 2 ? ESP_FAIL : ESP_OK;
    TEST_ASSERT_EQUAL(ESP_OK, service.request_scan(
        [&](esp_err_t result, const std::vector<StandaloneWifiAccessPoint> &access_points) {
          callbacks++;
          observed = result;
          TEST_ASSERT_TRUE(access_points.empty());
        }));
    wifi_event_sta_scan_done_t event{};
    event.status = failure == 0 ? 1U : 0U;
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    service.loop();
    TEST_ASSERT_EQUAL(1, callbacks);
    TEST_ASSERT_EQUAL(failure == 3 ? ESP_OK : ESP_FAIL, observed);
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
    service.loop();
    TEST_ASSERT_EQUAL(1, callbacks);
  }
  service.shutdown();
}

void test_standalone_wifi_service_restarts_driver_when_disconnect_fails(void) {
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "InitialSSID";
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());
  ip_event_got_ip_t got_ip{};
  got_ip.ip_info.ip.addr = 0x3701A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
  service.loop();
  g_esp_wifi_mock.disconnect_result_count = 1;
  g_esp_wifi_mock.disconnect_results[0] = ESP_ERR_WIFI_CONN;
  config.ssid = "ReplacementSSID";
  TEST_ASSERT_EQUAL(ESP_OK, service.update_station_config(config));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, service.update_station_config(config));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.stop_call_count);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_STOP, nullptr);
  service.loop();
  TEST_ASSERT_FALSE(StandaloneWifiServiceTestAccess::station_reconfigure_pending(service));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.deinit_call_count);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.start_call_count);
  TEST_ASSERT_EQUAL_STRING("ReplacementSSID", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  service.shutdown();
}

void test_standalone_wifi_service_apply_started_policy_and_reconnect_logic(void) {
  WiFiLifecycleManager lifecycle;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT40;
  TEST_ASSERT_EQUAL(ESP_OK,
                    lifecycle.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_ps_call_count);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_protocol_call_count);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);

  lifecycle.unregister_handlers();
  esp_wifi_mock_reset();
  g_esp_wifi_mock.set_protocol_results[0] = ESP_FAIL;
  g_esp_wifi_mock.set_protocol_result_count = 1;
  WiFiLifecycleManager failing_lifecycle;
  TEST_ASSERT_EQUAL(ESP_OK,
                    failing_lifecycle.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  ip_event_got_ip_t got_ip{};
  got_ip.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &got_ip);
  TEST_ASSERT_EQUAL(ESP_FAIL, failing_lifecycle.process_pending_events());

  failing_lifecycle.unregister_handlers();
  esp_event_mock_reset();
  esp_wifi_mock_reset();
  StandaloneWifiService service;
  StandaloneWifiConfig config;
  config.ssid = "SSID";
  config.max_retry = 2;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup(config));
  TEST_ASSERT_EQUAL(ESP_OK, service.start());

  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  service.loop();
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);

  wifi_event_sta_disconnected_t event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &event);
  service.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_wifi_lifecycle_applies_station_rate_before_services_and_checks_ap_capabilities);
  RUN_TEST(test_wifi_lifecycle_reapplies_station_rate_on_reconnect_and_ap_change);
  RUN_TEST(test_wifi_lifecycle_rate_failure_blocks_services_without_automatic_fallback);
  RUN_TEST(test_wifi_lifecycle_reports_failure_to_clear_fixed_rate_for_b_only_ap);
  RUN_TEST(test_wifi_lifecycle_requires_ap_info_before_applying_fixed_station_rate);
  RUN_TEST(test_micro_wifi_policy_handles_association_and_preserves_driver_errors);
  RUN_TEST(test_wifi_lifecycle_init_configures_protocol_bandwidth_and_promiscuous);
  RUN_TEST(test_wifi_lifecycle_init_reports_bgn_configuration_failure);
  RUN_TEST(test_wifi_lifecycle_rejects_5g_on_single_band_targets);
  RUN_TEST(test_wifi_lifecycle_auto_band_uses_the_2g_policy_on_single_band_targets);
  RUN_TEST(test_wifi_lifecycle_restarts_station_when_late_policy_changes_at_got_ip);
  RUN_TEST(test_wifi_lifecycle_retries_late_policy_reconnect_until_got_ip);
  RUN_TEST(test_wifi_lifecycle_backs_off_late_policy_reconnect_until_got_ip);
  RUN_TEST(test_wifi_lifecycle_assoc_leave_cancels_scheduled_late_policy_reconnect);
  RUN_TEST(test_wifi_lifecycle_product_can_cancel_a_rejected_restart);
  RUN_TEST(test_wifi_lifecycle_fresh_ip_cancels_retry_even_when_association_event_is_lost);
  RUN_TEST(test_wifi_lifecycle_keeps_station_when_late_policy_matches_at_got_ip);
  RUN_TEST(test_wifi_lifecycle_does_not_retry_a_policy_that_actually_failed);
  RUN_TEST(test_wifi_lifecycle_started_policy_skips_matching_radio_settings);
  RUN_TEST(test_wifi_lifecycle_register_handlers_dispatches_and_unregisters);
  RUN_TEST(test_wifi_lifecycle_reassociation_reuses_connection_callbacks_without_got_ip);
  RUN_TEST(test_wifi_lifecycle_reconnect_waits_for_valid_ip);
  RUN_TEST(test_wifi_lifecycle_refreshes_csi_receive_path_without_promiscuous_mode);
  RUN_TEST(test_wifi_lifecycle_csi_receive_refresh_requires_promiscuous_disabled);
  RUN_TEST(test_wifi_lifecycle_csi_refresh_stays_on_the_associated_channel);
  RUN_TEST(test_wifi_lifecycle_csi_refresh_requires_a_current_association);
  RUN_TEST(test_wifi_lifecycle_cancel_invalidates_pending_csi_refresh_completion);
  RUN_TEST(test_wifi_lifecycle_refresh_defers_to_busy_driver_and_unconsumed_results);
  RUN_TEST(test_wifi_lifecycle_refresh_releases_results_and_serializes_sdk_scanners);
  RUN_TEST(test_wifi_lifecycle_refresh_times_out_once_and_releases_owned_scan);
  RUN_TEST(test_wifi_lifecycle_aborted_refresh_does_not_stop_or_clear_a_superseding_scan);
  RUN_TEST(test_wifi_lifecycle_failed_refresh_releases_partial_results);
  RUN_TEST(test_wifi_lifecycle_refresh_cleanup_preserves_new_frontend_scan_results);
  RUN_TEST(test_wifi_lifecycle_rejected_refresh_does_not_cancel_or_clear_another_scan);
  RUN_TEST(test_wifi_lifecycle_external_scan_results_survive_cleanup_before_event_dispatch);
  RUN_TEST(test_wifi_lifecycle_lost_scan_completion_still_times_out_and_cleans_up);
  RUN_TEST(test_standalone_wifi_service_defers_scans_until_csi_refresh_cleanup);
  RUN_TEST(test_wifi_lifecycle_restores_an_already_connected_station);
  RUN_TEST(test_wifi_lifecycle_failed_ip_restore_waits_for_a_new_association);
  RUN_TEST(test_wifi_lifecycle_restores_current_address_after_roam_before_first_loop);
  RUN_TEST(test_wifi_lifecycle_waits_for_fresh_ip_after_late_policy_change);
  RUN_TEST(test_wifi_lifecycle_restarts_station_when_late_policy_getter_fails);
  RUN_TEST(test_wifi_lifecycle_restarts_station_after_nonfatal_bandwidth_failure);
  RUN_TEST(test_wifi_lifecycle_propagates_fatal_late_policy_failure);
  RUN_TEST(test_wifi_lifecycle_propagates_late_station_restart_failure);
  RUN_TEST(test_wifi_lifecycle_does_not_restore_stale_ip_while_station_reconnects);
  RUN_TEST(test_wifi_lifecycle_register_handlers_cleans_up_when_second_registration_fails);
  RUN_TEST(test_standalone_wifi_service_configures_fast_scan_bssid_and_channel);
  RUN_TEST(test_standalone_wifi_service_applies_policy_and_connects_on_start);
  RUN_TEST(test_wifi_lifecycle_reapplies_policy_after_shared_driver_reinitialize);
  RUN_TEST(test_standalone_wifi_service_unmanaged_applies_policy_before_connect);
  RUN_TEST(test_standalone_wifi_service_reconnects_after_sta_stop);
  RUN_TEST(test_standalone_wifi_service_runs_deferred_connect_fallback_once);
  RUN_TEST(test_standalone_wifi_service_got_ip_cancels_due_connect_fallback);
  RUN_TEST(test_standalone_wifi_service_managed_lifecycle_dispatches_after_csi_init);
  RUN_TEST(test_standalone_wifi_service_get_info_reports_station_details);
  RUN_TEST(test_standalone_wifi_service_restores_roaming_without_got_ip);
  RUN_TEST(test_standalone_wifi_service_retries_retained_ipv4_and_deduplicates_got_ip);
  RUN_TEST(test_standalone_wifi_service_cancels_pending_roam_restore_on_disconnect);
  RUN_TEST(test_standalone_wifi_service_reconnect_requires_valid_retained_ipv4);
  RUN_TEST(test_standalone_wifi_service_get_info_uses_cached_ip_from_got_ip_event);
  RUN_TEST(test_standalone_wifi_service_update_station_config_handles_setup_and_reconnect_paths);
  RUN_TEST(test_standalone_wifi_service_update_station_config_handles_idle_station);
  RUN_TEST(test_standalone_wifi_service_defers_radio_work_until_traffic_allows_it);
  RUN_TEST(test_standalone_wifi_service_leaves_csi_refresh_to_shared_runtime);
  RUN_TEST(test_standalone_wifi_service_update_station_config_rejects_invalid_bssid);
  RUN_TEST(test_standalone_wifi_service_reports_asynchronous_scan_snapshot);
  RUN_TEST(test_standalone_wifi_service_shutdown_clears_pending_events_and_scan);
  RUN_TEST(test_standalone_wifi_service_setup_failure_unregisters_partial_handlers);
  RUN_TEST(test_standalone_wifi_service_releases_station_and_allows_setup_again);
  RUN_TEST(test_standalone_wifi_service_releases_station_after_driver_init_failure);
  RUN_TEST(test_standalone_wifi_service_preserves_full_width_credentials);
  RUN_TEST(test_standalone_wifi_service_retries_after_exhausting_retry_burst);
  RUN_TEST(test_standalone_wifi_service_retries_connect_error_without_disconnect_event);
  RUN_TEST(test_standalone_wifi_service_recovers_after_scan_failures);
  RUN_TEST(test_standalone_wifi_service_restarts_driver_when_disconnect_fails);
  RUN_TEST(test_standalone_wifi_service_apply_started_policy_and_reconnect_logic);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
