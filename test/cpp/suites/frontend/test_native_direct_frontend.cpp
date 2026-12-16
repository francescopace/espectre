/*
 * ESPectre - Native Direct Frontend Tests
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "native_frontend_test_support.h"

#include <cstring>
#include <random>

#include "esp_timer.h"
#include "esp_wifi.h"
#include "frontend/ota_protocol.h"
#include "protocol_json.h"

void test_native_frontend_direct_service_follows_station_address_lifecycle(void) {
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  wifi.has_saved_config = true;
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_EQUAL(0, direct_http_service_mock::state.setup_calls);

  EspectreDeviceInfo info;
  info.frontend = "native";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT, "/espectre/v1");
  TEST_ASSERT_EQUAL(2, static_cast<int>(direct_http_service_mock::state.last_config.max_event_clients));
  TEST_ASSERT_EQUAL(8, static_cast<int>(direct_http_service_mock::state.last_config.outbound_queue_depth));
  TEST_ASSERT_FALSE(direct_http_service_mock::state.last_config.allow_missing_origin);
  const auto expected_origins = DirectHttpServiceConfig::for_first_party_portals().allowed_origins;
  TEST_ASSERT_EQUAL(expected_origins.size(),
                    direct_http_service_mock::state.last_config.allowed_origins.size());
  for (const auto &origin : expected_origins) {
    TEST_ASSERT_TRUE(std::find(direct_http_service_mock::state.last_config.allowed_origins.begin(),
                               direct_http_service_mock::state.last_config.allowed_origins.end(),
                               origin) != direct_http_service_mock::state.last_config.allowed_origins.end());
  }

  direct.emit_client_count(1U);
  TEST_ASSERT_EQUAL(1, static_cast<int>(frontend.direct_client_count()));
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);

  info.network.ip_address.clear();
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.shutdown_called);
  TEST_ASSERT_EQUAL(0, static_cast<int>(frontend.direct_client_count()));
}

void test_native_frontend_direct_requests_share_command_dispatch_and_return_correlated_results(void) {
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  frontend.set_device_config(config);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.firmware_version = "3.0.0-test";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  std::string saved_label;
  frontend.set_device_config_change_callback(
      [&saved_label](const EspectreDeviceConfig &updated, bool clear, std::string *message) {
        TEST_ASSERT_FALSE(clear);
        saved_label = updated.device_label;
        if (message != nullptr) {
          *message = "device config saved";
        }
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());

  const std::string info_response = direct.emit_request(
      DirectRequest{"", "device", "{}", "/espectre/v1/device", "GET"});
  TEST_ASSERT_TRUE(info_response.find("\"device_id\"") != std::string::npos);
  TEST_ASSERT_TRUE(info_response.find("3.0.0-test") != std::string::npos);

  const std::string update_response = direct.emit_request(
      DirectRequest{"req-label", "update_device", "{\"label\":\"Kitchen\"}"});
  TEST_ASSERT_EQUAL_STRING("Kitchen", saved_label.c_str());
  TEST_ASSERT_TRUE(update_response.find("\"command_id\":\"req-label\"") != std::string::npos);
  TEST_ASSERT_TRUE(update_response.find("\"accepted\":true") != std::string::npos);

  const std::string invalid_response =
      direct.emit_request(DirectRequest{"req-bad", "not_supported", "{}"});
  TEST_ASSERT_TRUE(invalid_response.find("\"command_id\":\"req-bad\"") != std::string::npos);
  TEST_ASSERT_TRUE(invalid_response.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_TRUE(invalid_response.find("\"code\":\"unsupported\"") != std::string::npos);

}

void test_native_frontend_peer_discovery_is_capability_gated_correlated_and_bounded(void) {
  MockDirectHttpService direct;
  MockPeerDiscoveryService peers;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  frontend.set_peer_discovery_service(&peers);
  EspectreDeviceConfig config;
  config.device_id = 0x0123456789abcdefULL;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.chip = "esp32c3";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_EQUAL_STRING("ESPectre C3 abcdef", peers.local_candidate.name.c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre 0123456789abcdef", peers.local_candidate.instance.c_str());
  direct.emit_client_count(1U);

  auto capabilities = direct.emit_deferred_request(
      77U, DirectRequest{"caps", "capabilities", "{}"});
  TEST_ASSERT_FALSE(capabilities.deferred);
  TEST_ASSERT_TRUE(capabilities.response.find("\"devices\"") != std::string::npos);

  auto request = direct.emit_deferred_request(
      77U, DirectRequest{"peers-1", "devices", "{}"});
  TEST_ASSERT_TRUE(request.deferred);
  TEST_ASSERT_TRUE(peers.active());
  auto invalid = direct.emit_deferred_request(
      77U, DirectRequest{"peers-invalid", "devices", "{\"unexpected\":true}"});
  TEST_ASSERT_FALSE(invalid.deferred);
  TEST_ASSERT_TRUE(invalid.response.find("\"code\":\"invalid_params\"") != std::string::npos);
  auto conflict = direct.emit_deferred_request(
      88U, DirectRequest{"peers-2", "devices", "{}"});
  TEST_ASSERT_FALSE(conflict.deferred);
  TEST_ASSERT_TRUE(conflict.response.find("\"code\":\"conflict\"") != std::string::npos);

  PeerDiscoverySnapshot snapshot;
  snapshot.elapsed_ms = 42U;
  snapshot.timed_out = true;
  peers.finish(snapshot);
  TEST_ASSERT_EQUAL(77U, direct_http_service_mock::state.last_completed_token);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.last_deferred_response.find(
                       "\"devices\":[") != std::string::npos);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.last_deferred_response.find(
                       "\"elapsed_ms\":42") != std::string::npos);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.last_deferred_response.find(
                       "\"status\":\"timeout\"") != std::string::npos);

  peers.start_result = false;
  auto unavailable = direct.emit_deferred_request(
      77U, DirectRequest{"peers-unavailable", "devices", "{}"});
  TEST_ASSERT_FALSE(unavailable.deferred);
  TEST_ASSERT_TRUE(unavailable.response.find("\"code\":\"unavailable\"") != std::string::npos);
}

void test_native_frontend_peer_discovery_drops_completion_after_wifi_loss_and_shutdown(void) {
  MockDirectHttpService direct;
  MockPeerDiscoveryService peers;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  frontend.set_peer_discovery_service(&peers);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  auto request = direct.emit_deferred_request(
      99U, DirectRequest{"peers-wifi-loss", "devices", "{}"});
  TEST_ASSERT_TRUE(request.deferred);
  TEST_ASSERT_TRUE(peers.active());
  info.network.ip_address.clear();
  frontend.set_device_info(info);
  TEST_ASSERT_FALSE(direct_http_service_mock::state.running);
  TEST_ASSERT_FALSE(peers.wifi_ready);
  peers.finish(PeerDiscoverySnapshot{});
  TEST_ASSERT_EQUAL(0U, direct_http_service_mock::state.last_completed_token);

  frontend.shutdown();
  TEST_ASSERT_EQUAL(1U, peers.shutdown_calls);
}

void test_native_frontend_direct_updates_bssid_and_mqtt_without_returning_secrets(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Ohana";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  std::string provisioning_command;
  frontend.set_provisioning_command_callback(
      [&provisioning_command](const std::string &command, std::string *message) {
        provisioning_command = command;
        if (message != nullptr) {
          *message = "Wi-Fi candidate accepted";
        }
        return true;
      });
  int scan_calls = 0;
  frontend.set_wifi_scan_callback([&scan_calls](std::string *message) {
    ++scan_calls;
    if (message != nullptr) *message = "scan started";
    return true;
  });
  EspectreDeviceConfig persisted;
  frontend.set_device_config_change_callback(
      [&persisted](const EspectreDeviceConfig &updated, bool clear, std::string *message) {
        TEST_ASSERT_FALSE(clear);
        persisted = updated;
        if (message != nullptr) {
          *message = "device config saved";
        }
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());

  g_esp_wifi_mock.current_ap_info.bssid[0] = 0xE6;
  g_esp_wifi_mock.current_ap_info.bssid[1] = 0xFA;
  g_esp_wifi_mock.current_ap_info.bssid[2] = 0xC4;
  g_esp_wifi_mock.current_ap_info.bssid[3] = 0x20;
  g_esp_wifi_mock.current_ap_info.bssid[4] = 0x19;
  g_esp_wifi_mock.current_ap_info.bssid[5] = 0xDE;

  auto wifi_request = direct.emit_deferred_request(
      77U, DirectRequest{"wifi-1", "set_wifi_bssid",
                         "{\"bssid\":\"E6:FA:C4:20:19:DE\",\"force\":true}"});
  TEST_ASSERT_TRUE(provisioning_command.empty());
  TEST_ASSERT_TRUE(wifi_request.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(
      wifi_request.response.find("\"current_bssid\":\"E6:FA:C4:20:19:DE\"") !=
      std::string::npos);
  TEST_ASSERT_TRUE(static_cast<bool>(wifi_request.response_sent_callback));
  wifi_request.response_sent_callback(true);
  TEST_ASSERT_EQUAL_STRING(
      "SET_WIFI_BSSID:bssid=E6%3AFA%3AC4%3A20%3A19%3ADE&force=true",
      provisioning_command.c_str());
  TEST_ASSERT_TRUE(wifi_request.response.find("password") == std::string::npos);

  const std::string scan_response = direct.emit_request(
      DirectRequest{"wifi-scan", "scan_wifi", "{}"});
  TEST_ASSERT_EQUAL(1, scan_calls);
  TEST_ASSERT_TRUE(scan_response.find("\"accepted\":true") != std::string::npos);

  const std::string clear_bssid_response = direct.emit_request(
      DirectRequest{"wifi-bssid-clear", "clear_wifi_bssid", "{}"});
  TEST_ASSERT_EQUAL_STRING("SET_WIFI_BSSID:bssid=", provisioning_command.c_str());
  TEST_ASSERT_TRUE(clear_bssid_response.find("\"accepted\":true") != std::string::npos);

  const std::string removed_command = direct.emit_request(
      DirectRequest{"wifi-removed", "clear_wifi_credentials", "{}"});
  TEST_ASSERT_EQUAL_STRING("CLEAR_WIFI", provisioning_command.c_str());
  TEST_ASSERT_TRUE(removed_command.find("\"accepted\":true") != std::string::npos);

  const std::string mqtt_response = direct.emit_request(DirectRequest{
      "mqtt-1",
      "update_mqtt",
      "{\"scheme\":\"mqtt\",\"host\":\"homeassistant.local\",\"port\":1883,\"username\":\"mqtt\",\"password\":\"secret\"}"});
  TEST_ASSERT_EQUAL_STRING("mqtt", persisted.mqtt_scheme.c_str());
  TEST_ASSERT_EQUAL_STRING("homeassistant.local", persisted.mqtt_host.c_str());
  TEST_ASSERT_EQUAL(1883U, persisted.mqtt_port);
  TEST_ASSERT_EQUAL_STRING("mqtt", persisted.mqtt_username.c_str());
  TEST_ASSERT_EQUAL_STRING("secret", persisted.mqtt_password.c_str());
  TEST_ASSERT_EQUAL(1, mqtt_transport_mock::state.setup_calls);
  TEST_ASSERT_TRUE(mqtt_response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_response.find("secret") == std::string::npos);

  const std::string invalid_mqtt_response = direct.emit_request(DirectRequest{
      "mqtt-invalid", "update_mqtt",
      "{\"scheme\":\"mqtts\",\"host\":\"mqtts://broker.example.com\",\"port\":8883}"});
  TEST_ASSERT_TRUE(invalid_mqtt_response.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("mqtt", persisted.mqtt_scheme.c_str());
  TEST_ASSERT_EQUAL_STRING("homeassistant.local", persisted.mqtt_host.c_str());
  TEST_ASSERT_EQUAL(1, mqtt_transport_mock::state.setup_calls);
}

void test_native_direct_reuses_omitted_mqtt_credentials_only_for_the_same_broker(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  EspectreDeviceConfig persisted;
  frontend.set_device_config_change_callback(
      [&persisted](const EspectreDeviceConfig &updated, bool, std::string *) {
        persisted = updated;
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());

  const auto save = [&](const std::string &fields, const char *username, const char *password) {
    const auto response = direct.emit_request({"save", "update_mqtt", "{" + fields + "}"});
    TEST_ASSERT_TRUE(response.find(R"("accepted":true)") != std::string::npos);
    TEST_ASSERT_EQUAL_STRING("lab", persisted.topic_prefix.c_str());
    TEST_ASSERT_EQUAL_STRING(username, persisted.mqtt_username.c_str());
    TEST_ASSERT_EQUAL_STRING(password, persisted.mqtt_password.c_str());
    TEST_ASSERT_EQUAL_STRING(username, mqtt_transport_mock::state.last_config.mqtt_username.c_str());
    TEST_ASSERT_EQUAL_STRING(password, mqtt_transport_mock::state.last_config.mqtt_password.c_str());
  };
  const std::string original = R"("scheme":"mqtt","host":"broker.local","port":1883)";
  const std::string credentials = R"(,"username":"user","password":"secret")";
  save(original + credentials + R"(,"topic_prefix":"lab")", "user", "secret");
  save(R"("scheme":"mqtt","host":"Broker.LOCAL","port":1883)", "user", "secret");
  save(original + R"(,"username":"new")", "new", "secret");
  save(original + R"(,"password":"")", "new", "");

  // A stale request for the original endpoint must never inherit another broker's credentials.
  for (const char *other : {R"("scheme":"mqtts","host":"broker.local","port":1883)",
                            R"("scheme":"mqtt","host":"other.local","port":1883)",
                            R"("scheme":"mqtt","host":"broker.local","port":1884)"}) {
    save(other + credentials, "user", "secret");
    save(original, "", "");
  }
  save(original + credentials, "user", "secret");
  save(R"("scheme":"mqtt","host":"other.local","port":1883,"username":"new")", "new", "");
  save(original + R"(,"password":"new-secret")", "", "new-secret");
}

void test_native_frontend_does_not_publish_motion_without_ready_csi(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  direct.emit_client_count(1U);
  mqtt_transport_mock::state.publishes.clear();
  direct_http_service_mock::state.published_events.clear();
  frontend.on_threshold_changed(frontend_runtime_shim::state.snapshot);
  frontend.on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(0.0f, 0.5f));
  frontend.on_motion_state_changed(frontend_runtime_shim::state.snapshot);
  frontend.loop();
  for (const auto &event : direct_http_service_mock::state.published_events) {
    TEST_ASSERT_TRUE(event.event_name != "motion");
  }
  for (const auto &publish : mqtt_transport_mock::state.publishes) {
    TEST_ASSERT_TRUE(publish.topic.find("/motion") == std::string::npos);
  }
  const auto sensing = direct.emit_request(
      DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(sensing.find("\"ready\":false") != std::string::npos);
}

void test_native_mqtt_tracks_the_associated_bssid_without_direct() {
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt, nullptr, nullptr);
  EspectreDeviceConfig config;
  config.device_id = 0x1234567812345678ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  NativeFrontend::WifiProvisioningInfo saved;
  saved.ssid = "Lab";
  saved.bssid = "AA:BB:CC:DD:EE:FF";
  frontend.set_wifi_provisioning_info(saved);
  g_esp_wifi_mock.get_ap_info_result = ESP_ERR_WIFI_NOT_CONNECT;
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  auto check_retained_wifi = [&](const char *expected) {
    const int index = mqtt_publish_index(espectre_topic(config, "wifi"));
    TEST_ASSERT_TRUE(index >= 0);
    const auto &publication = mqtt_transport_mock::state.publishes[static_cast<size_t>(index)];
    TEST_ASSERT_TRUE(publication.retain);
    TEST_ASSERT_TRUE(publication.payload.find(R"("ssid":)") == std::string::npos);
    TEST_ASSERT_TRUE(publication.payload.find(R"("ip":)") == std::string::npos);
    TEST_ASSERT_TRUE(publication.payload.find(R"("pinned_bssid":)") == std::string::npos);
    TEST_ASSERT_TRUE(publication.payload.find(expected) != std::string::npos);
  };
  check_retained_wifi(R"("bssid":"")");
  mqtt_transport_mock::state.publishes.clear();
  g_esp_wifi_mock.get_ap_info_result = ESP_OK;
  const uint8_t associated_bssid[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
  std::memcpy(g_esp_wifi_mock.current_ap_info.bssid, associated_bssid, sizeof(associated_bssid));
  frontend.set_device_info(info);
  check_retained_wifi(R"("bssid":"02:11:22:33:44:55")");
}

void test_native_frontend_direct_exposes_portal_reads_without_secrets(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.diagnostics.csi.rx_error_total = 1U;
  frontend_runtime_shim::state.diagnostics.csi.rx_end_error_total = 2U;
  frontend_runtime_shim::state.diagnostics.csi.invalid_estimate_total = 3U;
  frontend_runtime_shim::state.diagnostics.csi.invalid_first_word_total = 4U;
  frontend_runtime_shim::state.diagnostics.csi.sanitized_first_word_total = 5U;
  frontend_runtime_shim::state.diagnostics.csi.provenance_rejected_total = 6U;
  frontend_runtime_shim::state.diagnostics.platform.minimum_free_memory_bytes = 2048U;
  frontend_runtime_shim::state.diagnostics.platform.largest_free_memory_block_bytes = 1024U;
  frontend_runtime_shim::state.diagnostics.platform.cpu_frequency_mhz = 160U;
  frontend_runtime_shim::state.diagnostics.performance.window_ready = true;
  frontend_runtime_shim::state.diagnostics.performance.window_duration_us = 10000000U;
  frontend_runtime_shim::state.diagnostics.performance.runtime_load_percent = 7.5f;
  frontend_runtime_shim::state.diagnostics.performance.loop_samples = 100U;
  frontend_runtime_shim::state.diagnostics.performance.loop_average_us = 75U;
  frontend_runtime_shim::state.diagnostics.performance.loop_maximum_us = 250U;
  frontend_runtime_shim::state.diagnostics.performance.detection_timing_supported = true;
  frontend_runtime_shim::state.diagnostics.performance.detection_samples = 40U;
  frontend_runtime_shim::state.diagnostics.performance.detection_sum_us = 4000U;
  frontend_runtime_shim::state.diagnostics.performance.detection_average_us = 100U;
  frontend_runtime_shim::state.diagnostics.performance.detection_minimum_us = 80U;
  frontend_runtime_shim::state.diagnostics.performance.detection_maximum_us = 140U;
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  direct_http_service_mock::state.diagnostics.accepted_connections = 4U;
  direct_http_service_mock::state.diagnostics.event_client_limit = 2U;
  direct_http_service_mock::state.diagnostics.queue_capacity = 8U;
  direct_http_service_mock::state.diagnostics.dropped_motion_events = 3U;
  mqtt_transport_mock::state.diagnostics.queued_publishes = 5U;
  mqtt_transport_mock::state.diagnostics.queue_capacity = 16U;
  mqtt_transport_mock::state.diagnostics.outbox_capacity_bytes = 8192U;
  mqtt_transport_mock::state.diagnostics.dropped_publishes = 6U;
  mqtt_transport_mock::state.diagnostics.publish_failures = 7U;
  mqtt_transport_mock::state.diagnostics.reconnects = 8U;
  NativeFrontend frontend(&mqtt, nullptr, &direct);

  EspectreDeviceConfig config;
  config.device_label = "Kitchen";
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "broker.local";
  config.mqtt_port = 2883U;
  config.mqtt_username = "private-user";
  config.mqtt_password = "private-password";
  frontend.set_device_config(config);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  wifi.bssid = "AA:BB:CC:DD:EE:FF";
  wifi.channel = 6U;
  wifi.has_saved_config = true;
  wifi.apply_state = "rolled_back";
  wifi.apply_message = "last-known-good configuration restored";
  wifi.scan_message = "Wi-Fi access point scan complete";
  wifi.access_points.push_back(
      NativeFrontend::WifiProvisioningInfo::AccessPoint{"AA:BB:CC:DD:EE:FF", -43, 6U});
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.network.ip_address = "192.168.1.42";
  info.network.channel = 36U;
  frontend.set_device_info(info);
  g_esp_wifi_mock.get_ap_info_result = ESP_ERR_WIFI_NOT_CONNECT;
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  const std::string capabilities =
      direct.emit_request(DirectRequest{"read-cap", "capabilities", "{}"});
  TEST_ASSERT_TRUE(capabilities.find("\"update_sensing\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"csi\":false") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"scan_wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"set_wifi_bssid\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"clear_wifi_bssid\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("\"clear_wifi_credentials\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.find("set_wifi_config") == std::string::npos);

  const std::string status = direct.emit_request(
      DirectRequest{"", "health", "{}", "/espectre/v1/health", "GET"});
  TEST_ASSERT_TRUE(status.find("\"status\":\"ok\"") != std::string::npos);

  const std::string visible_config =
      direct.emit_request(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
  TEST_ASSERT_TRUE(visible_config.find("AA:BB:CC:DD:EE:FF") == std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("broker.local") == std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("\"enabled\":true") != std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("private-user") == std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("private-password") == std::string::npos);
  TEST_ASSERT_TRUE(visible_config.find("\"password\"") == std::string::npos);

  const std::string wifi_snapshot = direct.emit_request(
      DirectRequest{"", "wifi", "{}", "/espectre/v1/wifi", "GET"});
  TEST_ASSERT_TRUE(wifi_snapshot.find("\"ssid\":\"Lab\"") != std::string::npos);
  TEST_ASSERT_TRUE(wifi_snapshot.find("\"pinned_bssid\":\"AA:BB:CC:DD:EE:FF\"") != std::string::npos);
  TEST_ASSERT_TRUE(wifi_snapshot.find("\"band\":\"5g\"") != std::string::npos);
  TEST_ASSERT_TRUE(wifi_snapshot.find("\"channel\":36") != std::string::npos);
  const std::string mqtt_snapshot = direct.emit_request(
      DirectRequest{"", "mqtt", "{}", "/espectre/v1/mqtt", "GET"});
  TEST_ASSERT_TRUE(mqtt_snapshot.find("broker.local") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_snapshot.find("\"username_configured\":true") != std::string::npos);

  const std::string access_points =
      direct.emit_request(DirectRequest{"read-wifi-aps", "wifi_access_points", "{}"});
  TEST_ASSERT_TRUE(access_points.find("AA:BB:CC:DD:EE:FF") != std::string::npos);
  TEST_ASSERT_TRUE(access_points.find("\"rssi_dbm\":-43") != std::string::npos);
  TEST_ASSERT_TRUE(access_points.find("\"channel\":6") != std::string::npos);

  const std::string catalog = direct.emit_request(DirectRequest{"", "read_diagnostics", "{}", "/espectre/v1/diagnostics", "GET"});
  mqtt.emit_command(R"({"command_id":"catalog","command":"read_diagnostics"})");
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.back().payload.find("\"data\":" + catalog) != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"name\":\"csi_hw_error_total\"") != std::string::npos);
  const std::string selected = direct.emit_request(DirectRequest{"", "read_diagnostics", R"({"fields":["csi_hw_error_total","direct_http.send_failures"]})", "/espectre/v1/diagnostics", "GET"});
  mqtt.emit_command(R"({"command_id":"selected","command":"read_diagnostics","fields":["csi_hw_error_total","direct_http.send_failures"]})");
  std::vector<JsonObjectField> mqtt_result;
  TEST_ASSERT_TRUE(parse_json_object_fields(mqtt_transport_mock::state.publishes.back().payload, &mqtt_result));
  const auto *mqtt_data = find_json_object_field(mqtt_result, "data");
  TEST_ASSERT_NOT_NULL(mqtt_data);
  std::vector<JsonObjectField> mqtt_values;
  TEST_ASSERT_TRUE(parse_json_object_fields(mqtt_data->value, &mqtt_values));
  TEST_ASSERT_EQUAL_STRING("10", find_json_object_field(mqtt_values, "csi_hw_error_total")->value.c_str());
  TEST_ASSERT_EQUAL(4, mqtt_values.size());
  TEST_ASSERT_TRUE(selected.find("\"csi_hw_error_total\":10") != std::string::npos);
  std::vector<JsonObjectField> selected_fields;
  TEST_ASSERT_TRUE(parse_json_object_fields(selected, &selected_fields));
  TEST_ASSERT_EQUAL(4, selected_fields.size());
  mqtt_transport_mock::state.diagnostics.queued_publishes = 5U;
  const std::string diagnostics =
      direct.emit_request(DirectRequest{"", "read_diagnostics", R"({"fields":["*"]})",
                                        "/espectre/v1/diagnostics", "GET"});
  mqtt.emit_command("{\"command_id\":\"quality\",\"command\":\"read_diagnostics\",\"fields\":[\"*\"]}");
  const std::string mqtt_diagnostics = mqtt_transport_mock::state.publishes.back().payload;
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_rx_error_total\":1") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_rx_error_total\":1") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_rx_end_error_total\":2") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_rx_end_error_total\":2") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_invalid_estimate_total\":3") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_invalid_estimate_total\":3") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_invalid_first_word_total\":4") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_invalid_first_word_total\":4") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_sanitized_first_word_total\":5") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_sanitized_first_word_total\":5") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"csi_provenance_rejected_total\":6") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_diagnostics.find("\"csi_provenance_rejected_total\":6") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"mqtt\":{") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("broker.local") == std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"scheme\"") == std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"event_clients\":1") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"minimum_free_memory_kb\":") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"largest_free_memory_kb\":1") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"cpu_frequency_mhz\":160") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"runtime_load_percent\":7.5") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"loop_avg_us\":75") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"detection_samples\":40") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"detection_max_us\":140") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"task_stack_high_water_bytes\":") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"event_client_limit\":2") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"queue_capacity\":8") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"accepted_connections\":4") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"dropped_motion_events\":3") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"queued_publishes\":5") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"queue_capacity\":16") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"outbox_capacity_bytes\":8192") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"dropped_publishes\":6") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"publish_failures\":7") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"reconnects\":8") != std::string::npos);
}

void test_native_frontend_direct_set_sensing_is_correlated(void) {
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  wifi.has_saved_config = true;
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());

  const std::string stopped =
      direct.emit_request(DirectRequest{"sense-stop", "update_sensing", "{\"enabled\":false}"});
  TEST_ASSERT_TRUE(stopped.find("\"command_id\":\"sense-stop\"") != std::string::npos);
  TEST_ASSERT_TRUE(stopped.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  const std::string started =
      direct.emit_request(DirectRequest{"sense-start", "update_sensing", "{\"enabled\":true}"});
  TEST_ASSERT_TRUE(started.find("\"command_id\":\"sense-start\"") != std::string::npos);
  TEST_ASSERT_TRUE(started.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_direct_raw_session_enforces_owner_and_keeps_mqtt_quiet(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.device_id = 0x112233445566ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.firmware_version = "test";
  info.chip = "esp32c3";
  info.network.ip_address = "192.168.1.23";

  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_device_config(config);
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend.capabilities().supports_raw_csi);
  direct.emit_client_count(2U);
  mqtt.emit_connection(true);
  mqtt_transport_mock::state.publishes.clear();

  const auto capabilities = direct.emit_deferred_request(
      77U, DirectRequest{"raw-cap", "capabilities", "{}"});
  TEST_ASSERT_TRUE(capabilities.response.find("\"csi\":true") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.response.find("\"protocol_version\":1") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.response.find("\"record_version\":8") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.response.find("\"transport\":\"http\"") != std::string::npos);
  TEST_ASSERT_TRUE(capabilities.response.find("subprotocol") == std::string::npos);

  std::string raw_message;
  TEST_ASSERT_TRUE(direct.emit_raw_session_request(&raw_message));
  TEST_ASSERT_TRUE(direct_http_service_mock::state.raw_session_active);
  TEST_ASSERT_EQUAL(RuntimeOperationState::RAW_COLLECTION, frontend.runtime_.operation_state());

  frontend.on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(9.0f, 1.0f));
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000112233445566/motion"));

  const auto busy = direct.emit_deferred_request(
      88U, DirectRequest{"raw-busy", "update_sensing", "{\"enabled\":false}"});
  TEST_ASSERT_TRUE(busy.response.find("\"code\":\"busy_raw_collection\"") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::REQUESTED));
  TEST_ASSERT_FALSE(direct_http_service_mock::state.raw_session_active);
  TEST_ASSERT_EQUAL(RuntimeOperationState::SENSING, frontend.runtime_.operation_state());
}

void test_native_frontend_rejects_deferred_wifi_mutations_during_raw_collection(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_raw_csi = true;
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x112233445566ULL;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.chip = "esp32c3";
  info.network.ip_address = "192.168.1.23";
  frontend.set_device_info(info);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  int provisioning_calls = 0;
  frontend.set_provisioning_command_callback(
      [&](const std::string &, std::string *) {
        ++provisioning_calls;
        wifi.apply_state = "verifying";
        frontend.set_wifi_provisioning_info(wifi);
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(direct.emit_raw_session_request());

  for (const DirectRequest &request : {
           DirectRequest{"wifi-pin", "set_wifi_bssid", "{\"bssid\":\"E6:FA:C4:20:19:DE\"}"},
           DirectRequest{"wifi-unpin", "clear_wifi_bssid", "{}"},
           DirectRequest{"wifi-clear", "clear_wifi_credentials", "{}"}}) {
    const auto result = direct.emit_deferred_request(77U, request);
    TEST_ASSERT_FALSE(result.deferred);
    TEST_ASSERT_FALSE(static_cast<bool>(result.response_sent_callback));
    TEST_ASSERT_TRUE(result.response.find("\"accepted\":false") != std::string::npos);
    TEST_ASSERT_TRUE(result.response.find("\"code\":\"busy_raw_collection\"") != std::string::npos);
    TEST_ASSERT_EQUAL_STRING(direct.emit_request(request).c_str(), result.response.c_str());
  }
  TEST_ASSERT_EQUAL(0, provisioning_calls);
  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::REQUESTED));

  // Serial provisioning can enter verification while Direct awaits its acknowledgement.
  auto cancelled = direct.emit_deferred_request(76U, DirectRequest{"wifi-unpin", "clear_wifi_bssid", "{}"});
  TEST_ASSERT_TRUE(static_cast<bool>(cancelled.response_sent_callback));
  wifi.apply_state = "verifying";
  frontend.set_wifi_provisioning_info(wifi);
  cancelled.response_sent_callback(false);
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());
  wifi.apply_state = "applied";
  frontend.set_wifi_provisioning_info(wifi);

  auto result = direct.emit_deferred_request(77U, DirectRequest{"wifi-unpin", "clear_wifi_bssid", "{}"});
  TEST_ASSERT_TRUE(result.response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(0, provisioning_calls);
  TEST_ASSERT_TRUE(static_cast<bool>(result.response_sent_callback));
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());
  result.response_sent_callback(true);
  TEST_ASSERT_EQUAL(1, provisioning_calls);
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());
  wifi.apply_state = "rolling_back";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_FALSE(direct.emit_raw_session_request());
  wifi.apply_state = "rolled_back";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(direct.emit_raw_session_request());
  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::REQUESTED));
}

void test_native_frontend_queries_stay_on_requesting_transport_and_mutations_fan_out(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);
  mqtt_transport_mock::state.publishes.clear();
  direct_http_service_mock::state.published_events.clear();

  const std::string query = direct.emit_request(
      DirectRequest{"", "health", "{}", "/espectre/v1/health", "GET"});
  TEST_ASSERT_TRUE(query.find("\"status\":") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());

  const std::string mutation = direct.emit_request(
      DirectRequest{"threshold-fanout", "update_sensing", "{\"threshold\":0.4}"});
  TEST_ASSERT_TRUE(mutation.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/sensing"));
  TEST_ASSERT_TRUE(std::any_of(direct_http_service_mock::state.published_events.begin(),
                               direct_http_service_mock::state.published_events.end(),
                               [](const direct_http_service_mock::PublishedEvent &event) {
                                 return event.event_name == "sensing" &&
                                 event.data_json.find("\"threshold\"") != std::string::npos;
                               }));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/commands/result"));

  mqtt_transport_mock::state.publishes.clear();
  direct_http_service_mock::state.published_events.clear();
  const std::string sensing = direct.emit_request(
      DirectRequest{"sensing-fanout", "update_sensing", "{\"enabled\":false}"});
  TEST_ASSERT_TRUE(sensing.find("\"accepted\":true") != std::string::npos);
  const int sensing_index =
      mqtt_publish_index("espectre/v1/devices/0000abcdeffedcba/sensing");
  TEST_ASSERT_TRUE(sensing_index >= 0);
  TEST_ASSERT_EQUAL(1, static_cast<int>(direct_http_service_mock::state.published_events.size()));
  TEST_ASSERT_EQUAL_STRING(
      "sensing", direct_http_service_mock::state.published_events[0].event_name.c_str());
  TEST_ASSERT_EQUAL_STRING(
      mqtt_transport_mock::state.publishes[static_cast<size_t>(sensing_index)].payload.c_str(),
      direct_http_service_mock::state.published_events[0].data_json.c_str());
}

void test_native_frontend_keeps_direct_available_for_a_legacy_mqtt_endpoint(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceConfig legacy;
  legacy.mqtt_host = "broker.local";
  legacy.mqtt_port = 1883U;
  frontend.set_device_config(legacy);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);

  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(direct_http_service_mock::state.running);
  TEST_ASSERT_EQUAL(0, mqtt_transport_mock::state.setup_calls);
  const std::string status = direct.emit_request(
      DirectRequest{"", "health", "{}", "/espectre/v1/health", "GET"});
  TEST_ASSERT_TRUE(status.find("\"online\":true") != std::string::npos);
  const std::string visible_config = direct.emit_request(
      DirectRequest{"", "mqtt", "{}", "/espectre/v1/mqtt", "GET"});
  TEST_ASSERT_TRUE(visible_config.find("\"configured\":false") != std::string::npos);
}


namespace {

// Give each transport a fresh frontend so that a successful first write
// cannot change the outcome of the second one (especially calibration and OTA).
void expect_command_parity(const char *command, const char *method, const std::string &path,
                           const std::string &params, const std::string &expected_code,
                           bool available = true) {
  const std::string request = espectre_command_request_payload("compare", command, params);
  TEST_ASSERT_FALSE(request.empty());
  DirectRequest http;
  const bool read = std::strcmp(method, "GET") == 0;
  TEST_ASSERT_TRUE(parse_direct_http_request(method, "/espectre/v1/" + path, read ? "" : params,
                                             &http, nullptr, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING(command, http.command.c_str());
  std::string mqtt_data;
  for (bool via_mqtt : {true, false}) {
    setUp();
    auto &caps = frontend_runtime_shim::state.capabilities;
    caps.supports_traffic_target_mac = available;
    caps.supports_csi_sample_spacing = available;
    ota_service_mock::state.start_update_result = available;
    ota_service_mock::state.start_check_result = available;
    MockMqttTransport mqtt;
    MockDirectHttpService direct;
    MockOtaService ota;
    NativeFrontend frontend(&mqtt, &ota, &direct);
    frontend.set_runtime_config(RuntimeConfig{});
    EspectreDeviceConfig config;
    config.device_id = 0x0000abcdeffedcbaULL;
    config.mqtt_scheme = "mqtt";
    config.mqtt_host = "localhost";
    config.mqtt_port = 1883U;
    frontend.set_device_config(config);
    EspectreDeviceInfo info;
    info.network.ip_address = "192.0.2.1";
    frontend.set_device_info(info);
    NativeFrontend::WifiProvisioningInfo wifi;
    wifi.band_control = available;
    frontend.set_wifi_provisioning_info(wifi);
    frontend.set_provisioning_command_callback([](const std::string &, std::string *) { return true; });
    frontend.set_device_config_change_callback(
        [available](const EspectreDeviceConfig &, bool, std::string *) { return available; });
    TEST_ASSERT_TRUE(frontend.setup());
    std::string response;
    if (via_mqtt) {
      mqtt.emit_command(request);
      const int index = mqtt_publish_index(espectre_topic(config, "commands/result"));
      TEST_ASSERT_TRUE_MESSAGE(index >= 0, request.c_str());
      response = mqtt_transport_mock::state.publishes.at(index).payload;
    } else {
      response = direct.emit_request(http);
      if (read && expected_code == "ok") {
        // HTTP returns the selected diagnostics directly, MQTT wraps them in data.
        TEST_ASSERT_TRUE_MESSAGE(mqtt_data == response, request.c_str());
        continue;
      }
    }

    const std::string context = (via_mqtt ? "MQTT " : "Direct ") + request + " -> " + response;
    std::vector<JsonObjectField> fields;
    TEST_ASSERT_TRUE_MESSAGE(parse_json_object_fields(response, &fields), context.c_str());
    const auto *accepted = find_json_object_field(fields, "accepted");
    const auto *code = find_json_object_field(fields, "code");
    TEST_ASSERT_TRUE_MESSAGE(accepted && accepted->type == JsonValueType::BOOLEAN, context.c_str());
    TEST_ASSERT_TRUE_MESSAGE(code && code->type == JsonValueType::STRING, context.c_str());
    TEST_ASSERT_TRUE_MESSAGE(code->value == expected_code, context.c_str());
    TEST_ASSERT_TRUE_MESSAGE(accepted->value == (expected_code == "ok" ? "true" : "false"), context.c_str());
    if (via_mqtt) {
      TEST_ASSERT_TRUE_MESSAGE(extract_json_string(response, "command_id") == "compare", context.c_str());
      TEST_ASSERT_TRUE_MESSAGE(extract_json_string(response, "command") == command, context.c_str());
      if (read && expected_code == "ok") {
        const auto *data = find_json_object_field(fields, "data");
        TEST_ASSERT_TRUE_MESSAGE(data && data->type == JsonValueType::OBJECT, context.c_str());
        mqtt_data = data->value;
      }
    }
  }
}

}  // namespace

void test_shared_commands_return_the_same_application_results(void) {
  for (bool available : {true, false}) {
    expect_command_parity("update_device", "PATCH", "device", R"({"label":"Lab \"A\""})",
                          available ? "ok" : "unavailable", available);
    for (const char *band : {"auto", "2g", "5g"}) {
      expect_command_parity("set_wifi_band", "PUT", "wifi/band", std::string(R"({"band_policy":")") + band + R"("})",
                            available ? "ok" : "unsupported", available);
    }
    expect_command_parity("update_sensing", "PATCH", "sensing", R"({"csi_sample_spacing":"distinct"})",
                          available ? "ok" : "unsupported", available);
    for (const char *channel : {"{}", R"({"channel":"preview"})", R"({"channel":"release"})",
                                R"({"channel":"develop"})"}) {
      expect_command_parity("check_ota", "POST", "ota/checks", channel, available ? "ok" : "busy", available);
      expect_command_parity("start_ota", "POST", "ota/updates", channel, available ? "ok" : "busy", available);
    }
  }
  expect_command_parity("recalibrate", "POST", "sensing/calibrations", "{}", "ok");
  expect_command_parity("recalibrate", "POST", "sensing/calibrations", R"({"enabled":false})", "invalid_params");
  expect_command_parity("update_device", "PATCH", "device", R"({"label":false})", "invalid_params");
  expect_command_parity("set_wifi_band", "PUT", "wifi/band", R"({"band_policy":"other"})", "invalid_params");
  expect_command_parity("check_ota", "POST", "ota/checks", R"({"channel":"other"})", "invalid_params");
  expect_command_parity("start_ota", "POST", "ota/updates", R"({"channel":true})", "invalid_params");
}

void test_generated_command_parameters_match_over_mqtt_and_direct(void) {
  // The label limit counts bytes, including both bytes of the final accented letter.
  constexpr auto limit = ESPECTRE_DEVICE_LABEL_MAX_LENGTH;
  expect_command_parity("update_device", "PATCH", "device", R"({"label":""})", "ok");
  for (size_t length : {limit - 1U, limit, limit + 1U}) {
    const std::string label = std::string(length - 2U, 'A') + "é";
    expect_command_parity("update_device", "PATCH", "device", R"({"label":")" + label + R"("})",
                          length <= limit ? "ok" : "invalid_params");
  }
  // Exercise the same JSON types across the string parameters and the parameterless command.
  for (const std::string value : {"false", "42", "[]", "{}", "null"}) {
    const std::string channel = R"({"channel":)" + value + "}";
    expect_command_parity("check_ota", "POST", "ota/checks", channel, "invalid_params");
    expect_command_parity("start_ota", "POST", "ota/updates", channel, "invalid_params");
    expect_command_parity("set_wifi_band", "PUT", "wifi/band", R"({"band_policy":)" + value + "}", "invalid_params");
    expect_command_parity("update_device", "PATCH", "device", R"({"label":)" + value + "}", "invalid_params");
    expect_command_parity("recalibrate", "POST", "sensing/calibrations", channel, "invalid_params");
  }
  for (int percent : {-1, 0, 1, 99, 100, 101}) {
    const std::string params = R"({"threshold":)" + std::to_string(percent / 100.0) + "}";
    expect_command_parity("update_sensing", "PATCH", "sensing", params,
                          percent >= 0 && percent <= 100 ? "ok" : "invalid_params");
  }
  constexpr int low = RUNTIME_MOTION_HITS_MIN;
  constexpr int high = RUNTIME_MOTION_HITS_MAX;
  for (int on : {low - 1, low, high, high + 1}) {
    for (int off : {low - 1, low, high, high + 1}) {
      const auto params = R"({"motion_on_hits":)" + std::to_string(on) + R"(,"motion_off_hits":)" +
                          std::to_string(off) + "}";
      const bool valid = on >= low && on <= high && off >= low && off <= high;
      expect_command_parity("update_sensing", "PATCH", "sensing", params, valid ? "ok" : "invalid_params");
    }
  }
}

void test_generated_diagnostic_selections_match_over_mqtt_and_direct(void) {
  const auto step = esp_timer_mock::step_us;
  esp_timer_mock::step_us = 0;
  expect_command_parity("read_diagnostics", "GET", "diagnostics", "{}", "ok");
  const auto compare = [](const std::string &selection, const char *code) {
    expect_command_parity("read_diagnostics", "GET", "diagnostics?fields=" + encode_urlencoded_component(selection),
                          R"({"fields":)" + selection + "}", code);
  };
  compare("[]", "ok");
  compare(R"(["*"])", "ok");
  compare(R"(["unknown"])", "invalid_params");
  compare("false", "invalid_params");
  // Duplicates are permitted, but the wildcard must stand alone.
  const std::string names[] = {"csi_hw_error_total", "traffic_tx_pps", "direct_http.send_failures"};
  for (const auto &first : names) {
    compare(R"([")" + first + R"("])", "ok");
    compare(R"(["*",")" + first + R"("])", "invalid_params");
    for (const auto &second : names) {
      compare(R"([")" + first + R"(",")" + second + R"("])", "ok");
    }
  }
  esp_timer_mock::step_us = step;
}

void test_generated_sensing_subsets_match_over_mqtt_and_direct(void) {
  // Generate both a valid update and one with a single out-of-contract
  // value for every non-empty subset. The seed keeps failures reproducible.
  struct Field {
    const char *valid;
    const char *invalid;
  };
  std::mt19937 rng(330U);
  constexpr Field fields[] = {
      {R"("enabled":true)", R"("enabled":1)"},
      {R"("threshold":0.35)", R"("threshold":1.01)"},
      {R"("motion_on_hits":1,"motion_off_hits":20)", R"("motion_on_hits":1)"},
      {R"("detector":"high_accuracy")", R"("detector":"other")"},
      {R"("traffic_generator_mode":"external")", R"("traffic_generator_mode":false)"},
      {R"("traffic_generator_target_mac":"02:00:00:00:00:01")", R"("traffic_generator_target_mac":"other")"},
      {R"("csi_sample_spacing":"distinct")", R"("csi_sample_spacing":1)"},
  };
  expect_command_parity("update_sensing", "PATCH", "sensing", "{}", "invalid_params");
  for (unsigned mask = 1; mask < (1U << std::size(fields)); ++mask) {
    std::vector<Field> subset;
    for (size_t i = 0; i < std::size(fields); ++i) {
      if (mask & (1U << i)) subset.push_back(fields[i]);
    }
    std::shuffle(subset.begin(), subset.end(), rng);
    for (const size_t replacement : {subset.size(), static_cast<size_t>(rng() % subset.size())}) {
      std::string body = "{";
      for (size_t i = 0; i < subset.size(); ++i) {
        if (i) body += ',';
        body += i == replacement ? subset[i].invalid : subset[i].valid;
      }
      expect_command_parity("update_sensing", "PATCH", "sensing", body + "}",
                            replacement == subset.size() ? "ok" : "invalid_params");
    }
  }
}

// Updates one sensing field over Direct and then MQTT, and checks that the
// capability flag, the published sensing message, and the Direct read agree.
void expect_sensing_field_parity(const char *feature, const char *field_name,
                                 const char *direct_value, const char *mqtt_value) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);
  const auto catalog = direct.emit_request(DirectRequest{"", "capabilities", "{}", "/espectre/v1/capabilities", "GET"});
  TEST_ASSERT_TRUE(catalog.find(std::string("\"") + feature + "\":true") != std::string::npos);
  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  const int catalog_index = mqtt_publish_index("espectre/v1/devices/0000abcdeffedcba/capabilities");
  TEST_ASSERT_TRUE(catalog_index >= 0);
  std::vector<JsonObjectField> mqtt_catalog, direct_catalog;
  TEST_ASSERT_TRUE(parse_json_object_fields(
      mqtt_transport_mock::state.publishes[static_cast<size_t>(catalog_index)].payload, &mqtt_catalog));
  TEST_ASSERT_TRUE(parse_json_object_fields(catalog, &direct_catalog));
  const auto *mqtt_features = find_json_object_field(mqtt_catalog, "features");
  const auto *direct_features = find_json_object_field(direct_catalog, "features");
  TEST_ASSERT_NOT_NULL(mqtt_features);
  TEST_ASSERT_NOT_NULL(direct_features);
  TEST_ASSERT_EQUAL_STRING(direct_features->value.c_str(), mqtt_features->value.c_str());
  for (bool via_mqtt : {false, true}) {
    mqtt_transport_mock::state.publishes.clear();
    direct_http_service_mock::state.published_events.clear();
    const std::string value = via_mqtt ? mqtt_value : direct_value;
    const std::string field = std::string("\"") + field_name + "\":\"" + value + "\"";
    if (via_mqtt) mqtt.emit_command("{\"command_id\":\"field\",\"command\":\"update_sensing\"," + field + "}");
    else {
      const auto result = direct.emit_request(DirectRequest{"field", "update_sensing", "{" + field + "}"});
      TEST_ASSERT_TRUE(result.find("\"accepted\":true") != std::string::npos);
    }
    const int index = mqtt_publish_index("espectre/v1/devices/0000abcdeffedcba/sensing");
    TEST_ASSERT_TRUE(index >= 0);
    const auto &payload = mqtt_transport_mock::state.publishes[static_cast<size_t>(index)].payload;
    TEST_ASSERT_TRUE(payload.find(field) != std::string::npos);
    const auto read = direct.emit_request(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
    TEST_ASSERT_EQUAL_STRING(payload.c_str(), read.c_str());
    TEST_ASSERT_TRUE(std::any_of(direct_http_service_mock::state.published_events.begin(),
        direct_http_service_mock::state.published_events.end(), [&](const auto &event) {
          return event.event_name == "sensing" && event.data_json == payload;
        }));
  }
}

void test_raw_destination_commands_publish_identical_direct_and_mqtt_state(void) {
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  expect_sensing_field_parity("traffic_generator_target_mac", "traffic_generator_target_mac",
                              "10:b4:1d:e8:ec:00", "auto");
}

void test_sample_spacing_commands_publish_identical_direct_and_mqtt_state(void) {
  frontend_runtime_shim::state.capabilities.supports_csi_sample_spacing = true;
  expect_sensing_field_parity("csi_sample_spacing", "csi_sample_spacing", "distinct", "half_slot");
}

void expect_native_motion_hits_limit(const RuntimeConfig &runtime_config, unsigned max_hits) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_runtime_config(runtime_config);
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);

  const std::string limit = R"("motion_hits":{"min":1,"max":)" + std::to_string(max_hits) + "}";
  const auto catalog = direct.emit_request(DirectRequest{"", "capabilities", "{}", "/espectre/v1/capabilities", "GET"});
  TEST_ASSERT_TRUE(catalog.find(limit) != std::string::npos);
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/capabilities", limit.c_str()));

  // An invalid count must reject the entire command before a threshold write.
  const std::string fields = R"("threshold":0.45,"motion_on_hits":4,"motion_off_hits":)";
  const std::string invalid = fields + std::to_string(max_hits + 1U);
  const auto rejected = direct.emit_deferred_request(77U, DirectRequest{"bad", "update_sensing", "{" + invalid + "}"});
  TEST_ASSERT_FALSE(rejected.deferred);
  TEST_ASSERT_TRUE(rejected.response.find(R"("code":"invalid_params")") != std::string::npos);
  mqtt.emit_command(R"({"command_id":"bad","command":"update_sensing",)" + invalid + "}");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/commands/result",
                                               R"("code":"invalid_params")"));
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_motion_hits_calls);

  const std::string valid = fields + std::to_string(max_hits);
  const auto accepted = direct.emit_request(DirectRequest{"ok", "update_sensing", "{" + valid + "}"});
  TEST_ASSERT_TRUE(accepted.find(R"("accepted":true)") != std::string::npos);
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(max_hits, frontend_runtime_shim::state.last_motion_off_hits);
  mqtt.emit_command(R"({"command_id":"ok","command":"update_sensing",)" + valid + "}");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/commands/result",
                                               R"("accepted":true)"));
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(max_hits, frontend_runtime_shim::state.last_motion_off_hits);
}

void test_native_motion_hits_default_limit_matches_direct_and_mqtt(void) {
  expect_native_motion_hits_limit(RuntimeConfig{}, 20U);
}

void test_native_motion_hits_extended_limit_matches_direct_and_mqtt(void) {
  RuntimeConfig config;
  config.motion_hits_max = RUNTIME_MOTION_HITS_EXTENDED_MAX;
  expect_native_motion_hits_limit(config, 255U);
}

int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_shared_commands_return_the_same_application_results);
  RUN_TEST(test_generated_command_parameters_match_over_mqtt_and_direct);
  RUN_TEST(test_generated_diagnostic_selections_match_over_mqtt_and_direct);
  RUN_TEST(test_generated_sensing_subsets_match_over_mqtt_and_direct);
  RUN_TEST(test_raw_destination_commands_publish_identical_direct_and_mqtt_state);
  RUN_TEST(test_sample_spacing_commands_publish_identical_direct_and_mqtt_state);
  RUN_TEST(test_native_motion_hits_default_limit_matches_direct_and_mqtt);
  RUN_TEST(test_native_motion_hits_extended_limit_matches_direct_and_mqtt);
  RUN_TEST(test_native_frontend_direct_service_follows_station_address_lifecycle);
  RUN_TEST(test_native_frontend_direct_requests_share_command_dispatch_and_return_correlated_results);
  RUN_TEST(test_native_frontend_peer_discovery_is_capability_gated_correlated_and_bounded);
  RUN_TEST(test_native_frontend_peer_discovery_drops_completion_after_wifi_loss_and_shutdown);
  RUN_TEST(test_native_frontend_direct_updates_bssid_and_mqtt_without_returning_secrets);
  RUN_TEST(test_native_direct_reuses_omitted_mqtt_credentials_only_for_the_same_broker);
  RUN_TEST(test_native_frontend_does_not_publish_motion_without_ready_csi);
  RUN_TEST(test_native_mqtt_tracks_the_associated_bssid_without_direct);
  RUN_TEST(test_native_frontend_direct_exposes_portal_reads_without_secrets);
  RUN_TEST(test_native_frontend_keeps_direct_available_for_a_legacy_mqtt_endpoint);
  RUN_TEST(test_native_frontend_direct_set_sensing_is_correlated);
  RUN_TEST(test_native_frontend_direct_raw_session_enforces_owner_and_keeps_mqtt_quiet);
  RUN_TEST(test_native_frontend_rejects_deferred_wifi_mutations_during_raw_collection);
  RUN_TEST(test_native_frontend_queries_stay_on_requesting_transport_and_mutations_fan_out);
  return UNITY_END();
}
