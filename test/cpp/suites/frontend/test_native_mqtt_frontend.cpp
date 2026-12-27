/*
 * ESPectre - Native MQTT Frontend Tests
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "native_frontend_test_support.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "protocol_json.h"

#include <cstdlib>

void test_wifi_band_commands_share_the_radio_and_publish_only_confirmed_policies(void) {
  struct Transport : MockMqttTransport {
    bool retained{false};
    bool command_retained() const override { return retained; }
  } mqtt;
  MockOtaService ota;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt, &ota, &direct);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.20";
  info.network.channel = 6U;
  frontend.set_device_info(info);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Test";
  wifi.band_policy = WifiBandPolicy::AUTO;
  frontend.set_wifi_provisioning_info(wifi);
  std::vector<std::string> requests;
  frontend.set_provisioning_command_callback([&](const std::string &value, std::string *) {
    requests.push_back(value);
    return true;
  });
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  const std::string request = R"({"command_id":"band","command":"set_wifi_band","band_policy":"5g"})";
  const auto result = espectre_topic(config, "commands/result");
  const auto state = espectre_topic(config, "wifi");
  mqtt.emit_command(request);
  TEST_ASSERT_TRUE(requests.empty());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(result, R"("code":"unsupported")"));
  mqtt.emit_connection(false);
  wifi.band_control = true;
  frontend.set_wifi_provisioning_info(wifi);
  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  const auto caps = espectre_topic(config, "capabilities");
  const auto direct_caps = direct.emit_request(DirectRequest{"", "capabilities", "{}", "/espectre/v1/capabilities", "GET"});
  for (const char *feature : {"set_wifi_band", R"("wifi_band":true)", R"("band_rollback":true)",
                              R"("band_rollback_seconds":60)"}) {
    TEST_ASSERT_TRUE(has_mqtt_publish_containing(caps, feature));
    TEST_ASSERT_TRUE(direct_caps.find(feature) != std::string::npos);
  }
  mqtt.retained = true;
  mqtt.emit_command(request);
  TEST_ASSERT_TRUE(requests.empty());
  mqtt.retained = false;
  mqtt.emit_command(request);
  TEST_ASSERT_EQUAL(1U, requests.size());
  TEST_ASSERT_EQUAL_STRING("SET_WIFI_BAND:band=5g", requests.back().c_str());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(result, R"("accepted":true)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_policy":"auto")"));
  TEST_ASSERT_FALSE(has_mqtt_publish_containing(state, R"("band_policy":"5g")"));

  // A second transport cannot start an OTA job during the response grace period.
  wifi.band_change_result = "pending";
  frontend.set_wifi_provisioning_info(wifi);
  mqtt.emit_command(R"({"command_id":"ota","command":"start_ota"})");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(result, R"("code":"unavailable")"));
  TEST_ASSERT_EQUAL(0, ota_service_mock::state.start_update_calls);
  mqtt.emit_connection(false);
  wifi.band_change_id = 7U;
  wifi.band_change_result = "rolled_back";
  frontend.set_wifi_provisioning_info(wifi);
  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_change_id":7)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_change_result":"rolled_back")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_policy":"auto")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band":"2g")"));
  TEST_ASSERT_FALSE(has_mqtt_publish_containing(state, "Test"));
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.at(mqtt_publish_index(state)).retain);
  mqtt.retained = true;
  mqtt.emit_command(request);
  TEST_ASSERT_EQUAL(1U, requests.size());
  DirectRequest put;
  TEST_ASSERT_TRUE(parse_direct_http_request("PUT", "/espectre/v1/wifi/band", R"({"band_policy":"5g"})", &put));
  TEST_ASSERT_TRUE(direct.emit_request(put).find(R"("accepted":true)") != std::string::npos);
  TEST_ASSERT_EQUAL(2U, requests.size());
  TEST_ASSERT_EQUAL_STRING(requests.front().c_str(), requests.back().c_str());
  mqtt.emit_connection(false);
  wifi.band_change_id++;
  wifi.band_change_result = "applied";
  wifi.band_policy = WifiBandPolicy::BAND_5G;
  frontend.set_wifi_provisioning_info(wifi);
  // The actual AP reported by the radio takes precedence over a cached channel.
  g_esp_wifi_mock.current_ap_info.primary = 36U;
  frontend.set_device_info(info);
  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  for (const char *field : {R"("band_change_result":"applied")", R"("band_policy":"5g")", R"("band":"5g")",
                            R"("channel":36)"}) {
    TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, field));
    TEST_ASSERT_TRUE(direct.emit_request(DirectRequest{"", "wifi", "{}", "/espectre/v1/wifi", "GET"}).find(field)
                     != std::string::npos);
  }
  esp_wifi_mock_reset();
}

void test_band_reconnect_retries_latest_wifi_and_availability_before_discovery(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.20";
  frontend.set_device_info(info);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Test";
  wifi.band_control = true;
  wifi.band_policy = WifiBandPolicy::AUTO;
  wifi.band_change_id = 7U;
  wifi.band_change_result = "pending";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  mqtt.emit_connection(false);
  mqtt_transport_mock::state.publishes.clear();
  auto &queue = mqtt_transport_mock::state.diagnostics;
  queue.queue_capacity = 1U;
  queue.queued_publishes = 1U;
  mqtt.emit_connection(true);
  frontend.loop();
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());

  // The outcome can change while the queue is full. Never replay a stale snapshot.
  wifi.band_change_result = "rolled_back";
  frontend.set_wifi_provisioning_info(wifi);
  queue.queued_publishes = 0U;
  frontend.loop();
  const auto state = espectre_topic(config, "wifi");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_change_result":"rolled_back")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(state, R"("band_policy":"auto")"));
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.at(mqtt_publish_index(state)).retain);
  queue.queued_publishes = 0U;
  frontend.loop();
  const auto health = espectre_topic(config, "health");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(health, R"("online":true)"));
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.at(mqtt_publish_index(health)).retain);
  mqtt_transport_mock::state.publishes.clear();
  queue.queued_publishes = 0U;
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish(state));
  TEST_ASSERT_FALSE(has_mqtt_publish(health));
}

void test_native_frontend_mqtt_connect_enables_live_telemetry(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);

  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);

  mqtt.emit_connection(false);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
}

void test_native_frontend_retries_retained_state_before_discovery_on_reconnect(void) {
  auto &runtime = frontend_runtime_shim::state;
  runtime.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  MockOtaService ota;
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt, &ota);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());

  auto &queue = mqtt_transport_mock::state.diagnostics;
  auto &publishes = mqtt_transport_mock::state.publishes;
  queue.queue_capacity = 16U;
  mqtt.emit_connection(true);
  TEST_ASSERT_EQUAL(queue.queue_capacity, queue.queued_publishes);
  mqtt.emit_connection(false);
  publishes.clear();
  mqtt.emit_connection(true);
  frontend.loop();
  TEST_ASSERT_TRUE(publishes.empty());

  // Discovery still occupies the queue. Free just one slot per loop.
  --queue.queued_publishes;
  frontend.loop();
  TEST_ASSERT_EQUAL(1U, publishes.size());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(espectre_topic(config, "health"), R"("online":true)"));
  runtime.snapshot.threshold = 0.5f;
  runtime.emit_threshold_on_next_loop = true;
  frontend.loop();
  --queue.queued_publishes;
  frontend.loop();
  TEST_ASSERT_EQUAL(2U, publishes.size());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(espectre_topic(config, "sensing"), R"("threshold":0.500000)"));

  for (int i = 0; i < 5; ++i) {
    queue.queued_publishes = 0U;
    frontend.loop();
  }
  for (const char *suffix : {"health", "sensing", "capabilities", "device", "wifi", "ota"}) {
    const auto topic = espectre_topic(config, suffix);
    TEST_ASSERT_EQUAL(1, std::count_if(publishes.begin(), publishes.end(), [&](const auto &publish) {
      return publish.retain && publish.topic == topic;
    }));
  }
  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "ha/motion/state"), "ON"));

  // A later runtime change can also arrive after the initial state was accepted.
  publishes.clear();
  queue.queued_publishes = queue.queue_capacity;
  runtime.snapshot.threshold = 0.25f;
  runtime.emit_threshold_on_next_loop = true;
  frontend.loop();
  queue.queued_publishes = 0U;
  frontend.loop();
  frontend.loop();
  TEST_ASSERT_EQUAL(1U, publishes.size());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(espectre_topic(config, "sensing"), R"("threshold":0.250000)"));
}

void test_native_frontend_direct_reports_mqtt_connection_changes(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events.empty());

  direct_http_service_mock::state.published_events.clear();
  mqtt.emit_connection(false);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events.empty());
}

void test_native_frontend_direct_clear_mqtt_disconnects_and_reports_status(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);
  mqtt.emit_connection(true);
  direct_http_service_mock::state.published_events.clear();

  const std::string response = direct.emit_request(
      DirectRequest{"clear-mqtt", "clear_mqtt", "{}"});

  TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.shutdown_called);
  TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events.empty());

  const std::string mqtt_status = direct.emit_request(
      DirectRequest{"", "mqtt", "{}", "/espectre/v1/mqtt", "GET"});
  TEST_ASSERT_TRUE(mqtt_status.find("\"configured\":false") != std::string::npos);
}

void test_native_frontend_live_telemetry_publishes_mqtt_telemetry(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  mqtt_transport_mock::state.publishes.clear();

  RuntimeSnapshot snapshot = make_ready_snapshot();
  frontend.on_periodic_update(snapshot, 10);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));

  mqtt_transport_mock::state.publishes.clear();
  frontend.on_live_telemetry(snapshot);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());
  frontend.loop();
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic == "espectre/v1/devices/0000abcdeffedcba/motion" &&
                                        publish.payload.find("\"state\":\"motion\"") != std::string::npos &&
                                        publish.payload.find("\"score\":2.75") != std::string::npos;
                               }));
}

void test_native_frontend_mqtt_set_threshold_command_publishes_result(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command("{\"command_id\":\"cmd-1\",\"command\":\"update_sensing\",\"threshold\":0.45}");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL_FLOAT(0.45f, frontend_runtime_shim::state.last_threshold);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  const auto &publish = mqtt_transport_mock::state.publishes.back();
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result", publish.topic.c_str());
  TEST_ASSERT_TRUE(publish.payload.find("\"accepted\":true") != std::string::npos);
}

void test_native_frontend_mqtt_rejects_protocol_metadata(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command(
      "{\"command_id\":\"cmd-version\",\"command\":\"update_sensing\","
      "\"protocol_version\":\"2.0\",\"threshold\":0.4}");

  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  const auto &publish = mqtt_transport_mock::state.publishes.back();
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result", publish.topic.c_str());
  TEST_ASSERT_TRUE(publish.payload.find("\"command_id\":\"cmd-version\"") != std::string::npos);
  TEST_ASSERT_TRUE(publish.payload.find("\"command\":\"update_sensing\"") != std::string::npos);
  TEST_ASSERT_TRUE(publish.payload.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_TRUE(publish.payload.find("\"code\":\"invalid_params\"") != std::string::npos);
}

void test_native_frontend_mqtt_set_device_label_persists_and_republishes_info(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.device_label = "Living Room";
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  std::vector<EspectreDeviceConfig> persisted_configs;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  frontend.set_device_config_change_callback(
      [&persisted_configs](const EspectreDeviceConfig &updated, bool clear, std::string *) {
        TEST_ASSERT_FALSE(clear);
        persisted_configs.push_back(updated);
        return true;
      });
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command(
      "{\"command_id\":\"label-1\",\"command\":\"update_device\",\"label\":\"Kitchen Sensor\"}");

  TEST_ASSERT_EQUAL_STRING("Kitchen Sensor", frontend.device_config().device_label.c_str());
  TEST_ASSERT_EQUAL(1, static_cast<int>(persisted_configs.size()));
  TEST_ASSERT_EQUAL_STRING("Kitchen Sensor", persisted_configs[0].device_label.c_str());
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic == "espectre/v1/devices/0000abcdeffedcba/device" &&
                                        publish.retain &&
                                        publish.payload.find("\"label\":\"Kitchen Sensor\"") !=
                                            std::string::npos;
                               }));
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  const auto &result = mqtt_transport_mock::state.publishes.back();
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result", result.topic.c_str());
  TEST_ASSERT_TRUE(result.payload.find("\"command\":\"update_device\"") != std::string::npos);
  TEST_ASSERT_TRUE(result.payload.find("\"accepted\":true") != std::string::npos);
}

void test_native_frontend_mqtt_recalibrate_command_publishes_result(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command("{\"command_id\":\"cmd-recal\",\"command\":\"recalibrate\"}");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.trigger_recalibration_calls);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  const auto &publish = mqtt_transport_mock::state.publishes.back();
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result", publish.topic.c_str());
  TEST_ASSERT_TRUE(publish.payload.find("\"accepted\":true") != std::string::npos);
}

void test_native_frontend_mqtt_detector_command_updates_runtime(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  RuntimeConfig runtime_config;
  frontend.set_runtime_config(runtime_config);
  TEST_ASSERT_TRUE(frontend.setup());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command(
      "{\"command_id\":\"det-1\",\"command\":\"update_sensing\",\"detector\":\"lightweight\"}");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_detector_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_detector == DetectionAlgorithm::LIGHTWEIGHT);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.back().payload.find("\"accepted\":true") !=
                   std::string::npos);
}

void test_native_frontend_mqtt_motion_hits_command_updates_runtime(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  RuntimeConfig runtime_config;
  frontend.set_runtime_config(runtime_config);
  TEST_ASSERT_TRUE(frontend.setup());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command(
      "{\"command_id\":\"motion-1\",\"command\":\"update_sensing\",\"motion_on_hits\":5,\"motion_off_hits\":3}");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(5U, frontend_runtime_shim::state.last_motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(3U, frontend_runtime_shim::state.last_motion_off_hits);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.back().payload.find("\"accepted\":true") !=
                   std::string::npos);
}

void test_native_frontend_mqtt_traffic_commands_update_runtime(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  RuntimeConfig runtime_config;
  frontend.set_runtime_config(runtime_config);
  TEST_ASSERT_TRUE(frontend.setup());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command(
      "{\"command_id\":\"traffic-1\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"pacing\"}");
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.back().payload.find("\"accepted\":false") !=
                   std::string::npos);

  mqtt.emit_command(
      "{\"command_id\":\"traffic-1b\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"external\"}");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);

  mqtt.emit_command(
      "{\"command_id\":\"traffic-2\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"ping\"}");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::PING);
  TEST_ASSERT_TRUE(!mqtt_transport_mock::state.publishes.empty());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.back().payload.find("\"accepted\":true") !=
                   std::string::npos);
}

void test_native_frontend_mqtt_rejects_direct_local_commands_with_forbidden(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command(
      "{\"command_id\":\"wifi-local\",\"command\":\"set_wifi_bssid\",\"bssid\":\"E6:FA:C4:20:19:DE\"}");

  TEST_ASSERT_EQUAL(1, static_cast<int>(mqtt_transport_mock::state.publishes.size()));
  const auto &result = mqtt_transport_mock::state.publishes[0];
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result", result.topic.c_str());
  TEST_ASSERT_TRUE(result.payload.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_TRUE(result.payload.find("\"code\":\"forbidden\"") != std::string::npos);
}

void test_native_frontend_mqtt_info_and_stats_commands_publish_protocol_payloads(void) {
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend_runtime_shim::state.diagnostics.traffic.generator_packets_total = 100U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 100U;
  frontend_runtime_shim::state.diagnostics.csi.accepted_total = 90U;
  frontend_runtime_shim::state.diagnostics.csi.filtered_total = 10U;

  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  frontend_runtime_shim::state.diagnostics.traffic.generator_packets_total = 600U;
  frontend_runtime_shim::state.diagnostics.csi.callbacks_total = 580U;
  frontend_runtime_shim::state.diagnostics.csi.accepted_total = 540U;
  frontend_runtime_shim::state.diagnostics.csi.filtered_total = 40U;
  frontend_runtime_shim::state.diagnostics.link.channel = 10U;
  frontend_runtime_shim::state.diagnostics.link.rssi_dbm = -55;
  frontend_runtime_shim::state.diagnostics_sample.generator_pps = 0.0f;
  frontend_runtime_shim::state.diagnostics_sample.traffic_rx_pps = 120.0f;
  frontend_runtime_shim::state.diagnostics_sample.traffic_tx_pps = 100.0f;
  frontend_runtime_shim::state.diagnostics_sample.csi_callback_pps = 96.0f;
  frontend_runtime_shim::state.diagnostics_sample.csi_accepted_pps = 90.0f;
  frontend_runtime_shim::state.diagnostics_sample.csi_filtered_pps = 6.0f;
  frontend_runtime_shim::state.diagnostics_sample.csi_hw_error_pps = 0.4f;
  frontend_runtime_shim::state.diagnostics_sample.wifi_channel = 10U;
  frontend_runtime_shim::state.diagnostics_sample.wifi_rssi_dbm = -55;
  mqtt_transport_mock::state.publishes.clear();

  RuntimeSnapshot snapshot = make_ready_snapshot();
  frontend.on_motion_state_changed(snapshot);
  frontend.loop();
  mqtt_transport_mock::state.publishes.clear();
  const int64_t clock_step = esp_timer_mock::step_us;
  esp_timer_mock::step_us = 0;
  mqtt.emit_command("{\"command_id\":\"cmd-diagnostics\",\"command\":\"read_diagnostics\",\"fields\":[\"*\"]}");

  TEST_ASSERT_EQUAL(1, static_cast<int>(mqtt_transport_mock::state.publishes.size()));
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result",
                           mqtt_transport_mock::state.publishes[0].topic.c_str());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"uptime\":") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"free_memory_kb\":") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"loop_time_ms\":") != std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"traffic_tx_pps\":100") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"csi_callback_pps\":96") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"csi_accepted_pps\":90") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"csi_filtered_pps\":6") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"csi_hw_error_pps\":0.4") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"wifi_channel\":10") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"wifi_rssi_dbm\":-55") !=
                   std::string::npos);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"movement\":") == std::string::npos);
  const std::string http_diagnostics = direct.emit_request(
      DirectRequest{"", "read_diagnostics", R"({"fields":["*"]})", "/espectre/v1/diagnostics", "GET"});
  std::vector<JsonObjectField> result_fields;
  TEST_ASSERT_TRUE(parse_json_object_fields(mqtt_transport_mock::state.publishes[0].payload, &result_fields));
  const auto data = std::find_if(result_fields.begin(), result_fields.end(), [](const JsonObjectField &field) {
    return field.name == "data";
  });
  TEST_ASSERT_TRUE(data != result_fields.end());
  esp_timer_mock::step_us = clock_step;
  TEST_ASSERT_EQUAL_STRING(http_diagnostics.c_str(), data->value.c_str());
  TEST_ASSERT_TRUE(http_diagnostics.find("\"generator_pps\":0") != std::string::npos);
  TEST_ASSERT_TRUE(http_diagnostics.find("\"traffic_rx_pps\":120") != std::string::npos);
}

static void check_direct_presence_isolation(bool enabled) {
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot = make_ready_snapshot();
  backend.snapshot.presence_enabled = enabled;
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  RuntimeConfig runtime_config;
  runtime_config.csi_target_pps = 50U;
  frontend.set_runtime_config(runtime_config);
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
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
  TEST_ASSERT_TRUE(frontend.runtime_config().experimental_presence);
  TEST_ASSERT_EQUAL(50U, frontend.runtime_config().csi_target_pps);
  mqtt.emit_connection(true);
  direct.emit_client_count(1U);
  const auto caps = direct.emit_request(DirectRequest{"caps", "capabilities", "{}"});
  TEST_ASSERT_EQUAL(enabled, caps.find("\"presence\"") != std::string::npos);
  const auto mqtt_caps = espectre_topic(config, "capabilities");
  TEST_ASSERT_TRUE(has_mqtt_publish(mqtt_caps));
  TEST_ASSERT_FALSE(has_mqtt_publish_containing(mqtt_caps, "\"presence\""));

  auto &events = direct_http_service_mock::state.published_events;
  auto &publishes = mqtt_transport_mock::state.publishes;
  const auto topic = espectre_topic(config, "presence");
  backend.snapshot.presence = true;
  backend.snapshot.presence_score = 3.25f;
  backend.snapshot.presence_wave_valid = true;
  backend.snapshot.presence_wave = -0.5f;
  backend.snapshot.presence_wave_filtered_valid = true;
  backend.snapshot.presence_wave_filtered = -0.25f;
  backend.snapshot.presence_rates[0] = 15.0f;
  for (bool known : {true, true, false}) {
    events.clear();
    publishes.clear();
    backend.snapshot.presence_known = known;
    if (known) ++backend.snapshot.presence_sequence;
    backend.apply_snapshot_on_next_loop = true;
    frontend.loop();
    const auto live = std::find_if(events.begin(), events.end(), [](const auto &event) {
      return event.event_name == "presence";
    });
    TEST_ASSERT_FALSE(has_mqtt_publish(topic));
    TEST_ASSERT_FALSE(has_mqtt_publish(espectre_topic(config, "motion")));
    TEST_ASSERT_EQUAL(enabled, live != events.end());
    if (!enabled) continue;
    TEST_ASSERT_TRUE(live->replaceable_telemetry);
    const char *fields = known ? R"("state":"ON","score":3.25,"wave":-0.5,"rates":[15])"
                               : R"("state":null,"score":null,"wave":null,"rates":[])";
    TEST_ASSERT_TRUE(live->data_json.find(fields) != std::string::npos);
    if (known) {
      const auto sample = backend.snapshot.presence_wave_filtered < 0.0f
                              ? R"("wave_filtered":-0.25)" : R"("wave_filtered":0.25)";
      TEST_ASSERT_TRUE(live->data_json.find(sample) != std::string::npos);
      // A fresh sample can arrive between two decisions.
      backend.snapshot.presence_wave_filtered = -backend.snapshot.presence_wave_filtered;
    } else {
      TEST_ASSERT_TRUE(live->data_json.find("\"wave_filtered\"") == std::string::npos);
    }
    events.clear();
    publishes.clear();
    frontend.loop();
    TEST_ASSERT_FALSE(has_mqtt_publish(topic));
    TEST_ASSERT_TRUE(std::none_of(events.begin(), events.end(), [](const auto &event) {
      return event.event_name == "presence";
    }));
  }
}

void test_native_presence_is_available_only_to_direct_clients(void) {
  check_direct_presence_isolation(true);
}

void test_native_presence_is_absent_when_disabled(void) {
  check_direct_presence_isolation(false);
}

void test_native_requests_presence_without_event_clients(void) {
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(frontend.runtime_config().experimental_presence);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.live_telemetry_enabled);
}

void test_native_presence_warmup_follows_usable_csi_and_clears_during_raw_collection(void) {
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot = make_ready_snapshot();
  backend.snapshot.presence_enabled = true;
  backend.snapshot.presence_score_valid = false;
  backend.capabilities.supports_raw_csi = true;
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x112233445566ULL;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.chip = "esp32c5";
  info.network.ip_address = "192.168.1.23";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  enum class Expected { SILENT, WARMING, UNAVAILABLE };
  const auto check = [&](uint8_t seconds, Expected expected, bool occupied = false) {
    auto &events = direct_http_service_mock::state.published_events;
    events.clear();
    backend.snapshot.presence_warmup_s = seconds;
    backend.apply_snapshot_on_next_loop = true;
    frontend.loop();
    const auto live = std::find_if(events.begin(), events.end(), [](const auto &event) {
      return event.event_name == "presence";
    });
    TEST_ASSERT_EQUAL(expected != Expected::SILENT, live != events.end());
    if (expected == Expected::SILENT) return;
    TEST_ASSERT_TRUE(live->replaceable_telemetry);
    std::vector<JsonObjectField> fields;
    TEST_ASSERT_TRUE(parse_json_object_fields(live->data_json, &fields));
    const auto *state = find_json_object_field(fields, "state");
    if (occupied) {
      TEST_ASSERT_TRUE(state && state->type == JsonValueType::STRING && state->value == "ON");
    } else {
      TEST_ASSERT_TRUE(state && state->type == JsonValueType::NULL_VALUE);
    }
    const auto *score = find_json_object_field(fields, "score");
    TEST_ASSERT_TRUE(score && score->type == JsonValueType::NULL_VALUE);
    const auto *progress = find_json_object_field(fields, "warmup_s");
    TEST_ASSERT_EQUAL(expected == Expected::WARMING, progress != nullptr);
    if (progress) {
      TEST_ASSERT_TRUE(progress->type == JsonValueType::NUMBER);
      TEST_ASSERT_TRUE(progress->value == std::to_string(seconds));
    }
  };
  esp_timer_mock::reset(0, 0);
  check(30U, Expected::WARMING);
  ++backend.snapshot.presence_sequence;
  check(30U, Expected::SILENT);
  check(29U, Expected::WARMING);
  esp_timer_mock::advance(4999000);
  check(29U, Expected::SILENT);
  esp_timer_mock::advance(1000);
  check(29U, Expected::WARMING);
  // Early motion publishes immediately and does not interrupt the signal countdown.
  backend.snapshot.presence_known = backend.snapshot.presence = true;
  check(29U, Expected::WARMING, true);
  ++backend.snapshot.presence_sequence;
  check(29U, Expected::SILENT);
  check(28U, Expected::WARMING, true);
  backend.snapshot.presence_known = false;
  check(28U, Expected::WARMING);
  check(0U, Expected::UNAVAILABLE);
  backend.snapshot.presence_known = true;
  check(30U, Expected::WARMING, true);
  std::string message;
  TEST_ASSERT_TRUE(direct.emit_raw_session_request(&message));
  check(30U, Expected::UNAVAILABLE);
  backend.snapshot.presence = false;
  check(29U, Expected::SILENT);
  TEST_ASSERT_TRUE(direct.stop_raw_session(RawCsiStopReason::REQUESTED));
  esp_timer_mock::reset();
}

void test_native_frontend_serializes_telemetry_once_for_active_transports(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  SensingLoopBudget budget;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  frontend.set_loop_budget(budget);
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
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

  frontend.on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(2.5f, 1.25f));
  TEST_ASSERT_EQUAL(0, static_cast<int>(direct_http_service_mock::state.published_events.size()));
  frontend.loop();
  TEST_ASSERT_EQUAL(1, static_cast<int>(direct_http_service_mock::state.published_events.size()));
  const auto &event = direct_http_service_mock::state.published_events.front();
  TEST_ASSERT_EQUAL_STRING("motion", event.event_name.c_str());
  TEST_ASSERT_TRUE(event.replaceable_telemetry);
  TEST_ASSERT_TRUE(event.data_json.find("\"score\":2.5") != std::string::npos);
  const int mqtt_index = mqtt_publish_index("espectre/v1/devices/0000111122223333/motion");
  TEST_ASSERT_TRUE(mqtt_index >= 0);
  TEST_ASSERT_EQUAL_STRING(
      event.data_json.c_str(), mqtt_transport_mock::state.publishes[static_cast<size_t>(mqtt_index)].payload.c_str());

  // A busy evaluation may delay a replaceable sample once. Both transports
  // must still agree on the newest sample even if the next cycle is busy.
  esp_timer_mock::reset(100000, 0);
  mqtt_transport_mock::state.publishes.clear();
  direct_http_service_mock::state.published_events.clear();
  for (float movement : {3.0f, 4.5f}) {
    budget.begin(esp_timer_get_time());
    budget.activate();
    budget.note_motion();
    esp_timer_mock::advance(7000);
    frontend.on_live_telemetry(frontend_runtime_shim::live_telemetry_snapshot(movement, 1.25f));
    frontend.loop();
    if (movement == 3.0f) {
      TEST_ASSERT_EQUAL(1U, budget.delay_ms(esp_timer_get_time()));
      TEST_ASSERT_TRUE(direct_http_service_mock::state.published_events.empty());
      TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/motion"));
    }
  }
  TEST_ASSERT_EQUAL(1U, direct_http_service_mock::state.published_events.size());
  const auto &latest = direct_http_service_mock::state.published_events.front().data_json;
  TEST_ASSERT_TRUE(latest.find("\"score\":4.5") != std::string::npos);
  const int index = mqtt_publish_index("espectre/v1/devices/0000111122223333/motion");
  TEST_ASSERT_TRUE(index >= 0);
  TEST_ASSERT_EQUAL_STRING(latest.c_str(), mqtt_transport_mock::state.publishes[static_cast<size_t>(index)].payload.c_str());
  esp_timer_mock::reset();
}


void test_native_frontend_adaptive_threshold_publishes_sensing_without_extra_motion(void) {
  auto &backend = frontend_runtime_shim::state;
  backend.snapshot = make_ready_snapshot();
  backend.snapshot.threshold = 0.6f;
  MockMqttTransport mqtt;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, nullptr, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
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
  auto &publishes = mqtt_transport_mock::state.publishes;
  auto &events = direct_http_service_mock::state.published_events;

  // Lightweight can lower its threshold with or without a live sample in this loop.
  struct Sample {
    bool telemetry;
    float threshold;
    const char *legacy_token;
  };
  const Sample samples[] = {{false, 0.5f, "0.500000"}, {true, 0.4f, "0.400000"},
                            {false, 0.23701996f, nullptr}, {false, 4e-7f, nullptr}};
  backend.snapshot.calibration_id = 7U;
  backend.snapshot.calibration_reason = CalibrationReason::MANUAL;
  backend.snapshot.calibration_result = CalibrationResult::SUCCESS;
  for (const auto &sample : samples) {
    publishes.clear();
    events.clear();
    backend.snapshot.threshold = sample.threshold;
    backend.emit_threshold_on_next_loop = true;
    if (sample.telemetry) frontend.on_live_telemetry(backend.snapshot);
    frontend.loop();
    const auto sensing = direct.emit_request(DirectRequest{"", "sensing", "{}", "/espectre/v1/sensing", "GET"});
    const auto token = extract_json_number_token(sensing, "threshold");
    if (sample.legacy_token) TEST_ASSERT_EQUAL_STRING(sample.legacy_token, token.c_str());
    TEST_ASSERT_TRUE(std::strtof(token.c_str(), nullptr) == sample.threshold);
    TEST_ASSERT_TRUE(sensing.find(R"("calibration_id":7,)") != std::string::npos);
    TEST_ASSERT_TRUE(sensing.find(R"("calibration_reason":"manual")") != std::string::npos);
    TEST_ASSERT_TRUE(sensing.find(R"("calibration_result":"success")") != std::string::npos);
    for (const char *name : {"sensing", "motion"}) {
      const auto topic = espectre_topic(config, name);
      const auto matches = [&](const auto &publish) { return publish.topic == topic; };
      const auto event_matches = [&](const auto &event) { return event.event_name == name; };
      const bool config_event = std::string(name) == "sensing";
      const int expected = config_event || sample.telemetry ? 1 : 0;
      TEST_ASSERT_EQUAL(expected, std::count_if(publishes.begin(), publishes.end(), matches));
      TEST_ASSERT_EQUAL(expected, std::count_if(events.begin(), events.end(), event_matches));
      if (!expected) continue;
      const auto &publish = *std::find_if(publishes.begin(), publishes.end(), matches);
      const auto &event = *std::find_if(events.begin(), events.end(), event_matches);
      TEST_ASSERT_EQUAL(config_event, publish.retain);
      TEST_ASSERT_EQUAL_STRING(event.data_json.c_str(), publish.payload.c_str());
      if (config_event) TEST_ASSERT_EQUAL_STRING(sensing.c_str(), publish.payload.c_str());
    }
  }
}

int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_wifi_band_commands_share_the_radio_and_publish_only_confirmed_policies);
  RUN_TEST(test_band_reconnect_retries_latest_wifi_and_availability_before_discovery);
  RUN_TEST(test_native_frontend_mqtt_connect_enables_live_telemetry);
  RUN_TEST(test_native_frontend_retries_retained_state_before_discovery_on_reconnect);
  RUN_TEST(test_native_frontend_direct_reports_mqtt_connection_changes);
  RUN_TEST(test_native_frontend_direct_clear_mqtt_disconnects_and_reports_status);
  RUN_TEST(test_native_frontend_live_telemetry_publishes_mqtt_telemetry);
  RUN_TEST(test_native_frontend_mqtt_set_threshold_command_publishes_result);
  RUN_TEST(test_native_frontend_mqtt_rejects_protocol_metadata);
  RUN_TEST(test_native_frontend_mqtt_set_device_label_persists_and_republishes_info);
  RUN_TEST(test_native_frontend_mqtt_recalibrate_command_publishes_result);
  RUN_TEST(test_native_frontend_mqtt_detector_command_updates_runtime);
  RUN_TEST(test_native_frontend_mqtt_motion_hits_command_updates_runtime);
  RUN_TEST(test_native_frontend_mqtt_traffic_commands_update_runtime);
  RUN_TEST(test_native_frontend_mqtt_rejects_direct_local_commands_with_forbidden);
  RUN_TEST(test_native_frontend_mqtt_info_and_stats_commands_publish_protocol_payloads);
  RUN_TEST(test_native_presence_is_available_only_to_direct_clients);
  RUN_TEST(test_native_presence_is_absent_when_disabled);
  RUN_TEST(test_native_requests_presence_without_event_clients);
  RUN_TEST(test_native_presence_warmup_follows_usable_csi_and_clears_during_raw_collection);
  RUN_TEST(test_native_frontend_serializes_telemetry_once_for_active_transports);
  RUN_TEST(test_native_frontend_adaptive_threshold_publishes_sensing_without_extra_motion);
  return UNITY_END();
}
