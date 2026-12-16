/*
 * ESPectre - Home Assistant MQTT Frontend Tests
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "native_frontend_test_support.h"
#include "runtime/protocol_json.h"
#include <regex>

void test_wifi_band_discovery_requires_a_station_owner_and_uses_confirmed_protocol_state(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  config.topic_prefix = "custom";
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  frontend.set_provisioning_command_callback([](const std::string &, std::string *) { return true; });
  TEST_ASSERT_TRUE(frontend.setup());
  const char *entity = "homeassistant/select/native_0000abcdeffedcba_wifi_band_mode/config";
  mqtt.emit_connection(true);
  TEST_ASSERT_FALSE(has_mqtt_publish(entity));
  TEST_ASSERT_FALSE(has_mqtt_publish_containing(espectre_topic(config, "capabilities"), "set_wifi_band"));

  mqtt.emit_connection(false);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.band_control = true;
  wifi.band_policy = WifiBandPolicy::AUTO;
  frontend.set_wifi_provisioning_info(wifi);
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(has_mqtt_publish(entity));
  const auto &message = mqtt_transport_mock::state.publishes.at(mqtt_publish_index(entity));
  TEST_ASSERT_TRUE(message.retain);
  TEST_ASSERT_EQUAL_STRING("WiFi Band Mode", extract_json_string(message.payload, "name").c_str());
  TEST_ASSERT_EQUAL_STRING("config", extract_json_string(message.payload, "entity_category").c_str());
  TEST_ASSERT_EQUAL_STRING(espectre_topic(config, "wifi").c_str(), extract_json_string(message.payload, "state_topic").c_str());
  TEST_ASSERT_EQUAL_STRING(espectre_topic(config, "wifi").c_str(),
                           extract_json_string(message.payload, "json_attributes_topic").c_str());
  TEST_ASSERT_EQUAL_STRING(espectre_topic(config, "commands/request").c_str(),
                           extract_json_string(message.payload, "command_topic").c_str());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, R"("options":["Auto","2.4 GHz","5 GHz"])"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, R"("retain":false)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, "value_json.band_policy"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, "set_wifi_band"));
}

void test_sdk_ha_discovery_leaves_protocol_controls_untouched_without_both_topics(void) {
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  for (bool supports_target : {false, true}) {
    EspectreDeviceInfo info;
    info.supports_traffic_target_mac = supports_target;
    auto settings = build_frontend_ha_mqtt_settings(config, info, "custom");
    TEST_ASSERT_FALSE(settings.supports_traffic_target_mac);
    const auto check_discovery = [&]() {
      const auto messages = build_frontend_ha_discovery_messages(settings, info, false, false, true);
      const auto published = [&](const char *topic) {
        return std::any_of(messages.begin(), messages.end(), [&](const auto &entry) { return entry.topic == topic; });
      };
      TEST_ASSERT_TRUE(published("homeassistant/select/custom_0000111122223333_csi_traffic_source/config"));
      TEST_ASSERT_FALSE(published("homeassistant/switch/custom_0000111122223333_sensing/config"));
      TEST_ASSERT_FALSE(published("homeassistant/text/custom_0000111122223333_traffic_generator_target_mac/config"));
    };
    check_discovery();
    settings.command_request_topic = espectre_topic(config, "commands/request");
    check_discovery();
    settings.command_request_topic.clear();
    settings.sensing_state_topic = espectre_topic(config, "sensing");
    check_discovery();
  }
}

void test_native_frontend_mqtt_connect_publishes_ha_discovery_and_subscribes_birth_topics(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = false;
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  config.device_label = "Kitchen Sensor";
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  RuntimeConfig runtime_config;
  frontend.set_runtime_config(runtime_config);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(has_mqtt_publish("homeassistant/text/native_0000111122223333_traffic_generator_target_mac/config", ""));

  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic == "homeassistant/status";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/threshold/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/motion_on_hits/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/motion_off_hits/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/calibrate/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/detector/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/traffic_generator_mode/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.subscriptions.begin(),
                               mqtt_transport_mock::state.subscriptions.end(),
                               [](const mqtt_transport_mock::Subscription &subscription) {
                                 return subscription.topic ==
                                        "espectre/v1/devices/0000111122223333/ha/diagnostics/set";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/binary_sensor/native_0000111122223333_motion_detected/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Motion Detected\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/sensor/native_0000111122223333_movement_score/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Movement Score\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/sensor/native_0000111122223333_traffic_tx_rate/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Traffic TX Rate\"") != std::string::npos &&
                                        publish.payload.find("\"entity_category\":\"diagnostic\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/button/native_0000111122223333_refresh_diagnostics/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Refresh Diagnostics\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/number/native_0000111122223333_threshold/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Threshold\"") != std::string::npos &&
                                        publish.payload.find("\"command_topic\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/number/native_0000111122223333_motion_on_hits/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Motion On Hits\"") != std::string::npos &&
                                        publish.payload.find("\"max\":" + std::to_string(RUNTIME_MOTION_HITS_MAX) + ",") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/number/native_0000111122223333_motion_off_hits/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Motion Off Hits\"") != std::string::npos &&
                                        publish.payload.find("\"max\":" + std::to_string(RUNTIME_MOTION_HITS_MAX) + ",") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/button/native_0000111122223333_recalibrate/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Recalibrate\"") != std::string::npos &&
                                        publish.payload.find("\"command_topic\"") != std::string::npos &&
                                        publish.payload.find("\"payload_press\":\"ON\"") != std::string::npos &&
                                        publish.payload.find("\"entity_category\":\"config\"") != std::string::npos &&
                                        publish.payload.find("\"state_topic\"") == std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/binary_sensor/native_0000111122223333_calibration_active/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Calibration Active\"") != std::string::npos &&
                                        publish.payload.find("\"state_topic\"") != std::string::npos &&
                                        publish.payload.find("\"entity_category\":\"diagnostic\"") !=
                                            std::string::npos &&
                                        publish.payload.find("\"command_topic\"") == std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/select/native_0000111122223333_detection_profile/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"Detection Profile\"") !=
                                            std::string::npos &&
                                        publish.payload.find("\"entity_category\":\"config\"") !=
                                            std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/select/native_0000111122223333_csi_traffic_source/config" &&
                                        publish.retain &&
                                        publish.payload.find("\"name\":\"CSI Traffic Source\"") !=
                                            std::string::npos &&
                                        publish.payload.find(
                                            std::string("\"options\":[\"") +
                                            RUNTIME_TRAFFIC_GENERATOR_MODE_PING_NAME + "\",\"" +
                                            RUNTIME_TRAFFIC_GENERATOR_MODE_DNS_NAME + "\",\"" +
                                            RUNTIME_TRAFFIC_GENERATOR_MODE_DNS_TCP_NAME + "\",\"" +
                                            RUNTIME_TRAFFIC_GENERATOR_MODE_WIFI_RAW_NAME + "\",\"" +
                                            RUNTIME_TRAFFIC_GENERATOR_MODE_EXTERNAL_NAME + "\"]") !=
                                            std::string::npos;
                               }));
  const int traffic_generator_discovery = mqtt_publish_index(
      "homeassistant/select/native_0000111122223333_csi_traffic_source/config");
  const int recalibrate_discovery =
      mqtt_publish_index("homeassistant/button/native_0000111122223333_recalibrate/config");
  const int calibration_active_discovery =
      mqtt_publish_index("homeassistant/binary_sensor/native_0000111122223333_calibration_active/config");
  TEST_ASSERT_TRUE(traffic_generator_discovery >= 0);
  TEST_ASSERT_TRUE(traffic_generator_discovery < recalibrate_discovery);
  TEST_ASSERT_TRUE(recalibrate_discovery < calibration_active_discovery);
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/binary_sensor/native_0000111122223333_motion_detected/config" &&
                                        publish.payload.find(
                                            "\"availability_topic\":\"espectre/v1/devices/0000111122223333/health\"") !=
                                            std::string::npos &&
                                        publish.payload.find("\"availability_template\"") != std::string::npos;
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/motion/state" &&
                                        publish.payload == "ON";
                               }));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion_on_hits/state", "4"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion_off_hits/state", "3"));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/movement/state" &&
                                        publish.payload == "2.7500";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/threshold/state" &&
                                        publish.payload == "1.5000";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/calibrate/state" &&
                                        publish.payload == "OFF";
                               }));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/traffic_generator_mode/state", "ping"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/traffic_tx_rate/state"));

  mqtt_transport_mock::state.publishes.clear();
  frontend.shutdown();
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic == "espectre/v1/devices/0000111122223333/health" &&
                                        publish.payload.find("\"online\":false") != std::string::npos && publish.retain;
                               }));
}

void test_native_frontend_ha_birth_message_republishes_discovery_and_state(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  RuntimeConfig runtime_config;
  frontend.set_runtime_config(runtime_config);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_message("homeassistant/status", "online");

  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/binary_sensor/native_0000111122223333_motion_detected/config" &&
                                        publish.retain;
                               }));
  TEST_ASSERT_TRUE(has_mqtt_publish(
      "homeassistant/button/native_0000111122223333_recalibrate/config"));
  TEST_ASSERT_TRUE(has_mqtt_publish(
      "homeassistant/binary_sensor/native_0000111122223333_calibration_active/config"));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/movement/state";
                               }));
  TEST_ASSERT_TRUE(std::none_of(mqtt_transport_mock::state.publishes.begin(),
                                mqtt_transport_mock::state.publishes.end(),
                                [](const mqtt_transport_mock::Publish &publish) {
                                  return publish.topic.find("/ha/intensity/state") != std::string::npos;
                                }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "homeassistant/sensor/native_0000111122223333_traffic_tx_rate/config" &&
                                        publish.retain;
                               }));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/traffic_tx_rate/state"));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/threshold/state";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic ==
                                            "espectre/v1/devices/0000111122223333/ha/calibrate/state";
                               }));
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic == "espectre/v1/devices/0000111122223333/health" &&
                                        publish.payload.find("\"online\":true") != std::string::npos && publish.retain;
                               }));
}

void test_native_frontend_retries_the_complete_ha_snapshot_after_queue_backpressure(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_runtime_config(RuntimeConfig{});
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();
  mqtt_transport_mock::state.diagnostics.queue_capacity = 16U;
  mqtt_transport_mock::state.diagnostics.queued_publishes = 0U;

  mqtt.emit_connection(true);
  TEST_ASSERT_EQUAL(16U, mqtt_transport_mock::state.publishes.size());
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion/state"));

  frontend.loop();
  TEST_ASSERT_EQUAL(16U, mqtt_transport_mock::state.publishes.size());

  mqtt_transport_mock::state.diagnostics.queued_publishes = 0U;
  frontend.loop();
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.size() > 16U);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion/state"));

  mqtt_transport_mock::state.diagnostics.queued_publishes = 0U;
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion/state", "ON"));
  TEST_ASSERT_TRUE(has_mqtt_publish(
      "homeassistant/sensor/native_0000111122223333_csi_temporal_occupancy/config"));
  TEST_ASSERT_TRUE(has_mqtt_publish(
      "homeassistant/binary_sensor/native_0000111122223333_calibration_active/config"));
}

void test_native_frontend_defers_initial_ha_state_until_sensing_is_ready(void) {
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000111122223333ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt);
  frontend.set_runtime_config(RuntimeConfig{});
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_FALSE(frontend.snapshot().ready_to_publish);
  mqtt.emit_connection(true);
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000111122223333/ha/motion_on_hits/state"));

  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "ha/motion/state"), "None"));
  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "ha/movement/state"), "None"));

  // The controller refreshes its cached snapshot from the backend each loop and
  // emits readiness from that poll, so the test must make the backend ready.
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  frontend.loop();
  for (const char *suffix : {"motion", "movement", "threshold", "motion_on_hits", "motion_off_hits",
                             "calibrate", "detector", "traffic_generator_mode"}) {
    TEST_ASSERT_TRUE(has_mqtt_publish(std::string("espectre/v1/devices/0000111122223333/ha/") + suffix + "/state"));
  }
  mqtt_transport_mock::state.publishes.clear();
  frontend.loop();
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());
}

void test_native_frontend_ha_sensing_switch_invalidates_and_restores_motion(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = false;
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x112233445566ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);

  const std::string entity = "homeassistant/switch/native_0000112233445566_sensing/config";
  const std::string sensing = espectre_topic(config, "sensing");
  const std::string motion = espectre_topic(config, "ha/motion/state");
  const std::string movement = espectre_topic(config, "ha/movement/state");
  TEST_ASSERT_TRUE(has_mqtt_publish(entity));
  const auto &discovery = mqtt_transport_mock::state.publishes.at(mqtt_publish_index(entity));
  TEST_ASSERT_TRUE(discovery.retain);
  TEST_ASSERT_EQUAL_STRING("Sensing", extract_json_string(discovery.payload, "name").c_str());
  TEST_ASSERT_EQUAL_STRING(sensing.c_str(), extract_json_string(discovery.payload, "state_topic").c_str());
  TEST_ASSERT_EQUAL_STRING(espectre_topic(config, "commands/request").c_str(),
                           extract_json_string(discovery.payload, "command_topic").c_str());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, "value_json.enabled"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, "'command': 'update_sensing', 'enabled': value == 'ON'"));
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "ON"));

  mqtt_transport_mock::state.publishes.clear();
  frontend.on_motion_state_changed(frontend.snapshot());
  frontend.on_live_telemetry(frontend.snapshot());
  mqtt.emit_command(R"({"command_id":"stop","command":"update_sensing","enabled":false})");
  TEST_ASSERT_FALSE(frontend.runtime_.services_armed());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(sensing, R"("enabled":false)"));
  frontend_runtime_shim::state.snapshot.ready_to_publish = false;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "None"));
  TEST_ASSERT_TRUE(has_mqtt_publish(movement, "None"));
  TEST_ASSERT_FALSE(has_mqtt_publish(motion, "ON"));
  TEST_ASSERT_FALSE(has_mqtt_publish(movement, "2.7500"));

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_message("homeassistant/status", "online");
  TEST_ASSERT_TRUE(has_mqtt_publish(entity));
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "None"));
  TEST_ASSERT_TRUE(has_mqtt_publish(movement, "None"));

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command(R"({"command_id":"start","command":"update_sensing","enabled":true})");
  TEST_ASSERT_TRUE(frontend.runtime_.services_armed());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(sensing, R"("enabled":true)"));
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish(motion));
  TEST_ASSERT_FALSE(has_mqtt_publish(movement));
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.snapshot.motion_state = MotionState::IDLE;
  frontend_runtime_shim::state.snapshot.movement_metric = 0.125f;
  frontend_runtime_shim::state.emit_threshold_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "OFF"));
  TEST_ASSERT_TRUE(has_mqtt_publish(movement, "0.1250"));
}

void test_native_frontend_restores_ha_idle_while_live_telemetry_keeps_the_queue_busy(void) {
  auto &runtime = frontend_runtime_shim::state;
  runtime.snapshot = make_ready_snapshot();
  runtime.snapshot.motion_state = MotionState::IDLE;
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x112233445566ULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  const std::string motion = espectre_topic(config, "ha/motion/state");
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "OFF"));

  runtime.snapshot.ready_to_publish = false;
  runtime.apply_snapshot_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "None"));

  // Sensing returns without a motion edge, initially against a full queue.
  mqtt_transport_mock::state.publishes.clear();
  auto &queue = mqtt_transport_mock::state.diagnostics;
  queue.queue_capacity = 16U;
  queue.queued_publishes = queue.queue_capacity;
  runtime.snapshot.ready_to_publish = true;
  runtime.apply_snapshot_on_next_loop = true;
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish(motion));

  // Retry retained health first. With seven publishes still queued, a full
  // snapshot would leave no room for incoming command results.
  queue.queued_publishes = 10U;
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "health")));
  queue.queued_publishes = 7U;
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish(motion));

  // With telemetry every loop, a publish remains queued even after draining one.
  queue.queued_publishes = 1U;
  frontend.on_live_telemetry(runtime.snapshot);
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "motion")));
  TEST_ASSERT_TRUE(has_mqtt_publish(motion, "OFF"));
  TEST_ASSERT_TRUE(has_mqtt_publish(espectre_topic(config, "ha/threshold/state")));
  TEST_ASSERT_TRUE(queue.queued_publishes + 4U <= queue.queue_capacity);
}

void test_native_frontend_ha_entities_follow_esphome_cadences(void) {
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
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.live_telemetry_enabled);

  mqtt_transport_mock::state.publishes.clear();
  RuntimeSnapshot snapshot = make_ready_snapshot();
  frontend.on_live_telemetry(snapshot);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/movement/state", "2.7500"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/detector/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/intensity/state"));

  mqtt_transport_mock::state.publishes.clear();
  frontend.on_periodic_update(snapshot, 10);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/movement/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/intensity/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/detector/state"));

  mqtt_transport_mock::state.publishes.clear();
  frontend.on_motion_state_changed(snapshot);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state", "ON"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/movement/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/intensity/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state"));

  mqtt_transport_mock::state.publishes.clear();
  snapshot.threshold = 0.45f;
  frontend_runtime_shim::state.last_listener->on_threshold_changed(snapshot);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state", "0.4500"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/intensity/state"));
}

void test_native_frontend_ha_threshold_command_updates_runtime(void) {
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

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/threshold/set", "0.45");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_threshold_calls);
  TEST_ASSERT_EQUAL_FLOAT(0.45f, frontend_runtime_shim::state.last_threshold);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state", "0.4500"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"threshold\":0.450000"));
}

void test_native_frontend_ha_motion_hits_commands_update_runtime(void) {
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

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_on_hits/set", "21");
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/set", "0");
  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/sensing"));

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_on_hits/set", "6");
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/set", "4");

  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(6U, frontend_runtime_shim::state.last_motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(4U, frontend_runtime_shim::state.last_motion_off_hits);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion_on_hits/state", "6"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/state", "4"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"motion_on_hits\":6"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"motion_off_hits\":4"));
}

void test_native_frontend_ha_discovery_and_commands_use_extended_motion_hits_limit(void) {
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt);
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  RuntimeConfig runtime_config;
  runtime_config.motion_hits_max = RUNTIME_MOTION_HITS_EXTENDED_MAX;
  frontend.set_runtime_config(runtime_config);
  TEST_ASSERT_TRUE(frontend.setup());
  // Staging a lower limit for the next setup must not affect live controls or state.
  frontend.runtime_.config().motion_hits_max = RUNTIME_MOTION_HITS_MAX;
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/capabilities",
                                               R"("motion_hits":{"min":1,"max":255})"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("homeassistant/number/native_0000abcdeffedcba_motion_on_hits/config",
                                               R"("max":255,)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("homeassistant/number/native_0000abcdeffedcba_motion_off_hits/config",
                                               R"("max":255,)"));

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_on_hits/set", "255");
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/set", "21");
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/set", "257");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_motion_hits_calls);
  TEST_ASSERT_EQUAL_UINT8(255U, frontend_runtime_shim::state.last_motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(21U, frontend_runtime_shim::state.last_motion_off_hits);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion_on_hits/state", "255"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion_off_hits/state", "21"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("motion_on_hits":255,"motion_off_hits":21)"));
}

void test_native_frontend_ha_calibrate_command_triggers_runtime(void) {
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

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/set", "ON");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.trigger_recalibration_calls);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state", "ON"));

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/set", "OFF");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.trigger_recalibration_calls);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state", "ON"));

  mqtt_transport_mock::state.publishes.clear();
  RuntimeSnapshot snapshot = make_ready_snapshot();
  snapshot.calibrating = true;
  snapshot.calibration_id = 42U;
  snapshot.calibration_reason = espectre::CalibrationReason::MANUAL;
  snapshot.calibration_result = espectre::CalibrationResult::RUNNING;
  frontend_runtime_shim::state.last_listener->on_calibration_started(snapshot);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state", "ON"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"calibrating\":true"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_id":42)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_reason":"manual")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_result":"running")"));

  mqtt_transport_mock::state.publishes.clear();
  snapshot.calibrating = false;
  snapshot.calibration_result = espectre::CalibrationResult::SUCCESS;
  snapshot.threshold = 0.42f;
  frontend_runtime_shim::state.calibrating = false;
  frontend_runtime_shim::state.last_listener->on_calibration_finished(snapshot, true);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state", "OFF"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/threshold/state", "0.4200"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"calibrating\":false"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_id":42)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_reason":"manual")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               R"("calibration_result":"success")"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"threshold\":0.420000"));
}

void test_native_frontend_ha_calibrate_command_respects_manual_recalibration_capability(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_manual_recalibration = false;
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

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/set", "ON");

  TEST_ASSERT_EQUAL(0, frontend_runtime_shim::state.trigger_recalibration_calls);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/calibrate/state", "OFF"));
}

void test_native_frontend_ha_traffic_control_commands_update_runtime(void) {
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

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/set", "external");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/state", "external"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"traffic_generator_mode\":\"external\""));

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/set", "dns_tcp");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_traffic_generator_mode == TrafficGeneratorMode::DNS_TCP);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/state", "dns_tcp"));

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/set", "pacing");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_traffic_generator_mode_calls);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/traffic_generator_mode/state", "pacing"));
}

void test_native_frontend_ha_csi_sample_spacing_select_follows_runtime(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_csi_sample_spacing = true;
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
  const std::string options = std::string("\"options\":[\"") + RUNTIME_CSI_SAMPLE_SPACING_HALF_SLOT_NAME +
                              "\",\"" + RUNTIME_CSI_SAMPLE_SPACING_DISTINCT_NAME + "\"]";
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(
      "homeassistant/select/native_0000abcdeffedcba_csi_packet_spacing/config", options.c_str()));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/state",
                                    RUNTIME_CSI_SAMPLE_SPACING_HALF_SLOT_NAME));
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/set", "distinct");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_csi_sample_spacing_calls);
  TEST_ASSERT_TRUE(frontend.runtime_.config().csi_sample_spacing == TemporalCsiSpacing::DISTINCT);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/state", "distinct"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"csi_sample_spacing\":\"distinct\""));

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/set", "quarter_slot");
  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_csi_sample_spacing_calls);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/state"));

  // A protocol command also reaches the select.
  mqtt.emit_command(
      "{\"command_id\":\"spacing\",\"command\":\"update_sensing\",\"csi_sample_spacing\":\"half_slot\"}");
  TEST_ASSERT_EQUAL(2, frontend_runtime_shim::state.set_csi_sample_spacing_calls);
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_sample_spacing/state", "half_slot"));
}

void test_native_frontend_ha_raw_destination_uses_protocol_topics(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  config.topic_prefix = "custom";
  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  const char *entity = "homeassistant/text/native_0000abcdeffedcba_traffic_generator_target_mac/config";
  const std::string sensing = espectre_topic(config, "sensing");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, espectre_topic(config, "commands/request").c_str()));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, sensing.c_str()));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, "value_json.traffic_generator_target_mac"));
  const auto &discovery = mqtt_transport_mock::state.publishes.at(mqtt_publish_index(entity));
  TEST_ASSERT_TRUE(discovery.retain);
  TEST_ASSERT_EQUAL_STRING("CSI Traffic Target MAC", extract_json_string(discovery.payload, "name").c_str());
  TEST_ASSERT_EQUAL_STRING("native_0000abcdeffedcba_traffic_generator_target_mac",
                           extract_json_string(discovery.payload, "unique_id").c_str());
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, R"("min":4)"));
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(entity, R"("max":17)"));
  const std::regex pattern(extract_json_string(discovery.payload, "pattern"));
  for (const char *candidate : {"auto", "02:00:00:00:00:ab", "AC:DE:48:00:00:01", "00:00:00:00:00:01"}) {
    TEST_ASSERT_TRUE_MESSAGE(std::regex_match(candidate, pattern), candidate);
  }
  for (const char *candidate : {"AUTO", "02:00:00:00:00", "02-00-00-00-00-ab", "02:gg:00:00:00:10"}) {
    TEST_ASSERT_FALSE_MESSAGE(std::regex_match(candidate, pattern), candidate);
  }
  mqtt.emit_command(R"({"command_id":"ha-test","command":"update_sensing","traffic_generator_target_mac":"02:00:00:00:00:AB"})");
  TEST_ASSERT_TRUE(has_mqtt_publish_containing(sensing, R"("traffic_generator_target_mac":"02:00:00:00:00:ab")"));
  for (const char *invalid : {"00:00:00:00:00:00", "01:00:5e:00:00:01", "FF:FF:FF:FF:FF:FF"}) {
    mqtt_transport_mock::state.publishes.clear();
    mqtt.emit_command(std::string(R"({"command_id":"invalid","command":"update_sensing","traffic_generator_target_mac":")")
                      + invalid + R"("})");
    TEST_ASSERT_TRUE(has_mqtt_publish_containing(espectre_topic(config, "commands/result"), R"("accepted":false)"));
    TEST_ASSERT_EQUAL_STRING("02:00:00:00:00:ab", frontend.runtime_.config().traffic_generator_target_mac.c_str());
  }
  mqtt.emit_command(R"({"command_id":"ha-auto","command":"update_sensing","traffic_generator_target_mac":"auto"})");
  TEST_ASSERT_EQUAL_STRING("auto", frontend.runtime_.config().traffic_generator_target_mac.c_str());
}

void test_native_frontend_ha_ht_vht_removes_retained_raw_destination(void) {
  frontend_runtime_shim::state.capabilities.supports_traffic_control = true;
  frontend_runtime_shim::state.capabilities.supports_traffic_target_mac = true;
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt);
  EspectreDeviceConfig device;
  device.device_id = 0x0000abcdeffedcbaULL;
  device.mqtt_scheme = "mqtt";
  device.mqtt_host = "localhost";
  device.mqtt_port = 1883U;
  frontend.set_device_config(device);
  RuntimeConfig config;
  config.csi_capture_policy = CsiCapturePolicy::HT_VHT;
  frontend.set_runtime_config(config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  const char *target = "homeassistant/text/native_0000abcdeffedcba_traffic_generator_target_mac/config";
  TEST_ASSERT_TRUE(has_mqtt_publish(target, ""));
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.at(mqtt_publish_index(target)).retain);
  const char *source = "homeassistant/select/native_0000abcdeffedcba_csi_traffic_source/config";
  TEST_ASSERT_TRUE(has_mqtt_publish(source));
  TEST_ASSERT_FALSE(has_mqtt_publish_containing(source, "wifi_raw"));
}

void test_native_frontend_ha_detector_command_updates_canonical_config(void) {
  frontend_runtime_shim::state.snapshot = make_ready_snapshot();
  MockMqttTransport mqtt;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  RuntimeConfig runtime_config;
  runtime_config.runtime_detector_selection_enabled = true;

  NativeFrontend frontend(&mqtt);
  frontend.set_device_config(config);
  frontend.set_runtime_config(runtime_config);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt.emit_connection(true);
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/detector/set", "high_accuracy");

  TEST_ASSERT_EQUAL(1, frontend_runtime_shim::state.set_detector_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.last_detector == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_TRUE(has_mqtt_publish_containing("espectre/v1/devices/0000abcdeffedcba/sensing",
                                               "\"detector\":\"high_accuracy\""));
}

void test_native_frontend_ha_diagnostics_button_publishes_cached_sample(void) {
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
  RuntimeDiagnosticsSample &sample = frontend_runtime_shim::state.diagnostics_sample;
  sample.generator_pps = 0.0f;
  sample.traffic_rx_pps = 120.0f;
  sample.traffic_tx_pps = 100.0f;
  sample.csi_callback_pps = 96.0f;
  sample.csi_accepted_pps = 90.0f;
  sample.csi_admitted_pps = 84.0f;
  sample.csi_filtered_pps = 6.0f;
  sample.csi_missing_slots_pps = 10.0f;
  sample.csi_excess_pps = 6.0f;
  sample.csi_stale_pps = 0.0f;
  sample.csi_out_of_order_pps = 0.0f;
  sample.csi_occupancy_ratio = 0.84f;
  sample.wifi_channel = 10U;
  sample.wifi_rssi_dbm = -55;
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_message("espectre/v1/devices/0000abcdeffedcba/ha/diagnostics/set", "PRESS");

  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/traffic_tx_rate/state", "100.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/generator_rate/state", "0.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/traffic_rx_rate/state", "120.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_callback_rate/state", "96.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_accepted_rate/state", "90.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_admitted_rate/state", "84.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_filtered_rate/state", "6.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_missing_rate/state", "10.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_excess_rate/state", "6.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_stale_rate/state", "0.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_out_of_order_rate/state", "0.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/csi_occupancy/state", "84.0"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/wifi_channel/state", "10"));
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/wifi_rssi/state", "-55"));
}

void test_native_frontend_motion_edge_publishes_ready_ha_motion(void) {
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
  snapshot.ready_to_publish = false;
  frontend.on_motion_state_changed(snapshot);
  frontend.loop();
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));

  snapshot.ready_to_publish = true;
  frontend.on_motion_state_changed(snapshot);
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state"));
  frontend.loop();
  TEST_ASSERT_TRUE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/ha/motion/state", "ON"));
  TEST_ASSERT_FALSE(has_mqtt_publish("espectre/v1/devices/0000abcdeffedcba/motion"));
}


int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_wifi_band_discovery_requires_a_station_owner_and_uses_confirmed_protocol_state);
  RUN_TEST(test_sdk_ha_discovery_leaves_protocol_controls_untouched_without_both_topics);
  RUN_TEST(test_native_frontend_mqtt_connect_publishes_ha_discovery_and_subscribes_birth_topics);
  RUN_TEST(test_native_frontend_ha_birth_message_republishes_discovery_and_state);
  RUN_TEST(test_native_frontend_retries_the_complete_ha_snapshot_after_queue_backpressure);
  RUN_TEST(test_native_frontend_defers_initial_ha_state_until_sensing_is_ready);
  RUN_TEST(test_native_frontend_ha_sensing_switch_invalidates_and_restores_motion);
  RUN_TEST(test_native_frontend_restores_ha_idle_while_live_telemetry_keeps_the_queue_busy);
  RUN_TEST(test_native_frontend_ha_entities_follow_esphome_cadences);
  RUN_TEST(test_native_frontend_ha_threshold_command_updates_runtime);
  RUN_TEST(test_native_frontend_ha_motion_hits_commands_update_runtime);
  RUN_TEST(test_native_frontend_ha_discovery_and_commands_use_extended_motion_hits_limit);
  RUN_TEST(test_native_frontend_ha_calibrate_command_triggers_runtime);
  RUN_TEST(test_native_frontend_ha_calibrate_command_respects_manual_recalibration_capability);
  RUN_TEST(test_native_frontend_ha_traffic_control_commands_update_runtime);
  RUN_TEST(test_native_frontend_ha_csi_sample_spacing_select_follows_runtime);
  RUN_TEST(test_native_frontend_ha_raw_destination_uses_protocol_topics);
  RUN_TEST(test_native_frontend_ha_ht_vht_removes_retained_raw_destination);
  RUN_TEST(test_native_frontend_ha_detector_command_updates_canonical_config);
  RUN_TEST(test_native_frontend_ha_diagnostics_button_publishes_cached_sample);
  RUN_TEST(test_native_frontend_motion_edge_publishes_ready_ha_motion);
  return UNITY_END();
}
