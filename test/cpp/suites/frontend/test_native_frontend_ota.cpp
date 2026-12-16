/*
 * ESPectre - Native Frontend OTA Tests
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "native_frontend_test_support.h"
#include "nvs.h"

void test_native_frontend_mqtt_connect_publishes_current_ota_state(void) {
  MockMqttTransport mqtt;
  MockOtaService ota;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt, &ota);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.firmware_version = "1.2.3";
  frontend.set_device_config(config);
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(),
                               [](const mqtt_transport_mock::Publish &publish) {
                                 return publish.topic == "espectre/v1/devices/0000abcdeffedcba/ota" &&
                                        publish.payload.find("\"state\":\"idle\"") != std::string::npos &&
                                        publish.payload.find("\"current_version\":\"1.2.3\"") != std::string::npos &&
                                        publish.retain;
                               }));
}

void test_native_frontend_mqtt_ota_commands_use_ota_service_and_publish_state(void) {
  MockMqttTransport mqtt;
  MockOtaService ota;
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;

  NativeFrontend frontend(&mqtt, &ota);
  EspectreDeviceInfo info;
  info.frontend = "native";
  info.firmware_version = "1.0.0";
  frontend.set_device_config(config);
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  mqtt.emit_command("{\"command_id\":\"cmd-ota-check\",\"command\":\"check_ota\"}");
  TEST_ASSERT_EQUAL(1, ota_service_mock::state.start_check_calls);
  TEST_ASSERT_EQUAL_STRING("1.0.0", ota_service_mock::state.last_current_version.c_str());
  TEST_ASSERT_TRUE(ota_service_mock::state.last_channel.empty());
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/commands/result",
                           mqtt_transport_mock::state.publishes.back().topic.c_str());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command("{\"command_id\":\"cmd-ota-check-preview\",\"command\":\"check_ota\",\"channel\":\"preview\"}");
  TEST_ASSERT_EQUAL(2, ota_service_mock::state.start_check_calls);
  TEST_ASSERT_EQUAL_STRING("preview", ota_service_mock::state.last_channel.c_str());

  mqtt_transport_mock::state.publishes.clear();
  mqtt.emit_command("{\"command_id\":\"cmd-ota-start\",\"command\":\"start_ota\"}");
  TEST_ASSERT_EQUAL(1, ota_service_mock::state.start_update_calls);
  TEST_ASSERT_EQUAL_STRING("1.0.0", ota_service_mock::state.last_current_version.c_str());

  mqtt_transport_mock::state.publishes.clear();
  EspectreOtaStatus ota_status;
  ota_status.state = EspectreOtaState::UPDATE_AVAILABLE;
  ota_status.current_version = "1.0.0";
  ota_status.target_version = "1.1.0";
  ota_status.image_url = "https://fw.example/native.bin";
  ota.emit_status(ota_status);
  TEST_ASSERT_EQUAL(1, static_cast<int>(mqtt_transport_mock::state.publishes.size()));
  TEST_ASSERT_EQUAL_STRING("espectre/v1/devices/0000abcdeffedcba/ota",
                           mqtt_transport_mock::state.publishes[0].topic.c_str());
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes[0].payload.find("\"state\":\"update_available\"") !=
                   std::string::npos);
}

void test_native_frontend_ota_prepare_quiesces_transports_and_recovers_on_error(void) {
  MockMqttTransport mqtt;
  MockOtaService ota;
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "HomeNet";

  NativeFrontend frontend(&mqtt, &ota);
  frontend.set_device_config(config);
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(frontend.setup());
  mqtt_transport_mock::state.publishes.clear();

  ota.emit_prepare();

  TEST_ASSERT_TRUE(frontend.ota_frontend_quiesced_);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.shutdown_called);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);

  EspectreOtaStatus downloading;
  downloading.state = EspectreOtaState::DOWNLOADING;
  downloading.busy = true;
  ota.emit_status(downloading);
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());

  const int mqtt_setup_calls = mqtt_transport_mock::state.setup_calls;
  EspectreOtaStatus error;
  error.state = EspectreOtaState::ERROR;
  error.message = "download failed";
  ota.emit_status(error);

  TEST_ASSERT_FALSE(frontend.ota_frontend_quiesced_);
  TEST_ASSERT_EQUAL(mqtt_setup_calls + 1, mqtt_transport_mock::state.setup_calls);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_ota_error_restores_the_previous_sensing_state(void) {
  MockOtaService ota;
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, &ota, &direct);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());

  for (bool enabled : {false, true, false}) {
    const std::string response = direct.emit_request(
        DirectRequest{"sensing", "update_sensing", enabled ? "{\"enabled\":true}" : "{\"enabled\":false}"});
    TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
    TEST_ASSERT_EQUAL(enabled, frontend_runtime_shim::state.services_armed);
    ota.emit_prepare();
    ota.emit_prepare();
    TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
    TEST_ASSERT_FALSE(direct.running());

    EspectreOtaStatus error;
    error.state = EspectreOtaState::ERROR;
    ota.emit_status(error);
    TEST_ASSERT_TRUE(direct.running());
    TEST_ASSERT_EQUAL(enabled, frontend_runtime_shim::state.services_armed);
  }
}

void test_native_frontend_ota_error_preserves_sensing_requested_during_wifi_scan(void) {
  MockOtaService ota;
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, &ota, &direct);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  frontend.set_wifi_scan_callback([&](std::string *) {
    frontend.prepare_for_wifi_reconfigure();
    wifi.scan_pending = true;
    frontend.set_wifi_provisioning_info(wifi);
    return true;
  });
  TEST_ASSERT_TRUE(frontend.setup());
  const auto send = [&](const char *command, const char *args = "{}") {
    const auto response = direct.emit_request(DirectRequest{command, command, args});
    TEST_ASSERT_TRUE(response.find("\"accepted\":true") != std::string::npos);
  };
  const auto set_sensing = [&](bool enabled) {
    send("update_sensing", enabled ? R"({"enabled":true})" : R"({"enabled":false})");
  };
  EspectreOtaStatus error;
  error.state = EspectreOtaState::ERROR;
  for (bool ota_fails_first : {false, true}) {
    for (bool start_ota_first : {false, true}) {
      for (bool enabled : {true, false}) {
        set_sensing(!enabled);
        send("scan_wifi");
        if (start_ota_first) send("start_ota");
        set_sensing(enabled);
        if (!start_ota_first) send("start_ota");
        TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
        ota.emit_prepare();
        TEST_ASSERT_FALSE(direct.running());

        if (ota_fails_first) ota.emit_status(error);
        TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
        frontend.resume_after_wifi_reconfigure();
        wifi.scan_pending = false;
        frontend.set_wifi_provisioning_info(wifi);
        frontend.loop();
        TEST_ASSERT_EQUAL(ota_fails_first && enabled, frontend_runtime_shim::state.services_armed);
        if (!ota_fails_first) ota.emit_status(error);
        TEST_ASSERT_TRUE(direct.running());
        TEST_ASSERT_EQUAL(enabled, frontend_runtime_shim::state.services_armed);
      }
    }
  }
}

void test_native_frontend_ota_error_waits_for_wifi_reconfiguration_started_during_ota(void) {
  MockOtaService ota;
  NativeFrontend frontend(nullptr, &ota);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(frontend.setup());
  ota.emit_prepare();
  StandaloneWifiService station;
  WifiProvisioningService provisioning(&station);
  TEST_ASSERT_FALSE(frontend.begin_serial_provisioning(provisioning, "Lab", "", nullptr));
  TEST_ASSERT_FALSE(provisioning.apply_pending());
  frontend.prepare_for_wifi_reconfigure();
  EspectreOtaStatus error;
  error.state = EspectreOtaState::ERROR;
  ota.emit_status(error);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  frontend.resume_after_wifi_reconfigure();
  frontend.loop();
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
}

void test_native_frontend_direct_ota_returns_status_and_streams_updates(void) {
  MockOtaService ota;
  MockDirectHttpService direct;
  ota_service_mock::state.status.default_channel = "develop";

  NativeFrontend frontend(nullptr, &ota, &direct);
  EspectreDeviceConfig config;
  config.device_id = 0x0000abcdeffedcbaULL;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.firmware_version = "1.2.3";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  direct.emit_client_count(1U);

  const std::string status =
      direct.emit_request(DirectRequest{"ota-status", "ota", "{}"});
  TEST_ASSERT_TRUE(status.find("\"command_id\":\"ota-status\"") != std::string::npos);
  TEST_ASSERT_TRUE(status.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(status.find("\"current_version\":\"1.2.3\"") != std::string::npos);
  TEST_ASSERT_TRUE(status.find("\"default_channel\":\"develop\"") != std::string::npos);

  const std::string check = direct.emit_request(
      DirectRequest{"ota-check", "check_ota", "{\"channel\":\"preview\"}"});
  TEST_ASSERT_TRUE(check.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(1, ota_service_mock::state.start_check_calls);
  TEST_ASSERT_EQUAL_STRING("1.2.3", ota_service_mock::state.last_current_version.c_str());
  TEST_ASSERT_EQUAL_STRING("preview", ota_service_mock::state.last_channel.c_str());

  EspectreOtaStatus available;
  available.state = EspectreOtaState::UPDATE_AVAILABLE;
  available.current_version = "1.2.3";
  available.target_version = "1.3.0";
  available.update_available = true;
  ota.emit_status(available);
  TEST_ASSERT_EQUAL(1, static_cast<int>(direct_http_service_mock::state.published_events.size()));
  const direct_http_service_mock::PublishedEvent &event =
      direct_http_service_mock::state.published_events[0];
  TEST_ASSERT_EQUAL_STRING("ota", event.event_name.c_str());
  TEST_ASSERT_TRUE(event.data_json.find("\"state\":\"update_available\"") != std::string::npos);
  TEST_ASSERT_TRUE(event.data_json.find("\"target_version\":\"1.3.0\"") != std::string::npos);
  TEST_ASSERT_FALSE(event.replaceable_telemetry);

  const std::string update = direct.emit_request(
      DirectRequest{"ota-start", "start_ota", "{\"channel\":\"preview\"}"});
  TEST_ASSERT_TRUE(update.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_EQUAL(1, ota_service_mock::state.start_update_calls);
  TEST_ASSERT_EQUAL_STRING("preview", ota_service_mock::state.last_channel.c_str());
}


void test_native_frontend_ota_dispatch_preserves_decoded_channels_on_both_transports(void) {
  MockMqttTransport mqtt;
  MockOtaService ota;
  MockDirectHttpService direct;
  NativeFrontend frontend(&mqtt, &ota, &direct);
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  EspectreDeviceInfo info;
  info.firmware_version = "1.2.3";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());

  direct.emit_client_count(1U);
  mqtt.emit_connection(true);
  mqtt_transport_mock::state.publishes.clear();
  direct_http_service_mock::state.published_events.clear();
  EspectreOtaStatus preview;
  preview.default_channel = "release";
  preview.channel = "preview";
  ota.emit_status(preview);
  const auto status = direct.emit_request(DirectRequest{"ota-status", "ota", "{}"});
  TEST_ASSERT_TRUE(status.find("\"channel\":\"preview\"") != std::string::npos);
  TEST_ASSERT_EQUAL(1, mqtt_transport_mock::state.publishes.size());
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.published_events.size());
  const auto &publish = mqtt_transport_mock::state.publishes.front();
  const auto &event = direct_http_service_mock::state.published_events.front();
  TEST_ASSERT_TRUE(publish.retain);
  TEST_ASSERT_EQUAL_STRING("ota", event.event_name.c_str());
  TEST_ASSERT_TRUE(event.data_json.find("\"channel\":\"preview\"") != std::string::npos);
  TEST_ASSERT_TRUE(event.data_json.find("\"default_channel\":\"release\"") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING(event.data_json.c_str(), publish.payload.c_str());

  const struct {
    const char *parameters;
    const char *channel;
  } cases[] = {
      {R"({"channel":"preview"})", ESPECTRE_OTA_CHANNEL_PREVIEW},
      {R"({"channel":"develop"})", ESPECTRE_OTA_CHANNEL_DEVELOP},
      {R"({"channel":"release"})", ESPECTRE_OTA_CHANNEL_RELEASE},
      {R"({"chan\u006eel":"preview"})", ESPECTRE_OTA_CHANNEL_PREVIEW},
      {R"({"channel":"\u0070review"})", ESPECTRE_OTA_CHANNEL_PREVIEW},
      {"{}", ""},
  };
  for (const char *name : {"check_ota", "start_ota"}) {
    for (const auto &test : cases) {
      for (bool over_mqtt : {true, false}) {
        const int checks_before = ota_service_mock::state.start_check_calls;
        const int updates_before = ota_service_mock::state.start_update_calls;
        if (over_mqtt) {
          std::string payload = "{\"command_id\":\"channel\",\"command\":\"";
          payload += name;
          payload += '"';
          const std::string parameters = test.parameters;
          if (parameters != "{}") payload += ',' + parameters.substr(1U, parameters.size() - 2U);
          payload += '}';
          mqtt.emit_command(payload);
        } else {
          const std::string result = direct.emit_request(DirectRequest{"channel", name, test.parameters});
          TEST_ASSERT_TRUE(result.find("\"accepted\":true") != std::string::npos);
        }
        TEST_ASSERT_EQUAL(checks_before + (std::string(name) == "check_ota" ? 1 : 0),
                          ota_service_mock::state.start_check_calls);
        TEST_ASSERT_EQUAL(updates_before + (std::string(name) == "start_ota" ? 1 : 0),
                          ota_service_mock::state.start_update_calls);
        TEST_ASSERT_EQUAL_STRING(test.channel, ota_service_mock::state.last_channel.c_str());
        TEST_ASSERT_EQUAL_STRING("1.2.3", ota_service_mock::state.last_current_version.c_str());
      }
    }
  }
}

namespace {

struct LocalOta : MockOtaService {
  PrepareLocalCallback prepare;
  void set_prepare_local_callback(PrepareLocalCallback callback) override {
    prepare = std::move(callback);
    ota_service_mock::state.status.local_upload = true;
  }
  UploadResult upload_image(size_t length, const std::string &hash, const std::string &version,
                            const ImageReader &, std::string &) override {
    if (length != 2000U || hash != "digest" || version != "1.2.3") return UploadResult::ACCEPTED;
    return prepare() ? UploadResult::REJECTED : UploadResult::BUSY;
  }
};

}  // namespace

void test_native_local_ota_requires_a_direct_transport() {
  LocalOta ota;
  NativeFrontend frontend(nullptr, &ota, nullptr);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_FALSE(static_cast<bool>(ota.prepare));
  TEST_ASSERT_FALSE(ota.status().local_upload);
}

void test_native_local_ota_blocks_improv_before_staging_wifi_credentials() {
  nvs_mock_reset();
  StandaloneWifiService station;
  WifiProvisioningService provisioning(&station);
  LocalOta ota;
  MockDirectHttpService direct;
  NativeFrontend frontend(nullptr, &ota, &direct);
  EspectreDeviceInfo info;
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  TEST_ASSERT_TRUE(ota.prepare());

  std::string message;
  const auto provision = [&]() { return frontend.begin_serial_provisioning(provisioning, "Lab", "", &message); };
  TEST_ASSERT_FALSE(provision());
  TEST_ASSERT_FALSE(provisioning.apply_pending());
  StoredWifiConfig candidate;
  bool pending = true;
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&candidate, &pending));
  TEST_ASSERT_FALSE(pending);

  EspectreOtaStatus failed;
  failed.state = EspectreOtaState::ERROR;
  ota.emit_status(failed);
  TEST_ASSERT_TRUE(provision());
  TEST_ASSERT_TRUE(provisioning.apply_pending());
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&candidate, &pending));
  TEST_ASSERT_TRUE(pending);
  TEST_ASSERT_EQUAL_STRING("Lab", candidate.ssid.c_str());
  nvs_mock_reset();
}

void test_native_local_ota_keeps_http_alive_and_rearms_after_failure() {
  LocalOta ota;
  MockDirectHttpService direct;
  MockMqttTransport mqtt;
  NativeFrontend frontend(&mqtt, &ota, &direct);
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "localhost";
  config.mqtt_port = 1883U;
  frontend.set_device_config(config);
  NativeFrontend::WifiProvisioningInfo wifi;
  wifi.ssid = "Lab";
  frontend.set_wifi_provisioning_info(wifi);
  EspectreDeviceInfo info;
  info.firmware_version = "1.2.3";
  info.network.ip_address = "192.168.1.42";
  frontend.set_device_info(info);
  TEST_ASSERT_TRUE(frontend.setup());
  frontend.set_provisioning_command_callback([](const std::string &, std::string *) { return true; });
  const auto &cfg = direct_http_service_mock::state.last_config;
  TEST_ASSERT_EQUAL_STRING("/espectre/v1/ota/image", cfg.upload_path.c_str());
  TEST_ASSERT_TRUE(static_cast<bool>(cfg.upload_handler));
  const auto status = direct.emit_request(DirectRequest{"ota-status", "ota", "{}"});
  TEST_ASSERT_TRUE(status.find("\"local_upload\":true") != std::string::npos);
  mqtt.emit_connection(true);
  TEST_ASSERT_TRUE(std::any_of(mqtt_transport_mock::state.publishes.begin(),
                               mqtt_transport_mock::state.publishes.end(), [](const auto &publish) {
    return publish.payload.find("\"local_upload\":true") != std::string::npos && publish.retain;
  }));
  auto enabled = direct.emit_request(DirectRequest{"sensing", "update_sensing", "{\"enabled\":true}"});
  TEST_ASSERT_TRUE(enabled.find("\"accepted\":true") != std::string::npos);
  using Result = DirectHttpServiceConfig::UploadResult;
  std::string error;
  auto upload = [&]() { return cfg.upload_handler(2000U, "digest", {}, error); };
  const auto change_wifi = [&]() {
    return direct.emit_deferred_request(77U, DirectRequest{"wifi-unpin", "clear_wifi_bssid", "{}"});
  };
  // After HTTPD has dequeued the ACK but before its completion callback,
  // no scan or apply is visible yet. The reservation must still block OTA.
  auto pending = change_wifi();
  TEST_ASSERT_TRUE(static_cast<bool>(pending.response_sent_callback));
  TEST_ASSERT_TRUE(upload() == Result::BUSY);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  pending.response_sent_callback(false);
  wifi.scan_pending = true;
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(upload() == Result::BUSY);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  wifi.scan_pending = false;
  wifi.band_control = true;
  wifi.band_change_result = "pending";
  frontend.set_wifi_provisioning_info(wifi);
  TEST_ASSERT_TRUE(upload() == Result::BUSY);
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  wifi.band_change_result = "idle";
  frontend.set_wifi_provisioning_info(wifi);
  // The loop can publish the busy status before HTTPD asks it to pause sensing.
  direct.emit_client_count(1U);
  EspectreOtaStatus progress;
  progress.state = EspectreOtaState::DOWNLOADING;
  progress.busy = true;
  progress.local_upload = true;
  ota.emit_status(progress);
  const auto &events = direct_http_service_mock::state.published_events;
  TEST_ASSERT_FALSE(events.empty());
  TEST_ASSERT_EQUAL_STRING("ota", events.back().event_name.c_str());
  TEST_ASSERT_TRUE(events.back().data_json.find("\"busy\":true") != std::string::npos);
  TEST_ASSERT_TRUE(upload() == Result::REJECTED);
  TEST_ASSERT_FALSE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_TRUE(direct.running());
  TEST_ASSERT_TRUE(upload() == Result::BUSY);
  const auto band = direct.emit_request(
      DirectRequest{"band", "set_wifi_band", R"({"band_policy":"5g"})", "/espectre/v1/wifi/band", "PUT"});
  TEST_ASSERT_TRUE(band.find(R"("accepted":false)") != std::string::npos);
  const auto blocked = change_wifi();
  TEST_ASSERT_FALSE(static_cast<bool>(blocked.response_sent_callback));
  TEST_ASSERT_TRUE(blocked.response.find("\"accepted\":false") != std::string::npos);
  mqtt_transport_mock::state.publishes.clear();
  EspectreOtaStatus failed;
  failed.state = EspectreOtaState::ERROR;
  failed.local_upload = true;
  ota.emit_status(failed);
  TEST_ASSERT_TRUE(std::any_of(events.begin(), events.end(), [](const auto &event) {
    return event.event_name == "ota" && event.data_json.find("\"state\":\"error\"") != std::string::npos &&
           event.data_json.find("\"busy\":false") != std::string::npos;
  }));
  TEST_ASSERT_TRUE(mqtt_transport_mock::state.publishes.empty());
  TEST_ASSERT_TRUE(frontend_runtime_shim::state.services_armed);
  TEST_ASSERT_TRUE(direct.running());
  TEST_ASSERT_EQUAL(1, direct_http_service_mock::state.setup_calls);
  auto retry = change_wifi();
  TEST_ASSERT_TRUE(static_cast<bool>(retry.response_sent_callback));
  retry.response_sent_callback(false);
}

int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  UNITY_BEGIN();
  RUN_TEST(test_native_frontend_mqtt_connect_publishes_current_ota_state);
  RUN_TEST(test_native_local_ota_requires_a_direct_transport);
  RUN_TEST(test_native_local_ota_blocks_improv_before_staging_wifi_credentials);
  RUN_TEST(test_native_local_ota_keeps_http_alive_and_rearms_after_failure);
  RUN_TEST(test_native_frontend_mqtt_ota_commands_use_ota_service_and_publish_state);
  RUN_TEST(test_native_frontend_ota_prepare_quiesces_transports_and_recovers_on_error);
  RUN_TEST(test_native_frontend_ota_error_restores_the_previous_sensing_state);
  RUN_TEST(test_native_frontend_ota_error_preserves_sensing_requested_during_wifi_scan);
  RUN_TEST(test_native_frontend_ota_error_waits_for_wifi_reconfiguration_started_during_ota);
  RUN_TEST(test_native_frontend_direct_ota_returns_status_and_streams_updates);
  RUN_TEST(test_native_frontend_ota_dispatch_preserves_decoded_channels_on_both_transports);
  return UNITY_END();
}
