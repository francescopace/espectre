/*
 * ESPectre - Shared Protocol Unit Tests
 *
 * Exercises JSON payload formatting and command parsing helpers used by the
 * runtime protocol surfaces.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include "direct_http_protocol.h"
#include "espectre_protocol.h"
#include "frontend_command_engine.h"
#include "frontend/ota_protocol.h"
#include "frontend/ota_version.h"
#include "protocol_json.h"
#include "raw_csi.h"
#include "runtime_diagnostics.h"
#include "runtime_diagnostics_protocol.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

using namespace espectre;

void test_wifi_band_uses_the_same_closed_policy_set_on_direct_and_mqtt(void) {
  for (const std::string policy : {"auto", "2g", "5g", "AUTO", "5 GHz", "", "2.4g", "5g&ssid=x"}) {
    const bool valid = policy == "auto" || policy == "2g" || policy == "5g";
    DirectRequest request;
    std::string error;
    const std::string params = "\"band_policy\":\"" + policy + "\"";
    TEST_ASSERT_TRUE(parse_direct_http_request("PUT", "/espectre/v1/wifi/band", "{" + params + "}", &request, &error));
    TEST_ASSERT_TRUE(request.asynchronous);
    TEST_ASSERT_EQUAL_STRING("set_wifi_band", request.command.c_str());
    EspectreCommand direct, mqtt;
    TEST_ASSERT_EQUAL(valid, direct_http_request_to_command(request, &direct, &error));
    const std::string direct_error = error;
    TEST_ASSERT_EQUAL(valid, parse_espectre_command(
        R"({"command_id":"test","command":"set_wifi_band",)" + params + "}", &mqtt, &error));
    if (valid) {
      TEST_ASSERT_EQUAL_STRING(policy.c_str(), direct.band_policy.c_str());
      TEST_ASSERT_EQUAL_STRING(policy.c_str(), mqtt.band_policy.c_str());
    } else {
      TEST_ASSERT_EQUAL_STRING(direct_error.c_str(), error.c_str());
    }
  }
  for (const std::string params : {"{}", R"({"band_policy":5})", R"({"band_policy":"auto","ssid":"Lab"})"}) {
    EspectreCommand command;
    std::string error;
    TEST_ASSERT_FALSE(parse_espectre_command_request("invalid", "set_wifi_band", params, &command, &error));
  }
}

void test_sensing_threshold_round_trips_through_the_command_parser(void) {
  const RuntimeConfig config;
  const auto check = [&config](float threshold) {
    RuntimeSnapshot snapshot;
    snapshot.threshold = threshold;
    const auto json = espectre_sensing_payload(config, snapshot, true, false, true);
    const auto token = extract_json_number_token(json, "threshold");
    const std::string update = "{\"threshold\":" + token + "}";
    EspectreCommand command;
    std::string error;
    TEST_ASSERT_TRUE(parse_espectre_command_request("restore", "update_sensing", update, &command, &error));
    TEST_ASSERT_TRUE(command.has_threshold);
    // Restoring a saved value must preserve every bit, including near zero.
    TEST_ASSERT_TRUE(command.threshold == threshold);
    EspectreCommand mqtt;
    TEST_ASSERT_TRUE(parse_espectre_command(
        espectre_command_request_payload("restore", "update_sensing", update), &mqtt, &error));
    TEST_ASSERT_TRUE(mqtt.has_threshold && mqtt.threshold == threshold);
  };
  using Limits = std::numeric_limits<float>;
  for (const float value : {0.0f, Limits::denorm_min(), std::nextafter(Limits::min(), 0.0f),
                            Limits::min(), 4e-7f, 0.1f, std::nextafter(0.5f, 0.0f), 0.5f,
                            std::nextafter(0.5f, 1.0f), 0.73701996f, 1.0f}) {
    check(value);
  }
  // Sample mantissas down to the smallest representable subnormal.
  uint32_t seed = 0x9186acf3U;
  for (int exponent = Limits::min_exponent - Limits::digits + 1; exponent <= 0; ++exponent) {
    for (unsigned sample = 0; sample < 32; ++sample) {
      seed = seed * 1664525U + 1013904223U;
      check(std::ldexp(0.5f + static_cast<float>(seed >> 9) / 16777216.0f, exponent));
    }
  }
  // Exponent digits do not change a zero significand.
  for (const char *zero : {"0e-60", "-0.00E+1"}) {
    EspectreCommand command;
    std::string error;
    const std::string update = std::string("{\"threshold\":") + zero + "}";
    TEST_ASSERT_TRUE(parse_espectre_command_request("restore", "update_sensing", update, &command, &error));
    TEST_ASSERT_TRUE(command.has_threshold && command.threshold == 0.0f);
  }
}

void test_frontend_protocol_extensions_share_capabilities_routing_and_validation(void) {
  static size_t validation_calls = 0U;
  validation_calls = 0U;
  const auto read_validator = +[](const std::vector<JsonObjectField> &fields, EspectreCommand *, std::string *) {
    return fields.empty();
  };
  const auto action_validator = +[](const std::vector<JsonObjectField> &fields, EspectreCommand *, std::string *) {
    ++validation_calls;
    bool mode_present = false;
    for (const auto &field : fields) {
      if (field.name == "command_id" || field.name == "command") continue;
      if (field.name != "mode" || field.type != JsonValueType::STRING || field.value != "fast") return false;
      mode_present = true;
    }
    return mode_present;
  };
  const EspectreProtocolExtension extension{
      {{"GET", "/espectre/v1/vendor-status", "vendor_status", "vendor_status",
        EspectreApiRouteKind::RESOURCE, false, false, true, read_validator},
       {"POST", "/espectre/v1/vendor-checks", "vendor_check", "vendor_check",
        EspectreApiRouteKind::OPERATION, true, true, false, action_validator}},
      {"vendor_done"}};
  TEST_ASSERT_TRUE(validate_protocol_extension(extension));
  EspectreCapabilityProfile profile;
  profile.extension = &extension;
  const std::string catalog = espectre_capabilities_payload({}, {}, profile);
  TEST_ASSERT_TRUE(catalog.find("\"vendor_status\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"vendor_check\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"vendor_done\"") != std::string::npos);
  std::string error;
  DirectRequest request;
  EspectreCommand direct;
  EspectreCommand mqtt;
  TEST_ASSERT_FALSE(parse_direct_http_request("POST", "/espectre/v1/vendor-checks", "{}", &request, &error));
  TEST_ASSERT_TRUE(parse_direct_http_request("POST", "/espectre/v1/vendor-checks", "{\"mode\":\"fast\"}",
                                           &request, &error, &extension));
  TEST_ASSERT_TRUE(request.asynchronous);
  TEST_ASSERT_TRUE(direct_http_request_to_command(request, &direct, &error, &extension));
  TEST_ASSERT_EQUAL(1U, validation_calls);
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"vendor-1\",\"command\":\"vendor_check\",\"mode\":\"fast\"}", &mqtt, &error, &extension));
  TEST_ASSERT_EQUAL(2U, validation_calls);
  TEST_ASSERT_FALSE(parse_espectre_command("{", &mqtt, &error, &extension));
  TEST_ASSERT_EQUAL(2U, validation_calls);
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"vendor-1\",\"command\":\"vendor_check\",\"mode\":\"fast\"}", &mqtt, &error, &extension));
  TEST_ASSERT_EQUAL_STRING(direct.command.c_str(), mqtt.command.c_str());
  TEST_ASSERT_EQUAL_STRING("fast", extract_json_string(direct.extension_parameters, "mode").c_str());
  TEST_ASSERT_EQUAL_STRING("fast", extract_json_string(mqtt.extension_parameters, "mode").c_str());
  request.params = "{\"mode\":true}";
  TEST_ASSERT_FALSE(direct_http_request_to_command(request, &direct, &error, &extension));
  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"vendor-1\",\"command\":\"vendor_check\",\"mode\":true}", &mqtt, &error, &extension));
  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"vendor-1\",\"command\":\"vendor_check\",\"mode\":\"fast\"}", &mqtt, &error));
  TEST_ASSERT_TRUE(frontend_command_allowed_during_raw_collection("vendor_status", &extension));
  TEST_ASSERT_FALSE(frontend_command_allowed_during_raw_collection("vendor_check", &extension));

  auto conflicting = extension;
  conflicting.routes[0].path = "/espectre/v1/device";
  TEST_ASSERT_FALSE(validate_protocol_extension(conflicting));
  TEST_ASSERT_NULL(find_extension_route(&conflicting, "vendor_check"));
  profile.extension = &conflicting;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("vendor_check") == std::string::npos);
  conflicting = extension;
  conflicting.routes.push_back(conflicting.routes[0]);
  TEST_ASSERT_FALSE(validate_protocol_extension(conflicting));
  conflicting = extension;
  conflicting.events.push_back("motion");
  TEST_ASSERT_FALSE(validate_protocol_extension(conflicting));
  TEST_ASSERT_NULL(find_extension_route(&conflicting, "vendor_status"));
  conflicting = extension;
  conflicting.routes[1].validate = nullptr;
  TEST_ASSERT_FALSE(validate_protocol_extension(conflicting));
  conflicting = extension;
  conflicting.routes[0].command = nullptr;
  TEST_ASSERT_NULL(find_extension_route(&conflicting, "read_diagnostics"));
  TEST_ASSERT_NULL(find_extension_route(&conflicting, "vendor_check"));
}

static std::string motion_hit_parameters(unsigned on, unsigned off) {
  return "{\"motion_on_hits\":" + std::to_string(on) + ",\"motion_off_hits\":" + std::to_string(off) + "}";
}

void test_sdk_validators_reject_out_of_range_parameters_before_dispatch(void) {
  TEST_ASSERT_EQUAL_UINT8(20U, RUNTIME_MOTION_HITS_MAX);
  TEST_ASSERT_EQUAL_UINT8(255U, RUNTIME_MOTION_HITS_EXTENDED_MAX);
  size_t route_count = 0U;
  const auto *routes = espectre_api_routes(&route_count);
  for (size_t i = 0U; i < route_count; ++i) {
    if (routes[i].kind != EspectreApiRouteKind::STREAM) TEST_ASSERT_TRUE(routes[i].validate != nullptr);
  }
  for (const std::string &parameters : std::initializer_list<std::string>{
           "{\"threshold\":-0.01}", "{\"threshold\":1.01}",
           "{\"threshold\":-1e-40}", "{\"threshold\":1e-60}", "{\"threshold\":-1e-60}",
           "{\"threshold\":1e-999}", "{\"threshold\":1e40}", "{\"threshold\":1e999}",
           "{\"motion_on_hits\":0,\"motion_off_hits\":1}",
           motion_hit_parameters(RUNTIME_MOTION_HITS_MAX + 1U, RUNTIME_MOTION_HITS_MIN),
           motion_hit_parameters(RUNTIME_MOTION_HITS_MIN, RUNTIME_MOTION_HITS_MAX + 1U),
           "{\"detector\":\"high_accuracy\",\"threshold\":2}"}) {
    EspectreCommand command;
    std::string direct_error;
    std::string mqtt_error;
    TEST_ASSERT_FALSE(parse_espectre_command_request("bounds", "update_sensing", parameters,
                                                    &command, &direct_error));
    TEST_ASSERT_FALSE(parse_espectre_command(
        espectre_command_request_payload("bounds", "update_sensing", parameters), &command, &mqtt_error));
    TEST_ASSERT_EQUAL_STRING(direct_error.c_str(), mqtt_error.c_str());
  }
}

void test_ota_version_ordering_blocks_downgrades_and_divergent_builds(void) {
  TEST_ASSERT_TRUE(compare_ota_versions("2.8.0-280-gac7af68", "2.8.0-279-gc63eaed") ==
                   OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("2.8.0-279-gc63eaed", "2.8.0-280-gac7af68") ==
                   OtaVersionComparison::OLDER);
  TEST_ASSERT_TRUE(compare_ota_versions("2.8.0-280-gac7af68", "2.8.0-280-gac7af68-dirty") ==
                   OtaVersionComparison::SAME);
  TEST_ASSERT_TRUE(compare_ota_versions("2.8.0-280-gfffffff", "2.8.0-280-gac7af68") ==
                   OtaVersionComparison::UNORDERED);
  TEST_ASSERT_TRUE(compare_ota_versions("2.8.0-1-g0000001", "2.8.0") ==
                   OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("3.0.0", "3.0.0-rc.2") == OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("3.0.0-rc.2", "3.0.0-rc.1-5-gabcdef0") ==
                   OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("3.0.0", "2.8.0-999-gabcdef0") ==
                   OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("3.0.0", "unknown") == OtaVersionComparison::NEWER);
  TEST_ASSERT_TRUE(compare_ota_versions("snapshot", "3.0.0") == OtaVersionComparison::UNORDERED);
}

void test_device_id_helpers_format_and_parse_canonical_hex_consistently(void) {
  TEST_ASSERT_EQUAL_STRING("00007c2c6742bbac", format_espectre_device_id(0x00007C2C6742BBACULL).c_str());

  uint64_t parsed = 0U;
  TEST_ASSERT_TRUE(parse_espectre_device_id("00007c2c6742bbac", &parsed));
  TEST_ASSERT_EQUAL(0x00007C2C6742BBACULL, parsed);
  TEST_ASSERT_TRUE(parse_espectre_device_id("ffffffffffffffff", &parsed));
  TEST_ASSERT_EQUAL(0xFFFFFFFFFFFFFFFFULL, parsed);
  // Only the canonical form parses; a failure leaves the output untouched.
  for (const char *malformed : {"", "124", "0x00007c2c6742bbac", "00007C2C6742BBAC", "00007c2c6742bbac0",
                                "00007c2c6742bbag", " 0007c2c6742bbac"}) {
    TEST_ASSERT_FALSE(parse_espectre_device_id(malformed, &parsed));
    TEST_ASSERT_EQUAL(0xFFFFFFFFFFFFFFFFULL, parsed);
  }
  TEST_ASSERT_FALSE(parse_espectre_device_id("00007c2c6742bbac", nullptr));

  TEST_ASSERT_EQUAL_STRING("ESPectre C6 42bbac", espectre_device_name(0x00007C2C6742BBACULL, "esp32c6").c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre S2 42bbac", espectre_device_name(0x00007C2C6742BBACULL, "esp32s2").c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre UNK 000000", espectre_device_name(ESPECTRE_DEFAULT_DEVICE_ID).c_str());
}

void test_effective_device_helpers_and_topic_generation_use_defaults(void) {
  EspectreDeviceConfig config;
  config.device_id = ESPECTRE_DEFAULT_DEVICE_ID;
  config.device_label.clear();
  config.topic_prefix = "custom/root/";

  TEST_ASSERT_EQUAL_STRING("0000000000000000", espectre_effective_device_id(config).c_str());
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_DEFAULT_DEVICE_LABEL, espectre_effective_device_label(config).c_str());
  TEST_ASSERT_EQUAL_STRING("custom/root/0000000000000000/telemetry", espectre_topic(config, "telemetry").c_str());
  TEST_ASSERT_EQUAL_STRING("custom/root/0000000000000000/", espectre_topic(config, nullptr).c_str());
}

void test_clear_mqtt_config_resets_runtime_defaults(void) {
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "broker.local";
  config.mqtt_port = 2883;
  config.mqtt_username = "user";
  config.mqtt_password = "secret";
  config.topic_prefix = "custom/root";

  clear_espectre_mqtt_config(&config);

  TEST_ASSERT_TRUE(config.mqtt_scheme.empty());
  TEST_ASSERT_TRUE(config.mqtt_host.empty());
  TEST_ASSERT_EQUAL(0U, config.mqtt_port);
  TEST_ASSERT_TRUE(config.mqtt_username.empty());
  TEST_ASSERT_TRUE(config.mqtt_password.empty());
  TEST_ASSERT_EQUAL_STRING(ESPECTRE_TOPIC_PREFIX, config.topic_prefix.c_str());

  clear_espectre_mqtt_config(nullptr);
}

void test_parse_mqtt_batch_config_command_updates_all_fields(void) {
  EspectreDeviceConfig config;
  std::string error;

  TEST_ASSERT_TRUE(parse_espectre_mqtt_config_command(
      "SET_MQTT_CONFIG:scheme=mqtt&host=broker.local&port=2883&username=user%20name&password=s3cr%25t&topic_prefix=lab%2Froot",
      &config,
      &error));
  TEST_ASSERT_EQUAL_STRING("mqtt", config.mqtt_scheme.c_str());
  TEST_ASSERT_EQUAL_STRING("broker.local", config.mqtt_host.c_str());
  TEST_ASSERT_EQUAL(2883, config.mqtt_port);
  TEST_ASSERT_EQUAL_STRING("user name", config.mqtt_username.c_str());
  TEST_ASSERT_EQUAL_STRING("s3cr%t", config.mqtt_password.c_str());
  TEST_ASSERT_EQUAL_STRING("lab/root", config.topic_prefix.c_str());

  TEST_ASSERT_FALSE(parse_espectre_mqtt_config_command("SET_MQTT_CONFIG:host=broker.local", &config, &error));
  TEST_ASSERT_EQUAL_STRING("missing MQTT scheme", error.c_str());
  TEST_ASSERT_FALSE(parse_espectre_mqtt_config_command(
      "SET_MQTT_CONFIG:scheme=mqtt&host=broker.local&port=0", &config, &error));
  TEST_ASSERT_EQUAL_STRING("mqtt port must be 1..65535", error.c_str());
}

void test_mqtt_config_validation_rejects_uri_framing_and_preserves_the_previous_config(void) {
  EspectreDeviceConfig config;
  config.mqtt_scheme = "mqtt";
  config.mqtt_host = "previous.local";
  config.mqtt_port = 1883U;
  std::string error;

  TEST_ASSERT_FALSE(parse_espectre_mqtt_config_command(
      "SET_MQTT_CONFIG:scheme=mqtts&host=mqtts%3A%2F%2Fbroker.example.com&port=8883",
      &config,
      &error));
  TEST_ASSERT_EQUAL_STRING("invalid MQTT host", error.c_str());
  TEST_ASSERT_EQUAL_STRING("mqtt", config.mqtt_scheme.c_str());
  TEST_ASSERT_EQUAL_STRING("previous.local", config.mqtt_host.c_str());
  TEST_ASSERT_EQUAL(1883U, config.mqtt_port);

  const char *invalid_hosts[] = {
      "user@broker.local", "broker.local/path", "broker.local?query", "broker.local#fragment",
      "broker.local:1883", "999.1.1.1", "bad_host.local", "[2001:db8::1]", "192.0.2.1::"};
  for (const char *host : invalid_hosts) {
    EspectreDeviceConfig invalid;
    invalid.mqtt_scheme = "mqtt";
    invalid.mqtt_host = host;
    invalid.mqtt_port = 1883U;
    TEST_ASSERT_FALSE(validate_espectre_mqtt_config(invalid, &error));
  }

  const char *valid_hosts[] = {"homeassistant.local", "192.168.1.10", "2001:db8::1", "::1"};
  for (const char *host : valid_hosts) {
    EspectreDeviceConfig valid;
    valid.mqtt_scheme = "mqtts";
    valid.mqtt_host = host;
    valid.mqtt_port = 8883U;
    TEST_ASSERT_TRUE(validate_espectre_mqtt_config(valid, &error));
    TEST_ASSERT_TRUE(espectre_mqtt_configured(valid));
  }

  config.mqtt_scheme = "ws";
  TEST_ASSERT_FALSE(validate_espectre_mqtt_config(config, &error));
  TEST_ASSERT_EQUAL_STRING("invalid MQTT scheme (accepted: mqtt and mqtts)", error.c_str());
}

void test_mqtt_host_validation_follows_ip_literal_and_dns_label_grammar(void) {
  const char *invalid_hosts[] = {
      // IPv4: octet count, octet length, and non-digit characters.
      "1.2.3", "1.2.3.4.5", "1..3.4", "1.2.3.", "1234.1.1.1", "1.2.3.256",
      // IPv6: compression, group width, group count, and embedded IPv4 placement.
      "1::2::3", "2001:db8:::1", ":1:2:3:4:5:6:7", "1:2:3:4:5:6:7", "1:2:3:4:5:6:7:8:9",
      "12345::1", "g::1", "1:2:3:4:5:6:7:8::", "1.2.3.4::1", "::1.2.3.4:5", "::1.2.3",
      "1:2:3:4:5:6:7:1.2.3.4",
      // DNS: label boundaries and character set.
      ".broker", "broker.", "-broker.local", "broker-.local", "bro ker.local", "broker..local"};
  for (const char *host : invalid_hosts) {
    EspectreDeviceConfig invalid;
    invalid.mqtt_scheme = "mqtt";
    invalid.mqtt_host = host;
    invalid.mqtt_port = 1883U;
    std::string error;
    TEST_ASSERT_FALSE_MESSAGE(validate_espectre_mqtt_config(invalid, &error), host);
  }

  const std::string long_label(64U, 'a');
  const std::string long_name = std::string(63U, 'a') + "." + std::string(63U, 'b') + "." +
                                std::string(63U, 'c') + "." + std::string(61U, 'd');
  EspectreDeviceConfig too_long_label;
  too_long_label.mqtt_scheme = "mqtt";
  too_long_label.mqtt_host = long_label;
  too_long_label.mqtt_port = 1883U;
  std::string error;
  TEST_ASSERT_FALSE(validate_espectre_mqtt_config(too_long_label, &error));
  TEST_ASSERT_EQUAL(253U, long_name.size());

  const char *valid_hosts[] = {"1.2.3.4", "0.0.0.0", "255.255.255.255", "::", "1::", "::2",
                               "1:2:3:4:5:6:7:8", "1:2:3:4:5:6:1.2.3.4", "::ffff:1.2.3.4",
                               "fe80::1", "a-b.example", "a1.b2", "A.B"};
  for (const char *host : valid_hosts) {
    EspectreDeviceConfig valid;
    valid.mqtt_scheme = "mqtt";
    valid.mqtt_host = host;
    valid.mqtt_port = 1883U;
    TEST_ASSERT_TRUE_MESSAGE(validate_espectre_mqtt_config(valid, &error), host);
  }

  EspectreDeviceConfig longest;
  longest.mqtt_scheme = "mqtt";
  longest.mqtt_host = long_name;
  longest.mqtt_port = 1883U;
  TEST_ASSERT_TRUE(validate_espectre_mqtt_config(longest, &error));
}

void test_presence_event_is_opt_in_and_independent_of_motion(void) {
  EspectreCommandProfile profile;
  profile.set(EspectreDirectMethod::STATUS);
  TEST_ASSERT_FALSE(profile.publishes(EspectreEvent::PRESENCE));
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"presence\"") == std::string::npos);

  profile.clear_events();
  profile.set(EspectreEvent::PRESENCE);
  const std::string catalog = espectre_capabilities_payload({}, {}, profile);
  TEST_ASSERT_TRUE(catalog.find("\"events\":[\"presence\"]") != std::string::npos);
  profile.set(EspectreDirectMethod::STATUS, false);
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"presence\"") == std::string::npos);
  EspectreProtocolExtension duplicate;
  duplicate.events.push_back("presence");
  TEST_ASSERT_FALSE(validate_protocol_extension(duplicate));
}

void test_presence_event_clears_unavailable_scores_and_anonymous_peaks(void) {
  RuntimeSnapshot snapshot;
  snapshot.presence_enabled = true;
  snapshot.presence_known = true;
  snapshot.presence = true;
  snapshot.presence_score = 3.25f;
  snapshot.presence_wave_valid = true;
  snapshot.presence_wave = -0.75f;
  snapshot.presence_rates[0] = 12.5f;
  snapshot.presence_rates[1] = 18.0f;
  auto event = [&snapshot]() { return espectre_presence_payload(snapshot, 222U); };
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":3.25,"wave":-0.75,"rates":[12.5,18]})",
                           event().c_str());

  snapshot.presence_wave_valid = false;
  snapshot.presence_rates[0] = 0.0f;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":3.25,"wave":null,"rates":[18]})",
                           event().c_str());
  snapshot.presence_wave_valid = true;
  snapshot.presence_wave = 1.1f;
  snapshot.presence_rates[0] = 7.0f;
  snapshot.presence_rates[1] = 37.0f;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":3.25,"wave":null,"rates":[]})",
                           event().c_str());
  snapshot.presence_wave = NAN;
  snapshot.presence_rates[0] = INFINITY;
  snapshot.presence_rates[1] = NAN;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":3.25,"wave":null,"rates":[]})",
                           event().c_str());

  snapshot.presence_wave = 1.0f;
  snapshot.presence_rates[0] = 8.0f;
  snapshot.presence_rates[1] = 36.0f;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":3.25,"wave":1,"rates":[8,36]})",
                           event().c_str());
  // Amplitude evidence alone does not determine occupancy.
  snapshot.presence = false;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"OFF","score":3.25,"wave":null,"rates":[]})",
                           event().c_str());
  snapshot.presence_score = 2.0f;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"OFF","score":2,"wave":null,"rates":[]})",
                           event().c_str());

  const char *unknown = R"({"timestamp_ms":222,"state":null,"score":null,"wave":null,"rates":[]})";
  snapshot.presence = true;
  snapshot.presence_known = false;
  TEST_ASSERT_EQUAL_STRING(unknown, event().c_str());
  snapshot.presence_warmup_s = 30U;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":null,"score":null,"wave":null,"rates":[],"warmup_s":30})",
                           event().c_str());
  snapshot.presence_warmup_s = 1U;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":null,"score":null,"wave":null,"rates":[],"warmup_s":1})",
                           event().c_str());
  snapshot.presence_warmup_s = 31U;
  TEST_ASSERT_EQUAL_STRING(unknown, event().c_str());
  snapshot.presence_warmup_s = 12U;
  snapshot.presence_enabled = false;
  TEST_ASSERT_EQUAL_STRING(unknown, event().c_str());
  snapshot.presence_enabled = true;
  snapshot.presence_known = true;
  TEST_ASSERT_TRUE(event().find("\"warmup_s\"") == std::string::npos);
  snapshot.presence_enabled = false;
  TEST_ASSERT_EQUAL_STRING(unknown, event().c_str());
  snapshot.presence_enabled = true;
  for (float invalid : {NAN, INFINITY, -1.0f}) {
    snapshot.presence_score = invalid;
    TEST_ASSERT_EQUAL_STRING(unknown, event().c_str());
  }
}

void test_presence_event_reports_early_occupancy_without_a_signal_measurement(void) {
  RuntimeSnapshot snapshot;
  snapshot.presence_enabled = snapshot.presence_known = snapshot.presence = true;
  snapshot.presence_warmup_s = 25U;
  snapshot.presence_score_valid = false;
  snapshot.presence_score = 3.25f;
  snapshot.presence_wave_valid = snapshot.presence_wave_filtered_valid = true;
  snapshot.presence_rates[0] = 15.0f;
  const auto event = [&]() { return espectre_presence_payload(snapshot, 222U); };
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":null,"wave":null,"rates":[],"warmup_s":25})",
                           event().c_str());
  snapshot.presence_warmup_s = 0U;
  snapshot.presence_score = NAN;
  TEST_ASSERT_EQUAL_STRING(R"({"timestamp_ms":222,"state":"ON","score":null,"wave":null,"rates":[]})",
                           event().c_str());
}

void test_presence_event_preserves_score_and_only_includes_valid_filtered_samples(void) {
  RuntimeSnapshot snapshot;
  snapshot.presence_enabled = snapshot.presence_known = snapshot.presence = true;
  snapshot.presence_score = std::nextafter(2.0f, 3.0f);
  snapshot.presence_wave_valid = snapshot.presence_wave_filtered_valid = true;
  snapshot.presence_wave_filtered = -0.123456789f;
  const auto event = [&]() { return espectre_presence_payload(snapshot, 222U); };
  std::vector<JsonObjectField> fields;
  TEST_ASSERT_TRUE(parse_json_object_fields(event(), &fields));
  const auto *score = find_json_object_field(fields, "score");
  const auto *wave = find_json_object_field(fields, "wave_filtered");
  TEST_ASSERT_NOT_NULL(score);
  TEST_ASSERT_NOT_NULL(wave);
  TEST_ASSERT_TRUE(std::strtof(score->value.c_str(), nullptr) == snapshot.presence_score);
  TEST_ASSERT_TRUE(std::strtof(wave->value.c_str(), nullptr) == snapshot.presence_wave_filtered);

  for (float invalid : {NAN, INFINITY, 1.1f, -1.1f}) {
    snapshot.presence_wave_filtered = invalid;
    TEST_ASSERT_TRUE(event().find("\"wave_filtered\"") == std::string::npos);
  }
  snapshot.presence_wave_filtered = 0.5f;
  snapshot.presence_wave_valid = false;
  TEST_ASSERT_TRUE(event().find("\"wave_filtered\"") == std::string::npos);
  snapshot.presence_wave_valid = true;
  snapshot.presence = false;
  TEST_ASSERT_TRUE(event().find("\"wave_filtered\"") == std::string::npos);
  snapshot.presence = true;
  snapshot.presence_known = false;
  TEST_ASSERT_TRUE(event().find("\"wave_filtered\"") == std::string::npos);
}

void test_status_telemetry_and_diagnostics_payloads_include_expected_fields(void) {
  EspectreDeviceConfig config;
  config.device_id = 0x0000000000000007ULL;

  RuntimeSnapshot snapshot;
  snapshot.motion_state = MotionState::MOTION;
  snapshot.movement_metric = 2.75f;
  snapshot.threshold = 1.5f;
  snapshot.detector_name = "high_accuracy";

  const std::string status = espectre_health_payload(config, true, 1234);
  const std::string telemetry = espectre_motion_payload(config, snapshot, 222, 33, "native");
  const std::string diagnostics = espectre_diagnostics_payload(config, snapshot, 333, 44, 128.5f, 6.25f);

  TEST_ASSERT_TRUE(status.find("\"status\":\"ok\"") != std::string::npos);
  TEST_ASSERT_TRUE(status.find("\"online\":true") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING("{\"timestamp_ms\":222,\"state\":\"motion\",\"score\":2.75}",
                           telemetry.c_str());
  snapshot.movement_metric = NAN;
  snapshot.threshold = NAN;
  const std::string telemetry_nan = espectre_motion_payload(config, snapshot, 222, 33, "native");
  TEST_ASSERT_TRUE(telemetry_nan.find("nan") == std::string::npos);
  TEST_ASSERT_TRUE(telemetry_nan.find("\"score\":0") != std::string::npos);
  TEST_ASSERT_EQUAL_STRING(
      "{\"timestamp_ms\":333,\"uptime\":44,\"free_memory_kb\":128.5,"
      "\"loop_time_ms\":6.25}",
      diagnostics.c_str());
  TEST_ASSERT_TRUE(diagnostics.find("\"uptime\":44") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"free_memory_kb\":128.5") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"loop_time_ms\":6.25") != std::string::npos);
  TEST_ASSERT_TRUE(diagnostics.find("\"traffic_tx_pps\"") == std::string::npos);
}

void test_diagnostics_payload_includes_enabled_runtime_sample(void) {
  EspectreDeviceConfig config;
  RuntimeSnapshot snapshot;
  RuntimeDiagnosticsSample diagnostics;
  diagnostics.generator_pps = 0.0f;
  diagnostics.traffic_rx_pps = 120.0f;
  diagnostics.traffic_tx_pps = 100.0f;
  diagnostics.csi_callback_pps = 96.0f;
  diagnostics.csi_accepted_pps = 90.0f;
  diagnostics.csi_admitted_pps = 84.0f;
  diagnostics.csi_filtered_pps = 6.0f;
  diagnostics.csi_missing_slots_pps = 16.0f;
  diagnostics.csi_excess_pps = 7.0f;
  diagnostics.csi_stale_pps = 1.0f;
  diagnostics.csi_out_of_order_pps = 2.0f;
  diagnostics.csi_occupancy_ratio = 0.84f;
  diagnostics.wifi_channel = 10U;
  diagnostics.wifi_rssi_dbm = -55;

  const std::string payload =
      espectre_diagnostics_payload(config, snapshot, 333, 44, 128.5f, 6.25f, &diagnostics);

  TEST_ASSERT_TRUE(payload.find("\"traffic_tx_pps\":100") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"generator_pps\":0") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"traffic_rx_pps\":120") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_callback_pps\":96") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_accepted_pps\":90") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_admitted_pps\":84") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_filtered_pps\":6") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_missing_slots_pps\":16") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_excess_pps\":7") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_stale_pps\":1") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_out_of_order_pps\":2") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_occupancy\":0.84") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"wifi_channel\":10") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"wifi_rssi_dbm\":-55") != std::string::npos);

  diagnostics.wifi_rssi_dbm = INT8_MIN;
  const std::string payload_without_rssi =
      espectre_diagnostics_payload(config, snapshot, 333, 44, 128.5f, 6.25f, &diagnostics);
  TEST_ASSERT_TRUE(payload_without_rssi.find("\"wifi_rssi_dbm\":null") != std::string::npos);
}

void test_info_payload_uses_defaults_and_optional_sections(void) {
  EspectreDeviceConfig config;
  config.device_id = 0x0000000000000001ULL;
  config.device_label = "Kitchen \"node\"\nA";

  EspectreDeviceInfo info;
  info.frontend = "matter";
  info.firmware_version = "2026.7";
  info.chip = "esp32c6";
  info.detector = "lightweight";
  info.csi_profile = "ht20";
  info.supports_diagnostics = true;
  info.supports_device_config = true;
  info.supports_runtime_threshold = true;
  info.supports_runtime_motion_hits = true;
  info.supports_runtime_detector = true;
  info.supports_manual_recalibration = true;
  info.supports_traffic_control = true;
  info.traffic_mode = "ping";
  info.csi_target_pps = 100U;
  info.evaluation_interval_ms = 250U;
  info.network.ip_address = "192.168.1.10";
  info.network.mac_address = "AA:BB:CC:DD:EE:FF";
  info.network.channel = 6;

  const std::string payload = espectre_device_payload(config, info);

  TEST_ASSERT_TRUE(payload.find("\"device_id\":\"0000000000000001\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"name\":\"Kitchen \\\"node\\\"\\nA\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"label\":\"Kitchen \\\"node\\\"\\nA\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"frontend\":\"matter\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"firmware\":\"2026.7\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"chip\":\"esp32c6\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_profile\":\"ht20\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"supports_") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"network\":{") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"ip_address\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"mac_address\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"channel\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"detection\"") == std::string::npos);

  const std::string catalog =
      espectre_capabilities_payload(config, info, true, true, true, true, true, true, true, &frontend_ota_protocol());
  TEST_ASSERT_TRUE(catalog.find("\"device_id\"") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"resources\":[") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"traffic_udp_port\":5555") != std::string::npos);
  TEST_ASSERT_TRUE(extract_json_number_token(catalog, "queue_depth") == std::to_string(ESPECTRE_RAW_CSI_QUEUE_DEPTH));
  TEST_ASSERT_TRUE(extract_json_number_token(catalog, "batch_records") == std::to_string(ESPECTRE_RAW_CSI_BATCH_RECORDS));
  const std::string marker_property =
      std::string("\"marker\":\"") + RUNTIME_CSI_TRAFFIC_MARKER_UTF8 + "\"";
  TEST_ASSERT_TRUE(catalog.find(marker_property) != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"diagnostics\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"update_sensing\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"kind\"") == std::string::npos);

  // The sensing operation lists the fields it accepts, so a client can hide the other controls.
  EspectreCapabilityProfile sensing;
  sensing.set(EspectreDirectMethod::SET_SENSING);
  sensing.set(EspectreDirectMethod::SET_TRAFFIC_GENERATOR_MODE);
  sensing.sensing_enabled_writable = false;
  TEST_ASSERT_TRUE(espectre_capabilities_payload(config, info, sensing)
                       .find("\"fields\":[\"traffic_generator_mode\"]") != std::string::npos);
  sensing.sensing_enabled_writable = true;
  sensing.set(EspectreDirectMethod::SET_MOTION_HITS);
  TEST_ASSERT_TRUE(
      espectre_capabilities_payload(config, info, sensing)
          .find("\"fields\":[\"enabled\",\"motion_on_hits\",\"motion_off_hits\",\"traffic_generator_mode\"]") !=
      std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"access\"") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"params\"") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"result\"") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"scan_wifi\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"set_wifi_bssid\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"clear_wifi_credentials\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("set_wifi_config") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("band_policy") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"devices\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"name\":\"commands\"") == std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"name\":\"stats\"") == std::string::npos);
  EspectreCommand command;
  command.command_id = "capabilities";
  command.command = "capabilities";
  const std::string capability_response =
      espectre_command_result_payload(config, command, true, "ok", "capabilities returned", catalog);
  TEST_ASSERT_TRUE(catalog.size() <= ESPECTRE_DIRECT_MAX_REQUEST_SIZE);
  TEST_ASSERT_TRUE(capability_response.size() <= ESPECTRE_DIRECT_MAX_RESPONSE_SIZE);
}

void test_info_payload_omits_optional_sections_when_empty(void) {
  EspectreDeviceConfig config;
  config.device_id = ESPECTRE_DEFAULT_DEVICE_ID;
  config.device_label.clear();

  EspectreDeviceInfo info;
  info.frontend.clear();
  info.firmware_version.clear();
  info.chip.clear();
  info.detector.clear();

  const std::string payload = espectre_device_payload(config, info);

  TEST_ASSERT_TRUE(payload.find("\"device_id\":\"0000000000000000\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"name\":\"ESPectre UNK 000000\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"label\":\"\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"frontend\":\"native\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"firmware\":\"unknown\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"chip\":\"unknown\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"network\":{") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"detection\":{") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"traffic_mode\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"csi_target_pps\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"evaluation_interval_ms\"") == std::string::npos);

  const std::string catalog = espectre_capabilities_payload(config, info);
  TEST_ASSERT_TRUE(catalog.find("\"protocol_version\":\"1.0\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"capabilities\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"diagnostics\"") == std::string::npos);
}

void test_info_normalization_reports_runtime_channel_and_csi_profile(void) {
  RuntimeSnapshot snapshot;
  snapshot.link_channel = 36U;
  snapshot.csi_capture_profile = CsiCaptureProfile::VHT20;

  const EspectreDeviceInfo info = normalize_protocol_device_info(
      EspectreDeviceInfo{}, &snapshot, "native", "esp32c5");

  TEST_ASSERT_EQUAL(36U, info.network.channel);
  TEST_ASSERT_EQUAL_STRING("vht20", info.csi_profile.c_str());
}

void test_command_result_payload_includes_acceptance_and_message(void) {
  EspectreDeviceConfig config;
  config.device_id = 0x0000000000000005ULL;

  EspectreCommand command;
  command.command_id = "abc123";
  command.command = "update_sensing";

  const std::string accepted =
      espectre_command_result_payload(config, command, true, "ok", "applied", "{\"threshold\":0.5}");
  const std::string rejected =
      espectre_command_result_payload(config, command, false, "invalid_params", "");

  TEST_ASSERT_TRUE(accepted.find("\"command_id\":\"abc123\"") != std::string::npos);
  TEST_ASSERT_TRUE(accepted.find("\"accepted\":true") != std::string::npos);
  TEST_ASSERT_TRUE(accepted.find("\"code\":\"ok\"") != std::string::npos);
  TEST_ASSERT_TRUE(accepted.find("\"message\":\"applied\"") != std::string::npos);
  TEST_ASSERT_TRUE(accepted.find("\"data\":{\"threshold\":0.5}") != std::string::npos);
  TEST_ASSERT_TRUE(rejected.find("\"accepted\":false") != std::string::npos);
  TEST_ASSERT_TRUE(rejected.find("\"code\":\"invalid_params\"") != std::string::npos);
  TEST_ASSERT_TRUE(rejected.find("\"message\":\"\"") != std::string::npos);
  TEST_ASSERT_TRUE(rejected.find("\"data\"") == std::string::npos);
}

void test_parse_espectre_command_parses_info_and_threshold_commands(void) {
  EspectreCommand command;
  std::string error;

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"x1\",\"command\":\"device\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("x1", command.command_id.c_str());
  TEST_ASSERT_EQUAL_STRING("device", command.command.c_str());
  TEST_ASSERT_FALSE(command.has_threshold);

  TEST_ASSERT_TRUE(
      parse_espectre_command("{\"command_id\":\"x-capabilities\",\"command\":\"capabilities\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("capabilities", command.command.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-sensing\",\"command\":\"update_sensing\",\"enabled\":false}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_sensing_enabled);
  TEST_ASSERT_FALSE(command.sensing_enabled);

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-label\",\"command\":\"update_device\",\"label\":\"Kitchen\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_device_label);
  TEST_ASSERT_EQUAL_STRING("Kitchen", command.device_label.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-label-clear\",\"command\":\"update_device\",\"label\":\"\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_device_label);
  TEST_ASSERT_TRUE(command.device_label.empty());
  const std::string ascii_label_at_limit(ESPECTRE_DEVICE_LABEL_MAX_LENGTH, 'a');
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-label-ascii\",\"command\":\"update_device\",\"label\":\"" +
          ascii_label_at_limit + "\"}",
      &command,
      &error, &frontend_ota_protocol()));
  const std::string ascii_label_over_limit = ascii_label_at_limit + "a";
  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"x-label-ascii-long\",\"command\":\"update_device\",\"label\":\"" +
          ascii_label_over_limit + "\"}",
      &command,
      &error, &frontend_ota_protocol()));
  const std::string utf8_label_at_limit = std::string(u8"éééééééééééééééé");
  TEST_ASSERT_EQUAL(ESPECTRE_DEVICE_LABEL_MAX_LENGTH, utf8_label_at_limit.size());
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-label-utf8\",\"command\":\"update_device\",\"label\":\"" +
          utf8_label_at_limit + "\"}",
      &command,
      &error, &frontend_ota_protocol()));
  const std::string utf8_label_over_limit = utf8_label_at_limit + u8"é";
  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"x-label-utf8-long\",\"command\":\"update_device\",\"label\":\"" +
          utf8_label_over_limit + "\"}",
      &command,
      &error, &frontend_ota_protocol()));

  TEST_ASSERT_TRUE(
      parse_espectre_command("{\"command_id\":\"x2\",\"command\":\"update_sensing\",\"threshold\":0.25}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("update_sensing", command.command.c_str());
  TEST_ASSERT_TRUE(command.has_threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.25f, command.threshold);

  TEST_ASSERT_TRUE(parse_espectre_command(
      espectre_command_request_payload("x-motion", "update_sensing",
          motion_hit_parameters(RUNTIME_MOTION_HITS_MIN, RUNTIME_MOTION_HITS_MAX)),
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_motion_hits);
  TEST_ASSERT_EQUAL_UINT8(RUNTIME_MOTION_HITS_MIN, command.motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(RUNTIME_MOTION_HITS_MAX, command.motion_off_hits);

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x-detector\",\"command\":\"update_sensing\",\"detector\":\"high_accuracy\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_detector);
  TEST_ASSERT_EQUAL_STRING("high_accuracy", command.detector.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"x3\",\"command\":\"check_ota\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("check_ota", command.command.c_str());
  TEST_ASSERT_FALSE(has_json_key(command.extension_parameters, "channel"));

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x3b\",\"command\":\"check_ota\",\"channel\":\"preview\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(has_json_key(command.extension_parameters, "channel"));
  TEST_ASSERT_EQUAL_STRING("preview", extract_json_string(command.extension_parameters, "channel").c_str());

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"x4\",\"command\":\"start_ota\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("start_ota", command.command.c_str());
  TEST_ASSERT_FALSE(has_json_key(command.extension_parameters, "channel"));

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x4b\",\"command\":\"start_ota\",\"channel\":\"develop\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(has_json_key(command.extension_parameters, "channel"));
  TEST_ASSERT_EQUAL_STRING("develop", extract_json_string(command.extension_parameters, "channel").c_str());

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"x5\",\"command\":\"recalibrate\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("recalibrate", command.command.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x6\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"external\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_traffic_generator_mode);
  TEST_ASSERT_EQUAL_STRING("external", command.traffic_generator_mode.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x7\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"dns\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_traffic_generator_mode);
  TEST_ASSERT_EQUAL_STRING("dns", command.traffic_generator_mode.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"x8\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"dns_tcp\"}",
      &command,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("dns_tcp", command.traffic_generator_mode.c_str());

  EspectreCommand direct_command;
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"raw\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"wifi_raw\"}",
      &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "raw", "update_sensing", "{\"traffic_generator_mode\":\"wifi_raw\"}",
      &direct_command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_traffic_generator_mode);
  TEST_ASSERT_TRUE(direct_command.has_traffic_generator_mode);
  TEST_ASSERT_EQUAL_STRING("wifi_raw", command.traffic_generator_mode.c_str());
  TEST_ASSERT_EQUAL_STRING(command.traffic_generator_mode.c_str(), direct_command.traffic_generator_mode.c_str());

}

void test_parse_espectre_command_rejects_missing_command_and_invalid_threshold(void) {
  EspectreCommand command;
  std::string error;

  TEST_ASSERT_FALSE(parse_espectre_command("{\"command_id\":\"x3\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("missing command", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"update_device\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid device label (accepted: a single-line string)", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_device\",\"label\":123}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid device label (accepted: a single-line string)", error.c_str());

  TEST_ASSERT_FALSE(
      parse_espectre_command("{\"command_id\":\"test\",\"command\":\"update_sensing\",\"threshold\":\"abc\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid threshold (accepted: 0.0-1.0)", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"update_sensing\",\"threshold\":1e999}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid threshold (accepted: 0.0-1.0)", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"motion_on_hits\":\"abc\",\"motion_off_hits\":2}", &command, &error, &frontend_ota_protocol()));
  const std::string hit_error = "invalid motion hits (accepted: motion_on_hits and motion_off_hits in " +
                                std::to_string(RUNTIME_MOTION_HITS_MIN) + "-" +
                                std::to_string(RUNTIME_MOTION_HITS_MAX) + ")";
  TEST_ASSERT_EQUAL_STRING(hit_error.c_str(), error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"detector\":\"pca\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid detector (accepted: lightweight and high_accuracy)", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"internal\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid traffic generator mode (accepted: ping, dns, dns_tcp, wifi_raw, and external)", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"udp\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid traffic generator mode (accepted: ping, dns, dns_tcp, wifi_raw, and external)", error.c_str());

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"check_ota\"}", &command, &error, &frontend_ota_protocol()));

  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"start_ota\"}", &command, &error, &frontend_ota_protocol()));

  TEST_ASSERT_FALSE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"start_ota\",\"image_url\":\"https://fw.example/native.bin\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("ota overrides are not supported (manifest_url, image_url, and version are not accepted)",
                           error.c_str());

  TEST_ASSERT_FALSE(
      parse_espectre_command("{\"command_id\":\"test\",\"command\":\"check_ota\",\"manifest_url\":\"\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("ota overrides are not supported (manifest_url, image_url, and version are not accepted)",
                           error.c_str());

  TEST_ASSERT_FALSE(
      parse_espectre_command("{\"command_id\":\"test\",\"command\":\"check_ota\",\"channel\":\"latest\"}", &command, &error, &frontend_ota_protocol()));
  constexpr const char *invalid_channel = "invalid ota channel (accepted: release, preview, and develop)";
  TEST_ASSERT_EQUAL_STRING(invalid_channel, error.c_str());
  error.clear();
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "test", "start_ota", R"({"channel":"latest"})", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING(invalid_channel, error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"device\"}", nullptr, &error, &frontend_ota_protocol()));
}

void test_parse_espectre_command_rejects_oversized_payload_before_json_parsing(void) {
  EspectreCommand command;
  command.command_id = "stale";
  std::string error;
  const std::string oversized(ESPECTRE_COMMAND_MAX_PAYLOAD_SIZE + 1U, 'x');

  TEST_ASSERT_FALSE(parse_espectre_command(oversized, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("command payload exceeds the size limit", error.c_str());
  TEST_ASSERT_TRUE(command.command_id.empty());
}

void test_ota_status_payload_includes_expected_fields(void) {
  EspectreDeviceConfig config;
  config.device_id = 0x000000000000000AULL;

  EspectreOtaStatus status;
  status.state = EspectreOtaState::UPDATE_AVAILABLE;
  status.current_version = "1.0.0";
  status.target_version = "1.1.0";
  status.manifest_url = "https://fw.example/manifest.json";
  status.image_url = "https://fw.example/native.bin";
  status.default_channel = "release";
  status.channel = "preview";
  status.message = "update available";
  status.busy = false;
  status.update_available = true;

  const std::string payload = espectre_ota_status_payload(config, status, 4321);

  TEST_ASSERT_TRUE(payload.find("\"device_id\"") == std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"state\":\"update_available\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"current_version\":\"1.0.0\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"target_version\":\"1.1.0\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"update_available\":true") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"manifest_url\":\"https://fw.example/manifest.json\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"default_channel\":\"release\"") != std::string::npos);
  TEST_ASSERT_TRUE(payload.find("\"channel\":\"preview\"") != std::string::npos);
}

void test_ota_channel_helpers(void) {
  TEST_ASSERT_TRUE(espectre_ota_channel_accepted("release"));
  TEST_ASSERT_TRUE(espectre_ota_channel_accepted("preview"));
  TEST_ASSERT_TRUE(espectre_ota_channel_accepted("develop"));
  TEST_ASSERT_FALSE(espectre_ota_channel_accepted(""));
  TEST_ASSERT_FALSE(espectre_ota_channel_accepted("latest"));
  TEST_ASSERT_EQUAL_STRING(
      "https://github.com/francescopace/espectre/releases/latest/download/firmware-manifest-release.json",
      espectre_ota_manifest_url("native", "esp32c3", "release").c_str());
  const std::string preview_url =
      std::string("https://github.com/francescopace/espectre/releases/download/") +
      ESPECTRE_OTA_RELEASE_TAG_PREVIEW + "/firmware-manifest-preview.json";
  const std::string develop_url =
      std::string("https://github.com/francescopace/espectre/releases/download/") +
      ESPECTRE_OTA_RELEASE_TAG_DEVELOP + "/firmware-manifest-develop.json";
  TEST_ASSERT_EQUAL_STRING(preview_url.c_str(),
                           espectre_ota_manifest_url("native", "esp32c6", "preview").c_str());
  TEST_ASSERT_EQUAL_STRING(develop_url.c_str(),
                           espectre_ota_manifest_url("native", "esp32s3", "develop").c_str());
  TEST_ASSERT_TRUE(espectre_ota_manifest_url("native", "", "preview").empty());
  TEST_ASSERT_TRUE(espectre_ota_manifest_url("native", "esp32c3", "latest").empty());
}

void test_parse_espectre_config_command_updates_supported_fields(void) {
  EspectreDeviceConfig config;
  std::string error;

  TEST_ASSERT_TRUE(parse_espectre_config_command("SET_DEVICE_CONFIG:device_label=Office", &config, &error));

  TEST_ASSERT_EQUAL_STRING("Office", config.device_label.c_str());
}

void test_parse_espectre_config_command_rejects_invalid_inputs(void) {
  EspectreDeviceConfig config;
  std::string error;

  TEST_ASSERT_FALSE(parse_espectre_config_command("BAD_PREFIX:device_label=Office", &config, &error));
  TEST_ASSERT_EQUAL_STRING("invalid prefix", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:device_label", &config, &error));
  TEST_ASSERT_EQUAL_STRING("expected key=value", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:mqtt_port=2883", &config, &error));
  TEST_ASSERT_EQUAL_STRING("invalid config field", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:unsupported=value", &config, &error));
  TEST_ASSERT_EQUAL_STRING("invalid config field", error.c_str());

  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:device_label=test", nullptr, &error));
}

void test_direct_http_request_parses_canonical_message(void) {
  DirectRequest request;
  std::string error;

  TEST_ASSERT_TRUE(parse_direct_http_request(
      "PATCH", "/espectre/v1/sensing", "{\"threshold\":0.42}",
      &request,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(request.command_id.empty());
  TEST_ASSERT_EQUAL_STRING("update_sensing", request.command.c_str());
  TEST_ASSERT_EQUAL_STRING("{\"threshold\":0.42}", request.params.c_str());

  TEST_ASSERT_TRUE(parse_direct_http_request(
      "GET", "/espectre/v1/device", "",
      &request,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("device", request.command.c_str());
  TEST_ASSERT_EQUAL_STRING("{}", request.params.c_str());
}

void test_direct_http_request_separates_framing_from_canonical_validation(void) {
  DirectRequest request;
  std::string error;

  TEST_ASSERT_FALSE(parse_direct_http_request("GET", "/espectre/v1/missing", "", &request, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("unsupported Direct resource or method", error.c_str());
  TEST_ASSERT_FALSE(parse_direct_http_request("PATCH", "/espectre/v1/sensing", "{", &request, &error, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_direct_http_request(
      "PATCH", "/espectre/v1/sensing", "{\"threshold\":0.5,\"threshold\":0.6}",
      &request,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("duplicate JSON object field", error.c_str());
  TEST_ASSERT_TRUE(parse_direct_http_request(
      "PATCH", "/espectre/v1/sensing", "{\"protocol_version\":\"2.0\"}",
      &request,
      &error, &frontend_ota_protocol()));
  EspectreCommand command;
  TEST_ASSERT_FALSE(direct_http_request_to_command(request, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("unknown command parameter", error.c_str());

  TEST_ASSERT_TRUE(parse_direct_http_request(
      "PATCH", "/espectre/v1/sensing", "{\"unexpected\":true}",
      &request,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(direct_http_request_to_command(request, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("unknown command parameter", error.c_str());

  const std::string oversized(ESPECTRE_DIRECT_MAX_REQUEST_SIZE + 1U, 'x');
  TEST_ASSERT_FALSE(parse_direct_http_request("PATCH", "/espectre/v1/sensing", oversized, &request, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("Direct request exceeds the size limit", error.c_str());
  TEST_ASSERT_FALSE(parse_direct_http_request("GET", "/espectre/v1/health", "", nullptr, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("request output is required", error.c_str());
}

void test_canonical_message_builders_and_transport_catalog(void) {
  EspectreDeviceConfig config;
  EspectreCommand command;
  command.command_id = "req-1";
  command.command = "update_sensing";
  TEST_ASSERT_EQUAL_STRING(
      "{\"command_id\":\"req-1\",\"command\":\"update_sensing\",\"threshold\":0.5}",
      espectre_command_request_payload("req-1", "update_sensing", "{\"threshold\":0.5}").c_str());
  TEST_ASSERT_EQUAL_STRING(
      "{\"command_id\":\"req-1\",\"command\":\"update_sensing\",\"accepted\":true,\"code\":\"ok\",\"message\":\"updated\",\"data\":{\"threshold\":0.5}}",
      espectre_command_result_payload(config, command, true, "ok", "updated", "{\"threshold\":0.5}").c_str());
  const std::string messages = espectre_message_catalog_payload();
  TEST_ASSERT_TRUE(messages.find("\"txtvers\":\"1\"") != std::string::npos);
  TEST_ASSERT_TRUE(messages.find("\"protovers\":\"1.0\"") != std::string::npos);
  TEST_ASSERT_TRUE(messages.find("topic_suffix") == std::string::npos);
  const std::string mapping = espectre_transport_mapping_payload();
  TEST_ASSERT_TRUE(mapping.find("\"framing\":\"sse\"") != std::string::npos);
  TEST_ASSERT_TRUE(mapping.find("\"topic_suffix\":\"commands/result\"") != std::string::npos);
  const std::string catalog = espectre_protocol_catalog_payload();
  TEST_ASSERT_TRUE(catalog.find("\"message_model\":") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"transport_mapping\":") != std::string::npos);
}

void test_direct_http_request_reuses_transport_neutral_command_validation(void) {
  DirectRequest request;
  EspectreCommand command;
  std::string error;

  TEST_ASSERT_TRUE(parse_direct_http_request(
      "PATCH", "/espectre/v1/sensing", motion_hit_parameters(RUNTIME_MOTION_HITS_MAX, RUNTIME_MOTION_HITS_MIN),
      &request,
      &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(direct_http_request_to_command(request, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.command_id.empty());
  TEST_ASSERT_EQUAL_STRING("update_sensing", command.command.c_str());
  TEST_ASSERT_EQUAL_UINT8(RUNTIME_MOTION_HITS_MAX, command.motion_on_hits);
  TEST_ASSERT_EQUAL_UINT8(RUNTIME_MOTION_HITS_MIN, command.motion_off_hits);

  request.command = "update_sensing";
  request.params = "{\"threshold\":\"0.5\"}";
  TEST_ASSERT_FALSE(direct_http_request_to_command(request, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("invalid threshold (accepted: 0.0-1.0)", error.c_str());

  request.command = "unknown_method";
  request.params = "{}";
  TEST_ASSERT_TRUE(direct_http_request_to_command(request, &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("unknown_method", command.command.c_str());
}

void test_direct_http_preserves_embedded_nuls_for_canonical_validation(void) {
  const char *params[] = {
      R"({"label":"room\u0000hidden"})",
      R"({"label\u0000hidden":"room"})",
  };
  for (const char *payload : params) {
    DirectRequest request;
    EspectreCommand direct_command;
    EspectreCommand mqtt_command;
    std::string direct_error;
    std::string mqtt_error;
    TEST_ASSERT_TRUE(parse_direct_http_request(
        "PATCH", "/espectre/v1/device", payload, &request, &direct_error, &frontend_ota_protocol()));
    TEST_ASSERT_FALSE(direct_http_request_to_command(request, &direct_command, &direct_error, &frontend_ota_protocol()));
    std::string mqtt_payload = R"({"command_id":"nul-test","command":"update_device",)";
    mqtt_payload += payload + 1;
    TEST_ASSERT_FALSE(parse_espectre_command(mqtt_payload, &mqtt_command, &mqtt_error, &frontend_ota_protocol()));
    TEST_ASSERT_EQUAL_STRING(mqtt_error.c_str(), direct_error.c_str());
  }
}

void test_direct_http_configuration_commands_validate_write_only_fields(void) {
  EspectreCommand command;
  std::string error;

  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "wifi-1",
      "set_wifi_bssid",
      "{\"bssid\":\"E6:FA:C4:20:19:DE\",\"force\":true}",
      &command,
      &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_wifi_bssid);
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", command.wifi_bssid.c_str());
  TEST_ASSERT_TRUE(command.has_wifi_bssid_force);
  TEST_ASSERT_TRUE(command.wifi_bssid_force);

  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "mqtt-1",
      "update_mqtt",
      "{\"scheme\":\"mqtt\",\"host\":\"homeassistant.local\",\"port\":1883,\"username\":\"mqtt\",\"password\":\"secret\"}",
      &command,
      &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_mqtt_scheme);
  TEST_ASSERT_EQUAL_STRING("mqtt", command.mqtt_scheme.c_str());
  TEST_ASSERT_EQUAL_STRING("homeassistant.local", command.mqtt_host.c_str());
  TEST_ASSERT_EQUAL(1883U, command.mqtt_port);
  TEST_ASSERT_EQUAL_STRING("mqtt", command.mqtt_username.c_str());
  TEST_ASSERT_TRUE(command.has_mqtt_password);

  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "wifi-bad", "set_wifi_bssid", "{\"bssid\":\"not-a-bssid\"}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "wifi-force-bad", "set_wifi_bssid",
      "{\"bssid\":\"E6:FA:C4:20:19:DE\",\"force\":\"true\"}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "wifi-credentials", "set_wifi_bssid", "{\"ssid\":\"Lab\",\"password\":\"secret\"}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "wifi-band", "set_wifi_bssid", "{\"bssid\":\"\",\"band_policy\":\"auto\"}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "clear-bssid", "clear_wifi_bssid", "{}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "clear-bssid-bad", "clear_wifi_bssid", "{\"bssid\":\"E6:FA:C4:20:19:DE\"}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "clear-wifi", "clear_wifi_config", "{}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "clear-wifi-bad", "clear_wifi_config", "{\"ssid\":\"Lab\"}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "mqtt-missing-scheme", "update_mqtt", "{\"host\":\"homeassistant.local\",\"port\":1883}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "mqtt-missing-port", "update_mqtt", "{\"scheme\":\"mqtt\",\"host\":\"homeassistant.local\"}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "mqtt-bad-scheme", "update_mqtt", "{\"scheme\":\"ws\",\"host\":\"broker.local\",\"port\":80}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "mqtt-bad-host", "update_mqtt",
      "{\"scheme\":\"mqtts\",\"host\":\"mqtts://broker.example.com\",\"port\":8883}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "mqtt-bad-port", "update_mqtt", "{\"scheme\":\"mqtt\",\"host\":\"homeassistant.local\",\"port\":0}",
      &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(parse_espectre_command_request("clear-2", "clear_mqtt", "{}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
}

void test_direct_http_read_and_sensing_methods_map_to_shared_commands(void) {
  const char *methods[] = {
      "capabilities", "device", "health", "sensing", "diagnostics", "ota", "wifi_access_points"};
  for (const char *method : methods) {
    EspectreCommand command;
    std::string error;
    TEST_ASSERT_TRUE(parse_espectre_command_request("direct-read", method, "{}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
    TEST_ASSERT_EQUAL_STRING(method, command.command.c_str());
    TEST_ASSERT_EQUAL_STRING("direct-read", command.command_id.c_str());
  }

  EspectreCommand command;
  std::string error;
  TEST_ASSERT_TRUE(
      parse_espectre_command_request("direct-sensing", "update_sensing", "{\"enabled\":true}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_sensing_enabled);
  TEST_ASSERT_TRUE(command.sensing_enabled);

  TEST_ASSERT_TRUE(parse_espectre_command_request("legacy", "start_sensing", "{}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("start_sensing", command.command.c_str());
  TEST_ASSERT_FALSE(parse_espectre_command_request(
      "extra", "update_sensing", "{\"enabled\":true,\"unexpected\":1}", &command, &error, ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("unknown command parameter", error.c_str());
}

void test_espectre_protocol_parses_config_and_rejects_bad_commands(void) {
  EspectreDeviceConfig config;
  std::string error;
  TEST_ASSERT_TRUE(parse_espectre_config_command("SET_DEVICE_CONFIG:device_label=Living Room", &config, &error));
  TEST_ASSERT_EQUAL_STRING("Living Room", config.device_label.c_str());
  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:device_id=manual", &config, &error));
  TEST_ASSERT_FALSE(parse_espectre_config_command("SET_DEVICE_CONFIG:mqtt_port=1884", &config, &error));

  EspectreCommand command;
  TEST_ASSERT_TRUE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"update_sensing\",\"threshold\":0.325}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_EQUAL_STRING("update_sensing", command.command.c_str());
  TEST_ASSERT_TRUE(command.has_threshold);
  TEST_ASSERT_EQUAL_FLOAT(0.325f, command.threshold);
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"motion_on_hits\":6,\"motion_off_hits\":4}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_motion_hits);
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"external\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_traffic_generator_mode);
  TEST_ASSERT_TRUE(parse_espectre_command(
      "{\"command_id\":\"test\",\"command\":\"update_sensing\",\"traffic_generator_mode\":\"dns_tcp\"}", &command, &error, &frontend_ota_protocol()));
  TEST_ASSERT_TRUE(command.has_traffic_generator_mode);
  TEST_ASSERT_FALSE(parse_espectre_command("{\"command_id\":\"test\",\"command\":\"update_sensing\",\"threshold\":\"bad\"}", &command, &error, &frontend_ota_protocol()));
}

void test_protocol_json_writers_and_extractors_cover_edge_cases(void) {
  append_json_string(nullptr, "ignored");
  std::string json;
  append_json_string(&json, nullptr);
  TEST_ASSERT_EQUAL_STRING("\"\"", json.c_str());

  json.clear();
  append_json_string(&json, "quote\" slash\\ line\nreturn\rtab\t");
  TEST_ASSERT_EQUAL_STRING("\"quote\\\" slash\\\\ line\\nreturn\\rtab\\t\"", json.c_str());

  append_json_pair(nullptr, "ignored", "ignored");
  json = "{";
  append_json_pair(&json, "first", "one", true);
  append_json_pair(&json, "second", "two");
  json += "}";
  TEST_ASSERT_EQUAL_STRING("{\"first\":\"one\",\"second\":\"two\"}", json.c_str());

  TEST_ASSERT_FALSE(has_json_key(json, nullptr));
  TEST_ASSERT_FALSE(has_json_key(json, ""));
  TEST_ASSERT_FALSE(has_json_key("{\"first\"}", "first"));
  TEST_ASSERT_TRUE(has_json_key(json, "second"));

  TEST_ASSERT_TRUE(extract_json_string(json, nullptr).empty());
  TEST_ASSERT_TRUE(extract_json_string(json, "missing").empty());
  TEST_ASSERT_TRUE(extract_json_string("{\"key\"}", "key").empty());
  TEST_ASSERT_TRUE(extract_json_string("{\"key\":null}", "key").empty());
  TEST_ASSERT_TRUE(extract_json_string("{\"key\":\"unterminated}", "key").empty());
  TEST_ASSERT_EQUAL_STRING("escaped\"value",
                           extract_json_string("{\"key\":\"escaped\\\"value\"}", "key").c_str());

  TEST_ASSERT_TRUE(extract_json_number_token(json, nullptr).empty());
  TEST_ASSERT_TRUE(extract_json_number_token(json, "missing").empty());
  TEST_ASSERT_TRUE(extract_json_number_token("{\"number\"}", "number").empty());
  TEST_ASSERT_TRUE(extract_json_number_token("{\"number\":   }", "number").empty());
  TEST_ASSERT_EQUAL_STRING("-1.25e+3",
                           extract_json_number_token("{\"number\": -1.25e+3}", "number").c_str());
}

void test_protocol_json_url_encoding_validates_tokens(void) {
  std::string decoded;
  std::string error;
  TEST_ASSERT_FALSE(decode_urlencoded_component("value", nullptr, &error));
  TEST_ASSERT_EQUAL_STRING("decoded output is required", error.c_str());
  TEST_ASSERT_TRUE(decode_urlencoded_component("hello+world%21%af%AF", &decoded, &error));
  TEST_ASSERT_EQUAL_STRING("hello world!\xAF\xAF", decoded.c_str());
  TEST_ASSERT_EQUAL_STRING("AZaz09-_.~%20%2F%2B", encode_urlencoded_component("AZaz09-_.~ /+").c_str());

  TEST_ASSERT_FALSE(decode_urlencoded_component("%", &decoded, &error));
  TEST_ASSERT_EQUAL_STRING("truncated escape sequence", error.c_str());
  TEST_ASSERT_FALSE(decode_urlencoded_component("%GG", &decoded, &error));
  TEST_ASSERT_EQUAL_STRING("invalid escape sequence", error.c_str());

  std::vector<std::pair<std::string, std::string>> pairs;
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("a=b", nullptr, &error));
  TEST_ASSERT_EQUAL_STRING("pairs output is required", error.c_str());
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("", &pairs, &error));
  TEST_ASSERT_EQUAL_STRING("missing payload", error.c_str());
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("a=b&&c=d", &pairs, &error));
  TEST_ASSERT_EQUAL_STRING("empty key-value token", error.c_str());
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("missing", &pairs, &error));
  TEST_ASSERT_EQUAL_STRING("invalid key-value token", error.c_str());
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("=value", &pairs, &error));
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("bad%GG=value", &pairs, &error));
  TEST_ASSERT_FALSE(parse_urlencoded_key_value_pairs("key=bad%GG", &pairs, &error));
  TEST_ASSERT_TRUE(parse_urlencoded_key_value_pairs("name=Living+Room&empty=&encoded=%2Fapi", &pairs, &error));
  TEST_ASSERT_EQUAL(3U, pairs.size());
  TEST_ASSERT_EQUAL_STRING("Living Room", pairs[0].second.c_str());
  TEST_ASSERT_EQUAL_STRING("", pairs[1].second.c_str());
  TEST_ASSERT_EQUAL_STRING("/api", pairs[2].second.c_str());
}

void test_protocol_json_object_parser_decodes_every_value_type(void) {
  const std::string payload =
      " { \"text\":\"quote\\\" slash\\/ backslash\\\\ controls\\b\\f\\n\\r\\t\","
      "\"ascii\":\"\\u0041\",\"two_byte\":\"\\u00A2\",\"three_byte\":\"\\u20AC\","
      "\"four_byte\":\"\\uD83D\\uDE00\",\"number\":-12.5e+2,\"truth\":true,"
      "\"lie\":false,\"nothing\":null,\"object\":{\"nested\":1},\"array\":[1,\"two\",{}] } ";
  std::vector<JsonObjectField> fields;
  std::string error;
  TEST_ASSERT_TRUE(parse_json_object_fields(payload, &fields, &error));
  TEST_ASSERT_EQUAL(11U, fields.size());
  TEST_ASSERT_TRUE(find_json_object_field(fields, nullptr) == nullptr);
  TEST_ASSERT_TRUE(find_json_object_field(fields, "missing") == nullptr);

  const JsonObjectField *text = find_json_object_field(fields, "text");
  TEST_ASSERT_TRUE(text != nullptr);
  TEST_ASSERT_TRUE(text->type == JsonValueType::STRING);
  TEST_ASSERT_EQUAL_STRING("quote\" slash/ backslash\\ controls\b\f\n\r\t", text->value.c_str());
  TEST_ASSERT_EQUAL_STRING("A", find_json_object_field(fields, "ascii")->value.c_str());
  TEST_ASSERT_EQUAL_STRING("\xC2\xA2", find_json_object_field(fields, "two_byte")->value.c_str());
  TEST_ASSERT_EQUAL_STRING("\xE2\x82\xAC", find_json_object_field(fields, "three_byte")->value.c_str());
  TEST_ASSERT_EQUAL_STRING("\xF0\x9F\x98\x80", find_json_object_field(fields, "four_byte")->value.c_str());
  TEST_ASSERT_TRUE(find_json_object_field(fields, "number")->type == JsonValueType::NUMBER);
  TEST_ASSERT_EQUAL_STRING("-12.5e+2", find_json_object_field(fields, "number")->value.c_str());
  TEST_ASSERT_TRUE(find_json_object_field(fields, "truth")->type == JsonValueType::BOOLEAN);
  TEST_ASSERT_TRUE(find_json_object_field(fields, "nothing")->type == JsonValueType::NULL_VALUE);
  TEST_ASSERT_TRUE(find_json_object_field(fields, "object")->type == JsonValueType::OBJECT);
  TEST_ASSERT_TRUE(find_json_object_field(fields, "array")->type == JsonValueType::ARRAY);
}

class TestJsonInput : public JsonInput {
 public:
  explicit TestJsonInput(const std::string &text) : text_(text) {}
  size_t size() const override { return text_.size(); }
  char operator[](size_t offset) const override {
    TEST_ASSERT_TRUE(offset < text_.size());
    return text_[offset];
  }
 private:
  const std::string &text_;
};

void test_protocol_json_views_preserve_ranges_and_decoding(void) {
  const std::string text = R"(prefix [{"text":"A\uD83D\uDE00","nested":{"ignored":true}},{"text":"second"}] suffix)";
  TestJsonInput input(text);
  const size_t offset = text.find('[');
  const size_t length = text.rfind(']') + 1U - offset;
  std::vector<std::vector<JsonFieldView>> objects;
  std::string error;
  TEST_ASSERT_TRUE(parse_json_array_object_views(input, offset, length, &objects, &error));
  TEST_ASSERT_EQUAL(2U, objects.size());
  TEST_ASSERT_EQUAL(2U, objects[0].size());
  std::string decoded;
  const auto &field = objects[0][0];
  TEST_ASSERT_TRUE(parse_json_string_value(input, offset + field.begin, field.length, &decoded, &error));
  TEST_ASSERT_EQUAL_STRING("A\xF0\x9F\x98\x80", decoded.c_str());
  const auto &nested = objects[0][1];
  std::vector<JsonFieldView> fields;
  TEST_ASSERT_TRUE(parse_json_object_views(input, offset + nested.begin, nested.length, &fields, &error));
  TEST_ASSERT_EQUAL_STRING("ignored", fields[0].name.c_str());
  TEST_ASSERT_TRUE(fields[0].type == JsonValueType::BOOLEAN);
  TEST_ASSERT_FALSE(parse_json_object_views(input, input.size() + 1U, 0U, &fields, &error));
  TEST_ASSERT_FALSE(parse_json_object_views(input, 0U, input.size() + 1U, &fields, &error));
  TEST_ASSERT_FALSE(parse_json_object_views(input, 0U, input.size(), nullptr, &error));
  TEST_ASSERT_FALSE(parse_json_array_object_views(input, offset, length, nullptr, &error));
  TEST_ASSERT_FALSE(parse_json_string_value(input, offset + field.begin, field.length, nullptr, &error));
}

void test_protocol_json_object_parser_rejects_invalid_documents(void) {
  std::vector<JsonObjectField> fields;
  std::string error;
  const auto rejects = [&fields, &error](const std::string &payload) {
    error.clear();
    const bool rejected_string = !parse_json_object_fields(payload, &fields, &error) && !error.empty();
    error.clear();
    std::vector<JsonFieldView> views;
    TestJsonInput input(payload);
    return rejected_string && !parse_json_object_views(input, 0U, input.size(), &views, &error) && !error.empty();
  };

  TEST_ASSERT_FALSE(parse_json_object_fields("{}", nullptr, &error));
  TEST_ASSERT_TRUE(rejects("[]"));
  TEST_ASSERT_TRUE(rejects("{} trailing"));
  TEST_ASSERT_TRUE(rejects("{invalid:1}"));
  TEST_ASSERT_TRUE(rejects("{\"key\" 1}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":?}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1 \"other\":2}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1,}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1,\"key\":2}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"line\nfeed\"}"));
  TEST_ASSERT_TRUE(rejects(std::string("{\"key\":\"trailing") + "\\"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"\\x\"}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"\\u12G4\"}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"\\uD800\"}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"\\uD800\\u0041\"}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":\"\\uDC00\"}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":01}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":-}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1.}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1e}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":1e+}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":tru}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":nul}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":[1 2]}"));
  TEST_ASSERT_TRUE(rejects("{\"key\":[1,]}"));

  std::string nested = "{\"key\":";
  nested.append(18U, '[');
  nested += "0";
  nested.append(18U, ']');
  nested += "}";
  TEST_ASSERT_TRUE(rejects(nested));
}

void test_diagnostic_rates_preserve_six_significant_digits(void) {
  RuntimeDiagnosticsSample sample;
  const std::pair<float, const char *> cases[] = {
      {0.0f, "0"}, {-0.0f, "-0"}, {100.0f, "100"}, {99.875f, "99.875"},
      {123456.75f, "123457"}, {999999.0f, "999999"}, {1000000.0f, "1e+06"},
      {std::numeric_limits<float>::infinity(), "null"},
  };
  for (const auto &[rate, expected] : cases) {
    sample.generator_pps = rate;
    const auto value = runtime_diagnostic_value("generator_pps", &sample, {});
    TEST_ASSERT_EQUAL_STRING(expected, value.c_str());
  }
}

void test_diagnostics_selection_catalog_and_transport_parity(void) {
  size_t reads = 0;
  const auto value = [&](const char *key) {
    ++reads;
    return std::string(std::strcmp(key, "wifi_rssi_dbm") == 0 ? "null" : "7");
  };
  const auto catalog = diagnostic_response({}, 1U, value);
  TEST_ASSERT_EQUAL(0, reads);
  TEST_ASSERT_TRUE(catalog.find("\"name\":\"direct_http.send_failures\"") != std::string::npos);
  TEST_ASSERT_TRUE(catalog.find("\"type\":\"integer\",\"unit\":\"ms\"") != std::string::npos);
  const auto selected = diagnostic_response({"wifi_rssi_dbm", "direct_http.send_failures"}, 1U, value);
  TEST_ASSERT_EQUAL_STRING("{\"timestamp_ms\":7,\"uptime\":7,\"wifi_rssi_dbm\":null,\"direct_http\":{\"send_failures\":7}}", selected.c_str());
  TEST_ASSERT_EQUAL(4, reads);
  const auto group = diagnostic_response({"direct_http", "direct_http.send_failures"}, 1U, value);
  std::vector<JsonObjectField> decoded;
  TEST_ASSERT_TRUE(parse_json_object_fields(group, &decoded));
  TEST_ASSERT_EQUAL(3, decoded.size());
  TEST_ASSERT_TRUE(parse_json_object_fields(diagnostic_response({"*"}, 1U, value), &decoded));
  TEST_ASSERT_TRUE(decoded.size() > 20U);
  TEST_ASSERT_FALSE(validate_diagnostic_fields({"*", "uptime"}));
  TEST_ASSERT_FALSE(validate_diagnostic_fields({"missing"}));
  TEST_ASSERT_FALSE(validate_diagnostic_fields({"mqtt"}, 4U));
  DirectRequest direct;
  EspectreCommand http, mqtt;
  std::string error;
  const std::string selection = R"({"fields":["wifi_rssi_dbm","direct_http.send_failures"]})";
  TEST_ASSERT_TRUE(parse_direct_http_request("GET", "/espectre/v1/diagnostics?fields=%5B%22wifi_rssi_dbm%22%2C%22direct_http.send_failures%22%5D", "", &direct, &error));
  TEST_ASSERT_TRUE(direct_http_request_to_command(direct, &http, &error));
  TEST_ASSERT_TRUE(parse_espectre_command_request("", "read_diagnostics", selection, &mqtt, &error));
  TEST_ASSERT_TRUE(http.diagnostic_fields == mqtt.diagnostic_fields);
  for (const char *bad : {R"({"fields":null})", R"({"fields":"*"})", R"({"fields":[1]})", R"({"fields":["missing"]})", R"({"fields":["*","uptime"]})", R"({"fields":["uptime\u0000"]})", R"({"fields":[],"fields":[]})"}) {
    TEST_ASSERT_FALSE(parse_espectre_command_request("", "read_diagnostics", bad, &mqtt, &error));
  }
  TEST_ASSERT_TRUE(parse_espectre_command_request("", "read_diagnostics", R"({"fields":[]})", &mqtt, &error));
  TEST_ASSERT_TRUE(mqtt.diagnostic_fields.empty());
  TEST_ASSERT_FALSE(parse_direct_http_request("GET", "/espectre/v1/diagnostics?fields=[]&fields=[]", "", &direct, &error));
  TEST_ASSERT_FALSE(parse_direct_http_request("GET", "/espectre/v1/diagnostics?fields=[]", "{}", &direct, &error));
}

void test_update_sensing_reports_fields_applied_before_a_rejection(void) {
  EspectreCapabilityProfile capabilities;
  capabilities.set(EspectreDirectMethod::SET_DETECTOR);
  capabilities.set(EspectreDirectMethod::SET_THRESHOLD);
  capabilities.set(EspectreDirectMethod::SET_MOTION_HITS);
  EspectreCommand command;
  std::string error;
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "partial", "update_sensing",
      R"({"detector":"high_accuracy","threshold":0.5,"motion_on_hits":3,"motion_off_hits":2})",
      &command, &error));

  int detector_calls = 0;
  int motion_hits_calls = 0;
  const FrontendCommandEngine engine;
  const auto run = [&](bool threshold_accepted) {
    return engine.execute(
        command, FrontendCommandContext{}, capabilities, {}, {},
        [threshold_accepted](float, std::string *) { return threshold_accepted; },
        [&](uint8_t, uint8_t, std::string *) { return ++motion_hits_calls > 0; },
        {},
        [&](DetectionAlgorithm, std::string *) { return ++detector_calls > 0; });
  };

  const FrontendCommandResult rejected = run(false);
  TEST_ASSERT_FALSE(rejected.accepted);
  TEST_ASSERT_EQUAL_STRING("unavailable", rejected.code.c_str());
  TEST_ASSERT_EQUAL(1, detector_calls);
  TEST_ASSERT_EQUAL(0, motion_hits_calls);
  TEST_ASSERT_TRUE(rejected.changes == FrontendCommandChange::SENSING);

  const FrontendCommandResult accepted = run(true);
  TEST_ASSERT_TRUE(accepted.accepted);
  TEST_ASSERT_EQUAL(1, motion_hits_calls);
  TEST_ASSERT_TRUE(accepted.changes == FrontendCommandChange::SENSING);
}

void test_update_sensing_rejection_without_applied_fields_reports_no_change(void) {
  EspectreCapabilityProfile capabilities;
  capabilities.set(EspectreDirectMethod::SET_DETECTOR);
  EspectreCommand command;
  std::string error;
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "rejected", "update_sensing", R"({"detector":"high_accuracy"})", &command, &error));
  const FrontendCommandEngine engine;
  const FrontendCommandResult result = engine.execute(
      command, FrontendCommandContext{}, capabilities, {}, {}, {}, {}, {},
      [](DetectionAlgorithm, std::string *) { return false; });
  TEST_ASSERT_FALSE(result.accepted);
  TEST_ASSERT_TRUE(result.changes == FrontendCommandChange::NONE);
}

void test_update_sensing_preflight_rejects_the_whole_request(void) {
  EspectreCapabilityProfile capabilities;
  capabilities.set(EspectreDirectMethod::SET_DETECTOR);
  capabilities.set(EspectreDirectMethod::SET_TRAFFIC_GENERATOR_MODE);
  EspectreCommand command;
  std::string error;
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "preflight", "update_sensing", R"({"detector":"high_accuracy","traffic_generator_mode":"wifi_raw"})",
      &command, &error));

  int applied = 0;
  RuntimeControlUpdate seen;
  const FrontendCommandEngine engine;
  const FrontendCommandResult result = engine.execute(
      command, FrontendCommandContext{}, capabilities, {}, {}, {}, {},
      [&](TrafficGeneratorMode, std::string *) { return ++applied > 0; },
      [&](DetectionAlgorithm, std::string *) { return ++applied > 0; },
      {}, {}, {}, {},
      [&](const RuntimeControlUpdate &update, std::string *message) {
        seen = update;
        *message = "wifi_raw is not available here";
        return false;
      });
  TEST_ASSERT_FALSE(result.accepted);
  TEST_ASSERT_EQUAL_STRING("invalid_params", result.code.c_str());
  TEST_ASSERT_EQUAL_STRING("wifi_raw is not available here", result.message.c_str());
  TEST_ASSERT_EQUAL(0, applied);
  TEST_ASSERT_TRUE(result.changes == FrontendCommandChange::NONE);
  TEST_ASSERT_TRUE(seen.has_detection_algorithm);
  TEST_ASSERT_TRUE(seen.detection_algorithm == DetectionAlgorithm::HIGH_ACCURACY);
  TEST_ASSERT_TRUE(seen.has_traffic_generator_mode);
  TEST_ASSERT_TRUE(seen.traffic_generator_mode == TrafficGeneratorMode::WIFI_RAW);
  TEST_ASSERT_FALSE(seen.has_threshold);
}

void test_update_sensing_rejects_unadvertised_fields_as_unsupported(void) {
  EspectreCommand command;
  std::string error;
  TEST_ASSERT_TRUE(parse_espectre_command_request(
      "unsupported", "update_sensing", R"({"threshold":0.5})", &command, &error));
  const FrontendCommandEngine engine;
  const FrontendCommandResult result = engine.execute(
      command, FrontendCommandContext{}, EspectreCapabilityProfile{}, {}, {},
      [](float, std::string *) { return true; });
  TEST_ASSERT_FALSE(result.accepted);
  TEST_ASSERT_EQUAL_STRING("unsupported", result.code.c_str());
  TEST_ASSERT_TRUE(result.changes == FrontendCommandChange::NONE);
}

namespace {

struct EngineCase {
  const char *command;
  EspectreDirectMethod method;
};

constexpr EngineCase kReadCases[] = {
    {"capabilities", EspectreDirectMethod::CAPABILITIES},
    {"device", EspectreDirectMethod::INFO},
    {"health", EspectreDirectMethod::STATUS},
    {"sensing", EspectreDirectMethod::CONFIG},
    {"wifi", EspectreDirectMethod::CONFIG},
    {"mqtt", EspectreDirectMethod::CONFIG},
    {"read_diagnostics", EspectreDirectMethod::DIAGNOSTICS},
    {"wifi_access_points", EspectreDirectMethod::WIFI_ACCESS_POINTS},
};

constexpr EngineCase kWifiCases[] = {
    {"scan_wifi", EspectreDirectMethod::SCAN_WIFI_ACCESS_POINTS},
    {"set_wifi_bssid", EspectreDirectMethod::SET_WIFI_BSSID},
    {"clear_wifi_bssid", EspectreDirectMethod::CLEAR_WIFI_BSSID},
    {"clear_wifi_credentials", EspectreDirectMethod::CLEAR_WIFI_CONFIG},
};

EspectreCommand engine_command(const char *name) {
  EspectreCommand command;
  command.command = name;
  return command;
}

EspectreCapabilityProfile engine_capabilities(EspectreDirectMethod method) {
  EspectreCapabilityProfile capabilities;
  capabilities.set(method);
  return capabilities;
}

}  // namespace

void test_engine_read_commands_require_the_matching_capability_and_a_payload(void) {
  const FrontendCommandEngine engine;
  const FrontendReadPayloadCallback payload = [](const EspectreCommand &) { return std::string("{\"ok\":true}"); };
  const FrontendReadPayloadCallback empty = [](const EspectreCommand &) { return std::string(); };
  for (const EngineCase &item : kReadCases) {
    const EspectreCommand command = engine_command(item.command);
    const EspectreCapabilityProfile advertised = engine_capabilities(item.method);

    const auto unadvertised = engine.execute(command, {}, EspectreCapabilityProfile{}, payload);
    TEST_ASSERT_FALSE_MESSAGE(unadvertised.accepted, item.command);
    TEST_ASSERT_TRUE_MESSAGE(unadvertised.code == "unsupported", item.command);

    const auto no_provider = engine.execute(command, {}, advertised, {});
    TEST_ASSERT_TRUE_MESSAGE(no_provider.code == "unsupported", item.command);

    const auto unavailable = engine.execute(command, {}, advertised, empty);
    TEST_ASSERT_FALSE_MESSAGE(unavailable.accepted, item.command);
    TEST_ASSERT_TRUE_MESSAGE(unavailable.code == "unavailable", item.command);

    const auto accepted = engine.execute(command, {}, advertised, payload);
    TEST_ASSERT_TRUE_MESSAGE(accepted.accepted, item.command);
    TEST_ASSERT_TRUE_MESSAGE(accepted.code == "ok", item.command);
    TEST_ASSERT_TRUE_MESSAGE(accepted.data_json == "{\"ok\":true}", item.command);
    TEST_ASSERT_TRUE_MESSAGE(accepted.changes == FrontendCommandChange::NONE, item.command);
  }
}

void test_engine_wifi_commands_flag_wifi_changes_except_a_scan(void) {
  const FrontendCommandEngine engine;
  for (const EngineCase &item : kWifiCases) {
    const EspectreCommand command = engine_command(item.command);
    const EspectreCapabilityProfile advertised = engine_capabilities(item.method);
    const bool is_scan = std::strcmp(item.command, "scan_wifi") == 0;

    const auto unadvertised = engine.execute(
        command, {}, EspectreCapabilityProfile{}, {}, {}, {}, {}, {}, {}, {},
        [](const EspectreCommand &, std::string *) { return true; });
    TEST_ASSERT_TRUE_MESSAGE(unadvertised.code == "unsupported", item.command);
    const auto no_callback = engine.execute(command, {}, advertised, {});
    TEST_ASSERT_TRUE_MESSAGE(no_callback.code == "unsupported", item.command);

    const auto accepted = engine.execute(
        command, {}, advertised, {}, {}, {}, {}, {}, {}, {},
        [](const EspectreCommand &, std::string *) { return true; });
    TEST_ASSERT_TRUE_MESSAGE(accepted.accepted, item.command);
    TEST_ASSERT_FALSE_MESSAGE(accepted.message.empty(), item.command);
    TEST_ASSERT_TRUE_MESSAGE(
        accepted.changes == (is_scan ? FrontendCommandChange::NONE : FrontendCommandChange::WIFI), item.command);

    const auto rejected = engine.execute(
        command, {}, advertised, {}, {}, {}, {}, {}, {}, {},
        [](const EspectreCommand &, std::string *message) {
          *message = "radio busy";
          return false;
        });
    TEST_ASSERT_FALSE_MESSAGE(rejected.accepted, item.command);
    TEST_ASSERT_TRUE_MESSAGE(rejected.code == "unavailable", item.command);
    TEST_ASSERT_TRUE_MESSAGE(rejected.message == "radio busy", item.command);
    TEST_ASSERT_TRUE_MESSAGE(rejected.changes == FrontendCommandChange::NONE, item.command);
  }
}

void test_engine_label_mqtt_and_recalibrate_commands_report_their_outcome(void) {
  const FrontendCommandEngine engine;
  const EspectreCommand label = engine_command("update_device");
  const EspectreCommand update_mqtt = engine_command("update_mqtt");
  const EspectreCommand clear_mqtt = engine_command("clear_mqtt");
  const EspectreCommand recalibrate = engine_command("recalibrate");
  const auto accept_label = [](const std::string &, std::string *) { return true; };
  const auto reject_label = [](const std::string &, std::string *) { return false; };

  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(label, {}, EspectreCapabilityProfile{}, {}, accept_label).code.c_str());
  const auto label_cap = engine_capabilities(EspectreDirectMethod::SET_DEVICE_LABEL);
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(label, {}, label_cap, {}).code.c_str());
  const auto label_ok = engine.execute(label, {}, label_cap, {}, accept_label);
  TEST_ASSERT_TRUE(label_ok.accepted);
  TEST_ASSERT_TRUE(label_ok.changes == FrontendCommandChange::DEVICE);
  const auto label_no = engine.execute(label, {}, label_cap, {}, reject_label);
  TEST_ASSERT_EQUAL_STRING("unavailable", label_no.code.c_str());
  TEST_ASSERT_TRUE(label_no.changes == FrontendCommandChange::NONE);

  const FrontendMqttConfigCallback accept_mqtt = [](const EspectreCommand &, bool, std::string *) { return true; };
  const FrontendMqttConfigCallback reject_mqtt = [](const EspectreCommand &, bool, std::string *) { return false; };
  bool cleared = false;
  const FrontendMqttConfigCallback record_mqtt = [&cleared](const EspectreCommand &, bool clear, std::string *) {
    cleared = clear;
    return true;
  };
  const auto set_cap = engine_capabilities(EspectreDirectMethod::SET_MQTT_CONFIG);
  const auto clear_cap = engine_capabilities(EspectreDirectMethod::CLEAR_MQTT_CONFIG);
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(update_mqtt, {}, clear_cap, {}, {}, {}, {}, {}, {}, {}, {}, accept_mqtt).code.c_str());
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(clear_mqtt, {}, set_cap, {}, {}, {}, {}, {}, {}, {}, {}, accept_mqtt).code.c_str());
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(update_mqtt, {}, set_cap, {}).code.c_str());
  const auto mqtt_ok = engine.execute(update_mqtt, {}, set_cap, {}, {}, {}, {}, {}, {}, {}, {}, record_mqtt);
  TEST_ASSERT_TRUE(mqtt_ok.accepted);
  TEST_ASSERT_FALSE(cleared);
  TEST_ASSERT_TRUE(mqtt_ok.changes == FrontendCommandChange::MQTT);
  TEST_ASSERT_TRUE(engine.execute(clear_mqtt, {}, clear_cap, {}, {}, {}, {}, {}, {}, {}, {}, record_mqtt).accepted);
  TEST_ASSERT_TRUE(cleared);
  const auto mqtt_no = engine.execute(update_mqtt, {}, set_cap, {}, {}, {}, {}, {}, {}, {}, {}, reject_mqtt);
  TEST_ASSERT_EQUAL_STRING("unavailable", mqtt_no.code.c_str());
  TEST_ASSERT_TRUE(mqtt_no.changes == FrontendCommandChange::NONE);

  const auto recal_cap = engine_capabilities(EspectreDirectMethod::RECALIBRATE);
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(recalibrate, {}, EspectreCapabilityProfile{}, {}).code.c_str());
  TEST_ASSERT_EQUAL_STRING("unsupported", engine.execute(recalibrate, {}, recal_cap, {}).code.c_str());
  const auto recal_ok = engine.execute(recalibrate, {}, recal_cap, {}, {}, {}, {}, {}, {},
                                       [](std::string *) { return true; });
  TEST_ASSERT_TRUE(recal_ok.accepted);
  TEST_ASSERT_TRUE(recal_ok.changes == FrontendCommandChange::SENSING);
  const auto recal_busy = engine.execute(recalibrate, {}, recal_cap, {}, {}, {}, {}, {}, {},
                                         [](std::string *) { return false; });
  TEST_ASSERT_EQUAL_STRING("busy", recal_busy.code.c_str());
  TEST_ASSERT_TRUE(recal_busy.changes == FrontendCommandChange::NONE);
}

void test_engine_rejects_unknown_commands_and_commands_forbidden_over_mqtt(void) {
  const FrontendCommandEngine engine;
  EspectreCapabilityProfile everything;
  for (size_t index = 0; index < static_cast<size_t>(EspectreDirectMethod::COUNT); ++index) {
    everything.set(static_cast<EspectreDirectMethod>(index));
  }
  const FrontendReadPayloadCallback payload = [](const EspectreCommand &) { return std::string("{}"); };

  TEST_ASSERT_EQUAL_STRING("unsupported",
                           engine.execute(engine_command("reboot"), {}, everything, payload).code.c_str());

  FrontendCommandContext mqtt;
  mqtt.origin = FrontendCommandOrigin::MQTT;
  for (const char *name : {"capabilities", "device", "wifi", "update_mqtt", "scan_wifi", "clear_mqtt"}) {
    const auto result = engine.execute(engine_command(name), mqtt, everything, payload);
    TEST_ASSERT_FALSE_MESSAGE(result.accepted, name);
    TEST_ASSERT_TRUE_MESSAGE(result.code == "forbidden", name);
  }
  TEST_ASSERT_TRUE(engine.execute(engine_command("read_diagnostics"), mqtt, everything, payload).accepted);
}

void test_raw_target_validation_is_shared_by_direct_and_mqtt(void) {
  for (const char *target : {"auto", "10:B4:1D:E8:EC:00", "", "AUTO", "00:00:00:00:00:00",
                           "ff:ff:ff:ff:ff:ff", "01:22:33:44:55:66", "10:b4:1d:e8:ec:00x"}) {
    const bool valid = std::string(target) == "auto" || std::string(target) == "10:B4:1D:E8:EC:00";
    const std::string field = std::string("\"traffic_generator_target_mac\":\"") + target + "\"";
    EspectreCommand direct, mqtt;
    std::string error;
    TEST_ASSERT_EQUAL(valid, parse_espectre_command_request("raw", "update_sensing", "{" + field + "}", &direct, &error));
    TEST_ASSERT_EQUAL(valid, parse_espectre_command("{\"command_id\":\"raw\",\"command\":\"update_sensing\"," + field + "}", &mqtt, &error));
    if (valid) {
      TEST_ASSERT_TRUE(direct.has_traffic_generator_target_mac && mqtt.has_traffic_generator_target_mac);
      const char *canonical = std::string(target) != "auto" ? "10:b4:1d:e8:ec:00" : target;
      TEST_ASSERT_EQUAL_STRING(canonical, direct.traffic_generator_target_mac.c_str());
      TEST_ASSERT_EQUAL_STRING(canonical, mqtt.traffic_generator_target_mac.c_str());
    }
  }
  EspectreCapabilityProfile profile;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"traffic_generator_target_mac\"") == std::string::npos);
  profile.set(EspectreDirectMethod::SET_TRAFFIC_GENERATOR_TARGET_MAC);
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"traffic_generator_target_mac\":true") != std::string::npos);
}

static std::string motion_hit_limits(unsigned max) {
  return "\"limits\":{\"motion_hits\":{\"min\":" + std::to_string(RUNTIME_MOTION_HITS_MIN) +
         ",\"max\":" + std::to_string(max) + "}}";
}

void test_capability_profile_preserves_five_member_bindings(void) {
  EspectreCapabilityProfile profile;
  auto &[methods, sections, events, extension, writable] = profile;
  methods[static_cast<size_t>(EspectreDirectMethod::SET_MOTION_HITS)] = true;
  TEST_ASSERT_TRUE(profile.supports(EspectreDirectMethod::SET_MOTION_HITS));
  TEST_ASSERT_FALSE(sections.front());
  TEST_ASSERT_TRUE(events.front());
  TEST_ASSERT_NULL(extension);
  TEST_ASSERT_TRUE(writable);
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find(motion_hit_limits(20U)) != std::string::npos);
}

void test_capabilities_list_motion_hit_limits_with_the_motion_hits_capability(void) {
  EspectreCommandProfile profile;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"limits\"") == std::string::npos);
  profile.set(EspectreDirectMethod::SET_MOTION_HITS);
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find(motion_hit_limits(RUNTIME_MOTION_HITS_MAX)) !=
                   std::string::npos);
  profile.motion_hits_max = 255U;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find(motion_hit_limits(255U)) != std::string::npos);
  profile.motion_hits_max = 0U;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find(motion_hit_limits(RUNTIME_MOTION_HITS_MAX)) !=
                   std::string::npos);
}

void test_motion_hit_profile_matches_discovery_and_both_transport_parsers(void) {
  for (const unsigned maximum : {0U, 7U, 20U, 255U}) {
    EspectreCommandProfile profile;
    profile.set(EspectreDirectMethod::SET_MOTION_HITS);
    profile.motion_hits_max = static_cast<uint8_t>(maximum);
    const unsigned limit = maximum == 0U ? 20U : maximum;
    TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find(motion_hit_limits(limit)) != std::string::npos);
    for (const auto &params : {motion_hit_parameters(limit, limit), motion_hit_parameters(limit + 1U, 1U),
                               motion_hit_parameters(1U, limit + 1U), motion_hit_parameters(0U, limit)}) {
      const bool valid = params == motion_hit_parameters(limit, limit);
      EspectreCommand direct, mqtt;
      std::string direct_error, mqtt_error;
      const DirectRequest request{"bounds", "update_sensing", params};
      TEST_ASSERT_EQUAL(valid, direct_http_request_to_command_with_profile(request, &direct, &direct_error, profile));
      TEST_ASSERT_EQUAL(valid, parse_espectre_command_with_profile(
                                   espectre_command_request_payload("bounds", "update_sensing", params),
                                   &mqtt, &mqtt_error, profile));
      TEST_ASSERT_EQUAL_STRING(direct_error.c_str(), mqtt_error.c_str());
      if (valid) {
        TEST_ASSERT_EQUAL_UINT8(limit, direct.motion_on_hits);
        TEST_ASSERT_EQUAL_UINT8(limit, mqtt.motion_off_hits);
      } else {
        const std::string expected = "invalid motion hits (accepted: motion_on_hits and motion_off_hits in 1-" +
                                     std::to_string(limit) + ")";
        TEST_ASSERT_EQUAL_STRING(expected.c_str(), direct_error.c_str());
      }
    }
  }
}

void test_sample_spacing_is_shared_by_direct_and_mqtt_and_gated_by_capability(void) {
  for (const char *spacing : {"half_slot", "distinct", "HALF_SLOT", "", "auto"}) {
    const bool valid = std::string(spacing) == "half_slot" || std::string(spacing) == "distinct";
    const std::string field = std::string("\"csi_sample_spacing\":\"") + spacing + "\"";
    EspectreCommand direct, mqtt;
    std::string error;
    TEST_ASSERT_EQUAL(valid, parse_espectre_command_request("spacing", "update_sensing", "{" + field + "}", &direct, &error));
    TEST_ASSERT_EQUAL(valid, parse_espectre_command("{\"command_id\":\"spacing\",\"command\":\"update_sensing\"," + field + "}", &mqtt, &error));
    if (valid) {
      TEST_ASSERT_TRUE(direct.has_csi_sample_spacing && mqtt.has_csi_sample_spacing);
      TEST_ASSERT_EQUAL_STRING(spacing, direct.csi_sample_spacing.c_str());
      TEST_ASSERT_EQUAL_STRING(spacing, mqtt.csi_sample_spacing.c_str());
    }
  }
  EspectreCommand number;
  std::string error;
  TEST_ASSERT_FALSE(parse_espectre_command_request("spacing", "update_sensing", "{\"csi_sample_spacing\":1}", &number, &error));

  EspectreCapabilityProfile profile;
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"csi_sample_spacing\"") == std::string::npos);
  profile.set(EspectreDirectMethod::SET_CSI_SAMPLE_SPACING);
  TEST_ASSERT_TRUE(espectre_capabilities_payload({}, {}, profile).find("\"csi_sample_spacing\":true") != std::string::npos);

  EspectreCommand command;
  TEST_ASSERT_TRUE(parse_espectre_command_request("spacing", "update_sensing",
                                                  "{\"csi_sample_spacing\":\"distinct\"}", &command, &error));
  const FrontendCommandEngine engine;
  TemporalCsiSpacing applied = TemporalCsiSpacing::HALF_SLOT;
  const FrontendCsiSampleSpacingCallback set_spacing = [&applied](TemporalCsiSpacing spacing, std::string *) {
    applied = spacing;
    return true;
  };
  const auto unsupported = engine.execute(command, {}, engine_capabilities(EspectreDirectMethod::SET_SENSING), {},
                                          {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, set_spacing);
  TEST_ASSERT_EQUAL_STRING("unsupported", unsupported.code.c_str());
  TEST_ASSERT_TRUE(applied == TemporalCsiSpacing::HALF_SLOT);

  EspectreCapabilityProfile supported = engine_capabilities(EspectreDirectMethod::SET_SENSING);
  supported.set(EspectreDirectMethod::SET_CSI_SAMPLE_SPACING);
  const auto result = engine.execute(command, {}, supported, {},
                                     {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, set_spacing);
  TEST_ASSERT_TRUE(result.accepted);
  TEST_ASSERT_TRUE(result.changes == FrontendCommandChange::SENSING);
  TEST_ASSERT_TRUE(applied == TemporalCsiSpacing::DISTINCT);
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_wifi_band_uses_the_same_closed_policy_set_on_direct_and_mqtt);
  RUN_TEST(test_raw_target_validation_is_shared_by_direct_and_mqtt);
  RUN_TEST(test_capability_profile_preserves_five_member_bindings);
  RUN_TEST(test_capabilities_list_motion_hit_limits_with_the_motion_hits_capability);
  RUN_TEST(test_motion_hit_profile_matches_discovery_and_both_transport_parsers);
  RUN_TEST(test_sample_spacing_is_shared_by_direct_and_mqtt_and_gated_by_capability);
  RUN_TEST(test_engine_read_commands_require_the_matching_capability_and_a_payload);
  RUN_TEST(test_engine_wifi_commands_flag_wifi_changes_except_a_scan);
  RUN_TEST(test_engine_label_mqtt_and_recalibrate_commands_report_their_outcome);
  RUN_TEST(test_engine_rejects_unknown_commands_and_commands_forbidden_over_mqtt);
  RUN_TEST(test_frontend_protocol_extensions_share_capabilities_routing_and_validation);
  RUN_TEST(test_sensing_threshold_round_trips_through_the_command_parser);
  RUN_TEST(test_sdk_validators_reject_out_of_range_parameters_before_dispatch);
  RUN_TEST(test_ota_version_ordering_blocks_downgrades_and_divergent_builds);
  RUN_TEST(test_device_id_helpers_format_and_parse_canonical_hex_consistently);
  RUN_TEST(test_effective_device_helpers_and_topic_generation_use_defaults);
  RUN_TEST(test_mqtt_host_validation_follows_ip_literal_and_dns_label_grammar);
  RUN_TEST(test_clear_mqtt_config_resets_runtime_defaults);
  RUN_TEST(test_parse_mqtt_batch_config_command_updates_all_fields);
  RUN_TEST(test_mqtt_config_validation_rejects_uri_framing_and_preserves_the_previous_config);
  RUN_TEST(test_presence_event_is_opt_in_and_independent_of_motion);
  RUN_TEST(test_presence_event_clears_unavailable_scores_and_anonymous_peaks);
  RUN_TEST(test_presence_event_reports_early_occupancy_without_a_signal_measurement);
  RUN_TEST(test_presence_event_preserves_score_and_only_includes_valid_filtered_samples);
  RUN_TEST(test_status_telemetry_and_diagnostics_payloads_include_expected_fields);
  RUN_TEST(test_diagnostics_payload_includes_enabled_runtime_sample);
  RUN_TEST(test_info_payload_uses_defaults_and_optional_sections);
  RUN_TEST(test_info_payload_omits_optional_sections_when_empty);
  RUN_TEST(test_info_normalization_reports_runtime_channel_and_csi_profile);
  RUN_TEST(test_diagnostic_rates_preserve_six_significant_digits);
  RUN_TEST(test_diagnostics_selection_catalog_and_transport_parity);
  RUN_TEST(test_command_result_payload_includes_acceptance_and_message);
  RUN_TEST(test_parse_espectre_command_parses_info_and_threshold_commands);
  RUN_TEST(test_parse_espectre_command_rejects_missing_command_and_invalid_threshold);
  RUN_TEST(test_parse_espectre_command_rejects_oversized_payload_before_json_parsing);
  RUN_TEST(test_ota_status_payload_includes_expected_fields);
  RUN_TEST(test_ota_channel_helpers);
  RUN_TEST(test_parse_espectre_config_command_updates_supported_fields);
  RUN_TEST(test_parse_espectre_config_command_rejects_invalid_inputs);
  RUN_TEST(test_direct_http_request_parses_canonical_message);
  RUN_TEST(test_direct_http_request_separates_framing_from_canonical_validation);
  RUN_TEST(test_canonical_message_builders_and_transport_catalog);
  RUN_TEST(test_direct_http_request_reuses_transport_neutral_command_validation);
  RUN_TEST(test_direct_http_preserves_embedded_nuls_for_canonical_validation);
  RUN_TEST(test_direct_http_configuration_commands_validate_write_only_fields);
  RUN_TEST(test_direct_http_read_and_sensing_methods_map_to_shared_commands);
  RUN_TEST(test_update_sensing_reports_fields_applied_before_a_rejection);
  RUN_TEST(test_update_sensing_rejection_without_applied_fields_reports_no_change);
  RUN_TEST(test_update_sensing_preflight_rejects_the_whole_request);
  RUN_TEST(test_update_sensing_rejects_unadvertised_fields_as_unsupported);
  RUN_TEST(test_espectre_protocol_parses_config_and_rejects_bad_commands);
  RUN_TEST(test_protocol_json_writers_and_extractors_cover_edge_cases);
  RUN_TEST(test_protocol_json_url_encoding_validates_tokens);
  RUN_TEST(test_protocol_json_object_parser_decodes_every_value_type);
  RUN_TEST(test_protocol_json_object_parser_rejects_invalid_documents);
  RUN_TEST(test_protocol_json_views_preserve_ranges_and_decoding);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else

int main(int argc, char **argv) {
  (void) argc;
  (void) argv;
  return process();
}
#endif
