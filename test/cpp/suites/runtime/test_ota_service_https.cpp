/*
 * ESPectre - HTTPS OTA Service Tests
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <atomic>
#include <array>
#include <cstring>
#include <memory>
#include "esp_http_client.h"
#include <new>
#include <openssl/evp.h>
#include <string>

// Load shared dependencies before exposing HttpsOtaService internals.
#include "frontend/ota_service.h"
#include "frontend/ota_image_upload.h"

#define private public
#include "frontend/ota_service_https.h"
#undef private

#include "esp_http_client.h"
#include "esp_https_ota.h"
#include "esp_random.h"
#include "esp_timer.h"

using namespace espectre;

static bool fail_buffer_allocation = false;
static size_t largest_buffer_allocation = 0U;

void *operator new[](size_t size, const std::nothrow_t &) noexcept {
  largest_buffer_allocation = std::max(largest_buffer_allocation, size);
  return fail_buffer_allocation ? nullptr : ::operator new[](size);
}

class LegacyOtaService : public IOtaService {
 public:
  void loop() override {}
  void shutdown() override {}
  bool start_check(const std::string &) override {
    check_calls++;
    return true;
  }
  bool start_update(const std::string &) override {
    update_calls++;
    return true;
  }
  EspectreOtaStatus status() const override { return {}; }
  void set_status_callback(StatusCallback) override {}
  void set_prepare_for_update_callback(PrepareForUpdateCallback) override {}

  int check_calls{0};
  int update_calls{0};
};

void test_legacy_ota_service_rejects_channels_it_cannot_honor(void) {
  LegacyOtaService service;
  IOtaService &api = service;

  TEST_ASSERT_TRUE(api.start_check("3.0.0", ""));
  TEST_ASSERT_TRUE(api.start_update("3.0.0", ""));
  TEST_ASSERT_FALSE(api.start_check("3.0.0", ESPECTRE_OTA_CHANNEL_PREVIEW));
  TEST_ASSERT_FALSE(api.start_update("3.0.0", "invalid"));
  TEST_ASSERT_FALSE(api.start_update("3.0.0", "release", "2.9.9", "downgrade"));
  TEST_ASSERT_EQUAL(1, service.check_calls);
  TEST_ASSERT_EQUAL(1, service.update_calls);
}

void setUp(void) {
  g_esp_ota = {};
  fail_buffer_allocation = false;
  largest_buffer_allocation = 0U;
  esp_http_client_mock_reset();
  g_esp_https_ota_calls = 0;
  g_esp_https_ota_result = ESP_OK;
  g_https_image = {};
}
void tearDown(void) {
  g_freertos_track_binary_semaphores = false;
  esp_timer_mock::clock_us = nullptr;
  esp_timer_mock::reset();
}

namespace {

std::string buffer_text(const HttpsOtaService::ManifestBuffer &body) {
  std::string text;
  for (size_t i = 0U; i < body.size(); ++i) text.push_back(body[i]);
  return text;
}

bool parse_manifest_text(const HttpsOtaService &service, const std::string &text, const std::string &channel,
                         HttpsOtaService::ManifestInfo *manifest, std::string *error) {
  g_esp_http_client_mock.response_body = text;
  HttpsOtaService::ManifestBuffer body;
  return service.fetch_manifest_("https://example.invalid/manifest.json", &body, error) &&
      service.parse_manifest_(body, channel, manifest, error);
}


std::string firmware_catalog(const std::string &artifacts, const char *channel = "develop",
                             const char *version = "3.1.0") {
  return std::string(R"({"schema_version":1,"channel":")") + channel +
      R"(","version":")" + version + R"(","frontends":{
        "esphome":{"artifacts":[{"chip":"esp32s2","build_type":"ota","url":"https://example.invalid/esphome.bin"}]},
        "native":{"artifacts":)" + artifacts + "}}}";
}

const char *const kOtaArtifact =
    R"({"chip":"esp32s2","build_type":"ota","url":"https://example.invalid/fw.bin"})";

}  // namespace

void test_https_ota_manifest_parser_selects_frontend_chip_and_ota_image(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  HttpsOtaService::ManifestInfo manifest;
  std::string error;
  const std::string artifacts = std::string(R"([
      {"chip":"esp32s2","build_type":"factory","url":"https://example.invalid/factory.bin"},
      {"chip":"esp32c3","build_type":"ota","url":"https://example.invalid/c3.bin"},
      {"chip":"esp32s2","build_type":"ota",
       "compliance":[{"url":"https://example.invalid/license.zip"}],
       "url":"https://example.invalid/fw.bin"}])");

  for (const char *channel : {"release", "preview", "develop"}) {
    TEST_ASSERT_TRUE(parse_manifest_text(service, firmware_catalog(artifacts, channel), channel, &manifest, &error));
    TEST_ASSERT_EQUAL_STRING("3.1.0", manifest.version.c_str());
    TEST_ASSERT_EQUAL_STRING("https://example.invalid/fw.bin", manifest.image_url.c_str());
  }
}

void test_https_ota_manifest_parser_rejects_missing_or_ambiguous_targets(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  HttpsOtaService::ManifestInfo manifest;
  std::string error;
  for (const std::string &artifacts : {
      std::string("[]"),
      std::string(R"([{"chip":"esp32c3","build_type":"ota","url":"https://example.invalid/c3.bin"}])"),
      std::string(R"([{"chip":"esp32s2","build_type":"factory","url":"https://example.invalid/factory.bin"}])"),
      std::string("[") + kOtaArtifact + "," + kOtaArtifact + "]",
      std::string(R"([{"chip":"esp32s2","build_type":"ota","url":"http://example.invalid/fw.bin"}])"),
      std::string(R"([{"chip":"esp32s2","build_type":"ota"}])"),
      std::string(R"([{"chip":"esp32s2","build_type":"ota","url":42}])"),
      std::string(R"([{"chip":"esp32s2","chip":"esp32s2","build_type":"ota","url":"https://example.invalid/fw.bin"}])"),
      std::string("[null]"), std::string("[{} ,]"), std::string("{}")}) {
    TEST_ASSERT_FALSE(parse_manifest_text(service, firmware_catalog(artifacts), "develop", &manifest, &error));
    TEST_ASSERT_FALSE(error.empty());
    TEST_ASSERT_TRUE(manifest.image_url.empty());
  }
  HttpsOtaService absent_frontend("matter", "esp32s2", OtaReleaseChannel::DEVELOP);
  TEST_ASSERT_FALSE(parse_manifest_text(absent_frontend, firmware_catalog("[]"), "develop", &manifest, &error));
}

void test_https_ota_manifest_parser_validates_catalog_metadata(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  HttpsOtaService::ManifestInfo manifest;
  std::string error;
  const std::string valid = firmware_catalog(std::string("[") + kOtaArtifact + "]");
  TEST_ASSERT_FALSE(parse_manifest_text(service, valid, "preview", &manifest, &error));
  TEST_ASSERT_FALSE(parse_manifest_text(service, firmware_catalog("[]", "develop", ""), "develop", &manifest, &error));
  for (const char *schema : {"2", "null", "\"1\""}) {
    std::string invalid = valid;
    invalid.replace(invalid.find("\"schema_version\":1"), 18, std::string("\"schema_version\":") + schema);
    TEST_ASSERT_FALSE(parse_manifest_text(service, invalid, "develop", &manifest, &error));
  }
  TEST_ASSERT_FALSE(parse_manifest_text(service, "{}", "develop", &manifest, &error));
  TEST_ASSERT_FALSE(parse_manifest_text(service, valid + "garbage", "develop", &manifest, &error));
  TEST_ASSERT_FALSE(parse_manifest_text(service, valid, "develop", nullptr, &error));
}

void test_https_ota_fetch_enforces_status_and_manifest_size(void) {
  HttpsOtaService service("native", "esp32", OtaReleaseChannel::RELEASE);
  HttpsOtaService::ManifestBuffer body;
  std::string error;

  g_esp_http_client_mock.response_body = "ok";
  TEST_ASSERT_TRUE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_EQUAL_STRING("ok", buffer_text(body).c_str());
  TEST_ASSERT_EQUAL(30000, g_esp_http_client_mock.last_config.timeout_ms);
  TEST_ASSERT_EQUAL(8192, g_esp_http_client_mock.last_config.buffer_size);
  TEST_ASSERT_EQUAL(1024, g_esp_http_client_mock.last_config.buffer_size_tx);

  esp_http_client_mock_reset();
  g_esp_http_client_mock.response_body = firmware_catalog(std::string("[") + kOtaArtifact + "]");
  g_esp_http_client_mock.response_body.insert(1, "\"notes\":\"" + std::string(40000, 'x') + "\",");
  TEST_ASSERT_TRUE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  HttpsOtaService target("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  HttpsOtaService::ManifestInfo manifest;
  TEST_ASSERT_TRUE(target.parse_manifest_(body, "develop", &manifest, &error));
  TEST_ASSERT_EQUAL_STRING("https://example.invalid/fw.bin", manifest.image_url.c_str());

  esp_http_client_mock_reset();
  g_esp_http_client_mock.status_code = 503;
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_TRUE(error.find("503") != std::string::npos);

  esp_http_client_mock_reset();
  g_esp_http_client_mock.response_body.assign(64U * 1024U + 1U, 'x');
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_EQUAL_STRING("manifest too large", error.c_str());
  TEST_ASSERT_FALSE(service.fetch_manifest_("", &body, &error));
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid", nullptr, &error));
}

void test_https_ota_fetch_preserves_fragmented_manifest_bytes(void) {
  HttpsOtaService service("native", "esp32", OtaReleaseChannel::RELEASE);
  for (size_t chunk_size : {1U, 1371U, 8192U, 65536U}) {
    esp_http_client_mock_reset();
    HttpsOtaService::ManifestBuffer body;
    std::string error;
    g_esp_http_client_mock.response_body.assign(65536U, 'x');
    const std::string boundary = "across-chunks";
    g_esp_http_client_mock.response_body.replace(1020U, boundary.size(), boundary);
    g_esp_http_client_mock.response_chunk_size = chunk_size;
    TEST_ASSERT_TRUE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
    TEST_ASSERT_TRUE(largest_buffer_allocation <= HttpsOtaService::ManifestBuffer::kChunkBytes);
    TEST_ASSERT_EQUAL_STRING(g_esp_http_client_mock.response_body.c_str(), buffer_text(body).c_str());
    TEST_ASSERT_EQUAL(1, g_esp_http_client_mock.cleanup_calls);
  }
}

void test_https_ota_fetch_handles_allocation_failure_and_retries(void) {
  HttpsOtaService service("native", "esp32", OtaReleaseChannel::RELEASE);
  HttpsOtaService::ManifestBuffer body;
  std::string error;
  g_esp_http_client_mock.response_body.assign(8192U, 'x');
  int callbacks = 0;
  g_esp_http_client_mock.after_data = [&]() {
    ++callbacks;
    fail_buffer_allocation = true;
  };
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_TRUE(callbacks > 1);
  TEST_ASSERT_TRUE(body.size() == 0U);
  TEST_ASSERT_FALSE(error.empty());
  TEST_ASSERT_EQUAL(1, g_esp_http_client_mock.cleanup_calls);
  fail_buffer_allocation = false;
  g_esp_http_client_mock.after_data = {};
  TEST_ASSERT_TRUE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_EQUAL_STRING(g_esp_http_client_mock.response_body.c_str(), buffer_text(body).c_str());
  TEST_ASSERT_TRUE(error.empty());
}

void test_https_ota_check_updates_status_and_delivers_callback(void) {
  esp_random_mock::value = 123456U;
  HttpsOtaService service("native", "esp32", OtaReleaseChannel::PREVIEW);
  esp_random_mock::value = 0U;
  TEST_ASSERT_EQUAL(123456U, service.status().boot_id);
  g_esp_http_client_mock.response_body =
      firmware_catalog(R"([{"chip":"esp32","build_type":"ota","url":"https://example.invalid/fw.bin"}])",
                       "preview", "99.0.0");
  int callback_count = 0;
  EspectreOtaStatus delivered;
  service.set_status_callback([&](const EspectreOtaStatus& status) {
    callback_count++;
    delivered = status;
  });

  TEST_ASSERT_TRUE(service.start_check("3.0.0"));
  service.loop();

  TEST_ASSERT_EQUAL(1, callback_count);
  TEST_ASSERT_TRUE(delivered.state == EspectreOtaState::UPDATE_AVAILABLE);
  TEST_ASSERT_TRUE(delivered.update_available);
  TEST_ASSERT_EQUAL(123456U, delivered.boot_id);
  TEST_ASSERT_EQUAL_STRING("preview", delivered.default_channel.c_str());
  TEST_ASSERT_FALSE(service.start_check("3.0.0", "invalid"));
  service.shutdown();
  TEST_ASSERT_FALSE(service.start_check("3.0.0"));
}

void test_https_ota_channel_override_selects_the_native_target_for_one_request(void) {
  constexpr const char *targets[] = {"esp32", "esp32c3", "esp32c5", "esp32c6", "esp32s2", "esp32s3"};
  std::string artifacts = "[";
  for (const char *chip : targets) {
    if (artifacts.size() > 1U) artifacts += ",";
    artifacts += std::string(R"({"chip":")") + chip +
                 R"(","build_type":"ota","url":"https://example.invalid/)" + chip + R"(.bin"})";
  }
  artifacts += "]";
  for (const char *chip : targets) {
    HttpsOtaService service("native", chip, OtaReleaseChannel::RELEASE);
    g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "preview");
    TEST_ASSERT_TRUE(service.start_check("3.0.0", "preview"));
    const auto checked = service.status();
    TEST_ASSERT_TRUE(checked.update_available);
    TEST_ASSERT_EQUAL_STRING("release", checked.default_channel.c_str());
    TEST_ASSERT_EQUAL_STRING("preview", checked.channel.c_str());
    const std::string expected = std::string("https://example.invalid/") + chip + ".bin";
    TEST_ASSERT_EQUAL_STRING(expected.c_str(), checked.image_url.c_str());

    g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "release");
    TEST_ASSERT_TRUE(service.start_check("3.0.0"));
    const auto standard = service.status();
    TEST_ASSERT_EQUAL_STRING("release", standard.channel.c_str());
    TEST_ASSERT_TRUE(standard.update_available);
  }
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);
}

void test_https_ota_update_checks_channel_and_version_before_installing(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  const auto artifacts = std::string("[") + kOtaArtifact + "]";
  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "develop");
  TEST_ASSERT_FALSE(service.start_update("3.0.0", "invalid"));
  TEST_ASSERT_TRUE(service.start_update("3.0.0", "preview"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);

  constexpr auto development = "3.3.0-dev.1000+gabcdef0";
  constexpr auto preview = "3.3.0-preview.999+g1234567";
  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "develop", development);
  TEST_ASSERT_TRUE(service.start_check("3.2.4-preview.1001+g1234567", "develop"));
  TEST_ASSERT_TRUE(service.status().update_available);
  TEST_ASSERT_EQUAL_STRING(development, service.status().target_version.c_str());
  TEST_ASSERT_EQUAL_STRING("update", service.status().install_action.c_str());
  TEST_ASSERT_TRUE(service.start_check(preview, "develop"));
  TEST_ASSERT_TRUE(service.status().update_available);
  TEST_ASSERT_EQUAL_STRING("switch_channel", service.status().install_action.c_str());
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);

  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "preview", preview);
  TEST_ASSERT_TRUE(service.start_check(development, "preview"));
  TEST_ASSERT_EQUAL_STRING("switch_channel", service.status().install_action.c_str());
  TEST_ASSERT_TRUE(service.status().update_available);
  TEST_ASSERT_EQUAL_STRING(preview, service.status().target_version.c_str());

  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "release", "3.2.4");
  TEST_ASSERT_TRUE(service.start_update(development, "release"));
  TEST_ASSERT_EQUAL_STRING("downgrade", service.status().install_action.c_str());
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::UP_TO_DATE);
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);

  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "preview");
  TEST_ASSERT_TRUE(service.start_update("3.2.0", "preview"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::UP_TO_DATE);
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);

  TEST_ASSERT_TRUE(service.start_update("3.0.0", "preview"));
  TEST_ASSERT_EQUAL(1, g_esp_https_ota_calls);
  const auto status = service.status();
  TEST_ASSERT_TRUE(status.state == EspectreOtaState::REBOOT_SCHEDULED);
  TEST_ASSERT_EQUAL_STRING("develop", status.default_channel.c_str());
  TEST_ASSERT_EQUAL_STRING("preview", status.channel.c_str());
}

void test_https_ota_update_applies_newer_image_and_delivers_completion_once(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  g_esp_http_client_mock.response_body = firmware_catalog(std::string("[") + kOtaArtifact + "]");
  int preparations = 0;
  int completions = 0;
  service.set_prepare_for_update_callback([&]() { preparations++; });
  service.set_status_callback([&](const EspectreOtaStatus &status) {
    completions++;
    TEST_ASSERT_TRUE(status.state == EspectreOtaState::REBOOT_SCHEDULED);
    TEST_ASSERT_FALSE(status.busy);
  });

  TEST_ASSERT_TRUE(service.start_update("3.0.0"));
  TEST_ASSERT_EQUAL(1, g_esp_https_ota_calls);
  TEST_ASSERT_EQUAL(1, g_esp_http_client_mock.cleanup_calls);
  const auto status = service.status();
  TEST_ASSERT_TRUE(status.state == EspectreOtaState::REBOOT_SCHEDULED);
  TEST_ASSERT_EQUAL_STRING("3.1.0", status.target_version.c_str());
  TEST_ASSERT_EQUAL_STRING("https://example.invalid/fw.bin", status.image_url.c_str());
  service.loop();
  service.loop();
  TEST_ASSERT_EQUAL(1, preparations);
  TEST_ASSERT_EQUAL(1, completions);
  service.shutdown();
  service.loop();
  TEST_ASSERT_FALSE(service.start_update("3.0.0"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::REBOOT_SCHEDULED);
}

void test_https_ota_unconfirmed_update_refuses_same_older_or_unordered_versions(void) {
  for (const char *current : {"3.1.0", "4.0.0", "3.0.0"}) {
    HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
    const bool unordered = std::string(current) == "3.0.0";
    g_esp_http_client_mock.response_body = firmware_catalog(
        std::string("[") + kOtaArtifact + "]", "develop", unordered ? "snapshot" : "3.1.0");
    TEST_ASSERT_TRUE(service.start_update(current, "develop"));
    const auto status = service.status();
    const auto expected = unordered ? EspectreOtaState::ERROR : EspectreOtaState::UP_TO_DATE;
    TEST_ASSERT_TRUE(status.state == expected);
    TEST_ASSERT_FALSE(status.busy);
    TEST_ASSERT_FALSE(status.update_available);
    TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);
  }
}

void test_https_ota_resolves_both_switches_and_confirmed_installs(void) {
  struct Case {
    const char *from, *to, *channel, *action;
    bool available;
  };
  constexpr auto dev = "3.3.0-dev.1192+g1234567";
  constexpr auto preview = "3.3.0-preview.1193+g7654321";
  const Case cases[] = {
      {preview, dev, "develop", "switch_channel", true},
      {dev, preview, "preview", "switch_channel", true},
      {preview, "3.2.4", "release", "downgrade", false},
      {"3.3.0", "3.3.0", "release", "reinstall", false},
      {dev, "3.3.0", "release", "update", true},
  };
  for (const auto &test : cases) {
    HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::RELEASE);
    g_esp_http_client_mock.response_body = firmware_catalog(
        std::string("[") + kOtaArtifact + "]", test.channel, test.to);
    g_https_image = {};
    g_https_image.version = test.to;
    for (unsigned id = 1; id <= 2; ++id) {
      TEST_ASSERT_TRUE(service.start_check(test.from, test.channel));
      const auto offer = service.status();
      TEST_ASSERT_EQUAL(id, offer.check_id);
      TEST_ASSERT_EQUAL_STRING(test.action, offer.install_action.c_str());
      TEST_ASSERT_EQUAL(test.available, offer.update_available);
    }
    const std::string params = std::string(R"({"channel":")") + test.channel +
        R"(","expected_version":")" + test.to + R"(","install_action":")" + test.action + "\"}";
    EspectreCommand command;
    std::string error;
    TEST_ASSERT_TRUE(parse_espectre_command_request("x", "start_ota", params, &command, &error,
                                                   ESPECTRE_PROTOCOL_VERSION, &frontend_ota_protocol()));
    TEST_ASSERT_TRUE(execute_frontend_ota_command(command, FrontendCommandOrigin::DIRECT, &service,
                                                 test.from, {}).accepted);
    TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::REBOOT_SCHEDULED);
    TEST_ASSERT_TRUE(service.status().install_action.empty());
    TEST_ASSERT_EQUAL(1, g_https_image.finish_calls);
    TEST_ASSERT_EQUAL(2, g_https_image.perform_calls);
    TEST_ASSERT_EQUAL(0, g_https_image.abort_calls);
  }
}

void test_https_ota_requires_an_explicit_channel_for_a_switch(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  constexpr auto preview = "3.3.0-preview.1000+g1234567";
  g_https_image.version = "3.3.0-dev.900+gabcdef0";
  g_esp_http_client_mock.response_body = firmware_catalog(
      std::string("[") + kOtaArtifact + "]", "develop", g_https_image.version);
  TEST_ASSERT_TRUE(service.start_update(preview));
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);
  TEST_ASSERT_TRUE(service.status().install_action == "switch_channel");
  TEST_ASSERT_TRUE(service.start_update(preview, "develop"));
  TEST_ASSERT_EQUAL(1, g_https_image.finish_calls);
}

void test_https_ota_rechecks_confirmation_before_preparing(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::PREVIEW);
  constexpr auto current = "3.3.0";
  constexpr auto old = "3.2.4-dev.111+g1234567";
  const auto artifacts = std::string("[") + kOtaArtifact + "]";
  g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "develop", old);
  TEST_ASSERT_TRUE(service.start_check(current, "develop"));
  TEST_ASSERT_FALSE(service.start_update(current, "", old, "downgrade"));
  TEST_ASSERT_FALSE(service.start_update(current, "develop", old, ""));
  TEST_ASSERT_FALSE(service.start_update(current, "develop", "", "downgrade"));
  TEST_ASSERT_TRUE(service.start_update(current, "develop", old, "switch_channel"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
  for (auto changed : {"3.2.4-dev.111+g1234568", "3.2.3", "3.4.0", "invalid"}) {
    g_esp_http_client_mock.response_body = firmware_catalog(artifacts, "develop", changed);
    TEST_ASSERT_TRUE(service.start_update(current, "develop", old, "downgrade"));
    TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
    TEST_ASSERT_TRUE(service.status().install_action.empty());
    TEST_ASSERT_FALSE(service.prepare_callback_pending_);
    TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);
  }
}

void test_https_ota_checks_downloaded_image_and_aborts_before_activation(void) {
  for (int failure = 0; failure < 7; ++failure) {
    HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
    g_esp_http_client_mock.response_body = firmware_catalog(std::string("[") + kOtaArtifact + "]");
    g_https_image = {};
    switch (failure) {
      case 0: g_https_image.version = "3.0.0"; break;
      case 1: g_https_image.project = "another-project"; break;
      case 2: g_https_image.version = "12345678901234567890123456789012"; break;
      case 3: g_https_image.descriptor = ESP_FAIL; break;
      case 4: g_https_image.perform = ESP_FAIL; break;
      case 5: g_https_image.complete = false; break;
      case 6: g_https_image.finish = ESP_FAIL; break;
    }
    TEST_ASSERT_TRUE(service.start_update("3.2.0", "develop", "3.1.0", "downgrade"));
    TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
    TEST_ASSERT_EQUAL(failure == 6 ? 1 : 0, g_https_image.finish_calls);
    TEST_ASSERT_EQUAL(failure == 6 ? 0 : 1, g_https_image.abort_calls);
    if (failure < 4) TEST_ASSERT_EQUAL(0, g_https_image.perform_calls);
  }
}

void test_https_ota_failure_retains_target_and_allows_retry(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  g_esp_http_client_mock.response_body = firmware_catalog(std::string("[") + kOtaArtifact + "]");
  g_esp_https_ota_result = ESP_FAIL;
  TEST_ASSERT_TRUE(service.start_update("3.0.0"));
  const auto failure = service.status();
  TEST_ASSERT_TRUE(failure.state == EspectreOtaState::ERROR);
  TEST_ASSERT_FALSE(failure.busy);
  TEST_ASSERT_EQUAL_STRING("3.1.0", failure.target_version.c_str());
  TEST_ASSERT_EQUAL_STRING("https://example.invalid/fw.bin", failure.image_url.c_str());
  g_esp_https_ota_result = ESP_OK;
  TEST_ASSERT_TRUE(service.start_update("3.0.0"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::REBOOT_SCHEDULED);
  TEST_ASSERT_EQUAL(2, g_esp_https_ota_calls);
}

void test_https_ota_check_rejects_unordered_version_and_bad_manifest(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  g_esp_http_client_mock.response_body = firmware_catalog(
      std::string("[") + kOtaArtifact + "]", "develop", "snapshot");
  TEST_ASSERT_TRUE(service.start_check("3.0.0"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
  g_esp_http_client_mock.response_body = "invalid";
  TEST_ASSERT_TRUE(service.start_check("3.0.0"));
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
  TEST_ASSERT_FALSE(service.status().busy);
  TEST_ASSERT_EQUAL(0, g_esp_https_ota_calls);
}

void test_https_ota_fetch_releases_client_after_transport_error(void) {
  HttpsOtaService service("native", "esp32s2", OtaReleaseChannel::DEVELOP);
  HttpsOtaService::ManifestBuffer body;
  std::string error;
  g_esp_http_client_mock.init_succeeds = false;
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_TRUE(body.size() == 0U);
  TEST_ASSERT_FALSE(error.empty());
  TEST_ASSERT_EQUAL(0, g_esp_http_client_mock.cleanup_calls);
  g_esp_http_client_mock.init_succeeds = true;
  g_esp_http_client_mock.perform_result = ESP_FAIL;
  TEST_ASSERT_FALSE(service.fetch_manifest_("https://example.invalid/manifest.json", &body, &error));
  TEST_ASSERT_EQUAL(1, g_esp_http_client_mock.cleanup_calls);
}

namespace {

// ESP-IDF headers are 24 + 8 bytes. The mock supplies the outcome of IDF's
// signature verification independently of the transport digest.
std::string upload_image() {
  std::string image(8192, '\0');
  image[0] = static_cast<char>(ESP_IMAGE_HEADER_MAGIC);
  image[1] = 2;
  image[12] = CONFIG_IDF_FIRMWARE_CHIP_ID;
  image[29] = 1;  // 256-byte first segment.
  std::memcpy(&image[32], &ESP_APP_DESC_MAGIC_WORD, sizeof(uint32_t));
  image.replace(48, 5, "3.3.0");
  image.replace(80, 15, "espectre-native");
  image.back() = 'x';
  return image;
}

std::string upload_sha256(const std::string &image) {
  unsigned char digest[32];
  unsigned length = 0;
  if (EVP_Digest(image.data(), image.size(), digest, &length, EVP_sha256(), nullptr) != 1) return {};
  std::string result;
  constexpr char hex[] = "0123456789ABCDEF";
  for (auto byte : digest) {
    result += hex[byte >> 4U];
    result += hex[byte & 15U];
  }
  return result;
}

struct TestUpload {
  std::string image = upload_image();
  std::string hash = upload_sha256(image);
  size_t length = image.size();
  std::string current{"3.2.3"}, target{"stale"}, error{"stale"};
  int stop_result{0};
  size_t offset{0};

  IOtaService::ImageReader reader() {
    offset = 0;
    return [this](char *dst, size_t count) -> int {
      if (offset >= image.size()) return stop_result;
      const size_t n = std::min({count, image.size() - offset, size_t{53}});
      std::memcpy(dst, image.data() + offset, n);
      offset += n;
      return static_cast<int>(n);
    };
  }
  bool install(const std::string &action = {}) {
    return install_local_ota_image(length, hash, current, reader(), target, error, action, [] { return true; });
  }
  IOtaService::UploadResult upload(IOtaService &service, const std::string &action = {}) {
    return service.upload_image(length, hash, current, reader(), error, action);
  }
};

// Hand control to the frontend once the transport has posted its request.
// The mock timer supplies the next scheduling point without sleeping.
void run_prepare_loop(HttpsOtaService &service) {
  static HttpsOtaService *frontend;
  frontend = &service;
  esp_timer_mock::clock_us = []() -> int64_t {
    esp_timer_mock::clock_us = nullptr;
    frontend->loop();
    return esp_timer_mock::time_us;
  };
}

using UploadResult = IOtaService::UploadResult;

}  // namespace

void test_local_ota_streams_fragmented_image_and_selects_verified_slot(void) {
  TestUpload req;
  TEST_ASSERT_TRUE(req.install());
  TEST_ASSERT_TRUE(req.error.empty());
  TEST_ASSERT_EQUAL_STRING("3.3.0", req.target.c_str());
  TEST_ASSERT_TRUE(g_esp_ota.bytes == req.image);
  TEST_ASSERT_TRUE(g_esp_ota.max_write <= 2048U);
  TEST_ASSERT_EQUAL(1, g_esp_ota.end_calls);
  TEST_ASSERT_EQUAL(1, g_esp_ota.boot_calls);
  TEST_ASSERT_EQUAL(0, g_esp_ota.abort_calls);
  TEST_ASSERT_FALSE(g_esp_ota.active);
}

void test_local_ota_requires_a_newer_development_run_before_erasing(void) {
  TestUpload req;
  const std::string version = "3.3.0-dev.1000+gabcdef0";
  req.image.replace(48, version.size(), version);
  req.hash = upload_sha256(req.image);
  for (const char *current : {"3.3.0-dev.1000+g0000001", "3.3.0-dev.1001+g1234567",
                              "3.3.0-rc1", "3.3.0"}) {
    req.current = current;
    TEST_ASSERT_FALSE(req.install());
  }
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);
  req.current = "3.3.0-dev.999+gfffffff";
  TEST_ASSERT_TRUE(req.install());
  TEST_ASSERT_EQUAL_STRING(version.c_str(), req.target.c_str());
  TEST_ASSERT_EQUAL(1, g_esp_ota.boot_calls);
  req.current = "3.3.0-preview.1001+g1234567";
  TEST_ASSERT_TRUE(req.install());
  TEST_ASSERT_EQUAL(2, g_esp_ota.boot_calls);
}

void test_local_ota_only_accepts_matching_confirmation_and_valid_signature(void) {
  TestUpload req;
  TEST_ASSERT_FALSE(req.install("downgrade"));
  req.current = "3.3.0";
  TEST_ASSERT_FALSE(req.install("downgrade"));
  req.current = "3.3.1";
  TEST_ASSERT_FALSE(req.install("reinstall"));
  TEST_ASSERT_FALSE(req.install("yes"));
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);
  g_esp_ota.end = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install("downgrade"));
  TEST_ASSERT_EQUAL(0, g_esp_ota.boot_calls);
  g_esp_ota.end = ESP_OK;
  TEST_ASSERT_TRUE(req.install("downgrade"));
  req.current = "3.3.0";
  TEST_ASSERT_TRUE(req.install("reinstall"));
  TEST_ASSERT_EQUAL(2, g_esp_ota.boot_calls);

  HttpsOtaService service("native", "esp32c5", OtaReleaseChannel::PREVIEW);
  g_freertos_track_binary_semaphores = true;
  service.set_prepare_local_callback([] { return true; });
  req.current = "3.3.1";
  run_prepare_loop(service);
  TEST_ASSERT_TRUE(req.upload(service, "downgrade") == UploadResult::ACCEPTED);
  TEST_ASSERT_EQUAL(3, g_esp_ota.boot_calls);
}

void test_local_ota_checks_slot_size_digest_and_descriptor_before_erase(void) {
  TestUpload req;
  g_esp_ota.missing_slot = true;
  TEST_ASSERT_FALSE(req.install());
  g_esp_ota.missing_slot = false;
  g_esp_ota.running_slot = true;
  TEST_ASSERT_FALSE(req.install());
  g_esp_ota.running_slot = false;
  req.length = g_esp_ota.slot.size + 1U;
  TEST_ASSERT_FALSE(req.install());
  req.length = 287;
  TEST_ASSERT_FALSE(req.install());
  req.length = req.image.size();
  req.hash = "bad";
  TEST_ASSERT_FALSE(req.install());
  req.hash = std::string(64, 'g');
  TEST_ASSERT_FALSE(req.install());
  req.hash = upload_sha256(req.image);
  TEST_ASSERT_EQUAL(0, req.offset);
  req.image.resize(287);
  TEST_ASSERT_FALSE(req.install());
  for (const int at : {0, 1, 12, 29, 32, 48, 80}) {
    req.image = upload_image();
    req.image[at] = 0;
    TEST_ASSERT_FALSE(req.install());
  }
  req.image.replace(48, 32, 32, '9');
  req.image.replace(80, 15, "espectre-native");
  TEST_ASSERT_FALSE(req.install());
  req.image = upload_image();
  for (const char *current : {"3.3.0", "3.3.1", "invalid"}) {
    req.current = current;
    TEST_ASSERT_FALSE(req.install());
  }
  req.current = "3.2.3";
  fail_buffer_allocation = true;
  TEST_ASSERT_FALSE(req.install());
  fail_buffer_allocation = false;
  TEST_ASSERT_TRUE(req.target.empty());
  TEST_ASSERT_FALSE(req.error.empty());
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);
  TEST_ASSERT_EQUAL(0, g_esp_ota.boot_calls);
}

void test_local_ota_aborts_partial_writes_cancellation_and_digest_mismatch(void) {
  TestUpload req;
  g_esp_ota.begin = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install());
  TEST_ASSERT_EQUAL(0, g_esp_ota.abort_calls);
  g_esp_ota.begin = ESP_OK;
  g_esp_ota.write = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install());
  g_esp_ota.write = ESP_OK;
  req.image.back() ^= 1;
  TEST_ASSERT_FALSE(req.install());
  TEST_ASSERT_TRUE(req.error.find("SHA-256") != std::string::npos);
  req.image.resize(3100);
  for (int result : {0, -1, 4096}) {
    req.stop_result = result;
    TEST_ASSERT_FALSE(req.install());
    TEST_ASSERT_FALSE(g_esp_ota.active);
  }
  TEST_ASSERT_EQUAL(5, g_esp_ota.abort_calls);
  TEST_ASSERT_EQUAL(0, g_esp_ota.end_calls);
  TEST_ASSERT_EQUAL(0, g_esp_ota.boot_calls);
}

void test_local_ota_rejects_bad_signatures_and_trailing_data_before_boot_selection(void) {
  TestUpload req;
  g_esp_ota.end = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install());
  TEST_ASSERT_FALSE(g_esp_ota.active);
  g_esp_ota.end = ESP_OK;
  g_esp_ota.verify = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install());
  g_esp_ota.verify = ESP_OK;
  g_esp_ota.image_len = req.image.size() - 1;
  TEST_ASSERT_FALSE(req.install());
  TEST_ASSERT_EQUAL(0, g_esp_ota.boot_calls);
  g_esp_ota.image_len = 0;
  g_esp_ota.boot = ESP_FAIL;
  TEST_ASSERT_FALSE(req.install());
  TEST_ASSERT_TRUE(req.target.empty());
  TEST_ASSERT_EQUAL(1, g_esp_ota.boot_calls);
  TEST_ASSERT_EQUAL(0, g_esp_ota.abort_calls);
}

void test_local_ota_service_requires_native_admission_and_known_version(void) {
  HttpsOtaService matter("matter", "esp32c5", OtaReleaseChannel::RELEASE);
  HttpsOtaService service("native", "esp32c5", OtaReleaseChannel::RELEASE);
  TestUpload req;
  matter.set_prepare_local_callback([] { return true; });
  TEST_ASSERT_FALSE(matter.status().local_upload);
  TEST_ASSERT_TRUE(req.upload(matter) == UploadResult::REJECTED);
  TEST_ASSERT_FALSE(service.status().local_upload);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  service.set_prepare_local_callback([] { return true; });
  TEST_ASSERT_TRUE(service.status().local_upload);
  req.current = "unknown";
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  service.set_prepare_local_callback({});
  TEST_ASSERT_FALSE(service.status().local_upload);
  TEST_ASSERT_EQUAL(0, req.offset);
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);
}

void test_local_ota_service_validates_header_and_action_before_pausing_sensing(void) {
  g_freertos_track_binary_semaphores = true;
  HttpsOtaService service("native", "esp32c5", OtaReleaseChannel::DEVELOP);
  TestUpload req;
  int prepares = 0;
  size_t offset_at_prepare = 0;
  int begins_at_prepare = -1;
  service.set_prepare_local_callback([&] {
    ++prepares;
    offset_at_prepare = req.offset;
    begins_at_prepare = g_esp_ota.begin_calls;
    return true;
  });
  req.image.resize(24);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  service.loop();
  req.image = upload_image();
  req.image[80] = 'X';
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  service.loop();
  req.image = upload_image();
  req.current = "3.4.0";
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  service.loop();
  TEST_ASSERT_TRUE(req.upload(service, "reinstall") == UploadResult::REJECTED);
  service.loop();
  TEST_ASSERT_EQUAL(0, prepares);
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);

  run_prepare_loop(service);
  TEST_ASSERT_TRUE(req.upload(service, "downgrade") == UploadResult::ACCEPTED);
  TEST_ASSERT_EQUAL(1, prepares);
  TEST_ASSERT_EQUAL(sizeof(ota_image_detail::AppPrefix), offset_at_prepare);
  TEST_ASSERT_EQUAL(0, begins_at_prepare);
  TEST_ASSERT_EQUAL(1, g_esp_ota.begin_calls);
}

void test_local_ota_service_releases_denied_and_expired_requests_on_loop(void) {
  g_freertos_track_binary_semaphores = true;
  HttpsOtaService service("native", "esp32c5", OtaReleaseChannel::DEVELOP);
  TestUpload req;
  int prepares = 0;
  service.set_prepare_local_callback([&] { ++prepares; return false; });
  run_prepare_loop(service);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::BUSY);
  TEST_ASSERT_EQUAL(1, prepares);
  TEST_ASSERT_FALSE(service.status().busy);
  TEST_ASSERT_TRUE(service.status().state == EspectreOtaState::ERROR);
  TEST_ASSERT_FALSE(service.start_update(req.current));
  service.loop();
  // No loop call while waiting. The expired request must never run later.
  esp_timer_mock::reset(0, 1000000);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::BUSY);
  service.loop();
  TEST_ASSERT_EQUAL(1, prepares);
  TEST_ASSERT_EQUAL(sizeof(ota_image_detail::AppPrefix), req.offset);
  TEST_ASSERT_EQUAL(0, g_esp_ota.begin_calls);
  TEST_ASSERT_TRUE(service.start_check(req.current));
}

void test_local_ota_service_delivers_failure_then_excludes_other_updates_until_reboot(void) {
  g_freertos_track_binary_semaphores = true;
  HttpsOtaService service("native", "esp32c5", OtaReleaseChannel::PREVIEW);
  TestUpload req, other;
  bool excluded = false;
  int errors = 0, ready = 0, catalog_prepares = 0;
  service.set_status_callback([&](const EspectreOtaStatus &status) {
    if (status.state == EspectreOtaState::ERROR) ++errors;
    if (status.state == EspectreOtaState::REBOOT_SCHEDULED) ++ready;
  });
  service.set_prepare_for_update_callback([&] { ++catalog_prepares; });
  service.set_prepare_local_callback([&] {
    excluded = service.status().busy && !service.start_check(req.current) &&
               !service.start_update(req.current) && other.upload(service) == UploadResult::BUSY;
    return true;
  });
  g_esp_ota.end = ESP_FAIL;
  run_prepare_loop(service);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::REJECTED);
  TEST_ASSERT_TRUE(excluded);
  TEST_ASSERT_FALSE(req.error.empty());
  TEST_ASSERT_FALSE(service.status().busy);
  TEST_ASSERT_TRUE(service.status().local_upload);
  TEST_ASSERT_TRUE(service.status().channel.empty());
  TEST_ASSERT_TRUE(other.upload(service) == UploadResult::BUSY);
  TEST_ASSERT_EQUAL(0, errors);
  service.loop();
  TEST_ASSERT_EQUAL(1, errors);
  g_esp_ota.end = ESP_OK;
  esp_timer_mock::reset();
  run_prepare_loop(service);
  TEST_ASSERT_TRUE(req.upload(service) == UploadResult::ACCEPTED);
  TEST_ASSERT_TRUE(req.error.empty());
  TEST_ASSERT_EQUAL(0, catalog_prepares);
  const auto installed = service.status();
  TEST_ASSERT_TRUE(installed.state == EspectreOtaState::REBOOT_SCHEDULED);
  TEST_ASSERT_TRUE(installed.busy);
  TEST_ASSERT_EQUAL_STRING("3.3.0", installed.target_version.c_str());
  TEST_ASSERT_FALSE(service.start_update(req.current));
  TEST_ASSERT_TRUE(other.upload(service) == UploadResult::BUSY);
  TEST_ASSERT_EQUAL(0, ready);
  TEST_ASSERT_TRUE(service.reboot_at_us_ > esp_timer_mock::time_us);
  service.loop();
  TEST_ASSERT_EQUAL(1, ready);
  TEST_ASSERT_TRUE(service.reboot_at_us_ > esp_timer_mock::time_us);
  esp_timer_mock::advance(1000000);
  service.loop();
  TEST_ASSERT_TRUE(service.reboot_at_us_ == 0);
  TEST_ASSERT_EQUAL(1, ready);
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_local_ota_service_requires_native_admission_and_known_version);
  RUN_TEST(test_local_ota_service_validates_header_and_action_before_pausing_sensing);
  RUN_TEST(test_local_ota_service_releases_denied_and_expired_requests_on_loop);
  RUN_TEST(test_local_ota_service_delivers_failure_then_excludes_other_updates_until_reboot);
  RUN_TEST(test_local_ota_streams_fragmented_image_and_selects_verified_slot);
  RUN_TEST(test_local_ota_requires_a_newer_development_run_before_erasing);
  RUN_TEST(test_local_ota_only_accepts_matching_confirmation_and_valid_signature);
  RUN_TEST(test_local_ota_checks_slot_size_digest_and_descriptor_before_erase);
  RUN_TEST(test_local_ota_aborts_partial_writes_cancellation_and_digest_mismatch);
  RUN_TEST(test_local_ota_rejects_bad_signatures_and_trailing_data_before_boot_selection);
  RUN_TEST(test_legacy_ota_service_rejects_channels_it_cannot_honor);
  RUN_TEST(test_https_ota_manifest_parser_selects_frontend_chip_and_ota_image);
  RUN_TEST(test_https_ota_manifest_parser_rejects_missing_or_ambiguous_targets);
  RUN_TEST(test_https_ota_manifest_parser_validates_catalog_metadata);
  RUN_TEST(test_https_ota_fetch_enforces_status_and_manifest_size);
  RUN_TEST(test_https_ota_fetch_preserves_fragmented_manifest_bytes);
  RUN_TEST(test_https_ota_fetch_handles_allocation_failure_and_retries);
  RUN_TEST(test_https_ota_check_updates_status_and_delivers_callback);
  RUN_TEST(test_https_ota_channel_override_selects_the_native_target_for_one_request);
  RUN_TEST(test_https_ota_update_checks_channel_and_version_before_installing);
  RUN_TEST(test_https_ota_update_applies_newer_image_and_delivers_completion_once);
  RUN_TEST(test_https_ota_unconfirmed_update_refuses_same_older_or_unordered_versions);
  RUN_TEST(test_https_ota_resolves_both_switches_and_confirmed_installs);
  RUN_TEST(test_https_ota_requires_an_explicit_channel_for_a_switch);
  RUN_TEST(test_https_ota_rechecks_confirmation_before_preparing);
  RUN_TEST(test_https_ota_checks_downloaded_image_and_aborts_before_activation);
  RUN_TEST(test_https_ota_failure_retains_target_and_allows_retry);
  RUN_TEST(test_https_ota_check_rejects_unordered_version_and_bad_manifest);
  RUN_TEST(test_https_ota_fetch_releases_client_after_transport_error);
  return UNITY_END();
}

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;
  return process();
}
