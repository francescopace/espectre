/*
 * ESPectre - WiFi Provisioning Service Unit Tests
 *
 * Unit tests for WiFi Provisioning Service.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

#include "device_config_store.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_private/usb_console.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "improv.h"
#include "improv_serial_service.h"
#include "nvs.h"
#include "standalone_wifi_service.h"
#include "wifi_provisioning_service.h"

using namespace espectre;

namespace {

struct CdcConsole {
  std::vector<uint8_t> input;
  std::vector<uint8_t> output;
  bool busy{false};
  vprintf_like_t log_sink{nullptr};
};

CdcConsole cdc;

int write_console_log(const char *format, va_list) {
  cdc.output.insert(cdc.output.end(), format, format + std::strlen(format));
  return static_cast<int>(std::strlen(format));
}

void emit_console_log(const char *format, ...) {
  va_list args;
  va_start(args, format);
  cdc.log_sink(format, args);
  va_end(args);
}

}  // namespace

vprintf_like_t esp_log_set_vprintf(vprintf_like_t func) {
  return std::exchange(cdc.log_sink, func);
}

ssize_t esp_usb_console_read_buf(char *buf, size_t size) {
  const size_t count = std::min(size, cdc.input.size());
  std::copy_n(cdc.input.begin(), count, buf);
  cdc.input.erase(cdc.input.begin(), cdc.input.begin() + count);
  return static_cast<ssize_t>(count);
}

ssize_t esp_usb_console_write_buf(const char *buf, size_t size) {
  if (cdc.busy) return 0;
  const size_t count = std::min<size_t>(64U, size);
  cdc.output.insert(cdc.output.end(), buf, buf + count);
  cdc.busy = count < size;
  return static_cast<ssize_t>(count);
}

namespace {

struct CapturedImprovFrame {
  uint8_t type{0U};
  std::vector<uint8_t> payload;
};

std::vector<uint8_t> make_improv_rpc_frame(uint8_t command, const std::vector<uint8_t> &command_data = {}) {
  std::vector<uint8_t> frame{'I', 'M', 'P', 'R', 'O', 'V', 1U, improv::TYPE_RPC};
  const size_t payload_length = command_data.size() + 2U;
  frame.push_back(static_cast<uint8_t>(payload_length));
  frame.push_back(command);
  frame.push_back(static_cast<uint8_t>(command_data.size()));
  frame.insert(frame.end(), command_data.begin(), command_data.end());
  uint8_t checksum = 0U;
  for (uint8_t byte : frame) {
    checksum = static_cast<uint8_t>(checksum + byte);
  }
  frame.push_back(checksum);
  return frame;
}

std::vector<CapturedImprovFrame> parse_improv_frames(const std::vector<uint8_t> &bytes) {
  constexpr uint8_t header[] = {'I', 'M', 'P', 'R', 'O', 'V'};
  std::vector<CapturedImprovFrame> frames;
  size_t position = 0U;
  while (position + 10U <= bytes.size()) {
    if (!std::equal(std::begin(header), std::end(header), bytes.begin() + position)) {
      ++position;
      continue;
    }
    const size_t payload_length = bytes[position + 8U];
    const size_t frame_length = 10U + payload_length;
    if (position + frame_length > bytes.size()) {
      break;
    }
    uint8_t checksum = 0U;
    for (size_t index = position; index < position + frame_length - 1U; ++index) {
      checksum = static_cast<uint8_t>(checksum + bytes[index]);
    }
    TEST_ASSERT_EQUAL_UINT8(checksum, bytes[position + frame_length - 1U]);
    TEST_ASSERT_TRUE(position + frame_length < bytes.size());
    TEST_ASSERT_EQUAL_UINT8('\n', bytes[position + frame_length]);
    frames.push_back(CapturedImprovFrame{
        bytes[position + 7U],
        std::vector<uint8_t>(bytes.begin() + position + 9U, bytes.begin() + position + 9U + payload_length),
    });
    position += frame_length + 1U;
  }
  return frames;
}

std::vector<std::string> parse_improv_rpc_strings(const CapturedImprovFrame &frame, uint8_t expected_command) {
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_RPC_RESPONSE, frame.type);
  TEST_ASSERT_TRUE(frame.payload.size() >= 2U);
  TEST_ASSERT_EQUAL_UINT8(expected_command, frame.payload[0]);
  TEST_ASSERT_EQUAL_UINT8(frame.payload.size() - 2U, frame.payload[1]);
  std::vector<std::string> values;
  size_t position = 2U;
  while (position < frame.payload.size()) {
    const size_t length = frame.payload[position++];
    TEST_ASSERT_TRUE(position + length <= frame.payload.size());
    values.emplace_back(reinterpret_cast<const char *>(frame.payload.data() + position), length);
    position += length;
  }
  return values;
}

WifiProvisioningDefaults make_defaults() {
  WifiProvisioningDefaults defaults;
  defaults.ssid = "DefaultSSID";
  defaults.password = "default-secret";
  defaults.bssid = "11:22:33:44:55:66";
  defaults.channel = 6;
  defaults.max_retry = 4;
  defaults.manage_csi_lifecycle = false;
  return defaults;
}

ImprovSerialServiceConfig make_improv_wifi_config(WifiProvisioningService *provisioning,
                                                  StandaloneWifiService *manager,
                                                  std::string hardware_variant = "esp32c3") {
  ImprovSerialServiceConfig config;
  config.firmware_name = "ESPectre Native";
  config.firmware_version = "3.0.0-test";
  config.hardware_variant = std::move(hardware_variant);
  config.device_name = "ESPectre test device";
  config.device_url = []() {
    return "https://espectre.dev/tools/device-settings/?target=192.168.1.42";
  };
  config.begin_provisioning = [provisioning](const std::string &ssid,
                                             const std::string &password,
                                             std::string *message) {
    return provisioning->begin_serial_provisioning(ssid, password, message);
  };
  config.provisioning_state = [provisioning]() {
    switch (provisioning->apply_state()) {
      case WifiProvisioningApplyState::APPLIED:
        return ImprovSerialProvisioningState::APPLIED;
      case WifiProvisioningApplyState::ROLLED_BACK:
      case WifiProvisioningApplyState::RECOVERY_REQUIRED:
        return ImprovSerialProvisioningState::FAILED;
      case WifiProvisioningApplyState::VERIFYING:
      case WifiProvisioningApplyState::ROLLING_BACK:
        return ImprovSerialProvisioningState::PENDING;
      case WifiProvisioningApplyState::IDLE:
      default:
        return ImprovSerialProvisioningState::IDLE;
    }
  };
  config.network_connected = [manager]() {
    StandaloneWifiInfo info;
    return manager->get_info(&info) && info.connected && info.ip_address[0] != '\0';
  };
  return config;
}

void emit_got_ip(StandaloneWifiService *manager) {
  const uint8_t candidate_bssid[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  std::copy(std::begin(candidate_bssid), std::end(candidate_bssid),
            g_esp_wifi_mock.current_ap_info.bssid);
  ip_event_got_ip_t event{};
  event.ip_info.ip.addr = 0x0101A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &event);
  manager->loop();
}

}  // namespace

void setUp(void) {
  esp_event_mock_reset();
  esp_wifi_mock_reset();
  nvs_mock_reset();
  esp_timer_mock::reset(0, 0);
}

void tearDown(void) {}

void test_wifi_provisioning_apply_states_have_stable_protocol_names(void) {
  TEST_ASSERT_EQUAL_STRING("idle", wifi_provisioning_apply_state_name(WifiProvisioningApplyState::IDLE));
  TEST_ASSERT_EQUAL_STRING("verifying", wifi_provisioning_apply_state_name(WifiProvisioningApplyState::VERIFYING));
  TEST_ASSERT_EQUAL_STRING("rolling_back",
                           wifi_provisioning_apply_state_name(WifiProvisioningApplyState::ROLLING_BACK));
  TEST_ASSERT_EQUAL_STRING("applied", wifi_provisioning_apply_state_name(WifiProvisioningApplyState::APPLIED));
  TEST_ASSERT_EQUAL_STRING("rolled_back",
                           wifi_provisioning_apply_state_name(WifiProvisioningApplyState::ROLLED_BACK));
  TEST_ASSERT_EQUAL_STRING("recovery_required",
                           wifi_provisioning_apply_state_name(WifiProvisioningApplyState::RECOVERY_REQUIRED));
  TEST_ASSERT_EQUAL_STRING("idle", wifi_provisioning_apply_state_name(static_cast<WifiProvisioningApplyState>(255)));
}

void test_single_band_station_rejects_runtime_band_selection(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  std::string message;
  for (const char *band : {"auto", "2g", "5g"}) {
    TEST_ASSERT_FALSE(service.handle_command(std::string("SET_WIFI_BAND:band=") + band, &message));
    TEST_ASSERT_FALSE(service.apply_pending());
    TEST_ASSERT_EQUAL(0U, service.band_change_id());
  }
}

void test_wifi_provisioning_rejects_invalid_candidates_without_persistence(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  const std::string original_ssid = service.config().ssid;
  std::string message;
  for (const std::string &command : {
      std::string("SET_WIFI_BSSID:bssid"),
      std::string("SET_WIFI_BSSID:force=true"),
      std::string("SET_WIFI_BSSID:bssid=&bssid="),
      std::string("SET_WIFI_BSSID:bssid=&force=invalid"),
      std::string("SET_WIFI_BSSID:bssid=aa-bb-cc-dd-ee-ff"),
      std::string("SET_WIFI_BSSID:bssid=gg:bb:cc:dd:ee:ff")}) {
    TEST_ASSERT_FALSE(service.handle_command(command, &message));
    TEST_ASSERT_FALSE(service.apply_pending());
    TEST_ASSERT_EQUAL_STRING(original_ssid.c_str(), service.config().ssid.c_str());
  }
  for (const auto &credentials : {
      std::make_pair(std::string(), std::string()),
      std::make_pair(std::string(33, 's'), std::string()),
      std::make_pair(std::string("ValidSSID"), std::string(64, 'p'))}) {
    TEST_ASSERT_FALSE(service.begin_serial_provisioning(credentials.first, credentials.second, &message));
    TEST_ASSERT_FALSE(service.apply_pending());
  }
  nvs_mock_set_open_result(ESP_FAIL);
  TEST_ASSERT_FALSE(service.begin_serial_provisioning("ValidSSID", "password", &message));
  TEST_ASSERT_FALSE(service.apply_pending());
  TEST_ASSERT_EQUAL_STRING(original_ssid.c_str(), service.config().ssid.c_str());
  manager.shutdown();
}

void test_wifi_provisioning_scan_failure_resumes_runtime_and_permits_retry(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  int prepared = 0;
  int resumed = 0;
  int changes = 0;
  service.set_scan_callbacks([&]() { prepared++; }, [&]() { resumed++; });
  service.set_change_callback([&]() { changes++; });
  std::string message;
  g_esp_wifi_mock.scan_start_result = ESP_FAIL;
  TEST_ASSERT_FALSE(service.request_access_point_scan(&message));
  TEST_ASSERT_FALSE(service.scan_pending());
  TEST_ASSERT_EQUAL(1, prepared);
  TEST_ASSERT_EQUAL(1, resumed);
  g_esp_wifi_mock.scan_start_result = ESP_OK;
  TEST_ASSERT_TRUE(service.request_access_point_scan(&message));
  TEST_ASSERT_FALSE(service.request_access_point_scan(&message));
  TEST_ASSERT_FALSE(service.handle_command("SET_WIFI_BSSID:bssid=", &message));
  wifi_event_sta_scan_done_t event{};
  event.status = 1U;
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &event);
  manager.loop();
  TEST_ASSERT_FALSE(service.scan_pending());
  TEST_ASSERT_TRUE(service.access_points().empty());
  TEST_ASSERT_EQUAL(2, prepared);
  TEST_ASSERT_EQUAL(2, resumed);
  TEST_ASSERT_EQUAL(4, changes);
  manager.shutdown();
}

void test_wifi_provisioning_missing_manager_or_credentials_block_radio_operations(void) {
  WifiProvisioningService absent(nullptr);
  std::string message;
  TEST_ASSERT_FALSE(absent.request_access_point_scan(&message));
  TEST_ASSERT_FALSE(absent.apply_live(&message));
  TEST_ASSERT_EQUAL(ESP_ERR_INVALID_STATE, absent.setup_station(make_defaults()));
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(WifiProvisioningDefaults{}));
  TEST_ASSERT_FALSE(service.request_access_point_scan(&message));
  TEST_ASSERT_FALSE(service.handle_command("SET_WIFI_BSSID:bssid=aa:bb:cc:dd:ee:ff", &message));
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.connect_call_count);
  manager.shutdown();
}

void test_wifi_provisioning_failed_verification_and_rollback_require_recovery(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  auto defaults = make_defaults();
  defaults.candidate_timeout_ms = 1000U;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(defaults));
  std::string message;
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("Candidate", "password", &message));
  TEST_ASSERT_FALSE(service.begin_serial_provisioning("Second", "password", &message));
  TEST_ASSERT_FALSE(service.handle_command("CLEAR_WIFI", &message));
  service.loop();
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_FALSE(service.apply_pending());
  TEST_ASSERT_EQUAL_STRING(defaults.ssid, service.config().ssid.c_str());
  manager.shutdown();
}

void test_wifi_provisioning_loads_defaults_when_no_saved_config(void) {
  WifiProvisioningService service(nullptr);

  TEST_ASSERT_EQUAL(ESP_OK, service.load_or_set_defaults(make_defaults()));

  TEST_ASSERT_EQUAL(ESP_OK, service.last_load_result());
  TEST_ASSERT_FALSE(service.config().has_saved_config);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", service.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("default-secret", service.config().password.c_str());
  TEST_ASSERT_EQUAL_STRING("11:22:33:44:55:66", service.config().bssid.c_str());
  TEST_ASSERT_EQUAL_UINT8(6, service.config().channel);
  TEST_ASSERT_TRUE(service.config().band_policy == WifiBandPolicy::BAND_2G);
  TEST_ASSERT_TRUE(service.password_set());
}

void test_wifi_provisioning_loads_saved_config(void) {
  StoredWifiConfig saved;
  saved.ssid = "SavedSSID";
  saved.password = "saved-secret";
  saved.bssid = "aa:bb:cc:dd:ee:ff";
  saved.channel = 11;
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  WifiProvisioningService service(nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, service.load_or_set_defaults(make_defaults()));

  TEST_ASSERT_TRUE(service.config().has_saved_config);
  TEST_ASSERT_EQUAL_STRING("SavedSSID", service.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("saved-secret", service.config().password.c_str());
  TEST_ASSERT_EQUAL_STRING("aa:bb:cc:dd:ee:ff", service.config().bssid.c_str());
  TEST_ASSERT_EQUAL_UINT8(11, service.config().channel);
  TEST_ASSERT_TRUE(service.config().band_policy == WifiBandPolicy::BAND_2G);
}

void test_wifi_provisioning_normalizes_an_incompatible_stored_channel(void) {
  StoredWifiConfig saved;
  saved.ssid = "SavedSSID";
  saved.channel = 36;
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  WifiProvisioningService service(nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, service.load_or_set_defaults(make_defaults()));
  TEST_ASSERT_TRUE(service.config().has_saved_config);
  TEST_ASSERT_EQUAL_UINT8(0, service.config().channel);

  StoredWifiConfig normalized;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&normalized));
  TEST_ASSERT_EQUAL_UINT8(0, normalized.channel);
}

void test_wifi_provisioning_records_load_error_and_falls_back_to_defaults(void) {
  nvs_mock_set_open_result(ESP_FAIL);
  WifiProvisioningService service(nullptr);

  TEST_ASSERT_EQUAL(ESP_OK, service.load_or_set_defaults(make_defaults()));

  TEST_ASSERT_EQUAL(ESP_FAIL, service.last_load_result());
  TEST_ASSERT_FALSE(service.config().has_saved_config);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", service.config().ssid.c_str());
}

void test_wifi_provisioning_bssid_command_validates_and_persists_selection(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));

  TEST_ASSERT_FALSE(service.handle_command("SET_WIFI_BSSID:ssid=Lab", &message));
  TEST_ASSERT_EQUAL_STRING(
      "set Wi-Fi BSSID requires bssid and optional boolean force fields",
      message.c_str());
  TEST_ASSERT_FALSE(service.handle_command("SET_WIFI_BSSID:bssid=not-a-bssid", &message));
  TEST_ASSERT_EQUAL_STRING("BSSID must be empty or 17 chars", message.c_str());

  TEST_ASSERT_TRUE(service.handle_command("SET_WIFI_BSSID:bssid=aa%3Abb%3Acc%3Add%3Aee%3Aff", &message));
  TEST_ASSERT_TRUE(service.apply_pending());
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  service.loop();

  StoredWifiConfig before_verification;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&before_verification));
  TEST_ASSERT_FALSE(before_verification.has_saved_config);

  emit_got_ip(&manager);
  TEST_ASSERT_FALSE(service.apply_pending());
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::APPLIED);

  WifiProvisioningService reloaded(nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, reloaded.load_or_set_defaults(make_defaults()));
  TEST_ASSERT_TRUE(reloaded.config().has_saved_config);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", reloaded.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("default-secret", reloaded.config().password.c_str());
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", reloaded.config().bssid.c_str());
  TEST_ASSERT_EQUAL_UINT8(0U, reloaded.config().channel);
  TEST_ASSERT_TRUE(reloaded.config().has_saved_band_policy);
  TEST_ASSERT_TRUE(reloaded.config().band_policy == WifiBandPolicy::BAND_2G);
}

void test_wifi_provisioning_bssid_selection_updates_wifi_manager_live(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_TRUE(service.handle_command("SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF", &message));

  TEST_ASSERT_EQUAL_STRING("Wi-Fi candidate accepted; reconnect after address verification", message.c_str());
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_config_call_count);
  service.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  TEST_ASSERT_EQUAL_STRING("default-secret", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.password));
  TEST_ASSERT_TRUE(g_esp_wifi_mock.last_config.sta.bssid_set);
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.last_config.sta.channel);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", service.config().ssid.c_str());

  emit_got_ip(&manager);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", service.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", service.config().bssid.c_str());
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::APPLIED);
}

void test_wifi_provisioning_bssid_force_controls_active_association_reapply(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  const uint8_t active_bssid[6] = {0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  std::copy(std::begin(active_bssid), std::end(active_bssid),
            g_esp_wifi_mock.current_ap_info.bssid);
  const int initial_set_config_calls = g_esp_wifi_mock.set_config_call_count;

  TEST_ASSERT_TRUE(service.handle_command(
      "SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF", &message));
  TEST_ASSERT_FALSE(service.apply_pending());
  TEST_ASSERT_EQUAL_STRING("Wi-Fi BSSID pin verified and saved", message.c_str());
  TEST_ASSERT_EQUAL(initial_set_config_calls, g_esp_wifi_mock.set_config_call_count);

  TEST_ASSERT_TRUE(service.handle_command(
      "SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF&force=true", &message));
  TEST_ASSERT_TRUE(service.apply_pending());
  service.loop();
  TEST_ASSERT_TRUE(g_esp_wifi_mock.set_config_call_count > initial_set_config_calls);
}

void test_wifi_provisioning_stages_standard_improv_credentials_without_radio_lock(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("Improv Network", "serial-secret", &message));

  TEST_ASSERT_EQUAL_STRING("Wi-Fi candidate accepted; reconnect after address verification", message.c_str());
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  service.loop();
  TEST_ASSERT_EQUAL_STRING("Improv Network", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  TEST_ASSERT_EQUAL_STRING("serial-secret", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.password));
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_config.sta.bssid_set);
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.last_config.sta.channel);

  StoredWifiConfig before_verification;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&before_verification));
  TEST_ASSERT_FALSE(before_verification.has_saved_config);

  emit_got_ip(&manager);
  TEST_ASSERT_EQUAL_STRING("Improv Network", service.config().ssid.c_str());
  TEST_ASSERT_TRUE(service.config().has_saved_config);
}

void test_wifi_provisioning_rejects_overlapping_direct_and_improv_candidates(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;

  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("First", "first-secret", &message));
  service.loop();
  TEST_ASSERT_FALSE(service.handle_command("SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF", &message));
  TEST_ASSERT_EQUAL_STRING("Wi-Fi configuration change already in progress", message.c_str());
  TEST_ASSERT_EQUAL_STRING("First", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
}

void test_improv_first_setup_reports_failure_and_allows_retry_without_an_ip(void) {
  StandaloneWifiService manager;
  WifiProvisioningService provisioning(&manager);
  const WifiProvisioningDefaults defaults;
  TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(defaults));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  int resumed = 0;
  int completed = 0;
  provisioning.set_reconfigure_callbacks({}, [&]() { ++resumed; });
  provisioning.set_apply_completed_callback([&]() { ++completed; });
  cdc = {};
  esp_log_set_vprintf(write_console_log);
  ImprovSerialService serial;
  TEST_ASSERT_TRUE(serial.setup(make_improv_wifi_config(&provisioning, &manager)));
  cdc.input = make_improv_rpc_frame(improv::WIFI_SETTINGS,
                                    {3U, 'l', 'a', 'b', 8U, 't', 'e', 's', 't', 'p', 'a', 's', 's'});
  serial.loop();
  provisioning.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.connect_call_count);
  cdc.output.clear();

  esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
  provisioning.loop();
  serial.loop();
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_TRUE(cdc.output.empty());

  // The driver can now clear the failed credentials. An empty SSID never gets an IP.
  wifi_event_sta_disconnected_t disconnected{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  manager.loop();
  provisioning.loop();
  serial.loop();
  TEST_ASSERT_TRUE(provisioning.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_FALSE(provisioning.apply_pending());
  TEST_ASSERT_EQUAL(1, resumed);
  TEST_ASSERT_EQUAL(1, completed);
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.current_config.sta.ssid[0]);
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.current_config.sta.password[0]);
  StoredWifiConfig pending;
  bool has_pending = true;
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&pending, &has_pending));
  TEST_ASSERT_FALSE(has_pending);
  const auto frames = parse_improv_frames(cdc.output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_ERROR_STATE, frames[0].type);
  TEST_ASSERT_EQUAL_UINT8(improv::ERROR_UNABLE_TO_CONNECT, frames[0].payload[0]);
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_AUTHORIZED, frames[1].payload[0]);

  cdc.input = make_improv_rpc_frame(improv::WIFI_SETTINGS, {3U, 'n', 'e', 'w', 0U});
  serial.loop();
  provisioning.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  emit_got_ip(&manager);
  TEST_ASSERT_TRUE(provisioning.apply_state() == WifiProvisioningApplyState::APPLIED);
  TEST_ASSERT_EQUAL_STRING("new", provisioning.config().ssid.c_str());
  manager.shutdown();
}

void test_wifi_first_setup_finishes_when_idle_unless_the_journal_cannot_clear(void) {
  for (const bool journal_failure : {false, true}) {
    StandaloneWifiService manager;
    WifiProvisioningService provisioning(&manager);
    WifiProvisioningDefaults defaults;
    defaults.max_retry = 0;
    TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(defaults));
    TEST_ASSERT_EQUAL(ESP_OK, manager.start());
    int resumed = 0;
    provisioning.set_reconfigure_callbacks({}, [&]() { ++resumed; });
    TEST_ASSERT_TRUE(provisioning.begin_serial_provisioning("Candidate", "", nullptr));
    provisioning.loop();
    esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
    wifi_event_sta_disconnected_t disconnected{};
    esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
    manager.loop();
    if (journal_failure) nvs_mock_set_open_result(ESP_FAIL);
    provisioning.loop();
    const auto expected = journal_failure ? WifiProvisioningApplyState::RECOVERY_REQUIRED
                                          : WifiProvisioningApplyState::ROLLED_BACK;
    TEST_ASSERT_TRUE(provisioning.apply_state() == expected);
    TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.disconnect_call_count);
    TEST_ASSERT_EQUAL(1, resumed);
    manager.shutdown();
  }
}

void test_wifi_first_setup_preserves_a_deferred_rollback_error(void) {
  StandaloneWifiService manager;
  WifiProvisioningService provisioning(&manager);
  const WifiProvisioningDefaults defaults;
  TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(defaults));
  TEST_ASSERT_TRUE(provisioning.begin_serial_provisioning("Candidate", "", nullptr));
  provisioning.loop();

  bool radio_ready = false;
  manager.set_radio_work_ready_callback([&]() { return radio_ready; });
  esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
  provisioning.loop();
  TEST_ASSERT_TRUE(provisioning.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_FALSE(manager.station_update_result().has_value());
  const int next = g_esp_wifi_mock.set_config_call_count;
  TEST_ASSERT_TRUE(static_cast<size_t>(next) < std::size(g_esp_wifi_mock.set_config_results));
  g_esp_wifi_mock.set_config_results[next] = ESP_FAIL;
  g_esp_wifi_mock.set_config_result_count = next + 1;
  radio_ready = true;
  manager.loop();
  provisioning.loop();
  TEST_ASSERT_TRUE(manager.station_update_result() == ESP_FAIL);
  TEST_ASSERT_TRUE(provisioning.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  emit_got_ip(&manager);
  TEST_ASSERT_TRUE(manager.station_update_result() == ESP_FAIL);
  manager.shutdown();
}

void test_improv_serial_reports_info_and_completes_verified_provisioning(void) {
  StandaloneWifiService manager;
  WifiProvisioningService wifi_provisioning(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, wifi_provisioning.setup_station(make_defaults()));

  std::vector<uint8_t> input;
  size_t input_position = 0U;
  std::vector<uint8_t> output;
  bool tx_busy = false;
  ImprovSerialService service(
      [&input, &input_position](uint8_t *data, size_t capacity) {
        const size_t available = input.size() - input_position;
        const size_t count = std::min(capacity, available);
        if (count > 0U) {
          std::memcpy(data, input.data() + input_position, count);
          input_position += count;
        }
        return static_cast<int>(count);
      },
      [&output, &tx_busy](const uint8_t *data, size_t length) {
        if (tx_busy) return 0;
        const size_t count = std::min<size_t>(64U, length);
        output.insert(output.end(), data, data + count);
        tx_busy = count < length;
        return static_cast<int>(count);
      });
  TEST_ASSERT_TRUE(service.setup(make_improv_wifi_config(&wifi_provisioning, &manager)));

  std::vector<CapturedImprovFrame> frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_ERROR_STATE, frames[0].type);
  TEST_ASSERT_EQUAL_UINT8(improv::ERROR_NONE, frames[0].payload[0]);
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_AUTHORIZED, frames[1].payload[0]);

  output.clear();
  input = make_improv_rpc_frame(improv::GET_DEVICE_INFO);
  input_position = 0U;
  service.loop();
  // Both the device info and provisioning URL span multiple CDC packets.
  TEST_ASSERT_TRUE(tx_busy);
  tx_busy = false;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  const std::vector<std::string> info = parse_improv_rpc_strings(frames[1], improv::GET_DEVICE_INFO);
  TEST_ASSERT_EQUAL(6U, info.size());
  TEST_ASSERT_EQUAL_STRING("ESPectre Native", info[0].c_str());
  TEST_ASSERT_EQUAL_STRING("3.0.0-test", info[1].c_str());
  TEST_ASSERT_EQUAL_STRING("esp32c3", info[2].c_str());
  TEST_ASSERT_EQUAL_STRING("ESPectre test device", info[3].c_str());
  TEST_ASSERT_EQUAL_STRING("ESP-IDF", info[4].c_str());

  const std::string ssid(32, 'S');
  const std::string password(63, 'p');
  std::vector<uint8_t> wifi_data{static_cast<uint8_t>(ssid.size())};
  wifi_data.insert(wifi_data.end(), ssid.begin(), ssid.end());
  wifi_data.push_back(static_cast<uint8_t>(password.size()));
  wifi_data.insert(wifi_data.end(), password.begin(), password.end());
  output.clear();
  input = make_improv_rpc_frame(improv::WIFI_SETTINGS, wifi_data);
  input_position = 0U;
  // A full-length credential frame spans two console reads.
  service.loop();
  TEST_ASSERT_TRUE(input_position < input.size());
  service.loop();
  wifi_provisioning.loop();

  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_PROVISIONING, frames[1].payload[0]);
  TEST_ASSERT_EQUAL(0, std::memcmp(ssid.data(), g_esp_wifi_mock.last_config.sta.ssid, ssid.size()));
  TEST_ASSERT_EQUAL_STRING(password.c_str(), reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.password));
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_config.sta.bssid_set);
  TEST_ASSERT_TRUE(std::search(output.begin(), output.end(), password.begin(), password.end()) == output.end());

  output.clear();
  input = make_improv_rpc_frame(improv::GET_CURRENT_STATE);
  input_position = 0U;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_PROVISIONING, frames[1].payload[0]);

  output.clear();
  emit_got_ip(&manager);
  service.loop();
  TEST_ASSERT_TRUE(tx_busy);
  tx_busy = false;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[0].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_PROVISIONED, frames[0].payload[0]);
  const std::vector<std::string> result = parse_improv_rpc_strings(frames[1], improv::WIFI_SETTINGS);
  TEST_ASSERT_EQUAL(1U, result.size());
  TEST_ASSERT_EQUAL_STRING("https://espectre.dev/tools/device-settings/?target=192.168.1.42", result[0].c_str());
  TEST_ASSERT_EQUAL_STRING(ssid.c_str(), wifi_provisioning.config().ssid.c_str());
}

void test_improv_cdc_excludes_logs_until_the_frame_completes_or_is_cancelled(void) {
  StandaloneWifiService manager;
  WifiProvisioningService provisioning(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(make_defaults()));
  cdc = {};
  esp_log_set_vprintf(write_console_log);
  ImprovSerialService service;
  TEST_ASSERT_TRUE(service.setup(make_improv_wifi_config(&provisioning, &manager, "esp32s2")));

  cdc.output.clear();
  cdc.input = make_improv_rpc_frame(improv::GET_DEVICE_INFO);
  service.loop();
  TEST_ASSERT_TRUE(cdc.busy);
  const size_t partial_size = cdc.output.size();
  emit_console_log("wifi: connected\n");
  service.loop();
  TEST_ASSERT_EQUAL(partial_size, cdc.output.size());
  cdc.busy = false;
  service.loop();
  const auto frames = parse_improv_frames(cdc.output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  const auto info = parse_improv_rpc_strings(frames[1], improv::GET_DEVICE_INFO);
  TEST_ASSERT_EQUAL(6U, info.size());
  TEST_ASSERT_EQUAL_STRING("esp32s2", info[2].c_str());

  cdc.output.clear();
  emit_console_log("ready\n");
  TEST_ASSERT_EQUAL(6U, cdc.output.size());
  cdc.input = make_improv_rpc_frame(improv::GET_DEVICE_INFO);
  service.loop();
  TEST_ASSERT_TRUE(cdc.busy);
  service.shutdown();
  TEST_ASSERT_TRUE(cdc.log_sink == write_console_log);
  cdc.output.clear();
  emit_console_log("stopped\n");
  TEST_ASSERT_EQUAL(8U, cdc.output.size());

  // The host is still stalled. No new frame has started, so logs can resume.
  TEST_ASSERT_TRUE(service.setup(make_improv_wifi_config(&provisioning, &manager, "esp32s2")));
  cdc.output.clear();
  emit_console_log("retry\n");
  TEST_ASSERT_EQUAL(6U, cdc.output.size());
  cdc.busy = false;
  service.loop();
  TEST_ASSERT_EQUAL(2U, parse_improv_frames(cdc.output).size());
}

void test_improv_cdc_releases_console_ownership_on_destruction(void) {
  StandaloneWifiService manager;
  WifiProvisioningService provisioning(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, provisioning.setup_station(make_defaults()));
  const auto config = make_improv_wifi_config(&provisioning, &manager, "esp32s2");
  cdc = {};
  esp_log_set_vprintf(write_console_log);
  ImprovSerialService next;
  {
    ImprovSerialService first;
    TEST_ASSERT_TRUE(first.setup(config));
    cdc.input = make_improv_rpc_frame(improv::GET_DEVICE_INFO);
    first.loop();
    TEST_ASSERT_TRUE(cdc.busy);
    TEST_ASSERT_FALSE(next.setup(config));
    const size_t partial_size = cdc.output.size();
    emit_console_log("still in progress\n");
    TEST_ASSERT_EQUAL(partial_size, cdc.output.size());
  }
  TEST_ASSERT_TRUE(cdc.log_sink == write_console_log);
  cdc.busy = false;
  cdc.output.clear();
  TEST_ASSERT_TRUE(next.setup(config));
  TEST_ASSERT_EQUAL(2U, parse_improv_frames(cdc.output).size());
}

void test_improv_serial_flushes_partial_writes_without_blocking(void) {
  StandaloneWifiService manager;
  WifiProvisioningService wifi_provisioning(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, wifi_provisioning.setup_station(make_defaults()));

  std::vector<uint8_t> output;
  bool output_busy = true;
  unsigned read_calls = 0U;
  ImprovSerialService service(
      [&read_calls](uint8_t *, size_t) { ++read_calls; return 0; },
      [&output, &output_busy](const uint8_t *data, size_t length) {
        if (output_busy) return 0;
        const size_t written = std::min<size_t>(3U, length);
        output.insert(output.end(), data, data + written);
        return static_cast<int>(written);
      });
  TEST_ASSERT_TRUE(service.setup(
      make_improv_wifi_config(&wifi_provisioning, &manager, "esp32s2")));

  for (int iteration = 0; iteration < 10; ++iteration) service.loop();
  TEST_ASSERT_EQUAL(10U, read_calls);
  TEST_ASSERT_TRUE(output.empty());
  output_busy = false;
  for (int iteration = 0; iteration < 8; ++iteration) {
    service.loop();
  }
  const std::vector<CapturedImprovFrame> frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_ERROR_STATE, frames[0].type);
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
}

void test_improv_serial_identity_mode_exposes_only_matter_identity_and_onboarding(void) {
  std::vector<uint8_t> input;
  size_t input_position = 0U;
  std::vector<uint8_t> output;
  ImprovSerialService service(
      [&input, &input_position](uint8_t *data, size_t capacity) {
        const size_t count = std::min(capacity, input.size() - input_position);
        if (count > 0U) {
          std::memcpy(data, input.data() + input_position, count);
          input_position += count;
        }
        return static_cast<int>(count);
      },
      [&output](const uint8_t *data, size_t length) {
        output.insert(output.end(), data, data + length);
        return static_cast<int>(length);
      });

  ImprovSerialServiceConfig config;
  config.firmware_name = "ESPectre Matter";
  config.firmware_version = "3.0.0-test";
  config.hardware_variant = "esp32s3";
  config.device_name = "ESPectre Matter test device";
  config.matter_onboarding = [](std::string *qr, std::string *manual_code) {
    *qr = "MT:TESTPAYLOAD";
    *manual_code = "12345678901";
    return true;
  };
  TEST_ASSERT_TRUE(service.setup(std::move(config)));

  output.clear();
  input = make_improv_rpc_frame(improv::GET_CURRENT_STATE);
  input_position = 0U;
  service.loop();
  std::vector<CapturedImprovFrame> frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_CURRENT_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::STATE_AUTHORIZED, frames[1].payload[0]);

  output.clear();
  input = make_improv_rpc_frame(improv::GET_DEVICE_INFO);
  input_position = 0U;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  const std::vector<std::string> info =
      parse_improv_rpc_strings(frames[1], improv::GET_DEVICE_INFO);
  TEST_ASSERT_EQUAL_STRING("ESPectre Matter", info[0].c_str());
  TEST_ASSERT_EQUAL_STRING("3.0.0-test", info[1].c_str());
  TEST_ASSERT_EQUAL_STRING("esp32s3", info[2].c_str());

  output.clear();
  input = make_improv_rpc_frame(kImprovGetMatterOnboardingCommand);
  input_position = 0U;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  const std::vector<std::string> onboarding =
      parse_improv_rpc_strings(frames[1], kImprovGetMatterOnboardingCommand);
  TEST_ASSERT_EQUAL(2U, onboarding.size());
  TEST_ASSERT_EQUAL_STRING("MT:TESTPAYLOAD", onboarding[0].c_str());
  TEST_ASSERT_EQUAL_STRING("12345678901", onboarding[1].c_str());

  output.clear();
  input = make_improv_rpc_frame(improv::WIFI_SETTINGS, {0U, 0U});
  input_position = 0U;
  service.loop();
  frames = parse_improv_frames(output);
  TEST_ASSERT_EQUAL(2U, frames.size());
  TEST_ASSERT_EQUAL_UINT8(improv::TYPE_ERROR_STATE, frames[1].type);
  TEST_ASSERT_EQUAL_UINT8(improv::ERROR_UNKNOWN_RPC, frames[1].payload[0]);
}

void test_wifi_provisioning_bssid_command_preserves_credentials(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;
  int prepare_calls = 0;
  int resume_calls = 0;
  int apply_completed_calls = 0;
  service.set_reconfigure_callbacks([&prepare_calls]() { ++prepare_calls; },
                                    [&resume_calls]() { ++resume_calls; });
  service.set_apply_completed_callback([&apply_completed_calls]() { ++apply_completed_calls; });

  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_TRUE(service.handle_command("SET_WIFI_BSSID:bssid=aa%3Abb%3Acc%3Add%3Aee%3Aff", &message));

  TEST_ASSERT_EQUAL_STRING("Wi-Fi candidate accepted; reconnect after address verification", message.c_str());
  TEST_ASSERT_TRUE(service.apply_pending());
  service.loop();
  TEST_ASSERT_EQUAL(1, prepare_calls);
  TEST_ASSERT_EQUAL(0, resume_calls);
  // An address from a different AP cannot complete the requested BSSID change.
  ip_event_got_ip_t wrong_ap{};
  wrong_ap.ip_info.ip.addr = 0x0201A8C0U;
  esp_event_mock_emit(IP_EVENT, IP_EVENT_STA_GOT_IP, &wrong_ap);
  manager.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  TEST_ASSERT_EQUAL(0, resume_calls);
  emit_got_ip(&manager);
  TEST_ASSERT_EQUAL(1, prepare_calls);
  TEST_ASSERT_EQUAL(1, resume_calls);
  TEST_ASSERT_EQUAL(1, apply_completed_calls);
  TEST_ASSERT_TRUE(service.config().has_saved_config);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", service.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("default-secret", service.config().password.c_str());
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", service.config().bssid.c_str());
  TEST_ASSERT_EQUAL_UINT8(0U, service.config().channel);
  TEST_ASSERT_EQUAL_STRING("DefaultSSID", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  TEST_ASSERT_EQUAL_STRING("default-secret", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.password));
  TEST_ASSERT_EQUAL_UINT8(0U, g_esp_wifi_mock.last_config.sta.channel);
}

void test_wifi_provisioning_scan_filters_provisioned_ssid_and_tracks_lifecycle(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  int prepare_calls = 0;
  int resume_calls = 0;
  service.set_scan_callbacks([&prepare_calls]() { ++prepare_calls; },
                             [&resume_calls]() { ++resume_calls; });
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());

  g_esp_wifi_mock.scan_ap_count = 3U;
  std::memcpy(g_esp_wifi_mock.scan_ap_records[0].ssid, "DefaultSSID", 12U);
  g_esp_wifi_mock.scan_ap_records[0].rssi = -67;
  g_esp_wifi_mock.scan_ap_records[0].primary = 11U;
  const uint8_t weak_bssid[6] = {0xA2, 0x11, 0x7C, 0x09, 0x88, 0x31};
  std::memcpy(g_esp_wifi_mock.scan_ap_records[0].bssid, weak_bssid, sizeof(weak_bssid));
  std::memcpy(g_esp_wifi_mock.scan_ap_records[1].ssid, "OtherSSID", 10U);
  g_esp_wifi_mock.scan_ap_records[1].rssi = -20;
  g_esp_wifi_mock.scan_ap_records[1].primary = 1U;
  std::memcpy(g_esp_wifi_mock.scan_ap_records[2].ssid, "DefaultSSID", 12U);
  g_esp_wifi_mock.scan_ap_records[2].rssi = -43;
  g_esp_wifi_mock.scan_ap_records[2].primary = 6U;
  const uint8_t strong_bssid[6] = {0xE6, 0xFA, 0xC4, 0x20, 0x19, 0xDE};
  std::memcpy(g_esp_wifi_mock.scan_ap_records[2].bssid, strong_bssid, sizeof(strong_bssid));

  std::string message;
  TEST_ASSERT_TRUE(service.request_access_point_scan(&message));
  TEST_ASSERT_TRUE(service.scan_pending());
  TEST_ASSERT_EQUAL(1, prepare_calls);
  TEST_ASSERT_EQUAL(0, resume_calls);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.scan_start_call_count);
  TEST_ASSERT_FALSE(g_esp_wifi_mock.last_scan_block);

  wifi_event_sta_scan_done_t scan_done{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &scan_done);
  manager.loop();

  TEST_ASSERT_FALSE(service.scan_pending());
  TEST_ASSERT_EQUAL(1, resume_calls);
  TEST_ASSERT_EQUAL(2U, service.access_points().size());
  TEST_ASSERT_EQUAL_STRING("E6:FA:C4:20:19:DE", service.access_points()[0].bssid.c_str());
  TEST_ASSERT_EQUAL_INT8(-43, service.access_points()[0].rssi_dbm);
  TEST_ASSERT_EQUAL_UINT8(6U, service.access_points()[0].channel);
  TEST_ASSERT_EQUAL_STRING("A2:11:7C:09:88:31", service.access_points()[1].bssid.c_str());
}

void test_wifi_provisioning_clear_command_erases_and_disconnects(void) {
  StoredWifiConfig saved;
  saved.ssid = "SavedSSID";
  saved.password = "saved-secret";
  saved.bssid = "AA:BB:CC:DD:EE:FF";
  saved.channel = 6U;
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  emit_got_ip(&manager);
  const int stop_calls = g_esp_wifi_mock.stop_call_count;
  const int disconnect_calls = g_esp_wifi_mock.disconnect_call_count;
  const int set_config_calls = g_esp_wifi_mock.set_config_call_count;
  const int connect_calls = g_esp_wifi_mock.connect_call_count;

  TEST_ASSERT_TRUE(service.handle_command("CLEAR_WIFI", &message));
  TEST_ASSERT_EQUAL_STRING("Wi-Fi config applied", message.c_str());
  TEST_ASSERT_FALSE(service.config().has_saved_config);
  TEST_ASSERT_TRUE(service.config().ssid.empty());
  TEST_ASSERT_TRUE(service.config().password.empty());
  TEST_ASSERT_TRUE(service.config().bssid.empty());
  TEST_ASSERT_EQUAL_UINT8(0U, service.config().channel);
  TEST_ASSERT_EQUAL(stop_calls, g_esp_wifi_mock.stop_call_count);
  TEST_ASSERT_EQUAL(disconnect_calls + 1, g_esp_wifi_mock.disconnect_call_count);
  TEST_ASSERT_EQUAL(set_config_calls, g_esp_wifi_mock.set_config_call_count);
  wifi_event_sta_disconnected_t disconnect_event{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnect_event);
  manager.loop();
  TEST_ASSERT_EQUAL(set_config_calls + 1, g_esp_wifi_mock.set_config_call_count);
  TEST_ASSERT_EQUAL_STRING("", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  TEST_ASSERT_EQUAL(connect_calls, g_esp_wifi_mock.connect_call_count);

  StoredWifiConfig after_clear;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&after_clear));
  TEST_ASSERT_FALSE(after_clear.has_saved_config);
  TEST_ASSERT_TRUE(after_clear.ssid.empty());
}

void test_wifi_provisioning_rolls_back_failed_bssid_to_last_good(void) {
  StoredWifiConfig saved;
  saved.ssid = "KnownGood";
  saved.password = "known-good-secret";
  saved.channel = 1U;
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  WifiProvisioningDefaults defaults = make_defaults();
  defaults.candidate_timeout_ms = 1000U;
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(defaults));

  TEST_ASSERT_TRUE(service.handle_command("SET_WIFI_BSSID:bssid=aa%3Abb%3Acc%3Add%3Aee%3Aff", &message));
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::VERIFYING);
  service.loop();

  esp_timer_mock::advance(1000000);
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_EQUAL_STRING("KnownGood", reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));

  StoredWifiConfig still_saved;
  TEST_ASSERT_EQUAL(ESP_OK, load_stored_wifi_config(&still_saved));
  TEST_ASSERT_EQUAL_STRING("KnownGood", still_saved.ssid.c_str());

  emit_got_ip(&manager);
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_EQUAL_STRING("KnownGood", service.config().ssid.c_str());
}

void test_wifi_provisioning_keeps_one_pause_when_the_driver_rejects_a_candidate(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  int prepared = 0;
  int resumed = 0;
  service.set_reconfigure_callbacks([&]() { ++prepared; }, [&]() { ++resumed; });
  g_esp_wifi_mock.connect_results[0] = ESP_FAIL;
  g_esp_wifi_mock.connect_result_count = 1;
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("Candidate", "", nullptr));
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_EQUAL(1, prepared);
  TEST_ASSERT_EQUAL(0, resumed);
  emit_got_ip(&manager);
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLED_BACK);
  TEST_ASSERT_EQUAL(1, resumed);
  manager.shutdown();
}

void test_wifi_provisioning_waits_for_reconnect_when_save_and_journal_clear_fail(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  int resumed = 0;
  service.set_reconfigure_callbacks({}, [&]() { ++resumed; });
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("Candidate", "", nullptr));
  service.loop();
  nvs_mock_set_open_result(ESP_FAIL);
  emit_got_ip(&manager);
  nvs_mock_set_open_result(ESP_OK);
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_EQUAL(0, resumed);
  wifi_event_sta_disconnected_t disconnected{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  manager.loop();
  TEST_ASSERT_EQUAL(0, resumed);
  emit_got_ip(&manager);
  TEST_ASSERT_EQUAL(1, resumed);
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  manager.shutdown();
}

void test_wifi_provisioning_resumes_after_a_late_rollback_connection_retry(void) {
  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  const auto defaults = make_defaults();
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(defaults));
  TEST_ASSERT_EQUAL(ESP_OK, manager.start());
  int resumed = 0;
  service.set_reconfigure_callbacks({}, [&]() { ++resumed; });
  TEST_ASSERT_TRUE(service.begin_serial_provisioning("Candidate", "", nullptr));
  service.loop();
  esp_timer_mock::advance(defaults.candidate_timeout_ms * 1000);
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::ROLLING_BACK);

  // The driver accepts the old settings, but its first reconnect attempt fails.
  g_esp_wifi_mock.connect_results[1] = ESP_FAIL;
  g_esp_wifi_mock.connect_result_count = 2;
  wifi_event_sta_disconnected_t disconnected{};
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, &disconnected);
  manager.loop();
  TEST_ASSERT_EQUAL(2, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(manager.station_update_result() == ESP_FAIL);
  TEST_ASSERT_EQUAL_STRING(defaults.ssid, reinterpret_cast<const char *>(g_esp_wifi_mock.last_config.sta.ssid));
  esp_timer_mock::advance(60000000);
  manager.loop();
  service.loop();
  TEST_ASSERT_EQUAL(3, g_esp_wifi_mock.connect_call_count);
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);
  TEST_ASSERT_EQUAL(0, resumed);
  emit_got_ip(&manager);
  TEST_ASSERT_TRUE(manager.station_update_result() == ESP_OK);
  TEST_ASSERT_EQUAL(1, resumed);
  manager.shutdown();
}

void test_wifi_provisioning_reboot_during_apply_keeps_last_good(void) {
  StoredWifiConfig saved;
  saved.ssid = "KnownGood";
  saved.password = "known-good-secret";
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(make_defaults()));
  TEST_ASSERT_TRUE(service.handle_command(
      "SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF", &message));

  WifiProvisioningService after_reboot(nullptr);
  TEST_ASSERT_EQUAL(ESP_OK, after_reboot.load_or_set_defaults(make_defaults()));
  TEST_ASSERT_EQUAL_STRING("KnownGood", after_reboot.config().ssid.c_str());
  TEST_ASSERT_EQUAL_STRING("known-good-secret", after_reboot.config().password.c_str());
  TEST_ASSERT_TRUE(after_reboot.apply_pending());

  StoredWifiConfig pending;
  bool has_pending = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&pending, &has_pending));
  TEST_ASSERT_TRUE(has_pending);
  TEST_ASSERT_EQUAL_STRING("AA:BB:CC:DD:EE:FF", pending.bssid.c_str());
}

void test_wifi_provisioning_requires_recovery_when_rollback_journal_cannot_clear(void) {
  StoredWifiConfig saved;
  saved.ssid = "KnownGood";
  saved.password = "known-good-secret";
  saved.has_saved_config = true;
  TEST_ASSERT_EQUAL(ESP_OK, save_stored_wifi_config(saved));

  StandaloneWifiService manager;
  WifiProvisioningService service(&manager);
  WifiProvisioningDefaults defaults = make_defaults();
  defaults.candidate_timeout_ms = 1000U;
  std::string message;
  TEST_ASSERT_EQUAL(ESP_OK, service.setup_station(defaults));
  TEST_ASSERT_TRUE(service.handle_command(
      "SET_WIFI_BSSID:bssid=AA%3ABB%3ACC%3ADD%3AEE%3AFF", &message));
  service.loop();

  nvs_mock_set_open_result(ESP_FAIL);
  esp_timer_mock::advance(1000000);
  service.loop();
  TEST_ASSERT_TRUE(service.apply_state() == WifiProvisioningApplyState::RECOVERY_REQUIRED);

  nvs_mock_set_open_result(ESP_OK);
  StoredWifiConfig pending;
  bool has_pending = false;
  TEST_ASSERT_EQUAL(ESP_OK, load_pending_wifi_config(&pending, &has_pending));
  TEST_ASSERT_TRUE(has_pending);
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_wifi_provisioning_apply_states_have_stable_protocol_names);
  RUN_TEST(test_single_band_station_rejects_runtime_band_selection);
  RUN_TEST(test_wifi_provisioning_rejects_invalid_candidates_without_persistence);
  RUN_TEST(test_wifi_provisioning_scan_failure_resumes_runtime_and_permits_retry);
  RUN_TEST(test_wifi_provisioning_missing_manager_or_credentials_block_radio_operations);
  RUN_TEST(test_wifi_provisioning_failed_verification_and_rollback_require_recovery);
  RUN_TEST(test_wifi_provisioning_loads_defaults_when_no_saved_config);
  RUN_TEST(test_wifi_provisioning_loads_saved_config);
  RUN_TEST(test_wifi_provisioning_normalizes_an_incompatible_stored_channel);
  RUN_TEST(test_wifi_provisioning_records_load_error_and_falls_back_to_defaults);
  RUN_TEST(test_wifi_provisioning_bssid_command_validates_and_persists_selection);
  RUN_TEST(test_wifi_provisioning_bssid_selection_updates_wifi_manager_live);
  RUN_TEST(test_wifi_provisioning_bssid_force_controls_active_association_reapply);
  RUN_TEST(test_wifi_provisioning_stages_standard_improv_credentials_without_radio_lock);
  RUN_TEST(test_wifi_provisioning_rejects_overlapping_direct_and_improv_candidates);
  RUN_TEST(test_improv_first_setup_reports_failure_and_allows_retry_without_an_ip);
  RUN_TEST(test_wifi_first_setup_finishes_when_idle_unless_the_journal_cannot_clear);
  RUN_TEST(test_wifi_first_setup_preserves_a_deferred_rollback_error);
  RUN_TEST(test_improv_serial_reports_info_and_completes_verified_provisioning);
  RUN_TEST(test_improv_cdc_excludes_logs_until_the_frame_completes_or_is_cancelled);
  RUN_TEST(test_improv_cdc_releases_console_ownership_on_destruction);
  RUN_TEST(test_improv_serial_flushes_partial_writes_without_blocking);
  RUN_TEST(test_improv_serial_identity_mode_exposes_only_matter_identity_and_onboarding);
  RUN_TEST(test_wifi_provisioning_bssid_command_preserves_credentials);
  RUN_TEST(test_wifi_provisioning_scan_filters_provisioned_ssid_and_tracks_lifecycle);
  RUN_TEST(test_wifi_provisioning_clear_command_erases_and_disconnects);
  RUN_TEST(test_wifi_provisioning_rolls_back_failed_bssid_to_last_good);
  RUN_TEST(test_wifi_provisioning_keeps_one_pause_when_the_driver_rejects_a_candidate);
  RUN_TEST(test_wifi_provisioning_waits_for_reconnect_when_save_and_journal_clear_fail);
  RUN_TEST(test_wifi_provisioning_resumes_after_a_late_rollback_connection_retry);
  RUN_TEST(test_wifi_provisioning_reboot_during_apply_keeps_last_good);
  RUN_TEST(test_wifi_provisioning_requires_recovery_when_rollback_journal_cannot_clear);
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
