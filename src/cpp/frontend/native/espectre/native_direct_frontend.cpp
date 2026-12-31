/*
 * ESPectre - Native Direct Frontend Adapter
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

#include "espectre_services_sdk.h"
#include <cstring>
#include "native_direct_frontend.h"

#include <esp_log.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "native_frontend.h"
#include "native_mqtt_frontend.h"
#include "sdkconfig.h"

#if __has_include("esp_heap_caps.h")
#include "esp_heap_caps.h"
#define ESPECTRE_HAVE_ESP_HEAP_CAPS 1
#endif

#if defined(ESP_PLATFORM) && __has_include("freertos/FreeRTOS.h") && __has_include("freertos/task.h")
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

namespace espectre {

namespace {

[[maybe_unused]] static const char *const TAG = "espectre.native.direct";

// ESPECTRE_SDK_ROOT can point to an SDK predating binary Direct uploads.
template<typename Config, typename = void> struct HasUploadHandler : std::false_type {};
template<typename Config>
struct HasUploadHandler<Config, std::void_t<typename Config::UploadResult, decltype(Config::upload_path),
                                           decltype(Config::upload_handler)>> : std::true_type {};

template<typename Config>
void configure_local_upload(Config &config, IOtaService *ota, const std::string &version) {
  if constexpr (HasUploadHandler<Config>::value) {
    if (ota == nullptr || !ota->status().local_upload) return;
    config.upload_path = "/espectre/v1/ota/image";
    // Capture only immutable identity and the synchronized OTA service. The
    // service asks loop() to perform the actual frontend state transition.
    config.upload_handler = [ota, version](size_t length, const std::string &sha256, const IOtaService::ImageReader &read,
                                           std::string &error) {
      using Result = typename Config::UploadResult;
      const auto outcome = ota->upload_image(length, sha256, version, read, error);
      if (outcome == IOtaService::UploadResult::ACCEPTED) return Result::ACCEPTED;
      return outcome == IOtaService::UploadResult::BUSY ? Result::BUSY : Result::REJECTED;
    };
  }
}

float current_free_memory_kb() {
#ifdef ESPECTRE_HAVE_ESP_HEAP_CAPS
  return static_cast<float>(heap_caps_get_free_size(MALLOC_CAP_DEFAULT)) / 1024.0f;
#else
  return 0.0f;
#endif
}

uint32_t current_task_stack_high_water_bytes() {
#if defined(ESP_PLATFORM) && INCLUDE_uxTaskGetStackHighWaterMark
  return static_cast<uint32_t>(uxTaskGetStackHighWaterMark(nullptr));
#else
  return 0U;
#endif
}

std::string wifi_bssid_ack_data(const std::string &current_bssid) {
  std::string data{"{"};
  append_json_pair(&data, "current_bssid", current_bssid.c_str(), true);
  data += "}";
  return data;
}

}  // namespace

NativeDirectFrontend::NativeDirectFrontend(NativeFrontend &owner, IDirectHttpService *service)
    : owner_(owner), service_(service) {}

bool NativeDirectFrontend::supports_local_upload() const {
  return service_ != nullptr && HasUploadHandler<DirectHttpServiceConfig>::value;
}

void NativeDirectFrontend::set_peer_discovery_service(IPeerDiscoveryService *service) {
  peer_discovery_ = service;
  if (peer_discovery_ != nullptr) {
    peer_discovery_->set_wifi_ready(!owner_.device_info_.network.ip_address.empty());
  }
  refresh_peer_candidate_();
  refresh();
}

void NativeDirectFrontend::set_wifi_provisioning_info(const NativeWifiProvisioningInfo &info) {
  wifi_info_ = info;
  if (!info.apply_pending()) {
    wifi_apply_reservation_.reset();
  } else if (!wifi_apply_reservation_) {
    wifi_apply_reservation_ = owner_.runtime_.try_reserve_wifi_update();
  }
  refresh();
}

void NativeDirectFrontend::refresh_identity() {
  if (peer_discovery_ != nullptr) {
    peer_discovery_->set_wifi_ready(!owner_.device_info_.network.ip_address.empty());
  }
  refresh_peer_candidate_();
  refresh();
}

void NativeDirectFrontend::refresh() {
  if (service_ == nullptr || owner_.local_upload_reservation_) {
    return;
  }
  const bool has_station_address = !owner_.device_info_.network.ip_address.empty();
  if (!owner_.runtime_.is_setup_complete() || !has_station_address || owner_.ota_frontend_quiesced_) {
    shutdown();
    return;
  }
  if (service_->running()) {
    return;
  }

  peer_discovery_enabled_ = false;
  session_tokens_enabled_ = false;
  DirectHttpServiceConfig config = DirectHttpServiceConfig::for_first_party_portals();
  config.protocol_extension = owner_.command_capability_profile_(true).extension;
  config.device_id = owner_.device_config_.device_id;
  configure_local_upload(config, owner_.ota_service_, owner_.device_info_.firmware_version);
#if defined(CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED) && CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED
  config.allow_http_loopback_origins = true;
#endif
  const auto client_count_changed = [this](size_t client_count) {
#ifdef ESPECTRE_SDK_HAS_PRESENCE
    if (this->client_count_ == 0U && client_count != 0U) this->presence_published_ = false;
#endif
    this->client_count_ = client_count;
    this->owner_.update_live_telemetry_enabled_();
  };
  bool setup = service_->setup_deferred(
      config,
      [this](uint64_t token, const DirectRequest &request) { return this->handle_deferred_request_(token, request); },
      client_count_changed);
  session_tokens_enabled_ = setup;
  peer_discovery_enabled_ = setup && peer_discovery_ != nullptr;
  if (!setup) {
    setup = service_->setup(
        config, [this](const DirectRequest &request) { return this->handle_request_(request, 0U); },
        client_count_changed);
  }
  if (!setup) {
    ESP_LOGE(TAG, "Direct HTTP service setup failed");
    return;
  }
  uint64_t device_id = 0U;
  if (parse_espectre_device_id(espectre_effective_device_id(owner_.device_config_), &device_id)) {
    raw_session_controller_.configure(service_, &owner_.runtime_, device_id, owner_.device_info_.chip,
                                      [this](RawCsiStopReason) {
                                        this->owner_.runtime_events_.clear();
                                        this->owner_.mqtt_frontend_->home_assistant().schedule_state();
                                        this->owner_.publish_runtime_status_state_();
                                      },
                                      [this]() {
                                        this->owner_.runtime_events_.clear();
                                        this->owner_.mqtt_frontend_->home_assistant().schedule_state();
                                        this->owner_.publish_runtime_status_state_();
                                      });
    raw_session_controller_.set_wifi_update_pending_callback([this]() { return wifi_info_.apply_pending(); });
  }
}

void NativeDirectFrontend::loop() {
  if (service_ != nullptr && service_->running()) {
    raw_session_controller_.ensure_runtime_consistency();
    service_->loop();
#ifdef ESPECTRE_SDK_HAS_PRESENCE
    if (client_count_ != 0U) publish_presence_if_due_();
#endif
  }
  if (peer_discovery_ != nullptr) {
    peer_discovery_->loop();
  }
}

#ifdef ESPECTRE_SDK_HAS_PRESENCE
void NativeDirectFrontend::publish_presence_if_due_() {
  const RuntimeSnapshot &snapshot = owner_.runtime_.snapshot();
  if (!snapshot.presence_enabled) return;
  const bool sensing = owner_.runtime_.operation_state() == RuntimeOperationState::SENSING;
  const bool known = sensing && snapshot.presence_known;
  const bool occupied = known && snapshot.presence;
  const bool measured = known && snapshot.presence_score_valid;
  const uint8_t warmup_s = sensing && !measured ? snapshot.presence_warmup_s : 0U;
  const uint32_t now = owner_.now_ms_();
  // Occupancy can change before the first amplitude measurement.
  if (presence_published_ && known == presence_known_ && occupied == presence_occupied_ &&
      measured == presence_score_valid_ && warmup_s == presence_warmup_s_ &&
      (!measured || snapshot.presence_sequence == presence_sequence_) &&
      now - presence_published_ms_ < 5000U) {
    return;
  }
  RuntimeSnapshot sample = snapshot;
  sample.presence_known = known;
  sample.presence_warmup_s = warmup_s;
  publish_event("presence", espectre_presence_payload(sample, now), true);
  presence_published_ = true;
  presence_known_ = known;
  presence_occupied_ = occupied;
  presence_score_valid_ = measured;
  presence_warmup_s_ = warmup_s;
  presence_sequence_ = snapshot.presence_sequence;
  presence_published_ms_ = now;
}
#endif

void NativeDirectFrontend::shutdown() {
#ifdef ESPECTRE_SDK_HAS_PRESENCE
  presence_published_ = false;
#endif
  raw_session_controller_.detach();
  if (service_ != nullptr && service_->running()) {
    service_->shutdown();
  }
  const bool had_clients = client_count_ > 0U;
  client_count_ = 0U;
  peer_discovery_enabled_ = false;
  session_tokens_enabled_ = false;
  if (had_clients) {
    owner_.update_live_telemetry_enabled_();
  }
}

void NativeDirectFrontend::shutdown_peer_discovery() {
  if (peer_discovery_ != nullptr) {
    peer_discovery_->shutdown();
  }
}

void NativeDirectFrontend::publish_event(const char *event_name, const std::string &data_json,
                                         bool replaceable_telemetry) {
  if (service_ == nullptr || !service_->running() || client_count_ == 0U || event_name == nullptr) {
    return;
  }
  (void)service_->publish_event(event_name, data_json, replaceable_telemetry);
}

std::string NativeDirectFrontend::handle_request_(const DirectRequest &request, uint64_t connection_token) {
  EspectreCommand command;
  std::string parse_error;
  if (!direct_http_request_to_command_with_profile(request, &command, &parse_error,
                                                   owner_.command_capability_profile_(true))) {
    command.command_id = request.command_id;
    command.command = request.command;
    return espectre_command_result_payload(owner_.device_config_, command, false,
                                           frontend_command_parse_error_code(parse_error), parse_error.c_str());
  }
  FrontendCommandResult result =
      owner_.dispatch_command_(command, FrontendCommandOrigin::DIRECT, true, connection_token);
  if (result.accepted && request.http_method == "GET") {
    return std::move(result.data_json);
  }
  return espectre_command_result_payload(owner_.device_config_, result.command, result.accepted, result.code.c_str(),
                                         result.message.c_str(), result.data_json);
}

IDirectHttpService::DeferredRequestResult NativeDirectFrontend::handle_deferred_request_(uint64_t connection_token,
                                                                                         const DirectRequest &request) {
  if (request.command == "set_wifi_bssid" || request.command == "clear_wifi_bssid" ||
      request.command == "clear_wifi_credentials") {
    if (owner_.runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) {
      return {false, handle_request_(request, connection_token), {}};
    }
    EspectreCommand command;
    std::string parse_error;
    if (!direct_http_request_to_command_with_profile(request, &command, &parse_error,
                                                     owner_.command_capability_profile_(true))) {
      command.command_id = request.command_id;
      command.command = request.command;
      return {false,
              espectre_command_result_payload(
                  owner_.device_config_, command, false,
                  frontend_command_parse_error_code(parse_error), parse_error.c_str()),
              {}};
    }
    if (!owner_.provisioning_command_callback_) {
      return {false,
              espectre_command_result_payload(
                  owner_.device_config_, command, false, "unavailable",
                  "Wi-Fi configuration changes are unavailable"),
              {}};
    }
    auto reservation = owner_.runtime_.try_reserve_wifi_update();
    if (!reservation || wifi_info_.apply_pending() || wifi_info_.scan_pending) {
      return {false,
              espectre_command_result_payload(
                  owner_.device_config_, command, false, "unavailable",
                  "Wi-Fi BSSID update already in progress"),
              {}};
    }
    if (request.command != "clear_wifi_credentials" && wifi_info_.ssid.empty()) {
      return {false,
              espectre_command_result_payload(
                  owner_.device_config_, command, false, "unavailable",
                  "provision Wi-Fi over Improv Serial before selecting a BSSID"),
              {}};
    }
    const DirectWifiSnapshot wifi = read_direct_wifi_snapshot();
    const char *message = request.command == "set_wifi_bssid"
                              ? "Wi-Fi BSSID update accepted"
                              : request.command == "clear_wifi_bssid"
                                    ? "Wi-Fi BSSID clear accepted"
                                    : "Wi-Fi configuration clear accepted";
    return {
        false,
        espectre_command_result_payload(
            owner_.device_config_, command, true, "ok", message,
            wifi_bssid_ack_data(wifi.bssid)),
        [this, request, connection_token, reservation = std::move(reservation)](bool sent) mutable {
          auto hold = std::move(reservation);
          if (sent && hold) {
            (void) this->handle_request_(request, connection_token);
            if (wifi_info_.apply_pending()) wifi_apply_reservation_ = std::move(hold);
          }
        },
    };
  }
  if (request.command != "devices") {
    return {false, handle_request_(request, connection_token), {}};
  }
  EspectreCommand command;
  command.command_id = request.command_id;
  command.command = request.command;
  if (!peer_discovery_enabled_ || peer_discovery_ == nullptr) {
    return {false, espectre_command_result_payload(owner_.device_config_, command, false, "unsupported",
                                                   "peer discovery is unavailable"),
            {}};
  }
  std::vector<JsonObjectField> params;
  if (!parse_json_object_fields(request.params, &params) || !params.empty()) {
    return {false, espectre_command_result_payload(owner_.device_config_, command, false, "invalid_params",
                                                   "devices does not accept parameters"),
            {}};
  }
  if (peer_discovery_->active()) {
    return {false, espectre_command_result_payload(owner_.device_config_, command, false, "conflict",
                                                   "a peer discovery request is already active"),
            {}};
  }
  const bool started = peer_discovery_->start([this, connection_token, request_id = request.command_id,
                                               command_name = request.command](const PeerDiscoverySnapshot &snapshot) {
    if (this->service_ == nullptr) {
      return;
    }
    EspectreCommand completed;
    completed.command_id = request_id;
    completed.command = command_name;
    (void)this->service_->complete_deferred_response(
        connection_token,
        peer_discovery_snapshot_json(snapshot));
  });
  if (!started) {
    return {false, espectre_command_result_payload(owner_.device_config_, command, false, "unavailable",
                                                   "peer discovery could not be started"),
            {}};
  }
  return {true, {}, {}};
}

std::string NativeDirectFrontend::capabilities_payload() const {
  auto profile = owner_.command_capability_profile_(true);
#ifdef ESPECTRE_SDK_HAS_PRESENCE
  profile.set(EspectreEvent::PRESENCE, owner_.runtime_.snapshot().presence_enabled);
#endif
  return espectre_capabilities_payload(owner_.device_config_, owner_.mqtt_protocol_device_info_(), profile);
}

std::string NativeDirectFrontend::device_payload() const {
  return espectre_device_payload(owner_.device_config_, owner_.mqtt_protocol_device_info_());
}

std::string NativeDirectFrontend::health_payload(bool online) const {
  const uint32_t now = owner_.now_ms_();
  return espectre_health_payload(owner_.device_config_, online, now);
}

std::string NativeDirectFrontend::sensing_payload() const {
  return runtime_sensing_payload(owner_.runtime_);
}

std::string NativeDirectFrontend::wifi_payload(bool mqtt_safe) const {
  DirectWifiSnapshot wifi = read_direct_wifi_snapshot();
  wifi.configured = wifi.configured || wifi_configured();
  wifi.connected = wifi.connected || !owner_.device_info_.network.ip_address.empty();
  if (wifi.ssid.empty()) wifi.ssid = wifi_info_.ssid;
  if (wifi_info_.band_control) {
    // A configured channel is only a hint. Never report it as the actual association.
    wifi.connected = !owner_.device_info_.network.ip_address.empty();
    if (!wifi.connected) {
      wifi.channel = 0U;
      wifi.band.clear();
    } else if (wifi.channel == 0U) {
      wifi.channel = owner_.device_info_.network.channel;
    }
  } else if (wifi.channel == 0U) {
    wifi.channel = owner_.device_info_.network.channel != 0U ? owner_.device_info_.network.channel : wifi_info_.channel;
  }
  if (wifi.band.empty() && wifi.channel > 0U) {
    wifi.band = wifi.channel <= WIFI_CHANNEL_2G_MAX ? "2g" : "5g";
  }
  std::string out{"{\"configured\":"};
  out += wifi.configured ? "true" : "false";
  out += ",\"connected\":";
  out += wifi.connected ? "true" : "false";
  if (!mqtt_safe) {
    append_json_pair(&out, "ssid", wifi.ssid.c_str());
    append_json_pair(&out, "pinned_bssid", wifi_info_.bssid.c_str());
    append_json_pair(&out, "ip", owner_.device_info_.network.ip_address.c_str());
  }
  append_json_pair(&out, "bssid", wifi.bssid.c_str());
  append_json_pair(&out, "band", wifi.band.c_str());
#ifdef ESPECTRE_SDK_HAS_WIFI_BAND_CONTROL
  if (wifi_info_.band_control) {
    append_json_pair(&out, "band_policy", wifi_band_policy_name(wifi_info_.band_policy));
    append_json_pair(&out, "band_change_result", wifi_info_.band_change_result.c_str());
    out += ",\"band_change_id\":" + std::to_string(wifi_info_.band_change_id);
    out += ",\"band_rollback\":true,\"band_rollback_seconds\":" +
           std::to_string(WifiProvisioningService::BAND_ROLLBACK_SECONDS);
  }
#endif
  out += ",\"channel\":" + std::to_string(static_cast<unsigned>(wifi.channel));
  out += ",\"rssi_dbm\":";
  out += wifi.rssi_dbm == INT16_MIN ? "null" : std::to_string(wifi.rssi_dbm);
  append_json_pair(&out, "apply_state", wifi_info_.apply_state.c_str());
  append_json_pair(&out, "apply_message", wifi_info_.apply_message.c_str());
  out += "}";
  return out;
}

std::string NativeDirectFrontend::mqtt_payload() const {
  std::string out{"{\"configured\":"};
  out += espectre_mqtt_configured(owner_.device_config_) ? "true" : "false";
  append_json_pair(&out, "scheme", owner_.device_config_.mqtt_scheme.c_str());
  append_json_pair(&out, "host", owner_.device_config_.mqtt_host.c_str());
  out += ",\"port\":" + std::to_string(static_cast<unsigned>(owner_.device_config_.mqtt_port));
  out += ",\"username_configured\":";
  out += owner_.device_config_.mqtt_username.empty() ? "false" : "true";
  append_json_pair(&out, "topic_prefix", owner_.device_config_.topic_prefix.c_str());
  out += "}";
  return out;
}

std::string NativeDirectFrontend::ota_payload() const {
  return espectre_ota_status_payload(owner_.device_config_, owner_.current_ota_status_(), owner_.now_ms_());
}

std::string NativeDirectFrontend::wifi_access_points_payload() const {
  std::string out{"{\"scanning\":"};
  out += wifi_info_.scan_pending ? "true" : "false";
  append_json_pair(&out, "message", wifi_info_.scan_message.c_str());
  out += ",\"access_points\":[";
  bool first = true;
  for (const NativeWifiProvisioningInfo::AccessPoint &access_point : wifi_info_.access_points) {
    if (!first) out += ",";
    first = false;
    out += "{";
    append_json_pair(&out, "bssid", access_point.bssid.c_str(), true);
    out += ",\"rssi_dbm\":" + std::to_string(static_cast<int>(access_point.rssi_dbm));
    out += ",\"channel\":" + std::to_string(static_cast<unsigned>(access_point.channel));
    out += "}";
  }
  out += "]}";
  return out;
}

std::string NativeDirectFrontend::diagnostics_payload(const std::vector<std::string> &fields) const {
  RuntimeDiagnosticsSnapshot snapshot;
  DirectHttpServiceDiagnostics direct_http_values;
  bool direct_http_loaded = false;
  RawCsiSessionDiagnostics raw_csi_values;
  bool raw_csi_loaded = false;
  MqttTransportDiagnostics mqtt_values;
  bool mqtt_loaded = false;
  bool loaded = false;
  const std::function<const RuntimeDiagnosticsSnapshot &()> get_snapshot = [&]() -> const RuntimeDiagnosticsSnapshot & {
    if (!loaded) {
      snapshot = owner_.runtime_.diagnostics();
      loaded = true;
    }
    return snapshot;
  };
  const uint32_t now = owner_.now_ms_();
  const RuntimeDiagnosticsSample *sample = owner_.runtime_.diagnostics_sample();
  return diagnostic_response(fields, ESPECTRE_DIAGNOSTIC_PROFILE_NATIVE, [&](const char *key) -> std::string {
    if (std::strcmp(key, "timestamp_ms") == 0) return std::to_string(now);
    if (std::strcmp(key, "uptime") == 0) return std::to_string(now / 1000U);
    if (std::strcmp(key, "free_memory_kb") == 0) return std::to_string(current_free_memory_kb());
    if (std::strcmp(key, "loop_time_ms") == 0) return std::to_string(owner_.last_loop_time_ms_);
    if (std::strcmp(key, "task_stack_high_water_bytes") == 0) return std::to_string(current_task_stack_high_water_bytes());
    if (std::strcmp(key, "runtime_motion_event_drops_total") == 0) return std::to_string(owner_.runtime_events_.motion_state_drops_total());
    if (std::strncmp(key, "direct_http.", 12U) == 0) {
      if (!direct_http_loaded) {
        direct_http_values = service_ ? service_->diagnostics() : DirectHttpServiceDiagnostics{};
        direct_http_loaded = true;
      }
      const auto &values = direct_http_values;
      if (std::strcmp(key, "direct_http.event_clients") == 0) return std::to_string(client_count_);
      if (std::strcmp(key, "direct_http.event_client_limit") == 0) return std::to_string(values.event_client_limit);
      if (std::strcmp(key, "direct_http.queue_capacity") == 0) return std::to_string(values.queue_capacity);
      if (std::strcmp(key, "direct_http.queued_messages") == 0) return std::to_string(values.queued_messages);
      if (std::strcmp(key, "direct_http.accepted_connections") == 0) return std::to_string(values.accepted_connections);
      if (std::strcmp(key, "direct_http.rejected_connections") == 0) return std::to_string(values.rejected_connections);
      if (std::strcmp(key, "direct_http.malformed_requests") == 0) return std::to_string(values.malformed_requests);
      if (std::strcmp(key, "direct_http.oversized_requests") == 0) return std::to_string(values.oversized_requests);
      if (std::strcmp(key, "direct_http.rate_limited_requests") == 0) return std::to_string(values.rate_limited_requests);
      if (std::strcmp(key, "direct_http.dropped_motion_events") == 0) return std::to_string(values.dropped_motion_events);
      if (std::strcmp(key, "direct_http.send_failures") == 0) return std::to_string(values.send_failures);
    }
    if (std::strncmp(key, "raw_csi.", 8U) == 0) {
      if (!raw_csi_loaded) {
        raw_csi_values = service_ ? service_->raw_diagnostics() : RawCsiSessionDiagnostics{};
        raw_csi_loaded = true;
      }
      const auto &values = raw_csi_values;
      if (std::strcmp(key, "raw_csi.active") == 0) return values.active ? "true" : "false";
      if (std::strcmp(key, "raw_csi.binary_bound") == 0) return values.binary_bound ? "true" : "false";
      if (std::strcmp(key, "raw_csi.raw_drop_total") == 0) return std::to_string(values.raw_drop_total);
      if (std::strcmp(key, "raw_csi.send_backpressure_total") == 0) return std::to_string(values.raw_send_backpressure_total);
      if (std::strcmp(key, "raw_csi.fresh_record_total") == 0) return std::to_string(values.fresh_record_total);
      if (std::strcmp(key, "raw_csi.stream_sequence") == 0) return std::to_string(values.stream_sequence);
    }
    if (std::strncmp(key, "mqtt.", 5U) == 0) {
      if (!mqtt_loaded) {
        mqtt_values = owner_.mqtt_frontend_->diagnostics();
        mqtt_loaded = true;
      }
      const auto &values = mqtt_values;
      if (std::strcmp(key, "mqtt.connected") == 0) return owner_.mqtt_frontend_->transport_connected() ? "true" : "false";
      if (std::strcmp(key, "mqtt.queue_capacity") == 0) return std::to_string(values.queue_capacity);
      if (std::strcmp(key, "mqtt.outbox_capacity_bytes") == 0) return std::to_string(values.outbox_capacity_bytes);
      if (std::strcmp(key, "mqtt.queued_publishes") == 0) return std::to_string(values.queued_publishes);
      if (std::strcmp(key, "mqtt.dropped_publishes") == 0) return std::to_string(values.dropped_publishes);
      if (std::strcmp(key, "mqtt.publish_failures") == 0) return std::to_string(values.publish_failures);
      if (std::strcmp(key, "mqtt.reconnects") == 0) return std::to_string(values.reconnects);
    }
    return runtime_diagnostic_value(key, sample, get_snapshot);
  });
}

void NativeDirectFrontend::refresh_peer_candidate_() {
  if (peer_discovery_ == nullptr) return;
  const std::string device_id = espectre_effective_device_id(owner_.device_config_);
  const std::string generated_name =
      espectre_device_name(espectre_effective_device_id_u64(owner_.device_config_),
                           owner_.device_info_.chip.empty() ? nullptr : owner_.device_info_.chip.c_str());
  const std::string display_name =
      owner_.device_config_.device_label.empty() ? generated_name : owner_.device_config_.device_label;
  PeerDiscoveryCandidate candidate;
  candidate.instance = owner_.device_config_.device_label.empty()
                           ? "ESPectre " + device_id
                           : owner_.device_config_.device_label + " " + device_id;
  candidate.hostname = "espectre-" + device_id;
  candidate.device_id = device_id;
  candidate.name = display_name;
  candidate.frontend = "native";
  candidate.txt_version = ESPECTRE_DNS_SD_TXT_SCHEMA_VERSION;
  candidate.protocol_version = ESPECTRE_PROTOCOL_VERSION;
  candidate.transport = ESPECTRE_DIRECT_HTTP_TRANSPORT;
  candidate.path = ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT;
  candidate.firmware = owner_.device_info_.firmware_version;
  candidate.chip = owner_.device_info_.chip;
  candidate.capabilities = "config,monitor,csi";
  candidate.port = ESPECTRE_DIRECT_HTTP_PORT;
  peer_discovery_->set_local_candidate(std::move(candidate));
}

}  // namespace espectre
