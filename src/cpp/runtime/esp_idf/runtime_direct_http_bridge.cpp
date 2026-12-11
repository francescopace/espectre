/*
 * ESPectre - Runtime Direct HTTP Bridge
 *
 * Shared Direct HTTP control surface for firmware frontends.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "runtime_direct_http_bridge.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "runtime/direct_http_protocol.h"
#include "runtime/espectre_protocol.h"
#include "runtime/protocol_json.h"
#include "runtime/runtime_config_utils.h"
#include "runtime/runtime_diagnostics_protocol.h"
#include "runtime/runtime_time.h"
#include "runtime_guest_access.h"
#include "wifi_lifecycle.h"

#if defined(ESP_PLATFORM) || defined(ESPECTRE_HOST_WIFI_CONTROL_TEST)
#include "esp_wifi.h"
#endif

namespace espectre {

namespace {

bool is_wifi_pin_command(const std::string &command) {
  return command == "set_wifi_bssid" || command == "clear_wifi_bssid";
}

std::string wifi_bssid_ack_data(const std::string &current_bssid) {
  std::string data{"{"};
  append_json_pair(&data, "current_bssid", current_bssid.c_str(), true);
  data += "}";
  return data;
}

void append_bool(std::string *out, const char *key, bool value, bool first = false) {
  if (out == nullptr || key == nullptr) {
    return;
  }
  *out += first ? "\"" : ",\"";
  *out += key;
  *out += "\":";
  *out += value ? "true" : "false";
}

void append_uint(std::string *out, const char *key, uint64_t value, bool first = false) {
  if (out == nullptr || key == nullptr) {
    return;
  }
  *out += first ? "\"" : ",\"";
  *out += key;
  *out += "\":" + std::to_string(value);
}

void append_float(std::string *out, const char *key, float value) {
  if (out == nullptr || key == nullptr) {
    return;
  }
  char text[32];
  std::snprintf(text, sizeof(text), "%.6g", static_cast<double>(value));
  *out += ",\"";
  *out += key;
  *out += "\":";
  *out += text;
}

}  // namespace

RuntimeDirectHttpBridge::~RuntimeDirectHttpBridge() { shutdown(); }

bool RuntimeDirectHttpBridge::setup(IDirectHttpService *service,
                                         RuntimeFrontendController *runtime,
                                         const RuntimeDirectHttpBridgeConfig &config,
                                         ConfigChangedCallback config_changed) {
  return setup_(service, runtime, config, std::move(config_changed), nullptr);
}

bool RuntimeDirectHttpBridge::setup_guest(IDirectHttpService *service,
                                               const RuntimeDirectHttpBridgeConfig &config,
                                               RuntimeControlSink sink,
                                               ConfigChangedCallback config_changed) {
  return setup_(service, RuntimeGuestAccess::mutable_runtime_(), config, std::move(config_changed), &sink);
}

bool RuntimeDirectHttpBridge::setup_(IDirectHttpService *service,
                                          RuntimeFrontendController *runtime,
                                          const RuntimeDirectHttpBridgeConfig &config,
                                          ConfigChangedCallback config_changed,
                                          const RuntimeControlSink *sink) {
  shutdown();
  if (service == nullptr || runtime == nullptr || !runtime->is_setup_complete() || config.frontend.empty() ||
      config.device_id == 0U || config.port == 0U) {
    return false;
  }
  service_ = service;
  runtime_ = runtime;
  config_ = config;
  config_changed_ = std::move(config_changed);
  guest_ = sink != nullptr;
  sink_ = guest_ ? *sink : runtime_sink_();
  if (sink_.motion_hits_max < RUNTIME_MOTION_HITS_MIN) {
    sink_.motion_hits_max = RUNTIME_MOTION_HITS_MAX;
  }
  sink_.motion_hits_max = std::min(sink_.motion_hits_max, RUNTIME_MOTION_HITS_MAX);
  if (guest_ && sink_.recalibrate) {
    // The runtime refuses a second calibration, and the owner could not report that.
    FrontendRecalibrateCallback owner_recalibrate = std::move(sink_.recalibrate);
    sink_.recalibrate = [this, owner_recalibrate](std::string *message) {
      return !runtime_->is_calibrating() && owner_recalibrate(message);
    };
  }
  DirectHttpServiceConfig service_config = DirectHttpServiceConfig::for_first_party_portals();
  service_config.device_id = config.device_id;
  service_config.port = config.port;
  service_config.allow_missing_origin = config.allow_missing_origin;
#if defined(CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED) && CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED
  service_config.allow_http_loopback_origins = true;
#endif
  deferred_requests_enabled_ = false;
  const IDirectHttpService::ClientCountCallback client_count_changed =
      [this](size_t client_count) {
        this->event_client_count_.store(client_count, std::memory_order_relaxed);
      };
  bool setup = service_->setup_deferred(
      service_config,
      [this](uint64_t token, const DirectRequest &request) {
        return this->handle_deferred_request_(token, request);
      },
      client_count_changed);
  deferred_requests_enabled_ = setup;
  if (!setup) {
    setup = service_->setup(
        service_config,
        [this](const DirectRequest &request) { return this->handle_request_(request); },
        client_count_changed);
  }
  if (!setup) {
    config_ = {};
    service_ = nullptr;
    runtime_ = nullptr;
    config_changed_ = {};
    guest_ = false;
    sink_ = {};
    event_client_count_.store(0U, std::memory_order_relaxed);
    deferred_requests_enabled_ = false;
    return false;
  }
  refresh_peer_candidate_();
  if (!config_.raw_csi) {
    service_->set_raw_session_requested_callback({});
    return true;
  }
  raw_session_controller_.configure(
      service_, runtime_, config_.device_id, config_.chip,
      [this](RawCsiStopReason) { (void) publish_event("sensing", sensing_payload_()); },
      [this]() { (void) publish_event("sensing", sensing_payload_()); });
  if (config_.wifi_snapshot_getter) {
    raw_session_controller_.set_wifi_update_pending_callback(
        [this]() { return espectre_wifi_apply_in_progress(config_.wifi_snapshot_getter().apply_state); });
  }
  return true;
}

void RuntimeDirectHttpBridge::loop() {
  if (service_ == nullptr) return;
  flush_queued_changes_();
  if (service_->running()) {
    raw_session_controller_.ensure_runtime_consistency();
    if (config_.peer_discovery != nullptr && config_.peer_discovery->active()) {
      // Refresh link readiness only while discovery is active. Even the cheap
      // netif query may contend with the Wi-Fi task on single-core targets and
      // must not run in every frontend loop.
      config_.peer_discovery->set_wifi_ready(read_direct_wifi_connected());
      config_.peer_discovery->loop();
    }
  }
  service_->loop();
}

void RuntimeDirectHttpBridge::shutdown() {
  raw_session_controller_.detach();
  if (config_.peer_discovery != nullptr) config_.peer_discovery->shutdown();
  if (service_ != nullptr) {
    service_->shutdown();
  }
  config_ = {};
  service_ = nullptr;
  runtime_ = nullptr;
  config_changed_ = {};
  event_client_count_.store(0U, std::memory_order_relaxed);
  deferred_requests_enabled_ = false;
  guest_ = false;
  sink_ = {};
  queued_changes_ = FrontendCommandChange::NONE;
  queued_responses_.clear();
}

// Without an owner, the bridge is the writer of the runtime it was given.
RuntimeControlSink RuntimeDirectHttpBridge::runtime_sink_() {
  RuntimeControlSink sink;
  sink.threshold = [this](float value, std::string *) { return runtime_->set_threshold(value); };
  sink.motion_hits = [this](uint8_t on, uint8_t off, std::string *) { return runtime_->set_motion_hits(on, off); };
  sink.traffic_generator_mode = [this](TrafficGeneratorMode mode, std::string *) {
    return runtime_->set_traffic_generator_mode(mode);
  };
  sink.detection_algorithm = [this](DetectionAlgorithm algorithm, std::string *) {
    return runtime_->set_detection_algorithm(algorithm);
  };
  sink.recalibrate = [this](std::string *) { return runtime_->trigger_recalibration(); };
  sink.sensing_enabled = [this](bool enabled, std::string *message) {
    runtime_->set_services_armed(enabled);
    const bool applied = runtime_->services_armed() == enabled;
    if (!applied && message != nullptr) {
      *message = "sensing state could not be changed";
    }
    return applied;
  };
  sink.traffic_generator_target_mac = [this](const std::string &target, std::string *) {
    return runtime_->set_traffic_generator_target_mac(target);
  };
  sink.csi_sample_spacing = [this](TemporalCsiSpacing spacing, std::string *) {
    return runtime_->set_csi_sample_spacing(spacing);
  };
  return sink;
}

// Whether the runtime shows what `command` asked for, read as `sensing` reports it.
bool RuntimeDirectHttpBridge::owner_applied_(const EspectreCommand &command) const {
  if (command.command == "recalibrate") return runtime_->is_calibrating();
  if (command.command != "update_sensing") return true;
  const RuntimeConfig &config = runtime_->effective_config();
  return (!command.has_detector ||
          config.detection_algorithm == parse_detection_algorithm(command.detector.c_str())) &&
         (!command.has_threshold || std::fabs(runtime_->snapshot().threshold - command.threshold) < 0.0001f) &&
         (!command.has_motion_hits || (config.motion_on_hits == command.motion_on_hits &&
                                       config.motion_off_hits == command.motion_off_hits)) &&
         (!command.has_traffic_generator_mode ||
          config.traffic_generator_mode ==
              parse_traffic_generator_mode(command.traffic_generator_mode.c_str())) &&
         (!command.has_traffic_generator_target_mac ||
          config.traffic_generator_target_mac ==
              canonical_traffic_generator_target_mac(command.traffic_generator_target_mac)) &&
         (!command.has_csi_sample_spacing ||
          config.csi_sample_spacing == parse_csi_sample_spacing(command.csi_sample_spacing.c_str())) &&
         (!command.has_sensing_enabled || runtime_->services_armed() == command.sensing_enabled);
}

// A queued sink leaves the change to the owner's loop, which has run once
// between two bridge loops; only now does the runtime show what was reached.
void RuntimeDirectHttpBridge::flush_queued_changes_() {
  if (queued_changes_ != FrontendCommandChange::NONE) {
    const FrontendCommandChange changes = queued_changes_;
    queued_changes_ = FrontendCommandChange::NONE;
    (void) publish_changes(changes);
    notify_config_changed_();
  }
  if (queued_responses_.empty()) return;
  std::vector<QueuedResponse> responses;
  responses.swap(queued_responses_);
  for (QueuedResponse &queued : responses) {
    // The owner only logs a change its runtime refused, so the answer comes from the runtime.
    if (queued.accepted && !owner_applied_(queued.command)) {
      EspectreDeviceConfig device;
      device.device_id = config_.device_id;
      const bool recalibrate = queued.command.command == "recalibrate";
      queued.response = espectre_command_result_payload(device, queued.command, false,
                                                        recalibrate ? "busy" : "unavailable",
                                                        recalibrate ? "recalibration rejected"
                                                                    : "the device did not apply the change");
    }
    (void) service_->complete_deferred_response(queued.request_token, std::move(queued.response));
  }
}

bool RuntimeDirectHttpBridge::running() const { return service_ != nullptr && service_->running(); }

size_t RuntimeDirectHttpBridge::event_client_count() const {
  return event_client_count_.load(std::memory_order_relaxed);
}

bool RuntimeDirectHttpBridge::publish_event(const char *event_name,
                                                 const std::string &data_json,
                                                 bool replaceable_telemetry) {
  return event_name != nullptr && running() && service_->publish_event(event_name, data_json, replaceable_telemetry);
}

bool RuntimeDirectHttpBridge::publish_motion(const RuntimeSnapshot &snapshot) {
  if (event_client_count() == 0U) {
    return false;
  }
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  return publish_event("motion",
                       espectre_motion_payload(device,
                                                  snapshot,
                                                  monotonic_now_ms(),
                                                  monotonic_now_ms() / 1000U,
                                                  config_.frontend.c_str()),
                       true);
}

bool RuntimeDirectHttpBridge::publish_changes(FrontendCommandChange changes) {
  if (!running() || runtime_ == nullptr) {
    return false;
  }
  bool published = true;
  const uint8_t flags = static_cast<uint8_t>(changes);
  if ((flags & static_cast<uint8_t>(FrontendCommandChange::HEALTH)) != 0U) {
    published = publish_event("health", health_payload_());
  }
  if ((flags & static_cast<uint8_t>(FrontendCommandChange::DEVICE)) != 0U) {
    refresh_peer_candidate_();
    published = publish_event("device", device_payload_()) && published;
  }
  if ((flags & static_cast<uint8_t>(FrontendCommandChange::SENSING)) != 0U) {
    published = publish_event("sensing", sensing_payload_()) && published;
  }
  if ((flags & static_cast<uint8_t>(FrontendCommandChange::WIFI)) != 0U) {
    published = publish_event("wifi", wifi_payload_()) && published;
  }
  return published;
}

std::string RuntimeDirectHttpBridge::handle_request_(const DirectRequest &request, QueuedResponse *queued) {
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  EspectreCommand command;
  std::string parse_error;
  if (!direct_http_request_to_command(request, &command, &parse_error)) {
    command.command_id = request.command_id;
    command.command = request.command;
    return espectre_command_result_payload(
        device, command, false, frontend_command_parse_error_code(parse_error), parse_error.c_str());
  }
  if (command.command == "read_diagnostics" && !validate_diagnostic_fields(command.diagnostic_fields, ESPECTRE_DIAGNOSTIC_PROFILE_BRIDGE)) {
    return espectre_command_result_payload(device, command, false, "invalid_params",
                                           "diagnostic field is not available on this frontend");
  }
  // The owner may have stopped its runtime, for example to restart it after a fault.
  const bool frontend_wifi_control = config_.wifi_bssid_pin_setter &&
      (is_wifi_pin_command(command.command) || command.command == "scan_wifi");
  if (!runtime_->is_setup_complete() && !frontend_wifi_control &&
      !frontend_command_allowed_during_raw_collection(command.command)) {
    return espectre_command_result_payload(device, command, false, "unavailable", "sensing runtime is not running");
  }
  if (runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION &&
      !frontend_command_allowed_during_raw_collection(command.command)) {
    return espectre_command_result_payload(device,
                                           command,
                                           false,
                                           "busy_raw_collection",
                                           "mutation is unavailable during raw CSI collection");
  }
  const FrontendCommandCapabilities capabilities = capability_profile_();
  FrontendCommandResult result = command_engine_.execute(
      command,
      FrontendCommandContext{FrontendCommandOrigin::DIRECT, 0U},
      capabilities,
      [this](const EspectreCommand &read) {
        if (read.command == "capabilities") return capabilities_payload_();
        if (read.command == "device") return device_payload_();
        if (read.command == "health") return health_payload_();
        if (read.command == "sensing") return sensing_payload_();
        if (read.command == "wifi") return wifi_payload_();
        if (read.command == "read_diagnostics") return diagnostics_payload_(read.diagnostic_fields);
        if (read.command == "wifi_access_points") return wifi_access_points_payload_();
        return std::string{};
      },
      config_.device_label_setter,
      sink_.threshold,
      sink_.motion_hits,
      sink_.traffic_generator_mode,
      sink_.detection_algorithm,
      sink_.recalibrate,
      [this](const EspectreCommand &wifi, std::string *message) {
        return handle_wifi_control_(wifi, message);
      },
      {},
      sink_.sensing_enabled,
      [this](const RuntimeControlUpdate &update, std::string *message) {
        if (update.has_motion_hits &&
            (update.motion_on_hits > sink_.motion_hits_max || update.motion_off_hits > sink_.motion_hits_max)) {
          if (message != nullptr) {
            *message = "motion hit counts must be in " + std::to_string(RUNTIME_MOTION_HITS_MIN) + "-" +
                       std::to_string(sink_.motion_hits_max);
          }
          return false;
        }
        return runtime_->validate_control_update(update, message);
      },
      sink_.traffic_generator_target_mac,
      sink_.csi_sample_spacing);
  if (result.changes != FrontendCommandChange::NONE) {
    if (guest_ && sink_.queued) {
      queued_changes_ = queued_changes_ | result.changes;
      if (queued != nullptr) {
        queued->waits_for_owner = true;
        queued->accepted = result.accepted;
        queued->command = command;
      }
    } else {
      (void) publish_changes(result.changes);
      notify_config_changed_();
    }
  }
  if (!result.accepted) {
    return espectre_command_result_payload(device,
                                           result.command,
                                           false,
                                           result.code.c_str(),
                                           result.message.c_str(),
                                           result.data_json);
  }
  if (request.http_method == "GET") {
    return result.data_json;
  }
  return espectre_command_result_payload(device,
                                         result.command,
                                         true,
                                         result.code.c_str(),
                                         result.message.c_str(),
                                         result.data_json);
}

IDirectHttpService::DeferredRequestResult RuntimeDirectHttpBridge::handle_deferred_request_(
    uint64_t request_token,
    const DirectRequest &request) {
  const bool wifi_pin_offered = !guest_ || config_.wifi_bssid_pin_setter;
  if (wifi_pin_offered && is_wifi_pin_command(request.command)) {
    EspectreDeviceConfig device;
    device.device_id = config_.device_id;
    EspectreCommand command;
    std::string parse_error;
    if (!direct_http_request_to_command(request, &command, &parse_error)) {
      command.command_id = request.command_id;
      command.command = request.command;
      return {false,
              espectre_command_result_payload(
                  device, command, false,
                  frontend_command_parse_error_code(parse_error), parse_error.c_str()),
              {}};
    }
    if (runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION ||
        (!runtime_->is_setup_complete() && !config_.wifi_bssid_pin_setter)) {
      return {false, handle_request_(request), {}};
    }
    auto reservation = runtime_->try_reserve_wifi_update();
    if (!reservation) {
      return {false,
              espectre_command_result_payload(
                  device, command, false, "unavailable",
                  "Wi-Fi BSSID update already in progress"),
              {}};
    }
    std::string preflight_message;
    if (config_.wifi_bssid_pin_preflight &&
        !config_.wifi_bssid_pin_preflight(&preflight_message)) {
      return {false,
              espectre_command_result_payload(
                  device, command, false, "unavailable",
                  preflight_message.empty()
                      ? "Wi-Fi BSSID update is unavailable"
                      : preflight_message.c_str()),
              {}};
    }
    const DirectWifiSnapshot wifi = wifi_snapshot_();
    const char *message = request.command == "set_wifi_bssid"
                              ? "Wi-Fi BSSID update accepted"
                              : "Wi-Fi BSSID clear accepted";
    return {
        false,
        espectre_command_result_payload(
            device, command, true, "ok", message, wifi_bssid_ack_data(wifi.bssid)),
        [this, request, reservation = std::move(reservation)](bool sent) mutable {
          const auto hold = std::move(reservation);
          if (sent && hold) (void) this->handle_request_(request);
        },
    };
  }
  if (request.command != "devices") {
    QueuedResponse queued;
    std::string response = handle_request_(request, &queued);
    if (queued.waits_for_owner && deferred_requests_enabled_) {
      queued.request_token = request_token;
      queued.response = std::move(response);
      queued_responses_.push_back(std::move(queued));
      return {true, {}, {}};
    }
    return {false, std::move(response), {}};
  }
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  EspectreCommand command;
  command.command_id = request.command_id;
  command.command = request.command;
  if (!deferred_requests_enabled_ || config_.peer_discovery == nullptr) {
    return {false, espectre_command_result_payload(device, command, false, "unsupported",
                                                   "peer discovery is unavailable"),
            {}};
  }
  std::vector<JsonObjectField> params;
  if (!parse_json_object_fields(request.params, &params) || !params.empty()) {
    return {false, espectre_command_result_payload(device, command, false, "invalid_params",
                                                   "devices does not accept parameters"),
            {}};
  }
  if (config_.peer_discovery->active()) {
    return {false, espectre_command_result_payload(device, command, false, "conflict",
                                                   "a peer discovery request is already active"),
            {}};
  }
  config_.peer_discovery->set_wifi_ready(read_direct_wifi_connected());
  const bool started = config_.peer_discovery->start(
      [this, request_token](const PeerDiscoverySnapshot &snapshot) {
        if (service_ == nullptr) return;
        (void) service_->complete_deferred_response(
            request_token,
            peer_discovery_snapshot_json(snapshot));
      });
  if (!started) {
    return {false, espectre_command_result_payload(device, command, false, "unavailable",
                                                   "peer discovery could not be started"),
            {}};
  }
  return {true, {}, {}};
}

// A control exists only with a callback for it; a guest has the ones its owner gave.
RuntimeCapabilities RuntimeDirectHttpBridge::control_capabilities_() const {
  RuntimeCapabilities capabilities = runtime_->capabilities();
  capabilities.supports_runtime_threshold_updates =
      capabilities.supports_runtime_threshold_updates && sink_.threshold;
  capabilities.supports_runtime_motion_hits_updates =
      capabilities.supports_runtime_motion_hits_updates && sink_.motion_hits;
  capabilities.supports_runtime_detector_selection =
      capabilities.supports_runtime_detector_selection && sink_.detection_algorithm;
  capabilities.supports_manual_recalibration = capabilities.supports_manual_recalibration && sink_.recalibrate;
  capabilities.supports_traffic_control = capabilities.supports_traffic_control && sink_.traffic_generator_mode;
  capabilities.supports_traffic_target_mac =
      capabilities.supports_traffic_target_mac && sink_.traffic_generator_target_mac;
  capabilities.supports_csi_sample_spacing = capabilities.supports_csi_sample_spacing && sink_.csi_sample_spacing;
  return capabilities;
}

EspectreCapabilityProfile RuntimeDirectHttpBridge::capability_profile_() const {
  EspectreCapabilityProfile profile;
  if (runtime_ == nullptr) return profile;
  const RuntimeCapabilities runtime_capabilities = control_capabilities_();
  const bool wifi_control = !guest_ || config_.wifi_bssid_pin_setter;
  using Method = EspectreDirectMethod;
  profile.set(Method::CAPABILITIES);
  profile.set(Method::INFO);
  profile.set(Method::STATUS);
  profile.set(Method::CONFIG);
  profile.set(Method::DIAGNOSTICS, runtime_capabilities.supports_extended_diagnostics);
  profile.sensing_enabled_writable = static_cast<bool>(sink_.sensing_enabled);
  profile.set(Method::SET_DEVICE_LABEL, static_cast<bool>(config_.device_label_setter));
  profile.set(Method::SET_THRESHOLD, runtime_capabilities.supports_runtime_threshold_updates);
  profile.set(Method::SET_MOTION_HITS, runtime_capabilities.supports_runtime_motion_hits_updates);
  profile.motion_hits_max = sink_.motion_hits_max;
  profile.set(Method::SET_DETECTOR, runtime_capabilities.supports_runtime_detector_selection);
  profile.set(Method::RECALIBRATE, runtime_capabilities.supports_manual_recalibration);
  profile.set(Method::SET_TRAFFIC_GENERATOR_MODE, runtime_capabilities.supports_traffic_control);
  profile.set(Method::SET_TRAFFIC_GENERATOR_TARGET_MAC, runtime_capabilities.supports_traffic_target_mac);
  profile.set(Method::SET_CSI_SAMPLE_SPACING, runtime_capabilities.supports_csi_sample_spacing);
  // SET_SENSING also gates the `update_sensing` route, so it is on exactly while the route lists a field.
  profile.set(Method::SET_SENSING,
              profile.sensing_enabled_writable || profile.supports(Method::SET_THRESHOLD) ||
                  profile.supports(Method::SET_MOTION_HITS) || profile.supports(Method::SET_DETECTOR) ||
                  profile.supports(Method::SET_TRAFFIC_GENERATOR_MODE) ||
                  profile.supports(Method::SET_TRAFFIC_GENERATOR_TARGET_MAC) ||
                  profile.supports(Method::SET_CSI_SAMPLE_SPACING));
  profile.set(Method::WIFI_ACCESS_POINTS, wifi_control);
  profile.set(Method::SCAN_WIFI_ACCESS_POINTS, wifi_control);
  profile.set(Method::SET_WIFI_BSSID, wifi_control);
  profile.set(Method::CLEAR_WIFI_BSSID, wifi_control);
  const bool raw_csi = config_.raw_csi && runtime_capabilities.supports_raw_csi;
  profile.set(Method::START_RAW_STREAM, raw_csi);
  profile.set(Method::STOP_RAW_STREAM, raw_csi);
  profile.set(Method::DISCOVER_PEERS,
              deferred_requests_enabled_ && config_.peer_discovery != nullptr);
  profile.set(EspectreConfigSection::RUNTIME);
  profile.set(EspectreConfigSection::DEVICE);
  profile.set(EspectreConfigSection::WIFI);
  return profile;
}

std::string RuntimeDirectHttpBridge::device_label_() const {
  return config_.device_label_getter ? config_.device_label_getter() : config_.device_name;
}

DirectWifiSnapshot RuntimeDirectHttpBridge::wifi_snapshot_() const {
  return config_.wifi_snapshot_getter ? config_.wifi_snapshot_getter() : read_direct_wifi_snapshot();
}

std::string RuntimeDirectHttpBridge::wifi_access_points_payload_() const {
  constexpr uint16_t max_access_points = 32U;
  std::string entries;
  const auto append_ap = [&entries](const char *bssid, int rssi, uint8_t channel) {
    if (!entries.empty()) entries += ',';
    entries += '{';
    append_json_pair(&entries, "bssid", bssid, true);
    entries += ",\"rssi_dbm\":" + std::to_string(rssi);
    append_uint(&entries, "channel", channel);
    entries += '}';
  };
  const std::string configured_ssid = wifi_snapshot_().ssid;
  bool scanning = false;
  if (config_.wifi_scan_results_getter) {
    std::vector<StandaloneWifiAccessPoint> results;
    scanning = config_.wifi_scan_results_getter(configured_ssid, results);
    uint16_t added = 0U;
    for (const auto &ap : results) {
      if (!configured_ssid.empty() && ap.ssid == configured_ssid) {
        append_ap(ap.bssid.c_str(), ap.rssi_dbm, ap.channel);
        if (++added == max_access_points) break;
      }
    }
  }
#if defined(ESP_PLATFORM)
  else {
    uint16_t count = 0U;
    const esp_err_t count_result = esp_wifi_scan_get_ap_num(&count);
    if (!configured_ssid.empty() && count_result == ESP_OK && count > 0U) {
      count = std::min(count, max_access_points);
      std::vector<wifi_ap_record_t> records(count);
      if (esp_wifi_scan_get_ap_records(&count, records.data()) == ESP_OK) {
        for (uint16_t index = 0U; index < count; ++index) {
          const uint8_t *ssid_begin = records[index].ssid;
          const uint8_t *ssid_end =
              std::find(ssid_begin, ssid_begin + sizeof(records[index].ssid), static_cast<uint8_t>(0U));
          const size_t ssid_length = static_cast<size_t>(ssid_end - ssid_begin);
          if (ssid_length != configured_ssid.size() ||
              std::memcmp(ssid_begin, configured_ssid.data(), ssid_length) != 0) {
            continue;
          }
          char bssid[18]{};
          std::snprintf(bssid,
                        sizeof(bssid),
                        "%02X:%02X:%02X:%02X:%02X:%02X",
                        records[index].bssid[0],
                        records[index].bssid[1],
                        records[index].bssid[2],
                        records[index].bssid[3],
                        records[index].bssid[4],
                        records[index].bssid[5]);
          append_ap(bssid, records[index].rssi, records[index].primary);
        }
      }
    } else if (count_result == ESP_ERR_WIFI_STATE) {
      scanning = true;
    }
  }
#endif
  std::string out{"{"};
  append_bool(&out, "scanning", scanning, true);
  out += ",\"message\":\"\",\"access_points\":[";
  out += entries;
  out += "]}";
  return out;
}

bool apply_wifi_bssid_pin(const std::string &bssid,
                          std::string *message,
                          bool *station_transition_started) {
  if (station_transition_started != nullptr) *station_transition_started = false;
#if defined(ESP_PLATFORM) || defined(ESPECTRE_HOST_WIFI_CONTROL_TEST)
  unsigned int octets[6]{};
  if (!bssid.empty()) {
    bool valid = bssid.size() == 17U;
    for (size_t index = 0U; valid && index < bssid.size(); ++index) {
      valid = index % 3U == 2U
                  ? bssid[index] == ':'
                  : std::isxdigit(static_cast<unsigned char>(bssid[index])) != 0;
    }
    if (!valid || std::sscanf(bssid.c_str(),
                              "%2x:%2x:%2x:%2x:%2x:%2x",
                              &octets[0],
                              &octets[1],
                              &octets[2],
                              &octets[3],
                              &octets[4],
                              &octets[5]) != 6) {
      if (message != nullptr) *message = "BSSID must contain six hexadecimal octets";
      return false;
    }
  }

  wifi_config_t original_config{};
  const esp_err_t read_err = esp_wifi_get_config(WIFI_IF_STA, &original_config);
  if (read_err != ESP_OK) {
    if (message != nullptr) {
      *message = std::string("Wi-Fi BSSID pin update failed while reading the station config: ") +
                 esp_err_to_name(read_err);
    }
    return false;
  }
  wifi_config_t config = original_config;
  if (bssid.empty()) {
    config.sta.bssid_set = false;
    std::memset(config.sta.bssid, 0, sizeof(config.sta.bssid));
    config.sta.channel = 0U;
  } else {
    for (size_t index = 0U; index < 6U; ++index) {
      config.sta.bssid[index] = static_cast<uint8_t>(octets[index]);
    }
    config.sta.bssid_set = true;
    config.sta.channel = 0U;
  }
  const esp_err_t disconnect_err = esp_wifi_disconnect();
  if (disconnect_err != ESP_OK && disconnect_err != ESP_ERR_WIFI_NOT_CONNECT) {
    if (message != nullptr) {
      *message = std::string("Wi-Fi BSSID pin update failed while disconnecting the station: ") +
                 esp_err_to_name(disconnect_err);
    }
    return false;
  }
  if (disconnect_err == ESP_OK && station_transition_started != nullptr) {
    *station_transition_started = true;
  }

  const esp_err_t update_err = esp_wifi_set_config(WIFI_IF_STA, &config);
  if (update_err != ESP_OK) {
    const esp_err_t restore_err = esp_wifi_set_config(WIFI_IF_STA, &original_config);
    const esp_err_t reconnect_err = restore_err == ESP_OK ? esp_wifi_connect() : restore_err;
    if (message != nullptr) {
      *message = std::string("Wi-Fi BSSID pin update failed while setting the station config: ") +
                 esp_err_to_name(update_err);
      *message += reconnect_err == ESP_OK
                      ? "; previous station association restarted"
                      : std::string("; previous station association restart failed: ") +
                            esp_err_to_name(reconnect_err);
    }
    return false;
  }

  const esp_err_t connect_err = esp_wifi_connect();
  if (connect_err != ESP_OK) {
    const esp_err_t rollback_config_err = esp_wifi_set_config(WIFI_IF_STA, &original_config);
    const esp_err_t rollback_connect_err =
        rollback_config_err == ESP_OK ? esp_wifi_connect() : rollback_config_err;
    if (message != nullptr) {
      *message = std::string("Wi-Fi BSSID pin update failed while reconnecting the station: ") +
                 esp_err_to_name(connect_err);
      if (rollback_config_err != ESP_OK) {
        *message += std::string("; previous station config restore failed: ") +
                    esp_err_to_name(rollback_config_err);
      } else if (rollback_connect_err != ESP_OK) {
        *message += std::string("; previous station reconnect failed: ") +
                    esp_err_to_name(rollback_connect_err);
      } else {
        *message += "; previous station association restarted";
      }
    }
    return false;
  }
  if (station_transition_started != nullptr) *station_transition_started = true;

  if (message != nullptr) {
    *message = bssid.empty() ? "Wi-Fi BSSID pin cleared; station reassociation started"
                             : "Wi-Fi BSSID pin updated; station reassociation started";
  }
  return true;
#else
  (void) bssid;
  (void) station_transition_started;
  if (message != nullptr) *message = "Wi-Fi control accepted by host test adapter";
  return true;
#endif
}

bool RuntimeDirectHttpBridge::handle_wifi_control_(const EspectreCommand &command,
                                                    std::string *message) {
  if (command.command == "scan_wifi") {
#if defined(ESP_PLATFORM)
    const std::string configured_ssid = wifi_snapshot_().ssid;
    if (configured_ssid.empty()) {
      if (message != nullptr) *message = "Wi-Fi access point scan requires a configured SSID";
      return false;
    }
    std::vector<uint8_t> scan_ssid(configured_ssid.begin(), configured_ssid.end());
    scan_ssid.push_back(0U);
    wifi_scan_config_t scan{};
    scan.ssid = scan_ssid.data();
    const esp_err_t result = esp_wifi_scan_start(&scan, false);
    if (result == ESP_OK && config_.wifi_scan_started) config_.wifi_scan_started();
    if (message != nullptr) {
      *message = result == ESP_OK ? "Wi-Fi access point scan started"
                                  : "Wi-Fi access point scan could not be started";
    }
    return result == ESP_OK;
#else
    if (config_.wifi_scan_started) config_.wifi_scan_started();
    if (message != nullptr) *message = "Wi-Fi control accepted by host test adapter";
    return true;
#endif
  }
  if (command.command != "set_wifi_bssid" && command.command != "clear_wifi_bssid") {
    return false;
  }
  const std::string pin = command.command == "clear_wifi_bssid" ? std::string{} : command.wifi_bssid;
  if (config_.wifi_bssid_pin_setter) {
    return config_.wifi_bssid_pin_setter(pin, command.wifi_bssid_force, message);
  }
  return apply_wifi_bssid_pin(pin, message);
}

std::string RuntimeDirectHttpBridge::capabilities_payload_() const {
  const RuntimeCapabilities capabilities = control_capabilities_();
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  EspectreDeviceInfo info;
  info.frontend = config_.frontend;
  info.firmware_version = config_.firmware_version;
  info.chip = config_.chip;
  info.supports_info = true;
  info.supports_diagnostics = capabilities.supports_extended_diagnostics;
  info.supports_runtime_threshold = capabilities.supports_runtime_threshold_updates;
  info.supports_runtime_motion_hits = capabilities.supports_runtime_motion_hits_updates;
  info.supports_runtime_detector = capabilities.supports_runtime_detector_selection;
  info.supports_manual_recalibration = capabilities.supports_manual_recalibration;
  info.supports_traffic_control = capabilities.supports_traffic_control;
  info.supports_traffic_target_mac = capabilities.supports_traffic_target_mac;
  info.supports_csi_sample_spacing = capabilities.supports_csi_sample_spacing;
  info.csi_traffic_udp_port = runtime_->effective_config().csi_traffic_udp_port;
  info.csi_traffic_multicast_group = runtime_->effective_config().csi_traffic_multicast_group;
  return espectre_capabilities_payload(device, info, capability_profile_());
}

std::string RuntimeDirectHttpBridge::device_payload_() const {
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  device.device_label = device_label_();
  EspectreDeviceInfo info;
  info.frontend = config_.frontend;
  info.firmware_version = config_.firmware_version;
  info.chip = config_.chip;
  info.evaluation_interval_ms = runtime_->effective_config().evaluation_interval_ms;
  info = normalize_protocol_device_info(info, &runtime_->snapshot(),
                                        config_.frontend.c_str(),
                                        config_.chip.c_str());
  return espectre_device_payload(device, info);
}

std::string RuntimeDirectHttpBridge::health_payload_() const {
  EspectreDeviceConfig device;
  device.device_id = config_.device_id;
  return espectre_health_payload(device, true, monotonic_now_ms());
}

std::string RuntimeDirectHttpBridge::sensing_payload_() const {
  const RuntimeConfig &config = runtime_->effective_config();
  std::string out{"{"};
  const RuntimeSnapshot &snapshot = runtime_->snapshot();
  const bool collecting = runtime_->operation_state() == RuntimeOperationState::RAW_COLLECTION;
  append_bool(&out, "enabled", runtime_->services_armed(), true);
  append_bool(&out, "ready", snapshot.ready_to_publish && !collecting);
  append_bool(&out, "calibrating", runtime_->is_calibrating());
  append_json_pair(&out, "mode", collecting ? "csi_collection" : "sensing");
  append_bool(&out, "derived_events_paused", collecting);
  append_json_pair(&out, "detector", detection_algorithm_name(config.detection_algorithm));
  append_float(&out, "threshold", snapshot.threshold);
  append_uint(&out, "motion_on_hits", config.motion_on_hits);
  append_uint(&out, "motion_off_hits", config.motion_off_hits);
  append_json_pair(&out, "traffic_generator_mode", traffic_generator_mode_name(config.traffic_generator_mode));
  append_json_pair(&out, "traffic_generator_target_mac", config.traffic_generator_target_mac.c_str());
  append_uint(&out, "csi_target_pps", config.csi_target_pps);
  if (runtime_->capabilities().supports_csi_sample_spacing) {
    append_json_pair(&out, "csi_sample_spacing", csi_sample_spacing_name(config.csi_sample_spacing));
  }
  append_uint(&out, "csi_traffic_udp_port", config.csi_traffic_udp_port);
  append_json_pair(&out, "csi_traffic_multicast_group", config.csi_traffic_multicast_group.c_str());
  out += "}";
  return out;
}

std::string RuntimeDirectHttpBridge::wifi_payload_() const {
  const DirectWifiSnapshot wifi = wifi_snapshot_();
  std::string out{"{"};
  append_bool(&out, "configured", wifi.configured, true);
  append_bool(&out, "connected", wifi.connected);
  append_json_pair(&out, "ssid", wifi.ssid.c_str());
  append_json_pair(&out, "bssid", wifi.bssid.c_str());
  if (!wifi.apply_state.empty()) {
    append_json_pair(&out, "pinned_bssid", wifi.pinned_bssid.c_str());
    append_json_pair(&out, "apply_state", wifi.apply_state.c_str());
    append_json_pair(&out, "apply_message", wifi.apply_message.c_str());
  }
  append_json_pair(&out, "band", wifi.band.c_str());
  append_uint(&out, "channel", wifi.channel);
  out += ",\"rssi_dbm\":";
  out += wifi.rssi_dbm == INT16_MIN ? "null" : std::to_string(wifi.rssi_dbm);
  out += "}";
  return out;
}

std::string RuntimeDirectHttpBridge::diagnostics_payload_(const std::vector<std::string> &fields) const {
  RuntimeDiagnosticsSnapshot snapshot;
  DirectHttpServiceDiagnostics direct_http_values;
  bool direct_http_loaded = false;
  RawCsiSessionDiagnostics raw_csi_values;
  bool raw_csi_loaded = false;
  bool loaded = false;
  const std::function<const RuntimeDiagnosticsSnapshot &()> get_snapshot = [&]() -> const RuntimeDiagnosticsSnapshot & {
    if (!loaded) {
      snapshot = runtime_->diagnostics();
      loaded = true;
    }
    return snapshot;
  };
  const uint32_t now = monotonic_now_ms();
  const RuntimeDiagnosticsSample *sample = config_.diagnostics_sample_getter ? config_.diagnostics_sample_getter() : nullptr;
  return diagnostic_response(fields, ESPECTRE_DIAGNOSTIC_PROFILE_BRIDGE, [&](const char *key) -> std::string {
    if (std::strcmp(key, "timestamp_ms") == 0) return std::to_string(now);
    if (std::strcmp(key, "uptime") == 0) return std::to_string(now / 1000U);
    if (std::strcmp(key, "loop_time_ms") == 0) return config_.loop_time_ms_getter ? std::to_string(config_.loop_time_ms_getter()) : "null";
    if (std::strcmp(key, "runtime_motion_event_drops_total") == 0) return config_.runtime_events ? std::to_string(config_.runtime_events->motion_state_drops_total()) : "null";
    if (std::strncmp(key, "direct_http.", 12U) == 0) {
      if (!direct_http_loaded) {
        direct_http_values = service_ ? service_->diagnostics() : DirectHttpServiceDiagnostics{};
        direct_http_loaded = true;
      }
      const auto &values = direct_http_values;
      if (std::strcmp(key, "direct_http.event_clients") == 0) return std::to_string(event_client_count_.load(std::memory_order_relaxed));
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
    return runtime_diagnostic_value(key, sample, get_snapshot);
  });
}

void RuntimeDirectHttpBridge::refresh_peer_candidate_() {
  if (config_.peer_discovery == nullptr) return;
  const std::string device_id = format_espectre_device_id(config_.device_id);
  const std::string device_label = device_label_();
  const std::string display_name = device_label.empty() ? config_.device_name : device_label;
  PeerDiscoveryCandidate local;
  local.instance = device_label.empty() ? "ESPectre " + device_id : device_label + " " + device_id;
  local.hostname = config_.hostname;
  local.device_id = device_id;
  local.name = display_name;
  local.frontend = config_.frontend;
  local.txt_version = ESPECTRE_DNS_SD_TXT_SCHEMA_VERSION;
  local.protocol_version = ESPECTRE_PROTOCOL_VERSION;
  local.transport = ESPECTRE_DIRECT_HTTP_TRANSPORT;
  local.path = ESPECTRE_DIRECT_HTTP_BASE_ENDPOINT;
  local.firmware = config_.firmware_version;
  local.chip = config_.chip;
  local.capabilities = "sensing,motion,devices";
  if (config_.raw_csi && runtime_->capabilities().supports_raw_csi) local.capabilities += ",csi";
  local.port = config_.port;
  config_.peer_discovery->set_local_candidate(std::move(local));
}

void RuntimeDirectHttpBridge::notify_config_changed_() {
  if (config_changed_) {
    config_changed_();
  }
}

}  // namespace espectre
