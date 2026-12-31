/*
 * ESPectre - Native Frontend Orchestrator
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

#include "espectre_services_sdk.h"
#include "native_frontend.h"

#include <esp_log.h>
#include <esp_timer.h>

#include <utility>

#include "frontend_loop_timer.h"
#include "home_assistant_mqtt_frontend.h"
#include "native_command_bindings.h"
#include "native_mqtt_frontend.h"
#include "sdkconfig.h"

namespace espectre {

namespace {

[[maybe_unused]] static const char *const TAG = "espectre.native";

}  // namespace

NativeFrontend::NativeFrontend(IMqttTransport *mqtt_transport, IOtaService *ota_service,
                               IDirectHttpService *direct_service)
    : ota_service_(ota_service),
      command_bindings_(std::make_unique<NativeCommandBindings>(*this)),
      direct_frontend_(std::make_unique<NativeDirectFrontend>(*this, direct_service)),
      mqtt_frontend_(std::make_unique<NativeMqttFrontend>(*this, mqtt_transport)) {}

NativeFrontend::~NativeFrontend() { shutdown(); }

void NativeFrontend::set_runtime_config(const RuntimeConfig &config) {
  RuntimeConfig native_config = config;
  native_config.runtime_detector_selection_enabled = true;
  native_config.persist_runtime_overrides = true;
  runtime_.set_config(native_config);
}

void NativeFrontend::set_device_config(const EspectreDeviceConfig &config) {
  device_config_ = config;
  direct_frontend_->refresh_identity();
}

void NativeFrontend::set_device_info(const EspectreDeviceInfo &info) {
  device_info_ = info;
  direct_frontend_->refresh_identity();
  if (mqtt_frontend_->connected()) {
    mqtt_frontend_->publish_message("wifi", direct_frontend_->wifi_payload(true), true);
  }
}

void NativeFrontend::set_peer_discovery_service(IPeerDiscoveryService *service) {
  direct_frontend_->set_peer_discovery_service(service);
}

void NativeFrontend::set_wifi_provisioning_info(const WifiProvisioningInfo &info) {
  direct_frontend_->set_wifi_provisioning_info(info);
}

void NativeFrontend::set_provisioning_command_callback(ProvisioningCommandCallback callback) {
  provisioning_command_callback_ = std::move(callback);
}

void NativeFrontend::set_wifi_scan_callback(WifiScanCallback callback) { wifi_scan_callback_ = std::move(callback); }

void NativeFrontend::set_device_config_change_callback(DeviceConfigChangeCallback callback) {
  device_config_change_callback_ = std::move(callback);
}

size_t NativeFrontend::direct_client_count() const { return direct_frontend_->client_count(); }

bool NativeFrontend::begin_serial_provisioning(WifiProvisioningService &provisioning, const std::string &ssid,
                                               const std::string &password, std::string *message) const {
  // Improv runs on the frontend loop. Reject before staging a new network in NVS.
  if (ota_frontend_quiesced_) {
    if (message != nullptr) *message = "OTA update in progress";
    return false;
  }
  return provisioning.begin_serial_provisioning(ssid, password, message);
}

void NativeFrontend::prepare_for_wifi_reconfigure() {
  // A new operation can start before loop() consumes the previous resume.
  wifi_reconfigure_resume_pending_ = false;
  if (wifi_reconfigure_quiesced_) {
    return;
  }
  wifi_reconfigure_quiesced_ = true;
  if (ota_frontend_quiesced_) {
    wifi_reconfigure_sensing_requested_ = ota_services_were_armed_;
    return;
  }
  wifi_reconfigure_sensing_requested_ = runtime_.services_armed();
  if (wifi_reconfigure_sensing_requested_) {
    runtime_.set_services_armed(false);
  }
}

void NativeFrontend::resume_after_wifi_reconfigure() {
  if (!wifi_reconfigure_quiesced_) {
    return;
  }
  // The Wi-Fi service and runtime receive the same transition through
  // separate queues, so the runtime queue must drain before sensing resumes.
  wifi_reconfigure_resume_pending_ = true;
}

bool NativeFrontend::setup() {
#ifdef ESPECTRE_SDK_HAS_PRESENCE
  runtime_.config().experimental_presence = true;
#endif
  update_live_telemetry_enabled_();
  if (!runtime_.setup(this)) {
    ESP_LOGE(TAG, "ESPectre runtime setup failed");
    return false;
  }
  if (ota_service_ != nullptr) {
    ota_service_->set_prepare_for_update_callback([this]() { this->prepare_for_ota_(); });
    if (direct_frontend_->supports_local_upload()) {
      ota_service_->set_prepare_local_callback([this]() {
        if (ota_frontend_quiesced_ || wifi_reconfigure_quiesced_ || !direct_frontend_->can_upload()) return false;
        // A Direct Wi-Fi change may still be waiting for its ACK. Share its
        // exclusion with raw collection until upload failure or reboot.
        local_upload_reservation_ = runtime_.try_reserve_wifi_update();
        if (!local_upload_reservation_) return false;
        prepare_for_ota_();
        return true;
      });
    }
    ota_service_->set_status_callback([this](const EspectreOtaStatus &status) {
      // Local uploads keep Direct clients connected through the terminal event.
      if (!ota_frontend_quiesced_ || local_upload_reservation_) publish_ota_status_(status);
      if (status.state == EspectreOtaState::ERROR) resume_after_ota_error_();
    });
  }
  mqtt_frontend_->setup();
  direct_frontend_->refresh();
  ESP_LOGI(TAG, "Native frontend initialized");
  return true;
}

void NativeFrontend::loop() {
  FrontendLoopTimer loop_timer(last_loop_time_ms_);
  runtime_.loop();
  if (wifi_reconfigure_resume_pending_) {
    wifi_reconfigure_resume_pending_ = false;
    // A failed first setup can finish with no network. Keep sensing paused
    // and remember the user's request until a later attempt succeeds.
    if (direct_frontend_->wifi_configured()) {
      wifi_reconfigure_quiesced_ = false;
      if (wifi_reconfigure_sensing_requested_ && !ota_frontend_quiesced_) {
        runtime_.set_services_armed(true);
      }
      wifi_reconfigure_sensing_requested_ = false;
    }
  }
  drain_pending_runtime_events_();
  mqtt_frontend_->loop();
  direct_frontend_->loop();
  if (ota_service_ != nullptr) {
    ota_service_->loop();
  }
}

void NativeFrontend::shutdown() {
  runtime_events_.clear();
  sensing_publish_pending_ = false;
  wifi_reconfigure_resume_pending_ = false;
  wifi_reconfigure_quiesced_ = false;
  wifi_reconfigure_sensing_requested_ = false;
  direct_frontend_->shutdown();
  direct_frontend_->shutdown_peer_discovery();
  update_live_telemetry_enabled_();
  mqtt_frontend_->publish_status(false);
  runtime_.shutdown();
  mqtt_frontend_->shutdown();
  if (ota_service_ != nullptr) {
    ota_service_->shutdown();
  }
}

void NativeFrontend::on_sensing_readiness_changed(const RuntimeSnapshot &snapshot) {
  if (!snapshot.ready_to_publish) runtime_events_.clear();
  mqtt_frontend_->home_assistant().schedule_state();
  if (runtime_.operation_state() != RuntimeOperationState::RAW_COLLECTION) {
    publish_runtime_status_state_();
  }
}

void NativeFrontend::on_motion_state_changed(const RuntimeSnapshot &snapshot) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION || !snapshot.ready_to_publish) {
    return;
  }
  (void)runtime_events_.post_motion_state(snapshot);
}

void NativeFrontend::on_periodic_update(const RuntimeSnapshot &snapshot, uint32_t csi_accepted) {
  (void)snapshot;
  (void)csi_accepted;
}

void NativeFrontend::on_threshold_changed(const RuntimeSnapshot &snapshot) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) return;
  // Commands and calibration publish the complete sensing state themselves.
  // A detector-driven adjustment still needs a publication after runtime.loop().
  sensing_publish_pending_ = true;
  if (snapshot.ready_to_publish) {
    mqtt_frontend_->home_assistant().publish_threshold(snapshot.threshold);
  }
}

void NativeFrontend::on_detector_changed(const RuntimeSnapshot &snapshot) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) return;
  sensing_publish_pending_ = true;
  if (snapshot.ready_to_publish) {
    if (snapshot.detector_name != nullptr) {
      mqtt_frontend_->home_assistant().publish_detector(snapshot.detector_name);
    }
    mqtt_frontend_->home_assistant().publish_threshold(snapshot.threshold);
  }
}

void NativeFrontend::on_calibration_started(const RuntimeSnapshot &) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) return;
  mqtt_frontend_->home_assistant().publish_calibrate(true);
  if (!protocol_recalibration_command_active_) {
    publish_runtime_status_state_();
  }
}

void NativeFrontend::on_calibration_finished(const RuntimeSnapshot &snapshot, bool success) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) return;
  if (!success) {
    ESP_LOGW(TAG, "Calibration finished without a valid update");
  }
  mqtt_frontend_->home_assistant().publish_calibrate(false);
  if (snapshot.ready_to_publish) {
    mqtt_frontend_->home_assistant().publish_threshold(snapshot.threshold);
  }
  publish_runtime_status_state_();
}

void NativeFrontend::on_live_telemetry(const RuntimeSnapshot &snapshot) {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION || !snapshot.ready_to_publish) {
    return;
  }
  runtime_events_.post_live_telemetry(snapshot);
}

void NativeFrontend::drain_pending_runtime_events_() {
  if (runtime_.operation_state() == RuntimeOperationState::RAW_COLLECTION) {
    runtime_events_.clear();
    return;
  }
  if (sensing_publish_pending_) publish_runtime_config_state_();
  RuntimeSnapshot snapshot;
  while (runtime_events_.take_motion_state(snapshot)) {
    mqtt_frontend_->home_assistant().publish_motion(snapshot.motion_state);
  }
#ifdef ESPECTRE_SDK_HAS_SENSING_LOOP_BUDGET
  // Only the replaceable movement sample can wait. State changes above
  // still reach subscribers in the same pass.
  if (loop_budget_ && loop_budget_->defer_telemetry(esp_timer_get_time())) return;
#endif
  if (runtime_events_.take_live_telemetry(snapshot)) {
    const uint32_t now = now_ms_();
    const char *frontend = device_info_.frontend.empty() ? "native" : device_info_.frontend.c_str();
    const std::string payload = espectre_motion_payload(device_config_, snapshot, now, now / 1000U, frontend);
    fan_out_payload_("motion", "motion", payload, false, true);
    mqtt_frontend_->home_assistant().publish_movement(snapshot.movement_metric);
  }
}

void NativeFrontend::on_runtime_fault(const char *message) {
  direct_frontend_->publish_event("fault", espectre_fault_payload(device_config_, message, now_ms_()));
}

FrontendCommandResult NativeFrontend::dispatch_command_(const EspectreCommand &command, FrontendCommandOrigin origin,
                                                        bool allow_local_config, uint64_t connection_token) {
  return command_bindings_->execute(command, origin, allow_local_config, connection_token);
}

EspectreCommandProfile NativeFrontend::command_capability_profile_(bool allow_local_config) const {
  return command_bindings_->capability_profile(allow_local_config);
}

bool NativeFrontend::handle_threshold_write_(float threshold) {
  if (!runtime_.capabilities().supports_runtime_threshold_updates) {
    ESP_LOGW(TAG, "Runtime threshold updates are not supported");
    return false;
  }
  if (!runtime_.set_threshold(threshold)) {
    return false;
  }
  if (runtime_.snapshot().ready_to_publish) {
    mqtt_frontend_->home_assistant().publish_threshold(threshold);
  }
  return true;
}

bool NativeFrontend::handle_motion_hits_write_(uint8_t motion_on_hits, uint8_t motion_off_hits) {
  if (!runtime_.capabilities().supports_runtime_motion_hits_updates) {
    ESP_LOGW(TAG, "Runtime motion hit updates are not supported");
    return false;
  }
  if (!runtime_.set_motion_hits(motion_on_hits, motion_off_hits)) {
    return false;
  }
  mqtt_frontend_->home_assistant().publish_motion_hits(motion_on_hits, motion_off_hits);
  return true;
}

bool NativeFrontend::handle_traffic_generator_mode_write_(TrafficGeneratorMode mode) {
  if (!runtime_.capabilities().supports_traffic_control) {
    ESP_LOGW(TAG, "Runtime traffic control is not supported");
    return false;
  }
  if (!runtime_.set_traffic_generator_mode(mode)) {
    return false;
  }
  mqtt_frontend_->home_assistant().publish_traffic_control(runtime_.config().traffic_generator_mode);
  return true;
}

bool NativeFrontend::handle_csi_sample_spacing_write_(TemporalCsiSpacing spacing) {
  if (!runtime_.capabilities().supports_csi_sample_spacing) {
    ESP_LOGW(TAG, "Runtime CSI sample spacing is not supported");
    return false;
  }
  if (!runtime_.set_csi_sample_spacing(spacing)) {
    return false;
  }
  mqtt_frontend_->home_assistant().publish_csi_sample_spacing(runtime_.config().csi_sample_spacing);
  return true;
}

bool NativeFrontend::handle_detector_write_(DetectionAlgorithm algorithm) {
  if (!runtime_.capabilities().supports_runtime_detector_selection) {
    ESP_LOGW(TAG, "Runtime detector selection is not supported");
    return false;
  }
  return runtime_.set_detection_algorithm(algorithm);
}

bool NativeFrontend::handle_recalibration_write_() {
  if (!runtime_.capabilities().supports_manual_recalibration) {
    ESP_LOGW(TAG, "Manual recalibration is not supported");
    return false;
  }
  if (!runtime_.trigger_recalibration()) {
    return false;
  }
  mqtt_frontend_->home_assistant().publish_calibrate(runtime_.is_calibrating());
  return true;
}

void NativeFrontend::update_live_telemetry_enabled_() {
  runtime_.set_live_telemetry_enabled(mqtt_frontend_->connected() || direct_frontend_->client_count() > 0U);
}

void NativeFrontend::fan_out_payload_(const char *mqtt_suffix, const char *direct_event_name,
                                      const std::string &payload, bool mqtt_retain, bool replaceable_telemetry) {
  if (mqtt_suffix != nullptr) {
    (void)mqtt_frontend_->publish_message(mqtt_suffix, payload, mqtt_retain);
  }
  if (direct_event_name != nullptr) {
    direct_frontend_->publish_event(direct_event_name, payload, replaceable_telemetry);
  }
}

void NativeFrontend::publish_runtime_config_state_() {
  sensing_publish_pending_ = false;
  fan_out_payload_("sensing", "sensing", direct_frontend_->sensing_payload(), true);
}

void NativeFrontend::publish_runtime_status_state_() {
  const std::string payload = direct_frontend_->health_payload(!device_info_.network.ip_address.empty());
  mqtt_frontend_->publish_message("health", payload, true);
  direct_frontend_->publish_event("health", payload);
  publish_runtime_config_state_();
}

EspectreDeviceInfo NativeFrontend::mqtt_protocol_device_info_() const {
  EspectreDeviceInfo info = normalize_protocol_device_info(device_info_, &runtime_.snapshot(),
                                                           "native", CONFIG_IDF_TARGET);
  info.supports_info = true;
  info.supports_diagnostics = true;
  info.supports_device_config = true;
  info.supports_runtime_threshold = runtime_.capabilities().supports_runtime_threshold_updates;
  info.supports_runtime_motion_hits = runtime_.capabilities().supports_runtime_motion_hits_updates;
  info.supports_runtime_detector = runtime_.capabilities().supports_runtime_detector_selection;
  info.supports_manual_recalibration = runtime_.capabilities().supports_manual_recalibration;
  info.supports_traffic_control = runtime_.capabilities().supports_traffic_control;
  info.supports_traffic_target_mac = runtime_.capabilities().supports_traffic_target_mac;
  info.supports_csi_sample_spacing = runtime_.capabilities().supports_csi_sample_spacing;
  info.traffic_mode = traffic_generator_mode_name(runtime_.config().traffic_generator_mode);
  info.csi_target_pps = runtime_.config().csi_target_pps;
  info.csi_traffic_udp_port = runtime_.config().csi_traffic_udp_port;
  info.csi_traffic_multicast_group = runtime_.config().csi_traffic_multicast_group;
  info.evaluation_interval_ms = runtime_.config().evaluation_interval_ms;
  return info;
}

EspectreOtaStatus NativeFrontend::current_ota_status_() const {
  EspectreOtaStatus status = ota_service_ != nullptr ? ota_service_->status() : EspectreOtaStatus{};
  if ((status.current_version.empty() || status.current_version == "unknown") &&
      !device_info_.firmware_version.empty()) {
    status.current_version = device_info_.firmware_version;
  }
  return status;
}

void NativeFrontend::publish_ota_status_(const EspectreOtaStatus &status) {
  EspectreOtaStatus normalized = status;
  if ((normalized.current_version.empty() || normalized.current_version == "unknown") &&
      !device_info_.firmware_version.empty()) {
    normalized.current_version = device_info_.firmware_version;
  }
  const std::string payload = espectre_ota_status_payload(device_config_, normalized, now_ms_());
  fan_out_payload_(ota_frontend_quiesced_ ? nullptr : "ota", "ota", payload, true);
}

void NativeFrontend::prepare_for_ota_() {
  if (ota_frontend_quiesced_) {
    return;
  }
  ota_frontend_quiesced_ = true;
  // Wi-Fi may have paused sensing while still accepting changes to the requested state.
  ota_services_were_armed_ =
      wifi_reconfigure_quiesced_ ? wifi_reconfigure_sensing_requested_ : runtime_.services_armed();
  mqtt_frontend_->shutdown();
  // The local image is read by HTTPD, which must stay alive through the response.
  if (!local_upload_reservation_) direct_frontend_->shutdown();
  runtime_.quiesce();
}

void NativeFrontend::resume_after_ota_error_() {
  if (!ota_frontend_quiesced_) {
    return;
  }
  ota_frontend_quiesced_ = false;
  local_upload_reservation_.reset();
  if (ota_services_were_armed_ && !wifi_reconfigure_quiesced_ && direct_frontend_->wifi_configured()) {
    runtime_.set_services_armed(true);
  }
  ota_services_were_armed_ = false;
  mqtt_frontend_->setup();
  direct_frontend_->refresh();
  update_live_telemetry_enabled_();
}

uint32_t NativeFrontend::now_ms_() { return monotonic_now_ms(); }

}  // namespace espectre
