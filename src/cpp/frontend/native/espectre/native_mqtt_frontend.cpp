/*
 * ESPectre - Native MQTT Frontend Adapter
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

#include "espectre_services_sdk.h"
#include "native_mqtt_frontend.h"

#include <esp_log.h>

#include <string_view>
#include <utility>

#include "native_direct_frontend.h"
#include "native_frontend.h"
#include "sdkconfig.h"

namespace espectre {

namespace {

static const char *const TAG = "espectre.native.mqtt";

}  // namespace

NativeMqttFrontend::NativeMqttFrontend(NativeFrontend &owner, IMqttTransport *transport)
    : owner_(owner), transport_(transport), home_assistant_(owner, transport) {}

void NativeMqttFrontend::setup() {
  const bool was_connected = connected_;
  connected_ = false;
  pending_retained_.reset();
  home_assistant_.set_online(false);
  if (was_connected) {
    owner_.update_live_telemetry_enabled_();
  }
  (void)setup_frontend_mqtt_transport(
      transport_, owner_.device_config_, [this](const std::string &payload) { this->handle_command_(payload); },
      [this](bool connected) {
        this->connected_ = connected;
        this->pending_retained_.reset();
        this->home_assistant_.set_online(connected);
        this->owner_.update_live_telemetry_enabled_();
        if (connected) {
          this->publish_status(true);
          this->publish_sensing();
          this->publish_capabilities();
          this->publish_info();
          this->publish_wifi();
          this->publish_current_ota_status();
          this->home_assistant_.setup();
          this->home_assistant_.schedule_discovery();
        }
      },
      TAG);
}

void NativeMqttFrontend::loop() {
  if (transport_ != nullptr) {
    transport_->loop();
    retry_retained_();
    home_assistant_.drain_pending_snapshot();
  }
}

void NativeMqttFrontend::shutdown() {
  connected_ = false;
  pending_retained_.reset();
  home_assistant_.set_online(false);
  owner_.update_live_telemetry_enabled_();
  if (transport_ != nullptr) {
    transport_->shutdown();
  }
}

MqttTransportDiagnostics NativeMqttFrontend::diagnostics() const {
  return transport_ != nullptr ? transport_->diagnostics() : MqttTransportDiagnostics{};
}

bool NativeMqttFrontend::publish_message(const char *suffix, const std::string &payload, bool retain) {
  const bool queued = publish_frontend_mqtt_message(transport_, suffix, payload, retain);
  if (retain && connected_ && suffix != nullptr) {
    const std::string_view topic(suffix);
    if (topic == "health") pending_retained_[HEALTH] = !queued;
    else if (topic == "sensing") pending_retained_[SENSING] = !queued;
    else if (topic == "capabilities") pending_retained_[CAPABILITIES] = !queued;
    else if (topic == "device") pending_retained_[DEVICE] = !queued;
    else if (topic == "wifi") pending_retained_[WIFI] = !queued;
    else if (topic == "ota") pending_retained_[OTA] = !queued;
  }
  return queued;
}

void NativeMqttFrontend::retry_retained_() {
  // Rebuild only rejected topics, using the latest state before discovery takes the next slot.
  while (pending_retained_.any() && transport_->connected()) {
    const auto queue = transport_->diagnostics();
    if (queue.queue_capacity > 0U && queue.queued_publishes >= queue.queue_capacity) return;
    const auto pending = pending_retained_;
    // On dual-band devices, report the latest band outcome before availability.
    const bool band_control = owner_.direct_frontend_->supports_wifi_band();
    if (pending[WIFI] && band_control) publish_wifi();
    else if (pending[HEALTH]) publish_status(!band_control || !owner_.device_info_.network.ip_address.empty());
    else if (pending[SENSING]) publish_sensing();
    else if (pending[CAPABILITIES]) publish_capabilities();
    else if (pending[DEVICE]) publish_info();
    else if (pending[WIFI]) publish_wifi();
    else if (pending[OTA]) publish_current_ota_status();
    if (pending == pending_retained_) return;
  }
}

void NativeMqttFrontend::handle_command_(const std::string &payload) {
  EspectreCommand command;
  std::string parse_error;
  if (!parse_espectre_command_with_profile(payload, &command, &parse_error, owner_.command_capability_profile_(false))) {
    if (command.command.empty()) {
      command.command = "unknown";
    }
    FrontendCommandResult result;
    result.handled = true;
    result.command = std::move(command);
    result.code = frontend_command_parse_error_code(parse_error);
    result.message = std::move(parse_error);
    publish_command_result(result);
    return;
  }
#ifdef ESPECTRE_SDK_HAS_WIFI_BAND_CONTROL
  // A replay on subscription must never undo a local rollback or a reboot.
  if (command.command == "set_wifi_band" && transport_->command_retained()) {
    ESP_LOGW(TAG, "Ignoring retained Wi-Fi band request");
    return;
  }
#endif
  publish_command_result(owner_.dispatch_command_(command, FrontendCommandOrigin::MQTT, false));
}

void NativeMqttFrontend::publish_capabilities() {
  const EspectreDeviceInfo info = owner_.mqtt_protocol_device_info_();
  (void)publish_message(
      "capabilities",
      espectre_capabilities_payload(owner_.device_config_, info, owner_.command_capability_profile_(false)), true);
}

void NativeMqttFrontend::publish_info() {
  const EspectreDeviceInfo info = owner_.mqtt_protocol_device_info_();
  (void)publish_message("device", espectre_device_payload(owner_.device_config_, info), true);
}

void NativeMqttFrontend::publish_status(bool online) {
  (void)publish_message("health", owner_.direct_frontend_->health_payload(online), true);
}

void NativeMqttFrontend::publish_sensing() {
  (void)publish_message("sensing", owner_.direct_frontend_->sensing_payload(), true);
}

void NativeMqttFrontend::publish_wifi() {
  (void)publish_message("wifi", owner_.direct_frontend_->wifi_payload(true), true);
}

void NativeMqttFrontend::publish_ota_status(const EspectreOtaStatus &status) {
  (void)publish_message("ota", espectre_ota_status_payload(owner_.device_config_, status, owner_.now_ms_()), true);
}

void NativeMqttFrontend::publish_current_ota_status() {
  if (owner_.ota_service_ != nullptr) {
    publish_ota_status(owner_.current_ota_status_());
  }
}

void NativeMqttFrontend::publish_command_result(const FrontendCommandResult &result) {
  (void)publish_frontend_mqtt_command_result(transport_, owner_.device_config_, result);
}

}  // namespace espectre
