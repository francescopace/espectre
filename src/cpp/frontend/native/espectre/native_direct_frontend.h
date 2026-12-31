/*
 * ESPectre - Native Direct Frontend Adapter
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "espectre_services_sdk.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>


namespace espectre {

class NativeFrontend;

struct NativeWifiProvisioningInfo {
  struct AccessPoint {
    std::string bssid;
    int8_t rssi_dbm{0};
    uint8_t channel{0U};
  };

  std::string ssid;
  std::string bssid;
  uint8_t channel{0U};
  bool has_saved_config{false};
  WifiBandPolicy band_policy{WifiBandPolicy::BAND_2G};
  std::string apply_state{ESPECTRE_WIFI_APPLY_STATE_IDLE};
  std::string apply_message;
  bool scan_pending{false};
  std::string scan_message;
  std::vector<AccessPoint> access_points;
  bool band_control{false};
  uint32_t band_change_id{0U};
  std::string band_change_result{"idle"};
  bool apply_pending() const { return espectre_wifi_apply_in_progress(apply_state); }
};

class NativeDirectFrontend {
 public:
  NativeDirectFrontend(NativeFrontend &owner, IDirectHttpService *service);

  void set_peer_discovery_service(IPeerDiscoveryService *service);
  void set_wifi_provisioning_info(const NativeWifiProvisioningInfo &info);
  void refresh_identity();
  void refresh();
  void loop();
  void shutdown();
  void shutdown_peer_discovery();

  size_t client_count() const { return client_count_; }
  bool supports_local_upload() const;
  bool can_upload() const {
    return service_ != nullptr && service_->running() && !wifi_info_.scan_pending &&
           !wifi_info_.apply_pending() && !band_change_pending();
  }
  bool band_change_pending() const { return wifi_info_.band_change_result == "pending"; }
  bool supports_wifi_band() const { return wifi_info_.band_control; }
  bool wifi_configured() const { return !wifi_info_.ssid.empty(); }
  bool peer_discovery_available() const { return peer_discovery_enabled_; }
  bool raw_stream_available() const { return session_tokens_enabled_; }
  void publish_event(const char *event_name, const std::string &data_json, bool replaceable_telemetry = false);
  std::string capabilities_payload() const;
  std::string device_payload() const;
  std::string health_payload(bool online) const;
  std::string sensing_payload() const;
  std::string wifi_payload(bool mqtt_safe = false) const;
  std::string mqtt_payload() const;
  std::string ota_payload() const;
  std::string wifi_access_points_payload() const;
  std::string diagnostics_payload(const std::vector<std::string> &fields = {}) const;

 private:
  std::string handle_request_(const DirectRequest &request, uint64_t connection_token);
  IDirectHttpService::DeferredRequestResult handle_deferred_request_(uint64_t connection_token,
                                                                     const DirectRequest &request);
  void refresh_peer_candidate_();

  NativeFrontend &owner_;
  IDirectHttpService *service_{nullptr};
  IPeerDiscoveryService *peer_discovery_{nullptr};
  NativeWifiProvisioningInfo wifi_info_{};
  std::shared_ptr<void> wifi_apply_reservation_{};
  size_t client_count_{0U};
#ifdef ESPECTRE_SDK_HAS_PRESENCE
  void publish_presence_if_due_();
  bool presence_published_{false};
  bool presence_known_{false};
  bool presence_occupied_{false};
  bool presence_score_valid_{false};
  uint8_t presence_warmup_s_{0U};
  uint32_t presence_sequence_{0U};
  uint32_t presence_published_ms_{0U};
#endif
  bool peer_discovery_enabled_{false};
  bool session_tokens_enabled_{false};
  RawCsiSessionController raw_session_controller_{};
};

}  // namespace espectre
