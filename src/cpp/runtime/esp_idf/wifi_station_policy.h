// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include "sdkconfig.h"
#include "esp_wifi.h"

#include <atomic>

#if CONFIG_SOC_WIFI_SUPPORT_5G || CONFIG_SOC_WIFI_HE_SUPPORT
#define ESPECTRE_WIFI_HAS_BEAMFORMEE 1
#else
#define ESPECTRE_WIFI_HAS_BEAMFORMEE 0
#endif

namespace espectre::station_policy {

// Sounding is negotiated with the AP even when CSI comes from a peer.
// Change only the capabilities supported by this radio. The IDF station
// fields are available on all supported IDF versions (5.5.3 and newer).
inline bool suppress_sounding(wifi_sta_config_t &sta) {
  bool changed = false;
#if CONFIG_SOC_WIFI_SUPPORT_5G
  if (!sta.vht_su_beamformee_disabled || !sta.vht_mu_beamformee_disabled) {
    sta.vht_su_beamformee_disabled = 1;
    sta.vht_mu_beamformee_disabled = 1;
    changed = true;
  }
#endif
#if CONFIG_SOC_WIFI_HE_SUPPORT
  if (!sta.he_su_beamformee_disabled || !sta.he_trig_su_bmforming_feedback_disabled ||
      !sta.he_trig_mu_bmforming_partial_feedback_disabled || !sta.he_trig_cqi_feedback_disabled) {
    sta.he_su_beamformee_disabled = 1;
    sta.he_trig_su_bmforming_feedback_disabled = 1;
    sta.he_trig_mu_bmforming_partial_feedback_disabled = 1;
    sta.he_trig_cqi_feedback_disabled = 1;
    changed = true;
  }
#endif
  (void) sta;
  return changed;
}

#if ESPECTRE_WIFI_HAS_BEAMFORMEE
// A component may be linked into an application that never starts sensing.
// Native also writes the flags directly when it creates a fresh configuration.
inline std::atomic<unsigned> users{0};

inline esp_err_t apply_configured_station(bool &changed) {
  wifi_config_t config{};
  const esp_err_t err = esp_wifi_get_config(WIFI_IF_STA, &config);
  changed = err == ESP_OK && config.sta.ssid[0] != 0 && suppress_sounding(config.sta);
  return changed ? esp_wifi_set_config(WIFI_IF_STA, &config) : err;
}
#endif

}  // namespace espectre::station_policy
