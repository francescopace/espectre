// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include "sdkconfig.h"
#include "esp_wifi.h"

#include <atomic>

#if CONFIG_SOC_WIFI_SUPPORT_5G
namespace espectre::station_policy {

// Only VHT MU feedback caused sustained CSI gaps on the measured 5 GHz link.
// Preserve the caller's VHT SU and HE capabilities.
inline bool disable_vht_mu(wifi_sta_config_t &sta) {
  if (sta.vht_mu_beamformee_disabled) return false;
  sta.vht_mu_beamformee_disabled = 1;
  return true;
}

// A component may be linked into an application that never starts sensing.
// Native also sets the flag directly when it creates a fresh configuration.
inline std::atomic<unsigned> users{0};

inline esp_err_t apply_configured_station(bool &changed) {
  wifi_config_t config{};
  const esp_err_t err = esp_wifi_get_config(WIFI_IF_STA, &config);
  changed = err == ESP_OK && config.sta.ssid[0] != 0 && disable_vht_mu(config.sta);
  return changed ? esp_wifi_set_config(WIFI_IF_STA, &config) : err;
}

}  // namespace espectre::station_policy
#endif
