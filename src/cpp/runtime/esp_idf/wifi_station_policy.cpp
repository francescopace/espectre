// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.

#include "wifi_station_policy.h"

#if !defined(ARDUINO) && CONFIG_SOC_WIFI_SUPPORT_5G
extern "C" esp_err_t __real_esp_wifi_connect(void);

// ESPHome and MicroPython replace the station configuration after STA_START.
// Matter can instead join with credentials restored by the driver. Apply the
// policy at their common association boundary, outside the CSI callback.
extern "C" esp_err_t __wrap_esp_wifi_connect(void) {
  using namespace espectre::station_policy;
#ifndef ESPECTRE_DEDICATED_STATION
  if (users.load(std::memory_order_relaxed) == 0U) return __real_esp_wifi_connect();
#endif
  wifi_band_mode_t mode = WIFI_BAND_MODE_AUTO;
  if (esp_wifi_get_band_mode(&mode) == ESP_OK && mode == WIFI_BAND_MODE_2G_ONLY) {
    return __real_esp_wifi_connect();
  }
  bool changed = false;
  // An optional capability update must never prevent commissioning or
  // recovery over the network. The runtime checks again on association.
  (void) apply_configured_station(changed);
  return __real_esp_wifi_connect();
}
#endif
