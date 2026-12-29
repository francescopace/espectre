/*
 * ESPectre - CSI Platform Configuration Helpers
 *
 * Selects and builds ESP-IDF CSI capture settings for the sensing pipeline.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "esp_err.h"
#include "esp_wifi.h"
#include "runtime/csi_capture_profile.h"
#include "sdkconfig.h"
#include "wifi_csi_interface.h"

namespace espectre {

#if CONFIG_ESPECTRE_HT40_PAIRS_2G && (CONFIG_IDF_TARGET_ESP32 || CONFIG_IDF_TARGET_ESP32S2 || \
    CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3 || CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6)
constexpr bool HT40_PAIRS_2G_ENABLED = true;
#else
constexpr bool HT40_PAIRS_2G_ENABLED = false;
#endif

#if CONFIG_SOC_WIFI_SUPPORT_5G && CONFIG_ESPECTRE_HT40_PAIRS_5G
constexpr bool HT40_PAIRS_5G_ENABLED = true;
#else
constexpr bool HT40_PAIRS_5G_ENABLED = false;
#endif

constexpr bool HT40_PAIRS_ENABLED = HT40_PAIRS_2G_ENABLED || HT40_PAIRS_5G_ENABLED;

constexpr bool ht40_pairs_on_channel(uint8_t channel) {
  if (channel == 0U) return false;
  if (channel <= 14U) return HT40_PAIRS_2G_ENABLED;
  return HT40_PAIRS_5G_ENABLED;
}

constexpr CsiCaptureProfile select_csi_capture_profile(uint8_t wifi_channel,
                                                       bool requires_lltf = false,
                                                       CsiCapturePolicy requested = CsiCapturePolicy::AUTO) {
#if CONFIG_IDF_TARGET_ESP32C5
  constexpr bool kSupportsVht20 = true;
#else
  constexpr bool kSupportsVht20 = false;
#endif
  const auto profile = resolve_csi_capture_profile(requires_lltf, kSupportsVht20, wifi_channel, requested);
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  if (!csi_capture_profile_uses_lltf(profile) && ht40_pairs_on_channel(wifi_channel)) {
    return CsiCaptureProfile::HT40;
  }
#endif
  return profile;
}

/** Whether this target can acquire the requested profile. */
constexpr bool csi_capture_profile_supported(CsiCaptureProfile profile) {
  if (profile == CsiCaptureProfile::HT40) return HT40_PAIRS_ENABLED;
#if CONFIG_IDF_TARGET_ESP32C5
  if (profile == CsiCaptureProfile::VHT20) return !HT40_PAIRS_5G_ENABLED;
#endif
  return profile == CsiCaptureProfile::LLTF20 || profile == CsiCaptureProfile::HT20;
}

wifi_csi_config_t build_csi_config(CsiCaptureProfile profile);
esp_err_t configure_csi(IWiFiCSI *wifi_csi, CsiCaptureProfile profile);

}  // namespace espectre
