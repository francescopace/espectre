/*
 * ESPectre - Wi-Fi Lifecycle Manager
 *
 * Controls STA lifecycle and HT20 CSI compatibility for sensing runtimes.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "wifi_lifecycle.h"
#include "core/espectre_log.h"
#include "esp_wifi.h"
#include "sdkconfig.h"
#include "network_traffic.h"
#include "wifi_band_helpers.h"
#include "wifi_station_policy.h"
#include "esp_timer.h"

#include <algorithm>

#ifdef ESP_PLATFORM
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

#if defined(CONFIG_ESP_COEX_SW_COEXIST_ENABLE) && __has_include("esp_coexist.h")
#include "esp_coexist.h"
#define ESPECTRE_HAVE_ESP_COEXIST 1
#endif

namespace espectre {

static const char *WIFI_LIFECYCLE_TAG = "WiFiLifecycle";

namespace {

std::atomic<uint32_t> wifi_driver_generation{0U};
std::atomic<WiFiLifecycleManager *> csi_refresh_owner{nullptr};
constexpr uint64_t CSI_RX_REFRESH_TIMEOUT_US = 30000000U;
// Some access points refuse the first authentication after a station leaves,
// and the product may not retry a reconnect it did not start. The first delay
// leaves the product's own reconnect, if any, the first attempt; each failure
// doubles it up to the cap, so an access point that stays away is not polled.
constexpr uint64_t LATE_POLICY_RECONNECT_INITIAL_DELAY_US = 1000000U;
constexpr uint64_t LATE_POLICY_RECONNECT_MAX_DELAY_US = 60000000U;
#ifdef ESP_PLATFORM
constexpr uint32_t WIFI_DRIVER_POWER_CYCLE_SETTLE_MS = 250U;
#endif

enum class WiFiProtocolPolicyPath : uint8_t {
  ALREADY_PINNED,
  PINNED,
};

struct WiFiProtocolPolicyResult {
  esp_err_t err{ESP_OK};
  WiFiProtocolPolicyPath path{WiFiProtocolPolicyPath::PINNED};
};

// The sensing contract uses one 20 MHz, 64-bin geometry across bands. The
// lifecycle permits HT on 2.4 GHz and VHT on 5 GHz while keeping HE disabled.
//
// ESP-IDF exposes 802.11n on 2.4 GHz through the supported b/g/n protocol
// combination; WIFI_PROTOCOL_11N alone is not a valid station mode on the
// published ESPectre targets. 802.11b/g do not exist on 5 GHz, where 802.11a is
// the legacy OFDM floor under 802.11n.
constexpr uint16_t WIFI_PROTOCOL_CSI_2G = WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
constexpr wifi_bandwidth_t WIFI_BANDWIDTH_CSI = WIFI_BW20;
#if ESPECTRE_WIFI_DUAL_BAND
constexpr uint16_t WIFI_PROTOCOL_CSI_5G =
    WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N | WIFI_PROTOCOL_11AC;
#endif

const char *wifi_csi_policy_target_(WifiBandPolicy policy) {
  switch (policy) {
#if ESPECTRE_WIFI_DUAL_BAND
    case WifiBandPolicy::BAND_5G:
      return "5 GHz VHT20 11a/n/ac (11ax disabled)";
    case WifiBandPolicy::AUTO:
      return "20 MHz on both bands (2.4 GHz 11b/g/n, 5 GHz 11a/n/ac; 11ax disabled)";
#endif
    case WifiBandPolicy::BAND_2G:
    default:
      return "2.4 GHz HT20 11b/g/n (802.11ax disabled)";
  }
}

const char *wifi_band_policy_to_str_(WifiBandPolicy policy) {
  switch (policy) {
    case WifiBandPolicy::BAND_2G:
      return "2g";
    case WifiBandPolicy::BAND_5G:
      return "5g";
    case WifiBandPolicy::AUTO:
      return "auto";
    default:
      return "unknown";
  }
}

const char *bandwidth_to_str_(wifi_bandwidth_t bw) {
  switch (bw) {
    case WIFI_BW20:
      return "HT20";
    case WIFI_BW40:
      return "HT40";
#ifdef WIFI_BW80
    case WIFI_BW80:
      return "BW80";
#endif
#ifdef WIFI_BW160
    case WIFI_BW160:
      return "BW160";
#endif
#ifdef WIFI_BW80_BW80
    case WIFI_BW80_BW80:
      return "BW80+80";
#endif
    default:
      return "UNKNOWN";
  }
}

const char *protocol_policy_path_to_str_(WiFiProtocolPolicyPath path) {
  switch (path) {
    case WiFiProtocolPolicyPath::ALREADY_PINNED:
      return "sensing protocol set already active";
    case WiFiProtocolPolicyPath::PINNED:
      return "pinned the sensing protocol set explicitly";
    default:
      return "unknown";
  }
}

#if ESPECTRE_WIFI_DUAL_BAND
wifi_band_mode_t band_mode_for_policy_(WifiBandPolicy policy) {
  switch (policy) {
    case WifiBandPolicy::BAND_5G:
      return WIFI_BAND_MODE_5G_ONLY;
    case WifiBandPolicy::AUTO:
      return WIFI_BAND_MODE_AUTO;
    case WifiBandPolicy::BAND_2G:
    default:
      return WIFI_BAND_MODE_2G_ONLY;
  }
}

// Must run before the protocol and bandwidth policy. It selects which legacy
// or per-band ESP-IDF API is valid and prevents an integrator's explicit band
// choice from being overwritten by the sensing runtime.
esp_err_t set_wifi_band_mode_for_csi_(WifiBandPolicy policy) {
  const wifi_band_mode_t requested = band_mode_for_policy_(policy);
  wifi_band_mode_t current = requested;
  if (esp_wifi_get_band_mode(&current) == ESP_OK && current == requested) {
    return ESP_OK;
  }
  return esp_wifi_set_band_mode(requested);
}
#endif

WiFiProtocolPolicyResult set_wifi_protocol_for_csi_(WifiBandPolicy policy) {
#if ESPECTRE_WIFI_DUAL_BAND
  if (policy == WifiBandPolicy::AUTO) {
    wifi_protocols_t current{};
    if (esp_wifi_get_protocols(WIFI_IF_STA, &current) == ESP_OK &&
        current.ghz_2g == WIFI_PROTOCOL_CSI_2G && current.ghz_5g == WIFI_PROTOCOL_CSI_5G) {
      return WiFiProtocolPolicyResult{ESP_OK, WiFiProtocolPolicyPath::ALREADY_PINNED};
    }
    wifi_protocols_t protocols{WIFI_PROTOCOL_CSI_2G, WIFI_PROTOCOL_CSI_5G};
    const esp_err_t ret = esp_wifi_set_protocols(WIFI_IF_STA, &protocols);
    return WiFiProtocolPolicyResult{ret, WiFiProtocolPolicyPath::PINNED};
  }
#endif
  const uint8_t requested_protocol =
#if ESPECTRE_WIFI_DUAL_BAND
      policy == WifiBandPolicy::BAND_5G ? WIFI_PROTOCOL_CSI_5G : WIFI_PROTOCOL_CSI_2G;
#else
      WIFI_PROTOCOL_CSI_2G;
#endif
  uint8_t current_protocol = 0U;
  if (esp_wifi_get_protocol(WIFI_IF_STA, &current_protocol) == ESP_OK) {
    if (current_protocol == requested_protocol) {
      return WiFiProtocolPolicyResult{ESP_OK, WiFiProtocolPolicyPath::ALREADY_PINNED};
    }
  }
  const esp_err_t ret = esp_wifi_set_protocol(WIFI_IF_STA, requested_protocol);
  return WiFiProtocolPolicyResult{ret, WiFiProtocolPolicyPath::PINNED};
}

esp_err_t set_wifi_bandwidth_for_csi_(WifiBandPolicy policy) {
#if ESPECTRE_WIFI_DUAL_BAND
  if (policy == WifiBandPolicy::AUTO) {
    wifi_bandwidths_t current{};
    if (esp_wifi_get_bandwidths(WIFI_IF_STA, &current) == ESP_OK &&
        current.ghz_2g == WIFI_BANDWIDTH_CSI && current.ghz_5g == WIFI_BANDWIDTH_CSI) {
      return ESP_OK;
    }
    wifi_bandwidths_t bandwidths{WIFI_BANDWIDTH_CSI, WIFI_BANDWIDTH_CSI};
    return esp_wifi_set_bandwidths(WIFI_IF_STA, &bandwidths);
  }
#endif
  wifi_bandwidth_t current_bandwidth = WIFI_BW20;
  if (esp_wifi_get_bandwidth(WIFI_IF_STA, &current_bandwidth) == ESP_OK &&
      current_bandwidth == WIFI_BANDWIDTH_CSI) {
    return ESP_OK;
  }
  return esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BANDWIDTH_CSI);
}

#if ESPECTRE_WIFI_DUAL_BAND
// Run on the owner task. A framework can replace its station settings
// after STA_START, and Arduino library builds cannot install linker hooks.
bool update_vht_mu_policy_(bool &renegotiation_pending) {
  // Never force an existing 2.4 GHz station to rejoin for a VHT capability.
  uint8_t primary = 0;
  wifi_second_chan_t second = WIFI_SECOND_CHAN_NONE;
  if (esp_wifi_get_channel(&primary, &second) != ESP_OK) return false;
  if (primary <= WIFI_CHANNEL_2G_MAX) {
    renegotiation_pending = false;
    return false;
  }
  bool changed = false;
  const esp_err_t err = station_policy::apply_configured_station(changed);
  if (err != ESP_OK) {
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Could not disable VHT MU feedback: %s", esp_err_to_name(err));
    return false;
  }
  renegotiation_pending |= changed;
  return renegotiation_pending;
}
#endif

bool wifi_csi_policy_is_active_(WifiBandPolicy policy) {
#if ESPECTRE_WIFI_DUAL_BAND
  if (policy == WifiBandPolicy::AUTO) {
    wifi_band_mode_t band_mode = WIFI_BAND_MODE_AUTO;
    wifi_protocols_t protocols{};
    wifi_bandwidths_t bandwidths{};
    return esp_wifi_get_band_mode(&band_mode) == ESP_OK &&
           band_mode == WIFI_BAND_MODE_AUTO &&
           esp_wifi_get_protocols(WIFI_IF_STA, &protocols) == ESP_OK &&
           protocols.ghz_2g == WIFI_PROTOCOL_CSI_2G &&
           protocols.ghz_5g == WIFI_PROTOCOL_CSI_5G &&
           esp_wifi_get_bandwidths(WIFI_IF_STA, &bandwidths) == ESP_OK &&
           bandwidths.ghz_2g == WIFI_BANDWIDTH_CSI &&
           bandwidths.ghz_5g == WIFI_BANDWIDTH_CSI;
  }
  wifi_band_mode_t band_mode = WIFI_BAND_MODE_AUTO;
  if (esp_wifi_get_band_mode(&band_mode) != ESP_OK ||
      band_mode != band_mode_for_policy_(policy)) {
    return false;
  }
#endif

  const uint8_t requested_protocol =
#if ESPECTRE_WIFI_DUAL_BAND
      policy == WifiBandPolicy::BAND_5G ? WIFI_PROTOCOL_CSI_5G : WIFI_PROTOCOL_CSI_2G;
#else
      WIFI_PROTOCOL_CSI_2G;
#endif
  uint8_t protocol = 0U;
  wifi_bandwidth_t bandwidth = WIFI_BW20;
  return esp_wifi_get_protocol(WIFI_IF_STA, &protocol) == ESP_OK &&
         protocol == requested_protocol &&
         esp_wifi_get_bandwidth(WIFI_IF_STA, &bandwidth) == ESP_OK &&
         bandwidth == WIFI_BANDWIDTH_CSI;
}

void log_wifi_protocol_state_(const char *log_tag, WifiBandPolicy policy) {
#if ESPECTRE_WIFI_DUAL_BAND
  if (policy == WifiBandPolicy::AUTO) {
    wifi_protocols_t protocols{};
    const esp_err_t err = esp_wifi_get_protocols(WIFI_IF_STA, &protocols);
    if (err != ESP_OK) {
      ESPECTRE_LOGW(log_tag, "Wi-Fi protocol: unavailable (%s)", esp_err_to_name(err));
      return;
    }
    ESPECTRE_LOGD(log_tag, "Wi-Fi protocol: 2.4 GHz 0x%04X, 5 GHz 0x%04X",
             static_cast<unsigned>(protocols.ghz_2g), static_cast<unsigned>(protocols.ghz_5g));
    if ((protocols.ghz_2g & WIFI_PROTOCOL_11N) == 0U ||
        (protocols.ghz_5g & WIFI_PROTOCOL_11N) == 0U) {
      ESPECTRE_LOGW(log_tag, "Wi-Fi protocol does not include 11n on both bands");
    }
    return;
  }
#endif
  uint8_t protocol = 0U;
  const esp_err_t err = esp_wifi_get_protocol(WIFI_IF_STA, &protocol);
  if (err != ESP_OK) {
    ESPECTRE_LOGW(log_tag, "Wi-Fi protocol: unavailable (%s)", esp_err_to_name(err));
    return;
  }
  const int has_11n = (protocol & WIFI_PROTOCOL_11N) ? 1 : 0;
  ESPECTRE_LOGD(log_tag, "Wi-Fi protocol: band=%s bitmap=0x%04X (802.11n=%d)",
           wifi_band_policy_to_str_(policy), static_cast<unsigned>(protocol), has_11n);
  if (has_11n == 0) {
    ESPECTRE_LOGW(log_tag, "Wi-Fi protocol does not include 11n support: 0x%04X",
             static_cast<unsigned>(protocol));
  }
}

void log_wifi_bandwidth_state_(const char *log_tag, WifiBandPolicy policy) {
#if ESPECTRE_WIFI_DUAL_BAND
  if (policy == WifiBandPolicy::AUTO) {
    wifi_bandwidths_t bandwidths{};
    const esp_err_t err = esp_wifi_get_bandwidths(WIFI_IF_STA, &bandwidths);
    if (err != ESP_OK) {
      ESPECTRE_LOGW(log_tag, "Wi-Fi bandwidth: unavailable (%s)", esp_err_to_name(err));
      return;
    }
    ESPECTRE_LOGD(log_tag, "Wi-Fi bandwidth: 2.4 GHz %s, 5 GHz %s",
             bandwidth_to_str_(bandwidths.ghz_2g), bandwidth_to_str_(bandwidths.ghz_5g));
    return;
  }
#endif
  wifi_bandwidth_t bw = WIFI_BW20;
  const esp_err_t err = esp_wifi_get_bandwidth(WIFI_IF_STA, &bw);
  if (err != ESP_OK) {
    ESPECTRE_LOGW(log_tag, "Wi-Fi bandwidth: unavailable (%s)", esp_err_to_name(err));
    return;
  }
  ESPECTRE_LOGD(log_tag, "Wi-Fi bandwidth: band=%s width=%s",
           wifi_band_policy_to_str_(policy), bandwidth_to_str_(bw));
}

}  // namespace

esp_err_t WiFiLifecycleManager::apply_csi_wifi_policy(WifiBandPolicy band_policy) {
  if (!wifi_band_policy_is_supported(band_policy)) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Wi-Fi band policy is not supported by this target: %s",
             wifi_band_policy_to_str_(band_policy));
    return ESP_ERR_NOT_SUPPORTED;
  }
#if ESPECTRE_WIFI_DUAL_BAND
  const esp_err_t band_err = set_wifi_band_mode_for_csi_(band_policy);
  if (band_err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to apply Wi-Fi band policy %s: %s",
             wifi_band_policy_to_str_(band_policy), esp_err_to_name(band_err));
    return band_err;
  }
#endif

  // Configure WiFi protocol mode (MUST be done before CSI configuration)
  // This initializes internal WiFi structures required for CSI.
  // Keep HE disabled while permitting VHT on the 5 GHz C5 path.
  const WiFiProtocolPolicyResult protocol_result = set_wifi_protocol_for_csi_(band_policy);
  esp_err_t ret = protocol_result.err;
  if (ret != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to set Wi-Fi protocol: %s", esp_err_to_name(ret));
    return ret;
  }
  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG, "Wi-Fi CSI protocol policy: path=%s target=%s",
           protocol_policy_path_to_str_(protocol_result.path), wifi_csi_policy_target_(band_policy));
  // HT20 bandwidth for 64 subcarriers
  ret = set_wifi_bandwidth_for_csi_(band_policy);
  if (ret != ESP_OK) {
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Failed to set bandwidth: %s", esp_err_to_name(ret));
    // Non-fatal: continue anyway
  }

  return ESP_OK;
}

esp_err_t WiFiLifecycleManager::apply_started_csi_policy(WifiBandPolicy band_policy) {
#ifdef ESPECTRE_HAVE_ESP_COEXIST
  const esp_err_t coex_err = esp_coex_preference_set(ESP_COEX_PREFER_WIFI);
  if (coex_err != ESP_OK) {
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Failed to bias Wi-Fi/BT coexistence toward Wi-Fi: %s",
             esp_err_to_name(coex_err));
  }
#endif

  const esp_err_t policy_err = apply_csi_wifi_policy(band_policy);
  if (policy_err != ESP_OK) {
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Failed to apply started Wi-Fi CSI policy: %s",
             esp_err_to_name(policy_err));
    return policy_err;
  }
  log_csi_runtime_state(WIFI_LIFECYCLE_TAG, band_policy);
  return ESP_OK;
}

esp_err_t WiFiLifecycleManager::reinitialize_stopped_station_driver(wifi_storage_t storage) {
  esp_err_t err = esp_wifi_deinit();
  if (err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to deinitialize Wi-Fi driver: %s",
                  esp_err_to_name(err));
    return err;
  }

#ifdef ESP_PLATFORM
  // esp_wifi_deinit() powers down the shared Wi-Fi PHY domain. Give the radio
  // a real off interval so the CSI measurement block cannot retain its final
  // sample when the driver is initialized again in the same application.
  vTaskDelay(pdMS_TO_TICKS(WIFI_DRIVER_POWER_CYCLE_SETTLE_MS));
#endif

  wifi_init_config_t wifi_config = WIFI_INIT_CONFIG_DEFAULT();
  err = esp_wifi_init(&wifi_config);
  if (err == ESP_OK) err = esp_wifi_set_promiscuous(false);
  if (err == ESP_OK) err = esp_wifi_set_storage(storage);
  if (err == ESP_OK) err = esp_wifi_set_mode(WIFI_MODE_STA);
  if (err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to rebuild Wi-Fi station driver: %s",
                  esp_err_to_name(err));
    return err;
  }

  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG,
                "Wi-Fi station driver rebuilt with promiscuous mode disabled");
  wifi_driver_generation.fetch_add(1U, std::memory_order_release);
  return ESP_OK;
}

// STA_START fired before the handlers were registered, so the policy was never
// attempted and the station is already associated. Changing protocol or
// bandwidth on an associated station can drop the association without
// reconnecting it, so when a setting changes, restart the station and wait for
// its fresh GOT_IP. A failed getter is indistinguishable from a setting that
// changed. The forced transition guarantees that DISCONNECTED or GOT_IP
// advances the deferred state instead of an event the setters need not emit.
// This manager broke the association, so it also retries the reconnect until
// GOT_IP; see process_pending_events().
esp_err_t WiFiLifecycleManager::apply_missed_started_policy_(bool &station_restarted) {
  station_restarted = false;
  // Arduino and late SDK users can join before ESPectre owns the station.
  // New capabilities only take effect on a fresh association. Check them
  // before making any other radio changes that could drop the link.
  const bool radio_restart_required = !wifi_csi_policy_is_active_(band_policy_);
#if ESPECTRE_WIFI_DUAL_BAND
  const bool vht_restart = update_vht_mu_policy_(vht_renegotiation_pending_);
#else
  constexpr bool vht_restart = false;
#endif
  const esp_err_t late_err = apply_started_csi_policy(band_policy_);
  started_policy_attempted_.store(true, std::memory_order_relaxed);
  started_policy_err_.store(late_err, std::memory_order_relaxed);
  started_policy_applied_.store(late_err == ESP_OK, std::memory_order_relaxed);
  if (late_err != ESP_OK) return late_err;
  started_policy_driver_generation_.store(
      wifi_driver_generation.load(std::memory_order_acquire), std::memory_order_relaxed);
  if (!radio_restart_required && !vht_restart) return ESP_OK;
  const esp_err_t restart_err = restart_for_late_policy_();
  // For an optional VHT change, a successful disconnect followed by a
  // scheduled retry also leaves us waiting for a fresh association.
  station_restarted = restart_err == ESP_OK || (!radio_restart_required && late_policy_reconnect_due_us_ != 0U);
  return restart_err;
}

esp_err_t WiFiLifecycleManager::restart_for_late_policy_() {
  const esp_err_t disconnect_err = esp_wifi_disconnect();
  if (disconnect_err != ESP_OK && disconnect_err != ESP_ERR_WIFI_NOT_CONNECT) {
    return disconnect_err;
  }
  if (vht_renegotiation_pending_) {
    vht_restart_generation_ = station_generation_.load();
    can_reuse_ip_ = false;
    retained_ip_pending_ = false;
  }
  vht_renegotiation_pending_ = false;
  late_policy_reconnect_armed_ = true;
  late_policy_reconnect_delay_us_ = LATE_POLICY_RECONNECT_INITIAL_DELAY_US;
  late_policy_reconnect_due_us_ = 0U;
  const esp_err_t connect_err = esp_wifi_connect();
  if (connect_err != ESP_OK) {
    // A rejected request may never produce an AP refusal. Report the error
    // and retry from loop() if the manager is still registered.
    late_policy_leave_pending_ = disconnect_err == ESP_OK;
    schedule_late_policy_reconnect_();
    return connect_err;
  }
  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG,
                "Waiting for fresh GOT_IP after restarting the station for the late Wi-Fi CSI policy");
  return ESP_OK;
}

void WiFiLifecycleManager::schedule_late_policy_reconnect_() {
  late_policy_reconnect_due_us_ =
      static_cast<uint64_t>(esp_timer_get_time()) + late_policy_reconnect_delay_us_;
}

void WiFiLifecycleManager::disarm_late_policy_reconnect_() {
  vht_restart_generation_.reset();
  late_policy_reconnect_armed_ = false;
  late_policy_leave_pending_ = false;
  late_policy_reconnect_delay_us_ = 0U;
  late_policy_reconnect_due_us_ = 0U;
}

// Configure WiFi for optimal CSI capture
esp_err_t WiFiLifecycleManager::init() {
  if (ready_) {
    return ESP_OK;
  }

  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG, "Initializing Wi-Fi CSI lifecycle");

  // A policy that was attempted and failed is a real radio failure, not an
  // ordering accident, so it propagates instead of being retried.
  const esp_err_t policy_err = started_policy_err_.load(std::memory_order_relaxed);
  if (policy_err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Wi-Fi CSI policy was not applied at STA start: %s",
             esp_err_to_name(policy_err));
    return policy_err;
  }

  // Reassert the runtime power-save policy only after the station is up.
  // This matches the older CSI lifecycle that behaved correctly on ESP32 and
  // avoids toggling the PS mode during the early STA bootstrap.
  const esp_err_t ps_err = esp_wifi_set_ps(WIFI_PS_NONE);
  if (ps_err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to disable Wi-Fi power save: %s",
             esp_err_to_name(ps_err));
    return ps_err;
  }

  // A late registration may miss association. Otherwise preserve that
  // event's result, including errors, until the next connection attempt.
  if (!station_tx_rate_attempted_) {
    station_tx_rate_err_ = apply_station_tx_rate();
    station_tx_rate_attempted_ = true;
  }
  if (station_tx_rate_err_ != ESP_OK) return station_tx_rate_err_;

  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG, "Wi-Fi CSI lifecycle ready");
  log_csi_runtime_state(WIFI_LIFECYCLE_TAG, band_policy_);
  ready_ = true;

  return ESP_OK;
}

void WiFiLifecycleManager::set_raw_link_callback(std::function<void(bool)> callback) {
  raw_link_callback_ = std::move(callback);
}

esp_err_t WiFiLifecycleManager::register_handlers(wifi_connected_callback_t connected_cb,
                                                  wifi_disconnected_callback_t disconnected_cb,
                                                  WifiBandPolicy band_policy) {
  if (!wifi_band_policy_is_supported(band_policy)) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Wi-Fi band policy is not supported by this target: %s",
             wifi_band_policy_to_str_(band_policy));
    return ESP_ERR_NOT_SUPPORTED;
  }
  connected_callback_ = connected_cb;
  disconnected_callback_ = disconnected_cb;
  band_policy_ = band_policy;
  station_tx_rate_attempted_ = false;
  station_tx_rate_err_ = ESP_OK;
  disarm_late_policy_reconnect_();

  started_policy_err_.store(ESP_ERR_INVALID_STATE, std::memory_order_relaxed);
  started_policy_applied_.store(false, std::memory_order_relaxed);
  started_policy_attempted_.store(false, std::memory_order_relaxed);
  esp_err_t err = esp_event_handler_instance_register(
      WIFI_EVENT,
      WIFI_EVENT_STA_START,
      &WiFiLifecycleManager::wifi_event_handler_,
      this,
      &started_instance_
  );
  if (err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to register started handler: %s", esp_err_to_name(err));
    return err;
  }

  // Register WiFi connected event (IP_EVENT_STA_GOT_IP)
  err = esp_event_handler_instance_register(
      IP_EVENT,
      IP_EVENT_STA_GOT_IP,
      &WiFiLifecycleManager::ip_event_handler_,
      this,
      &connected_instance_
  );
  
  if (err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to register connected handler: %s", esp_err_to_name(err));
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_START, started_instance_);
    started_instance_ = nullptr;
    return err;
  }
  
  // Register WiFi disconnected event
  err = esp_event_handler_instance_register(
      WIFI_EVENT,
      WIFI_EVENT_STA_DISCONNECTED,
      &WiFiLifecycleManager::wifi_event_handler_,
      this,
      &disconnected_instance_
  );
  
  if (err != ESP_OK) {
    ESPECTRE_LOGE(WIFI_LIFECYCLE_TAG, "Failed to register disconnected handler: %s", esp_err_to_name(err));
    // Cleanup connected handler
    if (connected_instance_) {
      esp_event_handler_instance_unregister(IP_EVENT, IP_EVENT_STA_GOT_IP, connected_instance_);
      connected_instance_ = nullptr;
    }
    if (started_instance_) {
      esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_START, started_instance_);
      started_instance_ = nullptr;
    }
    return err;
  }

  err = esp_event_handler_instance_register(
      WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, &WiFiLifecycleManager::wifi_event_handler_,
      this, &associated_instance_);
  if (err == ESP_OK) {
    err = esp_event_handler_instance_register(
        WIFI_EVENT, WIFI_EVENT_STA_STOP, &WiFiLifecycleManager::wifi_event_handler_,
        this, &stopped_instance_);
  }
  if (err != ESP_OK) {
    unregister_handlers();
    return err;
  }

#if ESPECTRE_WIFI_DUAL_BAND
  // The stop handler is the last registration. Its lifetime also scopes
  // the connection hook when several users share this station.
  station_policy::users.fetch_add(1U, std::memory_order_relaxed);
#endif

  // Registration may happen after the product has already joined Wi-Fi. In
  // that case GOT_IP is historical and no event will wake the runtime. Apply
  // a missed STA-start policy before restoring that state: changing protocol
  // or bandwidth can asynchronously reconnect the station, and the cached IP
  // and AP record remain readable during that transition. When a setting did
  // change, wait for the next real GOT_IP instead of starting CSI from stale
  // association data.
  esp_netif_t *station = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
  esp_netif_ip_info_t current_ip{};
  wifi_ap_record_t current_ap{};
  const bool has_current_station =
      station != nullptr && esp_netif_get_ip_info(station, &current_ip) == ESP_OK &&
      current_ip.ip.addr != 0U && esp_wifi_sta_get_ap_info(&current_ap) == ESP_OK;
  if (!has_current_station) vht_renegotiation_pending_ = false;
  bool restore_current_station = has_current_station;
  if (has_current_station && !started_policy_attempted_.load(std::memory_order_relaxed)) {
    bool station_restarted = false;
    const esp_err_t late_err = apply_missed_started_policy_(station_restarted);
    if (late_err != ESP_OK && !station_restarted) {
      unregister_handlers();
      return late_err;
    }
    if (late_err != ESP_OK) {
      ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Retrying the VHT station reconnect from loop(): %s",
                    esp_err_to_name(late_err));
    }
    restore_current_station = !station_restarted;
  }
  // Re-read the station from the loop, after any intervening transitions.
  // A roam can keep IPv4 and never deliver another GOT_IP.
  can_reuse_ip_ = restore_current_station;
  retained_ip_pending_ = restore_current_station;
  
  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG, "Wi-Fi event handlers registered");
  return ESP_OK;
}

void WiFiLifecycleManager::unregister_handlers() {
  cancel_csi_receive_path_refresh();
  if (associated_instance_) {
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_CONNECTED, associated_instance_);
    associated_instance_ = nullptr;
  }
  if (started_instance_) {
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_START, started_instance_);
    started_instance_ = nullptr;
  }
  if (connected_instance_) {
    esp_event_handler_instance_unregister(IP_EVENT, IP_EVENT_STA_GOT_IP, connected_instance_);
    connected_instance_ = nullptr;
  }

  if (stopped_instance_) {
#if ESPECTRE_WIFI_DUAL_BAND
    station_policy::users.fetch_sub(1U, std::memory_order_relaxed);
#endif
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_STOP, stopped_instance_);
    stopped_instance_ = nullptr;
  }
  if (disconnected_instance_) {
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, disconnected_instance_);
    disconnected_instance_ = nullptr;
  }

  pending_events_.clear();
  station_associated_ = false;
  dropped_events_.store(0U, std::memory_order_relaxed);
  processed_generation_ = station_generation_.load();
  raw_link_callback_ = {};
  disarm_late_policy_reconnect_();
  station_tx_rate_attempted_ = false;
  station_tx_rate_err_ = ESP_OK;
  csi_rx_refresh_callback_ = {};
  started_policy_err_.store(ESP_ERR_INVALID_STATE, std::memory_order_relaxed);
  started_policy_applied_.store(false, std::memory_order_relaxed);
  started_policy_attempted_.store(false, std::memory_order_relaxed);
  started_policy_driver_generation_.store(
      wifi_driver_generation.load(std::memory_order_acquire), std::memory_order_relaxed);
  ready_ = false;
  can_reuse_ip_ = false;
  retained_ip_pending_ = false;
  active_ip_info_ = {};
  ESPECTRE_LOGI(WIFI_LIFECYCLE_TAG, "Wi-Fi event handlers unregistered");
}

void WiFiLifecycleManager::post_event_(const PendingWifiEvent &event) {
  if (!pending_events_.post_overwrite_oldest(event)) {
    dropped_events_.fetch_add(1U, std::memory_order_relaxed);
  }
}

esp_err_t WiFiLifecycleManager::process_pending_events() {
  // Give other event consumers one loop turn to retrieve their scan snapshot.
  // Retain the SDK reservation through cleanup of SDK-managed results.
  if (csi_rx_refresh_cleanup_pending_) release_csi_receive_path_refresh_();
  const uint32_t dropped = dropped_events_.exchange(0U, std::memory_order_relaxed);
  if (dropped != 0U) {
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Wi-Fi event queue overflowed, discarded %u oldest events",
                  static_cast<unsigned>(dropped));
  }
  bool restarted_in_batch = false;
  PendingWifiEvent event;
  while (pending_events_.take(event)) {
    if (event.type == PendingWifiEventType::CSI_RX_REFRESHED) {
      if (event.generation !=
          csi_rx_refresh_generation_.load(std::memory_order_acquire)) {
        continue;
      }
      csi_rx_refresh_cleanup_pending_ = true;
      csi_rx_refresh_deadline_us_ = 0U;
      wifi_csi_rx_refresh_callback_t callback = std::move(csi_rx_refresh_callback_);
      csi_rx_refresh_callback_ = {};
      if (callback) {
        callback(event.result);
      }
      continue;
    }
    // A VHT restart can precede the first loop turn. Neither an old GOT_IP
    // nor the restart's own disconnect proves that the station has rejoined.
    if (event.type == PendingWifiEventType::CONNECTED && vht_restart_generation_) {
      // Compare in event order, including across generation wrap. A later
      // roam can retain this IP without sending another GOT_IP.
      const uint32_t elapsed = event.generation - *vht_restart_generation_;
      if (!event.associated || elapsed == 0U || elapsed > UINT32_MAX / 2U) continue;
    }
    // IP events already queued when we restart still belong to the old
    // association. A failed connect also leaves them queued across loop turns.
    if (event.generation != processed_generation_) {
      restarted_in_batch = false;
      vht_renegotiation_pending_ = false;
      // A surviving IP event carries the station transition even if the
      // queue discarded it. Losing duplicate IP events must not stop capture.
      if (event.type == PendingWifiEventType::CONNECTED) {
        station_tx_rate_attempted_ = false;
        can_reuse_ip_ = false;
        if (ready_) {
          ready_ = false;
          if (disconnected_callback_) disconnected_callback_();
        }
      }
    } else if (event.type == PendingWifiEventType::CONNECTED &&
               (restarted_in_batch || late_policy_reconnect_due_us_ != 0U)) {
      continue;
    }
    processed_generation_ = event.generation;
    const bool stopped = event.type == PendingWifiEventType::STOPPED;
    if (event.type == PendingWifiEventType::DISCONNECTED || stopped) {
      // STA_STOP may arrive alone or after DISCONNECTED for the same link.
      const bool notify = !stopped || ready_;
      // Only our own leave can preserve a pending retry. A later leave or a
      // driver stop is the product disconnecting on purpose.
      if (stopped || (event.reason == WIFI_REASON_ASSOC_LEAVE && !late_policy_leave_pending_)) {
        late_policy_reconnect_due_us_ = 0U;
      } else if (late_policy_reconnect_armed_ && event.reason != WIFI_REASON_ASSOC_LEAVE) {
        schedule_late_policy_reconnect_();
      }
      late_policy_leave_pending_ = false;
      can_reuse_ip_ = event.roaming && can_reuse_ip_;
      retained_ip_pending_ = false;
      station_tx_rate_attempted_ = false;
      station_tx_rate_err_ = ESP_OK;
      ready_ = false;
      active_ip_info_ = {};
      if (notify && disconnected_callback_) {
        disconnected_callback_();
      }
      continue;
    }

    if (event.type == PendingWifiEventType::ASSOCIATED) {
      late_policy_leave_pending_ = false;
      late_policy_reconnect_due_us_ = 0U;
      if (ready_ && disconnected_callback_) {
        disconnected_callback_();
      }
      ready_ = false;
      active_ip_info_ = {};
      // Configure the new AP before waiting for IPv4. A rate retained from
      // the previous AP must not prevent DHCP on an 802.11b-only network.
      station_tx_rate_err_ = apply_station_tx_rate();
      station_tx_rate_attempted_ = true;
      retained_ip_pending_ = can_reuse_ip_ && station_tx_rate_err_ == ESP_OK;
      if (station_tx_rate_err_ != ESP_OK) return station_tx_rate_err_;
      // Initial association and ordinary reconnects must wait for GOT_IP.
      // Roaming can retain the IP stack and omit that event altogether.
      continue;
    }

    const esp_err_t err = handle_connected_(event.ip_info);
    if (err != ESP_OK) return err;
    restarted_in_batch = late_policy_reconnect_armed_;
  }
  // Late registration and reassociation can both miss GOT_IP. A subsequent
  // disconnect cancels the retry, even if its handler is still posting it.
  if (retained_ip_pending_ && processed_generation_ == station_generation_.load()) {
    esp_netif_t *station = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
    esp_netif_ip_info_t ip_info{};
    wifi_ap_record_t ap{};
    if (station != nullptr && esp_netif_get_ip_info(station, &ip_info) == ESP_OK &&
        ip_info.ip.addr != 0U && esp_wifi_sta_get_ap_info(&ap) == ESP_OK) {
      const esp_err_t err = handle_connected_(ip_info);
      if (err != ESP_OK) return err;
    }
  }
  if (late_policy_reconnect_due_us_ != 0U &&
      static_cast<uint64_t>(esp_timer_get_time()) >= late_policy_reconnect_due_us_) {
    late_policy_leave_pending_ = false;
    late_policy_reconnect_due_us_ = 0U;
    late_policy_reconnect_delay_us_ =
        std::min(late_policy_reconnect_delay_us_ * 2U, LATE_POLICY_RECONNECT_MAX_DELAY_US);
    const esp_err_t connect_err = esp_wifi_connect();
    if (connect_err != ESP_OK) schedule_late_policy_reconnect_();
    if (connect_err == ESP_ERR_WIFI_CONN) {
      // ESP-IDF documents this code as a broken station control block, but
      // in practice also returns it while a connection is in progress, which
      // here means the product is already reconnecting.
      ESPECTRE_LOGD(WIFI_LIFECYCLE_TAG,
                    "Late Wi-Fi CSI policy reconnect skipped: station is busy (%s)",
                    esp_err_to_name(connect_err));
    } else if (connect_err != ESP_OK) {
      ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Failed to retry the late Wi-Fi CSI policy reconnect: %s",
                    esp_err_to_name(connect_err));
    }
  }
  if (csi_rx_refresh_deadline_us_ != 0U && static_cast<uint64_t>(esp_timer_get_time()) >= csi_rx_refresh_deadline_us_) {
    wifi_csi_rx_refresh_callback_t callback = std::move(csi_rx_refresh_callback_);
    cancel_csi_receive_path_refresh();
    if (callback) callback(ESP_ERR_TIMEOUT);
  }
  return ESP_OK;
}

esp_err_t WiFiLifecycleManager::handle_connected_(const esp_netif_ip_info_t &ip_info) {
  // Retry only while waiting for the address and AP. Once both are available,
  // a failed policy or init must not report the same fault on every loop.
  retained_ip_pending_ = false;
  const bool duplicate = ready_ &&
      active_ip_info_.ip.addr == ip_info.ip.addr &&
      active_ip_info_.netmask.addr == ip_info.netmask.addr &&
      active_ip_info_.gw.addr == ip_info.gw.addr;
  if (duplicate) return ESP_OK;

  ESPECTRE_LOGD(WIFI_LIFECYCLE_TAG, "Wi-Fi connected event received");
  if (!started_policy_attempted_.load(std::memory_order_relaxed)) {
    // The product started the station before registration and it joined
    // afterwards, as an Arduino sketch does when it calls WiFi.begin() first.
    ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "STA start was not observed; applying Wi-Fi CSI policy late");
    bool station_restarted = false;
    const esp_err_t late_err = apply_missed_started_policy_(station_restarted);
    if (late_err != ESP_OK) return late_err;
    if (station_restarted) return ESP_OK;
#if ESPECTRE_WIFI_DUAL_BAND
  } else if (!late_policy_reconnect_armed_ &&
             started_policy_err_.load(std::memory_order_relaxed) == ESP_OK &&
             update_vht_mu_policy_(vht_renegotiation_pending_)) {
    // At most one restart per association, even if a driver ignores a bit.
    return restart_for_late_policy_();
#endif
  }
  const esp_err_t err = init();
  if (err != ESP_OK) return err;
  disarm_late_policy_reconnect_();
  active_ip_info_ = ip_info;
  can_reuse_ip_ = true;
  if (raw_link_callback_) {
    // Only the owner can start a worker. Grant before checking the generation
    // so a simultaneous invalidation cannot be cleared by a stale GOT_IP.
    raw_link_callback_(true);
    if (processed_generation_ != station_generation_.load()) raw_link_callback_(false);
  }
  if (connected_callback_) connected_callback_(ip_info);
  return ESP_OK;
}

bool WiFiLifecycleManager::csi_receive_path_refresh_active() {
  return csi_refresh_owner.load(std::memory_order_acquire) != nullptr;
}

esp_err_t WiFiLifecycleManager::refresh_csi_receive_path(
    wifi_csi_rx_refresh_callback_t callback, bool manage_scan_results) {
  if (!callback) return ESP_ERR_INVALID_ARG;
  if (scan_done_instance_ != nullptr || csi_rx_refresh_callback_) return ESP_ERR_INVALID_STATE;

  wifi_ap_record_t access_point{};
  const esp_err_t access_point_err = esp_wifi_sta_get_ap_info(&access_point);
  if (access_point_err != ESP_OK) return access_point_err;
  if (access_point.primary == 0U) return ESP_ERR_INVALID_STATE;
  // Recover on the associated channel. A full scan can keep the station away
  // from multicast traffic for longer than an entire discovery attempt.
  wifi_scan_config_t refresh_scan{};
  refresh_scan.channel = access_point.primary;

  WiFiLifecycleManager *expected = nullptr;
  if (!csi_refresh_owner.compare_exchange_strong(expected, this, std::memory_order_acq_rel)) {
    return ESP_ERR_INVALID_STATE;
  }
  // ESP-IDF has no public scan-status getter. Reapplying the current parameters
  // preserves the frontend's policy and is rejected while scanning/connecting.
  wifi_scan_default_params_t scan_parameters{};
  esp_err_t err = esp_wifi_get_scan_parameters(&scan_parameters);
  if (err == ESP_OK) err = esp_wifi_set_scan_parameters(&scan_parameters);
  uint16_t pending_records = 0U;
  if (err == ESP_OK) err = esp_wifi_scan_get_ap_num(&pending_records);
  if (err == ESP_OK && pending_records != 0U) err = ESP_ERR_INVALID_STATE;
  if (err == ESP_OK) err = esp_wifi_set_promiscuous(false);
  if (err != ESP_OK) {
    csi_refresh_owner.store(nullptr, std::memory_order_release);
    return err;
  }

  csi_rx_refresh_generation_.fetch_add(1U, std::memory_order_acq_rel);
  err = esp_event_handler_instance_register(
      WIFI_EVENT, WIFI_EVENT_SCAN_DONE, &WiFiLifecycleManager::wifi_event_handler_, this,
      &scan_done_instance_);
  if (err != ESP_OK) {
    csi_refresh_owner.store(nullptr, std::memory_order_release);
    return err;
  }

  csi_rx_refresh_callback_ = std::move(callback);
  csi_rx_manage_scan_results_ = manage_scan_results;
  csi_rx_scan_results_owned_.store(false, std::memory_order_release);
  csi_rx_scan_running_.store(true, std::memory_order_release);
  csi_rx_refresh_deadline_us_ = static_cast<uint64_t>(esp_timer_get_time()) + CSI_RX_REFRESH_TIMEOUT_US;
  err = esp_wifi_scan_start(&refresh_scan, false);
  if (err != ESP_OK) {
    csi_rx_scan_running_.store(false, std::memory_order_release);
    cancel_csi_receive_path_refresh();
  }
  return err;
}

void WiFiLifecycleManager::release_csi_receive_path_refresh_() {
  if (scan_done_instance_) {
    esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_SCAN_DONE, scan_done_instance_);
    scan_done_instance_ = nullptr;
  }
  if (csi_rx_scan_running_.exchange(false, std::memory_order_acq_rel)) {
    const esp_err_t err = esp_wifi_scan_stop();
    if (err == ESP_OK) {
      csi_rx_scan_results_owned_.store(true, std::memory_order_release);
    } else {
      ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Could not stop CSI refresh scan: %s", esp_err_to_name(err));
    }
  }
  if (csi_rx_scan_results_owned_.exchange(false, std::memory_order_acq_rel) &&
      csi_rx_manage_scan_results_) {
    // Only a scanner reservation establishes ownership. An autonomous scan
    // can finish before its event is dispatched, so an idle driver alone
    // cannot authorize clearing an externally managed result list.
    wifi_scan_default_params_t parameters{};
    if (esp_wifi_get_scan_parameters(&parameters) == ESP_OK &&
        esp_wifi_set_scan_parameters(&parameters) == ESP_OK) {
      const esp_err_t err = esp_wifi_clear_ap_list();
      if (err != ESP_OK) {
        ESPECTRE_LOGW(WIFI_LIFECYCLE_TAG, "Could not release CSI scan results: %s", esp_err_to_name(err));
      }
    }
  }
  csi_rx_refresh_deadline_us_ = 0U;
  csi_rx_refresh_cleanup_pending_ = false;
  WiFiLifecycleManager *expected = this;
  csi_refresh_owner.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
}

void WiFiLifecycleManager::cancel_csi_receive_path_refresh() {
  csi_rx_refresh_generation_.fetch_add(1U, std::memory_order_acq_rel);
  csi_rx_refresh_callback_ = {};
  release_csi_receive_path_refresh_();
}

void WiFiLifecycleManager::log_csi_runtime_state(const char *tag, WifiBandPolicy band_policy) {
  const char *log_tag = tag != nullptr ? tag : WIFI_LIFECYCLE_TAG;
  bool promiscuous = false;
  esp_wifi_get_promiscuous(&promiscuous);
  ESPECTRE_LOGD(log_tag, "Wi-Fi promiscuous mode: %s", promiscuous ? "ENABLED" : "DISABLED");

  wifi_ps_type_t ps_type;
  esp_err_t ps_err = esp_wifi_get_ps(&ps_type);
  if (ps_err == ESP_OK) {
    const char* ps_str = (ps_type == WIFI_PS_NONE) ? "NONE" :
                         (ps_type == WIFI_PS_MIN_MODEM) ? "MIN_MODEM" : "MAX_MODEM";
    ESPECTRE_LOGD(log_tag, "Wi-Fi power save: %s", ps_str);
  } else {
    ESPECTRE_LOGW(log_tag, "Wi-Fi power save: unavailable (%s)", esp_err_to_name(ps_err));
  }

  log_wifi_protocol_state_(log_tag, band_policy);
  log_wifi_bandwidth_state_(log_tag, band_policy);

  // The associated band is the one operational fact the per-band settings do
  // not reveal, and it decides which of them is actually in force.
  uint8_t primary_channel = 0U;
  wifi_second_chan_t second_channel = WIFI_SECOND_CHAN_NONE;
  if (esp_wifi_get_channel(&primary_channel, &second_channel) == ESP_OK && primary_channel != 0U) {
    ESPECTRE_LOGD(log_tag, "Wi-Fi channel: %u (%s)", static_cast<unsigned>(primary_channel),
             primary_channel > WIFI_CHANNEL_2G_MAX ? "5 GHz" : "2.4 GHz");
  }
}

// The event handlers run on the default event loop task (sys_evt), so they
// must remain short and non-blocking. STA start applies the radio policy before
// association; IP and disconnect events are drained from the runtime loop.
void WiFiLifecycleManager::ip_event_handler_(void* arg, esp_event_base_t event_base,
                                             int32_t event_id, void* event_data) {
  (void)event_base;
  WiFiLifecycleManager* manager = static_cast<WiFiLifecycleManager*>(arg);

  if (manager != nullptr && event_id == IP_EVENT_STA_GOT_IP && event_data != nullptr) {
    const auto *event = static_cast<const ip_event_got_ip_t *>(event_data);
    PendingWifiEvent pending{PendingWifiEventType::CONNECTED, event->ip_info, ESP_OK,
                             manager->station_generation_.load()};
    // The association event itself may be evicted if the queue fills.
    pending.associated = manager->station_associated_;
    manager->post_event_(pending);
  }
}

void WiFiLifecycleManager::wifi_event_handler_(void* arg, esp_event_base_t event_base,
                                               int32_t event_id, void* event_data) {

  (void)event_base;
  (void)event_data;

  WiFiLifecycleManager* manager = static_cast<WiFiLifecycleManager*>(arg);

  if (manager == nullptr) {
    return;
  }
  if (event_id == WIFI_EVENT_STA_START) {
    const uint32_t current_driver_generation =
        wifi_driver_generation.load(std::memory_order_acquire);
    if (!manager->started_policy_applied_.load(std::memory_order_relaxed) ||
        manager->started_policy_driver_generation_.load(std::memory_order_relaxed) !=
            current_driver_generation) {
      const esp_err_t err = apply_started_csi_policy(manager->band_policy_);
      manager->started_policy_attempted_.store(true, std::memory_order_relaxed);
      manager->started_policy_err_.store(err, std::memory_order_relaxed);
      if (err == ESP_OK) {
        manager->started_policy_applied_.store(true, std::memory_order_relaxed);
        manager->started_policy_driver_generation_.store(
            current_driver_generation, std::memory_order_relaxed);
      }
    }
  } else if (event_id == WIFI_EVENT_STA_CONNECTED || event_id == WIFI_EVENT_STA_DISCONNECTED ||
             event_id == WIFI_EVENT_STA_STOP) {
    // The owner loop can be inside esp_wifi_stop(). A new association also
    // invalidates a raw frame built for the previous AP, even with no IP change.
    PendingWifiEvent pending{PendingWifiEventType::DISCONNECTED, {}};
    pending.generation = manager->station_generation_.fetch_add(1U) + 1U;
    if (manager->raw_link_callback_) manager->raw_link_callback_(false);
    manager->station_associated_ = event_id == WIFI_EVENT_STA_CONNECTED;
    if (manager->station_associated_) {
      pending.type = PendingWifiEventType::ASSOCIATED;
    } else if (event_id == WIFI_EVENT_STA_STOP) {
      pending.type = PendingWifiEventType::STOPPED;
    } else if (event_data != nullptr) {
      pending.reason = static_cast<const wifi_event_sta_disconnected_t *>(event_data)->reason;
      pending.roaming = pending.reason == WIFI_REASON_ROAMING;
    }
    manager->post_event_(pending);
  } else if (event_id == WIFI_EVENT_SCAN_DONE) {
    if (!manager->csi_rx_scan_running_.exchange(false, std::memory_order_acq_rel)) {
      manager->csi_rx_scan_results_owned_.store(false, std::memory_order_release);
      return;
    }
    const auto *event = static_cast<const wifi_event_sta_scan_done_t *>(event_data);
    const esp_err_t result = event != nullptr && event->status == 0U ? ESP_OK : ESP_FAIL;
    // Failed scans can retain partial results too. Only the configured result
    // owner may release them.
    manager->csi_rx_scan_results_owned_.store(true, std::memory_order_release);
    manager->post_event_({PendingWifiEventType::CSI_RX_REFRESHED, {}, result,
                          manager->csi_rx_refresh_generation_.load(std::memory_order_acquire)});
  }
}

}  // namespace espectre
