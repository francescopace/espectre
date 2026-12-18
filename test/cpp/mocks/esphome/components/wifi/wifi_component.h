/*
 * ESPectre - Mock ESPHome Wi-Fi Station and Roaming Control
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <algorithm>
#include <array>
#include <string>

#include "esp_wifi.h"

namespace esphome::wifi {

using bssid_t = std::array<uint8_t, 6>;

class WiFiAP {
 public:
  void set_ssid(const std::string &ssid) { ssid_ = ssid; }
  const std::string &get_ssid() const { return ssid_; }
  void set_bssid(const bssid_t &bssid) { bssid_ = bssid; }
  void clear_bssid() { bssid_ = {}; }
  const bssid_t &get_bssid() const { return bssid_; }
  bool has_bssid() const { return bssid_ != bssid_t{}; }
  void set_channel(uint8_t channel) { channel_ = channel; }
  void clear_channel() { channel_ = 0; }
  uint8_t get_channel() const { return channel_; }

 private:
  std::string ssid_;
  bssid_t bssid_{};
  uint8_t channel_{0};
};

class WiFiComponent {
 public:
  void set_sta(const WiFiAP &station) {
    station_ = station;
    selected_sta_index_ = 0;
  }
  WiFiAP get_sta() const { return selected_sta_index_ == 0 ? station_ : WiFiAP{}; }
  void retry_connect() {
    wifi_config_t config{};
    const auto &ssid = station_.get_ssid();
    std::copy_n(ssid.begin(), std::min(ssid.size(), sizeof(config.sta.ssid)), config.sta.ssid);
    config.sta.bssid_set = station_.has_bssid();
    const auto &bssid = station_.get_bssid();
    std::copy(bssid.begin(), bssid.end(), config.sta.bssid);
    config.sta.channel = station_.get_channel();
    esp_wifi_set_config(WIFI_IF_STA, &config);
    esp_wifi_connect();
  }
  void simulate_scan_without_match() { selected_sta_index_ = -1; }

  void request_roaming_suppression() { ++suppression_count_; }
  void release_roaming_suppression() {
    if (suppression_count_ != 0U) --suppression_count_;
  }
  bool roaming_allowed() const { return suppression_count_ == 0U; }

 private:
  WiFiAP station_;
  int selected_sta_index_{-1};
  unsigned suppression_count_{0U};
};

inline WiFiComponent *global_wifi_component = nullptr;

}  // namespace esphome::wifi
