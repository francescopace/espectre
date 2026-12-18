/*
 * ESPectre - Matter Wi-Fi station startup
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "espectre_services_sdk.h"
#include <cstdint>
#include <optional>
#include <esp_event.h>
#include <esp_netif.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>

namespace espectre {

// Only a new commissioning starts the grace period. Retire it once elapsed
// so late Wi-Fi retries cannot reactivate it when the tick counter wraps.
inline bool matter_commissioning_grace_active(std::optional<TickType_t> &commissioned_at, TickType_t now) {
  if (!commissioned_at) return false;
  if (now - *commissioned_at < pdMS_TO_TICKS(10000)) return true;
  commissioned_at.reset();
  return false;
}

// GOT_IP can predate our listener, and LOST_IP can lag a reassociation.
// A down netif may still report its previous address.
inline uint32_t read_matter_station_ipv4() {
  esp_netif_t *station = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
  if (station == nullptr || !esp_netif_is_netif_up(station)) return 0U;
  esp_netif_ip_info_t info{};
  if (esp_netif_get_ip_info(station, &info) != ESP_OK || info.ip.addr == 0U) return 0U;
  wifi_ap_record_t ap{};
  return esp_wifi_sta_get_ap_info(&ap) == ESP_OK ? info.ip.addr : 0U;
}

// Run once on the startup task after initializing the driver. CHIP schedules
// its own connection at startup and again on STA_START. Consume that event
// before CHIP registers its handler, leaving association entirely to Matter.
inline esp_err_t prestart_configured_matter_station(WifiBandPolicy band_policy) {
  wifi_config_t config{};
  esp_err_t err = esp_wifi_get_config(WIFI_IF_STA, &config);
  if (err != ESP_OK) return err;
  if (config.sta.ssid[0] == 0) return ESP_OK;  // Keep the first BLE commissioning path.

  SemaphoreHandle_t started = xSemaphoreCreateBinary();
  if (started == nullptr) return ESP_ERR_NO_MEM;
  esp_event_handler_instance_t handler = nullptr;
  err = esp_event_handler_instance_register(
      WIFI_EVENT, WIFI_EVENT_STA_START,
      [](void *arg, esp_event_base_t, int32_t, void *) {
        (void) xSemaphoreGive(static_cast<SemaphoreHandle_t>(arg));
      },
      started, &handler);
  if (err == ESP_OK) {
    err = esp_wifi_start();
    if (err == ESP_OK && xSemaphoreTake(started, pdMS_TO_TICKS(2000)) != pdTRUE) {
      err = ESP_ERR_TIMEOUT;
    }
    const esp_err_t removed =
        esp_event_handler_instance_unregister(WIFI_EVENT, WIFI_EVENT_STA_START, handler);
    // Keep the semaphore valid if the callback is still registered.
    if (removed != ESP_OK) return removed;
  }
  vSemaphoreDelete(started);
  if (err != ESP_OK) return err;
  return WiFiLifecycleManager::apply_started_csi_policy(band_policy);
}

}  // namespace espectre
