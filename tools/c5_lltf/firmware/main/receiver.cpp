// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
// Private C5 experiment. Native's V8 stream and detectors only accept 8-bit CSI.
#include <atomic>
#include <cstdio>
#include <cstring>

#include "core/csi_types.h"
#include "csi_frame_identity.h"
#include "csi_phy_filter.h"
#include "csi_platform_config.h"
#include "device_config_store.h"
#include "standalone_wifi_service.h"
#include "wifi_band_helpers.h"

#include "driver/usb_serial_jtag.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "hal/usb_serial_jtag_ll.h"
#include "nvs_flash.h"

namespace {
using namespace espectre;
constexpr uint8_t EXTERNAL = 1;

// Little-endian USB lab records. Keep the driver bytes, including any tail
// after the 26 complete 12-bit pairs. Never infer precision from byte count.
struct Hello {
  char magic[4] = {'L', 'L', 'F', '2'};
  uint8_t local[6]{};
  uint8_t channel{};
  uint8_t status{};
};
struct Request {
  uint8_t role;
  uint8_t bits;
  uint8_t sender[6];
};
struct __attribute__((packed)) Sample {
  char magic[4] = {'C', 'S', 'I', '1'};
  uint8_t role = EXTERNAL;
  uint8_t bits;
  uint8_t channel;
  uint8_t rate;
  int8_t rssi;
  int8_t noise;
  uint8_t length;
  uint8_t reserved{};
  uint32_t sequence;
  uint32_t wifi_rx_us;
  uint64_t uptime_us;
  uint32_t drops;
  int8_t payload[128]{};
};
static_assert(sizeof(Hello) == 12 && sizeof(Request) == 8 && sizeof(Sample) == 160);

StandaloneWifiService wifi;
StoredWifiConfig credentials;
bool configured = false;
char current_pin[18]{};
uint8_t current_channel{};
std::atomic<bool> active{false};
QueueHandle_t samples;

struct Trial {
  Request request{};
  uint8_t channel{};
  CsiFrameFilterConfig filter{};
  CsiAckCredit unused_credit;
  CsiRetransmissionFilter retries;
  uint32_t sequence{};
  uint32_t drops{};
  uint32_t last_rx{};
} trial;

void stop_on_disconnect(void *, esp_event_base_t, int32_t, void *) {
  active.store(false);
}

void on_csi(void *, wifi_csi_info_t *info) {
  if (!active.load() || !info || !info->buf || !info->hdr) return;
  const auto &rx = info->rx_ctrl;
  if (rx.rx_state || rx.rxend_state || !rx.rx_channel_estimate_info_vld ||
      info->first_word_invalid || rx.channel != trial.channel ||
      !(rx.channel > 14 ? csi_rx_is_vht20_sensing(rx) : csi_rx_is_ht20_sensing(rx)) ||
      rx.sig_len < 28 || info->hdr[0] != 0x48 ||
      std::memcmp(info->mac, trial.request.sender, 6) != 0) return;

  const uint64_t now = esp_timer_get_time();
  if (!csi_frame_matches_traffic(info, trial.filter, CsiCaptureProfile::LLTF20,
                                 static_cast<uint32_t>(now), trial.unused_credit, trial.retries)) return;
  const bool valid_length = trial.request.bits == 8
      ? info->len == LLTF20_CSI_LEN_SHORT
      : info->len == 104 || info->len == 106 || info->len == 108;
  if (!valid_length || (rx.timestamp && rx.timestamp == trial.last_rx)) return;
  trial.last_rx = rx.timestamp;

  Sample sample{};
  sample.bits = trial.request.bits;
  sample.channel = rx.channel;
  sample.rate = rx.rate;
  sample.rssi = rx.rssi;
  sample.noise = rx.noise_floor;
  sample.length = info->len;
  sample.sequence = trial.sequence++;
  sample.wifi_rx_us = rx.timestamp;
  sample.uptime_us = now;
  sample.drops = trial.drops;
  std::memcpy(sample.payload, info->buf, info->len);
  if (xQueueSend(samples, &sample, 0) != pdTRUE) ++trial.drops;
}

bool send_usb(const void *data, size_t size) {
  return usb_serial_jtag_write_bytes(data, size, pdMS_TO_TICKS(100)) == static_cast<int>(size);
}

bool read_usb(void *out, size_t size, int timeout_ms) {
  const int64_t deadline = esp_timer_get_time() + timeout_ms * 1000LL;
  auto *bytes = static_cast<uint8_t *>(out);
  while (size && esp_timer_get_time() < deadline) {
    if (configured) wifi.loop();
    const int count = usb_serial_jtag_read_bytes(bytes, size, pdMS_TO_TICKS(10));
    if (count < 0) return false;
    bytes += count;
    size -= count;
  }
  return !size;
}

// Follow the paired sender's access point in RAM. The Native credentials and
// persistent BSSID pin must survive a trial on the other band.
uint8_t associate(uint8_t requested, const uint8_t *ap, Hello &hello) {
  constexpr uint8_t zero[6]{};
  if (!requested || !wifi_channel_is_supported(requested) || (ap[0] & 1) ||
      !std::memcmp(ap, zero, sizeof(zero))) return 3;
  if (!credentials.has_saved_config) return 1;
  char pin[18];
  std::snprintf(pin, sizeof(pin), "%02x:%02x:%02x:%02x:%02x:%02x",
                ap[0], ap[1], ap[2], ap[3], ap[4], ap[5]);
  const bool changed = current_channel != requested || std::strcmp(current_pin, pin) != 0;
  std::memcpy(current_pin, pin, sizeof(pin));
  StandaloneWifiConfig station{};
  station.ssid = credentials.ssid.c_str();
  station.password = credentials.password.c_str();
  station.bssid = current_pin;
  station.channel = requested;
  station.band_policy = requested > 14 ? WifiBandPolicy::BAND_5G : WifiBandPolicy::BAND_2G;
  if (!configured) {
    if (wifi.setup(station) != ESP_OK) return 4;
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED,
                                               stop_on_disconnect, nullptr));
    ESP_ERROR_CHECK(wifi.start());
    configured = true;
  } else if (changed) {
    if (wifi.update_station_config(station) != ESP_OK) {
      current_channel = 0;
      return 4;
    }
  }
  current_channel = requested;
  const int64_t deadline = esp_timer_get_time() + 23000000;
  while (esp_timer_get_time() < deadline) {
    wifi.loop();
    StandaloneWifiInfo state{};
    wifi_ap_record_t associated{};
    if (wifi.get_info(&state) && state.connected &&
        esp_wifi_sta_get_ap_info(&associated) == ESP_OK &&
        !std::memcmp(associated.bssid, ap, 6)) {
      hello.channel = state.channel;
      if (esp_wifi_get_mac(WIFI_IF_STA, hello.local) != ESP_OK ||
          esp_wifi_set_ps(WIFI_PS_NONE) != ESP_OK) return 4;
      return 0;
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
  return 2;
}

void capture(const Hello &hello, const Request &request) {
  trial.request = request;
  trial.channel = hello.channel;
  trial.filter.traffic_mode = TrafficGeneratorMode::EXTERNAL_HOST;
  std::memcpy(trial.filter.local_mac_addr, hello.local, 6);
  trial.retries = {};
  trial.sequence = trial.drops = trial.last_rx = 0;
  xQueueReset(samples);

  // The unmodified Native peer sends padded HT20 or VHT20 Null Data. Ask for
  // its legacy training field even though the frame PHY is HT or VHT.
  auto config = build_csi_config(CsiCaptureProfile::LLTF20);
  config.acquire_csi_force_lltf = 1;
  config.acquire_csi_ht20 = hello.channel <= 14;
  config.acquire_csi_vht = hello.channel > 14;
  config.dump_ack_en = 0;
  config.lltf_bit_mode = request.bits == 8;
  if (esp_wifi_set_csi_config(&config) != ESP_OK ||
      esp_wifi_set_csi_rx_cb(on_csi, nullptr) != ESP_OK) {
    send_usb("E", 1);
    return;
  }
  wifi_ap_record_t ap{};
  active.store(true);
  if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK && ap.primary == hello.channel &&
      esp_wifi_set_csi(true) == ESP_OK && send_usb("K", 1)) {
    while (active.load()) {
      wifi.loop();
      uint8_t stop;
      if (usb_serial_jtag_read_bytes(&stop, 1, 0) > 0) break;
      Sample sample{};
      if (xQueueReceive(samples, &sample, pdMS_TO_TICKS(10)) == pdTRUE &&
          !send_usb(&sample, sizeof(sample))) break;
    }
  } else {
    send_usb("E", 1);
  }
  active.store(false);
  // Synchronously quiesce the driver before changing precision or queue state.
  ESP_ERROR_CHECK(esp_wifi_set_csi(false));
  ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(nullptr, nullptr));
}
}  // namespace

extern "C" void app_main() {
  usb_serial_jtag_driver_config_t usb = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  usb.tx_buffer_size = 4096;
  usb_serial_jtag_ll_disable_intr_mask(USB_SERIAL_JTAG_LL_INTR_MASK);
  ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&usb));
  samples = xQueueCreate(64, sizeof(Sample));
  ESP_ERROR_CHECK(samples ? ESP_OK : ESP_ERR_NO_MEM);

  // A missing or unreadable NVS should yield a diagnostic, never a factory reset.
  if (nvs_flash_init() == ESP_OK) (void) load_stored_wifi_config(&credentials);
  while (true) {
    uint8_t command[11];
    if (!read_usb(command, 1, 1000) || command[0] != 'L' ||
        !read_usb(command + 1, sizeof(command) - 1, 1000) || std::memcmp(command, "LLF2", 4)) continue;
    Hello hello;
    hello.status = associate(command[4], command + 5, hello);
    if (!send_usb(&hello, sizeof(hello)) || hello.status || hello.channel != command[4]) continue;
    Request request{};
    // A previous host may have quit between the greeting and the request.
    // Cancel with one byte so a new greeting never becomes part of a MAC.
    if (!read_usb(&request.role, 1, 15000) || request.role == 'X') continue;
    if (!read_usb(&request.bits, 1, 1000) || !read_usb(request.sender, 6, 1000)) continue;
    const uint8_t zero[6]{};
    if (request.role != EXTERNAL || (request.bits != 8 && request.bits != 12) ||
        (request.sender[0] & 1) || !std::memcmp(request.sender, zero, 6) ||
        !std::memcmp(request.sender, hello.local, 6)) {
      send_usb("E", 1);
      continue;
    }
    capture(hello, request);
  }
}
