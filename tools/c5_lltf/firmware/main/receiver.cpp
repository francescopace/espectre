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
#include "raw_csi_metadata.h"
#include "runtime/raw_csi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "traffic_generator_service.h"
#include "wifi_band_helpers.h"
#include "wifi_lifecycle.h"

#include "driver/usb_serial_jtag.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "hal/usb_serial_jtag_ll.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"

namespace {
using namespace espectre;
constexpr uint8_t EXTERNAL = 1;
constexpr uint8_t V9_PEER = 9;
constexpr uint8_t V9_PEER_AND_AP = 10;
constexpr uint8_t V9_AP = 11;
constexpr uint8_t V9_ACK = 12;
constexpr uint8_t V9_VHT20 = 13;
constexpr uint8_t V9_HT40 = 14;
constexpr uint8_t V9_HE20 = 15;

bool data_profile(uint8_t role) {
  return role >= V9_VHT20 && role <= V9_HE20;
}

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
  uint16_t length;  // High byte stays zero in the original 160-byte CSI1 record.
  uint32_t sequence;
  uint32_t wifi_rx_us;
  uint64_t uptime_us;
  uint32_t drops;
  int8_t payload[RAW_CSI_MAX_PAYLOAD_BYTES]{};
};
constexpr size_t LEGACY_SAMPLE_BYTES = 160;
static_assert(sizeof(Hello) == 12 && sizeof(Request) == 8);
static_assert(offsetof(Sample, payload) + 128 == LEGACY_SAMPLE_BYTES);

struct QueuedSample {
  Sample lab;
  RawCsiMetadataV9 metadata{};
  bool legacy{};
};

struct Frame {
  RawCsiHttpFramePrefix prefix{};
  RawCsiRecordHeaderV9 record{};
  int8_t payload[RAW_CSI_MAX_PAYLOAD_BYTES];
};
static_assert(sizeof(Frame) == 60 + 88 + RAW_CSI_MAX_PAYLOAD_BYTES);

TrafficGeneratorService generator;
StoredWifiConfig credentials;
std::atomic<uint32_t> address{0};
std::atomic<bool> active{false};
QueueHandle_t samples;

struct Trial {
  Request request{};
  bool lab_ap{};
  uint8_t channel{};
  CsiFrameFilterConfig filter{};
  CsiRetransmissionFilter retries;
  CsiRetransmissionFilter ap_retries;
  uint8_t bssid[6]{};
  uint32_t sequence{};
  uint32_t drops{};
  uint32_t last_rx{};
} trial;

void stop_on_disconnect(void *, esp_event_base_t, int32_t, void *) {
  active.store(false);
  address.store(0);
  generator.on_raw_link_state_changed(RawLinkState::BLOCKED);
}

// Query aggregate counters only after CSI has stopped. No frame contents are logged.
struct ProbeCounters {
  uint32_t seen, udp, ap, valid_ap, phy_ap, marker, accepted, last_format, last_second;
  uint32_t last_len, last_payload_len, sig, last_flags;
} probe_stats{};

void on_csi(void *, wifi_csi_info_t *info) {
  if (!active.load() || !info || !info->buf || !info->hdr) return;
  const auto &rx = info->rx_ctrl;
  const uint8_t role = trial.request.role;
  const bool ack = role == V9_ACK;
  const bool data = data_profile(role);
  ++probe_stats.seen;
  const bool ap_frame = raw_csi_source_v9(*info, trial.filter.local_mac_addr, trial.bssid) == 1;
  if (ap_frame) {
    ++probe_stats.ap;
    probe_stats.last_format = rx.cur_bb_format;
    probe_stats.last_second = rx.second;
    probe_stats.last_len = info->len;
    probe_stats.last_payload_len = info->payload_len;
    probe_stats.sig = rx.he_siga1;
    probe_stats.last_flags = rx.rx_state | (rx.rxend_state << 8) | (rx.rx_channel_estimate_info_vld << 16) | (info->first_word_invalid << 17);
  }
  if (rx.rx_state || rx.rxend_state || !rx.rx_channel_estimate_info_vld ||
      info->first_word_invalid || rx.channel != trial.channel) return;
  if (ap_frame) ++probe_stats.valid_ap;
  if (role == V9_HT40) {
    if (rx.cur_bb_format != RX_BB_FORMAT_HT || !(rx.he_siga1 & 0x80U)) return;
  } else if (role == V9_HE20) {
    if (rx.cur_bb_format != RX_BB_FORMAT_HE_SU || ((rx.he_siga1 >> 19) & 3U) != 0) return;
  } else if (ack || (trial.lab_ap && rx.cur_bb_format == RX_BB_FORMAT_11A)) {
    if (rx.cur_bb_format != RX_BB_FORMAT_11G || rx.second != 0U) return;
  } else if (!(rx.channel > 14 ? csi_rx_is_vht20_sensing(rx) : csi_rx_is_ht20_sensing(rx))) {
    return;
  }

  const uint8_t source = raw_csi_source_v9(*info, trial.filter.local_mac_addr, trial.bssid);
  const bool from_ap = source == 1U && (data || role == V9_PEER_AND_AP || role == V9_AP);
  const bool from_peer = !data && !ack && trial.request.role != V9_AP && source == 2U && info->hdr[0] == 0x48 &&
                         std::memcmp(info->mac, trial.request.sender, 6) == 0;
  if (!from_peer && !from_ap && !(ack && source == 3U)) return;
  if (from_ap) ++probe_stats.phy_ap;
  const uint64_t now = esp_timer_get_time();
  if (!csi_frame_matches_traffic(info, trial.filter, CsiCaptureProfile::LLTF20,
                                 static_cast<uint32_t>(now), csi_station_ack_credit(),
                                 from_ap ? trial.ap_retries : trial.retries)) return;
  if (from_ap) ++probe_stats.marker;
  const uint16_t estimate = role == V9_HE20 ? 490 : role == V9_HT40 ? 234 :
                            (info->len == 128 || info->len == 256) ? 128 : 114;
  const bool valid_length = data ? (info->len == estimate || (role != V9_HE20 && info->len == 2 * estimate)) :
      trial.request.bits == 8
      ? info->len == LLTF20_CSI_LEN_SHORT
      : info->len == 104 || info->len == 106 || info->len == 108;
  if (!valid_length || info->len > RAW_CSI_MAX_PAYLOAD_BYTES || (rx.timestamp && rx.timestamp == trial.last_rx)) return;
  if (from_ap) ++probe_stats.accepted;
  trial.last_rx = rx.timestamp;

  QueuedSample queued{};
  queued.legacy = rx.cur_bb_format == RX_BB_FORMAT_11A;
  auto &sample = queued.lab;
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
  if (data) {
    const auto phy = role == V9_HT40 ? RawCsiPhyMode::HT :
                     role == V9_HE20 ? RawCsiPhyMode::HE_SU : RawCsiPhyMode::VHT;
    const uint8_t layout = role == V9_HT40 ? 6 : role == V9_HE20 ? 7 : estimate == 114 ? 3 : 1;
    auto &m = queued.metadata;
    m = raw_csi_metadata_v9(*info, phy, layout, source, 1, estimate, info->len / estimate);
    // Keep the original SIG evidence. Unverified STBC interpretations stay unknown.
    m.sig1 = rx.he_siga1;
    m.sig2 = rx.he_siga2;
    if (m.sig1) m.rx_flags |= 1U;
  } else if (trial.request.role != EXTERNAL) {
    const bool wide = sample.bits == 12;
    queued.metadata = raw_csi_metadata_v9(
        *info, queued.legacy ? RawCsiPhyMode::LEGACY : (rx.channel > 14 ? RawCsiPhyMode::VHT : RawCsiPhyMode::HT),
        wide ? 5 : 4, source, wide ? 2 : 1, wide ? 104 : info->len, 1, !ack);
  }
  if (xQueueSend(samples, &queued, 0) != pdTRUE) ++trial.drops;
}

bool send_usb(const void *data, size_t size) {
  return usb_serial_jtag_write_bytes(data, size, pdMS_TO_TICKS(100)) == static_cast<int>(size);
}

// Use the production record and prefix on the private LLF2 control link.
// The USB pairing has already verified the receiver, so omit its stable ID.
bool send_v9(Frame &frame, const QueuedSample &queued) {
  const auto &s = queued.lab;
  auto &p = frame.prefix;
  p.magic = ESPECTRE_RAW_CSI_RESPONSE_MAGIC;
  p.version = ESPECTRE_RAW_CSI_PROTOCOL_VERSION;
  p.record_version = RAW_CSI_RECORD_VERSION_V9;
  p.header_len = sizeof(p);
  p.stream_sequence = static_cast<uint64_t>(s.sequence) + 1U;
  p.record_len = sizeof(frame.record) + s.length;
  ++p.fresh_record_total;
  p.raw_drop_total = s.drops;
  auto &h = frame.record.base;
  h.magic = RAW_CSI_RECORD_MAGIC;
  h.version = p.record_version;
  h.header_len = sizeof(frame.record);
  h.chip = static_cast<uint8_t>(RawCsiChipType::C5);
  h.flags = RAW_CSI_FLAG_FRESH;
  if (s.wifi_rx_us) h.flags |= RAW_CSI_FLAG_WIFI_RX_TS_VALID;
  h.seq_num = static_cast<uint32_t>(p.stream_sequence);
  h.num_subcarriers = s.bits == 12 ? 26 : queued.metadata.estimate_bytes / 2;
  h.csi_len_bytes = s.length;
  h.device_ticks_us = s.uptime_us;
  h.wifi_rx_ts_us = s.wifi_rx_us;
  h.channel = s.channel;
  h.rssi_dbm = s.rssi;
  h.noise_floor_dbm = s.noise;
  h.fresh_record_total = static_cast<uint32_t>(p.fresh_record_total);
  h.request_accepted_total = h.seq_num;
  h.phy_mode = static_cast<uint8_t>(queued.legacy ? RawCsiPhyMode::LEGACY :
                                    (s.channel > 14 ? RawCsiPhyMode::VHT : RawCsiPhyMode::HT));
  h.ltf_type = static_cast<uint8_t>(RawCsiLtfType::LLTF);
  h.channel_width = static_cast<uint8_t>(RawCsiChannelWidth::MHZ_20);
  if (data_profile(trial.request.role)) {
    const bool ht = trial.request.role == V9_HT40, he = trial.request.role == V9_HE20;
    h.phy_mode = static_cast<uint8_t>(ht ? RawCsiPhyMode::HT : he ? RawCsiPhyMode::HE_SU : RawCsiPhyMode::VHT);
    h.ltf_type = static_cast<uint8_t>(ht ? RawCsiLtfType::HT_LTF :
                                      he ? RawCsiLtfType::HE_LTF : RawCsiLtfType::VHT_LTF);
    h.channel_width = static_cast<uint8_t>(ht ? RawCsiChannelWidth::MHZ_40 : RawCsiChannelWidth::MHZ_20);
  }
  h.flags |= raw_ht_smoothing_flags_v9(static_cast<RawCsiPhyMode>(h.phy_mode),
                                       static_cast<RawCsiChannelWidth>(h.channel_width), queued.metadata);
  frame.record.metadata = queued.metadata;
  std::memcpy(frame.payload, s.payload, s.length);
  return send_usb(&frame, sizeof(p) + p.record_len);
}

bool read_usb(void *out, size_t size, int timeout_ms) {
  const int64_t deadline = esp_timer_get_time() + timeout_ms * 1000LL;
  auto *bytes = static_cast<uint8_t *>(out);
  while (size && esp_timer_get_time() < deadline) {
    const int count = usb_serial_jtag_read_bytes(bytes, size, pdMS_TO_TICKS(10));
    if (count < 0) return false;
    bytes += count;
    size -= count;
  }
  return !size;
}

// Apply the requested station capabilities before association. Native's
// production lifecycle deliberately pins the radio to 20 MHz.
std::atomic<bool> station_started{false};

void on_start(void *, esp_event_base_t, int32_t, void *) {
  station_started.store(true);
}

void got_ip(void *, esp_event_base_t, int32_t, void *event) {
  address.store(static_cast<ip_event_got_ip_t *>(event)->ip_info.ip.addr);
}

bool setup_radio() {
  if (esp_netif_init() != ESP_OK || esp_event_loop_create_default() != ESP_OK ||
      !esp_netif_create_default_wifi_sta()) return false;
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  return esp_wifi_init(&init) == ESP_OK && esp_wifi_set_storage(WIFI_STORAGE_RAM) == ESP_OK &&
         esp_wifi_set_mode(WIFI_MODE_STA) == ESP_OK &&
         esp_wifi_set_promiscuous(false) == ESP_OK &&
         esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_START, on_start, nullptr) == ESP_OK &&
         esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED, stop_on_disconnect, nullptr) == ESP_OK &&
         esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, got_ip, nullptr) == ESP_OK;
}

// Follow the paired sender's access point in RAM. No persistent Wi-Fi settings
// or network credentials are changed by an experiment.
uint8_t associate(uint8_t requested, const uint8_t *ap, uint8_t role, Hello &hello) {
  constexpr uint8_t zero[6]{};
  if (!requested || !wifi_channel_is_supported(requested) || (ap[0] & 1) ||
      !std::memcmp(ap, zero, sizeof(zero)) || (role && requested <= 14)) return 3;
  if (!credentials.has_saved_config) return 1;
  wifi_config_t sta{};
  if (credentials.ssid.empty() || credentials.ssid.size() > sizeof(sta.sta.ssid) ||
      credentials.password.size() > sizeof(sta.sta.password)) return 1;
  const bool five = requested > 14;
  const bool ht40 = role == V9_HT40;
  const bool he20 = role == V9_HE20;
  const uint8_t protocol = five ? WIFI_PROTOCOL_11A | WIFI_PROTOCOL_11N |
                                    (ht40 ? 0 : WIFI_PROTOCOL_11AC) | (he20 ? WIFI_PROTOCOL_11AX : 0)
                                : WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N;
  const auto width = ht40 ? WIFI_BW40 : WIFI_BW20;
  static uint8_t current_protocol = 0;
  static bool started = false;
  wifi_ap_record_t associated{};
  if (current_protocol != protocol || trial.channel != requested || !address.load() ||
      esp_wifi_sta_get_ap_info(&associated) != ESP_OK || std::memcmp(associated.bssid, ap, 6)) {
    if (started) {
      // Disassociate before changing the advertised PHY capabilities.
      (void) esp_wifi_disconnect();
      vTaskDelay(pdMS_TO_TICKS(200));
      if (esp_wifi_stop() != ESP_OK) return 4;
      started = false;
      if (WiFiLifecycleManager::reinitialize_stopped_station_driver(WIFI_STORAGE_RAM) != ESP_OK) return 4;
    }
    current_protocol = 0;
    address.store(0);
    std::memcpy(sta.sta.ssid, credentials.ssid.data(), credentials.ssid.size());
    std::memcpy(sta.sta.password, credentials.password.data(), credentials.password.size());
    std::memcpy(sta.sta.bssid, ap, 6);
    sta.sta.bssid_set = true;
    sta.sta.channel = requested;
    sta.sta.scan_method = WIFI_FAST_SCAN;
    sta.sta.sae_pwe_h2e = WPA3_SAE_PWE_BOTH;
    sta.sta.pmf_cfg.capable = true;
    station_started.store(false);
    if (esp_wifi_set_config(WIFI_IF_STA, &sta) != ESP_OK || esp_wifi_start() != ESP_OK) return 4;
    started = true;
    const int64_t ready_by = esp_timer_get_time() + 2000000;
    while (!station_started.load() && esp_timer_get_time() < ready_by) vTaskDelay(pdMS_TO_TICKS(10));
    if (!station_started.load()) return 4;
    const auto band = five ? WIFI_BAND_MODE_5G_ONLY : WIFI_BAND_MODE_2G_ONLY;
    wifi_band_mode_t current_band{};
    wifi_bandwidth_t current_width{};
    uint8_t current = 0;
    if (esp_wifi_get_band_mode(&current_band) != ESP_OK ||
        (current_band != band && esp_wifi_set_band_mode(band) != ESP_OK) ||
        esp_wifi_get_bandwidth(WIFI_IF_STA, &current_width) != ESP_OK ||
        (current_width == WIFI_BW40 && !ht40 && esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20) != ESP_OK) ||
        esp_wifi_get_protocol(WIFI_IF_STA, &current) != ESP_OK ||
        (current != protocol && esp_wifi_set_protocol(WIFI_IF_STA, protocol) != ESP_OK) ||
        esp_wifi_get_bandwidth(WIFI_IF_STA, &current_width) != ESP_OK ||
        (current_width != width && esp_wifi_set_bandwidth(WIFI_IF_STA, width) != ESP_OK)) return 4;
    vTaskDelay(pdMS_TO_TICKS(120));
    if (esp_wifi_connect() != ESP_OK) return 4;
    current_protocol = protocol;
  }
  const int64_t deadline = esp_timer_get_time() + 20000000;
  int64_t next_attempt = esp_timer_get_time() + 5000000;
  while (esp_timer_get_time() < deadline) {
    if (!address.load() && esp_timer_get_time() > next_attempt) {
      next_attempt += 5000000;
      if (esp_wifi_sta_get_ap_info(&associated) != ESP_OK) (void) esp_wifi_connect();
    }
    if (address.load() && esp_wifi_sta_get_ap_info(&associated) == ESP_OK &&
        associated.primary == requested && !std::memcmp(associated.bssid, ap, 6)) {
      hello.channel = associated.primary;
      std::memcpy(trial.bssid, associated.bssid, sizeof(trial.bssid));
      trial.filter.local_ip_addr = address.load();
      if (esp_wifi_get_mac(WIFI_IF_STA, hello.local) != ESP_OK || esp_wifi_set_ps(WIFI_PS_NONE) != ESP_OK) return 4;
      if (data_profile(role)) {
        wifi_phy_mode_t negotiated{};
        if (esp_wifi_sta_get_negotiated_phymode(&negotiated) != ESP_OK) return 4;
        const auto expected = ht40 ? WIFI_PHY_MODE_HT40 : (he20 ? WIFI_PHY_MODE_HE20 : WIFI_PHY_MODE_VHT20);
        if (negotiated != expected) return 16 + static_cast<uint8_t>(negotiated);
      }
      return 0;
    }
    vTaskDelay(pdMS_TO_TICKS(20));
  }
  return 2;
}

void capture(const Hello &hello, const Request &request) {
  trial.request = request;
  trial.channel = hello.channel;
  const bool ack = request.role == V9_ACK;
  trial.filter.traffic_mode = ack ? TrafficGeneratorMode::WIFI_RAW : TrafficGeneratorMode::EXTERNAL_HOST;
  std::memcpy(trial.filter.local_mac_addr, hello.local, 6);
  trial.retries = {};
  trial.ap_retries = {};
  trial.sequence = trial.drops = trial.last_rx = 0;
  xQueueReset(samples);
  probe_stats = {};

  // The unmodified Native peer sends padded HT20 or VHT20 Null Data. Ask for
  // its legacy training field even though the frame PHY is HT or VHT.
  auto config = build_csi_config(CsiCaptureProfile::LLTF20);
  config.acquire_csi_force_lltf = !ack;
  config.acquire_csi_ht20 = !ack && hello.channel <= 14;
  config.acquire_csi_vht = !ack && hello.channel > 14;
  config.dump_ack_en = ack;
  config.lltf_bit_mode = request.bits == 8;
  if (data_profile(request.role)) {
    config = {};
    config.enable = 1;
    // Check actual per-frame formats even when the AP falls back after association.
    config.acquire_csi_legacy = true;
    config.acquire_csi_ht20 = true;
    config.acquire_csi_ht40 = request.role == V9_HT40;
    config.acquire_csi_vht = request.role != V9_HT40;
    config.acquire_csi_su = request.role == V9_HE20;
    config.acquire_csi_beamformed = request.role == V9_HE20;
    config.acquire_csi_dcm = request.role == V9_HE20;
    config.acquire_csi_he_stbc_mode = 0;
    config.lltf_bit_mode = 1;
  }
  if (esp_wifi_set_csi_config(&config) != ESP_OK ||
      esp_wifi_set_csi_rx_cb(on_csi, nullptr) != ESP_OK) {
    send_usb("E", 1);
    return;
  }
  // Receive the host's unicast markers so the IP stack does not send an
  // ICMP error for each probe. Only the associated CSI callback reads CSI.
  int sink = -1;
  const bool probe = data_profile(request.role) || request.role == V9_PEER_AND_AP || request.role == V9_AP;
  if (probe) {
    sockaddr_in local{};
    local.sin_family = AF_INET;
    local.sin_addr.s_addr = trial.filter.local_ip_addr;
    local.sin_port = htons(trial.filter.external_udp_port);
    sink = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sink < 0 || bind(sink, reinterpret_cast<sockaddr *>(&local), sizeof(local)) != 0) {
      if (sink >= 0) close(sink);
      esp_wifi_set_csi_rx_cb(nullptr, nullptr);
      send_usb("E", 1);
      return;
    }
  }
  Frame frame{};
  esp_fill_random(frame.prefix.session_id, sizeof(frame.prefix.session_id));
  wifi_ap_record_t ap{};
  csi_station_ack_credit().clear();
  if (ack) {
    generator.init(100, TrafficGeneratorMode::WIFI_RAW);
    generator.on_raw_link_state_changed(RawLinkState::READY);
  }
  active.store(true);
  if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK && ap.primary == hello.channel &&
      !std::memcmp(ap.bssid, trial.bssid, 6) &&
      esp_wifi_set_csi(true) == ESP_OK && (!ack || generator.start(0)) && send_usb("K", 1) &&
      (!probe || send_usb(&trial.filter.local_ip_addr, 4))) {
    while (active.load()) {
      if (ack) generator.loop();
      uint8_t stop;
      if (usb_serial_jtag_read_bytes(&stop, 1, 0) > 0) break;
      if (probe && recv(sink, &stop, 1, MSG_DONTWAIT) > 0) ++probe_stats.udp;
      QueuedSample sample{};
      if (xQueueReceive(samples, &sample, pdMS_TO_TICKS(10)) == pdTRUE) {
        const bool sent = request.role == EXTERNAL ? send_usb(&sample.lab, LEGACY_SAMPLE_BYTES)
                                                    : send_v9(frame, sample);
        if (!sent) break;
      }
    }
  } else {
    send_usb("E", 1);
  }
  active.store(false);
  if (ack) generator.stop();
  if (sink >= 0) close(sink);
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
  samples = xQueueCreate(28, sizeof(QueuedSample));
  ESP_ERROR_CHECK(samples ? ESP_OK : ESP_ERR_NO_MEM);

  // A missing or unreadable NVS should yield a diagnostic, never a factory reset.
  if (nvs_flash_init() == ESP_OK) (void) load_stored_wifi_config(&credentials);
  const bool radio_ready = setup_radio();
  while (true) {
    uint8_t command[11];
    if (!read_usb(command, 1, 1000)) continue;
    if (command[0] == 'D') {
      send_usb(&probe_stats, sizeof(probe_stats));
      continue;
    }
    if (command[0] != 'L' ||
        !read_usb(command + 1, sizeof(command) - 1, 1000)) continue;
    uint8_t profile = 0;
    if (!std::memcmp(command, "LPF3", 4)) {
      if (!read_usb(&profile, 1, 1000) || (profile != V9_AP && !data_profile(profile))) continue;
    } else if (std::memcmp(command, "LLF2", 4)) continue;
    Hello hello;
    hello.status = radio_ready ? associate(command[4], command + 5, profile, hello) : 4;
    if (!send_usb(&hello, sizeof(hello)) || hello.status || hello.channel != command[4]) continue;
    Request request{};
    // A previous host may have quit between the greeting and the request.
    // Cancel with one byte so a new greeting never becomes part of a MAC.
    if (!read_usb(&request.role, 1, 15000) || request.role == 'X') continue;
    if (!read_usb(&request.bits, 1, 1000) || !read_usb(request.sender, 6, 1000)) continue;
    const uint8_t zero[6]{};
    const bool valid_role = profile ? request.role == profile && request.bits == (profile == V9_AP ? 12 : 8) :
        request.role == EXTERNAL || (request.role >= V9_PEER && request.role <= V9_ACK);
    if (!valid_role ||
        (request.bits != 8 && request.bits != 12) ||
        (request.sender[0] & 1) || !std::memcmp(request.sender, zero, 6) ||
        !std::memcmp(request.sender, hello.local, 6)) {
      send_usb("E", 1);
      continue;
    }
    trial.lab_ap = profile == V9_AP;
    capture(hello, request);
  }
}
