/*
 * ESPectre - CSI Frame Identity Unit Tests
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "csi_format_classifier.h"
#include "csi_frame_identity.h"
#include "csi_platform_config.h"
#include "null_data_frame.h"
#include "raw_csi_metadata.h"
#include "lwip/inet.h"

#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
#include "core/high_accuracy_detector.h"
#include "csi_capture_service.h"
#include "csi_traffic_fakes.h"
#include "esp_event.h"
#include "esp_idf_runtime.h"
#include "esp_timer.h"
#include "ht40_realigner.h"
#include "nvs.h"
#include "wifi_lifecycle.h"
#endif

using namespace espectre;

namespace {

constexpr uint8_t kLocalMac[6] = {0x10, 0x20, 0x30, 0x40, 0x50, 0x60};
constexpr uint8_t kOtherMac[6] = {0x66, 0x55, 0x44, 0x33, 0x22, 0x11};
constexpr uint8_t kZeroMac[6] = {};
constexpr uint8_t kMulticastMac[6] = {0x01, 0x00, 0x5E, 0x7F, 0x00, 0x01};
constexpr uint32_t kGateway = 0xC0A80101U;
constexpr uint32_t kLocal = 0xC0A80111U;
constexpr uint32_t kOther = 0xC0A80112U;
constexpr uint32_t kMulticast = 0xEFFF0001U;

void write_be16(uint8_t *target, uint16_t value) {
  target[0] = static_cast<uint8_t>(value >> 8U);
  target[1] = static_cast<uint8_t>(value);
}

void write_be32(uint8_t *target, uint32_t value) {
  target[0] = static_cast<uint8_t>(value >> 24U);
  target[1] = static_cast<uint8_t>(value >> 16U);
  target[2] = static_cast<uint8_t>(value >> 8U);
  target[3] = static_cast<uint8_t>(value);
}

std::vector<uint8_t> ipv4_frame(uint8_t protocol,
                                uint32_t source,
                                uint32_t destination,
                                const std::vector<uint8_t> &transport) {
  std::vector<uint8_t> frame(8U + 20U + transport.size(), 0U);
  const uint8_t snap[8] = {0xAAU, 0xAAU, 0x03U, 0U, 0U, 0U, 0x08U, 0U};
  std::memcpy(frame.data(), snap, sizeof(snap));
  uint8_t *ip = frame.data() + 8U;
  ip[0] = 0x45U;
  write_be16(ip + 2U, static_cast<uint16_t>(20U + transport.size()));
  ip[8] = 64U;
  ip[9] = protocol;
  write_be32(ip + 12U, source);
  write_be32(ip + 16U, destination);
  std::memcpy(ip + 20U, transport.data(), transport.size());
  return frame;
}

std::vector<uint8_t> canonical_marker() {
  return std::vector<uint8_t>(RUNTIME_CSI_TRAFFIC_MARKER_BYTES,
                              RUNTIME_CSI_TRAFFIC_MARKER_BYTES +
                                  RUNTIME_CSI_TRAFFIC_MARKER_LENGTH);
}

std::vector<uint8_t> udp_frame(uint32_t destination,
                               uint16_t port,
                               std::vector<uint8_t> marker = canonical_marker()) {
  std::vector<uint8_t> udp(8U + marker.size(), 0U);
  write_be16(udp.data(), 40000U);
  write_be16(udp.data() + 2U, port);
  write_be16(udp.data() + 4U, static_cast<uint16_t>(udp.size()));
  std::copy(marker.begin(), marker.end(), udp.begin() + 8U);
  return ipv4_frame(17U, kOther, destination, udp);
}

std::vector<uint8_t> ping_reply(uint32_t source, uint16_t identifier) {
  std::vector<uint8_t> icmp(8U, 0U);
  write_be16(icmp.data() + 4U, identifier);
  return ipv4_frame(1U, source, kLocal, icmp);
}

std::vector<uint8_t> ping_request(uint32_t source,
                                  uint32_t destination = kLocal,
                                  uint8_t code = 0U) {
  std::vector<uint8_t> icmp(8U, 0U);
  icmp[0] = 8U;
  icmp[1] = code;
  write_be16(icmp.data() + 4U, 0x4321U);
  return ipv4_frame(1U, source, destination, icmp);
}

std::vector<uint8_t> dns_tcp_reply(bool with_payload = true) {
  std::vector<uint8_t> tcp(with_payload ? 34U : 20U, 0U);
  write_be16(tcp.data(), 53U);
  write_be16(tcp.data() + 2U, 40000U);
  tcp[12] = 0x50U;
  tcp[13] = 0x10U;
  if (with_payload) {
    tcp[20] = 0U;
    tcp[21] = 12U;
    tcp[24] = 0x81U;
    tcp[25] = 0x80U;
  }
  return ipv4_frame(6U, kGateway, kLocal, tcp);
}

std::vector<uint8_t> dns_udp_reply() {
  std::vector<uint8_t> udp(20U, 0U);
  write_be16(udp.data(), 53U);
  write_be16(udp.data() + 2U, 40000U);
  write_be16(udp.data() + 4U, static_cast<uint16_t>(udp.size()));
  udp[10U] = 0x81U;
  udp[11U] = 0x80U;
  return ipv4_frame(17U, kGateway, kLocal, udp);
}

wifi_csi_info_t csi_info(const std::vector<uint8_t> &payload, const uint8_t *destination_mac = kLocalMac) {
  wifi_csi_info_t info{};
  info.payload = const_cast<uint8_t *>(payload.data());
  info.payload_len = static_cast<uint16_t>(payload.size());
  std::memcpy(info.dmac, destination_mac, 6U);
  return info;
}

constexpr uint32_t kNowUs = 1000000U;

bool matches_once(const wifi_csi_info_t *info,
                  const CsiFrameFilterConfig &config,
                  CsiCaptureProfile profile,
                  CsiAckCredit &ack_credit) {
  CsiRetransmissionFilter retransmissions;
  return csi_frame_matches_traffic(info, config, profile, kNowUs, ack_credit, retransmissions);
}

bool matches_once(const wifi_csi_info_t *info,
                  const CsiFrameFilterConfig &config,
                  CsiCaptureProfile profile) {
  CsiAckCredit ack_credit;
  return matches_once(info, config, profile, ack_credit);
}

bool matches(const std::vector<uint8_t> &payload,
             const CsiFrameFilterConfig &config,
             const uint8_t *destination_mac = kLocalMac) {
  const wifi_csi_info_t info = csi_info(payload, destination_mac);
  return matches_once(&info, config, CsiCaptureProfile::HT20);
}

wifi_csi_info_t local_ack_info(uint8_t *header) {
  wifi_csi_info_t info{};
  info.hdr = header;
  info.rx_ctrl.sig_len = 14U;
  return info;
}

std::vector<uint8_t> radio_frame(bool espnow = false, uint8_t version = 1U) {
  std::vector<uint8_t> frame(24U, 0U);
  frame[0] = espnow ? 0xD0U : 0x48U;
  std::memcpy(frame.data() + 4U, kLocalMac, 6U);
  std::memcpy(frame.data() + 10U, kOtherMac, 6U);
  std::memset(frame.data() + 16U, 0xFFU, 6U);
  if (espnow) {
    const uint8_t body[] = {127U, 0x18U, 0xFEU, 0x34U, 1U, 2U, 3U, 4U,
                           221U, 6U, 0x18U, 0xFEU, 0x34U, 4U, version, 42U};
    frame.insert(frame.end(), std::begin(body), std::end(body));
  }
  return frame;
}

wifi_csi_info_t radio_info(std::vector<uint8_t> &frame) {
  wifi_csi_info_t info{};
  info.hdr = frame.data();
  info.payload = frame.data() + 24U;
  info.payload_len = static_cast<uint16_t>(frame.size() - 24U);
  info.rx_ctrl.sig_len = frame.size() + 4U;
  std::memcpy(info.mac, frame.data() + 10U, 6U);
  std::memcpy(info.dmac, frame.data() + 4U, 6U);
  return info;
}

CsiFrameFilterConfig filter(TrafficGeneratorMode mode) {
  CsiFrameFilterConfig config;
  config.traffic_mode = mode;
  config.local_ip_addr = inet_addr("192.168.1.17");
  config.internal_target_ip_addr = inet_addr("192.168.1.1");
  config.multicast_ip_addr = inet_addr("239.255.0.1");
  config.external_udp_port = 5555U;
  config.internal_icmp_identifier = 0x1234U;
  std::memcpy(config.local_mac_addr, kLocalMac, 6U);
  return config;
}

}  // namespace

void setUp(void) {}
void tearDown(void) {}

namespace {

#if CONFIG_SOC_WIFI_HE_SUPPORT
constexpr uint16_t kHt40FrameLen = HT40_COMPACT_CSI_LEN;
constexpr size_t kFirstToneOffset = 2U;  // -57 in the centered compact estimate.
#else
constexpr uint16_t kHt40FrameLen = HT40_FULL_CSI_LEN;
constexpr size_t kFirstToneOffset = 2U * (128U - 57U);  // -57 in classic order.
#endif

void set_ht40_frame(wifi_csi_info_t &info, int8_t *payload, uint8_t channel) {
  info.buf = payload;
  info.len = kHt40FrameLen;
  auto &rx = info.rx_ctrl;
  rx.channel = channel;
#if CONFIG_SOC_WIFI_HE_SUPPORT
  rx.cur_bb_format = RX_BB_FORMAT_HT;
  rx.he_siga1 = 0x07006485U;
  rx.rx_channel_estimate_info_vld = 1U;
#else
  rx.sig_mode = 1U;
  rx.cwb = 1U;
  rx.secondary_channel = WIFI_SECOND_CHAN_ABOVE;
#endif
}

}  // namespace

void test_ht40_requires_opt_in_and_matching_rx_metadata(void) {
  TEST_ASSERT_EQUAL(HT40_PAIRS_2G_ENABLED ? CsiCaptureProfile::HT40 : CsiCaptureProfile::HT20,
                    select_csi_capture_profile(6));
  TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, select_csi_capture_profile(6, true));
  TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, select_csi_capture_profile(6, false, CsiCapturePolicy::LLTF));
#if CONFIG_IDF_TARGET_ESP32C5
  TEST_ASSERT_EQUAL(HT40_PAIRS_5G_ENABLED ? CsiCaptureProfile::HT40 : CsiCaptureProfile::VHT20,
                    select_csi_capture_profile(64));
  TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, select_csi_capture_profile(64, true));
  TEST_ASSERT_EQUAL(CsiCaptureProfile::LLTF20, select_csi_capture_profile(64, false, CsiCapturePolicy::LLTF));
#endif
  int8_t payload[512]{};
  payload[kFirstToneOffset] = 16;
  wifi_csi_info_t info{};
  set_ht40_frame(info, payload, 6U);
  const auto assess = [&]() { return assess_ht20_sensing_format(&info, CsiCaptureProfile::HT40); };
  TEST_ASSERT_EQUAL(HT40_PAIRS_2G_ENABLED, assess().is_sensing_accepted());
#if CONFIG_IDF_TARGET_ESP32C5
  info.rx_ctrl.channel = 64U;
  TEST_ASSERT_EQUAL(HT40_PAIRS_5G_ENABLED, assess().is_sensing_accepted());
#endif
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  auto &rx = info.rx_ctrl;
  rx.channel = HT40_PAIRS_5G_ENABLED ? 64U : 6U;
  TEST_ASSERT_TRUE(csi_capture_profile_supported(CsiCaptureProfile::HT40));
  const auto hw = build_csi_config(CsiCaptureProfile::HT40);
  TEST_ASSERT_FALSE(hw.dump_ack_en);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  TEST_ASSERT_TRUE(hw.acquire_csi_ht40);
#if CONFIG_IDF_TARGET_ESP32C5
  TEST_ASSERT_EQUAL(!HT40_PAIRS_5G_ENABLED, csi_capture_profile_supported(CsiCaptureProfile::VHT20));
  TEST_ASSERT_FALSE(hw.acquire_csi_vht);
#else
  TEST_ASSERT_FALSE(hw.acquire_csi_ht20 || hw.acquire_csi_legacy);
#endif
  TEST_ASSERT_FALSE(build_csi_config(CsiCaptureProfile::HT20).acquire_csi_ht40);
  TEST_ASSERT_FALSE(build_csi_config(CsiCaptureProfile::LLTF20).acquire_csi_ht40);
#else
  TEST_ASSERT_TRUE(hw.htltf_en && !hw.lltf_en && !hw.stbc_htltf2_en);
#endif
  const auto result = assess();
  TEST_ASSERT_TRUE(result.is_sensing_accepted());
  TEST_ASSERT_EQUAL(CsiFormatId::HT40, result.format_id);
  TEST_ASSERT_EQUAL(NormalizedCSIPayloadTag::HT40_PAIRS, result.normalization_tag);
  TEST_ASSERT_EQUAL(HT20_CSI_LEN, result.normalized_len);
  info.len = HT20_CSI_LEN_SHORT_DOUBLE;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNKNOWN_LAYOUT, assess().reason_code);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  TEST_ASSERT_EQUAL(CsiLayoutId::HT40_117, result.layout_id);
  info.len = 2U * kHt40FrameLen;
  TEST_ASSERT_TRUE(assess().is_sensing_accepted());
  info.len = kHt40FrameLen;
  info.first_word_invalid = true;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::INVALID_FIRST_WORD, assess().reason_code);
  info.first_word_invalid = false;
#if CONFIG_IDF_TARGET_ESP32C6
  // The same byte count also describes two HT20 estimates.
  info.len = 256U;
  payload[kFirstToneOffset] = 0;
  payload[2U * (64U - 57U)] = 16;
  payload[2U * (64U + 57U)] = 16;
  TEST_ASSERT_EQUAL(CsiLayoutId::HT40_128, assess().layout_id);
#endif
  rx.he_siga1 &= ~0x80U;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNSUPPORTED_WIDTH, assess().reason_code);
  rx.he_siga1 |= 0x80U;
  rx.cur_bb_format = RX_BB_FORMAT_VHT;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNSUPPORTED_PHY, assess().reason_code);
  rx.cur_bb_format = RX_BB_FORMAT_HT;
#else
  TEST_ASSERT_EQUAL(CsiLayoutId::HT40_128, result.layout_id);
  info.len = kHt40FrameLen;
  info.first_word_invalid = true;
  TEST_ASSERT_TRUE(assess().is_sensing_accepted());
  info.first_word_invalid = false;
  rx.secondary_channel = WIFI_SECOND_CHAN_NONE;
  TEST_ASSERT_FALSE(assess().is_sensing_accepted());
  rx.secondary_channel = WIFI_SECOND_CHAN_BELOW;
  rx.stbc = 1U;
  info.len = 244U;
  TEST_ASSERT_EQUAL(CsiLayoutId::HT40_121, assess().layout_id);
  rx.stbc = 0U;
  info.len = kHt40FrameLen;
  rx.cwb = 0U;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNSUPPORTED_WIDTH, assess().reason_code);
  rx.cwb = 1U;
  rx.sig_mode = 0U;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNSUPPORTED_PHY, assess().reason_code);
  rx.sig_mode = 1U;
#endif
  rx.channel = HT40_PAIRS_5G_ENABLED ? 0U : 64U;
  TEST_ASSERT_EQUAL(CsiFormatReasonCode::UNSUPPORTED_PHY, assess().reason_code);
#else
  TEST_ASSERT_FALSE(csi_capture_profile_supported(CsiCaptureProfile::HT40));
  TEST_ASSERT_FALSE(assess().is_sensing_accepted());
#endif
}

#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
void test_ht40_history_survives_other_phys_but_resets_after_malformed_estimates(void) {
  esp_wifi_mock_reset();
  CsiCaptureService capture;
  capture.init();
  std::vector<uint8_t> resets;
  capture.set_packet_callback([](void *ctx, const wifi_csi_info_t *, const NormalizedCSIPayload &packet) {
    static_cast<std::vector<uint8_t> *>(ctx)->push_back(packet.reset_detector_before_consume);
  }, &resets);
  TEST_ASSERT_EQUAL(ESP_OK, capture.enable(CsiCaptureProfile::HT40));

  int8_t payload[kHt40FrameLen]{};
  payload[kFirstToneOffset] = 16;
  wifi_csi_info_t info{};
  const auto receive = [&](bool ht, bool wide, uint16_t len) {
    set_ht40_frame(info, payload, HT40_PAIRS_5G_ENABLED ? 64U : 6U);
    info.rx_ctrl.timestamp += 1000U;
#if CONFIG_SOC_WIFI_HE_SUPPORT
    if (!ht) info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_11G;
    if (!wide) info.rx_ctrl.he_siga1 &= ~0x80U;
#else
    info.rx_ctrl.sig_mode = ht;
    info.rx_ctrl.cwb = wide;
#endif
    info.len = len;
    capture.process_packet(&info);
  };
  const auto ht40 = [&]() { receive(true, true, kHt40FrameLen); };
  ht40();
  for (unsigned i = 0; i < 8; ++i) {
    receive(false, false, LLTF20_CSI_LEN_SHORT);
    receive(true, false, HT20_CSI_LEN_SHORT);
  }
  ht40();
  TEST_ASSERT_EQUAL(16U, capture.filtered_packets());
  TEST_ASSERT_EQUAL(2U, resets.size());
  TEST_ASSERT_FALSE(resets[0]);
  TEST_ASSERT_FALSE(resets[1]);

#if CONFIG_SOC_WIFI_HE_SUPPORT
  payload[116] = 1;  // Compact HT40 DC must be empty.
  for (unsigned i = 0; i < 8; ++i) ht40();
  payload[116] = 0;
#else
  for (unsigned i = 0; i < 8; ++i) receive(true, true, kHt40FrameLen - 2U);
#endif
  ht40();
  ht40();
  TEST_ASSERT_EQUAL(24U, capture.filtered_packets());
  TEST_ASSERT_EQUAL(4U, resets.size());
  TEST_ASSERT_TRUE(resets[2]);
  TEST_ASSERT_FALSE(resets[3]);
  TEST_ASSERT_EQUAL(ESP_OK, capture.disable());
}

void test_ht40_compensates_a_quiet_smoothing_edge_once(void) {
  Ht40Realigner guard;
  uint32_t now = UINT32_MAX - 1505000U;
  std::array<int8_t, HT20_CSI_LEN> reference{};
  reference[8] = 50;
  reference[10] = 20;
  const auto train = [&](unsigned n) {
    for (unsigned i = 0; i < n; ++i) {
      auto high = reference;
      now += 10000U;
      TEST_ASSERT_FALSE(guard.process(high.data(), now, true));
      TEST_ASSERT_TRUE(high == reference);
    }
  };
  auto low = reference;
  low[8] = 0;
  low[9] = -20;
  low[10] = 60;
  auto sample = low;
  train(150);
  now += 10000U;  // Callback timestamp wraps at this edge.
  TEST_ASSERT_TRUE(guard.process(sample.data(), now, false));
  TEST_ASSERT_EQUAL(0, sample[8]);
  TEST_ASSERT_EQUAL(-50, sample[9]);
  TEST_ASSERT_EQUAL(20, sample[10]);
  sample = low;
  sample[9] = -24;
  sample[10] = 58;
  TEST_ASSERT_TRUE(guard.process(sample.data(), now + 999999U, false));
  TEST_ASSERT_EQUAL(-54, sample[9]);
  TEST_ASSERT_EQUAL(18, sample[10]);
  sample = low;
  TEST_ASSERT_FALSE(guard.process(sample.data(), now + 1000000U, false));
  TEST_ASSERT_TRUE(sample == low);
  now += 1010000U;
  train(149);
  TEST_ASSERT_FALSE(guard.process(sample.data(), now += 10000U, false));
  train(150);
  TEST_ASSERT_FALSE(guard.process(sample.data(), now += 50001U, false));
  train(150);
  guard.reset();
  TEST_ASSERT_FALSE(guard.process(sample.data(), now += 10000U, false));
  train(150);
  auto unchanged = reference;
  TEST_ASSERT_FALSE(guard.process(unchanged.data(), now += 10000U, false));
  TEST_ASSERT_FALSE(guard.process(sample.data(), now += 10000U, false));
  // One brief disturbance in the preceding scores vetoes a correction.
  train(160);
  auto disturbed = low;
  TEST_ASSERT_FALSE(guard.process(disturbed.data(), now += 10000U, true));
  train(60);
  TEST_ASSERT_FALSE(guard.process(sample.data(), now += 10000U, false));
  TEST_ASSERT_TRUE(sample == low);
  // A new stable run can arm the guard after the previous rejection.
  train(300);
  TEST_ASSERT_TRUE(guard.process(sample.data(), now += 10000U, false));
  std::array<int8_t, HT20_CSI_LEN> empty{};
  TEST_ASSERT_FALSE(guard.process(empty.data(), now += 10000U, false));
  TEST_ASSERT_FALSE(guard.process(low.data(), now += 10000U, false));
}

void test_ht40_realigns_exact_pair_sums_and_clamps_to_their_range(void) {
  Ht40Realigner guard;
  std::array<int16_t, HT20_CSI_LEN> reference{};
  reference[8] = 201;
  reference[10] = 179;
  reference[12] = 21;
  reference[14] = 151;
  for (uint32_t i = 0; i < 150; ++i) {
    auto high = reference;
    TEST_ASSERT_FALSE(guard.process(high.data(), i * 10000U, true));
    TEST_ASSERT_TRUE(high == reference);
  }

  // Odd sums retain half-unit amplitudes, including a tone with no phase.
  std::array<int16_t, HT20_CSI_LEN> low{};
  low[8] = 31;
  low[11] = -39;
  low[12] = 230;
  TEST_ASSERT_TRUE(guard.process(low.data(), 1500000U, false));
  TEST_ASSERT_EQUAL(201, low[8]);
  TEST_ASSERT_EQUAL(-179, low[11]);
  TEST_ASSERT_EQUAL(21, low[12]);
  TEST_ASSERT_EQUAL(0, low[14]);
  TEST_ASSERT_EQUAL(151, low[15]);

  // A later low packet uses the original offsets, with asymmetric sum limits.
  std::array<int16_t, HT20_CSI_LEN> next{};
  next[8] = 233;
  next[11] = -233;
  next[12] = 1;
  TEST_ASSERT_TRUE(guard.process(next.data(), 1510000U, false));
  TEST_ASSERT_EQUAL(254, next[8]);
  TEST_ASSERT_EQUAL(-256, next[11]);
  TEST_ASSERT_EQUAL(0, next[12]);
}

void check_ht40_pipeline(uint8_t channel) {
#if CONFIG_SOC_WIFI_HE_SUPPORT
  constexpr size_t kFirstStbcToneOffset = kFirstToneOffset;
#else
  constexpr size_t kFirstStbcToneOffset = 2U * (121U - 57U);
#endif
  esp_wifi_mock_reset();
  esp_timer_mock::reset();
  HighAccuracyDetector detector;
  CsiPipeline pipeline;
  pipeline.init(&detector);
  auto &ap = g_esp_wifi_mock.current_ap_info;
  std::memcpy(ap.bssid, kOtherMac, 6U);
  ap.primary = HT40_PAIRS_5G_ENABLED ? 0U : 64U;
  g_esp_wifi_mock.negotiated_phymode = WIFI_PHY_MODE_HT40;
  TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, pipeline.enable({}, CsiCaptureProfile::HT40));
  ap.primary = channel;
  g_esp_wifi_mock.negotiated_phymode = WIFI_PHY_MODE_HT20;
  TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, pipeline.enable({}, CsiCaptureProfile::HT40));
  g_esp_wifi_mock.negotiated_phymode = WIFI_PHY_MODE_HT40;
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.enable({}, CsiCaptureProfile::HT40));

  auto frame = radio_frame();
  frame[0] = 0x08U;
  frame[1] = 0x02U;
  const auto body = ping_reply(kGateway, 0x1234U);
  frame.insert(frame.end(), body.begin(), body.end());
  auto info = radio_info(frame);
  int8_t payload[RAW_CSI_MAX_PAYLOAD_BYTES]{};
  payload[kFirstToneOffset] = -128;
  payload[kFirstToneOffset + 2U] = -127;
  set_ht40_frame(info, payload, channel);
  const auto send = [&]() {
    esp_timer_mock::advance(10000);
    info.rx_ctrl.timestamp += 10000;
    ++info.rx_seq;
    g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
    pipeline.loop();
  };
  send();  // No local identity yet.
  pipeline.set_traffic_filter(filter(TrafficGeneratorMode::PING));
  frame[10] ^= 0x02U;
  send();  // Matching ICMP reply, but from a different AP.
  frame[10] ^= 0x02U;
  TEST_ASSERT_EQUAL(2U, pipeline.traffic_rejected_packets_total());
#if CONFIG_SOC_WIFI_HE_SUPPORT
  payload[116] = 1;
#else
  info.len -= 2U;
#endif
  send();
  TEST_ASSERT_EQUAL(1U, pipeline.capture_filtered_packets_total());
  TEST_ASSERT_EQUAL(0U, pipeline.accepted_packets_total());
#if CONFIG_SOC_WIFI_HE_SUPPORT
  payload[116] = 0;
#else
  info.len = kHt40FrameLen;
  info.first_word_invalid = true;
  payload[0] = 99;  // Unusable classic DC and +1 never enter the projected grid.
  payload[2] = 99;
#endif
  unsigned seen = 0U;
  pipeline.set_packet_interceptor([](void *ctx, const int8_t *grid, size_t len, int8_t, bool, uint32_t, bool) {
    TEST_ASSERT_EQUAL(HT20_CSI_LEN, len);
    TEST_ASSERT_EQUAL(-128, grid[8]);
    ++*static_cast<unsigned *>(ctx);
    return false;
  }, &seen);
  send();
#if CONFIG_SOC_WIFI_HE_SUPPORT
  info.len = 2U * kHt40FrameLen;
#else
  info.len = HT40_CLASSIC_STBC_LEN;
  info.rx_ctrl.stbc = 1U;
  info.rx_ctrl.secondary_channel = WIFI_SECOND_CHAN_BELOW;
  payload[kFirstStbcToneOffset] = -128;
  payload[kFirstStbcToneOffset + 2U] = -127;
#endif
  send();
  pipeline.flush_pending_candidate();
  TEST_ASSERT_EQUAL(2U, pipeline.accepted_packets_total());
  TEST_ASSERT_EQUAL(2U, seen);

  struct RawCapture {
    std::vector<int8_t> bytes;
    RawCsiMetadataV9 meta{};
    uint8_t smoothing_flags{0U};
    unsigned calls{0U};
  } raw;
  TEST_ASSERT_TRUE(pipeline.start_raw_capture([](void *ctx, const RawCsiPacketView &packet) {
    auto &capture = *static_cast<RawCapture *>(ctx);
    TEST_ASSERT_EQUAL(RawCsiPhyMode::HT, packet.phy_mode);
    TEST_ASSERT_EQUAL(RawCsiLtfType::HT_LTF, packet.ltf_type);
    TEST_ASSERT_EQUAL(RawCsiChannelWidth::MHZ_40, packet.channel_width);
    TEST_ASSERT_EQUAL(HT20_CSI_LEN, packet.csi_len);
    TEST_ASSERT_EQUAL(-128, packet.csi[8]);
    TEST_ASSERT_EQUAL(1U, packet.driver_metadata.source);
    TEST_ASSERT_EQUAL(packet.channel > 14U ? 5U : 2U, packet.driver_metadata.band);
    capture.bytes.assign(packet.driver_csi, packet.driver_csi + packet.driver_len);
    capture.meta = packet.driver_metadata;
    capture.smoothing_flags = packet.record_flags & (RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING);
    ++capture.calls;
    return true;
  }, &raw));
  frame[10] ^= 0x02U;
  send();
  frame[10] ^= 0x02U;
  TEST_ASSERT_EQUAL(0U, raw.calls);
  payload[info.len - 1U] = 77;  // Last byte of second estimate or alignment padding.
#if CONFIG_SOC_WIFI_HE_SUPPORT
  info.rx_ctrl.he_siga1 = 0x17006485U;
  info.rx_ctrl.he_siga2 = 0x4321U;
#endif
  send();
  TEST_ASSERT_EQUAL(1U, raw.calls);
  TEST_ASSERT_EQUAL(info.len, raw.bytes.size());
  TEST_ASSERT_EQUAL(0, std::memcmp(payload, raw.bytes.data(), info.len));
  TEST_ASSERT_EQUAL(2U, raw.meta.stbc);
  // Neither duplicate RX timestamps nor raw collection should feed the detector.
  g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
  TEST_ASSERT_EQUAL(1U, raw.calls);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  TEST_ASSERT_EQUAL(RAW_CSI_LAYOUT_HT40_COMPACT, raw.meta.layout);
  TEST_ASSERT_EQUAL(2U, raw.meta.estimate_count);
  TEST_ASSERT_EQUAL(HT40_COMPACT_CSI_LEN, raw.meta.estimate_bytes);
  TEST_ASSERT_EQUAL(HT40_COMPACT_CSI_LEN, raw.meta.estimate2_offset);
  TEST_ASSERT_EQUAL(0x17006485U, raw.meta.sig1);
  TEST_ASSERT_EQUAL(0x4321U, raw.meta.sig2);
  TEST_ASSERT_EQUAL(RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING, raw.smoothing_flags);
  TEST_ASSERT_EQUAL(5U, raw.meta.mcs);
  info.rx_ctrl.he_siga1 = 0x07006485U;
  send();
  TEST_ASSERT_EQUAL(0U, raw.meta.stbc);  // Two estimates contradict the SIG.
  info.len = kHt40FrameLen;
  info.rx_ctrl.he_siga1 = 0x07000085U;  // High smoothing bit, but zero HT length.
  send();
  TEST_ASSERT_EQUAL(0U, raw.smoothing_flags);
  TEST_ASSERT_EQUAL(0x07000085U, raw.meta.sig1);
  TEST_ASSERT_EQUAL(0x4321U, raw.meta.sig2);
  info.rx_ctrl.he_siga1 = 0x07006485U;
  send();
  TEST_ASSERT_EQUAL(1U, raw.meta.stbc);
  TEST_ASSERT_EQUAL(0U, raw.meta.estimate2_offset);
  TEST_ASSERT_EQUAL(1U, raw.meta.estimate_count);
#if CONFIG_IDF_TARGET_ESP32C6
  std::memset(payload, 0, sizeof(payload));
  for (size_t i = 2U; i <= 58U; ++i) {
    payload[2U * i] = 22;
    payload[2U * (128U - i)] = -128;
  }
  info.len = sizeof(payload);
  info.rx_ctrl.he_siga1 |= 1U << 28U;
  payload[511] = 99;
  send();
  TEST_ASSERT_EQUAL(RAW_CSI_LAYOUT_HT40_CLASSIC, raw.meta.layout);
  TEST_ASSERT_EQUAL(256U, raw.meta.estimate2_offset);
  TEST_ASSERT_EQUAL(512U, raw.bytes.size());
  TEST_ASSERT_EQUAL(99, raw.bytes.back());
  std::rotate(payload, payload + 128U, payload + 256U);
  send();
  TEST_ASSERT_EQUAL(RAW_CSI_LAYOUT_HT40_CENTERED, raw.meta.layout);
  TEST_ASSERT_EQUAL(0, std::memcmp(payload, raw.bytes.data(), info.len));
#endif
#else
  TEST_ASSERT_EQUAL(RAW_CSI_LAYOUT_HT40_CLASSIC_STBC, raw.meta.layout);
  TEST_ASSERT_EQUAL(1U, raw.meta.estimate_count);
  TEST_ASSERT_EQUAL(242U, raw.meta.estimate_bytes);
  TEST_ASSERT_EQUAL(0U, raw.meta.estimate2_offset);
  info.rx_ctrl.stbc = 0U;
  info.len = kHt40FrameLen;
  send();
  TEST_ASSERT_EQUAL(RAW_CSI_LAYOUT_HT40_CLASSIC, raw.meta.layout);
  TEST_ASSERT_EQUAL(1U, raw.meta.stbc);
  TEST_ASSERT_EQUAL(HT40_FULL_CSI_LEN, raw.meta.estimate_bytes);
#endif
  TEST_ASSERT_EQUAL(2U, seen);
  pipeline.stop_raw_capture();
  send();
  pipeline.flush_pending_candidate();
  TEST_ASSERT_EQUAL(3U, seen);

  // Use two projected tones and exercise the real capture, queue, and sampler.
  std::vector<int8_t> first;
  pipeline.set_packet_interceptor([](void *ctx, const int8_t *grid, size_t, int8_t, bool, uint32_t, bool) {
    static_cast<std::vector<int8_t> *>(ctx)->push_back(grid[8]);
    return false;
  }, &first);
  info.first_word_invalid = false;
  set_ht40_frame(info, payload, channel);
  size_t offset = kFirstToneOffset;
  const auto set_flags = [&](bool smoothing, bool stbc = false) {
    offset = stbc ? kFirstStbcToneOffset : kFirstToneOffset;
#if CONFIG_SOC_WIFI_HE_SUPPORT
    info.rx_ctrl.he_siga1 = 0x06005683U | (smoothing ? 1U << 24U : 0U) | (stbc ? 1U << 28U : 0U);
    info.len = stbc ? 2U * kHt40FrameLen : kHt40FrameLen;
#else
    info.rx_ctrl.smoothing = smoothing;
    info.rx_ctrl.stbc = stbc;
    info.len = stbc ? HT40_CLASSIC_STBC_LEN : kHt40FrameLen;
#endif
  };
  const auto tone_pair = [&](int8_t a, int8_t b) {
    std::memset(payload, 0, sizeof(payload));
    payload[offset] = payload[offset + 2U] = a;
    payload[offset + 4U] = payload[offset + 6U] = b;
    send();
  };
  const auto stable = [&]() {
    set_flags(true);
    for (unsigned i = 0; i < 160; ++i) tone_pair(50, 20);
    set_flags(false);
  };
  const auto low = [&]() {
    const auto count = first.size();
    tone_pair(20, 60);
    pipeline.flush_pending_candidate();
    TEST_ASSERT_TRUE(first.size() > count);
    TEST_ASSERT_EQUAL(20, payload[offset]);
    return static_cast<int>(first.back());
  };
  stable();
  TEST_ASSERT_EQUAL(50, low());
  // STBC must stop an active correction, including for the next single estimate.
  set_flags(false, true);
  TEST_ASSERT_EQUAL(20, low());
  set_flags(false);
  TEST_ASSERT_EQUAL(20, low());
  stable();
#if CONFIG_SOC_WIFI_HE_SUPPORT
  // Invalid estimates never reach sensing. A valid estimate with an
  // inconsistent HT-SIG (zero length) reaches it without correction.
  const auto rejected = pipeline.capture_filtered_packets_total();
  info.rx_ctrl.rx_channel_estimate_info_vld = 0U;
  tone_pair(20, 60);
  TEST_ASSERT_EQUAL(rejected + 1U, pipeline.capture_filtered_packets_total());
  info.rx_ctrl.rx_channel_estimate_info_vld = 1U;
  info.rx_ctrl.he_siga1 = 0x06000083U;
#else
  info.rx_ctrl.mcs = 8U;  // Outside the single-stream range.
#endif
  TEST_ASSERT_EQUAL(20, low());
#if !CONFIG_SOC_WIFI_HE_SUPPORT
  info.rx_ctrl.mcs = 0U;
#endif
  stable();
  pipeline.clear_detector_buffer();
  TEST_ASSERT_EQUAL(20, low());

  // Switching to raw collection at the edge preserves the V8 grid and V9 bytes.
  stable();
  std::vector<uint8_t> raw_flags;
  const auto capture_edge = [](void *ctx, const RawCsiPacketView &packet) {
    auto &flags = *static_cast<std::vector<uint8_t> *>(ctx);
    TEST_ASSERT_EQUAL(20, packet.csi[8]);
    TEST_ASSERT_EQUAL(60, packet.csi[10]);
    TEST_ASSERT_EQUAL(20, packet.driver_csi[kFirstToneOffset]);
    TEST_ASSERT_EQUAL(60, packet.driver_csi[kFirstToneOffset + 4U]);
#if CONFIG_SOC_WIFI_HE_SUPPORT
    TEST_ASSERT_EQUAL(flags.empty() ? 0x06005683U : 0x07005683U, packet.driver_metadata.sig1);
    TEST_ASSERT_EQUAL(0x4321U, packet.driver_metadata.sig2);
#else
    TEST_ASSERT_EQUAL(0U, packet.driver_metadata.sig1);
    TEST_ASSERT_EQUAL(0U, packet.driver_metadata.sig2);
#endif
    flags.push_back(packet.record_flags & (RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING));
    return true;
  };
  TEST_ASSERT_TRUE(pipeline.start_raw_capture(capture_edge, &raw_flags));
  tone_pair(20, 60);
  set_flags(true);
  tone_pair(20, 60);
  TEST_ASSERT_EQUAL(2U, raw_flags.size());
  TEST_ASSERT_EQUAL(RAW_CSI_FLAG_HT_SMOOTHING_VALID, raw_flags[0]);
  TEST_ASSERT_EQUAL(RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING, raw_flags[1]);
  pipeline.stop_raw_capture();
  // Mirror the startup calibration interceptor. Both samples have the same
  // rounded byte, but the selected half step must survive the next callback.
  struct Calibration {
    HighAccuracyDetector *detector;
    std::vector<float> values;
  } probe{&detector, {}};
  pipeline.set_packet_interceptor([](void *ctx, const int8_t *grid, size_t len, int8_t, bool, uint32_t, bool) {
    auto &calibration = *static_cast<Calibration *>(ctx);
    TEST_ASSERT_EQUAL(1, grid[8]);
    PacketAmplitudes amplitudes{};
    calibration.detector->request_packet_amplitudes(amplitudes);
    calibration.detector->process_packet(grid, len);
    calibration.values.push_back(amplitudes.tones[4]);
    return true;
  }, &probe);
  std::memset(payload, 0, sizeof(payload));
  payload[offset] = 1;
  send();
  payload[offset + 2U] = 1;
  send();
  pipeline.flush_pending_candidate();
  TEST_ASSERT_EQUAL(2U, probe.values.size());
  TEST_ASSERT_EQUAL_FLOAT(0.5f, probe.values[0]);
  TEST_ASSERT_EQUAL_FLOAT(1.0f, probe.values[1]);
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.disable());
}

void test_ht40_pipeline_requires_negotiated_ap_downlink_and_valid_layout(void) {
  if (HT40_PAIRS_2G_ENABLED) check_ht40_pipeline(6U);
  if (HT40_PAIRS_5G_ENABLED) check_ht40_pipeline(64U);
}

#if CONFIG_SOC_WIFI_HE_SUPPORT
void test_raw_ht20_on_he_reports_only_verified_smoothing_and_preserves_sig(void) {
  esp_wifi_mock_reset();
  esp_timer_mock::reset();
  HighAccuracyDetector detector;
  CsiPipeline pipeline;
  pipeline.init(&detector);
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.enable({}, CsiCaptureProfile::HT20));
  struct Capture {
    uint32_t sig1{};
    uint16_t sig2{};
    uint8_t smoothing_flags{};
    unsigned calls{};
  } capture;
  TEST_ASSERT_TRUE(pipeline.start_raw_capture([](void *ctx, const RawCsiPacketView &packet) {
    auto &last = *static_cast<Capture *>(ctx);
    last.sig1 = packet.driver_metadata.sig1;
    last.sig2 = packet.driver_metadata.sig2;
    last.smoothing_flags = packet.record_flags & (RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING);
    ++last.calls;
    return true;
  }, &capture));
  int8_t payload[HT20_CSI_LEN_SHORT]{};
  wifi_csi_info_t info{};
  info.buf = payload;
  info.len = sizeof(payload);
  info.rx_ctrl.channel = 6U;
  info.rx_ctrl.cur_bb_format = RX_BB_FORMAT_HT;
  info.rx_ctrl.rx_channel_estimate_info_vld = 1U;
  info.rx_ctrl.he_siga2 = 0x1234U;
  const auto check = [&](uint32_t sig, uint8_t expected) {
    const unsigned before = capture.calls;
    info.rx_ctrl.he_siga1 = sig;
    info.rx_ctrl.timestamp += 10000U;
    ++info.rx_seq;
    g_esp_wifi_mock.csi_callback(g_esp_wifi_mock.csi_callback_context, &info);
    TEST_ASSERT_EQUAL(before + 1U, capture.calls);
    TEST_ASSERT_EQUAL(sig, capture.sig1);
    TEST_ASSERT_EQUAL(0x1234U, capture.sig2);
    TEST_ASSERT_EQUAL(expected, capture.smoothing_flags);
  };
  check(0x07006405U, RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING);
  check(0x06006405U, RAW_CSI_FLAG_HT_SMOOTHING_VALID);
  check(0x07000005U, 0U);  // Zero HT length.
  check(0x03006405U, 0U);  // Missing reserved bit.
  check(0x07006408U, 0U);  // Unsupported MCS.
  check(0x27006405U, 0U);  // Unsupported STBC field.
  check(0x07006485U, 0U);  // HT40 indication on HT20 capture.
  TEST_ASSERT_EQUAL(ESP_OK, pipeline.disable());
}
#endif

#if !CONFIG_SOC_WIFI_SUPPORT_5G
void test_single_band_ht40_requests_11n_at_40_mhz(void) {
  esp_event_mock_reset();
  esp_netif_mock_reset();
  esp_wifi_mock_reset();
  WiFiLifecycleManager manager;
  g_esp_wifi_mock.bandwidth = WIFI_BW_HT20;
  TEST_ASSERT_EQUAL(ESP_OK, manager.register_handlers([](const esp_netif_ip_info_t &) {}, []() {}));
  esp_event_mock_emit(WIFI_EVENT, WIFI_EVENT_STA_START, nullptr);
  TEST_ASSERT_EQUAL(WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N,
                    g_esp_wifi_mock.last_protocol_bitmap);
  TEST_ASSERT_EQUAL(1, g_esp_wifi_mock.set_bandwidth_call_count);
  TEST_ASSERT_EQUAL(WIFI_BW_HT40, g_esp_wifi_mock.last_bandwidth);
  TEST_ASSERT_EQUAL(0, g_esp_wifi_mock.set_promiscuous_call_count);
  manager.unregister_handlers();
}
#endif

void test_ht40_runtime_advertises_raw_collection_but_requires_association(void) {
  esp_event_mock_reset();
  esp_netif_mock_reset();
  esp_wifi_mock_reset();
  nvs_mock_reset();
  espectre::test::FakeCsiTrafficGenerator generator;
  espectre::test::FakeCsiTrafficIngress ingress;
  EspIdfRuntime runtime(RuntimeConfig{}, generator, ingress);
  TEST_ASSERT_TRUE(runtime.setup());
  TEST_ASSERT_TRUE(runtime.get_capabilities().supports_raw_csi);
  TEST_ASSERT_FALSE(runtime.start_raw_collection([](void *, const RawCsiPacketView &) { return true; }, nullptr));
  runtime.shutdown();
}
#endif

void test_raw_csi_provenance_requires_local_unicast_and_the_associated_transmitter(void) {
  auto frame = radio_frame();
  auto info = radio_info(frame);
  TEST_ASSERT_EQUAL(2U, raw_csi_source_v9(info, kLocalMac, nullptr));
  frame[0] = 0x08U;
  frame[1] = 0x02U;
  TEST_ASSERT_EQUAL(1U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
  TEST_ASSERT_EQUAL(0U, raw_csi_source_v9(info, kLocalMac, nullptr));
  frame[10] ^= 0x02U;
  TEST_ASSERT_EQUAL(0U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
  frame[10] ^= 0x02U;
  frame[1] ^= 0x03U;  // Uplink instead of downlink.
  TEST_ASSERT_EQUAL(4U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
  frame[1] ^= 0x03U;
  std::memcpy(frame.data() + 4U, kMulticastMac, 6U);
  TEST_ASSERT_EQUAL(4U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
  uint8_t ack[10] = {0xD4U};
  std::memcpy(ack + 4U, kLocalMac, 6U);
  info = local_ack_info(ack);
  TEST_ASSERT_EQUAL(3U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
  info.rx_ctrl.sig_len = 13U;
  TEST_ASSERT_EQUAL(0U, raw_csi_source_v9(info, kLocalMac, kOtherMac));
}

#if CONFIG_SOC_WIFI_HE_SUPPORT
void test_raw_csi_ht_and_vht_require_matching_sig_and_estimate_evidence(void) {
  int8_t payload[228]{};
  wifi_csi_info_t info{};
  info.buf = payload;
  info.len = sizeof(payload);
  auto &rx = info.rx_ctrl;
  rx.rx_channel_estimate_info_vld = 1U;
  rx.rx_channel_estimate_len = 228U;
  rx.he_siga2 = 0x1234U;
  // HT-SIG for a 100-byte payload or VHT-SIG-A SU, both MCS 5 at 20 MHz.
  struct SigCase {
    RawCsiPhyMode phy{};
    uint8_t format{}, channel{}, band{};
    uint32_t single{}, dual{}, width_mask{}, reserved_mask{}, unsupported_mask{}, inconsistent_mask{};
  };
  constexpr SigCase cases[] = {
      {RawCsiPhyMode::HT, RX_BB_FORMAT_HT, 6U, 2U, 0x07006405U, 0x17006405U,
       0x80U, 0x04000000U, 0x20000000U, 0x6400U},
#if CONFIG_IDF_TARGET_ESP32C5
      {RawCsiPhyMode::VHT, RX_BB_FORMAT_VHT, 44U, 5U, 0x50800004U, 0x5080040CU,
       1U, 0x00800000U, 0x10U, 0x400U},
#endif
  };
  for (const auto &sample : cases) {
    rx.cur_bb_format = sample.format;
    rx.channel = sample.channel;
    const uint32_t dual = sample.dual;
    const auto metadata = [&](uint32_t sig, uint8_t count = 2U) {
      rx.he_siga1 = sig;
      info.len = count * 114U;
      return raw_csi_metadata_v9(info, sample.phy, 3U, 1U, 1U, 114U, count);
    };
    const auto smoothing = [&](const RawCsiMetadataV9 &meta) {
      return raw_ht_smoothing_flags_v9(sample.phy, RawCsiChannelWidth::MHZ_20, meta);
    };
    const uint8_t high = sample.phy == RawCsiPhyMode::HT
                             ? RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING : 0U;
    const auto record = metadata(dual);
    TEST_ASSERT_EQUAL(2U, record.stbc);
    TEST_ASSERT_EQUAL(1U, record.stbc_raw);
    TEST_ASSERT_EQUAL(sample.band, record.band);
    TEST_ASSERT_EQUAL(5U, record.mcs);
    TEST_ASSERT_EQUAL(7U, record.rx_flags);
    TEST_ASSERT_EQUAL(dual, record.sig1);
    TEST_ASSERT_EQUAL(0x1234U, record.sig2);
    TEST_ASSERT_EQUAL(228U, record.rx_estimate_len);
    TEST_ASSERT_EQUAL(high, smoothing(record));
    TEST_ASSERT_EQUAL(0U, smoothing(metadata(0U)));
    if (sample.phy == RawCsiPhyMode::HT) {
      // The SIG, estimate validity, and RX end check are all needed.
      for (const uint8_t missing : {1U, 2U, 4U}) {
        auto incomplete = record;
        incomplete.rx_flags &= ~missing;
        TEST_ASSERT_EQUAL(0U, smoothing(incomplete));
      }
      TEST_ASSERT_EQUAL(0U, raw_ht_smoothing_flags_v9(sample.phy, RawCsiChannelWidth::MHZ_40, record));
      TEST_ASSERT_EQUAL(0U, raw_ht_smoothing_flags_v9(sample.phy, RawCsiChannelWidth::UNKNOWN, record));
      TEST_ASSERT_EQUAL(0U, raw_ht_smoothing_flags_v9(RawCsiPhyMode::LEGACY, RawCsiChannelWidth::MHZ_20, record));
      TEST_ASSERT_EQUAL(0U, raw_ht_smoothing_flags_v9(RawCsiPhyMode::VHT, RawCsiChannelWidth::MHZ_20, record));
    }
    TEST_ASSERT_EQUAL(1U, metadata(sample.single, 1U).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(dual, 1U).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(sample.single).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(0U).stbc);
    TEST_ASSERT_EQUAL(255U, metadata(0U).stbc_raw);
    TEST_ASSERT_EQUAL(0U, metadata(dual | sample.width_mask).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(dual ^ sample.reserved_mask).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(dual | sample.unsupported_mask).stbc);
    TEST_ASSERT_EQUAL(0U, metadata(dual ^ sample.inconsistent_mask).stbc);
    rx.rxend_state = 1U;
    TEST_ASSERT_EQUAL(0U, metadata(dual).stbc);
    rx.rxend_state = 0U;
    rx.rx_channel_estimate_info_vld = 0U;
    TEST_ASSERT_EQUAL(0U, metadata(dual).stbc);
    rx.rx_channel_estimate_info_vld = 1U;
#if CONFIG_IDF_TARGET_ESP32C5
    // Forced LLTF returns one estimate, independent of the PPDU's STBC bit.
    for (const uint8_t packing : {1U, 2U}) {
      const auto forced = [&](uint32_t sig) {
        rx.he_siga1 = sig;
        info.len = packing == 1U ? 106U : 108U;
        return raw_csi_metadata_v9(info, sample.phy, packing == 1U ? 4U : 5U, 1U, packing,
                                   packing == 1U ? 106U : 104U, 1U, true);
      };
      TEST_ASSERT_EQUAL(2U, forced(dual).stbc);
      TEST_ASSERT_EQUAL(1U, forced(dual).stbc_raw);
      TEST_ASSERT_EQUAL(1U, forced(sample.single).stbc);
      TEST_ASSERT_EQUAL(high, smoothing(forced(dual)));
      TEST_ASSERT_EQUAL(high, smoothing(forced(sample.single)));
      TEST_ASSERT_EQUAL(0U, smoothing(forced(dual | sample.width_mask)));
      if (sample.phy == RawCsiPhyMode::HT) {
        TEST_ASSERT_EQUAL(RAW_CSI_FLAG_HT_SMOOTHING_VALID, smoothing(forced(sample.single & ~(1U << 24U))));
      }
      TEST_ASSERT_EQUAL(0U, forced(dual | sample.width_mask).stbc);
      TEST_ASSERT_EQUAL(0U, forced(0U).stbc);
    }
#endif
  }
#if !CONFIG_IDF_TARGET_ESP32C5
  rx.cur_bb_format = RX_BB_FORMAT_VHT;
  rx.he_siga1 = 0x5080040CU;
  const auto unsupported = raw_csi_metadata_v9(info, RawCsiPhyMode::VHT, 3U, 1U, 1U, 114U, 2U);
  TEST_ASSERT_EQUAL(0U, unsupported.stbc);
  TEST_ASSERT_EQUAL(255U, unsupported.stbc_raw);
#endif
  rx.cur_bb_format = RX_BB_FORMAT_11G;
  info.len = 108U;
  const auto legacy = raw_csi_metadata_v9(info, RawCsiPhyMode::LEGACY, 5U, 3U, 2U, 104U);
  TEST_ASSERT_EQUAL(0U, raw_ht_smoothing_flags_v9(RawCsiPhyMode::LEGACY, RawCsiChannelWidth::MHZ_20, legacy));
  TEST_ASSERT_EQUAL(0U, legacy.stbc);
  TEST_ASSERT_EQUAL(255U, legacy.stbc_raw);
  TEST_ASSERT_EQUAL(255U, legacy.mcs);
  TEST_ASSERT_EQUAL(12U, legacy.precision);
  TEST_ASSERT_EQUAL(104U, legacy.estimate_bytes);
  TEST_ASSERT_EQUAL(0U, legacy.estimate2_offset);
}
#endif

void test_local_ack_requires_lltf20_and_a_generator_credit_in_every_traffic_mode(void) {
  uint8_t header[10] = {0xD4U, 0U, 0U, 0U};
  std::memcpy(header + 4U, kLocalMac, 6U);
  const wifi_csi_info_t info = local_ack_info(header);

  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS,
                          TrafficGeneratorMode::DNS_TCP, TrafficGeneratorMode::EXTERNAL_HOST,
                          TrafficGeneratorMode::WIFI_RAW}) {
    const auto config = filter(mode);
    CsiAckCredit credit;
    // An ACK for the device's own traffic, such as the CSI stream, carries no credit.
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::LLTF20, credit));
    for (const auto profile : {CsiCaptureProfile::HT20, CsiCaptureProfile::VHT20}) {
      credit.arm(kNowUs);
      TEST_ASSERT_FALSE(matches_once(&info, config, profile, credit));
    }
    credit.arm(kNowUs);
    TEST_ASSERT_TRUE(matches_once(&info, config, CsiCaptureProfile::LLTF20, credit));
  }
}

void test_ack_credit_admits_one_ack_per_arm_within_its_window(void) {
  CsiAckCredit credit;
  TEST_ASSERT_FALSE(credit.consume(kNowUs));
  credit.arm(kNowUs);
  TEST_ASSERT_TRUE(credit.consume(kNowUs + CsiAckCredit::kWindowUs));
  TEST_ASSERT_FALSE(credit.consume(kNowUs + CsiAckCredit::kWindowUs));

  credit.arm(kNowUs);
  TEST_ASSERT_FALSE(credit.consume(kNowUs + CsiAckCredit::kWindowUs + 1U));
  TEST_ASSERT_FALSE(credit.consume(kNowUs - 1U));  // Read before the arm.
  credit.clear();
  TEST_ASSERT_FALSE(credit.consume(kNowUs));

  credit.arm(0U);
  TEST_ASSERT_TRUE(credit.consume(1U));
  credit.arm(0xFFFFFFF0U);
  TEST_ASSERT_TRUE(credit.consume(0x10U));  // The timer wraps between arm and ACK.
}

void test_retransmission_of_the_last_admitted_frame_is_dropped(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  const auto payload = udp_frame(kLocal, 5555U);
  uint8_t header[24] = {0x88U, 0x02U};
  wifi_csi_info_t info = csi_info(payload);
  info.hdr = header;
  info.rx_seq = 100U;
  std::memcpy(info.mac, kOtherMac, 6U);
  CsiAckCredit credit;
  CsiRetransmissionFilter retransmissions;
  const auto accepted = [&]() {
    return csi_frame_matches_traffic(&info, config, CsiCaptureProfile::HT20, kNowUs, credit,
                                     retransmissions);
  };

  // A retry is the only copy when the original never decoded.
  header[1] |= 0x08U;
  TEST_ASSERT_TRUE(accepted());
  TEST_ASSERT_FALSE(accepted());
  header[1] &= static_cast<uint8_t>(~0x08U);
  TEST_ASSERT_TRUE(accepted());  // Without the retry bit, a repeated number is a new frame.
  header[1] |= 0x08U;
  TEST_ASSERT_FALSE(accepted());
  info.rx_seq = 101U;
  TEST_ASSERT_TRUE(accepted());
  // Same number and transmitter but another length: a frame from another TID.
  info.rx_ctrl.sig_len = 120U;
  TEST_ASSERT_TRUE(accepted());
  TEST_ASSERT_FALSE(accepted());
  std::memcpy(info.mac, kMulticastMac, 6U);
  TEST_ASSERT_TRUE(accepted());  // Same number from another transmitter.

  // Rejected traffic never becomes the frame that later retries are compared to.
  auto other_port = udp_frame(kLocal, 5556U);
  info.payload = other_port.data();
  info.rx_seq = 102U;
  TEST_ASSERT_FALSE(accepted());
  info.payload = const_cast<uint8_t *>(payload.data());
  TEST_ASSERT_TRUE(accepted());
}

void test_lltf20_rejects_ack_without_valid_local_receiver_or_header(void) {
  auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  uint8_t header[10] = {0xD4U, 0U, 0U, 0U};
  std::memcpy(header + 4U, kLocalMac, 6U);
  wifi_csi_info_t info = local_ack_info(header);
  const auto accepted = [&]() {
    CsiAckCredit credit;
    credit.arm(kNowUs);
    return matches_once(&info, config, CsiCaptureProfile::LLTF20, credit);
  };
  TEST_ASSERT_TRUE(accepted());
  std::memcpy(header + 4U, kOtherMac, 6U);
  std::memcpy(info.dmac, kLocalMac, 6U);
  TEST_ASSERT_FALSE(accepted());
  std::memcpy(header + 4U, kLocalMac, 6U);
  std::memset(config.local_mac_addr, 0, 6U);
  TEST_ASSERT_FALSE(accepted());
  std::memcpy(config.local_mac_addr, kMulticastMac, 6U);
  std::memcpy(header + 4U, kMulticastMac, 6U);
  TEST_ASSERT_FALSE(accepted());
  std::memcpy(config.local_mac_addr, kLocalMac, 6U);
  std::memcpy(header + 4U, kLocalMac, 6U);
  for (const uint8_t control : {0xC4U, 0x94U, 0x80U, 0x08U, 0xD5U}) {
    header[0] = control;  // CTS, Block ACK, beacon, data, and invalid version.
    TEST_ASSERT_FALSE(accepted());
  }
  header[0] = 0xD4U;
  header[1] = 0x01U;
  TEST_ASSERT_FALSE(accepted());
  header[1] = 0U;
  for (const uint16_t length : {0U, 9U, 13U, 15U}) {
    info.rx_ctrl.sig_len = length;
    TEST_ASSERT_FALSE(accepted());
  }
  info.rx_ctrl.sig_len = sizeof(header) + 4U;
  info.rx_ctrl.rx_state = 1U;
  TEST_ASSERT_FALSE(accepted());
  info.rx_ctrl.rx_state = 0U;
  info.hdr = nullptr;
  TEST_ASSERT_FALSE(accepted());
  TEST_ASSERT_FALSE(matches_once(nullptr, config, CsiCaptureProfile::LLTF20));
}

void test_lltf20_preserves_ip_traffic_provenance_filter(void) {
  const auto config = filter(TrafficGeneratorMode::DNS_TCP);
  const auto reply = dns_tcp_reply(true);
  const auto tcp_ack = dns_tcp_reply(false);
  const auto unrelated = ping_reply(kGateway, 0x1234U);
  for (const auto *payload : {&reply, &tcp_ack, &unrelated}) {
    const auto info = csi_info(*payload);
    TEST_ASSERT_EQUAL(payload == &reply, matches_once(&info, config, CsiCaptureProfile::LLTF20));
  }
}

void test_external_accepts_only_canonical_unicast_and_multicast_marker(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  const auto unicast = udp_frame(kLocal, 5555U);
  const auto multicast = udp_frame(kMulticast, 5555U);
  TEST_ASSERT_TRUE(matches(unicast, config));
  TEST_ASSERT_TRUE(matches(multicast, config, kMulticastMac));

  const auto wrong_marker = udp_frame(kLocal, 5555U, {'.'});
  const auto truncated_marker = udp_frame(kLocal, 5555U, {0xF0U, 0x9FU, 0x91U});
  const auto malformed_marker = udp_frame(kLocal, 5555U, {0xF0U, 0x28U, 0x8CU, 0xBCU});
  auto marker_with_trailing_byte = canonical_marker();
  marker_with_trailing_byte.push_back('x');
  const auto oversized_marker = udp_frame(kLocal, 5555U, marker_with_trailing_byte);
  const auto wrong_port = udp_frame(kLocal, 5556U);
  const auto wrong_device = udp_frame(kOther, 5555U);
  TEST_ASSERT_FALSE(matches(wrong_marker, config));
  TEST_ASSERT_FALSE(matches(truncated_marker, config));
  TEST_ASSERT_FALSE(matches(malformed_marker, config));
  TEST_ASSERT_FALSE(matches(oversized_marker, config));
  TEST_ASSERT_FALSE(matches(wrong_port, config));
  TEST_ASSERT_FALSE(matches(wrong_device, config));
}

void test_external_rejects_other_mac_fragments_and_truncation(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  const auto valid = udp_frame(kLocal, 5555U);
  auto fragmented = valid;
  fragmented[8U + 6U] = 0x20U;
  auto truncated = valid;
  truncated.resize(20U);
  auto invalid_header = valid;
  invalid_header[8U] = 0x44U;
  auto incomplete_ip = valid;
  write_be16(incomplete_ip.data() + 8U + 2U,
             static_cast<uint16_t>(incomplete_ip.size()));
  TEST_ASSERT_FALSE(matches(valid, config, kOtherMac));
  TEST_ASSERT_FALSE(matches(fragmented, config));
  TEST_ASSERT_FALSE(matches(truncated, config));
  TEST_ASSERT_FALSE(matches(invalid_header, config));
  TEST_ASSERT_FALSE(matches(incomplete_ip, config));
  TEST_ASSERT_FALSE(matches(valid, config, kMulticastMac));
  TEST_ASSERT_FALSE(matches(udp_frame(kMulticast, 5555U), config, kOtherMac));
}

void test_external_accepts_multicast_to_local_mac_with_canonical_identity(void) {
  CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  const auto multicast = udp_frame(kMulticast, config.external_udp_port);
  TEST_ASSERT_TRUE(matches(multicast, config));
  TEST_ASSERT_FALSE(matches(multicast, config, kOtherMac));
  TEST_ASSERT_FALSE(matches(udp_frame(kMulticast, config.external_udp_port, {'.'}), config));
  TEST_ASSERT_FALSE(matches(udp_frame(kMulticast, config.external_udp_port + 1U), config));

  // Different multicast groups can map to the same Ethernet multicast MAC.
  const auto other_group = udp_frame(kMulticast ^ 0x01000000U, config.external_udp_port);
  TEST_ASSERT_FALSE(matches(other_group, config));
  TEST_ASSERT_FALSE(matches(other_group, config, kMulticastMac));

  config.multicast_ip_addr = 0U;
  TEST_ASSERT_FALSE(matches(multicast, config));
  TEST_ASSERT_FALSE(matches(multicast, config, kMulticastMac));
}

void test_external_rejects_udp_length_mismatch_and_data_after_marker(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  auto short_udp = udp_frame(kLocal, 5555U);
  write_be16(short_udp.data() + 8U + 20U + 4U, 8U);
  auto trailing = udp_frame(kLocal, 5555U);
  trailing.push_back('x');
  write_be16(trailing.data() + 8U + 2U,
             static_cast<uint16_t>(trailing.size() - 8U));
  TEST_ASSERT_FALSE(matches(short_udp, config));
  TEST_ASSERT_FALSE(matches(trailing, config));
}

void test_external_accepts_bounded_shifted_llc_frame(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  std::vector<uint8_t> shifted(31U, 0x48U);
  const auto valid = udp_frame(kLocal, 5555U);
  shifted.insert(shifted.end(), valid.begin(), valid.end());
  TEST_ASSERT_TRUE(matches(shifted, config));

  std::vector<uint8_t> beyond_scan(64U, 0x48U);
  beyond_scan.insert(beyond_scan.end(), valid.begin(), valid.end());
  TEST_ASSERT_FALSE(matches(beyond_scan, config));
}

void test_external_accepts_unicast_and_group_ping_requests(void) {
  CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_TRUE(matches(ping_request(kGateway), config));
  TEST_ASSERT_TRUE(matches(ping_request(kOther), config));

  // The configured group is accepted as delivered by the AP, and after an
  // AP converts it to unicast for this station.
  const auto group = ping_request(kOther, kMulticast);
  TEST_ASSERT_TRUE(matches(group, config, kMulticastMac));
  TEST_ASSERT_TRUE(matches(group, config));
  TEST_ASSERT_FALSE(matches(group, config, kOtherMac));
  TEST_ASSERT_FALSE(matches(ping_request(kOther, kMulticast ^ 0x01000000U), config, kMulticastMac));

  config.multicast_ip_addr = 0U;
  TEST_ASSERT_FALSE(matches(group, config, kMulticastMac));
  TEST_ASSERT_FALSE(matches(group, config));
}

void test_external_accepts_direct_null_and_espnow_without_ip_identity(void) {
  auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  config.local_ip_addr = 0U;
  for (bool espnow : {false, true}) {
    for (uint8_t version : {1U, 2U}) {
      auto frame = radio_frame(espnow, version);
      auto info = radio_info(frame);
      for (auto profile : {CsiCaptureProfile::HT20, CsiCaptureProfile::LLTF20}) {
        TEST_ASSERT_TRUE(matches_once(&info, config, profile));
        for (auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS,
                          TrafficGeneratorMode::DNS_TCP, TrafficGeneratorMode::WIFI_RAW}) {
          TEST_ASSERT_FALSE(matches_once(&info, filter(mode), profile));
        }
      }
    }
  }
}

void test_external_radio_requires_direct_local_unicast_and_valid_header(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  for (bool espnow : {false, true}) {
    const auto original = radio_frame(espnow);
    for (const auto &change : std::vector<std::pair<size_t, uint8_t>>{
             {0U, 0x08U}, {0U, 0xC8U}, {0U, 0xD1U}, {0U, 0xE0U}, {1U, 0x01U}, {1U, 0x02U},
             {1U, 0x04U}, {1U, 0x40U}, {1U, 0x80U}, {22U, 1U},
             {4U, 0xFFU}, {4U, kOtherMac[0]}, {10U, 0xFFU}}) {
      auto frame = original;
      frame[change.first] = change.second;
      auto info = radio_info(frame);
      TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    }
    for (const auto *source : {kLocalMac, kZeroMac}) {
      auto frame = original;
      std::memcpy(frame.data() + 10U, source, 6U);
      auto info = radio_info(frame);
      TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    }
    auto frame = original;
    auto info = radio_info(frame);
    info.dmac[0] ^= 2U;
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    info = radio_info(frame);
    info.rx_ctrl.rx_state = 1U;
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    info = radio_info(frame);
    info.hdr = nullptr;
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    info = radio_info(frame);
    info.rx_ctrl.sig_len = 27U;
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
    auto no_mac = config;
    std::memset(no_mac.local_mac_addr, 0, 6U);
    info = radio_info(frame);
    TEST_ASSERT_FALSE(matches_once(&info, no_mac, CsiCaptureProfile::HT20));
  }
}

void check_external_padded_null(CsiCaptureProfile profile) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  for (size_t length : {TRAFFIC_NULL_DATA_FRAME_SIZE + 1U,
                        TRAFFIC_NULL_DATA_PEER_FRAME_SIZE,
                        TRAFFIC_NULL_DATA_PEER_FRAME_SIZE + 1U}) {
    auto frame = radio_frame();
    frame.resize(length, 0U);
    for (bool matching_phy : {false, true}) {
      auto info = radio_info(frame);
#if CONFIG_SOC_WIFI_HE_SUPPORT
      info.rx_ctrl.cur_bb_format = matching_phy ? (profile == CsiCaptureProfile::VHT20 ? RX_BB_FORMAT_VHT : RX_BB_FORMAT_HT) : RX_BB_FORMAT_11G;
#else
      info.rx_ctrl.sig_mode = matching_phy ? 1U : 0U;
#endif
      TEST_ASSERT_EQUAL(matching_phy && length == TRAFFIC_NULL_DATA_PEER_FRAME_SIZE,
                        matches_once(&info, config, profile));
    }
  }
  auto frame = radio_frame();
  frame.resize(TRAFFIC_NULL_DATA_PEER_FRAME_SIZE, 0U);
  auto valid = radio_info(frame);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  valid.rx_ctrl.cur_bb_format = profile == CsiCaptureProfile::VHT20 ? RX_BB_FORMAT_VHT : RX_BB_FORMAT_HT;
#else
  valid.rx_ctrl.sig_mode = 1U;
#endif
  for (auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS,
                    TrafficGeneratorMode::DNS_TCP, TrafficGeneratorMode::WIFI_RAW}) {
    TEST_ASSERT_FALSE(matches_once(&valid, filter(mode), profile));
  }
  for (size_t i = TRAFFIC_NULL_DATA_FRAME_SIZE; i < frame.size(); ++i) {
    frame[i] = 1U;
    TEST_ASSERT_FALSE(matches_once(&valid, config, profile));
    frame[i] = 0U;
  }
  auto info = valid;
  info.payload_len = 1U;
  TEST_ASSERT_FALSE(matches_once(&info, config, profile));
  info = valid;
  info.payload = nullptr;
  TEST_ASSERT_FALSE(matches_once(&info, config, profile));
  info = valid;
  info.payload = frame.data();  // A driver exposing the MAC header must fail closed.
  TEST_ASSERT_FALSE(matches_once(&info, config, profile));
  info = valid;
  info.payload_len = frame.size();  // Some drivers include the MAC header in this length.
  TEST_ASSERT_TRUE(matches_once(&info, config, profile));
  info = valid;
#if CONFIG_SOC_WIFI_HE_SUPPORT
  info.rx_ctrl.second = 1U;
#else
  info.rx_ctrl.cwb = 1U;
#endif
  TEST_ASSERT_FALSE(matches_once(&info, config, profile));
  info = valid;
  info.dmac[0] ^= 2U;
  TEST_ASSERT_FALSE(matches_once(&info, config, profile));
  frame[1] = 1U;
  TEST_ASSERT_FALSE(matches_once(&valid, config, profile));
}

void test_external_padded_null_requires_ht20_or_vht20_and_exact_zero_padding(void) {
  check_external_padded_null(CsiCaptureProfile::HT20);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  check_external_padded_null(CsiCaptureProfile::VHT20);
#endif
}

void test_external_espnow_rejects_malformed_or_truncated_vendor_actions(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  const auto original = radio_frame(true);
  for (const auto &change : std::vector<std::pair<size_t, uint8_t>>{
           {0U, 126U}, {1U, 0U}, {8U, 220U}, {9U, 4U}, {9U, 255U},
           {10U, 0U}, {13U, 3U}, {14U, 0U}, {14U, 3U}, {14U, 0x11U}, {14U, 0x12U},
           {14U, 0x22U}}) {
    auto frame = original;
    frame[24U + change.first] = change.second;
    auto info = radio_info(frame);
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  }
  for (size_t length = 24U; length < original.size(); ++length) {
    auto frame = original;
    frame.resize(length);
    auto info = radio_info(frame);
    TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  }
  auto frame = original;
  auto info = radio_info(frame);
  info.payload = nullptr;
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  info = radio_info(frame);
  ++info.rx_ctrl.sig_len;
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  frame.push_back(0U);
  info = radio_info(frame);
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
}

void test_external_espnow_v2_accepts_multiple_complete_elements(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  auto frame = radio_frame(true, 2U);
  const std::vector<uint8_t> second(frame.begin() + 32U, frame.end());
  frame[38U] |= 0x10U;
  frame.insert(frame.end(), second.begin(), second.end());
  auto info = radio_info(frame);
  TEST_ASSERT_TRUE(matches_once(&info, config, CsiCaptureProfile::HT20));
  frame.back() = 0U;  // Application bytes are not interpreted as control messages.
  TEST_ASSERT_TRUE(matches_once(&info, config, CsiCaptureProfile::HT20));
  frame[38U] = 2U;  // A further element requires the v2 More Data bit.
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  frame[38U] = 0x12U;
  frame[46U] = 1U;  // Versions must not change within a v2 frame.
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
  frame[46U] = 2U;
  frame[40U] = 0U;
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));

  // The largest v2 frame carries 1470 data bytes: five 250-byte elements and
  // one 220-byte element. One more data byte exceeds the protocol limit.
  for (const size_t last_body : {220U, 221U}) {
    auto largest = radio_frame(true, 2U);
    largest.resize(32U);
    for (size_t element = 0U; element < 6U; ++element) {
      const size_t body = element < 5U ? 250U : last_body;
      const uint8_t control = element < 5U ? 0x12U : 0x02U;
      const uint8_t head[] = {221U, static_cast<uint8_t>(5U + body), 0x18U, 0xFEU, 0x34U, 4U,
                              control};
      largest.insert(largest.end(), std::begin(head), std::end(head));
      largest.insert(largest.end(), body, 0x5AU);
    }
    auto largest_info = radio_info(largest);
    TEST_ASSERT_EQUAL(last_body == 220U,
                      matches_once(&largest_info, config, CsiCaptureProfile::HT20));
  }
}

void test_external_espnow_bounds_driver_payload_length_by_mpdu_length(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  auto frame = radio_frame(true, 2U);
  auto info = radio_info(frame);
  // On an ESP32-S3 receiver, ESP-IDF 5.5.5 advertises the entire MPDU length
  // while payload points at the action body. The bytes after the real body are
  // not part of this frame.
  info.payload_len = info.rx_ctrl.sig_len;
  TEST_ASSERT_TRUE(matches_once(&info, config, CsiCaptureProfile::HT20));
  info.payload_len = static_cast<uint16_t>(frame.size() - 25U);
  TEST_ASSERT_FALSE(matches_once(&info, config, CsiCaptureProfile::HT20));
}

void test_external_radio_retries_are_counted_once_and_do_not_consume_ack_credit(void) {
  const auto config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  for (bool espnow : {false, true}) {
    auto frame = radio_frame(espnow);
    auto info = radio_info(frame);
    CsiRetransmissionFilter retransmissions;
    CsiAckCredit credit;
    credit.arm(kNowUs);
    TEST_ASSERT_TRUE(csi_frame_matches_traffic(&info, config, CsiCaptureProfile::LLTF20,
                                               kNowUs, credit, retransmissions));
    frame[1U] |= 0x08U;
    TEST_ASSERT_FALSE(csi_frame_matches_traffic(&info, config, CsiCaptureProfile::LLTF20,
                                                kNowUs, credit, retransmissions));
    ++info.rx_seq;
    TEST_ASSERT_TRUE(csi_frame_matches_traffic(&info, config, CsiCaptureProfile::LLTF20,
                                               kNowUs, credit, retransmissions));
    TEST_ASSERT_TRUE(credit.consume(kNowUs));
  }
}

void test_external_rejects_other_icmp_traffic(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::EXTERNAL_HOST);
  TEST_ASSERT_FALSE(matches(ping_reply(kOther, 0x4321U), config));
  TEST_ASSERT_FALSE(matches(ping_request(kOther, kLocal, 1U), config));
  TEST_ASSERT_FALSE(matches(ping_request(kOther, kOther), config));
  TEST_ASSERT_FALSE(matches(ping_request(kOther), config, kOtherMac));
  TEST_ASSERT_FALSE(matches(ping_request(kOther, kMulticast, 1U), config, kMulticastMac));
}

void test_internal_ping_requires_gateway_echo_reply_and_active_identifier(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::PING);
  const auto valid = ping_reply(kGateway, 0x1234U);
  const auto wrong_gateway = ping_reply(kOther, 0x1234U);
  const auto wrong_identifier = ping_reply(kGateway, 0x1235U);
  auto echo_request = valid;
  echo_request[8U + 20U] = 8U;
  TEST_ASSERT_TRUE(matches(valid, config));
  TEST_ASSERT_FALSE(matches(wrong_gateway, config));
  TEST_ASSERT_FALSE(matches(wrong_identifier, config));
  TEST_ASSERT_FALSE(matches(echo_request, config));
}

void test_internal_dns_requires_gateway_tcp_53_payload_and_rejects_ack_only(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::DNS_TCP);
  const auto valid = dns_tcp_reply(true);
  const auto ack_only = dns_tcp_reply(false);
  auto length_mismatch = dns_tcp_reply(true);
  length_mismatch[8U + 20U + 21U] = 11U;
  auto query = dns_tcp_reply(true);
  query[8U + 20U + 24U] = 0x01U;
  auto http = dns_tcp_reply(true);
  write_be16(http.data() + 8U + 20U, 80U);
  TEST_ASSERT_TRUE(matches(valid, config));
  TEST_ASSERT_FALSE(matches(ack_only, config));
  TEST_ASSERT_FALSE(matches(length_mismatch, config));
  TEST_ASSERT_FALSE(matches(query, config));
  TEST_ASSERT_FALSE(matches(http, config));
}

void test_internal_dns_udp_requires_gateway_udp_53_response(void) {
  const CsiFrameFilterConfig config = filter(TrafficGeneratorMode::DNS);
  const auto valid = dns_udp_reply();
  auto wrong_length = valid;
  write_be16(wrong_length.data() + 8U + 20U + 4U, 19U);
  auto query = valid;
  query[8U + 20U + 10U] = 0x01U;
  auto wrong_port = valid;
  write_be16(wrong_port.data() + 8U + 20U, 54U);
  auto wrong_gateway = valid;
  write_be32(wrong_gateway.data() + 8U + 12U, kOther);
  TEST_ASSERT_TRUE(matches(valid, config));
  TEST_ASSERT_FALSE(matches(wrong_length, config));
  TEST_ASSERT_FALSE(matches(query, config));
  TEST_ASSERT_FALSE(matches(wrong_port, config));
  TEST_ASSERT_FALSE(matches(wrong_gateway, config));
  TEST_ASSERT_FALSE(matches(dns_tcp_reply(true), config));
}

void test_internal_ip_modes_accept_only_the_configured_target(void) {
  for (const auto mode : {TrafficGeneratorMode::PING, TrafficGeneratorMode::DNS, TrafficGeneratorMode::DNS_TCP}) {
    auto config = filter(mode);
    auto reply = mode == TrafficGeneratorMode::PING ? ping_reply(kGateway, 0x1234U)
                 : mode == TrafficGeneratorMode::DNS ? dns_udp_reply() : dns_tcp_reply(true);
    config.internal_target_ip_addr = inet_addr("192.168.1.77");
    TEST_ASSERT_FALSE(matches(reply, config));
    write_be32(reply.data() + 8U + 12U, 0xC0A8014DU);
    TEST_ASSERT_TRUE(matches(reply, config));
    write_be32(reply.data() + 8U + 12U, kOther);
    TEST_ASSERT_FALSE(matches(reply, config));
  }
}

int main() {
  using namespace espectre::test;
  begin_suite();
  RUN_TEST(test_ht40_requires_opt_in_and_matching_rx_metadata);
#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  RUN_TEST(test_ht40_compensates_a_quiet_smoothing_edge_once);
  RUN_TEST(test_ht40_realigns_exact_pair_sums_and_clamps_to_their_range);
  RUN_TEST(test_ht40_history_survives_other_phys_but_resets_after_malformed_estimates);
  RUN_TEST(test_ht40_pipeline_requires_negotiated_ap_downlink_and_valid_layout);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  RUN_TEST(test_raw_ht20_on_he_reports_only_verified_smoothing_and_preserves_sig);
#endif
#if !CONFIG_SOC_WIFI_SUPPORT_5G
  RUN_TEST(test_single_band_ht40_requests_11n_at_40_mhz);
#endif
  RUN_TEST(test_ht40_runtime_advertises_raw_collection_but_requires_association);
#endif
  RUN_TEST(test_raw_csi_provenance_requires_local_unicast_and_the_associated_transmitter);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  RUN_TEST(test_raw_csi_ht_and_vht_require_matching_sig_and_estimate_evidence);
#endif
  RUN_TEST(test_local_ack_requires_lltf20_and_a_generator_credit_in_every_traffic_mode);
  RUN_TEST(test_ack_credit_admits_one_ack_per_arm_within_its_window);
  RUN_TEST(test_retransmission_of_the_last_admitted_frame_is_dropped);
  RUN_TEST(test_lltf20_rejects_ack_without_valid_local_receiver_or_header);
  RUN_TEST(test_lltf20_preserves_ip_traffic_provenance_filter);
  RUN_TEST(test_external_accepts_only_canonical_unicast_and_multicast_marker);
  RUN_TEST(test_external_rejects_other_mac_fragments_and_truncation);
  RUN_TEST(test_external_accepts_multicast_to_local_mac_with_canonical_identity);
  RUN_TEST(test_external_rejects_udp_length_mismatch_and_data_after_marker);
  RUN_TEST(test_external_accepts_bounded_shifted_llc_frame);
  RUN_TEST(test_external_accepts_unicast_and_group_ping_requests);
  RUN_TEST(test_external_accepts_direct_null_and_espnow_without_ip_identity);
  RUN_TEST(test_external_radio_requires_direct_local_unicast_and_valid_header);
  RUN_TEST(test_external_padded_null_requires_ht20_or_vht20_and_exact_zero_padding);
  RUN_TEST(test_external_espnow_rejects_malformed_or_truncated_vendor_actions);
  RUN_TEST(test_external_espnow_v2_accepts_multiple_complete_elements);
  RUN_TEST(test_external_espnow_bounds_driver_payload_length_by_mpdu_length);
  RUN_TEST(test_external_radio_retries_are_counted_once_and_do_not_consume_ack_credit);
  RUN_TEST(test_external_rejects_other_icmp_traffic);
  RUN_TEST(test_internal_ping_requires_gateway_echo_reply_and_active_identifier);
  RUN_TEST(test_internal_dns_requires_gateway_tcp_53_payload_and_rejects_ack_only);
  RUN_TEST(test_internal_dns_udp_requires_gateway_udp_53_response);
  RUN_TEST(test_internal_ip_modes_accept_only_the_configured_target);
  return end_suite();
}
