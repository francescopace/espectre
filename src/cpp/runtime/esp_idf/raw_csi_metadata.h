/*
 * ESPectre - Driver evidence for raw CSI records
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstdint>
#include <cstring>

#include "core/csi_types.h"
#include "csi_phy_filter.h"
#include "runtime/csi_raw_record.h"
#include "runtime/mac_address_helpers.h"

namespace espectre {

// Classify provenance independently of traffic admission. Address 2 identifies
// the transmitting radio even when the IP packet originated behind the AP.
inline uint8_t raw_csi_source_v9(const wifi_csi_info_t &info, const uint8_t *local_mac,
                                 const uint8_t *ap_bssid) {
  const uint8_t *header = info.hdr;
  if (header == nullptr || info.rx_ctrl.sig_len < 14U || is_zero_mac_address(local_mac) ||
      (local_mac[0] & 1U) != 0U || info.rx_ctrl.rx_state != 0U) return 0U;
  if (std::memcmp(header + 4U, local_mac, 6U) != 0) return 4U;
  const uint8_t ds = header[1] & 3U;
  if (header[0] == 0xD4U && ds == 0U && info.rx_ctrl.sig_len == 14U) return 3U;
  if (info.rx_ctrl.sig_len < 28U || std::memcmp(info.dmac, local_mac, 6U) != 0) return 0U;
  const uint8_t *transmitter = header + 10U;
  if ((transmitter[0] & 1U) != 0U || is_zero_mac_address(transmitter) ||
      std::memcmp(transmitter, local_mac, 6U) == 0) return 0U;
  if (ds == 2U && (header[0] == 0x08U || header[0] == 0x88U)) {
    // A missing snapshot or a roam cannot establish which AP sent this frame.
    return ap_bssid != nullptr && std::memcmp(transmitter, ap_bssid, 6U) == 0 ? 1U : 0U;
  }
  if (ds == 0U && (header[0] == 0x48U || header[0] == 0xD0U) &&
      std::memcmp(transmitter, info.mac, 6U) == 0) return 2U;
  return 4U;
}

// Preserve the original SIG fields even when their interpretation is uncertain.
// The HT and VHT bit positions follow ESP-IDF's esp_wifi_htsig_t and
// esp_wifi_vht_siga1_t. Do not depend on private headers or bitfield casts.
inline RawCsiMetadataV9 raw_csi_metadata_v9(const wifi_csi_info_t &info, RawCsiPhyMode phy,
                                            uint8_t layout, uint8_t source, uint8_t packing = 1U,
                                            uint16_t estimate_bytes = 0U, uint8_t estimate_count = 1U,
                                            bool forced_lltf = false) {
  const auto &rx = info.rx_ctrl;
  RawCsiMetadataV9 result{};
  result.band = rx.channel == 0U ? 0U : (rx.channel <= 14U ? 2U : 5U);
  result.precision = packing == 2U ? 12U : 8U;
  result.packing = packing;
  result.layout = layout;
  result.estimate_count = estimate_count;
  result.source = source;
  result.mcs = 255U;
  result.stbc_raw = 255U;
  result.rate = rx.rate;
  result.estimate_bytes = estimate_bytes == 0U ? info.len : estimate_bytes;
  result.estimate2_offset = estimate_count == 2U ? result.estimate_bytes : 0U;

  const bool ht = phy == RawCsiPhyMode::HT && csi_rx_is_ht20_sensing(rx);
#if CONFIG_SOC_WIFI_HE_SUPPORT
  result.rx_flags = 4U;
  if (rx.rx_channel_estimate_info_vld != 0U) result.rx_flags |= 2U;
  result.rx_estimate_len = rx.rx_channel_estimate_len;
#if CONFIG_IDF_TARGET_ESP32C5
  const bool vht = phy == RawCsiPhyMode::VHT && csi_rx_is_vht20_sensing(rx);
#else
  constexpr bool vht = false;
#endif
  if (!ht && !vht) return result;
  result.sig1 = rx.he_siga1;
  result.sig2 = rx.he_siga2;
  const uint32_t sig = result.sig1;
  if (sig == 0U) return result;
  result.rx_flags |= 1U;
  if (ht) {
    result.stbc_raw = (sig >> 28U) & 3U;
    // HT20, non-empty PSDU, mandatory reserved bit, and one spatial stream.
    if ((sig & 0xFFU) > 7U || (sig & 0xFFFF00U) == 0U || (sig & (1U << 26U)) == 0U) {
      return result;
    }
    result.mcs = sig & 0x7FU;
  } else {
    result.stbc_raw = (sig >> 3U) & 1U;
    const uint8_t group = (sig >> 4U) & 63U;
    const uint8_t nsts_minus_one = (sig >> 10U) & 7U;
    const uint8_t mcs = sig >> 28U;
    // SU VHT20 with both reserved bits set and one spatial stream (MCS 0–8).
    if ((sig & 7U) != 4U || (sig & (1U << 23U)) == 0U ||
        (group != 0U && group != 63U) || nsts_minus_one != result.stbc_raw || mcs > 8U) {
      return result;
    }
    result.mcs = mcs;
  }
  // Normal HT/VHT acquisition returns both estimates for STBC. The C5 can
  // instead be asked for the legacy field of that same PPDU. It then returns
  // a single LLTF, so only the checked SIG can establish transmitter STBC.
  if (rx.rxend_state != 0U || rx.rx_channel_estimate_info_vld == 0U) return result;
  if (!forced_lltf && estimate_count != result.stbc_raw + 1U) return result;
#else
  if (!ht) return result;
  result.rx_flags = 8U;
  result.stbc_raw = rx.stbc;
  if (rx.mcs > 7U) return result;
  result.mcs = rx.mcs;
  // Classic acquisition disables the second STBC field. One estimate alone
  // therefore cannot contradict an explicit STBC indication on these parts.
  if (estimate_count == 2U && result.stbc_raw == 0U) return result;
#endif
  if (rx.rx_state != 0U || source == 3U || result.stbc_raw > 1U || info.buf == nullptr ||
      (estimate_count != 1U && estimate_count != 2U)) return result;
  const bool full = (layout == 1U || layout == 2U) && result.estimate_bytes == HT20_CSI_LEN;
  const bool exact = result.estimate_bytes * estimate_count == info.len;
  if (forced_lltf) {
#if CONFIG_IDF_TARGET_ESP32C5
    const bool lltf8 = packing == 1U && exact &&
                       (full || (layout == 4U && result.estimate_bytes == LLTF20_CSI_LEN_SHORT));
    const bool lltf12 = packing == 2U && layout == 5U && result.estimate_bytes == 104U &&
                        (info.len == 104U || info.len == 106U || info.len == 108U);
    if (estimate_count != 1U || (!lltf8 && !lltf12)) return result;
#else
    return result;
#endif
  } else if (packing != 1U || !exact ||
             (!full && (layout != 3U || result.estimate_bytes != HT20_CSI_LEN_SHORT))) {
    return result;
  }
  result.stbc = result.stbc_raw + 1U;
  return result;
}

}  // namespace espectre
