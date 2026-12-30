/*
 * ESPectre - HT40 projection for the centered detector grid
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "csi_types.h"

namespace espectre {

constexpr size_t HT40_COMPACT_CSI_LEN = 117U * 2U;
constexpr size_t HT40_FULL_CSI_LEN = 128U * 2U;
constexpr size_t HT40_CLASSIC_STBC_LEN = 121U * 2U + 2U;  // Word alignment.

// A full estimate may start at DC or at -64. Test only bins that are guards
// under exactly one ordering. DC, CSD, and the first word provide no evidence.
inline bool ht40_full_order(const int8_t *input, bool &centered) noexcept {
  unsigned center = 0;
  unsigned edges = 0;
  const auto active = [input](size_t k) {
    return input[2U * k] != 0 || input[2U * k + 1U] != 0;
  };
  for (size_t i = 2U; i <= 5U; ++i) {
    center += active(64U - i) + active(64U + i);
    edges += active(i) + active(128U - i);
  }
  centered = edges == 0U && center == 8U;
  return centered || (center == 0U && edges == 8U);
}

// The raw V8 and legacy interceptor views round signed ties away from zero.
inline int8_t rounded_ht40_mean(int sum) noexcept {
  return static_cast<int8_t>((sum + (sum < 0 ? -1 : 1)) / 2);
}

inline void round_ht40_sums(const int16_t *sums, int8_t *grid) noexcept {
  for (size_t i = 0; i < HT20_CSI_LEN; ++i) grid[i] = rounded_ht40_mean(sums[i]);
}

// The caller checks the PHY, width, and estimate boundaries. Never infer
// bandwidth from byte count: two HT20 estimates also occupy 256 bytes.
inline bool project_ht40_sums(const int8_t *input, size_t input_len,
                              int16_t *output, size_t components,
                              bool verify_full_order = false) noexcept {
  if (input == nullptr || output == nullptr || components < HT20_CSI_LEN) {
    return false;
  }

  size_t negative;
  size_t positive;
  if (input_len == HT40_COMPACT_CSI_LEN) {
    // Compact -58..+58. The three center tones (-1, 0, +1) must be null.
    for (size_t byte = 114U; byte < 120U; ++byte) {
      if (input[byte] != 0) return false;
    }
    negative = 1U;
    positive = 60U;
  } else if (input_len == HT40_FULL_CSI_LEN) {
    bool centered = false;
    if (verify_full_order && !ht40_full_order(input, centered)) return false;
    negative = centered ? 64U - 57U : 128U - 57U;
    positive = centered ? 64U + 2U : 2U;
  } else if (input_len == HT40_CLASSIC_STBC_LEN) {
    // 0..60, -60..-1, then two alignment bytes. Skip the CSD at DC.
    negative = 121U - 57U;
    positive = 2U;
  } else {
    return false;
  }

  // Fold -57/-56 through -3/-2 and +2/+3 through +56/+57 without
  // crossing the center gap. Each component is in half units, [-256, 254].
  const auto fold = [](const int8_t *src, int16_t *dst) {
    for (size_t i = 0; i < HT20_DC_SUBCARRIER - HT20_GUARD_BAND_LOW; ++i) {
      for (size_t component = 0; component < 2; ++component) {
        dst[2 * i + component] = src[4 * i + component] + src[4 * i + 2 + component];
      }
    }
  };
  std::memset(output, 0, HT20_CSI_LEN * sizeof(*output));
  fold(input + 2U * negative, output + 2U * HT20_GUARD_BAND_LOW);
  fold(input + 2U * positive, output + 2U * (HT20_DC_SUBCARRIER + 1U));
  return true;
}

inline bool project_ht40_pairs(const int8_t *input, size_t input_len,
                               int8_t *output, size_t output_len,
                               bool verify_full_order = false) noexcept {
  if (!output || input == output || output_len < HT20_CSI_LEN) return false;
  int16_t sums[HT20_CSI_LEN];
  if (!project_ht40_sums(input, input_len, sums, HT20_CSI_LEN, verify_full_order)) return false;
  round_ht40_sums(sums, output);
  return true;
}

}  // namespace espectre
