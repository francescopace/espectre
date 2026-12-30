/*
 * ESPectre - HT40 smoothing transition compensation for detector input
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "core/csi_types.h"

namespace espectre {

// Per-link history for the centered 56-tone projection. The caller supplies
// only validated single-estimate HT40 frames, in capture order, before sampling.
// Use one representation per history and reset before changing it.
class Ht40Realigner {
 public:
  void reset() {
    count_ = quiet_ = head_ = 0;
    active_ = false;
  }

  bool process(int8_t *iq, uint32_t now_us, bool smoothing) {
    return process_<1>(iq, now_us, smoothing);
  }

  // Exact sums of two signed 8-bit components carry half-unit precision.
  bool process(int16_t *iq, uint32_t now_us, bool smoothing) {
    return process_<2>(iq, now_us, smoothing);
  }

 private:
  template <int Scale, typename Sample>
  bool process_(Sample *iq, uint32_t now_us, bool smoothing) {
    if (!smoothing && !active_ && count_ < HISTORY) {
      reset();
      return false;
    }
    uint32_t power = 0;
    for (unsigned i = 0; i < TONES; ++i) power += energy_(iq + offset_(i));
    if (power == 0) {
      reset();
      return false;
    }
    if (smoothing) {
      active_ = false;
      observe_(iq, now_us, std::sqrt(static_cast<float>(power)));
      return false;
    }
    // A sustained low flag cannot trigger or extend a correction. Only a
    // fresh high-to-low edge can establish a new reference.
    if (count_ == HISTORY) {
      const auto previous = (head_ + HISTORY - 1) % HISTORY;
      const bool eligible = quiet_ >= QUIET_SCORES &&
          now_us - stamps_[previous] <= 50000U &&
          now_us - stamps_[(head_ + 1) % HISTORY] <= 2000000U;
      active_ = eligible && begin_(iq, std::sqrt(static_cast<float>(power)));
      start_us_ = now_us;
      count_ = quiet_ = head_ = 0;
    }
    if (now_us - start_us_ >= 1000000U) active_ = false;
    if (!active_) return false;
    const auto quantize = [](float value) {
      return static_cast<Sample>(std::nearbyint(std::clamp(value, -128.f * Scale, 127.f * Scale)));
    };
    for (unsigned i = 0; i < TONES; ++i) {
      auto *sample = iq + offset_(i);
      const float magnitude = amplitude_(sample);
      const float target = std::max(0.0f, magnitude + delta_[i]);
      if (magnitude > 0) {
        const float scale = target / magnitude;
        sample[0] = quantize(sample[0] * scale);
        sample[1] = quantize(sample[1] * scale);
      } else {
        sample[0] = 0;
        sample[1] = quantize(target);
      }
    }
    return true;
  }

  static constexpr unsigned TONES = HT20_GUARD_BAND_HIGH - HT20_GUARD_BAND_LOW;
  static constexpr unsigned HALF = 25;
  static constexpr unsigned WINDOW = 2 * HALF;
  static constexpr unsigned REFERENCE = 10;
  static constexpr unsigned QUIET_SCORES = 100;
  static constexpr unsigned HISTORY = WINDOW + QUIET_SCORES;
  static constexpr float SCALE = 65535.0f;
  // Keep the maxima measured on rounded means in the empty HT40 control.
  // Compare squared norms of sums to avoid division and another square root.
  static constexpr double QUIET = 0.01387043808 * HALF * SCALE;
  static constexpr double JUMP = 0.1988763481 * SCALE;
  static_assert(HISTORY % WINDOW == 0 && WINDOW % REFERENCE == 0);

  static unsigned offset_(unsigned i) {
    const unsigned bin = HT20_GUARD_BAND_LOW + i;
    return 2U * (bin + (bin >= HT20_DC_SUBCARRIER));
  }
  template <typename Sample>
  static unsigned energy_(const Sample *p) { return p[0] * p[0] + p[1] * p[1]; }
  template <typename Sample>
  static float amplitude_(const Sample *p) { return std::sqrt(static_cast<float>(energy_(p))); }
  template <typename Sample>
  static uint16_t unit_(const Sample *p, float gain) {
    return static_cast<uint16_t>(static_cast<unsigned>(amplitude_(p) * gain + 0.5f));
  }

  template <typename Sample>
  void observe_(const Sample *iq, uint32_t us, float norm) {
    const float gain = SCALE / norm;
    auto &old = shapes_[head_ % WINDOW];
    const auto &middle = shapes_[(head_ + HALF) % WINDOW];
    uint64_t distance = 0;
    for (unsigned i = 0; i < TONES; ++i) {
      const auto value = unit_(iq + offset_(i), gain);
      // The middle packet moves from the newer sum to the older sum.
      // Integer accumulation avoids drift over an entire night.
      int32_t d = count_ ? contrast_[i] : 0;
      d += value;
      if (count_ >= HALF) d -= 2 * middle[i];
      if (count_ >= WINDOW) d += old[i];
      old[i] = value;
      contrast_[i] = d;
      distance += static_cast<uint64_t>(static_cast<int64_t>(d) * d);
    }
    stamps_[head_] = us;
    scale_[head_ % REFERENCE] = norm / SCALE;
    head_ = (head_ + 1) % HISTORY;
    if (count_ < HISTORY) ++count_;
    if (count_ >= WINDOW) {
      if (distance > static_cast<uint64_t>(QUIET * QUIET)) quiet_ = 0;
      else if (quiet_ < QUIET_SCORES) ++quiet_;
    }
  }

  template <typename Sample>
  bool begin_(const Sample *iq, float norm) {
    const float gain = SCALE / norm;
    const auto &last = shapes_[(head_ + WINDOW - 1) % WINDOW];
    uint64_t distance = 0;
    for (unsigned i = 0; i < TONES; ++i) {
      const int32_t d = static_cast<int32_t>(unit_(iq + offset_(i), gain)) - last[i];
      distance += static_cast<uint64_t>(static_cast<int64_t>(d) * d);
    }
    if (distance <= static_cast<uint64_t>(JUMP * JUMP)) return false;
    // Restore the preceding mean once. Subsequent low frames keep their
    // own phase and amplitude changes relative to the first low frame.
    delta_.fill(0);
    for (unsigned j = 1; j <= REFERENCE; ++j) {
      const unsigned k = (head_ + WINDOW - j) % WINDOW;
      const float scale = scale_[k % REFERENCE];
      for (unsigned i = 0; i < TONES; ++i) delta_[i] += shapes_[k][i] * scale;
    }
    for (unsigned i = 0; i < TONES; ++i) {
      delta_[i] = delta_[i] / REFERENCE - amplitude_(iq + offset_(i));
    }
    return true;
  }

  std::array<std::array<uint16_t, TONES>, WINDOW> shapes_{};
  std::array<int32_t, TONES> contrast_{};
  std::array<uint32_t, HISTORY> stamps_{};
  std::array<float, REFERENCE> scale_{};
  std::array<float, TONES> delta_{};
  uint32_t start_us_{0};
  uint8_t count_{0}, quiet_{0}, head_{0};
  bool active_{false};
};

}  // namespace espectre
