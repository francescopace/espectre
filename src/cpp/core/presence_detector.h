/*
 * ESPectre - Experimental stationary presence detector
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "csi_types.h"
#include "wrapping_timestamp_order.h"

namespace espectre {

/**
 * Compare slow variation in two shares of the CSI amplitude profile
 * with local noise estimated from alternating packets in each half second.
 * No empty-room recording, motion state, or trained weights are required.
 *
 * Feed admitted packets in order using one wrapping microsecond clock.
 * The first packet starts the first bin. A decision needs 30 consecutive
 * seconds of usable bins and refreshes every five seconds. Call known()
 * before using presence() or score(). Other changes in the radio path can
 * also trigger this experimental signal.
 */
class PresenceDetector {
 public:
  static constexpr uint32_t BIN_US = 500000U;    ///< Duration of one packet aggregation bin.
  static constexpr uint32_t GAP_US = 1000000U;   ///< Silence that starts a new clock epoch.
  static constexpr uint32_t MIN_PACKETS = 10U;   ///< Minimum admitted packets per bin.
  static constexpr uint32_t WINDOW_BINS = 60U;   ///< Consecutive bins in a decision.
  static constexpr uint32_t WINDOW_SECONDS = WINDOW_BINS * BIN_US / 1000000U;  ///< Initial window duration.
  static constexpr uint32_t STRIDE_BINS = 10U;   ///< Bins between subsequent decisions.
  static constexpr float THRESHOLD = 2.0f;       ///< Presence requires a strictly higher score.

  static constexpr float STRONG_THRESHOLD = 8.0f;  ///< Scores above this need no spectral confirmation.

  /**
   * Split the 12 frequency-ordered five-tone averages into three equal groups.
   * Return the lower and upper groups' shares of total amplitude. Common packet
   * gain cancels. An incomplete, invalid, or zero-power profile returns false.
   */
  static bool amplitude_shares(const float *amplitudes, uint8_t count, float &low_share, float &high_share) {
    static_assert(HT20_SELECTED_BAND_SIZE == 12U, "Presence requires three groups of four amplitudes");
    if (amplitudes == nullptr || count != HT20_SELECTED_BAND_SIZE) return false;
    float sums[3]{};
    for (uint8_t i = 0; i < HT20_SELECTED_BAND_SIZE; ++i) {
      if (amplitudes[i] < 0.0f) return false;
      sums[i / 4U] += amplitudes[i];
    }
    const float total = sums[0] + sums[1] + sums[2];
    if (!std::isfinite(total) || total <= 0.0f) return false;
    low_share = sums[0] / total;
    high_share = sums[2] / total;
    return true;
  }

  /** Drop the verdict and history. The next packet starts a new window. */
  void reset() {
    has_time_ = false;
    has_packet_ = false;
    count_ = 0U;
    sequence_ = 0U;
    clear_history_();
  }

  /**
   * Add one pair from amplitude_shares(). Older and duplicate packets are
   * ignored. Nonfinite or negative inputs reset the detector. A packet on a
   * bin boundary belongs to the new bin.
   */
  void process(uint32_t timestamp_us, float low_share, float high_share) {
    if ((has_packet_ && timestamp_us == last_packet_us_) || !advance_(timestamp_us)) {
      return;
    }
    if (!std::isfinite(low_share) || !std::isfinite(high_share) ||
        low_share < 0.0f || high_share < 0.0f) {
      reset();
      return;
    }
    if (!has_packet_) {
      has_packet_ = true;
      start_us_ = timestamp_us;
    }
    last_packet_us_ = timestamp_us;
    // Center on the first observation to avoid cancellation when the two
    // groups have slightly different counts but nearly identical means.
    if (count_ == 0U) {
      low_ = {low_share, {0.0f, 0.0f}};
      high_ = {high_share, {0.0f, 0.0f}};
    }
    const uint32_t group = count_ & 1U;
    low_.sum[group] += low_share - low_.origin;
    high_.sum[group] += high_share - high_.origin;
    ++count_;
  }

  /** Close elapsed bins during silence, up to the last safe packet timestamp. */
  void advance(uint32_t timestamp_us) { advance_(timestamp_us); }

  /** Whether a current window has a usable noise estimate. */
  bool known() const { return known_; }
  /** Whole seconds still needed for the first window, rounded up. Zero while
   * waiting for input or after a full window, even if the score is unknown. */
  uint8_t warmup_s() const {
    if (window_full_ || (remaining_ == WINDOW_BINS && count_ == 0U)) return 0U;
    return static_cast<uint8_t>((remaining_ * BIN_US + 999999U) / 1000000U);
  }
  /** Latest decision, including spectral confirmation for scores in (2, 8]. False while unknown. */
  bool presence() const { return present_; }
  /** Detrended signal energy divided by detrended noise energy, or zero while unknown. */
  float score() const { return score_; }
  /** Number of complete, usable half-second bins since reset, wrapping at 32 bits. */
  uint32_t sequence() const { return sequence_; }
  /** Whether wave() is a current sample of the measured signal. */
  bool wave_valid() const { return wave_valid_; }
  /**
   * Latest detrended sample of the more energetic amplitude share, normalized
   * to three RMS and clipped to [-1, 1]. Both traces align their polarity on a
   * share switch. The sign is relative to the current trace. Zero while invalid.
   */
  float wave() const { return wave_; }
  /**
   * Causal 8–36 cycles/min band-pass output for the same profile and RMS
   * scale and polarity as wave(). Returns zero when wave_valid() is false.
   */
  float wave_filtered() const { return wave_filtered_; }
  /**
   * Anonymous spectral peak 0 or 1 in cycles per minute (8–36, in steps of 2).
   * Returns zero if absent, if presence is off or unknown, or for other indices.
   * Peaks represent radio fluctuations and cannot identify or count people.
   */
  float rate(unsigned index) const { return index < 2U ? rates_[index] : 0.0f; }

 private:
  struct Channel {
    float origin;
    float sum[2];
  };
  struct Bin {
    float low;
    float high;
    float noise_low;
    float noise_high;
  };

  void clear_history_() {
    next_ = 0U;
    remaining_ = WINDOW_BINS;
    window_full_ = false;
    known_ = false;
    present_ = false;
    score_ = 0.0f;
    wave_valid_ = false;
    wave_ = 0.0f;
    wave_filtered_ = 0.0f;
    rates_[0] = rates_[1] = 0.0f;
  }

  bool advance_(uint32_t now) {
    if (has_time_ && now - last_us_ >= WRAPPING_TIMESTAMP_HALF_RANGE) {
      return false;
    }
    if (has_packet_ && now - last_packet_us_ >= GAP_US) {
      reset();
    }
    has_time_ = true;
    last_us_ = now;
    // The gap check bounds this loop to at most two bins.
    while (has_packet_ && now - start_us_ >= BIN_US) {
      close_bin_();
      start_us_ += BIN_US;
    }
    return true;
  }

  void close_bin_() {
    if (count_ < MIN_PACKETS) {
      clear_history_();
    } else {
      const float a = static_cast<float>((count_ + 1U) / 2U);
      const float b = static_cast<float>(count_ / 2U);
      // Under independent packet noise, this scaled difference has the
      // same expected variance as the full mean even for odd packet counts.
      const float scale = std::sqrt(a * b) / (a + b);
      bins_[next_] = {
          low_.origin + (low_.sum[0] + low_.sum[1]) / (a + b),
          high_.origin + (high_.sum[0] + high_.sum[1]) / (a + b),
          (low_.sum[0] / a - low_.sum[1] / b) * scale,
          (high_.sum[0] / a - high_.sum[1] / b) * scale};
      if (++next_ == WINDOW_BINS) next_ = 0U;
      ++sequence_;
      if (--remaining_ == 0U) {
        window_full_ = true;
        update_(true);
        remaining_ = STRIDE_BINS;
      } else if (presence()) {
        update_(false);
      }
    }
    count_ = 0U;
  }

  struct Trend {
    float origin;
    float mean;
    float slope;
    float energy;

    float residual(float value, uint32_t i) const {
      return (value - origin) - mean - (static_cast<float>(i) - TIME_CENTER) * slope;
    }
  };

  static constexpr float TIME_CENTER = (WINDOW_BINS - 1U) * 0.5f;
  static constexpr float TIME_ENERGY = WINDOW_BINS * (WINDOW_BINS * WINDOW_BINS - 1U) / 12.0f;

  // Fit a line and accumulate residuals directly in chronological order.
  // Removing the first value preserves precision for small fluctuations.
  Trend fit_(float Bin::*member) const {
    Trend trend{bins_[next_].*member, 0.0f, 0.0f, 0.0f};
    uint32_t index = next_;
    for (uint32_t i = 0U; i < WINDOW_BINS; ++i) {
      const float value = bins_[index].*member - trend.origin;
      trend.mean += value;
      trend.slope += (static_cast<float>(i) - TIME_CENTER) * value;
      if (++index == WINDOW_BINS) index = 0U;
    }
    trend.mean /= WINDOW_BINS;
    trend.slope /= TIME_ENERGY;
    for (uint32_t i = 0U; i < WINDOW_BINS; ++i) {
      const float residual = trend.residual(bins_[index].*member, i);
      trend.energy += residual * residual;
      if (++index == WINDOW_BINS) index = 0U;
    }
    return trend;
  }

  // Two Butterworth sections at 2 Hz, matching the host reference. Replaying
  // only the selected profile's 30 s history avoids mixing profiles on a switch.
  float bandpass_(const Trend &trend, float Bin::*member) const {
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f, y = 0.0f;
    uint32_t index = next_;
    for (uint32_t i = 0U; i < WINDOW_BINS; ++i) {
      const float x = 0.262874029586f * trend.residual(bins_[index].*member, i);
      const float u = x + a;
      a = 2.0f * x - 0.264813817360f * u + b;
      b = x - 0.291667102623f * u;
      y = u + c;
      c = -2.0f * u + 1.426628594749f * y + d;
      d = u - 0.597384284307f * y;
      if (++index == WINDOW_BINS) index = 0U;
    }
    return y;
  }

  // Only on a switch, compare the last five seconds of the two detrended shares.
  // A negative dot product favors reversing the incoming trace over keeping its sign.
  bool opposing_shares_(const Trend &low, const Trend &high) const {
    constexpr uint32_t POLARITY_BINS = 10U;
    uint32_t index = (next_ + WINDOW_BINS - POLARITY_BINS) % WINDOW_BINS;
    float dot = 0.0f;
    for (uint32_t i = WINDOW_BINS - POLARITY_BINS; i < WINDOW_BINS; ++i) {
      const Bin &bin = bins_[index];
      dot += low.residual(bin.low, i) * high.residual(bin.high, i);
      if (++index == WINDOW_BINS) index = 0U;
    }
    return dot < 0.0f;
  }

  void update_(bool evaluate) {
    const Trend a = fit_(&Bin::low);
    const Trend b = fit_(&Bin::high);
    if (evaluate) {
      const float noise = fit_(&Bin::noise_low).energy + fit_(&Bin::noise_high).energy;
      known_ = std::isfinite(noise) && noise > 1e-15f;
      if (known_) {
        score_ = (a.energy + b.energy) / noise;
        known_ = std::isfinite(score_);
      }
      if (!known_) score_ = 0.0f;
      rates_[0] = rates_[1] = 0.0f;
      present_ = score_ > THRESHOLD && confirm_presence_(a, b);
    }

    // Display the latest observation even when there is no distinct peak.
    const bool use_low = a.energy >= b.energy;
    const Trend &trend = use_low ? a : b;
    const bool continuing = wave_valid_;
    wave_valid_ = presence() && std::isfinite(trend.energy) && trend.energy > 1e-15f;
    wave_ = 0.0f;
    wave_filtered_ = 0.0f;
    if (wave_valid_) {
      if (!continuing) {
        wave_inverted_ = false;
      } else if (use_low != wave_low_ && opposing_shares_(a, b)) {
        wave_inverted_ = !wave_inverted_;
      }
      wave_low_ = use_low;
      const Bin &last = bins_[next_ == 0U ? WINDOW_BINS - 1U : next_ - 1U];
      const float sample = trend.residual(use_low ? last.low : last.high, WINDOW_BINS - 1U);
      const float filtered = bandpass_(trend, use_low ? &Bin::low : &Bin::high);
      const float scale = (wave_inverted_ ? -3.0f : 3.0f) * std::sqrt(trend.energy / WINDOW_BINS);
      wave_ = std::clamp(sample / scale, -1.0f, 1.0f);
      wave_filtered_ = std::clamp(filtered / scale, -1.0f, 1.0f);
    }
  }

  // At 2 Hz over 30 s, bins 4–18 span 8–36 cycles/minute. Include one
  // neighbor at either edge to distinguish a peak from an out-of-band tail.
  using Spectrum = float[20];

  float add_power_(const Trend &trend, float Bin::*member, Spectrum &power) const {
    static_assert(WINDOW_BINS == 60U && BIN_US == 500000U, "Recompute the spectral grid");
    // Symmetric Hann taper, 0.5 - 0.5 cos(2 pi i / 59).
    static constexpr float hann[30] = {
        0.000000000f, 0.002832600f, 0.011298305f, 0.025301196f, 0.044682614f,
        0.069222959f, 0.098644181f, 0.132612925f, 0.170744310f, 0.212606295f,
        0.257724565f, 0.305587912f, 0.355654026f, 0.407355638f, 0.460106947f,
        0.513310261f, 0.566362764f, 0.618663350f, 0.669619433f, 0.718653660f,
        0.765210454f, 0.808762307f, 0.848815761f, 0.884916992f, 0.916656960f,
        0.943676038f, 0.965668089f, 0.982383934f, 0.993634177f, 0.999291348f};
    // Goertzel coefficients, 2 cos(2 pi k / 60) for k = 3 through 19.
    static constexpr float coeff[17] = {
        1.902113033f, 1.827090915f, 1.732050808f, 1.618033989f, 1.486289651f,
        1.338261213f, 1.175570505f, 1.000000000f, 0.813473286f, 0.618033989f,
        0.415823382f, 0.209056927f, 0.000000000f, -0.209056927f, -0.415823382f,
        -0.618033989f, -0.813473286f};
    float prev[17]{};
    float older[17]{};
    float sum = 0.0f;
    float energy = 0.0f;
    uint32_t index = next_;
    for (uint32_t i = 0U; i < WINDOW_BINS; ++i) {
      const float sample = trend.residual(bins_[index].*member, i) *
                           hann[i < WINDOW_BINS / 2U ? i : WINDOW_BINS - 1U - i];
      sum += sample;
      energy += sample * sample;
      for (unsigned j = 0U; j < 17U; ++j) {
        const float value = sample + coeff[j] * prev[j] - older[j];
        older[j] = prev[j];
        prev[j] = value;
      }
      if (++index == WINDOW_BINS) index = 0U;
    }
    for (unsigned j = 0U; j < 17U; ++j) {
      power[j + 3U] += prev[j] * prev[j] + older[j] * older[j] - coeff[j] * prev[j] * older[j];
    }
    // Parseval's identity, excluding DC and counting half the Nyquist bin.
    return 0.5f * (WINDOW_BINS * energy - sum * sum);
  }

  static bool in_band_(const Spectrum &power, float total) {
    if (!std::isfinite(total) || total <= 1e-15f) return false;
    float band = 0.0f;
    for (unsigned k = 4U; k <= 18U; ++k) band += power[k];
    return band * 3.0f > total * 2.0f;
  }

  bool confirm_presence_(const Trend &a, const Trend &b) {
    Spectrum power{};
    float total = add_power_(a, &Bin::low, power);
    total += add_power_(b, &Bin::high, power);
    // A weak change must concentrate more than two thirds of its power in
    // the breathing band. Strong changes can be broadband and have no peaks.
    if (score_ <= STRONG_THRESHOLD && !in_band_(power, total)) return false;
    select_peaks_(power, total);
    return true;
  }

  void select_peaks_(const Spectrum &power, float total) {
    if (!std::isfinite(total) || total <= 1e-15f) return;
    // Require both a distinct local maximum and concentrated energy around it.
    const auto peak = [&](int k, float core, float neighborhood) {
      return power[k] > power[k - 1] && power[k] >= power[k + 1] &&
             power[k] >= core * total &&
             power[k - 1] + power[k] + power[k + 1] >= neighborhood * total;
    };
    int first = 0;
    for (int k = 4; k <= 18; ++k) {
      if (power[k] > power[first] && peak(k, 0.22f, 0.35f)) first = k;
    }
    if (first == 0) return;
    int second = 0;
    for (int k = 4; k <= 18; ++k) {
      if (std::abs(k - first) < 3 || !peak(k, 0.14f, 0.25f)) continue;
      const int low = std::min(first, k);
      const int high = std::max(first, k);
      // Avoid reporting a harmonic and its fundamental as two rates.
      if (std::abs(high - 2 * low) <= 1 || std::abs(high - 3 * low) <= 1 ||
          std::abs(high - 4 * low) <= 1) {
        if (k < first && peak(k, 0.22f, 0.35f)) {
          rates_[0] = 2.0f * k;
          return;
        }
        continue;
      }
      if (power[k] > power[second]) second = k;
    }
    rates_[0] = 2.0f * first;
    rates_[1] = 2.0f * second;
  }

  Bin bins_[WINDOW_BINS]{};
  Channel low_{};
  Channel high_{};
  uint32_t next_{0U};
  uint32_t remaining_{WINDOW_BINS};
  uint32_t count_{0U};
  uint32_t last_us_{0U};
  uint32_t last_packet_us_{0U};
  uint32_t start_us_{0U};
  uint32_t sequence_{0U};
  float score_{0.0f};
  float rates_[2]{};
  float wave_{0.0f};
  float wave_filtered_{0.0f};
  bool wave_valid_{false};
  bool wave_low_{false};
  bool wave_inverted_{false};
  bool has_time_{false};
  bool has_packet_{false};
  bool window_full_{false};
  bool known_{false};
  bool present_{false};
};

}  // namespace espectre
