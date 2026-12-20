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

#include "wrapping_timestamp_order.h"

namespace espectre {

/**
 * Compare slow variation in two spatial coefficients of variation (CVs)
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

  /** Drop the verdict and history. The next packet starts a new window. */
  void reset() {
    has_time_ = false;
    has_packet_ = false;
    count_ = 0U;
    sequence_ = 0U;
    clear_history_();
  }

  /**
   * Add one pair of direct and five-bin neighborhood CVs before Hampel
   * filtering. Older and duplicate packets are ignored. Invalid CVs reset
   * the detector. An arrival on a bin boundary belongs to the new bin.
   */
  void process(uint32_t timestamp_us, float direct_cv, float aggregated_cv) {
    if ((has_packet_ && timestamp_us == last_packet_us_) || !advance_(timestamp_us)) {
      return;
    }
    if (!std::isfinite(direct_cv) || !std::isfinite(aggregated_cv) ||
        direct_cv < 0.0f || aggregated_cv < 0.0f) {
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
      direct_ = {direct_cv, {0.0f, 0.0f}};
      aggregated_ = {aggregated_cv, {0.0f, 0.0f}};
    }
    const uint32_t group = count_ & 1U;
    direct_.sum[group] += direct_cv - direct_.origin;
    aggregated_.sum[group] += aggregated_cv - aggregated_.origin;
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
  /** Whether the last valid score exceeded the threshold. False while unknown. */
  bool presence() const { return score_ > THRESHOLD; }
  /** Detrended signal energy divided by detrended noise energy, or zero while unknown. */
  float score() const { return score_; }
  /** Number of complete, usable half-second bins since reset, wrapping at 32 bits. */
  uint32_t sequence() const { return sequence_; }
  /** Whether wave() is a current sample of the measured signal. */
  bool wave_valid() const { return wave_valid_; }
  /**
   * Latest signed, detrended sample of the more energetic CV profile, normalized
   * to three RMS and clipped to [-1, 1]. Returns zero while invalid.
   */
  float wave() const { return wave_; }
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
    float direct;
    float aggregated;
    float noise_direct;
    float noise_aggregated;
  };

  void clear_history_() {
    next_ = 0U;
    remaining_ = WINDOW_BINS;
    window_full_ = false;
    known_ = false;
    score_ = 0.0f;
    wave_valid_ = false;
    wave_ = 0.0f;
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
          direct_.origin + (direct_.sum[0] + direct_.sum[1]) / (a + b),
          aggregated_.origin + (aggregated_.sum[0] + aggregated_.sum[1]) / (a + b),
          (direct_.sum[0] / a - direct_.sum[1] / b) * scale,
          (aggregated_.sum[0] / a - aggregated_.sum[1] / b) * scale};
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

  void update_(bool evaluate) {
    const Trend a = fit_(&Bin::direct);
    const Trend b = fit_(&Bin::aggregated);
    if (evaluate) {
      const float noise = fit_(&Bin::noise_direct).energy + fit_(&Bin::noise_aggregated).energy;
      known_ = std::isfinite(noise) && noise > 1e-15f;
      if (known_) {
        score_ = (a.energy + b.energy) / noise;
        known_ = std::isfinite(score_);
      }
      if (!known_) score_ = 0.0f;
      rates_[0] = rates_[1] = 0.0f;
      if (presence()) estimate_rates_(a, b);
    }

    // Display the latest observation even when there is no distinct peak.
    const bool direct = a.energy >= b.energy;
    const Trend &trend = direct ? a : b;
    wave_valid_ = presence() && std::isfinite(trend.energy) && trend.energy > 1e-15f;
    wave_ = 0.0f;
    if (wave_valid_) {
      const Bin &last = bins_[next_ == 0U ? WINDOW_BINS - 1U : next_ - 1U];
      const float sample = trend.residual(direct ? last.direct : last.aggregated, WINDOW_BINS - 1U);
      wave_ = std::clamp(sample / (3.0f * std::sqrt(trend.energy / WINDOW_BINS)), -1.0f, 1.0f);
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

  void estimate_rates_(const Trend &a, const Trend &b) {
    Spectrum power{};
    float total = add_power_(a, &Bin::direct, power);
    total += add_power_(b, &Bin::aggregated, power);
    select_peaks_(power, total);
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
  Channel direct_{};
  Channel aggregated_{};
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
  bool wave_valid_{false};
  bool has_time_{false};
  bool has_packet_{false};
  bool window_full_{false};
  bool known_{false};
};

}  // namespace espectre
