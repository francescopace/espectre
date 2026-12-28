/*
 * ESPectre - Incremental two-frequency analysis of a 2 Hz projection
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

namespace espectre::clocked_detail {

struct SpectralPeak {
  float rate, db;
};

struct Spectrum {
  SpectralPeak peaks[4];
  unsigned count;
};

struct PairPower {
  float full[2], half[2];
};

// One workspace shared by all projections. The 120 input samples are ordered
// oldest first and must remain stable until the matching step returns true.
struct BreathingSpectrum {
  void start(const float *samples) noexcept;
  bool step(Spectrum &out) noexcept;
  // Fit two detected rates on the same grid. Reuse out across all three
  // slices for the full minute, first half, and second half, in that order.
  void start_fit(const float *samples, float low, float high) noexcept;
  bool step_fit(PairPower &out) noexcept;

 private:
  // Match the reference FFT mask [8.0, 36.0) at 0.1 cycles/min.
  static constexpr int FIRST = 80, LAST = 359;
  const float *samples_ = nullptr;
  int cursor_ = 0, low_ = 0, high_ = 0;
  float even_[60]{}, odd_[60]{};
  float power_[LAST - FIRST + 3]{};  // Include one neighbor beyond each edge.
};

}  // namespace espectre::clocked_detail
