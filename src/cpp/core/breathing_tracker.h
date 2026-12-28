/*
 * ESPectre - Shared two-frequency tracking on three amplitude projections
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "breathing_spectrum.h"

#include <array>
#include <cstdint>

namespace espectre::clocked_detail {

// Include the 1.5 cycles/min boundary when a grid rate rounds up.
constexpr float RATE_TOLERANCE = 1.5f + 1.e-6f;

struct BreathingTracker {
  // Begin once per quiet, occupied five-second group. Bit i indicates a
  // complete minute on projection i. Keep samples stable until step finishes.
  void begin(const float (*signals)[120], unsigned valid_mask) noexcept;
  // Run at most one spectrum or fit slice. Reuse the workspace until true.
  bool step(BreathingSpectrum &work) noexcept;
  // Cancel pending work and clear all history on a veto or link change.
  void reset() noexcept;
  float rates[2]{};  // Current low and high rates, or two zeros.

 private:
  using Pair = std::array<float, 2>;
  using Count = std::uint8_t;

  struct Track {
    float rate;
    Count age, hits;
  };
  struct Candidate {
    Pair eligible;
    float strength;
    unsigned rank;
  };
  struct View {
    Track tracks[2];
    Count count, joint;
    void expire() noexcept;
    int match(float rate) const noexcept;
    void consider(const SpectralPeak (&peaks)[2], const PairPower &fit, Candidate &best) const noexcept;
    Pair advance(const Pair &eligible) noexcept;
  };

  View views_[3]{};
  Pair anchor_{};
  Count age_ = 0;

  enum class Stage : Count { Idle, Start, Scan, Fit, RefitLow, RefitHigh };
  Stage stage_ = Stage::Idle;
  const float (*signals_)[120] = nullptr;
  Count view_ = 0, index_ = 0, proposals_ = 0;
  unsigned mask_ = 0;
  std::array<Pair, 3> proposed_{};
  Spectrum spectrum_{};
  SpectralPeak peaks_[2]{};
  PairPower fit_{};
  Candidate best_{};
  // Only the strongest matching peak per projection is needed for handoff.
  Pair nearby_[3]{};
  Pair updated_{};
  float low_strength_ = 0;

  void next_candidate(BreathingSpectrum &work) noexcept;
  void arbitrate(BreathingSpectrum &work) noexcept;
  void next_refit(BreathingSpectrum &work) noexcept;
  void publish(const Pair &pair) noexcept;
};

}  // namespace espectre::clocked_detail
