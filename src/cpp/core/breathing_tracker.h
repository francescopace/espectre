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
  // The spatial estimator can still supply a pair on a quiet update
  // without complete projections. Keep only the preceding display for it.
  void reset_projections() noexcept;
  float rates[2]{};  // Current low and high rates, or two zeros.

  // VHT20 only. Arm after begin(), before the first spectrum slice. After
  // the primary is final, recover a secondary using only this scan's fits.
  void start_recovery(float primary) noexcept;
  float recover(float primary, float original) noexcept;
  // Call once with the final candidate, including missing estimates. The
  // display history stays separate from the original pair and primary.
  float guard(float primary, float secondary) noexcept;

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

  // Recovered estimates never refresh the anchor or the three view tracks.
  struct Recovery {
    Pair anchor{}, displayed{};
    float previous = 0;
    Count age = 0, repeats = 0;
  } recovery_;
  struct FitCache {
    float primary = 0, reference = 0, strength = 0, secondary = 0;
    // Tenths of a cycle/min. Negative votes require a stronger vote from
    // another projection. Zero denotes an unused entry.
    std::array<std::int16_t, 4> votes[3]{};
    std::array<std::uint16_t, 4> peaks[3]{};
    void consider(unsigned view, const SpectralPeak (&pair)[2], const PairPower &fit) noexcept;
    float consensus() const noexcept;
    bool ambiguous(float rate) const noexcept;
  } evidence_{};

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
