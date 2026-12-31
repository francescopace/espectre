/*
 * ESPectre - Incremental separation of two rates in the Clocked DCT signals
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "clocked_presence_filter.h"

namespace espectre::clocked_detail {

// The scan borrows the Clocked workspace after its last presence decision.
// Only the two confirmed rates and a pending pair survive across scans.
struct SpatialWork {
  using Vector = float[3];
  struct Phasor {
    Vector real, imag;
  };
  struct Fit {
    Phasor first, second;
    float primary, secondary, residual;
  };
  struct Component {
    Vector trend, first, second;
    float x, y, xx, xy, yy;
  };
  struct Candidate {
    int index;
    float rank;
    bool warm, cold;
  };

  float samples[120][3];  // Chronological, oldest first. Detrended in place.
  float power[61], residual[61], projected[120];
  float median[57];
  Vector axis;
  Component even, odd;
  float energy, remaining;
  Fit full, left;
  Candidate candidates[2];
  float primary;
  int cursor, first, current, count;
  enum class Stage : U8 { Center, Scan, Axis, Residual, Select, Full, Left, Right, Done } stage;
};
static_assert(sizeof(SpatialWork) <= sizeof(Scratch));

struct BreathingSpatial {
  void reset() noexcept;
  // Skip the spatial scan on a missing primary or a confirmed original pair.
  void observe(float primary, float original_secondary) noexcept;
  // Provide 120 valid samples after a quiet, occupied minute. True requests
  // incremental steps. Stop on the first step that returns true.
  bool begin(SpatialWork &work, float primary) noexcept;
  bool step(SpatialWork &work) noexcept;
  float secondary() const noexcept { return secondary_; }

 private:
  using Pair = std::array<float, 2>;
  Pair anchor_{}, seed_{};
  float secondary_ = 0;
  U8 age_ = 4, hits_ = 0;
  void publish(const SpatialWork &work) noexcept;
};


// VHT20 only. Extend the 110-bin Clocked ring by five seconds without
// changing its layout or retaining a second copy of the active window.
struct Vht20Breathing {
  void reset() noexcept;
  void before_ingest(const State &state) noexcept;
  bool begin(const State &state, SpatialWork &work, const Tick &tick) noexcept;
  bool step(SpatialWork &work) noexcept { return spatial_.step(work); }
  void finish(Tick &tick, BreathingTracker &tracker) noexcept;

 private:
  BreathingSpatial spatial_{};
  float older_[10][3]{};
  std::array<float, 2> previous_{};
  U8 used_ = 0, pos_ = 0, quiet_ = 0;
};

}  // namespace espectre::clocked_detail
