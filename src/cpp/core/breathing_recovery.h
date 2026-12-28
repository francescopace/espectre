/*
 * ESPectre - Primary breathing evidence during motion on C5
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include "clocked_presence_filter.h"

namespace espectre::clocked_detail {

// Only needed on a rejected moving tick. Shares storage with the pair scan.
struct RecoveryWork {
  struct Evidence {
    float energy, error, left, right, product;
    bool repeats() const noexcept;
  } amplitude{}, phase{};
  float signal[60]{}, cosine[60]{}, sine[60]{}, steps[60]{};
  float coefficient = 0, mean_power = 0, explained = 0;
  unsigned lag = 0, column = 0, window = 0;
};
static_assert(sizeof(RecoveryWork) <= sizeof(Scratch));

struct BreathingRecovery {
  // State::short_pos and State::used also delimit this ring. Never inspect a
  // partial window. The complex closure is already in the long signal ring.
  void sample(const State &state, const float *signal) noexcept;
  void reset() noexcept;
  float previous() const noexcept { return recent_[0].primary; }
  // Consume a raw display decision once. True requests a sliced check of the
  // suppressed primary. Until that check succeeds the public rate stays zero.
  bool begin(Tick &tick, bool motion_ready) noexcept;
  bool step(const State &state, RecoveryWork &work, Tick &tick) const noexcept;

 private:
  struct Rates {
    float primary, secondary;
  };
  float shares_[60][12]{};
  Rates recent_[3]{};
  float anchor_ = 0, accepted_ = 0;
  U8 moving_ = 0;
  bool continuing_ = false, handoff_ = false, periodic_ = false;
};
static_assert(sizeof(BreathingRecovery) <= 2944);

}  // namespace espectre::clocked_detail
