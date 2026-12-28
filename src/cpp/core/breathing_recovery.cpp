/*
 * ESPectre - Primary breathing evidence during motion on C5
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "breathing_recovery.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace espectre::clocked_detail {
namespace {

constexpr float EPS = std::numeric_limits<float>::epsilon();
constexpr float MIN_ENERGY = 60.f * EPS * EPS;

bool matches(float a, float b) noexcept {
  return a > 0 && b > 0 && std::abs(a - b) <= RATE_TOLERANCE;
}

// Centered cosine is even and sine is odd. Removing the mean and trend
// preserves their orthogonality, so two normalized dot products give the
// same partial R-squared as the Python least-squares fit.
void prepare_fit(RecoveryWork &w, float rate, int n) noexcept {
  const float angle = rate * (3.14159265358979323846f / 120.f);
  float c = std::cos(angle), s = std::sin(angle);
  const float dc = c * c - s * s, ds = 2 * c * s;
  w.coefficient = 2 * dc;
  for (int i = 0; i < n / 2; ++i) {
    const int left = n / 2 - 1 - i, right = n / 2 + i;
    w.cosine[left] = w.cosine[right] = c;
    w.sine[left] = -s;
    w.sine[right] = s;
    const float next = c * dc - s * ds;
    s = s * dc + c * ds;
    c = next;
  }
  for (float *axis : {w.cosine, w.sine}) {
    center(axis, n);
    float norm = 0;
    for (int i = 0; i < n; ++i) norm += axis[i] * axis[i];
    const float scale = 1.f / std::sqrt(norm);
    for (int i = 0; i < n; ++i) axis[i] *= scale;
  }
}

void accumulate(RecoveryWork &w, unsigned n, bool phase) noexcept {
  auto &group = phase ? w.phase : w.amplitude;
  float *x = w.signal;
  center(x, n);
  float energy = 0, c = 0, s = 0;
  for (unsigned i = 0; i < n; ++i) {
    energy += x[i] * x[i];
    c += x[i] * w.cosine[i];
    s += x[i] * w.sine[i];
  }
  group.energy += energy;
  if (!phase) w.explained += c * c + s * s;
  if (n != 60) return;

  // A sinusoid at the proposed rate satisfies this second-order recurrence.
  for (unsigned i = 2; i < n; ++i) {
    const float error = x[i] - w.coefficient * x[i - 1] + x[i - 2];
    group.error += error * error;
  }
  if (!w.lag) return;
  for (unsigned i = w.lag; i < n; ++i) {
    const float a = x[i - w.lag], b = x[i];
    group.left += a * a;
    group.right += b * b;
    group.product += a * b;
  }
}

}  // namespace

bool RecoveryWork::Evidence::repeats() const noexcept {
  const float scale = std::sqrt(left * right);
  return scale > MIN_ENERGY && product >= .5f * scale;
}

void BreathingRecovery::sample(const State &state, const float *signal) noexcept {
  const unsigned pos = state.short_pos ? state.short_pos - 1 : 59;
  std::copy_n(signal, 12, shares_[pos]);
}

void BreathingRecovery::reset() noexcept {
  anchor_ = accepted_ = 0;
  moving_ = 0;
  for (auto &pair : recent_) pair = {};
}

bool BreathingRecovery::begin(Tick &tick, bool motion_ready) noexcept {
  const bool valid = tick.on == Decision::Occupied && tick.power_known;
  const float rate = valid ? tick.rates[0] : 0;
  const bool veto = tick.e.motion || !motion_ready;
  if (!veto) {
    anchor_ = accepted_ = rate;
    moving_ = 0;
  } else if (moving_ < 6 && matches(rate, anchor_) && matches(rate, accepted_)) {
    ++moving_;
    accepted_ = rate;
  } else {
    // A miss ends continuation until the next quiet update. A recovered
    // measurement never extends the anchor or the six-update allowance.
    accepted_ = 0;
    tick.rates[0] = 0;
  }
  const bool check = motion_ready && veto && rate > 0 && !accepted_;
  if (check) {
    continuing_ = matches(rate, previous());
    periodic_ = continuing_ && matches(rate, recent_[1].primary);
    handoff_ = matches(rate, recent_[0].secondary) && matches(rate, recent_[1].secondary) &&
               matches(rate, recent_[2].secondary);
  }
  recent_[2] = recent_[1];
  recent_[1] = recent_[0];
  recent_[0] = {motion_ready ? rate : 0, valid && !veto ? tick.rates[1] : 0};
  return check;
}

bool BreathingRecovery::step(const State &state, RecoveryWork &w, Tick &tick) const noexcept {
  // One 30 s fit followed, only if needed, by 20 s fits at 0, 5, and 10 s.
  const bool full = w.window == 0;
  const unsigned n = full ? 60 : 40;
  if (!w.column) {
    if (state.used < 60 || !(previous() >= 8 && previous() <= 36)) return true;
    if (full && periodic_) {
      // Round the sample lag to nearest, ties to even, as in Python.
      w.lag = static_cast<unsigned>(std::nearbyint(120.f / previous()));
    }
    if (w.window <= 1) prepare_fit(w, previous(), n);
  }
  const unsigned limit = full ? 14 : 12;
  const unsigned offset = full ? 0 : (w.window - 1) * 10;
  // Two columns per slice. The full window also checks the two components
  // of phase closure in the last 60 rows of the 110-sample auxiliary ring.
  for (unsigned k = 0; k < 2; ++k, ++w.column) {
    const bool phase = w.column >= 12;
    if (phase) {
      unsigned pos = state.aux_pos + 50;
      if (pos >= 110) pos -= 110;
      for (unsigned i = 0; i < n; ++i) {
        w.signal[i] = state.aux[pos][3 + w.column - 12];
        if (++pos == 110) pos = 0;
      }
    } else {
      unsigned pos = state.short_pos + offset;
      if (pos >= 60) pos -= 60;
      float sum = 0;
      for (unsigned i = 0; i < n; ++i) {
        w.signal[i] = shares_[pos][w.column];
        if (++pos == 60) pos = 0;
        if (full) {
          sum += w.signal[i];
          if (i) {
            const float dx = w.signal[i] - w.signal[i - 1];
            w.steps[i] += dx * dx;
          }
        }
      }
      w.mean_power += sum * sum * (1.f / 3600.f);
    }
    accumulate(w, n, phase);
  }
  if (w.column < limit) return false;
  if (full) {
    if (!(w.amplitude.energy > MIN_ENERGY && w.phase.energy > MIN_ENERGY)) return true;
    for (float step : w.steps)
      if (step > .01f * w.mean_power) return true;
    const float residual = .5f * (w.amplitude.error / w.amplitude.energy + w.phase.error / w.phase.energy);
    if (!(residual < .8f)) return true;
    if (handoff_ || (periodic_ && w.amplitude.repeats() && w.phase.repeats())) {
      tick.rates[0] = previous();
      return true;
    }
  }

  const float threshold = full ? .5f : continuing_ ? 2.f / 3.f : .75f;
  if (w.amplitude.energy > MIN_ENERGY && w.explained >= threshold * w.amplitude.energy) {
    tick.rates[0] = previous();
    return true;
  }
  if (++w.window == 4) return true;
  w.column = 0;
  w.amplitude = {};
  w.explained = 0;
  return false;
}

}  // namespace espectre::clocked_detail
