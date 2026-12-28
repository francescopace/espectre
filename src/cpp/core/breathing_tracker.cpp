/*
 * ESPectre - Shared two-frequency tracking on three amplitude projections
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "breathing_tracker.h"

#include <algorithm>
#include <cmath>

namespace espectre::clocked_detail {
namespace {
constexpr unsigned CONFIRM = 4, JOINT = 3, REACQUIRE = 3;
// Keep the inclusive matching boundary when a grid rate rounds up.
constexpr float MATCH = 1.5f + 1.e-6f, CONFIRMED_DB = 6.f;
constexpr unsigned VIEWS = 3;
using Rates = std::array<float, 2>;

bool separated(float low, float high) noexcept {
  // Allow for rounding at exact grid boundaries, including after smoothing.
  constexpr float epsilon = 1.e-5f;
  if (high - low < 4.f - epsilon) return false;
  for (int k = 2; k <= 4; ++k)
    if (std::abs(high - static_cast<float>(k) * low) < 2.f - epsilon) return false;
  return true;
}

bool matches(const Rates &a, const Rates &b) noexcept {
  return std::abs(a[0] - b[0]) <= MATCH && std::abs(a[1] - b[1]) <= MATCH;
}

bool supported(const PairPower &fit, unsigned k, bool confirmed) noexcept {
  return fit.full[k] >= (confirmed ? .075f : .12f) && fit.half[k] >= (confirmed ? .05f : .08f);
}

// For three voters a unique largest neighborhood is either a matching
// pair or all three. Two or more isolated votes are an incompatible tie.
Rates agreement(const std::array<Rates, VIEWS> &pairs, unsigned count) noexcept {
  if (!count) return {};
  if (count == 1) return pairs[0];
  const bool ab = matches(pairs[0], pairs[1]);
  const bool ac = count == 3 && matches(pairs[0], pairs[2]);
  const bool bc = count == 3 && matches(pairs[1], pairs[2]);
  if (!ab && !ac && !bc) return {};
  Rates center{};
  for (unsigned k = 0; k < 2; ++k) {
    const float a = pairs[0][k], b = pairs[1][k];
    if (ab + ac + bc >= 2)
      center[k] = std::clamp(pairs[2][k], std::min(a, b), std::max(a, b));
    else
      center[k] = .5f * ((bc ? b : a) + (ab ? b : pairs[2][k]));
  }
  return separated(center[0], center[1]) ? center : Rates{};
}
}  // namespace

void BreathingTracker::View::expire() noexcept {
  Count kept = 0;
  for (unsigned i = 0; i < count; ++i) {
    if (++tracks[i].age <= REACQUIRE) tracks[kept++] = tracks[i];
  }
  count = kept;
}

int BreathingTracker::View::match(float rate) const noexcept {
  int best = -1;
  float nearest = MATCH;
  for (unsigned i = 0; i < count; ++i) {
    const float distance = std::abs(rate - tracks[i].rate);
    if (distance <= MATCH && (best < 0 || distance < nearest)) {
      best = i;
      nearest = distance;
    }
  }
  return best;
}

void BreathingTracker::View::consider(const SpectralPeak (&peaks)[2], const PairPower &fit,
                                     Candidate &best) const noexcept {
  Candidate next{};
  for (unsigned k = 0; k < 2; ++k) {
    const int index = match(peaks[k].rate);
    const bool confirmed = index >= 0 && tracks[index].hits >= CONFIRM;
    if (peaks[k].db < (confirmed ? CONFIRMED_DB : 8.f) || !supported(fit, k, confirmed)) continue;
    next.eligible[k] = peaks[k].rate;
    // Rank first by accepted peak count, then by matches to existing tracks.
    next.rank += 3 + (index >= 0);
  }
  next.strength = std::min(fit.full[0], fit.full[1]);
  if (next.rank > best.rank || (next.rank == best.rank && next.strength > best.strength)) best = next;
}

BreathingTracker::Pair BreathingTracker::View::advance(const Pair &eligible) noexcept {
  Pair current{};
  unsigned found = 0;
  for (float rate : eligible) {
    if (rate == 0) continue;
    const int index = match(rate);
    if (index < 0) {
      if (count < 2) tracks[count++] = {rate, 0, 1};
      continue;
    }
    Track &track = tracks[index];
    if (track.hits < CONFIRM) track.hits = track.age > 1 ? 1 : track.hits + 1;
    track.age = 0;
    track.rate += .5f * (rate - track.rate);
    if (track.hits >= CONFIRM) current[found++] = track.rate;
  }
  if (found != 2 || !separated(current[0], current[1])) {
    joint = 0;
    return {};
  }
  if (joint < JOINT) ++joint;
  return joint == JOINT ? current : Pair{};
}

void BreathingTracker::reset() noexcept {
  std::fill_n(views_, VIEWS, View{});
  stage_ = Stage::Idle;
  signals_ = nullptr;
  anchor_ = {};
  age_ = 0;
  rates[0] = rates[1] = 0;
}

void BreathingTracker::begin(const float (*signals)[120], unsigned valid_mask) noexcept {
  if (!signals || !(valid_mask & ((1U << VIEWS) - 1))) {
    reset();
    return;
  }
  signals_ = signals;
  mask_ = valid_mask;
  rates[0] = rates[1] = 0;
  if (anchor_[0] > 0 && ++age_ > REACQUIRE) anchor_ = {};
  for (auto &pair : nearby_) pair = {};
  view_ = proposals_ = 0;
  stage_ = Stage::Start;
}

void BreathingTracker::next_candidate(BreathingSpectrum &work) noexcept {
  // Preserve the descending-power combination order for exact rank ties.
  static constexpr unsigned combinations[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  while (index_ < 6) {
    const auto &indices = combinations[index_++];
    if (indices[1] >= spectrum_.count) continue;
    peaks_[0] = spectrum_.peaks[indices[0]];
    peaks_[1] = spectrum_.peaks[indices[1]];
    if (peaks_[0].db < CONFIRMED_DB && peaks_[1].db < CONFIRMED_DB) continue;
    if (peaks_[0].rate > peaks_[1].rate) std::swap(peaks_[0], peaks_[1]);
    if (!separated(peaks_[0].rate, peaks_[1].rate)) continue;
    work.start_fit(signals_[view_], peaks_[0].rate, peaks_[1].rate);
    stage_ = Stage::Fit;
    return;
  }
  const Pair proposal = views_[view_++].advance(best_.eligible);
  if (proposal[0] > 0) proposed_[proposals_++] = proposal;
  stage_ = Stage::Start;
}

void BreathingTracker::publish(const Pair &pair) noexcept {
  anchor_ = pair;
  age_ = 0;
  rates[0] = pair[0];
  rates[1] = pair[1];
  stage_ = Stage::Idle;
}

void BreathingTracker::arbitrate(BreathingSpectrum &work) noexcept {
  if (proposals_) {
    Pair compact = agreement(proposed_, proposals_);
    if (anchor_[0] > 0 && age_ == 1 && !matches(anchor_, compact)) compact = {};
    publish(compact);
  } else if (anchor_[0] > 0) {
    index_ = 0;
    best_ = {};
    next_refit(work);
  } else {
    stage_ = Stage::Idle;
  }
}

void BreathingTracker::next_refit(BreathingSpectrum &work) noexcept {
  // The supporting projections may differ. Always regress against the
  // actual pair on each contributing waveform, even after a source change.
  while (index_ < VIEWS * VIEWS) {
    const unsigned left = index_ / VIEWS, right = index_ % VIEWS;
    ++index_;
    const float a = nearby_[left][0], b = nearby_[right][1];
    if (a == 0 || b == 0 || !separated(a, b)) continue;
    updated_ = {.5f * (a + anchor_[0]), .5f * (b + anchor_[1])};
    if (!separated(updated_[0], updated_[1])) continue;
    work.start_fit(signals_[left], a, b);
    stage_ = Stage::RefitLow;
    return;
  }
  if (best_.strength > 0) publish(best_.eligible);
  else stage_ = Stage::Idle;  // A missed update never displays a held pair.
}

bool BreathingTracker::step(BreathingSpectrum &work) noexcept {
  if (stage_ == Stage::Idle) return true;
  if (stage_ == Stage::Start) {
    while (view_ < VIEWS && !(mask_ & (1U << view_))) views_[view_++] = {};
    if (view_ == VIEWS) {
      arbitrate(work);
      return stage_ == Stage::Idle;
    }
    views_[view_].expire();
    work.start(signals_[view_]);
    stage_ = Stage::Scan;
  }
  if (stage_ == Stage::Scan) {
    if (!work.step(spectrum_)) return false;
    if (anchor_[0] > 0) {
      Pair &nearby = nearby_[view_];
      for (unsigned i = 0; i < spectrum_.count; ++i) {
        const auto &peak = spectrum_.peaks[i];
        if (peak.db < CONFIRMED_DB) continue;
        for (unsigned k = 0; k < 2; ++k)
          if (nearby[k] == 0 && std::abs(peak.rate - anchor_[k]) <= MATCH) nearby[k] = peak.rate;
      }
    }
    index_ = 0;
    best_ = {};
    next_candidate(work);
    return false;
  }
  if (!work.step_fit(fit_)) return false;
  if (stage_ == Stage::Fit) {
    views_[view_].consider(peaks_, fit_, best_);
    next_candidate(work);
    return false;
  }
  if (stage_ == Stage::RefitLow) {
    const unsigned left = (index_ - 1) / VIEWS, right = (index_ - 1) % VIEWS;
    if (!supported(fit_, 0, true)) {
      next_refit(work);
      return stage_ == Stage::Idle;
    }
    low_strength_ = std::min(fit_.full[0], fit_.half[0]);
    if (left != right) {
      work.start_fit(signals_[right], nearby_[left][0], nearby_[right][1]);
      stage_ = Stage::RefitHigh;
      return false;
    }
  }
  if (supported(fit_, 1, true)) {
    const float score = std::min(low_strength_, std::min(fit_.full[1], fit_.half[1]));
    if (score > best_.strength) {
      best_.strength = score;
      best_.eligible = updated_;
    }
  }
  next_refit(work);
  return stage_ == Stage::Idle;
}

}  // namespace espectre::clocked_detail
