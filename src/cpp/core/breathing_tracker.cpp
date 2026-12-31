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
constexpr float MATCH = RATE_TOLERANCE, CONFIRMED_DB = 6.f, NEW_DB = 8.f;
constexpr int MATCH_BINS = static_cast<int>(10 * MATCH);
constexpr unsigned RECOVERY_STEPS = 24;  // 120 seconds at a five-second cadence.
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

float partner(float primary, const Rates &pair) noexcept {
  const unsigned closer = std::abs(primary - pair[1]) < std::abs(primary - pair[0]);
  const float other = pair[1 - closer];
  if (std::abs(primary - pair[closer]) > MATCH) return 0;
  return separated(std::min(primary, other), std::max(primary, other)) ? other : 0;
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
    if (peaks[k].db < (confirmed ? CONFIRMED_DB : NEW_DB) || !supported(fit, k, confirmed)) continue;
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
  recovery_ = {};
  evidence_ = {};
  age_ = 0;
  rates[0] = rates[1] = 0;
}

void BreathingTracker::reset_projections() noexcept {
  const Pair displayed = recovery_.displayed;
  reset();
  recovery_.displayed = displayed;
}

void BreathingTracker::begin(const float (*signals)[120], unsigned valid_mask) noexcept {
  if (!signals || !(valid_mask & ((1U << VIEWS) - 1))) {
    reset();
    return;
  }
  signals_ = signals;
  evidence_.primary = 0;
  mask_ = valid_mask;
  rates[0] = rates[1] = 0;
  if (anchor_[0] > 0 && ++age_ > REACQUIRE) anchor_ = {};
  for (auto &pair : nearby_) pair = {};
  view_ = proposals_ = 0;
  stage_ = Stage::Start;
}

void BreathingTracker::start_recovery(float primary) noexcept {
  evidence_ = {};
  evidence_.primary = primary;
  if (!recovery_.anchor[0]) return;
  if (++recovery_.age > RECOVERY_STEPS) {
    recovery_.anchor = {};
    return;
  }
  evidence_.reference = partner(primary, recovery_.anchor);
}

void BreathingTracker::FitCache::consider(unsigned view, const SpectralPeak (&pair)[2],
                                           const PairPower &fit) noexcept {
  if (pair[0].db < CONFIRMED_DB || pair[1].db < CONFIRMED_DB ||
      !supported(fit, 0, true) || !supported(fit, 1, true)) return;
  const float rate = partner(primary, {pair[0].rate, pair[1].rate});
  if (!rate) return;
  const float score = std::min(fit.full[0], fit.full[1]);
  if (score > strength && std::abs(rate - reference) <= MATCH) {
    strength = score;
    secondary = .5f * (rate + reference);
  }

  // At most four combinations span a primary and a distinct secondary
  // among four peaks (two times two). Keep the original fit order.
  const bool strong = pair[0].db >= NEW_DB && pair[1].db >= NEW_DB &&
                      supported(fit, 0, false) && supported(fit, 1, false);
  for (auto &vote : votes[view]) {
    if (vote) continue;
    const auto bin = static_cast<std::int16_t>(10 * rate + .5f);
    vote = strong ? bin : -bin;
    break;
  }
}

float BreathingTracker::FitCache::consensus() const noexcept {
  // A strong fit needs support from a different projection. Each view has
  // one vote in each neighborhood, even if several combinations qualify.
  int medians[12];
  unsigned n = 0;
  for (const auto &row : votes) {
    for (int center : row) {
      if (center <= 0) continue;
      int group[VIEWS];
      unsigned size = 0;
      for (const auto &view : votes) {
        int near = 0;
        for (int vote : view)
          if (vote && std::abs(std::abs(vote) - center) <= MATCH_BINS) near = std::abs(vote);
        if (near) group[size++] = near;
      }
      if (size < 2) continue;
      // Preserve half-bin medians exactly until the final conversion.
      const int median = size == 2 ? group[0] + group[1]
                                   : 2 * std::clamp(group[2], std::min(group[0], group[1]), std::max(group[0], group[1]));
      unsigned pos = n++;
      while (pos && medians[pos - 1] > median) {
        medians[pos] = medians[pos - 1];
        --pos;
      }
      medians[pos] = median;
    }
  }
  if (!n || medians[n - 1] - medians[0] > 2 * MATCH_BINS) return 0;
  return .025f * (medians[(n - 1) / 2] + medians[n / 2]);
}

float BreathingTracker::recover(float primary, float original) noexcept {
  if (original > 0) {
    recovery_.anchor = {std::min(primary, original), std::max(primary, original)};
    recovery_.age = 0;
    recovery_.repeats = 0;
    recovery_.previous = 0;
    return original;
  }
  if (!primary || primary != evidence_.primary) {
    recovery_.repeats = 0;
    recovery_.previous = 0;
    return 0;
  }
  const float fresh = evidence_.consensus();
  if (!fresh) recovery_.repeats = 0;
  else if (std::abs(fresh - recovery_.previous) > MATCH) recovery_.repeats = 1;
  else if (recovery_.repeats < JOINT) ++recovery_.repeats;
  recovery_.previous = fresh;
  const float rate = evidence_.secondary;
  if (rate && separated(std::min(primary, rate), std::max(primary, rate))) return rate;
  return recovery_.repeats == JOINT && separated(std::min(primary, fresh), std::max(primary, fresh)) ? fresh : 0;
}

bool BreathingTracker::FitCache::ambiguous(float rate) const noexcept {
  unsigned views = 0;
  for (const auto &row : peaks) {
    for (auto bin : row) {
      if (!bin) continue;
      const float peak = bin * .1f;
      if (std::abs(peak - 2 * rate) <= MATCH || std::abs(2 * peak - rate) <= MATCH) {
        if (++views >= 2) return true;
        break;
      }
    }
  }
  return false;
}

float BreathingTracker::guard(float primary, float secondary) noexcept {
  const Pair current{std::min(primary, secondary), std::max(primary, secondary)};
  const bool original = recovery_.anchor[0] && recovery_.age == 0;
  if (!original && secondary > 0) {
    const auto &last = recovery_.displayed;
    if (last[0] && !matches(last, current)) secondary = 0;
    // On the first miss after an original pair, avoid bridging to a
    // competing octave visible on at least two projections.
    else if (recovery_.age == 1 && (evidence_.ambiguous(primary) || evidence_.ambiguous(secondary))) secondary = 0;
  }
  recovery_.displayed = secondary > 0 ? current : Pair{};
  return secondary;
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
    if (recovery_.age == 1 && evidence_.primary) {
      for (unsigned i = 0; i < spectrum_.count; ++i) {
        const auto &peak = spectrum_.peaks[i];
        if (peak.db >= CONFIRMED_DB)
          evidence_.peaks[view_][i] = static_cast<std::uint16_t>(10 * peak.rate + .5f);
      }
    }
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
    if (evidence_.primary) evidence_.consider(view_, peaks_, fit_);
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
