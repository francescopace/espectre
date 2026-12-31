/*
 * ESPectre - Experimental B/BOTH occupancy detector
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "presence_detector.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <type_traits>

namespace espectre {
namespace {

using clocked_detail::Band;
using clocked_detail::Decision;
using clocked_detail::WIDTH;
constexpr uint64_t INTERVAL = PresenceDetector::BIN_US;
constexpr uint64_t PERIOD = INTERVAL * PresenceDetector::STRIDE_BINS;
static_assert(PERIOD == 5000000U && HT20_SELECTED_BAND_SIZE == 12);

struct Phasor {
  float re, im;
  Phasor operator+(Phasor b) const { return {re + b.re, im + b.im}; }
  Phasor operator*(Phasor b) const {
    return {re * b.re - im * b.im, re * b.im + im * b.re};
  }
  Phasor conj() const { return {re, -im}; }
  float power() const { return re * re + im * im; }
  Phasor unit() const {
    const float scale = 1.0f / std::max(std::sqrt(power()), 1e-12f);
    return {re * scale, im * scale};
  }
};

template <typename Sample>
Phasor sample(const Sample *iq, unsigned tone) {
  return {static_cast<float>(iq[2 * tone + 1]), static_cast<float>(iq[2 * tone])};
}

// Remove a linear phase ramp before combining the three subbands. The two
// outer phases minus twice the center phase also reject common rotation.
template <typename Sample>
Phasor closure(const Sample *iq, uint32_t negative, uint32_t positive, Phasor adjacent) {
  const Phasor step = adjacent.power() ? adjacent.conj().unit() : Phasor{1, 0};
  Phasor rotation{1, 0}, parts[3]{};
  for (unsigned k = 1; k <= 28; ++k) {
    rotation = rotation * step;
    const unsigned left = k > 10 ? 0 : 1, right = k > 10 ? 2 : 1;
    if (negative & (1U << k)) parts[left] = parts[left] + sample(iq, 32 - k) * rotation.conj();
    if (positive & (1U << k)) parts[right] = parts[right] + sample(iq, 32 + k) * rotation;
  }
  const Phasor middle = parts[1].unit().conj();
  return (parts[0].unit() * parts[2].unit()) * (middle * middle);
}

template <typename Sample>
bool packet_features(const Sample *iq, const PacketAmplitudes &packet, float *out) {
  if (!(packet.energy > 0)) return false;
  float total = 0;
  for (float v : packet.neighborhoods) total += v;
  if (!(total > 0)) return false;
  const float inverse = 1.0f / total;
  for (unsigned i = 0; i < HT20_SELECTED_BAND_SIZE; ++i) out[i] = packet.neighborhoods[i] * inverse;

  const auto &magnitude = packet.tones;
  const float norm = std::sqrt(packet.energy);
  const float minimum = norm * 0.0133630621f;  // 10% of RMS amplitude across 56 active tones.
  // Phase normalization cancels the factor of two. Scale the clipping
  // threshold once so that a half-unit below 127 still contributes.
  constexpr float clip = std::is_same_v<Sample, int16_t> ? 254.0f : 127.0f;
  uint32_t negative = 0, positive = 0;
  Phasor adjacent{}, previous_left{}, previous_right{};
  const auto masked = [&](unsigned tone, unsigned k, uint32_t &mask) {
    const Phasor v = sample(iq, tone);
    if (magnitude[tone] < minimum || std::abs(v.re) >= clip || std::abs(v.im) >= clip) return Phasor{};
    mask |= 1U << k;
    return v;
  };
  out[12] = out[13] = out[14] = 0;
  for (unsigned k = 1; k <= 28; ++k) {
    const float a = magnitude[32 - k], b = magnitude[32 + k];
    const auto &basis = clocked_detail::AMPLITUDE_BASIS[28 - k];
    out[12] += (a - b) * basis[0];
    out[13] += (a + b) * basis[1];
    out[14] += (a - b) * basis[2];
    const auto left = masked(32 - k, k, negative), right = masked(32 + k, k, positive);
    adjacent = adjacent + previous_left * left.conj() + right * previous_right.conj();
    previous_left = left;
    previous_right = right;
  }
  const float scale = 1.0f / norm;
  for (unsigned i = 12; i < 15; ++i) out[i] *= scale;
  const auto phase = closure(iq, negative, positive, adjacent);
  out[15] = phase.re;
  out[16] = phase.im;
  return true;
}

}  // namespace

template <typename Sample>
void PresenceDetector::Accumulator::add(const Sample *iq, size_t length, const PacketAmplitudes &packet) {
  float features[WIDTH];
  if (bad || !iq || length != HT20_CSI_LEN || !packet_features(iq, packet, features)) {
    bad = true;
    return;
  }
  auto &sum = sums[count++ & 1U];
  for (unsigned j = 0; j < WIDTH; ++j) sum[j] += features[j];
}

bool PresenceDetector::Accumulator::finish(float *signal, float *noise) const {
  if (bad || count < PresenceDetector::MIN_PACKETS) return false;
  const double even = (count + 1U) / 2U, odd = count / 2U;
  const double scale = std::sqrt(even * odd) / count;
  const double mean = 1.0 / count, left = scale / even, right = scale / odd;
  for (unsigned j = 0; j < WIDTH; ++j) {
    const double a = sums[0][j], b = sums[1][j];
    signal[j] = static_cast<float>((a + b) * mean);
    noise[j] = static_cast<float>(a * left - b * right);
  }
  return true;
}

void PresenceDetector::clear_result_() {
  decision_ = Decision::Unknown;
  score_valid_ = wave_valid_ = false;
  score_ = wave_ = filtered_ = rates_[0] = rates_[1] = 0;
}

void PresenceDetector::begin_(uint64_t sample_us, uint8_t channel) {
  end_scan_();
  breathing_.reset();
  recovery_.reset();
  filter_primary_ = refine_secondary_ = false;
  vht20_.reset();
  view_ = 3;
  clock_.reset(channel > 14 ? Band::GHz5 : Band::GHz2);
  pending_ = false;
  channel_ = channel;
  start_ = last_ = sample_us;
  sequence_ = 0;
  bin_ = {};
  votes_ = future_ = {};
  future_start_ = 0;
  clear_result_();
}

void PresenceDetector::reset() { begin_(0, 0); }

uint8_t PresenceDetector::warmup_s() const {
  if (pending_) return published_warmup_;
  if (!channel_ || clock_.core.used >= WINDOW_BINS) return 0;
  return static_cast<uint8_t>((WINDOW_BINS - clock_.core.used + 1U) / 2U);
}

void PresenceDetector::set_deferred(bool enabled) {
  if (!enabled) finish_bin_();
  deferred_ = enabled;
}

void PresenceDetector::end_scan_() {
  if (scan_ == Scan::Idle) return;
  scan_ = Scan::Idle;
  new (&work_) clocked_detail::Scratch{};
}

void PresenceDetector::finish_bin_(bool deadline) {
  while (pending_) {
    // Drop late refinements at the next boundary. An unfinished recovery
    // leaves the rejected primary suppressed, never an old rate.
    if (deadline && scan_ != Scan::Idle) {
      if (scan_ == Scan::Pair || scan_ == Scan::Spatial) {
        breathing_.tracker.reset();
        vht20_.reset();
        refine_secondary_ = false;
      }
      end_scan_();
    }
    run_step();
  }
}

void PresenceDetector::close_bin_() {
  // A sparse packet stream can cross two boundaries at once. Finish the
  // previous bin before reusing its workspace or advancing the signal rings.
  finish_bin_(true);
  published_warmup_ = warmup_s();
  float signal[WIDTH], noise[WIDTH];
  valid_bin_ = bin_.finish(signal, noise);
  const clocked_detail::Bin input{signal, noise, valid_bin_};
  bin_ = {};
  start_ += INTERVAL;
  result_ = {};
  if (vht20_tracking_()) vht20_.before_ingest(clock_.core);
  grouped_ = clock_.begin(input, votes_.moving, work_, result_);
  refine_secondary_ = grouped_ && vht20_tracking_();
  if (vht20_tracking_() && !clock_.core.used) vht20_.reset();
  if (shared_breathing_ && (clock_.band == Band::GHz5 ? clock_.c5_vht20 : clock_.c5_ht20)) {
    if (clock_.core.used) recovery_.sample(clock_.core, signal);
    else recovery_.reset();
    if (clock_.core.used >= WINDOW_BINS) view_ = 0;
    else breathing_.reset();
  }
  if (grouped_) {
    // Latch the completed group's votes before accepting any new releases.
    motion_ready_ = votes_.ready;
    votes_ = {};
    if (future_start_ == start_) {
      votes_ = future_;
      future_ = {};
      future_start_ = 0;
    }
  }
  pending_ = true;
  if (!deferred_) finish_bin_();
}

uint32_t PresenceDetector::next_step_us() const {
  if (!pending_) return 0;
  if (scan_ != Scan::Idle) return 1100U;
  // Reserve time for waveform selection and publication after the last scan.
  return clock_.pending() ? clock_.cost_us() : 2150U;
}

void PresenceDetector::run_step() {
  if (!pending_) return;
  if (clock_.pending()) {
    clock_.step(work_, result_);
    return;
  }
  if (view_ < 3) {
    breathing_.sample(view_++, clock_.core, work_, grouped_);
    if (view_ == 3 && grouped_) {
      result_.rates[1] = 0;
      filter_primary_ = true;
      if (breathing_.start(result_, motion_ready_)) {
        if (vht20_tracking_()) breathing_.tracker.start_recovery(result_.rates[0]);
        new (&spectrum_) clocked_detail::BreathingSpectrum{};
        scan_ = Scan::Pair;
      }
    }
    return;
  }
  if (scan_ == Scan::Pair) {
    if (!breathing_.tracker.step(spectrum_)) return;
    end_scan_();
    const auto &pair = breathing_.tracker.rates;
    if (pair[1] > 0) {
      // Only reorder the display. The tracker keeps its low and high anchors.
      const float previous = recovery_.previous();
      const bool high_first = previous > 0 && std::abs(pair[1] - previous) < std::abs(pair[0] - previous);
      result_.rates[0] = pair[high_first ? 1 : 0];
      result_.rates[1] = pair[high_first ? 0 : 1];
    }
    return;
  }
  if (filter_primary_) {
    filter_primary_ = false;
    if (recovery_.begin(result_, motion_ready_)) {
      new (&recovery_work_) clocked_detail::RecoveryWork;
      scan_ = Scan::Recovery;
      return;
    }
  }
  if (scan_ == Scan::Recovery) {
    if (recovery_.step(clock_.core, recovery_work_, result_)) end_scan_();
    return;
  }
  if (refine_secondary_) {
    refine_secondary_ = false;
    if (!motion_ready_ || result_.e.motion || result_.on != Decision::Occupied) {
      // A veto must not add another step after motion recovery.
      vht20_.reset();
    } else {
      new (&spatial_work_) clocked_detail::SpatialWork;
      scan_ = Scan::Spatial;
      if (vht20_.begin(clock_.core, spatial_work_, result_)) return;
    }
  } else if (scan_ == Scan::Spatial && !vht20_.step(spatial_work_)) {
    return;
  }
  if (scan_ == Scan::Spatial) {
    vht20_.finish(result_, breathing_.tracker);
    end_scan_();
    return;
  }
  pending_ = false;
  ++sequence_;
  if (!valid_bin_) clear_result_();
  if (grouped_) {
    // Positive motion can precede spectral readiness. Never infer absence
    // from a missing motion evaluation or an undefined noise estimate.
    decision_ = result_.on;
    if (decision_ == Decision::Empty && !(result_.power_known && motion_ready_)) decision_ = Decision::Unknown;
    score_valid_ = result_.power_known && known();
    score_ = score_valid_ ? result_.score : 0;
    for (unsigned i = 0; i < 2; ++i) rates_[i] = score_valid_ && presence() ? result_.rates[i] : 0;
  }
  wave_valid_ = score_valid_ && presence() && clock_.waveform(work_, wave_, filtered_);
  if (!wave_valid_) wave_ = filtered_ = 0;
}

void PresenceDetector::advance_(uint64_t sample_us) {
  // Skip fully missing groups in constant time, retaining the original
  // grid and last closed group. Never replay a backlog in the runtime loop.
  if (sample_us - start_ >= 2 * PERIOD) {
    finish_bin_(true);
    const uint64_t group = start_ - clock_.slot * INTERVAL;
    const uint64_t skip = (sample_us - group) / PERIOD - 1;
    const uint64_t next = group + skip * PERIOD;
    sequence_ += static_cast<uint32_t>((next - start_) / INTERVAL);
    start_ = next;
    clock_.reset(clock_.band);
    vht20_.reset();
    breathing_.reset();
    recovery_.reset();
    bin_ = {};
    votes_ = future_start_ == start_ ? future_ : Vote{};
    if (future_start_ <= start_) {
      future_ = {};
      future_start_ = 0;
    }
  }
  while (sample_us - start_ >= INTERVAL) close_bin_();
}

bool PresenceDetector::admit_packet_(uint64_t sample_us, uint8_t channel, bool ht40) {
  if (!channel) {
    reset();
    return false;
  }
  if (channel_ != channel || ht40_ != ht40) {
    begin_(sample_us, channel);
    ht40_ = ht40;
  } else if (sample_us <= last_) return false;
  last_ = sample_us;
  advance_(sample_us);
  return true;
}

void PresenceDetector::process_packet(uint64_t sample_us, const int8_t *iq, size_t length,
                                      uint8_t channel, const PacketAmplitudes &amplitudes) {
  if (admit_packet_(sample_us, channel)) bin_.add(iq, length, amplitudes);
}

#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
void PresenceDetector::process_ht40_packet(uint64_t sample_us, const std::array<int16_t, HT20_CSI_LEN> &sums,
                                          uint8_t channel, const PacketAmplitudes &amplitudes) {
  if (admit_packet_(sample_us, channel, true)) bin_.add(sums.data(), sums.size(), amplitudes);
}
#endif

void PresenceDetector::observe_motion(uint64_t release_us, bool ready, bool moving) {
  if (!channel_ || release_us < last_) return;
  const uint64_t group = start_ - clock_.slot * INTERVAL;
  Vote *vote = &votes_;
  if (release_us - group >= PERIOD) {
    // The sampler can hold at most one candidate awaiting release.
    future_start_ = group + ((release_us - group) / PERIOD) * PERIOD;
    vote = &future_;
  }
  vote->ready |= ready;
  vote->moving |= moving;
}

}  // namespace espectre
