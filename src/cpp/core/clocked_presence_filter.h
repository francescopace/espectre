/*
 * ESPectre - Internal B/BOTH spectral filter and five-second clock
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "breathing_tracker.h"

namespace espectre::clocked_detail {

using U8 = std::uint8_t;
constexpr unsigned WIDTH = 17;
using CosineBasis = std::array<std::array<float, 3>, 28>;
extern const CosineBasis AMPLITUDE_BASIS;
// Remove the mean and linear trend on a 40, 60, 70, or 110 sample window.
// The ten-sample group check removes the mean alone.
void center(float *x, int n) noexcept;
enum class Band : U8 { GHz2, GHz5 };
enum class Decision : U8 { Empty, Occupied, Unknown };

// The signal and its interleaved noise estimate use the same coordinate
// system: twelve amplitude shares, three projections, and a complex closure.
struct Bin {
  const float (&signal)[WIDTH];
  const float (&noise)[WIDTH];
  bool valid;
};

struct Evidence {
  bool motion, weak, periodic, small, anchor, adaptive, line, common;
};

struct Features {
  float amp5, phase5, uncertainty, p_ratio, p_band, amp, angle, blend;
  float dominant, strength;
};

struct Tick {
  Decision on;
  // Amplitude evidence is independent of the motion and temporal votes.
  bool power_known;
  bool diffuse;  // HT20 entry check on the three amplitude projections.
  U8 spatial_cpm;  // Original primary bin before sub-bin interpolation.
  float score, rates[2];
  Evidence e;
  Features f;
};

// One workspace per active scan, off the task stack. The three amplitude
// noise views only need the short window. This leaves room for partial sums
// across calls without retaining a second copy of the input history.
struct Scratch {
  float col[4][110], phase_noise[110], noise[3][60];
  float total[4];
  int cursor;
  struct Spatial {
    float primary_noise, adaptive_noise, ratio, band[3];
    std::array<float, 3> axis;
  } spatial;
  struct Line {
    struct Peak {
      float fit, frequency;
      bool phase_match;
    } peaks[3];
    float noise;
    bool joint;
  } line;
  struct Energy {
    float floor[4], power[4], best, strongest;
    U8 winner;
    bool check_diffuse;
  } energy;
};

// A projected direction is fixed between decisions. The stronger primary
// share can change on any complete bin. Keep the last source for alignment.
struct WaveSource {
  enum Channel : U8 { Low, High, Projected, None };
  Channel channel = None;
  std::array<float, 3> axis{};
};

// VHT20 only. These votes affect entry, never the existing hold/expiry policy.
struct EntryGate {
  U8 ticks = 0, recent = 0, periodic_run = 0, agreement = 0, quiet = 0, gaps = 0;
  bool cold = true, armed = false, strong = false, fast = false;
  void observe(float blend) noexcept;
};

struct Memory {
  float mean[12]{}, scatter = 0;
  bool on = false;
  U8 age = 12, n = 0, outside = 0, streak = 0, votes = 0, support = 0;
  U8 recovery = 0;  // HT20 groups remaining after the last complete ON decision.
  EntryGate entry;
  bool checking_entry() const noexcept { return !on && entry.ticks < 11; }
  void prepare_entry(const Evidence &e, const Features &f, bool confirmed) noexcept;
  bool update(const float *profile, Evidence &e, const Features &f, bool vht20, bool defined) noexcept;
};

struct State {
  // Long ring: three projections, complex closure, and complex closure noise.
  // Short ring: three noise projections and five signal/noise projection pairs.
  float aux[110][7]{}, short_ring[60][13]{}, profile[12]{};
  float m2 = 0, noise = 0;
  Memory memory;
  float rate_previous = 0, rate_older = 0, displayed_primary = 0;
  U8 aux_pos = 0, short_pos = 0, used = 0, group_bins = 0, hits = 0;
  std::array<float, 3> projection{};
  WaveSource previous;
  bool inverted = false;
  void clear() noexcept;
  bool ingest(const Bin &bin) noexcept;
  void views(int n, Scratch &work) const noexcept;
  void prepare_spatial(Scratch &work, Tick &out) const noexcept;
  bool scan_spatial(Scratch &work, Tick &out, bool refine) noexcept;
  float trace(const WaveSource &source, float *values) const noexcept;
  void prepare_line(Scratch &work) const noexcept;
  bool scan_line(Scratch &work, Tick &out) const noexcept;
  void prepare_energy(Scratch &work, bool check_entry) const noexcept;
  bool scan_energy(Scratch &work, Tick *out, bool vht20, bool balance) noexcept;
  float confirm_rate(float current) noexcept;
  void finish_rates(Tick &out, bool vht20, bool balance) noexcept;
  void group_features(Scratch &work, Tick &out) const noexcept;
  void decide(Tick &out, Band band, bool vht20, bool balance) noexcept;
};

// One instance per link. A band change starts a fresh ten-slot group. A
// missing slot clears history, but independent motion still wins that tick.
struct Clocked {
  enum class Stage : U8 { Idle, PrepareSpatial, Spatial, PrepareLine, Line, PrepareEnergy, Energy };
  State core{};
  Band band = Band::GHz2;
  U8 slot = 0;
  bool incomplete = false;
  bool c5_vht20 = false;
  bool c5_ht20 = false;
  Stage stage = Stage::Idle;
  void reset(Band next) noexcept;
  // Start one bin. True marks a five-second decision. Finish pending work
  // before the next bin or waveform, even for an intermediate entry check.
  bool begin(const Bin &bin, bool moving, Scratch &work, Tick &out) noexcept;
  bool pending() const noexcept { return stage != Stage::Idle; }
  unsigned cost_us() const noexcept;
  // Reuse the same workspace and output until true. A reset cancels the scan.
  bool step(Scratch &work, Tick &out) noexcept;
  // Supply every 500 ms slot and the accumulated motion vote for its group.
  // Return true and write out only at the five-second boundary.
  bool push(const Bin &bin, bool moving, Scratch &work, Tick &out) noexcept;
  // Evaluate the current sample after a complete bin, including
  // samples between decisions. Both outputs use the same scale and polarity.
  bool waveform(Scratch &work, float &wave, float &filtered) noexcept;
};

static_assert(sizeof(Clocked) <= 6400 && sizeof(Scratch) <= 3520);

// Keep the three filtered signals even before the occupancy gate opens.
// The display selector and the independent adaptive axis use different gates.
struct BreathingProjections {
  BreathingTracker tracker{};
  void reset() noexcept;
  void sample(unsigned view, const State &state, Scratch &work, bool grouped) noexcept;
  bool start(const Tick &tick, bool motion_ready) noexcept;

 private:
  float waves_[3][120]{};
  U8 available_[3]{}, quiet_ = 0;
  std::array<float, 3> axis_{};
  bool inverted_ = false;
};

static_assert(sizeof(BreathingProjections) <= 2048);

}  // namespace espectre::clocked_detail
