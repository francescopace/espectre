/*
 * ESPectre - Experimental B/BOTH presence detector with a five-second clock
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>
#include <cstdint>

#include "breathing_recovery.h"
#include "breathing_spatial.h"
#include "csi_types.h"

namespace espectre {

/**
 * Occupancy evidence from the same admitted packets as the motion detector.
 * Use one persistent instance per link, outside the task stack. Packet means,
 * spectral analysis, and display share the same history and workspace.
 * No empty-room recording or separate motion classifier is required.
 */
class PresenceDetector {
 public:
  static constexpr uint32_t BIN_US = 500000U;    ///< Packet aggregation interval.
  static constexpr uint32_t GAP_US = 1000000U;   ///< Native resets after this much silence.
  static constexpr uint32_t MIN_PACKETS = 10U;   ///< Minimum admissions per bin.
  static constexpr uint32_t WINDOW_BINS = 60U;   ///< Minimum history for a negative decision.
  static constexpr uint32_t WINDOW_SECONDS = 30U;  ///< Initial spectral window.
  static constexpr uint32_t STRIDE_BINS = 10U;   ///< Five seconds between decisions.

  /** Drop history and votes on stream loss, suspension, or a new radio path. */
  void reset();

  /**
   * Select Balance entry and recovery for C5 HT20 on channels 1 through 14.
   * This replaces any VHT20 selection. Pass false for the default policy.
   * A profile change clears history, and a reset keeps the selected profile.
   */
  void set_c5_ht20(bool active) { set_c5_profile_(active, false); }

  /**
   * Select the C5 VHT20 entry and rate estimators for a 5 GHz link.
   * This replaces any HT20 selection. Pass false for the default policy.
   * A profile change clears history, and a reset keeps the selected profile.
   */
  void set_c5_vht20(bool active) { set_c5_profile_(false, active); }

  /**
   * Opt into shared two-frequency tracking on C5 HT20 and VHT20. This
   * replaces the spatial pair with two confirmed rates. The rate closest
   * to the previous unfiltered primary comes first. A gap or tie favors the
   * lower rate. During motion a fresh single rate requires continuity with
   * a quiet estimate or independent support in the last 30 seconds of CSI.
   * On VHT20, additional secondary estimates require a quiet minute,
   * support from current projections, and a check for ambiguous harmonics.
   * Changing the option clears history. Native enables it on both profiles.
   */
  void set_shared_breathing(bool enabled) {
    if (shared_breathing_ == enabled) return;
    shared_breathing_ = enabled;
    reset();
  }

  /**
   * Submit a selected packet and the amplitudes obtained from the same motion
   * processing call. Use a monotonic 64-bit arrival clock and the actual channel.
   * Duplicate and older samples are ignored. A channel change starts a new grid.
   * Invalid or missing bins clear the evidence without shifting the grid.
   */
  void process_packet(uint64_t sample_us, const int8_t *iq, size_t length, uint8_t channel,
                      const PacketAmplitudes &amplitudes);

#if CONFIG_ESPECTRE_HT40_PAIRS_2G || CONFIG_ESPECTRE_HT40_PAIRS_5G
  /** Process a projected HT40 grid of signed pair sums with its matching mean amplitudes. */
  void process_ht40_packet(uint64_t sample_us, const std::array<int16_t, HT20_CSI_LEN> &sums,
                           uint8_t channel, const PacketAmplitudes &amplitudes);
#endif

  /**
   * After process_packet(), submit each debounced motion evaluation at its
   * release time on the same clock. A later frame can release a selected
   * packet in the next group. A held motion state counts during readiness dips.
   */
  void observe_motion(uint64_t release_us, bool ready, bool moving);

  /**
   * Opt into cooperative processing on the packet owner task. By default each
   * closed bin is published synchronously. When enabled, call run_step() until
   * pending() is false before the next bin. Disabling completes outstanding work.
   * A reset cancels outstanding work and retains the scheduling mode.
   */
  void set_deferred(bool enabled);
  /** True while a closed bin is waiting for analysis or publication. */
  bool pending() const { return pending_; }
  /** End of the pending bin on the packet arrival clock, or zero when idle. */
  uint64_t pending_since_us() const { return pending_ ? start_ : 0; }
  /** Estimated cost of the next step on C5 in microseconds, or zero when idle. */
  uint32_t next_step_us() const;
  /** Run one spectral step or publish the complete bin. Safe when idle. */
  void run_step();

  /** True when the current decision is usable. Motion can establish occupancy early. */
  bool known() const { return decision_ != clocked_detail::Decision::Unknown; }
  /** Whether occupancy was detected. Check known() before interpreting false. */
  bool presence() const { return decision_ == clocked_detail::Decision::Occupied; }
  /** Seconds remaining until the first full signal window, rounded up. Zero while idle. */
  uint8_t warmup_s() const;
  /** Number of published half-second bins since reset, including gaps, modulo 2^32. */
  uint32_t sequence() const { return sequence_; }
  /** Whether a full window supplies a usable noise estimate for score(). */
  bool score_valid() const { return score_valid_; }
  /** Detrended amplitude energy divided by alternating-packet noise, independent of the verdict. */
  float score() const { return score_; }
  /** True when the selected signal has a measurable oscillation during occupancy. */
  bool wave_valid() const { return wave_valid_; }
  /** Signed signal normalized to three RMS, with polarity aligned across source changes. */
  float wave() const { return wave_; }
  /** Causal 8–36 cycles/min band-pass sample on the same scale as wave(). */
  float wave_filtered() const { return filtered_; }
  /** Anonymous spectral peak in cycles/min for index 0 or 1. Zero if unavailable. */
  float rate(unsigned index) const { return index < 2 ? rates_[index] : 0.0f; }

 private:
  void set_c5_profile_(bool ht20, bool vht20) {
    if (clock_.c5_ht20 == ht20 && clock_.c5_vht20 == vht20) return;
    clock_.c5_ht20 = ht20;
    clock_.c5_vht20 = vht20;
    reset();
  }

  struct Vote {
    bool moving = false;
    bool ready = false;
  };
  struct Accumulator {
    double sums[2][clocked_detail::WIDTH]{};
    uint32_t count = 0;
    bool bad = false;

    template <typename Sample>
    void add(const Sample *iq, size_t length, const PacketAmplitudes &amplitudes);
    bool finish(float *signal, float *noise) const;
  };

  void begin_(uint64_t sample_us, uint8_t channel);
  bool admit_packet_(uint64_t sample_us, uint8_t channel, bool ht40 = false);
  void clear_result_();
  bool vht20_tracking_() const {
    return shared_breathing_ && clock_.c5_vht20 && channel_ > 14 && !ht40_;
  }
  void close_bin_();
  void finish_bin_(bool deadline = false);
  void end_scan_();
  void advance_(uint64_t sample_us);

  clocked_detail::Clocked clock_;
  // Only one scan owns this memory at a time. Restore the occupancy
  // workspace before publishing the usual display waveform.
  union {
    clocked_detail::Scratch work_{};
    clocked_detail::BreathingSpectrum spectrum_;
    clocked_detail::RecoveryWork recovery_work_;
    clocked_detail::SpatialWork spatial_work_;
  };
  clocked_detail::BreathingProjections breathing_;
  clocked_detail::BreathingRecovery recovery_;
  clocked_detail::Vht20Breathing vht20_{};
  enum class Scan : uint8_t { Idle, Pair, Recovery, Spatial };
  Scan scan_ = Scan::Idle;
  bool shared_breathing_ = false, filter_primary_ = false, ht40_ = false;
  bool refine_secondary_ = false;
  uint8_t view_ = 3;
  clocked_detail::Tick result_{};
  Accumulator bin_;
  Vote votes_, future_;
  uint64_t start_ = 0, last_ = 0, future_start_ = 0;
  uint32_t sequence_ = 0;
  uint8_t channel_ = 0;
  uint8_t published_warmup_ = 0;
  bool deferred_ = false, pending_ = false, valid_bin_ = false, grouped_ = false, motion_ready_ = false;
  clocked_detail::Decision decision_ = clocked_detail::Decision::Unknown;
  bool score_valid_ = false, wave_valid_ = false;
  float score_ = 0, rates_[2]{}, wave_ = 0, filtered_ = 0;
};

}  // namespace espectre
