/*
 * ESPectre - Cooperative scheduling for a single sensing loop
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstdint>

namespace espectre {

/**
 * Share one loop's time between CSI, presence, and optional reporting.
 * Own one instance per frontend and use it only on the loop task. Call begin()
 * before servicing Wi-Fi and delay_ms() after servicing the frontend. Times
 * are monotonic microseconds. The 10 ms target is a soft budget.
 */
class SensingLoopBudget {
 public:
  /** Start a cycle. Only a pipeline with active presence processing opts in. */
  void begin(uint64_t now_us) {
    // Reserve the next cycle only. A stopped service may never call us
    // again to clear its outstanding retry.
    if (!retry_) {
      diagnostics_wait_ = 0;
      telemetry_wait_ = false;
      heartbeat_wait_ = false;
    }
    start_us_ = now_us;
    active_ = motion_ = work_ = backlog_ = retry_ = resume_ = false;
  }

  /** Enable scheduling for this cycle once the detector has a closed bin. */
  void activate() { active_ = true; }

  /** Reserve the current cycle for a motion evaluation, regardless of its duration. */
  void note_motion() { motion_ = true; }

  /** After processing a frame, decide whether to leave the remaining FIFO for an early retry. */
  bool yield_frames(uint64_t now_us) {
    backlog_ = active_ && (motion_ || elapsed_(now_us) >= FRAME_LIMIT_US);
    return backlog_;
  }

  /**
   * Reserve one bounded presence step. Near the next half-second boundary,
   * give unfinished work priority over replaceable telemetry. Always leave
   * headroom for the runtime snapshot and frontend services.
   */
  bool reserve_step(uint64_t now_us, uint64_t age_us, uint32_t estimate_us, bool queued) {
    if (!active_ || motion_) return false;
    if ((queued || heartbeat_wait_) && age_us < 360000U) return false;
    if ((backlog_ || diagnostics_wait_ || telemetry_wait_) && age_us < 385000U) return false;
    // Leave room for a full first step. Shorten only batches with slack.
    const uint32_t limit_us = work_ && age_us < 320000U ? 4800U : (age_us > 362000U ? 6850U : 5950U);
    if (elapsed_(now_us) + estimate_us > limit_us) {
      // Start a fresh cycle after yielding, without increasing the current
      // batch or carrying telemetry/diagnostic retry state across cycles.
      resume_ = work_;
      return false;
    }
    work_ = true;
    return true;
  }

  /** Allow one early retry for a due periodic status callback on a loaded cycle. */
  bool defer_heartbeat(uint64_t now_us) {
    heartbeat_wait_ = active_ && !heartbeat_wait_ && (motion_ || work_ || elapsed_(now_us) >= 4200U);
    if (heartbeat_wait_) retry_ = true;
    return heartbeat_wait_;
  }

  /** Hold replaceable movement telemetry for at most one loaded cycle. */
  bool defer_telemetry(uint64_t now_us) {
    telemetry_wait_ = active_ && !telemetry_wait_ && motion_ && elapsed_(now_us) > 6100U;
    if (telemetry_wait_) retry_ = true;
    return telemetry_wait_;
  }

  /** Allow at most three early retries for a diagnostics read at the head of the queue. */
  bool defer_diagnostics(bool requested, uint64_t now_us) {
    if (requested && active_ && diagnostics_wait_ < 3 &&
        (motion_ || work_ || elapsed_(now_us) >= FRAME_LIMIT_US)) {
      ++diagnostics_wait_;
      retry_ = true;
      return true;
    }
    diagnostics_wait_ = 0;
    return false;
  }

  /** Recommended wait in milliseconds. Always yield at least one millisecond. */
  uint32_t delay_ms(uint64_t now_us) const {
    if (!active_) return 10U;
    if (backlog_ || retry_ || resume_) return 1U;
    const uint64_t used_ms = elapsed_(now_us) / 1000U;
    return used_ms >= 9U ? 1U : 10U - static_cast<uint32_t>(used_ms);
  }

 private:
  // Leave room for an inference on the next frame and the frontend tail.
  static constexpr uint32_t FRAME_LIMIT_US = 1550U;
  uint64_t elapsed_(uint64_t now_us) const { return now_us - start_us_; }
  uint64_t start_us_ = 0;
  bool active_ = false, motion_ = false, work_ = false, backlog_ = false;
  bool resume_ = false;
  bool telemetry_wait_ = false, retry_ = false;
  bool heartbeat_wait_ = false;
  uint8_t diagnostics_wait_ = 0;
};

}  // namespace espectre
