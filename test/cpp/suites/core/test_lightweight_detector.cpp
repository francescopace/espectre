/*
 * ESPectre - LightweightDetector Unit Tests
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#define private public
#define protected public
#include "lightweight_detector.h"
#include "presence_detector.h"
#undef protected
#undef private

#include <cmath>

#include "detector_state_contract.h"

using namespace espectre;

void setUp(void) {}
void tearDown(void) {}

void test_lightweight_detector_uses_probability_scale(void) {
  LightweightDetector detector;
  TEST_ASSERT_EQUAL_STRING("Lightweight", detector.get_name());
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, LIGHTWEIGHT_DEFAULT_THRESHOLD, detector.get_threshold());
  TEST_ASSERT_TRUE(detector.set_threshold(0.75f));
  TEST_ASSERT_FALSE(detector.set_threshold(1.01f));
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.75f, detector.get_threshold());
}

void test_lightweight_detector_logit_matches_exported_linear_fusion(void) {
  LightweightDetector detector;
  const float logit = detector.calculate_logit_(LIGHTWEIGHT_AUTOCORR_CENTER,
      LIGHTWEIGHT_TURB_IQR_OVER_MEAN_AGGR_CENTER);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, LIGHTWEIGHT_INTERCEPT, logit);
  TEST_ASSERT_FLOAT_WITHIN(
      1e-6f,
      LIGHTWEIGHT_INTERCEPT + LIGHTWEIGHT_AUTOCORR_WEIGHT +
          LIGHTWEIGHT_TURB_IQR_OVER_MEAN_AGGR_WEIGHT,
      detector.calculate_logit_(LIGHTWEIGHT_AUTOCORR_CENTER + LIGHTWEIGHT_AUTOCORR_SCALE,
          LIGHTWEIGHT_TURB_IQR_OVER_MEAN_AGGR_CENTER +
              LIGHTWEIGHT_TURB_IQR_OVER_MEAN_AGGR_SCALE));
}

void test_lightweight_detector_hampel_master_switch_controls_turbulence(void) {
  LightweightDetector detector;
  detector.configure_hampel(true, 5U, 3.0f);
  TEST_ASSERT_TRUE(detector.hampel_state_.enabled);
  TEST_ASSERT_TRUE(detector.aggregated_turbulence_.hampel_enabled());

  detector.configure_hampel(false, 5U, 3.0f);
  TEST_ASSERT_FALSE(detector.hampel_state_.enabled);
  TEST_ASSERT_FALSE(detector.aggregated_turbulence_.hampel_enabled());
}

void test_lightweight_detector_owns_aggregated_turbulence_ring(void) {
  LightweightDetector detector;
  TEST_ASSERT_TRUE(detector.is_valid());
  TEST_ASSERT_NOT_NULL(detector.aggregated_turbulence_buffer_.get());
  TEST_ASSERT_EQUAL(detector.get_window_size(), detector.aggregated_turbulence_.capacity());
  TEST_ASSERT_EQUAL(0, detector.aggregated_turbulence_.count());
}

void test_filtered_turbulence_ring_skips_large_missing_runs(void) {
  float storage[4];
  float scratch[4];
  FilteredTurbulenceRing ring;
  ring.bind(storage, 4U);
  ring.add(1.0f);
  ring.add(2.0f);

  ring.advance_missing_slots(9U);
  TEST_ASSERT_EQUAL(4, ring.count());
  TEST_ASSERT_EQUAL(0, ring.valid_count());

  ring.add(3.0f);
  uint16_t count = 0U;
  const float *ordered = ring.ordered_view(scratch, 4U, count);
  TEST_ASSERT_NOT_NULL(ordered);
  TEST_ASSERT_EQUAL(4, count);
  TEST_ASSERT_TRUE(std::isnan(ordered[0]));
  TEST_ASSERT_TRUE(std::isnan(ordered[1]));
  TEST_ASSERT_TRUE(std::isnan(ordered[2]));
  TEST_ASSERT_EQUAL_FLOAT(3.0f, ordered[3]);
}

namespace {

float logit(float probability) { return std::log(probability / (1.0f - probability)); }

float adapted_from_constant_evidence(uint8_t samples, float value) {
  LightweightDetector detector;
  detector.startup_logit_count_ = samples;
  for (uint8_t i = 0U; i < samples; i++) {
    detector.startup_logits_[i] = value;
  }
  detector.on_startup_calibration_complete();
  return detector.adapted_threshold_;
}

}  // namespace

void test_lightweight_detector_startup_q95_adapts_threshold(void) {
  LightweightDetector detector;
  detector.startup_logit_count_ = LIGHTWEIGHT_STARTUP_MIN_SAMPLES;
  for (uint8_t i = 0U; i < detector.startup_logit_count_; i++) {
    detector.startup_logits_[i] = -1.0f + 0.02f * static_cast<float>(i);
  }
  const float q95 = detector.startup_quantile_();

  detector.on_startup_calibration_complete();
  TEST_ASSERT_TRUE(detector.adapted_threshold_ready_);
  TEST_ASSERT_FLOAT_WITHIN(
      1e-5f,
      logit(LIGHTWEIGHT_DEFAULT_THRESHOLD) +
          LIGHTWEIGHT_STARTUP_STRENGTH * (q95 - LIGHTWEIGHT_TRAIN_IDLE_Q95_LOGIT),
      logit(detector.adapted_threshold_));
  TEST_ASSERT_TRUE(detector.set_adaptive_threshold(0.1f));
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, detector.adapted_threshold_, detector.get_threshold());
}

void test_lightweight_detector_startup_evidence_is_bounded(void) {
  // Motion evidence counts at the calibration motion logit, so the adapted
  // threshold stays below the ceiling the calibration guard restarts on.
  const float motion = adapted_from_constant_evidence(40U, 10.0f);
  TEST_ASSERT_FLOAT_WITHIN(
      1e-5f,
      logit(LIGHTWEIGHT_DEFAULT_THRESHOLD) +
          LIGHTWEIGHT_STARTUP_STRENGTH *
              (LIGHTWEIGHT_CALIBRATION_MOTION_LOGIT - LIGHTWEIGHT_TRAIN_IDLE_Q95_LOGIT),
      logit(motion));
  TEST_ASSERT_TRUE(motion < LightweightDetector().calibration_motion_ceiling());
  // Too few samples keep the default rather than a q95 of one or two values.
  TEST_ASSERT_FLOAT_WITHIN(
      1e-6f, LIGHTWEIGHT_DEFAULT_THRESHOLD,
      adapted_from_constant_evidence(LIGHTWEIGHT_STARTUP_MIN_SAMPLES - 1U, 10.0f));
  TEST_ASSERT_EQUAL_FLOAT(motion, adapted_from_constant_evidence(LIGHTWEIGHT_STARTUP_MIN_SAMPLES, 10.0f));
  TEST_ASSERT_EQUAL_FLOAT(motion, adapted_from_constant_evidence(LIGHTWEIGHT_STARTUP_MIN_SAMPLES + 1U, 10.0f));
  // A very quiet session never adapts below the training idle q95.
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, LIGHTWEIGHT_TRAIN_IDLE_Q95_LOGIT,
                           logit(adapted_from_constant_evidence(40U, -20.0f)));

  LightweightDetector detector;
  std::array<int8_t, HT20_CSI_LEN> packet;
  packet.fill(20);
  for (uint16_t i = 0; i < detector.get_window_size(); ++i) {
    detector.process_packet(packet.data(), packet.size());
  }
  for (unsigned count = 1U; count <= LIGHTWEIGHT_STARTUP_SAMPLE_LIMIT + 1U; ++count) {
    detector.update_state();
    TEST_ASSERT_EQUAL(std::min<unsigned>(count, LIGHTWEIGHT_STARTUP_SAMPLE_LIMIT), detector.startup_logit_count_);
  }
}

namespace {

// A quiet window of `count` evaluations with an optional run of `burst`
// evaluations at `burst_logit`, starting at `burst_start`.
void load_startup_evidence(LightweightDetector& detector, uint8_t count, uint8_t burst_start,
                           uint8_t burst, float burst_logit) {
  detector.startup_logit_count_ = count;
  for (uint8_t i = 0U; i < count; i++) {
    const bool in_burst = i >= burst_start && i < burst_start + burst;
    detector.startup_logits_[i] = in_burst ? burst_logit : -6.0f + 0.01f * static_cast<float>(i % 7U);
  }
}

}  // namespace

void test_lightweight_detector_burst_requires_a_strict_q95_drop(void) {
  // Two constant levels put the original q95 on the peak and the trimmed q95 at zero.
  constexpr float limit = LIGHTWEIGHT_STARTUP_BURST_LOGITS;
  for (float peak : {std::nextafter(limit, 0.0f), limit, std::nextafter(limit, INFINITY)}) {
    LightweightDetector detector;
    detector.startup_logit_count_ = LIGHTWEIGHT_STARTUP_BASE_SAMPLES + 1U;
    std::fill_n(detector.startup_logits_, LIGHTWEIGHT_STARTUP_BURST_SAMPLES, peak);
    TEST_ASSERT_EQUAL(peak <= limit, detector.startup_calibration_conclusive());
  }
}

void test_lightweight_detector_steps_calibration_past_a_burst(void) {
  LightweightDetector detector;
  // A clean base budget concludes at once.
  load_startup_evidence(detector, LIGHTWEIGHT_STARTUP_BASE_SAMPLES, 0U, 0U, 0.0f);
  TEST_ASSERT_TRUE(detector.startup_calibration_conclusive());
  // A 3 s burst inside it asks for more evidence...
  load_startup_evidence(detector, LIGHTWEIGHT_STARTUP_BASE_SAMPLES, 15U, 12U, 3.0f);
  TEST_ASSERT_FALSE(detector.startup_calibration_conclusive());
  // ...until the rest spans a clean base budget, and the burst never sets
  // the threshold.
  constexpr uint8_t required = LIGHTWEIGHT_STARTUP_BASE_SAMPLES + LIGHTWEIGHT_STARTUP_BURST_SAMPLES;
  load_startup_evidence(detector, required - 1U, 15U, 12U, 3.0f);
  TEST_ASSERT_FALSE(detector.startup_calibration_conclusive());
  load_startup_evidence(detector, required, 15U, 12U, 3.0f);
  TEST_ASSERT_TRUE(detector.startup_calibration_conclusive());
  detector.on_startup_calibration_complete();
  const float with_burst = detector.adapted_threshold_;
  load_startup_evidence(detector, required, 0U, 0U, 0.0f);
  detector.on_startup_calibration_complete();
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, detector.adapted_threshold_, with_burst);
  load_startup_evidence(detector, required + 1U, 15U, 12U, 3.0f);
  TEST_ASSERT_TRUE(detector.startup_calibration_conclusive());
}

void test_lightweight_detector_keeps_recurring_noise_in_its_threshold(void) {
  // A noisy link repeats its episodes, so removing one run leaves the others
  // and the threshold stays high rather than trusting the quiet stretches.
  LightweightDetector detector;
  detector.startup_logit_count_ = LIGHTWEIGHT_STARTUP_SAMPLE_LIMIT;
  for (uint8_t i = 0U; i < detector.startup_logit_count_; i++) {
    detector.startup_logits_[i] = (i % 20U) < 3U ? 3.0f : -6.0f;
  }
  TEST_ASSERT_TRUE(detector.startup_calibration_conclusive());
  detector.on_startup_calibration_complete();
  TEST_ASSERT_TRUE(detector.adapted_threshold_ > LIGHTWEIGHT_NOISY_LINK_THRESHOLD);
}

void test_lightweight_detector_exposes_its_calibration_motion_ceiling(void) {
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, LIGHTWEIGHT_CALIBRATION_MOTION_LOGIT,
                           logit(LightweightDetector().calibration_motion_ceiling()));
}

void test_manual_threshold_suspends_settling_until_recalibration(void) {
  LightweightDetector detector;
  detector.on_startup_calibration_complete();
  detector.set_adaptive_threshold(0.5f);
  TEST_ASSERT_TRUE(detector.set_threshold(0.9f));
  detector.reset();
  detector.clear_buffer();
  int8_t packet[HT20_CSI_LEN];
  std::fill(packet, packet + HT20_CSI_LEN, 20);
  const unsigned packets = detector.get_window_size() +
      LIGHTWEIGHT_SETTLE_BLOCKS * LIGHTWEIGHT_SETTLE_BLOCK_EVALUATIONS;
  for (unsigned i = 0U; i < packets; ++i) {
    detector.process_packet(packet, sizeof(packet), nullptr, 0U);
    detector.update_state();
  }
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.9f, detector.get_threshold());

  detector.on_startup_calibration_begin();
  detector.on_startup_calibration_complete();
  detector.set_adaptive_threshold(0.5f);
  const float calibrated = detector.get_threshold();
  TEST_ASSERT_FALSE(detector.set_threshold(1.01f));
  for (unsigned i = 0U; i < packets; ++i) {
    detector.process_packet(packet, sizeof(packet), nullptr, 0U);
    detector.update_state();
  }
  TEST_ASSERT_TRUE(detector.get_threshold() < calibrated);
}

void test_abandoned_calibration_keeps_the_threshold_and_its_adaptation(void) {
  int8_t packet[HT20_CSI_LEN];
  std::fill(packet, packet + HT20_CSI_LEN, 20);
  LightweightDetector detector;
  const unsigned packets = detector.get_window_size() +
      LIGHTWEIGHT_SETTLE_BLOCKS * LIGHTWEIGHT_SETTLE_BLOCK_EVALUATIONS;
  auto run_quiet = [&](bool collecting = false) {
    unsigned stored = 0U;
    for (unsigned i = 0U; i < packets; ++i) {
      detector.process_packet(packet, sizeof(packet), nullptr, 0U);
      // Only ready evaluations consume storage, up to the fixed startup budget.
      if (collecting && i + 1U >= detector.get_window_size() &&
          stored < LIGHTWEIGHT_STARTUP_SAMPLE_LIMIT) {
        ++stored;
      }
      detector.update_state();
      TEST_ASSERT_EQUAL(stored, detector.startup_logit_count_);
    }
  };
  detector.on_startup_calibration_complete();
  detector.set_adaptive_threshold(0.5f);
  const float calibrated = detector.get_threshold();

  // Settling waits while a calibration collects evidence...
  detector.on_startup_calibration_begin();
  run_quiet(true);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, calibrated, detector.get_threshold());
  // ...and resumes once that calibration ends without a result.
  detector.on_startup_calibration_abandoned();
  TEST_ASSERT_EQUAL(0, detector.startup_logit_count_);
  run_quiet();
  TEST_ASSERT_TRUE(detector.get_threshold() < calibrated);

  // A manual threshold survives an abandoned calibration.
  TEST_ASSERT_TRUE(detector.set_threshold(0.9f));
  detector.on_startup_calibration_begin();
  detector.on_startup_calibration_abandoned();
  run_quiet();
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.9f, detector.get_threshold());
}

void test_lightweight_detector_uncalibrated_abandon_lets_the_default_settle(void) {
  int8_t packet[HT20_CSI_LEN];
  std::fill(packet, packet + HT20_CSI_LEN, 20);
  LightweightDetector detector;
  const unsigned packets = detector.get_window_size() +
      LIGHTWEIGHT_SETTLE_BLOCKS * LIGHTWEIGHT_SETTLE_BLOCK_EVALUATIONS;

  // A startup calibration rejected for motion keeps the threshold in force...
  detector.on_startup_calibration_begin();
  detector.on_startup_calibration_abandoned();
  TEST_ASSERT_TRUE(detector.adapted_threshold_ready_);
  TEST_ASSERT_FLOAT_WITHIN(1e-6f, LIGHTWEIGHT_DEFAULT_THRESHOLD, detector.get_threshold());
  // ...and a quiet room still lowers it, never under the training idle q95.
  // The first complete window supplies evaluation one.
  for (unsigned i = 0U; i < packets - 2U; ++i) {
    detector.process_packet(packet, sizeof(packet), nullptr, 0U);
    detector.update_state();
  }
  TEST_ASSERT_EQUAL_FLOAT(LIGHTWEIGHT_DEFAULT_THRESHOLD, detector.get_threshold());
  detector.process_packet(packet, sizeof(packet), nullptr, 0U);
  detector.update_state();
  TEST_ASSERT_TRUE(detector.get_threshold() < LIGHTWEIGHT_DEFAULT_THRESHOLD);
  detector.process_packet(packet, sizeof(packet), nullptr, 0U);
  detector.update_state();
  TEST_ASSERT_TRUE(detector.get_threshold() < LIGHTWEIGHT_DEFAULT_THRESHOLD);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, LIGHTWEIGHT_TRAIN_IDLE_Q95_LOGIT,
                           logit(detector.get_threshold()));
}

void test_lightweight_detector_clear_buffer_resets_feature_state(void) {
  LightweightDetector detector(10U);
  detector.current_metric_ = 0.9f;
  detector.current_turb_autocorr_ = 0.2f;
  detector.current_turb_iqr_over_mean_aggr_ = 0.5f;
  detector.startup_logit_count_ = 3U;

  detector.clear_buffer();

  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_motion_metric());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_turb_autocorr());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_turb_iqr_over_mean_aggr());
  TEST_ASSERT_EQUAL(3, detector.startup_logit_count_);
  TEST_ASSERT_TRUE(detector.get_state() == MotionState::IDLE);

  detector.on_startup_calibration_begin();
  TEST_ASSERT_EQUAL(0, detector.startup_logit_count_);
  TEST_ASSERT_FALSE(detector.adapted_threshold_ready_);
}

void test_lightweight_detector_honours_shared_state_contract(void) {
  LightweightDetector clear_target;
  test_support::assert_clear_buffer_drops_evaluation_state(clear_target);

  LightweightDetector reset_target;
  test_support::assert_reset_drops_evaluation_state(reset_target);

  LightweightDetector idle_target;
  test_support::assert_not_ready_evaluation_stays_idle(idle_target);
  test_support::assert_probability_boundaries(idle_target);
  test_support::assert_window_readiness(idle_target);
}

// Match the Python reference waveform, including alternating even and odd
// packet counts, a deterministic interleaved noise term, and linear trends.
static void presence_bin(PresenceDetector &detector, int index, uint32_t origin = 0U, int count = 0) {
  const int packets = count == 0 ? 10 + index % 2 : count;
  for (int j = 0; j < packets; ++j) {
    const uint32_t t = origin + index * 500000U + j * 40000U;
    const int sign = j % 2 == 0 ? 1 : -1;
    const float direct = (64 + index + 8 * (index % 3) + sign * (2 + index % 5)) / 256.0f;
    const float aggregated = (128 - index / 2 + 4 * (index % 4) + sign * (1 + index % 7)) / 256.0f;
    detector.process(t, direct, aggregated);
  }
}

void test_presence_cold_start_and_rolling_parity(void) {
  for (const uint32_t origin : {0U, 0xFFF00000U}) {
    PresenceDetector detector;
    TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
    for (int i = 0; i < 60; ++i) {
      presence_bin(detector, i, origin);
      TEST_ASSERT_EQUAL_UINT8(30 - i / 2, detector.warmup_s());
    }
    const uint32_t end = origin + 30000000U;
    detector.advance(end - 1U);
    TEST_ASSERT_FALSE(detector.known());
    TEST_ASSERT_FALSE(detector.presence());
    detector.advance(end);
    TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
    TEST_ASSERT_TRUE(detector.known());
    TEST_ASSERT_TRUE(detector.presence());
    TEST_ASSERT_FLOAT_WITHIN(2e-5f, 10.89560636f, detector.score());
    for (int i = 60; i < 70; ++i) {
      presence_bin(detector, i, origin);
      TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
      TEST_ASSERT_FLOAT_WITHIN(2e-5f, 10.89560636f, detector.score());
    }
    detector.advance(end + 5000000U);
    TEST_ASSERT_FLOAT_WITHIN(2e-5f, 10.92168850f, detector.score());
    detector.reset();
    TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
    TEST_ASSERT_FALSE(detector.known());
    TEST_ASSERT_FALSE(detector.presence());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.score());
  }
}

void test_presence_threshold_is_strict(void) {
  for (int signal = 0; signal <= 2; ++signal) {
    PresenceDetector detector;
    for (int i = 0; i < 60; ++i) {
      // The four-bin pattern has zero mean and zero linear trend.
      const float d = (i % 4 == 0 || i % 4 == 3) ? 0.0625f : -0.0625f;
      for (int j = 0; j < 10; ++j) {
        detector.process(i * 500000U + j * 40000U,
                         0.25f + (j % 2 == 0 ? 2 * d : 0.0f), 0.25f + signal * d);
      }
    }
    detector.advance(30000000U);
    TEST_ASSERT_TRUE(detector.known());
    TEST_ASSERT_EQUAL_FLOAT(1.0f + signal * signal, detector.score());
    TEST_ASSERT_EQUAL(signal == 2, detector.presence());
  }
}

void test_presence_resolves_adjacent_scores(void) {
  constexpr float limit = PresenceDetector::THRESHOLD;
  // One trailing +--+ impulse is broadband. Three repeats put most power in band.
  for (uint32_t repeats : {1U, 3U}) {
    for (float score : {std::nextafter(limit, 0.0f), limit, std::nextafter(limit, INFINITY)}) {
      PresenceDetector detector;
      // Moving the troughs shifts the ratio by one float step.
      constexpr float d = 0.0625f;
      // With three repeats the lower neighbor needs two ULPs at the trough.
      const float step = repeats == 3U && score < limit ? 2 * d : d;
      const float trough = d + step * (limit - score);
      for (uint32_t i = 0; i < PresenceDetector::WINDOW_BINS; ++i) {
        const auto left = PresenceDetector::WINDOW_BINS - i;
        const float pulse = left > 4U * repeats ? 0.0f : (i % 4U == 0U || i % 4U == 3U ? d : -d);
        for (uint32_t j = 0; j < 10U; ++j) {
          detector.process(i * PresenceDetector::BIN_US + j * 40000U,
                           2 * d + (j % 2 == 0 ? 2 * pulse : 0.0f), pulse < 0 ? trough : 2 * d + pulse);
        }
      }
      detector.advance(PresenceDetector::WINDOW_BINS * PresenceDetector::BIN_US);
      TEST_ASSERT_TRUE(detector.score() == score);
      TEST_ASSERT_EQUAL(score > limit && repeats == 3U, detector.presence());
    }
  }
}

void test_presence_shares_preserve_frequency_order_and_cancel_packet_gain(void) {
  float low, high;
  float profile[HT20_SELECTED_BAND_SIZE]{};
  TEST_ASSERT_FALSE(PresenceDetector::amplitude_shares(nullptr, 12, low, high));
  TEST_ASSERT_FALSE(PresenceDetector::amplitude_shares(profile, 12, low, high));
  for (float gain : {0.25f, 1.0f, 8.0f}) {
    for (int i = 0; i < 12; ++i) profile[i] = gain * (i < 4 ? 1 : i < 8 ? 2 : 5);
    TEST_ASSERT_TRUE(PresenceDetector::amplitude_shares(profile, 12, low, high));
    TEST_ASSERT_EQUAL_FLOAT(0.125f, low);
    TEST_ASSERT_EQUAL_FLOAT(0.625f, high);
    std::reverse(profile, profile + 12);
    TEST_ASSERT_TRUE(PresenceDetector::amplitude_shares(profile, 12, low, high));
    TEST_ASSERT_EQUAL_FLOAT(0.625f, low);
    TEST_ASSERT_EQUAL_FLOAT(0.125f, high);
  }
  TEST_ASSERT_FALSE(PresenceDetector::amplitude_shares(profile, 11, low, high));
  for (float invalid : {-1.0f, NAN, INFINITY}) {
    profile[4] = invalid;
    TEST_ASSERT_FALSE(PresenceDetector::amplitude_shares(profile, 12, low, high));
  }
}

void test_presence_shares_are_requested_and_consumed_per_packet(void) {
  LightweightDetector detector;
  int8_t csi[HT20_NUM_SUBCARRIERS * 2]{};
  for (size_t i = 0; i < sizeof(csi); i += 2) csi[i] = 32;
  float low, high;
  detector.process_packet(csi, sizeof(csi));
  TEST_ASSERT_FALSE(detector.take_presence_shares(low, high));
  PresenceDetector::Profile profile{};
  detector.request_presence_shares();
  detector.process_packet(csi, sizeof(csi));
  TEST_ASSERT_TRUE(detector.take_presence_profile(profile));
  TEST_ASSERT_EQUAL_FLOAT(1.0f / 3.0f, profile.low);
  for (float contrast : profile.contrast) TEST_ASSERT_EQUAL_FLOAT(0.0f, contrast);
  TEST_ASSERT_FALSE(detector.take_presence_shares(low, high));
  detector.request_presence_shares();
  detector.process_packet(csi, sizeof(csi));
  TEST_ASSERT_TRUE(detector.take_presence_shares(low, high));
  TEST_ASSERT_FALSE(detector.take_presence_profile(profile));
  TEST_ASSERT_EQUAL_FLOAT(1.0f / 3.0f, low);
  TEST_ASSERT_EQUAL_FLOAT(1.0f / 3.0f, high);
  TEST_ASSERT_FALSE(detector.take_presence_shares(low, high));
  detector.request_presence_shares();
  detector.process_packet(csi, sizeof(csi));
  detector.set_packet_timestamp_us(20000U);
  TEST_ASSERT_FALSE(detector.take_presence_shares(low, high));
  detector.request_presence_shares();
  std::fill_n(csi, sizeof(csi), 0);
  detector.process_packet(csi, sizeof(csi));
  TEST_ASSERT_FALSE(detector.take_presence_shares(low, high));
}

void test_presence_current_window_projection_parity(void) {
  // Shared with the Python test. Only noise crosses the primary third
  // boundaries. The three quarter contrasts contain a 12 cycles/min tone.
  PresenceDetector detector, pair;
  for (int i = 0; i < 70; ++i) {
    const double tone = std::sin(3.141592653589793 * i / 5);
    for (int j = 0; j < 10; ++j) {
      const int sign = (j & 1) ? -1 : 1;
      float raw[12];
      std::fill_n(raw, 12, 32.0f);
      const auto transfer = [&](int left, int right, double delta) {
        raw[left] += static_cast<float>(delta);
        raw[right] -= static_cast<float>(delta);
      };
      transfer(2, 3, 4 * tone + i % 5 + sign * (1 + i % 3));
      transfer(5, 6, 6 * tone - i % 3 + sign * (3 - i % 5));
      transfer(8, 9, -3 * tone + i % 2 + sign * (1 + 3 * i % 7));
      transfer(1, 4, sign * (i % 4));
      for (float &value : raw) value *= static_cast<float>(1 << (j % 3));
      PresenceDetector::Profile profile;
      TEST_ASSERT_TRUE(PresenceDetector::amplitude_profile(raw, 12, profile));
      const uint32_t timestamp = i * 500000U + j * 40000U;
      detector.process_profile(timestamp, profile);
      pair.process(timestamp, profile.low, profile.high);
    }
    detector.advance((i + 1) * 500000U);
    pair.advance((i + 1) * 500000U);
    if (i < 59) TEST_ASSERT_FALSE(detector.known());
    if (i != 59 && i != 60 && i != 69) continue;
    TEST_ASSERT_TRUE(pair.known() && !pair.presence());
    TEST_ASSERT_TRUE(detector.known() && detector.presence() && detector.wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(12.0f, detector.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
    // Independent two-step projection, FFT, and second-order sections.
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, i == 69 ? 12.80975884f : 10.99936681f, detector.score());
    const float wave = i == 59 ? -0.21722564f : i == 60 ? 0.08008702f : -0.13621505f;
    const float filtered = i == 59 ? 0.08468910f : i == 60 ? 0.28372526f : 0.06452056f;
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, wave, detector.wave());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, filtered, detector.wave_filtered());
  }
}

static void contrast_bin(PresenceDetector &detector, unsigned i, float tone, float low = 0.0f,
                         bool flip = false, bool legacy = false) {
  for (unsigned j = 0; j < 10; ++j) {
    const float noise = ((j & 1U) ? -1.0f : 1.0f) * (1 + i % 5) / 1024;
    const uint32_t time = i * 500000U + j * 40000U;
    const PresenceDetector::Profile profile{0.25f + low + noise, 0.25f - noise,
                                           {(flip ? -1 : 1) * (tone + noise), 0.0f, 0.0f}};
    if (legacy && j == 0) detector.process(time, profile.low, profile.high);
    else detector.process_profile(time, profile);
  }
  detector.advance((i + 1) * 500000U);
}

void test_presence_projection_requires_a_concentrated_in_band_peak(void) {
  PresenceDetector slow, broadband;
  for (unsigned i = 0; i < 60; ++i) {
    const double angle = 3.141592653589793 * i / 60;
    double spread = 0;
    for (int rate = 8; rate <= 36; rate += 4) spread += std::sin(angle * rate);
    contrast_bin(slow, i, static_cast<float>(std::sin(angle * 6) / 32));
    contrast_bin(broadband, i, static_cast<float>(spread / 32));
  }
  for (const auto *detector : {&slow, &broadband}) {
    TEST_ASSERT_TRUE(detector->known() && !detector->presence());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector->score());
    TEST_ASSERT_FALSE(detector->wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector->rate(0));
  }
}

void test_presence_projection_requires_nonzero_noise_and_strict_threshold(void) {
  for (unsigned noise_bins : {0U, 24U, 28U, 32U}) {
    PresenceDetector detector;
    for (unsigned i = 0; i < 60; ++i) {
      // Complete four-bin blocks have no linear trend. The projected
      // ratio is exactly 56 / noise_bins, including the boundary at 2.
      const float tone = (i % 4 == 0 || i % 4 == 3) ? 1.0f / 32 : -1.0f / 32;
      for (unsigned j = 0; j < 10; ++j) {
        const float sign = (j & 1U) ? -1.0f : 1.0f;
        const float noise = sign * (1 + i % 5) / 1024;
        const float first = (i < 56 ? tone : 0.0f) + (i < noise_bins ? sign * tone : 0.0f);
        const float second = noise_bins == 0 ? noise : 0.0f;
        detector.process_profile(i * 500000U + j * 40000U, {0.25f + noise, 0.25f, {first, second, 0.0f}});
      }
    }
    detector.advance(30000000U);
    TEST_ASSERT_EQUAL(noise_bins == 24U, detector.presence());
    TEST_ASSERT_EQUAL_FLOAT(noise_bins == 24U ? 56.0f / 24 : 0.0f, detector.score());
  }
}

void test_presence_projection_requires_complete_history(void) {
  PresenceDetector detector;
  for (unsigned i = 0; i < 130; ++i) {
    const float tone = static_cast<float>(std::sin(3.141592653589793 * i / 5) / 16);
    contrast_bin(detector, i, tone, 0.0f, false, i == 60);
    if (i == 59) TEST_ASSERT_TRUE(detector.presence() && detector.wave_valid());
    if (i == 60) {
      TEST_ASSERT_FALSE(detector.known());
      TEST_ASSERT_FALSE(detector.wave_valid());
      TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
      TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
    }
    if (i >= 69 && i < 129) TEST_ASSERT_TRUE(detector.known() && !detector.presence());
  }
  TEST_ASSERT_TRUE(detector.presence());
  detector.process_profile(65000000U, {0.25f, 0.25f, {0.0f, NAN, 0.0f}});
  TEST_ASSERT_FALSE(detector.known() || detector.wave_valid());
  TEST_ASSERT_EQUAL(0U, detector.sequence());
}

void test_presence_primary_precedence_and_polarity_on_projection_switches(void) {
  PresenceDetector reference, mirrored;
  float primary = 0.0f;
  for (unsigned i = 0; i < 180; ++i) {
    const float tone = static_cast<float>(std::sin(3.141592653589793 * i / 5) / 16);
    const float low = (i >= 60 && i < 120) ? tone / 32 : tone;
    contrast_bin(reference, i, tone, low);
    contrast_bin(mirrored, i, tone, low, true);
    if (i < 59) continue;
    TEST_ASSERT_TRUE(reference.wave_valid() && mirrored.wave_valid());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.wave(), mirrored.wave());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.wave_filtered(), mirrored.wave_filtered());
    if (i == 59) primary = reference.score();
    if (i == 119) TEST_ASSERT_FLOAT_WITHIN(0.001f, 2 * primary, reference.score());
  }
  TEST_ASSERT_FLOAT_WITHIN(0.001f, primary, reference.score());
}

void test_presence_spectral_gate_has_strict_boundaries(void) {
  PresenceDetector::Spectrum power{};
  power[3] = power[19] = 0.5f;
  power[4] = power[18] = 1.0f;
  TEST_ASSERT_FALSE(PresenceDetector::in_band_(power, 3.0f));
  TEST_ASSERT_TRUE(PresenceDetector::in_band_(power, std::nextafter(3.0f, 0.0f)));
  TEST_ASSERT_FALSE(PresenceDetector::in_band_(power, 0.0f));
  for (int scale : {2, 4}) {
    PresenceDetector detector;
    // Nyquist is outside the breathing band. Signal and noise have the
    // same alternating shape so their energy ratio is exactly 8 or 32.
    for (uint32_t i = 0; i < 60U; ++i) {
      const float pulse = (i % 2U == 0 ? 1.0f : -1.0f) / 64;
      const float mean = 0.25f + scale * pulse;
      for (uint32_t j = 0; j < 10U; ++j) {
        detector.process(i * 500000U + j * 40000U, mean + (j % 2U ? pulse : -pulse), mean);
      }
    }
    detector.advance(30000000U);
    TEST_ASSERT_EQUAL_FLOAT(2 * scale * scale, detector.score());
    TEST_ASSERT_EQUAL(scale == 4, detector.presence());
    TEST_ASSERT_EQUAL(scale == 4, detector.wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
  }
}

void test_presence_spectral_gate_clears_peak_and_wave_but_preserves_score(void) {
  PresenceDetector detector;
  for (uint32_t i = 0; i < 120; ++i) {
    const double phase = 6.283185307179586 * i / 120;
    const float low = 0.25f + static_cast<float>((i < 60 ? 3 : 2) * std::sin(12 * phase) / 64);
    const float high = 0.25f + static_cast<float>(i < 60 ? 0 : std::sin(52 * phase) / 32);
    for (uint32_t j = 0; j < 10U; ++j) {
      const float noise = ((i + j) % 2U == 0 ? 1.0f : -1.0f) / 64;
      detector.process(i * 500000U + j * 40000U, low + noise, high);
    }
    detector.advance((i + 1U) * 500000U);
    if (i == 59U) {
      TEST_ASSERT_FLOAT_WITHIN(2e-5f, 4.43263413f, detector.score());
      TEST_ASSERT_TRUE(detector.presence());
      TEST_ASSERT_TRUE(detector.wave_valid());
      TEST_ASSERT_EQUAL_FLOAT(12.0f, detector.rate(0));
    }
  }
  TEST_ASSERT_FLOAT_WITHIN(2e-5f, 3.97157737f, detector.score());
  TEST_ASSERT_TRUE(detector.known());
  TEST_ASSERT_FALSE(detector.presence());
  TEST_ASSERT_FALSE(detector.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave_filtered());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
}

void test_presence_bin_admission_and_clock_reset_boundaries(void) {
  constexpr int required = PresenceDetector::MIN_PACKETS;
  for (int count : {required - 1, required, required + 1}) {
    PresenceDetector detector;
    presence_bin(detector, 0, 0U, count);
    detector.advance(PresenceDetector::BIN_US - 1U);
    TEST_ASSERT_EQUAL(0U, detector.sequence());
    detector.advance(PresenceDetector::BIN_US);
    TEST_ASSERT_EQUAL(count >= required ? 1U : 0U, detector.sequence());
    detector.advance(PresenceDetector::BIN_US + 1U);
    TEST_ASSERT_EQUAL(count >= required ? 1U : 0U, detector.sequence());
  }

  // An empty bin clears the verdict. Only a full gap resets the sequence number.
  PresenceDetector detector;
  presence_bin(detector, 0, 0U, required);
  const uint32_t reset_at = (required - 1U) * 40000U + PresenceDetector::GAP_US;
  detector.advance(reset_at - 1U);
  TEST_ASSERT_EQUAL(1U, detector.sequence());
  detector.advance(reset_at);
  TEST_ASSERT_EQUAL(0U, detector.sequence());
  detector.advance(reset_at + 1U);
  TEST_ASSERT_EQUAL(0U, detector.sequence());
}

void test_presence_incomplete_bins_require_a_new_full_window(void) {
  PresenceDetector detector;
  for (int i = 0; i < 60; ++i) presence_bin(detector, i);
  presence_bin(detector, 60, 0U, 9);
  TEST_ASSERT_TRUE(detector.known());
  // Neither a duplicate nor an older packet can supply the missing tenth sample.
  detector.process(30320000U, 0.25f, 0.25f);
  detector.process(30310000U, 0.25f, 0.25f);
  for (int i = 61; i < 121; ++i) {
    presence_bin(detector, i);
    TEST_ASSERT_EQUAL_UINT8(30 - (i - 61) / 2, detector.warmup_s());
    TEST_ASSERT_FALSE(detector.known());
  }
  detector.advance(60500000U);
  TEST_ASSERT_TRUE(detector.known());
}

void test_presence_invalidates_on_lost_or_invalid_input(void) {
  PresenceDetector detector;
  for (int i = 0; i < 60; ++i) presence_bin(detector, i);
  detector.advance(30000000U);
  TEST_ASSERT_TRUE(detector.known());

  PresenceDetector probe = detector;
  probe.advance(30500000U);
  TEST_ASSERT_EQUAL_UINT8(0U, probe.warmup_s());
  TEST_ASSERT_FALSE(probe.known());
  probe = detector;
  probe.process(30900000U, 0.25f, 0.25f);  // One second after the last packet.
  TEST_ASSERT_EQUAL_UINT8(30U, probe.warmup_s());
  TEST_ASSERT_FALSE(probe.known());
  probe = detector;
  probe.process(30010000U, NAN, 0.25f);
  TEST_ASSERT_FALSE(probe.known());
  probe = detector;
  probe.process(30010000U, 0.25f, -0.1f);
  TEST_ASSERT_FALSE(probe.known());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, probe.score());
}

void test_presence_zero_noise_invalidates_a_previous_verdict(void) {
  PresenceDetector detector;
  for (int i = 0; i < 60; ++i) presence_bin(detector, i);
  detector.advance(30000000U);
  TEST_ASSERT_TRUE(detector.known());
  for (int i = 60; i < 120; ++i) {
    for (int j = 0; j < 10; ++j) {
      detector.process(i * 500000U + j * 40000U, 0.25f + (i % 2) / 16.0f, 0.25f);
    }
  }
  detector.advance(60000000U);
  TEST_ASSERT_EQUAL_UINT8(0U, detector.warmup_s());
  TEST_ASSERT_FALSE(detector.known());
  TEST_ASSERT_FALSE(detector.presence());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.score());
}

// Same signed sinusoidal and pseudo-random profiles as the Python reference.
static void share_bin(PresenceDetector &detector, uint32_t i, double low, double high) {
  for (int j = 0; j < 10; ++j) {
    const double noise = (j % 2 == 0 ? 1.0 : -1.0) * (1U + i % 5U) / 1024.0;
    detector.process(i * 500000U + j * 40000U, static_cast<float>(0.5 + low + noise),
                     static_cast<float>(0.25 + high - noise));
  }
  detector.advance((i + 1U) * 500000U);
}

static void tone_bin(PresenceDetector &detector, uint32_t i, int first, int second,
                     bool broadband = false, bool weak = false) {
  const double phase = 6.283185307179586 * i / 120.0;
  const uint32_t x = (i + 1U) * 2654435761U;
  const double a = broadband ? (static_cast<int>((x ^ (x >> 13U)) % 101U) - 50) / 50.0
                             : std::sin(first * phase);
  const double b = broadband ? (static_cast<int>((x ^ (x >> 7U)) % 113U) - 56) / 56.0
                             : 0.8 * std::sin(second * phase);
  const double scale = weak ? 0.001 : 0.0625;
  share_bin(detector, i, scale * a, scale * b);
}

void test_presence_anonymous_spectral_peaks(void) {
  const int cases[][4] = {
      {12, 0, 12, 0}, {8, 0, 8, 0}, {0, 36, 36, 0}, {6, 0, 0, 0}, {38, 0, 0, 0},
      // Separation of two, three, and four bins.
      {12, 16, 12, 0}, {12, 18, 12, 18}, {12, 20, 12, 20},
      // Two through four times the fundamental, at offsets of -2 through +2 bins.
      // The first row starts with the 12/20 pair above. In the second the harmonic is stronger.
      {12, 22, 12, 0}, {12, 24, 12, 0}, {12, 26, 12, 0}, {12, 28, 12, 28},
      {26, 10, 26, 10}, {28, 10, 10, 0}, {30, 10, 10, 0}, {32, 10, 10, 0}, {34, 10, 34, 10},
      {8, 28, 8, 28}, {8, 30, 8, 0}, {8, 32, 8, 0}, {8, 34, 8, 0}, {8, 36, 8, 36}};
  for (const auto &test : cases) {
    PresenceDetector detector;
    for (uint32_t i = 0U; i < 60U; ++i) {
      tone_bin(detector, i, test[0], test[1]);
      TEST_ASSERT_EQUAL(i + 1U, detector.sequence());
      if (i < 59U) {
        TEST_ASSERT_FALSE(detector.wave_valid());
        TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave());
        TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave_filtered());
        TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
        TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
      }
    }
    TEST_ASSERT_TRUE(detector.presence());
    TEST_ASSERT_TRUE(detector.wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(test[2], detector.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(test[3], detector.rate(1));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(2));
    detector.reset();
    TEST_ASSERT_EQUAL(0U, detector.sequence());
    TEST_ASSERT_FALSE(detector.wave_valid());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave_filtered());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
  }
}

void test_presence_peak_power_limits(void) {
  // A neighbor satisfies the three-bin minimum while we vary the center.
  // With no neighbor the center supplies the entire three-bin power.
  const auto check_peak = [](bool secondary, float limit, float neighbor) {
    PresenceDetector::Spectrum power{};
    power[8] = neighbor;
    if (secondary) power[14] = 0.4f;
    for (float level : {std::nextafter(limit, 0.0f), limit, std::nextafter(limit, 1.0f)}) {
      PresenceDetector detector;
      power[9] = level;
      detector.select_peaks_(power, 1.0f);
      TEST_ASSERT_EQUAL_FLOAT(level >= limit ? 18.0f : 0.0f, detector.rate(secondary ? 1 : 0));
      TEST_ASSERT_EQUAL_FLOAT(secondary ? 28.0f : 0.0f, detector.rate(secondary ? 0 : 1));
    }
  };
  check_peak(false, 0.22f, 0.15f);
  check_peak(false, 0.35f, 0.0f);
  check_peak(true, 0.14f, 0.125f);
  check_peak(true, 0.25f, 0.0f);

  constexpr float floor = 1e-15f;
  for (float total : {std::nextafter(floor, 0.0f), floor, std::nextafter(floor, 1.0f)}) {
    PresenceDetector detector;
    PresenceDetector::Spectrum power{};
    power[9] = total;
    detector.select_peaks_(power, total);
    TEST_ASSERT_EQUAL_FLOAT(total > floor ? 18.0f : 0.0f, detector.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
  }
}

void test_presence_wave_is_measured_each_bin_and_clears_on_missing_input(void) {
  PresenceDetector detector;
  for (uint32_t i = 0U; i < 60U; ++i) tone_bin(detector, i, 12, 18);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, -0.20737602f, detector.wave());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.05455466f, detector.wave_filtered());
  const float score = detector.score();
  tone_bin(detector, 60U, 12, 18);
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.07192262f, detector.wave());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.31354044f, detector.wave_filtered());
  TEST_ASSERT_EQUAL_FLOAT(score, detector.score());
  detector.advance(31000000U);
  TEST_ASSERT_FALSE(detector.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave_filtered());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
}

void test_presence_wave_aligns_opposing_shares_only_during_continuous_input(void) {
  PresenceDetector reference, mirrored;
  const auto tone = [](uint32_t i) { return std::sin(6.283185307179586 * i / 10.0) / 16.0; };
  // Alternate the dominant share. Only the second detector sees it in antiphase.
  for (uint32_t i = 0; i < 240; ++i) {
    const bool low_dominant = (i / 60U) % 2U == 0U;
    const double low = low_dominant ? tone(i) : 0.875 * tone(i);
    const double high = low_dominant ? 0.75 * tone(i) : tone(i);
    share_bin(reference, i, low, high);
    share_bin(mirrored, i, low, -high);
    if (i < 59) continue;
    TEST_ASSERT_TRUE(reference.wave_valid() && mirrored.wave_valid());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.wave(), mirrored.wave());
    TEST_ASSERT_FLOAT_WITHIN(1e-5f, reference.wave_filtered(), mirrored.wave_filtered());
    TEST_ASSERT_EQUAL_FLOAT(12.0f, mirrored.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, mirrored.rate(1));
    if ((i + 1U) % 60U == 0U) {
      TEST_ASSERT_FLOAT_WITHIN(1e-5f, -0.20737602f, reference.wave());
      TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.05455466f, reference.wave_filtered());
    }
  }

  // After an OFF verdict the high share starts a new trace in its own orientation.
  for (uint32_t i = 240; i < 300; ++i) share_bin(mirrored, i, 0.0, 0.0);
  TEST_ASSERT_TRUE(mirrored.known() && !mirrored.presence());
  for (uint32_t i = 300; i < 360; ++i) share_bin(mirrored, i, 0.0, -tone(i));
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, 0.20737602f, mirrored.wave());
  TEST_ASSERT_FLOAT_WITHIN(1e-5f, -0.05455466f, mirrored.wave_filtered());
}

void test_presence_rejects_rates_for_background_and_broadband_motion(void) {
  for (const bool weak : {false, true}) {
    PresenceDetector detector;
    for (uint32_t i = 0U; i < 60U; ++i) tone_bin(detector, i, 12, 18, !weak, weak);
    TEST_ASSERT_TRUE(detector.known());
    TEST_ASSERT_EQUAL(!weak, detector.presence());
    TEST_ASSERT_EQUAL(!weak, detector.wave_valid());
    TEST_ASSERT_TRUE(std::fabs(detector.wave_filtered()) <= 1.0f);
    TEST_ASSERT_TRUE(std::fabs(detector.wave()) <= 1.0f);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
  }
}

void test_presence_filters_the_selected_profile_before_display_scaling(void) {
  const int tones[][2] = {{12, 0}, {0, 18}, {2, 0}, {0, 52}};
  for (const auto &pair : tones) {
    PresenceDetector detector;
    float raw = 0.0f;
    float filtered = 0.0f;
    for (uint32_t i = 0U; i < 120U; ++i) {
      tone_bin(detector, i, pair[0], pair[1]);
      if (i < 60U) continue;
      TEST_ASSERT_TRUE(detector.wave_valid());
      raw += detector.wave() * detector.wave();
      filtered += detector.wave_filtered() * detector.wave_filtered();
    }
    const float ratio = std::sqrt(filtered / raw);
    if (pair[0] == 12 || pair[1] == 18) {
      TEST_ASSERT_FLOAT_WITHIN(0.1f, 1.0f, ratio);
    } else {
      TEST_ASSERT_TRUE(ratio < 0.1f);
    }
  }
}

void test_presence_filtered_wave_clears_when_the_score_falls_below_threshold(void) {
  PresenceDetector detector;
  for (uint32_t i = 0U; i < 60U; ++i) tone_bin(detector, i, 12, 18);
  TEST_ASSERT_TRUE(detector.presence());
  TEST_ASSERT_TRUE(detector.wave_filtered() != 0.0f);
  for (uint32_t i = 60U; i < 120U; ++i) tone_bin(detector, i, 0, 0, false, true);
  TEST_ASSERT_TRUE(detector.known());
  TEST_ASSERT_FALSE(detector.presence());
  TEST_ASSERT_FALSE(detector.wave_valid());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.wave_filtered());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(0));
  TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.rate(1));
}

int process(void) {
  UNITY_BEGIN();
  RUN_TEST(test_lightweight_detector_uses_probability_scale);
  RUN_TEST(test_lightweight_detector_logit_matches_exported_linear_fusion);
  RUN_TEST(test_lightweight_detector_hampel_master_switch_controls_turbulence);
  RUN_TEST(test_lightweight_detector_owns_aggregated_turbulence_ring);
  RUN_TEST(test_filtered_turbulence_ring_skips_large_missing_runs);
  RUN_TEST(test_lightweight_detector_startup_q95_adapts_threshold);
  RUN_TEST(test_lightweight_detector_startup_evidence_is_bounded);
  RUN_TEST(test_lightweight_detector_exposes_its_calibration_motion_ceiling);
  RUN_TEST(test_lightweight_detector_burst_requires_a_strict_q95_drop);
  RUN_TEST(test_lightweight_detector_steps_calibration_past_a_burst);
  RUN_TEST(test_lightweight_detector_keeps_recurring_noise_in_its_threshold);
  RUN_TEST(test_manual_threshold_suspends_settling_until_recalibration);
  RUN_TEST(test_abandoned_calibration_keeps_the_threshold_and_its_adaptation);
  RUN_TEST(test_lightweight_detector_uncalibrated_abandon_lets_the_default_settle);
  RUN_TEST(test_lightweight_detector_clear_buffer_resets_feature_state);
  RUN_TEST(test_lightweight_detector_honours_shared_state_contract);
  RUN_TEST(test_presence_cold_start_and_rolling_parity);
  RUN_TEST(test_presence_threshold_is_strict);
  RUN_TEST(test_presence_resolves_adjacent_scores);
  RUN_TEST(test_presence_shares_preserve_frequency_order_and_cancel_packet_gain);
  RUN_TEST(test_presence_shares_are_requested_and_consumed_per_packet);
  RUN_TEST(test_presence_current_window_projection_parity);
  RUN_TEST(test_presence_projection_requires_a_concentrated_in_band_peak);
  RUN_TEST(test_presence_projection_requires_nonzero_noise_and_strict_threshold);
  RUN_TEST(test_presence_projection_requires_complete_history);
  RUN_TEST(test_presence_primary_precedence_and_polarity_on_projection_switches);
  RUN_TEST(test_presence_spectral_gate_has_strict_boundaries);
  RUN_TEST(test_presence_spectral_gate_clears_peak_and_wave_but_preserves_score);
  RUN_TEST(test_presence_bin_admission_and_clock_reset_boundaries);
  RUN_TEST(test_presence_incomplete_bins_require_a_new_full_window);
  RUN_TEST(test_presence_invalidates_on_lost_or_invalid_input);
  RUN_TEST(test_presence_zero_noise_invalidates_a_previous_verdict);
  RUN_TEST(test_presence_anonymous_spectral_peaks);
  RUN_TEST(test_presence_peak_power_limits);
  RUN_TEST(test_presence_wave_is_measured_each_bin_and_clears_on_missing_input);
  RUN_TEST(test_presence_wave_aligns_opposing_shares_only_during_continuous_input);
  RUN_TEST(test_presence_filters_the_selected_profile_before_display_scaling);
  RUN_TEST(test_presence_filtered_wave_clears_when_the_score_falls_below_threshold);
  RUN_TEST(test_presence_rejects_rates_for_background_and_broadband_motion);
  return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char** argv) { return process(); }
#endif
