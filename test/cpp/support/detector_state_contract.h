/*
 * ESPectre - Shared Detector State Contract
 *
 * Every detector must invalidate stale evaluations and report motion only
 * when its score strictly exceeds the threshold.
 *
 * Include after the `#define private public` / `#define protected public`
 * block. The reset checks seed `current_metric_` directly because synthetic
 * packets can saturate the MLP at zero and mask a stale evaluation.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "csi_types.h"
#include "detector_limits.h"
#include "test_harness.h"

namespace espectre {
namespace test_support {

/**
 * clear_buffer() is the cold restart: the window and the last evaluation both go.
 *
 * Regression guard for the divergence where ML kept its last probability here
 * and the runtime published that stale value until the ring refilled, while
 * Lightweight reported 0 through the very same code path.
 */
template <typename Detector>
inline void assert_clear_buffer_drops_evaluation_state(Detector &detector) {
    std::array<int8_t, HT20_CSI_LEN> packet;
    packet.fill(20);
    detector.process_packet(packet.data(), packet.size());
    TEST_ASSERT_EQUAL(1, detector.get_buffer_count());
    detector.current_metric_ = 0.91f;
    detector.state_ = MotionState::MOTION;

    detector.clear_buffer();

    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_motion_metric());
    TEST_ASSERT_TRUE(detector.get_state() == MotionState::IDLE);
    TEST_ASSERT_EQUAL(0, detector.get_buffer_count());
}

/**
 * reset() is the warm restart: the window survives, the last evaluation does not.
 */
template <typename Detector>
inline void assert_reset_drops_evaluation_state(Detector &detector) {
    detector.current_metric_ = 0.91f;
    detector.state_ = MotionState::MOTION;

    detector.reset();

    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_motion_metric());
    TEST_ASSERT_TRUE(detector.get_state() == MotionState::IDLE);
}

/**
 * A not-ready evaluation must not resurrect either half.
 *
 * The detector is left with an empty window on purpose, so update_state() takes
 * its early-return branch.
 */
template <typename Detector>
inline void assert_not_ready_evaluation_stays_idle(Detector &detector) {
    detector.clear_buffer();
    detector.current_metric_ = 0.91f;
    detector.state_ = MotionState::MOTION;

    TEST_ASSERT_FALSE(detector.is_ready());
    detector.update_state();

    TEST_ASSERT_EQUAL_FLOAT(0.0f, detector.get_motion_metric());
    TEST_ASSERT_TRUE(detector.get_state() == MotionState::IDLE);
}

template <typename Detector>
inline void assert_probability_boundaries(Detector &detector) {
    std::array<int8_t, HT20_CSI_LEN> packet;
    packet.fill(20);
    for (uint16_t i = 0; i < detector.get_window_size(); ++i) {
        detector.process_packet(packet.data(), packet.size());
    }
    TEST_ASSERT_TRUE(detector.is_ready());
    detector.update_state();

    // Re-evaluate the same window. A saturated score has just one in-range neighbour.
    const float score = detector.get_motion_metric();
    TEST_ASSERT_TRUE(score >= 0.0f && score <= 1.0f);
    for (float threshold : {0.0f, std::nextafter(0.0f, 1.0f),
                            std::nextafter(score, 0.0f), score, std::nextafter(score, 1.0f),
                            std::nextafter(1.0f, 0.0f), 1.0f}) {
        TEST_ASSERT_TRUE(detector.set_threshold(threshold));
        detector.update_state();
        TEST_ASSERT_TRUE(detector.get_threshold() == threshold);
        TEST_ASSERT_TRUE(detector.get_motion_metric() == score);
        TEST_ASSERT_TRUE(detector.get_state() ==
                         (score > threshold ? MotionState::MOTION : MotionState::IDLE));
    }
    for (float invalid : {std::nextafter(0.0f, -1.0f), std::nextafter(1.0f, 2.0f)}) {
        TEST_ASSERT_FALSE(detector.set_threshold(invalid));
        TEST_ASSERT_TRUE(detector.get_threshold() == 1.0f);
    }
}

template <typename Detector>
inline void assert_window_readiness(Detector &detector) {
    constexpr uint16_t low = DETECTOR_MIN_WINDOW_SIZE;
    constexpr uint16_t high = DETECTOR_MAX_WINDOW_SIZE;
    for (uint16_t limit : {low, high}) {
        for (int delta : {-1, 0, 1}) {
            const auto requested = static_cast<uint16_t>(limit + delta);
            Detector bounded(requested);
            TEST_ASSERT_EQUAL(std::clamp(requested, low, high), bounded.get_window_size());
        }
    }

    detector.clear_buffer();
    const uint16_t floor = detector.get_window_size() - 1U;
    detector.set_minimum_valid_samples(floor);
    std::array<int8_t, HT20_CSI_LEN> packet;
    packet.fill(20);
    for (uint16_t i = 0; i < floor; ++i) {
        detector.process_packet(packet.data(), packet.size());
    }

    // Enough measurements, but the window has not elapsed yet.
    TEST_ASSERT_FALSE(detector.BaseDetector::is_ready());
    TEST_ASSERT_FALSE(detector.is_ready());
    detector.advance_missing_slots(1U);
    TEST_ASSERT_EQUAL(floor, detector.get_valid_buffer_count());
    TEST_ASSERT_TRUE(detector.is_ready());
    detector.set_minimum_valid_samples(floor + 1U);
    TEST_ASSERT_FALSE(detector.is_ready());
    detector.set_minimum_valid_samples(floor - 1U);
    TEST_ASSERT_TRUE(detector.is_ready());
    detector.set_minimum_valid_samples(floor);

    // Isolate a missing aggregate sample while the base stream remains usable.
    detector.aggregated_turbulence_.advance_missing_slots(1U);
    TEST_ASSERT_TRUE(detector.BaseDetector::is_ready());
    TEST_ASSERT_FALSE(detector.is_ready());
}

}  // namespace test_support
}  // namespace espectre
