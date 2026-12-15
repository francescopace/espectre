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

#include <array>

#include "csi_types.h"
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
inline void assert_threshold_equality_is_idle(Detector &detector) {
    std::array<int8_t, HT20_CSI_LEN> packet;
    packet.fill(20);
    for (uint16_t i = 0; i < detector.get_window_size(); ++i) {
        detector.process_packet(packet.data(), packet.size());
    }
    TEST_ASSERT_TRUE(detector.is_ready());
    detector.update_state();

    // Re-evaluate the same window at its exact score, including a saturated 0 or 1.
    TEST_ASSERT_TRUE(detector.set_threshold(detector.get_motion_metric()));
    detector.update_state();
    TEST_ASSERT_TRUE(detector.get_motion_metric() == detector.get_threshold());
    TEST_ASSERT_TRUE(detector.get_state() == MotionState::IDLE);
}

}  // namespace test_support
}  // namespace espectre
