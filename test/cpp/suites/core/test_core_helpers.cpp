/*
 * ESPectre - Core Helper Unit Tests
 *
 * Targets uncovered helper paths in the reusable core layer.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "test_harness.h"

#include <array>
#include <cmath>
#include <initializer_list>
#include <utility>
#include <vector>

#include "lightweight_detector.h"
#include "high_accuracy_detector.h"
#include "csi_features.h"
#include "ml_feature_trackers.h"
#include "threshold.h"
#include "temporal_csi_sampler.h"
#include "csi_format.h"
#include "ht40_projection.h"
#include "utils.h"

namespace espectre::test {
extern thread_local uint32_t temporal_expiry_visits;
}

using namespace espectre;

namespace {

std::vector<int8_t> make_constant_packet(int8_t i_value, int8_t q_value) {
    std::vector<int8_t> packet(HT20_CSI_LEN);
    for (uint16_t sc = 0; sc < HT20_NUM_SUBCARRIERS; ++sc) {
        packet[sc * 2] = q_value;
        packet[sc * 2 + 1] = i_value;
    }
    return packet;
}

std::vector<int8_t> make_trajectory_packet(uint8_t step, int gain) {
    std::vector<int8_t> packet(HT20_CSI_LEN, 0);
    const float angle = 1.5f * 3.14159265358979323846f *
                        static_cast<float>(step) / 11.0f;
    for (uint8_t subband = 0U; subband < CHANNEL_SHAPE_SUBBAND_COUNT; subband++) {
        const float position = 3.14159265358979323846f *
                               (static_cast<float>(subband) + 0.5f) / 8.0f;
        const float value = 40.0f + 18.0f *
            (std::cos(angle) * std::cos(position) +
             std::sin(angle) * std::cos(2.0f * position));
        const int8_t amplitude = static_cast<int8_t>(
            std::lround(value) * gain);
        for (uint8_t offset = 0U; offset < CHANNEL_SHAPE_SUBBAND_SIZE; offset++) {
            const uint8_t live_index = static_cast<uint8_t>(
                subband * CHANNEL_SHAPE_SUBBAND_SIZE + offset);
            packet[HT20_LIVE_BINS[live_index] * 2U + 1U] = amplitude;
        }
    }
    return packet;
}

// Feed enough varying packets to wrap the turbulence ring, so the detector
// exercises the chronological reorder buffer and the feature scratch rather
// than the still-filling shortcut.
template <typename Detector>
void fill_past_window(Detector& detector, uint16_t packets) {
    for (uint16_t p = 0; p < packets; ++p) {
        const int8_t magnitude = static_cast<int8_t>(4 + (p % 7));
        auto packet = make_constant_packet(magnitude, static_cast<int8_t>(magnitude + 1));
        detector.process_packet(packet.data(), packet.size(), DEFAULT_SUBCARRIERS,
                                HT20_SELECTED_BAND_SIZE);
    }
}

}  // namespace

void test_required_amplitudes_preserve_selected_and_aggregated_bands(void) {
    auto packet = make_trajectory_packet(7U, 1);
    const uint8_t custom[] = {255U, 0U, 32U, 63U, 60U, 4U, 7U, 8U,
                             9U, 10U, 11U, 12U, 13U, 14U, 15U};
    for (const bool aggregated : {false, true}) {
        for (const size_t length : {size_t{18U}, size_t{114U}, size_t{HT20_CSI_LEN}}) {
            for (const bool use_default : {false, true}) {
                const uint8_t *band = use_default ? DEFAULT_SUBCARRIERS : custom;
                const uint8_t band_count = use_default ? HT20_SELECTED_BAND_SIZE : sizeof(custom);
                float reference[HT20_NUM_SUBCARRIERS]{};
                float optimized[HT20_NUM_SUBCARRIERS]{};
                const uint8_t count = extract_packet_subcarrier_amplitudes(
                    packet.data(), length, reference, HT20_NUM_SUBCARRIERS);
                fill_packet_subcarrier_energies(packet.data(), length, optimized, HT20_NUM_SUBCARRIERS);
                detail::required_energies_to_amplitudes<TURB_IQR_AGGREGATION_WIDTH>(
                    optimized, count, band, band_count, aggregated);
                float expected[HT20_SELECTED_BAND_SIZE]{};
                float actual[HT20_SELECTED_BAND_SIZE]{};
                const uint8_t selected = select_subcarrier_amplitudes(
                    reference, count, band, band_count, expected, HT20_SELECTED_BAND_SIZE);
                TEST_ASSERT_EQUAL(selected, select_subcarrier_amplitudes(
                    optimized, count, band, band_count, actual, HT20_SELECTED_BAND_SIZE));
                for (uint8_t i = 0U; i < selected; ++i) TEST_ASSERT_EQUAL_FLOAT(expected[i], actual[i]);
                if (aggregated) {
                    const uint8_t adjacent = select_adjacent_aggregated_subcarrier_amplitudes(
                        reference, count, band, band_count, TURB_IQR_AGGREGATION_WIDTH,
                        expected, HT20_SELECTED_BAND_SIZE);
                    TEST_ASSERT_EQUAL(adjacent, select_adjacent_aggregated_subcarrier_amplitudes(
                        optimized, count, band, band_count, TURB_IQR_AGGREGATION_WIDTH,
                        actual, HT20_SELECTED_BAND_SIZE));
                    for (uint8_t i = 0U; i < adjacent; ++i) TEST_ASSERT_EQUAL_FLOAT(expected[i], actual[i]);
                }
            }
        }
    }
}

void test_l1_reconfiguration_and_moves_preserve_profile_history(void) {
    L1DeltaTracker reused;
    for (const uint16_t lag : {uint16_t{1U}, L1_DELTA_LAG_MAX, uint16_t{L1_DELTA_LAG}}) {
        reused.configure(20U, lag);
        L1DeltaTracker fresh;
        fresh.configure(20U, lag);
        for (unsigned int packet = 0U; packet < 2U * lag + 20U; ++packet) {
            float amplitudes[HT20_SELECTED_BAND_SIZE];
            for (uint8_t tone = 0U; tone < HT20_SELECTED_BAND_SIZE; ++tone) {
                amplitudes[tone] = 1U + (packet * (tone + 1U)) % 23U;
            }
            if (packet % 7U == 0U) {
                reused.advance_missing_slots(2U);
                fresh.advance_missing_slots(2U);
            }
            reused.process(amplitudes, HT20_SELECTED_BAND_SIZE);
            fresh.process(amplitudes, HT20_SELECTED_BAND_SIZE);
            L1DeltaTracker moved(std::move(reused));
            reused = std::move(moved);
            TEST_ASSERT_EQUAL(fresh.count(), reused.count());
            TEST_ASSERT_EQUAL_FLOAT(fresh.delta_lag_ratio(), reused.delta_lag_ratio());
        }
        reused.configure(0U, lag);
        reused.advance_missing_slots(3U);
        TEST_ASSERT_EQUAL(0U, reused.count());
    }
}

struct TrajectoryFeatures {
    float innovation{0.0f};
    float excess{0.0f};
    float spread{0.0f};
    float kendall{0.0f};
};

TrajectoryFeatures trajectory_features_of(const ChannelShapeTrajectoryTracker &tracker) {
    TrajectoryFeatures features;
    tracker.trajectory_features(features.innovation, features.excess, features.spread, features.kendall);
    return features;
}

void test_channel_shape_trajectory_is_gain_and_stutter_invariant(void) {
    ChannelShapeTrajectoryTracker baseline;
    ChannelShapeTrajectoryTracker gained;
    baseline.configure(true);
    gained.configure(true);
    for (uint8_t step = 0U; step < 12U; step++) {
        const auto base_packet = make_trajectory_packet(step, 1);
        const auto gained_packet = make_trajectory_packet(step, 2);
        const uint64_t timestamp = static_cast<uint64_t>(step) * CHANNEL_SHAPE_BIN_US;
        baseline.process_packet(base_packet.data(), base_packet.size(), timestamp);
        gained.process_packet(gained_packet.data(), gained_packet.size(), timestamp);
        gained.process_packet(gained_packet.data(), gained_packet.size(), timestamp + 20000U);
    }
    TEST_ASSERT_TRUE(trajectory_features_of(baseline).innovation > 0.0f);
    TEST_ASSERT_TRUE(trajectory_features_of(baseline).excess > 0.0f);
    TEST_ASSERT_TRUE(trajectory_features_of(baseline).kendall > 0.0f);
    TEST_ASSERT_FLOAT_WITHIN(
        1e-6f, trajectory_features_of(baseline).innovation,
        trajectory_features_of(gained).innovation);
    TEST_ASSERT_FLOAT_WITHIN(
        1e-6f, trajectory_features_of(baseline).excess, trajectory_features_of(gained).excess);
    TEST_ASSERT_FLOAT_WITHIN(
        1e-6f, trajectory_features_of(baseline).kendall,
        trajectory_features_of(gained).kendall);
}

void test_trajectory_duplicate_packets_expire_old_motion(void) {
    ChannelShapeTrajectoryTracker tracker;
    tracker.configure(true);
    for (uint8_t step = 0U; step < 12U; ++step) {
        const auto packet = make_trajectory_packet(step, 1);
        tracker.process_packet(packet.data(), packet.size(),
                               static_cast<uint64_t>(step) * CHANNEL_SHAPE_BIN_US);
    }
    TEST_ASSERT_TRUE(trajectory_features_of(tracker).spread > 0.0f);
    const auto repeated = make_trajectory_packet(11U, 1);
    for (uint8_t step = 12U; step < 40U; ++step) {
        tracker.process_packet(repeated.data(), repeated.size(),
                               static_cast<uint64_t>(step) * CHANNEL_SHAPE_BIN_US);
    }
    TEST_ASSERT_EQUAL_FLOAT(0.0f, trajectory_features_of(tracker).innovation);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, trajectory_features_of(tracker).excess);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, trajectory_features_of(tracker).spread);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, trajectory_features_of(tracker).kendall);

    for (uint8_t step = 40U; step < 52U; ++step) {
        const auto packet = make_trajectory_packet(step - 40U, 1);
        tracker.process_packet(packet.data(), packet.size(),
                               static_cast<uint64_t>(step) * CHANNEL_SHAPE_BIN_US);
    }
    TEST_ASSERT_TRUE(trajectory_features_of(tracker).spread > 0.0f);
}

void test_shared_packet_frame_matches_direct_trajectory_tracker(void) {
    ChannelShapeTrajectoryTracker direct_trajectory;
    ChannelShapeTrajectoryTracker shared_trajectory;
    direct_trajectory.configure(true);
    shared_trajectory.configure(true);

    for (uint8_t step = 0U; step < 12U; step++) {
        const auto packet = make_trajectory_packet(step, 1);
        float packet_values[HT20_NUM_SUBCARRIERS]{};
        for (uint8_t subcarrier = 0U;
             subcarrier < HT20_NUM_SUBCARRIERS; subcarrier++) {
            const float imag = static_cast<float>(packet[subcarrier * 2U]);
            const float real = static_cast<float>(packet[subcarrier * 2U + 1U]);
            packet_values[subcarrier] = real * real + imag * imag;
        }
        const uint64_t timestamp =
            static_cast<uint64_t>(step) * CHANNEL_SHAPE_BIN_US;
        direct_trajectory.process_packet(
            packet.data(), packet.size(), timestamp);
        shared_trajectory.process_packet(
            packet.data(), packet.size(), timestamp,
            packet_values, HT20_NUM_SUBCARRIERS);
    }

    const TrajectoryFeatures direct = trajectory_features_of(direct_trajectory);
    const TrajectoryFeatures shared = trajectory_features_of(shared_trajectory);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, direct.innovation, shared.innovation);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, direct.excess, shared.excess);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, direct.spread, shared.spread);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, direct.kendall, shared.kendall);
    TEST_ASSERT_TRUE(shared.spread > 0.0f);
}

void test_utils_statistical_helpers_cover_edge_cases(void) {
    float no_values = calculate_mean(nullptr, 0);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, no_values);

    float float_values_even[] = {9.0f, 1.0f, 5.0f, 3.0f};
    TEST_ASSERT_EQUAL_FLOAT(4.0f, calculate_median_float(float_values_even, 4));

    float float_values_odd[] = {7.0f, 1.0f, 3.0f};
    TEST_ASSERT_EQUAL_FLOAT(3.0f, calculate_median_float(float_values_odd, 3));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_median_float(nullptr, 0));

    TEST_ASSERT_EQUAL_FLOAT(3.0f, apply_cv_normalization(6.0f, 2.0f));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, apply_cv_normalization(6.0f, 0.0f));
}

void test_temporal_csi_sampler_matches_fixed_slot_contract(void) {
    TEST_ASSERT_EQUAL(7U, TEMPORAL_CSI_MINIMUM_COVERAGE_NUMERATOR);
    TEST_ASSERT_EQUAL(10U, TEMPORAL_CSI_MINIMUM_COVERAGE_DENOMINATOR);
    TEST_ASSERT_EQUAL(100U, temporal_window_slots(100U, 1000U));
    TEST_ASSERT_EQUAL(141U, temporal_window_slots(94U, 1500U));
    TEST_ASSERT_EQUAL(70U, temporal_minimum_valid_slots(100U));
    TEST_ASSERT_EQUAL(99U, temporal_minimum_valid_slots(141U));
    TEST_ASSERT_EQUAL(5000U, temporal_minimum_sample_spacing_us(100U));

    TemporalCsiSampler sampler(10U, 1000U);
    for (uint32_t slot = 0U; slot < 10U; ++slot) {
        if (slot == 3U || slot == 7U || slot == 8U) continue;
        sampler.admit(slot * 100000U);
    }
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(9U, sampler.current_slot());
    TEST_ASSERT_EQUAL(7U, sampler.occupancy_slots());
    TEST_ASSERT_EQUAL(3U, sampler.missing_slots());
    TEST_ASSERT_EQUAL(7U, sampler.minimum_valid_slots());
    TEST_ASSERT_TRUE(sampler.is_ready());

    TemporalCsiSampler single(1U, 1000U);
    TEST_ASSERT_FALSE(single.admit(0U));
    TEST_ASSERT_FALSE(single.is_ready());
    TEST_ASSERT_TRUE(single.flush());
    TEST_ASSERT_TRUE(single.is_ready());
}

void test_temporal_csi_sampler_window_limits_and_rounding(void) {
    TemporalCsiSampler sampler;
    for (uint32_t value : {0U, 1U, 2U}) {
        TEST_ASSERT_EQUAL(value > 0U, sampler.configure(value, 1000U));
        TEST_ASSERT_EQUAL(value > 0U, sampler.configure(100U, value));
    }
    constexpr uint32_t max_window_ms = UINT32_MAX / 1000U;
    TEST_ASSERT_TRUE(sampler.configure(1U, max_window_ms - 1U));
    TEST_ASSERT_TRUE(sampler.configure(1U, max_window_ms));
    TEST_ASSERT_FALSE(sampler.configure(1U, max_window_ms + 1U));
    TEST_ASSERT_EQUAL(100U, temporal_window_slots(100U, 999U));
    TEST_ASSERT_EQUAL(100U, temporal_window_slots(100U, 1000U));
    TEST_ASSERT_EQUAL(101U, temporal_window_slots(100U, 1001U));
    TEST_ASSERT_EQUAL(70U, temporal_minimum_valid_slots(99U));
    TEST_ASSERT_EQUAL(70U, temporal_minimum_valid_slots(100U));
    TEST_ASSERT_EQUAL(71U, temporal_minimum_valid_slots(101U));
}

void test_temporal_csi_sampler_requires_both_window_span_and_coverage(void) {
    // At 10 pps the tenth slot completes the span, even with missing packets.
    for (uint32_t occupied : {6U, 7U, 8U}) {
        TemporalCsiSampler sampler(10U, 1000U);
        for (uint32_t slot = 0U; slot < occupied - 1U; ++slot) sampler.admit(slot * 100000U);
        sampler.admit(900000U);
        TEST_ASSERT_TRUE(sampler.flush());
        TEST_ASSERT_EQUAL(occupied, sampler.occupancy_slots());
        TEST_ASSERT_EQUAL(occupied >= 7U, sampler.is_ready());
    }
    TemporalCsiSampler full(10U, 1000U);
    for (uint32_t slot = 0U; slot <= 10U; ++slot) {
        full.admit(slot * 100000U);
        TEST_ASSERT_TRUE(full.flush());
        TEST_ASSERT_EQUAL(slot >= 9U, full.is_ready());
    }
}

void test_temporal_csi_sampler_rejects_bursts_bad_order_and_stale_packets(void) {
    TemporalCsiSampler sampler(100U, 1000U);
    TEST_ASSERT_FALSE(sampler.admit(1000000U));
    TEST_ASSERT_FALSE(sampler.admit(1000100U));
    TEST_ASSERT_FALSE(sampler.admit(1000500U));
    TEST_ASSERT_TRUE(sampler.admit(1009999U));
    TEST_ASSERT_FALSE(sampler.admit(1010000U));
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(3U, sampler.excess_packets());

    TEST_ASSERT_FALSE(sampler.admit(1010000U));
    TEST_ASSERT_FALSE(sampler.selected_current());
    TEST_ASSERT_FALSE(sampler.flush());
    TEST_ASSERT_FALSE(sampler.admit(1020000U, false));
    TEST_ASSERT_FALSE(sampler.selected_current());
    TEST_ASSERT_FALSE(sampler.flush());
    TEST_ASSERT_FALSE(sampler.admit(1009999U));
    TEST_ASSERT_FALSE(sampler.admit(1020000U, true, 2020000U, true));
    TEST_ASSERT_EQUAL(1U, sampler.out_of_order_packets());
    TEST_ASSERT_EQUAL(1U, sampler.stale_packets());
}

void test_temporal_csi_sampler_checks_age_and_gap_across_wrap(void) {
    constexpr uint32_t timestamp = UINT32_MAX - 99U;
    for (uint32_t age : {999999U, 1000000U, 1000001U, WRAPPING_TIMESTAMP_HALF_RANGE - 1U,
                         WRAPPING_TIMESTAMP_HALF_RANGE, WRAPPING_TIMESTAMP_HALF_RANGE + 1U}) {
        TemporalCsiSampler sampler(100U, 1000U);
        const bool forward = age < WRAPPING_TIMESTAMP_HALF_RANGE;
        const bool stale = forward && age >= 1000000U;
        sampler.admit(timestamp, true, timestamp + age, true);
        TEST_ASSERT_EQUAL(stale ? 1U : 0U, sampler.stale_packets());
        TEST_ASSERT_EQUAL(!stale, sampler.flush());

        // The same interval between consecutive arrivals starts a new epoch
        // only if it represents a forward gap of at least one full window.
        sampler.reset();
        sampler.admit(timestamp);
        TEST_ASSERT_EQUAL(forward, sampler.admit(timestamp + age));
        TEST_ASSERT_EQUAL(stale, sampler.gap_reset_required());
        TEST_ASSERT_EQUAL(forward ? 0U : 1U, sampler.out_of_order_packets());
        TEST_ASSERT_TRUE(sampler.flush());
        TEST_ASSERT_EQUAL(stale, sampler.reset_required());
    }
}

void test_temporal_csi_sampler_tolerates_alternating_scheduler_jitter(void) {
    TemporalCsiSampler sampler(100U, 1000U);
    TEST_ASSERT_FALSE(sampler.admit(0U));
    for (uint32_t pair = 1U; pair <= 50U; ++pair) {
        TEST_ASSERT_TRUE(sampler.admit(pair * 20000U - 11000U));
        TEST_ASSERT_TRUE(sampler.admit(pair * 20000U));
    }
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(101U, sampler.accepted_packets());
    TEST_ASSERT_EQUAL(0U, sampler.excess_packets());
    TEST_ASSERT_EQUAL(0U, sampler.missing_slots());
    TEST_ASSERT_EQUAL(100U, sampler.occupancy_slots());
    TEST_ASSERT_TRUE(sampler.is_ready());
}

void test_temporal_csi_sampler_fills_free_neighbour_slots(void) {
    // Mirrors the Python neighbour-slot traces in test_runtime_policy.py.
    TemporalCsiSampler sampler(100U, 1000U);
    const uint32_t timestamps[] = {0U, 15500U, 20500U, 25600U, 29000U, 34500U};
    uint64_t slots[6] = {};
    size_t committed = 0U;
    for (uint32_t timestamp : timestamps) {
        if (sampler.admit(timestamp)) slots[committed++] = sampler.current_slot();
    }
    TEST_ASSERT_TRUE(sampler.flush());
    slots[committed++] = sampler.current_slot();
    TEST_ASSERT_EQUAL(5U, committed);
    for (size_t index = 0U; index < committed; ++index) {
        TEST_ASSERT_EQUAL(index, slots[index]);
    }
    TEST_ASSERT_EQUAL(5U, sampler.accepted_packets());
    TEST_ASSERT_EQUAL(1U, sampler.excess_packets());
    TEST_ASSERT_EQUAL(0U, sampler.missing_slots());
    TEST_ASSERT_EQUAL(5U, sampler.occupancy_slots());

    // Outside the tolerance or closer than half a slot, nothing moves.
    TemporalCsiSampler bounded(100U, 1000U);
    for (uint32_t timestamp : {0U, 10000U, 12000U, 20000U, 22600U, 30000U}) {
        bounded.admit(timestamp);
    }
    TEST_ASSERT_TRUE(bounded.flush());
    TEST_ASSERT_EQUAL(4U, bounded.accepted_packets());
    TEST_ASSERT_EQUAL(2U, bounded.excess_packets());

    TemporalCsiSampler spaced(100U, 1000U);
    for (uint32_t timestamp : {0U, 17000U, 20500U, 24500U}) {
        spaced.admit(timestamp);
    }
    TEST_ASSERT_TRUE(spaced.flush());
    TEST_ASSERT_EQUAL(2U, spaced.accepted_packets());
    TEST_ASSERT_EQUAL(2U, spaced.excess_packets());
}

void test_temporal_csi_sampler_resolves_exact_slot_boundaries(void) {
    // Track retained payloads as the runtime does, so ties test which packet won.
    const auto check = [](const std::vector<uint32_t> &arrivals, const std::vector<uint32_t> &expected,
                          TemporalCsiSpacing spacing = TemporalCsiSpacing::HALF_SLOT) {
        TemporalCsiSampler sampler(100U, 1000U, spacing);
        std::vector<uint32_t> admitted;
        uint32_t pending = 0U;
        for (uint32_t timestamp : arrivals) {
            if (sampler.admit(timestamp)) admitted.push_back(pending);
            if (sampler.selected_current()) pending = timestamp;
        }
        if (sampler.flush()) admitted.push_back(pending);
        TEST_ASSERT_EQUAL(expected.size(), admitted.size());
        for (size_t i = 0; i < expected.size(); ++i) TEST_ASSERT_EQUAL(expected[i], admitted[i]);
        TEST_ASSERT_EQUAL(arrivals.size() - expected.size(), sampler.excess_packets());
    };
    check({0U, 4999U}, {0U});
    check({0U, 5000U}, {0U, 5000U});
    check({0U, 5001U}, {0U, 5001U});
    check({0U, 9000U, 10999U}, {0U, 10999U});
    check({0U, 9000U, 11000U}, {0U, 9000U});
    check({0U, 9000U, 11001U}, {0U, 9000U});
    check({0U, 14000U, 16000U}, {0U, 14000U});
    // Isolate half-slot spacing from rounding at the slot boundary.
    check({0U, 12000U, 16999U}, {0U, 12000U});
    check({0U, 12000U, 17000U}, {0U, 12000U, 17000U});
    check({0U, 12000U, 17001U}, {0U, 12000U, 17001U});
    check({0U, 8000U, 13000U}, {0U, 8000U, 13000U});
    // 13 ms spills into slot 2. A later packet in slot 1 cannot close it early.
    check({0U, 8000U, 13000U, 14000U, 20000U}, {0U, 8000U, 20000U});
    // Three-quarter-slot tolerance in both directions, without half-slot spacing.
    check({0U, 17499U, 20000U}, {0U, 17499U, 20000U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 17500U, 20000U}, {0U, 17500U, 20000U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 17501U, 20000U}, {0U, 20000U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 10000U, 12499U}, {0U, 10000U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 10000U, 12500U}, {0U, 10000U, 12500U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 10000U, 12501U}, {0U, 10000U, 12501U}, TemporalCsiSpacing::DISTINCT);
    check({0U, 10000U, 15000U, 20000U}, {0U, 10000U, 20000U});
}

void test_temporal_csi_sampler_rechecks_spacing_on_candidate_replacement(void) {
    TemporalCsiSampler sampler(100U, 1000U, TemporalCsiSpacing::DISTINCT);
    for (uint32_t timestamp : {0U, 14000U, 16000U}) sampler.admit(timestamp);
    sampler.set_spacing(TemporalCsiSpacing::HALF_SLOT);
    // Both improve on 16 ms, but only 19 ms clears the new minimum from 14 ms.
    sampler.admit(17000U);
    TEST_ASSERT_FALSE(sampler.selected_current());
    TEST_ASSERT_EQUAL(1U, sampler.excess_packets());
    sampler.admit(19000U);
    TEST_ASSERT_TRUE(sampler.selected_current());
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(2U, sampler.excess_packets());
    TEST_ASSERT_EQUAL(3U, sampler.accepted_packets());
}

void test_temporal_csi_sampler_distinct_spacing_is_opt_in(void) {
    // Mirrors the Python spacing traces in test_runtime_policy.py.
    TEST_ASSERT_EQUAL(1U, temporal_minimum_sample_spacing_us(100U, TemporalCsiSpacing::DISTINCT));
    TEST_ASSERT_EQUAL(5000U, temporal_minimum_sample_spacing_us(100U, TemporalCsiSpacing::HALF_SLOT));
    TEST_ASSERT_EQUAL(0U, temporal_minimum_sample_spacing_us(0U, TemporalCsiSpacing::DISTINCT));

    // A delayed pair after a gap: the earlier frame backfills slot 2 only
    // when distinct timestamps are enough.
    const uint32_t pair[] = {0U, 10000U, 26000U, 26113U, 40000U};
    TemporalCsiSampler half(100U, 1000U);
    TEST_ASSERT_TRUE(half.spacing() == TemporalCsiSpacing::HALF_SLOT);
    for (uint32_t timestamp : pair) half.admit(timestamp);
    TEST_ASSERT_TRUE(half.flush());
    TEST_ASSERT_EQUAL(4U, half.accepted_packets());
    TEST_ASSERT_EQUAL(1U, half.excess_packets());
    TEST_ASSERT_EQUAL(1U, half.missing_slots());

    TemporalCsiSampler distinct(100U, 1000U, TemporalCsiSpacing::DISTINCT);
    TEST_ASSERT_EQUAL(1U, distinct.minimum_sample_spacing_us());
    uint64_t slots[5] = {};
    size_t committed = 0U;
    for (uint32_t timestamp : pair) {
        if (distinct.admit(timestamp)) slots[committed++] = distinct.current_slot();
    }
    TEST_ASSERT_TRUE(distinct.flush());
    slots[committed++] = distinct.current_slot();
    TEST_ASSERT_EQUAL(5U, committed);
    for (size_t index = 0U; index < committed; ++index) {
        TEST_ASSERT_EQUAL(index, slots[index]);
    }
    TEST_ASSERT_EQUAL(0U, distinct.excess_packets());
    TEST_ASSERT_EQUAL(0U, distinct.missing_slots());

    // The neighbour tolerance still bounds a burst to one slot.
    for (TemporalCsiSpacing spacing : {TemporalCsiSpacing::HALF_SLOT, TemporalCsiSpacing::DISTINCT}) {
        TemporalCsiSampler burst(100U, 1000U, spacing);
        for (uint32_t timestamp : {0U, 10000U, 20000U, 20100U, 20200U, 20300U, 30000U}) {
            burst.admit(timestamp);
        }
        TEST_ASSERT_TRUE(burst.flush());
        TEST_ASSERT_EQUAL(4U, burst.accepted_packets());
        TEST_ASSERT_EQUAL(3U, burst.excess_packets());
    }

    // The rule can change on a live sampler and survives reconfiguration.
    TemporalCsiSampler live(100U, 1000U);
    TEST_ASSERT_FALSE(live.admit(0U));
    live.set_spacing(TemporalCsiSpacing::DISTINCT);
    TEST_ASSERT_TRUE(live.has_pending_candidate());
    TEST_ASSERT_EQUAL(1U, live.minimum_sample_spacing_us());
    TEST_ASSERT_TRUE(live.configure(50U, 1000U));
    TEST_ASSERT_TRUE(live.spacing() == TemporalCsiSpacing::DISTINCT);
    TEST_ASSERT_EQUAL(1U, live.minimum_sample_spacing_us());
}

void test_wrapping_timestamp_order_resyncs_only_after_an_advancing_run(void) {
    WrappingTimestampOrder order(1000U);
    TEST_ASSERT_TRUE(order.observe(100U) == WrappingTimestampOrderResult::FIRST);
    TEST_ASSERT_TRUE(order.observe(150U) == WrappingTimestampOrderResult::FORWARD);
    TEST_ASSERT_EQUAL(50U, order.delta());
    TEST_ASSERT_TRUE(order.observe(150U) == WrappingTimestampOrderResult::DUPLICATE);
    // An isolated late value is rejected, and the next forward value ends the run.
    TEST_ASSERT_TRUE(order.observe(120U) == WrappingTimestampOrderResult::BACKWARD);
    TEST_ASSERT_TRUE(order.observe(160U) == WrappingTimestampOrderResult::FORWARD);
    TEST_ASSERT_EQUAL(160U, order.last());

    // Values half a range ahead read as backward until they advance for the span.
    const uint32_t far = 160U + WRAPPING_TIMESTAMP_HALF_RANGE + 10U;
    TEST_ASSERT_TRUE(order.observe(far) == WrappingTimestampOrderResult::BACKWARD);
    TEST_ASSERT_TRUE(order.observe(far + 500U) == WrappingTimestampOrderResult::BACKWARD);
    // A run that stops advancing restarts from the new value.
    TEST_ASSERT_TRUE(order.observe(far + 400U) == WrappingTimestampOrderResult::BACKWARD);
    TEST_ASSERT_TRUE(order.observe(far + 1300U) == WrappingTimestampOrderResult::BACKWARD);
    // A repeated value inside the run is a duplicate and keeps the run's origin.
    TEST_ASSERT_TRUE(order.observe(far + 1300U) == WrappingTimestampOrderResult::DUPLICATE);
    TEST_ASSERT_TRUE(order.observe(far + 1400U) == WrappingTimestampOrderResult::RESYNC);
    TEST_ASSERT_EQUAL(far + 1400U, order.last());
    TEST_ASSERT_TRUE(order.observe(far + 1410U) == WrappingTimestampOrderResult::FORWARD);

    order.reset();
    TEST_ASSERT_FALSE(order.has_last());
    TEST_ASSERT_TRUE(order.observe(7U) == WrappingTimestampOrderResult::FIRST);
}

void test_temporal_csi_sampler_recovers_after_a_wrap_length_silence(void) {
    // Mirrors the Python silence trace in test_runtime_policy.py.
    constexpr uint32_t late = WRAPPING_TIMESTAMP_HALF_RANGE + 10U;
    for (uint32_t span : {999999U, 1000000U, 1000001U}) {
        TemporalCsiSampler clock(100U, 1000U);
        clock.admit(0U);
        TEST_ASSERT_FALSE(clock.admit(late));
        const bool resync = span >= 1000000U;
        TEST_ASSERT_EQUAL(resync, clock.admit(late + span));
        TEST_ASSERT_EQUAL(resync, clock.gap_reset_required());
        TEST_ASSERT_EQUAL(resync ? 1U : 2U, clock.out_of_order_packets());
        TEST_ASSERT_TRUE(clock.flush());
        TEST_ASSERT_EQUAL(resync, clock.reset_required());
    }

    TemporalCsiSampler sampler(100U, 1000U);
    for (uint32_t frame = 0U; frame < 100U; ++frame) sampler.admit(frame * 10000U);
    const uint64_t accepted_before = sampler.accepted_packets();
    // A 40-minute silence is longer than half the 32-bit clock.
    const uint32_t restart = 99U * 10000U + 2400000000U;
    bool gap_reset = false;
    for (uint32_t frame = 0U; frame < 300U; ++frame) {
        sampler.admit(restart + frame * 10000U);
        gap_reset = gap_reset || sampler.gap_reset_required();
        // Repeated frames neither count as late nor delay the resync.
        if (frame % 40U == 39U) sampler.admit(restart + frame * 10000U);
    }
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(100U, sampler.out_of_order_packets());
    TEST_ASSERT_TRUE(gap_reset);
    TEST_ASSERT_EQUAL(accepted_before + 1U + 200U, sampler.accepted_packets());
    TEST_ASSERT_TRUE(sampler.is_ready());

    // A single late frame inside a steady stream is still rejected without a new epoch.
    TemporalCsiSampler steady(100U, 1000U);
    for (uint32_t timestamp : {0U, 10000U, 20000U, 15000U, 30000U}) {
        steady.admit(timestamp);
        TEST_ASSERT_FALSE(steady.gap_reset_required());
    }
    TEST_ASSERT_TRUE(steady.flush());
    TEST_ASSERT_EQUAL(1U, steady.out_of_order_packets());
    TEST_ASSERT_EQUAL(4U, steady.accepted_packets());
}

void test_temporal_csi_sampler_handles_wrap_and_window_gap(void) {
    TemporalCsiSampler sampler(100U, 1000U);
    TEST_ASSERT_FALSE(sampler.admit(UINT32_MAX - 4999U));
    TEST_ASSERT_TRUE(sampler.admit(5000U));
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(1U, sampler.current_slot());
    TEST_ASSERT_FALSE(sampler.reset_required());
    TEST_ASSERT_FALSE(sampler.gap_reset_required());

    TEST_ASSERT_FALSE(sampler.admit(1005000U));
    TEST_ASSERT_FALSE(sampler.reset_required());
    TEST_ASSERT_TRUE(sampler.gap_reset_required());
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_TRUE(sampler.reset_required());
    TEST_ASSERT_FALSE(sampler.gap_reset_required());
    TEST_ASSERT_EQUAL(0U, sampler.current_slot());
    TEST_ASSERT_EQUAL(1U, sampler.occupancy_slots());
}

void test_temporal_csi_sampler_clears_window_without_rephasing(void) {
    TemporalCsiSampler sampler(100U, 1000U);
    TEST_ASSERT_FALSE(sampler.admit(1000000U));
    TEST_ASSERT_TRUE(sampler.admit(1010000U));
    TEST_ASSERT_EQUAL(0U, sampler.current_slot());

    sampler.clear_window_preserving_phase();
    TEST_ASSERT_EQUAL(0U, sampler.occupancy_slots());
    TEST_ASSERT_FALSE(sampler.has_pending_candidate());

    TEST_ASSERT_FALSE(sampler.admit(1020000U));
    TEST_ASSERT_TRUE(sampler.admit(1030000U));
    TEST_ASSERT_EQUAL(2U, sampler.current_slot());
    TEST_ASSERT_EQUAL(1U, sampler.missing_slots_before());
    TEST_ASSERT_EQUAL(1U, sampler.occupancy_slots());

    for (uint32_t slot = 4U; slot <= 72U; ++slot) {
        TEST_ASSERT_TRUE(sampler.admit(1000000U + slot * 10000U));
    }
    TEST_ASSERT_EQUAL(70U, sampler.occupancy_slots());
    TEST_ASSERT_FALSE(sampler.is_ready());

    for (uint32_t slot = 73U; slot <= 100U; ++slot) {
        TEST_ASSERT_TRUE(sampler.admit(1000000U + slot * 10000U));
        TEST_ASSERT_FALSE(sampler.is_ready());
    }
    TEST_ASSERT_TRUE(sampler.admit(2010000U));  // Commits slot 100, a full window from origin 1.
    TEST_ASSERT_TRUE(sampler.is_ready());
}

void test_temporal_csi_sampler_expires_skipped_slots_across_ring_wrap(void) {
    TemporalCsiSampler sampler(4U, 1000U);
    // At slot 6 the window still holds 3, 4, and 6. At 9 only 6 and 9 remain.
    const std::pair<uint32_t, uint32_t> trace[] = {
        {0U, 1U}, {1U, 2U}, {2U, 3U}, {3U, 4U}, {4U, 4U},
        {6U, 3U}, {9U, 2U}, {10U, 2U}, {11U, 3U},
    };
    for (const auto &[slot, occupied] : trace) {
        sampler.admit(slot * 250000U);
        TEST_ASSERT_TRUE(sampler.flush());
        TEST_ASSERT_EQUAL(slot, sampler.current_slot());
        TEST_ASSERT_EQUAL(occupied, sampler.occupancy_slots());
        TEST_ASSERT_EQUAL_FLOAT(occupied / 4.0f, sampler.occupancy_ratio());
    }

    // Rounding advances exactly one window before the gap timeout.
    sampler.admit(3749999U);
    TEST_ASSERT_FALSE(sampler.gap_reset_required());
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(4U, sampler.slots_advanced());
    TEST_ASSERT_EQUAL(3U, sampler.missing_slots_before());
    TEST_ASSERT_EQUAL(1U, sampler.occupancy_slots());
}

void test_temporal_csi_sampler_full_window_avoids_per_slot_expiration(void) {
    // Both intervals precede the gap deadline. Rounding advances 99 slots, then 100.
    TemporalCsiSampler sampler(100U, 1000U);
    TEST_ASSERT_FALSE(sampler.admit(0U));
    TEST_ASSERT_TRUE(sampler.admit(994999U));
    test::temporal_expiry_visits = 0U;
    TEST_ASSERT_TRUE(sampler.admit(1989999U));
    TEST_ASSERT_EQUAL(99U, sampler.slots_advanced());
    TEST_ASSERT_EQUAL(2U, sampler.occupancy_slots());
    TEST_ASSERT_TRUE(test::temporal_expiry_visits > 0U);

    test::temporal_expiry_visits = 0U;
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(100U, sampler.slots_advanced());
    TEST_ASSERT_EQUAL(1U, sampler.occupancy_slots());
    TEST_ASSERT_EQUAL(0U, test::temporal_expiry_visits);
}

void test_temporal_csi_sampler_only_reset_clears_lifetime_counters(void) {
    for (bool reset : {false, true}) {
        TemporalCsiSampler sampler(100U, 1000U);
        for (auto timestamp : {0U, 1U, 0U, 20000U, 30000U}) sampler.admit(timestamp);
        sampler.admit(40000U, true, 1040000U, true);
        TEST_ASSERT_TRUE(sampler.has_pending_candidate());
        if (reset) {
            sampler.reset();
        } else {
            sampler.clear_history();
        }
        TEST_ASSERT_FALSE(sampler.flush());
        TEST_ASSERT_EQUAL(0U, sampler.occupancy_slots());
        TEST_ASSERT_EQUAL(reset ? 0U : 2U, sampler.accepted_packets());
        TEST_ASSERT_EQUAL(reset ? 0U : 1U, sampler.excess_packets());
        TEST_ASSERT_EQUAL(reset ? 0U : 1U, sampler.out_of_order_packets());
        TEST_ASSERT_EQUAL(reset ? 0U : 1U, sampler.stale_packets());
        TEST_ASSERT_EQUAL(reset ? 0U : 1U, sampler.missing_slots());
        TEST_ASSERT_FALSE(sampler.admit(0U));
        TEST_ASSERT_TRUE(sampler.flush());
        TEST_ASSERT_EQUAL(0U, sampler.current_slot());
        TEST_ASSERT_EQUAL(0U, sampler.missing_slots_before());
    }
}

void test_temporal_csi_sampler_backfills_the_new_window_origin(void) {
    TemporalCsiSampler sampler(100U, 1000U);
    sampler.admit(0U);
    sampler.admit(10000U);
    sampler.clear_window_preserving_phase();
    // 20 ms wins slot 2. The displaced 15 ms packet can take the cleared slot 1.
    TEST_ASSERT_FALSE(sampler.admit(15000U));
    TEST_ASSERT_TRUE(sampler.admit(20000U));
    TEST_ASSERT_EQUAL(1U, sampler.current_slot());
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(2U, sampler.current_slot());
    TEST_ASSERT_EQUAL(2U, sampler.occupancy_slots());

    // With origin 2 even a distinct timestamp cannot backfill the old slot 1.
    sampler.reset();
    sampler.set_spacing(TemporalCsiSpacing::DISTINCT);
    sampler.admit(0U);
    sampler.admit(15000U);
    sampler.clear_window_preserving_phase();
    sampler.admit(16000U);
    TEST_ASSERT_FALSE(sampler.admit(20000U));
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(2U, sampler.current_slot());
    TEST_ASSERT_EQUAL(1U, sampler.occupancy_slots());
}

void test_temporal_csi_sampler_flush_does_not_reopen_a_committed_slot(void) {
    TemporalCsiSampler sampler(100U, 1000U, TemporalCsiSpacing::DISTINCT);
    sampler.admit(0U);
    TEST_ASSERT_TRUE(sampler.flush());
    sampler.admit(1000U);
    TEST_ASSERT_FALSE(sampler.selected_current());
    TEST_ASSERT_EQUAL(1U, sampler.excess_packets());
    sampler.admit(10000U);
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(2U, sampler.occupancy_slots());
}

void test_temporal_csi_sampler_matches_python_cross_runtime_trace(void) {
    TemporalCsiSampler sampler(20U, 500U);
    const uint32_t timestamps[] = {
        1000000U, 1000100U, 1050000U, 1150000U, 1150000U,
        1149999U, 1300000U, 1800000U, 1800100U, 1850000U,
    };
    const bool expected[] = {
        false, false, true, true, false, false, true, true, false, true,
    };
    for (size_t index = 0U; index < sizeof(timestamps) / sizeof(timestamps[0]); ++index) {
        TEST_ASSERT_EQUAL(expected[index], sampler.admit(timestamps[index]));
    }
    TEST_ASSERT_TRUE(sampler.flush());
    TEST_ASSERT_EQUAL(6U, sampler.accepted_packets());
    TEST_ASSERT_EQUAL(2U, sampler.excess_packets());
    TEST_ASSERT_EQUAL(1U, sampler.out_of_order_packets());
    TEST_ASSERT_EQUAL(3U, sampler.missing_slots());
    TEST_ASSERT_EQUAL(1U, sampler.current_slot());
    TEST_ASSERT_EQUAL(2U, sampler.occupancy_slots());
    TEST_ASSERT_FALSE(sampler.is_ready());
}

void test_utils_spatial_turbulence_handles_invalid_inputs(void) {
    // max_subcarrier is the length of magnitudes: indices at or above it are
    // dropped, so the array must be at least that long for the ones below it.
    float magnitudes[10] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    uint8_t invalid_band[] = {0, 7, 9};

    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence(nullptr, invalid_band, 3));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence(magnitudes, nullptr, 3));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence(magnitudes, invalid_band, 0));
    // Only index 0 is below the band limit, and one sample has no spread.
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence(magnitudes, invalid_band, 3, 4));

    float valid = calculate_spatial_turbulence(magnitudes, invalid_band, 3, 10);
    TEST_ASSERT_TRUE(valid >= 0.0f);

    auto packet = make_constant_packet(3, 4);
    uint8_t sparse_band[] = {0, 31, 63, 90};
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence_from_csi(nullptr, packet.size(), sparse_band, 4));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence_from_csi(packet.data(), 1, sparse_band, 4));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence_from_csi(packet.data(), packet.size(), nullptr, 4));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calculate_spatial_turbulence_from_csi(packet.data(), packet.size(), sparse_band, 0));

    float from_csi = calculate_spatial_turbulence_from_csi(packet.data(), packet.size(), sparse_band, 4);
    TEST_ASSERT_TRUE(from_csi >= 0.0f);
}

namespace {

// Build a payload that is populated everywhere except the guard bins of one
// layout, matching what the radio actually reports.
std::vector<int8_t> make_layout_packet(const uint8_t* null_bins, uint8_t null_count) {
    std::vector<int8_t> packet(HT20_CSI_LEN);
    for (uint16_t bin = 0; bin < HT20_NUM_SUBCARRIERS; ++bin) {
        packet[bin * 2] = static_cast<int8_t>(7 + (bin % 5));
        packet[bin * 2 + 1] = static_cast<int8_t>(-3 - (bin % 4));
    }
    for (uint8_t i = 0; i < null_count; ++i) {
        packet[null_bins[i] * 2] = 0;
        packet[null_bins[i] * 2 + 1] = 0;
    }
    return packet;
}

}  // namespace

void test_ht40_pairs_preserve_signed_components_and_centered_layout(void) {
    std::array<int8_t, HT40_COMPACT_CSI_LEN> raw{};
    for (int tone = -58; tone <= 58; ++tone) {
        if (std::abs(tone) < 2) continue;
        const size_t byte = static_cast<size_t>(tone + 58) * 2;
        raw[byte] = static_cast<int8_t>(tone);
        raw[byte + 1] = static_cast<int8_t>(-2 * tone);
    }
    const auto original = raw;
    std::array<int8_t, HT20_CSI_LEN + 1> grid;
    grid.fill(99);
    TEST_ASSERT_TRUE(project_ht40_pairs(raw.data(), raw.size(), grid.data(), grid.size()));
    TEST_ASSERT_EQUAL_UINT8_ARRAY(original.data(), raw.data(), raw.size());
    TEST_ASSERT_EQUAL(99, grid.back());
    for (int bin = 0; bin < 64; ++bin) {
        const int tone = bin - 32;
        const bool active = tone != 0 && std::abs(tone) <= 28;
        const int sign = tone < 0 ? -1 : 1;
        TEST_ASSERT_EQUAL(active ? 2 * tone + sign : 0, grid[2 * bin]);
        TEST_ASSERT_EQUAL(active ? -4 * tone - sign : 0, grid[2 * bin + 1]);
    }

    // Both full-scale inputs and negative half ties must survive narrowing.
    raw[2] = raw[4] = -128;
    raw[3] = raw[5] = 127;
    raw[6] = -128;
    raw[8] = -127;
    raw[7] = -128;
    raw[9] = 127;
    TEST_ASSERT_TRUE(project_ht40_pairs(raw.data(), raw.size(), grid.data(), HT20_CSI_LEN));
    TEST_ASSERT_EQUAL(-128, grid[8]);
    TEST_ASSERT_EQUAL(127, grid[9]);
    TEST_ASSERT_EQUAL(-128, grid[10]);
    TEST_ASSERT_EQUAL(-1, grid[11]);
    std::array<int16_t, HT20_CSI_LEN> sums{};
    TEST_ASSERT_FALSE(project_ht40_sums(raw.data(), raw.size(), sums.data(), sums.size() - 1U));
    TEST_ASSERT_TRUE(project_ht40_sums(raw.data(), raw.size(), sums.data(), sums.size()));
    TEST_ASSERT_EQUAL(-256, sums[8]);
    TEST_ASSERT_EQUAL(254, sums[9]);
    TEST_ASSERT_EQUAL(-255, sums[10]);
    TEST_ASSERT_EQUAL(-1, sums[11]);
}

void test_ht40_driver_orders_match_compact_projection(void) {
    std::array<int8_t, HT40_COMPACT_CSI_LEN> compact{};
    std::array<int8_t, HT40_FULL_CSI_LEN> classic{}, centered{};
    std::array<int8_t, HT40_CLASSIC_STBC_LEN> stbc{};
    for (int k = -58; k <= 58; ++k) {
        if (std::abs(k) < 2) continue;
        for (int component = 0; component < 2; ++component) {
            const int8_t value = static_cast<int8_t>(component ? -2 * k : k);
            compact[2 * (58 + k) + component] = value;
            classic[2 * ((128 + k) % 128) + component] = value;
            centered[2 * (64 + k) + component] = value;
            stbc[2 * ((121 + k) % 121) + component] = value;
        }
    }
    // Poison the first word and padding. No selected pair may read them.
    for (size_t j = 0; j < 4; ++j) classic[j] = centered[j] = stbc[j] = -128;
    stbc[242] = stbc[243] = 127;
    std::array<int8_t, HT20_CSI_LEN> expected{}, grid{};
    TEST_ASSERT_TRUE(project_ht40_pairs(compact.data(), compact.size(), expected.data(), expected.size()));
    for (const auto *row : {&classic, &centered}) {
        TEST_ASSERT_TRUE(project_ht40_pairs(row->data(), row->size(), grid.data(), grid.size(), true));
        TEST_ASSERT_TRUE(grid == expected);
    }
    TEST_ASSERT_TRUE(project_ht40_pairs(classic.data(), classic.size(), grid.data(), grid.size()));
    TEST_ASSERT_TRUE(grid == expected);
    TEST_ASSERT_TRUE(project_ht40_pairs(stbc.data(), stbc.size(), grid.data(), grid.size()));
    TEST_ASSERT_TRUE(grid == expected);
    classic.fill(0);
    TEST_ASSERT_FALSE(project_ht40_pairs(classic.data(), classic.size(), grid.data(), grid.size(), true));
    centered[2 * 124] = 1;
    TEST_ASSERT_FALSE(project_ht40_pairs(centered.data(), centered.size(), grid.data(), grid.size(), true));
    TEST_ASSERT_TRUE(grid == expected);
}

void test_ht40_pairs_reject_malformed_input_before_writing(void) {
    std::array<int8_t, HT40_COMPACT_CSI_LEN> raw{};
    std::array<int8_t, HT20_CSI_LEN> grid;
    grid.fill(42);
    const auto previous = grid;
    TEST_ASSERT_FALSE(project_ht40_pairs(nullptr, raw.size(), grid.data(), grid.size()));
    TEST_ASSERT_FALSE(project_ht40_pairs(raw.data(), raw.size(), nullptr, grid.size()));
    TEST_ASSERT_FALSE(project_ht40_pairs(raw.data(), raw.size(), raw.data(), raw.size()));
    TEST_ASSERT_FALSE(project_ht40_pairs(raw.data(), raw.size() - 1, grid.data(), grid.size()));
    TEST_ASSERT_FALSE(project_ht40_pairs(raw.data(), raw.size() + 1, grid.data(), grid.size()));
    TEST_ASSERT_FALSE(project_ht40_pairs(raw.data(), raw.size(), grid.data(), grid.size() - 1));
    for (size_t byte = 114; byte < 120; ++byte) {
        auto corrupt = raw;
        corrupt[byte] = 1;
        TEST_ASSERT_FALSE(project_ht40_pairs(corrupt.data(), corrupt.size(), grid.data(), grid.size()));
    }
    TEST_ASSERT_TRUE(grid == previous);
}

void test_ht20_bin_layout_detection_requires_positive_evidence(void) {
    constexpr uint8_t kNullCount = static_cast<uint8_t>(sizeof(HT20_CLASSIC_ONLY_NULL_BINS));

    auto classic = make_layout_packet(HT20_CLASSIC_ONLY_NULL_BINS, kNullCount);
    auto centered = make_layout_packet(HT20_CENTERED_ONLY_NULL_BINS, kNullCount);
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(classic.data(), classic.size()) ==
                     Ht20BinLayout::CLASSIC);
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(centered.data(), centered.size()) ==
                     Ht20BinLayout::CENTERED);

    // An all-zero payload is null under both conventions, so neither wins.
    std::vector<int8_t> empty(HT20_CSI_LEN, 0);
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(empty.data(), empty.size()) ==
                     Ht20BinLayout::UNKNOWN);

    // A single faded guard-adjacent tone withdraws the positive evidence rather
    // than guessing; the capture service latches the previous answer instead.
    auto faded = classic;
    faded[HT20_CENTERED_ONLY_NULL_BINS[0] * 2] = 0;
    faded[HT20_CENTERED_ONLY_NULL_BINS[0] * 2 + 1] = 0;
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(faded.data(), faded.size()) ==
                     Ht20BinLayout::UNKNOWN);

    TEST_ASSERT_TRUE(detect_ht20_bin_layout(nullptr, HT20_CSI_LEN) == Ht20BinLayout::UNKNOWN);
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(classic.data(), HT20_CSI_LEN_SHORT) ==
                     Ht20BinLayout::UNKNOWN);
}

void test_ht20_rotation_maps_classic_onto_centered(void) {
    constexpr uint8_t kNullCount = static_cast<uint8_t>(sizeof(HT20_CLASSIC_ONLY_NULL_BINS));
    auto classic = make_layout_packet(HT20_CLASSIC_ONLY_NULL_BINS, kNullCount);

    std::vector<int8_t> rotated(HT20_CSI_LEN);
    rotate_ht20_classic_to_centered(classic.data(), rotated.data());
    TEST_ASSERT_TRUE(detect_ht20_bin_layout(rotated.data(), rotated.size()) ==
                     Ht20BinLayout::CENTERED);

    // DC moves from bin 0 to HT20_DC_SUBCARRIER, which is what the band assumes.
    for (uint16_t bin = 0; bin < HT20_NUM_SUBCARRIERS; ++bin) {
        const uint16_t source = static_cast<uint16_t>((bin + HT20_DC_SUBCARRIER) % HT20_NUM_SUBCARRIERS);
        TEST_ASSERT_EQUAL_INT8(classic[source * 2], rotated[bin * 2]);
        TEST_ASSERT_EQUAL_INT8(classic[source * 2 + 1], rotated[bin * 2 + 1]);
    }

    // Rotating by half the FFT size is its own inverse.
    std::vector<int8_t> round_trip(HT20_CSI_LEN);
    rotate_ht20_classic_to_centered(rotated.data(), round_trip.data());
    TEST_ASSERT_TRUE(round_trip == classic);
}

void test_threshold_helpers_cover_ranges(void) {
    TEST_ASSERT_TRUE(is_valid_threshold(0.1f, 0.1f, 3.0f));
    TEST_ASSERT_TRUE(is_valid_threshold(3.0f, 0.1f, 3.0f));
    TEST_ASSERT_TRUE(is_valid_threshold(2.0f, 0.1f, 3.0f));
    TEST_ASSERT_FALSE(is_valid_threshold(NAN, 0.1f, 3.0f));
    TEST_ASSERT_FALSE(is_valid_threshold(0.0f, 0.1f, 3.0f));
    TEST_ASSERT_FALSE(is_valid_threshold(4.0f, 0.1f, 3.0f));

    TEST_ASSERT_EQUAL_FLOAT(0.1f, clamp_threshold(NAN, 0.1f, 3.0f));
    TEST_ASSERT_EQUAL_FLOAT(0.1f, clamp_threshold(-1.0f, 0.1f, 3.0f));
    TEST_ASSERT_EQUAL_FLOAT(3.0f, clamp_threshold(9.0f, 0.1f, 3.0f));
    TEST_ASSERT_EQUAL_FLOAT(2.0f, clamp_threshold(2.0f, 0.1f, 3.0f));

}

void test_startup_threshold_calibrator_gate_disabled_matches_max(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(3, false);
    calibrator.observe(true, 0.02f);
    calibrator.observe(true, 0.05f);
    calibrator.observe(true, 0.03f);

    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_TRUE(calibrator.is_successful());
    TEST_ASSERT_EQUAL_FLOAT(0.05f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("max", calibrator.statistic_name());

    // Neither a stable baseline nor a complete motion sequence enables the gate.
    calibrator.begin(200U, false);
    calibrator.observe(true, 0.05f, 200U);
    TEST_ASSERT_FALSE(calibrator.gate_accepted());
    calibrator.begin(200U, false);
    calibrator.observe(true, 0.05f, 50U);
    calibrator.observe(true, 0.12f, 50U);
    calibrator.observe(true, 0.05f, 50U);
    TEST_ASSERT_FALSE(calibrator.is_complete());
    calibrator.observe(true, 0.05f, 50U);
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_EQUAL_FLOAT(0.12f, calibrator.threshold_metric());
}

void test_startup_threshold_calibrator_gate_accepts_clean_startup(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(60, true);
    for (int i = 0; i < 60; ++i) {
        calibrator.observe(true, (i % 2 == 0) ? 0.05f : 0.048f);
    }

    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_TRUE(calibrator.gate_accepted());
    TEST_ASSERT_EQUAL_FLOAT(0.05f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("gated max", calibrator.statistic_name());
}

void test_startup_gate_includes_exact_spread_and_anchor_limits(void) {
    constexpr float quiet = 0.25f;
    for (float ratio : {STARTUP_GATE_SPREAD_RATIO, STARTUP_GATE_ANCHOR_RATIO}) {
        const float limit = quiet * ratio;
        for (float level : {std::nextafter(limit, 0.0f), limit, std::nextafter(limit, 1.0f)}) {
            StartupThresholdCalibrator calibrator;
            calibrator.begin(STARTUP_GATE_CHUNKS, true);
            // One raised chunk tests the maximum. All but one test the median.
            const bool single_peak = ratio == STARTUP_GATE_SPREAD_RATIO;
            calibrator.observe(true, quiet, single_peak ? STARTUP_GATE_CHUNKS - 1U : 1U);
            calibrator.observe(true, level, single_peak ? 1U : STARTUP_GATE_CHUNKS - 1U);
            TEST_ASSERT_EQUAL(level <= limit, calibrator.gate_accepted());
        }
    }
    // A discarded peak can still set the threshold if it agrees with the quiet anchor.
    constexpr float limit = quiet * STARTUP_GATE_ANCHOR_RATIO;
    for (float peak : {std::nextafter(limit, 0.0f), limit, std::nextafter(limit, 1.0f)}) {
        StartupThresholdCalibrator calibrator;
        calibrator.begin(STARTUP_GATE_CHUNKS + 1U, true);
        calibrator.observe(true, peak);
        calibrator.observe(true, quiet, STARTUP_GATE_CHUNKS);
        TEST_ASSERT_TRUE(calibrator.gate_accepted());
        TEST_ASSERT_TRUE(calibrator.threshold_metric() == (peak <= limit ? peak : quiet));
    }
}

void test_motion_first_calibration_ratio_boundaries(void) {
    auto completes_early = [](std::initializer_list<float> levels) {
        StartupThresholdCalibrator calibrator;
        calibrator.begin(static_cast<uint16_t>(levels.size() * STARTUP_MOTION_CHUNK_SIZE + 1U), true);
        for (float level : levels) {
            calibrator.observe(true, level, STARTUP_MOTION_CHUNK_SIZE);
        }
        return calibrator.is_complete();
    };
    constexpr float quiet = 0.25f;
    constexpr float motion = 0.75f;
    for (int side : {-1, 0, 1}) {
        auto probe = [side](float ratio) {
            const float edge = quiet * ratio;
            return side == 0 ? edge : std::nextafter(edge, side < 0 ? 0.0f : 1.0f);
        };
        const float anchor = probe(STARTUP_QUIET_STABILITY_RATIO);
        TEST_ASSERT_EQUAL(side <= 0, completes_early({quiet, anchor, motion, motion, quiet, quiet}));
        const float trigger = probe(STARTUP_MOTION_TRIGGER_RATIO);
        TEST_ASSERT_EQUAL(side >= 0, completes_early({quiet, quiet, trigger, trigger, quiet, quiet}));
        const float back = probe(STARTUP_QUIET_RETURN_RATIO);
        TEST_ASSERT_EQUAL(side <= 0, completes_early({quiet, quiet, motion, motion, back, back}));

        // An isolated peak precedes a rising quiet baseline. It sets the motion floor,
        // while the last two quiet chunks set the ceiling used by the strict gap test.
        const float peak = probe(STARTUP_MOTION_GAP_RATIO);
        const float low = quiet * 0.70f;
        const float middle = quiet * 0.85f;
        TEST_ASSERT_EQUAL(side > 0, completes_early({low, low, peak, middle, middle, middle,
                                                   motion, motion, quiet, quiet}));
    }
}

void test_startup_gate_counts_only_nonempty_chunks_at_the_budget_boundary(void) {
    constexpr uint16_t budget = 2U * STARTUP_GATE_CHUNKS;
    StartupThresholdCalibrator calibrator;
    for (uint16_t missing : {1U, 2U}) {
        // A ready zero is quiet evidence. Unready packets only spend budget.
        calibrator.begin(budget, true);
        calibrator.observe(true, 0.0f, 2U);
        calibrator.observe(false, 1.0f, missing);
        calibrator.observe(true, 0.0f, budget);
        TEST_ASSERT_TRUE(calibrator.is_complete());
        TEST_ASSERT_EQUAL(budget, calibrator.packet_count());
        TEST_ASSERT_EQUAL(budget - missing, calibrator.ready_packet_count());
        TEST_ASSERT_EQUAL(missing == 1U, calibrator.gate_accepted());
        TEST_ASSERT_EQUAL_FLOAT(0.0f, calibrator.threshold_metric());
    }

    // A partial tail must not evict the first full chunk and hide its peak.
    calibrator.begin(budget + 1U, true);
    calibrator.observe(true, 0.5f);
    calibrator.observe(true, 0.1f, budget);
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_FALSE(calibrator.gate_accepted());
    TEST_ASSERT_EQUAL_FLOAT(0.5f * STARTUP_NO_MOTION_FALLBACK_MARGIN, calibrator.threshold_metric());
}

void test_startup_threshold_calibrator_weighted_observation_matches_repeated(void) {
    StartupThresholdCalibrator weighted;
    StartupThresholdCalibrator repeated;
    weighted.begin(200, true);
    repeated.begin(200, true);
    const float metrics[] = {0.05f, 0.05f, 0.12f, 0.12f, 0.05f, 0.05f};
    for (size_t i = 0; i < sizeof(metrics) / sizeof(metrics[0]); ++i) {
        weighted.observe(true, metrics[i], 25U);
        for (uint16_t packet = 0; packet < 25U; ++packet) {
            repeated.observe(true, metrics[i]);
        }
    }

    TEST_ASSERT_EQUAL_INT(static_cast<int>(repeated.packet_count()),
                          static_cast<int>(weighted.packet_count()));
    TEST_ASSERT_EQUAL_INT(static_cast<int>(repeated.ready_packet_count()),
                          static_cast<int>(weighted.ready_packet_count()));
    TEST_ASSERT_EQUAL_FLOAT(repeated.threshold_metric(), weighted.threshold_metric());
    TEST_ASSERT_EQUAL_STRING(repeated.statistic_name(), weighted.statistic_name());
}

void test_calibration_motion_guard_restarts_then_rejects_within_budget(void) {
    using Verdict = CalibrationMotionGuard::Verdict;
    CalibrationMotionGuard guard;
    TEST_ASSERT_TRUE(guard.observe(1.0f, 25U) == Verdict::CONTINUE);

    // An exact fit leaves enough budget to restart the complete window.
    guard.begin(0.3f, 100U, 200U);
    TEST_ASSERT_TRUE(guard.observe(0.9f, 100U) == Verdict::RESTART);

    for (uint32_t remaining : {99U, 100U, 101U}) {
        constexpr float reference = 0.3f;
        guard.begin(reference, 100U, remaining + 3U);
        TEST_ASSERT_TRUE(guard.observe(std::nextafter(reference, 0.0f), 1U) == Verdict::CONTINUE);
        TEST_ASSERT_TRUE(guard.observe(reference, 1U) == Verdict::CONTINUE);
        const auto verdict = guard.observe(std::nextafter(reference, 1.0f), 1U);
        TEST_ASSERT_TRUE(verdict == (remaining < 100U ? Verdict::REJECT : Verdict::RESTART));
    }

    guard.begin(0.3f, 100U, 300U);
    // Only an evaluation above the reference counts as motion.
    TEST_ASSERT_TRUE(guard.observe(0.3f, 25U) == Verdict::CONTINUE);
    for (int i = 0; i < 3; ++i) {
        TEST_ASSERT_TRUE(guard.observe(0.1f, 25U) == Verdict::CONTINUE);
    }
    // 125 of 300 packets used: a full window still fits, so restart.
    TEST_ASSERT_TRUE(guard.observe(0.9f, 25U) == Verdict::RESTART);
    TEST_ASSERT_EQUAL(1, guard.restarts());
    // Evaluations the refilling window cannot score still spend budget.
    for (int i = 0; i < 3; ++i) {
        guard.skip(25U);
    }
    // 225 of 300 used: the next window no longer fits, so reject.
    TEST_ASSERT_TRUE(guard.observe(0.9f, 25U) == Verdict::REJECT);
    TEST_ASSERT_TRUE(guard.rejected());
    TEST_ASSERT_EQUAL_FLOAT(0.3f, guard.reference_threshold());

    guard.disable();
    TEST_ASSERT_FALSE(guard.active());
    TEST_ASSERT_FALSE(guard.rejected());
    TEST_ASSERT_EQUAL(0, guard.restarts());
    TEST_ASSERT_TRUE(guard.observe(1.0f, 25U) == Verdict::CONTINUE);
}

void test_motion_guard_never_recovers_spent_budget_after_uint32_wrap(void) {
    using Verdict = CalibrationMotionGuard::Verdict;
    CalibrationMotionGuard guard;
    for (bool gap : {false, true}) {
        guard.begin(0.3f, 100U, 300U);
        if (gap) {
            guard.skip(UINT32_MAX);
        } else {
            TEST_ASSERT_TRUE(guard.observe(0.3f, UINT32_MAX) == Verdict::CONTINUE);
        }
        TEST_ASSERT_FALSE(guard.rejected());
        TEST_ASSERT_TRUE(guard.observe(0.9f, 1U) == Verdict::REJECT);
        TEST_ASSERT_EQUAL(0, guard.restarts());
    }
}

void test_motion_guard_counts_zero_weight_as_one_packet(void) {
    using Verdict = CalibrationMotionGuard::Verdict;
    CalibrationMotionGuard guard;
    guard.begin(0.3f, 2U, 5U);
    guard.skip(0U);
    TEST_ASSERT_TRUE(guard.observe(0.3f, 0U) == Verdict::CONTINUE);
    TEST_ASSERT_TRUE(guard.observe(0.9f, 0U) == Verdict::RESTART);
    TEST_ASSERT_TRUE(guard.observe(0.9f, 0U) == Verdict::REJECT);
    TEST_ASSERT_EQUAL(1, guard.restarts());
}

void test_calibration_restart_counter_saturates_without_extending_the_budget(void) {
    using Verdict = CalibrationMotionGuard::Verdict;
    CalibrationMotionGuard guard;
    guard.begin(0.3f, 1U, UINT16_MAX + 2U);
    for (uint32_t i = 0; i < UINT16_MAX; ++i) {
        guard.observe(0.9f, 1U);
    }
    TEST_ASSERT_EQUAL(UINT16_MAX, guard.restarts());
    TEST_ASSERT_TRUE(guard.observe(0.9f, 1U) == Verdict::RESTART);
    TEST_ASSERT_EQUAL(UINT16_MAX, guard.restarts());
    TEST_ASSERT_TRUE(guard.observe(0.9f, 2U) == Verdict::REJECT);
    TEST_ASSERT_TRUE(guard.rejected());
}

void test_motion_first_calibrator_accepts_quiet_motion_quiet_before_budget(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(200, true);
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.05f);
    }
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.12f);
    }
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.05f);
    }
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_EQUAL_INT(150, static_cast<int>(calibrator.packet_count()));
    TEST_ASSERT_EQUAL_FLOAT(0.085f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("motion gap midpoint", calibrator.statistic_name());
}

void test_motion_first_short_spike_falls_back_to_quiet_first(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(100, true);
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.05f);
    }
    for (int i = 0; i < 25; ++i) {
        calibrator.observe(true, 0.12f);
    }
    for (int i = 0; i < 25; ++i) {
        calibrator.observe(true, 0.05f);
    }
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_EQUAL_FLOAT(0.05f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("quiet anchor", calibrator.statistic_name());
}

void test_motion_without_return_uses_fallback_inside_budget(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(100, true);
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.05f);
    }
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.12f);
    }
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_EQUAL_FLOAT(0.075f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("quiet anchor", calibrator.statistic_name());
}

void test_motion_without_return_is_stable_at_budget_boundary(void) {
    for (uint16_t target_packets = 100; target_packets <= 102; ++target_packets) {
        StartupThresholdCalibrator calibrator;
        calibrator.begin(target_packets, true);
        for (int i = 0; i < 50; ++i) {
            calibrator.observe(true, 0.05f);
        }
        for (int i = 50; i < target_packets; ++i) {
            calibrator.observe(true, 0.12f);
        }
        TEST_ASSERT_TRUE(calibrator.is_complete());
        TEST_ASSERT_EQUAL_FLOAT(0.075f, calibrator.threshold_metric());
    }
}

// A long quiet prefix must not stop motion-first from accepting: the bootstrap
// keeps only the last two chunks, so 300 quiet packets classify the same way 50
// do.
void test_motion_first_accepts_after_a_long_quiet_prefix(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(500, true);
    for (int i = 0; i < 300; ++i) {
        calibrator.observe(true, 0.05f);
    }
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.12f);
    }
    for (int i = 0; i < 50; ++i) {
        calibrator.observe(true, 0.05f);
    }

    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_EQUAL_INT(400, static_cast<int>(calibrator.packet_count()));
    TEST_ASSERT_EQUAL_FLOAT(0.085f, calibrator.threshold_metric());
    TEST_ASSERT_EQUAL_STRING("motion gap midpoint", calibrator.statistic_name());
}

void test_startup_calibrator_extends_inconclusive_evidence_in_steps(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(100U, false);
    TEST_ASSERT_FALSE(calibrator.extend_if_inconclusive(false));  // budget not spent
    for (int i = 0; i < 100; ++i) {
        TEST_ASSERT_FALSE(calibrator.is_complete());
        calibrator.observe(true, 0.1f);
    }
    TEST_ASSERT_TRUE(calibrator.is_complete());
    TEST_ASSERT_FALSE(calibrator.extend_if_inconclusive(true));
    // Half a base budget per step, up to three base budgets.
    for (uint16_t target : {150U, 200U, 250U, 300U}) {
        TEST_ASSERT_TRUE(calibrator.extend_if_inconclusive(false));
        TEST_ASSERT_EQUAL(target, calibrator.target_packets());
        for (int i = 0; i < 50; ++i) {
            TEST_ASSERT_FALSE(calibrator.is_complete());
            calibrator.observe(true, 0.1f);
        }
        TEST_ASSERT_TRUE(calibrator.is_complete());
        TEST_ASSERT_EQUAL(target, calibrator.packet_count());
    }
    TEST_ASSERT_FALSE(calibrator.extend_if_inconclusive(false));
    TEST_ASSERT_EQUAL(100, calibrator.base_target_packets());
}

void test_startup_calibrator_clips_weight_at_each_extension_and_uint16_limit(void) {
    StartupThresholdCalibrator calibrator;
    calibrator.begin(30000U, false);
    for (uint32_t target : {30000U, 45000U, 60000U, 65535U}) {
        TEST_ASSERT_EQUAL(target, calibrator.target_packets());
        calibrator.observe(true, 0.125f, UINT16_MAX);
        TEST_ASSERT_TRUE(calibrator.is_complete());
        TEST_ASSERT_EQUAL(target, calibrator.packet_count());
        TEST_ASSERT_EQUAL(target, calibrator.ready_packet_count());
        TEST_ASSERT_EQUAL(target < UINT16_MAX, calibrator.extend_if_inconclusive(false));
    }
    calibrator.observe(true, 1.0f);
    TEST_ASSERT_EQUAL(UINT16_MAX, calibrator.packet_count());
    TEST_ASSERT_EQUAL_FLOAT(0.125f, calibrator.threshold_metric());
}

void test_detector_startup_gate_traits(void) {
    // Lightweight reads its q95 over the whole budget, so the gate's
    // motion-first early exit stays off for every shipped detector.
    LightweightDetector classic;
    HighAccuracyDetector ml;
    TEST_ASSERT_FALSE(classic.startup_gate_enabled());
    TEST_ASSERT_FALSE(ml.startup_gate_enabled());
}

void test_ml_feature_helpers_cover_guard_paths(void) {
    float sample[] = {1.0f, 3.0f, 5.0f, 7.0f};

    TEST_ASSERT_EQUAL_FLOAT(0.0f, calc_autocorrelation(sample, 2, 2.0f, 1.0f, 1));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, calc_autocorrelation(sample, 4, 4.0f, 0.0f, 1));
    // A scratch that cannot back the sort leaves zcr at zero rather
    // than reading past its end.
    MLStatNeeds needs;
    needs.sorted = true;
    needs.zcr = true;
    MLSeriesStats stats;
    compute_ml_series_stats(sample, 4, &stats, needs, MLSeriesScratch{});
    TEST_ASSERT_EQUAL_FLOAT(0.0f, stats.zcr);

    float sort_scratch[4];
    const MLSeriesScratch scratch{sort_scratch, 4U};
    compute_ml_series_stats(sample, 4, &stats, needs, scratch);
    TEST_ASSERT_EQUAL_FLOAT(1.0f / 3.0f, stats.zcr);

    float duplicate_sample[] = {4.0f, 1.0f, 4.0f, 2.0f,
                                2.0f, 8.0f, 4.0f, 2.0f};
    float duplicate_scratch[8];
    needs.mean = true;
    needs.iqr = true;
    compute_ml_series_stats(
        duplicate_sample, 8, &stats, needs,
        MLSeriesScratch{duplicate_scratch, 8U});
    TEST_ASSERT_EQUAL_FLOAT(2.0f, stats.iqr);
    TEST_ASSERT_EQUAL_FLOAT(5.0f / 7.0f, stats.zcr);
}

void test_lightweight_detector_move_semantics_and_base_accessors(void) {
    auto packet = make_constant_packet(3, 4);

    LightweightDetector source(5, 0.75f);
    source.configure_lowpass(true, 2.0f);
    source.configure_hampel(true, 5, 2.5f);
    source.process_packet(nullptr, packet.size(), DEFAULT_SUBCARRIERS, HT20_SELECTED_BAND_SIZE);
    source.process_packet(packet.data(), packet.size(), DEFAULT_SUBCARRIERS, HT20_SELECTED_BAND_SIZE);

    TEST_ASSERT_NOT_NULL(source.get_turbulence_buffer());
    TEST_ASSERT_EQUAL(1, source.get_buffer_count());

    LightweightDetector moved(std::move(source));
    TEST_ASSERT_NULL(source.get_turbulence_buffer());
    TEST_ASSERT_TRUE(moved.is_lowpass_enabled());
    TEST_ASSERT_TRUE(moved.is_hampel_enabled());
    TEST_ASSERT_EQUAL(1, moved.get_total_packets());
    TEST_ASSERT_EQUAL(1, moved.get_buffer_count());
    TEST_ASSERT_EQUAL_FLOAT(0.75f, moved.get_threshold());

    // Keep detecting after the move: this drives the reorder buffer and the
    // L1-delta ring, which the move had to carry over.
    const uint16_t window = moved.get_window_size();
    fill_past_window(moved, static_cast<uint16_t>(window + 20));
    moved.update_state();
    TEST_ASSERT_EQUAL(window, moved.get_buffer_count());
    TEST_ASSERT_TRUE(moved.is_ready());
    TEST_ASSERT_FALSE(std::isnan(moved.get_motion_metric()));

    LightweightDetector assigned(7, 4.0f);
    assigned = std::move(moved);
    TEST_ASSERT_NULL(moved.get_turbulence_buffer());
    TEST_ASSERT_TRUE(assigned.is_lowpass_enabled());
    TEST_ASSERT_TRUE(assigned.is_hampel_enabled());
    TEST_ASSERT_EQUAL(window, assigned.get_buffer_count());

    fill_past_window(assigned, 30);
    assigned.update_state();
    TEST_ASSERT_TRUE(assigned.is_ready());
    TEST_ASSERT_FALSE(std::isnan(assigned.get_motion_metric()));
}

void test_high_accuracy_detector_move_semantics_and_cv_state(void) {
    auto packet = make_constant_packet(3, 4);

    HighAccuracyDetector source(6, 6.0f);
    source.process_packet(packet.data(), packet.size(), DEFAULT_SUBCARRIERS, HT20_SELECTED_BAND_SIZE);

    HighAccuracyDetector moved(std::move(source));
    TEST_ASSERT_NULL(source.get_turbulence_buffer());
    TEST_ASSERT_EQUAL_FLOAT(1.0f, moved.get_threshold());
    TEST_ASSERT_EQUAL_FLOAT(0.0f, moved.get_motion_metric());

    // Run inference after the move: this drives the feature scratch block and
    // the reorder buffer, which the move had to carry over.
    const uint16_t window = moved.get_window_size();
    fill_past_window(moved, static_cast<uint16_t>(window + 20));
    moved.update_state();
    TEST_ASSERT_EQUAL(window, moved.get_buffer_count());
    TEST_ASSERT_FALSE(std::isnan(moved.get_motion_metric()));

    HighAccuracyDetector assigned(10, 7.0f);
    assigned = std::move(moved);
    TEST_ASSERT_NULL(moved.get_turbulence_buffer());
    TEST_ASSERT_EQUAL_FLOAT(1.0f, assigned.get_threshold());
    TEST_ASSERT_EQUAL(window, assigned.get_buffer_count());

    fill_past_window(assigned, 30);
    assigned.update_state();
    TEST_ASSERT_FALSE(std::isnan(assigned.get_motion_metric()));
}

void test_detector_csi_preparation_uses_metadata_and_preserves_other_tones(void) {
    for (bool lltf : {false, true}) {
        for (bool invalid : {false, true}) {
            for (Ht20BinLayout layout : {Ht20BinLayout::CLASSIC, Ht20BinLayout::CENTERED}) {
                std::array<int8_t, HT20_CSI_LEN> data{};
                for (unsigned i = 0; i < data.size(); ++i) data[i] = static_cast<int8_t>(i);
                data[64] = data[65] = data[66] = data[67] = 0;
                const auto original = data;
                auto expected = original;
                if (lltf) {
                    for (uint8_t bin : HT20_LLTF_MISSING_BINS) {
                        const unsigned source = bin < HT20_DC_SUBCARRIER ? 12 : 116;
                        expected[bin * 2] = original[source];
                        expected[bin * 2 + 1] = original[source + 1];
                    }
                }
                if (invalid && layout == Ht20BinLayout::CLASSIC) {
                    expected[66] = original[68];
                    expected[67] = original[69];
                }
                TEST_ASSERT_TRUE(prepare_ht20_detector_input(data.data(), data.size(), lltf, invalid, layout));
                TEST_ASSERT_TRUE(data == expected);
            }
        }
    }
    std::array<int8_t, HT20_CSI_LEN> data{};
    data.fill(7);
    const auto original = data;
    TEST_ASSERT_FALSE(prepare_ht20_detector_input(data.data(), data.size(), true, true));
    TEST_ASSERT_TRUE(data == original);
    TEST_ASSERT_FALSE(prepare_ht20_detector_input(nullptr, HT20_CSI_LEN, true));
    TEST_ASSERT_FALSE(prepare_ht20_detector_input(data.data(), HT20_CSI_LEN - 2, true));
}

int process(void) {
    UNITY_BEGIN();
    RUN_TEST(test_detector_csi_preparation_uses_metadata_and_preserves_other_tones);
    RUN_TEST(test_utils_statistical_helpers_cover_edge_cases);
    RUN_TEST(test_temporal_csi_sampler_matches_fixed_slot_contract);
    RUN_TEST(test_temporal_csi_sampler_rejects_bursts_bad_order_and_stale_packets);
    RUN_TEST(test_temporal_csi_sampler_window_limits_and_rounding);
    RUN_TEST(test_temporal_csi_sampler_requires_both_window_span_and_coverage);
    RUN_TEST(test_temporal_csi_sampler_checks_age_and_gap_across_wrap);
    RUN_TEST(test_temporal_csi_sampler_tolerates_alternating_scheduler_jitter);
    RUN_TEST(test_temporal_csi_sampler_fills_free_neighbour_slots);
    RUN_TEST(test_temporal_csi_sampler_resolves_exact_slot_boundaries);
    RUN_TEST(test_temporal_csi_sampler_rechecks_spacing_on_candidate_replacement);
    RUN_TEST(test_temporal_csi_sampler_distinct_spacing_is_opt_in);
    RUN_TEST(test_wrapping_timestamp_order_resyncs_only_after_an_advancing_run);
    RUN_TEST(test_temporal_csi_sampler_recovers_after_a_wrap_length_silence);
    RUN_TEST(test_temporal_csi_sampler_handles_wrap_and_window_gap);
    RUN_TEST(test_temporal_csi_sampler_clears_window_without_rephasing);
    RUN_TEST(test_temporal_csi_sampler_expires_skipped_slots_across_ring_wrap);
    RUN_TEST(test_temporal_csi_sampler_full_window_avoids_per_slot_expiration);
    RUN_TEST(test_temporal_csi_sampler_only_reset_clears_lifetime_counters);
    RUN_TEST(test_temporal_csi_sampler_backfills_the_new_window_origin);
    RUN_TEST(test_temporal_csi_sampler_flush_does_not_reopen_a_committed_slot);
    RUN_TEST(test_temporal_csi_sampler_matches_python_cross_runtime_trace);
    RUN_TEST(test_utils_spatial_turbulence_handles_invalid_inputs);
    RUN_TEST(test_ht40_pairs_preserve_signed_components_and_centered_layout);
    RUN_TEST(test_ht40_driver_orders_match_compact_projection);
    RUN_TEST(test_ht40_pairs_reject_malformed_input_before_writing);
    RUN_TEST(test_ht20_bin_layout_detection_requires_positive_evidence);
    RUN_TEST(test_ht20_rotation_maps_classic_onto_centered);
    RUN_TEST(test_threshold_helpers_cover_ranges);
    RUN_TEST(test_startup_threshold_calibrator_gate_disabled_matches_max);
    RUN_TEST(test_startup_threshold_calibrator_gate_accepts_clean_startup);
    RUN_TEST(test_startup_gate_includes_exact_spread_and_anchor_limits);
    RUN_TEST(test_motion_first_calibration_ratio_boundaries);
    RUN_TEST(test_startup_gate_counts_only_nonempty_chunks_at_the_budget_boundary);
    RUN_TEST(test_startup_threshold_calibrator_weighted_observation_matches_repeated);
    RUN_TEST(test_motion_first_calibrator_accepts_quiet_motion_quiet_before_budget);
    RUN_TEST(test_calibration_motion_guard_restarts_then_rejects_within_budget);
    RUN_TEST(test_motion_guard_never_recovers_spent_budget_after_uint32_wrap);
    RUN_TEST(test_motion_guard_counts_zero_weight_as_one_packet);
    RUN_TEST(test_calibration_restart_counter_saturates_without_extending_the_budget);
    RUN_TEST(test_motion_first_short_spike_falls_back_to_quiet_first);
    RUN_TEST(test_motion_without_return_uses_fallback_inside_budget);
    RUN_TEST(test_motion_without_return_is_stable_at_budget_boundary);
    RUN_TEST(test_motion_first_accepts_after_a_long_quiet_prefix);
    RUN_TEST(test_startup_calibrator_extends_inconclusive_evidence_in_steps);
    RUN_TEST(test_startup_calibrator_clips_weight_at_each_extension_and_uint16_limit);
    RUN_TEST(test_detector_startup_gate_traits);
    RUN_TEST(test_ml_feature_helpers_cover_guard_paths);
    RUN_TEST(test_required_amplitudes_preserve_selected_and_aggregated_bands);
    RUN_TEST(test_l1_reconfiguration_and_moves_preserve_profile_history);
    RUN_TEST(test_channel_shape_trajectory_is_gain_and_stutter_invariant);
    RUN_TEST(test_trajectory_duplicate_packets_expire_old_motion);
    RUN_TEST(test_shared_packet_frame_matches_direct_trajectory_tracker);
    RUN_TEST(test_lightweight_detector_move_semantics_and_base_accessors);
    RUN_TEST(test_high_accuracy_detector_move_semantics_and_cv_state);
    return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
