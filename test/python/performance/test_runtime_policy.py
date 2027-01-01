# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Runtime Policy Tests

Tests for runtime evaluation policy helpers.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from math import ceil
from unittest.mock import Mock, call

import pytest
from hypothesis import example, given, settings, strategies as st

from detector_interface import MotionState
from micro_espectre import temporal_csi_sampler as micro_sampler
from motion_hit_limits import MOTION_HITS_MIN, MOTION_HITS_MAX
import config
from runtime_policy import PacketTimingTracker, RuntimeMotionPolicy, derive_detector_timing
from temporal_csi_sampler import (
    SPACING_DISTINCT,
    SPACING_HALF_SLOT,
    TemporalCsiSampler,
    minimum_sample_spacing_us,
    minimum_valid_slots,
    temporal_window_slots,
)
from tools.lib.temporal_replay import TemporalReplayController, iter_temporal_admissions


class TestTemporalCsiSampler:
    @staticmethod
    def replay(sampler, timestamps):
        pending = None
        admitted = []
        for timestamp in timestamps:
            emitted = sampler.admit(timestamp)
            if emitted:
                admitted.append(pending)
                pending = None
            if sampler.selected_current:
                pending = timestamp
        if sampler.flush():
            admitted.append(pending)
        return admitted

    @settings(max_examples=100, derandomize=True, deadline=None)
    @given(
        rate=st.integers(16, 120),
        steps=st.lists(st.tuples(st.integers(1, 3), st.integers(-200, 200)), min_size=6, max_size=48),
    )
    @example(rate=40, steps=[(1, 100), (2, -100)] * 3)  # Exactly seven of ten slots.
    def test_jittered_packets_match_the_occupied_slot_set(self, rate, steps):
        # Jitter stays within 20% of a slot. Even the closest pair clears
        # half-slot spacing, and the largest gap is below the 250 ms window.
        sampler = TemporalCsiSampler(rate, 250)
        slots = [0]
        timestamps = [0]
        for advance, jitter in steps:
            slots.append(slots[-1] + advance)
            timestamps.append((slots[-1] * 1_000_000 + jitter * 1000) // rate)

        assert self.replay(sampler, timestamps) == timestamps
        width = ceil(rate / 4)
        occupied = sum(slot > slots[-1] - width for slot in slots)
        assert sampler.current_slot == slots[-1]
        assert sampler.missing_slots == slots[-1] + 1 - len(slots)
        assert sampler.occupancy_slots == occupied
        assert sampler.is_ready == (slots[-1] + 1 >= width and 10 * occupied >= 7 * width)

    @settings(max_examples=100, derandomize=True, deadline=None)
    @given(
        rate=st.integers(16, 120),
        spacing=st.sampled_from((SPACING_HALF_SLOT, SPACING_DISTINCT)),
        until_wrap=st.integers(1, 250_000),
        deltas=st.lists(
            st.one_of(st.integers(0, 40_000), st.sampled_from((0, 1, 249_999, 250_000, 250_001))),
            min_size=3, max_size=48,
        ),
    )
    @example(rate=100, spacing=SPACING_HALF_SLOT, until_wrap=250_000, deltas=[249_999, 250_000, 250_001])
    def test_wrapping_the_clock_preserves_admission_and_gap_resets(self, rate, spacing, until_wrap, deltas):
        linear = TemporalCsiSampler(rate, 250, spacing)
        wrapped = TemporalCsiSampler(rate, 250, spacing)
        elapsed = 0
        reset_pending = False
        for delta in [0, *deltas]:
            elapsed += delta
            emitted = wrapped.admit((elapsed - until_wrap) % 2**32)
            assert emitted == linear.admit(elapsed)
            assert wrapped.selected_current == linear.selected_current
            assert wrapped.current_slot == linear.current_slot
            assert wrapped.gap_reset_required == linear.gap_reset_required == (delta >= 250_000)
            # A second gap can commit the first payload of the preceding epoch.
            assert wrapped.reset_required == (emitted and reset_pending)
            if emitted:
                reset_pending = False
            if delta >= 250_000:
                assert wrapped.occupancy_slots == 0
                assert not wrapped.is_ready
                reset_pending = True
        assert wrapped.flush() == linear.flush()
        assert wrapped.reset_required == reset_pending
        assert wrapped.accepted_packets == linear.accepted_packets
        assert wrapped.missing_slots == linear.missing_slots
        assert wrapped.accepted_packets + wrapped.excess_packets == 1 + sum(delta > 0 for delta in deltas)

    def test_derives_window_and_coverage_without_hardcoded_packet_floor(self):
        assert temporal_window_slots(100, 1000) == 100
        assert temporal_window_slots(94, 1500) == 141
        assert minimum_valid_slots(100) == 70
        assert minimum_valid_slots(141) == 99
        assert minimum_sample_spacing_us(100) == 5_000

    @pytest.mark.parametrize("value", [0, 1, 2])
    def test_rate_and_duration_must_be_positive(self, value):
        for rate, duration in [(value, 1000), (100, value)]:
            if value == 0:
                with pytest.raises(ValueError):
                    TemporalCsiSampler(rate, duration)
                with pytest.raises(ValueError):
                    micro_sampler.temporal_window_slots(rate, duration)
            else:
                sampler = TemporalCsiSampler(rate, duration)
                assert sampler.window_slots == micro_sampler.temporal_window_slots(rate, duration)
                assert sampler.window_slots > 0

    @pytest.mark.parametrize("duration, slots", [(999, 100), (1000, 100), (1001, 101)])
    def test_window_rounds_up_at_the_slot_boundary(self, duration, slots):
        assert temporal_window_slots(100, duration) == slots
        assert micro_sampler.temporal_window_slots(100, duration) == slots

    @pytest.mark.parametrize("slots, required", [(99, 70), (100, 70), (101, 71)])
    def test_coverage_rounds_up_at_the_seven_tenths_boundary(self, slots, required):
        assert minimum_valid_slots(slots) == required
        assert micro_sampler.minimum_valid_slots(slots) == required

    def test_admits_one_packet_per_slot_and_counts_burst_excess(self):
        sampler = TemporalCsiSampler(100, 1000)

        admitted = self.replay(
            sampler,
            (1_000_000, 1_000_100, 1_000_500, 1_009_999, 1_010_000),
        )

        assert admitted == [1_000_000, 1_010_000]
        assert sampler.accepted_packets == 2
        assert sampler.excess_packets == 3
        assert sampler.current_slot == 1

    def test_centered_slots_tolerate_alternating_scheduler_jitter(self):
        sampler = TemporalCsiSampler(100, 1000)

        timestamps = [0]
        for pair in range(1, 51):
            timestamps.extend((pair * 20_000 - 11_000, pair * 20_000))

        assert self.replay(sampler, timestamps) == timestamps
        assert sampler.accepted_packets == 101
        assert sampler.excess_packets == 0
        assert sampler.missing_slots == 0
        assert sampler.occupancy_slots == 100
        assert sampler.is_ready

    def test_competing_candidates_fill_free_neighbour_slots(self):
        sampler = TemporalCsiSampler(100, 1000)

        # 15.5 ms loses slot 2 to 20.5 ms and moves back to the free slot 1.
        # 25.6 ms loses slot 3 with no free slot behind it. 34.5 ms loses
        # slot 3 to 29 ms and moves forward to slot 4.
        timestamps = (0, 15_500, 20_500, 25_600, 29_000, 34_500)
        slots = []
        for timestamp in timestamps:
            if sampler.admit(timestamp):
                slots.append(sampler.current_slot)
        assert sampler.flush()
        slots.append(sampler.current_slot)

        assert slots == [0, 1, 2, 3, 4]
        assert sampler.accepted_packets == 5
        assert sampler.excess_packets == 1
        assert sampler.missing_slots == 0
        assert sampler.occupancy_slots == 5

    def test_neighbour_slots_keep_tolerance_and_spacing(self):
        sampler = TemporalCsiSampler(100, 1000)

        # 12 ms is 8 ms from slot 2, beyond three quarters of a slot.
        # 22.6 ms is close enough to slot 3 but only 2.6 ms after 20 ms.
        assert self.replay(sampler, (0, 10_000, 12_000, 20_000, 22_600, 30_000)) == [
            0, 10_000, 20_000, 30_000
        ]
        # 17 ms cannot move back to slot 1, and 24.5 ms cannot move forward to
        # slot 3, because each is less than half a slot from 20.5 ms.
        sampler = TemporalCsiSampler(100, 1000)
        assert self.replay(sampler, (0, 17_000, 20_500, 24_500)) == [0, 20_500]
        assert sampler.excess_packets == 2

    @pytest.mark.parametrize("timestamps, spacing, expected", [
        pytest.param((0, 4_999), SPACING_HALF_SLOT, [0], id="before-half-slot"),
        pytest.param((0, 5_000), SPACING_HALF_SLOT, [0, 5_000], id="half-slot-apart"),
        pytest.param((0, 5_001), SPACING_HALF_SLOT, [0, 5_001], id="after-half-slot"),
        pytest.param((0, 9_000, 10_999), SPACING_HALF_SLOT, [0, 10_999], id="later-closer"),
        pytest.param((0, 9_000, 11_000), SPACING_HALF_SLOT, [0, 9_000], id="earlier-wins-tie"),
        pytest.param((0, 9_000, 11_001), SPACING_HALF_SLOT, [0, 9_000], id="earlier-closer"),
        pytest.param((0, 14_000, 16_000), SPACING_HALF_SLOT, [0, 14_000], id="too-close-across-slots"),
        pytest.param((0, 12_000, 16_999), SPACING_HALF_SLOT, [0, 12_000], id="below-spacing"),
        pytest.param((0, 12_000, 17_000), SPACING_HALF_SLOT, [0, 12_000, 17_000], id="at-spacing"),
        pytest.param((0, 12_000, 17_001), SPACING_HALF_SLOT, [0, 12_000, 17_001], id="above-spacing"),
        pytest.param((0, 8_000, 13_000), SPACING_HALF_SLOT, [0, 8_000, 13_000], id="spill-forward"),
        pytest.param((0, 17_499, 20_000), SPACING_DISTINCT, [0, 17_499, 20_000], id="backfill-inside"),
        pytest.param((0, 17_500, 20_000), SPACING_DISTINCT, [0, 17_500, 20_000], id="three-quarter-limit"),
        pytest.param((0, 17_501, 20_000), SPACING_DISTINCT, [0, 20_000], id="backfill-outside"),
        pytest.param((0, 10_000, 12_499), SPACING_DISTINCT, [0, 10_000], id="spill-outside"),
        pytest.param((0, 10_000, 12_500), SPACING_DISTINCT, [0, 10_000, 12_500], id="spill-limit"),
        pytest.param((0, 10_000, 12_501), SPACING_DISTINCT, [0, 10_000, 12_501], id="spill-inside"),
        pytest.param((0, 10_000, 15_000, 20_000), SPACING_HALF_SLOT, [0, 10_000, 20_000], id="occupied-neighbour"),
    ])
    def test_slot_competition_at_exact_boundaries(self, timestamps, spacing, expected):
        sampler = TemporalCsiSampler(100, 1000, spacing)
        assert self.replay(sampler, timestamps) == expected
        assert sampler.excess_packets == len(timestamps) - len(expected)

    def test_backfill_can_reoccupy_the_origin_after_a_window_clear(self):
        sampler = TemporalCsiSampler(100, 1000)
        sampler.admit(0)
        sampler.admit(10_000)
        sampler.clear_window_preserving_phase()
        # 20 ms wins slot 2, leaving 15 ms exactly half a slot back at the new origin.
        assert not sampler.admit(15_000)
        assert sampler.admit(20_000)
        assert sampler.current_slot == 1
        assert sampler.flush()
        assert (sampler.current_slot, sampler.occupancy_slots) == (2, 2)

    def test_backfill_cannot_repopulate_a_slot_before_the_cleared_origin(self):
        sampler = TemporalCsiSampler(100, 1000, SPACING_DISTINCT)
        sampler.admit(0)
        sampler.admit(15_000)
        sampler.clear_window_preserving_phase()
        # 16 ms would fit slot 1, but the new window starts at slot 2.
        assert self.replay(sampler, [16_000, 20_000]) == [20_000]
        assert (sampler.current_slot, sampler.occupancy_slots) == (2, 1)

    def test_distinct_spacing_backfills_a_delayed_pair_but_not_a_burst(self):
        # Mirrors test_temporal_csi_sampler_distinct_spacing_is_opt_in in C++.
        # 26 ms and 26.113 ms arrive together after a gap: 26.113 ms keeps
        # slot 3, and 26 ms can take the free slot 2 only when distinct
        # timestamps are enough.
        pair = (0, 10_000, 26_000, 26_113, 40_000)
        default = TemporalCsiSampler(100, 1000)
        assert default.spacing == SPACING_HALF_SLOT
        assert self.replay(default, pair) == [0, 10_000, 26_113, 40_000]
        assert (default.excess_packets, default.missing_slots) == (1, 1)

        distinct = TemporalCsiSampler(100, 1000, SPACING_DISTINCT)
        assert distinct.minimum_sample_spacing_us == 1
        assert self.replay(distinct, pair) == list(pair)
        assert (distinct.excess_packets, distinct.missing_slots) == (0, 0)

        # The neighbour tolerance still bounds every sample, so a burst fills
        # one slot under either rule.
        burst = (0, 10_000, 20_000, 20_100, 20_200, 20_300, 30_000)
        for spacing in (SPACING_HALF_SLOT, SPACING_DISTINCT):
            sampler = TemporalCsiSampler(100, 1000, spacing)
            assert self.replay(sampler, burst) == [0, 10_000, 20_000, 30_000]
            assert sampler.excess_packets == 3

    def test_spacing_rule_is_validated_and_switchable(self):
        assert minimum_sample_spacing_us(100, SPACING_DISTINCT) == 1
        with pytest.raises(ValueError):
            TemporalCsiSampler(100, 1000, spacing=7)

        sampler = TemporalCsiSampler(100, 1000)
        sampler.admit(0)
        sampler.set_spacing(SPACING_DISTINCT)
        assert sampler.spacing == SPACING_DISTINCT
        assert sampler.minimum_sample_spacing_us == 1
        assert sampler.has_pending_candidate

    def test_stricter_spacing_applies_to_replacements_of_a_pending_packet(self):
        sampler = TemporalCsiSampler(100, 1000, SPACING_DISTINCT)
        for timestamp in (0, 14_000, 16_000):
            sampler.admit(timestamp)
        sampler.set_spacing(SPACING_HALF_SLOT)
        # Both packets improve on 16 ms, but only 19 ms clears the new
        # half-slot minimum from the last committed packet at 14 ms.
        sampler.admit(17_000)
        assert not sampler.selected_current
        assert sampler.excess_packets == 1
        sampler.admit(19_000)
        assert sampler.selected_current
        assert sampler.flush()
        assert (sampler.accepted_packets, sampler.excess_packets) == (3, 2)

    @pytest.mark.parametrize("span", [999_999, 1_000_000, 1_000_001])
    def test_backward_timestamps_must_advance_a_full_window_to_resync(self, span):
        sampler = TemporalCsiSampler(100, 1000)
        late = 2**31 + 10
        sampler.admit(0)
        assert not sampler.admit(late)
        resync = span >= 1_000_000
        assert sampler.admit(late + span) == resync
        assert sampler.gap_reset_required == resync
        assert sampler.out_of_order_packets == (1 if resync else 2)
        assert sampler.flush()
        assert sampler.reset_required == resync

    def test_recovers_after_a_wrap_length_silence(self):
        # Mirrors test_temporal_csi_sampler_recovers_after_a_wrap_length_silence in C++.
        sampler = TemporalCsiSampler(100, 1000)
        for frame in range(100):
            sampler.admit(frame * 10_000)
        accepted_before = sampler.accepted_packets
        # A 40-minute silence is longer than half the 32-bit clock.
        restart = 99 * 10_000 + 2_400_000_000
        gap_reset = False
        for frame in range(300):
            sampler.admit((restart + frame * 10_000) % 2**32)
            gap_reset = gap_reset or sampler.gap_reset_required
            # Repeated frames neither count as late nor delay the resync.
            if frame % 40 == 39:
                sampler.admit((restart + frame * 10_000) % 2**32)
        assert sampler.flush()
        assert sampler.out_of_order_packets == 100
        assert gap_reset
        assert sampler.accepted_packets == accepted_before + 1 + 200
        assert sampler.is_ready

        # A single late frame inside a steady stream is still rejected without a new epoch.
        steady = TemporalCsiSampler(100, 1000)
        for timestamp in (0, 10_000, 20_000, 15_000, 30_000):
            steady.admit(timestamp)
            assert not steady.gap_reset_required
        assert steady.flush()
        assert steady.out_of_order_packets == 1
        assert steady.accepted_packets == 4

    def test_preserves_missing_slots_and_uses_temporal_occupancy(self):
        sampler = TemporalCsiSampler(10, 1000)

        for slot in range(10):
            if slot in (3, 7, 8):
                continue
            sampler.admit(100_000 * slot)
        sampler.flush()

        assert sampler.current_slot == 9
        assert sampler.occupancy_slots == 7
        assert sampler.missing_slots == 3
        assert sampler.minimum_valid_slots == 7
        assert sampler.is_ready

    @pytest.mark.parametrize("occupied", [6, 7, 8])
    def test_coverage_controls_readiness_over_a_complete_window(self, occupied):
        sampler = TemporalCsiSampler(10, 1000)
        slots = [*range(occupied - 1), 9]
        self.replay(sampler, [slot * 100_000 for slot in slots])
        assert sampler.occupancy_slots == occupied
        assert sampler.is_ready == (occupied >= 7)

    def test_coverage_alone_cannot_shorten_the_window(self):
        sampler = TemporalCsiSampler(10, 1000)
        for slot in range(11):
            sampler.admit(slot * 100_000)
            assert sampler.flush()
            assert sampler.is_ready == (slot >= 9)

    def test_skipped_slots_expire_across_ring_wrap_and_a_full_window_advance(self):
        sampler = TemporalCsiSampler(4, 1000)
        occupied = {0: 1, 1: 2, 2: 3, 3: 4, 4: 4, 6: 3, 9: 2, 10: 2, 11: 3}
        for slot, count in occupied.items():
            sampler.admit(slot * 250_000)
            assert sampler.flush()
            assert sampler.current_slot == slot
            assert sampler.occupancy_slots == count
            assert sampler.occupancy_ratio == count / 4

        # Just under one second later, the nearest slot advances a full ring.
        sampler.admit(3_749_999)
        assert not sampler.gap_reset_required
        assert sampler.flush()
        assert (sampler.slots_advanced, sampler.missing_slots_before) == (4, 3)
        assert sampler.occupancy_slots == 1

    def test_full_window_advance_avoids_per_slot_expiration_work(self):
        class CountedRing(bytearray):
            reads = 0

            def __getitem__(self, index):
                self.reads += 1
                return super().__getitem__(index)

        # Both intervals are below the gap deadline. Rounding advances the
        # grid by 99 slots, then 100, so only the second can discard all data.
        sampler = TemporalCsiSampler(100, 1000)
        sampler.admit(0)
        assert sampler.admit(994_999)
        ring = CountedRing(sampler._slot_occupied)
        sampler._slot_occupied = ring
        assert sampler.admit(1_989_999)
        assert (sampler.slots_advanced, sampler.occupancy_slots) == (99, 2)
        assert ring.reads > 0

        ring.reads = 0
        assert sampler.flush()
        assert (sampler.slots_advanced, sampler.occupancy_slots) == (100, 1)
        assert ring.reads == 0

    @pytest.mark.parametrize("clear, expected", [
        (TemporalCsiSampler.clear_history, (2, 1, 1, 1, 1)),
        (TemporalCsiSampler.reset, (0, 0, 0, 0, 0)),
    ])
    def test_epoch_clear_discards_pending_data_and_only_reset_zeroes_counters(self, clear, expected):
        sampler = TemporalCsiSampler(100, 1000)
        for timestamp in (0, 1, 0, 20_000, 30_000):
            sampler.admit(timestamp)
        sampler.admit(40_000, now_us=1_040_000)
        assert sampler.has_pending_candidate
        clear(sampler)
        assert not sampler.flush()
        assert sampler.occupancy_slots == 0
        assert (
            sampler.accepted_packets, sampler.excess_packets, sampler.out_of_order_packets,
            sampler.stale_packets, sampler.missing_slots,
        ) == expected
        assert self.replay(sampler, [0]) == [0]
        assert sampler.current_slot == 0

    def test_rejects_duplicate_backward_and_stale_timestamps(self):
        sampler = TemporalCsiSampler(100, 1000)

        assert not sampler.admit(2_000_000)
        assert not sampler.admit(2_000_000)
        assert not sampler.selected_current
        assert not sampler.admit(None)
        assert not sampler.selected_current
        assert not sampler.admit(1_999_999)
        assert not sampler.admit(2_010_000, now_us=3_010_000)

        assert sampler.out_of_order_packets == 1
        assert sampler.stale_packets == 1
        assert sampler.flush()
        assert sampler.accepted_packets == 1
        assert not sampler.flush()

    def test_flushing_a_batch_cannot_reopen_a_committed_slot(self):
        sampler = TemporalCsiSampler(100, 1000, SPACING_DISTINCT)
        assert self.replay(sampler, [0]) == [0]
        # A flush commits the pending packet without starting a new clock epoch.
        assert self.replay(sampler, [1_000, 10_000]) == [10_000]
        assert sampler.accepted_packets == sampler.occupancy_slots == 2
        assert sampler.excess_packets == 1

    @pytest.mark.parametrize("age, stale", [
        (999_999, False), (1_000_000, True), (1_000_001, True),
        (2**31 - 1, True), (2**31, False), (2**31 + 1, False),
    ])
    def test_age_and_gap_require_forward_time_across_wrap(self, age, stale):
        sampler = TemporalCsiSampler(100, 1000)
        timestamp = 2**32 - 100
        sampler.admit(timestamp, now_us=(timestamp + age) % 2**32)
        assert sampler.stale_packets == int(stale)
        assert sampler.flush() == (not stale)

        sampler.reset()
        sampler.admit(timestamp)
        assert sampler.admit((timestamp + age) % 2**32) == (age < 2**31)
        assert sampler.gap_reset_required == stale
        assert sampler.out_of_order_packets == int(age >= 2**31)
        assert sampler.flush()
        assert sampler.reset_required == stale

    def test_accepts_uint32_wrap_without_resetting(self):
        sampler = TemporalCsiSampler(100, 1000)

        assert not sampler.admit((1 << 32) - 5_000)
        assert sampler.admit(5_000)
        assert sampler.flush()

        assert sampler.current_slot == 1
        assert not sampler.reset_required
        assert not sampler.gap_reset_required

    def test_window_sized_gap_requests_history_reset(self):
        sampler = TemporalCsiSampler(100, 1000)

        assert not sampler.admit(100)
        assert sampler.admit(1_000_100)

        assert not sampler.reset_required
        assert sampler.gap_reset_required
        assert sampler.flush()
        assert sampler.reset_required
        assert not sampler.gap_reset_required
        assert sampler.current_slot == 0
        assert sampler.occupancy_slots == 1

    def test_one_slot_window_is_ready_on_its_first_commit(self):
        sampler = TemporalCsiSampler(1, 1000)
        sampler.admit(0)
        assert not sampler.is_ready
        assert sampler.flush()
        assert sampler.is_ready

    def test_clears_window_without_rephasing_temporal_grid(self):
        sampler = TemporalCsiSampler(100, 1000)

        assert not sampler.admit(1_000_000)
        assert sampler.admit(1_010_000)
        assert sampler.current_slot == 0

        sampler.clear_window_preserving_phase()
        assert sampler.occupancy_slots == 0
        assert not sampler.has_pending_candidate

        assert not sampler.admit(1_020_000)
        assert sampler.admit(1_030_000)
        assert sampler.current_slot == 2
        assert sampler.missing_slots_before == 1
        assert sampler.occupancy_slots == 1

        for slot in range(4, 73):
            assert sampler.admit(1_000_000 + slot * 10_000)
        assert sampler.occupancy_slots == 70
        assert not sampler.is_ready

        for slot in range(73, 101):
            assert sampler.admit(1_000_000 + slot * 10_000)
            assert not sampler.is_ready
        assert sampler.admit(2_010_000)  # Commits slot 100, a full window from origin 1.
        assert sampler.is_ready

    def test_matches_the_cpp_cross_runtime_trace(self):
        sampler = TemporalCsiSampler(20, 500)
        timestamps = (
            1_000_000,
            1_000_100,
            1_050_000,
            1_150_000,
            1_150_000,
            1_149_999,
            1_300_000,
            1_800_000,
            1_800_100,
            1_850_000,
        )

        assert [sampler.admit(value) for value in timestamps] == [
            False, False, True, True, False, False, True, True, False, True
        ]
        assert sampler.flush()
        assert (
            sampler.accepted_packets,
            sampler.excess_packets,
            sampler.out_of_order_packets,
            sampler.missing_slots,
            sampler.current_slot,
            sampler.occupancy_slots,
            sampler.is_ready,
        ) == (6, 2, 1, 3, 1, 2, False)


class TestMicroTemporalCsiSampler:
    """Exercise the device adapter independently of the host replay sampler."""

    @pytest.fixture
    def native_factory(self, monkeypatch):
        core = Mock()
        monkeypatch.setattr(micro_sampler, "_native_core", core)
        # Field order follows the native_features.cpp sampler bindings.
        core.TemporalCsiSampler.return_value.get_u32.side_effect = (
            80, 1500, 120, 84, 6250, 96,
        ).__getitem__
        return core.TemporalCsiSampler

    def test_fractional_window_and_spacing_match_host(self):
        slots = micro_sampler.temporal_window_slots(97, 1500)
        assert slots == temporal_window_slots(97, 1500)
        assert micro_sampler.minimum_valid_slots(slots) == minimum_valid_slots(slots)
        assert micro_sampler.minimum_sample_spacing_us(97) == minimum_sample_spacing_us(97)
        assert micro_sampler.minimum_sample_spacing_us(97, micro_sampler.SPACING_DISTINCT) == 1

    @pytest.mark.parametrize("rate, duration", [(0, 1000), (100, -1)])
    def test_rejects_nonpositive_window_inputs(self, rate, duration):
        with pytest.raises(ValueError):
            micro_sampler.temporal_window_slots(rate, duration)

    @pytest.mark.parametrize("core", [None, object()])
    def test_requires_native_sampler(self, monkeypatch, core):
        monkeypatch.setattr(micro_sampler, "_native_core", core)
        with pytest.raises(RuntimeError):
            micro_sampler.TemporalCsiSampler(80, 1500)

    def test_rejects_invalid_spacing_before_allocating(self, native_factory):
        with pytest.raises(ValueError):
            micro_sampler.minimum_sample_spacing_us(0)
        with pytest.raises(ValueError):
            micro_sampler.minimum_sample_spacing_us(80, spacing=7)
        with pytest.raises(ValueError):
            micro_sampler.TemporalCsiSampler(80, 1500, spacing=7)
        native_factory.assert_not_called()

    def test_default_spacing_supports_legacy_two_argument_constructor(self, native_factory):
        sampler = micro_sampler.TemporalCsiSampler(80, 1500)
        native_factory.assert_called_once_with(80, 1500)
        assert sampler.spacing == SPACING_HALF_SLOT
        assert (sampler.target_pps, sampler.window_size_ms, sampler.window_size_us) == (80, 1500, 1_500_000)
        assert (sampler.window_slots, sampler.minimum_valid_slots) == (120, 84)
        assert sampler.minimum_sample_spacing_us == 6250

    def test_distinct_spacing_and_optional_clock_reach_native_sampler(self, native_factory):
        native = native_factory.return_value
        native.get_u32.side_effect = (80, 1500, 120, 84, 1, 0).__getitem__
        native.admit.side_effect = [False, True]
        native.flush.return_value = True
        sampler = micro_sampler.TemporalCsiSampler(80, 1500, spacing=micro_sampler.SPACING_DISTINCT)
        native_factory.assert_called_once_with(80, 1500, spacing=SPACING_DISTINCT)
        assert sampler.minimum_sample_spacing_us == 1
        assert sampler.admit(0) is False
        assert sampler.admit(12_500, now_us=12_750) is True
        assert native.admit.call_args_list == [call(0, None), call(12_500, 12_750)]
        assert sampler.flush() is True
        native.flush.assert_called_once_with()

    def test_exposes_native_occupancy_and_full_width_counters(self, native_factory):
        native = native_factory.return_value
        native.occupancy_ratio.return_value = 0.8
        # The native counter table leaves slots 5 and 8 unused.
        native.get_u64.side_effect = (2**32 + 7, 4, 3, 157, 21, None, 12, 6, None, 43).__getitem__
        sampler = micro_sampler.TemporalCsiSampler(80, 1500)
        assert (sampler.occupancy_slots, sampler.occupancy_ratio) == (96, 0.8)
        assert (sampler.current_slot, sampler.slots_advanced, sampler.missing_slots_before) == (2**32 + 7, 4, 3)
        assert (sampler.accepted_packets, sampler.excess_packets, sampler.missing_slots) == (157, 21, 43)
        assert (sampler.out_of_order_packets, sampler.stale_packets) == (12, 6)

    def test_reads_live_admission_and_reset_flags(self, native_factory):
        flags = [False] * 6
        native_factory.return_value.get_flag.side_effect = flags.__getitem__
        sampler = micro_sampler.TemporalCsiSampler(80, 1500)
        for field in range(len(flags)):
            flags[field] = True
            assert [
                sampler.is_ready, sampler.accepted, sampler.selected_current,
                sampler.has_pending_candidate, sampler.reset_required, sampler.gap_reset_required,
            ] == flags
            flags[field] = False

    def test_reset_operations_are_distinct_and_close_is_idempotent(self, native_factory):
        native = native_factory.return_value
        sampler = micro_sampler.TemporalCsiSampler(80, 1500)
        native.reset_mock()
        sampler.clear_window_preserving_phase()
        sampler.clear_history()
        sampler.reset()
        sampler.close()
        sampler.close()
        assert native.method_calls == [
            call.clear_window_preserving_phase(), call.clear_history(), call.reset(), call.deinit(),
        ]


class TestTemporalReplayCadence:
    def test_replay_matches_live_evaluation_packets_with_jitter_and_wrap(self):
        origin = (1 << 32) - 50_000
        packets = [
            {"wifi_rx_ts_us": (origin + index * 10_000 - (1_000 if index % 2 else 0)) % (1 << 32)}
            for index in range(1001)
        ]
        live = RuntimeMotionPolicy(evaluation_interval_ms=250)
        replay = RuntimeMotionPolicy(evaluation_interval_ms=250)
        evaluation_indices = []
        for admission in iter_temporal_admissions(packets, target_pps=100, window_size_ms=1000):
            live.note_arrival(admission.timestamp_us)
            replay.note_packet(elapsed_us=admission.coverage_us)
            assert replay.should_evaluate() == live.should_evaluate()
            if replay.should_evaluate():
                evaluation_indices.append(admission.packet_index)
                live.after_evaluation()
                replay.after_evaluation()
        assert evaluation_indices == list(range(26, 1001, 26))

    def test_gap_starts_a_new_cadence_without_adding_outage_time(self):
        packets = [{"wifi_rx_ts_us": value} for value in (0, 9_000, 1_020_000, 1_031_000)]
        admissions = list(iter_temporal_admissions(packets, target_pps=100, window_size_ms=1000))
        assert [item.coverage_us for item in admissions] == [0, 9_000, 0, 11_000]
        assert [item.reset_required for item in admissions] == [False, False, True, False]

    def test_admitted_gap_discards_elapsed_time_even_without_a_sampler_reset(self):
        # The extra same-slot callback keeps the raw gap below one window,
        # although the two selected payloads are over one window apart.
        timestamps = (0, 200_000, 204_000, 1_203_000, 1_213_000)
        packets = [{"wifi_rx_ts_us": timestamp} for timestamp in timestamps]
        live = RuntimeMotionPolicy(evaluation_interval_ms=250)
        replay = RuntimeMotionPolicy(evaluation_interval_ms=250)
        for admission in iter_temporal_admissions(packets, target_pps=100, window_size_ms=1000):
            assert not admission.reset_required
            live.note_arrival(admission.timestamp_us)
            replay.note_packet(elapsed_us=admission.coverage_us)
            assert replay.elapsed_us_since_evaluation == live.elapsed_us_since_evaluation
            assert not replay.should_evaluate()
        assert replay.elapsed_us_since_evaluation == 10_000

    def test_window_clear_preserves_elapsed_rx_time_but_history_clear_does_not(self):
        controller = TemporalReplayController(100, 1000)
        assert controller.admit({"wifi_rx_ts_us": 0}) is None
        assert controller.admit({"wifi_rx_ts_us": 9_000}).coverage_us == 0
        controller.clear_window_preserving_phase()
        assert controller.admit({"wifi_rx_ts_us": 21_000}) is None
        assert controller.finish().coverage_us == 21_000
        controller.clear_history()
        assert controller.admit({"wifi_rx_ts_us": 31_000}) is None
        assert controller.finish().coverage_us == 0
        controller.reset()
        assert controller.admit({"wifi_rx_ts_us": 41_000}) is None
        assert controller.finish().coverage_us == 0


class TestRuntimeMotionPolicy:
    @pytest.mark.parametrize("offset", [-1, 0, 1])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_motion_hits_use_sdk_bounds(self, offset, reverse):
        on, off = MOTION_HITS_MIN + offset, MOTION_HITS_MAX - offset
        expected_on, expected_off = (MOTION_HITS_MIN, MOTION_HITS_MAX) if offset < 0 else (on, off)
        if reverse:
            on, off = off, on
            expected_on, expected_off = expected_off, expected_on
        policy = RuntimeMotionPolicy(motion_on_hits=on, motion_off_hits=off)
        assert (policy.motion_on_hits, policy.motion_off_hits) == (expected_on, expected_off)
        for state, previous, hits in [
            (MotionState.MOTION, MotionState.IDLE, expected_on),
            (MotionState.IDLE, MotionState.MOTION, expected_off),
        ]:
            for _ in range(hits - 1):
                assert policy.apply_state(state) == (previous, False)
            assert policy.apply_state(state) == (state, True)
            assert policy.apply_state(state) == (state, False)

    @pytest.mark.parametrize("interval_ms", [10, 10_000])
    def test_evaluation_at_sdk_interval_limits(self, interval_ms):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=interval_ms)
        due = interval_ms * 1000
        for timestamp in range(0, due, 500_000):
            policy.note_arrival(timestamp)
            assert not policy.should_evaluate()
        for timestamp in (due - 1, due, due + 1):
            policy.note_arrival(timestamp)
            assert policy.should_evaluate() == (timestamp >= due)

    @pytest.mark.parametrize("window_ms", [1000, 2000])
    @pytest.mark.parametrize("offset_us", [-1, 0, 1])
    def test_window_sized_gaps_discard_evaluation_time(self, window_ms, offset_us):
        policy = RuntimeMotionPolicy(segmentation_window_size_ms=window_ms)
        policy.note_arrival(0)
        policy.note_arrival(window_ms * 1000 + offset_us)
        assert policy.should_evaluate() == (offset_us < 0)

    def test_detector_window_covers_the_configured_duration(self):
        timing = derive_detector_timing(10_723, 1_000)

        assert timing["window_packets"] == 94
        assert timing["window_packets"] * timing["interval_us"] >= 1_000_000
        assert (timing["window_packets"] - 1) * timing["interval_us"] < 1_000_000

    @pytest.mark.parametrize("requested, expected", [
        (config.SEG_WINDOW_MIN - 1, config.SEG_WINDOW_MIN),
        (config.SEG_WINDOW_MIN, config.SEG_WINDOW_MIN),
        (config.SEG_WINDOW_MIN + 1, config.SEG_WINDOW_MIN + 1),
        (config.SEG_WINDOW_MAX - 1, config.SEG_WINDOW_MAX - 1),
        (config.SEG_WINDOW_MAX, config.SEG_WINDOW_MAX),
        (config.SEG_WINDOW_MAX + 1, config.SEG_WINDOW_MAX),
    ])
    def test_detector_window_clamps_to_storage_limits(self, requested, expected):
        # A one-millisecond cadence makes one requested millisecond one slot.
        assert derive_detector_timing(1_000, requested)["window_packets"] == expected

    def test_packets_without_elapsed_time_do_not_trigger_evaluation(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=250, motion_on_hits=3, motion_off_hits=3)

        for _ in range(100):
            policy.note_packet()
            assert not policy.should_evaluate()

    def test_note_evaluation_tick_resets_cadence(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=30, motion_on_hits=1, motion_off_hits=1)

        assert not policy.note_evaluation_tick(elapsed_us=10_000)
        assert not policy.note_evaluation_tick(elapsed_us=10_000)
        assert policy.note_evaluation_tick(elapsed_us=10_000)
        assert policy.packets_since_evaluation == 0
        assert not policy.note_evaluation_tick(elapsed_us=10_000)
        assert not policy.note_evaluation_tick(elapsed_us=10_000)
        assert policy.note_evaluation_tick(elapsed_us=10_000)

    def test_elapsed_time_gate_triggers_evaluation(self):
        policy = RuntimeMotionPolicy(
            evaluation_interval_ms=250,
            motion_on_hits=1,
            motion_off_hits=1,
        )

        for _ in range(24):
            policy.note_packet(elapsed_us=10_000)
            assert not policy.should_evaluate()

        policy.note_packet(elapsed_us=10_000)
        assert policy.should_evaluate()

    @staticmethod
    def _feed_steady_stream(tracker, packets=24, seq_step=1, interval_us=10_000,
                            seq_key="seq_num"):
        """Establish a cadence, and assert the tracker accepts it as normal.

        Loss is judged against the stream's own step, so the tracker has to
        watch a stream before it can tell a slower cadence from a hole. Every
        packet here is on time by construction, so none may be contaminated.
        """
        seq = 10
        ticks = 1_000_000
        for _ in range(packets):
            observed = tracker.observe_packet({seq_key: seq, "device_ticks_us": ticks})
            assert not observed["contaminated"]
            seq += seq_step
            ticks += interval_us
        # The counters the next on-time packet would carry.
        return seq, ticks

    def test_packet_timing_tracker_flags_large_gaps(self):
        tracker = PacketTimingTracker(
            10_000,
            gap_reset_ratio=4.0,
            sequence_gap_reset=3,
        )
        seq, ticks = self._feed_steady_stream(tracker)

        gap = tracker.observe_packet(
            {"seq_num": seq + 4, "device_ticks_us": ticks + 300_000}
        )

        assert gap["missing_seq"] == 4
        assert gap["contaminated"]
        assert gap["coverage_us"] == 0

    def test_packet_timing_tracker_flags_time_holes_without_sequence_loss(self):
        """A stall contaminates even when the counter says nothing was lost."""
        tracker = PacketTimingTracker(
            10_000,
            gap_reset_ratio=4.0,
            sequence_gap_reset=3,
        )
        seq, ticks = self._feed_steady_stream(tracker)

        stall = tracker.observe_packet(
            {"seq_num": seq, "device_ticks_us": ticks + 400_000}
        )

        assert stall["missing_seq"] == 0
        assert stall["contaminated"]

    def test_packet_timing_tracker_accepts_a_steady_slower_cadence(self):
        """A stream that natively runs slower is not loss and must not reset.

        Its counter advances by more than one per delivered packet, which the
        tracker has to read as this stream's step. Judging it against a step of
        one contaminates every packet and startup calibration never completes.
        """
        tracker = PacketTimingTracker(
            10_000,
            gap_reset_ratio=4.0,
            sequence_gap_reset=3,
        )
        seq, ticks = self._feed_steady_stream(
            tracker, packets=40, seq_step=4, interval_us=40_000
        )

        assert tracker.rate.sequence_step == 4
        assert tracker.rate.interval_us == 40_000

        following = tracker.observe_packet(
            {"seq_num": seq, "device_ticks_us": ticks}
        )
        assert not following["contaminated"]
        assert following["missing_seq"] == 0

        # One genuinely missing packet in the same stream is still loss, so the
        # cadence-relative rule has not simply been switched off.
        dropped = tracker.observe_packet(
            {"seq_num": seq + 8, "device_ticks_us": ticks + 80_000}
        )
        assert dropped["missing_seq"] == 4

    def test_packet_timing_tracker_accepts_stream_seq_num_alias(self):
        tracker = PacketTimingTracker(
            10_000,
            gap_reset_ratio=4.0,
            sequence_gap_reset=3,
        )
        seq, ticks = self._feed_steady_stream(tracker, seq_key="stream_seq_num")

        gap = tracker.observe_packet(
            {"stream_seq_num": seq + 4, "device_ticks_us": ticks + 300_000}
        )

        assert gap["missing_seq"] == 4
        assert gap["contaminated"]

    @staticmethod
    def _count_evaluations(interval_us, packets):
        """Replay one cadence through the arrival-time path and count ticks."""
        policy = RuntimeMotionPolicy(
            evaluation_interval_ms=config.EVALUATION_INTERVAL_MS,
        )
        timestamp = 1_000_000
        evaluations = 0
        for _ in range(packets):
            policy.note_arrival(timestamp)
            timestamp += interval_us
            if policy.should_evaluate():
                policy.after_evaluation()
                evaluations += 1
        return evaluations

    def test_note_arrival_evaluates_on_elapsed_packet_time(self):
        """Arrival time is an input, so the cadence is the same at any rate.

        The first packet establishes the timestamp origin, so a nominal 30 s
        packet sequence contains 29.99 s of elapsed coverage and 119 ticks.
        """
        assert self._count_evaluations(10_000, 3000) == 119
        # The packet-count contract would have produced 600 ticks here.
        assert self._count_evaluations(2_000, 15000) == 119

    def test_note_arrival_requires_advancing_timestamps(self):
        assert self._count_evaluations(0, 3000) == 0

    def test_packet_timing_tracker_does_not_infer_missing_timestamps(self):
        tracker = PacketTimingTracker(10_000)

        first = tracker.observe_packet({"seq_num": 1})
        second = tracker.observe_packet({"seq_num": 2})

        assert first["source"] == "missing"
        assert second["source"] == "missing"
        assert first["coverage_us"] == 0
        assert second["coverage_us"] == 0

    def test_motion_on_hits_filter(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=250, motion_on_hits=3, motion_off_hits=3)

        state, changed = policy.apply_state(MotionState.MOTION)
        assert state == MotionState.IDLE
        assert not changed

        state, changed = policy.apply_state(MotionState.MOTION)
        assert state == MotionState.IDLE
        assert not changed

        state, changed = policy.apply_state(MotionState.MOTION)
        assert state == MotionState.MOTION
        assert changed

    def test_motion_off_hits_filter(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=250, motion_on_hits=1, motion_off_hits=3)

        state, changed = policy.apply_state(MotionState.MOTION)
        assert state == MotionState.MOTION
        assert changed

        state, changed = policy.apply_state(MotionState.IDLE)
        assert state == MotionState.MOTION
        assert not changed

        state, changed = policy.apply_state(MotionState.IDLE)
        assert state == MotionState.MOTION
        assert not changed

        state, changed = policy.apply_state(MotionState.IDLE)
        assert state == MotionState.IDLE
        assert changed

    def test_not_ready_evaluations_hold_the_debounced_state(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=250, motion_on_hits=1, motion_off_hits=3)
        policy.apply_state(MotionState.MOTION)
        policy.apply_state(MotionState.IDLE)

        for _ in range(5):
            state, changed = policy.apply_state(MotionState.IDLE, ready=False)
            assert state == MotionState.MOTION
            assert not changed

        # The IDLE hit counted before the dip still counts after it.
        policy.apply_state(MotionState.IDLE)
        state, changed = policy.apply_state(MotionState.IDLE)
        assert state == MotionState.IDLE
        assert changed

    def test_reset_clears_pending_state(self):
        policy = RuntimeMotionPolicy(evaluation_interval_ms=250, motion_on_hits=3, motion_off_hits=3)

        policy.note_packet()
        policy.apply_state(MotionState.MOTION)
        policy.reset()

        assert policy.packets_since_evaluation == 0
        assert policy.effective_state == MotionState.IDLE
        assert policy.pending_state == MotionState.IDLE
        assert policy.pending_hits == 0

    def test_reset_starts_arrival_coverage_from_a_fresh_origin(self):
        policy = RuntimeMotionPolicy(
            evaluation_interval_ms=250,
            motion_on_hits=3,
            motion_off_hits=3,
        )
        policy.note_arrival(0)
        policy.note_arrival(200_000)

        policy.reset()
        policy.note_arrival(249_000)

        assert policy.packets_since_evaluation == 1
        assert policy.elapsed_us_since_evaluation == 0
