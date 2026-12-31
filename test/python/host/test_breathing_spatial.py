# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""C5 VHT20 secondary-rate display invariants on synthetic Clocked inputs."""

import numpy as np
import pytest

from tools.analyze_breathing_tracks import HZ, STEP, WINDOW, Peak
from tools.analyze_raw_breathing import replay
from tools.lib.breathing_spatial import SecondaryRecovery


def modes(count=WINDOW, second=18):
    phase = np.arange(count) * (2 * np.pi / (60 * HZ))
    return np.column_stack(
        (np.sin(12 * phase), np.sin(second * phase), np.zeros(count))
    ).astype(np.float32)


def view(other=18, *, octave=False):
    peaks = [(12, 10), (other, 10)]
    if octave:
        peaks.append((24, 10))
    return peaks, [(Peak(12, 10, 0.5, 0.4), Peak(other, 10, 0.3, 0.2))]


def test_vht20_recovers_only_a_fresh_pair_after_three_quiet_observations():
    n = WINDOW // STEP + 4
    frames = np.zeros((n, STEP, 2, 17))
    frames[:, :, 0, :12] = 1 / 12
    frames[:, :, 0, 12:15] = modes(n * STEP).reshape(n, STEP, 3)
    on = np.ones(n, dtype=bool)
    motion = np.zeros_like(on)
    motion[-1] = True
    rates = [(12.0, None)] * n

    def trace(enabled, ready):
        return list(
            replay(
                frames,
                on,
                motion | ~ready,
                clocked_rates=rates,
                motion_ready=ready,
                c5_vht20=enabled,
            )
        )

    original = trace(False, on)
    actual = trace(True, on)
    assert all(r["secondary_cpm"] is None for r in original)
    assert [r["secondary_cpm"] for r in actual] == [None] * (n - 3) + [18.0, 18.0, None]
    for before, after in zip(original, actual, strict=True):
        assert {**after, "secondary_cpm": None} == before
    availability = on.copy()
    availability[4] = False
    assert all(r["secondary_cpm"] is None for r in trace(True, availability))


@pytest.mark.parametrize(
    "kind", ["harmonic", "same_axis", "missing_half", "invalid_bin"]
)
def test_secondary_requires_independent_support_in_both_halves(kind):
    data = modes(second=24 if kind == "harmonic" else 18)
    if kind == "same_axis":
        data[:, 0] += data[:, 1]
        data[:, 1] = 0
    elif kind == "missing_half":
        data[: WINDOW // 2, 1] = 0
    elif kind == "invalid_bin":
        data[4, 0] = np.nan
    tracker = SecondaryRecovery()
    for _ in range(5):
        assert tracker.advance(12, None, [], data) == (None, None)


def test_compact_requires_independent_views_and_a_matching_previous_vote():
    tracker = SecondaryRecovery()
    empty = np.zeros_like(modes())
    for _ in range(4):
        assert tracker.advance(12, None, [view()], empty) == (None, None)
    two = [view(), view()]
    for _ in range(2):
        assert tracker.advance(12, None, two, empty) == (None, None)
    assert tracker.advance(12, None, two, empty) == (18, None)
    assert tracker.advance(12, None, two, empty) == (18, 18)
    assert tracker.advance(12, None, [], empty) == (None, None)


def test_original_anchor_expires_even_when_recovery_found_a_fresh_peak():
    tracker = SecondaryRecovery()
    empty = np.zeros_like(modes())
    assert tracker.advance(12, 18, [view()], empty) == (18, 18)
    for _ in range(120 * HZ // STEP - 1):
        assert tracker.advance(12, None, [([], [])], empty) == (None, None)
    assert tracker.advance(12, None, [view()], empty) == (18, None)
    assert tracker.advance(12, None, [view()], empty) == (None, None)


def test_octave_guard_applies_only_to_an_addition_after_an_original_pair():
    tracker = SecondaryRecovery()
    data = modes()
    views = [view(octave=True), view(octave=True)]
    assert tracker.advance(12, 18, views, data) == (18, 18)
    assert tracker.advance(12, None, views, data) == (None, None)
    assert tracker.advance(12, None, views, data) == (18, 18)
    assert tracker.advance(12, 23, views, data) == (23, 23)
    assert tracker.advance(12, None, views, None) == (None, None)
    assert tracker.advance(12, None, [view()], data) == (None, None)


def test_spatial_priority_does_not_confirm_a_conflicting_compact_vote():
    tracker = SecondaryRecovery()
    data = modes()
    views = [view(20.5), view(20.5)]
    for _ in range(2):
        assert tracker.advance(12, None, views, data) == (None, None)
    # A validated spatial estimate stands on its own. The disagreement
    # invalidates the combined vote for the next compact-only decision.
    assert tracker.advance(12, None, views, data) == (20.5, 18)
    assert tracker.advance(12, None, views, np.zeros_like(data)) == (20.5, None)
    assert tracker.advance(12, None, views, np.zeros_like(data)) == (20.5, 20.5)


def test_spatial_jump_is_rejected_when_compact_projections_disappear():
    tracker = SecondaryRecovery()
    data = modes()
    views = [view(21), view(21)]
    for _ in range(2):
        assert tracker.advance(12, None, views, np.zeros_like(data)) == (None, None)
    assert tracker.advance(12, None, views, data) == (21, None)
    assert tracker.advance(12, None, views, data) == (21, 21)
    # The DCT confirms 18 just as the last compact projection disappears.
    # Reject the jump once. The empty display breaks continuity.
    assert tracker.advance(12, None, [], data) == (None, None)
    assert tracker.advance(12, None, [], data) == (None, 18)
