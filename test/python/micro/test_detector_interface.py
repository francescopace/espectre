# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Detector Interface Tests

Tests for the detector registry and shared host detector behavior.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

import math

import pytest
from hypothesis import given, settings, strategies as st

from config import DEFAULT_SUBCARRIERS, EXPECTED_CSI_LEN
from detector_interface import (
    MotionState,
    get_detector_algorithm,
    load_detector_class,
    normalize_detector_algorithm,
    supported_detector_algorithms,
)
from tools.lib.csi_features import L1_DELTA_LAG
from tools.lib.high_accuracy_detector import HighAccuracyDetector
from tools.lib.lightweight_detector import LightweightDetector


def test_normalize_detector_algorithm_supports_runtime_and_label_names():
    assert normalize_detector_algorithm("lightweight") == "lightweight"
    assert normalize_detector_algorithm("Lightweight") == "lightweight"
    assert normalize_detector_algorithm("Lightweight Detection") == "lightweight"
    assert normalize_detector_algorithm("High Accuracy") == "high_accuracy"
    assert normalize_detector_algorithm("bogus") == "bogus"
    assert supported_detector_algorithms() == ("lightweight",)
    with pytest.raises(ValueError, match="Unsupported detector algorithm"):
        load_detector_class("high_accuracy")


def test_get_detector_algorithm_prefers_canonical_algorithm_attr():
    class FakeDetector:
        ALGORITHM = "lightweight"

        def get_name(self):
            return "Display Name"

    assert get_detector_algorithm(FakeDetector()) == "lightweight"


_DETECTORS = (LightweightDetector, HighAccuracyDetector)
_WINDOWS = st.binary(min_size=L1_DELTA_LAG + 2, max_size=32)
_DETECTOR_SETTINGS = settings(max_examples=20, derandomize=True, deadline=None)


def _feed(detector, samples):
    """Vary one tone per packet over a nonzero HT20 background."""
    for slot, sample in enumerate(samples):
        packet = bytearray([1] * EXPECTED_CSI_LEN)
        tone = DEFAULT_SUBCARRIERS[slot % len(DEFAULT_SUBCARRIERS)]
        packet[2 * tone] = sample
        detector.process_packet(packet, timestamp_us=(slot + 1) * 10_000)


@pytest.mark.parametrize("detector_class", _DETECTORS)
@_DETECTOR_SETTINGS
@given(samples=_WINDOWS)
def test_detector_probability_boundary_is_strict(detector_class, samples):
    detector = detector_class(window_size=len(samples))
    _feed(detector, samples)
    assert detector.is_ready()
    score = detector.update_state()["probability"]
    assert 0.0 <= score <= 1.0

    # A threshold change must leave the score of the same CSI window intact.
    for threshold in (
        0.0, math.nextafter(0.0, 1.0),
        math.nextafter(score, 0.0), score, math.nextafter(score, 1.0),
        math.nextafter(1.0, 0.0), 1.0,
    ):
        assert detector.set_threshold(threshold)
        result = detector.update_state()
        expected = MotionState.MOTION if score > threshold else MotionState.IDLE
        assert result["state"] == detector.get_state() == expected
        assert result["threshold"] == detector.get_threshold() == threshold
        assert result["probability"] == result["motion_metric"] == detector.get_motion_metric() == score
    for invalid in (math.nextafter(0.0, -1.0), math.nextafter(1.0, 2.0)):
        assert not detector.set_threshold(invalid)
        assert detector.get_threshold() == 1.0


@pytest.mark.parametrize("detector_class", _DETECTORS)
@_DETECTOR_SETTINGS
@given(samples=_WINDOWS, gaps=st.integers(min_value=1, max_value=8))
def test_detector_readiness_requires_a_full_window_and_occupancy(detector_class, samples, gaps):
    # The contiguous prefix always contains valid lagged pairs for High Accuracy.
    detector = detector_class(window_size=len(samples) + gaps)
    detector.set_minimum_valid_samples(len(samples))
    _feed(detector, samples)
    detector.advance_missing_slots(gaps - 1)
    assert not detector.is_ready()
    detector.advance_missing_slots(1)
    assert detector.is_ready()
    detector.set_minimum_valid_samples(len(samples) + 1)
    assert not detector.is_ready()
    detector.set_minimum_valid_samples(len(samples) - 1)
    assert detector.is_ready()
    detector.set_minimum_valid_samples(len(samples))
    detector.update_state()
    detector.advance_missing_slots(1)  # Evict the first valid sample.
    assert not detector.is_ready()
    assert detector.total_packets == len(samples)
    assert detector.update_state()["motion_metric"] == 0.0


@pytest.mark.parametrize("window", [L1_DELTA_LAG - 1, L1_DELTA_LAG, L1_DELTA_LAG + 1])
def test_high_accuracy_requires_a_delta_only_when_one_fits(window):
    detector = HighAccuracyDetector(window_size=window)
    detector.set_minimum_valid_samples(window - 1)
    detector.advance_missing_slots(1)
    _feed(detector, bytes(window - 1))
    # The first slot is missing, so no complete pair spans the lag.
    assert detector.is_ready() is (window <= L1_DELTA_LAG)
    detector.process_packet(bytes([1]) * EXPECTED_CSI_LEN, timestamp_us=window * 10_000)
    assert detector.is_ready()


@pytest.mark.parametrize("detector_class", _DETECTORS)
@_DETECTOR_SETTINGS
@given(samples=_WINDOWS, threshold=st.floats(min_value=0.0, max_value=1.0, width=32))
def test_detector_reset_matches_a_fresh_window(detector_class, samples, threshold):
    detector = detector_class(window_size=len(samples))
    assert detector.set_threshold(threshold)
    _feed(detector, samples)
    detector.update_state()
    detector.reset()
    assert not detector.is_ready()
    assert detector.total_packets == 0
    assert detector.get_state() == MotionState.IDLE
    assert detector.get_motion_metric() == 0.0
    assert detector.get_threshold() == threshold

    fresh = detector_class(window_size=len(samples), threshold=threshold)
    for instance in (detector, fresh):
        _feed(instance, samples[::-1])
        assert instance.is_ready()
    assert detector.update_state() == fresh.update_state()
