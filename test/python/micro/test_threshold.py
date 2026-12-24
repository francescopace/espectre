# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Threshold Tests

Tests for startup threshold calibration helpers.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from math import nextafter

import pytest
from hypothesis import example, given, settings, strategies as st

from threshold import (
    CALIBRATION_EXTENSION_DIVISOR,
    CALIBRATION_MAX_BUDGETS,
    GUARD_CONTINUE,
    GUARD_REJECT,
    GUARD_RESTART,
    STARTUP_GATE_ANCHOR_RATIO,
    STARTUP_GATE_CHUNKS,
    STARTUP_GATE_SPREAD_RATIO,
    STARTUP_MOTION_CHUNK_SIZE,
    STARTUP_MOTION_GAP_RATIO,
    STARTUP_MOTION_TRIGGER_RATIO,
    STARTUP_NO_MOTION_FALLBACK_MARGIN,
    STARTUP_QUIET_RETURN_RATIO,
    STARTUP_QUIET_STABILITY_RATIO,
    CalibrationMotionGuard,
    StartupThresholdCalibrator,
    calculate_adaptive_threshold,
    calculate_startup_threshold_from_max,
    get_detector_calibration_motion_ceiling,
    get_detector_startup_gate,
)


class FakeDetector:
    def __init__(self):
        self.metric = 0.0
        self.ready = True

    def is_ready(self):
        return self.ready

    def get_motion_metric(self):
        return self.metric


def feed(tracker, detector, values):
    for value in values:
        detector.metric = value
        tracker.observe_detector(detector)


def test_calculate_startup_threshold_from_max_uses_auto_factor() -> None:
    threshold, formula = calculate_startup_threshold_from_max(0.25)

    assert threshold == 0.25 * 1.3
    assert formula == "max x 1.3"


def test_calculate_adaptive_threshold_handles_empty_iterable() -> None:
    threshold, formula = calculate_adaptive_threshold([])

    assert threshold == 0.0
    assert formula == "max x 1.3"


def test_calculate_startup_threshold_from_max_supports_detector_specific_auto_factor() -> None:
    threshold, formula = calculate_startup_threshold_from_max(0.25, auto_factor=1.1)

    assert threshold == 0.25 * 1.1
    assert formula == "max x 1.1"


def test_startup_threshold_calibrator_tracks_generic_motion_metric() -> None:
    class FakeDetector:
        def __init__(self):
            self.metric = 0.0

        def is_ready(self):
            return True

        def get_motion_metric(self):
            return self.metric

    tracker = StartupThresholdCalibrator(target_packets=3, auto_factor=1.1)
    detector = FakeDetector()

    for value in (0.02, 0.05, 0.03):
        detector.metric = value
        tracker.observe_detector(detector)

    threshold, formula = tracker.calculate_threshold()
    assert tracker.max_motion_metric == 0.05
    assert threshold == pytest.approx(0.055)
    assert formula == "max x 1.1"


def test_weighted_observation_matches_repeated_packet_observations() -> None:
    weighted = StartupThresholdCalibrator(
        target_packets=200,
        auto_factor=1.1,
        gate_enabled=True,
    )
    repeated = StartupThresholdCalibrator(
        target_packets=200,
        auto_factor=1.1,
        gate_enabled=True,
    )
    weighted_detector = FakeDetector()
    repeated_detector = FakeDetector()

    for metric in (0.05, 0.05, 0.12, 0.12, 0.05, 0.05):
        weighted_detector.metric = metric
        weighted.observe_detector(weighted_detector, packet_weight=25)
        for _ in range(25):
            repeated_detector.metric = metric
            repeated.observe_detector(repeated_detector)

    assert weighted.packet_count == repeated.packet_count
    assert weighted.ready_packet_count == repeated.ready_packet_count
    assert weighted.get_phase_label() == repeated.get_phase_label()
    weighted_threshold, weighted_formula = weighted.calculate_threshold()
    repeated_threshold, repeated_formula = repeated.calculate_threshold()
    assert weighted_threshold == pytest.approx(repeated_threshold)
    assert weighted_formula == repeated_formula


def test_inconclusive_evidence_extends_the_budget_in_steps() -> None:
    """Mirror of the C++ calibrator extension test."""

    class Detector(FakeDetector):
        conclusive = False

        def startup_calibration_conclusive(self):
            return self.conclusive

    detector = Detector()
    detector.metric = 0.1
    tracker = StartupThresholdCalibrator(target_packets=100)
    targets = []
    for _ in range(300):
        assert not tracker.is_complete()
        tracker.observe_detector(detector)
        if tracker.target_packets not in targets:
            targets.append(tracker.target_packets)
    assert tracker.is_complete()
    assert targets == [100, 150, 200, 250, 300]
    assert tracker.packet_count == 300
    assert not tracker.extend_if_inconclusive(False)

    # Evidence that concludes stops at the base budget.
    detector.conclusive = True
    tracker = StartupThresholdCalibrator(target_packets=100)
    for _ in range(100):
        assert not tracker.is_complete()
        tracker.observe_detector(detector)
    assert tracker.is_complete()
    assert tracker.packet_count == 100


@settings(max_examples=64, derandomize=True, deadline=None)
@example(base=5, excess=4, conclusive_at=8)
@example(base=30000, excess=17, conclusive_at=65535)
@given(
    base=st.integers(1, 65535),
    excess=st.integers(0, 100),
    conclusive_at=st.integers(1, 65535),
)
def test_weighted_calibration_stops_at_first_conclusive_budget_or_limit(
    base: int, excess: int, conclusive_at: int
) -> None:
    tracker = StartupThresholdCalibrator(base)
    detector = FakeDetector()
    detector.startup_calibration_conclusive = lambda: tracker.packet_count >= conclusive_at

    # Overshoot must not carry into the next step or past the firmware's uint16 limit.
    limit = min(base * CALIBRATION_MAX_BUDGETS, 65535)
    step = max(1, base // CALIBRATION_EXTENSION_DIVISOR)
    for target in [*range(base, limit, step), limit]:
        assert tracker.target_packets == target
        assert not tracker.is_complete()
        assert not tracker.extend_if_inconclusive(False)
        tracker.observe_detector(detector, packet_weight=target - tracker.packet_count + excess)
        assert tracker.packet_count == tracker.ready_packet_count == target
        if target >= conclusive_at:
            break

    assert tracker.is_complete()
    detector.metric = 1.0
    assert tracker.observe_detector(detector) is None
    assert tracker.max_motion_metric == 0.0


def test_get_detector_calibration_motion_ceiling_reads_attribute_or_method() -> None:
    class Attribute:
        CALIBRATION_MOTION_CEILING = 0.99

    class Method:
        def calibration_motion_ceiling(self):
            return 0.98

    assert get_detector_calibration_motion_ceiling(Attribute()) == pytest.approx(0.99)
    assert get_detector_calibration_motion_ceiling(Method()) == pytest.approx(0.98)
    assert get_detector_calibration_motion_ceiling(object()) is None


def test_get_detector_startup_gate_reads_detector_attribute() -> None:
    class GatedDetector:
        STARTUP_GATE = True

    class PlainDetector:
        pass

    assert get_detector_startup_gate(GatedDetector()) is True
    assert get_detector_startup_gate(PlainDetector()) is False


def test_startup_gate_accepts_clean_startup_with_max_formula() -> None:
    tracker = StartupThresholdCalibrator(
        target_packets=60, auto_factor=1.1, gate_enabled=True
    )
    detector = FakeDetector()

    feed(tracker, detector, [0.05 if i % 2 == 0 else 0.048 for i in range(60)])

    assert tracker.is_complete()
    assert tracker.gate_accepted
    threshold, formula = tracker.calculate_threshold()
    assert threshold == pytest.approx(0.05 * 1.1)
    assert formula == "gated max x 1.1"


@pytest.mark.parametrize(("ratio", "raised"), [
    (STARTUP_GATE_SPREAD_RATIO, 1),
    (STARTUP_GATE_ANCHOR_RATIO, STARTUP_GATE_CHUNKS - 1),
])
def test_quiet_gate_includes_exact_spread_and_anchor_limits(ratio: float, raised: int) -> None:
    quiet = 0.25
    limit = quiet * ratio
    for level in (nextafter(limit, 0.0), limit, nextafter(limit, 1.0)):
        tracker = StartupThresholdCalibrator(STARTUP_GATE_CHUNKS, gate_enabled=True)
        # One raised chunk tests the maximum. All but one test the median.
        feed(tracker, FakeDetector(), [quiet] * (STARTUP_GATE_CHUNKS - raised) + [level] * raised)
        assert tracker.gate_accepted is (level <= limit)


def test_discarded_peak_counts_only_within_the_quiet_anchor_limit() -> None:
    quiet = 0.25
    limit = quiet * STARTUP_GATE_ANCHOR_RATIO
    for peak in (nextafter(limit, 0.0), limit, nextafter(limit, 1.0)):
        tracker = StartupThresholdCalibrator(STARTUP_GATE_CHUNKS + 1, auto_factor=1.0, gate_enabled=True)
        feed(tracker, FakeDetector(), [peak] + [quiet] * STARTUP_GATE_CHUNKS)
        assert tracker.gate_accepted
        assert tracker.calculate_threshold()[0] == (peak if peak <= limit else quiet)


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_motion_first_calibration_ratio_boundaries(side: int) -> None:
    def completes_early(*levels: float) -> bool:
        budget = len(levels) * STARTUP_MOTION_CHUNK_SIZE + 1
        tracker = StartupThresholdCalibrator(budget, gate_enabled=True)
        detector = FakeDetector()
        for level in levels:
            detector.metric = level
            tracker.observe_detector(detector, packet_weight=STARTUP_MOTION_CHUNK_SIZE)
        return tracker.is_complete()

    quiet, motion = 0.25, 0.75

    def probe(ratio: float) -> float:
        edge = quiet * ratio
        return edge if side == 0 else nextafter(edge, 0.0 if side < 0 else 1.0)

    anchor = probe(STARTUP_QUIET_STABILITY_RATIO)
    assert completes_early(quiet, anchor, motion, motion, quiet, quiet) is (side <= 0)
    trigger = probe(STARTUP_MOTION_TRIGGER_RATIO)
    assert completes_early(quiet, quiet, trigger, trigger, quiet, quiet) is (side >= 0)
    back = probe(STARTUP_QUIET_RETURN_RATIO)
    assert completes_early(quiet, quiet, motion, motion, back, back) is (side <= 0)

    # An isolated peak precedes a rising quiet baseline. It sets the motion floor,
    # while the last two quiet chunks set the ceiling used by the strict gap test.
    peak = probe(STARTUP_MOTION_GAP_RATIO)
    low, middle = quiet * 0.70, quiet * 0.85
    assert completes_early(
        low, low, peak, middle, middle, middle, motion, motion, quiet, quiet
    ) is (side > 0)


@settings(max_examples=24, derandomize=True, deadline=None)
@given(chunk_size=st.integers(2, 100))
def test_quiet_gate_counts_a_partial_final_chunk_but_never_an_empty_one(chunk_size: int) -> None:
    budget = STARTUP_GATE_CHUNKS * chunk_size
    for missing in (1, chunk_size):
        tracker = StartupThresholdCalibrator(budget, gate_enabled=True)
        detector = FakeDetector()
        # A zero metric is valid quiet evidence. Unready packets carry no evidence.
        tracker.observe_detector(detector, packet_weight=chunk_size)
        detector.ready = False
        assert tracker.observe_detector(detector, packet_weight=missing) is None
        detector.ready = True
        tracker.observe_detector(detector, packet_weight=budget - chunk_size - missing)
        assert tracker.is_complete()
        assert tracker.ready_packet_count == budget - missing
        assert tracker.gate_accepted is (missing < chunk_size)


def test_partial_tail_cannot_evict_a_full_chunk_from_the_quiet_gate() -> None:
    budget = STARTUP_GATE_CHUNKS * 2 + 1
    tracker = StartupThresholdCalibrator(budget, auto_factor=1.0, gate_enabled=True)
    feed(tracker, FakeDetector(), [0.5] + [0.1] * (budget - 1))

    assert tracker.is_complete()
    assert not tracker.gate_accepted
    assert tracker.calculate_threshold()[0] == pytest.approx(0.5 * STARTUP_NO_MOTION_FALLBACK_MARGIN)


@pytest.mark.parametrize("target_packets", [150, 200])
def test_motion_first_accepts_quiet_motion_quiet_by_budget(target_packets: int) -> None:
    tracker = StartupThresholdCalibrator(
        target_packets=target_packets, auto_factor=1.1, gate_enabled=True
    )
    detector = FakeDetector()

    feed(tracker, detector, [0.05] * 50 + [0.12] * 50 + [0.05] * 50)

    threshold, formula = tracker.calculate_threshold()
    assert tracker.is_complete()
    assert tracker.packet_count == 150
    assert tracker.get_phase_label() == "COMPLETE"
    assert threshold == pytest.approx(0.085 * 1.1)
    assert formula == "motion gap midpoint x 1.1"


def test_motion_first_short_spike_falls_back_to_quiet_first() -> None:
    tracker = StartupThresholdCalibrator(
        target_packets=100, auto_factor=1.1, gate_enabled=True
    )
    detector = FakeDetector()

    # One motion-like chunk is not enough to confirm useful motion.
    feed(tracker, detector, [0.05] * 50 + [0.12] * 25 + [0.05] * 25)

    threshold, formula = tracker.calculate_threshold()
    assert tracker.is_complete()
    assert tracker.get_phase_label() == "FALLBACK"
    assert threshold == pytest.approx(0.05 * 1.1)
    assert formula == "quiet anchor x 1.1"


def test_motion_without_return_uses_fallback_inside_budget() -> None:
    tracker = StartupThresholdCalibrator(
        target_packets=100,
        auto_factor=1.1,
        gate_enabled=True,
    )
    detector = FakeDetector()

    feed(tracker, detector, [0.05] * 50 + [0.12] * 50)

    threshold, formula = tracker.calculate_threshold()
    assert tracker.is_complete()
    assert tracker.get_phase_label() == "FALLBACK"
    assert threshold == pytest.approx(0.05 * 1.5 * 1.1)
    assert formula == "quiet anchor x 1.1"


@pytest.mark.parametrize("target_packets", [100, 101, 102])
def test_motion_without_return_is_stable_at_budget_boundary(target_packets) -> None:
    tracker = StartupThresholdCalibrator(
        target_packets=target_packets,
        auto_factor=1.1,
        gate_enabled=True,
    )
    detector = FakeDetector()

    feed(tracker, detector, [0.05] * 50 + [0.12] * (target_packets - 50))

    threshold, _ = tracker.calculate_threshold()
    assert tracker.is_complete()
    assert threshold == pytest.approx(0.05 * 1.5 * 1.1)


def test_motion_first_accepts_after_a_long_quiet_prefix() -> None:
    """A long quiet prefix must not stop motion-first from accepting.

    The bootstrap keeps only the last two chunks, so 300 quiet packets classify
    the same way 50 do. Mirrors the C++ test of the same name.
    """
    tracker = StartupThresholdCalibrator(
        target_packets=500,
        auto_factor=1.1,
        gate_enabled=True,
    )
    detector = FakeDetector()

    feed(tracker, detector, [0.05] * 300 + [0.12] * 50 + [0.05] * 50)

    assert tracker.is_complete()
    assert tracker.packet_count == 400
    threshold, formula = tracker.calculate_threshold()
    assert threshold == pytest.approx(0.085 * 1.1)
    assert "motion gap midpoint" in formula


def test_calibration_motion_guard_restarts_then_rejects_within_budget() -> None:
    """Mirror of the C++ guard scenario in test_core_helpers.cpp."""
    guard = CalibrationMotionGuard(0.3, 100, 300)
    # Only an evaluation above the reference counts as motion.
    assert guard.observe(0.3, 25) == GUARD_CONTINUE
    assert [guard.observe(0.1, 25) for _ in range(3)] == [GUARD_CONTINUE] * 3
    # 125 of 300 packets used: a full window still fits, so restart.
    assert guard.observe(0.9, 25) == GUARD_RESTART
    assert guard.restarts == 1
    # Evaluations the refilling window cannot score still spend budget.
    for _ in range(3):
        guard.skip(25)
    # 225 of 300 used: the next window no longer fits, so reject.
    assert guard.observe(0.9, 25) == GUARD_REJECT
    assert guard.rejected


@pytest.mark.parametrize("gap", [False, True])
def test_motion_guard_never_recovers_spent_budget_after_uint32_wrap(gap: bool) -> None:
    guard = CalibrationMotionGuard(0.3, 100, 300)
    if gap:
        guard.skip(2**32 - 1)
    else:
        assert guard.observe(0.3, 2**32 - 1) == GUARD_CONTINUE
    assert not guard.rejected
    assert guard.observe(0.9, 1) == GUARD_REJECT
    assert guard.used_packets == 2**32
    assert guard.restarts == 0


def test_motion_guard_counts_zero_weight_as_one_packet() -> None:
    guard = CalibrationMotionGuard(0.3, 2, 5)
    guard.skip(0)
    assert guard.observe(0.3, 0) == GUARD_CONTINUE
    assert guard.observe(0.9, 0) == GUARD_RESTART
    assert guard.observe(0.9, 0) == GUARD_REJECT
    assert guard.used_packets == 4
    assert guard.restarts == 1


@settings(max_examples=32, derandomize=True, deadline=None)
@given(
    reference=st.floats(0.01, 0.99),
    window=st.integers(2, 2000),
    refill=st.integers(1, 200),
    weight=st.integers(1, 100),
)
def test_motion_guard_restarts_only_if_a_full_window_still_fits(
    reference: float, window: int, refill: int, weight: int
) -> None:
    spent = refill + 3 * weight
    for spare, verdict in [(-1, GUARD_REJECT), (0, GUARD_RESTART), (1, GUARD_RESTART)]:
        guard = CalibrationMotionGuard(reference, window, spent + window + spare)
        guard.skip(refill)
        assert guard.observe(nextafter(reference, 0.0), weight) == GUARD_CONTINUE
        assert guard.observe(reference, weight) == GUARD_CONTINUE
        assert guard.observe(nextafter(reference, 1.0), weight) == verdict
        assert guard.used_packets == spent
        assert guard.rejected is (verdict == GUARD_REJECT)
        assert guard.restarts == int(verdict == GUARD_RESTART)


def test_startup_gate_disabled_completes_at_target_packet_count() -> None:
    tracker = StartupThresholdCalibrator(target_packets=60, auto_factor=1.1)
    detector = FakeDetector()

    feed(tracker, detector, [0.05] * 50 + [0.5] * 10)

    assert tracker.is_complete()
    threshold, formula = tracker.calculate_threshold()
    assert threshold == pytest.approx(0.5 * 1.1)
    assert formula == "max x 1.1"


@pytest.mark.parametrize("stream", ["sparse", "empty", "duplicate", "healthy", "motion"])
@pytest.mark.parametrize("start_ms", [0, (1 << 30) - 5000])
def test_device_calibration_has_a_deadline(monkeypatch, stream, start_ms):
    """Continuous but unusable CSI must not keep startup or recalibration busy."""
    import importlib
    import importlib.util
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock

    root = Path(__file__).resolve().parents[3] / "src/python/micro_espectre"
    package = ModuleType("src")
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, "src", package)
    for name in ("config", "device_utils", "detector_interface", "runtime_motion_policy",
                 "console_output", "threshold"):
        module = importlib.import_module(name)
        monkeypatch.setitem(sys.modules, "src." + name, module)
        setattr(package, name, module)
    # The reference sampler implements the same temporal admission contract on host.
    monkeypatch.setitem(sys.modules, "src.temporal_csi_sampler",
                        importlib.import_module("temporal_csi_sampler"))
    monkeypatch.setitem(sys.modules, "src.wifi_bootstrap", SimpleNamespace(
        cleanup_wifi=Mock(), connect_wifi=Mock(), print_wifi_status=Mock(), recover_wifi=Mock(),
    ))
    spec = importlib.util.spec_from_file_location("calibration_runtime", root / "runtime_main.py")
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    elapsed = 0
    period = 1 << 30

    def read_frame(*_args):
        nonlocal elapsed
        elapsed += 10 if stream in ("healthy", "motion") else 20
        assert elapsed <= 30_000, "Calibration did not honor its deadline"
        if stream == "empty":
            return None
        timestamp = 1000 if stream == "duplicate" else elapsed * 1000
        return [0, 6, 0, 0, timestamp, bytearray(128)]

    monkeypatch.setattr(runtime, "time", SimpleNamespace(
        ticks_ms=lambda: (start_ms + elapsed) % period,
        ticks_diff=lambda a, b: (a - b + period // 2) % period - period // 2,
        sleep_us=lambda _: None,
    ))
    monkeypatch.setattr(runtime, "gc", SimpleNamespace(collect=lambda: None, mem_free=lambda: 100000))
    monkeypatch.setattr(runtime, "csi_read_frame", read_frame)
    monkeypatch.setattr(runtime, "print_log", Mock())
    detector = Mock(
        STARTUP_THRESHOLD_FACTOR=1.0, STARTUP_GATE=False, CALIBRATION_MOTION_CEILING=0.99,
        NOISY_LINK_THRESHOLD=0.89,
    )
    detector.startup_calibration_conclusive.return_value = True
    detector.get_window_size.return_value = 100
    detector.get_name.return_value = "Lightweight"
    # Motion above the ceiling for the whole budget must end in a rejection.
    detector.get_motion_metric.return_value = 0.999 if stream == "motion" else 0.1
    detector.get_threshold.return_value = 0.6
    detector.is_ready.side_effect = (
        lambda: stream in ("healthy", "motion") and elapsed >= 1000
    )

    result = runtime.run_startup_calibration(
        SimpleNamespace(csi_dropped=lambda: 0), detector,
        SimpleNamespace(get_packet_count=lambda: 0),
    )

    assert result is (stream == "healthy")
    assert runtime.g_state.calibration_rejected is (stream == "motion")
    assert runtime.g_state.calibration_mode is False
    assert runtime.g_state.calibration_id == 1
    assert runtime.g_state.calibration_reason == "boot"
    assert runtime.g_state.calibration_result == ("success" if stream == "healthy" else "failure")
    assert detector.reset.call_count >= 2
    if stream == "sparse":
        assert elapsed == 21_000
        assert detector.update_state.call_count > 0
    elif stream in ("empty", "duplicate"):
        assert elapsed == 15_000
    elif stream == "motion":
        detector.set_adaptive_threshold.assert_not_called()
        detector.on_startup_calibration_abandoned.assert_called()
    else:
        detector.set_adaptive_threshold.assert_called_once()
