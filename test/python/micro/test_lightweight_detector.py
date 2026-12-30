# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Tests for the production Lightweight detector."""

import math
from array import array

import numpy as np
import pytest

from config import EXPECTED_CSI_LEN
from lightweight_detector import LightweightDetector
import micro_espectre.lightweight_detector as micro_lightweight_module
from micro_espectre.device_utils import normalize_ht20_csi_payload, prepare_ht20_detector_input
from micro_espectre.lightweight_detector import (
    LightweightDetector as MicroLightweightDetector,
)
from detector_interface import (
    MotionState,
    detector_needs_startup_calibration,
    get_detector_algorithm,
    load_detector_class,
)
from csi_features import TURB_IQR_AGGREGATION_WIDTH, calc_autocorrelation
from segmentation import SegmentationContext
from tools.lib.clocked_presence import Clocked
from tools.lib.presence_detector import PresenceDetector
from tools.lib import presence_replay


def test_registry_exposes_lightweight_detector() -> None:
    detector = LightweightDetector()

    assert load_detector_class("lightweight") is LightweightDetector
    assert detector_needs_startup_calibration("lightweight")
    assert get_detector_algorithm(detector) == "lightweight"
    assert detector.get_name() == "Lightweight"


def test_linear_fusion_uses_exported_center_scale_and_weights() -> None:
    detector = LightweightDetector()

    assert detector._calculate_logit(
        detector.FEATURE_CENTER[0],
        detector.FEATURE_CENTER[1],
    ) == pytest.approx(detector.INTERCEPT)
    assert detector._calculate_logit(
        detector.FEATURE_CENTER[0] + detector.FEATURE_SCALE[0],
        detector.FEATURE_CENTER[1] + detector.FEATURE_SCALE[1],
    ) == pytest.approx(
        detector.INTERCEPT + sum(detector.FEATURE_WEIGHT)
    )


def test_hampel_master_switch_controls_turbulence_stream() -> None:
    enabled = LightweightDetector(enable_hampel=True)
    disabled = LightweightDetector(enable_hampel=False)

    assert enabled._context.hampel_filter is not None
    assert enabled._aggregated_context.hampel_filter is not None
    assert disabled._context.hampel_filter is None
    assert disabled._aggregated_context.hampel_filter is None


def test_native_detector_caches_subcarrier_plan(monkeypatch) -> None:
    calls = []

    class NativeFeatures:
        class Detector:
            def __init__(self, algorithm, **kwargs):
                calls.append(("init", algorithm, tuple(kwargs["subcarriers"])))

            def set_subcarriers(self, subcarriers):
                calls.append(("set", tuple(subcarriers)))

            def process(self, csi, timestamp_us):
                calls.append(("process", len(csi), timestamp_us))

            def deinit(self):
                calls.append(("deinit",))

    monkeypatch.setattr(micro_lightweight_module, "_native_features", NativeFeatures)
    monkeypatch.setattr(micro_lightweight_module, "array", array)
    detector = MicroLightweightDetector(enable_hampel=False)
    payload = bytearray(128)

    detector.process_packet(payload)
    changed_plan = tuple(detector._selected_subcarriers[:-1])
    detector.process_packet(payload, changed_plan)

    assert calls[0] == (
        "init",
        "lightweight",
        tuple(micro_lightweight_module.DEFAULT_SUBCARRIERS),
    )
    assert calls.count(("set", changed_plan)) == 1
    assert [call[0] for call in calls].count("process") == 2
    assert detector._context is None
    assert detector._aggregated_context is None


def test_full_native_detector_owns_device_hot_path(monkeypatch) -> None:
    calls = []

    class NativeDetector:
        class Detector:
            def __init__(self, algorithm, **kwargs):
                calls.append(("init", kwargs["window_size"], tuple(kwargs["subcarriers"])))

            def process(self, csi, timestamp_us):
                calls.append(("process", len(csi), timestamp_us))

            def update(self, output):
                output[:] = array("f", (1.0, 0.75, 0.6, 0.2, 0.3, 1.1))

            def set_minimum_valid(self, count):
                calls.append(("minimum", count))

            def is_ready(self):
                return True

            def get_total_packets(self):
                return 1

            def get_threshold(self):
                return 0.6

            def get_metric(self):
                return 0.75

            def deinit(self):
                calls.append(("deinit",))

    monkeypatch.setattr(micro_lightweight_module, "_native_features", NativeDetector)
    monkeypatch.setattr(micro_lightweight_module, "array", array)
    detector = MicroLightweightDetector(enable_hampel=False)

    detector.set_minimum_valid_samples(70)
    detector.process_packet(bytearray(128), timestamp_us=1234)
    metrics = detector.update_state()

    assert detector._context is None
    assert detector._aggregated_context is None
    assert calls[0][0] == "init"
    assert ("minimum", 70) in calls
    assert ("process", 128, 1234) in calls
    assert metrics["state"] is MotionState.MOTION
    assert metrics["motion_metric"] == pytest.approx(0.75)
    assert detector.total_packets == 1


def test_micropython_requires_compatible_core_module(monkeypatch) -> None:
    monkeypatch.setattr(micro_lightweight_module, "_native_features", None)

    with pytest.raises(RuntimeError, match="compatible espectre core module"):
        MicroLightweightDetector(enable_hampel=False)


def test_fused_packet_path_matches_shared_turbulence_helpers() -> None:
    detector = LightweightDetector(enable_hampel=False)
    payload = bytearray((index * 37 + 19) % 256 for index in range(128))
    selected = tuple(detector._selected_subcarriers)
    amplitudes = [0.0] * 64

    count = SegmentationContext.fill_subcarrier_energy_buffer(payload, amplitudes)
    SegmentationContext.energies_to_amplitudes_in_place(amplitudes, count)
    direct = SegmentationContext(enable_hampel=False)
    aggregated = SegmentationContext(
        enable_hampel=False,
        adjacent_aggregation_width=TURB_IQR_AGGREGATION_WIDTH,
    )
    expected_direct = direct.calculate_spatial_turbulence_from_subcarrier_amplitudes(
        amplitudes, count, selected
    )
    expected_aggregated = (
        aggregated.calculate_spatial_turbulence_from_subcarrier_amplitudes(
            amplitudes, count, selected
        )
    )

    detector.process_packet(payload, selected)

    assert detector._context.last_turbulence == pytest.approx(expected_direct)
    assert detector._aggregated_context.last_turbulence == pytest.approx(
        expected_aggregated
    )


def test_ht40_lightweight_keeps_half_steps_and_extremes_in_both_streams():
    detector = LightweightDetector(enable_hampel=False)
    sums = np.zeros(EXPECTED_CSI_LEN, dtype=np.int16)
    sums[8:14:2] = (254, -256, 3)
    sums[60:62] = (-3, 4)
    sums[66] = 1
    sums[120] = -1
    selected = (4, 5, 6, 31, 60)
    detector.process_ht40_sums(sums, selected)

    # The low edge repeats the same five-tone window. Tone 31 skips DC.
    direct = [127, 128, 1.5, 0, 0.5]
    aggregated = [256.5 / 5] * 3 + [3 / 4, 0.5 / 5]
    for ctx, expected in ((detector._context, direct), (detector._aggregated_context, aggregated)):
        assert ctx._amplitude_buffer[:len(selected)] == pytest.approx(expected)
        assert ctx.last_turbulence == pytest.approx(np.std(expected) / np.mean(expected))
    assert detector.total_packets == 1


@pytest.mark.parametrize("signed", [False, True])
def test_ht40_lightweight_integral_means_preserve_byte_packet_history(signed):
    baseline = LightweightDetector(window_size=16, enable_hampel=False)
    mixed = LightweightDetector(window_size=16, enable_hampel=False)
    rng = np.random.default_rng(42)
    for i, iq in enumerate(rng.integers(-128, 128, (48, EXPECTED_CSI_LEN), dtype=np.int8)):
        packet = iq if signed else iq.tobytes()
        baseline.process_packet(packet)
        if i % 2:
            mixed.process_packet(packet)
        else:
            mixed.process_ht40_sums(iq.astype(np.int16) * 2)
        baseline.update_state()
        mixed.update_state()
        assert mixed.get_motion_metric() == pytest.approx(baseline.get_motion_metric())
        assert mixed.get_state() == baseline.get_state()
    assert mixed.total_packets == baseline.total_packets == 48


@pytest.mark.parametrize("bad", [
    np.zeros(EXPECTED_CSI_LEN, dtype=np.int8),
    np.zeros(EXPECTED_CSI_LEN, dtype=np.uint16),
    np.zeros((1, EXPECTED_CSI_LEN), dtype=np.int16),
    np.zeros(EXPECTED_CSI_LEN - 1, dtype=np.int16),
    np.full(EXPECTED_CSI_LEN, -257, dtype=np.int16),
    np.full(EXPECTED_CSI_LEN, 255, dtype=np.int16),
])
def test_ht40_lightweight_rejects_invalid_sums_before_admission(bad):
    detector = LightweightDetector()
    with pytest.raises(ValueError, match="HT40 pair sums"):
        detector.process_ht40_sums(bad)
    assert detector.total_packets == 0


def test_unsigned_lookup_matches_signed_csi_packet_path() -> None:
    payload = bytearray((index * 37 + 19) % 256 for index in range(128))
    unsigned_detector = LightweightDetector(enable_hampel=False)
    signed_detector = LightweightDetector(enable_hampel=False)

    unsigned_detector.process_packet(payload, unsigned_detector._selected_subcarriers)
    signed_detector.process_packet(
        memoryview(payload).cast("b"),
        signed_detector._selected_subcarriers,
    )

    assert unsigned_detector._context.last_turbulence == pytest.approx(
        signed_detector._context.last_turbulence
    )
    assert unsigned_detector._aggregated_context.last_turbulence == pytest.approx(
        signed_detector._aggregated_context.last_turbulence
    )


@pytest.mark.parametrize("stream", ("direct", "aggregate"))
def test_missing_sample_in_either_stream_clears_motion(stream: str) -> None:
    detector = LightweightDetector(window_size=4, threshold=0.0)
    packet = bytes([20]) * EXPECTED_CSI_LEN
    for _ in range(detector.get_window_size()):
        detector.process_packet(packet)
    assert detector.is_ready()
    assert detector.update_state()["state"] == MotionState.MOTION

    # Normal packet gaps affect both streams. Inject a loss in just one feature ring.
    context = detector._context if stream == "direct" else detector._aggregated_context
    context.add_missing_slot()
    assert not detector.is_ready()
    result = detector.update_state()
    assert result["state"] == detector.get_state() == MotionState.IDLE
    assert result["motion_metric"] == detector.get_motion_metric() == 0.0


def test_direct_window_features_match_chronological_reference_with_missing_slots() -> None:
    detector = LightweightDetector(window_size=8, enable_hampel=False)
    direct_values = [0.12, 0.31, None, 0.27, 0.49, 0.18, None, 0.42, 0.36]
    aggregate_values = [0.21, 0.44, None, 0.19, 0.38, 0.29, None, 0.47, 0.33]
    for direct_value, aggregate_value in zip(direct_values, aggregate_values, strict=True):
        if direct_value is None:
            detector._context.add_missing_slot()
            detector._aggregated_context.add_missing_slot()
        else:
            detector._context.add_turbulence(direct_value)
            detector._aggregated_context.add_turbulence(aggregate_value)

    ordered = [0.0] * 8
    validity = [False] * 8
    count = detector._context.copy_chronological_into(ordered, validity)
    valid = [ordered[index] for index in range(count) if validity[index]]
    mean = sum(valid) / len(valid)
    variance = sum((value - mean) ** 2 for value in valid) / len(valid)
    expected_autocorr = calc_autocorrelation(
        ordered,
        count,
        mean=mean,
        variance=variance,
        lag=detector._autocorr_lag,
        validity=validity,
    )

    count = detector._aggregated_context.copy_chronological_into(ordered, validity)
    valid = sorted(ordered[index] for index in range(count) if validity[index])
    mean = sum(valid) / len(valid)
    q25 = detector._quantile_sorted(valid, 0.25)
    q75 = detector._quantile_sorted(valid, 0.75)
    expected_iqr = (q75 - q25) / max(abs(mean), 1e-6)

    assert detector._turb_autocorr() == pytest.approx(expected_autocorr)
    assert detector._turb_iqr_over_mean_aggr() == pytest.approx(expected_iqr)


def test_lightweight_allocates_aggregated_turbulence_state() -> None:
    detector = LightweightDetector()

    assert len(detector._aggregated_context.turbulence_buffer) == 100
    assert detector._aggregated_context.buffer_count == 0


def _logit(probability):
    return math.log(probability / (1.0 - probability))


def _adapted_from_constant_evidence(samples, value):
    detector = LightweightDetector()
    detector._startup_logits = [value] * samples
    detector.set_adaptive_threshold(0.01)
    return detector.get_threshold()


def test_startup_q95_adapts_probability_threshold() -> None:
    detector = LightweightDetector()
    detector._startup_logits = [
        -1.0 + 0.02 * index for index in range(detector.STARTUP_MIN_SAMPLES)
    ]

    detector.set_adaptive_threshold(0.01)

    q95 = detector._quantile(detector._startup_logits, 0.95)
    base_logit = math.log(
        detector.BASE_THRESHOLD / (1.0 - detector.BASE_THRESHOLD)
    )
    expected = detector._sigmoid(
        base_logit
        + detector.STARTUP_STRENGTH * (q95 - detector.TRAIN_IDLE_Q95_LOGIT)
    )
    assert detector.get_threshold() == pytest.approx(expected)


def test_startup_evidence_is_bounded() -> None:
    """Mirror of the C++ bounded startup evidence test."""
    detector = LightweightDetector()
    base_logit = _logit(detector.BASE_THRESHOLD)
    # Motion evidence counts at the calibration motion logit.
    motion = _adapted_from_constant_evidence(40, 10.0)
    assert _logit(motion) == pytest.approx(
        base_logit
        + detector.STARTUP_STRENGTH
        * (detector.CALIBRATION_MOTION_LOGIT - detector.TRAIN_IDLE_Q95_LOGIT)
    )
    assert motion < detector.calibration_motion_ceiling()
    # Too few samples keep the default.
    assert _adapted_from_constant_evidence(
        detector.STARTUP_MIN_SAMPLES - 1, 10.0
    ) == pytest.approx(detector.BASE_THRESHOLD)
    for samples in (detector.STARTUP_MIN_SAMPLES, detector.STARTUP_MIN_SAMPLES + 1):
        assert _adapted_from_constant_evidence(samples, 10.0) == pytest.approx(motion)
    # A very quiet session never adapts below the training idle q95.
    assert _logit(_adapted_from_constant_evidence(40, -20.0)) == pytest.approx(
        detector.TRAIN_IDLE_Q95_LOGIT
    )


def test_startup_evidence_stops_at_capacity_and_reopens_for_recalibration() -> None:
    detector = LightweightDetector(window_size=10)
    packet = bytes([1]) * EXPECTED_CSI_LEN
    for _ in range(detector.get_window_size()):
        detector.process_packet(packet)
    assert detector.is_ready()

    for count in range(1, detector.STARTUP_SAMPLE_LIMIT + 2):
        detector.update_state()
        assert len(detector._startup_logits) == min(count, detector.STARTUP_SAMPLE_LIMIT)
    assert len(detector._startup_logits) == detector.STARTUP_SAMPLE_LIMIT

    detector.set_adaptive_threshold(0.5)
    detector.on_startup_calibration_begin()
    detector.update_state()
    assert len(detector._startup_logits) == 1
    detector.on_startup_calibration_abandoned()
    detector.update_state()
    assert not detector._startup_logits


def test_uncalibrated_abandon_lets_the_default_settle() -> None:
    """Mirror of the C++ uncalibrated-abandon test."""
    detector = LightweightDetector()
    detector._current_logit = -20.0
    evaluations = detector.SETTLE_BLOCKS * detector.SETTLE_BLOCK_EVALUATIONS

    detector.on_startup_calibration_begin()
    detector.on_startup_calibration_abandoned()
    assert detector.get_threshold() == pytest.approx(detector.BASE_THRESHOLD)
    for _ in range(evaluations - 1):
        detector._observe_settled_level()
    assert detector.get_threshold() == pytest.approx(detector.BASE_THRESHOLD)
    detector._observe_settled_level()
    assert detector.get_threshold() < detector.BASE_THRESHOLD
    detector._observe_settled_level()
    assert _logit(detector.get_threshold()) == pytest.approx(
        detector.TRAIN_IDLE_Q95_LOGIT
    )


def _evidence(count, burst_start=0, burst=0, burst_logit=0.0):
    return [
        burst_logit if burst_start <= i < burst_start + burst else -6.0 + 0.01 * (i % 7)
        for i in range(count)
    ]


def test_burst_requires_a_strict_q95_drop() -> None:
    detector = LightweightDetector()
    limit = detector.STARTUP_BURST_LOGITS
    # Two constant levels put the original q95 on the peak and the trimmed q95 at zero.
    count = detector.STARTUP_BASE_SAMPLES + 1
    burst = detector.STARTUP_BURST_SAMPLES
    for peak in (math.nextafter(limit, 0.0), limit, math.nextafter(limit, math.inf)):
        detector._startup_logits = [peak] * burst + [0.0] * (count - burst)
        assert detector.startup_calibration_conclusive() is (peak <= limit)


def test_calibration_steps_past_a_burst() -> None:
    """Mirror of the C++ stepped calibration test."""
    detector = LightweightDetector()
    base = detector.STARTUP_BASE_SAMPLES
    detector._startup_logits = _evidence(base)
    assert detector.startup_calibration_conclusive()
    detector._startup_logits = _evidence(base, 15, 12, 3.0)
    assert not detector.startup_calibration_conclusive()
    required = base + detector.STARTUP_BURST_SAMPLES
    detector._startup_logits = _evidence(required - 1, 15, 12, 3.0)
    assert not detector.startup_calibration_conclusive()
    detector._startup_logits = _evidence(required, 15, 12, 3.0)
    assert detector.startup_calibration_conclusive()
    detector.set_adaptive_threshold(0.0)
    with_burst = detector.get_threshold()
    clean = LightweightDetector()
    clean._startup_logits = _evidence(required)
    clean.set_adaptive_threshold(0.0)
    assert with_burst == pytest.approx(clean.get_threshold(), abs=1e-3)
    detector._startup_logits = _evidence(required + 1, 15, 12, 3.0)
    assert detector.startup_calibration_conclusive()


def test_recurring_noise_stays_in_the_threshold() -> None:
    """Mirror of the C++ recurring-noise test."""
    detector = LightweightDetector()
    detector._startup_logits = [
        3.0 if i % 20 < 3 else -6.0 for i in range(detector.STARTUP_SAMPLE_LIMIT)
    ]
    assert detector.startup_calibration_conclusive()
    detector.set_adaptive_threshold(0.0)
    assert detector.get_threshold() > detector.NOISY_LINK_THRESHOLD


def test_micro_facade_mirrors_the_calibration_contract() -> None:
    reference = LightweightDetector()

    assert MicroLightweightDetector.CALIBRATION_MOTION_CEILING == pytest.approx(
        reference.calibration_motion_ceiling()
    )
    assert MicroLightweightDetector.STARTUP_GATE is reference.STARTUP_GATE is False
    assert MicroLightweightDetector.NOISY_LINK_THRESHOLD == reference.NOISY_LINK_THRESHOLD


def test_manual_threshold_uses_probability_scale() -> None:
    detector = LightweightDetector()

    assert detector.set_threshold(0.75)
    assert detector.get_threshold() == pytest.approx(0.75)
    assert not detector.set_threshold(1.01)
    assert detector.get_threshold() == pytest.approx(0.75)


def test_update_state_uses_weighted_probability(monkeypatch) -> None:
    detector = LightweightDetector(window_size=20, threshold=0.5)
    monkeypatch.setattr(detector, "is_ready", lambda: True)
    monkeypatch.setattr(detector, "_turb_autocorr", lambda: detector.FEATURE_CENTER[0])
    monkeypatch.setattr(
        detector,
        "_turb_iqr_over_mean_aggr",
        lambda: detector.FEATURE_CENTER[1],
    )

    metrics = detector.update_state()

    expected = detector._sigmoid(detector.INTERCEPT)
    assert metrics["probability"] == pytest.approx(expected)
    assert metrics["turb_autocorr"] == pytest.approx(detector.FEATURE_CENTER[0])
    assert metrics["turb_iqr_over_mean_aggr"] == pytest.approx(
        detector.FEATURE_CENTER[1]
    )
    # Derived from the probability rather than pinned, so a refit that moves the
    # intercept across the threshold does not read as a state-machine fault.
    assert metrics["state"] == (
        MotionState.MOTION if expected > detector.get_threshold() else MotionState.IDLE
    )


def test_manual_threshold_suspends_settling_until_recalibration() -> None:
    detector = LightweightDetector()
    detector.set_adaptive_threshold(0.5)
    assert detector.set_threshold(0.9)
    detector.reset()
    detector._current_logit = -10.0
    evaluations = detector.SETTLE_BLOCKS * detector.SETTLE_BLOCK_EVALUATIONS

    for _ in range(evaluations):
        detector._observe_settled_level()
    assert detector.get_threshold() == pytest.approx(0.9)

    detector.on_startup_calibration_begin()
    detector.set_adaptive_threshold(0.5)
    calibrated = detector.get_threshold()
    assert not detector.set_threshold(1.01)
    for _ in range(evaluations):
        detector._observe_settled_level()
    assert detector.get_threshold() < calibrated


def test_abandoned_calibration_keeps_the_threshold_and_its_adaptation() -> None:
    """Mirror of the C++ abandoned-calibration test."""
    detector = LightweightDetector()
    detector.set_adaptive_threshold(0.5)
    calibrated = detector.get_threshold()
    detector._current_logit = -10.0
    evaluations = detector.SETTLE_BLOCKS * detector.SETTLE_BLOCK_EVALUATIONS

    # Settling waits while a calibration collects evidence...
    detector.on_startup_calibration_begin()
    for _ in range(evaluations):
        detector._observe_settled_level()
    assert detector.get_threshold() == pytest.approx(calibrated)
    # ...and resumes once that calibration ends without a result.
    detector.on_startup_calibration_abandoned()
    assert detector._startup_logits == []
    for _ in range(evaluations):
        detector._observe_settled_level()
    assert detector.get_threshold() < calibrated

    # A manual threshold survives an abandoned calibration.
    assert detector.set_threshold(0.9)
    detector.on_startup_calibration_begin()
    detector.on_startup_calibration_abandoned()
    for _ in range(evaluations):
        detector._observe_settled_level()
    assert detector.get_threshold() == pytest.approx(0.9)


def test_reset_preserves_threshold_and_clears_feature_state() -> None:
    detector = LightweightDetector(threshold=0.7)
    detector._current_probability = 0.9
    detector._startup_logits = [1.0]

    detector.reset()

    assert detector.get_threshold() == pytest.approx(0.7)
    assert detector.get_motion_metric() == 0.0
    assert detector._startup_logits == []
    assert detector.get_state() == MotionState.IDLE


def test_ht40_phase_clips_at_127_in_mean_units_and_keeps_half_steps():
    # One isolated real component in each band gives zero adjacent phase slope.
    sums = np.zeros((4, EXPECTED_CSI_LEN), dtype=np.int16)
    sums[:, [47, 101]] = 30
    sums[:, 9] = (253, 254, -253, -254)
    closure = presence_replay._ht40_features(sums)[:, 15:]
    np.testing.assert_allclose(closure, [[1, 0], [0, 0], [-1, 0], [0, 0]])
    # The historical profile comparison stores rounded values in int16 too.
    sums[:, 9] = (126, 127, -126, -127)
    np.testing.assert_allclose(presence_replay._features(sums)[:, 15:], closure)


@pytest.mark.parametrize("band", ["2g", "5g"])
def test_clocked_ht40_replay_keeps_integral_means_and_requires_explicit_sums(band):
    t = np.arange(530) * 10_000
    iq = np.full((len(t), EXPECTED_CSI_LEN), 10, dtype=np.int8)
    sums = iq.astype(np.int16) * 2
    ordinary = list(presence_replay.replay_clocked(
        t, t, iq, band, c5_ht20=band == "2g", c5_vht20=band == "5g",
    ))
    assert len(ordinary) == 1
    assert list(presence_replay.replay_clocked_ht40(t, t, sums, band)) == ordinary
    with pytest.raises(ValueError):
        list(presence_replay.replay_clocked(t, t, sums, band))
    with pytest.raises(ValueError):
        list(presence_replay.replay_clocked_ht40(t, t, iq, band))
    for invalid in (-257, 255):
        sums[-1, 8] = invalid
        with pytest.raises(ValueError):
            list(presence_replay.replay_clocked_ht40(t, t, sums, band))


@pytest.mark.parametrize("band", ["2g", "5g"])
def test_clocked_absence_needs_a_full_window_with_measurable_noise(band: str) -> None:
    detector = Clocked(band)
    signal = [1 / 12] * 12 + [0.0] * 5

    def group(level: float, *, missing: bool = False, motion: bool = False):
        for i in range(10):
            delta = level if i % 2 else -level
            noise = [delta] + [0.0] * 3 + [-delta] + [0.0] * 12
            pair = (None, None) if missing and i == 5 else (signal, noise)
            tick = detector.push(*pair, motion=motion and i == 0)
            if i < 9:
                assert tick is None
        return tick.on

    assert [group(0.0) for _ in range(6)] == [None] * 6
    assert group(0.0, missing=True, motion=True) is True
    assert [group(0.001) for _ in range(6)] == [None] * 5 + [False]
    assert group(0.001, missing=True) is None


def _clocked_group(
    detector: Clocked,
    group: int,
    *,
    profile: str = "breathing",
    rate: float = 17.5,
    motion: bool = False,
    phase_noise: float = 0.001,
    amplitudes: tuple[float, float] = (0.024, 0.020),
) -> bool | None:
    """Five seconds of normalized amplitude shares, DCT modes, and phase closure."""
    for i in range(10):
        t = 2 * math.pi * (group * 10 + i) / 120
        sign = 1 if i % 2 else -1
        noise = [0.0] * 17
        noise[0] = noise[12] = sign * 0.001
        noise[16] = sign * phase_noise
        noise[4] = -noise[0]
        signal = [1 / 12] * 12 + [0.0, 0.0, 0.0, 0.8, 0.0]
        if profile in ("breathing", "diffuse"):
            # Two spatial peaks. The first is off the 2 cycles/min DFT grid.
            low, high = amplitudes[0] * math.sin(16.5 * t), amplitudes[1] * math.sin(26 * t)
            signal[0] += low
            signal[4] -= low
            signal[11] += high
            signal[6] -= high
            signal[12] = signal[16] = 0.1 * math.sin(rate * t)
            if profile == "diffuse":
                # The phase halves agree, but amplitude has no strong in-band peak.
                signal[12] = sign * 0.1
        elif profile == "alternating":
            # Strong five-second variations with no in-band periodic cue.
            signal[12] = signal[16] = sign * 0.1
        pair = (None, None) if profile == "gap" and i == 5 else (signal, noise)
        tick = detector.push(*pair, motion=motion and i == 2)
    return tick.on


def test_clocked_c5_ht20_balance_only_delays_diffuse_cold_entry() -> None:
    strict = Clocked("2g")
    balance = Clocked("2g", c5_ht20=True)
    reference = [None] * 5 + [False] * 2 + [True]
    assert [_clocked_group(strict, i, profile="diffuse") for i in range(8)] == reference
    assert [_clocked_group(balance, i, profile="diffuse") for i in range(11)] == [None] * 5 + [False] * 6
    assert balance.rates == (None, None)
    assert [_clocked_group(balance, i) for i in range(11, 15)] == [False] * 3 + [True]
    assert balance.rates == (16, 26)

    balance.reset(c5_ht20=False)
    assert [_clocked_group(balance, i, profile="diffuse") for i in range(8)] == reference
    balance.reset("5g", c5_ht20=True)
    assert [_clocked_group(balance, i, profile="diffuse") for i in range(3)] == [None, None, True]
    for i in range(3, 10):
        _clocked_group(balance, i)
    assert balance.rates == (None, None)


def test_clocked_c5_ht20_keeps_both_peaks_when_their_strengths_cross() -> None:
    clock = Clocked("2g", c5_ht20=True)
    for i in range(6):
        _clocked_group(clock, i, motion=True)
    assert clock.rates == (16, 26)
    # The 26 cycles/min peak now dominates, but both are still present.
    for i in range(6, 13):
        _clocked_group(clock, i, motion=True, amplitudes=(0.016, 0.020))
        assert clock.rates == (16, 26)
    assert _clocked_group(clock, 13, profile="gap", motion=True) is True
    assert clock.rates == (None, None)
    for i in range(14, 20):
        _clocked_group(clock, i, motion=True, amplitudes=(0.016, 0.020))
    assert clock.rates == (26, 16)


def test_clocked_c5_ht20_uses_only_current_evidence_for_continuity() -> None:
    clock = Clocked("2g", c5_ht20=True)
    # No spatial peaks. The shared spectrum needs a second observation.
    for i in range(6):
        _clocked_group(clock, i, motion=True, amplitudes=(0, 0))
        assert clock.rates == (None, None)
    _clocked_group(clock, 6, motion=True, amplitudes=(0, 0))
    assert clock.rates == (17.5, None)
    # Retain the confirmed estimate while the only spatial peak is far away.
    for i in range(7, 14):
        _clocked_group(clock, i, motion=True, amplitudes=(0, 0.020))
        assert clock.rates == (17.5, None)
    # Once that evidence vanishes, report the actual spatial peak immediately.
    for i in range(14, 20):
        _clocked_group(clock, i, motion=True, amplitudes=(0, 0.020), rate=0)
    assert clock.rates == (26, None)
    for i in range(20, 26):
        _clocked_group(clock, i, motion=True, profile="quiet")
    assert clock.rates == (None, None)


def test_clocked_c5_ht20_diffuse_amplitude_alone_does_not_veto_entry() -> None:
    # The phase halves still agree, but their energy is below four times noise.
    clock = Clocked("2g", c5_ht20=True)
    votes = [_clocked_group(clock, i, profile="diffuse", phase_noise=0.04) for i in range(11)]
    assert votes == [None] * 5 + [False] * 5 + [True]


@pytest.mark.parametrize(("quiet", "recovered"), [(11, True), (12, False)])
def test_clocked_c5_ht20_recovery_lasts_twelve_groups_after_last_on(quiet: int, recovered: bool) -> None:
    clock = Clocked("2g", c5_ht20=True)
    for i in range(6):
        _clocked_group(clock, i, profile="quiet")
    assert _clocked_group(clock, 6, profile="quiet", motion=True) is True
    # Two hold ticks refresh recovery. Three more votes must end by group 20.
    assert [_clocked_group(clock, 7 + i, profile="quiet") for i in range(quiet)] == [True] * 2 + [False] * (quiet - 2)
    votes = [_clocked_group(clock, 7 + quiet + i, profile="alternating") for i in range(3)]
    assert votes == [False, False, recovered]


def test_clocked_c5_ht20_motion_wins_but_a_gap_clears_recovery() -> None:
    clock = Clocked("2g", c5_ht20=True)
    for i in range(7):
        _clocked_group(clock, i, profile="diffuse")
    assert _clocked_group(clock, 7, profile="diffuse", motion=True) is True
    assert _clocked_group(clock, 8, profile="gap", motion=True) is True
    assert [_clocked_group(clock, 9 + i, profile="alternating") for i in range(6)] == [None] * 5 + [False]


def test_clocked_c5_vht20_startup_requires_opt_in_and_5ghz() -> None:
    clock = Clocked("5g")
    assert [_clocked_group(clock, i) for i in range(3)] == [None, None, True]
    clock.reset(c5_vht20=True)
    assert [_clocked_group(clock, i) for i in range(2)] == [None, True]
    clock.reset("2g")
    baseline = Clocked("2g")
    for i in range(8):
        assert _clocked_group(clock, i) == _clocked_group(baseline, i)
        assert clock.rates == (None, None)


@pytest.mark.parametrize("gaps", [0, 1, 10, 11])
def test_clocked_c5_vht20_quiet_guard_expires_but_never_blocks_motion(gaps: int) -> None:
    clock = Clocked("5g", c5_vht20=True)
    assert [_clocked_group(clock, i, profile="quiet") for i in range(11)] == [None] * 5 + [False] * 6
    for i in range(gaps):
        assert _clocked_group(clock, i, profile="gap") is None
    acquired = [_clocked_group(clock, i, profile="alternating") for i in range(3)]
    assert (True in acquired) == (gaps == 11)
    assert _clocked_group(clock, 3, profile="quiet", motion=True) is True
    assert _clocked_group(clock, 4, profile="gap", motion=True) is True
    assert _clocked_group(clock, 5, profile="quiet") is None


@pytest.mark.parametrize("rate,secondary", [(17.5, 26), (26.0, None)])
def test_clocked_c5_vht20_confirms_current_rate_and_rechecks_secondary(rate: float, secondary: int | None) -> None:
    clock = Clocked("5g", c5_vht20=True)
    for _ in range(2):
        for i in range(6):
            _clocked_group(clock, i, rate=rate)
            assert clock.rates == (None, None)
        assert _clocked_group(clock, 6, rate=rate) is True
        assert clock.rates == (rate, secondary)
        assert _clocked_group(clock, 7, profile="gap") is None
        assert clock.breathing_bpm is None


def test_clocked_c5_vht20_refines_the_spatial_rate_without_a_dct_peak() -> None:
    clock = Clocked("5g", c5_vht20=True)
    for i in range(7):
        assert _clocked_group(clock, i, rate=0, motion=True) is True
    assert clock.breathing_bpm == pytest.approx(16.5, abs=0.15)
    clock.reset()
    assert clock.rates == (None, None)


def _presence_bin(detector: PresenceDetector, index: int, origin: int = 0, count: int | None = None) -> None:
    """Shared parity waveform with unequal half-bin counts and a linear trend."""
    for j in range(10 + index % 2 if count is None else count):
        t = (origin + index * 500_000 + j * 40_000) & 0xFFFFFFFF
        sign = 1 if j % 2 == 0 else -1
        low = (64 + index + 8 * (index % 3) + sign * (2 + index % 5)) / 256
        high = (128 - index // 2 + 4 * (index % 4) + sign * (1 + index % 7)) / 256
        detector.process(t, low, high)


@pytest.mark.parametrize("origin", [0, 0xFFF00000])
def test_presence_cold_start_and_rolling_parity(origin: int) -> None:
    detector = PresenceDetector()
    assert detector.warmup_s == 0
    for i in range(60):
        _presence_bin(detector, i, origin)
        assert detector.warmup_s == 30 - i // 2
    end = (origin + 30_000_000) & 0xFFFFFFFF
    detector.advance(end - 1)
    assert detector.warmup_s == 1
    assert not detector.known and detector.presence is None
    detector.advance(end)
    assert detector.warmup_s == 0
    # Independent least-squares fit over the two means and two differences.
    assert detector.score == pytest.approx(10.895606355951958)
    assert detector.known and detector.presence is True
    for i in range(60, 70):
        _presence_bin(detector, i, origin)
        assert detector.warmup_s == 0
        assert detector.score == pytest.approx(10.895606355951958)
    detector.advance(end + 5_000_000)
    assert detector.score == pytest.approx(10.921688502176682)
    detector.reset()
    assert detector.warmup_s == 0
    assert detector.presence is None and detector.score is None


@pytest.mark.parametrize(("signal", "expected"), [(0, False), (1, False), (2, True)])
def test_presence_threshold_is_strict(signal: int, expected: bool) -> None:
    detector = PresenceDetector()
    for i in range(60):
        # The four-bin pattern has zero mean and zero linear trend.
        d = (1 if i % 4 in (0, 3) else -1) / 16
        for j in range(10):
            detector.process(i * 500_000 + j * 40_000,
                             0.25 + (0 if j % 2 else 2 * d), 0.25 + signal * d)
    detector.advance(30_000_000)
    assert detector.score == 1 + signal * signal
    assert detector.presence is expected


@pytest.mark.parametrize("repeats", [1, 4])
def test_presence_resolves_adjacent_scores(repeats: int) -> None:
    limit = PresenceDetector.THRESHOLD
    for score in (math.nextafter(limit, 0.0), limit, math.nextafter(limit, math.inf)):
        detector = PresenceDetector()
        # A single +--+ pulse is broadband. Four repeats put most energy
        # in band. Moving only the troughs shifts the ratio by one float step.
        d = 1 / 16
        trough = d + d * (limit - score)
        pulses = [0.0] * (detector.WINDOW_BINS - 4 * repeats) + [d, -d, -d, d] * repeats
        for i, pulse in enumerate(pulses):
            for j in range(10):
                detector.process(
                    i * detector.BIN_US + j * 40_000,
                    2 * d + (0 if j % 2 else 2 * pulse), trough if pulse < 0 else 2 * d + pulse,
                )
        detector.advance(detector.WINDOW_BINS * detector.BIN_US)
        assert detector.score == score
        assert detector.presence is (score > limit and repeats == 4)


@pytest.mark.parametrize(("scale", "expected"), [(2, False), (3, True)])
def test_presence_strong_score_bypass_is_strict(scale: int, expected: bool) -> None:
    detector = PresenceDetector()
    for i in range(60):
        # Nyquist is outside the breathing band. Both means and the low
        # channel's noise have the same shape, so the ratio is exact.
        pulse = (1 if i % 2 == 0 else -1) / 64
        mean = 0.25 + scale * pulse
        for j in range(10):
            detector.process(i * 500_000 + j * 40_000, mean + (pulse if j % 2 else -pulse), mean)
    detector.advance(30_000_000)
    assert detector.score == 2 * scale**2
    assert detector.presence is expected
    assert detector.wave_valid is expected
    assert detector.rate(0) == detector.rate(1) == 0.0


def test_presence_band_fraction_is_strict_and_excludes_neighbor_bins() -> None:
    power = [0.0] * 20
    power[3] = power[19] = 0.5
    power[4] = power[18] = 1.0
    assert not PresenceDetector._in_band(power, 3.0)
    assert PresenceDetector._in_band(power, math.nextafter(3.0, 0.0))
    assert not PresenceDetector._in_band(power, 0.0)


def test_presence_guard_clears_an_existing_peak_without_hiding_score() -> None:
    detector = PresenceDetector()
    for i in range(120):
        phase = math.tau * i / 120
        # The second window still has a 12 cpm peak, but half of its
        # power is at 52 cpm. Both windows have scores between 2 and 8.
        low = 0.25 + (3 if i < 60 else 2) * math.sin(12 * phase) / 64
        high = 0.25 + (0 if i < 60 else math.sin(52 * phase) / 32)
        for j in range(10):
            noise = (1 if (i + j) % 2 == 0 else -1) / 64
            detector.process(i * 500_000 + j * 40_000, low + noise, high)
        detector.advance((i + 1) * 500_000)
        if i == 59:
            assert detector.score == pytest.approx(4.43263413)
            assert detector.presence and detector.wave_valid and detector.rate(0) == 12
    assert detector.score == pytest.approx(3.97157737)
    assert detector.known and detector.presence is False
    assert not detector.wave_valid and detector.wave == detector.wave_filtered == 0.0
    assert detector.rate(0) == detector.rate(1) == 0.0


def test_presence_bin_admission_and_clock_reset_boundaries() -> None:
    required = PresenceDetector.MIN_PACKETS
    for count in (required - 1, required, required + 1):
        detector = PresenceDetector()
        _presence_bin(detector, 0, count=count)
        detector.advance(detector.BIN_US - 1)
        assert detector.sequence == 0
        detector.advance(detector.BIN_US)
        assert detector.sequence == int(count >= required)
        detector.advance(detector.BIN_US + 1)
        assert detector.sequence == int(count >= required)

    # An empty bin clears the verdict. Only a full gap resets the sequence number.
    detector = PresenceDetector()
    _presence_bin(detector, 0, count=required)
    reset_at = (required - 1) * 40_000 + detector.GAP_US
    detector.advance(reset_at - 1)
    assert detector.sequence == 1
    detector.advance(reset_at)
    assert detector.sequence == 0
    detector.advance(reset_at + 1)
    assert detector.sequence == 0


def test_presence_incomplete_bins_invalidate_until_a_full_window_recovers() -> None:
    detector = PresenceDetector()
    for i in range(60):
        _presence_bin(detector, i)
    _presence_bin(detector, 60, count=9)
    assert detector.known
    # Neither a duplicate nor an older packet can supply the missing tenth sample.
    detector.process(30_320_000, 0.25, 0.25)
    detector.process(30_310_000, 0.25, 0.25)
    for i in range(61, 121):
        _presence_bin(detector, i)
        assert detector.warmup_s == 30 - (i - 61) // 2
        assert detector.presence is None
    detector.advance(60_500_000)
    assert detector.warmup_s == 0
    assert detector.known


def test_presence_amplitude_shares_preserve_frequency_order_under_gain_changes() -> None:
    # Reversing the profile leaves its CV unchanged and exchanges the shares.
    amplitudes = [1.0] * 4 + [2.0] * 4 + [5.0] * 4
    for gain in (0.25, 1.0, 7.0):
        profile = [value * gain for value in amplitudes]
        assert PresenceDetector.amplitude_shares(profile) == (0.125, 0.625)
        assert PresenceDetector.amplitude_shares(profile[::-1]) == (0.625, 0.125)
    assert PresenceDetector.amplitude_shares([0.0] * 8 + [1.0] * 4) == (0.0, 1.0)


@pytest.mark.parametrize("profile", [
    [1.0] * 11, [1.0] * 13, [0.0] * 12, [1.0] * 11 + [-0.5],
    [math.nan] + [1.0] * 11, [1.0] * 5 + [math.inf] + [1.0] * 6,
])
def test_presence_amplitude_shares_reject_unusable_profiles(profile: list[float]) -> None:
    assert PresenceDetector.amplitude_shares(profile) is None
    assert PresenceDetector.amplitude_profile(profile) is None


def test_presence_current_window_projection_parity() -> None:
    """Three independent variations inside the thirds are invisible to the original pair."""
    detector, pair = PresenceDetector(), PresenceDetector()
    # Independent two-step projection, FFT, and Butterworth reference.
    expected = {
        59: (10.99936681, -0.21722564, 0.08468910),
        60: (10.99936681, 0.08008702, 0.28372526),
        69: (12.80975884, -0.13621505, 0.06452056),
    }
    for i in range(70):
        tone = math.sin(math.pi * i / 5)
        for j in range(10):
            sign = 1 if j % 2 == 0 else -1
            amplitudes = [32.0] * 12
            for left, right, delta in (
                (2, 3, 4 * tone + i % 5 + sign * (1 + i % 3)),
                (5, 6, 6 * tone - i % 3 + sign * (3 - i % 5)),
                (8, 9, -3 * tone + i % 2 + sign * (1 + 3 * i % 7)),
                (1, 4, sign * (i % 4)),
            ):
                amplitudes[left] += delta
                amplitudes[right] -= delta
            profile = detector.amplitude_profile([x * 2 ** (j % 3) for x in amplitudes])
            assert profile is not None
            timestamp = i * 500_000 + j * 40_000
            detector.process_profile(timestamp, profile)
            pair.process(timestamp, *profile[:2])
        detector.advance((i + 1) * 500_000)
        pair.advance((i + 1) * 500_000)
        if i < 59:
            assert detector.presence is None
        if i in expected:
            assert pair.presence is False
            assert detector.presence and detector.wave_valid
            assert (detector.rate(0), detector.rate(1)) == (12, 0)
            assert (detector.score, detector.wave, detector.wave_filtered) == pytest.approx(expected[i], abs=1e-5)


def _contrast_bin(detector: PresenceDetector, index: int, signal: float, *,
                  low: float = 0.0, flip: bool = False, legacy: bool = False) -> None:
    """Supply one signed contrast, independent of signal changes in the outer thirds."""
    for j in range(10):
        timestamp = index * 500_000 + j * 40_000
        noise = (1 if j % 2 == 0 else -1) * (1 + index % 5) / 1024
        shares = (0.25 + low + noise, 0.25 - noise)
        if legacy and j == 0:
            detector.process(timestamp, *shares)
        else:
            contrast = (signal + noise) * (-1 if flip else 1)
            detector.process_profile(timestamp, (*shares, contrast, 0.0, 0.0))
    detector.advance((index + 1) * 500_000)


@pytest.mark.parametrize("rates", [(6,), (8, 12, 16, 20, 24, 28, 32, 36)])
def test_presence_adaptive_requires_a_concentrated_peak_even_for_strong_changes(rates: tuple[int, ...]) -> None:
    detector = PresenceDetector()
    for i in range(60):
        signal = sum(math.sin(math.tau * i * rate / 120) for rate in rates) / 32
        _contrast_bin(detector, i, signal)
    assert detector.presence is False
    assert detector.score == pytest.approx(0.0)
    assert not detector.wave_valid and detector.rate(0) == 0.0


@pytest.mark.parametrize("noise_bins", [0, 24, 28, 32])
def test_presence_projected_score_requires_nonzero_noise_and_strict_threshold(noise_bins: int) -> None:
    detector = PresenceDetector()
    for i in range(60):
        # Complete four-bin blocks have no trend. The projected score is 56 / noise_bins.
        tone = (1 if i % 4 in (0, 3) else -1) / 32
        for j in range(10):
            sign = 1 if j % 2 == 0 else -1
            noise = sign * (1 + i % 5) / 1024
            first = (tone if i < 56 else 0.0) + (sign * tone if i < noise_bins else 0.0)
            # Keep noise in an orthogonal direction when the projection is noiseless.
            second = noise if not noise_bins else 0.0
            detector.process_profile(i * 500_000 + j * 40_000, (0.25 + noise, 0.25, first, second, 0.0))
    detector.advance(30_000_000)
    assert detector.presence is (noise_bins == 24)
    assert detector.score == pytest.approx(56 / 24 if noise_bins == 24 else 0.0)


def test_presence_legacy_packet_interrupts_only_the_adaptive_history() -> None:
    detector = PresenceDetector()
    for i in range(130):
        _contrast_bin(detector, i, math.sin(math.pi * i / 5) / 16, legacy=i == 60)
        if i == 59:
            assert detector.presence and detector.wave_valid
        if i == 60:
            assert detector.presence is None and not detector.wave_valid
            assert detector.warmup_s == 0 and detector.rate(0) == 0.0
        if 69 <= i < 129:
            assert detector.presence is False
    assert detector.presence and detector.rate(0) == 12


def test_presence_primary_precedence_and_polarity_on_adaptive_switches() -> None:
    reference, mirrored = PresenceDetector(), PresenceDetector()
    for i in range(180):
        tone = math.sin(math.pi * i / 5) / 16
        # Preserve a weak phase reference below threshold for the adaptive interval.
        low = tone / 32 if 60 <= i < 120 else tone
        _contrast_bin(reference, i, tone, low=low)
        _contrast_bin(mirrored, i, tone, low=low, flip=True)
        if i >= 59:
            assert reference.wave_valid and mirrored.wave_valid
            assert mirrored.wave == pytest.approx(reference.wave, abs=1e-6)
            assert mirrored.wave_filtered == pytest.approx(reference.wave_filtered, abs=1e-6)
        if i == 59:
            primary = reference.score
        if i == 119:
            # The primary spectrum uses the noise of two shares, the projection uses one.
            assert reference.score == pytest.approx(2 * primary)
    assert reference.score == pytest.approx(primary)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -0.51, 0.51])
def test_presence_adaptive_has_its_own_noise_estimate_and_resets_on_invalid_input(invalid: float) -> None:
    detector = PresenceDetector()
    for i in range(60):
        for j in range(10):
            contrast = math.sin(math.pi * i / 5) / 16 + (1 if j % 2 else -1) * (1 + i % 5) / 1024
            detector.process_profile(i * 500_000 + j * 40_000, (0.25, 0.25, contrast, 0.0, 0.0))
    detector.advance(30_000_000)
    assert detector.presence and detector.wave_valid and detector.rate(0) == 12
    detector.process_profile(30_000_000, (0.25, 0.25, 0.0, invalid, 0.0))
    assert detector.presence is None and not detector.wave_valid
    assert detector.sequence == 0 and detector.rate(0) == 0


def test_presence_accepts_lightweight_shares_from_compact_lltf_acks() -> None:
    motion = LightweightDetector(enable_hampel=False)
    presence = PresenceDetector()
    for i in range(60):
        for j in range(50):
            # Only the two live edge tones vary. The detector view extends them
            # to the outer selected bins, while packet gain alternates.
            gain = 1 + j % 2
            edge = 36 + 4 * (i % 3) + (i % 5 if j % 2 else 0)
            packet = bytearray([0, 20 * gain] * 53)
            packet[1] = packet[-1] = edge * gain
            packet[53] = 0  # DC
            raw, _, _ = normalize_ht20_csi_payload(packet)
            motion.process_packet(prepare_ht20_detector_input(raw, lltf=True))
            context = motion._aggregated_context
            shares = presence.amplitude_shares(context._amplitude_buffer[:context._amplitude_count])
            assert shares is not None
            presence.process(i * 500_000 + j * 10_000, *shares)
    presence.advance(30_000_000)
    assert presence.warmup_s == 0
    assert presence.presence is True


def test_presence_countdown_clears_on_silence_and_restarts_at_first_packet() -> None:
    detector = PresenceDetector()
    detector.advance(0)
    assert detector.warmup_s == 0
    for i in range(3):
        _presence_bin(detector, i)
    assert detector.warmup_s == 29
    detector.advance(2_360_000)  # One second since the last packet.
    assert detector.warmup_s == 0
    detector.process(2_370_000, 0.25, 0.25)
    assert detector.warmup_s == 30


@pytest.mark.parametrize("stop", ["idle", "gap", "nonfinite", "negative"])
def test_presence_invalidates_on_lost_or_invalid_input(stop: str) -> None:
    detector = PresenceDetector()
    for i in range(60):
        _presence_bin(detector, i)
    detector.advance(30_000_000)
    assert detector.known
    if stop == "idle":
        detector.advance(30_500_000)
        assert detector.warmup_s == 0
    elif stop == "gap":
        detector.process(30_900_000, 0.25, 0.25)  # 1 s after the last packet
        assert detector.warmup_s == 30
    else:
        detector.process(30_010_000, float("nan") if stop == "nonfinite" else -0.1, 0.25)
    assert detector.score is None and detector.presence is None


def test_presence_zero_noise_invalidates_a_previous_verdict() -> None:
    detector = PresenceDetector()
    for i in range(60):
        _presence_bin(detector, i)
    detector.advance(30_000_000)
    assert detector.known
    for i in range(60, 120):
        for j in range(10):
            detector.process(i * 500_000 + j * 40_000, 0.25 + (i % 2) / 16, 0.25)
    detector.advance(60_000_000)
    assert not detector.known and detector.presence is None
    assert detector.warmup_s == 0


def _share_bin(detector: PresenceDetector, index: int, low: float, high: float) -> None:
    for j in range(10):
        noise = (1 if j % 2 == 0 else -1) * (1 + index % 5) / 1024
        detector.process(index * 500_000 + j * 40_000, 0.5 + low + noise, 0.25 + high - noise)
    detector.advance((index + 1) * 500_000)


def _tone_bin(detector: PresenceDetector, index: int, first: int, second: int,
              *, broadband: bool = False, weak: bool = False) -> None:
    """Supply measured means for two independent profiles and alternating packet noise."""
    phase = math.tau * index / 120
    if broadband:
        # Fixed pseudo-random fixture shared with the host C++ test.
        x = ((index + 1) * 2654435761) & 0xFFFFFFFF
        a = ((x ^ (x >> 13)) % 101 - 50) / 50
        b = ((x ^ (x >> 7)) % 113 - 56) / 56
    else:
        a = math.sin(first * phase)
        b = 0.8 * math.sin(second * phase)
    scale = 0.001 if weak else 0.0625
    _share_bin(detector, index, scale * a, scale * b)


@pytest.mark.parametrize(("first", "second", "rates"), [
    (12, 0, (12, 0)), (8, 0, (8, 0)), (0, 36, (36, 0)), (6, 0, (0, 0)), (38, 0, (0, 0)),
    # Separation of two, three, and four bins.
    (12, 16, (12, 0)), (12, 18, (12, 18)), (12, 20, (12, 20)),
    # Harmonic offsets from -2 through +2 bins, starting with the 12/20 pair above.
    (12, 22, (12, 0)), (12, 24, (12, 0)), (12, 26, (12, 0)), (12, 28, (12, 28)),
    # A stronger third harmonic still yields to the fundamental.
    (26, 10, (26, 10)), (28, 10, (10, 0)), (30, 10, (10, 0)), (32, 10, (10, 0)), (34, 10, (34, 10)),
    (8, 28, (8, 28)), (8, 30, (8, 0)), (8, 32, (8, 0)), (8, 34, (8, 0)), (8, 36, (8, 36)),
])
def test_presence_anonymous_spectral_peaks(first: int, second: int, rates: tuple[int, int]) -> None:
    detector = PresenceDetector()
    for i in range(60):
        _tone_bin(detector, i, first, second)
        assert detector.sequence == i + 1
        if i < 59:
            assert not detector.wave_valid and detector.wave == 0.0
            assert detector.wave_filtered == 0.0
            assert detector.rate(0) == detector.rate(1) == 0.0
    assert detector.presence and detector.wave_valid
    assert (detector.rate(0), detector.rate(1)) == rates
    assert detector.rate(2) == 0.0
    detector.reset()
    assert detector.sequence == 0 and not detector.wave_valid and detector.rate(0) == 0.0
    assert detector.wave_filtered == 0.0


@pytest.mark.parametrize(("secondary", "limit", "neighbor"), [
    (False, 0.22, 0.15), (False, 0.35, 0.0),
    (True, 0.14, 0.125), (True, 0.25, 0.0),
])
def test_presence_peak_power_limits(secondary: bool, limit: float, neighbor: float) -> None:
    # A neighbor satisfies the three-bin minimum while we vary the center.
    # With no neighbor the center supplies the entire three-bin power.
    power = [0.0] * 20
    power[8] = neighbor
    if secondary:
        power[14] = 0.4
    for level in (math.nextafter(limit, 0.0), limit, math.nextafter(limit, 1.0)):
        power[9] = level
        rate = 18 if level >= limit else 0
        assert PresenceDetector._select_peaks(power, 1.0) == ((28, rate) if secondary else (rate, 0))


def test_presence_rejects_negligible_spectral_power() -> None:
    limit = 1e-15
    for total in (math.nextafter(limit, 0.0), limit, math.nextafter(limit, 1.0)):
        power = [0.0] * 20
        power[9] = total
        assert PresenceDetector._select_peaks(power, total) == (18 if total > limit else 0, 0)


def test_presence_wave_is_measured_each_bin_and_clears_on_missing_input() -> None:
    detector = PresenceDetector()
    for i in range(60):
        _tone_bin(detector, i, 12, 18)
    assert detector.wave == pytest.approx(-0.20737602, abs=1e-5)
    assert detector.wave_filtered == pytest.approx(0.05455466, abs=1e-5)
    score = detector.score
    _tone_bin(detector, 60, 12, 18)
    assert detector.wave == pytest.approx(0.07192262, abs=1e-5)
    assert detector.wave_filtered == pytest.approx(0.31354044, abs=1e-5)
    assert detector.score == score
    detector.advance(31_000_000)
    assert not detector.wave_valid and detector.wave == 0.0
    assert detector.wave_filtered == 0.0
    assert detector.rate(0) == detector.rate(1) == 0.0


def test_presence_wave_aligns_opposing_shares_only_during_continuous_input() -> None:
    reference, mirrored = PresenceDetector(), PresenceDetector()
    # Alternate the dominant share. Only the second detector sees it in antiphase.
    for i in range(240):
        tone = math.sin(math.tau * i / 10) / 16
        low, high = (tone, 0.75 * tone) if i // 60 % 2 == 0 else (0.875 * tone, tone)
        _share_bin(reference, i, low, high)
        _share_bin(mirrored, i, low, -high)
        if i < 59:
            continue
        assert reference.wave_valid and mirrored.wave_valid
        assert mirrored.wave == pytest.approx(reference.wave, abs=1e-5)
        assert mirrored.wave_filtered == pytest.approx(reference.wave_filtered, abs=1e-5)
        assert (mirrored.rate(0), mirrored.rate(1)) == (12, 0)
        if (i + 1) % 60 == 0:
            assert reference.wave == pytest.approx(-0.20737602, abs=1e-5)
            assert reference.wave_filtered == pytest.approx(0.05455466, abs=1e-5)

    # After an OFF verdict the high share starts a new trace in its own orientation.
    for i in range(240, 300):
        _share_bin(mirrored, i, 0.0, 0.0)
    assert mirrored.presence is False
    for i in range(300, 360):
        _share_bin(mirrored, i, 0.0, -math.sin(math.tau * i / 10) / 16)
    assert mirrored.wave == pytest.approx(0.20737602, abs=1e-5)
    assert mirrored.wave_filtered == pytest.approx(-0.05455466, abs=1e-5)


@pytest.mark.parametrize("weak", [True, False])
def test_presence_rejects_rates_for_background_and_broadband_motion(weak: bool) -> None:
    detector = PresenceDetector()
    for i in range(60):
        _tone_bin(detector, i, 12, 18, broadband=not weak, weak=weak)
    assert detector.known and detector.presence != weak
    assert detector.wave_valid != weak and -1 <= detector.wave <= 1
    assert -1 <= detector.wave_filtered <= 1
    assert detector.rate(0) == detector.rate(1) == 0.0


@pytest.mark.parametrize(("direct", "aggregated"), [(12, 0), (0, 18), (2, 0), (0, 52)])
def test_presence_filters_the_selected_profile_before_display_scaling(direct: int, aggregated: int) -> None:
    detector = PresenceDetector()
    raw = filtered = 0.0
    for i in range(120):
        _tone_bin(detector, i, direct, aggregated)
        if i >= 60:
            assert detector.wave_valid
            raw += detector.wave**2
            filtered += detector.wave_filtered**2
    ratio = math.sqrt(filtered / raw)
    if max(direct, aggregated) in (12, 18):
        assert 0.9 < ratio < 1.1
    else:
        assert ratio < 0.1


def test_presence_filtered_wave_clears_when_the_score_falls_below_threshold() -> None:
    detector = PresenceDetector()
    for i in range(60):
        _tone_bin(detector, i, 12, 18)
    assert detector.presence and detector.wave_filtered != 0.0
    for i in range(60, 120):
        _tone_bin(detector, i, 0, 0, weak=True)
    assert detector.presence is False
    assert not detector.wave_valid and detector.wave_filtered == 0.0
    assert detector.rate(0) == detector.rate(1) == 0.0
