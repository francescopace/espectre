# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Contracts for the host-only feature candidates used by ML training."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, "src/python/micro_espectre")

from csi_features import ALL_FEATURES
from tools.lib.ml_training import (
    export,
    feature_cache,
)
from tools.lib.candidate_features import CANDIDATE_FEATURES, candidate_values
from tools.lib.temporal_csi_sampler import UINT32_MODULUS
from tools.lib.host_feature_trackers import (
    AmplitudeProfileTracker,
    FineChannelShapeTrajectoryTracker,
    HT20_LIVE_BINS,
    PHASE_COHERENCE_FEATURES,
    PhaseCoherenceTracker,
    PhaseStepTracker,
)


def test_host_candidates_stay_out_of_the_runtime_surface() -> None:
    assert set(CANDIDATE_FEATURES).isdisjoint(ALL_FEATURES)
    for feature_name in (
        "chan_shape_coherent_innovation_contrast",
        "chan_shape_coherent_displacement_ratio",
        "chan_shape_intraband_innovation_energy",
        "chan_shape_subband_rank_gap",
        "chan_shape_scale_curvature",
        "chan_freq_coh_curve_std",
    ):
        with pytest.raises(ValueError, match=r"no C\+\+ extractor id"):
            export.resolve_cpp_feature_ids([feature_name])
    assert export.resolve_cpp_feature_ids(
        ["chan_shape_spread_subband"]
    ) == [48]
    assert export.resolve_cpp_feature_ids(
        ["chan_shape_subband_kendall_lag_excess"]
    ) == [49]


def test_subband_rank_tracking_is_enabled_only_for_the_candidate() -> None:
    production = feature_cache.StreamingFeatureExtractor(
        ["chan_shape_spread_subband"]
    )
    candidate = feature_cache.StreamingFeatureExtractor(
        ["chan_shape_subband_rank_gap"]
    )

    assert production.shape_trajectory_tracker is None
    assert production.production_extractor.shape_trajectory_tracker is not None
    assert candidate.shape_trajectory_tracker.track_subband_rank_gap


def test_promoted_subband_kendall_tracking_uses_production_extractor() -> None:
    production = feature_cache.StreamingFeatureExtractor(
        ["chan_shape_spread_subband"]
    )
    candidate = feature_cache.StreamingFeatureExtractor(
        ["chan_shape_subband_kendall_lag_excess"]
    )

    assert production.shape_trajectory_tracker is None
    assert candidate.shape_trajectory_tracker is None
    assert production.production_extractor.shape_trajectory_tracker is not None
    assert candidate.production_extractor.shape_trajectory_tracker is not None


def test_turbulence_candidates_match_their_definitions() -> None:
    series = np.asarray([1.0, 2.0, 4.0, 8.0, 7.0, 3.0])
    names = [
        "turb_cv",
        "turb_mad_over_mean",
        "turb_p05_over_mean",
        "turb_max_over_mean",
        "turb_min_over_mean",
        "turb_range_over_mean",
        "turb_peak_over_mad",
        "waveform_length_over_mean",
        "turb_skewness",
    ]
    values = candidate_values(names, turbulence_series=series)
    mean = float(np.mean(series))
    median = float(np.median(series))
    mad = float(np.median(np.abs(series - median)))
    std = float(np.std(series))

    assert values["turb_cv"] == pytest.approx(std / mean)
    assert values["turb_mad_over_mean"] == pytest.approx(mad / mean)
    assert values["turb_p05_over_mean"] == pytest.approx(
        np.percentile(series, 5) / mean
    )
    assert values["turb_max_over_mean"] == pytest.approx(np.max(series) / mean)
    assert values["turb_min_over_mean"] == pytest.approx(np.min(series) / mean)
    assert values["turb_range_over_mean"] == pytest.approx(
        (np.max(series) - np.min(series)) / mean
    )
    assert values["turb_peak_over_mad"] == pytest.approx(
        (np.max(series) - mean) / mad
    )
    assert values["waveform_length_over_mean"] == pytest.approx(
        np.mean(np.abs(np.diff(series))) / mean
    )
    assert values["turb_skewness"] == pytest.approx(
        np.mean((series - mean) ** 3) / std**3
    )


def test_amplitude_profile_candidates_ignore_packet_gain() -> None:
    baseline = AmplitudeProfileTracker(window_size=8)
    gained = AmplitudeProfileTracker(window_size=8)
    profiles = [
        np.asarray([2.0 + index + tone for tone in range(12)])
        for index in range(8)
    ]
    for index, profile in enumerate(profiles):
        baseline.process_amplitudes(profile, profile)
        gain = (1.0, 2.0, 0.5, 3.0)[index % 4]
        gained.process_amplitudes(profile * gain, profile * gain)

    assert gained.adjacent_amplitude_correlation() == pytest.approx(
        baseline.adjacent_amplitude_correlation(),
        abs=1e-12,
    )
    assert gained.tone_detrended_aggregated_iqr() == pytest.approx(
        baseline.tone_detrended_aggregated_iqr(),
        abs=1e-12,
    )


def test_coherent_displacement_requires_persistent_low_mode_changes() -> None:
    name = "chan_shape_coherent_displacement_ratio"

    def evaluate(positions, mode=1, indices=None):
        modes = np.zeros((len(positions), 8))
        modes[:, mode] = positions
        indices = range(len(positions)) if indices is None else indices
        path = list(zip(indices, modes, strict=True))
        tracker = SimpleNamespace(_binned_path=lambda: path)
        return candidate_values([name], shape_trajectory_tracker=tracker)[name]

    assert evaluate([0, 1, 2, 3]) == pytest.approx(1.0)
    assert evaluate([0, 1, 0, 1]) == 0.0
    assert evaluate([0, 1, 2, 3], mode=5) == 0.0
    assert evaluate([1, 1, 1, 1]) == 0.0
    assert evaluate([0, 1, 2, 3], indices=[0, 1, 3, 4]) == 0.0


def test_fine_trajectory_ignores_packet_gain_and_resets() -> None:
    name = "chan_shape_intraband_innovation_energy"
    baseline = FineChannelShapeTrajectoryTracker()
    gained = FineChannelShapeTrajectoryTracker()
    observed = []
    for index in range(24):
        raw = np.zeros(128, dtype=np.int8)
        for tone, subcarrier in enumerate(HT20_LIVE_BINS):
            raw[2 * subcarrier + 1] = round(
                20 + 6 * np.sin(index * .5) * np.cos((tone % 7 + .5) * np.pi / 7)
            )
        baseline.process_packet(raw, index * 80_000)
        gained.process_packet(raw * (2 if index % 2 else 1), index * 80_000)
        left = candidate_values([name], fine_shape_trajectory_tracker=baseline)[name]
        right = candidate_values([name], fine_shape_trajectory_tracker=gained)[name]
        assert right == pytest.approx(left, abs=1e-12)
        observed.append(left)
    assert max(observed) > 0
    baseline.reset()
    assert candidate_values([name], fine_shape_trajectory_tracker=baseline)[name] == 0


def test_phase_steps_cancel_packet_gain_rotation_and_linear_phase() -> None:
    rng = np.random.default_rng(20261212)
    tone = np.arange(64) - 32
    clean = PhaseStepTracker(1_000_000)
    transformed = PhaseStepTracker(1_000_000)
    for i in range(111):
        z = np.exp(1j * (0.03 * i * np.cos(tone / 5) + rng.normal(0, 0.02, 64)))
        gain = 2 ** rng.uniform(-2, 2)
        rotation = rng.uniform(-np.pi, np.pi) + rng.uniform(-0.2, 0.2) * tone
        for tracker, channel in ((clean, z), (transformed, gain * z * np.exp(1j * rotation))):
            iq = np.column_stack((channel.imag, channel.real)).ravel()
            tracker.process_packet(iq, i * 10_000)
        assert transformed.step == pytest.approx(clean.step, abs=1e-10)
        assert transformed.normalized == pytest.approx(clean.normalized, abs=1e-10)
    assert clean.step > 0
    assert clean.normalized > 0


def test_phase_coherence_cancels_packet_gain_rotation_and_linear_phase() -> None:
    rng = np.random.default_rng(20261212)
    tone = np.arange(64) - 32
    clean = PhaseCoherenceTracker(1_000_000, include_steps=True)
    transformed = PhaseCoherenceTracker(1_000_000)
    steps = PhaseStepTracker(1_000_000)
    for i in range(121):
        amplitude = 1 + 0.3 * np.sin(tone / 3 + i / 30)
        z = amplitude * np.exp(1j * (0.03 * i * np.cos(tone / 5) + rng.normal(0, 0.02, 64)))
        gain = 2 ** rng.uniform(-2, 2)
        rotation = rng.uniform(-np.pi, np.pi) + rng.uniform(-0.2, 0.2) * tone
        for tracker, channel in ((clean, z), (steps, z), (transformed, gain * z * np.exp(1j * rotation))):
            iq = np.column_stack((channel.imag, channel.real)).ravel()
            tracker.process_packet(iq, i * 10_000)
        assert transformed.values == pytest.approx(clean.values, abs=1e-10)
        expected = clean.values["phase_spatial_coherence"] * max(
            0.0, clean.values["phase_split_consistency"]
        )
        assert clean.values["phase_spatial_consistency"] == pytest.approx(expected)
        assert clean.step == steps.step
        assert clean.normalized == steps.normalized
    assert all(abs(clean.values[name]) > 1e-6 for name in PHASE_COHERENCE_FEATURES)


def test_spatial_consistency_rejects_smooth_opposing_phase_changes() -> None:
    tracker = PhaseCoherenceTracker(1_000_000)
    n = len(HT20_LIVE_BINS)
    shape = np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
    # Changes are smooth across tones but point in opposite directions in each half.
    for i, displacement in enumerate((0.0, 0.0, 0.3, -0.1, 0.0)):
        channel = np.ones(64, dtype=complex)
        channel[list(HT20_LIVE_BINS)] = np.exp(1j * displacement * shape)
        iq = np.column_stack((channel.imag, channel.real)).ravel()
        tracker.process_packet(iq, i * tracker.BIN_US // 2)
    assert tracker.values["phase_spatial_coherence"] == pytest.approx(1.0)
    assert tracker.values["phase_split_consistency"] == pytest.approx(-1.0)
    assert tracker.values["phase_spatial_consistency"] == 0.0


def test_phase_coupling_ignores_roundoff_in_constant_amplitude() -> None:
    tracker = PhaseCoherenceTracker(1_000_000)
    for i, gain in enumerate(np.random.default_rng(42).uniform(0.1, 10, 101)):
        # Both phasors have magnitude five. Only the phase pattern changes.
        z = np.where(np.arange(64) % (2 + (i // 10) % 9), 5, 3 + 4j)
        iq = np.column_stack((z.imag, z.real)).ravel()
        tracker.process_packet(iq * gain, i * 10_000)
        assert tracker.values["phase_amplitude_coupling"] == 0


def test_phase_coherence_uses_disjoint_closed_bins_and_forgets_gaps() -> None:
    tracker = PhaseCoherenceTracker(1_000_000)
    shape = np.cos(2 * np.pi * (np.arange(56) + 0.5) / 56)
    for index, displacement in enumerate((0.0, 0.1, 0.2, 0.1, 0.0)):
        channel = np.ones(64, dtype=complex)
        channel[list(HT20_LIVE_BINS)] = np.exp(1j * displacement * shape)
        iq = np.column_stack((channel.imag, channel.real)).ravel()
        for offset in (0, 50_000):
            tracker.process_packet(iq, index * tracker.BIN_US + offset)
        if index < 4:
            assert tracker.values["phase_temporal_coherence"] == 0
    # The first and third increments point in opposite directions.
    assert tracker.values["phase_temporal_coherence"] == pytest.approx(-1)
    assert tracker.values["phase_split_consistency"] == pytest.approx(1)
    assert tracker.values["phase_spatial_coherence"] == pytest.approx(1)
    assert tracker.values["phase_amplitude_coupling"] == 0
    tracker.process_packet(iq, 2_000_000)
    assert tracker.values == dict.fromkeys(PHASE_COHERENCE_FEATURES, 0.0)


@pytest.mark.parametrize("start", [0, UINT32_MODULUS - PhaseStepTracker.BIN_US])
def test_phase_steps_only_use_adjacent_closed_bins(start) -> None:
    tracker = PhaseStepTracker(1_000_000)
    first = np.tile([0, 12], 64)
    second = first.copy()
    second[::4] = 4
    tracker.process_packet(first, start)
    tracker.process_packet(second, (start + tracker.BIN_US) % UINT32_MODULUS)
    assert tracker.step == 0
    tracker.process_packet(first, (start + 2 * tracker.BIN_US) % UINT32_MODULUS)
    assert tracker.step > 0
    assert tracker.normalized == 0  # No within-bin dispersion estimate.
    tracker.process_packet(second, 2_000_000)
    tracker.process_packet(first, 2_000_000 + tracker.BIN_US)
    assert tracker.step == 0
    assert tracker.normalized == 0


def test_streaming_extractor_evaluates_every_host_candidate() -> None:
    extractor = feature_cache.StreamingFeatureExtractor(
        CANDIDATE_FEATURES,
        window_packets=12,
        packet_interval_us=80_000,
    )
    values = None
    for packet_index in range(16):
        raw = np.zeros(128, dtype=np.int8)
        for subcarrier in range(64):
            raw[2 * subcarrier] = (
                (3 * subcarrier + packet_index) % 41
            ) - 20
            raw[2 * subcarrier + 1] = (
                (5 * subcarrier + 2 * packet_index) % 47
            ) - 23
        packet = {
            "csi_data": raw,
            "seq_num": packet_index,
            "device_ticks_us": packet_index * 80_000,
        }
        values = extractor.process_packet(raw, packet=packet)

    assert values is not None
    assert len(values) == len(CANDIDATE_FEATURES)
    assert np.all(np.isfinite(np.asarray(values, dtype=np.float64)))
