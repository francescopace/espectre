# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Frozen C5 occupancy experiment. Host replay only, without calibration or fitting."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from micro_espectre.config import DEFAULT_SUBCARRIERS
from micro_espectre.detector_interface import MotionState
from tools.lib.high_accuracy_detector import HighAccuracyDetector
from tools.lib.ml_feature_trackers import HT20_LIVE_BINS
from tools.lib.presence_detector import PresenceDetector
from tools.lib.runtime_policy import RuntimeMotionPolicy
from tools.lib.temporal_csi_sampler import SPACING_HALF_SLOT, minimum_valid_slots
from tools.lib.temporal_replay import TemporalReplayController, apply_temporal_admission


@dataclass(frozen=True)
class Parameters:
    """Change the experiment identifier before evaluating a different rule."""

    identifier: str = "c5-presence-20261222"
    motion_threshold: float = 0.5
    motion_interval_ms: int = 250
    motion_on_hits: int = 4
    motion_off_hits: int = 3
    hampel_window: int = 7
    hampel_threshold: float = 5.0
    periodic_history: int = 24
    periodic_hits: int = 3
    motion_seconds: int = 120
    initial_seconds: int = 60
    anchor_score: float = 16.0
    anchor_seconds: int = 60
    spatial_agreement: float = 0.85
    spatial_peak: float = 0.05
    entry_history: int = 12
    min_rms: float = 0.005
    min_peak: float = 0.10
    min_recurrence: float = 0.10
    step_floor: float = 1.25
    large_step: float = 4.0
    edge_cpm: int = 8
    edge_recurrence: float = 0.05


FROZEN = Parameters()
BIN_US = PresenceDetector.BIN_US
WINDOW_US = BIN_US * PresenceDetector.WINDOW_BINS
STRIDE_US = BIN_US * PresenceDetector.STRIDE_BINS
ADJACENT = np.flatnonzero(np.diff(HT20_LIVE_BINS) == 1)


def spatial_features(iq, times):
    """Use the same half-open 30 s as the detector. Exclude the DC gap."""
    x = iq.reshape(-1, 64, 2)[:, HT20_LIVE_BINS, :].astype(float)
    amplitudes = np.linalg.norm(x, axis=2)
    norm = np.linalg.norm(amplitudes, axis=1, keepdims=True)
    bounds = np.searchsorted(times, np.arange(0, WINDOW_US + 1, BIN_US))
    counts = np.diff(bounds)[:, None]
    if np.any(norm == 0) or counts.min() < PresenceDetector.MIN_PACKETS:
        raise ValueError("Invalid spatial window")
    means = np.add.reduceat(amplitudes / norm, bounds[:-1], axis=0) / counts
    centered = means - means.mean(axis=0)
    power = np.sum(centered**2, axis=1)
    adjacent = (centered[:, ADJACENT + 1] * centered[:, ADJACENT]).sum()
    agreement = adjacent / power.sum() if power.sum() else 0.0
    return agreement, np.sqrt(power.max()), np.sqrt(power.mean())


def motion_admissions(rx, iq, *, ht40_sums=False):
    """Yield selection, release index, readiness, and motion at evaluation times.

    Both frozen C5 experiments use the same sampler and High Accuracy policy.
    A final selection without a release can close a CSI bin but cannot emit motion.
    """
    sampler = TemporalReplayController(100, 1000)
    sampler.sampler.set_spacing(SPACING_HALF_SLOT)
    motion = HighAccuracyDetector(
        window_size=100,
        threshold=FROZEN.motion_threshold,
        enable_lowpass=False,
        enable_hampel=True,
        hampel_window=FROZEN.hampel_window,
        hampel_threshold=FROZEN.hampel_threshold,
    )
    motion.set_minimum_valid_samples(minimum_valid_slots(100))
    process = motion.process_ht40_sums if ht40_sums else motion.process_packet
    policy = RuntimeMotionPolicy(
        evaluation_interval_ms=FROZEN.motion_interval_ms,
        motion_on_hits=FROZEN.motion_on_hits,
        motion_off_hits=FROZEN.motion_off_hits,
        segmentation_window_size_ms=1000,
    )
    for release, stamp in enumerate(rx):
        item = sampler.admit({"wifi_rx_ts_us": int(stamp)})
        if item is None:
            continue
        if item.reset_required:
            policy.reset()
        apply_temporal_admission(motion, item)
        packet = iq[item.packet_index]
        process(
            packet if ht40_sums else packet.tobytes(),
            DEFAULT_SUBCARRIERS,
            timestamp_us=item.timestamp_us,
        )
        ready, moving = False, None
        if policy.note_evaluation_tick(elapsed_us=item.coverage_us):
            output = motion.update_state()
            ready = motion.is_ready()
            state, _ = policy.apply_state(output["state"], ready=ready)
            moving = state == MotionState.MOTION
        yield item, release, ready, moving
    item = sampler.finish()
    if item is not None:
        yield item, None, False, None


class PresenceCandidate:
    """Causal decisions from one uninterrupted C5 stream, independent of labels."""

    def __init__(self, channel, times, iq, first):
        self.channel = channel
        self.times = times
        self.iq = iq
        self.first = first
        self.samples = deque()
        self.transitions = deque()
        self.motion = False
        self.motion_end = None
        self.previous_end = None
        self.periods = deque(maxlen=FROZEN.periodic_history)
        self.recent = deque(maxlen=FROZEN.entry_history)
        self.anchor = None
        self.present = False

    def admissions(self, rx):
        """Share packet selection. Time motion by release, CSI by selected packet."""
        active = False
        for item, release, _, moving in motion_admissions(rx, self.iq[self.first :]):
            index = self.first + item.packet_index
            if release is not None and item.reset_required:
                self.transitions.append((int(self.times[index]), None))
                active = False
            self.samples.append(index)
            if moving is not None and moving != active:
                active = moving
                self.transitions.append((int(self.times[self.first + release]), active))
            yield item

    def _motion_at(self, end):
        # The replay batches packet profiles. Never consult a future transition.
        while self.transitions and self.transitions[0][0] <= end:
            stamp, state = self.transitions.popleft()
            if state is None:
                self.motion_end = self.previous_end = None
            elif not state:
                self.motion_end = stamp
            self.motion = bool(state)
        return self.motion or (
            self.motion_end is not None
            and end - self.motion_end < FROZEN.motion_seconds * 1_000_000
        )

    def _spatial(self, end):
        indices = np.fromiter(self.samples, dtype=np.intp)
        indices = indices[self.times[indices] < end]
        return spatial_features(
            self.iq[indices], self.times[indices] - (end - WINDOW_US)
        )

    def _entry_check(self, features, rms):
        weak = features["score"] < PresenceDetector.STRONG_THRESHOLD
        if weak and rms < FROZEN.min_rms:
            return "dispersion"
        if len(self.recent) < FROZEN.entry_history:
            return ""
        peak, repeat, step = (sum(x) / len(x) for x in zip(*self.recent, strict=True))
        if (weak or not features["band_only"]) and step > FROZEN.step_floor:
            if peak < FROZEN.min_peak and repeat < FROZEN.min_recurrence:
                return "spectrum"
        if weak and step > FROZEN.large_step:
            return "step"
        if (
            weak
            and features["peak_cpm"] == FROZEN.edge_cpm
            and repeat < FROZEN.edge_recurrence
            and step > FROZEN.step_floor
        ):
            return "edge"
        return ""

    def evaluate(self, end, features):
        while self.samples and self.times[self.samples[0]] < end - WINDOW_US:
            self.samples.popleft()
        motion = self._motion_at(end)
        if self.previous_end is None or end != self.previous_end + STRIDE_US:
            self.periods.clear()
            self.recent.clear()
            self.present = False
            self.anchor = None
            self.start = end - WINDOW_US
        self.previous_end = end
        initial = end - self.start <= FROZEN.initial_seconds * 1_000_000
        support = motion or sum(self.periods) >= FROZEN.periodic_hits
        # Periodicity excludes the current vote. Entry statistics include it.
        self.periods.append(features["periodic"])
        # An undefined noise ratio cannot corroborate a change in this history.
        step = features["step_ratio"]
        self.recent.append(
            (
                features["peak_fraction"],
                features["recurrence"],
                float("nan") if step is None else step,
            )
        )
        score = features["score"]
        strong = score > FROZEN.anchor_score
        spatial_check = strong and self.channel <= 14 and not features["periodic"]
        rms = agreement = peak = None
        if (
            not initial
            and not support
            and (
                spatial_check
                or (
                    not self.present
                    and features["band_only"]
                    and score < PresenceDetector.STRONG_THRESHOLD
                )
            )
        ):
            agreement, peak, rms = self._spatial(end)
        reject = (
            spatial_check
            and not initial
            and not support
            and agreement < FROZEN.spatial_agreement
            and peak < FROZEN.spatial_peak
        )
        if strong and not reject:
            self.anchor = end
        backed = (
            self.anchor is not None
            and end - self.anchor <= FROZEN.anchor_seconds * 1_000_000
        )
        energy = score > PresenceDetector.STRONG_THRESHOLD and (
            initial or backed or support
        )
        prior = (
            bool(
                features["band_only"] or (features["weak_motion"] and support) or energy
            )
            and not reject
        )
        reason = "spatial" if reject else ""
        if prior and not self.present and not initial and not support:
            reason = self._entry_check(features, rms)
        self.present = prior and not reason
        return dict(
            motion120=int(motion),
            support=int(support),
            amp_smooth=agreement,
            amp_max=peak,
            centered=rms,
            prior=int(prior),
            candidate=int(self.present),
            veto=reason,
        )
