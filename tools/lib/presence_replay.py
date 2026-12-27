# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Packet-to-bin replay for the offline C5 presence experiments."""

import numpy as np

from micro_espectre.config import DEFAULT_SUBCARRIERS

from .clocked_presence import Clocked
from .frozen_presence import motion_admissions
from .lightweight_detector import LightweightDetector
from .ml_feature_trackers import HT20_LIVE_BINS
from .presence_detector import PresenceDetector

BIN_US = PresenceDetector.BIN_US
STRIDE = PresenceDetector.STRIDE_BINS
TICK_US = BIN_US * STRIDE
_AMPLITUDE_PLAN, _ = LightweightDetector._build_amplitude_plan(DEFAULT_SUBCARRIERS)


def neighborhood_amplitudes(z):
    """Apply the Lightweight five-tone plan to packets of 64 signed I/Q pairs."""
    return _neighborhood_means(np.hypot(z[:, :, 0], z[:, :, 1]))


def _neighborhood_means(amp):
    return np.column_stack(
        [
            (
                amp[:, [j // 2 for j in neighbors]].sum(1)
                + (amp[:, c // 2] if include else 0)
            )
            / count
            for c, neighbors, count, include in _AMPLITUDE_PLAN
        ]
    )


def _validate(t, rx, iq):
    """Reject ambiguous clocks. Ordinary uint32 wrap and duplicate RX are allowed."""
    if (
        t.ndim != 1
        or rx.shape != t.shape
        or iq.shape != (len(t), 128)
        or t.dtype.kind not in "iu"
        or rx.dtype.kind not in "iu"
        or iq.dtype != np.int8
    ):
        raise ValueError("Expected aligned packet clocks and signed detector-layout IQ")
    if len(t) and (t[0] < 0 or np.any(t[1:] <= t[:-1]) or int(t[-1]) >= (1 << 63)):
        raise ValueError("Ambiguous device clock")
    delta = np.diff(rx.astype(np.int64)) % (1 << 32)
    if np.any(rx < 0) or np.any(rx > (1 << 32) - 1) or np.any(delta >= (1 << 31)):
        raise ValueError("Ambiguous RX clock")


def _features(iq):
    """Form twelve amplitude shares, three cosine projections, and a phase closure."""
    tones = np.array(HT20_LIVE_BINS) - 32
    adj = np.flatnonzero(np.diff(tones) == 1)
    basis = np.cos(
        np.pi * (np.arange(56) + 0.5)[:, None] * np.arange(1, 4) / 56
    ) * np.sqrt(2 / 56)
    z = iq.astype(np.float64).reshape(-1, 64, 2)
    amplitudes = np.hypot(z[:, :, 0], z[:, :, 1])
    wide = _neighborhood_means(amplitudes)
    # Reject clipped and weak tones before removing the adjacent-tone phase slope.
    raw = z[:, tones + 32, :]
    u = raw[:, :, 1] + 1j * raw[:, :, 0]
    mag = amplitudes[:, HT20_LIVE_BINS]
    norm = np.linalg.norm(mag, axis=1, keepdims=True)
    good = (
        (abs(raw).max(2) < 127)
        & (mag > 0)
        & (mag >= (0.1 - 1e-12) * norm / np.sqrt(len(tones)))
    )
    h = np.where(good, u, 0)
    slope = np.angle(np.sum(h[:, adj + 1] * h[:, adj].conj(), axis=1))
    u = h * np.exp(-1j * slope[:, None] * tones)

    def unit(v):
        return v / np.maximum(np.abs(v), 1e-12)

    # The outer-band phase sum minus twice the center phase cancels common rotation.
    left, center, right = [unit(part.sum(1)) for part in np.split(u, [18, 38], axis=1)]
    closure = left * right * center.conj() ** 2
    # Zero packet power marks the entire bin unavailable, never a zero feature.
    with np.errstate(divide="ignore", invalid="ignore"):
        v = wide / wide.sum(1, keepdims=True)
        return np.column_stack((v, (mag / norm) @ basis, closure.real, closure.imag))


def _bins(times, iq, indices, ticks, *, feature_fn=_features):
    """Pair alternating admissions within each half-open 500 ms interval."""
    edges = np.arange(ticks * STRIDE + 1) * BIN_US
    cuts = np.searchsorted(times, edges)
    counts = np.diff(cuts)
    valid = (counts >= PresenceDetector.MIN_PACKETS) & (edges[1:] <= times[-1])
    sums = np.zeros((len(counts), 2, 17))
    # Bound packet-level temporaries even for continuous night recordings.
    for first in range(0, cuts[-1], 4096):
        part = slice(first, min(first + 4096, cuts[-1]))
        bins = times[part] // BIN_US
        parity = (np.arange(part.start, part.stop) - cuts[bins]) % 2
        np.add.at(sums, (bins, parity), feature_fn(iq[indices[part]]))

    # Interleaved means give an estimate of noise on the scale of the full mean.
    pairs = sums[valid]
    count = counts[valid, None]
    even, odd = (count + 1) // 2, count // 2
    result = np.full_like(sums, np.nan)
    result[valid, 0] = pairs.sum(1) / count
    result[valid, 1] = (
        (pairs[:, 0] / even - pairs[:, 1] / odd) * np.sqrt(even * odd) / count
    )
    return result.reshape(ticks, STRIDE, 2, 17)


def _verdict(tick, ready):
    # A missing motion evaluation cannot confirm an empty room.
    if tick.on:
        return "on"
    return "off" if tick.on is False and ready else "unknown"


def replay_clocked(t, rx, iq, band, *, c5_vht20=False, c5_ht20=False):
    """Replay one continuous C5 link on its device clock, without labels.

    Use release times for High Accuracy motion and selected packet times for
    CSI. Do not shift the grid after a hole or pad the final partial group.
    """
    _validate(t, rx, iq)
    detector = Clocked(band, c5_vht20=c5_vht20, c5_ht20=c5_ht20)
    # Keep the frozen control on identical admissions and motion release times.
    historical = Clocked(band) if c5_vht20 or c5_ht20 else None
    t = t.astype(np.int64, copy=False)
    indices = []
    for item, release, ready, moving in motion_admissions(rx, iq):
        if not indices:
            origin = t[item.packet_index]
            ticks = int((t[-1] - origin) // TICK_US)
            motion, available = np.zeros((2, ticks), dtype=bool)
        indices.append(item.packet_index)
        if moving is not None:
            k = (t[release] - origin) // TICK_US
            if k < ticks:
                motion[k] |= moving
                available[k] |= ready
    if not indices or not ticks:
        return

    groups = _bins(t[indices] - origin, iq, indices, ticks)
    for i, group in enumerate(groups):
        for signal, noise in group:
            tick = detector.push(signal, noise, motion=motion[i])
            if historical is not None:
                control = historical.push(signal, noise, motion=motion[i])
        if historical is None:
            control = tick
        if control.valid_bins != tick.valid_bins:
            raise AssertionError("C5 presence changed the admission clock")
        yield dict(
            tick=i + 1,
            end_s=(i + 1) * TICK_US // 1_000_000,
            state=_verdict(tick, available[i]),
            historical_state=_verdict(control, available[i]),
            primary_cpm=detector.rates[0],
            secondary_cpm=detector.rates[1],
            motion=int(motion[i]),
            motion_ready=int(available[i]),
            valid_bins=tick.valid_bins,
            status=tick.status,
        )
