# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare causal two-rate trackers on simultaneous raw C5 projections."""

import argparse
from collections import deque
import csv
from pathlib import Path

import numpy as np

from tools.analyze_breathing_tracks import (
    CONFIRMED_DB,
    HZ,
    MATCH_CPM,
    REACQUIRE_STEPS,
    STEP,
    WINDOW,
    Peak,
    Tracker,
    basis,
    candidates,
    detrending,
    pair_power,
    separated,
    spectral_peaks,
)
from tools.analyze_presence_motion import c5_inputs, packets
from tools.lib import presence_replay as pr
from tools.lib.breathing_spatial import SecondaryRecovery
from tools.lib.clocked_presence import Clocked, project_shares
from tools.lib.presence_dataset import PresenceDataset
from tools.lib.presence_detector import PresenceDetector

AXES = (
    "selected",
    "lower",
    "upper",
    "adaptive",
    "walsh1",
    "walsh2",
    "walsh3",
    "dct1",
    "dct2",
    "dct3",
)
SAMPLES = PresenceDetector.WINDOW_BINS
# Reject roundoff on a constant projection before normalizing it to three RMS.
MIN_VIEW_ENERGY = SAMPLES * float(np.finfo(np.float32).eps) ** 2
HISTORY = WINDOW // STEP
FIXED = np.array([1, 2, 4, 5, 6, 7, 8, 9])
DISPLAY_FILTER = np.array([PresenceDetector._bandpass(x) for x in np.eye(SAMPLES)])


def native_blocks(dataset, session):
    """Match the pinned High Accuracy admissions and release times."""
    for key, entries in c5_inputs(dataset, [f"session-{session:02d}"])[0]:
        _, block, _, channel, _, _, profile = key
        if profile != ("ht20" if channel <= 14 else "vht20"):
            raise ValueError(f"Unexpected C5 profile for {block}")
        t, rx, iq = packets(entries)
        pr._validate(t, rx, iq)
        indices = []
        for item, release, ready, moving in pr.motion_admissions(rx, iq):
            if not indices:
                origin = t[item.packet_index]
                ticks = int((t[-1] - origin) // pr.TICK_US)
                motion, available = np.zeros((2, ticks), dtype=bool)
            indices.append(item.packet_index)
            if moving is not None:
                k = (t[release] - origin) // pr.TICK_US
                if k < ticks:
                    motion[k] |= moving
                    available[k] |= ready
        if not indices or not ticks:
            continue
        band = "2g" if channel <= 14 else "5g"
        frames = pr._bins(t[indices] - origin, iq, indices, ticks)
        clock = Clocked(band, c5_ht20=profile == "ht20", c5_vht20=profile == "vht20")
        on, rates = [], []
        for group, flag in zip(frames, motion, strict=True):
            for sig, noise in group:
                tick = clock.push(sig, noise, motion=flag)
            on.append(bool(tick.on))
            rates.append(clock.rates)
        offset = (entries[0]["received_first_us"] or 0) / 1e6
        times = offset + pr.TICK_US / 1e6 * np.arange(1, ticks + 1)
        yield (
            block,
            profile,
            frames,
            times,
            np.array(on),
            motion | ~available,
            rates,
            available,
        )


def profile_blocks(dataset, session):
    """Use the verified paired catalog, excluding the visit and restarting across gaps."""
    from tools.c5_lltf import compare_profiles as cp

    for row, ref, gaps in cp.recordings(dataset, session, None):
        raw, t, radio, pad = cp.read(row)
        if gaps:
            pad = max(pad, cp.read(ref)[-1])
        origin, (times, indices, ticks) = cp.admission(t, radio)
        edges = origin + np.arange(ticks + 1) * pr.TICK_US
        for name, iq, tones in cp.views(raw, row):
            if row["profile"] == "lltf":
                if name != "native":
                    continue
                profile = f"lltf{row['bits']}-{row['traffic_path']}"
            elif name in ("native", "pairs", "full"):
                profile = row["profile"] + "-" + name
            else:
                continue
            fn = cp.phase14 if name == "pairs" else cp.feature_plan(tones, row["bits"])
            frames = pr._bins(
                times, np.ascontiguousarray(iq), indices, ticks, feature_fn=fn
            )
            for label, start, end in cp.intervals(row, gaps, pad):
                sl = (
                    slice(
                        np.searchsorted(edges, start),
                        np.searchsorted(edges, end, side="right") - 1,
                    )
                    if gaps
                    else slice(None)
                )
                clock = Clocked("5g") if row["profile"] == "lltf" else cp.WidthClock()
                states = []
                for group in frames[sl]:
                    for sig, noise in group:
                        tick = clock.push(sig, noise)
                    states.append(
                        bool(tick.on if isinstance(clock, Clocked) else tick.occupied)
                    )
                tag = f"{row['block']}-{label}"
                yield (
                    tag,
                    profile,
                    frames[sl],
                    edges[1:][sl] / 1e6,
                    np.array(states),
                    np.zeros(len(states), bool),
                    [None] * len(states),
                    None,
                )
            if row["profile"] == "lltf":
                break


def adaptive_axis(contrasts, noise):
    """Two regularized power steps on the three quarter-band contrasts."""
    cov = contrasts @ contrasts.T
    penalty = noise @ noise.T
    penalty += np.eye(3) * max(penalty.trace() / 4, 1e-24)
    axis = np.eye(3)[np.argmax(cov.diagonal() / penalty.diagonal())]
    for _ in range(2):
        step = np.linalg.solve(penalty, cov @ axis)
        axis = step / max(abs(step).max(), 1e-24)
    return axis


def display_waves(frames):
    """Filter each projection before estimating rates, with a single-wave control."""
    x = frames.reshape(-1, 2, 17).astype(float)
    profiles = np.concatenate((project_shares(x[:, :, :12]), x[:, :, 12:15]), axis=2)
    result = np.full((len(x), len(AXES)), np.nan)
    if len(x) < SAMPLES:
        return result
    detector = PresenceDetector()
    windows = np.lib.stride_tricks.sliding_window_view(profiles, SAMPLES, axis=0)
    previous = {}
    direction = None
    axis = None
    for i, window in enumerate(windows, SAMPLES - 1):
        if not np.isfinite(window).all():
            previous.clear()
            axis = direction = None
            continue
        signal, noise = window @ detrending(SAMPLES)
        if (i + 1) % pr.STRIDE == 0:
            axis = adaptive_axis(signal[2:5], noise[2:5])
            # Use the historical Python waveform selector for the control.
            # Only the outer Clocked gate determines occupancy in this replay.
            detector._bins.clear()
            detector._bins.extend(zip(signal[:5].T, noise[:5].T, strict=True))
            detector._profile_bins = SAMPLES
            detector._update(True)
            direction = detector._axis
        if axis is None:
            continue
        energy = np.sum(signal**2, axis=1)
        good = energy > 1e-15
        good[:2] = energy[:2] > MIN_VIEW_ENERGY
        result[i, FIXED[good]] = (signal[good] @ DISPLAY_FILTER) / np.sqrt(
            energy[good] * (9 / SAMPLES)
        )
        # Compare old and new directions on the same last five seconds.
        pick = np.zeros(5)
        if direction is not None:
            pick[2:] = direction
        else:
            pick[int(energy[1] > energy[0])] = 1
        for column, weights in ((0, pick), (3, np.r_[0.0, 0.0, axis])):
            trace = weights @ signal[:5]
            old, sign = previous.get(column, (weights, 1))
            if (
                not np.array_equal(old, weights)
                and (old @ signal[:5, -pr.STRIDE :]) @ trace[-pr.STRIDE :] < 0
            ):
                sign = -sign
            previous[column] = weights, sign
            norm = trace @ trace
            if norm > (MIN_VIEW_ENERGY if column == 3 else 1e-15):
                result[i, column] = (
                    sign * (trace @ DISPLAY_FILTER) / np.sqrt(norm * (9 / SAMPLES))
                )
    return np.clip(result, -1, 1)


def agreement(pairs):
    """Return one pair with the most simultaneous support, counting each view once."""
    if not pairs:
        return (), 0
    values = np.asarray(pairs)
    distance = np.max(abs(values[:, None, :] - values[None, :, :]), axis=2)
    votes = (distance <= MATCH_CPM).sum(axis=1)
    leaders = np.flatnonzero(votes == votes.max())
    # Suppress incompatible ties instead of choosing one by view order.
    if np.any(distance[np.ix_(leaders, leaders)] > MATCH_CPM):
        return (), 0
    center = tuple(np.median(values[distance[leaders[0]] <= MATCH_CPM], axis=0))
    if not separated(*center):
        return (), 0
    return center, int(votes.max())


def confirm(previous, pair, votes, step):
    """Require three views to start, allowing two for three further live updates."""
    if votes >= 3:
        return (step, pair)
    if previous is not None and votes >= 2:
        last, anchor = previous
        if (
            step - last <= REACQUIRE_STEPS
            and max(abs(x - y) for x, y in zip(pair, anchor, strict=True)) <= MATCH_CPM
        ):
            return previous
    return None


def match_peaks(views, rate):
    """Keep the strongest eligible peak near this rate from each projection."""
    for index, (_, peaks) in enumerate(views):
        for observed, db in peaks:
            if abs(observed - rate) <= MATCH_CPM and db >= CONFIRMED_DB:
                yield index, observed, db
                break


def refit_pair(views, anchor, *, same_view):
    """Check both frequencies on their actual waveforms before continuing."""
    low, high = (list(match_peaks(views, rate)) for rate in anchor)
    fits = {}
    best = ()
    strength = 0.0
    for left, a, db_a in low:
        for right, b, db_b in high:
            if same_view and left != right:
                continue
            if not separated(a, b):
                continue
            updated = ((anchor[0] + a) / 2, (anchor[1] + b) / 2)
            if not separated(*updated):
                continue
            # A local fit against a different partner cannot validate this pair.
            for index in (left, right):
                if (index, a, b) not in fits:
                    fits[index, a, b] = pair_power(views[index][0], a, b)
            p = Peak(a, db_a, *fits[left, a, b][0])
            q = Peak(b, db_b, *fits[right, a, b][1])
            if not (p.accepted(True) and q.accepted(True)):
                continue
            score = min(p.full, p.weaker_half, q.full, q.weaker_half)
            if score > strength:
                best, strength = updated, score
    return best


class SharedPair:
    """Only an independently confirmed pair can start a shared track."""

    def __init__(self, *, same_view=False):
        self.same_view = same_view
        self.anchor = ()
        self.age = 0

    def advance(self, compact, views, *, conflict=False):
        self.age += 1
        if not views or conflict:
            self.anchor = ()
            return ()
        if self.age > REACQUIRE_STEPS:
            self.anchor = ()
        if compact:
            # Break the run on a discontinuity, even if a different view is ready.
            if (
                self.age == 1
                and self.anchor
                and any(
                    abs(a - b) > MATCH_CPM
                    for a, b in zip(self.anchor, compact, strict=True)
                )
            ):
                self.anchor = ()
                return ()
            pair = compact
        elif self.anchor:
            pair = refit_pair(views, self.anchor, same_view=self.same_view)
        else:
            return ()
        if pair:
            self.anchor = pair
            self.age = 0
        return pair


def display_rates(previous, primary, pair):
    """Keep the closest current peak first, without changing the track anchors."""
    if not pair:
        return primary, None
    low, high = pair
    if previous and abs(high - previous) < abs(low - previous):
        return high, low
    return low, high


class MotionFilter:
    """Continue a quiet primary during motion, independently of CSI recovery."""

    def __init__(self):
        self.anchor = self.last = None
        self.moving_ticks = 0

    def advance(self, rate, moving):
        if not moving:
            self.moving_ticks = 0
            self.anchor = self.last = rate
        else:
            self.moving_ticks += 1
            # Stop once a full 30-second primary window has elapsed, or
            # sooner if the current estimate loses either point of support.
            if (
                self.moving_ticks > SAMPLES // STEP
                or not rate
                or not self.last
                or abs(rate - self.last) > MATCH_CPM
                or abs(rate - self.anchor) > MATCH_CPM
            ):
                self.last = None
            else:
                self.last = rate
        return self.last


def harmonic_share(amplitudes, rate):
    """Fraction of detrended energy explained by this rate across all shares."""
    n = len(amplitudes)
    signal = detrending(n) @ amplitudes
    energy = np.sum(signal**2)
    if energy <= MIN_VIEW_ENERGY:
        return 0.0
    axes, _ = np.linalg.qr(basis(n, rate))
    return np.sum((axes.T @ signal) ** 2) / energy


def motion_recovery(history, rate, previous):
    """Explain a rejected primary using only the current receiver's past 30 s.

    Previous entries are the last three unfiltered display pairs, oldest first.
    A secondary is available only on a quiet decision. No recovery changes the
    selective filter's anchor or creates a rate missing from the current tick.
    """
    if not rate or not np.isfinite(rate) or rate <= 0 or len(history) != SAMPLES:
        return None
    x = np.asarray(history[:, 0, :], dtype=float)
    if not np.isfinite(x).all():
        return None
    shares = x[:, :12]
    largest_step = np.linalg.norm(np.diff(shares, axis=0), axis=1).max()
    if largest_step > 0.10 * np.linalg.norm(shares.mean(axis=0)):
        return None

    # A pure sinusoid satisfies this recurrence. Weight amplitude and phase
    # closure equally so neither scale nor channel count dominates the veto.
    signal = detrending(SAMPLES) @ x
    groups = (signal[:, :12], signal[:, 15:17])
    coefficient = 2 * np.cos(2 * np.pi * rate / (60 * HZ))
    residual = 0.0
    for group in groups:
        energy = np.sum(group**2)
        if energy <= MIN_VIEW_ENERGY:
            return None
        error = group[2:] - coefficient * group[1:-1] + group[:-2]
        residual += np.sum(error**2) / energy
    if residual / len(groups) >= 0.8:
        return None

    if harmonic_share(shares, rate) >= 0.5:
        return "harmonic_30s"
    # A shorter interval needs stronger support, especially after a gap or
    # a frequency change. Compare against the raw estimate, never a held one.
    last = previous[-1][0] if len(previous) else None
    continuing = last and abs(last - rate) <= MATCH_CPM
    required = 2 / 3 if continuing else 0.75
    width = 20 * HZ
    for start in range(0, SAMPLES - width + 1, STEP):
        if harmonic_share(shares[start : start + width], rate) >= required:
            return "harmonic_20s"
    if len(previous) == 3 and all(
        secondary and abs(secondary - rate) <= MATCH_CPM for _, secondary in previous
    ):
        return "secondary_handoff"

    # A changing waveform can repeat at the same period without fitting a
    # single sinusoid. Require recent rate support and both CSI observables.
    if not continuing or len(previous) < 2:
        return None
    earlier = previous[-2][0]
    if not earlier or abs(earlier - rate) > MATCH_CPM:
        return None
    lag = round(60 * HZ / rate)
    if not 0 < lag < SAMPLES:
        return None
    for group in groups:
        left, right = group[:-lag], group[lag:]
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        if scale <= MIN_VIEW_ENERGY or np.sum(left * right) < 0.5 * scale:
            return None
    return "periodic"


def replay(
    frames,
    on,
    motion,
    *,
    open_gate=False,
    offset_samples=0,
    clocked_rates=None,
    motion_ready=None,
    c5_vht20=False,
):
    waves = display_waves(frames)
    trackers = {}
    shared = SharedPair()
    same_view = SharedPair(same_view=True)
    pooled = Tracker()
    previous = None
    primary = None
    motion_filter = MotionFilter()
    recovery = SecondaryRecovery() if c5_vht20 else None
    recent = deque(maxlen=3)
    if STEP != pr.STRIDE or WINDOW % STEP:
        raise ValueError("Incompatible waveform and tracking clocks")
    if not 0 <= offset_samples < STEP:
        raise ValueError("Offset must be smaller than one update interval")
    for i in range(len(on) - int(bool(offset_samples))):
        # A shifted wave still uses only the last completed status and motion groups.
        end = (i + 1) * pr.STRIDE + offset_samples
        ready = i + 1 >= HISTORY and not np.any(motion[i + 1 - HISTORY : i + 1])
        active = ready and (open_gate or np.all(on[i + 1 - HISTORY : i + 1]))
        available = False
        hits = {}
        compact_views = []
        compact_fits = []
        pooled_groups = []
        if active:
            for name, signal in zip(AXES, waves[end - WINDOW : end].T, strict=True):
                if not np.isfinite(signal).all():
                    trackers.pop(name, None)
                    continue
                available = True
                if name not in trackers:
                    trackers[name] = Tracker()
                tracker = trackers[name]
                peaks = spectral_peaks(signal)
                groups = candidates(signal, peaks=peaks)
                if name in AXES[1:4]:
                    compact_views.append((signal, peaks))
                    compact_fits.append((peaks, groups))
                    pooled_groups.extend(groups)
                pair = tracker.advance(groups)
                if tracker.joint >= 3:
                    hits[name] = pair
        else:
            trackers.clear()
        # Never count the control as an extra vote for the selected projection.
        # Compare the three display projections alone with the expanded bank.
        proposals = [hits[key] for key in AXES[1:4] if key in hits]
        compact, compact_votes = agreement(proposals)
        if compact_views:
            pooled.advance(pooled_groups)
        else:
            pooled = Tracker()
        conflict = bool(proposals and not compact)
        tracked = shared.advance(compact, compact_views, conflict=conflict)
        local = same_view.advance(compact, compact_views, conflict=conflict)
        views = [hits[key] for key in AXES[1:] if key in hits]
        pair, votes = agreement(views)
        previous = confirm(previous, pair, votes, i)
        row = dict(
            usable=int(available),
            **{name: int(name in hits) for name in AXES},
            compact_votes=compact_votes,
            compact_low_cpm=round(compact[0], 3) if compact else None,
            compact_high_cpm=round(compact[1], 3) if compact else None,
            pooled_pair=int(pooled.joint >= 3),
            shared_same_view=int(bool(local)),
            shared_pair=int(bool(tracked)),
            shared_low_cpm=round(tracked[0], 3) if tracked else None,
            shared_high_cpm=round(tracked[1], 3) if tracked else None,
            any_view=int(bool(views)),
            votes=votes,
            strict_start=int(previous is not None),
            low_cpm=round(pair[0], 3) if pair else None,
            high_cpm=round(pair[1], 3) if pair else None,
        )
        if clocked_rates is not None and not open_gate and not offset_samples:
            primary, secondary = display_rates(primary, clocked_rates[i][0], tracked)
            filtered = motion_filter.advance(primary, motion[i])
            known = motion_ready is None or motion_ready[i]
            reason = None
            if known and motion[i] and primary and not filtered and end >= SAMPLES:
                history = frames[i + 1 - SAMPLES // STEP : i + 1].reshape(
                    SAMPLES, 2, 17
                )
                reason = motion_recovery(history, primary, recent)
            recent.append((primary, secondary) if known else (None, None))
            # Extra secondary estimates never enter the original tracker,
            # selective motion filter, or primary recovery history.
            recovered = primary if reason else filtered
            if recovery is not None:
                modes = None
                if active and (
                    motion_ready is None
                    or np.all(motion_ready[i + 1 - HISTORY : i + 1])
                ):
                    modes = (
                        frames[i + 1 - HISTORY : i + 1, :, 0, 12:15]
                        .reshape(WINDOW, 3)
                        .astype(np.float32)
                    )
                _, secondary = recovery.advance(
                    recovered, secondary, compact_fits, modes
                )
            row.update(
                primary_cpm=primary,
                secondary_cpm=secondary,
                quiet_primary_cpm=None if motion[i] else primary,
                filtered_primary_cpm=filtered,
                recovered_primary_cpm=recovered,
                recovery_reason=reason,
            )
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, choices=range(1, 14), type=int)
    parser.add_argument(
        "--offset-samples",
        type=int,
        default=0,
        choices=range(STEP),
        help="Shift waveform decisions by this many 2 Hz samples",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local copy of the pinned presence dataset"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New per-decision CSV file"
    )
    parser.add_argument(
        "--open-gate",
        action="store_true",
        help="Ignore presence for a negative control, keeping the motion veto where available",
    )
    args = parser.parse_args()
    dataset = PresenceDataset(args.dataset_dir)
    native = args.session < 10
    blocks = native_blocks if native else profile_blocks
    writer = None
    with args.output.open("x", newline="", encoding="utf-8") as out:
        for block, profile, frames, times, on, motion, rates, motion_ready in blocks(
            dataset, args.session
        ):
            offset = args.offset_samples
            results = replay(
                frames,
                on,
                motion,
                open_gate=args.open_gate,
                offset_samples=offset,
                clocked_rates=rates if native else None,
                motion_ready=motion_ready,
                c5_vht20=native and profile == "vht20",
            )
            stop = len(times) - int(bool(offset))
            for time, present, veto, current, result in zip(
                times[:stop],
                on[:stop],
                motion[:stop],
                rates[:stop],
                results,
                strict=True,
            ):
                row = dict(
                    session_id=f"session-{args.session:02d}",
                    block=block,
                    profile=profile,
                    offset_samples=offset,
                    end_s=round(time + offset / HZ, 6),
                    open_gate=int(args.open_gate),
                    presence_on=int(present),
                    motion_veto=int(veto) if native else None,
                    clocked_pair=int(current[1] is not None) if native else None,
                    **result,
                )
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
