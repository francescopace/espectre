# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Replay two anonymous frequencies on paired Native Direct event logs.

Use only the receiver's filtered display waveform. Motion from either device
vetoes a window. No label, clock-of-day cutoff, or reported rate enters the fit.
"""

import argparse
from bisect import bisect_right
from collections import deque
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HZ = 2
STEP = 5 * HZ
WINDOW = 60 * HZ
MATCH_CPM = 1.5 + 1e-6  # Include exact grid boundaries at firmware precision.
REACQUIRE_STEPS = 3
CONFIRMED_DB = 6
FFT_SIZE = 1200
FREQUENCIES = np.fft.rfftfreq(FFT_SIZE, 1 / HZ) * 60
# Make the original bins 80 through 359 independent of FFT grid rounding.
BAND = (FREQUENCIES >= 8) & (FREQUENCIES < 36)


@lru_cache(maxsize=2)
def detrending(size: int) -> np.ndarray:
    design = np.column_stack((np.ones(size), np.arange(size) - size / 2))
    return np.eye(size) - design @ np.linalg.pinv(design)


@lru_cache(maxsize=600)
def basis(size: int, rate: float) -> np.ndarray:
    phase = np.arange(size) * (2 * np.pi * rate / (60 * HZ))
    return detrending(size) @ np.column_stack((np.cos(phase), np.sin(phase)))


def incremental_power(
    samples: np.ndarray, low: float, high: float
) -> tuple[float, float]:
    """Fraction of detrended energy explained uniquely by each sinusoid."""
    y = detrending(len(samples)) @ samples
    norm = np.linalg.norm(y)
    if norm <= 1e-12:
        return 0.0, 0.0
    y /= norm
    a, b = basis(len(y), low), basis(len(y), high)

    def explained(design):
        q, _ = np.linalg.qr(design)
        return float(np.sum((q.T @ y) ** 2))

    joint = explained(np.column_stack((a, b)))
    return joint - explained(b), joint - explained(a)


@dataclass(frozen=True)
class Peak:
    rate: float
    db: float
    full: float
    weaker_half: float

    def accepted(self, confirmed: bool) -> bool:
        db, full, half = (CONFIRMED_DB, 0.075, 0.05) if confirmed else (8, 0.12, 0.08)
        return self.db >= db and self.full >= full and self.weaker_half >= half


def separated(low: float, high: float) -> bool:
    # Two 30 s frequency bins apart, outside the vicinity of likely harmonics.
    return high - low >= 4 - 1e-8 and all(
        abs(high - k * low) >= 2 - 1e-8 for k in (2, 3, 4)
    )


def spectral_peaks(wave: np.ndarray) -> list[tuple[float, float]]:
    """Return up to four local maxima in descending power order, in cpm and dB."""
    x = detrending(WINDOW) @ wave
    power = np.abs(np.fft.rfft(x * np.hanning(WINDOW), FFT_SIZE)) ** 2
    floor = max(1e-16, float(np.median(power[BAND])))
    peaks = np.flatnonzero(
        BAND
        & (power > np.roll(power, -1))
        & (power >= np.roll(power, 1))
        & (power > 3 * floor)
    )
    strongest = sorted(peaks, key=lambda i: -power[i])[:4]
    return [
        (float(FREQUENCIES[i]), float(10 * np.log10(power[i] / floor)))
        for i in strongest
    ]


def pair_power(wave: np.ndarray, a: float, b: float):
    """Unique power of each frequency over a minute and its weaker half."""
    full = incremental_power(wave, a, b)
    left = incremental_power(wave[: WINDOW // 2], a, b)
    right = incremental_power(wave[WINDOW // 2 :], a, b)
    return tuple((full[i], min(left[i], right[i])) for i in (0, 1))


def candidates(wave: np.ndarray, *, peaks=None) -> list[tuple[Peak, Peak]]:
    """Test pairs on disjoint 30 s halves, optionally reusing the spectrum."""
    if peaks is None:
        peaks = spectral_peaks(wave)
    groups = []
    for pair in combinations(peaks, 2):
        (a, db_a), (b, db_b) = sorted(pair)
        if not separated(a, b):
            continue
        low, high = pair_power(wave, a, b)
        groups.append((Peak(a, db_a, *low), Peak(b, db_b, *high)))
    return groups


@dataclass
class Track:
    rate: float
    last: int
    hits: int = 1


class Tracker:
    """Independent confirmation, bounded re-acquisition, and no held outputs."""

    def __init__(self, confirmation: int = 4):
        self.confirmation = confirmation
        self.tracks: list[Track] = []
        self.step = 0
        self.joint = 0

    def advance(self, groups: list[tuple[Peak, Peak]]) -> tuple[float, ...]:
        self.step += 1
        # A reacquisition at 15 seconds is allowed. A missed step never
        # produces a held frequency, even if the track has not expired.
        self.tracks = [t for t in self.tracks if self.step - t.last <= REACQUIRE_STEPS]

        def match(peak):
            near = [t for t in self.tracks if abs(t.rate - peak.rate) <= MATCH_CPM]
            return min(near, key=lambda t: abs(t.rate - peak.rate), default=None)

        def eligible(peak):
            t = match(peak)
            return peak.accepted(t is not None and t.hits >= self.confirmation)

        def rank(group):
            valid = [p for p in group if eligible(p)]
            return (
                len(valid),
                sum(match(p) is not None for p in valid),
                min(p.full for p in group),
            )

        # A separation of at least 4 exceeds two matching radii, so a track
        # can receive at most one observation in the chosen pair.
        current = []
        for peak in max(groups, key=rank, default=()):
            if not eligible(peak):
                continue
            t = match(peak)
            if t is None:
                if len(self.tracks) >= 2:
                    continue
                t = Track(peak.rate, self.step)
                self.tracks.append(t)
            else:
                if self.step - t.last > 1 and t.hits < self.confirmation:
                    t.hits = 0
                t.hits += 1
                t.last = self.step
                t.rate += 0.5 * (peak.rate - t.rate)
            if t.hits >= self.confirmation:
                current.append(t.rate)

        current.sort()
        if len(current) == 2 and separated(*current):
            self.joint += 1
            return tuple(current)
        self.joint = 0
        return ()


class Motion:
    """Reject missing motion history as well as detected movement."""

    def __init__(self, events):
        self.times, self.active = [], []
        for row in events:
            if row["event"] == "motion":
                t = row["unix"]
                if self.times and t < self.times[-1]:
                    raise ValueError("Non-monotonic motion stream")
                self.times.append(t)
                if row["data"]["state"] != "idle":
                    self.active.append(t)

    def quiet(self, now: float) -> bool:
        start = now - WINDOW / HZ
        i = bisect_right(self.times, start)
        j = bisect_right(self.times, now)
        if i >= j or self.times[i] - start > 2 or now - self.times[j - 1] > 2:
            return False
        return (
            bisect_right(self.active, now) == bisect_right(self.active, start)
            and max(np.diff(self.times[i:j]), default=0) <= 2
        )


def windows(rx, all_offsets):
    """Align to sample count, never to bursty host arrival intervals."""
    samples = deque(maxlen=WINDOW)
    run = 0
    start = count = 0
    for event in rx:
        if event["event"] in ("close", "open", "disconnect"):
            samples.clear()
        if event["event"] != "presence":
            continue
        d = event["data"]
        y = d.get("wave_filtered")
        if d["state"] != "ON" or y is None or not np.isfinite(y):
            samples.clear()
            continue
        tick = d["timestamp_ms"]
        # The device may publish bins in bursts. Reset if the accumulated
        # departure from the 2 Hz grid approaches an entire missing bin.
        if samples and abs(tick - start - count * (1000 // HZ)) > 480:
            samples.clear()
        if not samples:
            run += 1
            count = 0
            start = tick
        samples.append(y)
        count += 1
        offset = (count - WINDOW) % STEP
        if count >= WINDOW and (all_offsets or offset == 0):
            yield run, offset, event["unix"], np.array(samples)


def read(path: Path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def replay(rx, tx, all_offsets=False):
    motion = Motion(rx), Motion(tx)
    trackers: dict[int, Tracker] = {}
    last = None
    for run, offset, now, samples in windows(rx, all_offsets):
        if last != run:
            trackers.clear()
            last = run
        quiet = all(m.quiet(now) for m in motion)
        if not quiet:
            trackers.pop(offset, None)
        if offset not in trackers:
            trackers[offset] = Tracker()
        tracker = trackers[offset]
        groups = candidates(samples) if quiet else []
        instant = any(a.accepted(False) and b.accepted(False) for a, b in groups)
        pair = tracker.advance(groups)
        # Count only the current decision. Do not backfill the first two hits.
        confirmed = tracker.joint >= 3
        yield dict(
            time_utc=datetime.fromtimestamp(now, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            run=run,
            offset_samples=offset,
            quiet=int(quiet),
            instant=int(instant),
            per_track=int(bool(pair)),
            confirmed=int(confirmed),
            low_cpm=round(pair[0], 3) if confirmed else "",
            high_cpm=round(pair[1], 3) if confirmed else "",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "session",
        type=Path,
        help="Directory of paired *-rx.jsonl and *-tx.jsonl streams",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New CSV for all full windows"
    )
    parser.add_argument(
        "--all-offsets",
        action="store_true",
        help="Repeat every 0.5 s grid offset independently",
    )
    args = parser.parse_args()
    paths = sorted(args.session.glob("*-rx.jsonl"))
    if not paths:
        parser.error("No receiver streams")
    for path in paths:
        if not path.with_name(
            path.name.removesuffix("-rx.jsonl") + "-tx.jsonl"
        ).is_file():
            parser.error(f"Missing transmitter stream for {path.name}")
    writer = None
    with args.output.open("x", newline="") as out:
        for path in paths:
            block = path.name.removesuffix("-rx.jsonl")
            rx = read(path)
            tx = read(args.session / f"{block}-tx.jsonl")
            for row in replay(rx, tx, args.all_offsets):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=["block", *row])
                    writer.writeheader()
                writer.writerow(dict(block=block, **row))
    if writer is None:
        parser.error("No continuous 60 s waveform")


if __name__ == "__main__":
    main()
