#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Offline C5 LLTF experiment to track up to two persistent periodic components.

Frequencies are in cycles/minute. Each decision uses up to 90 s of data and
overlaps its neighbors. The primary mode has the highest weight times peak
concentration. Its rank can change between windows. There are no
person labels, learned rates, or interpolated tracks across missing detections.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tools.analyze_stationary_presence import BIN_S, BREATH_BAND_HZ
from tools.c5_lltf.inspect_capture import EVEN, iter_capture
from tools.lib.csi_io import decode_v9, iter_v9_packets

TONES = np.r_[np.arange(-26, 0), np.arange(1, 27)]
STEP_S = 10
WINDOW_S = 90
NFFT = 2400
FREQ = np.fft.rfftfreq(NFFT, BIN_S) * 60
BAND = (FREQ >= BREATH_BAND_HZ[0] * 60) & (FREQ <= BREATH_BAND_HZ[1] * 60)
MAX_STEP = 1.5


def _links(tones, distance):
    a, b = np.where(tones[None, :] - tones[:, None] == distance)
    return a, b


def profiles(t, iq, tones, duration):
    """Average normalized magnitude and differential phase on the device clock."""
    n = int(np.ceil(duration / BIN_S))
    if (
        n < 1
        or len(t) == 0
        or len(t) != len(iq)
        or np.any(np.diff(t) <= 0)
        or iq.shape[1:] != (len(tones), 2)
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid clock or LLTF dimensions")
    left, right = _links(tones, 2)
    a, b = _links(tones, 4)
    amp = np.zeros((n, len(tones)))
    phase = np.zeros((n, len(a)), complex)
    weight = np.zeros(phase.shape)
    count = np.zeros(n)
    # Work in small batches to bound memory, especially for full 52-tone data.
    for start in range(0, len(t), 4096):
        sl = slice(start, start + 4096)
        slots = np.floor(t[sl] / BIN_S).astype(int)
        z = iq[sl, :, 0] + 1j * iq[sl, :, 1]
        mag = np.abs(z)
        norm = np.linalg.norm(mag, axis=1)
        keep = (slots >= 0) & (slots < n) & (norm > 0)
        if not keep.any():
            continue
        z, mag, slots = z[keep], mag[keep], slots[keep]
        shape = mag / norm[keep, None]
        # Cancel common rotation and packet-dependent linear phase slope.
        # Use the same frequency spacing even when all 52 tones are available.
        slope = np.angle(np.sum(z[:, right] * z[:, left].conj(), axis=1))
        unit = z / np.maximum(mag, 1e-12)
        diff = unit[:, b] * unit[:, a].conj() * np.exp(-2j * slope[:, None])
        strength = np.minimum(shape[:, a], shape[:, b])
        strength[strength < 0.1 / np.sqrt(len(tones))] = 0
        bins, starts, counts = np.unique(slots, return_index=True, return_counts=True)
        amp[bins] += np.add.reduceat(shape, starts, axis=0)
        phase[bins] += np.add.reduceat(strength * diff, starts, axis=0)
        weight[bins] += np.add.reduceat(strength, starts, axis=0)
        count[bins] += counts

    amp /= np.maximum(count[:, None], 1)
    phase /= np.maximum(weight, 1e-12)
    phase *= np.median(weight / np.maximum(count[:, None], 1), axis=0)
    for matrix, mask in ((amp, count[:, None] > 0), (phase, weight > 0)):
        for y, valid in zip(matrix.T, np.broadcast_to(mask, matrix.shape).T, strict=True):
            if not valid.any() or (matrix is phase and valid.mean() < 0.9):
                y[:] = 0
            elif not valid.all():
                y[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), y[valid])
    return np.column_stack((amp, phase.real, phase.imag)), count > 0


def separate(x):
    """SOBI on the strongest spatial modes of the normalized magnitude profiles."""
    # A smooth, broad passband removes drift and broadband noise. Reflect the
    # endpoints so a join between the two ends does not create periodic jumps.
    time = np.linspace(-1, 1, len(x))
    centered = x - x.mean(axis=0)
    centered -= np.outer(time, time @ centered / (time @ time))
    pad = round(10 / BIN_S)
    extended = np.pad(centered, ((pad, pad), (0, 0)), mode="reflect")
    f = np.fft.rfftfreq(len(extended), BIN_S)
    gain = (f**6 / (f**6 + 0.075**6)) / (1 + (f / 0.95) ** 6)
    y = np.fft.irfft(np.fft.rfft(extended, axis=0) * gain[:, None], n=len(extended), axis=0)[
        pad:-pad
    ]
    energy = np.linalg.norm(y, axis=1)
    y *= np.minimum(1, 4 * np.median(energy) / np.maximum(energy, 1e-14))[:, None]
    y -= y.mean(axis=0)
    values, vectors = np.linalg.eigh(y.T @ y)
    keep = values > max(0.001 * values[-1], 3 * np.median(values), 1e-14)
    z = (y @ vectors[:, keep][:, -4:]) / np.sqrt(values[keep][-4:])
    # Jointly diagonalize symmetrized lagged covariances via Jacobi rotations.
    cov = np.stack([z[k:].T @ z[:-k] for k in range(2, 50, 3)])
    cov += cov.transpose(0, 2, 1).copy()
    for _ in range(12):
        change = 0.0
        for i in range(z.shape[1]):
            for j in range(i + 1, z.shape[1]):
                a, b = cov[:, i, i] - cov[:, j, j], 2 * cov[:, i, j]
                angle = 0.25 * np.arctan2(2 * (a @ b), a @ a - b @ b)
                if abs(angle) < 1e-6:
                    continue
                change = max(change, abs(angle))
                c, s = np.cos(angle), np.sin(angle)
                rot = np.array([[c, -s], [s, c]])
                cov[:, :, [i, j]] = cov[:, :, [i, j]] @ rot
                cov[:, [i, j], :] = rot.T @ cov[:, [i, j], :]
                z[:, [i, j]] = z[:, [i, j]] @ rot
        if change < 1e-5:
            break
    return z, z.T @ y


def _power(waves):
    return abs(np.fft.rfft(waves * np.hanning(len(waves))[:, None], n=NFFT, axis=0)) ** 2


def modes(x, min_db):
    """Detect modes with a narrow, prominent peak persistent in both halves."""
    waves, loadings = separate(x)
    if not waves.shape[1]:
        return [], waves, loadings
    weights = np.sum(loadings**2, axis=1)
    weights /= max(weights.sum(), 1e-14)
    power = _power(waves)
    rates = FREQ[BAND]
    halves = np.stack(
        [rates[_power(part)[BAND].argmax(axis=0)] for part in np.array_split(waves, 2)]
    )
    found = []
    for m, p in enumerate(power.T):
        i = np.flatnonzero(BAND)[np.argmax(p[BAND])]
        f = FREQ[i]
        if weights[m] < 0.01 or p[i] <= max(p[i - 1], p[i + 1]):
            continue
        fraction = p[abs(FREQ - f) <= 1].sum() / p[(FREQ >= 4.5) & (FREQ <= 57)].sum()
        db = 10 * np.log10(p[i] / max(np.median(p[BAND]), 1e-14))
        if fraction >= 0.25 and db >= min_db and max(abs(halves[:, m] - f)) <= 2:
            found.append((weights[m] * fraction, f, db, m))
    return sorted(found, reverse=True), waves, loadings


def spectral_features(x, k, *, signatures=False):
    """Return family-relative peak contrast and optional unit spectral vectors."""
    time = np.linspace(-1, 1, len(x))
    centered = x - x.mean(axis=0)
    centered -= np.outer(time, time @ centered / (time @ time))
    z = np.fft.rfft(centered * np.hanning(len(x))[:, None], n=NFFT, axis=0)
    z = z[: np.flatnonzero(BAND)[-1] + 2]
    db = []
    for family in (z[:, :k], z[:, k:]):
        power = np.sum(np.abs(family) ** 2, axis=1)
        floor = np.median(power[BAND[: len(power)]]) + 1e-15
        db.append(10 * np.log10((power + 1e-15) / floor))
        if signatures:
            family /= np.sqrt(floor)
    if signatures:
        z /= np.maximum(1e-10, np.linalg.norm(z, axis=1))[:, None]
    return np.maximum(*db), z if signatures else None


def _spectrum(x, k):
    return spectral_features(x, k)[0]


def distinct_rates(lo, hi, duration):
    """Exclude unresolved and approximately harmonic pairs."""
    return hi - lo >= max(3, 120 / duration) and all(abs(hi - m * lo) > 1.5 for m in (2, 3, 4))


def candidates(x, k, min_db):
    """Require two distinct spatial responses and reject likely harmonics."""
    peaks, _, loadings = modes(x[:, :k], min_db)
    if not peaks:
        return []
    # Spatial separation can promote weak colored noise. Require evidence in the
    # original, unseparated magnitude or differential phase spectrum as well.
    raw = _spectrum(x, k)
    halves = [_spectrum(part, k) for part in np.array_split(x, 2)]

    def supported(rate):
        index = np.argmin(abs(FREQ - rate))
        local = abs(FREQ[: len(raw)] - rate) <= 1.5
        return raw[index] >= min_db and all(p[local].max() >= 3 for p in halves)

    peaks = [p for p in peaks if supported(p[1])]
    if not peaks:
        return []
    _, f, db, i = peaks[0]
    found = [(f, db)]
    for _, g, other_db, j in peaks[1:]:
        lo, hi = sorted((f, g))
        if not distinct_rates(lo, hi, len(x) * BIN_S):
            continue
        a, b = loadings[i], loadings[j]
        if abs(a @ b) < 0.9 * np.linalg.norm(a) * np.linalg.norm(b):
            found.append((g, other_db))
            break
    return found


def _persistent(series):
    """Associate adjacent peaks in both directions. Require a three-center path."""

    def lengths(windows):
        out = []
        prev = []
        for current in windows:
            prev = [
                (f, 1 + max((n for g, n in prev if abs(g - f) <= MAX_STEP), default=0))
                for f in current
            ]
            out.append([n for _, n in prev])
        return out

    forward = lengths(series)
    backward = lengths(reversed(series))[::-1]
    return [
        [a + b - 1 >= 3 for a, b in zip(left, right, strict=True)]
        for left, right in zip(forward, backward, strict=True)
    ]


def windows(covered, duration):
    """Apply the same clock, coverage, and gap checks to each receiver."""
    for center in range(STEP_S // 2, int(duration), STEP_S):
        a = round(max(0, center - WINDOW_S / 2) / BIN_S)
        b = min(len(covered), round((center + WINDOW_S / 2) / BIN_S))
        good = covered[a:b]
        gap = (np.diff(np.flatnonzero(np.r_[True, good, True])).max() - 1) * BIN_S
        ok = len(good) * BIN_S >= 30 and good.mean() >= 0.95 and gap <= 1.0
        yield center, slice(a, b), good.mean(), gap, ok


def track(x, covered, k, duration, min_db=8.0):
    """Return one row per decision, including periods with no reliable rhythm."""
    rows, choices = [], []
    for center, interval, coverage, gap, ok in windows(covered, duration):
        choices.append(candidates(x[interval], k, min_db) if ok else [])
        rows.append(
            dict(
                center_s=center,
                window_s=(interval.stop - interval.start) * BIN_S,
                coverage=coverage,
                empty_gap_s=gap,
                usable=int(ok),
            )
        )
    support = _persistent([[f for f, _ in peaks] for peaks in choices])
    # Require the *pair* to persist as well. A handover is not a second track.
    pairs = [sorted(f for f, _ in peaks) if len(peaks) == 2 else [] for peaks in choices]
    pair_support = _persistent_pairs(pairs)
    for row, peaks, mask, pair in zip(rows, choices, support, pair_support, strict=True):
        kept = [p for p, use in zip(peaks, mask, strict=True) if use]
        if not pair:
            kept = kept[:1]
        row.update(
            n=len(kept),
            primary=kept[0][0] if kept else None,
            primary_db=kept[0][1] if kept else None,
            secondary=kept[1][0] if len(kept) == 2 else None,
            secondary_db=kept[1][1] if len(kept) == 2 else None,
        )
    return rows


def _persistent_pairs(pairs):
    valid = [False] * len(pairs)
    for i in range(len(pairs) - 2):
        run = pairs[i : i + 3]
        if all(run) and np.abs(np.diff(run, axis=0)).max() <= MAX_STEP:
            valid[i : i + 3] = [True] * 3
    return valid


def _times(ticks, host, block):
    device = (ticks - ticks[0]) / 1e6
    return device + np.median((host - block["start_ns"]) / 1e9 - device)


def _usb(session, block):
    stream = block["streams"]["external"]
    bits, size = stream["bits"], stream["count"]
    if bits not in (8, 12) or size <= 0:
        raise ValueError("Expected a V9 LLTF stream")
    iq = np.empty((size, 53 if bits == 8 else 26, 2), dtype=np.int16)
    ticks = np.empty(size, dtype=np.int64)
    host = np.empty_like(ticks)
    count = 0
    for p in iter_v9_packets(session / stream["file"]):
        if (
            p.ltf_type != "lltf"
            or not p.csi_fresh
            or p.v9.precision != bits
            or p.v9.estimate_count != 1
            or p.v9.source_name != block["source"]
            or len(p.raw_payload) != 106
        ):
            raise ValueError("Expected single-source C5 LLTF with 106-byte driver records")
        if count >= size:
            raise ValueError("More packets than expected in summary")
        iq[count] = decode_v9(p).reshape(-1, 2)
        ticks[count] = p.device_ticks_us
        host[count] = p.host_monotonic_ns
        count += 1
    if count != size:
        raise ValueError("Packet count disagrees with summary")
    return _times(ticks, host, block), iq


def _reference(session, block):
    stream = block["streams"]["wifi_raw"]
    chunks = list(iter_capture(session / stream["file"]))
    rec = np.concatenate([r for r, _ in chunks])
    if len(rec) != stream["count"] or (rec["bits"] != 8).any() or (rec["role"] != 2).any():
        raise ValueError("Expected an 8-bit Wi-Fi Raw ACK reference")
    ticks = rec["uptime_us"].astype(np.int64)
    return _times(ticks, rec["host_ns"].astype(np.int64), block), np.concatenate(
        [p for _, p in chunks]
    )


def lltf_views(iq, bits, ack):
    """Produce native and same-packet controls from complete signed driver pairs."""
    even = TONES[EVEN]
    if ack:
        # In this C5 ACK layout, DC occupies slot 13. Only one word of the
        # last pair is present. Never use a fabricated quadrature for +26.
        even = even[:-1]
    if bits == 8:
        if np.any(iq[:, 26]):
            raise ValueError("Unexpected 8-bit DC slot")
        iq = np.delete(iq, 26, axis=1)
        yield "native", iq, TONES
        yield "matched", iq[:, EVEN][:, : len(even)], even
    else:
        if ack:
            if np.any(iq[:, 13]):
                raise ValueError("Unexpected 12-bit ACK layout")
            iq = np.delete(iq, 13, axis=1)
        yield "native", iq, even
        # Adjacent blocks show an approximately eightfold component scale.
        yield "rounded", np.rint(iq / 8).clip(-128, 127).astype(np.int16), even


def views(session, block):
    """Also run paired controls. Simulated quantization does not emulate the PHY."""
    t, iq = _usb(session, block)
    ack = block["source"] == "ack"
    for name, pairs, tones in lltf_views(iq, block["streams"]["external"]["bits"], ack):
        yield name, t, pairs, tones
    if (block["streams"].get("wifi_raw") or {}).get("count"):
        t, iq = _reference(session, block)
        yield "reference", t, iq, TONES


def analyze(session, block):
    duration = (block["end_ns"] - block["start_ns"]) / 1e9
    start = block["start_unix_ns"] / 1e9
    output = []
    for view, t, iq, tones in views(session, block):
        x, covered = profiles(t, iq, tones, duration)
        for row in track(x, covered, len(tones), duration):
            utc = datetime.fromtimestamp(start + row["center_s"], timezone.utc)
            output.append(
                dict(
                    ordinal=block["ordinal"],
                    usb_source=block["source"],
                    usb_bits=block["streams"]["external"]["bits"],
                    time_utc=utc.isoformat(),
                    view=view,
                    tones=len(tones),
                    **row,
                )
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    summary = json.loads((args.session / "summary.json").read_text())
    blocks = [b for b in summary["segments"] if b["kind"] == "block"]
    if not blocks:
        parser.error("No collection blocks in session")
    if args.output.exists():
        parser.error("Choose a new output file")
    rows = []
    for block in blocks:
        rows.extend(analyze(args.session, block))
        print(f"Processed block {block['ordinal']}", flush=True)
    if not rows:
        parser.error("No decisions in session")
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
