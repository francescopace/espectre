#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Offline HT20 and VHT20 phase and stationary-presence experiment. No production artifacts.

Choose the pair, spectral bin, and fusion weights on one block. Freeze them for
the next nonoverlapping block. Compare all arms on the same recording grid.
A peak is evidence of periodicity only. No reference breathing signal is used.
With --motion-features, also compare activity levels and recurring spectral
peaks in the host motion features on the same scored blocks.
"""

import argparse
import csv
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.analyze_stationary_presence import (
    BIN_S,
    HT20_LIVE_BINS,
    MIN_WINDOW_OCCUPANCY,
    admitted_dataset_role,
    dataset_role,
    capture_path,
    load_presence_arrays,
    same_session_pairs,
    study_catalog,
    window_auc,
    window_features,
)
from tools.lib.host_feature_trackers import (
    PHASE_COHERENCE_FEATURES,
    PHASE_STEP_FEATURES,
    PhaseCoherenceTracker,
)

WIDTHS = (10, 20, 30, 60)
SEED = 20261212
TONES = np.array(HT20_LIVE_BINS) - 32
DEN, NUM = np.triu_indices(len(TONES), 1)
ADJ = np.flatnonzero(np.diff(TONES) == 1)
TOP = 8
ARMS = ("amplitude", "modulus", "phase", "phase_corrected", "complex", "corrected")
METHODS = (*ARMS, "fusion", "fusion_modulus", "shuffled", "r0_band")
MOTION_FEATURES = PHASE_STEP_FEATURES + PHASE_COHERENCE_FEATURES
BINS_PER_SECOND = 1_000_000 // PhaseCoherenceTracker.BIN_US


def unit(x):
    return x / np.maximum(np.abs(x), 1e-12)


def signals(channel, good):
    """Make guarded packet ratios before binning. Higher frequency is numerator."""
    z = np.where(good, channel, 0)
    slope = np.angle(np.sum(z[:, ADJ + 1] * z[:, ADJ].conj(), axis=1))
    corrected = z * np.exp(-1j * slope[:, None] * TONES)
    valid = good[:, DEN] & good[:, NUM]
    for name, profile in (("complex", z), ("corrected", corrected)):
        inverse = np.divide(1, profile, out=np.zeros_like(profile), where=good)
        ratio = profile[:, NUM] * inverse[:, DEN]
        yield name, ratio, valid
        if name == "complex":
            yield "modulus", np.abs(ratio), valid
        yield ("phase" if name == "complex" else "phase_corrected"), unit(ratio), valid


def bin_signals(channel, ticks, unclipped):
    """Average on device time. Keep gaps as NaN until a single block is scored."""
    if len(ticks) < 2 or np.any(np.diff(ticks) <= 0):
        raise ValueError("Expected strictly increasing timestamps in microseconds")
    slots = (ticks - ticks[0]) // round(BIN_S * 1e6)
    size = int(slots[-1]) + 1
    amplitude = np.abs(channel)
    norm = np.linalg.norm(amplitude, axis=1)
    good = unclipped & (amplitude > 0) & (amplitude >= 0.1 * norm[:, None] / np.sqrt(len(TONES)))
    output = {"amplitude": np.full((size, len(TONES)), np.nan, np.float32)}
    for name in ARMS[1:]:
        dtype = np.float32 if name == "modulus" else np.complex64
        output[name] = np.full((size, len(NUM)), np.nan, dtype)
    quality = {"packets": len(ticks), "weak_or_clipped_fraction": float(1 - good.mean())}
    raw = np.full_like(output["amplitude"], np.nan, dtype=np.complex64)
    for start in range(0, size, 100):
        lo, hi = np.searchsorted(slots, [start, start + 100])
        if lo == hi:
            continue
        indices, first = np.unique(slots[lo:hi], return_index=True)
        valid = good[lo:hi]
        tone_count = np.add.reduceat(valid, first, axis=0)
        phasor = np.where(valid, unit(channel[lo:hi]), 0)
        tone_mean = np.add.reduceat(phasor, first, axis=0) / np.maximum(tone_count, 1)
        raw[indices] = np.where(tone_count > 0, tone_mean, np.nan)
        amplitudes = amplitude[lo:hi] / np.maximum(norm[lo:hi, None], 1e-12)
        count = np.add.reduceat(norm[lo:hi] > 0, first)
        amp_mean = np.add.reduceat(amplitudes, first, axis=0) / np.maximum(count[:, None], 1)
        output["amplitude"][indices] = np.where(count[:, None] > 0, amp_mean, np.nan)
        for name, values, mask in signals(channel[lo:hi], valid):
            if name == "complex":
                counts = np.add.reduceat(mask, first, axis=0)
                divisors = np.maximum(counts, 1)
            means = np.add.reduceat(values, first, axis=0) / divisors
            output[name][indices] = np.where(counts > 0, means, np.nan)
    # Resultant lengths near one indicate stable phase inside each 100 ms bin.
    for name, trace in (
        ("raw", raw),
        ("phase", output["phase"]),
        ("phase_corrected", output["phase_corrected"]),
    ):
        quality[name + "_resultant"] = float(np.nanmedian(np.abs(trace)))
        quality[name + "_step_rad"] = float(np.nanmedian(np.abs(np.angle(trace[1:] * trace[:-1].conj()))))
    return output, quality


def block_streams(values):
    """Interpolate independently within a block. Drop weak or intermittent streams."""
    missing = ~np.isfinite(values)
    good = missing.mean(axis=0) <= 0.1
    block = values.copy()
    for col in np.flatnonzero(good & missing.any(axis=0)):
        rows = np.flatnonzero(~missing[:, col])
        if np.diff(np.r_[-1, rows, len(block)]).max() > 6:
            good[col] = False
        else:
            gaps = np.flatnonzero(missing[:, col])
            block[gaps, col] = np.interp(gaps, rows, block[rows, col])
    block[:, ~good] = 0
    return block, good


def spectrum(x, nfft=None):
    """Detrend both quadratures and report one-sided power, excluding DC and Nyquist."""
    t = np.linspace(-1, 1, len(x), dtype=np.float32)
    y = x - x.mean(axis=0)
    y -= t[:, None] * (np.einsum("i,ij->j", t, y) / (t @ t))
    y *= np.hanning(len(x)).astype(np.float32)[:, None]
    real = np.fft.rfft(y.real, n=nfft, axis=0)[1:-1]
    imag = np.fft.rfft(y.imag, n=nfft, axis=0)[1:-1] if np.iscomplexobj(y) else None
    power = np.abs(real) ** 2
    if imag is not None:
        power += np.abs(imag) ** 2
    return real, imag, power


def fractions(power):
    return power / np.maximum(power.sum(axis=0), 1e-16)


def weights(real, imag, ids, peak):
    """Matched spectral weights. Phase-align and downweight noisy quadratures."""
    x = real[:, ids] if imag is None else np.column_stack((real[:, ids], imag[:, ids]))
    return np.conj(x[peak]) / np.maximum(np.sum(np.abs(x) ** 2, axis=0), 1e-16)


def coherent_power(real, imag, ids, weight):
    x = real[:, ids] if imag is None else np.column_stack((real[:, ids], imag[:, ids]))
    return np.abs(np.einsum("ij,j->i", x, weight)) ** 2


def select_group(power, band):
    """Find eight streams with a common high-power frequency on the past block."""
    score = fractions(power)[band]
    best = np.argsort(-score, axis=1, kind="stable")[:, :TOP]
    ranked = np.take_along_axis(score, best, axis=1)
    row = ranked.sum(axis=1).argmax()
    return best[row], int(band[row])


def motion_traces(csi, ticks):
    """Read the host motion features at each closed device-time bin."""
    tracker = PhaseCoherenceTracker(1_000_000, include_steps=True)
    if tracker.BIN_US != round(BIN_S * 1e6):
        raise ValueError("Phase and presence bin widths must match")
    offsets = ticks - ticks[0]
    counts = np.bincount(offsets // tracker.BIN_US)
    values = np.empty((len(counts), len(MOTION_FEATURES)))
    start = 0
    for i, stop in enumerate(np.cumsum(counts)):
        for packet, timestamp in zip(csi[start:stop], offsets[start:stop], strict=True):
            tracker.process_packet(packet, timestamp)
        # Close even an empty bin without consuming a packet from the next bin.
        tracker.process_packet(None, (i + 1) * tracker.BIN_US)
        values[i] = (tracker.step, tracker.normalized, *(tracker.values[k] for k in PHASE_COHERENCE_FEATURES))
        start = stop
    return values, counts >= 2


def motion_block(values, occupied, previous):
    """Measure sustained activity and recurrence independently for each feature."""
    n = len(values)
    # Keep only full one-second windows inside this block. Direct scores use
    # disjoint seconds. Spectra use the full 10 Hz trace on the original grid.
    trace = values[BINS_PER_SECOND - 1:]
    levels = np.median(trace[::BINS_PER_SECOND], axis=0)
    hz = np.fft.rfftfreq(n, BIN_S)[1:-1]
    band = np.flatnonzero((hz >= 1 / 6 - 1e-9) & (hz <= 0.5 + 1e-9))
    power = fractions(spectrum(trace, nfft=n)[2])
    power[:, np.ptp(trace, axis=0) == 0] = 0
    peaks = band[np.argmax(power[band], axis=0)]
    usable = bool(np.mean(occupied) >= MIN_WINDOW_OCCUPANCY)
    scores = {}
    if previous is not None:
        chosen, strength, valid = previous
        for j, name in enumerate(MOTION_FEATURES):
            scores[name] = dict(score=levels[j], usable=usable)
            # A flat trace has no evidence for a recurring frequency.
            found = strength[j] > 0
            scores[name + "_peak"] = dict(
                score=power[chosen[j], j] if found else 0.0,
                # Expected score for a uniformly chosen frequency in the same band.
                band_mean=float(power[band, j].mean()),
                usable=valid and usable,
                selected_hz=hz[chosen[j]] if found else None,
                repeated=bool(found and chosen[j] == peaks[j] and power[peaks[j], j] > 0),
                selection_score=strength[j],
            )
    return (peaks, power[peaks, np.arange(len(peaks))], usable), scores


def evaluate_block(block, past, rng, *, motion_features=False):
    n = len(block["amplitude"])
    hz = np.fft.rfftfreq(n, BIN_S)[1:-1]
    band = np.flatnonzero((hz >= 1 / 6 - 1e-9) & (hz <= 0.5 + 1e-9))
    next_selection, scores = {}, {}

    def record(name, power, valid):
        ids, peak, _, train_score = past[name]
        usable = bool(train_score > 0 and valid[ids].all() and power.sum() > 0)
        score = float(fractions(power)[peak]) if usable else None
        test_peak = band[np.argmax(power[band])]
        tones = (
            str(TONES[ids[0]])
            if name == "amplitude"
            else " ".join(f"{TONES[NUM[i]]}/{TONES[DEN[i]]}" for i in ids)
        )
        scores[name] = dict(
            score=score,
            usable=usable,
            selected_hz=hz[peak],
            repeated=bool(usable and peak == test_peak),
            selection_score=train_score,
            tones=tones,
        )

    def fuse(name, fft, valid, ids, peak):
        real, imag, power = fft
        if past:
            chosen, _, weight, _ = past[name]
            record(name, coherent_power(real, imag, chosen, weight), valid)
        weight = weights(real, imag, ids, peak)
        training = (
            fractions(coherent_power(real, imag, ids, weight))[peak]
            if valid[ids].all() and np.all(power[peak, ids] > 0)
            else 0
        )
        next_selection[name] = ids, peak, weight, float(training)

    for name in ARMS:
        x, valid = block_streams(block[name])
        if name == "amplitude":
            if past:
                base = (
                    window_features(x.astype(float))[0]
                    if np.ptp(x, axis=0).max() > 0
                    else {}
                )
                scores["r0_band"] = dict(score=base.get("breath_band_fraction", 0.0), usable=bool(valid.all()))
                if motion_features:
                    scores["r0_energy"] = dict(score=base.get("micro_motion_energy", 0.0), usable=bool(valid.all()))
        if name in ("phase", "phase_corrected"):
            x = unit(x)
        fft = spectrum(x)
        power = fft[2]
        if past:
            record(name, power[:, past[name][0][0]], valid)
        current = fractions(power)[band]
        row, stream = np.unravel_index(current.argmax(), current.shape)
        next_selection[name] = np.array([stream]), band[row], None, float(current[row, stream])
        if name == "modulus":
            modulus = fft
        if name == "corrected":
            ids, peak = select_group(power, band)
            fuse("fusion", fft, valid, ids, peak)
            fuse("fusion_modulus", modulus, valid, ids, peak)
            shuffled = spectrum(x[rng.permutation(n)])
            fuse("shuffled", shuffled, valid, *select_group(shuffled[2], band))
    return next_selection, scores


def analyze_capture(label, entry, *, motion_features=False):
    path = capture_path(label, entry)
    arrays = load_presence_arrays(path, entry)
    ticks = arrays["device_ticks_us"].astype(np.int64)
    iq = arrays["csi_data"].reshape(len(ticks), 64, 2)[:, HT20_LIVE_BINS].astype(np.float32)
    channel = iq[:, :, 1] + 1j * iq[:, :, 0]
    signals_by_arm, quality = bin_signals(channel, ticks, np.max(np.abs(iq), axis=2) < 127)
    if motion_features:
        traces, occupied = motion_traces(arrays["csi_data"], ticks)
    identity = dict(filename=entry["filename"], chip=entry["chip"], label=label, role=dataset_role(entry))
    quality.update(
        identity,
        channel=int(np.median(arrays["channel"])),
        rssi_dbm=float(np.median(arrays["rssi_dbm"])),
        environment=entry.get("environment"),
        collected_at=entry.get("collected_at"),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    rows = []
    for width in WIDTHS:
        count = round(width / BIN_S)
        rng = np.random.default_rng([SEED, width, int(quality["sha256"][:8], 16)])
        past = {}
        previous = None
        for start in range(0, len(signals_by_arm["amplitude"]) - count + 1, count):
            block = {name: x[start : start + count] for name, x in signals_by_arm.items()}
            past, results = evaluate_block(block, past, rng, motion_features=motion_features)
            if motion_features:
                previous, extra = motion_block(
                    traces[start:start + count], occupied[start:start + count], previous
                )
                results.update(extra)
            shared = all(r["usable"] for r in results.values())
            for name, result in results.items():
                rows.append(
                    dict(
                        **identity,
                        window_s=width,
                        start_s=start * BIN_S,
                        method=name,
                        shared=shared,
                        **result,
                    )
                )
    return quality, rows


def comparisons(info, records):
    """Compare disjoint scoring blocks per pair or recording medians across the catalog."""
    index = {}
    for row in records:
        if not row["shared"]:
            continue
        filename, width, method = row["filename"], row["window_s"], row["method"]
        index.setdefault((filename, width, method), []).append(row["score"])
        if method.endswith("_peak"):
            band = method.removesuffix("_peak") + "_band"
            index.setdefault((filename, width, band), []).append(row["band_mean"])
    methods = (*METHODS, *sorted({key[2] for key in index}.difference(METHODS)))

    def contrast(scope, chip, empty, presence, gap=None):
        for width in WIDTHS:
            for name in methods:

                def values(entries, width=width, name=name):
                    files = [index.get((e["filename"], width, name), []) for e in entries]
                    files = [f for f in files if f]
                    if not files:
                        return np.array([])
                    if scope == "catalog":
                        return np.array([np.median(f) for f in files])
                    return np.asarray(files[0])

                a, b = values(empty), values(presence)
                if not a.size or not b.size:
                    continue
                yield dict(
                    scope=scope,
                    chip=chip,
                    empty=empty[0]["filename"] if scope != "catalog" else "",
                    presence=presence[0]["filename"] if scope != "catalog" else "",
                    gap_min=gap,
                    window_s=width,
                    method=name,
                    n_empty=len(a),
                    n_presence=len(b),
                    auc=window_auc(a, b),
                    false_presence=float(np.mean(a >= np.median(b))),
                    missed_presence=float(np.mean(b <= np.median(a))),
                    empty_median=np.median(a),
                    presence_median=np.median(b),
                )

    for x, y, gap in same_session_pairs(info, 60, include_excluded=True):
        scope = "paired" if admitted_dataset_role(x) and admitted_dataset_role(y) else "excluded"
        if info.get("daytime_c5"):
            scope = "daytime_c5"
        yield from contrast(scope, x["chip"], [x], [y], gap)
    for chip in sorted({row["chip"] for row in records}):
        empty, presence = (
            [e for e in info["files"][label] if e["chip"] == chip and admitted_dataset_role(e)]
            for label in ("empty", "static_presence")
        )
        if chip == "C5":
            for x in empty:
                for y in presence:
                    if x["device_id"] == y["device_id"] and x["environment"] == y["environment"]:
                        gap = datetime.fromisoformat(x["collected_at"]) - datetime.fromisoformat(
                            y["collected_at"]
                        )
                        if abs(gap.total_seconds()) > 3600:
                            yield from contrast("c5_context", chip, [x], [y], abs(gap.total_seconds()) / 60)
        if empty and presence:
            yield from contrast("catalog", chip, empty, presence)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--chip", help="limit the experiment to one chip, e.g. C5")
    parser.add_argument("--motion-features", action="store_true",
                        help="also measure one-second phase features and their spectral persistence")
    parser.add_argument("--daytime-c5", action="store_true", help="compare all same-channel daytime C5 trials from Hugging Face")
    args = parser.parse_args()
    if args.daytime_c5 and args.chip and args.chip.upper() != "C5":
        parser.error("--daytime-c5 requires C5")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    info = study_catalog(args.daytime_c5)
    captures, scores = [], []
    for label in ("empty", "static_presence"):
        if args.chip:
            info["files"][label] = [e for e in info["files"][label] if e["chip"] == args.chip.upper()]
    entries = [(label, e) for label in ("empty", "static_presence") for e in info["files"][label]]
    if not entries:
        parser.error("No captures found")
    for label, entry in sorted(entries, key=lambda item: item[1]["chip"] != "C5"):
        quality, rows = analyze_capture(label, entry, motion_features=args.motion_features)
        captures.append(quality)
        scores.extend(rows)
        print(f"{len(captures)}/{len(entries)} {entry['filename']} {len(rows)} scores", flush=True)
    write_csv(args.output_dir / "captures.csv", captures)
    write_csv(args.output_dir / "windows.csv", scores)
    write_csv(args.output_dir / "contrasts.csv", list(comparisons(info, scores)))


if __name__ == "__main__":
    main()
