# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare SOBI and independent spatial projections on the same C5 windows."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy import linalg, signal

from tools.c5_lltf import compare_profiles as replay
from tools.c5_lltf import track_breathing as tr
from tools.c5_lltf import width_breathing as spectrum
from tools.lib.presence_dataset import PresenceDataset

MODES = ("pca", "smooth", "smooth4", "snr", "snr4")


def spatial(rate, noise):
    """Keep modes with high energy, low first differences, or low out-of-band noise."""
    y = spectrum.robust(rate)
    gram = y.T @ y
    _, axes = linalg.eigh(gram)
    yield y @ axes[:, -1:]
    for base in (np.diff(y, axis=0), spectrum.robust(noise)):
        penalty = base.T @ base
        ridge = 0.01 * np.trace(penalty) / len(penalty) + 1e-14
        _, axes = linalg.eigh(gram, penalty + ridge * np.eye(len(penalty)))
        top = y @ axes[:, -4:]
        yield top[:, -1:]
        yield top


def amplitudes(x, tones):
    # Exclude the center and pool on each side independently. The 56-tone
    # representation has half as many samples per neighborhood as full HT40.
    use = abs(tones) >= 2
    amp = x[:, : len(tones)][:, use]
    amp /= np.maximum(np.linalg.norm(amp, axis=1, keepdims=True), 1e-12)
    live = tones[use]
    width = 4 if len(tones) == 114 else 2
    group = (abs(live) - 1) // width * np.sign(live) + (live > 0)
    weights = group[:, None] == np.unique(group)[None, :]
    return amp @ (weights / weights.sum(axis=0))


def projections(x, ok, tones, duration):
    amp = amplitudes(x, tones)
    rate = signal.sosfiltfilt(spectrum.BP, amp, axis=0)
    noise = signal.sosfiltfilt(spectrum.NOISE, amp, axis=0)
    windows = list(tr.windows(ok, duration))
    peaks = np.full((len(MODES), len(windows)), np.nan)
    for i, (_, sl, _, _, valid) in enumerate(windows):
        if valid:
            peaks[:, i] = [spectrum.peak(w) for w in spatial(rate[sl], noise[sl])]
    return {k: spectrum.persistent(row) for k, row in zip(MODES, peaks, strict=True)}


def analyze(rx, ref, full):
    duration = rx["duration_us"] / 1e6
    raw, t, _, _ = replay.read(rx)
    other, rt, _, _ = replay.read(ref)
    _, ack, ack_tones = next(replay.views(other, ref))
    reference, _ = replay.lltf_rates(
        (rt - ref["start_us"]) / 1e6, ack, ack_tones, duration
    )
    start = 0
    seconds = duration
    if not full and rx["session_id"] == "session-12":
        # The nearest 15 minutes lie at the end of HT40 block 6.
        start = 900 if rx["block"] == 6 else 0
        seconds = 900
    first = round(start / tr.BIN_S)
    sl = slice(first, first + int(np.ceil(seconds / tr.BIN_S)))
    for view, iq, tones in replay.views(raw, rx):
        if view not in ("native", "full", "pairs", "even", "odd"):
            continue
        x, ok = tr.profiles((t - rx["start_us"]) / 1e6, iq, tones, duration)
        x, ok = x[sl], ok[sl]
        sobi = tr.track(x, ok, len(tones), seconds)
        alternatives = projections(x, ok, tones, seconds)
        for i, row in enumerate(sobi):
            check = reference[start // tr.STEP_S + i]
            yield dict(
                session=rx["session_id"],
                block=rx["block"],
                condition=rx["condition"],
                profile=rx["profile"],
                view=view,
                center_s=start + row["center_s"],
                usable=row["usable"],
                reference=check if np.isfinite(check) else None,
                sobi=row["primary"],
                secondary=row["secondary"],
                **{
                    k: v[i] if np.isfinite(v[i]) else None
                    for k, v in alternatives.items()
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--session", choices=(12, 13), type=int)
    parser.add_argument("--block", type=int)
    parser.add_argument(
        "--full", action="store_true", help="Include the entire occupied HT40 blocks"
    )
    args = parser.parse_args()
    if args.block is not None and (not args.session or args.block < 1):
        parser.error("Select a session and a positive block number")
    ds = PresenceDataset(args.dataset_dir)
    writer = None
    for session in [args.session] if args.session else (12, 13):
        for rx, ref, _ in replay.recordings(ds, session, args.block):
            if rx["condition"] == "uncertain":
                if args.block:
                    parser.error("Uncertain animal intervals are excluded")
                continue
            if (
                rx["profile"] not in ("ht40", "vht20")
                or rx["traffic_path"] != "ap_unicast"
            ):
                raise ValueError("Expected a VHT20 or HT40 AP downlink")
            for row in analyze(rx, ref, args.full):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
