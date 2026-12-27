# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare paired periodic signals before and after the room was cleared."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

from tools.c5_lltf import compare_profiles as replay
from tools.c5_lltf import track_breathing as tr
from tools.c5_lltf.width_breathing import robust
from tools.lib.presence_dataset import PresenceDataset

FILTER = signal.butter(3, [0.1, 1.1], fs=10, btype="bandpass", output="sos")


def peak(x, nfft=1200):
    """Dominant normalized magnitude frequency from 8 to 60 cycles/min at 10 Hz."""
    y = signal.detrend(x, axis=0) * np.hanning(len(x))[:, None]
    bins = np.arange(8 * nfft // 600, 60 * nfft // 600 + 1)
    power = (abs(np.fft.rfft(y, n=nfft, axis=0)[bins]) ** 2).sum(axis=1)
    i = power.argmax()
    return bins[i] * 600 / nfft, 10 * np.log10(
        max(power[i], 1e-14) / max(np.median(power), 1e-14)
    )


def component(x):
    y = robust(signal.sosfiltfilt(FILTER, x, axis=0))
    _, axes = np.linalg.eigh(y.T @ y)
    wave = (y @ axes[:, -1])[25:-25]
    wave -= wave.mean()
    return wave / max(np.linalg.norm(wave), 1e-12)


def profile(t, iq, tones, duration):
    x, ok = tr.profiles(t, iq, tones, duration)
    return x[:, : len(tones)], ok


def screen(links, offset):
    signals = []
    result = dict(start_s=offset / 10)
    valid = True
    for name, (x, ok) in links.items():
        window = slice(offset, offset + 600)
        part = x[window]
        mask = ok[window]
        if len(part) != 600:
            raise ValueError("Incomplete minute")
        gap = (np.diff(np.flatnonzero(np.r_[True, mask, True])).max() - 1) / 10
        result[name + "_coverage"] = mask.mean()
        result[name + "_gap_s"] = gap
        valid = valid and mask.mean() >= 0.95 and gap <= 1
        freq, db = peak(part)
        result[name + "_cpm"] = freq
        result[name + "_db"] = db
        result[name + "_delta"] = max(
            abs(peak(half)[0] - freq) for half in np.split(part, 2)
        )
        result[name + "_fine_cpm"] = peak(part, 4800)[0]
        signals.append(component(part))
    a, b = signals
    # Compare zero lag with all other circular shifts of the same filtered minute.
    corrs = abs(np.fft.irfft(np.fft.rfft(a) * np.fft.rfft(b).conj(), n=len(a)))
    result.update(
        valid=valid, correlation=corrs[0], shifts_ge=int((corrs[1:] >= corrs[0]).sum())
    )
    result["match"] = (
        valid
        and abs(result["ap_cpm"] - result["ack_cpm"]) <= 1
        and all(result[k + "_db"] >= 6 and result[k + "_delta"] <= 2 for k in links)
    )
    result["coherent"] = result["match"] and corrs[0] >= 0.5
    return result


def public(directory):
    for rx, ref, _ in replay.recordings(PresenceDataset(directory), 13, None):
        duration = rx["duration_us"] / 1e6
        if rx["traffic_path"] != "ap_unicast" or rx["condition"] not in (
            "uncertain",
            "empty",
        ):
            raise ValueError("Unexpected session-13 control")
        links = {}
        for name, row in (("ap", rx), ("ack", ref)):
            raw, t, _, _ = replay.read(row)
            _, iq, tones = next(replay.views(raw, row))
            links[name] = profile((t - row["start_us"]) / 1e6, iq, tones, duration)
        for offset in range(0, int(duration) - 59, 5):
            yield dict(
                block=rx["block"],
                condition=rx["condition"],
                profile=rx["profile"],
                **screen(links, offset * 10),
            )


def local(session, block, start):
    """Inspect one preselected minute without disclosing wall clocks or IDs."""
    blocks = json.loads((session / "summary.json").read_text())["segments"]
    (row,) = [
        r
        for r in blocks
        if r["kind"] == "block" and r["ordinal"] == block and r["status"] == "complete"
    ]
    duration = (row["end_ns"] - row["start_ns"]) / 1e9
    if row["source"] != "ap_unicast" or not 0 <= start <= duration - 60:
        raise ValueError("Select one complete AP unicast LLTF minute")
    links = {}
    for view, t, iq, tones in tr.views(session, row):
        if view in ("native", "reference"):
            links["ap" if view == "native" else "ack"] = profile(t, iq, tones, duration)
    if set(links) != {"ap", "ack"}:
        raise ValueError("Both receiver and ACK reference are required")
    yield dict(
        block=block,
        condition="uncertain",
        profile="lltf",
        **screen(links, round(start * 10)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset-dir", type=Path)
    source.add_argument("--lltf-dir", type=Path)
    parser.add_argument("--block", type=int)
    parser.add_argument("--start-s", type=float)
    args = parser.parse_args()
    if args.lltf_dir:
        if args.block is None or args.start_s is None:
            parser.error("Supply --block and --start-s for local LLTF")
        rows = local(args.lltf_dir, args.block, args.start_s)
    else:
        if args.block is not None or args.start_s is not None:
            parser.error("Block and start apply only to --lltf-dir")
        rows = public(args.dataset_dir)
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=first)
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
