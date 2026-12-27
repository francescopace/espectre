#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare individual and fused C5 LLTF tracks in one row per time window.

The conservative result keeps existing USB pairs, falls back to the Wi-Fi
receiver, then requires shared spectral evidence for any additional pair.
A separate ablation applies the spectral test within each receiver alone.
The rows are overlapping decisions, not independent trials or people labels.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from tools.c5_lltf import track_breathing as tracker

FREQ = tracker.FREQ[: np.flatnonzero(tracker.BAND)[-1] + 2]
IN_BAND = tracker.BAND[: len(FREQ)]


def signature(x, k):
    """Estimate the phase change between halves independently on each radio."""
    full, z = tracker.spectral_features(x, k, signatures=True)
    (left, u), (right, v) = [
        tracker.spectral_features(part, k, signatures=True) for part in np.array_split(x, 2)
    ]
    # Each vector contains all magnitude and differential-phase features of
    # one link. This inner product never mixes the receivers' phase axes.
    change = np.sum(u.conj() * v, axis=1)
    return full, z, left, right, change


def common_pair(first, second, duration):
    """Find two shared frequencies without assuming the same amplitude or phase."""
    da, za, a1, a2, ca = first
    db, zb, b1, b2, cb = second
    score = (da + db) / 2
    # Real part measures relative phase agreement and downweights unstable
    # signatures. For the single-link control this becomes |change| squared.
    consistency = (ca * cb.conj()).real
    indices = np.flatnonzero(
        IN_BAND
        & (score >= 8)
        & (np.minimum(da, db) >= 3)
        & (score > np.roll(score, 1))
        & (score >= np.roll(score, -1))
        & (consistency >= 0.5)
    )
    best = None
    for i in indices[np.argsort(-score[indices])]:
        near = abs(FREQ - FREQ[i]) <= tracker.MAX_STEP
        if min(np.max((a1 + b1)[near] / 2), np.max((a2 + b2)[near] / 2)) < 3:
            continue
        if best is None:
            best = i
            continue
        lo, hi = sorted((i, best))
        if not tracker.distinct_rates(FREQ[lo], FREQ[hi], duration):
            continue
        if score[i] - score[lo : hi + 1].min() < 3:
            continue
        similarity = (abs(np.vdot(za[i], za[best])) + abs(np.vdot(zb[i], zb[best]))) / 2
        if similarity < 0.9:
            return [FREQ[lo], FREQ[hi]]
    return []


def spectral_pairs(usb, reference):
    """Score paired and single-link spectra with the same persistence rule."""
    x, valid, k, duration = usb
    y, other_valid, l, other_duration = reference
    if len(x) != len(y) or duration != other_duration:
        raise ValueError("Both inputs must use the same block clock and bin grid")
    pairs = {"usb": [], "reference": [], "shared": []}
    for a, b in zip(
        tracker.windows(valid, duration), tracker.windows(other_valid, duration), strict=True
    ):
        _, interval, _, _, ok = a
        first = signature(x[interval], k) if ok else None
        second = signature(y[interval], l) if b[-1] else None
        seconds = (interval.stop - interval.start) * tracker.BIN_S
        # Compare spectra independently estimated on valid windows. No
        # sample-by-sample products between interpolated links are needed.
        for key, left, right in (
            ("usb", first, first),
            ("reference", second, second),
            ("shared", first, second),
        ):
            pairs[key].append(common_pair(left, right, seconds) if left and right else [])
    for key, series in pairs.items():
        support = tracker._persistent_pairs(series)
        pairs[key] = [p if ok else [] for p, ok in zip(series, support, strict=True)]
    return pairs


def _rates(row):
    return sorted(f for f in (row["primary"], row["secondary"]) if f is not None)


def _compatible(pair, rates):
    if not pair or not rates:
        return False
    if len(rates) == 2:
        return max(abs(a - b) for a, b in zip(pair, rates, strict=True)) <= tracker.MAX_STEP
    return min(abs(a - rates[0]) for a in pair) <= tracker.MAX_STEP


def _extended(rates, proposal):
    """Apply the spectral check to one receiver with its own tracked anchor."""
    if len(rates) == 2:
        return rates
    return proposal if _compatible(proposal, rates) else []


def fuse(usb, reference):
    """Preserve the two individual baselines and report the origin of each pair."""
    main = tracker.track(*usb)
    other = tracker.track(*reference)
    pairs = spectral_pairs(usb, reference)
    rows = []
    for i, (a, b) in enumerate(zip(main, other, strict=True)):
        aa, bb = _rates(a), _rates(b)
        common = pairs["shared"][i]
        candidates = [rates for rates in (aa, bb) if rates]
        aligned = bool(candidates) and all(_compatible(common, rates) for rates in candidates)
        if len(aa) == 2:
            pair, origin = aa, "usb"
        elif len(bb) == 2 and (not aa or _compatible(bb, aa)):
            pair, origin = bb, "reference"
        elif aligned:
            pair, origin = common, "shared"
        else:
            pair, origin = [], "unresolved"

        # Compare against a stronger single-radio baseline. Keep the original
        # pair when both methods can resolve the same time window.
        local_a = _extended(aa, pairs["usb"][i])
        local_b = _extended(bb, pairs["reference"][i])
        extended = pair or local_a or local_b
        row = dict(
            center_s=a["center_s"],
            window_s=a["window_s"],
            usb_usable=a["usable"],
            reference_usable=b["usable"],
            usb_primary=a["primary"],
            usb_secondary=a["secondary"],
            reference_primary=b["primary"],
            reference_secondary=b["secondary"],
            origin=origin,
            low=pair[0] if pair else None,
            high=pair[1] if pair else None,
            shared_agrees=int(aligned),
            shared_conflict=int(bool(common) and bool(candidates) and not aligned),
            usb_extended=int(bool(local_a)),
            reference_extended=int(bool(local_b)),
            extended_low=extended[0] if extended else None,
            extended_high=extended[1] if extended else None,
        )
        for key, series in pairs.items():
            proposal = series[i]
            row[f"{key}_spectral_low"] = proposal[0] if proposal else None
            row[f"{key}_spectral_high"] = proposal[1] if proposal else None
        rows.append(row)
    return rows


def analyze(session, block):
    duration = (block["end_ns"] - block["start_ns"]) / 1e9
    start = block["start_unix_ns"] / 1e9
    inputs = {}
    for view, t, iq, tones in tracker.views(session, block):
        if view in ("native", "reference"):
            inputs[view] = (*tracker.profiles(t, iq, tones, duration), len(tones), duration)
    if "reference" not in inputs:
        raise ValueError(f"Missing reference in block {block['ordinal']}")
    for result in fuse(inputs["native"], inputs["reference"]):
        utc = datetime.fromtimestamp(start + result["center_s"], timezone.utc)
        yield dict(
            ordinal=block["ordinal"],
            usb_source=block["source"],
            usb_bits=block["streams"]["external"]["bits"],
            usb_tones=inputs["native"][2],
            reference_tones=inputs["reference"][2],
            time_utc=utc.isoformat(),
            **result,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New CSV path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    summary = json.loads((args.session / "summary.json").read_text())
    rows = []
    for block in summary["segments"]:
        if block["kind"] == "block":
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
