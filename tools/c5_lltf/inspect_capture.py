#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Inspect private C5 LLTF driver captures before ESPectre normalization.

Each JSON line describes one file. Profile spread is the RMS distance from
the mean of unit-length magnitude vectors. It includes both changes in the
channel and noise. The even-tone comparison assumes Espressif's 12-bit grid:
https://github.com/espressif/esp-idf/issues/18982#issuecomment-5420118269
"""

import argparse
from collections import Counter
from collections.abc import Iterator
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np


SAMPLE = struct.Struct("<4sBBBBbbBBIIQI128s")
RECORD = np.dtype([
    ("host_ns", "<u8"), ("magic", "S4"), ("role", "u1"), ("bits", "u1"),
    ("channel", "u1"), ("rate", "u1"), ("rssi", "i1"), ("noise_floor", "i1"),
    ("length", "u1"), ("reserved", "u1"), ("seq", "<u4"), ("rx_us", "<u4"),
    ("uptime_us", "<u8"), ("drops", "<u4"), ("payload", "u1", (128,)),
])
LENGTHS = {8: (106,), 12: (104, 106, 108)}
EVEN = np.r_[np.arange(-26, 0), np.arange(1, 27)] % 2 == 0


def _components(payload: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        # C5 compact LLTF is centered. Skip only the middle DC pair.
        pairs = payload[:, :106].view(np.int8).reshape(-1, 53, 2)
        return np.delete(pairs, 26, axis=1).astype(np.int16)
    words = payload[:, :104].view("<u2")
    low = (words & 0xFFF).astype(np.int16)
    return ((low ^ 0x800) - 0x800).reshape(-1, 26, 2)


def decode(payload: bytes, bits: int) -> np.ndarray:
    """Return signed driver pairs in capture order, without assuming I/Q order."""
    if len(payload) not in LENGTHS.get(bits, ()):
        raise ValueError(f"unexpected {bits}-bit LLTF length {len(payload)}")
    return _components(np.frombuffer(payload, dtype=np.uint8)[None, :], bits)[0]


def iter_capture(path: Path | str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield raw record batches and signed pairs (packets, active tones, 2).

    The original payload including any trailing bytes remains in records['payload'].
    """
    first = None
    with Path(path).open("rb") as stream:
        while data := stream.read(RECORD.itemsize * 4096):
            if len(data) % RECORD.itemsize:
                raise ValueError("truncated record")
            rows = np.frombuffer(data, dtype=RECORD)
            if first is None:
                first = rows[0]
            bits = int(first["bits"])
            if (rows["magic"] != b"CSI1").any() or rows["reserved"].any():
                raise ValueError("invalid magic or reserved field")
            if first["role"] not in (1, 2) or not first["channel"]:
                raise ValueError("invalid role or channel")
            for name in ("role", "bits", "channel", "rate"):
                if (rows[name] != first[name]).any():
                    raise ValueError(f"mixed {name} in one file")
            if not np.isin(rows["length"], LENGTHS.get(bits, ())).all():
                raise ValueError(f"invalid bit width or payload length ({bits} bits)")
            raw = rows["payload"]
            if raw[np.arange(128) >= rows["length"][:, None]].any():
                raise ValueError("nonzero record padding")
            yield rows, _components(raw, bits)
    if first is None:
        raise ValueError("empty capture")


def summarize(path: Path | str) -> dict:
    """Check packet continuity and report scale-independent capture diagnostics."""
    first = previous = None
    lengths = Counter()
    sums, valid = {}, Counter()
    count = gaps = max_gap_us = clipped = bad_upper = low_bits = nonzero_dc = 0
    for rows, pairs in iter_capture(path):
        if first is None:
            first = rows[0]
            bits = int(first["bits"])
        count += len(rows)
        lengths.update(map(int, rows["length"]))
        # Unsigned subtraction handles sequence wrap. Files may start mid-run.
        timed = rows if previous is None else np.concatenate((previous, rows))
        steps = np.diff(timed["seq"])
        if ((steps == 0) | (steps >= 2**31)).any():
            raise ValueError("duplicate or reversed sequence")
        gaps += int((steps - 1).sum())
        for field in ("host_ns", "uptime_us"):
            if (timed[field][1:] < timed[field][:-1]).any():
                raise ValueError(f"{field} went backwards")
        max_gap_us = max(max_gap_us, int(np.diff(timed["uptime_us"]).max(initial=0)))
        previous = rows[-1:]

        limit = 1 << (bits - 1)
        clipped += int(np.count_nonzero((pairs == -limit) | (pairs == limit - 1)))
        # Both precision settings can yield 106 bytes. Cross-check the
        # packing, irrespective of the width the firmware requested.
        words = rows["payload"][:, :104].view("<u2")
        # Upper bits can be zero or a sign extension of bit 11.
        bad_upper += int(np.count_nonzero((words > 0xFFF) & (words < 0xF800)))
        if bits == 12:
            low_bits += int(np.count_nonzero(words & 0xF))
        else:
            nonzero_dc += int(np.count_nonzero(rows["payload"][:, 52:54].any(axis=1)))
        magnitudes = np.linalg.norm(pairs, axis=2)
        profiles = {"all": magnitudes}
        if bits == 8:
            profiles["even"] = magnitudes[:, EVEN]
        for key, values in profiles.items():
            norms = np.linalg.norm(values, axis=1)
            usable = norms > 0
            valid[key] += int(np.count_nonzero(usable))
            sums[key] = sums.get(key, 0) + (values[usable] / norms[usable, None]).sum(axis=0)

    last = previous[-1]
    duration = int(last["uptime_us"] - first["uptime_us"]) / 1e6
    spread = {}
    for key, total in sums.items():
        # Mean squared distance of unit vectors is 1 minus the squared mean norm.
        mean = total / valid[key] if valid[key] else None
        spread[key] = math.sqrt(max(0, 1 - mean @ mean)) if mean is not None else None
    warnings = []
    if 108 in lengths:
        warnings.append("unverified 108-byte layout, only first 26 pairs decoded")
    if bits == 8 and not bad_upper and nonzero_dc > count / 2:
        warnings.append("8-bit payload resembles packed 12-bit data")
    if bits == 12 and bad_upper:
        warnings.append("unexpected upper bits in 12-bit components")
    if bits == 12 and not low_bits:
        warnings.append("all low nibbles are zero")
    if count > valid["all"]:
        warnings.append("zero-energy packets")
    if count > 1 and spread["all"] is not None and spread["all"] < 1e-7:
        warnings.append("constant normalized magnitude profile")
    return {
        "file": str(path), **{k: int(first[k]) for k in ("role", "bits", "channel", "rate")},
        "count": count, "lengths": dict(lengths), "duration_s": duration,
        "pps": (count - 1) / duration if duration else None,
        "gaps": gaps, "max_gap_us": max_gap_us,
        "queue_drops_end": int(last["drops"]), "bad_upper_bits": bad_upper if bits == 12 else None,
        "clipped_fraction": clipped / (count * pairs.shape[1] * 2),
        "zero_packets": count - valid["all"], "profile_spread": spread, "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="One capture or a directory of *.bin files")
    path = parser.parse_args().path
    paths = sorted(path.glob("*.bin")) if path.is_dir() else [path]
    if not paths:
        parser.error("no *.bin captures found")
    status = 0
    for capture in paths:
        try:
            print(json.dumps(summarize(capture)), flush=True)
        except (OSError, ValueError) as error:
            print(f"{capture}: {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
