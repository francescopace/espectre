# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Replay the C5 precision and bandwidth experiments from the public snapshot.

Each row describes one link, representation, and interval. The simultaneous
ACK link supplies an independent periodicity check. Occupancy uses no motion
votes. The two nights use different historical detectors and signal paths.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from tools.c5_lltf import track_breathing as tr
from tools.c5_lltf import width_breathing as width
from tools.c5_lltf.inspect_capture import _components
from tools.c5_lltf.profile_entry import EarlyClock, WidthClock
from tools.lib import presence_replay as pr
from tools.lib.clocked_presence import Clocked
from tools.lib.parquet_io import decode_csi
from tools.lib.presence_dataset import REVISION, PresenceDataset
from tools.lib.temporal_csi_sampler import SPACING_HALF_SLOT
from tools.lib.temporal_replay import TemporalReplayController

LIVE = np.asarray(pr.HT20_LIVE_BINS) - 32
WIDE = np.r_[-58:-1, 2:59]
# The exporter validated each receiver packet with iter_v9_packets. The catalog
# carries its layout explicitly because both LLTF encodings occupy 106 bytes.
FORMATS = {
    3: ("vht20", 8, 20, 114),
    4: ("lltf", 8, 20, 106),
    5: ("lltf", 12, 20, 106),
    6: ("ht40", 8, 40, 234),
}


def recordings(dataset, session, block):
    rows = pq.read_table(dataset.fetch("c5-profiles/recordings.parquet"))
    events = pq.read_table(dataset.fetch("c5-profiles/annotations.parquet")).to_pylist()
    groups = {}
    seen = set()
    for row in rows.to_pylist():
        key = row["session_id"], row["block"]
        if (session and key[0] != f"session-{session}") or (block and block != key[1]):
            continue
        name = row["filename"]
        group = groups.setdefault(key, {})
        if (
            name in seen
            or row["receiver"] in group
            or not name.startswith("c5-profiles/captures/")
            or dataset.checksums.get(name) != row["sha256"]
        ):
            raise ValueError(f"Duplicate or unverified stream {name}")
        seen.add(name)
        group[row["receiver"]] = row
    if not groups:
        raise ValueError("No matching C5 blocks")
    for (sid, number), group in sorted(groups.items()):
        if set(group) != {"receiver", "reference"}:
            raise ValueError("Expected two C5 streams per block")
        rx, ref = group["receiver"], group["reference"]
        if any(rx[k] != ref[k] for k in ("start_us", "duration_us", "condition")) or (
            ref["layout"],
            ref["traffic_path"],
        ) != (4, "ack"):
            raise ValueError("Mismatched paired streams")
        relevant = [
            e for e in events if e["session_id"] == sid and number in e["blocks"]
        ]
        gaps = [
            (e["start_us"], e["end_us"])
            for e in relevant
            if e["timing"] == "exclusion_buffer"
        ]
        if len(gaps) != int(rx["condition"] == "mixed"):
            raise ValueError("Missing or unexpected exclusion")
        for r in (rx, ref):
            r["path"] = dataset.fetch(r["filename"])
        yield rx, ref, gaps


def read(row):
    table = pq.ParquetFile(row["path"]).read(use_threads=False)
    raw = decode_csi(table["payload"])
    observed = (row["profile"], row["bits"], row["width_mhz"], raw.shape[1])
    if (
        FORMATS.get(row["layout"]) != observed
        or row["channel"] != 40
        or len(raw) != row["packet_count"]
        or any(c.null_count for c in table.columns)
    ):
        raise ValueError(f"Unexpected capture {row['filename']}")
    t = table["device_ticks_us"].to_numpy().astype("i8")
    radio = table["wifi_rx_ts_us"].to_numpy().astype("i8")
    host = table["host_elapsed_us"].to_numpy().astype("i8")
    if np.any(np.diff(t) <= 0) or np.any(np.diff(radio) % (1 << 32) >= 1 << 31):
        raise ValueError("Ambiguous packet order")
    # Keep the device cadence and use host time only to place each stream.
    offset = host - t
    shift = int(np.median(offset))
    pad = max(100_000, int(np.percentile(abs(offset - shift), 99)))
    return raw, t + shift, radio, pad


def views(raw, row):
    if row["profile"] == "lltf":
        if row["bits"] == 12:
            iq = _components(raw.view(np.uint8), 12)
        else:
            iq = raw.reshape(-1, 53, 2)
        yield from tr.lltf_views(iq, row["bits"], row["traffic_path"] == "ack")
    elif row["profile"] == "vht20":
        iq = raw.reshape(-1, 57, 2)
        if iq[:, 28].any():
            raise ValueError("Unexpected VHT20 DC")
        yield "native", iq[:, 28 + LIVE], LIVE
        yield "center52", iq[:, 28 + tr.TONES], tr.TONES
    else:
        iq = raw.reshape(-1, 117, 2)
        if iq[:, 57:60].any():
            raise ValueError("Unexpected HT40 center")
        yield "full", iq[:, 58 + WIDE], WIDE
        # Compare two physical half-bands on the same HT40 packets.
        yield "lower52", iq[:, 26 + tr.TONES], tr.TONES
        yield "upper52", iq[:, 90 + tr.TONES], tr.TONES
        idx = 58 + 2 * LIVE
        even = iq[:, idx]
        odd = iq[:, idx + np.sign(LIVE)]
        yield "even", even, LIVE
        yield "odd", odd, LIVE
        # Both 56-tone projections omit the two outermost tones. Sum in
        # int16 and round signed means away from zero at half-integer ties.
        total = even.astype(np.int16) + odd
        yield "pairs", np.sign(total) * ((np.abs(total) + 1) // 2), LIVE


def compact(iq):
    packed = np.zeros((len(iq), 64, 2), dtype=iq.dtype)
    packed[:, 32 + LIVE] = iq
    return pr._features(packed.reshape(len(iq), 128))


def phase14(iq):
    """Replace phase closure with the difference of two equal-lag half-band phases."""
    result = compact(iq)
    z = iq[..., 1] + 1j * iq[..., 0]
    mag = np.abs(z)
    floor = (0.1 - 1e-12) * np.linalg.norm(mag, axis=1, keepdims=True) / np.sqrt(56)
    good = (np.abs(iq).max(axis=2) < 127) & (mag > 0) & (mag >= floor)
    halves = np.where(good, z, 0).reshape(len(iq), 2, 28)
    cross = (halves[:, :, 14:] * halves[:, :, :14].conj()).sum(-1)
    unit = cross / np.maximum(np.abs(cross), 1e-14)
    phase = unit[:, 1] * unit[:, 0].conj()
    result[:, 15], result[:, 16] = phase.real, phase.imag
    return result


def feature_plan(tones, bits):
    """Keep actual LLTF neighbors or scale the 56-tone plan to the full HT40 band."""
    if np.array_equal(tones, LIVE):
        return compact
    n = len(tones)
    if n == 114:
        position = (np.arange(n) + 0.5) * 56 / n
        slots = LIVE[position.astype(int)]
        cut = round(18 * n / 56)
        splits = [cut, n - cut]
    else:
        slots = tones
        position = np.searchsorted(LIVE, tones) + 0.5
        splits = np.searchsorted(position, [18, 38])
    weights = np.zeros((n, 12))
    for j, (center, neighbors, _, include) in enumerate(pr._AMPLITUDE_PLAN):
        locations = list(neighbors) + ([center] if include else [])
        weights[:, j] = np.isin(slots, np.asarray(locations) // 2 - 32)
    if np.any(weights.sum(0) == 0):
        raise ValueError("Unobserved amplitude neighborhood")
    weights /= weights.sum(0)
    basis = np.cos(np.pi * position[:, None] * np.arange(1, 4) / 56) * np.sqrt(2 / n)
    step = tones[1] - tones[0]
    adj = np.flatnonzero(np.diff(tones) == step)

    def unit(v):
        return v / np.maximum(np.abs(v), 1e-12)

    def extract(iq):
        raw = iq.astype(float)
        mag = np.hypot(raw[:, :, 0], raw[:, :, 1])
        amp = mag @ weights
        norm = np.linalg.norm(mag, axis=1, keepdims=True)
        good = (
            (np.abs(raw).max(2) < (1 << (bits - 1)) - 1)
            & (mag > 0)
            & (mag >= (0.1 - 1e-12) * norm / np.sqrt(n))
        )
        h = np.where(good, raw[:, :, 1] + 1j * raw[:, :, 0], 0)
        slope = np.angle(np.sum(h[:, adj + 1] * h[:, adj].conj(), axis=1)) / step
        corrected = h * np.exp(-1j * slope[:, None] * tones)
        left, center, right = [
            unit(v.sum(1)) for v in np.split(corrected, splits, axis=1)
        ]
        closure = left * right * center.conj() ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.column_stack(
                (
                    amp / amp.sum(1, keepdims=True),
                    (mag / norm) @ basis,
                    closure.real,
                    closure.imag,
                )
            )

    return extract


def admission(t, radio):
    sampler = TemporalReplayController(100, 1000)
    sampler.sampler.set_spacing(SPACING_HALF_SLOT)
    idx = []
    for stamp in radio:
        item = sampler.admit({"wifi_rx_ts_us": int(stamp)})
        if item is not None:
            idx.append(item.packet_index)
    last = sampler.finish()
    if last is not None:
        idx.append(last.packet_index)
    origin = t[idx[0]]
    return origin, (
        t[idx] - origin,
        np.asarray(idx),
        int((t[-1] - origin) // pr.TICK_US),
    )


def presence(groups, factory):
    detector = factory()
    states, stable = [], []
    for g in groups:
        for sig, noise in g:
            tick = detector.push(sig, noise)
        on = tick.on if isinstance(detector, Clocked) else tick.occupied
        states.append(-1 if on is None else int(on))
        stable.append(tick.valid_bins == 110)
    state = np.array(states)
    full = state[np.asarray(stable, dtype=bool)]
    return dict(
        on=sum(state == 1),
        off=sum(state == 0),
        unknown=sum(state == -1),
        stable_on=sum(full == 1),
        stable_ticks=len(full),
    )


def lltf_rates(t, iq, tones, duration):
    x, valid = tr.profiles(t, iq, tones, duration)
    rows = tr.track(x, valid, len(tones), duration)
    return np.array([r["primary"] for r in rows], dtype=float), sum(
        r["n"] == 2 for r in rows
    )


def intervals(row, gaps, pad):
    """Restart both detectors around a reported entry, including transport uncertainty."""
    start = row["start_us"]
    end = start + row["duration_us"]
    if gaps:
        a, b = gaps[0]
        if not start < a - pad < b + pad < end:
            raise ValueError("Exclusion outside block")
        yield "before", start, a - pad
        yield "after", b + pad, end
        return
    yield "full", start, end


def score(rates, reference):
    if rates.shape != reference.shape:
        raise ValueError("Mismatched receiver windows")
    error = abs(reference - rates)
    return dict(
        reports=np.isfinite(rates).sum(),
        agree=(error <= 1.5).sum(),
        conflict=(error > 1.5).sum(),
    )


def spans(row, label, duration):
    """Use all data, then the HT40 half next to each 15-minute VHT20 recording."""
    yield label, slice(None), slice(None), slice(None), duration
    if row["session_id"] == "session-12" and row["profile"] == "ht40":
        tail = row["block"] == 6
        # Both radios supply 90 ten-second estimates per half. Match the 179
        # complete presence decisions actually available on the VHT20 link.
        offset = 900 if tail else 0
        bins = slice(round(offset / tr.BIN_S), round((offset + 900) / tr.BIN_S))
        windows = slice(offset // tr.STEP_S, (offset + 900) // tr.STEP_S)
        yield (
            "matched",
            slice(-179, None) if tail else slice(0, 179),
            bins,
            windows,
            900,
        )


def compare_view(row, label, duration, grid, ts, region, baseline, view):
    name, iq, tones = view
    times, idx, ticks, sl = grid
    iq = np.ascontiguousarray(iq)
    bits = 8 if name == "rounded" else row["bits"]
    frames = pr._bins(times, iq, idx, ticks, feature_fn=feature_plan(tones, bits))[sl]
    is_lltf = row["profile"] == "lltf"
    tuned = None
    double = None
    if is_lltf:
        primary, double = lltf_rates(ts, iq[region], tones, duration)
    else:
        mag, phase, ok = width.features(ts, iq[region], tones, duration)
        compact_mag, compact_phase = width.pooled(mag, phase)
        if name == "pairs":
            tuned = pr._bins(times, iq, idx, ticks, feature_fn=phase14)[sl]
        elif name == "native":
            tuned = frames

    for segment, g, f, w, seconds in spans(row, label, duration):
        check = baseline[w]
        if is_lltf:
            votes = presence(frames[g], lambda: Clocked("5g"))
            rates = primary
        else:
            votes = presence(frames[g], EarlyClock)
            rates = width.estimate(compact_mag[f], compact_phase[f], ok[f], seconds)
        result = dict(
            revision=REVISION,
            session=row["session_id"],
            block=row["block"],
            segment=segment,
            condition="empty" if row["condition"] == "mixed" else row["condition"],
            source=row["traffic_path"],
            profile=row["profile"],
            bits=row["bits"],
            view=name,
            tones=len(tones),
            **votes,
            tuned_on=None,
            tuned_off=None,
            tuned_unknown=None,
            windows=len(rates),
            two_rates=double,
            reference=np.isfinite(check).sum(),
            **score(rates, check),
            unpooled_reports=None,
            unpooled_agree=None,
            unpooled_conflict=None,
        )
        if tuned is not None:
            test = presence(tuned[g], WidthClock)
            for k in ("on", "off", "unknown"):
                result[f"tuned_{k}"] = test[k]
        if not is_lltf and name in ("full", "pairs", "native", "even"):
            individual = width.estimate(mag[f], phase[f], ok[f], seconds)
            for k, v in score(individual, check).items():
                result[f"unpooled_{k}"] = v
        yield result


def run(task):
    row, ref, gaps = task
    raw, t, radio, pad = read(row)
    other, rt, _, other_pad = read(ref)
    reference = _components(other.view(np.uint8), 8)
    origin, (times, idx, ticks) = admission(t, radio)
    edges = origin + np.arange(ticks + 1) * pr.TICK_US
    results = []
    for label, start, end in intervals(row, gaps, max(pad, other_pad)):
        duration = (end - start) / 1e6
        # The grid stays on the first admitted packet. Never use a group
        # straddling a visit, and start fresh occupancy memory on either side.
        sl = (
            slice(
                np.searchsorted(edges, start),
                np.searchsorted(edges, end, side="right") - 1,
            )
            if gaps
            else slice(None)
        )
        region = slice(*np.searchsorted(t, [start, end]))
        rr = slice(*np.searchsorted(rt, [start, end]))
        baseline, _ = lltf_rates(
            (rt[rr] - start) / 1e6, reference[rr], tr.TONES, duration
        )
        ts = (t[region] - start) / 1e6
        for view in views(raw, row):
            results.extend(
                compare_view(
                    row,
                    label,
                    duration,
                    (times, idx, ticks, sl),
                    ts,
                    region,
                    baseline,
                    view,
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local copy of the pinned dataset"
    )
    parser.add_argument("--session", type=int, choices=range(10, 14))
    parser.add_argument("--block", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.block is not None and not args.session:
        parser.error("--block needs --session")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    tasks = recordings(PresenceDataset(args.dataset_dir), args.session, args.block)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, tasks))
    rows = [row for group in results for row in group]
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Wrote {len(rows)} comparisons from {len(results)} paired blocks",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
