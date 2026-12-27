# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare CSI-only 2.4 GHz Clocked and Balance on the pinned C5 HT20 study."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from tools.lib.presence_dataset import REVISION, PresenceDataset, read_packets
from tools.lib import presence_replay as pr
from tools.lib.clocked_presence import Clocked, _Detector
from tools.lib.temporal_csi_sampler import SPACING_HALF_SLOT
from tools.lib.temporal_replay import TemporalReplayController

# Ordered public file identities and historical CSI-only decisions. The latter
# include cold starts, unknowns, and the recording owning each five-second tick.
INPUTS = "eb72676daebb6686c86cbe009d4d53839c46a24cccaa63e780060701ba97f1a6"
DECISIONS = "377d83fa5b8518807c6d7e4cc4bb3ab14517cdfdaffcacddb0177b702ab5429f"


def digest(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


class _BalanceCore(_Detector):
    """Historical entry experiment. Share the Clocked evidence and memory rules."""

    def reset(self, band, *, gap=False, c5_vht20=None):
        if band != "2g" or c5_vht20:
            raise ValueError("Balance expects 2.4 GHz HT20")
        # A hole also invalidates the minute of relaxed re-entry.
        super().reset(band, gap=gap, c5_vht20=False)
        self.recent = 0

    def _veto(self):
        """Reject strong phase changes with diffuse amplitude spectra."""
        # Both views have been centered and detrended in the existing 30 s window.
        sig, err = self._views(60)
        if sig[:, 3] @ sig[:, 3] < 4 * max(err[:, 3] @ err[:, 3], 1e-16):
            return False
        # The existing 8–36 cycles/min DFT grid is shared with _energy().
        left, right = sig[29::-1, :3], sig[30:, :3]
        real = self.tab[60, "cos"] @ (left + right)
        imag = self.tab[60, "sin"] @ (right - left)
        strongest = (real * real + imag * imag).sum(1).max() / 30
        total = (sig[:, :3] ** 2).sum()
        return strongest < 0.25 * max(total, 1e-16)

    def tick(self, motion):
        if motion:
            raise ValueError("This candidate expects CSI only")
        mem = self.memory
        small = self._small()
        periodic = defined = hit = temporal = False
        if self.used >= 60:
            ordinary, strong, defined = self._spatial()
            line = common = False
            if self.used >= 70:
                line, common = self._line(110 if self.used == 110 else 70)
            energy, agreement = self._energy()
            temporal = line or agreement
            hit = ordinary or line or common or (strong and energy)
            self.hits = ((self.hits << 1) | int(hit)) & 63
            periodic = hit and (energy or self.hits.bit_count() >= 4)
        # Outside the one-minute recovery interval, keep the 2.4 GHz
        # temporal gate and check the spectrum just before confirmation.
        if not (mem.on or self.recent):
            if not temporal:
                periodic = small = False
            elif (
                (periodic and mem.votes >= 2) or (small and mem.small >= 2)
            ) and self._veto():
                mem.votes = min(1, mem.votes)
                mem.small = min(1, mem.small)
        uncertainty = max(self.m2 / 90, self.noise / 100)
        on = mem.update(self.profile, uncertainty, False, periodic, hit, small)
        self.recent = 12 if on else max(0, self.recent - 1)
        self._reset_group()
        return on if on or defined else None


class BalanceClock(Clocked):
    def __init__(self):
        self.core = _BalanceCore("2g")
        self._start_group()


def groups(dataset):
    """Select the original study before downloading any packet files."""
    events = pq.read_table(dataset.fetch("annotations.parquet")).to_pylist()
    occupied = {
        event["session_id"]
        for event in events
        if event["kind"] == "occupancy"
        and event["timing"] == "whole_session"
        and (event["min_people"] or 0) >= 1
        and "C5" in event["applies_to"]
    }
    selected = defaultdict(list)
    for row in pq.read_table(dataset.fetch("recordings.parquet")).to_pylist():
        if (
            row["chip"],
            row["capture_profile"],
            row["experiment"],
            row["dataset_role"],
        ) != ("C5", "ht20", "breathing", "exclude"):
            continue
        session, label = row["session_id"], row["label"]
        if session == "session-08":  # Uncertain boundaries in the original comparison.
            continue
        if label == "mixed" and session not in occupied:
            raise ValueError(f"Unverified occupancy in {session}")
        if (row["channel"], row["csi_target_pps"]) != (3, 100):
            raise ValueError("Unexpected HT20 link")
        block = row["block"] or row["trial"]
        selected[f"{session}_{block}"].append(row)
    inputs = []
    for group, rows in sorted(selected.items()):
        if len({(r["label"], r["traffic_path"]) for r in rows}) != 1:
            raise ValueError(f"Mixed link or condition in {group}")
        if len(rows) > 1:
            if any(r["received_first_us"] is None for r in rows):
                raise ValueError(f"Missing common clock in {group}")
            rows.sort(key=lambda r: r["received_first_us"])
        for row in rows:
            name = row["filename"]
            if dataset.checksums.get(name) != row["sha256"]:
                raise ValueError(f"Unverified recording {name}")
            inputs.append([group, name, row["sha256"]])
    if digest(inputs) != INPUTS:
        raise ValueError("HT20 group membership or recording order changed")
    return sorted(selected.items())


def frames(dataset, rows):
    """Keep the original grid across file boundaries within a continuous link."""
    arrays = []
    for row in rows:
        data = read_packets(dataset.fetch(row["filename"]))
        if (
            len(data["device_ticks_us"]) != row["num_packets"]
            or not np.all(data["channel"] == 3)
            or not np.all(data["channel_width"] == "20")
            or not np.all(data["ltf_type"] == "ht-ltf")
            or not np.all(data["phy_mode"] == "ht")
        ):
            raise ValueError(f"Unexpected HT20 capture {row['filename']}")
        arrays.append(
            (data["device_ticks_us"], data["wifi_rx_ts_us"], data["csi_data"])
        )
    t, rx, iq = (np.concatenate(parts) for parts in zip(*arrays, strict=True))
    t = t.astype(np.int64)
    pr._validate(t, rx, iq)
    sampler = TemporalReplayController(100, 1000)
    sampler.sampler.set_spacing(SPACING_HALF_SLOT)
    selected = []
    for stamp in rx:
        item = sampler.admit({"wifi_rx_ts_us": int(stamp)})
        if item is not None:
            selected.append(item.packet_index)
    last = sampler.finish()
    if last is not None:
        selected.append(last.packet_index)
    if not selected:
        raise ValueError("No admitted HT20 packets")
    indices = np.asarray(selected)
    origin = t[indices[0]]
    ticks = int((t[-1] - origin) // pr.TICK_US)
    values = pr._bins(t[indices] - origin, iq, indices, ticks)
    # The last packet strictly before the tick boundary identifies its source.
    ends = origin + pr.TICK_US * np.arange(1, ticks + 1)
    offsets = np.cumsum([r["num_packets"] for r in rows])
    owners = np.searchsorted(offsets, np.searchsorted(t, ends) - 1, side="right")
    return values, [rows[i]["filename"] for i in owners]


def predict(values, factory):
    clock = factory()
    states = []
    for group in values:
        for signal, noise in group:
            tick = clock.push(signal, noise)
        states.append(-1 if tick.on is None else int(tick.on))
    return np.asarray(states)


def restarts(values, group, label):
    """Overlapping cold starts reproduce the sensitivity checks on the same links."""
    bins = values.reshape(-1, 2, 17)
    if label == "empty":
        length, step = 240, 1 if group.startswith("session-04_") else 10
    else:
        length, step = 1790, 450
    for start in range(0, len(bins) - length + 1, step):
        yield (
            start * pr.BIN_US / 1e6,
            bins[start : start + length].reshape(-1, pr.STRIDE, 2, 17),
        )


def counts(states):
    active = np.flatnonzero(states == 1)
    return dict(
        ticks=len(states),
        on=len(active),
        off=int(sum(states == 0)),
        unknown=int(sum(states == -1)),
        first_on_s=int(active[0] + 1) * 5 if len(active) else None,
    )


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(dataset, output, stress):
    ticks, blocks, runs, trace = [], [], [], []
    for group, rows in groups(dataset):
        values, owners = frames(dataset, rows)
        label = rows[0]["label"]
        for name, factory in [
            ("strict", lambda: Clocked("2g")),
            ("balance", BalanceClock),
        ]:
            info = dict(group=group, method=name, label=label)
            states = predict(values, factory)
            blocks.append(dict(**info, **counts(states)))
            for i, (file, state) in enumerate(
                zip(owners, states, strict=True), start=1
            ):
                ticks.append(dict(**info, file=file, end_s=i * 5, state=int(state)))
                trace.append([group, name, file, i * 5, int(state)])
            if stress:
                for start, segment in restarts(values, group, label):
                    runs.append(
                        dict(**info, start_s=start, **counts(predict(segment, factory)))
                    )
    if digest(sorted(trace)) != DECISIONS:
        raise ValueError("HT20 decisions differ from the original study")
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "ticks.csv", ticks)
    write_csv(output / "groups.csv", blocks)
    if stress:
        write_csv(output / "restarts.csv", runs)
    manifest = dict(
        revision=REVISION,
        inputs_sha256=INPUTS,
        decisions_sha256=DECISIONS,
        motion=False,
        ticks=len(ticks),
        restart_runs=len(runs),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Verified {len(ticks)} decisions across both methods and {len(runs)} restart runs"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local copy of the pinned public snapshot"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for the replay"
    )
    parser.add_argument(
        "--restarts", action="store_true", help="Repeat overlapping cold starts"
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    replay(PresenceDataset(args.dataset_dir), args.output_dir, args.restarts)


if __name__ == "__main__":
    main()
