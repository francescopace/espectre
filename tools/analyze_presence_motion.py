#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Replay C5 occupancy or compare weak motion and periodicity in recorded CSI.

Use --clocked-c5 for the SDK occupancy algorithm. Separate experiments
replay the historical stationary detector and the frozen weak-motion rule.
No fitting, empty-room calibration, or model export.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from itertools import batched, groupby
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.lib.bootstrap import setup_paths

setup_paths()

from micro_espectre.device_utils import prepare_ht20_detector_input
from tools.lib.presence_dataset import REPO_ID, REVISION, PresenceDataset, read_packets
from tools.lib.presence_replay import neighborhood_amplitudes, replay_clocked
from tools.lib.presence_detector import PresenceDetector
from tools.lib.temporal_replay import iter_temporal_admissions

METHODS = (
    "baseline",
    "band_only",
    "focused",
    "repeating",
    "periodic",
    "keep_strong",
    "weak_score",
    "weak_motion",
)
WINDOW_S = PresenceDetector.WINDOW_BINS * PresenceDetector.BIN_US / 1e6
DEVELOPMENT_SESSIONS = frozenset(f"session-{n:02}" for n in range(1, 8))
SMOKE_SESSIONS = frozenset({"session-01", "session-04"})
# Sessions 04, 05, 08, and 09 use original C5 traces. The other five use the
# pre-annotation replay at 8aa10c28, checked against the host C++ detector.
# Hash ordered [block, tick, state, motion, valid_bins], including startup.
CLOCKED_TRACES = {
    "session-01": "207980b8e61fe42f00d556fc20c993f6bd0e25dd7533dac2f5995bbb2a983e99",
    "session-02": "cc1bc545518c1144905177b6d8a1615a3eedd314995859d3dc20c78874bf7bd2",
    "session-03": "1f5bb7fa7c816b9cabba875b283b442d556a777e0710553404500df46977a4a2",
    "session-04": "ba531898efa74a851854f17704b4a47d65124fa6ab6da9abd8d0b9cc6c0e8171",
    "session-05": "efe9eee6a413e2d9ce2b25d7969a02ca6c47a2777ee1562fb896b354a4c943ab",
    "session-06": "e5db31b6a43b739eb57f20dc1c619638655554f6c5ffe66b69bb1368c5873761",
    "session-07": "aa7829e0eb2eaed3a2dd97997828e0d3cee1ed966fe567180995473671cd3906",
    "session-08": "fce73c6e4669e0d9b921227421fa088aa798515f16d74975728f19061fb4cfbc",
    "session-09": "416b81164de6e85d8f6881decf462a203f707d1314a0682c6ddb49d4da3922dd",
}
# The previous firmware combined the VHT20 refinement with strict HT20 entry.
PRE_BALANCE_CLOCKED_TRACES = {
    **CLOCKED_TRACES,
    "session-01": "8003fcfce12c0c9bcde4accd63dc25775b93c8174d817a2e8ead442a01ad5fac",
    "session-06": "7441b72b31ca335930c85c58202a6d2d5fcee3b3753639bb6bec47cad5485410",
    "session-07": "449dfb922054722cda018dbe24dd78ddb3961defedf6033db8486f4749918729",
    "session-08": "78468d23c6d1f4dc948116fdd7d57157f981f99f5f7a8dbd33baaa5029010d07",
    "session-09": "26d2ffb1a7e4b32d23ec378d1f4238cc6c2490d2eef91f571c56f7d30eb91976",
}
CURRENT_CLOCKED_TRACES = {
    **PRE_BALANCE_CLOCKED_TRACES,
    "session-04": "05065ceb6932c4cde2b5951aaf8d4fc1adab0419b206083f1db9a247084b6dd6",
    "session-09": "4ea59a6669144317dcb03e9756e364786b7cd4f27208a0fee865829f532cc5d4",
}
# Input identities bind each ordered replay group to the public file and digest.
# Decision digests come from the original traces with public session IDs.
EXPECTED = {
    "reference": (
        "7796ccf6e7fc970f9791ad429da81beccd1fbcdb4eaa713ad8d3d6274fd3423e",
        "502048b0969fed1a2c44a5563a499969349877c4d7d63e5b1d61068e12085525",
    ),
    "session-08": (
        "b2c0f50d702d09749154b47ebde1be40c86e716696de40226d4812dbd6397a62",
        "e78ce64ef63713fd53eab8a1fea069e693141514355eb53fb39e1fe69bf85e07",
    ),
    "smoke": (
        "838ae23483bcbb8b9ebbb0297d185cc7abcf6167e5801b02a86a0d09e630a0da",
        "68b25fd956b8c7cb9db150e28f7e74253879cc27fb9ac89192db265b766a6c68",
    ),
}


def captures(dataset, sessions=None, chip=None):
    """Only join files with a common clock, device, label, and radio path."""
    groups = defaultdict(list)
    for entry in dataset.recordings(sessions, chip):
        label = entry["label"]
        # Daytime trials restart. The first night predates block IDs.
        block = entry["block"] or ("night" if label == "mixed" else entry["trial"])
        key = (
            entry["session_id"],
            block,
            entry["chip"],
            entry["channel"],
            label,
            entry["traffic_path"] or "",
            entry["capture_profile"],
        )
        groups[key].append(entry)
    for key, entries in sorted(groups.items()):
        if len(entries) > 1:
            if any(row["received_first_us"] is None for row in entries):
                raise ValueError(
                    f"Cannot order recordings without a shared clock: {key}"
                )
            entries.sort(key=lambda row: row["received_first_us"])
        yield key, entries


def packets(entries):
    times, rx, signals = [], [], []
    for entry in entries:
        data = read_packets(entry["path"])
        iq = data["csi_data"]
        if not (
            iq.shape == (entry["num_packets"], 128)
            and entry["csi_target_pps"] == 100
            and np.all(data["channel"] == entry["channel"])
            and np.all(data["channel_width"] == "20")
        ):
            raise ValueError(f"Unexpected capture format in {entry['filename']}")
        if np.all(data["ltf_type"] == "lltf"):
            iq = np.frombuffer(
                b"".join(
                    prepare_ht20_detector_input(row.tobytes(), lltf=True) for row in iq
                ),
                dtype=np.int8,
            ).reshape(-1, 128)
        elif not np.all(np.isin(data["ltf_type"], ("ht-ltf", "vht-ltf"))):
            raise ValueError(f"Mixed or unsupported LTF in {entry['filename']}")
        times.append(data["device_ticks_us"].astype(np.int64))
        rx.append(data["wifi_rx_ts_us"])
        signals.append(iq)
    return tuple(np.concatenate(x) for x in (times, rx, signals))


def profiles(iq):
    """Use the same neighborhood plan as Lightweight, then cancel gain per packet."""
    wide = neighborhood_amplitudes(iq.reshape(-1, 64, 2).astype(float))
    for row in wide.tolist():
        profile = PresenceDetector.amplitude_profile(row)
        if profile is None:
            raise ValueError("Invalid packet amplitude")
        yield profile


def admitted(rx):
    packets = ({"wifi_rx_ts_us": int(stamp)} for stamp in rx)
    return iter_temporal_admissions(packets, target_pps=100, window_size_ms=1000)


def evidence(det):
    """Evaluate the same projection and window that produced the current verdict."""
    means, noise = zip(*det._bins, strict=True)

    def projection(rows):
        channels = [det._detrend(row) for row in zip(*rows, strict=True)]
        return channels[:2] if det._axis is None else [det._trace(channels, det._axis)]

    traces = projection(means)
    power, total = det._spectrum(*traces)
    peak = max(range(4, 19), key=power.__getitem__)
    band = det._in_band(power, total)
    focused = total > 0 and det._concentrated(power, peak, total)

    # Compare overlapping traces one candidate period apart. Do not select
    # a different lag by maximizing autocorrelation on this same window.
    lag = round(det.WINDOW_BINS / peak)
    x = np.asarray(traces)
    left, right = x[:, lag:], x[:, :-lag]
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    recurrence = float(np.sum(left * right) / denom) if denom else 0
    repeating = recurrence >= 0.30

    # Compare changes between 500 ms bins with the corresponding changes
    # in the alternating-packet noise estimate. Slow drift can raise the
    # ordinary score even when successive bins barely change.
    step = det._ratio(
        float(np.sum(np.diff(x) ** 2)), float(np.sum(np.diff(projection(noise)) ** 2))
    )
    periodic = det.presence and band and (focused or repeating)
    strong = det.score > det.STRONG_THRESHOLD
    # The geometric midpoint between the two energy thresholds is a
    # diagnostic cut. Aperiodic activity alone cannot localize a person.
    weak = (
        not periodic
        and not strong
        and det.score > (det.THRESHOLD * det.STRONG_THRESHOLD) ** 0.5
    )
    return dict(
        score=det.score,
        adaptive=int(det._axis is not None),
        band_fraction=sum(power[4:19]) / total if total > 0 else 0,
        peak_cpm=peak * 2,
        peak_fraction=power[peak] / total if total > 0 else 0,
        recurrence=recurrence,
        step_ratio=step,
        baseline=int(det.presence),
        band_only=int(det.presence and band),
        focused=int(det.presence and band and focused),
        repeating=int(det.presence and band and repeating),
        periodic=int(periodic),
        keep_strong=int(periodic or strong),
        weak_score=int(weak),
        weak_motion=int(weak and step is not None and step > det.THRESHOLD),
    )


def phase_for(label, motion, end_s):
    """Reserve updates at the stop cue and until a full still window for transition."""
    if not motion:
        return label
    if end_s - WINDOW_S >= motion["start_s"] and end_s < motion["end_s"]:
        return "external_motion"
    if end_s - WINDOW_S >= motion["end_s"]:
        return "external_still"
    return "transition"


def replay(key, entries, offsets, *, candidate_factory=None):
    session, block, chip, channel, label, _, _ = key
    t, rx, iq = packets(entries)
    cut = (
        np.flatnonzero((np.diff(t) <= 0) | (np.diff(t) >= PresenceDetector.GAP_US)) + 1
    )
    motion = entries[0].get("external_motion")
    if motion and (len(entries) != 1 or motion["start_s"] != 0 or motion["end_s"] <= 0):
        raise ValueError(
            f"{session} requires one guided walk-then-stop capture per link"
        )
    for run, indices in enumerate(np.split(np.arange(len(t)), cut)):
        for offset in range(20 if motion and offsets else 1):
            # Re-anchor both packet admission and the detector for every start.
            offset_s = offset * 0.25
            first = np.searchsorted(t[indices], t[indices[0]] + round(offset_s * 1e6))
            ids = indices[first:]
            if not len(ids) or t[ids[-1]] - t[ids[0]] < WINDOW_S * 1e6:
                continue
            det = PresenceDetector()
            candidate = (
                candidate_factory(channel, t, iq, ids[0]) if candidate_factory else None
            )
            stream = candidate.admissions(rx[ids]) if candidate else admitted(rx[ids])
            for batch in batched(stream, 4096):
                selected = ids[[item.packet_index for item in batch]]
                for i, admission, profile in zip(
                    selected, batch, profiles(iq[selected]), strict=True
                ):
                    if admission.reset_required:
                        det.reset()
                    due = det._remaining == 1
                    prev = det.sequence
                    det.process_profile(int(t[i]), profile)
                    if not (due and det.known and det.sequence != prev):
                        continue
                    # The next packet closes a bin after its actual boundary.
                    # Use the detector clock, including across uint32 wrap.
                    lag_us = (int(t[i]) - det._start_us) & det._MASK
                    end_s = (t[i] - t[0] - lag_us) / 1e6
                    features = evidence(det)
                    if candidate:
                        features.update(
                            candidate.evaluate(int(t[i]) - lag_us, features)
                        )
                    yield dict(
                        session_id=session,
                        block=block,
                        chip=chip,
                        channel=channel,
                        run=run,
                        offset_s=offset_s,
                        phase=phase_for(label, motion, end_s),
                        elapsed_s=det.sequence * det.BIN_US / 1e6,
                        end_s=end_s,
                        **features,
                    )


def _digest(values):
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def c5_inputs(dataset, sessions):
    groups = list(captures(dataset, sessions, "C5"))
    if not groups:
        raise ValueError("No matching excluded C5 breathing recordings")
    files = {
        row["filename"]: [key, row["sha256"]]
        for key, entries in groups
        for row in entries
    }
    return groups, files


def _episodes(rows):
    """Count complete positive runs without joining gaps or different links."""
    stride = PresenceDetector.STRIDE_BINS * PresenceDetector.BIN_US / 1e6
    counts = []
    for active, group in groupby(rows, key=lambda row: row["candidate"]):
        if active:
            previous = None
            for row in group:
                if previous is None or row["elapsed_s"] != previous + stride:
                    counts.append(0)
                counts[-1] += 1
                previous = row["elapsed_s"]
    return len(counts), counts.count(1), max(counts, default=0) * stride


def frozen_report(dataset, directory, cohort):
    from tools.lib.frozen_presence import FROZEN, PresenceCandidate

    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a new output directory for each frozen replay")
    sessions = {"reference": DEVELOPMENT_SESSIONS, "smoke": SMOKE_SESSIONS}.get(
        cohort, {cohort}
    )
    groups, files = c5_inputs(dataset, sessions)
    if cohort in EXPECTED and _digest(files) != EXPECTED[cohort][0]:
        raise ValueError(f"Frozen {cohort} recordings or grouping changed")
    directory.mkdir(exist_ok=True, parents=True)
    votes = []
    with (
        (directory / "windows.csv").open("w", newline="") as out,
        (directory / "summary.csv").open("w", newline="") as summary,
    ):
        writer = None
        totals = csv.writer(summary)
        totals.writerow(
            (
                "session_id",
                "block",
                "channel",
                "label",
                "run",
                "updates",
                "baseline",
                "prior",
                "candidate",
                "episodes",
                "singletons",
                "longest_on_s",
            )
        )
        for key, entries in groups:
            stream = replay(key, entries, False, candidate_factory=PresenceCandidate)
            for run, part in groupby(stream, key=lambda row: row["run"]):
                rows = list(part)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                totals.writerow(
                    (
                        key[0],
                        key[1],
                        key[3],
                        key[4],
                        run,
                        len(rows),
                        *(
                            sum(r[field] for r in rows)
                            for field in ("baseline", "prior", "candidate")
                        ),
                        *_episodes(rows),
                    )
                )
                votes.extend(
                    [
                        key[0],
                        key[1],
                        key[3],
                        run,
                        int(r["elapsed_s"]),
                        r["prior"],
                        r["candidate"],
                    ]
                    for r in rows
                )
            print(key[:2], len(entries), "files", flush=True)
    if not votes:
        raise ValueError("No complete presence windows")
    if cohort in EXPECTED and _digest(votes) != EXPECTED[cohort][1]:
        raise ValueError(f"Decisions differ from the frozen C5 {cohort} trace")
    manifest = dict(
        parameters=asdict(FROZEN),
        cohort=cohort if cohort in ("reference", "smoke") else "validation",
        dataset=REPO_ID,
        revision=REVISION,
        inputs_sha256=_digest(files),
        votes_sha256=_digest(votes),
        updates=len(votes),
        files=files,
    )
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"{cohort}: {len(files)} files, {len(votes)} updates, votes SHA-256 {manifest['votes_sha256']}"
    )


def clocked_report(dataset, directory, sessions):
    """Keep room labels separate from movement on the radio path."""
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a new output directory for each Clocked replay")
    groups, files = c5_inputs(dataset, sessions)
    directory.mkdir(exist_ok=True, parents=True)
    traces = {session: [] for session in sessions}
    historical = {session: [] for session in sessions}
    pre_balance = {session: [] for session in sessions}
    states = {"on": 1, "off": 0, "unknown": -1}
    with (
        (directory / "ticks.csv").open("w", newline="") as out,
        (directory / "summary.csv").open("w", newline="") as summary,
    ):
        writer = None
        totals = csv.writer(summary)
        totals.writerow(
            (
                "session_id",
                "block",
                "channel",
                "label",
                "ticks",
                *states,
                "motion",
                "episodes",
                "longest_on_s",
            )
        )
        for key, entries in groups:
            session, block, chip, channel, label, _, profile = key
            band = "2g" if channel <= 14 else "5g"
            if (
                chip != "C5"
                or profile != ("ht20" if band == "2g" else "vht20")
                or any(row["band"] != band for row in entries)
            ):
                raise ValueError(f"Unexpected C5 radio path for {session} {block}")
            rows = list(
                replay_clocked(
                    *packets(entries),
                    band,
                    c5_ht20=profile == "ht20",
                    c5_vht20=profile == "vht20",
                )
            )
            # Reconstruct the prior policy from the same clock, without
            # running another detector or changing when motion votes arrive.
            prior = historical if profile == "ht20" else traces
            for row in rows:
                record = dict(session_id=session, block=block, channel=channel, **row)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                for target, field in (
                    (traces, "state"),
                    (historical, "historical_state"),
                ):
                    target[session].append(
                        [
                            block,
                            row["tick"],
                            states[row[field]],
                            row["motion"],
                            row["valid_bins"],
                        ]
                    )
                pre_balance[session].append(prior[session][-1])
            episodes = [
                sum(1 for _ in run) * 5
                for state, run in groupby(rows, key=lambda r: r["state"])
                if state == "on"
            ]
            totals.writerow(
                (
                    session,
                    block,
                    channel,
                    label,
                    len(rows),
                    *(sum(r["state"] == state for r in rows) for state in states),
                    sum(r["motion"] for r in rows),
                    len(episodes),
                    max(episodes, default=0),
                )
            )
            print(key[:2], len(entries), "files", len(rows), "ticks", flush=True)

    checks = {}
    for session, votes in sorted(traces.items()):
        if not votes:
            raise ValueError(f"No complete Clocked ticks in {session}")
        digest = _digest(votes)
        previous = _digest(historical[session])
        before_balance = _digest(pre_balance[session])
        expected = CLOCKED_TRACES.get(session)
        if expected and previous != expected:
            raise ValueError(
                f"Decisions differ from the historical Clocked {session} trace"
            )
        prior_expected = PRE_BALANCE_CLOCKED_TRACES.get(session)
        if prior_expected and before_balance != prior_expected:
            raise ValueError(f"Decisions differ from the pre-Balance {session} trace")
        current = CURRENT_CLOCKED_TRACES.get(session)
        if current and digest != current:
            raise ValueError(
                f"Decisions differ from the current Clocked {session} trace"
            )
        checks[session] = dict(
            ticks=len(votes),
            votes_sha256=digest,
            historical_sha256=previous,
            pre_balance_sha256=before_balance,
            changed_ticks=sum(
                a != b for a, b in zip(votes, historical[session], strict=True)
            ),
            balance_changed_ticks=sum(
                a != b for a, b in zip(votes, pre_balance[session], strict=True)
            ),
            checked=bool(expected and prior_expected and current),
        )
        print(session, "historical", previous, "current", digest)
    manifest = dict(
        comparator="B/BOTH with Clocked",
        dataset=REPO_ID,
        revision=REVISION,
        sessions=checks,
        inputs_sha256=_digest(files),
        files=files,
    )
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Use a local copy of the pinned Parquet release without accessing the Hub.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke-c5",
        action="store_true",
        help="Check the C5 daytime and guided walk subset.",
    )
    mode.add_argument(
        "--frozen-c5",
        action="store_true",
        help="Replay the frozen C5 occupancy candidate.",
    )
    mode.add_argument(
        "--clocked-c5",
        action="store_true",
        help="Replay C5 occupancy on the empty-room controls or a selected session.",
    )
    parser.add_argument(
        "--session-id",
        help="Select one session. With --frozen-c5, validate outside the reference set.",
    )
    parser.add_argument(
        "--offsets",
        action="store_true",
        help="Repeat guided walks at 20 starts spaced 250 ms apart.",
    )
    args = parser.parse_args()
    if args.session_id is not None:
        if args.smoke_c5:
            parser.error("--smoke-c5 has a fixed session list")
        if not args.session_id.startswith("session-"):
            parser.error("Use a public session ID such as session-08")
        if args.frozen_c5 and args.session_id in DEVELOPMENT_SESSIONS:
            parser.error("A development session cannot be used for validation")
    if args.clocked_c5:
        if args.offsets:
            parser.error("Use nominal starts for Clocked replay")
        sessions = (
            {args.session_id} if args.session_id else {"session-04", "session-05"}
        )
        clocked_report(PresenceDataset(args.dataset_dir), args.output_dir, sessions)
        return
    if args.frozen_c5 or args.smoke_c5:
        if args.offsets:
            parser.error("Use nominal starts for the frozen reference and validation")
        cohort = "smoke" if args.smoke_c5 else args.session_id or "reference"
        frozen_report(PresenceDataset(args.dataset_dir), args.output_dir, cohort)
        return
    sessions = {args.session_id} if args.session_id else None
    args.output_dir.mkdir(exist_ok=True, parents=True)
    counts = {}
    keys = ("session_id", "block", "chip", "channel", "run", "offset_s", "phase")
    with (args.output_dir / "windows.csv").open("w", newline="") as out:
        writer = None
        for key, entries in captures(PresenceDataset(args.dataset_dir), sessions):
            for row in replay(key, entries, args.offsets):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                group = tuple(row[k] for k in keys)
                if group not in counts:
                    counts[group] = dict.fromkeys(("updates", *METHODS), 0)
                data = counts[group]
                data["updates"] += 1
                for name in METHODS:
                    data[name] += row[name]
            print(key[:2], len(entries), "files", flush=True)
    if not counts:
        raise ValueError("No complete presence windows")
    with (args.output_dir / "summary.csv").open("w", newline="") as out:
        csvout = csv.writer(out)
        csvout.writerow((*keys, "updates", *METHODS))
        for group, data in counts.items():
            csvout.writerow((*group, *data.values()))


if __name__ == "__main__":
    main()
