# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Verify the C5 profile release or publish reviewed, append-only session pairs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import CommitOperationAdd, HfApi
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tools.c5_lltf.compare_profiles import FORMATS, read, recordings
from tools.lib.hub_dataset import HubDataset
from tools.lib.presence_dataset import REPO_ID, PresenceDataset

CATALOG = "c5-profiles/recordings.parquet"
ANNOTATIONS = "c5-profiles/annotations.parquet"
UPDATE = {CATALOG, ANNOTATIONS, "README.md"}
EVENTS = {
    "occupied": "session",
    "occupant_count_changed": "unknown",
    "room_entry": "exclusion_buffer",
    "outside_room_passage": "approximate_context",
    "animal_observed_later": "unknown",
    "room_cleared": "before_blocks",
    "possible_activity_outside_room": "unknown",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(ds, name, schema):
    f = pq.ParquetFile(ds.fetch(name))
    require(
        f.schema_arrow.equals(schema, check_metadata=True)
        and not set(f.metadata.metadata or {}) - {b"ARROW:schema"},
        f"Unexpected fields or metadata in {name}",
    )
    return f


def indexes(ds, base):
    result = []
    for name in (CATALOG, ANNOTATIONS):
        original = pq.ParquetFile(base.fetch(name))
        rows = table(ds, name, original.schema_arrow).read().to_pylist()
        old = original.read().to_pylist()
        require(rows[: len(old)] == old, "Existing rows or their order changed")
        result.append(rows)
    return result


def metadata(rows, events):
    blocks = defaultdict(set)
    conditions = {}
    for row in rows:
        sid, b, role = row["session_id"], row["block"], row["receiver"]
        trial = f"block-{b:02d}"
        require(
            re.fullmatch(r"session-[1-9][0-9]", sid)
            and 1 <= b <= 99
            and row["trial_id"] == trial
            and role in ("receiver", "reference")
            and row["filename"] == f"c5-profiles/captures/{sid}/{trial}-{role}.parquet",
            "Invalid session or capture path",
        )
        require(
            row["chip"] == "c5"
            and row["experiment"] == "breathing"
            and row["dataset_role"] == "exclude"
            and row["traffic_path_source"] == "collector"
            and row["traffic_path"] in ("ap_unicast", "direct_peer", "ack")
            and row["approx_link_distance_m"] is None
            and row["condition"] in ("empty", "mixed", "occupied", "uncertain")
            and row["layout"] in FORMATS
            and row["packet_count"] > 0
            and -1_000_000 <= row["start_us"] < 86400_000_000
            and 0 < row["duration_us"] <= 86400_000_000,
            "Unexpected C5 profile metadata",
        )
        blocks[sid].add(b)
        conditions[sid, b] = row["condition"]
    annotated = set()
    for event in events:
        sid = event["session_id"]
        kind = event["kind"]
        selected = event["blocks"]
        require(
            sid in blocks
            and selected
            and set(selected) <= blocks[sid]
            and event["scope"] == "session"
            and event["receivers"] == "both"
            and kind in EVENTS
            and event["timing"] == EVENTS[kind]
            and event["evidence"]
            in ("participant_report", "participant_report_with_conservative_buffer"),
            "Unrecognized annotation or scope",
        )
        start, end = event["start_us"], event["end_us"]
        if event["timing"] in ("exclusion_buffer", "approximate_context"):
            require(
                start is not None
                and end is not None
                and 0 <= start < end <= 86400_000_000,
                "Expected session-relative event times",
            )
        else:
            require(start is None and end is None, "Uncertain event has precise times")
        if kind == "animal_observed_later":
            require(
                all(conditions[sid, b] == "uncertain" for b in selected),
                "Animal interval needs uncertainty",
            )
        annotated.add(sid)
    require(annotated == set(blocks), "Missing session annotations")
    return set(blocks)


def verify(ds, base):
    """Check all paired streams against the manifest and the pinned public schema."""
    rows, events = indexes(ds, base)
    sessions = metadata(rows, events)
    names = {r["filename"] for r in rows}
    require(
        names == {k for k in ds.checksums if k.startswith("c5-profiles/captures/")},
        "Capture inventory mismatch",
    )
    ds.fetch("README.md")
    packets = pairs = 0
    origins = {}
    for rx, ref, gaps in recordings(ds, None, None):
        pairs += 1
        if gaps:
            a, b = gaps[0]
            require(
                rx["start_us"] < a < b < rx["start_us"] + rx["duration_us"],
                "Invalid visit exclusion",
            )
        for r in (rx, ref):
            size = FORMATS[r["layout"]][3]
            schema = pa.schema(
                [
                    ("device_ticks_us", pa.uint64()),
                    ("wifi_rx_ts_us", pa.uint32()),
                    ("host_elapsed_us", pa.uint64()),
                    ("payload", pa.binary(size)),
                ]
            )
            f = table(ds, r["filename"], schema)
            host = f.read(columns=["host_elapsed_us"])["host_elapsed_us"].to_numpy()
            require(
                len(host) == r["packet_count"]
                and host[-1] < 86400_000_000
                and (host[1:] >= host[:-1]).all()
                and host[0] >= r["start_us"]
                and host[-1] <= r["start_us"] + r["duration_us"] + 1_000_000,
                "Unexpected relative host times",
            )
            sid = r["session_id"]
            origins[sid] = min(origins.get(sid, host[0]), host[0])
            _, t, _, _ = read(r)
            require(np.all(np.diff(t) > 0), "Non-monotonic clock")
            packets += len(t)
    require(set(origins.values()) == {0}, "Expected one relative origin per session")
    return dict(sessions=len(sessions), pairs=pairs, packets=packets)


def additions(ds, base):
    old = base.checksums
    new = ds.checksums
    require(
        all(new.get(k) == h for k, h in old.items() if k not in UPDATE),
        "Existing recordings, license, and default dataset must remain unchanged",
    )
    extra = set(new) - set(old)
    if new == old:
        return []
    require(
        extra
        and all(
            re.fullmatch(
                r"c5-profiles/captures/session-[1-9][0-9]/block-[0-9]{2}-(receiver|reference)\.parquet",
                k,
            )
            for k in extra
        ),
        "Only new C5 session pairs can be published",
    )
    old_rows = pq.read_table(base.fetch(CATALOG)).to_pylist()
    existing = {r["session_id"] for r in old_rows}
    rows, events = indexes(ds, base)
    old_count = pq.ParquetFile(base.fetch(ANNOTATIONS)).metadata.num_rows
    require(
        all(
            r["session_id"] not in existing
            for r in rows[len(old_rows) :] + events[old_count:]
        ),
        "Append complete new sessions only",
    )
    return sorted(extra | {k for k in UPDATE if new[k] != old[k]}) + ["SHA256SUMS"]


def publish(ds, base, names, digest):
    """Send only reviewed bytes with an optimistic lock on the pinned parent."""
    operations = []
    for name in names:
        data = (ds.directory / name).read_bytes()
        expected = digest if name == "SHA256SUMS" else ds.checksums[name]
        require(hashlib.sha256(data).hexdigest() == expected, "Staged bytes changed")
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=data))
    api = HfApi(token=True)
    require(api.dataset_info(REPO_ID).sha == base.revision, "Dataset head differs from pin")
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        parent_commit=base.revision,
        commit_message="Append reviewed C5 profile pairs and annotations",
        operations=operations,
    )
    print(f"Published {commit.oid}", flush=True)
    remote = HubDataset(REPO_ID, commit.oid, digest)
    require(remote.checksums == ds.checksums, "Remote manifest mismatch")
    return verify(remote, base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local copy of the pinned baseline"
    )
    parser.add_argument(
        "--candidate", type=Path, help="Staged public tree with complete SHA256SUMS"
    )
    parser.add_argument(
        "--manifest-sha256", help="Reviewed SHA-256 of candidate SHA256SUMS"
    )
    parser.add_argument(
        "--publish-reviewed",
        action="store_true",
        help="Publish only after consent and review",
    )
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.manifest_sha256) or (
        args.publish_reviewed and not args.candidate
    ):
        parser.error("Staging requires --candidate and --manifest-sha256")
    base = PresenceDataset(args.dataset_dir, for_publication=bool(args.candidate))
    ds = base
    if args.candidate:
        ds = HubDataset(REPO_ID, "candidate", args.manifest_sha256, args.candidate)
    names = additions(ds, base)
    report = verify(ds, base)
    print(json.dumps(dict(**report, planned_files=names), indent=2))
    if args.publish_reviewed:
        require(names, "No new session to publish")
        require(
            publish(ds, base, names, args.manifest_sha256) == report,
            "Remote counts changed",
        )


if __name__ == "__main__":
    main()
