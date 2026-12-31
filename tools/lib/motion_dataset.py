# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Install the pinned motion recordings for offline training and C++/Python replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq

from .atomic_io import atomic_write_bytes
from .dataset_metadata import DATASET_FORMAT_VERSION, dataset_info_lock
from .hub_dataset import HubDataset
from .repo_paths import data_dir

REPO_ID = "espectre-dev/motion"
REVISION = "29f566104f16387eb9e5eb4f8a25bcc507e955ce"
MANIFEST_SHA256 = "5cf6a99967d0d2fa485efb8b994cad5f2302dbe9746949cf1d3e91ce31aa75bb"
V9_REVISION = "bec1b3c14ad074e270c857e49bbe29acee89f118"
V9_MANIFEST_SHA256 = "c271de37212707a5debb97e62f75e29db3c42b3e8f5564b95a3b2ba091bcf5f9"
LABELS = ("empty", "static_presence", "motion")


def published_url(catalog: dict, path: str = "recordings.parquet") -> str | None:
    """Link to the exact public recording or index used for a report."""
    if (
        catalog.get("source") != REPO_ID
        or catalog.get("manifest_sha256") != MANIFEST_SHA256
    ):
        return None
    return f"https://huggingface.co/datasets/{REPO_ID}/blob/{REVISION}/{quote(path)}"


def _catalog(snapshot: HubDataset) -> tuple[dict, list[str]]:
    """Project the public index into the shared collector and replay catalog."""
    rows = pq.ParquetFile(snapshot.fetch("recordings.parquet")).read().to_pylist()
    names = []
    files = {label: [] for label in LABELS}
    for record in rows:
        row = {k: v for k, v in record.items() if v is not None}
        name = row["filename"]
        label = row.pop("label")
        if (
            label not in files
            or Path(name).parts != ("captures", label, Path(name).name)
            or not name.endswith(".parquet")
            or snapshot.checksums.get(name) != row["sha256"]
        ):
            raise ValueError(f"Unverified recording: {name}")
        names.append(name)
        row["filename"] = Path(name).name
        for key in ("optimal_pair_motion_file", "optimal_pair_static_presence_file"):
            if key in row:
                if row[key] not in snapshot.checksums:
                    raise ValueError(f"Missing pair for {name}")
                row[key] = Path(row[key]).name
        # The local tools group by day and recompute pairs within three hours.
        # Space distinct study days apart without inventing a real capture date.
        t = datetime(2000, 1, 1) + timedelta(
            days=2 * row.pop("day_index"), microseconds=row.pop("offset_us")
        )
        row["collected_at"] = t.isoformat(timespec="microseconds")
        row["device_id"] = row.pop("receiver_id")
        files[label].append(row)
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) != snapshot.checksums.keys() - {"recordings.parquet"}
    ):
        raise ValueError("Recording list and manifest disagree")
    return {
        "format_version": DATASET_FORMAT_VERSION,
        "source": REPO_ID,
        "manifest_sha256": MANIFEST_SHA256,
        "labels": {label: {} for label in LABELS},
        "files": files,
    }, names


def materialize(root: Path, directory: Path | None = None) -> int:
    """Verify all bytes and publish the catalog last. Never replace local edits."""
    snapshot = HubDataset(REPO_ID, REVISION, MANIFEST_SHA256, directory)
    catalog, names = _catalog(snapshot)
    payload = (json.dumps(catalog, indent=2) + "\n").encode()
    target = root / "recordings.json"

    def install(name: str) -> None:
        path = root / Path(name).relative_to("captures")
        if path.exists():
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != snapshot.checksums[name]
                ):
                    raise ValueError(f"Refusing to overwrite modified capture {path}")
            return
        atomic_write_bytes(path, snapshot.fetch(name).read_bytes())

    with dataset_info_lock(target):
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(
                f"Move your existing catalog and local captures aside first: {target}"
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(install, names))
        if not target.exists():
            atomic_write_bytes(target, payload)
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local copy of the exact Hub snapshot"
    )
    args = parser.parse_args()
    count = materialize(data_dir(), args.dataset_dir)
    print(f"Verified {count} recordings from {REPO_ID} at {REVISION}")


if __name__ == "__main__":
    main()
