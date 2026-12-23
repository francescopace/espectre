# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Read the pinned public CSI snapshot, fetching only selected recordings."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from .csi_io import normalize_stored_csi_bin_layout

REPO_ID = "espectre-dev/presence"
REVISION = "7fe4b5cbd73f8e5cdb7508586bbe76ec3328b0c7"
MANIFEST_SHA256 = "fbe68ea3490516feebfc90a63c33d87f6cd2b911180a95f95549a5467b53f915"


class PresenceDataset:
    """Authenticate both indexes and the raw packet files against one manifest."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory
        manifest = self._fetch("SHA256SUMS", MANIFEST_SHA256)
        self.checksums = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if (
                name in self.checksums
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError(f"Invalid manifest entry: {name}")
            self.checksums[name] = digest

    def _fetch(self, name: str, expected: str) -> Path:
        if self.directory is None:
            path = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=name,
                    revision=REVISION,
                    token=False,
                )
            )
        else:
            path = self.directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {name} at {REVISION}")
        return path

    def recordings(self, sessions=None, chip=None):
        """One receiver per chip and session. Only timed recording cues label a walk."""
        events = pq.read_table(
            self._fetch("annotations.parquet", self.checksums["annotations.parquet"])
        )
        motion = {}
        for row in events.to_pylist():
            if (row["scope"], row["kind"], row["timing"]) == (
                "recording",
                "external_motion",
                "guided_interval",
            ):
                if row["filename"] in motion:
                    raise ValueError("Multiple guided walks in the same recording")
                motion[row["filename"]] = row

        catalog = pq.read_table(
            self._fetch("recordings.parquet", self.checksums["recordings.parquet"])
        )
        selected = {}
        for row in catalog.to_pylist():
            if sessions is not None and row["session_id"] not in sessions:
                continue
            if chip is not None and row["chip"] != chip:
                continue
            if row["experiment"] != "breathing" or row["dataset_role"] != "exclude":
                continue
            name = row["filename"]
            if name in selected or self.checksums.get(name) != row["sha256"]:
                raise ValueError(f"Duplicate or unverified recording: {name}")
            selected[name] = row
            if name in motion:
                row["external_motion"] = motion[name]
        # Limit concurrent Hub requests and keep catalog order independent of latency.
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = pool.map(
                self._fetch, selected, (self.checksums[n] for n in selected)
            )
            for row, path in zip(selected.values(), paths, strict=True):
                row["path"] = path
                yield row


def read_packets(path: Path):
    """Decode 64 signed I/Q pairs per row in the same order as the NPZ reader."""
    cols = [
        "device_ticks_us",
        "wifi_rx_ts_us",
        "channel",
        "ltf_type",
        "channel_width",
        "phy_mode",
        "rssi_dbm",
    ]
    table = pq.ParquetFile(path).read(columns=[*cols, "csi_data"], use_threads=False)
    if not table.num_rows or any(col.null_count for col in table.columns):
        raise ValueError(f"Empty or incomplete capture: {path}")
    csi = table["csi_data"].combine_chunks()
    if csi.type.byte_width != 128:
        raise ValueError(f"Unexpected CSI width: {path}")
    iq = np.frombuffer(
        csi.buffers()[1], dtype=np.int8, count=len(csi) * 128, offset=csi.offset * 128
    ).reshape(-1, 128)
    arrays = {key: table[key].to_numpy() for key in cols}
    arrays["csi_data"] = normalize_stored_csi_bin_layout(iq)
    return arrays
