# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Read the pinned public CSI snapshot, fetching only selected recordings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from .csi_io import HT20_CSI_LEN, normalize_stored_csi_bin_layout
from .hub_dataset import HubDataset
from .parquet_io import decode_csi

REPO_ID = "espectre-dev/presence"
REVISION = "8aa10c28a60e3724e2ecaae767ea7b76b6d29e83"
MANIFEST_SHA256 = "694475e7e8500ab795a00f3e58c9acb7dd296be29ff08ea5bf4770210eba759c"


class PresenceDataset(HubDataset):
    """Authenticate both indexes and the raw packet files against one manifest."""

    def __init__(self, directory: Path | None = None):
        super().__init__(REPO_ID, REVISION, MANIFEST_SHA256, directory)

    def recordings(self, sessions=None, chip=None):
        """One receiver per chip and session. Only timed recording cues label a walk."""
        events = pq.read_table(self.fetch("annotations.parquet"))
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

        catalog = pq.read_table(self.fetch("recordings.parquet"))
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
            paths = pool.map(self.fetch, selected)
            for row, path in zip(selected.values(), paths, strict=True):
                row["path"] = path
                yield row


def read_packets(path: Path):
    """Decode 64 signed I/Q pairs per row in the same order as motion captures."""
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
    iq = decode_csi(table["csi_data"])
    if iq.shape[1] != HT20_CSI_LEN:
        raise ValueError(f"Unexpected CSI width: {path}")
    arrays = {key: table[key].to_numpy() for key in cols}
    arrays["csi_data"] = normalize_stored_csi_bin_layout(iq)
    return arrays
