# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Public V9 recordings alongside the frozen motion and presence benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from . import csi_io as ci
from . import motion_dataset, presence_dataset
from .hub_dataset import HubDataset
from .ml_feature_trackers import CHANNEL_SHAPE_BIN_US

_DATASETS = {"motion": motion_dataset, "presence": presence_dataset}


def _session_token(session_id: str) -> bytes:
    if not re.fullmatch(r"session-[0-9]{2,6}", session_id):
        raise ValueError("Expected a numeric public session alias")
    return session_id.encode("ascii").ljust(16, b"\0")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _profiles(packet):
    meta = packet.v9
    return {
        "layouts": meta.layout,
        "precisions": meta.precision,
        "phy_modes": packet.phy_mode,
        "ltf_types": packet.ltf_type,
        "channel_widths": packet.channel_width,
        "estimate_counts": meta.estimate_count,
        "stbc_states": meta.stbc_name,
    }


def _relative(value, origins, clock, *, wrap=False):
    if value is None:
        return None
    delta = value - origins.setdefault(clock, value)
    if wrap:
        # High Accuracy groups samples by the RX clock, not the first packet.
        # Remove whole bins so relative intervals and feature boundaries survive.
        first = (origins[clock] - 1) % CHANNEL_SHAPE_BIN_US + 1
        return (delta + first) & 0xFFFFFFFF
    if delta < 0:
        raise ValueError(f"{clock} precedes its origin")
    return delta + 1  # Zero in the binary header can mean unavailable.


def _redact(packet, token, origins):
    """Rebuild the binary fields as well as the columns read by Arrow clients."""
    if packet.raw_prefix is not None:
        prefix = list(ci.RAW_CSI_HTTP_FRAME_STRUCT.unpack(packet.raw_prefix))
        if (
            prefix[:4]
            != [
                ci.RAW_CSI_RESPONSE_MAGIC,
                ci.RAW_CSI_PROTOCOL_VERSION,
                packet.record_version,
                ci.RAW_CSI_HTTP_FRAME_STRUCT.size,
            ]
            or prefix[5:8] != [packet.raw_stream_sequence, len(packet.raw_record), 0]
            or prefix[9:] != [packet.raw_drop_total, packet.raw_send_backpressure_total]
        ):
            raise ValueError("Inconsistent V9 frame prefix")
        if prefix[4] != origins.setdefault("session", prefix[4]):
            raise ValueError("Multiple frame sessions in one capture")
        prefix[4] = token
        packet.raw_prefix = ci.RAW_CSI_HTTP_FRAME_STRUCT.pack(*prefix)

    if packet.device_id != origins.setdefault("receiver", packet.device_id):
        raise ValueError("Multiple receivers in one capture")
    packet.device_id = packet.firmware_version = None
    packet.frontend = "diagnostic"
    if packet.transport not in ("usb", "http"):
        packet.transport = "unknown"
    packet.device_ticks_us = _relative(packet.device_ticks_us, origins, "device")
    packet.wifi_rx_ts_us = _relative(packet.wifi_rx_ts_us, origins, "rx", wrap=True)
    packet.wifi_rx_start_ts_ns = _relative(packet.wifi_rx_start_ts_ns, origins, "start")
    header = ci.CSI_HEADER_STRUCT
    fields = list(header.unpack_from(packet.raw_record))
    fields[8:12] = [
        0,
        packet.device_ticks_us or 0,
        packet.wifi_rx_ts_us or 0,
        packet.wifi_rx_start_ts_ns or 0,
    ]
    packet.raw_record = header.pack(*fields) + packet.raw_record[header.size :]

    host = packet.host_monotonic_ns
    if (host is None) != origins.setdefault("fallback", host is None):
        raise ValueError("Cannot mix wall and monotonic receipt clocks")
    if host is None:
        host = round(packet.timestamp * 1_000_000_000)
    if "last_host" in origins and host < origins["last_host"]:
        raise ValueError("Non-monotonic receipt time")
    origins["last_host"] = host
    elapsed = (host - origins.setdefault("host", host)) // 1000
    packet.host_monotonic_ns = elapsed * 1000
    packet.timestamp = elapsed / 1_000_000


def export_capture(
    source: Path | Iterable[Path], destination: Path, session_id: str
) -> dict:
    """Stage a de-identified, single-receiver V9 table. Review consent separately."""
    token = _session_token(session_id)
    profiles = {}
    origins = {}
    payload = hashlib.sha256()
    chip = None
    count = 0
    paths = [source] if isinstance(source, (str, Path)) else source
    last_sequence = 0
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "packets.parquet"
        with ci.V9ParquetWriter(staged) as writer:
            for packet in chain.from_iterable(map(ci.iter_v9_packets, paths)):
                if packet.raw_stream_sequence is not None:
                    if packet.raw_stream_sequence <= last_sequence:
                        raise ValueError("Out-of-order V9 capture")
                    last_sequence = packet.raw_stream_sequence
                if count and packet.chip != chip:
                    raise ValueError("Multiple chips in one capture")
                chip = packet.chip
                for field, value in _profiles(packet).items():
                    profiles.setdefault(field, set()).add(value)
                payload.update(packet.raw_payload)
                _redact(packet, token, origins)
                writer.write(packet)
                count += 1
        if not count:
            raise ValueError("Empty V9 recording")
        # Expose only complete tables, without replacing an earlier export.
        os.link(staged, destination)
    return {
        "session_id": session_id,
        "chip": chip.lower(),
        "packet_count": count,
        "duration_us": (origins["last_host"] - origins["host"]) // 1000,
        "sha256": _digest(destination),
        "payload_sha256": payload.hexdigest(),
        **{key: sorted(values) for key, values in profiles.items()},
    }


class V9Dataset(HubDataset):
    """Read the raw supplement without admitting it to the detector benchmarks."""

    manifest_name = "v9/SHA256SUMS"

    def __init__(self, dataset: str, directory: Path | None = None):
        source = _DATASETS[dataset]
        super().__init__(
            source.REPO_ID, source.V9_REVISION, source.V9_MANIFEST_SHA256, directory
        )

    def recordings(self, sessions=None):
        """Yield verified paths with annotations and per-estimate exclusions."""

        def rows(name):
            return pq.ParquetFile(self.fetch(name)).read().to_pylist()

        recordings = rows("v9/recordings.parquet")
        annotations = rows("v9/annotations.parquet")
        files = {"v9/recordings.parquet", "v9/annotations.parquet"}
        exclusions = []
        if "v9/exclusions.parquet" in self.checksums:
            files.add("v9/exclusions.parquet")
            exclusions = rows("v9/exclusions.parquet")
        ids = set()
        for row in recordings:
            sid, filename = row["session_id"], row["filename"]
            _session_token(sid)
            if (
                sid in ids
                or filename != f"v9/captures/{sid}.parquet"
                or self.checksums.get(filename) != row["sha256"]
                or row["dataset_role"] != "exclude"
            ):
                raise ValueError(f"Unverified V9 recording: {sid}")
            ids.add(sid)
            files.add(filename)
        if files != set(self.checksums) or any(
            item["session_id"] not in ids for item in annotations + exclusions
        ):
            raise ValueError("V9 catalog and manifest disagree")
        for row in recordings:
            sid = row["session_id"]
            if sessions is not None and sid not in sessions:
                continue
            yield {
                **row,
                "path": self.fetch(row["filename"]),
                "annotations": [
                    item for item in annotations if item["session_id"] == sid
                ],
                "exclusions": [
                    item for item in exclusions if item["session_id"] == sid
                ],
            }


def verify_recording(row: dict) -> int:
    """Check packet evidence, annotation coverage, and the original payload digest."""
    token = _session_token(row["session_id"])
    payload = hashlib.sha256()
    profiles = {}
    events = iter(row["annotations"])
    active = None
    last_sequence = elapsed = count = 0
    bounds = set()
    for gap in row["exclusions"]:
        if gap["first_sequence"] > gap["last_sequence"]:
            raise ValueError("Reversed V9 exclusion")
        bounds.update((gap["first_sequence"], gap["last_sequence"]))
    for packet in ci.iter_v9_packets(row["path"]):
        sequence = packet.raw_stream_sequence
        if sequence is None and packet.raw_prefix is None:
            # Unframed diagnostic records use one-based row positions in sidecars.
            sequence = count + 1
        host = packet.host_monotonic_ns
        if (
            packet.chip.lower() != row["chip"]
            or packet.device_id is not None
            or packet.firmware_version is not None
            or (
                packet.raw_prefix is not None
                and ci.RAW_CSI_HTTP_FRAME_STRUCT.unpack(packet.raw_prefix)[4] != token
            )
            or host is None
            or host % 1000
            or host < elapsed * 1000
            or (not count and host != 0)
            or packet.timestamp != (host // 1000) / 1_000_000
            or sequence is None
            or sequence <= last_sequence
        ):
            raise ValueError("Invalid public V9 packet metadata or order")
        elapsed = host // 1000
        if active is None:
            active = next(events, None)
            if active is None or active["first_sequence"] != sequence:
                raise ValueError("Missing V9 annotation")
        t = (
            packet.device_ticks_us - 1
            if packet.device_ticks_us is not None
            else elapsed
        ) + row["first_sample_us"]
        if (
            sequence > active["last_sequence"]
            or not active["start_us"] <= t < active["end_us"]
        ):
            raise ValueError("V9 annotation disagrees with packet clock or sequence")
        if sequence == active["last_sequence"]:
            active = None
        bounds.discard(sequence)
        for gap in row["exclusions"]:
            if (
                gap["first_sequence"] <= sequence <= gap["last_sequence"]
                and not 0 <= gap["estimate_index"] < packet.v9.estimate_count
            ):
                raise ValueError("V9 exclusion refers to an absent estimate")
        last_sequence = sequence
        for key, value in _profiles(packet).items():
            profiles.setdefault(key, set()).add(value)
        payload.update(packet.raw_payload)
        count += 1
    if (
        active
        or next(events, None)
        or bounds
        or not count
        or count != row["packet_count"]
        or elapsed != row["duration_us"]
        or payload.hexdigest() != row["payload_sha256"]
        or any(sorted(values) != row[key] for key, values in profiles.items())
    ):
        raise ValueError("V9 catalog does not match packet evidence")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=_DATASETS)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Local dataset root containing v9/"
    )
    args = parser.parse_args()
    dataset = V9Dataset(args.dataset, args.dataset_dir)
    counts = [verify_recording(row) for row in dataset.recordings()]
    print(
        f"Verified {len(counts)} V9 recordings ({sum(counts)} packets) from {dataset.repo_id} at {dataset.revision}"
    )


if __name__ == "__main__":
    main()
