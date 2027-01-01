# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Remove identifying metadata before CLI captures reach either Parquet writer."""

from __future__ import annotations

import hmac
import json
import secrets
import time
from dataclasses import replace
from datetime import datetime, timedelta

from . import csi_io, dataset_metadata
from .atomic_io import atomic_write_text
from .ml_feature_trackers import CHANNEL_SHAPE_BIN_US
from .repo_paths import repo_root


_SESSION_FILE = repo_root() / ".cache" / "collect" / "session.json"
# Keep consecutive V8 trials linkable for the dataset's three-hour pairing window.
_IDLE_NS = 3 * 60 * 60 * 1_000_000_000


def relative_rx_timestamp_us(value: int, origin: int) -> int:
    """Remove whole High Accuracy bins while preserving unsigned RX intervals."""
    # Keep the first valid reading in 1..CHANNEL_SHAPE_BIN_US, including
    # when the receiver starts exactly on a bin boundary.
    first = (int(origin) - 1) % CHANNEL_SHAPE_BIN_US + 1
    return (int(value) - int(origin) + first) & 0xFFFFFFFF


class CollectionPrivacy:
    """Share a short-lived pseudonym key and a relative clock across local receivers."""

    def __init__(self) -> None:
        path = _SESSION_FILE
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with dataset_metadata.dataset_info_lock(path):
            now = time.monotonic_ns()
            state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if state is None or not 0 <= now - state["last_ns"] <= _IDLE_NS:
                # Advance artificial study days without storing a calendar date.
                day = 0 if state is None else 2 + state["day"] + (
                    state["last_ns"] - state["origin_ns"]
                ) // 86_400_000_000_000
                state = dict(key=secrets.token_hex(32), origin_ns=now, day=day)
            state["last_ns"] = now
            atomic_write_text(path, json.dumps(state))
        self._key = bytes.fromhex(state["key"])
        self._origin_ns = state["origin_ns"]
        self._day = state["day"]
        self._token = secrets.token_bytes(16)
        self._clocks: dict[tuple[int | None, str], int] = {}
        self._first_host_ns: int | None = None
        self._first_timestamp: float | None = None

    def _alias(self, value: bytes) -> bytes:
        return hmac.digest(self._key, value, "sha256")[:8]

    def device_id(self, original: int | None) -> int | None:
        if original is None:
            return None
        # Zero denotes missing device metadata in the common record header.
        return int.from_bytes(self._alias(int(original).to_bytes(8, "little")), "little") or 1

    def catalog_time(self) -> str:
        elapsed_us = (time.monotonic_ns() - self._origin_ns) // 1000
        return (datetime(2100, 1, 1) + timedelta(days=self._day, microseconds=elapsed_us)).isoformat()

    def relative(self, device: int | None, clock: str, value: int | None) -> int | None:
        if value is None:
            return None
        origin = self._clocks.setdefault((device, clock), int(value))
        if clock == "wifi_rx_ts_us":
            return relative_rx_timestamp_us(value, origin)
        # Reserve zero for missing device ticks.
        return (int(value) - origin + 1) % (1 << 64)

    def metadata(self, packet: csi_io.CSIPacket) -> csi_io.CSIPacket:
        """Leave the receiver's packet intact for live checks and later callbacks."""
        return replace(
            packet, device_id=self.device_id(packet.device_id), source_ip=None,
            transport_target=None, firmware_identity=None, firmware_version=None,
            frontend=packet.frontend if packet.frontend in ("native", "esphome", "matter") else None,
            transport=packet.transport if packet.transport in ("http", "usb") else "unknown",
        )

    def v9_packet(self, packet: csi_io.CSIPacket) -> csi_io.CSIPacket:
        saved = self.metadata(packet)
        if packet.raw_prefix is not None:
            prefix = list(csi_io.RAW_CSI_HTTP_FRAME_STRUCT.unpack(packet.raw_prefix))
            prefix[4] = self._token
            saved.raw_prefix = csi_io.RAW_CSI_HTTP_FRAME_STRUCT.pack(*prefix)

        header = csi_io.CSI_HEADER_STRUCT
        fields = list(header.unpack_from(packet.raw_record))
        saved.device_ticks_us = self.relative(packet.device_id, "device_ticks_us", packet.device_ticks_us)
        saved.wifi_rx_ts_us = self.relative(packet.device_id, "wifi_rx_ts_us", packet.wifi_rx_ts_us)
        saved.wifi_rx_start_ts_ns = self.relative(packet.device_id, "wifi_rx_start_ts_ns", packet.wifi_rx_start_ts_ns)
        fields[8:12] = [saved.device_id or 0, saved.device_ticks_us or 0,
                        saved.wifi_rx_ts_us or 0, saved.wifi_rx_start_ts_ns or 0]
        saved.raw_record = header.pack(*fields) + packet.raw_record[header.size:]

        if self._first_timestamp is None:
            self._first_timestamp = packet.timestamp
            self._first_host_ns = packet.host_monotonic_ns
        if packet.host_monotonic_ns is None or self._first_host_ns is None:
            # Never mix a wall-clock value into the monotonic time domain.
            saved.host_monotonic_ns = None
            saved.timestamp = packet.timestamp - self._first_timestamp
        else:
            saved.host_monotonic_ns = packet.host_monotonic_ns - self._first_host_ns
            saved.timestamp = saved.host_monotonic_ns / 1_000_000_000
        return saved

    def clock_summary(self) -> dict:
        """Align parallel V9 receivers without publishing the host's clock origin."""
        if self._first_host_ns is None:
            return {}
        return {
            "clock_group": self._alias(b"clock").hex(),
            "session_offset_ns": self._first_host_ns - self._origin_ns,
        }
