# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""V9 driver payloads. Keep every original byte separate from derived CSI views."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa

    from .csi_io import CSIPacket


RAW_CSI_RECORD_VERSION_V9 = 9
RAW_CSI_MAX_PAYLOAD_BYTES = 512
CSI_V9_METADATA_STRUCT = struct.Struct("<12BHHIHH")
CSI_V9_HEADER_SIZE = 88
_PAIRS_PER_ESTIMATE = {1: 64, 2: 64, 3: 57, 4: 53, 5: 26, 6: 117, 7: 245, 8: 128, 9: 128, 10: 121}
HT40_LAYOUTS = {6: "compact", 8: "classic", 9: "centered", 10: "classic_stbc"}


@dataclass(frozen=True, slots=True)
class V9Metadata:
    """Receive evidence carried after the common CSI header."""

    band: int
    precision: int
    packing: int
    layout: int
    estimate_count: int
    stbc: int
    source: int
    mcs: int
    rx_flags: int
    stbc_raw: int
    rate: int
    reserved: int
    estimate_bytes: int
    estimate2_offset: int
    sig1: int
    sig2: int
    rx_estimate_len: int

    @property
    def band_name(self) -> str:
        return f"{self.band}g"

    @property
    def stbc_name(self) -> str:
        return ("unknown", "no", "yes")[self.stbc]

    @property
    def source_name(self) -> str:
        return ("unknown", "ap_unicast", "direct_peer", "ack", "other")[self.source]

    def valid(self, pairs: int, length: int, channel: int) -> bool:
        """Check layout, packing, and byte boundaries before touching either estimate."""
        if (
            self.band not in (2, 5) or not channel or (self.band == 2) != (channel <= 14)
            or not 0 < length <= RAW_CSI_MAX_PAYLOAD_BYTES or pairs != _PAIRS_PER_ESTIMATE.get(self.layout)
            or self.reserved or self.rx_flags & ~15 or self.source > 4 or self.stbc > 2
            or self.estimate_count not in (1, 2)
            or self.estimate2_offset != (self.estimate_bytes if self.estimate_count == 2 else 0)
        ):
            return False
        if self.layout == 5:
            return (
                (self.precision, self.packing, self.estimate_count) == (12, 2, 1)
                and self.estimate_bytes == 104 and length in (104, 106, 108)
            )
        # Classic HT40 STBC ends with two alignment bytes outside its only estimate.
        padding = 2 if self.layout == 10 else 0
        return (
            (self.precision, self.packing) == (8, 1)
            and (self.layout not in (4, 7, 10) or self.estimate_count == 1)
            and self.estimate_bytes == pairs * 2
            and length == self.estimate_bytes * self.estimate_count + padding
        )

    def components(self, payload: bytes, estimate: int) -> np.ndarray:
        """Decode one estimate, excluding any trailing bytes from the component view."""
        if not 0 <= estimate < self.estimate_count:
            raise ValueError("V9 estimate index out of range")
        offset = self.estimate2_offset if estimate else 0
        if self.packing == 1:
            return np.frombuffer(payload, dtype=np.int8, count=self.estimate_bytes, offset=offset).copy()
        words = np.frombuffer(payload, dtype="<u2", count=self.estimate_bytes // 2, offset=offset)
        return ((words & 0xFFF).astype(np.int16) ^ 0x800) - 0x800


def decode_v9(packet: CSIPacket, estimate: int = 0) -> np.ndarray:
    """Return one signed estimate in driver order, using a zero-based index."""
    if packet.v9 is None:
        raise ValueError("Expected a V9 CSI record")
    return packet.v9.components(packet.raw_payload, estimate)


# The binary fields are authoritative. Scalar columns permit scans without
# decoding every packet. The V8 detector matrix is intentionally absent.
_PACKET_COLUMNS = {
    "timestamp": "float64",
    "host_monotonic_ns": "uint64",
    "transport": "string",
    "frontend": "string",
    "device_ticks_us": "uint64",
    "wifi_rx_ts_us": "uint32",
    "wifi_rx_start_ts_ns": "uint64",
    "seq_num": "uint32",
    "raw_flags": "uint8",
    "fresh_record_total": "uint32",
    "request_accepted_total": "uint32",
    "transport_backpressure_total": "uint64",
    "raw_stream_sequence": "uint64",
    "raw_drop_total": "uint64",
    "raw_send_backpressure_total": "uint64",
    "channel": "uint8",
    "rssi_dbm": "int8",
    "noise_floor_dbm": "int8",
    "phy_mode": "string",
    "ltf_type": "string",
    "channel_width": "string",
}
_METADATA_COLUMNS = {
    "band": "uint8",
    "precision": "uint8",
    "packing": "uint8",
    "layout": "uint8",
    "estimate_count": "uint8",
    "stbc": "uint8",
    "source": "uint8",
    "mcs": "uint8",
    "rx_flags": "uint8",
    "stbc_raw": "uint8",
    "rate": "uint8",
    "estimate_bytes": "uint16",
    "estimate2_offset": "uint16",
    "sig1": "uint32",
    "sig2": "uint16",
    "rx_estimate_len": "uint16",
}


def _schema() -> pa.Schema:
    import pyarrow as pa

    return pa.schema({
        "record_header": pa.binary(CSI_V9_HEADER_SIZE),
        "payload": pa.binary(),
        "frame_prefix": pa.binary(60),
        "firmware": pa.string(),
        **_PACKET_COLUMNS,
        **_METADATA_COLUMNS,
    }, metadata={b"espectre_csi_record_version": b"9"})


class V9ParquetWriter:
    """Write bounded batches to a new private capture, including on interruption."""

    def __init__(self, path: Path | str, *, batch_size: int = 4096):
        import pyarrow.parquet as pq

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.path = Path(path)
        self.count = 0
        self._batch_size = batch_size
        self._rows = []
        self._schema = _schema()
        self._stream = self.path.open("xb")
        try:
            self._writer = pq.ParquetWriter(self._stream, self._schema, compression="zstd")
        except BaseException:
            self._stream.close()
            raise

    def write(self, packet: CSIPacket) -> None:
        if self._stream.closed:
            raise ValueError("V9 writer is closed")
        if packet.v9 is None or packet.raw_record is None:
            raise ValueError("V9 writer requires an original V9 driver record")
        meta = packet.v9
        self._rows.append({
            "record_header": packet.raw_record[:CSI_V9_HEADER_SIZE],
            "payload": packet.raw_payload,
            "frame_prefix": packet.raw_prefix,
            "firmware": packet.firmware_version,
            **{name: getattr(packet, name) for name in _PACKET_COLUMNS},
            **{name: getattr(meta, name) for name in _METADATA_COLUMNS},
        })
        self.count += 1
        if len(self._rows) >= self._batch_size:
            self._flush()

    def _flush(self):
        if self._rows:
            import pyarrow as pa

            table = pa.Table.from_pylist(self._rows, schema=self._schema)
            self._rows.clear()
            self._writer.write_table(table)

    def close(self) -> None:
        if not self._stream.closed:
            try:
                self._flush()
            finally:
                try:
                    self._writer.close()
                finally:
                    self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def iter_v9_rows(path: Path | str):
    """Reject detector-layout tables and read complete driver records in bounded batches."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as capture:
        if not capture.schema_arrow.equals(_schema(), check_metadata=True):
            raise ValueError("Expected an ESPectre V9 Parquet capture")
        for batch in capture.iter_batches(batch_size=4096):
            yield from batch.to_pylist()
