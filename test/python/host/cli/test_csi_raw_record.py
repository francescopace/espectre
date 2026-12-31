# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - Raw CSI Record Tests

Unit tests for the transport-neutral CSI raw record parser and dataset writer.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

import asyncio
import copy
import errno
import hashlib
import io
import json
import multiprocessing
import queue
import socket
import sys
import threading
import time
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.error import HTTPError

import numpy as np
import pytest

from support.dataset_cases import declare_object_array
from tools.lib.atomic_io import atomic_save_parquet
from tools.lib.parquet_io import read_parquet_arrays
from tools.home_assistant_addon import espectre_traffic_generator
from tools.home_assistant_addon import traffic as traffic_addon
from tools.home_assistant_addon import ha_client, panel
from tools.traffic_generator_docker import devices as standalone_devices
from tools.traffic_generator_docker import server as standalone
from tools.lib import csi_io, dataset_metadata
from tools.lib.ht40_realign import Ht40Realigner
from tools.lib.ml_feature_trackers import CHANNEL_SHAPE_BIN_US
from tools.lib.v9_dataset import export_capture, verify_recording
from espectre_cli.device_transport import DirectProtocolError, DirectRequestError
from tools.lib.csi_io import (
    CSICollector,
    CSIReceiver,
    DirectRawCSIReceiver,
    CSI_HEADER_STRUCT,
    RAW_CSI_FLAG_HT_SMOOTHING,
    RAW_CSI_FLAG_HT_SMOOTHING_VALID,
    RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID,
    RAW_CSI_FLAG_WIFI_RX_TS_VALID,
    RAW_CSI_RECORD_MAGIC,
    RAW_CSI_RECORD_VERSION,
    RAW_CSI_RECORD_VERSION_V8,
    RAW_CSI_HTTP_FRAME_STRUCT,
    RAW_CSI_PROTOCOL_VERSION,
    RAW_CSI_RESPONSE_MAGIC,
    load_parquet_arrays,
    load_parquet_as_packets,
    load_parquet_packet_view,
    normalize_stored_csi_bin_layout,
    project_ht40_pairs,
    project_ht40_sums,
)

from device_utils import (
    HT20_CENTERED_ONLY_NULL_BINS,
    HT20_CLASSIC_ONLY_NULL_BINS,
)


def _layout_rows(null_bins, num_rows=3):
    """Build CSI rows populated everywhere except one layout's guard bins."""
    rows = np.zeros((num_rows, 128), dtype=np.int8)
    for bin_index in range(64):
        rows[:, bin_index * 2] = 7 + (bin_index % 5)
        rows[:, bin_index * 2 + 1] = -3 - (bin_index % 4)
    for bin_index in null_bins:
        rows[:, bin_index * 2] = 0
        rows[:, bin_index * 2 + 1] = 0
    return rows


@pytest.mark.parametrize("project,edge", [(project_ht40_pairs, (57, -113)), (project_ht40_sums, (113, -226))])
def test_ht40_pair_projection_matches_compact_classic_and_padded_stbc(project, edge):
    tones = np.r_[-58:-1, 2:59]
    compact = np.zeros((1, 117, 2), dtype=np.int8)
    compact[0, 58 + tones] = np.column_stack((tones, -2 * tones))
    expected = project(compact.reshape(1, -1), layout="compact")
    for n, layout in ((128, "classic"), (121, "classic_stbc")):
        raw = np.full((1, n + n % 2, 2), 99, dtype=np.int8)
        raw[:, :n] = 0
        raw[0, tones % n] = compact[0, 58 + tones]
        raw[0, :2] = 85  # DC, CSD, or an invalid first word.
        original = raw.copy()
        np.testing.assert_array_equal(project(raw.reshape(1, -1), layout=layout), expected)
        np.testing.assert_array_equal(raw, original)
        if n == 128:
            both = np.concatenate((raw, np.roll(raw, 64, axis=1)))
            np.testing.assert_array_equal(
                project(both.reshape(2, -1), layout="full"), np.repeat(expected, 2, axis=0)
            )
    np.testing.assert_array_equal(expected[0, 8:10], -np.asarray(edge))
    np.testing.assert_array_equal(expected[0, 120:122], edge)


def test_ht40_pair_sums_retain_signed_extremes_and_half_steps():
    raw = np.zeros((1, 117, 2), dtype=np.int8)
    raw[0, 1:5] = [(-128, 127), (-128, 127), (-128, 127), (127, -126)]
    raw[0, 60:62] = [(-128, 127), (-125, 126)]
    sums = project_ht40_sums(raw.reshape(1, -1), layout="compact")
    pairs = project_ht40_pairs(raw.reshape(1, -1), layout="compact")
    assert sums.dtype == np.int16 and pairs.dtype == np.int8
    np.testing.assert_array_equal(sums.reshape(64, 2)[[4, 5, 33]], [(-256, 254), (-1, 1), (-253, 253)])
    np.testing.assert_array_equal(pairs.reshape(64, 2)[[4, 5, 33]], [(-128, 127), (-1, 1), (-127, 127)])


@pytest.mark.parametrize("project", [project_ht40_pairs, project_ht40_sums])
def test_ht40_projection_rejects_ambiguous_or_malformed_estimates(project):
    with pytest.raises(ValueError, match="Ambiguous"):
        project(np.zeros((1, 256), dtype=np.int8), layout="full")
    with pytest.raises(ValueError, match="center"):
        project(np.ones((1, 234), dtype=np.int8), layout="compact")
    with pytest.raises(ValueError, match="size"):
        project(np.zeros((1, 256), dtype=np.int8), layout="compact")


def test_stored_classic_layout_is_rotated_to_centered():
    classic = _layout_rows(HT20_CLASSIC_ONLY_NULL_BINS)
    rotated = normalize_stored_csi_bin_layout(classic)
    np.testing.assert_array_equal(rotated, np.roll(classic, 64, axis=1))


def test_stored_centered_layout_is_left_alone():
    centered = _layout_rows(HT20_CENTERED_ONLY_NULL_BINS)
    np.testing.assert_array_equal(normalize_stored_csi_bin_layout(centered), centered)


def test_sparse_rows_are_left_alone():
    """Rows null under both conventions carry no evidence either way."""
    sparse = np.zeros((3, 128), dtype=np.int8)
    sparse[:, :4] = np.array([1, 2, 3, 4], dtype=np.int8)
    np.testing.assert_array_equal(normalize_stored_csi_bin_layout(sparse), sparse)


def test_load_parquet_arrays_rotates_classic_recordings(tmp_path):
    filepath = tmp_path / "classic_layout.parquet"
    classic = _layout_rows(HT20_CLASSIC_ONLY_NULL_BINS)
    atomic_save_parquet(filepath, {
        "csi_data": classic,
        "num_subcarriers": 64,
        "label": "motion",
        "chip": "c3",
    })

    loaded = load_parquet_arrays(filepath)["csi_data"]
    np.testing.assert_array_equal(loaded, np.roll(classic, 64, axis=1))


def test_load_parquet_arrays_returns_read_only_cached_mapping(tmp_path):
    filepath = tmp_path / "read_only_arrays.parquet"
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": "motion",
        "chip": "c3",
    })

    arrays = load_parquet_arrays(filepath)

    assert arrays["csi_data"].flags.writeable is False
    with pytest.raises(TypeError):
        arrays["extra"] = np.zeros(1, dtype=np.int8)


def test_packet_view_is_read_only_but_packet_loader_returns_writable_copies(tmp_path):
    filepath = tmp_path / "packet_views.parquet"
    atomic_save_parquet(filepath, {
        "csi_data": np.arange(128, dtype=np.int8).reshape(1, 128),
        "num_subcarriers": 64,
        "label": "motion",
        "chip": "c3",
    })

    packet_view = load_parquet_packet_view(filepath)
    assert packet_view[0]["csi_data"].flags.writeable is False
    with pytest.raises(TypeError):
        packet_view[0]["label"] = "changed"

    packets = load_parquet_as_packets(filepath)
    assert packets[0]["csi_data"].flags.writeable is True
    packets[0]["csi_data"][0] = -5
    assert load_parquet_packet_view(filepath)[0]["csi_data"][0] != -5


def build_packet(
    *,
    seq_num=1,
    chip_code=6,
    flags=0,
    payload=None,
    device_id=0x112233445566,
    device_ticks_us=123456,
    wifi_rx_ts_us=0,
    wifi_rx_start_ts_ns=0,
    channel=6,
    rssi_dbm=-42,
    noise_floor_dbm=-96,
    transport_backpressure_total=0,
    fresh_record_total=0,
    request_accepted_total=0,
    phy_mode=2,
    ltf_type=2,
    channel_width=1,
    version=RAW_CSI_RECORD_VERSION,
):
    payload_values = payload if payload is not None else [1, 2, 3, 4]
    payload = np.array(payload_values, dtype=np.int8).tobytes()
    num_sc = len(payload) // 2
    header = CSI_HEADER_STRUCT.pack(
        RAW_CSI_RECORD_MAGIC,
        version,
        CSI_HEADER_STRUCT.size,
        chip_code,
        flags,
        seq_num,
        num_sc,
        len(payload),
        device_id,
        device_ticks_us,
        wifi_rx_ts_us,
        wifi_rx_start_ts_ns,
        channel,
        rssi_dbm,
        noise_floor_dbm,
        transport_backpressure_total,
        fresh_record_total,
        request_accepted_total,
        phy_mode,
        ltf_type,
        channel_width,
    )
    return header + payload


def test_parse_packet_accepts_transport_neutral_v8_header():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packet = receiver._parse_packet(
        build_packet(
            seq_num=7,
            payload=[10, 20, -30, 40],
            device_ticks_us=987654,
            channel=11,
            rssi_dbm=-55,
        )
    )

    assert packet is not None
    assert packet.seq_num == 7
    assert packet.num_subcarriers == 2
    assert packet.chip == 'C6'
    assert packet.device_ticks_us == 987654
    assert packet.channel == 11
    assert packet.rssi_dbm == -55
    assert packet.transport_backpressure_total == 0
    assert packet.phy_mode == 'ht'
    assert packet.ltf_type == 'ht-ltf'
    assert packet.channel_width == '20'
    np.testing.assert_array_equal(packet.iq_raw, np.array([10, 20, -30, 40], dtype=np.int8))
    np.testing.assert_allclose(packet.iq_complex, np.array([20 + 10j, 40 - 30j], dtype=np.complex64))


def test_parse_packet_preserves_legacy_lltf_metadata_and_iq():
    payload = [10, -20] * 64
    packet = CSIReceiver(bind_host='127.0.0.1')._parse_packet(
        build_packet(phy_mode=1, ltf_type=1, payload=payload)
    )

    assert packet is not None
    assert packet.record_version == RAW_CSI_RECORD_VERSION
    assert packet.phy_mode == 'legacy'
    assert packet.ltf_type == 'lltf'
    assert packet.iq_raw.tolist() == payload


def test_parse_packet_accepts_v8_transport_neutral_counters_byte_for_byte():
    receiver = CSIReceiver(bind_host="127.0.0.1", derive_complex=False)
    record = build_packet(
        version=RAW_CSI_RECORD_VERSION_V8,
        transport_backpressure_total=11,
        fresh_record_total=22,
        request_accepted_total=33,
        payload=[1, -2, 3, -4],
    )

    packet = receiver._parse_packet(record)

    assert packet is not None
    assert packet.record_version == RAW_CSI_RECORD_VERSION_V8
    assert packet.transport_backpressure_total == 11
    assert packet.fresh_record_total == 22
    assert packet.request_accepted_total == 33
    assert record[: CSI_HEADER_STRUCT.size] == CSI_HEADER_STRUCT.pack(
        RAW_CSI_RECORD_MAGIC,
        RAW_CSI_RECORD_VERSION_V8,
        64,
        6,
        0,
        1,
        2,
        4,
        0x112233445566,
        123456,
        0,
        0,
        6,
        -42,
        -96,
        11,
        22,
        33,
        2,
        2,
        1,
    )


def _v9_record(
    payload, *, layout=4, count=1, seq=1, flags=10, chip_code=5, channel=6, phy=None, ltf=None, width=1,
    wifi_rx_ts_us=75000, wifi_rx_start_ts_ns=0, fresh_count=1, **changes,
):
    pairs = {1: 64, 2: 64, 3: 57, 4: 53, 5: 26, 6: 117, 7: 245, 8: 128, 9: 128, 10: 121}[layout]
    packed = layout == 5
    size = pairs * (4 if packed else 2)
    lltf = layout in (4, 5)
    fields = dict(
        band=2, precision=12 if packed else 8, packing=2 if packed else 1,
        layout=layout, estimate_count=count, stbc=0, source=2, mcs=0,
        rx_flags=7, stbc_raw=255, rate=11, reserved=0,
        estimate_bytes=size, estimate2_offset=size if count == 2 else 0,
        sig1=0x12345678, sig2=0xABCD, rx_estimate_len=len(payload),
    )
    fields.update(changes)
    header = CSI_HEADER_STRUCT.pack(
        RAW_CSI_RECORD_MAGIC, 9, 88, chip_code, flags, seq, pairs, len(payload),
        0x112233445566, 100000 * seq, wifi_rx_ts_us, wifi_rx_start_ts_ns, channel, -42, -96, 7, fresh_count, seq,
        phy if phy is not None else (1 if lltf else 2), ltf if ltf is not None else (1 if lltf else 2), width,
    )
    return header + csi_io.CSI_V9_METADATA_STRUCT.pack(*fields.values()) + payload


@pytest.mark.parametrize("chip_code", [1, 2, 3, 4])
@pytest.mark.parametrize("layout,ltf,width,size", [(2, 2, 1, 128), (2, 1, 1, 128), (8, 2, 2, 256)])
def test_v9_classic_ht_smoothing_survives_parquet_without_synthesizing_sig(
    tmp_path, chip_code, layout, ltf, width, size,
):
    path = tmp_path / "classic.parquet"
    records = [
        _v9_record(
            bytes(range(size)), chip_code=chip_code, layout=layout, ltf=ltf, width=width, seq=i, flags=flags,
            rx_flags=8, source=1, stbc=1, stbc_raw=0, mcs=3, sig1=0, sig2=0, rx_estimate_len=0,
        )
        for i, flags in enumerate((0x0A, 0x1A, 0x3A), start=1)
    ]
    with csi_io.V9ParquetWriter(path) as writer:
        for record in records:
            packet, _ = csi_io.parse_csi_record(record)
            writer.write(packet)
    for packet, record, expected in zip(csi_io.iter_v9_packets(path), records, (None, False, True), strict=True):
        assert packet.raw_record == record
        assert packet.csi_fresh and packet.wifi_rx_ts_us == 75000
        assert packet.v9.rx_flags == 8 and packet.v9.sig1 == packet.v9.sig2 == 0
        assert csi_io.ht_smoothing_recommended(packet) is expected


def test_ht_smoothing_requires_v9_ht_evidence():
    flags = 10 | RAW_CSI_FLAG_HT_SMOOTHING_VALID | RAW_CSI_FLAG_HT_SMOOTHING
    for record in (
        build_packet(version=RAW_CSI_RECORD_VERSION_V8, chip_code=1, flags=flags),
        _v9_record(bytes(128), layout=2, chip_code=1, flags=0x2A, rx_flags=8, sig1=0, sig2=0),
        _v9_record(bytes(106), chip_code=1, flags=flags, rx_flags=8, sig1=0, sig2=0),
        _v9_record(bytes(114), layout=3, phy=3, ltf=3, sig1=0x07005603, stbc=1, stbc_raw=0, mcs=3),
        _v9_record(bytes(114), layout=3, phy=3, ltf=3, flags=flags),
        _v9_record(bytes(114), layout=3, sig1=0x07005683, stbc=1, stbc_raw=0, mcs=3),
        _v9_record(bytes(114), layout=3, flags=2, sig1=0x07005603, stbc=1, stbc_raw=0, mcs=3),
        _v9_record(bytes(114), layout=3, flags=flags & ~csi_io.RAW_CSI_FLAG_FRESH),
        _v9_record(bytes(114), layout=3, sig1=0x07005603, stbc=1, stbc_raw=0, mcs=4),
        _v9_record(bytes(114), layout=3, sig1=0x07005603, stbc=2, stbc_raw=1, mcs=3),
    ):
        packet, _ = csi_io.parse_csi_record(record)
        assert csi_io.ht_smoothing_recommended(packet) is None


@pytest.mark.parametrize("chip_code", [5, 6])
@pytest.mark.parametrize("layout,width,size,low_sig", [(3, 1, 114, 0x06005603), (6, 2, 234, 0x06005683)])
def test_v9_ht_smoothing_prefers_common_flags_and_recovers_older_sig_from_parquet(
    tmp_path, chip_code, layout, width, size, low_sig,
):
    high_sig = low_sig | (1 << 24)
    cases = [
        # Older captures can lack both the common flags and decoded MCS/STBC.
        (0x0A, low_sig, False), (0x0A, high_sig, True),
        # A valid common flag wins even if HT-SIG disagrees or is unavailable.
        (0x1A, high_sig, False), (0x3A, low_sig, True),
        (0x1A, 0, False), (0x3A, 0, True),
    ]
    path = tmp_path / "smoothing.parquet"
    records = []
    with csi_io.V9ParquetWriter(path) as writer:
        for i, (flags, sig1, _) in enumerate(cases, start=1):
            record = _v9_record(
                bytes(size), chip_code=chip_code, layout=layout, width=width, seq=i, flags=flags,
                rx_flags=7 if sig1 else 6, sig1=sig1, sig2=0, mcs=255, stbc_raw=255, stbc=0,
            )
            records.append(record)
            packet, _ = csi_io.parse_csi_record(record)
            writer.write(packet)
    for packet, record, (_, sig1, expected) in zip(csi_io.iter_v9_packets(path), records, cases, strict=True):
        assert packet.raw_record == record and packet.v9.sig1 == sig1
        assert csi_io.ht_smoothing_recommended(packet) is expected


@pytest.mark.parametrize("layout,count", [(1, 1), (2, 2), (3, 2), (4, 1)])
def test_v9_normalization_selects_an_estimate_without_losing_driver_bytes(layout, count):
    size = {1: 128, 2: 128, 3: 114, 4: 106}[layout]
    raw = bytes(range(size * count))
    record = _v9_record(raw, layout=layout, count=count, stbc=2)
    packet, end = csi_io.parse_csi_record(b"before" + record + b"after", 6)
    assert end == 6 + len(record)
    assert packet.raw_record == record and packet.raw_payload == raw
    assert packet.v9.stbc_name == "yes" and packet.v9.source_name == "direct_peer"
    assert packet.v9.sig1 == 0x12345678 and packet.v9.sig2 == 0xABCD
    assert packet.v9.band_name == "2g" and packet.raw_flags == 10
    assert packet.iq_raw.tobytes() == raw[:size]
    for index in range(count):
        estimate = raw[index * size:(index + 1) * size]
        assert csi_io.decode_v9(packet, index).tobytes() == estimate
        expected = {
            1: estimate,
            2: estimate[64:] + estimate[:64],
            3: bytes(8) + estimate + bytes(6),
            4: bytes(12) + estimate + bytes(10),
        }[layout]
        assert csi_io.normalize_v9(packet, index).tobytes() == expected
    with pytest.raises(ValueError, match="estimate"):
        csi_io.decode_v9(packet, count)
    assert packet.raw_record == record


@pytest.mark.parametrize("layout,count,phy,ltf,width,pairs,expected", [
    (6, 1, 2, 2, 2, 117, ("ht", "ht-ltf", "40")),
    (6, 2, 2, 2, 2, 117, ("ht", "ht-ltf", "40")),
    (7, 1, 4, 4, 1, 245, ("he-su", "he-ltf", "20")),
    (8, 1, 2, 2, 2, 128, ("ht", "ht-ltf", "40")),
    (8, 2, 2, 2, 2, 128, ("ht", "ht-ltf", "40")),
    (9, 1, 2, 2, 2, 128, ("ht", "ht-ltf", "40")),
    (9, 2, 2, 2, 2, 128, ("ht", "ht-ltf", "40")),
    (10, 1, 2, 2, 2, 121, ("ht", "ht-ltf", "40")),
])
def test_v9_ht40_and_he20_keep_full_estimates_outside_detector_grid(
    tmp_path, layout, count, phy, ltf, width, pairs, expected,
):
    size = 2 * pairs
    raw = bytes(i % 256 for i in range(size * count))
    if layout == 10:
        raw += b"\x91\x82"
    record = _v9_record(
        raw, layout=layout, count=count, phy=phy, ltf=ltf, width=width, channel=40, band=5, source=1,
    )
    prefix = RAW_CSI_HTTP_FRAME_STRUCT.pack(
        RAW_CSI_RESPONSE_MAGIC, 1, 9, 60, bytes(range(16)), 1, len(record), 0, 1, 0, 7,
    )
    receiver = DirectRawCSIReceiver("localhost", record_version=9, buffer_size=1, derive_complex=False)
    path = tmp_path / "capture.parquet"
    with csi_io.V9ParquetWriter(path) as writer:
        receiver.add_callback(writer.write)
        receiver.feed_raw(prefix + record[:-1])
        assert writer.count == 0
        receiver.feed_raw(record[-1:])
        assert writer.count == 1
    stored, = csi_io.iter_v9_packets(path)
    assert stored.raw_prefix == prefix
    assert (stored.phy_mode, stored.ltf_type, stored.channel_width) == expected
    assert stored.num_subcarriers == pairs and stored.v9.estimate_count == count
    assert stored.v9.estimate_bytes == size and stored.iq_raw.tobytes() == raw[:size]
    for index in range(count):
        decoded = csi_io.decode_v9(stored, index)
        assert decoded.dtype == np.int8
        assert decoded.tobytes() == raw[index * size:(index + 1) * size]
        with pytest.raises(ValueError):
            csi_io.normalize_v9(stored, index)
    assert stored.raw_record == record


@pytest.mark.parametrize("layout", [6, 8, 9, 10])
def test_v9_ht40_explicit_projection_uses_declared_order_and_selected_estimate(layout):
    tones = np.r_[-58:-1, 2:59]
    n = {6: 117, 8: 128, 9: 128, 10: 121}[layout]
    count = 1 if layout == 10 else 2
    data = np.zeros((count, n, 2), dtype=np.int8)
    indices = (tones + {6: 58, 9: 64}.get(layout, 0)) % n
    data[0, indices] = np.column_stack((tones, -2 * tones))
    if count == 2:
        data[1] = -data[0]
    payload = data.tobytes() + (b"\x91\x82" if layout == 10 else b"")
    record = _v9_record(payload, layout=layout, count=count, width=2, source=1, flags=10 if layout == 6 else 11)
    packet, _ = csi_io.parse_csi_record(record)
    for i in range(count):
        np.testing.assert_array_equal(csi_io.decode_v9(packet, i), data[i].ravel())
        grid = csi_io.project_v9_ht40_pairs(packet, i).reshape(64, 2)
        assert grid.dtype == np.int8
        assert not grid[[0, 1, 2, 3, 32, 61, 62, 63]].any()
        expected = np.array([[-57, 113], [-3, 5], [3, -5], [57, -113]])
        np.testing.assert_array_equal(grid[[4, 31, 33, 60]], expected * (-1 if i else 1))
        sums = csi_io.project_v9_ht40_sums(packet, i).reshape(64, 2)
        assert sums.dtype == np.int16
        assert not sums[[0, 1, 2, 3, 32, 61, 62, 63]].any()
        expected = np.array([[-113, 226], [-5, 10], [5, -10], [113, -226]])
        np.testing.assert_array_equal(sums[[4, 31, 33, 60]], expected * (-1 if i else 1))
    with pytest.raises(ValueError, match="estimate"):
        csi_io.project_v9_ht40_pairs(packet, count)
    with pytest.raises(ValueError, match="estimate"):
        csi_io.project_v9_ht40_sums(packet, count)
    assert packet.raw_record == record


@pytest.mark.parametrize("project,dtype", [
    (csi_io.project_v9_ht40_pairs, np.int8), (csi_io.project_v9_ht40_sums, np.int16),
])
def test_v9_ht40_projection_rejects_ht20_and_bad_first_word_only_on_first_compact_estimate(project, dtype):
    narrow, _ = csi_io.parse_csi_record(_v9_record(bytes(256), layout=1, count=2))
    with pytest.raises(ValueError, match="HT40"):
        project(narrow)
    packet, _ = csi_io.parse_csi_record(_v9_record(bytes(468), layout=6, count=2, width=2, flags=11))
    with pytest.raises(ValueError, match="first word"):
        project(packet)
    assert project(packet, 1).tobytes() == np.zeros(128, dtype=dtype).tobytes()


def _ht40_grid(lower, upper):
    estimate = np.zeros((1, 117, 2), dtype=np.int8)
    estimate[:, :57] = lower
    estimate[:, 60:] = upper
    return project_ht40_pairs(estimate.reshape(1, -1), layout="compact")[0]


@pytest.mark.parametrize("process,project", [
    (Ht40Realigner.process_v9, csi_io.project_v9_ht40_pairs),
    (Ht40Realigner.process_v9_sums, csi_io.project_v9_ht40_sums),
])
@pytest.mark.parametrize("chip_code,common_flags,interruption", [
    (1, True, "missing"), (2, True, "stbc"), (3, True, "peer"), (4, True, "invalid_mcs"),
    (5, False, "invalid_sig"), (6, False, "stbc"), (5, True, "stbc"), (6, True, "invalid_mcs"),
])
def test_ht40_v9_replay_corrects_verified_edges_and_resets_on_ineligible_packets(
    chip_code, common_flags, interruption, process, project,
):
    def packet(high, reason=None):
        stbc = reason == "stbc"
        lower, upper = ((0, 5), (0, 5)) if high else ((0, 1), (0, 13))
        flags = 10
        if common_flags and reason != "missing":
            flags |= RAW_CSI_FLAG_HT_SMOOTHING_VALID
            if high:
                flags |= RAW_CSI_FLAG_HT_SMOOTHING
        if chip_code <= 4:
            layout = 10 if stbc else 8
            n = 121 if stbc else 128
            iq = np.zeros((n + n % 2, 2), dtype=np.int8)
            iq[n - 58:n - 1], iq[2:59] = lower, upper
            count, rx_flags, sig1, estimate_len = 1, 8, 0, 0
        else:
            layout = 6
            iq = np.zeros((117, 2), dtype=np.int8)
            iq[:57], iq[60:] = lower, upper
            count, rx_flags = (2 if stbc else 1), 7
            estimate_len = count * iq.nbytes
            sig1 = 0x07005683 if high else 0x06005683
            if stbc:
                sig1 |= 1 << 28
            if reason == "invalid_sig":
                sig1 &= ~(1 << 26)
        record = _v9_record(
            iq.tobytes() * count, chip_code=chip_code, width=2, layout=layout, count=count,
            source=2 if reason == "peer" else 1, flags=flags, rx_flags=rx_flags, sig1=sig1, sig2=0,
            rx_estimate_len=estimate_len,
            stbc=2 if stbc else 1, stbc_raw=int(stbc), mcs=255 if reason == "invalid_mcs" else 3,
        )
        return csi_io.parse_csi_record(record)[0]

    guard = Ht40Realigner()
    high, low = packet(True), packet(False)
    assert csi_io.ht_smoothing_recommended(high) is True
    assert csi_io.ht_smoothing_recommended(low) is False
    original = low.raw_record
    for i in range(150):
        process(guard, high, i * 10_000)
    np.testing.assert_array_equal(process(guard, low, 1_500_000), project(high))
    assert low.raw_record == original
    interrupted = packet(False, interruption)
    if interruption == "stbc":
        assert csi_io.ht_smoothing_recommended(interrupted) is False
    unchanged = project(low)
    np.testing.assert_array_equal(process(guard, interrupted, 1_510_000), unchanged)
    np.testing.assert_array_equal(process(guard, low, 1_520_000), unchanged)


def test_ht40_realignment_tracks_changes_in_amplitude_and_preserves_phase_and_raw_bytes():
    guard = Ht40Realigner()
    steady = _ht40_grid((3, 4), (0, 5))
    for i in range(150):
        np.testing.assert_array_equal(guard.process(steady, i * 10_000, 0x07005683), steady)
    payload = np.zeros((117, 2), dtype=np.int8)
    payload[:57], payload[60:] = (0, -1), (5, 12)
    record = _v9_record(
        payload.tobytes(), layout=6, width=2, source=1,
        sig1=0x06005683, stbc=1, stbc_raw=0, mcs=3,
    )
    packet, _ = csi_io.parse_csi_record(record)
    first = csi_io.project_v9_ht40_pairs(packet)
    corrected = guard.process(first, 1_500_000, packet.v9.sig1)
    np.testing.assert_array_equal(corrected, _ht40_grid((0, -5), (2, 5)))
    np.testing.assert_array_equal(first, _ht40_grid((0, -1), (5, 12)))
    assert packet.raw_record == record
    # Keep the initial offsets (+4 and -8), even if the MCS changes.
    following = _ht40_grid((6, 8), (0, -4))
    np.testing.assert_array_equal(
        guard.process(following, 1_510_000, 0x06005682), _ht40_grid((8, 11), (0, 0))
    )
    np.testing.assert_array_equal(guard.process(steady, 1_520_000, 0x07005683), steady)
    np.testing.assert_array_equal(guard.process(first, 1_530_000, 0x06005683), first)


def test_ht40_verified_smoothing_flag_matches_ht_sig_and_resets_on_unknown():
    flags = Ht40Realigner()
    words = Ht40Realigner()
    steady = _ht40_grid((0, 5), (0, 5))
    changed = _ht40_grid((0, 1), (0, 13))
    for i in range(150):
        flags.process_smoothing(steady, i * 10_000, True)
        words.process(steady, i * 10_000, 0x07005683)
    for i, (flag, sig1, expected) in enumerate([
        (False, 0x06005683, steady),
        (None, None, changed),
        (False, 0x06005683, changed),
    ], start=150):
        result = flags.process_smoothing(changed, i * 10_000, flag)
        np.testing.assert_array_equal(result, words.process(changed, i * 10_000, sig1))
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("reason", [
    "short", "stale", "gap", "reset", "unknown", "ht20", "stbc", "zero", "no_jump", "motion",
])
def test_ht40_realignment_requires_a_valid_transition_and_recent_quiet_history(reason):
    guard = Ht40Realigner()
    steady = _ht40_grid((3, 4), (0, 5))
    changed = _ht40_grid((0, -1), (5, 12))
    period = 15_000 if reason == "stale" else 10_000
    for i in range(1 if reason == "short" else 0, 150):
        # Activity outside the ten-packet anchor must still inhibit correction.
        sample = changed if reason == "motion" and 30 <= i < 55 else steady
        guard.process(sample, i * period, 0x07005683)
    if reason == "reset":
        guard.reset()
    timestamp = 150 * period + (41_000 if reason == "gap" else 0)
    sig1 = {"unknown": None, "ht20": 0x06005603, "stbc": 0x16005683}.get(reason, 0x06005683)
    # Uniform gain alone leaves the normalized shape intact.
    first = 2 * steady if reason == "no_jump" else changed
    if reason == "zero":
        first = np.zeros_like(steady)
    np.testing.assert_array_equal(guard.process(first, timestamp, sig1), first)
    np.testing.assert_array_equal(guard.process(changed, timestamp + period, 0x06005683), changed)


@pytest.mark.parametrize("first_low_us", [1_500_000, 2**32 - 200_000, 2**32 + 100_000])
def test_ht40_realignment_expires_after_one_second_without_retriggering(first_low_us):
    guard = Ht40Realigner()
    steady = _ht40_grid((0, 5), (0, 5))
    changed = _ht40_grid((0, 1), (0, 13))
    for i in range(-150, 0):
        guard.process(steady, (first_low_us + i * 10_000) % 2**32, 0x07005683)
    for i in range(102):
        result = guard.process(changed, (first_low_us + i * 10_000) % 2**32, 0x06005683)
        np.testing.assert_array_equal(result, steady if i < 100 else changed)


@pytest.mark.parametrize("dtype,scale", [(np.int8, 1), (np.int16, 2)])
def test_ht40_realignment_reconstructs_nulls_and_saturates_signed_components(dtype, scale):
    def grid(lower, upper):
        return _ht40_grid(lower, upper).astype(dtype) * scale

    guard = Ht40Realigner()
    steady = grid((0, 100), (0, 100))
    for i in range(150):
        guard.process(steady, i * 10_000, 0x07005683)
    first = grid((0, 0), (0, 30))
    np.testing.assert_array_equal(guard.process(first, 1_500_000, 0x06005683), steady)
    following = grid((-50, 0), (0, 60))
    result = guard.process(following, 1_510_000, 0x06005683)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, grid((-128, 0), (0, 127)))


def test_ht40_realignment_keeps_odd_sums_and_rounds_in_sum_units():
    guard = Ht40Realigner()
    steady = _ht40_grid((0, 11), (0, 11)).astype(np.int16)
    for i in range(150):
        guard.process_smoothing(steady, i * 10_000, True)
    first = _ht40_grid((0, -3), (5, 12)).astype(np.int16)
    result = guard.process_smoothing(first, 1_500_000, False)
    assert result.dtype == np.int16
    np.testing.assert_array_equal(result, _ht40_grid((0, -11), (4, 10)))
    np.testing.assert_array_equal(first, _ht40_grid((0, -3), (5, 12)))
    np.testing.assert_array_equal(guard.process(first, 1_510_000, None), first)
    np.testing.assert_array_equal(guard.process_smoothing(first, 1_520_000, False), first)


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("start_exact", [False, True])
def test_ht40_realignment_drops_history_and_offsets_when_precision_changes(active, start_exact):
    guard = Ht40Realigner()
    steady = _ht40_grid((0, 5), (0, 5))
    changed = _ht40_grid((0, 1), (0, 13))
    new = changed.astype(np.int16) * 2 if not start_exact else changed
    if start_exact:
        steady, changed = steady.astype(np.int16) * 2, changed.astype(np.int16) * 2
    for i in range(150):
        guard.process_smoothing(steady, i * 10_000, True)
    if active:
        np.testing.assert_array_equal(guard.process_smoothing(changed, 1_500_000, False), steady)
    np.testing.assert_array_equal(guard.process_smoothing(new, 1_510_000, False), new)
    np.testing.assert_array_equal(guard.process_smoothing(changed, 1_520_000, False), changed)


@pytest.mark.parametrize("invalid", [-257, 255])
def test_ht40_realigner_rejects_impossible_pair_sums(invalid):
    iq = np.zeros(128, dtype=np.int16)
    iq[8] = invalid
    with pytest.raises(ValueError, match="sums"):
        Ht40Realigner().process_smoothing(iq, 0, True)


@pytest.mark.parametrize("layout,size,changes", [
    (1, 256, {"count": 2}),  # Two HT20 estimates cannot be tagged as HT40.
    (8, 256, {"width": 1}),
    (8, 256, {"phy": 3}),
    (9, 256, {"ltf": 1}),
    (9, 512, {"count": 2, "estimate2_offset": 234}),
    (9, 514, {"count": 2}),
    (10, 242, {}),
    (10, 244, {"estimate_bytes": 244}),
    (10, 486, {"count": 2}),
])
def test_v9_rejects_inconsistent_ht40_metadata(layout, size, changes):
    record = _v9_record(bytes(size), layout=layout, **{"width": 2, **changes})
    assert csi_io.parse_csi_record(record) == (None, 0)


@pytest.mark.parametrize("layout,phy,ltf,width,count", [
    (6, 3, 2, 2, 1), (6, 2, 3, 2, 1), (6, 2, 2, 1, 1),
    (7, 5, 4, 1, 1), (7, 4, 2, 1, 1), (7, 4, 4, 2, 1), (7, 4, 4, 1, 2),
])
def test_v9_rejects_mismatched_ht40_and_he20_headers(layout, phy, ltf, width, count):
    raw = bytes((234 if layout == 6 else 490) * count)
    record = _v9_record(
        raw, layout=layout, phy=phy, ltf=ltf, width=width, count=count, channel=40, band=5, source=1,
    )
    assert csi_io.parse_csi_record(record) == (None, 0)


def test_v9_first_word_invalid_only_masks_first_estimate_in_offline_view():
    raw = bytes(range(256))
    packet, _ = csi_io.parse_csi_record(_v9_record(raw, layout=2, count=2, flags=11))
    assert packet.raw_payload == raw
    assert csi_io.normalize_v9(packet).tobytes()[64:68] == bytes(4)
    assert csi_io.normalize_v9(packet, 1).tobytes()[64:68] == raw[128:132]


@pytest.mark.parametrize("extra", [b"", b"\0\0", b"tail"])
def test_v9_low12_sign_extension_keeps_full_driver_words_and_tail(extra):
    words = np.array([0x0800, 0xFFFF, 0xF000, 0x07FF] * 13, dtype="<u2")
    raw = words.tobytes() + extra
    packet, _ = csi_io.parse_csi_record(_v9_record(raw, layout=5))
    assert packet.iq_raw.dtype == np.int16
    np.testing.assert_array_equal(packet.iq_raw, [-2048, -1, 0, 2047] * 13)
    assert packet.raw_payload == raw
    with pytest.raises(ValueError, match="8-bit"):
        csi_io.normalize_v9(packet)


@pytest.mark.parametrize("channel,band,phy,name", [(6, 2, 2, "ht"), (36, 5, 3, "vht")])
def test_v9_forced_lltf_retains_received_frame_phy(channel, band, phy, name):
    record = _v9_record(bytes(106), layout=5, channel=channel, band=band, phy=phy)
    packet, _ = csi_io.parse_csi_record(record)
    assert packet.phy_mode == name and packet.ltf_type == "lltf"
    assert packet.channel_width == "20" and packet.v9.band_name == f"{band}g"


@pytest.mark.parametrize("length", [103, 105, 107, 110])
def test_v9_rejects_unsupported_low12_lengths(length):
    assert csi_io.parse_csi_record(_v9_record(bytes(length), layout=5)) == (None, 0)


def test_v9_rejects_truncation_and_multiple_lltf_estimates():
    assert csi_io.parse_csi_record(_v9_record(bytes(106))[:-1]) == (None, 0)
    assert csi_io.parse_csi_record(_v9_record(bytes(212), layout=4, count=2)) == (None, 0)


@pytest.mark.parametrize("invalid", [
    {"band": 5}, {"reserved": 1}, {"precision": 12}, {"packing": 2},
    {"estimate_count": 0}, {"estimate_count": 2}, {"estimate2_offset": 1},
    {"estimate_bytes": 64}, {"stbc": 3}, {"source": 5}, {"rx_flags": 16},
])
def test_v9_rejects_inconsistent_driver_metadata(invalid):
    record = _v9_record(bytes(106), **invalid)
    assert csi_io.parse_csi_record(record) == (None, 0)


@pytest.mark.parametrize("usb", [False, True])
@pytest.mark.parametrize("record", [
    _v9_record(bytes(range(104)) + b"\0\0", layout=5, seq=4),
    _v9_record(bytes(range(256)) + bytes(reversed(range(256))), layout=9, count=2, width=2, seq=4),
    _v9_record(bytes(range(244)), layout=10, width=2, seq=4),
], ids=["lltf12", "ht40_full_double", "ht40_padded"])
def test_v9_direct_negotiation_frame_version_and_parquet_round_trip(tmp_path, usb, record):
    session = bytes(range(16))
    control = Mock()
    control.request.side_effect = [
        {"features": {"csi": True}, "csi": {
            "transport": "http", "protocol_version": 1, "record_version": 8,
            "record_versions": [8, 9], "usb_serial_jtag": True, "frame_prefix_bytes": 60,
        }},
        {"device_id": "0000112233445566", "frontend": "native", "firmware": "test"},
        {"raw_csi": {}},
    ]
    raw = Mock(sock=None)
    response = raw.getresponse.return_value
    response.status = 200
    response.getheader.return_value = csi_io.USB_CSI_MEDIA_TYPE
    response.read.return_value = session
    receiver = DirectRawCSIReceiver(
        "localhost", record_version=9, usb_port="test" if usb else None,
        control_client_factory=Mock(return_value=control),
        raw_connection_factory=Mock(return_value=raw),
    )
    if usb:
        receiver._usb_input = Mock(path="test")
        receiver._ensure_raw_reader = Mock()
    path = tmp_path / "capture.parquet"
    frame = RAW_CSI_HTTP_FRAME_STRUCT.pack(
        RAW_CSI_RESPONSE_MAGIC, 1, 9, 60, session, 4, len(record), 0, 1, 3, 7,
    ) + record
    try:
        receiver.start()
        headers = raw.request.call_args.kwargs["headers"]
        assert headers["X-ESPectre-CSI-Version"] == "9"
        assert headers["Accept"] == (csi_io.USB_CSI_MEDIA_TYPE if usb else "application/octet-stream")
        with csi_io.V9ParquetWriter(path) as writer:
            receiver.add_callback(writer.write)
            receiver.feed_raw(frame[:97])
            assert writer.count == 0
            receiver.feed_raw(frame[97:])
            assert writer.count == 1
            wrong_version = frame[:5] + b"\x08" + frame[6:]
            with pytest.raises(RuntimeError, match="incompatible"):
                receiver.feed_raw(wrong_version)
    finally:
        receiver.stop()
    packet, = csi_io.iter_v9_packets(path)
    assert packet.transport == ("usb" if usb else "http")
    assert packet.raw_prefix + packet.raw_record == frame
    assert packet.host_monotonic_ns > 0
    assert packet.device_ticks_us == 400000 and packet.wifi_rx_ts_us == 75000
    assert (packet.raw_stream_sequence, packet.raw_drop_total, packet.raw_send_backpressure_total) == (4, 3, 7)


def test_v9_opt_in_fails_on_v8_only_peer_before_binding():
    control = Mock()
    control.request.return_value = {"features": {"csi": True}, "csi": {
        "transport": "http", "protocol_version": 1, "record_version": 8, "frame_prefix_bytes": 60,
    }}
    raw = Mock()
    receiver = DirectRawCSIReceiver("localhost", record_version=9,
                                    control_client_factory=Mock(return_value=control), raw_connection_factory=raw)
    with pytest.raises(RuntimeError, match="V9"):
        receiver.start()
    raw.assert_not_called()
    control.close.assert_called_once()


def test_v9_rejects_v8_record_even_if_frame_prefix_says_v9():
    record = _v9_record(bytes(106))
    legacy = record[:2] + b"\x08" + record[3:]
    prefix = RAW_CSI_HTTP_FRAME_STRUCT.pack(
        RAW_CSI_RESPONSE_MAGIC, 1, 9, 60, bytes(range(16)), 1, len(legacy), 0, 1, 0, 7,
    )
    receiver = DirectRawCSIReceiver("localhost", record_version=9, buffer_size=1)
    with pytest.raises(RuntimeError, match="invalid V9 record"):
        receiver.feed_raw(prefix + legacy)
    assert not receiver.buffer


def test_v9_cannot_be_written_to_legacy_int8_matrix():
    packet, _ = csi_io.parse_csi_record(_v9_record(bytes(106), layout=5))
    collector = CSICollector(label="motion", bind_host="127.0.0.1")
    with pytest.raises(ValueError, match="V9ParquetWriter"):
        collector._save_sample([packet], packet.device_id, {})


def test_v9_parquet_preserves_mixed_lengths_and_both_estimates(tmp_path):
    path = tmp_path / "mixed.parquet"
    records = [
        _v9_record(bytes(range(228)), layout=3, count=2),
        _v9_record(bytes(range(106)), layout=4),
        _v9_record(bytes(range(106)), layout=5),
        _v9_record(bytes(104), layout=5),
        _v9_record(bytes(range(234)), layout=6, width=2),
        _v9_record(bytes(range(256)), layout=8, width=2),
        _v9_record(bytes(range(256)) * 2, layout=9, width=2, count=2),
        _v9_record(bytes(range(244)), layout=10, width=2),
    ]
    with csi_io.V9ParquetWriter(path, batch_size=3) as writer:
        for i, record in enumerate(records):
            packet, _ = csi_io.parse_csi_record(record, timestamp=float(i))
            writer.write(packet)
        assert writer.count == len(records)
    writer.close()
    packets = list(csi_io.iter_v9_packets(path))
    assert [packet.raw_record for packet in packets] == records
    assert [packet.timestamp for packet in packets] == list(range(len(records)))
    assert csi_io.decode_v9(packets[0], 1).tobytes() == bytes(range(114, 228))
    with pytest.raises(FileExistsError):
        csi_io.V9ParquetWriter(path)
    with pytest.raises(ValueError, match="V9"):
        with csi_io.V9ParquetWriter(tmp_path / "reject.parquet") as writer:
            writer.write(csi_io.parse_csi_record(build_packet())[0])


@pytest.mark.parametrize("host_clock", [True, False])
def test_v9_public_export_preserves_mixed_profiles_and_rebases_clocks(tmp_path, host_clock):
    source = tmp_path / "private.parquet"
    destination = tmp_path / "public.parquet"
    # Equal lengths can encode different profiles. Keep both estimates and alignment tails.
    ramp = bytes(range(256))
    samples = [
        (ramp, dict(layout=1, count=2, stbc=2, stbc_raw=1)),
        (ramp[:128], dict(layout=2, stbc=1, stbc_raw=0)),
        (ramp[:114], dict(layout=3, phy=3, ltf=3)),
        (ramp[:106], dict(layout=4, source=3)),
        (ramp[:104] + b"\xfe\xff", dict(layout=5, phy=3)),
        (ramp[:234], dict(layout=6, width=2)),
        (ramp + ramp[:234], dict(layout=7, phy=4, ltf=4)),
        (ramp, dict(layout=8, width=2)),
        (ramp + ramp[::-1], dict(layout=9, count=2, width=2, stbc=2, stbc_raw=1)),
        (ramp[:242] + b"\xab\xcd", dict(layout=10, width=2, stbc=2, stbc_raw=1)),
    ]
    flags = csi_io.RAW_CSI_FLAG_FRESH | RAW_CSI_FLAG_WIFI_RX_TS_VALID | RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID
    with csi_io.V9ParquetWriter(source, batch_size=3) as writer:
        for i, (payload, profile) in enumerate(samples):
            seq = i + 1
            record = _v9_record(
                payload, seq=seq, fresh_count=seq, flags=flags,
                wifi_rx_ts_us=(0xFFFFFF00 + i * 99_997) & 0xFFFFFFFF,
                wifi_rx_start_ts_ns=8_000_000_000 + i * 99_997_000,
                **profile,
            )
            packet, _ = csi_io.parse_csi_record(record, timestamp=1_700_000_000 + i / 2)
            packet.raw_prefix = RAW_CSI_HTTP_FRAME_STRUCT.pack(
                RAW_CSI_RESPONSE_MAGIC, 1, 9, 60, bytes(range(16)), seq, len(record), 0, seq, 0, 7,
            )
            packet.raw_stream_sequence = seq
            packet.raw_drop_total = 0
            packet.raw_send_backpressure_total = 7
            packet.transport = "usb"
            packet.frontend = "private-lab"
            packet.firmware_version = "private-build"
            if host_clock:
                packet.host_monotonic_ns = 12_000_000_000 + i * 101_003_017
            writer.write(packet)

    index = export_capture(source, destination, "session-01")
    assert index["packet_count"] == len(samples)
    assert index["sha256"] == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert index["payload_sha256"] == hashlib.sha256(b"".join(payload for payload, _ in samples)).hexdigest()
    assert index["layouts"] == list(range(1, 11))
    assert index["precisions"] == [8, 12]
    assert index["phy_modes"] == ["he-su", "ht", "legacy", "vht"]
    assert index["ltf_types"] == ["he-ltf", "ht-ltf", "lltf", "vht-ltf"]
    assert index["channel_widths"] == ["20", "40"]
    assert index["estimate_counts"] == [1, 2]
    assert index["stbc_states"] == ["no", "unknown", "yes"]

    annotation = dict(first_sequence=1, last_sequence=len(samples), start_us=0, end_us=1_000_000)
    row = dict(index, path=destination, annotations=[annotation], exclusions=[], first_sample_us=0)
    assert verify_recording(row) == len(samples)
    with pytest.raises(ValueError, match="annotation"):
        verify_recording(dict(row, annotations=[dict(annotation, end_us=900_000)]))
    with pytest.raises(ValueError, match="absent estimate"):
        verify_recording(dict(row, exclusions=[dict(first_sequence=2, last_sequence=2, estimate_index=1)]))
    with pytest.raises(ValueError, match="packet evidence"):
        verify_recording(dict(row, payload_sha256="0" * 64))
    with pytest.raises(ValueError, match="Out-of-order"):
        export_capture([source, source], tmp_path / "duplicate.parquet", "session-01")
    assert not (tmp_path / "duplicate.parquet").exists()

    original = csi_io.iter_v9_packets(source)
    published = csi_io.iter_v9_packets(destination)
    rows = csi_io.iter_v9_rows(destination)
    for i, (before, after, row) in enumerate(zip(original, published, rows, strict=True)):
        assert after.raw_payload == before.raw_payload == samples[i][0]
        assert after.v9 == before.v9
        assert after.raw_stream_sequence == i + 1
        assert RAW_CSI_HTTP_FRAME_STRUCT.unpack(after.raw_prefix)[4] == b"session-01".ljust(16, b"\0")
        assert after.device_id is None and after.firmware_version is None
        assert after.frontend == "diagnostic" and after.transport == "usb"
        assert after.device_ticks_us == row["device_ticks_us"] == 1 + i * 100_000
        first_rx = (0xFFFFFF00 - 1) % CHANNEL_SHAPE_BIN_US + 1
        assert after.wifi_rx_ts_us == row["wifi_rx_ts_us"] == first_rx + i * 99_997
        unwrapped_rx = 0xFFFFFF00 + i * 99_997
        assert (unwrapped_rx - after.wifi_rx_ts_us) % CHANNEL_SHAPE_BIN_US == 0
        assert after.wifi_rx_start_ts_ns == row["wifi_rx_start_ts_ns"] == 1 + i * 99_997_000
        elapsed_us = i * (101_003 if host_clock else 500_000)
        assert after.host_monotonic_ns == elapsed_us * 1000
        assert after.timestamp == elapsed_us / 1_000_000

    with pytest.raises(FileExistsError):
        export_capture(source, destination, "session-02")
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == index["sha256"]


def test_v9_export_joins_unframed_chunks_without_mixing_receipt_clocks(tmp_path):
    chunks = [tmp_path / f"part-{seq}.parquet" for seq in range(3)]
    for seq, path in enumerate(chunks, 1):
        packet, _ = csi_io.parse_csi_record(_v9_record(bytes(106), seq=seq), timestamp=1_700_000_000 + seq)
        packet.host_monotonic_ns = seq * 100_000_000 if seq < 3 else None
        with csi_io.V9ParquetWriter(path) as writer:
            writer.write(packet)
    capture = tmp_path / "joined.parquet"
    with pytest.raises(ValueError, match="receipt clocks"):
        export_capture(chunks, capture, "session-01")
    assert not capture.exists()
    index = export_capture(chunks[:2], capture, "session-01")
    assert index["duration_us"] == 100_000
    event = dict(first_sequence=1, last_sequence=2, start_us=0, end_us=100_001)
    assert verify_recording(dict(index, path=capture, annotations=[event], exclusions=[], first_sample_us=0)) == 2


def test_direct_raw_receiver_negotiates_v8_and_feeds_shared_packet_parser():
    session_id = bytes.fromhex("00112233445566778899aabbccddeeff")

    class FakeControl:
        def __init__(self, endpoint, **_kwargs):
            self.endpoint = endpoint
            self.requests = []
            self.closed = False

        def request(self, verb, resource, data=None, **_kwargs):
            self.requests.append((verb, resource, data))
            if resource == "capabilities":
                return {
                    "features": {"csi": True},
                    "csi": {
                        "transport": "http",
                        "protocol_version": RAW_CSI_PROTOCOL_VERSION,
                        "record_version": 8,
                        "frame_prefix_bytes": 60,
                    },
                }
            if resource == "device":
                return {
                    "device_id": "112233445566",
                    "frontend": "native",
                    "firmware": "test",
                    "chip": "esp32c3",
                }
            if resource == "diagnostics":
                return {
                    "raw_csi": {
                        "fresh_record_total": 1,
                        "raw_drop_total": 2,
                        "send_backpressure_total": 3,
                        "stream_sequence": 3,
                    }
                }
            raise AssertionError((verb, resource, data))

        def close(self):
            self.closed = True

    class FakeRawResponse:
        status = 200

        def __init__(self, payload):
            self.chunks = [payload[:17], payload[17:93], payload[93:]]
            self.closed = False

        def read1(self, _size):
            return self.chunks.pop(0)

        def close(self):
            self.closed = True

    class FakeRawConnection:
        def __init__(self):
            self.closed = False
            self.request_args = None
            self.socket_timeouts = []
            self.socket_options = []
            self.sock = self
            record = build_packet(
                version=RAW_CSI_RECORD_VERSION_V8,
                flags=1 << 3,
                transport_backpressure_total=2,
                fresh_record_total=1,
                request_accepted_total=1,
            )
            prefix = RAW_CSI_HTTP_FRAME_STRUCT.pack(
                RAW_CSI_RESPONSE_MAGIC,
                RAW_CSI_PROTOCOL_VERSION,
                8,
                RAW_CSI_HTTP_FRAME_STRUCT.size,
                session_id,
                1,
                len(record),
                0,
                1,
                0,
                2,
            )
            self.response = FakeRawResponse(prefix + record)

        def settimeout(self, timeout):
            self.socket_timeouts.append(timeout)

        def setsockopt(self, level, option, value):
            self.socket_options.append((level, option, value))

        def request(self, method, path, headers):
            self.request_args = (method, path, headers)

        def getresponse(self):
            return self.response

        def close(self):
            self.closed = True

    control = None
    raw = FakeRawConnection()

    def control_factory(*args, **kwargs):
        nonlocal control
        control = FakeControl(*args, **kwargs)
        return control

    receiver = DirectRawCSIReceiver(
        "192.168.1.23:62587",
        control_client_factory=control_factory,
        raw_connection_factory=lambda *_args, **_kwargs: raw,
        derive_complex=False,
    )
    observed = []
    receiver.add_callback(observed.append)

    receiver._open()
    receiver._raw_buffer.extend(receiver._read_raw_chunk())
    receiver._consume_raw_frames()
    assert observed == []
    receiver._raw_buffer.extend(receiver._read_raw_chunk())
    receiver._consume_raw_frames()
    receiver._raw_buffer.extend(receiver._read_raw_chunk())
    receiver._consume_raw_frames()
    detached_packet = copy.copy(observed[0])
    receiver.stop()
    receiver.apply_final_raw_diagnostics(detached_packet)

    assert len(observed) == 1
    assert observed[0].record_version == RAW_CSI_RECORD_VERSION_V8
    assert observed[0].transport == "http"
    assert observed[0].source_ip == "192.168.1.23"
    assert observed[0].raw_stream_sequence == 1
    assert observed[0].raw_final_stream_sequence == 3
    assert observed[0].fresh_record_total == 1
    assert observed[0].raw_drop_total == 2
    assert observed[0].raw_send_backpressure_total == 3
    assert detached_packet.raw_final_stream_sequence == 3
    assert detached_packet.fresh_record_total == 1
    assert detached_packet.raw_drop_total == 2
    assert detached_packet.raw_send_backpressure_total == 3
    assert raw.request_args[0:2] == ("GET", "/espectre/v1/csi")
    assert "Authorization" not in raw.request_args[2]
    assert raw.socket_timeouts == [None]
    assert raw.socket_options == [(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)]
    assert [(request[0], request[1]) for request in control.requests] == [
        ("get", "capabilities"),
        ("get", "device"),
        ("get", "diagnostics"),
    ]


def test_direct_raw_receiver_run_timeout_does_not_wait_for_idle_stream():
    class IdleRawResponse:
        def __init__(self):
            self.closed = threading.Event()

        def read1(self, _size):
            self.closed.wait(timeout=2.0)
            return b""

        def close(self):
            self.closed.set()

    class IdleRawConnection:
        def __init__(self, response):
            self.sock = self
            self._response = response

        def shutdown(self, _mode):
            self._response.closed.set()

        def close(self):
            pass

    response = IdleRawResponse()
    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    receiver._raw_response = response
    receiver._raw_connection = IdleRawConnection(response)
    receiver.running = True
    receiver._open = lambda: None

    started_at = time.monotonic()
    receiver.run(timeout=0.05)
    elapsed = time.monotonic() - started_at
    receiver.stop()

    assert elapsed < 0.5
    assert response.closed.is_set()


@pytest.mark.parametrize("raw_state", [False, True, None, OSError("offline")])
def test_direct_raw_receiver_checks_device_session_after_idle_across_runs(monkeypatch, raw_state):
    clock = [0.0]
    requests = []

    class IdleQueue:
        def get(self, timeout):
            clock[0] += timeout
            raise queue.Empty

    class Control:
        def request(self, method, resource, data, **kwargs):
            requests.append((method, resource, data, kwargs))
            if isinstance(raw_state, Exception):
                raise raw_state
            if raw_state is None:
                return {}
            return {"raw_csi": {"active": raw_state, "send_backpressure_total": 1, "raw_drop_total": 543}}

    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    receiver._control = Control()
    receiver._raw_read_queue = IdleQueue()
    receiver._open = lambda: None
    receiver._ensure_raw_reader = lambda: None
    receiver.running = True
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    # The CLI repeatedly runs one-second slices; idle time must survive them.
    for _ in range(7):
        receiver.run(timeout=1.0)
    assert requests == []
    if raw_state is False:
        with pytest.raises(
            RuntimeError,
            match=r"session ended on the device while the stream remained open "
            r"\(send backpressure: 1, dropped records: 543\)",
        ):
            receiver.run(timeout=2.0)
    else:
        receiver.run(timeout=2.0)
        assert receiver.running
    assert len(requests) == 1
    assert requests[0][:3] == ("get", "diagnostics", {"fields": ["raw_csi"]})


@pytest.mark.parametrize("raw_state", [False, True, None, OSError("offline")])
def test_direct_raw_receiver_reports_ended_session_when_stream_closes(raw_state):
    requests = []

    class ClosedQueue:
        def get(self, timeout):
            del timeout
            return None, RuntimeError("Direct raw HTTP stream ended unexpectedly")

    class Control:
        def request(self, method, resource, data, **kwargs):
            requests.append((method, resource, data, kwargs))
            if isinstance(raw_state, Exception):
                raise raw_state
            if raw_state is None:
                return {}
            return {"raw_csi": {"active": raw_state, "send_backpressure_total": 1, "raw_drop_total": 543}}

    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    receiver._control = Control()
    receiver._raw_read_queue = ClosedQueue()
    receiver._raw_idle_check_at = time.monotonic() + 60.0
    receiver._open = lambda: None
    receiver._ensure_raw_reader = lambda: None
    receiver.running = True

    if raw_state is False:
        with pytest.raises(
            RuntimeError,
            match=r"session ended on the device "
            r"\(send backpressure: 1, dropped records: 543\)",
        ) as caught:
            receiver.run(timeout=1.0)
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert "ended unexpectedly" in str(caught.value.__cause__)
    else:
        with pytest.raises(RuntimeError, match="ended unexpectedly"):
            receiver.run(timeout=1.0)
    assert len(requests) == 1
    assert requests[0][:3] == ("get", "diagnostics", {"fields": ["raw_csi"]})


def test_direct_raw_receiver_stop_unblocks_reader_before_closing_response():
    peer, client = socket.socketpair()
    try:
        client.setblocking(True)

        class BlockingResponse:
            def __init__(self):
                self._lock = threading.Lock()
                self.closed = False
                self.read_entered = threading.Event()

            def read1(self, _size):
                with self._lock:
                    self.read_entered.set()
                    try:
                        return client.recv(4096)
                    except OSError:
                        return b""

            def close(self):
                if not self._lock.acquire(timeout=0.3):
                    raise TimeoutError("response close blocked on the raw reader")
                try:
                    self.closed = True
                finally:
                    self._lock.release()

        class BlockingConnection:
            def __init__(self):
                self.sock = client
                self.closed = False

            def close(self):
                self.closed = True

        response = BlockingResponse()
        connection = BlockingConnection()
        receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
        receiver._raw_response = response
        receiver._raw_connection = connection
        receiver.running = True
        receiver._open = lambda: None
        receiver._ensure_raw_reader()
        assert response.read_entered.wait(1.0)

        started_at = time.monotonic()
        receiver.stop()
        elapsed = time.monotonic() - started_at

        assert elapsed < 1.0
        assert response.closed is True
        assert connection.closed is True
        assert not receiver._raw_reader_is_busy(receiver._raw_reader_thread)
    finally:
        peer.close()
        client.close()


def test_direct_raw_receiver_stop_reads_final_diagnostics_before_closing_stream():
    events = []

    class Control:
        def request(self, verb, resource, *_args, **_kwargs):
            events.append((verb, resource))
            return {"raw_csi": {"raw_drop_total": 0, "fresh_record_total": 7}}

        def close(self):
            events.append("control_close")

    class Connection:
        def __init__(self):
            self.sock = self

        def shutdown(self, _mode):
            events.append("stream_shutdown")

        def close(self):
            events.append("stream_close")

    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    receiver._control = Control()
    receiver._raw_connection = Connection()
    receiver.running = True

    receiver.stop()

    # A closed stream makes the device count its queued records as drops.
    assert events == [("get", "diagnostics"), "stream_shutdown", "stream_close", "control_close"]
    assert receiver.raw_final_fresh_record_total == 7


def test_direct_raw_receiver_rejects_capability_mismatch_without_transport_fallback():
    class IncompatibleControl:
        def __init__(self, *_args, **_kwargs):
            self.closed = False

        def request(self, verb, resource, *_args, **_kwargs):
            assert (verb, resource) == ("get", "capabilities")
            return {"features": {"csi": False}}

        def close(self):
            self.closed = True

    receiver = DirectRawCSIReceiver(
        "192.168.1.24",
        control_client_factory=IncompatibleControl,
    )

    with pytest.raises(RuntimeError, match="does not advertise"):
        receiver._open()
    assert receiver._control is None


def test_direct_raw_receiver_rechecks_discovered_identity_before_binding():
    controls = []

    def control_factory(*_args, **_kwargs):
        control = Mock()
        control.request.side_effect = [
            {"features": {"csi": True},
             "csi": {"transport": "http", "protocol_version": RAW_CSI_PROTOCOL_VERSION,
                     "record_version": RAW_CSI_RECORD_VERSION_V8, "frame_prefix_bytes": RAW_CSI_HTTP_FRAME_STRUCT.size}},
            {"device_id": "0000000000000002"},
        ]
        controls.append(control)
        return control

    raw_connection = Mock()
    receiver = DirectRawCSIReceiver(
        "192.168.1.24", expected_device_id="0000000000000001",
        control_client_factory=control_factory, raw_connection_factory=raw_connection,
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="device_id"):
            receiver.start()
    assert len(controls) == 2
    for control in controls:
        control.close.assert_called_once()
    raw_connection.assert_not_called()


def test_collect_sender_delivers_the_marker_and_stops():
    from tools.lib.collect_traffic import CollectTrafficGenerator

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(4)
        generator = CollectTrafficGenerator(
            ["127.0.0.1"], port=listener.getsockname()[1], rate_pps=100, source_ip="127.0.0.1",
        )
        try:
            generator.start()
            payload, peer = listener.recvfrom(64)
            assert payload == espectre_traffic_generator.ExternalTrafficGenerator.PAYLOAD
            assert peer[0] == "127.0.0.1"
        finally:
            generator.stop()
        assert generator.sent_packets >= 1
        assert generator.send_errors == 0


@pytest.mark.parametrize(("status_error", "target_matches", "serial_matches", "reset_error", "resets"), [
    (None, True, True, None, 0),
    (errno.EACCES, True, True, None, 0),
    (errno.EPIPE, False, True, None, 0),
    (errno.EPIPE, True, False, None, 0),
    (errno.EPIPE, True, True, None, 1),
    (errno.EPIPE, True, True, errno.ENOENT, 1),
    (errno.EPIPE, True, True, errno.EACCES, 1),
])
def test_usb_recovery_only_resets_the_selected_stalled_receiver(
    monkeypatch, status_error, target_matches, serial_matches, reset_error, resets,
):
    from serial.tools import list_ports
    from src.python.micro_espectre.protocol import _derive_device_id_from_mac
    from tools.lib.usb_csi_input import _recover_macos_port

    mac = "02:00:00:00:00:01"
    target = _derive_device_id_from_mac(bytes.fromhex(mac.replace(":", ""))) if target_matches else "other"
    port = SimpleNamespace(device="/dev/cu.usbmodem1", vid=0x303A, pid=0x1001,
                           serial_number=mac, location="1-3.2")
    monkeypatch.setattr(list_ports, "comports", lambda: [port])
    device = SimpleNamespace(bus=1, port_numbers=(3, 2), iSerialNumber=3, reset=Mock())
    if reset_error:
        device.reset.side_effect = OSError(reset_error, "USB reset failed")
    neighbor = SimpleNamespace(bus=2, port_numbers=(3, 2))

    def find(idVendor, idProduct, custom_match):
        assert (idVendor, idProduct) == (port.vid, port.pid)
        assert not custom_match(neighbor)
        assert custom_match(device)
        return device

    get_configuration = Mock(return_value=1)
    if status_error:
        get_configuration.side_effect = OSError(status_error, "USB request failed")
    usb = SimpleNamespace(core=SimpleNamespace(USBError=OSError, NoBackendError=ValueError),
                          control=SimpleNamespace(get_configuration=get_configuration),
                          util=SimpleNamespace(dispose_resources=Mock(),
                                               get_string=Mock(return_value=mac if serial_matches else "other")))
    for name in ("core", "util", "control"):
        monkeypatch.setitem(sys.modules, f"usb.{name}", getattr(usb, name))
    monkeypatch.setitem(sys.modules, "usb", usb)
    monkeypatch.setitem(sys.modules, "libusb_package", SimpleNamespace(find=find))

    if reset_error == errno.EACCES:
        with pytest.raises(OSError) as error:
            _recover_macos_port("/dev/tty.usbmodem1", target)
        assert error.value.errno == errno.EACCES
    else:
        expected = port if resets else None
        assert _recover_macos_port("/dev/tty.usbmodem1", target) is expected
    assert device.reset.call_count == resets
    assert usb.util.dispose_resources.call_count == int(target_matches)


def test_usb_reopens_verified_receiver_when_macos_reassigns_the_tty(monkeypatch):
    from serial.tools import list_ports
    from tools.lib import usb_csi_input

    selected = SimpleNamespace(device="/dev/cu.old", vid=0x303A, pid=0x1001,
                               serial_number="AB:CD", location="1-3")
    neighbor = copy.copy(selected)
    neighbor.serial_number = "other"
    returned = copy.copy(selected)
    returned.device = "/dev/cu.new"
    returned.serial_number = selected.serial_number.lower()
    monkeypatch.setattr(list_ports, "comports", Mock(side_effect=[
        [neighbor], [neighbor, returned], [neighbor, returned],
    ]))
    open_port = Mock(side_effect=[OSError(errno.ENXIO, "not ready"), 17])
    monkeypatch.setattr(usb_csi_input, "_open_locked", open_port)
    monkeypatch.setattr(usb_csi_input.time, "sleep", lambda _: None)

    assert usb_csi_input._reopen_macos_port(selected) == (returned.device, 17)
    assert [call.args for call in open_port.call_args_list] == [(returned.device,), (returned.device,)]


def test_usb_recovery_times_out_when_the_receiver_stays_disconnected(monkeypatch):
    from serial.tools import list_ports
    from tools.lib import usb_csi_input

    selected = SimpleNamespace(device="/dev/cu.old", vid=0x303A, pid=0x1001,
                               serial_number="AB:CD", location="1-3")
    monkeypatch.setattr(list_ports, "comports", lambda: [])
    monkeypatch.setattr(usb_csi_input, "time", SimpleNamespace(
        monotonic=Mock(side_effect=[0.0, 1.0, 4.0]), sleep=Mock(),
    ))
    with pytest.raises(TimeoutError, match=selected.device):
        usb_csi_input._reopen_macos_port(selected)


def test_direct_raw_receiver_uses_shared_ghost_port_for_bare_targets():
    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)

    assert receiver.control_endpoint == "http://192.168.1.23:62587/espectre/v1"
    assert receiver.raw_endpoint == "http://192.168.1.23:62587/espectre/v1/csi"


def test_direct_raw_receiver_parses_aggregated_frames_and_rejects_sequence_mismatch():
    session_id = bytes.fromhex("00112233445566778899aabbccddeeff")

    def frame(stream_sequence, record_sequence=None):
        sequence = stream_sequence if record_sequence is None else record_sequence
        record = build_packet(
            version=RAW_CSI_RECORD_VERSION_V8,
            seq_num=sequence,
            request_accepted_total=sequence,
            fresh_record_total=stream_sequence,
        )
        prefix = RAW_CSI_HTTP_FRAME_STRUCT.pack(
            RAW_CSI_RESPONSE_MAGIC,
            RAW_CSI_PROTOCOL_VERSION,
            8,
            RAW_CSI_HTTP_FRAME_STRUCT.size,
            session_id,
            stream_sequence,
            len(record),
            0,
            stream_sequence,
            0,
            0,
        )
        return prefix + record

    receiver = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    receiver._session_id = session_id
    receiver._raw_buffer.extend(frame(1) + frame(2))
    receiver._consume_raw_frames()
    assert [packet.raw_stream_sequence for packet in receiver.buffer] == [1, 2]

    usb = DirectRawCSIReceiver("192.168.1.23", usb_port="COM3", derive_complex=False)
    usb._session_id = session_id
    usb._usb_prefix = frame(1)[:24]
    previous = frame(1).replace(session_id, bytes(reversed(session_id)))
    usb._raw_buffer.extend(previous + b"console output" + frame(1)[:11])
    usb._consume_raw_frames()
    assert not usb.buffer
    usb._raw_buffer.extend(frame(1)[11:] + b"console output" + frame(2))
    usb._consume_raw_frames()
    assert [(p.raw_stream_sequence, p.transport, p.transport_target) for p in usb.buffer] == [
        (1, "usb", "COM3"), (2, "usb", "COM3")]
    usb._raw_buffer.extend(frame(4))
    with pytest.raises(RuntimeError, match="incompatible"):
        usb._consume_raw_frames()

    mismatched = DirectRawCSIReceiver("192.168.1.23", derive_complex=False)
    mismatched._session_id = session_id
    mismatched._raw_buffer.extend(frame(1, record_sequence=2))
    with pytest.raises(RuntimeError, match="invalid V8 record"):
        mismatched._consume_raw_frames()


def test_parse_packet_reads_phy_metadata():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packet = receiver._parse_packet(
        build_packet(
            phy_mode=2,
            ltf_type=2,
            channel_width=2,
        )
    )

    assert packet is not None
    assert packet.phy_mode == 'ht'
    assert packet.ltf_type == 'ht-ltf'
    assert packet.channel_width == '40'


@pytest.mark.parametrize("version", [RAW_CSI_RECORD_VERSION - 1, RAW_CSI_RECORD_VERSION + 1])
def test_parse_packet_rejects_unsupported_record_version(version):
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packet_data = build_packet(version=version)

    assert receiver._parse_packet(packet_data) is None


def test_parse_packet_preserves_short_transport_payload():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    payload = []
    for idx in range(12):
        payload.extend([idx + 1, -(idx + 1)])

    packet = receiver._parse_packet(build_packet(seq_num=9, payload=payload))

    assert packet is not None
    assert packet.seq_num == 9
    assert packet.num_subcarriers == 12
    assert packet.iq_raw.shape == (24,)
    np.testing.assert_array_equal(packet.iq_raw, np.array(payload, dtype=np.int8))


def test_parse_packet_derives_complex_data_lazily_when_disabled():
    receiver = CSIReceiver(bind_host='127.0.0.1', derive_complex=False)
    packet = receiver._parse_packet(build_packet(seq_num=8, payload=[10, 20, -30, 40]))

    assert packet is not None
    assert packet._iq_complex is None
    np.testing.assert_allclose(packet.iq_complex, np.array([20 + 10j, 40 - 30j], dtype=np.complex64))
    assert packet._iq_complex is not None


def test_external_traffic_generator_configures_low_latency_multicast(monkeypatch):
    class FakeSocket:
        def __init__(self):
            self.options = []

        def setsockopt(self, level, option, value):
            self.options.append((level, option, value))

    sock = FakeSocket()
    monkeypatch.setattr(espectre_traffic_generator, "TARGETS", ["239.255.0.1"])

    espectre_traffic_generator.configure_socket(sock)

    assert (socket.IPPROTO_IP, socket.IP_TOS, 46 << 2) in sock.options
    assert (socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 8) in sock.options


def test_traffic_addon_automatic_source_leaves_interface_selection_to_the_os():
    options = {"targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100}
    for settings in (options, dict(options, source_ip="")):
        validated = traffic_addon.validate_options(settings)
        assert validated["source_ip"] is None
        sock = Mock()
        espectre_traffic_generator.configure_socket(sock, validated["targets"], validated["source_ip"])
        sock.bind.assert_not_called()
        assert (socket.IPPROTO_IP, socket.IP_MULTICAST_IF) not in {
            call.args[:2] for call in sock.setsockopt.call_args_list
        }
    with pytest.raises(ValueError, match="source_ip"):
        traffic_addon.validate_options(dict(options, source_ip=None))


@pytest.mark.parametrize("source_ip", ["0.0.0.0", "0", "239.255.0.1", "255.255.255.255", "::1"])
def test_external_traffic_generator_rejects_invalid_source_before_binding(source_ip):
    targets = ["239.255.0.1"]
    sock = Mock()
    with pytest.raises(ValueError, match="source_ip"):
        espectre_traffic_generator.configure_socket(sock, targets, source_ip)
    sock.bind.assert_not_called()
    with pytest.raises(ValueError, match="source_ip"):
        espectre_traffic_generator.ExternalTrafficGenerator(targets, source_ip=source_ip)
    with pytest.raises(ValueError, match="source_ip"):
        traffic_addon.validate_options({"targets": targets, "port": 5555, "rate_pps": 100,
                                        "source_ip": source_ip})


def test_collect_sender_reports_an_invalid_source_to_the_parent():
    from tools.lib.collect_traffic import CollectTrafficGenerator

    generator = CollectTrafficGenerator(["127.0.0.1"], port=5555, rate_pps=100, source_ip="0.0.0.0")
    try:
        with pytest.raises(OSError, match="source_ip"):
            generator.start()
    finally:
        generator.stop()


def test_external_traffic_generator_uses_canonical_ghost_marker():
    assert espectre_traffic_generator.ExternalTrafficGenerator.TRAFFIC_MARKER == "👻"
    assert espectre_traffic_generator.ExternalTrafficGenerator.PAYLOAD == bytes.fromhex("f09f91bb")


def test_external_traffic_generator_help_exits_successfully(capsys):
    assert espectre_traffic_generator.main(["--help"]) == 0
    output = capsys.readouterr().out
    assert "python3 espectre_traffic_generator.py start" in output
    assert "python3 espectre_traffic_generator.py run" in output


@pytest.mark.parametrize("targets,multicast_ttl", [
    (["127.0.0.1", "127.0.0.2"], 8),
    (["127.0.0.1", "239.255.0.1"], 1),
    (["239.255.0.1", "239.255.0.2"], 255),
])
@pytest.mark.parametrize("dscp", [0, 46, 63])
def test_external_traffic_generator_rates_each_target_and_stops_safely(
    monkeypatch, targets, multicast_ttl, dscp,
):
    sockets = []

    class FakeSocket:
        def __init__(self):
            self.options = []
            self.bound = None
            self.sent = []
            self.closed = False
            sockets.append(self)

        def setsockopt(self, level, option, value):
            self.options.append((level, option, value))

        def bind(self, address):
            self.bound = address

        def sendto(self, payload, destination):
            self.sent.append((payload, destination))
            if len(self.sent) == 4:
                generator._stop_event.set()

        def close(self):
            self.closed = True

    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", lambda *_args: FakeSocket())
    generator = espectre_traffic_generator.ExternalTrafficGenerator(
        targets,
        rate_pps=1000,
        source_ip="127.0.0.3",
        multicast_ttl=multicast_ttl,
        dscp=dscp,
    )

    with generator as active:
        deadline = time.monotonic() + 1.0
        while active.running and time.monotonic() < deadline:
            time.sleep(0.001)

    assert not generator.running
    assert generator.sent_packets == 4
    assert generator.sent_by_target == dict.fromkeys(targets, 2)
    assert generator.errors_by_target == dict.fromkeys(targets, 0)
    assert sockets[0].bound == ("127.0.0.3", 0)
    options = {(level, option): value for level, option, value in sockets[0].options}
    assert options[socket.IPPROTO_IP, socket.IP_TOS] == dscp << 2
    assert (socket.IPPROTO_IP, socket.IP_TTL) not in options  # Preserve the OS unicast TTL.
    if "239.255.0.1" in targets:
        assert options[socket.IPPROTO_IP, socket.IP_MULTICAST_TTL] == multicast_ttl
        assert options[socket.IPPROTO_IP, socket.IP_MULTICAST_IF] == socket.inet_aton("127.0.0.3")
    else:
        assert (socket.IPPROTO_IP, socket.IP_MULTICAST_TTL) not in options
        assert (socket.IPPROTO_IP, socket.IP_MULTICAST_IF) not in options
    assert all(payload == bytes.fromhex("f09f91bb") for payload, _destination in sockets[0].sent)
    assert sockets[0].closed


class _FakeIcmpSocket:
    """ICMP socket double: records sends and returns queued packets once per drain."""

    def __init__(self, replies=()):
        self.options = []
        self.bound = None
        self.sent = []
        self.replies = list(replies)
        self.closed = False
        self.generator = None

    def setsockopt(self, level, option, value):
        self.options.append((level, option, value))

    def bind(self, address):
        self.bound = address

    def getsockname(self):
        # Linux assigns a ping socket's Echo identifier as its local port.
        return ("0.0.0.0", 0x0102)

    def sendto(self, payload, destination):
        self.sent.append((payload, destination))
        if len(self.sent) == 4:
            self.generator._stop_event.set()

    def recv(self, _size):
        if self.replies:
            return self.replies.pop(0)
        raise BlockingIOError

    def close(self):
        self.closed = True


def _echo_reply(identifier, with_ip_header=False):
    reply = bytes([0, 0, 0, 0]) + identifier.to_bytes(2, "big") + bytes(2)
    return (bytes([0x45]) + bytes(19) + reply) if with_ip_header else reply


def _poll_fake_icmp_socket(monkeypatch, fake):
    monkeypatch.setattr(espectre_traffic_generator.select, "select",
                        lambda read, _write, _error, _timeout: (read if fake.replies else [], [], []))


def _run_until_stopped(generator):
    with generator as active:
        deadline = time.monotonic() + 1.0
        while active.running and time.monotonic() < deadline:
            time.sleep(0.001)
    assert not generator.running


def test_external_traffic_generator_sends_empty_echo_requests_and_counts_replies(monkeypatch):
    fake = _FakeIcmpSocket(replies=[_echo_reply(0x0102), _echo_reply(0x0103), b"short"])
    opened = []
    _poll_fake_icmp_socket(monkeypatch, fake)

    def open_socket(*args):
        opened.append(args)
        return fake

    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", open_socket)
    generator = espectre_traffic_generator.ExternalTrafficGenerator(
        ["127.0.0.1", "239.255.0.1"], rate_pps=1000, source_ip="127.0.0.3", protocol="icmp",
    )
    fake.generator = generator

    _run_until_stopped(generator)

    assert opened == [(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_ICMP)]
    assert fake.closed
    assert generator.sent_by_target == {"127.0.0.1": 2, "239.255.0.1": 2}
    # Only the reply carrying the socket's identifier counts.
    assert generator.replies_received == 1
    options = {(level, option): value for level, option, value in fake.options}
    assert options[socket.IPPROTO_IP, socket.IP_MULTICAST_IF] == socket.inet_aton("127.0.0.3")
    sequences = []
    for payload, destination in fake.sent:
        assert destination[1] == 0
        assert len(payload) == 8 and payload[:2] == bytes([8, 0])
        assert espectre_traffic_generator.icmp_checksum(payload) == 0
        sequences.append(int.from_bytes(payload[6:8], "big"))
    assert sequences == [0, 0, 1, 1]


def test_external_traffic_generator_falls_back_to_a_raw_icmp_socket(monkeypatch):
    fake = _FakeIcmpSocket()
    kinds = []
    _poll_fake_icmp_socket(monkeypatch, fake)

    def open_socket(_family, kind, _protocol):
        kinds.append(kind)
        if kind == socket.SOCK_DGRAM:
            raise PermissionError("ping sockets disabled")
        return fake

    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", open_socket)
    generator = espectre_traffic_generator.ExternalTrafficGenerator(
        ["127.0.0.1"], rate_pps=1000, protocol="icmp",
    )
    fake.generator = generator
    original_send = fake.sendto

    def send_and_queue_replies(payload, destination):
        identifier = int.from_bytes(payload[4:6], "big")
        # A raw socket also sees replies to other programs on the host.
        fake.replies[:] = [_echo_reply(identifier, with_ip_header=True),
                           _echo_reply(identifier ^ 0xFFFF, with_ip_header=True)]
        original_send(payload, destination)

    fake.sendto = send_and_queue_replies
    _run_until_stopped(generator)

    assert kinds == [socket.SOCK_DGRAM, socket.SOCK_RAW]
    assert generator.replies_received == 3


def test_external_traffic_generator_explains_unavailable_icmp_sockets(monkeypatch):
    def deny(*_args):
        raise PermissionError("denied")

    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", deny)
    with pytest.raises(OSError, match="ping_group_range"):
        espectre_traffic_generator.open_icmp_socket()


def test_external_traffic_generator_refuses_icmp_on_windows(monkeypatch):
    opened = []
    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", lambda *args: opened.append(args))
    with monkeypatch.context() as patch:
        patch.setattr(espectre_traffic_generator.os, "name", "nt")
        with pytest.raises(OSError, match="not supported on Windows"):
            espectre_traffic_generator.open_icmp_socket()
    assert opened == []


@pytest.mark.parametrize("protocol", ["tcp", "ICMP", "", None, 1])
def test_external_traffic_generator_rejects_unknown_protocol(tmp_path, protocol):
    with pytest.raises(ValueError, match="protocol"):
        espectre_traffic_generator.ExternalTrafficGenerator(["239.255.0.1"], protocol=protocol)
    options_file = tmp_path / "options.json"
    options_file.write_text(json.dumps({
        "targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100, "protocol": protocol,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol"):
        traffic_addon.load_options(options_file)


@pytest.mark.parametrize("multicast_ttl", [-1, 0, 256, True, 1.5, "8", None])
def test_external_traffic_generator_rejects_invalid_multicast_ttl(tmp_path, multicast_ttl):
    with pytest.raises(ValueError, match="multicast_ttl"):
        espectre_traffic_generator.ExternalTrafficGenerator(
            ["239.255.0.1"], multicast_ttl=multicast_ttl,
        )
    options_file = tmp_path / "options.json"
    options_file.write_text(json.dumps({
        "targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100,
        "multicast_ttl": multicast_ttl,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="multicast_ttl"):
        traffic_addon.load_options(options_file)


@pytest.mark.parametrize("dscp", [-1, 64, 184, True, False, 1.5, "46", None])
def test_external_traffic_generator_rejects_invalid_dscp(tmp_path, dscp):
    with pytest.raises(ValueError, match="dscp"):
        espectre_traffic_generator.ExternalTrafficGenerator(["239.255.0.1"], dscp=dscp)
    options_file = tmp_path / "options.json"
    options_file.write_text(json.dumps({
        "targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100, "dscp": dscp,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="dscp"):
        traffic_addon.load_options(options_file)


@pytest.mark.parametrize("overrides", [
    {}, {"multicast_ttl": 1}, {"multicast_ttl": 255},
    {"dscp": 0}, {"dscp": 63}, {"multicast_ttl": 1, "dscp": 0},
    {"protocol": "icmp"}, {"protocol": "udp"},
])
def test_traffic_addon_passes_network_options_to_shared_generator(tmp_path, monkeypatch, overrides):
    options_file = tmp_path / "options.json"
    options_file.write_text(json.dumps({
        "targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100,
        "source_ip": "192.168.1.10", **overrides,
    }), encoding="utf-8")
    options = traffic_addon.load_options(options_file)
    observed = []
    monkeypatch.setattr(traffic_addon, "load_options", lambda: options)
    monkeypatch.setattr(traffic_addon, "run", lambda **kwargs: observed.append(kwargs))

    traffic_addon.main()

    assert observed == [{
        "targets": ["239.255.0.1"], "port": 5555, "rate_pps": 100,
        "source_ip": "192.168.1.10", "multicast_ttl": 8, "dscp": 46, "protocol": "udp",
        **overrides,
    }]


_TRAFFIC_SOURCE_OPTIONS = ["ping", "dns", "dns_tcp", "wifi_raw", "external"]


def _ha_panel_inventory(platform="esphome", version=3, source="ping", raw_target=None):
    devices = [{"id": "sensor-a", "name": "ESPectre kitchen", "name_by_user": "Kitchen",
                "manufacturer": "ESPectre" if platform == "mqtt" else "Espressif"}]
    entities, states = [], []
    values = {"source": source, "sensing": "on", "refresh": "unknown", "group": "unknown",
              "udp_port": "unknown",
              "channel": "6", "bssid": "02:00:00:00:01:01", "ssid": "Home AP", "uptime": "600",
              "generator": "0", "traffic": "5", "traffic_rx": "100",
              "accepted": "99.5", "occupancy": "98", "rssi": "-54", "movement": "0.68",
              "detector": "lightweight", "csi_sample_spacing": "half_slot", "calibrating": "off", "calibrate": "unknown"}
    options = {"source": _TRAFFIC_SOURCE_OPTIONS, **ha_client.SENSING_OPTIONS}
    roles = {"source": ("select", ("csi_traffic_source",)),
             **ha_client.ENTITY_ROLES, "rssi": ("sensor", ("wifi_rssi",))}
    for role, (domain, (suffix, *_)) in roles.items():
        if role == "wifi_band_mode":
            continue
        if role == "raw_target":
            if raw_target is None:
                continue
            values[role] = raw_target
        name = suffix.replace("_", " ").title()
        if platform == "mqtt":
            unique_id = "espectre_0123456789abcdef_" + suffix
        elif version == 3:
            unique_id = f"aabbccddeeff/0/{domain}/{name}"
        else:
            unique_id = f"aabbccddeeff-{domain}-" + (suffix if version == 1 else name)
        entity_id = domain + ".renamed_" + role
        entities.append({"entity_id": entity_id, "device_id": "sensor-a", "platform": platform,
                         "unique_id": unique_id, "name": "A custom HA name", "disabled_by": None,
                         "entity_category": "diagnostic" if role == "rssi" else None})
        states.append({"entity_id": entity_id, "state": values[role],
                       "attributes": {"options": list(options[role])} if role in options else
                       {"device_class": "signal_strength", "unit_of_measurement": "dBm"} if role == "rssi" else {},
                       "last_updated": "2026-09-19T10:00:00+00:00"})
    return devices, entities, states


def _add_band_select(inventory, platform="esphome", device="sensor-a"):
    entity = {"entity_id": "select.upstairs_radio", "device_id": device, "platform": platform,
              "entity_category": "config", "name": "User name",
              "unique_id": ("espectre_0123456789abcdef_wifi_band_mode" if platform == "mqtt"
                            else "aabbccddeeff/0/select/WiFi Band Mode")}
    attributes = {"options": ["Auto", "2.4 GHz", "5 GHz"]}
    if platform == "mqtt":
        attributes.update(band_change_id=4, band_change_result="rolled_back", band_policy="auto",
                          connected=True, band="2g", channel=6, band_rollback=True, band_rollback_seconds=60)
    state = {"entity_id": entity["entity_id"], "state": "Auto", "attributes": attributes}
    inventory[1].append(entity)
    inventory[2].append(state)
    return entity, state


@pytest.mark.parametrize("platform", ["mqtt", "esphome"])
@pytest.mark.parametrize("case", ["renamed", "ambiguous", "disabled", "missing", "unavailable", "different_options",
                                  "wrong_role", "other_chip", "other_integration"])
def test_ha_panel_band_control_requires_an_unambiguous_registry_select(platform, case):
    inventory = _ha_panel_inventory(platform)
    inventory[0][0]["model"] = "ESP32-S3" if case == "other_chip" else "ESP32-C5"
    entity, state = _add_band_select(inventory, platform)
    if case == "ambiguous":
        inventory[1].append({**entity, "entity_id": "select.duplicate"})
        inventory[2].append({**state, "entity_id": "select.duplicate"})
    elif case == "disabled":
        entity["disabled_by"] = "user"
    elif case == "missing":
        inventory[1].remove(entity)
    elif case == "unavailable":
        state["state"] = "unavailable"
    elif case == "different_options":
        state["attributes"]["options"].append("Other")
    elif case == "wrong_role":
        entity["unique_id"] += "_other"
    elif case == "other_integration":
        entity["platform"] = "mqtt" if platform == "esphome" else "esphome"
    row, = ha_client.build_inventory(*inventory)
    assert row["can_control"] and row["sensing_controls"]["detector"]["value"] == "lightweight"
    if case == "renamed":
        assert row["band_control"]["options"] == ["Auto", "2.4 GHz", "5 GHz"]
        assert row["band_control"]["value"] == "Auto"
        assert "rollback_seconds" not in row["band_control"]
    else:
        assert row["band_control"] is None


def test_ha_panel_band_fast_esphome_reassociation_requires_a_new_matching_channel():
    inventory = _ha_panel_inventory()
    _, band = _add_band_select(inventory)
    previous = {"value": "Auto", "channel": "6"}
    channel = next(s for s in inventory[2] if s["entity_id"] == "sensor.renamed_channel")
    band["state"] = "5 GHz"
    for value, expected in (("6", None), ("unavailable", None), ("36.0", "5 GHz")):
        channel["state"] = value
        row, = ha_client.build_inventory(*inventory)
        assert ha_client.confirmed_band(row, previous, False) == expected


@pytest.mark.parametrize("platform,outcome", [("esphome", "applied"), ("esphome", "restored"),
                                               ("esphome", "same_channel"), ("esphome", "channel_first"),
                                               ("mqtt", "applied"), ("mqtt", "rolled_back"), ("mqtt", "failed")])
def test_ha_panel_band_change_requires_fresh_reconnection_evidence(platform, outcome):
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        fake = _PanelHomeAssistantServer()
        fake.inventory = _ha_panel_inventory(platform)
        _, band = _add_band_select(fake.inventory, platform)
        channel = next(s for s in fake.inventory[2] if s["entity_id"] == "sensor.renamed_channel")
        if outcome == "same_channel":
            channel["state"] = "36"
        row, = ha_client.build_inventory(*fake.inventory)
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)

        async def publish(state, value):
            state["state"] = value
            await fake.emit("state_changed", {"entity_id": state["entity_id"], "new_state": state})

        async with TestServer(app) as server, asyncio.timeout(3):
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            if platform == "mqtt":
                stale = {**row, "band_control": {**row["band_control"], "change_id": 3}}
                with pytest.raises(ha_client.HomeAssistantError, match="changed"):
                    await ha.change_band(stale, "5 GHz")
                assert not any(c["type"] == "call_service" for c in fake.calls)
            task = asyncio.create_task(ha.change_band(row, "5 GHz"))
            while not any(call["type"] == "call_service" for call in fake.calls):
                await asyncio.sleep(0)
            if outcome == "channel_first":
                await publish(channel, "36")
                await asyncio.sleep(0.01)
                assert not task.done()
                await publish(band, "5 GHz")
                assert await task == "5 GHz"
                return
            await publish(band, "5 GHz")
            if platform == "mqtt":
                # A retained rollback from the previous request and a fresh pending status prove nothing.
                await publish(band, "Auto")
                band["attributes"].update(band_change_id=5, band_change_result="pending")
                await publish(band, "Auto")
            await asyncio.sleep(0.01)
            assert not task.done()
            if outcome == "same_channel":
                await publish(channel, "unknown")
                await asyncio.sleep(0.01)
                assert not task.done()
                await publish(channel, "36")
                assert await task == "5 GHz"
                return
            await publish(band, "unavailable")
            if platform == "esphome":
                await publish(band, "5 GHz")
                await asyncio.sleep(0.01)
                assert not task.done()  # The reported channel still belongs to the old band.
                if outcome == "restored":
                    await publish(band, "Auto")
                else:
                    await publish(channel, "36")
            else:
                band["attributes"].update(band_change_result=outcome)
                if outcome == "applied":
                    band["attributes"].update(band_policy="5g", band="5g", channel=36)
                await publish(band, "5 GHz" if outcome == "applied" else "Auto")
            if outcome == "failed":
                with pytest.raises(ha_client.HomeAssistantError):
                    await task
            else:
                assert await task == ("5 GHz" if outcome == "applied" else "Auto")
            call, = [c for c in fake.calls if c["type"] == "call_service"]
            assert (call["domain"], call["service"]) == ("select", "select_option")
            assert call["target"] == {"entity_id": "select.upstairs_radio"}
            assert call["service_data"] == {"option": "5 GHz"}

    asyncio.run(exercise())


@pytest.mark.parametrize("platform,version", [("esphome", 1), ("esphome", 2), ("esphome", 3), ("mqtt", 1)])
def test_ha_panel_recognizes_registry_identity_after_ha_renames(platform, version):
    inventory = _ha_panel_inventory(platform, version)
    if platform == "esphome":
        switch = next(e for e in inventory[1] if e["entity_id"] == "switch.renamed_sensing")
        switch["unique_id"] = {
            1: "aabbccddeeff-switch-sensing_enabled",
            2: "aabbccddeeff-switch-Sensing Enabled",
            3: "aabbccddeeff/0/switch/Sensing Enabled",
        }[version]
        next(s for s in inventory[2] if s["entity_id"] == switch["entity_id"])["state"] = "off"
    row, = ha_client.build_inventory(*inventory)
    assert row["name"] == "Kitchen"
    assert row["can_control"] and row["can_refresh"]
    assert row["fields"]["source"]["value"] == "ping"
    assert row["fields"]["sensing"]["value"] == ("off" if platform == "esphome" else "on")
    assert row["fields"]["generator"]["value"] == 0
    assert row["fields"]["traffic"]["value"] == 5
    assert row["fields"]["traffic_rx"]["value"] == 100
    assert row["fields"]["accepted"]["value"] == 99.5
    assert row["fields"]["occupancy"]["value"] == 98
    assert row["fields"]["movement"]["value"] == 0.68
    assert row["sensing_controls"]["calibrate"]
    assert row["fields"]["rssi"]["value"] == -54


@pytest.mark.parametrize("manufacturer", ["ESPectre", "https://espectre.dev"])
def test_ha_panel_excludes_supervisor_apps_from_sensor_inventory(manufacturer):
    devices, entities, states = _ha_panel_inventory("mqtt")
    devices[0]["entry_type"] = None
    devices.append({
        "id": "traffic-app", "name": "ESPectre Traffic Generator",
        "name_by_user": "Renamed traffic app", "manufacturer": manufacturer,
        "model": "Home Assistant Add-on", "entry_type": "service",
        "identifiers": [["hassio", "b04e5925_espectre_traffic_generator"]],
    })
    entities.append({
        "entity_id": "sensor.renamed_app_cpu", "device_id": "traffic-app",
        "platform": "hassio", "unique_id": "b04e5925_espectre_traffic_generator_cpu_percent",
        "disabled_by": "integration",
    })

    row, = ha_client.build_inventory(devices, entities, states)

    assert row["id"] == "sensor-a"
    assert row["can_control"] and row["can_refresh"]


@pytest.mark.parametrize("metadata,expected", [
    ({"model": "ESP32-C3"}, "ESP32-C3"),
    ({"model": "ESPectre (esp32s3)"}, "ESP32-S3"),
    ({"model": "ESP32", "hw_version": "ESP32-C6"}, "ESP32-C6"),
    ({"model_id": "ESP32-S2"}, "ESP32-S2"),
    ({"model": "ESP32"}, "ESP32"),
    ({"model": "espectre", "name": "ESP32-C3"}, None),
    ({"model": "ESP32-C3", "hw_version": "ESP32-S3"}, None),
    ({}, None),
])
def test_ha_panel_chip_uses_explicit_hardware_metadata(metadata, expected):
    inventory = _ha_panel_inventory()
    inventory[0][0].update(metadata)
    assert ha_client.build_inventory(*inventory)[0]["chip"] == expected


@pytest.mark.parametrize("url,expected", [
    ("http://192.168.1.42:80", "192.168.1.42"),
    ("https://[2001:db8::42]:443/", "2001:db8::42"),
    ("http://espectre.local", None),
    ("homeassistant://app/esphome", None),
    ("http://[invalid", None),
    (None, None),
])
def test_ha_panel_device_ip_uses_only_literal_registry_address(url, expected):
    inventory = _ha_panel_inventory()
    inventory[0][0]["configuration_url"] = url
    row, = ha_client.build_inventory(*inventory)
    assert row["ip_address"] == expected


def test_ha_panel_dhcp_matches_mac_not_name_and_updates_addresses():
    inventory = _ha_panel_inventory()
    device = inventory[0][0]
    device["connections"] = [["mac", "AA:BB:CC:DD:EE:FF"]]
    device["configuration_url"] = "http://192.168.1.9"
    ha_client.network_addresses(inventory[0], {"aabbccddeeff": "192.168.1.4"})
    assert ha_client.build_inventory(*inventory)[0]["ip_address"] == "192.168.1.4"
    ha_client.network_addresses(inventory[0], {"aabbccddeeff": "192.168.1.5"})
    assert ha_client.build_inventory(*inventory)[0]["ip_address"] == "192.168.1.5"
    ha_client.network_addresses(inventory[0], {"112233445566": "192.168.1.4"})
    assert ha_client.build_inventory(*inventory)[0]["ip_address"] == "192.168.1.9"


def test_ha_panel_discovery_keeps_valid_identities_among_unsupported_entries():
    from tools.home_assistant_addon import manager

    native_id = "0123456789abcdef"
    device = {
        "identifiers": [None, ["mqtt", "a" * 16, "extra"], [None, "b" * 32], ("mqtt", native_id)],
        "connections": [["mac", None], ["mac", "112233445566", "extra"], ("mac", "AA:BB:CC:DD:EE:FF")],
    }
    assert manager.mqtt_device_ids(device) == {native_id}
    assert manager.discovery_keys(device) == {native_id, "aabbccddeeff"}
    ha_client.network_addresses([device], {"112233445566": "192.168.1.3", "aabbccddeeff": "192.168.1.4"})
    assert ha_client.device_ip(device) == "192.168.1.4"


@pytest.mark.parametrize("entries", [None, 42, "ab", {"mac": "aabbccddeeff"}])
def test_ha_panel_discovery_ignores_invalid_registry_collections(entries):
    from tools.home_assistant_addon import manager

    assert manager.discovery_keys({"identifiers": entries, "connections": entries}) == set()


@pytest.mark.parametrize("case", ["disabled", "device_disabled", "offline", "ambiguous", "options"])
def test_ha_panel_rejects_unavailable_or_ambiguous_controls(case):
    devices, entities, states = _ha_panel_inventory("mqtt")
    if case == "disabled":
        entities[0]["disabled_by"] = "user"
    elif case == "device_disabled":
        devices[0]["disabled_by"] = "user"
    elif case == "offline":
        states[0]["state"] = "unavailable"
    elif case == "ambiguous":
        entities.append(dict(entities[0], entity_id="select.duplicate"))
        states.append(dict(states[0], entity_id="select.duplicate"))
    else:
        states[0]["attributes"]["options"] = ["ping", "dns", "dns_tcp"]
    row, = ha_client.build_inventory(devices, entities, states)
    assert not row["can_control"]
    assert row["reason"]


def test_ha_panel_recognizes_devices_only_by_traffic_source_options():
    devices, entities, states = _ha_panel_inventory()
    for entity in entities:
        entity["unique_id"] = "unrelated-identifier"
        entity["name"] = "CSI Accepted Rate"
    row, = ha_client.build_inventory(devices, entities, states)
    assert row["can_control"] and not row["can_refresh"]
    assert row["fields"]["accepted"]["status"] == "missing"
    for options in (["ping", "dns"], ["internal", "external"]):
        changed = [dict(states[0], attributes={"options": options}), *states[1:]]
        assert ha_client.build_inventory(devices, entities, changed) == []
    # HA gives disabled entities no state, so a disabled select hides the device.
    assert ha_client.build_inventory(devices, entities, states[1:]) == []


_UPSTREAM_ROLES = ["source", "generator", "traffic", "traffic_rx", "accepted", "occupancy"]
_UPSTREAM_RECOMMENDED = ["CSI Traffic Source", "Generator Rate", "Traffic TX Rate", "Traffic RX Rate",
                         "CSI Accepted Rate", "CSI Temporal Occupancy"]
_UPSTREAM_CUSTOM = ["Sorgente", "Generati", "Inviati", "Ricevuti", "CSI utili", "Copertura"]
# Named after the `diagnostics` config keys; only `csi_occupancy` differs from the recommended names.
_UPSTREAM_CONFIG_KEYS = [*_UPSTREAM_RECOMMENDED[:-1], "CSI Occupancy"]


def _upstream_unique_id(domain, name, layout):
    # ESPHome v3: mac/sub-device/domain/name; v1/v2: mac-domain-name with an optional @n.
    return f"a0b1c2d3e4f5/0/{domain}/{name}" if layout == "v3" else f"a0b1c2d3e4f5-{domain}-{name}@1"


def _upstream_inventory(names=_UPSTREAM_RECOMMENDED, options=_TRAFFIC_SOURCE_OPTIONS,
                        diagnostics=True, signals=(("WiFi Signal", "diagnostic"),),
                        layout="v3", refresh=None):
    """An ESPHome device with the upstream `espectre` component: user-chosen names,
    a board model, ESPHome's own `wifi_signal` sensor, and an optional template
    button named `refresh`."""
    devices = [{"id": "upstream-a", "name": "living-room", "manufacturer": "Espressif",
                "model": "esp32-c6-devkitc-1"}]
    values = ["ping", "100.0", "101.0", "3.0", "99.0", "97"]
    entities, states = [], []
    rows = list(zip(_UPSTREAM_ROLES, names, values, strict=True))[:None if diagnostics else 1]
    for role, name, value in rows:
        domain = "select" if role == "source" else "sensor"
        entities.append({"entity_id": f"{domain}.living_room_{role}", "device_id": "upstream-a",
                         "platform": "esphome", "unique_id": _upstream_unique_id(domain, name, layout)})
        states.append({"entity_id": entities[-1]["entity_id"], "state": value,
                       "attributes": {"options": list(options)} if role == "source" else {}})
    if refresh:
        entities.append({"entity_id": "button.living_room_refresh", "device_id": "upstream-a",
                         "platform": "esphome", "unique_id": _upstream_unique_id("button", refresh, layout)})
        states.append({"entity_id": "button.living_room_refresh", "state": "unknown", "attributes": {}})
    for index, (name, category) in enumerate(signals):
        entities.append({"entity_id": f"sensor.living_room_signal_{index}", "device_id": "upstream-a",
                         "platform": "esphome", "unique_id": _upstream_unique_id("sensor", name, layout),
                         "entity_category": category})
        states.append({"entity_id": entities[-1]["entity_id"], "state": str(-61 - index),
                       "attributes": {"device_class": "signal_strength", "unit_of_measurement": "dBm"}})
    return devices, entities, states


@pytest.mark.parametrize("names,options,diagnostics,layout,refresh", [
    (_UPSTREAM_RECOMMENDED, _TRAFFIC_SOURCE_OPTIONS, True, "v3", None),
    (_UPSTREAM_CUSTOM, _TRAFFIC_SOURCE_OPTIONS, True, "v3", None),
    (_UPSTREAM_RECOMMENDED, ["ping", "dns", "dns_tcp", "external"], True, "v3", None),  # ESP32-C6
    (_UPSTREAM_RECOMMENDED, _TRAFFIC_SOURCE_OPTIONS, False, "v3", None),
    (_UPSTREAM_CONFIG_KEYS, _TRAFFIC_SOURCE_OPTIONS, True, "v3", None),
    (_UPSTREAM_CONFIG_KEYS, _TRAFFIC_SOURCE_OPTIONS, True, "legacy", None),
    (_UPSTREAM_RECOMMENDED, _TRAFFIC_SOURCE_OPTIONS, True, "v3", "Refresh Diagnostics"),
    (_UPSTREAM_RECOMMENDED, _TRAFFIC_SOURCE_OPTIONS, True, "legacy", "Refresh Diagnostics"),
], ids=["recommended", "custom", "c6", "no_diagnostics", "config_keys", "config_keys_legacy",
        "refresh", "refresh_legacy"])
def test_ha_panel_recognizes_the_upstream_esphome_component(names, options, diagnostics, layout, refresh):
    row, = ha_client.build_inventory(*_upstream_inventory(
        names, options, diagnostics, layout=layout, refresh=refresh))
    assert row["can_control"] and row["reason"] is None and row["chip"] == "ESP32-C6"
    assert row["can_refresh"] == bool(refresh)
    assert row["fields"]["refresh"].get("entity_id") == ("button.living_room_refresh" if refresh else None)
    assert row["fields"]["source"]["value"] == "ping"
    assert row["fields"]["rssi"]["value"] == -61
    recognized = diagnostics and names is not _UPSTREAM_CUSTOM
    assert [row["fields"][role]["value"] for role in _UPSTREAM_ROLES[1:]] == (
        [100, 101, 3, 99, 97] if recognized else [None] * 5)


def test_ha_panel_drops_a_field_that_two_upstream_entities_claim():
    devices, entities, states = _upstream_inventory()
    occupancy = entities[_UPSTREAM_ROLES.index("occupancy")]
    entities.append(dict(occupancy, entity_id="sensor.living_room_csi_occupancy",
                         unique_id="a0b1c2d3e4f5/0/sensor/CSI Occupancy"))
    states.append({"entity_id": "sensor.living_room_csi_occupancy", "state": "96", "attributes": {}})
    row, = ha_client.build_inventory(devices, entities, states)
    assert row["fields"]["occupancy"]["status"] == "missing"
    assert row["fields"]["accepted"]["value"] == 99


@pytest.mark.parametrize("signals,expected", [
    # A BLE beacon's RSSI shares the type but not the diagnostic category.
    ((("BLE Beacon", None), ("WiFi Signal", "diagnostic"), ("WiFi RSSI", "diagnostic")),
     "sensor.living_room_signal_1"),
    ((("BLE Beacon", None),), None),
])
def test_ha_panel_takes_rssi_from_the_first_diagnostic_signal_strength_sensor(signals, expected):
    row, = ha_client.build_inventory(*_upstream_inventory(signals=signals))
    assert row["fields"]["rssi"].get("entity_id") == expected
    assert row["can_control"]


@pytest.mark.parametrize("value", ["unavailable", "unknown", "nan", "inf", "bad"])
@pytest.mark.parametrize("role", ["generator", "traffic", "traffic_rx", "accepted"])
def test_ha_panel_missing_diagnostics_are_not_zero(value, role):
    inventory = _ha_panel_inventory()
    state = next(state for state in inventory[2] if state["entity_id"] == "sensor.renamed_" + role)
    state["state"] = value
    row, = ha_client.build_inventory(*inventory)
    assert row["fields"][role]["value"] is None


class _PanelHomeAssistantServer:
    """Exercise the actual internal WebSocket protocol without a live HA instance."""

    def __init__(self):
        self.inventory = _ha_panel_inventory()
        self.dashboards = []
        self.dashboard_config = None
        self.reject_save = self.wrong_readback = self.unexpected_path = False
        self.calls = []
        self.confirm = True
        self.reject = False
        self.subscriptions = {}
        self.connections = 0
        self.emit_diagnostics = False
        self.retained = {}
        self.uppercase_target = False

    async def emit(self, event_type, data):
        for websocket, subscriptions in list(self.subscriptions.items()):
            if not websocket.closed and event_type in subscriptions:
                await websocket.send_json({"id": subscriptions[event_type], "type": "event",
                                           "event": {"event_type": event_type, "data": data}})

    async def websocket(self, request):
        from aiohttp import web
        websocket = web.WebSocketResponse()
        await websocket.prepare(request)
        await websocket.send_json({"type": "auth_required"})
        auth = await websocket.receive_json()
        assert auth == {"type": "auth", "access_token": "test-supervisor-secret"}
        await websocket.send_json({"type": "auth_ok"})
        self.connections += 1
        self.subscriptions[websocket] = {}
        async for message in websocket:
            command = json.loads(message.data)
            self.calls.append(command)
            kind = command["type"]
            if kind == "dhcp/subscribe_discovery":
                await websocket.send_json({"id": command["id"], "type": "result", "success": True, "result": None})
                await websocket.send_json({"id": command["id"], "type": "event", "event": {"add": [
                    {"mac_address": "AA:BB:CC:DD:EE:FF", "ip_address": "192.168.1.4", "hostname": "espectre"}
                ]}})
                continue
            if kind == "mqtt/device/debug_info":
                health = next(topic for topic in self.retained if topic.endswith("/health"))
                result = {"entities": [{"discovery_data": {"payload": {"availability_topic": health}}}]}
            elif kind == "mqtt/subscribe":
                topic = command["topic"]
                if topic in self.retained:
                    await websocket.send_json({"id": command["id"], "type": "event", "event": {
                        "topic": topic, "payload": json.dumps(self.retained[topic]), "retain": True}})
                result = None
            elif kind == "subscribe_events":
                self.subscriptions[websocket][command["event_type"]] = command["id"]
                result = None
            elif kind == "lovelace/dashboards/list":
                result = self.dashboards
            elif kind == "lovelace/dashboards/create":
                result = {k: v for k, v in command.items() if k not in {"type", "id"}}
                result["id"] = command["url_path"].replace("-", "_")
                if self.unexpected_path:
                    result["url_path"] = "other-dashboard"
                self.dashboards.append(result)
            elif kind == "lovelace/config/save":
                assert command["url_path"] == self.dashboards[0]["url_path"]
                if self.reject_save:
                    await websocket.send_json({"id": command["id"], "type": "result", "success": False})
                    continue
                self.dashboard_config = command["config"]
                result = None
            elif kind == "lovelace/config":
                assert command["url_path"] == self.dashboards[0]["url_path"]
                result = {} if self.wrong_readback else self.dashboard_config
            elif kind == "call_service":
                if self.reject:
                    await websocket.send_json({"id": command["id"], "type": "result", "success": False,
                                               "error": {"message": "private details"}})
                    continue
                if self.confirm and command["domain"] in {"select", "text"}:
                    target = command["target"]["entity_id"]
                    state = next(state for state in self.inventory[2] if state["entity_id"] == target)
                    key = "option" if command["domain"] == "select" else "value"
                    value = command["service_data"][key]
                    state["state"] = value.upper() if self.uppercase_target and key == "value" and value != "auto" else value
                if self.emit_diagnostics and command["domain"] == "button":
                    state = next(state for state in self.inventory[2] if state["entity_id"] == "sensor.renamed_accepted")
                    state["state"] = str(float(state["state"]) + 1)
                    await self.emit("state_changed", {"entity_id": state["entity_id"], "new_state": state})
                result = {"context": {"id": "test"}}
            else:
                index = {"config/device_registry/list": 0, "config/entity_registry/list": 1,
                         "get_states": 2}[kind]
                result = self.inventory[index]
            await websocket.send_json({"id": command["id"], "type": "result", "success": True, "result": result})
        return websocket


@pytest.mark.parametrize("status,payload,expected", [
    (200, {"data": {"storage_data": {"device_info": {"model": "esp32-c3"}},
                    "config": {"data": {"host": "192.168.1.30"}}}}, "ESP32-C3"),
    (200, {"data": {"storage_data": {"device_info": {"model": "esp32-s3"}}}}, "ESP32-S3"),
    (200, {"data": None}, None),
    (200, {"data": {}}, None),
    (401, {}, None),
    (404, {}, None),
])
def test_ha_panel_esphome_model_uses_optional_cached_diagnostics(status, payload, expected):
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        fake.inventory[0][0].update(model="espectre", config_entries=["entry-a"])
        for entity in fake.inventory[1]:
            entity["config_entry_id"] = "entry-a"
        requests = []

        async def diagnostics(request):
            assert request.headers["Authorization"] == "Bearer test-supervisor-secret"
            requests.append(request.path)
            return web.json_response(payload, status=status)

        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        app.router.add_get("/core/api/diagnostics/config_entry/entry-a", diagnostics)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            async def snapshot():
                async with ha.connect() as connection:
                    return ha_client.build_inventory(*(await connection.inventory()))
            for _ in range(2):
                row, = await snapshot()
                assert row["chip"] == expected
                if expected == "ESP32-C3":
                    assert row["ip_address"] == "192.168.1.30"
                assert row["can_control"]
            assert len(requests) == 1
            fake.inventory[0][0]["sw_version"] = "new firmware"
            await snapshot()
            assert len(requests) == 2
            assert not any(call["type"] == "call_service" for call in fake.calls)
            fake.inventory[0][0]["model"] = "ESP32-C6"
            assert (await snapshot())[0]["chip"] == "ESP32-C6"
            assert len(requests) == 2
    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["confirmed", "unconfirmed", "error"])
def test_ha_panel_actions_use_internal_services_and_check_returned_state(outcome):
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        fake.confirm, fake.reject = outcome == "confirmed", outcome == "error"
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"),
                                         confirmation_timeout=0)
            with pytest.raises(ha_client.HomeAssistantError, match="no longer available"):
                await ha.set_source("unknown-device", "external")
            with pytest.raises(ha_client.HomeAssistantError, match="does not offer"):
                await ha.set_source("sensor-a", "unsupported")
            assert all(call["type"] != "call_service" for call in fake.calls)
            if outcome == "confirmed":
                await ha.set_source("sensor-a", "external")
                await ha.set_source("sensor-a", "external")
            else:
                message = "did not confirm" if outcome == "unconfirmed" else "rejected"
                with pytest.raises(ha_client.HomeAssistantError, match=message):
                    await ha.set_source("sensor-a", "external")
            writes = [call for call in fake.calls if call["type"] == "call_service"]
            assert len(writes) == 1
            assert writes[0]["target"] == {"entity_id": "select.renamed_source"}
            assert writes[0]["service_data"] == {"option": "external"}
    asyncio.run(exercise())


def test_ha_panel_guards_calibration_while_the_press_is_unconfirmed(monkeypatch):
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        received, release = asyncio.Event(), asyncio.Event()
        command = ha_client.Connection.command

        async def lose_first_reply(connection, kind, **kwargs):
            result = await command(connection, kind, **kwargs)
            if kwargs.get("service") == "press" and not received.is_set():
                received.set()
                await release.wait()
                raise TimeoutError
            return result

        monkeypatch.setattr(ha_client.Connection, "command", lose_first_reply)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            first = asyncio.create_task(ha.set_control("sensor-a", "calibrate", None))
            try:
                await asyncio.wait_for(received.wait(), 3)
                with pytest.raises(ha_client.HomeAssistantError):
                    await ha.set_control("sensor-a", "calibrate", None)
            finally:
                release.set()
                with pytest.raises(ha_client.HomeAssistantError):
                    await first
            with pytest.raises(ha_client.HomeAssistantError):
                await ha.set_control("sensor-a", "calibrate", None)
            assert sum(call.get("service") == "press" for call in fake.calls) == 1
    asyncio.run(exercise())


def test_ha_panel_rechecks_calibration_before_the_next_map_refresh():
    from tools.home_assistant_addon import manager

    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            panel = manager.Manager(ha, _MapGenerator())
            sensor, = ha_client.build_inventory(*fake.inventory)
            sensor["kind"] = "sensor"
            panel.map_inputs = ([], [sensor], {}, {}, None)
            panel.latest_map = {"inventory_error": None}
            request = {"action": "sensing", "id": sensor["id"], "setting": "calibrate"}
            status = next(s for s in fake.inventory[2] if s["entity_id"] == "binary_sensor.renamed_calibrating")
            status["last_changed"] = "2026-12-30T12:00:00Z"
            await panel.edit_sensing(request)
            assert sensor["sensing_controls"]["calibrating"]
            # A second client can press before HA sees the start, even if a map
            # refresh has already replaced the optimistic local state.
            with pytest.raises(ha_client.HomeAssistantError):
                await panel.edit_sensing(request)
            sensor["sensing_controls"] = ha_client.build_inventory(*fake.inventory)[0]["sensing_controls"]
            assert not sensor["sensing_controls"]["calibrating"]
            with pytest.raises(ha_client.HomeAssistantError):
                await panel.edit_sensing(request)
            sensor["sensing_controls"]["calibrating"] = True
            for state in ("on", "unavailable"):
                status["state"] = state
                with pytest.raises(ha_client.HomeAssistantError):
                    await panel.edit_sensing(request)
            assert sum(call.get("service") == "press" for call in fake.calls) == 1
            status.update(state="off", last_changed="2026-12-30T12:00:10Z")
            await panel.edit_sensing(request)
            assert sum(call.get("service") == "press" for call in fake.calls) == 2
    asyncio.run(exercise())


def test_ha_panel_sensing_controls_use_confirmed_ha_settings_and_gate_calibration():
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            controls = await ha.set_control("sensor-a", "csi_sample_spacing", "distinct")
            assert controls["csi_sample_spacing"]["value"] == "distinct"
            assert (await ha.set_control("sensor-a", "calibrate", None))["calibrating"]
            controls = await ha.set_control("sensor-a", "detector", "high_accuracy")
            assert controls["detector"]["value"] == "high_accuracy" and not controls["calibrate"]
            with pytest.raises(ha_client.HomeAssistantError, match="sensing control"):
                await ha.set_control("sensor-a", "calibrate", None)
            assert sum(call.get("service") == "press" for call in fake.calls) == 1
    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["confirmed", "mode_rejected", "missing_echo"])
@pytest.mark.parametrize("entity", ["mqtt", "mqtt_legacy", "esphome_documented", "esphome_custom"])
def test_ha_panel_raw_path_via_ha(monkeypatch, outcome, entity):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from tools.home_assistant_addon import manager

    async def exercise():
        fake = _PanelHomeAssistantServer()
        source = "wifi_raw" if outcome == "missing_echo" else "ping"
        platform = "mqtt" if entity.startswith("mqtt") else "esphome"
        old_target = "auto" if outcome == "confirmed" else "02:a0:bb:00:00:11"
        fake.uppercase_target = entity != "mqtt_legacy"
        initial = old_target.upper() if fake.uppercase_target and old_target != "auto" else old_target
        fake.inventory = _ha_panel_inventory(platform, source=source, raw_target=initial)
        if platform == "esphome":
            destination = next(e for e in fake.inventory[1] if e["entity_id"].startswith("text."))
            name = "CSI Traffic Target MAC" if entity == "esphome_documented" else "Destinazione"
            destination.update(unique_id=_upstream_unique_id("text", name, "v3"), entity_category="config")
            if entity == "esphome_custom":
                state = next(s for s in fake.inventory[2] if s["entity_id"] == destination["entity_id"])
                state["attributes"] = {"min": 4, "max": 17, "pattern": "^(auto|([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2})$"}
        fake.inventory[0].append({"id": "tv", "name": "TV", "connections": [["mac", "02:ab:cd:00:00:10"]]})
        server_app = web.Application()
        server_app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(server_app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"),
                                         confirmation_timeout=0)
            manager_app = manager.Manager(ha, _MapGenerator())
            manager_app.state["placed"] = ["tv"]
            topo = manager_app.build_map(fake.inventory[0], manager.registry_devices(fake.inventory), {}, {}, None)
            assert topo["choices"]["sensor-a"]["tv"] == ["wifi_raw"]
            path = {"action": "path", "id": "sensor-a", "peer": "tv", "mode": "wifi_raw"}
            if outcome == "missing_echo":
                # The device receives both writes, but HA still shows the old value.
                fake.confirm = False
                with pytest.raises(ValueError, match="Check device settings for Kitchen"):
                    await manager_app.apply(path, topo)
                writes = [c["service_data"] for c in fake.calls if c["type"] == "call_service"]
                assert writes == [{"value": "02:ab:cd:00:00:10"}, {"value": old_target}]
            elif outcome == "mode_rejected":
                # Simulate the select rejecting the second write, after the MAC is saved.
                original = ha.write_entity

                async def reject(connection, entity, expected, **kwargs):
                    if expected == "wifi_raw":
                        raise ha_client.HomeAssistantError("mode rejected")
                    return await original(connection, entity, expected, **kwargs)

                monkeypatch.setattr(ha, "write_entity", reject)
                with pytest.raises(ValueError, match="mode rejected"):
                    await manager_app.apply(path, topo)
                row, = ha_client.build_inventory(*fake.inventory)
                assert (row["fields"]["source"]["value"], row["raw_target"]) == ("ping", old_target)
            else:
                await manager_app.apply(path, topo)
                updated = manager_app.build_map(fake.inventory[0], manager.registry_devices(fake.inventory), {}, {}, None)
                assert {"from": "sensor-a", "to": "tv", "mode": "wifi_raw"} in updated["edges"]
                ap = next(n["id"] for n in updated["nodes"] if n["kind"] == "ap")
                await manager_app.apply(dict(path, peer=ap), updated)
                row, = ha_client.build_inventory(*fake.inventory)
                assert (row["fields"]["source"]["value"], row["raw_target"]) == ("wifi_raw", "auto")

    asyncio.run(exercise())


@pytest.mark.parametrize("outcome", ["confirmed", "missing_echo", "went_offline"])
def test_ha_panel_recovers_raw_destination_while_source_unknown(outcome, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from tools.home_assistant_addon import manager

    async def exercise():
        fake = _PanelHomeAssistantServer()
        peer = "02:ab:cd:00:00:10"
        fake.inventory = _ha_panel_inventory("mqtt", source="unknown", raw_target=peer)
        fake.inventory[0][0].update(model="ESP32-C5", _native_snapshot={"sensing": {"traffic_generator_mode": "wifi_raw"}})
        fake.inventory[0].append({"id": "lamp", "connections": [["mac", peer]]})
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"),
                                         confirmation_timeout=0)
            mgr = manager.Manager(ha, _MapGenerator())
            mgr.state["placed"] = ["lamp"]
            monkeypatch.setattr(manager, "arp_cache", dict)
            try:
                await mgr.map_view()
                await mgr.full_map_ready.wait()
                node = next(n for n in mgr.latest_map["nodes"] if n["id"] == "sensor-a")
                assert node["can_reset_raw_target"] and not node["can_control"]
                action = {"action": "reset_raw_target", "id": node["id"]}
                if outcome == "went_offline":
                    next(s for s in fake.inventory[2] if s["entity_id"] == "select.renamed_source")["state"] = "unavailable"
                fake.confirm = outcome == "confirmed"
                if fake.confirm:
                    updated = await mgr.edit_map(action)
                    assert {"from": node["id"], "to": node["ap"], "mode": "wifi_raw"} in updated["edges"]
                    updated_node = next(n for n in updated["nodes"] if n["id"] == node["id"])
                    assert not updated_node["can_reset_raw_target"] and not updated_node["can_control"]
                else:
                    with pytest.raises(ha_client.HomeAssistantError):
                        await mgr.edit_map(action)
                    assert {"from": node["id"], "to": "lamp", "mode": "wifi_raw"} in mgr.latest_map["edges"]
                writes = [(c["target"]["entity_id"], c["service_data"]) for c in fake.calls if c["type"] == "call_service"]
                assert writes == ([] if outcome == "went_offline" else [("text.renamed_raw_target", {"value": "auto"})])
            finally:
                await mgr.close()

    asyncio.run(exercise())


def test_ha_panel_controls_the_upstream_component_without_refresh():
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        fake.inventory = _upstream_inventory(options=["ping", "dns", "dns_tcp", "external"])
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"),
                                         confirmation_timeout=0)
            await ha.set_source("upstream-a", "external")
            await ha.set_source("upstream-a", "ping")
            writes = [call for call in fake.calls if call["type"] == "call_service"]
            assert [call["target"] for call in writes] == [{"entity_id": "select.living_room_source"}] * 2
            assert [call["service_data"] for call in writes] == [{"option": "external"}, {"option": "ping"}]
    asyncio.run(exercise())


class _MapGenerator:
    def __init__(self):
        self.targets = ["239.255.0.1"]
        self.protocol, self.port, self.rate_pps = "udp", 5555, 100
        self.running, self.error = True, None
        self.icmp_socket_unavailable = False
        self.sent_packets = self.send_errors = self.replies_received = 0

    def stop(self):
        self.running = False

    def start(self):
        self.running = True
        for target in self.targets:
            self.sent_by_target[target] += 1
            self.sent_packets += 1


class _MapHA:
    def __init__(self, platform="esphome", raw_target="auto"):
        from micro_espectre.protocol import _derive_device_id_from_mac

        self.registry = ([], [], [])
        self.sensor_state = {}
        self.identities = {}
        for i, (key, name, chip) in enumerate([("study", "Study", "ESP32-C6"),
                                               ("bed", "Bedroom", "ESP32-C5"),
                                               ("hall", "Hallway", "ESP32-S3")], 1):
            self.identities[key] = _derive_device_id_from_mac(bytes([2, 0, 0, 0, 0, i]))
            devices, entities, states = _ha_panel_inventory(platform, raw_target=raw_target if chip != "ESP32-C6" else None)
            devices[0].update(id=key, name_by_user=name, model=chip, sw_version="3.2.0",
                              configuration_url=f"http://192.168.1.{i}",
                              connections=[["mac", f"02:00:00:00:00:0{i}"]])
            for entity in entities:
                entity["device_id"] = key
            for record in [*entities, *states]:
                record["entity_id"] += "_" + key
            for base, additions in zip(self.registry, (devices, entities, states), strict=True):
                base.extend(additions)
            self.sensor_state[key] = {"traffic_generator_mode": "ping", "traffic_generator_target_mac": "auto",
                                      "csi_traffic_multicast_group": "239.255.0.1"}
        self.registry[0].append({"id": "tv", "name": "Living room TV", "connections": [["mac", "02:00:00:00:00:10"]]})
        self.registry[2].extend([{"entity_id": "device_tracker." + mac[-2:], "state": "home",
                                  "attributes": {"mac": mac, "ap_mac": "02:00:00:00:01:01", "channel": 6}}
                                 for mac in ["02:00:00:00:00:10", "02:00:00:00:00:20"]])

    def connect(self):
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def connection():
            yield self
        return connection()

    async def registry_snapshot(self):
        return self.registry

    async def discovery_snapshot(self, wanted):
        return {}, {}

    async def inventory(self):
        return self.registry

    async def set_source(self, key, mode, *, remember=None):
        previous = self.sensor_state[key]["traffic_generator_mode"]
        if remember and previous != mode:
            remember(partial(self.set_source, key, previous))
        self.sensor_state[key]["traffic_generator_mode"] = mode
        for state in self.registry[2]:
            if state["entity_id"] == "select.renamed_source_" + key:
                state["state"] = mode

    async def set_raw_path(self, key, mode, target, *, remember=None):
        target_state = next(s for s in self.registry[2] if s["entity_id"] == "text.renamed_raw_target_" + key)
        if target_state["state"] == "unavailable":
            raise ha_client.HomeAssistantError("Destination unavailable")
        if remember:
            remember(partial(self.set_raw_path, key, self.sensor_state[key]["traffic_generator_mode"], target_state["state"]))
        target_state["state"] = self.sensor_state[key]["traffic_generator_target_mac"] = target
        await self.set_source(key, mode)

    async def native_snapshot(self, registry_id, identity):
        return {}


def test_ha_panel_encrypts_existing_map_and_device_addresses_on_upgrade(tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    addresses = tmp_path / "device-addresses.json"
    mac = "02:00:00:00:00:20"
    device = "manual:" + mac
    settings = {
        "routing_version": 1, "multicast_group": "239.1.1.1", "imported_group": "239.1.1.1",
        "placed": [device], "manual": {device: {"name": "Radio", "mac": mac, "ip_address": None}},
        "generator": {"mode": "udp-unicast", "protocol": "udp", "members": ["bed"],
                      "targets": ["192.168.1.2"]},
    }
    known = {"tv": {"mac": mac, "ip": "192.168.1.20"}}
    path.write_text(json.dumps(settings))
    addresses.write_text(json.dumps(known))

    assert map_settings.prepare_map(path, {}) == settings
    app = manager.Manager(_MapHA(), _MapGenerator(), path)
    assert app.known_addresses == known
    for file in (path, addresses, tmp_path / "map.key"):
        assert file.stat().st_mode & 0o777 == 0o600
        assert mac not in file.read_text()
    before = path.read_bytes(), addresses.read_bytes()
    assert map_settings.prepare_map(path, {}) == settings
    restored = manager.Manager(_MapHA(), _MapGenerator(), path)
    assert restored.state == settings and restored.known_addresses == known
    assert (path.read_bytes(), addresses.read_bytes()) == before


@pytest.mark.parametrize("damage", ["missing_key", "wrong_key", "invalid_token", "damaged_field", "truncated"])
def test_ha_panel_does_not_replace_unreadable_map_on_restart(tmp_path, damage):
    from cryptography.fernet import Fernet
    from tools.home_assistant_addon import map_settings

    path = tmp_path / "manager.json"
    key = tmp_path / "map.key"
    map_settings.prepare_map(path, {"targets": ["192.168.1.2"]})
    if damage == "missing_key":
        key.unlink()
    elif damage == "wrong_key":
        key.write_bytes(Fernet.generate_key())
    elif damage == "damaged_field":
        path.write_text(json.dumps({"ferneT": json.loads(path.read_text())["fernet"]}))
    elif damage == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    else:
        path.write_text(json.dumps({"fernet": "invalid"}))
    before = {file: file.read_bytes() for file in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="backup"):
        map_settings.prepare_map(path, {})
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == before


@pytest.mark.parametrize("filename, record", [
    ("manager.json", {}),
    ("manager.json", {"generator": {}}),
    ("manager.json", {"routing_version": 1, "placed": []}),
    ("device-addresses.json", {"ferneT": "unrecognized"}),
    ("device-addresses.json", {"tv": {"ip": "192.168.1.20"}}),
])
def test_ha_panel_rejects_unknown_plaintext_before_creating_a_key(tmp_path, filename, record):
    from tools.home_assistant_addon import map_settings

    path = tmp_path / filename
    original = json.dumps(record).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError, match="backup"):
        map_settings.read_state(path)
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == {path: original}


@pytest.mark.parametrize("protocol, second_target", [
    ("udq", "192.168.10.9"),
    ("udp", "192.168.10.x"),
    ("icmp", "0.0.0.0"),
])
def test_ha_panel_preserves_plaintext_map_with_invalid_routing(tmp_path, protocol, second_target):
    from tools.home_assistant_addon import map_settings

    path = tmp_path / "manager.json"
    original = json.dumps({
        "routing_version": 1, "imported_group": "239.1.1.1", "multicast_group": "239.1.1.1",
        "generator": {"mode": protocol + "-unicast", "protocol": protocol, "members": ["bed", "hall"],
                      "targets": ["192.168.10.8", second_target]},
    }).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError, match="backup"):
        map_settings.prepare_map(path, {})
    with pytest.raises(ValueError, match="backup"):
        map_settings.read_state(path)
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == {path: original}


def test_ha_panel_validates_rebuilt_recipients_before_saving_group_override(tmp_path):
    from tools.home_assistant_addon import map_settings

    path = tmp_path / "manager.json"
    original = json.dumps({
        "routing_version": 1, "imported_group": "239.1.1.1", "multicast_group": "239.1.1.1",
        "generator": {"mode": "udp-multicast", "protocol": "udp", "targets": ["239.1.1.1"],
                      "members": [map_settings.GROUP_MEMBER, "ip:127.0.0.1"], "mixed_unicast": ["127.0.0.1"]},
    }).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError):
        map_settings.prepare_map(path, {}, "239.1.1.2")
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == {path: original}


def test_ha_panel_migrates_unconfigured_map_and_empty_address_cache(tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    path.write_text(json.dumps({"placed": ["tv"], "manual": {}, "generator": None}))
    (tmp_path / "device-addresses.json").write_text("{}")
    saved = map_settings.prepare_map(path, {"targets": ["192.168.1.2"]})
    app = manager.Manager(_MapHA(), _MapGenerator(), path)
    assert app.state == saved and app.state["placed"] == ["tv"]
    assert app.generator.targets == ["192.168.1.2"]
    assert app.known_addresses == {}


def test_ha_panel_failed_map_write_preserves_previous_files(tmp_path, monkeypatch):
    from tools.home_assistant_addon import map_settings

    path = tmp_path / "manager.json"
    map_settings.prepare_map(path, {"targets": ["239.1.2.3"]})
    before = {file: file.read_bytes() for file in tmp_path.iterdir()}
    monkeypatch.setattr(map_settings.os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        map_settings.prepare_map(path, {}, "239.1.2.4")
    assert {file: file.read_bytes() for file in tmp_path.iterdir()} == before


def test_ha_panel_migrates_all_addresses_once_and_edits_without_registry(tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    class Offline(_MapHA):
        async def inventory(self):
            raise ha_client.HomeAssistantError("Registry offline")

    path = tmp_path / "manager.json"
    old = {"protocol": "icmp", "targets": ["239.2.3.4", "192.168.10.8", "239.2.3.5"]}
    map_settings.prepare_map(path, old)
    shared = map_settings.prepare_map(path, old, "239.2.3.5")
    assert shared["generator"]["targets"] == ["239.2.3.5", "192.168.10.8"]
    map_settings.prepare_map(path, old)
    app = manager.Manager(Offline(), _MapGenerator(), path)
    assert app.generator.protocol == "icmp" and app.generator.targets == old["targets"]

    async def exercise():
        topo = await app.topology()
        assert {n["ip_address"] for n in topo["nodes"] if n["kind"] == "address"} == set(old["targets"])
        assert len(topo["edges"]) == 3 and topo["inventory_error"]
        await app.apply({"action": "generator", "generator_mode": "udp-multicast"})
        assert app.generator.targets == old["targets"]
        await app.apply({"action": "generator", "generator_mode": "icmp-unicast"})
        assert app.generator.targets == ["192.168.10.8"]
        await app.apply({"action": "add_ip", "address": "192.168.10.9"})
        await app.apply({"action": "remove_ip", "id": "ip:192.168.10.8"})
        assert app.generator.targets == ["192.168.10.9"]
        with pytest.raises(ValueError, match="IPv4"):
            await app.apply({"action": "add_ip", "address": "wrong"})
        await app.apply({"action": "generator", "generator_mode": "icmp-multicast"})
        assert app.generator.targets == ["239.2.3.4"]
        map_settings.prepare_map(path, old, "239.2.3.7")
        restored = manager.Manager(Offline(), _MapGenerator(), path)
        assert restored.generator.targets == ["239.2.3.7"]
        await restored.apply({"action": "remove_ip", "id": "ip:192.168.10.9"})
        map_settings.prepare_map(path, old)
        empty = manager.Manager(Offline(), _MapGenerator(), path)
        assert empty.generator.targets == [] and (await empty.topology())["members"] == []
    asyncio.run(exercise())


def test_ha_panel_migrates_existing_map_before_supervisor_defaults(tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    settings = {"generator": {"mode": "udp-unicast", "protocol": "udp", "members": ["bed"],
                              "targets": ["192.168.1.2"], "base": ["udp", ["239.1.1.1"]]},
                "placed": ["tv"]}
    path.write_text(json.dumps(settings))
    map_settings.prepare_map(path, {"protocol": "icmp", "targets": ["192.168.1.9"]})
    ha = _MapHA()
    app = manager.Manager(ha, _MapGenerator(), path)
    assert app.generator.targets == ["192.168.1.2"] and app.generator.protocol == "udp"
    assert app.group == "239.1.1.1" and app.state["placed"] == ["tv"]
    assert app.state["generator"]["member_ips"] == {"bed": "192.168.1.2"}
    asyncio.run(app.apply({"action": "detach", "id": "bed"}))
    assert app.generator.targets == []


def test_ha_panel_migration_resolves_known_external_ip_and_keeps_unknown(tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    ha = _MapHA()
    path = tmp_path / "manager.json"
    map_settings.prepare_map(path, {"targets": ["192.168.1.1", "192.168.1.99"]})
    app = manager.Manager(ha, _MapGenerator(), path)

    async def exercise():
        await ha.set_source("study", "external")
        topo = await app.topology()
        assert topo["generator_mode"] == "udp-unicast"
        assert topo["members"] == ["study", "ip:192.168.1.99"]
        await app.apply({"action": "detach", "id": "study"})
        assert app.generator.targets == ["192.168.1.99"]
    asyncio.run(exercise())


def test_ha_panel_fresh_map_has_no_recipients(tmp_path):
    from tools.home_assistant_addon import map_settings

    path = tmp_path / "manager.json"
    network = {"port": 6000, "rate_pps": 30, "multicast_ttl": 2, "dscp": 10, "source_ip": "192.168.1.1"}
    state = map_settings.prepare_map(path, network)
    assert state["generator"]["mode"] == "icmp-multicast" and state["generator"]["protocol"] == "icmp"
    assert state["generator"]["targets"] == [] and state["generator"]["members"] == []
    options = traffic_addon.validate_options({**network, "targets": []}, allow_empty=True)
    assert all(options[key] == value for key, value in network.items())
    gen = espectre_traffic_generator.ExternalTrafficGenerator(**options)
    with pytest.raises(ValueError, match="target"):
        gen.start()
    before = path.read_bytes()
    with pytest.raises(ValueError, match="multicast"):
        map_settings.prepare_map(path, {}, "192.168.1.1")
    assert path.read_bytes() == before


@pytest.mark.parametrize(("choice", "protocol", "targets"), [
    ("udp", "udp", ["239.255.0.1"]),
    ("empty", "icmp", []),
])
def test_ha_panel_resolves_missing_legacy_defaults_once(tmp_path, choice, protocol, targets):
    from tools.home_assistant_addon import manager, map_settings

    class Offline(_MapHA):
        async def inventory(self):
            raise ha_client.HomeAssistantError("Registry offline")

    # Supervisor replaces the old defaults on upgrade, leaving the same
    # options as a fresh install if the user never saved any changes.
    path = tmp_path / "manager.json"
    options = {"port": 5555, "rate_pps": 100, "multicast_group": ""}
    map_settings.prepare_map(path, options)
    map_settings.prepare_map(path, options)
    generator = _MapGenerator()
    generator.stop()
    app = manager.Manager(Offline(), generator, path)

    async def exercise():
        try:
            assert (await app.map_view())["routing_choice_pending"]
            assert not generator.running and generator.targets == []
            selected = await app.edit_map({"action": "initial_routing", "choice": choice})
            assert not selected["routing_choice_pending"]
            assert generator.protocol == protocol and generator.targets == targets
            assert generator.running == bool(targets)
            assert generator.sent_packets == len(targets)
            with pytest.raises(ValueError, match="already"):
                await app.edit_map({"action": "initial_routing", "choice": "empty" if targets else "udp"})
            saved = map_settings.prepare_map(path, options)["generator"]
            assert saved["protocol"] == protocol and saved["targets"] == targets
            restarted = manager.Manager(Offline(), _MapGenerator(), path)
            assert not (await restarted.topology())["routing_choice_pending"]
        finally:
            await app.close()

    asyncio.run(exercise())


def test_ha_panel_failed_udp_restore_keeps_choice_until_routing_is_saved(tmp_path, monkeypatch):
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    map_settings.prepare_map(path, {})
    generator = _MapGenerator()
    generator.stop()
    app = manager.Manager(_MapHA(), generator, path)
    restore = {"action": "initial_routing", "choice": "udp"}

    async def exercise():
        before = path.read_bytes()
        with monkeypatch.context() as failed:
            failed.setattr(generator, "start", Mock(side_effect=OSError("Network down")))
            with pytest.raises(ValueError, match="Network down"):
                await app.apply(restore)
        assert path.read_bytes() == before
        assert not generator.running and not generator.targets
        assert (await app.topology())["routing_choice_pending"]
        await app.apply({"action": "add_ip", "address": "239.1.2.3"})
        with pytest.raises(ValueError, match="already"):
            await app.apply(restore)
        assert map_settings.prepare_map(path, {})["generator"]["targets"] == ["239.1.2.3"]

    asyncio.run(exercise())


@pytest.mark.parametrize("targets", [[], ["239.255.0.1"]])
def test_ha_panel_never_offers_default_restore_over_explicit_recipients(tmp_path, targets):
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    map_settings.prepare_map(path, {"protocol": "udp", "targets": targets})
    map_settings.prepare_map(path, {})
    app = manager.Manager(_MapHA(), _MapGenerator(), path)
    assert not asyncio.run(app.topology())["routing_choice_pending"]
    assert app.generator.protocol == "udp" and app.generator.targets == targets


def test_ha_panel_manager_places_addressless_tv_without_offering_raw():
    from tools.home_assistant_addon import manager

    ha = _MapHA()
    devices, entities, _ = ha.registry
    tv = next(d for d in devices if d["id"] == "tv")
    tv.update(connections=[["upnp", "uuid:example"]], model="BRAVIA", manufacturer="Sony")
    entities.append({"device_id": "tv", "entity_id": "media_player.bedroom", "platform": "cast"})
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        topo = await app.topology()
        assert any(n["id"] == "tv" for n in topo["inventory"])
        await app.apply({"action": "add", "id": "tv"})
        topo = await app.topology()
        node = next(n for n in topo["nodes"] if n["id"] == "tv")
        assert node["subtitle"] == "BRAVIA by Sony" and node["mac"] is None
        assert "tv" not in topo["choices"]["bed"]

    asyncio.run(exercise())


@pytest.mark.parametrize(("platform", "sw_version", "project", "required"), [
    ("esphome", "2026.10.2 (Oct 20 2026, 10:00:00)", None, "ESPHome 2026.11"),
    ("esphome", "2026.11.0 (Nov 18 2026, 10:00:00)", None, None),
    ("esphome", "3.0.0 (ESPHome 2026.11.0)", ("francescopace", "espectre"), "ESPectre 3.1"),
    ("esphome", "3.1.0 (ESPHome 2026.10.2)", ("francescopace", "espectre"), None),
    ("esphome", "0.0.0-main (ESPHome 2026.12.0)", ("francescopace", "espectre"), None),
    ("esphome", "1.0.0 (ESPHome 2026.10.2)", ("acme", "hall"), None),
    ("mqtt", "3.0.0", None, "ESPectre 3.1"),
    ("mqtt", "3.1.0", None, None),
])
def test_ha_panel_manager_gates_multicast_ping_on_firmware(platform, sw_version, project, required):
    from tools.home_assistant_addon import manager

    ha = _MapHA(platform)
    hall = next(d for d in ha.registry[0] if d["id"] == "hall")
    hall["sw_version"] = sw_version
    if project:
        hall["manufacturer"], hall["model"] = project
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        topo = await app.topology()
        nodes = {n["id"]: n for n in [*topo["inventory"], *topo["nodes"]]}
        if required:
            with pytest.raises(ValueError, match=f"requires {required} or later"):
                app.generator_settings("icmp-multicast", ["hall"], nodes)
        else:
            assert app.generator_settings("icmp-multicast", ["hall"], nodes)["targets"] == ["239.255.0.1"]
        # Unicast ping reaches older firmware at its own address.
        assert app.generator_settings("icmp-unicast", ["hall"], nodes)["targets"] == ["192.168.1.3"]

    asyncio.run(exercise())


@pytest.mark.parametrize("source", ["cast", "ssdp", "mdns"])
def test_ha_panel_manager_matches_discovery_then_resolves_neighbor(monkeypatch, tmp_path, source):
    from tools.home_assistant_addon import manager

    receiver = "aabb0000-0000-4000-8000-000000000033"
    compact = receiver.replace("-", "")
    ha = _MapHA()
    devices, entities, _ = ha.registry
    tv = next(d for d in devices if d["id"] == "tv")
    tv.update(connections=[["upnp", "uuid:" + receiver]] if source == "ssdp" else [],
              identifiers=[[source, receiver]] if source != "ssdp" else [])
    entities.append({"device_id": "tv", "entity_id": "media_player.tv", "platform": "cast"})
    neighbors = {}
    probes = []
    ip = "192.168.1.33"

    async def lookup(wanted):
        connection = object.__new__(ha_client.Connection)
        connection.events = asyncio.Queue()

        async def subscribe(command):
            if command == "ssdp/subscribe_discovery":
                if source == "ssdp":
                    await connection.events.put({"add": [{"ssdp_usn": "uuid:" + receiver + "::type", "ssdp_st": "type",
                                                         "ssdp_location": "http://" + ip + "/device.xml"}]})
                return
            assert command == "zeroconf/subscribe_discovery"
            if source == "ssdp":
                return
            def record(uuid, addresses):
                return {"name": uuid, "type": "_googlecast._tcp.local." if source == "cast" else "_http._tcp.local.",
                        "properties": {"id": uuid},
                        "ip_addresses": addresses}
            await connection.events.put({"add": [record("other", ["192.168.1.9"]), record(compact, [ip, "fe80::1"])]})
        connection.command = subscribe
        return await connection.discovery_snapshot(wanted)

    async def probe(target):
        probes.append(target)
        neighbors[target] = "02:00:00:00:00:33"

    monkeypatch.setattr(ha, "discovery_snapshot", lookup)
    monkeypatch.setattr(manager, "arp_cache", lambda: neighbors.copy())
    monkeypatch.setattr(manager, "refresh_neighbor", probe)
    app = manager.Manager(ha, _MapGenerator(), tmp_path / "manager.json")

    async def exercise():
        await app.apply({"action": "add", "id": "tv"})
        assert probes == [ip]
        topo = await app.topology()
        node = next(n for n in topo["nodes"] if n["id"] == "tv")
        assert probes == [ip] and node["ip_address"] == ip and node["mac"] == neighbors[ip]
        assert topo["choices"]["bed"]["tv"] == ["wifi_raw"]

        # Neither the advertisement nor the ARP record is guaranteed on the next page load.
        neighbors.clear()
        tv.pop("_network_ip", None)
        async def offline(_wanted):
            return {}, {}
        monkeypatch.setattr(ha, "discovery_snapshot", offline)
        restarted = manager.Manager(ha, _MapGenerator(), tmp_path / "manager.json")
        node = next(n for n in (await restarted.topology())["nodes"] if n["id"] == "tv")
        assert node["ip_address"] is None and node["last_ip"] == ip and node["mac"] == "02:00:00:00:00:33"

    asyncio.run(exercise())


@pytest.mark.parametrize("service,properties,upnp,expected", [
    ("_device-info", {"model": "Xserve"}, [("DS118", "Synology Inc")], "DS118 by Synology Inc"),
    ("_googlecast", {"md": "BRAVIA"}, [("BRAVIA", "Sony")], "BRAVIA by Sony"),
    ("_ipp", {"usb_MDL": "Office", "usb_MFG": "Printer Co"}, [], "Office by Printer Co"),
    ("_http", {"vendor": " Acme "}, [], "Acme"),
    ("_hap", {"md": "Bridge"}, [], "Bridge"),
    ("_device-info", {"model": "Xserve"}, [], "device.local"),
    ("_http", {"model": "Bridge"}, [("Router", "Other")], "Bridge"),
    ("_smb", {}, [("A", "Acme"), ("B", "Acme")], "Acme"),
])
def test_ha_panel_mdns_hardware_subtitles(monkeypatch, service, properties, upnp, expected):
    from tools.home_assistant_addon import manager, network_discovery
    ha = _MapHA()
    ip = "192.168.1.88"
    model, manufacturer = network_discovery.advertised_hardware(service + "._tcp.local.", properties)
    record = {"id": "mdns:device.local", "name": "Device", "subtitle": "device.local",
              "ip_address": ip, "model": model, "manufacturer": manufacturer}
    discovery = SimpleNamespace(devices_on_network=AsyncMock(return_value=[record]))
    monkeypatch.setattr(ha, "discovery_snapshot", AsyncMock(return_value=({}, {ip: upnp})))
    monkeypatch.setattr(manager, "arp_cache", lambda: {ip: "02:00:00:00:00:88"})
    app = manager.Manager(ha, _MapGenerator(), discovery=discovery)
    topo = asyncio.run(app.topology())
    node = next(n for n in topo["inventory"] if n["id"] == record["id"])
    assert node["subtitle"] == expected


@pytest.mark.parametrize("mac,metadata,expected", [
    ("00:11:32:00:00:01", {}, "Synology Incorporated"),
    ("00:11:32:00:00:01", {"manufacturer": "Advertised brand"}, "Advertised brand"),
    ("00:11:32:00:00:01", {"model": "Advertised model"}, "Advertised model"),
    ("02:11:32:00:00:01", {}, "device.local"),
    ("ac:de:48:00:00:01", {}, "device.local"),
    ("00:50:c2:00:00:01", {}, "device.local"),
])
def test_ha_panel_mdns_mac_vendor_fallback(monkeypatch, mac, metadata, expected):
    from tools.home_assistant_addon import manager
    ha = _MapHA()
    ip = "192.168.1.88"
    record = {"id": "mdns:device.local", "name": "Device", "subtitle": "device.local",
              "ip_address": ip, **metadata}
    discovery = SimpleNamespace(devices_on_network=AsyncMock(return_value=[record]))
    monkeypatch.setattr(manager, "arp_cache", lambda: {ip: mac})
    app = manager.Manager(ha, _MapGenerator(), discovery=discovery)
    topo = asyncio.run(app.topology())
    node = next(n for n in topo["inventory"] if n["id"] == record["id"])
    assert node["subtitle"] == expected


def test_ha_panel_network_devices_merge_place_and_survive_restart(monkeypatch, tmp_path):
    from tools.home_assistant_addon import manager

    ha = _MapHA()
    path = tmp_path / "manager.json"
    speaker = {"id": "mdns:speaker.local", "name": "Speaker", "ip_address": "192.168.1.88",
               "subtitle": "speaker.local"}
    mac = "02:00:00:00:00:88"
    monkeypatch.setattr(manager, "arp_cache", lambda: {speaker["ip_address"]: mac})
    discovery = SimpleNamespace(devices_on_network=AsyncMock(return_value=[speaker]))
    app = manager.Manager(ha, _MapGenerator(), path, discovery=discovery)

    async def exercise():
        await app.apply({"action": "add", "id": speaker["id"]})
        topo = await app.topology()
        assert topo["choices"]["bed"][speaker["id"]] == ["wifi_raw"]
        discovery.devices_on_network.return_value = []
        restarted = manager.Manager(ha, _MapGenerator(), path, discovery=discovery)
        node = next(n for n in (await restarted.topology())["nodes"] if n["id"] == speaker["id"])
        assert node["ip_address"] is None and node["last_ip"] == speaker["ip_address"] and node["mac"] == mac
        discovery.devices_on_network.return_value = [speaker]
        ha.registry[0].extend([
            {"id": "ha-speaker", "name": "Kitchen speaker", "connections": [["mac", mac]]},
            {"id": "ha-speaker-ip", "configuration_url": "http://" + speaker["ip_address"]},
            {"id": "no-address-1", "name": "Unknown"}, {"id": "no-address-2", "name": "Unknown"}])
        topo = await restarted.topology()
        shared = [n for n in topo["inventory"] if n.get("mac") == mac or n.get("ip_address") == speaker["ip_address"]]
        node, = shared
        assert node["id"] == "ha-speaker" and node in topo["nodes"]
        assert set(node["aliases"]) == {"ha-speaker", "ha-speaker-ip", speaker["id"]}
        assert sum(n["name"] == "Unknown" for n in topo["inventory"]) == 2
        await restarted.apply({"action": "remove", "id": node["id"]})
        assert not restarted.state["placed"] and not restarted.state["mdns"]

    asyncio.run(exercise())


@pytest.mark.parametrize("source", ["ha", "local", "both", "conflict"])
def test_ha_panel_links_native_mqtt_to_verified_discovery(monkeypatch, source):
    from tools.home_assistant_addon import manager, network_discovery

    ha = _MapHA(platform="mqtt")
    sensor = ha.registry[0][1]
    sensor.pop("configuration_url")
    sensor["connections"] = []
    sensor_id = ha.identities["bed"]
    sensor["identifiers"] = [["mqtt", sensor_id]]
    ip = "192.168.1.22"
    service = "_espectre._tcp.local."
    txt = {"DEVICE_ID": sensor_id, "txtvers": "1", "protovers": "1.0", "transport": "http",
           "path": "/espectre/v1", "frontend": "native"}
    host = "espectre-" + sensor_id + ".local"
    local_record = {"id": "mdns:" + host, "ip_address": ip, "name": host, "subtitle": host,
                    "device_id": network_discovery.advertised_device_id(service, network_discovery.DIRECT_PORT, txt)}
    local = [local_record] if source != "ha" else []
    discovery = SimpleNamespace(devices_on_network=AsyncMock(return_value=local))

    async def lookup(wanted):
        connection = object.__new__(ha_client.Connection)
        connection.command = AsyncMock()
        connection.events = asyncio.Queue()
        if source != "local":
            addr = "192.168.1.24" if source == "conflict" else ip
            connection.events.put_nowait({"add": [{"type": service, "name": host, "port": network_discovery.DIRECT_PORT,
                                                   "properties": txt, "ip_addresses": [addr]}]})
        connection.events.put_nowait(None)
        return await connection.discovery_snapshot(wanted)

    monkeypatch.setattr(ha, "discovery_snapshot", lookup)
    monkeypatch.setattr(manager, "arp_cache", lambda: {ip: "02:00:00:00:00:02"})
    app = manager.Manager(ha, _MapGenerator(), discovery=discovery)
    topo = asyncio.run(app.topology())
    node = next(n for n in topo["nodes"] if n["id"] == "bed")
    if source == "conflict":
        assert node["ip_address"] is None and node["can_target"]
    else:
        assert node["ip_address"] == ip and node["can_target"]
        assert all(n["id"] != local_record["id"] for n in topo["inventory"])


@pytest.mark.parametrize("active", ["esphome", "mqtt"])
def test_ha_panel_uses_active_sensor_for_same_station_and_ap(monkeypatch, active):
    from tools.home_assistant_addon import manager

    ha = _MapHA()
    station = ha.registry[0][1]
    station["connections"] = []
    station["identifiers"] = [["esphome", "020000000099", "extra"], ["esphome", "020000000002"]]
    devices, entities, states = _ha_panel_inventory("mqtt", source="wifi_raw", raw_target="02:00:00:00:00:10")
    devices[0].update(id="native", identifiers=[["mqtt", ha.identities["bed"]]])
    for entity in entities:
        entity["device_id"] = "native"
    for record in [*entities, *states]:
        record["entity_id"] += "_native"
    for existing, extra in zip(ha.registry, (devices, entities, states), strict=True):
        existing.extend(extra)
    stale, live = ("bed", "native") if active == "mqtt" else ("native", "bed")
    for record in ha.registry[2]:
        if record["entity_id"].endswith("_" + stale):
            record["state"] = "unavailable"
    monkeypatch.setattr(manager, "arp_cache", dict)
    app = manager.Manager(ha, _MapGenerator())
    app.state["placed"] = ["tv"]
    app.state["generator"] = {"members": [stale, live], "mode": "icmp-multicast"}
    for quick in (True, False):
        topo = app.build_map(*asyncio.run(app.collect(quick=quick)))
        assert {n["id"] for n in topo["nodes"] if n["kind"] == "sensor"} == {live, "study", "hall"}
        assert [n["id"] for n in topo["nodes"] if n["kind"] == "ap"] == ["ap:02:00:00:00:01:01"]
        assert topo["members"] == [live] and stale not in topo["choices"]
        sensor = next(n for n in topo["nodes"] if n["id"] == live)
        assert sensor["mac"] == "02:00:00:00:00:02" and sensor["can_control"]
        assert not any(n["id"] == stale for n in topo["nodes"])
        if active == "mqtt":
            assert {"from": live, "to": "tv", "mode": "wifi_raw"} in topo["edges"]


@pytest.mark.parametrize("scenario", ["native", "ha_bssid", "different_identity", "offline", "matter", "no_bssid"])
def test_ha_panel_identifies_native_ap_through_ha_and_retained_mqtt(scenario):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from tools.home_assistant_addon import manager

    async def exercise():
        fake = _PanelHomeAssistantServer()
        platform = "matter" if scenario == "matter" else "mqtt"
        fake.inventory = _ha_panel_inventory(platform, raw_target="auto")
        device = fake.inventory[0][0]
        identity = "ab" * 8
        device.update(identifiers=[[platform, identity]], sw_version="HA version",
                      configuration_url="http://192.168.10.5")
        if scenario != "ha_bssid":
            next(s for s in fake.inventory[2] if s["entity_id"] == "sensor.renamed_bssid")["state"] = "unknown"
        base = "custom/location/" + identity + "/"
        fake.retained = {
            base + "health": {"online": scenario != "offline", "uptime_s": 0},
            base + "device": {"device_id": "ff" * 8 if scenario == "different_identity" else identity,
                              "frontend": "native", "firmware": "MQTT version", "chip": "esp32c5"},
            base + "sensing": {"traffic_generator_target_mac": "02:22:33:44:55:66",
                               "csi_traffic_multicast_group": "239.1.1.1", "csi_traffic_udp_port": 6000},
            base + "wifi": {"connected": True, "channel": 11, "band": "2g",
                            "bssid": "" if scenario == "no_bssid" else "02:00:00:00:09:09"},
        }
        server_app = web.Application()
        server_app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(server_app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            topo = await manager.Manager(ha, _MapGenerator()).topology()
            if scenario == "matter":
                assert not any(n["kind"] == "sensor" for n in topo["nodes"])
                assert not any(c["type"].startswith("mqtt/") for c in fake.calls)
                return
            node = next(n for n in topo["nodes"] if n["kind"] == "sensor")
            assert node["firmware"] == "HA version" and node["channel"] == 6 and node["raw_target"] == "auto"
            subscribed = {c["topic"] for c in fake.calls if c["type"] == "mqtt/subscribe"}
            assert subscribed == set(fake.retained)
            if scenario in {"different_identity", "offline"}:
                assert node["uptime"] is None and not node.get("group")
            else:
                assert node["chip"] == "ESP32-C5" and node["uptime"] is None and node["last_reported_uptime"] == 0
                assert (node["group"], node["udp_port"]) == ("239.1.1.1", 6000)
            bssid = {"native": "02:00:00:00:09:09", "ha_bssid": "02:00:00:00:01:01"}.get(scenario)
            assert node["bssid"] == bssid and node["ap"] == "ap:" + (bssid or node["id"])

    asyncio.run(exercise())


def test_ha_panel_mqtt_sensing_recovers_read_only_destination(monkeypatch):
    from tools.home_assistant_addon import manager

    ha = _MapHA("mqtt", raw_target="unavailable")
    ha.registry[0][1]["identifiers"] = [["mqtt", ha.identities["bed"]]]
    monkeypatch.setattr(ha, "native_snapshot", AsyncMock(return_value={
        "sensing": {"traffic_generator_target_mac": "02:00:00:00:00:10"}}))
    app = manager.Manager(ha, _MapGenerator())
    app.state["placed"] = ["tv"]

    async def exercise():
        await ha.set_source("bed", "wifi_raw")
        topo = await app.topology()
        assert {"from": "bed", "to": "tv", "mode": "wifi_raw"} in topo["edges"]
        assert "tv" not in topo["choices"]["bed"]
        await app.apply({"action": "remove", "id": "tv"})
        assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"

    asyncio.run(exercise())


def test_ha_panel_manager_recovers_sensor_ip_from_unique_arp_match(monkeypatch):
    from tools.home_assistant_addon import manager

    ha = _MapHA()
    sensor = next(d for d in ha.registry[0] if d["id"] == "bed")
    sensor.pop("configuration_url")
    mac = sensor["connections"][0][1]
    neighbors = {"192.168.1.30": mac}
    monkeypatch.setattr(manager, "arp_cache", lambda: neighbors)
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        topo = await app.topology()
        node = next(n for n in topo["nodes"] if n["id"] == "bed")
        assert node["ip_address"] == "192.168.1.30"
        assert topo["choices"]["bed"][node["ap"]][0] == "wifi_raw"

        neighbors["192.168.1.31"] = mac
        topo = await app.topology()
        node = next(n for n in topo["nodes"] if n["id"] == "bed")
        assert node["ip_address"] is None
        assert topo["choices"]["bed"][node["ap"]][0] == "wifi_raw"

    asyncio.run(exercise())


@pytest.mark.parametrize(("reported", "expected"), [
    ("36.0", 36), (6.0, 6), ("11", 11), ("36.5", None), (True, None),
    (0, None), ("197", None), ("unknown", None), (None, None),
])
def test_ha_panel_normalizes_wifi_channel(reported, expected):
    from tools.home_assistant_addon import manager

    assert manager.radio_metadata({"channel": reported})["channel"] == expected


@pytest.mark.parametrize(("source", "peer", "mismatch"), [
    ({"channel": 36}, {"band": "2.4 GHz"}, True),
    ({"band": "2.4 GHz"}, {"channel": 36}, True),
    ({"channel": 36}, {"band": "5 GHz"}, False),
    ({"channel": 1}, {"channel": 1, "band": "6 GHz"}, True),
    ({"channel": 6}, {"channel": 11}, True),
    ({"channel": 6}, {}, False),
    ({}, {"band": "5 GHz"}, False),
])
def test_ha_panel_checks_partial_wifi_raw_radio_metadata(source, peer, mismatch):
    from tools.home_assistant_addon import manager

    assert manager.incompatible_channels(source, peer) is mismatch


@pytest.mark.parametrize("platform", ["esphome", "mqtt"])
def test_ha_panel_wifi_raw_follows_the_sensor_when_the_tracker_lags(monkeypatch, platform):
    from tools.home_assistant_addon import manager

    ha = _MapHA(platform)
    _, entities, states = ha.registry
    entities.append({"entity_id": "device_tracker.bed", "device_id": "bed", "platform": "router"})
    states.append({"entity_id": "device_tracker.bed", "state": "home", "attributes": {
        "mac": "02:00:00:00:00:02", "ap_mac": "02:00:00:00:01:01", "band": "2g", "channel": 6}})
    by_id = {s["entity_id"]: s for s in states}
    monkeypatch.setattr(manager, "arp_cache", dict)
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        await app.apply({"action": "path", "id": "bed", "peer": "study", "mode": "wifi_raw"})
        previous = ha.sensor_state["bed"]["traffic_generator_target_mac"]
        by_id["sensor.renamed_bssid_bed"]["state"] = "02:00:00:00:01:02"
        by_id["sensor.renamed_channel_bed"]["state"] = "unknown"
        topo = await app.topology()
        sender = next(n for n in topo["nodes"] if n["id"] == "bed")
        assert sender["ap"] == "ap:02:00:00:00:01:02"
        assert sender["channel"] is None and sender["band"] is None
        by_id["sensor.renamed_channel_bed"]["state"] = "36.0"
        topo = await app.topology()
        sender = next(n for n in topo["nodes"] if n["id"] == "bed")
        assert (sender["channel"], sender["band"]) == (36, "5 GHz")
        assert "study" not in topo["choices"]["bed"]
        assert next(e for e in topo["edges"] if e["from"] == "bed")["channel_mismatch"]
        assert ha.sensor_state["bed"]["traffic_generator_target_mac"] == previous
        await app.apply({"action": "path", "id": "bed", "peer": sender["ap"], "mode": "wifi_raw"})
        assert ha.sensor_state["bed"]["traffic_generator_target_mac"] == "auto"

    asyncio.run(exercise())


def test_ha_panel_manager_unknown_peer_channel_and_registry_links(monkeypatch):
    from tools.home_assistant_addon import manager
    ha = _MapHA()
    devices, _, states = ha.registry
    tv = next(d for d in devices if d["id"] == "tv")
    tv["identifiers"] = [["meross_lan", "b" * 32, "extra"], ["meross_lan", "a" * 32]]
    tracker = next(s for s in states if s["entity_id"] == "device_tracker.10")
    tracker["attributes"] = {"mac": tv["connections"][0][1]}
    devices.append({"id": "router", "connections": [["mac", "02:00:00:00:01:01"]]})
    slug = "local_espectre_traffic_generator"
    devices.append({"id": "addon", "identifiers": [["hassio", "other_" + slug, "extra"], ["hassio", slug]]})
    calls = []

    async def command(kind, **kwargs):
        calls.append((kind, kwargs))
        return {"response": {"response": {"payload": {"debug": {"network": {
            "ssid": "Home AP", "gatewayMac": "02:00:00:00:01:01"}}}}}}

    monkeypatch.setattr(ha, "command", command, raising=False)
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        await app.apply({"action": "add", "id": "tv"})
        topo = await app.topology()
        nodes = {n["id"]: n for n in topo["nodes"]}
        assert nodes["tv"]["ssid"] == "Home AP" and not nodes["tv"]["bssid"] and not nodes["tv"]["channel"]
        assert nodes["tv"]["ha_device_id"] == "tv" and nodes["bed"]["ha_device_id"] == "bed"
        assert nodes[nodes["bed"]["ap"]]["ha_device_id"] == "router"
        assert nodes["ha"]["addon_devices"] == {slug: "addon"}
        assert topo["choices"]["bed"]["tv"] == ["wifi_raw"] and "tv" not in topo["choices"]["study"]
        await app.apply({"action": "path", "id": "bed", "peer": "tv"})
        assert ha.sensor_state["bed"]["traffic_generator_target_mac"] == tv["connections"][0][1]
        tracker["attributes"].update(channel=11, bssid="02:00:00:00:01:01")
        topo = await app.topology()
        assert "tv" not in topo["choices"]["bed"]
        assert next(e for e in topo["edges"] if e["from"] == "bed")["channel_mismatch"]
        with pytest.raises(ValueError, match="compatible"):
            await app.apply({"action": "path", "id": "bed", "peer": "tv"})
        assert len(calls) == 1 and calls[0][1]["service_data"]["method"] == "GET"
        assert calls[0][1]["service_data"]["device_id"] == "a" * 32

    asyncio.run(exercise())


def test_ha_panel_manager_peer_paths_and_restore(monkeypatch, tmp_path):
    from tools.home_assistant_addon import manager
    ha, generator = _MapHA(), _MapGenerator()
    monkeypatch.setattr(manager, "arp_cache", lambda: {"192.168.1.20": "02:00:00:00:00:20"})
    path = tmp_path / "manager.json"
    app = manager.Manager(ha, generator, path)

    async def exercise():
        await app.apply({"action": "add", "id": "tv"})
        await app.apply({"action": "manual", "name": "Radio", "address": "192.168.1.20"})
        for key in ("hall", "bed"):
            await app.apply({"action": "path", "id": key, "peer": "tv"})
        topo = await app.topology()
        assert {e["from"] for e in topo["edges"] if e["to"] == "tv"} == {"hall", "bed"}
        assert "tv" not in topo["choices"]["study"]
        with pytest.raises(ValueError, match="compatible"):
            await app.apply({"action": "path", "id": "study", "peer": "tv"})
        radio = next(n["id"] for n in topo["nodes"] if n["name"] == "Radio")
        await app.apply({"action": "path", "id": "hall", "peer": radio})
        await app.apply({"action": "path", "id": "bed", "peer": "study"})
        assert ha.sensor_state["study"]["traffic_generator_mode"] == "external"
        await app.apply({"action": "path", "id": "bed", "peer": "ha"})
        assert ha.sensor_state["study"]["traffic_generator_mode"] == "ping"
        await app.apply({"action": "path", "id": "study", "peer": "ha"})
        await app.apply({"action": "generator", "generator_mode": "icmp-unicast"})
        assert generator.targets == ["192.168.1.2", "192.168.1.1"]
        assert generator.protocol == "icmp"
        restored = manager.Manager(ha, _MapGenerator(), path)
        topo = await restored.topology()
        assert topo["generator_mode"] == "icmp-unicast" and topo["members"] == ["bed", "study"]
        assert {"from": "hall", "to": radio, "mode": "wifi_raw"} in topo["edges"]
        await app.apply({"action": "generator", "generator_mode": "udp-multicast"})
        assert generator.targets == ["239.255.0.1"]
        for key in ("bed", "study"):
            await app.apply({"action": "detach", "id": key})
        assert not generator.running and generator.targets == []
        await app.apply({"action": "remove", "id": radio})
        assert ha.sensor_state["hall"]["traffic_generator_mode"] == "ping"
        assert radio not in app.state["manual"]
    asyncio.run(exercise())


@pytest.mark.parametrize("new_sender", ["bed", "hall"])
def test_ha_panel_manager_preserves_raw_path_until_receiver_returns(monkeypatch, tmp_path, new_sender):
    from tools.home_assistant_addon import manager

    monkeypatch.setattr(manager, "arp_cache", dict)
    ha = _MapHA()
    path = tmp_path / "manager.json"
    app = manager.Manager(ha, _MapGenerator(), path)

    async def exercise():
        await app.apply({"action": "generator", "generator_mode": "udp-unicast"})
        await app.apply({"action": "path", "id": "bed", "peer": "study"})
        original = path.read_bytes()
        source = next(s for s in ha.registry[2] if s["entity_id"] == "select.renamed_source_study")
        source["state"] = "unavailable"
        monkeypatch.setattr(ha, "set_source", AsyncMock(wraps=ha.set_source))
        monkeypatch.setattr(ha, "set_raw_path", AsyncMock(wraps=ha.set_raw_path))
        try:
            view = await app.map_view()
            ap = next(n["ap"] for n in view["nodes"] if n["id"] == "bed")
            edit = {"action": "path", "id": new_sender, "peer": ap if new_sender == "bed" else "bed"}
            with pytest.raises(ValueError, match="Study"):
                await app.edit_map(edit)
            ha.set_source.assert_not_awaited()
            ha.set_raw_path.assert_not_awaited()
            assert path.read_bytes() == original
        finally:
            await app.close()

        source["state"] = "external"
        reopened = manager.Manager(ha, _MapGenerator(), path)
        try:
            assert {"from": "bed", "to": "study", "mode": "wifi_raw"} in (await reopened.map_view())["edges"]
            updated = await reopened.edit_map(edit)
            assert ha.sensor_state["study"]["traffic_generator_mode"] == "ping"
            assert {"from": new_sender, "to": edit["peer"], "mode": "wifi_raw"} in updated["edges"]
        finally:
            await reopened.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("destination", ["missing", "disabled", "unavailable"])
@pytest.mark.parametrize("new_sender", ["bed", "hall"])
def test_ha_panel_manager_preserves_raw_path_without_destination(monkeypatch, tmp_path, destination, new_sender):
    from tools.home_assistant_addon import manager

    monkeypatch.setattr(manager, "arp_cache", dict)
    ha, generator = _MapHA(), _MapGenerator()
    path = tmp_path / "manager.json"
    app = manager.Manager(ha, generator, path)

    async def exercise():
        await app.apply({"action": "generator", "generator_mode": "udp-unicast"})
        await app.apply({"action": "path", "id": "bed", "peer": "study"})
        entity_id = "text.renamed_raw_target_bed"
        entity = next(e for e in ha.registry[1] if e["entity_id"] == entity_id)
        if destination == "missing":
            ha.registry[1].remove(entity)
        elif destination == "disabled":
            entity["disabled_by"] = "user"
        else:
            next(s for s in ha.registry[2] if s["entity_id"] == entity_id)["state"] = "unavailable"
        try:
            await app.map_view()
            await app.full_map_ready.wait()
            ap = next(n["ap"] for n in app.latest_map["nodes"] if n["id"] == "bed")
            await app.edit_map({"action": "path", "id": "hall", "peer": ap, "mode": "dns"})
            assert ha.sensor_state["hall"]["traffic_generator_mode"] == "dns"
            original = path.read_bytes()
            monkeypatch.setattr(ha, "set_source", AsyncMock(wraps=ha.set_source))
            monkeypatch.setattr(ha, "set_raw_path", AsyncMock(wraps=ha.set_raw_path))
            with pytest.raises(ValueError, match="Bedroom"):
                await app.edit_map({"action": "path", "id": new_sender, "peer": ap if new_sender == "bed" else "bed"})
            ha.set_source.assert_not_awaited()
            ha.set_raw_path.assert_not_awaited()
            assert path.read_bytes() == original
            assert not generator.targets
        finally:
            await app.close()

    asyncio.run(exercise())


def test_ha_panel_manager_switches_ap_only_raw_with_generator_receiver(monkeypatch):
    from tools.home_assistant_addon import manager

    monkeypatch.setattr(manager, "arp_cache", dict)
    ha, generator = _MapHA(raw_target=None), _MapGenerator()
    app = manager.Manager(ha, generator)

    async def exercise():
        await ha.set_source("bed", "wifi_raw")
        await app.apply({"action": "generator", "generator_mode": "udp-unicast"})
        await app.apply({"action": "path", "id": "study", "peer": "ha"})
        ap = next(n["ap"] for n in (await app.topology())["nodes"] if n["id"] == "bed")
        await app.apply({"action": "path", "id": "bed", "peer": ap, "mode": "ping"})
        assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
        assert generator.targets == ["192.168.1.1"]

    asyncio.run(exercise())


@pytest.mark.parametrize("replace_sender", [False, True])
def test_ha_panel_path_uses_live_modes_and_rolls_back_live_state(replace_sender):
    from tools.home_assistant_addon import manager

    ha = _MapHA()
    app = manager.Manager(ha, _MapGenerator())

    async def exercise():
        await ha.set_source("study", "external")
        try:
            await app.map_view()
            await app.full_map_ready.wait()
            await ha.set_source("study", "dns")
            path = {"action": "path", "id": "bed", "peer": "study"}
            if replace_sender:
                next(s for s in ha.registry[2] if s["entity_id"] == "text.renamed_raw_target_bed")["state"] = "unavailable"
                with pytest.raises(ValueError, match="Destination unavailable"):
                    await app.edit_map(path)
                assert ha.sensor_state["study"]["traffic_generator_mode"] == "dns"
                assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
            else:
                topo = await app.edit_map(path)
                assert ha.sensor_state["study"]["traffic_generator_mode"] == "external"
                assert {"from": "bed", "to": "study", "mode": "wifi_raw"} in topo["edges"]
        finally:
            await app.close()
    asyncio.run(exercise())


def test_ha_panel_rejects_partially_sending_generator(monkeypatch, tmp_path):
    from tools.home_assistant_addon import manager

    ha, generator = _MapHA(), _MapGenerator()
    app = manager.Manager(ha, generator, tmp_path / "manager.json")
    first = "192.168.1.2"

    def send_only_to_first():
        generator.running = True
        generator.sent_by_target[first] += 1
        generator.sent_packets += 1

    async def exercise():
        await app.apply({"action": "generator", "generator_mode": "udp-unicast"})
        await app.apply({"action": "path", "id": "bed", "peer": "ha"})
        previous = app.path.read_bytes()
        monkeypatch.setattr(generator, "start", send_only_to_first)
        with pytest.raises(ValueError, match=r"192\.168\.1\.3"):
            await app.apply({"action": "path", "id": "hall", "peer": "ha"})
        assert generator.targets == [first] and generator.running
        assert ha.sensor_state["hall"]["traffic_generator_mode"] == "ping"
        assert app.path.read_bytes() == previous

    asyncio.run(exercise())


def test_ha_panel_manager_rolls_back_receiver_on_unconfirmed_sender(monkeypatch, tmp_path):
    from tools.home_assistant_addon import manager
    ha = _MapHA()

    monkeypatch.setattr(ha, "set_raw_path", AsyncMock(side_effect=ha_client.HomeAssistantError("Device busy")))
    app = manager.Manager(ha, _MapGenerator(), tmp_path / "manager.json")
    with pytest.raises(ValueError, match="Device busy"):
        asyncio.run(app.apply({"action": "path", "id": "hall", "peer": "study"}))
    assert all(state["traffic_generator_mode"] == "ping" for state in ha.sensor_state.values())
    assert not app.path.exists()


def test_ha_panel_map_ignores_unsupported_registry_entries(monkeypatch):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha = _MapHA()
        devices = ha.registry[0]
        devices.append({"id": "bridge", "disabled_by": "config_entry",
                        "identifiers": [["homekit", "ab" * 16, "homekit.bridge"]]})
        tv = next(d for d in devices if d["id"] == "tv")
        uuid, mac = "cd" * 16, "02:00:00:00:00:33"
        tv["identifiers"] = [["other", "ef" * 16, "extra"], ["cast", uuid]]
        tv["connections"] = [["mac"], ["mac", mac]]
        release = asyncio.Event()
        requested = set()

        async def discovery(wanted):
            requested.update(wanted)
            await release.wait()
            return {uuid: {"192.168.1.33"}}, {}

        monkeypatch.setattr(ha, "discovery_snapshot", discovery)
        monkeypatch.setattr(manager, "arp_cache", lambda: {})
        app = manager.Manager(ha, _MapGenerator())
        app.state["placed"] = ["tv"]
        try:
            async with asyncio.timeout(2):
                preview = await app.map_view()
                release.set()
                await app.full_map_ready.wait()
                updated = await app.map_view()
                assert preview["enriching"] and not updated["enriching"]
                for view in (preview, updated):
                    assert not view["inventory_error"]
                    assert {n["id"] for n in view["nodes"] if n["kind"] == "sensor"} == set(ha.sensor_state)
                assert requested == {uuid, mac.replace(":", "")}
                tv_node = next(n for n in updated["nodes"] if n["id"] == "tv")
                assert tv_node["ip_address"] == "192.168.1.33" and tv_node["mac"] == mac
        finally:
            await app.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("platform", ["mqtt", "esphome"])
def test_ha_panel_band_change_locks_only_its_sensor_and_refreshes_raw_path(monkeypatch, platform):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha = _MapHA(platform, raw_target="02:00:00:00:00:10")
        _, band = _add_band_select(ha.registry, platform, "bed")
        await ha.set_source("bed", "wifi_raw")
        monkeypatch.setattr(manager, "arp_cache", lambda: {})
        app = manager.Manager(ha, _MapGenerator())
        app.state["placed"] = ["tv"]
        release = asyncio.Event()
        started = asyncio.Event()

        async def change(node, value):
            started.set()
            await release.wait()
            assert (node["id"], value) == ("bed", "5 GHz")
            band["state"] = value
            if platform == "mqtt":
                band["attributes"].update(band_change_id=5, band_change_result="applied", band_policy="5g",
                                          band="5g", channel=44, bssid="02:00:00:00:01:99")
            for item in ha.registry[2]:
                if item["entity_id"] == "sensor.renamed_channel_bed":
                    item["state"] = "44"
                if item["entity_id"] == "sensor.renamed_bssid_bed":
                    item["state"] = "02:00:00:00:01:99"
                if item["entity_id"] == "sensor.renamed_occupancy_bed":
                    item["state"] = "1"
            return value
        ha.change_band = change

        def sensor(view):
            return next(n for n in view["nodes"] if n["id"] == "bed")
        try:
            async with asyncio.timeout(3):
                await app.map_view()
                await app.full_map_ready.wait()
                action = {"action": "sensing", "id": "bed", "setting": "wifi_band_mode", "value": "5 GHz"}
                unchanged = await app.edit_map({**action, "value": "Auto"})
                assert not app.band_tasks and sensor(unchanged)["can_control"]
                await app.edit_map(action)
                await started.wait()
                pending = await app.map_view()
                assert not sensor(pending)["can_control"]
                assert sensor(pending)["band_change"] == {"status": "reconnecting", "requested": "5 GHz"}
                assert next(n for n in pending["nodes"] if n["id"] == "study")["can_control"]
                for other in (action, {**action, "setting": "detector", "value": "high_accuracy"},
                              {"action": "path", "id": "hall", "peer": "bed", "mode": "wifi_raw"}):
                    with pytest.raises(ValueError, match="reconnecting"):
                        await app.edit_map(other)
                release.set()
                await app.band_tasks["bed"]
                while (view := await app.map_view()).get("enriching"):
                    await asyncio.sleep(0)
                row = sensor(view)
                assert row["band_change"] == {"status": "reconnected", "requested": "5 GHz", "selected": "5 GHz"}
                assert row["band"] == "5 GHz" and row["channel"] == 44
                assert row["ap"] == "ap:02:00:00:00:01:99"
                assert row["raw_target"] == "02:00:00:00:00:10"
                assert row["fields"]["occupancy"]["value"] == 1
                assert any(e.get("channel_mismatch") and e["from"] == "bed" for e in view["edges"])
                assert "wifi_raw" in view["choices"]["bed"][row["ap"]]
        finally:
            await app.close()
    asyncio.run(exercise())


@pytest.mark.parametrize("platform", ["mqtt", "esphome"])
def test_ha_panel_band_timeout_is_the_same_for_both_integrations(monkeypatch, platform):
    from tools.home_assistant_addon import manager

    async def exercise():
        loop = asyncio.get_running_loop()
        now = loop.time()
        monkeypatch.setattr(loop, "time", lambda: now)
        inventory = _ha_panel_inventory(platform)
        _, band = _add_band_select(inventory, platform)
        row, = manager.registry_devices(inventory)
        started = asyncio.Event()

        async def change(node, requested):
            started.set()
            await asyncio.Event().wait()

        ha = SimpleNamespace(change_band=AsyncMock(side_effect=change))
        app = manager.Manager(ha, _MapGenerator())
        app.latest_map = {"nodes": [row], "inventory_error": None}
        app.map_inputs = (inventory[0], [row], {}, {}, None)
        await app.edit_sensing({"action": "sensing", "id": row["id"], "setting": "wifi_band_mode", "value": "5 GHz"})
        await started.wait()
        task = app.band_tasks[row["id"]]
        app.latest_map["nodes"] = []  # HA may temporarily omit this sensor while the radio reconnects.
        now += 89
        await asyncio.sleep(0)
        pending = app.with_band_changes()["nodes"][0]["band_change"]
        assert pending == {"status": "reconnecting", "requested": "5 GHz"}
        now += 1
        await task
        assert app.with_band_changes()["nodes"][0]["band_change"]["status"] == "timeout"
        assert ha.change_band.await_count == 1
        if platform == "mqtt":
            band["attributes"].update(band_change_id=5, band_change_result="rolled_back")
            app.latest_map["nodes"] = manager.registry_devices(inventory)
            # A late snapshot updates the live control, without reinterpreting a timed-out request.
            sensor = app.with_band_changes()["nodes"][0]
            assert sensor["band_change"]["status"] == "timeout"
            assert sensor["band_control"]["value"] == "Auto"
        await app.close()

    asyncio.run(exercise())


def test_ha_panel_map_loads_while_shared_address_discovery_is_pending(monkeypatch):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha = _MapHA()
        tv = next(d for d in ha.registry[0] if d["id"] == "tv")
        uuid = "ab" * 16
        tv.update(identifiers=[["cast", uuid]], connections=[])
        ha.registry[1].append({"entity_id": "media_player.tv", "device_id": "tv"})
        ha.registry[2].append({"entity_id": "media_player.tv", "state": "unavailable"})
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def discovery(wanted):
            calls.append(wanted)
            started.set()
            await release.wait()
            return {uuid: {"192.168.1.33"}}, {}

        monkeypatch.setattr(ha, "discovery_snapshot", discovery)
        monkeypatch.setattr(manager, "arp_cache", lambda: {"192.168.1.33": "02:00:00:00:00:33"})
        app = manager.Manager(ha, _MapGenerator())
        try:
            async with asyncio.timeout(2):
                first, second = await asyncio.gather(app.map_view(), app.map_view())
                await started.wait()
                assert first is second and first["enriching"]
                node = next(n for n in first["inventory"] if n["id"] == "tv")
                assert node["unavailable"] and node["ip_address"] is None
                assert await app.map_view() is first
                release.set()
                await app.full_map_ready.wait()
                updated = await app.map_view()
                node = next(n for n in updated["inventory"] if n["id"] == "tv")
                assert node["ip_address"] == "192.168.1.33" and node["mac"] == "02:00:00:00:00:33"
                assert not updated.get("enriching") and calls == [{uuid}]
        finally:
            await app.close()

    asyncio.run(exercise())


def test_ha_panel_idle_map_stops_discovery_and_reopens_with_fresh_inventory(monkeypatch):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha, generator = _MapHA(), _MapGenerator()
        discovery = SimpleNamespace(devices_on_network=AsyncMock(return_value=[]))
        app = manager.Manager(ha, generator, discovery=discovery)
        monkeypatch.setattr(manager, "MAP_REFRESH_SECONDS", 0)
        try:
            async with asyncio.timeout(2):
                await app.map_view()
                await app.refresh_task
                assert discovery.devices_on_network.await_count == 1
                assert generator.running and generator.targets == ["239.255.0.1"]
                await ha.set_source("bed", "external")
                reopened = await app.map_view()
                assert next(n for n in reopened["nodes"] if n["id"] == "bed")["mode"] == "external"
                await app.refresh_task
                assert discovery.devices_on_network.await_count == 2
        finally:
            await app.close()

    asyncio.run(exercise())


def test_ha_panel_rechecks_imported_recipients_before_protocol_change_after_idle(monkeypatch, tmp_path):
    from tools.home_assistant_addon import manager, map_settings

    async def exercise():
        ha, generator = _MapHA(), _MapGenerator()
        group = next(s for s in ha.registry[2] if s["entity_id"] == "sensor.renamed_group_bed")
        group["state"] = "239.1.2.3"
        preview = copy.deepcopy(ha.registry)
        next(d for d in preview[0] if d["id"] == "bed").pop("configuration_url")
        monkeypatch.setattr(ha, "registry_snapshot", AsyncMock(return_value=preview))
        monkeypatch.setattr(manager, "arp_cache", lambda: {})
        path = tmp_path / "manager.json"
        map_settings.prepare_map(path, {"protocol": "icmp", "targets": ["192.168.1.2"]})
        app = manager.Manager(ha, generator, path)
        release = asyncio.Event()

        async def inventory():
            await release.wait()
            return ha.registry

        try:
            async with asyncio.timeout(2):
                with monkeypatch.context() as idle:
                    idle.setattr(manager, "MAP_REFRESH_SECONDS", 0)
                    await app.map_view()
                    await app.refresh_task
                monkeypatch.setattr(ha, "inventory", inventory)
                reopened = await app.map_view()
                assert reopened["members"] == ["ip:192.168.1.2"]
                asyncio.get_running_loop().call_soon(release.set)
                with pytest.raises(ValueError, match="different multicast group"):
                    await app.edit_map({"action": "generator", "generator_mode": "icmp-multicast"})
                assert (await app.map_view())["members"] == ["bed"]
                assert generator.running and generator.targets == ["192.168.1.2"]
                assert app.state["generator"]["mode"] == "icmp-unicast"
        finally:
            await app.close()

    asyncio.run(exercise())


def test_ha_panel_sensing_edits_use_available_ha_controls(monkeypatch):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha = _MapHA()
        detector = next(s for s in ha.registry[2] if s["entity_id"] == "select.renamed_detector_bed")
        detector["state"] = "unavailable"
        controls = {"csi_sample_spacing": {"value": "distinct", "options": ["distinct", "half_slot"]}}
        write = AsyncMock(return_value=controls)
        monkeypatch.setattr(ha, "set_control", write, raising=False)
        app = manager.Manager(ha, _MapGenerator())
        try:
            topo = await app.edit_map({"action": "sensing", "id": "bed", "setting": "csi_sample_spacing", "value": "distinct"})
            assert next(n for n in topo["nodes"] if n["id"] == "bed")["sensing_controls"] == controls
            with pytest.raises(ValueError):
                await app.edit_map({"action": "sensing", "id": "bed", "setting": "detector", "value": "high_accuracy"})
            write.assert_awaited_once_with("bed", "csi_sample_spacing", "distinct")
        finally:
            await app.close()
    asyncio.run(exercise())


def test_ha_panel_edits_finish_during_discovery_and_preserve_confirmed_paths(monkeypatch):
    from tools.home_assistant_addon import manager

    async def exercise():
        ha = _MapHA()
        app = manager.Manager(ha, _MapGenerator())
        pending, release = asyncio.Event(), asyncio.Event()
        try:
            async with asyncio.timeout(3):
                await app.map_view()
                await app.full_map_ready.wait()
                await app.close()
                collect = app.collect
                calls = 0

                async def delayed(**kwargs):
                    nonlocal calls
                    snapshot = await collect(**kwargs)
                    calls += 1
                    if calls == 1:
                        pending.set()
                        await release.wait()
                    return snapshot

                monkeypatch.setattr(app, "collect", delayed)
                await app.map_view()
                await pending.wait()
                added = await app.edit_map({"action": "add", "id": "tv"})
                assert "tv" in added["choices"]["bed"]
                removed = await app.edit_map({"action": "remove", "id": "tv"})
                assert all(n["id"] != "tv" for n in removed["nodes"])
                await app.edit_map({"action": "add", "id": "tv"})
                linked = await app.edit_map({"action": "path", "id": "bed", "peer": "tv"})
                edge = {"from": "bed", "to": "tv", "mode": "wifi_raw"}
                assert edge in linked["edges"] and linked is await app.map_view()
                assert ha.sensor_state["bed"]["traffic_generator_mode"] == "wifi_raw"
                assert calls == 1
                release.set()
                while await app.map_view() is linked:
                    await asyncio.sleep(0)
                assert edge in (await app.map_view())["edges"]
                removed = await app.edit_map({"action": "remove", "id": "tv"})
                assert edge not in removed["edges"]
                assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
        finally:
            await app.close()

    asyncio.run(exercise())


_DASHBOARD_DEVICE_ID = "a1b2c3d4" * 4
_DASHBOARD_PATH = f"espectre-{_DASHBOARD_DEVICE_ID}"


def _dashboard_sensor() -> _PanelHomeAssistantServer:
    fake = _PanelHomeAssistantServer()
    devices, entities, _ = fake.inventory
    devices[0]["id"] = _DASHBOARD_DEVICE_ID
    for entity in entities:
        entity["device_id"] = _DASHBOARD_DEVICE_ID
    return fake


def _add_dashboard_entity(fake: _PanelHomeAssistantServer, entity_id: str, name: str, **attributes: object) -> None:
    _, entities, states = fake.inventory
    unique_id = _upstream_unique_id(entity_id.split(".")[0], name, "legacy")
    entities.append({"entity_id": entity_id, "device_id": _DASHBOARD_DEVICE_ID, "platform": "esphome",
                     "unique_id": unique_id})
    states.append({"entity_id": entity_id, "state": "unknown", "attributes": attributes})


def _request_dashboard(fake: _PanelHomeAssistantServer, expected: int = 200) -> dict:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    async def exercise() -> dict:
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            manager = panel.create_app(ha, _MapGenerator(), allowed_peer="127.0.0.1")
            async with TestClient(TestServer(manager)) as client:
                headers = {"X-ESPectre-CSRF": (await (await client.get("/api/status")).json())["csrf"]}
                payload = {"action": "create_dashboard", "id": _DASHBOARD_DEVICE_ID}
                response = await client.post("/api/map", json=payload, headers=headers)
                assert response.status == expected
                assert not any(c["type"] == "call_service" for c in fake.calls)
                return await response.json()

    return asyncio.run(exercise())


def test_ha_panel_dashboard_matches_example_and_preserves_edits() -> None:
    from pathlib import Path

    import yaml

    fake = _dashboard_sensor()
    _, entities, states = fake.inventory
    del entities[1:], states[1:]  # Keep the existing traffic source select.
    source = Path(panel.__file__).with_name("home-assistant-dashboard.yaml")
    example = yaml.safe_load(source.read_text(encoding="utf-8"))
    for section in example["views"][0]["sections"]:
        for card in section["cards"]:
            for row in card.get("entities", [card]):
                eid = row["entity"]
                if not any(item["entity_id"] == eid for item in entities):
                    _add_dashboard_entity(fake, eid, eid.split(".espectre_")[1])

    assert _request_dashboard(fake)["dashboard"] == {"url_path": _DASHBOARD_PATH, "created": True}
    dashboard, = fake.dashboards
    assert dashboard["show_in_sidebar"] and dashboard["require_admin"] and dashboard["mode"] == "storage"
    assert fake.dashboard_config == example
    assert [c["type"] for c in fake.calls if c["type"].startswith("lovelace/")] == [
        "lovelace/dashboards/list", "lovelace/dashboards/create", "lovelace/config/save", "lovelace/config"]

    view = fake.dashboard_config["views"][0]
    view["title"] = "Custom"
    view["sections"][0]["cards"].append({"type": "tile", "entity": "light.desk"})
    fake.calls.clear()
    assert _request_dashboard(fake)["dashboard"] == {"url_path": _DASHBOARD_PATH, "created": False}
    assert [c["type"] for c in fake.calls if c["type"].startswith("lovelace/")] == [
        "lovelace/dashboards/list", "lovelace/config"]


def test_ha_panel_dashboard_resolves_renamed_native_entities_on_one_device() -> None:
    fake = _dashboard_sensor()
    _, entities, _ = fake.inventory
    _add_dashboard_entity(fake, "binary_sensor.rilevamento", "Movimento", device_class="motion")
    _add_dashboard_entity(fake, "number.soglia", "Threshold", min=0, max=1, step=0.009999999776)
    _add_dashboard_entity(fake, "sensor.other_csi_admitted_rate", "CSI Admitted Rate")
    entities[-1]["device_id"] = "b" * 32
    _add_dashboard_entity(fake, "sensor.alt_channel", "WiFi Channel")
    _add_dashboard_entity(fake, "button.refresh_diagnostics", "Restart")
    next(e for e in entities if e["entity_id"] == "button.renamed_refresh")["disabled_by"] = "user"

    _request_dashboard(fake)
    sections = fake.dashboard_config["views"][0]["sections"]
    motion, movement, graph = sections[0]["cards"]
    assert motion["entity"] == "binary_sensor.rilevamento"
    assert movement["entity"] == "sensor.renamed_movement"
    assert [row["entity"] for row in graph["entities"]] == ["sensor.renamed_movement", "number.soglia"]
    controls, diagnostics = sections[1]["cards"]
    assert [row["entity"] for row in controls["entities"]] == [
        "select.renamed_detector", "number.soglia", "button.renamed_calibrate", "binary_sensor.renamed_calibrating"]
    assert [row["entity"] for row in diagnostics["entities"]] == [
        "sensor.renamed_generator", "sensor.renamed_traffic", "sensor.renamed_traffic_rx",
        "sensor.renamed_accepted", "sensor.renamed_rssi"]


@pytest.mark.parametrize("mismatch", ["none", "foreign_id", "ambiguous", "missing", "foreign_source"])
def test_ha_panel_dashboard_native_mqtt_discovery(mismatch: str) -> None:
    fake = _dashboard_sensor()
    devices, entities, states = fake.inventory
    native_id = "0123456789abcdef"
    devices[0]["identifiers"] = [["mqtt", native_id]]
    del entities[1:], states[1:]
    entities[0].update(platform="mqtt", unique_id=f"native_{native_id}_csi_traffic_source")
    if mismatch == "foreign_id":
        devices[0]["identifiers"] = [["mqtt", "a" * 16]]
    elif mismatch == "ambiguous":
        devices[0]["identifiers"].append(["mqtt", "b" * 16])
    elif mismatch == "missing":
        devices[0]["identifiers"].clear()
    elif mismatch == "foreign_source":
        entities[0]["unique_id"] = "native_1234567890abcdef_csi_traffic_source"

    for eid, suffix in (("binary_sensor.motion", "motion_detected"), ("sensor.score", "movement_score"),
                        ("number.limit", "threshold"), ("sensor.accepted", "csi_accepted_rate"),
                        ("sensor.admitted", "csi_admitted_rate"), ("button.update", "refresh_diagnostics")):
        entities.append({"entity_id": eid, "platform": "mqtt", "device_id": _DASHBOARD_DEVICE_ID,
                         "unique_id": f"native_{native_id}_{suffix}"})
        states.append({"entity_id": eid, "state": "unknown", "attributes": {}})
    # A name collision from another publisher on the same registry device is not a valid control.
    entities.append({"entity_id": "button.recalibrate", "platform": "mqtt", "device_id": _DASHBOARD_DEVICE_ID,
                     "unique_id": "native_1234567890abcdef_recalibrate"})
    states.append({"entity_id": "button.recalibrate", "state": "unknown"})
    if mismatch != "none":
        _request_dashboard(fake, 400)
        assert not fake.dashboards
        return
    _request_dashboard(fake)
    first, second = fake.dashboard_config["views"][0]["sections"]
    motion, movement, graph = first["cards"]
    assert motion["entity"] == "binary_sensor.motion" and movement["entity"] == "sensor.score"
    assert [row["entity"] for row in graph["entities"]] == ["sensor.score", "number.limit"]
    controls, diagnostics = second["cards"]
    assert [row["entity"] for row in controls["entities"]] == ["number.limit"]
    assert [row["entity"] for row in diagnostics["entities"]] == ["button.update", "sensor.admitted"]


def test_ha_panel_dashboard_omits_empty_cards_and_sections() -> None:
    fake = _dashboard_sensor()
    _, entities, states = fake.inventory
    del entities[1:], states[1:]
    _add_dashboard_entity(fake, "binary_sensor.movimento", "Motion")
    _request_dashboard(fake)
    section, = fake.dashboard_config["views"][0]["sections"]
    card, = section["cards"]
    assert card["entity"] == "binary_sensor.movimento"


@pytest.mark.parametrize("scenario", ["duplicate", "foreign", "mqtt", "disabled"])
def test_ha_panel_dashboard_requires_one_identifiable_esphome_sensor(scenario: str) -> None:
    fake = _dashboard_sensor()
    devices, entities, _ = fake.inventory
    if scenario == "duplicate":
        _add_dashboard_entity(fake, "sensor.second_movement", "Movement Score")
    elif scenario == "foreign":
        devices[0]["id"] = "b" * 32
    elif scenario == "mqtt":
        entities[0]["platform"] = "mqtt"
    else:
        devices[0]["disabled_by"] = "user"
    _request_dashboard(fake, 400)
    assert not any(c["type"].startswith("lovelace/") for c in fake.calls)


@pytest.mark.parametrize("scenario", ["collision", "rejected_save", "unexpected_path", "unverified"])
def test_ha_panel_dashboard_never_overwrites_or_retries_partial_writes(scenario: str) -> None:
    fake = _dashboard_sensor()
    if scenario == "collision":
        fake.dashboards.append({"url_path": _DASHBOARD_PATH, "id": _DASHBOARD_PATH.replace("-", "_"), "mode": "storage"})
        fake.dashboard_config = {"views": [{"title": "Unrelated"}]}
    elif scenario == "rejected_save":
        fake.reject_save = True
    elif scenario == "unexpected_path":
        fake.unexpected_path = True
    else:
        fake.wrong_readback = True
    _request_dashboard(fake, 503 if fake.reject_save else 400)
    writes = [c["type"] for c in fake.calls if c["type"].startswith("lovelace/")
              and c["type"] not in {"lovelace/dashboards/list", "lovelace/config"}]
    expected = [] if scenario == "collision" else ["lovelace/dashboards/create"]
    if scenario in {"rejected_save", "unverified"}:
        expected.append("lovelace/config/save")
    assert writes == expected


@pytest.mark.parametrize("failure", [OSError, ValueError, TimeoutError])
def test_ha_panel_map_action_keeps_internal_diagnostics_out_of_responses(monkeypatch, failure):
    from aiohttp.test_utils import TestClient, TestServer

    async def exercise():
        app = panel.create_app(_MapHA(), _MapGenerator(), allowed_peer="127.0.0.1")
        async with TestClient(TestServer(app)) as client:
            headers = {"X-ESPectre-CSRF": (await (await client.get("/api/status")).json())["csrf"]}
            payload = {"action": "manual", "name": "Radio", "address": "invalid"}
            invalid = await client.post("/api/map", json=payload, headers=headers)
            assert invalid.status == 400
            assert "MAC" in (await invalid.json())["error"]

            diagnostic = "internal path /data/manager.json"
            monkeypatch.setattr(app[panel.MANAGER], "edit_map", AsyncMock(side_effect=failure(diagnostic)))
            response = await client.post("/api/map", json=payload, headers=headers)
            assert response.status == 400
            assert (await response.json())["error"]
            assert diagnostic not in await response.text()
            assert response.headers["Cache-Control"] == "no-store"

    asyncio.run(exercise())


def test_ha_panel_logs_save_failure_when_sensor_rollback_also_fails(monkeypatch, caplog):
    from aiohttp.test_utils import TestClient, TestServer

    class FailedRollback(_MapHA):
        async def set_source(self, key, mode, *, remember=None):
            if mode == "ping":
                raise ha_client.HomeAssistantError("Rollback failed")
            await super().set_source(key, mode, remember=remember)

    async def exercise():
        app = panel.create_app(FailedRollback(), _MapGenerator(), allowed_peer="127.0.0.1")
        failure = OSError("Disk full at /data/manager.json")
        monkeypatch.setattr(app[panel.MANAGER], "save", Mock(side_effect=failure))
        async with TestClient(TestServer(app)) as client:
            headers = {"X-ESPectre-CSRF": (await (await client.get("/api/status")).json())["csrf"]}
            payload = {"action": "path", "id": "bed", "peer": "ha"}
            response = await client.post("/api/map", json=payload, headers=headers)
            assert response.status == 400
            assert "Bedroom" in (await response.json())["error"]
            assert str(failure) not in await response.text()
            assert any(record.exc_info and record.exc_info[1] is failure for record in caplog.records)

    asyncio.run(exercise())


def test_ha_panel_http_routes_restrict_ingress_csrf_and_action_scope():
    async def exercise():
        from aiohttp.test_utils import TestClient, TestServer
        ha, generator = _MapHA(), _MapGenerator()
        async with TestClient(TestServer(panel.create_app(ha, generator))) as client:
            response = await client.get("/api/status", headers={"X-Forwarded-For": panel.INGRESS_ADDRESS})
            assert response.status == 403
        async with TestClient(TestServer(panel.create_app(ha, generator, allowed_peer="127.0.0.1"))) as client:
            assert (await client.get("/")).status == 200
            assert (await client.get("/static/panel.js")).status == 200
            assert (await client.get("/static/../config.yaml")).status == 404
            response = await client.get("/api/status")
            data = await response.json()
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
            headers = {"X-ESPectre-CSRF": data["csrf"]}
            payload = {"action": "add", "id": "tv"}
            assert (await client.post("/api/map", json=payload)).status == 403
            for invalid in [[], {}, dict(payload, service="turn_on"), dict(payload, action="call_service"),
                            {"action": "create_dashboard", "id": "invalid"},
                            {"action": "create_dashboard", "id": "a" * 32, "config": {}}]:
                assert (await client.post("/api/map", json=invalid, headers=headers)).status == 400
            async with client.app[panel.ACTION_LOCK]:
                assert (await client.post("/api/map", json=payload, headers=headers)).status == 409
            assert (await client.post("/api/map", json=payload, headers=headers)).status == 200
            topo = await (await client.get("/api/topology")).json()
            assert any(n["id"] == "tv" for n in topo["nodes"])
    asyncio.run(exercise())


@pytest.mark.parametrize("group", ["239.255.0.1", "239.1.2.3", "unknown", "192.168.1.2"])
def test_ha_panel_checks_esphome_multicast_group_before_changing_path(group):
    from tools.home_assistant_addon import manager

    ha, generator = _MapHA(), _MapGenerator()
    app = manager.Manager(ha, generator)
    state = next(s for s in ha.registry[2] if s["entity_id"] == "sensor.renamed_group_bed")
    state["state"] = group

    async def exercise():
        await app.apply({"action": "generator", "generator_mode": "icmp-multicast"})
        topo = await app.topology()
        sensor = next(n for n in topo["nodes"] if n["id"] == "bed")
        assert sensor["group"] == (group if group.startswith("239.") else None)
        path = {"action": "path", "id": "bed", "peer": "ha"}
        if group == "239.1.2.3":
            with pytest.raises(ValueError, match="different multicast group"):
                await app.apply(path, topo)
            assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
            await app.apply({"action": "generator", "generator_mode": "icmp-unicast"})
            await app.apply(path)
        else:
            await app.apply(path, topo)
        assert ha.sensor_state["bed"]["traffic_generator_mode"] == "external"

    asyncio.run(exercise())


@pytest.mark.parametrize("delivery", ["unicast", "multicast"])
@pytest.mark.parametrize("port,reported,accepted", [
    (6000, "5555", False), (6000, "6000.0", True),
    (6000, None, False), (5555, None, True),
])
def test_ha_panel_checks_esphome_udp_port_before_changing_path(delivery, port, reported, accepted):
    from tools.home_assistant_addon import manager

    ha, generator = _MapHA(), _MapGenerator()
    generator.port = port
    app = manager.Manager(ha, generator)
    entity_id = "sensor.renamed_udp_port_bed"
    if reported is None:
        for records in ha.registry[1:]:
            records[:] = [record for record in records if record["entity_id"] != entity_id]
    else:
        next(s for s in ha.registry[2] if s["entity_id"] == entity_id)["state"] = reported

    async def exercise():
        await app.apply({"action": "generator", "generator_mode": "udp-" + delivery})
        path = {"action": "path", "id": "bed", "peer": "ha"}
        if accepted:
            await app.apply(path)
            assert ha.sensor_state["bed"]["traffic_generator_mode"] == "external"
        else:
            with pytest.raises(ValueError, match="UDP port"):
                await app.apply(path)
            assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
            assert not app.state["generator"]["members"]

    asyncio.run(exercise())


def test_ha_panel_manual_address_cannot_bypass_sensor_path_checks():
    from tools.home_assistant_addon import manager

    async def exercise():
        ha, generator = _MapHA(), _MapGenerator()
        app = manager.Manager(ha, generator)
        group = next(s for s in ha.registry[2] if s["entity_id"] == "sensor.renamed_group_bed")
        group["state"] = "239.1.2.3"
        await app.apply({"action": "generator", "generator_mode": "icmp-multicast"})
        with pytest.raises(ValueError):
            await app.apply({"action": "add_ip", "address": "192.168.1.2"})
        assert not generator.running and not generator.targets
        assert not app.state["generator"]["members"]
        assert ha.sensor_state["bed"]["traffic_generator_mode"] == "ping"
        await app.apply({"action": "add_ip", "address": "192.168.1.99"})
        assert app.state["generator"]["members"] == ["ip:192.168.1.99"]

    asyncio.run(exercise())


def test_ha_panel_recovers_saved_icmp_routing_over_ingress(tmp_path, monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer
    from tools.home_assistant_addon import manager, map_settings

    path = tmp_path / "manager.json"
    targets = ["192.168.10.8", "192.168.10.9"]
    saved = map_settings.prepare_map(path, {"protocol": "icmp", "targets": targets})
    original = path.read_bytes()
    denied = Mock(side_effect=OSError("ping and raw sockets denied"))
    monkeypatch.setattr(espectre_traffic_generator, "open_icmp_socket", denied)
    udp = Mock()
    sockets = Mock(wraps=socket)
    sockets.socket.return_value = udp
    monkeypatch.setattr(espectre_traffic_generator, "socket", sockets)

    async def exercise():
        generator = espectre_traffic_generator.ExternalTrafficGenerator(targets, protocol="icmp")
        app = panel.create_app(_MapHA(), generator, state_path=path, allowed_peer="127.0.0.1")
        async with TestClient(TestServer(app)) as client:
            with generator:
                async with asyncio.timeout(2):
                    while generator.running:
                        await asyncio.sleep(0.01)
                assert not panel.generator_failed(app)
                data = await (await client.get("/api/status")).json()
                assert not data["generator"]["running"] and data["generator"]["has_recipients"]
                assert "ICMP" in data["generator"]["error"] and "UDP" in data["generator"]["error"]
                assert generator.protocol == "icmp" and generator.targets == targets
                assert path.read_bytes() == original and map_settings.read_state(path) == saved
                denied.assert_called_once()
                udp.sendto.assert_not_called()

                payload = {"action": "generator", "generator_mode": "udp-unicast"}
                headers = {"X-ESPectre-CSRF": data["csrf"]}
                with monkeypatch.context() as patch:
                    patch.setattr(manager, "write_state", Mock(side_effect=OSError("disk full")))
                    failed = await client.post("/api/map", json=payload, headers=headers)
                    assert failed.status == 400
                    assert "disk full" not in await failed.text()
                async with asyncio.timeout(2):
                    while generator.running:
                        await asyncio.sleep(0.01)
                assert not panel.generator_failed(app)
                assert generator.protocol == "icmp" and path.read_bytes() == original
                assert map_settings.read_state(path) == saved
                udp.sendto.reset_mock()
                response = await client.post("/api/map", json=payload, headers=headers)
                assert response.status == 200
                assert generator.running and generator.protocol == "udp"
                for target in targets:
                    udp.sendto.assert_any_call(generator.PAYLOAD, (target, generator.port))
                status = (await (await client.get("/api/status")).json())["generator"]
                assert status["running"] and not status.get("error")
                restored = map_settings.prepare_map(path, {})["generator"]
                assert restored["mode"] == "udp-unicast" and restored["targets"] == targets
                assert restored["members"] == saved["generator"]["members"]
            assert panel.generator_failed(app)

    asyncio.run(exercise())


def test_ha_panel_watchdog_detects_icmp_failure_after_socket_open(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(espectre_traffic_generator, "open_icmp_socket", lambda: (sock, False))
    sock.setsockopt.side_effect = OSError("socket configuration failed")
    generator = espectre_traffic_generator.ExternalTrafficGenerator(["192.168.10.8"], protocol="icmp")
    app = panel.create_app(_MapHA(), generator)
    with pytest.raises(OSError, match="socket configuration failed"):
        generator.run_forever()
    assert panel.generator_failed(app)


def test_ha_panel_generator_follows_recipients():

    async def exercise():
        ha, generator = _MapHA(), _MapGenerator()
        generator.targets = []
        generator.stop()
        app = panel.create_app(ha, generator)
        routes = app[panel.MANAGER]
        assert not panel.generator_failed(app)
        for key in ("bed", "hall"):
            await routes.apply({"action": "path", "id": key, "peer": "ha"})
            assert generator.running and generator.targets
        await routes.apply({"action": "detach", "id": "bed"})
        assert generator.running
        generator.stop()
        assert panel.generator_failed(app)
        await routes.apply({"action": "detach", "id": "hall"})
        assert not generator.running and not generator.targets and not panel.generator_failed(app)
        assert ha.sensor_state["study"]["traffic_generator_mode"] == "ping"
        assert all(ha.sensor_state[k]["traffic_generator_mode"] == "wifi_raw" for k in ("bed", "hall"))

    asyncio.run(exercise())


def _standalone_settings(**overrides):
    return {**standalone.DEFAULT_SETTINGS, "multicast_ttl": 1, "rate_pps": 1, **overrides}


class _FakeDirectNetwork:
    """Direct HTTP devices keyed by endpoint; an unknown endpoint never answers."""

    def __init__(self):
        self.devices, self.calls = {}, []

    def add(self, ip, device_id, *, mode="ping", operations=("update_sensing",), catalog=None, reject=None,
            chip="esp32c6", features=None):
        self.devices[f"http://{ip}:62587/espectre/v1"] = {
            "info": {"device_id": device_id, "name": f"Sensor {device_id[-1]}", "chip": chip,
                     "frontend": "native", "firmware": "3.1.0"},
            "operations": operations, "reject": reject, "features": features,
            "catalog": tuple(standalone_devices.DIAGNOSTIC_FIELDS.values()) if catalog is None else catalog,
            "sensing": {"traffic_generator_mode": mode, "csi_target_pps": 100, "csi_traffic_udp_port": 5555,
                        "csi_traffic_multicast_group": "239.255.0.1", "csi_sample_spacing": "half_slot"}}

    def client(self, endpoint, timeout):
        network = self

        class Client:
            def negotiate(self):
                return network.request(endpoint, "get", "capabilities", None)

            def request(self, method, resource, data=None):
                return network.request(endpoint, method, resource, data)

            def close(self):
                pass
        return Client()

    def request(self, endpoint, method, resource, data):
        self.calls.append((endpoint, method, resource, data))
        device = self.devices.get(endpoint)
        if device is None:
            raise DirectProtocolError("Direct HTTP GET request failed: timed out") from TimeoutError("timed out")
        if resource == "capabilities":
            capabilities = {"protocol_version": "1.0", "resources": ["sensing"],
                            "operations": [{"name": name} for name in device["operations"]]}
            if device["features"] is not None:
                capabilities["features"] = device["features"]
            return capabilities
        if resource == "device":
            return dict(device["info"])
        if resource == "diagnostics":
            if not data["fields"]:
                return {"fields": [{"name": name} for name in device["catalog"]]}
            if any(name not in device["catalog"] for name in data["fields"]):
                raise DirectRequestError("invalid_params", "unknown diagnostics field")
            return {name: 12.5 for name in data["fields"]}
        if method == "patch":
            if device["reject"]:
                # C++ frontends answer invalid_params with HTTP 400, which urllib raises as HTTPError.
                body = json.dumps({"accepted": False, "code": "invalid_params", "message": device["reject"]})
                raise DirectProtocolError(f"Direct HTTP 400: {body}") from HTTPError(
                    endpoint, 400, "Bad Request", {}, None)
            device["sensing"].update(data)
            return {"accepted": True, "code": "ok", "message": ""}
        return dict(device["sensing"])


async def _standalone_client(controller, token="standalone-test-token", registry=None):
    from aiohttp.test_utils import TestClient, TestServer
    if registry is None:
        registry = standalone_devices.DeviceRegistry(controller.path.with_name("devices.json"),
                                                     client_factory=_FakeDirectNetwork().client,
                                                     discover=lambda: [])
    client = TestClient(TestServer(standalone.create_app(controller, token, registry)))
    await client.start_server()
    return client


def test_standalone_ui_requires_sign_in_csrf_and_throttles_failures(tmp_path):
    async def exercise():
        controller = standalone.Controller(_standalone_settings(), tmp_path / "settings.json")
        client = await _standalone_client(controller)
        try:
            for path in ["/", "/static/app.js", "/static/panel.css"]:
                assert (await client.get(path)).status == 200
            assert (await client.get("/logo.png")).content_type == "image/png"
            assert (await client.get("/static/../server.py")).status in {401, 404}
            assert (await client.get("/api/status")).status == 401
            assert (await client.post("/api/generator", json={"action": "start"})).status == 401
            for _attempt in range(standalone.LOGIN_FAILURES):
                assert (await client.post("/api/login", json={"token": "wrong-token-value"})).status == 401
            assert (await client.post("/api/login", json={"token": "standalone-test-token"})).status == 429
            assert (await client.get("/api/status")).status == 401
        finally:
            await client.close()

        client = await _standalone_client(controller)
        try:
            for invalid in [[], {}, {"token": 1}, {"token": "standalone-test-token", "user": "admin"}]:
                assert (await client.post("/api/login", json=invalid)).status == 400
            response = await client.post("/api/login", json={"token": "standalone-test-token"})
            assert response.status == 200
            cookie = response.cookies[standalone.SESSION_COOKIE]
            assert cookie["httponly"] and cookie["samesite"] == "Strict" and cookie["path"] == "/"
            response = await client.get("/api/status")
            data = await response.json()
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
            assert data["settings"] == controller.settings and data["generator"]["running"] is False
            assert (await client.post("/api/generator", json={"action": "start"})).status == 403
            headers = {"X-ESPectre-CSRF": data["csrf"]}
            assert (await client.post("/api/generator", data="start", headers=headers)).status == 415
            assert (await client.post("/api/logout", json={}, headers=headers)).status == 200
            assert (await client.get("/api/status")).status == 401
            assert not controller.generator.running
        finally:
            await client.close()
            controller.stop()
    asyncio.run(exercise())


def test_standalone_settings_validate_persist_and_keep_the_run_state(tmp_path, monkeypatch):
    # Exercise the real thread lifecycle without requiring ICMP privileges or sending traffic.
    def wait_for_stop(generator):
        generator._stop_event.wait()

    monkeypatch.setattr(espectre_traffic_generator.ExternalTrafficGenerator, "_run", wait_for_stop)

    async def exercise():
        path = tmp_path / "settings.json"
        controller = standalone.Controller(_standalone_settings(), path)
        client = await _standalone_client(controller)
        try:
            await client.post("/api/login", json={"token": "standalone-test-token"})
            headers = {"X-ESPectre-CSRF": (await (await client.get("/api/status")).json())["csrf"]}
            response = await client.post("/api/generator", json={"action": "start"}, headers=headers)
            assert response.status == 200
            original = controller.generator
            valid = _standalone_settings(targets=["239.255.0.2", "192.168.1.20"], protocol="udp", rate_pps=2, dscp=0)
            missing = dict(valid)
            del missing["dscp"]
            for invalid in [[], missing, dict(valid, extra=1), dict(valid, targets=["2001:db8::1"]),
                            dict(valid, targets=["239.255.0.2", "239.255.0.2"]), dict(valid, targets=[]),
                            dict(valid, targets=[f"192.168.1.{index}" for index in range(1, standalone.MAX_TARGETS + 2)]),
                            dict(valid, rate_pps=0), dict(valid, protocol="tcp"), dict(valid, multicast_ttl="8"),
                            dict(valid, source_ip="239.255.0.9")]:
                assert (await client.post("/api/settings", json=invalid, headers=headers)).status == 400
            assert controller.generator is original and original.running and not path.exists()

            response = await client.post("/api/settings", json=valid, headers=headers)
            assert response.status == 200
            data = await response.json()
            assert data["settings"] == valid and data["generator"]["running"] is True
            assert data["generator"]["targets"] == valid["targets"] and data["generator"]["protocol"] == "udp"
            assert not original.running and controller.generator.running
            assert standalone.load_settings(path) == valid

            await client.post("/api/generator", json={"action": "stop"}, headers=headers)
            response = await client.post("/api/settings", json=dict(valid, rate_pps=3), headers=headers)
            assert (await response.json())["generator"]["running"] is False and not controller.generator.running
        finally:
            await client.close()
            controller.stop()
    asyncio.run(exercise())


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_standalone_reports_a_failed_generator_until_settings_fix_it(tmp_path):
    async def exercise():
        # 192.0.2.0/24 is reserved for documentation, so no host owns this source address.
        controller = standalone.Controller(_standalone_settings(protocol="udp", source_ip="192.0.2.55"),
                                           tmp_path / "settings.json")
        client = await _standalone_client(controller)
        try:
            await client.post("/api/login", json={"token": "standalone-test-token"})
            headers = {"X-ESPectre-CSRF": (await (await client.get("/api/status")).json())["csrf"]}
            await client.post("/api/generator", json={"action": "start"}, headers=headers)
            for _attempt in range(100):
                status = (await (await client.get("/api/status")).json())["generator"]
                if status["failed"]:
                    break
                await asyncio.sleep(0.01)
            assert status["failed"] and not status["running"] and status["error"]
            response = await client.post("/api/settings", json=dict(controller.settings, source_ip=""), headers=headers)
            status = (await response.json())["generator"]
            assert status["running"] and not status["failed"] and status["error"] is None
        finally:
            await client.close()
            controller.stop()
    asyncio.run(exercise())


def test_standalone_token_and_settings_files(tmp_path, monkeypatch):
    monkeypatch.delenv("ESPECTRE_UI_TOKEN", raising=False)
    token = standalone.load_token(tmp_path)
    assert len(token) >= standalone.MIN_TOKEN_LENGTH
    assert (tmp_path / "ui_token").stat().st_mode & 0o777 == 0o600
    assert standalone.load_token(tmp_path) == token
    assert standalone.load_token(tmp_path, "configured-token-value") == "configured-token-value"
    with pytest.raises(ValueError, match="token"):
        standalone.load_token(tmp_path, "short")

    path = tmp_path / "settings.json"
    assert standalone.load_settings(path) == standalone.DEFAULT_SETTINGS
    path.write_text(json.dumps({"targets": ["192.168.1.20"], "protocol": "udp"}), encoding="utf-8")
    assert standalone.load_settings(path) == dict(standalone.DEFAULT_SETTINGS, targets=["192.168.1.20"], protocol="udp")
    for invalid in [[], {"targets": ["127.0.0.1"]}]:
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            standalone.load_settings(path)


def test_ha_panel_shared_event_feed_reads_once_and_tracks_registry_changes():
    async def exercise():
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        fake = _PanelHomeAssistantServer()
        fake.emit_diagnostics = True
        app = web.Application()
        app.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(app) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            feed = ha_client.HomeAssistantFeed(ha)
            async with feed.subscribe() as first, feed.subscribe() as second:
                async def next_rows(queue, predicate):
                    async with asyncio.timeout(4):
                        while True:
                            data = await queue.get()
                            if data["devices"] and predicate(data["devices"]):
                                return data
                await next_rows(first, lambda rows: rows[0]["fields"]["accepted"]["value"] >= 100.5)
                await next_rows(second, lambda rows: rows[0]["fields"]["accepted"]["value"] >= 101.5)
                assert fake.connections == 1
                assert sum(call["type"] == "get_states" for call in fake.calls) == 1
                assert sum(call["type"] == "config/entity_registry/list" for call in fake.calls) == 1
                assert all(call.get("domain") != "select" for call in fake.calls)
                fake.inventory[0][0]["name_by_user"] = "Renamed room"
                await fake.emit("device_registry_updated", {"action": "update", "device_id": "sensor-a"})
                await next_rows(first, lambda rows: rows[0]["name"] == "Renamed room")
                assert sum(call["type"] == "get_states" for call in fake.calls) == 2
                for websocket in list(fake.subscriptions):
                    await websocket.close()
                await next_rows(first, lambda rows: fake.connections == 2 and rows[0]["name"] == "Renamed room")
                assert fake.connections == 2
            count = len(fake.calls)
            await asyncio.sleep(1.1)
            assert len(fake.calls) == count
            assert feed.task is None
    asyncio.run(exercise())


def test_ha_panel_websocket_requires_csrf_and_streams_without_browser_polling():
    async def exercise():
        from aiohttp import web, WSMsgType
        from aiohttp.test_utils import TestClient, TestServer
        fake = _PanelHomeAssistantServer()
        fake.inventory[0][0]["connections"] = [["mac", "aa:bb:cc:dd:ee:ff"]]
        fake.emit_diagnostics = True
        backend = web.Application()
        backend.router.add_get("/core/websocket", fake.websocket)
        async with TestServer(backend) as server:
            ha = ha_client.HomeAssistant("test-supervisor-secret",
                                         endpoint=str(server.make_url("/core/websocket")).replace("http:", "ws:"))
            generator = SimpleNamespace(running=False, targets=["239.255.0.1"], protocol="udp", port=5555,
                                        rate_pps=100, sent_packets=7, send_errors=0,
                                        replies_received=0)
            async with TestClient(TestServer(panel.create_app(ha, generator, allowed_peer="127.0.0.1"))) as client:
                async with client.ws_connect("/api/stream") as socket:
                    await socket.send_json({"csrf": "wrong"})
                    assert (await socket.receive()).type == WSMsgType.CLOSE
                assert fake.connections == 0
                csrf = (await (await client.get("/api/status")).json())["csrf"]
                async with client.ws_connect("/api/stream") as socket:
                    await socket.send_json({"csrf": csrf})
                    async with asyncio.timeout(3):
                        while True:
                            data = await socket.receive_json()
                            assert data["generator"] == {"running": False, "has_recipients": True}
                            assert "test-supervisor-secret" not in json.dumps(data)
                            if data.get("devices") and data["devices"][0]["fields"]["accepted"]["value"] >= 100.5:
                                assert data["devices"][0]["ip_address"] == "192.168.1.4"
                                assert data["devices"][0]["fields"]["rssi"]["value"] == -54
                                break
                await asyncio.sleep(0.1)
                assert not client.app[panel.STREAMS]
                assert not client.app[panel.FEED].listeners
                assert client.app[panel.FEED].task is None
                async with client.ws_connect("/api/stream") as socket:
                    await socket.send_json({"csrf": csrf})
                    await socket.receive_json()
                    async with asyncio.timeout(2):
                        await panel.close_feed(client.app)
                    assert client.app[panel.FEED].task is None
                    assert not client.app[panel.STREAMS]
    asyncio.run(exercise())


def test_ha_panel_ha_failure_does_not_stop_udp_generator():
    async def exercise():
        from aiohttp.test_utils import TestClient, TestServer
        with espectre_traffic_generator.ExternalTrafficGenerator(["127.0.0.1"], rate_pps=100) as generator:
            app = panel.create_app(ha_client.HomeAssistant(""), generator, allowed_peer="127.0.0.1")
            async with TestClient(TestServer(app)) as client:
                before = generator.sent_packets
                topo = await (await client.get("/api/topology")).json()
                assert topo["inventory_error"]
                await asyncio.sleep(0.1)
                assert generator.running and generator.sent_packets > before
                assert (await client.get("/api/status")).status == 200
    asyncio.run(exercise())


@pytest.mark.parametrize("report_interval", [0, 1])
def test_external_traffic_generator_bounds_error_logs(monkeypatch, capsys, report_interval):
    attempts = 0
    closed = False

    class FailingSocket:
        def setsockopt(self, *_args):
            pass

        def sendto(self, _payload, _destination):
            nonlocal attempts
            attempts += 1
            if attempts == 250:
                generator._stop_event.set()
            raise OSError("network unreachable")

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(espectre_traffic_generator.socket, "socket", lambda *_args: FailingSocket())
    monkeypatch.setattr(espectre_traffic_generator.time, "perf_counter", lambda: attempts / 100)
    generator = espectre_traffic_generator.ExternalTrafficGenerator(["239.255.0.1"])
    monkeypatch.setattr(generator._stop_event, "wait", lambda _timeout: False)

    generator.run_forever(report_interval=report_interval)

    assert attempts == generator.send_errors == 250
    assert generator.sent_packets == 0
    assert closed
    lines = capsys.readouterr().out.splitlines()
    if report_interval:
        assert len(lines) == 3  # One initial error, then one report per simulated second.
        assert "network unreachable" in lines[0]
    else:
        assert lines == []  # Library use must not write over CLI collection output.


def test_background_traffic_stop_never_signals_pid_from_state_file(tmp_path, monkeypatch):
    pid_file = tmp_path / "traffic.pid"
    control_file = tmp_path / "traffic.control"
    token = "owned-session"
    pid_file.write_text('{"pid": 4242, "token": "owned-session"}', encoding="utf-8")
    control_file.write_text(token, encoding="utf-8")
    signals = []

    def fake_kill(pid, signal_number):
        signals.append((pid, signal_number))
        raise ProcessLookupError

    monkeypatch.setattr(espectre_traffic_generator, "PID_FILE", pid_file)
    monkeypatch.setattr(espectre_traffic_generator, "CONTROL_FILE", control_file)
    monkeypatch.setattr(espectre_traffic_generator.os, "kill", fake_kill)

    espectre_traffic_generator.stop()

    assert signals
    assert all(signal_number == 0 for _pid, signal_number in signals)
    assert not pid_file.exists()
    assert not control_file.exists()


def test_background_traffic_start_cleans_control_after_launch_failure(tmp_path, monkeypatch):
    pid_file = tmp_path / "traffic.pid"
    control_file = tmp_path / "traffic.control"
    monkeypatch.setattr(espectre_traffic_generator, "PID_FILE", pid_file)
    monkeypatch.setattr(espectre_traffic_generator, "CONTROL_FILE", control_file)
    monkeypatch.setattr(
        espectre_traffic_generator.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("cannot launch")),
    )

    with pytest.raises(OSError, match="cannot launch"):
        espectre_traffic_generator.start()

    assert not pid_file.exists()
    assert not control_file.exists()


def test_parse_packet_reads_optional_metadata():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    flags = RAW_CSI_FLAG_WIFI_RX_TS_VALID | RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID
    packet = receiver._parse_packet(
        build_packet(
            seq_num=42,
            flags=flags,
            wifi_rx_ts_us=5555,
            wifi_rx_start_ts_ns=987654321,
        )
    )

    assert packet is not None
    assert packet.wifi_rx_ts_us == 5555
    assert packet.wifi_rx_start_ts_ns == 987654321


def test_parse_packet_reads_transport_backpressure_total():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packet = receiver._parse_packet(
        build_packet(
            seq_num=43,
            transport_backpressure_total=17,
        )
    )

    assert packet is not None
    assert packet.transport_backpressure_total == 17


def test_parse_packet_reads_transport_counters():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    receiver._parse_packet(
        build_packet(
            seq_num=44,
            fresh_record_total=123,
            request_accepted_total=140,
        )
    )
def test_receiver_configures_udp_receive_buffer(monkeypatch):
    calls = []

    class FakeSocket:
        def setsockopt(self, level, optname, value):
            calls.append(("setsockopt", level, optname, value))

        def getsockopt(self, level, optname):
            calls.append(("getsockopt", level, optname))
            return 425984

        def bind(self, addr):
            calls.append(("bind", addr))

        def settimeout(self, value):
            calls.append(("settimeout", value))

        def recvfrom(self, _size):
            raise socket.timeout()

        def close(self):
            calls.append(("close",))

    fake_socket = FakeSocket()
    time_values = iter([1000.0, 1000.0, 1002.0])

    monkeypatch.setattr(socket, "socket", lambda *_args, **_kwargs: fake_socket)
    monkeypatch.setattr("tools.lib.csi_io.time.time", lambda: next(time_values))

    receiver = CSIReceiver(bind_host='127.0.0.1', socket_rcvbuf_bytes=262144)
    receiver.run(timeout=1.0, quiet=True)

    assert receiver.effective_socket_rcvbuf_bytes == 425984
    assert ("setsockopt", socket.SOL_SOCKET, socket.SO_RCVBUF, 262144) in calls
    assert ("getsockopt", socket.SOL_SOCKET, socket.SO_RCVBUF) in calls


def test_receiver_filters_out_of_order_packets_before_buffer_and_callbacks(monkeypatch):
    datagrams = [
        build_packet(seq_num=100, device_id=0x1),
        build_packet(seq_num=3, device_id=0x1),
        build_packet(seq_num=101, device_id=0x1),
    ]

    class FakeSocket:
        def setsockopt(self, *_args):
            pass

        def getsockopt(self, *_args):
            return 425984

        def bind(self, _addr):
            pass

        def settimeout(self, _value):
            pass

        def recvfrom(self, _size):
            return datagrams.pop(0), ("192.0.2.1", 5001)

        def close(self):
            pass

    monkeypatch.setattr(socket, "socket", lambda *_args, **_kwargs: FakeSocket())
    receiver = CSIReceiver(bind_host="127.0.0.1")
    observed = []

    def on_packet(packet):
        observed.append(packet.seq_num)
        if packet.seq_num == 101:
            receiver.stop()

    receiver.add_callback(on_packet)
    receiver.run(quiet=True)

    assert observed == [100, 101]
    assert [packet.seq_num for packet in receiver.buffer] == [100, 101]
    assert receiver.packet_count == 2
    assert receiver.out_of_order_count == 1


def test_parse_packets_accepts_multiple_records_in_one_datagram():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    datagram = build_packet(seq_num=10, payload=[1, 2, 3, 4]) + build_packet(seq_num=11, payload=[5, 6, 7, 8])

    packets = receiver._parse_packets(datagram)

    assert len(packets) == 2
    assert packets[0].seq_num == 10
    assert packets[1].seq_num == 11
    np.testing.assert_array_equal(packets[0].iq_raw, np.array([1, 2, 3, 4], dtype=np.int8))
    np.testing.assert_array_equal(packets[1].iq_raw, np.array([5, 6, 7, 8], dtype=np.int8))


def test_parse_packet_rejects_multi_record_datagram():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    datagram = build_packet(seq_num=1) + build_packet(seq_num=2)

    assert receiver._parse_packet(datagram) is None


def test_v8_ht40_projected_grid_keeps_physical_width_outside_ht20_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_metadata, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dataset_metadata, "DATASET_INFO_FILE", tmp_path / "dataset_info.json")
    grid = _layout_rows(HT20_CENTERED_ONLY_NULL_BINS, num_rows=1)[0]
    packet, _ = csi_io.parse_csi_record(build_packet(payload=grid, channel_width=2))
    path = CSICollector(label="motion", bind_host="127.0.0.1").save_sample([packet])
    assert not load_parquet_packet_view(path)
    stored, = load_parquet_packet_view(path, keep_all_phy=True)
    assert stored["channel_width"] == "40"
    np.testing.assert_array_equal(stored["csi_data"], grid)


def test_save_sample_keeps_existing_schema_and_adds_optional_metadata(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')

    receiver = CSIReceiver(bind_host='127.0.0.1')
    flags = RAW_CSI_FLAG_WIFI_RX_TS_VALID
    packets = [
        receiver._parse_packet(
            build_packet(
                seq_num=100,
                flags=flags,
                payload=[1, 2, 3, 4],
                device_id=0xABCDEF,
                device_ticks_us=1000,
                wifi_rx_ts_us=4000,
                channel=1,
                rssi_dbm=-50,
            )
        ),
        receiver._parse_packet(
            build_packet(
                seq_num=101,
                flags=flags,
                payload=[5, 6, 7, 8],
                device_id=0xABCDEF,
                device_ticks_us=2000,
                wifi_rx_ts_us=5000,
                channel=1,
                rssi_dbm=-49,
            )
        ),
    ]
    for index, packet in enumerate(packets, start=1000):
        packet.transport = 'http'
        packet.transport_target = 'http://192.168.1.23/espectre/v1/csi'
        packet.requested_pps = 200.0
        packet.raw_protocol_version = RAW_CSI_PROTOCOL_VERSION
        packet.record_version = RAW_CSI_RECORD_VERSION_V8
        packet.raw_stream_sequence = index
        packet.frontend = 'esphome'
        packet.firmware_version = '2.0.0-test'
        packet.firmware_identity = 'espectre-esphome-test'
    packets[-1].fresh_record_total = 102
    packets[-1].raw_drop_total = 3
    packets[-1].raw_send_backpressure_total = 4
    packets[-1].raw_final_stream_sequence = 1004

    collector = CSICollector(
        label='static_presence',
        contributor='tester',
        bind_host='127.0.0.1',
        target_pps=100,
    )
    filepath = collector.save_sample(packets)

    assert filepath is not None
    assert filepath.exists()

    data = read_parquet_arrays(filepath)
    assert str(data['label']) == 'static_presence'
    assert str(data['chip']) == 'c6'
    assert int(data['num_subcarriers']) == 2
    assert str(data['format_version']) == '1.2'
    assert int(data['device_id']) == 0xABCDEF
    assert int(data['csi_target_pps']) == 100
    np.testing.assert_array_equal(data['stream_seq_num'], np.array([100, 101], dtype=np.uint32))
    np.testing.assert_array_equal(data['raw_stream_sequence'], np.array([1000, 1001], dtype=np.uint64))
    assert str(data['transport']) == 'http'
    assert str(data['transport_target']) == 'http://192.168.1.23/espectre/v1/csi'
    assert str(data['endpoint']) == 'http://192.168.1.23/espectre/v1/csi'
    assert float(data['observed_pps']) == float(data['effective_pps'])
    assert float(data['requested_pps']) == 200.0
    assert int(data['raw_protocol_version']) == RAW_CSI_PROTOCOL_VERSION
    assert int(data['record_version']) == 8
    assert str(data['frontend']) == 'esphome'
    assert str(data['firmware_version']) == '2.0.0-test'
    assert str(data['firmware_identity']) == 'espectre-esphome-test'
    assert int(data['raw_fresh_record_total']) == 102
    assert int(data['fresh_record_total']) == 102
    assert int(data['raw_drop_total']) == 3
    assert int(data['raw_send_backpressure_total']) == 4
    assert int(data['send_backpressure_total']) == 4
    assert int(data['raw_final_stream_sequence']) == 1004
    np.testing.assert_array_equal(data['phy_mode'], np.array(['ht', 'ht']))
    np.testing.assert_array_equal(data['ltf_type'], np.array(['ht-ltf', 'ht-ltf']))
    np.testing.assert_array_equal(data['channel_width'], np.array(['20', '20']))
    np.testing.assert_array_equal(data['device_ticks_us'], np.array([1000, 2000], dtype=np.uint64))
    np.testing.assert_array_equal(data['wifi_rx_ts_us'], np.array([4000, 5000], dtype=np.uint32))
    np.testing.assert_array_equal(data['csi_data'], np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int8))

    info = dataset_metadata.load_dataset_info()
    assert info['format_version'] == '1.2'
    assert info['files']['static_presence'][0]['filename'] == filepath.name
    assert info['files']['static_presence'][0]['device_id'] == '0000000000abcdef'
    assert info['files']['static_presence'][0]['description'] == 'HT20 static presence sample'
    assert info['files']['static_presence'][0]['nominal_packet_rate'] == 100
    assert info['files']['static_presence'][0]['transport'] == 'http'
    assert info['files']['static_presence'][0]['endpoint'] == 'http://192.168.1.23/espectre/v1/csi'
    assert info['files']['static_presence'][0]['observed_pps'] == info['files']['static_presence'][0]['effective_pps']
    assert info['files']['static_presence'][0]['requested_pps'] == 200.0
    assert info['files']['static_presence'][0]['frontend'] == 'esphome'
    assert info['files']['static_presence'][0]['raw_fresh_record_total'] == 102
    assert info['files']['static_presence'][0]['fresh_record_total'] == 102
    assert info['files']['static_presence'][0]['raw_drop_total'] == 3
    assert info['files']['static_presence'][0]['raw_send_backpressure_total'] == 4
    assert info['files']['static_presence'][0]['send_backpressure_total'] == 4
    assert info['files']['static_presence'][0]['raw_final_stream_sequence'] == 1004
    assert 'dev0000000000abcdef' in filepath.name


def test_save_sample_preserves_short_transport_schema(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')

    short_payload = []
    for idx in range(12):
        short_payload.extend([idx + 1, 50 + idx])

    receiver = CSIReceiver(bind_host='127.0.0.1')
    packet = receiver._parse_packet(build_packet(seq_num=200, payload=short_payload, device_id=0xABCDEF))

    collector = CSICollector(label='short_transport', contributor='tester', bind_host='127.0.0.1')
    filepath = collector.save_sample([packet])

    assert filepath is not None
    data = read_parquet_arrays(filepath)
    assert int(data['num_subcarriers']) == 12
    assert data['csi_data'].shape == (1, 24)
    np.testing.assert_array_equal(data['csi_data'][0], np.array(short_payload, dtype=np.int8))
    assert '_12sc_' in filepath.name


def test_load_historical_dataset_labels_missing_phy_as_ht20(tmp_path):
    filepath = tmp_path / 'historical_ht20.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
    })

    packet = load_parquet_as_packets(filepath)[0]

    assert packet['phy_format'] == 'ht20'
    assert packet['phy_mode'] == 'ht'
    assert packet['ltf_type'] == 'ht-ltf'
    assert packet['channel_width'] == '20'
    assert packet['layout_id'] == 'ht20_64'
    assert packet['format_metadata_source'] == 'historical_missing_phy'


def test_load_parquet_as_packets_rejects_object_arrays(tmp_path):
    filepath = tmp_path / 'malicious_object_array.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
    })
    declare_object_array(filepath, "chip")

    with pytest.raises(ValueError, match="object arrays are not supported"):
        load_parquet_as_packets(filepath)


def test_load_dataset_preserves_explicit_ht20_phy_metadata(tmp_path):
    filepath = tmp_path / 'explicit_phy.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
        "phy_mode": np.array(['ht']),
        "ltf_type": np.array(['ht-ltf']),
        "channel_width": np.array(['20']),
    })

    packet = load_parquet_as_packets(filepath, keep_all_phy=True)[0]

    assert packet['phy_format'] == 'ht20'
    assert packet['phy_mode'] == 'ht'
    assert packet['ltf_type'] == 'ht-ltf'
    assert packet['channel_width'] == '20'
    assert packet['layout_id'] == 'ht20_64'


def test_load_parquet_filters_non_ht20_packets_by_default(tmp_path):
    filepath = tmp_path / 'mixed_phy.parquet'
    rows = np.zeros((3, 128), dtype=np.int8)
    rows[0, :4] = np.array([1, 2, 3, 4], dtype=np.int8)
    rows[1, :4] = np.array([5, 6, 7, 8], dtype=np.int8)
    rows[2, :4] = np.array([9, 10, 11, 12], dtype=np.int8)
    atomic_save_parquet(filepath, {
        "csi_data": rows,
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
        "phy_mode": np.array(['ht', 'legacy', 'ht']),
        "ltf_type": np.array(['ht-ltf', 'unknown', 'ht-ltf']),
        "channel_width": np.array(['20', '20', '20']),
        "stream_seq_num": np.array([10, 11, 12], dtype=np.uint32),
    })

    packets = load_parquet_as_packets(filepath)
    assert len(packets) == 2
    assert [packet['phy_mode'] for packet in packets] == ['ht', 'ht']
    assert [packet['stream_seq_num'] for packet in packets] == [10, 12]
    np.testing.assert_array_equal(packets[0]['csi_data'][:4], np.array([1, 2, 3, 4], dtype=np.int8))
    np.testing.assert_array_equal(packets[1]['csi_data'][:4], np.array([9, 10, 11, 12], dtype=np.int8))

    all_packets = load_parquet_as_packets(filepath, keep_all_phy=True)
    assert len(all_packets) == 3
    assert [packet['phy_mode'] for packet in all_packets] == ['ht', 'legacy', 'ht']


def test_load_parquet_filters_non_ht_ltf_packets_by_default(tmp_path):
    filepath = tmp_path / 'mixed_ltf.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((2, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
        "phy_mode": np.array(['ht', 'ht']),
        "ltf_type": np.array(['ht-ltf', 'vht-ltf']),
        "channel_width": np.array(['20', '20']),
    })

    packets = load_parquet_as_packets(filepath)
    assert len(packets) == 1
    assert packets[0]['ltf_type'] == 'ht-ltf'


def test_load_parquet_filters_non_64sc_historical_rows_by_default(tmp_path):
    filepath = tmp_path / 'historical_short.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.array([[1, 2, 3, 4]], dtype=np.int8),
        "num_subcarriers": 2,
        "label": 'motion',
        "chip": 'esp32',
    })

    packets = load_parquet_as_packets(filepath)
    assert packets == []


def test_load_parquet_csi_data_filters_non_ht20_rows(tmp_path):
    from tools.lib.csi_io import load_parquet_csi_data

    filepath = tmp_path / 'mixed_phy_matrix.parquet'
    rows = np.zeros((2, 128), dtype=np.int8)
    rows[0, :4] = np.array([1, 2, 3, 4], dtype=np.int8)
    rows[1, :4] = np.array([5, 6, 7, 8], dtype=np.int8)
    atomic_save_parquet(filepath, {
        "csi_data": rows,
        "num_subcarriers": 64,
        "phy_mode": np.array(['legacy', 'ht']),
        "ltf_type": np.array(['unknown', 'ht-ltf']),
        "channel_width": np.array(['20', '20']),
    })

    filtered = load_parquet_csi_data(filepath)
    assert filtered.shape == (1, 128)
    np.testing.assert_array_equal(filtered[0][:4], np.array([5, 6, 7, 8], dtype=np.int8))

    raw = load_parquet_csi_data(filepath, keep_all_phy=True)
    assert raw.shape == (2, 128)


def test_load_parquet_csi_data_drops_legacy20_rows_even_for_original_esp32(tmp_path):
    from tools.lib.csi_io import load_parquet_csi_data

    filepath = tmp_path / 'esp32_legacy_only_matrix.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.array(
            [
                [1, 2, 3, 4],
                [5, 6, 7, 8],
            ],
            dtype=np.int8,
        ),
        "chip": np.array('esp32'),
        "phy_mode": np.array(['legacy', 'legacy']),
        "channel_width": np.array(['20', '20']),
    })

    filtered = load_parquet_csi_data(filepath)
    assert filtered.shape == (0, 4)


def test_load_parquet_csi_data_rejects_object_arrays(tmp_path):
    from tools.lib.csi_io import load_parquet_csi_data

    filepath = tmp_path / 'malicious_csi_object_array.parquet'
    atomic_save_parquet(filepath, {
        "csi_data": np.zeros((1, 128), dtype=np.int8),
        "num_subcarriers": 64,
        "label": 'motion',
        "chip": 'esp32',
    })
    declare_object_array(filepath, "csi_data")

    with pytest.raises(ValueError, match="object arrays are not supported"):
        load_parquet_csi_data(filepath)


def test_save_samples_by_device_splits_capture_window(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')

    receiver = CSIReceiver(bind_host='127.0.0.1')
    collector = CSICollector(label='motion', contributor='tester', bind_host='127.0.0.1')
    packets = [
        receiver._parse_packet(build_packet(seq_num=1, payload=[1, 2, 3, 4], device_id=0x10)),
        receiver._parse_packet(build_packet(seq_num=2, payload=[5, 6, 7, 8], device_id=0x20)),
        receiver._parse_packet(build_packet(seq_num=3, payload=[9, 10, 11, 12], device_id=0x10)),
    ]

    saved_paths = collector.save_samples_by_device(packets)

    assert len(saved_paths) == 2
    saved_names = {path.name for path in saved_paths}
    assert any('dev0000000000000010' in name for name in saved_names)
    assert any('dev0000000000000020' in name for name in saved_names)

    info = dataset_metadata.load_dataset_info()
    assert len(info['files']['motion']) == 2
    assert {entry['device_id'] for entry in info['files']['motion']} == {
        '0000000000000010',
        '0000000000000020',
    }


def _save_concurrent_capture(data_dir, connection):
    dataset_metadata.DATA_DIR = data_dir
    dataset_metadata.DATASET_INFO_FILE = data_dir / "dataset_info.json"
    collector = CSICollector(label="motion", contributor="tester")
    packet = collector.receiver._parse_packet(build_packet(device_id=0x20))
    connection.send("ready")
    if not connection.poll(20) or connection.recv() != "save":
        raise RuntimeError("The first writer did not reach the catalog commit.")
    collector.save_sample([packet])
    connection.send("saved")


def test_concurrent_capture_writers_preserve_both_catalog_entries(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_metadata, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dataset_metadata, "DATASET_INFO_FILE", tmp_path / "dataset_info.json")
    collector = CSICollector(label="motion", contributor="tester")
    packet = collector.receiver._parse_packet(build_packet(device_id=0x10))
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    writer = context.Process(target=_save_concurrent_capture, args=(tmp_path, child))
    commit = dataset_metadata.save_dataset_info

    def commit_while_another_writer_is_waiting(info):
        parent.send("save")
        # A concurrent single-device save must wait for the batch commit.
        assert not parent.poll(0.5)
        commit(info)

    monkeypatch.setattr(dataset_metadata, "save_dataset_info", commit_while_another_writer_is_waiting)
    writer.start()
    child.close()
    try:
        assert parent.poll(20) and parent.recv() == "ready"
        collector.save_samples_by_device([packet])
        assert parent.poll(20) and parent.recv() == "saved"
    finally:
        parent.close()
        writer.join(10)
        if writer.is_alive():
            writer.terminate()
            writer.join(5)
    assert writer.exitcode == 0
    entries = dataset_metadata.load_dataset_info()["files"]["motion"]
    assert {entry["device_id"] for entry in entries} == {"0000000000000010", "0000000000000020"}
    assert {path.name for path in (tmp_path / "motion").glob("*.parquet")} == {entry["filename"] for entry in entries}


@pytest.mark.parametrize('label', ('../motion', '/tmp/motion', 'room/left', '.', 'motion label'))
def test_collector_rejects_labels_that_are_not_safe_directory_names(label):
    with pytest.raises(ValueError, match='dataset label'):
        CSICollector(label=label, bind_host='127.0.0.1')


@pytest.mark.parametrize("failure", ["update", "commit"])
def test_save_sample_removes_archive_when_catalog_update_fails(tmp_path, monkeypatch, failure):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')
    receiver = CSIReceiver(bind_host='127.0.0.1')
    collector = CSICollector(label='motion', contributor='tester', bind_host='127.0.0.1')
    packet = receiver._parse_packet(build_packet(seq_num=1, payload=[1, 2, 3, 4], device_id=0x10))

    def unavailable(*_args, **_kwargs):
        raise OSError("catalog unavailable")

    if failure == "update":
        monkeypatch.setattr(collector, "_update_dataset_info", unavailable)
    else:
        monkeypatch.setattr(dataset_metadata, "save_dataset_info", unavailable)

    with pytest.raises(OSError, match='catalog unavailable'):
        collector.save_sample([packet])

    assert not list(data_dir.rglob('*.parquet'))
    assert not dataset_metadata.DATASET_INFO_FILE.exists()


def test_multi_device_save_rolls_back_archives_and_catalog(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')
    receiver = CSIReceiver(bind_host='127.0.0.1')
    collector = CSICollector(label='motion', contributor='tester', bind_host='127.0.0.1')
    packets = [
        receiver._parse_packet(build_packet(seq_num=1, payload=[1, 2, 3, 4], device_id=0x10)),
        receiver._parse_packet(build_packet(seq_num=2, payload=[5, 6, 7, 8], device_id=0x20)),
    ]
    original_info = dataset_metadata.load_dataset_info()
    dataset_metadata.save_dataset_info(original_info)
    real_save = csi_io.atomic_save_parquet
    save_calls = 0

    def fail_second_device(filepath, sample):
        nonlocal save_calls
        save_calls += 1
        if save_calls == 2:
            raise OSError('second device failed')
        return real_save(filepath, sample)

    monkeypatch.setattr(csi_io, 'atomic_save_parquet', fail_second_device)

    with pytest.raises(OSError, match='second device failed'):
        collector.save_samples_by_device(packets)

    assert not list(data_dir.rglob('*.parquet'))
    assert dataset_metadata.load_dataset_info() == original_info


def test_save_samples_by_device_rejects_missing_device_id(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')

    receiver = CSIReceiver(bind_host='127.0.0.1')
    collector = CSICollector(label='motion', contributor='tester', bind_host='127.0.0.1')
    packet = receiver._parse_packet(build_packet(seq_num=7, payload=[1, 2, 3, 4], device_id=0))

    with pytest.raises(ValueError, match='missing device_id'):
        collector.save_samples_by_device([packet])


def test_save_sample_rejects_mixed_device_packets(tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    monkeypatch.setattr(dataset_metadata, 'DATA_DIR', data_dir)
    monkeypatch.setattr(dataset_metadata, 'DATASET_INFO_FILE', data_dir / 'dataset_info.json')

    receiver = CSIReceiver(bind_host='127.0.0.1')
    collector = CSICollector(label='motion', contributor='tester', bind_host='127.0.0.1')
    packets = [
        receiver._parse_packet(build_packet(seq_num=1, payload=[1, 2, 3, 4], device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=2, payload=[5, 6, 7, 8], device_id=0x2)),
    ]

    with pytest.raises(ValueError, match='mixed-device sample'):
        collector.save_sample(packets)


def test_check_sequence_by_device_handles_interleaved_streams():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packets = [
        receiver._parse_packet(build_packet(seq_num=1, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=1, device_id=0x2)),
        receiver._parse_packet(build_packet(seq_num=2, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=2, device_id=0x2)),
        receiver._parse_packet(build_packet(seq_num=4, device_id=0x1)),
    ]

    accepted = [receiver.accept_packet(packet) for packet in packets]

    assert accepted == [True, True, True, True, True]
    assert receiver.dropped_count == 1
    assert receiver.out_of_order_count == 0


def test_receiver_rejects_backward_and_duplicate_sequences_without_poisoning_state():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    packets = [
        receiver._parse_packet(build_packet(seq_num=100, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=101, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=3, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=101, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=102, device_id=0x1)),
    ]

    accepted = [receiver.accept_packet(packet) for packet in packets]

    assert accepted == [True, True, False, False, True]
    assert receiver.dropped_count == 0
    assert receiver.out_of_order_count == 2


def test_receiver_sequence_filter_accepts_uint32_wrap_and_reset():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    wrapped = [
        receiver._parse_packet(build_packet(seq_num=0xFFFFFFFE, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=0xFFFFFFFF, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=0, device_id=0x1)),
        receiver._parse_packet(build_packet(seq_num=1, device_id=0x1)),
    ]

    assert all(receiver.accept_packet(packet) for packet in wrapped)
    assert receiver.dropped_count == 0
    assert receiver.out_of_order_count == 0

    receiver.reset_stats()
    restarted = receiver._parse_packet(build_packet(seq_num=0, device_id=0x1))
    assert receiver.accept_packet(restarted)


def test_summarize_ready_devices_waits_for_all_expected_devices():
    now = 100.0
    warmup_target = 10
    threshold = 1.0
    ready_stable_seconds = 3.0

    summary = CSICollector._summarize_ready_devices(
        {
            0x1: {'processed_packets': warmup_target, 'stable_since': now - 4.0, 'current_metric': 0.2},
        },
        expected_device_count=2,
        warmup_target=warmup_target,
        threshold=threshold,
        now=now,
        ready_stable_seconds=ready_stable_seconds,
    )
    assert summary['ready'] is False
    assert summary['status'] == 'DEVICES 1/2'

    summary = CSICollector._summarize_ready_devices(
        {
            0x1: {'processed_packets': warmup_target, 'stable_since': now - 4.0, 'current_metric': 0.2},
            0x2: {'processed_packets': warmup_target, 'stable_since': now - 1.0, 'current_metric': 0.3},
        },
        expected_device_count=2,
        warmup_target=warmup_target,
        threshold=threshold,
        now=now,
        ready_stable_seconds=ready_stable_seconds,
    )
    assert summary['ready'] is False
    assert summary['status'] == 'STABLE 2/2'
    assert summary['stable_elapsed'] == pytest.approx(1.0)

    summary = CSICollector._summarize_ready_devices(
        {
            0x1: {'processed_packets': warmup_target, 'stable_since': now - 4.0, 'current_metric': 0.2},
            0x2: {'processed_packets': warmup_target, 'stable_since': now - 3.5, 'current_metric': 0.3},
        },
        expected_device_count=2,
        warmup_target=warmup_target,
        threshold=threshold,
        now=now,
        ready_stable_seconds=ready_stable_seconds,
    )
    assert summary['ready'] is True
    assert summary['status'] == 'READY 2/2'


def test_format_ready_device_lines_includes_waiting_ip_and_device_details():
    now = 100.0
    ready_stable_seconds = 3.0
    lines = CSICollector._format_ready_device_lines(
        {
            0x1: {
                'processed_packets': 12,
                'stable_since': now - 3.5,
                'current_metric': 0.2,
                'current_pps': 121,
                'source_ip': '192.168.1.17',
                'chip': 'c6',
                'channel': 6,
                'rssi_dbm': -48,
            },
            0x2: {
                'processed_packets': 8,
                'stable_since': None,
                'current_metric': 0.0,
                'current_pps': 87,
                'source_ip': '192.168.1.24',
                'chip': 'c3',
                'channel': 11,
                'rssi_dbm': -63,
            },
        },
        expected_source_hosts=['192.168.1.17', '192.168.1.24', '192.168.1.29'],
        warmup_target=10,
        threshold=1.0,
        now=now,
        ready_stable_seconds=ready_stable_seconds,
    )

    assert any(
        'ip=192.168.1.29' in line
        and 'chip=?' in line
        and 'ch=--' in line
        and 'rssi=---' in line
        and 'pps=--' in line
        and '[------------------]' in line
        and 'WAITING' in line
        and 'stable' not in line
        for line in lines
    )
    assert any(
        'ip=192.168.1.17' in line
        and 'chip=C6' in line
        and 'ch=06' in line
        and 'rssi=-48' in line
        and 'pps=121' in line
        and '[####--------------]' in line
        and 'READY' in line
        and 'stable' not in line
        for line in lines
    )
    assert any(
        'ip=192.168.1.24' in line
        and 'chip=C3' in line
        and 'ch=11' in line
        and 'rssi=-63' in line
        and 'pps=87' in line
        and '[------------------]' in line
        and 'WARMUP 8/10' in line
        and 'stable' not in line
        for line in lines
    )


def test_summarize_ready_devices_reports_unstable_device_count():
    now = 100.0
    warmup_target = 10
    threshold = 1.0
    ready_stable_seconds = 3.0

    summary = CSICollector._summarize_ready_devices(
        {
            0x1: {'processed_packets': warmup_target, 'stable_since': now - 4.0, 'current_metric': 0.2},
            0x2: {'processed_packets': warmup_target, 'stable_since': None, 'current_metric': 2.5},
        },
        expected_device_count=2,
        warmup_target=warmup_target,
        threshold=threshold,
        now=now,
        ready_stable_seconds=ready_stable_seconds,
    )

    assert summary == {
        'ready': False,
        'status': 'UNSTABLE 1/2',
        'stable_elapsed': 0.0,
        'ready_count': 1,
        'observed_count': 2,
        'required_count': 2,
    }


def test_receiver_drop_rate_uses_expected_packet_total():
    receiver = CSIReceiver(bind_host='127.0.0.1')
    receiver.packet_count = 400
    receiver.dropped_count = 4

    stats = receiver.get_stats()

    assert stats['drop_rate'] == pytest.approx(4 / 404 * 100)


class _TTYBuffer(io.StringIO):
    def isatty(self):
        return True


def test_emit_ready_status_block_uses_ansi_when_inline_enabled():
    stream = _TTYBuffer()

    rendered = CSICollector._emit_ready_status_block(
        'summary 1',
        ['detail 1', 'detail 2'],
        stream=stream,
        inline=True,
    )
    assert rendered == 3
    assert stream.getvalue() == '\x1b[2Ksummary 1\n\x1b[2Kdetail 1\n\x1b[2Kdetail 2\n'

    stream.seek(0)
    stream.truncate(0)

    rendered = CSICollector._emit_ready_status_block(
        'summary 2',
        ['detail 3'],
        previous_line_count=3,
        stream=stream,
        inline=True,
    )
    assert rendered == 2
    assert stream.getvalue() == '\x1b[3F\x1b[2Ksummary 2\n\x1b[2Kdetail 3\n\x1b[2K\n'


def test_emit_ready_status_block_falls_back_to_plain_lines():
    stream = io.StringIO()

    rendered = CSICollector._emit_ready_status_block(
        'summary',
        ['detail'],
        previous_line_count=5,
        stream=stream,
        inline=False,
    )

    assert rendered == 2
    assert stream.getvalue() == 'summary\ndetail\n'


def _standalone_registry(tmp_path, network, found=()):
    records = [SimpleNamespace(ip_address=ip, port=62587) for ip in found]
    return standalone_devices.DeviceRegistry(tmp_path / "devices.json", client_factory=network.client,
                                             discover=lambda: list(records))


def test_standalone_devices_are_found_by_mdns_or_address_and_read_only_supported_fields(tmp_path):
    network = _FakeDirectNetwork()
    network.add("192.168.1.20", "aaaaaaaaaaaaaaa1")
    network.add("192.168.1.21", "aaaaaaaaaaaaaaa2", catalog=("generator_pps", "traffic_tx_pps"))
    network.add("192.168.1.22", "aaaaaaaaaaaaaaa3")
    registry = _standalone_registry(tmp_path, network, found=["192.168.1.20", "192.168.1.21", "192.168.1.99"])

    # `wifi_raw` follows the raw-destination capability; 3.0 firmware without it falls back to the chip.
    capabilities = {"features": {"traffic_generator_target_mac": True}}
    assert "wifi_raw" in standalone_devices.supported_modes(capabilities, "esp32c6")
    assert "wifi_raw" not in standalone_devices.supported_modes({"features": {"traffic_generator_target_mac": False}},
                                                                "esp32s3")
    assert "wifi_raw" in standalone_devices.supported_modes({}, "esp32s3")
    assert standalone_devices.supported_modes({}, "esp32c6") == ("ping", "dns", "dns_tcp", "external")
    # The HTTP server rejects some requests in plain text before they reach the application.
    rejected = DirectProtocolError("Direct HTTP 403: origin not allowed")
    rejected.__cause__ = HTTPError("http://192.168.1.20:62587/espectre/v1/sensing", 403, "Forbidden", {}, None)
    assert standalone_devices.describe_error(rejected) == "origin not allowed"
    rejected = DirectProtocolError("Direct HTTP 404: ")
    rejected.__cause__ = HTTPError("http://192.168.1.20:62587/espectre/v1/sensing", 404, "Not Found", {}, None)
    assert standalone_devices.describe_error(rejected) == "The device rejected the request (HTTP 404)."

    assert registry.scan() == 2
    devices = {device["id"]: device for device in registry.snapshot()["devices"]}
    assert set(devices) == {"aaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaa2"}
    first, second = devices["aaaaaaaaaaaaaaa1"], devices["aaaaaaaaaaaaaaa2"]
    assert first["source"] == "mdns" and first["can_control"] and first["error"] is None
    assert first["sensing"]["traffic_generator_mode"] == "ping"
    assert first["modes"] == ["ping", "dns", "dns_tcp", "external"]
    assert all(value == 12.5 for value in first["fields"].values())
    # Asking for a field outside the catalog would fail the whole diagnostics request.
    assert second["fields"]["generator"] == 12.5 and second["fields"]["rssi"] is None
    assert second["error"] is None

    for invalid in ["sensor.local", "127.0.0.1", "239.255.0.1", "192.168.1.22:0", "2001:db8::1"]:
        with pytest.raises(ValueError):
            registry.add(invalid)
    with pytest.raises(ValueError, match="No ESPectre device"):
        registry.add("192.168.1.98")
    assert not (tmp_path / "devices.json").exists()
    registry.add("192.168.1.22")
    registry.add("192.168.1.20")
    assert json.loads((tmp_path / "devices.json").read_text())["manual"] == ["192.168.1.22", "192.168.1.20"]

    # A device added by address survives a search that misses it, and keeps its source when mDNS finds it.
    reloaded = _standalone_registry(tmp_path, network, found=["192.168.1.20"])
    assert reloaded.scan() == 3
    sources = {device["id"]: device["source"] for device in reloaded.snapshot()["devices"]}
    assert sources == {"aaaaaaaaaaaaaaa1": "manual", "aaaaaaaaaaaaaaa3": "manual"}
    with pytest.raises(KeyError):
        reloaded.remove("unknown")
    reloaded.remove("aaaaaaaaaaaaaaa3")
    assert json.loads((tmp_path / "devices.json").read_text())["manual"] == ["192.168.1.20"]

    del network.devices["http://192.168.1.20:62587/espectre/v1"]
    reloaded.refresh_all()
    lost, = reloaded.snapshot()["devices"]
    assert lost["error"] == "The device did not answer." and not lost["can_control"]


def test_standalone_full_discovery_keeps_saved_devices_visible_and_removable(tmp_path):
    network = _FakeDirectNetwork()
    found = [f"192.168.1.{i}" for i in range(1, standalone_devices.MAX_DEVICES + 1)]
    for i, address in enumerate(found, 1):
        network.add(address, f"{i:016x}")
    saved_ip, saved_id = "192.168.2.1", "aaaaaaaaaaaaaaa1"
    network.add(saved_ip, saved_id)
    registry = _standalone_registry(tmp_path, network, found=found)
    registry.scan()
    registry.add(saved_ip)
    reloaded = _standalone_registry(tmp_path, network, found=found)
    reloaded.scan()
    for current in (registry, reloaded):
        devices = current.snapshot()["devices"]
        assert len(devices) == standalone_devices.MAX_DEVICES
        assert [row["id"] for row in devices if row["source"] == "manual"] == [saved_id]
    reloaded.remove(saved_id)
    assert json.loads((tmp_path / "devices.json").read_text())["manual"] == []


def test_standalone_saved_address_limit_is_checked_before_and_after_probing(tmp_path, monkeypatch):
    network = _FakeDirectNetwork()
    limit = standalone_devices.MAX_MANUAL_ADDRESSES
    saved = [f"192.168.1.{i}" for i in range(1, limit)]
    path = tmp_path / "devices.json"
    path.write_text(json.dumps({"manual": saved}))
    registry = _standalone_registry(tmp_path, network)
    first, second = "192.168.2.1", "192.168.2.2"
    network.add(first, "aaaaaaaaaaaaaaa1")
    network.add(second, "aaaaaaaaaaaaaaa2")
    probe = registry.probe

    def competing_probe(ip, port, source):
        if ip == first:
            registry.add(second)
        return probe(ip, port, source)

    # Another request saves the last address while the first probe is in flight.
    monkeypatch.setattr(registry, "probe", competing_probe)
    with pytest.raises(standalone_devices.RejectedInput, match=str(limit)):
        registry.add(first)
    assert json.loads(path.read_text())["manual"] == [*saved, second]

    network.calls.clear()
    with pytest.raises(standalone_devices.RejectedInput, match=str(limit)):
        registry.add("192.168.2.3")
    assert not network.calls
    assert registry.add(second).ip_address == second


def test_standalone_device_modes_change_each_device_on_its_own(tmp_path):
    async def exercise():
        network = _FakeDirectNetwork()
        network.add("192.168.1.20", "aaaaaaaaaaaaaaa1")
        network.add("192.168.1.21", "aaaaaaaaaaaaaaa2", reject="traffic_generator_mode is invalid")
        network.add("192.168.1.22", "aaaaaaaaaaaaaaa3", operations=())
        network.add("192.168.1.23", "aaaaaaaaaaaaaaa4", mode="external")
        registry = _standalone_registry(tmp_path, network, found=["192.168.1.20", "192.168.1.21",
                                                                   "192.168.1.22", "192.168.1.23"])
        registry.scan()
        # UDP keeps the generator running on hosts without ICMP socket permission, such as CI runners.
        controller = standalone.Controller(_standalone_settings(protocol="udp"), tmp_path / "settings.json")
        client = await _standalone_client(controller, registry=registry)
        try:
            await client.post("/api/login", json={"token": "standalone-test-token"})
            data = await (await client.get("/api/status")).json()
            headers = {"X-ESPectre-CSRF": data["csrf"]}
            assert len(data["devices"]["devices"]) == 4
            ids = ["aaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaa2", "aaaaaaaaaaaaaaa3", "aaaaaaaaaaaaaaa4"]
            payload = {"device_ids": ids, "mode": "external"}
            assert (await client.post("/api/devices/mode", json=payload)).status == 403
            assert (await client.post("/api/devices/mode", json=payload, headers=headers)).status == 409
            for invalid in [{}, dict(payload, mode="flood"), dict(payload, device_ids=[]),
                            dict(payload, device_ids=ids[:1] * 2), dict(payload, extra=1),
                            dict(payload, device_ids=[f"device-{index}" for index in range(33)])]:
                assert (await client.post("/api/devices/mode", json=invalid, headers=headers)).status == 400
            assert not [call for call in network.calls if call[1] == "patch"]

            await client.post("/api/generator", json={"action": "start"}, headers=headers)
            response = await client.post("/api/devices/mode", json=payload, headers=headers)
            data = await response.json()
            assert [result["status"] for result in data["results"]] == ["confirmed", "error", "error", "unchanged"]
            # An HTTP 400 is an answer: show the device's own message, not a timeout.
            assert data["results"][1]["message"] == "traffic_generator_mode is invalid"
            modes = {device["id"]: device["sensing"]["traffic_generator_mode"] for device in data["devices"]["devices"]}
            assert modes == dict(zip(ids, ["external", "ping", "ping", "external"], strict=True))
            patches = [call for call in network.calls if call[1] == "patch"]
            assert [call[3] for call in patches] == [{"traffic_generator_mode": "external"}] * 2

            # `internal` restores the source each device used before external traffic.
            response = await client.post("/api/devices/mode", json={"device_ids": ids[:1], "mode": "internal"},
                                         headers=headers)
            restored, = (await response.json())["results"]
            assert restored["status"] == "confirmed" and restored["option"] == "ping"

            # A C6 never receives a source it does not offer.
            patch_count = len([call for call in network.calls if call[1] == "patch"])
            response = await client.post("/api/devices/mode", json={"device_ids": ids[:1], "mode": "wifi_raw"},
                                         headers=headers)
            refused, = (await response.json())["results"]
            assert refused["status"] == "error" and refused["message"] == "This device does not offer wifi_raw."
            assert len([call for call in network.calls if call[1] == "patch"]) == patch_count

            assert (await client.post("/api/devices/add", json={"address": "sensor.local"}, headers=headers)).status == 400
            assert (await client.post("/api/devices/remove", json={"device_id": ids[0]}, headers=headers)).status == 404
            assert (await client.post("/api/devices/scan", json={}, headers=headers)).status == 200
            # A finished search leaves no task behind.
            await asyncio.gather(*client.app[standalone.TASKS])
            assert not client.app[standalone.TASKS]
        finally:
            await client.close()
            controller.stop()
    asyncio.run(exercise())


@pytest.mark.parametrize("previous", ["ping", "dns_tcp"])
def test_standalone_restores_each_source_after_a_change_between_polls(tmp_path, previous):
    network = _FakeDirectNetwork()
    ids = ["aaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaa2"]
    network.add("192.168.1.20", ids[0], mode="dns")
    network.add("192.168.1.21", ids[1], mode="external")
    registry = _standalone_registry(tmp_path, network, found=["192.168.1.20", "192.168.1.21"])
    registry.scan()

    # A recent poll supersedes the DNS source remembered by an earlier change.
    assert registry.set_mode(ids[:1], "external")[0]["status"] == "confirmed"
    first, second = network.devices.values()
    first["sensing"]["traffic_generator_mode"] = previous
    registry.refresh_all()
    # Home Assistant switched the first device after the last poll.
    first["sensing"]["traffic_generator_mode"] = "external"
    results = registry.set_mode(ids, "internal")
    assert [r["status"] for r in results] == ["confirmed", "confirmed"]
    assert first["sensing"]["traffic_generator_mode"] == previous
    assert second["sensing"]["traffic_generator_mode"] == "ping"


def test_standalone_remembers_the_live_internal_source_before_switching_to_external(tmp_path):
    network = _FakeDirectNetwork()
    device_id = "aaaaaaaaaaaaaaa1"
    network.add("192.168.1.20", device_id)
    registry = _standalone_registry(tmp_path, network)
    registry.add("192.168.1.20")
    device, = network.devices.values()
    device["sensing"]["traffic_generator_mode"] = "dns"
    assert registry.set_mode([device_id], "external")[0]["status"] == "confirmed"
    assert registry.set_mode([device_id], "internal")[0]["status"] == "confirmed"
    assert device["sensing"]["traffic_generator_mode"] == "dns"


def test_standalone_checks_live_spacing_before_skipping_or_writing(tmp_path):
    network = _FakeDirectNetwork()
    device_id = "aaaaaaaaaaaaaaa1"
    network.add("192.168.1.20", device_id, features={"csi_sample_spacing": True})
    registry = _standalone_registry(tmp_path, network)
    registry.add("192.168.1.20")
    device, = network.devices.values()
    device["sensing"]["csi_sample_spacing"] = "distinct"
    assert registry.set_spacing([device_id], "half_slot")[0]["status"] == "confirmed"
    assert device["sensing"]["csi_sample_spacing"] == "half_slot"
    device["sensing"]["csi_sample_spacing"] = "distinct"
    assert registry.set_spacing([device_id], "distinct")[0]["status"] == "unchanged"
    assert registry.snapshot()["devices"][0]["sensing"]["csi_sample_spacing"] == "distinct"
    assert [call[3] for call in network.calls if call[1] == "patch"] == [{"csi_sample_spacing": "half_slot"}]


def test_standalone_saved_addresses_stay_listed_and_removable_while_silent(tmp_path):
    network = _FakeDirectNetwork()
    (tmp_path / "devices.json").write_text(json.dumps({"manual": ["192.168.1.11"]}), encoding="utf-8")
    registry = _standalone_registry(tmp_path, network)

    assert registry.scan() == 0
    silent, = registry.snapshot()["devices"]
    assert silent["source"] == "manual" and silent["address"] == "192.168.1.11"
    assert silent["error"] == "The device did not answer." and not silent["can_control"]
    result, = registry.set_mode([silent["id"]], "external")
    assert result["status"] == "error"

    # Once the address answers, its row takes the device's own identity.
    network.add("192.168.1.11", "aaaaaaaaaaaaaaa1")
    registry.refresh_all()
    found, = registry.snapshot()["devices"]
    assert found["id"] == "aaaaaaaaaaaaaaa1" and found["source"] == "manual" and found["error"] is None

    # A known device that stops answering keeps its identity instead of turning back into an address.
    del network.devices["http://192.168.1.11:62587/espectre/v1"]
    registry.scan()
    lost, = registry.snapshot()["devices"]
    assert lost["id"] == "aaaaaaaaaaaaaaa1" and lost["error"] == "The device did not answer."

    registry.remove("aaaaaaaaaaaaaaa1")
    assert registry.snapshot()["devices"] == []
    assert json.loads((tmp_path / "devices.json").read_text())["manual"] == []
    registry.manual = ["192.168.1.12"]
    registry.scan()
    silent, = registry.snapshot()["devices"]
    registry.remove(silent["id"])
    assert registry.manual == [] and registry.snapshot()["devices"] == []


@pytest.mark.parametrize("rediscover", ["scan", "add"])
def test_standalone_reassigned_address_cannot_control_a_replacement(tmp_path, rediscover):
    network = _FakeDirectNetwork()
    address = "192.168.1.20"
    previous, replacement = "aaaaaaaaaaaaaaa1", "aaaaaaaaaaaaaaa2"
    network.add(address, previous, features={"csi_sample_spacing": True})
    registry = _standalone_registry(tmp_path, network)
    registry.add(address)
    network.add(address, replacement, features={"csi_sample_spacing": True})

    assert registry.set_mode([previous], "external")[0]["status"] == "error"
    assert registry.set_spacing([previous], "distinct")[0]["status"] == "error"
    registry.refresh_all()
    assert not registry.snapshot()["devices"][0]["can_control"]
    if rediscover == "scan":
        registry.scan()
    else:
        registry.add(address)
    device, = registry.snapshot()["devices"]
    assert device["id"] == replacement and device["source"] == "manual"
    assert registry.set_mode([previous], "external")[0]["status"] == "error"
    assert not any(call[1] == "patch" for call in network.calls)
    assert registry.set_mode([replacement], "external")[0]["status"] == "confirmed"


def test_standalone_address_removed_during_a_probe_stays_removed(tmp_path):
    registry = _standalone_registry(tmp_path, _FakeDirectNetwork())
    probe = registry.probe
    for run in (registry.refresh_all, registry.scan):
        registry.probe, registry.manual = probe, ["192.168.1.11"]
        registry.scan()
        silent, = registry.snapshot()["devices"]

        # Remove arrives while the probe that will find nothing is still waiting for an answer.
        def removed_meanwhile(*args, device_id=silent["id"]):
            registry.remove(device_id)
            return probe(*args)
        registry.probe = removed_meanwhile
        run()
        assert registry.manual == [] and registry.snapshot()["devices"] == []


def test_standalone_sample_spacing_changes_only_devices_that_offer_it(tmp_path):
    async def exercise():
        network = _FakeDirectNetwork()
        network.add("192.168.1.20", "aaaaaaaaaaaaaaa1", features={"csi_sample_spacing": True})
        network.add("192.168.1.21", "aaaaaaaaaaaaaaa2", features={"csi_sample_spacing": True},
                    reject="csi_sample_spacing is busy")
        network.add("192.168.1.22", "aaaaaaaaaaaaaaa3")
        registry = _standalone_registry(tmp_path, network, found=["192.168.1.20", "192.168.1.21", "192.168.1.22"])
        registry.scan()
        controller = standalone.Controller(_standalone_settings(), tmp_path / "settings.json")
        client = await _standalone_client(controller, registry=registry)
        try:
            await client.post("/api/login", json={"token": "standalone-test-token"})
            data = await (await client.get("/api/status")).json()
            headers = {"X-ESPectre-CSRF": data["csrf"]}
            supported = {device["id"]: device["spacing_supported"] for device in data["devices"]["devices"]}
            assert supported == {"aaaaaaaaaaaaaaa1": True, "aaaaaaaaaaaaaaa2": True, "aaaaaaaaaaaaaaa3": False}
            ids = sorted(supported)
            for invalid in [{}, {"device_ids": ids, "spacing": "quarter_slot"}, {"device_ids": [], "spacing": "distinct"},
                            {"device_ids": ids, "spacing": "distinct", "mode": "external"}]:
                assert (await client.post("/api/devices/spacing", json=invalid, headers=headers)).status == 400
            # Spacing needs no running generator: it changes admission, not the traffic source.
            response = await client.post("/api/devices/spacing", json={"device_ids": ids, "spacing": "distinct"},
                                         headers=headers)
            data = await response.json()
            assert [result["status"] for result in data["results"]] == ["confirmed", "error", "error"]
            assert data["results"][1]["message"] == "csi_sample_spacing is busy"
            spacing = {device["id"]: device["sensing"]["csi_sample_spacing"] for device in data["devices"]["devices"]}
            assert spacing == dict(zip(ids, ["distinct", "half_slot", "half_slot"], strict=True))
            patches = [call[3] for call in network.calls if call[1] == "patch"]
            assert patches == [{"csi_sample_spacing": "distinct"}] * 2
            again, = (await (await client.post("/api/devices/spacing", json={"device_ids": ids[:1], "spacing": "distinct"},
                                               headers=headers)).json())["results"]
            assert again["status"] == "unchanged"
        finally:
            await client.close()
            controller.stop()
    asyncio.run(exercise())
