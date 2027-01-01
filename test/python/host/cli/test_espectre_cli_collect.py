# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Collector transport and Direct discovery contracts."""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import numpy as np

from espectre_cli.app import build_parser
from espectre_cli import device_discovery, host
from espectre_cli.device_discovery import DiscoveredDevice, ESPECTRE_DIRECT_PORT, ESPECTRE_SERVICE_TYPE
from tools.lib.ml_feature_trackers import CHANNEL_SHAPE_BIN_US
from tools.lib.parquet_io import read_parquet_arrays
from tools.home_assistant_addon.espectre_traffic_generator import ExternalTrafficGenerator
from tools.lib import collect_privacy, csi_io, detector_loader


@pytest.fixture
def private_session(monkeypatch, tmp_path):
    session = tmp_path / "cache" / "session.json"
    monkeypatch.setattr(collect_privacy, "_SESSION_FILE", session)
    return session


def discovered_device(
    *,
    frontend: str = "native",
    port: int = ESPECTRE_DIRECT_PORT,
    device_id: int = 0x1234,
    capabilities: tuple[str, ...] = ("sensing", "motion", "csi"),
) -> DiscoveredDevice:
    authority = "192.168.1.23" if port == 80 else f"192.168.1.23:{port}"
    return DiscoveredDevice(
        service_name=f"ESPectre {frontend}._espectre._tcp.local.",
        service_type=ESPECTRE_SERVICE_TYPE,
        frontend=frontend,
        device_id=device_id,
        device_id_text=f"{device_id:016x}",
        name=f"ESPectre {frontend}",
        chip="esp32c3",
        ip_address="192.168.1.23",
        port=port,
        transport="http",
        endpoint=f"http://{authority}/espectre/v1",
        protocol="1",
        events_endpoint=f"http://{authority}/espectre/v1/events",
        capabilities=capabilities,
    )


def collect_args(**overrides) -> argparse.Namespace:
    values = {
        "target": "192.168.1.23",
        "frontend": None,
        "source_ip": None,
        "pps": 100,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_collect_defaults_to_http_and_accepts_usb_options() -> None:
    args = build_parser().parse_args(
        [
            "collect",
            "--target",
            f"espectre.local:{ESPECTRE_DIRECT_PORT}",
            "--frontend",
            "esphome",
            "--source-ip",
            "192.168.1.8",
            "--pps",
            "325",
            "--label",
            "benchmark",
        ]
    )

    assert args.target == f"espectre.local:{ESPECTRE_DIRECT_PORT}"
    assert args.frontend == "esphome"
    assert args.source_ip == "192.168.1.8"
    assert args.transport == "http"
    assert args.record_version == 8
    usb = build_parser().parse_args(["collect", "--transport", "usb", "--usb-port", "COM3"])
    assert (usb.transport, usb.usb_port) == ("usb", "COM3")
    assert args.pps == 325
    assert args.label == "benchmark"


@pytest.mark.parametrize("options", [
    ["--preserve-traffic"], ["--chunk-seconds", "20"], ["--output-dir", "ignored"],
    ["--record-version", "9", "--detector", "lightweight"],
    ["--record-version", "9", "--label", "mixed"],
    ["--record-version", "9", "--ready-stable-seconds", "2"],
    ["--record-version", "9", "--duration", "nan"],
    ["--record-version", "9", "--chunk-seconds", "0"],
    ["--record-version", "9", "--preserve-traffic", "--source-ip", "192.0.2.1"],
    ["--record-version", "9", "--transport", "usb"],
])
def test_v9_invalid_options_fail_before_discovery(monkeypatch, options):
    resolve = MagicMock()
    monkeypatch.setattr(host, "_resolve_collect_target_via_discovery", resolve)
    with pytest.raises(SystemExit) as exc:
        host.collect_csi_data(build_parser().parse_args(["collect", *options]))
    assert exc.value.code == 1
    resolve.assert_not_called()


@pytest.mark.parametrize("transport, traffic", [
    ("http", "udp"), ("usb", "no_udp"), ("http", "preserve_traffic"),
])
def test_v9_negotiation_precedes_traffic_changes(transport, traffic):
    device = discovered_device()
    args = collect_args(direct_endpoint=device.endpoint, traffic_target=device.ip_address,
                        record_version=9, usb_port="COM3" if transport == "usb" else None,
                        preserve_traffic=traffic == "preserve_traffic", no_udp=traffic == "no_udp")
    control, receiver_cls = MagicMock(), MagicMock()
    request = control.return_value.__enter__.return_value.request
    raw = {"protocol_version": 1, "record_version": 8, "usb_serial_jtag": True,
           "marker": ExternalTrafficGenerator.TRAFFIC_MARKER}
    request.return_value = {"csi": raw}
    with pytest.raises(RuntimeError, match="V9"):
        host._prepare_raw_http_collection(args, control, receiver_cls, ExternalTrafficGenerator)
    request.assert_called_once_with("get", "capabilities")
    receiver_cls.assert_not_called()
    request.reset_mock()
    replies = [{"csi": {**raw, "record_versions": [8, 9]}}]
    expected = [call("get", "capabilities")]
    if args.preserve_traffic:
        replies.append({"traffic_generator_mode": "wifi_raw"})
    else:
        expected.append(call("patch", "sensing", {"traffic_generator_mode": "external"}))
        replies.extend([{"accepted": True}, {"traffic_generator_mode": "external"}])
    request.side_effect = replies
    _, generator, _ = host._prepare_raw_http_collection(args, control, receiver_cls, ExternalTrafficGenerator)
    assert request.call_args_list == [*expected, call("get", "sensing")]
    assert receiver_cls.call_args.kwargs["record_version"] == 9
    assert receiver_cls.call_args.kwargs.get("usb_port") == args.usb_port
    assert (generator is not None) == (traffic == "udp")


@pytest.mark.parametrize("outcome,exit_code", [("complete", None), ("interrupted", 130), ("failed", 1)])
def test_v9_chunks_keep_all_records_and_finalize_on_exit(monkeypatch, tmp_path, private_session, outcome, exit_code):
    output = tmp_path / "session"
    args = build_parser().parse_args([
        "collect", "--record-version", "9", "--duration", "2", "--chunk-seconds", "1",
        "--output-dir", str(output),
    ])
    clock = [0.0]
    monkeypatch.setattr(host.time, "monotonic", lambda: clock[0])
    origin = 72_000_000_000_000
    monkeypatch.setattr(host.time, "monotonic_ns", lambda: origin)
    monkeypatch.setattr(host, "_resolve_collect_target_via_discovery", lambda args: None)
    receiver = csi_io.DirectRawCSIReceiver("localhost", record_version=9)
    receiver.start_session = MagicMock()
    receiver.bind_stream = MagicMock()
    receiver.wait_for_valid_csi = MagicMock(side_effect=AssertionError("V9 must bypass detector readiness"))
    receiver.stop = MagicMock()
    receiver._firmware_version = "private-build"
    generator = MagicMock(sent_packets=12, send_errors=1)
    monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_: (receiver, generator, 5555))
    records = []
    prefixes = []
    session = b"private-session!"
    device = 0xA1B2C3D4E5F6
    flags = (csi_io.RAW_CSI_FLAG_FRESH | csi_io.RAW_CSI_FLAG_WIFI_RX_TS_VALID
             | csi_io.RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID)

    def run(*, timeout, quiet):
        assert quiet and 0 < timeout <= 1
        # Count single and double estimates as one packet each. The unknown
        # category belongs in the denominator, independently of source.
        for source, stbc, estimates in [(1, 0, 1), (1, 1, 1), (1, 2, 2), (2, 1, 1), (3, 0, 1)]:
            seq = len(records) + 1
            payload = bytes([seq]) * (128 * estimates)
            header = csi_io.CSI_HEADER_STRUCT.pack(
                csi_io.RAW_CSI_RECORD_MAGIC, 9, csi_io.CSI_V9_HEADER_SIZE, 5, flags,
                seq, 64, len(payload), device, seq * 10000, (seq * 10000 - 25000) % 2**32,
                seq * 10000000, 44, -50, -90, 0, seq, seq, 3, 3, 1,
            )
            extra = csi_io.CSI_V9_METADATA_STRUCT.pack(
                5, 8, 1, 1, estimates, stbc, source, 0, 0, 0, 0, 0, 128, 128 if estimates == 2 else 0,
                0, 0, len(payload),
            )
            records.append(header + extra + payload)
            prefixes.append(csi_io.RAW_CSI_HTTP_FRAME_STRUCT.pack(
                csi_io.RAW_CSI_RESPONSE_MAGIC, 1, 9, 60, session, seq, len(records[-1]), 0, seq, 0, 0,
            ))
            packet, _ = csi_io.parse_csi_record(records[-1], derive_complex=False)
            packet.raw_prefix = prefixes[-1]
            packet.host_monotonic_ns = origin + seq * 10_000_037
            receiver._stream_sequence = seq
            receiver._dispatch_direct_packet(packet)
            assert (packet.raw_record, packet.raw_prefix, packet.device_id) == (records[-1], prefixes[-1], device)
        clock[0] += timeout
        if clock[0] == 2:
            receiver.raw_drop_total = 7
            if outcome == "interrupted":
                raise KeyboardInterrupt
            if outcome == "failed":
                raise ConnectionError("Stream lost")

    receiver.run = run
    if exit_code is None:
        host.collect_csi_data(args)
    else:
        with pytest.raises(SystemExit) as exc:
            host.collect_csi_data(args)
        assert exc.value.code == exit_code
    generator.start.assert_called_once()
    generator.stop.assert_called_once()
    receiver.stop.assert_called_once()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == outcome
    assert summary["records"] == len(records) == 10
    assert summary["device_drops"] == 7
    assert summary["udp_errors"] == 1
    assert [chunk["records"] for chunk in summary["chunks"]] == [5, 5]
    groups = {row["source"]: row for row in summary["groups"]}
    assert groups["ap_unicast"] == dict(source="ap_unicast", band="5g", phy="vht", yes=2, no=2, unknown=2, total=6)
    assert groups["direct_peer"]["no"] == groups["ack"]["unknown"] == 2
    assert summary["session_offset_ns"] == 10_000_037
    assert summary["clock_group"]
    assert session.decode() not in json.dumps(summary)
    saved = [row for chunk in summary["chunks"] for row in csi_io.iter_v9_rows(output / chunk["file"])]
    packets = [packet for chunk in summary["chunks"] for packet in csi_io.iter_v9_packets(output / chunk["file"])]
    alias = packets[0].device_id
    token = csi_io.RAW_CSI_HTTP_FRAME_STRUCT.unpack(packets[0].raw_prefix)[4]
    assert alias not in (None, device)
    assert token != session
    # The RX counter wraps between packets two and three, before chunk two.
    first_rx = (2**32 - 15_000) % CHANNEL_SHAPE_BIN_US
    for i, (row, packet, record, prefix) in enumerate(zip(saved, packets, records, prefixes, strict=True)):
        expected = list(csi_io.CSI_HEADER_STRUCT.unpack_from(record))
        expected[8:12] = [alias, 1 + i * 10000, first_rx + i * 10000, 1 + i * 10000000]
        assert packet.raw_record == csi_io.CSI_HEADER_STRUCT.pack(*expected) + record[csi_io.CSI_HEADER_STRUCT.size:]
        assert packet.raw_prefix == prefix[:8] + token + prefix[24:]
        assert row["firmware"] is None
        assert row["host_monotonic_ns"] == i * 10_000_037
        assert row["timestamp"] == i * 10_000_037 / 1e9
        for field in ("device_ticks_us", "wifi_rx_ts_us", "wifi_rx_start_ts_ns"):
            assert row[field] == getattr(packet, field)


def test_rx_rebase_preserves_bin_boundaries_per_receiver(private_session):
    privacy = collect_privacy.CollectionPrivacy()
    width = CHANNEL_SHAPE_BIN_US
    rx = "wifi_rx_ts_us"
    assert privacy.relative(1, rx, None) is None
    assert privacy.relative(1, rx, 3 * width - 1) == width - 1
    assert privacy.relative(2, rx, 3 * width) == width
    assert privacy.relative(1, rx, 3 * width) == width
    assert privacy.relative(2, rx, None) is None
    assert privacy.relative(1, rx, 3 * width + 1) == width + 1
    assert privacy.relative(2, rx, 4 * width + 1) == 2 * width + 1
    # Zero is a valid RX sample when the record carries the validity flag.
    assert privacy.relative(3, rx, 0) == width
    assert privacy.relative(3, rx, 1) == width + 1


def test_v9_parallel_receivers_share_only_a_relative_host_clock(monkeypatch, private_session):
    origin = 90_123_456_789
    monkeypatch.setattr(host.time, "monotonic_ns", lambda: origin)
    first = collect_privacy.CollectionPrivacy()
    monkeypatch.setattr(host.time, "monotonic_ns", lambda: origin + 45)
    second = collect_privacy.CollectionPrivacy()
    header = csi_io.CSI_HEADER_STRUCT.pack(
        csi_io.RAW_CSI_RECORD_MAGIC, 9, csi_io.CSI_V9_HEADER_SIZE, 5, csi_io.RAW_CSI_FLAG_FRESH,
        1, 64, 128, 99, 0, 0, 0, 44, -50, -90, 0, 1, 1, 3, 3, 1,
    )
    extra = csi_io.CSI_V9_METADATA_STRUCT.pack(5, 8, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 128, 0, 0, 0, 128)
    packet, _ = csi_io.parse_csi_record(header + extra + bytes(128), timestamp=1_700_000_000)
    packet.host_monotonic_ns = origin + 50
    a = first.v9_packet(packet)
    packet.host_monotonic_ns = origin + 75
    b = second.v9_packet(packet)
    assert a.device_id == b.device_id != 99
    assert first.device_id(100) != a.device_id
    assert first.clock_summary()["clock_group"] == second.clock_summary()["clock_group"]
    assert first.clock_summary()["session_offset_ns"] == 50
    assert second.clock_summary()["session_offset_ns"] == 75
    assert a.host_monotonic_ns == b.host_monotonic_ns == 0
    assert a.raw_prefix is a.device_ticks_us is a.wifi_rx_ts_us is a.wifi_rx_start_ts_ns is None

    fallback = collect_privacy.CollectionPrivacy()
    packet.host_monotonic_ns = None
    assert fallback.v9_packet(packet).timestamp == 0
    packet.timestamp += 0.125
    packet.host_monotonic_ns = origin + 125_000_075
    saved = fallback.v9_packet(packet)
    assert saved.timestamp == 0.125
    assert saved.host_monotonic_ns is None
    assert fallback.clock_summary() == {}


def test_v9_default_output_name_is_independent_of_wall_time(monkeypatch):
    monkeypatch.setattr(host.time, "time_ns", lambda: 1700000000000000000)
    names = []
    for _ in range(2):
        args = build_parser().parse_args(["collect", "--record-version", "9"])
        host._validate_v9_options(args)
        names.append(args.output_dir.name)
    assert names[0] != names[1]
    assert all("1700000000000000000" not in name for name in names)


def test_collect_rejects_unsafe_label_before_resolving_device(monkeypatch) -> None:
    target_resolution_attempted = False

    def resolve_target(_args):
        nonlocal target_resolution_attempted
        target_resolution_attempted = True

    monkeypatch.setattr(host, "_resolve_collect_target_via_discovery", resolve_target)
    args = collect_args(
        label="../outside",
        info=False,
        ready_stable_seconds=3.0,
    )

    with pytest.raises(SystemExit):
        host.collect_csi_data(args)

    assert target_resolution_attempted is False


def test_collect_allows_live_inspection_without_label(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        host,
        "_resolve_collect_target_via_discovery",
        lambda _args: calls.append("resolve"),
    )
    monkeypatch.setattr(host, "_run_live_collect", lambda _args: calls.append("run"))
    args = collect_args(
        label=None,
        info=False,
        ready_stable_seconds=3.0,
    )

    host.collect_csi_data(args)

    assert calls == ["resolve", "run"]


@pytest.mark.parametrize("label", [None, "capture"])
def test_collect_duration_expires_after_packets_stop(monkeypatch, tmp_path, private_session, label):
    clock = [0.0]
    saved_packets = []
    monkeypatch.setattr(host.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(host.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(host, "_run_post_collect_quality_checks", lambda _paths: True)
    # Exercise the recording deadline independently of startup calibration.
    monkeypatch.setattr("tools.lib.detector_loader.detector_needs_startup_calibration", lambda _kind: False)
    packet = csi_io.CSIPacket(
        timestamp=20.0,
        seq_num=0,
        num_subcarriers=64,
        iq_raw=np.ones(128, dtype=np.int8),
        device_id=1,
        device_ticks_us=10000,
        source_ip="192.0.2.1",
    )

    class Receiver:
        effective_socket_rcvbuf_bytes = None
        calls = 0
        stopped = False

        def add_callback(self, callback):
            self.callback = callback

        def run(self, **_kwargs):
            self.calls += 1
            assert self.calls <= 2, "collection exceeded its deadline without new packets"
            if self.calls == 1:
                # Waiting for the first packet does not consume recording time.
                clock[0] = 20.0
                self.callback(packet)
            else:
                clock[0] += 1.0

        def stop(self):
            self.stopped = True

    class Writer:
        def __init__(self, **_kwargs):
            pass

        def save_samples_by_device(self, packets):
            saved_packets.extend(packets)
            return [tmp_path / "capture.parquet"]

    receiver = Receiver()
    generator_stops = []
    generator = SimpleNamespace(stop=lambda: generator_stops.append(True))
    monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_args: (receiver, generator, 5555))
    monkeypatch.setattr(host, "_start_raw_http_collection", lambda *_args: None)
    monkeypatch.setattr(csi_io, "CSICollector", Writer)
    args = build_parser().parse_args([
        "collect", "--target", "192.0.2.1", "--duration", "1",
        "--ready-stable-seconds", "0",
    ])
    args.label = label
    args.direct_endpoint = "http://192.0.2.1:8080/espectre/v1"
    args.traffic_target = "192.0.2.1"

    host._run_live_collect(args)

    assert receiver.calls == 2
    assert receiver.stopped
    assert generator_stops
    assert saved_packets == ([packet] if label else [])
    assert private_session.exists() == bool(label)


@pytest.mark.parametrize("transport", ["http", "usb"])
def test_v8_cli_saves_pseudonymous_pair_without_private_metadata(
    monkeypatch, tmp_path, private_session, transport,
):
    from tools.lib.dataset_quality.pairing import PAIR_MAX_DELTA_SECONDS, refresh_pair_metadata

    root = tmp_path / "data"
    catalog = root / "recordings.json"
    monkeypatch.setattr(csi_io.dataset_metadata, "DATA_DIR", root)
    monkeypatch.setattr(csi_io.dataset_metadata, "DATASET_INFO_FILE", catalog)
    monkeypatch.setattr(csi_io, "get_git_username", lambda: pytest.fail("must not query the Git user"))
    monkeypatch.setattr(host.signal, "signal", lambda *_: None)
    monkeypatch.setattr(host, "_run_post_collect_quality_checks", lambda _paths: True)
    monkeypatch.setattr(host, "_start_raw_http_collection", lambda *_: None)
    monkeypatch.setattr(detector_loader, "detector_needs_startup_calibration", lambda _kind: False)
    clock = [86400]
    monkeypatch.setattr(host.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(host.time, "monotonic_ns", lambda: clock[0] * 1_000_000_000)
    device = 0x1122334455667788
    address = "192.0.2.1"
    endpoint = "http://192.0.2.1:8080" if transport == "http" else "/dev/cu.private-port"
    packets = [csi_io.CSIPacket(
        timestamp=1_700_000_000 + i / 100, seq_num=i + 1, num_subcarriers=64,
        iq_raw=np.arange(-64, 64, dtype=np.int8) + i, device_id=device, chip="c6",
        source_ip=address, transport=transport, transport_target=endpoint, frontend="native",
        firmware_identity="private-identity", firmware_version="private-build",
        device_ticks_us=8_000_000 + i * 10_000, wifi_rx_ts_us=(i * 10_000 - 5_000) % 2**32,
        wifi_rx_start_ts_ns=9_000_000_000 + i * 10_000_000,
        channel=6, rssi_dbm=-55, phy_mode="ht", ltf_type="ht-ltf", channel_width="20",
    ) for i in range(3)]

    def collect(label):
        receiver = MagicMock(effective_socket_rcvbuf_bytes=None)

        def run(**_kwargs):
            for packet in packets:
                receiver.add_callback.call_args.args[0](packet)
            clock[0] += 1

        receiver.run = run
        monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_: (receiver, None, 5555))
        args = build_parser().parse_args([
            "collect", "--target", address, "--label", label, "--transport", transport, "--duration", "1",
            "--ready-stable-seconds", "0", "--contributor", "private-user", "--description", "private-room",
            *(["--usb-port", endpoint] if transport == "usb" else []),
        ])
        args.direct_endpoint = "http://192.0.2.1:8080"
        args.traffic_target = address
        args.expected_discovery_device_id = device
        monkeypatch.setattr(host, "_resolve_collect_target_via_discovery", lambda args: None)
        host.collect_csi_data(args)
        return json.loads(catalog.read_text())["files"][label][-1]

    static = collect("static_presence")
    clock[0] += 59
    motion = collect("motion")
    assert static["device_id"] == motion["device_id"] != f"{device:016x}"
    assert (datetime.fromisoformat(motion["collected_at"]) - datetime.fromisoformat(static["collected_at"])).total_seconds() == 60
    files = json.loads(catalog.read_text())["files"]
    for label, entries in files.items():
        entry, = entries
        entry["dataset_role"] = "train"
        path = root / label / entry["filename"]
        sample = read_parquet_arrays(path)
        assert f"dev{entry['device_id']}" in path.name
        assert int(sample["device_id"]) == int(entry["device_id"], 16)
        assert sample["collected_at"].item() == entry["collected_at"]
        assert sample["transport"].item() == transport
        assert entry["contributor"] == ""
        for field in ("firmware_identity", "firmware_version", "endpoint", "transport_target"):
            assert sample[field].item() == entry[field] == ""
        np.testing.assert_array_equal(sample["csi_data"], [packet.iq_raw for packet in packets])
        np.testing.assert_array_equal(sample["device_ticks_us"], [1, 10001, 20001])
        first_rx = (2**32 - 5_000) % CHANNEL_SHAPE_BIN_US
        np.testing.assert_array_equal(sample["wifi_rx_ts_us"], first_rx + np.arange(3) * 10_000)
        np.testing.assert_array_equal(sample["wifi_rx_start_ts_ns"], [1, 10000001, 20000001])
        np.testing.assert_array_equal(sample["stream_seq_num"], [1, 2, 3])
        np.testing.assert_array_equal(sample["rssi_dbm"], [-55] * 3)
        assert entry["detector_admitted_packets"] == 3
    refresh_pair_metadata(files)
    assert files["static_presence"][0]["optimal_pair_motion_file"] == motion["filename"]
    assert all(packet.device_id == device and packet.transport_target == endpoint for packet in packets)
    assert json.loads(catalog.read_text())["created_at"].startswith("2100-")
    assert json.loads(catalog.read_text())["updated_at"] == motion["collected_at"]
    for marker in (address, endpoint, f"{device:016x}", str(device), "private-", json.loads(private_session.read_text())["key"]):
        assert marker not in catalog.read_text()
    clock[0] += PAIR_MAX_DELTA_SECONDS + 1
    assert collect("motion")["device_id"] != motion["device_id"]


@pytest.mark.parametrize(
    "detector",
    [
        *detector_loader.supported_detector_algorithms(),
        ",".join(detector_loader.supported_detector_algorithms()),
    ],
)
def test_collect_runs_every_supported_detector(monkeypatch, detector):
    clock = [20.0]
    monkeypatch.setattr(host.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(host.signal, "signal", lambda *_args: None)
    built = []
    load_detector_class = detector_loader.load_detector_class

    def spy_load_detector_class(kind):
        detector_class = load_detector_class(kind)
        built.append(detector_class.ALGORITHM)
        return detector_class

    monkeypatch.setattr(detector_loader, "load_detector_class", spy_load_detector_class)
    packet = csi_io.CSIPacket(
        timestamp=20.0, seq_num=0, num_subcarriers=64,
        iq_raw=np.ones(128, dtype=np.int8), device_id=1,
        device_ticks_us=10000, source_ip="192.0.2.1",
    )

    class Receiver:
        effective_socket_rcvbuf_bytes = None
        calls = 0

        def add_callback(self, callback):
            self.callback = callback

        def run(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                self.callback(packet)
            else:
                clock[0] += 1.0

        def stop(self):
            pass

    generator = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_args: (Receiver(), generator, 5555))
    monkeypatch.setattr(host, "_start_raw_http_collection", lambda *_args: None)
    args = build_parser().parse_args([
        "collect", "--target", "192.0.2.1", "--duration", "1",
        "--ready-stable-seconds", "0", "--detector", detector,
    ])
    args.label = None
    args.direct_endpoint = "http://192.0.2.1:8080/espectre/v1"
    args.traffic_target = "192.0.2.1"

    host._run_live_collect(args)

    assert set(built) == set(detector.split(","))


def test_collect_stream_error_remains_visible_after_inline_status_cleanup(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    terminal = Terminal()
    monkeypatch.setattr(host.sys, "stdout", terminal)
    monkeypatch.setattr(host.signal, "signal", lambda *_args: None)
    packet = csi_io.CSIPacket(
        timestamp=20.0, seq_num=1, num_subcarriers=64,
        iq_raw=np.ones(128, dtype=np.int8), device_id=1,
        device_ticks_us=10000, source_ip="192.0.2.1",
    )

    class Receiver:
        effective_socket_rcvbuf_bytes = None
        calls = 0

        def add_callback(self, callback):
            self.callback = callback

        def run(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                self.callback(packet)
                return
            raise RuntimeError("stream transport failed")

        def stop(self):
            pass

    generator = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_args: (Receiver(), generator, 5555))
    monkeypatch.setattr(host, "_start_raw_http_collection", lambda *_args: None)
    args = build_parser().parse_args(["collect", "--target", "192.0.2.1", "--duration", "60"])
    args.direct_endpoint = "http://192.0.2.1:8080/espectre/v1"
    args.traffic_target = "192.0.2.1"

    with pytest.raises(SystemExit) as stopped:
        host._run_live_collect(args)

    assert stopped.value.code == 1
    output = terminal.getvalue()
    # Erase the live status before printing the error, never the error itself.
    assert 0 <= output.rfind("\x1b[2K") < output.index("stream transport failed")


@pytest.mark.parametrize("motion", [False, True])
def test_collect_calibration_applies_quiet_evidence_and_rejects_motion(monkeypatch, motion):
    from tools.lib.lightweight_detector import LightweightDetector

    clock = [20.0]
    monkeypatch.setattr(host.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(host.signal, "signal", lambda *_args: None)
    if motion:
        # Every ready evaluation crosses the motion reference.
        monkeypatch.setattr("threshold.get_detector_calibration_motion_ceiling", lambda _detector: -1.0)
    applied_evidence = []
    abandoned = []
    set_adaptive_threshold = LightweightDetector.set_adaptive_threshold
    abandon = LightweightDetector.on_startup_calibration_abandoned

    def spy_set_adaptive_threshold(self, shared_threshold):
        applied_evidence.append(len(self._startup_logits))
        set_adaptive_threshold(self, shared_threshold)

    def spy_abandon(self):
        abandoned.append(True)
        abandon(self)

    monkeypatch.setattr(LightweightDetector, "set_adaptive_threshold", spy_set_adaptive_threshold)
    monkeypatch.setattr(LightweightDetector, "on_startup_calibration_abandoned", spy_abandon)

    class Receiver:
        effective_socket_rcvbuf_bytes = None
        calls = 0

        def add_callback(self, callback):
            self.callback = callback

        def run(self, **_kwargs):
            self.calls += 1
            if self.calls > 1:
                clock[0] += 1000.0
                return
            # Enough packets for a quiet calibration and for a full motion budget.
            for seq in range(4500):
                self.callback(csi_io.CSIPacket(
                    timestamp=20.0,
                    seq_num=seq,
                    num_subcarriers=64,
                    iq_raw=np.ones(128, dtype=np.int8),
                    device_id=1,
                    device_ticks_us=10000 * (seq + 1),
                    source_ip="192.0.2.1",
                ))

        def stop(self):
            pass

    generator = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(host, "_prepare_raw_http_collection", lambda *_args: (Receiver(), generator, 5555))
    monkeypatch.setattr(host, "_start_raw_http_collection", lambda *_args: None)
    args = build_parser().parse_args(["collect", "--target", "192.0.2.1", "--duration", "60"])
    args.label = None
    args.direct_endpoint = "http://192.0.2.1:8080/espectre/v1"
    args.traffic_target = "192.0.2.1"

    host._run_live_collect(args)

    if motion:
        assert applied_evidence == []
        assert abandoned
    else:
        # The threshold reads the evidence the calibration collected.
        assert len(applied_evidence) == 1 and applied_evidence[0] > 0
        assert not abandoned


def test_discovery_frontends_exclude_streamer() -> None:
    assert device_discovery.SUPPORTED_DISCOVERY_FRONTENDS == ("native", "esphome", "matter", "micro")


@pytest.mark.parametrize("advertised,expected", [
    (None, None), (b"", None), (b"bad", None), (b"00:00:00:00:00:00", None),
    (b"ff:ff:ff:ff:ff:ff", None), (b"01:22:33:44:55:66", None),
    (b"02:AA:BB:CC:DD:EE", "02:aa:bb:cc:dd:ee"),
])
def test_discovery_normalizes_optional_station_mac(advertised, expected):
    info = discovery_info(properties={b"mac_address": advertised})
    record = device_discovery._parse_record(ESPECTRE_SERVICE_TYPE, "sensor._espectre._tcp.local.", info)
    assert record is not None
    assert record.mac_address == expected
    assert record.as_serializable_dict()["mac_address"] == expected


def discovery_info(**overrides):
    properties = {
        b"device_id": b"0x1234",
        b"frontend": b"native",
        b"transport": b"http",
        b"path": b"/espectre/v1",
        b"txtvers": device_discovery.DNS_SD_TXT_SCHEMA_VERSION.encode(),
        b"protovers": device_discovery.PROTOCOL_VERSION.encode(),
        b"capabilities": b"sensing, motion, ,csi",
    }
    properties.update(overrides.pop("properties", {}))
    return SimpleNamespace(
        properties=properties,
        port=overrides.pop("port", ESPECTRE_DIRECT_PORT),
        parsed_addresses=lambda _version: overrides.get("addresses", ["192.168.1.23"]),
    )


@pytest.mark.parametrize("frontend", device_discovery.SUPPORTED_DISCOVERY_FRONTENDS)
@pytest.mark.parametrize("port", [80, ESPECTRE_DIRECT_PORT])
def test_discovery_parses_canonical_records(frontend, port):
    info = discovery_info(port=port, properties={b"frontend": frontend})
    record = device_discovery._parse_record(ESPECTRE_SERVICE_TYPE, "sensor._espectre._tcp.local.", info)

    assert record.frontend == frontend
    assert record.device_id == 0x1234
    assert record.display_id == "0000000000001234"
    assert record.target_port == port
    assert record.name == "sensor"
    assert record.chip == "unknown"
    authority = "192.168.1.23" if port == 80 else f"192.168.1.23:{port}"
    assert record.endpoint == f"http://{authority}/espectre/v1"
    assert record.events_endpoint == f"http://{authority}/espectre/v1/events"
    serialized = record.as_serializable_dict()
    assert serialized["device_id"] == record.display_id
    assert serialized["capabilities"] == ["sensing", "motion", "csi"]
    assert serialized["metadata"] == {}


@pytest.mark.parametrize("properties", [
    {b"device_id": None}, {b"device_id": b"invalid"}, {b"device_id": b"0"},
    {b"device_id": b"10000000000000000"}, {b"frontend": b"unknown"},
    {b"transport": b"mqtt"}, {b"path": b"/other"},
    {b"txtvers": b"unsupported"}, {b"protovers": b"unsupported"},
])
def test_discovery_rejects_incompatible_record_metadata(properties):
    assert device_discovery._parse_record(
        ESPECTRE_SERVICE_TYPE, "sensor._espectre._tcp.local.", discovery_info(properties=properties)
    ) is None


@pytest.mark.parametrize("service_type,overrides", [
    ("_http._tcp.local.", {}), (ESPECTRE_SERVICE_TYPE, {"addresses": []}),
    (ESPECTRE_SERVICE_TYPE, {"port": 0}), (ESPECTRE_SERVICE_TYPE, {"port": 65536}),
])
def test_discovery_rejects_unusable_service_endpoints(service_type, overrides):
    assert device_discovery._parse_record(service_type, "sensor", discovery_info(**overrides)) is None


@pytest.mark.parametrize("firmware", [b"3.0.0-rc1", b"3.0.0-rc2"])
@pytest.mark.parametrize("key_case", ["lower", "upper", "mixed"])
def test_discovery_accepts_case_insensitive_txt_and_release_announcements(firmware, key_case):
    info = discovery_info(properties={b"name": b"Office Sensor", b"firmware": firmware})
    if key_case == "upper":
        info.properties = {key.upper(): value for key, value in info.properties.items()}
    elif key_case == "mixed":
        info.properties = {key[:1].upper() + key[1:]: value for key, value in info.properties.items()}
    info.properties[b"UNKNOWN"] = b"ignored"
    service_type = "_ESpectre._TCP.LOCAL."
    service_name = "Office Sensor." + service_type
    record = device_discovery._parse_record(service_type, service_name, info)
    assert record is not None
    assert record.name == "Office Sensor"
    assert record.service_name == service_name
    assert record.service_type == service_type
    assert record.firmware == firmware.decode()
    assert record.endpoint == f"http://192.168.1.23:{ESPECTRE_DIRECT_PORT}/espectre/v1"


@pytest.mark.parametrize("first", [None, b"", b"native", b"invalid"])
def test_discovery_first_txt_key_wins_even_without_value(first):
    info = discovery_info()
    info.properties = {b"FrOnTeNd": first, **info.properties}
    record = device_discovery._parse_record(ESPECTRE_SERVICE_TYPE, "Sensor", info)
    assert (record is not None) == (first == b"native")
    assert device_discovery._decode_txt({b"NAME": None, b"name": b"Second"}, "name") is None


def test_discovery_compares_dns_names_with_ascii_case_only():
    info = discovery_info(properties={b"name": b"Office Sensor"})
    zeroconf = SimpleNamespace(get_service_info=lambda *_args, **_kwargs: info)
    listener = device_discovery._DeviceListener()
    listener.add_service(zeroconf, ESPECTRE_SERVICE_TYPE, "Office._espectre._tcp.local.")
    listener.update_service(zeroconf, ESPECTRE_SERVICE_TYPE.upper(), "OFFICE._ESPECTRE._TCP.LOCAL.")
    assert len(listener.snapshot()) == 1
    assert listener.snapshot()[0].name == "Office Sensor"
    listener.remove_service(zeroconf, ESPECTRE_SERVICE_TYPE, "office._espectre._tcp.local.")
    assert listener.snapshot() == []
    assert device_discovery._dns_key("ÄA") == "Äa"


def test_discovery_listener_updates_filters_and_removes_records():
    records = {"native": discovery_info(), "micro": discovery_info(properties={b"frontend": b"micro"})}
    zeroconf = SimpleNamespace(get_service_info=lambda _type, name, **_kwargs: records.get(name))
    listener = device_discovery._DeviceListener()
    for name in ["native", "micro", "missing", "native"]:
        listener.add_service(zeroconf, ESPECTRE_SERVICE_TYPE, name)
    assert [record.frontend for record in listener.snapshot()] == ["micro", "native"]
    assert len(listener.snapshot("native")) == 1
    records["native"] = discovery_info(properties={b"name": b"Renamed sensor", b"chip": b"c3"})
    listener.update_service(zeroconf, ESPECTRE_SERVICE_TYPE, "native")
    assert listener.snapshot("native")[0].name == "Renamed sensor"
    for name in ["native", "native"]:
        listener.remove_service(zeroconf, ESPECTRE_SERVICE_TYPE, name)
    assert listener.snapshot("native") == []
    assert len(listener.snapshot()) == 1


@pytest.mark.parametrize("has_record", [False, True])
def test_discovery_wait_uses_deadline_or_quiet_window(monkeypatch, has_record):
    clock = [0.0]
    waits = []
    monkeypatch.setattr(device_discovery.time, "monotonic", lambda: clock[0])
    zeroconf = SimpleNamespace(get_service_info=lambda *_args, **_kwargs: discovery_info())
    listener = device_discovery._DeviceListener()
    if has_record:
        listener.add_service(zeroconf, ESPECTRE_SERVICE_TYPE, "sensor")

    def wait(duration):
        waits.append(duration)
        clock[0] += duration

    monkeypatch.setattr(listener._records_changed, "wait", wait)
    listener.wait_for_quiet(2.0, 0.25)
    assert waits == [0.25 if has_record else 2.0]


@pytest.mark.parametrize("late_arrival_s", [0.9, 1.6, 5.4])
def test_discovery_default_browse_includes_delayed_devices(monkeypatch, late_arrival_s):
    clock = [0.0]
    monkeypatch.setattr(device_discovery.time, "monotonic", lambda: clock[0])
    zeroconf = SimpleNamespace(get_service_info=lambda *_args, **_kwargs: discovery_info())
    listener = device_discovery._DeviceListener()
    listener.add_service(zeroconf, ESPECTRE_SERVICE_TYPE, "first")
    pending = [late_arrival_s]

    def wait(duration):
        if pending and clock[0] + duration >= pending[0]:
            clock[0] = pending.pop()
            listener.add_service(zeroconf, ESPECTRE_SERVICE_TYPE, "later")
        else:
            clock[0] += duration

    monkeypatch.setattr(listener._records_changed, "wait", wait)
    listener.wait_for_quiet(device_discovery.DISCOVERY_TIMEOUT_S,
                            device_discovery.DISCOVERY_QUIET_WINDOW_S)
    assert len(listener.snapshot()) == 2
    assert clock[0] == device_discovery.DISCOVERY_TIMEOUT_S


def fake_discovery_network(monkeypatch, events, *, multicast_fails=False, browser_fails=False, found=None):
    """Patch Zeroconf and ServiceBrowser with one fake instance per browse mode."""
    found = {} if found is None else found
    instances = {}

    def open_discovery(*, ip_version, unicast=False):
        assert ip_version is device_discovery.IPVersion.V4Only
        mode = "unicast" if unicast else "multicast"
        if mode == "multicast" and multicast_fails:
            raise OSError("address already in use")

        def resolve(_type, name, *, timeout, question_type):
            assert timeout == 1000
            assert question_type is device_discovery.DNSQuestionType.QM
            events.append(f"resolve:{mode}:{name}")
            return discovery_info() if mode in found.get(name, ()) else None

        instances[mode] = SimpleNamespace(
            mode=mode, close=lambda: events.append(f"close:{mode}"), get_service_info=resolve,
        )
        return instances[mode]

    def browser(zeroconf, service_type, listener, *, question_type):
        assert service_type == ESPECTRE_SERVICE_TYPE
        assert question_type is device_discovery.DNSQuestionType.QM
        if browser_fails:
            raise OSError("browse failed")
        for name, modes in found.items():
            if zeroconf.mode in modes:
                listener.add_service(zeroconf, service_type, name)
        return SimpleNamespace(cancel=lambda: events.append(f"cancel:{zeroconf.mode}"))

    monkeypatch.setattr(device_discovery, "Zeroconf", open_discovery)
    monkeypatch.setattr(device_discovery, "ServiceBrowser", browser)
    monkeypatch.setattr(device_discovery._DeviceListener, "wait_for_quiet", lambda *_args: None)


@pytest.mark.parametrize("browser_fails", [False, True])
def test_discovery_closes_resources_after_browse(monkeypatch, browser_fails):
    events = []
    fake_discovery_network(monkeypatch, events, browser_fails=browser_fails,
                           found={"sensor": ("unicast", "multicast")})
    if browser_fails:
        with pytest.raises(OSError):
            device_discovery.discover_devices()
        assert events == ["close:unicast", "close:multicast"]
    else:
        result = device_discovery.discover_devices(frontend="native")
        assert len(result) == 1
        assert result[0].device_id == 0x1234
        assert events[-4:] == ["cancel:unicast", "cancel:multicast", "close:unicast", "close:multicast"]


def test_discovery_resolves_through_the_finding_browser_and_merges_results(monkeypatch):
    events = []
    # Behind an mDNS proxy, only the multicast browser sees the remote sensor.
    fake_discovery_network(monkeypatch, events, found={
        "local": ("unicast", "multicast"), "remote": ("multicast",),
    })
    result = device_discovery.discover_devices()
    assert sorted(record.service_name for record in result) == ["local", "remote"]
    assert sorted(event for event in events if event.startswith("resolve:")) == [
        "resolve:multicast:local", "resolve:multicast:remote", "resolve:unicast:local",
    ]


def test_discovery_falls_back_to_unicast_when_mdns_port_is_unavailable(monkeypatch):
    events = []
    fake_discovery_network(monkeypatch, events, multicast_fails=True, found={"sensor": ("unicast",)})
    result = device_discovery.discover_devices()
    assert [record.service_name for record in result] == ["sensor"]
    assert events == ["resolve:unicast:sensor", "cancel:unicast", "close:unicast"]


@pytest.mark.parametrize("options", [
    {"frontend": "unknown"}, {"timeout_s": 0}, {"timeout_s": float("nan")},
    {"quiet_window_s": -1}, {"quiet_window_s": float("inf")},
])
def test_discovery_validates_options_before_opening_network(monkeypatch, options):
    opened = []
    monkeypatch.setattr(device_discovery, "Zeroconf", lambda **_kwargs: opened.append(True))
    with pytest.raises(ValueError):
        device_discovery.discover_devices(**options)
    assert opened == []


def test_discovery_reports_unavailable_dependency_or_interfaces(monkeypatch):
    def unavailable(**_kwargs):
        raise OSError("no multicast interface")

    monkeypatch.setattr(device_discovery, "Zeroconf", unavailable)
    with pytest.raises(device_discovery.DeviceDiscoveryError) as error:
        device_discovery.discover_devices()
    assert isinstance(error.value.__cause__, OSError)
    monkeypatch.setattr(device_discovery, "Zeroconf", None)
    with pytest.raises(device_discovery.DeviceDiscoveryError):
        device_discovery.discover_devices()


def test_discovery_requires_explicit_selection_for_ambiguous_devices(monkeypatch):
    records = [discovered_device(device_id=1), discovered_device(device_id=2)]
    with pytest.raises(device_discovery.DeviceDiscoveryError):
        device_discovery.select_discovered_device(records, interactive=False)
    with pytest.raises(device_discovery.DeviceDiscoveryError):
        device_discovery.select_discovered_device(records, chip="s3")
    choices = iter(["", "invalid", "0", "3", "2"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(choices))
    assert device_discovery.select_discovered_device(records, frontend_label="native") == records[1]


def test_collect_explicit_esphome_target_uses_shared_direct_port(monkeypatch) -> None:
    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: "192.168.1.23")
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [])
    args = collect_args(target="espectre.local", frontend="esphome")

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == f"http://espectre.local:{ESPECTRE_DIRECT_PORT}/espectre/v1"
    assert args.traffic_target == "192.168.1.23"
    assert args.expected_discovery_device_id is None


def test_collect_explicit_endpoint_preserves_nondefault_direct_port(monkeypatch) -> None:
    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: "192.168.1.23")
    args = collect_args(target="http://espectre.local:61443/espectre/v1")

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == "http://espectre.local:61443/espectre/v1"
    assert args.traffic_target == "192.168.1.23"


def test_collect_bare_hostname_uses_discovered_esphome_port(monkeypatch) -> None:
    selected = discovered_device(frontend="esphome", port=ESPECTRE_DIRECT_PORT)
    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: selected.ip_address)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [selected])
    args = collect_args(target="espectre.local")

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == selected.endpoint
    assert args.target_frontend == "esphome"
    assert args.expected_discovery_device_id == selected.device_id


@pytest.mark.parametrize("port", [None, 80, 61443])
def test_collect_pins_hostname_and_port_for_control_and_raw_packets(monkeypatch, port):
    address = "192.168.1.23"
    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: address)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [])
    target = f"http://espectre.local:{port}" if port else "espectre.local"
    args = collect_args(target=target, no_udp=True)
    host._resolve_collect_target_via_discovery(args)
    control = MagicMock()
    control.return_value.__enter__.return_value.request.side_effect = [
        {"csi": {"protocol_version": 1, "marker": ExternalTrafficGenerator.TRAFFIC_MARKER}},
        {"accepted": True},
        {"traffic_generator_mode": "external"},
    ]
    receiver, _, _ = host._prepare_raw_http_collection(
        args, control, csi_io.DirectRawCSIReceiver, ExternalTrafficGenerator)
    expected_port = port or ESPECTRE_DIRECT_PORT
    control.assert_called_once_with(f"http://{address}:{expected_port}/espectre/v1")
    assert receiver.target_port == expected_port
    received = []
    receiver.add_callback(received.append)
    receiver._dispatch_direct_packet(csi_io.CSIPacket(
        timestamp=20.0, seq_num=1, num_subcarriers=64, iq_raw=np.ones(128, dtype=np.int8), device_id=1,
    ))
    assert received[0].source_ip == args.traffic_target == address


def test_collect_discovers_only_raw_capable_direct_devices(monkeypatch) -> None:
    raw = discovered_device(frontend="matter", device_id=0x1234)
    no_raw = discovered_device(frontend="native", device_id=0x5678, capabilities=("sensing", "motion"))
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [no_raw, raw])
    args = collect_args(target=None)

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == raw.endpoint
    assert args.traffic_target == raw.ip_address
    assert args.target_frontend == "matter"
    assert args.expected_discovery_device_id == raw.device_id


def test_collect_resolves_full_device_id_through_direct_discovery(monkeypatch) -> None:
    selected = discovered_device(device_id=0x1122334455667788)
    other = discovered_device(device_id=0x8877665544332211)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [other, selected])
    args = collect_args(target="1122334455667788")

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == selected.endpoint
    assert args.expected_discovery_device_id == selected.device_id


@pytest.mark.parametrize("source_ip", ["0.0.0.0", "239.255.0.1", "::1", "invalid"])
def test_collect_rejects_invalid_udp_source_before_changing_device_mode(source_ip) -> None:
    device = discovered_device()
    args = collect_args(direct_endpoint=device.endpoint, traffic_target=device.ip_address, source_ip=source_ip)
    control = MagicMock()

    with pytest.raises(ValueError, match="source_ip"):
        host._prepare_raw_http_collection(args, control, csi_io.DirectRawCSIReceiver, ExternalTrafficGenerator)
    control.assert_not_called()


@pytest.mark.parametrize(("no_udp", "source_ip"), [
    (False, "192.168.1.8"), (False, None), (False, ""),
    (True, "192.168.1.8"), (True, "0.0.0.0"),
])
@pytest.mark.parametrize("usb_port", [None, "COM3"])
def test_prepare_raw_collection_persists_external_before_constructing_data_plane(usb_port, no_udp, source_ip) -> None:
    calls: list[tuple[str, object]] = []

    class FakeControl:
        def __init__(self, endpoint):
            calls.append(("open", endpoint))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            calls.append(("close", None))

        def request(self, verb, resource, data=None):
            calls.append((verb, resource, data))
            if resource == "capabilities":
                return {
                    "csi": {
                        "protocol_version": 1,
                        "usb_serial_jtag": True,
                        "traffic_udp_port": 6123,
                        "marker": ExternalTrafficGenerator.TRAFFIC_MARKER,
                    }
                }
            if resource == "sensing":
                return {
                    "traffic_generator_mode": "external",
                    "csi_traffic_udp_port": 6123,
                }
            return {}

    class FakeReceiver:
        def __init__(self, endpoint, **kwargs):
            self.endpoint = endpoint
            self.kwargs = kwargs

    class FakeGenerator:
        TRAFFIC_MARKER = ExternalTrafficGenerator.TRAFFIC_MARKER

        def __init__(self, targets, **kwargs):
            self.targets = targets
            self.kwargs = kwargs

    args = SimpleNamespace(
        direct_endpoint=discovered_device().endpoint,
        traffic_target="192.168.1.23",
        source_ip=source_ip,
        pps=400,
        usb_port=usb_port,
        no_udp=no_udp,
    )

    receiver, generator, port = host._prepare_raw_http_collection(
        args, FakeControl, FakeReceiver, FakeGenerator)

    assert calls == [
        ("open", args.direct_endpoint),
        ("get", "capabilities", None),
        ("patch", "sensing", {"traffic_generator_mode": "external"}),
        ("get", "sensing", None),
        ("close", None),
    ]
    assert receiver.kwargs.get("usb_port") == usb_port
    assert receiver.endpoint == args.direct_endpoint
    if no_udp:
        assert generator is None
    else:
        assert generator.targets == [args.traffic_target]
        assert generator.kwargs == {"port": 6123, "rate_pps": 400.0, "source_ip": source_ip or None}
    assert port == 6123


@pytest.mark.parametrize("actual_id", ["0000000000001234", "0000000000009999", None])
def test_collect_verifies_discovery_before_persisting_external_mode(monkeypatch, actual_id):
    selected = discovered_device(port=80)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [selected])
    args = collect_args(target=selected.device_id_text, no_udp=True)
    host._resolve_collect_target_via_discovery(args)
    control = MagicMock()
    client = control.return_value.__enter__.return_value
    client.request.side_effect = [
        {"csi": {"protocol_version": 1, "marker": ExternalTrafficGenerator.TRAFFIC_MARKER}},
        {"device_id": actual_id},
        {"accepted": True},
        {"traffic_generator_mode": "external"},
    ]
    expected = [call("get", "capabilities"), call("get", "device")]
    if actual_id == selected.device_id_text:
        receiver, _, _ = host._prepare_raw_http_collection(
            args, control, csi_io.DirectRawCSIReceiver, ExternalTrafficGenerator)
        assert receiver.target_port == selected.port
        expected += [call("patch", "sensing", {"traffic_generator_mode": "external"}), call("get", "sensing")]
    else:
        with pytest.raises(RuntimeError, match="device_id"):
            host._prepare_raw_http_collection(args, control, csi_io.DirectRawCSIReceiver, ExternalTrafficGenerator)
    assert client.request.call_args_list == expected


def test_prepare_raw_collection_rejects_unconfirmed_persistent_mode() -> None:
    class FakeControl:
        def __init__(self, _endpoint):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def request(self, verb, resource, _data=None):
            assert verb in {"get", "patch"}
            if resource == "capabilities":
                return {
                    "csi": {
                        "protocol_version": 1,
                        "marker": ExternalTrafficGenerator.TRAFFIC_MARKER,
                    }
                }
            if resource == "sensing" and verb == "get":
                return {"traffic_generator_mode": "ping"}
            return {}

    args = SimpleNamespace(
        direct_endpoint="http://192.168.1.23/espectre/v1",
        traffic_target="192.168.1.23",
        source_ip=None,
        pps=100,
    )
    with pytest.raises(RuntimeError, match="did not persist"):
        host._prepare_raw_http_collection(args, FakeControl, object, ExternalTrafficGenerator)


def test_prepare_raw_collection_rejects_incompatible_protocol_version() -> None:
    class FakeControl:
        def __init__(self, _endpoint):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def request(self, verb, resource, _data=None):
            assert (verb, resource) == ("get", "capabilities")
            return {"csi": {"protocol_version": 2}}

    args = SimpleNamespace(
        direct_endpoint="http://192.168.1.23/espectre/v1",
        traffic_target="192.168.1.23",
        source_ip=None,
        pps=100,
    )
    with pytest.raises(RuntimeError, match="raw HTTP v1"):
        host._prepare_raw_http_collection(args, FakeControl, object, object)


@pytest.mark.parametrize("raw_capability", [
    {"protocol_version": 1, "marker": "."},
    {"protocol_version": 1, "traffic_marker": "👻"},
])
def test_prepare_raw_collection_rejects_noncanonical_marker(raw_capability) -> None:
    class FakeControl:
        def __init__(self, _endpoint):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def request(self, verb, resource, _data=None):
            assert (verb, resource) == ("get", "capabilities")
            return {"csi": raw_capability}

    args = SimpleNamespace(
        direct_endpoint="http://192.168.1.23/espectre/v1",
        traffic_target="192.168.1.23",
        source_ip=None,
        pps=100,
    )
    with pytest.raises(RuntimeError, match="canonical external traffic marker"):
        host._prepare_raw_http_collection(args, FakeControl, object, ExternalTrafficGenerator)


def test_start_raw_collection_waits_for_fresh_accepted_csi_before_http_bind(monkeypatch) -> None:
    calls: list[str] = []
    totals = iter([93, 93, 0, 1, 1, 2])

    class Control:
        def request(self, method, resource, data, *, timeout):
            assert (method, resource, data) == ("get", "diagnostics", {"fields": ["csi_accepted_total"]})
            total = next(totals)
            calls.append(f"accepted {total}")
            return {"csi_accepted_total": total}

    class FakeReceiver(csi_io.DirectRawCSIReceiver):
        def start_session(self):
            self._control = Control()
            calls.append("session")

        def bind_stream(self):
            calls.append("bind")

        def stop(self):
            calls.append("receiver_stop")

    class FakeGenerator:
        def start(self):
            calls.append("generator")

        def stop(self):
            calls.append("generator_stop")

    monkeypatch.setattr(host.time, "sleep", lambda _: None)
    host._start_raw_http_collection(FakeReceiver("localhost"), FakeGenerator())

    assert calls == [
        "session", "generator", "accepted 93", "accepted 93", "accepted 0",
        "accepted 1", "accepted 1", "accepted 2", "bind",
    ]


@pytest.mark.parametrize("fail_at", ["wait", "bind"])
def test_start_raw_collection_stops_traffic_on_startup_failure(fail_at) -> None:
    calls: list[str] = []

    class FailingReceiver:
        def start_session(self):
            calls.append("session")

        def wait_for_valid_csi(self):
            calls.append("wait")
            if fail_at == "wait":
                raise TimeoutError("wait failed")

        def bind_stream(self):
            calls.append("bind")
            raise TimeoutError("bind failed")

        def stop(self):
            calls.append("receiver_stop")

    class FakeGenerator:
        def start(self):
            calls.append("generator")

        def stop(self):
            calls.append("generator_stop")

    with pytest.raises(TimeoutError, match=f"{fail_at} failed"):
        host._start_raw_http_collection(FailingReceiver(), FakeGenerator())

    expected = ["session", "generator", "wait"]
    if fail_at == "bind":
        expected.append("bind")
    assert calls == [*expected, "generator_stop", "receiver_stop"]


@pytest.mark.parametrize("new_sample", [False, True])
def test_legacy_native_needs_a_fresh_positive_rate(monkeypatch, new_sample):
    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    def request(method, resource, data=None, **kwargs):
        if data is None:
            return {"fields": [{"name": "csi_accepted_pps"}]}
        accepted = 99 if new_sample and now >= 0.5 else 100
        return {"csi_accepted_pps": accepted, "csi_callback_pps": 105}

    receiver = csi_io.DirectRawCSIReceiver("localhost")
    receiver._frontend = "native"
    receiver._control = SimpleNamespace(request=request)
    monkeypatch.setattr(host.time, "monotonic", lambda: now)
    monkeypatch.setattr(host.time, "sleep", advance)
    if new_sample:
        receiver.wait_for_valid_csi(timeout=1.0)
        assert now == 0.5
    else:
        with pytest.raises(TimeoutError, match="fresh CSI"):
            receiver.wait_for_valid_csi(timeout=1.0)


def test_wait_for_valid_csi_times_out_on_unchanged_counter(monkeypatch):
    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    receiver = csi_io.DirectRawCSIReceiver("localhost")
    receiver._control = SimpleNamespace(request=lambda *args, **kwargs: {"csi_accepted_total": 99})
    monkeypatch.setattr(host.time, "monotonic", lambda: now)
    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(TimeoutError, match="fresh CSI"):
        receiver.wait_for_valid_csi(timeout=1.0)
    assert now == 1.0


@pytest.mark.parametrize("target", ["https://espectre.local/espectre/v1", "http://"])
def test_collect_rejects_unusable_direct_targets(target, capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        host._resolve_collect_target_via_discovery(collect_args(target=target))

    assert exit_info.value.code == 1
    assert "Invalid Direct target" in capsys.readouterr().out


def test_collect_reports_an_unresolvable_hostname(monkeypatch, capsys) -> None:
    def fail(_host):
        raise OSError("no such host")

    monkeypatch.setattr(host.socket, "gethostbyname", fail)

    with pytest.raises(SystemExit) as exit_info:
        host._resolve_collect_target_via_discovery(collect_args(target="missing.local"))

    assert exit_info.value.code == 1
    assert "Cannot resolve Direct target missing.local" in capsys.readouterr().out


def test_collect_falls_back_to_the_default_port_when_discovery_is_unavailable(monkeypatch) -> None:
    def unavailable(**_kwargs):
        raise device_discovery.DeviceDiscoveryError("mDNS unavailable")

    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: "192.168.1.23")
    monkeypatch.setattr(host, "discover_devices", unavailable)
    args = collect_args(target="espectre.local")

    host._resolve_collect_target_via_discovery(args)

    assert args.direct_endpoint == f"http://espectre.local:{ESPECTRE_DIRECT_PORT}/espectre/v1"
    assert args.target_frontend == "unknown"


def test_collect_ignores_an_ambiguous_discovery_match_for_a_hostname(monkeypatch) -> None:
    first = discovered_device(device_id=0x1)
    second = discovered_device(device_id=0x2)
    monkeypatch.setattr(host.socket, "gethostbyname", lambda _host: first.ip_address)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [first, second])
    args = collect_args(target="espectre.local")

    host._resolve_collect_target_via_discovery(args)

    assert args.expected_discovery_device_id is None


def test_collect_exits_when_discovery_itself_fails(monkeypatch, capsys) -> None:
    def unavailable(**_kwargs):
        raise device_discovery.DeviceDiscoveryError("mDNS unavailable")

    monkeypatch.setattr(host, "discover_devices", unavailable)

    with pytest.raises(SystemExit) as exit_info:
        host._resolve_collect_target_via_discovery(collect_args(target=None))

    assert exit_info.value.code == 1
    assert "mDNS unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("frontend, label", [(None, "raw-capable Direct"), ("matter", "Matter")])
def test_collect_exits_when_no_raw_capable_device_is_discovered(monkeypatch, capsys, frontend, label) -> None:
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [])

    with pytest.raises(SystemExit) as exit_info:
        host._resolve_collect_target_via_discovery(collect_args(target=None, frontend=frontend))

    assert exit_info.value.code == 1
    assert f"No {label} devices discovered" in capsys.readouterr().out


def test_collect_lets_the_operator_choose_among_several_devices(monkeypatch) -> None:
    first = discovered_device(device_id=0x1)
    second = discovered_device(device_id=0x2)
    monkeypatch.setattr(host, "discover_devices", lambda **_kwargs: [first, second])
    monkeypatch.setattr(host, "choose_device_interactively", lambda records, **_kwargs: records[1])
    args = collect_args(target=None)

    host._resolve_collect_target_via_discovery(args)

    assert args.expected_discovery_device_id == second.device_id
    assert args.target == second.ip_address


def test_collect_exits_when_device_selection_is_cancelled(monkeypatch) -> None:
    def cancel(_records, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(
        host, "discover_devices",
        lambda **_kwargs: [discovered_device(device_id=0x1), discovered_device(device_id=0x2)],
    )
    monkeypatch.setattr(host, "choose_device_interactively", cancel)

    with pytest.raises(SystemExit) as exit_info:
        host._resolve_collect_target_via_discovery(collect_args(target=None))

    assert exit_info.value.code == 1


@pytest.mark.parametrize("device_id, expected", [(None, "unknown"), (0x1234, "0000000000001234")])
def test_expected_device_id_is_rendered_as_sixteen_hex_digits(device_id, expected) -> None:
    assert host._format_expected_device_id(device_id) == expected


def test_collection_countdown_is_skipped_without_a_delay(monkeypatch) -> None:
    monkeypatch.setattr(host.time, "sleep", lambda _seconds: pytest.fail("must not sleep"))

    host._wait_before_collection(0)


def test_collection_countdown_sleeps_in_steps_of_at_most_one_second(monkeypatch) -> None:
    sleeps = []
    monkeypatch.setattr(host.time, "sleep", sleeps.append)

    host._wait_before_collection(2.5)

    assert sleeps == [1.0, 1.0, 0.5]


@pytest.mark.parametrize("bad_pps", [0, -5])
def test_prepare_raw_collection_rejects_a_non_positive_rate(bad_pps) -> None:
    args = SimpleNamespace(
        direct_endpoint="http://192.168.1.23/espectre/v1",
        traffic_target="192.168.1.23",
        source_ip=None,
        pps=bad_pps,
    )

    with pytest.raises(ValueError, match="must be > 0 pps"):
        host._prepare_raw_http_collection(args, object, object, ExternalTrafficGenerator)


def test_post_collect_quality_orders_issues_by_priority() -> None:
    names = ["stream_seq_gaps", "other", "temporal_occupancy", "inter_packet_gap", "stream_seq_max_gap"]

    ordered = sorted(
        (SimpleNamespace(name=name) for name in names),
        key=host._post_collect_quality_issue_sort_key,
    )

    assert [result.name for result in ordered] == [
        "temporal_occupancy", "stream_seq_max_gap", "inter_packet_gap", "stream_seq_gaps", "other",
    ]


def _quality_result(name, status, message=""):
    return SimpleNamespace(name=name, status=status, message=message)


def test_post_collect_quality_fails_only_when_a_check_fails(monkeypatch, tmp_path, capsys) -> None:
    outcomes = {
        "clean.csv": [_quality_result("a", "PASS")],
        "warned.csv": [_quality_result("temporal_occupancy", "WARN", "low"), _quality_result("b", "PASS")],
        "failed.csv": [_quality_result("inter_packet_gap", "FAIL", "gap")],
    }

    def validate(path, **_kwargs):
        return outcomes[path.name]

    monkeypatch.setattr("tools.lib.dataset_quality.capture.validate_capture_file", validate)

    assert host._run_post_collect_quality_checks([tmp_path / "clean.csv", tmp_path / "warned.csv"]) is True
    assert host._run_post_collect_quality_checks([tmp_path / "failed.csv"]) is False
    output = capsys.readouterr().out
    assert "clean.csv: quality checks all pass" in output
    assert "1 warn, 0 fail" in output
    assert "inter_packet_gap: gap" in output


def test_post_collect_quality_skips_files_it_cannot_validate(monkeypatch, tmp_path, capsys) -> None:
    def broken(_path, **_kwargs):
        raise ValueError("unreadable")

    monkeypatch.setattr("tools.lib.dataset_quality.capture.validate_capture_file", broken)

    assert host._run_post_collect_quality_checks([tmp_path / "broken.csv"]) is True
    assert "quality checks skipped (unreadable)" in capsys.readouterr().out


def test_post_collect_quality_is_available_in_a_source_checkout(capsys) -> None:
    assert host._run_post_collect_quality_checks([]) is True

    assert "unavailable" not in capsys.readouterr().out


def test_dataset_stats_explain_how_to_collect_when_empty(capsys) -> None:
    host._print_dataset_catalog_stats({"environments": [], "chips": []})

    assert "No samples collected yet." in capsys.readouterr().out


def test_dataset_stats_total_every_environment(capsys) -> None:
    stats = {
        "chips": ["c3", "s3"],
        "total_samples": 7,
        "environments": [{
            "environment": "lab",
            "total_samples": 7,
            "rows": [
                {"label": "baseline", "counts": {"c3": 2, "s3": 1}, "total": 3},
                {"label": "wave", "counts": {"c3": 1, "s3": 3}, "total": 4},
            ],
        }],
    }

    host._print_dataset_catalog_stats(stats)

    output = capsys.readouterr().out
    assert "lab" in output
    rows = {line.split()[0]: line.split()[1:] for line in output.splitlines() if line.strip()[:1].isalpha()}
    assert rows["baseline"] == ["2", "1", "3"]
    assert rows["wave"] == ["1", "3", "4"]
    assert "Grand total:" in output


def test_collect_mixed_saves_excluded_capture_and_counts_it_in_info(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(csi_io.dataset_metadata, "DATA_DIR", tmp_path)
    monkeypatch.setattr(csi_io.dataset_metadata, "DATASET_INFO_FILE", tmp_path / "dataset_info.json")
    args = build_parser().parse_args(["collect", "--label", "mixed"])
    packet = csi_io.CSIPacket(
        timestamp=1.0,
        seq_num=1,
        num_subcarriers=64,
        iq_raw=np.ones(128, dtype=np.int8),
        chip="c5",
        device_id=1,
        device_ticks_us=10000,
        phy_mode="vht",
        ltf_type="vht-ltf",
        channel_width="20",
    )

    path = csi_io.CSICollector(label=args.label, contributor="tester").save_sample([packet])

    assert path.parent == tmp_path / "mixed"
    archive = read_parquet_arrays(path)
    assert archive["label"].item() == "mixed"
    info = csi_io.dataset_metadata.load_dataset_info()
    assert info["labels"]["mixed"]["description"]
    entry, = info["files"]["mixed"]
    assert entry["filename"] == path.name
    assert entry["dataset_role"] == "exclude"
    host.collect_csi_data(build_parser().parse_args(["collect", "--info"]))
    assert ["mixed", "1", "1"] in [line.split() for line in capsys.readouterr().out.splitlines()]


def test_dataset_info_prints_the_catalog_statistics(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "tools.lib.dataset_metadata.get_dataset_catalog_stats",
        lambda: {"environments": [], "chips": []},
    )

    host._show_dataset_info()

    assert "No samples collected yet." in capsys.readouterr().out


def test_collect_rejects_a_negative_ready_gate_before_any_work(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        host.collect_csi_data(collect_args(ready_stable_seconds=-1))

    assert exit_info.value.code == 1
    assert "Ready gate seconds must be >= 0" in capsys.readouterr().out
