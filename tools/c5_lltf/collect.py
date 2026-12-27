#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Capture paired C5 LLTF trials with one USB receiver and a Native reference.

The Native reference always uses CSI1 with a host monotonic timestamp in
nanoseconds. The USB receiver can instead save original V9 records to Parquet.
Never join streams by sequence number. The two device clocks are independent.
"""

import argparse
import json
import re
import select
import struct
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass
from enum import IntEnum
from functools import partial
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory

import serial

from tools.home_assistant_addon.espectre_traffic_generator import ExternalTrafficGenerator
from tools.lib.csi_io import (
    DirectRawCSIReceiver,
    NOISE_FLOOR_INVALID_DBM,
    RAW_CSI_FLAG_FIRST_WORD_INVALID,
    V9ParquetWriter,
    iter_v9_packets,
)

from .inspect_capture import LENGTHS, SAMPLE, summarize
from .reference import reference

MAGIC = b"LLF2"
HELLO = struct.Struct("<4s6sBB")
REQUEST = struct.Struct("<BB6s")
HOST_TIME = struct.Struct("<Q")
ROLES = ("external", "wifi_raw")
TIMEOUT = 5
MAX_ATTEMPTS = 3
MIN_PREFLIGHT_PPS = 50


class Trial(IntEnum):
    """Request roles in the ESP32-C5 LLF2 lab firmware."""

    LEGACY = 1
    PEER = 9
    PEER_AND_AP = 10
    AP = 11
    ACK = 12

    @property
    def source(self):
        return {self.AP: "ap_unicast", self.ACK: "ack"}.get(self, "direct_peer")

    @property
    def needs_markers(self):
        return self in (self.AP, self.PEER_AND_AP)


def schedule_trial(args, kind, ordinal):
    """Keep the same source order at both precisions, then reverse the order."""
    if args.cycle_sources:
        pair, position = divmod(ordinal - 1, 6)
        order = (Trial.PEER, Trial.AP, Trial.ACK)
        if pair % 2:
            order = order[::-1]
        return order[position % 3], 12 if position < 3 else 8
    fixed = args.fixed_12 and kind == "block"
    role = Trial.PEER_AND_AP if args.ap_pps else Trial.PEER if args.record_version == 9 else Trial.LEGACY
    return role, 12 if fixed or ordinal % 2 else 8


def stop_usb(port):
    with suppress(serial.SerialException):
        port.write(b"X")


def usb_hello(port):
    # ROM and bootloader logs can arrive after the host flushes the port.
    # Only resynchronize during the greeting, never inside a measurement.
    window = bytearray()
    deadline = time.monotonic() + 30
    port.timeout = 0.25
    while time.monotonic() < deadline:
        window.extend(port.read(1))
        if window.endswith(MAGIC):
            port.timeout = 1
            tail = port.read(HELLO.size - 4)
            if len(tail) == HELLO.size - 4:
                return HELLO.unpack(MAGIC + tail)
            break
        del window[:-3]
    raise TimeoutError("Missing USB greeting. Check the firmware and Wi-Fi association")


def handshake(stack, stop, port, args, identity, bits, role, *, associate_profile=False):
    sock, sender, remote_channel, target, bssid = stack.enter_context(reference(args.wifi_raw, args.sender_mac))
    allowed = range(1, 15) if args.band == "2g" else range(32, 178)
    if remote_channel not in allowed:
        raise ValueError(f"Wi-Fi Raw channel {remote_channel} is outside the requested {args.band} band")
    if not port.is_open:
        port.open()
    # Cancel an earlier interrupted request or capture before a fresh greeting.
    port.write(b"X")
    time.sleep(0.25)
    port.reset_input_buffer()
    address = bytes([remote_channel]) + bssid
    port.write(b"LPF3" + address + bytes([role]) if associate_profile else MAGIC + address)
    _, mac, channel, status = usb_hello(port)
    if status:
        errors = {1: "No stored Native Wi-Fi settings", 2: "Association failed. Check BSSID pinning",
                  3: "Invalid USB request", 4: "Radio is not ready"}
        if associate_profile:
            # LPF3 reports the negotiated ESP-IDF wifi_phy_mode_t plus 16.
            modes = ("LR", "11b", "11g", "11a", "HT20", "HT40", "HE20", "VHT20")
            if 16 <= status < 16 + len(modes):
                raise ValueError(f"{role.name} unavailable, negotiated {modes[status - 16]} (status {status})")
        raise ValueError(errors.get(status, f"USB handshake failed with status {status}"))
    if any(len(addr) != 6 or not any(addr) or addr[0] & 1 for addr in (mac, sender)):
        raise ValueError("Expected two valid station addresses")
    if mac == sender or mac != target:
        raise ValueError("The Wi-Fi Raw target must be the external USB station")
    if remote_channel != channel:
        raise ValueError(f"Expected a common {args.band} channel, got {channel} and {remote_channel}")
    if identity and identity != (mac, sender, channel, bssid):
        raise ValueError("Station identity, access point, or channel changed during the session")
    port.timeout = 3
    port.write(REQUEST.pack(role, bits, sender))
    if port.read(1) != b"K":
        raise ValueError("USB receiver rejected the capture request")
    stop.callback(stop_usb, port)
    ap_target = None
    if role.needs_markers:
        address = port.read(4)
        if len(address) != 4:
            raise ConnectionError("Missing USB station address")
        ap_target = IPv4Address(address)
    port.timeout = 0
    # Start Direct only after the external radio is associated and sending ACKs.
    sock.settimeout(TIMEOUT)
    sock.sendall(b"K")
    sock.setblocking(False)
    return (port, sock), (mac, sender, channel, bssid), ap_target


@dataclass
class Stream:
    file: str
    bits: int
    count: int = 0
    gaps: int | None = 0
    queue_drops: int = 0
    max_gap_us: int = 0
    first_ns: int = 0
    last_ns: int = 0
    last_device_us: int = 0
    first_seq: int = -1
    last_seq: int = -1

    def add(self, data: bytes, received_ns: int, role: int, channel: int):
        magic, origin, bits, ch, _, _, _, size, reserved, seq, _, us, drops, payload = SAMPLE.unpack(data)
        if (magic, origin, bits, ch, reserved) != (b"CSI1", role, self.bits, channel, 0):
            raise ValueError(f"{ROLES[role - 1]} sent an unexpected record header")
        if size not in LENGTHS[self.bits] or any(payload[size:]):
            raise ValueError(f"Invalid {self.bits}-bit LLTF payload (length {size})")
        self.track(seq, us, drops, received_ns)

    def track(self, seq, us, drops, received_ns):
        """Track validated samples without projecting wider V9 payloads into CSI1."""
        if self.count:
            step = (seq - self.last_seq) & 0xFFFFFFFF
            if not 0 < step < 2**31 or us < self.last_device_us:
                raise ValueError("Unexpected device clock or sequence reset")
            self.max_gap_us = max(self.max_gap_us, us - self.last_device_us)
            if self.gaps is not None:
                self.gaps += step - 1
        else:
            self.first_ns = received_ns
            self.first_seq = seq
        self.count += 1
        self.last_seq, self.last_ns = seq, received_ns
        self.last_device_us, self.queue_drops = us, drops


def _sample_v9(packet) -> bytes:
    """Project a validated USB packet for the existing C5 quality checks only."""
    noise = NOISE_FLOOR_INVALID_DBM if packet.noise_floor_dbm is None else packet.noise_floor_dbm
    return SAMPLE.pack(
        b"CSI1", 1, packet.v9.precision, packet.channel, packet.v9.rate, packet.rssi_dbm, noise,
        len(packet.raw_payload), 0, packet.seq_num, packet.wifi_rx_ts_us or 0, packet.device_ticks_us,
        packet.raw_drop_total, packet.raw_payload,
    )


class UsbV9:
    """Read an LLF2-armed V9 stream without opening a second Direct session."""

    def __init__(self, stack, output, stem, segment, stream, ap_target, ap_pps, role):
        self.stream = stream
        self.channel = segment["channel"]
        self.source = role.source
        self.phy = "legacy" if role == Trial.ACK else ("ht" if self.channel <= 14 else "vht")
        self.stats = segment["usb_v9"] = {"records": 0, "sequence_gaps": 0, "groups": {}}
        self.primary = stack.enter_context(V9ParquetWriter(output / stream.file))
        self.ap = self.generator = None
        if role.needs_markers:
            name = stream.file
            if role == Trial.PEER_AND_AP:
                # AP packets share the sequence with peer packets.
                stream.gaps = None
                name = f"{stem}-ap_unicast.parquet"
                self.ap = stack.enter_context(V9ParquetWriter(output / name))
            else:
                ap_pps = 100
            self.stats["ap"] = dict(file=name, requested_pps=ap_pps, records=0)
            if (ap_target.is_multicast or ap_target.is_unspecified or ap_target.is_loopback
                    or ap_target.is_reserved):
                self.stats["ap"]["error"] = "USB station did not supply a usable unicast address"
            else:
                try:
                    self.generator = stack.enter_context(
                        ExternalTrafficGenerator([str(ap_target)], rate_pps=ap_pps, protocol="udp")
                    )
                except (OSError, RuntimeError, ValueError):
                    self.stats["ap"]["error"] = "UDP marker sender failed to start"
        # feed_raw validates the canonical frame prefix, session, counters,
        # record header, and payload without any network I/O.
        self.receiver = DirectRawCSIReceiver("localhost", record_version=9, buffer_size=1, derive_complex=False)
        self.receiver.add_callback(self.write)

    def write(self, packet):
        meta = packet.v9
        if (packet.chip != "C5" or packet.device_id is not None or not packet.csi_fresh
                or packet.channel != self.channel or packet.channel_width != "20"
                or packet.phy_mode != self.phy
                or packet.ltf_type != "lltf" or packet.raw_flags & RAW_CSI_FLAG_FIRST_WORD_INVALID
                or meta.precision != self.stream.bits or meta.layout != (5 if self.stream.bits == 12 else 4)
                or meta.estimate_count != 1 or packet.device_ticks_us is None):
            raise ValueError("Unexpected USB C5 LLTF V9 sample")
        packet.transport = "usb"
        packet.frontend = "c5_lltf"
        if meta.source_name == self.source:
            self.stream.add(_sample_v9(packet), packet.host_monotonic_ns, 1, self.channel)
            self.primary.write(packet)
        elif meta.source_name == "ap_unicast" and self.ap is not None:
            self.ap.write(packet)
        else:
            raise ValueError("Unexpected USB V9 traffic source")
        if meta.source_name == "ap_unicast":
            self.stats["ap"]["records"] += 1
        self.record_stats(packet)

    def record_stats(self, packet):
        meta = packet.v9
        group = self.stats["groups"].setdefault(meta.source_name, dict(
            band=meta.band_name, phy=packet.phy_mode, yes=0, no=0, unknown=0,
        ))
        group[meta.stbc_name] += 1
        self.stats.update(records=self.receiver.packet_count, sequence_gaps=self.receiver.dropped_count,
                          queue_drops=packet.raw_drop_total, backpressure=packet.raw_send_backpressure_total,
                          last_seq=packet.raw_stream_sequence)
        return group

    def progress(self):
        if self.generator is not None:
            self.stats["ap"].update(sent=self.generator.sent_packets, errors=self.generator.send_errors)
            if self.generator.error:
                self.stats["ap"]["error"] = "UDP marker sender stopped unexpectedly"


def drain(sources, files, streams, segment, seconds, save, usb=None):
    start = time.monotonic_ns()
    segment.update(start_ns=start, start_unix_ns=time.time_ns(), status="capturing")
    deadline = start + int(seconds * 1e9)
    buffers = [bytearray(), bytearray()]
    next_progress = start
    try:
        while (now := time.monotonic_ns()) < deadline:
            if now >= next_progress:
                for file in files:
                    if file is not None:
                        file.flush()
                if usb:
                    usb.progress()
                save()
                next_progress = now + 60_000_000_000
            for name, stream in zip(ROLES, streams, strict=True):
                if now - (stream.last_ns or start) > TIMEOUT * 1e9:
                    raise TimeoutError(f"{name} produced no complete CSI records for {TIMEOUT} s")
            ready, _, _ = select.select(sources, [], [], min(0.25, (deadline - now) / 1e9))
            for source in ready:
                i = sources.index(source)
                try:
                    chunk = source.read(16384) if i == 0 else source.recv(16384)
                except BlockingIOError:
                    continue
                received = time.monotonic_ns()
                if not chunk:
                    if i == 0:
                        raise serial.SerialException("USB receiver disconnected")
                    raise ConnectionError(f"{ROLES[i]} disconnected")
                if i == 0 and usb:
                    usb.receiver.feed_raw(chunk)
                    continue
                buffer = buffers[i]
                buffer.extend(chunk)
                while len(buffer) >= SAMPLE.size:
                    data = bytes(buffer[:SAMPLE.size])
                    del buffer[:SAMPLE.size]
                    streams[i].add(data, received, i + 1, segment["channel"])
                    files[i].write(HOST_TIME.pack(received) + data)
    finally:
        segment["end_ns"] = time.monotonic_ns()
        if usb:
            usb.progress()
    for name, stream in zip(ROLES, streams, strict=True):
        if not stream.count:
            raise TimeoutError(f"No data from {name}")


def validate_preflight(output, segment, streams, seconds):
    results = segment["preflight"] = {}
    errors = []
    for role, stream in zip(ROLES, streams, strict=True):
        path = output / stream.file
        if path.suffix == ".parquet":
            # Check exactly the driver bytes retained on disk. Keep no duplicate
            # CSI1 stream after the short preflight.
            with TemporaryDirectory(dir=output) as temp:
                projection = Path(temp) / "preflight.bin"
                with projection.open("xb") as file:
                    for packet in iter_v9_packets(path):
                        file.write(HOST_TIME.pack(packet.host_monotonic_ns) + _sample_v9(packet))
                result = summarize(projection)
            # The direct projection omits AP records in the shared sequence.
            if stream.gaps is None:
                result["gaps"] = None
        else:
            result = summarize(path)
        result["file"] = stream.file
        results[role] = result
        if result["count"] - result["zero_packets"] < MIN_PREFLIGHT_PPS * seconds:
            errors.append(f"{role} below {MIN_PREFLIGHT_PPS} usable packets/s")
        for warning in result["warnings"]:
            print(f"Preflight {role}: {warning}", flush=True)
            if warning != "zero-energy packets":
                errors.append(f"{role} {warning}")
    if errors:
        raise ValueError("Preflight failed: " + ", ".join(errors))


def write_summary(output: Path, summary: dict):
    tmp = output / ".summary.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output / "summary.json")


def report(output, summary, segment, streams, stem):
    now = segment.get("end_ns", time.monotonic_ns())
    elapsed = max((now - segment.get("start_ns", now)) / 1e9, 0.001)
    stats = {name: dict(asdict(stream), pps=round(stream.count / elapsed, 2))
             for name, stream in zip(ROLES, streams, strict=True)}
    segment["streams"] = stats
    write_summary(output, summary)
    rates = "  ".join(f"{name} {s['bits']}b {s['count']} packets {s['pps']} pps"
                      + (f" {s['gaps']} missing" if s["gaps"] is not None else "")
                      for name, s in stats.items())
    usb = segment.get("usb_v9", {})
    if "ap" in usb:
        ap = usb["ap"]
        rates += f"  AP {ap['records']} packets  USB combined {usb['sequence_gaps']} missing"
        if ap.get("error") or ap.get("errors"):
            rates += f"  {ap.get('error', 'UDP marker errors')} ({ap.get('errors', 0)})"
        if not ap["records"] and segment["status"] != "capturing":
            rates += "  WARNING: no AP samples"
    print(f"{stem} {segment['source']} {segment['status']}  {rates}", flush=True)


def run(args, output: Path, summary: dict):
    identity = None
    # On macOS each close/open cycle can reset the USB station. Leave the
    # same handle open when reconfiguring the measurement between blocks.
    port = serial.Serial(None, 115200, timeout=0, write_timeout=1, exclusive=True)
    port.port = args.external

    def block(kind, ordinal, seconds):
        nonlocal identity
        role, precision = schedule_trial(args, kind, ordinal)
        bits = (precision, 8)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            stem = f"{kind}-{ordinal:04d}-{attempt:02d}"
            streams = [Stream(f"{stem}-{name}.bin", width)
                       for name, width in zip(ROLES, bits, strict=True)]
            if args.record_version == 9:
                suffix = role.source if args.cycle_sources else "external"
                streams[0].file = f"{stem}-{suffix}.parquet"
            segment = dict(kind=kind, ordinal=ordinal, attempt=attempt, source=role.source, status="connecting")
            summary["segments"].append(segment)
            save = partial(report, output, summary, segment, streams, stem)
            try:
                # Stop the radio before finalizing Parquet footers, which can
                # otherwise leave a full USB queue for the next greeting.
                with ExitStack() as stack, ExitStack() as stop:
                    sources, identity, ap_target = handshake(stack, stop, port, args, identity, precision, role)
                    segment["channel"] = identity[2]
                    usb = None
                    if args.record_version == 9:
                        usb = UsbV9(stack, output, stem, segment, streams[0], ap_target, args.ap_pps, role)
                    files = [None if usb and i == 0 else stack.enter_context((output / stream.file).open("xb"))
                             for i, stream in enumerate(streams)]
                    drain(sources, files, streams, segment, seconds, save, usb)
                if kind == "preflight":
                    validate_preflight(output, segment, streams, seconds)
                segment["status"] = "complete"
                return
            except (ConnectionError, TimeoutError, serial.SerialException) as exc:
                segment.update(status="partial", error=str(exc))
                if isinstance(exc, serial.SerialException):
                    port.close()
                if attempt == MAX_ATTEMPTS:
                    raise
                if kind == "block" and "start_ns" in segment:
                    seconds -= (segment["end_ns"] - segment["start_ns"]) / 1e9
                    if seconds <= 0:
                        raise
            except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
                segment.update(status="failed", error=str(exc))
                raise
            finally:
                save()
            time.sleep(2)

    try:
        if not args.skip_preflight:
            for ordinal in range(1, 7 if args.cycle_sources else 3):
                block("preflight", ordinal, args.preflight_seconds)
        if not args.check_only:
            interval = args.block_seconds // 3 if args.cycle_sources else args.block_seconds
            for i, offset in enumerate(range(0, args.duration, interval), 1):
                block("block", i, min(args.duration - offset, interval))
    finally:
        port.close()


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return number


def station_mac(value: str) -> bytes:
    if not re.fullmatch(r"(?:[a-fA-F0-9]{2}:){5}[a-fA-F0-9]{2}", value):
        raise argparse.ArgumentTypeError("expected six colon-separated hexadecimal octets")
    mac = bytes.fromhex(value.replace(":", ""))
    if not any(mac) or mac[0] & 1:
        raise argparse.ArgumentTypeError("expected a unicast station address")
    return mac


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", required=True, metavar="PORT", help="C5 USB Serial/JTAG device")
    parser.add_argument("--wifi-raw", required=True, metavar="HOST", help="Native Wi-Fi Raw sender")
    parser.add_argument("--sender-mac", required=True, type=station_mac,
                        help="Wi-Fi Raw sender's station MAC in colon-separated hex")
    parser.add_argument("--band", required=True, choices=["2g", "5g"])
    parser.add_argument("--record-version", type=int, choices=(8, 9), default=8,
                        help="USB record format: legacy lab CSI1 (8, default) or V9 Parquet (9)")
    parser.add_argument("--ap-pps", type=int, help="V9 only: request separate AP unicast samples at 1-100 UDP markers/s")
    parser.add_argument("--cycle-sources", action="store_true",
                        help="Split each V9 precision block into peer, AP unicast (100 pps), and ACK trials. "
                             "Reverse their order after each 12/8-bit pair.")
    parser.add_argument("--duration", type=positive, help="Collection seconds excluding preflight")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--block-seconds", type=positive,
                          help="Alternate 12 and 8 bits every N seconds (default 3600 for V9, 1800 for CSI1)")
    schedule.add_argument("--fixed-12", action="store_true",
                          help="Collect one continuous 12-bit block after both preflight checks")
    parser.add_argument("--output", type=Path, help="New private session directory")
    parser.add_argument("--preflight-seconds", type=positive, default=10)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true", help="Run all preflight blocks and stop")
    checks.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args(argv)
    if not args.check_only and not args.duration:
        parser.error("--duration is required unless --check-only is set")
    if args.ap_pps is not None and (args.record_version != 9 or not 1 <= args.ap_pps <= 100):
        parser.error("--ap-pps requires --record-version 9 and a rate between 1 and 100")
    if args.block_seconds is None:
        args.block_seconds = 3600 if args.record_version == 9 else 1800
    if args.cycle_sources:
        if args.record_version != 9 or args.ap_pps is not None or args.fixed_12:
            parser.error("--cycle-sources requires V9 and cannot be combined with --ap-pps or --fixed-12")
        if args.block_seconds % 3:
            parser.error("--cycle-sources requires --block-seconds divisible by three")
    if args.fixed_12 and args.duration:
        args.block_seconds = args.duration
    if not args.external.startswith("/dev/"):
        parser.error("--external must be a USB serial device under /dev/")
    output = args.output or Path(".tmp/experiments") / f"c5-lltf-{time.time_ns()}"
    try:
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        print(f"Saving private paired capture in {output}", flush=True)
        summary = dict(format="CSI1", host_clock="monotonic_ns", record_bytes=HOST_TIME.size + SAMPLE.size,
                       band=args.band, block_seconds=args.block_seconds, fixed_12=args.fixed_12,
                       duration_s=0 if args.check_only else args.duration,
                       preflight_s=0 if args.skip_preflight else args.preflight_seconds,
                       status="running", segments=[])
        if args.record_version == 9:
            del summary["record_bytes"]
            summary.update(format="V9+CSI1", external_record_version=9, reference_record_version=8,
                           reference_record_bytes=HOST_TIME.size + SAMPLE.size, ap_pps=args.ap_pps,
                           cycle_sources=args.cycle_sources)
        try:
            run(args, output, summary)
            summary["status"] = "complete"
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt):
            summary["status"] = "failed"
            raise
        finally:
            write_summary(output, summary)
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        print(f"Stopped: {exc or 'interrupted'}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
