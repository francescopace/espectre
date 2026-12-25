#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Capture paired C5 LLTF trials with one USB receiver and a Native reference.

Each entry is a host monotonic timestamp in nanoseconds followed by one
unchanged CSI1 record. The two device clocks are independent. Never join
the two streams by sequence number, which counts local samples only.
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
from functools import partial
from pathlib import Path

import serial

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


def handshake(stack, port, args, identity, bits):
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
    port.write(MAGIC + bytes([remote_channel]) + bssid)
    _, mac, channel, status = usb_hello(port)
    if status:
        errors = {1: "No stored Native Wi-Fi settings", 2: "Association failed. Check BSSID pinning",
                  3: "Invalid USB request", 4: "Radio is not ready"}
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
    port.write(REQUEST.pack(1, bits, sender))
    if port.read(1) != b"K":
        raise ValueError("USB receiver rejected the capture request")
    stack.callback(stop_usb, port)
    port.timeout = 0
    # Start Direct only after the external radio is associated and sending ACKs.
    sock.settimeout(TIMEOUT)
    sock.sendall(b"K")
    sock.setblocking(False)
    return (port, sock), (mac, sender, channel, bssid)


@dataclass
class Stream:
    file: str
    bits: int
    count: int = 0
    gaps: int = 0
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
        if self.count:
            step = (seq - self.last_seq) & 0xFFFFFFFF
            if not 0 < step < 2**31 or us < self.last_device_us:
                raise ValueError("Unexpected device clock or sequence reset")
            self.max_gap_us = max(self.max_gap_us, us - self.last_device_us)
            self.gaps += step - 1
        else:
            self.first_ns = received_ns
            self.first_seq = seq
        self.count += 1
        self.last_seq, self.last_ns = seq, received_ns
        self.last_device_us, self.queue_drops = us, drops


def drain(sources, files, streams, segment, seconds, save):
    start = time.monotonic_ns()
    segment.update(start_ns=start, start_unix_ns=time.time_ns(), status="capturing")
    deadline = start + int(seconds * 1e9)
    buffers = [bytearray(), bytearray()]
    next_progress = start
    try:
        while (now := time.monotonic_ns()) < deadline:
            if now >= next_progress:
                for file in files:
                    file.flush()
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
                buffer = buffers[i]
                buffer.extend(chunk)
                while len(buffer) >= SAMPLE.size:
                    data = bytes(buffer[:SAMPLE.size])
                    del buffer[:SAMPLE.size]
                    streams[i].add(data, received, i + 1, segment["channel"])
                    files[i].write(HOST_TIME.pack(received) + data)
    finally:
        segment["end_ns"] = time.monotonic_ns()
    for name, stream in zip(ROLES, streams, strict=True):
        if not stream.count:
            raise TimeoutError(f"No data from {name}")


def validate_preflight(output, segment, streams, seconds):
    results = segment["preflight"] = {}
    errors = []
    for role, stream in zip(ROLES, streams, strict=True):
        result = summarize(output / stream.file)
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
    rates = "  ".join(f"{name} {s['bits']}b {s['count']} packets "
                      f"{s['pps']} pps {s['gaps']} missing"
                      for name, s in stats.items())
    print(f"{stem} {segment['status']}  {rates}", flush=True)


def run(args, output: Path, summary: dict):
    identity = None
    # On macOS each close/open cycle can reset the USB station. Leave the
    # same handle open when reconfiguring the measurement between blocks.
    port = serial.Serial(None, 115200, timeout=0, write_timeout=1, exclusive=True)
    port.port = args.external

    def block(kind, ordinal, seconds):
        nonlocal identity
        fixed = args.fixed_12 and kind == "block"
        bits = (12 if fixed or ordinal % 2 else 8, 8)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            stem = f"{kind}-{ordinal:04d}-{attempt:02d}"
            streams = [Stream(f"{stem}-{name}.bin", width)
                       for name, width in zip(ROLES, bits, strict=True)]
            segment = dict(kind=kind, ordinal=ordinal, attempt=attempt, status="connecting")
            summary["segments"].append(segment)
            save = partial(report, output, summary, segment, streams, stem)
            try:
                with ExitStack() as stack:
                    sources, identity = handshake(stack, port, args, identity, bits[0])
                    segment["channel"] = identity[2]
                    files = [stack.enter_context((output / stream.file).open("xb"))
                             for stream in streams]
                    drain(sources, files, streams, segment, seconds, save)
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
            except (OSError, ValueError, KeyboardInterrupt) as exc:
                segment.update(status="failed", error=str(exc))
                raise
            finally:
                save()
            time.sleep(2)

    try:
        if not args.skip_preflight:
            for ordinal in (1, 2):
                block("preflight", ordinal, args.preflight_seconds)
        if not args.check_only:
            for i, offset in enumerate(range(0, args.duration, args.block_seconds), 1):
                block("block", i, min(args.duration - offset, args.block_seconds))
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
    parser.add_argument("--duration", type=positive, help="Collection seconds excluding preflight")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--block-seconds", type=positive, default=1800,
                          help="Alternate the USB receiver between 12 and 8 bits every N seconds (default 1800)")
    schedule.add_argument("--fixed-12", action="store_true",
                          help="Collect one continuous 12-bit block after both preflight checks")
    parser.add_argument("--output", type=Path, help="New private session directory")
    parser.add_argument("--preflight-seconds", type=positive, default=10)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-only", action="store_true", help="Run both preflight blocks and stop")
    checks.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args(argv)
    if not args.check_only and not args.duration:
        parser.error("--duration is required unless --check-only is set")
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
        try:
            run(args, output, summary)
            summary["status"] = "complete"
        except (OSError, ValueError, KeyboardInterrupt):
            summary["status"] = "failed"
            raise
        finally:
            write_summary(output, summary)
    except (OSError, ValueError, KeyboardInterrupt) as exc:
        print(f"Stopped: {exc or 'interrupted'}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
