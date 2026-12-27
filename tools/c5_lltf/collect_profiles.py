# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Compare 5 GHz AP downlink profiles on a USB C5 with a Native V8 ACK reference.

Only profiles that pass both association and on-disk sample checks run again.
The session uses the original LLTF12 capture for fallback. Short checks can
probe individual optional profiles without running the rotation.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from enum import IntEnum
from pathlib import Path
import re
import signal
import sys
import time

import numpy as np
import serial

from tools.lib.csi_io import RAW_CSI_FLAG_FIRST_WORD_INVALID, decode_v9, iter_v9_packets

from . import collect


BASE = "lltf12"
DURATIONS = {BASE: 1800, "vht20": 900, "ht40": 1800, "he20": 900}
MIN_START_S = 2.0


class Profile(IntEnum):
    VHT20 = 13
    HT40 = 14
    HE20 = 15

    @property
    def source(self):
        return "ap_unicast"

    @property
    def needs_markers(self):
        return True


def role_for(profile):
    if profile == BASE:
        return collect.Trial.AP
    return Profile[profile.upper()]


def handshake(stack, stop, port, args, identity, precision, role):
    if args.band != "5g" or precision != (12 if role == collect.Trial.AP else 8):
        raise ValueError("Expected a 5 GHz AP trial with the selected precision")
    # Explicitly opt into LPF3 even for LLTF12. LLF2 keeps its stricter PHY filter.
    return collect.handshake(stack, stop, port, args, identity, precision, role, associate_profile=True)


# LLTF is available on both legacy and VHT AP downlinks. Preserve the observed
# PHY on every packet. An ACK is never a substitute for an AP data frame.
EXPECTED = {
    collect.Trial.AP: (("legacy", "vht"), "lltf", "20", (5,)),
    Profile.VHT20: (("vht",), "vht-ltf", "20", (1, 3)),
    Profile.HT40: (("ht",), "ht-ltf", "40", (6,)),
    Profile.HE20: (("he-su",), "he-ltf", "20", (7,)),
}


def _check(packet, role, channel):
    meta = packet.v9
    phys, ltf, width, layouts = EXPECTED[role]
    if (
        packet.chip != "C5"
        or packet.device_id is not None
        or not packet.csi_fresh
        or packet.channel != channel
        or packet.raw_flags & RAW_CSI_FLAG_FIRST_WORD_INVALID
        or packet.device_ticks_us is None
        or packet.host_monotonic_ns is None
        or meta is None
        or meta.band != 5
        or meta.source_name != role.source
        or packet.phy_mode not in phys
        or (packet.ltf_type, packet.channel_width) != (ltf, width)
        or meta.layout not in layouts
        or not meta.valid(packet.num_subcarriers, len(packet.raw_payload), packet.channel)
    ):
        raise ValueError(
            f"Unexpected {role.name} record: {packet.phy_mode} {packet.ltf_type} "
            f"{packet.channel_width} MHz, {len(packet.raw_payload)} bytes, layout {getattr(meta, 'layout', None)}"
        )


def _count(stream, packet):
    if packet.host_monotonic_ns < stream.last_ns:
        raise ValueError("USB host clock went backwards")
    stream.track(packet.seq_num, packet.device_ticks_us, packet.raw_drop_total, packet.host_monotonic_ns)


class UsbV9(collect.UsbV9):
    def __init__(self, stack, output, stem, segment, stream, ap_target, ap_pps, role):
        self.role = role
        super().__init__(stack, output, stem, segment, stream, ap_target, ap_pps, role)
        if self.generator is None:
            raise RuntimeError(self.stats["ap"].get("error", "Missing AP generator"))
        if stream.bits != (12 if role == collect.Trial.AP else 8):
            raise ValueError("Unexpected precision for the PHY probe")
        self.stats["phy_counts"] = Counter()

    def write(self, packet):
        packet.transport, packet.frontend = "usb", "c5_lltf"
        self.primary.write(packet)
        _check(packet, self.role, self.channel)
        _count(self.stream, packet)
        self.stats["ap"]["records"] += 1
        self.stats["phy_counts"][packet.phy_mode] += 1
        group = self.record_stats(packet)
        if len(self.stats["phy_counts"]) > 1:
            group["phy"] = "mixed"
        group.update(width=packet.channel_width, ltf=packet.ltf_type)
        lengths = group.setdefault("lengths", {})
        length = len(packet.raw_payload)
        lengths[length] = lengths.get(length, 0) + 1


def validate_preflight(output, segment, streams, seconds):
    profile = segment["profile"]
    role = role_for(profile)
    usb, remote = streams
    seen = collect.Stream(usb.file, usb.bits)
    phys = Counter()
    lengths = Counter()
    zero = 0
    first = {}
    changed = False
    for packet in iter_v9_packets(output / usb.file):
        _check(packet, role, segment["channel"])
        _count(seen, packet)
        phys[packet.phy_mode] += 1
        if profile == BASE:
            continue
        lengths[len(packet.raw_payload)] += 1
        valid = True
        for i in range(packet.v9.estimate_count):
            pairs = decode_v9(packet, i).astype(float).reshape(-1, 2)
            norm = np.linalg.norm(pairs)
            if not norm:
                valid = False
                continue
            mag = np.linalg.norm(pairs, axis=1) / norm
            if np.linalg.norm(mag - first.setdefault((i, len(mag)), mag)) > 1e-7:
                changed = True
        zero += int(not valid)
    if not seen.count or seen != usb or phys != segment["usb_v9"]["phy_counts"]:
        raise ValueError("USB Parquet counters do not match reception")
    if profile == BASE:
        # Also validate upper bits, trailing bytes, and per-tone variation.
        return collect.validate_preflight(output, segment, streams, seconds)
    result = segment["preflight"] = {}
    result["external"] = dict(
        file=usb.file,
        role=1,
        bits=8,
        channel=segment["channel"],
        count=seen.count,
        lengths=dict(lengths),
        zero_packets=zero,
        pps=seen.count / seconds,
        gaps=seen.gaps,
        max_gap_us=seen.max_gap_us,
        queue_drops_end=seen.queue_drops,
        warnings=[],
    )
    if not changed:
        result["external"]["warnings"].append("constant normalized magnitude profile")
    result["wifi_raw"] = collect.summarize(output / remote.file)
    result["wifi_raw"]["file"] = remote.file
    errors = []
    for key, summary in result.items():
        if (
            summary["count"] - summary["zero_packets"]
            < collect.MIN_PREFLIGHT_PPS * seconds
        ):
            errors.append(f"{key} below {collect.MIN_PREFLIGHT_PPS} usable packets/s")
        errors.extend(
            f"{key} {w}" for w in summary["warnings"] if w != "zero-energy packets"
        )
    if errors:
        raise ValueError("Preflight failed: " + ", ".join(errors))


def today_at(value):
    """Stop at a local wall-clock time today, never tomorrow."""
    try:
        until = datetime.strptime(value, "%H:%M")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected local HH:MM") from exc
    return datetime.combine(datetime.now().date(), until.time()).astimezone().timestamp()


def safe_error(exc, args):
    msg = str(exc).replace(args.wifi_raw, "[host]").replace(args.external, "[port]")
    msg = re.sub(r"(?i)(?:[0-9a-f]{2}[:-]?){5}[0-9a-f]{2}", "[identifier]", msg)
    msg = re.sub(r"(?:\d{1,3}\.){3}\d{1,3}", "[host]", msg)
    return f"{type(exc).__name__} {msg[:240]}"


class Deadline(Exception):
    """The remaining window ended before the start of another segment."""


class Session:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        self.identity = None
        self.port = serial.Serial(None, 115200, timeout=0, write_timeout=1, exclusive=True)
        self.port.port = args.external
        self.profiles = [p for p in DURATIONS if p in args.profiles]
        self.enabled = []
        self.summary = dict(
            format="V9+CSI1",
            host_clock="monotonic_ns",
            band="5g",
            external_record_version=9,
            reference_record_version=8,
            reference_record_bytes=collect.HOST_TIME.size + collect.SAMPLE.size,
            ap_pps=args.ap_pps,
            cycle_sources=False,
            fixed_12=self.profiles == [BASE],
            preflight_s=args.preflight_seconds,
            deadline_unix_ns=round(args.until * 1e9) if args.until else None,
            deadline_local=datetime.fromtimestamp(args.until).astimezone().isoformat() if args.until else None,
            planned_s={p: DURATIONS[p] for p in self.profiles},
            validated_profiles=self.enabled,
            skipped_profiles={},
            status="running",
            segments=[],
        )

    def save(self):
        collect.write_summary(self.output, self.summary)

    def remaining(self):
        return self.args.until - time.time() if self.args.until else float("inf")

    def one(self, kind, ordinal, attempt, profile, seconds):
        """Open a fresh stream pair and close the USB radio before Parquet footers."""
        if self.remaining() <= MIN_START_S:
            raise Deadline
        role = role_for(profile)
        bits = 12 if profile == BASE else 8
        stem = f"{kind}-{ordinal:04d}-{attempt:02d}-{profile}"
        seg = dict(kind=kind, ordinal=ordinal, attempt=attempt, profile=profile,
                   source=role.source, status="connecting", requested_s=seconds)
        streams = [
            collect.Stream(f"{stem}-{role.source}.parquet", bits),
            collect.Stream(f"{stem}-wifi_raw.bin", 8),
        ]
        self.summary["segments"].append(seg)
        self.save()
        print(f"{stem} connecting", flush=True)

        def save():
            collect.report(self.output, self.summary, seg, streams, stem)

        last_check = None

        def progress():
            nonlocal last_check
            save()
            current = (time.monotonic(), *(s.count for s in streams))
            if last_check and (dt := current[0] - last_check[0]) >= 10:
                for i, name in enumerate(collect.ROLES, 1):
                    if (current[i] - last_check[i]) / dt < collect.MIN_PREFLIGHT_PPS:
                        raise TimeoutError(f"{name} below {collect.MIN_PREFLIGHT_PPS} packets/s")
            last_check = current
            if seg.get("usb_v9", {}).get("ap", {}).get("error"):
                raise ConnectionError("AP marker generator unavailable")

        try:
            with ExitStack() as stack, ExitStack() as stop:
                sources, self.identity, target = handshake(
                    stack, stop, self.port, self.args, self.identity, bits, role
                )
                seg["channel"] = self.identity[2]
                if self.remaining() <= MIN_START_S:
                    raise Deadline
                usb = UsbV9(
                    stack, self.output, stem, seg, streams[0], target, self.args.ap_pps, role
                )
                files = [None, stack.enter_context((self.output / streams[1].file).open("xb"))]
                # Setup and retries consume real time and must not extend the run.
                duration = min(seconds, self.remaining())
                if duration <= 0 or (kind == "preflight" and duration < seconds):
                    raise Deadline
                seg["capture_s"] = duration
                collect.drain(sources, files, streams, seg, duration, progress, usb)
            if kind == "preflight":
                validate_preflight(self.output, seg, streams, duration)
            for name, stream in zip(collect.ROLES, streams, strict=True):
                if stream.count < collect.MIN_PREFLIGHT_PPS * duration:
                    raise TimeoutError(f"{name} below {collect.MIN_PREFLIGHT_PPS} packets/s")
            if seg.get("usb_v9", {}).get("ap", {}).get("error"):
                raise ConnectionError("AP marker generator stopped")
            seg["status"] = "complete"
            return True
        except Deadline:
            seg["status"] = "deadline"
            raise
        except (KeyboardInterrupt, SystemExit):
            seg["status"] = "interrupted"
            raise
        except Exception as exc:
            seg.update(status="partial" if "start_ns" in seg else "failed",
                       error=safe_error(exc, self.args))
            print(f"{stem} {seg['error']}", file=sys.stderr, flush=True)
            if isinstance(exc, serial.SerialException):
                self.port.close()
            return False
        finally:
            save()

    def capture(self, kind, ordinal, profile):
        seconds = self.args.preflight_seconds if kind == "preflight" else DURATIONS[profile]
        for attempt in range(1, collect.MAX_ATTEMPTS + 1):
            if self.one(kind, ordinal, attempt, profile, seconds):
                return True
            failed = self.summary["segments"][-1]
            if profile != BASE:
                if profile in self.enabled:
                    self.enabled.remove(profile)
                self.summary["skipped_profiles"][profile] = failed["error"]
                self.save()
                print(f"Skipping {profile} for the remainder of this session", flush=True)
                return False
            if attempt < collect.MAX_ATTEMPTS and self.remaining() > MIN_START_S + 2:
                time.sleep(2)
                continue
            raise RuntimeError(f"Unable to validate or maintain {BASE} after {attempt} attempt(s)")

    def run(self):
        try:
            for i, profile in enumerate(self.profiles, 1):
                if self.capture("preflight", i, profile):
                    self.enabled.append(profile)
                    self.save()
            if self.args.check_only:
                return
            cycle = 0
            ordinal = 0
            while self.remaining() > MIN_START_S:
                planned = self.enabled[::-1] if cycle % 2 else self.enabled[:]
                for profile in planned:
                    if self.remaining() <= MIN_START_S:
                        return
                    ordinal += 1
                    if not self.capture("block", ordinal, profile):
                        # A failed optional stream is never silently relabeled.
                        ordinal += 1
                        self.capture("block", ordinal, BASE)
                cycle += 1
        finally:
            self.port.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", required=True, metavar="PORT")
    parser.add_argument("--wifi-raw", required=True, metavar="HOST")
    parser.add_argument("--sender-mac", required=True, type=collect.station_mac)
    parser.add_argument("--band", choices=["5g"], default="5g")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--until", type=today_at, metavar="HH:MM",
                        help="Stop at this local time today (default 08:00 for a full capture)")
    parser.add_argument("--profiles", nargs="+", choices=list(DURATIONS), default=list(DURATIONS),
                        help="Profiles to try, in the standard alternating order")
    parser.add_argument("--preflight-seconds", type=collect.positive, default=10)
    parser.add_argument("--check-only", action="store_true", help="Run selected preflights and exit")
    parser.set_defaults(ap_pps=100, record_version=9)
    args = parser.parse_args(argv)
    if not args.external.startswith("/dev/"):
        parser.error("--external must be a USB serial device under /dev/")
    if not args.check_only and not args.until:
        args.until = today_at("08:00")
    if not args.check_only and BASE not in args.profiles:
        parser.error("lltf12 is required for the fallback")
    if args.until and args.until <= time.time():
        parser.error("the local deadline for today has passed")
    return args


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = arguments(argv)

    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    session = Session(args)
    summary = session.summary
    summary["started_unix_ns"] = time.time_ns()
    session.save()
    try:
        try:
            session.run()
        except Deadline:
            pass
        expected = "preflight" if args.check_only else "block"
        completed = [s for s in summary["segments"] if s["kind"] == expected and s["status"] == "complete"]
        if not completed:
            raise RuntimeError(f"No completed {expected} before deadline")
        summary["status"] = "complete"
        print(f"Completed {len(completed)} {expected} segment(s)", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        summary.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=safe_error(exc, args))
        print(summary["error"], file=sys.stderr, flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        summary["stopped_unix_ns"] = time.time_ns()
        session.save()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
