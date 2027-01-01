#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Exercise Wi-Fi rollback on Native C6 and the LED, CLI, and Monitor on ESPHome S3."""
import argparse
import ipaddress
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import emulator_csi_replay as replay


def check_rollback(client, console, log, port):
    # The pinned Espressif cosim_tcp.py implements the 1.2.0 wire framing.
    import cosim_tcp as cosim

    def waiting_timestamp(sock):
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            _, payload = cosim.recv(sock)
            if payload is None:
                raise EOFError("emulator closed the co-simulation socket")
            message = cosim.decode(payload)
            if 41 in message:  # EmulatorMessage.time_waiting
                return message[1]
        raise TimeoutError("emulator did not acknowledge the clock grant")

    before = client.request("get", "wifi")
    if before.get("ssid") != replay.EMULATOR_WIFI_SSID or not before.get("connected"):
        raise AssertionError(f"unexpected starting Wi-Fi state: {before}")
    if ipaddress.ip_address(before["ip"]) not in ipaddress.ip_network(replay.EMULATOR_SUBNET):
        raise AssertionError(f"station address outside the configured subnet: {before['ip']}")
    _, candidate = replay.improv_wifi_settings("espectre-absent")
    offset = log.stat().st_size

    def states():
        with log.open("rb") as stream:
            stream.seek(offset)
            return [(f.packet_type, f.data) for f in replay.ImprovFrameParser().feed(stream.read())]

    pending = (replay.ImprovPacketType.CURRENT_STATE, bytes([replay.ImprovState.PROVISIONING]))
    failed = (replay.ImprovPacketType.ERROR_STATE, b"\x03")  # Improv ERROR_UNABLE_TO_CONNECT
    recovered = (replay.ImprovPacketType.CURRENT_STATE, bytes([replay.ImprovState.PROVISIONED]))
    with socket.create_connection(("127.0.0.1", port), timeout=45) as sock:
        cosim.send(sock, cosim.register("ESPectre Wi-Fi rollback", cosim.ld(23, b"")))  # Claim.time
        start = waiting_timestamp(sock)

        def advance(seconds):
            grant = cosim.field(1, cosim.varint(round(seconds * 1e9)))  # TimeGrant.advance_ns
            cosim.send(sock, cosim.ld(40, grant))  # EmulatorMessage.time_grant
            return (waiting_timestamp(sock) - start) / 1e9

        console.write(candidate)
        advance(0.5)
        replay.wait_for(lambda: pending in states(), 5)
        before_timeout = advance(29)
        if abs(before_timeout - 29.5) > 0.001 or failed in states() or recovered in states():
            raise AssertionError("candidate did not remain pending before the 30 s timeout")
        after_timeout = advance(10)
        if abs(after_timeout - 39.5) > 0.001:
            raise AssertionError(f"unexpected clock advance: {after_timeout} s")
        replay.wait_for(lambda: failed in states() and recovered in states(), 5)

    after = client.request("get", "wifi")
    if after.get("apply_state") != "rolled_back" or not after.get("connected") or after["ssid"] != before["ssid"]:
        raise AssertionError(f"previous Wi-Fi connection was not restored: {after}")
    return {"pending_at_s": before_timeout, "restored_by_s": after_timeout,
            "ssid": after["ssid"], "ip": after["ip"], "apply_state": after["apply_state"]}


def write_s3_recording(path):
    packets, segments = replay.build_stream("s3")
    # Give startup calibration 30 quiet seconds, then repeat both edges in a short loop.
    durations = (30, 16, 16)
    with path.open("w") as output:
        for packet in packets:
            if packet.stream_us / 1e6 - segments[packet.segment].start_s >= durations[packet.segment]:
                continue
            # ESP32-S3 hardware presents DC first. The replay fixture is centered on DC.
            native = np.fft.ifftshift(packet.csi)
            print(packet.rssi_dbm, packet.noise_floor_dbm, native.tobytes().hex(), file=output)


def check_led(client, port):
    client.start_events()
    red = None
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock, sock.makefile("rb") as control:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            sock.sendall(b"part strip state\n")
            reply = control.readline().decode().strip()
            if not reply.startswith("ok"):
                raise RuntimeError(f"WS2812 model returned {reply!r}")
            pixel = re.search(r"\b0=#([0-9a-fA-F]{6})\b", reply)
            event = next((event for event in reversed(client.events) if event.name == "motion"), None)
            if pixel and event:
                r, g, b = bytes.fromhex(pixel[1])
                if r and not g and not b and event.data["state"] == "motion":
                    red = pixel[1]
                if red and g and not r and not b and event.data["state"] == "idle":
                    return {"motion_rgb": red, "idle_rgb": pixel[1], "gpio": 48}
            time.sleep(0.25)
    raise AssertionError(f"missing WS2812 motion-to-idle transition (observed red: {red})")


def direct_cli(client, method, resource, **fields):
    command = [sys.executable, str(replay.REPO_ROOT / "espectre"), "direct", method, resource,
               "--endpoint", client.endpoint]
    if fields:
        command.extend(["--data", json.dumps(fields)])
    result = subprocess.run(command, cwd=replay.REPO_ROOT, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise AssertionError(f"CLI {method} {resource} failed: {result.stderr} {result.stdout}")
    reply = json.loads(result.stdout)
    if method != "get" and reply.get("accepted") is not True:
        raise AssertionError(f"CLI {method} {resource} rejected: {reply}")
    return reply


def verify_settings(client, expected):
    deadline = time.monotonic() + 10
    while True:
        actual = direct_cli(client, "get", "sensing")
        observed = {key: actual.get(key) for key in expected}
        if observed == expected:
            return observed
        if time.monotonic() >= deadline:
            raise AssertionError(f"expected {expected}, got {observed}")
        time.sleep(0.25)


def check_sensing(args, client):
    from browser_sensing import check_browser

    device = direct_cli(client, "get", "device")
    if device["frontend"] != "esphome" or device["chip"] != "esp32s3":
        raise AssertionError(f"expected ESPHome on ESP32-S3, got {device}")
    caps = direct_cli(client, "get", "capabilities")
    operations = {op["name"]: op for op in caps["operations"]}
    fields = set(operations["update_sensing"]["fields"])
    settings = dict(detector="high_accuracy", motion_on_hits=5, motion_off_hits=4,
                    csi_sample_spacing="distinct", traffic_generator_mode="external")
    restore = dict(detector="lightweight", csi_sample_spacing="half_slot", enabled=False)
    if "traffic_generator_target_mac" in fields:
        settings["traffic_generator_target_mac"] = "02:00:00:00:00:42"
        restore["traffic_generator_target_mac"] = "auto"
    expected = settings.keys() | restore.keys() | {"threshold"}
    if expected - fields or "recalibrate" not in operations:
        raise AssertionError(f"incomplete sensing controls: {operations}")

    replay.wait_for(lambda: not client.request("get", "sensing")["calibrating"], 120)
    previous = direct_cli(client, "get", "sensing")["calibration_id"]
    direct_cli(client, "post", "sensing/calibrations")
    replay.wait_for(lambda: client.request("get", "sensing")["calibration_id"] != previous, 15)
    for update in (settings, {"threshold": 0.375}, restore):
        direct_cli(client, "patch", "sensing", **update)
        verify_settings(client, update)

    browser = check_browser(client, args.direct_port, executable=args.browser_executable)
    saved = {key: browser[key] for key in ("motion_on_hits", "motion_off_hits", "traffic_generator_mode")}
    verify_settings(client, saved)

    # ESPHome flushes pending preferences once a minute. A hardware-style reset
    # bypasses shutdown hooks, so allow a full interval on the emulated clock.
    def preferences_flushed():
        uptime = client.request("get", "health")["uptime_s"]
        return uptime if uptime >= browser["edited_at_uptime_s"] + 62 else None

    before = replay.wait_for(preferences_flushed, 300, interval_s=2)
    with socket.create_connection(("127.0.0.1", args.control_port), timeout=10) as sock, sock.makefile("rb") as control:
        sock.sendall(b"reset\n")
        if control.read(2) != b"ok":
            raise RuntimeError("emulator rejected reset")
    replay.wait_for(lambda: client.request("get", "health", timeout=2)["uptime_s"] < before, 90)
    return {"firmware": device["firmware"], "cli_controls": sorted(expected | {"recalibrate"}),
            "browser": browser, "after_reset": verify_settings(client, saved)}


def run(args, tmp, firmware, log_path):
    password, credentials = replay.improv_wifi_settings()
    s3 = args.case != "rollback"
    cmd = [args.emulator, "--firmware", str(firmware), "--chip", "esp32s3" if s3 else "esp32c6",
           "--wifi-ssid", replay.EMULATOR_WIFI_SSID, "--wifi-password", password,
           "--net", replay.user_network(args.direct_port), "--timeout", "500s"]
    endpoint = f"127.0.0.1:{args.control_port}"
    if s3:
        recording = tmp / "s3.csi"
        write_s3_recording(recording)
        cmd.extend(["--control-tcp", endpoint, "--csi-replay", str(recording), "--csi-replay-loop"])
    else:
        cmd.extend(["--cosim-tcp", endpoint])
    if args.case == "led":
        board = tmp / "board.json"
        board.write_text(json.dumps({"parts": {"strip": {"module": str(args.ws2812.resolve()), "pins": {"DIN": 48}}}}))
        cmd.extend(["--cosim-board", str(board)])
    # The browser and the independent readbacks share the firmware's request budget.
    client = replay.DirectClient(f"http://127.0.0.1:{args.direct_port}/espectre/v1",
                                 timeout=replay.DIRECT_TIMEOUT_S,
                                 minimum_request_interval_seconds=0.5 if args.case == "browser" else 0)
    with log_path.open("wb") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as emulator:
        console = replay.EmulatorConsole(emulator, log)
        try:
            replay.provision_wifi(console, credentials)
            replay.wait_for(lambda: client.request("get", "health", timeout=2)["status"] == "ok", 60)
            if args.case == "browser":
                return check_sensing(args, client)
            if args.case == "led":
                return check_led(client, args.control_port)
            return check_rollback(client, console, log_path, args.control_port)
        finally:
            client.close()
            emulator.terminate()
            emulator.wait(timeout=30)
            console.join(5)


def compare_sensing(args, tmp):
    if args.firmware.samefile(args.baseline_firmware):
        raise ValueError("the candidate and the baseline must be separate images")
    baseline = run(args, tmp, args.baseline_firmware, args.log.with_suffix(".baseline.log"))
    if baseline["firmware"] != "3.2.3":
        raise AssertionError(f"expected ESPHome 3.2.3 baseline, got {baseline['firmware']}")
    current = run(args, tmp, args.firmware, args.log)
    for surface, old, new in (("CLI", baseline["cli_controls"], current["cli_controls"]),
                              ("Monitor", baseline["browser"]["controls"], current["browser"]["controls"])):
        if missing := set(old) - set(new):
            raise AssertionError(f"{surface} lost controls: {sorted(missing)}")
    old, new = (entry["browser"]["motion_hits_limits"] for entry in (baseline, current))
    if new["min"] > old["min"] or new["max"] < old["max"]:
        raise AssertionError(f"motion hit range narrowed from {old} to {new}")
    return {"baseline": baseline, "current": current}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("rollback", "led", "browser"))
    parser.add_argument("--emulator", default="esp-emu")
    parser.add_argument("--firmware", required=True, type=Path)
    parser.add_argument("--baseline-firmware", type=Path, help="official 3.2.3 ESPHome S3 factory image")
    parser.add_argument("--browser-executable", help="use this Chrome or Chromium instead of Playwright's browser")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--ws2812", type=Path, help="ws2812.wasm from the esp-emu examples kit")
    parser.add_argument("--direct-port", type=int, default=18690)
    parser.add_argument("--control-port", type=int, default=5590)
    args = parser.parse_args()
    if args.case == "led" and not args.ws2812:
        parser.error("led requires --ws2812")
    if args.case == "browser" and not args.baseline_firmware:
        parser.error("browser requires --baseline-firmware")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        result = compare_sensing(args, tmp) if args.case == "browser" else run(args, tmp, args.firmware, args.log)
        print(json.dumps(result, indent=2))
