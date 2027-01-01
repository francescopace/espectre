# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - CLI Wrapper Tests

Tests for host-side ESPectre CLI wrapper modules.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from espectre_cli import (
    app,
    build_artifacts,
    common,
    device_control,
    device_discovery,
    esphome,
    esptool_runner,
    idf,
    idf_container,
    micro,
    mqtt_shell,
    native_ota,
    serial_monitor,
    targets,
)


def _mqtt_args() -> argparse.Namespace:
    return argparse.Namespace(
        broker="broker.local",
        port_mqtt=1884,
        topic_prefix="espectre/v1/devices",
        device_id="0x0000111122223333",
        username="user",
        password="pass",
    )


def test_build_mqtt_namespace_maps_cli_fields() -> None:
    namespace = common.build_mqtt_namespace(_mqtt_args())

    assert namespace.broker == "broker.local"
    assert namespace.port == 1884
    assert namespace.topic_prefix == "espectre/v1/devices"
    assert namespace.device_id == "0x0000111122223333"
    assert namespace.username == "user"
    assert namespace.password == "pass"


def test_cli_command_uses_platform_launcher(monkeypatch) -> None:
    monkeypatch.setattr(common.os, "name", "posix", raising=False)
    assert common.cli_command("micro", "deploy") == "./espectre micro deploy"
    assert common.copy_config_command() == "cp src/python/micro_espectre/config_local.py.example src/python/micro_espectre/config_local.py"
    assert common.serial_port_example() == "/dev/cu.usbmodemXXXX"

    monkeypatch.setattr(common.os, "name", "nt", raising=False)
    assert common.cli_command("micro", "deploy") == r".\espectre.cmd micro deploy"
    assert common.copy_config_command() == r"copy src\python\micro_espectre\config_local.py.example src\python\micro_espectre\config_local.py"
    assert common.serial_port_example() == "COM5"


def test_add_mqtt_connection_args_uses_environment_defaults(monkeypatch) -> None:
    monkeypatch.setenv("MQTT_BROKER", "mqtt.local")
    monkeypatch.setenv("MQTT_PORT", "2883")
    monkeypatch.setenv("MQTT_TOPIC_PREFIX", "custom/topic")
    monkeypatch.setenv("MQTT_USERNAME", "env-user")
    monkeypatch.setenv("MQTT_PASSWORD", "env-pass")

    parser = argparse.ArgumentParser()
    common.add_mqtt_connection_args(parser)
    args = parser.parse_args([])

    assert args.broker == "mqtt.local"
    assert args.port_mqtt == 2883
    assert args.topic_prefix == "custom/topic"
    assert args.device_id is None
    assert args.username == "env-user"
    assert args.password == "env-pass"

def test_detect_serial_ports_filters_usb_like_devices(monkeypatch) -> None:
    fake_serial = ModuleType("serial")
    fake_tools = ModuleType("serial.tools")
    fake_list_ports = ModuleType("serial.tools.list_ports")
    fake_list_ports.comports = lambda: [
        SimpleNamespace(device="/dev/cu.usbmodem1", description="USB Serial Device", vid=None),
        SimpleNamespace(device="/dev/cu.Bluetooth-Incoming-Port", description="Bluetooth", vid=None),
        SimpleNamespace(device="/dev/cu.usbserial2", description="FTDI UART", vid=None),
        SimpleNamespace(
            device="/dev/cu.espressif",
            description="Espressif Device",
            vid=common.ESPRESSIF_USB_VENDOR_ID,
        ),
    ]
    fake_tools.list_ports = fake_list_ports
    fake_serial.tools = fake_tools

    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    monkeypatch.setitem(sys.modules, "serial.tools", fake_tools)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports)

    assert common.detect_serial_ports() == [
        "/dev/cu.usbmodem1",
        "/dev/cu.usbserial2",
        "/dev/cu.espressif",
    ]


def test_build_artifact_metadata_reports_exact_file(tmp_path: Path) -> None:
    artifact = tmp_path / "firmware.bin"
    artifact.write_bytes(b"firmware")

    metadata = build_artifacts.build_artifact_metadata(
        frontend="native",
        chip="s3",
        artifact=artifact,
    )

    assert metadata["artifact"] == str(artifact.resolve())
    assert metadata["command"] == "build"
    assert metadata["firmware_size_bytes"] == 8
    assert len(metadata["firmware_sha256"]) == 64


def test_build_artifact_metadata_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="firmware build artifact not found"):
        build_artifacts.build_artifact_metadata(
            frontend="native",
            chip="s3",
            artifact=tmp_path / "missing.bin",
        )


def test_discovered_device_selection_filters_chip_before_ambiguity() -> None:
    def record(chip: str, address: str) -> device_discovery.DiscoveredDevice:
        return device_discovery.DiscoveredDevice(
            service_name=f"{chip}._espectre._tcp.local.",
            service_type=device_discovery.ESPECTRE_SERVICE_TYPE,
            frontend="native",
            device_id=1,
            device_id_text="0000000000000001",
            name=chip,
            chip=chip,
            ip_address=address,
            port=device_discovery.ESPECTRE_DIRECT_PORT,
            transport="direct-http",
            endpoint=f"http://{address}:62587/espectre/v1",
            protocol="1.0",
        )

    c3 = record("esp32c3", "192.0.2.10")
    s3 = record("esp32-s3", "192.0.2.11")

    assert device_discovery.select_discovered_device(
        [c3, s3],
        chip="s3",
        interactive=False,
    ) is s3


def _usb_ports(*devices: str, description: str = "USB JTAG/serial debug unit") -> list[SimpleNamespace]:
    return [
        SimpleNamespace(device=device, description=description, vid=common.ESPRESSIF_USB_VENDOR_ID)
        for device in devices
    ]


def test_get_serial_port_returns_compatible_explicit_argument(monkeypatch) -> None:
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports("/dev/cu.explicit"))

    assert common.get_serial_port("/dev/cu.explicit") == "/dev/cu.explicit"


def test_matter_onboarding_json_is_machine_readable(monkeypatch, capsys) -> None:
    fake_serial = ModuleType("serial")
    reset_calls: list[tuple[str, str, str]] = []
    # An S3 connected through a UART bridge still resets before reopening the port.
    ports = iter([["/dev/cu.test"], ["/dev/cu.other"], ["/dev/cu.other", "/dev/cu.test"]])

    class FakeConnection:
        timeout = 1.0
        in_waiting = 128

        def __init__(self, port, **_kwargs):
            assert port == "/dev/cu.test"
            self.lines = iter(
                [
                    b"I app: MATTER_QR=MT:TEST",
                    b"PAYLOAD\r\nI app: MATTER_MANUAL_CODE=127",
                    b"04227053\x1b[0m\r\n",
                ]
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size):
            return next(self.lines, b"")

        def close(self):
            return None

    fake_serial.Serial = FakeConnection
    fake_serial.SerialException = OSError
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    monkeypatch.setattr(common, "_serial_ports", lambda: [
        SimpleNamespace(device=device, description="FTDI UART", vid=0x0403)
        for device in next(ports)
    ])
    monkeypatch.setattr(
        idf,
        "run_firmware",
        lambda *, chip, idf_target, port: reset_calls.append(
            (chip, idf_target, port)
        ),
    )

    assert idf.read_matter_onboarding(
        "/dev/cu.test",
        chip="s3",
        json_output=True,
    )
    event = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert event == {
        "chip": "s3",
        "event": "matter_onboarding",
        "frontend": "matter",
        "manual_code": "12704227053",
        "port": "/dev/cu.test",
        "qr_payload": "MT:TESTPAYLOAD",
    }
    assert reset_calls == [("s3", "esp32s3", "/dev/cu.test")]


@pytest.mark.parametrize("final_bytes", [
    b"", b"MATTER_MANUAL_CODE=123", b"MATTER_MANUAL_CODE=123\n", b"MATTER_MANUAL_CODE=12704227053",
])
def test_matter_onboarding_timeout_includes_usb_reconnection(monkeypatch, final_bytes) -> None:
    port = "/dev/cu.test"
    clock = [0.0]
    ports = iter([[], [port]])
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports(*next(ports)))
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    class SilentConnection:
        in_waiting = 128

        def __init__(self, port, *, baudrate, timeout):
            self.timeout = timeout
            self.chunks = iter([b"MATTER_QR=MT:TESTPAYLOAD\n", final_bytes])

        def read(self, size):
            if chunk := next(self.chunks, b""):
                return chunk
            clock[0] += self.timeout
            return b""

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=SilentConnection, SerialException=OSError))
    assert not idf.read_matter_onboarding(port, timeout_seconds=0.25, reset=False)
    assert clock[0] == pytest.approx(0.25)


def test_matter_onboarding_can_read_current_boot_without_reset(monkeypatch) -> None:
    fake_serial = ModuleType("serial")
    reset_calls: list[tuple[str, str, str]] = []

    class FakeConnection:
        timeout = 1.0
        in_waiting = 128

        def __init__(self, *_args, **_kwargs):
            self.lines = iter(
                [
                    b"MATTER_QR=MT:TESTPAYLOAD\n",
                    b"MATTER_MANUAL_CODE=12704227053\n",
                ]
            )

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, size):
            return next(self.lines, b"")

        def close(self):
            return None

    fake_serial.Serial = FakeConnection
    fake_serial.SerialException = OSError
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    monkeypatch.setattr(idf, "resolve_serial_port", lambda port, **_kwargs: port)
    monkeypatch.setattr(
        idf,
        "run_firmware",
        lambda *, chip, idf_target, port: reset_calls.append(
            (chip, idf_target, port)
        ),
    )

    assert idf.read_matter_onboarding("/dev/cu.test", reset=False)
    assert reset_calls == []


@pytest.mark.parametrize("chip", [
    chip for chip in idf.IDF_FRONTENDS["matter"]["targets"]
    if common.serial_console_mode(chip) == "usb_serial_jtag"
])
@pytest.mark.parametrize(("command", "no_reset", "boots", "expected_reads", "expect_codes"), [
    ("qr", False, [b"", b"MATTER_QR=MT:NEW\nMATTER_MANUAL_CODE=12704227053\n"], [1], True),
    ("qr", True, [b""], [0], False),
    ("flash", False, [b"", b"MATTER_QR=MT:FIRST\nMATTER_MANUAL_CODE=12704227053\n"], [1], True),
    ("flash", False, [b"", b""], [1], False),
    ("flash", False, [b"MATTER_QR=MT:OLD\n", b"MATTER_MANUAL_CODE=12704227053\n"], [1], False),
])
def test_usb_matter_onboarding_keeps_port_open_across_reset(
    monkeypatch, tmp_path, capsys, chip, command, no_reset, boots, expected_reads, expect_codes,
) -> None:
    port = "/dev/cu.test"
    boots = boots.copy()
    clock = [0.0]
    reads = []
    events = []
    target = targets.IDF_TARGET_BY_CHIP[chip]
    monkeypatch.delenv("ESPECTRE_IDF_BUILD_DIR", raising=False)
    monkeypatch.setitem(idf.IDF_FRONTENDS["matter"], "app_dir", tmp_path)
    if command == "flash":
        _write_flasher_args(tmp_path / f"build-flash-{target}")

    def flash(args, *, cwd):
        assert command == "flash"
        assert args[args.index("--after") + 1] == "no-reset-stub"
        assert "write-flash" in args and "--erase-all" in args
        events.append("flash")

    class UsbPort:
        def __init__(self, port, *, baudrate, timeout):
            assert baudrate == 115200
            self.port = port
            self.timeout = timeout
            self.boot = 0
            self.dtr = self.rts = True
            if port is not None:
                self.open()

        def open(self):
            assert self.port == port
            if not no_reset:
                assert not self.dtr and not self.rts
            events.append("open")

        def reset_input_buffer(self):
            boots[self.boot] = b""

        @property
        def in_waiting(self):
            return len(boots[self.boot])

        def read(self, size):
            if self.boot not in reads:
                reads.append(self.boot)
            chunk, boots[self.boot] = boots[self.boot], b""
            if not chunk:
                clock[0] += self.timeout
            return chunk

        def close(self):
            events.append("close")

    def reset_open_port(connection):
        assert clock[0] == 0
        events.append("reset")
        connection.boot += 1

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=UsbPort, SerialException=OSError))
    monkeypatch.setattr(idf.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports(port))
    monkeypatch.setattr(idf, "run_firmware", lambda **_kwargs: pytest.fail("reset before opening USB"))
    monkeypatch.setattr(esptool_runner, "run_esptool", flash)
    monkeypatch.setattr(idf, "_reset_matter_usb", reset_open_port)
    args = argparse.Namespace(chip=chip, idf_command=command, port=port, no_reset=no_reset,
                              timeout=1, erase=True, json=True)
    if expect_codes:
        idf.run_idf_command("matter", args)
        event = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert event["event"] == "matter_onboarding" and event["chip"] == chip
        assert event["qr_payload"] == ("MT:FIRST" if command == "flash" else "MT:NEW")
        assert event["manual_code"] == "12704227053"
    else:
        with pytest.raises(SystemExit) as exc_info:
            idf.run_idf_command("matter", args)
        assert exc_info.value.code == 1
        assert clock[0] == 1
    assert events == (["flash"] if command == "flash" else []) + (
        ["open", "close"] if no_reset else ["open", "reset", "close"]
    )
    assert reads == expected_reads


@pytest.mark.parametrize("pid", [common.ESPRESSIF_USB_BRIDGE_PID, common.ESPRESSIF_TINYUSB_CDC_PID, None])
def test_matter_flash_does_not_reset_other_or_missing_ports(monkeypatch, tmp_path, pid) -> None:
    port = "/dev/cu.test"
    monkeypatch.delenv("ESPECTRE_IDF_BUILD_DIR", raising=False)
    monkeypatch.setitem(idf.IDF_FRONTENDS["matter"], "app_dir", tmp_path)
    _write_flasher_args(tmp_path / "build-flash-esp32s3")
    modes = []
    monkeypatch.setattr(esptool_runner, "run_esptool",
                        lambda args, **_kwargs: modes.append(args[args.index("--after") + 1]))
    connection = SimpleNamespace(close=lambda: None)
    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(
        Serial=lambda *_args, **_kwargs: connection, SerialException=OSError,
    ))
    monkeypatch.setattr(idf, "resolve_serial_port", lambda *_args, **_kwargs: port)
    monkeypatch.setattr(common, "_serial_ports", lambda: [] if pid is None else [
        SimpleNamespace(device=port, vid=common.ESPRESSIF_USB_VENDOR_ID, pid=pid),
    ])
    monkeypatch.setattr(idf, "_read_matter_codes", lambda *_args: None)
    monkeypatch.setattr(idf, "_reset_matter_usb", lambda *_args: pytest.fail("unexpected USB reset"))
    args = argparse.Namespace(chip="s3", idf_command="flash", port=port, erase=False)
    with pytest.raises(SystemExit) as exc_info:
        idf.run_idf_command("matter", args)
    assert exc_info.value.code == 1
    assert modes == ["watchdog-reset"]


def test_matter_usb_flash_failure_does_not_start_onboarding(monkeypatch, tmp_path) -> None:
    port = "/dev/cu.test"
    monkeypatch.delenv("ESPECTRE_IDF_BUILD_DIR", raising=False)
    monkeypatch.setitem(idf.IDF_FRONTENDS["matter"], "app_dir", tmp_path)
    _write_flasher_args(tmp_path / "build-flash-esp32c5")
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports(port))

    def failed_flash(args, *, cwd):
        assert args[args.index("--after") + 1] == "no-reset-stub"
        assert "--erase-all" not in args
        raise subprocess.CalledProcessError(7, args)

    monkeypatch.setattr(esptool_runner, "run_esptool", failed_flash)
    monkeypatch.setattr(idf, "read_matter_onboarding_for_command",
                        lambda *_args, **_kwargs: pytest.fail("onboarding after failed flash"))
    args = argparse.Namespace(chip="c5", idf_command="flash", port=port, erase=False)
    with pytest.raises(SystemExit) as exc_info:
        idf.run_idf_command("matter", args)
    assert exc_info.value.code == 7


def test_matter_onboarding_does_not_retry_serial_failure(monkeypatch) -> None:
    fake_serial = ModuleType("serial")
    opened: list[str] = []

    class FakeConnection:
        timeout = 1.0
        in_waiting = 128

        def __init__(self, port, **_kwargs):
            opened.append(port)

        def read(self, size):
            raise OSError("device disconnected")

        def close(self):
            return None

    fake_serial.Serial = FakeConnection
    fake_serial.SerialException = OSError
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    resolutions: list[str] = []
    monkeypatch.setattr(
        idf,
        "resolve_serial_port",
        lambda port, **_kwargs: resolutions.append(port) or port,
    )

    assert not idf.read_matter_onboarding("/dev/cu.loader", reset=False)
    assert opened == ["/dev/cu.loader"]
    assert resolutions == ["/dev/cu.loader"]


def test_micro_run_json_emits_direct_ready_event(monkeypatch, capsys) -> None:
    class FakeProcess:
        stdout = iter(
            [
                "[INFO] WiFi connected - IP: 192.0.2.10, Protocol: 802.11n, "
                "Bandwidth: 20MHz\n"
            ]
        )

        @staticmethod
        def wait():
            return 0

    monkeypatch.setattr(micro, "_require_mpremote", lambda: None)
    monkeypatch.setattr(micro, "get_serial_port", lambda *_args, **_kwargs: "/dev/cu.test")
    monkeypatch.setattr(micro.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess())

    micro.run_application(
        argparse.Namespace(port=None, chip="s3", json=True)
    )

    events = []
    for line in capsys.readouterr().out.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    assert events == [
        {
            "chip": "s3",
            "endpoint": "http://192.0.2.10:62587/espectre/v1",
            "event": "direct_ready",
            "frontend": "micro",
            "port": "/dev/cu.test",
        }
    ]


def test_get_serial_port_auto_detects_single_port(monkeypatch) -> None:
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports("/dev/cu.single"))

    assert common.get_serial_port(None) == "/dev/cu.single"


def test_get_serial_port_prompts_for_multiple_ports(monkeypatch) -> None:
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports("/dev/cu.a", "/dev/cu.b"))
    monkeypatch.setattr("builtins.input", lambda _prompt: "2")

    assert common.get_serial_port(None) == "/dev/cu.b"


def test_get_serial_port_rejects_invalid_selection(monkeypatch) -> None:
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports("/dev/cu.a", "/dev/cu.b"))
    monkeypatch.setattr("builtins.input", lambda _prompt: "9")

    with pytest.raises(SystemExit):
        common.get_serial_port(None)


@pytest.mark.parametrize(
    ("chip", "console"),
    [
        ("esp32", "uart"),
        ("s2", "usb_cdc"),
        ("c3", "usb_serial_jtag"),
        ("c5", "usb_serial_jtag"),
        ("c6", "usb_serial_jtag"),
        ("s3", "usb_serial_jtag"),
    ],
)
def test_native_console_matches_chip_transport(chip: str, console: str) -> None:
    assert common.NATIVE_CONSOLE_BY_CHIP[chip] == console
    assert common.serial_console_mode(chip) == console


def test_format_serial_candidate_includes_chip_and_console() -> None:
    candidate = common.SerialCandidate("/dev/cu.usbmodem1", "c6", "usb_serial_jtag")

    assert common.format_serial_candidate(candidate) == "/dev/cu.usbmodem1  ESP32-C6  usb_serial_jtag"


def test_resolve_serial_port_rejects_explicit_incompatible_port(monkeypatch) -> None:
    bridge = SimpleNamespace(device="/dev/cu.bridge", description="FTDI UART", vid=0x0403)
    monkeypatch.setattr(common, "_serial_ports", lambda: [bridge, *_usb_ports("/dev/cu.usb-jtag")])
    with pytest.raises(SystemExit):
        common.resolve_serial_port(
            "/dev/cu.bridge",
            chip="s3",
            frontend="native",
            purpose="improv",
        )


@pytest.mark.parametrize("port", [None, "/dev/cu.usbmodem01"])
def test_resolve_serial_port_waits_for_port_reenumeration(monkeypatch, port) -> None:
    other_ports = ["/dev/cu.usbmodem02"] if port is not None else []
    attempts = iter([other_ports, [*other_ports, "/dev/cu.usbmodem01"]])
    clock = [0.0]
    monkeypatch.setattr(
        common,
        "_serial_ports",
        lambda: _usb_ports(*next(attempts), description="USB CDC"),
    )
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        common.time,
        "sleep",
        lambda duration: clock.__setitem__(0, clock[0] + duration),
    )

    assert common.resolve_serial_port(
        port,
        chip="s2",
        frontend="native",
        purpose="improv",
        wait_timeout_s=10.0,
    ) == "/dev/cu.usbmodem01"
    assert clock[0] == pytest.approx(0.1)


@pytest.mark.parametrize("port", [None, "/dev/cu.usbmodem01"])
def test_resolve_serial_port_stops_waiting_at_deadline(monkeypatch, port) -> None:
    clock = [0.0]
    monkeypatch.setattr(common, "_serial_ports", lambda: [])
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    with pytest.raises(SystemExit) as exc:
        common.resolve_serial_port(
            port, chip="s2", frontend="micro", purpose="deploy", wait_timeout_s=0.25,
        )

    assert exc.value.code == 1
    assert clock[0] == pytest.approx(0.25)


@pytest.mark.parametrize("frontend, purpose", [("micro", "deploy"), ("esphome", "improv")])
@pytest.mark.parametrize("chip", ["c3", "s2"])
@pytest.mark.parametrize("explicit, usb_delay, expected, elapsed", [
    (None, 0.2, "usb", 0.2),
    (None, 0.5, "uart", 0.25),
    ("uart", 0.2, "uart", 0.1),
])
def test_usb_reenumeration_prefers_native_console_before_uart_fallback(
    monkeypatch, frontend, purpose, chip, explicit, usb_delay, expected, elapsed,
) -> None:
    import serial.tools.list_ports

    uart = SimpleNamespace(device="uart", description="FTDI UART", vid=0x0403)
    usb = _usb_ports("usb", description="USB CDC" if chip == "s2" else "USB JTAG/serial")[0]
    clock = [0.0]

    def available_ports():
        if clock[0] < 0.1:
            return []
        return [uart] if clock[0] < usb_delay else [uart, usb]

    monkeypatch.setattr(serial.tools.list_ports, "comports", available_ports)
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert common.resolve_serial_port(
        explicit, chip=chip, frontend=frontend, purpose=purpose, wait_timeout_s=0.25,
    ) == expected
    assert clock[0] == pytest.approx(elapsed)


@pytest.mark.parametrize("chip, other, expected", [
    ("s2", "USB JTAG/serial debug unit", "USB CDC"),
    ("c3", "USB CDC", "USB JTAG/serial debug unit"),
])
def test_serial_resolution_waits_past_incompatible_usb(monkeypatch, chip, other, expected) -> None:
    uart = SimpleNamespace(device="uart", description="FTDI UART", vid=0x0403)
    competing = _usb_ports("other", description=other)
    target = _usb_ports("target", description=expected)
    clock = [0.0]

    def available_ports():
        return [uart, *competing, *(target if clock[0] >= 0.2 else [])]

    monkeypatch.setattr(common, "_serial_ports", available_ports)
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert common.resolve_serial_port(
        None, chip=chip, frontend="micro", purpose="deploy", wait_timeout_s=0.25,
    ) == "target"
    assert clock[0] == pytest.approx(0.2)


@pytest.mark.parametrize("chip, pid", [
    ("s2", 0x1001),
    ("s2", 0x0009),
    ("s3", 0x0002),
    ("c6", 0x0002),
    ("c5", 0x0009),
    ("esp32", 0x1001),
])
@pytest.mark.parametrize("explicit", [None, "other"])
def test_incompatible_usb_pid_is_not_an_explicit_or_fallback_port(monkeypatch, chip, pid, explicit) -> None:
    other = SimpleNamespace(device="other", description="USB Serial Device", vid=0x303A, pid=pid)
    monkeypatch.setattr(common, "_serial_ports", lambda: [other])
    with pytest.raises(SystemExit) as exc:
        common.resolve_serial_port(explicit, chip=chip, frontend="esphome", purpose="improv")
    assert exc.value.code == 1


@pytest.mark.parametrize("chip, pid", [("s2", 0x0002), ("s3", 0x0009)])
def test_serial_candidate_preserves_rom_cdc_metadata_and_explicit_path(monkeypatch, chip, pid) -> None:
    port = SimpleNamespace(device="usb", description="USB Serial Device", vid=0x303A, pid=pid)
    monkeypatch.setattr(common, "_serial_ports", lambda: [port])
    alias = "USB" if os.name == "nt" else "./usb"
    selected = common.resolve_serial_candidate(alias, chip=chip, frontend="native", purpose="monitor")
    assert selected == common.SerialCandidate(alias, chip, "usb_cdc")
    assert common.serial_console_mode(None, alias) == "usb_cdc"


def test_tinyusb_cdc_is_preferred_over_a_bridge_without_assuming_the_chip(monkeypatch) -> None:
    usb = SimpleNamespace(device="usb", description="Espressif Device", vid=0x303A, pid=0x4001)
    bridge = SimpleNamespace(device="uart", description="USB Serial Device", vid=0x303A, pid=0x1002)
    monkeypatch.setattr(common, "_serial_ports", lambda: [bridge, usb])
    assert common.resolve_serial_candidate(
        None, chip="s2", frontend="micro", purpose="deploy",
    ) == common.SerialCandidate("usb", None, "usb_cdc")
    assert common.serial_console_mode("s2", "uart") == "uart"


@pytest.mark.parametrize("frontend, purpose", [
    ("micro", "deploy"), ("micro", "run"), ("micro", "verify"), ("esphome", "improv"),
])
def test_s3_waits_for_jtag_when_the_application_cannot_use_cdc(monkeypatch, frontend, purpose) -> None:
    cdc = SimpleNamespace(device="other", description="Espressif Device", vid=0x303A, pid=0x4001)
    jtag = SimpleNamespace(device="target", description="USB Serial Device", vid=0x303A, pid=0x1001)
    clock = [0.0]
    monkeypatch.setattr(common, "_serial_ports", lambda: [cdc] if clock[0] < 0.1 else [cdc, jtag])
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    assert common.resolve_serial_port(
        None, chip="s3", frontend=frontend, purpose=purpose, wait_timeout_s=1.0,
    ) == "target"


@pytest.mark.parametrize("cdc_pid", [0x0009, 0x4001])
def test_s3_both_native_usb_transports_require_selection(monkeypatch, cdc_pid) -> None:
    jtag = SimpleNamespace(device="jtag", description="USB Serial Device", vid=0x303A, pid=0x1001)
    cdc = SimpleNamespace(device="cdc", description="USB Serial Device", vid=0x303A, pid=cdc_pid)
    monkeypatch.setattr(common, "_serial_ports", lambda: [jtag, cdc])
    select_second = MagicMock(return_value="2")
    monkeypatch.setattr("builtins.input", select_second)
    selected = common.resolve_serial_candidate(
        None, chip="s3", frontend="native", purpose="monitor",
    )
    select_second.assert_called_once()
    assert selected.device == "cdc"
    assert selected.console == "usb_cdc"


def test_serial_resolution_uses_one_snapshot_per_poll_when_a_bridge_disappears(monkeypatch) -> None:
    import serial.tools.list_ports

    uart = SimpleNamespace(device="uart", description="FTDI UART", vid=0x0403)
    jtag = SimpleNamespace(device="target", description="USB Serial Device", vid=0x303A, pid=0x1001)
    scans = iter([[uart], [], [jtag]])
    clock = [0.0]
    monkeypatch.setattr(serial.tools.list_ports, "comports", lambda: next(scans))
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    selected = common.resolve_serial_candidate(
        None, chip="c3", frontend="micro", purpose="deploy", wait_timeout_s=0.25,
    )
    assert selected == common.SerialCandidate("target", None, "usb_serial_jtag")
    assert clock[0] == pytest.approx(0.2)


def test_resolve_serial_port_uses_metadata_without_opening_devices(monkeypatch) -> None:
    fake_serial = ModuleType("serial")
    fake_tools = ModuleType("serial.tools")
    fake_list_ports = ModuleType("serial.tools.list_ports")
    fake_list_ports.comports = lambda: [
        SimpleNamespace(
            device="/dev/cu.native",
            description="USB JTAG/serial debug unit",
            product="USB JTAG/serial debug unit",
            interface=None,
            manufacturer="Espressif",
            vid=common.ESPRESSIF_USB_VENDOR_ID,
        )
    ]
    fake_tools.list_ports = fake_list_ports
    fake_serial.tools = fake_tools
    fake_serial.Serial = lambda *_args, **_kwargs: pytest.fail("serial port was opened")
    monkeypatch.setitem(sys.modules, "serial", fake_serial)
    monkeypatch.setitem(sys.modules, "serial.tools", fake_tools)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports)

    assert common.resolve_serial_port(
        None,
        chip="s3",
        frontend="native",
        purpose="flash",
    ) == "/dev/cu.native"


def test_compatible_serial_ports_keeps_uart_bridge_for_flash(monkeypatch) -> None:
    monkeypatch.setattr(
        common,
        "_serial_ports",
        lambda: [SimpleNamespace(device="/dev/cu.SLAB_USBtoUART", description="CP210x UART", vid=0x10C4)],
    )

    assert common.compatible_serial_ports(
        chip="c3",
        frontend="native",
        purpose="flash",
    ) == ["/dev/cu.SLAB_USBtoUART"]


def test_get_serial_port_forwards_operation_to_shared_resolver(monkeypatch) -> None:
    observed = []
    monkeypatch.setattr(
        common,
        "resolve_serial_port",
        lambda port_arg, **kwargs: observed.append((port_arg, kwargs))
        or "/dev/cu.c6",
    )

    assert common.get_serial_port(
        None,
        chip="c6",
        frontend="micro",
        purpose="deploy",
    ) == "/dev/cu.c6"
    assert observed == [
        (
            None,
            {
                "chip": "c6",
                "frontend": "micro",
                "purpose": "deploy",
                "wait_timeout_s": 0.0,
            },
        ),
    ]


@pytest.mark.parametrize("url, endpoint", [
    ("http://192.0.2.5", "http://192.0.2.5/espectre/v1"),
    ("broken-address", None),
    ("http://192.0.2.5:bad", None),
    ("https://espectre.dev/tools/device-settings/?target=", None),
    (None, None),
])
def test_improv_provision_json_reports_selected_port(monkeypatch, capsys, url, endpoint) -> None:
    observed = []
    monkeypatch.setattr(device_control.time, "monotonic", lambda: 0.0)

    class FakeImprovClient:
        def __init__(self, port, *, usb_cdc):
            assert not usb_cdc
            observed.append(("port", port))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def provision(self, ssid, password, *, timeout):
            observed.append(("provision", ssid, password, timeout))
            return SimpleNamespace(
                endpoint=url,
                device_info=("ESPectre", "1.0", "s3", "Native"),
                states=("ready", "provisioned"),
            )

    monkeypatch.setenv("TEST_ESPECTRE_WIFI_PASSWORD", "secret")
    monkeypatch.setattr(
        device_control,
        "resolve_serial_candidate",
        lambda port, **_kwargs: common.SerialCandidate(port or "/dev/cu.valid", "s3", "usb_serial_jtag"),
    )
    monkeypatch.setattr(device_control, "ImprovSerialClient", FakeImprovClient)

    result = device_control.run_improv_provision_command(
        argparse.Namespace(
            port=None,
            chip="s3",
            frontend="native",
            ssid="lab",
            password_env="TEST_ESPECTRE_WIFI_PASSWORD",
            timeout=60.0,
            json=True,
        )
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == {
        "chip": "s3",
        "device_info": ["ESPectre", "1.0", "s3", "Native"],
        "endpoint": endpoint,
        "frontend": "native",
        "port": "/dev/cu.valid",
        "states": ["ready", "provisioned"],
    }
    assert observed == [
        ("port", "/dev/cu.valid"),
        ("provision", "lab", "secret", 60.0),
    ]


@pytest.mark.parametrize("chip, frontend, timeout, wait", [
    ("s2", "native", 60.0, 10.0),
    ("c3", "esphome", 60.0, 10.0),
    ("c5", "native", 0.25, 0.25),
    ("c6", "native", 60.0, 10.0),
    ("s3", "esphome", 60.0, 10.0),
    ("esp32", "native", 60.0, 0.0),
    (None, "esphome", 60.0, 0.0),
])
def test_improv_provision_usb_reenumeration_timeout(monkeypatch, chip, frontend, timeout, wait) -> None:
    observed = []

    def capture_port(port, **kwargs):
        observed.append((port, kwargs))
        raise SystemExit(1)

    monkeypatch.setattr(device_control, "resolve_serial_candidate", capture_port)

    with pytest.raises(SystemExit):
        device_control.run_improv_provision_command(
            argparse.Namespace(
                port="/dev/cu.usbmodem01",
                chip=chip,
                frontend=frontend,
                ssid="lab",
                password_env="TEST_ESPECTRE_WIFI_PASSWORD",
                timeout=timeout,
                json=False,
            )
        )

    assert observed == [
        (
            "/dev/cu.usbmodem01",
            {
                "chip": chip,
                "frontend": frontend,
                "purpose": "improv",
                "wait_timeout_s": wait,
                "uart_fallback_after_s": None,
            },
        )
    ]


@pytest.mark.parametrize("timeout, uart_at, usb_at, selected, elapsed", [
    (None, 0.0, None, "uart", 10.0),
    (10.0, 0.0, None, "uart", 5.0),
    (0.25, 0.0, None, "uart", 0.125),
    (60.0, 0.0, None, "uart", 10.0),
    (2.0, 0.0, 0.5, "usb", 0.5),
    (2.0, None, 1.4, "usb", 1.4),
    (2.0, 1.4, None, "uart", 1.4),
])
def test_improv_reserves_time_for_uart_without_abandoning_usb_discovery(
    monkeypatch, timeout, uart_at, usb_at, selected, elapsed,
) -> None:
    import serial.tools.list_ports

    uart = SimpleNamespace(device="uart", description="FTDI UART", vid=0x0403)
    usb = SimpleNamespace(device="usb", description="USB JTAG/serial", vid=0x303A, pid=0x1001)
    clock = [0.0]

    def available_ports():
        return [
            port for port, arrival in ((uart, uart_at), (usb, usb_at))
            if arrival is not None and clock[0] + 1e-9 >= arrival
        ]

    monkeypatch.setattr(serial.tools.list_ports, "comports", available_ports)
    monkeypatch.setattr(common.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(common.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    monkeypatch.setenv("ESPECTRE_WIFI_PASSWORD", "test")
    client = MagicMock()
    provision = client.return_value.__enter__.return_value.provision
    provision.return_value = SimpleNamespace(endpoint=None)
    monkeypatch.setattr(device_control, "ImprovSerialClient", client)

    args = ["provision", "--frontend", "esphome", "--chip", "s3", "--ssid", "lab"]
    if timeout is not None:
        args.extend(["--timeout", str(timeout)])
    assert app.main(args) == 0
    assert client.call_args.args[0] == selected
    assert clock[0] == pytest.approx(elapsed)
    budget = 120.0 if timeout is None else timeout
    assert provision.call_args.kwargs["timeout"] == pytest.approx(budget - elapsed)


@pytest.mark.parametrize("timeout", ["nan", "inf", "-inf", "0", "-1"])
def test_improv_provision_rejects_invalid_timeout_before_port_selection(monkeypatch, timeout) -> None:
    monkeypatch.setattr(device_control, "resolve_serial_candidate", lambda *_args, **_kwargs: pytest.fail("port queried"))
    assert app.main(["provision", "--ssid", "lab", f"--timeout={timeout}"]) == 1


@pytest.mark.parametrize("port_delay, prompt_delay, open_delay", [
    (1.0, 0.0, 0.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.25, 0.25),
])
def test_improv_provision_does_not_start_after_timeout(monkeypatch, port_delay, prompt_delay, open_delay) -> None:
    clock = [0.0]
    monkeypatch.setattr(device_control.time, "monotonic", lambda: clock[0])

    def port(*_args, **_kwargs):
        clock[0] += port_delay
        return common.SerialCandidate("/dev/cu.usbmodem01", "c3", "usb_serial_jtag")

    def prompt(_prompt):
        assert clock[0] < 1.0
        clock[0] += prompt_delay
        return "test"

    def open_port(_port, *, usb_cdc):
        assert not usb_cdc
        assert clock[0] < 1.0
        clock[0] += open_delay
        return client

    client = MagicMock()
    monkeypatch.delenv("ESPECTRE_WIFI_PASSWORD", raising=False)
    monkeypatch.setattr(device_control, "resolve_serial_candidate", port)
    monkeypatch.setattr(device_control.getpass, "getpass", prompt)
    monkeypatch.setattr(device_control, "ImprovSerialClient", open_port)
    assert app.main(["provision", "--chip", "c3", "--ssid", "lab", "--timeout", "1"]) == 1
    client.__enter__.return_value.provision.assert_not_called()
    assert clock[0] == 1.0


def test_improv_provision_validates_port_before_requesting_password(monkeypatch) -> None:
    def reject_port(*_args, **_kwargs):
        raise SystemExit(1)

    monkeypatch.delenv("TEST_ESPECTRE_WIFI_PASSWORD", raising=False)
    monkeypatch.setattr(
        device_control,
        "resolve_serial_candidate",
        reject_port,
    )
    monkeypatch.setattr(
        device_control.getpass,
        "getpass",
        lambda _prompt: pytest.fail(
            "password must not be requested before port validation"
        ),
    )

    with pytest.raises(SystemExit):
        device_control.run_improv_provision_command(
            argparse.Namespace(
                port=None,
                chip=None,
                frontend="native",
                ssid="lab",
                password_env="TEST_ESPECTRE_WIFI_PASSWORD",
                timeout=60.0,
                json=False,
            )
        )


@pytest.mark.parametrize("elapsed", [0.0, 0.9])
def test_improv_provision_prompts_and_prints_text_result(monkeypatch, capsys, elapsed) -> None:
    clock = [0.0]
    monkeypatch.setattr(device_control.time, "monotonic", lambda: clock[0])

    def select_port(*_args, **_kwargs):
        clock[0] += elapsed
        return common.SerialCandidate("/dev/cu.valid", None, "usb_serial_jtag")

    class FakeImprovClient:
        def __init__(self, _port, *, usb_cdc):
            assert not usb_cdc

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def provision(self, _ssid, password, *, timeout):
            assert password == "prompted-secret"
            assert timeout == 30.0 - elapsed
            return SimpleNamespace(
                endpoint="http://192.0.2.10",
                device_info=(),
                states=(),
            )

    monkeypatch.delenv("TEST_ESPECTRE_WIFI_PASSWORD", raising=False)
    monkeypatch.setattr(device_control, "resolve_serial_candidate", select_port)
    monkeypatch.setattr(device_control.getpass, "getpass", lambda _prompt: "prompted-secret")
    monkeypatch.setattr(device_control, "ImprovSerialClient", FakeImprovClient)

    result = device_control.run_improv_provision_command(
        argparse.Namespace(
            port=None,
            chip="c3" if elapsed else None,
            frontend="native",
            ssid="lab",
            password_env="TEST_ESPECTRE_WIFI_PASSWORD",
            timeout=30.0,
            json=False,
        )
    )

    assert result == 0
    assert capsys.readouterr().out.splitlines() == [
        "Improv provisioning completed.",
        "Device endpoint: http://192.0.2.10/espectre/v1",
    ]


def test_resolve_direct_endpoint_supports_explicit_and_discovered_devices(
    monkeypatch,
) -> None:
    observed = []
    records = [SimpleNamespace(endpoint="http://192.0.2.20/espectre/v1", device_id_text="0000000000000001")]
    monkeypatch.setattr(
        device_control,
        "discover_devices",
        lambda **kwargs: observed.append(("discover", kwargs)) or records,
    )
    monkeypatch.setattr(
        device_control,
        "select_discovered_device",
        lambda found, **kwargs: observed.append(("select", found, kwargs)) or records[0],
    )

    explicit = argparse.Namespace(endpoint="http://192.0.2.19", chip=None)
    assert device_control._resolve_direct_endpoint(explicit) == (
        "http://192.0.2.19/espectre/v1", None
    )
    with pytest.raises(ValueError, match="--chip requires --frontend discovery"):
        device_control._resolve_direct_endpoint(
            argparse.Namespace(endpoint="http://192.0.2.19", chip="c6")
        )

    discovered = argparse.Namespace(
        endpoint=None,
        chip="c6",
        frontend="native",
        discovery_timeout=2.5,
    )
    assert device_control._resolve_direct_endpoint(discovered) == (records[0].endpoint, records[0].device_id_text)
    assert observed == [
        ("discover", {"frontend": "native", "timeout_s": 2.5}),
        (
            "select",
            records,
            {"frontend_label": "native", "chip": "c6"},
        ),
    ]


@pytest.mark.parametrize("actual_id", ["0000000000000001", "0000000000000002", None])
def test_direct_discovered_write_requires_the_selected_device(monkeypatch, actual_id):
    selected = SimpleNamespace(endpoint="http://192.0.2.20/espectre/v1", device_id_text="0000000000000001")
    monkeypatch.setattr(device_control, "discover_devices", lambda **_kwargs: [selected])
    monkeypatch.setattr(device_control, "select_discovered_device", lambda *_args, **_kwargs: selected)
    factory = MagicMock()
    client = factory.return_value.__enter__.return_value
    client.request.side_effect = [{"device_id": actual_id}, {"accepted": True}]
    monkeypatch.setattr(device_control, "DirectClient", factory)
    args = argparse.Namespace(
        endpoint=None, frontend="native", discovery_timeout=2.0, origin="http://localhost", timeout=5.0,
        http_method="patch", resource="sensing", data='{"threshold": 0.3}',
    )
    expected = [call("get", "device")]
    status = device_control.run_direct_request_command(args)
    if actual_id == selected.device_id_text:
        expected.append(call("patch", "sensing", {"threshold": 0.3}))
        assert status == 0
    else:
        assert status == 1
    assert client.request.call_args_list == expected


@pytest.mark.parametrize(
    ("http_method", "resource", "expected_negotiate"),
    [("get", "capabilities", False), ("post", "config", True)],
)
def test_direct_request_negotiates_only_when_required(
    monkeypatch, capsys, http_method, resource, expected_negotiate
) -> None:
    events = []

    class FakeDirectClient:
        def __init__(self, endpoint, *, origin, timeout):
            events.append(("open", endpoint, origin, timeout))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def negotiate(self):
            events.append("negotiate")

        def request(self, method, requested_resource, params):
            events.append(("request", method, requested_resource, params))
            return {"ok": True}

    monkeypatch.setattr(device_control, "DirectClient", FakeDirectClient)
    result = device_control.run_direct_request_command(
        argparse.Namespace(
            data='{"sample": 1}',
            endpoint="http://192.0.2.30",
            chip=None,
            frontend="native",
            discovery_timeout=2.0,
            origin="http://localhost",
            timeout=5.0,
            http_method=http_method,
            resource=resource,
        )
    )

    assert result == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True}
    assert ("negotiate" in events) is expected_negotiate
    assert events[0] == (
        "open",
        "http://192.0.2.30/espectre/v1",
        "http://localhost",
        5.0,
    )
    assert events[-1] == ("request", http_method, resource, {"sample": 1})


@pytest.mark.parametrize("data", ["not-json", "[]"])
def test_direct_request_rejects_invalid_data(data, capsys) -> None:
    result = device_control.run_direct_request_command(
        argparse.Namespace(data=data)
    )

    assert result == 1
    assert capsys.readouterr().out.startswith("Direct request failed:")


def test_resolve_esphome_config_supports_chip_and_explicit_path(tmp_path: Path) -> None:
    relative = Path("src/cpp/frontend/esphome/examples/espectre-c3.yaml")

    assert targets.resolve_esphome_config("c3", None).name == "espectre-c3.yaml"
    assert targets.resolve_esphome_config(None, str(relative)) == common.REPO_ROOT / relative
    assert targets.resolve_esphome_config(None, str(tmp_path)) == tmp_path


def test_esphome_build_roots_are_config_specific() -> None:
    roots = {
        esphome.esphome_build_root(config_path)
        for config_path in targets.ESPHOME_CONFIGS.values()
    }

    assert len(roots) == len(targets.ESPHOME_CONFIGS)
    for config_path in targets.ESPHOME_CONFIGS.values():
        assert esphome.esphome_build_root(config_path).name == config_path.stem


def test_resolve_target_helpers_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        targets.resolve_esphome_config(None, None)

    with pytest.raises(ValueError):
        targets.resolve_esphome_config("bad-chip", None)

    with pytest.raises(ValueError):
        targets.resolve_idf_target("native", "bad-chip")


def test_resolve_idf_target_returns_app_dir_and_target() -> None:
    app_dir, chip = targets.resolve_idf_target("matter", "c3")

    assert app_dir.name == "app"
    assert chip == "esp32c3"


def test_esp32_s2_is_supported_without_claiming_matter() -> None:
    assert targets.resolve_esphome_config("s2", None).name == "espectre-s2.yaml"
    assert targets.resolve_idf_target("native", "s2")[1] == "esp32s2"
    with pytest.raises(ValueError, match="Unsupported matter target: s2"):
        targets.resolve_idf_target("matter", "s2")


def test_esphome_command_environment_exports_shared_git_version(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    monkeypatch.delenv("ESPECTRE_GIT_VERSION", raising=False)
    monkeypatch.setattr(
        esphome,
        "detect_espectre_project_version",
        lambda: "2.8.0-417-g2b49a9c",
    )

    environment = esphome.esphome_command_environment(config_path)

    assert environment["ESPECTRE_GIT_VERSION"] == "2.8.0-417-g2b49a9c"
    assert environment["ESPHOME_BUILD_PATH"] == str(esphome.esphome_build_root(config_path))


def test_esphome_command_environment_preserves_explicit_git_version(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.0.0-release")
    monkeypatch.setattr(
        esphome,
        "detect_espectre_project_version",
        lambda *args, **kwargs: pytest.fail("explicit version must not be replaced"),
    )

    environment = esphome.esphome_command_environment(tmp_path / "firmware.yaml")

    assert environment["ESPECTRE_GIT_VERSION"] == "3.0.0-release"


def test_run_esphome_command_uses_resolved_config_and_device(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    build_dir = tmp_path / "build"
    calls: list[tuple[object, ...]] = []
    resolutions: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(
        esphome,
        "resolve_serial_port",
        lambda port, **kwargs: resolutions.append((port, kwargs)) or port,
    )
    monkeypatch.setattr(esphome, "resolve_esphome_build_artifact", lambda _config: build_dir / "espectre.bin")
    monkeypatch.setattr(
        esphome,
        "flash_prebuilt_idf_build",
        lambda *args, **kwargs: calls.append((*args, kwargs)),
    )
    monkeypatch.setattr(
        esphome.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("serial flash must use the shared IDF lifecycle"),
    )

    esphome.run_esphome_command(
        argparse.Namespace(chip="c3", config=None, esphome_command="flash", device="/dev/cu.usb")
    )

    assert calls == [
        (
            build_dir,
            "/dev/cu.usb",
            "esp32c3",
            {"chip": "c3", "erase": False},
        )
    ]
    assert resolutions == [
        (
            "/dev/cu.usb",
            {"chip": "c3", "frontend": "esphome", "purpose": "flash"},
        )
    ]


def test_run_esphome_serial_firmware_uses_factory_image(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    factory_image = tmp_path / "firmware.factory.bin"
    factory_image.write_bytes(b"factory")
    calls: list[tuple[object, ...]] = []
    resolutions: list[tuple[str, dict[str, object]]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(
        esphome,
        "resolve_serial_port",
        lambda port, **kwargs: resolutions.append((port, kwargs)) or port,
    )
    monkeypatch.setattr(
        esphome,
        "resolve_esphome_build_artifact",
        lambda _config: pytest.fail("a factory image must not require a local build artifact"),
    )
    monkeypatch.setattr(
        esphome,
        "flash_factory_image",
        lambda *args, **kwargs: calls.append((*args, kwargs)),
    )

    esphome.run_esphome_command(
        argparse.Namespace(
            chip="s2",
            config=None,
            esphome_command="flash",
            device="/dev/cu.loader",
            firmware=str(factory_image),
            erase=False,
        )
    )

    assert calls == [
        (
            factory_image,
            "/dev/cu.loader",
            "esp32s2",
            {
                "chip": "s2",
                "erase": False,
            },
        )
    ]
    assert resolutions == [
        (
            "/dev/cu.loader",
            {"chip": "s2", "frontend": "esphome", "purpose": "flash"},
        ),
    ]


def test_esphome_build_json_reports_the_cli_owned_artifact(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    artifact = tmp_path / ".esphome" / "build" / "espectre" / "build" / "espectre.bin"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"firmware")
    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(esphome.subprocess, "run", lambda *_args, **_kwargs: None)

    esphome.run_esphome_command(
        argparse.Namespace(
            chip="s3",
            config=None,
            esphome_command="build",
            device=None,
            clean=False,
            clean_all=False,
            json=True,
        )
    )

    metadata = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert metadata["artifact"] == str(artifact.resolve())
    assert metadata["frontend"] == "esphome"


@pytest.mark.parametrize("source", ["firmware_bin_path", "build_path", "config_root"])
def test_esphome_json_and_serial_flash_use_the_selected_c6_profile(
    monkeypatch, tmp_path: Path, capsys, source: str,
) -> None:
    config = tmp_path / "espectre-xiao.yaml"
    config.write_text("esphome:\n  name: espectre-xiao\n", encoding="utf-8")
    root = tmp_path / ".esphome" / "build"
    xiao = root / "espectre-xiao" / "espectre-xiao" / "build" / "espectre-xiao.bin"
    standard = root / "espectre-c6" / "espectre" / "build" / "espectre.bin"
    for path, data in [(xiao, b"xiao"), (standard, b"standard")]:
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
    if source != "config_root":
        storage = tmp_path / ".esphome" / "storage" / f"{config.name}.json"
        storage.parent.mkdir()
        metadata = {"build_path": str(xiao.parent.parent), "name": "espectre-xiao"}
        if source == "firmware_bin_path":
            metadata = {"firmware_bin_path": str(xiao)}
        storage.write_text(json.dumps(metadata), encoding="utf-8")
        # A previous node name can leave more than one build under this YAML.
        stale = root / "espectre-xiao" / "old" / "build" / "old.bin"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"old")

    flash = MagicMock()
    monkeypatch.setattr(esphome, "flash_prebuilt_idf_build", flash)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda port, **kwargs: port)
    monkeypatch.setattr(esphome.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.2.3")
    args = argparse.Namespace(chip="c6", config=str(config), esphome_command="build", json=True)
    esphome.run_esphome_command(args)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["artifact"] == str(xiao.resolve())
    assert report["firmware_sha256"] == hashlib.sha256(b"xiao").hexdigest()

    args.esphome_command = "flash"
    args.device = "/dev/cu.usb"
    esphome.run_esphome_command(args)
    flash.assert_called_once_with(xiao.parent, args.device, "esp32c6", chip="c6", erase=False)


@pytest.mark.parametrize("source", ["direct", "substitution", "include", "package-substitution"])
def test_esphome_prebuilt_image_does_not_require_unrelated_config_inputs(tmp_path: Path, source: str) -> None:
    config = tmp_path / "xiao.yaml"
    node = "esphome:\n  name: xiao\n"
    wifi = "substitutions:\n  wifi_ssid: !secret wifi_ssid\nwifi:\n  ssid: ${wifi_ssid}\n"
    package = "packages:\n  base: !include base.yaml\n"
    if source == "direct":
        config.write_text(node + "wifi:\n  ssid: !secret wifi_ssid\n" + package, encoding="utf-8")
    elif source == "substitution":
        config.write_text(node + wifi, encoding="utf-8")
    elif source == "include":
        config.write_text(node + "substitutions:\n  wifi_ssid: !include missing.yaml\n", encoding="utf-8")
    else:
        (tmp_path / "base.yaml").write_text(node, encoding="utf-8")
        config.write_text(package + wifi, encoding="utf-8")
    data = tmp_path / ".esphome"
    image = data / "build-by-config" / config.name / "xiao" / "build" / "xiao.bin"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"xiao")
    storage = data / "storage"
    storage.mkdir()
    (storage / "other.yaml.json").write_text("{", encoding="utf-8")
    (storage / "xiao.yaml.json").write_text(json.dumps({"firmware_bin_path": str(image)}), encoding="utf-8")
    assert esphome.resolve_esphome_build_artifact(config) == image


@pytest.mark.parametrize("source", [
    "relative", "absolute", "include", "package-name", "package-path", "package-both", "package-substitution",
    "package-internal-substitution",
])
def test_esphome_json_and_serial_flash_honor_explicit_build_path(
    monkeypatch, tmp_path: Path, capsys, caplog, source: str,
) -> None:
    config = tmp_path / "room.yaml"
    data = tmp_path / ".esphome"
    build_path = tmp_path / "output" if source == "absolute" else Path("custom-room")
    if source == "include":
        config.write_text("substitutions:\n  room: room\nesphome: !include node.yaml\n", encoding="utf-8")
        (tmp_path / "node.yaml").write_text("name: espectre\nbuild_path: custom-${room}\n", encoding="utf-8")
    elif source.startswith("package-"):
        package, local = {
            "package-name": ("esphome:\n  name: espectre\n", "esphome:\n  build_path: custom-room\n"),
            "package-path": ("esphome:\n  build_path: custom-room\n", "esphome:\n  name: espectre\n"),
            "package-both": ("esphome:\n  name: espectre\n  build_path: custom-room\n", ""),
            "package-substitution": (
                "substitutions:\n  room: room\n",
                "esphome:\n  name: espectre\n  build_path: custom-${room}\n",
            ),
            "package-internal-substitution": (
                "substitutions:\n  room: room\nesphome:\n  name: espectre\n  build_path: custom-${room}\n",
                "",
            ),
        }[source]
        (tmp_path / "base.yaml").write_text(package + "wifi:\n  ssid: !secret wifi_ssid\n", encoding="utf-8")
        config.write_text(f"packages:\n  base: !include base.yaml\n{local}api: !include api.yaml\n", encoding="utf-8")
    else:
        config.write_text(f"esphome:\n  name: espectre\n  build_path: {build_path}\n", encoding="utf-8")
    image = data / build_path / "build" / "espectre.bin"
    stale = data / "build-by-config" / config.name / "espectre" / "build" / "espectre.bin"
    for path, content in ((image, b"current"), (stale, b"old")):
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    storage = data / "storage" / f"{config.name}.json"
    storage.parent.mkdir()
    metadata = {"name": "espectre", "build_path": str(image.parents[1])}
    if source != "absolute":
        metadata["firmware_bin_path"] = str(image)
    storage.write_text(json.dumps(metadata), encoding="utf-8")

    flash = MagicMock()
    monkeypatch.setattr(esphome, "flash_prebuilt_idf_build", flash)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda port, **kwargs: port)
    monkeypatch.setattr(esphome.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.2.3")
    args = argparse.Namespace(chip="s3", config=str(config), esphome_command="build", json=True)
    esphome.run_esphome_command(args)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["artifact"] == str(image.resolve())
    assert report["firmware_sha256"] == hashlib.sha256(b"current").hexdigest()

    args.esphome_command = "flash"
    args.device = "/dev/cu.usb"
    esphome.run_esphome_command(args)
    flash.assert_called_once_with(image.parent, args.device, "esp32s3", chip="s3", erase=False)
    assert not [record for record in caplog.records if record.name == "esphome.components.substitutions"]


@pytest.mark.parametrize("state", ["stale", "package-stale", "missing", "foreign", "renamed", "undeclared"])
def test_esphome_explicit_build_path_rejects_unverified_artifacts(tmp_path: Path, state: str) -> None:
    config = tmp_path / "room.yaml"
    data = tmp_path / ".esphome"
    override = "" if state == "undeclared" else "  build_path: custom-room\n"
    config.write_text(f"esphome:\n  name: espectre\n{override}", encoding="utf-8")
    if state == "package-stale":
        config.write_text("packages:\n  base: !include base.yaml\nwifi:\n  ssid: !secret wifi_ssid\n", encoding="utf-8")
        (tmp_path / "base.yaml").write_text("esphome:\n  name: espectre\n  build_path: custom-room\n", encoding="utf-8")
    stale = data / "build-by-config" / config.name / "espectre" / "build" / "espectre.bin"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    name = "old" if state == "renamed" else "espectre"
    directory = "other" if state == "foreign" else "custom-room"
    image = data / directory / "build" / f"{name}.bin"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"other")
    storage = data / "storage" / f"{config.name}.json"
    storage.parent.mkdir()
    if state in ("stale", "package-stale"):
        image = stale
    metadata = {"name": name, "build_path": str(image.parents[1]), "firmware_bin_path": str(image)}
    if state != "missing":
        storage.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        esphome.resolve_esphome_build_artifact(config)


@pytest.mark.parametrize("first_metadata", [False, True])
@pytest.mark.parametrize("other", ["room.yml", "studio.yaml"])
def test_esphome_explicit_build_path_cannot_claim_a_sibling_build(
    tmp_path: Path, first_metadata: bool, other: str,
) -> None:
    config = tmp_path / "room.yaml"
    sibling = tmp_path / other
    config.write_text("esphome:\n  name: espectre\n", encoding="utf-8")
    sibling.write_text("esphome:\n  name: espectre\n  build_path: build-by-config/room.yaml/espectre\n", encoding="utf-8")
    image = tmp_path / ".esphome" / "build-by-config" / config.name / "espectre" / "build" / "espectre.bin"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"shared")
    storage = tmp_path / ".esphome" / "storage"
    storage.mkdir()
    (storage / f"{sibling.name}.json").write_text(json.dumps({"firmware_bin_path": str(image)}), encoding="utf-8")
    if first_metadata:
        metadata = {"name": "espectre", "build_path": str(image.parents[1])}
        (storage / f"{config.name}.json").write_text(json.dumps(metadata), encoding="utf-8")
        with pytest.raises(FileNotFoundError):
            esphome.resolve_esphome_build_artifact(sibling)
    with pytest.raises(FileNotFoundError):
        esphome.resolve_esphome_build_artifact(config)


@pytest.mark.parametrize("first", ["room.yaml", "room.yml"])
@pytest.mark.parametrize("node", ["espectre", "living-room"])
def test_esphome_same_stem_builds_stay_separate(monkeypatch, tmp_path: Path, capsys, first: str, node: str) -> None:
    configs = [tmp_path / first, tmp_path / ("room.yml" if first == "room.yaml" else "room.yaml")]
    images = {}

    def compile_config(command, *, check, env):
        config = Path(command[-1])
        image = Path(env["ESPHOME_BUILD_PATH"]) / node / "build" / f"{node}.bin"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(config.name.encode())
        images[config] = image

    flash = MagicMock()
    monkeypatch.setattr(esphome, "flash_prebuilt_idf_build", flash)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda port, **kwargs: port)
    monkeypatch.setattr(esphome.subprocess, "run", compile_config)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.2.3")
    for config in configs:
        config.write_text(f"esphome:\n  name: {node}\n", encoding="utf-8")
        args = argparse.Namespace(chip="c6", config=str(config), esphome_command="build", json=True)
        esphome.run_esphome_command(args)
        report = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert report["artifact"] == str(images[config].resolve())

    for config in configs:
        assert images[config].read_bytes() == config.name.encode()
        args = argparse.Namespace(chip="c6", config=str(config), esphome_command="flash", device="/dev/cu.usb")
        esphome.run_esphome_command(args)
        flash.assert_called_with(images[config].parent, args.device, "esp32c6", chip="c6", erase=False)


@pytest.mark.parametrize("source", ["missing", "firmware_bin_path", "build_path", "removed_sibling"])
def test_esphome_rejects_shared_legacy_output(monkeypatch, tmp_path: Path, source: str) -> None:
    config = tmp_path / "room.yaml"
    sibling = tmp_path / "room.yml"
    for path in (config, sibling):
        path.write_text("esphome:\n  name: sensor\n", encoding="utf-8")
    image = tmp_path / ".esphome" / "build" / "room" / "sensor" / "build" / "sensor.bin"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"other config")
    storage = tmp_path / ".esphome" / "storage"
    storage.mkdir()
    if source != "missing":
        metadata = {"name": "sensor", "build_path": str(image.parent.parent)}
        if source == "firmware_bin_path":
            metadata = {"firmware_bin_path": str(image)}
        (storage / f"{config.name}.json").write_text(json.dumps(metadata), encoding="utf-8")
        if source == "removed_sibling":
            (storage / f"{sibling.name}.json").write_text(json.dumps(metadata), encoding="utf-8")
            sibling.unlink()

    flash = MagicMock()
    monkeypatch.setattr(esphome, "flash_prebuilt_idf_build", flash)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda port, **kwargs: port)
    monkeypatch.setattr(esphome.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.2.3")
    for action, device in [("build", None), ("flash", "/dev/cu.usb")]:
        args = argparse.Namespace(chip="c6", config=str(config), esphome_command=action, device=device, json=True)
        with pytest.raises(SystemExit) as exc:
            esphome.run_esphome_command(args)
        assert exc.value.code == 1
    flash.assert_not_called()


@pytest.mark.parametrize("state", ["missing", "ambiguous", "stale", "wrong_name", "wrong_path"])
def test_esphome_json_and_serial_flash_refuse_an_unidentified_image(
    monkeypatch, tmp_path: Path, state: str,
) -> None:
    config = tmp_path / "espectre-xiao.yaml"
    config.write_text("esphome:\n  name: espectre-xiao\n", encoding="utf-8")
    root = tmp_path / ".esphome" / "build"
    standard = root / "espectre" / "build" / "espectre.bin"
    standard.parent.mkdir(parents=True)
    standard.write_bytes(b"standard")
    if state == "ambiguous":
        for name in ("old", "new"):
            image = root / config.stem / name / "build" / f"{name}.bin"
            image.parent.mkdir(parents=True)
            image.write_bytes(name.encode())
    if state in {"stale", "wrong_name", "wrong_path"}:
        storage = tmp_path / ".esphome" / "storage" / f"{config.name}.json"
        storage.parent.mkdir()
        metadata = {
            "stale": {"firmware_bin_path": str(root / "missing.bin")},
            "wrong_name": {"firmware_bin_path": str(standard), "name": "espectre-xiao"},
            "wrong_path": {"firmware_bin_path": str(standard), "build_path": str(root / config.stem)},
        }
        storage.write_text(json.dumps(metadata[state]), encoding="utf-8")

    flash = MagicMock()
    monkeypatch.setattr(esphome, "flash_prebuilt_idf_build", flash)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda port, **kwargs: port)
    monkeypatch.setattr(esphome.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setenv("ESPECTRE_GIT_VERSION", "3.2.3")
    for action, device in [("build", None), ("flash", "/dev/cu.usb")]:
        args = argparse.Namespace(chip="c6", config=str(config), esphome_command=action, device=device, json=True)
        with pytest.raises(SystemExit) as exc:
            esphome.run_esphome_command(args)
        assert exc.value.code == 1
    flash.assert_not_called()


def test_idf_build_json_reports_the_selected_build_directory(tmp_path: Path, capsys) -> None:
    artifact = tmp_path / "build-esp32s3" / "espectre-native.bin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"firmware")

    idf.print_idf_build_metadata("native", "s3", tmp_path, "build-esp32s3")

    metadata = json.loads(capsys.readouterr().out)
    assert metadata["artifact"] == str(artifact.resolve())
    assert metadata["frontend"] == "native"


def test_run_esphome_flash_uploads_prebuilt_firmware(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    firmware_path = tmp_path / "firmware.ota.bin"
    firmware_path.write_bytes(b"firmware")
    calls: list[list[str]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(
        esphome,
        "resolve_serial_port",
        lambda *_args, **_kwargs: pytest.fail("OTA uploads must not resolve a serial port"),
    )
    monkeypatch.setattr(esphome.subprocess, "run", lambda cmd, check, **_kwargs: calls.append(cmd))

    esphome.run_esphome_command(
        argparse.Namespace(
            chip="c6",
            config=None,
            esphome_command="flash",
            device="espectre.local",
            firmware=str(firmware_path),
        )
    )

    assert calls == [
        [
            *esphome.ESPHOME_COMMAND_PREFIX,
            "upload",
            str(config_path),
            "--device",
            "espectre.local",
            "--file",
            str(firmware_path),
        ]
    ]


def test_run_esphome_flash_can_erase_all_data_before_upload(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    build_dir = tmp_path / "build"
    calls: list[tuple[object, ...]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(esphome, "resolve_serial_port", lambda *_args, **_kwargs: "/dev/cu.resolved")
    monkeypatch.setattr(esphome, "resolve_esphome_build_artifact", lambda _config: build_dir / "espectre.bin")
    monkeypatch.setattr(
        esphome,
        "flash_prebuilt_idf_build",
        lambda *args, **kwargs: calls.append((*args, kwargs)),
    )
    monkeypatch.setattr(
        esphome.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("serial flash must use the shared IDF lifecycle"),
    )

    esphome.run_esphome_command(
        argparse.Namespace(
            chip="s2",
            config=None,
            esphome_command="flash",
            device=None,
            firmware=None,
            erase=True,
        )
    )

    assert calls == [
        (
            build_dir,
            "/dev/cu.resolved",
            "esp32s2",
            {"chip": "s2", "erase": True},
        )
    ]


def test_run_esphome_monitor_uses_logs_action(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    calls: list[list[str]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(
        esphome,
        "resolve_serial_port",
        lambda port, **_kwargs: port,
    )
    monkeypatch.setattr(esphome.subprocess, "run", lambda cmd, check, **_kwargs: calls.append(cmd))

    esphome.run_esphome_command(
        argparse.Namespace(chip="c3", config=None, esphome_command="monitor", device="/dev/cu.usb")
    )

    assert calls == [
        [*esphome.ESPHOME_COMMAND_PREFIX, "logs", str(config_path), "--device", "/dev/cu.usb"]
    ]


def test_run_esphome_command_build_runs_esphome_clean_when_requested(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    calls: list[tuple[list[str], str]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(
        esphome.subprocess,
        "run",
        lambda cmd, check, env, **_kwargs: calls.append((cmd, env["ESPHOME_BUILD_PATH"])),
    )

    esphome.run_esphome_command(
        argparse.Namespace(chip="c3", config=None, esphome_command="build", device=None, clean=True, clean_all=False)
    )

    build_root = str(tmp_path / ".esphome" / "build" / "firmware")
    assert calls == [
        ([*esphome.ESPHOME_COMMAND_PREFIX, "clean", str(config_path)], build_root),
        ([*esphome.ESPHOME_COMMAND_PREFIX, "compile", str(config_path)], build_root),
    ]


def test_run_esphome_command_build_runs_esphome_clean_all_when_requested(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    calls: list[list[str]] = []

    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)
    monkeypatch.setattr(esphome.subprocess, "run", lambda cmd, check, **_kwargs: calls.append(cmd))

    esphome.run_esphome_command(
        argparse.Namespace(chip="c3", config=None, esphome_command="build", device=None, clean=False, clean_all=True)
    )

    assert calls == [
        [*esphome.ESPHOME_COMMAND_PREFIX, "clean-all", str(config_path)],
        [*esphome.ESPHOME_COMMAND_PREFIX, "compile", str(config_path)],
    ]


def test_run_esphome_command_handles_missing_config(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: missing)

    with pytest.raises(SystemExit):
        esphome.run_esphome_command(
            argparse.Namespace(chip="c3", config=None, esphome_command="build", device=None, clean=False, clean_all=False)
        )


def test_run_esphome_command_surfaces_subprocess_failures(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "firmware.yaml"
    config_path.write_text("esphome:", encoding="utf-8")
    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config_path)

    def _raise_not_found(_cmd, check, **_kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(esphome.subprocess, "run", _raise_not_found)
    with pytest.raises(SystemExit):
        esphome.run_esphome_command(
            argparse.Namespace(chip="c3", config=None, esphome_command="build", device=None, clean=False, clean_all=False)
        )

    def _raise_called(_cmd, check, **_kwargs):
        raise subprocess.CalledProcessError(7, ["esphome"])

    monkeypatch.setattr(esphome.subprocess, "run", _raise_called)
    with pytest.raises(SystemExit) as exc:
        esphome.run_esphome_command(
            argparse.Namespace(chip="c3", config=None, esphome_command="build", device=None, clean=False, clean_all=False)
        )

    assert exc.value.code == 7


@pytest.fixture
def idf_publication_stub(monkeypatch):
    """Isolate launcher and cleanup tests whose fake compilers produce no files."""
    monkeypatch.setattr(idf, "publish_idf_build", lambda *_args: None)


def test_run_idf_command_build_uses_wifi_defaults_when_present(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "sdkconfig.wifi").write_text("", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


@pytest.mark.parametrize("frontend", ["native", "matter"])
@pytest.mark.parametrize("backend", ["local", "docker"])
@pytest.mark.parametrize("sdk_location", ["external", "checkout"])
def test_run_idf_build_tracks_sdk_changes_and_return_to_checkout(
    monkeypatch, tmp_path: Path, idf_publication_stub, frontend, backend, sdk_location
) -> None:
    repo_root = tmp_path / "repo"
    app_dir = repo_root / "src" / "cpp" / "frontend" / frontend / "app"
    app_dir.mkdir(parents=True)
    bundle_parent = tmp_path if sdk_location == "external" else repo_root
    sdk_roots = [bundle_parent / "sdk bundle a", bundle_parent / "sdk bundle b"]
    for sdk_root in sdk_roots:
        sdk_root.mkdir()
    calls: list[list[str]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")
    monkeypatch.setattr(idf, "REPO_ROOT", repo_root)
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: None)
    monkeypatch.setattr(
        idf, "resolve_idf_build_backend",
        lambda *_args: idf.ResolvedIdfBuildBackend(
            mode=backend, idf_environment=env, docker="/usr/bin/docker"
        ),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, **_kwargs: calls.append(cmd))
    args = argparse.Namespace(chip="c3", idf_command="build", backend=backend)

    for sdk_root in [*sdk_roots, None]:
        if sdk_root is None:
            monkeypatch.delenv("ESPECTRE_SDK_ROOT")
        else:
            monkeypatch.setenv("ESPECTRE_SDK_ROOT", str(sdk_root))
        idf.run_idf_command(frontend, args)

    build_commands = [shlex.split(cmd[-1]) if backend == "docker" else cmd for cmd in calls]
    selections = [
        next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("-DESPECTRE_SDK_ROOT="))
        for cmd in build_commands
    ]
    assert len(set(selections)) == 3
    assert selections[-1] == ""
    assert len({cmd[cmd.index("-B") + 1] for cmd in build_commands}) == 1
    for sdk_root, selection, command in zip(sdk_roots, selections[:-1], calls[:-1], strict=True):
        if backend == "local":
            assert selection == str(sdk_root.resolve())
        else:
            assert f"ESPECTRE_SDK_ROOT={selection}" in command
            if sdk_location == "external":
                assert f"{sdk_root.resolve()}:{selection}:ro" in command
            else:
                assert selection == f"/work/{sdk_root.relative_to(repo_root).as_posix()}"
                assert f"{repo_root.resolve()}:/work" in command
    if backend == "docker":
        assert not any(arg.startswith("ESPECTRE_SDK_ROOT=") for arg in calls[-1])


def test_run_idf_command_build_ignores_shared_sdkconfig_target(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "sdkconfig").write_text('CONFIG_IDF_TARGET="esp32c6"\n', encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_uses_explicit_sdkconfig_when_missing(
    monkeypatch,
    tmp_path: Path,
    idf_publication_stub,
) -> None:
    app_dir = tmp_path / "app"
    build_dir = app_dir / "build-esp32c3"
    build_dir.mkdir(parents=True)
    generated_sdkconfig = build_dir / "sdkconfig.lightweight"
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setenv("ESPECTRE_IDF_SDKCONFIG", str(generated_sdkconfig))
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                f"-DSDKCONFIG={generated_sdkconfig}",
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_falls_back_to_cached_docker_backend(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(idf, "ensure_docker_backend", lambda _policy, *, image: "/usr/bin/docker")
    monkeypatch.setattr(idf, "run_idf_container", lambda **kwargs: calls.append(kwargs))

    idf.run_idf_command(
        "native",
        argparse.Namespace(
            chip="c3",
            idf_command="build",
            port=None,
            clean=False,
            clean_all=False,
            backend="auto",
            pull="ask",
            ota_channel="preview",
        ),
    )

    assert calls == [
        {
            "frontend": "native",
            "app_path": app_dir,
            "commands": [
                [
                    "idf.py",
                    "-B",
                    "build-esp32c3-docker",
                    "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                    "-DIDF_TARGET=esp32c3",
                    "-DESPECTRE_SDK_ROOT=",
                    "-DSDKCONFIG=build-esp32c3-docker/sdkconfig",
                    "-DNATIVE_OTA_CHANNEL=preview",
                    "build",
                ],
            ],
            "repo_root": common.REPO_ROOT,
            "sdkconfig_defaults": "sdkconfig.defaults",
            "pull_policy": "ask",
            "docker": "/usr/bin/docker",
        }
    ]


def test_run_idf_command_forced_local_backend_does_not_try_docker(monkeypatch, tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    docker_calls: list[str] = []

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(idf, "ensure_docker_backend", lambda policy, *, image: docker_calls.append(policy))

    with pytest.raises(SystemExit):
        idf.run_idf_command(
            "native",
            argparse.Namespace(
                chip="c3",
                idf_command="build",
                port=None,
                clean=False,
                clean_all=False,
                backend="local",
                pull="ask",
            ),
        )

    assert docker_calls == []


def test_docker_backend_failure_does_not_clean_existing_build(monkeypatch, tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    build_dir = app_dir / "build-esp32c3-docker"
    build_dir.mkdir(parents=True)
    (build_dir / "firmware.bin").write_text("keep", encoding="utf-8")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(
        idf,
        "ensure_docker_backend",
        lambda _policy, *, image: (_ for _ in ()).throw(idf.DockerBackendError("download declined")),
    )

    with pytest.raises(SystemExit):
        idf.run_idf_command(
            "native",
            argparse.Namespace(
                chip="c3",
                idf_command="build",
                port=None,
                clean=True,
                clean_all=False,
                backend="docker",
                pull="ask",
            ),
        )

    assert (build_dir / "firmware.bin").read_text(encoding="utf-8") == "keep"


def test_docker_backend_uses_cached_image_without_prompt(monkeypatch) -> None:
    prompts: list[str] = []
    monkeypatch.setattr(idf_container, "docker_executable", lambda: "/usr/bin/docker")
    monkeypatch.setattr(idf_container, "docker_daemon_is_running", lambda _docker: True)
    monkeypatch.setattr(idf_container, "docker_image_is_present", lambda _docker, _image: True)

    docker = idf_container.ensure_docker_backend("ask", input_fn=lambda prompt: prompts.append(prompt) or "n")

    assert docker == "/usr/bin/docker"
    assert prompts == []


def test_docker_backend_asks_before_downloading_missing_image(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(idf_container, "docker_executable", lambda: "/usr/bin/docker")
    monkeypatch.setattr(idf_container, "docker_daemon_is_running", lambda _docker: True)
    monkeypatch.setattr(idf_container, "docker_image_is_present", lambda _docker, _image: False)
    monkeypatch.setattr(idf_container, "_interactive_terminal", lambda: True)
    monkeypatch.setattr(
        idf_container.subprocess,
        "run",
        lambda command, check: calls.append(command) or SimpleNamespace(returncode=0),
    )

    idf_container.ensure_docker_backend("ask", input_fn=lambda _prompt: "yes")

    assert calls == [["/usr/bin/docker", "pull", idf_container.IDF_DOCKER_IMAGE]]


def test_docker_backend_requires_explicit_pull_in_noninteractive_session(monkeypatch) -> None:
    monkeypatch.setattr(idf_container, "docker_executable", lambda: "/usr/bin/docker")
    monkeypatch.setattr(idf_container, "docker_daemon_is_running", lambda _docker: True)
    monkeypatch.setattr(idf_container, "docker_image_is_present", lambda _docker, _image: False)
    monkeypatch.setattr(idf_container, "_interactive_terminal", lambda: False)

    with pytest.raises(idf_container.DockerBackendError, match="--pull missing"):
        idf_container.ensure_docker_backend("ask")


def test_docker_backend_waits_for_user_to_start_engine(monkeypatch) -> None:
    engine_states = iter((False, True))
    prompts: list[str] = []
    monkeypatch.setattr(idf_container, "docker_executable", lambda: "/usr/bin/docker")
    monkeypatch.setattr(idf_container, "docker_daemon_is_running", lambda _docker: next(engine_states))
    monkeypatch.setattr(idf_container, "docker_image_is_present", lambda _docker, _image: True)
    monkeypatch.setattr(idf_container, "_interactive_terminal", lambda: True)

    docker = idf_container.ensure_docker_backend(
        "ask", input_fn=lambda prompt: prompts.append(prompt) or ""
    )

    assert docker == "/usr/bin/docker"
    assert len(prompts) == 1


def test_build_docker_command_mounts_repository_and_uses_separate_build_dir(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    app_dir = repo_root / "src" / "cpp" / "frontend" / "native" / "app"
    app_dir.mkdir(parents=True)
    commands = [["idf.py", "-B", "build-esp32c3-docker", "build"]]

    command = idf_container.build_docker_command(
        "/usr/bin/docker",
        frontend="native",
        app_path=app_dir,
        commands=commands,
        repo_root=repo_root,
        sdkconfig_defaults="sdkconfig.defaults;sdkconfig.wifi",
    )

    assert command[:3] == ["/usr/bin/docker", "run", "--rm"]
    assert f"{repo_root.resolve()}:/work" in command
    assert "/work/src/cpp/frontend/native/app" in command
    assert "IDF_CCACHE_ENABLE=1" in command
    assert "CCACHE_DIR=/work/.cache/build/native-home/ccache" in command
    assert "CCACHE_MAXSIZE=2G" in command
    assert "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi" in command
    assert command[-1] == "idf.py -B build-esp32c3-docker build"
    assert (repo_root / ".cache" / "build" / "native-home" / "ccache").is_dir()


def test_apply_local_ccache_enables_when_binary_exists(monkeypatch) -> None:
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: "/usr/bin/ccache")
    env = {"PATH": "/usr/bin"}

    assert idf.apply_local_ccache(env) is True
    assert env["IDF_CCACHE_ENABLE"] == "1"


def test_apply_local_ccache_keeps_explicit_disable(monkeypatch) -> None:
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: "/usr/bin/ccache")
    env = {"IDF_CCACHE_ENABLE": "0", "PATH": "/usr/bin"}

    assert idf.apply_local_ccache(env) is False
    assert env["IDF_CCACHE_ENABLE"] == "0"


def test_idf_subprocess_env_injects_ccache_for_unconfigured_local_backend(monkeypatch) -> None:
    monkeypatch.delenv("IDF_CCACHE_ENABLE", raising=False)
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: "/opt/homebrew/bin/ccache")
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    process_env = idf.idf_subprocess_env(env)

    assert process_env is not None
    assert process_env["IDF_CCACHE_ENABLE"] == "1"


def test_idf_subprocess_env_inherits_shell_when_already_configured(monkeypatch) -> None:
    monkeypatch.setenv("IDF_CCACHE_ENABLE", "1")
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: "/opt/homebrew/bin/ccache")
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    assert idf.idf_subprocess_env(env) is None


def test_run_idf_command_build_uses_target_specific_defaults_when_present(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "sdkconfig.defaults.esp32").write_text("CONFIG_TEST=y\n", encoding="utf-8")
    (app_dir / "sdkconfig.wifi").write_text("", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="esp32", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.esp32;sdkconfig.wifi",
                "-DIDF_TARGET=esp32",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_cleans_generated_artifacts_when_requested(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    build_dir = app_dir / "build-esp32c3"
    build_dir.mkdir()
    (build_dir / "firmware.bin").write_text("bin", encoding="utf-8")
    legacy_build_dir = app_dir / "build"
    legacy_build_dir.mkdir()
    (legacy_build_dir / "firmware.bin").write_text("legacy", encoding="utf-8")
    (app_dir / "sdkconfig").write_text("CONFIG_TEST=y\n", encoding="utf-8")
    (app_dir / "sdkconfig.old").write_text("CONFIG_TEST_OLD=y\n", encoding="utf-8")
    (app_dir / "dependencies.lock").write_text("lock", encoding="utf-8")
    (app_dir / "sdkconfig.wifi").write_text("", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=True))

    assert not build_dir.exists()
    assert legacy_build_dir.exists()
    assert (app_dir / "sdkconfig").exists()
    assert (app_dir / "sdkconfig.old").exists()
    assert (app_dir / "dependencies.lock").exists()
    assert (app_dir / "sdkconfig.wifi").exists()
    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_uses_env_defaults_and_custom_build_dir(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    build_dir = app_dir / "build-esp32c3"
    build_dir.mkdir()
    (build_dir / "firmware.bin").write_text("bin", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []

    monkeypatch.setenv("SDKCONFIG_DEFAULTS", "sdkconfig.defaults;sdkconfig.extra.defaults")
    monkeypatch.setenv("ESPECTRE_IDF_BUILD_DIR", "build-esp32c3")
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(
        idf,
        "resolve_idf_environment",
        lambda *_: idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py"),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=True))

    assert not build_dir.exists()
    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.extra.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_uses_isolated_sdkconfig(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    isolated_sdkconfig = app_dir / ".benchmark.sdkconfig"
    calls: list[tuple[list[str], Path]] = []

    monkeypatch.setenv("ESPECTRE_IDF_SDKCONFIG", str(isolated_sdkconfig))
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(
        idf,
        "resolve_idf_environment",
        lambda *_: idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py"),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=True))

    sdkconfig_arg = f"-DSDKCONFIG={isolated_sdkconfig.resolve()}"
    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                sdkconfig_arg,
                "build",
            ],
            app_dir,
        ),
    ]


def test_run_idf_command_build_clean_all_removes_all_builds_and_shared_artifacts(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    for build_dir_name in ("build", "build-esp32", "build-esp32c3", "build-flash-esp32c3"):
        build_dir = app_dir / build_dir_name
        build_dir.mkdir()
        (build_dir / "artifact.bin").write_text("bin", encoding="utf-8")
    (app_dir / "sdkconfig").write_text("CONFIG_TEST=y\n", encoding="utf-8")
    (app_dir / "sdkconfig.old").write_text("CONFIG_TEST_OLD=y\n", encoding="utf-8")
    (app_dir / "dependencies.lock").write_text("lock", encoding="utf-8")
    (app_dir / "sdkconfig.wifi").write_text("", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf.shutil, "which", lambda binary: "/usr/bin/idf.py" if binary == "idf.py" else None)
    monkeypatch.setattr(
        idf,
        "resolve_idf_environment",
        lambda *_: idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py"),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command(
        "native",
        argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False, clean_all=True),
    )

    assert not (app_dir / "build").exists()
    assert not (app_dir / "build-esp32").exists()
    assert not (app_dir / "build-esp32c3").exists()
    assert not (app_dir / "build-flash-esp32c3").exists()
    assert not (app_dir / "sdkconfig").exists()
    assert not (app_dir / "sdkconfig.old").exists()
    assert not (app_dir / "dependencies.lock").exists()
    assert (app_dir / "sdkconfig.wifi").exists()
    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
        ),
    ]


def _write_flasher_args(build_dir: Path) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "app.bin").write_bytes(b"application")
    (build_dir / "bootloader.bin").write_bytes(b"bootloader")
    (build_dir / "flasher_args.json").write_text(
        json.dumps(
            {
                "write_flash_args": [
                    "--flash_mode",
                    "dio",
                    "--flash_freq",
                    "40m",
                    "--flash_size",
                    "4MB",
                ],
                "flash_files": {
                    "0x10000": "app.bin",
                    "0x0": "bootloader.bin",
                },
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("frontend, chip", [("native", "c3"), ("matter", "s3")])
def test_idf_flash_uses_last_successful_build_across_backends(monkeypatch, tmp_path, frontend, chip):
    app_dir = tmp_path / frontend
    app_dir.mkdir()
    idf_target = targets.IDF_TARGET_BY_CHIP[chip]
    monkeypatch.delenv("ESPECTRE_IDF_BUILD_DIR", raising=False)
    monkeypatch.setitem(idf.IDF_FRONTENDS, frontend, {"app_dir": app_dir, "targets": {chip: idf_target}})
    monkeypatch.setattr(idf, "resolve_serial_port", lambda port, **_kwargs: port)
    monkeypatch.setattr(idf, "read_matter_onboarding_for_command", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        idf, "resolve_idf_build_backend",
        lambda backend, _pull: idf.ResolvedIdfBuildBackend(
            mode=backend,
            idf_environment=idf.ResolvedIdfEnvironment(mode="path", source="test"),
            docker="docker",
        ),
    )
    payload = b""
    fail_build = False

    def compile_firmware(command, *, cwd):
        build_dir = Path(cwd) / command[command.index("-B") + 1]
        _write_flasher_args(build_dir)
        (build_dir / "app.bin").write_bytes(payload)
        if fail_build:
            raise subprocess.CalledProcessError(7, command)

    def compile_container(**kwargs):
        try:
            compile_firmware(kwargs["commands"][0], cwd=kwargs["app_path"])
        except subprocess.CalledProcessError as exc:
            raise idf_container.DockerBackendError("build failed") from exc

    monkeypatch.setattr(idf, "run_idf_subprocess", lambda command, _env, *, cwd: compile_firmware(command, cwd=cwd))
    monkeypatch.setattr(idf, "run_idf_container", compile_container)
    flashed = []

    def flash(command, *, cwd):
        offset = command.index("0x10000")
        flashed.append((Path(cwd), (Path(cwd) / command[offset + 1]).read_bytes()))

    monkeypatch.setattr(esptool_runner, "run_esptool", flash)
    previous_payload = None
    for index, backend in enumerate(("local", "docker", "local")):
        payload = f"firmware-{index}-{backend}".encode()
        build_args = app.build_parser().parse_args([frontend, "build", "--chip", chip, "--backend", backend])
        idf.run_idf_command(frontend, build_args)
        flash_args = app.build_parser().parse_args([frontend, "flash", "--chip", chip, "--port", "/dev/test"])
        idf.run_idf_command(frontend, flash_args)
        assert flashed[-1] == (app_dir / f"build-flash-{idf_target}", payload)
        assert flashed[-1][1] != previous_payload
        previous_payload = payload

        fail_build = True
        payload = b"incomplete build"
        with pytest.raises(SystemExit):
            idf.run_idf_command(frontend, build_args)
        idf.run_idf_command(frontend, flash_args)
        assert flashed[-1][1] == previous_payload
        fail_build = False


def test_idf_flash_preserves_explicit_build_directory_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ESPECTRE_IDF_BUILD_DIR", "custom-build")
    assert idf.resolve_flash_idf_selection("native", tmp_path, "c3") == ("esp32c3", "custom-build")


@pytest.mark.parametrize("failure", ["missing_binary", "manifest_replace"])
def test_idf_publication_keeps_previous_image_on_failure(monkeypatch, tmp_path, failure):
    build_dir = tmp_path / "build"
    published = tmp_path / "published"
    _write_flasher_args(build_dir)
    build_artifacts.publish_idf_flash_artifacts(build_dir, published)
    original = (published / "flasher_args.json").read_bytes()
    (build_dir / "app.bin").write_bytes(b"new firmware")
    if failure == "missing_binary":
        (build_dir / "bootloader.bin").unlink()
    else:
        replace = os.replace

        def fail_manifest(source, destination):
            if Path(destination).name == "flasher_args.json":
                raise OSError("publication interrupted")
            replace(source, destination)

        monkeypatch.setattr(build_artifacts.os, "replace", fail_manifest)
    with pytest.raises(OSError):
        build_artifacts.publish_idf_flash_artifacts(build_dir, published)
    assert (published / "flasher_args.json").read_bytes() == original
    for name in json.loads(original)["flash_files"].values():
        assert (published / name).is_file()


def test_idf_publication_is_self_contained_and_preserves_active_flash_files(monkeypatch, tmp_path):
    build_dir = tmp_path / "build"
    published = tmp_path / "published"
    _write_flasher_args(build_dir)
    metadata = esptool_runner.read_idf_flash_metadata(build_dir)
    (build_dir / "nested").mkdir()
    (build_dir / "app.bin").rename(build_dir / "nested" / "app.bin")
    metadata["flash_files"]["0x10000"] = "nested/app.bin"
    metadata["flash_files"]["0x0"] = str(build_dir / "bootloader.bin")
    # A second offset may legitimately contain the same bytes.
    metadata["flash_files"]["0x20000"] = "nested/app.bin"
    (build_dir / "flasher_args.json").write_text(json.dumps(metadata))
    build_artifacts.publish_idf_flash_artifacts(build_dir, published)
    previous = esptool_runner.read_idf_flash_metadata(published)
    (build_dir / "nested" / "app.bin").write_bytes(b"new firmware")
    replace = os.replace

    def check_commit(source, destination):
        if Path(destination).name == "flasher_args.json":
            assert esptool_runner.read_idf_flash_metadata(published) == previous
            for name in json.loads(Path(source).read_text())["flash_files"].values():
                assert (published / name).is_file()
        replace(source, destination)

    monkeypatch.setattr(build_artifacts.os, "replace", check_commit)
    build_artifacts.publish_idf_flash_artifacts(build_dir, published)
    current = esptool_runner.read_idf_flash_metadata(published)
    assert current["write_flash_args"] == metadata["write_flash_args"]
    assert (published / current["flash_files"]["0x10000"]).read_bytes() == b"new firmware"
    assert (published / previous["flash_files"]["0x10000"]).read_bytes() == b"application"
    assert all(Path(name).name == name for name in current["flash_files"].values())


@pytest.mark.parametrize(
    ("chip", "idf_target", "console", "before", "after", "baud"),
    [
        ("esp32", "esp32", "uart", "default-reset", "hard-reset", "115200"),
        ("s2", "esp32s2", "usb_cdc", "no-reset", "watchdog-reset", "115200"),
        ("s2", "esp32s2", "uart", "default-reset", "watchdog-reset", "460800"),
        ("s3", "esp32s3", "usb_serial_jtag", "default-reset", "watchdog-reset", "460800"),
        ("c6", "esp32c6", "usb_serial_jtag", "default-reset", "watchdog-reset", "460800"),
    ],
)
def test_flash_build_uses_one_esptool_session(
    monkeypatch,
    tmp_path: Path,
    chip: str,
    idf_target: str,
    console: str,
    before: str,
    after: str,
    baud: str,
) -> None:
    build_dir = tmp_path / "build"
    _write_flasher_args(build_dir)
    calls: list[tuple[list[str], Path, bool]] = []
    monkeypatch.setattr(
        esptool_runner,
        "serial_console_mode",
        lambda _chip, _port: console,
    )
    monkeypatch.setattr(
        esptool_runner.subprocess,
        "run",
        lambda command, *, cwd, check: calls.append((command, Path(cwd), check)),
    )

    esptool_runner.flash_build(
        build_dir,
        chip=chip,
        idf_target=idf_target,
        port="/dev/cu.test",
        erase=True,
    )

    assert calls == [
        (
            [
                sys.executable,
                "-m",
                "esptool",
                "--chip",
                idf_target,
                "--port",
                "/dev/cu.test",
                "--baud",
                baud,
                "--before",
                before,
                "--after",
                after,
                "write-flash",
                "--erase-all",
                "--flash-mode",
                "dio",
                "--flash-freq",
                "40m",
                "--flash-size",
                "4MB",
                "0x0",
                "bootloader.bin",
                "0x10000",
                "app.bin",
            ],
            build_dir,
            True,
        )
    ]


@pytest.mark.parametrize(
    ("chip", "idf_target", "after"),
    [
        ("esp32", "esp32", "hard-reset"),
        ("s3", "esp32s3", "watchdog-reset"),
        ("c5", "esp32c5", "watchdog-reset"),
    ],
)
def test_application_start_reboots_out_of_the_loader(
    monkeypatch,
    chip: str,
    idf_target: str,
    after: str,
) -> None:
    booted = False

    def run(command, *, cwd=None):
        nonlocal booted
        assert command[-1] == "run"
        # esptool's run command does not itself reboot the flasher stub.
        booted = command[command.index("--after") + 1] == after

    monkeypatch.setattr(esptool_runner, "run_esptool", run)
    esptool_runner.run_firmware(chip=chip, idf_target=idf_target, port="/dev/cu.test")

    assert booted


def test_factory_flash_and_application_start_use_public_esptool_commands(
    monkeypatch,
    tmp_path: Path,
) -> None:
    image = tmp_path / "factory.bin"
    image.write_bytes(b"factory")
    calls: list[tuple[list[str], Path | None]] = []
    monkeypatch.setattr(
        esptool_runner,
        "serial_console_mode",
        lambda selected_chip, _port: (
            "usb_cdc" if selected_chip == "s2" else "usb_serial_jtag"
        ),
    )
    monkeypatch.setattr(
        esptool_runner,
        "run_esptool",
        lambda args, *, cwd=None: calls.append((args, cwd)),
    )

    esptool_runner.flash_factory_image(
        image,
        chip="s2",
        idf_target="esp32s2",
        port="/dev/cu.loader",
        erase=False,
    )
    esptool_runner.run_firmware(
        chip="c6",
        idf_target="esp32c6",
        port="/dev/cu.test",
    )

    assert calls == [
        (
            [
                "--chip",
                "esp32s2",
                "--port",
                "/dev/cu.loader",
                "--baud",
                "115200",
                "--before",
                "no-reset",
                "--after",
                "watchdog-reset",
                "write-flash",
                "0x0",
                str(image),
            ],
            common.REPO_ROOT,
        ),
        (
            [
                "--chip",
                "esp32c6",
                "--port",
                "/dev/cu.test",
                "--before",
                "default-reset",
                "--after",
                "watchdog-reset",
                "run",
            ],
            common.REPO_ROOT,
        ),
    ]


def test_run_idf_flash_delegates_existing_build(monkeypatch, tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    build_dir = app_dir / "build-flash-esp32s3"
    _write_flasher_args(build_dir)
    calls: list[tuple[object, ...]] = []
    monkeypatch.setitem(
        idf.IDF_FRONTENDS,
        "native",
        {"app_dir": app_dir, "targets": {"s3": "esp32s3"}},
    )
    monkeypatch.setattr(idf, "resolve_serial_port", lambda port, **_kwargs: port)
    monkeypatch.setattr(
        idf,
        "flash_prebuilt_idf_build",
        lambda *args, **kwargs: calls.append((*args, kwargs)),
    )

    idf.run_idf_command(
        "native",
        argparse.Namespace(
            chip="s3",
            idf_command="flash",
            port="/dev/cu.test",
            erase=True,
        ),
    )

    assert calls == [
        (
            build_dir,
            "/dev/cu.test",
            "esp32s3",
            {"chip": "s3", "erase": True, "defer_boot": False},
        )
    ]


def test_matter_flash_fails_when_startup_codes_are_not_captured(
    monkeypatch,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "app"
    _write_flasher_args(app_dir / "build-flash-esp32c3")
    monkeypatch.setitem(
        idf.IDF_FRONTENDS,
        "matter",
        {"app_dir": app_dir, "targets": {"c3": "esp32c3"}},
    )
    monkeypatch.setattr(common, "_serial_ports", lambda: _usb_ports("/dev/cu.test"))
    monkeypatch.setattr(idf, "flash_prebuilt_idf_build", lambda *_args, **_kwargs: None)
    onboarding: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        idf,
        "read_matter_onboarding_for_command",
        lambda port, _args, *, boot_from_stub: onboarding.append((port, boot_from_stub)) or False,
    )

    with pytest.raises(SystemExit) as exc_info:
        idf.run_idf_command(
            "matter",
            argparse.Namespace(
                chip="c3",
                idf_command="flash",
                port="/dev/cu.test",
                erase=False,
            ),
        )

    assert exc_info.value.code == 1
    assert onboarding == [("/dev/cu.test", True)]


def test_run_matter_qr_reads_without_idf_environment(monkeypatch, tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    ports: list[str] = []

    monkeypatch.setitem(idf.IDF_FRONTENDS, "matter", {"app_dir": app_dir, "targets": {"c3": "esp32c3"}})
    monkeypatch.setattr(idf, "get_serial_port", lambda port, **_kwargs: port or "/dev/cu.auto")
    monkeypatch.setattr(
        idf,
        "read_matter_onboarding_for_command",
        lambda port, _args: ports.append(port) or True,
    )

    idf.run_idf_command(
        "matter",
        argparse.Namespace(
            chip="c3",
            idf_command="qr",
            port=None,
            no_reset=False,
            timeout=20.0,
            json=False,
        ),
    )

    assert ports == ["/dev/cu.auto"]


@pytest.mark.skipif(os.name != "posix", reason="HUPCL is a POSIX terminal flag")
@pytest.mark.parametrize("command, frontend, chip, vid, pid, description, hangup", [
    ("monitor", "native", "s2", 0x303A, 0x0002, "USB CDC", False),
    ("monitor", "esphome", None, 0x303A, 0x0002, "USB CDC", False),
    ("provision", "esphome", "s2", 0x303A, 0x0002, "USB CDC", False),
    ("provision", "native", None, 0x303A, 0x0002, "USB CDC", False),
    ("monitor", "micro", "s2", 0x303A, 0x0002, "USB CDC", True),
    ("monitor", "native", "c3", 0x303A, 0x1001, "USB JTAG/serial", True),
    ("provision", "esphome", "s2", 0x0403, 0x6001, "FTDI UART", True),
])
def test_serial_close_prevents_hangup_only_for_rom_cdc(
    monkeypatch, command, frontend, chip, vid, pid, description, hangup,
) -> None:
    import serial.tools.list_ports
    import termios

    closed = []

    class ObservedPort(serial.Serial):
        def read(self, size=1):
            raise KeyboardInterrupt

        def close(self):
            if self.is_open:
                closed.append(bool(termios.tcgetattr(self.fileno())[2] & termios.HUPCL))
            super().close()

    master, slave = os.openpty()
    try:
        attrs = termios.tcgetattr(slave)
        attrs[2] |= termios.HUPCL
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        device = os.ttyname(slave)
        info = SimpleNamespace(device=device, vid=vid, pid=pid, description=description)
        monkeypatch.setattr(serial.tools.list_ports, "comports", lambda: [info])
        monkeypatch.setattr(serial, "Serial", ObservedPort)
        args = [command, "--frontend", frontend, "--port", device]
        if chip:
            args.extend(["--chip", chip])
        if command == "provision":
            args.extend(["--ssid", "lab"])
            monkeypatch.setenv("ESPECTRE_WIFI_PASSWORD", "test")
            monkeypatch.setattr(
                device_control.ImprovSerialClient, "provision", lambda *a, **kw: SimpleNamespace(endpoint=None),
            )
        assert app.main(args) == 0
        assert closed == [hangup]
    finally:
        os.close(slave)
        os.close(master)


def test_serial_monitor_reset_uses_esptool_run_before_open(monkeypatch) -> None:
    events: list[object] = []

    class FakeSerialConnection:
        def __init__(self, port: str, *, baudrate: int, timeout: float) -> None:
            events.append(("open", port, baudrate, timeout))

        @property
        def in_waiting(self) -> int:
            return 0

        def read(self, _size: int) -> bytes:
            raise KeyboardInterrupt

        def close(self) -> None:
            events.append("close")

    fake_serial = SimpleNamespace(
        Serial=FakeSerialConnection,
        SerialException=OSError,
    )
    monkeypatch.setattr(serial_monitor, "serial", fake_serial)
    monkeypatch.setattr(
        serial_monitor,
        "resolve_serial_candidate",
        lambda *_args, **_kwargs: common.SerialCandidate("/dev/cu.test", None, "uart"),
    )
    monkeypatch.setattr(
        serial_monitor,
        "run_firmware",
        lambda **kwargs: events.append(("run", kwargs)),
    )

    serial_monitor.run_serial_monitor(
        argparse.Namespace(
            port="/dev/cu.test",
            chip="c6",
            frontend="native",
            baud=115200,
            raw=False,
            reset=True,
        )
    )

    assert events == [
        (
            "run",
            {
                "chip": "c6",
                "idf_target": "esp32c6",
                "port": "/dev/cu.test",
            },
        ),
        ("open", "/dev/cu.test", 115200, 1.0),
        "close",
    ]


def test_serial_monitor_does_not_retry_a_disconnect(monkeypatch) -> None:
    class DisconnectedSerial:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        @property
        def in_waiting(self) -> int:
            raise OSError("disconnected")

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        serial_monitor,
        "serial",
        SimpleNamespace(Serial=DisconnectedSerial, SerialException=OSError),
    )
    resolutions: list[object] = []
    monkeypatch.setattr(
        serial_monitor,
        "resolve_serial_candidate",
        lambda port, **_kwargs: resolutions.append(port) or common.SerialCandidate("/dev/cu.test", "s3", "usb_serial_jtag"),
    )

    with pytest.raises(SystemExit):
        serial_monitor.run_serial_monitor(
            argparse.Namespace(
                port="/dev/cu.test",
                chip="s3",
                frontend="native",
                baud=115200,
                raw=False,
                reset=False,
            )
        )

    assert resolutions == ["/dev/cu.test"]


def test_serial_monitor_requires_pyserial(monkeypatch, capsys) -> None:
    monkeypatch.setattr(serial_monitor, "serial", None)

    with pytest.raises(SystemExit) as exc_info:
        serial_monitor._require_pyserial()

    assert exc_info.value.code == 1
    assert "pyserial not found" in capsys.readouterr().out


def test_serial_output_supports_raw_and_text_modes(monkeypatch) -> None:
    text_writes = []
    raw_writes = []
    flushes = []
    fake_stdout = SimpleNamespace(
        buffer=SimpleNamespace(
            write=lambda data: raw_writes.append(data),
            flush=lambda: flushes.append("raw"),
        ),
        write=lambda data: text_writes.append(data),
        flush=lambda: flushes.append("text"),
    )
    monkeypatch.setattr(serial_monitor.sys, "stdout", fake_stdout)

    serial_monitor._write_serial_output(b"\xff", raw=True)
    serial_monitor._write_serial_output(b"hello\xff", raw=False)

    assert raw_writes == [b"\xff"]
    assert text_writes == ["hello�"]
    assert flushes == ["raw", "text"]


@pytest.mark.parametrize(
    ("chip", "console_mode", "message"),
    [
        ("s3", "usb_cdc", "Automatic reset is unavailable"),
        (None, "uart", "--chip is required with --reset"),
    ],
)
def test_serial_monitor_rejects_unsupported_reset(
    monkeypatch, capsys, chip, console_mode, message
) -> None:
    monkeypatch.setattr(serial_monitor, "serial", SimpleNamespace())
    monkeypatch.setattr(
        serial_monitor,
        "resolve_serial_candidate",
        lambda *_args, **_kwargs: common.SerialCandidate("/dev/cu.test", chip, console_mode),
    )

    with pytest.raises(SystemExit) as exc_info:
        serial_monitor.run_serial_monitor(
            argparse.Namespace(
                port="/dev/cu.test",
                chip=chip,
                frontend="native",
                baud=115200,
                raw=False,
                reset=True,
            )
        )

    assert exc_info.value.code == 1
    assert message in capsys.readouterr().out


def test_serial_monitor_streams_nonempty_data_and_skips_empty_reads(monkeypatch) -> None:
    writes = []

    class FakeSerialConnection:
        def __init__(self, *_args, **_kwargs):
            self.reads = iter((b"hello", b""))

        @property
        def in_waiting(self):
            return 0

        def read(self, _size):
            try:
                return next(self.reads)
            except StopIteration as exc:
                raise KeyboardInterrupt from exc

        def close(self):
            pass

    monkeypatch.setattr(
        serial_monitor,
        "serial",
        SimpleNamespace(Serial=FakeSerialConnection, SerialException=OSError),
    )
    monkeypatch.setattr(
        serial_monitor,
        "resolve_serial_candidate",
        lambda *_args, **_kwargs: common.SerialCandidate("/dev/cu.test", "c6", "usb_serial_jtag"),
    )
    monkeypatch.setattr(
        serial_monitor,
        "_write_serial_output",
        lambda data, *, raw: writes.append((data, raw)),
    )

    serial_monitor.run_serial_monitor(
        argparse.Namespace(
            port="/dev/cu.test",
            chip="c6",
            frontend="native",
            baud=115200,
            raw=True,
            reset=False,
        )
    )

    assert writes == [(b"hello", True)]


def test_build_parser_accepts_top_level_monitor() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["monitor", "--port", "/dev/cu.test", "--baud", "74880", "--raw"])

    assert args.namespace == "monitor"
    assert args.port == "/dev/cu.test"
    assert args.baud == 74880
    assert args.raw is True
    assert args.reset is False

    reset_args = parser.parse_args(["monitor", "--port", "/dev/cu.test", "--reset"])
    assert reset_args.reset is True


def test_build_parser_accepts_doctor() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["doctor"])

    assert args.namespace == "doctor"


def test_idf_build_parser_accepts_clean_flag() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["native", "build", "--chip", "c6", "--clean"])

    assert args.namespace == "native"
    assert args.idf_command == "build"
    assert args.chip == "c6"
    assert args.clean is True


@pytest.mark.parametrize(
    "arguments",
    [
        ["native", "build", "--chip", "s3", "--json"],
        ["matter", "build", "--chip", "s3", "--json"],
        ["esphome", "build", "--chip", "s3", "--json"],
        ["micro", "build", "--chip", "s3", "--json"],
    ],
)
def test_build_parsers_accept_json(arguments) -> None:
    args = app.build_parser().parse_args(arguments)

    assert args.json is True


def test_discovery_parsers_accept_chip_filters() -> None:
    parser = app.build_parser()

    devices = parser.parse_args(["devices", "--frontend", "matter", "--chip", "s3"])
    direct = parser.parse_args(["direct", "get", "health", "--frontend", "matter", "--chip", "s3"])

    assert devices.chip == "s3"
    assert direct.chip == "s3"


def test_idf_flash_parser_accepts_chip() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["native", "flash", "--chip", "c5"])

    assert args.namespace == "native"
    assert args.idf_command == "flash"
    assert args.chip == "c5"
    assert args.port is None


@pytest.mark.parametrize("frontend", ["native", "matter"])
def test_idf_flash_parser_accepts_full_erase(frontend: str) -> None:
    parser = app.build_parser()

    args = parser.parse_args([frontend, "flash", "--chip", "s3", "--erase"])

    assert args.erase is True


def test_esphome_flash_parser_accepts_full_erase() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["esphome", "flash", "--chip", "c3", "--erase"])

    assert args.erase is True


def test_provision_parser_accepts_optional_chip_and_json() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["provision", "--chip", "s3", "--ssid", "lab", "--json"])

    assert args.chip == "s3"
    assert args.port is None
    assert args.json is True


def test_micro_device_parsers_accept_optional_chip() -> None:
    parser = app.build_parser()

    deploy_args = parser.parse_args(["micro", "deploy", "--chip", "c6"])
    run_args = parser.parse_args(["micro", "run", "--chip", "c3"])
    verify_args = parser.parse_args(["micro", "verify", "--chip", "s3"])

    assert deploy_args.chip == "c6"
    assert run_args.chip == "c3"
    assert verify_args.chip == "s3"


@pytest.mark.parametrize("command", ["build", "flash", "deploy", "run", "verify"])
def test_micro_parsers_accept_s2(command: str) -> None:
    args = app.build_parser().parse_args(["micro", command, "--chip", "s2"])

    assert args.chip == "s2"


def test_generic_parsers_continue_to_accept_s2() -> None:
    parser = app.build_parser()

    devices = parser.parse_args(["devices", "--chip", "s2"])
    monitor = parser.parse_args(["monitor", "--chip", "s2"])

    assert devices.chip == "s2"
    assert monitor.chip == "s2"


def test_matter_qr_parser_requires_chip() -> None:
    parser = app.build_parser()

    args = parser.parse_args(
        ["matter", "qr", "--chip", "c6", "--no-reset", "--timeout", "45"]
    )

    assert args.chip == "c6"
    assert args.port is None
    assert args.no_reset is True
    assert args.timeout == 45.0

    with pytest.raises(SystemExit):
        parser.parse_args(["matter", "qr", "--no-reset"])


@pytest.mark.parametrize("frontend", ["native", "matter", "micro"])
def test_serial_flash_parsers_require_chip(frontend: str) -> None:
    with pytest.raises(SystemExit):
        app.build_parser().parse_args([frontend, "flash"])


def test_esphome_serial_flash_requires_chip(monkeypatch, tmp_path: Path) -> None:
    config = tmp_path / "firmware.yaml"
    config.write_text("esphome:\n", encoding="utf-8")
    monkeypatch.setattr(esphome, "resolve_esphome_config", lambda *_args: config)
    monkeypatch.setattr(
        esphome,
        "resolve_serial_port",
        lambda *_args, **_kwargs: pytest.fail("port resolution requires a chip"),
    )

    with pytest.raises(SystemExit):
        esphome.run_esphome_command(
            argparse.Namespace(
                chip=None,
                config=str(config),
                esphome_command="flash",
                device="/dev/cu.test",
            )
        )


def test_micro_flash_rejects_custom_firmware_option() -> None:
    with pytest.raises(SystemExit):
        app.build_parser().parse_args(
            ["micro", "flash", "--chip", "s3", "--firmware", "custom.bin"]
        )


def test_idf_build_parser_accepts_backend_and_pull_policy(monkeypatch) -> None:
    monkeypatch.delenv("NATIVE_OTA_CHANNEL", raising=False)
    parser = app.build_parser()

    args = parser.parse_args(
        ["native", "build", "--chip", "c3", "--backend", "docker", "--pull", "missing"]
    )

    assert args.backend == "docker"
    assert args.pull == "missing"
    assert args.ota_channel == "release"


def test_micro_build_and_flash_accept_shared_backend_policy() -> None:
    parser = app.build_parser()

    build_args = parser.parse_args(
        ["micro", "build", "--chip", "c3", "--backend", "docker", "--pull", "missing"]
    )
    flash_args = parser.parse_args(
        ["micro", "flash", "--chip", "c3", "--backend", "local"]
    )

    assert build_args.backend == "docker"
    assert build_args.pull == "missing"
    assert flash_args.backend == "local"
    assert flash_args.pull == "ask"


def test_native_build_parser_accepts_ota_channel() -> None:
    parser = app.build_parser()

    args = parser.parse_args(
        ["native", "build", "--chip", "c3", "--ota-channel", "develop"]
    )

    assert args.ota_channel == "develop"


def test_native_ota_requires_explicit_target_and_one_source() -> None:
    parser = app.build_parser()
    for argv in (["native", "ota", "--firmware", "app.bin"], ["native", "ota", "--target", "sensor.local"],
                 ["native", "ota", "--firmware", "app.bin", "--target", "sensor.local", "--y"],
                 ["native", "ota", "--target", "sensor.local", "--firmware", "app.bin", "--channel", "release"],
                 ["native", "ota", "--target", "sensor.local", "--channel", "latest"],
                 ["matter", "ota", "--firmware", "app.bin", "--target", "sensor.local"]):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(argv)
        assert error.value.code == 2


@pytest.fixture
def native_upload(monkeypatch, tmp_path):
    device = {"device_id": "1234567890abcdef", "chip": "esp32c5", "frontend": "native", "firmware": "3.2.3"}
    ota = {"local_upload": True, "busy": False}
    sensing = {"mode": "sensing"}
    rebooted = {**device, "firmware": "3.3.0"}
    client = MagicMock(origin="https://test.espectre.dev")
    client.__enter__.return_value = client
    client.request.side_effect = [device, ota, sensing, OSError(), device, rebooted]
    direct = MagicMock(return_value=client)
    connection = MagicMock()
    connection.getresponse.return_value.__enter__.return_value.status = 202
    connection.getresponse.return_value.__enter__.return_value.read.return_value = b""
    http = MagicMock(return_value=connection)
    resolver = MagicMock(return_value="192.0.2.1")
    monkeypatch.setattr(native_ota, "DirectClient", direct)
    monkeypatch.setattr(native_ota.socket, "gethostbyname", resolver)
    monkeypatch.setattr(native_ota.http.client, "HTTPConnection", http)
    monkeypatch.setattr(native_ota.time, "sleep", lambda seconds: None)
    image = tmp_path / "app-ota.bin"
    argv = ["native", "ota", "--target", "sensor.local:62587", "--firmware", str(image), "--yes"]
    return SimpleNamespace(device=device, ota=ota, sensing=sensing, rebooted=rebooted, client=client,
                           http=http, connection=connection, direct=direct, resolver=resolver, image=image, argv=argv)


def _native_application(chip_id=23):
    image = bytearray(4096)
    image[0:2] = bytes([0xE9, 1])
    image[12:14] = chip_id.to_bytes(2, "little")
    image[28:32] = (256).to_bytes(4, "little")
    image[32:36] = (0xABCD5432).to_bytes(4, "little")
    image[48:53] = b"3.3.0"
    image[80:95] = b"espectre-native"
    return image


@pytest.mark.parametrize(("chip", "chip_id"), [("esp32c5", 23), ("esp32", 0)])
def test_native_ota_verifies_signature_and_uploads_exact_snapshot(monkeypatch, native_upload, chip, chip_id):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    run = native_upload
    run.device["chip"] = run.rebooted["chip"] = chip
    signing = native_ota._signing_tools()
    registry = run.image.with_name("public.json")
    monkeypatch.setattr(signing, "PUBLIC_KEYS", registry)
    monkeypatch.setattr(native_ota, "_signing_tools", lambda: signing)
    legacy = chip == "esp32"
    key = ec.generate_private_key(ec.SECP256R1()) if legacy else rsa.generate_private_key(65537, 3072)
    private = run.image.with_name("test.pem")
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    registry.write_text(json.dumps({"schema_version": 1, "keys": [signing.key_record(key)]}))
    run.image.write_bytes(_native_application(chip_id))
    subprocess.run([sys.executable, "-m", "espsecure", "sign-data", str(run.image), "--version",
                    "1" if legacy else "2", "--keyfile", str(private)], check=True, capture_output=True)
    signed = run.image.read_bytes()

    def confirm(_prompt):
        run.image.write_bytes(b"replaced")
        return "yes"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", confirm)
    assert app.main(run.argv[:-1]) == 0
    run.http.assert_called_once_with("192.0.2.1", 62587, timeout=90)
    run.connection.request.assert_called_once_with(
        "PUT", "/espectre/v1/ota/image", body=signed, headers={
            "Content-Type": "application/octet-stream", "Content-Length": str(len(signed)),
            "Origin": run.client.origin, "X-ESPectre-Device-ID": run.device["device_id"],
            "X-ESPectre-SHA256": hashlib.sha256(signed).hexdigest(),
        })
    assert all(c.args[0] == "http://192.0.2.1:62587/espectre/v1" for c in run.direct.call_args_list)
    assert run.client.request.call_args_list == [call("get", "device"), call("get", "ota"), call("get", "sensing"),
                                                 *([call("get", "device")] * 3)]
    run.connection.close.assert_called_once()
    run.resolver.assert_called_once_with("sensor.local")

    run.image.write_bytes(signed)
    enrolled = registry.read_text()
    registry.write_text(json.dumps({"schema_version": 1, "keys": []}))
    run.client.request.side_effect = [run.device, run.ota, run.sensing]
    assert app.main(run.argv) == 1
    run.connection.request.assert_called_once()
    registry.write_text(enrolled)
    changed = bytearray(signed)
    changed[600] ^= 1
    run.image.write_bytes(changed)
    run.client.request.side_effect = [run.device, run.ota, run.sensing]
    assert app.main(run.argv) == 1
    run.connection.request.assert_called_once()


@pytest.mark.parametrize("target", ["", "http://user:secret@host", "host/other", "host?token=abc", "host:0"])
def test_native_ota_rejects_ambiguous_targets(native_upload, target):
    native_upload.argv[3] = target
    assert app.main(native_upload.argv) == 1
    native_upload.resolver.assert_not_called()
    native_upload.direct.assert_not_called()


@pytest.mark.parametrize(("resource", "change"), [
    ("device", {"frontend": "esphome"}), ("device", {"device_id": ""}),
    ("device", {"chip": "esp8266"}), ("ota", {"busy": True}),
    ("ota", {"local_upload": False}), ("sensing", {"mode": "csi_collection"}),
])
def test_native_ota_rejects_incompatible_or_busy_target(native_upload, resource, change, monkeypatch):
    getattr(native_upload, resource).update(change)
    native_upload.image.write_bytes(_native_application())
    verifier = MagicMock()
    monkeypatch.setattr(native_ota, "_signing_tools", verifier)
    assert app.main(native_upload.argv) == 1
    verifier.assert_not_called()
    native_upload.http.assert_not_called()


@pytest.mark.parametrize(("offset", "value"), [
    (0, b"\xff"), (12, b"\x0d"), (32, b"\0"), (48, b"v" * 32), (80, b"esphome\0"),
])
def test_native_ota_rejects_wrong_application_before_signature_check(native_upload, monkeypatch, offset, value):
    image = _native_application()
    image[offset:offset + len(value)] = value
    native_upload.image.write_bytes(image)
    verifier = MagicMock()
    monkeypatch.setattr(native_ota, "_signing_tools", verifier)
    assert app.main(native_upload.argv) == 1
    verifier.assert_not_called()
    native_upload.http.assert_not_called()


@pytest.mark.parametrize("interactive", [True, False])
def test_native_ota_needs_confirmation(native_upload, monkeypatch, interactive):
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", "3.3.0"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: interactive)
    monkeypatch.setattr("builtins.input", lambda prompt: "" if interactive else pytest.fail("unexpected prompt"))
    assert app.main(native_upload.argv[:-1]) == 1
    native_upload.http.assert_not_called()


@pytest.mark.parametrize(("current", "target", "action"), [
    ("unknown", "3.2.3", "update"),
    ("3.2.4-dev.999+g123", "3.2.4-preview.1+g012", "switch_channel"),
    ("3.2.4-preview.2", "3.2.4-dev.999", "switch_channel"),
    ("3.2.4-preview.2", "3.2.3-dev.999", "downgrade"),
    ("3.2.4-preview.2", "3.2.4-dev.0", "downgrade"),
    ("3.2.4-preview.2", "3.2.4-dev.1-9-g012", "downgrade"),
    ("3.2.4-preview.2", "3.2.4-preview.10", "update"),
    ("3.2.4-preview.10", "3.2.4-preview.9", "downgrade"),
    ("3.2.4", "3.2.4-rc1", "downgrade"),
    ("3.2.4-rc1", "3.2.4-preview.10", "downgrade"),
    ("3.2.4-rc1", "3.2.4", "update"),
    ("3.2.4-dev.1+gabc", "3.2.4-dev.1+gdef", "reinstall"),
    ("3.2.4-20-g123-dirty", "3.2.4-19-g234", "downgrade"),
    ("3.2.4-19-g234", "3.2.4-20-g123", "update"),
])
def test_native_ota_install_action(current, target, action):
    assert native_ota._install_action(current, target) == action


def test_native_ota_legacy_snapshots_keep_strict_version_ordering():
    assert native_ota._install_action("3.2.4-dev.3", "3.2.4-preview.1", legacy=True) == "update"
    with pytest.raises(ValueError):
        native_ota._install_action("3.2.4-preview.1", "3.2.4-dev.3", legacy=True)


@pytest.mark.parametrize("target", [
    "3.2.4-1-gdef", "3.2.4-1-gnone", "3.2.4-", "3.2.4+bad..metadata", "3.2.4+",
    "18446744073709551616.0.0", "3.2.4+" + "a" * 26, "3.2.4\n", "latest",
])
def test_native_ota_rejects_unordered_or_invalid_targets(target):
    with pytest.raises(ValueError):
        native_ota._install_action("3.2.4-1-gabc", target)


@pytest.mark.parametrize(("current", "target", "header"), [
    ("3.2.4-preview.2", "3.2.4-dev.3+gabc", None),
    ("3.2.4-dev.123", "3.2.4-preview.1", None),
    ("3.2.4-preview.1+gabc", "3.2.4-preview.1+gdef", "reinstall"),
    ("3.2.4", "3.2.3", "downgrade"),
    ("3.2.4", "3.2.4-dev.1", "downgrade"),
])
def test_native_ota_local_action_header(native_upload, monkeypatch, current, target, header):
    run = native_upload
    run.device["firmware"], run.rebooted["firmware"] = current, target
    run.ota["install_action"] = ""
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", target))
    if header == "downgrade":
        run.argv += ["--confirm-downgrade", target]
    assert app.main(run.argv) == 0
    run.connection.request.assert_called_once()
    headers = run.connection.request.call_args.kwargs["headers"]
    assert headers.get("X-ESPectre-Install-Action") == header


@pytest.mark.parametrize(("args", "typed", "success"), [
    (["--yes"], None, False),
    (["--yes", "--confirm-downgrade", "3.2.0"], None, False),
    (["--confirm-downgrade", "3.2.1"], None, False),
    ([], "yes", False),
    ([], "3.2.1", True),
])
def test_native_ota_downgrade_requires_exact_consent(native_upload, monkeypatch, args, typed, success):
    run = native_upload
    run.ota["install_action"] = ""
    run.rebooted["firmware"] = "3.2.1"
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", "3.2.1"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: typed is not None)
    prompt = MagicMock(return_value=typed)
    monkeypatch.setattr("builtins.input", prompt)
    assert app.main(run.argv[:-1] + args) == (0 if success else 1)
    assert run.connection.request.call_count == int(success)
    if typed is not None:
        assert "3.2.1" in prompt.call_args.args[0]
    else:
        prompt.assert_not_called()


@pytest.mark.parametrize("final_state", ["idle", "checking", "up_to_date", "error"])
def test_native_ota_local_reinstall_waits_for_reboot(native_upload, monkeypatch, final_state):
    run = native_upload
    run.ota.update(install_action="", boot_id=123)
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", run.device["firmware"]))
    run.client.request.side_effect = [
        run.device, run.ota, run.sensing, run.device, {"state": "idle", "busy": False, "boot_id": 123},
        OSError(), run.device, {"state": final_state, "boot_id": 456, "check_id": 1},
    ]
    assert app.main(run.argv) == 0
    run.connection.request.assert_called_once()
    assert run.connection.request.call_args.kwargs["headers"]["X-ESPectre-Install-Action"] == "reinstall"
    assert run.client.request.call_count == 8


@pytest.mark.parametrize("failure", ["timeout", "wrong_id", "wrong_version", "same_version", "redirect", "reject"])
def test_native_ota_verifies_reboot_and_never_retries_upload(native_upload, monkeypatch, failure):
    run = native_upload
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", "3.3.0"))
    if failure == "same_version":
        run.device["firmware"] = run.rebooted["firmware"]
    elif failure == "timeout":
        run.connection.getresponse.side_effect = TimeoutError()
    elif failure == "wrong_id":
        run.rebooted["device_id"] = "0000000000000001"
    elif failure == "wrong_version":
        clock = iter([0.0, 0.1, 0.2, 91.0])
        monkeypatch.setattr(native_ota.time, "monotonic", lambda: next(clock))
        run.client.request.side_effect = [run.device, run.ota, run.sensing, run.device]
    else:
        run.connection.getresponse.return_value.__enter__.return_value.status = 307 if failure == "redirect" else 403
    assert app.main(run.argv) == 1
    assert run.connection.request.call_count == (0 if failure == "same_version" else 1)


@pytest.mark.parametrize("detail", [b"OTA version is not newer", b"\x1b[31munsafe", None])
def test_native_ota_reports_rejection_without_resending(native_upload, monkeypatch, capsys, detail):
    run = native_upload
    monkeypatch.setattr(native_ota, "_verified_image", lambda path, chip: (b"signed", "3.3.0"))
    response = run.connection.getresponse.return_value.__enter__.return_value
    response.status = 400
    if detail is None:
        response.read.side_effect = ConnectionResetError()
    else:
        response.read.return_value = detail
    assert app.main(run.argv) == 1
    error = capsys.readouterr().err
    assert "HTTP 400" in error and "unsafe" not in error
    if detail == b"OTA version is not newer":
        assert detail.decode() in error
    assert run.connection.request.call_count == 1


@pytest.fixture
def native_catalog(native_upload):
    run = native_upload
    run.argv = run.argv[:4] + ["--channel", "release", "--yes"]
    run.ota = {"busy": False, "local_upload": False, "check_id": 41, "install_action": "", "state": "idle"}
    run.result = {
        "state": "update_available", "busy": False, "check_id": 42, "channel": "release",
        "current_version": run.device["firmware"], "target_version": run.rebooted["firmware"],
        "install_action": "update", "update_available": True,
    }
    return run


@pytest.mark.parametrize(("channel", "current", "target", "action"), [
    ("release", "3.2.3", "3.2.4", "update"),
    ("develop", "3.2.4-preview.12", "3.2.4-dev.3+gabc", "switch_channel"),
    ("preview", "3.2.4-dev.12", "3.2.4-preview.3+gabc", "switch_channel"),
    ("preview", "3.2.4", "3.2.4-preview.3+gabc", "downgrade"),
    ("release", "3.2.4", "3.2.4", "reinstall"),
])
def test_native_ota_catalog_binds_fresh_result_to_install(native_catalog, channel, current, target, action):
    run = native_catalog
    run.argv[5] = channel
    run.device["firmware"], run.rebooted["firmware"] = current, target
    if action == "downgrade":
        run.argv += ["--confirm-downgrade", target]
    available = action in {"update", "switch_channel"}
    run.result.update(channel=channel, current_version=current, target_version=target, install_action=action,
                      update_available=available, state="update_available" if available else "up_to_date")
    # A previous identical result, even with a newer GET timestamp, is stale.
    initial = {**run.result, "check_id": 41, "timestamp_ms": 10}
    run.client.request.side_effect = [
        run.device, initial, run.sensing, {"accepted": True}, {**initial, "timestamp_ms": 15}, run.result,
        run.device, {"accepted": True}, run.device, {"state": "downloading", "check_id": 43},
        OSError(), run.rebooted, {"state": "idle", "busy": False, "check_id": 0},
    ]
    assert app.main(run.argv) == 0
    requests = run.client.request.call_args_list
    assert requests[3] == call("post", "ota/checks", {"channel": channel})
    assert [entry.args[:2] for entry in requests[4:7]] == [("get", "ota"), ("get", "ota"), ("get", "device")]
    assert requests[7] == call("post", "ota/updates", {
        "channel": channel, "expected_version": target, "install_action": action,
    })
    assert len(requests) == (13 if action == "reinstall" else 12)
    run.http.assert_not_called()


@pytest.mark.parametrize("legacy", [True, False])
def test_native_ota_catalog_times_out_on_stale_result(native_catalog, monkeypatch, legacy):
    run = native_catalog
    if legacy:
        del run.result["check_id"], run.result["install_action"]
    run.client.request.side_effect = [
        run.device, run.result, run.sensing, {"accepted": True}, {**run.result, "timestamp_ms": 12345},
    ]
    clock = iter([0.0, 0.1, native_ota.CHECK_TIMEOUT + 1])
    monkeypatch.setattr(native_ota.time, "monotonic", lambda: next(clock))
    assert app.main(run.argv) == 1
    assert run.client.request.call_count == 5


def test_native_ota_catalog_legacy_requires_fresh_check_and_uses_only_channel(native_catalog):
    run = native_catalog
    del run.result["check_id"], run.result["install_action"]
    run.client.request.side_effect = [
        run.device, run.result, run.sensing, {"accepted": True}, run.result,
        {"state": "checking", "busy": True, "channel": "release"}, run.result, run.device,
        {"accepted": True}, run.rebooted,
    ]
    assert app.main(run.argv) == 0
    assert run.client.request.call_args_list[8] == call("post", "ota/updates", {"channel": "release"})


@pytest.mark.parametrize("changes", [
    {"channel": "preview"}, {"current_version": "3.2.0"}, {"target_version": None},
    {"target_version": "3.2.1"}, {"install_action": ""}, {"install_action": "force"},
    {"state": "error"}, {"state": "up_to_date"}, {"update_available": False},
    {"state": "up_to_date", "update_available": False, "install_action": "downgrade", "target_version": "3.2.1"},
])
def test_native_ota_catalog_rejects_bad_or_unconfirmed_result(native_catalog, changes):
    run = native_catalog
    run.client.request.side_effect = [
        run.device, run.ota, run.sensing, {"accepted": True}, {**run.result, **changes},
    ]
    assert app.main(run.argv) == 1
    assert run.client.request.call_count == 5


@pytest.mark.parametrize("changes", [{"device_id": "0000000000000000"}, {"chip": "esp32"}, {"firmware": "3.2.2"}])
def test_native_ota_catalog_rechecks_identity_before_start(native_catalog, changes):
    run = native_catalog
    run.client.request.side_effect = [
        run.device, run.ota, run.sensing, {"accepted": True}, run.result, {**run.device, **changes},
    ]
    assert app.main(run.argv) == 1
    assert run.client.request.call_count == 6


def test_native_ota_catalog_error_after_start_never_replays_install(native_catalog):
    run = native_catalog
    run.client.request.side_effect = [
        run.device, run.ota, run.sensing, {"accepted": True}, run.result, run.device,
        {"accepted": True}, run.device, {"state": "error"},
    ]
    assert app.main(run.argv) == 1
    assert [entry.args[1] for entry in run.client.request.call_args_list].count("ota/updates") == 1


def test_run_native_build_passes_ota_channel_to_cmake(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    calls: list[tuple[list[str], Path]] = []
    env = idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command(
        "native",
        argparse.Namespace(
            chip="c3",
            idf_command="build",
            port=None,
            clean=False,
            ota_channel="develop",
        ),
    )

    assert calls == [
        (
            [
                "idf.py",
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "-DNATIVE_OTA_CHANNEL=develop",
                "build",
            ],
            app_dir,
        ),
    ]


def test_idf_build_parser_defaults_to_automatic_backend() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["matter", "build", "--chip", "c6"])

    assert args.backend == "auto"
    assert args.pull == "ask"


def test_idf_build_parser_accepts_clean_all_flag() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["native", "build", "--chip", "c6", "--clean-all"])

    assert args.namespace == "native"
    assert args.idf_command == "build"
    assert args.chip == "c6"
    assert args.clean_all is True


def test_esphome_build_parser_accepts_clean_flag() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["esphome", "build", "--chip", "c6", "--clean"])

    assert args.namespace == "esphome"
    assert args.esphome_command == "build"
    assert args.chip == "c6"
    assert args.clean is True


def test_esphome_build_parser_accepts_clean_all_flag() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["esphome", "build", "--chip", "c6", "--clean-all"])

    assert args.namespace == "esphome"
    assert args.esphome_command == "build"
    assert args.chip == "c6"
    assert args.clean_all is True


def test_esphome_monitor_parser_accepts_device() -> None:
    parser = app.build_parser()

    args = parser.parse_args(["esphome", "monitor", "--chip", "c6", "--device", "/dev/cu.test"])

    assert args.namespace == "esphome"
    assert args.esphome_command == "monitor"
    assert args.chip == "c6"
    assert args.device == "/dev/cu.test"


def test_esphome_flash_parser_accepts_prebuilt_firmware() -> None:
    parser = app.build_parser()

    args = parser.parse_args(
        ["esphome", "flash", "--chip", "c6", "--device", "espectre.local", "--firmware", "firmware.ota.bin"]
    )

    assert args.namespace == "esphome"
    assert args.esphome_command == "flash"
    assert args.firmware == "firmware.ota.bin"


def test_run_idf_command_handles_resolution_and_subprocess_errors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (_ for _ in ()).throw(ValueError("bad target")))

    with pytest.raises(SystemExit):
        idf.run_idf_command("native", argparse.Namespace(chip="bad", idf_command="build", port=None, clean=False))

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(
        idf,
        "resolve_idf_environment",
        lambda *_: idf.ResolvedIdfEnvironment(mode="path", source="PATH", idf_path_entry="/usr/bin/idf.py"),
    )

    def _raise_not_found(_cmd, cwd, check, **_kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(idf.subprocess, "run", _raise_not_found)
    with pytest.raises(SystemExit):
        idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    def _raise_called(_cmd, cwd, check, **_kwargs):
        raise subprocess.CalledProcessError(9, ["idf.py"])

    monkeypatch.setattr(idf.subprocess, "run", _raise_called)
    with pytest.raises(SystemExit) as exc:
        idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert exc.value.code == 9


def test_resolve_idf_environment_prefers_standard_export(monkeypatch, tmp_path: Path) -> None:
    export_script = tmp_path / "esp" / "esp-idf" / "export.sh"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.delenv("IDF_PATH", raising=False)
    monkeypatch.setattr(idf.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(idf.shutil, "which", lambda _binary: None)

    env = idf.resolve_idf_environment()

    assert env.mode == "export"
    assert env.source == "standard ESP-IDF install"
    assert env.export_script == export_script
    assert env.export_kind == "sh"


def test_resolve_idf_environment_reuses_esphome_native_toolchain(monkeypatch, tmp_path: Path) -> None:
    tools_path = tmp_path / "idf"
    framework_path = tools_path / "frameworks" / idf_container.IDF_VERSION
    python_env_path = tools_path / "penvs" / idf_container.IDF_VERSION
    idf_py = framework_path / "tools" / "idf.py"
    python_executable = python_env_path / "bin" / "python"
    idf_py.parent.mkdir(parents=True)
    python_executable.parent.mkdir(parents=True)
    idf_py.write_text("", encoding="utf-8")
    python_executable.write_text("", encoding="utf-8")
    (python_env_path / idf.ESPHOME_IDF_STAMP_FILE).write_text("{}", encoding="utf-8")
    process_env = {"IDF_PATH": str(framework_path)}

    monkeypatch.delenv("IDF_PATH", raising=False)
    monkeypatch.setattr(idf.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(idf.shutil, "which", lambda _binary: None)
    monkeypatch.setattr(idf, "get_esphome_idf_tools_path", lambda: tools_path)
    monkeypatch.setattr(
        idf,
        "build_esphome_idf_process_environment",
        lambda framework, python_env: process_env,
    )

    env = idf.resolve_idf_environment()

    assert env.mode == "esphome"
    assert env.install_dir == framework_path
    assert env.idf_path_entry == str(idf_py)
    assert env.python_executable == python_executable
    assert env.process_env == process_env


def test_resolve_idf_environment_repairs_incomplete_esphome_python_env(
    monkeypatch, tmp_path: Path
) -> None:
    tools_path = tmp_path / "idf"
    framework_path = tools_path / "frameworks" / idf_container.IDF_VERSION
    python_env_path = tools_path / "penvs" / idf_container.IDF_VERSION
    idf_py = framework_path / "tools" / "idf.py"
    python_executable = python_env_path / "bin" / "python"
    idf_py.parent.mkdir(parents=True)
    idf_py.write_text("", encoding="utf-8")
    repaired: list[bool] = []
    process_env = {"IDF_PATH": str(framework_path)}

    def repair_install(version) -> tuple[Path, Path]:
        assert version == idf.IDF_VERSION
        repaired.append(True)
        python_executable.parent.mkdir(parents=True)
        python_executable.write_text("", encoding="utf-8")
        return framework_path, python_env_path

    monkeypatch.delenv("IDF_PATH", raising=False)
    monkeypatch.setattr(idf.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(idf.shutil, "which", lambda _binary: None)
    monkeypatch.setattr(idf, "get_esphome_idf_tools_path", lambda: tools_path)
    monkeypatch.setattr(idf, "repair_esphome_managed_idf_install", repair_install)
    monkeypatch.setattr(
        idf,
        "build_esphome_idf_process_environment",
        lambda framework, python_env: process_env,
    )

    env = idf.resolve_idf_environment()

    assert repaired == [True]
    assert env.mode == "esphome"
    assert env.python_executable == python_executable
    assert env.process_env == process_env


def test_run_idf_command_build_uses_esphome_managed_environment(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "sdkconfig").write_text('CONFIG_IDF_TARGET="esp32c3"\n', encoding="utf-8")
    framework_path = tmp_path / "idf" / "frameworks" / idf_container.IDF_VERSION
    python_executable = tmp_path / "idf" / "penvs" / idf_container.IDF_VERSION / "bin" / "python"
    idf_py = framework_path / "tools" / "idf.py"
    process_env = {"IDF_PATH": str(framework_path)}
    calls: list[tuple[list[str], Path, dict[str, str]]] = []
    env = idf.ResolvedIdfEnvironment(
        mode="esphome",
        source="ESPHome-managed native toolchain",
        install_dir=framework_path,
        idf_path_entry=str(idf_py),
        python_executable=python_executable,
        process_env=process_env,
    )

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(idf, "resolve_idf_environment", lambda *_: env)
    monkeypatch.setattr(idf, "ccache_binary", lambda path=None: None)
    monkeypatch.setattr(
        idf.subprocess,
        "run",
        lambda cmd, cwd, check, env: calls.append((cmd, Path(cwd), env)),
    )

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                str(python_executable),
                str(idf_py),
                "-B",
                "build-esp32c3",
                "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults",
                "-DIDF_TARGET=esp32c3",
                "-DESPECTRE_SDK_ROOT=",
                "-DSDKCONFIG=build-esp32c3/sdkconfig",
                "build",
            ],
            app_dir,
            process_env,
        )
    ]


def test_prepare_idf_subprocess_command_uses_standard_export(monkeypatch, tmp_path: Path) -> None:
    export_script = tmp_path / "esp" / "esp-idf" / "export.sh"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(
        idf.shutil,
        "which",
        lambda binary: {"bash": "/bin/bash", "zsh": None}.get(binary),
    )

    env = idf.ResolvedIdfEnvironment(
        mode="export",
        source="standard ESP-IDF install",
        install_dir=export_script.parent,
        export_script=export_script,
        export_kind="sh",
    )
    command, used_export = idf.prepare_idf_subprocess_command(["idf.py", "build"], env)

    assert command == ["/bin/bash", "-lc", f". {shlex.quote(str(export_script))} >/dev/null && idf.py build"]
    assert used_export == export_script


def test_prepare_idf_subprocess_command_sequence_combines_exported_build_steps(
    monkeypatch, tmp_path: Path
) -> None:
    export_script = tmp_path / "esp" / "esp-idf" / "export.sh"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(
        idf.shutil,
        "which",
        lambda binary: {"bash": "/bin/bash", "zsh": None}.get(binary),
    )

    env = idf.ResolvedIdfEnvironment(
        mode="export",
        source="standard ESP-IDF install",
        install_dir=export_script.parent,
        export_script=export_script,
        export_kind="sh",
    )
    command, used_export = idf.prepare_idf_subprocess_command_sequence(
        [
            ["idf.py", "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi", "reconfigure"],
            ["idf.py", "-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi", "build"],
        ],
        env,
    )

    assert command == [
        "/bin/bash",
        "-lc",
        (
            f". {shlex.quote(str(export_script))} >/dev/null"
            " && idf.py '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi' reconfigure"
            " && idf.py '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi' build"
        ),
    ]
    assert used_export == export_script


def test_run_idf_command_build_uses_single_exported_subprocess(monkeypatch, tmp_path: Path, idf_publication_stub) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "sdkconfig.wifi").write_text("", encoding="utf-8")
    calls: list[tuple[list[str], Path]] = []
    export_script = tmp_path / "esp" / "esp-idf" / "export.sh"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(idf, "resolve_idf_target", lambda *_args: (app_dir, "esp32c3"))
    monkeypatch.setattr(
        idf.shutil,
        "which",
        lambda binary: {"bash": "/bin/bash", "zsh": None}.get(binary),
    )
    monkeypatch.setattr(
        idf,
        "resolve_idf_environment",
        lambda *_: idf.ResolvedIdfEnvironment(
            mode="export",
            source="standard ESP-IDF install",
            install_dir=export_script.parent,
            export_script=export_script,
            export_kind="sh",
        ),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, cwd, check, **_kwargs: calls.append((cmd, Path(cwd))))

    idf.run_idf_command("native", argparse.Namespace(chip="c3", idf_command="build", port=None, clean=False))

    assert calls == [
        (
            [
                "/bin/bash",
                "-lc",
                (
                    f". {shlex.quote(str(export_script))} >/dev/null"
                    " && idf.py -B build-esp32c3 '-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.wifi'"
                    " -DIDF_TARGET=esp32c3 -DESPECTRE_SDK_ROOT= -DSDKCONFIG=build-esp32c3/sdkconfig build"
                ),
            ],
            app_dir,
        )
    ]


def test_resolve_idf_environment_supports_windows_export_bat(monkeypatch, tmp_path: Path) -> None:
    export_script = tmp_path / "esp" / "esp-idf" / "export.bat"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("@echo off\r\n", encoding="utf-8")

    monkeypatch.setattr(idf, "is_windows_host", lambda: True)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("IDF_PATH", raising=False)
    monkeypatch.setattr(idf.shutil, "which", lambda _binary: None)

    env = idf.resolve_idf_environment()

    assert env.mode == "export"
    assert env.source == "standard ESP-IDF install"
    assert env.export_script == export_script
    assert env.export_kind == "bat"


def test_run_idf_doctor_uses_export_fallback_on_windows(monkeypatch, tmp_path: Path) -> None:
    export_script = tmp_path / "esp" / "esp-idf" / "export.bat"
    export_script.parent.mkdir(parents=True)
    export_script.write_text("@echo off\r\n", encoding="utf-8")
    calls: list[list[str]] = []

    monkeypatch.setattr(idf, "is_windows_host", lambda: True)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("IDF_PATH", raising=False)
    monkeypatch.setattr(
        idf.shutil,
        "which",
        lambda binary: {"idf.py": None, "cmd": "cmd.exe"}.get(binary),
    )
    monkeypatch.setattr(idf.subprocess, "run", lambda cmd, check, **_kwargs: calls.append(cmd))

    assert idf.run_idf_doctor(argparse.Namespace()) == 0
    assert calls == [["cmd.exe", "/d", "/c", f'call "{export_script}" >NUL && idf.py --version']]


class _FakeMQTTClient:
    def __init__(self):
        self.username = None
        self.password = None
        self.subscriptions: list[str] = []
        self.unsubscriptions: list[str] = []
        self.published: list[tuple[str, str]] = []
        self.connected: list[tuple[str, int, int]] = []
        self.loop_started = 0
        self.loop_stopped = 0
        self.disconnected = 0
        self.raise_publish = False
        self.raise_connect: Exception | None = None
        self.on_connect = None
        self.on_message = None
        self.auto_ack = True

    def username_pw_set(self, username: str, password: str) -> None:
        self.username = username
        self.password = password

    def subscribe(self, topic: str) -> None:
        self.subscriptions.append(topic)

    def unsubscribe(self, topic: str) -> None:
        self.unsubscriptions.append(topic)

    def publish(self, topic: str, payload: str) -> None:
        if self.raise_publish:
            raise RuntimeError("publish failed")
        self.published.append((topic, payload))
        if not self.auto_ack or self.on_message is None or not topic.endswith("/commands/request"):
            return
        data = json.loads(payload)
        command = str(data.get("command") or "")
        base = topic[: -len("/commands/request")]
        self.on_message(
            self,
            None,
            SimpleNamespace(
                topic=f"{base}/commands/result",
                payload=json.dumps(
                    {
                        "command_id": data.get("command_id", ""),
                        "command": command,
                        "accepted": True,
                        "code": "ok",
                        "message": f"{command} returned" if command else "ok",
                        "data": {
                            "device_id": "0x0000000000000001",
                            "operations": [
                                {"name": "update_device"},
                                {"name": "update_sensing"},
                                {"name": "read_diagnostics"},
                                {"name": "check_ota"},
                            ],
                        } if command == "capabilities" else {"device_id": "0x0000000000000001"},
                    }
                ).encode(),
            ),
        )

    def connect(self, host: str, port: int, keepalive: int) -> None:
        if self.raise_connect is not None:
            raise self.raise_connect
        self.connected.append((host, port, keepalive))

    def loop_start(self) -> None:
        self.loop_started += 1

    def loop_stop(self) -> None:
        self.loop_stopped += 1

    def disconnect(self) -> None:
        self.disconnected += 1


class _FakePromptSession:
    def __init__(self, responses: list[object]):
        self._responses = list(responses)

    def prompt(self, _prompt):
        if not self._responses:
            raise EOFError()
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def _build_shell(
    monkeypatch,
    responses: list[object] | None = None,
    device_id: str | None = "0x0000000000000001",
):
    client = _FakeMQTTClient()
    prompt_session = _FakePromptSession(responses or [])
    rendered: list[object] = []

    monkeypatch.setattr(mqtt_shell.mqtt, "Client", lambda *args, **kwargs: client)
    monkeypatch.setattr(mqtt_shell, "PromptSession", lambda **_kwargs: prompt_session)
    monkeypatch.setattr(mqtt_shell, "FileHistory", lambda _path: None)
    monkeypatch.setattr(mqtt_shell.NestedCompleter, "from_nested_dict", lambda _data: None)
    monkeypatch.setattr(mqtt_shell.PromptStyle, "from_dict", lambda data: data)
    monkeypatch.setattr(mqtt_shell, "print_formatted_text", lambda *args, **kwargs: rendered.append((args, kwargs)))
    monkeypatch.setattr(mqtt_shell.time, "sleep", lambda _seconds: None)
    shell = mqtt_shell.EspectreMQTTShell(
        argparse.Namespace(
            broker="broker.local",
            port=1883,
            topic_prefix="espectre/v1/devices",
            device_id=device_id,
            username="user",
            password="pass",
        )
    )
    return shell, client, rendered


def test_mqtt_shell_initialization_and_connect_callbacks(monkeypatch, capsys) -> None:
    shell, client, _rendered = _build_shell(monkeypatch)

    assert shell.topic_cmd == "espectre/v1/devices/0x0000000000000001/commands/request"
    assert shell.topic_responses == [
        "espectre/v1/devices/0x0000000000000001/commands/result",
        "espectre/v1/devices/0x0000000000000001/capabilities",
        "espectre/v1/devices/0x0000000000000001/device",
        "espectre/v1/devices/0x0000000000000001/health",
        "espectre/v1/devices/0x0000000000000001/sensing",
        "espectre/v1/devices/0x0000000000000001/wifi",
        "espectre/v1/devices/0x0000000000000001/ota",
    ]
    assert client.username == "user"
    assert client.password == "pass"

    shell.on_connect(client, None, None, 0)
    shell.on_connect(client, None, None, 5)
    captured = capsys.readouterr().out

    assert client.subscriptions == [
        "espectre/v1/devices/0x0000000000000001/commands/result",
        "espectre/v1/devices/0x0000000000000001/capabilities",
        "espectre/v1/devices/0x0000000000000001/device",
        "espectre/v1/devices/0x0000000000000001/health",
        "espectre/v1/devices/0x0000000000000001/sensing",
        "espectre/v1/devices/0x0000000000000001/wifi",
        "espectre/v1/devices/0x0000000000000001/ota",
    ]
    assert "Connected to: broker.local:1883" in captured
    assert "Failed to connect, return code 5" in captured


def test_mqtt_shell_discovers_and_selects_device(monkeypatch, capsys) -> None:
    shell, client, _rendered = _build_shell(monkeypatch, device_id=None)
    monkeypatch.setattr("builtins.input", lambda _prompt: "1")

    shell.on_connect(client, None, None, 0)
    shell.on_message(
        None,
        None,
        SimpleNamespace(
            topic="espectre/v1/devices/0x00000000000000aa/device",
            payload=(
                b'{"device_id":"0x00000000000000aa","name":"ESPectre C6 00aa",'
                b'"label":"Lab","frontend":"micro"}'
            ),
        ),
    )
    shell.on_message(
        None,
        None,
        SimpleNamespace(
            topic="espectre/v1/devices/0x00000000000000aa/health",
            payload=b'{"device_id":"0x00000000000000aa","online":true}',
        ),
    )

    assert shell.select_device() is True
    captured = capsys.readouterr().out

    assert shell.device_id == "0x00000000000000aa"
    assert shell.topic_cmd == "espectre/v1/devices/0x00000000000000aa/commands/request"
    assert client.subscriptions == [
        "espectre/v1/devices/+/device",
        "espectre/v1/devices/+/health",
        "espectre/v1/devices/0x00000000000000aa/commands/result",
        "espectre/v1/devices/0x00000000000000aa/capabilities",
        "espectre/v1/devices/0x00000000000000aa/device",
        "espectre/v1/devices/0x00000000000000aa/health",
        "espectre/v1/devices/0x00000000000000aa/sensing",
        "espectre/v1/devices/0x00000000000000aa/wifi",
        "espectre/v1/devices/0x00000000000000aa/ota",
    ]
    assert client.unsubscriptions == [
        "espectre/v1/devices/+/device",
        "espectre/v1/devices/+/health",
    ]
    assert "Discovered MQTT devices:" in captured
    assert "Selected device: 0x00000000000000aa" in captured


def _feed_inputs(monkeypatch, *responses):
    queue = iter(responses)

    def read(_prompt):
        value = next(queue)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", read)


def test_mqtt_shell_auto_selects_a_single_discovered_device(monkeypatch, capsys) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch, device_id=None)
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("a single device needs no prompt"))

    assert shell._prompt_for_device_choice([{"device_id": "0x0000000000000001"}]) == "0x0000000000000001"
    assert "Selected device: 0x0000000000000001" in capsys.readouterr().out


def test_mqtt_shell_device_prompt_rejects_wildcards_and_empty_answers(monkeypatch, capsys) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch, device_id=None)
    devices = [{"device_id": "0x01"}, {"device_id": "0x02"}]
    _feed_inputs(monkeypatch, "", "a/b", "+", "#", "2")

    assert shell._prompt_for_device_choice(devices) == "0x02"
    output = capsys.readouterr().out
    assert "Please choose a device or enter a device id" in output
    assert output.count("Invalid choice") == 3


def test_mqtt_shell_device_prompt_accepts_a_manual_id_and_cancellation(monkeypatch, capsys) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch, device_id=None)
    devices = [{"device_id": "0x01"}, {"device_id": "0x02"}]

    _feed_inputs(monkeypatch, "0x0000000000000099")
    assert shell._prompt_for_device_choice(devices) == "0x0000000000000099"
    _feed_inputs(monkeypatch, KeyboardInterrupt())
    assert shell._prompt_for_device_choice(devices) is None
    assert "Cancelled" in capsys.readouterr().out


@pytest.mark.parametrize("answer, expected", [
    ("0x00000000000000bb", True),
    ("", False),
    (KeyboardInterrupt(), False),
])
def test_mqtt_shell_offers_manual_entry_when_nothing_is_discovered(monkeypatch, answer, expected) -> None:
    shell, client, _rendered = _build_shell(monkeypatch, device_id=None)
    _feed_inputs(monkeypatch, answer)

    assert shell.select_device() is expected
    if expected:
        assert shell.device_id == "0x00000000000000bb"
        assert shell.discovery_active is False
    else:
        assert client.unsubscriptions == []


def test_mqtt_shell_guards_discovery_updates_and_snapshots(monkeypatch) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch, device_id=None)

    class GuardedDevices(dict):
        def setdefault(self, key, default=None):
            assert shell._discovery_lock.locked()
            return super().setdefault(key, default)

        def values(self):
            assert shell._discovery_lock.locked()
            return super().values()

    shell.discovered_devices = GuardedDevices()
    shell._record_discovered_device(
        "espectre/v1/devices/device-a/device",
        b'{"device_id":"device-a","label":"Lab"}',
    )

    devices = shell._print_discovered_devices()

    assert devices == [{"device_id": "device-a", "label": "Lab"}]


def test_mqtt_shell_message_send_and_command_routing(monkeypatch, capsys) -> None:
    shell, client, rendered = _build_shell(monkeypatch)
    cleared: list[str] = []

    monkeypatch.setattr(mqtt_shell.os, "system", lambda cmd: cleared.append(cmd))

    shell.on_message(None, None, SimpleNamespace(payload=b'{"ok": true}'))
    shell.on_message(
        None,
        None,
        SimpleNamespace(
            topic="espectre/v1/devices/0x0000000000000001/device",
            payload=b'{"device_id":"0x0000000000000001","frontend":"native"}',
        ),
    )
    shell.on_message(
        None,
        None,
        SimpleNamespace(
            topic="espectre/v1/devices/0x0000000000000001/commands/result",
            payload=b'{"command":"update_device","accepted":true,"message":"device updated"}',
        ),
    )
    shell.on_message(
        None,
        None,
        SimpleNamespace(
            topic="espectre/v1/devices/0x0000000000000001/commands/result",
            payload=b'{"command":"update_sensing","accepted":false,"message":"invalid threshold"}',
        ),
    )
    shell.on_message(None, None, SimpleNamespace(payload=b"not-json"))
    shell.send_command({"command": "update_device", "label": "Lab"})
    client.raise_publish = True
    shell.send_command({"command": "read_diagnostics"})
    client.raise_publish = False

    shell.process_input("")
    shell.process_input("update_device label=Lab")
    shell.process_input("read_diagnostics")
    shell.process_input("update_sensing 0.35")
    shell.process_input("check_ota")
    shell.process_input("start_ota")
    shell.process_input("check_ota unexpected")
    shell.process_input("start_ota unexpected")
    shell.process_input("clear")
    shell.process_input("help")
    shell.process_input("about")
    shell.process_input("unknown")
    shell.process_input("exit")

    captured = capsys.readouterr().out
    published = [json.loads(payload) for _, payload in client.published]
    assert client.published[0][0] == shell.topic_cmd
    assert [item["command"] for item in published] == [
        "update_device",
        "update_device",
        "read_diagnostics",
        "update_sensing",
        "check_ota",
        "start_ota",
        "unknown",
    ]
    assert published[3]["threshold"] == 0.35
    assert cleared == ["clear"]
    assert rendered
    assert "Received:" in captured
    assert "Received on device:" in captured
    assert "✓ update_device" in captured
    assert "Received on commands/result:" not in captured
    assert "device updated" not in captured
    assert "Error parsing message" in captured
    assert "Error sending command" in captured
    assert "Unknown command: unknown" not in captured
    assert "invalid ota channel (accepted: release, preview, and develop)" in captured
    assert shell.running is False


def test_mqtt_shell_updates_pending_events_under_the_state_lock(monkeypatch) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch)

    class LockAwareEvent:
        def __init__(self):
            self.event = threading.Event()
            self.clear_count = 0

        def clear(self):
            assert shell._pending_lock.locked()
            self.clear_count += 1
            self.event.clear()

        def set(self):
            assert shell._pending_lock.locked()
            self.event.set()

        def wait(self, timeout=None):
            return self.event.wait(timeout)

    result_event = LockAwareEvent()
    payload_event = LockAwareEvent()
    shell._pending_result_event = result_event
    shell._pending_payload_event = payload_event

    shell.send_command({"command": "update_sensing", "threshold": 0.5})

    assert result_event.clear_count == 2
    assert payload_event.clear_count == 2


def test_mqtt_command_payload_parses_resource_updates_and_key_value_tokens() -> None:
    payload, error = mqtt_shell._mqtt_command_payload("update_sensing", ["0.35"])
    assert error is None
    assert payload == {"command": "update_sensing", "threshold": 0.35}

    payload, error = mqtt_shell._mqtt_command_payload("update_sensing", ["detector=lightweight"])
    assert error is None
    assert payload == {"command": "update_sensing", "detector": "lightweight"}

    payload, error = mqtt_shell._mqtt_command_payload(
        "update_sensing",
        ["motion_on_hits=4", "motion_off_hits=3"],
    )
    assert error is None
    assert payload == {"command": "update_sensing", "motion_on_hits": 4, "motion_off_hits": 3}

    payload, error = mqtt_shell._mqtt_command_payload("f", [])
    assert error is None
    assert payload == {"command": "f"}

    payload, error = mqtt_shell._mqtt_command_payload("check_ota", ["unexpected"])
    assert payload is None
    assert error == "invalid ota channel (accepted: release, preview, and develop)"

    payload, error = mqtt_shell._mqtt_command_payload("check_ota", ["preview"])
    assert error is None
    assert payload == {"command": "check_ota", "channel": "preview"}

    payload, error = mqtt_shell._mqtt_command_payload("start_ota", ["channel=develop"])
    assert error is None
    assert payload == {"command": "start_ota", "channel": "develop"}

    payload, error = mqtt_shell._mqtt_command_payload("start_ota", ["channel=latest"])
    assert payload is None
    assert error == "invalid ota channel (accepted: release, preview, and develop)"


@pytest.mark.parametrize("action", ["update", "switch_channel", "downgrade", "reinstall"])
def test_mqtt_shell_ota_preserves_exact_confirmation(monkeypatch, action):
    shell, client, _rendered = _build_shell(monkeypatch)
    shell.process_input(f"ou develop expected_version=3.2.4-dev.73+g012abc install_action={action}")
    request = json.loads(client.published[0][1])
    assert request["command"] == "start_ota"
    assert request["channel"] == "develop"
    assert request["expected_version"] == "3.2.4-dev.73+g012abc"
    assert request["install_action"] == action


@pytest.mark.parametrize(("command", "args"), [
    ("update_sensing", "command=start_ota channel=release install_action=downgrade"),
    ("check_ota", "release expected_version=3.2.3 install_action=downgrade"),
    ("start_ota", "release install_action=downgrade"),
    ("start_ota", "release expected_version=3.2.3"),
    ("start_ota", "expected_version=3.2.3 install_action=downgrade"),
    ("start_ota", "release expected_version=invalid install_action=downgrade"),
    ("start_ota", "release expected_version=3.2.3 install_action=force"),
    ("start_ota", "release channel=preview"),
    ("start_ota", "channel=preview channel=release"),
    ("start_ota", "release version=3.2.3"),
])
def test_mqtt_shell_ota_rejects_ambiguous_confirmation(command, args):
    payload, error = mqtt_shell._mqtt_command_payload(command, args.split())
    assert payload is None and error


def test_mqtt_shell_ota_selection_applies_to_one_request(monkeypatch) -> None:
    shell, client, _rendered = _build_shell(monkeypatch)
    shell.process_input("check_ota preview")
    shell.process_input("ou channel=preview")
    shell.process_input("start_ota")
    requests = [json.loads(payload) for _, payload in client.published]
    assert [item["command"] for item in requests] == ["check_ota", "start_ota", "start_ota"]
    assert requests[0]["channel"] == requests[1]["channel"] == "preview"
    assert "channel" not in requests[2]


def test_mqtt_shell_suggests_supported_ota_channels(monkeypatch) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch)
    monkeypatch.setattr(mqtt_shell.NestedCompleter, "from_nested_dict", lambda data: data)
    shell._apply_catalog_payload({"operations": [{"name": "check_ota"}, {"name": "start_ota"}]})
    for name in ("check_ota", "start_ota", "oc", "ou"):
        assert set(shell.session.completer[name]) == {"release", "preview", "develop"}


def test_mqtt_shell_builds_command_catalog_from_device_payloads(monkeypatch) -> None:
    catalog = {"operations": [{"name": "update_device"}, {"name": "update_sensing"}]}
    assert mqtt_shell._mqtt_commands_from_catalog(catalog) == ["update_device", "update_sensing"]

    shell, _client, rendered = _build_shell(monkeypatch)
    catalogs: list[dict[str, object]] = []
    monkeypatch.setattr(
        mqtt_shell.NestedCompleter,
        "from_nested_dict",
        lambda data: catalogs.append(dict(data)) or object(),
    )
    shell._apply_catalog_payload({"operations": [{"name": "update_device"}, {"name": "update_sensing"}, {"name": "scan_wifi"}]})
    assert shell._device_commands == ["update_device", "update_sensing"]
    assert catalogs[-1]["update_device"] is None
    assert catalogs[-1]["update_sensing"] is None
    assert catalogs[-1]["st"] is None
    assert catalogs[-1]["help"] is None
    assert "scan_wifi" not in catalogs[-1]

    shell.show_help()
    help_arg = rendered[-1][0][0]
    help_html = getattr(help_arg, "value", str(help_arg))
    assert "update_sensing" in help_html
    assert "Device commands" in help_html
    assert "st 0.35" in help_html
    assert "key=value" not in help_html


def test_mqtt_shell_annotates_typed_command_on_tty(monkeypatch) -> None:
    shell, _client, _rendered = _build_shell(monkeypatch)
    writes: list[str] = []
    monkeypatch.setattr(shell, "_can_annotate_typed_command", lambda _typed: True)
    monkeypatch.setattr(mqtt_shell.sys.stdout, "write", lambda text: writes.append(text) or len(text))
    monkeypatch.setattr(mqtt_shell.sys.stdout, "flush", lambda: None)

    shell.process_input("update_device label=Lab")
    output = "".join(writes)
    assert "\033[A" in output or "\x1b[A" in output
    assert "✓" in output
    assert "✗" not in output


def test_mqtt_shell_completes_when_reject_omits_command_id(monkeypatch, capsys) -> None:
    shell, client, _rendered = _build_shell(monkeypatch)
    client.auto_ack = False

    def publish(topic: str, payload: str) -> None:
        client.published.append((topic, payload))
        client.on_message(
            client,
            None,
            SimpleNamespace(
                    topic=topic.replace("/commands/request", "/commands/result"),
                payload=b'{"command":"unknown","accepted":false,"message":"invalid command"}',
            ),
        )

    client.publish = publish
    shell.process_input("unknown")
    captured = capsys.readouterr().out
    assert "invalid command" in captured
    assert "timed out waiting for device" not in captured


def test_mqtt_shell_start_handles_prompt_loop_and_shutdown(monkeypatch, capsys) -> None:
    shell, client, _rendered = _build_shell(monkeypatch, responses=[KeyboardInterrupt(), "update_device label=Lab", EOFError()])

    shell.start()
    captured = capsys.readouterr().out

    assert client.connected == [("broker.local", 1883, 60)]
    assert client.loop_started == 1
    assert client.loop_stopped == 1
    assert client.disconnected == 1
    assert "Type 'help' for commands" in captured
    assert "Exiting..." in captured
    assert len(client.published) == 1
    assert [json.loads(payload)["command"] for _, payload in client.published] == ["update_device"]


def test_send_mqtt_command_and_wait_waits_for_suback(monkeypatch) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.on_connect = None
            self.on_message = None
            self.on_subscribe = None
            self.suback_received = False
            self.next_mid = 1

        def connect(self, host: str, port: int, keepalive: int) -> None:
            assert (host, port, keepalive) == ("broker.local", 1883, 60)

        def loop_start(self) -> None:
            assert self.on_connect is not None
            self.on_connect(self, None, None, 0)

        def loop_stop(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def subscribe(self, topic: str):
            mid = self.next_mid
            self.next_mid += 1
            threading.Timer(0.01, lambda: self._ack_subscribe(mid)).start()
            return (mqtt_shell.mqtt.MQTT_ERR_SUCCESS, mid)

        def _ack_subscribe(self, mid: int) -> None:
            self.suback_received = True
            assert self.on_subscribe is not None
            self.on_subscribe(self, None, mid, [0])

        def publish(self, topic: str, payload: str):
            assert self.suback_received is True
            data = json.loads(payload)
            assert topic.endswith("/commands/request")
            assert self.on_message is not None
            self.on_message(
                self,
                None,
                SimpleNamespace(
                    topic=topic.replace("/request", "/accepted"),
                    payload=json.dumps({"command_id": data["command_id"], "accepted": True}).encode(),
                ),
            )
            return SimpleNamespace(rc=mqtt_shell.mqtt.MQTT_ERR_SUCCESS)

    monkeypatch.setattr(mqtt_shell, "_make_mqtt_client", lambda *_args, **_kwargs: FakeClient())

    response = mqtt_shell.send_mqtt_command_and_wait(
        argparse.Namespace(
            broker="broker.local",
            port=1883,
            topic_prefix="espectre/v1/devices",
            device_id="0x1234",
            username="",
            password="",
        ),
        {"command": "set_detector", "detector": "high_accuracy"},
        timeout_s=0.5,
    )

    assert response["accepted"] is True


def test_request_mqtt_diagnostics_and_wait_waits_for_all_subacks(monkeypatch) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.on_connect = None
            self.on_message = None
            self.on_subscribe = None
            self.suback_count = 0
            self.next_mid = 1

        def connect(self, host: str, port: int, keepalive: int) -> None:
            assert (host, port, keepalive) == ("broker.local", 1883, 60)

        def loop_start(self) -> None:
            assert self.on_connect is not None
            self.on_connect(self, None, None, 0)

        def loop_stop(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def subscribe(self, topic: str):
            mid = self.next_mid
            self.next_mid += 1
            threading.Timer(0.01, lambda: self._ack_subscribe(mid)).start()
            return (mqtt_shell.mqtt.MQTT_ERR_SUCCESS, mid)

        def _ack_subscribe(self, mid: int) -> None:
            self.suback_count += 1
            assert self.on_subscribe is not None
            self.on_subscribe(self, None, mid, [0])

        def publish(self, topic: str, payload: str):
            assert self.suback_count == 1
            data = json.loads(payload)
            base = topic.removesuffix("/commands/request")
            assert self.on_message is not None
            self.on_message(
                self,
                None,
                SimpleNamespace(
                    topic=f"{base}/commands/result",
                    payload=json.dumps({
                        "command_id": data["command_id"],
                        "command": "read_diagnostics",
                        "accepted": True,
                        "code": "ok",
                        "message": "diagnostics returned",
                        "data": {"uptime": 42},
                    }).encode(),
                ),
            )
            return SimpleNamespace(rc=mqtt_shell.mqtt.MQTT_ERR_SUCCESS)

    monkeypatch.setattr(mqtt_shell, "_make_mqtt_client", lambda *_args, **_kwargs: FakeClient())

    command_response, diagnostics_response = mqtt_shell.request_mqtt_diagnostics_and_wait(
        argparse.Namespace(
            broker="broker.local",
            port=1883,
            topic_prefix="espectre/v1/devices",
            device_id="0x1234",
            username="",
            password="",
        ),
        timeout_s=0.5,
    )

    assert command_response["accepted"] is True
    assert diagnostics_response["uptime"] == 42


def test_send_mqtt_command_and_wait_reports_request_echo_on_timeout(monkeypatch) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.on_connect = None
            self.on_message = None
            self.on_subscribe = None
            self.next_mid = 1

        def connect(self, host: str, port: int, keepalive: int) -> None:
            assert (host, port, keepalive) == ("broker.local", 1883, 60)

        def loop_start(self) -> None:
            assert self.on_connect is not None
            self.on_connect(self, None, None, 0)

        def loop_stop(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def subscribe(self, topic: str):
            mid = self.next_mid
            self.next_mid += 1
            threading.Timer(0.01, lambda: self._ack_subscribe(mid)).start()
            return (mqtt_shell.mqtt.MQTT_ERR_SUCCESS, mid)

        def _ack_subscribe(self, mid: int) -> None:
            assert self.on_subscribe is not None
            self.on_subscribe(self, None, mid, [0])

        def publish(self, topic: str, payload: str):
            data = json.loads(payload)
            assert self.on_message is not None
            self.on_message(
                self,
                None,
                SimpleNamespace(
                    topic=topic,
                    payload=json.dumps(data).encode(),
                ),
            )
            return SimpleNamespace(rc=mqtt_shell.mqtt.MQTT_ERR_SUCCESS)

    monkeypatch.setattr(mqtt_shell, "_make_mqtt_client", lambda *_args, **_kwargs: FakeClient())

    with pytest.raises(RuntimeError, match=r"request_echo=yes"):
        mqtt_shell.send_mqtt_command_and_wait(
            argparse.Namespace(
                broker="broker.local",
                port=1883,
                topic_prefix="espectre/v1/devices",
                device_id="0x1234",
                username="",
                password="",
            ),
            {"command": "set_detector", "detector": "high_accuracy"},
            timeout_s=0.1,
            observe_request_echo=True,
        )


def test_run_mqtt_shell_and_main_dispatch(monkeypatch) -> None:
    calls: list[object] = []

    class FakeShell:
        def __init__(self, args):
            calls.append(("shell", args.device_id, args.port))

        def start(self):
            calls.append("start")

    monkeypatch.setattr(app, "EspectreMQTTShell", FakeShell)

    assert app.run_mqtt_shell(_mqtt_args()) == 0
    assert calls == [("shell", "0x0000111122223333", 1884), "start"]

    monkeypatch.setattr(app, "run_mqtt_shell", lambda args: calls.append(("mqtt", args.namespace)) or 0)
    assert app.main([]) == 0
    assert app.main(["mqtt"]) == 0
    assert ("mqtt", "mqtt") in calls

    with pytest.raises(SystemExit):
        app.main(["micro"])
