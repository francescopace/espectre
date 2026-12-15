# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""
ESPectre - CLI Common

Shared helpers for the ESPectre repository CLI.

Author: Francesco Pace <francesco.pace@gmail.com>
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from serial.tools.list_ports_common import ListPortInfo

try:
    import yaml
    from colorama import Fore, Style, init
    from dotenv import load_dotenv
except ImportError as e:
    print(f"Error: Missing dependency {e.name}. Please install requirements.txt")
    print("pip install -r requirements.txt")
    raise SystemExit(1) from e

REPO_ROOT = Path(__file__).resolve().parents[3]
PYTHON_ROOT_DIR = REPO_ROOT / "src" / "python"
MICRO_ESPECTRE_SRC_DIR = PYTHON_ROOT_DIR / "micro_espectre"
# Backward-compatible alias used by existing host-side helpers/tests.
PYTHON_SRC_DIR = MICRO_ESPECTRE_SRC_DIR
TOOLS_DIR = REPO_ROOT / "tools"
FIRMWARE_CACHE_DIR = MICRO_ESPECTRE_SRC_DIR / ".firmware"

for path in (str(REPO_ROOT), str(PYTHON_ROOT_DIR), str(PYTHON_SRC_DIR), str(TOOLS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

CHIP_CHOICES = ["esp32", "c3", "s2", "s3", "c5", "c6"]
MICRO_CHIP_CHOICES = ["esp32", "c3", "s2", "s3", "c5", "c6"]
CHIP_LABELS = {
    "esp32": "ESP32",
    "c3": "ESP32-C3",
    "s2": "ESP32-S2",
    "s3": "ESP32-S3",
    "c5": "ESP32-C5",
    "c6": "ESP32-C6",
}
ESPRESSIF_USB_VENDOR_ID = 0x303A
ESPRESSIF_ROM_CDC_CHIPS = {0x0002: "s2", 0x0009: "s3"}
ESPRESSIF_USB_SERIAL_JTAG_PID = 0x1001
ESPRESSIF_USB_BRIDGE_PID = 0x1002
ESPRESSIF_TINYUSB_CDC_PID = 0x4001  # MicroPython's CDC-only TinyUSB descriptor
USB_REENUMERATION_WAIT_SECONDS = 10.0
UART_BRIDGE_VENDOR_IDS = {
    0x0403,  # FTDI
    0x067B,  # Prolific
    0x10C4,  # Silicon Labs
    0x1A86,  # QinHeng/WCH
}
NATIVE_CONSOLE_BY_CHIP = {
    "esp32": "uart",
    "s2": "usb_cdc",
    "c3": "usb_serial_jtag",
    "c5": "usb_serial_jtag",
    "c6": "usb_serial_jtag",
    "s3": "usb_serial_jtag",
}


class SerialCandidate(NamedTuple):
    device: str
    chip: str | None
    console: str | None

init()
load_dotenv()


class CompactDumper(yaml.SafeDumper):
    """YAML dumper that keeps small lists inline."""


def represent_list(dumper: yaml.SafeDumper, data: list[Any]) -> yaml.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=True)


CompactDumper.add_representer(list, represent_list)


def _serial_ports() -> list[ListPortInfo]:
    import serial.tools.list_ports

    return serial.tools.list_ports.comports()


def _serial_candidate(port: ListPortInfo) -> SerialCandidate:
    """Classify a port from its observed USB metadata, independently of the requested target."""
    vendor_id = getattr(port, "vid", None)
    product_id = getattr(port, "pid", None)
    description = " ".join(
        getattr(port, field, None) or ""
        for field in ("description", "product", "interface", "manufacturer")
    ).lower()
    chip = None
    console = None
    if vendor_id == ESPRESSIF_USB_VENDOR_ID:
        # Some systems expose only a generic USB serial description.
        chip = ESPRESSIF_ROM_CDC_CHIPS.get(product_id)
        if chip or product_id == ESPRESSIF_TINYUSB_CDC_PID:
            console = "usb_cdc"
        elif product_id == ESPRESSIF_USB_BRIDGE_PID:
            console = "uart"
        elif product_id == ESPRESSIF_USB_SERIAL_JTAG_PID or "jtag" in description:
            console = "usb_serial_jtag"
        elif "cdc" in description:
            console = "usb_cdc"
    elif vendor_id is None and "usb jtag/serial" in description:
        console = "usb_serial_jtag"
    elif vendor_id in UART_BRIDGE_VENDOR_IDS or any(
        token in description
        for token in (
            "cp210", "ch340", "ch341", "ch343", "ch910", "ftdi",
            "uart", "usbserial", "usb serial", "single serial", "slab",
        )
    ):
        console = "uart"
    return SerialCandidate(port.device, chip, console)


def _serial_candidates(
    chip: str | None = None,
    frontend: str | None = None,
    purpose: str | None = None,
) -> list[SerialCandidate]:
    """Select compatible devices from one enumeration, including their console metadata."""
    try:
        ports = _serial_ports()
    except ImportError:
        print(f"{Fore.RED}❌ pyserial not found. Install it with:{Style.RESET_ALL}")
        print("   pip install pyserial")
        raise SystemExit(1)

    expected_console = serial_console_mode(chip)
    require_usb = (
        frontend == "native" and purpose in {"improv", "monitor"}
        and expected_console in {"usb_cdc", "usb_serial_jtag"}
    )
    # S3 has USB-OTG, but the Micro firmware keeps the REPL on Serial/JTAG
    # and ESPHome rejects S3 CDC as an Improv transport.
    s3_supports_cdc = not (
        (frontend == "micro" and purpose in {"deploy", "run", "verify"})
        or (frontend == "esphome" and purpose == "improv")
    )
    candidates = []
    for port in ports:
        vendor_id = getattr(port, "vid", None)
        espressif = vendor_id == ESPRESSIF_USB_VENDOR_ID
        description = (getattr(port, "description", None) or "").lower()
        if not espressif and vendor_id not in UART_BRIDGE_VENDOR_IDS and not any(
            keyword in description
            for keyword in ("usb", "serial", "uart", "cp210", "ch340", "ftdi")
        ):
            continue
        candidate = _serial_candidate(port)
        if require_usb and (not espressif or candidate.console == "uart"):
            continue
        if chip is not None:
            if candidate.chip and candidate.chip != chip:
                continue
            if candidate.console == "usb_serial_jtag" and expected_console != "usb_serial_jtag":
                continue
        if candidate.console == "usb_cdc":
            target = chip or candidate.chip
            if target not in {None, "s2", "s3"} or (target == "s3" and not s3_supports_cdc):
                continue
        candidates.append(candidate)
    return candidates


def detect_serial_ports() -> list[str]:
    """Auto-detect available serial ports for ESP32 devices."""
    return [candidate.device for candidate in _serial_candidates()]


def compatible_serial_ports(
    *,
    chip: str | None,
    frontend: str,
    purpose: str,
) -> list[str]:
    """Return serial ports compatible with a frontend operation."""
    return [candidate.device for candidate in _serial_candidates(chip, frontend, purpose)]


def _serial_ports_match(requested: str, candidate: str) -> bool:
    """Return whether two serial-port names identify the same device."""
    if os.name == "nt":
        return os.path.normcase(requested) == os.path.normcase(candidate)
    return os.path.realpath(requested) == os.path.realpath(candidate)


def usb_reenumeration_timeout(chip: str | None) -> float:
    """Use the chip's console type because the port may be absent after reset."""
    if serial_console_mode(chip) in {"usb_cdc", "usb_serial_jtag"}:
        return USB_REENUMERATION_WAIT_SECONDS
    return 0.0


def resolve_serial_candidate(
    port_arg: str | None,
    *,
    chip: str | None,
    frontend: str,
    purpose: str,
    wait_timeout_s: float = 0.0,
    uart_fallback_after_s: float | None = None,
) -> SerialCandidate:
    """Resolve one compatible device and its metadata without opening or resetting it."""
    start = time.monotonic()
    deadline = start + max(wait_timeout_s, 0.0)
    uart_deadline = deadline if uart_fallback_after_s is None else start + max(uart_fallback_after_s, 0.0)
    expected_console = serial_console_mode(chip)
    while True:
        candidates = _serial_candidates(chip, frontend, purpose)
        poll_deadline = deadline
        if port_arg is not None:
            for candidate in candidates:
                if _serial_ports_match(port_arg, candidate.device):
                    return candidate._replace(device=port_arg)
        else:
            if expected_console is not None:
                # S3 supports both native USB transports. Ask if both are present.
                preferred = [
                    candidate for candidate in candidates
                    if candidate.console == expected_console or (chip == "s3" and candidate.console == "usb_cdc")
                ]
                if preferred:
                    candidates = preferred
                    break
            if candidates and expected_console not in {"usb_cdc", "usb_serial_jtag"}:
                break
            # A UART bridge can return before USB. Shorten this wait only
            # while a compatible bridge is actually available.
            if any(candidate.console == "uart" for candidate in candidates):
                poll_deadline = min(deadline, uart_deadline)
        remaining = poll_deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.1, remaining))
    if port_arg is not None:
        print(
            f"{Fore.RED}❌ Serial port {port_arg} is not compatible with "
            f"{purpose}{Style.RESET_ALL}"
        )
        raise SystemExit(1)

    if chip is None and frontend in {"native", "esphome", "matter"} and purpose in {
        "improv",
        "monitor",
    }:
        native_usb = [
            candidate
            for candidate in candidates
            if candidate.console in {"usb_cdc", "usb_serial_jtag"}
        ]
        if native_usb:
            candidates = native_usb

    if not candidates:
        print(f"{Fore.RED}❌ No compatible serial ports found{Style.RESET_ALL}")
        raise SystemExit(1)
    if len(candidates) > 1:
        print(f"{Fore.YELLOW}Multiple compatible serial ports found:{Style.RESET_ALL}")
        _print_numbered_candidates(candidates)
        try:
            choice = int(
                input(f"{Fore.CYAN}Select port (1-{len(candidates)}): {Style.RESET_ALL}")
            )
            if not 1 <= choice <= len(candidates):
                raise ValueError
            selected = candidates[choice - 1]
        except (ValueError, KeyboardInterrupt):
            print(f"{Fore.RED}Invalid selection{Style.RESET_ALL}")
            raise SystemExit(1)
    else:
        selected = candidates[0]

    label = "Selected" if len(candidates) > 1 else "Auto-detected compatible port"
    print(f"{Fore.GREEN}✅ {label}: {format_serial_candidate(selected)}{Style.RESET_ALL}\n")
    return selected


def resolve_serial_port(
    port_arg: str | None,
    *,
    chip: str | None,
    frontend: str,
    purpose: str,
    wait_timeout_s: float = 0.0,
    uart_fallback_after_s: float | None = None,
) -> str:
    """Return the selected device path for callers that do not need USB metadata."""
    return resolve_serial_candidate(
        port_arg,
        chip=chip,
        frontend=frontend,
        purpose=purpose,
        wait_timeout_s=wait_timeout_s,
        uart_fallback_after_s=uart_fallback_after_s,
    ).device


def get_serial_port(
    port_arg: str | None,
    *,
    chip: str | None = None,
    frontend: str = "native",
    purpose: str = "flash",
    wait_timeout_s: float = 0.0,
) -> str:
    """Resolve a serial port through the shared selection path."""
    return resolve_serial_port(
        port_arg,
        chip=chip,
        frontend=frontend,
        purpose=purpose,
        wait_timeout_s=wait_timeout_s,
    )


def serial_console_mode(chip: str | None, port: str | None = None) -> str | None:
    """Return the native console transport for a chip or USB port."""
    if not port:
        return NATIVE_CONSOLE_BY_CHIP.get(chip) if chip is not None else None
    try:
        ports = _serial_ports()
    except ImportError:
        return None
    for usb_port in ports:
        if _serial_ports_match(port, usb_port.device):
            return _serial_candidate(usb_port).console
    return NATIVE_CONSOLE_BY_CHIP.get(chip) if chip is not None else None


def format_serial_candidate(
    candidate: SerialCandidate,
    *,
    device_width: int | None = None,
) -> str:
    """Format a serial candidate as port, chip, and console."""
    device = candidate.device if device_width is None else candidate.device.ljust(device_width)
    details = [device]
    if candidate.chip is not None:
        details.append(CHIP_LABELS[candidate.chip])
    if candidate.console is not None:
        details.append(candidate.console)
    return "  ".join(details)


def _print_numbered_candidates(candidates: list[SerialCandidate]) -> None:
    width = max(len(candidate.device) for candidate in candidates)
    for index, candidate in enumerate(candidates, 1):
        print(f"  {index}. {format_serial_candidate(candidate, device_width=width)}")


def add_mqtt_connection_args(parser: argparse.ArgumentParser) -> None:
    """Add common MQTT connection flags."""
    parser.add_argument(
        "--broker",
        default=os.getenv("MQTT_BROKER", "homeassistant.local"),
        help="MQTT broker hostname (default: homeassistant.local)",
    )
    parser.add_argument(
        "--port-mqtt",
        type=int,
        default=int(os.getenv("MQTT_PORT", 1883)),
        help="MQTT broker port (default: 1883)",
    )
    parser.add_argument(
        "--topic-prefix",
        default=os.getenv("MQTT_TOPIC_PREFIX", "espectre/v1/devices"),
        help="MQTT topic prefix (default: espectre/v1/devices)",
    )
    parser.add_argument(
        "--device-id",
        default=None,
        help="ESPectre device id (default: auto-discover at runtime)",
    )
    parser.add_argument(
        "--username",
        default=os.getenv("MQTT_USERNAME", "mqtt"),
        help="MQTT username",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("MQTT_PASSWORD", "mqtt"),
        help="MQTT password",
    )


def build_mqtt_namespace(args: argparse.Namespace) -> argparse.Namespace:
    """Convert parser args into the namespace used by the MQTT shell."""
    return argparse.Namespace(
        broker=args.broker,
        port=args.port_mqtt,
        topic_prefix=args.topic_prefix,
        device_id=args.device_id,
        username=args.username,
        password=args.password,
    )


def cli_command(*args: str) -> str:
    """Return a copy/pasteable repository CLI command for the current host."""
    prefix = r".\espectre.cmd" if os.name == "nt" else "./espectre"
    return " ".join([prefix, *args])


def print_box_banner(title: str, *, color: str = Fore.MAGENTA, product_name: str = "ESPectre") -> None:
    """Print a centered boxed banner used by interactive CLI workflows."""
    line = f" {product_name} - {title} "
    inner_width = max(57, len(line))
    print(f"{color}╔{'═' * inner_width}╗{Style.RESET_ALL}")
    print(f"{color}║{line:^{inner_width}}║{Style.RESET_ALL}")
    print(f"{color}╚{'═' * inner_width}╝{Style.RESET_ALL}")


def copy_config_command() -> str:
    """Return a platform-appropriate command to create config_local.py."""
    if os.name == "nt":
        return r"copy src\python\micro_espectre\config_local.py.example src\python\micro_espectre\config_local.py"
    return "cp src/python/micro_espectre/config_local.py.example src/python/micro_espectre/config_local.py"


def serial_port_example() -> str:
    """Return a serial-port example for the current host."""
    return "COM5" if os.name == "nt" else "/dev/cu.usbmodemXXXX"
