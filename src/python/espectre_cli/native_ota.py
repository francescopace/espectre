# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Install one signed Native application over Direct on a trusted LAN."""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
from pathlib import Path
import re
import socket
import sys
import tempfile
import time

from .common import REPO_ROOT
from .device_discovery import ESPECTRE_DIRECT_PORT
from .device_transport import DIRECT_PATH, DirectClient, DirectProtocolError, verify_direct_device_id
from .targets import IDF_FRONTENDS

REBOOT_TIMEOUT = 90.0
# Size of each app slot in frontend/native/app/partitions.csv.
MAX_IMAGE_BYTES = 0x1E0000


def _signing_tools():
    """Load the checkout's release verifier without adding scripts to the import path."""
    path = REPO_ROOT / ".github" / "scripts" / "firmware_signing.py"
    spec = importlib.util.spec_from_file_location("firmware_signing", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Missing ESPectre firmware verifier")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verified_image(path: Path, chip: str) -> tuple[bytes, str]:
    from esptool.targets import CHIP_DEFS

    if chip not in IDF_FRONTENDS["native"]["targets"].values():
        raise ValueError("Unsupported Native chip")
    if not path.is_file():
        raise ValueError("Expected a local OTA application file")
    with path.open("rb") as source:
        image = source.read(MAX_IMAGE_BYTES + 1)
    # ESP image header (24 bytes), first segment header (8), then esp_app_desc_t.
    if (not 288 <= len(image) <= MAX_IMAGE_BYTES or image[0] != 0xE9
            or int.from_bytes(image[32:36], "little") != 0xABCD5432):
        raise ValueError("Expected a signed OTA application that fits the Native slot, not a factory image")
    if int.from_bytes(image[12:14], "little") != CHIP_DEFS[chip].IMAGE_CHIP_ID:
        raise ValueError("Firmware targets a different chip")
    if not image[80:112].startswith(b"espectre-native\x00"):
        raise ValueError("Firmware is not an espectre-native application")
    version, terminator, _ = image[48:80].partition(b"\0")
    if not terminator or not re.fullmatch(rb"[A-Za-z0-9._+-]+", version):
        raise ValueError("Invalid Native version descriptor")

    signing = _signing_tools()
    legacy = chip == "esp32"
    # Verify a private snapshot of the exact bytes that will be sent, even if
    # another process replaces the selected path during confirmation.
    with tempfile.TemporaryDirectory(prefix="espectre-ota-") as directory:
        snapshot = Path(directory) / "app.bin"
        snapshot.write_bytes(image)
        for key in signing.trusted_keys().values():
            if signing.key_record(key)["algorithm"] != ("ecdsa_v1" if legacy else "rsa3072"):
                continue
            try:
                signing.verify_app(snapshot, key, legacy=legacy)
            except ValueError:
                continue
            return image, version.decode("ascii")
    raise ValueError("Application signature failed verification with the enrolled firmware keys")


def _preflight(client: DirectClient) -> tuple[str, str, str]:
    device = client.request("get", "device")
    identity, chip, current = (device.get(k) for k in ("device_id", "chip", "firmware"))
    if (device.get("frontend") != "native" or not isinstance(identity, str)
            or not re.fullmatch(r"[a-f0-9]{16}", identity) or not isinstance(chip, str)
            or not isinstance(current, str) or not current or not current.isprintable()):
        raise ValueError("Expected a Native target with a valid device ID, chip, and firmware version")
    ota = client.request("get", "ota")
    if ota.get("local_upload") is not True:
        raise ValueError("The installed firmware does not support local OTA uploads")
    if ota.get("busy") is not False:
        raise ValueError("OTA is busy or unavailable")
    if client.request("get", "sensing").get("mode") != "sensing":
        raise ValueError("End raw CSI collection before starting OTA")
    return identity, chip, current


def _upload(host: str, port: int, origin: str, identity: str, image: bytes) -> None:
    # A PUT can already have committed when the socket closes. Never resend it
    # or follow redirects, even if the transfer result is ambiguous.
    connection = http.client.HTTPConnection(host, port, timeout=90)
    try:
        connection.request("PUT", f"{DIRECT_PATH}/ota/image", body=image, headers={
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(image)),
            "Origin": origin,
            "X-ESPectre-Device-ID": identity,
            "X-ESPectre-SHA256": hashlib.sha256(image).hexdigest(),
        })
        with connection.getresponse() as response:
            if response.status != 202:
                # Preserve a known rejection even if the device closes with
                # unread request bytes. Only display bounded, printable text.
                detail = ""
                try:
                    body = response.read(256).decode("utf-8", errors="replace")
                    if body.isprintable() and body.strip():
                        detail = f" ({body.strip()})"
                except (OSError, http.client.HTTPException):
                    pass
                raise RuntimeError(f"Device rejected OTA image (HTTP {response.status}){detail}")
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError("Upload outcome unknown. Check the device version before retrying.") from exc
    finally:
        connection.close()


def _verify_reboot(endpoint: str, identity: str, chip: str, version: str) -> None:
    deadline = time.monotonic() + REBOOT_TIMEOUT
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with DirectClient(endpoint, timeout=min(3.0, remaining / 2), persistent_requests=True) as client:
                device = client.request("get", "device")
        except (OSError, DirectProtocolError):
            pass  # The device can be offline during the reboot.
        else:
            verify_direct_device_id(device, identity)
            if device.get("frontend") != "native" or device.get("chip") != chip:
                raise RuntimeError("Device identity changed after upload")
            if device.get("firmware") == version:
                return
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"OTA accepted, but firmware {version} was not confirmed after reboot")


def run_native_ota(args) -> int:
    try:
        match = re.fullmatch(r"([A-Za-z0-9._-]+)(?::([0-9]{1,5}))?", args.target)
        if not match or not 1 <= (port := int(match[2] or ESPECTRE_DIRECT_PORT)) <= 65535:
            raise ValueError("Specify a single Direct hostname or IPv4 address, optionally with a port")
        host = socket.gethostbyname(match[1])
        endpoint = f"http://{host}:{port}{DIRECT_PATH}"
        with DirectClient(endpoint, persistent_requests=True) as client:
            identity, chip, current = _preflight(client)
            origin = client.origin
        image, version = _verified_image(args.firmware, chip)
        if current == version:
            raise ValueError("This firmware version is already running")
        print(f"Native {chip} {identity} at {host}:{port}: {current} -> {version}")
        if not args.yes:
            if not sys.stdin.isatty():
                raise ValueError("Use --yes to confirm non-interactive installation")
            if input("Install signed firmware and reboot this device? [y/N] ").strip().lower() not in ("y", "yes"):
                print("OTA cancelled.")
                return 1
        _upload(host, port, origin, identity, image)
        _verify_reboot(endpoint, identity, chip, version)
    except (ImportError, OSError, RuntimeError, ValueError, EOFError) as exc:
        print(f"Native OTA failed: {exc}", file=sys.stderr)
        return 1
    print(f"Confirmed Native {version} on {identity}.")
    return 0
