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
from typing import NamedTuple

from .common import REPO_ROOT
from .device_discovery import ESPECTRE_DIRECT_PORT
from .device_transport import DIRECT_PATH, DirectClient, DirectProtocolError, verify_direct_device_id
from .targets import IDF_FRONTENDS

OTA_CHANNELS = ("release", "preview", "develop")
INSTALL_ACTIONS = ("update", "switch_channel", "downgrade", "reinstall")
_OTA_VERSION = re.compile(r"[A-Za-z0-9._+-]{1,31}")
CHECK_TIMEOUT = 60.0
CATALOG_INSTALL_TIMEOUT = 240.0
REBOOT_TIMEOUT = 90.0
# Size of each app slot in frontend/native/app/partitions.csv.
MAX_IMAGE_BYTES = 0x1E0000


class _Version(NamedTuple):
    core: tuple[int, ...]
    stable: bool
    prerelease: tuple[tuple[int, int | str], ...]
    distance: int
    git_hash: str

    def snapshot(self) -> str:
        if not self.git_hash and len(self.prerelease) == 2:
            (_, name), (_, number) = self.prerelease
            if name in ("dev", "preview") and isinstance(number, int) and 0 < number < 2**64:
                return name
        return ""


def parse_ota_version(version: str) -> _Version:
    """Mirror frontend/ota_version.cpp, including local git-describe builds."""
    if not _OTA_VERSION.fullmatch(version):
        raise ValueError("Invalid Native version descriptor")
    _, marker, metadata = version.partition("+")
    if marker and not all(re.fullmatch(r"[a-zA-Z0-9-]+", part) for part in metadata.split(".")):
        raise ValueError("Invalid firmware build metadata")
    value = version.removesuffix("-dirty").partition("+")[0]
    distance, git_hash = 0, ""
    if "-g" in value:
        prefix, _, git_hash = value.rpartition("-g")
        value, _, count = prefix.rpartition("-")
        if not re.fullmatch(r"[a-fA-F0-9]+", git_hash) or not count.isdigit():
            raise ValueError("Unrecognized git-describe version")
        distance = int(count)
    core, separator, suffix = value.partition("-")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", core):
        raise ValueError("Unrecognized firmware version")
    numbers = tuple(map(int, core.split(".")))
    if max(*numbers, distance) >= 2**64:
        raise ValueError("Firmware version number out of range")
    parts = suffix.split(".") if separator else []
    if not all(re.fullmatch(r"[a-zA-Z0-9-]+", part) for part in parts):
        raise ValueError("Unrecognized firmware prerelease")
    identifiers = tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)
    return _Version(numbers, not parts, identifiers, distance, git_hash)


def _install_action(current: str, target: str, *, legacy: bool = False) -> str:
    candidate = parse_ota_version(target)
    if current == "unknown":
        return "update"
    running = parse_ota_version(current)
    if not legacy and candidate.core == running.core and {candidate.snapshot(), running.snapshot()} == {"dev", "preview"}:
        return "switch_channel"
    # Build metadata has no precedence. Divergent git-describe hashes at
    # the same commit distance cannot be ordered safely.
    if candidate[:-1] == running[:-1]:
        if candidate.git_hash != running.git_hash:
            raise ValueError("Divergent firmware versions")
        if legacy:
            raise ValueError("This firmware version is already running")
        return "reinstall"
    if legacy and candidate < running:
        raise ValueError("This firmware only supports newer updates")
    return "update" if candidate > running else "downgrade"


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


def _preflight(client: DirectClient, *, local: bool) -> tuple[str, str, str, dict]:
    device = client.request("get", "device")
    identity, chip, current = (device.get(k) for k in ("device_id", "chip", "firmware"))
    if (device.get("frontend") != "native" or not isinstance(identity, str)
            or not re.fullmatch(r"[a-f0-9]{16}", identity) or not isinstance(chip, str)
            or chip not in IDF_FRONTENDS["native"]["targets"].values()
            or not isinstance(current, str) or not _OTA_VERSION.fullmatch(current)):
        raise ValueError("Expected a Native target with a valid device ID, chip, and firmware version")
    ota = client.request("get", "ota")
    if local and ota.get("local_upload") is not True:
        raise ValueError("The installed firmware does not support local OTA uploads")
    if ota.get("busy") is not False or ota.get("state") == "reboot_scheduled":
        raise ValueError("OTA is busy or unavailable")
    if client.request("get", "sensing").get("mode") != "sensing":
        raise ValueError("End raw CSI collection before starting OTA")
    return identity, chip, current, ota


def _check_catalog(client: DirectClient, channel: str, current: str, initial: dict) -> tuple[str, str, dict]:
    """Wait for this check, ignoring earlier results that Direct may still serve."""
    previous = initial.get("check_id")
    if "check_id" in initial and (type(previous) is not int or not 0 <= previous < 2**32):
        raise ValueError("Invalid OTA check ID")
    client.request("post", "ota/checks", {"channel": channel})
    deadline = time.monotonic() + CHECK_TIMEOUT
    checking = False
    while (remaining := deadline - time.monotonic()) > 0:
        status = client.request("get", "ota", timeout=min(3.0, remaining / 2))
        state = status.get("state")
        if previous is not None:
            check_id = status.get("check_id")
            fresh = type(check_id) is int and check_id == (previous + 1) % 2**32
        else:
            # Legacy timestamp_ms changes on every GET, even before the
            # worker starts. Require checking or a different result.
            if state == "checking" and status.get("channel") == channel:
                checking = True
            fresh = checking or any(status.get(k) != initial.get(k) for k in ("channel", "state", "target_version"))
        if fresh and state in ("update_available", "up_to_date", "error") and status.get("busy") is False:
            if status.get("channel") != channel or status.get("current_version") != current:
                raise RuntimeError("The OTA check returned a different channel or running version")
            if state == "error":
                raise RuntimeError("Device could not check the OTA catalog")
            target = status.get("target_version")
            if not isinstance(target, str):
                raise ValueError("Missing catalog target version")
            legacy = "install_action" not in status and "install_action" not in initial
            action = _install_action(current, target, legacy=legacy)
            parameters = {"channel": channel}
            if not legacy:
                if status.get("install_action") != action:
                    raise ValueError("Inconsistent OTA installation action")
                parameters.update(expected_version=target, install_action=action)
            available = action in ("update", "switch_channel")
            if (state == "update_available") != available or status.get("update_available") is not available:
                raise ValueError("Inconsistent OTA availability")
            return target, action, parameters
        time.sleep(min(0.3, remaining))
    raise TimeoutError("Timed out waiting for a fresh OTA check result")


def _confirm(args, version: str, action: str) -> None:
    if action == "downgrade":
        print("Older firmware may lack security fixes or fail to read saved settings. "
              "Recovery may require USB.", file=sys.stderr)
    if args.confirm_downgrade is not None:
        if not args.yes or action != "downgrade" or args.confirm_downgrade != version:
            raise ValueError("--confirm-downgrade requires --yes and the exact downgrade target")
        return
    if action == "downgrade":
        if args.yes or not sys.stdin.isatty():
            raise ValueError(f"Downgrade requires --yes --confirm-downgrade {version}")
        if input(f"Downgrade and reboot? Type the exact version {version} to confirm: ").strip() != version:
            raise ValueError("Downgrade cancelled")
    elif not args.yes:
        if not sys.stdin.isatty():
            raise ValueError("Use --yes to confirm non-interactive installation")
        if input("Install signed firmware and reboot this device? [y/N] ").strip().lower() not in ("y", "yes"):
            raise ValueError("OTA cancelled")


def _upload(host: str, port: int, origin: str, identity: str, image: bytes, action: str) -> None:
    # A PUT can already have committed when the socket closes. Never resend it
    # or follow redirects, even if the transfer result is ambiguous.
    connection = http.client.HTTPConnection(host, port, timeout=90)
    try:
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(image)),
            "Origin": origin,
            "X-ESPectre-Device-ID": identity,
            "X-ESPectre-SHA256": hashlib.sha256(image).hexdigest(),
        }
        if action in ("downgrade", "reinstall"):
            headers["X-ESPectre-Install-Action"] = action
        connection.request("PUT", f"{DIRECT_PATH}/ota/image", body=image, headers=headers)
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


def _verify_identity(device: dict, identity: str, chip: str) -> None:
    verify_direct_device_id(device, identity)
    if device.get("frontend") != "native" or device.get("chip") != chip:
        raise RuntimeError("Device identity changed during OTA")


def _verify_reboot(endpoint: str, identity: str, chip: str, version: str, *, same: bool, catalog: bool,
                   boot_id: int | None) -> None:
    deadline = time.monotonic() + (CATALOG_INSTALL_TIMEOUT if catalog else REBOOT_TIMEOUT)
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with DirectClient(endpoint, timeout=min(3.0, remaining / 2), persistent_requests=True) as client:
                device = client.request("get", "device")
                ota = client.request("get", "ota") if same or (catalog and device.get("firmware") != version) else {}
        except (OSError, DirectProtocolError):
            pass  # The device can be offline during the reboot.
        else:
            _verify_identity(device, identity, chip)
            # Device settings can already be checking a catalog when we reconnect.
            if boot_id is not None:
                rebooted = type(ota.get("boot_id")) is int and ota["boot_id"] != boot_id
            else:
                rebooted = ota.get("state") == "idle" and ota.get("busy") is False and ota.get("check_id", 0) == 0
            if device.get("firmware") == version and (not same or rebooted):
                return
            if ota.get("state") == "error":
                raise RuntimeError("Device reported an OTA installation error")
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
            identity, chip, current, ota = _preflight(client, local=args.firmware is not None)
            if args.channel:
                version, action, parameters = _check_catalog(client, args.channel, current, ota)
            else:
                image, version = _verified_image(args.firmware, chip)
                action = _install_action(current, version, legacy="install_action" not in ota)
            print(f"Native {chip} {identity} at {host}:{port}: {current} -> {version} ({action})")
            _confirm(args, version, action)
            if args.channel:
                device = client.request("get", "device")
                _verify_identity(device, identity, chip)
                if device.get("firmware") != current:
                    raise RuntimeError("Running firmware changed during OTA confirmation")
                client.request("post", "ota/updates", parameters)
            else:
                origin = client.origin
        if args.firmware is not None:
            _upload(host, port, origin, identity, image, action)
        _verify_reboot(endpoint, identity, chip, version, same=current == version, catalog=bool(args.channel),
                       boot_id=ota.get("boot_id"))
    except (ImportError, OSError, RuntimeError, ValueError, EOFError) as exc:
        print(f"Native OTA failed: {exc}", file=sys.stderr)
        return 1
    print(f"Confirmed Native {version} on {identity}.")
    return 0
