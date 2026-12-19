# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Persist map settings and import legacy Supervisor destinations on upgrade."""

import ipaddress
import json
import os
import sys
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

if __package__:
    from .traffic import PROTOCOLS, target_address
else:
    from traffic import PROTOCOLS, target_address


DEFAULT_GROUP = "239.255.0.1"
GROUP_MEMBER = "group:configured"


def is_group(address):
    return ipaddress.IPv4Address(address).is_multicast


def _write_private(path, data, *, replace=True):
    """Publish a complete, owner-only file on the same filesystem."""
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(data)
            temporary.flush()
            os.fsync(temporary.fileno())
        if replace:
            os.replace(temporary.name, path)
        else:
            # A concurrent first write must never replace the installation key.
            os.link(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def _cipher(path, *, create=False):
    key = path.with_name("map.key")
    if create and not key.exists():
        try:
            _write_private(key, Fernet.generate_key(), replace=False)
        except FileExistsError:
            pass
    try:
        return Fernet(key.read_bytes())
    except (FileNotFoundError, ValueError) as error:
        raise ValueError("Restore map.key and the map files from the same backup.") from error


def write_state(path, state, *, migrate=False):
    cipher = _cipher(path, create=migrate or not path.exists())
    data = json.dumps({path.name: state}).encode()
    token = cipher.encrypt(data).decode("ascii")
    _write_private(path, json.dumps({"fernet": token}).encode())


def _is_legacy_state(path, saved):
    """Recognize the two plaintext formats before migrating either file in place."""
    if not isinstance(saved, dict) or "fernet" in saved:
        return False
    if path.name == "device-addresses.json":
        # The cache can be empty after the last device is evicted.
        return all(isinstance(entry, dict) and isinstance(entry.get("mac"), str)
                   and isinstance(entry.get("ip"), str) for entry in saved.values())

    if "generator" not in saved:
        return False
    routing = saved["generator"]
    if "routing_version" in saved:
        if saved["routing_version"] != 1:
            raise ValueError("Unsupported sensing map settings version.")
        if not all(isinstance(saved.get(key), str) for key in ("imported_group", "multicast_group")):
            return False
    elif routing is None:
        # Early maps could have placed devices before a protocol was selected.
        return isinstance(saved.get("placed"), list) and isinstance(saved.get("manual"), dict)

    if (not isinstance(routing, dict) or not isinstance(routing.get("mode"), str)
            or routing.get("protocol") not in PROTOCOLS or not isinstance(routing.get("targets"), list)
            or not isinstance(routing.get("members"), list)):
        return False
    try:
        for address in routing["targets"]:
            target_address(address)
    except ValueError:
        return False
    return True


def _load_state(path):
    try:
        saved = json.loads(path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"Cannot read {path.name}. Restore the app data from a backup.") from error
    if _is_legacy_state(path, saved):
        return saved, True
    if not isinstance(saved, dict) or set(saved) != {"fernet"}:
        raise ValueError(f"Unrecognized {path.name} format. Restore the app data from a backup.")
    try:
        data = _cipher(path).decrypt(saved["fernet"])
        return json.loads(data)[path.name], False
    except (InvalidToken, KeyError, TypeError) as error:
        raise ValueError("Cannot decrypt the map. Restore the app data from a backup.") from error


def read_state(path):
    state, legacy = _load_state(path)
    if legacy:
        write_state(path, state, migrate=True)
    return state


def migrate_routing(state, options):
    existing = state.get("generator")
    # A previous map selection (including an empty selection) already owns routing.
    baseline = (existing or {}).get("base")
    original = baseline[1] if baseline else options.get("targets", [])
    if not isinstance(original, list):
        raise ValueError("Legacy targets must be a list of IPv4 addresses.")
    original = list(dict.fromkeys(target_address(value) for value in original))
    group = next((ip for ip in original if is_group(ip)), DEFAULT_GROUP)
    if existing is None:
        # An upgrade from unsaved Traffic Generator defaults looks exactly
        # like a new installation. Keep the sender idle until the user chooses.
        if not state and "targets" not in options and "protocol" not in options:
            state["routing_choice_pending"] = True
        targets = original if "targets" in options else ([group] if "protocol" in options else [])
        # Legacy configurations with targets used UDP before the protocol option existed.
        protocol = options.get("protocol", "udp" if "targets" in options else "icmp")
        if protocol not in PROTOCOLS:
            raise ValueError("Invalid legacy generator protocol.")
        multicast = not targets or any(is_group(ip) for ip in targets)
        existing = {
            "mode": protocol + ("-multicast" if multicast else "-unicast"),
            "protocol": protocol,
            "targets": targets,
            "members": [GROUP_MEMBER if ip == group else "ip:" + ip for ip in targets],
            "mixed_unicast": [ip for ip in targets if multicast and not is_group(ip)],
        }
    elif existing["mode"].endswith("-unicast"):
        existing["member_ips"] = dict(zip(existing["members"], existing["targets"], strict=True))
    existing.pop("base", None)
    state.update(routing_version=1, generator=existing, imported_group=group, multicast_group=group)


def prepare_map(path, legacy, group_override=""):
    """Save routing before retiring Supervisor keys. Repeated starts preserve map edits."""
    state, plaintext = _load_state(path) if path.exists() else ({}, False)
    changed = "routing_version" not in state
    if changed:
        migrate_routing(state, legacy)
    elif state["routing_version"] != 1:
        raise ValueError("Unsupported sensing map settings version.")
    group = target_address(group_override or state["imported_group"])
    if not is_group(group):
        raise ValueError("multicast_group must be a multicast IPv4 address")
    if group != state["multicast_group"]:
        current = state["generator"]
        if current["mode"].endswith("-multicast"):
            # Rebuild from recipient identities: two groups can temporarily
            # coincide while the configured group is overridden.
            targets = []
            for member in current["members"]:
                ip = (member[3:] if member.startswith("ip:") else
                      current.get("member_ips", {}).get(member))
                explicit = ip and (is_group(ip) or ip in current.get("mixed_unicast", []))
                targets.append(target_address(ip) if explicit and member != GROUP_MEMBER else group)
            current["targets"] = list(dict.fromkeys(targets))
        state["multicast_group"] = group
        changed = True
    if changed or plaintext:
        write_state(path, state, migrate=plaintext)
    return state


if __name__ == "__main__":
    rendered = json.loads(Path("/data/options.json").read_text())
    legacy = {**json.load(sys.stdin), **rendered}
    settings = prepare_map(Path("/data/manager.json"), legacy, rendered.get("multicast_group"))
    if settings.get("routing_choice_pending"):
        print("No saved recipients found. Traffic is stopped. Open ESPectre Manager to restore UDP multicast "
              "or start empty.", file=sys.stderr)
