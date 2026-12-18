# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Persist map settings and import legacy Supervisor destinations on upgrade."""

import ipaddress
import json
import os
import sys
from pathlib import Path

if __package__:
    from .traffic import target_address
else:
    from traffic import target_address


DEFAULT_GROUP = "239.255.0.1"
GROUP_MEMBER = "group:configured"


def is_group(address):
    return ipaddress.IPv4Address(address).is_multicast


def write_state(path, state):
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(state), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
        if protocol not in ("udp", "icmp"):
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
    state = json.loads(path.read_text()) if path.exists() else {}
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
                targets.append(ip if explicit and member != GROUP_MEMBER else group)
            current["targets"] = list(dict.fromkeys(targets))
        state["multicast_group"] = group
        changed = True
    if changed:
        write_state(path, state)
    return state


if __name__ == "__main__":
    rendered = json.loads(Path("/data/options.json").read_text())
    legacy = {**json.load(sys.stdin), **rendered}
    settings = prepare_map(Path("/data/manager.json"), legacy, rendered.get("multicast_group"))
    if settings.get("routing_choice_pending"):
        print("No saved recipients found. Traffic is stopped. Open ESPectre Manager to restore UDP multicast "
              "or start empty.", file=sys.stderr)
