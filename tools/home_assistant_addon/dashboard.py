# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Create an editable Home Assistant dashboard for one ESPectre node."""

from copy import deepcopy
import json
from math import isclose
from pathlib import Path
import re

if __package__:
    from . import ha_client as client
    from .manager import MapActionError, mqtt_device_ids
else:
    import ha_client as client
    from manager import MapActionError, mqtt_device_ids


def _load_template() -> dict:
    # Source checkouts read the example directly. The image contains only its build output.
    source = Path(__file__).with_name("home-assistant-dashboard.yaml")
    if source.is_file():
        import yaml

        return yaml.safe_load(source.read_text(encoding="utf-8"))
    return json.loads(source.with_name("dashboard.json").read_text(encoding="utf-8"))


_TEMPLATE = _load_template()

# Map the example's IDs to Manager roles. ESPHome's built-in component has no default names.
_TARGETS = {
    "binary_sensor.espectre_motion_detected": "motion",
    "sensor.espectre_movement_score": "movement",
    "select.espectre_detection_profile": "detector",
    "number.espectre_threshold": "threshold",
    "button.espectre_recalibrate": "calibrate",
    "binary_sensor.espectre_calibration_active": "calibrating",
    "button.espectre_refresh_diagnostics": "refresh",
    "sensor.espectre_generator_rate": "generator",
    "sensor.espectre_traffic_tx_rate": "traffic",
    "sensor.espectre_traffic_rx_rate": "traffic_rx",
    "sensor.espectre_csi_admitted_rate": "admitted",
    "sensor.espectre_wifi_rssi": "rssi",
    "sensor.espectre_wifi_channel": "channel",
}
_ROLES = {
    **client.ENTITY_ROLES,
    "motion": ("binary_sensor", ("motion", "motion_sensor", "motion_detected")),
    "calibrating": ("binary_sensor", (*client.ENTITY_ROLES["calibrating"][1], "calibrating")),
    "detector": ("select", (*client.ENTITY_ROLES["detector"][1], "detection_algorithm")),
    "threshold": ("number", ("threshold", "threshold_number")),
    "admitted": ("sensor", ("csi_admitted_rate",)),
    "rssi": ("sensor", ("wifi_rssi", "wi_fi_rssi", "wifi_signal", "wi_fi_signal")),
}


class _InvalidDashboard(Exception):
    """Keep local validation separate from transport errors in HomeAssistant.connect."""


def _native_role(entity: dict, states: dict, prefix: str) -> str | None:
    """Match only the MQTT discovery IDs published by the selected Native device."""
    unique = entity.get("unique_id") or ""
    if not unique.startswith(prefix):
        return None
    domain = entity["entity_id"].partition(".")[0]
    suffix = unique.removeprefix(prefix)
    if domain == "select" and suffix == "csi_traffic_source":
        return "source" if client.TRAFFIC_SOURCE_MODES <= client.select_options(entity, states) else None
    if domain == "sensor" and suffix == "csi_accepted_rate":
        return "accepted"
    return _TARGETS.get(f"{domain}.espectre_{suffix}")


def _esphome_role(entity: dict, states: dict) -> str | None:
    entity_id = entity["entity_id"]
    domain, _, object_id = entity_id.partition(".")
    attrs = states[entity_id].get("attributes", {})
    if domain == "select":
        options = client.select_options(entity, states)
        if client.TRAFFIC_SOURCE_MODES <= options:
            return "source"
        if options:
            return "detector" if options == set(client.SENSING_OPTIONS["detector"]) else None
    if domain == "number":
        # ESPHome may deliver the 0.01 step as a single-precision float.
        step = attrs.get("step", 0.01)
        if (attrs.get("min", 0) != 0 or attrs.get("max", 1) != 1
                or not isinstance(step, (float, int)) or not isclose(step, 0.01, rel_tol=1e-6)):
            return None
    if domain == "binary_sensor" and attrs.get("device_class") == "motion":
        return "motion"
    if client.is_wifi_signal(entity, states):
        return "rssi"

    # Prefer firmware identifiers over names that may have been changed in Home Assistant.
    name = client.esphome_entity_name(domain, entity.get("unique_id") or "") or entity.get("original_name")
    name = name or re.sub(r"_\d+$", "", object_id)
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    for role, (kind, suffixes) in _ROLES.items():
        if kind == domain and any(slug == key or slug.endswith("_" + key) for key in suffixes):
            return role
    return None


def _resolve(device_id: str, devices: list, entities: list, state_list: list) -> tuple[str, dict]:
    device = next((d for d in devices if d["id"] == device_id and not d.get("disabled_by")), None)
    if not device:
        raise _InvalidDashboard("The selected device is missing or disabled.")
    states = {state["entity_id"]: state for state in state_list}
    identities = mqtt_device_ids(device)
    prefix = f"native_{next(iter(identities))}_" if len(identities) == 1 else None
    candidates = {}
    for entry in entities:
        if (entry.get("device_id") != device_id or entry.get("disabled_by")
                or entry["entity_id"] not in states):
            continue
        if entry.get("platform") == "mqtt" and prefix:
            role = _native_role(entry, states, prefix)
        elif entry.get("platform") == "esphome" and not identities:
            role = _esphome_role(entry, states)
        else:
            continue
        if role:
            candidates.setdefault(role, set()).add(entry["entity_id"])
    roles = {key: next(iter(ids)) for key, ids in candidates.items() if len(ids) == 1}
    # Match the Manager map's ESPectre identification rule, including custom select names.
    if "source" not in roles:
        raise _InvalidDashboard("Enable a single ESPectre traffic source select on this device.")
    if not (roles.get("motion") or roles.get("movement")):
        raise _InvalidDashboard("Enable Motion or Movement Score on this sensor and check for duplicate entities.")
    name = device.get("name_by_user") or device.get("name") or device_id
    return name, roles


def _render(roles: dict) -> dict:
    # The built-in component reports samples before temporal admission.
    # This row uses HA's own entity name, so the two metrics remain distinct.
    if "admitted" not in roles and "accepted" in roles:
        roles = {**roles, "admitted": roles["accepted"]}
    ids = {key: roles.get(role) for key, role in _TARGETS.items()}
    config = deepcopy(_TEMPLATE)
    for view in config["views"]:
        for section in view["sections"]:
            cards = []
            for card in section["cards"]:
                if "entity" in card:
                    if not (target := ids[card["entity"]]):
                        continue
                    card["entity"] = target
                if "entities" in card:
                    if card["type"] == "history-graph" and "movement" not in roles:
                        continue
                    card["entities"] = [
                        {**row, "entity": target} for row in card["entities"] if (target := ids[row["entity"]])
                    ]
                    if not card["entities"]:
                        continue
                cards.append(card)
            section["cards"] = cards
        view["sections"] = [section for section in view["sections"] if section["cards"]]
    return config


def _matches_device(config: dict, roles: dict) -> bool:
    """Accept an edited dashboard only when it still displays this node's sensing data."""
    if not isinstance(config, dict) or not isinstance(config.get("views"), list):
        return False
    signals = [roles[k] for k in ("motion", "movement") if k in roles]
    for view in config["views"]:
        if not isinstance(view, dict) or not isinstance(view.get("sections"), list):
            continue
        for section in view["sections"]:
            if not isinstance(section, dict) or not isinstance(section.get("cards"), list):
                continue
            for card in section["cards"]:
                if isinstance(card, dict) and card.get("type") == "tile" and card.get("entity") in signals:
                    return True
    return False


async def _already_created(connection: client.Connection, path: str, dashboard_id: str, roles: dict) -> bool:
    """Never save to an existing path, even if an earlier attempt left it empty."""
    for item in await connection.command("lovelace/dashboards/list"):
        if item.get("url_path") != path and item.get("id") != dashboard_id:
            continue
        if item.get("url_path") == path and item.get("id") == dashboard_id and item.get("mode") == "storage":
            try:
                existing = await connection.command("lovelace/config", url_path=path)
            except (client.HomeAssistantError, TimeoutError) as error:
                raise _InvalidDashboard(
                    "This dashboard could not be opened. Check Settings → Dashboards. No changes were made."
                ) from error
            if _matches_device(existing, roles):
                return True
        raise _InvalidDashboard("This address is in use. Check Settings → Dashboards. No changes were made.")
    return False


async def create_dashboard(ha: client.HomeAssistant, device_id: str) -> dict:
    """Create once, preserving any subsequent changes the user makes in Home Assistant."""
    if not isinstance(device_id, str) or not re.fullmatch("[0-9a-f]{32}", device_id):
        raise MapActionError("Invalid Home Assistant device ID.")
    path = f"espectre-{device_id}"
    dashboard_id = f"espectre_{device_id}"
    try:
        async with ha.connect() as connection:
            name, roles = _resolve(device_id, *await connection.registry_snapshot())
            if await _already_created(connection, path, dashboard_id, roles):
                return {"url_path": path, "created": False}
            config = _render(roles)
            created = await connection.command(
                "lovelace/dashboards/create", url_path=path, mode="storage", icon="mdi:ghost",
                title=name if "espectre" in name.lower() else f"ESPectre · {name}",
                show_in_sidebar=True, require_admin=True,
            )
            if (not isinstance(created, dict) or created.get("id") != dashboard_id
                    or created.get("url_path") != path or created.get("mode") != "storage"):
                raise _InvalidDashboard("Check the new dashboard in Home Assistant. Its address did not match, so no cards were saved.")
            try:
                await connection.command("lovelace/config/save", url_path=path, config=config)
                if await connection.command("lovelace/config", url_path=path) != config:
                    raise _InvalidDashboard("The saved dashboard differs from the requested layout. Check Home Assistant.")
            except (client.HomeAssistantError, TimeoutError) as error:
                raise client.HomeAssistantError(
                    "The dashboard was created, but its contents could not be verified. Check it in Home Assistant."
                ) from error
            return {"url_path": path, "created": True}
    except _InvalidDashboard as error:
        raise MapActionError(str(error)) from error
