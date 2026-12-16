# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""ESPectre controls and metadata through Home Assistant's internal APIs."""

import asyncio
import contextlib
import ipaddress
import json
import math
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from urllib.parse import quote, urlsplit

import aiohttp

if __package__:
    from .network_discovery import advertised_device_id
else:
    from network_discovery import advertised_device_id


HA_WEBSOCKET = "ws://supervisor/core/websocket"
UNAVAILABLE = {"unknown", "unavailable", None}
# Every ESPectre firmware offers these packet modes in its traffic source select,
# whatever the user named it.
TRAFFIC_SOURCE_MODES = {"ping", "dns", "dns_tcp"}
# Integration-owned identifiers, not user-editable entity IDs or display names.
# The native ESPHome `espectre` component has no default names, so its config keys count too.
ENTITY_ROLES = {
    "wifi_band_mode": ("select", ("wifi_band_mode", "wi_fi_band_mode", "band_mode")),
    "sensing": ("switch", ("sensing", "sensing_switch", "sensing_enabled")),
    "raw_target": ("text", ("traffic_generator_target_mac", "wi_fi_raw_destination", "wifi_raw_destination",
                            "traffic_generator_target_mac_text", "csi_traffic_target_mac")),
    "group": ("sensor", ("csi_traffic_multicast_group",)),
    "udp_port": ("sensor", ("csi_traffic_udp_port",)),
    "channel": ("sensor", ("wifi_channel", "wi_fi_channel")),
    "bssid": ("sensor", ("bssid", "wifi_bssid", "wi_fi_bssid")),
    "ssid": ("sensor", ("ssid", "wifi_ssid", "wi_fi_ssid")),
    "uptime": ("sensor", ("uptime",)),
    "refresh": ("button", ("refresh_diagnostics",)),
    "generator": ("sensor", ("generator_rate",)),
    "traffic": ("sensor", ("traffic_tx_rate",)),
    "traffic_rx": ("sensor", ("traffic_rx_rate",)),
    "accepted": ("sensor", ("csi_accepted_rate",)),
    "occupancy": ("sensor", ("csi_temporal_occupancy", "csi_occupancy")),
    "movement": ("sensor", ("movement_score", "movement_sensor", "movement")),
    "detector": ("select", ("detection_profile", "detector_select")),
    "csi_sample_spacing": ("select", ("csi_packet_spacing", "csi_sample_spacing_select")),
    "calibrate": ("button", ("recalibrate", "recalibrate_button")),
    "calibrating": ("binary_sensor", ("calibration_active", "calibration_active_sensor")),
}
WIFI_BANDS = {"auto": "Auto", "2g": "2.4 GHz", "5g": "5 GHz"}
SENSING_OPTIONS = {"detector": ("lightweight", "high_accuracy"), "csi_sample_spacing": ("half_slot", "distinct")}


def mac_address(value):
    value = str(value or "").replace("-", ":").lower()
    if re.fullmatch(r"[a-f0-9]{12}", value):
        value = bytes.fromhex(value).hex(":")
    if not re.fullmatch(r"(?:[\da-f]{2}:){5}[\da-f]{2}", value, re.ASCII):
        return None
    if int(value[:2], 16) & 1 or value == "00:00:00:00:00:00":
        return None
    return value


def confirmed_value(entity_id, value, expected):
    # The only text we write is the raw destination. ESPHome echoes fixed MACs in uppercase.
    if entity_id.startswith("text.") and expected != "auto":
        return expected == mac_address(value)
    return value == expected


def supports_control(controls, setting, value):
    if setting == "calibrate":
        return value is None and controls.get("calibrate") and not controls.get("calibrating")
    return setting in SENSING_OPTIONS and value in controls.get(setting, {}).get("options", [])


class HomeAssistantError(RuntimeError):
    """A bounded HA operation failed; messages never include credentials."""


def esphome_entity_name(domain: str, unique_id: str) -> str:
    """Extract the firmware name from a device-aware or legacy ESPHome unique ID."""
    kind = "(?:sensor|text_sensor)" if domain == "sensor" else domain
    match = re.fullmatch(r"[^/]+/\d+/" + kind + r"/(.+)", unique_id)
    legacy = re.fullmatch(r"[0-9a-fA-F:]+-" + kind + r"-(.+?)(?:@\d+)?", unique_id)
    return (match or legacy).group(1) if (match or legacy) else ""


def entity_role(entity, attributes):
    """Recognize MQTT IDs and ESPHome's legacy and device-aware IDs."""
    platform = entity.get("platform")
    domain = entity.get("entity_id", "").partition(".")[0]
    unique_id = str(entity.get("unique_id", ""))
    # The built-in ESPHome text exposes these validation traits even with a custom YAML name.
    if (platform == "esphome" and domain == "text" and entity.get("entity_category") == "config"
            and attributes.get("min") == 4 and attributes.get("max") == 17
            and attributes.get("pattern") == "^(auto|([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2})$"):
        return "raw_target"
    if platform == "esphome":
        name = esphome_entity_name(domain, unique_id)
        esphome_name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    for role, (expected_domain, suffixes) in ENTITY_ROLES.items():
        if domain != expected_domain:
            continue
        if role == "wifi_band_mode" and platform == "mqtt":
            # Other selects can also end in "band_mode" (for example Zigbee or cellular).
            if unique_id.endswith("_wifi_band_mode"):
                return role
            continue
        if platform == "mqtt" and unique_id.endswith(tuple("_" + suffix for suffix in suffixes)):
            return role
        if platform == "esphome" and esphome_name in suffixes:
            return role
    return None


def is_wifi_signal(entity, states):
    """Firmware RSSI sensors and ESPHome's `wifi_signal` share this type, whatever their name.
    BLE and cellular signal sensors use it too, but are not diagnostic by default."""
    attributes = states.get(entity.get("entity_id"), {}).get("attributes", {})
    return (entity.get("entity_id", "").startswith("sensor.")
            and entity.get("entity_category") == "diagnostic"
            and attributes.get("device_class") == "signal_strength"
            and attributes.get("unit_of_measurement") == "dBm")


def select_options(entity, states):
    options = states.get(entity.get("entity_id"), {}).get("attributes", {}).get("options")
    if not entity.get("entity_id", "").startswith("select.") or not isinstance(options, list):
        return set()
    return set(options)


def entity_value(entity, states, *, numeric=False):
    if not entity:
        return {"value": None, "status": "missing"}
    state = states.get(entity["entity_id"], {})
    value = state.get("state")
    status = "disabled" if entity.get("disabled_by") else "available"
    if status == "available" and value in UNAVAILABLE:
        status = "unavailable"
    if status != "available":
        value = None
    elif numeric:
        try:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError
        except (TypeError, ValueError):
            value, status = None, "unavailable"
    return {"value": value, "status": status,
            "entity_id": entity["entity_id"]}


def uptime_seconds(field, states):
    if field["value"] is None:
        return None
    attrs = states[field["entity_id"]].get("attributes", {})
    try:
        if attrs.get("device_class") == "timestamp":
            start = datetime.fromisoformat(field["value"])
            seconds = (datetime.now(timezone.utc) - start).total_seconds()
        else:
            scale = {"s": 1, "min": 60, "h": 3600, "d": 86400}[attrs.get("unit_of_measurement")]
            seconds = float(field["value"]) * scale
        return int(seconds) if math.isfinite(seconds) and seconds >= 0 else None
    except (TypeError, KeyError, ValueError, OverflowError):
        return None


def registry_values(device, field, *kinds):
    """Yield values from complete registry pairs, optionally filtered by domain or connection type."""
    entries = device.get(field)
    if not isinstance(entries, (list, tuple)):
        return
    for entry in entries:
        # A longer identifier may contain a config entry ID where we expect a device ID.
        match entry:
            case [str(kind), str(value)] if not kinds or kind in kinds:
                yield value


def discovery_key(value):
    """Use a full device UUID or hardware address, never a display name."""
    key = str(value or "").lower().removeprefix("uuid:").replace("-", "").replace(":", "")
    return key if re.fullmatch(r"[a-f0-9]{32}|[a-f0-9]{12}", key) else None


def device_ip(device):
    """Read a literal IP from HA metadata without resolving or contacting hosts."""
    if device.get("_network_ip"):
        return device["_network_ip"]
    try:
        url = urlsplit(device.get("configuration_url") or "")
        if url.scheme in {"http", "https"} and url.hostname:
            return str(ipaddress.ip_address(url.hostname))
    except ValueError:
        pass
    return None


def network_addresses(devices, addresses):
    """Join HA's DHCP cache to registry devices by MAC, never by display name."""
    for device in devices:
        matches = {addresses[mac] for value in registry_values(device, "connections", "mac")
                   if (mac := re.sub(r"[^0-9a-f]", "", value.lower())) in addresses}
        device["_network_ip"] = next(iter(matches)) if len(matches) == 1 else None


def device_chip(device):
    """Use explicit HA hardware metadata, never infer a chip from a device name."""
    chips = []
    for key in ("model", "model_id", "hw_version", "_esphome_model"):
        match = re.search(r"\bESP32(?:[-_ ]?([CSHP]\d+))?\b", str(device.get(key) or ""), re.IGNORECASE)
        if match:
            chips.append("ESP32" + ("-" + match[1].upper() if match[1] else ""))
    variants = set(chips) - {"ESP32"}
    if len(variants) == 1:
        return variants.pop()
    return "ESP32" if chips and not variants else None


def band_control(device, roles, states, fields):
    """Match only the integration-owned select on the sensor's own integration."""
    entity = roles.get("wifi_band_mode")
    if (not entity or device.get("disabled_by") or device_chip(device) not in (None, "ESP32", "ESP32-C5")
            or entity.get("platform") != roles.get("source", {}).get("platform")
            or entity.get("entity_category") != "config"
            or select_options(entity, states) != set(WIFI_BANDS.values())):
        return None
    value = fields["wifi_band_mode"]["value"]
    if value not in WIFI_BANDS.values():
        return None
    control = {"value": value, "options": list(WIFI_BANDS.values())}
    if entity["platform"] == "mqtt":
        attrs = states[entity["entity_id"]]["attributes"]
        # The select and its JSON attributes can arrive as separate HA events.
        identity = attrs.get("band_change_id")
        if (type(identity) is not int or identity < 0 or attrs.get("connected") is not True
                or WIFI_BANDS.get(str(attrs.get("band_policy"))) != value):
            return None
        control.update(change_id=identity, result=attrs.get("band_change_result"),
                       band=WIFI_BANDS.get(str(attrs.get("band"))), channel=attrs.get("channel"),
                       bssid=mac_address(attrs.get("bssid")))
    return control


def confirmed_band(row, previous, disconnected):
    """Return the selection observed on a fresh connection, ignoring early select echoes."""
    if not row or not row["can_control"] or not (control := row.get("band_control")):
        return None
    if row["platform"] == "mqtt":
        # A retained snapshot can describe an earlier connection.
        if not control["change_id"] or control["change_id"] == previous["change_id"]:
            return None
        if control["result"] == "failed":
            raise HomeAssistantError("The sensor could not complete the Wi-Fi band change.")
        if control["result"] not in ("applied", "rolled_back"):
            return None
        actual = control["band"]
        channel_band = band_from_channel(control["channel"])
        if not actual or actual == "Auto" or (channel_band and actual != channel_band):
            return None
    else:
        channel = row["fields"]["channel"]
        if channel["status"] == "unavailable":
            return None
        actual = band_from_channel(channel["value"])
        # A fast reassociation may finish before HA marks the device unavailable.
        old = band_from_channel(previous.get("channel"))
        if not disconnected and not (old and actual and old != actual):
            return None
    if not actual or control["value"] in ("Auto", actual):
        return control["value"]
    return None


def wifi_channel(value):
    """HA sensor states can report an integer channel as a decimal string."""
    if isinstance(value, bool):
        return None
    try:
        channel = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(channel) if channel.is_integer() and 1 <= channel <= 196 else None


def band_from_channel(value):
    """Infer an ESP32 station's band only when a channel is known."""
    channel = wifi_channel(value)
    if channel is None:
        return None
    return "2.4 GHz" if channel <= 14 else "5 GHz"


def build_inventory(devices, entities, state_list):
    """Return only ESPectre devices, with fail-closed control eligibility."""
    states = {state["entity_id"]: state for state in state_list}
    grouped = {}
    for entity in entities:
        if entity.get("device_id"):
            grouped.setdefault(entity["device_id"], []).append(entity)
    result = []
    for device in devices:
        candidates, signals = {}, []
        for entity in grouped.get(device["id"], []):
            if entity.get("platform") not in {"mqtt", "esphome"}:
                continue
            options = select_options(entity, states)
            attributes = states.get(entity["entity_id"], {}).get("attributes", {})
            role = "source" if TRAFFIC_SOURCE_MODES <= options else entity_role(entity, attributes)
            if not role:
                role = next((key for key, values in SENSING_OPTIONS.items() if set(values) == options), None)
            if role:
                candidates.setdefault(role, []).append(entity)
            elif is_wifi_signal(entity, states):
                signals.append(entity)
        if "source" not in candidates:
            continue
        # Two Wi-Fi signal sensors, such as the firmware's and ESPHome's, report the same RSSI.
        if signals:
            candidates["rssi"] = signals[:1]
        roles = {key: values[0] for key, values in candidates.items() if len(values) == 1}
        fields = {key: entity_value(roles.get(key), states, numeric=key in
                  {"generator", "traffic", "traffic_rx", "accepted", "occupancy", "rssi", "movement", "udp_port"})
                  for key in ("source", "rssi", *ENTITY_ROLES)}
        target = fields["raw_target"]["value"]
        raw_target = "auto" if target == "auto" else mac_address(target)
        # The source select offers `external` next to the internal packet modes.
        control = fields["source"]
        options = select_options(roles.get("source", {}), states)
        # Keep the firmware's order; it differs by chip, for example without `wifi_raw`.
        modes = [option for option in states.get(roles.get("source", {}).get("entity_id"), {})
                 .get("attributes", {}).get("options", []) if isinstance(option, str)]
        reason = None
        if device.get("disabled_by"):
            reason = "Device is disabled in Home Assistant."
        elif len(candidates["source"]) > 1:
            reason = "Multiple traffic source entities; no control selected."
        elif control["status"] != "available":
            reason = "Traffic source entity is " + control["status"] + "."
        elif "external" not in options or control["value"] not in options:
            reason = "Traffic source options are not supported."
        # HA can still write the destination while a booting sensor reports an unknown source.
        can_reset_raw_target = bool(not device.get("disabled_by") and control["status"] == "unavailable"
                                    and states.get(control.get("entity_id"), {}).get("state") == "unknown"
                                    and {"wifi_raw", "external"} <= options and mac_address(raw_target)
                                    and device_chip(device) != "ESP32-C6")
        # A button may have state 'unknown' before its first press; this is valid.
        refresh = roles.get("refresh", {})
        refresh_state = states.get(refresh.get("entity_id"))
        can_refresh = bool(refresh and not refresh.get("disabled_by") and refresh_state
                           and refresh_state.get("state") != "unavailable"
                           and not device.get("disabled_by"))
        controls = {}
        for key, allowed in SENSING_OPTIONS.items():
            value = fields[key]["value"]
            if value in allowed:
                offered = select_options(roles[key], states)
                controls[key] = {"value": value, "options": [v for v in allowed if v in offered]}
        calibrate = roles.get("calibrate", {})
        button_state = states.get(calibrate.get("entity_id"))
        controls["calibrate"] = bool(fields["detector"]["value"] == "lightweight" and button_state
                                     and button_state.get("state") != "unavailable" and not calibrate.get("disabled_by"))
        controls["calibrating"] = fields["calibrating"]["value"] == "on"
        result.append({
            "id": device["id"], "name": device.get("name_by_user") or device.get("name") or device["id"],
            "ip_address": device_ip(device),
            "chip": device_chip(device), "platform": roles.get("source", {}).get("platform"),
            "uptime": uptime_seconds(fields["uptime"], states),
            "band_control": band_control(device, roles, states, fields),
            "fields": fields, "can_control": reason is None, "reason": reason,
            "can_refresh": can_refresh, "modes": modes, "sensing_controls": controls,
            "raw_target": raw_target, "can_target": raw_target is not None, "can_reset_raw_target": can_reset_raw_target,
        })
    return sorted(result, key=lambda row: (row["name"].casefold(), row["id"]))


class Connection:
    def __init__(self, websocket, enrich=None):
        self.websocket = websocket
        self.enrich = enrich
        self.next_id = 0
        self.pending = {}
        self.mqtt_waiters = {}
        self.events = asyncio.Queue(maxsize=1024)
        self.addresses = {}
        self.dhcp_started = False
        self.dhcp_ready = asyncio.Event()
        self.reader = asyncio.create_task(self.read_messages())

    async def read_messages(self):
        try:
            async for frame in self.websocket:
                if frame.type != aiohttp.WSMsgType.TEXT:
                    break
                message = frame.json()
                if message.get("type") == "result":
                    future = self.pending.get(message.get("id"))
                    if future and not future.done():
                        future.set_result(message)
                elif message.get("type") == "event":
                    event = message["event"]
                    if "topic" in event and "payload" in event:
                        waiter = self.mqtt_waiters.get(event["topic"])
                        if waiter and not waiter.done():
                            waiter.set_result(event["payload"])
                        continue
                    if "add" in event:
                        for item in event["add"]:
                            try:
                                address = str(ipaddress.ip_address(item["ip_address"]))
                                mac = re.sub(r"[^0-9a-f]", "", item["mac_address"].lower())
                                if len(mac) == 12:
                                    self.addresses[mac] = address
                            except (ValueError, KeyError, TypeError):
                                continue
                        self.dhcp_ready.set()
                    self.events.put_nowait(event)
        except (aiohttp.ClientError, ValueError, TypeError, asyncio.QueueFull):
            pass
        finally:
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(HomeAssistantError("Home Assistant connection closed."))
            if self.events.full():
                self.events.get_nowait()
            self.events.put_nowait(None)

    async def close(self):
        self.reader.cancel()
        await asyncio.gather(self.reader, return_exceptions=True)

    async def command(self, command_type, **kwargs):
        self.next_id += 1
        command_id = self.next_id
        future = asyncio.get_running_loop().create_future()
        self.pending[command_id] = future
        try:
            async with asyncio.timeout(10):
                if self.reader.done():
                    raise HomeAssistantError("Home Assistant connection closed.")
                await self.websocket.send_json({"id": command_id, "type": command_type, **kwargs})
                message = await future
                if not message.get("success"):
                    raise HomeAssistantError("Home Assistant rejected the request.")
                return message.get("result")
        finally:
            self.pending.pop(command_id, None)

    async def native_snapshot(self, registry_id, identity):
        """Read the Native firmware's retained state on this map snapshot connection."""
        try:
            async with asyncio.timeout(3):
                info = await self.command("mqtt/device/debug_info", device_id=registry_id)
                topics = set()
                for entity in info["entities"]:
                    discovery = entity.get("discovery_data", {}).get("payload")
                    candidates = [sub.get("topic") for sub in entity.get("subscriptions", [])]
                    if isinstance(discovery, dict):
                        candidates.append(discovery.get("availability_topic"))
                    topics.update(topic for topic in candidates if isinstance(topic, str)
                                  and topic.endswith("/" + identity + "/health")
                                  and not any(c in topic for c in "#+"))
                if len(topics) != 1:
                    return {}
                base = topics.pop().removesuffix("health")
                pending = {}
                for name in ("device", "health", "sensing", "wifi"):
                    topic = base + name
                    pending[name] = self.mqtt_waiters[topic] = asyncio.get_running_loop().create_future()
                # Closing the inventory WebSocket also releases its broker subscriptions.
                await asyncio.gather(*(self.command("mqtt/subscribe", topic=base + name) for name in pending))
                await asyncio.wait(pending.values(), timeout=1)
                result = {}
                for name, future in pending.items():
                    if future.done():
                        raw = future.result()
                        if isinstance(raw, str) and len(raw) <= 8192:
                            with contextlib.suppress(ValueError):
                                payload = json.loads(raw)
                                if isinstance(payload, dict):
                                    result[name] = payload
                device = result.get("device", {})
                if (device.get("device_id") == identity and device.get("frontend") == "native"
                        and result.get("health", {}).get("online") is True):
                    return result
        except (HomeAssistantError, TimeoutError, KeyError, TypeError):
            pass
        return {}

    async def discovery_snapshot(self, wanted):
        """Return registry IP matches and advertised UPnP hardware at each IPv4 address."""
        records = {}
        try:
            async with asyncio.timeout(1.5):
                await asyncio.gather(*(self.command(kind + "/subscribe_discovery")
                                       for kind in ("zeroconf", "ssdp")), return_exceptions=True)
                while True:
                    event = await self.events.get()
                    if event is None:
                        break
                    for item in event.get("remove", []):
                        records.pop(item.get("name") or (item.get("ssdp_st"), item.get("ssdp_location")), None)
                    for item in event.get("add", []):
                        hardware = None
                        if item.get("ssdp_location"):
                            name = (item.get("ssdp_st"), item["ssdp_location"])
                            keys = {discovery_key(item.get("ssdp_udn")),
                                    discovery_key(str(item.get("ssdp_usn", "")).split("::")[0])}
                            addresses = [device_ip({"configuration_url": item["ssdp_location"]})]
                            upnp = item.get("upnp") or {}
                            hardware = upnp.get("modelName"), upnp.get("manufacturer")
                        elif item.get("type"):
                            properties = item.get("properties") or {}
                            if properties.get("md") == "Google Cast Group":
                                continue
                            name = item["name"]
                            keys = {discovery_key(properties.get(k)) for k in ("id", "uuid", "mac", "mac_address")}
                            keys.add(advertised_device_id(item["type"], item.get("port"), properties))
                            addresses = item.get("ip_addresses", [])
                        else:
                            continue
                        ips = set()
                        for value in addresses:
                            try:
                                ips.add(str(ipaddress.IPv4Address(value)))
                            except (ValueError, TypeError):
                                continue
                        records[name] = (keys & wanted, ips, hardware)
        except (HomeAssistantError, TimeoutError):
            pass
        matches = {}
        hardware_by_ip = {}
        for keys, ips, hardware in records.values():
            if hardware:
                for ip in ips:
                    hardware_by_ip.setdefault(ip, []).append(hardware)
            for key in keys:
                matches.setdefault(key, set()).update(ips)
        return matches, hardware_by_ip

    async def registry_snapshot(self):
        return await asyncio.gather(self.command("config/device_registry/list"),
                                    self.command("config/entity_registry/list"),
                                    self.command("get_states"))

    async def inventory(self):
        if not self.dhcp_started:
            self.dhcp_started = True
            try:
                await self.command("dhcp/subscribe_discovery")
                await asyncio.wait_for(self.dhcp_ready.wait(), timeout=2)
            except (HomeAssistantError, TimeoutError):
                # DHCP is optional; controls and other diagnostics remain available.
                pass
        devices, entities, states = await self.registry_snapshot()
        network_addresses(devices, self.addresses)
        if self.enrich:
            await self.enrich(devices, entities, states)
        return devices, entities, states


class HomeAssistant:
    def __init__(self, token, *, endpoint=HA_WEBSOCKET, confirmation_timeout=5):
        self.token = token
        self.endpoint = endpoint
        self.confirmation_timeout = confirmation_timeout
        self.esphome_metadata = {}
        self.pending_calibrations = {}

    async def enrich(self, session, devices, entities, states):
        """Read the configured host and original chip model from ESPHome diagnostics."""
        eligible = {row["id"] for row in build_inventory(devices, entities, states)}
        entries = {}
        for entity in entities:
            if entity.get("platform") == "esphome" and entity.get("config_entry_id"):
                entries.setdefault(entity.get("device_id"), set()).add(entity["config_entry_id"])
        active = {entry for values in entries.values() for entry in values}
        self.esphome_metadata = {key: value for key, value in self.esphome_metadata.items() if key in active}
        base = self.endpoint.rsplit("/", 1)[0].replace("ws:", "http:", 1).replace("wss:", "https:", 1)
        for device in devices:
            candidates = entries.get(device["id"], set()) & set(device.get("config_entries", []))
            if device["id"] not in eligible or len(candidates) != 1 or (device_chip(device) and device_ip(device)):
                continue
            entry = next(iter(candidates))
            now = asyncio.get_running_loop().time()
            cached = self.esphome_metadata.get(entry)
            if not cached or cached[0] <= now or cached[1] != device.get("sw_version"):
                model = address = None
                try:
                    async with session.get(
                        base + "/api/diagnostics/config_entry/" + quote(entry, safe=""),
                        headers={"Authorization": "Bearer " + self.token},
                        timeout=aiohttp.ClientTimeout(total=3), allow_redirects=False,
                    ) as response:
                        if response.status == 200:
                            payload = await response.json()
                            diagnostics = payload.get("data") or {}
                            info = diagnostics.get("storage_data", {}).get("device_info", {})
                            model = device_chip({"model": info.get("model")})
                            host = diagnostics.get("config", {}).get("data", {}).get("host")
                            if isinstance(host, str):
                                address = str(ipaddress.IPv4Address(host))
                except (aiohttp.ClientError, TimeoutError, ValueError, AttributeError, TypeError):
                    # Metadata is optional; never prevent controls or leak diagnostics.
                    pass
                cached = (now + 60, device.get("sw_version"), model, address)
                self.esphome_metadata[entry] = cached
            if not device_chip(device):
                device["_esphome_model"] = cached[2]
            if cached[3] and not device_ip(device) and sum(entry in entries.get(key, ()) for key in eligible) == 1:
                device["_network_ip"] = cached[3]

    @asynccontextmanager
    async def connect(self):
        if not self.token:
            raise HomeAssistantError("Home Assistant API access is not configured. Rebuild or update the app.")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10), trust_env=False) as session:
                async with session.ws_connect(self.endpoint, heartbeat=30, max_msg_size=16 * 1024 * 1024) as websocket:
                    async with asyncio.timeout(10):
                        if (await websocket.receive_json()).get("type") != "auth_required":
                            raise HomeAssistantError("Unexpected Home Assistant authentication response.")
                        await websocket.send_json({"type": "auth", "access_token": self.token})
                        if (await websocket.receive_json()).get("type") != "auth_ok":
                            raise HomeAssistantError("Home Assistant API authorization failed.")
                    async def enrich(devices, entities, states):
                        await self.enrich(session, devices, entities, states)
                    connection = Connection(websocket, enrich)
                    try:
                        yield connection
                    finally:
                        await connection.close()
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError) as error:
            raise HomeAssistantError("Home Assistant is unavailable or timed out. The panel reconnects by itself.") from error

    async def set_source(self, device_id, mode, *, remember=None):
        """Resolve the current HA select, apply the mode, and verify device state."""
        await self.set_control(device_id, "source", mode, remember=remember)

    async def reset_raw_target(self, device_id):
        async with self.connect() as connection:
            rows = build_inventory(*(await connection.registry_snapshot()))
            row = next((r for r in rows if r["id"] == device_id), None)
            if not row or not row["can_reset_raw_target"]:
                raise HomeAssistantError("The Wi-Fi Raw destination is no longer available for recovery.")
            await self.write_entity(connection, row["fields"]["raw_target"]["entity_id"], "auto")

    async def set_raw_path(self, device_id, mode, target, *, remember=None):
        async with self.connect() as connection:
            rows = build_inventory(*(await connection.registry_snapshot()))
            row = next((r for r in rows if r["id"] == device_id), None)
            if (not row or not row["can_control"] or not row["can_target"] or mode not in row["modes"]
                    or (target != "auto" and (not target or target != mac_address(target)))):
                raise HomeAssistantError("The sensor does not offer this Wi-Fi Raw path.")
            source = row["fields"]["source"]
            address = row["fields"]["raw_target"]
            if (source["value"], row["raw_target"]) == (mode, target):
                return
            writes = [("raw_target", address, target), ("source", source, mode)]
            # Start raw traffic only after confirming its destination.
            if mode != "wifi_raw":
                writes.reverse()
            for role, field, value in writes:
                previous = row["raw_target"] if role == "raw_target" else field["value"]
                if previous == value:
                    continue
                if remember:
                    remember(partial(self.restore_path_field, device_id, role, previous))
                await self.write_entity(connection, field["entity_id"], value)
            states = {s["entity_id"]: s["state"] for s in await connection.command("get_states")}
            if (states.get(source["entity_id"]) != mode
                    or not confirmed_value(address["entity_id"], states.get(address["entity_id"]), target)):
                raise HomeAssistantError("The sensor did not confirm the requested path.")

    async def restore_path_field(self, device_id, role, previous):
        async with self.connect() as connection:
            devices, entities, states = await connection.registry_snapshot()
            row = next((r for r in build_inventory(devices, entities, states) if r["id"] == device_id), None)
            if not row or not row["can_control"] or row["fields"][role]["status"] != "available":
                raise HomeAssistantError("The path control is unavailable for rollback.")
            entity = row["fields"][role]["entity_id"]
            state = next(s for s in states if s["entity_id"] == entity)
            # The outgoing write may have reached the sensor before HA saw its echo.
            # Send the compensation even when the cached value already matches.
            stale_state = state if confirmed_value(entity, state["state"], previous) else None
            await self.write_entity(connection, entity, previous, stale_state=stale_state)

    @staticmethod
    async def call_entity(connection, entity, expected):
        domain = entity.partition(".")[0]
        service, key = {"text": ("set_value", "value"), "select": ("select_option", "option")}[domain]
        await connection.command("call_service", domain=domain, service=service,
                                 target={"entity_id": entity}, service_data={key: expected})

    async def write_entity(self, connection, entity, expected, *, stale_state=None):
        await self.call_entity(connection, entity, expected)
        deadline = asyncio.get_running_loop().time() + self.confirmation_timeout
        while True:
            states = await connection.command("get_states")
            state = next((s for s in states if s["entity_id"] == entity), {})
            if confirmed_value(entity, state.get("state"), expected):
                if stale_state is None or state.get("last_changed") != stale_state.get("last_changed"):
                    return states
            elif state.get("state") not in UNAVAILABLE:
                stale_state = None
            if asyncio.get_running_loop().time() >= deadline:
                raise HomeAssistantError(f"The sensor did not confirm {expected}.")
            await asyncio.sleep(0.25)

    async def change_band(self, node, value):
        """Use a short-lived observer per sensor, subscribed before sending a single write."""
        async with self.connect() as connection:
            await connection.command("subscribe_events", event_type="state_changed")
            devices, entities, snapshot = await connection.registry_snapshot()
            devices = [d for d in devices if d["id"] == node["id"]]
            entities = [e for e in entities if e.get("device_id") == node["id"]]
            tracked = {e["entity_id"] for e in entities}
            states = {s["entity_id"]: s for s in snapshot if s["entity_id"] in tracked}

            def current():
                return next(iter(build_inventory(devices, entities, list(states.values()))), None)

            row = current()
            if (not row or not row["can_control"] or row["platform"] != node["platform"]
                    or not (previous := row["band_control"]) or value not in previous["options"]
                    or previous["value"] != node["band_control"]["value"] or previous.get("result") == "pending"
                    or previous.get("change_id") != node["band_control"].get("change_id")):
                raise HomeAssistantError("Wi-Fi band control changed or became unavailable.")
            if value == previous["value"]:
                return value
            if row["platform"] == "esphome":
                previous = {**previous, "channel": row["fields"]["channel"]["value"]}
            band_id = row["fields"]["wifi_band_mode"]["entity_id"]
            source_id = row["fields"]["source"]["entity_id"]
            channel_id = row["fields"]["channel"].get("entity_id")
            observed = {band_id, source_id, channel_id}
            disconnected = False
            # Ignore events queued while obtaining the snapshot.
            while not connection.events.empty():
                if connection.events.get_nowait() is None:
                    raise HomeAssistantError("Home Assistant connection closed.")
            await self.call_entity(connection, band_id, value)
            # Other entities can return first. Never pair a new channel with the
            # old selection cached before the service call.
            states[band_id] = {**states[band_id], "state": "unknown"}
            while True:
                event = await connection.events.get()
                if event is None:
                    raise HomeAssistantError("Home Assistant connection closed.")
                data = event.get("data", {})
                key = data.get("entity_id")
                if key not in tracked or key not in observed:
                    continue
                new = data.get("new_state") or {}
                old = states.get(key, {})
                if new.get("last_updated") and new["last_updated"] < old.get("last_updated", ""):
                    continue
                states[key] = new or {"entity_id": key}
                if key in (band_id, source_id) and new.get("state") in (None, "unavailable"):
                    disconnected = True
                # wifi_info can lose and reacquire a channel without the API
                # session closing, including when Auto keeps the same band.
                if (row["platform"] == "esphome" and key == channel_id
                        and band_from_channel(old.get("state")) and new.get("state") in UNAVAILABLE):
                    disconnected = True
                if selected := confirmed_band(current(), previous, disconnected):
                    return selected

    async def set_control(self, device_id, key, value, *, remember=None, require_idle=False):
        async with self.connect() as connection:
            devices, entities, states = await connection.registry_snapshot()
            rows = build_inventory(devices, entities, states)
            row = next((row for row in rows if row["id"] == device_id), None)
            if row is None:
                raise HomeAssistantError("Device is no longer available.")
            if not row["can_control"]:
                raise HomeAssistantError(row["reason"])
            if key == "source":
                if value not in row["modes"]:
                    raise HomeAssistantError(f"{row['name']} does not offer {value}.")
            elif not supports_control(row["sensing_controls"], key, value):
                raise HomeAssistantError("This sensor does not currently offer the requested sensing control.")
            entity = row["fields"][key]["entity_id"]
            if key == "calibrate":
                activity = row["fields"]["calibrating"]
                changed = next((s.get("last_changed") for s in states
                                if s["entity_id"] == activity.get("entity_id")), None)
                # A map refresh can race the first event from the sensor. Keep
                # the pre-press idle sample invalid through the confirmation window.
                clock = asyncio.get_running_loop().time
                previous, deadline = self.pending_calibrations.get(device_id, (None, 0))
                fresh_idle = activity["value"] == "off" and changed and previous != changed
                if deadline is None or ((require_idle or clock() < deadline) and not fresh_idle):
                    raise HomeAssistantError("The sensor has not confirmed that calibration has finished.")
                # Reserve before yielding. The sensor may receive the press even
                # if the service call times out before HA replies.
                self.pending_calibrations[device_id] = (changed, None)
                try:
                    await connection.command("call_service", domain="button", service="press",
                                             target={"entity_id": entity}, service_data={})
                finally:
                    self.pending_calibrations[device_id] = (changed, clock() + self.confirmation_timeout)
                return {**row["sensing_controls"], "calibrating": True}
            if row["fields"][key]["value"] == value:
                return row["sensing_controls"]
            if remember:
                remember(partial(self.restore_path_field, device_id, key, row["fields"][key]["value"]))
            states = await self.write_entity(connection, entity, value)
            if key != "source":
                for item in build_inventory(devices, entities, states):
                    if item["id"] == device_id:
                        return item["sensing_controls"]
                raise HomeAssistantError("Device is no longer available.")


class HomeAssistantFeed:
    """One HA subscription and diagnostic timer shared by visible panel clients."""

    def __init__(self, ha):
        self.ha = ha
        self.listeners = set()
        self.task = None
        self.latest = {"devices": [], "error": "Connecting to Home Assistant…"}

    def publish(self, payload):
        self.latest = payload
        for queue in self.listeners:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(payload)

    @contextlib.asynccontextmanager
    async def subscribe(self):
        queue = asyncio.Queue(maxsize=1)
        self.listeners.add(queue)
        queue.put_nowait(self.latest)
        if self.task is None:
            self.task = asyncio.create_task(self.run())
        try:
            yield queue
        finally:
            self.listeners.discard(queue)
            if not self.listeners:
                await self.close()

    async def close(self):
        task, self.task = self.task, None
        self.latest = {"devices": [], "error": "Connecting to Home Assistant…"}
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def run(self):
        while True:
            try:
                async with self.ha.connect() as connection:
                    await self.session(connection)
            except (HomeAssistantError, aiohttp.ClientError, TimeoutError, ValueError, TypeError):
                self.publish({"devices": [], "error": "Home Assistant disconnected. Reconnecting…"})
                await asyncio.sleep(2)

    async def session(self, connection):
        for event_type in ("state_changed", "device_registry_updated", "entity_registry_updated"):
            await connection.command("subscribe_events", event_type=event_type)
        inventory = await connection.inventory()
        devices, entities, state_list = inventory
        states = {state["entity_id"]: state for state in state_list}
        rows = build_inventory(devices, entities, list(states.values()))
        self.publish({"devices": rows})

        async def diagnostics():
            while True:
                started = asyncio.get_running_loop().time()
                failed = False
                for row in rows:
                    if row["can_refresh"]:
                        try:
                            await connection.command("call_service", domain="button", service="press",
                                                     target={"entity_id": row["fields"]["refresh"]["entity_id"]}, service_data={})
                        except HomeAssistantError:
                            failed = True
                if failed:
                    self.publish({"devices": rows, "error": "Diagnostics unavailable."})
                await asyncio.sleep(max(0.1, 1 - (asyncio.get_running_loop().time() - started)))

        refresh = asyncio.create_task(diagnostics())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(connection.events.get(), timeout=1)
                except TimeoutError:
                    if refresh.done():
                        raise HomeAssistantError("Diagnostic connection failed.") from None
                    continue
                if event is None or refresh.done():
                    raise HomeAssistantError("Home Assistant connection closed.")
                if "add" in event:
                    network_addresses(devices, connection.addresses)
                elif event.get("event_type") != "state_changed":
                    # Registry reads happen only at connection and on registry changes.
                    refresh.cancel()
                    await asyncio.gather(refresh, return_exceptions=True)
                    devices, entities, state_list = await connection.inventory()
                    states = {state["entity_id"]: state for state in state_list}
                else:
                    data = event.get("data", {})
                    entity_id = data.get("entity_id")
                    relevant = {field.get("entity_id") for row in rows for field in row["fields"].values()}
                    if entity_id not in relevant:
                        continue
                    state = data.get("new_state")
                    previous = states.get(entity_id, {})
                    # Events queued during the initial snapshot must not roll it back.
                    timestamp = (state or data.get("old_state") or {}).get("last_updated", "")
                    if timestamp < previous.get("last_updated", ""):
                        continue
                    if state is None:
                        states.pop(entity_id, None)
                    else:
                        states[entity_id] = state
                rows = build_inventory(devices, entities, list(states.values()))
                self.publish({"devices": rows})
                if refresh.done():
                    refresh = asyncio.create_task(diagnostics())
        finally:
            refresh.cancel()
            await asyncio.gather(refresh, return_exceptions=True)
