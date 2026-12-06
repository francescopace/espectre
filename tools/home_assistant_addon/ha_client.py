# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""ESPectre controls and metadata through Home Assistant's internal APIs."""

import asyncio
import contextlib
import ipaddress
import math
import re
from contextlib import asynccontextmanager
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
SENSING_OPTIONS = {"detector": ("lightweight", "high_accuracy"), "csi_sample_spacing": ("half_slot", "distinct")}


def supports_control(controls, setting, value):
    if setting == "calibrate":
        return value is None and controls.get("calibrate") and not controls.get("calibrating")
    return setting in SENSING_OPTIONS and value in controls.get(setting, {}).get("options", [])


class HomeAssistantError(RuntimeError):
    """A bounded HA operation failed; messages never include credentials."""


def entity_role(entity):
    """Recognize MQTT IDs and ESPHome's legacy and device-aware IDs."""
    platform = entity.get("platform")
    domain = entity.get("entity_id", "").partition(".")[0]
    unique_id = str(entity.get("unique_id", ""))
    for role, (expected_domain, suffixes) in ENTITY_ROLES.items():
        if domain != expected_domain:
            continue
        if platform == "mqtt" and unique_id.endswith(tuple("_" + suffix for suffix in suffixes)):
            return role
        if platform == "esphome":
            # ESPHome v3: mac/sub-device/domain/name; v1/v2: mac-domain-name.
            match = re.fullmatch(r"[^/]+/\d+/" + domain + r"/(.+)", unique_id)
            legacy = re.fullmatch(r"[0-9a-fA-F:]+-" + domain + r"-(.+?)(?:@\d+)?", unique_id)
            name = (match or legacy).group(1) if (match or legacy) else ""
            if re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") in suffixes:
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
        matches = {addresses[re.sub(r"[^0-9a-f]", "", value.lower())]
                   for kind, value in device.get("connections", []) if kind == "mac"
                   and re.sub(r"[^0-9a-f]", "", value.lower()) in addresses}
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
            options = select_options(entity, states)
            role = "source" if TRAFFIC_SOURCE_MODES <= options else entity_role(entity)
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
                  {"generator", "traffic", "traffic_rx", "accepted", "occupancy", "rssi", "movement"})
                  for key in ("source", "rssi", *ENTITY_ROLES)}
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
            "chip": device_chip(device),
            "fields": fields, "can_control": reason is None, "reason": reason,
            "can_refresh": can_refresh, "modes": modes, "sensing_controls": controls,
        })
    return sorted(result, key=lambda row: (row["name"].casefold(), row["id"]))


class Connection:
    def __init__(self, websocket, enrich=None):
        self.websocket = websocket
        self.enrich = enrich
        self.next_id = 0
        self.pending = {}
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

    async def set_source(self, device_id, mode, *, before_write=None):
        """Resolve the current HA select, apply the mode, and verify device state."""
        await self.set_control(device_id, "source", mode, before_write=before_write)

    async def set_control(self, device_id, key, value, *, before_write=None):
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
                await connection.command("call_service", domain="button", service="press",
                                         target={"entity_id": entity}, service_data={})
                return {**row["sensing_controls"], "calibrating": True}
            if row["fields"][key]["value"] == value:
                return row["sensing_controls"]
            if before_write:
                before_write(row["fields"][key]["value"])
            await connection.command("call_service", domain="select", service="select_option",
                                     target={"entity_id": entity}, service_data={"option": value})
            deadline = asyncio.get_running_loop().time() + self.confirmation_timeout
            while True:
                states = await connection.command("get_states")
                if any(state["entity_id"] == entity and state.get("state") == value for state in states):
                    if key != "source":
                        confirmed = build_inventory(devices, entities, states)
                        for item in confirmed:
                            if item["id"] == device_id:
                                return item["sensing_controls"]
                        raise HomeAssistantError("Device is no longer available.")
                    return
                if asyncio.get_running_loop().time() >= deadline:
                    raise HomeAssistantError(f"{row['name']} did not confirm {value}.")
                await asyncio.sleep(0.25)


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
