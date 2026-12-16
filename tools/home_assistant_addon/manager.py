# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Live sensing topology for the Home Assistant Ingress panel."""

import asyncio
import copy
import hashlib
import ipaddress
import logging
import re
import socket
from pathlib import Path

import aiohttp
import aiooui

if __package__:
    from .espectre_traffic_generator import PORT as DEFAULT_UDP_PORT
    from .map_settings import DEFAULT_GROUP, GROUP_MEMBER, is_group, read_state, write_state
    from .traffic import target_address
    from .network_discovery import consistent_hardware, device_id
    from .ha_client import HomeAssistantError, build_inventory, device_chip, device_ip, discovery_key, registry_values
    from .ha_client import SENSING_OPTIONS, band_from_channel, mac_address, supports_control, wifi_channel
else:
    from espectre_traffic_generator import PORT as DEFAULT_UDP_PORT
    from map_settings import DEFAULT_GROUP, GROUP_MEMBER, is_group, read_state, write_state
    from traffic import target_address
    from network_discovery import consistent_hardware, device_id
    from ha_client import HomeAssistantError, build_inventory, device_chip, device_ip, discovery_key, registry_values
    from ha_client import SENSING_OPTIONS, band_from_channel, mac_address, supports_control, wifi_channel


GENERATOR = "ha"
GENERATOR_MODES = ("icmp-multicast", "icmp-unicast", "udp-multicast", "udp-unicast")
MODES = ("wifi_raw", "ping", "dns", "dns_tcp")
PATH_ERRORS = (ValueError, OSError, aiohttp.ClientError, HomeAssistantError)
MAP_REFRESH_SECONDS = 20
BAND_RECONNECT_SECONDS = 90
# ESPectre answers ping on its multicast group from 3.1. The component built into
# ESPHome 2026.10 bundles SDK 3.0; ESPHome 2026.11 is the first with SDK 3.1 or later.
ESPECTRE_MULTICAST_PING = (3, 1)
ESPHOME_MULTICAST_PING = (2026, 11)


class MapActionError(ValueError):
    """Validation or recovery guidance suitable for the Ingress panel."""

    def __init__(self, message):
        super().__init__(message)
        self.public_message = message


def multicast_ping_requirement(node):
    """Name the firmware a sensor needs for multicast ping, or None when supported or unknown."""
    firmware = str(node.get("firmware") or "")
    if node.get("platform") == "esphome":
        # Adopted configurations build from main and report a placeholder project version.
        if firmware.startswith("0.0.0-main (ESPHome "):
            return None
        if project := re.match(r"(\d+)\.(\d+)\.\S* \(ESPHome ", firmware):
            # HA reports a project version only when the YAML declares a project.
            outdated = node.get("espectre_project") and tuple(map(int, project.groups())) < ESPECTRE_MULTICAST_PING
            return "ESPectre 3.1" if outdated else None
        esphome = re.match(r"(\d{4})\.(\d+)\.", firmware)
        if esphome and tuple(map(int, esphome.groups())) < ESPHOME_MULTICAST_PING:
            return "ESPHome 2026.11"
        return None
    version = re.match(r"(\d+)\.(\d+)\.", firmware)
    if version and tuple(map(int, version.groups())) < ESPECTRE_MULTICAST_PING:
        return "ESPectre 3.1"
    return None


def mac_vendor(value):
    mac = mac_address(value)
    if not mac or int(mac[:2], 16) & 2 or not aiooui.is_loaded():
        return None
    vendor = aiooui.get_vendor(mac)
    # Private entries and shared IEEE allocation blocks do not identify a vendor.
    if vendor and vendor.casefold() not in {"private", "ieee registration authority"}:
        return vendor
    return None


def station_ip(value):
    try:
        addr = ipaddress.IPv4Address(value)
    except (ValueError, TypeError):
        return None
    if addr.is_loopback or addr.is_reserved or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
        return None
    return str(addr)


def arp_cache():
    try:
        lines = Path("/proc/net/arp").read_text().splitlines()[1:]
    except OSError:
        return {}
    result = {}
    for line in lines:
        fields = line.split()
        if len(fields) >= 4 and fields[2] == "0x2" and mac_address(fields[3]):
            result[fields[0]] = mac_address(fields[3])
    return result


async def refresh_neighbor(ip):
    """Ask the kernel to resolve a known endpoint on a directly attached network."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setblocking(False)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_DONTROUTE, 1)
            async with asyncio.timeout(0.8):
                await asyncio.get_running_loop().sock_connect(sock, (ip, 9))
    except OSError:
        pass  # Even a refused TCP connection can populate ARP.


def radio_metadata(attributes):
    bssid = mac_address(attributes.get("bssid") or attributes.get("ap_mac"))
    ssid = attributes.get("ssid")
    band = str(attributes.get("band") or "").lower().replace(" ", "").removesuffix("ghz")
    band = {"2g": "2.4", "5g": "5", "6g": "6"}.get(band, band)
    return {"bssid": bssid, "channel": wifi_channel(attributes.get("channel")),
            "ssid": ssid if isinstance(ssid, str) and ssid else None,
            "band": band + " GHz" if band in {"2.4", "5", "6"} else None}


def conflicting_association(sensor, tracker):
    """A tracker can still report the old AP after the sensor roams."""
    return any(sensor.get(k) and tracker.get(k) and sensor[k] != tracker[k] for k in ("bssid", "channel"))


def station_associations(states):
    """Some routers expose stations in tracker attributes without creating registry devices."""
    stations = {}
    for state in states:
        if state.get("state") in {"unavailable", "unknown", "not_home"}:
            continue
        attributes = state.get("attributes", {})
        if not state["entity_id"].startswith("device_tracker."):
            continue
        mac = mac_address(attributes.get("mac") or attributes.get("mac_address"))
        if mac:
            stations.setdefault(mac, {}).update({k: v for k, v in radio_metadata(attributes).items() if v})
    return stations


def mqtt_device_ids(device):
    return {parsed for value in registry_values(device, "identifiers", "mqtt") if (parsed := device_id(value))}


def discovery_keys(device):
    keys = mqtt_device_ids(device)
    keys.update(key for value in registry_values(device, "identifiers") if (key := discovery_key(value)))
    keys.update(key for value in registry_values(device, "connections", "mac", "upnp") if (key := discovery_key(value)))
    return keys


def multicast_group(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        return None
    return str(address) if address.is_multicast else None


def registry_devices(inventory):
    devices, entities, states = inventory
    sensors = {r["id"]: r for r in build_inventory(*inventory)}
    owners = {e["entity_id"]: e.get("device_id") for e in entities}
    tracker_ips, tracker_macs = {}, {}
    wifi = {}
    unavailable, available = set(), set()
    for state in states:
        owner = owners.get(state["entity_id"])
        if state.get("state") == "unavailable":
            unavailable.add(owner)
            continue
        available.add(owner)
        if state.get("state") in {"unknown", "not_home"}:
            continue
        attrs = state.get("attributes", {})
        if owner and state["entity_id"].startswith("device_tracker."):
            ip = station_ip(attrs.get("ip") or attrs.get("ip_address"))
            mac = mac_address(attrs.get("mac") or attrs.get("mac_address"))
            if ip:
                tracker_ips.setdefault(owner, set()).add(ip)
            if mac:
                tracker_macs.setdefault(owner, set()).add(mac)
        radio = radio_metadata(attrs)
        if radio["bssid"] or radio["ssid"] or state["entity_id"].startswith("device_tracker."):
            wifi.setdefault(owner, {}).update({k: v for k, v in radio.items() if v})
    nodes = []
    for device in devices:
        key = device["id"]
        row = sensors.get(key)
        addresses = {mac_address(value) for value in registry_values(device, "connections", "mac")}
        addresses.discard(None)
        addresses = addresses or tracker_macs.get(key, set())
        mac = next(iter(addresses)) if len(addresses) == 1 else None
        if row and not mac:
            ids = {mac_address(value) for value in registry_values(device, "identifiers", "esphome")}
            ids.discard(None)
            mac = next(iter(ids)) if len(ids) == 1 else None
        ips = tracker_ips.get(key, set())
        ip = station_ip(device_ip(device)) or (next(iter(ips)) if len(ips) == 1 else None)
        if not row and (device.get("disabled_by") or device.get("entry_type") == "service"):
            continue
        radio = {**device.get("_wifi", {}), **wifi.get(key, {})}
        if row:
            row["group"] = multicast_group(row["fields"]["group"]["value"])
            port = row["fields"]["udp_port"]["value"]
            if port is not None and port.is_integer() and 1 <= port <= 65535:
                row["udp_port"] = int(port)
            entity_radio = radio_metadata({key: row["fields"][key]["value"] for key in ("channel", "ssid", "bssid")})
            if conflicting_association(entity_radio, radio):
                radio.clear()
            radio.update({k: v for k, v in entity_radio.items() if v})
            if control := row.get("band_control"):
                radio.update({k: v for k, v in radio_metadata(control).items() if v})
            radio["band"] = band_from_channel(radio.get("channel")) or radio.get("band")
        nodes.append({**(row or {}), "id": key, "kind": "sensor" if row else "device",
                      "name": device.get("name_by_user") or device.get("name") or key,
                      "mac": mac, "ip_address": ip, "bssid": radio.get("bssid"),
                      "channel": radio.get("channel"), "ssid": radio.get("ssid"), "band": radio.get("band"),
                      "ha_device_id": key, "unavailable": key in unavailable and key not in available,
                      "firmware": device.get("sw_version"),
                      # HA splits the ESPHome project name into manufacturer and model.
                      "espectre_project": (device.get("manufacturer"), device.get("model")) == ("francescopace", "espectre")})
    # Native MQTT identifies the station with the firmware's v1 device ID.
    # Match it against a known station MAC even before DHCP or mDNS has answered.
    macs_by_identity = {
        hashlib.sha256(b"espectre-device-id-v1" + bytes.fromhex(mac.replace(":", ""))).hexdigest()[:16]: mac
        for mac in {node["mac"] for node in nodes if node["mac"]}
    }
    registry = {device["id"]: device for device in devices}
    for node in nodes:
        if node.get("platform") == "mqtt" and not node["mac"]:
            ids = mqtt_device_ids(registry[node["id"]])
            if len(ids) == 1:
                node["mac"] = macs_by_identity.get(next(iter(ids)))
    return active_sensor_nodes(nodes)


def active_sensor_nodes(nodes):
    """Use one HA control owner per station, before creating APs and paths."""
    stations = {}
    endpoints = []
    for node in nodes:
        if node["kind"] == "sensor" and node["mac"]:
            stations.setdefault(node["mac"], []).append(node)
        else:
            endpoints.append(node)
    for group in stations.values():
        active = min(group, key=lambda n: (not n["can_control"], not n["can_reset_raw_target"],
                                           n["fields"]["source"]["status"] != "available", n["unavailable"], n["id"]))
        endpoints.append({**active, "registry_aliases": sorted(n["id"] for n in group)})
    return endpoints


def hardware_subtitle(model, maker):
    return f"{model} by {maker}" if model and maker else model or maker


def unique_devices(devices, placed):
    """Group transitively by current IPv4 or station MAC, keeping all placement IDs."""
    parents = list(range(len(devices)))
    seen = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, node in enumerate(devices):
        for address in (node.get("mac"), node.get("ip_address")):
            if address:
                parents[root(index)] = root(seen.setdefault(address, index))
    groups = {}
    for index, node in enumerate(devices):
        groups.setdefault(root(index), []).append(node)

    result = []
    for group in groups.values():
        group.sort(key=lambda n: (n.get("origin") == "mdns", n["kind"] == "manual",
                                  n["id"] not in placed, n["id"]))
        primary = group[0].copy()
        primary["aliases"] = [n["id"] for n in group]
        primary["station_macs"] = sorted({n["mac"] for n in group if n.get("mac")})
        for field in ("mac", "ip_address", "channel", "ssid", "bssid", "band", "ap", "subtitle"):
            if not primary.get(field):
                values = {n[field] for n in group if n.get(field)}
                if len(values) == 1:
                    primary[field] = values.pop()
        result.append(primary)
    return result


def apply_native_snapshot(node, snapshot):
    """Fill gaps in HA's view. Only HA's available entities grant write access."""
    device, wifi = snapshot.get("device", {}), snapshot.get("wifi", {})
    sensing = snapshot.get("sensing", {})
    node["firmware"] = node.get("firmware") or device.get("firmware")
    if not node.get("chip") or node["chip"] == "ESP32":
        node["chip"] = device_chip({"model": device.get("chip")}) or node.get("chip")
    uptime = snapshot.get("health", {}).get("uptime_s")
    if node.get("uptime") is None and type(uptime) is int and uptime >= 0:
        node["last_reported_uptime"] = uptime
    if wifi.get("connected") is True:
        radio = radio_metadata(wifi)
        if not (node.get("bssid") and radio["bssid"] and node["bssid"] != radio["bssid"]):
            node.update({k: v for k, v in radio.items() if v and not node.get(k)})
        rssi = wifi.get("rssi_dbm")
        if type(rssi) is int and -127 <= rssi <= 0 and node["fields"]["rssi"]["value"] is None:
            node["mqtt_rssi"] = rssi
    target = sensing.get("traffic_generator_target_mac")
    if not node["raw_target"]:
        node["raw_target"] = "auto" if target == "auto" else mac_address(target)
    mode = sensing.get("traffic_generator_mode")
    if not node["fields"]["source"]["value"] and mode in (*MODES, "external"):
        node["mode"] = mode
    controls = node["sensing_controls"]
    for key, options in SENSING_OPTIONS.items():
        if key not in controls and sensing.get(key) in options:
            controls[key] = {"value": sensing[key], "options": []}
    if node["fields"]["calibrating"]["value"] is None:
        controls["calibrating"] = sensing.get("calibrating") is True
    port = sensing.get("csi_traffic_udp_port")
    if not node.get("udp_port") and type(port) is int and 0 < port <= 65535:
        node["udp_port"] = port
    if not node.get("group"):
        node["group"] = multicast_group(sensing.get("csi_traffic_multicast_group"))


def incompatible_channels(source, peer):
    # Non-ESP peers can report an explicit 6 GHz band with overlapping channel numbers.
    first = source.get("band") or band_from_channel(source.get("channel"))
    second = peer.get("band") or band_from_channel(peer.get("channel"))
    return bool((first and second and first != second) or (
        source.get("channel") and peer.get("channel") and source["channel"] != peer["channel"]))


def route_options(source, peer):
    if not source.get("can_control") or source is peer:
        return []
    modes = source["modes"]
    if peer["id"] == GENERATOR:
        return ["external"] if "external" in modes else []
    raw = "wifi_raw" in modes and source.get("chip") != "ESP32-C6"
    if peer["kind"] == "ap":
        if source["ap"] != peer["id"]:
            return []
        raw_to_ap = raw and (source.get("can_target") or source.get("raw_target") == "auto")
        return [mode for mode in MODES if mode in modes and (mode != "wifi_raw" or raw_to_ap)]
    if not raw or not source.get("can_target") or not peer.get("mac") or incompatible_channels(source, peer):
        return []
    if peer["kind"] == "sensor" and (not peer["can_control"] or "external" not in peer["modes"]):
        return []
    return ["wifi_raw"]


class Manager:
    def __init__(self, ha, generator, path=None, *, discovery=None):
        self.discovery = discovery
        self.map_inputs = ([], [], {}, {}, None)
        self.latest_map = None
        self.refresh_task = None
        self.refresh_until = 0
        self.map_ready = asyncio.Event()
        self.full_map_ready = asyncio.Event()
        self.refresh_lock = asyncio.Lock()
        self.refresh_requested = asyncio.Event()
        self.band_tasks = {}
        self.band_changes = {}
        self.sensing_revision = 0
        self.meross_radio = {}
        self.ha = ha
        self.generator = generator
        self.path = path
        self.address_path = path.with_name("device-addresses.json") if path else None
        self.known_addresses = {}
        if self.address_path and self.address_path.is_file():
            self.known_addresses = read_state(self.address_path)
        self.probe_after = {}
        self.probe_limit = asyncio.Semaphore(12)
        self.state = {"placed": [], "manual": {}, "generator": None}
        if path and path.is_file():
            self.state.update(read_state(path))
        self.group = self.state.get("multicast_group", DEFAULT_GROUP)
        previous = self.state["generator"]
        if previous:
            self.configure(previous["protocol"], previous["targets"])

    def save(self, state):
        if self.path:
            write_state(self.path, state)
        self.state = state

    def configure(self, protocol, targets):
        self.generator.protocol = protocol
        self.generator.targets = list(targets)
        self.generator.sent_by_target = dict.fromkeys(targets, 0)
        self.generator.errors_by_target = dict.fromkeys(targets, 0)

    async def read_meross_radio(self, connection, device, uuid):
        now = asyncio.get_running_loop().time()
        cached = self.meross_radio.get(uuid)
        if not cached or now >= cached[0]:
            radio = {}
            try:
                async with asyncio.timeout(3):
                    result = await connection.command(
                        "call_service", domain="meross_lan", service="request", return_response=True,
                        service_data={"device_id": uuid, "method": "GET", "namespace": "Appliance.System.Debug",
                                      "payload": '{"debug":{}}'})
                network = result["response"]["response"]["payload"]["debug"]["network"]
                radio = {k: v for k, v in radio_metadata(network).items() if v}
            except (HomeAssistantError, TimeoutError, KeyError, TypeError, AttributeError):
                pass  # The device may be offline or may not implement Wi-Fi diagnostics.
            self.meross_radio[uuid] = cached = (now + 60, radio)
        device["_wifi"] = cached[1]

    async def probe_neighbor(self, ip):
        async with self.probe_limit:
            await refresh_neighbor(ip)

    async def map_view(self):
        # Visible panels poll every 20 seconds. Allow a missed poll from any client.
        self.refresh_until = asyncio.get_running_loop().time() + 2 * MAP_REFRESH_SECONDS
        if self.refresh_task is None:
            self.refresh_task = asyncio.create_task(self.refresh_maps())
        await self.map_ready.wait()
        return self.with_band_changes()

    def with_band_changes(self):
        """Keep a pending device visible even when HA temporarily drops its entities."""
        if not self.band_changes:
            return self.latest_map
        now = asyncio.get_running_loop().time()
        nodes = {n["id"]: n for n in self.latest_map["nodes"]}
        for key, change in list(self.band_changes.items()):
            pending = key in self.band_tasks
            if not pending and now >= change["expires"]:
                del self.band_changes[key]
                continue
            saved = change["node"]
            node = nodes.get(key)
            if not node or node["kind"] != "sensor":
                node = {**saved, "unavailable": True, "can_control": False}
            status = {"status": change["status"], "requested": change["requested"]}
            if pending:
                node = {**node, "can_control": False, "can_reset_raw_target": False,
                        "band_control": saved["band_control"]}
            elif "selected" in change:
                status["selected"] = change["selected"]
            nodes[key] = {**node, "band_change": status}
        return {**self.latest_map, "nodes": list(nodes.values())}

    async def watch_band(self, change):
        node = change["node"]
        try:
            async with asyncio.timeout(BAND_RECONNECT_SECONDS):
                change["selected"] = await self.ha.change_band(node, change["requested"])
                change["status"] = "reconnected"
        except TimeoutError:
            change["status"] = "timeout"
        except HomeAssistantError:
            change["status"] = "unconfirmed"
        finally:
            change["expires"] = asyncio.get_running_loop().time() + 120
            self.band_tasks.pop(node["id"], None)
            # Invalidate any snapshot collected before the new association.
            self.sensing_revision += 1
            if self.latest_map is not None:
                self.latest_map = {**self.latest_map, "enriching": True}
            self.refresh_requested.set()

    async def refresh_maps(self):
        while True:
            try:
                self.refresh_requested.clear()
                quick = self.latest_map is None
                state = self.state
                revision = self.sensing_revision
                inputs = await self.collect(quick=quick)
                # Network I/O stays outside the lock. A read started before an
                # edit may contain the old sender mode even after confirmation.
                async with self.refresh_lock:
                    if state is not self.state or revision != self.sensing_revision:
                        continue
                    if inputs[-1] and self.latest_map:
                        self.latest_map = {**self.latest_map, "enriching": False, "inventory_error": inputs[-1]}
                    else:
                        self.map_inputs = inputs
                        self.latest_map = {**self.build_map(*inputs), "enriching": quick}
                    self.map_ready.set()
                if quick:
                    continue
                self.full_map_ready.set()
            except Exception:
                logging.exception("Could not refresh the sensing map")
                if self.latest_map is None:
                    self.latest_map = self.build_map([], [], {}, {}, None)
                self.latest_map = {**self.latest_map, "enriching": False,
                                   "inventory_error": "Could not refresh the sensing map. Retrying…"}
                self.map_ready.set()
                self.full_map_ready.set()
            try:
                await asyncio.wait_for(self.refresh_requested.wait(), MAP_REFRESH_SECONDS)
            except TimeoutError:
                pass
            async with self.refresh_lock:
                if asyncio.get_running_loop().time() >= self.refresh_until:
                    self.latest_map = None
                    self.map_inputs = ([], [], {}, {}, None)
                    self.map_ready.clear()
                    self.full_map_ready.clear()
                    self.refresh_task = None
                    return

    async def edit_map(self, payload):
        view = await self.map_view()
        action = payload.get("action") if isinstance(payload, dict) else None
        if view.get("enriching"):
            # The preview can lack sensor IPs, traffic settings, and existing raw receivers.
            missing_receiver = action in ("path", "detach", "remove") and any(
                n.get("mode") == "wifi_raw" and not n.get("raw_target") for n in view["nodes"])
            edits_generator = action in ("generator", "add_ip", "remove_ip", "detach")
            if action == "path":
                # Either endpoint can replace a recipient still listed by its imported IP.
                endpoints = (payload.get("id"), payload.get("peer"))
                edits_generator = GENERATOR in endpoints or any(
                    member in endpoints or member.startswith("ip:") for member in view["members"])
            if edits_generator or missing_receiver:
                await self.full_map_ready.wait()
        async with self.refresh_lock:
            if isinstance(payload, dict) and any(
                    isinstance(payload.get(key), str) and payload[key] in self.band_tasks for key in ("id", "peer")):
                raise MapActionError("This sensor is reconnecting. Wait before changing its settings.")
            if action in ("reset_raw_target", "sensing"):
                if action == "sensing":
                    await self.edit_sensing(payload)
                else:
                    await self.reset_raw_target(payload)
                self.sensing_revision += 1
                self.latest_map = {**self.latest_map, **self.build_map(*self.map_inputs)}
                return self.with_band_changes()
            if self.latest_map["inventory_error"] and action in ("path", "detach", "remove"):
                raise MapActionError(self.latest_map["inventory_error"])
            changes = await self.apply(payload, self.latest_map)
            for node in self.map_inputs[1]:
                if changes and node["id"] in changes:
                    mode, target = changes[node["id"]]
                    node["mode"] = mode
                    node["fields"]["source"]["value"] = mode
                    if target is not None:
                        node["raw_target"] = target
                        node["fields"]["raw_target"]["value"] = target
            self.latest_map = {**self.build_map(*self.map_inputs),
                               "enriching": self.latest_map.get("enriching", False),
                               "inventory_error": self.latest_map["inventory_error"]}
            return self.with_band_changes()

    async def edit_sensing(self, payload):
        setting, value = payload.get("setting"), payload.get("value")
        expected = {"action", "id", "setting"} if setting == "calibrate" else {"action", "id", "setting", "value"}
        if set(payload) != expected or not all(isinstance(v, str) for v in payload.values()):
            raise MapActionError("Invalid sensing control.")
        node = next((n for n in self.map_inputs[1] if n["id"] == payload["id"] and n["kind"] == "sensor"), None)
        if not node or not node["can_control"] or self.latest_map["inventory_error"]:
            raise MapActionError("Sensor unavailable.")
        if setting == "wifi_band_mode":
            control = node.get("band_control")
            if not control or value not in control["options"] or control.get("result") == "pending":
                raise MapActionError("Wi-Fi band selection is unavailable.")
            if value != control["value"]:
                change = {"node": dict(node), "requested": value, "status": "reconnecting"}
                self.band_changes[node["id"]] = change
                self.band_tasks[node["id"]] = asyncio.create_task(self.watch_band(change))
            return
        controls = node["sensing_controls"]
        if setting == "calibrate" and controls.get("calibrate") and controls.get("calibrating"):
            # A live sample can finish calibration before the next map refresh.
            # Only a fresh, explicit idle state can override the cached busy flag.
            node["sensing_controls"] = await self.ha.set_control(node["id"], setting, value, require_idle=True)
            return
        if not supports_control(controls, setting, value):
            raise MapActionError("This sensor does not currently offer the requested sensing control.")
        node["sensing_controls"] = await self.ha.set_control(node["id"], setting, value)

    async def reset_raw_target(self, payload):
        node = next((n for n in self.map_inputs[1] if n["id"] == payload.get("id")), None)
        if (set(payload) != {"action", "id"} or self.latest_map["inventory_error"] or not node
                or not node.get("can_reset_raw_target") or node.get("chip") == "ESP32-C6"):
            raise MapActionError("Wi-Fi Raw destination recovery is unavailable.")
        await self.ha.reset_raw_target(node["id"])
        node["raw_target"] = node["fields"]["raw_target"]["value"] = "auto"
        node["can_reset_raw_target"] = False

    async def close(self):
        tasks = list(self.band_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.refresh_task:
            self.refresh_task.cancel()
            await asyncio.gather(self.refresh_task, return_exceptions=True)
            self.refresh_task = None

    async def enrich_inventory(self, connection, inventory):
        wanted = set().union(*(discovery_keys(d) for d in inventory[0]
                               if not d.get("disabled_by") and d.get("entry_type") != "service"
                               and not station_ip(device_ip(d))))
        matches, hardware = await connection.discovery_snapshot(wanted) if wanted or self.discovery else ({}, {})
        await asyncio.gather(*(self.read_meross_radio(connection, d, uuid)
            for d in inventory[0] if d["id"] in self.state["placed"]
            for uuid in registry_values(d, "identifiers", "meross_lan")
            if re.fullmatch(r"[a-fA-F0-9]{32}", uuid)))

        native = {r["id"] for r in build_inventory(*inventory) if r["platform"] == "mqtt"}

        async def read_native(device, identity):
            device["_native_snapshot"] = await connection.native_snapshot(device["id"], identity)

        await asyncio.gather(*(read_native(device, next(iter(ids))) for device in inventory[0]
                               if device["id"] in native and len(ids := mqtt_device_ids(device)) == 1))
        return matches, hardware

    async def topology(self):
        return self.build_map(*await self.collect())

    async def read_inventory(self, quick):
        matches, hardware = {}, {}
        try:
            async with self.ha.connect() as connection:
                if quick:
                    inventory = await connection.registry_snapshot()
                else:
                    inventory = await connection.inventory()
                    matches, hardware = await self.enrich_inventory(connection, inventory)
            inventory_error = None
        except HomeAssistantError as error:
            inventory, inventory_error = ([], [], []), str(error)
        return inventory, inventory_error, matches, hardware

    async def collect(self, *, quick=False):
        if self.discovery and not quick:
            (inventory, inventory_error, matches, hardware), found = await asyncio.gather(
                self.read_inventory(quick), self.discovery.devices_on_network())
        else:
            inventory, inventory_error, matches, hardware = await self.read_inventory(quick)
            found = []
        if found or self.state.get("mdns"):
            await aiooui.async_load()
        for record in found:
            if record.get("device_id") and (ip := station_ip(record.get("ip_address"))):
                matches.setdefault(record["device_id"], set()).add(ip)
        for device in inventory[0]:
            if station_ip(device_ip(device)):
                continue
            ips = {ip for key in discovery_keys(device) for addr in matches.get(key, ()) if (ip := station_ip(addr))}
            if len(ips) == 1:
                device["_network_ip"] = ips.pop()
        nodes = registry_devices(inventory)
        for record in found:
            if ip := station_ip(record.get("ip_address")):
                model, maker = consistent_hardware(hardware.get(ip, []))
                mdns_model, mdns_maker = record.get("model"), record.get("manufacturer")
                if any(a and b and a.casefold() != b.casefold()
                       for a, b in ((mdns_model, model), (mdns_maker, maker))):
                    model, maker = mdns_model, mdns_maker
                subtitle = hardware_subtitle(mdns_model or model, mdns_maker or maker)
                nodes.append({**record, "subtitle": subtitle or record["subtitle"], "origin": "mdns",
                              "kind": "device", "mac": None, "bssid": None})
        neighbors = arp_cache()
        now = asyncio.get_running_loop().time()
        self.probe_after = {ip: until for ip, until in self.probe_after.items() if until > now}
        missing = {n["ip_address"] for n in nodes if n["ip_address"] and not n["mac"]
                   and n["ip_address"] not in neighbors and n["ip_address"] not in self.probe_after}
        if missing and not quick:
            self.probe_after.update(dict.fromkeys(missing, now + 60))
            await asyncio.gather(*(self.probe_neighbor(ip) for ip in missing))
            neighbors = arp_cache()
        ips_by_mac = {}
        for ip, mac in neighbors.items():
            if station_ip(ip):
                ips_by_mac.setdefault(mac, []).append(ip)
        stations = station_associations(inventory[2])
        known = self.known_addresses.copy()
        for node in nodes:
            key, ip = node["id"], node["ip_address"]
            previous = known.get(key, {})
            mac = node["mac"] or neighbors.get(ip)
            if mac and ip and (node.get("origin") != "mdns" or key in self.state["placed"]):
                if neighbors.get(ip, mac) == mac:
                    known[key] = {"mac": mac, "ip": ip}
                else:
                    known.pop(key, None)
            elif node["kind"] == "device" and previous:
                if (mac and mac != previous["mac"]) or (ip and ip != previous["ip"]):
                    known.pop(key, None)
                elif neighbors.get(previous["ip"], previous["mac"]) == previous["mac"]:
                    mac = mac or previous["mac"]
                    if not ip:
                        node["last_ip"] = previous["ip"]
            node["mac"] = mac
            if not node["ip_address"]:
                addresses = ips_by_mac.get(node["mac"], [])
                if len(addresses) == 1:
                    node["ip_address"] = addresses[0]
            radio = stations.get(node["mac"], {})
            if node["kind"] == "sensor" and conflicting_association(node, radio):
                continue
            for key in ("channel", "bssid", "ssid", "band"):
                node[key] = node.get(key) or radio.get(key)
        if known != self.known_addresses:
            if self.address_path:
                write_state(self.address_path, known)
            self.known_addresses = known
        snapshots = {d["id"]: d["_native_snapshot"] for d in inventory[0] if d.get("_native_snapshot")}
        for node in nodes:
            if node["kind"] == "sensor" and node["id"] in snapshots:
                apply_native_snapshot(node, snapshots[node["id"]])
        return inventory[0], nodes, stations, ips_by_mac, inventory_error

    def build_map(self, devices, nodes, stations, ips_by_mac, inventory_error):
        nodes = [dict(n) for n in nodes]
        sensors = [n for n in nodes if n["kind"] == "sensor"]
        aps = {}
        for n in sensors:
            n["mode"] = n.get("mode") or n["fields"]["source"]["value"]
            n["ap"] = "ap:" + (n["bssid"] or n["id"])
            aps[n["ap"]] = {"id": n["ap"], "kind": "ap", "name": n.get("ssid") or ("Access point" if n["bssid"] else "AP of " + n["name"]),
                            "mac": n["bssid"], "ssid": n.get("ssid"), "band": n.get("band"), "channel": n["channel"]}
        for n in nodes:
            if n["kind"] == "device" and n["bssid"]:
                n["ap"] = "ap:" + n["bssid"]
                ap = aps.get(n["ap"])
                if ap:
                    for key in ("channel", "ssid", "band"):
                        n[key] = n.get(key) or ap.get(key)
        by_mac = {mac: dict(radio) for mac, radio in stations.items()}
        for n in nodes:
            if n["mac"]:
                by_mac.setdefault(n["mac"], {}).update({k: v for k, v in n.items() if v is not None})
        for key, manual in self.state["manual"].items():
            metadata = by_mac.get(manual["mac"], {})
            ips = ips_by_mac.get(manual["mac"], [])
            nodes.append({**{k: metadata.get(k) for k in ("channel", "bssid", "ssid", "band")},
                          **manual, "ip_address": manual.get("ip_address") or metadata.get("ip_address")
                          or (ips[0] if len(ips) == 1 else None), "ap": "ap:" + metadata["bssid"] if metadata.get("bssid") else None,
                          "id": key, "kind": "manual"})
        live_ids = {n["id"] for n in nodes}
        for key, saved in self.state.get("mdns", {}).items():
            if key not in live_ids:
                previous = self.known_addresses.get(key, {})
                nodes.append({**saved, "id": key, "kind": "device", "origin": "mdns", "unavailable": True,
                              "mac": previous.get("mac") or saved.get("mac"), "ip_address": None,
                              "last_ip": previous.get("ip") or saved.get("last_ip")})
        ha = {"id": GENERATOR, "kind": "ha", "name": "Home Assistant"}
        placed = set(self.state["placed"])
        endpoints = unique_devices([n for n in nodes if n["kind"] != "sensor"], placed)
        for node in endpoints:
            if (node.get("origin") == "mdns" and len(node["station_macs"]) == 1
                    and node.get("subtitle") == node["id"].removeprefix("mdns:")):
                node["subtitle"] = mac_vendor(node.get("mac")) or node["subtitle"]
        built_in_addresses = {address for n in [*sensors, *aps.values()]
                              for address in (n.get("ip_address"), n.get("mac")) if address}
        endpoints = [n for n in endpoints if not built_in_addresses.intersection((n.get("mac"), n.get("ip_address")))]
        nodes = [*sensors, *endpoints]
        visible = [ha, *aps.values(), *sensors, *(n for n in endpoints if placed.intersection(n["aliases"]))]
        peers = {n["mac"]: n for n in visible if n.get("mac")}
        for n in visible:
            for mac in n.get("station_macs", []):
                peers.setdefault(mac, n)
        targets = self.generator.targets
        managed = self.state["generator"]
        group = next((t for t in targets if ipaddress.IPv4Address(t).is_multicast), None)
        raw_receivers = {n.get("raw_target") for n in sensors if n.get("mode") == "wifi_raw"} - {None, "auto"}
        members = managed["members"] if managed else [
            n["id"] for n in sensors if n.get("mode") == "external" and n["mac"] not in raw_receivers and
            (n["ip_address"] in targets or (group and group == n.get("group")))]
        # Match an imported address only when HA identifies one sensor.
        # Keep a literal endpoint when discovery is unavailable or ambiguous.
        member_ips = (managed or {}).get("member_ips", {})
        resolved = []
        sensor_ids = {n["id"] for n in sensors}
        active_ids = {alias: n["id"] for n in sensors for alias in n.get("registry_aliases", [])}
        for member in members:
            ip = member_ips.get(member)
            member = active_ids.get(member, member)
            if member == GROUP_MEMBER:
                ip = self.group
            elif member.startswith("ip:"):
                ip = member.removeprefix("ip:")
                matches = [n for n in sensors if n.get("ip_address") == ip]
                if len(matches) == 1:
                    member = matches[0]["id"]
            if member not in sensor_ids:
                visible.append({"id": member, "kind": "address", "name": ip or member, "ip_address": ip})
            if member not in resolved:
                resolved.append(member)
        registry_by_mac = {}
        device_subtitles = {}
        addon_devices = {}
        for device in devices:
            model = (device.get("model") or "").strip()
            maker = (device.get("manufacturer") or "").strip()
            device_subtitles[device["id"]] = hardware_subtitle(model, maker)
            for value in registry_values(device, "connections", "mac"):
                if mac := mac_address(value):
                    registry_by_mac.setdefault(mac, set()).add(device["id"])
            for value in registry_values(device, "identifiers", "hassio"):
                if value.endswith("_espectre_traffic_generator"):
                    addon_devices[value] = device["id"]
        ha["addon_devices"] = addon_devices
        for n in nodes:
            if n.get("ha_device_id") and n["kind"] == "device":
                n["subtitle"] = device_subtitles.get(n["id"]) or n.get("subtitle")
        for n in visible:
            if n["kind"] in {"ap", "manual"}:
                matches = registry_by_mac.get(n.get("mac"), set())
            elif n["kind"] == "address":
                matches = {d["id"] for d in nodes if d["kind"] in {"sensor", "device"}
                           and n.get("ip_address") and d.get("ip_address") == n["ip_address"]}
            else:
                continue
            if len(matches) == 1:
                n["ha_device_id"] = next(iter(matches))
                if n["kind"] in {"manual", "address"}:
                    n["subtitle"] = device_subtitles.get(n["ha_device_id"])
        members = resolved
        edges = [{"from": GENERATOR, "to": n["id"], "mode": self.generator.protocol}
                 for n in visible if n["kind"] == "address"]
        for n in sensors:
            mode = n["mode"]
            if mode == "external":
                if n["id"] in members and n["mac"] not in raw_receivers:
                    edges.append({"from": GENERATOR, "to": n["id"], "via": n["ap"], "mode": self.generator.protocol})
            elif mode in MODES:
                target = n["ap"]
                if mode == "wifi_raw":
                    mac = n.get("raw_target")
                    if not mac:
                        continue
                    if mac != "auto":
                        target = peers.get(mac, {}).get("id")
                if target:
                    edge = {"from": n["id"], "to": target, "mode": mode}
                    if mode == "wifi_raw" and mac != "auto" and incompatible_channels(n, peers[mac]):
                        edge["channel_mismatch"] = True
                    edges.append(edge)
        choices = {n["id"]: {p["id"]: modes for p in visible if (modes := route_options(n, p))}
                   for n in sensors}
        return {"nodes": visible, "inventory": [n for n in nodes if n["kind"] != "sensor"],
                "edges": edges, "choices": choices, "members": members, "inventory_error": inventory_error,
                "routing_choice_pending": self.state.get("routing_choice_pending", False),
                "multicast_group": self.group, "mixed_unicast": (managed or {}).get("mixed_unicast", []),
                "generator_mode": managed["mode"] if managed else self.generator.protocol + ("-multicast" if group else "-unicast")}

    async def change_mode(self, n, mode, target=None, *, remember=None):
        if target is None:
            await self.ha.set_source(n["id"], mode, remember=remember)
            return
        await self.ha.set_raw_path(n["id"], mode, target, remember=remember)

    async def apply(self, payload, topo=None):
        if not isinstance(payload, dict) or not all(isinstance(v, str) for v in payload.values()):
            raise MapActionError("Expected a map action.")
        action = payload.get("action")
        fields = {"add": {"id"}, "remove": {"id"}, "manual": {"name", "address"},
                  "add_ip": {"address"}, "remove_ip": {"id"}, "initial_routing": {"choice"},
                  "path": {"id", "peer", "mode"}, "generator": {"generator_mode"}, "detach": {"id", "peer"}}
        if action not in fields or set(payload) - {"action"} - fields[action]:
            raise MapActionError("Invalid map action.")
        if topo is None:
            topo = await self.topology()
        nodes = {n["id"]: n for n in [*topo["inventory"], *topo["nodes"]]}
        state = copy.deepcopy(self.state)
        key = payload.get("id")
        if action == "manual":
            name, address = payload.get("name", "").strip(), payload.get("address", "").strip()
            ip = station_ip(address)
            mac = arp_cache().get(ip) if ip else mac_address(address)
            if ip and not mac:
                await self.probe_neighbor(ip)
                mac = arp_cache().get(ip)
            if not mac or not 1 <= len(name) <= 64:
                raise MapActionError("Enter a name and a unicast MAC, or a local IPv4 address in the ARP cache.")
            if any(n.get("mac") == mac for n in nodes.values()):
                raise MapActionError("This MAC already belongs to a device in the inventory.")
            key = "manual:" + mac
            state["manual"][key] = {"name": name, "mac": mac, "ip_address": ip}
            state["placed"].append(key)
        elif action in {"add", "remove"}:
            if nodes.get(key, {}).get("kind") not in {"device", "manual"}:
                raise MapActionError("Choose a device from the inventory.")
            if action == "remove":
                aliases = nodes[key].get("aliases", [key])
                state["placed"] = [i for i in state["placed"] if i not in aliases]
                for alias in aliases:
                    state["manual"].pop(alias, None)
                    state.get("mdns", {}).pop(alias, None)
                changes = {e["from"]: ("ping", None) for e in topo["edges"] if e["to"] == key}
                await self.commit(state, nodes, changes)
                return changes
            if key not in state["placed"]:
                state["placed"].append(key)
                if nodes[key].get("origin") == "mdns":
                    n = nodes[key]
                    state.setdefault("mdns", {})[key] = {"name": n["name"], "mac": n.get("mac"),
                                                          "subtitle": n.get("subtitle"), "last_ip": n.get("ip_address")}
        else:
            return await self.apply_path(payload, topo, nodes, state)
        self.save(state)

    async def apply_path(self, payload, topo, nodes, state):
        action = payload["action"]
        members = list(topo["members"])
        choice = payload.get("generator_mode", topo["generator_mode"])
        if action == "initial_routing":
            if not state.get("routing_choice_pending"):
                raise MapActionError("Generator settings have already been saved.")
            if payload.get("choice") == "udp":
                action, choice = "add_ip", "udp-multicast"
                payload = {"address": self.group}
            elif payload.get("choice") == "empty":
                action, choice = "generator", "icmp-multicast"
            else:
                raise MapActionError("Choose whether to restore UDP multicast or start empty.")
        if choice not in GENERATOR_MODES:
            raise MapActionError("Choose a supported generator protocol.")
        changes = {}
        if action == "add_ip":
            try:
                ip = target_address(payload.get("address"))
            except ValueError:
                raise MapActionError("Enter a routable IPv4 address.") from None
            if is_group(ip) and not choice.endswith("-multicast"):
                raise MapActionError("Choose a multicast protocol to add a multicast group.")
            if any(nodes[m].get("ip_address") == ip for m in members):
                return
            if any(n["kind"] == "sensor" and n.get("ip_address") == ip for n in topo["nodes"]):
                raise MapActionError("This address belongs to a Home Assistant sensor. Select it under Recipients.")
            member = GROUP_MEMBER if ip == self.group else "ip:" + ip
            nodes[member] = {"id": member, "kind": "address", "name": ip, "ip_address": ip}
            members.append(member)
        elif action == "remove_ip":
            key = payload.get("id")
            recipient = nodes.get(key, {})
            if key not in members or (recipient.get("kind") == "sensor" and
                                      recipient.get("mode") == "external" and recipient.get("can_control")):
                raise MapActionError("Choose an existing IP recipient.")
            members.remove(key)
        elif action != "generator":
            key, peer = payload.get("id"), payload.get("peer")
            n = nodes.get(key)
            if not n or n["kind"] != "sensor" or not n["can_control"]:
                raise MapActionError("Sensor unavailable.")
            if action == "detach":
                if key not in members:
                    raise MapActionError("This sensor is not a generator recipient.")
                peer = n["ap"]
            options = topo["choices"][key].get(peer, [])
            current = next((e["mode"] for e in topo["edges"] if e["from"] == key and e["to"] == peer), None)
            mode = payload.get("mode") or (current if current in options else next(iter(options), None))
            if not mode or mode not in options:
                raise MapActionError("No compatible path. Check the sensor capabilities and Wi-Fi channel.")
            target = nodes[peer]
            endpoints = {key}
            if target["kind"] == "sensor":
                endpoints.add(peer)
            # AP-only firmware also lacks a destination. Block a change only if it
            # could strand an external receiver with no other known source.
            receivers = {e["to"] for e in topo["edges"]}
            for endpoint in endpoints:
                sender = nodes[endpoint]
                if sender["mode"] == "wifi_raw" and not sender.get("raw_target") and any(
                        r.get("mode") == "external" and r["id"] not in receivers for r in topo["nodes"]):
                    raise MapActionError(f"Restore {sender['name']}'s Wi-Fi Raw destination in Home Assistant "
                                         "before replacing this path.")
            # A sensor can participate in exactly one configured sensing path.
            for e in topo["edges"]:
                if e["to"] in endpoints and e["from"] not in endpoints | {GENERATOR}:
                    changes[e["from"]] = ("ping", None)
                if e["from"] in endpoints and e["to"] not in endpoints and nodes[e["to"]]["kind"] == "sensor":
                    receiver = nodes[e["to"]]
                    if not receiver["can_control"]:
                        raise MapActionError(f"Wait for {receiver['name']}'s traffic source to become available "
                                             "before replacing this Wi-Fi Raw path.")
                    if receiver["mode"] == "external":
                        changes[e["to"]] = ("ping", None)
            replaced = endpoints | {"ip:" + nodes[i]["ip_address"] for i in endpoints if nodes[i].get("ip_address")}
            members = [i for i in members if i not in replaced]
            if target["kind"] == "sensor":
                changes[peer] = ("external", None)
            if peer == GENERATOR:
                members.append(key)
            dest_mac = None
            if mode == "wifi_raw" and n.get("can_target"):
                dest_mac = "auto" if target["kind"] == "ap" else target["mac"]
            changes[key] = (mode, dest_mac)

        manage_generator = action == "generator" or set(members) != set(topo["members"])
        if manage_generator:
            state["generator"] = self.generator_settings(choice, members, nodes)
            state.pop("routing_choice_pending", None)
        await self.commit(state, nodes, changes, manage_generator=manage_generator)
        return changes

    async def commit(self, state, nodes, changes, *, manage_generator=False):
        """Confirm device changes before publishing the new configuration."""
        if self.band_tasks.keys() & changes.keys():
            raise MapActionError("A sensor on this path is reconnecting.")
        # A failed edit must also restore a saved sender blocked by ICMP permissions.
        restart = self.generator.running or (bool(self.generator.targets) and self.generator.icmp_socket_unavailable)
        previous = (self.generator.protocol, list(self.generator.targets), restart)
        applied = []
        generator_changed = False
        try:
            for device, (mode, mac) in changes.items():
                n = nodes[device]
                if not n.get("can_control") or mode not in n["modes"]:
                    raise MapActionError(f"{n['name']} does not offer {mode}.")

                def remember(undo, node=n):
                    applied.append((node, undo))

                await self.change_mode(n, mode, mac, remember=remember)
            if manage_generator:
                generator_changed = True
                await asyncio.to_thread(self.generator.stop)
                settings = state["generator"]
                self.configure(settings["protocol"], settings["targets"])
                if settings["targets"]:
                    await asyncio.to_thread(self.generator.start)
                    deadline = asyncio.get_running_loop().time() + 3
                    while pending := [ip for ip, sent in self.generator.sent_by_target.items() if not sent]:
                        if (not self.generator.running or self.generator.error
                                or asyncio.get_running_loop().time() >= deadline):
                            raise MapActionError("Could not send traffic to " + ", ".join(pending) + ".")
                        await asyncio.sleep(0.05)
            self.save(state)
        except PATH_ERRORS as error:
            failures = []
            if generator_changed:
                await asyncio.to_thread(self.generator.stop)
                self.configure(*previous[:2])
                if previous[2]:
                    await asyncio.to_thread(self.generator.start)
            for n, undo in reversed(applied):
                try:
                    await undo()
                except PATH_ERRORS:
                    if n["name"] not in failures:
                        failures.append(n["name"])
            suffix = " Check device settings for " + ", ".join(failures) + "." if failures else ""
            if isinstance(error, (MapActionError, HomeAssistantError)):
                raise MapActionError(str(error) + suffix) from error
            if failures:
                logging.exception("Map action failed and device rollback was incomplete")
                raise MapActionError("Could not apply the change." + suffix) from error
            # Keep system diagnostics available to callers without publishing them to Ingress.
            raise ValueError(str(error)) from error

    def generator_settings(self, choice, members, nodes):
        protocol, delivery = choice.split("-")
        previous = self.state["generator"] or {}
        mixed = set(previous.get("mixed_unicast", [])) if delivery == "multicast" else set()
        targets, selected, member_ips = [], [], {}
        for member in members:
            n = nodes[member]
            saved_ips = previous.get("member_ips", {})
            ip = n.get("ip_address") or saved_ips.get(member)
            if not ip:
                alias_ips = {saved_ips[key] for key in n.get("registry_aliases", []) if saved_ips.get(key)}
                ip = next(iter(alias_ips)) if len(alias_ips) == 1 else None
            if ip and is_group(ip) and delivery == "unicast":
                continue
            selected.append(member)
            if ip:
                member_ips[member] = ip
            if delivery == "unicast" or ip in mixed:
                if not ip:
                    raise MapActionError(f"No IPv4 address for {n['name']}.")
                if ip in targets:
                    raise MapActionError("Two selected devices report the same IPv4 address.")
                targets.append(ip)
            elif ip and is_group(ip):
                targets.append(ip)
            else:
                if n.get("group") is not None and n["group"] != self.group:
                    raise MapActionError(f"{n['name']} listens to a different multicast group.")
                targets.append(self.group)
            if protocol == "udp" and n.get("udp_port") and n["udp_port"] != self.generator.port:
                raise MapActionError(f"{n['name']} listens on a different UDP port.")
            if (protocol == "udp" and n.get("platform") == "esphome" and not n.get("udp_port")
                    and self.generator.port != DEFAULT_UDP_PORT):
                raise MapActionError(f"{n['name']} must report its UDP port to use a nonstandard port.")
            required = multicast_ping_requirement(n)
            if delivery == "multicast" and ip not in mixed and protocol == "icmp" and required:
                raise MapActionError(f"{n['name']} requires {required} or later for multicast ping.")
        return {"members": selected, "member_ips": member_ips, "mode": choice, "protocol": protocol,
                "targets": list(dict.fromkeys(targets)), "mixed_unicast": [ip for ip in targets if ip in mixed]}
