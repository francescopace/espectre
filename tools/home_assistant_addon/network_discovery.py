# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Browse local IPv4 DNS-SD services independently of the HA registry."""

import asyncio
import logging
import re

from zeroconf import Error, IPVersion, ServiceStateChange
from zeroconf.asyncio import AsyncServiceBrowser, AsyncZeroconf, AsyncZeroconfServiceTypes


DIRECT_PORT = 62587


def device_id(value):
    if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{16}", value) and int(value, 16):
        return value.lower()
    return None


def advertised_device_id(service_type, port, properties):
    if service_type.lower() != "_espectre._tcp.local." or port != DIRECT_PORT:
        return None
    txt = {key.lower(): value for key, value in properties.items()}
    if (txt.get("txtvers") == "1" and txt.get("protovers") == "1.0"
            and txt.get("transport") == "http" and txt.get("path") == "/espectre/v1"
            and txt.get("frontend") in {"native", "esphome"}):
        return device_id(txt.get("device_id"))
    return None


def hardware_text(value):
    return value.strip() if isinstance(value, str) else ""


def advertised_hardware(service_type, properties):
    fields = {k.lower(): hardware_text(v) for k, v in properties.items() if isinstance(k, str)}
    model = fields.get("model") or fields.get("modelname") or fields.get("model_name")
    maker = fields.get("manufacturer") or fields.get("vendor")
    if service_type == "_device-info._tcp.local.":
        # File servers can advertise a Finder icon such as Xserve.
        model = None
    elif service_type in {"_googlecast._tcp.local.", "_hap._tcp.local."}:
        model = model or fields.get("md")
    elif service_type == "_raop._tcp.local.":
        model = model or fields.get("am")
    elif service_type in {"_ipp._tcp.local.", "_ipps._tcp.local.", "_printer._tcp.local.", "_pdl-datastream._tcp.local."}:
        model = model or fields.get("usb_mdl") or fields.get("ty")
        maker = maker or fields.get("usb_mfg")
    return model, maker


def consistent_hardware(records):
    """Keep each field only if announcements for this endpoint agree."""
    def agreed(values):
        options = {text.casefold(): text for value in values if (text := hardware_text(value))}
        return next(iter(options.values())) if len(options) == 1 else ""

    return agreed(model for model, _ in records), agreed(maker for _, maker in records)


async def browse_network():
    services = set()

    def changed(zeroconf, service_type, name, state_change):
        key = (service_type, name)
        if state_change is ServiceStateChange.Removed:
            services.discard(key)
        else:
            services.add(key)

    async with AsyncZeroconf(ip_version=IPVersion.V4Only) as zc:
        types = await AsyncZeroconfServiceTypes.async_find(zc, timeout=1.5)
        if not types:
            return []
        browser = AsyncServiceBrowser(zc.zeroconf, list(types), handlers=[changed])
        limit = asyncio.Semaphore(12)

        async def resolve(service_type, name):
            async with limit:
                info = await zc.async_get_service_info(service_type, name, timeout=1200)
            if not info or not info.server:
                return None
            props = info.decoded_properties
            if props.get("md") == "Google Cast Group":
                return None
            host = info.server.rstrip(".").lower()
            label = props.get("fn") or host.removesuffix(".local")
            return (host, label, info.parsed_addresses(IPVersion.V4Only), advertised_hardware(service_type, props),
                    advertised_device_id(service_type, info.port, props))

        try:
            await asyncio.sleep(1.5)
            records = await asyncio.gather(*(resolve(*key) for key in sorted(services)))
        finally:
            await browser.async_cancel()
    hosts = {}
    for record in filter(None, records):
        host, label, ips, identity, sensor_id = record
        names, addresses, identities, sensor_ids = hosts.setdefault(host, (set(), set(), [], set()))
        if sensor_id:
            sensor_ids.add(sensor_id)
        identities.append(identity)
        names.add(label)
        addresses.update(ips)
    devices = []
    for host, (names, ips, identities, sensor_ids) in sorted(hosts.items()):
        if len(ips) == 1:
            model, maker = consistent_hardware(identities)
            devices.append({"id": "mdns:" + host, "name": min(names, key=lambda n: (n == host.removesuffix(".local"), n)),
                            "device_id": next(iter(sensor_ids)) if len(sensor_ids) == 1 else None,
                            "ip_address": next(iter(ips)), "subtitle": host, "model": model, "manufacturer": maker})
    return devices


class NetworkDiscovery:
    def __init__(self):
        self.refresh_after = 0
        self.devices = []

    async def devices_on_network(self):
        now = asyncio.get_running_loop().time()
        if now >= self.refresh_after:
            self.refresh_after = now + 60
            try:
                async with asyncio.timeout(10):
                    self.devices = await browse_network()
            except (OSError, Error, TimeoutError):
                logging.warning("Local mDNS discovery is unavailable")
                self.devices = []
        return self.devices
