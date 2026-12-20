# ESPectre discovery

ESPectre devices announce themselves on the local network with mDNS and DNS-SD over IPv4. Use **Find devices** in the browser tools or `./espectre devices` to list them. If discovery fails, enter the device’s IPv4 address and include the port if you changed it.

This reference describes the discovery contract for client and firmware developers. For command options, see the [`devices` command](CLI.md#devices); for the device API, see the [API reference](API.md).

## DNS-SD and mDNS

Devices with Direct HTTP enabled advertise `_espectre._tcp.local.`. The default port is `62587`. The service name can show the user’s label. Identify a device by the `device_id` in its TXT record.

Browse the PTR records, then resolve each service’s SRV and TXT records. Use the host name and port from the SRV record. Resolve the host name to an IPv4 address (A record) and skip devices that resolve only to IPv6.

| Frontend | Service type | Direct SRV port | Other frontend service |
| --- | --- | --- | --- |
| Native | `_espectre._tcp.local.` | `62587` | Optional MQTT |
| ESPHome | `_espectre._tcp.local.` | `62587` by default, configurable with `espectre_direct.port` in the Direct add-on | ESPHome native API |
| Matter | `_espectre._tcp.local.` | `62587` | Matter operational and commissioning services |
| Micro | `_espectre._tcp.local.` | `62587` | none |

For a custom port, enter an address such as `192.168.1.42:62800`. ESPHome and Matter also publish their own services, but `./espectre devices` looks only for `_espectre._tcp.local.`.

`./espectre devices` browses in two ways at once and lists each service once. A legacy-unicast query from an ephemeral port still works when a host firewall drops inbound UDP 5353. A standard query from port 5353 reaches devices behind an mDNS proxy between VLANs, which usually relays only multicast replies. Each service is resolved the way it was found. If port 5353 cannot be opened, for example on Windows, the command uses legacy unicast only.

### TXT record

| Key | Value |
| --- | --- |
| `txtvers` | `1` |
| `protovers` | `1.0` |
| `device_id` | 16 lowercase hexadecimal characters |
| `mac_address` | Optional Wi-Fi station MAC, as lowercase colon-separated hex |
| `name` | Effective display name |
| `frontend` | `native`, `esphome`, `matter`, or `micro` |
| `transport` | `http` |
| `path` | `/espectre/v1` |
| `firmware` | Running firmware version |
| `chip` | Active target, such as `esp32c3` |
| `capabilities` | Bounded comma-separated discovery hints |

Rules for clients:

- Build all URLs (`/events`, `/csi`, and resources) from `path`, then read `GET /capabilities` for what the device supports. The `capabilities` TXT value is only a display hint, not a permission.
- Show experimental stationary presence only when the Direct response lists `presence` in [`capabilities.events`](API.md#capabilities). The DNS-SD hints and the `motion` event alone do not indicate support.
- `txtvers` is the version of this TXT layout. `protovers` is the same protocol version as `capabilities.protocol_version`. An unknown value of either means the device is incompatible. Unknown keys are ignored.
- Compare TXT keys and DNS names without regard to ASCII case. If a key appears twice, the first one wins, even if it is empty. Values keep their case.
- A record is valid only with an IPv4 address, a non-zero port, a valid `device_id`, a known `frontend`, the exact `txtvers`, `protovers`, and `transport` values above, and `path=/espectre/v1`. `name`, `firmware`, `chip`, and `capabilities` are extra information, not identity.

Devices send lowercase keys, with `txtvers` first.

`mac_address` is the active station interface address, not the associated AP's BSSID. Missing, empty, or invalid MAC metadata is ignored; a usable value must be a nonzero unicast MAC. Older firmware remains discoverable without this field. Clients normalize accepted MACs to lowercase.

### Service lifecycle

The service is published only while the device has an IPv4 address. It is withdrawn on a clean disconnect and announced again after reconnecting or changing address. On ESPHome and Matter, the platform runs the mDNS responder and ESPectre only adds or removes its own service.

- **Native** uses `espectre-{device_id}.local` and updates the TXT `name` when the label changes.
- **ESPHome** uses the node’s existing mDNS host name. Enabling Direct HTTP leaves its YAML name and entity IDs unchanged.
- **Matter** publishes the service only after commissioning. Removing the last fabric removes it and stops Direct HTTP.

## Home Assistant band selector

On Native ESP32-C5, Home Assistant MQTT Discovery announces the **WiFi Band Mode** configuration select with a unique ID ending in `_wifi_band_mode`. ESPectre Manager matches the select on the sensor’s own integration and device. Renaming an entity ID does not change its registry identity. The select uses confirmed [Wi-Fi state](API.md#wifi) and the [band command](API.md#temporary-wi-fi-band-selection). A new `band_change_id` and a matching result distinguish a completed change from an old retained snapshot.

The built-in ESPHome Wi-Fi select uses the ESPHome integration. It may show the requested mode before reconnection and does not advertise Native’s rollback. The mDNS TXT layout stays unchanged for both integrations. Refresh the device address and associated access point after a network change.

## Browser bootstrap

A web page cannot browse DNS-SD. The portal makes two searches and combines the devices it finds. For each search it resolves a special host name and asks the responding device to browse for peers. The same device may handle both searches. Each attempt uses a new random name (96 bits from Web Crypto, as 24 lowercase hexadecimal characters).

```text
espectre-devices-{nonce}.local
```

A new name every time means no cached answer can be reused. The fixed name `espectre-devices.local` is not supported.

### Bootstrap DNS behavior

Native, ESPHome, and commissioned Matter devices listening on the default Direct port answer the bootstrap name. Micro and ESPHome devices on custom ports can appear in another device’s scan, but do not answer that name.

- The answer is the device's IPv4 address with a 10-second TTL. Several devices may answer the same name.
- The answer includes an NSEC record saying there is no IPv6 address (see [Limits](#limits)).
- The responder handles compressed names, multiple questions, ANY, QU, multicast, and legacy-unicast queries. It skips records the client already knows, waits for Known Answer continuations, and limits repeated multicast replies. Malformed queries are ignored.
- It keeps at most four pending answers and sends at most eight packets per second. Under load, queries can be dropped; the client then needs another attempt. Pending answers are dropped on disconnect or address change.

### `/devices` scan

The portal calls `GET /espectre/v1/devices` on the responding device at the default port `62587`. A device on a custom port can appear in another device’s scan, but cannot serve this initial request. The request takes no parameters and follows the same origin rules as any Direct request.

On the device:

- It browses `_espectre._tcp.local.` for 3,000 ms. It also reads instance names from PTR replies that the mDNS responder may filter because it advertises the same service.
- It requests missing SRV, TXT, or IPv4 address records asynchronously. Up to four lookups run at once, with a shared deadline of 4,200 ms from the start of the browse. An SRV reply can supply the IPv4 address or trigger a separate A query.
- A lookup timeout leaves the other results available. The response sets `status` to `timeout` and counts unresolved instances in `rejected_results`.
- If a scan is already running, it returns `409` with code `conflict`. If it cannot start a scan or loses its IPv4 address during the search, it releases the request and reports `unavailable` when the connection is still open.
- It closes the connection after each response, so repeated searches do not use up sockets. It keeps no list of peers afterwards.

In the browser:

- Both searches share a 10-second deadline. The second starts as soon as the first returns a valid result, fails at the network level, receives a `409`, or reports `unavailable`. If the first request is still pending after 5 seconds, the second starts anyway.
- The browser waits for both attempts or the deadline. It keeps a valid response if the other request times out, fails at the network level, receives a `409`, or reports `unavailable`.
- An invalid response, a denied permission, or any other HTTP error ends the search.
- The browser validates each response separately and merges up to 16 distinct devices by `device_id`, using the same identity and MAC conflict rules as the firmware. It keeps up to two distinct addresses per device in request order. Each individual response still has the limits below.
- The portal warns when a scan failed, timed out, reached a limit, or rejected records. In this case, even a single match by name or short ID requires explicit selection. An exact full ID still identifies one device.

The result schema is:

```json
{
  "schema_version": 2,
  "elapsed_ms": 3019,
  "status": "complete",
  "truncated": false,
  "rejected_results": 0,
  "devices": [
    {
      "device_id": "0123456789abcdef",
      "mac_address": "02:11:22:33:44:55",
      "instance": "ESPectre 0123456789abcdef",
      "hostname": "espectre-0123456789abcdef",
      "name": "ESPectre C3 abcdef",
      "frontend": "native",
      "dns_sd_schema_version": 1,
      "protocol_version": "1.0",
      "transport": "http",
      "path": "/espectre/v1",
      "firmware": "3.2.0",
      "chip": "esp32c3",
      "port": 62587,
      "capabilities": ["config", "csi", "monitor"],
      "addresses": ["192.168.1.29"]
    }
  ]
}
```

The top-level fields have these constraints:

| Field | Type and constraint |
| --- | --- |
| `schema_version` | integer equal to `2` |
| `elapsed_ms` | integer from `0` through `10000`; reports the device-side scan duration |
| `status` | `complete` or `timeout`; a timeout may still carry accepted records |
| `truncated` | boolean; true when a device, address, or serialization limit removed output |
| `rejected_results` | non-negative integer counting invalid records and conflicting identities |
| `devices` | array containing at most eight validated device objects |

Each device object uses this schema:

| Field | Type and constraint |
| --- | --- |
| `device_id` | 16-character lowercase hexadecimal string |
| `mac_address` | Optional nonzero unicast MAC, as lowercase colon-separated hex; omitted when unavailable or invalid |
| `instance` | printable ASCII string, 1 to 63 characters |
| `hostname` | 1 to 63 letters, digits, `-`, or `_`, without the `.local` suffix |
| `name` | printable ASCII string, 0 to 63 characters |
| `frontend` | `native`, `esphome`, `matter`, or `micro` |
| `dns_sd_schema_version` | integer equal to `1` |
| `protocol_version` | string equal to `1.0` |
| `transport` | string equal to `http` |
| `path` | string equal to `/espectre/v1` |
| `firmware` | printable ASCII string, 1 to 48 characters |
| `chip` | 1 to 16 letters, digits, `-`, or `_` |
| `port` | integer from `1` through `65535` |
| `capabilities` | 1 to 8 unique tokens, each at most 32 characters |
| `addresses` | 1 to 2 validated on-link IPv4 address strings |

How the device builds the list:

- The answering device adds its own entry before validation and size limits, even when no other device responds.
- If an ESPHome friendly name and the device ID together exceed the 63-byte instance limit, the local entry uses `ESPectre {device_id}`. The entry keeps the friendly name for display when it fits the 63-byte name limit and uses the generated name otherwise.
- When a well-formed UTF-8 label contains non-ASCII characters, the device uses the generated display name or `ESPectre {device_id}` for the affected `name` or `instance` field. The saved label stays unchanged. Malformed UTF-8 and control characters are rejected.
- Devices are merged by `device_id` and sorted by it. Addresses of the same device are merged and sorted numerically. Host names are compared without regard to case, keeping the first spelling.
- If two records for one `device_id` disagree on host name, frontend, port, path, or two valid station MACs, that device is rejected. A valid MAC enriches a matching record that has no usable MAC.
- Only unicast IPv4 addresses on the device's own subnet are kept.

The response contains no credentials, settings, motion data, CSI, or broker details.

### Serialization limits

- The TXT `capabilities` value is at most 128 characters. Tokens use letters, digits, `-`, and `_`; a duplicate token makes the record invalid.
- The whole result is at most 3,584 bytes. When a limit is hit, the first entries in sort order are kept and `truncated` is true.

## Client validation and fallback

The portal checks the whole result before showing any device. It remembers only the address you pick, never the bootstrap name or the list. After you pick a device, it uses the advertised port, including HTTP port 80, to read `GET /device` and `GET /capabilities`. It checks that `device_id`, frontend, protocol version, and base path match the discovery data.

In Motion detection → Advanced sensing settings, the Destination MAC refresh button starts a new `/devices` search through the connected device. Opening the page or changing the traffic source does not start discovery. The menu lists other devices with valid station MACs, alongside Automatic (AP) and an entry for typing any unicast MAC. It never reuses Find devices results, retains no peer cache, and clears the options found by the search when leaving the view, hiding the page, or changing the connection. The configured destination stays selected even when a search fails or no longer finds it; without a configured MAC, the default is `auto`. Discovery does not verify that a peer is in `external` mode or on the same radio channel.

Routers, multicast filtering, client isolation, and browser permissions can block discovery while the device itself is still reachable. In that case, connect with the device IP, its `espectre-{device_id}.local` name, a saved address, or Improv Serial.

## Limits

- Multicast filtering, client isolation, and packet loss can hide a device that still answers on its IP. A follow-up lookup requires an instance name from the initial browse. Both scans can miss the same device, especially on [mesh Wi-Fi](TROUBLESHOOTING.md#mesh-wi-fi-instability).
- Only IPv4 is supported.
- The bootstrap name has several responders but still carries an NSEC record, which deviates from [RFC 6762, section 6.1](https://www.rfc-editor.org/rfc/rfc6762.html#section-6.1). Removing it is still experimental.
- Espressif's own host-name responder has known deviations (invalid RCODE queries, class ANY, negative AAAA answers, and legacy-unicast TTLs). ESPectre's bootstrap responder does not change them.
