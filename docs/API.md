# ESPectre API

This reference defines the ESPectre messages and operations used over Direct HTTP, Server-Sent Events (SSE), and MQTT. Discovery is specified in the [discovery reference](DISCOVERY.md).

## Contract principles

- The protocol version is `1.0`, and the Direct base path is `/espectre/v1`.
- HTTP and MQTT share the same message definitions, operation names, validation, and result codes. Each transport exposes a subset of operations and has its own framing and delivery rules.
- `protocol_version` appears only in `capabilities` and discovery data.
- Read `device_id` from `device`, discovery results, or binary CSI records. A [local OTA upload](#local-ota-upload) echoes the target ID in an HTTP header.
- There are no legacy routes, commands, topics, or aliases.

## Direct HTTP

Direct HTTP uses TCP port `62587` by default. The ESPHome Direct add-on can use a different port. Use the host and port from the [DNS-SD service record](DISCOVERY.md#dns-sd-and-mdns), then read `GET /espectre/v1/capabilities` to find the available `resources` and `operations`.

### Support matrix

| Method | Path | Native | ESPHome | Matter | Micro |
| --- | --- | --- | --- | --- | --- |
| `GET` | `/health`, `/device`, `/capabilities`, `/sensing`, `/wifi`, `/diagnostics`, `/events` | yes | yes | yes | yes |
| `GET` | `/wifi/access-points`, `/devices`, `/csi` | yes | yes | yes | no |
| `GET` | `/mqtt`, `/ota` | yes | no | no | no |
| `PATCH` | `/device`, `/sensing` | yes | yes | yes | no |
| `PATCH` | `/mqtt` | yes | no | no | no |
| `POST` | `/sensing/calibrations` | yes | yes | yes | yes |
| `POST` | `/wifi/scans` | yes | yes | yes | no |
| `POST` | `/ota/checks`, `/ota/updates` | yes | no | no | no |
| `PUT` | [`/ota/image`](#local-ota-upload) | when `ota.local_upload` is true | no | no | no |
| `PUT` | `/wifi/band` | ESP32-C5 | no | no | no |
| `PUT` | `/wifi/bssid` | yes | yes | yes | no |
| `DELETE` | `/wifi/bssid` | yes | yes | yes | no |
| `DELETE` | `/wifi/credentials`, `/mqtt` | yes | no | no | no |

Unsupported combinations return HTTP `404`. A custom build can disable features listed here, so always check `capabilities`. Micro-ESPectre limits are in its [supported Direct HTTP operations](../src/python/micro_espectre/README.md#supported-direct-http-operations) section.

### Request and response framing

The following rules apply to JSON operations. [Local OTA uploads](#local-ota-upload) use a binary request and an empty success response.

- A successful `GET` returns the resource object itself.
- A request body must be a JSON object; an empty body means `{}`. Send `Content-Type: application/json` with any non-empty body.
- C++ frontends accept at most 2,048 request bytes.

Mutations return a result object:

```json
{"accepted":true,"code":"ok","message":"operation accepted","data":{}}
```

`data` is optional. Immediate changes return HTTP `200`. Changes that run in the background or disconnect the device return `202` once accepted. Errors use the codes in [Errors](#errors).

## Resources

### `health`

```json
{"status":"ok","online":true,"uptime_s":42,"timestamp_ms":42000}
```

`status` is `ok` while the device is online, and `offline` in the MQTT Last Will. Times use the device's monotonic clock. Calibration and CSI collection do not affect health.

### `device`

```json
{
  "device_id": "3cf79180d3a0aca4",
  "name": "Kitchen",
  "label": "Kitchen",
  "frontend": "native",
  "firmware": "3.2.0",
  "chip": "esp32c6",
  "csi_profile": "ht20"
}
```

- `device_id`: stable identity, 16 lowercase hexadecimal characters.
- `label`: the name set by the user; may be empty. `name` is the label, or a generated name when the label is empty.
- `csi_profile`: the capture profile in use (`lltf20`, `ht20`, `vht20`, or [experimental `ht40`](CSI.md#experimental-ht40)), when known. Read-only.

### `capabilities`

`capabilities` contains:

| Field | Type | Meaning |
| --- | --- | --- |
| `protocol_version` | string | Application contract version, currently `1.0` |
| `resources` | array of strings | Resource names accepted by `GET`, without the base path |
| `operations` | array of objects | Supported operations as `{name, method, path}`. `update_sensing` also has `fields`, the sensing fields the device accepts |
| `events` | array of strings | Event names published by this frontend |
| `features.wifi_band` | boolean, optional | Supports `set_wifi_band`. Check the advertised operation before sending a request. |
| `features.band_rollback`, `features.band_rollback_seconds` | boolean, integer, optional | Local recovery and its association timeout in seconds. Native on ESP32-C5 reports `true` and `60`. Absence gives no rollback guarantee. |
| `features.csi` | boolean | Whether `GET /csi` is available. |
| `features.traffic_generator_target_mac` | boolean, optional | Whether `update_sensing` accepts a raw destination MAC; absent means unsupported |
| `features.csi_sample_spacing` | boolean, optional | Whether `update_sensing` accepts `csi_sample_spacing`; absent means unsupported |
| `limits.motion_hits` | object, optional | `{min, max}`, the inclusive range that `update_sensing` accepts for both `motion_on_hits` and `motion_off_hits`. Use the advertised limits regardless of firmware version. If the device accepts both fields but omits the limits, use `1` through `20` |
| `csi` | object, optional | CSI endpoint, framing versions, queue parameters, and external traffic settings |
| `csi.record_version` | integer | Default CSI record format, `8` |
| `csi.record_versions` | array of integers, optional | Supported record formats, `[8, 9]` on firmware with driver payloads. If absent, use only the advertised default. |
| `csi.usb_serial_jtag` | boolean, optional | When true, the client can select native USB delivery for a [CSI collection session](#csi-collection). |

Clients must ignore resources, operations, events, and fields they do not know.

### `sensing`

| Field | Type | Meaning |
| --- | --- | --- |
| `enabled` | boolean | Desired sensing state |
| `ready` | boolean | Detector output may be consumed: calibration is complete, the detector window is valid, and admitted input is newer than one detector window |
| `calibrating` | boolean | Calibration is active |
| `calibration_id` | uint32, optional | Current or most recent Lightweight cycle. Zero before the first start |
| `calibration_reason` | string, optional | `none`, `boot`, `manual`, `settings_change`, or `automatic` |
| `calibration_result` | string, optional | `none`, `running`, `success`, `failure`, or `cancelled` |
| `mode` | string | `sensing` or `csi_collection` |
| `derived_events_paused` | boolean | Motion and other derived events are suspended |
| `detector` | string | `lightweight` or `high_accuracy` |
| `threshold` | number | Current detector threshold in `[0.0, 1.0]`. The C++ runtime sends enough digits to restore its single-precision value. Clients that save settings for later restoration should keep the full number and compare confirmations at single precision. |
| `motion_on_hits`, `motion_off_hits` | integer | Consecutive evaluations required for each state transition |
| `traffic_generator_mode` | string | `ping`, `dns`, `dns_tcp`, or `wifi_raw` (see [compatibility limits](CSI.md#compatibility-limits)) for the device's own traffic, or `external` when another host sends it |
| `traffic_generator_target_mac` | string, optional | Configured `wifi_raw` destination: `auto` (currently associated AP) or a fixed unicast MAC. A fixed MAC uses AP-directed frames while it matches the associated BSSID |
| `csi_target_pps` | integer | Configured CSI traffic target in packets per second |
| `csi_sample_spacing` | string, optional | Configured `half_slot` (default) or `distinct`; it applies to every traffic source. See [temporal admission](ALGORITHMS.md#temporal-admission) |
| `csi_traffic_udp_port` | integer, optional | External CSI traffic UDP port |
| `csi_traffic_multicast_group` | string, optional | External CSI traffic multicast group |

The three calibration fields appear together. Older firmware exposes only `calibrating`. Before the first cycle both labels are `none`. Every accepted Lightweight start increments the ID, including a restart during calibration. The counter wraps from 4294967295 to 1. Compare IDs only within the same device session and discard the previous ID on reconnect. A High Accuracy reset leaves the last Lightweight cycle unchanged.

The first automatic start uses `boot`. Explicit requests from any controller use `manual`. Changes to the detector or traffic source can trigger `settings_change`. Automatic recovery uses `automatic`. While `calibrating` is true the result is `running`. The ID, reason, and final result remain available until the next start. A failed or cancelled calibration can leave the previous threshold in effect. Check `ready` separately before using detector output.

`detector`, `threshold`, `motion_on_hits`, and `motion_off_hits` always describe motion detection. Future sensing outputs use prefixed fields.

During CSI collection, `mode` is `csi_collection`, `ready` is false, and `derived_events_paused` is true.

### `wifi`

The Direct resource contains `configured`, `connected`, `ssid`, `bssid`, `band`, `channel`, and `rssi_dbm`. `band` is `2g`, `5g`, or empty when unknown. Unknown RSSI is `null`. Native, Matter, and SDK frontends that report pin status, including the ESPHome Direct add-on with pin support, also return `pinned_bssid`, `apply_state`, and `apply_message`. An empty `pinned_bssid` means automatic AP selection, even when `bssid` identifies the connected AP. Native also returns `ip`. The station MAC address and credentials are never returned.

The Native MQTT `wifi` payload includes the associated AP’s `bssid`, or an empty string when the association is unknown. The retained payload omits the SSID, pinned BSSID, and IP address.

On Native ESP32-C5, both transports add these fields to `wifi`.

| Field | Meaning |
| --- | --- |
| `band_policy` | Confirmed selection, one of `auto`, `2g`, and `5g`. During a trial it stays at the previous policy. Read `band` and `channel` for the actual association. |
| `band_change_id` | Opaque unsigned attempt ID. Zero before the first change after boot. An unchanged selection does not start a new attempt. |
| `band_change_result` | `idle`, `pending`, `applied`, `rolled_back`, or `failed`. Only a fresh `applied` or `rolled_back` with a connected station and matching band confirms the outcome. |
| `band_rollback`, `band_rollback_seconds` | Same recovery capability as in `capabilities.features`, available as Home Assistant select attributes too. |

### `wifi/access-points`

```json
{
  "scanning": false,
  "message": "scan complete",
  "access_points": [
    {"bssid":"aa:bb:cc:dd:ee:ff","rssi_dbm":-51,"channel":10}
  ]
}
```

`access_points` holds the last completed scan. The SDK bridge returns up to 32 access points for the configured SSID. While a new scan runs, `scanning` is true. Poll this resource until it finishes.

### `mqtt`

Native returns `configured`, `scheme`, `host`, `port`, `username_configured`, and `topic_prefix`. `configured` is true only when scheme, host, and port are valid. The username and password are never returned.

### `ota`

OTA is available only on Native. It is a frontend extension: the sensing SDK does not update firmware.

| Field | Type | Meaning |
| --- | --- | --- |
| `state` | string | `idle`, `checking`, `update_available`, `up_to_date`, `downloading`, `applying`, `reboot_scheduled`, `error`, or `unknown` |
| `timestamp_ms` | integer | Monotonic snapshot timestamp |
| `busy` | boolean | An OTA check, download, or local upload is in progress |
| `local_upload` | boolean, optional | The running firmware supports [local OTA upload](#local-ota-upload). Treat an absent field as false. |
| `update_available` | boolean | The latest completed check found a newer image |
| `current_version`, `target_version` | string | Running and candidate firmware versions |
| `manifest_url`, `image_url` | string | Resolved release artifacts; empty before resolution |
| `default_channel`, `channel` | string | Build default and channel used by the current or latest attempt |
| `message` | string | Current status or failure detail |

Direct HTTP and the retained MQTT `ota` topic share this status. During a local upload, `channel`, `manifest_url`, and `image_url` are empty. The build's `default_channel` still applies to future catalog requests.

### `diagnostics`

Diagnostics are read on request only; they are never pushed over SSE or a retained MQTT topic.

**Catalog.** `GET /diagnostics` with no `fields`, or `fields: []`, returns the list of fields this frontend supports: `{"fields":[{"name":"traffic_tx_pps","type":"number","unit":"pps"}, ...]}`. The list comes from `src/cpp/runtime/diagnostic_fields.h`.

**Values.** Pass the fields you want:

```json
{"fields":["traffic_tx_pps","csi_hw_error_total","direct_http.send_failures"]}
```

- The response contains the selected fields plus `timestamp_ms` and `uptime`.
- A dotted path selects one nested value; a group name such as `raw_csi` selects the whole group. Duplicates are returned once.
- `["*"]` returns everything. `*` cannot be combined with other names.
- Unknown names, names outside the catalog, and wrong types return `invalid_params`.
- A supported field that has no value right now returns `null`.

**Transport.** Over HTTP, send the object as the GET body. Browsers can use a query instead: `GET /espectre/v1/diagnostics?fields=%5B%22traffic_tx_pps%22%5D`, with `fields` as a URL-encoded JSON array and no other parameters or body. Body and URI limits still apply, so use a body for long lists. Over MQTT, send `fields` with the `read_diagnostics` command; the values come back in `commands/result.data`.

The CLI requests `["*"]` by default; pass `fields: []` to see the catalog. Selecting fields only affects what is returned, not what is measured.

**Network rates** count station packets passed through the IP stack, including UDP, ICMP, TCP, and ARP. They do not count 802.11 ACKs, management frames, retries, or raw `wifi_raw` frames. TX counts packets the driver accepted, not packets delivered over the air. A rate of zero means no traffic. A value of `null` means the counter is unavailable, for example during Parquet replay or on older Micro firmware.

| Field group | Meaning |
| --- | --- |
| `timestamp_ms`, `uptime` | Monotonic timestamp in milliseconds and uptime in whole seconds |
| `free_memory_kb`, `minimum_free_memory_kb`, `largest_free_memory_kb` | Current heap, cumulative low-water heap, and current largest free block |
| `cpu_frequency_mhz`, `loop_time_ms` | CPU frequency and the most recent frontend loop-body cost |
| `performance_window_ready`, `performance_window_ms`, `runtime_load_percent` | Availability, duration, and runtime-loop load for the latest complete performance window |
| `loop_samples`, `loop_avg_us`, `loop_max_us` | Runtime loop timing for that window |
| `detection_timing_supported`, `detection_samples`, `detection_sum_us`, `detection_avg_us`, `detection_min_us`, `detection_max_us` | Detector timing support and aggregates |
| `generator_pps` | Successful internal generator sends per second, including `wifi_raw`; zero in external mode |
| `traffic_tx_pps`, `traffic_rx_pps` | Wi-Fi station network packets per second accepted by the driver for TX or delivered by the driver for RX |
| `csi_callback_pps`, `csi_accepted_pps` | All CSI callbacks and capture-valid CSI packets per second, respectively |
| `csi_callbacks_total`, `csi_provenance_rejected_total`, `csi_accepted_total`, `csi_admitted_total`, `csi_filtered_total` | Cumulative CSI pipeline counters. Native also exposes `csi_accepted_total` from its live capture counters. `csi_provenance_rejected_total` also counts dropped retransmissions and, in `lltf20`, ACKs that do not answer a `wifi_raw` frame |
| `csi_rx_error_total`, `csi_rx_end_error_total`, `csi_invalid_estimate_total`, `csi_invalid_first_word_total` | Cumulative capture-quality rejections; one reason per rejected callback |
| `csi_hw_error_total` | Cumulative hardware-quality rejections, aggregated on the device |
| `csi_hw_error_pps` | Hardware-quality rejection rate over the same elapsed interval as the other CSI rates |
| `csi_sanitized_first_word_total` | Frames whose hardware-invalid source pairs were zeroed; classic DC/+1 or centered guards, with the default turbulence band preserved |
| `csi_pending_frame_drops_total`, `csi_missing_slots_total`, `csi_excess_total`, `csi_stale_total`, `csi_out_of_order_total` | Cumulative queue and temporal-admission drop counters |
| `csi_occupancy_slots`, `csi_window_slots`, `csi_pending_frames`, `csi_pending_frame_capacity` | Detector-window and callback-queue occupancy; `csi_occupancy_slots` drops to `0` once no admitted packet has arrived for one detector window |
| CSI and traffic fields ending in `_pps`, plus `csi_occupancy` | Cached packet rates and detector-window occupancy ratio; `csi_occupancy` follows the same rule as `csi_occupancy_slots` |
| `wifi_channel`, `wifi_rssi_dbm` | Current channel and RSSI; unavailable RSSI is `null` |
| `runtime_motion_event_drops_total` | Runtime-to-frontend motion publications overwritten in the bounded mailbox |
| `task_stack_high_water_bytes` | Native frontend task stack headroom; `null` where unavailable |
| `direct_http` | SSE client and queue budgets plus connection, request, delivery, and `dropped_motion_events` counters |
| `raw_csi` | CSI session state, drops, send backpressure, delivered records, and stream sequence |
| `mqtt` | Native MQTT connection, queue, outbox, drop, failure, and reconnect counters |

Units: memory in KiB, times in microseconds unless the name ends in `_ms`, rates in packets per second. Fields that need a complete performance window are `null` until it is ready. A frontend may leave out fields it cannot measure; clients must not treat a missing value as zero.

The periodic log line shows a subset of these values (`gen`, `tx`, `rx`, `cb`, `accepted`, `hwerr`, `occ`, `ch`, `rssi`); see [check the sensing input](TROUBLESHOOTING.md#check-the-sensing-input). `hwerr` is the sum of RX errors, RX end errors, invalid estimates, and unusable invalid first words.

## Operations

Operations reject unknown fields. Routes described as taking no parameters accept an empty body or `{}` only.

### Device update

`PATCH /device` accepts:

```json
{"label":"Kitchen"}
```

`label` is required: a single line of at most 32 bytes. An empty string clears it. Success returns HTTP `200` and publishes `device`.

### Sensing update and calibration

`PATCH /sensing` accepts any non-empty supported subset of these fields:

| Field | Type and constraint |
| --- | --- |
| `enabled` | boolean |
| `detector` | `lightweight` or `high_accuracy` |
| `threshold` | finite number in `[0.0, 1.0]`. The C++ runtime accepts representable subnormal values and rejects nonzero values that round to zero at single precision. |
| `motion_on_hits`, `motion_off_hits` | integers within `limits.motion_hits`, at most `1` through `255`; both must be present together |
| `traffic_generator_mode` | `ping`, `dns`, `dns_tcp`, `wifi_raw` (see [compatibility limits](CSI.md#compatibility-limits)), or `external` |
| `traffic_generator_target_mac` | `auto` or a nonzero, colon-separated unicast MAC; requires `features.traffic_generator_target_mac` |
| `csi_sample_spacing` | `half_slot` or `distinct`; requires `features.csi_sample_spacing` |

A device accepts only the fields that its `update_sensing` operation lists in `capabilities`, and refuses any other as `unsupported`. Firmware before 3.2.0 does not list them; it accepts every field except the two that need a feature flag.

The device validates all fields before applying any changes. If validation fails, the whole request is rejected. If a later write fails, for example when saving a setting, earlier changes remain in effect. The device publishes `sensing` with the resulting state. Success returns HTTP `200` and publishes `sensing`.

The raw destination is independent of `traffic_generator_mode`: it can be saved before enabling `wifi_raw`, and other traffic sources ignore it. Hex digits are case-insensitive and are reported in lower case. The device's own MAC is rejected as `invalid_params` before anything changes. An explicit destination remains fixed across AP changes; `auto` resolves the actual associated AP after reconnecting, including a changed or cleared BSSID pin. Updates restart active raw traffic and recalibrate Lightweight detection. Saving this field does not disable sensing or change the receiver's capture profile. See [traffic destination](SDK.md#traffic-destination) for persistence and radio behavior.

`csi_sample_spacing` applies to the next packets without clearing the detector window, and the device remembers it like the other sensing controls. It applies to every traffic source.

`POST /sensing/calibrations` takes no parameters. It returns `202` when calibration starts. The device returns `409` with code `busy` if another calibration is running. On ESP-IDF, a Lightweight request can also return `busy` while sensing is disarmed, the traffic source is unavailable or restarting, or a previous calibration is being cancelled. Wait for sensing to resume before retrying.

### Temporary Wi-Fi band selection

On Native ESP32-C5, send `PUT /wifi/band` with the following JSON body.

```json
{"band_policy":"5g"}
```

The only accepted strings are `auto`, `2g`, and `5g`. A conflicting pinned access point or configured channel rejects the change before disconnection. A request for the current policy is a no-op. During a trial the same request is idempotent and a competing request is rejected. The device also rejects changes during raw collection, a scan, or a firmware update.

HTTP `202` with `accepted: true` acknowledges the request. After the radio reconnects, read [Wi-Fi state](#wifi) again. Native confirms the policy when the station has an IPv4 address on a compatible band. If that fails within 60 seconds of starting the trial, it restores the prior policy once, including `auto`, then retries the network normally. An unavailable broker, Home Assistant outage, or low CSI coverage never triggers rollback. Reboot restores the configured startup policy.

### Wi-Fi scan and BSSID selection

`POST /wifi/scans` takes no parameters and returns HTTP `202` when the scan starts. Read progress and results from `GET /wifi/access-points`.

`PUT /wifi/bssid` accepts:

```json
{"bssid":"aa:bb:cc:dd:ee:ff","force":false}
```

`bssid` is required, as six hexadecimal octets separated by colons. If the device is already on that BSSID, the pin is saved without reconnecting; set `force: true` to reconnect anyway.

`DELETE /wifi/bssid` clears the pin. `DELETE /wifi/credentials` (Native only) erases the Wi-Fi credentials and returns the device to provisioning. Neither takes parameters.

These three routes return `202` before the device disconnects. `data` holds the BSSID in use before the change:

```json
{"accepted":true,"code":"ok","message":"Wi-Fi BSSID update accepted","data":{"current_bssid":"11:22:33:44:55:66"}}
```

After setting or clearing a BSSID pin, poll `GET /wifi` if the frontend reports `apply_state`. Wait for `applied` before reopening the event stream. During a forced reconnection to the same access point, `bssid` can already match and `sensing.enabled` can remain true while the device is still verifying the connection. A failed change ends in `rolled_back` or `recovery_required`.

If a Wi-Fi change is awaiting acknowledgement, a concurrent `GET /csi` returns HTTP `409`. Frontends that report `apply_state` also return `409` during `verifying` and `rolling_back`, even if the previous access point is still reachable. Retry after the Wi-Fi change finishes.

### MQTT configuration

`PATCH /mqtt` accepts:

```json
{
  "scheme": "mqtts",
  "host": "broker.example.net",
  "port": 8883,
  "username": "sensor",
  "password": "secret",
  "topic_prefix": "espectre/v1/devices"
}
```

| Field | Rule |
| --- | --- |
| `scheme` | Required. `mqtt` (plain TCP, for a trusted local broker) or `mqtts` (TLS, verified against the public certificate bundle and hostname) |
| `host` | Required. Hostname, IPv4, or IPv6 without brackets. No scheme, credentials, port, path, or spaces |
| `port` | Required. `1` to `65535` |
| `username`, `password` | Optional, single line, at most 128 and 256 bytes respectively. An empty string clears that credential |
| `topic_prefix` | Optional, single line, at most 128 bytes. Omitting it keeps the saved prefix even when changing brokers. An empty string restores `espectre/v1/devices` |

Starting with Native 3.2.3, the device compares the requested scheme, host (case-insensitive), and port with the saved broker when it applies the update. If all three match, omitted credentials keep their saved values. If any differs, Native clears each omitted credential. For example, sending only a username with a new host clears the old password.

Earlier Native releases keep omitted credentials across broker changes. On those releases, send both fields explicitly and use an empty string for any credential you want to clear.

Success returns HTTP `200`. `DELETE /mqtt` takes no parameters, clears the broker and credentials, and returns `200`. MQTT over WebSocket is not supported.

### OTA actions

`POST /ota/checks` and `POST /ota/updates` accept an optional channel:

```json
{"channel":"release"}
```

Use `release`, `preview`, or `develop`. Send the selection on both the check and the update. Each request that omits the channel uses the firmware's build default. Clients cannot pass a URL or version. A started check or update returns `202`. If one is already running, the result is `409` with code `busy`. Progress is published as `ota` events and on the retained MQTT `ota` topic.

### Local OTA upload

On Native, read `GET /ota` and check for `local_upload: true` and `busy: false`. Finish any raw CSI collection first. Send the signed application bytes directly to `PUT /espectre/v1/ota/image` over Direct HTTP on a trusted LAN. This transfer uses neither an OTA channel nor an MQTT command.

| HTTP header | Required value |
| --- | --- |
| `Origin` | An allowed Direct origin. The CLI uses `https://test.espectre.dev`. |
| `Content-Type` | `application/octet-stream` |
| `Content-Length` | Exact positive byte count of the complete signed application. Omit `Transfer-Encoding`. |
| `X-ESPectre-Device-ID` | Exact `device_id` from `GET /device` |
| `X-ESPectre-SHA256` | 64 lowercase hexadecimal digits, computed over the entire body including padding and signature |

Native checks that the image fits the inactive slot, targets the device chip, identifies the `espectre-native` project, and has a strictly newer version. It verifies the full upload digest, image length, and application signature before selecting that slot for boot. Use an application-only OTA image. Factory images contain additional partitions.

HTTP `202` with an empty body means verification passed and a reboot is scheduled. Confirm the same device ID, chip, frontend, and expected firmware version with `GET /device` after reboot. If the connection drops before the response, check the installed version before deciding whether to try again. Never replay the PUT automatically.

The upload can return `400` for invalid framing, an incomplete transfer, or a rejected image, `409` for a mismatched device ID or a busy device, and `415` for the wrong content type. [Direct HTTP errors](#errors) also apply. Read the status before parsing a response body.

## Events

`GET /espectre/v1/events` is the SSE stream. C++ frontends can publish `health`, `device`, `sensing`, `wifi`, `ota`, `motion`, `presence`, and `fault`. Check `capabilities.events` for the supported subset. Resource events carry the full resource. MQTT settings, diagnostics, discovery, and CSI never appear here.

A `motion` event is produced for each detector evaluation:

```json
{"timestamp_ms":42000,"state":"idle","score":0.0123}
```

The motion `state` is `idle` or `motion`, and `score` is the detector output. The threshold is in `sensing`. An idle room may still be occupied. The `direct_http.dropped_motion_events` counter includes any replaceable telemetry dropped when a client queue is full, including motion and presence.

Native runs experimental occupancy detection on ESP32-C5 at any supported CSI target rate. Detection continues during sensing even when Direct is unavailable or no client is connected, so the first event can already contain a verdict. Only connected Direct clients receive presence events. Check for `presence` in the Direct `capabilities.events` array before displaying it. MQTT does not advertise or carry this event.

```json
{"timestamp_ms":42000,"state":"ON","score":3.25,"wave":-0.18,"rates":[12,18],"wave_filtered":-0.12}
```

| Field | Meaning |
| --- | --- |
| `timestamp_ms` | Device monotonic clock in milliseconds, wrapping at 32 bits |
| `state` | `"ON"` indicates current or retained evidence of presence. `"OFF"` means the detector had enough usable input to evaluate the link and found no evidence meeting its criteria. JSON `null` means unknown. |
| `score` | Amplitude evidence over 30 s. Ratio of detrended energy to noise energy estimated from alternating packets, using the low and high amplitude shares or an accepted adaptive contrast. JSON `null` when unavailable. |
| `warmup_s` | Optional integer from 1 to 30. Seconds remaining in the signal window, rounded up from completed half-second bins. Omitted while waiting for input and after the window fills. |
| `wave` | Signed oscillation sample normalized to the range −1 to 1, or JSON `null` when unavailable |
| `wave_filtered` | Optional signed sample from the same profile, band-pass filtered at 8–36 cycles/min before scaling and clipping to −1 to 1. Only available with a valid `wave`. |
| `rates` | Up to two anonymous candidate peaks in cycles per minute, in the range 8–36. An empty array indicates no reliable peak. |

Use `state` for the occupancy decision. B/BOTH with Clocked evaluates motion and stationary evidence every five seconds. Motion can establish occupancy before the signal window fills. For example, an early event may contain the following fields.

```json
{"timestamp_ms":5000,"state":"ON","score":null,"wave":null,"rates":[],"warmup_s":25}
```

The signal window requires at least ten admitted packets in each half-second over 30 consecutive seconds. A new sensing path or a shortfall restarts the countdown. Display the reported `warmup_s` without advancing it locally, even when the state is `"ON"`. The device sends an event when the state or remaining seconds change. Unknown verdicts repeat every five seconds until the signal recovers. Low packet rates can prevent a reliable `"OFF"` verdict. Missing events do not establish that the room is empty.

If you plot `score`, include available samples for both `"ON"` and `"OFF"`. No single score threshold determines occupancy. Each new half-second bin can produce a wave sample between decisions. Negative verdicts, unknown verdicts, and missing amplitude evidence clear the estimates with `"wave":null` and `"rates":[]`. Clear stale readings on disconnect, a null state, or raw CSI collection.

The signed waveform has a separate scale. The detector aligns the polarity of both traces when the signal source changes. The sign is relative to each uninterrupted trace and has no fixed breathing direction. Use `rates` for the estimated frequencies. Display samples as received and leave gaps when values are missing. Earlier firmware can omit `wave_filtered`.

The signal reflects changes in the radio path and cannot locate people. Movement outside the room can trigger `"ON"`, and the detector can hold that verdict after movement stops. `"OFF"` does not prove that the room is empty. The peaks can come from the same source or from unrelated changes. Never use them to count or identify people or as vital signs.

A `fault` event reports a runtime error without changing a resource payload:

```json
{"timestamp_ms":42000,"message":"runtime fault"}
```

Each connection gets a `: heartbeat` comment every 10 seconds. Missed events are not replayed. C++ frontends accept at most two clients, and close a stream that keeps failing.

## CSI collection

`GET /espectre/v1/csi` opens the binary CSI collection session. Only one session can be open, and closing the connection ends it. There is no setup request or token.

- **Before opening:** sensing must be enabled and running. Otherwise the request fails and nothing is restarted. With external traffic, start the host sender or external peer first.
- **While open:** `sensing.mode` is `csi_collection`, `ready` is false, and motion and other derived events pause on every transport. Capture and traffic keep running, and resource events are still published. A second `/csi` request, and any sensing, Wi-Fi, or OTA change, returns `409`.
- **After closing:** the runtime restores its previous state, recalibrates if needed, and resumes events once it is ready again. A new `GET /csi` can return `409` while the previous capture is still stopping. Retry after sensing resumes. If the client disconnects while no records are flowing, the session also ends.

The default GET returns normalized V8 records. To receive original driver bytes, check that `capabilities.csi.record_versions` includes `9`, then send `X-ESPectre-CSI-Version: 9` on the GET. Firmware that advertises both versions also accepts `8` and rejects unsupported versions with `400`. Check the version in both the frame prefix and the record header. Stop on a mismatch. This choice applies to the whole session and leaves the radio configuration unchanged.

HTTP is the default data output (`Accept: application/octet-stream`). If `capabilities.csi.usb_serial_jtag` is true, the client may request `Accept: application/vnd.espectre.csi-usb` on the same GET. Open the native USB port before the request. Verify the response Content-Type matches, then read the 16-byte binary session ID from the HTTP body and keep the connection open. The device sends the selected record format to USB. Match the prefix and session ID at record boundaries to skip console output or bytes left by an earlier session. A USB write blocked for 100 ms ends the session. UART consoles remain available. Firmware without USB support may reject this media type or return the default HTTP stream.

The `csi` object in `GET /espectre/v1/capabilities` reports the queue capacity in records (`queue_depth`) and the maximum records per HTTP chunk (`batch_records`). The device sends partial batches as soon as records are available.

A stream send failure ends collection and closes the socket, including when the final HTTP chunk cannot be delivered. An HTTP data write fails when it cannot complete within 3 seconds, which leaves room for one TCP retransmission. Check `diagnostics.raw_csi.send_backpressure_total` and `raw_drop_total` for device-side send failures and dropped records. The runtime then restores sensing as it does after a client disconnect. When the device stops collection, the current write and the final HTTP chunk share a 100 ms deadline. If it expires, the device closes the socket. Only an independent send failure increments the backpressure counter.

Both versions apply the same [capture quality](CSI.md#capture-quality) and traffic checks before collection. An empty stream can indicate a source producing only invalid estimates. The runtime keeps the selected source.

### CSI record layout

Each frame consists of a [60-byte prefix](../src/cpp/runtime/raw_csi.h), a [record header](../src/cpp/runtime/csi_raw_record.h), and the CSI payload. The following Python `struct` formats use little-endian byte order without alignment padding. HTTP chunks and USB reads can split or combine frames.

| Part | Format | Fields in wire order |
| --- | --- | --- |
| Prefix, 60 bytes | `<IBBH16sQHHQQQ` | Magic `ESPR`, protocol `1`, record version, prefix length `60`, session ID, `stream_sequence`, `record_len`, flags `0`, `fresh_record_total`, `raw_drop_total`, `raw_send_backpressure_total` |
| Common header, 64 bytes | `<HBBBBIHHQQIQBbbQIIBBB` | Magic `SC`, record version, `header_len`, chip, flags, `seq_num`, `num_subcarriers`, `csi_len_bytes`, `device_id`, `device_ticks_us`, `wifi_rx_ts_us`, `wifi_rx_start_ts_ns`, channel, RSSI, noise floor, send backpressure, fresh count, offered count, PHY, LTF, channel width |
| V9 extension, 24 bytes | `<12BHHIHH` | `band`, `precision`, `packing`, `layout`, `estimate_count`, `stbc`, `source`, `mcs`, `rx_flags`, `stbc_raw`, `rate`, reserved `0`, `estimate_bytes`, `estimate2_offset`, `sig1`, `sig2`, `rx_estimate_len` |

The session ID is constant. `stream_sequence` starts at 1 and counts all offers, including drops. `fresh_record_total` counts sent records including this one. Device drops cover invalid offers, queue overflow, and failed batches. Backpressure counts failed batch sends. The common header repeats the offered sequence in `seq_num` and the offered count. Its 32-bit counters saturate at `UINT32_MAX`. Use the 64-bit prefix counters to track loss.

`record_len = header_len + csi_len_bytes`. Bits 0–3 of the common flags mark an invalid first word, valid Wi-Fi RX time, valid RX-start time, and a fresh record, respectively. `device_ticks_us` is a monotonic device clock. The optional 32-bit Wi-Fi RX clock wraps. RSSI and noise floor use signed dBm, with `-128` indicating an unavailable noise floor.

V9 uses the same common header `flags` on all six chips and in the USB C5 lab receiver. The smoothing recommendation describes the received HT20 or HT40 frame, even when the receiver measures LLTF. Legacy frames (including ACKs), VHT, and HE carry no HT recommendation. V8 and both header sizes are unchanged.

Bit 4 marks availability and bit 5 carries the value. Read `flags & 0x30` as `0x00` for unavailable, `0x10` for off, or `0x30` for on. Ignore the value when bit 4 is clear. ESP32, S2, S3, and C3 use `rx_ctrl.smoothing`. C5 and C6 use bit 24 of a verified HT-SIG and preserve the original `sig1` and `sig2` fields.

The [Python reader](../tools/lib/csi_io.py) checks the common flags first. When older C5 or C6 recordings lack the flag, it can recover the value from a verified HT-SIG. Older ESP32, S2, S3, and C3 recordings have no such evidence.

For production capture, PHY codes `1`, `2`, and `3` mean legacy, HT, and VHT. LTF codes `1`, `2`, and `3` mean LLTF, HT-LTF, and VHT-LTF. Width `1` means 20 MHz and `2` means 40 MHz. Read the PHY and the measured training field separately. Zero means unknown for each field.

- **V8** has `header_len = 64` and a centered, 64-pair signed 8-bit estimate in Q/I order. HT40 uses the [adjacent-pair projection](CSI.md#experimental-ht40) of the first estimate and retains width `2`.
- **V9** has `header_len = 88`. The unmodified driver buffer follows the extension. `num_subcarriers` counts complete pairs per estimate, including DC when present. `csi_len_bytes` includes every estimate and any trailing bytes.

| V9 fields | Interpretation |
| --- | --- |
| `band`, `precision`, `packing` | Band `2` or `5` for 2.4 or 5 GHz. Packing `1` uses signed 8-bit components. Packing `2` uses the signed low 12 bits of each little-endian 16-bit word. |
| `layout` | `1` centered 64 pairs, `2` classic 64, `3` compact 57, `4` compact 53, `5` experimental 26 even tones, `6` HT40 compact 117, `7` HE20 SU 245, `8` HT40 classic 128 (DC first), `9` HT40 centered 128 (−64 first), or `10` HT40 classic STBC 121. Layout 5 uses packing 2. All others use packing 1. |
| `estimate_count`, `estimate_bytes`, `estimate2_offset` | One or two contiguous estimates starting at byte zero. The second offset equals the first estimate's byte length, or zero when absent. Layouts 4, 5, 7, and 10 allow one estimate only. Layout 5 uses 104 estimate bytes in a 104-, 106-, or 108-byte buffer. Layout 10 uses 242 estimate bytes in a 244-byte buffer. Keep any tail separate. |
| `source` | `0` unknown, `1` unicast downlink from the associated AP, `2` direct peer, `3` ACK, or `4` other. This identifies the radio path independently of the packet's IP origin. |
| `stbc`, `stbc_raw`, `mcs`, `rate` | STBC is `0` unknown, `1` absent, or `2` present. The raw STBC field and MCS use `255` when unavailable. Rate is the driver's raw value. Estimate count alone cannot establish STBC. |
| `rx_flags`, `sig1`, `sig2`, `rx_estimate_len` | Bits 0–3 indicate available SIG, a valid channel estimate, a checked RX end, and an available classic STBC field. The last three fields preserve driver evidence, zero when unavailable. |

HT40 uses layouts 6, 8, 9, and 10 with HT, HT-LTF, and 40 MHz (codes `2/2/2`). [HT40 builds](CSI.md#experimental-ht40) preserve up to 512 driver bytes in V9 over Direct HTTP or supported USB. A single 256-byte HT40 estimate and two 128-byte HT20 estimates have the same payload length. Use the layout and width to distinguish them. The USB C5 lab also uses layout 6 for HT40 and layout 7 for HE SU, HE-LTF, and 20 MHz (codes `4/4/1`). The lab receiver selects the first complete HE-LTF when STBC is present.

The production [capture profiles](CSI.md#capture-profiles) use 8-bit CSI. V9 describes the payload supplied by the device. See [private V9 recordings](ML_DATA_COLLECTION.md#private-v9-recordings) for storage and replay.

### External CSI traffic

In `external` mode, ESPHome, Native, and Matter measure CSI on:

- **UDP markers** on port `5555`, sent to the device IP or to `csi_traffic_multicast_group` (default `239.255.0.1`; empty disables multicast). The payload must be exactly the four bytes `F0 9F 91 BB` (`"👻".encode("utf-8")`).
- **ICMP Echo Requests** sent to the device IP or to `csi_traffic_multicast_group`. The device replies to each one by unicast, also when it arrives on the group. See [external sources](CSI.md#external-sources) for when to prefer them to UDP markers.
- **Non-QoS Null Data frames** sent directly to the device's station MAC, with `ToDS = FromDS = 0`. The standard frame has no payload (`28 B` including FCS). HT20 and VHT20 frames may instead append exactly two zero bytes (`30 B` including FCS), as the built-in peer generator does. Other padding lengths, nonzero padding, and padded frames at other PHY formats are rejected.
- **ESP-NOW v1 or v2 frames** sent directly by unicast to the device's station MAC. The vendor-specific action and every vendor element must identify Espressif (`18:FE:34`), and the elements must use ESP-NOW type `4`. Application bytes are not interpreted as ESPectre commands.

The two direct radio sources must be unencrypted and unfragmented, with a nonzero unicast transmitter MAC different from the receiver. Broadcast destinations, other receivers, malformed vendor elements, and retries of the last admitted frame are rejected. A wildcard BSSID (`FF:FF:FF:FF:FF:FF`) in address 3 is distinct from a broadcast destination in address 1; it is compatible with direct unicast reception. The sender must use the receiver's channel and a PHY rate compatible with its [capture profile](CSI.md#capture-profiles); accepting the frame type does not bypass CSI quality or PHY checks. ACKs remain restricted to the internal `wifi_raw` generator's one-shot credit.

Every accepted source feeds the same CSI stream, whatever its transmitter. Use one sender per device: other ESP-NOW peers that send unicast to the device, or other hosts that ping it or the group, also become sensing samples.

The sending host sets the pace. Some access points convert multicast to unicast; both forms are accepted, as long as the destination IP matches and, for UDP, the port and marker. See the [`collect` command](CLI.md#collect) and [external sources](CSI.md#external-sources).

## MQTT topics

The base topic is `espectre/v1/devices/{device_id}` unless Native is configured with another `topic_prefix`.

| Suffix | Retained | Purpose |
| --- | --- | --- |
| `health` | yes | Health, availability, and Last Will |
| `device` | yes | Device identity and build |
| `capabilities` | yes | Protocol negotiation and supported features |
| `sensing` | yes | Sensing state and tuning, including the configured Wi-Fi Raw destination (`auto` or a MAC address) |
| `wifi` | yes | Radio state, including the associated access point's BSSID when known |
| `ota` | yes | OTA state |
| `motion` | no | Latest motion evaluation. A newer event can replace a pending one before publication. |
| `fault` | no | Runtime fault |
| `commands/result` | no | Correlated command result |

Liveness uses MQTT keepalive only. The retained `health` topic doubles as the Home Assistant availability topic; if the device drops off, the broker publishes its offline Last Will there.

Send commands to `commands/request`. `command_id`, `command`, and the parameters all sit at the top level:

```json
{"command_id":"cmd-42","command":"update_sensing","threshold":0.5}
```

`command_id` has 1 to 64 characters from ASCII letters, digits, `_`, `-`, `.`, and `:`. A command is at most 2,048 bytes. The result repeats `command_id` and `command`, and adds `accepted`, `code`, `message`, and optional `data`.

| Command | Parameters | HTTP-equivalent validation |
| --- | --- | --- |
| `set_wifi_band` | `band_policy` on Native ESP32-C5 | [`PUT /wifi/band`](#temporary-wi-fi-band-selection) |
| `update_device` | `label` | `PATCH /device` |
| `update_sensing` | Any non-empty supported sensing subset | `PATCH /sensing` |
| `recalibrate` | none | `POST /sensing/calibrations` |
| `read_diagnostics` | optional `fields` array | `GET /diagnostics`; snapshot returned in `data` |
| `check_ota` | optional `channel` | `POST /ota/checks` |
| `start_ota` | optional `channel` | `POST /ota/updates` |

Send band commands without the retain flag. Native ignores broker replays of retained band commands on subscription. For example, publish `{"command_id":"band-42","command":"set_wifi_band","band_policy":"2g"}` to `commands/request`. A successful `commands/result` acknowledges acceptance. Compare the attempt ID and outcome in the retained `wifi` snapshot after reconnecting. A previous retained snapshot or a timeout alone cannot confirm a rollback. The [Home Assistant select](../src/cpp/frontend/native/README.md#optional-mqtt-and-home-assistant) uses these same topics.

Use Direct HTTP for Wi-Fi scans, access point selection, clearing Wi-Fi credentials, broker settings, peer discovery, and raw CSI collection. To request diagnostics over MQTT, send `read_diagnostics`. Home Assistant Discovery is a separate layer on top.

## Errors

Application results are JSON result objects. On C++ frontends, codes map to HTTP status like this:

| HTTP status | Result codes | Meaning |
| --- | --- | --- |
| `400` | `invalid_params` | The JSON object, field set, type, or value is invalid |
| `404` | `unsupported` | The resource or operation is absent from the frontend capability set |
| `409` | `busy`, `conflict`, `busy_raw_collection` | The request conflicts with active calibration, discovery, CSI, or OTA work |
| `200` or `202` | `unavailable`, `internal_error` | Dispatch reached the operation, but its backend could not complete it; the route's synchronous or asynchronous status is retained |

Over MQTT, read `accepted` and `code` in `commands/result`. A command not in the MQTT list returns `forbidden`.

The HTTP server can also reject a request before it reaches the application. These errors are plain text (`text/plain; charset=utf-8`), not result objects, so check the status and `Content-Type` before parsing JSON.

| HTTP status | Pre-dispatch failure |
| --- | --- |
| `400` | Malformed JSON, invalid route framing, or incomplete body |
| `403` | Origin or transport policy rejected the request |
| `404` | No route exists for the method and path |
| `409` | The HTTP service detected a CSI collection conflict |
| `413` | The body exceeds the frontend request limit |
| `415` | The content type does not match the requested operation |
| `429` | The request or mutation rate limit was reached |
| `503` | The service is stopping, its queue is full, or request handling cannot start |

Rate limiting is reported only as HTTP `429` (there is no `rate_limited` result code) and is counted in diagnostics.

## Security and versioning

Direct HTTP is meant for a trusted local network. The firmware accepts only listed browser origins, requires the Private Network Access preflight, and limits body size, queues, clients, and request rate. It listens only on the Wi-Fi station interface and never returns stored passwords. Direct HTTP is unencrypted. The origin and target ID checks do not authenticate the operator. Restrict network access to trusted clients, especially when local uploads are enabled. Any extra protection for `/mqtt` would come as an additive extension.

Clients check `capabilities.protocol_version` once. Version `1.0` can gain resources, fields, operations, and events; clients must ignore what they do not know. After the stable release, a breaking change needs a new base path and discovery protocol version.
