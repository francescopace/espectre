# CSI acquisition and traffic

ESPectre senses motion from channel state information (CSI): a per-packet measurement of how the Wi-Fi signal travels through the room. The shared C++ runtime needs a steady flow of packets to measure. It captures CSI from those packets, checks its quality, and converts it to one common layout for the detector.

For settings and defaults, see [shared sensing options](SDK.md#shared-sensing-options). For external traffic and data formats, see [external CSI traffic](API.md#external-csi-traffic). For timing, see [detector timing](ALGORITHMS.md#detector-timing).

## Firmware coverage

This table describes builds from the 3.3.0 source tree. Check the SDK actually linked by the frontend and the capabilities advertised by the running device. The six targets are ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6. Only C5 supports 5 GHz in this set.

| Frontend | Motion | Experimental HT40 build options | Raw V8 and V9 collection | Stationary presence and breathing |
| --- | --- | --- | --- | --- |
| [Native](../src/cpp/frontend/native/README.md) | Lightweight and High Accuracy, all six | 2.4 GHz on all six, 5 GHz on C5 | Direct | [Native C5 only](../src/cpp/frontend/native/README.md#experimental-stationary-presence), with shared scheduling |
| [ESPHome](../src/cpp/frontend/esphome/README.md) | Both detectors, all six | Same bands as Native with an updated SDK | Requires the Direct add-on and a compatible SDK | Off |
| [Matter](../src/cpp/frontend/matter/README.md) | Both detectors, all except S2 | 2.4 GHz on all five, 5 GHz on C5 | Direct after commissioning | Off. Matter occupancy reports motion |
| [Arduino library](../src/cpp/frontend/arduino/README.md) | Both detectors, all six | No standard library build option | No bundled collection service | Off by default |
| [Micro-ESPectre](../src/python/micro_espectre/README.md) | Lightweight only | 20 MHz only | No raw stream | Unavailable |

An [SDK application](SDK.md#shared-sensing-options) using the ESP-IDF runtime can explicitly enable experimental presence on C5. This does not install Native's loop scheduling or Direct integration. If presence allocation fails, the runtime continues with motion only. The [two-frequency tracker](FEATURES.md#shared-frequency-memory-on-c5) uses the C5 HT20 and VHT20 policies, including the corresponding projected HT40 input. LLTF uses its own estimator.

[Raw collection](API.md#csi-collection) uses HTTP for session control. Native USB Serial/JTAG delivery also requires a suitable peripheral (S3, C3, C5, or C6), the console and driver settings, and advertised `csi.usb_serial_jtag` support. Check `csi.record_versions` independently. The [experimental C5 USB receiver](../tools/README.md#c5-lltf-precision-trial) is a separate firmware. Selecting V9 does not enable its 12-bit mode.

The table describes implementation coverage. [HT40 hardware validation](#experimental-ht40) and [station feedback measurements](#station-beamforming-feedback) cover fewer combinations.

## Traffic sources

`traffic_generator_mode` chooses who sends the traffic: the device, with one of the packet types below, or another host (`external`). `csi_target_pps` sets the packet rate and the detector timing in both cases.

The runtime never switches source on its own. Low occupancy is reported as a diagnostic; it does not change the rate or the source.

### Internal generators

| Mode | Traffic | Destination must |
|------|---------|------------------|
| `ping` (default) | ICMP Echo Requests | Reply to ping |
| `dns` | DNS root queries over UDP | Be a resolver on port `53` |
| `dns_tcp` | DNS queries over a persistent TCP connection | Accept TCP queries on port `53` |
| `wifi_raw` | 802.11 Null Data frames | Be the associated AP or the configured peer, with usable ACK CSI on the transmitting chip |

`ping`, `dns`, and `dns_tcp` send to `traffic_generator_target_ip`, or to the Wi-Fi gateway when it is empty. The address is refreshed after every reconnect. With the default destination, the C++ runtime also follows gateway changes reported by DHCP while Wi-Fi stays connected. See [traffic destination](SDK.md#traffic-destination) for valid values.

`wifi_raw` measures CSI on the ACKs answering its Null Data frames. With `traffic_generator_target_mac: auto` (default), it sends to the currently associated AP at 6 Mbps and refreshes that destination after every reconnect, roam, or BSSID pin change. An explicit MAC matching the associated BSSID uses the same AP-directed frames. For any other explicit unicast MAC, it sends directly to that peer at MCS0 with long GI (HT20 on 2.4 GHz, VHT20 on C5 5 GHz), clears ToDS/FromDS, and uses a wildcard BSSID. This lets another ESPectre in `external` receive the matching HT20 or VHT20 frames while the transmitter keeps sensing ACKs in LLTF. Both devices must use the same channel. An explicit destination does not follow the AP. No generator role or promiscuous mode is needed.

If the driver rejects the selected rate, `wifi_raw` does not start. It ignores the IP destination. Set the MAC through the SDK or Motion detection → Advanced sensing settings; see [traffic destination](SDK.md#traffic-destination) and the [compatibility limits](#compatibility-limits).

#### Transmit rate

`CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS` is a build-time setting for all station traffic, including Direct and MQTT:

| Value | Rate | Requires |
|-------|------|----------|
| `"0"` | Automatic (default on every chip except classic ESP32) | — |
| `"6.5"` | HT20 MCS0, long GI (default on classic ESP32) | An 802.11n access point |
| `"6"` | Legacy OFDM | An 802.11g/n access point, or 5 GHz |

If the access point does not support the selected rate, or TX A-MPDU is enabled, the firmware falls back to automatic rates. It checks again after each connection or roam. If the driver rejects the rate, connected services do not start and the error is logged. The setting does not change the access point's rate or the packet rate. Micro-ESPectre follows the same rules; see its [CSI acquisition](../src/python/micro_espectre/README.md#csi-acquisition) section.

### External sources

In `external` mode the internal generator stops, and another host sends the packets and sets the pace. The ESP-IDF frontends accept UDP markers and ICMP Echo Requests, by unicast or on the configured multicast group, direct non-QoS Null Data frames, and unencrypted unicast ESP-NOW frames addressed to the device. An empty multicast group disables the multicast join. See [external CSI traffic](API.md#external-csi-traffic) for frame validation and addressing.

ICMP Echo Requests are the right choice in most setups. The device answers every request, so it keeps transmitting while it measures. UDP markers get no reply, and the station then stays almost silent. After a few seconds without uplink, the CSI of the frames it receives from the AP changes, likely because the AP adapts how it transmits to a station it no longer hears, and an empty room can show motion. Use UDP markers only to save airtime, and only when the device already transmits at a similar steady rate, as it does while `./espectre collect` streams CSI over HTTP. With USB output, CSI records leave over the cable, so choose a traffic source that provides the uplink activity you need. The few updates per second of an ordinary Home Assistant, MQTT, or HTTP connection are not enough. The replies double the airtime of the sensing traffic: at 100 pps on a good link, about 2% of the channel per device instead of about 1%.

An ESP32 transmitter can send Null Data or ESP-NOW directly to the receiver's station MAC on the same channel. These frames supply CSI on reception; they do not use the ACK capture path of internal `wifi_raw`. The default `auto` policy selects `ht20` on a 2.4 GHz link in `external` mode. Configure either source at HT20 MCS0 to match this profile. On a C5 at 5 GHz, `auto` selects `vht20`; configure direct Null Data at VHT20 MCS0 instead. Legacy OFDM at 6 Mbps instead requires a receiver built with the `lltf` capture policy. ESP-NOW's default 1 Mbps rate does not supply the required OFDM training field. The capture policy does not change automatically with the sender.

Direct HT20 and VHT20 Null Data senders must append two zero bytes after the 24-byte MAC header: pass 26 bytes to the TX API, for 30 bytes including FCS. The built-in peer generator adds this padding automatically. Frames without padding remain accepted by the filter, but produce invalid CSI on ESP32-C6 revision 0.1 with ESP-IDF 5.5.5. Unicast ESP-NOW at HT20 MCS0 is another supported source. See the [radio validation results](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#external-radio-and-peer-sensing-validation) for receiver coverage and limitations.

For direct Null Data at MCS0, configure the transmitter bandwidth explicitly with `esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20)`, and use `FF:FF:FF:FF:FF:FF` as the BSSID in address 3. Keep address 1 equal to the receiver's station MAC, address 2 equal to the transmitter's station MAC, and `ToDS = FromDS = 0`. The destination remains unicast. ESP-NOW uses the same [connectionless MAC addressing](https://docs.espressif.com/projects/esp-idf/en/v5.5.5/esp32c3/api-reference/network/esp_now.html#frame-format), and its per-peer PHY configuration selects HT20 independently of the interface's default bandwidth. On C5, select both the PHY mode and rate with `esp_wifi_config_80211_tx()`; use `esp_wifi_config_80211_tx_rate()` on classic ESP32, S2, S3, and C3. Follow the initialization requirements in the [ESP-IDF Wi-Fi API](https://docs.espressif.com/projects/esp-idf/en/v5.5.5/esp32c5/api-reference/network/esp_wifi.html).

On ESP32-C5 with automatic band selection, the driver can reject VHT20 with `invalid phymode` even on a 5 GHz link. The built-in `wifi_raw` generator handles this failure for explicit peers on [the ESP-IDF versions tested on hardware](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5-raw-vht20-driver-compatibility). If you implement your own sender, check the return value of `esp_wifi_config_80211_tx()` before transmitting.

For hardware validation, see the [external radio and peer sensing checks](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#external-radio-and-peer-sensing-validation).

On 64-bit Home Assistant OS, the **ESPectre Manager** add-on sends pings or UDP markers and provides a panel for switching ESPHome and Native MQTT devices between internal and external mode. Match its `rate_pps` to the device’s `csi_target_pps`. On other Linux hosts, including Home Assistant Container, the [Docker image](../tools/traffic_generator_docker/README.md) sends the same traffic and controls device modes through Direct HTTP.

To capture one receiver using the generator’s multicast traffic, leave it running and use `./espectre collect --target RECEIVER_IP --no-udp --pps RATE`, with `RATE` set to the generator’s rate. The default CLI sender adds unicast UDP markers to that receiver, which can accept both sources in external mode. To use the CLI as the sole source, pause the group sender or replace its multicast target with the individual IP addresses of the other receivers. See the [generator configuration](../tools/home_assistant_addon/DOCS.md#configuration).

The host generator sends multicast with TTL 8, so it can cross up to seven routers where multicast routing is set up. Set `multicast_ttl` to 1 to keep it on the local network. See [switches, VLANs, and routed networks](../tools/home_assistant_addon/DOCS.md#switches-vlans-and-routed-networks).

Broadcast traffic does not give reliable HT20 CSI; use unicast or multicast. Ports and markers are defined in [external CSI traffic](API.md#external-csi-traffic), and host commands in [`collect`](CLI.md#collect).

### Two-device sensing

An explicit `traffic_generator_target_mac` lets two ESPectre devices form a direct sensing link. This is useful when the AP is in a hallway, cabinet, or another room and its link to a sensor does not cross the area of interest. Place the two boards across a passage or a part of the room to choose both endpoints independently of the AP's position. The sensing frames and their ACKs travel directly between the boards; external IP traffic from a host or the Home Assistant add-on still travels through the AP and does not create this geometry.

| Setting or input | Device A: direct sender | Device B: external receiver |
|------------------|-------------------------|-----------------------------|
| `traffic_generator_mode` | `wifi_raw` | `external` |
| `traffic_generator_target_mac` | B's Wi-Fi station MAC | Ignored in `external` mode |
| Build-time capture policy | `auto` or `lltf` | `auto` or `ht-vht` |
| Measured input | B's ACKs, in LLTF | A's direct MCS0 Null Data frames: HT20 on 2.4 GHz, VHT20 on 5 GHz |

Keep both devices connected to Wi-Fi on the same channel (2.4 GHz, or 5 GHz with two C5 boards) and use the same `csi_target_pps`. A supplies the traffic cadence; B's configured rate sets its detector timing. Connecting both to the same AP is the simplest arrangement. On a mesh, pin both to the same BSSID to prevent independent roaming onto different channels. The explicit peer MAC stays fixed after an AP change; it does not make the peer follow a channel change. No separate generator firmware or device role is needed. Update both peer firmwares together: older receivers that only accept 28-byte Null Data reject the padded 30-byte form.

For a C5/C6 pair, use C5 as A and C6 as B. C6 measures the incoming padded HT20 Null Data frames, and C5 measures the ACKs returned by C6. C6 cannot be A because its ACK CSI acquisition is unsupported; see [compatibility limits](#compatibility-limits).

Each device runs its own detector and publishes its own motion state. There is no fused pair state or spatial boundary. An oval around the endpoints is only a placement sketch: reflected paths can make movement outside it visible, and movement inside it can still be missed. Stop other external traffic sources feeding B while evaluating the direct link, and test both desired and unwanted detection areas. The [two-device placement guide](https://espectre.dev/guides/placement/#placement-pair) covers the Motion detection setup and room test; [traffic destination](SDK.md#traffic-destination) covers configuration interfaces and validation.

### Pacing

The device and host generators send packets at an even rate and avoid bursts after delays. Delivery errors can lower the measured rate, but the runtime keeps your target and source.

IP traffic is marked with DSCP 46 by default. The host generator lets you set another value from 0 to 63; see [DSCP marking](../tools/home_assistant_addon/DOCS.md#advanced-dscp-marking). Better delivery is not guaranteed. The measurements behind this choice are in [2026-08-23-standardize-managed-csi-traffic-sources.md](adr/2026-08-23-standardize-managed-csi-traffic-sources.md).

### Network impact and airtime

Sensing needs continuous packet exchanges while enabled. Small payloads still consume airtime through PHY preambles, MAC headers, and acknowledgments. Disabling Wi-Fi power save keeps the receiver awake and increases device power consumption; listening alone does not occupy the channel. Disabling A-MPDU affects aggregation on the ESP32's link, not aggregation between the AP and other clients.

The estimates below compare all traffic sources under one explicit radio model. They are calculated exchange budgets, not measured channel utilization, detector occupancy, or a guarantee for a particular network. They include PHY packet durations, the 2.4-GHz signal extension, and the SIFS interval before each Wi-Fi ACK. They exclude channel-access waiting time and unrelated traffic.

#### Calculation assumptions

- **Topology and cadence:** one AP on a 2.4-GHz, 20-MHz channel, with `100` generator cycles per second per device. Internal IP destinations and external IP senders are on the AP itself or its wired LAN. Direct Null Data and ESP-NOW senders transmit to the device without the AP. No additional wireless forwarding or mesh backhaul is counted. All requests succeed and receive the expected response.
- **PHY:** IP data frames in both directions use HT20 MCS0 at `6.5 Mbps`, with a mixed-format preamble, one spatial stream, BCC coding, long GI, and no STBC. AP-directed `wifi_raw` Null Data and all Wi-Fi ACKs use legacy OFDM at `6 Mbps`. Explicit-peer `wifi_raw` uses the direct HT20 Null Data row. Direct Null Data and ESP-NOW rows show both validated rates, legacy OFDM at `6 Mbps` and HT20 MCS0 at `6.5 Mbps`. This is a low-rate example, not the default rate of every link: see [transmit rate](#transmit-rate). The AP chooses its own downlink rate.
- **Framing:** IPv4 headers are `20 B`, UDP headers are `8 B`, and established TCP headers are `20 B`, without options. Unicast IP packets add `54 B`: a `26 B` QoS MAC header, `8 B` LLC/SNAP, `8 B` CCMP header, `8 B` CCMP MIC, and `4 B` FCS. True multicast uses a `24 B` non-QoS MAC header, so its overhead is `52 B`. There is no aggregation, fragmentation, RTS/CTS, CTS-to-self, or retransmission.
- **DNS:** the query is `17 B`. Each response is assumed to contain `R = 100 B` of DNS data, before UDP headers or the TCP length prefix. This is an illustrative response size, not a measured average or a fixed resolver behavior. DNS over TCP adds a `2 B` length prefix to each message. Each query and response occupies one TCP segment on an already established connection.
- **Acknowledgments:** each unicast data or Null Data frame gets one `14 B` Wi-Fi ACK after `10 µs` SIFS. True multicast frames receive no Wi-Fi ACK. UDP markers elicit no application reply. For multicast ping, each responding ESPectre sends its own unicast ICMP Echo Reply. TCP acknowledgments are separate from Wi-Fi ACKs: the TCP range allows zero to two additional standalone TCP ACK segments per query/response cycle, depending on piggybacking and delayed ACKs. Connection setup, teardown, and recovery are excluded.
- **External traffic:** UDP uses the current [four-byte marker](API.md#external-csi-traffic). The ICMP example uses an `8 B` Echo header with no extra payload, matching the internal ping size; a host ping tool may send a larger payload. The multicast row assumes one AP transmission reaches all devices at the stated HT rate, without conversion to unicast. Direct Null Data is `28 B` at legacy OFDM, or `30 B` with the two zero padding bytes used for HT20 and VHT20. The model covers HT20 at 2.4 GHz. Unencrypted ESP-NOW with `P` data bytes in one element is `43 + P B`: a `24 B` MAC header, an `8 B` action header, a `7 B` element header, the data, and a `4 B` FCS. The example uses `P = 1`.

#### Comparison at 100 cycles per second

Frame lengths below include the MAC header, encryption overhead where applicable, and FCS, but exclude PHY preambles and Wi-Fi ACK frames. `+` separates frames in one cycle. The airtime columns include their Wi-Fi ACKs and SIFS intervals. The ten-device column is an arithmetic projection on the same channel, not a validated deployment size.

| Source | Data or Null Data frame lengths per cycle | Exchange time per cycle | Airtime, 1 device | Airtime, 10 devices |
|--------|-----------------------------------------|-------------------------|-------------------|--------------------|
| Internal `ping` | `82 + 82 B` | `420 µs` | `4.20%` | `42.00%` |
| Internal `dns`, `R = 100 B` | `99 + 182 B` | `560 µs` | `5.60%` | `56.00%` |
| Internal `dns_tcp`, `R = 100 B` | `113 + 196 B`, plus `0–2 × 94 B` TCP ACKs | `596–1,040 µs` | `5.96–10.40%` | `59.60–104.00%` |
| AP-directed `wifi_raw` | `28 B` | `130 µs` | `1.30%` | `13.00%` |
| External UDP unicast | `86 B` per device | `214 µs` | `2.14%` | `21.40%` |
| External UDP true multicast | One shared `84 B` frame | `150 µs` | `1.50%` | `1.50%` |
| External ICMP unicast, no extra payload | `82 + 82 B` | `420 µs` | `4.20%` | `42.00%` |
| External direct Null Data, OFDM 6 Mbps or HT20 MCS0 | `28 B` or `30 B` | `130–146 µs` | `1.30–1.46%` | `13.00–14.60%` |
| External ESP-NOW, `P = 1`, OFDM 6 Mbps or HT20 MCS0 | `44 B` | `150–162 µs` | `1.50–1.62%` | `15.00–16.20%` |

A projection at or above `100%` cannot fit on the channel even before contention and other traffic. The TCP range describes the specified segment and ACK patterns, not a worst-case upper bound. Larger DNS responses, TCP options, split responses, and reconnects add traffic. `wifi_raw` has no IP, LLC/SNAP, or CCMP payload: its `24 B` Null Data header, two zero bytes for an HT20 or VHT20 peer, and `4 B` FCS get only a Wi-Fi ACK. AP-directed frames have no padding. Its smaller exchange does not remove the [chip and capture restrictions](#compatibility-limits).

#### Reproducing the estimates

For a frame of `L` bytes including FCS, use the following durations in microseconds. The formulas round up to whole OFDM symbols; dividing bytes by the nominal bit rate alone misses this padding and the preamble. The HT structure and coding fields are described in [HT PPDU structure](https://www.mathworks.com/help/wlan/gs/ht-ppdu-structure.html); the [ns-3 HT PHY model](https://github.com/nsnam/ns-3-dev-git/blob/master/src/wifi/model/ht/ht-phy.cc) and [OFDM PHY model](https://github.com/nsnam/ns-3-dev-git/blob/master/src/wifi/model/non-ht/ofdm-phy.cc) implement the corresponding duration calculations.

```text
T_HT(L)   = 36 + 4 × ceil((16 + 8 × L + 6) / 26) + 6
T_OFDM(L) = 20 + 4 × ceil((16 + 8 × L + 6) / 24) + 6
T_ACK     = T_OFDM(14) = 50
U(L)      = T_HT(L) + 10 + T_ACK

ping / external ICMP = 2 × U(82)
dns                 = U(99) + U(82 + R)
dns_tcp             = U(113) + U(96 + R) + k × U(94), k = 0..2
wifi_raw            = T_OFDM(28) + 10 + T_ACK
external UDP unicast = U(86)
external multicast  = T_HT(84)
direct Null Data    = T_OFDM(28) + 10 + T_ACK, or T_HT(30) + 10 + T_ACK
ESP-NOW             = T(43 + P) + 10 + T_ACK
T                   = T_OFDM at 6 Mbps, or T_HT at MCS0

airtime (%) = cycles_per_second × exchange_time_us / 10,000
```

The `36` and `20 µs` terms are the HT mixed-format and legacy preambles including signaling. Both PHYs use `4 µs` symbols here, carrying `26` and `24` data bits respectively; `16` service bits and `6` BCC tail bits are added before rounding. The final `6 µs` is the 2.4-GHz signal extension. For example, ping has `28 B` IP packets, or `82 B` MAC frames: `T_HT(82) = 150 µs`, giving `2 × (150 + 10 + 50) = 420 µs` per cycle and `4.20%` at `100` cycles/s. For external ICMP with `P` extra payload bytes, replace `82` with `82 + P` in both directions.

#### Applying the model to a network

Channel access also requires idle interframe spacing and backoff. For an isolated short-slot DCF example, DIFS is `28 µs` and the mean initial backoff with `CWmin = 15` is `7.5 × 9 = 67.5 µs`, adding `95.5 µs` per independently contended data frame. These are waiting times, not RF transmissions, and are excluded from the table. ESPectre's DSCP marking, AP-advertised WMM parameters, TXOPs, competing transmitters, and retries change access timing, so that DCF example is not a prediction of the active queues. See the [ns-3 channel-access model](https://www.nsnam.org/docs/models/html/wifi-design.html#channel-access).

Scale each per-device row by `rate / 100` and by the device count. True multicast scales with the number of AP transmissions, not the number of listeners: multicast-to-unicast conversion instead approaches the unicast row, and multiple APs on the same channel add transmissions. A Wi-Fi-connected external IP sender adds its uplink to the AP, while direct Null Data and ESP-NOW do not pass through it; same-channel mesh forwarding adds further airtime. A separate SSID on the same channel does not create more airtime.

Actual PHY and ACK rates, DNS response sizes, and retransmissions must be measured for a deployment estimate. Faster data rates reduce serialization time but leave preamble and acknowledgment costs. Multicast often uses a legacy basic rate; the HT multicast row applies only when the AP actually supplies usable HT CSI, and does not make broadcast a supported alternative. Compare channel utilization, retries, and existing sensor reliability with sensing enabled and disabled before expanding a congested network. Changing `csi_target_pps` also changes [detector timing](ALGORITHMS.md#detector-timing); reducing traffic requires validating detection again.

## Wi-Fi and capture lifecycle

When sensing is enabled, it starts once Wi-Fi has an IPv4 address and stops on disconnect. After a reconnect or roam, the runtime restarts traffic and CSI capture. A roam that keeps the same address restores discovery and Direct as soon as the new association is confirmed.

Native honors the last sensing command received during a Wi-Fi scan. Matter keeps sensing off if it was off before an access point change. The ESPHome switch tracks the requested state throughout the change, including rollback.

On a network without a gateway, the default ping source cannot start. Set a reachable traffic destination or switch to `external` and start the sender. Once traffic arrives, the ESP-IDF runtime can finish any required calibration, fill the detector window, and publish motion events.

At a target of 1 or 2 packets per second, the ESP-IDF runtime admits a fresh pending sample when the previous input expires. The window runs from the sample's arrival, even if the runtime admits it later. For example, if traffic stops at 2 packets per second with a 1,000 ms window, sensing becomes unavailable 1,000 ms after the last sample arrived.

If traffic flows but CSI callbacks are missing at startup or after raw collection, the runtime tries one recovery scan on the current channel.

With `csi_capture_profile: auto`, the runtime also checks the rate of accepted samples when a VHT20 or [experimental HT40](#experimental-ht40) traffic source starts. With steady traffic, the runtime expects at least one accepted sample per ten matching ping replies, DNS replies, or external UDP markers over a detector window of at least one second. Unrelated frames can keep callbacks active, so the runtime allows a second window when callbacks keep pace but too few samples pass the filter. If reception still falls short, the runtime tries the same recovery once and keeps the selected profile.

Sending requests alone or waiting for an external sender does not trigger a scan. Direct peer traffic can supply CSI without UDP markers. Internal `wifi_raw` and explicit profiles keep their usual callback check.

If recovery does not restore sensing, see [no CSI or insufficient input](TROUBLESHOOTING.md#no-csi-or-insufficient-input).

When raw collection ends, the runtime waits for the traffic generator to stop before disabling capture. If the driver fails to disable CSI, the runtime retries once on the next loop. A second failure raises a fault and leaves sensing unavailable. Turn sensing off and back on to retry.

ESPectre captures CSI only while connected to an access point and never uses promiscuous mode. Use it only on networks you are allowed to use; having the Wi-Fi password is not consent to sensing.

Released ESPHome and Native firmware also contains the CSI replay that CI runs in Espressif's emulator. It starts only when the factory MAC carries a marker that real chips cannot have, so on a device it stays off. See [emulator CSI replay](../tools/README.md#emulator-csi-replay).

### Station beamforming feedback

During association a station tells the access point which beamforming reports it can send. The [shared policy](../src/cpp/runtime/esp_idf/wifi_station_policy.h) restricts that feedback even when CSI comes from a peer. It has no user setting and leaves other clients unchanged.

| Radio capability | Current targets | Capabilities disabled on the sensing station |
| --- | --- | --- |
| `SOC_WIFI_SUPPORT_5G` | C5 | VHT single-user (SU) and multi-user (MU) beamformee |
| `SOC_WIFI_HE_SUPPORT` | C5 and C6 | HE SU beamformee and triggered SU, partial-bandwidth MU, and channel quality feedback |
| Neither | ESP32, S2, S3, C3 | No changes to these flags |

Native sets the flags when creating its station configuration. The ESP-IDF connection hook checks settings before association for runtime users, including ESPHome with an updated SDK. Matter and Micro-ESPectre include the hook in their dedicated firmware. It writes only when needed and lets the connection proceed if the capability update fails. The C++ lifecycle rechecks on association. Arduino relies on this lifecycle check and may need a reconnect after `WiFi.begin()`.

The C++ sensing policy requests 802.11b/g/n at 2.4 GHz and a/n/ac at 5 GHz, or a/n for experimental 5 GHz HT40. It excludes 802.11ax. [Receiver trials on C5](FEATURES.md#vht-feedback-and-csi-gaps-on-c5) recovered both direct and AP-sourced VHT20 reception by disabling VHT MU alone on the tested link. The station still sent SU feedback.

An experimental receiver negotiated HE20 with its AP while measuring VHT20 peer frames. Local reports followed the HE feedback setting without the sustained rate loss seen under VHT MU. In [C5 transmitter tests](FEATURES.md#vht20-peer-transmission-from-an-he-associated-c5), enabling HE only at 5 GHz prevented direct VHT20 transmission with automatic band selection. Starting with a 5 GHz policy succeeded.

At 2.4 GHz, [C5](FEATURES.md#he-feedback-at-24-ghz-on-c5) and [C6](FEATURES.md#he-feedback-and-periodic-gaps-on-c6) both sustained the target rate with no observable local feedback. The receivers showed varying degrees of alignment with a 102.4 ms period. See the [remaining validation](ROADMAP.md#r1--csi-capture-options) before changing the shared policy.

### ESP32-C5 band selection on hardware

On 2026-12-16, an ESP32-C5 running Native on ESP-IDF 6.1.1 completed two tests of [runtime band selection](API.md#temporary-wi-fi-band-selection) with Lightweight detection and Wi-Fi Raw targeting the associated access point.

**Manager and Home Assistant.** On a dual-band network, the local ESPectre Manager backend used the WiFi Band Mode select in Home Assistant via MQTT Discovery to switch from Auto to 2.4 GHz, then to 5 GHz, and back to Auto. Manager confirmed each change in 15.7 s. Direct and MQTT agreed on the policy and channel after each reconnection. The C5 used channel 3 at 2.4 GHz, then channel 48 at 5 GHz, and stayed on channel 48 when Auto resumed.

**Local rollback.** An ESP32-S3 served as the access point on channel 6 (2.4 GHz only) and sent Direct requests to the C5. The C5 had no MQTT broker configured. The C5 handled both failed 5 GHz requests without Home Assistant or Manager. Both time columns use the request timestamp in the C5 serial log as their starting point. The firmware confirmed IPv4 only after checking the actual band.

| Initial policy | Requested policy | Rollback started | IPv4 confirmed | Confirmed policy | `band_change_result` |
| --- | --- | ---: | ---: | --- | --- |
| Auto | 5 GHz | 60.432 s | 73.094 s | Auto | `rolled_back` |
| Auto | 2.4 GHz | — | 4.039 s | 2.4 GHz | `applied` |
| 2.4 GHz | 5 GHz | 60.435 s | 63.934 s | 2.4 GHz | `rolled_back` |
| 2.4 GHz | Auto | — | 13.199 s | Auto | `applied` |

The 60 s timer starts after a 400 ms response window and traffic shutdown. Reassociation and address acquisition take additional time. Each request produced a new `band_change_id`. The C5 completed all four changes without rebooting. It recalibrated successfully and resumed Wi-Fi Raw each time. Each post-calibration sample showed about 100 accepted CSI packets/s and 100% CSI occupancy. The final connection and attempt ID remained stable for another 65 s.

These timings apply to the tested C5 and networks. Both tests used Native. ESPHome recovery was not tested on hardware.

### Capture profiles

A capture profile decides which part of the Wi-Fi frame is measured. Set the policy at build time with `csi_capture_profile` in ESPHome YAML, the Kconfig option, or `RuntimeConfig::csi_capture_policy`. The read-only `csi_profile` diagnostic shows the profile in use. The table covers standard 20 MHz builds. The SDK also offers [experimental HT40](#experimental-ht40) per band at build time.

| Setting | With internal `wifi_raw` | On a 5 GHz VHT link | Otherwise |
|---------|--------------------------|---------------------|-----------|
| `auto` (default) | `lltf20` | `vht20` | `ht20` |
| `lltf` | `lltf20` | `lltf20` | `lltf20` |
| `ht-vht` | not allowed | `vht20` | `ht20` |

- `wifi_raw` needs `auto` or `lltf`. A saved `wifi_raw` selection that does not match the profile is ignored at startup.
- `lltf20` measures an ACK only when it answers a frame that `wifi_raw` just sent, at most one per frame. ACKs for the device's own traffic, such as the CSI stream, are dropped in every mode. Other profiles drop all ACKs.
- An access point retransmission of a frame already measured is dropped, so a weak link cannot multiply the samples.
- With `auto`, switching away from `wifi_raw` restores the profile configured for the current band. With `lltf`, the profile never changes.
- A profile change clears pending samples and detector history. Wi-Fi stays connected.
- Changing the traffic mode restarts Lightweight calibration. High Accuracy keeps its threshold.

The band is set separately to `2g`, `5g`, or `auto`. `auto`, the default, uses the bands the radio has, so it means 2.4 GHz on single-band chips. `5g` needs a dual-band chip such as ESP32-C5. Published ESP32-C5 firmware uses `auto`. Published builds use 20 MHz on both bands. Direct C5 peer acquisition is also checked at 5 GHz; detector accuracy is validated by the 2.4 GHz dataset. See the [radio validation results](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#external-radio-and-peer-sensing-validation) for hardware coverage. The reasons for this design are in [2026-07-23-adopt-classifier-first-ht20-sensing-contract.md](adr/2026-07-23-adopt-classifier-first-ht20-sensing-contract.md).

## Capture quality

Packets flagged with hardware errors are dropped before sensing and collection:

- On every chip: a nonzero `rx_state`.
- On C5 and C6 also: a nonzero `rxend_state` or a cleared `rx_channel_estimate_info_vld`.

Per-reason counters are in the frontend diagnostics. They include background traffic, so they do not tell which source caused an error.

The `first_word_invalid` flag marks the first four driver bytes as invalid. Full-width frames with a known layout keep the flag. V8 zeros the affected values, and V9 preserves the invalid bytes for inspection. In classic layout this hits the DC bin and subcarrier +1, so treat +1 as missing. The detector fills +1 from +2 on its own copy. Short or ambiguous flagged frames are dropped.

Many callbacks do not mean usable input. Check accepted packets, occupancy, and readiness as described in [check the sensing input](TROUBLESHOOTING.md#check-the-sensing-input).

## Normalization

The detector uses a centered 64-bin grid. The default runtime accepts the `lltf20`, `ht20`, and `vht20` profiles and maps each known layout onto it. HE20 and wider channels are rejected. The current dataset validates only 2.4 GHz HT20.

| Input | Raw size | Mapping | Output |
|-------|----------|---------|--------|
| HT20 | `128 B = 64 SC` | unchanged | `64 SC / 128 B` |
| Short HT estimate | `114 B = 57 SC` | pad 4 left, copy 57, pad 3 right | `64 SC / 128 B` |
| Double HT20 | `256 B = 2 x 64 SC` | use the first 128 bytes | `64 SC / 128 B` |
| Double short HT | `228 B = 2 x 57 SC` | use the first 114 bytes, pad 4 left and 3 right | `64 SC / 128 B` |
| Compact LLTF | `106 B = 53 SC`, ordered `-26..+26` | pad 6 left, 5 right; DC lands on bin 32 | `64 SC / 128 B` |

Compact LLTF also needs legacy LLTF capture. Full-width LLTF is accepted too. Missing bins stay zero. Production sensing requires 8-bit samples, including C5 LLTF. The LLTF ordering was confirmed on C5 hardware. See the [C5/C6 investigation](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5c6-short-frame-csi-investigation).

### STBC and multiple estimates

When the driver supplies two channel estimates for one packet, sensing uses the first. Both describe the same frequencies at the same packet time. Using the second estimate would require combining corresponding tones across estimates. [HT40 projection](#experimental-ht40) instead combines neighboring frequencies **within** the first estimate. Each packet still contributes at most one sample to the detector.

| What the receiver supplies | Sensing | V8 collection | V9 collection |
|---|---|---|---|
| Two HT20 estimates | Normalize the first | First normalized grid | Both original estimates |
| Two HT40 estimates | Sum adjacent I/Q components in the first | Rounded first projection | Both original estimates |
| One padded classic HT40 STBC estimate | Project the single estimate | Rounded projection | One estimate and the trailing padding |

Use the [V9 metadata](API.md#csi-record-layout) to answer two separate questions. The checked `stbc` field indicates whether the transmitter used space-time block coding. The `estimate_count`, `estimate_bytes`, and `estimate2_offset` fields describe what the receiver returned. Keep unknown signaling separate from STBC off. Neither the AP's advertised capabilities nor the buffer length establishes the encoding of an individual packet. For example, 256 bytes can hold two full HT20 estimates or one full HT40 estimate.

On C6, the [paired comparisons](FEATURES.md#stbc-estimate-combining-on-c6) showed substantial cancellation between corresponding tones. Combining magnitudes avoided cancellation, but gains depended on the detector, calibration, and link. The [sensing decision](adr/2026-07-23-adopt-classifier-first-ht20-sensing-contract.md#projection-and-stbc-estimates) keeps the first complex estimate. Use the [public V9 trials](ML_DATA_COLLECTION.md#paired-stbc-replay) to compare alternatives on the original samples. V8 cannot recover a second estimate or the half units lost to HT40 rounding.

<a id="experimental-ht40-on-esp32-c5"></a>

### Experimental HT40

The [SDK build options](SDK.md#shared-sensing-options) independently replace HT20 at 2.4 GHz on all six supported chips and VHT20 at 5 GHz on ESP32-C5. Both default to off. See the build instructions for [Native](../src/cpp/frontend/native/README.md#experimental-ht40-sensing), [ESPHome](../src/cpp/frontend/esphome/README.md#experimental-ht40-sensing), and [Matter](../src/cpp/frontend/matter/README.md#experimental-ht40-sensing). Explicit LLTF and the automatic LLTF choice for Wi-Fi Raw stay unchanged. Both bands support [raw collection](#detector-input-and-raw-collection).

HT40 requires a negotiated 40 MHz 802.11n link and unicast traffic from the associated access point. If the link negotiates only 20 MHz, HT40 sensing cannot start. Even on a 40 MHz link, the receiver rejects 20 MHz frames. The usual hardware quality, source, and duplicate checks still apply.

| Target | HT-LTF input | Layout check |
|---|---|---|
| ESP32, ESP32-S2, ESP32-S3, and ESP32-C3 | 256 B, or 244 B for a padded STBC estimate | Classic order starts at DC, followed by positive and then negative tones. The STBC layout has 121 I/Q pairs and two padding bytes. |
| ESP32-C5 | 234 or 468 B | Compact estimates span −58 through +58 with three null center tones. |
| ESP32-C6 | 234 or 468 B compact, or 256 or 512 B full width | Compact estimates use the same center check. Full-width estimates require unambiguous guard tones to identify the ordering. |

Only the first estimate enters sensing. The receiver pairs adjacent tones on each side of the center, from −57/−56 through −3/−2 and +2/+3 through +56/+57. It stores the I and Q sums as signed 16-bit integers. Each step represents half a driver unit, preserving the exact complex mean for motion, presence, and breathing. The 56 results occupy bins 4–31 and 33–60 on the standard 64-bin grid. They cover a wider frequency range than a 20 MHz capture. Motion uses the same detector, weights, and thresholds. Only Native on C5 runs presence and breathing, using the HT20 Balance policy at 2.4 GHz and the VHT20 policy at 5 GHz.

All six chips can compensate for an abrupt change in the projected HT40 profile when the smoothing recommendation switches from 1 to 0. C5 and C6 read HT-SIG bit 24. ESP32, S2, S3, and C3 read `rx_ctrl.smoothing`. The receiver requires a verified single non-STBC estimate and a quiet recent history. It aligns each amplitude to the preceding ten packets, preserves subsequent changes, and stops at the next high flag or after one second. Missing evidence, a busy history, and a continuously low flag leave samples unchanged. See the [C5 replay and limits](FEATURES.md#ht40-smoothing-transitions).

Enabling either HT40 option reserves [6,696 bytes for realignment](FEATURES.md#paired-ht40-hardware-cost), shared across bands. The capture buffer, eight queue slots, and pending candidate each accommodate 256 bytes of sums. High Accuracy also keeps a 256-byte duplicate key. The default 20 MHz build excludes this extra storage.

The correction runs before temporal sampling and only on the HT40 detector path. V8 rounds the uncorrected complex means to signed bytes, with half ties away from zero. V9 retains the driver payload needed to reproduce the [full-precision projection](FEATURES.md#ht40-pair-precision). [Offline replay](../tools/README.md#c5-precision-and-bandwidth-replay) leaves the projection unchanged when the smoothing recommendation is unknown.

Hardware evidence for the earlier rounded HT40 projection covers [Native sensing on C5 at 5 GHz](FEATURES.md#paired-ht40-hardware-cost) and a separate [C5 USB receiver](FEATURES.md#ht40-smoothing-transitions). Offline checks of the 16-bit projection cover C5 recordings, [two-estimate STBC captures from a C6 USB probe](FEATURES.md#stbc-estimate-combining-on-c6), and simulated layouts. ESPHome and Matter still need HT40 hardware validation on both bands, as does Native at 2.4 GHz on each target. Hardware timing, memory use, and detector accuracy still need validation.

## Detector input and raw collection

Sensing and raw collection receive the same validated packets. The detector then works on its own copy, where missing LLTF edge tones are filled from -26/+26 and an invalid +1 tone from +2. Real zero values are kept. C++ and Python prepare data the same way.

Both stream versions include packets that the detector would skip to hold its rate. Neither applies detector fills.

- **V8** is the default. It contains one normalized 128-byte estimate and the hardware flags. HT40 yields the averaged grid with the original 40 MHz width in the header. Keep these records separate from HT20 datasets.
- **V9** preserves the original driver bytes for each accepted packet, including both estimates when present and any padding. The maximum payload is 256 bytes on standard builds and 512 bytes on HT40 builds. It adds the layout, precision, radio source, available STBC evidence, and the [HT smoothing recommendation](API.md#csi-record-layout) for HT20 and HT40. Selecting V9 leaves the capture profile and precision unchanged.

The HT smoothing flag describes a recommendation in the received HT frame. It can change with the shape of the amplitude profile. It does not identify a sounding exchange or a change in receiver gain. Never interpret bit 24 of a VHT or HE signal field as this recommendation. Legacy ACKs have no HT-SIG. Compare [profile shape and power](ML_DATA_COLLECTION.md#ht-shape-and-power-controls) separately from packet timing.

In a [two-device setup](#two-device-sensing), the receiver measures direct data frames and the sender measures returning ACKs. Their directions, training fields, and receive chains differ. To isolate a precision change, compare repeated captures on the same receiver, keeping the source, band, channel, and training field fixed. Retain unknown STBC values when reporting the share of packets with usable evidence.

The [CLI](CLI.md#collect) replaces identifiers and rebases clocks [before saving V8 and V9 recordings](ML_DATA_COLLECTION.md#data-privacy). The [wire format](API.md#csi-collection), drop counters, and [V9 driver payloads](ML_DATA_COLLECTION.md#private-v9-recordings) stay unchanged.

## Measured CSI capture throughput

The host sent UDP markers to one Native receiver at a time. Host CSI/s counts the V8 records that reached `collect`. HTTP output shares Wi-Fi with the UDP traffic. With USB output, the records travel over USB Serial/JTAG and HTTP carries the control traffic. See the [capture commands and build settings](../tools/README.md#measuring-csi-capture-throughput) to reproduce the measurements.

### 100 UDP markers per second

Each rate below comes from one 60-second capture with the default buffer sizes of four records per batch and 16 queue slots.

| Receiver | HTTP (host CSI/s) | USB (host CSI/s) |
| --- | ---: | ---: |
| ESP32 | 100.04 | Unsupported |
| ESP32-C3 | 100.02 | 100.03 |
| ESP32-C5 | 100.04 | 100.01 |
| ESP32-C6 | 100.02 | 100.03 |
| ESP32-S3 | 100.05 | 100.05 |

All nine captures in the table had zero device drops and zero host sequence gaps. The host UDP sender reported seven send errors during the C5 HTTP run and six during the S3 HTTP run. See the [15-minute slow-reader test](adr/2026-11-28-keep-raw-csi-stream-buffers-small.md#evidence) for sustained HTTP collection on the classic ESP32.

### Capture rates around 1% device drops

With the default 4/16 buffers, each receiver was tested at increasing UDP marker rates. The table shows the highest tested rate below 1% device drops and the lowest tested rate above 1% in 30-second captures. Each cell gives the requested UDP markers/s → host CSI/s, followed by the drop percentage. The percentage is the device-reported drop count divided by the sum of host records and device drops.

| Receiver | Output | Highest rate below 1% drops | Lowest rate above 1% drops |
| --- | --- | ---: | ---: |
| ESP32 | HTTP | 500 → 497.7 (0.17%) | 625 → 574.4 (7.85%) |
| ESP32-C3 | USB | 1,000 → 991.8 (0.88%) | 1,250 → 1,213.1 (3.01%) |
| ESP32-C5 | USB | 1,750 → 1,736.4 (0.83%) | 2,000 → 1,955.2 (1.97%) |
| ESP32-C6 | USB | 1,250 → 1,242.1 (0.66%) | 1,500 → 1,458.0 (2.83%) |
| ESP32-S3 | USB | 3,250 → 3,218.5 (0.97%) | 3,500 → 3,382.7 (3.12%) |

The rate at which drops crossed 1% varied between runs. In 12-second captures, the C3 at 1,000, the C6 at 1,250, and the S3 at 3,250 UDP markers/s each exceeded 1%.

Keep 4/16 for collection at 100 UDP markers/s. For higher throughput under sustained load, rebuild Native with **16 records per batch and 64 queue slots**. At 3,500 requested UDP markers/s, 16/64 improved mean host throughput on all five receivers. The gain varied by chip and output. The larger buffers use **11,088 additional bytes of RAM** while a raw collection session is active. See the [buffer settings and verification steps](../tools/README.md#measuring-csi-capture-throughput).

## Compatibility limits

`wifi_raw` is stable on supported chips. It is not available on ESP32-C6 in any frontend. A saved `wifi_raw` selection on C6 is ignored. Use `ping`, `dns`, or `dns_tcp` for internal traffic, or `external` with a compatible sender.

On ESP32-C6 revision 0.1 with ESP-IDF 5.5.5, received ACKs produced invalid CSI after both Null Data and unicast ESP-NOW transmissions ([esp-idf#19062](https://github.com/espressif/esp-idf/issues/19062)). Padding the outgoing Null Data frame or increasing the ESP-NOW payload does not fix this: the returning ACK remains 14 bytes. The `wifi_raw` restriction applies to all C6 revisions until a working setup is validated. The hardware trials are in the [C5/C6 investigation](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5c6-short-frame-csi-investigation).

ESP32-C6 can receive valid CSI from unicast ESP-NOW and padded direct Null Data in `external`/HT20 mode. These measurements use the incoming frame itself. For either source, match the transmitter's PHY rate to the receiver's capture profile, and [check the sensing input](TROUBLESHOOTING.md#check-the-sensing-input) to confirm that CSI samples are accepted.

Detection results are in the [performance report](performance/README.md).
