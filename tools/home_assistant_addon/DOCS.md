# ESPectre Manager

ESPectre sensors measure motion from the Wi-Fi packets they receive. ESPectre Manager shows those packets as paths on a map of your network. Drag between devices to choose where each sensor gets its traffic, send ping or UDP traffic from Home Assistant, and check that each sensor receives enough packets to sense motion. For a guided walkthrough with screenshots, see the [Home Assistant guide](https://espectre.dev/guides/home-assistant/).

## Requirements

- Home Assistant OS, 64-bit (`aarch64` or `amd64`), with an administrator account and Internet access. Container, Core, Supervised, and 32-bit installations are not supported; on Home Assistant Container, use the [Docker image](https://github.com/francescopace/espectre/blob/main/tools/traffic_generator_docker/README.md) instead.
- ESPectre 3.0 or later (prereleases included) with the ESPHome or Native frontend, or an ESPHome device with the `espectre` component built into ESPHome. The device must already be on Wi-Fi.
- Add each sensor to Home Assistant through the ESPHome integration or Native MQTT Discovery, and keep its traffic entities enabled.
- Home Assistant must reach the sensors by ping, or on UDP port 5555 if you use UDP.

Some features need newer firmware:

| Feature | ESPectre Native with MQTT Discovery | Component built into ESPHome |
| --- | --- | --- |
| Multicast ping | 3.1.0 or later | ESPHome 2026.11 or later |
| Wi-Fi Raw to a device other than the access point | 3.2.3 or later | ESPHome 2026.12 or later |
| Wi-Fi band selection on ESP32-C5 | 3.3.0 or later | ESPHome 2027.1 or later with the Wi-Fi band select |

Older firmware answers only pings sent to its own IP address, so use unicast ping for it. An ESP32-C6 can receive Wi-Fi Raw traffic but cannot send it.

## Installation

1. Go to **Settings → Apps → Install app**.
2. Open **⋮ → Repositories**, add `https://github.com/francescopace/espectre`, and close the dialog.
3. Find **ESPectre Manager** and select **Install**. If it is not listed, select **⋮ → Check for updates**. The first installation takes a few minutes.
4. On **Info**, turn on **Start on boot** and **Watchdog**, then select **Start**.
5. Select **Open Web UI**. Turn on **Show in sidebar** for quick access.

Home Assistant handles access to the panel, so there is no token to create and no router port to open. Leave protection mode on. Only administrators see the sidebar entry. The manager works with Direct HTTP disabled on the sensors.

### Upgrade from ESPectre Traffic Generator

ESPectre Manager replaces ESPectre Traffic Generator in place. Before updating, save the protocol and targets in the old app's **Configuration** tab. Manager imports saved settings on first start, including addresses that Home Assistant does not know. Lists that mix individual addresses and a multicast group keep sending to both until you change the delivery mode. Updating the app leaves the ESPectre firmware and device settings unchanged.

If you never saved the old defaults, Home Assistant can discard them during the update. Open the map immediately after updating. If you see **Traffic is stopped**, choose **Restore UDP multicast** to resume sending to `239.255.0.1` or your configured multicast group. Sensors that rely on this traffic cannot detect motion until the sender resumes.

Fresh installations show the same choice. Select **Start empty** to keep the generator idle with **Multicast ping** selected. Manager remembers your choice across restarts.

### Back up and restore the map

Starting with version 0.5.1, Manager automatically encrypts the saved map and the device address cache on first use. It keeps the key in `/data/map.key`. A copy of `manager.json` or `device-addresses.json` alone cannot reveal device addresses. Anyone with a copy of the entire data folder also has the key, so keep app backups private.

Restore the app data from a single backup. If the key is missing or does not match, or if Manager cannot recognize a saved file, startup stops and the unreadable file stays intact. To return to version 0.5.0, restore a backup from before the update.

## Sensing paths

Drag between two devices, or select a sensor and use **Sensing path** in its details. Each sensor has one path, so a new path replaces the previous one. The manager waits for the sensors to confirm each change. If a change fails, it restores the previous settings and reports the error.

- **Sensor to its access point.** The sensor sends its own traffic. A new path uses Wi-Fi Raw when the sensor supports it, then ping, then DNS. Change **Protocol** to choose another one. Only the access point the sensor is connected to is available.
- **Sensor to another Wi-Fi device.** The sensor sends Wi-Fi Raw frames to the device's Wi-Fi MAC address. Both must use the same band and channel. A wired device's Ethernet MAC does not work. A TV, manual device, or access point can receive traffic from several sensors.
- **Sensor to another ESPectre sensor.** The sender uses Wi-Fi Raw, and the receiver switches to external traffic. If Home Assistant loses control of the receiver, the manager keeps the path in place. Retry the change when the receiver is available so the manager can switch it back to ping.
- **Home Assistant to sensors.** See [traffic from Home Assistant](#traffic-from-home-assistant).

If a device's channel is unknown, you can still try the path. Check **Accepted CSI** afterwards. A known band or channel mismatch blocks the path. Removing a device from the map switches its senders to ping on their own access points.

### Wi-Fi Raw after roaming

A sensor that roams to another access point can end up on a different channel or band from its Wi-Fi Raw peer. Select either device to see a warning when the manager detects a mismatch. The fixed destination stays in place. To follow the sender’s current access point instead, select the sender and choose **Use Wi-Fi Raw with AP**. You can do this even when both devices still share a channel. If Home Assistant reports an unknown traffic source while the destination still holds a fixed MAC, choose **Reset Wi-Fi Raw destination to AP**.

### Fixed Wi-Fi Raw destinations

To send Wi-Fi Raw frames to a device other than the access point, the sender must let Home Assistant change its destination:

- **Native firmware:** enable **CSI Traffic Source** and **CSI Traffic Target MAC**.
- **Component built into ESPHome:** add the entities shown in [the ESPHome `espectre` component](#the-esphome-espectre-component).

Selecting the access point again writes `auto` to the destination.

If the sender's destination is missing and an external receiver has no visible traffic source, Manager blocks changes that could leave the receiver without traffic. Restore the sender's destination entity in Home Assistant, wait for the map to refresh, and retry. If the sender only supports its own access point, assign the external receiver a source first.

## Traffic from Home Assistant

Select **Home Assistant** on the map, choose a protocol, and tick the sensors under **Recipients**. Each recipient switches to external traffic. The generator starts with the first recipient and stops when you remove the last. After a restart it resumes sending to the saved recipients.

| Protocol | Use it for |
| --- | --- |
| Multicast ping | Recommended. One stream for all receivers that meet the [firmware requirements](#requirements). |
| Unicast ping | Older receivers, or networks where multicast does not arrive. |
| Multicast UDP, unicast UDP | Networks where airtime is tight; see [ping or UDP](#ping-or-udp). |

Unicast sends one packet to each recipient's IPv4 address, so reserve those addresses in DHCP. Multicast sends one packet to the group, and any device listening on that group also receives it. The manager rejects a multicast recipient that reports a different group, and flags recipients whose group is unknown.

To add a receiver that is not in Home Assistant, enter its address under **Recipient IPv4 address**. If the manager recognizes that address as a sensor, select the sensor under **Recipients** so the manager can check compatibility and set its traffic source. You can also enter a multicast group. Switching to unicast removes group-only recipients. Before saving, the manager checks that it can send to every address. If one fails, the panel reports it and keeps the previous settings.

## Add devices to the map

Open **Devices** to place a device on the map. A device must be on the map before a sensor can use it as a Wi-Fi Raw destination.

- **Home Assistant devices** come from the device registry.
- **Discovered on the network (mDNS)** lists devices that advertise local services. The manager browses about once a minute while the map is in use. A placed device stays on the map when it stops advertising.
- **Manual devices** need a name and a Wi-Fi MAC address. You can enter a local IPv4 address instead if the manager can resolve it to a MAC address.

A device that appears in more than one list is shown once, and the Home Assistant entry wins. The manager finds addresses through Home Assistant's discovery data, device trackers, and the host's local network. If a device stops reporting its address, its details show **Last known IP address**.

## Sensor details

Select a sensor to see its traffic mode, addresses, firmware, uptime, Wi-Fi network, band, channel, and access point. **Open device in Home Assistant** opens its device page.

- **Received** counts incoming packets per second, and **Accepted CSI** counts those with valid CSI.
- **Sensing** on the card shows how well usable samples cover the sensing window. The card flags values below 70%. In Wi-Fi Raw mode, it shows **⚠ Below 10%** when coverage falls below 10%, or when coverage is unknown and no CSI is accepted. Check that both radios use the same band and channel.
- **Movement** shows the live movement score, and the path arrow vibrates with it. With reduced motion enabled, the arrow bends without moving.
- **Detector** and **Packet spacing** change the sensing settings when the sensor offers them. With **Lightweight**, select **Calibrate** and keep the room still while calibration runs. The button stays disabled while Home Assistant reports that calibration is active. **High Accuracy** uses a trained threshold.

For Native sensors, the manager fills in details Home Assistant lacks from the sensor's retained MQTT messages. Uptime from those messages is labeled **Last reported uptime**.

Sensors connected to the same access point share one access point on the map. The manager needs each sensor's access point address (BSSID) for this. Native firmware publishes it, and the project's ESPHome examples include a **WiFi BSSID** entity. In your own ESPHome YAML, add a `wifi_info` text sensor with that name. Without a BSSID, the sensor gets its own access point on the map.

### Changing the Wi-Fi band

Select an ESP32-C5 on the map. Under **Protocol**, choose **Wi-Fi Band**, review the connection warning, and choose **Apply**. **Auto** lets the device choose between **2.4 GHz** and **5 GHz**. **Connected band** and **Wi-Fi channel** show the actual connection when available. Selecting a band still lets the device choose an access point on that band. Pinning a BSSID selects a specific access point radio. Check any fixed BSSID or channel before forcing a different band.

The control requires one enabled **WiFi Band Mode** configuration select on the sensor in Home Assistant. Renaming its entity ID is fine. ESPectre Manager uses Home Assistant’s built-in `select.select_option` service.

Changing bands can leave the sensor offline. With either firmware, the manager shows **Reconnecting…** and waits up to 90 seconds to confirm the new connection. Other sensors remain available. The select can update before Wi-Fi reconnects. If the sensor returns with a different selection, the manager displays the selection reported by the sensor. A timeout leaves the outcome unconfirmed. Verify the selection and channel once the sensor is online.

The device handles recovery. The manager never changes the band back or restarts the sensor.

- **Native with MQTT Discovery** restores the previous selection, including **Auto**, if it cannot obtain an IP address on a compatible band within 60 seconds. This works even when MQTT and Home Assistant are unreachable. Rebooting restores the configured startup policy.
- **ESPHome** uses its configured Wi-Fi recovery, including a fallback access point and `reboot_timeout` when enabled. Restarting the device restores **Auto**.

For a custom ESPHome 2027.1 or later configuration on ESP32-C5, leave `wifi.band_mode` unset or set it to `AUTO`. Merge this select into your existing YAML.

```yaml
select:
  - platform: wifi
    band_mode:
      name: WiFi Band Mode
```

A Wi-Fi Raw destination must share the sender’s band and channel. The manager warns about known conflicts before applying the change and keeps a fixed destination intact. After reconnecting, check the access point, channel, and **Sensing** coverage. Low CSI coverage can indicate a path problem even on a working Wi-Fi connection. It never triggers radio rollback. To follow the associated access point again, select **Use Wi-Fi Raw with AP** on the sender.

### Create a dashboard for an ESPectre sensor

1. Add your sensor to Home Assistant through ESPHome or ESPectre Native MQTT Discovery. Enable the traffic source selector so the sensor appears on the map, and expose **Motion** or **Movement Score**.
2. Select the sensor on the map and choose **Create dashboard**. The manager looks up the sensor’s entity IDs in Home Assistant and skips readings and controls it cannot identify unambiguously.
3. Choose **Open dashboard**. Home Assistant adds the dashboard to the sidebar for administrators. Change who can see it under **Settings → Dashboards**.

Home Assistant uses built-in cards. Edit them in Home Assistant to change the layout or add newly enabled entities. Choosing **Create dashboard** again preserves your edits. If creation stops before the cards are saved, check **Settings → Dashboards** for an empty dashboard before retrying.

With the built-in ESPHome component, use **Motion**, **Movement Score**, **Detection Profile**, **Threshold**, **Recalibrate**, and **Calibrating** for the entities you expose. See the example below for the diagnostic names. **CSI Accepted Rate** counts samples before temporal admission.

The graph shows the last 30 minutes when Home Assistant records **Movement Score**. Use **Refresh Diagnostics** or configure a diagnostic `update_interval` in ESPHome for fresh readings.

See the [illustrated walkthrough](https://espectre.dev/guides/home-assistant/#ha-dashboard). Without the manager, follow the [manual setup](https://espectre.dev/guides/home-assistant/#ha-manual) with the same YAML template.

### What the panel does in the background

While the panel is open and visible, it presses each device's **Refresh Diagnostics** button about once a second to keep the numbers fresh. When the last panel closes or becomes hidden, diagnostic requests stop and map discovery pauses after two missed polls. The traffic keeps going either way. Devices without that button update on their own schedule. With the ESPHome `espectre` component, that means the diagnostics' `update_interval`, and without one they never update.

If the connection to Home Assistant drops, the panel reconnects by itself. It never retries a mode change on its own.

### The ESPHome `espectre` component

With the component built into ESPHome 2026.12 or later, expose the traffic source and destination on the sender so you can change its Wi-Fi Raw peer from the map. Merge these entries into the sensor’s YAML and update the device:

```yaml
select:
  - platform: espectre
    traffic_generator_mode:
      name: CSI Traffic Source

text:
  - platform: espectre
    traffic_generator_target_mac:
      name: CSI Traffic Target MAC
```

The destination text works with the `auto` or `lltf` capture profile on senders that support Wi-Fi Raw. Omit it on ESP32-C6 and with the `ht_vht` profile. The map recognizes it under any name.

To show live readings in the sensor details:

- Name the diagnostic sensors Generator Rate, Traffic TX Rate, Traffic RX Rate, CSI Accepted Rate, and CSI Temporal Occupancy. The occupancy sensor can also be called CSI Occupancy, after its `csi_occupancy` key.
- Add a template button named Refresh Diagnostics that runs `component.update` on the diagnostics, or set `update_interval` on them. The diagnostics publish nothing by themselves.
- Add a `wifi_signal` sensor for the Wi-Fi signal reading.
- On ESPHome 2026.12 or later, use `wifi_info` to show **WiFi Channel** and **WiFi BSSID** on the map. The channel helps you check Wi-Fi Raw paths. The BSSID groups sensors by access point.
- Expose a sensor named Movement Score to show live movement on the map.

```yaml
sensor:
  - platform: espectre
    movement:
      name: Movement Score
    diagnostics:
      id: espectre_diagnostics
      generator_rate:
        name: Generator Rate
      traffic_tx_rate:
        name: Traffic TX Rate
      traffic_rx_rate:
        name: Traffic RX Rate
      csi_accepted_rate:
        name: CSI Accepted Rate
      csi_occupancy:
        name: CSI Temporal Occupancy
  - platform: wifi_signal
    name: WiFi Signal
  - platform: wifi_info
    channel:
      name: WiFi Channel

text_sensor:
  - platform: wifi_info
    bssid:
      name: WiFi BSSID

button:
  - platform: template
    name: Refresh Diagnostics
    entity_category: diagnostic
    on_press:
      - component.update: espectre_diagnostics
```

## Configuration

Choose the protocol and recipients on the map. The app's **Configuration** tab holds the network settings. Save and restart the app after changing them. Home Assistant shows help text for each option. The names below are the keys in the YAML editor.

| Option | Default | Use |
| --- | --- | --- |
| `multicast_group` | empty | Group for multicast recipients. An empty value uses the imported group, or `239.255.0.1` for a new installation. |
| `port` | `5555` | Destination port for UDP traffic. The manager checks the port each receiver reports. For ESPHome receivers, a nonstandard port requires the **CSI Traffic UDP Port** entity. |
| `rate_pps` | `100` | Packets per second for each target, from `1` to `1000`. Match the devices' `csi_target_pps`. |
| `source_ip` | empty | Leave empty. Set it to one of the Home Assistant host's own IPv4 addresses only to force a network interface. |
| `multicast_ttl` | `8` | How many routers multicast can cross, from `1` to `255`. Use `1` to keep it on the local network. |
| `dscp` | `46` | Traffic class, from `0` to `63`. See [DSCP marking](#advanced-dscp-marking). |

Multicast sends one packet per group per cycle. Unicast sends one per recipient per cycle. A receiver that is both a unicast recipient and a group member can get both packets.

To record for one minute while the app supplies traffic, use `./espectre collect --target RECEIVER_IP --no-udp --pps RATE --label LABEL --duration 60`. Match `RATE` to `rate_pps` and set `LABEL` to the condition you are recording, such as `empty`. To use the CLI’s own UDP sender instead, remove that receiver from the app's recipients.

### Ping or UDP

Use ping unless you have a reason not to. Each device answers every ping, and the answer keeps it transmitting while it measures. An empty room then stays quiet.

With UDP, the devices receive markers and send almost nothing back. The access point will likely change how it transmits to a client that stays silent, and that alone can show up as motion in an empty room. The device's regular updates to Home Assistant are too sparse to help. Pick UDP when airtime is tight and the devices already send steady traffic of their own, or when you need the multicast group on firmware that cannot answer multicast ping.

Ping uses roughly twice the airtime of UDP. The [airtime estimates](https://github.com/francescopace/espectre/blob/main/docs/CSI.md#network-impact-and-airtime) have the numbers.

### Switches, VLANs, and routed networks

Switches do not count against the TTL. Only routers do. Across VLANs, device IP addresses are usually the simplest option: allow routing and ICMP Echo, or UDP port `5555`, between Home Assistant and the devices. Multicast across routers also needs multicast forwarding, IGMP, and a TTL of at least the number of routers plus one. A higher TTL will not get traffic past a firewall or client isolation.

If traffic never arrives, or stops after a few minutes, look at multicast filtering on the access point, IGMP snooping, and the VLAN's IGMP querier. If Home Assistant has more than one network interface and sends from the wrong one, set `source_ip`.

### Advanced: DSCP marking

Leave `dscp` at `46` (Expedited Forwarding) unless your network has a QoS policy to match, or you want to try Best Effort (`0`). Enter a DSCP value, not an IP TOS byte. A bigger number is not always a higher priority, and plenty of equipment ignores the marking anyway. [RFC 8325](https://www.rfc-editor.org/rfc/rfc8325) explains how it maps to Wi-Fi.

## Troubleshooting

- **The app is not listed or fails to install:** check the host architecture and the Supervisor log in **Settings → System → Logs**.
- **The app stops right away:** its **Log** tab names the invalid option. If `source_ip` is set, try clearing it.
- **The panel cannot reach Home Assistant:** make sure Home Assistant Core is running, then update or rebuild the app.
- **The panel says the session expired:** reload the page.
- **A sensor is missing or its controls are disabled:** make sure it comes from ESPHome or MQTT and its traffic source entity is enabled. Select the sensor on the map for the reason.
- **A Wi-Fi Raw path to a device is not offered:** check the device's Wi-Fi MAC, band, and channel, and the sender's [fixed destination entities](#fixed-wi-fi-raw-destinations).
- **A change is not confirmed:** check the current mode in the sensor details before trying again.
- **Multicast ping is rejected:** the receiver needs newer firmware; see [requirements](#requirements). Select unicast ping instead.
- **The app runs but no CSI arrives:** check that the device is in external mode and that the rate, port, and multicast group match. Otherwise, try unicast and look for client isolation or firewall rules.
- **Traffic is stopped because the host cannot open an ICMP socket.** The map stays available and keeps your saved recipients. Select **Home Assistant** on the map and change **Generator protocol** from **Unicast ping** to **Unicast UDP** or from **Multicast ping** to **Multicast UDP**. To keep using ping, restore the host's ICMP permissions and restart the app.
- **Packets go out, but no motion is detected:** check **Received** and **Accepted CSI** in the sensor details, then check the device's diagnostics and calibration in the [troubleshooting guide](https://espectre.dev/guides/troubleshooting/#trouble-diagnostics). Watchdog restarts the app if it crashes, but it does not watch the sensors.

The log shows the settings at startup and new send errors once a minute.

## Standalone use

To run the generator without Home Assistant OS, use the [Docker image](https://github.com/francescopace/espectre/blob/main/tools/traffic_generator_docker/README.md). Its web UI sets these options, finds devices on the network, and switches their traffic source through ESPectre's Direct HTTP API.

You can also run the same [generator script](https://github.com/francescopace/espectre/blob/main/tools/home_assistant_addon/espectre_traffic_generator.py) without Home Assistant, using plain Python. Set `TARGETS`, `PROTOCOL`, `PORT`, `RATE`, `MULTICAST_TTL`, and `DSCP` in its configuration block, then run it from the repository root:

```bash
python3 tools/home_assistant_addon/espectre_traffic_generator.py run
```

Use `start`, `status`, and `stop` to run it in the background instead. Ping needs no special privileges on macOS. On Linux it needs root, or a group allowed by `net.ipv4.ping_group_range`. On Windows only UDP works.
