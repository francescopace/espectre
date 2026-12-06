# ESPectre Manager

ESPectre sensors measure motion from the Wi-Fi packets they receive. This app sends those packets from Home Assistant at a steady rate. It also adds a panel where you pick each sensor's traffic source, its own packets (internal) or the app's traffic (external), and follow its diagnostics.

## Requirements

- Home Assistant OS, 64-bit (`aarch64` or `amd64`), with an administrator account and Internet access. Container, Core, Supervised, and 32-bit installations are not supported; on Home Assistant Container, use the [Docker image](https://github.com/francescopace/espectre/blob/main/tools/traffic_generator_docker/README.md) instead.
- ESPectre 3.0 or later (prereleases included) with the ESPHome or Native frontend, or an ESPHome device with the `espectre` component. The device must already be on Wi-Fi.
- Home Assistant must reach the devices by ping, or on UDP port 5555 if you use UDP. Pinging the multicast group needs ESPectre 3.1.0 or later. Older firmware only answers pings sent to its own IP address.
- To control a device from the panel, add it to Home Assistant through ESPHome or Native MQTT Discovery and keep its traffic entities enabled.

## Installation

1. Go to **Settings → Apps → Install app**.
2. Open **⋮ → Repositories**, add `https://github.com/francescopace/espectre`, and close the dialog.
3. Find **ESPectre Manager** and select **Install**. If it is not listed, select **⋮ → Check for updates**. The first installation takes a few minutes.
4. On **Info**, turn on **Start on boot** and **Watchdog**, then select **Start**.
5. Select **Open Web UI**, then select **Home Assistant** on the map. Choose **Multicast ping** for ESPectre 3.1.0 or later, or **Unicast ping** for older receivers. Select your recipients. Turn on **Show in sidebar** for quick access.

Home Assistant handles access to the panel, so there is no token to create and no router port to open. Leave protection mode on. Only administrators see the sidebar entry.

## Connect your devices

Open the web UI and select a sensor to see its current mode, IP and MAC addresses, firmware, uptime, and available traffic diagnostics. Device details show the Wi-Fi network, band, channel, and associated access point (BSSID) when available. Select **Open device in Home Assistant** to open the corresponding registry page. A solid line highlights the selected sensing path; a generator path also highlights the segment from Home Assistant to the receiver’s AP. A sensor card shows **Sensing** when occupancy is available and flags values below 70%.

If Home Assistant keeps multiple integration entries for the same station MAC after a firmware change, the map shows the active sensor and its associated access point. Sensors using the same AP BSSID share one AP on the map.

Drag between two devices, or use **Sensing path** in the sensor details. If the details panel is open, it shows the device you start dragging from the map or the device list. A new sensor-to-AP path prefers Wi-Fi Raw, then ping, then DNS. Change **Protocol** to choose another supported source. Only the associated AP is eligible. A raw link between ESPectre sensors switches the receiver to external. A TV, manual device, or AP can receive traffic from several sensors. Moving a sensor replaces its previous path. The manager checks device state after writes and reports failures.

If a sensor roams, its fixed Wi-Fi Raw peer may be on a different channel or band. Select the sender to see a warning when both radios report conflicting values. Choose **Use Wi-Fi Raw with AP** to switch to the associated AP. If Home Assistant reports an unknown traffic source and the destination entity still reports a fixed MAC, choose **Reset Wi-Fi Raw destination to AP**. The manager writes `auto` to the destination and waits for Home Assistant to confirm it. Once the source reports its mode again, you can also choose **Ping** for the AP path.

Select **Home Assistant** to choose multicast ping, unicast ping, multicast UDP, or unicast UDP and the recipients. Unicast sends one packet to each selected IPv4 address. Multicast sends one packet to the configured group, and other devices listening on that group can also receive it. The external ESPHome component reports its group through **CSI Traffic Multicast Group**. The manager rejects a multicast path to a sensor reporting a different group. If the receiver’s group is unknown, the recipient list flags it. Check the sensor’s configuration or select unicast. The generator starts when you select the first recipient and stops when you remove the last. After a restart it resumes sending to the saved recipients. Use stable DHCP assignments for unicast recipients.

Open **Devices** to choose from **Home Assistant devices**, **Discovered on the network (mDNS)**, or **Manual devices**. The add-on browses local IPv4 mDNS services in the background about once a minute while the manager is running after its first map visit. Discovered devices show their advertised model and manufacturer in the list, on the map, and in the details. The manager combines mDNS service metadata with UPnP descriptions that Home Assistant already has at the same IPv4 address. When only one field is available, the subtitle shows that field. For a device with no advertised hardware metadata, the manager looks up its globally assigned MAC prefix in the IEEE vendor table bundled with the add-on. The subtitle shows the registered network interface vendor when known. A private, locally administered, or unknown prefix leaves the local hostname in place. You can add or drag a discovered device just like a registered device. Entries sharing a current IP or MAC appear once, with Home Assistant taking precedence, followed by manual entries. Devices without either address stay separate. A placed mDNS device stays on the map when it stops advertising. To add a device manually, enter a name and a Wi-Fi MAC or local IPv4 address. Registry devices can be placed even before their network addresses are known. The map first shows the Home Assistant registry and any remembered addresses. A shared background task updates network addresses, access points, and sensor diagnostics every 20 seconds after the map is opened. Placement edits use the current inventory immediately. A path change updates the map as soon as the affected sensors confirm their settings. An unavailable device with no previously confirmed address can acquire one when it comes online. The manager matches UUIDs or MAC addresses against Home Assistant's Zeroconf (including Google Cast) and SSDP announcements, and uses device tracker, DHCP, and local ARP data. It attempts neighbor resolution for known local IPv4 addresses missing a MAC, including devices still in the inventory. Details show **Last known IP address** when a previously identified device no longer advertises its address and no current mapping is available. For Wi-Fi Raw, the receiver must use Wi-Fi on the sensor’s channel. A wired receiver’s Ethernet MAC cannot serve as its Wi-Fi destination. The device list, map cards, and device details show the model and manufacturer from Home Assistant when available. For a manual IPv4 address, the manager also tries to resolve its MAC over the local link. You can try a Wi-Fi Raw path to a device with a known Wi-Fi MAC even when its channel is unknown. A known channel or band mismatch blocks the path. Devices sharing a Wi-Fi network name can use different channels. Use **Sensing** and **Accepted CSI** to check reception after connecting. The map uses Home Assistant Wi-Fi entities, router tracker data, and available Wi-Fi diagnostics from mapped Meross LAN devices. Removing a destination switches its active senders to ping on their own APs.

The manager reads Home Assistant first. For Native sensors added through MQTT Discovery, it fills missing details from the retained device, health, Wi-Fi, and sensing messages on the broker already configured in Home Assistant. The panel labels uptime from retained MQTT health as **Last reported uptime**. New Native firmware publishes the BSSID of the connected AP. When the BSSID is unknown, the map shows a separate AP for that sensor. The project’s ESPHome examples include a **WiFi BSSID** entity. For a custom ESPHome configuration, expose a `wifi_info` text sensor with that name. Router trackers can also supply it.

To change a fixed Wi-Fi Raw peer on a supported sender, enable **CSI Traffic Target MAC** and **CSI Traffic Source** in Home Assistant. The project’s external ESPHome component labels the destination **Wi-Fi Raw Destination**. Select the associated AP to restore `auto`. For the component built into ESPHome 2026.12, expose the destination as shown below. The manager confirms both settings through Home Assistant and attempts to restore their previous values if a change fails. On an ESP32-C6, outgoing choices start with ping. The C6 can receive a Wi-Fi Raw path in external mode.

On upgrade, the manager imports the previous protocol and target addresses once. An existing map selection takes precedence, including an empty selection. The map keeps individual addresses and multicast groups even when Home Assistant has no matching device. Legacy lists containing both keep sending to both until you change the delivery mode. A fresh installation selects **Multicast ping** and starts with no recipients.

Under **Home Assistant → Recipients**, select a sensor or use **Recipient IPv4 address** to add an endpoint outside the device registry. Clear its checkbox to remove it. Enter a multicast group to send to that group directly. Switching to unicast removes group-only recipients. Before saving a change, the manager checks that the generator can send to every destination address. If an address fails this check, the panel reports it and restores the previous settings. Use the receiver’s traffic diagnostics to confirm delivery.

Select a sensor to choose its **Detector** and **Packet spacing** when supported. With **Lightweight**, select **Calibrate** and keep the sensing path still while calibration runs. **High Accuracy** uses a trained threshold.

The sensing arrow vibrates in proportion to the live **Movement** score shown in the sensor details. For traffic from Home Assistant, only the segment between the access point and the sensor vibrates. When both ends of a Wi-Fi Raw path report scores, the arrow uses the higher one. With reduced motion enabled, the arrow bends without animating. **Sensing** on the card shows sample coverage independently of movement.

Select a sensor on the map to inspect its packet rates and Wi-Fi signal. **Received** counts incoming packets, and **Accepted CSI** counts packets admitted for sensing.

In Wi-Fi Raw mode, the map shows **⚠ Below 10%** when coverage falls below 10%, including 0%. If coverage is unavailable, a measured accepted CSI rate of zero triggers the same warning. Select the sensor and check that the destination and the ESP32 are on the same Wi-Fi band and channel.

### What the panel does in the background

While the panel is open and visible, it presses each device's **Refresh Diagnostics** button about once a second to keep the numbers fresh. It stops when nobody has the panel open. The traffic keeps going either way. Devices without that button update on their own schedule. With the ESPHome `espectre` component, that means the diagnostics' `update_interval`, and without one they never update.

If the connection to Home Assistant drops, the panel reconnects by itself. It never retries a mode change on its own.

Home Assistant Ingress provides access to the panel. Sensor controls use Home Assistant services. The manager works with Direct HTTP disabled on the sensors.

### The ESPHome `espectre` component

With ESPHome 2026.12, expose the traffic source and destination on the sender so you can change its Wi-Fi Raw peer from the map. Merge these entries into the sensor’s YAML and update the device:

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

The destination text is available with the `auto` or `lltf` capture profile on senders that support Wi-Fi Raw. Omit it on ESP32-C6 and with the `ht_vht` profile. The map recognizes the text even with a custom name when Home Assistant exposes its validation attributes. Selecting the associated AP writes `auto`.

To expose live readings in the sensor details:

- Name the diagnostic sensors Generator Rate, Traffic TX Rate, Traffic RX Rate, CSI Accepted Rate, and CSI Temporal Occupancy. The occupancy sensor can also be called CSI Occupancy, after its `csi_occupancy` key.
- Add a template button named Refresh Diagnostics that runs `component.update` on the diagnostics, or set `update_interval` on them. The diagnostics publish nothing by themselves, so they need a refresh button or an update interval to publish readings.
- Add a `wifi_signal` sensor for the Wi-Fi signal reading.
- Expose a sensor named Movement Score to show live movement on the map.

```yaml
sensor:
  - platform: espectre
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

button:
  - platform: template
    name: Refresh Diagnostics
    entity_category: diagnostic
    on_press:
      - component.update: espectre_diagnostics
```

## Configuration

Save and restart the app after changing options. Home Assistant shows help text for each option. The names below are the keys in the YAML editor.

| Option | Default | Use |
| --- | --- | --- |
| `multicast_group` | empty | Group for selected multicast receivers. An empty value uses the imported group, or `239.255.0.1` for a new installation. |
| `port` | `5555` | Destination port for UDP traffic. The manager checks the receiver’s reported port before changing the path. For ESPHome receivers, a nonstandard port requires the **CSI Traffic UDP Port** entity. |
| `rate_pps` | `100` | Packets per second for each target, from `1` to `1000`. Match the devices' `csi_target_pps`. |
| `source_ip` | empty | Leave empty. Set it to one of the Home Assistant host's own IPv4 addresses only to force a network interface. |
| `multicast_ttl` | `8` | How many routers multicast can cross, from `1` to `255`. Use `1` to keep it on the local network. |
| `dscp` | `46` | Traffic class, from `0` to `63`. See [DSCP marking](#advanced-dscp-marking). |

Multicast sends one packet per group per cycle. Unicast sends one per selected address per cycle. Reserve individual addresses in DHCP. A receiver addressed both individually and through its group can get both packets.

To record for one minute while the app supplies traffic, use `./espectre collect --target RECEIVER_IP --no-udp --pps RATE --label LABEL --duration 60`. Match `RATE` to `rate_pps` and set `LABEL` to the condition you are recording, such as `empty`. To use the CLI’s own UDP sender, clear the app’s recipients or select unicast on the map and keep only the other receivers selected.

### Ping or UDP

Use `icmp` unless you have a reason not to. Each device answers every ping, and the answer keeps it transmitting while it measures. An empty room then stays quiet.

With `udp`, the devices receive markers and send almost nothing back. The access point will likely change how it transmits to a client that stays silent, and that alone can show up as motion in an empty room. The device's regular updates to Home Assistant are too sparse to help. Pick `udp` when airtime is tight and the devices already send steady traffic of their own, or when you need the multicast group on firmware older than 3.1.0.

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
- **A device is missing or its buttons are disabled:** make sure it comes from ESPHome or MQTT and its traffic source select is enabled. Select the sensor on the map for the reason.
- **A command is not confirmed:** check the current mode in the sensor details before retrying the path change.
- **The app runs but no CSI arrives:** check that the device is in external mode and that the rate, port, and multicast group match. With `icmp` on the multicast group, check the [firmware version](#requirements). Otherwise, try device IP addresses and look for client isolation or firewall rules.
- **The app stops with an ICMP socket error:** the host does not allow ping sockets. Select a UDP protocol under **Home Assistant** on the map and [open an issue](https://github.com/francescopace/espectre/issues) with the log.
- **Packets go out, but no motion is detected:** check **Received** and **Accepted CSI** in the sensor details, then check the device's diagnostics and calibration in the [troubleshooting guide](https://espectre.dev/guides/troubleshooting/#trouble-diagnostics). Watchdog restarts the app if it crashes, but it does not watch the sensors.

The log shows the settings at startup and new send errors once a minute. Updating the app does not change the ESPectre firmware or device settings.

## Standalone use

To run the generator without Home Assistant OS, use the [Docker image](https://github.com/francescopace/espectre/blob/main/tools/traffic_generator_docker/README.md). Its web UI sets these options, finds devices on the network, and switches their traffic source through ESPectre's Direct HTTP API.

You can also run the same [generator script](https://github.com/francescopace/espectre/blob/main/tools/home_assistant_addon/espectre_traffic_generator.py) without Home Assistant, using plain Python. Set `TARGETS`, `PROTOCOL`, `PORT`, `RATE`, `MULTICAST_TTL`, and `DSCP` in its configuration block, then run it from the repository root:

```bash
python3 tools/home_assistant_addon/espectre_traffic_generator.py run
```

Use `start`, `status`, and `stop` to run it in the background instead. Ping needs no special privileges on macOS. On Linux it needs root, or a group allowed by `net.ipv4.ping_group_range`. On Windows only UDP works.
