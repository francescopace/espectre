# ESPectre ESPHome frontend

The ESPHome frontend turns ESPectre into a YAML component with Home Assistant entities. This guide covers Wi-Fi setup, entities, adoption, and builds. For installation, placement, and the first detection check, start with the [setup guide](../../../../docs/SETUP.md).

Most of this guide describes the external `espectre` component loaded from this repository through `external_components`. **ESPectre 3.2.0 deprecated the external component. ESPectre 3.3.0 will remove it.** If you maintain your own YAML, see [moving to the built-in component](#moving-to-the-built-in-component).

## Getting started

ESPectre needs an IPv4 address on Wi-Fi. Leave IPv4 enabled even if you also use IPv6. This applies to both components, including when Direct is off.

After flashing, configure Wi-Fi with one of these provisioning paths:

| Method | How |
|--------|-----|
| USB | Use Improv Serial with `./espectre provision --ssid MyNetwork` or any Improv Serial-compatible web flasher, such as the [ESPectre web flasher](https://espectre.dev/tools/flash/) |
| Captive portal | Connect to the `ESPectre Fallback` network and finish setup in the browser |

The default chip examples keep the SSID, password, and BSSID out of YAML. After provisioning, Improv Serial returns a link to Device settings on those images.

On ESP32-S2, Improv Serial uses the ESPHome logger's USB CDC console by default. The external component requires ESPHome 2026.12.0b4 or later for this configuration because earlier versions can truncate Improv replies. For a board connected through a USB-to-UART bridge, set `logger.hardware_uart` to `UART0`. UART provisioning has no additional version requirement.

If a previous build still lists `espressif/esp_tinyusb` in its generated dependency lockfile, run `./espectre esphome build --chip s2 --clean` once from the repository root.

Once Wi-Fi is set up, Home Assistant discovers the device through ESPHome.

If the device roams between access points, you can pin it to one without editing YAML or rebooting; see [mesh Wi-Fi instability](../../../../docs/TROUBLESHOOTING.md#mesh-wi-fi-instability). The pin survives restarts. The component always stops ESPHome's periodic roaming scans, because each one takes the radio off-channel for seconds and interrupts sensing; losing the access point still triggers a normal reconnect. If a new pin fails, the device goes back to the previous one. The requests are in [Wi-Fi scan and BSSID selection](../../../../docs/API.md#wi-fi-scan-and-bssid-selection).

Official images add the last three MAC bytes to the ESPHome hostname, for example `espectre-a1b2c3.local`. This lets one image serve multiple devices on the same network. The Home Assistant device and entity IDs use the same suffix.

<a id="integration-surface"></a>

## ESPHome integration

Declaring `espectre:` creates the [entities](#integrated-entities) automatically.

The device also runs ESPectre's Direct HTTP API next to the ESPHome API. Direct offers the same controls plus local management and raw CSI collection; find it with `./espectre devices --frontend esphome`. See the [API reference](../../../../docs/API.md) and [discovery reference](../../../../docs/DISCOVERY.md).

Direct is on by default. To keep only the ESPHome API and entities, turn it off:

```yaml
espectre:
  direct_api: false
```

This turns off Direct requests, live telemetry, raw CSI streaming, and ESPectre discovery. The ESPHome API and entities keep working.

Changes made through Direct show up in Home Assistant right away. Wi-Fi credentials, OTA, and API encryption stay under ESPHome's control. Renaming the device in ESPectre does not change the ESPHome hostname or entity IDs.

<a id="configuration-surface"></a>

## Sensing configuration

Sensing options go under `espectre:`, with the names, defaults, and ranges listed in [shared sensing options](../../../../docs/SDK.md#shared-sensing-options). The full YAML schema is in [__init__.py](components/espectre/__init__.py). See [tuning essentials](../../../../docs/TROUBLESHOOTING.md#tuning-essentials) for what to adjust.

Set the capture profile in YAML and rebuild to change it:

```yaml
espectre:
  csi_capture_profile: lltf # auto (default), lltf, or ht-vht
```

The profile cannot be changed from Home Assistant or Direct. The `wifi_raw` source needs `auto` or `lltf`. See [capture profiles](../../../../docs/CSI.md#capture-profiles) for what each value selects.

### Diagnostic telemetry

Diagnostic sensors update only when you press `Refresh Diagnostics`. Direct also reports performance, memory, and detector timing; see [API diagnostics](../../../../docs/API.md#diagnostics). To read the rates, see [check the sensing input](../../../../docs/TROUBLESHOOTING.md#check-the-sensing-input).

### Detection profile selection

```yaml
wifi:
  band_mode: AUTO  # ESP32-C5 only; optional because AUTO is the default

espectre:
  detection_algorithm: lightweight  # or high_accuracy
```

On ESP32-C5, `wifi.band_mode` accepts `2.4GHz`, `5GHz`, or `AUTO` (default). Other chips use 2.4 GHz.

`detection_algorithm` is only the starting profile. The `detector_select` entity changes it live and remembers the choice. Switching to Lightweight starts a calibration, shown by `calibration_active_sensor`. See [detection profile](../../../../docs/TROUBLESHOOTING.md#detection-profile) to choose.

At boot, the threshold starts from the selected profile's SDK default: High Accuracy uses `0.5`, and Lightweight adapts its fitted base threshold through startup calibration. Manual threshold changes last until recalibration or reboot.

## Entity customization

### Integrated entities

| Sensor config | Type | Default name | Description |
|---------------|------|--------------|-------------|
| `movement_sensor` | sensor | `Movement Score` | Current movement score (0.0–1.0), published every `evaluation_interval_ms` |
| `motion_sensor` | binary_sensor | `Motion Detected` | Edge-driven motion state; resets to idle when sensing stops or CSI restarts |
| `threshold_number` | number | `Threshold` | Runtime probability threshold (0.0–1.0) |
| `motion_on_hits_number` | number | `Motion On Hits` | Consecutive motion readings required to report motion. See the [accepted range for both counts](../../../../docs/API.md#sensing-update-and-calibration). |
| `motion_off_hits_number` | number | `Motion Off Hits` | Consecutive idle readings required to clear motion |
| `detector_select` | select | `Detection Profile` | Runtime `lightweight` / `high_accuracy` selection |
| `traffic_generator_target_mac_text` | text | `Wi-Fi Raw Destination` | Set a peer MAC or `auto` for the associated AP. Available on Wi-Fi Raw senders using `auto` or `lltf`. |
| `traffic_generator_mode_select` | select | `CSI Traffic Source` | Runtime `ping` / `dns` (UDP) / `dns_tcp` / `wifi_raw` / `external` selection |
| `csi_traffic_multicast_group_sensor` | text sensor | `CSI Traffic Multicast Group` | IPv4 multicast group the receiver listens to |
| `csi_traffic_udp_port_sensor` | sensor | `CSI Traffic UDP Port` | UDP port the receiver listens on for external traffic |
| `csi_sample_spacing_select` | select | `CSI Packet Spacing` | Runtime `half_slot` / `distinct` packet spacing |
| `sensing_switch` | switch | `Sensing Enabled` | Enables or pauses sensing through the common command engine; publishes the runtime state at startup |
| `recalibrate_button` | button | `Recalibrate` | Starts runtime recalibration |
| `calibration_active_sensor` | binary_sensor | `Calibration Active` | Whether calibration is running (read-only) |
| `diagnostics_button` | button | `Refresh Diagnostics` | Publishes the latest cached diagnostic sample on demand |
| `generator_rate_sensor` | sensor | `Generator Rate` | Successful internal generator sends; zero in external mode |
| `traffic_rate_sensor` | sensor | `Traffic TX Rate` | Station network packets accepted by the driver |
| `traffic_rx_rate_sensor` | sensor | `Traffic RX Rate` | Station network packets delivered by the driver |
| `csi_callback_rate_sensor` | sensor | `CSI Callback Rate` | Raw CSI callback rate; diagnostic-only |
| `csi_accepted_rate_sensor` | sensor | `CSI Accepted Rate` | Raw identity-accepted capture rate before temporal admission; diagnostic-only |
| `csi_admitted_rate_sensor` | sensor | `CSI Admitted Rate` | Rate admitted to the detector's temporal grid; diagnostic-only |
| `csi_filtered_rate_sensor` | sensor | `CSI Filtered Rate` | Capture rejection rate; diagnostic-only |
| `csi_missing_rate_sensor` | sensor | `CSI Missing Slot Rate` | Missing detector slots per second; diagnostic-only |
| `csi_excess_rate_sensor` | sensor | `CSI Excess Rate` | Non-selected same-slot candidates per second, including candidates replaced by one nearer the slot center; diagnostic-only |
| `csi_stale_rate_sensor` | sensor | `CSI Stale Rate` | Packets discarded as stale per second; diagnostic-only |
| `csi_out_of_order_rate_sensor` | sensor | `CSI Out-of-Order Rate` | Duplicate or backward-timestamp packets discarded per second; diagnostic-only |
| `csi_occupancy_sensor` | sensor | `CSI Temporal Occupancy` | Valid-slot occupancy of the active detector window, `0` once no CSI packet has been admitted for one window; diagnostic-only |
| `wifi_channel_sensor` | sensor | `WiFi Channel` | Current associated Wi-Fi channel; diagnostic-only, with zero decimal places and `measurement` state class |
| `wifi_rssi_sensor` | sensor | `WiFi RSSI` | Current associated Wi-Fi RSSI; diagnostic-only |

All entities support standard ESPHome options such as `name`, `internal`, `icon`, and `disabled_by_default`. The `movement_sensor` also supports ESPHome [sensor filters](https://esphome.io/components/sensor/#sensor-filters):

```yaml
espectre:
  movement_sensor:
    name: "Living Room Movement"
    internal: true
    icon: "mdi:sine-wave"
    filters:
      - multiply: 100
      - clamp:
          min_value: 0
          max_value: 100
      - round: 1
  motion_sensor:
    name: "Living Room Motion"
    icon: "mdi:motion-sensor"
  threshold_number:
    name: "Living Room Threshold"
```

Use `internal: true` on `movement_sensor` when you want to keep the binary motion entity for automations without publishing the raw score to Home Assistant.

## Home Assistant integration

Before updating an existing device to ESPHome 2026.12, update Home Assistant to 2026.9.0 or later. Older versions remove and recreate the device's entities, which can delete helpers that use them. Rolling back to ESPHome 2026.11 or earlier can reset small ESPHome preferences such as switch states. See the [ESPHome upgrade checklist](https://esphome.io/blog/2026/12/16/esphome-2026-12/#upgrade-checklist).

Once the device is flashed and connected to Wi-Fi:

1. Home Assistant discovers it through ESPHome
2. Go to **Settings** -> **Devices & Services** -> **ESPHome**
3. Configure the discovered device
4. The default entities are added automatically

How entities update:

- Writable entities always show the value the device is using, even after a rejected change.
- Movement Score updates at every evaluation (250 ms by default). Motion Detected reports its initial state as soon as sensing is ready, then updates when the state changes.
- Threshold also updates after calibration and when Lightweight lowers it automatically.

Movement Score produces a lot of history. To keep the recorder small, exclude `sensor.*_movement_score` rather than slowing the evaluation interval.

To manage configuration and OTA updates, adopt the device in ESPHome Device Builder. The adopted configuration builds from the GitHub `main` branch and reports version `0.0.0-main`. To stay on a release, use a prebuilt image instead: download `espectre-esphome-<channel-or-version>-<chip>-ota.bin` from GitHub Releases and upload it:

```bash
./espectre esphome flash --chip c6 --device espectre-<mac-suffix>.local --firmware espectre-esphome-3.2.0-esp32c6-ota.bin
```

An older installation without the MAC suffix is still at `espectre.local` for this upload. Afterwards, use `espectre-<mac-suffix>.local`.

### Dashboard examples

In [ESPectre Manager](https://espectre.dev/guides/home-assistant/#ha-dashboard), select your sensor on the map, choose **Create dashboard**, then **Open dashboard**. The manager uses the sensor’s actual entity IDs and includes the readings and controls it can identify. You can edit the built-in cards in Home Assistant. Existing dashboards keep your changes.

![ESPectre Home Assistant dashboard with motion history, threshold, Recalibrate, and diagnostics](../../../../docs/web/assets/images/guides/home-assistant-dashboard.png)

For [manual setup](https://espectre.dev/guides/home-assistant/#ha-manual), paste the [same YAML template](../../../../tools/home_assistant_addon/home-assistant-dashboard.yaml) into the raw configuration editor of a new, empty dashboard. Match each entity ID to **Settings → Devices & services → Entities** and remove missing rows before saving. Official images add a MAC suffix, and a name clash can add a suffix such as `_2`.

## Traffic configuration

Traffic settings go under `espectre:`. See [traffic sources](../../../../docs/CSI.md#traffic-sources) for how they work.

### Internal traffic generator

```yaml
espectre:
  csi_target_pps: 100
  traffic_generator_mode: ping
  traffic_generator_target_ip: "" # Empty uses the gateway; set an IPv4 address to override
```

The `traffic_generator_mode_select` entity changes the source at runtime, including `external`, and the device remembers it. ESP32-C6 does not offer `wifi_raw`; see [compatibility limits](../../../../docs/CSI.md#compatibility-limits).

### External traffic mode

On Home Assistant OS, ESPectre Manager can send the traffic and switch devices to external mode from its panel. See the [web guide](https://espectre.dev/guides/home-assistant/#ha-traffic-generator) and the [add-on documentation](../../../../tools/home_assistant_addon/DOCS.md).

To use external traffic in YAML:

```yaml
espectre:
  csi_target_pps: 100
  traffic_generator_mode: external
  csi_traffic_multicast_group: "239.255.0.1"
```

Raw collection needs Direct; see the [`collect` command](../../../../docs/CLI.md#collect). Collection switches the device to external mode, and it stays there afterwards.

### Sample spacing

On a busy channel, packets can arrive in back-to-back pairs and leave the slot before each pair empty. `distinct` lets the earlier packet fill it:

```yaml
espectre:
  csi_sample_spacing: distinct # Default: half_slot
```

The YAML value is where the device starts. The `csi_sample_spacing_select` entity and Direct change it at runtime, and the device remembers the last choice.

See [low occupancy](../../../../docs/TROUBLESHOOTING.md#low-occupancy) for when to use it.

## Build and consumption

The `release`, `preview`, and `develop` channels publish a full-flash image and an OTA image for each chip. Both detection profiles are included; Lightweight is the starting one.

If the device runs an official image, [install your first personal build over USB](../../../../docs/SETUP.md#official-images-and-personal-builds). Official images reject unsigned OTA updates and images signed with your own key. You can enable ESPHome's `signed_ota_verification` in your personal build for subsequent updates.

### The component built into ESPHome

Since ESPHome 2026.10, sensing needs only the built-in `espectre` component. ESPHome 2026.12.3 selects SDK 3.2.2 by default. Official ESPectre 3.2.x images still use the external component. See the [ESPHome documentation](https://esphome.io/components/espectre/) and the [website guide](https://espectre.dev/guides/esphome/) for supported options and examples.

For a Seeed Studio XIAO ESP32-C3, C5, C6, or S3, start with the [XIAO example](examples/espectre-xiao.yaml). Set `xiao_board` to your model and add your Wi-Fi credentials and API encryption key to `secrets.yaml`. Home Assistant shows motion, calibration, and movement score. The traffic source selector makes the device visible on the ESPectre Manager map. Keep the existing **Calibrating** name to preserve your automations.

For the RockBase NM-CYD-C5 touchscreen, import the [standalone example](examples/espectre-cyd-c5.yaml) into ESPHome 2026.11.0 or later. The graph, touch controls, and Home Assistant work with Direct HTTP off. The [NM-CYD-C5 guide](examples/NM-CYD-C5/USAGE-NM-CYD-C5.md) covers USB installation, Wi-Fi setup, and the optional Direct add-on.

To use the [browser tools](https://espectre.dev/tools/) and CLI over Direct HTTP, add `espectre_direct` to your Wi-Fi configuration. Load only the add-on from Git. Keep a single top-level `espectre:` block for built-in sensing.

```yaml
external_components:
  - source:
      type: git
      url: https://github.com/francescopace/espectre
      ref: "3.2.4"
      path: src/cpp/frontend/esphome/components
    components: [espectre_direct]

espectre:

espectre_direct:
```

**Upgrading Direct with ESPHome 2026.12.2 or later.** Set `ref: "3.2.4"` and remove any `sdk.version` pin. SDK 3.2.3 cannot use mDNS 1.16.1. Both `ref: "3.2.3"` and `sdk: {version: "3.2.3"}` select that incompatible SDK. This restriction applies when Direct is enabled.

Since ESPectre 3.2.3, the add-on uses the SDK from its own Git or local checkout. A release tag pins both together. For development builds, use `ref: develop` and remove `refresh: never` so ESPHome can fetch updates. If you copy the add-on without the SDK, ESPHome selects the SDK.

| Option | Default | Meaning |
|--------|---------|---------|
| `port` | `62587` | Port of the Direct API. A custom port is advertised over DNS-SD. **Find devices** needs another device on the default port to start a search. |
| `raw_csi` | `true` | Offer CSI collection |
| `sdk` | SDK from the add-on checkout, if present | Set either `version` for an exact registry release or `path` for a local SDK. The minimum depends on the built-in component. |

The built-in component sets a minimum SDK version even if you leave both motion counts at their defaults or omit the number entities. The SDK must also support the mDNS version selected by ESPHome. **For ESPHome 2026.12.3 with Direct, use ESPectre 3.2.4.**

| Built-in motion hit range | Minimum SDK for Direct |
|---------------------------|------------------------|
| No motion hit controls, or 1 through 20 | 3.2.0 |
| 1 through 255 | 3.2.3, with `RuntimeConfig::motion_hits_max` and `RuntimeControlSink::motion_hits_max` |

Leave `sdk` unset to use the matching checkout. To select a published registry release instead, set `espectre_direct.sdk.version` to an exact version. The add-on checks the motion hit range during code generation. Dependency resolution can still fail if the SDK excludes the selected mDNS version. For example, SDK 3.2.0 excludes mDNS 1.15.0 when Direct is enabled.

For a local SDK, point `sdk.path` to the directory containing `espectre_sdk.h` in a checkout or extracted SDK bundle. Any directory name works. ESPHome resolves relative paths from the main YAML and then from the included package. To override the checkout without editing YAML, set `ESPECTRE_SDK_ROOT` to the absolute SDK directory. Explicit YAML settings take priority.

ESPHome applies `esp32.framework.components` last. A `francescopace/espectre` entry there overrides even `espectre_direct.sdk`. Remove that entry to let Direct select the SDK. If you keep it, use a compatible `ref` or local `path`. ESP-IDF resolves relative paths from the generated `<build>/src/idf_component.yml`. With a Git `source`, `path` names a repository subdirectory, so use an exact release tag as the `ref` for a component that supports 255 readings.

ESPHome may warn that the SDK version was `replaced by None` when switching from a registry version to a directory. Check the `francescopace/espectre` dependency in the generated manifest to confirm which SDK it selected.

The add-on provides device and sensing resources, live events, CSI collection, and discovery. It passes changes to the built-in component. Threshold changes are temporary. To expose a control through Direct, declare the corresponding entity in YAML. Direct can request recalibration without a button entity.

| ESPHome | Changes through the Direct API |
|---------|-------------------------------|
| 2026.10 | Recalibration and the traffic source with `select.traffic_generator_mode` |
| 2026.11 and later | Also threshold, motion hits, detection profile, packet spacing, and sensing, each with its own entity |
| 2026.12 and later | Also the Wi-Fi Raw destination when the target MAC entity is enabled |

On ESPHome 2026.12 or later, add the [optional CSI Traffic Target MAC entity](examples/espectre-traffic-target-mac.yaml) to change the Wi-Fi Raw destination in Home Assistant or through Direct. Use it with the `auto` or `lltf` capture profile on ESP32, S2, S3, C3, and C5. Omit it on ESP32-C6 and with `ht_vht`.

With SDK 3.2.3 or later, Direct reports the smaller of the built-in component’s `MOTION_HITS_MAX` and the active runtime limit in `capabilities.limits.motion_hits`. Upgrading the SDK alone leaves older components at 1 through 20. SDK 3.2.0 through 3.2.2 omit the range from [capabilities](../../../../docs/API.md#capabilities) and work only with components that require at most 20 hits.

Scanning for access points and setting or clearing a BSSID pin in Device settings requires `espectre_direct` from ESPectre 3.2.3 or later and SDK 3.2.2 or later. Upgrading the SDK alone leaves older add-ons with read-only Wi-Fi status. The add-on saves the pin once the device connects to the selected access point and obtains an IPv4 address. A timeout restores the previous pin. Opening a raw CSI stream during verification or rollback returns HTTP `409`. Retry once the change finishes.

The device name, Wi-Fi credentials, and MQTT are not available through the add-on. Manage them in the YAML.

### Moving to the built-in component

These steps cover ESPHome 2026.12.3. **If you use Home Assistant, [upgrade it to 2026.9.0 or later first](https://esphome.io/blog/2026/12/16/esphome-2026-12/#upgrade-checklist).** Older versions recreate the device's entities when you update to ESPHome 2026.12. Keep a copy of the working YAML and note which entities your automations use. The built-in component creates only the entities you declare.

1. Remove the external `espectre` source. If you also use other external components, keep their entries. Keep one top-level `espectre:` block and remove `direct_api` from it. For the browser tools or CLI, [add only `espectre_direct`](#the-component-built-into-esphome) from ESPectre 3.2.4.
2. Convert the settings below. Keep your Wi-Fi and API configuration, including the existing encryption key. Both components require IPv4.
3. Move the entities to their own platforms. Merge entries into existing lists such as `sensor:` and `select:`. Preserve names and YAML IDs used in automations, and check the resulting Home Assistant entity IDs after installation.
4. Validate the YAML in Device Builder. When switching from an official image to your own build, install over USB.

#### Sensing settings

| External setting | Built-in equivalent |
|---|---|
| `segmentation_window_size_ms: 1000` | `window_size: 1000ms` |
| `evaluation_interval_ms: 250` | `evaluation_interval: 250ms` |
| `lowpass_enabled`, `lowpass_cutoff` | `lowpass_filter: {enabled: true, cutoff: 10Hz}` |
| `hampel_enabled`, `hampel_window`, `hampel_threshold` | `hampel_filter: {enabled: true, window: 7, threshold: 3}` |
| `csi_capture_profile: ht-vht` | `csi_capture_profile: ht_vht` |
| `motion_on_hits`, `motion_off_hits` | Each accepts 1–20 in ESPHome 2026.12.3. Values above 20 require retuning, even with a newer SDK. |
| `traffic_generator_target_ip: ""` | Omit the option to use the gateway. Set a unicast IP only for `ping`, `dns`, or `dns_tcp`. |
| `traffic_generator_target_mac: auto` | Omit the option to use the access point. The runtime text entity still accepts `auto`. |
| `csi_traffic_multicast_group` | Keep this option only with `traffic_generator_mode: external`. |

The time and filter values above are examples. Keep your existing values and include the units. Wi-Fi Raw and its target MAC setting require an `auto` or `lltf` capture profile on ESP32, S2, S3, C3, or C5. An ESP32-C6 can receive Wi-Fi Raw traffic in `external` mode.

#### Entities and diagnostics

| External component, under `espectre:` | Built-in component |
|----------------------------------------|--------------------|
| `movement_sensor` | `sensor` platform, `movement` |
| `motion_sensor`, `calibration_active_sensor` | `binary_sensor` platform, `motion` and `calibrating` |
| `threshold_number`, `motion_on_hits_number`, `motion_off_hits_number` | `number` platform, `threshold`, `motion_on_hits`, and `motion_off_hits` |
| `detector_select`, `traffic_generator_mode_select`, `csi_sample_spacing_select` | `select` platform, `detection_algorithm`, `traffic_generator_mode`, and `csi_sample_spacing` |
| `traffic_generator_target_mac_text` | ESPHome 2026.12 or later, [`text` platform, `traffic_generator_target_mac`](examples/espectre-traffic-target-mac.yaml), on Wi-Fi Raw senders |
| `sensing_switch` | `switch` platform, `sensing` |
| `recalibrate_button` | `button` platform |
| `traffic_rate_sensor`, `traffic_rx_rate_sensor`, `csi_missing_rate_sensor` | Under `sensor` → `diagnostics`, use `traffic_tx_rate`, `traffic_rx_rate`, and `csi_missing_slot_rate` |
| Generator, callback, accepted, excess, and occupancy sensors | Under `sensor` → `diagnostics`, drop the `_sensor` suffix |
| `diagnostics_button` | Use a template button with `component.update` on the diagnostics ID, or set a polling interval |
| `wifi_channel_sensor` | ESPHome 2026.12 or later, `wifi_info` sensor, `channel` |
| `wifi_rssi_sensor` | ESPHome's `wifi_signal` sensor |

ESPHome 2026.12.3 omits the admitted, filtered, stale, and out-of-order rates and the multicast group and UDP port sensors. Check dashboards and automations that use them. Diagnostics default to on-demand updates. Set `update_interval` or [request a sample with a button](https://esphome.io/components/espectre/#diagnostic-sensors).

For ESPectre Manager, expose **CSI Traffic Source** so the device appears on the map. This example also lets Manager track calibration, show the connected access point, and compare received packets with accepted CSI. Both the map and dashboard recognize **Calibrating** and **Calibration Active**. Use one name and keep it when updating an existing sensor. If you already have a block for the same platform, merge the fields into it.

```yaml
binary_sensor:
  - platform: espectre
    calibrating:
      name: Calibration Active

select:
  - platform: espectre
    traffic_generator_mode:
      name: CSI Traffic Source

sensor:
  - platform: espectre
    diagnostics:
      update_interval: 10s
      traffic_rx_rate:
        name: Traffic RX Rate
      csi_accepted_rate:
        name: CSI Accepted Rate
      csi_occupancy:
        name: CSI Temporal Occupancy
  - platform: wifi_info
    channel:
      name: WiFi Channel

text_sensor:
  - platform: wifi_info
    bssid:
      name: WiFi BSSID
```

The [complete entity example](https://espectre.dev/guides/esphome/#esphome-entities) also includes motion, movement score, threshold, detection profile, sensing, and recalibration. The [ESPHome documentation](https://esphome.io/components/espectre/) lists every option and platform.

### As an ESPHome external component

Each chip's default example includes `espectre-source-github.yaml` to load the external component from GitHub.

```yaml
external_components:
  - source:
      type: git
      url: https://github.com/francescopace/espectre
      path: src/cpp/frontend/esphome/components
    components: [espectre]
```

Omit `ref` to follow the default branch, or set a tag or commit to pin the component. An empty `ref: ""` is invalid.

`esphome.project.version` sets the firmware version (up to 31 bytes). If you omit it, a numeric `ref` such as `3.0.0-rc1` is used. The SDK version is separate; see [versioning](../../../../docs/SDK.md#versioning).

Repository development selects `espectre-source-local.yaml` instead, which resolves the same component from the local checkout:

```yaml
external_components:
  - source:
      type: local
      path: ../components
    components: [espectre]
```

### Repository CLI

See the [CLI reference](../../../../docs/CLI.md) for all options.

```bash
./espectre esphome build --chip c6 --clean
./espectre esphome flash --chip c6
./espectre esphome config --chip c6
./espectre esphome monitor --chip c6 --device /dev/cu.usbmodemXXXX
```

On Windows, use `.\espectre.cmd esphome ...` from the repository root and pass a COM port such as `COM5` to `--device` when serial access is needed.

The CLI builds the chip's example YAML with the component from your local checkout, and sets the version from `git describe`. Use `flash` to upload without building and `monitor` for logs.

## Hardware and packaging notes

### Build toolchain

The ESPHome examples use the native ESP-IDF backend from the ESPHome version pinned in [`requirements.txt`](../../../../requirements.txt). [`__init__.py`](components/espectre/__init__.py) registers this directory with ESP-IDF's component manager. Its [`CMakeLists.txt`](components/espectre/CMakeLists.txt) compiles the selected SDK through the shared SDK build definition at [`CMakeLists.txt`](../../CMakeLists.txt). No toolchain override or separate library is needed.

### Automatic SDK configuration

The component sets the CSI, Wi-Fi, buffer, and lwIP options it needs in [__init__.py](components/espectre/__init__.py), and sends runtime logs to the ESPHome logger. Put board-specific overrides under `esp32.framework.sdkconfig_options`.

The examples use Improv Serial instead of BLE provisioning, which saves flash and memory and avoids radio contention. Keep it that way unless you need BLE.

### Flash size and partitions

The firmware fits in 4 MB of flash with OTA and uses the default partition table. You can override it with `esp32.partitions` if needed.

## ESPHome-specific troubleshooting

For sensing and connection problems, see the [troubleshooting guide](https://espectre.dev/guides/troubleshooting/) and, for the device log and configuration options, the [troubleshooting reference](../../../../docs/TROUBLESHOOTING.md). If the board does not enter download mode, see [web flash](../../../../docs/SETUP.md#web-flash-no-coding-required).

### Bluetooth proxy and CSI occupancy

Bluetooth and Wi-Fi share the radio, so a Bluetooth proxy can lower CSI occupancy. If it does, compare with Bluetooth disabled first. For a proxy that only forwards advertisements, these experimental settings had the smallest impact in our tests. Merge them into your existing configuration:

```yaml
esp32:
  cpu_frequency: 240MHz
  framework:
    type: esp-idf
    sdkconfig_options:
      CONFIG_ESP_COEX_SW_COEXIST_ENABLE: n

bluetooth_proxy:
  active: false

esp32_ble_tracker:
  software_coexistence: false
  scan_parameters:
    interval: 100ms
    window: 5ms
    duration: 5min
    active: false
    continuous: true

espectre:
  traffic_generator_mode: wifi_raw
```

- The `sdkconfig_options` line is required. With ESPHome 2026.8.2 and ESP-IDF 5.5.5, `software_coexistence: false` alone left ESP-IDF coexistence enabled, even after a clean build.
- Run **Clean Build Files**, rebuild, and install. The generated SDK configuration must contain `# CONFIG_ESP_COEX_SW_COEXIST_ENABLE is not set`.
- `bluetooth_proxy.active: false` turns off active GATT connections but still forwards advertisements. `scan_parameters.active: false` selects passive scanning.
- Short scan windows receive fewer advertisements. Check that the BLE devices you rely on still report.
- Active GATT connections were not tested with these settings. For `wifi_raw` limits, see [compatibility limits](../../../../docs/CSI.md#compatibility-limits).

The tests for [issue #165](https://github.com/francescopace/espectre/issues/165) used one ESP32-S3 at 240 MHz, a fixed position and access point, and `wifi_raw` at 100 pps. Each run lasted 60–120 seconds, and the first 15 seconds were excluded:

| Scan window / interval | Scan type | Tracker coexistence | ESP-IDF coexistence | Mean CSI occupancy per run |
|------------------------|-----------|---------------------|---------------------|----------------------------|
| BLE disabled | — | — | — | 94.1%, 88.8%, 94.0% |
| 320 / 320 ms | Active | On | On | 52.3% |
| 30 / 320 ms | Passive | On | On | 53.2% |
| 10 / 100 ms | Passive | On | On | 53.3%, 54.4% |
| 5 / 100 ms | Passive | On | On | 53.6%, 51.9% |
| 10 / 100 ms | Active | On | On | 54.0% |
| 10 / 100 ms | Passive | Off | On | 56.7% |
| 5 / 100 ms | Passive | Off | On | 56.5% |
| 30 / 320 ms | Passive | Off | Off | 84.4% |
| 10 / 100 ms | Passive | Off | Off | 88.5%, 87.6% |
| 5 / 100 ms | Passive | Off | Off | 93.4%, 91.1%, 92.6% |

In the final two-minute run with the 5 ms window, the proxy still received 433 advertisements from 26 devices. The 10 ms window received about twice as many, with lower occupancy. These are short tests on one board and network, not a general compatibility result.

### View logs

The runtime logs an `IDLE | csi:` or `MOTION | csi:` status line every second. It appears on USB serial and in `esphome logs` when the `espectre.runtime` tag allows INFO messages.

```bash
esphome logs <your-config>.yaml
esphome logs <your-config>.yaml --device espectre.local
./espectre monitor --port /dev/cu.usbmodem*
```

## Implementation map

The frontend uses public SDK headers. See [building against an SDK bundle](../../../../docs/CLI.md#building-against-an-sdk-bundle) for builds against an extracted SDK bundle and [frontend layer](../../../../docs/ARCHITECTURE.md#srccppfrontend) for source groups and ownership.

This section is for component maintainers. `sensing_schema.py` is generated from the SDK schema; CMake checks that it matches the selected SDK before compiling.

- [`__init__.py`](components/espectre/__init__.py): YAML schema, validation, codegen, native ESP-IDF component registration, and ESPHome build flags
- [`CMakeLists.txt`](components/espectre/CMakeLists.txt): native ESP-IDF bridge to the shared SDK build definition
- [`espectre.cpp`](components/espectre/espectre.cpp), [`espectre.h`](components/espectre/espectre.h): ESPHome adapter over the shared runtime frontend controller
- [`sensor_publisher.cpp`](components/espectre/sensor_publisher.cpp): movement and motion publishing
- [`threshold_number.cpp`](components/espectre/threshold_number.cpp): runtime threshold control
- [`motion_hits_number.cpp`](components/espectre/motion_hits_number.cpp): runtime motion-hit debounce control
- [`detector_select.cpp`](components/espectre/detector_select.cpp): persisted runtime detector selection
- [`sensing_switch.cpp`](components/espectre/sensing_switch.cpp): sensing lifecycle control
- [`recalibrate_button.cpp`](components/espectre/recalibrate_button.cpp): runtime recalibration action
- [`traffic_mode_select.cpp`](components/espectre/traffic_mode_select.cpp): runtime traffic generator mode control
- [`sample_spacing_select.cpp`](components/espectre/sample_spacing_select.cpp): runtime CSI sample spacing control
- [`espectre_direct/`](components/espectre_direct/): SDK selection and Direct API support for built-in sensing
- [`examples/`](examples/): production and local-development configurations for ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6, plus a link to the Home Assistant dashboard template
