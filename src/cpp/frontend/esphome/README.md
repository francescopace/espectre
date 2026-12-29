# ESPectre ESPHome frontend

The ESPHome frontend gives Home Assistant users motion detection as ESPHome entities. Sensing comes from the [`espectre` component built into ESPHome](https://esphome.io/components/espectre/). This repository adds the `espectre_direct` add-on for the browser tools and the CLI, the example configurations, and the official images. For installation, placement, and the first detection check, start with the [setup guide](../../../../docs/SETUP.md).

All examples require ESPHome 2026.12.0 or later. The external component that earlier releases loaded from this repository is gone; see [moving from the external component](#moving-from-the-external-component).

## Getting started

ESPectre needs an IPv4 address on Wi-Fi even when Direct is off. Leave IPv4 enabled if you also use IPv6.

After flashing an official image, configure Wi-Fi with one of these provisioning paths:

| Method | How |
|--------|-----|
| USB | Use Improv Serial with `./espectre provision --ssid MyNetwork` or any Improv Serial-compatible web flasher, such as the [ESPectre web flasher](https://espectre.dev/tools/flash/) |
| Captive portal | Connect to the `ESPectre Fallback` network and finish setup in the browser |

The examples used to build the official images keep the SSID, password, and BSSID out of YAML. When Improv Serial returns the device address, the web flasher links to Device settings.

On ESP32-S2, Improv Serial uses the ESPHome logger's USB CDC console by default. The Direct add-on in the examples includes the [USB descriptor fix](../../../../docs/RELEASING.md#review-workarounds-when-dependencies-change) for macOS. For a board connected through a USB-to-UART bridge, set `logger.hardware_uart` to `UART0` instead.

If a previous build still lists `espressif/esp_tinyusb` in its generated dependency lockfile, run `./espectre esphome build --chip s2 --clean` once from the repository root.

Once Wi-Fi is set up, Home Assistant discovers the device through ESPHome.

While sensing runs, the built-in component stops ESPHome's periodic roaming scans, because each one takes the radio off-channel for seconds and interrupts sensing. Losing the access point still triggers a normal reconnect.

Official images add the last three MAC bytes to the ESPHome hostname, for example `espectre-a1b2c3.local`. This lets one image serve multiple devices on the same network. The Home Assistant device and entity IDs use the same suffix.

<a id="integration-surface"></a>

## ESPHome integration

`espectre:` runs sensing. The examples declare their [shared entities](examples/espectre-entities.yaml) under the corresponding ESPHome platforms. Examples that support `wifi_raw` also include the [target MAC text entity](examples/espectre-traffic-target-mac.yaml).

The `espectre_direct` add-on runs ESPectre's Direct HTTP API next to the ESPHome API. Direct offers the same sensing controls plus live telemetry and raw CSI collection; find the device with `./espectre devices --frontend esphome`. See the [API reference](../../../../docs/API.md) and [discovery reference](../../../../docs/DISCOVERY.md).

The official images include the add-on. To keep only the ESPHome API and entities, leave it out; see [the Direct API add-on](#the-direct-api-add-on).

Changes made through Direct show up in Home Assistant right away. Wi-Fi credentials, the device name, OTA, and API encryption stay under ESPHome's control.

<a id="configuration-surface"></a>

## Sensing configuration

Sensing options go under `espectre:`. The [ESPHome documentation](https://esphome.io/components/espectre/) lists every option; [shared sensing options](../../../../docs/SDK.md#shared-sensing-options) gives their defaults and ranges. See [tuning essentials](../../../../docs/TROUBLESHOOTING.md#tuning-essentials) for what to adjust.

Set the capture profile in YAML and rebuild to change it:

```yaml
espectre:
  csi_capture_profile: lltf # auto (default), lltf, or ht_vht
```

The profile cannot be changed from Home Assistant or Direct. The `wifi_raw` source needs `auto` or `lltf`. See [capture profiles](../../../../docs/CSI.md#capture-profiles) for what each value selects.

### Experimental HT40 sensing

Use an SDK that includes the [HT40 options](../../../../docs/CSI.md#experimental-ht40). The [Direct API add-on](#the-direct-api-add-on) uses the SDK from its checkout by default. With the built-in component alone, check the SDK version ESPHome selects and override `francescopace/espectre` in `esp32.framework.components` if needed.

Both bands default to 20 MHz. Merge the lines for the bands you want into your YAML and rebuild. On ESP32-C5, you can enable either band or both.

```yaml
esp32:
  framework:
    type: esp-idf
    sdkconfig_options:
      CONFIG_ESPECTRE_HT40_PAIRS_2G: y  # All supported chips
      CONFIG_ESPECTRE_HT40_PAIRS_5G: y  # ESP32-C5 only
```

Keep `csi_capture_profile: auto` and use an access point that sends HT40 unicast traffic to the sensor. With `wifi_raw`, `auto` still selects LLTF20. Hardware validation for HT40 on ESPHome is pending.

### Diagnostic telemetry

In the examples, the diagnostic sensors update only when you press `Refresh Diagnostics`. Direct also reports performance, memory, and detector timing; see [API diagnostics](../../../../docs/API.md#diagnostics). To read the rates, see [check the sensing input](../../../../docs/TROUBLESHOOTING.md#check-the-sensing-input).

### Wi-Fi band on ESP32-C5

In ESPectre Manager, open the C5 sensor and choose **Wi-Fi Band**. The Home Assistant entity is **WiFi Band Mode**. **Auto** lets Wi-Fi choose the band. **2.4 GHz** and **5 GHz** restrict the radio to that band. **WiFi Channel** shows the current connection, and **WiFi BSSID** identifies the connected access point. Pinning a BSSID restricts which access point can be used, so check that it broadcasts on the requested band.

The C5 image and repository CLI include the selector when ESPHome provides it (2027.1+). To enable it in an adopted C5 example, set `enable_wifi_band_mode: true` under `substitutions:`. Leave it off on ESPHome 2026.12. In your own ESPHome 2027.1+ configuration, add the following entities and leave `wifi.band_mode` unset or set it to `AUTO`.

```yaml
select:
  - platform: wifi
    band_mode:
      name: WiFi Band Mode
sensor:
  - platform: wifi_info
    channel:
      name: WiFi Channel
text_sensor:
  - platform: wifi_info
    bssid:
      name: WiFi BSSID
```

Changing bands restarts the radio. ESPHome can publish the selected mode before reconnecting. Check the actual channel once the device is online. If it cannot reconnect, recovery depends on the configured fallback AP and `wifi.reboot_timeout`. Rebooting restores **Auto**. Only Native has a 60-second rollback. For Wi-Fi Raw, verify that the [destination](#internal-traffic-generator) still shares the sensor’s band and channel.

To fix the band in YAML instead, omit the selector (set `enable_wifi_band_mode: false` in the C5 example) and set `wifi.band_mode` to `2.4GHz` or `5GHz`. Other supported chips use 2.4 GHz.

### Detection profile selection

```yaml
espectre:
  detection_algorithm: lightweight  # or high_accuracy
```

`detection_algorithm` is only the starting profile. The `Detection Profile` select changes it live and remembers the choice. Switching to Lightweight starts a calibration, shown by `Calibration Active`. See [detection profile](../../../../docs/TROUBLESHOOTING.md#detection-profile) to choose.

At boot, the threshold starts from the selected profile's SDK default: High Accuracy uses `0.5`, and Lightweight adapts its fitted base threshold through startup calibration. Manual threshold changes last until recalibration or reboot.

## Entity customization

### Entities of the examples

| Platform and key | Name in the examples | Description |
|------------------|----------------------|-------------|
| `sensor`, `movement` | `Movement Score` | Current movement score (0.0–1.0), published every `evaluation_interval` |
| `binary_sensor`, `motion` | `Motion Detected` | Motion state, published when it changes |
| `binary_sensor`, `calibrating` | `Calibration Active` | Whether calibration is running |
| `number`, `threshold` | `Threshold` | Runtime probability threshold (0.0–1.0) |
| `number`, `motion_on_hits` | `Motion On Hits` | Consecutive readings required to report motion (default 4) |
| `number`, `motion_off_hits` | `Motion Off Hits` | Consecutive readings required to clear motion (default 3) |
| `select`, `detection_algorithm` | `Detection Profile` | Runtime `lightweight` / `high_accuracy` selection |
| `select`, `traffic_generator_mode` | `CSI Traffic Source` | Runtime `ping` / `dns` (UDP) / `dns_tcp` / `wifi_raw` / `external` selection |
| `text`, `traffic_generator_target_mac` | `CSI Traffic Target MAC` | Optional `wifi_raw` destination. See [internal traffic generator](#internal-traffic-generator) for availability and setup. |
| `select`, `csi_sample_spacing` | `CSI Packet Spacing` | Runtime `half_slot` / `distinct` packet spacing |
| `switch`, `sensing` | `Sensing Enabled` | Enables or pauses sensing |
| `button` | `Recalibrate` | Starts runtime recalibration |
| `button` (template) | `Refresh Diagnostics` | Publishes the latest diagnostic sample on demand |
| `sensor`, `diagnostics`, `generator_rate` | `Generator Rate` | Successful internal generator sends; zero in external mode |
| `sensor`, `diagnostics`, `traffic_tx_rate` | `Traffic TX Rate` | Station network packets accepted by the driver |
| `sensor`, `diagnostics`, `traffic_rx_rate` | `Traffic RX Rate` | Station network packets delivered by the driver |
| `sensor`, `diagnostics`, `csi_callback_rate` | `CSI Callback Rate` | Raw CSI callback rate |
| `sensor`, `diagnostics`, `csi_accepted_rate` | `CSI Accepted Rate` | Raw identity-accepted capture rate before temporal admission |
| `sensor`, `diagnostics`, `csi_missing_slot_rate` | `CSI Missing Slot Rate` | Missing detector slots per second |
| `sensor`, `diagnostics`, `csi_excess_rate` | `CSI Excess Rate` | Non-selected same-slot candidates per second, including candidates replaced by one nearer the slot center |
| `sensor`, `diagnostics`, `csi_occupancy` | `CSI Temporal Occupancy` | Valid-slot occupancy of the active detector window |
| `select` (`wifi`), `band_mode` | `WiFi Band Mode` | Temporary band preference on ESP32-C5 with ESPHome 2027.1+ |
| `sensor` (`wifi_info`), `channel` | `WiFi Channel` | Current Wi-Fi channel on ESP32-C5 |
| `text_sensor` (`wifi_info`), `bssid` | `WiFi BSSID` | MAC address of the connected access point |
| `sensor` (`wifi_signal`) | `WiFi RSSI` | Current associated Wi-Fi RSSI |

The names match the entities of earlier ESPectre images, so dashboards and automations keep working after an update.

ESPHome 2026.12.0 and 2026.12.1 accept 1–20 readings for both motion counts. The [development build](#build-toolchain) includes [ESPHome #24572](https://github.com/esphome/esphome/pull/24572) and accepts 1–255 in YAML and the Home Assistant number entities. For Direct, check `capabilities.limits.motion_hits` and the [SDK requirements](#the-direct-api-add-on).

All entities support standard ESPHome options such as `name`, `internal`, `icon`, and `disabled_by_default`. The movement sensor also supports ESPHome [sensor filters](https://esphome.io/components/sensor/#sensor-filters). In your own YAML, declare only the entities you want:

```yaml
sensor:
  - platform: espectre
    movement:
      name: "Living Room Movement"
      internal: true
      icon: "mdi:sine-wave"
      filters:
        - multiply: 100
        - clamp:
            min_value: 0
            max_value: 100
        - round: 1

binary_sensor:
  - platform: espectre
    motion:
      name: "Living Room Motion"
      icon: "mdi:motion-sensor"

number:
  - platform: espectre
    threshold:
      name: "Living Room Threshold"
```

Use `internal: true` on the movement sensor when you want to keep the binary motion entity for automations without publishing the raw score to Home Assistant.

A configuration that extends an example can follow one of its entities with the ESPHome `copy` platform, as [espectre-s3-led.yaml](examples/espectre-s3-led.yaml) does for the motion state.

## Home Assistant integration

Before updating an existing device to ESPHome 2026.12, update Home Assistant to 2026.9.0 or later. Older versions remove and recreate the device's entities, which can delete helpers that use them. Rolling back to ESPHome 2026.11 or earlier can reset small ESPHome preferences such as switch states. See the [ESPHome upgrade checklist](https://esphome.io/blog/2026/12/16/esphome-2026-12/#upgrade-checklist).

Once the device is flashed and connected to Wi-Fi:

1. Home Assistant discovers it through ESPHome
2. Go to **Settings** -> **Devices & Services** -> **ESPHome**
3. Configure the discovered device
4. The entities of the configuration are added automatically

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

For the official ESPHome examples, replace the template’s `csi_admitted_rate` row with `csi_accepted_rate`, which counts samples before temporal admission. Keep `wifi_channel` on ESP32-C5. On other chips, replace it with `csi_temporal_occupancy`.

## Traffic configuration

Traffic settings go under `espectre:`. See [traffic sources](../../../../docs/CSI.md#traffic-sources) for how they work.

### Internal traffic generator

```yaml
espectre:
  csi_target_pps: 100
  traffic_generator_mode: ping
  # traffic_generator_target_ip: 192.168.1.10 # Default: the gateway
```

The `CSI Traffic Source` select changes the source at runtime, including `external`, and the device remembers it. For `wifi_raw`, set `espectre.traffic_generator_target_mac` to `auto` to follow the associated access point (the default), or to a unicast MAC address to send to another sensor. ESP32-C6 does not support `wifi_raw`. See [compatibility limits](../../../../docs/CSI.md#compatibility-limits).

On ESP32, S2, S3, C3, and C5, change the destination from Home Assistant using `CSI Traffic Target MAC`, or through Direct using Monitor or the CLI. The built-in component saves the destination across restarts. To omit this control, for example when selecting the `ht_vht` capture profile, set:

```yaml
substitutions:
  enable_traffic_target_mac: false
```

### External traffic mode

On Home Assistant OS, ESPectre Manager can send the traffic and switch devices to external mode from its panel. See the [web guide](https://espectre.dev/guides/home-assistant/#ha-traffic-generator) and the [add-on documentation](../../../../tools/home_assistant_addon/DOCS.md).

To use external traffic in YAML:

```yaml
espectre:
  csi_target_pps: 100
  traffic_generator_mode: external
  csi_traffic_multicast_group: "239.255.0.1"
```

Raw collection needs the Direct API add-on; see the [`collect` command](../../../../docs/CLI.md#collect). Collection switches the device to external mode, and it stays there afterwards.

### Sample spacing

On a busy channel, packets can arrive in back-to-back pairs and leave the slot before each pair empty. `distinct` lets the earlier packet fill it:

```yaml
espectre:
  csi_sample_spacing: distinct # Default: half_slot
```

The YAML value is where the device starts. The `CSI Packet Spacing` select and Direct change it at runtime, and the device remembers the last choice.

See [low occupancy](../../../../docs/TROUBLESHOOTING.md#low-occupancy) for when to use it.

## Build and consumption

The `release`, `preview`, and `develop` channels publish a full-flash image and an OTA image for each chip. They are built from the examples: the built-in component, the Direct API add-on, and both detection profiles, with Lightweight as the starting one.

The example YAML and normal Device Builder builds are not signed, and a device with an official image rejects them over OTA. Install the first one over USB (see [official images and personal builds](../../../../docs/SETUP.md#official-images-and-personal-builds)), or enable ESPHome's `signed_ota_verification` with your own key.

### The Direct API add-on

The built-in component has no Direct API. The `espectre_direct` add-on in this repository adds it, so the [browser tools](https://espectre.dev/tools/) and the CLI commands that talk to the device work:

```yaml
external_components:
  - source:
      type: git
      url: https://github.com/francescopace/espectre
      ref: main
      path: src/cpp/frontend/esphome/components
    components: [espectre_direct]

espectre:

espectre_direct:
```

With ESPHome 2026.12.2 or later, use `ref: main` and remove `sdk.version`. Tag `3.2.3` and `sdk: {version: "3.2.3"}` fail to build there because SDK 3.2.3 does not support mDNS 1.16.1.

From ESPectre 3.2.3, the add-on uses the SDK from its own Git or local checkout. To keep both versions fixed, set `ref` to the full SHA of a `main` commit that supports mDNS 1.16.1. With ESPHome 2026.12.1 or earlier, you can also use tag `3.2.3`. For development builds, use `ref: develop` to update both together. If you copy the add-on without the SDK, ESPHome selects the SDK.

| Option | Default | Meaning |
|--------|---------|---------|
| `port` | `62587` | Port of the Direct API. A custom port is advertised over DNS-SD. **Find devices** needs another device on the default port to start a search. |
| `raw_csi` | `true` | Offer CSI collection |
| `sdk` | SDK from the add-on checkout, if present | Set either `version` for an exact registry release or `path` for a local SDK. The minimum depends on the built-in component. |

Choose an SDK that supports both ESPHome’s mDNS version and the built-in component’s full motion hit range, even if you keep the default counts.

| Built-in motion hit range | Minimum SDK for motion hit support |
|---------------------------|------------------------|
| No motion hit controls, or 1 through 20 | 3.2.0 |
| 1 through 255 | 3.2.3, with `RuntimeConfig::motion_hits_max` and `RuntimeControlSink::motion_hits_max` |

Leave `sdk` unset to use the matching checkout. With ESPHome 2026.12.1 or earlier, you can pin a published registry release with `espectre_direct.sdk.version`, for example `sdk: {version: "3.2.3"}`. The add-on checks motion hit support during code generation. ESP-IDF checks the mDNS dependency during the build. If an override is incompatible, remove it or select a compatible release or local directory. SDK 3.2.0 also excludes mDNS 1.15.0 when Direct is enabled.

For a local SDK, point `sdk.path` to the directory containing `espectre_sdk.h` in a checkout or extracted SDK bundle. Any directory name works. ESPHome resolves relative paths from the main YAML and then from the included package. To override the checkout without editing YAML, set `ESPECTRE_SDK_ROOT` to the absolute SDK directory. Explicit YAML settings take priority.

ESPHome applies `esp32.framework.components` last. A `francescopace/espectre` entry there overrides even `espectre_direct.sdk`. Remove that entry to let Direct select the SDK. If you keep it, use a compatible `ref` or local `path`. ESP-IDF resolves relative paths from the generated `<build>/src/idf_component.yml`. With a Git `source`, `path` names a repository subdirectory, so use an exact release tag as the `ref` for a component that supports 255 readings.

ESPHome may warn that the SDK version was `replaced by None` when switching from a registry version to a directory. Check the `francescopace/espectre` dependency in the generated manifest to confirm which SDK it selected.

The add-on serves the device and sensing resources, live events, CSI collection, and discovery. The built-in component applies sensing changes. Recalibration is always available. The other commands depend on which ESPHome platforms are compiled: the threshold and motion hits need the `number` platform, the detection profile, traffic source, and packet spacing need the `select` platform, and sensing enablement needs the `switch` platform. Declare the corresponding entity to publish its state and restore a supported setting after reboot. The threshold is temporary.

On ESPHome 2026.12 or later, add the [optional CSI Traffic Target MAC entity](examples/espectre-traffic-target-mac.yaml) to change the Wi-Fi Raw destination in Home Assistant or through Direct. Use it with the `auto` or `lltf` capture profile on ESP32, S2, S3, C3, and C5. Omit it on ESP32-C6 and with `ht_vht`.

With SDK 3.2.3 or later, Direct reports the smaller of the built-in component’s `MOTION_HITS_MAX` and the active runtime limit in `capabilities.limits.motion_hits`. Upgrading the SDK alone leaves older components at 1 through 20. SDK 3.2.0 through 3.2.2 omit the range from [capabilities](../../../../docs/API.md#capabilities) and work only with components that require at most 20 hits.

Scanning for access points and setting or clearing a BSSID pin in Device settings requires `espectre_direct` from ESPectre 3.2.3 or later and SDK 3.2.2 or later. Upgrading the SDK alone leaves older add-ons with read-only Wi-Fi status. The add-on saves the pin once the device connects to the selected access point and obtains an IPv4 address. A timeout restores the previous pin. Opening a raw CSI stream during verification or rollback returns HTTP `409`, even while the old access point is reachable. Retry once the change finishes. You can select another access point while sensing is stopped as long as the device is reachable over Wi-Fi. Manage the device name, Wi-Fi credentials, and MQTT in ESPHome.

`esphome.project.version` sets the firmware version that the Direct API reports. The SDK version is separate; see [versioning](../../../../docs/SDK.md#versioning).

### Moving from the external component

Earlier ESPectre releases loaded an `espectre` component from this repository through `external_components`. ESPectre 3.3 removes it. For the 3.3 examples, use ESPHome 2026.12.0 or later, remove `espectre` from `external_components`, add `espectre_direct` if you use the browser tools or the CLI, and declare the entities as platforms:

| External component, under `espectre:` | Built-in component |
|----------------------------------------|--------------------|
| `movement_sensor` | `sensor` platform, `movement` |
| `motion_sensor`, `calibration_active_sensor` | `binary_sensor` platform, `motion` and `calibrating` |
| `threshold_number`, `motion_on_hits_number`, `motion_off_hits_number` | `number` platform, `threshold`, `motion_on_hits`, and `motion_off_hits` |
| `detector_select`, `traffic_generator_mode_select`, `csi_sample_spacing_select` | `select` platform, `detection_algorithm`, `traffic_generator_mode`, and `csi_sample_spacing` |
| `traffic_generator_target_mac_text` | ESPHome 2026.12: `text` platform, `traffic_generator_target_mac`, on Wi-Fi Raw senders |
| `sensing_switch` | `switch` platform, `sensing` |
| `recalibrate_button` | `button` platform |
| The rate and occupancy sensors | `sensor` platform, `diagnostics` |
| `wifi_channel_sensor` | ESPHome 2026.12 or later, `wifi_info` sensor, `channel` |
| `wifi_rssi_sensor` | ESPHome's `wifi_signal` sensor |
| `diagnostics_button` | A template button that updates the `diagnostics` sensors |
| `direct_api` | The `espectre_direct` add-on |

Some sensing options change name. The old `segmentation_window_size_ms` becomes `window_size`, `evaluation_interval_ms` becomes `evaluation_interval`, and the filter options become the `lowpass_filter` and `hampel_filter` blocks. The built-in diagnostics have no admitted, filtered, stale, or out-of-order rate, and no Wi-Fi channel. The C5 example gets the channel from ESPHome’s `wifi_info` sensor. The [shared entity definitions](examples/espectre-entities.yaml) show the retained names.

Before upgrading from an external-component image, record the detection profile, CSI traffic source, packet spacing, and motion on/off hit counts. The built-in component stores these controls in ESPHome entity preferences and starts from the YAML defaults on the first boot. Reapply your recorded values in Home Assistant or put them in the YAML before upgrading. If you pinned an access point through Direct, record its BSSID and reapply it in Device settings after the upgrade. Move any device label to YAML. Reapply a custom raw destination through Home Assistant or Direct.

A configuration adopted from an earlier example follows `main`, so its next build uses the built-in component and the minimum ESPHome version specified by the example.

### Example configurations

Each maintained chip has an example for the official image. By default it includes `espectre-source-github.yaml`, which loads the add-on from GitHub. Repository development selects `espectre-source-local.yaml` instead, which loads the add-on from the local checkout and builds the SDK of that checkout in place of the release that ESPHome installs.

For a Seeed Studio XIAO ESP32-C3, C5, C6, or S3, start with the [XIAO example](examples/espectre-xiao.yaml). Set `xiao_board` to your model and add your Wi-Fi credentials and API encryption key to `secrets.yaml`. In Home Assistant, you can check motion, calibration status, and movement score, adjust the threshold, and recalibrate the sensor.

For the RockBase NM-CYD-C5 touchscreen, import the [standalone example](examples/espectre-cyd-c5.yaml) into ESPHome 2026.12.0 or later. The graph, touch controls, and Home Assistant work with Direct HTTP off. The [NM-CYD-C5 guide](examples/NM-CYD-C5/USAGE-NM-CYD-C5.md) covers USB installation, Wi-Fi setup, and the optional Direct add-on.

### Repository CLI

See the [CLI reference](../../../../docs/CLI.md) for all options.

```bash
./espectre esphome build --chip c6 --clean
./espectre esphome flash --chip c6
./espectre esphome config --chip c6
./espectre esphome monitor --chip c6 --device /dev/cu.usbmodemXXXX
```

On Windows, use `.\espectre.cmd esphome ...` from the repository root and pass a COM port such as `COM5` to `--device` when serial access is needed.

The CLI builds the chip's example YAML with the add-on and the SDK from your local checkout, and sets the version from `git describe`. Use `flash` to upload without building and `monitor` for logs.

## Hardware and packaging notes

### Build toolchain

For ESPectre 3.3.0 development, [`requirements.txt`](../../../../requirements.txt) follows ESPHome’s `dev` branch. The examples use ESPHome’s native ESP-IDF backend and the SDK from the Direct add-on checkout. A configuration using only the built-in component gets its SDK from the ESP Component Registry.

Several commits can share the same development version. To refresh an existing virtual environment from the repository root, reinstall ESPHome and then check the full dependency set. The last command prints the installed commit.

```bash
.venv/bin/python -m pip install --force-reinstall --no-deps "$(grep '^esphome @ ' requirements.txt)"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze | grep '^esphome '
```

### Automatic SDK configuration

The built-in component sets the CSI and Wi-Fi options it needs and sends runtime logs to the ESPHome logger. Put board-specific overrides under `esp32.framework.sdkconfig_options`.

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

Sensing and its entities are in ESPHome's own [`espectre` component](https://github.com/esphome/esphome/tree/dev/esphome/components/espectre). This directory holds what the repository adds. See [frontend layer](../../../../docs/ARCHITECTURE.md#srccppfrontend) for source groups.

- [`components/espectre_direct/`](components/espectre_direct/): the Direct API add-on. [`__init__.py`](components/espectre_direct/__init__.py) has the YAML schema and the SDK selection; [`espectre_direct.cpp`](components/espectre_direct/espectre_direct.cpp) serves the API over the SDK and hands sensing changes to the built-in component
- [`espectre_emulator_csi_replay/`](espectre_emulator_csi_replay/): ESP-IDF component that links the [emulator CSI replay](../../../../tools/README.md) into the published images
- [`examples/`](examples/): configurations for ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6, their shared entities and source packages, board variants, and a link to the shared Home Assistant dashboard template
