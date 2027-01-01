# Changelog

All notable changes to this project will be documented in this file.

## [3.2.4] - 2027-01-02 - Local OTA updates and USB provisioning

ESPectre 3.2.4 lets you test signed Native firmware on your local network before it reaches an OTA channel. It also improves USB installation, Wi-Fi recovery, and CSI reception on ESP32-C5.

Official images now use **ESPHome 2026.12.3** and still include the external `espectre` component. **The external component has been deprecated since ESPectre 3.2.0 and will be removed in ESPectre 3.3.0.** If your YAML loads it from this repository, [switch to the component built into ESPHome](../src/cpp/frontend/esphome/README.md#moving-to-the-built-in-component).

### Highlights

- **[Native OTA](CLI.md#native-ota).** Device settings and the CLI let you switch between Preview and Develop for the same release, reinstall a version, or explicitly confirm a downgrade. Native checks that the downloaded image matches the selected version. The CLI can also upload a signed application directly over a trusted LAN. Native validates the image header and confirmation before pausing sensing, blocks Wi-Fi changes during uploads, and notifies connected browser tools if an upload fails.
- **Firmware versions.** Builds such as `3.2.4-dev.1186+gabcdef0` and `3.2.4-preview.1187+gf012345` use the target release and CI run number. Rewriting Git history no longer resets the number.
- **USB provisioning.** Web Flash and `./espectre provision` now allow two minutes by default for Wi-Fi setup on Native and ESPHome. Web Flash explains setup failures and asks for confirmation if the firmware version changes between selection and installation.

### Fixes

- **ESP32-C5.** ESPectre disables VHT multi-user feedback on stations that support 5 GHz to prevent the sustained CSI loss observed on ESP32-C5. Single-user feedback, HE feedback, and stations restricted to 2.4 GHz are unaffected.
- **Wi-Fi recovery.** Retrying setup renegotiates the saved capability even after a failed disconnect. The runtime ignores stale IP events and retries rejected connections, including after a VHT change on ESP32-C5.
- **Native.** After a failed first connection, Native clears the Wi-Fi settings and reports the error over USB. You can retry immediately. Sensing resumes on success unless you stopped it. If a network change fails, sensing stays paused until the previous network reconnects and gets an IP address.
- **Web Flash.** Separate installation sessions no longer interfere. The installer reads metadata in smaller blocks, recovers from lost serial bytes without closing the console, and waits for pending writes before requesting Matter setup codes. It shows manual boot mode steps if the bootloader fails to respond or the USB port disappears during restart. Errors distinguish an unavailable catalog from a network failure and an inaccessible port from a disconnected board.
- **Device settings.** Checking different OTA channels in two tabs no longer triggers repeated checks. Saving an unchanged MQTT broker on Preview and Develop preserves its password.
- **Browser tools.** Direct connections retry for about a minute. Auto-tune repeats only the interrupted measurement if the same device reconnects with unchanged settings. When the browser blocks LAN access, the tools show guidance and skip discovery. Chromium users can connect to `localhost` and `[::1]`.

### ESPectre Manager 0.5.2

- Manager encrypts the saved map and device address cache on first use. The map stays available when devices such as HomeKit Bridge report identifiers with more than two fields.
- Manager validates saved routes before migration, rejects invalid UDP source addresses before changing the device mode, and identifies sensors that need attention after an incomplete rollback.
- Manager ignores stale radio data after roaming and warns both ends of a Wi-Fi Raw path when their bands or channels differ. The fixed destination stays in place until you choose to use the access point.
- Manager recognizes both `Calibrating` and `Calibration Active`. You can calibrate again as soon as Home Assistant confirms completion, without waiting for the map to refresh.

### Tools and integrations

- **[Motion & presence](https://espectre.dev/tools/monitor/).** Try the new presence timeline in Demo mode. Devices running 3.2.x still report motion only. Live readings require Native firmware for ESP32-C5 that advertises the `presence` event over Direct. We plan to offer this build on the [Develop channel](SETUP.md#web-flash-no-coding-required).
- **ESPHome examples.** NM-CYD-C5 uses the built-in ESPHome component and exposes its display entities to Home Assistant. Both NM-CYD-C5 and XIAO keep sensing without an API client.
- **[Spectre & Rose](https://espectre.dev/tools/game/).** Four levels replace the endless run. Rescue Rose from the Glitch, play in any order, and skip the opening scene or tutorial independently. Each level has three lives, a score multiplier, up to three stars, and its own scenery and soundtrack.
- **Gameplay.** The game slows down for sensors that report less frequently and pauses when readings stop. It saves the best scores and stars separately for Demo and sensors. During boss fights the music speeds up and a bar shows hits remaining. The Router takes 4 hits, the Guardian 6, the Microwave 8, and the Glitch 12.
- **Analysis tools.** CSI decoder changes invalidate cached replays. Performance and dataset quality reports use project defaults, independent of local settings and builds.
- **Automated tests.** CI compares C++ and Python motion results on the primary CSI recordings and checks the Monitor and CLI against the official ESPHome 3.2.3 image on an emulated ESP32-S3.
- **Publication.** Firmware audits retry temporary errors from the National Vulnerability Database. A stable tag on `main` takes precedence over Preview, including when you retry a website deployment.
- **Release branches.** Only administrators can create, update, or delete single-level `release/*` branches. Pushes produce [signed Native and ESPHome builds](RELEASING.md#ci-and-publication) without changing the OTA catalogs.

### SDK

- **Direct.** The SDK supports `espressif/mdns` 1.16.x. ESPHome, Native, and Matter use 1.16.1. Full Direct diagnostics use fewer copies and comparisons while preserving response fields and number formatting.
- **Wi-Fi.** `StandaloneWifiService::station_update_result()` reports immediate and deferred driver results. Existing integrations need no source changes for this method.
- **Provisioning.** `WifiProvisioningService` calls `prepare_callback` once for verification and rollback, then waits for reconnection before calling `resume_callback` during rollback. After a failed first setup, clearing settings triggers the completion callback with `apply_state()` set to `ROLLED_BACK` and `config().ssid` empty.
- **Local uploads.** Applications using the optional binary upload callback in `DirectHttpServiceConfig` must keep the HTTP task alive through the response. Native builds with SDK 3.2.3 retain catalog updates and leave local uploads disabled.

### Before you upgrade

- **Native.** Older firmware may require a [catalog update or USB installation](../src/cpp/frontend/native/README.md#local-ota-uploads) to enable these options. Before downgrading, check that the older build can read your settings. You may need [USB recovery](SETUP.md#official-images-and-personal-builds) afterward.
- **ESPectre Manager.** [Back up the app data](../tools/home_assistant_addon/DOCS.md#back-up-and-restore-the-map) so you can restore the encrypted files and their key together.
- **ESPHome with Direct.** SDK 3.2.3 cannot use the mDNS version required by ESPHome 2026.12.2 and later. For [`espectre_direct` with the built-in component](../src/cpp/frontend/esphome/README.md#the-component-built-into-esphome), set `ref: "3.2.4"` and remove the `sdk.version` pin so the add-on uses the SDK from the same Git revision.
- **SDK.** [Rebuild the SDK with the firmware](SDK.md#versioning) and recompile integrations. The layouts of `DirectHttpServiceConfig` and `StandaloneWifiService` have changed. On `CONFIG_SOC_WIFI_SUPPORT_5G` targets, the SDK wraps `esp_wifi_connect` for traffic generation. Remove any competing wrapper before linking.

---

## [3.2.3] - 2026-12-19 - ESPectre Manager and diagnostics

ESPectre 3.2.3 fixes issues with CSI reception, motion detection, Wi-Fi recovery, device discovery, and firmware updates. New diagnostics help you trace missing CSI samples from the Wi-Fi link to the detector.

ESPHome images are now built with **ESPHome 2026.12.0**. Native, Matter, and Micro-ESPectre now use **ESP-IDF 6.1.1**. The SDK still supports ESP-IDF 5.5.3 and later.

In Home Assistant, [ESPectre Manager 0.5.0](https://espectre.dev/guides/home-assistant/#ha-traffic-generator) replaces Traffic Generator in place and imports your saved protocol and recipients. You can connect senders and sensors on a live map, check reception, and [create an editable dashboard](https://espectre.dev/guides/home-assistant/#ha-dashboard).

### Fixes

- **ESP32-C5.** Restored direct VHT20 transmission and improved recovery from stalled CSI reception on 5 GHz.
- **ESP32-S2.** Fixed early boot crashes and incomplete USB provisioning replies.
- **Wi-Fi.** Fixed traffic recovery after roaming, band changes, DHCP gateway changes, and failed access point switches.
- **Device discovery.** Fixed missing devices, incomplete search results, custom port handling, and device identity checks when IP addresses are reassigned.
- **Motion detection.** Fixed false sensing interruptions at low packet rates and incorrect calibration results after traffic source changes.
- **SDK and Arduino.** Fixed missed readiness callbacks and incorrect scores and thresholds in motion callbacks.
- **MQTT and Direct HTTP.** Preserved threshold precision across both transports and fixed missing adaptive threshold updates.
- **Native MQTT.** Fixed stale motion states, lost messages during reconnection, and credential reuse across different brokers.
- **ESPHome.** Fixed initial motion reporting after reboot, Wi-Fi rollback, and display updates on CYD-C5. Direct now reports the status of BSSID changes so clients can wait for reconnection before reopening the event stream.
- **Matter.** Fixed discovery, subscription restoration, and occupancy updates after network interruptions.
- **Micro-ESPectre.** Fixed startup with external traffic, recovery after prolonged Wi-Fi outages, and rollback after interrupted application updates.
- **CSI collection.** Fixed stalled capture sessions, sensing recovery after collection, and handling of concurrent recordings.
- **Browser tools.** Fixed stalled event streams, lost settings edits, and incorrect firmware version detection.
- **Firmware updates.** Fixed USB bootloader offsets, partition layout checks, and OTA update selection.
- **CLI.** Fixed USB reconnection after flashing, missed Matter pairing codes over USB Serial/JTAG, provisioning timeouts, and ESPHome build selection.
- **Docker Traffic Generator.** Fixed traffic source restoration and missing manually configured devices.

### Diagnostics

- **[Arduino Diagnostics](https://espectre.dev/guides/arduino/#arduino-diagnostics)** and **[ESP-IDF `wifi_diagnostics`](https://espectre.dev/sdk/examples/#wifi-diagnostics)** report signal strength, calibration, CSI rates, window occupancy, and queue drops. Both ESP-IDF examples reserve 2 MiB for the app on 4 MiB of flash. Existing projects keep their partition tables.
- **[Motion detection](https://espectre.dev/tools/monitor/)** shows calibration status and generates a redacted 30-second diagnostic report.
- **Auto-tune** compares traffic sources and packet spacing in High Accuracy mode. On a Wi-Fi Raw sender with an explicit destination, it compares only packet spacing to keep the receiver supplied with traffic. If browser storage becomes unavailable, Auto-tune can restore settings from memory while connected to the same device.
- **CSI collection.** `collect` reports packet rates. Use `--no-udp` with an external sender or `--transport usb --usb-port PORT` on supported receivers. USB sessions still need Wi-Fi to start and stop.

### Before you upgrade

- **ESPectre Manager.** [check the upgrade steps](https://espectre.dev/guides/home-assistant/#ha-install) to keep your external sensors receiving packets.

- **SDK.** Rebuild the SDK and firmware together. The new APIs are optional. The SDK still accepts 1 to 20 consecutive readings by default. Set `RuntimeConfig::motion_hits_max` to opt in to 255.

### Integration updates

- Native, Matter, and the external ESPHome component accept up to 255 consecutive readings. Defaults remain 4 to detect motion and 3 to clear it.
- Native MQTT adds a **Sensing** switch. Home Assistant can change the Wi-Fi Raw destination on supported senders. Matter identifies Wi-Fi CSI as RF sensing and keeps the existing motion hold time.
- The SDK supports `espressif/mqtt` 1.x again on ESP-IDF 6, exposes calibration IDs and results, and lets custom traffic generators track replies and pause raw transmissions during Wi-Fi changes.

---

## [3.2.2] - 2026-11-25 - Raw Wi-Fi targets and Direct Wi-Fi recovery

ESPectre 3.2.2 is a patch release that fixes issues with raw Wi-Fi targeting, CSI streaming, MQTT commands, and USB provisioning.

### SDK fixes

- In `wifi_raw` mode, targeting the connected access point by BSSID sends the same frames as `auto`. The explicit target stays fixed if the device roams.
- To keep raw CSI streaming on a custom Direct bridge, set `RuntimeDirectHttpBridgeConfig::raw_csi` to `true` before setup. With the default setting, `GET /espectre/v1/csi` returns HTTP `409`. Clients can check `capabilities.features.csi` before opening a stream.
- Declare `RuntimeDirectHttpBridge` and `RawCsiSessionController` after the services they use so those services remain available during shutdown. Use `RawCsiSessionController::shutdown()` to stop capture and allow another collection, or `detach()` to unregister the controller.
- Direct can list up to 32 access points and report the saved BSSID. Frontends that manage Wi-Fi can scan or switch access points while sensing is stopped. Direct blocks pin changes during raw CSI collection and returns HTTP `409` for new streams while a pin change is pending.
- MQTT accepts fragmented commands even when only the first fragment has a topic. Rejected settings leave the current connection and subscriptions active.

### Frontend fixes

- **Native and Matter** handle back-to-back USB provisioning requests on classic ESP32.
- **Native** preserves binary Wi-Fi provisioning packets on classic ESP32 (#231) and reports provisioning as in progress while verifying credentials or restoring the previous connection.
- **Matter** reports the saved BSSID pin for the commissioned network and the status of a pin change through Direct.
- **Web installer** distinguishes an invalid provisioning packet from a failed Wi-Fi connection.

### CLI fixes

- USB provisioning waits for confirmation. If provisioning succeeds but the settings URL is unavailable, the CLI returns `endpoint: null`.
- `matter qr` and `matter flash` wait for USB to reconnect and show the commissioning codes once both are complete.

---

## [3.2.1] - 2026-11-20 - ESPHome 2026.11 compatibility and MQTT without a CA bundle

ESPectre 3.2.1 brings the Direct API add-on to ESPHome 2026.11 and lets SDK projects connect to a plaintext MQTT broker without bundling CA certificates.

Automated builds now cover ESP-IDF 6.1.1 and Arduino-ESP32 4.0.0.

### ESPHome

- Official firmware images use ESPHome 2026.11.0 and load the ESPectre external component.

### SDK

- Direct accepts `espressif/mdns` versions `>=1.12.0,<1.16.0`, including the 1.15.0 release used by ESPHome 2026.11.
- `mqtt://` works with the CA bundle disabled. `mqtts://` requires `CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=y`. If a connected client switches to `mqtts://` without the bundle, the SDK closes the plaintext connection and reports the configuration error.
- On ESP-IDF 6, the SDK keeps `espressif/mqtt` at 1.0.0. Version 1.1.0 fails to compile on ESP32-C5 with ESP-IDF 6.1.1.
- On ESP-IDF 6.1.1, CI builds the full SDK on ESP32-C6. On ESP32-C5, it builds Direct and MQTT together with the CA bundle turned off. CI also compiles the Arduino `MotionDetection` example on all six supported chips with Arduino-ESP32 3.3.12 and 4.0.0.

### Tools and integrations

- CI uses esp-emu 1.2.0 on an explicit subnet. Eight Native and ESPHome images retain timestamped UART replay for detector parity. New firmware tests check Wi-Fi rollback on ESP32-C6 with the emulated clock and read the ESPHome example’s red motion and green idle states from a WS2812 model on ESP32-S3.

- Device settings shows the connected access point's BSSID on devices that report it read-only, including ESPHome with Direct.
- Monitor accepts a manually entered unicast destination MAC for raw Wi-Fi traffic on the same channel. The target can be a sensor outside discovery or another Wi-Fi device.
- Opening Monitor after connecting now shows the device's current detection mode, packet spacing, and raw destination settings without a page reload.
- The host-side analysis tool measures false and missed presence detections on paired recordings of an empty room and a person sitting still. See the [analysis tools](https://github.com/francescopace/espectre/blob/3.2.1/tools/README.md).
- The web flasher moves to `@improv-wifi/serial-sdk` 3.0.0, the new name of the Improv Serial library.

---

## [3.2.0] - 2026-11-11 - Arduino library and Direct API for the ESPHome built-in component

ESPectre 3.2 adds an Arduino library, and brings the website tools and the CLI to the `espectre` component built into ESPHome. Code written for 3.1 builds without changes.

### Highlights

- A new Arduino library adds motion sensing to Arduino-ESP32 sketches. See the [Arduino guide](https://github.com/francescopace/espectre/blob/3.2.0/src/cpp/frontend/arduino/README.md).
- The `espectre_direct` add-on brings the website tools and the CLI to the `espectre` component built into ESPHome. See [the component built into ESPHome](https://github.com/francescopace/espectre/blob/3.2.0/src/cpp/frontend/esphome/README.md#the-component-built-into-esphome).
- The ESPHome external component is deprecated and will be removed in 3.3.

### Arduino

- The `ESPectre` class has `begin()`, `loop()`, `ready()`, `motion()`, and the `onMotion()`, `onReady()`, and `onFault()` callbacks, which run on the sketch's task. `runtime()` returns the full SDK controller.
- The sketch keeps control of Wi-Fi. The library does sensing only, without MQTT, Direct HTTP, or provisioning.
- It works on ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6, at about 100 CSI packets per second.
- On ESP32 the fixed transmit rate does not apply, because Arduino builds ESP-IDF with A-MPDU enabled. ESP32 still reaches about 87% temporal occupancy next to the access point.
- Settings changed at runtime are not saved unless `persist_runtime_overrides` is set.
- The `FeatherReverseTFT` and `WaveshareTouchLCD147` examples show the connection, calibration progress, motion state, movement score, and threshold on the Adafruit Feather ESP32-S3 Reverse TFT and the Waveshare ESP32-S3-Touch-LCD-1.47. The first was inspired by John Edgar Park's demo. See the [display demos](https://github.com/francescopace/espectre/blob/3.2.0/src/cpp/frontend/arduino/README.md#display-demos).
- Releases publish the library to [espectre-arduino](https://github.com/francescopace/espectre-arduino).

### ESPHome

- `espectre_direct` serves the Direct API next to the built-in `espectre` component: device and sensing resources, live events, CSI collection, and discovery. The built-in component applies and saves every sensing change.
- With ESPHome 2026.10 it can recalibrate and set the traffic mode. Threshold, motion hits, detector, sample spacing, and the sensing switch need ESPHome 2026.11.
- The external component is deprecated and prints a build warning. Official images keep it until 3.3. See [moving to the built-in component](https://github.com/francescopace/espectre/blob/3.2.0/src/cpp/frontend/esphome/README.md#moving-to-the-built-in-component).
- The ESPHome guide and a new [website guide](https://espectre.dev/guides/esphome/) cover the built-in component.
- Official firmware builds use ESPHome 2026.10.2.

### Tools and integrations

- Monitor shows only the sensing controls that the device accepts.
- The Home Assistant traffic generator add-on (0.4.1) recognizes the occupancy sensor of the built-in ESPHome component when it is named after its `csi_occupancy` key. See the [add-on guide](https://github.com/francescopace/espectre/blob/3.2.0/tools/ha_traffic_generator_addon/DOCS.md#the-esphome-espectre-component).
- The website adds an [Arduino guide](https://espectre.dev/guides/arduino/), and the Guides page lists every guide.
- Matter firmware builds use esp-matter 1.6.1.
- CI runs the released ESPHome and Native images for ESP32-C3, ESP32-C5, ESP32-C6, and ESP32-S3 in esp-emu with recorded CSI, and checks them against the Python detector. See [emulator CSI replay](https://github.com/francescopace/espectre/blob/3.2.0/tools/README.md#emulator-csi-replay).

### Fixes

- CSI collection no longer stops when one TCP segment is lost on a busy channel (#203).
- A product that starts Wi-Fi before the SDK, as an Arduino sketch does, no longer stays offline after the SDK applies its radio settings. The SDK rejoins the station and retries until it is back online.

### SDK

The additions are source-compatible:

- `espectre::ESPectre` is the Arduino-style sensor for ESP-IDF projects that use Arduino as a component. See [Arduino-style sensor](https://github.com/francescopace/espectre/blob/3.2.0/docs/SDK.md#arduino-style-sensor).
- `RuntimeGuestAccess` and `RuntimeDirectHttpBridge::setup_guest()` let a second component serve Direct HTTP on a runtime it does not own. Sensing changes go to the owner through a `RuntimeControlSink`. See the [API reference](https://espectre.dev/sdk/api/).
- `RuntimeFrontendController::set_observer()` adds a second event listener.
- `log_sink_registered()` reports whether a log sink is registered.
- In `capabilities`, the `update_sensing` operation lists the sensing `fields` the device accepts. Firmware before 3.2.0 does not list them.

### Upgrading from 3.1.0

- No code changes are needed.
- ESPHome configurations with the external component keep working, with a deprecation warning.
- A client that rejects unknown fields must accept `fields` in `capabilities`.
- When a product starts Wi-Fi before the SDK, the SDK may now call `esp_wifi_connect()` itself until the station is back online.

---

## [3.1.0] - 2026-11-01 - Matter controller compatibility and external traffic sources

ESPectre 3.1 makes Matter sensors work with more controllers and adds new ways to feed a sensor with traffic: another ESPectre device, multicast ping, or a standalone Docker service. It adds to the 3.0 API and SDK; the few changes existing code needs are listed under Upgrading from 3.0.0.

### Highlights

- Matter sensors are validated with Google Home, Apple Home, and Home Assistant on ESP32-S3: commissioning, occupancy updates, and an automation trigger. See [Matter controller compatibility](https://github.com/francescopace/espectre/blob/3.1.0/src/cpp/frontend/matter/README.md#matter-controller-compatibility).
- Two-device sensing: `wifi_raw` can send its Null Data frames to another sensor in `external` mode, which measures them directly. See the [two-device placement guide](https://espectre.dev/guides/placement/#placement-pair).
- Multicast ping is the new recommended external source. See [external sources](https://github.com/francescopace/espectre/blob/3.1.0/docs/CSI.md#external-sources).
- A Docker image runs the traffic generator with a web UI, without Home Assistant OS. See the [Docker image guide](https://github.com/francescopace/espectre/blob/3.1.0/tools/traffic_generator_docker/README.md).
- New `csi_sample_spacing` setting for congested channels.

### Sensing and CSI

- `wifi_raw` is stable on supported chips. It is not available on ESP32-C6; see [compatibility limits](https://github.com/francescopace/espectre/blob/3.1.0/docs/CSI.md#compatibility-limits).
- `traffic_generator_target_mac` sets the `wifi_raw` destination. The default, `auto`, follows the associated AP across reconnects and BSSID pin changes. A unicast MAC sends direct MCS0 Null Data to another sensor in `external` mode on the same channel: HT20 on 2.4 GHz, and VHT20 on C5 at 5 GHz. The sender keeps LLTF sensing. Set it in ESPHome YAML, `CONFIG_ESPECTRE_TRAFFIC_GENERATOR_TARGET_MAC`, the SDK, `update_sensing`, or Monitor → Advanced sensing settings; see [traffic destination](https://github.com/francescopace/espectre/blob/3.1.0/docs/SDK.md#traffic-destination).
- Discovery includes the optional station `mac_address`. The Monitor's Destination MAC menu offers Automatic (AP) and the sensors it finds, and keeps a configured destination that is not found.
- `external` mode accepts direct non-QoS Null Data and unencrypted unicast ESP-NOW v1/v2 frames, subject to the usual CSI quality and capture-profile checks. Promiscuous mode stays off. A third-party Null Data sender at MCS0 must set HT20 bandwidth and a wildcard BSSID, and append two zero padding bytes; see [external sources](https://github.com/francescopace/espectre/blob/3.1.0/docs/CSI.md#external-sources). ESP32-C6 receives valid HT20 CSI from padded Null Data and unicast ESP-NOW. See the [hardware validation summary](https://github.com/francescopace/espectre/blob/3.1.0/docs/adr/2026-08-23-standardize-managed-csi-traffic-sources.md#external-radio-and-peer-sensing-validation).
- `external` mode accepts ICMP Echo Requests on the configured multicast group, and the firmware answers them. That reply is the uplink UDP markers lack: without it, an empty room can show motion. The generator script, the Home Assistant app, and the Docker image can send Echo Requests to device addresses or to the group. The script and the app keep UDP as the default, so existing setups and `./espectre collect` are unchanged.
- `csi_sample_spacing` sets how close admitted CSI packets can be. `half_slot`, the default, keeps them at least half a slot apart; `distinct` needs only distinct timestamps. On congested channels where packets arrive in back-to-back pairs, `distinct` lets the earlier packet fill the free slot before it. It applies to every traffic source. Set it in ESPHome YAML, the CSI Packet Spacing select in Home Assistant, `CONFIG_ESPECTRE_CSI_SAMPLE_SPACING_DISTINCT`, the SDK, `update_sensing`, or Monitor → Advanced sensing settings. Micro-ESPectre accepts the same rule.

### Fixes

- CSI admission no longer stalls after a long silence. The 32-bit Wi-Fi RX clock wraps every 71.6 minutes, so after more than 35.8 minutes without CSI, for example in `external` mode with no sender, new packets were rejected for up to 36 more minutes. Sensing now resumes about two seconds after traffic returns, also in Micro-ESPectre.
- CSI occupancy drops to 0% once no CSI has arrived for one detector window, in diagnostics, the periodic log, and the Home Assistant CSI Temporal Occupancy entity. Before, a device whose traffic stopped kept its last value.
- A closed or slow USB Serial/JTAG monitor no longer stalls sensing: the console drops whole log lines instead of waiting, and retries Improv responses. ESP32-C6 is no longer flooded by USB interrupts.
- Monitor Demo mode applies the motion-on and motion-off reading counts to state changes and chart highlighting, and keeps these settings across tools.
- `./espectre collect --detector high_accuracy` works again (#203).
- `./espectre devices` finds devices on another VLAN behind an mDNS proxy, such as the UniFi gateway's (#205).
- The SDK Wi-Fi example waits for traffic to leave the radio before it changes the station or scans, checks the `set_config()` result, and answers ping on the multicast group.

### Matter

- Basic Information reports a real `SoftwareVersion`, which grows with each release; it was 0. It also reports a `SerialNumber` derived from the chip's base MAC.
- Occupancy Sensing adds `HoldTime` and `HoldTimeLimits`; without them, Google Home showed the sensor offline. Occupancy still clears 1 second after the detector reports idle. A controller can set up to 300 seconds, kept across reboots.
- Test Event Triggers, which esp-matter enabled with a public key, are off.
- Product builds can read onboarding data, the DAC, and the serial number from factory partitions. The partition table reserves `esp_secure_cert` and `fctry` without moving existing partitions, so updates keep fabrics and onboarding codes. See [building a certified product](https://github.com/francescopace/espectre/blob/3.1.0/src/cpp/frontend/matter/README.md#building-a-certified-product) and [Google Home with community images](https://github.com/francescopace/espectre/blob/3.1.0/src/cpp/frontend/matter/README.md#google-home-with-community-images).

### Tools and integrations

- `ghcr.io/francescopace/espectre-traffic-generator` runs the external traffic generator next to Home Assistant Container or without Home Assistant. Its web UI, protected by a sign-in token, sets the same options as the Home Assistant app, starts and stops traffic, and shows the send rate, send errors, and ping replies. It finds devices by mDNS or IPv4 address, shows their traffic diagnostics, and changes their traffic source and CSI sample spacing over Direct HTTP, one device or several at once. It sends ping to the multicast group by default. Images are published for `amd64` and `arm64`.
- Home Assistant app 0.4.0: a **Traffic source** picker replaces the **External** and **Internal** buttons and lists every source the device offers, also for bulk changes (#191); **Previous internal source** keeps the old **Internal** behavior. After a bulk change, only failed or unconfirmed devices stay selected, so one click retries them (#193). A **Packet spacing** column switches devices between `half_slot` and `distinct`, and **Traffic type** selects ping or UDP.
- The performance report lists selection and holdout separately, adds time-based coverage, raw and filtered recall, and per-recording quiet alarm rates, and hashes the model files. New model exports record their training data and settings.
- The website's USB installer is built with esbuild instead of Rollup, which drops `deepmerge` and its unpatched advisory (GHSA-gcqx-w48m-w2h4).
- Official firmware builds use ESPHome 2026.10.0, ESP-IDF 5.5.6, and MicroPython 1.29.0. ESPHome configurations still require 2026.7.0 or later.

### SDK

The additions are source-compatible, except as listed under Upgrading from 3.0.0:

- `RuntimeFrontendController` adds `set_traffic_generator_target_mac()` and `set_csi_sample_spacing()`. `RuntimeConfig`, `RuntimeControlUpdate`, and `RuntimeCapabilities` gain matching fields, with validation and name helpers; see the [API reference](https://espectre.dev/sdk/api/).
- `ICsiTrafficGenerator::set_target_mac()` has a default implementation that accepts only `auto`.
- `FrontendCommandEngine::execute()` takes the destination and spacing callbacks as optional trailing parameters. `build_frontend_ha_discovery_message()` and `build_frontend_ha_discovery_messages()` take `supports_csi_sample_spacing` the same way.
- `TemporalCsiSampler` takes the spacing rule as an optional third constructor argument and adds `set_spacing()` and `spacing()`. `temporal_minimum_sample_spacing_us()` has an overload with the rule.
- The core SDK adds `WrappingTimestampOrder`, which holds the RX clock wrap rule.
- `read_direct_station_mac_address()` and `PeerDiscoveryCandidate::mac_address` expose the discovery MAC.
- Direct accepts `espressif/mdns` 1.12 to 1.14 instead of exactly 1.12.0, so it resolves alongside ESPHome's mDNS 1.14.0.
- `RuntimeConfigError` and `EspectreDirectMethod` gain two values each.
- Devices advertise `features.traffic_generator_target_mac` and `features.csi_sample_spacing`. Direct and MQTT share validation, state, and persistence for both settings.

### Upgrading from 3.0.0

- Add the new cases to exhaustive `switch` statements on `RuntimeConfigError` and `EspectreDirectMethod`.
- New fields sit in the middle of `RuntimeConfig`, `EspectreDeviceInfo`, `EspectreCommand`, and `FrontendHaMqttSettings`. Positional brace initialization must follow the new order; designated initializers and member assignment are unaffected.
- A custom `ICsiTrafficGenerator` must implement `set_target_mac()` to use a unicast `wifi_raw` destination. Without it, raw traffic to that destination does not start.
- Scripts that call the Home Assistant app's `/api/action` must send `mode` instead of `action`.
- Update both devices of a `wifi_raw` pair: 3.0.0 receivers ignore direct Null Data.
- If an external UDP source shows motion in an empty room, switch it to ping.
- SDK firmware that should answer ping on the multicast group needs `CONFIG_LWIP_MULTICAST_PING=y`; see the [recommended project configuration](https://github.com/francescopace/espectre/blob/3.1.0/docs/SDK.md#recommended-project-configuration).

---

## [3.0.0] - 2026-10-07 - Wi-Fi sensing SDK, standalone firmware, and browser tools

ESPectre 3.0 separates the sensing engine, runtime, and firmware frontends. You can embed motion detection in an existing product or install a standalone image.

### Firmware and SDK

- The [C++ SDK](https://github.com/francescopace/espectre/blob/3.0.0/docs/SDK.md) is available as `francescopace/espectre` on the ESP Component Registry. Use `espectre_sdk.h` for the runtime or `espectre_core_sdk.h` for the detectors and temporal sampler. It requires C++17 and ESP-IDF 5.5.3 or later. ESP-IDF 6.x support was verified by compilation only.
- The SDK, application, and protocol have separate [version numbers](https://github.com/francescopace/espectre/blob/3.0.0/docs/SDK.md#versioning). The SDK is available under GPLv3 or a [commercial license](https://github.com/francescopace/espectre/blob/3.0.0/LICENSING.md). The ESPHome frontend remains GPLv3-only.
- Native adds Direct HTTP, optional MQTT with Home Assistant discovery, and HTTPS OTA. Official Native and ESPHome images require [signed updates](https://github.com/francescopace/espectre/blob/3.0.0/docs/SETUP.md#official-images-and-personal-builds).
- [Matter](https://github.com/francescopace/espectre/blob/3.0.0/src/cpp/frontend/matter/README.md) reports motion through an occupancy sensor. These development images are uncertified and have no Matter OTA.

### Sensing and CSI

- Both [detectors](https://github.com/francescopace/espectre/blob/3.0.0/docs/ALGORITHMS.md) use gain-invariant features with AGC enabled. Lightweight calibrates at startup. High Accuracy uses a neural model and starts without calibration, with a default threshold of `0.5` (#186).
- Timestamped slots replace packet-count windows. The sampler uses nearby free slots, preserves gaps, and filters out retransmissions and stray ACKs. Sensing recovers after roaming, reconnecting, or changing traffic sources.
- `traffic_generator_mode` selects `ping` (default), `dns`, `dns_tcp`, experimental `wifi_raw`, or `external`. [CSI capture](https://github.com/francescopace/espectre/blob/3.0.0/docs/CSI.md) supports `auto`, `lltf`, and `ht-vht`. ESP32-C5 adds band selection. Detection at 5 GHz was still uncharacterized in this release.
- The retrained High Accuracy model improves worst-pair recall from 97.1% to 98.3% at the same peak false-positive rate of 0.14%. Re-export custom weights with `ML_FEATURE_LOG_SCALE`.

### Integrations and tools

- Direct HTTP and MQTT share a [JSON API](https://github.com/francescopace/espectre/blob/3.0.0/docs/API.md). Direct uses `/espectre/v1` on port `62587` and advertises [`_espectre._tcp`](https://github.com/francescopace/espectre/blob/3.0.0/docs/DISCOVERY.md). Request diagnostic values with `fields`.
- The Home Assistant [Traffic Generator add-on](https://github.com/francescopace/espectre/blob/3.0.0/tools/ha_traffic_generator_addon/DOCS.md) sends traffic and reports generator and station rates separately (#168, #182).
- Browser tools install, provision, and tune sensors. The release includes a [troubleshooting guide](https://espectre.dev/guides/troubleshooting/) and an NM-CYD-C5 touchscreen example by @RockBase-iot (#166).
- `collect` streams V8 CSI records over HTTP, validates each capture, and closes the stream on interruption. Dataset validation pairs recordings up to three hours apart with matching role and RSSI class.

### Upgrading from 2.x

- Replace `mvs` and `ml` with `lightweight` and `high_accuracy`, and use `LightweightDetector` and `HighAccuracyDetector` in code. Scores and thresholds now use a 0.0–1.0 scale.
- In [ESPHome YAML](https://github.com/francescopace/espectre/blob/3.0.0/src/cpp/frontend/esphome/README.md), replace `segmentation_window_size`, `evaluation_interval`, and `traffic_generator_rate` with `segmentation_window_size_ms`, `evaluation_interval_ms`, and `csi_target_pps`. Remove `segmentation_threshold`, `gain_lock`, `selected_subcarriers`, publish-interval overrides, and `ble_*`. Provision over Improv Serial.
- Hostnames and entity IDs now include a MAC suffix, such as `espectre-a1b2c3.local` (#179). Update OTA addresses and dashboards, and reapply any BSSID pin. Use USB to switch between unsigned personal builds and signed official firmware.
- Use [`./espectre`](https://github.com/francescopace/espectre/blob/3.0.0/docs/CLI.md) instead of `me`. Reflash and redeploy [Micro-ESPectre](https://github.com/francescopace/espectre/blob/3.0.0/src/python/micro_espectre/README.md) with `./espectre micro`. It runs Lightweight with read-only HTTP access. High Accuracy stays on the host. Device-side MQTT and UDP streaming were removed.
- Use Python 3.14 and ESPHome 2026.7.0 or later. Examples moved to `src/cpp/frontend/esphome/examples/`. The old PlatformIO workflow and `components/espectre/` layout were removed. Migrate dataset metadata to format `1.2`.

For earlier SDK or API previews, see the [source migration table](https://github.com/francescopace/espectre/blob/3.0.0/docs/CHANGELOG.md#sdk-source-migration) and [final API changes](https://github.com/francescopace/espectre/blob/3.0.0/docs/CHANGELOG.md#upgrading-from-300-release-candidates).

---

## [2.8.0] - 2026-05-21 - Detection hardening, ML cross-chip reliability, and runtime motion policy

- Hardened detection and calibration across stacks with tighter NBVI defaults, Hampel enabled by default, a 100-packet default window, and a clearer edge-driven motion policy.
- Improved ML reliability across chips with shared CV-normalized turbulence, a refreshed 9-feature model, and stricter training/data quality controls.
- Made `ping` the default CSI traffic source, added `./me detect` for live ML inference, and expanded notebooks and CI/test coverage.

---

## [2.7.0] - 2026-03-17 - ESPectre configuration over BLE and subcarrier normalization

- Added BLE runtime control as a first-class standalone integration surface, including live threshold updates and a Web Bluetooth example client.
- Extended CSI normalization to `256->128`, `228->114`, and `114->128` payload remaps, with aligned behavior and tests across C++ and Micro-ESPectre.

---

## [2.6.0] - 2026-03-08 - ESP32-C5 support, context-aware calibration, and stricter validation targets

- Added ESP32-C5 support and hardened runtime handling on newer chips (`C5`/`C6`).
- Aligned calibration, thresholds, dataset metadata, and ML feature selection more strictly across C++ and Micro-ESPectre.
- Tightened validation targets to `Recall >95%` and `FP <5%` and improved the related tooling and deploy diagnostics.

---

## [2.5.1] - 2026-02-23 - HT STBC multi-antenna router fix

- Fixed HT STBC CSI handling on ESP32-C5/C6 with multi-antenna routers by accepting 256-byte packets and using the first HT20 estimate.
- Fixed Micro-ESPectre NBVI calibration memory issues on ESP32-C3, improved calibration speed, and refreshed performance/snapshot documentation.

---

## [2.5.0] - 2026-02-15 - ML detector, training pipeline, and pre-built firmware

- Added the first experimental ML detector in both ESPHome/C++ and Micro-ESPectre/Python, with a training and weight-export pipeline.
- Added pre-built firmware releases for all supported ESP32 variants.
- Removed the PCA detector and the older P95 calibrator, leaving MVS plus NBVI as the main non-ML path at the time.

---

## [2.4.0] - 2026-01-24 - Live recalibration, adaptive threshold, and PCA

- Added live recalibration, adaptive thresholds by default, and a choice between MVS and experimental PCA detection.
- Standardized the runtime around HT20 CSI, improved calibration/subcarrier handling, and expanded tooling, tests, and Micro-ESPectre support.

---

## [2.3.0] - 2025-12-31 - End-of-year edition

- Added `ESPectre - The Game`, a browser-based motion-controlled tuning and demo client.
- Added sensor customization, external traffic mode, `ping` traffic generation, and configurable gain-lock behavior.
- Improved channel-change handling, NBVI calibration, and board support, including tested ESP32-C3 and original ESP32 paths.

---

## [2.2.0] - 2025-12-19 - Gain lock, low-pass filter, and ML data collection

- Added gain-lock stabilization, low-pass filtering, and baseline variance normalization to make calibration more stable.
- Tightened NBVI behavior, moved variance evaluation to publish time, and auto-configured the required ESP-IDF options in the ESPHome path.
- Added the first labeled ML data-collection infrastructure (`me collect`, `.npz`, and `csi_utils.py`) plus broader testing/documentation.

---

## [2.1.0] - 2025-12-10 - Made for ESPHome compliance

- Updated all example configs to meet "Made for ESPHome" requirements, including provisioning, dashboard import, and project metadata.
- Unified and optimized variance and Hampel behavior across C++ and MicroPython.
- Expanded the test suite and coverage pipeline substantially.

---

## [2.0.0] - 2025-12-06 - ESPHome native integration

- Migrated the platform from standalone ESP-IDF firmware to an ESPHome native integration for Home Assistant.
- Established the dual-platform model: ESPHome/C++ for production, and Micro-ESPectre/MicroPython for R&D and rapid experimentation.
- Moved tests and CI to the ESPHome-oriented workflow with host-side CMake/CTest coverage.

---

## [1.5.0] - 2025-12-03 - Automatic subcarrier selection

- Added zero-configuration subcarrier selection using the Normalized Baseline Variability Index (NBVI) algorithm.
- Calibrated automatically at boot and after `factory_reset`.
- Defined NBVI as `NBVI = 0.3 × (σ/μ²) + 0.7 × (σ/μ)`.
- Achieved F1 97.6%, recall 95.3%, precision 100%, and FP 0%.

---

## [1.4.0] - 2025-11-28 - Major refactoring and technical debt reduction

- Extracted feature calculation into `csi_features.c/h`, reducing `csi_processor.c` by 50%.
- Centralized defaults in `espectre.h` and validation in `validation.h/c`.
- Replaced variance calculation with a numerically stable two-pass implementation.
- Increased the traffic generator maximum from 50 to 1000 pps, with a default of 100 pps.
- Migrated the CLI from Bash to Python for cross-platform use.
- Added `tools/web/espectre-theremin.html` for CSI sonification.
- Removed the redundant `min_length`, `max_length`, and `k_factor` segmentation parameters.

---

## [1.3.0] - 2025-11-22 - ESP32-C6 platform support

- Added Wi-Fi 6 (`802.11ax`) support and the corresponding CSI configuration.
- Made `threshold` and `window_size` configurable at runtime through MQTT.
- Added `tools/web/espectre-monitor.html` for real-time visualization.
- Added CPU and RAM usage to the `stats` command.
- Simplified the MQTT message format and removed segment tracking.

---

## [1.2.1] - 2025-11-17 - Wi-Fi optimization

- Applied ESP-IDF Wi-Fi practices by disabling power saving (`WIFI_PS_NONE`), making the country code configurable, and setting HT20 bandwidth.

---

## [1.2.0] - 2025-11-16 - Simplified architecture and MVS segmentation

- Added Moving Variance Segmentation (MVS) with an adaptive threshold.
- Switched to amplitude-based features, improving separation for skewness and kurtosis by 151%.
- Replaced UDP broadcast traffic generation with ICMP ping.
- Used all 64 available subcarriers instead of filtering the set to 52.
- Added `temporal_delta_mean` and `temporal_delta_variance`, bringing the feature count to 10.

---

## [1.1.0] - 2025-11-08 - Automatic calibration system

- Used Fisher's criterion to select four to six features automatically from a set of eight.
- Applied a fourth-order Butterworth filter with an 8 Hz cutoff.
- Added a Daubechies `db4` wavelet filter for high-noise environments.
- Persisted configuration in NVS across reboots.
- Split the implementation into 10 specialized modules.

---

## [1.0.0] - 2025-11-01 - Initial release

- Added CSI-based movement detection for ESP32-S3 with Hampel and Savitzky-Golay filters, 15 features, four detection states (`IDLE`, `MICRO`, `DETECTED`, and `INTENSE`), MQTT publishing, and a CLI tool.
- Supported traffic rates from 10 to 100 pps, latency below 50 ms, and a range of 3 to 8 m.
