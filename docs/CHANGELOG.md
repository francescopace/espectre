# Changelog

All notable changes to this project will be documented in this file.

## [3.2.3] - work in progress

### New features

- **Diagnostics examples.** Open `Diagnostics` in Arduino IDE or create the `wifi_diagnostics` project from the ESP-IDF Component Registry. Both report Wi-Fi signal strength, calibration, CSI rates, detector window occupancy, and queue drops once a second, with suggestions for troubleshooting.
- **ESPectre Manager.** The ESPectre Traffic Generator app for Home Assistant upgrades in place to ESPectre Manager 0.5.0. Drag between devices on the live map to connect sensors and senders. Choose the protocol and recipients, then check reception, movement, and detector settings. The map imports your protocol and recipients once, including IPv4 addresses outside Home Assistant. Network settings stay in **Configuration**.
- **Home Assistant dashboards.** Select an ESPHome or Native MQTT sensor in ESPectre Manager and choose **Create dashboard**. The manager builds an editable dashboard from the sensor’s available entities and preserves existing cards. The [same YAML template](../tools/home_assistant_addon/home-assistant-dashboard.yaml) also works for manual setup.
- **Native MQTT discovery.** Home Assistant adds a **Sensing** switch. **Motion Detected** and **Movement Score** show `unknown` until sensing is ready again. The retained `wifi` payload includes the connected AP’s `bssid`.
- **Wi-Fi Raw destinations.** Home Assistant can change the destination on supported senders using `auto` or `lltf`. Use **CSI Traffic Target MAC** on Native or **Wi-Fi Raw Destination** on the external ESPHome component.
- **ESPHome diagnostics.** The external component adds **CSI Traffic Multicast Group** and **CSI Traffic UDP Port**. Source examples also expose **WiFi BSSID**.
- **ESPHome Direct add-on.** With the add-on from this release and SDK 3.2.2 or later, Device settings can scan for access points and set or clear a BSSID pin. New raw CSI streams return HTTP `409` during verification or rollback.
- **Direct SDK selection.** The add-on uses its checkout when available. It checks the final SDK during code generation, including `ref` and `path` overrides in `esp32.framework.components`. A built-in component that supports 255 motion hits requires SDK 3.2.3 or later, even with default counts. Older components still work with SDK 3.2.0 or later and keep their original limits.
- **Built-in ESPHome component.** On ESPHome 2026.12 or later, add **WiFi Channel** with the `wifi_info` sensor to check the channel in ESPectre Manager. Wi-Fi Raw senders can expose **CSI Traffic Target MAC** to change the destination in Home Assistant or through Direct.
- **Motion settings.** Native, Matter, and the external ESPHome component raise the consecutive reading limit from 20 to 255. Defaults stay at 4 to detect motion and 3 to clear it. At 250 ms per reading, `motion_off_hits: 240` clears motion after one idle minute. MicroPython caps higher values at 255. Motion detection uses the limits reported over Direct and MQTT.
- **Matter occupancy sensor.** ESPectre now identifies Wi-Fi CSI as RF sensing. The `Occupancy` attribute still reports motion with the same hold time.
- **Matter device information.** Community builds report Francesco Pace as the manufacturer, ESPectre as the model, and the chip name (for example, `ESP32_S3`) as the hardware version string.
- **Calibration status.** On devices with live sensing updates, Monitor asks you to stay still and blocks duplicate requests during Lightweight calibration. This also applies when Home Assistant or a settings change triggers calibration. The SDK and the `sensing` resource expose the ID, trigger, and result of the current or last cycle. Monitor uses the ID to ignore late results and still supports older firmware.
- **Auto-tuning.** **Auto-tune** under **Motion settings** tests traffic sources and packet spacing in High Accuracy mode. It discards measurements affected by settings changes and verifies the restored settings before offering to apply a recommendation. If it detects a conflict with another controller's changes, it waits for you to select **Restore settings**.
- **Diagnostic report.** **Generate report** in Motion detection samples CSI rates and Wi-Fi signal for 30 seconds. It includes recent motion and faults. Preview, copy, or download the redacted report.
- **CSI collection.** `collect` shows CSI packets received per second. Use `--no-udp` for an external sender or `--transport usb --usb-port PORT` for native USB Serial/JTAG. You can combine both options.
- **Offline CSI analysis.** [analyze_presence_phase.py](../tools/analyze_presence_phase.py) compares phase measurements from HT20 recordings of empty rooms and stationary occupants. Add `--motion-features` to compare motion features on the same recordings. The device detector is unchanged.

### SDK additions

The [SDK versioning policy](SDK.md#versioning) now allows opt-in API additions in patch releases. SDK 3.2.3 keeps the default motion hit range of 1 through 20. Rebuild the SDK and your firmware together. CI compiles and runs selected SDK 3.2.2 tests against the current SDK.

- **MQTT on ESP-IDF 6.** The SDK and Native accept `espressif/mqtt` 1.x again. Versions 1.1.0 and 1.2.0 build on ESP32-C5 with ESP-IDF 6.1.1. Applications can still select 1.0.0.
- **Traffic replies.** `CsiTrafficService` adds `track_replies()` and `reply_count()`. Custom generators can implement `ICsiTrafficGenerator::track_csi_traffic_replies()` and `csi_traffic_reply_count()`. Existing generators keep the callback-based startup check and can still define their own `reply_count()`.
- **Raw Wi-Fi lifecycle.** Custom generators can override `ICsiTrafficGenerator::on_raw_link_state_changed(RawLinkState)` to pause raw transmissions on Wi-Fi events. Existing generators can keep their own `set_raw_link_ready(bool)` methods. Integrations that manage Wi-Fi directly can forward `WiFiLifecycleManager::set_raw_link_callback()` notifications to `CsiTrafficService::set_raw_link_ready(bool)`.
- **Home Assistant MQTT discovery.** Custom frontends opt in to the Sensing switch and Wi-Fi Raw destination discovery by setting both `sensing_state_topic` and `command_request_topic`. The SDK leaves both discovery records untouched by default. Native opts in.
- **Raw CSI over USB.** Enable `CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG` on supported targets. Direct clients can select USB when `capabilities.csi.usb_serial_jtag` is true. HTTP remains the default. Both use V1 framing and V8 records.
- **Raw CSI buffers.** `ESPECTRE_RAW_CSI_BATCH_RECORDS` and `ESPECTRE_RAW_CSI_QUEUE_DEPTH` expose the existing limits of 4 records per batch and 16 queued records.
- **Native diagnostics.** Native joins Bridge in reporting `csi_accepted_total`, the cumulative count of accepted CSI samples.
- **Motion hit limits.** Set `RuntimeConfig::motion_hits_max` to accept up to 255 readings. Use the same [`EspectreCommandProfile`](SDK.md) for discovery and parsing. The original five-field `EspectreCapabilityProfile` and parsers keep the limit of 20. Direct uses the lower of the runtime limit and `RuntimeControlSink::motion_hits_max` (default 20). It validates both counts before applying any field.

### Fixes

- **Matter startup.** On restart, ESPectre avoids a duplicate Wi-Fi connection request and waits for the network before starting discovery and restoring saved subscriptions. If DNS-SD initialization fails, ESPectre retries up to three times. First-time Bluetooth pairing is unchanged.
- **Calibration and replay.** Exhausted calibration budgets stay exhausted even when packet weights exceed the range of a 32-bit counter. Python replay now uses one byte per time slot to track occupancy, matching the C++ sampler.
- **Native MQTT credentials.** Changing the scheme, host, or port clears any username or password omitted from the update. For the same broker, omitted credentials keep their saved values.
- **SDK registry package.** The ESP-IDF component archive now includes its own `idf_component.yml` manifest.
- **ESP-IDF example flash space.** Both [SDK examples](SDK.md#example-build-results) now reserve 2 MiB for the app on 4 MiB of flash. This leaves more room for optional services on ESP32-C5 and ESP32-C6. Applications that import the SDK keep their own partition tables.
- **ESP32-C5 reception on 5 GHz.** At startup, `auto` scans the current channel once if verified traffic yields too few accepted CSI samples. Unrelated frames and isolated samples no longer prevent recovery. Capture stays on VHT20.
- **ESP32-C5 direct transmission.** With automatic band selection, `wifi_raw` can send VHT20 frames to a peer on 5 GHz. The workaround covers ESP-IDF 5.5.3 through 5.5.6 and 6.1.1.
- **Wi-Fi Raw recovery.** The `wifi_raw` generator pauses when the station disconnects, stops, or reassociates. It rebuilds the frame using the current connection before resuming. This reduces transmission errors during band changes, radio restarts, and roaming. A send already in progress can still fail.
- **ESP32-S2 startup.** On ESP-IDF 6.1.1 with Log V2, the SDK component and Native route early logs through ROM so the device can boot before the heap is ready. This also covers the SDK example. Projects that use the SDK source lists directly can call `espectre_apply_s2_log_v2_fix()` after `idf_component_register()`.
- **ESP32-S2 USB.** Native and the ESPHome external component now use the chip's ROM USB CDC console by default. Both drop the TinyUSB dependency. Native keeps ESP-IDF logs out of multi-packet Improv replies. ESPHome selects the logger UART, fixing a build error with 2026.12. The external component requires ESPHome 2026.12.0b4 or later when Improv shares the USB CDC console.
- **ESPHome networking.** The external component now rejects IPv6-only configurations during YAML validation. You can enable IPv6 alongside IPv4.
- **ESPHome motion after reboot.** The external component reports **Motion Detected** as soon as sensing is ready. In an empty room, Home Assistant now shows `off` without waiting for the first movement.
- **ESPHome S3 examples.** Device Builder imports the LED, Touch LCD, or Web Server configuration that the device runs. The LED shows the first motion reading, including green for an idle room.
- **CYD-C5 display.** The header follows the active detection profile. The graph records every published movement score, including repeated values and peaks between screen refreshes.
- **ESPHome firmware versions.** CI checks the version in signed OTA images. The web flasher checks the OTA slot selection before reporting an installed version from flash.
- **Traffic management.** ESPectre Manager checks known recipients through their Home Assistant controls and pauses discovery when the map is idle. The standalone traffic generator keeps manually saved addresses visible when the device list fills up.
- **Device selection.** Web tools and the standalone traffic generator verify device identity before making changes. The CLI checks the ID of devices selected through discovery. Select the device again if another device takes its IP address. Disconnecting clears unsaved MQTT credentials in **Device settings**.
- **CSI collection.** `collect` handles hostnames, preserves explicit HTTP ports, and catalogs concurrent recordings. The SDK blocks new sessions during shutdown and checks that reception resumes after collection.
- **Sensing recovery.** Matter refreshes occupancy when sensing resumes. Arduino reports ongoing motion after interruptions. Micro-ESPectre marks sensing unavailable during recalibration or after a full detector window without admitted samples.
- **CSI freshness and diagnostics.** The C++ runtime measures sample age from arrival and processes queued frames before checking readiness. This avoids false interruptions at low packet rates. Disarming sensing, losing Wi-Fi, or starting raw CSI collection clears cached rates and window occupancy immediately. Disconnecting also clears the last Wi-Fi signal strength and channel.
- **Motion callbacks.** The SDK reports the last detector transition in each batch of queued frames with the score and threshold from that evaluation, even with live telemetry off. When readiness and motion change in the same loop, the [SDK integration example](SDK.md#add-sensing-to-your-firmware) and the Arduino `MotionDetection` sketch report the final state once. The sketch distinguishes unavailable sensing from idle and prints the score and threshold. Arduino preserves the original `onReady()` event when `onMotion()` starts another operation.
- **Native events.** MQTT and Direct HTTP publish Lightweight threshold updates without triggering an extra MQTT motion event.
- **Browser tools.** You can retry failed connection handshakes. Game threshold sliders work even if you open the game before Motion detection.
- **MicroPython startup.** `micro deploy` verifies filenames and bytecode before installing the app and launcher. After a power loss during the switch, the launcher restores the previous app on restart.
- **Collection timing.** `collect` waits for fresh CSI. It schedules UDP markers independently so decoding no longer delays them.
- **USB collection on macOS.** After a board reset, `collect` can rediscover the selected USB Serial/JTAG receiver.
- **USB after flashing.** With `--chip` set to C3, C5, C6, S2, or S3, the CLI waits for native USB during Improv provisioning and Micro-ESPectre deployment, startup, and verification. It checks each port's USB metadata during the same scan and rejects incompatible consoles. An explicit `--port` takes priority. On POSIX systems, closing `monitor` or `provision` on a Native or ESPHome USB CDC console leaves the modem control lines alone.
- **Provisioning timeout.** Port selection, password entry, and serial requests share one deadline. ESPHome can switch to an available UART bridge after half the timeout or 10 seconds, whichever comes first.
- **Raw CSI buffer.** Standard captures use 1,536 fewer bytes of device RAM.
- **Firmware benchmarks.** The runner checks the serial port, duration, and Matter controller before flashing. Passing requires complete heap and CSI samples, advancing timestamps, nondecreasing uptime, and a continuous Direct SSE motion stream. Runtime load, loop timing, and detector timing use complete performance windows. Reports show the initial loop peak separately, preserve partition percentages across runs, and leave interrupted `--update` cases pending for `--resume`.
- **Micro-ESPectre CORS.** Direct responses now specify a single valid origin. Browsers can display live motion events and generate diagnostic reports.
- **Motion detection demo.** Calibration, Auto-tune, and diagnostic reports require a connected device.
- **Website performance.** Loading browser tools on demand cuts initial homepage JavaScript by 47% before compression.
- **Browser accessibility.** Improved keyboard navigation, confirmation dialogs for destructive actions, progress indicators, and text input. You can simulate motion with the keyboard in Monitor and Theremin.
- **Firmware builds.** Native, Matter, and all six Micro-ESPectre targets now use ESP-IDF 6.1.1. Micro-ESPectre's automatic backend skips incompatible local installations before trying Docker. CI also tests Arduino-ESP32 4.0.0. ESPHome builds use 2026.12.0. [Update Home Assistant to 2026.9.0 or later](https://esphome.io/blog/2026/12/16/esphome-2026-12/#home-assistant-compatibility) before installing the firmware to preserve existing entities.
- **Micro-ESPectre.** Development builds pin [upstream MicroPython commit `d7af18cf8077`](https://github.com/micropython/micropython/commit/d7af18cf8077fff38365961bd4d5ac8d17cd0212).
- **Dependencies.** Updated the web flasher to Improv Serial SDK 3.1.1. Updated `minimatch` and `cross-spawn` to fix vulnerabilities in JavaScript quality checks.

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

ESPectre 3.0 splits the sensing engine, runtime, and frontend so Wi-Fi motion detection can run inside other firmware. It turns the three release candidates into one stable release.

Coming from 2.x? Read up to "Upgrading from 2.x". Tested a release candidate? Jump to "For release candidate testers".

### Highlights

- C++ source SDK on the ESP Component Registry as `francescopace/espectre`, for C++17 or later and ESP-IDF 5.5.3 or later. ESP-IDF 6.x is build-validated only. See the [SDK guide](https://github.com/francescopace/espectre/blob/3.0.0/docs/SDK.md).
- Standalone Native firmware with Direct HTTP, MQTT, Home Assistant discovery, and HTTPS OTA.
- Matter occupancy-sensor frontend that reports motion. Images are uncertified development builds without Matter OTA. See the [Matter guide](https://github.com/francescopace/espectre/blob/3.0.0/src/cpp/frontend/matter/README.md).
- Browser tools for installation, provisioning, configuration, and tuning, plus one `./espectre` CLI.
- Two detectors on a `0.0–1.0` probability scale: Lightweight, the default, calibrates at startup; High Accuracy is a neural model that needs no calibration.

### Sensing and CSI

- Timestamp-based temporal sampling replaces packet-count windows. Missing slots stay explicit.
- Both detectors use gain-invariant features, so AGC stays on. See the [algorithm reference](https://github.com/francescopace/espectre/blob/3.0.0/docs/ALGORITHMS.md).
- `traffic_generator_mode` selects `ping` (default), `dns`, `dns_tcp`, `wifi_raw` (experimental), or `external`.
- Build-time capture policies `auto`, `lltf`, and `ht-vht`. ESP32-C5 adds 2.4/5 GHz selection; 5 GHz detection is uncharacterized. See [CSI acquisition](https://github.com/francescopace/espectre/blob/3.0.0/docs/CSI.md).
- Retransmitted frames and stray ACKs no longer add CSI samples.
- Sensing resumes after roaming, and ESPHome skips periodic roaming scans.
- Raw CSI collection streams V8 records over HTTP, and `collect` validates every capture.

### SDK, integrations, and tools

- Modular SDK: use the full runtime or only the detectors through `espectre_core_sdk.h`. MQTT, Direct, and provisioning are optional.
- Dual license: GPLv3 or commercial. The ESPHome frontend stays GPLv3-only. See [licensing](https://github.com/francescopace/espectre/blob/3.0.0/LICENSING.md).
- Separate SDK, application, and protocol versions with a documented compatibility contract. See [SDK versioning](https://github.com/francescopace/espectre/blob/3.0.0/docs/SDK.md#versioning).
- Direct HTTP and MQTT share one JSON contract. Direct uses `/espectre/v1` on port `62587`, and discovery uses `_espectre._tcp`. See the [API reference](https://github.com/francescopace/espectre/blob/3.0.0/docs/API.md) and [discovery reference](https://github.com/francescopace/espectre/blob/3.0.0/docs/DISCOVERY.md).
- Official images accept only signed OTA updates. See [official images and personal builds](https://github.com/francescopace/espectre/blob/3.0.0/docs/SETUP.md#official-images-and-personal-builds).
- Home Assistant [Traffic Generator add-on](https://github.com/francescopace/espectre/blob/3.0.0/tools/ha_traffic_generator_addon/DOCS.md) (#168), with generator and station traffic reported separately (#182).
- Micro-ESPectre runs native Lightweight detection with HTTP delivery. High Accuracy stays host-side.
- Browser [troubleshooting guide](https://espectre.dev/guides/troubleshooting/) and an NM-CYD-C5 touch-display example by @RockBase-iot (#166).
- Dataset validation pairs recordings up to three hours apart with matching role and RSSI class.

### Upgrading from 2.x

- Detectors: `mvs` → `lightweight`, `ml` → `high_accuracy`, `MVSDetector` → `LightweightDetector`, `MLDetector` → `HighAccuracyDetector`. Scores and thresholds use `0.0–1.0`.
- ESPHome YAML: `segmentation_window_size` → `segmentation_window_size_ms`, `evaluation_interval` → `evaluation_interval_ms`, `traffic_generator_rate` → `csi_target_pps`. Remove `segmentation_threshold`, `gain_lock`, `selected_subcarriers`, publish-interval overrides, and `ble_*`. Provision over Improv Serial. See the [ESPHome guide](https://github.com/francescopace/espectre/blob/3.0.0/src/cpp/frontend/esphome/README.md).
- Hostnames and entity IDs gain a MAC suffix, such as `espectre-a1b2c3.local` (#179). Update OTA addresses and dashboards, and reapply any BSSID pin. Example YAML lives in `src/cpp/frontend/esphome/examples/`.
- CLI: use `./espectre`, with MicroPython commands under `./espectre micro`. Browser tools, `mqtt`, and `collect` replace the old `me` workflows. See the [CLI guide](https://github.com/francescopace/espectre/blob/3.0.0/docs/CLI.md).
- Micro-ESPectre: reflash and redeploy. Device-side High Accuracy, MQTT, and UDP streaming are gone. See the [Micro-ESPectre guide](https://github.com/francescopace/espectre/blob/3.0.0/src/python/micro_espectre/README.md).
- Requirements: Python 3.14, ESPHome 2026.7.0 or later, and ESP-IDF 5.5.3 or later. PlatformIO and the old `components/espectre/` layout are gone.
- Leaving unsigned personal builds needs one USB flash of signed official firmware. Migrate dataset metadata to format `1.2`.

### For release candidate testers

#### Changed since 3.0.0-rc3

- Temporal admission fills free neighbouring slots: median occupancy 92.3% → 93.9%.
- High Accuracy retrained with `log1p` inputs: worst paired recall 97.1% → 98.3% at the same 0.14% peak false-positive rate.
- New `wifi_scan_allowed()` for firmware that runs its own Wi-Fi scans.
- `CsiCaptureProfile` and `CsiCapturePolicy` are open enums, and the core-only detector interface sits outside the compatibility promise.
- Dataset pairs can span three hours instead of 30 minutes.
- New browser troubleshooting guide.

#### Fixed since 3.0.0-rc3

- High Accuracy starting with the Lightweight threshold instead of `0.5` (#186).
- Lightweight calibration ignoring a traffic-source change, such as `ping` → `dns`.
- ESP32-S3 staying in calibration after a Wi-Fi reconnect.
- CSI runaway on weak links: retransmissions and ACKs pushed a 100 pps source to 217 records/s.
- `collect` skipping its quality checks since rc1 and passing captures with long gaps.
- `collect` hanging on Ctrl+C, and failed sends leaving the CSI stream open.
- Arduino source builds failing to link.
- Web flasher corrupting commands after a metadata read; it now uses esptool-js 0.7.0.

#### Upgrading from 3.0.0 release candidates

- ESPHome: `csi_traffic_mode` → `traffic_generator_mode`, also for `_select`. Saved rc1/rc2 `csi_traffic` settings no longer migrate. Delete retired Native Home Assistant entities manually, and update firmware before using the add-on.
- C++: apply the [rc3 SDK migration table](https://github.com/francescopace/espectre/blob/3.0.0-rc3/docs/CHANGELOG.md#sdk-source-migration), then `TrafficGeneratorMode::EXTERNAL` → `EXTERNAL_HOST`.
- `ESPECTRE_SDK_VERSION_NUMBER` → `ESPECTRE_SDK_VERSION_AT_LEAST()`. `espectre_device_id_from_mac()` is gone.
- API clients: resource methods replace `POST /request`, `motion` replaces telemetry, and `GET /csi` replaces raw-session commands. Diagnostics need explicit `fields`, and V7 records are gone. See the [API reference](https://github.com/francescopace/espectre/blob/3.0.0/docs/API.md).
- Re-export custom High Accuracy weights; inference requires `ML_FEATURE_LOG_SCALE`.
- `TrafficGeneratorManager` → `TrafficGeneratorService` in `traffic_generator_service.h`. Keep calling `loop()` on it and on `CsiTrafficService` after `stop()`.
- `on_live_telemetry()` takes a `RuntimeSnapshot`, and `set_config()` returns `false` after setup.
- `persist_runtime_overrides` defaults to `false`; first-party firmware enables it. `clear_persisted_overrides()` erases saved controls.
- `RuntimeConfig::threshold` defaults to the selected detector's value. Setup faults without `CONFIG_ESP_WIFI_CSI_ENABLED`.

---

## [3.0.0-rc3] - 2026-09-26 - SDK on the ESP Component Registry and ESP-IDF 6 support

### Highlights

- Published the SDK as the `francescopace/espectre` component on the [ESP Component Registry](https://components.espressif.com/components/francescopace/espectre).
- Added ESP-IDF 6.x support to the SDK, alongside 5.5.3 and later.
- Added the Home Assistant [Traffic Generator add-on](https://github.com/francescopace/espectre/blob/3.0.0-rc3/tools/ha_traffic_generator_addon/DOCS.md) (#168).
- Improved device discovery and sensing recovery after Wi-Fi roaming.

### Added

- ESP-IDF 6.x support in the SDK. Official firmware stays on 5.5.5; see [SDK.md](https://github.com/francescopace/espectre/blob/3.0.0-rc3/docs/SDK.md#esp-idf-compatibility-validation).
- Registry packages with a Wi-Fi sensing example, validated by consumer builds before and after publication.
- The SDK API reference on the website, covering every public type.
- A [troubleshooting guide](https://espectre.dev/guides/troubleshooting/) on the website, organized by symptom, including the traffic source fix for calibration that never finishes (#188).
- The Traffic Generator add-on for 64-bit Home Assistant OS, with an Ingress panel for traffic control and live diagnostics, including ESPHome devices (#168).
- Generator Rate and Traffic RX Rate sensors in Home Assistant (#182).
- Warnings when a runtime loop iteration or a traffic generator send stalls for 100 ms or more, naming the slow steps.
- An NM-CYD-C5 ESPHome example with a touch display, contributed by @RockBase-iot (#166).
- `BaseDetector` calibration hooks `on_startup_calibration_abandoned()`, `startup_calibration_conclusive()`, and `calibration_motion_ceiling()`. Defaults keep the previous behavior.
- `RuntimeConfig::persist_runtime_overrides`: set it to false when your firmware owns configuration, so live control changes are neither restored nor saved.

### Changed

- **Breaking:** Official ESPHome images use MAC-suffixed hostnames such as `espectre-a1b2c3.local`. After the first update, use the new hostname for OTA and update dashboard entity IDs (#179).
- **Breaking:** The SDK exports only its root include directory; use layer-prefixed includes such as `#include "runtime/runtime_config.h"`.
- **Breaking:** `IEspectreRuntime` is internal. `RuntimeConfig` and `WifiBandPolicy` moved to `runtime/runtime_config.h`, which replaces `runtime/runtime_interface.h`.
- **Breaking:** `espectre_sdk.h` no longer includes the ESPectre Protocol; include `espectre_protocol_sdk.h`. Diagnostic JSON helpers moved to `runtime/runtime_diagnostics_protocol.h`, and diagnostic profiles have named constants.
- **Breaking:** `RuntimeDiagnosticsSnapshot` groups its fields as `link`, `traffic`, `csi`, `platform`, and `performance`, for example `csi.accepted_total`. Wire names are unchanged.
- **Breaking:** Renamed SDK symbols so each name says what it controls, such as `TrafficGeneratorMode`, `RuntimeConfig::threshold`, and `set_threshold()`. Wire names, ESPHome YAML keys, and saved settings are unchanged.
- **Breaking:** `traffic_generator_mode: external` replaces `csi_traffic_mode` in the protocol, ESPHome YAML, Kconfig, and the SDK. The Home Assistant "CSI Traffic Ownership" select is gone; "CSI Traffic Source" gains `external`. Saved settings migrate; update clients and firmware together.
- **Breaking:** `kNativeLoopPriority` left the SDK; the Native frontend defines its own.
- **Breaking:** Removed unused SDK API, including `parse_json_array_objects()`, two `RawCsiStopReason` values, and `RawCsiPacketView::wifi_rx_start_ts_ns`. `publish_frontend_mqtt_message()` drops its `config` argument.
- **Breaking:** `wifi_band_policy` defaults to `AUTO` on every target. A hand-built `RuntimeConfig{}` on ESP32-C5 now selects the band automatically.
- Traffic diagnostics report internal generation (`generator_pps`) and station traffic (`traffic_tx_pps`, `traffic_rx_pps`) separately, so the generator rate reads zero when no generator runs (#182).
- The SDK requires MQTT and mDNS only when enabled, and no longer requires the HTTP server.
- ESPHome devices no longer run periodic roaming scans, which took the radio off-channel for up to 12 seconds every 5 minutes.
- `update_sensing` returns `unsupported` for a threshold the device cannot change.
- CLI discovery waits six seconds by default and asks devices to reply directly.
- One `cd.yml` workflow publishes releases to the production registry and `main` and `develop` snapshots to the [staging registry](https://components-staging.espressif.com/components/francescopace/espectre) (#178).

### Fixed

- Fixed runtime loop stalls from taking the lwIP core lock and from stopping the traffic generator. Firmware that drives `TrafficGeneratorManager` or `CsiTrafficService` directly must keep calling `loop()` after `stop()`.
- Fixed sensing not resuming after roaming with a retained IPv4 address, and startup waiting on a Wi-Fi scan.
- Fixed CSI staying silent on S3 and C5 after switching from `wifi_raw` to another traffic source.
- Fixed Lightweight calibration: movement no longer pushes the threshold close to 1.0, and quiet rooms no longer drive it to about 0.01. It now stays between 0.095 and 0.987.
- Fixed MOTION and availability flickering during brief CSI coverage dips.
- Fixed `update_sensing` applying some fields before rejecting another. Custom frontends should pass the new optional validator to `FrontendCommandEngine::execute()`.
- Fixed a failed startup calibration dropping the active detector, an unchanged detector losing its threshold, and `shutdown()` leaving availability ready.
- Fixed `espectre collect` ignoring its own startup calibration.
- Fixed mDNS replies to common query types and browser discovery running out of HTTP connections. See [DISCOVERY.md](https://github.com/francescopace/espectre/blob/3.0.0-rc3/docs/DISCOVERY.md#limits).
- Fixed Native rebooting while checking for OTA updates.
- Fixed `matter qr` and `monitor --reset` leaving the device in the firmware loader, and Matter reporting its version as `unknown`.
- Fixed standalone Wi-Fi leaking resources, truncating full-length credentials, and giving up on reconnection.
- Fixed source-list builds of the Direct sources missing the mDNS link wrapper; use `ESPECTRE_RUNTIME_ESP_IDF_DIRECT_LINK_OPTIONS`.
- Fixed the WiFi Channel sensor showing decimals (#181).

### Removed

- **Breaking:** Removed the `traffic_packets_total` diagnostic; use `get_generator_packets_total()` or `get_packets_received()` (#182).
- **Breaking:** Removed `initialize_primary_console()`; integrations set up their own console.
- **Breaking:** Removed `wifi_tx_rate.h` from the services facade; call `apply_station_tx_rate()` from `network_traffic.h`.
- **Breaking:** Removed `ESPECTRE_CORE_INCLUDE_DIRS` and `ESPECTRE_RUNTIME_INCLUDE_DIRS`.
- **Breaking:** Removed CSI V7 binary record support. Existing NPZ datasets still load.
- **Breaking:** Removed `RuntimeProfile` and its helpers; set `traffic_generator_mode` instead.
- **Breaking:** Removed `RuntimeSubcarrierSource` and the subcarrier snapshot fields; read `RuntimeFrontendController::subcarriers()`.
- **Breaking:** Removed `csi_traffic_mode` helpers, `make_runtime_sensing_config()`, and `visit_runtime_diagnostics()`. The `validate_runtime_*()` helpers are now internal.
- **Breaking:** Removed the unused raw stream command path, including the last `FrontendCommandEngine::execute()` argument. Raw CSI collection opens with `GET /csi`.
- **Breaking:** Removed `handle_device_config_command()` and its types; use `parse_espectre_config_command()` and `parse_espectre_mqtt_config_command()`.
- **Breaking:** Removed `ESPECTRE_DIRECT_MAX_REQUEST_ID_SIZE` and `ESPECTRE_DIRECT_MAX_METHOD_SIZE`; use `ESPECTRE_COMMAND_ID_MAX_LENGTH`.
- **Breaking:** Removed `BaseDetector::packet_index_`; read `total_packets_`.

### SDK source migration

Updating C++ code from rc2 is a compile-and-replace pass. Behavior changes only where noted. The external traffic setting also changes on the wire, in Kconfig, and in ESPHome YAML; saved settings migrate on their own.

| rc2 | rc3 |
|-----|-----|
| `#include "runtime/runtime_interface.h"` | `#include "runtime/runtime_config.h"` |
| `IEspectreRuntime` | Internal; use `RuntimeFrontendController` |
| Protocol, JSON, and transport contracts from `espectre_sdk.h` | `#include "espectre_protocol_sdk.h"`; the services and MQTT headers include it |
| Diagnostic JSON and field helpers in `runtime/runtime_diagnostics.h` | `runtime/runtime_diagnostics_protocol.h` |
| Profile masks `1U`, `2U`, `4U`, `7U` | `ESPECTRE_DIAGNOSTIC_PROFILE_NATIVE`, `_BRIDGE`, `_MICRO`, `_ALL` |
| `CsiTrafficMode`, `config.csi_traffic_mode = EXTERNAL` | `config.traffic_generator_mode = TrafficGeneratorMode::EXTERNAL` |
| `RuntimeTrafficMode` | `TrafficGeneratorMode` |
| `config.csi_capture_profile` | `config.csi_capture_policy` |
| `config.segmentation_threshold` | `config.threshold` |
| `config.segmentation_window_size_ms` | `config.window_size_ms` |
| `RUNTIME_SEGMENTATION_THRESHOLD_DEFAULT` | `RUNTIME_THRESHOLD_DEFAULT` |
| `RUNTIME_SEGMENTATION_WINDOW_SIZE_MS_*` | `RUNTIME_WINDOW_SIZE_MS_*` |
| `set_threshold_runtime()`, `set_motion_hits_runtime()`, `set_detection_algorithm_runtime()` | `set_threshold()`, `set_motion_hits()`, `set_detection_algorithm()` |
| `set_csi_traffic_mode_runtime(EXTERNAL)` | `set_traffic_generator_mode(TrafficGeneratorMode::EXTERNAL)` |
| `set_traffic_generator_mode_runtime()` | `set_traffic_generator_mode()` |
| `traffic_mode_name()`, `parse_traffic_mode()` | `traffic_generator_mode_name()`, `parse_traffic_generator_mode()` |
| `runtime_traffic_mode_valid()`, `runtime_traffic_mode_supported()` | `runtime_traffic_generator_mode_valid()`, `runtime_traffic_generator_mode_supported()` |
| `csi_traffic_mode_name()`, `parse_csi_traffic_mode()`, `runtime_csi_traffic_mode_valid()`, `csi_traffic_mode_is_sensing_control()` | Removed; `traffic_generator_mode_name()` returns `external` |
| `csi_traffic_mode:` (ESPHome YAML), `CONFIG_ESPECTRE_CSI_TRAFFIC_MODE_EXTERNAL`, `csi_traffic_mode` (protocol) | `traffic_generator_mode: external`, `CONFIG_ESPECTRE_TRAFFIC_GENERATOR_MODE_EXTERNAL`, `traffic_generator_mode: "external"` |
| `make_runtime_sensing_config()` | `RuntimeConfig{}` |
| `snapshot.fixed_subcarriers` | `controller.subcarriers()` |
| `diagnostics.csi_accepted_total`, `diagnostics.wifi_rssi_dbm` | `diagnostics.csi.accepted_total`, `diagnostics.link.rssi_dbm`; see the grouping entry above |
| `on_periodic_update(snapshot, packets_received)` | `on_periodic_update(snapshot, csi_accepted)`; same signature |
| `RuntimeProfile`, `RuntimeSubcarrierSource`, `visit_runtime_diagnostics()` | Removed |
| `FrontendCommandEngine::execute(..., raw_stream_callback)` | Drop the last argument; raw CSI collection opens with `GET /csi` |
| `handle_device_config_command()` | `parse_espectre_config_command()`, `parse_espectre_mqtt_config_command()` |
| `ESPECTRE_DIRECT_MAX_REQUEST_ID_SIZE` | `ESPECTRE_COMMAND_ID_MAX_LENGTH` |
| `ESPECTRE_DIRECT_MAX_METHOD_SIZE` | Removed; command names use the canonical registry |
| `BaseDetector::packet_index_` | `total_packets_` |

Two behavior changes need a decision:

- A hand-built `RuntimeConfig{}` on ESP32-C5 now uses `AUTO` band selection. Set `wifi_band_policy = WifiBandPolicy::BAND_2G` to keep 2.4 GHz.
- If your firmware owns configuration, set `persist_runtime_overrides = false` so saved controls no longer override it.

---

## [3.0.0-rc2] - 2026-09-16 - Signed firmware, CSI capture controls, and standalone SDK builds

### Highlights

- Verify browser downloads with signed catalogs; Native and ESPHome require signed OTA updates.
- Build all first-party frontends against extracted SDK bundles through `ESPECTRE_SDK_ROOT`.
- Select CSI capture profiles at build time and try experimental `wifi_raw` traffic on supported chips.
- Read selected diagnostics over Direct HTTP and MQTT, including frontend loop timing.

### Firmware and sensing

- Native OTA uses the shared firmware catalog; rolling firmware and SDK manifests use channel names.
- Reject invalid CSI and report stale sensing as unavailable, preserving raw CSI framing.
- Add `auto`, `lltf`, and `ht-vht` capture profiles; 5 GHz detection remains uncharacterized. See [CSI.md](CSI.md#capture-profiles).
- `wifi_raw` requires `auto` or `lltf` and is disabled on ESP32-C6; `ping` remains the default.
- Allow custom IPv4 destinations for internal traffic generators. See [SDK.md](SDK.md#traffic-destination).
- Default station TX rates to 6.5 Mbps on classic ESP32 and Auto elsewhere, independently of sensing.
- Resume CSI after reassociation or roaming with retained IPv4 state, without requiring another `GOT_IP` event.
- Pin CPU clocks per target, reclaim Native IRAM, and save 6 KiB in the C++ raw CSI queue.

### SDK and diagnostics

- Derive SDK versions from packaged metadata or integrator overrides, independently of firmware versions; missing or incomplete metadata uses `0.0.0`.
- Move Improv Serial support outside the SDK and share command validators with ESPHome controls.
- Micro-ESPectre Direct validates JSON and parameters; non-empty bodies require the JSON media type.
- Share `csi_hw_error_pps` across C++ and MicroPython, and expose C++ frontend loop duration as `loop_time_ms`.

### Web tools, builds, and maintenance

- Show the newest Release or Preview firmware on the home badge, and suggest replacement routes on 404 pages.
- Reduce benchmark HTTP traffic, recover stale SSE readiness, and report setup failures with diagnostic evidence.
- Update ESPHome to `2026.9.0`, host dependencies, and website packages, including the Rollup security fix.
- Add dependency audits and quality reports; block releases on license violations, scanner failures, and applicable high, critical, or unscored CVEs.
- Store build packages, caches, and audit output under `.cache/`.

### Breaking changes and migration

- Diagnostics without `fields` return a catalog; use explicit fields or `["*"]` for values. Upgrade clients and firmware together. See [API.md](API.md#diagnostics).
- OTA services, version comparison, release catalogs, and OTA types move from the SDK runtime to shared frontend code.
- Replace `RuntimeFrontendController::quiesce_for_ota()` with `quiesce()`; replace `espectre_firmware_version()` calls by supplying the application version through runtime interfaces.
- Remove `RuntimeDiagnosticsSample::csi_classified_pps` and `csi_provenance_rejected_pps`, plus diagnostics `csi_classified_total` and `csi_estimate_length_mismatch_total`.
- Remove `TemporalCsiSampler` counters `duplicate_packets`, `missing_timestamp_packets`, and `gap_resets`.
- Convert `CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS` overrides to strings `"0"`, `"6"`, or `"6.5"`, or remove them to adopt target defaults.
- Update saved `CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY` overrides to adopt the new default of `1`.
- Rebuild and flash Micro-ESPectre firmware before deploying the application, which now requires `espectre_native_wifi`.
- Use USB when switching between unsigned personal builds and signed official firmware. Matter still has no OTA. See [SETUP.md](SETUP.md#official-images-and-personal-builds).

---

## [3.0.0-rc1] - 2026-09-05 - Wi-Fi sensing SDK, multi-frontend support, ready for new runtimes

ESPectre 3.0 makes Wi-Fi sensing a building block for your own products. This first release candidate introduces a C++ SDK and separates the sensing engine from the runtime and frontend, so developers can bring it into their own firmware and extend it to new integrations.

Install, configure, and tune a sensor from the browser, or use one CLI from the first firmware build through deployment, diagnostics, and CSI collection. ESPHome is joined by standalone Native and Matter firmware, all built on the shared sensing engine. Matter controller validation remains limited in this release candidate.

### Highlights

- Embed ESPectre in your own product: the public C++ source SDK offers the sensing runtime or direct access to the detectors. Commercial licenses are available for proprietary firmware, alongside GPLv3 for open-source use.
- Add runtimes and frontends around the same sensing engine. Portable runtime contracts separate detection from platform services and product integrations. ESP-IDF is the supplied full runtime backend, with ESPHome, Native, and Matter reference frontends.
- Install and tune from the browser: the web suite at [espectre.dev](https://espectre.dev/tools/) covers firmware flashing, Wi-Fi provisioning, device configuration, live monitoring, and detection tuning. Controls adapt to each device's supported capabilities.
- Use one CLI throughout the device lifecycle. `./espectre` builds, flashes, provisions, deploys, discovers devices, and sends control requests. It also provides serial monitoring, diagnostics, raw CSI collection, and an interactive MQTT client.
- Choose the detector for your product: Lightweight keeps CPU and memory costs low; High Accuracy uses a neural model and starts without quiet-room calibration. Both report motion on the same `0.0-1.0` probability scale.

### SDK, firmware, and tools

- The SDK has two public entry points. `espectre_core_sdk.h` exposes the detectors and temporal sampler for products that already own CSI capture. `espectre_sdk.h` adds sensing, calibration, events, and the ESP-IDF runtime backend. The documented contract covers source compatibility, capabilities, ownership, threading, errors, optional components, and versioned release bundles. Logging is optional and frontend-owned, so the shared SDK does not depend on `esp_log` and remains silent unless the integration registers a sink.
- Lightweight is the default detection profile, with a two-feature weighted model and startup calibration. High Accuracy uses an eight-feature phaseless neural model and starts from a trained threshold. Both use gain- and scale-invariant production features, so maintained firmware keeps AGC enabled.
- One versioned application API spans Direct HTTP, SSE, and optional MQTT. HTTP and MQTT share resource payloads, operation names, validation, and result codes. Direct resources live below `/espectre/v1` on port `62587`, and `GET /events` carries resource snapshots and per-evaluation motion events. Native publishes its supported resource snapshots and control operations over MQTT; `health` provides retained availability and Last Will, while motion events remain unretained. Capability profiles declare the resources, operations, events, and features supported by each frontend.
- Local discovery now uses one first-party DNS-SD service across every networked frontend. Devices advertise `_espectre._tcp.local.` with their Direct endpoint and protocol metadata, and `./espectre devices` validates that record instead of relying on ESPHome or Matter service schemas. The hosted portal can discover devices without an extension, cloud relay, or address-range scan: it resolves a fresh nonce-scoped `.local` hostname, then an eligible Native, ESPHome, or Matter device performs the bounded browse and returns validated endpoints. Browser discovery requires IPv4, working mDNS, and Local Network Access.
- Native is standalone ESP-IDF firmware with Direct HTTP sensing and HTTPS OTA updates. MQTT and Home Assistant MQTT Discovery are optional. It uses standard Improv Serial for provisioning and has no BLE dependency.
- Matter adds a firmware frontend for the standard occupancy sensor device type. Each device generates its own onboarding data, and its QR code remains available from serial output, Improv Serial, the web flasher, or `./espectre matter qr`. Sensing starts only after commissioning. Direct stores a BSSID preference for the commissioned SSID without changing Matter-owned credentials. The hardware benchmark commissions the device with a CHIP Tool build that matches the firmware, scores both detectors, and does not retain onboarding data or fabric secrets. Current images use development VID/PID and example device attestation credentials, do not support Matter OTA, and have limited controller validation.
- Micro-ESPectre is a micropython, read-only sensing frontend. The deployed application uses Lightweight Detector, the shared managed traffic generator with deployment-time `ping`, `dns`, or `dns_tcp` selection, six read-only HTTP resources plus session-only recalibration, one motion SSE stream, mDNS discovery, and serial logging. Its profile enforces production Origin validation, a 10-second SSE heartbeat, a 512-byte request limit, a 4,096-byte event limit, one client, and one frame in flight. The High Accuracy ML model remains available in Python for host research and C++/Python validation but is not copied to the device.
- Temporal CSI sampling replaces packet-count windows. Packet timestamps define a stable slot grid that retains the candidate nearest each slot and leaves missing slots empty. Traffic generators avoid catch-up bursts, detector resets do not rephase the sampling grid, and ESP-IDF frontends expose explicit `ping`, DNS/UDP `dns`, and persistent `dns_tcp` sources. Ping remains the shared schema default and the published product configuration default.
- The runtime selects the CSI capture profile for each chip and band. ESP32-C5 defaults to automatic 2.4/5 GHz selection and can be pinned to either band, using HT20 on 2.4 GHz and VHT20 on 5 GHz while excluding HE capture. Detection quality on 5 GHz has not yet been characterized. ESP32 and ESP32-S2 select LLTF20 to admit legacy OFDM traffic while preserving the canonical centered 64-bin raw and detector views; other 2.4 GHz targets continue to use HT20.
- CSI collection runs over a single HTTP response across supported ESPectre frontends. `GET /espectre/v1/csi` starts the exclusive collection and TCP close ends it, without a bearer or explicit start/stop commands. `./espectre collect` starts the shared external UDP marker generator before opening the response and saves CSI V8 records with PHY and device provenance. Derived sensing events pause during collection and resume only after sensing is ready. HTTP does not pace or decimate records, and bounded firmware queues report drops explicitly.
- ML corpus curation and promotion keep selection and holdout distinct. New captures require explicit environment and dataset-role metadata before validation. `train_ml_model.py --evaluate-selection` runs candidate deployment gates without opening holdout, while `--evaluate-gates` remains the final read-only check for a fixed candidate.
- The web tools provision Native and ESPHome over standard Improv Serial, configure and monitor supported C++ frontends, manage Native MQTT and OTA settings, and read Matter onboarding data. The suite also includes a motion game and Wi-Fi Theremin. USB flashing, provisioning, and Matter QR reading require a Chromium-based browser. ESPHome images retain their fallback access point but no longer include BLE provisioning.
- Release downloads include factory and OTA images for ESPHome and Native, factory images for Matter, SDK bundles, and `firmware-compliance-<channel-or-version>.zip`. Commercial licensing covers the shared engine and eligible integrations; the ESPHome frontend remains GPLv3-only. Contributions are subject to CLA and DCO checks. Native OTA accepts only a strictly newer release, prerelease, or rolling `git describe` identity.

### Breaking changes and migration

- The unreleased Direct RPC contract is replaced without aliases. Replace `POST /espectre/v1/request` with the resource methods documented in `API.md`; replace telemetry with `motion`; replace explicit raw-session start, bearer-bound `/csi`, and stop with a single `GET /csi` response lifetime; and update mDNS consumers to use `path=/espectre/v1` without an `events` TXT field. MQTT clients must use the retained resource topics and consolidated `update_device`, `update_sensing`, `recalibrate`, `read_diagnostics`, `check_ota`, and `start_ota` commands.
- Detector identifiers, C++ names, and the metric scale changed without compatibility aliases. Replace `mvs` with `lightweight`, `ml` with `high_accuracy`, `MVSDetector` with `LightweightDetector`, `MLDetector` with `HighAccuracyDetector`, and the corresponding `DetectionAlgorithm::MVS` / `ML` values with `LIGHTWEIGHT` / `HIGH_ACCURACY`. Update movement and threshold integrations from the former `0–10` assumptions to the shared `0.0–1.0` probability scale.
- The repository command wrapper is now `./espectre`. Run MicroPython commands under `./espectre micro`, and run `collect` and `mqtt` from the repository root. Replace the former `micro-espectre/me` `ui`, `detect`, `stream`, and collection workflows with the browser tools, the MQTT client, or `./espectre collect` as appropriate. Raw collection now uses HTTP, and `--pps` controls the external generator.
- ESPHome configuration now follows the temporal sampler. Replace `segmentation_window_size`, `evaluation_interval`, and `traffic_generator_rate` with `segmentation_window_size_ms`, `evaluation_interval_ms`, a positive `csi_target_pps`, and an explicit `csi_traffic_mode`. Drop `segmentation_threshold`, `gain_lock`, `selected_subcarriers`, the configurable publish interval, and the legacy BLE channel settings `ble_channel_enabled`, `ble_server_id`, `ble_control_char_id`, `ble_sysinfo_char_id`, `ble_telemetry_char_id`, and `ble_telemetry_interval_ms`. Use Improv Serial for USB provisioning.
- Micro-ESPectre is now read-only at runtime. MQTT transport and commands, device-side High Accuracy deployment, and the UDP CSI streamer are removed. Flash the matching project firmware once, keep Wi-Fi settings in `config_local.py`, use `micro deploy` for `.mpy -O3` application updates, and monitor through Direct HTTP, SSE, or serial output.
- Micro-ESPectre now uses `espectre-<device_id>.local`. Update manually saved endpoints or rediscover the device; the former `espectre-micro-<suffix>.local` hostname has no compatibility alias. Its `device` resource and mDNS TXT record now use the ESP-IDF application version and target chip.
- The supported build baseline changed. ESPHome requires at least `2026.7.0`, host and ML workflows require Python `3.14`, ESP-IDF integrations require ESP-IDF `>= 5.5`, and PlatformIO-backed builds are no longer supported.
- Dataset metadata moved from format `1.0` to `1.2`. Consumers of 2.8.0 `.npz` captures must migrate to the versioned metadata schema.
- C++ integrations must move to the supported SDK facade. Include `espectre_sdk.h`, keep dependencies flowing from frontend to runtime to core, and update code that depends on the former `components/espectre/` layout or namespace.
- ESPHome examples and firmware names changed. Replace repository paths beginning with `examples/` with `src/cpp/frontend/esphome/examples/`, including package URLs that reference an example YAML file. Full-flash images now use `espectre-esphome-<channel-or-version>-<chip>.bin`, and OTA images use `espectre-esphome-<channel-or-version>-<chip>-ota.bin`.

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
