# Changelog

All notable changes to this project will be documented in this file.

## [3.3.0] - work in progress

### Motion dataset and host tools

- Read [raw V9 recordings](../tools/README.md#raw-v9-datasets) from the public motion and presence datasets with support for LLTF, HT40, and STBC. Six C6 trials include both estimates. The default training and replay catalogs stay unchanged.
- Opt in to [Raw CSI V9](API.md#csi-record-layout) with `collect --record-version 9` to save the complete admitted driver payload, per-packet STBC evidence, and the HT20 and HT40 smoothing recommendation over HTTP or USB. V8 remains the default. Detection still uses the normalized 64-bin view.
- The CLI [pseudonymizes saved V8 and V9 recordings](ML_DATA_COLLECTION.md#data-privacy) automatically, including binary headers and catalog entries. New recordings use relative clocks, retain the Wi-Fi RX clock’s position within each 80 ms High Accuracy bin, and omit endpoints, contributor names, and free text.
- **Breaking change.** The collector, training tools, emulator, and host tests now use Parquet. Run `python -m tools.lib.motion_dataset` after installing the updated requirements to prepare the [motion dataset](https://huggingface.co/datasets/espectre-dev/motion). New captures and the local catalog stay outside Git.
- C++ tests read Parquet directly with Carquet. Install the [host codec dependencies](../test/cpp/README.md#quick-start) before building the tests.
- CI compares C++ and Python motion results on the primary CSI recordings and checks the Monitor and CLI against the official ESPHome 3.2.3 image on an emulated ESP32-S3.
- Changes to CSI decoding now invalidate cached replays. Performance and dataset quality reports use project defaults, so local device settings and firmware builds no longer make them appear out of date.

### Experimental stationary presence on ESP32-C5

- The [C5 LLTF precision trial](../tools/README.md#c5-lltf-precision-trial) alternates 8-bit and 12-bit captures on a USB receiver at 2.4 or 5 GHz. A second C5 running Native provides a simultaneous 8-bit reference over Wi-Fi.
- Compare [HT20 Balance and Clocked](../tools/README.md#ht20-balance-replay) offline on C5 recordings at 2.4 GHz, including cold starts and outside-room activity.
- Replay [8-bit and 12-bit LLTF, VHT20, and HT40](../tools/README.md#c5-precision-and-bandwidth-replay) on 30 paired blocks from the separate public C5 catalog. The host tool compares presence and breathing candidates without changing live detection.
- Audit [C5 STBC signaling](../tools/README.md#c5-stbc-diagnostics) on local V9 captures and inspect supplied association capabilities offline.
- Compare paired periodic signals across [uncertain animal activity and empty controls](../tools/README.md#animal-activity-control) on the C5.
- Compare [SOBI and five amplitude projections](../tools/README.md#c5-breathing-modes) offline on equal-duration C5 VHT20 and HT40 recordings.
- Replay two candidate breathing rates on [Native waveforms](../tools/README.md#two-frequency-replay-on-native-display-waveforms) or [raw C5 subcarriers](../tools/README.md#two-frequency-replay-on-raw-c5-subcarriers). Compare independent and shared tracking across projections.
- Verify the [C5 profile dataset](../tools/README.md#c5-profile-release-verification) and preview an append-only Hugging Face release before publishing reviewed session pairs.
- Published the [C5, C6, and S3 presence dataset](https://huggingface.co/datasets/espectre-dev/presence) as GPLv3 Parquet files on Hugging Face. The [replay tools](../tools/README.md#frozen-c5-replay) download verified recordings on demand and reuse cached files.
- Native ESP32-C5 now uses one [B/BOTH detector with Clocked](ALGORITHMS.md#experimental-stationary-presence) and a matching [Python replay](../tools/README.md#clocked-c5-replay). It reuses packet admission, amplitudes, and motion decisions. Detection can start in an occupied room and runs with the monitor closed.
- On C5 HT20 at 2.4 GHz, [Balance](FEATURES.md#ht20-balance-on-c5) delays confirmation when phase changes are strong and amplitude energy is spread across frequencies. It relaxes entry checks for one minute after a complete positive decision. The [breathing display](ALGORITHMS.md#amplitude-evidence-and-display) keeps paired peaks in a consistent order when possible and uses the shared spectrum to fill gaps. Motion can still confirm presence at the next group boundary. LLTF keeps its existing policy.
- On C5 VHT20 at 5 GHz, strong stationary evidence can confirm presence after ten seconds. The breathing estimate reuses the 30-second presence spectrum and requires a current peak supported by a previous estimate.
- On C5 HT20 and VHT20, the [breathing tracker](FEATURES.md#shared-frequency-memory-on-c5) follows two candidate rates across three projections. It confirms both peaks on one projection before allowing them to move between projections. Only a fresh pair appears together. The display puts the rate closest to the previous unfiltered primary first. During motion, the tracker shows a fresh primary only when it stays close to a recent quiet rate or passes a 30-second CSI check. Motion and presence decisions are unchanged.
- On C5 VHT20, recover a missing [second breathing estimate](ALGORITHMS.md#amplitude-evidence-and-display) from current joint fits and spatial differences in the existing amplitude features. Check continuity and competing harmonics while keeping the original pairs, primary rate, and motion decisions.
- Native on ESP32-C5 now spreads presence and breathing analysis across loop cycles, prioritizing motion evaluation. It shortens batches of spectral work when time permits and can defer a periodic status update by one cycle. High Accuracy keeps its model and evaluation cadence. SDK callers can opt into [cooperative processing](SDK.md#experimental-stationary-presence).
- [Motion & presence](https://espectre.dev/tools/monitor/) shows motion and [presence](../src/cpp/frontend/native/README.md#experimental-stationary-presence) as separate states on one chart. A green band below the time axis marks detected presence. Movement can trigger presence during the 30-second countdown. Insufficient data can leave the result unknown. Nearby activity outside the room can trigger a response. Home Assistant motion entities are unchanged.
- The experimental [Breathing tool](https://espectre.dev/tools/breathing/) shares the monitor’s [Direct event](API.md#events) and Demo session. It displays a filtered waveform and up to two candidate rates, with optional full-screen viewing.
- **Core SDK preview migration.** Replace the share and profile helpers with [shared packet amplitudes](SDK.md#experimental-stationary-presence), `PresenceDetector::process_packet()`, and `observe_motion()`. The runtime manages this handoff automatically. Direct clients should read `state` and accept missing spectral readings. The experimental comparison fields and the Python Clocked replay’s `baseline` column have been removed.

### CSI reliability

- Disable [station beamforming feedback](CSI.md#station-beamforming-feedback) automatically on compatible radios. The policy covers VHT SU and MU on C5 and HE feedback on C5 and C6. The [5 GHz receiver tests](FEATURES.md#vht-feedback-and-csi-gaps-on-c5) isolate VHT MU on one C5 link. HE feedback suppression still needs hardware validation.

### Wi-Fi band on ESP32-C5

- Choose **Auto**, **2.4 GHz**, or **5 GHz** in ESPectre Manager 0.5.3. It shows the connected band and channel separately and warns about incompatible Wi-Fi Raw destinations.
- Native adds a Home Assistant MQTT select and a [Direct and MQTT command](API.md#temporary-wi-fi-band-selection). A failed association restores the previous selection after 60 seconds, even without the broker.
- Official ESPHome C5 images expose the built-in Wi-Fi selector and channel sensor. ESPHome uses its normal recovery settings. Rebooting restores Auto on ESPHome and the configured startup policy on Native.

### Firmware updates, Wi-Fi, and diagnostics

- The [Native OTA command](CLI.md#native-ota) installs a newer signed application over Direct HTTP on a trusted LAN. During the upload, Native rejects Wi-Fi changes over Direct and Improv Serial. Connected browser tools receive the result if the upload fails. Older official builds can gain local upload support through a [newer catalog update or USB installation](../src/cpp/frontend/native/README.md#local-ota-uploads).
- Only repository administrators can create, update, or delete single-level `release/*` branches. Pushes to these branches produce [officially signed Native and ESPHome artifacts](RELEASING.md#ci-and-publication) without changing the OTA catalogs.
- If a late Wi-Fi policy change fails to disconnect the station, the next setup attempt retries negotiation of the saved capabilities. After setup, the runtime retries with increasing delays if the driver rejects a reconnect request during renegotiation.
- Complete Direct diagnostics requests use fewer copies and avoid unnecessary field comparisons. The response fields and number formatting stay the same.

### ESPHome

- The NM-CYD-C5 example exposes its display entities to Home Assistant, and the XIAO example keeps sensing without an API client.
- **Breaking:** Removed the external `espectre` component, deprecated in 3.2.0.
- Official images and examples now use ESPHome’s built-in `espectre` component with the `espectre_direct` add-on.
- On ESP32-S2, the Direct add-on restores the USB CDC console fix so macOS can find the same serial port after flashing. Closing the port no longer restarts the board when macOS drops both control lines together.
- Development builds follow ESPHome `dev`. The ESP32-C3 retained motion hit counts of 1 and 255 after a reboot, whether set through Home Assistant or Direct.
- The examples use the SDK from the same revision as the Direct add-on. Override it with `espectre_direct.sdk.path` or `ESPECTRE_SDK_ROOT`.

### SDK and discovery

- Both Arduino motion examples fit the default ESP32-C5 app partition. Sketches that use `experimental_presence` now need the [presence and breathing build flag](../src/cpp/frontend/arduino/README.md#optional-presence-and-breathing-on-esp32-c5). ESP-IDF components keep their existing defaults.
- Applications using the optional binary upload callback in `DirectHttpServiceConfig` must keep its HTTP task alive through the response. The new fields change the structure layout. Rebuild existing integrations with the SDK. Native builds with [SDK 3.2.3](CLI.md#building-against-an-sdk-bundle) retain catalog updates and omit local uploads, presence and breathing, the shared sensing budget, and Wi-Fi band selection.
- On targets with `CONFIG_SOC_WIFI_SUPPORT_5G`, the SDK traffic link options now wrap `esp_wifi_connect`. Remove any competing wrapper in the application before linking.
- The SDK adds independent [experimental HT40 build options](CSI.md#experimental-ht40) for Native, ESPHome, and Matter at 2.4 GHz on each frontend's supported chips and at 5 GHz on ESP32-C5. Both default to off. Sensing preserves half steps in adjacent I/Q averages. V8 keeps the rounded 8-bit projection. All six chips can compensate for abrupt HT40 smoothing transitions after a quiet history. The correction affects only detector input. V9 preserves up to 512 driver bytes. The earlier rounded projection was tested on Native C5 at 5 GHz. The new precision has been verified offline.
- The new `StandaloneWifiService::station_update_result()` reports the driver result for immediate and deferred Wi-Fi updates. Existing integrations can [rebuild the SDK with the firmware](SDK.md#versioning) without source changes. Recompilation is required because the class layout has changed.
- `WifiProvisioningService` calls `prepare_callback` once for both verification and rollback. When restoring a previous network, it waits for reconnection before calling `resume_callback`. Clearing the settings after a failed first setup now triggers the completion callback with `apply_state()` set to `ROLLED_BACK` and `config().ssid` empty.
- Direct now supports `espressif/mdns` 1.16.x. ESPHome, Native, and Matter use 1.16.1.
- Fixed Direct connections to `localhost` and `[::1]` in Chromium browsers that distinguish loopback addresses from LAN devices.

### Browser tools and USB installation

- Try [Motion & presence](https://espectre.dev/tools/monitor/) and [Breathing](https://espectre.dev/tools/breathing/) in Demo mode. For live readings, use [Native firmware for ESP32-C5](SETUP.md#official-images-and-personal-builds) that advertises the `presence` event over Direct. Devices running 3.2.3 retain their motion controls.
- The USB installer refreshes the firmware catalog before installation, guides you through manual boot mode, and reads metadata in smaller blocks to avoid losing bytes over USB. Separate sessions no longer interfere with each other.
- Lost serial bytes no longer stop the USB installer or close its console. The installer waits for an outstanding serial write before requesting Matter setup codes. If a board drops its USB port when the installer restarts it, the installer shows the boot mode steps. Error messages distinguish a port that cannot be opened from a disconnected board.
- If the first Wi-Fi connection fails, Native now reports the error over USB as soon as it clears the failed settings. You can retry immediately. When the retry succeeds, sensing resumes unless you stopped it.
- If Native cannot apply or save new Wi-Fi settings, sensing stays paused until the previous network reconnects and gets an IP address.
- Web Flash and `./espectre provision` now allow up to two minutes by default for Wi-Fi setup on Native and ESPHome, giving the board time to switch networks.
- Auto-tune resumes after a connection loss.

### Spectre & Rose

- [Spectre & Rose](https://espectre.dev/tools/game/) replaces the endless run with four levels you can play in any order. Spectre and Rose start side by side until the Glitch carries Rose away. Help Spectre rescue her in the ruins. You can skip the opening scene and the tutorial independently.
- Each level has three lives, a score multiplier, up to three stars, and its own animated scenery and soundtrack. The music speeds up during boss fights. The Router takes 4 hits to defeat, the Guardian takes 6, the Microwave takes 8, and the Glitch takes 12. A bar above each boss shows how many hits remain.
- The browser saves the best scores and stars, with separate records for Demo and sensors. The game slows down for sensors that report less frequently and pauses if readings stop.

### ESPectre Manager

- Version 0.5.1 encrypts the saved map and device address cache. [Back up the app data](../tools/home_assistant_addon/DOCS.md#back-up-and-restore-the-map) so you can restore the files and their key together.
- Version 0.5.2 keeps the map available when devices such as HomeKit Bridge report identifiers with more than two fields. You can calibrate again as soon as Home Assistant confirms completion, without waiting for the map to refresh. The manager warns both ends of a Wi-Fi Raw path when their bands or channels differ. The fixed destination stays in place until you choose to use the access point.

### Upgrading from 3.2.x

- Use ESPHome 2026.12.0 or later for all examples.
- Remove `espectre` from `external_components`. Keep the top-level `espectre:` block. Load `espectre_direct` separately if you need the Direct API.
- Before upgrading, record the detection profile, CSI traffic source, packet spacing, motion hit counts, and any BSSID pin or fixed destination. Reapply them after the first boot. To restore counts above 20, use an ESPHome build that includes [#24572](https://github.com/esphome/esphome/pull/24572). It accepts 1–255 hits and keeps the defaults of 4 for ON and 3 for OFF.
- Update your Home Assistant dashboards. Only the C5 examples keep WiFi Channel. All examples drop the admitted, filtered, stale, and out-of-order CSI rates. Supported Wi-Fi Raw senders now expose **CSI Traffic Target MAC** by default.
- See the [migration guide](../src/cpp/frontend/esphome/README.md#moving-from-the-external-component) for renamed YAML options and entity mappings.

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
