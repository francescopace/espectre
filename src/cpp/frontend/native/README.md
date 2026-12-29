# ESPectre Native frontend

Native is the standalone ESP-IDF firmware for Direct HTTP, optional MQTT, Home Assistant MQTT Discovery, and firmware updates through a published channel or a local upload. This guide covers its provisioning, integrations, build options, and recovery.

## Getting started

Follow the [setup guide](../../../../docs/SETUP.md) to select a supported board, flash Native, provision Wi-Fi, and check sensing. Wi-Fi alone is enough to use Device settings and Motion detection. Add MQTT in Device settings when you need Home Assistant MQTT Discovery or broker-based clients.

### Local ESP-IDF workflow

Complete the local build prerequisites in [local build prerequisites](../../../../docs/CLI.md#local-build-prerequisites), then run:

```bash
./espectre native build --chip s2 --ota-channel develop --clean
./espectre native flash --chip s2 --port /dev/cu.usbmodemXXXX
./espectre monitor --port /dev/cu.usbmodemXXXX
```

`--ota-channel` sets the default OTA channel. See [`native` and `matter` commands](../../../../docs/CLI.md#native-and-matter) for all options.

Improv Serial uses the main serial console. On classic ESP32, the UART sends LF as a single byte so binary packets retain their checksums. If log lines appear indented, enable LF-to-CRLF display conversion in the terminal.

On ESP32-S2, the default build uses the chip's ROM USB CDC console (`CONFIG_ESP_CONSOLE_USB_CDC`). Improv reads and writes raw bytes across USB packets. The console drops log output while an Improv frame is in progress to keep its checksum intact. If your build directory still contains the previous TinyUSB configuration, run `./espectre native build --chip s2 --clean` once to regenerate it.

On ESP32-C3, ESP32-C5, ESP32-C6, and ESP32-S3, the defaults enable `ESPECTRE_EMULATOR_CSI_REPLAY`, which lets CI replay recorded CSI into the published image inside Espressif's emulator. It starts only when the factory MAC carries a marker that real chips cannot have; see [emulator CSI replay](../../../../tools/README.md#emulator-csi-replay).

Per-chip settings live in `app/sdkconfig.defaults.<idf_target>`, which the CLI loads after the shared defaults. CPU frequency is explicit for every supported chip: 240 MHz on ESP32, ESP32-S2, ESP32-S3, and ESP32-C5, and 160 MHz on ESP32-C3 and ESP32-C6. Add future chip-specific overrides to these files.

### Experimental HT40 sensing

The SDK provides two [HT40 sensing](../../../../docs/CSI.md#experimental-ht40) options under **ESPectre Sensing**. Both default to off. For a local build, add the setting for each band you want to `src/cpp/frontend/native/app/sdkconfig.wifi` and rebuild with `--clean`, for example `./espectre native build --chip c5 --clean`. On ESP32-C5, you can enable either band or both.

| Band | Build setting | Targets | Hardware testing |
|---|---|---|---|
| 2.4 GHz | `CONFIG_ESPECTRE_HT40_PAIRS_2G=y` | ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6 | Pending on all targets |
| 5 GHz | `CONFIG_ESPECTRE_HT40_PAIRS_5G=y` | Targets with `SOC_WIFI_SUPPORT_5G`, currently ESP32-C5 | [C5 sensing trial](../../../../docs/FEATURES.md#c5-lltf-precision-and-channel-width) |

Use an access point that negotiates HT40 on the selected band. Select **External** and send [unicast marker traffic](../../../../docs/CSI.md#external-sources) through the access point to the receiver at 100 packets/s. Check for `device.csi_profile=ht40`, a sustained `csi_accepted_pps` near the target, and `sensing.ready=true`. A 20 MHz peer sender cannot drive this profile.

Use [`collect --record-version 9`](../../../../docs/CLI.md#collect) over HTTP or supported USB to save the original HT40 driver bytes. V8 remains the default and streams the averaged grid. Both versions report 40 MHz for HT40. Wi-Fi Raw still selects LLTF with the default capture policy.

### Binary CSI over USB

Use the board’s native USB Serial/JTAG connector for CSI. In menuconfig, enable the USB Serial/JTAG driver, select UART as the primary console and no secondary console, then enable `CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG`. The UART remains available for logs and provisioning. Standard builds leave USB CSI disabled.

| Native target | USB CSI support and verification |
| --- | --- |
| ESP32-C3, ESP32-C5, ESP32-C6, and ESP32-S3 | USB captures completed on all four targets at 100 and 3,500 requested UDP markers/s. See the [CSI throughput measurements](../../../../docs/CSI.md#measured-csi-capture-throughput). |
| ESP32, ESP32-S2 | This USB Serial/JTAG peripheral is unavailable. Use HTTP for CSI. |

Use the receiver’s Direct address and native serial port in the [collection command](../../../../docs/CLI.md#collect).

## Direct HTTP

After Wi-Fi connects, run `./espectre devices --frontend native` to find the Direct endpoint. Use Device settings for configuration and OTA, and Motion detection for sensing controls and diagnostics. The endpoint never returns stored Wi-Fi or MQTT passwords.

See the [API reference](../../../../docs/API.md) for resources, events, limits, and security; the [discovery reference](../../../../docs/DISCOVERY.md) for endpoint discovery; and [`collect` command](../../../../docs/CLI.md#collect) for raw CSI collection. For a local browser-tool build, enable `CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED` and follow [local preview](../../../../docs/web/README.md#local-preview); published firmware leaves loopback origins disabled.

## Wi-Fi provisioning and recovery

Use Improv Serial to set the Wi-Fi SSID and password over USB. It returns a Device settings link for the connected device. Direct HTTP can inspect the association, scan for access points on the provisioned network, select a BSSID, or remove saved Wi-Fi credentials. The build sets the default band policy. ESP32-C5 also supports a temporary selection while running.

If the first Wi-Fi connection fails, Native clears the failed settings and reports `UNABLE_TO_CONNECT` over Improv Serial. You can retry immediately without restarting the board. Sensing resumes when the retry succeeds unless you stopped it.

If a previous network was configured, Native tries to reconnect to it before reporting the failure. Sensing stays paused during rollback until the previous network gets an IP address.

A scan can briefly interrupt sensing and network traffic. Changing the BSSID disconnects clients while Native tests the new access point; if it fails, the previous settings come back, even after a power loss. Automatic selection clears the pin and channel hint. See [Wi-Fi scan and BSSID selection](../../../../docs/API.md#wi-fi-scan-and-bssid-selection) for requests and [Wi-Fi and capture lifecycle](../../../../docs/CSI.md#wi-fi-and-capture-lifecycle) for capture restart behavior.

Removing Wi-Fi credentials in Device settings disconnects the station and returns it to Improv Serial provisioning.

Holding BOOT for 3 seconds clears the saved Wi-Fi settings and returns to Improv Serial provisioning. BOOT is GPIO0 on ESP32, ESP32-S2, and ESP32-S3, GPIO9 on ESP32-C3 and ESP32-C6, and GPIO28 on ESP32-C5. Change the pin or hold time with the `ESPECTRE_RECOVERY_BUTTON_*` options if your board differs.

Frontend-owned defaults in [`Kconfig.projbuild`](espectre/Kconfig.projbuild) are useful for reproducible lab images. Runtime provisioning stored in NVS takes precedence.

| Option | Purpose |
| --- | --- |
| `ESPECTRE_WIFI_SSID` | Initial Wi-Fi SSID |
| `ESPECTRE_WIFI_PASSWORD` | Initial Wi-Fi password |
| `ESPECTRE_WIFI_BSSID` | Optional AP-radio pin |
| `ESPECTRE_WIFI_BAND_2G`, `ESPECTRE_WIFI_BAND_5G`, `ESPECTRE_WIFI_BAND_AUTO` | Build-time band policy |
| `ESPECTRE_WIFI_CHANNEL` | Optional channel hint (`0` scans normally) |
| `ESPECTRE_RECOVERY_BUTTON_*` | Physical recovery GPIO and hold policy |

Every target defaults to `auto`, which uses the bands the radio has: 2.4 GHz on single-band chips, and automatic selection on ESP32-C5. ESP32-C5 can also be pinned to `2g` or `5g`. See [capture profiles](../../../../docs/CSI.md#capture-profiles) for capture-profile selection and the limits of 5 GHz sensing.

### Change the band on ESP32-C5

In ESPectre Manager, select the sensor and choose **Wi-Fi Band** below **Protocol**, then **Apply**. **Auto** lets the station choose a band. **2.4 GHz** and **5 GHz** restrict it to that band. Check **Connected band** and **Wi-Fi channel** to see the actual link. A BSSID identifies a particular access point radio. Native rejects a band that conflicts with a pinned BSSID or configured channel.

The [Direct and MQTT command](../../../../docs/API.md#temporary-wi-fi-band-selection) pauses sensing, restarts Wi-Fi, and resumes traffic and calibration when the link returns. It keeps credentials, broker settings, and sensing settings. Rebooting restores the configured startup policy.

If the station cannot obtain IPv4 on the selected band within 60 seconds, Native restores its previous policy once, even if it was Auto. Normal Wi-Fi retries handle any further outage. An unavailable broker or poor CSI coverage cannot trigger this rollback. Check the Wi-Fi Raw destination after switching. A fixed peer must share the new channel. The `auto` destination follows the associated access point.

## Experimental stationary presence

Native runs [B/BOTH with Clocked](../../../../docs/ALGORITHMS.md#experimental-stationary-presence) on ESP32-C5 at any supported target rate. It uses the motion detector’s admitted packets, amplitudes, and debounced state. It can start in an occupied room and runs even with MQTT alone or no clients connected. Motion calibration is unchanged. Other chips, ESPHome, and Matter leave presence disabled.

The C5 [shares loop time](../../../../docs/ALGORITHMS.md#clocked-occupancy-comparison) between motion, presence, and breathing automatically. A reading can appear a fraction of a second after its measurement interval closes. The five-second decision grid stays fixed.

1. Choose a sensing path. **Wi-Fi Raw** uses LLTF from acknowledgments returned by the access point or the selected peer. **External** measures traffic from another device. Native automatically selects [Balance](../../../../docs/FEATURES.md#ht20-balance-on-c5) for HT20 at 2.4 GHz and accelerated entry for VHT20 at 5 GHz.
2. Connect [Motion & presence](https://espectre.dev/tools/monitor/) to the board over Direct on a trusted network. When the device advertises the [presence event](../../../../docs/API.md#events), the Monitor shows separate **Motion** and **Presence** states. Only Direct clients receive presence readings.
3. Check the verdict every five seconds. Motion can trigger **Detected** during the 30-second signal countdown. **Unknown** means there is too little evidence for a verdict. Each half-second needs at least ten admitted packets. A shortfall breaks the window. Low packet rates can prevent a negative verdict. Recording raw CSI pauses detection.
4. The green band below the motion chart’s time axis marks when **Presence** was **Detected**. Gaps can reflect missing readings. They do not prove the room was empty.
5. Select **View breathing** to open [Breathing](https://espectre.dev/tools/breathing/) on the same connection. It shows the filtered waveform, sampled every half second when available, and up to two candidate rates.

On HT20 and VHT20, the C5 [tracks two frequencies](../../../../docs/ALGORITHMS.md#amplitude-evidence-and-display) across three projections of the same packets. A pair needs at least a minute of quiet presence plus confirmation. The rate closest to the previous primary estimate appears first. If there was no previous estimate, the lower rate appears first. During movement you may still see a single rate if the rhythm stays consistent or the signal supports it. The waveform can remain visible even when both rates disappear. Wi-Fi Raw LLTF keeps its existing behavior.

Movement outside the room can affect the radio path, and the detector can hold a result after motion stops. The estimates cannot locate or count people, assign a rate to a person, or monitor health.

To reproduce the [5 GHz reference link](../../../../docs/FEATURES.md#stationary-presence-without-an-empty-room-reference), connect two ESP32-C5 boards to the same channel at 100 packets/s. Set the sender to **Wi-Fi Raw** with the receiver as its destination. Set the receiver to **External** and check for VHT20. Results varied widely at 2.4 GHz. Accuracy on Wi-Fi Raw LLTF and at other packet rates still needs validation.

For a private [local browser preview](../../../../docs/web/README.md#local-preview), use a development build with loopback origins enabled. Keep loopback origins disabled in shared firmware.

### Trial feedback

Test only with everyone’s knowledge and consent. Start with someone already seated and still for two minutes. For each detector, note the first verdict, any dropouts, and periods when the two disagree. Record when the last person leaves, then keep the room empty for at least ten minutes. Note the time to clear, any false detections, and periods of unknown status. Repeat with an empty start or a different layout if possible.

Share the build, room layout, approximate distances, traffic mode, capture profile, channel, packet rate, and elapsed times. Mention nearby motion or a running fan. Leave out personal details, network identifiers, and raw recordings.

## Optional MQTT and Home Assistant

MQTT is disabled until configured. It runs alongside Direct HTTP, and broker failures do not disable Direct sensing. Motion detection in the browser always uses Direct HTTP.

In Device settings, enter the scheme, host, and port separately:

- **Local broker** (Home Assistant or Mosquitto): `mqtt`, a host such as `homeassistant.local`, port `1883`.
- **TLS broker** with a public certificate: `mqtts`, the broker's TLS port (usually `8883`). Native checks the certificate and hostname.

Put only the hostname in the host field, without `mqtt://`, credentials, port, or path. MQTT over WebSocket and private certificate authorities are not supported.

When changing the scheme, host, or port, enter the credentials for the new broker. Native clears any credential you leave blank. For the same broker, blank fields keep their saved values. See [MQTT configuration](../../../../docs/API.md#mqtt-configuration) for the update rules.

A broker saved by an older firmware without a scheme stays disconnected and reports `configured: false`. Save it again in Device settings with the right scheme.

When MQTT reconnects, Native republishes its retained state. The local queue reserves space for command results so they can take priority without displacing retained state or Home Assistant discovery messages. Native retries with the latest values as space opens up, prioritizing `health` and `sensing` before discovery resumes.

Home Assistant discovery is enabled in published firmware and can be disabled with `CONFIG_ESPECTRE_HA_DISCOVERY_ENABLED`. It exposes:

| Entity | Behavior |
| --- | --- |
| Sensing | Switch sensing on or off. Motion Detected and Movement Score show `unknown` while sensing is stopped or waiting for valid readings. |
| Motion Detected | Filtered movement-state edges |
| Movement Score | Each detector evaluation |
| Threshold and hit counts | Retained state and writable control |
| Detection Profile | `lightweight` or `high_accuracy` |
| WiFi Band Mode | ESP32-C5 configuration select with `Auto`, `2.4 GHz`, and `5 GHz`. MQTT Discovery uses the retained `wifi` topic for confirmed state and attributes, and sends non-retained `set_wifi_band` requests to `commands/request`. |
| CSI Traffic Source | Runtime traffic control: `ping`, `dns`, `dns_tcp`, `wifi_raw`, or `external` |
| CSI Traffic Target MAC | On Wi-Fi Raw senders using the `auto` or `lltf` capture profile, enter a peer’s unicast MAC or `auto` for the associated AP. Home Assistant displays the confirmed MAC in uppercase. |
| CSI Packet Spacing | Runtime CSI sample spacing: `half_slot` or `distinct` |
| Recalibrate | Configuration button that starts recalibration |
| Calibration Active | Diagnostic binary sensor that reports whether the runtime is calibrating |
| Generator, network, CSI, and Wi-Fi diagnostics | Published on demand after Refresh Diagnostics |

After MQTT discovery, select the sensor in [ESPectre Manager](https://espectre.dev/guides/home-assistant/#ha-dashboard) and choose **Create dashboard**, then **Open dashboard**. For Home Assistant installations without the manager, follow the [manual setup](https://espectre.dev/guides/home-assistant/#ha-manual) with the [same YAML template](../../../../tools/home_assistant_addon/home-assistant-dashboard.yaml).

Standalone MQTT clients use the [MQTT topics](../../../../docs/API.md#mqtt-topics). Production diagnostics are available through both Direct and MQTT, including transport queues, drops, and failures; see [API diagnostics](../../../../docs/API.md#diagnostics).

### Verify a band change with Home Assistant

1. On a C5 connected to a dual-band SSID, check that MQTT Discovery lists **WiFi Band Mode**. Record the current configuration, station channel, and Wi-Fi Raw destination.
2. In Manager, select **Auto**, **2.4 GHz**, **5 GHz**, then **Auto**. After each change, wait for the station to reconnect. Check the confirmed selection, actual band, channel, uptime, calibration, and CSI rate. Confirm the destination is unchanged.
3. On a test network where only the current band is available, try the other band. When the sensor reconnects, verify that Manager shows the previous selection. To confirm the rollback, check for a new `band_change_id` and a `rolled_back` result in the [Direct or MQTT Wi-Fi state](../../../../docs/API.md#wifi). Reconnect the broker and verify the failed selection stays inactive.

To test recovery without a broker, send the same request over Direct on an isolated single-band network. Compare the timeout and the return of IPv4 connectivity with the [ESP32-C5 hardware results](../../../../docs/CSI.md#esp32-c5-band-selection-on-hardware).

## Detection and traffic

Set build-time defaults in menuconfig; see [shared sensing options](../../../../docs/SDK.md#shared-sensing-options). Direct, MQTT, and Home Assistant can change the settings at runtime, and the device remembers detector and traffic choices. See [tuning essentials](../../../../docs/TROUBLESHOOTING.md#tuning-essentials).

## OTA

### Published channels

Use Device settings, Direct HTTP, or MQTT to check for and install HTTPS OTA updates. [OTA actions](../../../../docs/API.md#ota-actions) defines the operations. During a catalog download, Native pauses sensing, stops its transports, and rejects new Wi-Fi credentials over Improv Serial.

- `release`, `preview`, and `develop` select the corresponding publication channel.
- Clients cannot override the manifest host, image URL, chip, or target version.
- The HTTPS service downloads only a strictly newer release, prerelease, or rolling `git describe` identity; stale manifests cannot trigger a downgrade.
- A successful update schedules a reboot into the new OTA slot.
- A failed update restores Direct HTTP, MQTT, and the last requested sensing state. If a Wi-Fi scan or reconfiguration overlaps the update, sensing waits for both operations to finish.
- USB reflashing with the full factory image remains the recovery path when OTA cannot complete.

OTA selects the application-only image for the device chip from the chosen channel's firmware manifest. Missing or ambiguous matches fail the check. The service is frontend code, outside the sensing SDK; see the [architecture overview](../../../../docs/ARCHITECTURE.md) for layer ownership.

[Device settings](https://espectre.dev/tools/device-settings/) checks for updates when you connect. For a test build on a published channel, follow the [web update steps](../../../../docs/SETUP.md#official-images-and-personal-builds). If the check fails, the device reports an OTA error and keeps running the installed firmware.

Official images accept only signed OTA updates. There is no automatic rollback yet: if a new image fails to start properly, reflash over USB. See [official images and personal builds](../../../../docs/SETUP.md#official-images-and-personal-builds) for USB versus OTA when switching between official and personal builds, and [firmware signing](../../../../docs/RELEASING.md#firmware-signing) for key custody.

### Local OTA uploads

Maintainers can use [`native ota`](../../../../docs/CLI.md#native-ota) to validate a signed application on a device before publishing it to an OTA channel. This requires a trusted local network. Direct HTTP is unencrypted, and the device verifies the firmware signature without authenticating the person sending it.

1. Find the device with `./espectre devices --frontend native`. Use the reported host and port to [read the OTA status](../../../../docs/API.md#ota).
2. If older official firmware omits `local_upload` or reports `false`, check the [published channels](#published-channels) for a newer build with upload support. On ESP32-C5, the `develop` catalog upgrade has been [verified on hardware](../../../../docs/RELEASING.md#release-validation). After reboot, confirm the device ID, installed version, and `local_upload: true`. If no newer compatible build is available, wait for publication or install the full official factory image over USB.
3. Choose the signed Native `-ota.bin` for the exact chip from a trusted release or [signed CI build](../../../../docs/RELEASING.md#ci-and-publication). The USB factory image is for serial installation only.
4. Stop raw CSI collection and run [`native ota`](../../../../docs/CLI.md#native-ota). Check the device ID and version before confirming. After reboot, verify that sensing has resumed with the expected settings.

Native requires a strictly newer application version. For two `git describe` builds based on the same tag, the candidate must have a larger commit distance. Different hashes at equal distance are unordered. A later build date alone does not qualify. Check that the chosen build also supports local upload if you will need it for the next update.

While receiving an image, Native pauses sensing and MQTT, keeps Direct running, and rejects new Wi-Fi credentials over Improv Serial. Other HTTP requests may have to wait. If the upload fails, Native sends an `ota` error event to connected Direct clients and restores the previous sensing state. You can then retry provisioning. The signed build reserves an 8 KiB HTTP server task stack instead of the ESP-IDF 6.1.1 default of 4 KiB. The writer allocates a 2 KiB buffer during the transfer.

The [local upload protocol](../../../../docs/API.md#local-ota-upload) schedules a reboot only after image verification. Keep USB recovery available for experimental builds. There is no automatic rollback if the new firmware fails to boot.

## Troubleshooting

Use the [troubleshooting guide](https://espectre.dev/guides/troubleshooting/) for browser connectivity and sensing problems, and the [troubleshooting reference](../../../../docs/TROUBLESHOOTING.md) for the device log and configuration options.

### The device does not join Wi-Fi

Reconnect over Improv Serial and provision the network again. If a BSSID pin is stale, configure the SSID without a pin. When remote configuration is unreachable, hold BOOT for the configured recovery interval and repeat Improv Serial provisioning.

### OTA failed or an older release is required

Reflash the full factory image over USB. This works without MQTT or saved browser settings. Install an older release only if its migration notes allow it, and erase flash if its saved settings are incompatible.

### MQTT clients do not receive data

Check that:

- the MQTT settings report `configured: true`;
- the ESP32 can resolve the broker hostname;
- the scheme and port match the broker;
- the credentials are valid;
- your client subscribes to the [documented topics](../../../../docs/API.md#mqtt-topics).

For `mqtts`, the broker certificate must be signed by a public authority and match the hostname. Motion detection keeps working over Direct in the meantime.

## Implementation map

The frontend uses public SDK headers. See [building against an SDK bundle](../../../../docs/CLI.md#building-against-an-sdk-bundle) for builds against an extracted SDK bundle and [frontend layer](../../../../docs/ARCHITECTURE.md#srccppfrontend) for source groups and ownership.

OTA comes from the shared frontend sources (`ESPECTRE_FRONTEND_OTA_SOURCES`), outside the SDK: `ota_service.h` defines the interface, `ota_service_https.h` downloads from the ESPectre release catalogs, and `ota_protocol.h` adds the OTA routes to the protocol.

Native and Matter pin `improv/improv` to `1.2.7` from the ESP Component Registry in their frontend manifests. The shared Improv Serial service uses this dependency, which the SDK excludes.

- [`app/`](app/): standalone ESP-IDF entry point, Wi-Fi lifecycle, Improv Serial, mDNS, Direct service, and recovery wiring
- [native_frontend.cpp](espectre/native_frontend.cpp): lifecycle, runtime events, and OTA coordination
- [native_command_bindings.cpp](espectre/native_command_bindings.cpp): persistence, provisioning, and command bindings
- [native_direct_frontend.cpp](espectre/native_direct_frontend.cpp): Direct lifecycle, diagnostics, discovery, and collection
- [native_mqtt_frontend.cpp](espectre/native_mqtt_frontend.cpp): MQTT transport adapter
- [home_assistant_mqtt_frontend.cpp](espectre/home_assistant_mqtt_frontend.cpp): Home Assistant discovery and entity mapping

Shared runtime and transport components are mapped in the [architecture overview](../../../../docs/ARCHITECTURE.md) and the [SDK guide](../../../../docs/SDK.md).
