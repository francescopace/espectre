# Setup guide

Install ESPectre, connect it to your network, and check that it detects movement. This guide uses the published firmware and the browser installer. For local builds, see [local build prerequisites](CLI.md#local-build-prerequisites). To embed ESPectre in your own firmware, see the [SDK guide](SDK.md).

## Choose your frontend

| Frontend | Use it for | Guide |
|----------|------------|-------|
| ESPHome | Home Assistant entities and YAML configuration | [ESPHome guide](../src/cpp/frontend/esphome/README.md) |
| Native | A standalone sensor with browser tools and optional MQTT or Home Assistant MQTT Discovery | [Native guide](../src/cpp/frontend/native/README.md) |
| Matter | A Matter occupancy sensor; detector settings are available through Direct HTTP | [Matter guide](../src/cpp/frontend/matter/README.md) |

For sensing research in MicroPython, see the [Micro-ESPectre guide](../src/python/micro_espectre/README.md).

## Check the hardware

You need a supported ESP32 board, a USB cable, and a Wi-Fi network.

| Frontend | Supported chips |
|----------|-----------------|
| ESPHome | ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, ESP32-C6 |
| Native | ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, ESP32-C6 |
| Matter | ESP32, ESP32-S3, ESP32-C3, ESP32-C5, ESP32-C6 |

All chips work on 2.4 GHz. ESP32-C5 also supports 5 GHz, but detection quality on 5 GHz has not been measured yet, so start with 2.4 GHz.

By default, the device pings the Wi-Fi gateway and uses the replies for sensing. Your network must allow this traffic and let the browser reach the device. If it does not, see [LAN traffic blocked](TROUBLESHOOTING.md#lan-traffic-blocked).

## Web flash (no coding required)

Before updating an existing ESPHome device, check the [Home Assistant version requirement](../src/cpp/frontend/esphome/README.md#home-assistant-integration). Keeping the board’s settings during installation does not protect helpers stored in Home Assistant.

Use desktop Chrome or Edge. Firefox, Safari, and mobile browsers cannot flash over USB; use the [local workflow](CLI.md#local-build-prerequisites) instead.

Choose `Release` for official firmware, `Preview` for builds from `main` ([`snapshot`](https://github.com/francescopace/espectre/releases/tag/snapshot)), or `Develop` for builds from `develop` ([`snapshot-dev`](https://github.com/francescopace/espectre/releases/tag/snapshot-dev)).

For live [presence detection](https://espectre.dev/guides/detection/#detection-presence), use an ESP32-C5 with Native firmware from the `Develop` channel. The build must advertise the `presence` event over Direct. If the current build lacks support, try **Demo** in [Motion & presence](https://espectre.dev/tools/monitor/).

1. Connect the board over USB.
2. Open [espectre.dev/tools/flash](https://espectre.dev/tools/flash/), select **Connect USB device**, and choose the board.
3. Wait for the installer to detect the chip and firmware, then choose what to install.
4. Check whether the installation keeps device data or erases the whole flash, then confirm.
5. Keep the page open until the board restarts, then complete the setup step shown.

For an update that keeps settings, the installer checks the board’s partition table before writing. It stops if it cannot read the table or if the table differs from the one in the new firmware. For example, ESPectre 2.8.0 and 3.2.3 use different layouts for ESPHome. Record your settings before choosing **Erase device data**. A full erase requires you to set up the device again.

If the board does not enter download mode, hold `BOOT`, press and release `RESET`, release `BOOT`, and try again. If the new firmware does not start after the installation, press `RESET` once. Some boards label these buttons differently; check the board documentation.

## Connect and configure

For Native and ESPHome, complete the Wi-Fi setup in the installer. After you submit the credentials, the installer waits up to two minutes for the board to confirm the connection or report an error.

For Matter, commission the device with your Matter controller using the QR code or manual code shown. The frontend guide covers provisioning recovery and Home Assistant or Matter integration.

Once the device is on your network:

1. Open [Device settings](https://espectre.dev/tools/device-settings/) on a computer on the same network.
2. Use the installer's device link, enter the device IP, or select **Auto-discovery**. Allow local-network access if the browser asks.
3. Set a device name and check the Wi-Fi connection. On Native, you can also set up MQTT here with your own broker and credentials.
4. Keep the default detector and traffic settings for the first test.

If the browser cannot reach the device, see [Device not reachable](TROUBLESHOOTING.md#device-not-reachable). For every shared setting, see [shared sensing options](SDK.md#shared-sensing-options).

### Optional: external traffic generator

On 64-bit Home Assistant OS, the **ESPectre Manager** add-on can send sensing traffic instead of each device's internal generator. Its map configures sensing paths, selects external traffic recipients, and shows live CSI diagnostics for ESPHome and Native MQTT devices. For Matter, open [Motion & presence](https://espectre.dev/tools/monitor/), expand **Advanced sensing settings**, and set **Wi-Fi traffic source** to **External**.

Match the add-on's `rate_pps` to the device's `csi_target_pps`, then check the CSI rate and sensing readiness in Motion & presence. See the [add-on documentation](../tools/home_assistant_addon/DOCS.md) for installation and options, and [external sources](CSI.md#external-sources) for how external traffic works.

On Home Assistant Container, or without Home Assistant, run the [Docker image](../tools/traffic_generator_docker/README.md) instead. Its web UI finds devices on the network and switches them to external traffic.

## Sensor placement

Keep the device out of metal enclosures and away from heavy obstacles. With the usual AP–sensor link, about 3–8 m from the access point is a good start, but walls, antennas, and furniture often matter more than distance.

If that link misses the area you want to monitor, two ESPectre devices let you choose both ends of a direct sensing link without moving the AP. Set one to `external` and the other to `wifi_raw`, with `traffic_generator_target_mac` set to the external device's Wi-Fi station MAC. Both still need Wi-Fi connectivity on the same channel. Follow [placement with two ESPectre devices](https://espectre.dev/guides/placement/#placement-pair) for the browser steps, and [two-device sensing](CSI.md#two-device-sensing) for firmware requirements. This setup lets you test different geometries; it does not guarantee an isolated detection zone.

Open [Motion & presence](https://espectre.dev/tools/monitor/) at the chosen spot and check that CSI packets arrive steadily and occupancy stays high. With a pair, check each device separately. The [placement guide](https://espectre.dev/guides/placement/) covers room layouts, RSSI ranges, and a repeatable test for missed movement and detections outside the intended area.

## Check the first detection

The default Lightweight profile calibrates at startup. If you moved the device after the first boot, restart it in its final position. Keep the room quiet until Motion & presence shows that calibration is complete and the detector is ready.

High Accuracy skips calibration but still needs a few seconds of valid CSI before it is ready. See [detection profile](TROUBLESHOOTING.md#detection-profile) to choose between the two.

Then:

1. Walk through the area and check that the movement score rises and the state changes to motion.
2. Stand still and check that it returns to idle.
3. Repeat from every spot you want to cover.

If CSI is missing, calibration stalls, or detection is unreliable, see the [troubleshooting guide](https://espectre.dev/guides/troubleshooting/).

## Official images and personal builds

Official Native and ESPHome images accept only signed OTA updates. This affects how you switch between official and personal builds:

- **Official to personal build:** install the personal build over USB. OTA rejects unsigned images.
- **Personal build to official:** install the full official image over USB. This restores signed OTA updates.
- **ESPHome Device Builder:** after adopting an official image, install the first Builder image over USB. Later Builder updates can use the network.
- **Matter:** has no OTA. Always update over USB. Matter firmware does not verify image signatures. Field updates are part of [building a certified product](../src/cpp/frontend/matter/README.md#building-a-certified-product).

To update an official Native device over Wi-Fi, connect in [Device settings](https://espectre.dev/tools/device-settings/) and open **Update firmware**. Choose a published channel under **Update type**. Check **Target version** and confirm the action shown. After the restart, reconnect and check the installed version.

A signed CI build only appears in Device settings once it reaches a published channel. If the requested presence build is unavailable, try **Demo** in [Motion & presence](https://espectre.dev/tools/monitor/).

For the same release, you can switch between Develop and Preview in either direction. For example, moving from `3.3.0-preview.1193+gf012345` to `3.3.0-dev.1192+gabcdef0` only requires confirming **Switch channel**. You can also confirm **Reinstall** to install the same version again.

Returning to 3.2.4 from a 3.3.0 test build, moving to an earlier run of the same channel, or moving from stable to a prerelease of the same version is a downgrade. Older firmware may lack security fixes or fail to read newer settings. Save your settings first. Type `DOWNGRADE` in Device settings and choose **Downgrade**, or follow the [CLI instructions](CLI.md#native-ota). If the installed firmware lacks these options, use [Web Flash over USB](#web-flash-no-coding-required). Web Flash asks for confirmation when it recognizes a downgrade.

The installer checks each published download before it writes flash. OTA details are in each frontend guide. Signing keys, rotation, and recovery are in [firmware signing](RELEASING.md#firmware-signing).
