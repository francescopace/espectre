# ESPectre × NM-CYD-C5 user guide

ESPectre detects motion from Wi-Fi signals. The NM-CYD-C5 touchscreen shows a live motion graph and lets you adjust the threshold and recalibrate. Home Assistant is optional. The display keeps running without an ESPHome API client because the board configuration sets `api.reboot_timeout` to `0s`.

Use [espectre-cyd-c5.yaml](../espectre-cyd-c5.yaml) with **ESPHome 2026.11.0 or later**. This standalone file uses ESPHome's built-in ESPectre component. It targets the [NM-CYD-C5](DISPLAY-NM-CYD-C5.md) with a 2.8-inch ST7789 touchscreen. We recommend the external-antenna model (`nm-cyd-c5-ant`).

## 1. Feature overview

| Feature | Access |
|---|---|
| Motion detection (Lightweight or High Accuracy) | Runs on the board |
| Movement graph and threshold line | On-device display (320×240) |
| Threshold adjustment (±0.05, range 0–1) | Touchscreen or Home Assistant |
| Calibration | **CALIBRATE** on the touchscreen or **Recalibrate** in Home Assistant |
| Home Assistant integration | Native ESPHome API (auto-discovery) |
| ESPectre web tools and CLI over HTTP | [Optional Direct HTTP add-on](#5-optional-direct-http) |

## 2. Installation and Wi-Fi setup

Download [espectre-cyd-c5.yaml](../espectre-cyd-c5.yaml) and import it into ESPHome Device Builder. Connect the board by USB and select **Install**. The first build needs internet access for the ESPectre SDK from the ESP Component Registry, the Roboto font, and other dependencies. The default configuration needs no additional files from the ESPectre repository.

If you prefer the ESPHome command line, run these commands in the folder containing the YAML and select the board's USB port when prompted.

```bash
esphome config espectre-cyd-c5.yaml
esphome run espectre-cyd-c5.yaml --no-logs
```

From an ESPectre checkout, you can also validate and build this example with the repository CLI.

```bash
./espectre esphome config --chip c5 --config src/cpp/frontend/esphome/examples/espectre-cyd-c5.yaml
./espectre esphome build --chip c5 --config src/cpp/frontend/esphome/examples/espectre-cyd-c5.yaml
```

Keep using this YAML for updates. The standard C5 image lacks display support. After the first USB installation, you can update over Wi-Fi with ESPHome.

If the board has no saved Wi-Fi credentials, it opens a setup hotspot. Choose a trusted network.

1. On your phone or computer, connect to the **`ESPectre Fallback`** Wi-Fi network.
2. The setup page opens by itself (otherwise, go to `192.168.4.1`).
3. Choose your Wi-Fi network and enter its password.
4. The device restarts and connects.
5. **Its IP address appears at the top left of the screen.** Yellow `NO WIFI` means it is not connected.

You can also configure Wi-Fi over USB with Improv Serial using [ESPHome Web](https://web.esphome.io/) or `./espectre provision --frontend esphome --ssid MyNetwork`.

## 3. Adding to Home Assistant

1. Connect the device and Home Assistant to the same network.
2. In **Settings → Devices & services**, look for `espectre-` followed by the last six characters of the board's MAC address. Select **Configure**.
3. If it does not appear, select **Add integration → ESPHome** and enter the IP address shown on the screen and port `6053`.

The touchscreen and Home Assistant share these entities.

| Entity | Type | Description |
|---|---|---|
| Movement Score | sensor | Motion score (data source of the curve) |
| Motion Detected | binary_sensor | Motion state (usable as an automation trigger) |
| Detection Profile | select | Switches between Lightweight and High Accuracy |
| Threshold | number | Threshold, normalized range 0–1 (linked with the screen buttons) |
| Calibration Active | binary_sensor | ON while calibration is running |
| Recalibrate | button | Starts recalibration |
| WiFi Signal | sensor | Signal strength in dBm |
| WiFi BSSID | text_sensor | Identifies the connected access point |
| CSI Traffic Source | select | Chooses the traffic source and makes the device visible on the ESPectre Manager map |
| CSI Packet Spacing | select | Chooses how to handle closely spaced packets |
| Motion On Hits and Motion Off Hits | number | Set how many consecutive readings detect or clear motion |
| Sensing Enabled | switch | Pauses or resumes sensing |

If you are switching from the external component, check any automations that use diagnostics or advanced controls. ESPHome 2026.12.3 accepts 1–20 consecutive readings for **Motion On Hits** and **Motion Off Hits**.

For packet rates and occupancy in Manager, copy the [diagnostics block](../../README.md#entities-and-diagnostics) into the existing `sensor:` entry for `platform: espectre`, alongside `movement:`. The YAML already includes the traffic source, calibration state, and BSSID. With ESPHome 2026.12 or later, you can also add the Wi-Fi channel and the [Wi-Fi Raw destination control](../espectre-traffic-target-mac.yaml).

## 4. Screen layout and controls

```
┌──────────────────────────────────────────────┐
│ 192.168.1.100   MOTION/IDLE/CAL…  lightweight│ Header: IP / state / algorithm
├──────────────────────────────────────────────┤
│        ╭─╮        Movement curve (cyan)       │
│       ╱   ╲╭─╮    over-threshold segments red │
│  - - - - - - - -  Threshold dashed line (yellow)│
├──────────────────────────────────────────────┤
│  0.32 mv   0.25 thr                 -55dBm   │ Values row
├────────────┬──────────────────┬──────────────┤
│  THR −0.05 │    CALIBRATE     │   THR +0.05  │ Touch buttons
└────────────┴──────────────────┴──────────────┘
```

- The graph shows about 68 seconds of history at four readings per second. Segments above the dashed yellow threshold turn red.
- Tap **THR −0.05** or **THR +0.05** to adjust the threshold between 0 and 1. Recalibration, a profile change, or a restart resets it.
- Tap **CALIBRATE** to recalculate the threshold. Keep the room still until `CALIBRATING...` clears.
- The header shows `MOTION` in red, `IDLE` in green, `CALIBRATING...` in blue, or `BOOT` in yellow.

## 5. Optional Direct HTTP

Direct HTTP is off by default. The touchscreen, Wi-Fi setup, and Home Assistant work without it. To use the [ESPectre web tools](https://espectre.dev/tools/) or the CLI over HTTP, append both blocks below to the downloaded YAML. Keep the existing `espectre:` section.

```yaml
external_components:
  - source:
      type: git
      url: https://github.com/francescopace/espectre
      ref: "3.2.4"
      path: src/cpp/frontend/esphome/components
    components: [espectre_direct]

espectre_direct:
```

When upgrading an existing Direct configuration, update the Git reference and remove any `espectre_direct.sdk.version` pin. The `3.2.4` tag selects the matching add-on and SDK. SDK 3.2.3 cannot use the mDNS version required by ESPHome 2026.12.2 and later. Check [SDK selection](../../README.md#the-component-built-into-esphome) if you previously set a local SDK path or a framework override.

Validate and reinstall the configuration. This option downloads the add-on and its matching SDK from GitHub. ESPHome may report that a registry version was `replaced by None` when it selects the SDK directory from the checkout. See the [ESPHome guide](../../README.md#the-component-built-into-esphome) for SDK selection and supported controls.

On the same trusted network, open [Device settings](https://espectre.dev/tools/device-settings/) and enter the IP address on the screen. To disable Direct HTTP, remove both blocks and reinstall.

## 6. Everyday tips

- Avoid metal between the device and the router. See the [placement guide](https://espectre.dev/guides/placement/).
- **Restart the board** after moving it to a new location.
- **Recalibrate** after rearranging the room. Keep the room still during calibration.
- Raise the threshold if the sensor reports motion in an empty room. Lower it if the sensor misses movement.
- After a Wi-Fi outage, the device reconnects and resumes detection automatically.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| Screen shows `NO WIFI` | Connect to the `ESPectre Fallback` network and set up Wi-Fi again. A 2.4 GHz network is recommended |
| Home Assistant cannot find the device | Check that both are on the same network or VLAN, or add the device with the IP on the screen |
| Touch buttons do not respond or are offset | Touch screens vary: adjust the four values in `touchscreen.calibration` in the YAML |
