# NM-CYD-C5 display and touch controls

The [NM-CYD-C5](https://github.com/RockBase-lab/NM-CYD-C5) pairs an ESP32-C5 with a 320×240 ST7789 display and XPT2046 resistive touch panel. The [standalone configuration](../espectre-cyd-c5.yaml) uses ESPHome's built-in ESPectre component. See the [usage guide](USAGE-NM-CYD-C5.md) for installation, Wi-Fi setup, and optional Direct HTTP.

## 1. ESPHome entities

The YAML declares each entity on its ESPHome platform. The display and touch controls use the IDs below. Each entity also has a name so Home Assistant can use it. The three touch zones remain internal to the device.

| Entity | ESPHome platform and key | YAML ID |
|---|---|---|
| Movement Score | `sensor` → `movement` | `espectre_movement_score` |
| Motion Detected | `binary_sensor` → `motion` | `espectre_motion_detected` |
| Threshold | `number` → `threshold` | `espectre_threshold` |
| Calibration Active | `binary_sensor` → `calibrating` | `espectre_calibration_active` |
| Recalibrate | `button` → `espectre` | `espectre_recalibrate` |
| Detection Profile | `select` → `detection_algorithm` | `espectre_detection_profile` |
| WiFi Signal | `sensor` → `wifi_signal` | `wifi_rssi` |

## 2. NM-CYD-C5 hardware notes (port mapping)

| Function | Pins | Notes |
|---|---|---|
| SPI bus (shared by display / touch / SD) | SCK=GPIO6, MISO=GPIO2, MOSI=GPIO7 | One `spi:` bus with three devices |
| LCD (ST7789, 240×320, ILI9341 variant possible) | CS=GPIO23, DC=GPIO24, RST = none (-1) | ESPHome `mipi_spi` platform |
| Backlight | GPIO25, active HIGH | `enable_pin` of `mipi_spi` |
| Touch XPT2046 | CS=GPIO1, IRQ not wired | ESPHome `touchscreen: xpt2046`, polled mode; calibration X:185–3700 / Y:250–3800 (from the factory demo) |
| SD card | CS=GPIO10 | Unused here (shares the SPI bus) |
| WS2812 RGB LED | GPIO27 | Optional: motion indicator |
| MCU | ESP32-C5-WROOM-1 (16 MB flash, 8 MB PSRAM), 240 MHz | ESPHome with the ESP-IDF framework |

## 3. Screen layout (320×240 landscape)

```
┌──────────────────────────────────────────────┐  y=0
│ 192.168.1.100   MOTION           lightweight │  header 0–26
├──────────────────────────────────────────────┤
│ 0.5┐                                         │
│    │      ╭─╮        ← Movement curve (cyan)  │
│    │     ╱   ╲╭─╮      over-threshold in red  │
│ thr├─ ─ ─ ─ ─ ─ ─ ─ ─  ← Threshold dash (yellow)│
│ 0.0└──────────────────────────               │
├──────────────────────────────────────────────┤  y=156
│  0.32 mv   0.25 thr                 -55dBm   │  values 156–186
├────────────┬──────────────────┬──────────────┤
│  THR -0.05 │    CALIBRATE     │   THR +0.05  │  touch buttons 190–236
└────────────┴──────────────────┴──────────────┘  y=240
```

- The **graph** stores each finite movement score, including repeated values. With `evaluation_interval: 250ms`, the 272-point buffer holds about 68 seconds of history. The vertical scale leaves 5% headroom above the largest of 0.5, twice the threshold, and the recorded peak. The dashed yellow line marks the threshold. Segments above it are red, and the rest are cyan.
- **Header** shows the IP address while connected ("NO WIFI" otherwise) and the current state (red MOTION, green IDLE, yellow BOOT, or blue CALIBRATING). The active profile (`lightweight` or `high_accuracy`) appears on the right when the selector has a value. Changes appear on the next one-second refresh.
- **Values row**: current Movement, Threshold (large font), WiFi RSSI.
- **Buttons row**: three touch zones (touchscreen binary_sensor), see §4.

## 4. Interaction

| Touch button | Action |
|---|---|
| `THR -0.05` | Lower `espectre_threshold` by 0.05, down to 0. |
| `THR +0.05` | Raise `espectre_threshold` by 0.05, up to 1. |
| `CALIBRATE` | Press `espectre_recalibrate`. The button shows `...WAIT...` while `espectre_calibration_active` is on. |

## 5. Display refresh and the shared SPI bus

The display uses `update_interval: never`. A one-second `interval` calls `component.update` on `cyd_display` from the main loop. Touch adjustments appear on the next redraw.

Keep display writes out of sensor callbacks. The movement callback only updates the history buffer. Drawing during touch polling can trigger an `spi_master: Cannot acquire bus when a polling transaction is in progress` assertion and restart the device.

## 6. Optional future extensions (require component changes)

1. **Calibration progress**: expose a collected/target packet count to draw a real progress bar (currently only "calibrating").
2. **Subcarrier visualization**: calibrated subcarrier indices could be drawn as a mini bar chart (diagnostics page).
3. **RGB LED** (GPIO27): red breathing light on MOTION, as a long-range indicator beyond the screen.
4. **Backlight power saving**: turn the backlight off after N minutes without motion, wake on touch.
