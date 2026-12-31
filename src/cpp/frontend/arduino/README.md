[![Arduino Library Manager](https://www.ardu-badge.com/badge/ESPectre.svg)](https://docs.arduino.cc/libraries/espectre/)

# ESPectre Arduino library

Turn an ESP32 into a Wi-Fi motion sensor from an Arduino sketch. When someone moves through a room, they change the way Wi-Fi signals travel through it. ESPectre reads those changes, known as channel state information (CSI), and reports motion to your sketch. No camera, no radar, and no extra hardware: just the board and the Wi-Fi network already in the room.

Your sketch keeps control of Wi-Fi and of everything else it does.

## Requirements

- Arduino-ESP32 core. CI compiles `MotionDetection` and `Diagnostics` on all six chips with 3.3.13 and 4.0.0. For ESP32-C5, choose a core built on ESP-IDF 5.5.3 or later so the CSI configuration includes `lltf_bit_mode`.
- ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, or ESP32-C6.
- A 2.4 GHz access point that the board stays connected to, or a 5 GHz one on ESP32-C5.

## Installation

### Arduino IDE and CLI

In the Arduino IDE, open **Sketch > Include Library > Manage Libraries**, search for **ESPectre**, and install it. With Arduino CLI, run:

```bash
arduino-cli lib install ESPectre
```

For the development version, a ZIP archive, or an ESP-IDF project, see [other ways to install](#other-ways-to-install).

### PlatformIO

For `framework = arduino`, add [`francescopace/ESPectre`](https://registry.platformio.org/libraries/francescopace/ESPectre) to `lib_deps` in `platformio.ini`. PlatformIO installs the library on the first build. New releases can take time to appear in the PlatformIO Registry after they reach the Arduino Library Manager.

For `framework = espidf`, follow the [SDK instructions for PlatformIO](https://espectre.dev/sdk/#docs-platformio-title).

This example targets an ESP32 Dev Module. [Espressif 32 9.0.0](https://github.com/platformio/platform-espressif32/releases/tag/v9.0.0) includes Arduino-ESP32 4.0.0. For other boards, set `board` to your board ID. See the [tested board IDs and firmware sizes](#platformio-builds).

```ini
[env:esp32dev]
platform = espressif32 @ ~9.0.0
board = esp32dev
framework = arduino
lib_deps = francescopace/ESPectre
monitor_speed = 115200
```

Save the [sketch below](#getting-started) as `src/main.cpp`. Copy [`arduino_secrets.h`](examples/MotionDetection/arduino_secrets.h) to `src/`, set your Wi-Fi credentials there, and keep that file out of version control.

From the project folder, use `pio run` to check the build. With the board connected, upload the sketch and open the serial monitor at 115200 baud.

```sh
pio run -t upload
pio device monitor
```

## Getting started

In the Arduino IDE, open **File > Examples > ESPectre > MotionDetection** and set your network in `arduino_secrets.h`. Upload the sketch and open the serial monitor at 115200 baud. On ESP32-S2, the USB port prints only while the monitor holds DTR on.

```cpp
#include <Arduino.h>
#include <WiFi.h>
#include <ESPectre.h>
#include "arduino_secrets.h"

ESPectre sensor;
bool reportPending = false;

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.begin(SECRET_SSID, SECRET_PASSWORD);
  sensor.onReady([](bool) { reportPending = true; });
  sensor.onMotion([](bool) { reportPending = true; });
  if (!sensor.begin()) Serial.println("Unable to start ESPectre");
}

void loop() {
  sensor.loop();
  if (reportPending) {
    reportPending = false;
    if (!sensor.ready()) Serial.println("Sensing unavailable");
    else Serial.println(sensor.motion() ? "Motion" : "Idle");
  }
  delay(10);
}
```

Call `begin()` after `WiFi.begin()`. The connection does not have to be up yet. Call `loop()` from every Arduino loop. Callbacks run on the sketch's task. Keep them short and send slow requests, such as HTTP notifications, from a separate task so CSI processing can keep up.

The default Lightweight detector calibrates after each connection. Keep the room quiet during calibration, then move. High Accuracy skips startup calibration. Both detectors need a valid window of recent CSI before `ready()` becomes true. See the [placement guide](https://espectre.dev/guides/placement/) for where to put the board.

During motion, losing readiness triggers `onMotion(false)` before `onReady(false)`. Treat that interval as unavailable. If motion continues, `onMotion(true)` can fire again when sensing recovers. Read both values after `sensor.loop()`. When counting arrivals or starting an idle timer, require both the previous state and the current state to be ready.

The full [MotionDetection sketch](examples/MotionDetection/MotionDetection.ino) also shows whether the board is waiting for Wi-Fi, calibrating, or waiting for CSI. Once ready, it prints the current movement score and threshold on each change. For the values that triggered a detector transition, read `sensor.movement()` and `sensor.threshold()` inside `onMotion()`. If you start another operation there, `onReady()` still receives the original readiness change.

## Diagnostics

If the board connects but keeps waiting for CSI, run `Diagnostics` with ESPectre 3.2.3 or later.

- **Arduino IDE** — Open **File > Examples > ESPectre > Diagnostics**. Set the network in this sketch's own `arduino_secrets.h`, upload it, and open Serial Monitor at 115200 baud.
- **PlatformIO** — In a copy of the project, replace the contents of `src/main.cpp` with [`Diagnostics.ino`](examples/Diagnostics/Diagnostics.ino). Add `#include <Arduino.h>` at the top and keep your configured `src/arduino_secrets.h`. Use the same [upload and monitor commands](#platformio).

The sketch reads `sensor.runtime().diagnostics_sample()` once per second and calls `diagnostics()` for cumulative counters. Allow a few reports for rates to settle.

| What you see | What to check |
|---|---|
| `ready=no` | Check Wi-Fi and calibration first. The sketch shows `state=n/a` until the detector has usable CSI. |
| `generator_pps` is positive but `callback_pps` stays at zero | The board is sending traffic. Check that the destination replies. See [Wi-Fi](#wi-fi) for alternatives. |
| `callback_pps` is high but `accepted_pps` is low | Check filtering, hardware errors, and whether the frames match the selected source. |
| `admitted_pps` is low or `occupancy` fluctuates | Check missing slots, excess packets, and late packets. Occupancy measures how much of the detector window has usable data. |
| `drop_pps` stays positive | Move slow work out of callbacks and the sensing loop. `drops_total` also includes past drops. |

Change one setting at a time in `setup()` before `sensor.begin()`. The sketch shows how to select the detector, traffic source, sample spacing, and motion hit counts. Compare several reports at the same board position. The example leaves settings in the sketch and makes no automatic changes.

## Display demos

Two examples show sensing on a board with a display: the connection, the calibration progress, the motion state, the movement score, and the threshold.

Only these examples need the **Adafruit ST7735 and ST7789 Library**, which also installs Adafruit GFX. Install it from the Library Manager, or with Arduino CLI:

```bash
arduino-cli lib install "Adafruit ST7735 and ST7789 Library"
```

Open the example from **File > Examples > ESPectre**, set your network in `arduino_secrets.h`, and upload it. Keep the room quiet while the display shows **Calibrating**, then move.

| Display | NeoPixel | Meaning |
|---------|----------|---------|
| **Connecting** | Blue | The board is joining your network |
| **Calibrating** | Blue | The sensor is calibrating. The default detector also shows its progress |
| **Waiting** | Blue | The board is connected, but results are not ready yet |
| **Idle** | Green | No motion, with the movement score and threshold |
| **Motion** | Red | Motion, with the movement score and threshold |
| **Error** | Blinking yellow | A fault. The serial monitor prints the full message |

### Adafruit Feather ESP32-S3 Reverse TFT

The **FeatherReverseTFT** example uses the display and NeoPixel of the [Adafruit Feather ESP32-S3 Reverse TFT](https://www.adafruit.com/product/5691). It was inspired by [John Edgar Park's demo](https://github.com/jedgarpark/espectre/tree/995601b30953441531b4e90217bca990013a6036/arduino_espectre) for the same board. Choose **Tools > Board > Adafruit Feather ESP32-S3 Reverse TFT**. The NeoPixel uses the Arduino-ESP32 core.

The Feather board definition generates a partition macro containing hyphens (`ARDUINO_PARTITION_tinyuf2-partitions-4MB-noota`). Both tested cores warn about whitespace after the macro name. The sketch compiled and linked on both cores. Hardware testing on the Feather is still pending. The Waveshare example below uses the same display code and has been tested on its board.

### Waveshare ESP32-S3-Touch-LCD-1.47

The **WaveshareTouchLCD147** example uses the display of the [Waveshare ESP32-S3-Touch-LCD-1.47](https://www.waveshare.com/wiki/ESP32-S3-Touch-LCD-1.47). The board has no status LED, and the example does not use the touch panel. Choose **Tools > Board > ESP32S3 Dev Module**, and set **USB CDC On Boot** to **Enabled** to read the serial output. The display pins are at the top of the sketch.

## API

| Member | Purpose |
|--------|---------|
| `config()` | Configuration for the next `begin()`, such as `threshold` or `csi_target_pps` |
| `begin()` / `end()` | Start or stop sensing. `begin()` returns false when setup fails |
| `loop()` | Advance sensing and deliver callbacks |
| `ready()`, `motion()` | Whether results can be trusted, and whether motion is detected |
| `movement()`, `threshold()` | Latest movement score and the threshold it is compared against |
| `onMotion()`, `onReady()`, `onFault()` | Callbacks for motion changes, readiness changes, and runtime faults |
| `runtime()` | The full SDK controller for thresholds, recalibration, and diagnostics |

The configuration starts from the SDK defaults. Settings changed at runtime are not saved, so the values in your sketch always apply after a reboot. Set `config().persist_runtime_overrides` to true to save them.

See the [SDK runtime contract](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#runtime-contract) for lifecycle and threading rules.

## Wi-Fi

ESPectre turns Wi-Fi power save off at every connection, because it reduces the CSI rate. Do not call `WiFi.setSleep(true)` while sensing.

ESPectre sends a small stream of ping packets to the gateway to keep CSI flowing. See [traffic destination](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#traffic-destination) to choose another target.

If a hotspot limits ping replies, check `sensor.runtime().diagnostics_sample()` after a few seconds. Low `csi_admitted_pps` and `csi_occupancy_ratio` indicate sparse detector input. A rising `csi_pending_frame_drop_pps` means the sketch is falling behind. The Arduino library does not count station TX or RX packets.

If the gateway rarely replies, try `sensor.config().traffic_generator_mode = espectre::TrafficGeneratorMode::WIFI_RAW;` before `begin()` with `AUTO` or `LLTF` capture. ESP32-C6 does not support this mode. On any board, `DNS` is an option if a local resolver answers at the configured destination.

On a mesh network, pass the BSSID and channel of the nearest access point to `WiFi.begin()`. A board joined to a distant node gets weak CSI, and detection becomes unreliable.

Arduino-ESP32 retries the first connection once, and later does not reconnect after some failures, such as a refused authentication. Reconnect from your sketch when `WiFi.status()` stays disconnected. ESPectre reconnects the board on its own only after it restarts the connection to apply its radio settings.

## Logging

ESPectre logs follow the **Core Debug Level** setting, like the core's own messages. They are off by default. To send them elsewhere, register a [log sink](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#logging) before `begin()`.

On ESP32-S2 with **USB CDC On Boot** enabled, these logs go to the UART0 pins, not to the USB port.

## Limitations

These apply to the Arduino library, not to the ESP-IDF component.

- The library includes sensing only. MQTT, Direct HTTP, and provisioning are not included.
- The `traffic.tx_packets_total` and `traffic.rx_packets_total` diagnostics stay at zero.
- On ESP32, the fixed transmit rate does not apply, because Arduino builds ESP-IDF with A-MPDU enabled.

### Optional presence and breathing on ESP32-C5

The Arduino library leaves the experimental presence and breathing detector out of the runtime by default. Both motion profiles remain available. To use the detector, build the entire library and sketch with `ESPECTRE_RUNTIME_PRESENCE=1` and set `sensor.config().experimental_presence = true;` before `sensor.begin()`. A `#define` in the sketch alone does not affect the library sources.

With Arduino CLI, add `--build-property "compiler.cpp.extra_flags=-DESPECTRE_RUNTIME_PRESENCE=1"` to `arduino-cli compile`. With PlatformIO, add `-DESPECTRE_RUNTIME_PRESENCE=1` to `build_flags`. Check the app size after enabling the detector and check `sensor.runtime().snapshot().presence_enabled` after startup.

## Example builds and flash usage

### Arduino CLI builds

All 28 builds of the 3.2.3 development library compiled and linked on 2026-12-16 with Arduino CLI 1.6.0. We tested Arduino-ESP32 3.3.13 and 4.0.0. On each core, `MotionDetection` and `Diagnostics` built without warnings for all six chips. We built the two display sketches for their respective ESP32-S3 boards. These checks did not run the sketches on hardware.

| Sketch | App partition | Space used | Least space left |
|--------|--------------:|-----------:|-----------------:|
| `MotionDetection` | 1,310,720 bytes | 72.21–94.25% | 75,349 bytes |
| `Diagnostics` | 1,310,720 bytes | 72.37–94.45% | 72,739 bytes |
| `FeatherReverseTFT` | 2,883,584 bytes | 37.97–40.33% | 1,720,702 bytes |
| `WaveshareTouchLCD147` | 1,310,720 bytes | 78.54–83.62% | 214,676 bytes |

Both general-purpose sketches used the least space on ESP32-S2 with core 3.3.13 and the most on ESP32-C5 with core 4.0.0. Check the space left after adding libraries. If your sketch no longer fits, choose a larger app partition under **Tools > Partition Scheme**.

### PlatformIO builds

On 2026-12-20, we installed ESPectre 3.2.3 from the [PlatformIO Registry](https://registry.platformio.org/libraries/francescopace/ESPectre) with `lib_deps = francescopace/ESPectre`. `MotionDetection` and `Diagnostics` compiled and linked for all six chips with `framework = arduino`, PlatformIO Core 6.2.0, Espressif 32 9.0.0, and Arduino-ESP32 4.0.0. We did not run the examples on hardware. CI uses Arduino CLI.

The table gives the default app partition size and the size of each `firmware.bin` in bytes. Both examples fit on every board. `Diagnostics` on ESP32-C5 left the least space, with 71,648 bytes free.

| Chip | PlatformIO board ID | App partition | `MotionDetection` | `Diagnostics` |
|------|---------------------|--------------:|------------------:|--------------:|
| ESP32 | `esp32dev` | 1,310,720 | 1,078,480 | 1,080,480 |
| ESP32-S2 | `esp32-s2-saola-1` | 1,310,720 | 1,016,448 | 1,018,576 |
| ESP32-S3 | `esp32-s3-devkitc-1` | 3,342,336 | 1,043,552 | 1,045,600 |
| ESP32-C3 | `esp32-c3-devkitm-1` | 1,310,720 | 1,161,216 | 1,163,840 |
| ESP32-C5 | `esp32-c5-devkitc-1` | 1,310,720 | 1,236,464 | 1,239,072 |
| ESP32-C6 | `esp32-c6-devkitm-1` | 1,310,720 | 1,200,000 | 1,202,608 |

## Other ways to install

### Development version

The `develop` branch of [espectre-arduino](https://github.com/francescopace/espectre-arduino) follows each development build. Install it with Arduino CLI:

```bash
arduino-cli config set library.enable_unsafe_install true
```

```bash
arduino-cli lib install --git-url https://github.com/francescopace/espectre-arduino.git#develop
```

### ZIP archive

Each stable release tags [espectre-arduino](https://github.com/francescopace/espectre-arduino), where GitHub offers the library as a ZIP archive. CI also builds `espectre-arduino-<version>.zip` as the `arduino-library` workflow artifact. In the Arduino IDE, choose **Sketch > Include Library > Add .ZIP Library**. With Arduino CLI, run:

```bash
arduino-cli config set library.enable_unsafe_install true
```

```bash
arduino-cli lib install --zip-path espectre-arduino-<version>.zip
```

### ESP-IDF with Arduino as a component

ESP-IDF projects that use Arduino as a component do not need this library. Add the SDK from the ESP Component Registry, include `espectre_sdk.h`, and use `espectre::ESPectre`:

```bash
idf.py add-dependency "francescopace/espectre"
```

The component includes the same class and the full SDK, with menuconfig, optional services, and traffic diagnostics. Register a [log sink](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#logging) to see ESPectre logs. See the [Arduino-style sensor guide](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#arduino-style-sensor) for details.

## Licensing

ESPectre is available under GPLv3 and a separate commercial license. See `LICENSING.md`.
