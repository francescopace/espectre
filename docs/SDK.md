# ESPectre SDK <img src="https://espectre.dev/assets/images/brand/espectre-logo.svg" alt="ESPectre logo" width="40" align="absmiddle" />

[Home](https://espectre.dev/) · [Tools](https://espectre.dev/tools/) · [Guides](https://espectre.dev/guides/) · [SDK](https://espectre.dev/sdk/) · [Roadmap](https://espectre.dev/roadmap/) · [Media](https://espectre.dev/media/) · [GitHub](https://github.com/francescopace/espectre) · [Contacts](https://espectre.dev/contact/) · [Commercial License](https://espectre.dev/licensing/)

ESPectre adds Wi-Fi motion detection to ESP-IDF firmware. It reads Channel State Information (CSI) from the chip's own radio, so no extra hardware is needed. The SDK captures CSI, calibrates, and reports motion through a C++ API. Your firmware keeps control of Wi-Fi, tasks, and what to do with the result. MQTT, Direct HTTP, discovery, and provisioning are optional.

## Requirements

| Requirement | Supported configuration |
|-------------|-------------------------|
| ESP-IDF | `>=5.5.3`. Native and Matter use 6.1.1 |
| C++ | C++17 or later; CI builds use C++17, C++20, and C++23 |
| Target | ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, or ESP32-C6 |
| License | `GPL-3.0-only`, or a separate commercial license; see [Licensing](#licensing) |

ESP-IDF 5.5.0–5.5.2 are not supported because their ESP32-C5 CSI configuration lacks the `lltf_bit_mode` field. The minimum applies to every target.

For **ESP32-C5**, we recommend ESP-IDF 5.5.5 or later. On C5 revision 1.0 with USB Serial/JTAG as the primary console, 5.5.3 and 5.5.4 can [hang during a reset](https://github.com/espressif/esp-idf/issues/19080). Both versions remain supported.

### ESP-IDF compatibility validation

This table tracks the packaged `wifi_motion_detection` example with all optional services enabled. A pass means the example compiled and linked. The six-chip checks used the previous app partition. The December checks used 3.2.3 development builds, and the October checks used an older SDK revision. See the [example build results](#example-build-results) for ESP32-C5 and ESP32-C6 measurements with the 2 MiB partition.

| ESP-IDF image | Last checked | ESP32 | ESP32-S2 | ESP32-S3 | ESP32-C3 | ESP32-C5 | ESP32-C6 |
|---------------|--------------|-------|----------|----------|----------|----------|----------|
| `v5.5.3` | 2026-12-16 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v5.5.4` | 2026-10-21 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v5.5.5` | 2026-10-21 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v5.5.6` | 2026-10-21 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v6.0.3` | 2026-10-21 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v6.1` | 2026-10-21 | Pass | Pass | Pass | Pass | Pass | Pass |
| `v6.1.1` | 2026-12-16 | Pass | Pass | Pass | Pass | Pass | Pass |

On each push, [CI](../.github/workflows/sdk-component.yml) builds both examples with all optional services on ESP32-C5 and ESP32-C6 using ESP-IDF 6.1.1. It also checks the motion example with all services on ESP32-C3 with 6.1.1, ESP32-C5 with 5.5.3, and ESP32-C6 with 6.1. The minimal diagnostics builds cover ESP32-S3 and ESP32-C6. See the [release checks](RELEASING.md#esp-idf-compatibility-checks) for the full matrix.

On ESP32-C5 hardware, Native verified [direct VHT20 traffic on 5 GHz](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5-raw-vht20-driver-compatibility) with ESP-IDF 5.5.3 through 5.5.6 and 6.1.1. Broader hardware validation of ESP-IDF 6.x is pending.

## Installation

The SDK is published on the ESP Component Registry as `francescopace/espectre`. Component Manager downloads the sources and builds them with your application.

| Registry | Contents |
|----------|----------|
| [Production](https://components.espressif.com/components/francescopace/espectre) | Tagged releases and release candidates |
| [Staging](https://components-staging.espressif.com/components/francescopace/espectre) | Snapshots of `main` (versions ending in `.main`) and `develop` (ending in `.develop`) |

Release candidates and snapshots are for evaluation, and their API can still change. Old snapshots are removed from staging over time.

### Add to an existing project

From your project directory, add the latest stable release:

```sh
idf.py add-dependency "francescopace/espectre"
```

To pin a version, or to use staging, copy the version from the registry page and set the registry URL. The copy of this guide inside a registry package already has both values filled in.

```sh
ESPECTRE_VERSION="VERSION_FROM_REGISTRY"
ESPECTRE_REGISTRY_URL="https://components.espressif.com"
idf.py add-dependency --registry-url "$ESPECTRE_REGISTRY_URL" "francescopace/espectre=$ESPECTRE_VERSION"
```

The dependency is saved in `main/idf_component.yml` and the resolved version in `dependencies.lock`. Run `idf.py update-dependencies` to move to a newer compatible version.

### Try the examples

Choose one standalone project from the registry. Keep the version and registry URL from the previous step.

- [`wifi_motion_detection`](../src/cpp/examples/wifi_motion_detection/README.md) connects to Wi-Fi and logs motion and readiness changes.
- [`wifi_diagnostics`](../src/cpp/examples/wifi_diagnostics/README.md), available from 3.2.3, reports link quality, calibration, CSI rates, window occupancy, and queue drops every second. Start here if the station connects but sensing stays unavailable.

```sh
ESPECTRE_EXAMPLE=wifi_motion_detection  # or wifi_diagnostics
idf.py create-project-from-example --registry-url "$ESPECTRE_REGISTRY_URL" "francescopace/espectre=$ESPECTRE_VERSION:$ESPECTRE_EXAMPLE"
cd "$ESPECTRE_EXAMPLE"
idf.py set-target esp32c3
idf.py menuconfig
idf.py build
idf.py -p YOUR_PORT flash monitor
```

Set your SSID and password under **ESPectre example** in menuconfig. Both projects use the public SDK directly. In the diagnostics example, compare the one-second rates from `runtime.diagnostics_sample()` with the cumulative counters from `runtime.diagnostics()`. A nonzero drop count can come from an earlier interruption. Check the current drop rate before changing your loop.

### PlatformIO

Check `framework` in `platformio.ini`. For `framework = arduino`, install the [Arduino library with PlatformIO](../src/cpp/frontend/arduino/README.md#platformio) through `lib_deps`.

For `framework = espidf`, use the ESP Component Registry. In an existing project, add the SDK to the `dependencies` section of `src/idf_component.yml`, or `main/idf_component.yml` if you use `src_dir = main`. This example pins SDK 3.2.3.

```yaml
dependencies:
  francescopace/espectre: "3.2.3"
```

Set `CONFIG_ESP_WIFI_CSI_ENABLED=y` in `sdkconfig.defaults` before the first build. For an existing configuration, enable CSI with `pio run -t menuconfig`.

To start a new project, download the motion detection example using Espressif's `compote` tool. Run these commands in a Python virtual environment with PlatformIO Core installed.

```sh
python -m pip install idf-component-manager==3.1.2
compote project create-from-example "francescopace/espectre=3.2.3:wifi_motion_detection"
cd wifi_motion_detection
```

The example already includes the dependency, CSI settings, and a partition table. For an ESP32-C3-DevKitM-1, save this `platformio.ini` beside the top-level `CMakeLists.txt`.

```ini
[platformio]
src_dir = main

[env:esp32c3]
platform = espressif32 @ 9.0.0
board = esp32-c3-devkitm-1
framework = espidf
board_build.partitions = partitions.csv
monitor_speed = 115200
```

Run `pio run -e esp32c3 -t menuconfig` and set your Wi-Fi credentials under **ESPectre example**. For a build check, a placeholder SSID keeps the sensing code in the linked application. Keep the generated `sdkconfig.esp32c3` private. Build with `pio run -e esp32c3` and check the resolved SDK version in `dependencies.lock`.

On 2026-12-19, both examples compiled and linked with PlatformIO Core 6.2.0, Espressif 32 9.0.0, ESP-IDF 6.1.1, and SDK 3.2.3. The `wifi_motion_detection` build for ESP32-C3 kept the original `main/` directory. The `wifi_diagnostics` build for ESP32-C6 used PlatformIO's default `src/` directory. Both builds included the sensing runtime. Neither was tested on hardware.

### Example build results

Both ESP-IDF examples now use `partitions.csv` for a single **2 MiB factory app** on 4 MiB of flash, with no OTA slots. Adding the SDK as a component leaves your project's partition table unchanged. CI requires at least 256 KiB free in each ESP-IDF example it builds.

All 52 builds of the 3.2.3 development packages compiled and linked on 2026-12-16. The ESP-IDF builds used the previous 1,536,000-byte app partition. These checks did not run the examples on hardware.

- **ESP-IDF 6.1.1** passed all 24 builds. Both `wifi_motion_detection` and `wifi_diagnostics` built on all six chips. The `minimal` profile builds only the components the example needs. The `all` profile also links every optional service group, including mDNS 1.15.1 and MQTT 1.2.0.
- **Arduino-ESP32 3.3.13 and 4.0.0** passed all 28 builds. On each core, `MotionDetection` and `Diagnostics` built on all six chips, and `FeatherReverseTFT` and `WaveshareTouchLCD147` built for their respective ESP32-S3 boards. See [Arduino flash usage](../src/cpp/frontend/arduino/README.md#example-builds-and-flash-usage).

The table shows bytes free in the 2 MiB app partition with ESP-IDF 6.1.1. **Bold values** come from [CI builds with the new partition](https://github.com/francescopace/espectre/actions/runs/49903342975/attempts/2) on 2026-12-16. The remaining values are estimates calculated by subtracting the earlier image sizes from 2,097,152 bytes.

| Chip | Motion, `minimal` | Motion, `all` | Diagnostics, `minimal` | Diagnostics, `all` |
|------|------------------:|--------------:|-----------------------:|-------------------:|
| ESP32 | 1,239,920 | 768,736 | 1,238,144 | 767,072 |
| ESP32-S2 | 1,270,080 | 794,816 | 1,268,320 | 793,136 |
| ESP32-S3 | 1,245,632 | 770,896 | 1,243,872 | 769,216 |
| ESP32-C3 | 1,186,192 | 676,272 | 1,184,224 | 674,384 |
| ESP32-C5 | **1,090,464** | **573,856** | 1,088,720 | **571,968** |
| ESP32-C6 | 1,099,280 | **580,576** | 1,097,296 | **578,688** |

Both examples cleared the 256 KiB minimum on ESP32-C5 and ESP32-C6 with all services enabled. Run `idf.py partition-table` to check your layout and `idf.py build` to see how much space your app leaves free.

## Add sensing to your firmware

1. Add the [recommended project configuration](#recommended-project-configuration) to `sdkconfig.defaults`. Only `CONFIG_ESP_WIFI_CSI_ENABLED=y` is required.
2. Register a [log sink](#logging) if you want SDK messages. The SDK has no default logger.
3. Initialize NVS, ESP-NETIF, and the default event loop, and create the station interface. Set up the runtime before you start the station, so it can apply its radio settings.
4. Build a `RuntimeConfig`, call `setup()`, and keep calling `loop()` from the same task.
5. Mark the sensor unavailable when `ready_to_publish` becomes false. Publish the current motion state when it becomes true again. The state may stay the same across a gap, so waiting for the next motion change can leave the sensor unavailable.

```cpp
#include "espectre_sdk.h"

class MotionSensor : public espectre::IRuntimeListener {
 public:
  bool setup() {
    auto config = espectre::make_runtime_sensing_config_from_kconfig();
    config.device_id = espectre::derive_runtime_device_id();  // Needed for the protocol and CSI streaming.
    return runtime_.set_config(config) && runtime_.setup(this);
  }

  void loop() {
    runtime_.loop();
    publish_if_changed();
  }

  void shutdown() {
    runtime_.shutdown();
    publish_if_changed();
  }

  void on_sensing_readiness_changed(const espectre::RuntimeSnapshot &) override {
    state_changed_ = true;
  }

  void on_motion_state_changed(const espectre::RuntimeSnapshot &) override {
    state_changed_ = true;
  }

 private:
  void publish_if_changed() {
    // Both callbacks can fire in one loop. Publish the final state once.
    if (!state_changed_) return;
    state_changed_ = false;
    const auto &snapshot = runtime_.snapshot();
    if (snapshot.ready_to_publish) {
      publish_motion(snapshot.motion_state == espectre::MotionState::MOTION);
    } else {
      mark_unavailable();
    }
  }

  void publish_motion(bool motion);  // Hand blocking work to another task.
  void mark_unavailable();
  espectre::RuntimeFrontendController runtime_;
  bool state_changed_{false};
};
```

`RuntimeFrontendController` runs the sensing and calls you back through `IRuntimeListener`. Keep the listener alive until `shutdown()` returns. Call `runtime_.snapshot()` whenever you need the current state. In SDK names, "frontend" means your integration code.

### Wi-Fi

If your firmware already manages Wi-Fi, keep it, and check `traffic_allows_radio_work()` before reconfiguring the station and `wifi_scan_allowed()` before scanning. While such work waits, call `hold_pending_traffic_restart(true)`, and call it with `false` once the work has reached the driver. Set `wifi_scan_results_managed_externally` if your code consumes every scan result itself.

If you have no Wi-Fi code yet, use `StandaloneWifiService` from `espectre_services_sdk.h`, as both registry examples do. It needs no optional group.

- Initialize NVS first. The service creates the netif and event loop and starts the driver.
- Call `setup()` on the service, then on the runtime, then `start()` on the service. Call both `loop()` methods from one task.
- Connect `set_radio_work_ready_callback()` to `traffic_allows_radio_work()`, and before each runtime `loop()` call `hold_pending_traffic_restart(wifi.has_deferred_radio_work())`.
- Set `StandaloneWifiConfig::band_policy` from `RuntimeConfig::wifi_band_policy`: the service defaults to 2.4 GHz.
- The `ssid`, `password`, and `bssid` strings must stay valid until shutdown.
- After `max_retry` quick reconnects (default 8), it waits 30 seconds and tries again, until it connects or shuts down.
- Call `shutdown()` on the controller first. A send may still be in progress. Keep calling the controller's `loop()` until `traffic_allows_radio_work()` returns `true`, then shut down the Wi-Fi service.

#### Runtime band selection on ESP32-C5

With provisioning enabled, pass `SET_WIFI_BAND:band=auto`, `SET_WIFI_BAND:band=2g`, or `SET_WIFI_BAND:band=5g` to `WifiProvisioningService::handle_command()` from the owner task. Wire the reconfiguration callbacks to pause and resume sensing and the traffic generator, as in the [Native application](../src/cpp/frontend/native/app/main/app_main.cpp). Keep pumping both services. The station restarts its radio without rebooting the chip.

An accepted change runs in RAM. `config().band_policy` stays at the last confirmed policy until the station obtains IPv4 on a matching channel. Track `band_change_id()` and `band_change_result()` to observe the outcome. A failed trial restores the previous policy once after `BAND_ROLLBACK_SECONDS` (60 seconds), even if the broker is offline. The startup policy remains intact when other Wi-Fi settings are saved. See [the band operation](API.md#temporary-wi-fi-band-selection) for validation and recovery.

### Recommended project configuration

The Native, Matter, and ESPHome firmware use these options:

| Option | Value | Why |
| --- | --- | --- |
| `CONFIG_ESP_WIFI_CSI_ENABLED` | `y` | Required. Enables CSI in the Wi-Fi driver. |
| `CONFIG_ESP_WIFI_AMPDU_RX_ENABLED` | `n` | The radio reports one CSI sample per transmission, so unaggregated frames give more samples. |
| `CONFIG_ESP_WIFI_AMPDU_TX_ENABLED` | `n` | Needed for a fixed [transmit rate](CSI.md#transmit-rate). With it on, the runtime uses automatic rates. |
| `CONFIG_PM_ENABLE` | `n` | Keeps frequency scaling and light sleep off. This is the ESP-IDF default. |
| `CONFIG_ESP_WIFI_STA_DISCONNECTED_PM_ENABLE` | `n` | Keeps Wi-Fi power saving off while reconnecting. |
| `CONFIG_FREERTOS_HZ` | `1000` | Millisecond timing for traffic pacing. |
| `CONFIG_LWIP_MULTICAST_PING` | `y` | Answers ICMP Echo Requests sent to the [external traffic](CSI.md#external-sources) multicast group. |

Turning off A-MPDU lowers Wi-Fi throughput for the whole firmware, so OTA updates and other network services get slower. The Native firmware also raises Wi-Fi buffer counts and lwIP mailbox sizes; see its [sdkconfig.defaults](../src/cpp/frontend/native/app/sdkconfig.defaults).

### Logging

Register a `LogSink` with `set_log_sink()` before setup, and check the result. It has two callbacks: `enabled(context, level, tag)` decides whether a message is formatted, and `write(context, level, tag, line, format, args)` writes it. The arguments are valid only during the call.

Both callbacks must be thread-safe and nonblocking. They can run on your task, on service tasks, or in the CSI capture path. Do not log through ESPectre from inside a sink. Keep the sink's context alive, and replace or clear the sink only after the runtime has stopped. The motion detection example forwards to ESP-IDF logging through `esp_log_va`. The diagnostics example prints its own reports from the main loop.

### Arduino-style sensor

`espectre::ESPectre`, from `espectre_sdk.h`, wraps `RuntimeFrontendController` in `begin()`, `loop()`, `ready()`, `motion()`, and the `onMotion()`, `onReady()`, and `onFault()` callbacks. `runtime()` returns the controller for everything else.

Check `ready()` before interpreting `motion() == false` as idle. The [MotionDetection example](../src/cpp/frontend/arduino/examples/MotionDetection/MotionDetection.ino) combines both callbacks and prints the current state once after `loop()`. If a motion callback starts a new operation, the following `onReady()` still reports the original readiness change. Read `ready()` for the latest state.

The [Diagnostics sketch](../src/cpp/frontend/arduino/examples/Diagnostics/Diagnostics.ino) accesses the same diagnostics through `sensor.runtime()`. It shows where to change the detector, traffic source, sample spacing, and hit counts before `begin()`.

It suits Arduino-style code, including ESP-IDF projects that use Arduino as a component. Its configuration starts from the SDK defaults and does not restore saved controls. Register a [log sink](#logging) before `begin()` as usual. Without one, `begin()` uses the Arduino core's log output when the build can see it.

For sketches built with the Arduino IDE, Arduino CLI, or [PlatformIO's Arduino framework](#platformio), install the [Arduino library](../src/cpp/frontend/arduino/README.md). It ships the same sensing sources, exposes `ESPectre` through `ESPectre.h`, and sends logs to the Arduino core. On ESP32-C5, the Arduino library requires a [build-time opt-in for presence and breathing](../src/cpp/frontend/arduino/README.md#optional-presence-and-breathing-on-esp32-c5). ESP-IDF component builds keep the detector available, including when Arduino is a component.

### Experimental stationary presence

[Native on ESP32-C5](../src/cpp/frontend/native/README.md#experimental-stationary-presence) enables [B/BOTH with Clocked](ALGORITHMS.md#experimental-stationary-presence) during sensing. It shares packet admission, amplitudes, and debounced motion with the selected motion profile. A Direct client is optional. Only Direct publishes the estimates.

Check `presence_enabled` and `presence_known` before using `presence`. Motion can establish occupancy while the signal window is filling. A negative decision needs at least 30 seconds of usable CSI, a defined noise estimate, and a ready motion evaluation. Check `presence_score_valid` separately. The [presence event](API.md#events) describes the waveform, candidate rates, and timing.

The C5 runtime selects [Balance](ALGORITHMS.md#clocked-occupancy-comparison) with hybrid rate estimation for HT20 at 2.4 GHz and accelerated entry with shared rate estimation for VHT20 at 5 GHz. Core-only applications can select one profile with `PresenceDetector::set_c5_ht20(true)` or `PresenceDetector::set_c5_vht20(true)`. Each replaces the previous selection. Pass `false` to either setter to restore the default policy, including for LLTF. Changing the selection clears history, and `reset()` retains the selection.

The C5 runtime also enables [shared two-frequency tracking and motion filtering](ALGORITHMS.md#amplitude-evidence-and-display) on HT20 and VHT20. Core-only applications opt in with `PresenceDetector::set_shared_breathing(true)` alongside either C5 profile. The option survives a reset. For a confirmed pair, `rate(0)` returns the frequency closest to the previous primary estimate before motion filtering, favoring the lower frequency after a gap or tie. During motion, the detector can still report a supported single estimate. A zero rate means that estimate is unavailable, even when the waveform is valid.

Native C5 shares a `SensingLoopBudget` across the frontend and runtime. SDK applications keep synchronous processing by default. To spread the analysis across loop cycles, use `RuntimeFrontendController::set_loop_budget()` before setup or `PresenceDetector::set_deferred(true)` in a core-only application. See the [integration guide](../src/cpp/sdk_integration.dox) for scheduling and lifetime requirements.

The runtime manages stream changes, calibration, and resets. Core-only applications must keep one `PresenceDetector` per link outside the task stack. Replace the former share or profile handoff with `request_packet_amplitudes()` and `PresenceDetector::process_packet()`. Supply the original normalized CSI packet as well as the shared amplitudes so the detector can use phase. Forward each debounced evaluation to `observe_motion()` using the release time on the same monotonic clock. See the [integration guide](../src/cpp/sdk_integration.dox) for call order and data lifetime.

### Reference firmware

The repository has three complete firmware built on the public SDK. They are not part of the SDK package.

| Firmware | What it shows | Guide |
|----------|---------------|-------|
| Native | Standalone ESP-IDF application with Direct HTTP, optional MQTT, and Home Assistant MQTT Discovery | [Native guide](../src/cpp/frontend/native/README.md) |
| ESPHome | The `espectre` component built into ESPHome, with the `espectre_direct` add-on that serves the Direct API next to it | [ESPHome guide](../src/cpp/frontend/esphome/README.md) |
| Matter | Matter occupancy sensor with commissioning and a Direct HTTP bridge for sensing controls | [Matter guide](../src/cpp/frontend/matter/README.md) |

The [`espectre` component built into ESPHome](https://esphome.io/components/espectre/) installs `francescopace/espectre` from the ESP Component Registry by default. The [Direct add-on](../src/cpp/frontend/esphome/README.md#the-direct-api-add-on) uses the SDK from its own checkout when available. The [built-in component source](https://github.com/esphome/esphome/tree/dev/esphome/components/espectre) is a compact integration example.

## Public headers

| Header | Use it for |
|--------|------------|
| `espectre_sdk.h` | Sensing runtime, configuration, snapshots, and listener callbacks |
| `espectre_core_sdk.h` | Detectors and temporal sampling when your application captures CSI itself |
| `espectre_protocol_sdk.h` | ESPectre Protocol messages, JSON, diagnostic fields, and the Direct HTTP and MQTT contracts |
| `espectre_services_sdk.h` | Optional Direct HTTP, discovery, provisioning, and application services; includes the protocol header |
| `espectre_mqtt_sdk.h` | The ESP-IDF MQTT transport |

Only what these headers expose is public. Optional services also need their [capability group](#optional-capability-groups).

## Optional capability groups

The sensing runtime uses ESP-IDF Wi-Fi, ESP-NETIF, and lwIP. All optional groups are off by default. Enable the services you need under **ESPectre SDK** in menuconfig.

| Menuconfig option | Adds | Pulls in |
|-------------------|------|----------|
| `ESPECTRE_SDK_ENABLE_MQTT` | `EspIdfMqttTransport` | Bundled `mqtt` on ESP-IDF 5.5, `espressif/mqtt` `>=1.0.0,<2.0.0` on ESP-IDF 6 |
| `ESPECTRE_SDK_ENABLE_DIRECT` | Direct HTTP, SSE, raw CSI streaming, peer discovery, and mDNS | `esp_http_server` and `espressif/mdns` `>=1.12.0,<1.17.0` |
| `ESPECTRE_SDK_ENABLE_PROVISIONING` | Device configuration store and Wi-Fi provisioning | Nothing extra |
| `ESPECTRE_SDK_ENABLE_FRONTEND_SUPPORT` | Shared bootstrap, control, sysinfo, and MQTT payload helpers | Turns on provisioning |

Raw CSI streaming is off by default in the Direct bridge. To offer `GET /espectre/v1/csi`, set `RuntimeDirectHttpBridgeConfig::raw_csi` to `true` before bridge setup and supply a nonzero `device_id`. Clients can check `capabilities.features.csi` for runtime support. HTTP is the default delivery method.

For optional USB delivery, use a chip with native USB Serial/JTAG. Select UART as the primary console, disable the secondary console, and enable `CONFIG_USJ_ENABLE_USB_SERIAL_JTAG`. You can then enable `CONFIG_ESPECTRE_RAW_USB_SERIAL_JTAG`. Leave the USB driver free for Direct to install when a client requests a stream. Clients check `capabilities.csi.usb_serial_jtag` and select USB as described in [CSI collection](API.md#csi-collection).

Plaintext MQTT (`mqtt://`) works with the ESP-IDF certificate bundle disabled. For `mqtts://`, enable `CONFIG_MBEDTLS_CERTIFICATE_BUNDLE=y` so the transport can verify the broker certificate. If the bundle is disabled, `EspIdfMqttTransport::setup()` logs an error and returns `false` for `mqtts://`.

The SDK limits the mDNS version range because discovery uses private mDNS functions. Component Manager 2.2 or newer reads the service selections from Kconfig on supported ESP-IDF versions.

- Declare ESPectre as a direct dependency of your project.
- Run `idf.py update-dependencies` after turning MQTT or Direct on or off.
- If you use `COMPONENTS` or `MINIMAL_BUILD`, include `mqtt` for MQTT on ESP-IDF 5, `esp_http_server` for Direct, and `esp_driver_usb_serial_jtag` for USB delivery.

The registry page lists every optional dependency, even those a minimal build does not use.

Keep these integration details in mind.

- Provisioning stores the credentials you give it, but the onboarding flow is yours; Improv Serial is not included.
- `DirectHttpServiceConfig` allows no browser origins by default. `for_first_party_portals()` allows the official ESPectre web tools.
- `IMqttTransport` and `IDirectHttpService` are header-only, so you can implement your own without enabling a group.

## Shared sensing options

Set these `RuntimeConfig` fields before setup. The defaults are those of a plain `RuntimeConfig{}`. To start from menuconfig, call `make_runtime_sensing_config_from_kconfig()` and override what you need. The options are under **ESPectre Sensing**. Kconfig choices match the C++ values, such as `CONFIG_ESPECTRE_CSI_CAPTURE_PROFILE_HT_VHT=y` for `CsiCapturePolicy::HT_VHT`. The one exception is `CONFIG_ESPECTRE_TRAFFIC_GENERATOR_MODE_EXTERNAL`, which means `TrafficGeneratorMode::EXTERNAL_HOST`.

[Experimental HT40](CSI.md#experimental-ht40) is a build-time option under **ESPectre Sensing**. Set `CONFIG_ESPECTRE_HT40_PAIRS_2G=y` for 2.4 GHz or `CONFIG_ESPECTRE_HT40_PAIRS_5G=y` for 5 GHz (ESP32-C5). You can enable both on C5. Both default to off and apply independently of how you construct `RuntimeConfig`. See [firmware coverage](CSI.md#firmware-coverage) for the frontends that expose these options and the hardware combinations tested.

The ESP-IDF runtime applies [station feedback policy](CSI.md#station-beamforming-feedback) according to radio capabilities. A client that connects before starting the runtime may need a fresh association. The policy has no `RuntimeConfig` switch.

| `RuntimeConfig` field | Type and values | Default | Notes |
|-----------------------|-----------------|---------|-------|
| `wifi_band_policy` | `WifiBandPolicy`: `BAND_2G`, `BAND_5G`, or `AUTO` | `AUTO` | `AUTO` uses every band the chip has. `BAND_5G` needs ESP32-C5 and fails setup elsewhere |
| `detection_algorithm` | `DetectionAlgorithm`: `LIGHTWEIGHT` or `HIGH_ACCURACY` | `LIGHTWEIGHT` | See [choosing a detection profile](#choosing-a-detection-profile) |
| `threshold` | `float` | `RUNTIME_THRESHOLD_DETECTOR_DEFAULT` | `0-1`. The default follows the detector: Lightweight calibrates it, High Accuracy uses a fixed value |
| `experimental_presence` | `bool` | `false` | Enables B/BOTH with Clocked on ESP32-C5 with LLTF, HT20, VHT20, or experimental HT40 capture. Native sets it automatically. The [Arduino library](#arduino-style-sensor) also requires `ESPECTRE_RUNTIME_PRESENCE=1` at build time |
| `runtime_detector_selection_enabled` | `bool` | `false` | Allows `set_detection_algorithm()` at runtime; both detectors are then built into flash |
| `window_size_ms` | `uint32_t` | `1000` | `1000-2000` ms detector window |
| `csi_target_pps` | `uint32_t` | `100` | `1-500` packets per second the detector and managed traffic aim for |
| `csi_sample_spacing` | `TemporalCsiSpacing`: `HALF_SLOT` or `DISTINCT` | `HALF_SLOT` | `DISTINCT` helps on congested channels. See [temporal admission](ALGORITHMS.md#temporal-admission) |
| `csi_capture_policy` | `CsiCapturePolicy`: `AUTO`, `LLTF`, or `HT_VHT` | `AUTO` | Fixed after setup. Other packets are dropped and counted. See [capture profiles](CSI.md#capture-profiles) |
| `traffic_generator_mode` | `TrafficGeneratorMode`: `PING`, `DNS`, `DNS_TCP`, `WIFI_RAW`, or `EXTERNAL_HOST` | `PING` | What generates the packets the device measures. `WIFI_RAW` is not available on ESP32-C6 and needs `AUTO` or `LLTF` capture. `EXTERNAL_HOST` sends nothing and listens for [external CSI traffic](API.md#external-csi-traffic) |
| `traffic_generator_target_ip` | `std::string` | empty | See [traffic destination](#traffic-destination) |
| `traffic_generator_target_mac` | `std::string` | `auto` | See [traffic destination](#traffic-destination) |
| `csi_traffic_udp_port` | `uint16_t` | `5555` | UDP port for `EXTERNAL_HOST` traffic |
| `csi_traffic_multicast_group` | `std::string` | `"239.255.0.1"` | Multicast group for `EXTERNAL_HOST` traffic; empty disables it. Unicast to the device still works |
| `evaluation_interval_ms` | `uint32_t` | `250` | `10-10000` ms between detector evaluations |
| `motion_on_hits` | `uint8_t` | `4` | Consecutive motion readings required to report motion. See the [accepted range for both counts](API.md#sensing-update-and-calibration). |
| `motion_off_hits` | `uint8_t` | `3` | Consecutive idle readings required to clear motion |
| `motion_hits_max` | `uint8_t` | `20` | Inclusive upper limit for both counts, from 1 through 255 |
| `lowpass_enabled` | `bool` | `false` | Low-pass filter |
| `lowpass_cutoff` | `float` | `11.0` | `5.0-20.0` Hz, tuned for 100 pps |
| `hampel_enabled` | `bool` | `true` | Hampel outlier filter |
| `hampel_window` | `uint8_t` | `7` | `3-11` samples |
| `hampel_threshold` | `float` | `5.0` | `1.0-10.0` MAD units |
| `persist_runtime_overrides` | `bool` | `false` | Saves runtime changes in NVS; see below |
| `wifi_scan_results_managed_externally` | `bool` | `false` | Set it when your Wi-Fi code consumes every scan result |
| `device_id` | `uint64_t` | `0` | Needed for the ESPectre Protocol and CSI streaming; use `derive_runtime_device_id()` |

Defaults and range checks are in [runtime_sensing_schema.h](../src/cpp/runtime/runtime_sensing_schema.h) and [runtime_config_utils.cpp](../src/cpp/runtime/runtime_config_utils.cpp). Motion hits are explained in [motion-hit filtering](ALGORITHMS.md#motion-hit-filtering).

The SDK accepts 1 through 20 motion hits by default. To support up to 255, set `config.motion_hits_max = espectre::RUNTIME_MOTION_HITS_EXTENDED_MAX` before setup. If you read the counts from Kconfig, use `make_runtime_sensing_config_from_kconfig_with_hit_limit(RUNTIME_MOTION_HITS_EXTENDED_MAX)` so the builder accepts the full range. Native and Matter already opt in. The built-in ESPHome component sets its own limit. The defaults remain 4 readings to report motion and 3 to clear it.

With `RuntimeDirectHttpBridge::setup_guest()`, set `RuntimeControlSink::motion_hits_max` to the largest count the callbacks accept. It defaults to 20. The bridge advertises the smaller of the callback and runtime limits and checks both counts before applying any field.

For custom transports, set `EspectreCommandProfile::motion_hits_max` from `controller.effective_config().motion_hits_max` and pass the same profile to `espectre_capabilities_payload()` and command parsing. Use `parse_espectre_command_with_profile()` for MQTT, `direct_http_request_to_command_with_profile()` for Direct, or `parse_espectre_command_request_with_profile()` for separated fields. The original five-field `EspectreCapabilityProfile` and parser functions keep the limit of 20.

The transmit rate is a build option, not a field: `CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS` is `"0"` (automatic), `"6"`, or `"6.5"`, with the quotes. It defaults to `"6.5"` on ESP32 and `"0"` on other chips. See [transmit rate](CSI.md#transmit-rate).

Some settings can also change at runtime through the controller setters or the [sensing operations](API.md#sensing-update-and-calibration). Check `capabilities()` first. [Tuning essentials](TROUBLESHOOTING.md#tuning-essentials) explains when a change helps.

By default nothing is saved, and your `RuntimeConfig` is applied on every boot. With `persist_runtime_overrides`, setter changes to the traffic mode, raw destination MAC, sample spacing, motion hits, and selectable detector are saved in the `espectre` NVS namespace. Saved values win over your configuration until `clear_persisted_overrides()` erases them. If either saved motion count exceeds the configured limit, setup uses both configured counts. The threshold is never saved.

### Choosing a detection profile

Lightweight leaves more CPU and memory for your application and calibrates its threshold in a quiet room. High Accuracy detects better at a higher cost. Change `detection_algorithm` alone and the default threshold follows. See [why two detection profiles](ALGORITHMS.md#why-two-detection-profiles).

### Traffic destination

`traffic_generator_target_ip` is where `PING`, `DNS`, and `DNS_TCP` send packets. Leave it empty to use the Wi-Fi gateway. Otherwise use a unicast IPv4 address, such as `192.168.1.10`, of a host that answers that protocol; DNS needs a resolver on port 53. Hostnames, loopback, multicast, and reserved addresses are rejected. It can only be set before setup, or with `CONFIG_ESPECTRE_TRAFFIC_GENERATOR_TARGET_IP`.

`traffic_generator_target_mac` is where `WIFI_RAW` sends Null Data frames. `auto` follows the access point the device is connected to, including after roaming. A fixed MAC matching the connected AP’s BSSID uses the same frames as `auto` and keeps that address after roaming. For [two-device sensing](CSI.md#two-device-sensing), use the MAC of a second ESPectre on the same channel running in `EXTERNAL_HOST` mode. If the target does not acknowledge frames, the device receives no CSI from those transmissions and may become hard to reach over Wi-Fi. Use `auto` to return to the connected AP. Set it with `CONFIG_ESPECTRE_TRAFFIC_GENERATOR_TARGET_MAC`, or change it at runtime with `set_traffic_generator_target_mac()`. Group, broadcast, and zero MACs are rejected. The device's own MAC is rejected at runtime; set before setup, it stops raw traffic from starting.

## Runtime contract

These are the rules every integration needs. The [integration reference](../src/cpp/sdk_integration.dox) has the full details.

### Lifecycle

Call `set_config()`, `setup(listener)`, `loop()` repeatedly, and `shutdown()`. Check every `bool` result. `set_config()` fails while the runtime is running, so shut down first. If `setup()` fails, the controller keeps your settings. Fix the cause and retry `setup()`. The configuration also survives `shutdown()`.

While the runtime is running, read `effective_config()` for the settings in use, including the resolved threshold. Use the setters for live changes. Edits through `config()` take effect at the next setup. Before setup and after shutdown, `effective_config()` returns those staged settings.

### Threading

Make every lifecycle and control call from one task. Listener callbacks run on that task, never in the Wi-Fi capture context. Keep them short and hand network or storage work to another task: a slow callback delays `loop()` and can overflow the CSI queue. Commands that arrive on network callbacks should also be queued and applied from the owner task.

Raw CSI packet callbacks are the exception. They run in the Wi-Fi capture context, so they must not block or allocate; copy samples into a preallocated queue. Each raw view holds 128 bytes (`HT20_CSI_LEN`).

### Errors and capabilities

Check `capabilities()` after setup before you offer a control. A setter can return `false` for an invalid value, an unavailable capability, or a backend failure. Check `effective_config()` and `snapshot()` after a failure. Restoring a traffic source can restart calibration. Later faults arrive through `on_runtime_fault()`.

For multi-field commands, `validate_control_update()` checks the requested values before any setter runs. If a later setter fails, earlier changes can remain in effect. Republish the resulting state when `FrontendCommandResult::changes` includes `SENSING`, even if `accepted` is false.

For Lightweight, use `RuntimeSnapshot::calibration_id` to match a cycle with its completion. Check `calibration_reason` for the trigger and `calibration_result` for the outcome. A false `success` in `on_calibration_finished()` can mean `FAILURE` or `CANCELLED`. A failed calibration keeps the previous threshold. A cancellation can occur during shutdown or a detector switch. Always check `ready_to_publish` separately. See [calibration status](API.md#sensing) for the corresponding protocol fields.

### Diagnostics

`diagnostics_sample()` returns a one-second sample of traffic and CSI rates and the current link. `diagnostics()` returns the cumulative counters behind it. [API diagnostics](API.md#diagnostics) describes the fields.

### Versioning

ESPectre guarantees source compatibility for the stable C++ API within a major version, starting with final releases. Rebuild the SDK with your firmware on every upgrade. There is no binary ABI guarantee.

- **Patch releases** may include fixes, optimizations, and opt-in API additions. Existing integrations must compile unchanged and keep their documented behavior, signatures, defaults, and validation limits. New callbacks must provide a default implementation.
- **Minor releases** may introduce larger features, deprecate APIs, and extend open enums. Handle unknown values of `CsiCaptureProfile` and `CsiCapturePolicy`.
- **Major releases** may break stable APIs. See the [changelog](CHANGELOG.md) for migration notes.

The services SDK defines `ESPECTRE_SDK_HAS_PRESENCE`, `ESPECTRE_SDK_HAS_SENSING_LOOP_BUDGET`, and `ESPECTRE_SDK_HAS_WIFI_BAND_CONTROL` when their APIs are available at build time. Frontends that also target SDK 3.2.3 can use `#ifdef` for these APIs. Check the running device’s capabilities before offering a control.

Initialize configuration and snapshot structs with their defaults and set fields by name. Compatible releases may append fields. For example, SDK 3.2.3 keeps the limit of 20 motion hits unless the integration opts in to a higher limit.

The core-only detector interface in `espectre_core_sdk.h` may change in a minor release while presence detection is experimental. Detector coefficients can change in fixes, so telemetry values are not bit-exact across releases.

Use `ESPECTRE_SDK_VERSION_STRING` to identify the SDK and `ESPECTRE_SDK_VERSION_AT_LEAST(major, minor, patch)` for compile-time checks. Your firmware version (`EspectreDeviceInfo::firmware_version`) and `ESPECTRE_PROTOCOL_VERSION` are separate. To override the packaged version, define all four `ESPECTRE_SDK_VERSION_*` macros.

## Advanced integrations

### Core-only

If your application captures CSI itself, include `espectre_core_sdk.h` and feed the detectors through `TemporalCsiSampler`. Check `detector.is_valid()` and the result of `sampler.configure(...)`, since both allocate buffers without throwing. You then drive the sampler, the evaluation cadence, and motion-hit filtering. Re-read `get_threshold()` after each `update_state()`, because Lightweight can lower it without a callback.

Normalize each payload to the centered HT20 layout. For LLTF captures, call `zero_ht20_lltf_missing_bins()` on the raw view, copy it into your own detector buffer, and call `prepare_ht20_detector_input()` on the copy. The [integration reference](../src/cpp/sdk_integration.dox) gives the full sequence, and [csi_pipeline.cpp](../src/cpp/runtime/esp_idf/csi_pipeline.cpp) shows how the runtime does it.

### Build integration

Component Manager configures everything for you. To vendor the SDK, use the directory that contains `espectre_sources.cmake` as the SDK root: the registry package root, or `src/cpp/` in a source bundle.

- As an ESP-IDF component: copy the SDK root to `components/espectre/`, add `espectre` to your `REQUIRES`, and enable groups in menuconfig.
- As a core-only library: compile `ESPECTRE_CORE_SOURCES` with `ESPECTRE_SHARED_INCLUDE_DIRS`.
- As a full runtime from source lists: also compile `ESPECTRE_RUNTIME_ESP_IDF_SOURCES`, link `ESPECTRE_RUNTIME_ESP_IDF_TRAFFIC_LINK_OPTIONS`, require `esp_wifi`, `esp_event`, `esp_netif`, `esp_timer`, `nvs_flash`, `lwip`, `freertos`, `heap`, and `mbedtls`, and add the groups you need:

| Group | Source list | Also needs |
|-------|-------------|------------|
| MQTT | `ESPECTRE_RUNTIME_ESP_IDF_MQTT_SOURCES` | `mqtt` |
| Direct | `ESPECTRE_RUNTIME_ESP_IDF_DIRECT_SOURCES` | `esp_http_server`, `mdns` and its `private_include` directory, and `ESPECTRE_RUNTIME_ESP_IDF_DIRECT_LINK_OPTIONS`. Add `esp_driver_usb_serial_jtag` to `PRIV_REQUIRES` for USB delivery. |
| Provisioning | `ESPECTRE_RUNTIME_ESP_IDF_PROVISIONING_SOURCES` | Nothing extra |
| Frontend support | `ESPECTRE_RUNTIME_FRONTEND_SUPPORT_SOURCES` | The provisioning sources |

**ESP32-S2 with ESP-IDF 6.1.1 and Log V2.** The SDK component routes early logs through ROM to avoid taking a console lock before the heap is ready. The fix changes only the compilation of ESP-IDF's `log` component. It applies to early logs across the application. If you include `espectre_sources.cmake` directly, call `espectre_apply_s2_log_v2_fix()` after `idf_component_register()` to enable it. The helper does nothing on other targets, other ESP-IDF versions, or Log V1.

For core-only firmware that still wants managed traffic, add `ESPECTRE_RUNTIME_ESP_IDF_TRAFFIC_SOURCES` and its link options; it needs `esp_netif`, `esp_timer`, `esp_wifi`, `freertos`, and `lwip`.

A core-only target from a source bundle extracted into `espectre/`:

```cmake
set(ESPECTRE_CPP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/espectre/src/cpp")
include("${ESPECTRE_CPP_ROOT}/espectre_sources.cmake")
add_library(espectre_core STATIC ${ESPECTRE_CORE_SOURCES})
target_compile_features(espectre_core PUBLIC cxx_std_17)
target_include_directories(espectre_core PUBLIC ${ESPECTRE_SHARED_INCLUDE_DIRS})
```

Link your target to `espectre_core` to inherit the includes and C++ standard. The SDK root is the only include directory, so include other headers by path, such as `runtime/runtime_config.h`.

The traffic link options wrap `esp_netif_new`, `esp_netif_destroy`, `esp_netif_receive`, and `esp_netif_transmit_wrap` to count station traffic on the default `WIFI_STA_DEF` interface. On targets with `CONFIG_SOC_WIFI_SUPPORT_5G`, they also wrap `esp_wifi_connect` to apply the station's VHT multi-user feedback policy before association. The Direct options wrap the private mDNS function `mdns_priv_receive_action`. Your application cannot wrap the same functions.

### Transport and protocol extensions

Route parsed requests through `FrontendCommandEngine`, and describe your own routes with an `EspectreProtocolExtension` checked by `validate_protocol_extension()`. Use the same catalog for capabilities, Direct HTTP, and command parsing. [Contract principles](API.md#contract-principles) describes the shared message format. The integration reference covers handlers and `quiesce()` for firmware updates you run yourself.

### Task priorities

You choose the priority of the task that calls `loop()`. The SDK's own service tasks are set at build time under **Advanced task scheduling**, from `1` to `10`:

| Kconfig option | Default | Task |
|----------------|---------|------|
| `CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY` | `1` | Direct HTTP server |
| `CONFIG_ESPECTRE_DIRECT_WORKER_TASK_PRIORITY` | `2` | Direct responses and SSE |
| `CONFIG_ESPECTRE_RAW_WORKER_TASK_PRIORITY` | `3` | Raw CSI delivery over HTTP or native USB |
| `CONFIG_ESPECTRE_TRAFFIC_TASK_PRIORITY` | `1` | Managed PING or DNS traffic |

Test any change under your real workload: a higher-priority task can starve sensing or networking.

## Source bundles

To vendor the sources without Component Manager, download the `.tar.gz` or `.zip` SDK assets from [GitHub Releases](https://github.com/francescopace/espectre/releases). Tagged releases are named `espectre-sdk-<version>`. The rolling [snapshot](https://github.com/francescopace/espectre/releases/tag/snapshot) release carries `espectre-sdk-preview` from `main`, and [snapshot-dev](https://github.com/francescopace/espectre/releases/tag/snapshot-dev) carries `espectre-sdk-develop` from `develop`. Each comes with an `sdk-manifest-*.json` that records the source commit and SHA-256 digests.

Bundles place the SDK under `src/cpp/`. Registry packages place it at the root and include the [two standalone examples](#try-the-examples). Both are built with your application and contain no precompiled libraries.

Registry packages also include a generated `API.md` with the full C++ reference for that version. Bundles include the header comments, `src/cpp/sdk_integration.dox`, and a stamped `src/cpp/Doxyfile`: run `doxygen src/cpp/Doxyfile` with Doxygen 1.18.0 from the bundle root to generate the reference XML in `output/xml/`.

## Licensing

The SDK is `GPL-3.0-only`, which allows commercial use under the GPLv3 terms, including sharing the corresponding source. A separate commercial license is available for closed-source firmware. See the [licensing terms](../LICENSING.md).
