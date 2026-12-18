# Micro-ESPectre

Micro-ESPectre is the MicroPython frontend for sensing research. MicroPython handles device orchestration, while native components run Lightweight detection, temporal admission, traffic generation, and HTTP delivery. This guide covers firmware builds, application deployment, configuration, and device-specific limits.

## Device profile

The deployed runtime provides Lightweight detection and calibration, internal ping or DNS traffic, Direct HTTP monitoring and manual recalibration, mDNS discovery, serial logs, and the MicroPython REPL.

The device does not deploy the High Accuracy ML detector, ML weights, MQTT, Home Assistant discovery, runtime detector switching, raw CSI streaming, OTA, or configuration mutations. The High Accuracy and pure-Python Lightweight implementations live under `tools/lib/` for host-side research and C++/Python validation; `micro deploy` does not copy them to the device.

Development firmware pins [upstream MicroPython commit `d7af18cf8077`](https://github.com/micropython/micropython/commit/d7af18cf8077fff38365961bd4d5ac8d17cd0212), which adds ESP-IDF 6.1 support. It builds for ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, and ESP32-C6, and senses as a normal Wi-Fi client (no promiscuous mode). For placement and the first check, see [sensor placement](../../../docs/SETUP.md#sensor-placement). Before recording people, read [data privacy](../../../docs/ML_DATA_COLLECTION.md#data-privacy).

## Build and deploy

Complete the prerequisites in [local build prerequisites](../../../docs/CLI.md#local-build-prerequisites). From the repository root, create your local configuration:

```bash
cp src/python/micro_espectre/config_local.py.example src/python/micro_espectre/config_local.py
```

Set the Wi-Fi credentials in `config_local.py`; do not commit that file.

```python
WIFI_SSID = "YourWiFiSSID"
WIFI_PASSWORD = "YourWiFiPassword"
# WIFI_BSSID = "AA:BB:CC:DD:EE:FF"  # Optional AP lock
# WIFI_CHANNEL = 6  # Optional known channel used with WIFI_BSSID
```

Flash the firmware, deploy the application, and restart the board.

```bash
./espectre micro flash --chip c3 --erase
./espectre micro deploy
```

`--erase` clears flash for the initial installation. On Windows, use `.\espectre.cmd` in place of `./espectre`. Builds require ESP-IDF 6.1.1 and use the backend and compiler-cache policy in [local build prerequisites](../../../docs/CLI.md#local-build-prerequisites). Cached sources, build trees, and images live under `.firmware/` in this directory.

On every supported board, `micro deploy` stages the application as `.mpy` bytecode (ABI 6.3) and installs `/main.py` to start it on each boot. Deploy checks the staged filenames and their SHA-256 hashes against the host manifest before activation. If an upgrade loses power while switching application directories, the launcher restores the previous application on boot. If a different `/main.py` exists, deploy verifies a backup before replacing it. The backup is named `/main.py.bak`, with another `.bak` appended if that name is taken. After an application or configuration update, restart the board. You can also use `micro run` to start a foreground session over serial. Rebuild and flash only when native components or the board profile change.

On boards with a dynamically sized filesystem, MicroPython uses the space between the last firmware partition and the flash size configured in the image. A 4 MiB image therefore mounts a writable filesystem even on an 8 MiB module.

The embedded `micro-espectre` application descriptor reports the ESPectre firmware build version. A later filesystem deployment does not change that version. Older images with empty descriptors need a firmware rebuild and flash to populate them.

To build against an extracted SDK bundle, see [building against an SDK bundle](../../../docs/CLI.md#building-against-an-sdk-bundle).

## Runtime behavior

Defaults live in [config.py](config.py). Put deployment-specific overrides in `config_local.py`, then deploy and restart. These settings cannot be changed through Direct HTTP.

| Settings | Use |
| --- | --- |
| `DEVICE_LABEL` | Device name; empty keeps the generated name |
| `WIFI_BSSID`, `WIFI_CHANNEL` | Optional AP pin and known-channel hint |
| `CSI_TARGET_PPS` | Managed traffic rate and detector slot cadence |
| `TRAFFIC_GENERATOR_ENABLED`, `TRAFFIC_GENERATOR_MODE`, `TRAFFIC_GENERATOR_TARGET_IP` | Traffic source and destination |
| `CSI_BUFFER_SIZE`, `CSI_CAPTURE_MAX_DATA_LEN`, `CSI_LINK_RECOVERY_TIMEOUT_MS` | Capture buffering and stalled-link recovery |
| `SEGMENTATION_WINDOW_SIZE_MS`, `EVALUATION_INTERVAL_MS` | Detector window and evaluation cadence |
| `MOTION_ON_HITS`, `MOTION_OFF_HITS` | Consecutive evaluations required to change motion state. Values outside the [SDK motion hit range](../../../docs/API.md#sensing-update-and-calibration) are clamped to the nearest bound. |
| `ENABLE_LOWPASS_FILTER`, `LOWPASS_CUTOFF`, `ENABLE_HAMPEL_FILTER`, `HAMPEL_WINDOW`, `HAMPEL_THRESHOLD` | Optional preprocessing; both filters are disabled by default on Micro-ESPectre. Host tools replay with the firmware defaults instead |

Use the [algorithms reference](../../../docs/ALGORITHMS.md) for temporal admission, filters, and calibration, and [tuning essentials](../../../docs/TROUBLESHOOTING.md#tuning-essentials) for tuning guidance. Apply supported configuration changes through deployment on Micro-ESPectre.

Micro-ESPectre bounds the calibration attempt in wall-clock time: it aborts after 15 seconds without admitted CSI or after `max(15000, 2 * CALIBRATION_DURATION_MS + SEGMENTATION_WINDOW_SIZE_MS)` milliseconds overall, even if sparse packets continue arriving.

## CSI acquisition

Micro-ESPectre reuses the native managed traffic generators. `TRAFFIC_GENERATOR_MODE` accepts `ping`, `dns`, or `dns_tcp`, with `ping` as the default. `TRAFFIC_GENERATOR_TARGET_IP` follows the destination rules in [traffic destination](../../../docs/SDK.md#traffic-destination); an empty value uses the Wi-Fi gateway. Micro does not expose `wifi_raw`, runtime traffic changes, a UDP marker listener, or multicast membership. Setting `TRAFFIC_GENERATOR_ENABLED = False` requires an external source of Wi-Fi traffic.

The native generator preserves the configured send phase through ordinary scheduler jitter. If the next deadline would fall less than half a period after a send, it restarts the phase from that send time to avoid a close catch-up pair. Socket failures use local backoff.

The transmit rate follows the shared `CONFIG_ESPECTRE_WIFI_TX_RATE_MBPS` setting (see [transmit rate](../../../docs/CSI.md#transmit-rate)), applied by the `espectre_native_wifi` firmware module on every association, before CSI starts. It does not depend on the traffic generator. A driver error stops setup before capture. This module is part of the firmware, so rebuild and flash after upgrading.

Micro uses automatic band selection when MicroPython supports it, and 2.4 GHz otherwise. It captures `vht20` on a 5 GHz ESP32-C5 link and `ht20` everywhere else. Classic ESP32 payloads are reordered to the centered layout before detection; see [normalization](../../../docs/CSI.md#normalization).

`CSI_BUFFER_SIZE` sets the number of native ring records. `CSI_CAPTURE_MAX_DATA_LEN` sets their fixed stride: the default `256` bytes accommodates doubled HT20 payloads. A `128`-byte stride is suitable only when every captured frame fits in 128 bytes. Larger frames are truncated before normalization. Normalization and temporal admission then prepare the detector input as described in [detector timing](../../../docs/ALGORITHMS.md#detector-timing).

Counters:

- `csi_callbacks_total` counts every callback, including rejected ones.
- `csi_filtered_total` and `csi_filtered_pps` count all rejections: hardware errors and bad buffers.
- `csi_hw_errors()` counts only hardware-quality rejections, once per callback.
- Native ring overflow is counted separately.

The `first_word_invalid` flag is at index 22 of the native CSI frame list. Firmware and application must match: rebuild and flash, then deploy.

`generator_pps` reports successful internal generator sends. `traffic_tx_pps` and `traffic_rx_pps` use the shared native station counters described in [API diagnostics](../../../docs/API.md#diagnostics). Rebuild and flash firmware to enable network counters; older native modules report these two rates as unavailable.

The diagnostics fields `csi_hw_error_total` and `csi_hw_error_pps` use the dedicated native hardware counter. Older firmware without that counter reports these measurements as unavailable and prints `hwerr:--` in the periodic sensing log. Rebuild and flash the firmware to enable them.

At boot, Micro waits up to 30 seconds for Wi-Fi on each attempt. If the access point is unavailable, the application pauses for five seconds and retries until it connects. If Wi-Fi drops during the initial traffic probe, Micro reconnects and repeats the probe. Press `Ctrl-C` over serial to interrupt retries.

When no frame arrives for `CSI_LINK_RECOVERY_TIMEOUT_MS`, Micro first rearms CSI if Wi-Fi is still connected. If the station disconnected or the stall persists, Micro stops Direct and the traffic generator. It repeats Wi-Fi recovery with a five-second pause between failed rounds. After reconnecting, it creates a fresh capture ring, restarts managed traffic, recalibrates, and republishes discovery. See [runtime_main.py](runtime_main.py) and [wifi_bootstrap.py](wifi_bootstrap.py).

During boot and automatic recalibration, Micro checks the Wi-Fi connection every 250 ms. If it detects a disconnection or receives no usable CSI for 15 seconds, it discards the partial calibration. It waits five seconds, restores capture, and starts a fresh attempt, even if Wi-Fi has already returned. Direct and motion detection stay offline through these retries. The time limit for sparse CSI on a connected network still applies. A motion rejection keeps the threshold in force.

<a id="direct-http-surface"></a>

## Supported Direct HTTP operations

Micro-ESPectre provides read-only status and diagnostics, motion events, and manual recalibration. Open Motion detection using the device IP or `espectre-<device-id>.local`, or discover the endpoint with:

```bash
./espectre devices --frontend micro
```

The [API reference](../../../docs/API.md) defines the shared resource payloads and support matrix. Micro accepts at most 512 request bytes. It accepts `fields` on diagnostics; its other supported routes accept no parameters, so omit the body or send `{}`. Non-empty bodies require `Content-Type: application/json`. The service allows 20 requests per one-second window. Oversized bodies receive HTTP `413` and close the connection; incomplete bodies close it without executing the request. Manual recalibration is queued onto the main loop and affects only the current session.

Read `GET /sensing` for the current or last Lightweight calibration ID, reason, and result. Micro streams motion events only.

The periodic `sensing` snapshot reports `ready: true` only when calibration has finished, the detector has a valid window, and the last admitted sample is newer than one detector window. Filtered frames do not extend readiness.

An unavailable snapshot returns an application JSON result with HTTP `503`. Some failures before application dispatch return plain text. Check the HTTP status and `Content-Type` before parsing JSON.

Only one Motion detection page or SSE client can connect at a time. Micro publishes only `motion` events and sends a `: heartbeat` comment every 10 seconds, with no replay. It retains one in-flight event of at most 4,096 bytes and one queued heartbeat. The stream uses `Cache-Control: no-store` and closes after a send error. A peer close or reset does not increment `direct_http.send_failures`; timeout and backpressure failures do.

Micro publishes its DNS-SD record but cannot answer the bootstrap name or `GET /espectre/v1/devices`. Browser Auto-discovery can list it when a Native, ESPHome, or Matter responder is on the LAN. Without a responder, enter the private device IP or unique `espectre-<device-id>.local` hostname, or use a remembered endpoint. See [browser bootstrap](../../../docs/DISCOVERY.md#browser-bootstrap) for the shared discovery contract.

Published firmware requires an `Origin` header and accepts only `https://espectre.dev`, `https://www.espectre.dev`, and `https://test.espectre.dev`. For local browser development, build with `CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED=y` to also accept HTTP loopback hosts (`localhost`, `127.0.0.1`, or `[::1]`) with an optional valid port. Follow [local preview](../../../docs/web/README.md#local-preview) for the local preview workflow. Published board profiles keep loopback origins disabled.

## Commands

| Command | Purpose |
| --- | --- |
| `./espectre micro build [--chip <esp32\|c3\|s2\|s3\|c5\|c6>]` | Build the lean project firmware; the default chip is `esp32` |
| `./espectre micro flash --chip <chip> --erase` | Build and flash the Micro-ESPectre firmware image |
| `./espectre micro deploy` | Install the optimized application and its boot launcher |
| `./espectre micro run` | Start the application in a foreground serial session |
| `./espectre micro verify` | Check firmware, native modules, and deployed bytecode |
| `./espectre monitor --chip <chip> --reset` | Start the application through esptool, then follow serial output |

`--port` is optional for `flash`, `deploy`, `run`, and `verify`. `micro flash` requires `--chip`, builds the Micro-ESPectre firmware image, and flashes the files listed in its generated `flasher_args.json` metadata in one esptool session. Other device-facing commands accept an optional chip to resolve ambiguous candidates, while `build` defaults to `esp32`. `micro deploy --config <path>` compiles an alternate local override as device `config_local.mpy`, which is useful for isolated laboratory settings.

`micro build --json` emits final artifact metadata, `micro flash --json` adds the selected port after a successful flash, and `micro run --json` streams logs and emits a `direct_ready` event when the application reports its endpoint. Run `./espectre micro <command> --help` for the current flags.

## Troubleshooting

Use the [troubleshooting guide](../../../docs/TROUBLESHOOTING.md) for browser connectivity and sensing problems.

### Deployed changes do not appear

Run `./espectre micro deploy` again, restart the board, and check discovery with `./espectre devices --frontend micro`. If the application still does not start, use `./espectre micro verify` to check CSI firmware support, the MicroPython version, required bytecode, and `config_local.mpy`.

### Motion detection cannot open the event stream

Micro-ESPectre retains one SSE client. Close any previous Motion detection tab or client before reconnecting with the private IP or unique `.local` hostname.

### Wi-Fi never becomes ready

Confirm that `config_local.py` exists, contains the intended SSID and password, and does not retain a stale optional `WIFI_BSSID`. Deploy the updated configuration and run the application again.

## Implementation

[runtime_main.py](runtime_main.py) runs calibration, collects diagnostics, and drives the device loop. Native bindings expose the SDK's Lightweight detector and temporal sampler, plus the shared traffic generator. Startup fails if the core module is absent or incompatible; there is no on-device Python detector fallback. See [core-only](../../../docs/SDK.md#core-only) for the core interface and logging contract.

The firmware links `ESPECTRE_CORE_SOURCES` and `ESPECTRE_RUNTIME_ESP_IDF_TRAFFIC_SOURCES` from the SDK's source registry. Detector and logging bindings use `espectre_core_sdk.h`. Traffic, Wi-Fi transmit-rate policy, and the C diagnostic catalog use their focused public headers. These components keep MicroPython in charge of the runtime lifecycle.

[native_direct.c](firmware/native_components/native_direct.c) handles HTTP framing, CORS, mDNS, and transport counters. MicroPython supplies resource snapshots. Telemetry runs at `EVALUATION_INTERVAL_MS` only while an SSE client is connected. Health refreshes once per second. Full diagnostics and garbage collection prefer an empty CSI ring, with at most 500 ms of additional deferral under backlog.

Board profiles under [boards/](firmware/boards/) contain the memory, Wi-Fi, and peripheral build choices. Classic ESP32 uses smaller Wi-Fi queues and omits lwIP IRAM placement to preserve heap. Bluetooth, ESP-NOW, asyncio, and Ethernet are disabled in the maintained profile.

The [component lockfiles](firmware/lockfiles/) pin the ESP-IDF dependencies for each target. The build checks the resolved lock against the repository copy. When you switch chips, the CLI reapplies the target's patches to the pinned MicroPython sources. Docker uses a separate CMake build directory for each chip and toolchain image. Refresh the lockfiles when updating the MicroPython port, ESP-IDF, or the component manifests.

The `Micro-ESPectre > Advanced task scheduling` Kconfig menu controls native HTTPD and traffic priorities through `CONFIG_ESPECTRE_DIRECT_HTTPD_TASK_PRIORITY` and `CONFIG_ESPECTRE_TRAFFIC_TASK_PRIORITY`. Both accept `1..10` and default to `1`; board overrides require validation. MicroPython sets the VM task priority.

## Validation

Run the focused host tests from the repository environment:

```bash
.venv/bin/pytest test/python/host/cli/test_traffic_generator.py test/python/micro/test_espectre_cli_micro.py test/python/micro/test_micro_protocol.py test/python/micro/test_runtime_main.py test/python/performance/test_runtime_policy.py -q --tb=short
```

Run `./test/python/run_coverage.sh` from the repository root for the full suite. CI checks the [coverage minimums](../../../test/python/coverage-thresholds.json) independently. The Python badge shows overall line coverage and turns red if any check fails.

| Scope | Lines | Branches |
|---|---:|---:|
| All Python packages | 85% | 70% |
| `micro_espectre` | 90% | 80% |
| `espectre_cli` | 80% | 70% |

The host tests run the device entry point, drive the sensing loop with finite CSI traces, and exercise the sampler adapter with a simulated native module. The [Python coverage configuration](../../../.coveragerc) excludes private settings in `config_local.py`. The native firmware bindings require separate device validation.

Firmware builds use the project wrapper:

```bash
./espectre micro build --chip c3
```

## Contributing

Keep device code MicroPython-compatible and allocations bounded. Host research belongs under `tools/`; shared detector behavior and serialized messages must remain aligned with C++. Follow the [contributing guide](../../../CONTRIBUTING.md) for review and full coverage checks, and preserve the licensing notices described in the [licensing terms](../../../LICENSING.md).
