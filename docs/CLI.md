# Repository CLI

This reference lists the repository commands. If you have not chosen a frontend yet, start with the [setup guide](SETUP.md). Configuration and device-specific troubleshooting are in each frontend guide.

The tables below are summaries. For the exact current flags, run `./espectre --help` or `./espectre <namespace> --help`.

## Launchers

| Host | Launcher |
|------|----------|
| macOS/Linux | `./espectre` |
| Windows PowerShell/CMD | `.\espectre.cmd` |

Run the CLI from the repository root. The examples below use `./espectre`; on Windows, use `.\espectre.cmd` instead.

## Local build prerequisites

Create the repository environment with Python `3.14`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the same install command.

Native, Matter, and Micro-ESPectre builds need ESP-IDF. The CLI looks for it in this order:

1. An active `IDF_PATH` environment.
2. A standard local ESP-IDF installation.
3. The ESP-IDF toolchain already installed by ESPHome.
4. `idf.py` on `PATH`.
5. The pinned ESP-IDF Docker image, if Docker is running.

For `micro build --backend auto`, the CLI skips local installations whose version is missing or differs from the required ESP-IDF release. It checks each `idf.py` on `PATH` in order until it finds a compatible release. If none is available, it tries Docker. With `--backend local`, the CLI reports a version mismatch on the selected installation.

```bash
./espectre native build --chip c3
```

About Docker:

- A cached image is used without asking. A missing image is downloaded only after you confirm; in scripts, pass `--pull missing`.
- If Docker is installed but stopped, the CLI asks you to start it.
- Docker only compiles. Flashing always uses the serial port on your computer.

Use `--backend local` or `--backend docker` to force one option, and `./espectre doctor` to check the local ESP-IDF setup. If you have neither, install Docker, build any ESPHome configuration once (which installs a toolchain), or install ESP-IDF `6.1.1` for Native, Matter, and Micro-ESPectre, following the official [ESP-IDF Get Started](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/index.html) guide.

ESPHome commands always use ESPHome's own ESP-IDF toolchain, never PlatformIO.

### Building against an SDK bundle

By default, builds use the SDK in your checkout. To build against an extracted SDK bundle instead, set `ESPECTRE_SDK_ROOT` to the absolute path of its `src/cpp` directory:

```bash
ESPECTRE_SDK_ROOT=/path/to/extracted-sdk/src/cpp ./espectre native build --chip c3
ESPECTRE_SDK_ROOT=/path/to/extracted-sdk/src/cpp ./espectre matter build --chip c3
ESPECTRE_SDK_ROOT=/path/to/extracted-sdk/src/cpp ./espectre esphome build --chip c3
ESPECTRE_SDK_ROOT=/path/to/extracted-sdk/src/cpp ./espectre micro build --chip c3
```

This checks that the firmware builds with the published SDK alone. Changing or unsetting the variable reconfigures the build. Docker builds mount the bundle read-only. The firmware version still comes from your checkout. See the [frontend layer](ARCHITECTURE.md#srccppfrontend) for the source boundaries.

Native builds with SDK 3.2.3 support catalog updates. Use the SDK from this checkout for C5 presence and breathing, the shared loop budget, and Wi-Fi band selection. Local OTA uploads require an SDK with a Direct HTTP upload handler. Check `ota.local_upload` on the running device before using [Native OTA](#native-ota).

### Optional compiler cache

`ccache` speeds up repeated builds, especially Matter. Local builds use it automatically when it is on `PATH`; Docker builds always have a cache.

Install it for local builds:

- macOS: `brew install ccache`
- Debian or Ubuntu: `sudo apt update && sudo apt install ccache` (other distributions: the `ccache` package)
- Windows: included with the official ESP-IDF Tools installer. Otherwise, use the [official release](https://ccache.dev/download.html) or `choco install ccache`.

Check it with `ccache --version`. When active, `build` and `doctor` print `Compiler cache: ccache`. To turn it off for one shell, set `IDF_CCACHE_ENABLE=0` (PowerShell: `$env:IDF_CCACHE_ENABLE = "0"`).

### Generated files and caches

Generated files live under `.cache/`:

| Directory | Contents |
|-----------|----------|
| `firmware/`, `sdk/` | Distribution files |
| `reports/` | Audit and coverage reports |
| `build/` | Docker toolchain homes |
| `parquet/`, `ruff/`, `pytest/` | Reusable caches |

The virtual environment is `.venv/`, and each frontend keeps its own build directories. Set `ESPECTRE_PARQUET_CACHE_DIR` to keep [derived replay and training results](../tools/README.md#cache-maintenance) on another disk. The Hugging Face download cache has a separate location, controlled by `HF_HUB_CACHE`.

## Command map

| Namespace | Purpose |
|-----------|---------|
| `esphome` | Build, flash, validate, or monitor the ESPHome frontend |
| `native` | Build, flash, or [upload signed Native firmware](#native-ota) |
| `matter` | Build, flash, or read the pairing codes of the Matter frontend |
| [`micro`](../src/python/micro_espectre/README.md#commands) | Build, flash, deploy, run, and verify Micro-ESPectre |
| `monitor` | Show serial logs, reconnecting automatically |
| `devices` | Find ESPectre devices on the local network |
| `provision` | Set up Wi-Fi on Native or ESPHome over USB (Improv Serial) |
| `direct` | Send one Direct HTTP request to a device |
| `collect` | Watch live CSI or record a dataset |
| `doctor` | Check the local ESP-IDF environment |
| `mqtt` | Open the interactive MQTT shell |
| `version` | Show the CLI version |
| `about` | Show project and CLI information |

## Serial port selection

Commands that use a serial port (`flash`, `monitor`, `provision`, `matter qr`) pick it the same way:

- `--chip` filters out incompatible USB product IDs and console types. A serial bridge or a shared USB product ID may not identify a specific chip. Flash commands require `--chip`, and esptool also checks the chip while flashing.
- If a board exposes both a native USB port and a UART bridge, the native USB port is preferred.
- If several ports still match, the CLI asks you to choose. It never opens or resets a port just to identify it.
- `--port` selects one port explicitly; an incompatible port is rejected.

After a flash or reset, the USB port can briefly disappear. With `--chip c3`, `c5`, `c6`, `s2`, or `s3`, the `provision`, `micro deploy`, `micro run`, and `micro verify` commands wait up to 10 seconds for the chip's native USB console. Each scan uses the port names and USB metadata from the same enumeration. Specify `--port` to wait only for that port and use it as soon as it appears.

Micro-ESPectre can fall back to a compatible UART bridge after 10 seconds. For `provision --frontend esphome`, the CLI accepts an available UART bridge after 10 seconds or half of `--timeout`, whichever comes first. If no compatible port has appeared, the CLI continues searching until the 10-second limit or the overall timeout.

ESP32-S2 boards using USB CDC must already be in download mode to flash.

## Frontend workflow commands

### `esphome`

| Command | Purpose |
|---------|---------|
| `build` | Build the firmware |
| `flash` | Flash the firmware |
| `config` | Validate and show the configuration |
| `monitor` | Show logs |

Common flags are `--chip`, `--config`, and `--device`. By default, the CLI selects the example for your chip and passes `-s component_source local` to ESPHome. The default chip examples use this substitution to load the `espectre_direct` add-on and SDK from your checkout. The `espectre` component comes from ESPHome.

With `--config`, the CLI passes the same substitution to your YAML. It only affects files that use it. The [XIAO and NM-CYD-C5 examples](../src/cpp/frontend/esphome/README.md#example-configurations) work without the Direct add-on. Check the component source and Wi-Fi settings before sharing the firmware. Credentials supplied through YAML or `!secret` can be embedded in the image.

Use the same `--config` for `build` and serial `flash`. If the CLI cannot identify the image for that YAML, rebuild it before flashing. This also applies when two profiles target the same chip, such as the standard ESP32-C6 and XIAO ESP32-C6 examples.

By default, custom profiles use separate directories under `.esphome/build-by-config/` keyed by the full filename. For example, `room.yaml` and `room.yml` can use the same node name. If an older image could belong to either profile, rebuild the selected file before flashing over serial. Run `./espectre esphome build --config room.yaml --json` to build that profile and print the image path.

If you set `esphome.build_path` in your YAML, give each profile its own directory. ESPHome resolves relative paths under `.esphome/` by default. For `build --json` and serial `flash`, the CLI resolves the directory and node name from the selected profile and its local packages, then checks them against the build metadata. It refuses to use an image shared by multiple profiles.

- `build --clean` runs `esphome clean` first; `--clean-all` runs `esphome clean-all`.
- `flash --erase` erases all flash before a serial upload. It does not work over the network.
- `flash --firmware <path>` uploads a prebuilt image instead of the last build: a factory image over serial, or an OTA image to a hostname or IP.
- `build --json` prints a final JSON object with the frontend, chip, image path, size, and SHA-256.

```bash
./espectre esphome flash --chip c6 --device espectre-<mac-suffix>.local --firmware espectre-esphome-3.2.0-esp32c6-ota.bin
```

### `native` and `matter`

| Command | Purpose |
|---------|---------|
| `build` | Build the firmware for one chip |
| `flash` | Flash the last successful build over serial |
| [`ota`](#native-ota) | Install a signed application over Direct HTTP (Native only) |

`build` flags:

- `--clean`: delete the build directory for this chip (for example `build-esp32c3`).
- `--clean-all`: delete all build directories, flash images, `sdkconfig`, and `dependencies.lock`.
- `--backend auto|local|docker`: pick where to build. `auto` (default) uses local ESP-IDF when available, otherwise Docker.
- `--pull ask|missing|never`: what to do when the Docker image is missing. The default `ask` prompts; scripts should use `missing` or `never`.
- `--json`: print the same final JSON object as ESPHome.

Each chip has its own build directory and `sdkconfig`, so building one chip never touches another. Docker builds use separate directories (such as `build-esp32c3-docker`).

A successful build copies its flash files to `build-flash-<chip>`. `flash --chip <chip>` always flashes the last successful build from there, local or Docker, and a failed build never replaces it. `flash` does not need ESP-IDF or Docker. If there is nothing to flash, it tells you to run `build` first. `ESPECTRE_IDF_BUILD_DIR` overrides the build directory.

`flash --erase` erases the whole flash first. On Matter this also deletes the pairing identity, so the device creates new pairing codes on the next boot.

Matter also has:

| Command | Purpose |
|---------|---------|
| `qr` | Restart the device and print its QR payload and manual pairing code |

`qr` requires `--chip`. Add `--no-reset` to read without restarting. When the CLI detects native USB Serial/JTAG, `matter qr` and `matter flash` open the serial port before pulsing RTS to capture both codes on the first boot. On other connections, the CLI waits for the port to return after reset.

If the CLI cannot reopen the USB Serial/JTAG port after flashing, the board may still be in the bootloader. Close any serial monitor and run `matter qr` with the same chip and port to start the firmware and read the codes.

The CLI waits up to 20 seconds for both complete lines. Use `matter qr --timeout <seconds>` to change the timeout when retrieving the codes. `matter qr --json` and `matter flash --json` print the port, chip, QR payload, and pairing code for other tools. Treat these codes as secrets.

Examples:

```bash
./espectre native build --chip c3
./espectre native build --chip c3 --backend docker
./espectre native build --chip c3 --clean
./espectre native build --chip c3 --clean-all
./espectre native flash --chip c5
./espectre esphome build --chip c3 --clean
./espectre esphome build --chip c3 --clean-all
./espectre matter build --chip c6
./espectre matter flash --chip c6 --port /dev/cu.usbmodemXXXX
./espectre matter qr --chip c6 --port /dev/cu.usbmodemXXXX
```

#### `native ota`

Use an explicit hostname or IPv4 address on a trusted LAN. Direct HTTP defaults to port `62587`. Replace the address and filename below with your target and the signed Native OTA application for its chip. See [setting up local uploads](../src/cpp/frontend/native/README.md#local-ota-uploads) if the running firmware lacks this feature.

```bash
./espectre direct get ota --endpoint http://192.168.1.50:62587
./espectre native ota --target 192.168.1.50 --firmware ./espectre-native-ci-esp32c5-ota.bin
```

- `--target` accepts `host` or `host:port`. The CLI resolves the address once and uses it throughout the update.
- `--firmware` selects a local application-only `.bin` file. The CLI checks the chip, Native project, and signature against the repository's enrolled public keys before sending the image.
- Review the device ID and version change, then confirm installation and reboot. Scripts must pass `--yes` to skip the prompt.

The CLI requires `ota.local_upload` to be true, no active OTA job, and no raw CSI collection. The device enforces a strictly newer firmware version. The CLI sends [one binary PUT](API.md#local-ota-upload) and, after HTTP `202`, polls for up to 90 seconds to confirm the same device is running the expected version. The CLI never repeats the upload automatically. If confirmation fails, use `./espectre devices --frontend native` to locate the device and check its ID and version before trying again.

## Device and host commands

### `monitor`

`monitor` shows the serial logs. Flags: `--port`, `--chip`, `--frontend`, `--baud`, `--raw`, and `--reset`. Ports are chosen as described in [serial port selection](#serial-port-selection).

By default it attaches without restarting the device. `--reset` restarts it first and requires `--chip`. On USB CDC consoles, such as ESP32-S2, reset the board by hand instead. On POSIX systems, `monitor` and `provision` clear the terminal's hangup-on-close flag for Native and ESPHome USB CDC consoles to prevent an unintended restart when the port closes.

```bash
./espectre monitor --chip c3 --frontend native --port /dev/cu.usbmodemXXXX
./espectre monitor --chip c3 --frontend native --port /dev/cu.usbmodemXXXX --reset
```

### `devices`

`devices` searches the network for `_espectre._tcp.local.` and lists each device's frontend, ID, name, chip, IP, and Direct address. It ignores other services such as ESPHome's or Matter's. See [DNS-SD and mDNS](DISCOVERY.md#dns-sd-and-mdns) for the record format.

| Flag | Purpose |
|------|---------|
| `--frontend native\|esphome\|matter\|micro` | Only list one frontend |
| `--chip esp32\|c3\|s2\|s3\|c5\|c6` | Only list one chip family |
| `--timeout <seconds>` | How long to search; the default is 6 seconds |
| `--json` | Print JSON for scripts |

```bash
./espectre devices
./espectre devices --frontend native
./espectre devices --frontend matter --timeout 5
./espectre devices --frontend matter --chip s3 --json
```

The search always runs for the full timeout, so slower devices have time to answer. A shorter timeout may miss devices. Your computer and the devices must be on the same mDNS network: VLANs, client isolation, and multicast filtering can hide them. If a device does not show up, use its IP, its `.local` name, or Improv Serial; see [client validation and fallback](DISCOVERY.md#client-validation-and-fallback).

### `provision`

`provision` sets up Wi-Fi on a new Native or ESPHome device over USB, using Improv Serial. It accepts `--chip`, `--frontend`, and `--port` like `monitor`.

```bash
ESPECTRE_WIFI_PASSWORD='secret' ./espectre provision --chip c3 --frontend native --port /dev/cu.usbmodemXXXX --ssid MyNetwork
```

The password comes from `ESPECTRE_WIFI_PASSWORD`, from the variable named by `--password-env`, or from a hidden prompt. It is never accepted on the command line or printed. `--timeout` takes a positive, finite number of seconds (default 120). Port selection, password entry, and the Improv exchange share this time limit. Interactive prompts stay open until you respond. If the time limit has elapsed by then, the CLI stops before sending the credentials. Each serial read and write uses at most the remaining budget, and confirmations received after the deadline are ignored. `--json` prints the port, device address, and result for other tools.

The CLI waits for the settings reply or a transition from provisioning to provisioned after sending the credentials. If both forms of confirmation are lost, the command times out. After confirmation, a missing or unusable address or a USB disconnect while reading the address yields `endpoint: null`. Run `./espectre devices` to find the device. An explicit Improv error still fails the command.

When reprovisioning a device that is already online, older Native firmware can report the previous connection if the CLI polls during verification. This can make the CLI report success with the previous address. The updated Native firmware reports `provisioning` until verification or rollback finishes.

### `direct`

`direct` sends one request to a device. Give an HTTP verb and a resource, then either `--endpoint` with the device URL or `--frontend` (optionally with `--chip`) to find it. If several devices match, the CLI asks which one. Before changing a discovered device, the CLI checks that `GET /device` returns the selected ID. If the check fails, run discovery again.

```bash
./espectre direct get health --frontend native
./espectre direct get diagnostics --endpoint http://espectre-0123456789abcdef.local
./espectre direct get diagnostics --data '{"fields":["traffic_tx_pps","csi_hw_error_total"]}' --endpoint http://espectre-0123456789abcdef.local
./espectre direct get diagnostics --data '{"fields":[]}' --endpoint http://espectre-0123456789abcdef.local
./espectre direct patch sensing --frontend esphome --data '{"detector":"high_accuracy"}'
./espectre direct post sensing/calibrations --frontend matter --chip s3
```

The CLI sends `Origin: https://test.espectre.dev`, which firmware allows by default. Use `--origin` only for another origin the firmware already accepts. Requests are limited to 2,048 bytes and responses to 8,192 bytes, and responses are checked against the [API reference](API.md).

#### Access-point selection

```bash
./espectre direct post wifi/scans  # start an access-point scan
./espectre direct get wifi/access-points  # list BSSID, channel, and RSSI
./espectre direct put wifi/bssid --data '{"bssid":"AA:BB:CC:DD:EE:FF"}'  # pin one AP
```

Wait a few seconds after starting the scan before reading the results. The device reconnects after you pin or clear an access point.

To go back to automatic selection, keeping the SSID and password, run the command below or choose automatic selection in Device settings. Do this also after replacing or removing a pinned access point.

```bash
./espectre direct delete wifi/bssid
```

See [Wi-Fi scan and BSSID selection](API.md#wi-fi-scan-and-bssid-selection) for the requests and responses.

### `collect`

`collect` receives raw CSI over HTTP by default. A device that advertises `csi.usb_serial_jtag` can send the same records over its native USB Serial/JTAG port. The device must stay reachable over Wi-Fi because Direct HTTP opens and closes both kinds of session. See the [Native firmware setup and compatibility table](../src/cpp/frontend/native/README.md#binary-csi-over-usb).

- **Live view** shows the default V8 stream without saving it when you omit `--label`.
- **Recording** saves one V8 Parquet file per device when you supply `--label`.
- **Driver capture** uses `--record-version 9` to save [private V9 recordings](ML_DATA_COLLECTION.md#private-v9-recordings) without a dataset label or detector readiness check.
- **Inventory** uses `--info` to list the recordings in `data/recordings.json`, one table per environment, without touching any device.

Every V8 and V9 recording uses [pseudonymous device IDs and relative clocks](ML_DATA_COLLECTION.md#data-privacy) over HTTP and USB. No flag is needed. Use neutral labels and directory names. The terminal can still show real device IDs and addresses during discovery and collection.

On a fresh checkout, [download the motion dataset](../tools/README.md#motion-dataset) before saving your first labelled recording. The installer and the collector share a local catalog. The installer stops if it finds a different catalog or a modified recording.

On macOS, `collect` checks the selected receiver’s USB configuration before opening the stream. If the configuration request stalls after a board reset, it verifies the receiver’s identity and asks macOS to enumerate that USB device again. It waits up to three seconds for the same receiver to return on the same physical port, even if macOS assigns it a new serial device path.

| Flag | Purpose |
|------|---------|
| `--target` | Device IP, hostname, Direct address, or device ID; omit it to search the network |
| `--transport` | CSI output, `http` (default) or `usb` |
| `--record-version` | Normalized CSI (`8`, default) or original driver payloads (`9`, requires advertised support) |
| `--output-dir` | New directory for V9 recordings. Defaults to a new directory under `.tmp/experiments/`. |
| `--chunk-seconds` | Rotate V9 Parquet files after this many seconds (default 300). |
| `--preserve-traffic` | V9 only. Keep the current traffic mode, such as `wifi_raw`, and skip host UDP. Mutually exclusive with `--no-udp`. |
| `--no-udp` | Use an external peer as the traffic source and skip the host UDP sender. Set `--pps` to the expected peer rate. |
| `--usb-port` | Native Serial/JTAG port, required with `--transport usb` |
| `--frontend` | Only consider `native`, `esphome`, or `matter` devices when searching |
| `--source-ip` | Local unicast IPv4 address for the host UDP sender. Omit it for automatic interface selection. The CLI rejects `0.0.0.0` before changing the device’s traffic mode and ignores this option with `--no-udp`. |
| `--duration` | Stop after N seconds |
| `--label` | Use 1–64 ASCII letters, digits, `_`, or `-`, starting with a letter or digit. Choose [`mixed`](ML_DATA_COLLECTION.md#labels) for recordings with changing activity. The collector excludes them from motion training |
| `--contributor`, `--description` | Accepted for compatibility with V8 scripts. The CLI discards both values before saving |
| `--start-delay` | Wait N seconds before starting; requires `--duration` |
| `--pps` | Target host UDP sends per second (default 100), or expected peer rate with `--no-udp`. Stored as the requested rate. |
| `--detector` | `lightweight` or `high_accuracy` for the readiness check; a comma-separated list compares both in live view |
| `--ready-stable-seconds` | How long the detector must stay idle before recording starts; `0` disables the check |

```bash
./espectre collect --target 192.168.1.51 --pps 100
./espectre collect --target 192.168.1.51 --transport usb --usb-port /dev/cu.usbmodemXXXX --pps 100 --duration 60
./espectre collect --target 192.168.1.51 --no-udp --pps 100 --duration 60
```

For a second ESPectre board as the traffic source, choose a sender whose firmware offers `wifi_raw` and a configurable destination MAC. Set its mode to `wifi_raw`, enter the receiver’s Wi-Fi station MAC, and put both boards on the same Wi-Fi channel. For an ESP32-C5/C6 pair, use the C5 as the sender and the C6 as the receiver. Micro-ESPectre firmware lacks the peer transmit mode. See [two-device sensing](CSI.md#two-device-sensing) for compatible capture settings.

Run `collect` against the receiver with `--no-udp` and set `--pps` to the sender’s rate. Add `--transport usb --usb-port PORT` to read the receiver’s CSI over USB.

**Saving original driver bytes.** The CLI checks [V9 support](API.md#csi-collection) before changing traffic mode. V9 keeps the device's capture precision. These examples record opposite directions of an existing peer link. Replace the addresses and run in separate terminals for simultaneous capture.

```bash
./espectre collect --target 192.168.1.51 --record-version 9 --no-udp --duration 60 --output-dir .tmp/experiments/receiver
./espectre collect --target 192.168.1.52 --record-version 9 --preserve-traffic --duration 60 --output-dir .tmp/experiments/sender
```

Use `--preserve-traffic` on the sender so that it keeps transmitting. With `--no-udp` the receiver stays in `external` mode after collection. Omit both flags to send host UDP markers. Only the host sender accepts `--source-ip` in V9.

For [experimental HT40](CSI.md#experimental-ht40), send unicast UDP markers through the associated access point. Check that the receiver reports `csi_profile=ht40`. Selecting V9 saves the original HT40 estimates over HTTP or supported USB. The default V8 stream contains the averaged grid. Both versions retain the 40 MHz width.

V9 opens the stream without waiting for accepted CSI or detector readiness. Its duration starts when the stream opens. The CLI writes each delivered record, rotates files on packet arrival, and saves counts in `summary.json`. A run with zero records fails. Use Ctrl+C to close the active file early. V9 excludes `--info`, dataset labels, contributor and description fields, and detector options.

For host-generated UDP traffic, see the [Native CSI throughput at 100 UDP markers/s and measured rates around 1% device drops](CSI.md#measured-csi-capture-throughput).

**Choosing the device.** Without `--target`, the CLI searches for 6 seconds like `devices`. It selects a single result automatically, prompts you to choose among several, and suggests `--target` if it finds none. A full HTTP endpoint with an explicit port skips discovery. For a host or IP without a port, the CLI checks discovery for the advertised endpoint and falls back to the default Direct port. Control requests and CSI collection use the same resolved IP address and port.

A device ID selects its matching discovery record. For any discovered device, the CLI checks the ID before switching to external traffic and again when opening the session. If the device or its CSI records report a different ID, collection stops.

**How V8 collection works**

1. The device is switched to `external` traffic mode. It stays in that mode afterwards.
2. A separate process sends UDP markers on a monotonic schedule at `--pps`. The CLI polls `diagnostics.csi_accepted_total`. It opens `GET /csi` once the device accepts two new CSI records. This leaves sensing active while the radio recovers after switching traffic modes. The startup timeout is 20 seconds. On older Native firmware, the CLI waits for an updated diagnostic sample with a positive accepted rate. With `--no-udp`, start the peer before running the command.
3. The device queues accepted CSI and sends queued records in order. A full queue drops incoming records and increments the device drop counter.
4. When recording, the CLI waits until the selected detector is ready and has stayed idle for `--ready-stable-seconds`. Lightweight calibrates first; High Accuracy fills its feature window.
5. The CLI reports decoded CSI/s and the increase in device drops between the first and last decoded records. With the host sender it also reports successful UDP sends/s and send errors. Closing the HTTP connection ends collection.

`--duration` counts from the first packet in live view, or from the start of recording. It is checked even if packets stop arriving, normally with up to one second of delay. With `--start-delay`, the CLI waits before starting everything.

On HTTP, when the stream closes or after eight seconds without data, the CLI reads `diagnostics.raw_csi`. If the device reports that collection has ended, the CLI stops with an error and reports the send-backpressure and drop counters. A closed stream with unavailable diagnostics stops with a stream error. An active session may remain empty when the device rejects all CSI; unavailable diagnostics do not establish that the session has ended. Idle checks repeat while the stream is open. Either diagnostics read can add up to two seconds to a duration check. On USB, eight seconds without a complete record from the negotiated session ends collection with a timeout. Check that the selected port belongs to the target device.

**Saving labelled V8 recordings.** The collector writes `data/<label>/*.parquet`. Concurrent collectors take turns updating `data/recordings.json`. All files in a capture are registered together. If saving fails, the CLI removes that capture's new files and keeps the previous catalog. Keep both the recordings and the catalog out of Git. Review the [privacy guidance](ML_DATA_COLLECTION.md#data-privacy) before sharing any data.

After saving, each file is checked for integrity, signal quality, occupancy, and continuity. Occupancy below 85% of full detector windows gives a warning, and below 70% fails. A failed file is kept for diagnosis, but `collect` exits with an error. Each file records the receiver pseudonym, chip, frontend, transport, requested and measured rates, and format versions.

Terms in the output:

- **Delivered rate:** CSI records received per second.
- **Admitted rate:** records that fill a detector slot.
- **Excess:** extra records in an already filled slot; they do not improve occupancy.
- **Backpressure:** the device cannot send records as fast as it produces them.
- **Queue drop:** a record lost because the device’s raw CSI queue was full. Read `csi.queue_depth` and `csi.batch_records` from the device capabilities to see its limits.

Compare the requested `--pps`, successful host UDP sends/s, and CSI/s decoded on the host. A successful UDP send only counts a datagram accepted by the host socket. Device drops count losses after a frame reaches the raw collection path. Radio losses and frames rejected during capture can also lower the delivered rate. Only the live detector view applies slot sampling.

```bash
./espectre devices --frontend native
./espectre collect --target 192.168.1.50 --pps 120
./espectre collect --frontend esphome --pps 120
./espectre collect --label wave --duration 45 --target espectre-0123456789abcdef.local
./espectre collect --label wave --duration 45 --start-delay 15 --target http://192.168.1.50
./espectre collect --info
```

### `mqtt`

`mqtt` opens an interactive shell for ESPectre devices on an MQTT broker.

| Flag | Default |
|------|---------|
| `--broker` | `homeassistant.local` or `MQTT_BROKER` |
| `--port-mqtt` | `1883` or `MQTT_PORT` |
| `--topic-prefix` | `espectre/v1/devices` or `MQTT_TOPIC_PREFIX` |
| `--device-id` | The device to use; without it, the shell searches |
| `--username` | `mqtt` or `MQTT_USERNAME` |
| `--password` | `mqtt` or `MQTT_PASSWORD` |

```bash
./espectre mqtt
./espectre mqtt --device-id 3cf79180d3a0aca4
./espectre mqtt --broker 192.168.1.20 --device-id native-lab
```

Without `--device-id`, the shell listens briefly on `espectre/v1/devices/+/device` and `+/health`, lists the devices it sees, and lets you pick one or type an ID.

Commands go to the device's `commands/request` topic and results come back on `commands/result`. The shell also shows the retained `capabilities`, `device`, `health`, `sensing`, `wifi`, and `ota` topics as YAML. Help and tab completion come from the device's `capabilities`. Besides device commands, the shell has only `help`, `about`, `clear`, and `exit`.

- Change settings with `update_sensing`, for example `update_sensing threshold=0.35 motion_on_hits=4 motion_off_hits=3`.
- `read_diagnostics` returns all values; use `read_diagnostics fields=traffic_tx_pps,csi_hw_error_total` for some, or `fields=[]` for the list.
- `check_ota` and `start_ota` accept `channel=release|preview|develop`. Without it, the device uses its built-in default.
- Results are marked `✓` or `✗ code: reason`.

The built-in OTA default comes from `native build --ota-channel release|preview|develop`, or the `NATIVE_OTA_CHANNEL` variable; it is `release` otherwise.

Browser tools such as Flash, Device settings, Motion detection, and Theremin are on [espectre.dev](https://espectre.dev).

## Utility commands

| Command | Purpose |
|---------|---------|
| `./espectre doctor` | Check the ESP-IDF environment used by the CLI |
| `./espectre version` | Show the CLI version |
| `./espectre about` | Show project and CLI information |

## Related documents

- [Setup guide](SETUP.md): installation and choosing a frontend
- Frontend guides: [ESPHome](../src/cpp/frontend/esphome/README.md), [Native](../src/cpp/frontend/native/README.md), [Matter](../src/cpp/frontend/matter/README.md), and [Micro-ESPectre](../src/python/micro_espectre/README.md)
