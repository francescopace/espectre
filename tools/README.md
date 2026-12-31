# Analysis and benchmark tools

This directory holds the Python tools that run on your computer: CSI inspection, dataset validation, detector research, model training, and firmware benchmarks. It is for contributors. To collect data, start with the [data collection guide](../docs/ML_DATA_COLLECTION.md); for the detector concepts, see the [algorithms reference](../docs/ALGORITHMS.md).

Run the tools from the repository root, inside the virtual environment. `python tools/<tool>.py --help` lists every option; this page explains which tool to use and the main workflows.

## Common terms

- **CSI:** channel state information, the per-packet Wi-Fi measurement the detectors use.
- **Replay:** running recorded CSI through the same feature and detector code as the device. Replays, training rows, collection gates, and reports use the firmware's Hampel and low-pass defaults from `tools/lib/runtime_policy.py`, not the Micro-ESPectre `config.py`.
- **Candidate:** a feature, model, or detector setting under research, not in production.
- **Gate:** a check that must pass before model or detector files can change.
- **OOF:** out-of-fold metrics, computed on data the model was not trained on.

## Prerequisites

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use Python `3.14`. For training and ML analysis, also run `python -m pip install -r requirements-ml.txt` (use the same command to upgrade, so NumPy, Numba, SHAP, and PyTorch stay compatible).

The tools work with every supported chip. If a chip has no dataset or hardware report yet, that does not mean it is unsupported.

For a standalone [presence replay](#frozen-c5-replay), install `requirements-presence.txt`.

## Motion dataset

On a fresh checkout, download the [motion dataset](https://huggingface.co/datasets/espectre-dev/motion) before collecting labelled data, training, running dataset tests, or generating reports. Run this command from the repository root with the virtual environment active.

```bash
python -m tools.lib.motion_dataset
```

The [motion installer](lib/motion_dataset.py) pins the Hub revision and verifies the SHA-256 manifest, the `recordings.parquet` index, and each capture. It places the packet tables in `data/empty/`, `data/static_presence/`, and `data/motion/`, then writes the local catalog to `data/recordings.json`. These files stay outside Git. The [collector](../docs/ML_DATA_COLLECTION.md#quick-start) adds new captures to the same directories and catalog.

The installer and CI download the public snapshot without a Hugging Face account or token. You can run local tests and training offline once the files are in place. Python reads the Parquet files with PyArrow. The C++ host tests read them directly with Carquet 0.9.0, which CMake sets up for the test build. The first dependency installation and CMake configuration may need network access.

To install from an existing Hugging Face cache, set `HF_HUB_OFFLINE=1`. To install from an offline copy of the exact snapshot, supply its root directory.

```bash
python -m tools.lib.motion_dataset --dataset-dir /path/to/motion-snapshot
```

The snapshot must contain `SHA256SUMS`, `recordings.parquet`, and the complete `captures/` tree. The installer refuses to overwrite a different catalog or a changed capture. If you have local additions, back up the catalog and its recordings together. Use a fresh checkout when you need the exact published dataset alongside a private collection.

## Raw V9 datasets

Use [motion](https://huggingface.co/datasets/espectre-dev/motion/tree/main/v9) for the two guided C6 trials and [presence](https://huggingface.co/datasets/espectre-dev/presence/tree/main/v9) for the four longer trials. These opt-in catalogs have separate pins. They leave the default detector inputs, training pairs, and C5 replay groups unchanged. Download and verify either supplement anonymously from the repository root.

```bash
python -m tools.lib.v9_dataset motion
python -m tools.lib.v9_dataset presence
```

Use `HF_HUB_OFFLINE=1` with a populated cache or add `--dataset-dir PATH` for a local dataset root containing `v9/`. Verification checks the manifest, file hashes, packet counts, ordered payload digest, annotation bounds, and recorded profiles. To fetch one recording and read the complete estimates in driver order, select its dataset and session together.

```python
from tools.lib.csi_io import decode_v9, iter_v9_packets
from tools.lib.v9_dataset import V9Dataset

trial = next(V9Dataset("motion").recordings(sessions={"session-02"}))
for packet in iter_v9_packets(trial["path"]):
    estimates = [decode_v9(packet, i) for i in range(packet.v9.estimate_count)]
```

Use the original Parquet files for the V9 reader. Rewriting them with a generic table library can strip the schema metadata. `packet.raw_payload` includes trailing bytes. The decoder uses the recorded layout, packing, and estimate boundaries for 8-bit and 12-bit LLTF, HT20, VHT20, HE20 SU, and HT40 where supported. The six published trials contain HT20 and HT40 STBC only.

Match `trial["annotations"]` and `trial["exclusions"]` to inclusive `raw_stream_sequence` ranges. For these trials, annotation time is `device_ticks_us - 1 + trial["first_sample_us"]`. The host receipt clock starts at zero. Keep the published Wi-Fi RX timestamps when evaluating High Accuracy. The first reading preserves the position within an 80 ms feature bin. Use the [paired comparison protocol](../docs/ML_DATA_COLLECTION.md#paired-stbc-replay) to apply the same exclusions to all methods. Sessions 03 and 04 in the presence supplement have unknown occupancy throughout.

## Tool index

| Tool | Use it when you need to |
|---|---|
| `analyze_raw_data.py` | inspect registered CSI pairs and basic signal quality |
| `analyze_system_tuning.py` | grid-search Lightweight parameters on the fixed production band |
| `compare_detection_methods.py` | compare RSSI, Lightweight, and ML behavior on recorded data |
| `compare_chips.py` | compare CSI characteristics across available chip datasets |
| `plot_constellation.py` | visualize I/Q samples by subcarrier |
| `plot_heatmap.py` | render time-by-subcarrier CSI amplitude heatmaps |
| `validate_dataset_quality.py` | validate metadata, files, signal quality, pair consistency, and training readiness |
| `train_ml_model.py` | train, evaluate, and conditionally export the production ML model |
| `generate_performance_report.py` | regenerate the aggregate detector performance report and run its parity checks |
| `benchmark_firmware.py` | build, flash, monitor, and report representative live firmware cases |
| `emulator/emulator_csi_replay.py` | compare timestamped UART replay on Native and ESPHome firmware with the Python detector |
| `analyze_seed_dispersion.py` | measure replay-metric variation across training seeds |
| `compare_reserved_selection.py` | compare one candidate on reserved selection roles with an explicit seed |
| `benchmark_subcarrier_aggregation.py` | evaluate adjacent-subcarrier aggregation as a host-side experiment |
| `sweep_occupancy_floor.py` | replay reserved pairs while thinning admitted CSI; `--always-evaluate` keeps occupancy holes scored |
| `benchmark_lightweight_candidate_pairs.py` | screen Lightweight features and combinations without threshold coupling |
| `analyze_stationary_presence.py` | measure threshold-free false and missed presence on same-session empty and still-presence pairs (R0) |
| `analyze_presence_phase.py` | test relative phase, complex ratios, and adaptive fusion against amplitude controls on HT20 recordings |
| `analyze_presence_motion.py` | compare periodicity and weak motion, replay the [frozen C5 candidate](#frozen-c5-replay), or check [B/BOTH with Clocked](#clocked-c5-replay) |
| `test/cpp/support/benchmark_lightweight_iqr_resources.cpp` | compare host C++ RAM and hot-path cost for the normal- and aggregated-IQR Lightweight finalists |
| `test/cpp/support/benchmark_detector_resources.cpp` | measure current production Lightweight and High Accuracy host memory, packet cost, inference latency, and nominal CPU load |
| `replay_lightweight_candidates.py` | fit and replay research-only Lightweight candidates end to end |
| `fit_lightweight_detector.py` | fit production Lightweight coefficients and optionally apply an approved result |
| `prune_parquet_cache.py` | remove cached analysis artifacts whose sources or implementation dependencies are no longer current |
| `home_assistant_addon/espectre_traffic_generator.py` | send phase-paced unicast or multicast UDP traffic to devices in `traffic_generator_mode: external`; configurable DSCP and multicast TTL default to 46 and 8; shared by the CLI and Home Assistant add-on |
| `home_assistant_addon/` | Home Assistant OS manager for sensing paths, live diagnostics, and external traffic |
| `traffic_generator_docker/` | standalone Docker image with a web UI that runs the same generator without Home Assistant OS |

## ESPectre Manager for Home Assistant

The add-on manages sensing paths, creates sensor dashboards, and runs the external traffic generator on 64-bit Home Assistant OS. See the [add-on documentation](home_assistant_addon/DOCS.md) for installation and configuration. Elsewhere, use the [Docker image](traffic_generator_docker/README.md).

To change the dashboard layout, edit [home-assistant-dashboard.yaml](home_assistant_addon/home-assistant-dashboard.yaml). This file also serves as the [manual template](https://espectre.dev/guides/home-assistant/#ha-manual). Source checkouts read it with PyYAML. When you rebuild the app, Docker generates `/dashboard.json` from the YAML and copies only the JSON into the final image. To test the build locally, run `docker build -t espectre-manager tools/home_assistant_addon` from the repository root. Existing Home Assistant dashboards keep their saved layout.

## Measuring CSI capture throughput

For USB capture, follow the [Native USB setup](../src/cpp/frontend/native/README.md#binary-csi-over-usb) and confirm that the receiver reports `csi.usb_serial_jtag: true`. For the original ESP32, use HTTP.

Substitute the receiver’s IP and, for USB, its native USB Serial/JTAG port. The host sends the UDP markers in both commands.

```bash
./espectre collect --target 192.168.1.51 --transport usb --usb-port /dev/cu.usbmodemXXXX --pps 3500 --duration 60
./espectre collect --target 192.168.1.51 --transport http --pps 3500 --duration 60
```

See the [measured CSI capture throughput](../docs/CSI.md#measured-csi-capture-throughput) for the 100-marker/s baseline and the rates at which device drops crossed 1% on each receiver.

To test the larger profile on current firmware, set `ESPECTRE_RAW_CSI_BATCH_RECORDS` to `16U` and `ESPECTRE_RAW_CSI_QUEUE_DEPTH` to `64U` in the [raw CSI stream definitions](../src/cpp/runtime/raw_csi.h) and rebuild Native. Before collecting, verify that the device reports 16 and 64 in `csi.batch_records` and `csi.queue_depth` under `capabilities`. The [stream buffer decision](../docs/adr/2026-11-28-keep-raw-csi-stream-buffers-small.md) explains the 4/16 default.

## Dataset inspection and validation

After [downloading the motion dataset](#motion-dataset), inspect a recording before changing a detector.

```bash
python tools/analyze_raw_data.py
python tools/analyze_raw_data.py --chip C6
python tools/compare_detection_methods.py --chip C6 --plot
```

Run the quality validator before training or publishing dataset conclusions:

```bash
python tools/validate_dataset_quality.py
python tools/validate_dataset_quality.py --chip C6
python tools/validate_dataset_quality.py --no-report
python tools/validate_dataset_quality.py --check-current
python tools/validate_dataset_quality.py --data-dir data/untracked/example --preserve-pairs
python tools/validate_dataset_quality.py --data-dir data/untracked/example --diagnostic-all-phy
```

The validator checks the catalog, file integrity, CSI shape, timing, continuity, pairs, quiet recordings, and ML readiness. It updates the pair fields and writes `data/auto_generated/DATASET_QUALITY_CHECK.md`, which explains every table.

The quality and performance commands use the project defaults from `config.py`. Device overrides in `config_local.py` and local builds under `.firmware/` do not affect either report or its `--check-current` result.

If a collector updates the catalog during pair analysis, the validator stops before overwriting the new entries. Run validation again after collection finishes.

- Occupancy below 85% gives a warning, below 70% a failure. Review scores are informative; failures are what block training.
- Every catalog entry needs a `dataset_role`. The collector assigns `exclude` to `mixed` sessions. Set other roles by hand. The validator checks the metadata and embedded label for mixed files and skips their single-activity quality metrics.
- Excluded quiet recordings with no usable rows are listed first in the report, as `n/a ⚠️`.
- `--chip` limits the check to one chip. `--check-current` must use the same `--chip` as the run that wrote the report. A filtered run still overwrites the default report; use `--report-output` to write elsewhere.
- `--data-dir` checks a separate corpus with Parquet captures and a `<data-dir>/dataset_info.json` catalog. Its report goes in `<data-dir>/auto_generated/`. Add `--preserve-pairs` if that catalog already has its own pairs.
- `--diagnostic-all-phy` also evaluates non-HT20 rows of an external corpus. They are reported, never used for training.

## ML training

Read the [ML training guide](../docs/ML_TRAINING.md) first. The usual sequence:

```bash
python tools/train_ml_model.py --info
python tools/train_ml_model.py --augment --no-export
python tools/train_ml_model.py --augment --seed SEED --evaluate-selection
python tools/train_ml_model.py --augment --seed SEED
```

The guide explains each step and the advanced modes (seed search, cross-room and cross-chip checks, gain stress, ablations, feature importance). Record results in the [feature analysis](../docs/FEATURES.md).

The `clipped_standard` scaler works only for CV with `--no-export`; export needs `standard`, `robust`, or `session_balanced_robust`, because the device model has no clipping bounds.

## Generated performance report

`generate_performance_report.py` writes `docs/performance/README.md`. It replays Lightweight and High Accuracy on the `selection + holdout` recordings (not `train`), measures C++ resource use, and runs the C++/Python parity checks. It also replays the same recordings with the training augmentation, and adds an operational replay that weights time, counts gaps in evaluation, and lists quiet recordings one by one. Results are cached, so a second run is fast.

Replay uses the capture's recorded `csi_target_pps` for temporal admission, including long quiet recordings. Legacy captures without that metadata use the measured packet rate.

```bash
python tools/generate_performance_report.py
python tools/generate_performance_report.py --check-current
python tools/generate_performance_report.py --stdout
python tools/generate_performance_report.py --data-dir data/untracked/example
python tools/generate_performance_report.py --data-dir data/untracked/example --diagnostic-all-phy
```

- Never edit the report by hand.
- `--check-current` only checks whether the inputs changed; a normal run measures resources again and reruns parity. It never trains a model.
- `--data-dir` reports on an external corpus, in `<data-dir>/auto_generated/PERFORMANCE_REPORT.md`, without the resource, augmentation, and parity sections. Add `--diagnostic-all-phy` for external data in other formats, such as LLTF or HT40.

## Firmware benchmark

`benchmark_firmware.py` flashes one connected board with each firmware, runs it on a real network, and writes a report to `docs/performance/<chip>.md`. It tests:

1. Native Lightweight
2. Native High Accuracy (same firmware, switched at runtime)
3. ESPHome Lightweight
4. ESPHome High Accuracy (same firmware, switched at runtime)
5. Matter Lightweight
6. Matter High Accuracy (same firmware, switched at runtime)
7. Micro-ESPectre Lightweight

Matter is skipped on ESP32-S2, which has no Bluetooth for commissioning.

### Run it

Copy `tools/benchmark_firmware.local.env.example` to `tools/benchmark_firmware.local.env` and fill in your lab settings (exported `ESPECTRE_BENCHMARK_*` variables override the file). Connect the board and run:

```bash
python tools/benchmark_firmware.py --chip c3 --port /dev/cu.usbmodem01
```

- `--port` must name a serial port. The benchmark rejects empty or whitespace-only values and passes the supplied port unchanged to the CLI.
- `--duration SECONDS` sets the scored window. The default is 60 seconds. Allow at least 31 seconds for C++ frontends or 37 seconds if Micro-ESPectre will run. These minima leave room for two heap windows on the sampling schedule. Delayed responses can still make a short run inconclusive. Use `--frontend micro --duration 300 --update` for a five-minute heap test.
- `--update` reruns every selected case and preserves results outside the selection. An interrupted run marks outstanding cases as `PENDING` in the report, even if they passed in an earlier run. Raw artifacts contain only measured cases.
- `--resume` keeps passing results and reruns failed, pending, or missing cases. Frontend and detector filters limit what is rerun. Duration and controller checks apply only to the remaining cases. The overall result stays `FAIL` while any case in the report is pending or failed.
- On ESP32-S2 (USB CDC), the benchmark pauses before each flash so you can put the board in download mode. In non-interactive runs, prepare it beforehand.

Optional settings:

- `ESPECTRE_BENCHMARK_WIFI_BSSID` tests reconnecting to a specific access point; `ESPECTRE_BENCHMARK_WIFI_CHANNEL` also checks its channel (a channel without a BSSID is rejected).
- Matter needs CHIP Tool built from the same `connectedhomeip` revision as the firmware's `esp-matter`. Set `ESPECTRE_BENCHMARK_CHIP_TOOL` if it is unavailable on `PATH` or in `~/.local/bin/`. Record the commit ID in `chip-tool.revision` beside the executable or set `ESPECTRE_BENCHMARK_CHIP_TOOL_REVISION`. The benchmark checks the controller before starting the matrix and verifies the managed dependency again after the Matter build, before flashing. The first build may install that dependency. Set `ESPECTRE_BENCHMARK_MATTER_COMMISSIONING_ATTEMPTS` to change the default of two BLE commissioning attempts. On macOS, install Apple's Bluetooth Central Matter Client Developer Mode profile and restart first.

### What it does

- **Setup.** Each firmware is built with its normal configuration and flashed with a full erase through the repository CLI. Native and ESPHome get Wi-Fi through Improv Serial; Matter is commissioned with CHIP Tool and a temporary controller store; Micro-ESPectre gets only the lab Wi-Fi settings in a temporary `config_local.py`. The same Lightweight image is reused and High Accuracy is selected through Direct.
- **Access point test.** With a BSSID set, the pin is applied once with `force=true`. The benchmark waits for the switch to finish and checks the new association; a lost SSE stream during the switch is expected. A missing acknowledgement, failed check, rollback, or device restart fails the run.
- **Readiness.** The device must first report the production defaults (Lightweight, the frontend's traffic mode, 100 pps; published firmware uses `ping`). Scoring starts after five consecutive ready samples.
- **Diagnostics.** Every scored sample needs an advancing timestamp, nondecreasing uptime, admitted CSI rate, CSI occupancy, and free heap. C++ frontends sample every second with 500 ms of tolerance. Micro samples every 4.5 seconds with 1 second of tolerance. One sample may be missing at the window boundary. Direct error counters must not grow.
- **Heap.** After a 10-second startup grace period, the last two consecutive 10-second windows must each contain at least nine readings on C++ frontends or two on Micro. The final median may fall by at most 5% from the previous median.
- **Motion stream.** At least five motion events must arrive over Direct SSE. Device timestamps must advance. Gaps between motion events and at either end of the scored window must stay within the diagnostics cadence limit of 1.5 seconds on C++ or 5.5 seconds on Micro. Setting `ESPECTRE_BENCHMARK_DIRECT_SSE_ENABLED=0` on C++ keeps the diagnostics for inspection and makes the case fail.
- **Performance windows.** Firmware publishes the latest completed 10-second window. The benchmark distinguishes new windows from cached replies by comparing the measured window duration, loop count, and timing aggregates. Consecutive windows with identical values in all these fields count once. The benchmark reports the initial loop maximum separately because the first snapshot can predate scoring and the next publication can overlap its start. Runtime load, loop timing, and detector timing use only windows with both boundaries observed during capture. At least one such window must contain detector samples. CSI, heap, uptime, and Direct checks still use the original capture.
- **Readiness details.** If SSE reports "not ready" for five samples, the benchmark rereads the sensing resource over HTTP in case it missed a change. Readiness samples (state, admitted rate, occupancy) are kept as evidence but not scored.
- **CLI delegation.** Build, flash (a single esptool operation, erase included), provisioning, Matter onboarding, and Micro readiness all go through `./espectre`, using its final JSON records rather than its human-readable output. A non-zero exit status is final. Micro-ESPectre is reached through the Wi-Fi address its serial launcher reports.
- **Error reports** name the failed phase, and HTTP errors name the method and resource, without request bodies or addresses.
- **Serial output** is watched only for crashes, resets, or a dead monitor, never for metrics.

### Results

- The run stops at the first failed case, writes a partial report, and succeeds only if every case passes. It never retries a flash or power-cycles the board.
- Detailed, anonymized data (Direct samples and events, firmware hashes, analysis, and a manifest) goes to `data/untracked/firmware_benchmarks/<run-id>/`. No serial logs, credentials, onboarding data, device IDs, or local addresses are stored.
- The report records the Git revision and source fingerprint at start and end. A revision change during the run invalidates it; a fingerprint change alone is a warning.
- With `--update` or `--resume`, the report header shows the latest run. Check each run's artifact folder for the exact source of kept cases. The report calculates free partition space from the byte counts on both initial and resumed runs.
- Artifact schema 5 records `scored_performance_windows` and `initial_loop_max_us`. When Micro's first poll repeats the baseline timestamp, the first fresh sample carries that poll's timing snapshot in `initial_performance` so the analyzer can identify the first complete window. Preserved cases from older reports keep their original timing and are marked as legacy results.
- Never edit a chip report by hand.

### Firmware benchmark contract

The following rules are normative for `benchmark_firmware.py` and its owners under `tools/lib/firmware_benchmark/`:

- Build the canonical frontend configuration in its ordinary build directory, retain production defaults, and allow the normal incremental build system to reuse valid artifacts. Do not generate benchmark-specific YAML, sdkconfig overlays, or dedicated build directories, and do not force a clean build.
- Clear all device data as part of the frontend's normal `flash --erase` operation. Do not add partial-erasure exceptions.
- Provision Wi-Fi through standard Improv Serial on Native and ESPHome. After a successful provision, use `ESPECTRE_BENCHMARK_DIRECT_ENDPOINT` if set, then the reported URL. If the URL is null, discover the device by frontend and chip. Matter's read-only Improv surface exposes firmware identity and onboarding data but does not provision Wi-Fi; commission Matter through a revision-compatible CHIP Tool controller over BLE and Wi-Fi. Micro-ESPectre may inject only connectivity settings because it does not support Improv Serial.
- Apply and verify the optional target BSSID through Direct where supported. Send `force=true` so the setup exercises the Wi-Fi transition even when the device is already associated with that access point. Require the successful Direct acknowledgement, including its pre-apply `current_bssid`, before reconnecting. Before configuring a detector, verify the target association and restoration of the pre-apply sensing state; the old association may remain visible while the frontend temporarily suspends sensing. A timeout, reset, dropped response, failed association check, or observed device restart fails the benchmark.
- Use Direct responses, diagnostics, and events for runtime configuration, validation, and metrics. Scored samples request the time-series fields in `BENCHMARK_DIAGNOSTIC_FIELDS`. The first successful scored response also supplies detector-timing support and the initial Direct failure counters; the last scheduled sample adds the final counters, minimum free heap, and largest free block. These selections share the ordinary diagnostics requests. Derive the detector average from its duration sum and sample count using integer division. Do not request task-stack headroom or fetch the field catalog before a run. C++ frontend handshakes and Micro's timestamp baseline request only uptime; Micro's handshake additionally validates the Direct transport group. Readiness requests admitted CSI rate, and SSE teardown requests only `direct_http.event_clients`. Use serial output only to detect fatal firmware errors, unexpected resets, or an unexpectedly terminated monitor.
- Reuse one keep-alive Direct control connection during readiness and scored sampling so the harness does not perturb lwIP socket and packet-buffer pressure. Non-persistent TCP timing is an explicit diagnostic opt-in, not the canonical matrix workload.
- Retry only GET requests after a persistent-connection transport failure. Never resend a mutation automatically after losing its response.
- Use one SSE connection per detector from readiness through scored sampling. Close it after the detector window, wait until the device releases the connection, and open a distinct connection for the next detector.
- Reuse capabilities and device identity within the same frontend session. Read fresh sensing, Wi-Fi, and diagnostics before each detector, apply only the required sensing changes in one PATCH, and confirm only the changed sensing resource. Diagnostics provide uptime and request-success evidence without a separate health request. Reconnects and new firmware sessions require a fresh device identity check.
- During readiness, read sensing once and consume its complete SSE snapshots when the frontend advertises sensing events and the stream is active; otherwise, keep polling sensing. Always retain the one-second diagnostics cadence, consecutive-ready-sample requirement, and reboot checks. Scored windows send one diagnostics request per sampling interval. Poll for SSE teardown every 250 ms after scoring.
- Verify production runtime defaults before applying case-specific mutations. Reuse one canonical Lightweight image and select another supported detector through Direct instead of rebuilding it.

Behavioral tests under `test/python/host/benchmark/test_benchmark_*.py` are the executable enforcement of this contract. Generated performance reports describe individual runs and are not contract owners.

## Emulator CSI replay

`emulator/emulator_csi_replay.py` runs a released ESPHome or Native image in [esp-emu](https://github.com/espressif/esp-emulator), Espressif's emulator, with no hardware. CI uses UART1 to preserve each recorded RX timestamp when comparing the firmware with Python. The separate S3 LED test uses esp-emu’s native Wi-Fi CSI callbacks.

The replay is built into released images through `CONFIG_ESPECTRE_EMULATOR_CSI_REPLAY`. It wraps the three ESP-IDF CSI calls at link time, so the SDK carries no replay code; the ESPHome build links it as an ESP-IDF component of its own. It starts only when the factory MAC in eFuse begins with `02:45:53`. That MAC is locally administered, which a real chip's factory MAC never is, so on silicon the wrappers pass every call to ESP-IDF and never touch UART1. The tool gives esp-emu an eFuse image with that MAC.

The tool then provisions Wi-Fi with Improv Serial, selects `external` traffic over Direct HTTP, and streams a registered pair: 60 seconds quiet, 60 seconds motion, and 45 seconds quiet. Each frame keeps its recorded timing. The tool sends it at the recorded callback time, and the firmware releases it at its recorded RX timestamp behind a 100 ms buffer, so an emulator stall does not burst into the callback queue. The replayed frames arrive as an external host's ping. Everything after the radio runs unchanged: the traffic filter, temporal sampler, calibration, detector, and Direct events.

The same stream also runs through the Python detector. The run fails when the firmware raises a fault, misses calibration in the first quiet segment, reports motion in a quiet segment or misses it in the motion segment, or disagrees with Python on the calibrated threshold or the motion share of a segment. The report includes the firmware's queue and admission counters.

```bash
python .github/scripts/build_signed_firmware.py esphome --test-key --version 0.0.0-replay \
  --config src/cpp/frontend/esphome/examples/espectre-c3.yaml --target esp32c3
python tools/emulator/emulator_csi_replay.py --chip c3 --emulator esp-emu \
  --firmware src/cpp/frontend/esphome/examples/.esphome/build/signed-esp32c3/build/firmware.factory.bin
```

CI replays the ESP32-C3, ESP32-C5, ESP32-C6, and ESP32-S3 images of both frontends with esp-emu 1.2.0, four emulators at a time, on isolated virtual subnets (`10.73.0.0/24`). esp-emu does not emulate ESP32 or ESP32-S2. Matter images are left out: their runtime starts only after Matter commissioning.

### Firmware integration checks

`emulator/emulator_integration.py` runs three additional checks on the same subnet. Each takes `--firmware`, `--emulator`, and `--log`.

- `rollback` uses the Native C6 image. The test provisions Wi-Fi over Improv, submits an unreachable SSID, and advances the emulator clock through the 30-second deadline. It checks that provisioning remains pending at 29.5 seconds and that Direct reports the original connection restored after the timeout. Put the release’s `tools/cosim_tcp.py` on `PYTHONPATH`.
- `led` uses the locally compiled `espectre-s3-led.yaml` example and `--ws2812 /path/to/ws2812.wasm` from the 1.2.0 examples kit. It replays quiet and motion samples through the emulated radio, reads the strip on GPIO48, and compares its colors with the firmware’s Direct motion events.
- `browser` boots the official ESPHome 3.2.3 S3 image and the candidate S3 image separately. It exercises the eight sensing fields and manual calibration through `./espectre direct` and the Monitor in Chromium. A fresh browser session must show the edited hit counts, display motion, and return to idle. The test allows a full ESPHome flash write interval before resetting the emulated chip. The CLI verifies the counts before and after reset. The comparison fails if a control disappears or the supported hit range narrows.

To run the browser check, build the S3 factory image as in the replay example above, using `espectre-s3.yaml` and `--target esp32s3`. Install the optional browser dependencies and run the comparison from the repository root.

```bash
npm --prefix docs/web ci --ignore-scripts
npm --prefix docs/web run stage:vendor
python -m pip install playwright==1.66.1
python -m playwright install chromium --only-shell
baseline=espectre-esphome-3.2.3-esp32s3.bin
work=$(mktemp -d)
gh release download 3.2.3 --repo francescopace/espectre -p "$baseline" -D "$work"
python tools/emulator/emulator_integration.py browser --emulator esp-emu \
  --baseline-firmware "$work/$baseline" --log "$work/browser.log" \
  --firmware src/cpp/frontend/esphome/examples/.esphome/build/signed-esp32s3/build/firmware.factory.bin
```

Use `--browser-executable /path/to/chrome` to run installed Chrome instead of downloading Chromium. Playwright serves local website files at the allowed test origin. All Direct requests and the event stream go to the emulator on `localhost`. The command prints a JSON comparison and writes `browser.baseline.log` and `browser.log` in the temporary directory. OTA upgrades require a separate check.

## Research-only detector experiments

The candidate tools answer different questions:

| Question | Tool |
|---|---|
| Does one feature or combination separate paired states before threshold tuning? | `benchmark_lightweight_candidate_pairs.py` |
| Does a candidate survive causal calibration, clean replay, and packet stress? | `replay_lightweight_candidates.py` |
| Does adjacent-bin aggregation change channel statistics or detector behavior? | `benchmark_subcarrier_aggregation.py` |
| Does a still person separate from the same session's empty room? | `analyze_stationary_presence.py` |
| Does a spectral peak selected on one block persist in the next, and does phase help? | `analyze_presence_phase.py` |
| How much does a metric move across training seeds? | `analyze_seed_dispersion.py` |
| Does a selected ML candidate survive the reserved selection roles? | `compare_reserved_selection.py` |

These tools never change production files. Record their conclusions in the [feature analysis](../docs/FEATURES.md), formulas in the [algorithms reference](../docs/ALGORITHMS.md), and use an ADR only for a lasting project decision.

Run `python tools/analyze_presence_motion.py --offsets --output-dir .tmp/experiments/weak-motion` from the repository root for the [external motion experiment](../docs/FEATURES.md#weak-motion-and-breathing-like-periodicity). The tool reads both receivers from the [pinned presence dataset](#frozen-c5-replay). Add `--session-id session-04` to fetch only the guided walk and stop. It writes one row per decision to `windows.csv` and counts per continuous run and phase to `summary.csv`. Use `offset_s == 0` for totals. The optional offsets repeat the guided walk with different start times. Compare those rows separately. A `transition` window includes the stop cue or overlaps both phases.

Run `python tools/analyze_presence_phase.py --output-dir /tmp/espectre-phase` for the HT20 presence experiment. Add `--chip C5` for a single chip. The tool writes per-recording phase quality and input hashes to `captures.csv`, all selections and scores to `windows.csv`, and comparisons to `contrasts.csv`. The output directory should be dedicated to this run. Compare methods on rows where `shared` is true. Each adaptive method chooses frequencies and streams in the preceding block of equal length. Consecutive scores share one block. The `paired` scope uses same-device, same-room captures up to an hour apart. Keep `c5_context` (different sessions), `catalog` (recording medians), and `excluded` (stress checks) separate. See the [phase experiment](../docs/FEATURES.md#relative-phase-for-stationary-presence) for the controls and limitations.

Add `--motion-features` to compare [motion features for stationary presence](../docs/FEATURES.md#motion-features-for-stationary-presence) on the same blocks. A feature's name alone denotes its median across disjoint one-second windows. The `_peak` suffix denotes the power fraction at the frequency selected in the preceding block. For these rows, `band_mean` in `windows.csv` is the current block's mean fraction across all eligible frequencies. The corresponding `_band` rows in `contrasts.csv` show how well that average separates empty and still recordings without selecting a peak. The `r0_energy` control measures amplitude micro-motion. This offline analysis includes previously inspected presence recordings across dataset roles. It does not fit a model.

Candidate replay follows the dataset roles: a recording without a role is excluded, and `--include-train-empty` never uses it for training.

Test on external catalogs only after fitting and ranking on the main corpus. Repeat `--external-data-dir` for each one, and add `--external-diagnostic-all-phy` for an external catalog in another capture format:

```bash
python tools/replay_lightweight_candidates.py \
  --features turb_autocorr,turb_iqr_over_mean_aggr,chan_shape_excess_path \
  --stress-augment \
  --external-data-dir data/untracked/csi_sense_zero \
  --external-data-dir data/untracked/wisdom_lab \
  --external-diagnostic-all-phy data/untracked/wisdom_lab
```

`fit_lightweight_detector.py --apply` and ML export change production. Run the real-data, long-recording, packet-rate, and C++/Python parity gates first.

### Two-frequency replay on Native display waveforms

Run `.venv/bin/python -m tools.analyze_breathing_tracks "$SESSION_DIR" --output "$SESSION_DIR/tracks.csv" --all-offsets` on a private directory of paired `*-rx.jsonl` and `*-tx.jsonl` Direct logs. Use a new output file. Each event needs `event`, host time in Unix seconds (`unix`), and the [Direct payload](../docs/API.md) in `data`. Both logs must include motion. The receiver must also include presence with a 2 Hz `wave_filtered` stream. Keep each profile in a separate pair of files.

The [offline tracker](analyze_breathing_tracks.py) fits two frequencies over the last 60 seconds and checks each one's contribution in both 30-second halves. Movement or missing motion history suppresses the pair. Each track needs four consecutive observations and can reacquire a peak for up to 15 seconds. Only current observations count. The pair needs three consecutive joint updates. No earlier interval is filled retroactively.

Compare `instant`, `per_track`, and `confirmed` on the same five-second decisions. Use `quiet` to count usable windows. With `--all-offsets`, analyze each `offset_samples` separately. Offset zero starts at the first full window. Compare against occupancy notes using `time_utc`. Two peaks cannot establish the number of people or identify them.

### Two-frequency replay on raw C5 subcarriers

Run `.venv/bin/python -m tools.analyze_raw_breathing --session 6 --output "$OUT/session-06.csv"` with a new file in an existing private directory. Use `--dataset-dir` for a local copy of the pinned presence dataset. Sessions 01–09 use the C5 Clocked replay with High Accuracy motion. Sessions 10–13 use the experimental profile replay without a motion veto. Keep the two HT40 views separate because they reuse the same packets. Each block restarts the trackers. Match `end_s` to the session clock and use occupancy annotations only for scoring.

The [raw replay](analyze_raw_breathing.py) compares the original Clocked pair (`clocked_pair`, where available) with the 30/60-second tracker on a reconstructed single waveform (`selected`) and on simultaneous projections. Use `shared_pair` for the C5 HT20 and VHT20 firmware policy. Each five-second tracking decision needs a minute of presence and valid, quiet motion history where available. Use `--open-gate` to ignore presence for a negative control. The lower, upper, and noise-weighted adaptive projections form the compact set. The expanded set adds three quarter-band contrasts and three cosine projections. The selected waveform never adds a vote.

Use `compact_votes` or `votes` to require support for both frequencies within 1.5 cycles per minute of the same candidate. Incompatible ties give no pair. Rate columns can contain a single vote. Filter them by the chosen vote count before scoring. The alternative `strict_start` requires three votes to start and accepts two for up to 15 seconds if both frequencies stay close to the last three-vote pair. Every accepted update needs current observations. Compare time with a pair per block, including periods with one occupant and an empty room. Projections of the same packet are correlated.

Compare `compact_votes > 0` (three independent trackers), `pooled_pair` (one tracker from the first observation), `shared_same_view` (share only after confirmation and keep both peaks on one projection per update), and `shared_pair` (allow different projections for the two peaks). The shared variants start from a confirmed compact pair. They check current peaks near the two stored rates, refit both frequencies on each contributing waveform, and require unique power over the full minute and both halves. A gap can preserve the search for 15 seconds. Only a fresh pair produces `shared_low_cpm` and `shared_high_cpm`. A veto, missing observations on all three projections, or a conflict resets the search.

For Native C5 VHT20, `secondary_cpm` includes the [display refinement](../docs/ALGORITHMS.md#amplitude-evidence-and-display) when the original tracker has no pair. The `shared_pair`, `shared_low_cpm`, and `shared_high_cpm` columns retain the original result. A recovered secondary does not change `recovered_primary_cpm`.

For sessions 01–09 at offset zero with the normal presence gate, compare the C5 firmware output with `recovered_primary_cpm` and `secondary_cpm`. The `primary_cpm` column shows the primary before motion filtering, including any single Clocked estimate. For a pair, the peak closest to the preceding unfiltered primary comes first. The `shared_low_cpm` and `shared_high_cpm` columns retain frequency order. Measure jumps above two cycles/min between consecutive primary readings within each block.

The replay also exposes two controls. `quiet_primary_cpm` suppresses the primary on every motion veto. `filtered_primary_cpm` allows up to six consecutive five-second updates during motion if each fresh rate stays within 1.5 cycles/min of both the last quiet primary and the previous accepted rate. A miss stops the sequence until quiet returns.

`recovered_primary_cpm` keeps the selective filter's output and checks each rejected moving estimate against the receiver's last 30 seconds of CSI. A nonempty `recovery_reason` identifies an additional reading supported by a sinusoidal fit (`harmonic_30s` or `harmonic_20s`), a recent secondary track (`secondary_handoff`), or repetition in both amplitude and phase (`periodic`). Recovery never fills gaps, changes the secondary, or updates the selective filter's anchor. Compare quiet and moving coverage separately. See the [recovery criteria and controls](../docs/FEATURES.md#shared-frequency-memory-on-c5) before interpreting added readings.

Use `--offset-samples 0` through `9` in separate runs to check sensitivity to the five-second update grid. Each offset shifts the waveform endpoint by half a second per sample and uses the last completed presence and motion decisions. A partial final update is omitted. Keep offsets separate when counting durations. See the [C5 shared tracking results](../docs/FEATURES.md#shared-frequency-memory-on-c5) for the controls and continuity metrics.

### C5 LLTF precision trial

Use two ESP32-C5 boards on one 20 MHz channel. The remote board keeps Native and sends direct Wi-Fi Raw frames to the USB board at 100 packets/s. It measures the returning ACKs at 8 bits. The [USB receiver](c5_lltf/firmware/main/receiver.cpp) requests the legacy training field of those HT20 (2.4 GHz) or VHT20 (5 GHz) frames with `acquire_csi_force_lltf`. It alternates 12-bit and 8-bit capture on the same board. [ESP-IDF documents this selection](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c5/api-guides/wifi-driver/wifi-vendor-features.html). Verify the received format and cadence separately on each band before relying on overnight data.

1. While both boards run Native, use `./espectre devices --frontend native --chip c5 --json` to identify their station MACs. Set the remote board's Wi-Fi Raw destination to the USB board's station MAC. Keep that board on the chosen band. The collector reads the remote settings and opens its Direct CSI stream without changing the generator. Motion and presence outputs pause during streaming.
2. The USB board needs saved Native credentials for the same network and its native USB Serial/JTAG connector. The collector reads the sender's current BSSID and channel and sends both over USB. The receiver uses them in RAM and leaves its saved Native pin intact. The experimental firmware has no provisioning, OTA, Direct server, or detector.
3. Build from the repository root with `.venv/bin/python -m tools.c5_lltf.build`. Check the USB identity, partition table, and active OTA slot first. Use a development board with the Native layout, secure boot disabled, and flash encryption disabled. Set `PORT` to the verified USB serial device and `SLOT` to the active application offset. The [Native partition table](../src/cpp/frontend/native/app/partitions.csv) allocates `0x1E0000` bytes at `0x20000` for app0 and `0x200000` for app1. Choose a new private file for `BACKUP`. Save the original image, then write only the application.

```bash
umask 077
usb=(.venv/bin/python -m esptool --chip esp32c5 --port "$PORT")
test ! -e "$BACKUP" &&
  "${usb[@]}" read-flash "$SLOT" 0x1E0000 "$BACKUP" &&
  "${usb[@]}" write-flash "$SLOT" .tmp/c5_lltf/build/c5-lltf.bin
```

Set `SENDER` to the remote Native host and `SENDER_MAC` to its station MAC. Run the short check first. Use `2g` in place of `5g` for a separate session at 2.4 GHz. On macOS, `caffeinate` keeps the Mac awake while collecting. Keep the lid open, connect power, and allow 2 GB for eight hours at 100 packets/s.

```bash
pair=(--external "$PORT" --wifi-raw "$SENDER" --sender-mac "$SENDER_MAC" --band 5g)
experiment=(--record-version 9 --cycle-sources)
.venv/bin/python -m tools.c5_lltf.collect "${pair[@]}" "${experiment[@]}" --check-only
caffeinate -i .venv/bin/python -m tools.c5_lltf.collect "${pair[@]}" "${experiment[@]}" --duration 28800
```

The six preflight checks last ten seconds each. They verify the destination, channel, sample format, and at least 50 usable packets/s per stream. The collector saves the raw bytes even if a format check fails. The main run starts at 12 bits and switches precision every hour. Each hour contains three 20-minute blocks on the same USB board.

| USB source | Traffic | What to compare |
|---|---|---|
| `direct_peer` | Remote C5 sends direct Wi-Fi Raw frames to USB C5 | Same peer link at both precisions |
| `ap_unicast` | Host sends 100 UDP markers/s through the associated AP to USB C5 | AP downlink LLTF and the STBC indication in HT-SIG or VHT-SIG |
| `ack` | USB C5 sends 100 Wi-Fi Raw frames/s to its AP | Legacy LLTF from returning ACKs. Router data-frame STBC remains unknown. |

The order reverses after each pair of hours. Eight hours give four repeats of each source at each precision. The remote board keeps sending to the USB receiver throughout, and its V8 ACK stream provides a concurrent reference. Only the AP unicast rows describe the router's data transmissions. Forced LLTF returns one estimate even when the frame uses STBC. Use [Native V9 collection](../docs/CLI.md#collect) with HT20 or VHT20 to examine both estimates when the driver supplies them.

Omit `--cycle-sources` for peer-only V9. Optionally add `--ap-pps 10` to record AP markers alongside the peer, or `--fixed-12` to keep 12 bits after the checks. Omitting `--record-version` preserves the old lab protocol and its 30-minute alternation. To restore Native, close the collector, verify the USB identity and slot again, and run `"${usb[@]}" write-flash "$SLOT" "$BACKUP"` with the original image for that board.

The private directory printed by the collector defaults to `.tmp/experiments/`. Read the USB board's [V9 Parquet files](../docs/ML_DATA_COLLECTION.md#private-v9-recordings) by source and consult `summary.json` for STBC counts, losses, timings, and interrupted segments. The remote reference and legacy lab captures use the private CSI1 binary format. Run `.venv/bin/python -m tools.c5_lltf.inspect_capture "$SESSION_DIR"` on these binary files. The [reader](c5_lltf/inspect_capture.py) decodes signed 12-bit values from the low bits of little-endian 16-bit words, following [Espressif's format clarification](https://github.com/espressif/esp-idf/issues/18982#issuecomment-5420118269). It preserves trailing bytes and reports the 8-bit profile on all 52 active tones and on the 26 even tones for comparison.

Short checks on two C5 boards with the USB receiver running ESP-IDF 6.1.1 succeeded on channels 3 and 40. Both settings returned 106 bytes. The 12-bit stream contained 26 active pairs in 104 bytes and two trailing zero bytes. The 8-bit stream contained 52 active pairs and a DC pair. The packet length alone cannot identify the precision.

Compare overlapping host-time windows within each segment. Each segment maps the host's monotonic `start_ns` to `start_unix_ns` for aligning notes. Device clocks and sequence numbers are independent. Compare the USB board's 8-bit and 12-bit blocks using the remote stream as a reference. The two directions differ in hardware and frame type. Profile variation alone cannot establish breathing or occupancy. Keep a separate record of known empty and occupied intervals and use an independent synchronized reference for breathing accuracy.

For an offline separation experiment on a completed C5 V9 session with 106-byte LLTF records, choose a new output file.

```bash
.venv/bin/python -m tools.c5_lltf.track_breathing "$SESSION_DIR" --output "$SESSION_DIR/periodic_modes.csv"
```

The [tracker](c5_lltf/track_breathing.py) separates normalized magnitude profiles with second-order blind identification (SOBI) and checks each candidate against the original magnitude and differential phase spectra. It evaluates up to 90 seconds every 10 seconds, restarts at each block, and requires three consecutive estimates. The overlapping rows share samples. `n` counts persistent modes (0–2), `usable` indicates adequate packet coverage, and `primary` and `secondary` give cycles per minute ranked by signal strength and concentration. The ranks can change and do not identify people.

The `native` view uses 52 active tones at 8 bits and 26 complete pairs at 12 bits. For the observed 12-bit ACK layout, it skips the zero center pair and uses 25 complete active pairs, leaving the trailing unpaired word out. The `matched` view restricts 8-bit data to the corresponding even tones. The `rounded` view divides the same 12-bit components by eight and rounds them to signed 8-bit values as an approximate quantization control. The optional `reference` view always uses the remote board's 52 active 8-bit tones. `usb_bits` and `usb_source` identify the simultaneous USB block in all views.

For sessions with both streams, compare the two C5s on the same block clock.

```bash
.venv/bin/python -m tools.c5_lltf.fuse_breathing "$SESSION_DIR" --output "$SESSION_DIR/paired_modes.csv"
```

The [paired analysis](c5_lltf/fuse_breathing.py) retains every decision time, including those with insufficient reference coverage. It prioritizes the USB pair, falls back to a compatible reference pair, and considers a new pair only when both spectra support it and it matches the available single-mode estimates. The shared test compares the change in each link's spectral signature between window halves. Each radio has its own phase reference.

- `origin` explains the selected `low` and `high` frequencies. `unresolved` leaves both blank. `shared_agrees` and `shared_conflict` record agreement and disagreement with the shared test.
- `usb_extended` and `reference_extended` indicate whether each radio could recover a pair on its own using SOBI plus a within-link spectral check anchored to an existing mode. Compare their union with the coverage of `extended_low` and `extended_high` to isolate the extra contribution of joint processing.
- Use all decision times for whole-session coverage. Filter on `reference_usable` for comparisons limited to simultaneous coverage. Two reciprocal observations of a direct link can share interference. A fallback pair can also include a periodic disturbance visible to only one radio.

### C5 downlink profiles at 5 GHz

Use the same USB firmware, Native sender, and `pair` arguments as in the [LLTF trial](#c5-lltf-precision-trial). The [profile collector](c5_lltf/collect_profiles.py) sends 100 UDP markers/s through the AP. It saves the associated AP's downlink CSI in V9 Parquet and the remote C5's simultaneous 8-bit ACK reference in a separate V8 stream. The remote firmware and saved radio settings stay unchanged.

```bash
.venv/bin/python -m tools.c5_lltf.collect_profiles "${pair[@]}" --check-only --output .tmp/c5-check
caffeinate -i .venv/bin/python -m tools.c5_lltf.collect_profiles "${pair[@]}" --until 08:00 --output .tmp/c5-night
```

Choose a new directory for each run. The deadline is local time **today**. Each run starts with ten seconds per profile and checks association, received PHY, width, raw layout, and at least 50 usable packets/s on both streams. Check `summary.json` for validated profiles, actual PHY counts, gaps, and skipped profiles. A failed check describes this link and session only.

The rotation uses LLTF at 12 bits for 30 minutes, VHT20 for 15 minutes, HT40 for 30 minutes, and HE20 for 15 minutes. The last three use 8-bit samples. The next cycle reverses the order. Reassociation takes time between profiles, and the deadline shortens the last block. If an optional profile fails during a block, the collector preserves the partial recording, switches to LLTF, and skips that profile on later cycles. Repeated LLTF failures stop the run.

Use `iter_v9_packets` and `decode_v9` from [csi_io.py](lib/csi_io.py) for offline analysis. HT40 and HE20 use [distinct raw layouts](../docs/API.md) and require separate frequency mapping. Compare windows with simultaneous reference coverage, and account for changes in activity between blocks.

On an ESP32-C5 with ESP-IDF 6.1.1 on channel 40, short AP downlink checks returned 106 bytes for 12-bit LLTF, 114 bytes for VHT20, 234 bytes for HT40, and 490 bytes for HE20 SU. These sizes describe the observed driver buffers. Use the per-packet metadata to identify the format and the number of estimates.

### C5 precision and bandwidth replay

For HT20 and HT40 on all supported chips, use `ht_smoothing_recommended(packet)` from [csi_io.py](lib/csi_io.py) to read the [V9 smoothing recommendation](../docs/API.md#csi-record-layout). The reader checks the common flags first, then verifies HT-SIG when reading older C5 or C6 captures without the flag. It returns `True` for on, `False` for off, and `None` for unknown, including older ESP32, S2, S3, and C3 captures. HT20 replay uses the original samples.

To reproduce HT40 detector input, create one [Ht40Realigner](lib/ht40_realign.py) per link and call `process_v9_sums(packet, timestamp_us)` on each HT40 packet in capture order before temporal sampling. Use a monotonic receiver clock in microseconds and reset the instance on a source, channel, or stream change. The method projects the first estimate and checks for a fresh AP downlink with one verified non-STBC estimate. Missing evidence clears the history and leaves the projection unchanged.

For uncorrected HT40 input, use `project_v9_ht40_sums(packet, estimate=0)` or `project_ht40_sums(csi, layout=...)`. Each adjacent pair contributes two signed `int16` sums in the range −256 through 254. Divide by two in floating point to recover the complex mean. For already projected grids with independently verified evidence, use `process(grid, timestamp_us, sig1)` for a complete HT-SIG word or `process_smoothing(grid, timestamp_us, smoothing)` for the decoded flag. Pass `None` when unavailable. The realigner preserves the grid's units and clears its history when switching between `int16` sums and rounded `int8` means.

Pass the resulting 128-component rows to [`replay_clocked_ht40(t, rx, pair_sums, band)`](lib/presence_replay.py) for the C5 host reference. Use the same device and radio clocks as the [Clocked replay](#clocked-c5-replay) and select `2g` or `5g`. The replay applies High Accuracy motion votes and uses unrounded values for amplitude, duplicate detection, and the phase mask.

For motion alone, call `detector.process_ht40_sums(row, timestamp_us=timestamp_us)` on [Lightweight](lib/lightweight_detector.py) or [High Accuracy](lib/high_accuracy_detector.py) for each admitted row. Both expect signed 16-bit pair sums. Use `process_packet` for the rounded 8-bit projection. Feeding sums to that byte interface can wrap large components and distort the motion features.

The historical width comparison and [V8 collection](../docs/CSI.md#detector-input-and-raw-collection) retain uncorrected, rounded means. Reproduce that grid with `project_v9_ht40_pairs` or `project_ht40_pairs`. Use `process_v9` to replay the earlier realignment in rounded units. V9 retains the original driver samples, so both projections remain available.

Use the [public C5 profiles](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201/c5-profiles) to repeat the [LLTF and HT40 comparisons](../docs/FEATURES.md#c5-lltf-precision-and-channel-width). Run from the repository root with Python 3.14. The host analysis uses SciPy from the ML requirements. For a smaller standalone installation, use the following commands and choose a new output file.

```bash
python -m pip install -r requirements-presence.txt scipy==1.18.0
mkdir -p .tmp/experiments
python -m tools.c5_lltf.compare_profiles --workers 2 --output .tmp/experiments/c5-profiles.csv
```

The [comparison tool](c5_lltf/compare_profiles.py) downloads the two indexes and the selected pairs through the [pinned reader](lib/presence_dataset.py). The full comparison downloads about 478 MiB and writes 100 CSV rows. Add `--session 12 --block 3` for one HT40 block. For offline use, set `HF_HUB_OFFLINE=1` after downloading the files, or pass `--dataset-dir PATH` to a copy containing the pinned `SHA256SUMS` and the selected `c5-profiles/` files. The replay needs no private metadata, firmware, or hardware.

- Compare LLTF in `session-10` blocks 1–12 by source and precision. Treat the two extra 12-bit blocks separately. In `session-11`, sum `before` and `after` for the split control. Both segments exclude the room visit and restart detector history. The outside passage remains in the empty controls.
- In `session-12`, compare VHT20 `full` with HT40 `matched` for equal time. The HT40 `full` rows include the matched segments. Use only `condition=empty` in `session-13` for false alarms. Keep uncertain blocks separate.
- `on`, `off`, and `unknown` count five-second decisions without motion votes. `stable_on` and `stable_ticks` restrict the counts to full 55-second histories. `tuned_*` evaluates the alternative entry rule on VHT20 and paired HT40, including the HT40 phase change.
- `reports` counts windows with a periodic signal. `two_rates` counts LLTF windows with two candidates. `reference` counts primary reports on the second link. `agree` and `conflict` require both links to report a primary rate and use a tolerance of 1.5 cycles/min. `unpooled_*` repeats selected spectral comparisons with individual tones. Blank cells mark experiments that do not apply. These overlapping windows provide no independent respiratory labels.

### C5 STBC diagnostics

Run the [offline audit](c5_lltf/stbc.py) on one or more distinct C5 Raw CSI V9 Parquet captures. Use the original local files since the public C5 payloads omit signaling. To inspect an association separately, pass a complete HT or VHT capabilities element in hexadecimal, including its ID and length. Repeat `--station-ie` for request elements and `--ap-ie` for response elements. The second example uses a synthetic VHT request.

```bash
python -m tools.c5_lltf.stbc path/to/capture-*.parquet
python -m tools.c5_lltf.stbc --station-ie bf0c00010000fcff000000000000
```

The JSON groups AP unicast packets by band, channel, PHY, width, and LTF. It counts other sources separately. Missing or contradictory HT20/VHT20 evidence stays unknown, including double-length packets without a valid SIG. A forced LLTF can have one estimate even with STBC. Read the capture summary separately for transport losses. Advertised capabilities cannot establish [actual downlink STBC](../docs/FEATURES.md#stbc-on-c5-access-point-downlinks).

### Animal activity control

The [paired replay](c5_lltf/animal_control.py) compares the AP and ACK links during the [uncertain animal episode and empty controls](../docs/FEATURES.md#animal-activity-on-two-c5-links). It prints CSV with times relative to each block. Use the same offline dataset options as the profile comparison.

```bash
python -m tools.c5_lltf.animal_control
```

For a separate local LLTF trial, supply `--lltf-dir PATH --block N --start-s SECONDS`. Use a collector folder with both streams and a completed block. Select a 60-second interval relative to its start, rounded to the nearest 100 ms. The output labels the interval uncertain. The public dataset excludes the local LLTF minute. The two signals can share an environmental source.

### C5 breathing modes

The [spatial comparison](c5_lltf/breathing_modes.py) runs SOBI and five amplitude projections on the same packet intervals. Use the [profile replay dependencies](#c5-precision-and-bandwidth-replay) and a single BLAS thread for consistent runtime. The command prints CSV.

```bash
python -m tools.c5_lltf.breathing_modes
```

Use `--session 12 --block 6` for one block, `--dataset-dir PATH` for an offline copy, or `--full` for the whole occupied HT40 intervals. The default uses the nearest 15 minutes per occupied block and all cleared controls. Uncertain intervals stay excluded. Compare each [mode and view](../docs/FEATURES.md#spatial-breathing-modes-on-c5) separately. Each row gives the window center in block seconds, rates in cycles/min, and the simultaneous ACK estimate. Blank rates indicate abstention. Only SOBI supplies the optional secondary candidate. The ACK tracker uses the full reference block, including context outside each matched receiver segment.

### C5 profile release verification

Run the [release tool](c5_lltf/profile_release.py) from the repository root with the [profile replay dependencies](#c5-precision-and-bandwidth-replay). The default verifies the pinned public C5 profile indexes, session annotations, capture hashes, paired streams, packet layouts, and clocks. It reads no private catalog. Set `HF_HUB_OFFLINE=1` with a populated cache or use `--dataset-dir PATH` for the pinned baseline.

```bash
python -m tools.c5_lltf.profile_release
python -m tools.c5_lltf.profile_release --candidate "$STAGED_PUBLIC_TREE" --manifest-sha256 "$REVIEWED_DIGEST"
```

Both commands are read-only. For a candidate, first follow the [consent and anonymization procedure](../docs/ML_DATA_COLLECTION.md#presence-experiments). Stage only reviewed public files outside Git. Use the combined presence release (`PUBLISH_REVISION`) as the parent. The earlier replay pin omits the V9 supplement. Supply the complete dataset `SHA256SUMS`, its separately reviewed SHA-256 digest, the dataset card, both C5 profile indexes, and every listed C5 pair. Keep the existing index rows in order and append new sessions using the same profile layouts, channel, and annotation vocabulary. Keep all other manifest entries unchanged. The command lists the proposed paths. It cannot verify consent, anonymize a raw capture, or review the card text.

Only for an authorized release, repeat the candidate command with `--publish-reviewed` and authenticated Hugging Face access. It checks the current dataset head against the pinned parent and submits a single commit containing only the reviewed additions, changed indexes, optional card update, and manifest. It then verifies the returned revision anonymously. If readback fails, check the printed revision before retrying. Update the [pin](lib/presence_dataset.py) and run the [Clocked comparison](#clocked-c5-replay) separately.

### Daytime C5 trials

After installing the [replay requirements](#frozen-c5-replay), use the same public daytime recordings for the amplitude and phase studies.

```bash
python tools/analyze_stationary_presence.py --daytime-c5
python tools/analyze_presence_phase.py --daytime-c5 --output-dir .tmp/daytime-phase
```

The 14 independent trials in `session-01` lack absolute timestamps. Compare all empty and occupied trials on the same channel and capture profile. This gives 27 comparisons with shared inputs, so report the weakest pairs and avoid treating the comparisons as independent sessions. The gap is unknown. The phase shuffle uses the Parquet file digest as its seed. Without `--daytime-c5`, both tools use the local Parquet captures and the original time-based pairing.

### Frozen C5 replay

The default [presence catalog](https://huggingface.co/datasets/espectre-dev/presence) contains 347 C5, 74 C6, and 185 S3 recordings. It excludes the separate [C5 profile comparison](#c5-precision-and-bandwidth-replay). The [reader](lib/presence_dataset.py) pins the Hub revision, verifies the SHA-256 manifest, and checks both tables and every selected recording. No Hugging Face login is required. Training and validation of the motion detectors use the separate [motion dataset](#motion-dataset).

From the repository root, use Python 3.14 and a fresh output directory for each run. A standalone environment needs only the replay requirements.

```bash
python -m pip install -r requirements-presence.txt
python tools/analyze_presence_motion.py --smoke-c5 --output-dir .tmp/experiments/c5-smoke
python tools/analyze_presence_motion.py --frozen-c5 --output-dir .tmp/experiments/c5-reference
python tools/analyze_presence_motion.py --frozen-c5 --session-id session-08 --output-dir .tmp/experiments/c5-validation
```

| Mode | Sessions | C5 files | Expected updates |
| --- | --- | ---: | ---: |
| Smoke | Daytime trials and guided walk in `session-01` and `session-04` | 15 | 186 |
| Reference | `session-01` through `session-07` | 162 | 8,729 |
| Validation | Later occupied night in `session-08` | 106 | 6,242 |

Each mode checks the input files, grouping, and pairs of pre-entry and final votes for the [frozen occupancy candidate](../docs/FEATURES.md#frozen-c5-occupancy-candidate). The expected decisions come from the original traces with the public session IDs. The validation command rejects development sessions. It never fits a model or updates the reference.

Set `HF_HUB_CACHE` to choose a cache directory. With a warm cache, set `HF_HUB_OFFLINE=1` to replay without network access. Alternatively, pass `--dataset-dir PATH` to `analyze_presence_motion.py` for an offline copy of the exact published revision. The directory must contain `SHA256SUMS`, `recordings.parquet`, `annotations.parquet`, and the selected files under `captures/`. Missing or changed inputs fail verification. A private catalog or a different release cannot substitute for these files.

- `manifest.json` records the successful run's parameters, dataset revision, input identities, and decision digest.
- `windows.csv` includes the reference verdict, motion support, spatial evidence when needed, the vote before entry checks (`prior`), the final vote (`candidate`), and the reason for a veto.
- `summary.csv` groups decisions by block and continuous run. Each positive update represents 5 s. Review the weakest block for each band. Interpret positive counts against the recorded occupancy notes, especially for `mixed` sessions.

### Clocked C5 replay

Use the [same replay requirements and cache](#frozen-c5-replay) for the [B/BOTH with Clocked reference](lib/clocked_presence.py). Like the [Native C5 detector](../docs/ALGORITHMS.md#experimental-stationary-presence), it combines motion and CSI evidence in one occupancy decision. It needs no empty-room calibration, training data, or ground-truth labels. For reproducibility, the replay uses the frozen High Accuracy settings and keeps the five-second clock across gaps. Live sensing uses the configured motion profile and restarts the detector on stream loss.

```bash
python tools/analyze_presence_motion.py --clocked-c5 --output-dir .tmp/experiments/clocked-controls
python tools/analyze_presence_motion.py --clocked-c5 --session-id session-08 --output-dir .tmp/experiments/clocked-night
python tools/analyze_presence_motion.py --clocked-c5 --session-id session-09 --output-dir .tmp/experiments/clocked-paired-night
```

The first command checks the two empty-room controls (`session-04` and `session-05`). The other two check the C5 traces on separate occupied nights. The 79 C5 recordings in `session-09` produce 4,349 updates across six alternating radio blocks. The 74 concurrent C6 recordings share the same session clock origin and remain outside the C5 replay. The tool rejects `--offsets` because changing the clock origin changes the experiment.

To check all 347 C5 recordings from the pinned public dataset, run the following loop from the repository root with a fresh output directory. It checks 19,538 scheduled updates across 41 blocks. The replay checks both the current decisions and the historical control on identical packet admissions and motion evaluations. Only VHT20 links at 5 GHz use the new entry and rate estimators. The historical control retains the original decision digests for four sessions and the earlier host-verified Python digests for the other five. These are regression checks on the same recordings. See [SDK parity and gaps](../docs/FEATURES.md#clocked-occupancy-comparison) for the three updates without an SDK emission.

```bash
for id in 01 02 03 04 05 06 07 08 09; do
  python tools/analyze_presence_motion.py --clocked-c5 --session-id "session-$id" \
    --output-dir ".tmp/experiments/clocked/session-$id" || exit 1
done
```

In `session-04`, someone walked outside the empty monitored room. The historical HT20 policy reported a [115-second false positive](../docs/FEATURES.md#clocked-occupancy-comparison) that continued after the stop cue. [Balance](../docs/FEATURES.md#ht20-balance-on-c5) reports no ON decisions in this recording. The `motion` column records the motion detector output independently of the guided walk.

- `ticks.csv` includes one row per completed 5 s group from the first admitted packet. Motion can yield `on` immediately at a group boundary. A verdict of `off` requires motion readiness, 60 consecutive valid half-second bins, and a usable noise estimate from the primary shares or an accepted adaptive projection. Without enough evidence for either verdict, `state` is `unknown`. The `valid_bins` count is capped at 110. Compare `state` with `historical_state` to identify changed decisions. The HT20 and VHT20 replays record `primary_cpm` and `secondary_cpm` when available. HT20 can change the order of the spatial peaks to preserve continuity. Compare pairs independently of their order. Neither index identifies a person.
- `summary.csv` counts states and motion by block. A missing group breaks an episode. Partial final groups have no decision. The longest ON run measures reported time, not measured exit latency.
- `manifest.json` identifies the public revision, input files, and per-session checks. The historical, pre-Balance, and current SHA-256 checks cover ordered rows of block, tick number, state (1, 0, or −1), motion, and valid bins. The pre-Balance control includes the VHT20 optimization. Compare `changed_ticks` against the historical reference and `balance_changed_ticks` against the pre-Balance control. A mismatch fails the run before the manifest is written. All nine current sessions must report `checked: true`.

The [Presence replay workflow](../.github/workflows/presence.yml) checks 19 C5 recordings (about 19 MB) on relevant changes. The daytime tools, historical experiments, and Clocked replay share the cache. Run the workflow manually with `full` enabled to replay all 606 captures (about 1.43 GB), both frozen C5 cohorts, and the Clocked night in `session-08`. Run the `session-09` Clocked command separately for the paired night. An exact cache hit for the dataset revision and scope runs offline. Restoring an Actions cache still transfers data to the runner.

### HT20 Balance replay

Use the [Clocked replay requirements](#frozen-c5-replay) to repeat the [HT20 entry and recovery comparison](../docs/FEATURES.md#ht20-balance-on-c5). This experiment compares the previous and current HT20 policies on identical C5 packets at 2.4 GHz with motion votes disabled. Use the [Clocked C5 replay](#clocked-c5-replay) above to include High Accuracy motion votes.

```bash
python -m tools.analyze_ht20_balance --restarts --output-dir .tmp/experiments/ht20-balance
```

Choose a new output directory. The tool fetches 83 files by verified hash and checks the ordered groups and all 9,120 five-second decisions against the historical traces. Use `--dataset-dir PATH` for an offline copy of the pinned snapshot with both top-level indexes, `SHA256SUMS`, and the selected files. The manifest records the revision and digests. In `ticks.csv`, `strict` is the Clocked reference, `balance` is the Native C5 HT20 policy, and `state` is 1 for ON, 0 for OFF, or −1 for unknown. Each decision belongs to the recording containing the last packet before the right boundary. Compare individual links and first detection times in `groups.csv`. The optional `--restarts` adds `restarts.csv` with overlapping cold starts on the same links.

## Visual analysis

```bash
python tools/plot_constellation.py --chip S3 --packets 1000 --grid
python tools/plot_heatmap.py --chip S3 --environment bedroom --detrend
python tools/compare_chips.py --plot
```

Plots help understand the signal, but do not prove detector quality; use replay metrics and gates for that.

## Cache maintenance

Training and replay tools store derived results under `.cache/parquet/` and check the inputs on each run. Set `ESPECTRE_PARQUET_CACHE_DIR` to put those results elsewhere. Both [motion](#motion-dataset) and [presence](#frozen-c5-replay) use the separate Hugging Face cache for downloads. Set `HF_HUB_CACHE` to relocate that cache.

- Production features are cached as complete matrices. Research features are cached one column per feature, so a new variant computes only its own column, and reordering or picking a subset rebuilds nothing.
- Parallel runs wait for each other instead of computing the same entry twice.
- Long fills print `[parquet-cache]` progress on stderr when it is a terminal. `ESPECTRE_PARQUET_CACHE_PROGRESS=0` turns it off, `=1` forces it on, and `ESPECTRE_PARQUET_CACHE_PROGRESS_INTERVAL_S` changes the default 10-second interval.

Pruning removes stale results and leaves the original recordings in place.

```bash
python tools/prune_parquet_cache.py
python tools/prune_parquet_cache.py --artifact ml_replay_rows
```

## Related documentation

- [data collection guide](../docs/ML_DATA_COLLECTION.md): collection labels, metadata, and dataset roles
- [ML training guide](../docs/ML_TRAINING.md): training, model selection, promotion, and export
- [algorithms reference](../docs/ALGORITHMS.md): production detector behavior
- [feature analysis](../docs/FEATURES.md): feature evidence and verdicts
- [Performance report](../docs/performance/README.md): generated detector metrics
- [CLI reference](../docs/CLI.md): supported repository entry points for collection and device workflows
