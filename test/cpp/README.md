# Test suite

These CMake and CTest tests run the ESPectre `core`, `runtime`, and `frontend` code on your computer, without a board.

Install the OpenSSL, LZ4, Zstandard, and zlib development libraries. On Debian or Ubuntu, install `libssl-dev liblz4-dev libzstd-dev zlib1g-dev`. With Homebrew, install `openssl@3 lz4 zstd` and use the system zlib.

The device-identity tests use OpenSSL for real SHA-256 behind both the mbedTLS and PSA interfaces, with known test vectors and error cases. Run them with `./test/cpp/run_all_tests.sh -R test_device_identity`.

## Quick start

```bash
# Activate virtualenv (from repo root)
source .venv/bin/activate

# Download and verify the pinned motion recordings before the first replay
python -m tools.lib.motion_dataset

# Configure and run the full host-side suite
./test/cpp/run_all_tests.sh

# Run specific suite
./test/cpp/run_all_tests.sh -R test_motion_detection

# Override automatic logical-CPU detection when needed
CTEST_PARALLEL_LEVEL=2 ./test/cpp/run_all_tests.sh
```

## Mutation testing

Run the sensing campaign from the root of a Git checkout. In addition to the host dependencies, install Clang with AddressSanitizer and UndefinedBehaviorSanitizer. Ninja speeds up incremental builds. On Ubuntu, install `clang`, `libclang-rt-dev`, and `ninja-build`.

```bash
.venv/bin/python test/cpp/run_mutations.py --min-score 95 --min-critical-score 100
```

The [site discovery code](mutation_sites.py) reads Clang's syntax tree for selected detector, calibration, and sampler functions. The current 133 mutations include 51 comparison changes, 39 logical changes, 27 arithmetic changes, 14 increment or decrement changes, and two substitutions of a warm reset for a cold reset. New matching operators enter the campaign automatically.

Discovery checks each file separately. The minimums are 12 changes in Lightweight, 11 in High Accuracy, 3 in the base detector, 32 in calibration, and 75 in the sampler. A missing function, a count below any minimum, or a missing critical change invalidates the run. When refactoring a decision, follow it into any new helper and review which operators disappeared before updating the minimums.

The [runner](run_mutations.py) uses two isolated CMake builds by default. Use `--jobs 1` to reduce memory use. Each worker checks the original code before and after its batch. For each change, it rebuilds and runs `test_lightweight_detector`, `test_high_accuracy_detector`, and `test_core_helpers`. A failed assertion or an explicit sanitizer report of an out-of-bounds access detects a mutation. Build failures, timeouts, unexplained crashes, and invalid test summaries fail the run without awarding credit.

CI checks both percentages before rounding.

| Check | Minimum | What counts |
|---|---:|---|
| Full campaign | 95% | At least 127 of the current 133 changes, including all survivors in the denominator |
| Critical subset | 100% | All 12 changes to detector thresholds, sample counts, resets, calibration limits, sampler occupancy, packet age, and gap handling |

Each critical mutation also counts once in the full campaign. Missing one critical change fails CI even if every other change is detected.

### Cross-language regression tests

The [C++ readiness test](support/detector_state_contract.h) and the [Python Lightweight test](../python/micro/test_lightweight_detector.py) simulate a missing sample in a single feature stream. The detector must wait for both streams to meet their occupancy requirements before evaluating motion.

The sampler tests advance a 100-slot window by 99 slots, then by exactly 100. The first advance expires individual slots. The second must clear the whole window without inspecting the old cells individually. The [C++ test](suites/core/test_core_helpers.cpp) counts loop visits under `ESPECTRE_TEST_TEMPORAL_EXPIRY`, and the [Python test](../python/performance/test_runtime_policy.py) counts indexed reads. This check is independent of machine speed. Firmware builds contain no counter.

### Interpreting survivors

For each survivor, look for a reachable input that changes an observable result. The [Python campaign](../../CONTRIBUTING.md#sensing-properties-and-mutation-testing) uses the same rule.

Both campaigns still count the change from `>` to `>=` when tracking the maximum startup metric. On a tie the original keeps the first maximum and the mutant keeps the last. With `+0.0` and `-0.0` the stored sign can differ, but the numerical threshold and motion decision remain the same.

## Test suites

The registered targets are grouped by the layer they exercise:

- Core: `test_utils`, `test_core_helpers`, `test_hampel_filter`, `test_lightweight_detector`, and `test_high_accuracy_detector`
- Runtime: `test_traffic_generator`, `test_traffic_generator_s2`, `test_traffic_generator_ampdu`, `test_traffic_generator_auto`, `test_traffic_generator_s2_auto`, the `test_traffic_generator_c5_*` variants (ESP-IDF 5.5.3–5.5.7 and 6.1.0–6.1.2, including simulated patch versions), `test_runtime_helpers`, `test_frontend_sysinfo_helpers`, `test_periodic_sensing_status_logger`, `test_device_identity`, `test_device_identity_psa`, `test_ota_service_https`, `test_runtime_frontend_controller`, `test_sdk_surface`, `test_runtime_detector_switch`, `test_wifi_lifecycle`, `test_wifi_lifecycle_s2`, `test_wifi_lifecycle_auto`, `test_wifi_lifecycle_ampdu`, `test_wifi_lifecycle_6m`, `test_wifi_lifecycle_dual_band`, `test_pending_event`, `test_wifi_provisioning_service`, `test_device_config_store`, `test_espectre_protocol`, `test_csi_pipeline`, `test_csi_frame_identity`, `test_csi_frame_identity_c5`, `test_csi_traffic_service`, and `test_udp_listener`
- Integration with real CSI: `test_motion_detection`, `test_long_recordings`, `test_low_rssi`, `test_empty_rooms`, and `test_packet_rate_adaptation`
- Frontend: `test_emulator_csi_replay`, `test_native_frontend_lifecycle`, `test_native_direct_frontend`, `test_native_mqtt_frontend`, `test_home_assistant_mqtt_frontend`, `test_native_frontend_ota`, `test_recovery_button_service`, and `test_matter_frontend`

The authoritative list is `test/cpp/suites/CMakeLists.txt`; the list above is for reading.

- Normal runs and the performance-report parity gate build `RelWithDebInfo`, so replay-heavy tests run fast but keep debug info and assertions. Coverage builds use `Debug` for accurate line mapping.
- The launchers use all CPU cores. Set `CTEST_PARALLEL_LEVEL` to use fewer.
- `test_packet_rate_adaptation` replays the first 60 seconds at 120, 100, and 80 pps. These are test rates, not a minimum supported rate.

### MQTT and Direct HTTP parity

`test_native_direct_frontend` compares serialized results for all seven shared commands on fresh host fixtures. It checks acceptance and application codes for both transports, including unsupported settings, busy operations, incorrect JSON types, and values around documented limits. For successful diagnostics, it compares the HTTP body with the MQTT `data` object for the catalog and selected fields.

The sensing test exercises 127 nonempty combinations of seven groups of fields. The two motion hit counts form one group because they must be set together. A fixed seed varies field order and selects one field to invalidate in each combination.

### Dataset test matrix

Each of the `normal`, `reserved`, `weak`, `empty`, `long`, and `packet_rate` checks runs for every chip (ESP32, C3, S2, S3, C5, C6), named `test_<suite>.<gate>.<chip>`. Filter them with the labels `performance`, `chip:<chip>`, and `dataset:<gate>`.

A case is skipped (exit code 77) only when there is no dataset for that chip and check. A broken catalog, pair, or file, or a failed replay, is a failure. Run the executables without arguments for a summary of all chips.

### Source ownership

Each source file has one main test suite, listed in `coverage_ownership.json`; a Python test checks that no file is missing, duplicated, or outdated. Integration and parity suites use that code without repeating its constants.

| Production source | Primary test owner | Separate integration or parity gate |
|---|---|---|
| `src/cpp/core/utils.*`, feature helpers, CSI format helpers, and `temporal_csi_sampler.*` | `test_utils`, `test_core_helpers` | `test_motion_detection` only for replay metrics |
| `src/cpp/core/hampel_filter.*` | `test_hampel_filter` | Detector replay suites run it without duplicating filter expectations |
| `src/cpp/core/lightweight_detector.*` | `test_lightweight_detector` | `test_motion_detection`, `test_long_recordings`, `test_low_rssi`, and `test_empty_rooms` |
| `src/cpp/core/high_accuracy_detector.*` and generated weights | `test_high_accuracy_detector` | `test_motion_detection`, `test_long_recordings`, and `test_empty_rooms` |
| Shared runtime contracts, policies, configuration, CSI pipeline, and protocol | The matching `test_runtime_*`, `test_device_config_store`, `test_espectre_protocol`, `test_csi_*`, or service suite | `test_packet_rate_adaptation` for quantified cadence behavior |
| Published SDK facade | `test_sdk_surface` | Python `test_sdk_surface_invariants.py` checks facade and documentation registration |
| Arduino sensor adapter | `test_arduino_adapter` | The host shim supplies runtime events |
| Emulator CSI replay | `test_emulator_csi_replay` | The `.active` case runs in a separate process because the firmware caches the emulator check |
| Native and Matter adapters | The matching frontend suite | Full firmware builds validate SDK-specific integration, and the ESPHome add-on |

Add new regression tests to the owning suite. Create a new suite only for a new subsystem, or an integration with its own setup and failure modes.

### Target metrics (motion detection)

- **Recall** above 95% on every chip (motion is detected).
- **False-positive rate** below 5% on every chip (no false alarms).

See the [performance report](../../docs/performance/README.md) for results per chip and detector.

### Performance report parity gate

`tools/generate_performance_report.py` builds `test/cpp/build`, runs `test_motion_detection` and `test_long_recordings`, and compares their `selection + holdout` results with the Python numbers before writing the report. If they differ, it fails and lists the mismatched chip, detector, and metric. (The suites also replay `train` recordings, but those are not part of the comparison.)

The C++ Unit Tests job runs the same comparison on the primary CSI corpus when sensing code, replay tools, tests, or data change. It also runs when CI has no reliable comparison base. CI skips the report-only resource benchmark and augmented replays, and leaves the published report unchanged.

These two suites only check that replay counts and output are correct. The numeric targets are enforced by `test_validation_real_data.py::TestPerformanceMetrics` and by the report.

High Accuracy replays each paired file with independent filter and feature history, matching the per-file Python row cache. Lightweight retains its calibrated session adaptation across the static and motion phases. Both start each file on a fresh temporal admission grid.

## Real CSI data

The host tests use [Carquet](https://github.com/Vitruves/carquet) to read the same Parquet files as the Python replay. CMake downloads the pinned reader and verifies its SHA-256 digest. The reader is linked only to the host tests.

Run the download command in [Quick start](#quick-start) after a fresh clone or a change to the pinned dataset. The tests read the local catalog in `data/recordings.json` and the recordings in `data/empty/`, `data/static_presence/`, and `data/motion/`. After setup, they work offline. The High Accuracy inference tests use the separate reference vectors in `data/auto_generated/ml_test_data.parquet`, which ship with the model.

## SDK backward compatibility

Run the same compatibility check as CI from the repository root. The checkout must contain the release commits pinned in [the CMake test configuration](suites/CMakeLists.txt).

```bash
cmake -S test/cpp -B .cache/sdk-compat -DESPECTRE_TEST_SDK_COMPATIBILITY=ON
cmake --build .cache/sdk-compat --target sdk_compatibility --parallel 2
ctest --test-dir .cache/sdk-compat -L '^sdk-compatibility$' --no-tests=error --output-on-failure
```

CMake reads the released SDK, traffic service, protocol, and Direct bridge tests from Git, including the old traffic generator implementation. They compile against the current headers and link to the current host libraries. CI runs them after coverage and mutation testing so the results stay separate. A missing release commit or test file fails configuration.

The same build compiles the Native frontend, Direct, MQTT, Home Assistant, and command adapters against SDK 3.2.3 headers. It checks [external SDK compatibility](../../docs/CLI.md#building-against-an-sdk-bundle) without local uploads, presence events, shared scheduling, or band control. This check covers compilation of the adapters only. The compile check keeps the two SDK versions in separate targets.

## Code coverage

Run the host-side suite with coverage instrumentation:

```bash
./test/cpp/run_coverage.sh
```

It uses your compiler (Apple Clang and `llvm-cov` on macOS) and prints line, function, and branch coverage overall and for `core`, `runtime`, and `frontend`.

To get the same numbers as CI (GCC 13 on Linux/amd64, in Docker):

```bash
./test/cpp/run_gcc13_coverage.sh --ci
```

CI checks the [minimum coverage](coverage-thresholds.json) for each layer independently. The C++ badge displays runtime line coverage. Its color reflects all three layers.

| Layer | Lines | Functions | Branches |
|---|---:|---:|---:|
| Core | 90% | 95% | 70% |
| Runtime | 90% | 90% | 60% |
| Frontend | 85% | 90% | 50% |

Every source marked `host_test` in [the test ownership list](coverage_ownership.json) must have line data in the report. The host suite instruments the Arduino sensor, both replay sources, and the USB console with a simulated Serial/JTAG driver. Sources marked `firmware_build` and code compiled only for the device are outside this check.

The Docker image uses `linux/amd64` even on Apple Silicon. GCC can give the same name to different lambdas in the USB CDC and host builds. The runner uses `gcovr --merge-mode-functions=separate` to count each source location independently. With `--ci`, the runner keeps `coverage.lcov` and `coverage-summary.json` in `.cache/reports/coverage/cpp/`.

## Project structure

```
test/cpp/
├── cmake/              # Shared CMake modules for the host-side suite
├── mocks/              # ESP-IDF / ESPHome host-side fakes
├── suites/             # Test suites grouped by layer
│   ├── core/
│   ├── runtime/
│   ├── integration/
│   └── frontend/
├── support/            # Harness, datasets, runtime shims, and in-memory traffic fakes
├── CMakeLists.txt      # Host-side test entrypoint
├── coverage-thresholds.json  # Minimum coverage for each C++ layer
├── coverage_ownership.json   # Host tests and firmware builds for each source
├── gcc13-coverage.Dockerfile  # Canonical Linux/GCC coverage environment
├── run_all_tests.sh    # Parallel build and test launcher
├── run_gcc13_coverage.sh      # Docker-backed canonical GCC 13 coverage runner
└── run_coverage.sh     # Coverage script
```

Production code under test lives outside `test/cpp/`:

- `src/cpp/core/` for reusable detection logic
- `src/cpp/runtime/` for the shared runtime contract and `src/cpp/runtime/esp_idf/` for the current runtime orchestration
- `src/cpp/frontend/matter/espectre/` for the Matter adapter and surface mapping

Traffic and UDP-listener tests use the in-memory fakes in `support/csi_traffic_fakes.h`. Tests must never open real UDP sockets; the real network code is checked by the firmware builds.

## Adding new tests

Create `test/cpp/suites/core/test_my_feature.cpp`:

```cpp
#include "test_harness.h"

void setUp(void) {}
void tearDown(void) {}

void test_example(void) {
    TEST_ASSERT_EQUAL(1, 1);
}

int process(void) {
    UNITY_BEGIN();
    RUN_TEST(test_example);
    return UNITY_END();
}

#if defined(ESP_PLATFORM)
extern "C" void app_main(void) { process(); }
#else
int main(int argc, char **argv) { return process(); }
#endif
```

Register the file in `test/cpp/suites/CMakeLists.txt` and run it with `ctest --test-dir test/cpp/build -R test_my_feature`.
