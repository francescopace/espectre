# ESPectre C++ Agent Rules

## Architecture And Placement

- Write firmware against ESP-IDF APIs, not the Arduino core. `frontend/arduino/` only packages the SDK as an Arduino library. Write `C++`17: the code must also build as `C++`20 (ESPHome) and `C++`23 (the ESP-IDF default).
- Keep shared `core` and `runtime` code frontend-agnostic.
- Follow ESPHome component conventions only inside `frontend/esphome/`. Do not assume ESPHome-specific patterns apply to Matter, Native, Arduino, or shared runtime code.
- Use `ESPECTRE_LOGD`, `ESPECTRE_LOGI`, `ESPECTRE_LOGW`, and `ESPECTRE_LOGE` in shared `core` and `runtime` code so frontends own the logging backend. Frontend-specific ESP-IDF code may use `ESP_LOG*` directly. Do not add blocking work in firmware `loop()` paths or callbacks.
- Keep Wi-Fi event handlers and CSI callbacks log-free and defer processing to `loop()`. Use `PendingEvent` when only the latest value matters. Use `PendingQueue` for ordered events or individual frames and handle overflow explicitly. Logging from the `sys_evt` task once overflowed its stack.
- Place algorithms and the CSI format in `core/`, platform-agnostic contracts in `runtime/`, ESP-IDF, FreeRTOS, or lwIP code in `runtime/esp_idf/`, and single-frontend code in `frontend/<name>/`.
- Portable shims may live in `runtime/`, or in `core/` when `core` depends on them, only when they guard SDK includes behind `ESP_PLATFORM` or `__has_include` and degrade cleanly on host builds.
- Headers in `core/` and `runtime/` must not include headers from `runtime/esp_idf/`.
- Use `snake_case` basenames, and give a header and implementation of the same unit the same basename. Name the file after its primary class (`CsiCaptureService` -> `csi_capture_service.h`).
- Boundary interfaces live in the shared layer as `<name>.h`; implementations live in the owning layer as `<name>_<variant>`.
- Use `_service` for start/stop lifecycle, `_transport` for data transport, `_bindings` for a mockable external-stack boundary, `_frontend` for a runtime listener adapter, and `_helpers` for domain-prefixed free functions. Do not introduce new `_manager` files.
- Generic basenames such as `utils`, `helpers`, and `common` require a domain prefix or genuinely cross-cutting, homogeneous content.
- Core files with a Python counterpart keep the same basename, including `threshold`, `csi_features`, and `ml_weights`.
- Do not edit `ml_weights.h` manually; regenerate it through the training workflow.

## Published SDK Surface

- Treat everything reachable from `espectre_sdk.h` as the published SDK surface.
- Keep detectors and temporal sampling for applications that capture CSI themselves in `espectre_core_sdk.h`, the ESPectre Protocol, its JSON, diagnostic fields, and transport contracts in `espectre_protocol_sdk.h`, optional ESP-IDF integration services in `espectre_services_sdk.h`, and the MQTT backend in `espectre_mqtt_sdk.h`. Their public methods and configuration types are supported SDK contracts. Keep the sensing facade free of protocol and optional platform service headers.
- First-party frontends must use public SDK headers and support `ESPECTRE_SDK_ROOT` to build against an extracted SDK bundle. Keep firmware-only sources, including Improv Serial, in the frontend source lists.
- Adding a public type requires updating the facade include and the `Doxyfile` INPUT list in the same change. `test/python/contracts/test_sdk_surface_invariants.py` checks the public surface, and SDK reference generation verifies that every supported header appears in the generated XML. Keep `docs/SDK.md` focused on installation and integration; detailed contracts belong in public header comments and `sdk_integration.dox`.
- Forward declarations are acceptable, but every public definition must still arrive through the facade. A type an integrator can name in a signature but cannot construct is a broken surface.
- Follow the [SDK versioning policy](../../docs/SDK.md#versioning) for `IRuntimeListener` and other public interfaces. Keep patch additions opt-in and preserve existing signatures, defaults, validation limits, and documented behavior. Give new callbacks a default implementation. Reserve breaking changes to released stable APIs for major releases and include migration notes in `docs/CHANGELOG.md`.
- Document accessors that silently degrade when a build-time option is disabled. Prefer removing a cheap build-time gate over hiding available data.
- Document a member fully or with a brief alone. `WARN_NO_PARAMDOC` is an error, so do not leave partial `@param` documentation.

After changing the published surface, run:

```bash
./test/cpp/run_all_tests.sh -R '^test_sdk_surface$'
.venv/bin/pytest test/python/contracts/test_sdk_surface_invariants.py -q --tb=short
.venv/bin/python .github/scripts/generate_sdk_api.py
```

`generate_sdk_api.py` requires Doxygen 1.18.0, the same version CI installs.

## Detection And Calibration Parity

- For changes to shared detection, calibration, features, preprocessing, or exported weights, run the [owning regression and integration tests](../../test/cpp/README.md#source-ownership) and follow the [required validation](../../docs/ML_TRAINING.md#required-validation).
- Use the primary corpus with the [C++/Python report comparison](../../test/cpp/README.md#performance-report-parity-gate) enabled. `--check-current` verifies report freshness only.

## Review Rules

- Put homogeneous shared behavior in the lowest layer that owns it, keep orchestration out of `core`, and model intentional frontend differences as explicit capabilities.
- Compare ESPHome, Native, and Matter defaults, validation, lifecycle, events, reset behavior, error handling, and capabilities only where the reviewed behavior crosses those frontends. The Arduino library adds only its `ESPectre.h` entry header, so review its `ESPectre` sensor with the SDK in `runtime/esp_idf/`.
- Inspect CSI callbacks, runtime loops, and inference paths for blocking work, allocation, copying, per-element division or modulo, repeated I/O, excessive stack use, oversized buffers, and debug-only work active in release paths.
- Check stale state, incomplete reset, readiness gates, bounds and clamps, null handling, lifecycle ordering, and recovery paths.
- Test shared behavior at the shared layer. Keep frontend-specific tests focused on adapter behavior and declared capability differences.
- For a requested persistent review, follow the [documentation rules for durable records](../../docs/AGENTS.md#durable-records).

## Licensing

- Keep `core`, `runtime`, and the Native, Matter, and Arduino frontends free of GPL-only dependencies. Use permissively licensed components such as Apache-2.0, MIT, or BSD so those layers remain distributable under both licensing tracks.
- Only `frontend/esphome/` may depend on GPLv3 ESPHome components.
