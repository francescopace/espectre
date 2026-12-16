# Wi-Fi sensing diagnostics with ESPectre

This ESP-IDF project logs one report per second so you can trace traffic from the generator through Wi-Fi channel state information (CSI) capture to the detector. It suggests checks based on the latest readings. You choose all settings in menuconfig. The example runs without MQTT or an HTTP server.

## Create the project

Activate ESP-IDF 5.5.3 or newer. Choose ESPectre 3.2.3 or later from the [production registry](https://components.espressif.com/components/francescopace/espectre) or the [staging registry](https://components-staging.espressif.com/components/francescopace/espectre). Replace `VERSION_FROM_REGISTRY` and, for staging, change the registry URL to `https://components-staging.espressif.com`. Packaged copies of this README already have both values set.

```sh
ESPECTRE_VERSION="VERSION_FROM_REGISTRY"
ESPECTRE_REGISTRY_URL="https://components.espressif.com"
idf.py create-project-from-example --registry-url "$ESPECTRE_REGISTRY_URL" "francescopace/espectre=$ESPECTRE_VERSION:wifi_diagnostics"
cd wifi_diagnostics
```

## Configure and run

The project targets boards with 4 MiB of flash. Its `partitions.csv` defines a single 2 MiB factory app with no OTA slots. If you have an existing `sdkconfig`, run `idf.py partition-table` to check which layout is active.

Select your chip (ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, or ESP32-C6). The commands below use ESP32-C3.

```sh
idf.py set-target esp32c3
idf.py menuconfig
```

Under **ESPectre example**, set your Wi-Fi SSID and password. Optionally enter a BSSID to use a specific access point. Keep the local `sdkconfig` private because it contains your credentials. Save the settings and replace `YOUR_PORT` with the board's serial port.

If NVS initialization fails, the example logs the error and stops. It leaves the partition intact.

```sh
idf.py build
idf.py -p YOUR_PORT flash monitor
```

Keep the room quiet while Lightweight calibrates. Wait for `ready=yes`, walk across the sensing area, and then stand still. Watch how the score and motion state change.

## Read a report

An illustrative report with the ESP-IDF log prefixes omitted looks like this.

```text
wifi=up ready=yes rssi_dbm=-52 channel=6 calibration=success
state=idle score=0.032 threshold=0.500
detector=lightweight spacing=half_slot on_hits=4 off_hits=3
source=ping target_pps=100 generator_pps=100.0
callback_pps=99.0 accepted_pps=99.0 admitted_pps=98.0 occupancy=98.0%
filtered_pps=0.0 hw_error_pps=0.0 provenance_rejected_total=0
missing_pps=2.0 excess_pps=1.0 stale_pps=0.0 out_of_order_pps=0.0
queue=0/8 drop_pps=0.0 drops_total=0
```

- **Readiness.** `state`, `score`, and `threshold` show `n/a` until the detector is ready. During calibration, `packets` shows progress against the current target, which can increase. Missing link, detector window, or queue information also appears as `n/a`.
- **Traffic.** Rates use packets or slots per second. The first interval after connection can show zeros. `generator_pps` counts successful internal sends. Check for replies if sends continue while `callback_pps` stays at zero. External mode always reports zero internal sends.
- **Capture.** Compare raw callbacks with `accepted_pps` after capture validation. If many frames are filtered, check hardware errors and whether `provenance_rejected_total` increases. Verify that the source and capture profile match your traffic.
- **Timing.** `admitted_pps` counts packets that reach the detector's time slots. `occupancy` is the percentage of slots with valid CSI in its current window. It measures data coverage, independent of how many people are in the room. Check missing, excess, stale, and out-of-order rates if coverage stays low.
- **Queue.** `queue` shows waiting frames and capacity. If `drop_pps` stays above zero, move blocking network calls and other slow work out of the loop and callbacks. `drops_total` includes earlier drops.

## Compare settings

Change one option at a time under **ESPectre Sensing**, rebuild, and flash again. Compare several reports at the same location after startup.

| Option | What to try |
| --- | --- |
| Detection profile | Lightweight calibrates in a quiet room. High Accuracy warms up without threshold calibration and reports `calibration=n/a`. |
| Traffic generator mode | Start with PING. If replies are sparse, try DNS over UDP or TCP only with a local resolver. Wi-Fi raw is available with Automatic or LLTF capture on supported chips, excluding ESP32-C6. External source requires a separate sender. |
| CSI sample spacing | Start with Half slot. If frames arrive in bursts and slots go missing, compare Distinct timestamps. |
| Motion-on hits and Motion-off hits | The defaults require four consecutive readings to enter motion and three to clear it. Increase a count to suppress brief changes or decrease it for faster transitions. |

`main/app_main.cpp` uses `make_runtime_sensing_config_from_kconfig_with_hit_limit()` to accept 1 through 255 hits per transition. The task calls `wifi.loop()` and `runtime.loop()` between reports. It reads `runtime.snapshot()` for readiness, `runtime.diagnostics_sample()` for recent rates, and `runtime.diagnostics()` for cumulative counters and queue depth.

## License

The package is GPL-3.0-only. A separate commercial license is available for closed-source products. See the licensing files and the [SDK guide](https://espectre.dev/sdk/).
