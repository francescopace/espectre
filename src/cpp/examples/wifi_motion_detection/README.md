# Wi-Fi motion detection with ESPectre

This ESP-IDF project connects to Wi-Fi and logs motion using the ESPectre SDK. It sets up Wi-Fi and the event loop itself; in your own application, connect the sensing controller to the Wi-Fi code you already have.

## Create the project

You need ESP-IDF 5.5.3 or newer, with its environment activated. Pick a version from the [production registry](https://components.espressif.com/components/francescopace/espectre) (tagged releases and release candidates) or the [staging registry](https://components-staging.espressif.com/components/francescopace/espectre) (snapshots of `main` and `develop`, and older prereleases), and put it in place of `VERSION_FROM_REGISTRY`. For staging, also change the registry URL. The copy of this README inside a package already has both set.

```sh
ESPECTRE_VERSION="VERSION_FROM_REGISTRY"
ESPECTRE_REGISTRY_URL="https://components.espressif.com"
idf.py create-project-from-example --registry-url "$ESPECTRE_REGISTRY_URL" "francescopace/espectre=$ESPECTRE_VERSION:wifi_motion_detection"
cd wifi_motion_detection
```

The example's `main/idf_component.yml` pins the SDK version and registry. If an older staging example lists only a version, add `registry_url: https://components-staging.espressif.com` under `francescopace/espectre`.

The example runs without MQTT or an HTTP server. To add either service, see the [optional SDK capabilities](https://github.com/francescopace/espectre/blob/main/docs/SDK.md#optional-capability-groups). Choose the ESP-IDF console for your board or add TinyUSB yourself.

## Build and run

In the project folder, pick your chip (ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C5, or ESP32-C6). For ESP32-C3:

```sh
idf.py set-target esp32c3
idf.py menuconfig
idf.py build
idf.py -p YOUR_PORT flash monitor
```

In menuconfig, set your SSID and password under **ESPectre example** (a BSSID is optional). They are saved in the local `sdkconfig`: never commit or share it. CSI and the Lightweight detector are on by default; change the detector and other settings under **ESPectre Sensing**.

How it works:

- It registers a log sink, starts NVS and Wi-Fi, sets up the sensing controller, and connects. One task handles both Wi-Fi and sensing events.
- The Wi-Fi service waits for `runtime.traffic_allows_radio_work()` before changing the station or scanning. The example holds traffic restarts while this work is pending.
- The service rejects scan requests during SDK recovery scans. If you start scans yourself, wait for `runtime.wifi_scan_allowed()`.
- If the connection drops, it retries eight times in a row, then waits 30 seconds and tries again, so it recovers even after a long outage. Keep calling both `loop()` methods meanwhile.
- To stop, call `runtime.shutdown()`. Keep calling `runtime.loop()` until `runtime.traffic_allows_radio_work()` returns `true`, then call `wifi.shutdown()`. Keep the Wi-Fi strings valid until then (the example uses static strings).
- Motion is reported only when `ready_to_publish` is true. After startup or Wi-Fi recovery, Lightweight calibrates and High Accuracy waits for a full feature window.
- Without credentials, it logs what to set and stops.

## Validate on hardware

A successful build does not prove it works. On the board, check that:

- the log shows the expected SDK version;
- Wi-Fi connects and sensing becomes ready;
- moving and standing still switch between motion and idle;
- after restarting the access point, sensing becomes ready again.

Save a short log for each check.

## Optional service build checks

CI builds this example with each optional SDK service group, and with all of them. For those builds it adds a link check that the example itself does not contain.

## License

The package is GPL-3.0-only; a separate commercial license is available for closed-source products. See the licensing files and the [SDK guide](https://espectre.dev/sdk/).
