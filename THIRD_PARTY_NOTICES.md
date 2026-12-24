# Third-party notices

This file records third-party material distributed directly by the ESPectre repository. It does not replace the upstream license text. Published GitHub firmware releases group the build-specific SPDX SBOMs, notices, and license archives generated for each image into `firmware-compliance-<channel-or-version>.zip`. The ESPectre website stages the same files next to their corresponding firmware images.

## Firmware frameworks

ESPectre firmware can be built with the following frameworks and components. They are downloaded by their owning build systems rather than copied into the ESPectre SDK source bundle.

| Component | Role | License used by ESPectre | Commercial firmware |
| --- | --- | --- | --- |
| ESP-IDF | ESP32 framework, Wi-Fi, networking, TLS, MQTT, OTA, RTOS integration, and the BLE/NimBLE stack used by Matter | Apache-2.0 with bundled permissive third-party components | Compatible; preserve the build-specific notices |
| ESP-IDF mDNS component | Direct DNS-SD advertisement and peer-assisted discovery in the C++ frontends and SDK Direct group | Apache-2.0 | Compatible; preserve the build-specific notices |
| ESP-MQTT | MQTT transport for Native and the optional SDK MQTT group, bundled with ESP-IDF 5.5 and resolved separately as `espressif/mqtt` on ESP-IDF 6 | Apache-2.0 | Compatible with both licensing tracks. Preserve the build-specific notices. |
| TinyUSB | MicroPython USB CDC console on ESP32-S2 | MIT | Compatible; preserve the license text |
| Improv Wi-Fi SDK for C++ | Shared Improv Serial framing for Native and Matter | Apache-2.0 | Compatible; the Native and Matter frontend manifests pin `improv/improv` from the ESP Component Registry |
| esp-matter and Matter SDK | Matter frontend | Apache-2.0 | Compatible; preserve `NOTICE`, and do not imply Matter certification or trademark rights |
| Arduino core for ESP32 | Platform for sketches that use the Arduino library; installed by the Arduino IDE or CLI, not shipped with the library | LGPL-2.1 | Compatible; the firmware distributor must meet the LGPL notice, source, and relinking obligations for the core |
| ESPHome C++ runtime | ESPHome frontend | GPL-3.0-only | Not included in the commercial track; ESPHome firmware is GPLv3-only |
| ESPHome Python tooling | ESPHome code generation and build tooling | MIT | Build-time only |

The upstream Matter [NOTICE](src/cpp/frontend/matter/third_party/esp_matter/NOTICE) is preserved with the Matter frontend and included in every Matter firmware license archive.

ESP-IDF and esp-matter contain additional permissively licensed components. Each per-build `*-third-party-licenses.zip` contains the license files collected from the linked component set, while the adjacent `*-sbom.spdx.json` records the firmware checksum and package and component inventory.

ESP-IDF 6.1.1 includes TF-PSA-Crypto 1.1.1. Its source inventory covers the bundled mldsa-native tree, including CC-BY-4.0 documentation and MIT-0 license options in proofs and tests. The firmware audit recognizes those terms in the file-scan conclusion for this upstream package and version. The license archive includes the TF-PSA-Crypto and mldsa-native license files.

Firmware audits fail CI and release checks for incompatible license expressions or incomplete scans. Unidentified licenses remain review warnings. CVE findings are uploaded to GitHub Security through SARIF and do not block firmware builds, snapshots, or releases; triage and dismissals are managed in GitHub Code scanning. A failed SARIF upload fails its CI or release audit job. The CI summary contains license findings only. Snapshot publication still requires a successful source CI run.

## Host-side C++ replay

The C++ test build downloads [Carquet v0.9.0](https://github.com/Vitruves/carquet/releases/tag/v0.9.0), copyright © 2025 Johan HG Natter, under the [MIT license](https://github.com/Vitruves/carquet/blob/v0.9.0/LICENSE). CMake verifies the source archive against a pinned SHA-256 digest. The test executables use the host zlib (Zlib), LZ4 (BSD-2-Clause library), and Zstandard (BSD-3-Clause option) libraries. Brotli is disabled. Firmware and SDK bundles do not include these test dependencies.

Carquet includes a [Snappy implementation](https://github.com/Vitruves/carquet/blob/v0.9.0/src/compression/snappy.c) based on Google's Snappy under BSD-3-Clause, copyright 2005 Google Inc. and 2024 carquet contributors. On platforms with OpenMP, CMake can also link the host OpenMP runtime.

Redistributors of the host binaries must retain the applicable copyright and license notices, including the Carquet permission notice and Snappy attribution. PyArrow and huggingface_hub are Apache-2.0 host dependencies.

## Documentation build tooling

The SDK API generator fetches m.css at the revision pinned in `.github/scripts/generate_sdk_api.py`. m.css is MIT-licensed build-time tooling; its source is not included in SDK bundles or the deployed website. Jinja2 and Pygments are installed from `requirements.txt` to run its templates and syntax highlighting.

## Browser dependencies

The production site stages pinned browser assets and the runtime dependencies included in its bundles. `.github/scripts/stage_web_vendor.py` copies each asset together with its upstream license file.

| Package | Version | License |
| --- | --- | --- |
| esptool-js | 0.7.1 | Apache-2.0 |
| atob-lite | 2.0.0 | MIT |
| pako | 2.2.0 | MIT and Zlib |
| @improv-wifi/serial-sdk | 3.1.1 | Apache-2.0 |
| qrcodejs | 1.0.0 | MIT |
| ansi_up | 6.0.6 | MIT |

esbuild is build-time tooling and is not deployed. The npm lockfile also records transitive build and browser packages under Apache-2.0, BSD-3-Clause, ISC, MIT, 0BSD, and zlib terms. Production deployment uses the staged bundles and does not publish `node_modules`.

## Host-side Python environment

`requirements.txt` and `requirements-ml.txt` describe a development and operator environment, not libraries linked into the commercial firmware SDK. Notable non-permissive or weak-copyleft packages include:

- `esptool`, GPL-2.0-or-later, used as a separate flashing and image-merging tool;
- `zeroconf`, LGPL-2.1-or-later, used by the host CLI for discovery;
- transitive MPL and LGPL packages installed by ESPHome and analysis tooling; and
- `paho-mqtt`, available under EPL-2.0 or the permissive Eclipse Distribution License 1.0. ESPectre relies on the EDL option where GPL compatibility is required.

Host-side property tests use `hypothesis` under MPL-2.0.

Redistributors that package the Python environment must reproduce its installed distributions' license files and satisfy their source, relinking, and notice obligations. ESPectre firmware and SDK releases do not redistribute that Python environment.

On macOS, the CSI collector uses PyUSB (BSD-3-Clause) and the Apache-2.0 `libusb-package` wrapper. Its bundled libusb library is licensed under the LGPL v2.1.

## Trademarks, media, and external links

Third-party product names, logos, article thumbnails, video thumbnails, screenshots, and linked media remain the property of their respective owners. ESPectre's GPL or commercial software license does not grant trademark, certification, publicity, or media-reuse rights in that material. In particular, use of Matter trademarks and claims of Matter certification require authorization from the Connectivity Standards Alliance.

The hardware images in [Built with ESPectre](https://espectre.dev/media/#media-built-with-espectre) were resized and converted to AVIF, with cropping or padding as needed. The licenses below apply to the adapted images.

| Image | Source | License |
|---|---|---|
| ESP32-POE | Olimex, [ESP32-POE and ESP32-POE-ISO User Manual](https://github.com/OLIMEX/ESP32-POE/blob/master/DOCUMENTS/ESP32-POE-user-manual.pdf), rev. 2.7 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| NSPanel | [NSPanel Easy](https://edwardtfn.github.io/NSPanel-Easy/nspanel_models.html), © 2026 Edward Firmo | [MIT](docs/web/assets/images/media/nspanel-easy-license.txt) |
| ESP32-S3-BOX-3 and M5Stack AtomS3 | Espressif Systems | [Apache 2.0 and image sources](docs/web/assets/images/media/espressif-images-license.txt) |
| NM-CYD-C5 | [RockBase IoT](https://github.com/francescopace/espectre/blob/66c3a93356b4e0f52ffdae49e1fb6c73533f6538/docs/NM-CYD-C5/c5-espectre.png) | [GPLv3](LICENSE) |
| Feather ESP32-S3 Reverse TFT | Liz Clark, Adafruit, [adafruit_products_5691-01.jpg](https://learn.adafruit.com/assets/123276) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| XIAO ESP32C6 | [Seeed Studio](https://wiki.seeedstudio.com/xiao_esp32c6_getting_started/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
