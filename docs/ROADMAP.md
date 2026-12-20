# Roadmap

## Release plan

| Milestone | Status | Product outcome |
| --- | --- | --- |
| **v3.3.0** | In progress | Add stationary presence as a distinct sensing output, upgrade to Matter 1.7, and move official ESPHome images to the built-in component |
| **v3.4.0** | Planned | Estimate room occupancy from Wi-Fi alone, add optional sensor fusion with mmWave radar and PIR, and expose the SDK to C applications |
| **v4.0.0** | Planned | Coordinate sensing nodes on the local network |
| **v4.1.0** | Planned | Add an optional, self-hostable relay for remote access |
| **v4.2.0** | Demand-gated | Add optional fleet, history, update, and alert workflows |
| **v5.0.0** | Exploratory | Adopt IEEE 802.11bf or an equivalent sensing backend |

## v3.3.0 - Stationary presence detection

**Product outcome**: tell a room with someone sitting still apart from an empty room, as a new result separate from motion. No identification, counting, or precise location.

It also moves official ESPHome images to the `espectre` component built into ESPHome, with the `espectre_direct` add-on for the Direct API, and removes the external component.

Try [Motion & presence](https://espectre.dev/tools/monitor/) in Demo mode. For live readings, use [Native firmware for ESP32-C5](SETUP.md#official-images-and-personal-builds) that advertises the `presence` event over Direct. Devices running 3.2.3 still report motion only. Releasing stationary presence requires passing the validation gates below and in the [research pipeline](#research-pipeline).

**Items**:

- [x] Verify [official signatures](RELEASING.md#release-validation) for Native and ESPHome on all six targets and confirm that the release branch build leaves all three OTA catalogs unchanged.
- [x] Restrict creation, updates, and deletion of single-level `release/*` branches to repository administrators.
- [x] Support a signed local Native upload through Direct HTTP and the CLI. Exclude concurrent Wi-Fi changes and raw collection.
- [x] Verify the signed `develop` catalog upgrade on one Native ESP32-C5 and [local OTA uploads](../src/cpp/frontend/native/README.md#local-ota-uploads) on two. Confirm that settings survive both reboots and sensing resumes.
- [ ] Verify that testers can install the Native ESP32-C5 presence build from the `develop` channel in [Device settings](https://espectre.dev/tools/device-settings/) over OTA, without downloading a firmware file or using the CLI.
- [ ] Repeat the Native catalog upgrade and local upload on Xtensa hardware.
- [ ] Interrupt a Native OTA transfer and verify recovery on hardware before relying on remote-only updates.
- [ ] Measure HTTP server stack headroom during successful and rejected local uploads on Xtensa and RISC-V.
- [x] Suppress VHT multi-user feedback on 5 GHz capable stations and include the Wi-Fi association wrapper in host coverage. Keep the existing single-user and HE settings.
- [ ] Repeat the [C5 feedback comparison](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5-vht-multi-user-feedback) on other access points and frontends. Check CSI rate and reconnection after provisioning and roaming.
- [x] Reduce the cost of full Direct diagnostics reads while preserving the shared response format.
- [ ] Ship the capture profile, CSI rate, and window changes that the presence detector depends on (R1 to R3 in the [research pipeline](#research-pipeline)), with C++/Python parity
- [x] Enable [experimental stationary presence](../src/cpp/frontend/native/README.md#experimental-stationary-presence) on Native ESP32-C5 at any supported CSI target rate. Run the SDK detector independently of connected clients and show the result separately from motion in the web monitor over Direct.
- [ ] Measure cold starts in occupied rooms, sustained false positives in empty rooms, and time to clear after the last person leaves on independent C5 links, including Wi-Fi Raw (LLTF) and External (HT20 and VHT20)
- [ ] Validate stationary presence across representative hardware, packet rates, and environments using paired same-session evidence
- [ ] Promote a scale-invariant Presence-versus-Empty detector only if it generalizes across the required false-presence and missed-presence gates
- [ ] Add the validated presence state to the shared runtime, protocol, maintained frontends, and user-facing privacy guidance without changing the meaning of the existing motion state, the Matter occupancy attribute, or the Home Assistant motion entity
- [ ] Upgrade the Matter frontend to Matter 1.7 on all supported targets. Keep `OccupancySensing.Occupancy` with `kRFSensing` and verify both state changes and automation triggers in Apple Home, Google Home, and Home Assistant.
- [ ] Reassess SDK support for `AmbientContextSensing.HumanActivityDetected`. Test whether each of the three controllers displays the state and can trigger automations from it. Update the [controller validation records](../src/cpp/frontend/matter/README.md#controller-validation-records) before deciding whether to expose it separately.
- [x] Enable the `traffic_generator_target_mac` text entity and its Direct control by default in ESPHome images and examples that support `wifi_raw`
- [x] Add temporary ESP32-C5 band selection to ESPectre Manager, Native MQTT and Direct, and the built-in ESPHome examples. Native [restores the previous policy locally](CSI.md#esp32-c5-band-selection-on-hardware) if the 60-second trial expires. ESPHome uses its configured Wi-Fi recovery.
- [x] Pin ESPHome 2027.1.0-dev for development and set the minimum version to 2026.12.0 for all examples
- [ ] Once ESPectre SDK 3.2.3 is published and ESPHome merges the motion hit limit PR, update the ESPHome pin and documentation to raise the maximum for `motion_on_hits` and `motion_off_hits` from 20 to 255. Verify the 1–255 range in YAML, Home Assistant, and Direct. Keep the defaults at 4 for ON and 3 for OFF.
- [ ] Switch [the ESPHome dependency](../requirements.txt) to a stable 2027.1.x release with the [ESP32-C5 Wi-Fi band selector](https://github.com/esphome/esphome/pull/24226), the [fix that preserves the selected band when the SDK restarts](https://github.com/esphome/esphome/pull/24286), the higher motion hit limits, and ESPectre SDK 3.2.3 or later. Check mDNS compatibility and rebuild signed images for all six targets.
- [ ] On an ESP32-S2 running that stable version with the built-in `espectre` component, check that macOS can reopen the same USB CDC port after flashing and after reset. Verify that Improv Serial returns complete device information and provisioning URLs in responses longer than 64 bytes.
- [ ] Verify that the browser tools and CLI support the same sensing controls on the new official ESPHome images as on the 3.2.x images
- [ ] Upgrade an official ESPectre 3.2.x ESPHome image over OTA to a signed 3.3.0 image built with that stable ESPHome version. After reboot, confirm that both the browser tools and the CLI can reach the device
- [ ] Replace the development MicroPython pin with the first stable upstream release whose tag contains commit `d7af18cf8077` from the [ESP-IDF 6.1 port](https://github.com/micropython/micropython/pull/19725). Verify tag ancestry and rebuild all six Micro-ESPectre targets with ESP-IDF 6.1.1 before releasing ESPectre v3.3.0
- [x] Test shared motion detector, calibration, sampler, and configuration limits in C++ and Python at each boundary and on both sides.
- [x] Compare [MQTT and Direct HTTP command results](../test/cpp/README.md#mqtt-and-direct-http-parity) for all six shared commands. Verify acceptance and application result codes for valid and invalid requests across all 127 nonempty combinations of sensing controls.
- [x] Run the full [C++/Python parity check](../test/cpp/README.md#performance-report-parity-gate) on the primary CSI corpus in CI whenever the sensing pipeline or its inputs change.
- [x] Compare the [Monitor and CLI on an emulated ESP32-S3](../tools/README.md#firmware-integration-checks) with the official ESPHome 3.2.3 image. Verify all eight sensing fields and manual calibration, settings persistence across reconnects and restarts, and live motion and idle states in Chromium.
- [x] Add four playable levels and boss fights to [Spectre & Rose](https://espectre.dev/tools/game/), with a browser demo and motion controls that adapt to the sensor's reporting interval.
- [ ] Rerun the [firmware benchmark](../tools/benchmark_firmware.py) on every supported chip before release

**Exit criteria**: the detector passes its data and performance gates, C++ and Python agree, all frontends report presence the same way, and the documentation says clearly what presence cannot tell. If a candidate misses a gate, record why in the [feature analysis](FEATURES.md) and move to the next one; the release waits until one passes. Official ESPHome images use the built-in component, and the browser tools and the CLI work with them as they do with 3.2 images.

## v3.4.0 - Room occupancy, sensor fusion, and the C API

ESPectre will estimate whether a room is occupied as someone enters, sits still, and leaves. One ESP32 will work with Wi-Fi alone. On devices with additional sensors, the same SDK will optionally combine Wi-Fi observations with millimeter-wave (mmWave) radar, passive infrared (PIR) motion sensing, or both.

### Room occupancy and sensor fusion

- [ ] Combine motion and stationary presence over time to estimate room occupancy. Expose `occupancy` alongside `motion` and `presence` without changing the meaning of either signal.
- [ ] Accept optional motion, stationary presence, and occupancy observations in the shared SDK. Account for source availability, age, and sensor delays. Treat multiple outputs from one radar as related observations.
- [ ] Let the existing ESPHome `espectre` component reference binary sensor IDs from configured radar and PIR components in YAML. Keep hardware drivers in ESPHome and fusion logic in the SDK.
- [ ] Keep estimating occupancy from the remaining sensors when a source becomes unavailable. Report unknown when there is too little evidence to tell whether the room is occupied.
- [ ] Compare Wi-Fi alone, each external sensor alone, a simple OR rule, and sensor fusion against independently labeled, synchronized recordings across rooms and devices. Measure false occupancy, missed occupancy while seated, entry latency, and time to clear after exit.

**Release criteria** — Set error and latency limits before testing. Wi-Fi alone must meet those limits. Ship fusion only for configurations that meet the limits and measurably improve on the individual sensors and the OR rule. Verify behavior during startup, sensor loss, and recovery, and check C++/Python parity on the same recordings.

### C API for the ESPectre SDK

The [ESPectre SDK](SDK.md) will support ESP-IDF applications written entirely in C. A thin C wrapper will call the shared sensing engine, which still requires C++17 or later to build.

- [ ] Support both Lightweight and High Accuracy, including detector configuration and recalibration where available.
- [ ] Expose motion, stationary presence, occupancy, readiness, and fault callbacks. Support optional external sensor inputs, diagnostics, and raw CSI access.
- [ ] Publish a C example that uses the application's existing Wi-Fi connection.

The initial C API excludes MQTT, Direct HTTP, discovery, and provisioning.

**Release criteria** — CI compiles and links the C example against the packaged SDK for every supported target. Given identical inputs, the C and C++ APIs report the same results, events, and errors.

## v4.0.0 - Local cooperative sensing

**Product outcome**: nearby ESPectre devices work together as one local system, while each still works on its own.

**Limits**: no account, relay, or Internet connection needed. Devices share only results and health, never raw CSI or unnecessary radio identifiers.

**Today**: v3 devices have a stable identity and can find each other to help the browser discover them. ESPectre Manager configures their sensing paths centrally from Home Assistant. Devices do not yet coordinate rooms, trust, or sensing events on their own.

**Scope**:

- Define node identity, room membership, capabilities, trust boundaries, failure behavior, and the minimum derived state shared between nodes
- Select or reject same-Wi-Fi, ESP-NOW, and other candidate paths using measured latency, range, interoperability, airtime, and CSI-quality evidence
- Implement the selected discovery and coordination path, including node health and degraded operation when peers disappear
- Coordinate traffic generation or derived events only when measurements show a benefit without weakening sensing quality, latency, standalone operation, or recovery

**Exit criteria**: working together measurably improves multi-device setups or reduces airtime. A device keeps sensing when its peers or management software go away, and the protocol documents every shared field and failure.

## v4.1.0 - Self-hostable relay

**Product outcome**: reach your devices from outside the home through an optional relay you can host yourself.

**How it works**: the device and the browser both connect to the relay over authenticated WebSockets (WSS). The relay carries controls, status, and results, never raw CSI. Local access keeps working without it.

**Scope**:

- Publish one protocol for the device, browser, self-hosted relay, and any later managed implementation
- Define device pairing, revocable credentials, authorization, origin policy, bounded queues, heartbeat, reconnect and resume behavior, rate limits, and credential recovery
- Provide a self-hosted deployment with complete operator documentation and no dependency on `relay.espectre.dev`

**Exit criteria**: devices and browsers reconnect safely, revoked credentials stop working, queues stay bounded, and a relay failure never stops local sensing.

## v4.2.0 - Managed deployment operations

**Product outcome**: an optional hosted service to manage installations with many devices: ownership, status, updates, history, and alerts.

**Starts when**: the `v4.1.0` protocol is stable and real multi-device installations need it. `relay.espectre.dev` uses the public relay protocol, with no private extensions.

**Scope**:

- Add tenants, locations, rooms, device ownership, roles, and accounts
- Ingest derived telemetry and status, support approved remote settings, and store signed release artifacts for OTA workflows
- Add room views, history with retention controls, and email alerts
- Define tenant isolation, abuse controls, observability, regional and retention policy, backup, recovery, service responsibilities, and a reviewed threat model

**Exit criteria**: you can add, watch, configure, and update many devices without sending raw CSI anywhere. Security, privacy, isolation, backup, and recovery reviews pass before launch. Local and self-hosted use never depend on the service.

### Post-launch candidates

- Privacy-preserving passive BLE motion or presence cues without pairing, identity binding, or tracking
- Approximate room-to-room movement views without claims of precise localization
- A server-side Matter bridge or partner integration above the orchestration backend
- Additional notification channels after email is stable

## v5.0.0 - Future hardware and IEEE 802.11bf

**Product outcome**: support the IEEE 802.11bf Wi-Fi sensing standard on future hardware, keeping the protocol, frontends, and tools from v3 and v4.

**Starts when**: an affordable Wi-Fi chip exposes documented 802.11bf (or similar) measurements. There is no date until then.

**Scope**:

- Map standardized measurements into runtime snapshots and events
- Preserve frontend and protocol compatibility
- Measure effects on calibration, false-positive control, and multi-node fusion
- Document migration from ESP32 CSI firmware

**Exit criteria**: the hardware and APIs are available, the new backend passes its sensing and compatibility gates, and existing integrations can switch to it without a second control path.

## Hardware acceleration track

Hardware acceleration is a separate track that starts only with evidence, and does not block any release. ESP32-S3 is the first candidate.

- Profile the pipeline at declared CSI rates, and optimize only measured compute or memory bottlenecks
- Compare optimized and portable paths with the same captures, detector gates, traffic profiles, and benchmark method
- Preserve detector semantics, calibration, protocol and frontend compatibility, and a supported fallback path
- Keep accelerated backends within the existing dual-distribution model, without proprietary-only modules or chip-specific protocol variants
- Claim processing or airtime gains only when end-to-end measurements support them

**Track exit criteria**: the accelerated version is reproducibly faster or leaves more headroom, and passes the same sensing, compatibility, and reliability gates. If it fails, record why and keep the portable version.

## Research pipeline

Research runs in steps. R0 measures stationary presence on today's HT20 capture and sets the baseline. Then come other capture formats (HE20, HT40), higher packet rates, and longer windows, before the presence gate for `v3.3.0`. Presence (R0 and R4) is committed; for the other tracks, stopping or postponing is a valid outcome. Experiments are recorded in the [feature analysis](FEATURES.md), published research in the [literature review](LITERATURE.md).

| Order | Track | Product question | Promotion gate |
| --- | --- | --- | --- |
| R0 | **HT20 stationary-presence baseline** | How well does today's HT20 capture tell a still person from an empty room in the same session? | A predeclared corpus of empty, presence, and empty sessions measures false presence and missed presence across more than one room and link condition; it sets the baseline for R4 and cannot enter production |
| R1 | **HE20 and HT40 sensing profiles** | Do HE20 or HT40 provide enough additional sensing detail to justify their capture and processing costs? | Both layouts map to canonical detector inputs, paired captures characterize their benefits and costs, and any promoted profile has a defined grid, normalization path, resource limits, and C++/Python parity |
| R2 | **Higher CSI rate** | Which sustained CSI rate preserves useful micro-motion information on supported hardware? | Rate sweeps select the highest useful rate within declared limits for loss, jitter, compute, memory, and transport load |
| R3 | **Longer and multi-scale windows** | Can longer windows expose slow micro-motion without weakening the current movement response? | The runtime analyzes short and long windows within declared latency and memory limits while preserving the movement detector's response time |
| R4 | **Stationary presence** | Can the selected capture profile distinguish an occupied quiet room from an empty room? | Paired same-session data supports a scale-invariant Presence-versus-Empty boundary for `v3.3.0` across the required hardware and environments |
| R5 | **Breathing-related motion** | Can the selected capture profile detect non-medical breathing-related micro-motion over longer windows? | Stationary presence is measurable, paired recordings cover the required observation period, and host-side evidence justifies runtime work |
| R6 | **Brief gestures** | Does the higher-rate profile preserve enough short-timescale information for a distinct gesture product? | The high-rate capture path is stable, and a gesture-specific corpus passes validation |

**R2 progress as of November 29, 2026**

- [x] Measure raw CSI delivery on five Native receiver chips at 100 and 3,500 requested UDP packets per second, and compare the RAM cost of two buffer sizes. See [measured CSI capture throughput](CSI.md#measured-csi-capture-throughput).
- [ ] Select a sustained rate that preserves useful micro-motion information within the loss, jitter, compute, memory, and transport limits.

Order:

- R0 runs during v3, on sessions that record an empty room, still presence, and an empty room again.
- R1 to R3 come before R4. R4 uses the best capture profile found, and the changes it needs ship with `v3.3.0`.
- R5 also needs validated presence (R4) and longer windows (R3).
- R6 can start once R2 is stable.

R5 and R6 are exploratory and have no target release. Prototype each candidate on the host before committing to device work. Record the evidence for adopting, rejecting, or deferring it in the [feature analysis](FEATURES.md). Shipping requires sensing, resource, privacy, and C++/Python parity checks.

## Ownership and updates

This file covers goals, release gates, and order. Details live elsewhere:

- [feature analysis](FEATURES.md) for feature experiments and promotion decisions
- [literature review](LITERATURE.md) for external research
- [data collection guide](ML_DATA_COLLECTION.md) and the [ML training guide](ML_TRAINING.md) for corpus and training workflows
- [performance report](performance/README.md) for current results
- [API reference](API.md), [discovery reference](DISCOVERY.md), and [architecture overview](ARCHITECTURE.md) for system contracts
- [changelog](CHANGELOG.md) for shipped behavior

Last update: **December 16, 2026**

For discussion and proposed changes:

- [GitHub Issues](https://github.com/francescopace/espectre/issues?q=is%3Aissue+label%3Aroadmap)
- [GitHub Discussions](https://github.com/francescopace/espectre/discussions)
