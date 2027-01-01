# Roadmap

## Release plan

| Milestone | Status | Product outcome |
| --- | --- | --- |
| [**v3.3.0**](#v330---stationary-presence-detection) | In progress | Report presence separately from motion, upgrade to Matter 1.7, and move official ESPHome images to the built-in component |
| [**v3.4.0**](#v340---room-specificity-sensor-fusion-and-the-c-api) | Planned | Validate room specificity and exit latency, add optional sensor fusion with mmWave radar and PIR, and expose the SDK to C applications |
| [**v4.0.0**](#v400---local-cooperative-sensing) | Planned | Coordinate sensing nodes on the local network |
| [**v4.1.0**](#v410---self-hostable-relay) | Planned | Add an optional, self-hostable relay for remote access |
| [**v4.2.0**](#v420---managed-deployment-operations) | Demand-gated | Add optional fleet, history, update, and alert workflows |
| [**v5.0.0**](#v500---future-hardware-and-ieee-80211bf) | Exploratory | Adopt IEEE 802.11bf or an equivalent sensing backend |

## v3.3.0 - Stationary presence detection

The [Native ESP32-C5 trial](../src/cpp/frontend/native/README.md#experimental-stationary-presence) reports two sensing outputs. `motion` reports movement. `presence` combines movement, stationary evidence, and recent observations to estimate whether the room is occupied. It can start in an occupied room without empty-room calibration. Activity outside the room can also affect the link.

**Next priority** — Record a continuous transition from an occupied room to an empty room and test the detector on independent links in other rooms. The [overnight C5 replays](FEATURES.md#clocked-occupancy-comparison) cover one bedroom. The separate empty-room controls on channels 3 and 40 support false-alarm checks, but they cannot establish how quickly presence clears after the last person leaves.

Try [Motion & presence](https://espectre.dev/tools/monitor/) and [Breathing](https://espectre.dev/tools/breathing/) in Demo mode. For live readings, use [Native firmware for ESP32-C5](SETUP.md#official-images-and-personal-builds) that advertises the `presence` event over Direct. Devices running 3.2.3 still report motion only.

### Remaining work

- [ ] Profile and split [spatial preparation on the C5](FEATURES.md#clocked-occupancy-comparison) into smaller steps. Run High Accuracy and shared two-frequency tracking at 100 packets/s on HT20 and VHT20 under sustained Direct and MQTT traffic. Verify CPU load, RAM headroom, and scan completion. Check that runtime stays below 8 ms and the full active cycle below 10 ms. Measure preemption, publication jitter, and missed bins.
- [ ] Validate secondary recovery on independent VHT20 nights with timed exits, single-occupant controls, and independent rate references.
- [ ] Validate B/BOTH with Clocked on independent C5 links with motion enabled, including [HT20 Balance](FEATURES.md#ht20-balance-on-c5). Measure occupied cold starts, response to movement outside an empty room, and time to clear after the last exit. Cover Wi-Fi Raw (LLTF) and External (HT20 and VHT20).
- [ ] Complete the [HT20 baseline](#r0--ht20-baseline). Ship any CSI rate or processing window changes the detector needs, with C++/Python parity.
- [ ] Validate [experimental HT40 sensing](#r1--csi-capture-options) on Native, ESPHome, and Matter at 2.4 GHz on each frontend's supported chips and at 5 GHz on C5. Ship it on configurations that meet the sensing, resource, and C++/Python parity criteria.
- [ ] Compare [12-bit and 8-bit LLTF sensitivity on C5](#r1--csi-capture-options). Record whether the gain in stationary presence detection justifies switching to 12 bits.
- [ ] Validate space-time block coding (STBC) signaling on C5 with a known STBC transmission. Keep the [first estimate for sensing](FEATURES.md#stbc-estimate-combining-on-c6).
- [ ] Validate the scale-invariant detector on paired, same-session recordings across representative hardware, packet rates, and environments. The detector must meet the limits for both false and missed presence.
- [ ] Expose the validated result consistently in the shared runtime, protocol, and maintained frontends. Update privacy guidance and preserve the existing motion state, Matter occupancy attribute, and Home Assistant motion entity.
- [ ] Switch [ESPHome](../requirements.txt) to stable 2027.1.x. Confirm the C5 band selector and restart fix, the Improv Serial fix, the higher motion hit limits, ESPectre SDK 3.2.3 or later, and mDNS compatibility. Build signed images for all six targets.
- [ ] Repeat the [ESP32-S2 USB CDC checks](RELEASING.md#review-workarounds-when-dependencies-change) on macOS with stable ESPHome 2027.1.x. Reopen the same port after flashing and after reset, and verify complete Improv Serial responses longer than 64 bytes.
- [ ] Upgrade an official 3.2.x ESPHome image via OTA to a signed 3.3.0 image built with stable ESPHome. Confirm browser and CLI access after reboot.
- [ ] Upgrade all supported targets to Matter 1.7. Keep `OccupancySensing.Occupancy` with `kRFSensing` and verify state changes and automation triggers in Apple Home, Google Home, and Home Assistant.
- [ ] Test whether the Matter frontend can report `AmbientContextSensing.HumanActivityDetected` through ESP-Matter. Record whether Apple Home, Google Home, and Home Assistant display the state and can trigger automations from it before deciding whether to expose it separately.
- [ ] Replace the development MicroPython pin with the first stable tag containing commit `d7af18cf8077` from the [ESP-IDF 6.1 port](https://github.com/micropython/micropython/pull/19725). Verify tag ancestry and rebuild all six targets with ESP-IDF 6.1.1.
- [ ] Verify that testers can install the Native ESP32-C5 presence build from the `develop` channel in [Device settings](https://espectre.dev/tools/device-settings/) over OTA, without downloading a firmware file or using the CLI.
- [ ] Repeat the Native catalog upgrade and local upload on Xtensa hardware.
- [ ] Interrupt a Native OTA transfer and verify recovery on hardware before relying on remote-only updates.
- [ ] Measure HTTP server stack headroom during successful and rejected local uploads on Xtensa and RISC-V.
- [ ] Repeat the [C5 feedback comparison](CSI.md#station-beamforming-feedback) on other access points. Check CSI rate and reconnection after provisioning and roaming.
- [ ] Rerun the [firmware benchmark](../tools/benchmark_firmware.py) on every supported chip before release.

### Completed for v3.3.0

- [x] Verify [official signatures](RELEASING.md#release-validation) for Native and ESPHome on all six targets and confirm that the release branch build leaves all three OTA catalogs unchanged.
- [x] Match the signed OTA application to the application in each of the 12 USB images from the [3.3.0 branch build](https://github.com/francescopace/espectre/actions/runs/52769540803).
- [x] Restrict creation, updates, and deletion of single-level `release/*` branches to repository administrators.
- [x] Support a signed local Native upload through Direct HTTP and the CLI. Exclude concurrent Wi-Fi changes and raw collection.
- [x] Verify the signed `develop` catalog upgrade on one Native ESP32-C5 and [local OTA uploads](../src/cpp/frontend/native/README.md#local-ota-uploads) on two. Confirm that settings survive both reboots and sensing resumes.
- [x] Keep both Arduino motion examples within the default ESP32-C5 app partition on Arduino-ESP32 3.3.13 and 4.0.0 with [presence and breathing optional at build time](../src/cpp/frontend/arduino/README.md#optional-presence-and-breathing-on-esp32-c5).
- [x] Compile the Native Direct, MQTT, Home Assistant, and command adapters against [SDK 3.2.3 headers](CLI.md#building-against-an-sdk-bundle) without requiring newer sensing and Wi-Fi APIs.
- [x] Retry failed station capability renegotiation and include the Wi-Fi association wrapper in host coverage.
- [x] Reduce the cost of full Direct diagnostics reads, preserve the shared response format, and verify simultaneous motion event delivery over Direct and MQTT on Native C5.
- [x] Retain [station feedback suppression](CSI.md#station-beamforming-feedback) after the [C5 receiver and transmitter trials](FEATURES.md#vht-feedback-and-csi-gaps-on-c5). Require [independent radio and frontend checks](#r1--csi-capture-options) before narrowing it. Keep 802.11ax association and HE CSI capture as separate decisions.
- [x] Use the [motion Parquet dataset](https://huggingface.co/datasets/espectre-dev/motion) for training, validation, and Python and C++ replay. Verify packet and detector parity across the migration.
- [x] Publish the [C5, C6, and S3 presence recordings](https://huggingface.co/datasets/espectre-dev/presence) separately from the motion corpus. Pin the [Parquet replay](../tools/README.md#frozen-c5-replay) for local and CI checks.
- [x] Verify the [8-bit and 12-bit LLTF capture formats](../tools/README.md#c5-lltf-precision-trial) on C5 at 2.4 and 5 GHz. Keep 8-bit LLTF as the [5 GHz baseline](FEATURES.md#c5-lltf-precision-and-channel-width).
- [x] Check [STBC signaling on C5 access point downlinks](FEATURES.md#stbc-on-c5-access-point-downlinks). None of the eight trials yielded a confirmed STBC frame.
- [x] Verify [STBC on C6](FEATURES.md#stbc-estimate-combining-on-c6) with a positive control and compare both estimates on HT20 and HT40. Retain the first estimate and exact complex HT40 pairing.
- [x] Share the [per-band HT40 build options](CSI.md#experimental-ht40) across Native, ESPHome, and Matter through the SDK. Keep 20 MHz as the default on both bands.
- [x] Preserve [High Accuracy timing](FEATURES.md#wi-fi-rx-clock-alignment-in-v8-replay) when saving pseudonymous V8 and V9 recordings. Check scores and decisions on C6 HT20 and HT40.
- [x] Publish [raw V9 recordings](../tools/README.md#raw-v9-datasets) and annotations in the existing motion and presence datasets while preserving the original benchmarks.
- [x] Preserve [half-unit HT40 precision](FEATURES.md#ht40-pair-precision) through sensing and realignment while keeping the V8 and V9 formats unchanged.
- [x] Apply the same [HT40 smoothing correction](FEATURES.md#ht40-smoothing-transitions) to all six supported chips when the receiver can verify the smoothing flag and a single non-STBC estimate.
- [x] Preserve the [Python reference](../tools/README.md#clocked-c5-replay) for B/BOTH with Clocked. Check the original empty-room decisions in CI and both occupied validation nights in the [session replays](../tools/README.md#clocked-c5-replay).
- [x] Run [one presence detector](ALGORITHMS.md#experimental-stationary-presence) on Native C5 with either motion profile at any supported CSI target rate, even without connected clients. Reuse packet selection, amplitudes, and motion evaluations. Verify [C++ and Python decision parity](FEATURES.md#clocked-occupancy-comparison).
- [x] Optimize C5 VHT20 [entry confirmation and breathing rates](ALGORITHMS.md#experimental-stationary-presence) on the shared five-second clock. Limit the VHT20 rules to 5 GHz and preserve motion decisions.
- [x] Reuse the C5 spectral scan for [HT20 breathing estimates](FEATURES.md#ht20-balance-on-c5). Check coverage, continuity, and preservation of both candidate peaks against the previous detector.
- [x] Port [shared two-frequency tracking](FEATURES.md#shared-frequency-memory-on-c5) to C5 HT20 and VHT20. Display the rate closest to the previous primary first. The C++ and Python replays agreed on rate availability and display order across all 19,535 emitted decisions and retained all 2,137 pairs.
- [x] Filter the primary breathing rate during motion on C5 HT20 and VHT20. [Recover supported estimates](FEATURES.md#shared-frequency-memory-on-c5) and verify C++ and Python agreement without changing motion or occupancy decisions.
- [x] Recover missing secondary rates on C5 VHT20 using [existing joint fits and spatial separation](FEATURES.md#shared-frequency-memory-on-c5). Keep original pairs and primary rates unchanged.
- [x] Share the [Native C5 loop budget](ALGORITHMS.md#clocked-occupancy-comparison) between motion, presence, and breathing. Preserve the High Accuracy model, compare the scheduled outputs against synchronous replay, and measure active cycles on both bands.
- [x] Implement the experimental room occupancy estimate in [`presence`](API.md#events). Combine motion and stationary evidence every five seconds and report an unknown state when the evidence is insufficient.
- [x] Reuse the [amplitude shares and adaptive contrasts](FEATURES.md#stationary-presence-without-an-empty-room-reference) for stationary evidence. Show separate motion and presence states on a shared timeline in [Motion & presence](https://espectre.dev/tools/monitor/).
- [x] Add an experimental [Breathing view](https://espectre.dev/tools/breathing/) with a signal-driven sphere, the polarity-aligned filtered waveform, and up to two candidate rates. Share the existing Direct session and Demo with the monitor.
- [x] Verify [early occupancy, the warm-up countdown, and waveform delivery](FEATURES.md#clocked-occupancy-comparison) on Native C5 with External HT20. The earlier Wi-Fi Raw LLTF check used the previous detector.
- [x] [Migrate all six official configurations](../src/cpp/frontend/esphome/README.md#moving-from-the-external-component) to the built-in `espectre` component with `espectre_direct` for Direct. Remove the external sensing component.
- [x] Verify all eight sensing fields and manual calibration in the Monitor and CLI on an emulated ESP32-S3. The [comparison with the official 3.2.3 image](../tools/README.md#firmware-integration-checks) confirmed the same controls and motion hit range (1–255) on 3.3.0-dev.
- [x] Add four playable levels and boss fights to [Spectre & Rose](https://espectre.dev/tools/game/), with a browser demo and motion controls that adapt to the sensor's reporting interval.
- [x] Follow [ESPHome `dev`](../requirements.txt) during development. Use the same tested commit for all six CI firmware builds and keep the minimum ESPHome version at 2026.12.0 for all examples.
- [x] Support mDNS 1.16.x in the Direct SDK and align ESPHome, Native, and Matter on 1.16.1.
- [x] Adopt the upstream [Improv Serial fix for long USB CDC responses](https://github.com/esphome/esphome/pull/24287) through ESPHome `dev`.
- [x] Verify ESP32-S2 with ESPHome 2027.1.0-dev on macOS. The same USB CDC port reopened after flashing, a watchdog reset, and a software reset. Improv Serial returned complete device information (79 bytes) and the provisioning URL (77 bytes). Closing the port left the device running.
- [x] Raise the maximum for `motion_on_hits` and `motion_off_hits` from 20 to 255 through [ESPHome #24572](https://github.com/esphome/esphome/pull/24572) and [ESPectre SDK 3.2.3](https://github.com/francescopace/espectre/releases/tag/3.2.3). Keep the defaults at 4 for ON and 3 for OFF.
- [x] Verify that all six official examples generate the 1–255 range for both hit counts in Home Assistant number entities and Direct.
- [x] Verify motion hit count persistence on ESP32-C3 with ESPHome 2027.1.0-dev. Set ON/OFF to 1/255 and 255/1 through Home Assistant Core and then through Direct. Both interfaces reported the saved values after each of four reboots.
- [x] Enable the `traffic_generator_target_mac` text entity and its Direct control by default in ESPHome images and examples that support `wifi_raw`.
- [x] Add temporary C5 band selection to ESPectre Manager, Native MQTT and Direct, and the ESPHome examples. ESPHome uses its [Wi-Fi selector](https://github.com/esphome/esphome/pull/24226), [keeps the selection across SDK restarts](https://github.com/esphome/esphome/pull/24286), and follows its configured Wi-Fi recovery.
- [x] [Verify band changes and local rollback on Native hardware](CSI.md#esp32-c5-band-selection-on-hardware). The C5 restores the previous policy after 60 seconds without a successful Wi-Fi connection, even without MQTT or Home Assistant.
- [x] Confirm that the [upstream CHIP 1.6.1 server](https://github.com/espressif/connectedhomeip/blob/0ad0bef39fdf92c4c95a6b553c3fa91934417ef5/src/app/clusters/ambient-context-sensing-server/AmbientContextSensingCluster.cpp#L530-L576) implements `AmbientContextSensing.HumanActivityDetected`.
- [x] Compare [MQTT and Direct HTTP command results](../test/cpp/README.md#mqtt-and-direct-http-parity) on the host. Cover all seven shared commands and generate valid and invalid requests for every nonempty combination of sensing controls. Verify acceptance and application result codes on both transports.
- [x] Test [Direct HTTP in Chromium](../tools/README.md#firmware-integration-checks) against the emulated S3. Confirm that settings survive a fresh browser session and a firmware restart, and that the Monitor shows live motion followed by idle.
- [x] Test shared detector, calibration, sampler, and configuration limits in C++ and Python at the boundary and immediately on both sides. Cover motion and presence decisions, spectral peaks, startup calibration, packet timing, and motion hit counts.
- [x] Run the full [C++/Python parity check](../test/cpp/README.md#performance-report-parity-gate) on the primary CSI corpus in CI whenever the sensing pipeline or its inputs change.

## v3.4.0 - Room specificity, sensor fusion, and the C API

Validate how reliably `presence` tracks the monitored room as someone enters, sits still, and leaves. Test Wi-Fi alone first. Optional millimeter-wave (mmWave) radar and passive infrared (PIR) inputs will refine the same `presence` estimate. The two sensing outputs remain `motion` and `presence`.

### Room specificity and sensor fusion

- [ ] Test [room specificity](review/2026-12-22-presence-cross-review.md#next-study-and-decision-rules) in 18 prospective RSP1 trials. Measure how often activity outside an empty room triggers `presence` and how quickly it clears after the last person leaves.
- [ ] Accept optional radar and PIR observations in the shared SDK. Account for source availability, age, and sensor delays. Treat multiple outputs from one radar as related observations.
- [ ] Let the existing ESPHome `espectre` component reference binary sensor IDs from configured radar and PIR components in YAML. Keep hardware drivers in ESPHome and fusion logic in the SDK.
- [ ] Keep estimating `presence` from the remaining sensors when a source becomes unavailable. Report unknown when there is too little evidence to tell whether the room is occupied.
- [ ] Compare Wi-Fi alone, each external sensor alone, a simple OR rule, and sensor fusion against independently labeled, synchronized recordings across rooms and devices. Measure false occupancy, missed occupancy while seated, entry latency, and time to clear after exit.

**Release criteria** — Set error and latency limits before testing. Wi-Fi alone must meet those limits. Ship fusion only for configurations that meet the limits and measurably improve on the individual sensors and the OR rule. Verify behavior during startup, sensor loss, and recovery, and check C++/Python parity on the same recordings.

### C API for the ESPectre SDK

The [ESPectre SDK](SDK.md) will support ESP-IDF applications written entirely in C. A thin C wrapper will call the shared sensing engine, which still requires C++17 or later to build.

- [ ] Support both Lightweight and High Accuracy, including detector configuration and recalibration where available.
- [ ] Expose callbacks for `motion`, `presence`, readiness, and faults. Support optional external sensor inputs, diagnostics, and raw CSI access.
- [ ] Publish a C example that uses the application's existing Wi-Fi connection.

The initial C API excludes MQTT, Direct HTTP, discovery, and provisioning.

**Release criteria** — CI compiles and links the C example against the packaged SDK for every supported target. Given identical inputs, the C and C++ APIs report the same results, events, and errors.

### ESPHome compatibility

- [ ] Migrate `espectre_direct` to Wi-Fi callbacks for connection changes and scan results before ESPHome 2027.7.0 removes the deprecated listener APIs. Verify both events on the minimum supported ESPHome version.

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

v3.3.0 requires the HT20 baseline (R0), the scheduled capture trials (R1), and stationary presence validation (R4). Review CSI delivery (R2) and processing windows (R3) before promoting a detector. Further work on either can wait if the current capture path is sufficient. Record the evidence for adopting, rejecting, or deferring changes in the [feature analysis](FEATURES.md).

### R0 — HT20 baseline

- [x] Analyze [existing paired HT20 recordings](FEATURES.md#narrowband-micro-motion-energy) and check whether changes within a session can mimic presence.
- [x] Adopt [HT20 Balance](FEATURES.md#ht20-balance-on-c5) for C5 HT20 presence at 2.4 GHz. Check the original CSI-only comparison and replay the C++ and Python policies with High Accuracy motion votes.
- [ ] Define the corpus before collecting new sessions. Record empty → still presence → empty across rooms, chips, and link conditions, including a weak link. Use false and missed presence as the baseline for R4. This baseline is for evaluation only.

### R1–R3 — Capture and processing

#### R1 — CSI capture options

Compare each candidate with the [current 20 MHz profiles](CSI.md#normalization) using paired recordings on the same link at the same packet rate. Look for shorter gaps in detection during stillness without increasing false occupancy from movement outside the room.

Verify the received CSI format and measure processing, memory, and transport costs. For any profile selected for release, define the subcarrier grid, normalization, and resource limits. Map the profile to common detector inputs and verify C++/Python parity.

**Completed v3.3.0 capture trials**

- [x] **VHT feedback on Native C5.** [Isolate VHT MU on the receiver](FEATURES.md#vht-feedback-and-csi-gaps-on-c5) at 100 packets/s. Reproduce the rate drop on direct VHT20 traffic and unicast traffic through the same AP.
- [x] **VHT20 transmission on Native C5.** [Reverse the two C5 roles](FEATURES.md#vht20-peer-transmission-from-an-he-associated-c5). Check peer CSI, return ACK CSI, driver completions, and rate setup under VHT20 and HE20 associations. Compare protocol masks and band selection at startup and after association.
- [x] **HE feedback at 5 GHz.** [Time local reports against peer CSI gaps](FEATURES.md#vht-feedback-and-csi-gaps-on-c5) with HE20 negotiated on Native C5. The reports tracked the HE setting. Overlap stayed within the time-shift controls.
- [x] **HE feedback at 2.4 GHz.** Alternate feedback on Native [C5](FEATURES.md#he-feedback-at-24-ghz-on-c5) and [C6](FEATURES.md#he-feedback-and-periodic-gaps-on-c6) while receiving direct HT20 from an S3. Check timing, including a separate AP load control on C6. Flat counters leave HE sounding unresolved.
- [x] **HT40 at 5 GHz on C5.** [Compare VHT20, HT40, and both HT40 half-bands](FEATURES.md#c5-lltf-precision-and-channel-width). Test [adjacent averaging in Native](CSI.md#experimental-ht40) and keep VHT20 as the baseline pending independent validation.
- [x] **LLTF on C5.** [Compare 8-bit and 12-bit precision at 5 GHz](FEATURES.md#c5-lltf-precision-and-channel-width) and verify the [capture format on both bands](../tools/README.md#c5-lltf-precision-trial).
- [x] **STBC on C5.** [Check per-packet signaling](FEATURES.md#stbc-on-c5-access-point-downlinks) on access point downlinks at 2.4 and 5 GHz.
- [x] **STBC on C6.** [Capture both estimates over USB](FEATURES.md#stbc-estimate-combining-on-c6) with a diagnostic probe and compare the five HT20 and 15 HT40 choices offline.

**Remaining v3.3.0 capture trials**

- [ ] **Independent feedback trials.** Repeat the [VHT MU comparison](FEATURES.md#vht-feedback-and-csi-gaps-on-c5) on other C5 radios and APs. Compare weak-link throughput and range. For [HE sounding](ML_DATA_COLLECTION.md#station-feedback-and-csi-gaps), use an AP with observable requests to the associated station and verify that the feedback counters respond on C5 and C6. Distinguish the HE feedback types where possible. Measure timing against controls before attributing gaps to sounding.
- [ ] **Association and recovery.** Verify station flags on hardware after provisioning, reconnect, and roaming on Native, ESPHome, Matter, Micro-ESPectre, and late-start SDK clients including Arduino where supported. Include Matter commissioning and a failed policy update. Require the device to reconnect and resume sensing. Before enabling HE, repeat both C5 peer roles with the supported driver versions and check startup and runtime band changes at 100 packets/s.

- [ ] **HT40 versus VHT20 on C5 at 5 GHz.** Compare both widths on matched AP downlinks with the same placement and independently labelled occupancy. Prioritize stationary presence, then breathing coverage and continuity with two occupants. Count false second rates with one occupant, false reports in an empty room, and motion regressions. Keep VHT20 as the default until a reproducible gain justifies the extra RAM and cycle time.
- [ ] **HT40 at 2.4 GHz.** Verify the [driver layouts](CSI.md#experimental-ht40) on ESP32, S2, S3, C3, C5, and C6. Compare motion sensitivity and false alarms with HT20 on each chip, including on weak links. Check presence and breathing on C5.
- [ ] **HT40 across frontends.** Verify sensing after band changes on ESPHome C5 and after commissioning and reboot on Matter. Check each band independently and with both options enabled on C5.
- [ ] **HT40 smoothing transitions.** Validate [selective realignment](FEATURES.md#ht40-smoothing-transitions) with 16-bit pair sums on each chip with verified quiet periods and labelled gestures starting at the transition. Compare lost and newly detected events and latency for both motion detectors. Check RAM and [timing peaks](FEATURES.md#paired-ht40-hardware-cost) on C5 and C6 at 100 packets/s against the 8 ms runtime and 10 ms active-cycle targets. Include both breathing rates, Direct, and MQTT on Native C5.
- [ ] **HT40 raw collection.** Validate [V9](API.md#csi-record-layout) over HTTP and supported USB on hardware. Check both estimates, compare the offline projection with V8, and measure queue drops and free heap on both bands.
- [ ] **12-bit LLTF on C5.** Test controlled small movements and 2.4 GHz sensitivity, and validate [entry confirmation](FEATURES.md#lltf-entry-and-outside-activity-on-c5) on independent visits and outside passages.
- [ ] **STBC on C5.** Check the receiver against a known STBC transmission. Reopen estimate combining only with independent labels for motion, stationary presence, and empty rooms across links.

**Optional research**

- [ ] **HT smoothing and feedback.** Test whether the [C5 shape changes](FEATURES.md#ht40-smoothing-transitions) vary with station feedback only where a fixed HT source and width can be reproduced under both policies. Track power steps and missing frames independently. Require evidence that the negotiated feedback actually changed.
- [ ] **HT20 smoothing transitions.** Replicate the [C5 USB observations](FEATURES.md#ht40-smoothing-transitions) in longer HT-LTF captures across chips and access points, keeping a separate history for each link. Measure how often the history and quietness checks permit correction. Extend correction only if paired replays reduce false alarms during verified quiet periods and preserve detection of simultaneous movement, including short gestures.
- [ ] **LLTF smoothing transitions.** Repeat the [forced LLTF experiment](FEATURES.md#ht40-smoothing-transitions) on HT frames across links and chips. Evaluate legacy `wifi_raw` ACKs separately because they lack HT-SIG. Require a reliable trigger for each path and verify fewer false alarms without missing real movement before enabling correction.
- [ ] **HE20 CSI on C5 and C6.** Defer further 5 GHz HE payload work after the [C5 comparison with HT40](FEATURES.md#he20-compared-with-ht40-on-c5). Revisit at 2.4 GHz on both chips if the expected presence gain justifies the larger CSI payload. Evaluate HE association and sounding independently of the CSI payload.
- [ ] **ESP32-S3 power steps and link variation.** Repeat the [two-link HT20 comparison](FEATURES.md#esp32-s3-power-steps-and-ht20-link-variation) with a verified empty room and independently timed movements on both links. Separate common gain changes from profile shape and MCS. Measure false alarms, missed gestures, and latency for High Accuracy and Lightweight before considering scale correction.
- [ ] **Antenna diversity on C5 and C6 (low priority).** Use an external RF switch to alternate between two antennas. Keep separate signal histories and compare detection against each fixed antenna to check for fewer blind spots.

#### R2 — CSI delivery

- [x] Preserve both driver estimates, per-packet STBC evidence, and the HT20 and HT40 smoothing recommendation in [optional V9 recordings](ML_DATA_COLLECTION.md#private-v9-recordings) while keeping V8 as the default.
- [x] Measure [throughput and buffer memory](CSI.md#measured-csi-capture-throughput) on five Native receiver chips at 100 and 3,500 requested UDP packets/s.
- [x] Measure the [rates below and above 1% device drops](CSI.md#capture-rates-around-1-device-drops) on each receiver.
- [ ] Select the highest rate that preserves useful micro-motion information within the loss, jitter, compute, memory, and transport limits.

#### R3 — Processing windows

- [x] Run short motion windows alongside [presence analysis over 5 to 55 seconds](ALGORITHMS.md#clocked-occupancy-comparison) on Native ESP32-C5.
- [ ] Measure CPU time, memory use, and motion response latency with both detectors active. Compare with motion alone on the same hardware.
- [ ] Revisit [automatic packet spacing](FEATURES.md#automatic-csi-packet-spacing) only if independent hardware tests preserve quiet-room behavior, short-gesture recall, and Clocked decisions on every affected path. Keep manual selection with `half_slot` as the default and `distinct` optional.

### R4 — Stationary presence

The [Native C5 trial](FEATURES.md#clocked-occupancy-comparison) covers one setup. Promote a detector only when independent recordings meet the [stationary presence criteria](#remaining-work). If it misses a limit, document the result and evaluate the next candidate. The release waits for a passing detector.

Before extending [Native C5 coverage](CSI.md#firmware-coverage), verify memory headroom, scheduling alongside High Accuracy, and recovery after a profile change on each new target. For another frontend, also check how motion, presence, unavailable states, and breathing estimates reach the client. A shared CSI layout alone cannot qualify a detector.

### Exploratory work

Neither track has a target release. Prototype on the host first. Shipping requires sensing, resource, privacy, and C++/Python parity checks.

- **R5 — Breathing-related motion.** After R3 and R4, evaluate the Breathing view's candidate peaks for the current profiles and promising [R1 capture options](#r1--csi-capture-options). Use synchronized, independent breathing measurements during stillness and other movement. Report rate error, missed peaks, and spurious peaks. A peak alone cannot establish that the signal comes from breathing or identify a person.
- **R6 — Brief gestures.** Once R2 is stable, test whether the higher rate preserves short gestures well enough to pass validation on a dedicated corpus.

## Ownership and updates

This file covers goals, release gates, and order. Details live elsewhere:

- [feature analysis](FEATURES.md) for feature experiments and promotion decisions
- [literature review](LITERATURE.md) for external research
- [data collection guide](ML_DATA_COLLECTION.md) and the [ML training guide](ML_TRAINING.md) for corpus and training workflows
- [performance report](performance/README.md) for current results
- [API reference](API.md), [discovery reference](DISCOVERY.md), and [architecture overview](ARCHITECTURE.md) for system contracts
- [changelog](CHANGELOG.md) for shipped behavior

Last updated **December 28, 2026**

For discussion and proposed changes:

- [GitHub Issues](https://github.com/francescopace/espectre/issues?q=is%3Aissue+label%3Aroadmap)
- [GitHub Discussions](https://github.com/francescopace/espectre/discussions)
