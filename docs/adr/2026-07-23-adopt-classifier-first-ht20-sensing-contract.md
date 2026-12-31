# ADR: classify CSI before projecting it onto the detector grid

- Status: Accepted
- Date: 2026-07-23
- Updated: 2026-12-31

## Context

A CSI payload that parses is not necessarily valid detector input. Firmware and host tools used to guess too much from the byte length, and the band was forced to 2.4 GHz even on dual-band chips. PHY admission, layout normalization, and band choice need to be defined separately.

## Decision

Classify the packet before normalizing it. Default builds accept `lltf20`, `ht20`, and `vht20`. A per-band build option admits [experimental HT40](../CSI.md#experimental-ht40) in place of the band's usual HT or VHT profile. Each path requires a known layout and an explicit mapping to the same 64-bin detector grid. The original PHY, training field, and bandwidth remain part of the record.

Check structure, PHY, training field, width, layout, quality, and source before offering a packet for collection or sensing. Drop ambiguous input with a reason counter. The [collection path](2026-07-03-unify-raw-csi-collection-over-http.md) branches before detector-only corrections and temporal admission.

On the host, training and validation fail loudly if filtering leaves no valid data. Old captures without PHY metadata are kept only when their layout alone proves they are 20 MHz.

The frontend or SDK integrator selects `2g`, `5g`, or `auto`. Default to 20 MHz on both bands. Require a negotiated 802.11n 40 MHz link and matching AP unicast frames for HT40.

### Projection and STBC estimates

Use the first complete estimate for sensing. A second estimate from the same packet shares its time and frequency grid. Keep it available for [V9 analysis](2026-07-03-unify-raw-csi-collection-over-http.md) without inserting another sample or combining the estimates in the detector.

For HT40, project adjacent complex tones within the first estimate separately on each side of DC. Keep signed 16-bit I/Q sums in half units through realignment and sensing. This preserves the complex mean and its phase on the existing detector grid. Round only for interfaces that require the byte representation, including V8.

Confine selective realignment to verified single-estimate HT40 transitions after quiet history. The [HT observations](../FEATURES.md#ht40-smoothing-transitions) support using a decoded recommendation as evidence. They do not establish that it caused the jump or that the correction preserves a simultaneous gesture. Preserve the uncorrected projection in V8 and the original driver payload in V9.

## Decision history

| Date | Direction | Resolution |
| --- | --- | --- |
| 2026-07-23 | Classifier-first HT20 admission | Accepted |
| 2026-08-06 | 2.4 GHz forced on every target | Replaced by an integrator-selected band, HT20 on every band |
| 2026-09-01 | 802.11n ceiling on 5 GHz | Replaced by VHT20 capture on VHT-capable 5 GHz targets, same 64-subcarrier detector view |
| 2026-12-29 | Make HT40 a separate detector input | Reuse the grid with an opt-in projection. Restrict selective realignment to the HT40 detector path. |
| 2026-12-30 | Couple the projection to one frontend or radio family | Share the build options across ESP-IDF frontends and decode the recommendation by radio capability. Keep hardware qualification separate. |
| 2026-12-30 | Round adjacent complex means to signed bytes before sensing | Retain exact sums through sensing and preserve the V8 wire representation. |
| 2026-12-31 | Combine corresponding STBC tones | Keep the first estimate. The paired C6 trials showed no consistent improvement across widths, calibration policies, and detectors. |

## Evidence

On [five C5 HT40 blocks](../FEATURES.md#ht40-pair-precision), exact adjacent means reduced empty-room amplitude noise while preserving all 1,315 presence decisions, including unknowns. Three motion votes changed. Magnitude-only means reduced the noise further but gave no occupancy benefit and would require a separate phase rule.

The [C6 comparison](../FEATURES.md#stbc-estimate-combining-on-c6) found frequent cancellation across STBC estimates. With automatic calibration, RMS combining lost guided HT20 motion time. In the longer-window HT40 trial it extended agreement with a concurrent C5 link without detecting more distinct events. Fitting thresholds to that link sometimes favored combining. The seated trials supplied motion and stillness labels. They did not test sustained presence against confirmed empty periods.

## Alternatives considered

- **Normalize by length.** Structural fit is weaker than sensing fit and can silently misread unsupported input.
- **Average complex STBC estimates.** Wider arithmetic preserves fractional components. It cannot align two estimates whose phases oppose each other.
- **Choose the second estimate or combine magnitudes.** The second estimate alone lost guided HT20 detections. Arithmetic and quadratic magnitude means discard relative phase. A quieter amplitude trace alone does not establish better sensing.
- **Accept every parseable PHY or width.** We have no validated mappings, corpora, or parity gates for them.
- **Correct every large amplitude change.** A jump can be genuine movement. [Power scaling on S3](../FEATURES.md#esp32-s3-power-steps-and-ht20-link-variation) also occurs under a steady HT flag. Leave HT20, LLTF, and VHT20 unchanged.
- **Force 2.4 GHz on dual-band devices.** Takes away the integrator's choice; validation status is documented separately.
- **Use `auto` everywhere.** Fixed-band deployments need a predictable policy and an explicit choice.

## Consequences

The exact HT40 path costs additional buffer space only in builds that enable it. [Host measurements](../FEATURES.md#ht40-pair-precision) leave hardware timing and memory qualification open. Revisit STBC combining with verified dual estimates, independent motion, occupied-still, and empty-room labels across links, and a phase strategy. Require fewer missed events without unacceptable false alarms or delay.

The default motion training view remains 2.4 GHz HT20. A common bin count alone cannot qualify HT40 or a different band for training. Check [frontend coverage](../CSI.md#firmware-coverage) and [validation gates](../ROADMAP.md#r1--csi-capture-options) separately. HE20, VHT40, and wider detector profiles still require explicit admission, mapping, representative data, and Python/C++ parity.

## Related

- [`2026-07-03-unify-raw-csi-collection-over-http.md`](2026-07-03-unify-raw-csi-collection-over-http.md)
- [`2026-07-25-select-the-classic-band-from-channel-coherence.md`](2026-07-25-select-the-classic-band-from-channel-coherence.md)
- [Algorithms](../ALGORITHMS.md) and [architecture](../ARCHITECTURE.md)
- Commits `380bdf0c` (classifier-first admission), `7f02deec` (band selection), `9ae2fdf2` (automatic capture profiles)
- Commits `e98158f3` (HT40 projection), `98cf8d49` (selective realignment), `2d626749` (shared build options), and `80df4374` (half-unit precision)
