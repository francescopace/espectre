# ADR: classify CSI before projecting it onto the detector grid

- Status: Accepted
- Date: 2026-07-23
- Updated: 2026-12-30

## Context

A CSI payload that parses is not necessarily valid detector input. Firmware and host tools used to guess too much from the byte length, and the band was forced to 2.4 GHz even on dual-band chips. PHY admission, layout normalization, and band choice need to be defined separately.

## Decision

Classify the packet before normalizing it. Default builds accept `lltf20`, `ht20`, and `vht20`. A per-band build option admits [experimental HT40](../CSI.md#experimental-ht40) in place of the band's usual HT or VHT profile. Each path requires a known layout and an explicit mapping to the same 64-bin detector grid. The original PHY, training field, and bandwidth remain part of the record.

Check structure, PHY, training field, width, layout, quality, and source before offering a packet for collection or sensing. Drop ambiguous input with a reason counter. The [collection path](2026-07-03-unify-raw-csi-collection-over-http.md) branches before detector-only corrections and temporal admission.

On the host, training and validation fail loudly if filtering leaves no valid data. Old captures without PHY metadata are kept only when their layout alone proves they are 20 MHz.

The frontend or SDK integrator selects `2g`, `5g`, or `auto`. Default to 20 MHz on both bands. Require a negotiated 802.11n 40 MHz link and matching AP unicast frames for HT40. Project adjacent complex tones separately on each side of DC. This keeps the detector dimensions and motion weights fixed while preserving the distinction between physical bandwidths.

Confine selective realignment to verified single-estimate HT40 transitions after quiet history. The [HT observations](../FEATURES.md#ht40-smoothing-transitions) support using a decoded recommendation as evidence. They do not establish that it caused the jump or that the correction preserves a simultaneous gesture. Preserve the uncorrected projection in V8 and the original driver payload in V9.

## Decision history

| Date | Direction | Resolution |
| --- | --- | --- |
| 2026-07-23 | Classifier-first HT20 admission | Accepted |
| 2026-08-06 | 2.4 GHz forced on every target | Replaced by an integrator-selected band, HT20 on every band |
| 2026-09-01 | 802.11n ceiling on 5 GHz | Replaced by VHT20 capture on VHT-capable 5 GHz targets, same 64-subcarrier detector view |
| 2026-12-29 | Make HT40 a separate detector input | Reuse the grid with an opt-in projection. Restrict selective realignment to the HT40 detector path. |
| 2026-12-30 | Couple the projection to one frontend or radio family | Share the build options across ESP-IDF frontends and decode the recommendation by radio capability. Keep hardware qualification separate. |

## Alternatives considered

- **Normalize by length.** Structural fit is weaker than sensing fit and can silently misread unsupported input.
- **Accept every parseable PHY or width.** We have no validated mappings, corpora, or parity gates for them.
- **Correct every large amplitude change.** A jump can be genuine movement. [Power scaling on S3](../FEATURES.md#esp32-s3-power-steps-and-ht20-link-variation) also occurs under a steady HT flag. Leave HT20, LLTF, and VHT20 unchanged.
- **Force 2.4 GHz on dual-band devices.** Takes away the integrator's choice; validation status is documented separately.
- **Use `auto` everywhere.** Fixed-band deployments need a predictable policy and an explicit choice.

## Consequences

The default motion training view remains 2.4 GHz HT20. A common bin count alone cannot qualify HT40 or a different band for training. Check [frontend coverage](../CSI.md#firmware-coverage) and [validation gates](../ROADMAP.md#r1--csi-capture-options) separately. HE20, VHT40, and wider detector profiles still require explicit admission, mapping, representative data, and Python/C++ parity.

## Related

- [`2026-07-03-unify-raw-csi-collection-over-http.md`](2026-07-03-unify-raw-csi-collection-over-http.md)
- [`2026-07-25-select-the-classic-band-from-channel-coherence.md`](2026-07-25-select-the-classic-band-from-channel-coherence.md)
- [Algorithms](../ALGORITHMS.md) and [architecture](../ARCHITECTURE.md)
- Commits `380bdf0c` (classifier-first admission), `7f02deec` (band selection), `9ae2fdf2` (automatic capture profiles)
- Commits `d61a98be` (HT40 projection) and `4421acbc` (selective realignment)
