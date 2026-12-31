# ADR: unify raw CSI collection over HTTP

- Status: Superseded in part
- Date: 2026-07-03
- Recorded: 2026-07-09 (retrospective)
- Updated: 2026-12-31

Framing, ordering, provenance, and the fixed ring still hold. Command-created sessions and bearer binding were replaced by `GET /csi` owning the session lifetime, see [`2026-07-02-use-one-resource-oriented-protocol-across-transports.md`](2026-07-02-use-one-resource-oriented-protocol-across-transports.md).

## Context

High-rate collection first moved from the Python prototype into a dedicated C++ Streamer frontend, with collector-paced UDP and TX backpressure. Once the regular sensing frontends could stream raw CSI over HTTP, Streamer was just a second copy of Wi-Fi lifecycle, discovery, builds, releases, and tests.

A dataset needs the order, timing, and radio context of the CSI offered to the collector. Pacing or replacing frames can hide loss. Reducing every estimate to the detector grid can discard a second estimate, padding, precision, and PHY evidence needed to investigate channel changes. A wider record alone cannot enable a detector profile.

## Decision

Direct HTTP controls the session on [frontends that provide raw collection](../CSI.md#firmware-coverage). HTTP carries the records by default. A capable device can deliver the same records over native USB Serial/JTAG while the HTTP session remains open.

Collection does not touch the traffic source, pace output, pick the freshest sample, or apply temporal admission. The CSI callback runs the fail-closed provenance classifier for the configured generator, then pushes classified frames into a preallocated 16-record lock-free ring. A worker task sends them in order, up to four per chunk. When the ring is full the newest record is dropped and counted. Every offered frame gets its 64-bit stream sequence before it is queued, so a drop always leaves a visible gap.

Keep [framing version 1](../API.md#csi-record-layout) independent of the session's record version. V8 remains the default normalized single estimate. Clients can request V9 when advertised to preserve the original accepted driver bytes, estimate boundaries, and available PHY evidence. Both paths use the same classification, provenance, quality, duplicate, and ordering rules. Neither applies detector-only realignment. A missing smoothing or STBC indication stays unknown.

By default the [CLI collector](../CLI.md#collect) selects `external` and leaves it selected. With V9, `--preserve-traffic` keeps the configured source and skips host UDP, including when a peer sender must keep transmitting. The collector stores Parquet files. [Unlabelled V9 captures](../ML_DATA_COLLECTION.md#private-v9-recordings) stay separate from the motion training view.

Publish consented [V9 recordings](../ML_DATA_COLLECTION.md#publishing-v9-recordings) under `v9/` in motion and presence. Separate indexes and manifest pins preserve the existing training splits and replay groups. Keep each complete driver payload in one packet row. Record labels, confidence in occupancy, and any estimate exclusions separately. The public export replaces identifiers and clock origins in both binary and scalar fields. Remove whole feature bins from the Wi-Fi RX clock to preserve the grouping used by High Accuracy.

## Decision history

| Date | Direction | Resolution |
| --- | --- | --- |
| 2026-07-03 | Dedicated C++ Streamer with collector-paced UDP and TX backpressure | Replaced once every sensing frontend had raw collection |
| 2026-07-19 | Keep per-record PHY provenance in Streamer V7 datasets | Kept as an invariant in CSI V8 |
| 2026-08-25 | Remove Streamer, collect through raw HTTP | Accepted |
| 2026-08-25 | Pace or replace samples inside the HTTP data plane | Rejected: transport feedback would choose which records reach the dataset |
| 2026-08-29 | Publish the raw HTTP framing as version `1` instead of `2` | Accepted; the record stays V8 |
| 2026-09-22 | Support only the latest CSI record version | Accepted; V8 unchanged, NPZ datasets still readable |
| 2026-11-28 | Add optional native USB Serial/JTAG delivery | Keep one HTTP control session, one V8 record format, and the existing queue limits |
| 2026-12-27 | Offer a driver-preserving record | Add opt-in V9 without changing the V8 default, session lifecycle, or framing version |
| 2026-12-30 | Preserve HT smoothing evidence for offline replay | Use availability and value bits in V9 across receiver families. Keep the uncorrected 40 MHz projection in V8. |
| 2026-12-31 | Validate dual-estimate capture on C6 | Retain both estimates in one V9 record with their original boundaries and one packet clock. Leave the sensing projection independent. |
| 2026-12-31 | Extend the public datasets | Keep the default catalogs stable and publish verified V9 packets alongside them. A fixed detector grid would lose estimate boundaries, LLTF precision, and padding. |

## Evidence

The [C6 STBC trials](../FEATURES.md#stbc-estimate-combining-on-c6) needed the original samples to compare both estimates on identical packet times. On one HT40 run, the first estimate established the layout while 156 second estimates had ambiguous guard tones. Keeping the original bytes allowed the paired analysis to flag those packets without invalidating the first-estimate replay. The temporary USB probe tested this data representation. Production session control and transport qualification remain separate.

## Alternatives considered

- **Keep Streamer as a fallback.** Two firmware, discovery, protocol, and release surfaces, and collection that depends on the transport.
- **Credits or adaptive pacing on raw HTTP.** A fixed buffer with counted drops keeps loss measurable without letting the transport pick data.
- **Store everything as generic HT20.** A shared normalized grid is not a shared PHY or LTF; dropping the metadata blocks later audits.
- **Split estimates into separate records.** This would double the apparent packet rate on some frames and break the association between estimates. Use [layout, width, and per-packet evidence](../CSI.md#stbc-and-multiple-estimates) to interpret the original buffer.
- **Switch traffic mode only for the session.** Collection is a deliberate operator action, and keeping `external` makes traffic ownership explicit afterwards.
- **Apply temporal admission before collection.** Raw data must keep the classified input and timing so detector views can replay the deployed admission later.

## Consequences

For a drained session, `fresh_record_total + raw_drop_total == classified_frames_offered_to_raw`. A contiguous sequence rules out missing offered records in that interval. It says nothing about frames lost before the classifier. Keep [buffer limits](2026-11-28-keep-raw-csi-stream-buffers-small.md) in records and measure memory and drops with the actual record sizes and delivery path.

## Related

- [`2026-07-23-adopt-classifier-first-ht20-sensing-contract.md`](2026-07-23-adopt-classifier-first-ht20-sensing-contract.md)
- [`2026-08-17-adopt-improv-serial-and-direct-http-for-local-control.md`](2026-08-17-adopt-improv-serial-and-direct-http-for-local-control.md)
- [`2026-08-23-standardize-managed-csi-traffic-sources.md`](2026-08-23-standardize-managed-csi-traffic-sources.md)
- [CLI guide](../CLI.md)
- Commits `62128e07` (PHY provenance), `943d2c83` (collect over HTTP), `9b5ae041` (Streamer removal), `7a52b9e0` (framing v1), `22478b2f` (V8 only)
- Commits `88c4429a` (V9), `e98158f3` (full HT40 records), and `2d626749` (smoothing evidence)
