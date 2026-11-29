# ADR: Keep raw CSI stream buffers small

- Status: Accepted
- Date: 2026-11-28

## Decision

Use batches of up to four CSI records and a queue of 16 records on all C++ receivers. The stream worker, its buffers, and the reported `csi.batch_records` and `csi.queue_depth` capabilities use the same compile-time constants. The production target is reliable collection at 100 CSI/s with enough heap available for other firmware services.

## Evidence

An ESP32-C5 sent raw Wi-Fi frames at 100 pps to Native receivers. The classic ESP32 and ESP32-S3 delivered zero device drops and zero host sequence gaps with the default buffers, both with a normal HTTP reader and with a reader paused for 650 ms every two seconds. Combining the HTTP chunk writes also delivered zero drops and gaps. With the slow reader, the S3 averaged 99.75 CSI/s in both builds. On the classic ESP32, the mean moved from 99.58 to 99.78 CSI/s and the minimum observed free heap fell from 103.01 to 96.14 KiB. Each comparison used two 30-second runs per build and reader condition.

In a 15-minute follow-up with the same C5 stimulus and slow HTTP reader, the classic ESP32 delivered 89,895 records (99.88 CSI/s) with the shared 4/16 limits. The host saw zero sequence gaps and the device reported zero drops. Four radio timestamp intervals exceeded 30 ms, with a maximum of 37.53 ms. Free heap was 151.13 KiB before collection and 151.03 KiB after it. Three subsequent sessions opened successfully, delivered continuous sequences, and closed with 151.03–151.05 KiB free.

At 100 requested UDP markers/s, every supported receiver and output combination tested with the default buffers completed a 60-second capture with zero device drops and zero host sequence gaps. See the [100 pps measurements](../CSI.md#100-udp-markers-per-second) for the rates by receiver and output.

At 3,500 requested UDP sends/s, larger batches and queues improved mean host throughput on all five Native receivers tested. The gain varied by chip and output. The 16/64 profile used 11,088 additional bytes of RAM per active collection session on each receiver. See the [per-receiver throughput measurements](../CSI.md#measured-csi-capture-throughput).

## Alternatives considered

- **16-record batches and a 64-record queue.** The deeper queue absorbs longer bursts and the worker can drain more records per write. The additional session memory is worthwhile for some high-rate captures. The default already delivered the 100 pps workload without gaps.
- **Coalesced HTTP chunk writes.** After the first batch, the prototype put the chunk length, data, and terminator in one buffer so a writable socket could accept them in one call. This added eight framing bytes to the send buffer. The 100 pps comparison showed no consistent throughput or reliability gain. The observed heap difference is a whole-device measurement.
- **Larger TCP send buffer.** The Matter S3 prototype raised the lwIP send-buffer limit from 5,760 to 23,040 bytes so TCP could queue more data while waiting for acknowledgments. This raises potential memory use per sending connection. The Native comparisons kept the 5,760-byte limit throughout, so the independent benefit of increasing it is unknown.
- **Worker timing counters.** The prototype measured batch preparation, writes, and time waiting for a writable socket. Keep this instrumentation for profiling high-rate captures. It adds counters and timer reads to the send path.
- **S3-specific USB console sharing.** The prototype could send console text and CSI through the same USB transmit ring. Production reserves USB Serial/JTAG for binary CSI during collection and keeps the console on UART. This keeps log text out of the data stream and works on targets with the required peripheral.

## Consequences

High-rate experiments can change the two limits in one place. Revisit the production defaults if a supported workload shows repeatable drops or sequence gaps and an isolated change improves delivery while preserving sufficient free heap with a slow reader.

## Related

- [Raw CSI collection protocol decision](2026-07-03-unify-raw-csi-collection-over-http.md)
- [Capture commands and buffer settings for reproducing the throughput comparison](../../tools/README.md#measuring-csi-capture-throughput)
