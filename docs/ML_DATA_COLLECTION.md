# ML data collection guide

This guide covers CSI recordings for the High Accuracy model and mixed sessions for offline research. If you are new, read [Quick start](#quick-start), [Labels](#labels), and [Contributing data](#contributing-data). The rest is reference for dataset curators.

Terms:

- A **label** describes what happened in the room during the recording.
- A **pair** consists of a `static_presence` recording and a `motion` recording made in comparable conditions.
- A **dataset role** specifies whether to use a recording for training, model selection, or the final test, or to exclude it.
- **Parquet** is the compressed columnar format used for both motion and presence recordings.

Related: the [setup guide](SETUP.md) to install a device, the [ML training guide](ML_TRAINING.md) to train and validate, and the [algorithms reference](ALGORITHMS.md) for how the detector works.

## What to collect

The motion model uses three labels. The catalog also accepts mixed sessions for analysis.

| Label | Room state | Model state |
|-------|------------|-------------|
| `empty` | Nobody in the room, quiet | `IDLE` |
| `static_presence` | Someone present but mostly still | `IDLE` |
| `motion` | Normal movement | `MOTION` |
| `mixed` | Activity or occupancy can change during the session | Excluded |

## How collection works

```text
ESPectre device
  <- Wi-Fi traffic from the collector or an external peer
  -> raw CSI over HTTP or native USB Serial/JTAG
  -> ./espectre collect
  -> one .parquet file per device
```

For labelled V8 recordings, `./espectre collect` switches the receiver to external traffic and waits for fresh CSI before opening the stream. By default it sends UDP markers and reads CSI over HTTP. Choose `--no-udp` for an external source or `--transport usb --usb-port PORT` for USB output. You need a running ESPectre device (ESPHome, Native, or Matter) with Direct enabled, reachable from your computer. All flags are in the [`collect` command](CLI.md#collect) reference.

For the original driver payloads, see [local V9 capture](#private-v9-recordings) and [public V9 datasets](../tools/README.md#raw-v9-datasets). They have their own catalogs outside the training workflow.

## Quick start

On a fresh checkout, install the Python dependencies and download the [motion dataset](https://huggingface.co/datasets/espectre-dev/motion) before saving your first recording. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tools.lib.motion_dataset
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and use `.\espectre.cmd` instead of `./espectre`.

The download verifies the pinned snapshot and creates the local catalog in `data/recordings.json`. New recordings go into this same catalog. If you have local changes, back up your catalog and recordings together. The installer refuses to overwrite a different catalog or a modified recording. See the [offline setup](../tools/README.md#motion-dataset) for cache and snapshot options.

Watch the live stream first to check that everything works:

```bash
./espectre collect --target 192.168.1.50
```

Then record:

```bash
./espectre collect --label empty --duration 60 --target 192.168.1.50
./espectre collect --label static_presence --duration 60 --target 192.168.1.50
./espectre collect --label motion --duration 60 --target 192.168.1.50
```

Recording starts only when the detector is ready: after calibration for `lightweight` (the default), or once the feature window is full for `high_accuracy`. Press `Ctrl+C` to stop: with `--duration`, this discards the recording; without it, the packets received so far are saved.

The device stays in external mode afterwards.

## Labels

- `empty`: nobody in the room, and nothing moving.
- `static_presence`: someone in the room, mostly still.
- `motion`: normal movement in the room.
- `mixed`: a session that can contain different activities or occupancy transitions. Use `./espectre collect --label mixed` and keep every segment under the same `session_id`. The collector sets `dataset_role` to `exclude`. Keep that role even when a particular segment looks quiet. The validator checks the catalog and embedded label, and the binary trainer and pairing tools skip the session.

Use a training label only when it describes the entire recording. Long quiet recordings used to test false alarms are also `empty`, marked with `long_recording: true` in the catalog. They are never used for training.

A good session:

1. Record `empty`, then `static_presence`, then `motion`.
2. Aim for 30–60 seconds per recording and at least 10 recordings per label.
3. Stay in one room per session, and vary your position and distance.
4. [Add the catalog fields](#add-the-catalog-fields) for each new file.
5. Run `./espectre collect --info` and `python tools/validate_dataset_quality.py`.

## Add the catalog fields

Each recording has an entry in `data/recordings.json`. The collector fills in the technical details. Add the room and role to each new entry as shown below. See [presence experiments](#presence-experiments) for the separate research dataset.

```json
{
  "filename": "static_presence_c6_64sc_dev0000000000000001_20260101_120000_000000_0001.parquet",
  "environment": "bedroom",
  "dataset_role": "exclude"
}
```

- `environment`: a room name. Use the same name for all recordings from the same room.
- `dataset_role`: start with `exclude` while you review the recording. Only single-activity files are eligible for `train`, `selection`, or `holdout`.

Do not add pair fields yourself: the validator creates them.

### Presence experiments

Use [espectre-dev/presence](https://huggingface.co/datasets/espectre-dev/presence) for the published C5, C6, and S3 sessions. The [presence tools](../tools/README.md#frozen-c5-replay) fetch Parquet files from a fixed revision. The separate [motion dataset](https://huggingface.co/datasets/espectre-dev/motion) uses `static_presence` samples as quiet controls for motion detection.

The collector writes Parquet files and local catalog entries. Stage unpublished presence captures and their private catalog together outside Git, for example under `data/untracked/presence-sources/`. Keep them separate from the motion corpus. Record one entry per file with `experiment: breathing`, `dataset_role: exclude`, a session ID, and a trial ID. Use `block` for consecutive files on the same link. Start a new block after a band or path change.

Publish recording conditions in `recordings.parquet`. Record the configured route in `traffic_path`, its evidence in `traffic_path_source`, and the estimated distance between radios in `approx_link_distance_m` when known. Distinguish radio spacing from a participant's distance to the wall. Put reported events, breathing instructions, and uncertain time intervals in `annotations.parquet`. Identify the recording or session and the receivers to which the event applies. Leave unknown values null. Keep model predictions separate from observations.

Before publishing another revision, confirm redistribution rights and participant consent. Replace personal identifiers, source names, free text, and wall-clock timestamps in both tables and embedded metadata. Preserve packet order, both device clocks, and the original signed I/Q bytes. Express host times in microseconds from the first host receipt across all receivers in a session.

Verify the public files against the manifest and update the [revision and manifest digest](../tools/lib/presence_dataset.py). For metadata corrections, compare capture hashes, ordered group membership, and the full decision traces before and after the change. A corrected path can change an input digest even if no group changes. Investigate any difference in votes, motion, or unknown states. Reproduce the [Clocked replay](../tools/README.md#clocked-c5-replay) from the published snapshot before retiring temporary copies. Document results and exclusions in the [feature analysis](FEATURES.md), and retain the code for maintained comparisons in `tools/`.

For the [C5 precision and bandwidth replay](../tools/README.md#c5-precision-and-bandwidth-replay), use the separate `c5-profiles/recordings.parquet` and `c5-profiles/annotations.parquet` tables. Group by session and block, then identify each C5 by its receiver role. These files preserve the original payload widths and relative timing. The default 64-pair reader cannot decode them. Keep both receivers in one split and preserve the reported exclusions and uncertain conditions.

For paired recordings such as `session-09`, keep both receiver streams in the same split. Compare overlapping host-time intervals within a session. The devices have independent clocks, and host timestamps include transport delay. The C6 comparison covers one occupied night and has no empty-room control.

Record confirmed room occupancy, sensor placement, and relevant environmental observations in `description`. Identify uncertain observations explicitly. If someone left during the session but the time is unknown, describe the change at session level and omit counts for segments whose occupancy is uncertain. Keep possible interference sources separate from measured CSI events. A detector alarm alone cannot establish when an appliance was running.

Keep the label tied to the monitored room. If the room is empty while someone walks elsewhere, use `empty` and describe the external motion and its location. For a guided walk followed by a stop, add `external_motion` to each simultaneous recording, for example `{"location": "kitchen", "start_s": 0, "end_s": 120, "timing": "guided"}`. The times are seconds from the common start cue. Keep activity with unknown timing in the session description. Do not assign it to individual windows.

## Check the dataset

These checks cover the local motion catalog and your additions. The [presence replay](../tools/README.md#frozen-c5-replay) verifies the published presence recordings separately.

```bash
./espectre collect --info
python tools/validate_dataset_quality.py
python tools/train_ml_model.py --info
```

- `collect --info` lists the recordings, one table per room.
- `validate_dataset_quality.py` checks every file, creates the pair fields, and updates `data/auto_generated/DATASET_QUALITY_CHECK.md`. A failure (FAIL) blocks training; the feature-space scores are only informative. It never sets dataset roles.
- `train_ml_model.py --info` shows which recordings the trainer will use.

The validator warns when a file has less than 85% occupancy and fails below 70%. Occupancy is the share of filled slots across every full window, from the first complete window to the last packet. Empty slots and stream outages count, so a capture with long gaps cannot pass on its good stretches alone. A file without usable timing information fails; it is never assumed to be 100 pps. See the [tools guide](../tools/README.md#dataset-inspection-and-validation) for options.

## Contributing data

The most useful recordings right now:

- `empty`, to reduce false alarms
- `static_presence`, to make idle detection more robust
- `motion`, from different chips, routers, and room layouts

Prepare your recordings locally before proposing a dataset update.

1. Record at least 10 files per label, if you can.
2. Make sure each file has a single label.
3. Add `environment` and `dataset_role` to every catalog entry.
4. Describe the room and anything unusual in `description`.
5. Run `./espectre collect --info`.
6. Run `python tools/validate_dataset_quality.py` and fix every FAIL.

Coordinate data transfer and publication separately with the maintainers. Describe your setup and summarize the checks in the proposal. Keep measurements, local catalogs, and private annotations out of Git, including pull requests. Check generated reports for identifying information before sharing them.

### Data privacy

`./espectre collect` pseudonymizes new V8 and V9 recordings before writing to disk. It replaces the device ID, uses relative clocks, and omits network endpoints, USB paths, firmware identities, contributor names, and free text. The saved signal, packet order, radio measurements, and timing intervals are preserved. Existing recordings and catalog entries stay unchanged.

For each receiver, the CLI shifts the Wi-Fi RX clock by whole [High Accuracy bins](FEATURES.md#wi-fi-rx-clock-alignment-in-v8-replay) of 80 ms. The first valid `wifi_rx_ts_us` falls between 1 and 80,000 µs, inclusive. All files in the same collection use that receiver’s initial offset. Missing readings do not set the origin. A valid zero counts as a reading. Compute successive intervals modulo 2³² and extend the clock across wraps before comparing bin boundaries. A file previously shifted to 1 µs without retaining the original phase cannot recover it from packet intervals alone.

Run consecutive trials and parallel receivers from the same checkout. The CLI keeps a random key and a monotonic time reference in `.cache/collect/session.json` outside the dataset. This lets the validator match quiet and motion recordings from the same device. The next collection starts a new group after three hours without a new collection or if the monotonic clock moves backwards. Clearing the cache also breaks the link between groups. Keep the cache private.

Activity and radio data can still reveal private information. The CLI preserves labels and custom directory names. Terminal output, filesystem dates, older files, entries added by hand, and captures from other tools may contain identifying information.

- Record only where you have the right to, tell the people affected, and follow privacy laws.
- Before sharing, confirm permission to redistribute the data. Review filenames, the Parquet footer, and `data/recordings.json`. Replace device and room identifiers with pseudonyms, omit original dates and wall-clock times, and remove endpoints, contributor identifiers, and free text.
- Never submit Wi-Fi passwords, SSIDs, BSSIDs, local IP addresses, serial logs, or unrelated personal data.

You keep ownership of your data and are credited in the dataset documentation. See [DCO and CLA](../CONTRIBUTING.md#dco-and-cla) for the contribution terms.

## Reference

### Dataset layout

The [motion dataset](https://huggingface.co/datasets/espectre-dev/motion) is published under GPLv3. Each snapshot includes `SHA256SUMS`, a `recordings.parquet` index, and one packet table per recording under `captures/<label>/`. The index stores roles, explicit pairs, checksums, and pseudonymous room and receiver identifiers. It preserves grouping and relative timing with a day index and a microsecond offset from the first recording on that day.

The installer and collector use the following local layout. The collector creates `mixed/` as needed.

```text
data/
├── recordings.json
├── empty/*.parquet
├── static_presence/*.parquet
├── motion/*.parquet
└── mixed/*.parquet
```

New CLI files use `{label}_{chip}_{num_sc}sc_{device_token}_{random_token}_{save_index}.parquet`. Each file holds one receiver. For a separate directory passed to `--data-dir`, use the same label folders and name its catalog `dataset_info.json`.

### Catalog fields

The local catalog in `data/recordings.json` combines imported and newly collected entries. The installer and CLI assign artificial dates to `collected_at` to preserve grouping and intervals for pairing. New CLI groups start on artificial dates from 2100 onwards. Use the packet clocks for signal timing.

| Field | Meaning |
|-------|---------|
| `filename`, `chip`, `subcarriers`, `device_id` | Which file and device |
| `sha256` | File digest from the published motion index, when available |
| `contributor`, `collected_at`, `description` | New CLI entries have a blank contributor, an artificial date, and a description based on the label |
| `duration_ms`, `num_packets` | Length of the recording |
| `environment` | Room name (set by hand) |
| `dataset_role` | `train`, `selection`, `holdout`, or `exclude` (`mixed` always uses `exclude`). `selection` files are used to choose between candidate models; `holdout` files stay sealed until the final check of the chosen model. The trainer treats a missing role as `exclude`, but the validator fails until every entry has one |
| `experiment`, `session_id`, `trial` | Optional protocol, shared session, and trial identifiers. For breathing experiments, use `experiment: breathing` on `empty` controls, `static_presence` trials, and `mixed` sessions. Order segments within a session by `trial` (for example, `N001`, `N002`) |
| `block`, `traffic_path` | Optional stream identifier within a session and the recorded sensing path. `wifi_raw_peer` uses a peer transmitter and an external receiver. `wifi_raw_ap` targets the associated access point. |
| `received_first`, `received_last` | Optional host timestamps of the first and last packets in a segment, with the UTC offset. Use the packet clock for signal timing |
| `occupancy_expected`, `occupancy_transition` | Optional operator context for mixed recordings. Give an expected count only when it applies to the whole segment. For a change, record `from_people`, `to_people`, `earliest`, `latest`, and `source` on every affected segment. The interval describes one uncertain event across the session and does not establish an exact time or a measured respiration count |
| `band`, `channel`, `capture_profile` | Recorded Wi-Fi band (`2g` or `5g`), channel, and packet format (`ht20` or `vht20`). Only mark a file `vht20` when every packet uses that format. Keep it excluded from training |
| `posture`, `distance_to_wall_m`, `alignment` | Observed posture and approximate position, when known |
| `phases` | Breathing intervals in seconds from capture start, including `start_s` and excluding `end_s`. Use `mode: spontaneous` or `mode: paced`. For paced intervals, `target_cpm` records the cue rate in cycles per minute. Actual breathing was not measured independently |
| `optimal_pair_motion_file`, `optimal_pair_static_presence_file` | The matching recording of the pair (set by the validator) |
| `low_rssi: true` | Weak-signal recording. Allows up to 5% missing records instead of 3% (warning above 1% for both) |
| `synthetic: true` | Generated, not a real measurement |
| `long_recording: true` | Long quiet `empty` recording, used only to test false alarms. With role `exclude`, it is kept only for reference and the quality report |

The validator writes the pair fields itself and never pairs a real recording with a synthetic one. It pairs the closest recordings made within 3 hours of each other with the same chip, subcarrier count, `dataset_role`, and `low_rssi`, and the same device and room when both recordings name them. Recordings with role `exclude` are never paired.

Mark synthetic weak-link recordings with both `low_rssi: true` and `synthetic: true`. Model promotion relies on real recordings.

### Parquet contents

Each labelled capture has one row per packet. `csi_data` is a fixed-width binary column containing normalized signed Q/I bytes, 128 bytes for a 64-subcarrier row. The collector writes one row group with Zstandard compression, uses dictionary encoding for text columns, and stores scalar capture metadata and array types in the Parquet footer. The table shows the arrays returned by the reader. Some fields exist only on recent captures or in private collector output.

| Field | Type | Meaning |
|-------|------|---------|
| `csi_data` | `int8[N, SC*2]` | Raw I/Q data |
| `num_subcarriers` | `int` | Logical subcarrier count, currently `64` |
| `label` | `str` | Dataset label |
| `chip` | `str` | Chip identifier |
| `collected_at` | `str` | ISO timestamp |
| `duration_ms` | `float` | Capture duration |
| `format_version` | `str` | Dataset format version |
| `stream_seq_num` | `uint32[N]` | Stream sequence numbers |
| `raw_stream_sequence` | `uint64[N]` | Raw stream sequence numbers on either transport, including observable gaps |
| `device_ticks_us` | `uint64[N]` | Device monotonic timestamps |
| `phy_mode` | `str[N]` | Per-record PHY mode; current sensing rows use `ht` |
| `ltf_type` | `str[N]` | Per-record LTF type; current sensing rows use `ht-ltf` |
| `channel_width` | `str[N]` | Per-record channel width; current sensing rows use `20` |
| `device_id` | `uint64` | Receiver pseudonym, stable within a [collection group](#data-privacy) |
| `transport` | `str` | CSI output used by `collect`: `http` or `usb` |
| `endpoint`, `transport_target` | `str` | Blank in new CLI recordings |
| `requested_pps` | `float` | Requested UDP rate or expected external peer rate |
| `observed_pps`, `effective_pps` | `float` | Rate estimated from capture packet intervals |
| `raw_protocol_version` | `uint8` | Raw stream framing version, currently `1` |
| `record_version` | `uint8` | CSI record version, currently `8` for labelled captures |
| `frontend` | `str` | Device frontend (`native`, `esphome`, or `matter`) |
| `firmware_version`, `firmware_identity` | `str` | Blank in new CLI recordings |
| `fresh_record_total`, `raw_fresh_record_total` | `uint64` | Final sent-record counter |
| `raw_drop_total` | `uint64` | Final count of raw records not transmitted |
| `send_backpressure_total`, `raw_send_backpressure_total` | `uint64` | Final failed-send backpressure counter |
| `raw_final_stream_sequence` | `uint64` | Final offered-frame sequence used with the final counters to validate the raw-loss invariant |
| `csi_target_pps` | `uint64` | Nominal temporal-admission rate recorded for replay |
| `augmentation_seed` | `uint32` | Per-recording training seed preserved across public filename changes, when present |
| `detector_admitted_packets` | `uint64` | Records accepted by the production temporal sampler during capture review |
| `temporal_missing_slots`, `temporal_excess_packets` | `uint64` | Missing nominal slots and records above the configured slot cadence |
| `temporal_stale_packets`, `temporal_out_of_order_packets` | `uint64` | Records rejected for stale or reversed timing |
| `temporal_occupancy_slots`, `temporal_window_slots` | `uint64` | Occupied and available slots used to calculate mean temporal occupancy |
| `wifi_rx_ts_us` | `uint32[N]` | Optional Wi-Fi RX timestamps with [80 ms bin alignment](#data-privacy) |
| `wifi_rx_start_ts_ns` | `uint64[N]` | Optional RX-start estimate |
| `channel` | `uint8[N]` | Optional per-packet Wi-Fi channel |
| `rssi_dbm` | `int16[N]` | Optional RSSI metadata |
| `noise_floor_dbm` | `int16[N]` | Optional noise-floor metadata |

CSI values use Espressif order, `[Q0, I0, Q1, I1, ...]`.

```python
import numpy as np

Q = csi_data[:, 0::2].astype(float)
I = csi_data[:, 1::2].astype(float)
amplitudes = np.sqrt(I**2 + Q**2)
phases = np.arctan2(Q, I)
```

### Loading data

Use the shared reader to normalize subcarrier order across chips. This example includes every row, even those the detector would skip.

```python
from pathlib import Path
from tools.lib.csi_io import load_parquet_arrays

path = next(Path("data/static_presence").glob("*.parquet"))
data = load_parquet_arrays(path)
csi_data = data["csi_data"]
label = str(data["label"])
```

To replay the same file with the detector's packet filters (HT20, HT-LTF, 64 subcarriers), use the packet reader.

```python
from tools.lib.csi_io import load_parquet_as_packets

packets = load_parquet_as_packets(path)
```

- Old recordings without any PHY fields are accepted only if their data already has the 64-subcarrier HT20 layout.
- A file with only some PHY fields is rejected as suspect.
- Pass `keep_all_phy=True` to see every row, including other capture profiles.

The dataset validator and the C++ test loader use the same view, so skipped rows show up as gaps in the continuity checks.

### V9 recordings

#### Private V9 recordings

Use [`collect --record-version 9`](CLI.md#collect) to inspect original driver bytes without detector sampling or label assignment. The device still applies [capture and traffic checks](CSI.md#detector-input-and-raw-collection). Review [data privacy](#data-privacy) before sharing.

Each `capture-*.parquet` file contains one row per packet. The CLI replaces the session ID in `frame_prefix` with a random token for the entire run. It writes the receiver pseudonym and relative device clocks into `record_header` and uses the same clocks in the scalar columns. The rest of the [wire frame](API.md#csi-record-layout) stays intact. The `payload` column preserves both estimates and any trailing bytes. Payload lengths may vary within a file. A second estimate shares the first estimate's packet timestamp.

Use the streaming reader in capture order. The example reads a session saved with `--output-dir .tmp/experiments/receiver`.

```python
from pathlib import Path
from tools.lib.csi_io import decode_v9, iter_v9_packets, normalize_v9, project_v9_ht40_sums

for path in sorted(Path(".tmp/experiments/receiver").glob("capture-*.parquet")):
    for packet in iter_v9_packets(path):
        for index in range(packet.v9.estimate_count):
            components = decode_v9(packet, index)
            if packet.v9.precision == 8 and packet.v9.layout in (1, 2, 3, 4) and packet.channel_width == "20":
                centered = normalize_v9(packet, index)
            elif packet.channel_width == "40":
                pair_sums = project_v9_ht40_sums(packet, index)
```

`decode_v9` returns signed components in driver order for one zero-based estimate. Experimental 12-bit samples use `int16` and exclude trailing bytes. The 108-byte layout needs independent validation before analysis. `normalize_v9` builds a separate 8-bit, 64-bin view of a 20 MHz estimate with invalid components masked and no detector fills.

For HT40, `project_v9_ht40_sums` returns the signed 16-bit sums of adjacent I/Q components within one estimate. Divide by two in floating point for the exact complex mean in driver units. To reproduce the rounded V8 grid, use `project_v9_ht40_pairs(packet, 0)`. Keep the 40 MHz label when comparing with HT20. HE20 SU (layout 7) retains its own grid. The original bytes remain in `packet.raw_payload`, including alignment padding.

Use `ht_smoothing_recommended(packet)` from `tools.lib.csi_io` to read the [HT smoothing recommendation](API.md#csi-record-layout) on any supported chip. Keep `None` (unknown) separate from `False` (off). For [HT40 detector replay](../tools/README.md#c5-precision-and-bandwidth-replay), call `process_v9_sums(packet, timestamp_us)` on a separate `Ht40Realigner` instance for each link. It uses the first estimate and applies no smoothing correction to STBC. Reserve `process_v9` for the rounded comparison.

To save packets from your own receiver, use `with V9ParquetWriter(path) as writer:` from `tools.lib.csi_io` and call `writer.write(packet)` for each V9 packet. The writer creates a new file and flushes bounded batches. This low-level API stores the metadata you supply. Only the CLI applies the privacy rules automatically.

Use `device_ticks_us` for elapsed time on one device. The CLI starts `device_ticks_us` and `wifi_rx_start_ts_ns` at one on their first valid readings. The optional `wifi_rx_ts_us` keeps its [High Accuracy bin alignment](#data-privacy) and wraps at 32 bits. Host `timestamp` (seconds) and `host_monotonic_ns` (nanoseconds) measure elapsed time from the first packet across all chunks, including buffering delays.

To align parallel V9 captures on the same host, check that `clock_group` matches in each `summary.json`. Add each run's `session_offset_ns` to its `host_monotonic_ns` to obtain a common timeline. Device clocks and stream sequences are local to each board. Matching sequence numbers do not establish that two boards measured the same transmission.

Check `summary.json` for completion status, per-file counts, sequence gaps, device drops, and send backpressure. A device drop can also appear as a sequence gap, so avoid adding these counts. Check the STBC counts by source, band, and PHY, keeping unknown observations separate. Compare like sources and layouts. Automatic gain control makes absolute amplitudes unreliable across packets.

#### Publishing V9 recordings

Publish the raw driver payloads of consented research recordings in the existing public [motion](https://huggingface.co/datasets/espectre-dev/motion/tree/main/v9) or [presence](https://huggingface.co/datasets/espectre-dev/presence/tree/main/v9) dataset. Use motion for guided movement trials and presence for occupancy observations. Confirm permission to publish from everyone affected. Keep local originals, private notes, and working files outside Git. Follow the [privacy checklist](#data-privacy) even for pseudonymized CLI output.

1. Stage each single-receiver capture as `v9/captures/session-NN.parquet` with `export_capture(source, destination, session_id)` from `tools.lib.v9_dataset`. Use a new dataset-local alias. Pass a path or an ordered list of chunks from the same stream. The exporter rewrites binary identifiers and clock origins together with their scalar copies. It retains the full driver payload, padding, receive evidence, and counters. Check that the input and export have identical packet order, payload hashes, relative clock intervals, and [High Accuracy bin assignments](FEATURES.md#stbc-estimate-combining-on-c6). Preserve the first valid Wi-Fi RX timestamp modulo 80 ms. A clock origin already lost in an earlier conversion cannot be recovered from packet intervals.
2. Append the returned fields to `v9/recordings.parquet` with the dataset-relative `filename`, `condition`, `first_sample_us`, and `dataset_role=exclude`. Keep observed layouts, precisions, widths, PHY modes, LTF types, STBC states, and estimate counts as separate lists. Read the actual combination from each packet. Never infer LLTF precision or the second estimate from byte length.
3. Add `v9/annotations.parquet` rows with `session_id`, inclusive `first_sequence` and `last_sequence`, half-open `start_us` and `end_us`, `label`, `occupancy`, and `evidence`. For unframed records without stream sequences, use one-based row positions. Cover every packet once. Record uncertain intervals as `unknown`. Use participant reports and protocol cues as evidence. Keep predictions and personal details out of the labels. If necessary, add `v9/exclusions.parquet` with the session, inclusive sequence bounds, zero-based `estimate_index`, and a reason. Keep the affected payloads.
4. Update the dataset card and `v9/SHA256SUMS` with dataset-relative paths to all V9 Parquet files. Preserve the motion benchmark manifest. Include the V9 files, their manifest, and the card in the presence root manifest. Check the staged changes against the previous release, preserving historical packet hashes, ordered groups, and replay decisions.
5. Publish only reviewed files to the corresponding public dataset. Pin the new revision and manifest digest in the dataset module. Run the [anonymous readback](../tools/README.md#raw-v9-datasets) and compare the payload hashes with the source before removing any reviewed temporary copies.

#### Paired STBC replay

Use the [C6 comparison](FEATURES.md#stbc-estimate-combining-on-c6) as a protocol for new recordings. For an existing trial, load the [public V9 supplement](../tools/README.md#raw-v9-datasets) and use the indexed annotations and exclusions. The original motion benchmark and C5 profiles contain one estimate per packet. Record associated AP downlinks with V9, keep promiscuous mode off, and verify the actual packet width and STBC indication before collecting labels. An AP can advertise STBC and still send every reply without it.

1. **Check the raw input.** For a diagnostic receiver, count driver lengths and available receive flags at callback entry before filtering or normalization. Read counters outside the callback. Separately count accepted AP frames, stream sequences, drops, and exclusions. Compare `rx_estimate_len` when available with the retained payload and the [declared estimate boundaries](API.md#csi-record-layout). Allow for layout-specific padding.
2. **Select the paired cohort.** Require the intended source, HT-LTF, width, two complete estimates, and checked STBC present. Keep unknown, conflicting, and single-estimate records in separate counts. For full-width C6 HT40, check each estimate independently with `project_ht40_sums(components.reshape(1, -1), layout="full")[0]` from `tools.lib.csi_io`. Compare it with the projection from the declared layout. Record ambiguous or conflicting sequences and exclude them from every paired method, including the first-estimate control. Preserve the originals.
3. **Project the same packets.** Compare corresponding tones across estimates. For HT40, keep both adjacent tones in each estimate until the operation order is known. A complex mean must precede any operation that discards phase. For two magnitude operations, reduce frequency first. Widen components before addition and use at least 32-bit arithmetic for squared sums. Keep a single timestamp, sequence, and label for the two estimates. Run temporal admission once and reuse the decisions for every method.
4. **Separate calibration from scoring.** Keep fixed thresholds, independent automatic startup, and thresholds fitted on other intervals in separate reports. Record the window, evaluation cadence, ON and OFF counts, startup duration, buffer reset, and scored time. Compare only common eligible intervals. Count ON transitions, time ON, and distinct motion events separately.
5. **Keep the labels independent.** For the guided protocol alternate ten seconds of seated stillness and ten seconds of movement three times. Exclude the first three seconds after each cue. Collect confirmed empty periods separately. Mark uncertain intervals unknown, preserve participant corrections, and keep detector agreement out of the labels. For a concurrent link, align clocks from packet receipt times before comparing decisions.

#### Station feedback and CSI gaps

Use a private diagnostic receiver associated with the test AP. Survey both ends, select the strongest shared BSSID for the baseline, and verify it after every association. Keep the sender, source, band, channel, bandwidth, placement, and offered rate fixed. Separate AP downlinks from direct peer trials. Record AP association mode and peer CSI profile separately. A receiver can negotiate HE20 with its AP while measuring VHT20 peer frames. Neither the association nor a [V9 record](API.md#csi-record-layout) proves that the AP requested sounding. Stay associated and keep promiscuous mode off.

1. For the [HE comparison](FEATURES.md#vht-feedback-and-csi-gaps-on-c5), hold VHT SU enabled and VHT MU disabled on the C5 receiver. Alternate HE feedback enabled, disabled, and enabled again. Switch HE SU and all three triggered feedback flags together. Verify the four flags and HE20 negotiation after each association. Discard comparisons where the PHY or source changed. Check a separate 2.4 GHz link for C6.
2. Count the sender's attempts and completions, the receiver's accepted CSI before temporal sampling, and return ACK CSI where supported. Measure rates from device counter changes over each phase. Record Wi-Fi RX timestamps and callback times separately. Use the RX clock for gaps of at least 15 ms at 100 packets/s. Require consecutive device sequence numbers and exclude intervals spanning serial omissions. Use the receiver's monotonic clock for callbacks and both sides of each counter read. Never compare absolute timestamps across devices or clock domains.
3. On the tested C5 driver, the private `esp_test_get_hw_tb_statistics` fields include `tx_bfrpt`, `vht_bfrpt`, `polled_vht_bfrpt`, `rx_trig`, and `tb_times`. Cross-check with `esp_test_get_rx_ctrls` fields such as `ndpa_su`, `ndpa_mu`, `ndpa_cqi`, and `bfrp` where available. Start with one read per second. Check return codes, counter width, wrap, saturation, read cost, and actual intervals before sampling from a separate task at about 2 ms. Count queue drops and serial gaps. Repeat with slow polling to control for measurement effects.
4. Match total and VHT increments one to one across overlapping read intervals. Treat any residual as a candidate only. Require corroboration and a response to the HE switch before attributing it to HE. An announcement may target another station. Flat or saturated counters can leave the result unknown.
5. For intervals bounded to 5 ms, report both the share of feedback midpoints inside a CSI gap and the share of gaps containing one or more midpoints. Repeat with the entire interval inside the gap and compare with circular time shifts. Exclude resets, reassociations, firmware changes, and missing observations. Preserve separate counts for each condition.

On the [C6 test driver](FEATURES.md#he-feedback-and-periodic-gaps-on-c6), the control-frame getter was unavailable. Record missing observations separately from counters that return zero. When looking for periodic delays, count gaps followed by short intervals. Estimate phase on the first half of each run, then compare the coverage of gap starts and all interval starts in the second half. Use the same fraction of each candidate period.

For [VHT20 transmit checks](FEATURES.md#vht20-peer-transmission-from-an-he-associated-c5), reverse peer roles. Record both protocol masks, the effective band policy at startup and after reconnect, the negotiated PHY, the public rate API result, and any fallback. Verify the persisted settings on the device. A pinned BSSID establishes which AP the station joined but does not establish the radio's startup band policy.

#### HT shape and power controls

Keep independent histories by receiver, AP or peer, PHY, LTF, width, and recording session. Preserve history across file chunks within the same recording. For the [HT transition comparison](FEATURES.md#ht40-smoothing-transitions), use consecutive packets with contiguous sequence numbers, a single verified non-STBC estimate, and positive intervals of at most 50 ms on both device clocks. Keep unknown flags separate. Measure changes in normalized spectral shape, total power ratios, and elapsed time independently before temporal sampling. Report excluded transitions and compare against steady-flag pairs.

For [link variation](FEATURES.md#esp32-s3-power-steps-and-ht20-link-variation), repeat each link in verified quiet conditions and with independently timed movements. Include short gestures at a falling edge and away from any edge. Replay the same packets with and without correction, preserving detector history. Report detections lost, gained, and delayed on the same gestures. A scheduled cue or a second link alone cannot establish what moved.

### Collection notes

- AGC stays on during collection.
- With the host UDP sender, `--pps` sets the traffic rate. With `--no-udp`, set it to the nominal rate of the peer.
- The traffic marker is the four bytes `F0 9F 91 BB` (`"👻".encode("utf-8")`), sent to the device's advertised UDP port.
- Training uses only HT20 + HT-LTF + 64 subcarriers. The device may capture `lltf20` (classic ESP32, ESP32-S2) or `vht20` (5 GHz); those rows keep their PHY fields and are left out of the default view.
- Raw records also carry timing and radio data: `device_ticks_us`, `wifi_rx_ts_us` and `wifi_rx_start_ts_ns` when available, `channel`, `rssi_dbm`, and `noise_floor_dbm`.
- The dataset rules come from earlier decisions recorded in the [ADR index](adr/README.md).

## Next steps

- [ML training guide](ML_TRAINING.md): train, export, and check the model
- [CSI collection](API.md#csi-collection): the raw stream format
- [Tools guide](../tools/README.md): analysis helpers
