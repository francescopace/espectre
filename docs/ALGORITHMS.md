# Algorithms

This reference describes the detectors and signal processing in the current release. It is written for detector and firmware contributors; operators should start with the [troubleshooting guide](TROUBLESHOOTING.md).

Feature experiments are in the [feature analysis](FEATURES.md), design decisions in the [ADR index](adr/README.md), and measured results in the [performance report](performance/README.md).

Terms used below:

- **CSI:** channel state information, the Wi-Fi channel measurement captured for each packet.
- **Subcarrier:** one narrow frequency bin inside the Wi-Fi channel.
- **HT20:** the 20 MHz 802.11n channel layout the detectors use.
- **AGC:** the radio's automatic gain control. ESPectre leaves it on, so features must not depend on signal scale.
- **CV:** coefficient of variation, the standard deviation divided by the mean.
- **pps:** CSI packets per second. *Accepted* pps is what capture delivers; *admitted* pps is what reaches the detector after temporal admission.

## Overview

ESPectre reads the amplitudes of a fixed set of subcarriers, turns them into scale-invariant signals, and feeds them to one of two detection profiles:

- **Lightweight Detection** (`lightweight`, `LightweightDetector`): the default, a two-feature statistical model.
- **High-Accuracy Detection** (`high_accuracy`, `HighAccuracyDetector`): a small neural network over eight features.

Example raw CSI amplitude windows for an empty room, a person standing still, and motion:

![CSI amplitude heatmaps for empty, static presence, and motion](web/assets/images/guides/csi-amplitude-heatmap.webp)

In short:

- AGC stays on.
- A fixed set of 12 subcarriers feeds turbulence and L1 displacement. Aggregated turbulence averages neighboring bins. Channel-shape features read the full 56-bin band.
- Lightweight combines `turb_autocorr` and `turb_iqr_over_mean_aggr` with fixed weights.
- High Accuracy uses eight scale-invariant features.

## Why two detection profiles

The two profiles trade cost against quality:

- **Lightweight** tracks two features and does less work per packet. It leaves more CPU and memory for the rest of the firmware, but is less accurate and generalizes less well to new rooms.
- **High Accuracy** tracks eight features and runs a small neural network. It costs more CPU and memory, detects better, and needs no quiet-room calibration because its threshold is trained.

In firmware that can switch profiles at runtime, choosing Lightweight reduces working memory and per-packet work, but the ML code and weights may stay in flash.

## Processing pipeline

The diagrams below use the centered detector grid. For [experimental HT40](CSI.md#experimental-ht40), the capture path keeps adjacent I/Q sums in half units. The detector divides the sum of their squares by four to recover the energy of the complex mean. Phase uses the same sums and excludes a tone when either absolute component reaches 254, equivalent to 127 in driver units. Only this profile can apply selective amplitude realignment before temporal admission. The grid occupies a wider physical band. The motion models, selected bins, and thresholds stay the same. Raw records branch off before realignment.

```text
CSI packet
  -> fixed 12-subcarrier amplitudes
       -> CV turbulence (std / mean)
       -> optional Hampel / low-pass filtering
  -> 56-bin live complex profile
       -> Lightweight aggregated turbulence or ML L1 and trajectory trackers
  -> detector-specific metric or feature extraction
  -> thresholded motion state
```

At startup, Lightweight calibrates its threshold; High Accuracy starts from its trained threshold once its feature window is full. See [calibration summary](#calibration-summary).

## Detector timing

The detector runs on elapsed time, not on packet counts:

| Quantity | Production setting | At 100 pps |
| --- | --- | --- |
| Detector window | `1000 ms` | 100 samples |
| Evaluation interval | `250 ms` | time-based |
| CSI target rate | `100 pps` | one `10 ms` slot |
| Minimum valid occupancy | `70%` | at least 70 valid slots |
| ML L1 profile-displacement lag | `100 ms` | 10 slots |
| Turbulence autocorrelation lag | `10 ms` | 1 slot |

### Temporal admission

The runtime divides time into fixed slots derived from `csi_target_pps`, not from the measured packet rate:

- Each slot admits at most one packet. Packets in the same slot compete with the pending candidate for the closest timestamp to the center. A packet in a later slot commits the pending candidate before the sampler considers the new packet.
- When two packets compete for one slot, the loser can take the free slot next to it, on its side, if it is within three quarters of a slot of that slot's center. Jitter then leaves fewer empty slots.
- By default, two selected packets are at least half a slot apart. With `csi_sample_spacing: distinct`, they only need distinct timestamps, which helps on congested channels where frames arrive in back-to-back pairs. Packets that find no slot count as *excess*.
- Duplicate, stale, and out-of-order timestamps are rejected. Wall-clock time is used only to reject packets that waited too long in the processing queue.
- Missing slots stay empty. Window statistics use the valid samples; lagged features need valid samples at the exact slot offsets.
- A gap as long as the window clears detector history at once.
- Detection is ready after one full window with at least 70% valid slots. Once ready, the runtime keeps reporting it through coverage dips below 70% that last less than one window; stale input or a cleared history ends readiness at once.

Changing the detector or starting calibration clears the window but keeps the slot grid. A displaced packet can fill the first slot of the new window, but it cannot refill a slot before that origin. The first committed packet of a new grid has no missing slots before it. Each later commit counts only the intervening slots as missing.

The C++ sampler and the Python host replay track occupancy with one byte per slot. When the grid advances by at least one window, both clear occupancy in bulk. Rounding to the nearest slot can advance a full window even when the time between packets falls just short of the gap timeout. In that case the grid keeps its phase.

Clearing history discards the pending packet and starts a new grid while preserving the diagnostic counters. A full reset also clears the counters. Changing the target rate or window rebuilds the detector. The measured rate never does.

Live sensing, replay, training, Python validation, and C++ replay all apply the same admission before feature processing. Replay data must carry trustworthy timestamps; packets without advancing timestamps add no evidence. See the [fixed temporal-admission ADR](adr/2026-08-15-use-fixed-temporal-csi-admission.md), [Wi-Fi and CSI lifecycle](ARCHITECTURE.md#shared-wi-fi-and-csi-lifecycle), [CSI collection](API.md#csi-collection), and the [ML training guide](ML_TRAINING.md).

Evaluation cadence uses the RX time between admitted packets, jitter included. Slot counts describe window coverage; they do not replace those timestamps.

### Window size

The window length and `csi_target_pps` set the number of slots:

```text
window_slots = ceil(csi_target_pps * segmentation_window_size_ms / 1000)
```

The model, replay gates, and published performance report use `1000 ms`. Other values change feature timing and response time. The [Lightweight timing comparison](FEATURES.md#lightweight-window-and-on-confirmations) separates window length from ON confirmations. Use the threshold and motion hits to tune false positives or latency. If a product needs another window, revalidate the detector and the C++/Python parity gates at that setting.

### Motion-hit filtering

The detector processes every admitted packet but evaluates only every `evaluation_interval_ms`. Each evaluation gives a raw `IDLE` or `MOTION` reading:

- `motion_on_hits` consecutive `MOTION` readings switch the state to `MOTION`.
- `motion_off_hits` consecutive `IDLE` readings switch it back.
- One reading that agrees with the current state resets the count.
- An evaluation made while the detector is not ready gives no reading. It keeps the current state and the count, so a brief coverage dip cannot switch `MOTION` off.

Hits count evaluations, not windows. With the default 250 ms interval:

| Transition | Hits | Confirmation delay |
|------------|------|--------------------|
| `IDLE -> MOTION` | `4` | about `0.75-1.0 s` |
| `MOTION -> IDLE` | `3` | about `0.50-0.75 s` |

The shorter delay applies when the change lines up with an evaluation. The window and missing input can add more delay.

ESPHome, Native, and Matter expose and persist the hit counts. Telemetry is published once `ready_to_publish` is true and a client asks for it; see the [API reference](API.md).

## AGC-active normalization

The shared turbulence signal is:

```text
turbulence = std(amplitudes) / mean(amplitudes)
```

This coefficient-of-variation form is gain-invariant:

```text
CV(kA) = std(kA) / mean(kA) = std(A) / mean(A)
```

If AGC scales all amplitudes by a factor `k`, turbulence stays unchanged. This same AGC-active normalization model is used across:

- runtime detection
- host collection
- dataset schema
- offline ML tooling

## Fixed subcarrier set

Both detectors sample the same fixed 12-subcarrier set for their turbulence and L1-displacement features:

```text
[4, 8, 13, 18, 23, 28, 36, 41, 46, 51, 56, 60]
```

These bins are subcarriers `+/-4, +/-9, +/-14, +/-19, +/-24, +/-28`, and they assume the centered convention where bin `32` is DC. Classic-MAC parts deliver CSI in Espressif's native `0~31, -32~-1` order instead, so the capture path rotates those payloads before band selection; see [`csi_format.h`](../src/cpp/core/csi_format.h).

The active runtime no longer selects subcarriers for each session. This set is part of the current detector definition. The indices come from measured channel coherence, not a detection-metric search: motion perturbation stays coherent over about 10 subcarriers while quiet noise is nearly independent per tone, so spreading the selected tones across the band provides independent observations. For the full rationale behind the band and the count, see [`2026-07-25-select-the-classic-band-from-channel-coherence.md`](adr/2026-07-25-select-the-classic-band-from-channel-coherence.md).

### Bands for frequency-domain features

The 12-tone set is a sampling of the spectrum, and it serves the features that build a time series out of it. Aggregated turbulence averages a five-bin live-band neighborhood around each selected tone. Channel-shape features instead measure structure across frequency inside a single packet, so they read the full HT20 live band: bins `4..31` and `33..60`, the 56 subcarriers left after the guard bands and the DC null.

| Feature family | Band | Why |
| --- | --- | --- |
| Normal `turb_*`, `l1_delta_*` | 12 selected tones | builds a time series, where span buys independent looks |
| `turb_iqr_over_mean_aggr` | five-bin neighborhoods around the 12 selected tones | suppresses per-tone noise before building the turbulence series |
| `chan_shape_*` | 56 live bins | measures shape across frequency, which decimation would remove |

The split follows from what each family measures rather than from independent band choices. Historical frequency-coherence candidates remain host-only because they need live-bin pairs at fixed separations; production no longer pays that complex full-band cost.

Both runtimes use the same guard-band, DC-null, and adjacent-bin aggregation rules in [`csi_format.h`](../src/cpp/core/csi_format.h) and [`segmentation.py`](../tools/lib/segmentation.py). The ML channel-shape live band remains defined identically in [`ml_feature_trackers.h`](../src/cpp/core/ml_feature_trackers.h) and [`ml_feature_trackers.py`](../tools/lib/ml_feature_trackers.py).

Capture layouts and normalization are described in [normalization](CSI.md#normalization). For LLTF, the missing tones ±27 and ±28 stay zero in raw data; the detector copies them from the nearest live ±26 tone before extracting features.

## Signal conditioning

Optional filters operate on the scalar turbulence stream before detector evaluation.

### Hampel filter

Default: enabled (`window=7`, `threshold=5.0` MAD)

Hampel filtering feeds both `lightweight` and `high_accuracy`. It removes large outliers using the median absolute deviation:

```text
MAD = median(|x_i - median(x)|)
```

Packets that exceed the configured MAD-scaled deviation are replaced by the current window median.

### Low-pass filter

Default: disabled

The low-pass stage is a first-order Butterworth IIR filter applied to the turbulence signal before detector evaluation. Use the [troubleshooting guide](TROUBLESHOOTING.md) for the operational trade-off between false-positive reduction and responsiveness.

The current C++ implementations calculate low-pass coefficients against a nominal `100 Hz` sample rate. `lowpass_cutoff` has its nominal frequency meaning when the admitted stream follows that regular cadence. A different target or substantial missing-slot pattern changes the effective time scale, so treat that combination as an experiment and revalidate it.

## Lightweight implementation: LightweightDetector

`LightweightDetector` is the production non-ML path. It combines:

- lag-1 autocorrelation of the gain-invariant turbulence stream
- robust relative IQR of adjacent-bin aggregated turbulence
- a fixed, weighted logistic fusion with no voting branches

### Turbulence autocorrelation

Per-packet turbulence is the spatial coefficient of variation:

```text
t_i = std(A_i) / mean(A_i)
```

After Hampel filtering, Lightweight calculates lag-1 autocorrelation over the turbulence window. This input is invariant under ideal uniform scaling because the coefficient of variation is itself a ratio. The shared `hampel_enabled` setting still controls the turbulence filter in both runtimes, and the same filtered turbulence stream feeds the ML `turb_*` features.

Lightweight does not allocate or update an L1-delta tracker. The tracker remains conditional on the exported feature IDs in ML, where `l1_delta_lag_ratio` consumes it. Current runtime-state ownership and measured feature costs are recorded in the [feature analysis](FEATURES.md).

### Aggregated turbulence IQR

Lightweight's second input reuses the same `W=5` adjacent-magnitude aggregation as ML. Each selected tone is replaced by the mean amplitude of its five-bin live-band neighborhood, with the DC null skipped and edge windows clamped to bins 4–60. Spatial turbulence is then computed as `std/mean` and filtered into a dedicated ring.

```text
turb_iqr_over_mean_aggr = (Q75(x_aggr) - Q25(x_aggr)) / max(abs(mean(x_aggr)), 1e-6)
```

The robust spread is dimensionless and gain-invariant. Lightweight maintains one additional window-sized float ring plus its Hampel and low-pass state, but it no longer extracts complex full-band coherence. The packet magnitude frame is computed once and shared by the normal and aggregated turbulence paths.

### Weighted fusion

Lightweight evaluates motion only when both the direct and aggregated turbulence windows are full and each holds enough valid samples. If either stream falls short, the detector reports idle with a zero motion metric.

Lightweight standardizes `turb_autocorr` and `turb_iqr_over_mean_aggr` with fixed training statistics, applies a two-term linear model, and converts its logit to a probability:

```text
logit = b + w_ac * z(turb_autocorr) + w_iqr * z(turb_iqr_over_mean_aggr)
probability = 1 / (1 + exp(-logit))
motion = probability > threshold
```

The coefficients come from grouped, de-overlapped out-of-fold training balanced by class, chip, and session. The global operating point is then selected on sequential production replay because a dense-window OOF false-positive rate does not encode the empty-room alarm budget. Current results and alarm gates live in the generated [performance report](performance/README.md). The runtime contains no majority vote or recovery branch in the score itself; all runtime adaptation happens at the threshold.

### Startup threshold calibration

At startup, Lightweight begins from the validated global probability threshold and shifts its logit using the session's startup `q95` relative to the training idle reference. The shift applies `50%` of the observed session-to-training offset:

```text
adapted_logit = logit(base_threshold) +
                0.5 * (startup_q95 - train_idle_q95)
threshold = sigmoid(adapted_logit)
```

Calibration reads 10 seconds of ready evaluations, about 40 at the default cadence. When dropping the worst contiguous 5 seconds lowers the startup `q95` by more than `2.5` logits, the window holds a burst: calibration continues in 5-second steps, up to 30 seconds, until the rest is clean, and the threshold comes from the rest. A passing person drops out; a noisy link repeats its episodes, so they stay in. This keeps the learned two-feature boundary intact while letting the threshold follow a session whose quiet baseline starts above or below the training reference. Runtime adjustments stay on the same `0.0-1.0` probability scale and remain active until recalibration or reboot.

The adaptation is bounded. Fewer than `28` ready evaluations keep the base threshold, and the result stays between the training idle `q95` (`0.095`) and `0.987`. Every calibration restarts on an evaluation above the motion ceiling (`0.9933`), or above the live threshold when a recalibration runs under the setup that produced it and that threshold is lower. If no quiet window arrives within about 30 seconds, calibration fails and keeps the threshold in force. The [SDK integration guide](../src/cpp/sdk_integration.dox) documents the conditions.

A threshold above `0.89` only arises on links whose metric stays high at rest. The runtime then logs a noisy-link warning: Lightweight precision is limited there, and High Accuracy is the better profile.

The settled-level rule cannot create a high threshold. It only ever lowers one after a long quiet dwell.

### Known limits

Lightweight is less robust than High Accuracy in quiet rooms and in rooms it was not trained on. Per-chip results are in the [performance report](performance/README.md). No additional feature pair or triplet is approved for Lightweight on the current corpus; see the [feature analysis](FEATURES.md).

### Settled-level threshold recovery

The detector revisits the threshold once a session proves itself quieter than its own opening. Every `20` evaluations it records the maximum metric logit in that block, keeps the last `12` blocks, and once the ring is full compares the median of those maxima against the live threshold. If that level plus `LIGHTWEIGHT_SETTLE_MARGIN_LOGITS` sits below the threshold, the threshold drops to it. The shared runtime reports that control-plane change through `on_threshold_changed`; frontend and transport propagation are documented in [runtime contract](ARCHITECTURE.md#runtime-contract) and [MQTT topics](API.md#mqtt-topics).

The recovery has these safeguards:

- It only lowers the threshold, so recovery cannot hide motion that the calibrated threshold would have caught.
- Real activity raises the block maxima above the current threshold and prevents a change. A decrease requires a long quiet stretch.
- The candidate is the median of block maxima. One spike or one quiet block cannot move it.
- It never lowers the threshold below the training idle `q95` (`0.095`).

The current `20`-evaluation blocks, `12`-block ring, and `2.7`-logit margin produce a `60 s` dwell at the nominal cadence. The reasoning behind the recovery rule is in the [Lightweight detector ADR](adr/2026-07-08-define-the-lightweight-detector.md). The temporal-admission contract that prompted the `2.7` revalidation is recorded in the [fixed temporal-admission ADR](adr/2026-08-15-use-fixed-temporal-csi-admission.md).

Its limit is the mirror of its safety. A room that grows genuinely noisier after the threshold has come down cannot push it back up; only a recalibration does that.

### Implementation status

Current aligned implementations:

- `tools/lib/lightweight_detector.py`
- `src/cpp/core/lightweight_detector.*`

## High-Accuracy implementation: HighAccuracyDetector

`HighAccuracyDetector` is the production neural detector. It treats motion detection as a binary classification problem over a sliding window and outputs a probability in the range `0.0-1.0`.

Current threshold:

```text
motion if probability > 0.5
```

High-Accuracy Detection skips startup threshold calibration. Detection begins after CSI is ready and the feature window has filled.

### Current runtime topology

The production export is a compact MLP:

```text
Input (8 features)
  -> Dense(24, ReLU)
  -> Dense(12, ReLU)
  -> Dense(1, Sigmoid)
```

Total parameter count: 529

The runtime accepts exported hidden-layer layouts generated by the training script, but the committed production artifact currently uses the topology above.

### Production feature set

The production model consumes these eight scale-invariant inputs, in export order:

1. `turb_iqr_over_mean_aggr`
2. `turb_autocorr`
3. `turb_zcr`
4. `l1_delta_lag_ratio`
5. `chan_shape_spread_subband`
6. `chan_shape_coherent_innovation_energy`
7. `chan_shape_excess_path`
8. `chan_shape_subband_kendall_lag_excess`

Every member is a gain-invariant ratio, correlation, crossing rate, or normalized channel-shape geometry. The exact definitions, physical interpretations, implementation locations, retained metrics, and candidate-admission rules live in the [feature analysis](FEATURES.md).

The first three inputs come from the normal and adjacent-bin aggregated turbulence streams, the fourth comes from normalized profile displacement, and the final four share one physical-time channel-trajectory tracker. Packet timestamps preserve the trajectory scale through rate changes and loss. Consecutive identical CSI payloads contribute no additional profiles, but their timestamps still advance the window and expire old trajectory features. Runtime state remains conditional on the exported feature IDs, so superseded features do not retain inactive trackers. [current production ML set](FEATURES.md#current-production-ml-set) owns the exact formulas, physical interpretations, storage representation, implementation locations, and retained evidence.

### Inference flow

```text
CSI packet
  -> turbulence path
  -> optional filters
  -> sliding window
  -> scale-invariant feature extraction
  -> exported log1p compression of right-skewed inputs
  -> MLP inference
  -> probability threshold at 0.5
```

Features whose exported log scale is zero pass through the compression unchanged.

### Runtime alignment

The same production feature set is used by:

- `tools/lib/csi_features.py`
- `src/cpp/core/ml_*`
- `tools/train_ml_model.py` exports

## Experimental stationary presence

The [Native ESP32-C5 trial](../src/cpp/frontend/native/README.md#experimental-stationary-presence) uses one SDK `PresenceDetector` running B/BOTH with Clocked. Every five seconds it combines the active motion profile's debounced output with evidence of smaller changes in the radio path. The detector can start in an occupied room without an empty-room reference. It reports presence separately from motion. It cannot tell which side of a wall a change came from.

### Signal and noise

The temporal sampler selects each packet once. Its CSI belongs to the time the receiver observed the selected packet. A later packet can release that selection in the next five-second group. The resulting motion evaluation belongs to the release group. The detector reuses the amplitudes computed for motion, including [LLTF edge filling](CSI.md#detector-input-and-raw-collection) on Wi-Fi Raw.

Each admitted packet contributes 17 values. Normalization removes a common positive gain before clipping and quantization.

- Divide each of the 12 frequency-ordered five-tone neighborhood averages by their sum. The sums of the first four and last four shares measure shifts between opposite ends of the channel.
- Normalize the 56 active tone amplitudes by their L2 norm and project them onto the first three nonconstant cosine modes. These capture broad changes in channel shape.
- Exclude clipped tones and tones below 10% of the packet's RMS amplitude from the phase calculation. Estimate a linear phase slope from adjacent tones and remove it. Sum the corrected complex values in three bands of 18, 20, and 18 tones. Use the real and imaginary parts of the unit phasor for the two outer phases minus twice the middle phase. This phase closure cancels common rotation.

Split admitted packets in each 500 ms bin into alternating groups. For each value, let `A` and `B` be the group means and `n` and `m` their counts. Store the full mean `(n A + m B) / (n + m)` and a noise estimate `(A − B) sqrt(n m) / (n + m)`. With independent, equal-variance packet noise, both estimates have the same noise variance. Correlated interference can violate that assumption.

### Clocked occupancy comparison

The first admission starts a fixed five-second grid. Each group contains ten half-second bins. Each bin needs at least ten admitted packets and a subsequent sample to close it. The detector compares evidence on several time scales.

**Band and width on C5.** The 2.4 GHz and 5 GHz rules below also apply to projected HT40 on the respective band. The physical profile remains HT40. [Replay agreement and resource measurements](FEATURES.md#paired-ht40-hardware-cost) do not establish equal sensitivity across widths. LLTF keeps its own breathing path.

**Native C5 scheduling.** Each new packet enters the next bin while the previous bin finishes. The detector saves the completed group's motion vote and scans the same frequency bins in the same order across several loop cycles. Motion evaluations take priority. The waveform, rates, decision, and sequence become visible together. A reset discards unfinished work.

The [shared budget](../src/cpp/runtime/sensing_loop_budget.h) targets 10 ms of active work. It admits a spectral step if the elapsed cycle time plus the step estimate fits within 5.95 ms. While the closed bin is under 320 ms old, a second or subsequent step must fit within 4.8 ms. Once the bin is over 362 ms old, the limit rises to 6.85 ms. Motion evaluation reserves the cycle.

The loop can leave packets in arrival order for an early retry, postpone a replaceable movement sample by one cycle, or postpone a queued Direct diagnostics read by up to three cycles. If motion or presence work ran, or the cycle has used at least 4.2 ms, a due status callback can wait one cycle. The loop requests a 1 ms delay before retrying deferred work. At the next half-second boundary the detector finishes any outstanding presence calculation. It cancels an unfinished two-frequency scan and clears its track history. If a breathing recovery check misses the same deadline, the rejected primary stays unavailable. The fallback, preemption, and Wi-Fi setup can exceed the target.

- **Motion.** A positive motion evaluation establishes presence at the next group boundary, even during warm-up. If motion readiness drops, the runtime holds the last debounced state. A held idle state alone cannot establish absence.
- **Small changes.** Compare five seconds of amplitude and phase variation against their respective noise estimates. Both energy ratios must exceed 4. The standard rule requires three consecutive qualifying groups.
- **Periodicity.** After 30 seconds, test the amplitude shares and adaptive contrasts below. Compare in-band amplitude and phase energy with noise and check agreement between the two 15-second halves. After 35 seconds, also fit sinusoidal components to the cosine modes and corrected phase, extending the fit to 55 seconds once available. Look for separated, nonharmonic amplitude peaks or a frequency supported by both amplitude and phase. A periodic vote requires current evidence and either strong in-band energy or evidence in at least four of the last six groups. Three consecutive periodic votes establish presence. A single periodic vote can renew it.
- **Band.** At 2.4 GHz, cold entry without motion also requires a qualifying spectral line or agreement between the two halves of the 30-second window. This extra check applies to both small changes and periodicity.
- **Retention.** After the last qualifying observation, two further groups can stay positive without support. Recent weak changes or similarity to a learned occupied profile can extend that period through the eleventh group. Without renewal, the hold expires at 60 seconds. Motion clears the learned profile.
- **Absence.** Reporting OFF requires a ready motion evaluation in the group and a usable noise estimate from 60 consecutive valid bins. Without enough evidence for ON or OFF, the result is unknown. A score threshold alone cannot determine presence.

**C5 HT20 Balance at 2.4 GHz.** When a small-change or periodic vote would confirm cold entry without motion, check the last 30 seconds. If phase energy is at least four times its noise estimate, reuse the 8–36 cycles/min grid at 0.5 cycles/min spacing. Sum the power from the three amplitude projections at each frequency. If the strongest peak accounts for less than 25% of detrended amplitude energy, cap both prior vote counters at one before counting the current vote. This delays confirmation when amplitude changes are spread across frequencies.

For the next twelve complete five-second groups after a complete ON decision, the usual votes can reestablish presence without either the 2.4 GHz entry check or the peak check. This allowance does not keep the output ON. A missing bin clears it, even when motion confirms that group. LLTF uses the standard entry rule throughout.

**C5 VHT20 entry at 5 GHz.** During the first 55 seconds on a valid link, two consecutive groups with both ratios above 8 can establish presence in ten seconds. Three qualifying groups out of the last four also suffice when the current group qualifies. A strong periodic vote can establish presence with a supporting spectral line or five consecutive half-second checks showing agreement between the two halves. These extra checks run only while waiting for entry during startup. Weak periodic evidence alone needs six consecutive votes before the first confirmation.

After six consecutive defined, quiet decisions with neither small changes nor weak periodic evidence, the next CSI entry also needs temporal confirmation. A positive motion vote remains sufficient on its own. A missing bin clears CSI history and invalidates the group. The core keeps only the quiet-room guard for up to ten consecutive incomplete groups without motion. It preserves the five-second grid across missing bins. Native restarts the detector after a second without input, on a sensing path change, or when raw collection suspends sensing. At low rates the detector may never collect enough evidence for OFF.

The [Python replay](../tools/README.md#clocked-c5-replay) uses High Accuracy at 100 target packets/s and preserves the grid across gaps. Live results can change with the motion profile, hit thresholds, or sampling settings. The [HT20 comparison](FEATURES.md#ht20-balance-on-c5) includes a walk outside an empty room.

### Amplitude evidence and display

**Primary shares.** Remove a linear trend from each signal and noise series over 60 consecutive bins. Divide the summed residual energy of the two outer shares by that of their noise estimates. Apply a Hann window to both detrended signals and combine their spectral power. A ratio above 2 with more than two thirds of non-DC power in the 8–36 cycles/min band supplies evidence for the periodicity test. The band spans bins 4–18, with half weight on Nyquist in the total. A ratio over 8 can also supply evidence when in-band energy is strong.

**Adaptive projection.** Changes can cancel within the primary shares. Divide the 12 amplitudes into four consecutive groups of three with shares `a, b, c, d`. Three Walsh contrasts compare halves, outer versus inner quarters, and alternating quarters. They are `(a + b − c − d) / 2`, `(a − b − c + d) / 2`, and `(a − b + c − d) / 2`.

1. Form the 3 × 3 matrices `S = XᵀX` and `N = YᵀY` from the detrended contrast means `X` and their detrended noise estimates `Y`. For fitting only, use `R = N + I trace(N) / 4` to stabilize the noise estimate.
2. Start with the single contrast that maximizes `Sᵢᵢ / Rᵢᵢ`. Apply two power iterations of `R⁻¹ S`, scaling the weight vector `w` to unit maximum absolute value after each step.
3. Score the projection `Xw` against its unregularized noise `Yw` using the same energy ratio. Require a valid score above 2 and more than two thirds of non-DC power in band, even above 8. The strongest in-band bin must hold at least 22% of total non-DC power and at least 35% together with its two neighbors.

**Score.** Use the primary ratio when it exceeds 8 or when it exceeds 2 with sufficient in-band power. Otherwise prefer the accepted adaptive projection, falling back to the primary ratio. The selected noise energy must exceed `1e-15` and the ratio must be finite. Motion can establish presence before any score is available. The [projection experiments](FEATURES.md#stationary-presence-without-an-empty-room-reference) document the risk of fitting on the same window used for scoring.

**Waveform.** During presence, use the more energetic of the two detrended shares or the selected adaptive projection. Hold the projection weights until the next decision. Every half second, filter the selected signal's complete 60-bin history with a causal Butterworth band-pass from 8 to 36 cycles/min at 2 Hz. Two second-order sections start from zero on each window. Divide the latest original and filtered samples by three times the original residual RMS and clip them to ±1. The filter can shift phase. Both traces may include movement and interference.

When the source or its weights change between consecutive valid samples, compare the old and new detrended signals on the same window. A negative dot product over the last ten bins reverses the current display polarity for both traces. This adds no delay. The sign cannot distinguish inhalation from exhalation.

**Spatial candidate rates.** During presence, search the selected spectrum for local maxima from 8 to 36 cycles/min in steps of two when the primary or adaptive check qualifies. The first peak must meet the 22% and 35% criteria above. A second peak needs 14% and 25%, respectively, and a separation of at least six cycles/min. Reject likely harmonic pairs at multiples of two through four within one bin. Even a qualifying spectrum can lack a reportable rate. The display filter has no effect on occupancy or spatial peak selection. Peak count cannot establish occupant count.

**Shared spectrum on C5 HT20 and VHT20.** Every five seconds, the C5 also examines the three amplitude projections on the existing 30-second grid from 8 to 36 cycles/min in steps of 0.5. Use the strongest frequency when the amplitude energy ratio exceeds 8 and that frequency accounts for at least 25% of detrended energy. Otherwise, refine the primary spatial peak with a parabola through the square roots of three adjacent powers. A current estimate must agree within two cycles/min with at least one of the previous two estimates. Use the median of the matching values as a confirmed estimate. This calculation cannot trigger occupancy. A missing bin, loss of occupancy, an unusable noise estimate, or a link reset clears rate history.

- **VHT20 at 5 GHz.** Use the confirmed estimate as the primary rate. The first possible rate arrives at 35 seconds.
- **HT20 at 2.4 GHz.** Start with the original spatial peaks at 2 cycles/min spacing. A spatial estimate can appear after 30 seconds. When there is no spatial peak, use the confirmed estimate if available. If the primary differs by more than 2 cycles/min from the previous displayed rate, prefer a current secondary peak within that tolerance and exchange the order of the pair. With only one spatial peak, prefer a confirmed estimate within tolerance when the spatial peak falls outside it. A previous rate alone never supplies a reading. The detector allows a jump when the current spectrum offers no closer supported choice. See the [HT20 replay](FEATURES.md#ht20-balance-on-c5).

**Two-frequency tracking on C5 HT20 and VHT20.** The runtime keeps a minute of filtered samples at 2 Hz for the lower band, upper band, and adaptive contrast. After twelve consecutive occupied five-second decisions with valid, quiet motion history, search each complete projection for peaks from 8 through 35.9 cycles/min in steps of 0.1. Reject flat projections before normalization. Fit both sinusoids together and check each component's unique power over the full minute and each 30-second half. Reject near harmonics and separations below four cycles/min.

Each frequency needs four consecutive observations. A projection must confirm the pair over three joint updates before the tracker shares its two rates. Subsequent updates can use different projections for the two peaks if each has fresh support within 1.5 cycles/min of its stored rate. A missed update allows up to 15 seconds for reacquisition. Motion, missing history across all projections, or conflicting evidence clears the shared search.

Only a current pair replaces the primary estimate. The tracker keeps the lower and higher frequencies in order internally. For display, the rate closest to the previous five-second decision's primary estimate before motion filtering comes first. If that estimate was missing or both rates are equally close, the lower rate comes first. Ordering never supplies a missing value or identifies an individual. LLTF keeps its spatial estimates.

**Missing VHT20 secondary on C5.** With shared tracking enabled, keep the original primary, occupancy, and motion decisions. If a quiet, occupied minute has a primary but lacks an original pair, use two additional checks on the same admitted samples.

- Reuse the joint fits from the three filtered projections. A pair confirmed by the original tracker can guide a fresh fit for up to 120 seconds. Without that support, require agreement on at least two projections with one strong fit on three consecutive updates. A recovery supported only by these fits must also match the preceding proposal within 1.5 cycles/min for both ordered rates.
- Use the first three nonconstant discrete cosine transform (DCT) coefficients of the 56 normalized amplitudes. Estimate the dominant direction of the primary and remove it before searching for another peak. Search at 0.5 cycles/min spacing. Check at most two candidates for independent energy, strength, and consistency over 60 seconds and both 30-second halves. A new pair needs three confirmations. A recent spatial pair permits a fresh match within 15 seconds. A confirmed spatial estimate takes precedence over a projection-only estimate. A conflict clears their joint proposal for the next update.

Keep an original pair unchanged. Reject additions that move either ordered rate more than 1.5 cycles/min from the preceding displayed pair. If all three filtered projections become unavailable during a quiet update, retain that last display for the DCT continuity check. An update without a displayed pair clears this comparison. At the first missing update after an original pair, also reject an addition if at least two views show a competing octave at 6 dB or more. A gap stays empty when evidence is insufficient. Neither path feeds a recovery into the original tracker or the motion filter. This refinement excludes projected HT40.

**Primary rate during motion.** Shared tracking passes a quiet estimate through immediately. During motion or when motion readiness is unknown, it allows up to six consecutive five-second updates. Each new estimate must stay within 1.5 cycles/min of both the last quiet primary and the last estimate accepted in that sequence. A miss ends the sequence until quiet returns.

During confirmed motion, the C5 can recover a rejected estimate using 30 seconds of CSI. It checks for abrupt changes and tests whether amplitude and phase follow the proposed rhythm. It then looks for a strong sinusoidal fit, continuity with the previous secondary, or a repeating pattern in both signals. Recovery uses recent estimates before filtering and never extends the six-update sequence. It cannot fill a gap, restore a pair, or change the waveform or presence verdict.

The detector retains 60 samples of 12 amplitude shares (2,880 bytes), reuses the phase history, and splits recovery across steps in the spectral workspace. Timing on the C5 remains unmeasured for this path. See the [recovery criteria and replay results](FEATURES.md#shared-frequency-memory-on-c5).

## Calibration summary

| Detection profile | Threshold | Startup behavior |
|----------|-----------|------------------|
| `lightweight` | automatic, session-adjustable | 10 s of valid evidence, extended in 5 s steps past a burst; applies bounded session `q95` logit adaptation |
| `high_accuracy` | trained default, session-adjustable | no threshold calibration; starts once CSI is active and its feature window has filled |

Lightweight calibration uses 10 seconds of valid input after the detector becomes ready, extended in 5-second steps up to 30 seconds when the window holds a burst:

- Stay quiet right after boot. A short movement extends calibration and drops out of the threshold. Strong movement restarts calibration.
- A restart requires enough budget for a full calibration window. Evaluations during detector refill also consume budget. An exact fit allows one more restart. If motion leaves too little budget, calibration stops and the detector keeps its current threshold.
- The seconds count valid slots, not wall-clock time. Missing or bursty input makes calibration take longer, and a window-long gap restarts it.

Both profiles use the same fixed subcarrier set and temporal-admission contract. Their feature extraction, working state, readiness gates, motion metric, and threshold-calibration behavior differ.

## References

Published research and how it applies to ESPectre are in the [literature review](LITERATURE.md).
