# Detector feature analysis

This document describes the features ESPectre uses or has seriously tested: what each one measures, how it behaves under gain changes, what it costs, how much it helped, and where it fails. Failed attempts stay here so new experiments can start from them.

Related documents: design decisions are in the [ADRs](adr/README.md), current detector behavior in the [algorithms reference](ALGORITHMS.md), current metrics in the [performance report](performance/README.md), data collection in the [data collection guide](ML_DATA_COLLECTION.md), and experiment commands in the [ML training guide](ML_TRAINING.md) and the [tools guide](../tools/README.md).

<a id="how-to-read-this-ledger"></a>

## How to read this analysis

Production sections describe the current inputs. Other entries compare a formulation with a stated baseline; their numbers hold for that corpus and recipe, not for the current model. Training recipes are in the [ML training guide](ML_TRAINING.md) and current results in the [performance report](performance/README.md).

Terms:

- **Candidate:** a feature formulation being evaluated but not approved for runtime export.
- **Lineage:** recordings related closely enough that they must stay in the same validation group.
- **Grouped OOF:** out-of-fold evaluation in which related lineages do not cross between fitting and evaluation folds.
- **Replay:** running recorded CSI through production-aligned timing and feature logic.
- **Worst-group metric:** the weakest retained result across sessions, lineages, chips, or another declared grouping; it prevents a strong average from hiding one deployment failure.

## Evidence contract

Metrics are comparable only when corpus, split, seed, and gate are the same. A higher F1 from an older campaign does not mean that feature set would beat today's baseline; the linked ADR gives the campaign context.

Status values mean:

- **Production**: exported in the current model or detector and implemented in both Python and C++.
- **Research**: implemented host-side and worth a targeted follow-up, but not approved for export.
- **Rejected**: measured and not worth continuing in its tested formulation.
- **Historical**: previously shipped or used in a serious baseline, but superseded.
- **Planned**: physically motivated, but not yet implemented.
- **Deferred**: physically plausible, but blocked by an unavailable input, radio capability, or validation corpus.

An em dash (—) means no reliable number was kept; it does not mean zero. Where only qualitative evidence survives, it is recorded as such.

Every new candidate must:

1. be invariant to the unrecorded per-packet CSI scale factor;
2. add information beyond the production set, starting with pairwise correlation and multivariate linear redundancy;
3. improve at least one material lineage-grouped metric;
4. avoid material per-recording, weak-link, and quiet-replay regressions; and
5. remain host-side until a promotion decision justifies Python/C++ parity.

Candidates live in `tools/lib/candidate_features.py`. Use `--no-export` for CV-only work, `--evaluate-selection` while comparing candidates, and `--evaluate-gates` once, after choosing the finalist and seed. Seed searches run their gates in memory and do not change runtime files. **Rejected** means the tested formulation will not be promoted; its host-side extractor stays available for further research.

## Current production ML set

High Accuracy uses eight features and no phase. Only `turb_iqr_over_mean_aggr` averages each tone with its neighbors (`W=5`); the other seven use the normal amplitudes. Lightweight uses the same aggregated feature through its own ring.

`tools/lib/ml_weights.py` and `src/cpp/core/ml_weights.h` define the feature order and normalization. The current model is `8 -> 24 -> 12 -> 1`, seed `1199541507`, trained `2026-10-05 22:50:44`, with `log1p_standard`: selected non-negative inputs become `log1p(x / s)` before z-scoring, and the scales ship in the weight files. Its training data and settings were not recorded and cannot be recovered from today's catalog. New exports record them; see [exported artifacts](ML_TRAINING.md#exported-artifacts).

The table below comes from earlier controlled analyses. Importance and correlation hold for that model and corpus; they were not recomputed for the current export. The trajectory rationale is in [the feature-promotion ADR](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md).

| Feature | Physical quantity and definition | Invariance | Retained feature evidence | Status |
| --- | --- | --- | --- | --- |
| `turb_iqr_over_mean_aggr` | Robust relative spread `(Q75(x) - Q25(x)) / abs(mean(x))`, where `x` is turbulence from a dedicated `W=5` adjacent-magnitude average | Ratio | Occupancy-70% train label correlation `+0.8113`; grouped OOF mean absolute SHAP `0.150846` (`30.1%`) in the retained 8F analysis. It remains the largest single contributor after Kendall joined the set | Production |
| `turb_autocorr` | Lag-1 autocorrelation `C(1) / C(0)` of the normal turbulence series | Correlation | Occupancy-70% train label correlation `+0.8710`; SHAP `0.101748` (`20.3%`). It is still the strongest label correlation and stays tightly coupled with ZCR (`\|r\|=0.926`) | Production |
| `turb_zcr` | Crossing rate of the turbulence series around its window median | Crossing rate | Occupancy-70% train label correlation `-0.8403`; SHAP `0.043283` (`8.6%`). Linear reconstruction from the other seven inputs reaches `R2=0.8691` | Production |
| `l1_delta_lag_ratio` | Mean lag-10 normalized-profile displacement divided by mean adjacent displacement | Ratio | Occupancy-70% train label correlation `+0.7927`; SHAP `0.088121` (`17.6%`). Reconstruction `R2=0.7942`, closest to autocorrelation | Production |
| `chan_shape_spread_subband` | Participation ratio of adjacent physical-time motion energy across the eight gain-normalized Hellinger subbands retained by the trajectory tracker | Ratio | Occupancy-70% train label correlation `+0.0858`; grouped OOF mean absolute SHAP `0.004735` (`0.9%`); reconstruction `R2=0.0264`. Removing it previously failed blocked OOF F1 and worst-chip recall despite its low marginal importance | Production |
| `chan_shape_coherent_innovation_energy` | Median positive low-order DCT energy of the constant-velocity residual of an `80 ms`-binned, eight-subband Hellinger energy profile, after subtracting high-order energy | Normalized profile geometry | Occupancy-70% train label correlation `+0.5372`; SHAP `0.063872` (`12.7%`). It remains tightly coupled with excess path (`\|r\|=0.824`, reconstruction `R2=0.7373`) | Production |
| `chan_shape_excess_path` | Median positive two-step path excess over its chord on the same physical-time profile, after subtracting high-order DCT path excess | Normalized profile geometry | Occupancy-70% train label correlation `+0.6220`; SHAP `0.024107` (`4.8%`). Its lower global importance is interpreted with its correlation to coherent innovation and its environment-tail role, not as isolated removal evidence | Production |
| `chan_shape_subband_kendall_lag_excess` | Median positive excess of the `240 ms` guarded Kendall distance over the mean of its three constituent `80 ms` distances on the same eight-subband trajectory. Each bin stores two 28-bit pairwise-order masks; pairs within `2%` of the profile maximum are ties, and a comparison needs at least eight common pairs | Normalized ordinal geometry | Occupancy-70% train label correlation `+0.4198`; grouped OOF SHAP `0.024703` (`4.9%`); maximum production-feature correlation `0.4959` with aggregated IQR; linear reconstruction from the other seven inputs `R2=0.3040` (`r=+0.2745` versus excess path). The feature was exactly zero on `83.3%` of clean training windows; IDLE q95 remained `0`, while MOTION q95 reached `0.1225`. Adding it to Subband-7 passed `8/10` augmented seeds at the prior 80% occupancy floor. The occupancy-70% `base` re-export at seed `656446646` reached blocked OOF F1 `99.1%`, worst-session recall / FP `92.4%` / `0.6%`, paired `14/14` with worst recall `96.26%` and maximum FP `0.56%`, quiet maximum FP `0.13%`, occupancy-70% paired worst recall `94.87%` and maximum FP `0.71%`, occupancy quiet `0.19%`, and zero alarms. Device cost is `104` bytes of masks plus `24` extra MLP weights. See [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md) | Production |

The three turbulence signals and L1 lag ratio remain substantially redundant. Among the four physical-time trajectory inputs, subband spread is still nearly orthogonal (`R2=0.0264`) with the lowest SHAP, excess path stays collinear with coherent innovation (`r=0.824`), and Kendall lag-excess is the complementary ordinal axis (`R2=0.3040` from the other seven, SHAP `4.9%`, almost tied with excess path). Spread's retained tail value still cannot be inferred from global SHAP alone.

The host, MicroPython, and C++ trajectory trackers store the orthonormal DCT coefficients of each finalized median profile and transform only the current, still-changing bin during extraction. DCT linearity preserves the constant-velocity innovation residual, and Parseval's identity preserves the full-profile L2 path lengths used by `chan_shape_excess_path`. Because subband participation is basis-dependent, its implementation applies the inverse DCT only to each adjacent mode difference before accumulating eight per-subband energies. Direct equivalence and C++/Python replay-parity checks cover this shared arithmetic contract. The operational motivation for retaining sample age under irregular cadence is catalogued in [Resource-Efficient WiFi CSI Sensing Through Sample Age](LITERATURE.md#resource-efficient-wifi-csi-sensing-through-sample-age); it does not validate the trajectory formulas themselves.

## Current production Lightweight set

Lightweight Detection (`lightweight`, implemented by `LightweightDetector`; historically Classic) uses weighted logistic fusion of `turb_autocorr` and `turb_iqr_over_mean_aggr`. The second stream applies the same `W=5` adjacent-magnitude aggregation used by ML, then measures robust relative spread over the turbulence window. The grouped, de-overlapped fit on 22 `train` pairs selected a `1%` OOF FP target with F1 `99.320%`, recall `99.587%`, FP `0.947%`, and worst-session recall `95.690%`; the sequentially validated centered logit is `1.8`. Sequential `selection + holdout` metrics are in the [performance report](performance/README.md). See [2026-07-08-define-the-lightweight-detector.md](adr/2026-07-08-define-the-lightweight-detector.md).

The runtimes compute only the features the current models use. Lightweight keeps just its two turbulence rings, without the L1 or trajectory trackers. ML computes all four trajectory inputs from one DCT-based tracker; the old full-band shape-spread history (about `22.1 KiB`) is gone. Research candidates stay host-only, and retired code is removed once its definition and evidence are recorded here.

## Feature decisions and research backlog

This inventory groups formulations, related runtime settings, and ablations by physical family. **Research**, **Planned**, and **Deferred** entries are open; **Production** entries ship; **Rejected** and **Historical** entries are closed. Each row links to its full entry.

| Feature, formulation, or campaign | Status | Decision |
| --- | --- | --- |
| [`chan_coh_lag_ratio`](#chan_coh_lag_ratio) | Research | Reopen only with new independent data that resolves the quiet tail without post-hoc exclusions. |
| [`phase_resid_lag_ratio`](#phase_resid_lag_ratio) | Research | Needs a targeted phase hypothesis and better C5 stationary coverage. |
| [`phase_closure_var_std`](#phase_closure_var_std) | Research | Reopen only if phase curvature has a task-specific role beyond generic motion. |
| [Offset-free phase-shape lag ratios](#offset-free-phase-shape-lag-ratios) | Rejected | Packet-to-packet phase lag ratios were at chance on the worst pairs. |
| [Relative phase steps for motion](#relative-phase-steps-for-motion) | Rejected | Adding phase gave no consistent gain across seeds. Replacing ZCR reduced quiet alarms but lost motion sensitivity on C5. |
| [Relative phase coherence for motion](#relative-phase-coherence-for-motion) | Research | Spatial coherence improved CV and C5 sensitivity on every seed, but added C6 alarms and reduced recall on two 70% replays. |
| [Combining spatial coherence and split consistency](#combining-spatial-coherence-and-split-consistency) | Research | Two separate inputs improved worst-session recall in CV. Both combinations lost C6 and S3 recall at 70% occupancy. |
| [Replacing ZCR with both phase inputs](#replacing-zcr-with-both-phase-inputs) | Rejected | Both orders improved the weakest CV recall but increased median quiet alarms at recorded cadence. Five of six fits regressed on S3 at 70% occupancy. |
| [`chan_shape_coherent_innovation_contrast`](#chan_shape_coherent_innovation_contrast) | Rejected | Rejected: no cross-domain gain despite strong within-session ranking. |
| [`chan_shape_coherent_displacement_ratio`](#chan_shape_coherent_displacement_ratio) | Rejected | Nearly absent during the new C5 misses, while active on the S3 quiet disturbance. |
| [`chan_shape_intraband_innovation_energy`](#chan_shape_intraband_innovation_energy) | Rejected | Small C5 recovery does not offset the grouped FP regression and added occupancy quiet alarms. |
| [Temporal resolution of the trajectory tracker](#trajectory-bin-80-ms-production-setting) | Production | Keep `80 ms`; the only quiet-safe challenger has worse paired tails and costs more memory. |
| [Complementarity of turbulence autocorrelation and aggregated IQR](#lightweight-production-turbulence-pair) | Production | Promoted `turb_autocorr + turb_iqr_over_mean_aggr` for a better quiet tail at small cost. |
| [Augmentation at the minimum valid occupancy](#occupancy-70-base-rate-scale-floor) | Production | In production; the training guide has the active recipe. |
| [Occupancy as a validation boundary](#occupancy-70-promotion-gate) | Production | Occupancy-70% thinned replays now block promotion. |
| [Automatic CSI packet spacing](#automatic-csi-packet-spacing) | Deferred | Keep manual selection. Switching recovered coverage under congestion but increased Lightweight alarms and made HT20 presence sensitive to startup history. |
| [Lightweight window and ON confirmations](#lightweight-window-and-on-confirmations) | Research | Retain the current window. More confirmations reduce empty alarms at a cost in response time. |
| [Lightweight feature selection under sparse sampling](#occupancy-70-lightweight-pair-rescreen) | Production | Retain `turb_autocorr + turb_iqr_over_mean_aggr`. |
| [Relative phase in Lightweight](#relative-phase-in-lightweight) | Rejected | Normalized phase helped one weak C5 link at 70% occupancy, but replacing aggregated IQR increased empty-room alarms and reduced overall recall. |
| [Excess path with the production Lightweight pair](#current-pair-classic-excess-path-triplet) | Rejected | Too permissive on an unseen stationary session. |
| [Ordinal turnover with the production Lightweight pair](#current-pair-classic-rank-gap-triplet) | Research | Kept as evidence: guarded ordinal channel-shape turnover was the best third axis found. |
| [Cross-subcarrier ratios with the production Lightweight pair](#current-pair-classic-cross-subcarrier-ratio-triplet) | Rejected | Less robust than rank turnover and fails the primary clean screen. |
| [Ordinal rank turnover in the MLP](#ml-eight-subband-rank-gap-addition-and-substitution) | Rejected | The finalist does not generalize consistently across external corpora. |
| [Guarded Kendall lag-excess in the MLP](#ml-guarded-kendall-lag-excess-addition-and-substitution) | Historical | Substitution rejected; the eight-input addition was later promoted. |
| [Lag ratio with historical Lightweight pairs](#classic-lag-ratio-triplet) | Research | Requires new sealed recordings and an exact shared packet-level comparison path. |
| [Excess path with historical Lightweight pairs](#classic-excess-path-triplet) | Research | Strongest three-feature research candidate; needs new independent evidence. |
| [Historical offset coherence curve](#classic-offset-412-coherence-curve) | Historical | Retired when aggregated turbulence IQR was promoted; kept host-only for reproduction. |
| [Memory and accuracy trade-offs of channel-shape spread](#economic-chan_shape_spread-approximations) | Research | DS2 and slow EMA stay as host-only fallbacks; subband moved on to the ten-seed comparison. |
| [Robustness of compact channel-shape spread](#economic-shape-spread-ten-seed-follow-up) | Production | Subband reduces memory; seed sensitivity and unseen-bedroom FP remain limitations. |
| [Contribution and redundancy of subband inputs](#subband-importance-and-compactness-follow-up) | Research | Retain all seven subband-model inputs. |
| [Feature ablations and model capacity](#expanded-corpus-capacity-and-feature-removals) | Rejected | Retain the eight inputs and `24-12` topology; larger networks and three targeted removals do not resolve the C5 and quiet failures, and smaller networks raise worst-session FP. |
| [Expanded-corpus Hampel and event persistence](#expanded-corpus-hampel-and-event-persistence) | Research | Retain Hampel; `4 / 4` improves C5 state continuity but leaves alarms, and stronger confirmation exceeds the responsiveness limit. |
| [Corpus dependence](#expanded-corpus-c5-role-swap) | Limitation | Split changes measure coverage changes, not feature improvements. |
| [Joint removal of spread and excess path](#six-feature-subband-ten-seed-follow-up) | Rejected | Seed selection does not remove quiet alarms or transfer regression. |
| [Effect of input compression on feature distributions](#high-accuracy-fit-recipe) | Production | Promoted `log1p` input compression with per-epoch reshuffling; rejected lineage early stopping, seed ensembles, and input clamps. |
| [`gesture_random_kernel_ppv`](#gesture_random_kernel_ppv) | Planned | Keep host-only under `tools/` with `--no-export` after the high-rate path is stable. |
| [Trusted profile-scale correction](#trusted-profile-scale-correction) | Deferred | Revisit only if a supported SDK and protocol expose the measured value consistently across chips. |
| [ESP32-S3 power steps and HT20 link variation](#esp32-s3-power-steps-and-ht20-link-variation) | Research | Fourfold power steps occur at a steady HT smoothing flag. Measure profile variation and detector sensitivity separately on each link. |
| [HT40 pair precision](#ht40-pair-precision) | Experimental | Preserve half-unit complex means. Check cancellation, clipping, phase, and realignment separately. |
| [HT smoothing transitions](#ht40-smoothing-transitions) | Experimental | Preserve HT evidence across chips. Limit correction to optional HT40 pending brief-gesture validation. |
| [STBC estimate combining on C6](#stbc-estimate-combining-on-c6) | Deferred | Keep the first estimate for sensing. Preserve both in V9. Combining did not consistently improve motion detection. |
| [VHT feedback and CSI gaps on C5](#vht-feedback-and-csi-gaps-on-c5) | Research | VHT MU accounts for the rate drop on the tested link. HE feedback timings fell within the time-shift controls. |
| [VHT20 peer transmission from an HE-associated C5](#vht20-peer-transmission-from-an-he-associated-c5) | Research | Both protocol masks and the startup band selection affected transmit rate setup. |
| [HE feedback at 2.4 GHz on C5](#he-feedback-at-24-ghz-on-c5) | Research | The C5 accepted 100 HT20 peer packets/s in both feedback states. No local reports were observable. |
| [HE feedback and periodic gaps on C6](#he-feedback-and-periodic-gaps-on-c6) | Research | Most gaps aligned with a 102.4 ms period. The C6 feedback counters stayed flat. |
| [Narrowband micro-motion energy](#narrowband-micro-motion-energy) | Deferred | The paired probe cannot separate presence from session drift; R0 needs empty, presence, empty sessions. |
| [Relative phase for stationary presence](#relative-phase-for-stationary-presence) | Research | C5 phase is stable after slope correction. Adaptive fusion ranks empty above presence on the worst paired recording. |
| [Motion features for stationary presence](#motion-features-for-stationary-presence) | Research | Slow variation in phase–amplitude correlation warrants a controlled repeat. Spatial coherence changed direction across devices. |
| [Empty-room calibration for stationary presence](#empty-room-calibration-for-stationary-presence) | Research | Profile distance complements micro-motion energy, but a second empty session can trigger continuous false presence. |
| [Updating the empty reference and detecting exit](#updating-the-empty-reference-and-detecting-exit) | Research | Keep a fixed reference for now. Rechecking presence after motion reduced post-exit errors on average but hurt the worst three-link configuration. |
| [Profile distance and spiking models on the first C5 night](#profile-distance-and-spiking-models-on-the-first-c5-night) | Research | The calibrated distance alone matched the best neural models. Without an empty reference, a resonator detected every quiet window but triggered on two empty windows. |
| [Stationary presence without an empty-room reference](#stationary-presence-without-an-empty-room-reference) | Research | Retain two amplitude shares and an adaptive combination of three contrasts as evidence for Clocked. |
| [Weak motion and breathing-like periodicity](#weak-motion-and-breathing-like-periodicity) | Research | A spectral peak or a repeating waveform rejects the guided walk, but requiring periodicity for all occupancy misses too many occupied windows. |
| [Frozen C5 occupancy candidate](#frozen-c5-occupancy-candidate) | Research | The Python replay retains 7,189 occupied night updates and reduces empty positives from 41 to 18. The next evaluation requires a new session. |
| [Clocked occupancy comparison](#clocked-occupancy-comparison) | Research | The Native C5 trial uses B/BOTH with Clocked. Movement outside an empty room triggered a 115 s presence episode. Room specificity and exit timing remain open. |
| [Delay/Doppler or CIR dynamics](#delaydoppler-or-cir-dynamics) | Deferred | Revisit only when the sensing contract can support and validate the map. |

### `chan_coh_lag_ratio`

**Status:** Research

**Formulation:** Delay-compensated complex coherence dynamics

**Evidence:** Nearly the inverse of historical `chan_coh_gap` (`r=-0.9988`); below baseline on the full corpus and fragile on noisy idle replays

**Decision:** Reopen only with new independent data that resolves the quiet tail without post-hoc exclusions

### `phase_resid_lag_ratio`

**Status:** Research

**Formulation:** CFO/STO-sanitized phase-shape dynamics

**Evidence:** Maximum production correlation `0.434`, linear `R2=0.207`; OOF F1 `97.4%`, worst C5 FP `18.5%`. The TSFR phase-processing context in [Channel Phase Processing in Wireless Networks for Human Activity Recognition](LITERATURE.md#channel-phase-processing-in-wireless-networks-for-human-activity-recognition) and the hardware-error model in [Optimal Preprocessing of WiFi CSI for Sensing Applications](LITERATURE.md#optimal-preprocessing-of-wifi-csi-for-sensing-applications) motivate a more complete pipeline, but the tested candidate does not reproduce either one

**Decision:** Needs a targeted phase hypothesis and better C5 stationary coverage

### `phase_closure_var_std`

**Status:** Research

**Formulation:** Temporal standard deviation of circular variance of `angle(H[k-1] H[k+1] conj(H[k])^2)` over guarded adjacent triplets

**Evidence:** Maximum production correlation `0.1367`, linear `R2=0.0906`; OOF F1 `97.3%`, worst-lineage recall `92.1%`, and FP `11.8%`. Complementary sanitized-phase evidence in [Device-Free Wireless Sensing for Gesture Recognition Based on Complementary CSI Amplitude and Phase](LITERATURE.md#device-free-wireless-sensing-for-gesture-recognition-based-on-complementary-csi-amplitude-and-phase) and hardware-preprocessing limits in [Optimal Preprocessing of WiFi CSI for Sensing Applications](LITERATURE.md#optimal-preprocessing-of-wifi-csi-for-sensing-applications) motivate the axis without validating this closure statistic

**Decision:** Reopen only if phase curvature has a task-specific role beyond generic motion

### Offset-free phase-shape lag ratios

**Status:** Rejected

**Formulation:** `PhaseShapeTracker` compares each packet with the one `L1_DELTA_LAG` slots earlier and with the previous slot, and reports the ratio of the two mean displacements, so white noise gives about `1` at any link SNR. Four views: `phase_curv_lag_ratio` uses the curvature `H[k-1] H[k+1] conj(H[k])^2`, which cancels gain, common phase, and the linear ramp; `phase_slope_lag_ratio` uses the slope `H[k+1] conj(H[k])` after removing its circular mean; `cplx_slope_lag_ratio` keeps the de-rotated slope products at unit L1 mass, so amplitude and phase count together; and `amp_slope_lag_ratio` keeps only their magnitudes, as the phase-free ablation. Phase displacements weight each tone by the inverse phase-noise variance its amplitudes imply. All views are scale-invariant. Host-only, under `tools/lib/host_feature_trackers.py`

**Evidence:** Single-feature probe of 2026-10-24, scored per pair. The two pure phase views had a worst-pair AUC of about `0.48-0.50` on every chip. In motion their median ratio was about `1.01-1.03`, below the empty-room q95 of about `1.05`: within one 10 ms step the phase already decorrelates or is dominated by noise, so the lag ratio saturates near `1`. The complex view's strength came from amplitude: the amplitude-only ablation scored AUC `0.997` against `0.994` for the complex view, and `0.990` against `0.956` at 70% occupancy. `amp_slope_lag_ratio` beat `l1_delta` as a single feature but correlated with it at `r=0.98`. The corpus split, seed, and multi-feature fit were not recorded

**Decision:** Rejected for motion: the phase views are at chance, and the amplitude view duplicates `l1_delta`. Phase may still matter for stationary presence, where it needs paired empty and presence sessions rather than another lag ratio

### Relative phase steps for motion

The host-only [phase step tracker](../tools/lib/host_feature_trackers.py) estimates the phase ramp from the sum of adjacent conjugate products across the 56 live HT20 tones, skipping DC. It removes the ramp, normalizes each usable tone to unit magnitude, and averages all 1,540 pairwise conjugate products in 100 ms bins. A positive packet gain cancels before averaging. A common rotation cancels within each pair. The sole amplitude guard rejects zero tones and those below 10% of the packet RMS. Unlike the [stationary presence probe](#relative-phase-for-stationary-presence), this tracker has no absolute clipping threshold.

- `phase_step_median` measures motion as the median absolute wrapped angle in radians between adjacent completed bins over one second. Missing bins break adjacency.
- `phase_step_normalized` divides the same step by the square root of the median within-bin phasor variance. For a pair with mean phasor `m` and `n > 1` samples, the variance is `n (1 − |m|²) / (n − 1)`. Motion inside a bin can also increase this denominator. An unavailable or near-zero denominator (at most `1e-7`) yields zero. Neither feature was zero on the clean training rows.

**Invariance and separation.** On the two C5 selection pairs, multiplying each packet by an independent log-uniform gain from 0.25 to 4 (seed `20261212`) changed neither feature by more than `2e-13` in float64. Rounding and clipping to int8 after scaling reduced hobby-room AUC from 0.997 to 0.981 for the step and from 0.987 to 0.953 for the normalized step. This stress test models an extra quantization pass. The step outperformed the normalized step as a standalone score on each of the eight selection pairs. Worst-pair AUC was 0.925 vs. 0.881 at recorded cadence and 0.896 vs. 0.834 at 70% occupancy.

**Training.** The 2026-12-12 comparison used catalog SHA-256 `ce84ae576cb6cc902d518f30cd30dfcb7b3981cbfb9e814ab6875c3e033876a2`, 61 training files, 34 lineage groups, 745,333 original rows, and 611,354 train-only augmented rows. On clean training rows, the step and normalized step had label correlations of 0.450 and 0.713, respectively. Linear reconstruction from the eight existing inputs reached R² of 0.284 and 0.602. The comparison used `train_ml_model.py --augment --no-export --evaluate-selection` with `base,drift,burst-loss`, packet seeds `20260807` and `20260808`, model seeds `1199541507`, `984322884`, and `1510974389`, hidden widths `24-12`, `log1p_standard`, FP weight 1.75, and batch size 1,024. Additions occupied the ninth position. The swap put normalized phase in the third position, replacing `turb_zcr`. The standard jitter groups follow column positions.

The eight-input control was refitted on the same corpus for each seed. The original and augmented row indices, labels, weights, and shared columns matched across variants. Three-fold grouped CV scored 7,484 blocked windows. Selection covered eight static/motion pairs and seven empty recordings, both at recorded cadence and at 70% occupancy. The host and runtime replay paths agreed on all 35,693 evaluation indices and all eight shared input values. This experiment used no holdout scores and exported no weights.

**Results.** Each cell is the median across three seeds. CV recall and FP use the worst session for each metric in each run. Selection columns show recorded cadence / 70% occupancy. Misses count overlapping motion evaluations below or at the 0.5 threshold, out of 2,786 / 1,974. Alarms count filtered events across the seven empty replays.

| Inputs | CV F1 | Worst CV recall / FP | Worst selection recall | Motion misses | C5 misses | Quiet alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight-input control | 98.527% | 81.61% / 3.68% | 97.99% / 97.79% | 24 / 21 | 7 / 9 | 2 / 2 |
| Remove ZCR | 98.597% | 81.61% / 3.68% | 97.70% / 97.42% | 29 / 19 | 11 / 9 | 2 / 1 |
| Add phase step | 98.504% | 81.61% / 2.52% | 97.99% / 97.72% | 23 / 24 | 8 / 10 | 2 / 1 |
| Add normalized step | 98.551% | 81.61% / 3.07% | 97.99% / 97.42% | 25 / 21 | 8 / 10 | 2 / 1 |
| Replace ZCR with normalized step | 98.485% | 82.76% / 5.52% | 97.70% / 97.79% | 30 / 17 | 11 / 8 | 1 / 0 |

**Decision.** Keep the eight inputs. The ESP32 hobby-room training pair remained the worst CV recall case in all 15 fits. All variants passed the absolute selection gates. Adding the step regressed at least one 70% replay against the frozen model on each seed. Adding the normalized step raised median CV F1 by 0.024 percentage points but increased normal motion misses on every seed. At seed `1510974389`, its 70% recall on the low-RSSI C5 bedroom pair fell to 95.94%. That pair is a stress diagnostic. Replacing ZCR reduced quiet alarms, all from one S3 living-room recording, while increasing normal C5 misses from 7, 7, and 8 to 11, 11, and 13 in seed order. Three seeds and repeated use of the same selection files limit generalization. Device cost was not measured.

### Relative phase coherence for motion

The host-only [PhaseCoherenceTracker](../tools/lib/host_feature_trackers.py) uses the same packet correction, 100 ms bins, and one-second window as [relative phase steps](#relative-phase-steps-for-motion). It retains the sign of each wrapped pairwise phase change. Empty bins break adjacency. Each score is zero without enough valid observations.

- `phase_spatial_coherence` measures how smoothly phase changes across frequency. For each transition, average the signed changes at each tone relative to its usable peers, remove the mean across tones, and compute the fraction of energy in the first five non-DC DCT modes. Average these fractions over the window.
- `phase_split_consistency` measures repeatability within the same time interval. Split packets by alternating arrival order inside each bin, compute the phase change vector separately for each half, and average their cosine similarity across transitions.
- `phase_temporal_coherence` measures persistence of direction. Average cosine similarity between phase changes two transitions apart. Each comparison uses four consecutive bins with no shared packets.
- `phase_amplitude_coupling` measures whether larger phase changes coincide with larger changes in amplitude shape. Across at least three transitions, correlate the RMS phase change with the L2 distance between bin means of packet-RMS-normalized amplitudes. Both centered vectors must have nonzero energy above the numerical floor.

**Screen.** The 2026-12-12 experiment reused the [phase step corpus, splits, and seeds](#relative-phase-steps-for-motion). The two highest minimum AUCs across the 27 training pairs qualified for separate ninth-input fits. AUC uses higher scores for motion. Correlation with the label and linear reconstruction R² from the eight production inputs use all 745,333 original training rows. The last column shows the minimum AUC across the eight selection pairs at recorded cadence / 70% occupancy.

| Candidate | Median training AUC | Worst training AUC | Label r | R² | Worst selection AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial | 0.999 | 0.970 ESP32 | 0.842 | 0.697 | 0.971 / 0.965 C3 |
| Split | 0.995 | 0.831 ESP32 | 0.800 | 0.694 | 0.925 / 0.918 C3 |
| Temporal | 0.408 | 0.310 C5 | −0.141 | 0.024 | 0.316 C3 / 0.360 C6 |
| Coupling | 0.546 | 0.193 C6 | −0.021 | 0.010 | 0.293 / 0.327 C6 |

Temporal coherence decreased with motion on all 27 pairs. Reversing its sign gave a median training AUC of 0.592 and a minimum of 0.501. Coupling changed direction across recordings. Neither qualified for training. Spatial and split coherence correlated most strongly with `turb_autocorr` (0.787 and 0.806). On the C5 training pairs, their minimum AUCs were 0.999 and 0.990.

**Gain.** Independent log-uniform gains from 0.25 to 4 per packet (seed `20261212`) changed all four scores by less than `5e-14` across 2,097 C5 selection evaluations in float64. Rounding and clipping the scaled I/Q samples to int8 lowered spatial AUC from 0.998 to 0.988 and split AUC from 0.986 to 0.964 on the October C5 pair. Scalar gain invariance does not protect against lost precision.

**Error analysis.** On motion evaluations missed by the frozen model, spatial coherence exceeded the paired static recording's 99th percentile on 10/24 evaluations at recorded cadence and 11/17 at 70% occupancy. Split consistency did so on 8/24 and 4/17. These are descriptive counts using recording-specific thresholds. On S3, spatial coherence separated true motion hits from raw false positives in the problematic empty living room with AUC 0.879 / 0.850. The frozen model's probability achieved 0.930 / 0.955.

**C6 transfer check.** The spatial score reached AUC 0.999 between static presence and motion on July 22 in the bedroom. Using the July 12 empty-room recording from the same C6 and room as the negative class lowered AUC to 0.494. Median spatial scores were 0.767 for empty, 0.446 for static presence, and 0.765 for motion. Split consistency retained AUC 0.947 against that empty recording. This comparison across days is a diagnostic using selection and training files. It cannot isolate the cause of the shift. The seven empty selection files include no C5.

**Training.** Each finalist was added separately with `--augment --no-export --evaluate-selection` and the same three seeds as the eight-input controls above. Original and augmented row hashes and all eight shared columns matched the control matrices. The table reports medians across seeds. CV uses three folds grouped by lineage. Replay columns show recorded cadence / 70% occupancy. Misses count overlapping evaluations out of 2,786 / 1,974. Quiet alarms count filtered events.

| Inputs | CV F1 | Worst CV recall / FP | Worst selection recall | Motion misses | C5 misses | Quiet alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight-input control | 98.527% | 81.61% / 3.68% | 97.99% / 97.79% | 24 / 21 | 7 / 9 | 2 / 2 |
| Add spatial coherence | 98.667% | 83.91% / 4.29% | 98.28% / 97.72% | 23 / 21 | 6 / 7 | 4 / 3 |
| Add split consistency | 98.526% | 81.61% / 3.07% | 97.99% / 98.10% | 24 / 22 | 8 / 9 | 2 / 1 |

**Decision.** Keep the eight inputs. Spatial coherence remains a research candidate. Relative to the matching control seeds, CV F1 increased by 0.183, 0.140, and 0.227 percentage points. The weakest recall session was the ESP32 hobby room. Spatial coherence reduced C5 misses on every seed at both cadences, but added two alarms on the long C6 bedroom recording at recorded cadence and one at 70% on every seed. At 70%, recall fell relative to the frozen model on both C6 (99.15% to 98.31%) and S3 (98.86% to 97.34–97.72%) on every seed. Seed `1199541507` also exceeded the two-alarm budget on the long S3 recording with three alarms at 70%.

Reject split consistency as a ninth input. It reduced median quiet alarms at 70%, but never reduced total misses at recorded cadence relative to its same-seed control. The experiment reused selection recordings, left the holdout untouched, and measured no device cost. Independent C5 empty-room sessions would help test whether spatial coherence also increases false alarms on C5.

#### Combining spatial coherence and split consistency

The host-only `phase_spatial_consistency` score multiplies the window's spatial coherence by `max(0, phase_split_consistency)`. Smooth phase changes receive less weight when alternating packet subsets disagree. The product inherits both inputs' invariance to positive packet gain. Independent gains from 0.25 to 4 (seed `20261212`) changed the product by less than `2e-15` across 2,097 C5 evaluations. Rounding and clipping to int8 after scaling left July AUC at 0.999 and lowered October AUC from 0.990 to 0.970.

On the C6 bedroom comparison above, the product raised empty-versus-motion AUC from 0.494 for spatial coherence alone to 0.932. Split consistency alone reached 0.947. The product scored 0.997 against the matched static recording. This empty recording motivated the test, so the improvement needs independent confirmation.

Across 27 training pairs, product AUC had a median of 0.998 and a minimum of 0.853 on ESP32. Across eight selection pairs the minimum was 0.934 / 0.931 on C3 at recorded cadence / 70% occupancy. The C5 minima were 0.990 / 0.983. On the original 745,333 training rows, the product correlated with the label at 0.851 and with `l1_delta_lag_ratio` at 0.841. The eight inputs explained 78.7% of its variance by linear regression.

The follow-up used the same recordings, three seeds, grouped CV, and `--augment --no-export --evaluate-selection` settings as above. One variant added the product as input nine. A second gave the network spatial coherence and split consistency separately as inputs nine and ten. Both used the same 0.5 decision threshold and alarm filter.

The eight shared columns matched the controls on the original and augmented training rows and all 35,693 selection evaluations. Values below are medians across the three seeds. Replay columns show recorded cadence / 70% occupancy. Misses count overlapping evaluations. Quiet alarms count filtered events across seven empty recordings.

| Inputs | CV F1 | Worst CV recall / FP | Worst selection recall | Motion misses | C5 misses | Quiet alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight-input control | 98.527% | 81.61% / 3.68% | 97.99% / 97.79% | 24 / 21 | 7 / 9 | 2 / 2 |
| Add product | 98.595% | 80.46% / 3.07% | 97.70% / 97.88% | 26 / 22 | 7 / 7 | 3 / 1 |
| Add both separately | 98.737% | 86.21% / 4.91% | 98.28% / 97.72% | 21 / 20 | 7 / 5 | 4 / 2 |

**Decision.** Keep the eight inputs. Reject the product as a ninth input. At recorded cadence it missed 4, 5, and 2 additional motion evaluations relative to the matching control seeds. It triggered one C6 bedroom alarm in two runs and none in the third. The control triggered none there.

Separate inputs remain a research candidate. They improved CV F1 by 0.253, 0.163, and 0.321 percentage points over the matching controls and raised recall on the weakest ESP32 session. At 70%, they reduced C5 misses on every seed. At recorded cadence, they added two C6 bedroom alarms on every seed. All six fits passed the absolute selection gates. Both variants regressed against the frozen model on the same two 70% replays in every run. With separate inputs, C6 recall fell from 99.15% to 98.31% and S3 recall from 98.86% to 97.72%. The holdout remained untouched. C5 empty-room performance and device cost remain unmeasured.

#### Replacing ZCR with both phase inputs

The nine-input follow-up removed `turb_zcr` and retained `phase_spatial_coherence` and `phase_split_consistency` as separate inputs. On the 745,333 original training rows, the other seven production inputs explained 87.58% of ZCR variance by linear regression. Including both phase inputs raised this to 87.61%. ZCR correlated most strongly with `turb_autocorr` (−0.931). These are descriptive training statistics.

The [training jitter](../tools/lib/ml_training/preprocessing.py) uses a shared random draw for inputs 1–3 and a second draw for the remaining inputs. The primary ordering appended both phase inputs to the seven-input control, moving `l1_delta_lag_ratio` into position three. An ordering check put spatial coherence in the original ZCR position and split consistency last, preserving the seven other production positions. Ordering can affect both jitter and network initialization.

Both orders used the [same corpus and three seeds](#relative-phase-steps-for-motion) with `--augment --no-export --evaluate-selection`. The two nine-input matrices matched the ten-input model on all retained columns, sample indices, labels, and weights for original and augmented training rows.

All nine retained columns and evaluation indices matched across 35,693 selection evaluations. The table gives medians across the three seeds. CV recall and FP use the worst session for each metric. Replay columns show recorded cadence / 70% occupancy. Misses count overlapping motion evaluations out of 2,786 / 1,974. Quiet alarms count filtered events across the seven empty files.

| Inputs | CV F1 | Worst CV recall / FP | Worst selection recall | Motion misses | C5 misses | Quiet alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven without ZCR | 98.597% | 81.61% / 3.68% | 97.70% / 97.42% | 29 / 19 | 11 / 9 | 2 / 1 |
| Eight-input control | 98.527% | 81.61% / 3.68% | 97.99% / 97.79% | 24 / 21 | 7 / 9 | 2 / 2 |
| Nine with both phase inputs last | 98.580% | 85.06% / 6.13% | 98.28% / 97.72% | 24 / 18 | 8 / 9 | 4 / 2 |
| Nine with spatial coherence third | 98.646% | 85.06% / 4.91% | 98.28% / 97.79% | 24 / 19 | 9 / 10 | 3 / 0 |
| Ten with ZCR and both phase inputs | 98.737% | 86.21% / 4.91% | 98.28% / 97.72% | 21 / 20 | 7 / 5 | 4 / 2 |

**Decision.** Keep the eight-input model. Both orders improved the weakest ESP32 recall in CV, but the worst C6 session had a higher FP rate. Neither reduced median misses at recorded cadence. With both phase inputs last, the C6 bedroom produced two extra alarms on every seed. With spatial coherence third, total quiet alarms were 1, 3, and 3 at recorded cadence and 0, 2, and 0 at 70%, in seed order.

All six fits passed the absolute selection gates. At 70%, C6 recall returned within the allowed margin of the frozen model on every run. S3 recall fell beyond that margin on all three runs with phase inputs last and two with spatial coherence third. Only the latter order at seed `1510974389` passed the paired comparison against the frozen model at both cadences. That run still had three quiet alarms at recorded cadence. The same selection sessions have been reused across experiments, and no C5 empty-room recording was available for selection. The holdout remained untouched. Device cost was not measured.

### `chan_shape_coherent_innovation_contrast`

**Status:** Rejected

**Formulation:** Median bounded contrast `max(E_low - E_high, 0) / max(E_low + E_high, epsilon)` over the same causal physical-time DCT residuals as coherent innovation energy; low modes represent broad channel-shape motion, while high modes provide a within-window noise reference

**Evidence:** On the role-isolated corpus with the normal vacation-home triplet in `train`, the independent low-RSSI triplet in `selection`, seed `1584727888`, standard scaling, the production `24-12` MLP, and `base,drift,burst-loss` augmentation, the candidate had low-RSSI single-feature AUC `0.9480`, static / empty / motion medians `0` / `0` / `0.4159`, and maximum production-feature correlation `0.8240`. Adding it to Production Subband 7F raised blocked OOF F1 from `99.0%` to `99.2%`, but vacation-home grouped OOF recall fell from `95.6%` to `93.3%`. The independent low-RSSI replay stayed at `8.33%` recall, versus `7.64%` for the paired-seed retrained baseline and `8.33%` for the exported model; both candidates passed only `14/15` paired replays. Maximum paired FP rose from `0.14%` to `0.43%`; the quiet gate remained at zero alarms and improved maximum raw FP from `0.77%` to `0.43%`. Cross-environment and firmware-cost measurements were not advanced after the target replay failed

**Decision:** Rejected; normalization by simultaneous high-order residual energy does not supply the missing cross-domain evidence, despite strong within-session ranking

### `chan_shape_coherent_displacement_ratio`

**Status:** Rejected

**Formulation:** Host-only directional persistence on the existing gain-normalized, eight-subband trajectory, using `80 ms` bins and a one-second window. For each four-bin contiguous path, let `S_low` and `S_high` be summed squared step lengths in DCT modes `1-3` and `4-7`, and let `G_low` and `G_high` be squared net displacement minus those step energies. The score is `clip(max(G_low - max(G_high, 0), 0) / max(2 * (S_low + S_high), 1e-12), 0, 1)`, aggregated by the median over complete paths. Persistent low-mode movement raises it, reversals lower it, and high-mode persistence is discounted as a noise reference. Packet gain normalization makes it scale-invariant; missing bins are not interpolated

**Evidence:** The 2026-10-04 screen used the current 45-file, 23-lineage training split, with the new C6 and ESP32 pairs in `train`, the new C3 and C5 pairs in `selection`, and vacation-home recordings still in `exclude`. On 23,477 clean training replay ticks, label correlation was `+0.1988`, single-feature AUC `0.5637`, maximum absolute production correlation `0.3383`, and linear reconstruction `R2=0.1645`. C5 hobby-room pair AUC was `0.6034`. Against the frozen eight-input model at seed `984322884`, the candidate was exactly zero on 22 of 23 normal C5 missed evaluations, yet nonzero on 11 of 17 S3 living-room quiet hits. On the already opened excluded low-RSSI vacation-home motion recording, it was nonzero on only 35 of the exported model's 282 missed evaluations. These are descriptive screens, without a new fitted model, grouped CV result, or holdout evaluation

**Decision:** Reject before full training: low redundancy does not compensate for almost no signal in the target C5 misses. Retain the host extractor for reproducibility; do not add a runtime input or alter recording labels

### `chan_shape_intraband_innovation_energy`

**Status:** Rejected

**Formulation:** Host-only fine channel geometry that retains all 56 live HT20 magnitudes, divided by the packet L2 norm, instead of reducing each seven-tone subband to a single energy value. Component-wise medians form `80 ms` bins, with each median profile renormalized to unit L2 norm. Within each of eight contiguous seven-tone subbands, an orthonormal seven-point DCT separates the band mean from internal structure. On three contiguous bins, compute the constant-velocity residual `q[t] - 2*q[t-1] + q[t-2]`; sum squared residuals in internal modes `1-2` across bands, subtract half the energy in modes `3-6`, clamp at zero, and take the median over complete paths in the one-second window. This seeks coherent within-band movement lost by coarse energy aggregation, while discounting equal-per-mode noise. It is invariant to positive per-packet gain, suppresses exact duplicate payloads, and leaves missing bins absent

**Evidence:** The corpus, split, seed `984322884`, scaling, and augmentation match [Feature ablations and model capacity](#expanded-corpus-capacity-and-feature-removals). On 23,477 clean training replay ticks, single-feature label correlation was `+0.1092`, AUC `0.7861`, maximum absolute production correlation `0.2287`, and reconstruction from all eight production inputs `R2=0.0755`. C5 hobby-room pair AUC was `0.8787`, with nonzero evidence on 21 of 23 baseline misses. The fitted nine-input `24-12` model nevertheless reduced blocked OOF F1 `98.881% -> 98.468%`; worst-lineage recall improved `77.01% -> 80.46%` on the new ESP32 pair, but maximum lineage FP rose `0.62% -> 6.41%` on a C3 bedroom pair. C5 selection recall improved only `93.39% -> 93.68%` normally and `91.53% -> 92.37%` at 70% occupancy, recovering one and two evaluations, respectively. Paired maximum FP rose `0.29% -> 0.57%` normally and `1.73% -> 2.12%` at 70%; both paired gates still passed only `6/7`. Quiet alarms were `2 / 2` normally / at 70%, versus baseline `2 / 0`, with maximum quiet FP `0.77% / 0.87%`. On the already opened excluded vacation-home captures, the same-seed eight-input baseline / candidate recall was `99.43% / 97.99%` for the normal pair and `27.67% / 33.43%` for the low-RSSI pair. Candidate static and empty FP were zero on both triplets; these diagnostic recordings were not fitted or used as a new sealed test

The first candidate occupancy gate was invalid because host column-cache identity omitted the occupancy transform and reused normal rows. The cache identity now includes that transform, invalidating the ambiguous old keys. A regression test reproduces the collision and verifies separate cold and warm caches against uncached thinned rows. The reported occupancy results above use the original fitted model's saved predictions only after all nine input columns and temporal row indices matched the corrected canonical extraction exactly on every one of the 18 thinned selection streams. Normal gate predictions also reproduced all 18 selection streams. Initial clean and augmented host extraction took `3m 17.6s` and `6m 17.4s`; these are workstation measurements, not device costs

**Decision:** Reject the tested formulation for promotion. It retains complementary signal, including some of the vacation-home weak-motion signal, but does not recover enough C5 movement and substantially worsens the grouped FP tail and quiet robustness. Keep the extractor host-only; no runtime implementation, weight export, role changes, threshold changes, or holdout evaluation followed

### All 56 HT20 tones for turbulence and temporal change

**Status.** Rejected for the current motion model. The host experiment used all 56 live HT20 amplitudes in place of the 12 anchors for turbulence, local aggregation, and L1 change. Each local mean used five consecutive tones, shifting the window inward at the edges of each half and never crossing DC. This can capture changes between anchors. The coefficient of variation and the normalized amplitude profiles cancel common packet gain. The eight-subband trajectory already used all live tones, and all four trajectory inputs matched exactly.

**Comparison.** Motion revision `29f566104f16387eb9e5eb4f8a25bcc507e955ce` supplied 61 training files in 34 lineage groups. The 12- and 56-tone fits shared all indices, labels, and weights for 745,333 original and 611,354 augmented rows. Both used the eight-input 24–12 MLP, `log1p_standard`, FP weight 1.75, batch size 1,024, and `--augment --no-export`. Packet seeds were `20260807` and `20260808`. The fixed model seed `1199541507` used selection and the previously inspected holdout for regression. The exported 12-tone detector was scored separately. On original training rows, the respective correlations of aggregated IQR, autocorrelation, zero-crossing rate, and lag ratio with their 12-tone counterparts were 0.995, 0.943, 0.890, and 0.992. Linear reconstruction from all eight standard inputs gave R² of 0.990, 0.891, 0.824, and 0.985.

**Robustness.** Two further seeds, `984322884` and `1510974389`, used grouped CV and selection only. Across all three seeds, median three-fold F1 on 7,484 blocked windows rose from 98.53% to 98.60% and median recall from 97.62% to 97.94%. The median raw false-positive rate also rose, from 0.247% to 0.304%. Median worst-session recall rose from 81.61% to 82.76% and median worst-session false positives from 3.68% to 4.29%. On the eight selection pairs, both widths missed a median 38 of 2,786 motion evaluations after confirmation at recorded cadence.

**Recorded cadence.** On 20 reserved pairs, both fixed-seed refits and the export had the same worst raw motion recall (97.99% on C3). The 56-tone fit recovered seven net raw motion evaluations over the export. After hit filtering, all three reported motion on 6,888 of 6,964 evaluations. Against the export, the 56-tone fit gained one on C6 and lost one on C5. All 4,178 holdout motion decisions matched. All three produced zero confirmed alarms in 20 static-presence files and seven HT20 empty files. Four additional empty files lacked explicit PHY metadata. All three produced two alarms on those files.

**Sparse sampling.** At 70% occupancy the fixed 56-tone fit and export both retained 4,944 of 5,012 motion evaluations after confirmation. The fit failed two per-recording checks against both 12-tone references. It introduced one confirmed alarm on ESP32 static-presence recording 0105 and reduced raw motion recall on the pair for recording 0109 from 215/217 to 213/217. The other 56-tone seeds also lost recall on this pair (211/217 and 212/217). On the four empty files without PHY metadata the export produced zero alarms, the 12-tone refit two, and the 56-tone refit one. Keep the 12 anchors. These sustained-motion recordings do not establish sensitivity to small movements during sleep or performance on HT40.

<a id="trajectory-bin-80-ms-production-setting"></a>

### Temporal resolution of the trajectory tracker

**Status:** Production

**Formulation:** Retain the one-second trajectory window and all seven production features while changing only the component-wise median bin from the production `80 ms` to `40`, `50`, `60`, or `100 ms`; every point retrains the production `7 -> 24 -> 12 -> 1` model with seed `1584727888`, standard scaling, `fp_weight=1.75`, and `base,drift,burst-loss` augmentation

**Evidence:** For `40/50/60/80/100 ms`, blocked OOF F1 was `99.0/99.2/99.1/99.0/99.0%`; worst-session recall was `88.8/86.5/88.8/86.5/87.6%`; paired worst recall was `94.56/95.11/94.83/95.69/94.25%`; and paired maximum FP was `0.43/0.71/0.71/0.14/0.14%`. All points passed `14/14` paired replays with zero paired alarms. Only `50` and `80 ms` passed every quiet replay: their quiet maximum FP was `0.64%` and `0.68%`, respectively, with zero alarms; `40`, `60`, and `100 ms` each produced one S3 quiet alarm. The `50 ms` challenger improved OOF F1 and worst-five-session mean recall/FP from `99.0%` and `94.9/0.5%` to `99.2%` and `95.3/0.3%`, but did not improve the single worst-session recall, regressed paired worst recall and maximum FP, and would increase a one-second trajectory from `13` to `20` bins

**Decision:** Keep `80 ms`. The only quiet-safe challenger buys a small average-CV improvement at the cost of worse paired tails and approximately `54%` more trajectory-bin capacity; the coarser `100 ms` resource candidate fails quiet safety and weak-link recall

#### Wi-Fi RX clock alignment in V8 replay

**Decision.** Keep the published recordings unchanged. The [High Accuracy tracker](../tools/lib/ml_feature_trackers.py) assigns packets to bins with `wifi_rx_ts_us // 80_000`. Shifting the first timestamp to 1 µs preserves packet intervals but can move packets across bin boundaries. When removing a clock origin, subtract whole 80 ms bins and preserve the offset across file boundaries. The [CLI writers](ML_DATA_COLLECTION.md#data-privacy) and the [public V9 exporter](../tools/lib/v9_dataset.py) share this rule.

**C6 CLI round trip.** Split each [guided STBC trial](#stbc-estimate-combining-on-c6) after packets 1,967 and 3,872, save through the CLI writers, and replay the ordered files without resetting the detector between them. The V8 comparison used the first estimate in both runs, with rounded adjacent pairs on HT40. Moving the first RX reading to 1 µs changed 53 of 231 HT20 scores and 19 of 229 HT40 scores, with no change in confirmed motion. Preserving the phase reproduced all 460 scores and decisions exactly. Six independent C6 HT20 recordings originally captured as V8 also matched across 77,673 packets and 3,025 ready evaluations. None of these captures crossed a hardware counter wrap. Synthetic checks cover modulo-2³² intervals across a wrap. Since 2³² µs is not a multiple of 80 ms, compare bin boundaries on an extended timeline.

**Published motion recordings.** Matching the [120 Parquet files](https://huggingface.co/datasets/espectre-dev/motion/tree/29f566104f16387eb9e5eb4f8a25bcc507e955ce) to their original NPZ files by ordered I/Q bytes confirmed identical Wi-Fi RX timestamps, device ticks, and packet sequences across all 2,129,776 packets. Only 37 recordings explicitly declare V8. The other 83 have no recorded version.

**Controlled replay.** Replay each of the 37 V8 recordings independently with the [frozen High Accuracy policy](../tools/lib/frozen_presence.py) at 100 packets/s, a 1,000 ms window, 250 ms evaluations, a 0.5 threshold, four ON confirmations, and three OFF confirmations. The deterministic comparison used all 673,317 packets without fitting or a random split. The table counts differences from the published clock after simulating `rx - rx[0] + 1`. Packet selection and readiness stayed identical.

| Recording label | Files | Ready evaluations | Changed scores | Changed motion states |
|---|---:|---:|---:|---:|
| Empty | 11 | 12,614 | 5,267 | 0 |
| Static presence | 13 | 8,896 | 4,486 | 0 |
| Motion | 13 | 4,523 | 1,613 | 45 |
| **Total** | **37** | **26,033** | **11,366** | **45** |

Five motion recordings accounted for all 45 state differences. The largest change was 16 of 348 evaluations in one recording. The simulated shift introduced no additional empty-room alarms in this sample. Subtracting `((rx[0] - 1) // 80_000) * 80_000` from every RX timestamp reproduced every score and state exactly. None of these 37 recordings crossed a 32-bit RX clock wrap.

**Presence evidence and limits.** The [606 presence recordings](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201) contained 17,336,726 packets and 601 distinct initial offsets modulo 80 ms. None started at 0 or 1 µs modulo 80 ms. Ten retained NPZ files matched directly. Reconstructing NPZ files from public packet columns and archived metadata reproduced 121 original SHA-256 digests, including seven of those ten. This confirms original RX timing for 124 distinct recordings (3,661,705 packets). The remaining 482 lack source-level confirmation. Rounding of host timestamps can prevent exact NPZ reconstruction. Separately, all 60 [C5 profile recordings](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201/c5-profiles) matched their source clocks and payloads across 6,658,005 packets.

<a id="lightweight-production-turbulence-pair"></a>

### Complementarity of turbulence autocorrelation and aggregated IQR

**Status:** Production

**Formulation:** Two-feature linear Classic formulations that remove the full-band coherence tracker and reuse the gain-invariant turbulence window: `turb_autocorr + turb_zcr`, `turb_autocorr + turb_iqr_over_mean`, and `turb_autocorr + turb_iqr_over_mean_aggr`. The normal-IQR pair computes autocorrelation before sorting the existing chronological scratch, so it adds no dynamic state; the aggregated formulation retains a second filtered turbulence ring

**Evidence:** Threshold-free ranking used time-aware production ticks, fitted `train`, ranked `train + selection`, and kept `holdout` and `exclude` diagnostic. Autocorrelation + ZCR improved primary AUC `0.9954 -> 0.9970` and worst-pair AUC `0.9916 -> 0.9945`, but its sequential frontier was unsafe: reducing the OOF FP target from `3%` to `1%` lowered combined-stress idle maximum FP `31.22% -> 13.57%` while reducing clean discovery / holdout worst recall to `86.21%` / `76.81%`. Autocorrelation + aggregated IQR at a `1%` OOF FP target reached clean discovery / holdout worst recall `95.69%` / `97.97%`, combined-stress discovery / holdout worst recall `94.66%` / `96.76%`, and combined idle maxima `8.99%` / `9.89%`; combined `exclude` recall / FP / idle maximum was `72.01%` / `0.75%` / `0%`. Autocorrelation + normal IQR at a `2%` target reached clean discovery / holdout worst recall `97.13%` / `99.14%`, combined discovery / holdout worst recall `95.07%` / `96.17%`, and combined idle maxima `17.30%` / `13.58%`; combined `exclude` recall / FP / idle maximum was `75.76%` / `1.55%` / `2.00%`. A five-process `-O3` C++ host microbenchmark at 100 pps and 4 Hz evaluation measured normal versus aggregated median packet paths of `143.4` versus `299.3 ns`, evaluation paths of `759.4` versus `835.6 ns`, and modeled total feature CPU of `17.38` versus `33.34 us/s`, a stable `1.89-1.93x` ratio. Pure two-feature fusion was unchanged at `2.5 ns`. The optimized aggregated path adds one 100-float ring plus Hampel and low-pass state: `480 B` over the normal pair (`1,280 B` versus `800 B` modeled persistent feature state). These are host timings and requested C++ state, not on-device CPU or allocator measurements

**Decision:** Promoted `turb_autocorr + turb_iqr_over_mean_aggr`: its additional `480 B` and approximately `16 us/s` of host CPU buy a materially better quiet tail while Classic remains far simpler than ML. Retain the normal-IQR extractor in host research as the ultra-low-resource fallback, and reject the ZCR pair on its calibration frontier

<a id="occupancy-70-base-rate-scale-floor"></a>

### Augmentation at the minimum valid occupancy

**Status:** Production

**Formulation:** Isolated change to production `base`: `packet_rate_scale` `0.8-1.0` with an 80 pps clamp becomes `0.7-1.0` with a 70 pps clamp. `drift` and `burst-loss` stay at their promoted values. Same Subband 8F, seed `656446646`, standard scaling, `fp_weight=1.75`, packet views `20260807` and `20260808`, and `--augment`

**Evidence:** The 2026-08-17 export reused seed `656446646` with occupancy-70% `base`. Blocked OOF F1 `99.1%`, worst-session recall / FP `92.4%` / `0.6%`, paired `14/14` with worst recall `96.26%` (S3 selection `20260725_124905`), maximum FP `0.56%` (S3 holdout `20260728_125456`), and zero alarms. Quiet maximum FP `0.13%` with zero alarms. Occupancy-70% paired `14/14` with worst recall `94.87%` and maximum FP `0.71%`; occupancy quiet `0.19%` with zero alarms. Gain stress stayed invariant from `0.5x` to `2x`. Versus the previous `0.8-1.0` / 80 pps artifact at the same seed: OOF F1 `99.0%`, worst-session `93.7%` / `2.5%`, paired worst recall `97.13%`, maximum FP `0.29%`, quiet `0.31%`, and one occupancy-70% selection quiet alarm

**Decision:** In production; the training guide has the active recipe. Occupancy-70% thinned replays now block promotion, and this recipe closes the exported quiet alarm while keeping the production burst-loss overlay

<a id="occupancy-70-promotion-gate"></a>

### Occupancy as a validation boundary

**Status:** Production

**Formulation:** Occupancy-70% thinned reserved paired and quiet replays are now promotion blockers alongside clean reserved gates. The gate keeps the production 70% readiness floor and admits then uniformly strides CSI on the `100 pps` grid. The campaign trained production Subband 8F with the isolated 70% `base` recipe (`packet_rate_scale` `0.7-1.0`, 70 pps clamp), `drift`, and production `burst-loss`, standard scaling, `fp_weight=1.75`, packet views `20260807` and `20260808`, and `--augment --seed-search-until-improvement 10 --no-export`. Uniform thinning is a conservative occupancy proxy, not a BLE-coexist test

**Evidence:** The previously exported seed-`656446646` artifact, trained at the 80 pps `base` floor, failed the new occupancy-70% quiet gate: one alarm and `0.41%` FP on selection `empty_s3_...20260713_002325`, with occupancy paired `5/5`, maximum FP `0.55%`, and worst recall `94.87%`. Clean selection gates still pass. The search therefore ranked in broken-baseline mode. `9/10` trials cleared occupancy quiet; seed `513858901` repeated the same S3 alarm. Ranked research winner `1653642150` reached blocked OOF F1 `99.1%`, worst-session recall / FP `92.4%` / `0.6%`, selection paired `5/5` with worst recall `97.70%` and maximum FP `0.14%`, quiet maximum FP `0.17%` with zero alarms, occupancy paired `5/5` with worst recall `96.41%` and maximum FP `0.55%`, and occupancy quiet `0.27%` with zero alarms. Sealed holdout stayed passing: paired `10/10`, worst recall `99.43%`, maximum FP `0.43%`, quiet `0.22%` with zero alarms, occupancy paired `10/10`, worst recall `98.70%`, maximum FP `0.71%`, occupancy quiet `0.12%` with zero alarms. Runtime artifacts were left unchanged during the search. The later occupancy-70% `base` export reused seed `656446646` rather than this ranked winner

**Decision:** Ranking evidence for the occupancy-70% `base` recipe. Production export kept seed `656446646` after that candidate passed occupancy quiet

### Automatic CSI packet spacing

**Decision.** Keep [manual spacing](adr/2026-08-15-use-fixed-temporal-csi-admission.md) with `half_slot` as the default. The Python experiment changed only [temporal admission](ALGORITHMS.md#temporal-admission). It used timing and packet counts, so CSI gain cannot affect the switch. No model fitting, random split, or seed was involved.

**Tested rule at 100 pps.** Bursts can leave slots empty even when enough packets arrive. The replay counted arrivals less than 5 ms after the preceding packet as close. It switched to `distinct` after two consecutive one-second intervals with 80–115 accepted packets, fewer than 85 admissions, excess packets covering at least 45% of the shortfall, at least six close arrivals, and at least 8% of arrivals less than 500 µs apart. It returned to `half_slot` after five consecutive intervals with fewer than 75 accepted packets, fewer than four close arrivals, or at least 93 admissions. Both switches preserved the sampling grid and pending candidate.

**Recorded timing.** On the two ESP32-S3 captures from [issue 203](https://github.com/francescopace/espectre/issues/203), automatic spacing recovered nearly all the benefit of fixed `distinct`. Coverage counts complete one-second windows meeting the 70% occupancy floor.

The [beacon interval test](https://github.com/francescopace/espectre/issues/203#issuecomment-6340063225) kept the 102.4 ms dip after the associated AP moved from 100 to 200 TU. This supports contention with neighboring networks on that 2.4 GHz link. It provides no evidence of local beamforming feedback. The [C5 VHT MU trial](#vht-feedback-and-csi-gaps-on-c5) measured a different effect before slot admission.

| Spacing | Occupancy, 100 / 200 TU beacon interval | Coverage, 100 / 200 TU |
| --- | --- | --- |
| `half_slot` | 69.53% / 70.00% | 47.90% / 57.87% |
| `distinct` | 75.99% / 76.53% | 86.11% / 93.80% |
| Automatic | 75.76% / 76.30% | 85.55% / 93.29% |

Across 112 eligible [motion recordings](../tools/lib/motion_dataset.py), only two stationary captures switched, recovering 8.36 s above the floor. None of the 41 [C5 presence blocks](../tools/README.md#clocked-c5-replay) switched on their original timestamps. These blocks cannot establish safety during a switch.

**Simulated congestion.** Applying both timing traces to 20 selection and holdout motion pairs and 11 empty recordings raised High Accuracy evaluation coverage from 53.63% to 89.91%. Recall on scored evaluations rose from 99.12% to 99.22%, but the worst C3 comparison lost 2.71 percentage points. Two isolated empty-room positives on C6 produced no confirmed alarm. Lightweight alarms across stationary and empty replays rose from three to eight.

On 20 C5 excerpts (64 min), the replay matched arrivals to unique CSI samples in time order to preserve the breathing time scale. With the room occupied, automatic spacing reduced ON decisions from 422 to 414 of 502. All eight net losses came from HT20. Both policies produced 273 primary estimates, with four lost and four gained. Paired estimates rose from 53 to 58 of 295 updates with two presumed occupants. Neither policy reported presence in 246 empty updates or a second rate in 118 presumed single-occupant updates. Rate coverage does not establish accuracy.

**Failure mode.** On the same HT20 interval in session 09, block 6, automatic spacing lost 45 s of presence from a cold start, gained 75 s with three minutes of prior history, and broke even with that history and the congestion traces reversed. Motion votes matched. Swapping the alternating-sample noise estimate alone changed the verdicts. Feeding automatic High Accuracy votes to Clocked while retaining `half_slot` CSI preserved all 748 baseline presence and breathing outputs. This separate sampling path remains unvalidated on hardware.

### Lightweight window and ON confirmations

**Decision.** Keep the [validated detector timing](ALGORITHMS.md#window-size). A longer window reduced interruptions during sustained motion, but at four ON confirmations it doubled the number of empty-room activations. Six confirmations at 1,000 ms gave the lowest empty-room count among settings that detected every motion recording. The median response was about half a second slower than the baseline.

**Protocol.** Replay all 120 files from the [motion dataset](../tools/README.md#motion-dataset) at `29f56610` with the Lightweight features and weights from `f296b309`. Keep the published groups, including eight excluded files for diagnostics. Recalibrate each window independently using a ten-second startup target and allow settled-session adaptation. Carry each static calibration into its paired motion recording. Evaluate every 250 ms with three OFF confirmations. Reuse the same scores for each ON count within a window. No fitting or random split was used.

**Results.** Count OFF-to-ON transitions and time ON over 6,471.25 matched seconds in 20 empty recordings. The 50 static-to-motion pairs contributed 4,493.75 seconds of motion. Motion coverage is the fraction of that time ON. Onset is the median first detection among clips with a detection. An ON transition during static presence can reflect actual movement. The last two columns cover the four empty and twelve motion recordings in the previously inspected holdout.

| Window (ms) | ON hits | Empty starts | Empty ON (s) | Static starts | Motion ON | Onset (s) | Interruptions | Holdout empty starts | Worst holdout motion ON |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 4 | 8 | 10.00 | 22 | 96.06% | 1.04 | 22 | 1 | 96.66% |
| 1,000 | 6 | 1 | 1.25 | 0 | 95.23% | 1.55 | 19 | 0 | 95.54% |
| 1,000 | 7 | 1 | 1.00 | 0 | 94.75% | 1.81 | 19 | 0 | 94.99% |
| 1,750 | 4 | 16 | 22.25 | 22 | 96.79% | 1.03 | 13 | 7 | 97.78% |
| 1,750 | 6 | 9 | 11.25 | 15 | 96.04% | 1.55 | 9 | 4 | 96.67% |
| 1,750 | 7 | 5 | 6.75 | 11 | 95.65% | 1.80 | 7 | 1 | 96.11% |

Only 1,000 ms with seven ON hits missed an entire motion clip, a weak excluded C3 recording. At 1,750 ms with seven hits the sole holdout alarm occurred on C6, where the baseline had none. Overall holdout counts conceal that regression. A separate simulation using ten **windows** of startup samples, clearing detector history, and retaining sampler phase reproduced 8, 1, and 5 empty starts for 1,000/4, 1,000/6, and 1,750/7. Its post-startup exposures differed.

**Scope.** All 2,129,776 records in the default motion benchmark carry one 128-byte grid. The separate V9 trials are outside this sweep. The timing sweep cannot test STBC combining or reconstruct HT40 tone pairs. The [C5 profiles](../tools/README.md#c5-precision-and-bandwidth-replay) at `de3fdf18` provide a separate confirmed empty HT40 control with one estimate (session 13, block 5, 59,920 packets). The same three settings stayed OFF with either rounded or exact adjacent means. See the [C6 paired trials](#stbc-estimate-combining-on-c6) for the effects of combining.

<a id="occupancy-70-lightweight-pair-rescreen"></a>

### Lightweight feature selection under sparse sampling

**Status:** Production

**Formulation:** After the occupancy floor moved to seven tenths and High Accuracy exported Subband-8, re-rank two-feature linear pairs that stay inside the Lightweight cost envelope. Cheap candidates reuse turbulence only: production `turb_autocorr + turb_iqr_over_mean_aggr`, `turb_autocorr + turb_zcr`, `turb_iqr_over_mean_aggr + turb_zcr`, and the normal-IQR fallbacks. `turb_iqr_over_mean_aggr + l1_delta_lag_ratio` is the cheapest High Accuracy input that still needs a new tracker family

**Evidence:** The occupancy-70% 8F SHAP ranking already places aggregated IQR (`30.1%`) and autocorrelation (`20.3%`) first among production inputs; ZCR (`8.6%`) is collinear with autocorrelation (`\|r\|=0.926`), and lag ratio (`17.6%`) reconstructs from the other seven inputs at `R2=0.794`. On time-aware ticks, production retained the strongest class separation (`d^2=20.79`) and primary AUC `0.9989`. Lag-ratio plus aggregated IQR won worst-pair AUC (`0.9957` versus `0.9928`) and `exclude` AUC (`0.980` versus `0.948`), but a `1%` OOF sequential replay collapsed discovery worst recall `94.54% -> 80.17%`. Autocorrelation plus ZCR raised the operating threshold to `0.835` and fell to discovery / holdout worst recall `73.91%` / `63.76%`. Aggregated IQR plus ZCR stayed cheaper than L1 but reduced discovery worst recall to `91.30%` and raised the sequential S3 empty file from `3.80%` to `4.22%` FP. Normal-IQR pairs remained below `0.97` worst-pair AUC. Host persistent memory is still `1,800 B` versus High Accuracy `6,136 B`; adding the L1 tracker or the DCT trajectory path would close that gap without beating the current sequential score

**Decision:** Retain `turb_autocorr + turb_iqr_over_mean_aggr`. The 8F importance ranking and the occupancy-70% sequential screen agree: ZCR is redundant, lag ratio is not cheap enough for its recall collapse, and trajectory or Kendall inputs would import High Accuracy state. The sequential S3 empty alarm is not a feature-pair failure

### Relative phase in Lightweight

**Decision.** Keep autocorrelation (AC) and aggregated IQR. On 2026-12-12, each [gain-invariant phase step](#relative-phase-steps-for-motion) replaced one of these inputs in a host-only two-term logistic fit. All four swaps lowered grouped F1 and worst-session recall. Computing phase also needs information across 1,540 tone pairs that the two turbulence rings do not retain. Device cost was not measured.

**Protocol.** The same catalog as the eight-input phase study supplied 27 real training pairs. The [candidate replay](../tools/replay_lightweight_candidates.py) spacing mask selected 6,996 fit rows. The [Lightweight fitter](../tools/fit_lightweight_detector.py) balanced class, chip, and session, with idle multiplier 1. Five grouped folds (seed 0) scored 28,250 clean evaluations. Each refit chose its own operating point at the 1% weighted out-of-fold FP target. The unchanged deployed coefficients and threshold provided a separate reference. No model used selection for fitting. No holdout was scored.

The [operational replay](../tools/lib/performance_report_audit.py) excluded the startup calibration prefix, used the production threshold adaptation and hit filter, and scored 250 ms ticks. Each cell below lists recorded cadence / 70% packet occupancy / combined packet stress (`base,drift,burst-loss`, seed `20260807`). Recall pools eight motion recordings. Alarms count filtered events on seven independent empty recordings, separately from the stationary portions of the pairs.

| Inputs | Grouped F1 | Worst training session recall out of fold | Filtered selection recall | Empty alarms |
| --- | ---: | ---: | ---: | ---: |
| Deployed AC + IQR | — | — | 98.16% / 97.42% / 97.39% | 6 / 7 / 13 |
| Refit AC + IQR | 98.74% | 89.66% | 98.36% / 97.42% / 97.63% | 7 / 8 / 19 |
| AC + step | 96.76% | 77.87% | 97.29% / 93.94% / 90.91% | 13 / 13 / 20 |
| AC + normalized step | 97.08% | 76.72% | 98.19% / 96.80% / 92.97% | 14 / 17 / 18 |
| Step + IQR | 86.67% | 25.57% | 83.47% / 84.09% / 83.46% | 0 / 0 / 3 |
| Normalized step + IQR | 96.16% | 62.36% | 93.84% / 94.40% / 91.64% | 9 / 9 / 19 |

**Where phase helped.** At 70% occupancy, replacing IQR with normalized phase lifted filtered recall on the single weak C5 bedroom pair from 91.09% to 97.49% (327 to 350 of 359 ticks). Both fits raised one alarm in its stationary segment. Across the other seven pairs recall fell from 98.33% to 96.70%. The C6 bedroom empty recording accounted for seven of the nine extra empty alarms. Under combined stress, the worst pair shifted from C5 (92.20%) to C6 (83.57%). Removing AC was particularly costly. With step + IQR, the weak C5 link reached only 13.65% filtered recall at recorded cadence and 8.64% at 70% occupancy.

**Checks.** On clean training ticks, the step correlated with AC and IQR at 0.396 and 0.408, and normalized phase at 0.711 and 0.629. The two existing inputs correlated at 0.758. The current fitter's sampling mask marked all 28,250 ticks because its elapsed-slot count is cumulative across evaluation windows. Repeating the comparison with that mask or fixing the centered logit at 1.8 did not reverse the decision. A separate sensitivity run added both packet-augmented training views (seeds `20260807` and `20260808`, 19,996 total fit rows), keeping all views of each session together and scoring only clean held-out groups. AC + normalized phase still trailed AC + IQR in grouped F1 (97.09% vs. 98.76%) and triggered 14 vs. 6 alarms on the original empty recordings.

<a id="current-pair-classic-excess-path-triplet"></a>

### Excess path with the production Lightweight pair

**Status:** Rejected

**Formulation:** Linear logistic fusion of production `turb_autocorr + turb_iqr_over_mean_aggr` with `chan_shape_excess_path`, adding normalized channel-profile path curvature in physical time to the two scalar turbulence features

**Evidence:** The deterministic five-fold grouped fit used only primary `train`; ranking used only primary `train + selection`, primary `holdout` was excluded from ranking, and the two external catalogs remained sealed until the ranking was fixed. Catalog revisions were primary `sha256:6fd0edc261f4132f563c0ce82a1bf2403ffe5b73637957614be8cc817aae79ee`, CSI Sense Zero `sha256:97111eadc32653123085068c9ef6ed6cb53438df38368f0599688f93e5e6472e`, and WISDOM `sha256:82fd06bffebec6292fceee1db3a431454734fc1130d3b8c1c74968fe250d0034`; packet stress used seed `20260807`. Against the refitted pair, train OOF recall / FP changed `99.82% / 2.92% -> 99.87% / 2.91%`. Clean discovery worst recall improved `98.28% -> 98.85%` and paired maximum FP improved `16.43% -> 14.00%`, but empty maximum FP worsened `12.90% -> 16.05%`; primary holdout worst recall improved `98.84% -> 99.71%`, while paired and empty maximum FP changed `9.29% / 19.71% -> 9.86% / 19.88%`. Under combined `base,drift,burst-loss` packet stress, worst recall improved `97.63% -> 97.97%` and empty maximum FP improved `24.72% -> 23.82%`, but weighted paired FP worsened `3.62% -> 4.08%`. On the independent CSI Sense Zero HT20 holdout, weighted / worst recall improved `91.04% / 67.55% -> 94.46% / 78.15%`, but one day-2 idle recording raised paired maximum FP `2.03% -> 24.38%`, and empty maximum FP rose `1.47% -> 2.35%`. On the diagnostic WISDOM HT40/LLTF view, held-out walking recall improved `82.95% -> 91.13%`, paired FP changed `3.86% -> 4.03%`, and empty FP improved `1.72% -> 1.38%`; the two discontinuous excluded activities regressed recall `40.98% -> 36.98%` and FP `2.97% -> 3.14%`

**Decision:** Rejected. The independent motion gains support frequency-selective channel-shape dynamics as a useful physical axis, but this scalar and current q95-shift calibration are too permissive on an unseen stationary session. Do not tune on the opened external holdouts; evaluate a predeclared rank-turnover or guarded cross-subcarrier formulation on newly sealed evidence

<a id="current-pair-classic-rank-gap-triplet"></a>

### Ordinal turnover with the production Lightweight pair

**Status:** Research

**Formulation:** Linear logistic fusion of production `turb_autocorr + turb_iqr_over_mean_aggr` with host-only `chan_rank_gap`: mean lag-10 Spearman distance minus mean adjacent distance over guarded normalized amplitude profiles. Rank distance is invariant to positive packet gain and tests frequency-selective channel-shape turnover rather than another scalar turbulence statistic

**Evidence:** The deterministic five-fold grouped fit, primary role isolation, catalog revisions, q95-shift calibration, and packet-stress seed matched the excess-path campaign above. Because that campaign had already opened CSI Sense Zero and WISDOM, both external catalogs were reused as diagnostics and are not fresh promotion evidence. Against the refitted pair, train OOF recall / FP changed `99.82% / 2.92% -> 99.85% / 2.90%`. Clean ranking score improved `28.969 -> 23.713`; discovery worst recall stayed `98.28%`, while paired / empty maximum FP improved `16.43% / 12.90% -> 15.14% / 11.61%`. Primary holdout worst recall improved `98.84% -> 99.42%`, but paired maximum FP worsened `9.29% -> 10.00%`; empty maximum FP improved `19.71% -> 19.28%`. Combined `base,drift,burst-loss` score improved `76.11 -> 68.21`, worst recall improved `97.63% -> 97.92%`, and empty maximum FP improved `24.72% -> 22.70%`, while weighted FP worsened `3.62% -> 3.71%`; under isolated base stress, score and empty maximum FP instead worsened `72.42 -> 74.19` and `23.54% -> 23.97%`. Reused CSI Sense Zero weighted / worst recall improved `91.04% / 67.55% -> 92.39% / 74.26%`, with paired / empty maximum FP `2.03% / 1.47% -> 1.92% / 1.47%`. Reused WISDOM walking recall regressed `82.95% -> 82.69%`, paired / empty maximum FP changed `3.86% / 1.72% -> 3.86% / 1.46%`, and excluded-activity recall regressed `40.98% -> 38.55%`. The exact extractor ranks the current, lagged, and previous 52-bin profiles on every packet and has no shared Python / C++ runtime implementation or measured device cost

**Decision:** Retain only as evidence that guarded ordinal channel-shape turnover is the best third physical axis found in this campaign. Do not port exact Spearman ranking; predeclare and benchmark a lower-cost ordinal or subband proxy, and require genuinely new external evidence before promotion

<a id="current-pair-classic-cross-subcarrier-ratio-triplet"></a>

### Cross-subcarrier ratios with the production Lightweight pair

**Status:** Rejected

**Formulation:** Linear logistic fusion of production `turb_autocorr + turb_iqr_over_mean_aggr` with host-only `chan_ratio_gap`: median bounded change in guarded fixed-bin log ratios at lag 10 minus lag 1. The ratios exactly cancel positive packet gain and test frequency-selective relative-amplitude motion

**Evidence:** The clean screen used the same deterministic grouped fit, role isolation, calibration, and catalog revisions as the two triplets above. Against the refitted pair, train OOF recall / FP changed `99.82% / 2.92% -> 99.75% / 2.94%`, and clean score improved `28.969 -> 25.433`, but discovery worst recall regressed `98.28% -> 96.26%`. Discovery empty maximum FP improved `12.90% -> 12.04%`; primary holdout worst recall stayed `98.84%`, while paired / empty maximum FP worsened `9.29% / 19.71% -> 10.27% / 20.14%`. Reused CSI Sense Zero weighted / worst recall improved `91.04% / 67.55% -> 93.70% / 76.35%`, but paired / empty maximum FP worsened `2.03% / 1.47% -> 2.50% / 1.61%`. Reused WISDOM walking recall improved `82.95% -> 84.50%`, while paired FP worsened `3.86% -> 4.20%`; excluded-activity recall / FP changed `40.98% / 2.97% -> 40.81% / 3.10%`. It was not advanced to packet stress because the clean primary recall and FP tails already regressed

**Decision:** Rejected. Fixed-bin ratios support the same frequency-selective physical domain, but this lag-gap statistic is less robust than rank turnover and fails the primary clean screen

<a id="ml-eight-subband-rank-gap-addition-and-substitution"></a>

### Ordinal rank turnover in the MLP

**Status:** Rejected

**Formulation:** Host-only `chan_shape_subband_rank_gap` reuses the production trajectory's eight gain-normalized Hellinger subbands and reports median guarded Spearman distance at `240 ms` minus the corresponding median at `80 ms`. Exact physical-bin lags remove packet-rate dependence; cached finalized-bin distances leave only the changing bin to compare. The campaign tested Production Subband 7F plus rank gap and the seven-input substitution of `chan_shape_excess_path` with rank gap

**Evidence:** The role-isolated campaign used seed `1584727888`, standard scaling, `fp_weight=1.75`, the `24-12` MLP, and the production `base,drift,burst-loss` augmentation with packet seeds `20260807` and `20260808`. On clean `train`, label correlation was `+0.4009`, maximum production-feature correlation was `0.4738` with aggregated IQR, and linear reconstruction from all production inputs reached `R2=0.2757`. Without augmentation, adding rank gap kept blocked OOF F1 at `98.7%`, improved worst-lineage recall `91.0% -> 94.4%`, and reduced maximum lineage FP `8.0% -> 6.0%`. With production augmentation, the baseline / eight-input addition / seven-input substitution reached blocked OOF F1 `99.0% / 99.1% / 99.2%`, worst-lineage recall `86.5% / 89.9% / 91.0%`, maximum lineage FP `1.1% / 1.2% / 1.2%`, and worst-five recall / FP `94.9% / 0.5%`, `95.3% / 0.6%`, and `95.6% / 0.5%`. The addition passed `14/14` paired replays with worst recall `95.11%`, maximum FP `0%`, and zero alarms, versus exported baseline `95.69%`, `0.14%`, and zero; it failed quiet with maximum FP `0.60%` and one alarm. The substitution improved paired worst recall / maximum FP to `95.98% / 0%`, but failed quiet with `0.98%` maximum FP and two alarms, versus the exported baseline's `0.73%` and zero alarms. Both candidates stayed exactly gain-invariant from `0.5x` to `2x`; the substitution retained `99.2%` aggregate gain-stress recall. The first 49-file clean and augmented host extractions took `3m 58.9s` and `9m 3.8s`, respectively, versus `1m 24.7s` for the canonical augmented 7F extraction; these NumPy timings are not device benchmarks. A later selection-only search evaluated seeds `1418320768`, `2015344981`, `513683510`, `831499118`, `1332852440`, `21464475`, `526852822`, `1923663856`, `133381575`, and `1870151160`. No seed was eligible (`0/10`): blocked OOF F1 ranged `99.078-99.159%`, worst-session recall `88.76-92.13%`, maximum session FP `1.16-3.43%`, selection paired worst recall `94.25-96.26%`, and paired maximum FP `0.14-0.28%`; every seed produced exactly one S3 quiet alarm, with quiet maximum FP `0.47-0.56%`, versus the exported selection baseline's `0.43%` and zero alarms. Because no seed passed selection safety, the search did not open a candidate final holdout. Cross-domain diagnostics used CV-best seed `1332852440` only as a non-promotable research point against production seed `1584727888`. Leave-one-environment-out macro recall / FP / F1 tied at `98.5% / 0.3% / 98.9%`; candidate worst-environment recall improved `97.3% -> 98.0%`, but bedroom empty FP worsened `0% -> 0.3%`, and living-room recall regressed `99.1% -> 98.5%`. Leave-one-chip-out macro recall / FP / F1 improved `98.6% / 0.6% / 98.7% -> 98.7% / 0.3% / 99.0%`; worst-chip recall improved `95.9% -> 96.6%`, C6 FP improved `1.8% -> 0.5%`, and S3 empty FP improved `2.2% -> 1.4%`, while C5 recall regressed `99.1% -> 98.4%`. The repeated S3 quiet alarm was then localized at `246.95 s`: the exported baseline already produced `10` raw hits on the same replay and reached `p=0.99992`, while the candidate produced `11`; one borderline evaluation moved `0.424 -> 0.611` and completed the four-hit runtime debounce. The alarm falls in the strongest detector-agnostic five-second evidence block of the 10-minute capture (`3.306` versus a `0.852` excursion threshold), with stable `-51` to `-49 dBm` RSSI, no sequence loss, and regular packet timing. Rank gap itself was near zero during the trigger, so this is an unverified motion-like channel event rather than evidence that rank gap fabricated a disturbance. The fixed CV-best seed was then replayed, without further seed selection, on the already opened external catalogs using current scalar inference order and unique physical recordings. On CSI Sense Zero's `8` empty, `4` idle, and `17` motion HT20/HT-LTF captures, baseline / candidate aggregate recall was `97.24% / 97.47%`, FP was `1.67% / 1.78%`, F1 was `98.12% / 98.20%`, worst-file recall was `85.41% / 85.77%`, and maximum idle-file FP was `4.38% / 5.89%`; idle alarms increased `6 -> 10`, while empty FP improved `0.113% -> 0.106%`, maximum empty-file FP improved `0.367% -> 0.293%`, and empty alarms stayed `2`. On WISDOM's diagnostic HT40/LLTF holdout, walking recall regressed `90.61% -> 89.15%`, standing FP worsened `2.02% -> 3.53%`, F1 regressed `94.05% -> 92.49%`, and standing alarms increased `1 -> 2`; empty FP improved `0.430% -> 0.344%`, with zero alarms for both

**Decision:** Rejected. The S3 alarm is not reliable rejection evidence, and ordinal subband turnover remains complementary and useful for chip transfer, but the fixed finalist does not generalize consistently: CSI Sense Zero buys only a small recall/F1 gain while worsening stationary tails, and WISDOM regresses both recall and stationary FP. Do not port or tune this exact `80/240 ms` statistic on the opened corpora; revisit only with a different predeclared formulation and new sealed evidence

<a id="ml-guarded-kendall-lag-excess-addition-and-substitution"></a>

### Guarded Kendall lag-excess in the MLP

**Status:** Historical

**Formulation:** Host-only `chan_shape_subband_kendall_lag_excess` reuses the production trajectory's eight gain-normalized Hellinger subbands. Each bin encodes the 28 pairwise subband orders, treats differences within `2%` of the profile maximum as ties, requires at least eight commonly ordered pairs, and measures the median positive excess of the `240 ms` guarded Kendall distance over the mean of its three constituent `80 ms` distances. Exact physical bins and ordinal comparisons make the statistic invariant to packet cadence and positive gain. The campaign tested Production Subband 7F plus Kendall lag-excess and the seven-input substitution of `chan_shape_excess_path`

**Evidence:** The initial role-isolated comparison fixed seed `1584727888`, standard scaling, `fp_weight=1.75`, the `24-12` MLP, and production `base,drift,burst-loss` augmentation with packet seeds `20260807` and `20260808`; it did not tune the deadband, comparable-pair floor, lags, or aggregation on any replay. On clean `train`, label correlation was `+0.4215`, maximum production-feature correlation was `0.4921` with aggregated IQR, and linear reconstruction from the production inputs reached `R2=0.3038`. The feature was exactly zero on `85.3%` of clean training windows; its IDLE q95 remained `0`, while MOTION q95 reached `0.1158`, so it acts as sparse accumulated-turnover evidence rather than a continuously active score. Baseline / eight-input addition / seven-input substitution reached blocked OOF F1 `99.0% / 99.3% / 99.2%`, worst-lineage recall `86.5% / 93.3% / 93.3%`, maximum lineage FP `1.1% / 1.2% / 2.3%`, and worst-five recall / FP `94.9% / 0.5%`, `96.2% / 0.6%`, and `96.0% / 0.7%`. All three passed `14/14` paired replays with zero alarms and the same `0.14%` maximum FP; worst paired recall was `95.69% / 96.85% / 96.28%`. All three passed nine quiet replays with zero alarms; maximum quiet FP was `0.68% / 0.47% / 0.55%`. Gain stress remained invariant from `0.5x` to `2x`, with aggregate recall `99.3% / 99.5% / 99.4%` and effectively zero FP. The first clean and augmented 49-file host extractions took `2m 58.2s` and `5m 33.3s`; these NumPy/dictionary timings are not device estimates, because a runtime design would store two 32-bit masks per trajectory bin and use XOR/popcount. A subsequent ten-fresh-seed search evaluated `13933418`, `1176635463`, `780617006`, `787593512`, `1836440888`, `2121569443`, `963407932`, `178037564`, `1070356286`, and `849022148` on only grouped `train` CV and `selection` replays. No seed met the formal robust-improvement contract: blocked OOF F1 ranged `99.1-99.3%`, worst-session recall `89.9-94.4%`, and maximum session FP `0.7-4.6%`; every candidate was rejected either for a material FP-tail regression or a quiet S3 alarm. Seed `963407932` was frozen for external diagnostics because it had no selection alarm, the best selection paired worst recall at `97.13%`, `99.3%` blocked OOF F1, `92.1%` worst-session recall, `2.3%` maximum session FP, and `0.43%` quiet maximum FP. On the reused CSI Sense Zero catalog's `17` unique motion, `4` unique idle, and `8` empty recordings, exported baseline / frozen candidate recall was `97.43% / 97.83%`, worst-file recall `85.26% / 86.63%`, stationary FP `1.82% / 2.30%`, F1 `98.16% / 98.24%`, maximum stationary-file FP `5.27% / 7.95%`, and stationary alarms `10 / 11`; empty FP was `0.127% / 0.134%`, maximum empty-file FP `0.514% / 0.587%`, and empty alarms remained `2`. On reused WISDOM HT40/LLTF, holdout walking recall improved `90.96% -> 94.23%` and F1 `94.03% -> 95.25%`, but standing FP worsened `2.43% -> 3.53%` and alarms `1 -> 3`; empty FP worsened `0.258% -> 0.344%` with zero alarms. The two excluded activities improved recall `39.40% -> 43.87%`, while stationary FP worsened `1.87% -> 2.55%` and alarms `2 -> 5`

**Decision:** Reject the tested seven-input substitution at `fp_weight=1.75`: the cross-domain recall gain is consistent, but no seed clears primary FP robustness, and both independent stationary domains regress. The eight-input addition was later promoted after fixed temporal admission and a fresh 8F seed search; see the production table and [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md). This row retains the earlier host-only campaign

<a id="classic-lag-ratio-triplet"></a>

### Lag ratio with historical Lightweight pairs

**Status:** Research

**Formulation:** `turb_autocorr + chan_freq_coh_curve_std + l1_delta_lag_ratio`

**Evidence:** Improved discovery worst recall `85.59% -> 95.68%`, but paired FP `2.28% -> 3.36%`, maximum empty FP `1.03% -> 6.52%`, and alarms `55/1 -> 79/2`

**Decision:** Requires new sealed recordings and an exact shared packet-level comparison path

<a id="classic-excess-path-triplet"></a>

### Excess path with historical Lightweight pairs

**Status:** Research

**Formulation:** `turb_autocorr + chan_freq_coh_curve_std + chan_shape_excess_path`; the third term measures normalized channel-profile path curvature in physical time

**Evidence:** Against the refitted pair, the default clean replay improved discovery worst recall `97.13% -> 97.41%` and maximum empty FP `24.21% -> 16.32%`. Under `base` packet stress it improved worst recall `94.59% -> 96.17%` and maximum empty FP `26.45% -> 12.10%`; combined packet stress improved the same metrics `80.37% -> 84.66%` and `21.51% -> 16.85%`. Feature-shift calibration exposed a sharp frontier: quantile `0.60`, strength `0.80` retained `95.98%` clean worst recall but reached only `89.25%` stressed worst recall, while quantile `0.70` reached `90.15%` stressed worst recall but reduced clean worst recall to `92.53%`. Standalone drift extraction did not complete within the five-minute operational cap, so no isolated drift metric is retained. Vacation-home `exclude` rows were diagnostic only and did not participate in ranking or fitting

**Decision:** Keep as the strongest three-feature research candidate; require new independent evidence or a different calibration family instead of further scalar tuning on this corpus

<a id="classic-offset-412-coherence-curve"></a>

### Historical offset coherence curve

**Status:** Historical

**Formulation:** Historical per-packet contrast `(C4 - C12) / (C4 + C12)`, retaining the temporal standard deviation, turbulence autocorrelation, one 90-float curve ring, and q95 calibration

**Evidence:** Against the corrected refitted offset-2/12 surrogate, clean score improved `74.826 -> 60.042`, worst recall stayed `97.13%`, low-RSSI worst recall improved `97.13% -> 97.70%`, and maximum empty FP improved `24.21% -> 20.53%`. Under `base` stress, worst recall moved `94.59% -> 94.41%` while maximum empty FP improved `26.45% -> 23.23%`. Under combined stress, score improved `108.36 -> 94.987`, worst recall improved `80.37% -> 80.98%`, maximum empty FP improved `21.51% -> 18.63%`, and holdout worst recall improved `83.48% -> 85.25%`. The replacement evaluated 48 + 32 = 80 complex pairs per packet instead of 52 + 32 = 84, a `4.8%` reduction in the coherence inner loop, with unchanged ring memory. The coefficient fit used 22 `train` pairs; the OOF-selected threshold failed sequential gates, so centered logit `1.73` was selected on train and empty-room replay. `exclude` remained diagnostic only

**Decision:** Retired from production when aggregated turbulence IQR was promoted; retained host-only for historical reproduction

<a id="economic-chan_shape_spread-approximations"></a>

### Memory and accuracy trade-offs of channel-shape spread

**Status:** Research

**Formulation:** Four replacements retain gain-free normalized channel-shape motion participation: `chan_shape_spread_ds2` keeps every second lag delta in a half-length rectangular window; `chan_shape_spread_ema_fast` and `chan_shape_spread_ema_slow` replace the 90-row delta history with per-tone exponential energy; `chan_shape_spread_subband` accumulates adjacent physical-time motion across the eight profiles already retained by the trajectory tracker

**Evidence:** On the role-isolated corpus at commit `d01fae6f`, seed `1089338155`, the production `7 -> 24 -> 12 -> 1` topology, standard scaling, `base,drift,burst-loss` augmentation, and `fp_weight=1.75` were retained. Correlation with production spread was `0.9279` for DS2, `0.9515` for fast EMA, `0.9171` for slow EMA, and `0.3810` for subband. The baseline reached `99.077%` blocked OOF F1 and `86.52%` worst-session recall. DS2 reached approximately `99.2%` OOF F1, `86.5%` / `0.6%` worst-session recall / FP, `93.70%` paired worst recall, `0%` paired FP, `0.34%` quiet FP, and zero alarms. Fast EMA reached `99.186%`, `87.64%` / `0.72%`; slow EMA reached `99.240%`, `87.64%` / `0.57%`, `92.82%` paired worst recall, `0%` paired FP, `0.38%` quiet FP, and zero alarms. Subband reached `99.160%`, `88.76%` / `1.16%`, `95.40%` paired worst recall, `0%` paired FP, `0.68%` quiet FP, and zero alarms. Baseline / DS2 / slow-EMA / subband leave-one-environment-out macro recall was `98.5%` / `98.6%` / `98.6%` / `98.5%`, macro FP was `0.1%` / `0.1%` / `0.06%` / `0.27%`, and macro F1 was `99.1%` / `99.2%` / `99.23%` / `98.95%`. On the three `exclude` pairs, all variants kept `0%` FP and zero alarms; baseline / DS2 / slow-EMA / subband worst recall was `5.56%` / `4.17%` / `5.56%` / `8.33%`, with `163` / `161` / `164` / `143` total misses. A direct C++ design estimate reduces shape-tracker state from approximately `22.1 KiB` to `11.2 KiB` for DS2, while also halving its packet work, or to `2.4 KiB` for either EMA with approximately unchanged per-packet arithmetic; subband adds almost no persistent state when both trajectory features remain active

**Decision:** The initial screen retained DS2 and slow EMA as host-only fallbacks and advanced subband to the common ten-seed comparison. Subband was later selected for an exact DCT-backed runtime export; DS2 and slow EMA remain rollback candidates if hardware or independent-room validation rejects it

<a id="economic-shape-spread-ten-seed-follow-up"></a>

### Robustness of compact channel-shape spread

**Status:** Production

**Formulation:** Paired comparison of `chan_shape_spread_ds2`, `chan_shape_spread_ema_slow`, and `chan_shape_spread_subband` against the production-spread campaign using the same ten seeds, corpus roles, topology, scaler, augmentation, and `fp_weight=1.75`; selection ranking remained sealed from holdout and `exclude`

**Evidence:** The production baseline passed `10/10` selection gates, with median blocked OOF F1 `99.024%`, median selection worst recall `92.40%`, median maximum paired FP `0%`, fixed quiet maximum FP `0.342%`, and zero alarms. DS2 passed `8/10`: median OOF F1 `99.186%`, median worst-session recall / FP `88.76%` / `1.14%`, median selection worst recall `93.69%`, median paired FP `0%`, and median quiet FP `0.342%`. Its selection winner was seed `68673049`; holdout worst recall / max FP was `97.68%` / `0.14%`, quiet FP was `0.34%`, `exclude` worst recall was `5.56%` with `156` misses versus baseline `163`, cross-environment recall / FP / F1 was `98.67%` / `0.07%` / `99.25%`, and all alarm counts were zero. Slow EMA passed `8/10`: median OOF F1 `99.226%`, median worst-session recall / FP `88.76%` / `0.72%`, median selection worst recall `92.82%`, median paired FP `0%`, and median quiet FP `0.342%`. Its winner was seed `1584727888`; holdout reached `97.68%` / `0.29%` with `0.21%` quiet FP, `exclude` reached `5.56%` with `156` misses, cross-environment reached `98.39%` / `0.05%` / `99.13%`, and all alarm counts were zero. Subband passed `4/10`: median OOF F1 `99.133%`, median worst-session recall / FP `88.76%` / `1.71%`, median selection worst recall `95.40%`, median paired FP `0.14%`, and median quiet FP `0.47%`. Its winner was also seed `1584727888`; holdout reached `97.97%` recall, `0%` paired FP, `0.73%` quiet FP, and zero alarms; `exclude` improved worst recall to `7.64%` and reduced misses to `146`, with `0%` FP and zero alarms; cross-environment reached `98.61%` recall, `0.21%` FP, and `99.06%` F1, with the FP concentrated in unseen bedroom (`0.64%`, including `0.54%` empty FP)

**Decision:** Promoted to production at seed `1584727888` after exact host, MicroPython, and C++ DCT-mode parity, a fresh run that passed every deployment gate without an override, and host resource benchmarks. Its `4/10` seed pass rate and unseen-bedroom FP remain follow-up risks for independent-room validation; DS2 and slow EMA remain host-only CPU-plus-RAM and RAM-minimum rollback candidates

<a id="subband-importance-and-compactness-follow-up"></a>

### Contribution and redundancy of subband inputs

**Status:** Research

**Formulation:** Correlation, grouped OOF SHAP over 200 balanced held-out samples, and seven leave-one-feature-out trials for the seed-`1584727888` subband model, followed by sealed gates for the only CV-safe removal

**Evidence:** `chan_shape_spread_subband` had low label correlation (`+0.1389`) and the lowest SHAP importance (`0.01440`), but it was nearly orthogonal to the other model inputs (`R2=0.0244`) and removing it failed blocked OOF F1 and worst-chip recall. `chan_shape_excess_path` had SHAP `0.02072` and correlated `0.8127` with coherent innovation; removing it was the only ablation to pass the robust CV comparison, improving OOF F1 `99.187% -> 99.268%` and worst-session recall by `3.37` points. The resulting six-feature model nevertheless reduced selection worst recall `96.26% -> 95.11%`, raised paired FP `0.28% -> 0.43%`, introduced one selection and two holdout quiet alarms, and worsened cross-environment recall / FP / F1 from `98.61%` / `0.21%` / `99.06%` to `98.19%` / `0.34%` / `98.69%`. Holdout worst recall stayed `97.97%`; `exclude` worst recall changed `7.64% -> 8.33%`, with `0%` FP and zero alarms in both models

**Decision:** Retain all seven subband-model inputs. Global SHAP alone understates the tail value of both subband spread and excess path; no feature removal survives CV, selection, quiet, and environment-transfer evidence together

<a id="expanded-corpus-capacity-and-feature-removals"></a>

### Feature ablations and model capacity

**Status:** Rejected

**Formulation:** Controlled host-only comparisons on the expanded 2026-10-04 corpus: double both hidden widths from `24-12` to `48-24` while keeping the eight inputs, then separately remove excess path, subband spread, or ZCR from the original topology. The larger model has `1,633` parameters versus `529`; each seven-input ablation has `505`. Scaling, `fp_weight=1.75`, batch size `1024`, feature jitter, and the `base,drift,burst-loss` packet recipe with seeds `20260807` and `20260808` stay fixed. The inputs remain gain-invariant. Device latency and memory were not benchmarked

**Evidence:** The catalog file `data/dataset_info.json` had SHA-256 `9373cdf9664b19d9fefe7b275e3de2dbc08a0c9cf78d654d7089c77f9cd3899a`. Training used 45 files, 23 lineage groups, and 552,746 clean rows, with 460,962 train-only augmented rows. The new C6 and ESP32 pairs were in `train`, the new C3 and C5 hobby-room pairs were in `selection`, and the low-RSSI S3 bedroom pair was in `train`. Three-fold lineage-grouped CV scored 5,551 blocked windows. Only selection replays were used for candidate gates; no holdout was opened and no model was exported. Width comparisons used the two already diagnosed seeds `984322884` and `1510974389`; the three removals used the former seed. The grouped out-of-fold SHAP refresh used 400 balanced held-out samples, with a separate fitting-fold background, at seed `984322884`. Mean absolute SHAP shares were aggregated IQR `30.8%`, autocorrelation `21.7%`, coherent innovation `15.3%`, L1 lag ratio `13.4%`, ZCR `7.5%`, Kendall lag excess `7.2%`, excess path `2.1%`, and subband spread `2.0%`. On clean training rows, autocorrelation and ZCR had `r=-0.9305`, while coherent innovation and excess path had `r=0.8133`; reconstruction from the other seven inputs reached `R2=0.8757` for ZCR and `0.7036` for excess path. Spread remained nearly independent (`R2=0.0224`), despite its small global SHAP share

| Model | Seed | OOF F1 | Worst-lineage recall / FP | C5 hobby-room recall, normal / 70% | Quiet alarms, normal / 70% |
| --- | --- | --- | --- | --- | --- |
| Eight inputs, `24-12` | `984322884` | `98.881%` | `77.01% / 0.62%` | `93.39% / 91.53%` | `2 / 0` |
| Eight inputs, `48-24` | `984322884` | `98.908%` | `77.01% / 0.62%` | `92.24% / 91.10%` | `2 / 1` |
| Eight inputs, `24-12` | `1510974389` | `98.909%` | `77.01% / 0.63%` | `92.53% / 91.95%` | `1 / 0` |
| Eight inputs, `48-24` | `1510974389` | `98.853%` | `77.01% / 0.63%` | `92.24% / 91.95%` | `2 / 2` |
| Remove excess path | `984322884` | `98.824%` | `74.71% / 0.62%` | `91.09% / 89.83%` | `1 / 0` |
| Remove subband spread | `984322884` | `98.712%` | `72.41% / 1.57%` | `87.36% / 85.59%` | `0 / 0` |
| Remove ZCR | `984322884` | `98.796%` | `75.86% / 0.64%` | `92.82% / 91.95%` | `2 / 1` |

The worst-lineage recall remained the new ESP32 hobby-room training pair in every variant. The quiet alarms occurred on the S3 living-room empty replay. Removing spread eliminated those alarms in this seed, but lost `6.03` points of normal C5 recall and worsened the CV recall and FP tails. Removing ZCR slightly improved thinned C5 recall, but regressed normal recall, OOF F1, and occupancy quiet safety. The larger model did not improve the C5 blind intervals on either seed and added occupancy quiet alarms on both

**Smaller networks:** A read of the exported weights (seed `1199541507`) found three nearly identical first-layer units and a second layer that acts as a two-state quiet/motion switch, so the network looked oversized. Smaller networks were then fitted on the 2026-10-06 corpus (catalog SHA-256 `ce84ae576cb6cc902d518f30cd30dfcb7b3981cbfb9e814ab6875c3e033876a2`, 61 training files, 34 lineage groups, 745,333 clean rows, and 611,354 train-only augmented rows) with the same scaling, FP weight, batch size, and full augmentation. Three-fold lineage-grouped CV scored 7,484 blocked windows at model seeds `20260518` to `20260522`. The table gives medians over the five seeds; no holdout was opened and no model was exported.

| Hidden layers | Parameters | Worst-session FP | Worst-5 session FP | Worst-session recall | OOF F1 |
| --- | --- | --- | --- | --- | --- |
| `24-12` | `529` | `2.5%` | `1.3%` | `81.6%` | `98.6%` |
| `16-8` | `289` | `4.3%` | `1.8%` | `80.5%` | `98.5%` |
| `12-6` | `193` | `4.3%` | `1.8%` | `82.8%` | `98.5%` |
| `16` | `161` | `5.5%` | `2.2%` | `80.5%` | `98.4%` |
| `8` | `81` | `5.5%` | `2.3%` | `79.3%` | `98.4%` |

`24-12` had the lower worst-session FP on all five seeds against `16-8` and on four of five against `12-6`. At seed `1199541507`, `16-8` also failed the selection per-recording non-regression check on the C3 hobby-room pair at 70% occupancy (`223` versus `226` of `228` evaluations). On out-of-fold windows at the same seed, the threshold still trades FP for recall on the hardest sessions, and the fitted temperature is only about `1.5`, so post-hoc calibration was not added. Redundant-looking weights do not mean the capacity can be removed: the hard quiet sessions need it during training.

**Decision:** Retain all eight features and the `24-12` topology. Low global SHAP and high correlation do not establish harmful redundancy; none of these removals improves the full comparison. The width experiments provide no evidence that increasing capacity alone solves the current failures, and smaller networks raise worst-session FP, without ruling out every possible architecture or fitting recipe. Continue research on independent C5 training coverage and complementary motion evidence instead of launching a wider seed search over these rejected variants

<a id="completed-corpus-subband-spread-removal"></a>

### Contribution of subband spread

**Status:** Rejected

**Formulation:** Repeat the removal of `chan_shape_spread_subband` after the October 6 training captures, retaining the other seven gain-invariant inputs, the `24-12` topology, `log1p_standard`, FP weight `1.75`, batch size `1024`, and full `base,drift,burst-loss` augmentation. This removes the existing spatial-spread evidence without changing the definitions of the retained features. The host-only experiment used model seed `1199541507`, fixed packet-augmentation seeds `20260807` and `20260808`, and timing policy `keep`; no runtime extractor was changed.

**Evidence:** Catalog SHA-256 `308b6cffc83df412f8565cde12d1d620f43a842dcad35a0da1793b421d127020`, 62 training files, 35 lineage groups, 756,749 clean rows, and 621,111 train-only augmented rows. Three-fold lineage-grouped CV and the 21 selection files (eight pairs and five quiet recordings) were evaluated; this experiment did not open holdout. Compared with the eight-input control retrained on the same corpus and seed, removal reduced OOF F1 `98.846% -> 98.415%`, worst-session recall `82.76% -> 80.46%`, and worst-chip recall `94.51% -> 93.06%`, while worst-session FP rose `1.26% -> 2.82%`. Selection normal / occupancy-70% quiet alarms fell `2 / 1 -> 1 / 0`, but paired motion misses rose `24 / 22 -> 25 / 30`; occupancy maximum paired FP rose `0% -> 0.17%`. Occupancy worst recall fell `97.42% -> 95.61%`. Against the independently frozen exported model, the ablation failed normal C3 recall and occupancy C3, ESP32, and S3 recall non-regression checks. Current-corpus SHAP and redundancy were not recomputed; the earlier low-importance, low-redundancy result is historical evidence, not a measurement of this corpus. Device cost was not benchmarked.

**Decision:** Retain subband spread. Its removal again reduces quiet alarms by sacrificing motion sensitivity and grouped generalization. The exported model and dataset roles remain unchanged.

<a id="expanded-corpus-hampel-and-event-persistence"></a>

### Interaction with Hampel and event persistence

**Status:** Research

**Formulation:** Two separate host-only diagnostics with frozen model weights. First, replay the current eight inputs with Hampel disabled or with its threshold changed from `5` to `3` or `7`, retaining the seven-sample window and disabled low-pass. Hampel acts on the normal and aggregated turbulence streams and both L1 lag streams; the channel-shape features retain their existing path. Second, keep the production features and probability threshold `0.5`, and compare runtime motion-on hit counts `4`, `6`, and `8` with motion-off counts `3` and `5`. The evaluation cadence remains `250 ms`, and unavailable evaluations hold the previous state. Neither experiment changes the feature definitions or their gain invariance

**Evidence:** The frozen catalog SHA-256 was `a5c8673f120e2bf8988dae5b8ebffa4ec0930ddbda18580a30fe623fc7ee5920`. Training used 55 files, 30 lineage groups, 675,748 clean rows, and 548,658 train-only augmented rows. Reconstructing seed `772689826` with the production `24-12` topology, `log1p_standard`, FP weight `1.75`, and the standard augmentation recipe exactly reproduced all four selection gates of the completed ten-seed search. Blocked OOF F1 was `98.463%`, worst-lineage recall was `77.01%`, and worst-lineage FP was `5.52%`. The reconstruction and diagnostics did not open holdout or export runtime artifacts

| Motion-on / motion-off hits | C5 effective recall, normal / 70% | All quiet alarms, normal / 70% | All stationary alarms, normal / 70% |
| --- | --- | --- | --- |
| `4 / 3` (production) | `94.54% / 93.22%` | `2 / 1` | `0 / 1` |
| `4 / 4` | `96.26% / 95.34%` | `2 / 1` | `0 / 1` |
| `4 / 5` | `97.70% / 95.76%` | `2 / 1` | `0 / 1` |
| `6 / 3` | `92.24% / 90.68%` | `0 / 0` | `0 / 0` |
| `6 / 5` | `96.55% / 94.07%` | `0 / 0` | `0 / 0` |
| `8 / 3` | `89.94% / 88.14%` | `0 / 0` | `0 / 0` |
| `8 / 5` | `95.40% / 92.37%` | `0 / 0` | `0 / 0` |

At `4 / 3`, the normal C5 replay has three post-acquisition interruptions lasting `1.526`, `1.011`, and `1.269 s`; the old S3 empty replay produces two effective alarms. At `6 / 5`, only one normal C5 interruption remains (`1.536 s`), but the occupancy-70% C5 replay still has a `6.453 s` interruption, including intervals without a ready evaluation. The maximum initial acquisition time from the first valid motion tick increases from `1.303` to `1.817 s` in normal selection and from `2.051` to `3.581 s` under thinning. These continuous-motion recordings do not establish true onset latency, sensitivity to brief movement, or motion-off latency

**Interpretation:** Hampel and hit persistence trade false alarms against missed brief motion and slower acquisition. The tested settings do not show that retuning Hampel fixes the feature blind spots. Keep production Hampel and the `4 / 3` policy until labeled transitions and brief movements are available.

<a id="expanded-corpus-c5-role-swap"></a>

### Corpus dependence of feature conclusions

**Interpretation:** A feature comparison needs a fixed corpus, split, recipe, and baseline. Moving a hard lineage from selection to training changes both what the model learns and what selection measures, so a better score after the move says more about coverage than about any feature.

**Limit:** The holdout has been inspected during development, and the known weak-link vacation-home failures sit outside the reserved corpus. A role swap or seed search cannot turn this into an independent test. Claims about new rooms need fresh measurements of a frozen model; the [training guide](ML_TRAINING.md#dataset-roles) owns the split policy.

<a id="six-feature-subband-ten-seed-follow-up"></a>

### Joint removal of spread and excess path

**Status:** Rejected

**Formulation:** Fresh search over the same ten seeds used by the production-spread and seven-feature subband campaigns, removing only `chan_shape_excess_path`; ranking used CV and selection, while holdout, `exclude`, and cross-environment remained sealed until choosing the winner

**Evidence:** No seed passed every selection safety gate (`0/10` versus `4/10` for seven-feature subband): every trial produced one quiet alarm, quiet maximum FP ranged `0.56-0.60%`, median selection worst recall was `95.11%`, and median paired maximum FP was `0.36%`. Seed `68673049` ranked first with `99.187%` OOF F1, `92.13%` worst-session recall, `2.29%` worst-session FP, `95.98%` selection worst recall, `0.14%` paired FP, and one quiet alarm. On holdout it reached `98.55%` worst recall, `0.14%` paired FP, `0.98%` quiet FP, and two quiet alarms. On `exclude` it reached `8.33%` worst recall with `141` motion misses, `0%` paired FP, and one quiet alarm. Cross-environment recall / FP / F1 was `98.30%` / `0.30%` / `98.80%`. For comparison, the current baseline at its selected seed `1089338155` reached `98.67%` / `0.08%` / `99.23%`, and the seven-feature subband winner `1584727888` reached `98.61%` / `0.21%` / `99.06%`

**Decision:** Rejected. Seed selection improves the six-feature model over its initial seed on selection and holdout recall, but does not remove its systematic quiet alarms or environment-transfer regression. Retain `chan_shape_excess_path` in the subband candidate

<a id="high-accuracy-fit-recipe"></a>

### Effect of input compression on feature distributions

**Status:** Production

**Formulation:** Changes to how the production Subband 8F model is fitted, each measured against the exported recipe. `log1p_standard` replaces each non-negative input whose training skewness exceeds 1 with `log1p(x / std(x))` before z-scoring; on the current train matrix it selects aggregated IQR, L1 lag ratio, coherent innovation, excess path, and Kendall lag-excess. The transform is monotone and scale-free on inputs that are already gain-invariant, and the runtimes apply it from the exported `ML_FEATURE_LOG_SCALE`. The other variants were per-epoch reshuffling of mini-batches, early stopping on one held-out lineage per chip with at least three lineages instead of a random 10% row split, a three-member seed ensemble exported as one block-diagonal MLP, and a standardized input clamp at the `0.1%` / `99.9%` (and `0.01%` / `99.99%`) quantiles of the clean fitting rows, folded into an extra ReLU layer

**Evidence:** Train and selection roles of dataset revision `sha256:1e6557968eb395ebf4ba61ff906ab304f8958417a11a96682ad5a93fd813da74`, `--augment`, `fp_weight=1.75`, the `24-12` MLP, seeds `656446646`, `1001`, `2002`, `3003`, and `4004`, and selection gates only; values are medians over the seeds. The exported recipe reached blocked OOF F1 `98.8%`, worst-session recall / FP `86.6%` / `3.7%`, worst-five FP `1.2%`, worst-chip FP `1.0%`, selection paired worst recall `97.70%` with maximum FP `0.14%`, quiet maximum FP `0.13%`, occupancy-70% paired worst recall `94.46%`, and zero alarms. Reshuffling alone was neutral (`98.9%`, `85.4%` / `4.3%`, `97.70%`, `0.13%`, `94.10%`). Adding `log1p` reached OOF F1 `99.0%` and worst-session recall / FP `89.0%` / `1.7%`, improving recall by `2.5-6.1` points and halving worst-session FP on every seed, with worst-five FP `0.6%`, worst-chip FP `0.5%`, paired worst recall `98.28%` at `0.14%` maximum FP, quiet maximum FP `0.21%`, occupancy-70% worst recall `93.73%`, and zero alarms; on the diagnostic `exclude` vacation-home pairs (three seeds) recall was `99.1%` / `19.0%` versus `98.8%` / `18.2%`. Lineage early stopping ended near epoch 4 instead of about 50: worst-session recall rose to `87.8-90.9%`, but quiet maximum FP rose to about `0.5%` with one alarm on most seeds, paired worst recall fell to about `95%`, and the `exclude` blind-spot recall fell to `13%`. The ensemble left the gates unchanged (paired worst recall `97.41%`), did not improve CV (worst-session recall `85.4%`), and only narrowed the seed spread. The clamp raised paired maximum FP to `0.29%` and lowered occupancy-70% worst recall to `93.0%` (`92.6%` at `0.01%`), so extreme motion-side values carry evidence on thinned streams. A historical low-RSSI ESP32 holdout pair reached only `33.05%` recall with the baseline and `34.48%` with the candidate; that pair was later excluded. This is a domain limitation, not evidence that normalization restored generalization.

**Decision:** Promoted `log1p` input compression with per-epoch reshuffling at seed `656446646`. Keep early stopping on the random row split: overlapping windows make it a convergence check, and the replay gates favor converged models. Reject lineage early stopping, seed ensembles, and the input clamp in the tested forms; their code is not retained

### `gesture_random_kernel_ppv`

**Status:** Planned

**Formulation:** Gesture-only bank of fixed, mean-centered random temporal kernels with lengths 7, 9, and 11 and multiscale dilation, applied to guarded per-subcarrier windows after mean and L2 normalization; each response contributes its zero-bias proportion of positive values, followed by robust aggregation across subcarriers for `wave`, `clap`, and `other_motion` classification

**Evidence:** Planned from the ROCKET and LiteHAR notes in [ROCKET: Exceptionally Fast and Accurate Time Series Classification Using Random Convolutional Kernels](LITERATURE.md#rocket-exceptionally-fast-and-accurate-time-series-classification-using-random-convolutional-kernels), with gesture-task context from complementary amplitude and phase, CSI-F, Wi-Limb, and the NTU gesture report in [Device-Free Wireless Sensing for Gesture Recognition Based on Complementary CSI Amplitude and Phase](LITERATURE.md#device-free-wireless-sensing-for-gesture-recognition-based-on-complementary-csi-amplitude-and-phase); no ESPectre corpus, redundancy result, or measured accuracy exists. Mean and L2 normalization plus zero-bias thresholding makes positive-gain scaling cancel analytically, but near-zero windows, cadence sensitivity, and incremental value over simple temporal baselines remain untested

**Decision:** Keep host-only under `tools/` with `--no-export` after the high-rate path is stable; require a gesture-specific corpus and grouped validation across people, rooms, orientations, devices, and sessions before kernel selection, runtime-cost analysis, or Python/C++ parity work

### Trusted profile-scale correction

**Status:** Deferred

**Formulation:** Recover magnitude-domain information using a measured per-packet CSI gain

**Evidence:** Unavailable: current callbacks and captures expose acquisition configuration, RSSI, and noise floor, but no selected per-packet scale. The hardware-gain error model and correction motivation are catalogued in [Optimal Preprocessing of WiFi CSI for Sensing Applications](LITERATURE.md#optimal-preprocessing-of-wifi-csi-for-sensing-applications)

**Decision:** Revisit only if a supported SDK and protocol expose the measured value consistently across chips

### ESP32-S3 power steps and HT20 link variation

**Decision.** Keep HT20 processing unchanged. A fourfold step in total CSI power can occur without a [smoothing transition](#ht40-smoothing-transitions). It cannot identify the per-packet gain, explain missing packets, or establish that the AP used beamforming.

**Two measurements.** Within each recording, compare consecutive packets with contiguous sequence numbers and gaps of at most 50 ms. Count upward steps when the ratio of new to old CSI power is between 3 and 5. A common amplitude gain of two would quadruple power and leave the shape unchanged. Measure shape separately as the L2 distance between consecutive 56-tone magnitude vectors, each divided by its own L2 norm. This cancels a common packet gain but preserves changes in relative amplitudes.

**Historical evidence.** The two HT20 V8 captures in [issue 203](https://github.com/francescopace/espectre/issues/203) contained 1,631 upward steps in 10,641 pairs (15.33%). The median ratios were 3.999 and 3.985. RSSI changed by at most 1 dB in 98.1% of the steps. Only 15 steps exceeded the HT40 shape threshold, and none of those passed its quietness check. V8 lacks the smoothing flag. Across 106 other overnight S3 recordings, 528,179 of 3,169,419 pairs (16.66%) met the power criterion, with individual recordings ranging from 5.87% to 23.96%.

The same criterion counted 10,757/95,336 pairs in historical empty-room S3 captures, 6,794/69,876 during static presence, and 4,773/34,909 during movement. The step alone cannot label room state. For comparison, separate C5 V9 checks found 23/649,100 such steps on a direct HT20 link and none in 14,773 HT20 or 1,286,772 HT40 AP pairs. None coincided with a smoothing change. These counts use the power test's own eligible pairs.

**V9 check.** One stationary S3 receiver recorded two associated unicast links at a target of 100 packets/s on the same 2.4 GHz channel. Both used HT20 HT-LTF without STBC and had no sequence loss. Changing the AP also changed the propagation path and MCS. The scheduled cues did not describe actual motion. Neither session has reliable movement labels.

| Link | Duration | Packets | Upward power steps | Steps at a steady smoothing flag | Median shape distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stronger, −43 dBm | 424 s | 40,999 | 125/40,868 (0.31%) | 124/125 | 0.03006 |
| Weaker, −68 dBm | 120 s | 11,534 | 1,339/11,505 (11.64%) | 1,339/1,339 | 0.3930 |

The weaker link kept a low flag throughout. The roughly 13-fold difference in median shape distance persisted without the fourfold steps. Excluding three seconds on either side of detector activity also left the medians nearly unchanged (0.03007 and 0.3940). The power steps are consistent with per-packet scaling. Common gain alone cannot explain this shape variation, and the two links do not isolate the effect of RSSI.

**Motion replay.** A causal Python replay used the original Wi-Fi timestamps, `half_slot`, the admitted packet's I/Q and RSSI, and continuous history across chunks. It admitted 37,571 and 10,102 packets, respectively. High Accuracy used threshold 0.5. Lightweight calibrated independently on each link. Both used the 250 ms policy with four hits to turn on and three to turn off. This was an exploratory comparison of complete recordings without a training split or random sampling.

| Detector and link | Above threshold / ready evaluations, first 120 s | Confirmed episodes, full recording | Total time on |
| --- | ---: | ---: | ---: |
| High Accuracy, stronger | 9/386 (2.33%) | 1 | 0.78 s |
| High Accuracy, weaker | 55/440 (12.50%) | 1 | 2.88 s |
| Lightweight, stronger | 17/345 (4.93%) | 3 | 2.81 s |
| Lightweight, weaker | 1/396 (0.25%) | 0 | 0 s |

On the weaker link, six unevaluable updates prolonged the High Accuracy episode. Lightweight ended with a threshold of 0.87450 there versus 0.09501 on the stronger link. Fewer activations could reflect reduced sensitivity. Repeat both links with a verified empty room and independently timed gestures before estimating false alarms or missed motion.

### Narrowband micro-motion energy

**Status:** Deferred

**Formulation:** Sub-Hz spectral concentration for breathing-related or occupancy micro-motion. `tools/analyze_stationary_presence.py` divides each packet's 56-bin live amplitude profile by its L2 norm, so the unrecorded per-packet gain cancels. It averages the profiles into 10 Hz bins on the device clock, cuts 60 s windows every 10 s, and removes a linear trend per tone. Three window features follow: `breath_band_fraction` is the largest share of 0.05-5 Hz power that falls in the 0.13-0.6 Hz breathing band, over the top three principal components; `breath_peak_concentration` keeps only the band peak and its two neighbours; and `micro_motion_energy` is the median per-tone standard deviation. Host-only

**Evidence:** SA-WiSense, Home Presence, heart-rate sensing, and RF-DS provide the task context catalogued in [SA-WiSense: A Blind-Spot-Free Respiration Sensing Framework for Single-Antenna Wi-Fi Devices](LITERATURE.md#sa-wisense-a-blind-spot-free-respiration-sensing-framework-for-single-antenna-wi-fi-devices), not validation on ESPectre data. Two probes on ESPectre data followed.

- **Unpaired probe, 2026-10-25.** Its script was not retained. It measured breathing-band concentration of the top amplitude components in 60 s windows at 10 Hz. Window AUC was `0.62` overall and below `0.5` on C5 and C6. Only 8 of 50 presence files exceeded the empty-window q95. The strongest files showed plausible rates of 10-16 breaths per minute. Phase stayed at noise level, except a few tones on the strongest files.
- **Catalog mode of the retained tool.** Over 18 empty and 47 presence files with admitted roles, pooled window AUC is `0.63` for both breathing features and `0.60` for `micro_motion_energy`. Per chip, `breath_band_fraction` ranges from `0.42` on C6 and `0.49` on ESP32 to `0.79` on C3 and S3; C5 reaches `0.62` here. Sessions in this pool are hours to days apart, so it measures session state as much as presence.
- **Paired probe, 2026-10-30.** Only two admitted pairs have an empty capture and a still-presence capture from the same session: S3 in the hobby room, 24 min apart, and ESP32 in the living room, 57 min apart. Each has 120 s empty and 180 s presence, so 2 and 3 independent windows. AUC scores presence above empty. False presence is the share of empty windows at or above the presence median, and missed presence the share of presence windows at or below the empty median. Presence drift is the undirected AUC between the two halves of the presence capture. None depends on a threshold.

| Pair | Feature | AUC | False presence | Missed presence | Presence drift |
| --- | --- | --- | --- | --- | --- |
| S3 hobby room | `breath_band_fraction` | `0.93` | `0.00` | `0.00` | `0.75` |
| S3 hobby room | `breath_peak_concentration` | `0.82` | `0.14` | `0.08` | `0.62` |
| S3 hobby room | `micro_motion_energy` | `1.00` | `0.00` | `0.00` | `1.00` |
| ESP32 living room | `breath_band_fraction` | `0.75` | `0.14` | `0.23` | `0.58` |
| ESP32 living room | `breath_peak_concentration` | `0.75` | `0.00` | `0.23` | `0.67` |
| ESP32 living room | `micro_motion_energy` | `1.00` | `0.00` | `0.00` | `0.67` |

The worst pair is ESP32 for both breathing features. With 30 s windows, its AUC falls to `0.62` and `0.51`. `micro_motion_energy` separates both pairs completely, yet the two halves of the S3 presence capture separate just as well. The two excluded C3 weak-link sessions, each with empty and presence 9 min apart, give it AUC `0.00` and `1.00`: the same feature flips direction from one session to the next. It tracks session state, not presence

**Decision:** Not decidable from current data. The only feature that separates the usable pairs completely also separates the halves of one capture and flips direction across sessions, and the breathing features are weak on the worst pair. Before continuing or stopping R0, collect sessions that run empty, still presence, and empty again, about 10 min per phase, in at least two rooms, on two chips, and over one weak link. Then rerun `analyze_stationary_presence.py` on them

### Relative phase for stationary presence

**Status:** Host-only research, 2026-12-12. [The phase experiment](../tools/analyze_presence_phase.py) tests whether the relative phase of two tones stays stable and whether slow oscillations persist more strongly with a still person present. It borrows the complex-ratio idea from [SA-WiSense](LITERATURE.md#sa-wisense-a-blind-spot-free-respiration-sensing-framework-for-single-antenna-wi-fi-devices). It uses exhaustive pair selection on HT20, without the paper's genetic search, 40 MHz capture, or synchronized respiratory reference.

**Signal quality.** Form all 1,540 pairs within the 56 live tones, with the higher frequency as numerator. The packet ratio cancels common gain and rotation. Reject clipped, zero, and weak tones below 10% of the packet RMS. For slope correction, remove the phase ramp estimated from the summed adjacent-tone conjugate products, skipping the DC gap. This can remove propagation changes along with timing errors. Average unit phasors in 100 ms bins on the device clock. The table gives the median absolute wrapped phase step between consecutive bins, first within each recording, then across admitted recordings. A smaller step measures stability, without establishing accuracy or sensitivity.

| Chip | Empty / still recordings | Raw | Relative | Relative after slope correction |
| --- | ---: | ---: | ---: | ---: |
| C5 | 2 / 10 | 89.86° | 3.35° | 0.74° |
| C6 | 4 / 9 | 89.64° | 3.41° | 0.76° |
| S3 | 7 / 10 | 90.31° | 0.63° | 0.62° |
| C3 | 3 / 10 | 89.15° | 0.77° | 0.82° |
| ESP32 | 2 / 8 | 90.04° | 1.47° | 1.56° |

**Selection and controls.** Detrend each stream and apply a Hann taper. Within 1/6–0.5 Hz, select the largest single-bin fraction of non-DC, sub-Nyquist power. For adaptive fusion, select eight slope-corrected complex ratios whose fractions sum highest at one frequency. Weight each real and imaginary component by its conjugate coefficient at that frequency divided by its total spectral power. Freeze the streams, frequency, and weights for the next block. Score the fraction at the frozen frequency. Compare with independently weighted magnitudes of those same eight ratios at that frequency, and with selection repeated after a joint time permutation within each block (seed `20261212`, width, and recording hash). The amplitude PCA control reuses the [R0 band fraction](#narrowband-micro-motion-energy) on the scored blocks. Synthetic controls recovered a phase-only 0.25 Hz oscillation and suppressed a periodic linear ramp that produced a false peak in plain ratios.

**Presence evidence.** The 2.4 GHz catalog has 18 empty and 47 still recordings across train, selection, and previously inspected holdout roles. Five excluded C3 files stay outside these results. There is no model fit, threshold tuning, or sealed test. All 2,860 block transfers across the 70 files and four widths yielded scores for every arm. Scoring blocks do not overlap, but each becomes the next selection block. The primary 30 s AUC counts how often a still block scores above an empty block, with ties worth half. Only S3 and ESP32 have an admitted same-device, same-room pair within one hour. Each contributes three empty and five still scores.

| Comparison | Relative phase | Corrected phase | Adaptive fusion | Matched magnitudes | Shuffled fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESP32 living room, 57 min apart | 0.33 | 0.00 | 0.00 | 0.53 | 0.33 |
| S3 hobby room, 24 min apart | 0.33 | 0.80 | 0.87 | 1.00 | 0.53 |
| C5 hobby room, 35 h apart | 0.54 | 0.66 | 0.26 | 0.19 | 0.66 |
| C5 hobby room, 32 h apart | 0.67 | 0.38 | 0.14 | 0.25 | 0.36 |

Worst paired fusion AUC at 10, 20, 30, and 60 s was 0.37, 0.55, 0.00, and 0.00. At 60 s only one empty and two still scores remain per pair. Across the 65 admitted recording medians, fusion and matched magnitudes have Spearman correlation 0.56. On the two excluded weak-link C3 pairs, 30 s fusion AUC reversed from 0.07 to 0.80.

**C5 persistence.** The selected corrected-phase peak contains 7.19% of the power during selection and 0.64% at the same frequency in the next 30 s (median over transfers within each recording, then over recordings). Stable relative phase alone does not establish a persistent oscillation.

**C5 limitation.** Comparing recording medians across the entire C5 catalog gives corrected-phase AUC 0.90. All eight July positives came from a second device on channel 8 with no empty controls. Restricting that comparison to the four October recordings on one device and channel 4 gives AUC 0.50. One October empty file is from a different room. The two same-room comparisons in the table share the remaining 19 empty scores, with five still scores each. Comparing the second half of that empty file with the first gives corrected-phase AUC 0.69, excluding the transfer across the midpoint. This is as large as either apparent presence effect.

**Decision.** Keep the phase diagnostics for controlled acquisitions. The current evidence does not justify a phase-based presence detector. Repeat the empty, still, empty protocol above, keep link geometry fixed, and include a synchronized reference before attributing periodicity to breathing. Evaluate 5 GHz VHT20 separately from HT20 and from the sender's LLTF acknowledgments.

#### Motion features for stationary presence

The [phase probe](../tools/analyze_presence_phase.py) with `--motion-features` replays the [phase steps](#relative-phase-steps-for-motion) and [coherence features](#relative-phase-coherence-for-motion) on the same HT20 captures. The 2026-12-12 follow-up reproduced all 28,600 original scores across 2,860 block transfers. It used the same role exclusions and previously inspected recordings, with no training or threshold selection.

The tracker uses the original device timestamps and all recorded packets. Each one-second window spans ten closed 100 ms bins. A block needs at least two packets in 80% of its bins. The direct score is the median across disjoint seconds. For spectra, sample the one-second feature every 100 ms and omit the first nine values in each block to avoid carrying data across its boundary. Detrend, taper, and zero-pad to the original frequency grid. The peak score measures the fraction of power at the frequency selected in the preceding block. The band control averages those fractions across all frequencies from 1/6 to 0.5 Hz, without selecting a peak.

**30 s results.** AUC uses the same direction throughout, with higher values indicating presence. The first two columns are the only admitted pairs within an hour. Each has three empty and five still blocks. The C5 columns share a single later empty recording and are cross-session checks.

| Score | S3, 24 min | ESP32, 57 min | C5, 32 h | C5, 35 h |
| --- | ---: | ---: | ---: | ---: |
| Amplitude micro-motion energy | 1.00 | 1.00 | 0.00 | 0.01 |
| Median phase step | 0.67 | 0.80 | 0.00 | 0.15 |
| Normalized phase step | 0.07 | 1.00 | 0.77 | 0.53 |
| Spatial coherence | 0.13 | 0.40 | 0.74 | 0.67 |
| Split consistency | 0.07 | 0.80 | 0.73 | 0.18 |
| Spatial coherence × positive split consistency | 0.13 | 0.80 | 0.82 | 0.32 |
| Temporal coherence | 0.07 | 0.80 | 0.35 | 0.64 |
| Phase–amplitude correlation | 0.60 | 0.80 | 0.24 | 0.24 |
| Previous peak of phase–amplitude correlation | 0.73 | 0.60 | 0.55 | 0.63 |
| Band mean of phase–amplitude correlation | 0.80 | 0.73 | 0.55 | 0.61 |

**Controls.** The most promising diagnostic was the slow variation of the correlation between relative phase changes and normalized amplitude changes. Its band mean outperformed its selected peak on both paired captures. The worst paired band AUC at 10, 20, 30, and 60 s was 0.59, 0.55, 0.73, and 0.00. The 60 s comparison has only one empty and two still scores per pair. Comparing the second half of the C5 empty file against the first yielded 0.47 for the band mean and 0.62 for direct spatial coherence.

An exploratory check included all 15 admitted empty/still combinations within 48 hours on the same device, in the same room, and on the same channel. They shared ten empty files. The correlation band mean exceeded AUC 0.50 on 13 comparisons, with median 0.64 and minimum 0.20. The two excluded C3 pairs scored 0.40 and 0.53 separately. Comparing several features and windows on the same recordings limits the evidence.

**Gain and decision.** On the four October C5 captures, independent log-uniform gains from 0.25 to 4 per packet (seed `20261212`) changed the 30 s scores by less than `1e-12` in float64. After rounding and clipping the scaled I/Q samples to int8, the C5 band AUCs fell to 0.52 and 0.54. Keep the band mean as a diagnostic for repeated empty, still, empty sessions with fixed geometry. The results do not establish respiratory sensing or justify a presence detector.

#### Empty-room calibration for stationary presence

**Decision.** Test profile distance and micro-motion energy together on fixed links with an independent empty recording after exit. A person can change the relative strength of reflected paths while standing still. A change in the link can produce the same effect. The 2026-12-12 host experiments found no reliable cross-chip classifier or portable threshold. No weights were exported.

**Without a room reference.** Combine the three [amplitude features](#narrowband-micro-motion-energy) with the seven motion features above and their seven band means. All 497 disjoint 30 s windows from the same 65 recordings count here, including each first window because these scores need no preceding peak. The 14 motion inputs reproduced the earlier values exactly on all 432 shared windows. A packet-wise gain sweep from 0.25 to 4 on four BUET windows changed the 17 inputs and normalized profiles by less than `1e-12` in float64. This check excludes quantization and clipping.

For each chip, fit on other chips from the 34 training files only (seven empty and 27 still). Balance classes and give each recording equal weight within its class. Compare standardized logistic regression (`C=0.25`) with 256 Extra Trees (depth four, minimum leaf size four). Use seed `20261212`. The augmented fits split weight equally between clean data and the two training-only packet views (seeds `20260807` and `20260808`), with the project’s normalized feature jitter. Scores below are directional AUCs on the 15 same-device, same-room, same-channel comparisons within 48 hours. They share ten empty files and include previously inspected holdouts.

| Inputs | Median, clean | Median, augmented | Worst, augmented | C5, 32 h / 35 h, augmented |
| --- | ---: | ---: | ---: | ---: |
| Amplitude | 0.50 | 0.50 | 0.00 | 0.17 / 0.17 |
| Phase excluding amplitude coupling | 0.49 | 0.51 | 0.25 | 0.67 / 0.40 |
| Amplitude band fraction, energy, and coupling band mean | 0.50 | 0.52 | 0.00 | 0.29 / 0.20 |
| All 17, logistic regression | 0.50 | 0.46 | 0.04 | 0.52 / 0.46 |
| All 17, Extra Trees | 0.43 | 0.50 | 0.09 | 0.52 / 0.59 |

**With a room reference.** Normalize each packet’s vector of tone magnitudes to unit L2 norm, average within time bins, and take each tone’s median over 30 s. Measure Euclidean distance from the component-wise median of known empty profiles on that link. Energy measures variation around a linear trend within the window. Distance instead measures a sustained change in channel shape.

On the [BUET dataset](https://github.com/Tahmid-Mahmud-Fahim/esp32-based-presence-and-motion-detection-using-wifi-csi), average the two simultaneous receivers’ probabilities per session. Use the first 30 s at 10 Hz. The augmented amplitude model trained on ESPectre ranked the 27 sessions at AUC 0.91 but called eight of nine empty sessions occupied at threshold 0.5. For a local fit, reserve two of five training empties as references. Fit each receiver on the other three empties and six static poses of S01. Validation (S02) and test (S03) each have six still and two empty sessions. With augmentation, distance plus the three amplitude inputs classified all eight sessions correctly in each split for all ten reference choices. Mean test balanced accuracy across those choices was 0.80 without distance, 0.95 with distance and all 17 inputs, and 1.00 with distance and amplitude alone. The latter fell to 0.79 on the second receiver alone. Reference choices reuse the same sessions.

**After exit.** [OpenCSI](https://zenodo.org/records/19861032) provides four episodes with a single subject. Use the first 120 s of each empty interval before entry for the reference. Score five empty, five seated, and three post-exit windows from the annotations, excluding movement and allowing at least five seconds around transitions. Bursty arrivals left zero of 224 directed links with sufficient coverage at 10 Hz. Requiring at least 80% occupied bins in every block retained 73 links at 2 Hz and 191 at 1 Hz. At 1 Hz omit respiratory spectra and refit the augmented BUET models using only distance and energy. Average the 20 source models across receivers and reference choices, then classify each link at 0.5. Spearman correlation between distance and energy ranged from 0.20 to 0.73 across trials.

The archive matched the publisher’s MD5. All four compressed streams lacked a final Zstandard marker. Decoded records ended on complete lines and covered every evaluation interval. The C6 trial mixed layouts, so the analysis excluded 57 packets with 52 tones and retained the 256-tone layout.

| Trial | Complete links | Single-link balanced accuracy, median / worst | Majority vote, false alarms before | Still detected | False alarms after |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, C6 | 52 | 0.81 / 0.50 | 0/5 | 5/5 | 0/3 |
| A, S3 | 46 | 0.94 / 0.50 | 0/5 | 5/5 | 0/3 |
| B, S3′ | 51 | 1.00 / 0.50 | 0/5 | 5/5 | 0/3 |
| C, C3 | 42 | 0.71 / 0.48 | 0/5 | 5/5 | 3/3 |

Only 67 of 191 individual links classified all 13 windows correctly. Links observe the same events. On C3, median single-link distance AUC fell from 1.00 against pre-entry empty windows to 0.60 against post-exit windows. Energy retained 1.00 against the latter. At 2 Hz, adding both amplitude spectra still left one of three post-exit false alarms on C3, and no C6 link qualified.

**Independent empty controls.** Applied to ESPectre with a 60 s reference, the 1 Hz BUET model separated all 15 comparisons when the remaining empty windows came from the reference file. C5 detected 12/12 still windows with 0/18 false positives on the one shared empty file, recorded 32–35 hours later. Distance alone also gave AUC 1.00. When the two C6 bedroom empties exchanged reference and test roles, all 40 empty windows triggered presence. Their median RSSIs differed by 17 dB. The same test on deduplicated [CSI Sense Zero](https://github.com/winwinashwin/CSI-Sense-Zero/releases/tag/dataset%2Fv1.0) files flagged 60/60 empty windows on day one and 7/18 evaluations on day three. Day two had only one empty file. Here “empty” refers to the line of sight. These controls show why calibration and evaluation need separate captures with unchanged geometry.

#### Updating the empty reference and detecting exit

The host replay reused the augmented BUET classifiers, seed, gain normalization, and four inspected OpenCSI episodes above. All decisions used trailing samples. No new labeled session was available.

**Reference drift.** Moving the empty reference 10% toward each observed profile after scoring every 30 s reduced still detections from 90/90 to 70/90 on the 15 ESPectre comparisons. C5 fell from 12/12 to 9/12. The two comparisons within one hour fell from 12/12 to 5/12. Updating only at a score of 0.5 or below preserved all 90 detections. On the independent C6 empty captures, false alarms were 40/40 with a fixed or guarded reference and 27/40 with unconditional updates. Each file started independently. The C5 reference was recorded later. Do not let a prolonged still presence become the empty reference.

**Motion evidence.** High Accuracy produced no debounced alarms in 24,259 ready evaluations across the ten ESPectre empty and 15 still files. It detected movement in both C5 motion controls. Requiring a motion event before admitting presence missed every already occupied start. The local files contain no continuous entry and exit sequence. On OpenCSI, none of 224 links reached the production sampler's minimum coverage. The following motion cue is experimental.

**Exit check.** Replay all intervals including transitions at 1 Hz. Every five seconds, score the trailing 30 s against the initial 120 s reference. A motion cue is a jump between two consecutive observed one-second profiles larger than the largest Euclidean jump during calibration. After a cue during an already positive run of at least 30 s, suppress that link's positive vote while both conditions hold. There has been no cue for 30 s, and energy is at or below the maximum of the four calibration blocks. A negative model score resets the check. Keep a strict majority of the original votes and require at least one of those votes to survive this check.

**Results.** Match the previous 13 windows to the nearest five-second tick. One C3 link lost coverage, leaving 190. Enumerate both directions on one physical path or one direction on each of three paths between three nodes. Average rates within each trial, then equally across trials. Combinations share the same four episodes.

| Topology | Rule | Still recall | False positives before entry | False positives after exit | Worst balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| 79 reciprocal pairs | Both positive | 85.1% | 12.8% | 28.5% | 42.5% |
| 79 reciprocal pairs | Both positive with exit check | 80.6% | 12.4% | 14.2% | 31.3% |
| 1,115 three-node combinations | Majority | 95.1% | 12.8% | 31.4% | 46.3% |
| 1,115 three-node combinations | Majority with exit check | 94.2% | 12.8% | 19.7% | 28.8% |

**Decision.** Repeat the three-path comparison on synchronized C5 captures before considering deployment. Post-exit false positives fell in every episode but remained at 34.1% on C3. The worst configuration regressed. Include a still person who moves and then sits back down, an actual exit, an occupied start, and a separate empty control. This tests whether the cue distinguishes exit from a brief change of posture.

#### Dual-band C5 presence and bounded reference updates

**Capture quality.** The first 2.4 GHz empty trial (C1) lost 112 consecutive packets out of 6,000, leaving a 1.13 s gap. We excluded it before analysis and publication. C2–C4 are the three retained empty trials on that band.

**Scope.** Two ESP32-C5 boards yielded 14 Wi-Fi Raw captures at 100 packets/s in `session-01` of the [ESPectre presence dataset](https://huggingface.co/datasets/espectre-dev/presence/tree/7fe4b5cbd73f8e5cdb7508586bbe76ec3328b0c7). The trials include spontaneous and paced breathing. Each trial starts independently. Host analyses L2-normalized each packet’s amplitudes to cancel common gain. The 38 disjoint 30 s windows include just two from the single occupied 2.4 GHz capture. No post-exit control was available.

**Spectral concentration.** Pool detrended, Hann-windowed power from eight evenly spaced tones at 2 Hz. The largest share of 8–36 cycles/min power in three adjacent bins measures periodicity. At a threshold of 0.5, all seven tone offsets detected 16/16 occupied windows with 0/22 false alarms. Across 65 historical captures, median scores detected only 2–3 of 47 occupied files. The first offset gave 7/216 false windows and worst-pair AUC 0.00.

**Transfer.** We compared 132 tabular variants and three spectral CNNs trained on ten 5 GHz and 34 historical training captures. Only training used augmentation (packet seeds 20260807 and 20260808, model seed 20261212, and five consecutive seeds for neural models). On 31 previously inspected selection and holdout files, Extra Trees reached file AUC 0.764 with five amplitude inputs, 0.759 with five mixed amplitude and phase inputs, and 0.614 with all 23. The five amplitude inputs were breathing-band power fraction, peak concentration, micro-motion energy, pooled spectral power fraction, and three-bin concentration. The first model detected 7/20 occupied files with 1/11 false positives at a median score of 0.5. Worst-pair AUC was 0.00. The best CNN reached file AUC 0.618. Formal redundancy against production features remains unmeasured.

**Local calibration.** A separate Extra Trees fit used the five amplitude inputs on historical training files excluding the test receiver. Scaling each input by the training empty median divided by the local first-minute empty median raised mean and worst window AUC across 15 pairs from 0.540 and 0.00 to 0.760 and 0.25. False alarms fell from 21 to 4 per 100 empty windows, but detections fell from 23 to 16 per 90 occupied windows. Only three pairs had the empty recording first. The remaining windows of each empty file served as controls.

**Bounded adaptation.** At 2 Hz, use a 60 s empty template for C5 and CSI Sense Zero or 120 s for OpenCSI. Two further empty 30 s windows set thresholds at 1.25 times each maximum. Require a profile change and either excess micro-motion energy or a respiratory peak. Among 18 deterministic policies, `bounded_pair` updates after two consecutive negative windows with both activity cues at or below threshold. The update smooths the profile and two-window activity maxima with a 60 s half-life. Profile displacement cannot exceed the maximum empty distance observed during calibration. Activity thresholds stay within ±10% of their initial values. Decisions precede updates. Insufficient coverage freezes the reference.

| 2 Hz replay, 30 s windows | Fixed | Unconditional, 60 s half-life | Bounded |
| --- | ---: | ---: | ---: |
| C5 detections / 14 | 14 | 9 | 14 |
| C5 false alarms / 14 | 0 | 0 | 0 |
| CSI Sense Zero detections / 62 | 62 | 24 | 62 |
| CSI Sense Zero false alarms / 59 | 4 | 2 | 1 |
| OpenCSI detections / 365 | 279 | 155 | 275 |
| OpenCSI false alarms after exit / 219 | 31 | 30 | 26 |

**Limits.** C5 retained one reference per band across files. Both CSI Sense Zero templates gave identical detection counts on the same 15- and 16-minute recordings. OpenCSI counts pool 73 directed links observing three episodes. Bounded updates raised worst-link balanced accuracy from 0.417 to 0.500, but 22 links still triggered after exit. Across six update offsets spaced 5 s apart, the bounded rule still updated on 36–49 valid windows during seated occupancy. The number of post-exit false alarms ranged from 26 to 30.

**Spiking readout.** A separate logistic readout of 24 fixed leaky integrate-and-fire neurons reached mean balanced accuracy 0.782 versus 0.795 for event counts across three held-out episodes (5% training dropout, seeds 20260807 and 20260808), and both triggered on all 59 windows from separate empty files in CSI Sense Zero.

**Decision.** Keep bounded updates and the fixed control host-side. Both flagged all 20 empty C6 windows after a 19-day gap. Validate long occupancy, posture changes, actual exits, and independent empty captures on unchanged links.

#### Profile distance and spiking models on the first C5 night

**Split.** This offline study used one 5 GHz link on channel 48. It combined ten C5 trials from `session-01` with 69 files from the continuously occupied `session-06`. We trained on seated trials E–H and one empty trial, alternating B3 and B4 as the held-out empty file. We kept seated A and supine I for separate checks. Of 674 disjoint 30 s night windows, the first 339 entered training, 36 separated training from testing, and the final 299 served as the same test in both rotations. The 73 quiet windows had no motion alarm on a replay of the same CSI.

**Calibrated distance.** L2-normalize the 56 active amplitudes per packet to remove common gain and average at 2 Hz. Measure the Euclidean distance from each window's median profile to the bounded reference above. B1 initializes the reference and the maximum distance on B2 sets the scale (60 s each). A logistic regression used only the log of the scaled distance. Across both rotations and three training sets (day alone, day plus all 339 early windows, or day plus the 154 quiet ones), fitted thresholds ranged from 11.21 to 13.34 times the B2 scale. The largest held-out empty distance was 2.67 and the smallest late-night distance was 38.51.

**Alternatives.** We trained a leaky integrate-and-fire network with surrogate gradients (`sg_lif`) and a logistic readout of a fixed recurrent bank (`rec_carry`). Masking three absolute distance indicators in `sg_change` left other inputs dependent on calibration. Only `tone_rz` in the table needed no empty reference. It linearly detrended each tone and fed the signs of the first three temporal principal components in both polarities to Izhikevich resonators with a logistic readout. Its classifier still learned from the same room.

| Day plus early night | Night hits, B3 held out | Night hits, B4 held out | Quiet hits, B3 then B4 | False positives on B3 | False positives on B4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distance alone | 299/299 | 299/299 | 73/73, 73/73 | 0/2 | 0/10 |
| Bounded distance with activity confirmation | 296/299 | 296/299 | 72/73, 72/73 | 0/2 | 0/10 |
| `sg_lif` and `rec_carry`, each | 299/299 | 299/299 | 73/73, 73/73 | 0/2 | 0/10 |
| `sg_change` | 298/299 | 299/299 | 72/73, 73/73 | 0/2 | 1/10 |
| `tone_rz` | 287/299 | 289/299 | 73/73, 73/73 | 0/2 | 2/10 |

We balanced class weights and used two additional training views with 5% event dropout (seeds 20261231 and 20261232) for event models. The table gives medians for the trainable spiking networks over seeds 20261220–20261224. Only `sg_change` varied in night detections, from 298 to 299 with B3 held out. With either rotation, `tone_rz` detected all four supine windows and one of two earlier seated windows. Distance detected all six even with daytime training alone.

**Decision.** Keep distance as a calibrated control. The more complex models showed no advantage on this link. The distance may reflect a changed propagation path throughout the night. One previously inspected room, two short empty controls, and no recorded exit to an empty room leave transfer and release time unresolved. A quiet window provides no independent evidence of breathing.

#### Reusing Lightweight inputs for stationary presence

**Host experiment.** Keep the fixed empty-room reference and the distance plus activity rule above. Average the inputs every 500 ms, then score disjoint 30 s windows. A uses the direct spatial coefficient of variation after the default Hampel filter. B adds the corresponding filtered coefficient from five-bin neighborhoods. C and D retain the 12 direct or 12 locally averaged amplitudes, respectively, and L2-normalize each packet. These ratios and profiles cancel common gain. A and B compress the channel shape to one or two values. No fitting, augmentation, or random seed enters the scores.

**Spectrum.** Detrend each channel, apply a Hann taper, and measure the strongest 0.13–0.6 Hz bin and its in-band neighbors relative to power at 0.05 Hz and above. SVD takes the largest concentration among up to three components. Pooling sums power across signals before locating the peak. With one signal the two methods agree. Recalibrate on the same empty controls for each input and method.

| Input | Float32 history | C5 quiet detections / 246 | C5 false positives / 14 | Historical detections / 18 | Historical false positives / 144 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · direct turbulence | 240 B | 244 / 244 | 0 / 0 | 13 / 13 | 31 / 31 |
| B · both turbulence streams | 480 B | 246 / 246 | 0 / 0 | 15 / 14 | 26 / 28 |
| C · direct amplitudes | 2,880 B | 244 / 246 | 0 / 1 | 7 / 8 | 28 / 18 |
| D · neighborhood amplitudes | 2,880 B | 246 / 246 | 1 / 1 | 11 / 12 | 32 / 35 |
| Reference · 56 tones | 13,440 B | 242 / 246 | 0 / 1 | 5 / 6 | 28 / 17 |

Each cell gives **SVD / pooled** counts. C5 uses the 100 pps temporal sampler with half-slot spacing. B1 and B2 calibrate 5 GHz, C2 and C3 calibrate 2.4 GHz. All methods detected all 14 occupied windows in D through I. The 14 empty controls are B3, B4, and C4. The overnight subset uses windows with neither motion nor unknown evaluations in a conservative two-detector replay. The room remained occupied throughout. It provides no last-person exit test. The history sizes exclude scratch space, calibration, and the motion detector.

Historical replays use all available packets. Only three occupied recordings followed a matching empty capture on the same device, room, and channel within 48 hours. The empty controls come from nine files after their own 120 s calibrations. In the worst empty file for each method, pooled B triggered in 10/16 windows and pooled C in 8/16. Both triggered in 20/20 empty windows when reusing a C6 reference after 19 days. Rotating three earlier 5 GHz calibration pairs on the same B4 control gave 0–2/10 false positives for pooled B and 0/10 for pooled C.

**Decision.** Compare B for memory-constrained operation and C for lower empty-room activity on independent sessions. Both remain host-side. Test reference drift and actual exits before considering a runtime implementation.

#### Stationary presence without an empty-room reference

The [amplitude check](ALGORITHMS.md#amplitude-evidence-and-display) tracks the fractions of total amplitude carried by the first and last four of the 12 five-bin neighborhood averages. Both motion profiles already compute those averages. Packet gain cancels in the fractions, and the middle fraction follows from the other two. The pair preserves shifts between opposite ends of the channel that the coefficient of variation (CV) can miss. Three additional contrasts can reveal changes that cancel within a share. The detector compares slow variation with alternating-packet noise. It needs no reference session, startup learning, or trained weights.

**Amplitude shares and spectral confirmation.** In `session-07`, the C5 alternated between channel 40 (5 GHz, VHT20) and channel 3 (2.4 GHz, HT20) in an occupied bedroom. The External receiver used a Wi-Fi Raw peer at 100 pps with half-slot admission. The comparison also includes the previous occupied night (`session-06`) and the daytime trials (`session-01`). The last column adds the adaptive check to the spectrally confirmed shares. Counts are positive decisions on complete 30-second windows every five seconds. Preserve continuity across files and restart on gaps or band changes.

| Recording | CV pair | Shares | Shares with spectral check | With `now_power` |
| --- | ---: | ---: | ---: | ---: |
| Occupied, channel 40 | 1,479/1,912 | 1,912/1,912 | 1,908/1,912 | 1,911/1,912 |
| Occupied, channel 3 | 1,071/1,653 | 1,213/1,653 | 1,094/1,653 | 1,222/1,653 |
| Previous occupied night, channel 48 | 4,038/4,038 | 4,038/4,038 | 4,030/4,038 | 4,031/4,038 |
| Seated and supine trials A and D–I, channels 3 and 48 | 54/54 | 54/54 | 54/54 | 54/54 |
| Empty B1–B4, channel 48 | 0/72 | 0/72 | 0/72 | 0/72 |
| Empty C2–C4, channel 3 | 6/18 | 13/18 | 0/18 | 0/18 |
| Two October empty controls, channel 4 | 58/132 | 53/132 | 0/132 | 0/132 |

On channel 40 the CV pair fell from 710/711 positive decisions in the second block to 287/711 in the third. The shares with spectral confirmation recovered 707/711 in the third block, reducing the longest run of misses from 415 to 10 seconds. On channel 3, the worst block reached only 259/711 (36.4%), with 725 seconds of consecutive misses. In the final short block the count fell from 150/231 with the CV pair to 138/231 with spectral confirmation.

**Adaptive contrasts.** The Python replay of `now_power` used 12,515 decisions across 53 segments, including the C5 recordings above and historical controls. It fitted a direction from three gain-invariant contrasts on each completed window. On channel 3, it kept every primary detection and recovered 128 more. The three blocks rose to 346/711, 699/711, and 177/231. The longest run of misses fell from 725 to 215 seconds. Excluding isolated positive updates retrospectively changed those gaps to 825 and 595 seconds. Among 1,291 updates with no motion alarm in the preceding 120 seconds, detections rose from 817 to 919. The High Accuracy replay used the same CSI, so this subset cannot establish stillness.

Starting fresh on 67 disjoint two-minute excerpts of channel 3, the adaptive check raised detections at 30 seconds from 43 to 47. At least one detection occurred by 60 seconds in 53 excerpts, up from 47, and by 120 seconds in 61, up from 53. These simulated starts exclude radio setup.

**Cost and alternatives.** The three contrasts add 1,440 bytes of float32 signal and noise history to the primary pair's 960 bytes. Two contrasts recovered 124 decisions on channel 3 but left an 825-second gap after removing isolated positives. A four-group spectral eigensolver fitted five seconds earlier recovered 146, including 124 of the 128 recovered by `now_power`. Adding 60- and 120-second windows to that solver recovered only 16 more. The matching empty recordings in this replay provided 59.5 seconds of usable CSI each, too little to evaluate longer windows.

An eight-feature logistic regression trained with each room held out in turn reached 1,242/1,653 on channel 3. Requiring two consecutive model positives in addition to retaining the primary detections still produced 76/638 positive updates on empty C5 and S3 controls, versus 14/638 with either the primary or adaptive rule. A four-unit neural network under the same test produced 238–263/638 across seeds 42–46. The bedroom fold had only five occupied and three empty training recordings from other rooms.

**Limits.** Both the primary and adaptive rules missed five of ten historical C5 static recordings entirely. The simultaneous S3 recording used a different link to the access point. Its detections rose from 183 to only 225 of 3,610. Across three packet offsets (0, 173, and 387 ms), replaying full input, 10% and 30% random loss, and a 100 ms gap each second yielded 9/2,664 empty C5 positives with either rule. These repeats are correlated. The longest occupied gap reached 1,610 seconds with either rule. Random loss used seed 20261221 plus the offset index and the sum of character codes in the recording key.

**Earlier stationary detector parity.** Lightweight and High Accuracy supplied identical full profiles for 6,148,071 admitted CSI packets across 53 segments. The SDK, Python reference, and independent FFT replay agreed on all 12,515 verdicts and both peak readings. Across 77,046 valid half-second samples, the original and filtered C++ waveforms matched Python within 0.000012 and 0.000007 respectively on the ±1 scale. The pair-only API reproduced all 12,515 primary decisions. The earlier host build used 2,536 bytes for `PresenceDetector`, up from 1,040 bytes. These measurements apply to the standalone stationary algorithm.

**Waveform continuity with the primary pair.** Across 967 switches between consecutive valid samples, count a jump when the displayed value changes by more than 0.5 on the ±1 scale and continuing the previous share would have changed it by less than 0.12. This measures a display artifact using the same recording. No independent breathing reference was available.

| Polarity rule at a switch | Original trace jumps | Filtered trace jumps |
| --- | ---: | ---: |
| Keep the incoming share's sign | 214 | 133 |
| Align using all 30 seconds | 35 | 23 |
| Align using the latest five seconds | 31 | 18 |

The [five-second rule](ALGORITHMS.md#experimental-stationary-presence) reversed polarity at 873 switches. In the third channel 40 block, filtered jumps fell from 28 to zero across 133 switches. The worst remaining segment was the first stretch of the previous night on channel 48, with 9 filtered jumps across 194 switches, down from 25. The correction preserves both sample magnitudes, all scores, verdicts, and both rate estimates. The comparison used the same recordings to choose and evaluate the window.

**Decision.** Retain spectral confirmation and the `now_power` projection as inputs to [Clocked](#clocked-occupancy-comparison). The projection can recover weak signals using the same 30-second history. Fitting and scoring on the same window can also select noise. The nominal rule comparisons used no random seed or held-out split. The thresholds and methods were explored on the same recordings. B1–B4 and C2–C4 provide only 12 and three disjoint windows, respectively. This replay predates the empty-room controls in `session-02` through `session-05` and included no empty recording on channel 40. These results neither isolate the effect of frequency nor validate the detector on independent links.

**Earlier CV baseline and display tests.** The original replay used 79 C5 recordings on channel 48 (5 GHz, VHT20, 100 pps) with half-slot admission. The set comprises 10 daytime trials from `session-01` and 69 overnight recordings from `session-06`. The replay advanced the clock to each daytime recording's nominal end, adding one final decision per file compared with stopping at the last packet above. The Python and C++ implementations agreed on 4,168 decisions and on the reported spectral peaks.

| Recording | Observed result |
| --- | --- |
| Empty B1–B4 | 0 positive decisions out of 76 in about eight minutes |
| Seated A and supine I | 26 positive decisions out of 26 |
| Occupied night, including motion | 4,038 positive decisions out of 4,038. At least one peak in 2,715 updates, two in 103 |
| Paced breathing | The dominant peak matched the 12 or 18 cycles/min cue in six disjoint 30-second windows |

**Display filter.** Four full paced phases remained after the initial 30-second warm-up. The first 12 cycles/min phase of both seated trials fell within warm-up. On each available 30-second trace, remove a linear trend, apply a Hann window, and measure the share of non-DC power outside 8–36 cycles/min. Compared with the unfiltered display trace, a causal Butterworth filter with two second-order sections reduced that share from 54.91% to 2.64% on E at 18 cycles/min, 4.59% to 0.74% on F at 18, 27.95% to 2.71% on I at 12, and 28.59% to 3.55% on I at 18. The median fell from 28.27% to 2.67%. Both traces kept the dominant peak at the cue in all four phases. A single section left more out-of-band power (median 6.09%). Three sections reduced it to 1.97% with a larger phase shift at 12 cycles/min. Two sections balance suppression, phase shift, and cost for display.

The same replay produced 40,852 positive half-second samples. The C++ and Python filtered outputs differed by less than 0.000006 on the ±1 scale. The display filter leaves the score, verdict, and rate selection unchanged. These results measure signal conditioning on a single link.

**Delayed phase experiment.** Centered Hann projections over 10, 15, and 20 seconds yielded 95th-percentile phase step errors of 10.80°, 7.15°, and 5.22° on the night replay. This measures continuity between successive half-second samples at the same rate and on the same profile, after subtracting the expected phase advance. The most stable trace required a 10-second delay. At a minimum fit of 0.2, it yielded 120 traces in 222 eligible half-second bins of E, F, and I. Of these samples, 105 matched the guided frequency.

We kept the latest waveform and removed the delayed projection and spectrum export. Replaying all 42,453 updates preserved the verdicts, candidate rates, and both waveform samples exactly within each implementation. The median positive Direct payload fell from 533 to 113 bytes. The detector occupied 1,040 bytes in the host build, down from 1,152.

The guided rates are cues without an independent respiration measurement. Two peaks were uncommon with two occupants and also occurred with one occupant. The room was occupied throughout the night. Neither the number of people nor the delay after the last person leaves can be inferred from these data. Test occupied cold starts, long empty controls, interference, room changes, and actual exits on independent hardware before promotion.

#### Weak motion and breathing-like periodicity

The [Python replay](../tools/analyze_presence_motion.py) separates evidence of periodicity from evidence of activity. This comparison used the 241 excluded `breathing` recordings available on 2026-12-22, now `session-01` through `session-07` on Hugging Face. They comprise 162 C5 and 79 S3 recordings. The two occupied nights are `session-06` and `session-07`. The 13,325 nominal decisions use the same 30 seconds of trailing history, five-second stride, and per-packet amplitude ratios as the reference detector. No empty-room reference or fitting is required. The rules are exploratory and were chosen after inspecting the same recordings. There is no independent test room or respiratory trace.

- **Periodicity.** For a reference detection, require over two thirds of the spectral power in 8–36 cycles/minute and either a concentrated peak or repetition. A concentrated peak carries at least 22% of total power and at least 35% together with its two neighbors. Repetition means a normalized inner product of at least 0.30 between the overlapping detrended signals one dominant period apart, rounded to the nearest 0.5 s. Use the same amplitude pair or adaptive projection that produced the decision. On channel 3, peak concentration alone retained 958 occupied night updates and repetition alone retained 911. Their union retained 971.
- **Keep strong.** Accept periodicity or a score above 8. This preserves strong activity as evidence of occupancy without calling it breathing.
- **Weak motion candidate.** For a nonperiodic score above 4 and at most 8, compare the energy of successive 0.5 s differences with that of the corresponding alternating-packet noise differences. Require a ratio above 2. The lower score limit is the geometric mean of the detector thresholds. This flag is separate from the reference verdict. A window can also remain unclassified.

| C5 recording | Updates | Reference | Periodic | Keep strong | Weak motion candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walking downstairs, microwave off | 18 | 3 | 0 | 0 | 15 |
| Standing still downstairs | 18 | 0 | 0 | 0 | 0 |
| Seated and supine, channels 3 and 48 | 54 | 54 | 49 | 54 | 0 |
| Empty bedroom at lunch, channel 3 | 409 | 89 | 5 | 76 | 119 |
| Empty bedroom during appliance trial, channel 3 | 234 | 7 | 0 | 6 | 3 |
| Occupied night, channel 3 | 1,653 | 1,222 | 971 | 1,183 | 21 |
| Occupied night, channel 40 | 1,912 | 1,911 | 1,188 | 1,907 | 3 |
| Occupied night, channel 48 | 4,038 | 4,031 | 2,641 | 4,029 | 9 |

**Controls and limits.** In `session-04`, the bedroom was empty while the operator walked in the kitchen below for 120 s and then stood still for 120 s. The first packet approximates the shared Play cue. Six updates from the stop cue to the first complete still window were scored separately. Across 20 starts spaced 250 ms apart, the weak motion rule flagged 14–18 walking updates and zero still updates. These are overlapping replays of one walk. The simultaneous S3 link to the access point flagged no walking updates. The C5 peer link and S3 link differ in both geometry and radio format.

The score interval alone flagged 17 walking updates and 5/18 earlier empty channel 3 controls. The difference check reduced these to 15 and 2, respectively. Both remaining control flags came from C2. At lunch the operator reported moving, but individual movements and microwave use have no verified timestamps. Counts in empty bedrooms measure the response of the detector to that environment. They cannot establish where motion occurred.

**Decision.** Keep the rules in Python. In the weakest occupied channel 3 block, requiring periodicity reduced 346/711 detections to 288/711 and lengthened the longest miss from 215 to 280 s. Keeping strong activity recovered 332/711 but retained 76 of the 89 lunchtime positives. The paced breathing trial E retained only 3/6 periodic updates. These trade-offs do not support replacing the detector or reporting a respiratory rate for every active window. Multiplying each packet by an independent log-uniform gain from 0.25 to 4 before feature extraction left all candidate decisions unchanged on the seven still trials and two guided kitchen links (seed `20261222`, float64, no clipping).

#### Frozen C5 occupancy candidate

The [frozen Python prototype](../tools/lib/frozen_presence.py) `c5-presence-20261222` estimates occupancy without an empty-room reference. It runs only in the [offline replay](../tools/README.md#frozen-c5-replay). The first decision requires 30 s of usable CSI. Updates follow every 5 s. Preserve continuity between consecutive files on the same link. Restart at device clock discontinuities, gaps of at least one second, and block changes.

**Reproduction.** The development results below use `session-01` through `session-07`. Run the [frozen C5 replay](../tools/README.md#frozen-c5-replay) separately with `--frozen-c5 --session-id session-08` for the later occupied night (106 C5 recordings, 6,242 updates). That night provides no empty-room control. The Parquet export preserves packet values and order. File paths and input hashes changed with the export. The replay checks all 8,729 development and 6,242 validation updates against decision hashes derived from the original NPZ traces with the public session IDs.

The candidate builds on the periodicity and weak motion definitions above. It accepts weak motion with support from at least three periodic decisions in the preceding 24 updates or a High Accuracy movement state overlapping the last 120 s. A score above 16 can support an energy decision above 8 for 60 s. During the first minute the original energy threshold applies. Support histories use the original observations, so accepted weak votes cannot extend themselves.

For spatial evidence, normalize the 56 active amplitudes by the packet L2 norm, average in 500 ms bins, and subtract each tone's mean over the 60 bins. This cancels common packet gain. For unsupported, nonperiodic scores above 16 on 2.4 GHz after the first minute, require either adjacent-tone agreement of at least 0.85 or a maximum bin L2 displacement of at least 0.05. Agreement is the sum of products of adjacent centered amplitudes divided by total centered energy, excluding the gap across DC. A rejected peak cannot refresh the 60 s history. Applying the same spatial test on 5 GHz lost occupied votes.

After the first minute, a new unsupported activation must also pass the entry checks. They use the spatial RMS displacement and the current and preceding 11 decisions' mean peak fraction, recurrence, and step ratio. The spectral checks require sufficient change relative to the alternating-packet noise estimate. A separate check addresses unreliable peaks at the lower band edge. The [parameter values and comparisons](../tools/lib/frozen_presence.py) are fixed. The checks use no future window and cannot interrupt an accepted run of positive votes.

**Development evidence.** The seven sessions contain 162 excluded C5 recordings from one bedroom at 100 target packets/s and 20 MHz. The replay uses the nominal time origin once per continuous run. The two nights were occupied throughout, with unlabelled movements. The controls include movement in the kitchen while the bedroom was empty. These figures measure presence in the bedroom. There was no independent respiratory trace. The rules are deterministic and were selected on this corpus. There was no model fit, augmentation, or random seed for the nominal replay.

| Recording group | Updates | Reference detector | Before entry checks | Frozen candidate |
| --- | ---: | ---: | ---: | ---: |
| First night, channel 48 | 4,038 | 4,031 | 4,038 | 4,038 |
| Second night, channel 40 | 1,912 | 1,911 | 1,911 | 1,911 |
| Second night, channel 3 | 1,653 | 1,222 | 1,240 | 1,240 |
| Seated and supine | 54 | 54 | 54 | 54 |
| Empty bedroom, 2.4 GHz | 703 | 99 | 35 | 18 |
| Empty bedroom, 5 GHz | 369 | 10 | 6 | 0 |

Empty-room positives fell from 41/1,072 to 18/1,072. Episodes fell from 23 to six, with a longest duration of 35 s. All 13 isolated positive updates disappeared while all 15 isolated night positives remained. The remaining positives comprised 16/409 at lunch on channel 3 and 2/42 during the guided kitchen trial. The weakest occupied block, `c5022g`, retained only 355/711 updates with a longest miss of 215 s. The entry checks did not recover this blind spot.

**Limits and decision.** A first version lost a night update at a 1.375 s start offset. The final change protects weak signals near the noise floor. Three further 2.4 GHz starts at 0.41, 2.71, and 4.76 s lost no previous night positives but left five, seven, and two isolated false positives respectively. These starts reuse the same recordings. Raising the peak-fraction cutoff from 0.10 to 0.11 lost five occupied updates across the sensitivity checks. There were no eligible weak 5 GHz night onsets to validate that branch. Keep this as an experimental candidate. Evaluate subsequent sessions separately with unchanged parameters, including an independently confirmed empty control before drawing conclusions about false alarms.

#### Clocked occupancy comparison

The [Native C5 detector](ALGORITHMS.md#experimental-stationary-presence) and its [Python reference](../tools/README.md#clocked-c5-replay) implement B/BOTH with Clocked from the [cross-review](review/2026-12-22-presence-cross-review.md#experiment-contract). The question is whether a link can retain evidence of a quiet occupant while rejecting motion outside the room. Clocked and the earlier weak-motion candidate have separate histories, entry rules, and decision hashes.

**Signal and clock.** Use the C5 receiver at 100 target packets/s. Normalize the 12 neighborhood amplitudes by their sum and the 56 active amplitudes by their L2 norm per packet. Add three cosine projections of the normalized amplitudes and the real and imaginary parts of a phase closure. The closure cancels common phase after removal of the adjacent-tone slope. Normalization cancels a common positive gain before clipping and quantization. Pair each of the 17 means with noise estimated from alternating admissions in the same 500 ms interval. Require at least ten admissions and a closing sample. Keep the 5 s grid across missing input and ordinary file boundaries. A missing interval clears history. Motion can still supply ON independently.

**Decision.** The replay uses High Accuracy. Native takes the debounced motion state from the active motion profile. A motion vote establishes presence at the next five-second boundary. At 2.4 GHz, both nonmotion entry paths require a spectral line or agreement between the two halves of the 30 s window. Once active, repeated evidence can renew occupancy and a similar profile can prolong it. Each link starts cold, without an empty baseline, fitting, or a random seed. A positive decision can precede the first 30 s window, including through motion or the small-change path at 5 GHz. OFF requires 60 consecutive valid bins, a ready motion evaluation, and a usable noise estimate from the primary shares or an accepted adaptive contrast. Clocked computes that evidence directly. Without enough evidence for either verdict, the result stays unknown.

| Historical C5 replay, including startup | Files | Ticks | ON | OFF | Unknown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Empty bedroom, walk downstairs, `session-04` | 1 | 47 | 23 | 19 | 5 |
| Empty bedroom, appliance controls, `session-05` | 4 | 239 | 0 | 234 | 5 |
| Occupied night, both bands, `session-08` | 106 | 6,287 | 6,244 | 20 | 23 |

**Interpretation.** The Parquet replay matched all 6,573 historical decisions. After dropping the first five ticks of each of the nine night blocks, Clocked was ON for 2,812/2,832 updates at 2.4 GHz and 3,410/3,410 at 5 GHz. The weakest block, `c5082g`, missed ten consecutive updates (50 s). The night had no empty control. It cannot establish specificity, identify breathing, or measure release after the last occupant leaves.

**Motion controls.** Across those 6,242 mature updates in `session-08`, holding ON for less than 60 s or 300 s after a motion alert gave 2,189 or 4,089 positives, respectively. Clocked gave 6,222, the stationary reference 6,072, and the frozen weak-motion candidate 6,107. Clocked gained 134 updates and lost 19 against that candidate. After at least 300 s without a motion flag, Clocked retained 1,992/1,992 and the weak candidate 1,969/1,992. On seven short seated or supine trials Clocked retained only 50/54 versus 54/54 for both alternatives. These checks distinguish Clocked from a short timer. Motion and occupancy come from the same radio link, and an always-ON rule would also cover the entire night.

**Cold starts and renewal.** Removing explicit motion priority on six earlier occupied streams changed two startup decisions and none of 3,565 mature decisions. Across 145 occupied restarts it changed 35 startup and 61 mature decisions. On the 67 restarts at 2.4 GHz, entry by 60 s fell from 55 to 52. Removing learned proximity reduced the weakest continuous block from 682 to 633 positives out of 711. Retain motion priority and proximity. Removing a motion flag does not remove physical movement from the input.

**SDK parity.** The C++ core reuses packet selection and amplitudes from motion. It computes packet features in single precision and accumulates alternating sums in double precision. High Accuracy admitted 9,388,480 of 9,761,904 packets in 347 C5 recordings grouped into 41 blocks. The temporal sampler left out 373,424 packets. These exclusions measure packet selection, not radio losses.

Before the VHT20 entry change, the host C++ replay matched Python on all 19,535 emitted decisions, including 15,186 from the first 268 files and 4,349 from the 79 C5 recordings in `session-09`. Replaying the published C5 Parquet files from that session reproduced all 4,094 ON, 234 OFF, and 21 unknown states from the original captures. The 74 simultaneous C6 files support separate offline comparisons. Native C6 still runs motion only.

Motion and readiness also matched on C5. Replaying the same packets with the former stationary noise check and with Clocked’s own check produced identical states (18,014 ON, 1,344 OFF, and 177 unknown). Two gaps of 16.83 s and 8.65 s in `session-06` account for three additional grid points without emissions in either build. Python marked them unknown. The offline grid spans gaps. The Native runtime kept its grid after 0.9 s of silence and restarted after 1.1 s and 5 s in simulated C5 tests. Agreement checks the implementation and cannot establish accuracy on new links.

**Resources before the VHT20 entry change.** In an ESP-IDF 6.1.1 Native C5 build, detector storage fell from 13,792 bytes for the two detectors to 10,224 bytes for one, including 3,520 bytes of reusable scratch space. The caller supplies a transient 308-byte packet buffer. The application image shrank by 5,760 bytes. Eight alternating paired host runs per block reduced median CPU time by 5.1% on `session-08/c5015g` and 4.6% on `session-08/c5022g`. These measurements include High Accuracy and exclude file decoding. Target CPU time and power remain unmeasured.

**C5 VHT20 entry and shared spectrum.** The 5 GHz VHT20 path reuses all 17 normalized features and the 30-second spectral scan. It checks agreement every half second only during the first 55 seconds while waiting for entry. Strong amplitude and phase evidence or consistent periodic evidence can advance entry. Weak periodic evidence alone needs six consecutive votes at cold start. The primary rate uses concentrated energy from the three cosine modes, falling back to an interpolated spatial peak. The current candidate must agree with at least one of the previous two. No additional feature stream, training, or random sampling is involved.

Before the HT20 Balance change, the [pinned C5 replay](../tools/README.md#clocked-c5-replay) compared the two VHT20 entry policies on the same High Accuracy admissions. Across 347 files and 41 continuous groups, 15 of 19,538 scheduled decisions changed, all on VHT20. Fourteen unknowns and one OFF became ON. The largest change in a single recording group was three earlier confirmations after gaps in session-06. Motion flags, valid bin counts, and all 7,412 HT20 decisions stayed identical. Across six empty VHT20 controls, 369 decisions were OFF, 42 were unknown, and none were ON. Both versions reported the guided 2.4 GHz outside walk as a false alarm.

On the same paired half-second inputs and motion votes, the host C++ filter matched Python on all states and VHT20 rate availability. It emitted 7,743 primary and 136 secondary rates in 12,126 VHT20 decisions. Primary values differed by at most 0.000031 cycles/min. These are replay checks on the development corpus. There is no independent respiratory reference or prospective room-entry timing here. The host detector grew from 10,224 to 10,248 bytes, including eight bytes of rate history. The 3,520-byte workspace is unchanged. The same detector occupied 10,248 bytes on the C5.

**VHT20 hardware cost.** A Native ESP32-C5 at 240 MHz ran High Accuracy in External mode on a 5 GHz link with a Wi-Fi Raw peer targeting 100 packets/s. With one Direct event stream and diagnostics every second, 128 samples gave a median free heap of 108.74 KiB and a cumulative minimum of 89.82 KiB. Median runtime load across 12 complete ten-second windows was 17.85%. The longest loop in those windows took 59.72 ms. The CSI queue dropped no frames during sampling. After reinstalling the production image, the queue counter showed two drops by 20 s and stayed at two through 103 s. The second run delivered 321 motion and 138 presence events over Direct. Neither production observation yielded a confirmed breathing rate.

A separate ESP-IDF 6.1.1 build enabled FreeRTOS runtime statistics and timed `PresenceDetector::process_packet()` with the ESP timer. It ran optimized Clocked first, then switched to the previous policy at 120 s on the same link. Over three ten-second windows per policy starting at 80 and 200 s, respectively, the non-idle fraction of the core was 31.71% versus 31.54%. Presence calls occupied 7.42% versus 7.45% of elapsed time and peaked at 54.95 versus 55.91 ms. These times include preemption and overlap the runtime load. Two pending frames had dropped by the first poll at 17 s, with no further drops through 230 s. The windows admitted 2,995 and 2,943 packets. One sequential trial with different traffic cannot resolve a small CPU difference. Power remains unmeasured.

**Shared processing budget.** Native C5 splits the spectral scans across loop cycles, with motion evaluations taking priority. Compared with the synchronous C++ filter, both the synchronous and incremental implementations reproduced the previous decisions, scores, rates, and waveform values bit for bit over the same 41 groups, 195,380 half-second bins, and 19,538 scheduled decisions. This checks execution order on the development corpus. The host detector fell from 10,248 to 9,864 bytes by reusing the short noise columns and mirroring the long window in place.

An instrumented scheduling prototype ran High Accuracy, presence, and breathing on the same Native C5 with a Wi-Fi Raw peer targeting 100 packets/s. Each trial covered about 200 s with serial monitoring alone. On HT20 at 2.4 GHz the longest active cycle was 7.915 ms across 21,071 cycles. On VHT20 at 5 GHz it was 8.789 ms across 20,047 cycles. During the final 150 s the receiver accepted 99.96 and 98.80 packets/s, respectively. Neither trial added pending-frame drops after the first reading. On VHT20 the detector published all 300 waveform samples but no rate. These measurements exclude deliberate sleep, timing logs, and Wi-Fi initialization. These initial runs did not exercise simultaneous Direct and MQTT traffic.

**Runtime and frontend timing.** Two consecutive instrumented VHT20 trials on channel 48 used the same 240 MHz C5, External mode, a 100 packets/s peer, High Accuracy, presence, breathing, Direct events, full diagnostics every second, and MQTT. Both used the optimized Direct diagnostics path. Each covered 41 complete five-second intervals. The revised [loop budget](ALGORITHMS.md#clocked-occupancy-comparison) shortens early batches of spectral work and allows one retry for a due status callback.

| Observed metric | Previous budget | Revised budget |
| --- | ---: | ---: |
| Active cycles | 20,809 | 20,819 |
| Peak runtime | 8.805 ms | 7.754 ms |
| Runtime at or above 8 ms | 3 | 0 |
| Peak active cycle including frontend work | 10.911 ms | 9.659 ms |
| Active cycles at or above 10 ms | 2 | 0 |
| Mean runtime load | 22.39% | 23.19% |
| Admitted packets/s | 97.74 | 98.27 |
| High Accuracy evaluations | 804 | 804 |
| Pending-frame drops | 0 | 0 |

Both transports delivered the same 837 motion updates in order in each run. During the steady interval, the median gap between presence events stayed at 500 ms. The 95th percentile rose from 733 to 838 ms, and the maximum rose from 761 to 869 ms. The longest observed spatial preparation step with the revised budget took 5.712 ms against an estimate of 3.55 ms. Elapsed times include preemption. These short sequential runs cannot establish a worst-case bound or isolate a change in CPU cost. Longer runs on both bands and a finer split of spatial preparation remain [open](ROADMAP.md#remaining-work).

**Native C5 check before Balance.** On one External HT20 link at 2.4 GHz with High Accuracy and a 100 packets/s target, Direct delivered 170 presence events over 90 seconds. Eleven reported ON during warm-up without a score. The next 159 included a score and waveform. This checks live reporting without an independent occupancy or breathing label.

The pending-frame drop counter held at four during that window and reached 27 by 13 minutes of uptime. In a subsequent two-minute observation, the C5 accepted 11,990 packets with no additional queue drops or receive errors. Across 31 readings, median admission was 97.6 packets/s and the lowest reported task stack watermark was 1,604 bytes. The counts do not identify the cause of the earlier drops.

**Room specificity.** In `session-04`, someone walked in the kitchen below the empty bedroom for 120 s and then stood still. The original HT20 policy reported ON for 23 consecutive updates from 65 s through 175 s. [Balance](#ht20-balance-on-c5) suppressed that episode in replay. Periodic evidence accounted for the first 12 updates (60 s) and the hold for the next 11 (55 s). The debounced motion detector never raised an alarm. The movement was real, but all 115 s were false positives for bedroom occupancy. The hold after the stop cue does not measure release after an occupant exits. On the same 42 updates after warm-up, the earlier stationary detector had three positives and the frozen weak-motion candidate had two. The latter used these controls during development.

**Rejected entry veto.** While OFF, suppress stationary entry votes if `weak_motion` fired now or during any of the preceding six 5 s updates. Leave motion priority and renewals unchanged. On the walk used to design the veto, positives fell from 23/42 mature updates to zero and from 20/20 alarmed admission restarts to zero. On 100 alternative timing grids per 2.4 GHz stream, lunch alarms fell from 24 to 12 grids and appliance controls stayed silent. Four grids on the occupied `c5062g` block lost 33 updates in total. The first detection came 30–45 s later, including a shift from 60 s to 105 s on one grid. An independent batch calculation reproduced the delays. The surviving lunch alarms ran into the recording boundary. The 15 s longest observed fragment does not bound their duration. These repeated timings share the same recordings.

**Decision for use.** Use Clocked as the single experimental presence detector on Native C5. It retains sensitivity through quiet periods on the occupied night. Its response to activity outside the room still requires [prospective room-specificity tests](review/2026-12-22-presence-cross-review.md#next-study-and-decision-rules) and continuous recordings of the last occupant leaving before broader use.

#### Occupancy recovery and paired links

**Scope.** The offline comparison covered [606 recordings](https://huggingface.co/datasets/espectre-dev/presence/tree/8aa10c28a60e3724e2ecaae767ea7b76b6d29e83) in 48 link blocks across all three chips. Each rule produced 34,887 five-second decisions. The rules used the same packet-normalized amplitudes and, where indicated, differential phase to reduce sensitivity to gain. The primary rules were deterministic and required no training split or random seed. The most recent night informed the hypotheses. These are retrospective results from one room. Neighboring decisions share history and cannot be treated as independent trials.

**C5 recovery.** At 2.4 GHz, Clocked was ON for 6,330 of 6,621 known occupied decisions across three nights. Another 47 were unknown. Of the 1,455 s OFF, 470 s came before the first detection in a block and 985 s followed nine drops. A periodic start needs 30 s of history and two subsequent five-second votes. The last two votes account for at least 90 s across nine periodic starts. Resetting presence every 120 s on occupied recordings gave a detection within 60 s in 156 of 194 eligible excerpts without a motion alert. Keeping the preceding history gave 188 of 194. At 5 GHz, all 11,598 known decisions across four nights were ON, with 39 unknown. The bands ran at different times.

The table reports C5 coverage during occupied periods at 2.4 GHz and false occupancy across 3,515 known empty seconds at 2.4 GHz and 1,845 at 5 GHz. All three additions extended the 115 s alarm from activity outside the room.

| Evidence added to B/BOTH with Clocked | Occupied time ON at 2.4 GHz | False ON time across both bands | False episodes |
|---|---:|---:|---:|
| None | 95.60% | 115 s | 1 |
| Recurring frequency in amplitude and phase over three 30 s sections (L90) | 97.15% | 370 s | 3 |
| Matching amplitude projection and phase peaks in the last 30 s (X30) | 97.49% | 1,300 s | 9 |
| Amplitude projection selected from the preceding two sections and fixed for the next 30 s (D90) | 96.24% | 205 s | 3 |

Accepting two votes out of three recovered 115 s at startup and 65 s after drops. It added 20 s of false occupancy at 2.4 GHz and 15 s at 5 GHz. Three limited extensions based on current temporal evidence, previous periodic evidence, or profile memory recovered 15, 75, and 45 s respectively without adding observed false time. Of the 75 s, 45 s bridged two gaps and 30 s delayed an OFF transition. None shortened the longest 350 s miss. Keep the existing entry and renewal rules.

**Paired receivers.** In `session-09`, the C6 replay produced 3,934 ON, 433 OFF, and five unknown decisions. Across the 10,648.34 s when both links were on 2.4 GHz and both decisions were known, the C5 was ON for 89.01% of the time and the C6 for 84.86%. Accepting either link raised coverage to 94.38%. Both missed 598.31 s, including a continuous 331.66 s gap. The last block accounted for 84% of the time recovered over the C5 alone. The C6 added no coverage when the C5 was on 5 GHz. Separate transmitters and paths prevent attributing the difference to the chips.

**Spectral evidence.** Before and after a reported change in occupancy, the two links' dominant amplitude peaks agreed within one cycle per minute in 7/15 and 8/9 quiet minutes respectively. Phase peaks agreed in 3/15 and 3/9. A single-link check also found two persistent amplitude peaks in 12 of 34 empty minutes. The number of peaks cannot establish the number of people.

Matching individual subcarrier peaks recovered another 175 s over the two-link OR rule, all in the last block. Keeping the same missed intervals and shifting the second link's features matched or exceeded that gain in 33 of 63 shifts. Full-spectrum comparisons added zero seconds with 30 s windows and 40 s with 60 s windows. For the latter, 57 of 63 shifts did at least as well. Keep OR as a research baseline only. It retains every false alarm from either link. Paired empty controls, a labeled last departure, and independent rooms are still missing.

#### HT20 Balance on C5

**Decision.** Native C5 uses [Balance](ALGORITHMS.md#clocked-occupancy-comparison) for Clocked presence on HT20 at 2.4 GHz. The change only affects confirmation and re-entry. A positive motion vote still establishes presence at the group boundary. LLTF and VHT20 keep their own policies. The [CSI-only replay](../tools/README.md#ht20-balance-replay) still has a worst initial detection time of 260 seconds. Independent trials with motion enabled are needed to measure entry delay, response to activity outside the room, and release after the last exit.

**CSI-only comparison.** Compare two 2.4 GHz Clocked policies on the same admitted packets, with motion votes disabled. The reference requires a spectral line or agreement between half windows to enter. Balance keeps this gate for a cold start. When a vote would confirm entry, it checks the last 30 seconds. If phase energy is at least four times its noise estimate and the strongest amplitude peak across 8–36 cycles/min accounts for less than 25% of detrended amplitude energy, it reduces both vote counters before the update. A large phase change with a diffuse amplitude spectrum can accompany motion outside the room. For twelve five-second updates after an ON decision, the usual evidence can recover occupancy without either entry check. A missing group clears this allowance. The input projections are scale invariant, and the gate reuses their spectral grid.

**Corpus.** The deterministic replay uses 2,282,736 packets from 83 HT20 recordings in 13 continuous C5 groups on channel 3 at 100 packets/s from the [pinned presence dataset](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201). Daytime trials restart independently. Only sessions 07 and 09 contribute occupied mixed groups. Session 08 had uncertain boundaries in the original comparison and stays excluded. The same observations informed the rule and the checks. There was no training split or random seed.

| Room condition | Groups | Clocked ON / OFF / unknown | Balance ON / OFF / unknown |
| --- | ---: | ---: | ---: |
| Empty | 6 | 23 / 680 / 30 | 0 / 703 / 30 |
| Occupied, mixed activity | 6 | 3,407 / 379 / 30 | 3,558 / 228 / 30 |
| Static presence | 1 | 4 / 2 / 5 | 4 / 2 / 5 |

All 23 empty-room positives occurred during a single episode in `session-04`. All 151 additional occupied decisions came from `session-09`. Its weakest group, `c5062g`, improved from 425 to 537 ON out of 716. No occupied ON decision was lost. Time to first ON was unchanged in each occupied group. Empty-room restarts used two-minute windows advancing by five seconds, or by 0.5 seconds on the outside-activity recording. Of 838 overlapping restarts per policy, 87 triggered at least once with Clocked and zero with Balance. The 62 occupied restarts per policy used 895-second windows advancing by 225 seconds. These repeats test alignment sensitivity on the same recordings. They cannot establish a false-alarm rate in other rooms or isolate the effects of the two rule changes.

**Replay with High Accuracy motion enabled.** The [full replay](../tools/README.md#clocked-c5-replay) compared the current and previous policies on the same admissions and motion votes. It includes the four HT20 groups from `session-08` for regression coverage despite their uncertain occupancy boundaries. The 7,412 HT20 decisions break down as follows.

| Recording label | Previous ON / OFF / unknown | Balance ON / OFF / unknown |
| --- | ---: | ---: |
| Empty | 23 / 680 / 30 | 0 / 703 / 30 |
| Mixed activity | 6,330 / 291 / 47 | 6,367 / 254 / 47 |
| Static presence | 4 / 2 / 5 | 4 / 2 / 5 |

The only changes were the 23 suppressed positives in `session-04` and 37 additional ON decisions in `session-09/c5062g` (498 to 535 of 716). On that link, the first ON still came at 260 s and the longest OFF run still lasted 350 s. The additional 185 s of ON came from two shorter gaps. No motion-positive decision changed. All gains came from one link, and the empty-room improvement came from one outside walk. The replay cannot establish sensitivity or false-alarm rates in another room.

On the same half-second inputs and motion votes from 347 files in 41 continuous groups, the incremental host C++ filter matched Python on all 19,538 presence decisions. The previous C++ filter reproduced the pre-Balance control. All 12,126 VHT20 decisions and rate outputs were unchanged. Before adding the hybrid rate estimator, the HT20 rate outputs matched on all 7,352 decisions with unchanged state. Balance alone kept the host `PresenceDetector` at 9,864 bytes, including its 3,064-byte workspace.

**Continuity of HT20 breathing estimates.** The [hybrid display](ALGORITHMS.md#amplitude-evidence-and-display) reuses the 30-second amplitude spectrum. The first hybrid used a confirmed peak only when the spatial estimate was missing. The current version also compares the available peaks with the last displayed primary. The table covers 6,668 five-second updates in ten mixed-activity HT20 blocks from sessions 07–09. The spatial reference comes from the C++ detector with Balance. The earlier Python replay left HT20 rate columns blank.

| HT20 policy | Primary available | Two peaks | Jumps / adjacent readings | Stable four-update windows |
| --- | ---: | ---: | ---: | ---: |
| Spatial peaks | 3,665 | 177 | 52 / 3,284 | 2,618 |
| Fill gaps with the shared spectrum | 3,855 | 177 | 82 / 3,522 | 2,846 |
| Fill gaps and prioritize continuity | 3,855 | 177 | 39 / 3,522 | 2,918 |

A jump exceeds 2 cycles/min between consecutive primary readings. A stable window has four consecutive primary readings spanning at most 2 cycles/min. Both metrics restart at block boundaries and gaps. The hybrid preserved every reported pair exactly, exchanging the order of 68 pairs. The largest reduction came from `session-08/c5062g`, with 38 jumps before prioritizing continuity and 18 afterward. In `session-09/c5062g`, coverage rose from 106 to 115 out of 716, with one jump compared with zero for the spatial reference. Most of the gain came from session 08, whose occupancy boundaries are uncertain. The static trial retained four readings. All 733 empty-room updates lacked a rate because presence never reached ON.

The incremental C++ and Python replays agreed on all 19,538 occupancy states, rate availability, and pair order. The largest HT20 difference was under 0.000002 cycles/min. The detector grew from 9,864 to 9,872 bytes on both the host and the C5, including the unchanged 3,064-byte workspace. No additional spectrum or time series is stored. The same recordings informed selection and evaluation. Coverage and continuity cannot establish true respiratory accuracy, identify individuals, or confirm that the peaks came from separate people.

**HT20 hardware timing.** An instrumented Native C5 at 240 MHz ran Balance and the hybrid estimator on channel 3 at 2.4 GHz with the revised loop budget, High Accuracy, Direct events, one full diagnostics read per second, and MQTT. The External receiver accepted 99.92 packets/s over 214 seconds. Sampled admission averaged 96.16 packets/s. Both transports delivered the same 837 motion updates in order. The queue drop counter stayed at three from the first to the last reading.

Across 41 complete five-second windows under simultaneous load, the 20,999 timed cycles peaked at 7.764 ms inside the runtime and 9.715 ms for the full active cycle. None reached 8 ms or 10 ms, respectively. Runtime occupied 22.10% of elapsed time. The full active cycle occupied 32.36%, including runtime. Median free heap was 76.12 KiB, and the lowest sampled stack watermark was 988 bytes. Timing excludes deliberate sleep and the measurement log. An earlier window during connection setup recorded a 25.787 ms active cycle. Of the 398 presence events in the timed windows, 386 were OFF and 12 were unknown. The detector ran spectral processing, but these timings exclude publishing a valid waveform or rate. This trial cannot establish a worst-case bound.

**Occupied HT20 repeat.** The same instrumented build ran on the same link with an occupant in the room. Over 214 seconds the receiver accepted 99.93 packets/s, sampled admission averaged 95.70 packets/s, both transports delivered the same 837 motion updates in order, and the queue drop counter stayed at three. The first ON event came about 40 seconds after simultaneous monitoring began. Presence stayed ON through the end. The table uses complete five-second timing windows under simultaneous Direct and MQTT traffic. The last two rows are subsets of the first.

| Windows with recorded activity | Windows | Cycles | Peak runtime | Peak active cycle |
| --- | ---: | ---: | ---: | ---: |
| All complete windows | 42 | 21,494 | 7.880 ms | 8.923 ms |
| At least one waveform sample | 35 | 17,899 | 7.880 ms | 8.923 ms |
| At least one rate message | 2 | 1,023 | 6.962 ms | 7.974 ms |

All runtime calls stayed below 8 ms and all active cycles stayed below 10 ms in these windows. The peaks during setup reached 10.166 ms and 25.655 ms before the simultaneous measurement interval. Runtime occupied 22.15% of elapsed time. Direct delivered 345 waveform samples in the timed windows. Ten messages repeated one 8 cycles/min candidate for about five seconds across a window boundary. This is the lower edge of the search band. With no independent reference and so little rate coverage, the trial verifies live publication but leaves accuracy and sustained rate reporting untested.

#### Shared frequency memory on C5

**Decision.** Use [shared tracking](ALGORITHMS.md#amplitude-evidence-and-display) for paired rate estimates on C5 HT20 and VHT20. The [raw C5 replay](../tools/README.md#two-frequency-replay-on-raw-c5-subcarriers) uses three projections of gain-normalized amplitude shares. The two outer bands and the adaptive contrast can expose different periodic components of the same channel. Start with a pair confirmed independently on a projection. During a handoff, search within 1.5 cycles/min of each stored rate, fit both sinusoids on the contributing waveforms, and check each component's unique power over 60 seconds and both 30-second halves. Reacquisition expires after 15 seconds. The projections are correlated. Without a fresh pair the original primary estimate can still appear.

**Evaluation.** This deterministic comparison used the [pinned presence recordings](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201). No fitting or random split was used. Count five seconds per output in the presumed two-occupant intervals of sessions 06 and 09 (through 17,730.853 and 17,061.874313 seconds respectively). The 34,695 s denominator includes startup, movement, and gaps in availability within the scored blocks. Require a minute of presence and quiet High Accuracy history. Break a run at a missing update, a block boundary, or a change above 1.5 cycles/min in either sorted frequency.

| Initial Python comparison | Paired seconds | Seconds in runs of at least 60 s | Longest run (s) |
| --- | ---: | ---: | ---: |
| Independent confirmation | 5,860 | 4,550 | 715 |
| Pool from the first observation | 6,115 | 4,870 | 720 |
| Share after confirmation, same projection per update | 6,560 | 4,910 | 715 |
| Share after confirmation, separate projections allowed | 6,820 | 5,290 | 1,005 |

The last policy gained 320 s on HT20 and 640 s on VHT20 across non-simultaneous blocks. It recovered 965 s and suppressed one discontinuous five-second update. The median run stayed at 20 s. The weakest block, session 09 block 3, yielded only 55 of 3,580 s. Across ten half-second shifts the paired-time gain ranged from 680 to 960 s. The longest run at the nominal offset joined two stretches across three freshly supported updates.

**Controls.** Sessions 06 and 09 contributed 3,540 s with one presumed occupant, starting at 18,270.853 and 20,421.874313 seconds respectively. Sessions 01–05 contributed 5,720 s labeled empty. The shared policy yielded zero pairs across all ten alignments, including the open-gate control. Pooling from the start produced a five-second pair in session 09 at offset eight. Additional empty HT20 controls from the pinned motion dataset (C5 files 0006 and 0007) also yielded zero pairs. The separate LLTF and HT40 trials retained occasional pairs at shifted offsets in uncertain single-occupant intervals. Occupancy timing is approximate, particularly in session 09. No independent respiratory reference or device cost measurement is available for this experiment.

**Firmware replay.** C++ and Python now allow for rounding at the inclusive 1.5 cycles/min boundary and reject projections with residual RMS at or below single-precision epsilon. The boundary correction added one five-second update at the nominal offset. Starting with half-second CSI features, the host C++ replay matched all 9,656 Python decisions on occupancy and pair availability. Paired time reached 6,825 s, including 5,290 s in runs of at least a minute. The longest run lasted 1,005 s. Neither control interval produced a pair. With identical projected waveforms, both implementations agreed on pair availability for 350,204 decisions across 62 blocks, ten time offsets, and both presence gate settings. Reported rates differed by less than 0.000003 cycles/min. These repeated decisions test implementation agreement. Timing, memory headroom, and missed deadlines on the board still need measurement.

**Display continuity.** The C5 keeps the two internal tracks sorted and publishes the member closest to the last primary first. Starting from admitted packets, the host C++ detector emitted 19,535 five-second decisions on the 41 C5 blocks of sessions 01–09. A gap in session 06 left three scheduled decisions without a packet to publish them. Python and C++ agreed on rate availability and order at every emitted decision, with differences below 0.00004 cycles/min. All 2,137 pairs were retained. No presence verdict or display waveform changed.

The four-night comparison uses the presumed multi-person intervals of sessions 06 and 09 above, all of session 07, and session 08 after desk work and a one-minute buffer. Sessions 07 and 08 have uncertain occupant counts. A jump exceeds two cycles/min between consecutive primary readings in the same block. Putting the closest peak first reduced jumps from 69 to 31 over 6,734 comparisons on VHT20 and from 34 to 29 over 3,718 comparisons on HT20. Individual identity remains unknown.

**Motion filtering.** The [raw replay](../tools/README.md#two-frequency-replay-on-raw-c5-subcarriers) compares three policies for the primary estimate during motion. The selective rule requires an uninterrupted sequence of fresh estimates within 1.5 cycles/min of both the last quiet primary and the preceding accepted rate. It allows up to 30 seconds of motion. The strict rule drops every estimate with a motion veto. The recovery rule rechecks individual estimates rejected by the selective rule. All three resume immediately on a quiet decision and leave pair tracking unchanged.

| Four-night VHT20 display | Primary updates | During motion | Quiet updates | Pairs | Jumps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Firmware with continuity | 7,241 | 354 | 6,887 | 1,390 | 31 |
| Strict filter | 6,887 | 0 | 6,887 | 1,390 | 25 |
| Selective filter | 7,111 | 224 | 6,887 | 1,390 | 25 |
| C5 shared tracking with recovery | 7,161 | 274 | 6,887 | 1,390 | 29 |

An additional offline control vetoed a moving update when at least half the High Accuracy evaluations in the preceding 30 seconds reported motion. It kept 7,201 primary updates but left all 31 jumps. It also kept three estimates in a C3 movement recording in the excluded split. The control used individual evaluation times, so the five-second CSV alone cannot reproduce it.

The selective filter retained 98.2% of primary updates on VHT20 and 3,965 of 3,976 on HT20. Its largest relative loss was 38 of 508 VHT20 updates in session 09 block 3. On the [motion corpus](https://huggingface.co/datasets/espectre-dev/motion/tree/29f566104f16387eb9e5eb4f8a25bcc507e955ce), both filters removed all 100 primary updates in the movement recordings and retained all 43 in the stationary recordings. The separate guided VHT20 trial F in session 01 lost all four readings during a motion alert. In the presumed multi-person VHT20 interval of session 09, a simultaneously quiet C6 supported 105 of 119 comparable moving C5 rates within 1.5 cycles/min before filtering and 77 of 84 afterward. The C6 served only as a cross-check. The selective rule alone lost 28 supported estimates.

**Recovery during motion.** A periodic channel change can trigger High Accuracy. Both the C5 tracker and its Python reference preserve that verdict. They check a fresh, rejected primary using 60 consecutive half-second samples from the same receiver. Reject incomplete windows and steps in the 12 amplitude shares larger than 10% of the norm of their mean vector. After removing a linear trend, compute the energy of `x[t] - 2 cos(2π f / 120) x[t-1] + x[t-2]` relative to the energy of each signal group, where `f` is the proposed rate in cycles/min. This residual vanishes for an ideal sinusoid. Require the average ratio across amplitude shares and the phase closure vector to be below 0.8. Both ratios are scale invariant.

Accept a rate explaining at least half the detrended amplitude energy over 30 s, or three quarters over any of three 20 s windows spaced 5 s apart. The shorter fit needs only two thirds if the previous raw primary was within 1.5 cycles/min. Two alternatives use that same tolerance. The rate can match the preceding three quiet secondary estimates. It can also match both preceding raw primaries if the normalized autocorrelation at the nearest whole-sample period reaches 0.5 in both amplitude and phase. Recovery never supplies a missing rate or feeds back into the selective filter.

On the original session 09 grid, the full and shorter fits restored 20 and six of the 28 C6-supported rates. A secondary handoff and the autocorrelation check restored one each. Of 39 additions in the presumed multi-person VHT20 interval, 28 had a quiet C6 reference, including 19 within 0.5 cycles/min. None of the seven previously rejected disagreements returned. Total agreement rose to 105 of 112 comparable moving readings. Shifting the C6 reference circularly by at least five minutes per block gave a median 55.9% agreement for additions over 10,000 draws with seed 42. The C6 never enters the decision. In guided trial F, the four recovered readings at 35, 40, 50, and 55 s were 11.75, 11.5, 18, and 18 cycles/min. The first two still followed the earlier pace after the switch from 12 to 18 at 30 s.

Of the 50 four-night additions, 22 lacked a comparable C6. Session 09 block 3 retained the smallest fraction, 493 of 508 primaries. HT20 stayed at 3,965 of 3,976. Recovery added nothing on the empty intervals, desk work, or the 50 continuous-motion captures across five chips and all dataset splits. The worst movement file, C5 0034, kept zero of 11 candidates. Both the simpler residual check alone and the full rule blocked all 100 nominal movement candidates, but the residual alone restored all seven C6 disagreements.

**Host parity with recovery.** The C++ replay matched Python on all 19,535 emitted C5 decisions and all 3,986 motion-corpus decisions. Synchronous and cooperative execution agreed. Presence, the display waveform, and all 2,137 C5 pairs were preserved. Three of the four additional VHT20 jumps relative to selective filtering landed on rates supported by the C6. One followed a switch from 19.98 to 12.50 cycles/min when the preceding secondary was 12.45. On the host, `sizeof(PresenceDetector)` grew from 11,584 to 14,496 bytes. The detector reuses the existing spectral workspace.

**Verdict.** Enable recovery for experimental C5 shared tracking on HT20 and VHT20. The criteria were developed on these recordings, including the final handoff, repetition, and restart cases. Independent respiratory measurements are unavailable. Moving the C5 decision grid in half-second steps and recomputing the motion votes and tracker retained 78.6–100% of rejected C6-supported estimates over ten alignments. Three alignments restored one or two disagreements in the presumed multi-person interval. None restored a continuous-motion candidate. These are overlapping checks on the same recordings. Reducing the harmonic fit thresholds by 5% restored one disagreement on the original grid, and raising them by 5% reduced supported recoveries to 25 of 28. Independent captures and on-device timing and memory checks remain open.

**VHT20 secondary recovery.** The [display refinement](ALGORITHMS.md#amplitude-evidence-and-display) reuses the fitted peaks and the first three nonconstant DCT modes of the gain-normalized amplitudes. DCT captures smooth changes in the amplitude profile across tones. Removing the dominant primary direction can expose oscillations with a different spatial pattern. The extra history contains ten older bins of three floats. The spectral workspace overlaps the existing occupancy workspace.

In a private C5 VHT20 replay, the original tracker supplied 623 pairs in 4,647 five-second updates before a motion-inferred exit. The compact fit cache with a continuity and octave check supplied 766. Adding spatial separation and temporal confirmation yielded 859, including every original pair. Time in runs of at least one minute increased from 1,725 to 2,430 seconds. Isolated updates increased from 12 to 17. Omitting the extra temporal confirmation yielded 888 pairs but 25 isolated updates and only 2,370 seconds in long runs. The earlier full 56-tone combination produced 835 pairs and four adjacent changes above 1.5 cycles/min. The confirmed version produced none of those jumps.

The confirmed variant yielded no paired outputs in 1,650 updates after the inferred exit. An exit five minutes earlier would put 11 paired outputs in the presumed single-occupant interval. The same rules retained 816 pairs versus 719 on the presumed two-person portion of public session 06, with no pairs in its 420 presumed single-person updates or in 1,298 additional private control updates. These deterministic, exploratory comparisons reuse recordings used to choose the rules. There was no randomized split or independent respiratory reference. Coverage counts available estimates, without identifying people or proving respiratory accuracy.

**C5 VHT20 resource measurements.** With the ESP32-C5 compiler, the occupancy detector occupied 14,488 bytes before refinement, 14,576 with the compact check, and 14,736 with both stages. The confirmed version reuses the occupancy scratch space. It added 248 bytes of persistent state over the original and 11,392 bytes of application image over the compact build in this configuration.

Native ran External VHT20 with High Accuracy, the 100 packets/s target, a Direct event stream, one diagnostic request per second, and MQTT. Live traffic did not trigger a pair scan. To exercise both stages on the board, a temporary build replayed 18,500 consecutive normalized C5 samples at fixed 10 ms intervals and a fixed RSSI. This tests scheduling under load. Use the original timestamps and motion evidence for the overnight coverage comparison above.

A temporary build timed every cycle. The table counts complete five-second measurement intervals within simultaneous Direct and MQTT delivery. Load is elapsed runtime or active loop time divided by wall time, including preemption. The active loop includes transport and service work and excludes the intentional sleep. These percentages do not measure total chip utilization. The compact live row pools three intervals.

| C5 VHT20 | Cycles | Runtime / active load | Peak runtime / active cycle | Cycles ≥8 ms runtime / ≥10 ms active |
|---|---:|---:|---:|---:|
| Compact, live | 28,216 | 23.72% / 34.19% | 8.175 / 10.262 ms | 1 / 1 |
| Compact, replay | 19,116 | 25.21% / 36.06% | 8.188 / 12.003 ms | 3 / 3 |
| Compact and confirmed DCT, live | 11,474 | 22.93% / 32.83% | 10.613 / 11.414 ms | 2 / 1 |
| Compact and confirmed DCT, replay | 19,191 | 25.32% / 36.01% | 8.513 / 9.860 ms | 1 / 0 |

Both completed replays processed all 18,500 samples. An earlier compact transfer stopped at sample 4,710 and was excluded. The final DCT run had 76 late samples (more than 18 ms) in two USB playback intervals. Removing those intervals leaves both replay maxima unchanged. The live link averaged 99.87 accepted packets/s with the final code. No pending CSI queue drops accumulated during the measured intervals.

Both replays started 19 original pair searches and produced zero original pairs. The compact build supplied zero pairs in 36 updates. Adding 24 spatial scans supplied 17 pairs in 36 updates on this selected excerpt. Neither build abandoned a scan. The timed search steps occupied 0.92% and 1.42% of wall time respectively. The longest single step with both stages was 2.927 ms. A cycle that ran a search step reached 8.513 ms of runtime. The largest live overrun occurred without a pair or DCT scan. Keep both latency targets open and profile preemption and non-search work before changing the scan budget.

The final image without test instrumentation ran for 100 seconds with both transports active. It averaged 99.85 accepted packets/s and 71.64 KiB of free heap. The heap low-water mark since boot was 54.74 KiB and the minimum free loop stack was 1,596 bytes. The nine complete diagnostic windows inside the test covered 9,375 runtime iterations, with 22.42% reported runtime load and a 7.800 ms peak. The first reading already contained a 112.496 ms maximum from a window preceding the timed test. Production diagnostics do not capture the maximum full active cycle. The short run cannot establish a hard time bound.

#### C5 LLTF precision and channel width

**Decision.** Keep 8-bit LLTF and VHT20 as the respective baselines. The extra LLTF precision did little for primary periodicity on identical packets. HT40 produced more rate estimates in the observed intervals, but the apparent presence advantage after tuning amounted to three five-second decisions. Neither comparison establishes a general improvement in sensitivity. Keep these alternatives in the [offline replay](../tools/README.md#c5-precision-and-bandwidth-replay).

**Evidence and scope.** The [paired C5 recordings](https://huggingface.co/datasets/espectre-dev/presence/tree/de3fdf18b4686455aa45356037ad7a07d9af8201/c5-profiles) cover two occupied nights and two daytime sessions on channel 40 at 5 GHz. The receiver changed settings between blocks. A second C5 recorded 8-bit ACK LLTF throughout each pair. The deterministic comparisons use no training split or random seed. The same room and recordings informed the candidate rules. There is no independent test room, respiratory waveform, or precise departure time. The two nights used different analysis methods. Compare candidates within each experiment.

**Signal and scoring.** Each packet contributes relative amplitude, cosine projections of the normalized magnitude profile, and phase differences after removing a common slope. These features suppress receiver gain and phase drift. The replay uses the 100 packets/s sampler, interleaved 500 ms estimates of signal and noise, and five-second occupancy updates without motion votes. Unknown remains a separate outcome. The breathing analysis scores a window every ten seconds using up to 90 seconds of data, including shorter edges. It requires at least 30 seconds, 95% coverage, and gaps no longer than one second. A report means a persistent periodic component. Agreement requires both primary rates to be within 1.5 cycles/min. Overlapping windows are correlated, and the second link can pick up the same interference.

**LLTF precision.** Use blocks 1–12 of `session-10` for two occupied blocks per path and precision. Blocks 13 and 14 add only 12-bit data. The 8-bit view contains 52 active tones. The 12-bit view decodes signed low bits from 16-bit words and retains 26 complete pairs. ACK has a central null and only 25 usable pairs. Discard the incomplete trailing word from analysis. Restrict the 8-bit control to the corresponding even tones. For a separate control, divide the original 12-bit components by eight, round, and clip to signed bytes. This tests quantization on identical packets without simulating the receiver’s 8-bit radio mode.

Clocked reported ON for **458/458** occupied decisions with a full 55-second history in every path, precision, and control view. The table uses this same history requirement for empty-room positives in `session-11`. Split block 2 around the conservatively buffered room entry and reset both analyses. Keep the outside passage in block 5. The breathing columns count windows with one or more reports out of 240 per occupied condition using the [LLTF tracker](../tools/c5_lltf/track_breathing.py).

| Receiver path | Empty ON, 8 bit | Empty ON, 12 bit | Occupied reports, 8 bit | Occupied reports, 12 bit | Occupied reports, rounded 12 bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct peer | 0/229 | 0/229 | 187 | 218 | 218 |
| AP unicast | 57/229 | 0/123 | 180 | 231 | 231 |
| ACK | 23/229 | 18/229 | 162 | 222 | 222 |

The worst empty block was AP unicast at 8 bits. It included the outside passage. Restricting that block to the shared tones reduced positives to 47/229. On ACK the same restriction reduced positives to 0/229, while rounding the 12-bit ACK samples reduced them to 4/229. None of the included empty intervals yielded a persistent rate. The weakest occupied block for primary coverage was 8-bit ACK block 6 with 69/120 reports.

The simultaneous reference also changed between intervals, reporting in 483/720 windows alongside 12-bit capture and 279/720 alongside 8-bit capture. Rounding the 12-bit samples preserved the aggregate primary count of 671/720 but reduced two-candidate reports from 349 to 330. Two candidates do not identify two people. The different traffic paths, acquisition times, and outside activity prevent attributing the cross-block differences to precision. These captures leave controlled small movements and 2.4 GHz sensitivity untested.

**Channel width.** Compare AP unicast VHT20 blocks 2, 7, and 10 of `session-12` with the nearest 15 minutes of HT40 blocks 3, 6, and 11. Use the first half of 3 and 11 and the second half of 6. Restart occupancy on the selected 179 complete updates per interval. The [entry experiment](../tools/c5_lltf/profile_entry.py) checks for a sustained profile change after quiet history, with a second grid offset by 2.5 seconds. It allows short holds with recent evidence or a similar profile. The tuned variant modifies startup confirmation and, for paired HT40, compares phase differences at a lag of 14 within each half-band.

The full HT40 view scales the amplitude neighborhoods across 114 active tones and computes phase before reducing the profile. The 56-pair view averages adjacent complex samples on each side of the center, with signed ties rounded away from zero. It omits the two outermost tones. The even and odd controls retain one member of each pair. This projection covers a wider physical band than VHT20. The [offline spectral comparison](../tools/c5_lltf/width_breathing.py) pools normalized magnitude and complex phase differences into 14 groups each. It then finds projections with high respiratory-band power relative to high-frequency noise by generalized eigendecomposition. Its zero-phase filters use future observations.

| Input, 45 minutes each | ON / OFF / unknown | Reports / 270 | Agreements / reference reports | Conflicts |
| --- | ---: | ---: | ---: | ---: |
| VHT20, 56 tones | 527 / 1 / 9 | 167 | 101/135 | 3 |
| HT40, 114 tones | 516 / 6 / 15 | 222 | 135/145 | 1 |
| HT40, 56 pair means | 516 / 6 / 15 | 223 | 135/145 | 1 |
| HT40, even | 516 / 6 / 15 | 224 | 137/145 | 1 |
| HT40, odd | 521 / 4 / 12 | 220 | 135/145 | 1 |

The tuned rule gave 530/537 ON with seven unknown for paired HT40 and 527/537 ON with nine unknown for VHT20. The weakest tuned intervals were HT40 block 3 at 176/179 and VHT20 block 10 at 173/179. Breathing varied more by block. Paired HT40 reported in 78, 55, and 90 of 90 windows, respectively. VHT20 reported in 17, 70, and 80. The second pair reversed the overall ordering. Keeping all 114 tones separate through the spectral solve raised the feature count from 42 to 328 and reduced reports from 222 to 217, with 135 agreements in both cases.

On the same 90 minutes of HT40 packets, the full and paired views each produced 1,048/1,077 ON, eight OFF, and 21 unknown. The lower and upper 52-tone halves produced 1,045 and 1,021 ON, respectively. The full view supplied 408/540 rate estimates and the paired view supplied 414/540. Both agreed with 265/274 reference reports. The extra raw payload costs 234 bytes per packet versus 114 for VHT20 before headers. Averaging reduces downstream work only after receiving the wider payload. This replay measures neither device CPU nor peak RAM.

**Empty controls.** In `session-13`, retain blocks 2 and 3 as uncertain because an animal was later found in the room. Paired HT40 in block 2 gave 109 ON and ten rate reports. The signal cannot establish the source of the rhythm. After the room was cleared, block 5 (HT40) and block 8 (VHT20) gave zero ON across 119 and 46 updates, respectively, including five unknown in each. Neither yielded a rate in 60 and 23 windows, respectively. These short controls cannot resolve rare false alarms. Repeat with balanced, independent occupied and empty intervals before changing the production profile.

#### HT40 pair precision

**Decision.** Preserve adjacent complex means in half units throughout HT40 sensing. The signed sums range from −256 through 254. The [capture and replay paths](CSI.md#experimental-ht40) retain the original V8 rounding and V9 payload. A mean component of 126.5 still contributes phase. The phase mask rejects a magnitude below 10% of the packet RMS or an absolute component of at least 127 in driver units. Common gain cancels in the normalized features, subject to quantization and clipping.

**Paired comparison.** Replay all five HT40 blocks from the [pinned C5 profiles](../tools/README.md#c5-precision-and-bandwidth-replay) with identical admissions, detector weights, and thresholds. The 658,572 packets include 90 minutes occupied (session 12, blocks 3, 6, and 11), ten minutes empty (session 13, block 5), and ten minutes uncertain (session 13, block 2). The public profiles lack smoothing flags. Over the empty interval, retaining the complex mean reduced the RMS norm of the interleaved noise estimate for the twelve amplitude shares by 4.85% relative to V8. With phase held fixed, the arithmetic mean of the two magnitudes and their quadratic mean reduced it by 5.24% and 6.02%, respectively. Neither improved occupancy. The complex mean retains a phase for each pair without a separate combining rule.

**Cancellation.** Adjacent tones can differ in phase. On the occupied blocks, the median absolute difference was 7.27°. The exact complex mean lost 0.79% of summed magnitude per packet on average relative to the arithmetic mean of magnitudes. Of 30,175,344 nonzero pairs, 262,671 (0.87%) lost at least half their magnitude. Of those, 97.94% had a mean magnitude below one quarter of the packet RMS across the 56 pair magnitudes. Retaining half units prevents rounding loss but cannot prevent phase cancellation.

**Phase and decisions.** Recomputing phase from the sums changed the weak-tone mask for 21,639 of 30,175,432 occupied pairs. The median absolute change in phase closure was 0.97°, with a 95th percentile of 3.20° across the 479,269 admitted occupied packets. Block 6 had the largest occupied 95th percentile at 4.13°. Across all five blocks, raw components ranged from −64 to 78 and pair sums from −120 to 122. None reached the clipping threshold. Boundary tests cover it separately. The C5 Clocked replay with High Accuracy motion kept all 1,315 decisions. Occupied blocks gave 1,055 ON, four OFF, and 18 unknown, with the fewest ON in block 3 (345/359). The empty block gave 114 OFF and five unknown. Exclude the uncertain block from false alarms.

Primary causal rate reports rose from 829 to 833 over 1,077 occupied decisions. Eight appeared, four disappeared, and one shared report changed by more than 1.5 cycles/min. The separate offline spectral comparison fell from 414 to 410 reports over 540 overlapping windows, with 265 agreements against 274 ACK reports in both views. Motion onsets fell from 16 to 14. Three High Accuracy motion votes changed in occupied blocks 3 and 6, two from ON to OFF and one from OFF to ON. All three presence decisions stayed ON. These recordings lack independent motion and respiratory labels. A change in the report count cannot establish accuracy.

**Realignment.** On 1,297,331 packets across 14 local C5 blocks, the rounded and exact views accepted the same ten of 25 falling edges and corrected the same 559 packets. No correction saturated. C++ and Python agreed on every projected and corrected component. Eleven historical blocks used independently checked HT-SIG evidence. Three USB blocks also exercised the V9 metadata checks. These local inputs extend the public profiles and include private data. The [hardware measurements](#paired-ht40-hardware-cost) predate the change.

**Host checks.** On the five public blocks, the C++ and Python replays of the exact sums agreed on all 1,315 presence decisions, High Accuracy motion votes, and rate availability. The largest difference across 901 primary rates was below 0.000025 cycles/min. Neither replay reported a second rate on these blocks.

The separate [Lightweight replay](../tools/README.md#c5-precision-and-bandwidth-replay) used the same 586,133 admitted packets, a 100-slot window, a 70-slot readiness floor, a 250 ms evaluation interval, and a fixed threshold of 0.5. C++ and Python agreed on readiness and motion state at all 25,668 evaluations. Of these, 25,237 were ready. The largest probability difference was 0.000101 or less. In session 12, block 6, floating-point differences placed one direct turbulence sample on opposite sides of the Hampel cutoff. With Hampel disabled, the maximum difference in direct turbulence on that block was below 0.00000016. This comparison checks the detector inputs and decisions at a fixed threshold. It does not evaluate startup calibration.

With the C5 host test configuration on arm64, enabling either or both HT40 bands increased the combined size of the pipeline and one detector by 1,584 bytes for High Accuracy or 1,456 bytes for Lightweight relative to the rounded build. With both bands disabled, sizes stayed unchanged. These object sizes exclude stack use and do not measure device memory or timing.

On the same arm64 host, median thread CPU time per admitted packet was 2.052 µs for the rounded code and 2.057 µs for the exact sums. Twelve paired runs alternated order after one warm-up, each with 586,133 admissions. The paired changes ranged from −5.9% to +3.5%. The replay timed temporal sampling, projection on admission, High Accuracy, and Clocked presence, excluding the callback, queue, and realigner. The timing difference falls within run-to-run variation.

#### HT40 smoothing transitions

HT-SIG bit 24 recommends smoothing across frequencies. In 11 C5 HT40 AP downlink blocks, the six changes in this bit coincided with the six largest jumps in unit-normalized CSI magnitude across 1,284,293 consecutive packet pairs. This held on the original 114 tones and the 56 projected tones. Two of the three low intervals had a quiet companion link. The third coincided with activity on that link. The flag alone does not establish a transmitter or receiver mechanism. VHT uses a different bit layout.

The [host realigner](../tools/lib/ht40_realign.py) and the [firmware](../src/cpp/runtime/esp_idf/ht40_realigner.h) keep the thresholds measured on the rounded projection of the ten-minute empty HT40 control in session 13, block 5. The corresponding maxima for exact means were 0.20195934 and 0.01364453. The empty control had no falling edge. At a verified falling edge, require a distance above 0.1988763481 between unit amplitude vectors. Reject the correction if any of the preceding 100 comparisons between adjacent 25-packet means exceeds 0.01387043808. Require 150 preceding high flags, the most recent 149 within two seconds, and a preceding gap of at most 50 ms. Store normalized amplitudes in 16 bits and recover the last ten magnitudes using the packet norms. Add the difference between their mean and the first low amplitude to each tone for at most one second. Keep phase where available and saturate the signed output. No detector thresholds or weights change.

In an exploratory 190-minute replay of eight complete night blocks, 104 packets changed in one block. The correction removed two suspected motion alerts during companion-link quiet and retained the third alert. All 2,274 presence decisions stayed identical. Primary reports increased from 1,496 to 1,500, and all 354 secondary reports stayed unchanged. The four additional rates were within 0.18 cycles/min of the companion estimate. No affected interval originally had two rates. In a separate stress test, replacing short stretches of dual-rate IQ with those recorded bursts preserved 134 of 139 reference pairs within 1.5 cycles/min during the first minute after each of 15 insertions. Five other windows acquired a pair. This simulation and the small number of observed transitions leave sensitivity during coincident movement open. The additional private traces are outside the pinned corpus.

**Motion at the falling edge.** The offset uses the first low packet and can absorb motion that begins with the transition. A C5 HT40 stress test combined recorded motion, a simulated quiet lead-in with measured noise, and two profiles derived from real HT40 transitions. Of 32 selected episodes, 31 were fully usable. With 320 ms and approximately 520 ms steps, respectively, Lightweight lost 4/12 and 6–8/12 previously detected 500 ms gestures. It also lost 1/16 and 2/16 three-second gestures. In the latter case, neither recovered within 5.5 s. High Accuracy retained all nine previously detected three-second gestures. It had no baseline detections of the 500 ms gestures, so this test cannot establish preservation at that duration.

In a separate HT20 simulation, 48 scenarios across ESP32, C3, C5, C6, and S3 used reconstructed motion onsets and synthetic steps modeled on forced LLTF. Both detectors retained all 48 three-second detections, sometimes up to a second later. With a 320 ms step and a 500 ms gesture, total detections rose from 12 to 18 for High Accuracy and from 32 to 42 for Lightweight. Yet four original High Accuracy detections and two Lightweight detections disappeared. Counting new activations can hide losses on the same gestures. These selected stress cases cannot estimate field recall. Validate simultaneous transitions and annotated brief gestures before widening the correction.

**HT20 control on C5.** The public motion and presence recordings lack per-packet HT-SIG. A separate local V9 replay on channel 3 used fresh 8-bit HT-LTF packets with one estimate and [consistent non-STBC signaling](../tools/c5_lltf/stbc.py). The smoothing bit stayed high in all 649,119 direct peer packets across six blocks (108.3 minutes) and low in all 14,787 AP unicast packets across 11 blocks (2.5 minutes). Each block started with a new history. No transition occurred within a block. Joining peer and AP traffic would create a spurious edge.

Of 663,873 consecutive pairs with no sequence loss or gap over 50 ms, 25,099 exceeded the HT40 jump threshold on unquantized unit-amplitude vectors across the 56 live tones. All had a steady flag. The [frozen High Accuracy replay](../tools/README.md#frozen-c5-replay) reported 46 motion episodes on the peer link and one on the AP link. Without independent motion labels these counts cannot establish a false alarm rate. The same flag extraction reproduced all six transitions in the HT40 control above.

**V9 flag check on C5 USB.** In an independent receiver trial the flag in the record header agreed with bit 24 decoded directly from HT-SIG on 9,110/9,110 frames. The check bypassed the Python fallback. HT20 with forced LLTF contributed 2,472 eight-bit and 1,476 twelve-bit records (52 and 30 transitions). HT40 contributed 5,162 eight-bit HT-LTF records (38 transitions). The sequences were continuous. Replaying HT40 from either representation gave identical output, including 343 corrected packets. This checks metadata consistency, not detector accuracy.

**HT-LTF transitions on C5 USB.** A temporary receiver used the Native HT20 acquisition settings for four 50-second AP downlink blocks, two per band. The 5 GHz HT20 test explicitly selected 802.11n to exclude VHT. Two 40-second HT40 blocks used the same 5 GHz AP and primary channel as HT20. Including the forced LLTF control below, all 29,350 records agreed with HT-SIG bit 24, including 19,571 HT20 HT-LTF packets. All packets had a single 8-bit non-STBC estimate. Compare consecutive sequence numbers within each block only when both clocks advanced by at most 50 ms. This excluded 23 HT20 pairs, including four flag changes. The distances below use 56 unit-normalized magnitudes before temporal sampling or correction, with complex pair averaging for HT40.

| HT-LTF input | Median distance at a flag change | Median distance at a steady flag | Changes above the HT40 threshold | Steady pairs above the HT40 threshold |
| --- | ---: | ---: | ---: | ---: |
| HT20, 2.4 GHz | 0.332 | 0.037 | 144/144 | 58/9,618 |
| HT20, 5 GHz | 0.295 | 0.031 | 169/169 | 7/9,613 |
| HT40, 5 GHz | 0.369 | 0.028 | 6/6 | 0/7,851 |

Across both bands, the median HT20 distance was 0.3140 on a flag change and 0.03364 at a steady flag. Only 65/19,231 steady pairs crossed the same threshold. All 313 eligible HT20 changes exceeded both neighboring distances. In 296 cases, only bit 24 changed across the two recorded SIG words. The median absolute RSSI change was 4 dB at 2.4 GHz and 1 dB at 5 GHz. The ratio of total CSI power after and before a change ranged from 0.895 to 1.658. The jumps therefore reflect a change in spectral shape, with no fourfold power step. The association does not identify the physical cause. On the original 114 HT40 tones, the same six changes gave the six largest distances.

In an offline replay with the HT40 settings, 23 of 159 eligible HT20 falling edges had the required high-flag history. Only three passed the quietness check, all at 2.4 GHz. Realignment affected 125 HT20 packets. All three HT40 falling edges qualified, affecting 112 packets. These short captures lack independent movement labels, so they cannot establish whether correction reduces false alarms or preserves motion sensitivity. No controlled feedback comparison accompanied these HT trials.

**Forced LLTF control.** Seven separate C5 lab captures measured the legacy field of 7,789 HT packets at 20 MHz. Nine flag changes occurred, four at the second packet of a capture. In one 601-packet 8-bit UDP capture, the six changes coincided with the six largest jumps (0.285–0.295, maximum 0.035 at a steady flag). High Accuracy reported no motion in that capture. A further 20-second USB control on the same 2.4 GHz link as the HT-LTF experiment exceeded the HT40 distance threshold at 31/31 changes and 9/1,881 steady pairs. These observations concern forced LLTF, separate from both HT-LTF sensing and legacy ACKs.

**HT40 host parity.** A replay of 1,255 packets around the six C5 transitions used simulated receive metadata and the corresponding CSI layout for each chip. All six C++ configurations matched the Python output byte for byte, including the 104 corrected packets. The [V9 replay](../tools/README.md#c5-precision-and-bandwidth-replay) reproduced the same results after a Parquet round trip for each chip. Only C5 has HT40 hardware evidence. The [S3 recordings](#esp32-s3-power-steps-and-ht20-link-variation) exercised HT20 metadata.

**Decision.** Use the same HT40 realignment and C5-derived thresholds on all six supported chips. The [runtime](../src/cpp/runtime/esp_idf/csi_phy_filter.h) reads the smoothing recommendation from HT-SIG on C5 and C6 and from the decoded RX field on ESP32, S2, S3, and C3. [V9 recordings](API.md#csi-record-layout) preserve this evidence for HT20 and HT40. The C5 USB observations confirm jumps at HT20 flag changes. Keep HT20 and LLTF detection unchanged pending [separate validation](ROADMAP.md#r1--csi-capture-options).

#### Paired HT40 hardware cost

Before smoothing compensation, a 240 MHz ESP32-C5 ran [Native HT40](CSI.md#experimental-ht40) with High Accuracy, presence, breathing, Direct events, one diagnostics request per second, and MQTT. A host sent UDP markers through the associated 5 GHz AP at a target of 100 packets/s. Over 355 s, the receiver accepted 99.54 packets/s and the sampler admitted an average of 97.11 packets/s across diagnostics reads. No CSI queue drops occurred. Direct and MQTT delivered the same 1,387 motion events in order. Filtering bursts of legacy and HT20 frames independently of malformed HT40 estimates preserved history through 13 such bursts during the timed windows.

Across 70 complete five-second windows after both transports connected, eight of 36,867 runtime calls reached 8 ms (mean 2.323 ms, maximum 8.475 ms). One active cycle reached 10 ms (mean 3.387 ms, maximum 10.758 ms, including 5.407 ms in Direct). Startup and broker connection are outside these windows. Runtime and the full active loop occupied 24.41% and 35.59% of elapsed time, respectively. Sampling the scheduled task at 1 kHz estimated 38.01% non-idle time. Free heap reached 67.43 KiB in the periodic reads and 52.27 KiB at its low watermark since boot. The uninstrumented image added 656 bytes of flash and left static RAM unchanged relative to the installed VHT20 build.

The waveform ran, but motion interrupted the quiet intervals required for dual tracking. No two-rate scan ran, and no rate was published. Keep this profile experimental pending a quiet occupied run and tighter peak timing. These measurements do not establish sensing accuracy or isolate the cost of channel width from the traffic source.

With [selective realignment](#ht40-smoothing-transitions), the uninstrumented HT40 image grew by 2,896 bytes. The realigner holds 6,696 bytes of state in the runtime instance. The static RAM sections grew by eight bytes. The default 20 MHz build excludes this state.

In another 355 s live run with the same services, the host sent 92.75 packets/s and the C5 accepted 92.69 packets/s. The queue dropped 20 frames in four seconds. Direct and MQTT delivered the same 1,264 motion events in order. Across 70 complete timing windows, only 75 of 32,557 verified HT40 frames had the smoothing bit set. None of the ten falling edges had enough history to start a correction. The check averaged 10.65 µs per packet, including interruptions. The waveform ran without a dual-rate scan.

Of 36,689 active cycles, nine reached 8 ms in the runtime (peak 9.982 ms), and two reached 10 ms overall (peak 10.994 ms). The runtime occupied 23.08% of elapsed time and the full active loop occupied 34.86%. Estimated non-idle time was 38.21%. Minimum sampled free heap was 59.52 KiB, with a low watermark of 37.72 KiB since boot. Restricting the analysis to the 23 windows processing 99–101 packets/s left 12,019 cycles, three runtime overruns (peak 8.431 ms), and no full-cycle overrun (peak 9.936 ms). Neither run establishes a hard timing bound.

#### Recorded transitions on C5

A temporary timing build used verified HT40 arrivals to advance a repeating 712-packet sequence from three recorded transitions. It substituted projected I/Q, the smoothing bit, and relative time only at the realigner input. High Accuracy, the presence and breathing tasks, Direct, and MQTT ran on the device. This deliberately repeated the two eligible transitions and the rejected transition to measure cost. The resulting rates do not measure breathing accuracy.

Over 235 s the receiver accepted 98.81 packets/s without queue drops. Direct and MQTT delivered 912 motion events in the same order. Across 46 complete timing windows, all 22,810 output packets matched the host reference byte for byte. Of 96 falling edges, 64 started a correction. The firmware adjusted 3,328 packets and left 1,312 low-flag packets unchanged. The realigner occupied 2.42% of measured window time, including interruptions. The mean per-packet time was 205 µs for high-flag history, 1,344 µs for the first corrected packet, 538 µs for subsequent corrected packets, and 10 µs for unchanged low-flag packets.

All 64 cycles starting a correction stayed below both limits (peaks 6.922 and 8.145 ms). Of the 3,262 cycles continuing a correction, one reached 8 ms in the runtime and one reached 10 ms overall. Across all 24,253 cycles, 17 reached 8 ms (peak 9.666 ms) and nine reached 10 ms (peak 11.372 ms). Both peaks occurred in cycles updating high-flag history. The counters cannot establish which task caused the peaks. The 33 windows processing 99–101 packets/s included 16 runtime overruns and all nine full-cycle overruns in 17,396 cycles.

The runtime occupied 27.52% of elapsed time and the active loop occupied 39.58%. Estimated non-idle time was 44.26%. Minimum sampled free heap was 58.60 KiB, with a low watermark of 44.63 KiB since boot. Minimum spare task stack was 1,500 bytes in both instrumented runs. The replay produced 404 rate events in complete windows. No two-rate scan ran. Different traffic rates and detector activity prevent attributing the difference in total CPU use to realignment alone.

#### LLTF entry and outside activity on C5

**Decision.** Prioritize confirmation of a new presence over removing tones or shortening the hold after detection. The evidence comes from two reported events in the same room. The rules were developed on these recordings, so they still need independent validation.

**Tone selection.** In the five-minute window around a reported outside passage in 8-bit AP unicast block 5 of `session-11`, Clocked reported ON for 50/60 updates using all 52 tones, 40 with the even 26, 37 with the odd 26, and 42 with an adaptive 26. The adaptive view chose one tone per adjacent pair on each side of DC using the first 30 seconds. It favored stable, normalized half-second magnitudes and penalized weak or clipped signals. Across ten grid alignments the mean counts were 49.8, 47.0, 42.1, and 44.7, respectively. All four views retained 1,374/1,374 fully warmed occupied updates across the 8-bit receiver paths in `session-10`. Capping the hold at five seconds on all tones reduced the outside mean to 38.7 but also removed ten ON updates on the second link during a reported visit.

**Entry timing.** A separate [entry replay](../tools/c5_lltf/profile_entry.py) used a sustained change in the channel profile and a second grid staggered by 2.5 seconds. We shifted the five-second grid in 100 ms steps. The revised rule detected the visit in 12-bit AP unicast block 2 at all 50 offsets, up from 46 with the previous confirmation rule. For those 46 paired detections, the first ON came 25–35 seconds earlier (median 30 seconds). All 60 updates during the outside passage were OFF at every offset with both the full and even 8-bit views. The offsets reuse the same packets. Event boundaries are approximate, and the two events used different precisions. This measures timing relative to the previous rule and cannot isolate a precision effect.

#### HE20 compared with HT40 on C5

**Decision.** Defer HE20. Its denser sampling cost 490 CSI bytes per packet versus 234 for HT40. The small increase in periodicity reports came with fewer occupied updates. Device CPU and peak RAM were unmeasured.

**Local trial.** Three occupied 5 GHz AP unicast intervals on channel 40 at a target of 100 packets/s were matched to the nearest equal durations of HT40. The intervals were sequential. The deterministic CSI-only comparison used the same entry rule in both arms, without training or a random split. For HE20, we averaged the signed complex samples at absolute tone indices `4k − 1` through `4k + 2` for `k = 1…28` on each side of DC. This retains fractions and projects 224 of 242 active tones onto 56 values. HT40 used 56 rounded adjacent pairs. A common gain scales both projections before rounding. The detector normalizes the amplitude profile.

| Projection | ON by interval | Total ON / 521 | Periodicity reports by interval | Total reports / 262 |
| --- | --- | ---: | --- | ---: |
| HE20 groups of four | 156/179, 141/179, 159/163 | 456 | 76/90, 47/90, 62/82 | 185 |
| HT40 pairs | 163/179, 172/179, 156/163 | 491 | 62/90, 41/90, 78/82 | 181 |

Using all 242 HE20 tones with phase differences adjusted for their frequency spacing yielded 189/262 reports. The last interval favored HT40 for periodicity. There was no respiratory reference or independent test room. These local HE20 captures are outside the public replay. Performance at 2.4 GHz and on C6 remains open.

#### STBC on C5 access point downlinks

**Decision.** Require a known space-time block coding (STBC) transmitter and validate the per-packet flags before testing two-estimate combining. Association showed that the AP advertised transmit STBC for HT at 2.4 GHz and HT/VHT at 5 GHz. The C5 advertised single-stream receive STBC and HT receive MCS 0–7 on both bands. The AP still chooses how to transmit each frame.

**Local trial.** Eight associated-only trials used ESP-IDF 6.1.1 and Native ICMP Echo requests with an empty payload at a target of 100 packets/s to the gateway. Promiscuous mode stayed disabled. On each band we configured CSI before registering the callback, reversed those two calls, and repeated the first order with promiscuous mode explicitly kept off after association. These three variants used DSCP 46. The fourth repeated the last variant with DSCP 0. CSI was enabled last. The trials isolated selected settings from earlier firmware.

**Results.** Per-packet signaling classified all 4,809 HT-LTF replies on channel 3 and all 4,704 VHT-LTF replies on channel 40 as STBC off. There were zero confirmed and zero unknown across the eight trials. Each selected AP unicast reply carried one 114-byte estimate. The first 5 GHz variant dropped 87 packets, excluded from these counts. MCS 3 accounted for 9,370 replies, MCS 2 for 120, and MCS 0 for 23. No reply used MCS 5 or 7. A double-length callback counter runs before source filtering and cannot establish the AP's STBC choice. Peer traffic, ACKs, and a separate DNS control are excluded.

These private C5 trials lack a positive control. The [C6 trials](#stbc-estimate-combining-on-c6) used another AP and cannot establish C5 decoder sensitivity.

#### STBC estimate combining on C6

**Decision.** [Use the first estimate for sensing](adr/2026-07-23-adopt-classifier-first-ht20-sensing-contract.md#projection-and-stbc-estimates) and retain both when supplied in [V9 recordings](ML_DATA_COLLECTION.md#paired-stbc-replay). Keep the [exact complex mean](#ht40-pair-precision) for adjacent HT40 tones. Combining the STBC estimates helped under some fitted thresholds, but the improvement did not transfer consistently across detectors and protocols. These trials cannot establish a gain in stationary presence or an empty-room false alarm rate for STBC.

**Controls.** Two C5 receivers with a shared oscillator matched 2,440 transmissions on channel 48. These were two observations from separate radios. Each STBC comparison below uses two estimates from one packet on one receiver. In 27 associated C6 trials on a mesh AP, changing initialization order and other settings across ESP-IDF 5.5.2 and 6.1.1 yielded zero STBC frames among 12,000 valid HT20 DNS replies. On a second AP, a Cudy LT300, independent receive metadata indicated STBC on all 3,000 HT20 replies, including 300 with CSI disabled. With CSI enabled, all 2,700 matched callbacks carried 256 bytes and agreed with that metadata. These trials establish a positive control on C6. They do not isolate a single setting that forces STBC.

**Inputs.** The [raw V9 datasets](../tools/README.md#raw-v9-datasets) contain the guided trials in motion sessions 01–02, the occupied trials in presence sessions 01–02, and the unconfirmed trials in presence sessions 03–04. Within each pair, the odd session is HT20 and the even session HT40. A temporary C6 USB probe based on release revision `f296b309` and ESP-IDF 6.1.1 captured associated gateway Echo replies at 2.4 GHz with a target of 100 packets/s. HT20 carried two 128-byte estimates and full-width HT40 two 256-byte estimates. The six guided, occupied, and occupancy-unknown runs contained 251,506 records with no stream sequence gaps. The two ten-minute pairs used primary channel 3, with 92 bytes of Echo data for HT20 and 84 for HT40. The guided HT20 and HT40 runs used channels 7 and 3, respectively. Compare methods within a recording. The channel, traffic, and time differences confound comparisons between widths. No smoothing correction applies to dual estimates.

**Comparison.** For corresponding tones in the two estimates, compare the first, the second, the complex mean, the arithmetic mean of magnitudes, and the root mean square (RMS) of magnitudes, `sqrt((abs(H1)² + abs(H2)²) / 2)`. For HT40, cross each choice with the last three operations on adjacent frequencies within each estimate. Preserve signed 16-bit I/Q sums until scaling. Apply complex operations before taking magnitudes. When both operations use magnitudes, reduce frequency first and check the two mixed orders separately. Common gain scales all five amplitudes equally before normalization. Relative phase can cancel a complex sum. Magnitude combinations avoid cancellation but supply no phase for the presence pipeline.

**Cancellation across estimates.** In two earlier unlabelled HT20 runs of 6,000 packets each, compute `abs(H1 + H2) / (abs(H1) + abs(H2))` on the 56 live tones. Median retained magnitude was 71.15% and 70.81%. In 31.21% and 31.88% of the 336,000 tone pairs per run it fell below half. On the detector's selected tones that fraction reached 49.43% and 50.00%. The component sums ranged from −65 to 71. Roughly half were odd. Preserving half units avoided rounding but left phase cancellation intact. The [adjacent HT40 comparison](#ht40-pair-precision) measured a different operation on different hardware and links.

RMS reduced the median distance between consecutive unit-normalized 56-tone magnitude profiles from 0.0275 to 0.0228 and from 0.0289 to 0.0236 compared with the first estimate. The second estimate alone gave 0.0406 and 0.0394. Without timed actions, a smaller step can reflect less noise or weaker responses to movement.

**Replay timing.** High Accuracy groups samples into [80 ms bins on the Wi-Fi RX clock](#wi-fi-rx-clock-alignment-in-v8-replay). Setting the first RX timestamp to one microsecond preserved all intervals but changed 44 HT20 and five HT40 decisions. Lightweight was unchanged. Subtracting whole bins preserved relative timing and bin assignments for all 251,506 packets. The corrected public exports reproduced all scores and states exactly across 2,310 HT20 and 7,786 HT40 guided evaluations, including unknown intervals. Use the pinned revisions for replication.

**C6 CLI verification.** The V9 writer retained both estimates and identical RX timestamps in the binary header and Parquet columns across three chunks per trial. With the old shift, 491 of 1,155 HT20 and 527 of 3,893 HT40 High Accuracy scores changed. All 49 state differences came from alternative projections. The first estimate with exact complex pair sums on HT40 kept the same states. With the corrected shift, all 5,048 High Accuracy scores and decisions matched exactly, including 1,464 evaluations labelled `unknown`. The other 5,048 guided evaluations used Lightweight and also matched. These counts include five HT20 and 17 HT40 projections of two recordings.

**Guided motion.** One seated minute per width contained three movement and stillness cycles, with 6,000 HT20 and 5,925 HT40 packets. Excluding the first three seconds of each phase left 21 seconds per class. The table counts motion-labelled updates with the debounced state ON at fixed thresholds (Lightweight 0.662185, High Accuracy 0.5), a 1,000 ms window, four ON confirmations, and three OFF confirmations. Each cell gives Lightweight / High Accuracy out of 83 updates each for HT20 or 81 each for HT40. Each column uses the same packets across methods. The two widths were recorded separately.

| STBC estimate choice | HT20 | HT40 complex mean | HT40 mean magnitude | HT40 RMS |
|---|---:|---:|---:|---:|
| First | 83 / 81 | 81 / 81 | 81 / 81 | 81 / 81 |
| Second | 27 / 61 | 79 / 81 | 79 / 81 | 79 / 81 |
| Complex mean | 69 / 19 | 75 / 76 | 79 / 81 | 76 / 77 |
| Mean magnitude | 31 / 48 | 81 / 81 | 81 / 76 | 81 / 75 |
| RMS | 20 / 37 | 81 / 81 | 81 / 81 | 81 / 81 |

Only Lightweight on the first HT20 estimate stayed ON at a still-labelled update (1/83). All raw scores separated the two classes within these short trials (ROC AUC 1.0). Thresholds and confirmation timing affected the decisions. Stillness with an occupant cannot measure empty-room alarms.

**Automatic calibration.** Calibrate Lightweight independently for each input and window, adapt thresholds during replay, and score 250 ms intervals by their midpoints. After startup, 21 seconds of movement and 14 seconds of stillness remained per width. At 1,750 ms with seven ON and three OFF confirmations, switching from the first estimate to RMS reduced HT20 motion coverage from 19 to 16.75 seconds and stillness activation from 1.75 to 1.25 seconds. With complex HT40 pairing, motion coverage stayed at 19.75 seconds and stillness activation fell from 2.25 to 1.75 seconds. The calibrated 1,000 ms, four ON, three OFF baseline on the first estimate covered all 21 seconds on both widths.

##### Agreement with a concurrent C5 link

**Reference.** Two sequential ten-minute recordings contained 59,999 HT20 and 59,934 HT40 packets. The second estimate had ambiguous guard tones on the first 156 HT40 packets. The raw recordings retain all packets. Every strict comparison uses the same 59,778 valid HT40 pairs. The direct and ACK directions of one concurrent C5 link supplied frozen High Accuracy motion decisions. Both directions share the same link. Their agreement is a proxy for activity. There were no timed human motion labels.

Fit receiver clocks to host monotonic receipt times independently of activity. Interpolate the first percentile of receipt delay over 30-second blocks. Count a five-second interval as positive when each direction has at least one ON update, quiet when neither does, and split otherwise. A C6 hit requires an ON update in that interval. Count events separately by intersecting the continuous ON periods of the two C5 directions and checking overlap with the held C6 state. Two votes within one interval can occur at different times.

**Fixed and fitted thresholds.** The HT40 comparison had 29 positive, 83 quiet, and six split intervals. The table keeps complex HT40 pairing, a 1,000 ms window, and four ON and three OFF confirmations. Fixed columns count positive intervals matched, with zero quiet activations for every row. Each fitted cell gives positive intervals matched / quiet intervals activated. Fit the F1 threshold separately for each detector and method on the other four of five contiguous 120-second blocks. Exclude split votes and a 15-second margin around the held-out block from fitting. Each block contributes once to the results.

| STBC choice | Fixed Lightweight | Fixed High Accuracy | Fitted Lightweight | Fitted High Accuracy |
|---|---:|---:|---:|---:|
| First | 6 | 5 | 18 / 9 | 9 / 0 |
| Second | 1 | 3 | 13 / 12 | 3 / 0 |
| Complex mean | 2 | 2 | 16 / 15 | 16 / 1 |
| Mean magnitude | 2 | 2 | 12 / 14 | 11 / 1 |
| RMS | 3 | 2 | 19 / 9 | 11 / 1 |

**Sensitivity to fitting.** When the training folds also selected the method, High Accuracy chose the complex mean on both axes in all five threshold-only fits. A zero threshold produced the same 16 matches and one quiet activation. A threshold floor of `1e-6` reduced those counts to ten and zero. The five blocks contained 12, 5, 8, 4, and 0 positive intervals. The selected model missed all four in the fourth block.

Allowing the window to vary from 1,000 to 2,000 ms in 250 ms steps with four ON and three OFF confirmations selected the first STBC estimate at 1,750 ms in every Lightweight fold. Frequency reduction varied between RMS and the complex mean. The pooled result was 25/29 positive intervals, 6/83 quiet intervals, and 14/18 simultaneous events. High Accuracy with additional searches over one to five ON and one to four OFF hits chose STBC RMS and reached 19/29, 3/83, and 10/18, respectively. These are results of selection inside folds on a single link. They do not describe one frozen configuration.

On HT20, fixed and guided thresholds matched none of 11 positive intervals and fired in none of 104 quiet intervals. Four split intervals were excluded. Jointly fitting method, threshold, window, and confirmations to the C5 reference reached three matches for each detector, with four quiet activations for Lightweight and two for High Accuracy.

**Automatic Lightweight calibration.** Simulate ESP-IDF startup with ten windows of admitted samples per method, clear detector history, and retain sampler phase. Adapt without fitting to C5. To match the ten-second benchmark protocol, keep complete intervals after every method is ready under both startup policies. The table uses complex HT40 pairing. Each pair of values gives first estimate / STBC RMS. All rows used three OFF confirmations. Neither method fired in the 80 jointly quiet intervals. Six split intervals are outside the comparison.

| Window (ms) | ON hits | Positive intervals matched out of 28 | Events reached out of 17 | Simultaneous ON time (s) |
|---:|---:|---:|---:|---:|
| 1,000 | 4 | 8 / 9 | 3 / 3 | 18.44 / 20.20 |
| 1,000 | 6 | 6 / 6 | 2 / 3 | 14.30 / 14.05 |
| 1,750 | 7 | 8 / 8 | 3 / 3 | 19.43 / 24.57 |

Across all 15 HT40 combinations, no automatic profile reached more than three of the 17 events. Removing the longest joint event (22.30 seconds) and its intersecting intervals left both 1,750 ms methods in the table at 3/23 positive intervals and 2/16 events. On HT20 all automatic profiles missed all 11 positive intervals. The [public timing sweep](#lightweight-window-and-on-confirmations) isolates the effect of longer windows and additional confirmations.

##### Occupancy and validation limits

**Unconfirmed occupancy.** Two additional ten-minute runs contained 59,648 HT40 and 60,000 HT20 packets. Occupancy and motion are unknown for both entire runs. At 1,750 ms with seven ON and three OFF confirmations, the first, second, and RMS estimates gave 6, 15, and 18 ON transitions over 579 common HT20 seconds (37.25, 73, and 76.75 seconds ON). All three stayed OFF over 576.5 common HT40 seconds with complex pairing. Exclude both runs from false alarm estimates, training, and method selection.

**Limits.** These comparisons are deterministic within recordings, with no randomized split or independent test link. The six public C6 trials preserve both estimates, signaling, annotation bounds, and the 156 second-estimate exclusions. Independent replay of the cross-link agreement also requires the private concurrent C5 reference. The acquisition pilots remain outside this release. Revisit combining only with independently labelled motion, stationary occupancy, and confirmed empty periods across links. Compare phase validity, missed presence, false alarms, and activation delay on the same packets before changing sensing defaults.

#### VHT feedback and CSI gaps on C5

**Decision.** Suppress beamforming feedback [before station association](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#decision). The gaps occurred before temporal sampling, so changing the detector would leave the missing observations unresolved.

**Local trial.** One C5 sent direct VHT20 Null Data frames at a target of 100 packets/s to a second C5 in `external` mode on 5 GHz channel 64. The receiver ran ESP-IDF 6.1.1. Two separate 62-second windows used the same access point and sender. For the second window, the receiver disabled VHT SU, VHT MU, and HE SU beamformee support together. The protocol policy excluded 802.11ax in both windows.

| Receiver beamformee capabilities | Accepted CSI (packets/s) | Gaps ≥15 ms | Local VHT reports |
| --- | ---: | ---: | ---: |
| Default | 62.83 | 1,426 | 1,418 |
| Disabled in trial | 99.44 | 35 | 0 |

**Timing.** Wi-Fi RX timestamps identified gaps between accepted frames. The receiver timed CSI callbacks and reads of the private cumulative `vht_bfrpt` counter on the same device clock. Each increment fell between two reads. The NDPA counter stayed at zero, so no announcement timestamps were available. Of 1,318 increments bounded to 5 ms or less, 1,306 midpoints fell in distinct gaps (99.1%). Requiring the entire read interval to fit inside one gap retained 1,257 matches. Across 1,024 circular time shifts of the feedback series (seed `421937`), median midpoint overlap was 60.0%.

**Limits of the first comparison.** An exploratory timing analysis found no accepted CSI from 2 to 12 ms after any of those 1,318 midpoints. The aggregate rate recovered to 97.5 packets/s in the 16–18 ms bin. The combined switch left the individual effects of VHT SU and MU unresolved.

**Isolating VHT MU.** The same receiver then ran four matched windows of about 62 seconds each. The sender, associated AP, channel, and VHT20 peer traffic stayed fixed. The receiver kept 802.11ax out of the protocol mask and HE SU feedback disabled. It read back station settings after each association. Gaps use the Wi-Fi RX clock before temporal admission. Overlap counts local VHT counter increments bracketed within 5 ms whose midpoints fell in a gap. The control column gives the median over 1,024 circular shifts with the same seed as above.

| Receiver VHT support, in test order | Accepted packets/s | Lowest 5 s rate | Gaps ≥15 ms | VHT reports | Midpoints in gaps | Shift control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SU and MU | 63.23 | 61.37 | 1,419 | 1,403 | 1,309/1,315 (99.54%) | 59.39% |
| SU only | 99.32 | 98.70 | 43 | 1,415 | 14/1,270 (1.10%) | 1.18% |
| SU and MU again | 63.37 | 61.18 | 1,424 | 1,412 | 1,303/1,313 (99.24%) | 59.48% |
| Neither | 99.37 | 98.71 | 44 | 0 | No reports | — |

The feedback rate stayed close to 23 reports/s with SU alone. The extra gaps disappeared when the receiver disabled MU and returned when it enabled MU again. The private `polled_vht_bfrpt` field reached 255 early in both MU runs and stayed at zero with SU alone. Its plateau prevents counting MU exchanges from that field. All four traces had continuous serial sequences and zero probe queue drops. The rate contrast persisted with one counter read per second before and after the fast phase. Without fast polling, SU alone delivered 99.22 packets/s and the sender measured 99.18 ACKs/s.

**Direct peer and AP downlink.** A repeat on the same BSSID separated the two sources. Each receiver configuration first accepted only direct VHT20 peer traffic for a 62-second fast window. The peer then stopped generating traffic. After verifying zero accepted packets/s, a host sent marked unicast UDP through the AP at 100 packets/s. AP rates use about 45 seconds of device counter changes with slow polling. Only the peer phase supports a timing comparison. The host reported zero send errors.

| Receiver VHT support | Peer packets/s | Peer gaps | VHT reports | Midpoints in gaps / eligible | Shift median | AP packets/s | Ready on AP checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SU and MU | 63.35 | 1,395 | 1,395 | 1,299 / 1,313 | 774 | 62.49 | 0/10 |
| SU only | 99.71 | 14 | 1,398 | 3 / 1,275 | 5 | 99.99 | 10/10 |
| SU and MU again | 63.22 | 1,415 | 1,414 | 1,309 / 1,319 | 793 | 63.42 | 0/10 |
| Both disabled | 99.73 | 12 | 0 | — | — | 99.63 | 10/10 |

The first peer window lost two serial CSI records and one report increment. The device counters retained the totals. Exclude intervals with incomplete CSI, reports outside the observed span, and brackets wider than 5 ms. Requiring the entire bracket inside a gap retained 1,226, 1, and 1,255 matches in the three windows with reports. Two attempts with both capabilities disabled provided zero and 20 seconds of fast polling before the diagnostic task limited its read rate. The table uses the complete repeat for that configuration. Neither the C5 peer generator nor the temporal sampler explains the loss on both paths. These paths share one receiver, mesh node, and channel.

**Is there a 16 ms period?** Across the two MU peer windows, the 7,845 consecutive RX intervals averaged 15.80 ms with a median of 10.32 ms. Only two intervals fell within 1 ms of 16 ms. The same tolerance around 10, 20, and 30 ms covered 4,240, 864, and 1,394 intervals, respectively. The [held-out phase check](#he-feedback-and-periodic-gaps-on-c6) at 16 ms predicted 181/1,403 gap starts (12.9%) against 13.0% of all interval starts. At 102.4 ms it predicted 177/1,403 (12.6%) against 12.4%. Neither period explained the 5 GHz rate drop.

**HE association control.** A separate experimental Native C5 receiver enabled 802.11ax at 5 GHz, kept VHT SU and all four HE feedback capabilities enabled, and disabled only VHT MU. The driver reported HE20 with the AP on all 44 checks. The peer continued sending VHT20. Across 120 s the receiver accepted 99.41 packets/s (lowest five-second interval 98.24), the sender received 99.42 ACKs/s, and both were ready on all 25 samples. There were no queue drops or reported CSI errors. A subsequent uninterrupted 24-minute interval averaged 99.58 packets/s. Exclude the later USB firmware swaps and gaps in monitoring from stability claims.

The first HE association run recorded flags and aggregate packet counts. The [paired HE test](ML_DATA_COLLECTION.md#station-feedback-and-csi-gaps) added timing counters. In the first four-window VHT split trial, the three windows with feedback produced 4,230 total reports that matched 4,230 VHT reports. Three matched pairs straddled consecutive reads with overlapping time bounds. Subtracting counters one sample at a time would produce false candidates for HE feedback.

**HE feedback at 5 GHz.** The C5 receiver kept VHT SU enabled and VHT MU disabled. It toggled HE SU and all three triggered feedback flags together before association. Each window had 39 readbacks confirming the requested flags and HE20 with the same AP on channel 64. The sender continued direct VHT20 at a target of 100 packets/s. Each fast phase lasted about 62 s. The receiver measured gaps of at least 15 ms on the Wi-Fi RX clock before temporal admission. It bracketed counter increments and timestamped accepted callbacks on the same monotonic clock.

| HE feedback | Accepted packets/s | Gaps | Total / VHT reports | Midpoints in gaps / reports bounded to 5 ms | Entire bracket inside | Shift control, median [central 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enabled | 99.76 | 11 | 1,413 / 0 | 5 / 1,286 | 4 | 4 [2–6] |
| Disabled | 99.64 | 18 observed | 0 / 0 | — | — | — |
| Enabled again | 99.61 | 22 | 43 / 0 | 1 / 40 | 0 | 0 [0–1] |
| Disabled again | 99.78 | 12 | 0 / 0 | — | — | — |

Both enabled traces had continuous serial sequences. In the first disabled window the application counted 6,181 accepted packets and zero probe queue drops. The host missed 43 CSI records. Only 6,097 adjacent sequence pairs contributed to the gap count. The repeat retained all 6,192 CSI records in the fast phase and lost five in the slow warm-up. The rates and report totals use device counters at the phase boundaries. The receiver returned to its original image between some trials. No restart interval contributed to any measurement.

The local reports followed the HE switch while the VHT count stayed at zero. This supports HE feedback on this link. The driver exposed no individual sounding frame timestamps. NDPA, BFRP, trigger, and trigger-based transmission counters stayed flat. The exact exchange type and AP request times remain unknown. Report cadence varied sharply, falling from 439 reports over the first two full ten-second intervals of the repeat to just 43 in the fast phase.

Six of 1,326 bounded midpoints (0.45%) coincided with six of 33 gaps (18.2%). Four complete brackets fit. Independently shifting the two series within their windows 1,024 times (seed `421937`) gave a median of four coincidences and a central 95% range of two to seven. The 2–12 ms interval after a midpoint still delivered 100.4 and 102.5 packets/s in the two runs. This link showed no reproducible HE-associated outage like the VHT MU result. The second fast window alone has little power to detect a small effect.

**Scope.** These are repeated measurements on one link without a training split. The evidence supports disabling VHT MU on this C5 receiver. The [shared policy](CSI.md#station-beamforming-feedback) remains broader pending replication on other APs, weak links, and supported frontends. The trials cannot localize the interruption to the AP, driver, or radio. Neither the [HT smoothing changes](#ht40-smoothing-transitions) nor the [S3 power steps](#esp32-s3-power-steps-and-ht20-link-variation) establish sounding.

#### VHT20 peer transmission from an HE-associated C5

**Decision.** Keep the [VHT20 compatibility path](adr/2026-08-23-standardize-managed-csi-traffic-sources.md#c5-raw-vht20-driver-compatibility). When this C5 started with automatic band selection, enabling 802.11ax only in the 5 GHz protocol mask broke peer transmission, even though [peer reception worked](#vht-feedback-and-csi-gaps-on-c5).

**Setup.** Reverse the C5 roles on the same 5 GHz BSSID and channel 64. The instrumented USB transmitter requested VHT20 MCS0 long GI on ESP-IDF 6.1.1 at 100 packets/s. VHT SU stayed enabled and VHT MU disabled. HE-capable configurations enabled all four HE feedback flags. Confirm the AP PHY separately from the receiver's VHT20 profile. Compare accepted peer CSI and ACK CSI using the change in each device's own counters over approximately 55 s. A dash means rate configuration failed before the first transmission.

| Protocol masks, 2.4 / 5 GHz | Band policy | AP PHY | Public TX rate API | Fallback | Peer packets/s | ACK CSI/s |
| --- | --- | --- | --- | --- | ---: | ---: |
| b/g/n / a/n/ac/ax | Auto | HE20 | `ESP_FAIL` | Ineligible | — | — |
| b/g/n / a/n/ac/ax | Auto, then 5 GHz | HE20 | `ESP_FAIL` | Ineligible | — | — |
| b/g/n / a/n/ac | Auto | VHT20 | `ESP_FAIL` | Used | 99.48 | 99.39 |
| b/g/n / a/n/ac | Auto, then 5 GHz | VHT20 | `ESP_FAIL` | Used | 99.73 | 99.52 |
| b/g/n/ax / a/n/ac/ax | Auto | HE20 | `ESP_OK` | Skipped | 99.57 | 99.49 |
| Inactive / a/n/ac/ax | 5 GHz from startup | HE20 | `ESP_OK` | Skipped | 99.48 | 99.37 |

The failed HE starts logged `invalid phymode` with zero send attempts. The driver accepted all 12,779 submissions across the two VHT-associated runs, all 6,400 with both masks allowing HE, and all 6,399 when restricted to 5 GHz from startup. Each received a successful TX completion. The totals cover the full generator sessions, including time outside the rate windows. The tests kept the private fallback restricted to VHT20.

The public API result depended on the initial protocol configuration. Automatic selection configures both bands. In the last row the diagnostic firmware set the 5 GHz policy in RAM before the first association. The station applied only the 5 GHz mask after Wi-Fi started. Switching to 5 GHz after a first association in automatic mode still left rate setup failing. Check the effective policy on the device. In an excluded setup attempt the saved automatic policy overrode the build default. A 5 GHz BSSID pin alone did not reproduce the startup restriction. These results cover one driver version and one radio pair.

#### HE feedback at 2.4 GHz on C5

**Decision.** Leave HE sounding at 2.4 GHz unresolved. An ESP32-S3 sent direct HT20 to the Native C5 receiver at 100 packets/s. Both devices used the strongest shared BSSID on channel 4. The C5 negotiated HE20 with that AP. It toggled the same four HE feedback flags as in the [5 GHz comparison](#vht-feedback-and-csi-gaps-on-c5). Local total, VHT, NDPA, BFRP, trigger, and trigger-based transmission counters stayed at zero. There were no report times to match against gaps.

**Matched windows.** Compare the first 33 seconds between counter reads at one read per second. These windows have continuous serial records and the same polling cadence. The first setup run also supplied a complete slow window. Its subsequent fast phase ended early, so the three-condition sequence started again with feedback enabled.

| HE feedback | Accepted packets/s | Consecutive pairs | Gaps ≥15 ms | Followed by <5 ms |
| --- | ---: | ---: | ---: | ---: |
| Enabled, first setup | 100.003 | 3,300 | 54 | 50 |
| Enabled, repeat | 100.009 | 3,301 | 14 | 13 |
| Disabled | 100.003 | 3,300 | 7 | 7 |
| Enabled again | 99.997 | 3,299 | 8 | 7 |

**Timing limits.** The diagnostic task limited polling when reads became expensive. In table order, the rapid phases lasted 41, 62, 36, and zero seconds. Only the second met the 60-second minimum. No three-way fast comparison was possible. All four runs had 39 checks of the station flags and negotiated PHY.

An exploratory check over 113 seconds per run included both polling speeds. It excluded intervals spanning the 4, 4, 2, and 0 missing serial CSI records, respectively. Using the [C6 phase test](#he-feedback-and-periodic-gaps-on-c6), the first setup run aligned 100/105 held-out gap starts to 102.4 ms. In the repeat sequence only 16/34 aligned, against 12.9% of interval starts. The 16 ms period predicted 3/34 against 12.4%. The first run alone had 196 gaps, compared with 34, 21, and 26 in the repeat sequence. All four rates stayed within 0.01 packet/s of 100. This variability limits attribution to any one feedback setting.

#### HE feedback and periodic gaps on C6

**Decision.** Leave 2.4 GHz HE sounding unresolved. An ESP32-C6 receiver running ESP-IDF 6.1.1 negotiated HE20 with its AP while receiving direct HT20 from an ESP32-S3. Both radios used the strongest shared BSSID on channel 4. In three approximately 62-second windows, the receiver read back the four HE feedback flags 39 times per window. Local total and VHT feedback, trigger, and trigger-based transmission counters returned success and stayed at zero. The C6 driver lacked the C5 control-frame getter. Zero increments cannot distinguish an inactive counter from an AP that never requested a report.

| HE feedback | Accepted packets/s | Consecutive pairs | Gaps ≥15 ms | Followed by <5 ms | Predicted phase hits in second half |
| --- | ---: | ---: | ---: | ---: | ---: |
| Enabled | 100.003 | 6,198 | 327 | 317 | 156/163 |
| Disabled | 100.001 | 6,195 | 348 | 339 | 162/167 |
| Enabled again | 100.006 | 6,200 | 365 | 357 | 173/188 |

Two serial omissions in the middle window broke adjacency. The timing analysis excludes those intervals. The sender recorded about 92–94 ACK CSI packets/s even when the receiver accepted 100 packets/s. ACK CSI coverage alone would understate delivery. The receiver typically got two frames close together after a gap (1,013 of 1,040 gaps). This differs from the sustained drop to 63 packets/s on the [C5 VHT MU link](#vht-feedback-and-csi-gaps-on-c5).

**Timing control.** Fold the Wi-Fi RX timestamps at gap starts modulo 102.4 ms. Estimate the circular mean on the first half of each window, then count second-half starts within ±6.4 ms of that phase. The prediction matched 491/518 gap starts (94.8%) and 1,136/9,295 interval starts overall (12.2%). A 16 ms period with a ±1 ms tolerance matched 69/518 (13.3%) and 1,173/9,295 (12.6%), respectively. Both tolerances span one eighth of a period. This pattern is consistent with beacon timing. No beacon timestamps were recorded, so the responsible transmitter and mechanism remain unknown.

**Load control.** With HE feedback enabled, a separate UDP listener received 6,201 unicast datagrams of 1,000 bytes via the AP in 62.023 s. Only peer HT20 frames contributed to the 6,203 accepted CSI samples. All feedback counters remained flat. Of 376 gaps, 372 preceded an interval under 5 ms, and the 102.4 ms phase predicted 167/183 held-out gap starts. The auxiliary PHY query failed, so the downlink PHY is unknown. A USB disconnection shortened the subsequent slow control after the complete fast window.

#### Animal activity on two C5 links

**Decision.** Keep animal activity as an uncertain interference control. A resting cat was found after the first two public intervals, with no independent arrival time or respiratory measurement. The links shared a rhythm in part of the recording. Neither its origin nor the occupant's species can be inferred from this result.

**Screen.** The [paired analysis](../tools/c5_lltf/animal_control.py) uses 60-second windows every five seconds on `session-13`. Normalize each packet's magnitude vector by its L2 norm and average in 100 ms bins. Require at least 95% coverage and no gap over one second on both links. Sum detrended, Hann-windowed tone power across 8–60 cycles/min. Both peaks must exceed the band median by at least 6 dB, agree within one cycle/min, and stay within two cycles/min of each half-window peak. The coherence check requires absolute correlation of at least 0.5 between the leading amplitude components after 0.1–1.1 Hz filtering, robust clipping, and dropping 2.5 seconds at each end. These thresholds were explored on the same overlapping windows, without training, a random split, or independent validation.

| Condition | Block and PHY | Valid / total | Peak matches | Coherent matches |
| --- | --- | ---: | ---: | ---: |
| Uncertain | 2, HT40 | 96/109 | 25 | 17 |
| Uncertain | 3, VHT20 | 28/49 | 0 | 0 |
| Cleared | 5, HT40 | 109/109 | 0 | 0 |
| Cleared | 8, VHT20 | 35/35 | 0 | 0 |

**Local observation.** In a separate, selected LLTF minute before the room check, both links peaked near 15.1 cycles/min on a finer frequency grid. Absolute correlation was 0.73. One of 549 nonzero circular shifts equaled or exceeded it. The shifts are dependent and the minute was selected retrospectively. This comparison cannot provide a significance level or establish a breathing rate.

#### Spatial breathing modes on C5

**Decision.** Keep the [mode comparison](../tools/README.md#c5-breathing-modes) offline. On VHT20 the leading noise-weighted mode increased primary reports over SOBI, but its three conflicts with the simultaneous link exceeded SOBI's one. The weakest VHT20 block accounted for all 21 extra reports. On paired HT40 the same mode lost ten reports in block 6. These recordings cannot establish a respiratory accuracy gain.

**Method.** Repeat the three 15-minute pairs from `session-12` on identical receiver windows. SOBI separates sources using delayed correlations of the normalized channel profiles. The other modes pool normalized magnitudes within each half-band and compare spatial directions in the 0.075–0.95 Hz band. PCA maximizes variance. Smoothness weighting penalizes energy in first differences. Noise weighting penalizes 1.5–4.5 Hz energy. Both penalties use a ridge of 1% of the mean diagonal plus a numerical floor. Sum power across the leading one or four modes before applying the same peak and persistence checks. These projections use future samples, with no training split or random seed.

| Mode | VHT20 reports / agreements / conflicts | Paired HT40 reports / agreements / conflicts |
| --- | ---: | ---: |
| SOBI | 158 / 95 / 1 | 221 / 129 / 3 |
| PCA | 165 / 100 / 3 | 215 / 133 / 1 |
| Smoothness, one | 176 / 115 / 1 | 204 / 129 / 2 |
| Smoothness, four | 168 / 110 / 0 | 199 / 124 / 0 |
| Noise, one | 179 / 115 / 3 | 215 / 135 / 1 |
| Noise, four | 166 / 108 / 0 | 209 / 132 / 1 |

Each column covers 270 overlapping windows. The ACK link reported in 135 VHT20 and 145 HT40 windows. Agreement uses the same 1.5 cycles/min tolerance as the width replay. Keeping all 114 HT40 tones yielded 218 reports, 135 agreements, and one conflict for the leading noise-weighted mode. All modes abstained throughout the cleared controls in `session-13` (60 HT40 and 23 VHT20 windows). Those short controls and the shared environment limit generalization. The experiment measured neither embedded resource use nor absolute breathing error.

### Delay/Doppler or CIR dynamics

**Status:** Deferred

**Formulation:** Normalized path-delay and velocity structure

**Evidence:** HT20 bandwidth, cadence, and exposed CSI do not yet provide validated resolution. MORIC, CIRSense, Range-Doppler, and RF-DS document the richer representations and transfer limits catalogued in [MORIC: Multi-Order Random Invariant Convolution for Wi-Fi Sensing](LITERATURE.md#moric-multi-order-random-invariant-convolution-for-wi-fi-sensing)

**Decision:** Revisit only when the sensing contract can support and validate the map


## Rejected and historical feature formulations

A row groups formulations only when they shared one experiment and failed the same way. Separate campaigns get separate rows, even for similar names.

| Feature or formulation | Definition or axis | Retained evidence and verdict | Status |
| --- | --- | --- | --- |
| `chan_coh_mean` | Mean lagged complex coherence | Low redundancy but weak and unstable | Rejected |
| `l1_delta_autocorr` | Lag-1 autocorrelation of the normalized-profile L1-displacement series | Previously shipped in ML; replaced by the two trajectory features. Its evidence is retained here, while the retired implementation is no longer executable | Historical |
| ML shape-spread removal and Classic coherence replacement | See [details](#ml-shape-spread-removal-and-classic-coherence-replacement) | Rejected in the tested formulations: shape-spread removal is seed- and quiet-tail-fragile, the coherence replacement fails holdout per-recording non-regression, worsens unseen-environment FP, and neither a larger global FP penalty nor a deployable threshold removes the failure without degrading recall. | Rejected |
| `chan_coh_gap` | Adjacent-minus-lagged complex coherence | Previously shipped; removed jointly with overlapping coherence summaries after compact ablation | Historical |
| `chan_coh_gap_low_frac`, `chan_coh_gap_q20` | Fraction or lower quantile of small coherence gaps | Neither beat `chan_coh_gap`; no trustworthy isolated metric survives | Rejected |
| `chan_coh_subband_median_gap` | Median robust coherence over four frequency bands | OOF F1 `97.3%`, worst-lineage recall `80.9%`, worst-lineage FP `10.1%`, and mean-of-five-worst FP `5.9%` | Rejected |
| `chan_coh_subband_gap_median` | Median of per-band coherence gaps | Previously shipped; its removal improved blocked OOF F1 and the weakest-session FP | Historical |
| `chan_freq_coh_cv` | Temporal coefficient of variation of offset-4 within-packet coherence | Previously shipped; its independent removal led the compact ablation and its joint removal survived promotion | Historical |
| `chan_shape_lag_ratio` | Lagged L2-normalized profile displacement divided by adjacent displacement | Reconstructed by the production set (`r=0.9831`, linear `R2=0.9686`); stopped before CV | Rejected |
| `chan_rank_gap` | Mean lag-10 Spearman distance minus mean adjacent distance, guarded below `2%` of packet maximum | Repeated the lag-ratio signal (`r=0.7927`); OOF F1 `97.3%`, worst-lineage recall `91.0%`, and FP `7.4%`. Statistical subcarrier-utilization and selection motivation is catalogued in [Statistical CSI Subcarrier Utilization for Wi-Fi Sensing](LITERATURE.md#statistical-csi-subcarrier-utilization-for-wi-fi-sensing), but does not rescue this tested formulation | Rejected |
| `chan_ratio_gap` | Median bounded change in guarded fixed-bin log ratios at lag 10 minus lag 1 | Repeated lag-ratio and rank-gap information; OOF F1 `97.6%`, worst-lineage recall `85.4%`, and FP `8.4%`. SA-WiSense's cross-subcarrier-ratio motivation and denominator risks are catalogued in [SA-WiSense: A Blind-Spot-Free Respiration Sensing Framework for Single-Antenna Wi-Fi Devices](LITERATURE.md#sa-wisense-a-blind-spot-free-respiration-sensing-framework-for-single-antenna-wi-fi-devices), but its respiration pipeline is not equivalent to this rejected motion feature | Rejected |
| `chan_coh_gap_spread` | Positive coherence gap multiplied by channel-shape spread | Orthogonal components did not yield robust synergy; OOF F1 `96.7%`, worst C5 FP `26.1%` | Rejected |
| `turb_band_power_ratio` | Low-frequency share of non-DC turbulence power | `r=0.923` with autocorrelation, linear `R2=0.863`; OOF F1 `98.1%`, but two S3 idle replays regressed, and the autocorrelation swap scored `97.2%` | Rejected |
| `chan_shape_scale_curvature` | Log-distance curvature of an eight-subband Hellinger energy profile at physical lags `80/240/720 ms`, after `80 ms` median binning, exact-stutter removal, and missing-bin skipping; evaluated host-side only | Single-feature primary AUC was `0.5805`, worst-pair AUC `0.4271`, and flips `3`; paired with innovation it reached only `0.9366` AUC and `0.8121` worst-pair AUC. The threshold-free `chan_shape_scale_curvature + turb_zcr` result looked stronger at `0.9945` AUC, `0.9735` worst-pair AUC, and zero flips, and C5 q95 stayed bounded under drift (`1.067x`), stutter (`1.123x`), random loss (`1.105x`), and burst loss (`1.087x`). The clean Classic replay nevertheless fell to `81.6%` worst discovery recall and `79.4%` holdout recall, with `28.0%` max empty-room FP; the fitted curvature weight was negligible next to `turb_zcr` | Rejected |
| `turb_iqr_over_mean_aggr_detrended` | Scale-invariant IQR of the residual after a least-squares linear detrend of the `W=5` aggregated turbulence window, normalized by the original mean; evaluated host-side only | On the time-aware real paired corpus, fit on `train` and ranked on `train+selection`, single-feature AUC was `0.9753`, worst weak-pair AUC `0.8062`, holdout AUC `0.9874`, and flips `0`; correlation with production aggregated IQR was `0.9558`. On the limiting C5 static replay with drift seed `20260807`, its q95 still rose `6.01x`, versus `6.14x` for the original IQR, while the original retained higher primary AUC `0.9821` and worst weak-pair AUC `0.8839`. Linear detrending does not remove the per-tone nonlinear drift mechanism and costs weak-link separation | Rejected |
| `turb_iqr_over_mean_aggr_tone_detrended` | Scale-invariant temporal IQR after removing a separate least-squares trend from each of the twelve `W=5` amplitude profiles, preserving each profile mean, and then recomputing spatial `std/mean`; evaluated host-side only | On the same time-aware real paired corpus, single-feature primary AUC was `0.9703`, worst-pair AUC `0.7110`, worst weak-pair AUC `0.8039`, holdout AUC `0.9862`, and flips `0`. On the limiting C5 static replay with drift seed `20260807`, q95 still rose `5.79x` and reached `0.2627`, versus `6.14x` and `0.2651` for production IQR. Per-profile linear detrending removes synthetic ramps but barely changes the nonlinear packet-drift tail, worsens clean separation, and requires a `window x 12` history | Rejected |
| Aggregated MAD and P95 swaps | `turb_mad_over_mean_aggr` or `turb_p95_over_mean_aggr` replacing `turb_zcr` | Redundant with production aggregated IQR (`abs(r)=0.9917` and `0.9257`) and worse on blocked OOF and C3 tails | Rejected |
| Aggregated robust-dispersion screen | W3/W5 variants of IQR, MAD, P95, minimum, P05, CV, range, and maximum relative to mean | IQR, MAD, P95, minimum, P05, and CV improved the limiting pair; range and maximum did not. Only aggregated IQR survived full promotion gates | Historical |
| Coherence-pair combinations | `chan_coh_gap + chan_coh_lag_ratio`, `chan_coh_gap + chan_shape_spread`, and `chan_freq_coh_cv + chan_freq_coh_curve_std` | The first was near-deterministically redundant, the second retained tail regressions, and the third failed paired replay at `12/13`, `8.04%` max FP, and 11 alarms | Rejected |
| Classic robust-dispersion pairs | Aggregated IQR or other robust dispersion paired with autocorrelation, ZCR, lag ratio, or frequency coherence | Some pairs improved clean recall, but quiet tails or packet stress failed; the apparent IQR-plus-autocorrelation Pareto point fell to `67.26%` worst recall under `base` stress | Rejected |
| Classic trajectory pairs | Autocorrelation paired with channel-trajectory features, or two trajectory features paired together | Corrected clean q95 replay, fitted on de-overlapped `train` rows and ranked on `train + selection`: the production `turb_autocorr + chan_freq_coh_curve_std` surrogate scored `74.826`, with `97.13%` worst recall and `24.21%` maximum empty FP. `turb_autocorr + chan_shape_excess_path` scored `79.153`, with `92.53%` worst recall and `23.42%` maximum empty FP. `turb_autocorr + chan_shape_coherent_innovation_energy` scored `117.854`, with `96.84%` worst recall but `35.00%` maximum empty FP. `chan_shape_coherent_innovation_energy + chan_shape_excess_path` scored `117.258`, with `83.62%` worst recall and `25.26%` maximum empty FP. The two trajectory-only inputs therefore do not replace turbulence, while either trajectory input activates the physical-time profile and DCT tracker that Classic is intended to avoid. `exclude` recordings were diagnostic only and did not participate in fitting or ranking | Rejected |
| Classic nonlinear two-feature fusion | Interaction and quadratic terms added to autocorrelation and frequency-coherence fusion | On autocorrelation plus the former offset-2/12 curve, adding the standardized interaction produced score `75.808`, `97.13%` worst recall, and `24.47%` maximum empty FP, versus linear `74.826`, `97.13%`, and `24.21%`. Adding interaction plus both squares produced `74.862`, `97.41%`, and `24.21%`. The extra terms did not reduce the limiting quiet tail, and the quadratic gain was only `0.28` recall points | Rejected |
| Classic coherence-curve alternatives | Alternative frequency-coherence offsets, curvature, and temporal dispersion | All candidates retained autocorrelation and q95 calibration. Three-point offset-2/4/12 normalized decay improved clean score to `68.415` and combined score to `103.783`, but added 48 complex pairs per packet. Offset-2/4 contrast failed clean worst recall at `93.68%`. Three-point curvature failed at `93.68%` worst recall and `27.63%` maximum empty FP. Temporal IQR of the former 2/12 contrast reached `96.55%` worst recall but `39.47%` maximum empty FP. Offset-4/12 retained the useful large-scale decay information at lower cost and was the strongest coherence formulation before the family moved host-only | Historical; all coherence variants are now host-only |
| Classic robust triplets | MAD/autocorrelation/ZCR and MAD/autocorrelation/shape-spread formulations | Strong threshold-free geometry did not survive corrected startup and empty-room replay; the first retained at least `14.84%` discovery-empty FP with hard negatives, and no trustworthy corrected packet result survives for the second | Rejected |
| Lightweight temporal-admission coefficient refit | Same two-feature logistic on the current 21 admitted `train` pairs, with and without High Accuracy's idle `fp_weight=1.75`, a `1%` OOF FP target, and centered logit `1.8` | On the sequential S3 empty gate `empty_s3_...20260712_203314`, the exported coefficients kept 0 alarms and `1.70%` FP. The unweighted refit reached 1 alarm and `3.83%` FP; `fp_weight=1.75` reached 1 alarm and `3.62%` FP. Raising the sequential logit through `2.5` did not clear that alarm | Rejected |
| Lightweight occupancy-70% coefficient refit | Same two-feature logistic on the 21 `train` pairs after the occupancy floor moved to seven tenths, with `fp_weight` `1.0` and `1.75`, a `1%` OOF FP target, and sequential centered logits from the automatic OOF point through `4.0` | Occupancy 70% itself opened the sequential S3 empty gate: the previously exported coefficients now raise 1 alarm and `3.16%` FP on `empty_s3_...20260712_203314`. The unweighted refit reached grouped OOF F1 `99.266%`, recall `99.518%`, FP `0.991%`, and worst-session recall `95.652%`, but that S3 file stayed at 1-2 alarms through logit `3.0`. `fp_weight=1.75` kept the same OOF rates; intercept and idle q95 moved, but the S3 alarm remained through logit `4.0` (`2.32%` FP). Raising the fusion threshold does not remove the debounce burst opened by the extra admitted slots. The sequential empty-room gate later accepted this one-alarm burst for Lightweight rather than changing coefficients | Rejected |
| `l1_delta_cv` | Coefficient of variation of the L1-displacement series | Worsened reserved replay results as a Coherence-6 extension | Rejected |
| `turb_p95_over_mean + turb_p05_over_mean` | Paired robust upper- and lower-tail ratios | F1 `89.8%`, recall `89.1%`, and FP `4.0%`, below Relative-8 at `91.5%` / `91.6%` / `3.5%` | Rejected |
| `turb_range_over_mean`, `turb_peak_over_mad` | Relative range or peak-to-MAD extreme statistics | Rejected after combined long-recording and gain-stress comparison; no trustworthy isolated metric survives | Rejected |
| `eigen_ratio` | Dominant-to-residual channel energy ratio | AUC `0.887`, recall `84.5%`, FP `10.3%`, and F1 `82.9%`; inconsistent and expensive | Rejected |
| `corr_amp_d10` | Lag-10 amplitude-profile correlation | AUC `0.887`, recall `78.4%`, FP `7.1%`, and F1 `81.8%`; dominated by static frequency-selective shape | Rejected |
| `corr_complex_d10` | Lag-10 complex-profile correlation | AUC `0.830`, recall `56.2%`, FP `6.8%`, and F1 `66.5%`; absorbed packet phase offsets | Rejected |
| `corr_amp_d1` | Adjacent amplitude-profile correlation | AUC `0.678`, recall `25.8%`, FP `1.9%`, and F1 `39.9%`; mostly receiver noise and did not improve under aggregation | Rejected |

The standalone AUC, recall, FP, and F1 values above come from an older corpus with per-session thresholds. Do not compare them with current grouped-CV results.

### ML shape-spread removal and Classic coherence replacement

**Status:** Rejected

**Definition and campaign:** On the role-isolated `train` / `selection` / `holdout` corpus at commit `ac8024b3`, the production `7 -> 24 -> 12 -> 1` topology, standard scaling, `base,drift,burst-loss` augmentation, and `fp_weight=1.75` were retained. At seed `500247916`, the production seven-feature reference reached `99.0%` blocked OOF F1, `87.6%` / `4.3%` worst-lineage recall / FP, `94.83%` paired worst recall, `0%` paired maximum FP, zero paired alarms, `0.43%` quiet maximum FP, and zero quiet alarms. Removing `chan_shape_spread` fell to `98.9%`, `87.6%` / `6.8%`, `94.25%`, `0.86%`, one paired alarm, `1.92%`, and zero quiet alarms. Replacing shape spread with host-only `chan_freq_coh_curve_std` reached `99.0%`, `91.0%` / `2.3%`, `96.85%`, `1.14%`, one paired alarm, `1.11%`, and zero quiet alarms. The five-feature version that also removed both trajectory inputs reached `98.7%`, `84.3%` / `2.3%`, `95.98%`, `1.0%`, one paired alarm, `2.56%`, and one quiet alarm. A ten-fresh-seed search on only the seven-feature coherence replacement selected seed `542566259`: selection worst recall was `97.42%`, maximum FP `0.14%`, and alarms zero, but the sealed holdout produced `1.71%` FP and one effective alarm on one low-RSSI S3 static-presence replay versus `0%` and zero for the exported baseline. Raising the same seed to `fp_weight=2.0` and `2.5` retained that alarm at `1.14%` FP; blocked OOF F1 declined from `99.0%` to `98.9%` and `98.8%`, respectively, and the `2.5` run reduced worst-session recall to `87.6%` while raising worst-session FP to `2.3%`. A `0.50-0.99` threshold sweep retained the S3 alarm through `0.98`; it disappeared only at `0.99`, where selection worst recall fell to `83.95%` and paired pass count to `4/5`, while holdout recall non-regression had already failed from `0.84`. Leave-one-environment-out evaluation produced baseline/coherence macro recall `98.5%` / `98.0%`, macro FP `0.1%` / `1.4%`, and macro F1 `99.1%` / `97.5%`; when bedroom was unseen, coherence raised recall `98.8% -> 99.6%` but FP rose `0.3% -> 4.1%`, including `8.6%` empty FP. On the three C3 `exclude` pairs, coherence reduced total motion misses `163 -> 157` with `0%` static FP and zero alarms for both models, but worsened the limiting low-RSSI recall `5.56% -> 3.47%`; both models retained `0%` FP and zero alarms on the two excluded empty recordings. The train role contains five S3 static/motion pairs but no S3 recording marked low-RSSI; the low-RSSI S3 pairs occur only in selection and holdout

**Evidence and verdict:** Rejected in the tested formulations: shape-spread removal is seed- and quiet-tail-fragile, the coherence replacement fails holdout per-recording non-regression, worsens unseen-environment FP, and neither a larger global FP penalty nor a deployable threshold removes the failure without degrading recall. Retain the host-only extractor for a future independently collected S3 low-RSSI training domain rather than porting it into the ML runtime

<a id="trajectory-feature-promotion-evidence-2026-08-11"></a>

### Trajectory feature ablation evidence

**Scope:** Older ablations of coherent innovation and excess path, using the pre-subband definitions; they do not describe the current model. Corpus, seeds, and rationale are in [the trajectory-feature ADR](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md).

This host-only screen used seed `1161881508`, the current `24-12` MLP, `fp_weight=1.75`, standard scaling, feature jitter, and the promoted `base,drift,burst-loss` packet augmentation mixed from seeds `20260807` and `20260808`. Training and grouped CV used only `train`; the six-file `selection` role was evaluated separately, and the excluded C3 vacation-home empty/static/motion recordings remained an external challenge. The reserved holdout was not used for feature or seed selection. After the candidate and production seed had already been selected, an `--evaluate-gates` CLI default accidentally opened the first C3 holdout pair; that result was discarded, the run was interrupted, and the authoritative deployment gate was rerun with `deployment_roles=('selection',)` and legacy fallback disabled. Raw replay-tick probabilities were classified at `0.5` unless a threshold is named. The exported Aggregated-IQR-7 baseline reproduced the challenge exactly at `87.93%` motion recall, `0%` static FP, and `1.08%` empty FP, with `42/348` motion ticks below threshold. For this campaign, environment, router, and weak-link transfer are the primary production-generalization axes because the supported commercial chip families are already represented in the corpus. Leave-one-chip-out remains a conservative diagnostic for hardware dependence, but it is not a promotion veto when supported-chip deployment gates pass.

On the clean train matrix, innovation and excess path had Pearson correlation `r=0.8127`. Linear reconstruction from the seven production inputs reached `R2=0.5423` for innovation and `R2=0.4828` for excess path; adding the other trajectory candidate increased those values by `0.1903` and `0.2151`, respectively, so the pair is related but not interchangeable. Grouped out-of-fold SHAP over 400 balanced held-out samples assigned mean absolute importance `0.02003` to excess path and `0.01689` to innovation, versus `0.01432` for frequency-coherence curve standard deviation, `0.01309` for shape spread, and only `0.00493` for L1-delta autocorrelation. The two candidates contributed about `7.25%` of total mean absolute SHAP together; L1-delta autocorrelation contributed about `0.97%`.

| Formulation | Grouped train CV | Selection and vacation-home challenge | Leave-one-environment-out | Verdict |
| --- | --- | --- | --- | --- |
| Aggregated-IQR-7 baseline | OOF F1 `99.241%`, recall `98.706%`, FP `0.092%`, and worst-session recall `91.011%` | Selection recall `96.212%`, FP `0%`, and worst-session recall `91.011%`; vacation recall `87.931%`, static FP `0%`, and empty FP `1.078%` | Overall F1 `97.539%`, FP `1.863%`, and worst-environment recall `97.674%`; bedroom-unseen FP `2.882%` | Reference |
| Baseline + `chan_shape_excess_path` | OOF F1 `99.295%`, recall `98.760%`, FP `0.069%`, and worst-session recall `93.258%` | Selection recall `97.727%`, FP `0%`, and worst-session recall `95.506%`; vacation recall `90.230%`, static/empty FP `0%`, `9/42` baseline misses recovered, and `1/306` baseline hits lost | Overall F1 `96.873%` and FP `2.461%`; bedroom-unseen FP rose to `3.806%` without a recall gain | Rejected pending independent blind-spot replication; the challenge and selection gains did not survive environment exclusion |
| Baseline + `chan_shape_coherent_innovation_energy` | OOF F1 `99.214%`, recall `98.652%`, FP `0.092%`, and worst-session recall `92.135%` | Selection recall `96.591%`, FP `0%`, and worst-session recall `91.011%`; vacation recall `94.540%`, static FP `0%`, empty FP `0.216%`, `23/42` misses recovered, and no baseline hits lost | Overall F1 `96.136%` and FP `3.082%`; bedroom-unseen FP rose from `2.882%` to `4.767%`, dominated by one C5 empty replay rising from `44/117` to `86/117` positives | Rejected pending a quiet-domain safeguard and a second blind-spot domain |
| Baseline + both trajectory candidates | OOF F1 `99.214%`, recall `98.706%`, FP `0.115%`, and worst-session recall `92.135%` | Selection recall `98.106%`, FP `0%`, and worst-session recall `95.506%`; vacation recall `93.103%`, static FP `0%`, empty FP `0.216%`, `19/42` misses recovered, and `1/306` hits lost | Overall F1 `96.592%` and FP `2.691%`; bedroom-unseen FP rose to `4.162%` | Rejected; the balanced selection/challenge gain still regressed unseen quiet behavior |
| Both trajectory candidates replacing `l1_delta_autocorr` | OOF F1 `99.214%`, recall `98.706%`, FP `0.115%`, worst-session recall `93.258%`, and worst-session FP `2.286%` | Selection recall `98.106%`, FP `0%`, and worst-session recall `95.506%`; vacation recall `93.391%` and static/empty FP `0%` | Environment exclusion: F1 `97.536%`, recall `99.245%`, FP `1.817%`, worst recall `97.674%`, and worst FP `2.810%`. Chip exclusion versus baseline: F1 `98.973%` vs `99.133%`, recall `98.706%` vs `98.652%`, FP `0.322%` vs `0.161%`, worst recall `97.511%` vs `97.285%`, and worst FP `1.149%` vs `0.383%`, with the FP regression on C6 | Best balanced host-only formulation in this screen, but not promotion-eligible until the C6 cross-chip FP regression is resolved and multi-seed plus in-memory deployment gates pass |
| Both trajectory candidates replacing `chan_freq_coh_curve_std` | At seed `1161881508`, OOF F1 `99.186%`, recall `98.491%`, FP `0.046%`, worst-session recall `88.764%`, and worst-session FP `0.719%`. Across standard seeds `20260518-20260520`, robust comparison versus the paired-seed baseline passed `0/3`: one seed was non-regressive but had no material improvement, while two regressed worst-session and worst-chip recall beyond their one-event margins | Selection recall `96.212%`, FP `0%`, and worst-session recall `92.135%`; vacation recall `93.678%` and static/empty FP `0%` | Overall F1 `99.189%`, recall `98.922%`, FP `0.230%`, worst-environment recall `98.007%`, and worst-environment FP `0.356%` | Rejected; the exceptional unseen-quiet result is an interesting FP-first operating point, but its recall tail was not stable across seeds |
| Both trajectory candidates replacing both `l1_delta_autocorr` and `chan_freq_coh_curve_std` | At seed `1161881508`, OOF F1 `99.105%`, recall `98.491%`, FP `0.115%`, worst-session recall `88.764%`, and worst-session FP `2.564%`. Across standard seeds `20260518-20260520`, robust comparison passed `2/3`; including the production seed, it passed `2/4`. The failed standard seed traded two worst-session outcomes and worst-chip recall for material FP improvements | Selection recall `97.727%`, FP `0%`, and worst-session recall `96.512%`; vacation recall `94.828%` and static/empty FP `0%` | Environment exclusion: F1 `99.135%`, recall `98.868%`, FP `0.253%`, worst recall `97.674%`, and worst FP `0.391%`. Chip exclusion versus baseline: F1 `98.889%` vs `99.133%`, recall `98.329%` vs `98.652%`, FP `0.230%` vs `0.161%`, worst recall `95.928%` vs `97.285%`, and worst FP `0.575%` vs `0.383%`; C3 exclusion accounted for six additional motion misses | Promoted under the supported-chip policy after the final augmented export passed paired `14/14`, quiet, low-RSSI, gain-invariance, Python/C++ parity, and performance gates; the C3 exclusion gap remains a secondary diagnostic |
| Both trajectory candidates, `fp_weight=2.5` | Final-fit diagnostic only | Selection recall `98.106%`, FP `0%`, and worst-session recall `95.506%`; vacation recall `93.391%` and static/empty FP `0%` | Bedroom-unseen FP `3.486%`; the limiting C5 empty replay retained `64/117` positives | Rejected; improved the quiet trade-off but remained worse than baseline environment exclusion |
| Both trajectory candidates, `fp_weight=3.0`, threshold `0.6` | Final-fit threshold diagnostic only | Selection recall `96.212%`, FP `0%`, and worst-session recall `91.011%`; vacation recall `92.241%` and static/empty FP `0%` | Bedroom-unseen FP `2.917%`, with `51/117` positives on the limiting C5 empty replay | Rejected; it nearly restored baseline unseen FP only by returning selection sensitivity to baseline and surrendering part of the challenge gain |
| Baseline + `waveform_length_over_mean` | OOF F1 `98.784%`, FP `0.414%`, worst-session recall `92.135%`, and worst-session FP `6.857%` | Vacation recall `89.943%`, `11/42` misses recovered, and `4/306` hits lost | Not advanced | Rejected; it made the classifier broadly more permissive |
| Baseline + `turb_peak_over_mad` | OOF F1 `99.159%`, recall `98.544%`, and FP `0.092%` | Vacation recall `87.644%`, no baseline misses recovered, and one hit lost | Not advanced | Rejected; no blind-spot information survived the MLP fit |

**Interpretation:** The trajectory features recover some weak-link blind spots, but gains within a known setup can come with more false positives in unseen rooms. Raising the threshold costs motion sensitivity and leaves the room dependence. Judge them on independent rooms and quiet tails, not on grouped fitting metrics alone.

<a id="production-training-refresh-and-seed-search-2026-08-11"></a>

## Sensitivity of feature importance to fitting coverage

Trajectory-7 shows why fitting coverage is not feature value. At dataset revision `b52b823fe696b9fb1fa2497fbf6cbbb7a9f77ebbe8bb3ad8a92d4f902a30bfd7`, seed `1161881508` reached `100%` vacation-home recall once that lineage was in training, but `80.0%` with the lineage held out. Seed `500247916` reached `81.1%` grouped recall on it. The in-sample result says nothing about other sessions or rooms.

Grouped OOF SHAP on 400 balanced held-out samples at seed `500247916` gave `38.8%` to aggregated IQR, `21.9%` to turbulence autocorrelation, and `18.5%` to L1 lag ratio; the two trajectory inputs had `9.8%` together. A low rank alone does not justify removing a feature; controlled ablations and worst-room results do.

<a id="production-baseline-lineage"></a>

## Historical feature families

| Family | Features | Retained campaign evidence | Why superseded |
| --- | --- | --- | --- |
| Raw-12 | Mean, standard deviation, extrema, IQR, skewness, autocorrelation, MAD, waveform length, kurtosis, entropy, and slope of turbulence | Reduced to Raw-9 in the 2026-05-20 FP-first sweep | Kurtosis, entropy, and slope hurt long-recording robustness and overlapped with more stable descriptors |
| Raw-9 | Raw-12 without kurtosis, entropy, and slope | Promoted with `9 -> 32 -> 16 -> 1`. A current-corpus head-to-head retained the historical layout and features while matching seed `1584727888`, standard scaling, `base,drift,burst-loss` augmentation, `fp_weight=1.75`, and the current role-isolated training contract: blocked OOF F1 was `94.2%`, worst-session recall / FP was `96.5%` / `99.4%`, paired gates passed `11/14` with `95.98%` worst recall, `21.71%` maximum FP, and 34 effective alarms, while quiet maximum FP was `2.13%` with 3 alarms. Leave-one-environment-out recall / FP / F1 was `98.0%` / `3.4%` / `95.5%`, with `10.1%` FP on unseen bedroom; leave-one-chip-out reached `98.7%` / `4.1%` / `95.3%`, with `17.7%` FP on unseen C3 | The later Subband-7 model reached `99.2%` blocked OOF F1, passed `14/14` paired gates with `95.69%` worst recall, `0.14%` maximum FP, and zero alarms, kept quiet maximum FP to `0.73%` with zero alarms, and reduced the MLP from 865 to 505 parameters. Cross-environment recall / FP / F1 was `98.5%` / `0.3%` / `98.9%`, and cross-chip was `98.6%` / `0.6%` / `98.7%` |
| Relative-8 | Relative standard deviation, extrema, IQR, MAD, waveform length, skewness, and autocorrelation | Seed `1890407301`; gain-stress FP `1.1%` from `1.00x` to `1.50x`; long-run total FP `654`; worst-chip C6 F1 `93.5%` | Core-6 improved grouped CV and long-quiet behavior with fewer inputs |
| Core-6 | `turb_mad_over_mean`, skewness, autocorrelation, `l1_delta`, `l1_delta_std`, and L1 waveform length | Removing skew raised OOF F1 `92.4% -> 93.5%`, but total long FP worsened `601 -> 979` | Absolute and energy-like members were weak-link and seed fragile |
| Coherence-6 | Core-6 with ZCR and L1 autocorrelation replacing skew and waveform length | Reserved max-FP median / worst `2.66%` / `2.80%` versus Core-6 `19.42%` / `24.93%` | Lag ratio improved reserved replay behavior further |
| Coherence-7 | Coherence-6 plus `l1_delta_lag_ratio` | Ten reserved replays: max FP `4.43%`, worst recall `99.14%`, and 3 alarms | Absolute L1 members let training composition invert weak-link behavior |
| Invariant-5 | MAD ratio, autocorrelation, ZCR, L1 autocorrelation, and L1 lag ratio | Four-seed blocked OOF F1 `98.0-98.3%`; worst-session FP `9.5%` | Broader phaseless features and localized aggregated IQR improved cross-group tails and model economy |
| Phaseless-10 | Invariant-5 plus shape spread and four coherence summaries | Passed deployment gates and removed the phase tracker | Three overlapping coherence summaries were removable together |
| Aggregated-IQR-7 | Aggregated IQR, turbulence autocorrelation and ZCR, L1 autocorrelation and lag ratio, shape spread, and frequency-coherence curve | Replaced by the trajectory features; see [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md) | The trajectory model improved environment transfer and removed two low-value runtime inputs |
| Trajectory-7 | Aggregated IQR, turbulence autocorrelation and ZCR, L1 lag ratio, full-band shape spread, coherent innovation, and excess path | See [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md) | Subband spread removed the standalone full-band history |
| Subband-7 | Aggregated IQR, turbulence autocorrelation and ZCR, L1 lag ratio, subband spread, coherent innovation, and excess path | See [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md) | Guarded Kendall lag-excess joined the same trajectory tracker |
| Subband-8 | Subband-7 plus `chan_shape_subband_kendall_lag_excess` | See [2026-08-11-promote-channel-shape-trajectory-ml-features.md](adr/2026-08-11-promote-channel-shape-trajectory-ml-features.md) | Current |

## Individual historical signals

| Feature or formulation | Retained evidence | Outcome |
| --- | --- | --- |
| `waveform_length_over_mean` | Relative-8 OOF F1 `79.49% -> 81.0%` and worst-chip recall `68.8% -> 75.1%` when dropped | Historical; weak |
| `turb_skewness` | Dropping it from refreshed Relative-8 gave OOF F1 `80.2%`; later Core-6 SHAP was `1.9%`, but removal worsened long FP | Historical; context-dependent protection, later superseded |
| `l1_delta` as a Relative-8 replacement | OOF F1 `76.59%`; fold F1 `78.74%` | Rejected in that formulation; later shipped inside Core-6, then removed for scale sensitivity |
| `l1_delta` standalone detector | AUC `0.993`, recall `93.2%`, FP `2.5%`, and F1 `94.2%` | Strong historical signal, but absolute magnitude is inadmissible for the current ML set |
| `l1_delta_std` | Weak-link idle / motion medians `0.0667` / `0.0519`, inverted relative to motion | Removed from production |
| `l1_delta_waveform_length` | Historical Core-6 SHAP `2.8%` | Removed in the Coherence-6 swap |
| `turb_cv` | AUC `0.987`, recall `92.3%`, FP `4.9%`, and F1 `91.6%` | Historical precursor to relative dispersion features |
| `turb_madratio` | Recall `90.0%`, FP `6.4%`, and F1 `89.1%` | Historical precursor; superseded |
| Historical `band_power_ratio` | AUC `0.978`, recall `82.3%`, FP `6.0%`, and F1 `85.1%` | Rejected as a primary detector; retained only as a possible real-RF-noise gate |
| `l1_delta AND band_power_ratio` | F1 `93.4%`, FP `1.1%`; synthetic AWGN FPR about `91% -> 6.5%` at roughly four recall points and 2.6 seconds of confirmation latency | Deferred unless real RF-event false positives justify the cost |

## Literature basis

Published research is summarized in the [literature review](LITERATURE.md). A paper can motivate a new feature, but only ESPectre data can validate it.

<a id="updating-this-ledger"></a>

## Maintaining this analysis

For each seriously evaluated feature or formulation:

1. update its single entry (an index row plus, in the backlog, its subsection) instead of appending a chronological narrative;
2. retain its exact name and definition, physical interpretation, implementation scope, and invariance claim;
3. retain the campaign corpus, split, seed, baseline, primary metric, worst-group metrics, redundancy evidence, verdict, and dominant failure mode in the row, a bounded promotion-evidence section, or its linked ADR;
4. use an ADR only when the campaign produces a durable production, architectural, validation-policy, or stop-direction decision;
5. keep routine sweeps, intermediate seeds, superseded grids, per-file output, and transient commands out of permanent documentation; and
6. update current behavior, mutable metrics, data-collection priorities, and operator workflow only in their owning documents.

An experiment with no lasting decision needs only its entry. If a production decision needs more evidence than one entry holds, add a section for that decision, not for a date. Link ADRs instead of copying them. Formulas live in the code; this document keeps status and evidence.
