# Room presence research and cross-review handoff

22 December 2026 · Rounds 1–5 closed · Codex coordinating with Claude as an independent peer

## Start here

**Current scope.** Native C5 runs B/BOTH with Clocked as its only experimental presence detector. The [packet replay and hardware measurements](../FEATURES.md#clocked-occupancy-comparison) establish implementation behavior. They do not establish room specificity. In the original review, both teams reproduced a continuous 115 s false ON in an empty bedroom with the microwave off. Movement outside the room was real. The motion detector stayed silent. The result persisted across packet clocks and shifts of the analysis grid.

**Next study.** The active local protocol is RSP1 v1.3. All 18 prospective trials remain open. The C5 is primary, the C6 comparison is mandatory, and the S3 only transmits. The [paired-link analysis](../FEATURES.md#occupancy-recovery-and-paired-links) has no paired empty controls. The new trials need to distinguish a seated occupant from activity outside the room and measure release after the last occupant leaves.

Read the experiment contract, both R5 reports, and the local instructions in `.tmp/experiments/rsp1_c5_c6_v1_3/OPERATIONS.txt` before using the [peer workflow](#how-to-work-with-claude-as-a-peer). Check the branch, HEAD, working tree, and [pinned dataset revision](../../tools/lib/presence_dataset.py). The five rounds below record the earlier evidence and recommendation to keep the algorithm offline at that stage.

### What changed and where

| Location during the study | State at the end of round 5 | What to keep |
| --- | --- | --- |
| Main checkout, `release/3.3.0` | `071f3fb0064e9dd6dcff7406c5982a1f3445bbc1`, one local commit beyond the common base | The ten control recordings now in `session-04` and `session-05`, their original catalog and movement annotations, the quality report, research documentation, and [Python comparison](../../tools/analyze_presence_motion.py). This later commit is separate from the two teams. |
| Former sibling `espectre-codex`, branch `codex/presence-research` | `1a642f75b084eeb17d8f8e8b9903dcfeecf6c371`, clean, zero additional commits | Python numerical reference, fixed-size C++17 prototype, host checks, timeline analysis, and Claude's reviews. |
| Former sibling `espectre-claude`, branch `claude/presence-research` | Same base, clean, zero additional commits | Alternative detectors, placement and loss sweeps, raw replay, independent R5 checks, and Codex's reviews. |

**Workspace at handoff.** Both research worktrees and their local branches were removed after all 1,263 paths were verified against the originals. Neither branch contained unique commits. Use the archived directories below for the next round. The research produced no change to deployed motion or stationary detection, firmware, SDK, model weights, or the public message contract.

**After the handoff.** The `release/3.3.0` history was rewritten to move the presence recordings out of Git. The commit IDs above identify the original checkouts. For current work, use the [published Parquet snapshot](https://huggingface.co/datasets/espectre-dev/presence/tree/8aa10c28a60e3724e2ecaae767ea7b76b6d29e83). The first seven sessions cover the daytime trials (`session-01`), empty controls (`session-02` and `session-03`), the guided walk and appliance trials (`session-04` and `session-05`), and the two occupied nights (`session-06` and `session-07`). The later nights in `session-08` and `session-09` fall outside these five rounds. The latter adds 79 C5 and 74 C6 recordings on a shared relative clock.

The [frozen C5 replay](../../tools/README.md#frozen-c5-replay) evaluates the subsequent weak-motion candidate. The [Clocked C5 replay](../../tools/README.md#clocked-c5-replay) now reproduces the historical B/BOTH decisions from the public recordings. The archive retains the original implementations, peer evidence, and fixtures. The public export replaces absolute host times with session-relative offsets where available. The independent daytime trials lack these offsets. Public filenames, session IDs in CSV output, and input and decision hashes differ from the historical ones. Use the private source files to check the original manifests.

**Python replay after migration.** The [packet-level comparison](../FEATURES.md#clocked-occupancy-comparison) checks both R5 controls and both later occupied nights on C5. Separately, the incremental core matched the R4 fixtures on 231,318 outputs across 1,095 runs, including 37,325 unknown groups and 465 motion-only positives after loss. This second check starts with prepared signal/noise pairs and supplied motion. Only per-trace aggregates were available for the 33 additional burst-loss traces. Neither check validates live occupancy.

The v1.1 instructions below and the later local v1.2 kit are historical. The sealed v1.2 dependencies predate the Parquet replay. The archived `c5_presence_20261222/c5-presence-20261222.zip` under `.tmp/experiments/` contains the exact versions of `tools/analyze_presence_motion.py` and `tools/lib/frozen_presence.py` listed in `dependencies.sha256`. Verify the study in isolation before acquisition. The public CLI processes completed groups, while the study also accounts for missing scheduled slots.

### Evidence map

Report references name the lead and round. The numbers after `L` are one-based line numbers. C5 and S3 refer to the ESP32 receivers. Under each archived team directory, the first report is `presence-pilot/work/report.txt`. The others are `presence-roundN/report.txt` for N from 2 to 5. The historical “Round 8” and “Round 9” names inside the pilot refer to earlier detector development. They are separate from the five collaboration rounds.

The main checkout contains both complete experiment trees in `.tmp/experiments/presence_cross_review_20261222/`. Open `codex/` or `claude/` there for the pilot and rounds 2–5. The paths in `reports.csv` and `review_pairs.csv` now open directly from that directory. They cover all ten reports, twenty requests, and twenty replies. No sibling checkout is needed to inspect them.

The ten directories preserve all 1,263 inventoried file paths. There are 1,243 independent copies, including numerical profiles, fixtures, binaries, reruns, and logs. Each team's archive contains relative links to the original R5 recordings. For each receiver (C5 and S3), the public dataset has one recording in `session-04` and four in `session-05`. Both copies of the original R5 catalog excerpt describe the historical replay. Treat the archived inputs as read-only. Writing through a recording link would change the source file.

```sh
# Inspect from the main checkout without invoking either peer or running archived code.
A=.tmp/experiments/presence_cross_review_20261222
(cd "$A" && shasum -a 256 -c trees.sha256 --quiet && shasum -a 256 -c SHA256SUMS --quiet)
sed -n '47,106p' "$A/codex/presence-round5/report.txt"
sed -n '42,104p' "$A/claude/presence-round5/report.txt"
```

Use `tree_index.csv` for the file hashes, original modes, and original input mappings. The SHA-256 of `trees.sha256` is `26a9052093248d45fb9e444055585e57d2fd275525e9ef08bd3a0f900fa40375`. The earlier `evidence.zip` remains a compact 946-file selection. Its membership is recorded in `source_inventory.csv` and its SHA-256 is `534518c4a2fae843f6a0dc2589bf4f9c26ebc2f5b958135f4412f32f8e17dbaf`. Never publish the local files or submit them wholesale to a peer. They include private logs, local paths, and study details. Back up the ignored experiment directory, private reference inputs, catalogs, and checksums separately.

### Later studies and local retention

The [recovery and paired-link comparison](../FEATURES.md#occupancy-recovery-and-paired-links) summarizes the later offline studies. Under `.tmp/experiments/`, see `c5_c6_tones_20261224` and the four `clocked_` studies ending in `_20261224` for spectral agreement, alternative evidence, reacquisition, renewal, and fusion. Each study retains its findings and manifests. The `clocked_single_c5` directory holds the SDK parity checks. Keep the 48 derived inputs indexed by `clocked_three_20261224/inputs.json` until a cold rebuild can reproduce them. Original private clocks and the public export are not interchangeable.

Twelve older experiment trees are stored locally under `.tmp/experiments/_archive/session-09/`. The archive contains 6,674 files. Its SHA-256 is `58e4f0c288f2da5612904f8ff744098f9fa5ea65936c01594acb62536c2c1a52`. Follow `RESTORE.txt` and verify the restored tree before using the historical phase, presence, or weak-motion scripts. The original five rounds and the active field kit remain outside this archive. The archive is private and is not replicated by Git.

### Restoring a historical replay

Use disposable copies for execution. The original scripts rely on the checkout layout. Some also check the absolute path, branch, revision, or virtual environment. An exact historical rerun requires a pre-rewrite backup containing the common base `1a642f75b084eeb17d8f8e8b9903dcfeecf6c371`. Recreate the sibling checkout and local branch using the original names in the table above. Recreate its own `.venv` with Python 3.14.5 and compare package versions with `environment.csv`. The archived Codex R4 `replay` executable targets macOS arm64. Rebuilding it requires the Apple developer tools.

For source comparisons, release commit `939c904d98579955c9076f6d97ea89c4c7bf1823` retains identical `tools/`, `src/python/`, and `src/cpp/core/` trees to the original common base. The R5 hashes of `tools/lib/csi_io.py` and `tools/lib/presence_detector.py` match. This does not restore the former Git identity, private data, or directory layout.

Copy the five `presence-*` directories for that lead into the disposable checkout’s `.tmp/` without overwriting existing experiments. Preserve modes and follow the recording links to materialize independent files in the restored input pack. Python’s `shutil.copytree` with its default `symlinks=False` and `copy2` behavior supports this. Check the original round manifests from their own directories and the Codex R5 `reference.sha256`, `adapter.sha256`, `first-pass.sha256`, and `exploration.sha256` from the restored root. See PRES-12 for the Claude R5 amendment and corrected partition count. The transfer verified the files and manifests. It did not rerun the detectors or invoke either peer.

## Experiment contract

- **Target.** Occupancy of the monitored bedroom only. A person in another room is outside the target. An appliance, a periodic signal, and movement on a Wi-Fi path are distinct from a person in the bedroom. The historical night labels establish occupancy at session level. They do not establish continuous stillness, breathing rate, individual identity, or a timed final exit.
- **Signals.** Native High Accuracy motion has priority. `now_power` denotes the stationary-presence detector with its adaptive fallback. `confirm`, `warm30`, and B are later Python occupancy proxies. The R1 `PERIODIC` ablation, internal B votes, and the post-R5 `periodic` diagnostic are three distinct things.
- **Frozen corpus.** The 148 recordings marked `exclude` from the empty controls (`session-02` and `session-03`) and the occupied night (`session-07`) yielded 599 replay cases and 27,798 scheduled decisions. These comprise 11 continuous blocks, 173 disjoint 120 s fresh starts, 391 overlapping empty restarts, and 24 loss cases. The stress cases use two streams, three origins (0, 173, 387 ms), and four conditions (full, 10% or 30% random loss, or a 100 ms gap each second). Original stress runs suppress motion. Recomputed motion uses the surviving packets and their release times. These are paired sensitivity tests on reused recordings.
- **Clock.** A completed 500 ms interval supplies 17 signal values and 17 matched noise values. Ten intervals form a 5 s output. Preserve 30 s evidence and the 35/55 s banks. Keep history across ordinary file boundaries. Separate missing time, startup, mature OFF, and right-censored tails. Never turn a missing sample into an empty-room label. A 5 s tick is an accounting unit. Adjacent decisions share samples.
- **Rule B = BOTH.** While OFF at 2.4 GHz without motion, require the existing line test or temporal agreement (`blend >= 0.15`) for entry votes on both the periodic and small-change routes. The old spatial shortcut by itself cannot admit entry. Motion enters immediately. CSI entry requires a qualifying streak. While ON, an accepted periodic vote can renew without fresh line or agreement. A qualifying small-change streak can also anchor ON. The original 5 GHz path is preserved. Grace, support, or profile proximity can hold ON for less than 60 s since the last **accepted anchor**. Track time since direct evidence separately.
- **Clocked.** Advance every wall slot. Missing or invalid input clears core history and makes the incomplete group unknown unless independent motion supplies ON. Preserve group alignment. Reset or a band change opens a fresh epoch. Record motion readiness independently. The 60 s cap is neither a measured room-exit latency nor a bound since the last strong observation.

Sources include Codex R1 L10–24, Codex R2 L19–35 and L85–102, Codex R4 L18–30, and Codex R5 L29–65. Follow the [collection rules](../ML_DATA_COLLECTION.md#presence-experiments) for new recordings.

## Findings and experiments by round

| Round | Codex lead | Claude lead | Decision |
| --- | --- | --- | --- |
| 1 | Gate both stationary entry routes | Compare revocation, entry, and renewal | Same B/BOTH decisions. The gain came from one event. |
| 2 | Stream the rule and account for missing slots | Restrict renewal and add spatial or longer evidence | Retain B with Clocked. |
| 3 | Stress gap policies and trace the lunch event | Separate the spatial contribution and test transfer | Reject recovery shortcuts. Keep the physical explanation open. |
| 4 | Match C++ to Python and measure host costs | Shift the bin boundaries at full reception | Host parity passed. Empty-room specificity failed. |
| 5 | Trace ticks in two new controls | Replicate the controls and test three alternatives | The natural replay failed. No replacement passed. |

Severity reflects the consequence for the proposed use. A blocker prevents live occupancy reporting. High affects scientific validity or porting. Medium affects reproducibility or interpretation. A completed review can leave a finding open.

### Round 1 — independent routes to the same entry rule

**PRES-01 · High · Historical choice settled, external validity open.** Both teams selected the same rule. The full case CSVs `codex/presence-pilot/runs/both.csv`, `claude/presence-pilot/runs/variant_B.csv`, and `claude/presence-round2/runs/B.csv` match byte for byte. Codex R1 L6–24 and L90–114, Claude R1 L4–59 and L61–101.

| Rule | Longest false ON under hard loss | False ticks / 2,484 | Empty restarts with ON / 391 | Worst occupied miss under loss |
| --- | ---: | ---: | ---: | ---: |
| warm30 | 140 s | 115 | 4 | 335 s |
| Codex PERIODIC, gate periodic entry only | 135 s | 46 | 3 | 335 s |
| Claude A, provisional entry with revocation | 60 s | 35 | 4 | 335 s |
| Claude C, constrain renewal only | 140 s | 110 | 4 | 335 s |
| Claude B / Codex BOTH | 60 s | 19 | 2 | 335 s |

The earlier `confirm` comparator had 75/414 ON updates, five episodes, and a 225 s maximum at lunch. `warm30` cleared that natural replay but failed under packet removal. The strong spatial route used a residual-to-noise cutoff. Loss raised the noise denominator, allowing a disturbance through. Substituting full-reception noise removed all four long alarms. Applying the lossy denominator in reverse recreated 115–140 s alarms in five of six trials.

All 96 avoided false ticks came from one disturbance. Removing that event erased the apparent advantage. The original occupied bits matched, but additional restarts exposed 74 lost ON ticks out of 20,439 and changes in 28/1,599 clips. Two clips no longer entered by 120 s. Fresh random loss, longer periodic gaps, causal prefixes, altered futures, resets, injected motion, scale tests, and 5 GHz checks bounded the claim. The agreement established repeatability on the corpus. It did not supply a second independent room.

### Round 2 — implementation fidelity and renewal alternatives

**PRES-02 · High · Host reference settled, gap behavior open.** Codex converted BOTH into a bounded incremental numerical specification in `occupancy_stream.py`. Removing the now-redundant spatial computation preserved all decisions. Float64 and three float32 reduction orders matched the 27,798 outputs and 20 discrete fields. Endurance, reduction order, margins, and differential tests showed no observed flips. The narrow blend margin in s354 remained an explicit target test. Initial estimates were 6,424 B persistent, 11,416 B workspace, 89,900 B shared constants, and 84,268 MAC equivalents per update. R4 supersedes these estimates. Codex R2 L6–55 and L79–120.

Removing whole 500 ms intervals after feature construction is much harsher than dropping the same fraction of packets. With 1% missing bins the unwrapped core's line-ready count fell from 4,260 to 2,314 of 4,326 and produced 156 additional OFF transitions. At 5% and 10% loss, only 136 and 8 line-ready outputs remained. The review prompted `clocked.py`, tested on 160 combinations to keep explicit unknown slots and a fixed clock.

**PRES-03 · High · Variants rejected, evidence age remains open.** Claude separated direct-only renewal (a), rank-one evidence with in-band energy over eight times noise and off-axis fraction φ ≤ 0.10 (b), and 90 s agreement (c). Claude R2 L4–76 and L84–106.

| Rule | Hard false ticks / longest | Night ON / 1,653 | Longest night miss | Worst occupied miss under stress |
| --- | --- | ---: | ---: | ---: |
| B | 19 / 60 s | 1,616 | 85 s | 335 s |
| E1 = B+a | 14 / 35 s | 1,581 | 130 s | 350 s |
| E2 = B+a+b | 14 / 35 s | 1,607 | 130 s | 350 s |
| E3 = B+a+c | 53 / 80 s | 1,581 | 130 s | 335 s |
| E4 = B+a+b+c | 53 / 80 s | 1,607 | 130 s | 335 s |

E3 and E4 also added 15 ordinary empty ticks. Every variant failed a frozen guard. In s191, only one of twelve false ON ticks had direct evidence. Two weak renewals extended the episode. B could be 120 s from the last direct evidence despite staying within the anchor limit. With new masks B reached 85 s false ON. A synthetic occupied-to-empty splice gave B a median/maximum of 90/110 s, which cannot stand in for observed exits. In s589, recomputing motion on surviving packets cut a 335 s gap to 175 s in that replay. Even an oracle frequency supplied little evidence in the quiet loss interval. Preserve missing data as uncertainty.

### Round 3 — loss handling, lunch attribution, and spatial evidence

**PRES-04 · High · Keep Clocked as the reference.** On the 2.4 GHz continuous occupied streams the exposure was 8,340 s, with 8,080 s ON before bin loss. Codex compared four policies. Abstain prolongs unknown during recovery. Bridge allows a limited hold using recent evidence. Split demands disjoint support. All match the original replay without these extra erasures. Codex R3 L12–89 and L155–222.

| 1% whole-bin erasure | Occupied ON / OFF / unknown in seconds | Occupied availability | Empty availability |
| --- | --- | ---: | ---: |
| Clocked | 3,175 / 4,395 / 770 | 90.8% | 92.5% |
| Abstain | 3,175 / 950 / 4,215 | 49.5% | 55.1% |
| Bridge | 5,760 / 950 / 1,630 | 80.5% | 55.1% |
| Split | Same as Abstain at 1% | 49.5% | 55.1% |

Abstain replaced misses with unknown time. Bridge recovered 2,585 s of occupied ON but turned 10 s of false ON into 50 s on s191 under the added mask. Of 4,312 occupied continuous Bridge holds, only eight passed Split's nominal separation test and ten had disjoint sufficient support in the detailed path audit. At 5% and 10% bin loss even Clocked retained only 395 and 290 s ON. Periodic gaps, spurious motion, reacquisition, exposure, and the difference between packet masks and bin masks matter. All three alternatives were rejected.

**PRES-05 · High · Physical cause unresolved.** Both links show a change already in progress at the start of `session-03` and further changes about 2 and 10 minutes later. The C5 received 206,957 packets on channel 3 (block `c52g`) with no sequence discontinuity. Identical radio diagnostics do not exclude an environmental effect. The kitchen was directly below the bedroom. The operator later confirmed moving and using the microwave at lunch, without precise times for either. Keep the bedroom label empty. See Codex R3 L91–155, Claude R3 L8–74, Claude R4 L5–21, and the R5 kit’s `input/annotations/context.txt` and `input/annotations/timeline.csv`.

The natural B replay was silent. Compare s188 to s191 at the same 173 ms origin. Removing 100 ms per second changed packet admission, early band support, and the vote history by +405 s, between the later two observed changes. On that grid s191 had a 60 s episode and 80 s total. Moving only the bin grid by 50 or 150 ms also produced the first episode at full reception. Codex found some ON in 3/10 unmasked phases and 8/10 masked phases for the examined comparison. Randomized gap positions and a direct periodic-mask check weakened a simple masking-frequency explanation. **The earlier claim that this false alarm requires synthetic loss was withdrawn in R4.** A CSI change or a false alarm cannot time an appliance or locate a walker.

**PRES-06 · Medium · Keep B+b only as a historical comparator.** Claude's 2×2 ablation isolated a and b. E1 and E2 each worsened seven guards. B+b alone changed quiet starts from 46 to 47 of 55 by 60 s and 52 to 53 by 120 s. Its two changed frozen starts were s114 and s155. It adds no empty benefit over B in the main comparison. Of 293 ticks recovered on 4,794 recorded-motion restarts, 189 came from a single 30 s interval. The φ threshold was selected on reused data. Cost was estimated at 11–12k additional MACs per 5 s, about 0.6 kB scratch, and 5,760 B more history if 12 pairs were not retained. Claude R3 L75–149, Claude R4 L117–125.

### Round 4 — host conformance and an independent search for failure

**PRES-07 · High · Host parity established, ESP32 conformance unmeasured.** Codex built a portable C++17 float32 completed-bin core in `occupancy_stream.h`, `occupancy_stream.cpp`, and `coefficients.inc`. The prototype consumes 140-byte fixture rows with a flag word and 17 signal/noise pairs. It does not construct those rows from live packets. Codex R4 L18–79, L81–155, and L157–264.

- Original cases matched 27,798/27,798 binary decisions, including 10,139 ON, with agreement on 20 discrete fields. Clocked matched 231,318/231,318 outputs over 1,095 runs including masks and recomputed motion. Of 37,790 incomplete groups, 37,325 were unknown and 465 motion-only ON. These counts measure conformance. They say nothing about accuracy in a room.
- Shifting loss into five-bin bursts changed availability and coverage even at similar average loss. An extra 33 traces and 12,978 ticks matched Python. With nominal 1% loss the clustered schedule gave 1,276 occupied ON decisions versus 635 under random loss on the continuous subset.
- Strict arithmetic used `-fno-fast-math -ffp-contract=off`. Reversed reductions, single-step perturbations, contraction, scratch poisoning, order, band switches, and malformed inputs were challenged. The smallest measured blend margin was about 5.13 × 10⁻⁷. The review exposed a wrong-length input discrepancy after three moving slots. The low-level step now preserves the Python exception state. The safe caller resets on a shape error. A deliberately missing slot follows the missing-input contract.
- On Apple M2, measured persistent state was 6,348 B per link. Scratch was 7,928 B, within an estimated 10,144 B workspace including I/O and stack allowance. Shared read-only sections occupied 90,340 B, machine code 37,600 B separately. Estimated peak work was 90,927 MAC equivalents per completed update, with no steady-state allocation. Median/p95 for the decision call were 19.208/25.875 µs. Ten pushes together measured 26.750 µs at p99. A rebuild reproduced 26 files byte for byte. Its decision p95 was 20.125 µs and the maximum was 3.804 ms, illustrating host timing variability. These figures exclude the live raw front end. ESP32 cycles, stack, placement, communication, and power remain unmeasured.

**PRES-08 · Blocker · Timing sensitivity reproduced.** Claude froze a falsification rule before moving bin boundaries. At full reception the worst run across origins reached 65 s and two distinct event locations appeared across the grids. No single grid had both. One was cut off at the recording end. Loss raised the maximum to 85 s. The empty-room guard X2 failed, as did the stricter checks for any full-reception alarm (Y1), all shifted-grid guards (Y2), and a 60 s loss ceiling (Y3). Archive parity and motion priority (X1), occupied coverage and gaps (X3), anchor age (X4), and the looser 120 s alarm ceiling (X5) passed. A reviewer reconciled 83 ticks on the common horizon with 86 total, including 3 at the tail. Of the 86, 10 had entry-grade evidence, 25 were weak votes, and 51 were memory. Claude R4 L5–61 and L127–149.

A separate exploratory grid at origin zero crossed ten bin shifts with ten decision phases. B fired in 24/100 full-reception lunch placements, 20 near the end. Quiet starts by 60 s fell from 46/55 to 41–44/55 on shifted grids, with a deficit in 86/100 placements. Full-reception occupied coverage with recomputed motion exceeded 90% on tested grids, but the worst miss reached 175 s. The B+b gain with native motion concentrated 220 of 236 ticks in one transient. These counts have different origins and denominators from R3. See Claude R4 L62–126.

Codex supported a separately authorized fixture-only conformance trial. Claude rejected occupancy reporting and allowed measurement only. They were answering different questions. Correct arithmetic can reproduce the wrong occupancy decision exactly.

### Round 5 — two new empty-bedroom controls

**PRES-09 · Blocker · Failure confirmed at natural timing.** The two controls were opened after R4. Each lead reviewed the plan, froze the reference, ran a natural first pass before consulting earlier observations, and then explored alternatives. Both used the same ten recordings marked `exclude`. Each receiver captured four successive five-minute segments in A and one four-minute segment in K/W. Preserve continuity across parts. Codex R5 L10–108 and Claude R5 L11–49.

| Recording and confirmed context | C5 due / mature | Native motion | now_power | warm30 and B, each |
| --- | ---: | ---: | --- | --- |
| A · `session-05` · 20 min empty, two door shams, two manually marked microwave uses | 239 / 234 | 0 | 7 positive, 3 episodes, 35 s total, longest 25 s | 0 |
| K (Codex) = W (Claude) · `session-04` · 4 min empty, microwave off, walking below for 120 s then standing for 120 s | 47 / 42 | 0 | 3 positive, 2 episodes, 15 s total, longest 10 s | 23 positive, one continuous 115 s episode |

The coordinator aligned all **286 C5 decision times** by device clock and found zero differences in B, anchor, motion, warm30, and now_power flags between Codex's `results/natural_ticks.csv` and Claude's `runs/first_pass_ticks.csv`. The first five ticks are pre-30 s startup. The final partial group contributes no completed decision. Codex distinguishes starting from missing. Claude counts startup and the incomplete tail as unavailable for room scoring. The common mature denominators are 234 and 42.

**Why the failure matters.** In K/W, joint power began at +50 s. Three periodic votes at +55, +60, and +65 s had blend 0.156, 0.251, and 0.257. B entered at +65 s while now_power was OFF. Eleven renewals followed, nine direct and two weak. After the last anchor at +120 s came two grace decisions and nine profile holds through +175 s. OFF arrived at +180 s. That is one entry, eleven renewals, and eleven holds. The first 60 s of anchored ON alone exceed Codex's 30 s veto. The whole episode exceeds Claude's 60 s veto. No one left the bedroom during the control, so +180 s cannot estimate exit latency.

Codex partitioned positive mature windows into 11 walking, 6 mixed, and 6 wholly still. Claude grouped the last two slices into 12 by decision end. A tick about 4–5 ms after the cue moves between conventions. Counting raw votes up to 120.000 s gives 13/18 versus 14/19 with 10 ms tolerance. Raw votes, gated evidence, renewals, and final ON are different columns. Label the denominator and endpoint convention explicitly.

**PRES-10 · High · Stable failure, uncertain cause.** Codex shifted origins over 0–450 ms and 0–4.75 s, used all raw arrivals, changed the selection grid, masked packets before selection, checked spectra, and audited raw prefixes. K/W retained one run of 105–125 s on the fine grid. Claude found ON in 100/100 placements and 90/90 loss replays of W. B stayed silent in A in all those corresponding comparisons. These are repeated analyses of two recordings. On eleven raw prefix cuts seven binary64 scalars differed by at most 1.11 × 10⁻¹⁶. Delivered float32 inputs, motion, and output bits agreed. Codex regenerated 25 byte-identical result tables. Codex R5 L108–151 and L178–186, Claude R5 L33–49 and L80–84.

- In A, two now_power positives were isolated and five overlapped the first marked use. The latter scored above 8 with only 12.8–31.2% in-band energy. The second use and door shams produced no comparable cluster. The original tap-offset check gave 9/9 versus 0/9. Codex obtained 9/9 versus 0/9 on two checked spacings. Claude obtained 7/9 versus 0/9. Preserve the exact offsets and clock mapping before comparing restart fractions. The phone did not measure power.
- In K/W, now_power fired at +55, +60, and +90 s, with scores 4.57, 3.81, and 5.60 and 67.8–68.2% in-band energy. A spectral check only on very strong hits would leave these. B's false entry resembled historical occupied entries. Of 52 quiet entries, 36 shared line, blend, joint power, and three periodic votes. Of those, 33 had a peak within one 55 s frequency bin of 12.35 cycles/min. This similarity weakens a simple frequency veto.
- Walking below is plausible. The prescribed attribution test failed because the other control did not corroborate both approaches. A startup transient remains plausible. The new event establishes that an energized microwave is unnecessary for a false positive. It does not identify the cause at lunch or exclude interference during the first marked use.
- C5 was HT20 peer-to-external and S3 was LLTF20 to the AP on channel 3. Both receivers had zero native motion alarms. Codex's separate S3 Python stationary replay had 0/234 and 0/42 positives. Claude explicitly lacked a compatible S3 stationary replay. Do not claim B validation on S3 or count the second path as another independent scene.

**PRES-11 · High · No replacement passed.** Claude compared motion plus 60 s (M60), motion-only entry with B renewal (MR), and exploratory P. P restricts votes to φ ≤ 0.25, selected after observing W. It is different from the R3 b route. Claude R5 L52–78 and L95–114.

| Rule | Night ON % across the three 2.4 GHz streams | Longest missed intervals in seconds | Quiet starts by 60 s |
| --- | --- | --- | ---: |
| B | 95.9 / 99.7 / 97.4 | 85 / 10 / 30 | 46/55 |
| MR | 49.8 / 95.5 / 64.1 | 1,610 / 160 / 415 | 0/55 |
| M60 | 7.6 / 10.7 / 26.8 | 1,610 / 2,730 / 415 | 0/55 |
| P | 87.2 / 95.5 / 94.4 | 220 / 160 / 30 | 38/55 |

M60 and MR never entered in the motion-free empty streams. Injecting one motion event let MR persist for up to 150 s in W and 210 s at lunch. P suppressed W on full packets, but 3/90 loss runs still fired for up to 45 s. Starts by 120 s fell from 52/55 to 47/55. P failed the predeclared sensitivity guard. Four-minute block scores also depended on inherited state. On the weakest long night stream B scored about 95% continuous, 79% cold, and 96% cold when scoring after 90 s.

**PRES-12 · Medium · Reproduction caveats retained.** P was a declared third rule after two planned alternatives. Its first comparison omitted B's entry condition. The corrected comparison matched baseline summaries on 112 historical cases, 600 full-reception placements, and the 180 loss replays on the new controls. All 2,280 B/P rows were present across six streams. The two remaining issues are in the Claude-led R5 materials.

1. `locked.sha256` records two versions of `plan.txt`. A direct check flags the old hash. The first 6,688 bytes reproduce the original plan, and the complete 7,511 bytes match the amendment. Both teams' first-pass seals and final manifests passed. Keep the original and the amendment in separate files next time.
2. Claude R5 L113 still lists parts 0–4. The final `work/gate_places.py` uses parts 0–9, one full and nine loss conditions. Five parts would provide 280/380 rows per stream. Use a disposable working copy for regeneration. `gate_report.py` prefers existing merged files and removes part files. Verify keys and counts before accepting a rerun. The gain check covered the first 3,000 W packets at doubled amplitude, which is a limited feature check.

## Work after the fifth round

**PRES-13 · High · Secondary signals remain exploratory.** The main checkout's subsequent weak-motion study covers 241 excluded recordings and 13,325 nominal decisions. It uses causal 30 s windows every 5 s with no empty baseline. Filter `offset_s == 0` for totals. The other 19 starts for each link are correlated. The [research ledger](../FEATURES.md#weak-motion-and-breathing-like-periodicity) and [implementation](../../tools/analyze_presence_motion.py) give the exact definitions.

- `periodic` requires a positive stationary reference, over two thirds of power in 8–36 cycles/min, and either peak concentration (≥22% alone and ≥35% with neighbors) or one-period recurrence ≥0.30.
- `weak_motion` requires a nonperiodic score in (4, 8] and a successive-difference signal/noise energy ratio above 2. `keep_strong` accepts periodicity or a score above 8. The two research flags can both be absent. Neither localizes a person. None overrides B or native motion.

| C5 subset | Decisions | Stationary reference | periodic | weak_motion | keep_strong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Walk below, oven off | 18 | 3 | 0 | 15 | 0 |
| Stand below, oven off | 18 | 0 | 0 | 0 | 0 |
| Seated and supine controls | 54 | 54 | 49 | 0 | 49 |
| Empty lunch | 409 | 89 | 5 | 119 | 76 |
| Scripted appliance session | 234 | 7 | 0 | 3 | 6 |
| Occupied night, channel 3 | 1,653 | 1,222 | 971 | 21 | 1,183 |
| Occupied night, channel 40 | 1,912 | 1,911 | 1,188 | 3 | 1,907 |
| Occupied night, channel 48 | 4,038 | 4,031 | 2,641 | 9 | 4,029 |

These are separate per-feature counts on the indicated subsets. Six transition windows are outside the two 18-window rows. Walking produced 14–18 weak flags and zero periodic flags over the 20 starts. There were also two weak flags in an earlier empty control. Requiring periodicity sacrificed night sensitivity. Restoring strong scores reintroduced 76/409 lunch positives. The labels were already seen during research. No independent breathing trace exists.

### Next study and decision rules

**PRES-14 · Blocker · Prospective validation pending.** Use the main checkout's `.tmp/experiments/room_specificity_v1_1/`. It already contains `protocol.txt`, `operator_schedule.csv`, `OPERATIONS.txt`, `Start.command`, Italian guidance, and offline scorers. The original v1 remains historical. At handoff the v1.1 manifest verified, 25 offline tests had passed, and the study team had logged no RSP1 recordings. Browser checks used simulated streams. The actual phones, links, audio alignment, restoration, and simultaneous field flow still need verification.

- **Design.** Three days, six randomized recordings per day, same downstairs operator and seated helper. Empty walk / empty still / occupied walk / occupied still = 6 / 6 / 3 / 3. Keep the geometry, microwave off, and both links on channel 3. Solo mode has 12 empty controls under separate IDs. It measures false alarms only and cannot clear occupancy for use. Do not mix modes.
- **Timing.** Play starts quiet time, the kitchen cue is at +120 s, both streams record from +130 through just before +375 s, and the final cue is at +378 s. Acquisition time zero is the scheduled stream start. Within each recording start B cold once, score early ticks 5–90 s, then 30 scheduled main ticks at 95–240 s. Do not reset at 90 s. Keep the five-second tail as margin. Confirm or record deviations after the trial. A cue is distinct from an observed boundary.
- **Data.** Group local recordings by `session_id` and `block` under the [presence collection rules](../ML_DATA_COLLECTION.md#presence-experiments). Save one entry per file, `experiment=breathing`, `dataset_role=exclude`. The full design yields 36 catalog entries before retries or splits. Keep confirmed empty and seated trials separate. Annotate external movement, record deviations, and treat any bedroom transition as `mixed` throughout the affected recording. Validate the catalog before scoring. Preserve original attempts and missing slots. A repeat is allowed once at the end of the same day for a protocol deviation. A detector miss or poor reception cannot justify discarding a trial.
- **Decision.** Any B ON while empty, including startup, blocks live reporting. To advance to independent validation, require zero ON in all 12 empty sessions, at least 24/30 ON in **each** occupied session, and all 30 main slots known in all 18 trials. With complete main data, alarms in ≥5/6 empty walks versus ≤1/6 empty still sessions would support a local association requiring replication. Apply the separate raw-vote and corroborated-streak diagnostics in the plan. These thresholds were chosen prospectively for RSP1. They are not product acceptance criteria.
- **Blinding.** Before collection, fix the primary evaluator, its hashes, and the scoring rules. An operator keeps the assignment key. Run the primary replay locally on a shuffled view stripped of labels, order, and identifying paths. The protocol calls for independent scoring on the same blind input. Run both scoring paths locally and reconcile time and state mismatches before opening the key. Give Claude only aggregate text. If only one local scorer runs, record the missing replication. A text review cannot provide it. If true blinding is unavailable, seal deterministic scoring before decoding. State that limitation. Only after sealing primary ticks should the custodian run `series.py` for the secondary counts. `analyze_secondary.py` and `series.py` do not implement B.
- **Interpretation.** Look for weak motion in empty walks versus empty still trials and periodicity with versus without the seated helper under each kitchen condition. Report individual sessions, missing time, and variability by day and link. Withhold a median when a required session or main update for that link is missing. Compare B entries and holds with the secondary flags only after verifying a common clock. A failed B gate cannot be rescued retrospectively by a secondary flag. Use new data for any selected rule.

If external activity repeatedly triggers B, test an off-axis path or a second link geometry. If both empty groups fail, randomize delayed action onset against continuous stillness. If quiet detection fails, test placement before changing thresholds. Independently time real entries and exits in continuous mixed sessions before any live trial. Separate an appliance experiment with matched approaches, shams, and independent power logging. The proposed six-hour empty and one-hour occupied run, paced traversals, additional days and rooms, changed geometry, and radio co-activity are further tests. They were not performed in these rounds.

## Continuity and closure

The archive follows the original team and round names. For a future port, retain Codex R2 `occupancy_stream.py` and `clocked.py`, R3 timing and recovery probes, R4 core, coefficients, host fixtures generator, parity and budget tables, and R5 `natural.py`, `pipeline.py`, and `reproduce.py`. From Claude retain the R1 and R2 causal ablations, R3 spatial and lunch analyses, R4 `replay_session.py`, `work/grid.py`, `work/detector.py`, and R5 `work/first_pass.py`, gate scripts, and paired CSVs. The R4 raw C5 replay takes ordered files from one receiver and rejects S3. Neither it nor a historical peer helper is a drop-in command for the new checkout.

A later ESP32-C5 trial would first need an isolated host-to-target fixture comparison at the frozen arithmetic settings, then a raw-to-bin conformance check. The existing five-value SDK profile cannot reconstruct the twelve required shares. Preserve the earlier processing stage and all 17 paired features, release timing, motion alignment, gap handling, and explicit unknown state. Measure cycles, end-to-end delay, memory placement, stack, CPU, and energy with matched enabled/disabled traffic. Require field selectivity and timed exits before any release decision. See Codex R2 L112–120 and Codex R4 L157–227.

### Progress checklist

- [x] Review complete for both leads in five rounds. All twenty exchanges are indexed.
- [x] Verify clean research branches, archive coverage, the historical match, and all 286 paired new C5 decisions.
- [x] Preserve both teams’ experiments in the main checkout, remove both research worktrees and local branches, and verify the archive again.
- [x] Separate the later main-branch research, guide, and prospective protocol from the frozen baseline.
- [ ] Resolve PRES-05, PRES-08, PRES-09, and PRES-10 with new controlled field evidence. The failed historical cases remain regression tests.
- [ ] Complete PRES-14 with verified physical recording, sealed primary replay, and separate secondary analysis.
- [ ] Resolve target-specific uncertainty in PRES-02 and PRES-07 only if an isolated device trial is requested. Production reporting remains blocked.

## How to work with Claude as a peer

**PRES-15 · Medium · Process verified, independence is limited by shared evidence.** The operator started two independent leads on separate worktrees at the same commit, with common briefs and matched inputs. Each lead chose its own experiments. In each round Codex requested two fresh reviews from Claude and Claude requested two from Codex. The outside coordinator monitored milestones, compared saved outputs, and reconciled contradictions. No lead needed access to the other worktree. There was no shared agent conversation, MQTT queue, dashboard dependency, or Claude MCP service. A Git-diff review by itself misses the ignored experiments. The useful unit of review here was a written claim, the evidence for it, and a check that could disprove it. The CLI exchange also let either lead review a plan before a diff existed.

The evidence index verifies **20 ordered request/reply pairs**, 10 per direction, with 20 distinct replies and sealed request and response hashes. Packet sizes ranged from 3,361 to 7,174 bytes. This establishes recorded exchanges and chronology. It does not certify the provider's backend model, eliminate common bias, or count unsuccessful attempts. The strongest evidence of useful review is the change in a test, conclusion, or implementation.

| Round | Claude challenged Codex | Codex challenged Claude |
| --- | --- | --- |
| 1 | Check all occupied entry opportunities, remove the dominant episode, and test prefix causality. The gain vanished outside one event. | Isolate the denominator and quantify the occupied cost. Reverse swaps and extra restarts exposed it. |
| 2 | Justify deletion and precision, then stress gaps and timing. Clocked made missing decisions explicit. | Separate renewal, new evidence, and long agreement. Nested ablations exposed the cost of apparently shorter alarms. |
| 3 | Test disjoint support, spurious motion, and phase. Overlap undermined Bridge. | Check alternate explanations, transfer, and transients. Recovery concentrated in one interval. |
| 4 | Challenge memory accounting, malformed order, contraction, scratch reuse, and burst loss. The transient adapter mismatch was corrected. | Count distinct events, align exposure, and sweep decision phase. Resolve 83 versus 86 and retract the claim that loss was necessary. |
| 5 | Compare false entries with occupied entries, evaluate receiver artifacts, and separate location from link change. | Separate evidence from memory, run simple motion baselines and the full φ replay, and challenge the inherited state in four-minute blocks. |

For a traceable example, read Codex R5 L178–186, Claude R5 L95–110, Codex R4 L114–155, Claude R4 L135–142, and the corresponding `challenge-review.txt` files. A reviewer's assertion is a hypothesis. Claude's full-history memory objection in Codex R4 was answered with ring sizes and object sections. A request to restrict renewals in Claude R4 was answered with the existing E1 ablation. Neither required adopting a new detector.

### Historical mechanics and safety checks

| Stage | Requests | Replies | Reference |
| --- | --- | --- | --- |
| Pilot, both teams | `work/{design,challenge}.txt` | `runs/{design,challenge}-review.txt` | `presence-pilot/BRIEF.md` L55–72 and `peer.py` |
| Codex R2–R5 | Round root | Round root | `peer.py` per round |
| Claude R2 | `reviews/` | `reviews/` | `peer2.py` sends immediately. Never invoke it as a preflight. |
| Claude R3–R5 | Round root | Round root | `peer3.py` through `peer5.py` import the pilot's Codex command. |

The Codex-led R5 helper used the subscription CLI in print mode with safe mode, empty tools, Chrome off, strict empty MCP configuration, no session persistence, a fresh working directory, and a 600 s timeout. The reverse route used ephemeral read-only `codex exec` with tools, agents, apps, plugins, memory, and web search disabled. These describe the recorded runs. Check local CLI support and the intended subscription before any future authorized send. Do not assume a particular backend or switch to API billing.

### Recommended next cycle with one coordinator

1. **Codex coordinates the experiment.** Work in the main checkout after checking current instructions and Git state. Use the local experiment trees for prior evidence. The peer workflow runs from this checkout alone. Use a fresh ignored directory under `.tmp/experiments/`. Record the actual source revision, branch, dependencies, input digests, versioned plan, endpoints, and falsifiers. Decide which evidence may be opened at each step.
2. **Ask Claude for design review before scoring.** Use the Codex R5 `peer.py` L9–102 as a historical example only. Adapt a copy to the new working directory, root depth, branch, revision, and question. Use a new isolated temporary directory outside the checkout. The old branch guard, hardcoded revision, and existing reply paths make reuse inappropriate.
3. **Minimize what leaves the machine.** Use only approved English text, anonymous case codes, relative times, aggregate results, and the minimum algorithm detail. Keep each packet within 8,000 UTF-8 bytes. Exclude raw CSI, catalog contents, personal identifiers, absolute paths, exact dates or wall times, credentials, device IDs, and private household details. Never submit the entire document or ZIP. Check authorization for the actual external request. The old helper checked location, branch, HEAD, CLI presence, and prior response during preflight. It checked size only at send time. It never verified login or anonymity.
4. **Record disposition and freeze.** Give each objection an ID and mark it accepted, rejected with evidence, or deferred with a reason. Save each original reply in a new file and preserve earlier replies. Hash the plan, code, inputs, and review record. Freeze the first-pass table before inspecting expected outcomes or choosing alternatives.
5. **Ask a fresh Claude session for results review.** Include exposure and missing time, the worst case, the strongest contrary result, costs, and the proposed decision. Ask what would reverse it. Run the decisive checks locally. Save amended plans as new files and label every post hoc test. A failed send is a missing review. Report it honestly and preserve the packet.
6. **Codex decides and documents.** Reconcile case IDs, clock origins, natural versus shifted scores, motion policy, denominators, and episode boundaries before comparing algorithms. Test a clean regeneration, verify hashes and instructions, and state what remains unmeasured. To audit each round, match the request and original reply to the stage and reviewer, check their order and hashes against the manifest, and trace the response to a local test or an explicit disposition. Use two parallel leads again only when a genuinely independent implementation or falsification strategy is valuable. A single coordinator plus a reviewer provides critique without independently reproducing the implementation.

With an adapted R5-style helper, place the two approved packets in the new experiment directory as `design.txt` and `challenge.txt`. From the checkout root, `.venv/bin/python "$KIT/peer.py" design` and `.venv/bin/python "$KIT/peer.py" challenge` are the two local preflight forms, where `KIT` points to the new directory. At each stage, inspect the packet and the helper first. Only an authorized external call adds `--send` for that stage. Save `design-review.txt` before scoring and `challenge-review.txt` after the primary results are frozen. Avoid sending a second request if a response already exists.

#### Copyable prompts

**First message to the new Codex agent**

> Coordinate the next ESPectre presence study from the main checkout. Read AGENTS.md and docs/review/2026-12-22-presence-cross-review.md. Verify the current revision, trees.sha256 and SHA256SUMS in .tmp/experiments/presence_cross_review_20261222/, and the RSP1 v1.1 manifest. For the R5 controls, use session-04 and session-05 from the Hugging Face dataset espectre-dev/presence at the revision pinned in tools/lib/presence_dataset.py. Check any new RSP1 recordings separately against the private study catalog. Read the two R5 reports under codex/ and claude/ in the archive. The old worktrees and local branches were removed. Keep the archives unchanged and use a new directory under .tmp/experiments/.
>
> Treat B/BOTH with Clocked as the frozen offline comparator. Explain the 115 s empty-room failure. Keep weak_motion and periodic as separate secondary signals. Check whether RSP1 is ready, including local independent scoring, blinding, clock alignment, and missing ticks. Write your own assessment first. Ask Claude for an independent design and a discriminating test before disclosing your recommendation. Reconcile objections with local evidence. After the primary results are frozen, use a fresh Claude session for the results review. A text review cannot replace independent local scoring.
>
> I authorize these anonymized text reviews through my existing Claude Code subscription. Follow the privacy and isolation limits above. Record actual requests, replies, hashes, and dispositions. Report any unavailable review. Start with the readiness assessment, Claude’s design review, and a joint plan. Keep physical collection, production changes, firmware builds, and Git changes outside this task unless separately requested.

**Claude design packet framing**

> Review only the evidence below. Use no tools, files, delegation, or outside research. Act as an independent peer. Challenge the causal claim, unit of analysis, missing-data policy, and strongest plausible confounder. Return up to three ranked objections, one feasible local check per objection, a result that would change your mind, and a verdict. Identify ambiguity before proposing an algorithm. [Insert the sanitized frozen question, protocol, and gates.]

**Claude results packet framing**

> Review only the supplied results. Use no tools, files, delegation, or outside research. Find the strongest alternative explanation. Check denominator consistency, startup versus sustained evidence, held versus renewed ON, correlated replays, and performance lost elsewhere. State which claim survives, what is unsupported, and the smallest discriminating next experiment. Rank at most three objections and specify the observation that would overturn each. [Insert the sanitized table, worst episode, contrary evidence, and decision.]
