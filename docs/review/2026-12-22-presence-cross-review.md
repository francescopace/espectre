# Room presence research and cross-review

22 December 2026 · Five rounds led independently by Codex and Claude · Review complete, prospective validation open

## Start here

**Outcome.** Native C5 uses B/BOTH with Clocked as its only experimental presence detector. On one occupied 2.4 GHz night it detected 1,616 of 1,653 mature updates. In a separate empty bedroom with the microwave off, it produced one continuous **115 s false occupancy episode**. Someone was walking downstairs. The motion detector stayed silent. Both teams reproduced the episode, including 60 s of periodic evidence followed by 55 s of memory. The physical cause remains unresolved.

**Decision.** Retain the detector for research. The [packet replay and hardware measurements](../FEATURES.md#clocked-occupancy-comparison) establish implementation behavior. They do not establish which room contains a person. The [next study](#next-study-and-decision-rules) requires 18 prospective trials with a primary C5 link and a concurrent C6 link. The [paired-link study](../FEATURES.md#occupancy-recovery-and-paired-links) has no paired empty controls. The 18 trials and a separate timed study of the last occupant leaving remain open.

### Evidence and reproducibility

Codex and Claude worked on separate checkouts starting from the same revision. The coordinator compared the plans, challenged the results, and reconciled cases and denominators. Each lead produced five reports and received ten reviews. The original research branches introduced no commits. Release revision `939c904d` preserves the shared Python, tools, and C++ core trees from the review base. The first experimental Native detector is available at `abcd03b6`. The initial recommendation to keep B offline preceded the experimental Native implementation. Code and measurements from those stages are distinguished below.

The [published recordings and annotations](https://huggingface.co/datasets/espectre-dev/presence) are read through the [pinned dataset reader](../../tools/lib/presence_dataset.py). Each tool run verifies the manifest, both tables, and the selected files. Absolute host times and private identifiers are excluded. Use public session IDs and relative offsets. Daytime trials have no common host time.

| Public sessions | Role in the research |
| --- | --- |
| `session-01` | Independent daytime trials, including paced and spontaneous breathing. A pacing cue supplies a target rate. No independent breathing waveform was recorded. |
| `session-02`, `session-03`, `session-07` | Morning and lunch empty controls and one occupied night. These supplied the original case matrix for rounds 1–4. |
| `session-04`, `session-05` | The two empty-room controls opened in round 5. Each receiver supplied one walk recording and four consecutive appliance recordings. |
| `session-06` | Earlier occupied night used in later comparisons. |
| `session-08`, `session-09` | Occupied nights collected after the review. The paired night in `session-09` has 79 C5 and 74 C6 recordings with a common relative clock. |

Use [the replay instructions](../../tools/README.md#clocked-c5-replay) with a fresh output directory for each run of [the analysis tool](../../tools/analyze_presence_motion.py). No historical checkout or private archive is needed.

| Question | Replay mode | Evidence |
| --- | --- | --- |
| Does Clocked reproduce the failure? | `--clocked-c5` | Checks the historical decision digests for both round 5 controls. In `ticks.csv`, count 23 consecutive ON updates from 65 through 175 s in `session-04` and zero in `session-05`. |
| Does Clocked match the later night traces? | `--clocked-c5 --session-id session-08` and separately `--clocked-c5 --session-id session-09` | Checks each C5 trace including unknown states, motion, and the count of valid bins. The same command checks all other published C5 sessions individually. |
| How did the separate weak-motion candidate behave? | [Frozen C5 replay](../../tools/README.md#frozen-c5-replay) | Checks pre-entry and final votes for the original reference and later validation cohort. This candidate used the round 5 controls during development. |
| Which windows show weak motion or periodicity? | `--session-id session-04 --offsets` | Returns the historical stationary reference and separate diagnostic flags. Use the nominal start for counts. Additional starts test sensitivity to timing. |

**Historical evidence.** The five round summaries below retain the original findings, numerical comparisons, objections, and decisions. The maintained replay checks nominal C5 decisions using the published data. The experimental scripts, per-case traces, review transcripts, and intermediate files were temporary. The public dataset alone cannot reproduce every historical perturbation, alternative detector, or private timing comparison. Case codes such as `s191` identify historical simulations rather than new recordings.

**Later checks.** Before retiring the historical fixtures, the incremental Python core matched 231,318 outputs across 1,095 prepared runs with supplied motion. Only per-trace aggregates were available for the 33 additional burst-loss traces. Separately, reconstructing 48 derived inputs for the [recovery and paired-link comparison](../FEATURES.md#occupancy-recovery-and-paired-links) from 606 public recordings and 23 private timing and motion inputs reproduced all 48 original file digests and 34,887 decisions per variant, including unknowns. These comparisons establish historical agreement. They do not validate room occupancy.

### Reproducing the detector after the catalog update

The original storage comparison used 268 C5 recordings with 7,588,590 packets. A fixed 128-byte binary field preserved I/Q order. With Zstandard level 3, the binary Parquet files occupied 602.96 MiB versus 612.83 MiB for NPZ and 759.87 MiB for Parquet lists. Median full reads took 1.800, 3.399, and 4.461 s, respectively, across three warm sequential scans on macOS arm64 with Python 3.14.7 and PyArrow 27.0.0. Peak process memory rose from 47.7 MiB for NPZ to 140.1 MiB for binary Parquet. These local measurements exclude inference. Both Parquet layouts reproduced the 8,729 reference and 6,242 validation updates. The public dataset uses binary Parquet.

The [previous public version](https://huggingface.co/datasets/espectre-dev/presence/tree/8aa10c28a60e3724e2ecaae767ea7b76b6d29e83) and the [annotated version](https://huggingface.co/datasets/espectre-dev/presence/tree/84c0d7b74670eba4814327c8862e30f65540fbe2) share all 606 signal files and the same event table. The catalog now records the configured peer path from 14 trial notes in `session-01` and a session manifest with three radio checks for the 69 segments in `session-06`. The latter checks do not establish continuous delivery. Only the daytime notes support the approximate 2 m radio spacing. Trial I alone places the link near the head in plan view. These are retrospective setup annotations. Private source notes are unavailable for independent reinspection.

An independent review recommended leaving the old null paths untouched because the path affects replay grouping. We retained the configured path in its existing field and added a source column. Comparing both versions showed the same 48 ordered groups, including the 15 with corrected path keys. Removing the corrected value from those keys reproduces the previous input digests. The frozen vote digests did not change.

| Frozen input digest | Previous SHA-256 | Annotated SHA-256 |
| --- | --- | --- |
| Reference | `5d68b963ba58b3d5982c5a02b88186c179479f47e91cfa71554e9d11c488e3e0` | `7796ccf6e7fc970f9791ad429da81beccd1fbcdb4eaa713ad8d3d6274fd3423e` |
| Smoke | `d89efe3841c1a538a551fd370edd413e891bb33283e00ea4aeaef5a77300afad` | `838ae23483bcbb8b9ebbb0297d185cc7abcf6167e5801b02a86a0d09e630a0da` |

The [full replay](../../tools/README.md#clocked-c5-replay) produced identical CSV traces before and after the change. The nine C5 sessions yielded 18,014 ON, 1,344 OFF, and 180 unknown states. The host C++ detector and Python agreed on all 19,535 emitted decisions. The host emitted nothing at ticks 2,084, 2,085, and 2,101 of `session-06`. The Python grid retained these positions as unknown. Five additional session digests were fixed from the pre-update replay. They detect future regressions and supply no new validation data.

The frozen candidate also matched on 8,729 reference updates and 6,242 validation updates. The 36,178 diagnostic windows across all receivers and the 1,720 daytime phase windows were byte-identical across revisions. The two short CI checks passed using only repository code and an empty cache populated from anonymous downloads of 19 signals. The maintained Python replay needs only the public snapshot and repository tools. Exact historical host timings, SDK instrumentation, and rejected variants are outside that replay.

## Experiment contract

- **Target.** Occupancy of the monitored bedroom only. A person in another room is outside the target. An appliance, a periodic signal, and movement on a Wi-Fi path are distinct from a person in the bedroom. The historical night labels establish occupancy at session level. They do not establish continuous stillness, breathing rate, individual identity, or a timed final exit.
- **Signals.** The replay uses High Accuracy motion with a 100-slot window and threshold 0.5. Native uses the configured motion profile. `now_power` denotes the earlier stationary detector with an adaptive fallback. `confirm`, `warm30`, and B are successive occupancy rules. The round 1 `PERIODIC` ablation, internal B votes, and the post-review `periodic` diagnostic are distinct.
- **Frozen corpus.** The original study drew on 148 recordings marked `exclude` across the C5 and S3. The C5 detector comparison yielded 599 replay cases and 27,798 scheduled decisions. Each case started fresh. There were 11 continuous blocks, 173 disjoint 120 s fresh starts, 391 overlapping 120 s empty restarts spaced 5 s apart, and 24 packet-loss cases. The overlapping restarts and original packet-loss tests suppressed motion. Separate replays recomputed motion from surviving packets at their release times. Quiet starts had no motion alert in the entire clip.
- **Packet loss.** Pair the lunch block `c52g` with the initial segment of the occupied block `c5022g` at 2.4 GHz. For each, the origins 0, 173, and 387 ms corresponded to seeds `20261222`, `20261223`, and `20261224`. Apply full reception, random 10% or 30% packet loss, or a 100 ms gap each second before admission. Hard loss denotes the last two conditions. Count all 414 empty updates per case. Occupied coverage starts with the update ending at 30 s, leaving 409 scored updates. Repeated masks and overlapping windows share observations.
- **Signal construction.** The [packet adapter](../../tools/lib/presence_replay.py) uses the first admitted device packet as time zero. Each half-open 500 ms interval needs at least ten admitted packets and evidence of closure. Per-packet normalization supplies 12 neighborhood shares, three cosine projections, and a complex phase closure. Alternating admissions estimate matched noise for the 17 values. Ten bins form a 5 s group. Preserve the 30 s history and the 35 s and 55 s fits across ordinary file boundaries. Use motion release time, not the physical time of an assumed movement.
- **Rule B = BOTH.** While OFF at 2.4 GHz without motion, entry votes on both the periodic and small-change routes require a spectral line or temporal agreement (`blend >= 0.15`). Blend checks power at the same frequency in the two halves of the trailing 30 s. Either route needs three consecutive qualifying votes. Motion enters at the next group boundary. While ON, one accepted periodic vote can renew without fresh line or agreement. A three-vote small-change streak can also renew. The 5 GHz path is unchanged. After the last **accepted anchor**, ON may persist for two grace updates and up to nine more supported by recent evidence or profile proximity. Anchor age stays below 60 s. Direct evidence can be older. Neither clock measures exit latency.
- **Clocked.** Advance every scheduled slot. A missing or invalid input clears core history. The incomplete group is unknown unless motion supplies ON. Keep group alignment and begin a fresh epoch on reset or band change. Report startup, missing time, mature OFF, and right-censored tails separately. The early binary experiments counted startup negatives for parity. In the [maintained reference](../../tools/lib/clocked_presence.py), OFF requires motion readiness, 60 valid bins, and defined stationary power. A trailing partial group emits no decision. The prospective field study also tracks expected but missing decisions.

## Findings and experiments by round

| Round | Codex lead | Claude lead | Decision |
| --- | --- | --- | --- |
| 1 | Gate both stationary entry routes | Compare revocation, entry, and renewal | Same B/BOTH decisions. The gain came from one event. |
| 2 | Stream the rule and account for missing slots | Restrict renewal and add spatial or longer evidence | Retain B with Clocked. |
| 3 | Stress gap policies and trace the lunch event | Separate the spatial contribution and test transfer | Reject recovery shortcuts. Keep the physical explanation open. |
| 4 | Match C++ to Python and measure host costs | Shift the bin boundaries at full reception | Host parity passed. Empty-room specificity failed. |
| 5 | Trace ticks in two new controls | Replicate the controls and test three alternatives | The natural replay failed. No replacement passed. |

Severity reflects the consequence for the proposed use. A blocker prevents a claim of dependable room occupancy. High affects scientific validity or porting. Medium affects reproducibility or interpretation. A completed review can leave a finding open.

### Round 1 — independent routes to the same entry rule

**PRES-01 · High · Historical choice settled, external validity open.** Both teams selected the same rule. The original BOTH and B case tables matched byte for byte, including Claude’s round 2 reference. Both leads used the same 599 cases.

The earlier warm30 rule accepted temporal evidence or a spatial shortcut. The shortcut required a seven-update maximum residual of at most four matched-noise units and in-band amplitude or phase power above eight times noise. Claude's provisional rule A revoked a spatial-only entry when the residual exceeded four, until motion or three consecutive temporally confirmed votes established it. Rule C withheld renewal for the contradictory update instead. Codex tested requiring temporal evidence for periodic entry alone and for both routes. Neither team changed the 5 GHz rule.

| Rule | Longest false ON under hard loss | False ticks / 2,484 | Empty restarts with ON / 391 | Worst occupied miss under loss |
| --- | ---: | ---: | ---: | ---: |
| warm30 | 140 s | 115 | 4 | 335 s |
| Codex PERIODIC, gate periodic entry only | 135 s | 46 | 3 | 335 s |
| Claude A, provisional entry with revocation | 60 s | 35 | 4 | 335 s |
| Claude C, constrain renewal only | 140 s | 110 | 4 | 335 s |
| Claude B / Codex BOTH | 60 s | 19 | 2 | 335 s |

The earlier `confirm` comparator had 75/414 ON updates, five episodes, and a 225 s maximum at lunch. `warm30` cleared that natural replay but failed under packet removal. The strong spatial route used a residual-to-noise cutoff. Loss raised the noise denominator, allowing a disturbance through. Substituting full-reception noise removed all four long alarms. Applying the lossy denominator in reverse recreated 115–140 s alarms in five of six trials.

At the 173 ms origin, the worst warm30 event had maximum residual 5.29 at full reception, 4.72 after 10% loss, and 3.93 after 30% loss. Only the last value passed the spatial shortcut. Filtering periodic votes alone still allowed three small-change votes at 95, 100, and 105 s. B blocked both routes. The 19 remaining hard false ticks all came from periodic gaps. In the occupied stress cases B and warm30 each detected 1,118, 1,031, 836, and 1,040 of 1,227 mature updates under full reception, 10% loss, 30% loss, and periodic gaps, respectively.

All 96 avoided false ticks came from one disturbance. Removing that event erased the apparent advantage. The original occupied bits matched, but additional restarts exposed 74 lost ON ticks out of 20,439 and changes in 28/1,599 clips. Two clips no longer entered by 120 s. Fresh random loss, longer periodic gaps, causal prefixes, altered futures, resets, injected motion, scale tests, and 5 GHz checks bounded the claim. The agreement established repeatability on the corpus. It did not supply a second independent room.

### Round 2 — implementation fidelity and renewal alternatives

**PRES-02 · High · Host reference settled, gap behavior open.** Codex converted BOTH into a bounded incremental numerical specification for completed bins. Removing the now-redundant spatial computation preserved all decisions. Float64 and three float32 reduction orders matched the 27,798 outputs and 20 discrete fields. Endurance, reduction order, margins, and differential tests showed no observed flips. The narrow blend margin in historical case `s354` remains a target test. Initial estimates were 6,424 B persistent, 11,416 B workspace, 89,900 B shared constants, and 84,268 MAC equivalents per update. Round 4 supersedes these estimates.

Removing whole 500 ms intervals after feature construction is much harsher than dropping the same fraction of packets. The 11 continuous blocks used paired masks seeded with 42 plus case ordinal. With 1% missing bins the unwrapped core's line-ready count fell from 4,260 to 2,314 of 4,326 and produced 156 additional OFF transitions. At 5% and 10% loss, only 136 and 8 line-ready outputs remained. The review prompted the Clocked adapter, tested on 160 combinations to keep explicit unknown slots and a fixed clock.

**PRES-03 · High · Variants rejected, evidence age remains open.** Claude tested three changes. Direct renewal (a) accepts only motion, a line, or blend ≥0.15 as fresh evidence while ON. Rank-one evidence (b) counts in-band energy above eight times noise as direct if the first spatial axis leaves at most 10% of excess energy unexplained (φ ≤0.10). Long agreement (c) allows a 90 s, six-segment statistic ≥0.0495 to count as a direct vote. The cutoff came from a synthetic first-order autoregressive null.

| Rule | Hard false ticks / longest | Night ON / 1,653 | Longest night miss | Worst occupied miss under stress |
| --- | --- | ---: | ---: | ---: |
| B | 19 / 60 s | 1,616 | 85 s | 335 s |
| E1 = B+a | 14 / 35 s | 1,581 | 130 s | 350 s |
| E2 = B+a+b | 14 / 35 s | 1,607 | 130 s | 350 s |
| E3 = B+a+c | 53 / 80 s | 1,581 | 130 s | 335 s |
| E4 = B+a+b+c | 53 / 80 s | 1,607 | 130 s | 335 s |

E3 and E4 also added 15 ordinary empty ticks. Every variant failed a frozen guard. In s191, only one of twelve false ON ticks had direct evidence. Two weak renewals extended the episode. B could be 120 s from the last direct evidence despite staying within the anchor limit. With new masks B reached 85 s false ON. A synthetic occupied-to-empty splice gave B a median/maximum of 90/110 s, which cannot stand in for observed exits. In s589, recomputing motion on surviving packets cut a 335 s gap to 175 s in that replay. Even an oracle frequency supplied little evidence in the quiet loss interval. Preserve missing data as uncertainty.

The apparent empty-room gains were concentrated in one of seven 300 s blocks. All hard-loss alarms came from one empty recording. All occupied blocks came from the same night. With B, the correlation between ON states was 0.93 at 5 s, 0.58 at 30 s, and 0.19 at 60 s. Treat adjacent decisions as dependent.

### Round 3 — loss handling, lunch attribution, and spatial evidence

**PRES-04 · High · Keep Clocked as the reference.** On the 2.4 GHz continuous occupied streams the exposure was 8,340 s, with 8,080 s ON before bin loss. Codex compared four policies. Abstain substituted unknown for post-gap negatives during 40 s of rebuilding. Bridge also allowed continuation if both the last accepted anchor and the last temporal corroboration were less than 60 s old. A held output could not refresh either clock. Split required disjoint nominal support windows as well. All match the original replay without these extra erasures.

These historical tests treated an intact negative group after a reset as OFF under the original Clocked adapter. The maintained reference requires mature evidence for OFF. The table measures the original availability policy.

| 1% whole-bin erasure | Occupied ON / OFF / unknown in seconds | Occupied availability | Empty availability |
| --- | --- | ---: | ---: |
| Clocked | 3,175 / 4,395 / 770 | 90.8% | 92.5% |
| Abstain | 3,175 / 950 / 4,215 | 49.5% | 55.1% |
| Bridge | 5,760 / 950 / 1,630 | 80.5% | 55.1% |
| Split | Same as Abstain at 1% | 49.5% | 55.1% |

Abstain replaced misses with unknown time. Bridge recovered 2,585 s of occupied ON but turned 10 s of false ON into 50 s on s191 under the added mask. Of 4,312 occupied continuous Bridge holds, only eight passed Split's nominal separation test and ten had disjoint sufficient support in the detailed path audit. At 5% and 10% bin loss even Clocked retained only 395 and 290 s ON. Periodic gaps, spurious motion, reacquisition, exposure, and the difference between packet masks and bin masks matter. All three alternatives were rejected.

**PRES-05 · High · Physical cause unresolved.** Both links show a change already in progress at the start of `session-03` and further changes about 2 and 10 minutes later. The C5 received 206,957 packets on channel 3 (block `c52g`) with no sequence discontinuity. Identical radio diagnostics do not exclude an environmental effect. The kitchen was directly below the bedroom. The operator later confirmed moving and using the microwave at lunch, without precise times for either. Keep the bedroom label empty.

The C5 rate remained between 99.8 and 100.2 packets/s during the changes. A possible 50 Hz signature in packet lateness did not distinguish an appliance. At a 100 Hz packet rate, alternating arrivals can produce that pattern. Before 700 s, power above five times the median occurred in 8% of windows at 50 Hz versus 4–12% at four nearby frequencies. It appeared in 36% of windows on the subsequent 5 GHz link. This was an exploratory check.

The natural B replay was silent. Compare s188 to s191 at the same 173 ms origin. Removing 100 ms per second changed packet admission, early band support, and the vote history by +405 s, between the later two observed changes. On that grid s191 had a 60 s episode and 80 s total. Moving only the bin grid by 50 or 150 ms also produced the first episode at full reception. Codex found some ON in 3/10 unmasked phases and 8/10 masked phases for the examined comparison. Randomized gap positions and a direct periodic-mask check weakened a simple masking-frequency explanation. **The earlier claim that this false alarm requires synthetic loss was withdrawn in R4.** A CSI change or a false alarm cannot time an appliance or locate a walker.

**PRES-06 · Medium · Keep B+b only as a historical comparator.** Claude's 2×2 ablation isolated a and b. E1 and E2 each worsened seven guards. B+b alone changed quiet starts from 46 to 47 of 55 by 60 s and 52 to 53 by 120 s. Its two changed frozen starts were s114 and s155. It adds no empty benefit over B in the main comparison. Of 293 ticks recovered on 4,794 recorded-motion restarts, 189 came from a single 30 s interval. The φ threshold was selected on reused data. Cost was estimated at 11–12k additional MACs per 5 s, about 0.6 kB scratch, and 5,760 B more history if 12 pairs were not retained.

### Round 4 — host conformance and an independent search for failure

**PRES-07 · High · Prototype host parity established, target arithmetic still open.** Codex tested a portable C++17 float32 completed-bin core. Its 140-byte fixture rows contained a flag word and 17 signal/noise pairs. The prototype took those pairs as input. The [later packet-level implementation](../FEATURES.md#clocked-occupancy-comparison) includes the front end and has a different resource budget.

- Original cases matched 27,798/27,798 binary decisions, including 10,139 ON, with agreement on 20 discrete fields. Clocked matched 231,318/231,318 outputs over 1,095 runs covering 599 originals, 24 unmasked controls with recomputed motion, and 472 masked runs. Of 37,790 incomplete groups, 37,325 were unknown and 465 motion-only ON. These counts measure conformance. They say nothing about accuracy in a room.
- Shifting loss into five-bin bursts changed availability and coverage even at similar average loss. An extra 33 traces and 12,978 ticks matched Python. With nominal 1% loss the clustered schedule gave 1,276 occupied ON decisions versus 635 under random loss on the continuous subset.
- Strict arithmetic used `-fno-fast-math -ffp-contract=off`. Reversed reductions, single-step perturbations, contraction, scratch poisoning, order, band switches, and malformed inputs were challenged. The smallest measured blend margin was about 5.13 × 10⁻⁷. The review exposed a wrong-length input discrepancy after three moving slots. The low-level step now preserves the Python exception state. The safe caller resets on a shape error. A deliberately missing slot follows the missing-input contract.
- On Apple M2, measured persistent state was 6,348 B per link. Scratch was 7,928 B, within an estimated 10,144 B workspace including I/O and stack allowance. Shared read-only sections occupied 90,340 B, machine code 37,600 B separately. Estimated peak work was 90,927 MAC equivalents per completed update, with no steady-state allocation. Median/p95 for the decision call were 19.208/25.875 µs. Ten pushes together measured 26.750 µs at p99. A rebuild reproduced 26 files byte for byte. Its decision p95 was 20.125 µs and the maximum was 3.804 ms, illustrating host timing variability. These figures exclude the live raw front end. The prototype tests did not measure ESP32 cycles, stack, placement, communication, or power.

**PRES-08 · Blocker · Timing sensitivity reproduced.** Claude froze a falsification rule before moving bin boundaries. At full reception the worst run across origins reached 65 s and two distinct event locations appeared across the grids. No single grid had both. One was cut off at the recording end. Loss raised the maximum to 85 s. The empty-room guard X2 failed, as did the stricter checks for any full-reception alarm (Y1), all shifted-grid guards (Y2), and a 60 s loss ceiling (Y3). Archive parity and motion priority (X1), occupied coverage and gaps (X3), anchor age (X4), and the looser 120 s alarm ceiling (X5) passed. A reviewer reconciled 83 ticks on the common horizon with 86 total, including 3 at the tail. Of the 86, 10 had entry-grade evidence, 25 were weak votes, and 51 were memory.

A separate exploratory grid at origin zero crossed ten bin shifts with ten decision phases. B fired in 24/100 full-reception lunch placements, 20 near the end. Quiet starts by 60 s fell from 46/55 to 41–44/55 on shifted grids, with a deficit in 86/100 placements. Full-reception occupied coverage with recomputed motion exceeded 90% on tested grids, but the worst miss reached 175 s. The B+b gain with native motion concentrated 220 of 236 ticks in one transient. These counts have different origins and denominators from R3.

Codex supported a separately authorized fixture-only conformance trial. Claude rejected occupancy reporting and allowed measurement only. They were answering different questions. Correct arithmetic can reproduce the wrong occupancy decision exactly.

### Round 5 — two new empty-bedroom controls

**PRES-09 · Blocker · Failure confirmed at natural timing.** The two controls were opened after R4. Each lead reviewed the plan, froze the reference, ran a natural first pass before consulting earlier observations, and then explored alternatives. Both used the same ten recordings marked `exclude`. Each receiver captured four successive five-minute segments in A and one four-minute segment in K/W. Preserve continuity across parts.

| Recording and confirmed context | C5 due / mature | Native motion | now_power | warm30 and B, each |
| --- | ---: | ---: | --- | --- |
| A · `session-05` · 20 min empty, two door shams, two manually marked microwave uses | 239 / 234 | 0 | 7 positive, 3 episodes, 35 s total, longest 25 s | 0 |
| K (Codex) = W (Claude) · `session-04` · 4 min empty, microwave off, walking below for 120 s then standing for 120 s | 47 / 42 | 0 | 3 positive, 2 episodes, 15 s total, longest 10 s | 23 positive, one continuous 115 s episode |

The coordinator aligned all **286 C5 decision times** by device clock and found zero differences in B, anchor, motion, warm30, and now_power flags between the two independent first passes. The first five ticks are pre-30 s startup. The final partial group contributes no completed decision. Codex distinguished startup from missing data. Claude counted startup and the incomplete tail as unavailable for room scoring. The common mature denominators were 234 and 42.

**Why the failure matters.** In K/W, joint power began at +50 s. Three periodic votes at +55, +60, and +65 s had blend 0.156, 0.251, and 0.257. B entered at +65 s while now_power was OFF. Eleven renewals followed, nine direct and two weak. After the last anchor at +120 s came two grace decisions and nine profile holds through +175 s. OFF arrived at +180 s. That is one entry, eleven renewals, and eleven holds. The first 60 s of anchored ON alone exceed Codex's 30 s veto. The whole episode exceeds Claude's 60 s veto. No one left the bedroom during the control, so +180 s cannot estimate exit latency.

Codex partitioned positive mature windows into 11 walking, 6 mixed, and 6 wholly still. Claude grouped the last two slices into 12 by decision end. A tick about 4–5 ms after the cue moves between conventions. Counting raw votes up to 120.000 s gives 13/18 versus 14/19 with 10 ms tolerance. Raw votes, gated evidence, renewals, and final ON are different columns. Label the denominator and endpoint convention explicitly.

**PRES-10 · High · Stable failure, uncertain cause.** Codex shifted origins over 0–450 ms and 0–4.75 s, used all raw arrivals, changed the selection grid, masked packets before selection, checked spectra, and audited raw prefixes. K/W retained one run of 105–125 s on the fine grid. Claude found ON in 100/100 placements and 90/90 loss replays of W. B stayed silent in A in all those corresponding comparisons. These are repeated analyses of two recordings. On eleven raw prefix cuts seven binary64 scalars differed by at most 1.11 × 10⁻¹⁶. Delivered float32 inputs, motion, and output bits agreed. Codex regenerated 25 byte-identical result tables.

- In A, two now_power positives were isolated and five overlapped the first marked use. The latter scored above 8 with only 12.8–31.2% in-band energy. The second use and door shams produced no comparable cluster. The original tap-offset check gave 9/9 versus 0/9. Codex obtained 9/9 versus 0/9 on two checked spacings. Claude obtained 7/9 versus 0/9. Differences in restart offsets and clock mapping prevent a direct comparison of these fractions. The phone did not measure power.
- In K/W, now_power fired at +55, +60, and +90 s, with scores 4.57, 3.81, and 5.60 and 67.8–68.2% in-band energy. A spectral check only on very strong hits would leave these. B's false entry resembled historical occupied entries. Of 52 quiet entries, 36 shared line, blend, joint power, and three periodic votes. Of those, 33 had a peak within one 55 s frequency bin of 12.35 cycles/min. This similarity weakens a simple frequency veto.
- Walking below is plausible. The prescribed attribution test failed because the other control did not corroborate both approaches. A startup transient remains plausible. The new event establishes that an energized microwave is unnecessary for a false positive. It does not identify the cause at lunch or exclude interference during the first marked use.
- C5 was HT20 peer-to-external and S3 was LLTF20 to the AP on channel 3. Both receivers had zero native motion alarms. Codex's separate S3 Python stationary replay had 0/234 and 0/42 positives. Claude explicitly lacked a compatible S3 stationary replay. This comparison cannot establish B performance on S3. Both receivers observed the same scene.

The walking versus standing contrast of 0.74 in raw periodic votes exceeded the 95th percentile of the temporal null (0.63). Only the first sham had votes in the scripted control, so the prespecified corroboration rule failed. The earlier lunch stream also began with 19 votes in 19 decisions and fell to 7 of 19 later. The two appliance uses had peak energy at the 45th and 6th null percentiles. Neither causal claim passed.

**PRES-11 · High · No replacement passed.** Claude compared motion plus 60 s (M60), motion-only entry with B renewal (MR), and exploratory P. P restricts votes to φ ≤ 0.25, selected after observing W. It is different from the spatial route b from round 3.

| Rule | Night ON % across the three 2.4 GHz streams | Longest missed intervals in seconds | Quiet starts by 60 s |
| --- | --- | --- | ---: |
| B | 95.9 / 99.7 / 97.4 | 85 / 10 / 30 | 46/55 |
| MR | 49.8 / 95.5 / 64.1 | 1,610 / 160 / 415 | 0/55 |
| M60 | 7.6 / 10.7 / 26.8 | 1,610 / 2,730 / 415 | 0/55 |
| P | 87.2 / 95.5 / 94.4 | 220 / 160 / 30 | 38/55 |

M60 and MR never entered in the motion-free empty streams. Injecting one motion event let MR persist for up to 150 s in W and 210 s at lunch. P suppressed W on full packets, but 3/90 loss runs still fired for up to 45 s. Starts by 120 s fell from 52/55 to 47/55. P failed the predeclared sensitivity guard. Four-minute block scores also depended on inherited state. On the weakest long night stream B scored about 95% continuous, 79% cold, and 96% cold when scoring after 90 s.

At full reception the exploratory φ gate suppressed W and the lunch alarms in all 100 placements per stream. Its worst occupied miss across the three streams reached 280 s versus 175 s for B. Under packet loss the worst miss grew to 560 s versus 235 s. The loss of sensitivity rules out this particular gate. A different spatial hypothesis would require new data.

**PRES-12 · Medium · Reproduction caveats retained.** Claude added P after the two planned alternatives. The first comparison omitted B's entry condition. The corrected comparison matched baseline summaries on 112 historical cases, 600 full-reception placements, and 180 loss replays on the new controls. All 2,280 B/P rows were present across six streams. Two audit issues affected this experiment.

1. One manifest listed two versions of the same plan. The first 6,688 bytes matched the original and the complete 7,511 bytes matched the amendment. Both teams’ first-pass seals and final manifests passed. Keep future amendments separate.
2. The report described five parts, while the final implementation scored ten conditions, one full and nine loss cases. Five parts alone would provide only 280 of 380 rows per stream. The gain check covered the first 3,000 W packets at doubled amplitude, which is a limited feature check.

**Retention decision.** B stayed silent in the natural lunch and appliance replays. In the original occupied blocks, B and warm30 both detected 1,616/1,653 mature 2.4 GHz updates, including 71 holds, versus 1,222 positives for now_power. At 5 GHz they detected 1,912/1,912 occupied updates and 0/297 empty updates, versus 1,911 and 10 for now_power. Of 42 quiet 5 GHz starts all entered by 60 s, compared with 46/55 at 2.4 GHz. Different times and links prevent attributing the difference to band alone. No 5 GHz counterpart of the two new controls was available.

## Work after the fifth round

**PRES-13 · High · Secondary signals remain exploratory.** The subsequent weak-motion study covered 241 excluded recordings from `session-01` through `session-07` and 13,325 nominal decisions. It uses causal 30 s windows every 5 s with no empty baseline. Filter `offset_s == 0` for totals. The other 19 starts for each guided walk are correlated. The [research ledger](../FEATURES.md#weak-motion-and-breathing-like-periodicity) and [implementation](../../tools/analyze_presence_motion.py) give the exact definitions.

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

**Checks before the field study.** The [weak-motion entry veto](../FEATURES.md#clocked-occupancy-comparison) removed the walk alarm in development but delayed some occupied starts. In another timing check, shifting completed bins from 0 to 4.5 s in 0.5 s steps produced two positive ticks at two of ten origins on a lunch stream. The four 5 GHz empty segments stayed silent. The downstairs walk remained positive for 105–115 s at all ten origins. These shifts reuse the same signal. They cannot establish a radio source or count as new trials.

In an earlier 240 s silent simulation, erasing one of the 480 half-second bins at a time could remove a main output at 300 positions. It could prevent a full set of 30 mature decisions at 350 positions with a 30 s readiness requirement and 400 with a 55 s requirement. The exercise isolates the effect of missing inputs. It does not estimate field loss rates.

### Next study and decision rules

**PRES-14 · Blocker · Prospective validation pending.** RSP1 v1.3 asks whether B/BOTH with Clocked can distinguish quiet occupancy from activity downstairs. The protocol changed before any trial. Earlier controls, overnight recordings, rehearsals, and pilots do not count toward the 18 trials. The unit of analysis is a trial. The thresholds below govern advancement to further research, with no authorization for deployment.

#### Design and timing

- **Allocation.** Use six randomized trials on each of three distinct dates. Each day has two empty walks, two empty standing trials, one seated walk, and one seated standing trial. The resulting cell sizes are 6, 6, 3, and 3. Across dates, each ordinal position contains one empty walk, one empty stand, and one occupied trial. Keep the same operator downstairs and helper either seated quietly in the bedroom or away from both locations. Freeze the allocation before collection. Keep the microwave off, the path and room layout fixed, and other people and pets away. The separate solo option cannot qualify.
- **Two links.** Record the primary C5 receiver and mandatory C6 comparison in parallel. A C5 sends unicast Wi-Fi Raw frames to the C5 receiver in External. An S3 sends to the C6 receiver in External. Both use a common fixed 2.4 GHz access point on channel 3, 100 target packets/s, half-slot spacing, and HT20 reception. Keep the C5 pair about 2 m apart. Place the S3 next to the C5 sender and the C6 next to the C5 receiver. Record orientation, offsets, and height. Confirm identity, roles, targets, and rates before each block. Require both links before triggering. Retain the surviving stream if one fails later.
- **Interpretation of the comparison.** The independent reviewer favored a separate counterbalanced swap study. The operator required a concurrent C6 comparison, so the C5 result describes a link with the second link active. Wi-Fi Raw addresses a peer directly. Association with the access point does not establish that it relayed these frames. Admitted CSI cannot authenticate the illuminator of every packet. Different transmitters, antennas, placements, receivers, and possible contention prevent a causal chip comparison. Defer swaps and single-link controls to a separate study.
- **Guide.** Lock the number of completed round trips during one unscored walking rehearsal. Compare every later walk with 80–120% of that count, inclusive without rounding. Keep the phone still. From guide playback, stay quiet until +120 s, then walk or stand until +378 s. Retain data from +130 s through just before +375 s, including 5 s of closure margin. Verify playback receipts at Play, +20, +115, and +376 s. Require a start position within 0–1 s, position and elapsed-time errors at most 2 s, and round-trip delay at most 1 s. The cue does not establish exact physical onset. Record counts, deviations, and confirmation after the stop cue, within 180 s and before inspecting results.
- **Attempts.** A complete series without replacements has 36 files. Follow the [presence collection rules](../ML_DATA_COLLECTION.md#presence-experiments). Retain the assigned trial, actual condition, link, block, receipt times, and any uncertainty for each attempt. Unconfirmed recordings or a room transition require a mixed label. Only an explicit wrong room state, posture, or route deviation permits one replacement at the end of the same day. Preserve both attempts. A short count, timeout, technical fault, missing link, or detector result cannot earn a repeat. A timeout ends the block. The first behaviorally conforming attempt fills the assigned row even if data are missing.

#### Blind scoring and availability

Close the roster and verify file hashes, order, metadata, and the private assignment commitment before scoring. Each numerical worker receives relative device and wrapping receive clocks, signed I/Q samples, and the link type under an opaque ID. Omit paths, labels, schedule, and wall time. The custodian knows the assignments, and packet counts may reveal information. This is automatic masked scoring with a shared front end. There is no second blinded human analyst.

For each receiver, use the first admitted packet as time zero, start cold once, and schedule 48 ends. The 18 early ends run from +5 to +90 s. The 30 main ends run from +95 to +240 s with no reset. A descriptive late view begins at +125 s. Keep startup and missing observations explicit. An observed ON counts even during startup or before subsequent loss. A finish-only packet release cannot create motion. Unknown breaks a known run. Report both known OFF and conservative non-ON intervals, including unknowns in the latter. Report the first ON, first motion, first stationary entry, anchor types, holds, censoring, exposure, and false entries per observed empty hour.

Compare incremental and independently computed batch evidence and B state on the same input. They share parsing, admission, the 17 channels, motion, the clock grid, and two historical comparators. Require agreement at all 48 positions, including cause inputs, release lag, readiness, anchors, raw votes, and line flags. Allow absolute blend error of at most `1e-8` with no crossing of 0.15. Seal both tick sets and session tables before decoding. A discrepancy halts interpretation. A text review cannot replace independent numerical scoring. The maintained CLI emits completed groups only, so a field evaluator must explicitly represent each missing scheduled end.

#### Decision criteria

| Question | Prespecified rule |
| --- | --- |
| Assigned C5 performance | All 12 confirmed empty trials must have zero ON, including early ticks. Each of six confirmed occupied trials needs at least 24 of 30 main ticks ON. All 30 main slots must be known in every trial. |
| Conservative advancement | Also require no known empty alarm on any attempt, no unauditable discarded empty trial, no replaced occupied trial, no unexpected early unknown outside ordinary startup, and all walks within the locked range. Report separately whether each seated standing trial has a direct nonmotion anchor. |
| Walking association | With complete exposure, any main ON in at least 5/6 empty walks versus at most 1/6 empty stands warrants local replication. Apply the same contrast separately to any raw periodic vote and to three consecutive raw periodic ticks without motion, each with a line or blend ≥0.15, entirely within the main interval. A non-trigger is inconclusive. |
| Paired comparison | Require all 18 qualifying pairs. Each needs a confirmed attempt, both complete files, all main slots known per link, no unexpected early gaps, and at least 240 s of device coverage after admission. The first host receipt offset plus the device admission offset must be within 0.5 s of the common trigger on each link. Absolute checkpoint skew must also stay within 0.5 s per link. |
| Combined advancement | Require C5 conservative advancement and complete pairs. Retain all C5 outcomes even when C6 data are missing. C6 alarms cannot change C5 performance. Never substitute or fuse paths. |

Compare the two links by assigned trial. The clock screens do not synchronize packets. Report C6 minus C5 main ON counts, then medians and concordance of any ON for complete cells only. Even zero alarms across 12 independent empty trials would give a one-sided 95% upper limit of 22.1% for the probability of an alarm per trial. Reuse of days, people, and geometry further limits inference.

**Secondary analysis.** Only after both primary tables are sealed, compare weak motion between empty walks and stands, and periodicity between seated and empty trials within each activity. Align exact tick ends within each link. Report missing time and withhold medians for incomplete cells. Compare `now_power`, `warm30`, the separate frozen candidate, and a weak-motion veto restricted to stationary entry. The veto examines the current and previous six scheduled flags. It cannot revoke continuing ON or override motion. Undefined evidence censors this variant until reset. Report suppressed votes and late or missing activation. No secondary result can rescue a failed primary gate.

**Readiness.** Before collection, the two numerical methods agreed on the 599 historical cases. The 23-update false alarm remained reproducible. In simulated trials, the complete 18-pair series reconciled 1,728 primary outputs across the two receivers (18 trials × 2 receivers × 48 slots). A separate incomplete roster included 17 truncated trials. Offline checks covered missing data, clock wrap, conflicting identities, the 0.5 s boundary, the 23/24 ON cutoff, and C6-only failure. These tests cannot establish guide audibility, physical timing, placement, or coexistence under live streaming.

**Follow-up.** If external activity repeatedly triggers B, test an off-axis path or another link geometry. If both empty groups fail, randomize delayed action onset against continuous stillness. If quiet detection fails, test placement before changing thresholds. Measure release separately in continuous mixed recordings with observed doorway times. An appliance study needs matched approaches, shams, and independent power logging. Use new rooms, days, participants, and much longer empty exposures for validation. Do not tune on this series.

## Continuity and closure

### Progress checklist

- [x] Complete five rounds for both leads and reconcile all 286 paired C5 decisions from the two new controls.
- [x] Verify the ten reports and twenty review exchanges, remove the two research worktrees, and record the methods, decisions, and limitations here.
- [x] Check the [C5 packet replay and experimental Native implementation](../FEATURES.md#clocked-occupancy-comparison) separately from the original completed-bin prototype.
- [ ] Resolve PRES-05, PRES-08, PRES-09, and PRES-10 with controlled field evidence. Keep the failed controls as regression cases.
- [ ] Complete PRES-14 with verified physical recording, sealed primary replay, and separate secondary analysis.
- [ ] Resolve the remaining target-specific uncertainty in PRES-02 and PRES-07. Measure device cycles and energy with matched enabled and disabled traffic. Test arithmetic close to thresholds and recovery from actual gaps. Room-specific reporting remains unvalidated.

## How to work with Claude as a peer

**PRES-15 · Medium · Independence limited by shared evidence.** Each lead selected its own experiments on the same inputs. Per round, Codex requested two fresh reviews from Claude and Claude requested two from Codex. The outside coordinator monitored milestones, compared outputs, and reconciled contradictions. Neither lead needed access to the other checkout. A written claim, the evidence for it, and an observation that could overturn it were the useful units of review.

The final audit checked ten report digests and **20 ordered request/reply pairs**, ten in each direction. The 20 replies were distinct. Request sizes ranged from 3,361 to 7,174 bytes. The original records matched the saved sizes and SHA-256 digests. These checks documented the exchanges at the time. They cannot certify the provider's backend model, eliminate common bias, or count unsuccessful attempts. The strongest evidence for useful review was a change in a test, conclusion, or implementation.

| Round | Claude challenged Codex | Codex challenged Claude |
| --- | --- | --- |
| 1 | Check all occupied entry opportunities, remove the dominant episode, and test prefix causality. The gain vanished outside one event. | Isolate the denominator and quantify the occupied cost. Reverse swaps and extra restarts exposed it. |
| 2 | Justify deletion and precision, then stress gaps and timing. Clocked made missing decisions explicit. | Separate renewal, new evidence, and long agreement. Nested ablations exposed the cost of apparently shorter alarms. |
| 3 | Test disjoint support, spurious motion, and phase. Overlap undermined Bridge. | Check alternate explanations, transfer, and transients. Recovery concentrated in one interval. |
| 4 | Challenge memory accounting, malformed order, contraction, scratch reuse, and burst loss. The transient adapter mismatch was corrected. | Count distinct events, align exposure, and sweep decision phase. Resolve 83 versus 86 and retract the claim that loss was necessary. |
| 5 | Compare false entries with occupied entries, evaluate receiver artifacts, and separate location from link change. | Separate evidence from memory, run simple motion baselines and the full φ replay, and challenge the inherited state in four-minute blocks. |

The reviewers tested objections against evidence. For example, the full-history memory objection in round 4 was answered by measuring ring sizes and object sections. The proposal to restrict renewals was checked against E1, which shortened false alarms at a cost to occupied coverage. Neither objection warranted changing the detector. Agreement between reviewers does not create independent data.

### Recommended next cycle with one coordinator

1. **Define the experiment.** Check the current instructions and source revision. Record the question, protocol, input revision, comparisons, thresholds, missing-data policy, and falsifiers before inspecting outcomes. Write an independent assessment before asking for a second one.
2. **Ask for an independent design.** When authorized, use a fresh isolated session under the existing subscription. Disable tools, network research, delegation, memory, and access to project files. Check that the CLI supports this setup before sending. Never silently substitute API billing. Ask which observation could overturn the recommendation and which local test would distinguish the competing explanations.
3. **Minimize shared information.** Send only approved English technical text, anonymous case codes, relative times, aggregate results, and necessary algorithm details. Exclude raw CSI, catalog contents, personal identifiers, absolute paths, exact dates or wall times, credentials, device IDs, and private household details.
4. **Freeze the first pass.** Run the agreed checks locally. Keep plans, original replies, inputs, and results distinguishable during the study. Version amendments separately. Mark each objection accepted, rejected with evidence, or deferred with a reason. Label every test proposed after seeing the results.
5. **Use a fresh results reviewer.** Include exposure and missing time, the worst case, the strongest contrary result, costs, and the proposed decision. Ask about denominator consistency, correlated trials, startup, continued evidence versus memory, and sensitivity lost elsewhere. Report any unavailable review. Test relevant objections locally.
6. **Preserve the conclusions.** Reconcile clocks, motion policy, denominators, and episode boundaries. Run the maintained replay from public inputs and compare decision digests before removing temporary work. Keep reusable methods in the analysis tools, feature definitions and trade-offs in the [research ledger](../FEATURES.md#clocked-occupancy-comparison), and consequential disagreements and their resolution in the review. Distinguish results that can be regenerated from historical findings that cannot.
