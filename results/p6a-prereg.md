# P6a pre-registration: litmus re-placement on hardware

Status: **frozen 2026-12-05**, before any P6a GPU job (drafted by the P6a build agent, rule 2 changed by the
coordinator at freeze). After this point only the "Deviations" section may change.

## Question

fencecut re-places `fence.proxy.async.shared::cta` in the tma-litmus kernels: it repairs the `none` baseline, and
it optimizes the hand-fenced rows, in four modes (relaxed, strict, strict-unweighted, defensive). Do the placed
fences close the race on hardware, the way the hand fences do?

Most outputs equal a hand row in SASS. Those rows were already confirmed in CPSC 521, so they are cited, not rerun
(build/p6a/dedupe.md). P6a runs the outputs that are new in SASS. It also runs a few outputs that equal a hand row
("inherited"), as a link to the old results.

## What runs

Bundles are built by `scripts/p6a_build.py`. Each one holds merged cubins, the tma-litmus runner and an aliased
registry. Each alias row points at a fencecut function that was renamed and added to the module of its source
stem. Every original function in a merged cubin equals, in SASS and resources, the cubin tma-litmus measured
(tma-litmus `build/<arch>/<stem>.cubin`). Each alias equals its fencecut output cubin.

| job | GPU | seeds | contexts | planned / client timeout | worst case |
|---|---|---|---|---|---|
| p6a_h100 s710 | H100 | gate 710, runs 711-721 | corw C, war W, cowr C8J32, mpa L/S, mpa_relay L, mpa_t L/S, mpx L, wga L/S | 430 s / 480 s | $0.89 |
| p6a_h100 s730 | H100 | gate 730, runs 731-741 | the same; only the seeds differ | 430 s / 480 s | $0.89 |
| p6a_b200 s750 | B200 | gate 750, runs 751-754 | tca L/S, mpa L/S | 247 s / 360 s | $1.44 |

Bundle hashes (frozen): `build/jobs/p6a_h100/manifest.json` sha256
`33fc04df3afac0e5dc4a73ce82e6eefef85b8551648ca636f2d8404a7148d410`, `build/jobs/p6a_b200/manifest.json` sha256
`3feb283bd3b5204857ba9042eb3615123ecd4f063fd6e82c014b0c17e7d011ff`. Every job first checks the sha256 of every bundle file
against its manifest.

Phase `calibration`; seeds below 1000 and never used before. Each context copies the knobs of the tma-litmus
config that confirmed it (`build/p6a/plan.md` names each template).

### Arms per context

| kind | weight | what it is |
|---|---|---|
| `none` | 3 | the unfenced baseline; must be weak |
| new | 4 (load shapes corw, war: 2) | a fencecut output that differs in SASS from every hand row |
| inherited | 1 | a fencecut output equal in SASS to a confirmed hand row (dropped first when time is short) |
| twin `__plc_all` | 3 | the new arm with every placement fence turned into `fence.acq_rel.cta` (store shapes only) |
| twin `__plc_pair` | 3 | the same for only the fences on the tested pair (when that is a strict subset) |
| `pT` / `pF` | 3 each | mpa: the relaxed repair with its fence guarded by `Params.delay != 0`; `pT` runs delay 1, `pF` delay 0 |
| hand reference | 1 | the confirmed hand row (`pf_i`, `pf_cta`, `pf_r`, `pf_l`) |
| placebo | 1 | the existing `acqrel_*` rows |
| spin rungs | 1 each | the delay ladder (`spin_*@k`) of the stamp families |
| controls | 1 each | the template's control rows (`ctl_*`, `nosync`, `self`, `bar_handoff`) |

Twins. A twin is checked in SASS against its arm (merge gate): the memory and sync order is the same (hard
operations in order, plain loads and stores the same between them), and exactly the replaced
`MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` pairs became `MEMBAR.ALL.CTA; NOP` (the drain). So a twin keeps the generic
half of the fence and drops the async-proxy half. Register counts may differ (cowr `dr` twins: 27 vs 22).

`pT`/`pF`. They run the same cubin function. The only difference is the knob `delay` (byte 48 of `Params`). The
`none` body ignores that knob: it copies it to a shared knob word, and every volatile load of that word in `none`
is dead (checked by the builder on the PTX). In SASS the guard is a branch around the pair (`@!P0 BRA` on sm_90a,
`BRA.U !UP0` on sm_100a). That is the form ptxas gives Triton's `@p fence.proxy.async` in
`matmul_persistent_subtile`.

## Definitions

- A launch is one kernel launch of an arm. Round 0 is warmup and is excluded.
- A launch is valid when the runner marks it `valid` (no timeouts, word conservation).
- A weak launch has at least one vector with a word of the layout's weak classes (mpa, mpx, wga, tca, cowr:
  `older`; corw, war: `newer`), over all vectors. This is tma-litmus `weak_of`.
- Weak rows and their bounds are reported as well: at-risk bucket rows, from the runner's row scan. They do not
  decide verdicts.
- Bounds are Clopper-Pearson 95 %.
- The scorer is `eval/p6a_analyze.py`. On four tma-litmus confirm files (corw C, war W, cowr C8J32, mpa L on H100
  and B200) it reproduces tma-litmus `scripts/analyze.py` exactly: all 162 groups agree on launches, weak
  launches, weak vectors, at-risk vectors and weak rows.

## Cell validity

A cell is one (GPU model, family, context). Its fencecut verdicts count only if all of these hold:

1. Controls behave. For `ctl_no_copy`, `ctl_wrong_stage`, `ctl_load_first`, `ctl_consume_first` and
   `ctl_copy_done_first`, every launch follows the tma-litmus class rule: all words of the at-risk bucket are in
   the control's classes. The positive controls `nosync`, `self` and `bar_handoff` are weak in at least 90 % of
   their launches.
2. `none`, every twin and `pF` are weak in at least 90 % of their valid launches on each UUID, with at least 12
   valid launches there (the planned size per job: 11 of 12 passes). This is CPSC 521's G1 rate (18 of 20) at
   the size this budget allows. A UUID with fewer than 12 (a truncated run) is pooled with the other UUIDs of
   the GPU model, and the pool needs at least 20 launches and 90 % weak.
3. Occupancy of every fencecut arm, twin and `pF` equals `none`'s (the runner records it per row). Registers are
   reported.

If a cell is not valid, its verdicts are printed with "(cell not valid)". They are then re-run, not interpreted.

## Verdicts (fencecut arms: new, inherited, `pT`)

Valid launches, round 0 excluded, pooled over the jobs of one GPU model:

- **Clean**: 0 weak launches.
- **Fails**: at least 3 weak launches on each of at least 2 UUIDs.
- **TRIAGE**: anything in between: 1-2 weak launches, or 3 or more on one UUID only. Also TRIAGE: any invalid
  launch of a fencecut arm. A TRIAGE gets one follow-up of fixed size: the same config and arms, a fresh seed
  (from 760 up), and as many launches of the arm as the first run gave. The follow-up is decided on the follow-up
  alone, by the same rules. A second TRIAGE is reported as such.

Expected: every fencecut arm is Clean. Planned launches of a new arm, round 0 excluded: H100 16 per job (32
across the two jobs; corw 60 and cowr 120 per job), B200 32. With 32 clean launches the 95 % upper bound on the
weak-launch rate is 0.11.

Reading:

- Store shapes (mpa, mpa_relay, mpa_t, mpx, wga, tca, cowr). `fence.acq_rel.cta` does not hide the race there,
  so a Clean arm whose twins are weak shows the placed fences do the work. If a `__plc_pair` twin is weak and the
  arm is Clean, the fence on the tested pair is the one that matters.
- Load shapes (corw, war). Any drain hides the race, so a Clean arm is reported as "consistent, timing-explained".
  It is not evidence for the placement. These cells have no twins.
- B200. One job, so the Fails rule (2 UUIDs) cannot be met. Every B200 verdict is "provisional (calibration
  depth)".
- `pT` and `pF` share one function. `pT` Clean and `pF` weak means the predicated fence alone closes the race.
- Inherited arms equal a confirmed hand row in SASS. A non-Clean inherited arm contradicts the CPSC 521 result:
  report it and check the hand row in the same run.
- Timing (kernel ms, stamp quantiles) is reported, not tested.

## Job gate

`p6a_job.py` runs a short mpa L entry first: `none` (weight 3), every mpa fencecut function and twin, `pT`, `pF`
and `ctl_wrong_stage`, for 3 rounds. The main config runs only if `none` is weak in at least 4 of its first 6
valid launches, no launch is invalid and no error record was written. The gate entry is context `L@gate`. It is
reported, and kept out of the verdicts.

## Deviations

All of these were written on 2026-12-05, after the two H100 jobs (seeds 710 and 730) were scored and before the
B200 job's results were seen.

- **A1 (scorer bug, not a rule change).** The first scoring used two settings that did not match the frozen text:
  - it held the positive controls (`nosync`, `self`, `bar_handoff`) to rule 2's launch minimum, which rule 1 does
    not set;
  - it kept a per-UUID minimum of 20 from the draft, where the frozen rule 2 says 12.

  With those settings, war W, wga L and wga S were "not valid", although every positive control was weak in
  every launch (8/8 and 4/4 per UUID). `eval/p6a_analyze.py` now follows rules 1 and 2 as written.
- **D1 (a rule change, made after seeing data; reworded after the Fable 5.2 review).** Rule 2 lists "every
  twin" as needing to be weak. The `__plc_pair` twin of the strict optimize output `pf_i__fc_so` (mpa_relay L,
  mpx L) was clean on both UUIDs (0/12 each).
  - **The cause is a builder definition error, not the hardware.** `pair_fences` (`scripts/p6a_build.py`)
    called a fence "on the pair" when replacing it opens the pair under the *union* of the mode's readings and
    relaxed.

    For these two outputs that fence is the writer's fence before `bar.sync 2`; only the strict reading needs
    it. The twin keeps the issuer's fence before the TMA store, which closes the pair under relaxed. So under
    the headline model the twin is no placebo.
  - **This is decidable from the build, with no data.**
    - `scripts/p6a_pair_twins.py` (→ `results/p6a-pair-twins.json`) re-checks every pair twin under relaxed
      alone. Exactly these 2 of the 16 distinct pair twins are closed under relaxed.
    - All the others are open under relaxed, and every one of them was weak on hardware (31 of 31 pair-twin
      results behave as the build's relaxed reading predicts).
  - **The rule, as scoped:**
    - only pair twins that the build record shows closed under relaxed are outcomes, not validity checks;
    - every other twin, `none` and `pF` stay validity checks;
    - the report shows both validity results.
  - **Headline under the frozen rules alone:** 35 Clean verdicts in the 9 H100 cells valid without D1, plus 6
    in the 2 cells valid only with D1.
  - **What the clean twin shows.** It is in effect the hand row `pf_i` plus a writer-side MEMBAR, and `pf_i`
    has hundreds of clean CPSC 521 launches. So it adds a replication at 0/24 (CP95 upper bound 0.14), and no
    counterexample to M★. It is not new evidence that the strict-only fence is unnecessary: M★ was induced
    from that observation.
- **A2.** The job gate entry (`L@gate`) is left out of the verdict table, as "Job gate" says. It is still listed
  in the cells.
