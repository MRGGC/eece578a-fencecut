# P9 pre-registration: timing (does less fence work mean faster kernels?)

*Written 2026-12-06 from the approved plan (`personal/p9-plan.md`: decisions U1–U2, D1–D12, Parts 1–3), the pilot jobs and the variant manifest. A Fable 5.2 (high) review of the first draft found 6 must-fix and 8 should-fix items, and all of them are applied here. The main changes:*
- *R and F get anchor-calibrated quantitative verdicts;*
- *the dose series gets a same-side estimator ρ_dose;*
- *the geomean headlines are named;*
- *nulls are worded honestly where δ contains fences;*
- *the class rationale is replaced, and `rename` is capped;*
- *a budget stop rule is added.*

**Status: FROZEN 2026-12-06, before any main job** (after the Fable 5.2 review and its confirmation pass; all must-fixes applied). After this line only "Deviations" and dated addenda may change. `eval/prereg.py verify results/p9-prereg.md` re-hashes the files in §11. The sha256 of this file at the freeze is in `personal/p9-plan.md`.

## 1. Questions

1. **R: cost model.** On two epilogue-bound CUTLASS GEMMs (coop_c1, pingpong_c1) at K = 64 on H100, which cost model predicts each placement's measured time, once the models are calibrated by the measured cost of all the fences (`stripped` against shipped)? The models are:
   - **count:** fence warp-executions per tile (P7);
   - **rounds:** fences one consumer warp waits on per tile;
   - **static:** the placer's units (ordinal only, see §5).
2. **Dose.** Does a padding fence at the coop_c1 epilogue, before the barrier, cost per warp-execution or per fence round?
3. **K: time table.** What is each placement's time relative to shipped, per kernel and GPU (3 H100s, 2 B200s)? The geomeans are separate for optimize and repair outputs.
4. **F: Figure 2.** On the constructed rare-path kernel, the only place where P7 found a large count win, do the profiled placements run faster, as the calibrated models predict?

## 2. What we already know (the prior), and what the pilots added

**The P6 prior.** P6 recorded these times without claiming them: n = 3 per variant, one process each, fixed order, one H100. coop_c1, µs per GEMM:

| shape | stripped (0 fences) | `oa` at-use (18/tile) | `or` relaxed (11/tile) | shipped (32/tile) | `rd` defensive (45/tile) |
|---|---|---|---|---|---|
| 4096×4096×64 | 17.7–17.9 | 17.8–18.5 | 18.8–19.1 | 19.0–19.3 | 19.1–19.5 |
| 2048³ | 34.6–35.1 | 34.3–34.7 | 34.2–35.0 | 34.4–36.0 | 34.6–35.6 |

- At K = 64 the fences cost about 6–7 %; at 2048³ about nothing.
- The prior fits neither model:
  - `or` has a third of shipped's fence executions but times like it (fits rounds);
  - `oa` looks faster than shipped (fits count).
- P6's per-process spread was ±1–3 %, so the prior is weak.

**Pilots** (controls only; no fencecut variant and no `stripped`):

| job | GPU (UUID) | contents | cost |
|---|---|---|---|
| `318066b3…-u1` | H100 `1fa99820` | 5 Triton/TileLang/fig2 cases ran; the 5 GEMM cases failed in the timer's parameter check (offset ≠ 0; fixed, §9) | $0.072 |
| `2e51e38b…-u2` | H100 `1fa99820` | 8 Hopper GEMM cases, incl. the first cluster launch; L sweep 16/64/256 | $0.084 |
| `1f1fe7cb…-u2` | B200 `ad4c921a` | 7 cases: both sm100 GEMMs (incl. the 2-SM cluster), Triton and TileLang sm_100a | $0.180 |
| `5c80b319…-u1` | H100 `1fa99820` | untimed P7 profiling copies at the 3 unprofiled K = 64 points (D9) | $0.030 |

**What the pilots show:**
- **Precision within a job.** With 200 rounds, a median ratio's 99 % interval spans about ±0.03 % to ±0.10 %. Agreement between GPUs (D5) and layout limit claims, not rounds.
- **L.** L = 16, 64 and 256 give equal medians (coop_c1, 4096×4096×64). The per-round 5–95 % spread is ±0.8, ±0.4 and ±0.2 %, so L is set for a batch of about 2 ms.
- **Layout is real.** coop_c1 cold1 is +0.45 % at 4096×4096×64 (+0.38 % to +0.45 % in three pilot cases). Other cold controls resolve in both directions: coop_c2 cold2 −0.35 %, sm100_1sm_c1 cold1 −0.24 %.
- **Cold padding runs on 11 kernels** (attention, TileLang, Figure 2): there no block is truly cold, and the cold controls show a dose response:

  | kernel | cold1 | cold2 | cold4 |
  |---|---|---|---|
  | `attn_fwd_ws.sm_100a` | −0.09 % | +0.31 % | +0.85 % |
  | `fa_fwd.sm_90a` | +0.04 % | +0.09 % | +0.79 % |

  See §3.
- **native.** Within ±0.3 % on Hopper, except coop_c1 1024×2048×1024 at +0.29 % [0.22, 0.36]. On B200 at 4096×4096×64 it is +0.36 % (1sm) and +0.73 % (2sm), likely CUTLASS's host work in `gemm.run()` with 9.5 µs kernels. It is a flag, not part of δ (§9).
- **Clocks.** H100 at 1980 MHz, 5 of 46 samples under a SW power cap (0x4) at 1800 MHz. B200 at 1965 MHz.
- **Same UUID.** All three H100 pilot jobs landed on one GPU (warm worker reuse); see §4.

## 3. Method (frozen)

The method is the plan's D1–D12 as implemented. The code is the specification, and `results/p9-analysis-rules.md` (hashed) defines every term. In short:

**Measurement**
- One process per kernel. It loads shipped, the placements, `stripped`, `aa` (the baseline's cubin loaded a second time), cold padding `cold1/2/4`, and for GEMMs `native`.
- Rounds: a primer batch (discarded), then one batch of every variant in a seeded random order. Round 0 is dropped. A batch is L launches between one event pair.
- Output checks run before round 1 and after the last round.

**Statistics**
- **Ratio:** time ÷ the baseline's time in the same round. The median over rounds comes with a 99 % binomial order-statistic interval. A pair needs ≥ 100 counted rounds (`min_rounds`).
- **δ** per (job, case) = max(0.3 %, the farthest distance from 1 of the A/A and cold-padding intervals). A case with δ > 2 % is "too noisy": listed, no verdict.
  - A failed output check on a δ control is flagged loudly. The control leaves δ, and the case is marked.
- **Resolved:** the interval lies entirely outside [1 − δ, 1 + δ].
- **D5 replication.**
  - An H100 claim needs the same resolved sign on ≥ 2 distinct UUIDs and the opposite sign on none. With 3 UUIDs that is 2 of 3; if only 2 distinct UUIDs remain, 2 of 2.
  - A B200 claim needs both UUIDs. If both B200 jobs land on one UUID, the B200 results are "single-GPU, no D5 claims".
  - Jobs that share a UUID count once, and they must all agree.
  - **D5 controls GPU and job noise, not layout:** a cubin's layout effect is the same on every GPU.
  - **The layout guard:** a D5 claim whose median deviates from 1 by less than 2δ on its UUIDs is worded "marginal (may be layout)". This is how claims guard against the pilot's ±0.45 % layout effects.

**SASS classes** (manifest `clean_sass.class`, `fencecut/sassclean.py`):
- **clean:** the instruction stream equals shipped's apart from the fences. Scheduling-control fields may differ (15 placements and 70 variants including controls; e.g. coop_c1 `or` 13 fields, pingpong `or` 23).
- **local:** only the order changed, apart from the edit's own instructions (trampoline branches, `@!PT` dummies), with the same registers and spills.
- **rename:** the same instruction multiset once register and predicate names are canonicalised, with the same registers and spills, and **at most 16 renamed instructions** (`RENAME_MAX`). Canonicalisation maps every register number to one placeholder, so this is not a dataflow check.
- **unclean:** anything else.

Counts: 154 variants, of which 91 are clean, 29 local, 8 rename and 26 unclean. The 8 rename variants are coop_c1 `por`; `rr` on the three sm_100a Triton matmuls; `issue2634_dense` `rs`; and Figure 2's `rs`, `por` and `guide`.

**Amendment of D6/D7, and why.**
- Clean, local and rename variants enter scoring, claims and the primary geomeans.
- Unclean variants are timed and reported in a separate block ("faster/slower, codegen changed (not attributed to fences)"). A second geomean over every correct variant is labelled "incl. codegen-changed".
- **The reason is not that cold padding covers these changes; it does not.** The reason is a bound. The review split every local placement into basic blocks: no block's instruction multiset differs, so every move stays inside a block, within about 12 instructions of an inserted fence. That is what ptxas does when a fence is placed there. At K = 64 each such block runs about once per tile, so the moves cost a few issue slots against about 60 cycles per fence round. The same holds for the small renames (2–6 instructions on coop_c1, Figure 2 and Triton; 16 on issue2634).
- **Labels and a sensitivity check:**
  - Every claim prints the class, e.g. "speedup (D5; local)".
  - R's and F's verdicts are also reported under a clean-only scoring set (config `sensitivity_scoring_classes`), beside the main ones. This check is thin: on coop_c1 and pingpong_c1 only `or` is clean, and on Figure 2 no scored placement is (F's sensitivity verdict reads "no data").
  - **The decisive coop_c1 placements `oa` and `rd` are local, and `por` is rename.**

**δ that contains fences (11 kernels).** On these kernels the cold padding sits in a once-per-CTA block, so δ contains up to N fence executions per unit:

| kernel | N added by cold4 |
|---|---|
| `attn_fwd`, `attn_fwd_causal` (sm_90a and sm_100a) | +16 per CTA |
| `attn_fwd_ws.sm_100a` | +48 per CTA |
| `fa_fwd.sm_90a`, `fa_fwd.sm_100a`, `issue2634_dense.sm_90a` | +32 per CTA |
| `fa_fwd_perf.sm_100a`, `fa_fwd_causal.sm_100a` | +48 per CTA |
| `fig2.sm_90a` | +0.25 per CTA-iteration |

- δ stays as defined for speedup and slowdown claims, which is conservative.
- An unresolved result on these kernels is worded "not resolved against a δ that itself contains up to N fence executions per unit; no statement that placement does not matter".
- cold1/2/4 against the baseline are reported as a descriptive dose line.
- On the other 10 kernels (the 5 GEMMs and the 5 Triton matmuls) the cold padding never runs, and δ is layout and noise only.

**Host time.**
- A case whose median enqueue fraction is ≥ 0.8 is **host-bound**: no claim, and it leaves the geomeans.
- A fraction ≥ 0.5 is **host-influenced**: claims allowed, labelled. In the pilots, the `fa_fwd` kernels were at 0.59 and 0.63.
- `issue2634_dense.sm_90a` (about 4.5 µs) was not piloted.

**Wording (D7).** "Speedup" and "slowdown" are used only for correct variants in the scoring classes, D5-replicated, not host-bound, with the class label. `stripped` and the padding variants never get that wording.

## 4. Jobs (frozen)

| job | runs | GPUs | cases | estimate per job | worst case per job |
|---|---|---|---|---|---|
| main-G | R, dose, K: coop_c1, pingpong_c1, coop_c2 (5 shapes each; dose variants at coop_c1 4096×4096×64 and 8192×4096×64; `aa` at every shape) | H100 ×3 | 15 | 239 s | $0.74 |
| main-T | F: Figure 2 (3 shapes, **first in the job**); K: Triton sm_90a (4 kernels × 3 shapes), TileLang `fa_fwd.sm_90a`, `issue2634_dense.sm_90a` | H100 ×3 | 17 | 231 s | $0.72 |
| main-B | K: sm100_1sm_c1, sm100_2sm_c2 (5 shapes each), Triton sm_100a (6 × 3), TileLang sm_100a (3) | B200 ×2 | 31 | 350 s | $1.85 |

**Job settings**
- Descriptions: `hw/p9/jobs/main_{g_h100,t_h100,b200}.json` (hashed). R = 200 rounds, 1 s warm-up, a 40 s budget per case, data seed 1.
- L is set for a batch of about 2 ms. GEMMs use the pilots' per-launch times; the other shapes are scaled by work.
- Each record's `env.json` keeps the GPU product name, because H100 PCIe and SXM differ.

**Replicate bundles** (each with its own job name and order seed, so round orders differ between GPUs):
```
python3 hw/p9/bundle.py --desc hw/p9/jobs/main_g_h100.json --job p9-main-g-h100-{1,2,3} --order-seed {9101,9102,9103}
python3 hw/p9/bundle.py --desc hw/p9/jobs/main_t_h100.json --job p9-main-t-h100-{1,2,3} --order-seed {9151,9152,9153}
python3 hw/p9/bundle.py --desc hw/p9/jobs/main_b200.json   --job p9-main-b200-{1,2}     --order-seed {9201,9202}
```
- **Resubmission:** `-4` with seed 9104 / 9154, or `-3` with seed 9203 on B200.
- A resubmission is decided from the UUIDs alone, before any timing is read. It happens once, when two replicates of one job share a UUID.

**Submission order**
1. The 3 main-G jobs together. The H100 endpoint has 4 idle workers, so 3 simultaneous jobs go to 3 workers.
2. Then the 3 main-T jobs together.
3. Then main-B, two together, under the stop rule.

**Budget stop rule** (U1, cap $7 for P9; P9 starts at ledger $9.239):
- Before each submission: P9 spent so far + that submission's worst case ≤ $7.
- main-B goes as a pair only if P9 spent is ≤ $3.30 when it is submitted (ledger ≤ $12.54); otherwise one B200 job at a time.
- Expected total: about $2.1 (the pilots billed about 0.45× their estimate). P9 has spent $0.37.
- The H100 triples' worst cases are $2.22 (main-G) and $2.16 (main-T), so their cost is stated before submission (CLAUDE.md, > $2).

**Analysis input.** Only the main jobs' raw dirs (`results/raw/runpod/<id>/` of the p9-main-* jobs, listed in the summary). The pilots are excluded: they share case names and UUID `1fa99820`. One command:

`eval/p9_timing.py <main raw dirs> --prereg-config results/p9-prereg-config.json --out results/p9-timing`

## 5. Experiment R: models, predictions and verdicts (frozen)

**Kernels and shapes:**
- coop_c1 and pingpong_c1 on H100. Verdicts use the K = 64 shapes 4096×4096×64, 8192×4096×64 and 8192×8192×64.
- 2048³ and 1024×2048×1024 (one tile per CTA) are reported descriptively with the same calculation.

**Variants:**
- scored placements: shipped, `rd`, `or`, `oa`, and `por` (coop_c1; rename). On pingpong `por` = `or`;
- the anchor `stripped`;
- aliases (identical SASS, timed once): `rr`, `rs`, `os` and `ou` are shipped.

**Model values per tile.** All measured: P7, plus the P9 profiling job at the three new points; every P7 closed form matched exactly.

| kernel | model | shipped | rd | or | oa | por | stripped |
|---|---|---|---|---|---|---|---|
| coop_c1 (K = 64) | count | 32 | 45 | 11 | 18 | 10.97–11.74 | 0 |
| | rounds | 4 | 9 | 4 | 9 | 4.87–4.97 | 0 |
| | static | 320 | 1340 | 110 | 1160 | 120 | 0 |
| pingpong_c1 (K = 64) | count | 32 | 45 | 11 | 14 | = or | 0 |
| | rounds | 8 | 17 | 8 | 9 | = or | 0 |
| | static | 640 | 1780 | 220 | 1240 | = or | 0 |
| coop_c1 2048³ | count / rounds | 32 / 4 | 324 / 40 | 11 / 4 | 328 / 40 | 7.9 / 4.5 | 0 |

**The primary verdict: anchor-calibrated, quantitative** (count and rounds; static is not a per-execution cost, so it gets the ordinal table only):
1. Per H100 UUID and K = 64 shape, the fence fraction is f = 1 − median(t_stripped / t_shipped), with its interval.
2. A placement's predicted ratio to shipped under model m is ρ_m(i) = 1 + f · (c_i / c_shipped − 1). f's interval is first widened by ±δ of that job (the anchor is a cubin with its own layout effect), then carried into ρ's through its endpoints. A UUID that ran several jobs is consistent only if all its jobs are.
3. Placement i is *consistent* with m on a UUID if its measured interval, widened by ±δ, meets ρ_m(i)'s interval. Otherwise it is *inconsistent*.
4. **m holds on a kernel** if every scored placement is consistent on ≥ 2 UUIDs at ≥ 2 of the 3 K = 64 shapes that are informative, and inconsistent on ≥ 2 UUIDs at none of them. An inconsistency that disappears when the measured interval is widened by ±2δ is "marginally inconsistent". A model that fails only through such inconsistencies is worded "fails, marginal (may be layout)".
5. If `stripped` is not D5-resolved faster than shipped at a shape, that shape is *uninformative*. With ≥ 2 uninformative shapes, R on that kernel is *uninformative*.
6. **If both count and rounds hold on a kernel, the verdict is "not discriminated".**
7. The three K = 64 shapes have nearly identical per-tile model values. They are replicates of one test across problem sizes, not three independent tests; hence "≥ 2 of 3 shapes", never a pooled pair count.

**Descriptive, never a verdict:**
- the ordinal pair table, with classes concordant / discordant / unresolved / tie-consistent (tie band 1.25×), which also marks a "tie violated" (a predicted tie with a D5 claim) and a "null vs predicted effect" (a directional pair inside ±δ on ≥ 2 UUIDs with |ρ_m − 1| ≥ 2δ);
- the static model;
- `rounds_producer1` (sensitivity);
- the clean-only verdict (sensitivity).

**Predictions.** Generated by `eval/p9_timing.py --predictions` into `results/p9-predictions.md` (hashed), for all 5 shapes. With f ≈ 0.06 (the P6 prior at K = 64), ρ in % against shipped:

| placement (coop_c1, K = 64) | count ρ | rounds ρ |
|---|---|---|
| `or` | −3.9 % | 0 |
| `por` | −3.9 % | +1.3 % |
| `oa` | −2.6 % | +7.5 % |
| `rd` | +2.4 % | +7.5 % |

| placement (pingpong_c1, K = 64) | count ρ | rounds ρ |
|---|---|---|
| `or` | −3.9 % | 0 |
| `oa` | −3.4 % | +0.8 % |
| `rd` | +2.4 % | +6.75 % |

The real f comes from the data. These numbers only show that the two models separate by several δ (δ ≈ 0.3–0.6 %) on `or`, `oa` and `rd`.

**Our expectations,** written before any placement was timed in-process. They are not part of any verdict:
1. `stripped` resolves faster than shipped at the K = 64 shapes on both kernels by 3–7 %, so R is informative there. At 2048³ and 1024×2048×1024 the anchor is unresolved, and the large-K tables are uninformative. At 2048³ all models predict `rd` and `oa` to be about 10× costlier than shipped, and the prior says no difference.
2. On coop_c1 the prior puts `or` at rounds (≈ shipped) and `oa` at count (faster). We expect **neither model to hold on coop_c1**: a fence's position (before or after the epilogue barrier, which warps run it) matters beyond count and rounds.
3. On pingpong_c1 we have no prior and make no prediction.

## 6. Dose series (frozen)

**Setup.** coop_c1 at 4096×4096×64 and 8192×4096×64 on H100. Padding fences at one epilogue site per subtile:

| arm | where | variants | class |
|---|---|---|---|
| a | all 8 consumer warps, before the barrier | `da1`, `da2`, `da4` | clean |
| b | the issuing thread, after the barrier | `db1`, `db8`, `db16`, `db32` | clean |
| c | one guarded consumer warp, before the barrier | `dc1`, `dc8` | local |

- `db1` is a fresh fence at a new position, not padding after an existing one.
- Arm c's guard adds a BSSY/BSYNC/BRA per subtile in all 8 warps. Its cost cancels in dc8 − dc1.
- Every dose cubin passed the fence-pair gate.

**The primary dose verdict uses the same side, before the barrier:**

ρ_dose = [Δt(da2) − Δt(da1)] ÷ [Δt(dc8) − Δt(dc1)]

- Numerator: 8 warps each add one fence (+32 count, +4 rounds per tile).
- Denominator: one warp adds 7 fences (+28 count, +28 rounds).
- **count predicts 32/28 = 1.14; rounds predicts 4/28 = 0.14.**

| ρ_dose's interval lies in | verdict |
|---|---|
| [0.57, 2.3] | "per warp-execution" |
| [0.07, 0.29] | "per round" |
| neither range | "neither" |

ρ_dose is the median over rounds of the per-round ratio, with the order-statistic interval. It is undefined unless the denominator's interval lies above 0, and then the verdict is "neither". The verdict needs D5 at both dose shapes: ≥ 2 of 3 UUIDs give the band, and none gives the other band. A UUID with one too-noisy job and one banded job is "mixed". "No data" applies only when the four variants are missing or below `min_rounds` on every unit.

**Descriptive comparisons:**
- `da1` vs `db8`, `da2` vs `db16`, `da4` vs `db32`: "count-matched, side differs" (warps and side both change);
- side: (db8 − db1) vs (dc8 − dc1);
- `da1` vs `dc8`: count 64 = 64, rounds 8 vs 36, same side;
- the through-origin slope fits (ns per added warp-execution and per added round), and each placement's Δt predicted from them.

**Expectation:** fences from different warps overlap, so ρ_dose ≈ 0.14, "per round". Not part of any verdict.

## 7. Experiment K: time table and geomeans (frozen)

**Time table.** Per kernel × shape × GPU, each variant's median ratio to shipped per UUID, with:
- the 99 % interval and δ (and whether δ contains fences);
- the D5 verdict;
- the SASS class;
- the host label;
- P7 fences per unit;
- Δns per unit (tile, CTA or CTA-iteration);
- cycles per fence round.

**Optimize and repair outputs.**
- `optimize` outputs show "what M★ is worth" and are never shipped as fixes.
- `repair` outputs show the time price of ordering the Relaxed findings. They are not only on sm_100a: on sm_90a, `attn_fwd` `rr` runs 16 fences per CTA against shipped's 8, `fa_fwd` `rs` 5 against 1, and `issue2634_dense` `rs` 144 against 16.
- A `por`/`pos` alias keeps its entry's operation.

**Geomeans (D12)**
- **Headline groups:** per GPU model, "optimize relaxed" and "repair relaxed". All other labels are secondary.
- Each headline geomean is taken over the **kernels whose SASS differs from shipped**, with "n changed / n identical" beside it; identical kernels are listed, not averaged in at 1.0.
- One shape per kernel: 2048³ for every GEMM and Triton matmul, 2×16×2048 for attention, and each TileLang kernel's one shape. These are representative workloads, not the K = 64 shapes where fences matter most. Figure 2 is left out.
- A kernel's value is the geometric mean over its UUIDs of the per-UUID medians. The min–max over kernels is reported; there is no bootstrap.
- The primary set (scoring classes) and "incl. codegen-changed" are shown side by side.
- Host-bound cases leave the geomeans entirely: a case host-bound on any UUID is left out on all of them.
- **Headline group sizes** (from the manifest; a geomean over 1–2 kernels says so):

  | GPU | group | changed (primary) | changed, codegen-changed only | identical |
  |---|---|---|---|---|
  | H100 | optimize relaxed | 4 | 1 | 2 |
  | H100 | repair relaxed | 2 (both attention; δ contains fences) | 0 | 5 |
  | B200 | optimize relaxed | 1 (`sm100_1sm_c1`, the same cubin as its repair relaxed) | 0 | 1 |
  | B200 | repair relaxed | 6 | 4 | 1 |

**Expectation:** headline geomeans within ±1 % of 1. The likely exceptions are repairs that add fences to loops (TileLang sm_100a `rd`, Triton `ra`, mostly unclean). `matmul_persistent_subtile.sm_90a` `or` (324 against 16 fence executions per tile) is unclean, so it appears only in "incl. codegen-changed".

## 8. Experiment F: Figure 2 (frozen)

**Setup.**
- `fig2.sm_90a` on H100 at it64_rare0, it64_rare4 and it64_rare64.
- The baseline and anchor is `none` (no fence; its output is expected wrong).
- Figure 2 runs first in main-T, so a late job cannot shorten it. It is labelled "constructed" everywhere.

**Variants and models per CTA-iteration** (count / rounds / static):

| variant | class | count (k = 0 / 4 / 64) | rounds (k = 0 / 4 / 64) | static |
|---|---|---|---|---|
| `rr` repair relaxed (reference) | local | 2 / 2 / 2 | 2 / 2 / 2 | 20 |
| `ra` repair at-use | local | 3 / 3 / 3 | 3 / 3 / 3 | 30 |
| `rs` repair strict | rename | 4.06 / 4.06 / 4.06 | 1.02 / 1.02 / 1.02 | 44 |
| `guide` (programming-guide placement) | rename | 4.06 / 4.06 / 4.06 | 1.02 / 1.02 / 1.02 | 44 |
| `por` profiled relaxed | rename | 0.06 / 0.31 / 4.06 | 0.016 / 0.08 / 1.02 | 84 |

**Verdict.** The same anchor-calibrated quantitative verdict as R, in its own section and never mixed with R's:
- f_rr = median(t_rr / t_none) − 1, with its interval widened by ±δ, as in R;
- ρ_m(i) = 1 + f_rr · c_i / c_rr;
- uninformative if `rr` is not D5-resolved slower than `none`;
- the ordinal table is descriptive.

`por` at k = 0 adds as many fences as cold1. A resolution there is not expected.

**Expectation:** `por` is fastest at k = 0 and 4 if a common-path fence costs anything measurable, and its advantage shrinks at k = 64.

## 9. Deviations from the plan known at the freeze

1. **Timer fix.** The GEMM timer's parameter check required offset 0. ptxas places the 128-aligned `Params` at 0x70. The check was removed (`hw/p9/p9_rounds.cuh`; the driver places `kernelParams`). The timers were rebuilt, and their gates pass.
2. **Pilot (D3), extended:**
   - a second H100 pilot (GEMMs only) after the fix;
   - a B200 pilot (the sm_100a GEMM and cluster launch paths had never run);
   - the D9 profiling job. Every P7 closed form matched the new counts exactly.
3. **SASS classes** `local` and `rename` (cap 16), and the D6/D7 amendment (§3).
4. **Variant set:**
   - Triton is split 4 sm_90a + 6 sm_100a, as in P7;
   - the profiled names `por`/`pos` are kept, also on repair rows;
   - the Figure 2 shapes are named `it64_rare0/4/64`, and a `guide` variant is added;
   - the B200 K = 64 shapes are 4096×4096×64 and 8192×8192×64. sm100 at 8192×8192×64 and coop_c2 at 8192×4096×64 and 8192×8192×64 have no count (not profiled; K table only).
5. **Cold padding:**
   - on 11 kernels it runs once per CTA (§3);
   - coop_c2 cold1/2/4 fail the SASS-position gate only through an anchor mismatch (ptxas's own `BAR.SYNC` after `UCGABAR_WAIT`), so the position was checked by hand and accepted;
   - sasspos ignores the scoreboard rule for padding fences.
6. **Model approximations:**
   - the sm100 CLC fence guard is over-approximated (rounds 5.14 against about 6 by hand);
   - sm100 Triton `ws` and TileLang declare no producer warps, so `rounds_producer1` = `rounds`.
7. **Main jobs and controls:**
   - main-G and main-T are separate (the merged estimate, 455 s, exceeds 450 s);
   - each job has replicate bundles with distinct order seeds;
   - `aa` was added to coop_c1's explicit variant list at three shapes (found in the prereg review; the plan log has the review);
   - Figure 2 is moved to the front of main-T.
8. **`native`.** The plan's Verification would make a case with `native` outside δ "too noisy". It is now only a flag, because the B200 pilot shows `native` measures CUTLASS's host launch path as well as the kernel.
9. **R's verdict.** The plan's ordinal "model holds" rule (≥ half of the directional pairs concordant, none discordant) is demoted to a descriptive table. It could not fail the model it should, and the three shapes pseudo-replicate it. The anchor-calibrated rule in §5 replaces it. The same change is made for the dose series (ρ_dose, §6).

## 10. What we will be able to say, and what not

**We can say,** for these kernels, shapes and GPUs (3 H100s and 2 B200s, unlocked clocks):
- each placement's time relative to shipped, with intervals and SASS class;
- whether count or rounds, calibrated by the measured cost of all the fences, predicts the placements' times on coop_c1 and pingpong_c1 at K = 64, or whether the data cannot discriminate them;
- whether a padding fence at the coop_c1 epilogue costs per warp-execution or per round;
- whether Figure 2's profiled placement is faster.

**We cannot say** anything:
- at locked clocks;
- about other GPUs, SM counts or shapes;
- about whole models;
- about unqualified-fence rewrites on production code (none exists; H§7 for the 3.0× litmus result);
- about the CUTLASS examples;
- about Figure 2 on B200.

**On non-claims:** a result that resolves on some UUIDs but fails D5 is worded "resolved on k of n UUIDs, not replicated (no D5 claim)"; with fewer than 2 distinct UUIDs, "single-GPU, no D5 claims". Null wording is used only when no UUID resolves. An unresolved result on the 10 kernels whose cold padding never runs (the 5 GEMMs and the 5 Triton matmuls) means "no difference beyond δ (layout and noise)". On the other 11 kernels it means only "not resolved against a δ that contains fences" (§3).

## 11. File hashes (at the freeze)

| file | sha256 |
|---|---|
| `results/p9-variants.json` | `67eaf7f6958c6c0c094fec258dbe4a94d8a996e5eecf935b881c16f0acddb595` |
| `results/p9-prereg-config.json` | `bbe2f8bf4a92dafd14d704427374dfb3f444223034323b923aca6d727b57c067` |
| `results/p9-analysis-rules.md` | `2edbdff7526798aec529cf492527af5e42dabd07c33d41881c8f791326f6ab4e` |
| `results/p9-predictions.md` | `57e8a0e440359ea35fc23cfe8a9c241347c8ecf0128c92b5cf33f905bb83691d` |
| `results/p9-predictions.json` | `afa30f614934ae6d12e95892d11213b3b7c5146665f747b2d15bcd4e99e2eba4` |
| `eval/p9_timing.py` | `221d3e4d9d6611ef0e72a11ab6f0dd02d21e081421beff99cee6839b27550ebc` |
| `eval/p9_plots.py` | `944574219c3653a4e3bac65846a68a10e51a18848d8bf60d12e4709f210dd0e2` |
| `eval/prereg.py` | `5b786b92f5bee4817f55618f2654c5a0b2fdb598df770625175aceb56f2b0443` |
| `fencecut/sassclean.py` | `fac00117d2108a028e7a347556639175b43f4b8f4c40e9032c04b2f4e7cc13c4` |
| `scripts/p9_variants.py` | `c001927a3d9e145353a72dcac87995fc84c65bca9e765a3b29d7ea07fdcfa119` |
| `scripts/p9_reclass.py` | `2a80c5c96bc5bb1874ff9cfeafabb91194678ffe0cc73e09dbc4e1db25277214` |
| `hw/p9/build_gemm.py` | `947d0f0dc4505c3a9a5a84c787be65d3fb4a21e3d05d44341ab90a7a75b82c24` |
| `hw/p9/bundle.py` | `5f907823973f7da05386e3f8eb7b27f5185d3f74de62d3642b312685fc4a5991` |
| `hw/p9/envlog.py` | `e784ffb7aa2066dc78f81e9a6b56208ab2474fe5272d219c12ac1d23506f8a5e` |
| `hw/p9/gemm_spec.py` | `15e38e28b2ba920d1acb09a9ad47842882e97283346164a866bb1b71ba660345` |
| `hw/p9/prof_extra.py` | `eed027efa9edb02f3ae0bc866bb32f1c01d2749928e0ce8754dfd24dbbb9d802` |
| `hw/p9/rounds.py` | `0c9f230e52f0cb907ad53c3a66c726ced589e434e0d32a931436c1095d8cb698` |
| `hw/p9/run_job.py` | `65931a2c1917bbb579360b483beb70cf47b9708df3dc837ddd057472fa83f97f` |
| `hw/p9/time_fig2.py` | `76c967c3f70aa9243ea4af02ea581d372bc6d02b81ced77f4e7b50be65c942bb` |
| `hw/p9/time_tilelang.py` | `f46363553735c7660307db79369f8879c4257c901eef1583bf07585a07b5eb15` |
| `hw/p9/time_triton.py` | `5626d4e782225b466134460637f259019c61091883dff831c0c0c201c4c11a6f` |
| `hw/p9/gemm_time.cu` | `c167d40792f8c1d8ed0e8d7a7d459b6b4dbb436cc13d803f07cc5044c2cabaa6` |
| `hw/p9/toy_time.cu` | `12a22e4b105e339697cd61203c8812b08f5410656e20dd4d1beb0d5c4d6627e8` |
| `hw/p9/p9_rounds.cuh` | `5288510173678474d1ec557fb2d62f346b4fe257b91f82d3d0ee4479f413e58e` |
| `hw/p9/README.md` | `c0c392848807c164ba711ea7d8bbe75a4fa9d8d583d12f9aeb507b2c9c205450` |
| `hw/p9/jobs/main_b200.json` | `f67d5123665c0a4b6447e2bc29efa23de0bd6721ce1e17dbd8a23b27b53df233` |
| `hw/p9/jobs/main_g_h100.json` | `0230bbaf68dbdc9e63f677b0dbbd1b214ef9c30271bc5cbb4b5fb7f80f57f13b` |
| `hw/p9/jobs/main_t_h100.json` | `f8d4fb00a99750ccb742b5dff82b6b039dc06348ecae9b886338ce64cc34fc39` |
| `build/p9/bin/gemm_time_coop_c1` | `35a6a6d3ea9358b162cb247cac0bb93cc1af073ed298b0ebf54fc0685f1d5043` |
| `build/p9/bin/gemm_time_coop_c2` | `fc13530b9b4fa9a4d7fd41434025e58de0bdc5aa5249d3dd46df44767a0918ad` |
| `build/p9/bin/gemm_time_pingpong_c1` | `d3ac24eb8dfbdea0761d42fbe1486332574a2253b074d39b4f3794ddda944d14` |
| `build/p9/bin/gemm_time_sm100_1sm_c1` | `021bc0015a4577f763c60ac8f112aac76dfdc8175542078be5a0db5f3052f3ba` |
| `build/p9/bin/gemm_time_sm100_2sm_c2` | `05674ca569b2cf255f92e1cc909912d9d2511aca20a8f24ba7cc8dfb5facf1ed` |
| `build/p9/bin/build.json` | `f1beda40032b8b99a978eea02aee28a424897c7e99360fd119e7274fe2b49d0d` |
| `results/p9-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/MAP.json` | `8cd1591924e096b70977cf2f8a3bcd3d17c67f34838594a2dce33239edfde652` |
| `results/p9-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/h100.8192x8192x64.json` | `db914d99a5d4626c473a3fadfb87cc651f32c33505f029422ed00459e60e9e5f` |
| `results/p9-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/MAP.json` | `848c70ce614b337ef06b100bf220c138319f3c79f847c67b069b9550e65d65dc` |
| `results/p9-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.8192x4096x64.json` | `cd687c4ebcc058b9ebbfd9da998349cd100bfac364d1be4d8bdd4bb46553910a` |
| `results/p9-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.8192x8192x64.json` | `34423c231e0c036a691c187aacebfcbd8c62f2ab07029bb68b161fdefe9f3288` |
| `results/p9-profiles/README.md` | `f52fbd529800083cc759b7bd84e11fa804d878a1879b82daf727e6f9ef730096` |
| `hw/triton/run.py` | `8935e5b1e727f42a3dd8b51ca6ab82420eb8e5faf4e747e5f2c6a5cbafcf1e8b` |
| `hw/triton/trdrv.py` | `225f0e84c9306b89eda3def16d9d080c7ae07637c28505d54e44984a480dfdc0` |
| `hw/triton/trlayout.py` | `b56c493240ad32dfe42c5f40fbfc72d71e963733be785ad1567b7e55924173a4` |
| `hw/triton/trspec.py` | `e873c687ac2e0c227410a46cc9b94a9d610cd98e5b71f1d1c359b77b8dab5522` |
| `hw/triton/trref.py` | `55d12301ac44e6c67769aeccc1d6a8ce6f574be7578271aa7932af36de6d4a5a` |
| `hw/tilelang/run.py` | `db7915faa75f76a812be8c69bbe14d3af2a520da5e71ba4f76428de48a7529bd` |
| `hw/tilelang/cudrv.py` | `06b1b2b27a7b7b139f1ee6b70eb09805a3ef73aa9aa66faf378eea3250c8ab64` |
| `runner/fig2.py` | `ed5beb3582433ec1192c057f56db22a73d1f1a6cbd7868518afe73716a08d615` |
| `results/p7-fu/cutlass/gemm_sm90_coop_c1.sm_90a.prof/h100.8192x4096x64.json` | `811d8c3cc7f9d7a836c66ae0781a72fe4a45900a94a34f038e4f827efea8adad` |
| `results/p7-profiles/cutlass/gemm_sm100_1sm_c1.sm_100a/b200.1024x2048x1024.json` | `84854a7e4fc459ccd3b7cf4a8f3c2a581792e6910286a15d5e7d26cf21ccf5d9` |
| `results/p7-profiles/cutlass/gemm_sm100_1sm_c1.sm_100a/b200.2000x3992x1048.json` | `30edbb4ef5f808b821ddb64d9b8df82e3b73f53fa3ca140d8039970199ba391e` |
| `results/p7-profiles/cutlass/gemm_sm100_1sm_c1.sm_100a/b200.2048x2048x2048.json` | `9a074191680bdd793ed41c17c027913f969cfa6b4a1d8fac1d2cfa50b2fc2014` |
| `results/p7-profiles/cutlass/gemm_sm100_1sm_c1.sm_100a/b200.4096x4096x64.json` | `94835f00c54d7b7044af456f6436802eaf9ffed99110cd5aa0747df4b02f4d8b` |
| `results/p7-profiles/cutlass/gemm_sm100_2sm_c2.sm_100a/b200.1024x2048x1024.json` | `65efe7432b18c06e9e949399ead89b5749571abc38cbe561a376fb0dfd4e0609` |
| `results/p7-profiles/cutlass/gemm_sm100_2sm_c2.sm_100a/b200.2000x3992x1048.json` | `27f4bf618399571b90d5faf73c3f61cf835fbf73f78717ecfb54c8af3314066c` |
| `results/p7-profiles/cutlass/gemm_sm100_2sm_c2.sm_100a/b200.2048x2048x2048.json` | `0bf7461affca7f58c0b8e3ee624ec100a772a6b84a54bdda2bc3a8cf1e35c7d2` |
| `results/p7-profiles/cutlass/gemm_sm100_2sm_c2.sm_100a/b200.4096x4096x64.json` | `6158e7f69be1055a149644302cc1ef6d59eecfde58ea5fd3ad8a465d8977f42c` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/h100.1024x2048x1024.json` | `1568479c0c022b3441c88590b18e19393b13b781091a914ff787ef9bfa02a5c5` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/h100.2048x2048x2048.json` | `d72377d2cb7faf27c80c582eab6205b1ff59b78c1d75284ac4ae68f60c3e52f9` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/h100.4096x4096x64.json` | `cf5beb72d2412b966a67e2dcedc2e3fe1b8cb2ed1944e3bdc44a6b2b9b7ae470` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c2.sm_90a/h100.1024x2048x1024.json` | `bf269062b3392da00d6548d55e38ef26f486feb31efc207ad2206bb407afb2eb` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c2.sm_90a/h100.2048x2048x2048.json` | `7d830a59574f86d2f1b0eab91563227a96c0aa2e6342d06e5737d3ee81bdf59b` |
| `results/p7-profiles/cutlass/gemm_sm90_coop_c2.sm_90a/h100.4096x4096x64.json` | `a76e65a64a18d6bea1bef26484aed5bd28e015426cc5facc979ac2fcc73622cd` |
| `results/p7-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.1024x2048x1024.json` | `1c859dc863c9620a1ffe99191d3ca57e667053a3521e1f44658cd59670b5d7d8` |
| `results/p7-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.2048x2048x2048.json` | `12b8bb12e8eb692a8ec0585d978fba6942df91209bbac33842d8e00e42aa1f1e` |
| `results/p7-profiles/cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.4096x4096x64.json` | `69dbe3e86fc8b5971982853027ad9a229860967fb2b9d1e94389c7e9bbeb8679` |
| `results/p7-profiles/synthetic/fig2_none.sm_90a/h100.it64_rare0.json` | `e49ed29a53dfcf5a56533829cce52840614ca2a810317f1af9ebe3c39b1a95eb` |
| `results/p7-profiles/synthetic/fig2_none.sm_90a/h100.it64_rare4.json` | `f518ad8886a1a40c2e0e781dfe9415a77da2160eb1186444639b691ff9b92be1` |
| `results/p7-profiles/synthetic/fig2_none.sm_90a/h100.it64_rare64.json` | `f087c342ef7dbef09dbb4a1dd5fde90394e15beaa683f55ce851dd83465c6b12` |
| `results/p7-profiles/tilelang/fa_fwd.sm_100a/b200.b1h1s256d64.json` | `b8e270147254054206d34580b7c14d0dece4771c89215e020d91076bc7a80517` |
| `results/p7-profiles/tilelang/fa_fwd.sm_90a/h100.b1h1s256d64.json` | `3b094f2f93ffb68cc8b26be9456e73f26b8e0280759a65c38345ccb6fac8b29c` |
| `results/p7-profiles/tilelang/fa_fwd_causal.sm_100a/b200.b1h32s4096d128_causal.json` | `8e4121d88d42f57dc4bf51b10d29edb1d5487444ef27b03514f9145660d41fc0` |
| `results/p7-profiles/tilelang/fa_fwd_perf.sm_100a/b200.b1h32s4096d128.json` | `14b08e1e06c5a1bb5a5b0d0ef7c99ea1fe184177ac660d00898348c06bd8c8b4` |
| `results/p7-profiles/tilelang/issue2634_dense.sm_90a/h100.256x256x256.json` | `27f06a7ce5f7de0c1a975f7a140e12c493faa066e8bbade4518d709ec3d24646` |
| `results/p7-profiles/triton/attn_fwd.sm_100a/b200.1x8x1024.json` | `b4a2dab4b7c33ce0d22968b1bf0908060e6d54efdd6c7b456696335670f25514` |
| `results/p7-profiles/triton/attn_fwd.sm_100a/b200.2x16x2048.json` | `a99d359c6c0bcb1a8c4ad0776112fd0a880aa58dce3cd028839d10426a0904f5` |
| `results/p7-profiles/triton/attn_fwd.sm_100a/b200.3x5x384.json` | `651e752e237a5fb36c6ac5967cd8579a735f4f51cd1943d0c4e46ceeb9564051` |
| `results/p7-profiles/triton/attn_fwd.sm_90a/h100.1x8x1024.json` | `5adb0954aa601fac69fb5d2401c0dcfcbdd03eba026c28eb9b6f970ca9507dee` |
| `results/p7-profiles/triton/attn_fwd.sm_90a/h100.2x16x2048.json` | `8242eb49cc01567e654041c0b31440a4154c9a1fe54270db6fd7f8aa6271b633` |
| `results/p7-profiles/triton/attn_fwd.sm_90a/h100.3x5x384.json` | `9e002054f906d71dfb53b2e5c73c0e9cde782bf27a73033bea3631a96904e000` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_100a/b200.1x8x1024.json` | `ce87a4b1649346e802c87ab4d57783ed814c8cbdc3be328ff851a1ed9616001e` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_100a/b200.2x16x2048.json` | `b482206b9c8e8e7733acfbd748cd53e254d4cc2d3385cee534763cd6009e2723` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_100a/b200.3x5x384.json` | `1d18b2485b358bec4b1083a2ab33f26a0f728a395449cc189d20a9f91ec22656` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_90a/h100.1x8x1024.json` | `ac97bc3d5eb612629bd59a92344e00a02b3812d12a3d9e207d3ac39d2dd499e1` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_90a/h100.2x16x2048.json` | `e1161f0d7d22560cb7195d13712af8265c263470e218b401be6468dddf0bbfa0` |
| `results/p7-profiles/triton/attn_fwd_causal.sm_90a/h100.3x5x384.json` | `a22e81f620651888e6a068cbe1534fe101a3b18261e4281f5f75133808e3bc1a` |
| `results/p7-profiles/triton/attn_fwd_ws.sm_100a/b200.1x8x1024.json` | `f9823e08ad3eb53f1a97dea600fb4b107bf68c7aea00b5e81fb064fa538b8c85` |
| `results/p7-profiles/triton/attn_fwd_ws.sm_100a/b200.2x16x2048.json` | `909fea5bd3af9963adecc362d6825fcdef88d84bc11ccd9bb1d1846a1c0e1236` |
| `results/p7-profiles/triton/attn_fwd_ws.sm_100a/b200.3x5x384.json` | `4251e1886e5bb219dfe1094681ee2b6aaba973a0d7cfb9058a36e763390b4591` |
| `results/p7-profiles/triton/matmul_persistent.sm_100a/b200.1000x1992x1048.json` | `1554d3345b64de9c8aeba96147bf4d49f64273d1c575e145c4a5a0b8cf16a8db` |
| `results/p7-profiles/triton/matmul_persistent.sm_100a/b200.2048x2048x2048.json` | `06faf4a0f64327b77556b96021db77e78f4ed92aba401b972dcf67499c5219b0` |
| `results/p7-profiles/triton/matmul_persistent.sm_100a/b200.4096x4096x512.json` | `cfa2711148b170d22e696d8eef14a0e22ed5072d767ad3ac8b8cc4c2d703341d` |
| `results/p7-profiles/triton/matmul_persistent.sm_90a/h100.1000x1992x1048.json` | `5cbb9a29f2eedfbf503f07236e5eb68680a25b8b31d775a6a042f14bdccfc5f5` |
| `results/p7-profiles/triton/matmul_persistent.sm_90a/h100.2048x2048x2048.json` | `7ce64b230d50717cad37117cc0ef01f6c1d014af754869dbc93e1d1a0ea9ed62` |
| `results/p7-profiles/triton/matmul_persistent.sm_90a/h100.4096x4096x512.json` | `d1dda52994fc25eee9821fbdd357bba8cc7270e2fcfa26fb9af3122b3732657e` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_100a/b200.1000x1992x1048.json` | `f967cd4fb84e7d44d8bae3d3c4cbe92b05ab1ee7f7084426ddea5f29d96c89ec` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_100a/b200.2048x2048x2048.json` | `dede57c382b57d527aa2170e65dcd99b3ecb254d3a577ed1eb10434d12218238` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_100a/b200.4096x4096x512.json` | `b2a23a96a306ec2daa4a8c54bcbd0f41ff535375b6847a58b5c378cbc4974dff` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_90a/h100.1000x1992x1048.json` | `03c85658074b38da2414f5fd96a2ddc3b7810013977a6137a4c7951c971040b7` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_90a/h100.2048x2048x2048.json` | `172a0a8886e7072bac129cd883d3ee2c06c828757df9023ff72e82f0af547ebc` |
| `results/p7-profiles/triton/matmul_persistent_subtile.sm_90a/h100.4096x4096x512.json` | `e302e285a5d0f67a7c5ac36218e128bb318dcf7a87421c119ec518b8d7fd11aa` |
| `results/p7-profiles/triton/matmul_persistent_ws.sm_100a/b200.1000x1992x1048.json` | `560ec79ae2d6d8c5b16bbfa2b4e18a47c94f111513ab3e0deaafa5962cacf624` |
| `results/p7-profiles/triton/matmul_persistent_ws.sm_100a/b200.2048x2048x2048.json` | `69cd150d7f6ee60099c8548210fddd785c1c1264e51fe78c5d20b637bdb6cb5d` |
| `results/p7-profiles/triton/matmul_persistent_ws.sm_100a/b200.4096x4096x512.json` | `36d972323d78aeb664d5b69b102c29561774a32f20e97dd05f522803873ab02e` |

*104 files. The variant cubins are pinned by their sha256 in `results/p9-variants.json`.*

## Deviations (after the freeze)

Written 2026-12-06 after all nine main jobs were collected. P9 spent $4.44 in all (ledger $9.239 → $13.677), within the $7 cap.

1. **Estimates.** The main-G bundles reported an estimate of 242 s and a worst case of $0.75 per job, against §4's 239 s and $0.74; main-B reported 349.7 s and $1.85. Every job finished inside its timeout. No setting changed.
2. **main-T UUIDs (D5).** Replicates 1 and 3 both ran on `e4bc6968`, and replicate 2 ran on `8df8b7b9`. As §4 says, the resubmission `p9-main-t-h100-4` (seed 9154) was decided from the UUIDs alone, before any main-T timing was read. It also landed on `8df8b7b9`. The resubmission happens once, so **main-T has 2 distinct H100 UUIDs**: 4 jobs, 2 per UUID. The analysis counts each UUID once, and a UUID's jobs must agree. For Figure 2 (F), the Triton sm_90a kernels, `fa_fwd.sm_90a` and `issue2634_dense.sm_90a`, a D5 claim therefore rests on 2 of 2 UUIDs, not on ≥ 2 of 3. The summary states this beside each of those claims. main-G ran on 3 distinct UUIDs (`8fdea78e`, `e4bc6968`, `8df8b7b9`), and main-B on 2 (`02f12063`, `51646b77`).
3. **One B200 case hung.** In `p9-main-b200-2`, case `sm100_1sm_c1/8192x8192x64/s1`:
   - every variant passed its check before the rounds, and `stripped` was wrong as expected;
   - the 1 s round-robin warm-up ran 539 batches over all 11 variants;
   - then the watchdog killed the case at 151 s with no round flushed.

   The timer writes records only between rounds, at most every 5 s, so the records cannot tell which variant's launch never finished. The same case ran 200 rounds in 14 s on the other B200. As the frozen rules have it, that case is single-GPU, so it carries no D5 claims. The hang is reported as unexplained and is **not attributed to any placement**. Added after the results review:
   - The case's power trace (`smi.csv`) shows about 3 s near 840 W, then the idle level (about 236 W) until the kill. So the grid was not spinning: either a few CTAs were blocked or the host stalled.
   - The correct placements (`rr`, `rs`, `rd`) are among the candidates. "P6/P7 never hung" is weak evidence against a rare event.
   - Isolating the variant needs a further B200 job, which was not run.
4. **Analysis command.** The command was §4's, plus `--plots-dir results/p9-plots --plots`, which writes the plot CSVs and PNGs. This changes where the plots are written, nothing in any table. The input was the nine main raw dirs:
   - `4d15ff67-…-u1`, `cf2e18f3-…-u1`, `4a65ff5d-…-u2` (main-G);
   - `54471545-…-u2`, `89722684-…-u1`, `a4dea5ea-…-u1`, `6969965b-…-u2` (main-T);
   - `8caa9089-…-u2`, `f5522357-…-u2` (main-B).
