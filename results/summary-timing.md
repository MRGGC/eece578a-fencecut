# Timing study: what the timing runs show (2026-12-06)

Hand-written summary of the timing study, which asked whether fence placement changes kernel time on H100 and B200,
and whether a frozen cost model predicts the change.
- **Sources.** The numbers come from the generated report `results/timing.md` (and `.json`). The plots are in
  `results/timing-plots/`.
- **Rules.** The rules were frozen before any main job, in the timing pre-registration `results/p9-prereg.md`
  (sha256 at the freeze `7d5888de…`). Its post-freeze Deviations 1–4 record what happened after collection.
- **Review.** A review recomputed the key verdicts from the raw records and found no departure from the frozen
  rules. Its must-fixes (wording, confounds, anomalies) are applied here.
- **Post-hoc.** Statements marked *post-hoc* were not pre-registered.

GPU spend for the timing study: 3 pilots, 1 profiling job and 9 main jobs, $4.44 (cap $7).

| Hardware | Jobs | Physical GPUs (UUIDs) |
|---|---|---|
| H100 80GB HBM3 (SXM) | main-G: our 3 CUTLASS GEMMs | 3 (`8fdea78e`, `e4bc6968`, `8df8b7b9`) |
| H100 80GB HBM3 (SXM) | main-T: Figure 2, Triton sm_90a, TileLang FA, #2634 dense | **2** (`e4bc6968`, `8df8b7b9`; the one allowed resubmission landed on a repeat) |
| B200 | main-B: sm100 GEMMs, Triton and TileLang sm_100a | 2 (`02f12063`, `51646b77`) |

## Slide line

On CUTLASS's cooperative GEMM at 4096×4096×64, three H100s agree on the effect of fence placement:
- removing every proxy fence (incorrect) saves 6.7–7.6 %;
- fencecut's profiled relaxed placement saves 6.0–6.8 %, and its profile included this shape;
- the static relaxed placement saves 2.8–3.4 %.

The effect does not carry to other shapes:
- at 8192×4096×64 the same placements, and the fence-free kernel, are 0.3–1.9 % *slower*;
- at 8192×8192×64 nothing resolves;
- at realistic shapes differences are ≤ 1 %, measured under a power cap.

No pre-registered cost model predicts the times.

## How it was measured

All variants of a kernel ran in one process, in seeded random order, one round after another (H§8.5):
- every variant got a batch of L launches (about 2 ms) between CUDA events in each round;
- each ratio is a variant's batch time ÷ the baseline's batch time *in the same round*;
- we report the median over 200 rounds with a 99 % interval.

**Noise margin δ.** Each job sets its own δ from two controls:
- shipped loaded twice (A/A);
- shipped with 1, 2 or 4 extra fences in a cold block, so code layout changes but not the work.

The floor is 0.3 %. On 11 kernels (Triton attention, TileLang, Figure 2) no never-run block existed. There the
cold fences run a few times, so δ itself contains fence executions, and nulls on those kernels say so.

**When a difference counts (D5).** It needs the same resolved sign on ≥ 2 of 3 H100s with none opposite, or on
both B200s (both of the 2 H100s for main-T).

**Which variants are scored.** Only variants whose SASS equals the baseline's except for fences, local reorders
or register renames enter claims and geomeans. Variants where ptxas changed other code are timed and listed
separately.

**Clocks and checks.** Clocks were not locked. Every variant's output was checked before and after the rounds.

## 1. Does placement change time?

**Yes at one small-K shape. coop_c1 at 4096×4096×64** (7.75 tiles per CTA; 1980 MHz, no throttling), against
shipped on three H100s:

| placement | fence executions per tile (profiled) | time vs shipped | SASS vs shipped |
|---|---|---|---|
| `rd` defensive | 45 | **+1.0 to +1.5 %** | local |
| shipped | 32 | — | — |
| `oa` at-use | 18 | **−4.4 to −4.9 %** | local |
| `or` relaxed (static) | 11 | **−2.8 to −3.4 %** | clean |
| `por` relaxed (profiled, union-trained, this shape included) | 11.0 | **−6.0 to −6.8 %** | rename |
| `stripped`: no fence (wrong output) | 0 | −6.7 to −7.6 % | clean |

- **Stability.** This case is stable within the job: each quarter of the rounds gives the same ratios within
  0.3 points.
- **Position matters, not just count.** `or` and `por` run the same number of fences per tile (11 vs 10.97), yet
  `por` is 3.3 points faster.
  - Both put one issuing-thread fence per subtile.
  - They differ in where the single 8-warp fence sits: on every tile in the epilogue for `or` (block 107), on a
    rarely taken edge earlier in the loop for `por`.
  - *Post-hoc:* this fits CPSC 521's "fence cost follows slack".
- **8192×4096×64 (15.5 tiles per CTA): fewer fences is slower.**
  - `or` +0.3 to +0.7 % (marginal);
  - `oa` +1.2 to +1.8 %;
  - `por` +1.4 to +1.9 %;
  - `stripped` +1.5 to +1.9 %.

  The defensive `rd` shows no difference. This is replicated, and the cause is unknown (§4).
- **8192×8192×64:** nothing resolves.
- **At 2048³ and 1024×2048×1024 (one wave), every difference is ≤ 1.1 %, and it is not attributable to fence
  removal.** At 2048³ `or` is −0.3 to −0.6 % (marginal) and `por` −0.35 to −0.7 %. But `oa` is −0.4 to −1.1 %
  while running *10× shipped's fences* (328 vs 32 per tile). All 2048³ cases also ran under the software power cap
  (§3).
- **"Speedup (D5)" does not mean "fewer fences".** 4 of the report's 10 D5 speedup rows are placements with *more*
  fences than shipped:
  - coop_c1 `oa` at 2048³;
  - `rd` on coop_c2 at 8192×4096×64 and 8192×8192×64;
  - `rd` on pingpong_c1 at 8192×4096×64.
- **pingpong_c1.**
  - The defensive placement costs +4.0 to +4.8 % at 4096×4096×64.
  - `or` and `oa` resolve with opposite signs on different GPUs, so there is no claim. *Post-hoc:* the ratios
    shift partway through those jobs (§4, item 2).
- **coop_c2** (2-CTA cluster; its optimize placements equal shipped):
  - `rd` is +0.9 to +1.2 % at 4096×4096×64 but −0.8 to −1.1 % at 8192×4096×64;
  - `stripped` is −7.3 to −8.1 % at 4096×4096×64 but +2.4 to +3.1 % at 8192×4096×64.

  The same sign flip appears again.

## 2. Which cost model predicts the time?

Three models were frozen before the runs:
- **count:** fence warp-executions per tile, from the profiled-weights study;
- **rounds:** fences one consumer warp waits on per tile;
- **static:** the placer's units.

**Experiment R is uninformative by rule** for both coop_c1 and pingpong_c1. The rule calibrates the cost of a fence
from the zero-fence anchor, so it needs that anchor D5-faster at ≥ 2 of the 3 K = 64 shapes. It was faster at one
only (coop_c1 4096×4096×64; pingpong_c1 8192×4096×64).

**Descriptive reading at coop_c1 4096×4096×64.** Neither linear model is consistent with any of the four
placements on any of the three GPUs:
- **count** gets every direction right but not the sizes. Predicted against measured:
  - `or`: −4.6 % predicted, −3.0 % measured;
  - `oa`: −3.1 %, −4.9 %;
  - `por`: −4.6 %, −6.3 %;
  - `rd`: +2.9 %, +1.0 to +1.5 %.
- **rounds** predicts 0 for `or`, which measured −3 %. It also gets `oa` and `por` backwards, at +8.8 % and +1.5 %.
- **static** ranks `or` < `por` < shipped < `oa` < `rd`. The measured order is `por` < `oa` < `or` < shipped < `rd`.

**Dose series.** Padding fences were added on purpose, with nothing pending, so the series measures the floor cost
of a *redundant* fence. The question is whether 8 warps fencing in parallel cost like 8 fence executions or like
1 round.
- **At 4096×4096×64:** ρ_dose is 0.76–0.82 on all three H100s, inside the "per warp-execution" band [0.57, 2.3].
  Count predicts 1.14 and rounds 0.14, so parallel redundant fences in different warps mostly do not hide each
  other.
  - Per warp-execution, the arms cost 3.9 cycles (8 warps, before the barrier), 7.1 (issuing thread, after the
    barrier) and 5.2 (one warp, before the barrier).
  - These floor slopes predict none of the real placements (0 of 3 jobs for every row): a real fence has stores
    pending.
- **At 8192×4096×64:** ρ_dose is undefined, because the response is U-shaped (§4, item 1). The slopes fitted
  there are lines through a U and mean nothing.
- **Frozen verdict: "neither"**, because the band must hold at both shapes.

**Experiment F** (Figure 2, the constructed rare-path kernel; 2 H100 UUIDs, 4 jobs). Time against the fence-free
kernel:

| shape | `por` profiled relaxed (union-trained) | `rr` static relaxed | `ra` at-use | `rs` static strict | `guide` (fence at every write) |
|---|---|---|---|---|---|
| 0 rare iterations of 64 | +0.0 % (unresolved) | +1.5 % | +1.45 % | +1.9 % | +1.9 % |
| 4 of 64 | +0.1 % (unresolved) | +1.5 % | +1.5 % | +1.85 % | +1.85 % |
| 64 of 64 | +1.2 % | +1.35–1.43 % | +1.3 % | +1.7 % | +1.65–1.7 % |

- **The placement result.** When the rare path runs at most 4 of 64 iterations, the profiled placement is 1.4–1.5 %
  faster than static relaxed, on both GPUs in all 4 jobs. It removes the whole cost the static placements pay.
  When the path always runs, `por` vs `rr` is −0.1 to −0.2 %, inside δ. There `por` runs 2× the fences of `rr`
  (the profiled-weights study's out-of-sample trap) and is still not slower.
- **The model verdict (frozen): "no main model holds."** Count is consistent for 1 of 4 placements, rounds for
  2 of 4.
  - Cost is step-like rather than linear in count. `rr` (2 per iteration) and `ra` (3) both cost about +1.5 %.
  - `rs` and `guide` (4.06 per iteration) cost +1.9 %.

  The verdict is on the linear models, not on the profiled placement.

## 3. Time table and geomeans (K)

**Headline geomeans,** at one pre-registered shape per kernel (2048³ for GEMMs and matmuls, 2×16×2048 for
attention), over the kernels where the placement differs from shipped.

**Power cap.** Every H100 geomean case ran under the software power cap: most in-window samples flagged, at
1755–1935 MHz. Every K = 64 case ran uncapped at 1980 MHz. So "small K vs realistic shapes" is confounded with
"uncapped vs capped".

| GPU | placement | what is averaged | geomean ratio (min–max) |
|---|---|---|---|
| H100 | optimize relaxed (`or`) | 4 changed, 2 identical | −0.19 % (−0.51 to +0.02 %) |
| H100 | repair relaxed (`rr`) | 2 changed, 5 identical | +0.03 % (+0.03 to +0.04 %) |
| B200 | optimize relaxed | **one kernel** (sm100_1sm_c1, the same cubin as its relaxed repair), 1 identical | +0.00 % |
| B200 | repair relaxed | 6 changed (primary); 10 incl. codegen-changed | **+0.23 %** (0.00 to +0.35 %); **+2.2 %** incl. codegen-changed |

What each row is made of:
- **H100 optimize relaxed −0.19 %.** It averages two GEMMs where `or` removes 21 executions per tile (coop_c1
  −0.51 %, pingpong_c1 −0.24 %) with two Triton attention kernels where `or` *adds* 4 per CTA (≈ 0; 2 UUIDs; δ
  contains fences). Only coop_c1 is a D5 claim, and it is marginal.
- **H100 repair relaxed.** The repair changes 2 of 7 kernels: the two attention kernels, +8 fences per CTA,
  2 UUIDs, δ contains fences. Both are unresolved. The other five are byte-identical to shipped. So the measured
  price of the relaxed repair is unresolved on the 2 kernels it changes, not shown to be free.
- **B200 repair relaxed.** 5 of the 6 have intervals excluding 0 on both GPUs (+0.15 to +0.35 %), just under δ.
  The primary set drops the repairs that put fences in loops, because those changed codegen. Including them gives
  +2.2 %, driven by Triton `attn_fwd_ws` (+21 %; fences per CTA 7 → 241).

Other placements:
- **Profiled relaxed** (secondary): −0.40 % on H100 (2 kernels).
- **The price of Strict where it adds fences:**
  - #2634 dense on H100: the strict repair is +11.8 to +14.8 %. Fences per CTA go from 16 to 144; SASS is rename
    only; it rests on 2 UUIDs; the kernel has 4 CTAs and runs a few µs. The relaxed repair is identical to shipped.
  - Triton `attn_fwd_ws.sm_100a` on B200: the strict repair is +10.2 to +10.7 % (local, both B200s), and +6.7 %
    at 3×5×384.
  - TileLang `fa_fwd.sm_100a`: +2.9 % (host-influenced).
- **Fences in main loops (B200), codegen-changed rows.** Some placements put fences in the main loop, for example
  before each `UTCHMMA` for sm100_1sm_c1 `oa`. There ptxas also emits a guard around every fence. For that
  variant this adds 56 instructions (8 sites × ELECT/UIADD3/BRA/BSSY/BSYNC + the two fence instructions), plus 12
  NOPs, with registers unchanged.
  - These variants cost +31 % (2048³) and +19 % (1024×2048×1024) at loop-bound shapes.
  - On the same cubin, the effect is ≈ 0 at 2000×3992×1048 and 4096×4096×64.
  - Triton `ra` shows the same pattern: +27 %, +15–18 %, +0.4–0.7 %.

  Fence and guard arrive together and cannot be separated here. So these rows are reported, not attributed to
  the fence alone.
- **B200 GEMMs.**
  - fencecut's relaxed and strict placements resolve no difference from shipped at any shape: medians within
    ±0.35 %, and within ±0.05 % on sm100_1sm_c1.
  - The defensive `rd` on sm100_2sm_c2 is +1.5 to +1.8 % at K = 64.
  - `stripped` is 2.5–4.4 % faster at K = 64, so the fences do cost time on B200. fencecut's correct placements do
    not remove that cost on these kernels.

## 4. Anomalies and open items

1. **Sign flip at 8192×4096×64.** It appears on coop_c1 and coop_c2 (`stripped`), and in pingpong_c1 `rd`. The
   dose series there is U-shaped on all three GPUs, so a little extra delay helps and a lot hurts:

   | coop_c1 8192×4096×64 | time vs shipped |
   |---|---|
   | `stripped` | +1.5 to +1.9 % |
   | `da1` (+8 executions) | −0.2 to −0.7 % |
   | `da2` (+16) | −1.1 to −1.5 % |
   | `dc8` (+8, one warp) | −0.4 to −1.2 % |
   | `db8` (+8, issuing thread) | −0.6 to −1.5 % |
   | `da4` (+32) | +2.8 to +4.8 % |
   | `db32` (+32) | +14 to +16 % |

   - *Post-hoc hypothesis, untested:* the epilogue fences pace the warps' output stores. The fp16 output is 33.6 MB
     at 4096², 67 MB at 8192×4096 and 134 MB at 8192², so only the headline shape could keep its output resident
     in a ~50 MB L2. The L2 size is from memory and unchecked.
   - Test: sweep N so the output spans 40–60 MB, or alternate two output buffers at 4096². About $0.5.
2. ***Post-hoc:* ratios shift partway through some cases.**
   - In pingpong_c1 4096×4096×64:
     - on `e4bc6968`, `stripped` goes from −1.6 % to +0.2 % and `or` from −2.4 % to −0.8 % at round ≈ 100;
     - on `8fdea78e`, shipped slows by 3.7 % at round ≈ 50 and `stripped` goes from −0.2 % to +1.05 %.

     A/A and cold padding stay flat, and the sampled clock stays at 1980 MHz unthrottled. So δ cannot see this
     state change.
   - A smaller shift follows a capped clock step at coop_c1 2048³.
   - The headline case (coop_c1 4096×4096×64) does not shift. Sub-1 % claims are within the size of these shifts.
3. **One B200 case hung** (Deviation 3): `sm100_1sm_c1` at 8192×8192×64 on `51646b77`.
   - All checks and a warm-up over every variant ran. Power then stayed near 840 W for about 3 s, about 75 rounds
     that were never flushed. It then fell to the idle level (≈ 236 W) until the watchdog at 151 s.
   - The grid was not spinning: either a few CTAs were blocked or the host stalled.
   - The records cannot name the variant, and **the correct placements (`rr`, `rs`, `rd`) are among the
     candidates**.
   - The production-kernel and profiled-weights runs of this kernel never hung, but that is weak evidence against a roughly 1-in-10⁴–10⁵ event. A
     rare deadlock in a fencecut output would be a correctness finding.
   - Test: each variant alone, with a per-batch breadcrumb and a per-variant watchdog. Under $1.
4. **main-T rests on 2 H100 UUIDs**, not 3 (Deviation 2). That covers Figure 2, Triton sm_90a, TileLang FA and
   #2634.
5. **Unlocked clocks.** The software power cap was active in 12–21 % of H100 samples per job, concentrated on the
   2048³-class cases (§3), and in 1 % on B200.

## 5. What we can and cannot say

**Can say** (these kernels, shapes and GPUs):
1. **coop_c1 at 4096×4096×64** (three H100s, uncapped):
   - removing every fence saves 6.7–7.6 %;
   - fencecut's profiled relaxed placement saves 6.0–6.8 %, and its profile included this shape;
   - its static relaxed placement saves 2.8–3.4 %.
2. **This does not carry to the other shapes.**
   - At 8192×4096×64 the same placements, and the fence-free kernel, are 0.3–1.9 % slower (3 GPUs).
   - At 8192×8192×64 nothing resolves.
   - At 2048³ differences are ≤ 1 %, under a power cap, and a variant with 10× the fences is also faster there.
3. **No frozen cost model predicts the times.**
   - R is uninformative by rule; at its one informative shape, count and rounds are inconsistent for all four
     placements on all three GPUs.
   - Dose is "neither" and F fails.
   - Two placements with 11 fence executions per tile differ by 3.3 points.
4. **Figure 2** (constructed; 2 UUIDs): the profiled placement removes the +1.4–1.9 % that static placements pay
   when the rare path runs at most 4 of 64 iterations. When the path always runs, no difference resolves.
5. **B200 and Strict.**
   - On B200 (2 UUIDs), relaxed repairs cost ≤ +0.35 % on six kernels.
   - Placements that put fences in main loops cost +7 to +31 % at loop-bound shapes, fence and guard together.
   - #2634's strict repair costs +12 to +15 % on H100 (2 UUIDs; a 4-CTA kernel of a few µs).
6. **The hang.** One B200 case hung and is unexplained, and correct placements are among the candidates.

**Cannot say:**
- that fewer fences means faster in general, or why the sign flips;
- any 2048³ or geomean result at uncapped or locked clocks;
- that sub-1 % effects are fence effects;
- that any model holds, or that the static objective ranks placements by time;
- whether the fence or its guard code causes the B200 loop slowdowns;
- how a profile trained on other shapes would do (`por` was union-trained and saw the timed shapes);
- that no fencecut output can hang;
- anything about other GPUs, SM counts, end-to-end models, Figure 2 on B200, the CUTLASS examples (not timed), or
  unqualified-fence rewrites (none in production code).

## 6. Possible follow-ups (not run)

1. **Hang isolation on B200** (§4, item 3): each variant of sm100_1sm_c1 8192×8192×64 alone, with a per-batch
   breadcrumb and a per-variant watchdog. Under $1.
2. **The 8192×4096×64 flip** (§4, item 1): an output-size sweep across 40–60 MB, or a two-buffer run at 4096². About
   $0.5.
3. **Offline:**
   - a per-batch breadcrumb in the timer;
   - a stationarity flag and "opposite signs" wording in a labelled post-hoc addendum to the analysis (the frozen
     script stays unchanged);
   - a Plot C twin for 8192×4096×64.
