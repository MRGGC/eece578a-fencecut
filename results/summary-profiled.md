# Profiled weights for the min cut: summary

*The profiled-weights study asked whether measured execution counts, used as the min cut's edge weights in place of the static weight, move the fences, and by how much. 2026-12-05, revised after two reviews. Rules: the profiled-weights pre-registration, `results/p7-prereg.md` (frozen before any GPU job of this study; only its Deviations section changed later). Tables: `results/profiled-dynamic.md`. Hardware validation: `results/profiled-hw.md`. GPU cost ≈ $0.90 of the $4 cap: round 1 $0.29, causal follow-up $0.05, round 2 $0.44, large-tile follow-up $0.11. Follow-up: `results/profiled-hw-followup.md`. Counter checks: `results/profiled-counters.md`.*

## Headline

- **What the study did.** It replaced the static weight with measured counts: 71 profiles of 22 kernels on H100 and B200. The counts are deterministic except timing-dependent counters on CUTLASS's barrier waits (and one loop exit), and no placed fence sits on any key of those kinds.
- **Rare-path kernel.** On the constructed rare-path kernel (Figure 2), the profiled cut costs exactly what was pre-registered: 4 + 4k fence executions per CTA for k ≤ 30, against 128 for the static cut (6.4× fewer at k = 4 of 64). The pre-registered trap also appears: trained on few rare iterations and run on many, it costs 260 against 128.
- **Production code: the profile changed 4 of 20 cuts.**
  - **One real static mis-ranking.** In Triton's flattened persistent loop the static weight cannot tell the K step from the epilogue. So static `optimize` would run 5–20× more fences than Triton's own placement. With the profile, fencecut leaves that kernel alone. The static evaluation's "win" on it is withdrawn.
  - **One modest gain at every shape:** about 1.2× on Triton attn_fwd_ws (repair), not proven optimal.
  - **Two gains that hold only while a CTA runs few tiles:** coop_c1 and Triton matmul_ws. That is the case on our shapes. Beyond 8 and 6.4 tiles per CTA the static cut is cheaper. This was found in round 1, then predicted exactly before a follow-up run (Deviation 5, written after round 2; not in the frozen pre-registration) and measured at 2,048–4,096 tiles: 11 against 11.48–11.74 per tile, and 18.6 against 21.3. At one tile per CTA the static cut is 2.1–2.75× dearer.
- **So:**
  - Static weights picked the same cut on 13 of 17 kernels. They missed on two patterns:
    - a flattened loop: 5–20× at every shape;
    - per-CTA against per-tile sites in persistent kernels: 2.1–2.75× at one tile per CTA, reversing by at most 9 % and 31 % above 8 and 6.4 tiles per CTA.
  - One frozen prediction failed: "profiled = static on coop_c1".
  - A profiled cut is only as good as its training shapes.
  - The counts confirm the static evaluation's CUTLASS result: 32 → 11 fence executions per tile on both Hopper c1 kernels. fencecut's 11 was measured at the fences for coop_c1; CUTLASS's 32 is scored from the profiling copy.
- Counts only; no timing.

**Slide line:** "Rare path: exact, 6.4×. Production: 1 real static miss (Triton flattened loop, 5–20×, `optimize` only), 1 small gain, 2 gains that reverse above 6–8 tiles per CTA (found in round 1; reversal predicted, then measured)."

## What was done

- **Profiling copy.** Each kernel was built with one counter per point where a fence could go: per basic block, per guarded (`@p`) run, and per critical CFG edge (in its trampoline). At each counter, the lowest active lane of every warp adds 1. So a counter reads how many times a warp would run a fence placed there (warp-executions).
- **Round 1** ran these copies on an H100 and a B200: 22 kernels, 71 profiles. That covers:
  - Figure 2 at 8 workloads;
  - our 5 CUTLASS GEMMs at 4 shapes;
  - 5 TileLang kernels at their compiled shape;
  - 10 Triton kernels at 3 shapes.

  The Triton launcher was built for this. Triton's own originals pass our reference check on both GPUs. `attn_fwd_causal` passes only after a fix to our harness's reference cache (prereg Deviation 1, $0.05).
- **Re-cut.** fencecut re-cut every kernel with the counts as exact integer edge weights. The key is lexicographic: count, then static weight, then fence count, then edit kind. Cuts are trained on the union of shapes (each shape weighted equally per output tile), on each single shape, and leave-one-shape-out.
- **Scoring.** Every placement was scored from the same counts: shipped, at-use, at-use+hoist, static relaxed and strict, and profiled relaxed and strict. A fence's cost is the count at its site, summed over every fence of the output (added, kept and pinned).
- **Units.** Per output tile for the GEMMs and Triton matmuls, per CTA for attention and TileLang, and per CTA-iteration for Figure 2. Compare ratios within one kernel and shape, not across suites.

## Results

**The counters are trustworthy.**
- **Output checks:** every instrumented run passed its kernel's own check:
  - Figure 2: word-exact;
  - GEMMs: the same `d_hash` as the uninstrumented build;
  - TileLang and Triton: bitwise equal to the original.
- **Determinism:** in round 1, counts are identical across back-to-back launches (3 per GEMM profile), except some slots in 17 GEMM profiles: 1–9 counters each, whose count depends on timing.
  - **Where:** most are on CUTLASS's two-step barrier wait (a `try_wait` probe, then the blocking retry). At K = 64 on the three Hopper GEMMs, one is the producer's tile-loop exit edge. The producer warp's elected lane and its other lanes run the tile loop as two groups, and the exit counter counts them once or twice depending on whether the hardware has merged them. This is inferred from the counts; the SASS was not inspected.
  - **The list is a lower bound.** coop_c1 slots 112–114 (the epilogue barrier wait) were identical in every round-1 launch, and vary in both follow-up profiles. 18 nonzero probe/retry counters are unlisted in round 1, including 3 on sm100_1sm_c1 that no model fits.
  - **Gate, by class:** no output fence of any GEMM placement sits on any barrier-wait probe/retry key or tile-loop exit edge, listed or not (837 fences; `results/profiled-counters.md`). A second gate checks the listed slots for every placement (533 rows).
- **Closed forms:** Figure 2's closed forms hold; its joins ran 4N, the pre-registered assumption.
  - **GEMMs:** the pre-registered GEMM rule (counts per tile, K-loop counts per k-tile) was not checked before use. Checked afterwards, it fails as written on all five (Deviation 8), for structural reasons the rule left out:
    - per-CTA terms of persistent kernels;
    - guards taken only at the K = 64 shape (on coop_c1, two different ones: K tiles < stages, and a single K tile);
    - a raster-order branch;
    - peeled K loops.

    Models with those terms, chosen after the fact from a small dictionary, fit every non-varying key exactly, except the 3 retry keys above. Out of sample, coop_c1's models predict 145 of 145 keys at 8192×4096×64 and 139 of 145 at 8192×8192×256. The misses there are 3 barrier-wait keys that vary, and the single-K-tile guard that round 1 could not tell apart from K < stages. The other four GEMMs' models have no out-of-sample test.
  - **TileLang and Triton:** every block dominating a first async sink that ran has a nonzero count in every profile. In the 5 Triton matmuls, one first sink (a TMA store on the K = 0 path) never ran; it is listed, not failed (Deviation 9).
- **Three H100s:** round 1, round 2 and the follow-up each ran on a different H100 unit. Fence counts predicted from round 1's unit matched the later units exactly; the probe/retry counters did not all repeat.

**Figure 2 (the constructed rare-path kernel).** The cuts placed from the measured profiles cost exactly what was pre-registered, on both GPUs. Fence warp-executions per CTA, N = 64:

| k rare of 64 | profiled relaxed | static relaxed | profiled strict | static strict | at-use |
|---|---|---|---|---|---|
| 0 | 4 | 128 | 4 | 260 | 192 |
| 4 | 20 | 128 | 20 | 260 | 192 |
| 16 | 68 | 128 | 68 | 260 | 192 |
| 24 | 100 | 128 | 100 | 260 | 192 |
| 32 | 128 (the static cut: the rare-branch cut would cost 132) | 128 | 132 | 260 | 192 |
| 48 | 128 | 128 | 196 | 260 | 192 |
| 64 | 128 | 128 | 260 | 260 | 192 |

- **The trap:** trained on k = 4 and run at k = 64, relaxed costs 260 per CTA against 128 for the static cut.
- **Union training:** trained on all 8 workloads, relaxed picks the rare-branch cut (260 at k = 64). That choice rests on k = 0 being in the union: leave k = 0 out and the static cut is chosen.
- **Trained on {4, 64},** the cut is the static one on both archs, as pre-registered. This was checked offline (`fencecut repair --profile` on the two profiles; log only, no results file): the output is identical to the static output.

**Production kernels: the profile changed the relaxed cut on 4 of 20 kernel files.** 3 of the 20 have nothing of ours to place under relaxed: coop_c2, sm100_2sm_c2 and TileLang issue2634_dense. So the profile changed 4 of the 17 with a choice. Strict changed on 1 (matmul_ws).

Costs are union-trained, scored from the measured profiles. C = CTAs, T = output tiles. The closed forms fit every profiled shape exactly (`results/profiled-dynamic.md` §6). matmul_ws has only two distinct C/T values in round 1, so its form was first tested by the follow-up shape:

| kernel (operation) | static cut | profiled cut | shipped | what moved |
|---|---|---|---|---|
| Triton matmul_persistent_subtile sm_90a (optimize) | 10·⌈K/64⌉ + 4 per tile: 84–324 | 16 (the input, unchanged) | 16 | Triton's flattened loop puts the epilogue under a "last K step" branch (PTX 843), so the K-step block and the epilogue block both weigh 80 in static units. Static optimize outputs the at-use placement. It passes the static evaluation's "optimize ≤ shipped" in static units (184 ≤ 320) because half of shipped's static cost (160 of 320) is two Triton fences in a loop that never runs (K = 0). The profiled optimize changes nothing |
| our CUTLASS coop_c1 (optimize) | 11 per tile | 12 − 8·C/T: 4 / 7.9 / 9.9 / 11.0 | 32 | the consumers' all-warp fence moves from the last epilogue block to the consumer tile-loop back-edge (PTX 3759), which runs 8·(T − C) times, plus a 1-warp fence. Cheaper below 8 tiles per CTA, dearer above it: measured 11.48 and 11.74 against 11 at 2,048 and 4,096 tiles. The moved fence is the one the static evaluation called a one-location artefact (its per-buffer optimum is 40 static units, against 110) |
| Triton matmul_persistent_ws sm_100a (repair) | 16 + 36·C/T: 52 / 52 / 26.4 | 21 + 4·C/T: 25 / 25 / 22.2 | 16 | the static cut adds 7 per-CTA fences (1–12 warps each, 36 warp-executions per CTA). The profiled cut uses guarded issuer sites in the tile loop: 5 per tile + 4 per CTA, with 2 of its 8 fences in the K = 0 loop. Cheaper below 6.4 tiles per CTA, dearer above it: measured 21.29 against 18.60 at 2,048 tiles (31 % in the limit). Strict: 16 + 40·C/T → 16 + 37·C/T (56 → 53), not dearer at any profiled shape (a 2-point fit, not scored at the follow-up shape), one of its fences on a block that never ran |
| Triton attn_fwd_ws sm_100a (repair) | 17 + 7·N_CTX/64 per CTA: 129 / 241 / 59 | 11 + 6·N_CTX/64: 107 / 203 / 47 | 7 | about 1.2× at every shape, cheaper for every N_CTX by the fit. Not proven optimal: the union cut is 32 % above the flow bound (8–39 % over all trainings) |

- **Our shapes favour the profiled cut on coop_c1 and matmul_ws.** They run at most 7.8 (GEMM) and 3.5 (Triton) tiles per CTA, and 2 of the 3 Triton shapes and 1 of the 4 GEMM shapes run one tile per CTA. Equal weight per tile per shape gives each such shape as much say as a large one. Add the 2,048-tile shape to coop_c1's union and the profiled cut's per-tile sum over the 5 shapes is still 44.3 against 55 for the static cut, though it loses on that shape: the union rule favours small shapes.
- **Unchanged (profiled = static):**
  - CUTLASS: pingpong_c1, sm100_1sm_c1 (and coop_c2, sm100_2sm_c2: nothing to place);
  - TileLang: all 5;
  - Triton: attn_fwd and attn_fwd_causal (both archs), matmul_persistent (both), subtile sm_100a.
- **Leave-one-out equals union on every production kernel.** The one single-shape flip is the pre-registered sm100 one: sm100_1sm_c1 trained on K = 64 alone costs 25 there (against 27), but 55 / 57 / 87 at large K. Union training removes it.
- **Cold fences** (fences on edges that never ran in training) appear in the union-trained cuts of 4 kernel files. They are free on these shapes, and they cost nothing in the score:
  - matmul_ws: relaxed 2 (the K = 0 loop), strict 1 (a block that never ran);
  - Triton subtile and matmul sm_90a: Triton's own K = 0-loop fences, kept by optimize (2 and 1);
  - Figure 2 sm_90a: 1 in relaxed and in strict.
- **Static weight vs count, Spearman ρ per kernel and shape:** TileLang 0.80–0.999; Triton 0.25–0.78; CUTLASS 0.09–0.68; Figure 2 −0.05–0.73. The static guess ranks edges poorly on CUTLASS, yet it picks the same cut on 2 of the 3 CUTLASS files with a choice: the cut depends on a few edges, not on the whole ranking.

**Compared with the compilers' own placements (per tile for GEMMs and matmuls, per CTA for attention and TileLang; scored from the measured profiles).**
- **At-use (the compilers' rule) varies with K.** It is far dearer than shipped on the Hopper c1 GEMMs at large K (coop_c1: 168–328 against 32). At K = 64 it is cheaper than shipped (18 and 14 against 32). On the c2 kernels it equals shipped.
- **fencecut's relaxed optimize beats shipped on both Hopper c1 GEMMs: 32 → 11 per tile at all four shapes.** The static evaluation's CUTLASS result, now in counts. fencecut's side was measured at the fences for coop_c1; shipped is scored.
- **Where repair adds fences that the shipped code lacks under Relaxed, the repaired output costs more per tile.** That is the price of ordering those hand-offs:
  - Triton attn_fwd_ws: 7 → 47–203 (static cut 59–241);
  - Triton matmul_ws: 16 → 22–25 (static cut 26–52);
  - Triton sm_100a matmuls: 8 → 10.6–17 (matmul_persistent), 16 → 18.6–25 (subtile);
  - Triton attention: 8 → 13–16;
  - TileLang sm_100a FA: 1 → 9–65.

## Round 2 (hardware validation of the new outputs)

All pass (`results/profiled-hw.md`). The H100 here is a different unit from round 1's; the B200 is the same one (provisional, one GPU).

- **Bit-exact:** every output whose PTX is new in this study gave the same output as the original.
  - **Figure 2:** 4 (sm_90a) and 5 (sm_100a) distinct outputs, word-exact at all 8 workloads, including the rare-branch cuts.
  - **coop_c1, profiled cut:** 12 runs (4 shapes × 3 seeds), exact reference and the same `d_hash` as the original.
  - **sm100_1sm_c1, the K = 64-only flip:** 12 runs, the same checks.
  - **Triton:** all 23 distinct outputs of the 10 kernels, plus 9 static *optimize* outputs outside the pre-registered set (recorded before submission, reported apart). Each ran 27 launches (3 shapes × 3 seeds × 3 rounds), bitwise equal to Triton's own build, with no error and no hang. These are the first hardware runs of fencecut's Triton outputs, including the `@p` (predicated) fences of static optimize on subtile sm_90a.
  - **What this shows:** no harm. It does not show that the fences are needed. Figure 2 with no fence also passes, and Triton and TileLang have no failing unfenced arm. Only the GEMMs have one (the production-kernel study: a CTA running more than one tile reads stale shared memory without fences).
- **Measured = predicted:** a counter was put right before each proxy fence of 7 placed outputs:
  - Figure 2 rare-branch and static, both archs;
  - coop_c1 profiled and static.

  At every round-1 shape, the total and the multiset of per-fence counts equal the round-1 prediction. So the dynamic costs of these 7 outputs are exact for these runs, and the profiling copy and the placed outputs take the same paths there. The follow-up extended this to 4 Triton outputs (3 pre-registered), below. Every other row is scored from the profiling copy.

## Follow-up: large-tile shapes and Triton at-fences (Deviation 5)

The predictions were written before anything was built (prereg Deviation 5). The run was one job per GPU, $0.11 in all (`results/profiled-hw-followup.md`). The H100 was a third unit; the B200 the same one.

**The reversal, measured.** Per output tile, out of sample, union-trained profiled cut against the static cut:

| kernel, shape | tiles per CTA | static | profiled | predicted |
|---|---|---|---|---|
| coop_c1 8192×4096×64 | 15.5 | 11 | 11.484 | 11 / 11.484 |
| coop_c1 8192×8192×256 | 31.0 | 11 | 11.742 | 11 / 11.742 |
| matmul_ws 8192×8192×512 | 13.8 | 18.602 | 21.289 | 18.602 / 21.289 |

- **Two independent checks agree with the prediction to the count:**
  - the profiling copy run at each new shape;
  - at-fences builds of both outputs, checked per fence as a multiset.
- **Output checks:** every build kept the original output (GEMM: exact reference and the same `d_hash`; Triton: bitwise equal).
- **Varying counters:** the new GEMM profiles have 3 (slots 112–114, the epilogue barrier wait). Round 1 listed them at no shape. No fence of either output sits on them.

**Triton and `@p` fences, measured at the fences.** At the 3 round-1 shapes, the per-fence counts of these outputs equal the round-1 prediction (multiset and total):
- subtile sm_90a static optimize (11 fences, 10 of them `@p`): 11,136 / 41,472 / 43,008;
- matmul_ws profiled (12 fences) and static (11 fences, not pre-registered);
- attn_fwd_ws profiled (13 fences).

So fencecut's side of the 5–20× loss on subtile (84–324 per tile) is now measured at the fences; Triton's 16 is scored from the profiling copy. In all, 11 placed outputs have been measured at their fences, at 66 shape × output points, with no difference.

## Pre-registered predictions vs outcome

| prediction | outcome |
|---|---|
| Figure 2 table (k = 0, 4, 16, 64) | exact, both archs |
| relaxed wins for k ≤ 30, tie at 31 | win at 24, static at 32 (31 not run) |
| strict wins for every k < 64 | yes (k = 48: 196 against 260; 63 iterations: 132 against 256) |
| trained on k = 0 or 4, run at k = 64: about 260 against 128 | 260 against 128 |
| trained on {4, 64}: the static cut | yes, both archs (offline, from the measured profiles) |
| profiled = static on coop_c1, pingpong_c1, every TileLang kernel | pingpong and TileLang yes; **coop_c1 relaxed no** (strict yes), a small-tile-count effect |
| coop_c2 and sm100_2sm_c2: nothing to re-place under relaxed | yes |
| possible sm100 flip on K = 64 alone, removed by union training | yes on sm100_1sm_c1 (sm100_2sm_c2 has nothing to place); union removes it |
| Triton: no prediction | 3 of 10 changed (above) |
| *(Deviation 5, written after round 2 and before the run)* coop_c1 and matmul_ws reverse above 8 and 6.4 tiles per CTA: 11 / 11.484 / 11.742 and 18.602 / 21.289 | exact, both checks |
| headline "on production code the static ranking was right" | **not as stated.** Same cut on 13 of the 17 files with a choice. Static is 5–20× dearer on Triton subtile optimize and about 1.2× dearer on attn_fwd_ws at every shape. On coop_c1 and matmul_ws it is 2.1–2.75× dearer at one tile per CTA, and cheaper by at most 9 % and 31 % with many tiles |

## What we cannot say

- **Speed:** nothing; these are counts only (see the timing study, `results/summary-timing.md`).
- **Other GPUs:** results come from three H100 units and one B200, not from other SM counts, and the B200 is not replicated.
- **Shapes outside the profiled range, in general:** coop_c1 was measured at 2 shapes beyond it and matmul_ws at 1, where they reverse; the other kernels were not. TileLang is one shape per kernel.
- **That a union-trained cut suits a given workload:** the union weights each shape equally per tile.
- **Optimality of the profiled attn_fwd_ws and matmul_ws `single:4096×4096×512` relaxed cuts:** no MILP is run for profiled rows. They sit 8–39 % above the flow bound; the union attn_fwd_ws cut is 32 % above it.
- **A per-site match of at-fences counters:** they were compared as multisets (Deviation 7). 11 outputs were measured at their fences, not all of them.
- **Profiles of the CUTLASS examples or TK rotary:** they are static only.
