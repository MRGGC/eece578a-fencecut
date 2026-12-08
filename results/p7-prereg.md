# P7 pre-registration: profiled weights (counts from a profiling build)

*Written 2026-12-05 before any P7 GPU job, from the approved plan (`personal/p7-plan.md`, Decisions 4–8, Parts 3–6) and the advisor's predictions. Frozen at the line "FROZEN" below. After that, only the "Deviations" section may change.*

## Questions

1. **Counters:** does the profiling build count what it claims to count? That means warp-executions of every point where a fence could go, per launch, deterministically, without changing the kernel's output.
2. **Re-cut:** with those counts as edge weights (Decision 4: lexicographic count, then static units, then fence count, then edit kind; exact integers), where does the min cut put the fences, in Relaxed and in Strict? Does that differ from the static-weight cut?
3. **Dynamic cost:** how many fence executions per output tile does each placement cost? The placements are shipped, at-use, at-use+hoist, the static cut and the profiled cut. In particular, is the profiled cut lower on the kernel with rare-path writes (Figure 2)?
4. **Generalization:** how does a cut trained on some shapes do on the others?

Weights never change correctness: any cut orders every hand-off. Only cost is at stake. Hardware correctness of the new outputs is round 2 (below).

## What runs in round 1 (profiles only)

| Bundle | Part | Kernels | Shapes |
|---|---|---|---|
| p7r1_h100 | fig2_h100 | `fig2_none.sm_90a` (+ the 4 placements as controls) | N = 64 iterations with k ∈ {0, 4, 16, 24, 32, 48, 64} rare iterations (scattered, fixed seed 578), and N = 63, k = 32 |
| p7r1_h100 | gemm_prof_h100 | our GEMM coop_c1, coop_c2, pingpong_c1 | 2048³ (256 tiles), 4096²×64 (1024), 2000×3992×1048 (512, partial), 1024×2048×1024 (128) |
| p7r1_h100 | tilelang_prof_h100 | fa_fwd.sm_90a, issue2634_dense.sm_90a | the compiled shape (one each) |
| p7r1_h100 | triton_h100 | matmul_persistent, matmul_persistent_subtile, attn_fwd, attn_fwd_causal (sm_90a) | matmul 2048³, 4096×4096×512, 1000×1992×1048; attention Z×H×N_CTX 1×8×1024, 2×16×2048, 3×5×384 |
| p7r1_b200 | fig2_b200 | `fig2_none.sm_100a` (+ controls) | as on H100 |
| p7r1_b200 | gemm_prof_b200 | sm100_1sm_c1, sm100_2sm_c2 | as on H100 |
| p7r1_b200 | tilelang_prof_b200 | fa_fwd, fa_fwd_perf, fa_fwd_causal (sm_100a) | compiled shape |
| p7r1_b200 | triton_b200 | the 4 above + matmul_persistent_ws, attn_fwd_ws (sm_100a) | as on H100 |

Each instrumented file passed its build gates before freezing:
- ptxas with the producer's flags;
- the statement diff contains counters (and their trampolines) only;
- each slot is used once;
- maps are byte-identical to `results/p7-profiles/**/MAP.json`;
- for GEMMs: A/A, and the kept PTX with `-DFENCECUT_PROF` equals the corpus PTX except the one array line;
- for Triton: the identity assembly reproduces Triton's cubins byte for byte, and the parameter echo test passes.

## Rules for a profile to be used

1. **Behaviour gate.** The instrumented run passes the kernel's own output check at that shape:
   - Figure 2: word for word against the exact expectation;
   - GEMM: the `d_hash` equals the uninstrumented build's, and the uninstrumented build's counters read 0;
   - TileLang/Triton: bitwise equal to the original, plus the sampled reference rows.

   **Exception, Figure 2 `none`:** `fig2_none` has no fences, so a wrong word there is a race (a finding, reported), not a counter fault. Its counts are still used when rules 2 and 3 hold, because counts do not depend on data values. A profile that fails rule 1 otherwise is discarded and reported.
2. **Determinism.** The counts of two launches at the same shape are compared. Slots that differ are listed in the report, not failed. If any slot used by a placement's dynamic cost varies, that cost is reported as a range (min–max over launches), and the profile's first launch is used as the weight.
3. **Counter sanity (closed forms).** Written per CTA; N = iterations, k = rare iterations.
   - **Figure 2:**
     - the thread-0 K-load block runs N times;
     - the thread-0 store block runs N times;
     - the loop-head blocks run by all 4 warps run 4N times, summed over unrolled copies on sm_100a;
     - the rare store blocks run 4k times in total;
     - the prologue block runs 4 times;
     - the join block after a thread-0 branch runs between 4N and 5N times, depending on where ptxas reconverges; which one is recorded.
   - **GEMMs:**
     - on full-tile shapes, the per-tile count of every key outside the K loop is the same across shapes;
     - K-loop keys scale per tile with K/64;
     - the sm100 GEMMs schedule tiles dynamically, so only totals are compared, not per-CTA counts.
   - **TileLang and Triton:** no closed form is pre-registered. Rules 1 and 2 only, plus "every key on the path from kernel entry to the first sink is nonzero".

   A mismatch stops the use of that kernel's profile until the cause is found. It is reported either way.

## How cuts are trained and scored (Decisions 4–7)

- **Weights:**
  - P(key) = Σ over the training shapes of count × (L / tiles), where L is the lcm of their tile counts (`profkeys.union_weights`);
  - the key is (P, static, fence count, edit kind);
  - exact integers, flow-bound certificate only, no MILP: `exact = (cost == bound)` per stage.
- **Modes:** relaxed and strict only. repair for kernels with Relaxed findings and optimize for clean kernels with owned fences (the P5 populations); both operations are run where both apply.
- **Headline cut = trained on the union of a kernel's shapes**, with these exceptions:
  - **Figure 2:** each k is its own workload. The headline is in-sample per k, and the curve over k is the result. The out-of-sample matrix is the caution.
  - **TileLang:** one shape, so its profile is complete.
- **Also reported:** each single-shape cut, scored on every shape (the out-of-sample matrix); leave-one-shape-out for kernels with ≥ 3 shapes; and `cold_fences` (fences on keys with P = 0).
- **Dynamic cost** of a placement on a shape = Σ over **every** proxy fence of the output (added, kept and pinned) of the count of its key, per tile. Pinned fences get their own column.

## Predictions (advisor, from the code; recorded, not tuned)

**Figure 2, sm_90a, warp-executions per CTA, N = 64:**

| k | profiled relaxed | static relaxed | profiled strict | static strict | at-use |
|---|---|---|---|---|---|
| 0 | 4 | 128 | 4 | 260 | 192 |
| 4 | 20 | 128 | 20 | 260 | 192 |
| 16 | 68 | 128 | 68 | 260 | 192 |
| 64 | 128 (= static) | 128 | 260 (= static) | 260 | 192 |

- **Relaxed:** the rare-branch placement (after the prologue, plus the rare branch's exits) wins for k ≤ 30 and ties at k = 31 (where the tie-break picks the static placement).
- **Strict:** the rare-branch placement wins for every k < 64.
- **Out-of-sample:** trained on k = 0 or 4 and scored at k = 64, relaxed costs about 260 against 128. Trained on {4, 64}, the cut is the static one.
- These numbers assume the join blocks run 4N times (rule 3). If ptxas reconverges later, the at-use and static numbers shift by up to N, and the prediction is re-derived from the measured counts before any placement is scored (this re-derivation is mechanical: same rule, measured counts).

**Production kernels:**
- profiled = static placement on coop_c1, pingpong_c1 and every TileLang kernel;
- coop_c2 and sm100_2sm_c2 have nothing to re-place under relaxed;
- possible flip on the sm100 GEMMs when trained on the K = 64 shape alone (a regression at large K); union training removes it;
- **Triton:** no prediction.

**Honest expected headline:** "dynamic counts are now measured; on production code the static ranking was right; the rare-path win is shown on the constructed kernel".

## Round 2 (hardware validation), rules fixed now

- **Bit-exact runs** (P6 protocol: original ×2, interleaved variants, ≥ 3 seeds, every round-1 shape) for every output whose PTX differs from every P6-tested variant:
  - all Triton outputs (static and profiled), including the `@p` subtile placement;
  - Figure 2's profiled placements;
  - any GEMM/TileLang placement the profile changed.

  **Pass:** bitwise identical to the original (Figure 2: to the exact expectation), and no hang.
- **Measured = predicted** on Figure 2 (both archs) and coop_c1: counters right before each proxy fence of a placed output (`fencecut instrument --at-fences`), run at a training shape. Each must equal the dynamic cost predicted from the round-1 profile at that shape, exactly. A difference is reported with the fence and both numbers. It means the profiling copy and the placed output took different paths, so the affected dynamic costs are then quoted as measured, not predicted.
- B200 results are provisional (one GPU).

## Budget

- **Round 1:** H100 worst case $0.71, B200 $1.65 (job timeouts 370 s and 422 s).
- **P7 cap:** $4 in all.
- **Reserve:** one follow-up of fixed size, only for a rule-3 mismatch or a failed behaviour gate whose cause is a harness error.

## Bundle hashes (round 1)

Each `part.json` holds the sha256 of every file of its part, checked on the worker before anything runs.

| bundle | file | sha256 |
|---|---|---|
| p7r1_h100 | fig2_h100/part.json | `67e110b9ec1c2d42cdfaafea43be268e5d4b83c6d7e40f4a72cb9db815b28256` |
| p7r1_h100 | gemm_prof_h100/part.json | `15b6e8dbcf26c365c4cdc62ae132cac2f2164af65d601627f55524d529d8e870` |
| p7r1_h100 | tilelang_prof_h100/part.json | `129f92dac0e5eaeb2313c53ee6db6babc7d02d341a995a3f9b7127594a3932e6` |
| p7r1_h100 | triton_h100/part.json | `d3c2a8cf50b31ae13bada5951ca3f3a29dde9556e47098568a0101929d5e6e08` |
| p7r1_h100 | parts.json | `52204fa0e5d48c069976545198382ec321952f10d51c9bf012b527e4327d17d6` |
| p7r1_b200 | fig2_b200/part.json | `c9a302d64ade7490f858562c726d84eb29c4ed0468d0a5ac6c7f6421ce4b52d6` |
| p7r1_b200 | gemm_prof_b200/part.json | `d227eaa85a8b7598a7a27ea66767e929da8c615e5cd4c937aa5046edcc4aca86` |
| p7r1_b200 | tilelang_prof_b200/part.json | `cc536ee9b5496ef5cd1c34eb0686f19e86de0490bfbe286476df7a7b0804c33c` |
| p7r1_b200 | triton_b200/part.json | `d494c2b34338fbc8094c4517461ef744be3e91a66167d94f81bb260e766254c5` |
| p7r1_b200 | parts.json | `d5517c7165643a153cf46232a70ab019aad9959f43a2ced584f4be38072f3a35` |
| both | run_all.py | `035500eec415d3dd43b0c4fdac31dcc8e55d4859162ebd41b50bc67b8d691ce7` |

FROZEN 2026-12-05, before any P7 GPU job.

## Deviations

Recorded after round 1 (2026-12-05; jobs `f0c5e2f1-…-u2` H100 ≈ $0.09, `486398e3-…-u1` B200 ≈ $0.19).

1. **Triton `attn_fwd_causal` (sm_90a and sm_100a) has no round-1 profile.** As the plan requires, Triton's own original ran first, and it failed our reference check on both GPUs identically (seed 7000, 1×8×1024: error/tolerance 5005, 512 of 774 sampled rows bad, the same values on both GPUs). The cubin is Triton's own (the identity assembly reproduces it byte for byte), and the expected values look like attention over all keys, not causal attention. So the cause is taken to be our harness's reference, not the GPU, pending the fix. Under the Budget rule ("one follow-up … whose cause is a harness error"), one small follow-up per GPU runs only this kernel (original check + profile, same shapes and seeds). If the original still fails after the fix, the kernel is dropped from P7 and reported.
   - **Closed (2026-12-05, after the follow-up):** the cause was confirmed in our harness. Its reference cache was keyed by (shape name, seed) across kernels, so `attn_fwd_causal` was checked against `attn_fwd`'s non-causal reference. The cache is now keyed per kernel, seed and plan, with a regression test. On both GPUs (jobs `38864574-…`/`56b56db4-…`, ≈ $0.05 in all) Triton's causal original then passed (≤ 0.13 of the tolerance, deterministic) and its profiles were bitwise equal with no varying slot. The kernel stays in P7.
2. **Rule 2 range not available.** Profiles store the first launch's counts and the list of varying slots, not each launch's counts, so a min–max range cannot be given. 17 GEMM profiles list varying slots: 1–9 counters each, all on CUTLASS's two-step barrier wait (a `try_wait` probe, then the blocking retry loop only when the barrier is not ready), whose count depends on timing. If a placement's fence sits on a varying slot, its dynamic cost is marked "varies" (first-launch value shown), not given as a range. Figure 2, TileLang and Triton profiles have no varying slot.
3. **Map check for the GEMMs.** A GEMM map is taken from nvcc's kept `-DFENCECUT_PROF` PTX, which is the corpus PTX plus the counter array's declaration and `.file` lines naming the container's CUDA path. `dyncost.check_map` now accepts a `reused` map when its own input (by sha256) equals the corpus PTX up to exactly those lines (`tests/test_dyncost.py`). This is not a change to any rule above.

4. **Round 2 contents, recorded before submission (2026-12-05; not a rule change).**
   - **Bundles:** `p7r2_h100` (fig2_r2, gemm_r2 = coop_c1, triton_r2), job timeout 444 s, worst case $0.83; `p7r2_b200` (fig2_r2, gemm_r2 = sm100_1sm_c1, triton_r2), 479 s, worst case $1.84.
   - **Variants:** every distinct output in `build/p7/r2-candidates.json` that differs from its input, for Figure 2, coop_c1 (profiled 10f57049c092), sm100_1sm_c1 (the K = 64 flip, fcc0e6276e4f) and all 10 Triton kernels (23 outputs).
   - **Extra Triton variants:** 9 static *optimize* outputs of Triton kernels whose P7 operation is repair, marked `in_candidates: false`. They are reported apart from the pre-registered set.
   - **At-fences (measured = predicted):**
     - Figure 2 sm_90a: rare-branch b51100502ad3 and static relaxed a354058b1d0f;
     - Figure 2 sm_100a: 86722dff7210, 58a62dae7d01 and static b11a8f0024ad;
     - coop_c1: profiled 10f57049c092 and static optimize/relaxed 371a16e7687f, at every round-1 shape.
   - **Scoring:** `eval/p7_measured.py`.

| bundle | file | sha256 |
|---|---|---|
| p7r2_h100 | fig2_r2_h100/part.json | `73288b2827ef17223f25a95d6b74dca77aee449331c173518c86866b23292d00` |
| p7r2_h100 | gemm_r2_h100/part.json | `209b19eb4b4e9da3fee176760e43465f3ddf81e3ce27056e947be35238730a13` |
| p7r2_h100 | triton_h100_r2/part.json | `142e8d7b15a1d2f27d7be98ef392cfba15d13c146f86a8fe13cb12564b2a1f6f` |
| p7r2_h100 | parts.json | `365800e207eb957f753dfebf486fd0b9e98a1d4b0a836c9b6dadb82ff9a8764f` |
| p7r2_b200 | fig2_r2_b200/part.json | `a56b637a14d90d463a0f52d3628d2f92bb8933189082aa20430fe7f68d7efdcf` |
| p7r2_b200 | gemm_r2_b200/part.json | `a2c0e78b85b14a1eccaaa2e1616879710211d5a27c35b43d2a0756789364d982` |
| p7r2_b200 | triton_b200_r2/part.json | `d15174164dc3e519655dbcf96132ce7469e27c7221f484c747ada0ba9155b51e` |
| p7r2_b200 | parts.json | `77e6d817ba84dde33072125b206dc51a7597a3122b238a9d75699ae15e9ad3df` |
| both | run_all.py | `035500eec415d3dd43b0c4fdac31dcc8e55d4859162ebd41b50bc67b8d691ce7` |

5. **Follow-up: large-tile shapes and Triton at-fences. Recorded 2026-12-05, after round 2 and before anything for it was built or run. Not pre-registered in the original sense: it was prompted by the round-1 counts.**
   - **Why.** On the round-1 shapes the union-trained profiled cut beats the static one on coop_c1 and Triton matmul_persistent_ws. But the dynamic costs fit these closed forms exactly at every profiled shape (per output tile; C = CTAs, T = tiles):

     | kernel | static cut | profiled cut |
     |---|---|---|
     | coop_c1, optimize/relaxed: static 371a16e7687f, profiled (union) 10f57049c092 | 11 | 12 − 8C/T |
     | matmul_persistent_ws sm_100a, repair/relaxed: static d6353dc917d6, profiled (union) d5d35dfd492e | 16 + 36C/T | 21 + 4C/T |

     Extrapolated, the profiled cut is dearer above 8 tiles per CTA (coop_c1) and 6.4 tiles per CTA (matmul_ws). Every profiled shape is below that (at most 7.76 and 3.46).
   - **Shapes (out-of-sample, not added to any training set):**
     - coop_c1 on H100 (C = 132): 8192×4096×64 (T = 2048) and 8192×8192×256 (T = 4096);
     - matmul_persistent_ws on B200 (C = 148): 8192×8192×512 (T = 2048).
   - **Predictions, exact (warp-executions; per tile in brackets):**

     | kernel, shape | static | profiled |
     |---|---|---|
     | coop_c1 8192×4096×64 | 22,528 (11) | 23,520 (11.484) |
     | coop_c1 8192×8192×256 | 45,056 (11) | 48,096 (11.742) |
     | matmul_ws 8192×8192×512 | 38,096 (18.602) | 43,600 (21.289) |

     Each prediction is checked twice:
     - from the profiling copy run at that shape, scored with `dyncost`;
     - from at-fences builds of both outputs (`--at-fences`, as in round 2), whose totals must equal the profiling copy's prediction at that shape.

     If C differs from 132 or 148, the forms are re-evaluated with the measured C before comparison (C is read from the entry block's counter).
   - **Triton at-fences at the round-1 shapes:** subtile sm_90a static optimize d3a19a626f01 (H100), and matmul_ws profiled d5d35dfd492e and attn_fwd_ws profiled 5523c51dc6ec (B200). Each must equal the round-1 prediction, with the round-2 rule (multiset and total, `eval/p7_measured.py`). This is the first measured = predicted for Triton and for `@p` fences.
   - **Gates:**
     - the profiling copy and every at-fences build pass the kernel's own output check (GEMM: exact reference; Triton: bitwise equal to the original plus the sampled reference);
     - determinism as in rule 2.
   - **New profiles** are kept apart (`results/p7-fu/`). They change no training set and no table of round 1.
   - **Budget:** one job per GPU, timeouts and worst cases stated before submission. P7 total stays ≤ $4.
   - **Bundles (recorded before submission, 2026-12-05):**
     - `p7fu_h100`: gemm_fu_h100 = coop_c1 profiling copy plus `atf_rr_prof`/`atf_rr_static`, with the round-1 and round-2 binaries byte for byte; triton_fu_h100 = subtile at-fences. Job timeout 220 s, worst case $0.47 by the client's ledger (I had written $0.53 from a higher rate).
     - `p7fu_b200`: triton_fu_b200 = matmul_ws profiling copy and at-fences of both outputs, plus attn_fwd_ws at-fences. Job timeout 120 s, worst case $0.63 by the client's ledger (I had written $0.71).
     - **Added beyond the text above:** the static matmul_ws output d6353dc917d6 also runs at-fences at the 3 round-1 shapes, reported as not pre-registered.
     - Scoring: `eval/p7_fu_report.py` → `results/p7-fu.{md,json}`.

     | bundle | file | sha256 |
     |---|---|---|
     | p7fu_h100 | gemm_fu_h100/part.json | `d5f9a881981f6c9fb74baf54c007b8f67bfc59f67b78fb8e8c35841079073502` |
     | p7fu_h100 | triton_fu_h100/part.json | `c9739b06baed088398c970b21f278d1def1f97686c8e39833510a00ca51f7898` |
     | p7fu_h100 | parts.json | `ea3d17daf9749ac5f29b011851f72c580cc34b213559a33e076f1213a99ba271` |
     | p7fu_b200 | triton_fu_b200/part.json | `f2eaa38ee95350d44d12a8729376f6986272a9e6f0f4306d91f10a5197ef43ee` |
     | p7fu_b200 | parts.json | `73c1f1b16ae60ac4aa0563921f95b43e3be51a812cd553d80b95cf5259d5d276` |
     | both | run_all.py | `035500eec415d3dd43b0c4fdac31dcc8e55d4859162ebd41b50bc67b8d691ce7` |

6. **Round 2 ran on a different H100 (recorded 2026-12-05).** Round 1's H100 was `GPU-8fdea78e…`; round 2's was `GPU-651566a9…` (another serverless worker). The B200 was the same unit (`GPU-ad4c921a…`) in both rounds. So round 2's measured = predicted on sm_90a compares counts from one H100 with counts on another.
7. **At-fences compared as multisets (recorded 2026-12-05).** The Round 2 rule says each fence's counter must equal its prediction, and a difference is reported "with the fence and both numbers". An at-fences counter is identified by its output line, not by its site in the profiling copy, so `eval/p7_measured.py` compares the multiset of per-fence counts and the total per shape, not a per-site pairing. Every multiset was equal, so no difference had to be attributed. A per-site pairing would need a site map through the at-fences pass.

8. **Rule 3 for the GEMMs was not checked before the profiles were used (recorded 2026-12-05, after round 2; `eval/p7_counters.py`, `results/p7-counters.md`).**
   - **As written, it fails on all five GEMMs:** 87–117 of 145–219 non-varying keys per kernel. The rule assumed counts per tile outside the K loop and per tile per k-tile inside it. The kernels break that in four structural ways:
     - **per-CTA terms:** these are persistent kernels with C = min(T, SMs) CTAs, so the prologue, epilogue and tile-loop exits run once per CTA;
     - **guards taken only at the K = 64 shape.** On coop_c1 there are two: K tiles < stages (slots 81/82/129/130) and a single K tile (slots 116/117/123). Round 1 cannot tell them apart; the follow-up's 8192×8192×256 (4 K tiles) does;
     - **a raster-order branch** on N > M;
     - **peeled K loops:** trip counts kt − 1, kt − 2, min(kt, S), (kt − S)⁺ rather than kt.
   - **Profiles kept; the rule's order was not followed.**
     - The rule stops use until the cause is found. Here the profiles were used first and checked later.
     - The causes above explain every failing key but 3: sm100_1sm_c1 slots 220–222, PTX 4031–4046, an epilogue mbarrier retry path. At K = 64 they read exactly 4(T − C), 4C and 4C, a retry on each CTA's first tile. These are the first-launch values of the same path on sm100_2sm_c2, where it is listed as varying.
     - No output fence of any GEMM row sits on any probe/retry key or tile-loop exit edge (837 fences, 232 on sm100_1sm_c1; `results/p7-counters.md`, gate by class).
     - The fits are post hoc, chosen from a small dictionary. Independent support exists for coop_c1 only: at-fences at 6 shapes, and the models tested at the 2 follow-up shapes (284 of 290 keys exact; the 6 misses are 3 varying barrier-wait keys and the second guard).
     - This judgement was made after the results were known.

9. **TileLang/Triton "every key from entry to the first sink is nonzero" was implemented after the fact** (same script).
   - **The check:** the blocks dominating each first async sink, found by a breadth-first search from the entry that stops at sinks.
   - **Result:** every TileLang and Triton profile passes. Only block counters on the dominator chain are checked, not edge or guarded-run keys.
   - **Reading of "first sink":** in the 5 Triton matmuls, the first sink in program order is a TMA store on the K = 0 path, which never runs. These sinks are listed, not failed. Taken literally in program order, the rule would fail there.
10. **Deviation 2's cause, corrected.** The varying slots are not all on the two-step barrier wait.
    - **Where they are:** 63 (profile, slot) entries, all on the five GEMMs. Most are on the barrier wait's probe/retry blocks. But at 4096×4096×64 on the three Hopper GEMMs, one is the producer's tile-loop exit edge: coop_c1 slot 96, coop_c2 slot 99, pingpong_c1 slot 169.
    - **Why the exit edge varies:** the producer warp's elected lane and its other 31 lanes run the tile loop as two groups that do not reconverge inside the loop (its blocks count 2 per tile). The exit-edge counter then counts each group that reaches it separately. The count is 2C when the groups leave apart and less when the hardware has merged them, a timing effect. This fits the counts exactly; the SASS was not inspected.
    - **The "varies" mark** promised in Deviation 2 is now implemented (`eval/dynamic.py`, scripted gate). It marks nothing: no output fence of any of the 533 rows sits on a varying slot of a profile it is scored under, and every stored dynamic cost recomputes exactly.
11. **Smaller gaps found by the second review (recorded 2026-12-05, after all GPU jobs).**
    - **The varying lists are a lower bound.**
      - coop_c1 slots 112–114, the epilogue barrier wait, were identical in all 3 launches of every round-1 profile. They vary in both follow-up profiles.
      - 18 nonzero probe/retry counters, plus 3 tile-loop exit edges, are not listed as varying in any round-1 profile (`results/p7-counters.md`).
      - So the determinism check (rule 2, 3 launches) does not find every timing-dependent counter.
      - The gate was widened to classes: no output fence of any GEMM row sits on a barrier-wait probe/retry key or a tile-loop exit edge, listed or not (837 fences).
    - **Rule 3 for Figure 2 is checked only in part by script.** `eval/dynamic.py` checks the K-load, store, rare-store and join forms. The prologue form (4 per CTA) holds in all 16 profiles by the review's check. The loop-head 4N form is not checked by name.
    - **Figure 2 in round 2 ran 3 launches of one fixed rare pattern per workload (seed 578), not "≥ 3 seeds".** The word-exact check makes extra seeds of little value there, but the rule's wording was not met.
