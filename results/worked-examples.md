# Worked placement examples (static evaluation)

Two examples of fencecut's placement, with every number traced to a file:
1. a real kernel: the CUTLASS Hopper TMA-store epilogue (`gemm_sm90_coop_c1`, `optimize`);
2. a constructed kernel: the proposal's Figure 2 (`fig2_none`, `repair`).

Written 2026-12-04. Revised the same day after a review (issuer wording, Figure 2 is not a rare-path result, the epilogue formula on ex88, addresses, two Q&A lines).

**Reading the numbers.**
- **Static units** = 10^(loop depth) × (warps that run the fence). They rank placements. They are **not time**.
- **Issuer-side** (the `by_role` "issuer" total) means *after the hand-off*: the fence sits after the barrier, whatever warps run it. It does **not** mean "in the issuing warp". On coop_c1 the issuer total is 110, and 80 of it is one fence that all 8 consumer warps run.
- **Line numbers** are lines of the *input* PTX, as the CLI prints them (`fence before N`). An output file has one extra line per inserted fence, so its later lines shift down. The tool-check note (`results/worked/coop_c1-fence4.md`) uses output lines.
- **Sources:**
  - `row(op, mode)` is the `place.jsonl` row of the CUTLASS kernel entry (`_ZN7cutlass13device_kernel…`) of `corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx`.
  - `log(mode)` is `results/place-demo/coop_c1.optimize.<mode>.log`.
  - `PTX n` is line n of `corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx`.
  - `epi:n` is line n of `third_party/cutlass/include/cutlass/epilogue/collective/sm90_epilogue_tma_warpspecialized.hpp`.

---

## Example 1. CUTLASS Hopper GEMM, TMA-store epilogue (`gemm_sm90_coop_c1`)

### 1.1 The kernel

**How it was built.** `corpus/src/cutlass_gemm.cu` was compiled with `-DGEMM_SM90 -DCLUSTER_M=1` (`corpus/out/cutlass/meta.json`: "Cooperative, TMA-store epilogue, cluster 1x1"). The source sets:
- tile 128×128×64 (`cutlass_gemm.cu:41`);
- the `TmaWarpSpecializedCooperative` epilogue (`:47`);
- `EpilogueTileAuto` (`:66`).

**What the template name says.** The mangled kernel name contains:
- `MainloopSm90TmaGmmaWarpSpecialized<6,…>`: 6 mainloop stages;
- `Sm90TmaWarpSpecialized<4,2,16,false,true>`: StagesC 4, StagesD 2, FragmentSize 16, ReuseSmemC false, **DelayTmaStore true**;
- epilogue tile (128, 32): **n = 4 subtiles** per 128×128 tile.

**Threads.**
- `.maxntid 384` (PTX 236): 12 warps. One producer warpgroup (4 warps) and **8 consumer warps** (2 warpgroups).
- The epilogue barrier is `bar.sync 1, 256` (PTX 3126–3134): named barrier 1, 256 threads, so the 8 consumer warps.

**What the epilogue does, per subtile:**
1. Every consumer thread writes its part of the subtile to shared memory with `stmatrix`. These are generic-proxy writes: PTX 3152/3159, 3301/3308, 3431/3435, 3549/3553.
2. `tma_store_fn` (epi:734–771) runs:
   - `fence_view_async_shared()` (epi:736), in **every** writer thread. It is `fence.proxy.async.shared::cta` (`arch/barrier.h:787–790`; the PTX `.loc 14 790`).
   - `synchronize()` (epi:737): the named barrier (epi:711).
   - `if (issue_tma_store)` (epi:739). Only consumer warp 0 enters (epi:714). In PTX, `%p45` is set at 3111 from `%r26 = (tid & 255) + 31`, so only threads 256–287 enter.
   - the TMA store `copy(params.tma_store_d, …)` (epi:740). In PTX, each subtile is two `cp.async.bulk.tensor.3d.global.shared::cta` 4 KB boxes.
3. Because `DelayTmaStore` is true, subtile i is stored during iteration i+1 (the call at epi:864), and the last subtile after the loop (epi:915). The call at epi:905 is the `not DelayTmaStore` branch, so it is not instantiated.

**The 4 shipped fences** are the 4 `fence.proxy.async` in the kernel (`grep`; the other PTX fences are 3 `fence.mbarrier_init` and 2 `wgmma.fence`). `log(relaxed)` lists them as `removed fence`:

| PTX | Call site (`.loc` inlined_at) | Orders | Its TMA stores (PTX) |
|---|---|---|---|
| 3231 | epi:864 (1st delayed store) | subtile 1 | 3264, 3278 (smem+1024, +5120) |
| 3378 | epi:864 | subtile 2 | 3402, 3409 (+9216, +13312) |
| 3505 | epi:864 | subtile 3 | 3522, 3529 (+1024, +5120) |
| 3561 | epi:915 (the store after the loop) | subtile 4 | 3603, 3617 (+9216, +13312) |

Each fence is followed by `bar.sync` (PTX 3240, 3383, 3510, 3570) and then `@%p45 bra` past the warp-0 store block (PTX 3243, 3386, 3513, 3573).

### 1.2 The placement under `relaxed`

Source: `log(relaxed)` (`4 added, 0 kept, 4 removed, 0 pinned; cost 110 static units, lower bound 110 (exact), shipped 320; single`) and `row(optimize, relaxed)` (`added` stmts 1933, 2041, 2131, 2162; `removed` 875, 915, 957, 973).

| New fence before PTX | Where | Who runs it | Units |
|---|---|---|---|
| 3264 | inside the warp-0 block, just before subtile 1's first TMA store | 1 warp, depth 1 | 10 |
| 3402 | same, subtile 2 | 1 warp | 10 |
| 3522 | same, subtile 3 | 1 warp | 10 |
| 3573 | after the last epilogue `bar.sync` (3570), before `@%p45 bra $L__BB1_54` | all 8 consumer warps | 80 |

**The diff.** `diff corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx results/place-demo/gemm_sm90_coop_c1.optimize.relaxed.ptx` has 8 hunks:

```
3231c3231
< 	fence.proxy.async.shared::cta;
> 	/* removed by fencecut: fence.proxy.async.shared::cta; */
3263a3264
> 	fence.proxy.async.shared::cta;          (before the store at input 3264)
3378c3379
> 	/* removed by fencecut: … */
3401a3403
> 	fence.proxy.async.shared::cta;          (before input 3402)
3505c3507
> 	/* removed by fencecut: … */
3521a3524
> 	fence.proxy.async.shared::cta;          (before input 3522)
3561c3564
> 	/* removed by fencecut: … */
3572a3576
> 	fence.proxy.async.shared::cta;          (before input 3573: @%p45 bra $L__BB1_54)
```

Same number of fences (4 → 4). Relaxed **moves all but the last fence into the issuing warp**: the first 3 go from the 8 writer warps into warp 0. The last one moves after the barrier but stays in all 8 consumer warps (80 of the 110), for the reason in §1.4.

### 1.3 Cost arithmetic

The epilogue is inside the persistent tile loop (back edge `@%p55 bra $L__BB1_27`, PTX 3759), so depth 1 = ×10. The per-fence weights were read with `weights.instr_static` in a scratch script. They match the rows.

| Mode | Fences | Arithmetic | Cost | Lower bound | Source |
|---|---|---|---|---|---|
| shipped | 4 | 4 × (10 × 8 warps) | **320** | — | `row(optimize, *)` `shipped` = 320 |
| relaxed | 4 | 3 × (10 × 1) + 1 × (10 × 8) | **110** | 110, exact | `row(optimize, relaxed)`; `by_role` issuer 110 (issuer-side: 30 in warp 0 + 80 in all 8 warps) |
| strict | 4 (all kept) | = shipped | **320** | 320, exact | `row(optimize, strict)`; candidate `extra:shipped+none` |
| defensive | 11 (4 kept + 7 added) | accessor 320 + issuer 1,020 | **1,340** | 1,340, exact (MILP) | `row(optimize, defensive)` |
| at-use | 12 | see §1.5 | **1,160** | — | `row(optimize, at-use)` |
| unweighted | 4 (kept) | unit weights | 320 | 4 | `row(optimize, unweighted)` |

- **Strict-optimal.** Under strict the shipped placement *is* the optimum: cost = lower bound = 320, won by the shipped candidate itself. CUTLASS is not wasteful under the reading it was written for.
- **Defensive** = the 4 shipped writer-side fences plus 7 fences in the issuing threads, before PTX:
  - 1188, the producer's TMA load (100);
  - 1881, the first `wgmma.fence` (80);
  - 2453, the k-loop `wgmma.fence` (800);
  - 3264, 3402, 3522, 3603, the TMA stores (4 × 10 = 40).

  1,020 in all.
- **The defensive lower bound is 1,340 (exact, MILP).**
  - The `log(defensive)` saved at 00:58 printed `lower bound 1020` with no "exact": it predated the MILP certificate in the CLI output. 1,020 was only the flow bound, which equals the issuer part.
  - The three coop_c1 logs were regenerated on 2026-12-04 with the final code. The output PTX is byte-identical in all three modes. The log now says `lower bound 1340 (exact)`, which agrees with the `place.jsonl` row (`milp optimal: 1340 vs heuristic 1340`).
  - The header says 7 added, 4 kept, and 7 `fence before` lines follow. (`row(repair, defensive)` is the one with 0 kept: 7 added, 1,020, exact.)

### 1.4 Why the 4th fence runs in all 8 warps (a one-location route)

**The route.** Each consumer warp's last `stmatrix` (PTX 3549/3553) can bypass the warp-0 store block. It goes `@%p45 bra $L__BB1_54` (3573) → the tile-scheduler code (3627–3758) → the tile-loop back edge (3759) → `$L__BB1_27` (1597) → the next tile's mainloop:
- the consumer's `wgmma` (after `wgmma.fence` at 1881 / 2453);
- through the `mbarrier` release at 2913, the producer's TMA loads at 1188 / 1205.

The graph treats shared memory as one location, so these generic writes count as reaching those async ops.

**Why the fence goes there.**
- Moving the 4th fence into warp 0 just before the last store (PTX 3603) costs 10, but it does not cut the bypass.
- The cheapest cut of the bypass is in the 8 consumer warps at depth 1: 80.
- So that alternative costs 10 + 80 = 90 > 80. The fence at 3573 (80) covers both the last store and the next-tile route.
- The lower bound 110 = cost certifies that nothing cheaper exists *on this graph*.

**The buffers are disjoint (hand check).**
- `SharedStorage::TensorStorage` (`kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp:175–181`) is a struct: `epilogue` first, then `mainloop`.
- **Epilogue `stmatrix`:** at smem + `%r424` + 1024 + {0, 2048, 8192, 10240} (PTX 3149, 3156, 3298, 3305). `%r424` = 2 × `%r25`, built from `tid & 255` bits (PTX 1550–1593). So `%r424` ≤ 6,128, and the epilogue writes land in **[1024, 17408)**.
- **TMA stores:** they read smem + {1024, 5120, 9216, 13312}, 4 KB each, so the same range.
- **A loads:** smem + (stage << 14) + **18432** (PTX 1183–1184), with stage 0…5, so [18432, 116736).
- **B loads:** smem + (stage << 14) + **116736** (PTX 1202), so [116736, 215040).
- **wgmma descriptors:** built from the same bases (+18432 at PTX 1627, +116736 at PTX 1903).
- So no epilogue write can touch what the next tile's wgmma or TMA loads use. With per-buffer addresses the 4th fence moves into warp 0 before PTX 3603, and **the address-aware optimum is 4 × 10 = 40**.

**The tool check** is in [`results/worked/coop_c1-fence4.md`](worked/coop_c1-fence4.md). It agrees with the hand argument:
- With fence 4 dropped, 14 relaxed findings reopen:
  - the last store;
  - 8 next-tile `wgmma`;
  - 2 producer TMA loads.
- With the fence moved before the last store (cost 10), 10 remain: the wgmma and TMA-load pairs, all tagged `may-alias`.
- The tool cannot prove the disjointness itself. The **epilogue side is exact**: the address analysis resolves the `stmatrix` ranges and the TMA-store sources. **Only the mainloop side is ⊤**: the wgmma descriptors (64-bit, `base=None`) and the TMA-load destinations (known base, unknown stage-indexed offset). **So the 40 rests on the hand check.**

### 1.5 The predicted "address-aware at-use = 8 × 10 = 80": confirmed

`row(optimize, at-use)` adds 12 fences (stmts 785, 800, 1297, 1459, 1933, 1945, 2041, 2046, 2131, 2136, 2190, 2202), cost 1,160. I mapped them to PTX lines by rerunning `fencecut optimize … --mode at-use` (scratch, under `capped.sh`) and read the per-fence weights:

| Fence before PTX | Async op | Reached by | Depth × warps | Units |
|---|---|---|---|---|
| 3264, 3278, 3402, 3409, 3522, 3529, 3603, 3617 | the 8 TMA stores (2 per subtile) | epilogue `stmatrix` (real) | 1 × 1 warp | 8 × 10 = **80** |
| 1188, 1205 | producer TMA loads A, B | epilogue `stmatrix` via the next tile (one location only) | 2 × 1 warp | 2 × 100 = 200 |
| 1881 | `wgmma.fence`, first k-block | same | 1 × 8 warps | 80 |
| 2453 | `wgmma.fence`, k loop | same | 2 × 8 warps | 800 |
| | | | **total** | **1,160** |

- 8 of the 12 at-use fences sit before TMA stores (80). The other 4 sit before wgmma or TMA loads (1,080), which only the one-location route reaches.
- **An address-aware at-use would be 8 × 10 = 80**, as predicted. That is below the one-location relaxed 110, but above the address-aware relaxed 40.
- **So compare like with like:** 1,160 vs 110 on the one-location graph, or 80 vs 40 address-aware. Relaxed wins 2× on the fair comparison, because one fence before each subtile's first store covers both boxes, where at-use fences each box.

### 1.6 The checks that passed

Source: the `verify` line of `log(relaxed)`, and `row(optimize, relaxed).checks`.

| Check | Result |
|---|---|
| statement diff | `diff ok`: 4 inserted, 4 commented, nothing else changed (`counts_ok`) |
| checker rerun | relaxed 0 left; `worse strict`: strict verdict clean → unfenced, **0 → 4 strict findings** (one `handoff w->async-r sync` per subtile barrier; the tool-check note, Experiment 0). This is by design: the fence now follows the barrier. |
| async → generic | `ok` (no new async → generic warning; `forbidden` before 0 / after 0) |
| ptxas | `ok regs [168, 168]`, spills 0 → 0 |
| SASS | `sass ok`: same order; `FENCE.VIEW.ASYNC` count 7 → 7; 1,174 → 1,174 SASS instructions |

`strict` and `defensive` also pass every check (their logs). Defensive's SASS goes 1,174 → 1,188 instructions, 7 → 14 fences.

### 1.7 Why it is legal under M★, and why it is never shipped

**Legal under M★.** M★ says one proxy fence anywhere on the synchronization path from the generic access to the async op, in any thread of the CTA, orders them. Here the path is:
- the writer's `stmatrix`, then `bar.sync 1, 256` (the writer's release);
- warp 0 passes the barrier, runs `fence.proxy.async`, then issues its own TMA store.

For the first 3 fences the fence is on that path, in the issuing thread, downstream of the barrier. The 4th is also downstream of the barrier, but in every consumer warp: still on the path, so still legal under M★.

**Not shipped.**
- M★ is unrefuted by our litmus tests, not proven. The PTX model's documented reading (strict / MT) wants the fence in the writing thread before the release, which is exactly what CUTLASS ships (epi:736 "ensure smem writes are visible to TMA", epi:737 "ensure all threads have issued their async fence").
- The checker's strict reading flags the relaxed output (0 → 4 findings).
- The CLI prints `note: optimize --mode relaxed measures what M* is worth; it is not a fix` (`log(relaxed)`, line 2).

**`repair` (the default) adds nothing to this kernel.** `row(repair, relaxed)`: cost 0, 0 added, verdict before `relaxed: clean, strict: clean`. The kernel is clean, so the relaxed number is a measurement of what M★ would be worth, not a repair.

### 1.8 Other instances: pingpong, the cluster variant, ex88

**The prediction, checked.**
- The prediction was "n subtiles and W consumer warps: 10·n·W → 10·(n−1) + 10·W". **It holds for coop**: n = 4, W = 8 gives 320 → 30 + 80 = 110.
- **It does not give pingpong's 220.** The general form needs a third number, I, the warps that issue the TMA store:

> shipped 10·n·W  →  relaxed 10·I·(n−1) + 10·W

The factor 10 is the epilogue's loop depth (1 in the persistent GEMMs). In general it is 10^d, so at depth 0 the form is I·(n−1) + W.

**What each term is.**
- 10·I·(n−1): the first n−1 fences, each in the I issuing warps.
- 10·W: the last fence, in all W consumer warps. This term is exactly the one-location artefact: on coop_c1 (§1.4) it is there only because the last subtile's writes "reach" the next tile's wgmma and TMA loads. With per-buffer knowledge it would be 10·I, and the whole epilogue would cost 10·I·n (coop_c1: 40).

**`gemm_sm90_pingpong_c1`** (`-DSCHEDULE_PINGPONG`). `row(optimize, relaxed)`: 640 → 220, 8 → 8 fences, LB 220 exact. `row(optimize, strict)` = 640 (`extra:shipped`).
- **n = 8.** The epilogue tile is (64, 32), so a 128×128 tile has 8 subtiles, one 4 KB TMA store each (PTX 3690, 3812, 3924, 4035, 4144, 4253, 4362, 4431 of `gemm_sm90_pingpong_c1.sm_90a.ptx`).
- **W = 8.** Both consumer warpgroups run the same epilogue code. The static model counts code, not which tile, so shipped = 8 × 80 = 640.
- **I = 2.** The issue predicate is `%r46 = %r3 + 31 > 62` with `%r3 = tid % 128` (PTX 267, 1091, 3544). So warp 0 of *each* consumer warpgroup (tids 128–159 and 256–287) issues, and each fence in the issuing warps costs 20.
- **The placement** (scratch rerun; weights read with `instr_static`): 7 × 20 before the first 7 stores, plus 1 × 80 after the last barrier (before PTX 4404, `@%p52 bra`) = 140 + 80 = **220** ✓. The at-use row agrees: 8 stores × 20 + 1,080 = 1,240.

**`gemm_sm90_coop_c2`** (cluster 2×1, multicast). The win disappears because the fences are pinned:
- `row(optimize, relaxed)`: cost 0, shipped 0, `pinned` = 4 fences (930, 970, 1012, 1028), all `'cluster-scope route'`, `cluster_skipped` 1.
- fencecut does not model cluster scope, so it does not own any fence that lies on a route reaching a cluster source or sink (`ownership.py` rule 5). With multicast, the producer's TMA loads write the peer CTA's shared memory.
- **Every mode is unchanged:** relaxed = strict = at-use = 0 owned units. Only defensive adds 7 issuer fences (1,020), as for c1.
- The pin most likely comes from the same one-location next-tile route (epilogue writes → multicast TMA loads). I did not trace it.

**ex88 FMHA, forward entries** (`corpus/out/cutlass/cutlass_ex88.sm_90a.ptx`). Source: the `optimize` rows, saved in [`results/worked/ex88-fwd-rows.txt`](worked/ex88-fwd-rows.txt). There are 8 forward entries, each in 3 instantiations (`CausalFusion`, `ResidualFusion`, `DefaultFusion`), so 24 rows per mode. No placer was run on ex88.

The **warp-specialized** entries (`FmhaKernelTmaWarpSpecialized` + `FmhaFwdEpilogue`, 384 threads) fit the formula with W = 8 and I = 2:
- I = 2: the issue predicate is `%p137 = (tid & 127) + 31 > 62` (PTX 71445, 71605–71606), so warp 0 of each consumer warpgroup issues, as in pingpong.
- Depth 1 is the two `PersistentTileScheduler` entries of each instantiation (the epilogue sits in the tile loop); depth 0 is the `IndividualTileScheduler` ones.

| shipped (fences) | depth d | n | 10^d·[I·(n−1) + W] | relaxed (row) |
|---|---|---|---|---|
| 8 (1) | 0 | 1 | 0 + 8 = 8 | **8: the tie** |
| 16 (2) | 0 | 2 | 2 + 8 = 10 | 10 |
| 32 (4) | 0 | 4 | 6 + 8 = 14 | 14 |
| 64 (8) | 0 | 8 | 14 + 8 = 22 | 22 |
| 160 (2) | 1 | 2 | 20 + 80 = 100 | 100 |
| 320 (4) | 1 | 4 | 60 + 80 = 140 | 140 |

- **The 3 ex88 ties are the n = 1 entries.** With one subtile there is no "first n−1" term, so relaxed = 10^d·W = shipped (8 = 8). The solver keeps the shipped writer-side fence (`by_role` accessor 8, candidate `extra:shipped+none`). A fence after the barrier in all 8 warps would cost the same.
- **The W term is the same kind of route as coop_c1's, reached another way.** The n = 1 entry is not persistent (`IndividualTileScheduler`; its epilogue is at depth 0). There the route runs through the epilogue's final `mbarrier.arrive` (PTX 71881), not a tile-loop back edge. A checker-only experiment on the n = 1 entry is in [`results/worked/ex88-ws-fence.log`](worked/ex88-ws-fence.log):
  - with the fence moved before the TMA store (issuer-only), 24 relaxed findings remain: 18 consumer `wgmma` and 6 producer TMA loads, all `may-alias`;
  - every witness is `stmatrix → bar.sync → mbarrier.arrive (71881) → [mbar] → a mainloop wait → the async op`.

  I did **not** hand-check the ex88 buffers, so "artefact" is proven only for coop_c1.

The **non-warp-specialized** entries (`FmhaKernelTma` + `FmhaFwdEpilogue`, 128 threads = 4 warps, W = 4, I = 1) do **not** fit:
- shipped 4 → relaxed 1 (1 fence), and 8 → 2 (2 fences). Every fence moves into the issuing warp, with **no residual all-warp fence**. That is 10^d·I·n, not 10^d·[I·(n−1) + W] (which would give 4 and 5).
- Why: after the issuer's store block, these kernels only wait for the store (`cp.async.bulk.wait_group.read 0`) and return (PTX 66446–66455 for the first one). There is no tile loop and no `mbarrier.arrive` after the epilogue, so the epilogue writes reach no later async op.

The backward entries (`FmhaBwd…`) are not in this comparison: they have relaxed findings (`repair` relaxed adds 8 fences), so relaxed costs more than shipped there.

---

## Example 2. Figure 2 (constructed kernel)

**Constructed, not library code.** `corpus/src/fig2.cu` is marked "SYNTHETIC: built for this project". It has 128 threads = 4 warps.
- **Prologue:** every thread writes Q with a non-bulk `cp.async` (generic proxy).
- **Loop, N iterations:**
  - thread 0 issues a TMA load of K;
  - in a branch that is **rare at run time** (`if (rare[it])`; nothing in the PTX says so), all threads mask K with `st.shared`;
  - a join `bar.sync`;
  - thread 0 bulk-stores Q and K.

`fig2_none` has no fences.

**Rerun (2026-12-04)**, each through `scripts/capped.sh -m 3G`:

```
.venv/bin/fencecut repair corpus/out/synthetic/fig2_none.<arch>.ptx \
    -o results/worked/fig2_none.<arch>.<mode>.ptx --mode <mode> --verify --ptxas --sass
```

The logs are `results/worked/fig2_none.<arch>.<mode>.log`. Every run has diff ok, rerun ok (left 0), ptxas ok, SASS ok.

| Arch | Mode | Fences before PTX | Cost | Lower bound | demo slide |
|---|---|---|---|---|---|
| sm_90a | relaxed | 212, 305 | **20** | 20 (exact) | ✓ |
| sm_90a | at-use | 212, 305, 311 | **30** | — | ✓ |
| sm_90a | strict | 170, 292 | **44** | 44 (exact) | ✓ |
| sm_100a | relaxed | 10 fences (136, 173, … 514) | **100** | 100 (exact) | ✓ |
| sm_100a | at-use | 15 fences | **150** | — | ✓ |
| sm_100a | strict | 6 fences (95, 164, 244, 324, 404, 506) | **204** | 204 (exact) | ✓ |

All six match the header of the demo's tool slide (not in this repository) and the `place.jsonl` `repair` rows for `synthetic/fig2_none.*`.

**What the sm_90a lines are** (`corpus/out/synthetic/fig2_none.sm_90a.ptx`):
- 170: the prologue `bar.sync`;
- 212: the K TMA load;
- 292: the join `bar.sync`;
- 305: the Q store;
- 311: the K store.

**sm_100a.** nvcc unrolled the loop (4 copies plus a remainder), so every per-iteration fence appears 5 times:
- relaxed 5 × 2 × 10 = 100;
- at-use 5 × 3 × 10 = 150;
- strict 4 + 5 × 40 = 204.

The 5× is an **artefact of static units**: each of the 5 copies is weighted as if it ran 10 times, but together they run the same N iterations as the one sm_90a loop. The placements are the same as on sm_90a, copy by copy.

**Why the min cut beats both (sm_90a).**
- **Versus at-use (30).** One fence in thread 0 after the join barrier (before 305) orders *both* stores and *both* writers (the prologue's Q and the rare branch's K), because both reach thread 0 through the barrier. at-use pays one fence per async op instead.
- **The second relaxed fence (before the K load at 212, thread 0)** cuts the route from one iteration's rare K writes to the next iteration's K load. That route runs through the threads that skip the store block.
- **Versus strict (44).** Strict makes the writers fence in their own threads before each barrier: all 4 warps after the prologue (170: 1 × 4 = 4) and at the join (292: 10 × 4 = 40). Relaxed puts both fences in a single warp: 10 + 10 = 20.

**Not a rare-path result.** The proposal uses Figure 2 to motivate a rare-path saving: a fence in the rare branch is cheap because the branch rarely runs. These numbers do not show that:
- **Strict fences at the join**, not in the rare branch: before the join `bar.sync` (PTX 292), on the path every iteration takes, in all 4 warps.
- **Relaxed fences every iteration in thread 0**, before PTX 212 and 305. Neither fence is in the rare branch.
- **Static weights do not know the branch is rare.** An edge costs 10^depth × warps whatever its probability, so a rare-branch fence is never cheaper than the join fence:
  - in `fig2_mincut` (the source's `PLACEMENT_MINCUT`, fence inside the rare branch) nvcc gives the rare branch one exit block, and its fence costs 40, the same as the join fence. `fig2_mincut` and `fig2_guide` (fence before the join) both have, in their `place.jsonl` `optimize`/`strict` rows, cost = shipped = lower bound = 44 (sm_90a), so the two placements tie;
  - in `fig2_none` the rare branch leaves through two edges (PTX 270 and the loop fall-through at 288), so a rare-branch cut there costs 2 × 40 = 80 (scratch check: [`results/worked/fig2-rare-branch.log`](worked/fig2-rare-branch.log)).
- **So 20 / 30 / 44 come from warps and coverage**: 1 warp instead of 4, and one fence covering two stores instead of one per store. They do not come from rarity. The proposal's rare-path saving needs profiled weights (the profiled-weights study), which would make the rare edges nearly free.

---

## Questions you may get

1. **Why is the relaxed placement legal?**
   - Under M★, one fence anywhere on the synchronization path from the write to the async op orders them, in any thread.
   - For the first 3 subtiles, warp 0 fences after the barrier and before its own TMA store. The 4th fence is also after the barrier, but in all 8 consumer warps (Q3). So relaxed moves all but the last fence into the issuing warp.
2. **Why not ship it?**
   - M★ is unrefuted, not proven.
   - The documented strict/MT reading wants the fence in the writer before the barrier, and the checker's strict reading flags the output (0 → 4).
   - CUTLASS's own placement is strict-optimal (320 = lower bound).
3. **Why does the 4th fence cost 80?**
   - The graph treats shared memory as one location. So the last subtile's writes "reach" the next tile's wgmma and TMA loads through the tile-loop back edge, in every consumer warp.
   - Cutting that in all 8 warps (80) is cheaper than a warp-0 fence plus a separate 80 cut (90). LB 110 = cost.
4. **What would per-buffer alias analysis give?**
   - **40**: 4 fences in warp 0 × 10. The epilogue buffer [1024, 17408) and the mainloop buffers [18432, 215040) are disjoint (`SharedStorage::TensorStorage`, PTX offsets).
   - The tool tags those pairs `may-alias`: the epilogue side is exact, but the mainloop side (wgmma descriptors, TMA-load offsets) is ⊤. So the 40 is a hand result (tool check: `results/worked/coop_c1-fence4.md`).
   - Address-aware at-use would be 80.
5. **Why do Triton and TileLang tie?**
   - TileLang FA sm_90a ships a single fence in the issuing thread (cost 1), which is already the relaxed optimum.
   - Triton's `matmul_persistent.sm_90a` ships 2 fences (160) that are already a min cut under both strict and relaxed (`extra:shipped`).
   - In neither case are the fences in many writer warps with one narrow issuer, which is the pattern relaxed moves.
6. **What would profiled weights change (the profiled-weights study)?**
   - Static units assume 10 iterations per loop level and count warps, not time.
   - A profile would replace 10^depth with real block counts. For coop_c1 every epilogue fence sits in the same tile loop, so the ranking (1 warp vs 8 warps) would not change.
   - Whether 8 warps fencing in parallel really costs 8× one warp is a timing question for the timing study, not something the static units answer.
7. **Is CUTLASS doing something wrong?** No. Its placement is proven optimal for the strict reading it was written for. The gap to 110 exists only under M★.
8. **Does the win generalize?**
   - pingpong_c1: 640 → 220. The formula needs the number of issuing warps: 10·I·(n−1) + 10·W with n = 8, I = 2, W = 8.
   - ex88's warp-specialized forward entries fit it too (I = 2, W = 8), and n = 1 gives its 3 ties (8 = 8). Its 128-thread `FmhaKernelTma` entries move every fence into the issuer (4 → 1, 8 → 2): nothing after their epilogue reaches an async op (§1.8).
   - The 2×1-cluster variant (coop_c2) is unchanged: its fences are pinned (`cluster-scope route`).
9. **Is Figure 2 a rare-path win?** No.
   - Strict fences at the join `bar.sync` (PTX 292), and relaxed fences every iteration in thread 0 (before 212 and 305). Nothing is placed in the rare branch.
   - Static weights do not know the branch is rare: a rare-branch fence costs at least as much as the join fence (40, a tie, in `fig2_mincut`'s code; 80 against the join's 40 in `fig2_none`'s).
   - 20 / 30 / 44 come from warps and coverage. The rare-path saving needs profiled weights (the profiled-weights study). The sm_100a numbers are 5× only because nvcc unrolled the loop 5 times.
10. **Does Study B's fence gap come from M★?** No: a min-cut repair under strict or unweighted needs even fewer fences.
    - On the 80 entries with a relaxed finding: strict 223, unweighted 169, relaxed 367 fences, vs at-use 4,443 (count study, `results/count-study.md`; re-summed from the `repair` rows of `place.jsonl`).
    - So the gap is a min-cut effect. Relaxed places more fences than strict because it optimizes static units: it is the cheapest in units (17,512 vs strict 36,657), not in fences.
