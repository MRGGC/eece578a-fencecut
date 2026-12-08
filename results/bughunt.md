# Bug hunt in popular kernels

2026-12-03, revised the same day after a review. The checker (`fencecut
check`, all readings) was run on real kernels. Each finding group was then checked by hand against
the source at the pinned commit and, for reads, against the SASS.

**No row is a confirmed bug, and none has been run on a GPU.**
- A *candidate* is a new site where all of these hold:
  - the checker's route is feasible in the source;
  - the two ends touch the same buffer;
  - no fence is on the route;
  - for reads, the SASS shows the load not waited for before the release.
- A *known issue* matches an upstream report.
- "Clean" below means clean at CTA scope. Cluster scope is out of the model.

## Method

1. **Checker runs.** `scripts/check_corpus.py` writes `results/checker.jsonl`; `fencecut check FILE`
   runs per target.
   - Tier 1 is a source in a CTA-scope Relaxed finding (unfenced under every reading).
   - Tier 2 is a source flagged by Strict only.
   - The corpus-wide hand triage is in `results/checker-triage.md`.
2. **Hand check.**
   - `srcloc` frames give the source line of both ends and of the hand-off. Outer frames can be
     wrong for shared helpers, so every citation here was read in the source. The SASS rows were
     also located with `nvdisasm --print-line-info-inline`.
   - The buffer layout decides `may-alias` pairs: the address analysis cannot see through wgmma
     descriptors or allocator-placed buffers.
3. **Reads** (`r->async-w`, a read and then a TMA reload).
   - The PTX-level `reg-consumed` hint is not reliable, because ptxas moves register uses across
     the release in both directions. In DeepGEMM it moved the uses above the release; in
     ThunderKittens and TileLang it moved the arrive above the uses.
   - `scripts/sass_window.py` assembles the PTX (ptxas 13.5). For each `SYNCS.ARRIVE` of the
     hand-off, it lists the shared loads before it with the first textual use of their base
     register.
   - This is an approximation. The real criterion is the scoreboard wait mask, and ptxas issues some
     `LDSM` without a scoreboard. The windows cited below were re-checked with the control bits in
     the review (`tma-litmus/scripts/sasslib.py`).
4. **Hardware data for the read -> arrive -> TMA reload shape.** This is the `war` litmus family of
   CPSC 521: `LDS.128`, then `SYNCS.ARRIVE.TRANS64.A1T0`, then a bulk `UBLKCP`.
   - Under stress, `war/none` read the next tile in **every launch**:
     - with shared-memory bank-conflict traffic: 125/125 on 3 H100s and 75/75 on 2 B200s
       (`tma-litmus/results/2026-11-27-p5-report.md:225-229`);
     - with global-store traffic: 369/369 on H100 and 345/345 on B200 (`2026-11-29-p6-cost.md:177`).
   - When quiet, it did so in **no launch** (1-4 reader warps, 1-2 CTAs/SM: "every arm is clean,
     including `none`", `2026-11-29-p6-cost.md:175`).
   - The B200 window is narrower: about 4,800 weak vectors per launch, against 73,000 on H100.
   - The candidates below use `LDSM` and the tensor TMA load (`UTMALDG`), which the litmus never ran.
   - Any reader-side wait before the arrive closes the window: the `acqrel_r` and `view_only_r` rows
     were 0/125.

## Summary

New candidates (none run on a GPU):

| Target (commit) | Route | Evidence |
|---|---|---|
| ThunderKittens rotary (`67845f5`) | `ldmatrix` of the input slot -> `arrive(inputs_finished)` -> producer wait -> TMA reload of the same slot | SASS: the last 4/4 (`<64>`) and 6/8 (`<128>`) loads not waited for before the arrive |
| TileLang 0.1.16 FlashAttention sm_100a | `ldmatrix` of `K_shared` (and of `V_shared`) -> `mbarrier[2]` (`[3]`) arrive -> TMA reload | SASS: the last K loads not waited for before the arrive @19b0; V is the same @27c0/@27d0 |
| CUTLASS ex77 FMHA `correction_empty` (v4.9.0) | stage-0 zeros (generic stores) -> `producer_commit` with no fence -> epilogue TMA store | source and PTX: stage 1 and the normal path fence, stage 0 does not |

Known issues reproduced:

| Target | Finding |
|---|---|
| CUTLASS ex52, #3721 (open; v4.9.0 `0383f97`) | zero-fill stores -> wgmma: text level only. The litmus twin of the `clear()` path was never stale, so no hardware window is shown |
| TileLang 0.1.14 #2634 (fixed) | the sparse reproducer is flagged; the fixed dense version is Relaxed-clean |
| FlashAttention-3 (`a135446`), PackGQA + varlen | `cp.async` Q -> `cpasync_barrier_arrive` + arrive -> wait -> QK `wgmma` with no fence: PR Dao-AILab/flash-attention#3009 (open, unmerged; "we have not seen wrong output"). Text level. The PR's fix is clean under the checker, the unfixed kernel is flagged |
| FlashAttention-3, PagedKVNonTMA + varlen | `cp.async` K/V/Q -> `producer_commit(cpasync_barrier_arrive)` -> wait -> `wgmma`: the path #3009 lists as "not changed". Text level |

Checked and not candidates:

| Target | Finding | Verdict |
|---|---|---|
| CUTLASS ex52 | `cp.async` (mbarrier completion) -> wgmma | model-only (the model does not credit cp.async completion) |
| CUTLASS ex55 `rs` mixed input (v4.9.0) | `ld.shared` -> TMA reload | model-only: 0/16 loads pending at each arrive in SASS |
| DeepGEMM sm90 fp8 1d2d (`09e7d8e`) | `ld_shared(smem_sfa)` -> TMA reload of `smem_sfa` | model-only but fragile: pending in PTX, waited for in SASS (depends on ptxas's schedule) |
| DeepGEMM | `smem_sfb` reads and writes -> TMA loads, wgmma | false positives: disjoint buffers |
| ThunderKittens rotary | `stmatrix` (output) -> TMA load (input) | false positive: disjoint buffers |
| ThunderKittens mamba2 (`67845f5`) | 2,478 pairs, all `alt-route-fenced` | not hand-checked yet |
| TileLang 0.1.16 FlashAttention sm_90a | tier 2 only | MT-only pattern (#3446), as expected |
| FlashAttention-3 (`a135446`), both kernels | epilogue `stmatrix` to `sO` -> next tile's `wgmma` / TMA K, V | fp-infeasible at tier 1: the routes need a dynamic-id named barrier (`8 + warp_group_idx`) that the checker joins to bars 1, 5 and 8; the real route is fenced (`epilogue_fwd.hpp:343`) |
| FlashAttention-3, both kernels | `store_O`/`store_zero` (global through `__shfl_sync`); tile-scheduler `work_info_smem` | false positives: disjoint |
| DeepEP, FlashInfer, QuACK | - | not built |

## Rows

### ThunderKittens rotary: `kernels/rotary/rotary.cu` + `prototype/lcsf/lcsf.cuh`
- **Consumer** (`consumer::compute`):
  - `warp::load(x, args.input.x[warpid()])` `:80` (`ldmatrix`);
  - `if(laneid() == 0) arrive(args.inputs_finished)` `:81`;
  - the bf16 -> f32 conversions follow (`:83-96`).
- **Producer:** it waits on `inputs_finished[ring]` (`lcsf.cuh:151`, `:158`, `:171`) and then
  TMA-loads straight into `input_smem[ring]` (`:153`, `:160`, `:173` -> `rotary.cu:47-51`), the
  same slot.
- **The 3-stage ring does not protect it.**
  - Slot r's reload is gated only on `inputs_finished[r]`, which the consumers arrive on right
    after reading slot r.
  - The wait completes on the last of the 8 consumer warps.
  - `inputs_finished` phase bits start at 1 (`lcsf.cuh:116`), so only the first pass is ungated.
- **No fence on the route.** The kernel's 7 fences are all `needed`, but on other routes (the store
  step). No fence or drain sits between the producer's wait and the reload.
- **PTX vs SASS.**
  - In the PTX, every `ldmatrix` is followed by its conversions before the arrive
    (`reg-consumed`).
  - In the SASS, ptxas moved the `SYNCS.ARRIVE` above the conversions. Loads not waited for at the
    arrive: 4/4 in `rotary_template<64>` (arrive @13a0) and the last 6/8 in `<128>` (@1e70).
- **Candidate.**
- **Stress test on H100 (2026-12-03, `results/stress-tk-rotary.md`): a valid null when quiet.** The
  upstream kernel, unchanged, with an identity oracle (cos = 1, sin = 0: output must equal input
  bitwise, stale data shows as the tile 3 iterations later) and a rope oracle; controls `fenced`
  (consumer fence before the arrive) and `pf_p` (producer fence after its wait). Two jobs on two
  GPUs (`GPU-425a2592…`, `GPU-8f3acb1d…`): **0 weak in 765 `none` launches** (15.7M armed slot
  reloads; ≤ 0.0058 per launch pooled over the identity groups, 95 %). All gates passed: golden,
  32/32 injected stale rows caught and classified, `fenced` one hash = golden. This matches the
  litmus `war/none`, which was clean in every quiet launch. **Not tested under stress**, where
  `war/none` failed in every launch: an in-CTA amplifier changes the kernel's SASS window
  (rejected), and a co-running traffic kernel could not be made to share an SM with rotary.
  Cost $0.61.
- **Side finding, not a fence issue:** `consumer::setup` (`rotary.cu:73`) builds the sin/cos
  coordinate as a plain `kittens::coord`, which is in element units, so warp w of block b reads
  rows `8b+w … 8b+w+15` instead of `16(8b+w) …`: every row block except the first gets the wrong
  positions. Confirmed from the coord semantics (`include/types/global/util.cuh`, `unit_coord`),
  a local test (`stress/tk_rotary/coord_units_test.cu`) and the H100 output (the as-built model
  matches all sampled elements; the intended one fails 16.4M of 17.3M). Not reported upstream.
- **`stmatrix` -> TMA load** (w->async-w, 84/168 pairs) is a **false positive** (disjoint):
  `warp::store(args.output.o[…])` `:104` writes `output_smem`, the reload writes `input_smem`, and
  these are separate allocations (`lcsf.cuh:63-64`, `rotary.cu:21-22`).

### TileLang 0.1.16 FlashAttention sm_100a (`corpus/out/tilelang/fa_fwd.sm_100a.cu`)
- **Layout:** `K_shared` is a single buffer with no ring; `mbarrier[2].init(128)` is at `:48`.
- **Consumer:** `ptx_ldmatrix_x4` of `K_shared` `:103`, then `mma_sync` `:106-107`, then
  `mbarrier[2].arrive()` `:111`.
- **Producer:** `mbarrier[2].wait((k&1)^1)` `:63`, then `tma_load(K_desc, …, K_shared)` `:66`. The
  wait passes at once for k = 0, then waits for exactly the consumer's previous arrive.
- **V** is the same through `mbarrier[3]` (`:68`, `:71`, `:198`, `:206`).
- **PTX vs SASS.**
  - In the PTX, the fragments feed `mma_sync` before the arrive (`reg-consumed`).
  - In the SASS (`--at fa_fwd.sm_100a.cu:111`, arrive @19b0), 10 of the 20 loads in the window
    have their base register unused at the arrive. Of the 20, 16 read `K_shared` and 4 read
    `Q_shared`, and Q is never reloaded, so at least 6 `K_shared` reads may be in flight. The last
    K load is right before the arrive (@19a0).
  - V: `LDSM.MT88` @27c0, then the arrive @27d0.
- **Candidate.** This is sm_100a, so the relevant hardware data is from B200, where the litmus window
  is narrow.
- **Stress test on B200 (2026-12-03, `results/stress-tilelang-fa.md`): a valid null.** The corpus
  kernel regenerated at a larger grid (592 CTAs, 74,592 racy K/V reloads per launch), against a
  `fenced` build that differs only by the fence. Decoded SASS: 5 K and 8 V `LDSM`s pending at their
  arrives in `none`. One job (`GPU-a650711e…`), three conditions: quiet, and a co-resident stress CTA
  (4 warps, shared-memory or global-store traffic) on all 148 SMs, overlap proven in all 1,012
  segments. **0 weak in 912,082,488 unfenced hand-offs** (≤ 3.3e-9 per hand-off pooled, 95 %;
  ≤ 9.9e-9 per condition). Gates: `none == fenced` bitwise, 1 hash per arm, reference rows,
  32/32 injected substitutions caught for K and V. The stress is far weaker than the litmus in-CTA
  stress that made `war/none` weak; a stronger test needs a changed kernel (a litmus `LDSM` +
  `UTMALDG` variant of `war`). Cost $1.44.
- Checked on `fa_fwd` only. `fa_fwd_causal` and `fa_fwd_perf` have the same groups (1,804 and
  11,328 pairs), but their SASS is not checked.

### CUTLASS ex77 FMHA: `correction_empty`, `examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp`
- **When it runs:** `correction_empty` runs when a KV length is 0
  (`kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp:492`). The example reaches it with
  `--varlen --varlen-k=…:0:…` (`77_blackwell_fmha.cu:226-230`).
- **What it does:** it zeroes the epilogue buffer in two halves.
  - Stage 0: `copy(tiled_copy, tOrO, tOgO(_,_,_,_0{}))` `:1208`, then
    `pipeline_epi.producer_commit` `:1224`, **with no `fence_view_async_shared()` in between**.
  - Stage 1: `copy(…_1{})` `:1227`, then `fence_view_async_shared()` `:1228`, and again `:1244`
    before the commit `:1245`.
  - The normal path also fences before its commits (`:883`).
- **The PTX agrees.** `.loc … 1208` is at PTX line 98787 and the `mbarrier.arrive` of `:1224` at
  99238. The first `fence.proxy.async.shared::cta` (from `:1228`) is at 99321, after the arrive.
- **Nothing else orders it.**
  - `PipelineAsync<2>`'s `producer_commit` is a plain mbarrier arrive
    (`include/cutlass/pipeline/sm90_pipeline.hpp:1211-1213`), and `consumer_wait` only waits
    (`:1173-1175` → `:1246-1251`). *(Line numbers corrected 2026-12-07 in the bug-candidates study.)*
  - The epilogue waits (`sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp:199`) and issues the TMA
    store of stage 0 (`:203`) with no fence.
  - The named barrier at `:223` comes after the stores.
- **Checker:** 66,560 relaxed pairs, `w->async-r`, layer `sync`, over 32 entries (16 with the
  individual tile scheduler, 16 with the persistent one).
- **Candidate:** an empty KV sequence could store stale shared memory instead of zeros.
  - The fenced stage 1 suggests an oversight, but that is an inference.
  - A search of NVIDIA/cutlass for `correction_empty` and for `fmha fence_view_async_shared` found
    no GitHub issue.
- **Hardware data for this shape** (store -> mbarrier hand-off -> TMA store, the `mpx` family) is an
  H100-only calibration probe: weak under stress, clean or nearly clean when quiet
  (`tma-litmus/results/2026-11-27-p4-mpx-probe.md:21-27,43`). This kernel is sm_100a.
- **Stress test on B200 (2026-12-03, `results/stress-ex77-empty.md`): a valid null.** The upstream
  kernel built as the example builds it (fp16, d=128, varlen); SASS: 64 zero `ST.E`, then the arrive,
  no `FENCE.VIEW.ASYNC.S` between (a one-fence `fenced` build is the control). Two jobs on two GPUs
  (`GPU-edea2da8…`, `GPU-06880d2e…`), the tightest window upstream allows (null LSE pointer):
  **0 stale rows in 122,880,000 unfenced hand-offs** (individual scheduler; ≤ 2.4e-8 per hand-off,
  95 %) and **0 in 7,372,800** (persistent; ≤ 4.1e-7; every hand-off had a non-zero stale tile).
  All gates passed: `none == fenced` bitwise, the example's verify, 33/33 injected stale rows caught
  per arm and job. The PTX model still requires the fence; B200 did not show the race. Cost $2.69.
- **False positives on the same stores:** they also reach the next tile's `tcgen05.mma` (90,112
  pairs) and TMA loads (40,960). See `checker-triage.md` A1/A3/A4: the storage is disjoint in
  persistent kernels, and there is one tile per CTA otherwise.

### CUTLASS ex52 (#3721): `sm90_mma_multistage_gmma_ss_warpspecialized.hpp`
- **Entries:** 6 of 15 (`GemmGather` and `GemmUniversal` instantiations), 1,056 relaxed pairs each.
- **Zero-fill route:**
  1. `clear(tAsA…)` `:274` (generic `st.u16`, PTX 2759);
  2. `producer_commit(…, cpasync_barrier_arrive)` `:291`/`:310` (`cp.async.mbarrier.arrive`, which
     has no release semantics; PTX 8177/8530);
  3. consumer wait `:410`/`:411`;
  4. `wgmma` `:421` (PTX 831).
  - Layer `sync`, tagged W1-marked.
- **Known issue, text level only.**
  - #3721 is open (filed 2026-10-08), and the file is unchanged since v4.3.5, so no fix exists.
  - Its litmus twin, `mbar_ref_st` ("also #3721's `clear()` path",
    `tma-litmus/docs/test-catalog.md:1128-1130`), was never stale in its six cells
    (`tma-litmus/results/2026-12-02-p7-cpasync.md:120-124`). No hardware window is shown.
- **cp.async sources** (completion signalled by the mbarrier): Strict reports them `unfixable`;
  **model-only**.

### CUTLASS ex55 (`rs` mixed input): `sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp`
- **Route:** `ld.shared` of A -> empty-barrier arrive (`:939`, `:992`, `:1022` via
  `sm90_pipeline.hpp:648`) -> TMA reload.
- **SASS:** 0/16 loads pending at each arrive, because the RS wgmma operands are converted in
  registers first. **Model-only.**

### DeepGEMM `impls/sm90_fp8_gemm_1d2d.cuh` (stub `corpus/src/bughunt/deepgemm_sm90_fp8_1d2d.cu`)
- **`smem_sfa` route:** `scale_a_0/1 = ld_shared(smem_sfa[stage] + …)` `:301`/`:302` ->
  `warpgroup_wait` -> `empty_barrier_arrive()` `:323` (`:264`) -> producer TMA reload of
  `smem_sfa[stage]` `:195`.
  - The values are first used at `:331`, after the arrive. The comment at `:299` orders the reads
    only before `warpgroup_arrive`.
  - In the PTX the loads are pending at the arrive.
  - In the SASS, ptxas hoisted `FMUL scale_a * scale_b` above `WARPGROUP.DEPBAR` and the arrive,
    and the FMULs wait on the loads' scoreboards: 0/2 pending at every arrive.
  - **Model-only, fragile:** it is correct only because of ptxas's schedule.
- **`smem_sfb` groups are false positives** (disjoint):
  - the groups: `ld_shared(smem_sfb + …)` `:286`/`:289` -> TMA loads; `st_shared(smem_sfb + i, …)`
    `:247` -> wgmma `:313` (program order) and -> TMA loads;
  - `smem_sfb` (`:119`) is written only by the math threads, never by TMA, and lies after the
    A/B/SFA stages (`:115-119`);
  - wgmma reads A and B through descriptors.

### FlashAttention-3 (`a135446`, `hopper/`; details in `results/bughunt-fa3.md`)
- Built for sm_90a with `setup.py`'s flags: two one-kernel stubs (`corpus/src/bughunt/fa3_fwd_sm90.cu`),
  hdim 128 fp16 varlen with PackGQA (the default for varlen-q, `heuristics.h:11`), and the same with
  PagedKVNonTMA. CUTLASS at FA3's pinned submodule `7127592` (not v4.9.0). 22 s and 18 s, 4.3 GB peak.
- Every reading says `unfenced`. 31 tier-1 sources per kernel, no tier 2. **No new candidate.**
- **Known issue (#3009, an open PR, text level):** Q (PackGQA) and K/V (paged) arrive by `cp.async`
  and are published to the `wgmma` through `cp.async.mbarrier.arrive` with no proxy fence
  (`mainloop_fwd_sm90_tma_gmma_ws.hpp:840-843` -> `:1124` -> `:1169`; `:757-758`, `:771-772`). SASS:
  `LDGSTS` -> `ARRIVES.LDGSTSBAR` -> `TRYWAIT` -> `HGMMA`, no `FENCE.VIEW.ASYNC`. The hardware data
  (`mpa_ca`, H§3) never showed a stale tile after a completed wait, and its reader was a TMA store,
  not a `wgmma`: no window is shown.
- **Differential:** the PR's fix (a scratch build with `cp_async_wait<0>()` + `fence_view_async_shared()`
  before the arrive) has no `cp.async` finding; the unfixed kernel keeps 54 Relaxed findings.
- The other groups are false positives (dynamic named-barrier ids taken as wildcards; global stores;
  a separate scheduler slot).

### TileLang 0.1.14 #2634
- **`issue2634_sparse`** reproduces the known missing fence:
  - the in-place `B_s` writes (`:85`) reach `wgmma_sp` (`:112`, program order plus a barrier);
  - they also reach the TMA reload of `B_s` (`:59`).
- **`issue2634_dense`** (the fixed version) fences at `:95` and is Relaxed-clean. Strict flags 16
  tier-2 sources, which are model-only.

### TileLang 0.1.16 FlashAttention sm_90a
- `fa_fwd`, `fa_fwd_causal` and `fa_fwd_perf` are Relaxed-clean.
- Strict flags 4-8 sources (tier 2): the fence sits on the issuer side, after the barrier
  (`:222`/`:224`). This is the MT-only pattern of #3446.

## Bug-candidates study: verification status (2026-12-07)

The bug-candidates study took each candidate through an evidence ladder (`results/candidates-static.md`, `results/candidates-upstream.md`, frozen pre-registration `results/p11-prereg.md`, scores `results/candidates-score-*.md`). Report drafts are in `results/candidate-reports/`; **none is posted**: posting is done by hand.

| id | candidate | verdict | hardware (bug-candidates study) | draft |
|---|---|---|---|---|
| C1 | CUTLASS ex77 `correction_empty`, stage-0 zeros → TMA store without a fence | **spec-level** (under TN1) | none new; bug-hunt stress test: 0 of 1.3e8 hand-offs on B200 | `cutlass_ex77.md` (one issue with C1b) |
| C1b | CUTLASS ex77 `correction_empty`, stage 1 written before its `producer_acquire` (persistent scheduler) | **ordering bug by the PTX text** (no memory-model assumption: writes an unacquired stage) | bug-hunt stress test, retrospective: 0 of 7,113,600 windows (not pre-registered) | `cutlass_ex77.md` |
| C3 | ThunderKittens rotary `ldmatrix` → lane-0 arrive → TMA reload | **spec-level** (under TN1) | H100: #3529's kernel wrong in 4,662/4,662 launches (fenced 0); twin of rotary's shape stale in 1,135/1,135 launches only with an immediate reload under in-CTA stress, 0/14,689 quiet and 0/14,481 stressed with rotary's timing; no condition rotary can share | `tk_rotary.md` |
| C4 | FlashInfer general MSA decode family: operand stores → barrier → `tcgen05.mma`, no proxy fence | **spec-level** (under TC1), **calibrated null** | B200 ×2: 0 of 319,988 calls at each of 6 shapes (incl. the tp 2 serving geometry), bound 9.4e-6 per call; #6138's pre-fix kernel 389/69,988 (b128) in the same jobs | `flashinfer_general.md` (informational note) |
| C2 | TileLang 0.1.16 FA sm_100a | **withdrawn**: already reported (#3529, PR #3537) | #3529's reproducer kernel served as the H100 existence control | – |
| C5 | TileLang GEMM epilogue (#1850) | **withdrawn**: already reported (#4639, PR #5283); the `wait_group` side note is 0.1.9 only | – | – |
| C6 | DeepEP LL `meta_buffers` | **withdrawn**: file deleted on main | – | – |

- New in the bug-candidates study: the MLA forward mainloop has the same `correction_empty` code as C1/C1b (`sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp:1178-1239`); and in the FlashInfer general family the next QK MMA after `:1131`'s `__syncthreads` has no `tcgen05.fence::after_thread_sync` after the barrier (the pinned family has one, `:1877-1879`).
- Tool gap found: C1b is invisible to fencecut (`--async-generic` ignores N in `wait_group N`, `asyncgen.py:_first_waits`).

## Next

- **Stress tests on Runpod** for the three new candidates:
  - TileLang FA on B200: **done, a valid null** (above);
  - ThunderKittens rotary on H100: **done when quiet, a valid null** (above); the stressed condition was not achieved;
  - ex77 `correction_empty` on B200, with a zero-length KV batch: **done, a valid null** (above).
- **`sass_window.py`:** judge by scoreboard wait masks (`sasslib.decode_ctrl`) and handle loads
  that have no scoreboard. Then fold the SASS check into the checker as a tag.
- **Remaining hand checks:** ThunderKittens mamba2; the SASS of `fa_fwd_causal` and `fa_fwd_perf`.
