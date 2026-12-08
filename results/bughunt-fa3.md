# Bug hunt: FlashAttention-3 forward, sm_90a (2026-12-03)

The detailed rows behind the FA3 entries of `bughunt.md`, written and then reviewed.

**Update (same day).** The checker now credits a completing `cp.async` wait before a `cp.async.mbarrier.arrive` (`sync.cpasync_pending`: the arrive tracks no copy when every copy already landed at a `wait_all`/`wait_group 0`). With it, PR #3009's fix (scratch build, `cp_async_wait<0>` + `fence_view_async_shared()` before the arrive) has **no** `cp.async` finding, while the unfixed PackGQA kernel keeps 54 Relaxed findings from its `cpasync_mbar` source: the checker now tells the fixed version from the unfixed one (imprecision 3 below is resolved).
**Nothing here is confirmed, and nothing was run on a GPU.** Categories use the definitions in
`bughunt.md` and `checker-triage.md` (strict `candidate`: feasible route, same buffer, no fence on
the route, and for reads the SASS shows the load not waited for).

## Summary

| Target | Finding | Verdict |
|---|---|---|
| FA3 PackGQA + varlen, hdim 128 fp16 | `cp.async` Q -> `cpasync_barrier_arrive` + arrive on `barrier_Q` -> wait -> QK `wgmma`, no fence | **known issue**, text level: PR Dao-AILab/flash-attention#3009 (open, unmerged; "we have not seen wrong output") |
| FA3 PagedKVNonTMA + varlen | `cp.async` K/V (and Q) -> `producer_commit(cpasync_barrier_arrive)` -> `consumer_wait` -> `wgmma`, no fence | **known issue**, text level: the same PR names this path as "Not changed" |
| both | epilogue `stmatrix` to `sO` -> next tile's `wgmma` / TMA K, V | fp-infeasible at tier 1 (dynamic named-barrier id taken as a wildcard); with the ids fixed, tier 2 only (model-only) |
| both | `store_O` / `store_zero` generic stores; tile-scheduler `work_info_smem` reads and writes | fp-disjoint (global memory; a separate shared slot) |

No new candidate. The hardware data for the `cp.async` rows is the `mpa_ca` probe (H§3): after a
completed wait the tile was never stale without a fence, so neither row shows a hardware window.

## Build

- **Sources.** Dao-AILab/flash-attention `a135446e42dc6af8c8e9047d55ec7632dc09dfe9` (2026-12-01),
  `hopper/` only, in `third_party/flash-attention/`. CUTLASS at the commit that FA3's `csrc/cutlass`
  submodule pins at `a135446` (resolved through the GitHub contents API): `7127592069c2fe01b041e174ba4345ef9b279671`
  (2026-01-05, between v4.3.5 and v4.4.0; not v4.9.0). `include/` only, in `third_party/cutlass-fa3/`.
  The fetch steps are a new section of `scripts/fetch_third_party.sh` (`fetch_tarball_subset`).
- **Stub.** `corpus/src/bughunt/fa3_fwd_sm90.cu` includes `flash_fwd_launch_template.h` unchanged.
  No torch shim was needed. It instantiates `run_flash_fwd` directly at one point of `run_mha_fwd_`'s
  switch, so each PTX file has one entry:
  - `fa3_fwd_sm90_packgqa_varlen`: `run_flash_fwd<90,128,128,1,half,half, causal=0, local=0,
    softcap=0, Varlen=1, PagedKVNonTMA=0, AppendKV=0, HasQv=0, PackGQA=1, Split=0, V_colmajor=0>`.
    `heuristics.h:11` (`should_pack_gqa`) returns true for every varlen-q call, so this is the
    default varlen kernel. Tile 128 x 176, `MmaPV_is_RS`, `IntraWGOverlap`, 2 MMA warp groups,
    `VarlenDynamicPersistentTileScheduler`.
  - `fa3_fwd_sm90_pagedkv_varlen`: the same with `PagedKVNonTMA=1` (`flash_api.cpp:376-377` forces
    PackGQA for it). Tile 128 x 128.
- **Flags.** `hopper/setup.py:664-677` plus torch's `CUDAExtension` defaults
  (`-D__CUDA_NO_HALF*`, `--expt-relaxed-constexpr`):
  `corpus/build.py fa3_fwd_sm90_packgqa_varlen fa3_fwd_sm90_pagedkv_varlen` (the `fa3_targets()`
  helper, called from `bughunt_targets()`). The commits are recorded in `corpus/out/bughunt/meta.json`
  under `flash-attention` and `cutlass-fa3`.
- **Cost** (nvcc 13.5, under `scripts/heavy.sh` and a 6G cap): 21.8 s and 4.3 GB peak RSS for
  PackGQA; 18.4 s and 3.7 GB for paged. The PTX is 12,032 and 11,347 lines. The earlier estimate of 59 s per TU
  was for an upstream instantiation file, which builds about 16 kernels.
- **Check.** `fencecut check FILE --reading all --json …` takes 0.4 s and 0.2 s.

## Verdicts and tiers

| PTX | relaxed | strict | issuer | defensive | relaxed findings (pairs) | tier-1 sources | tier-2 sources |
|---|---|---|---|---|---|---|---|
| `fa3_fwd_sm90_packgqa_varlen` | unfenced | unfenced | unfenced | unfenced | 210 (1,522) | 31 | 0 |
| `fa3_fwd_sm90_pagedkv_varlen` | unfenced | unfenced | unfenced | unfenced | 96 (992) | 31 | 0 |

- Every finding is at CTA scope. Every Strict source is also a Relaxed source, so there is no tier 2.
- **Existing fences** (all classed `needed`):
  - PackGQA: PTX 2891 (`mainloop_fwd_sm90_tma_gmma_ws.hpp:975`, `clear_V_tail`) and 6962
    (`epilogue_fwd.hpp:343`).
  - Paged: PTX 5757 (`epilogue_fwd.hpp:343`).
  - In the SASS (ptxas 13.5), ptxas adds `FENCE.VIEW.ASYNC.S` only after the `mbarrier.init`s in the
    prologue (6 and 5). None sits on a hand-off below.

## Rows

Paths are under `third_party/flash-attention/hopper/`. `M` = `mainloop_fwd_sm90_tma_gmma_ws.hpp`,
`E` = `epilogue_fwd.hpp`, `K` = `flash_fwd_kernel_sm90.h`. Shared-memory offsets come from the
PackGQA SASS:
- `smem_v` is at 0x0 (2 stages of 0xB000);
- `smem_q` is at 0x16400 (the `LDGSTS` destinations and the QK `HGMMA` descriptor);
- `smem_k` is at 0x1E400;
- the barriers start at 0x34800 (`barrier_Q` at 0x34800, K full at 0x34830);
- `work_info_smem` is at 0x348D0.

### A. PackGQA Q by `cp.async` -> `wgmma` (PackGQA: 38 findings, 38 pairs; paged: part of row B)
- **Route.**
  1. The producer warp group syncs on `QueryEmpty` (`M:836`).
  2. `PackGQAManager::load_Q` (`M:840`) issues `cp.async.cg` with zero-fill (`pack_gqa.h:118`,
     `SM80_CP_ASYNC_CACHEGLOBAL_ZFILL`). Rows past `seqlen_q` are not written (`pack_gqa.h:120`).
  3. `cpasync_barrier_arrive(barrier_Q)` (`M:842`) is `cp.async.mbarrier.arrive` without
     `.noinc`, so the phase cannot complete before the copies land.
  4. Then `barrier_Q.arrive()` (`M:843`); the barrier count is `NumProducerThreads` (`K:211`).
  5. The MMA warp groups run `barrier_Q.wait` (`M:1124`), then `consumer_wait(pipeline_k)`
     (`M:1168`), then the QK `wgmma` (`M:1169`, and `M:1207` in the loop).
  - The checker's witness reaches the `wgmma` through the unresolved `[mbar]` hub (the
    `pipeline_k` wait, PTX 1078) instead of `barrier_Q`'s wait (PTX 1057). The source route above
    is the real one.
- **No fence on the route.**
  - In the source, the only fence near Q is on the AppendKV rotary path (`M:1150`), which is not
    instantiated.
  - In the SASS (PackGQA):
    - the producer runs `LDGSTS.E.BYPASS.LTC128B.128 [R0+0x16400..]` @0xaed0-0xb2e0, then
      `ARRIVES.LDGSTSBAR.64.TRANSCNT [UR4+0x34800]` @0xb370, then `SYNCS.ARRIVE.TRANS64.A1T0`
      @0xb410 (`M:843`);
    - the consumer runs `SYNCS.PHASECHK.TRANS64.TRYWAIT [UR6+0x34800]` @0x1290 (`M:1124`), then
      the K wait @0x1340/0x1360, then `WARPGROUP.ARRIVE` @0x1390, then `HGMMA.64x176x16` @0x14a0
      (descriptor base 0x16400);
    - there is no `FENCE.VIEW.ASYNC` in between.
- **Same buffer:** `sQ` is written by the copies and read by the QK `wgmma`. The 22 PV targets
  (`M:1212`, `M:1270`) read `smem_v` and are disjoint.
- **Known issue:** Dao-AILab/flash-attention **#3009**, "[Hopper] PackGQA fwd: fence the cp.async
  Q/Qv writes before the wgmma reads them".
  - It is a PR, open and unmerged, opened 2026-10-16 and last updated 2026-10-18. It cites
    CUTLASS #3721 as the same pattern.
  - Its fix is `cute::cp_async_wait<0>()` + `fence_view_async_shared()` before the arrive.
  - It says: "found by reading FA3's PTX against the ISA; we have not seen wrong output".
  - `a135446` is later than the PR and has no fence at `M:840-843`.
- **Model and hardware.**
  - The model does not credit `cp.async` completion. The checker tags the source `cpasync_mbar`,
    triage `model-only`, and Strict reports it `unfixable`. This is the same handling as ex52's
    `cp.async` sources in `bughunt.md`.
  - Under the draft extension P4-CA (H§3), a fence is required after the completing wait. FA3 has
    none, so the finding stands at text level.
  - The hardware probe `mpa_ca` (H§3) was never stale after a completed wait. Its reader was a TMA
    store, not a `wgmma`. So no hardware window is shown.
- **Category: known-issue** (text level).

### B. PagedKVNonTMA K and V (and Q) by `cp.async` -> `wgmma` (paged: 32 findings, 160 pairs)
- **The 5 sources** (`ARRIVES.LDGSTSBAR` in the SASS, each followed by `SYNCS.ARRIVE.TRANS64.A1T0`):
  - Q: `M:842`;
  - K: `PagedKVManager::load_K` `M:757` -> `producer_commit(…, cpasync_barrier_arrive)` `M:758`,
    from `M:815` and `M:878`;
  - V: `load_V` `M:771` -> `M:772`, from `M:881` and `M:892`.
  - `PipelineAsync::producer_commit` with an arrive op is the user op plus a plain arrive
    (`cutlass-fa3 …/sm90_pipeline.hpp:1119-1123`), the same form as #3721.
- **Route:** `consumer_wait` (`M:1082-1083`, via `M:1168`/`:1205`/`:1210`/`:1269`), then QK
  (`M:1169`, `M:1207`) and PV (`M:1212`, `M:1270`). The SASS has no fence between the `TRYWAIT` on
  the K full barrier (0x28830) and `HGMMA` @0x1560, or on V (0x28850) @0x3930 and @0x5460.
- **Out-of-bounds rows.**
  - V's are zero-filled by the `cp.async` itself (`paged_kv.h:264-276`).
  - K's are left stale on purpose ("we'll mask out the scores anyway", `paged_kv.h:242`).
  - No generic `clear()` is involved, so there is no #3721-style zero-fill source.
- **Category: known-issue** (text level). PR #3009's "Not changed" paragraph names this path:
  "the paged non-TMA K/V loads … publish to the `wgmma` in the same way". The model and hardware
  notes of row A apply. Cross pairs (a Q copy to the PV `wgmma`, a V copy to the QK `wgmma`) are
  disjoint.

### C. `cp.async` Q -> TMA K/V loads (PackGQA: 16 findings, 16 pairs)
- **fp-disjoint.** `smem_q` (0x16400-0x1E3FF) and `smem_k`/`smem_v` are separate members of
  `TensorStorage` (`M:308-313`).
- The witness also crosses the `[mbar]` hub from `barrier_Q`'s arrive (`M:843`) to `pipeline_k`'s
  empty wait (`M:750`), two different mbarriers.

### D. Epilogue `stmatrix` to `sO` -> next tile's `wgmma` and TMA K/V
- **Size:** PackGQA has 38 + 16 findings (304 + 128 pairs); paged has 32 findings (256 pairs).
- **Sources:** `cute::copy(smem_tiled_copy_O, …, taccOsO)` (`E:258`, 8 `stmatrix`).
- **Layout.**
  - `sO` lines up with the start of `smem_v` (the union, `K:96-110`). It is 0x8000 bytes, inside V
    stage 0 (0xB000).
  - The QK `wgmma` (sQ, sK) and the K loads are disjoint from it.
  - The PV `wgmma` reads stage 0 only after the producer reloads it:
    - TMA V (`M:767`) in PackGQA;
    - `cp.async` V, zero-filled, in paged;
    - either way after `barrier_O.wait` (`M:857`).
- **The real route is fenced:**
  1. `stmatrix` (`E:258`);
  2. `named_barrier_sync(EpilogueBarrier)` (`E:264`, bar 1, MMA threads only);
  3. the `sO` reads (`E:341`);
  4. `fence_view_async_shared()` (`E:343`, PTX 6962 / 5757; SASS @0x8280);
  5. `barrier_O.arrive` (`E:346`, by every MMA thread; the count is `NumMmaThreads`, `K:215`);
  6. the producer's `barrier_O.wait` (`M:857`);
  7. `load_V`.
- **Why Relaxed flags it** (tier 1): every unfenced witness passes through PTX 3047,
  `warp_scheduler_barrier_sync` (`M:924`).
  - Its id is `8 + warp_group_idx` (PTX 3039: `add.s32 %r955, %r553, 8`), which is 9 or 10 at run
    time. The arrive at `M:936` (PTX 4310) uses `11 - wg`.
  - The checker joins this dynamic-id `bar.sync` to the hubs of bars 1 (`EpilogueBarrier`),
    5 (scheduler) and 8 (`QueryEmpty`). Those joins never happen.
- **Experiment** (scratch copies only):
  - With those two ids replaced by the literal 9 (`bar.sync 9`, `bar.arrive 9`), the `stmatrix`
    sources leave Relaxed in both kernels. They become Strict-only (tier 2).
  - PackGQA: 194 relaxed findings, 8 tier-2 sources. Paged: 96 relaxed findings, with the
    `w->async-r sync` pairs down from 320 to 64.
- **Category: fp-infeasible** at tier 1: the only unfenced routes need a named-barrier join that
  cannot happen.
- **The tier 2 that remains:** the fence (`E:343`) follows the intermediate `bar.sync` (`E:264`).
  That barrier hands off only to other MMA threads, and each of them fences before its own
  `barrier_O.arrive`, which is the only hand-off to an async issuer that touches `sO`'s bytes.
  It is **model-only**: a Strict-only placement deviation, not a missing fence.

### E. `store_O` / `store_zero` generic stores -> `wgmma` (po) and -> TMA K/V (sync)
- **Size:** PackGQA has 38 findings (608 pairs) and 16 findings (256 pairs); paged has 32 findings
  (512 pairs).
- **Sources:** 16 `st.v2.u64` at `pack_gqa.h:193`. Half come from `E:362` (the PackGQA `store_O`,
  `K:444`), half from `E:477` (`store_zero` for empty tiles, `K:448`).
- **fp-disjoint.**
  - The pointer is `make_gmem_ptr(o_ptr)` (`pack_gqa.h:187`) into `params.ptr_O`, which is global
    memory.
  - The stores are generic (`ST.E.128` in SASS) only because `o_ptr` passes through `__shfl_sync`
    (`pack_gqa.h:185`), so the address analysis tags them `generic, maybe`.
  - Global and shared are separate problems (H§4.6).

### F. Tile-scheduler `work_info_smem` -> TMA K/V and -> `wgmma`
- **Size:** PackGQA has `r->async-w` po and sync groups of 16 findings and 32 pairs each,
  `w->async-w` po with 16 findings and 32 pairs, and 76 of row D's `w->async-r sync` pairs. Paged
  has 64 pairs of its `w->async-r sync` group.
- **Sources:**
  - `ld.shared.v4` at `tile_scheduler.hpp:807` (consumer `get_next_work`);
  - `st.shared.v4` at `:767` and `:801` (producer warp 0).
- **Hand-offs:** `StreamkBarrier0` and `StreamkBarrier1`, bars 4 and 5 (`:803`, `:806`, `:808`).
- **fp-disjoint.** `work_info_smem` is `smem_scheduler` in `PipelineStorage` (`K:114`), outside
  `tensors`. In SASS it is `LDS.128 [UR4+0x348d0]`, while every TMA and `wgmma` operand lies below
  0x34800.
- **SASS of the reads** (`sasslib.decode_ctrl`):
  - at @0x980 -> `BAR.ARV 0x4` @0x9a0, @0x9450 -> @0x9460, @0xd390 -> @0xd3a0 and
    @0x7410 -> @0x7420, the `LDS.128` sets a scoreboard and the `BAR.ARV` waits on none;
  - so the read is pending at the release, but on a different buffer from every async sink;
  - the PTX `po` witnesses (PTX 7242/9022 -> TMA) also start in producer warps 1-3, which never
    issue TMA (`should_load_KV`, `M:805`).

## Group table (hand categories)

| Kernel | Row | cls / layer | Findings | Pairs | Category |
|---|---|---|---|---|---|
| packgqa | A | w->async-r / relaxed (`cpasync_mbar`) | 38 | 38 | known-issue (#3009; text level) |
| packgqa | C | w->async-w / relaxed (`cpasync_mbar`) | 16 | 16 | fp-disjoint |
| packgqa | D | w->async-r / sync (`stmatrix`) | 38 | 304 | fp-infeasible (wildcard bar id); tier 2 model-only once fixed |
| packgqa | D | w->async-w / sync (`stmatrix`) | 16 | 128 | fp-infeasible (same) |
| packgqa | E | w->async-r / po (generic global stores) | 38 | 608 | fp-disjoint |
| packgqa | E | w->async-w / sync (same) | 16 | 256 | fp-disjoint |
| packgqa | F | r->async-w / po, r->async-w / sync | 32 | 64 | fp-disjoint |
| packgqa | F | w->async-w / po; w->async-r / sync (part of D's group) | 16 (+0) | 32 + 76 | fp-disjoint |
| paged | B | w->async-r / relaxed (`cpasync_mbar`, Q+K+V) | 32 | 160 | known-issue (#3009 "Not changed"; text level) |
| paged | D | w->async-r / sync (`stmatrix`) | 32 | 256 | fp-infeasible; tier 2 model-only once fixed |
| paged | E | w->async-r / po | 32 | 512 | fp-disjoint |
| paged | F | w->async-r / sync (part of D's group) | (0) | 64 | fp-disjoint |

The pairs add up to the checker's totals: PackGQA 1,522 and paged 992. Rows D and F share
findings, because one finding merges the sources of one target. Categories: candidate 0,
known-issue 2 rows (one site per kernel), fp-infeasible 1 site, fp-disjoint 3 sites, model-only 0
at tier 1.

## Checker imprecisions found

1. **Dynamic named-barrier ids are wildcards.** FA3's warp-scheduler barriers
   (`8 + warp_group_idx`) join every bar hub, which makes 688 spurious tier-1 pairs here (row D).
   A value-set for `add %r, %wg, 8` with `wg ∈ {1, 2}`, or at least "never a constant id used
   elsewhere", would remove them.
2. **The `[mbar]` hub joins different mbarriers** (known item). Here it joins `barrier_Q`'s arrive
   with `pipeline_k`'s empty wait (rows A and C).
3. **`cp.async.wait_all` is not credited as completion.**
   - PR #3009's fix was tested in a scratch copy of `hopper/` with its two lines applied after
     `M:840`, built to PTX (26.4 s, 4.3 GB).
   - The fix is `cp.async.wait_all; fence.proxy.async.shared::cta` before the arrive. The checker
     still reports the `cpasync_mbar` source (38 findings) and Strict `unfixable`, while the new
     fence (PTX 8277) is classed `needed`.
   - Under P4-CA the fix should count: the fence follows the copying thread's own completion wait.
   - So fencecut cannot tell #3009's fixed version from the unfixed one.
4. Generic stores through a shuffled pointer (row E) are `maybe` shared. A `make_gmem_ptr` origin
   is not visible in PTX, so nothing to fix cheaply.

## Next

- If the stress-test budget allows, the shape of rows A and B is the `mpa_ca` family with a
  `wgmma` reader, which was never run. H§3 suggests it will be clean once the wait completes.
- Counting #3009 in `bughunt.md`: it is an open PR, not an issue.
