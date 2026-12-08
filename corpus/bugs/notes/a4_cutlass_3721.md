# A4 `a4_cutlass_3721`: CUTLASS #3721, SM90 `cp.async` + GMMA mainloop (development)

**Links.** Issue NVIDIA/cutlass#3721 (open, filed 2026-10-08); fix PR NVIDIA/cutlass#3724 (open, one
commit `a118ce62e84ddc49ce24cbc5a35f2857b2b71ecc`, "SM90 cp.async + GMMA: fence async proxy before
wgmma reads smem"; saved as `patches/a4_cutlass_3721_pr3724.patch`, applies to v4.9.0 with no offset).
Before = CUTLASS v4.9.0 `0383f97e16189dd5872503395e2f9be7dcf26c3f` (the `third_party/cutlass` checkout).

**The bug.**
- The `KernelCpAsyncWarpSpecialized` mainloop (`C52` = `include/cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp`)
  writes its operand stages with non-bulk `cp.async` (generic proxy) and, for the residue K tile,
  with `clear()` zero-fill stores.
- It publishes each stage with `producer_commit(…, cpasync_barrier_arrive)`; the consumer waits and
  issues `wgmma`, which reads through the async proxy. There is no `fence.proxy.async` on the path.
- The PTX text (§9.7.17.7.1) requires one. The issue says it was not run on hardware; the CPSC 521
  probes through this exact hand-off (`mbar_ref_st`, `mpa_ca`) never showed a window.

## Sites (user file C52; entries whose name contains `MainloopSm90CpAsyncGmmaWarpSpecialized`)

ex52 has 15 entries: 3 `GemmGather` + 3 `GemmUniversal` with this mainloop (the 6 flagged in P3), 3
`GemmUniversal` with the TMA mainloop (`GemmOpt`), and 6 helper kernels. The entry filter keeps the 6.

| Role | Code | before | after |
|---|---|---|---|
| `cpasync_wgmma` source | `cp.async.mbarrier.arrive` (`barrier.h:823`) of `producer_commit(…, cpasync_barrier_arrive)`: the checker's `cpasync_mbar` source sits on it; the copies themselves are `copy_if` at :271/:281 (stage 0) and :305/:306 | 291, 310 | 291, 310 |
| `zfill_wgmma` source | `clear(tAsA/tBsB(…))`: generic `st.u16` through a `cvta.shared` pointer (`cute/algorithm/fill.hpp:73`) | 274, 284 | 274, 284 |
| release (both) | `producer_commit` = `cp.async.mbarrier.arrive` + `mbarrier.arrive` (`sm90_pipeline.hpp:1140`, `:1213`) | 291, 310 | 291, 310 |
| acquire | `consumer_try_wait` / `consumer_wait` | 410/411, 459/460 | 410/411, 463/464 |
| fence | `fence_view_async_shared()` | — | 413, (440), 466 |
| sink | `cute::gemm` → `wgmma.mma_async` (`cute/arch/mma_sm90_gmma.hpp`) | 421, (443), 467 | 423, (447), 473 |

(:443/:447 is the `K_PIPE_MMAS > 1` prologue loop: ex52 has `K_PIPE_MMAS = 1`, so it compiles to
nothing — the real PTX has two `wgmma.fence` per entry. The matcher keeps it for safety.)
The Strict handoff target of the zero-fill site is the `cp.async.mbarrier.arrive` (the model shows
the checker takes it as the first release), so the release matcher accepts both arrive opcodes.

## Other shared-memory accesses and hand-offs in the same kernels

- **Prologue:** `mbarrier.init` of the full/empty rings, `fence.mbarrier_init`, `__syncthreads`
  (`gather_gemm.hpp:338` / `sm90_gemm_warpspecialized.hpp`). No data access.
- **Producer:** `producer_acquire` (empty wait), the copies / zero fill, the commit; `load_tail` waits
  on the empty barriers. Its stores are the two sources above; nothing else.
- **Consumer:** only `wgmma` reads; `consumer_release` (:475, :498; `mapa` + cluster arrive on the
  empty barrier) hands the stage back to the producer. wgmma (async read) → release → `cp.async`
  overwrite is async → generic: not a checker class.
- **Epilogue:** `EpilogueGatherScatter` / `DefaultEpilogue` through `Sm90TmaWarpSpecializedAdapter`:
  registers → global memory, no shared memory, no producer load.
- **Hub join:** the checker's one `[mbar]` hub joins the full and empty barriers (known imprecision):
  every mbarrier wait is a potential acquire for every arrive. In this kernel it adds no route to a
  wgmma that bypasses the consumer's waits, so it does not change the site cells.
- The `GemmOpt` TMA entries and the helper kernels are not touched by the patch (it edits only the
  multistage ss/rs collectives) and are excluded by the entry filter.
- **The rs collective** (`sm90_mma_multistage_gmma_rs_warpspecialized.hpp`), which the PR also fixes,
  is **not** in ex52: all operands are `half_t` with A row-major/col-major as in the three modes, so
  `is_use_rmem_A` is false (2-byte inputs) and the builder picks the ss collective. The real ex52 PTX
  `.file` table lists only the ss file.

## The fix and its readings

PR #3724: `fence_view_async_shared()` after each `consumer_wait`, in every consumer thread, before
`warpgroup_arrive` / `wgmma` (consumer side: the issuer fences after its acquire).
- **Relaxed (M★):** the fence lies on every route from the wait to the wgmma → clean.
- **Issuer (MI):** the issuing threads fence after their acquire → clean.
- **Strict (MT):** still U. The zero-fill writers never fence before their hand-off (handoff at the
  :291 arrive); the `cp.async` source is `unfixable` under adapted MT whatever the fences (the
  mbarrier form has no fence point in the copying thread after its own completion observation,
  `readings.py` rule 3).
- `fix_satisfies = {after: (relaxed, issuer)}`, as the advisor predicted.

## Predicted cells (from the model)

| Site | Version | R | S | I | D |
|---|---|---|---|---|---|
| cpasync_wgmma | before | U | U (unfixable) | U | U |
| cpasync_wgmma | after | c | U (unfixable) | c | U |
| zfill_wgmma | before | U | U (handoff at :291) | U | U |
| zfill_wgmma | after | c | U (handoff at :291) | c | U |

- **Changed set:** every Relaxed and Issuer finding of the model disappears (4 + 6), all inside the
  site cells; Strict is unchanged (handoff + unfixable). `changed = ()`.
- **Background** (model): Strict 2 (the site findings themselves, present in both).
- On the real build expect the same per flagged entry; the method should be **ordinal** (the patch
  adds only fences).

## Model

`tests/bugmodels/a4_cutlass_3721.{before,after}.ptx`: one entry
`ex52_GemmGather_MainloopSm90CpAsyncGmmaWarpSpecialized`, a producer and a consumer warp group, a
2-stage full/empty ring; stage 0 with the residue branch (cp.async or zero-fill), the mainloop, the
first-tile and mainloop wgmma, consumer_release, mma_tail. Deviations: plain `mbarrier.arrive` for
`consumer_release` (the real one is `mapa` + `.shared::cluster`; only the WAR direction uses it, which
is not checked); one instruction stands for each unrolled group.

## Build

`fetch()` copies `include/`, `tools/util/include/`, `examples/common/`, `examples/52_…/` from
`third_party/cutlass` (checked to be at `0383f97`; else codeload). `build()` runs corpus/build.py's
ex52 flags from the stage, relative paths, fixed output name `ex52.sm_90a.ptx`.

2026-12-06: both versions built in 42 s total (about 21 s each) under the 6G cap: before 110,730
lines, after 110,817 lines, 15 entries each; the after has 12 more `fence.proxy.async` (2 per flagged
entry × 6). `gate`: sm_90a ok, method ordinal, site lines found.

## Risks

- `K_PIPE_MMAS`/stage count are deduced by the builder; if another instantiation had a prologue loop,
  :443/:447 would be live (already in the matcher).
- The cp.async site is "model-only" in P3's triage (the hardware data shows no window); the record
  still scores it, because the PR's own text names both the copies and `clear()`.
