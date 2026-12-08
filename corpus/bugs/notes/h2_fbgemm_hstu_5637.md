# H2 `h2_fbgemm_hstu_5637`: FBGEMM PR #5637, HSTU FP8 V transpose without a proxy fence (held-out)

**Links.** pytorch/FBGEMM PR #5637 (unmerged), one line, saved as `patches/h2_fbgemm_hstu_5637.patch`
(applies to `3c4ae35` cleanly, checked with `patch --dry-run` on the fetched tree). The same line is
upstream inside `43791a0ade113a0ad5530c2a4948870dd0f7e417` ("Add several features for HSTU (#4998)"),
which also restructures the pipeline, so the corpus's after is our patch of `3c4ae35`, not that commit.
Before = FBGEMM `3c4ae35dab80e99a3d24d0a91e58fca7da15d1db` (the clang-format commit whose blob
`5e0f680e5d` is the patch's base), with the `external/cutlass` submodule pin
`jwfromm/cutlass@2f83c10b861c1215c029709bd1d1f9214f997adf` (from `git ls-tree` on a
`--filter=tree:0 --no-checkout` clone; `.gitmodules` points at jwfromm/cutlass, branch FBGEMM).

**The bug.**
- In the FP8 forward kernel (`compute_attn_ws_fp8`), the MMA warp groups need V transposed (FP8
  wgmma takes B K-major only). The producer warp group does the transpose in shared memory.
- `do_transpose_V` (`M` = `hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`, :626-639) reads a V stage
  with `ldmatrix` (M:72), writes `sVt` with `stmatrix` (M:84), then runs
  `NamedBarrier::sync(ProducerWG)` (:636).
- The caller then commits `pipeline_vt` (`PipelineAsync`: `mbarrier.arrive`) and releases `pipeline_v`.
- Two orderings are missing a `fence.proxy.async`:
  - **RAW:** the generic `stmatrix` must be ordered before the PV wgmma that reads `sVt` through the
    async proxy.
  - **WAR:** the generic `ldmatrix` of `sV` must be ordered before the TMA load that refills that V
    stage after `consumer_release`.
- The PR adds `cutlass::arch::fence_view_async_shared()` before the `NamedBarrier::sync`. That point
  is after both accesses, in every producer thread, so the one line closes both sites.

## Instantiation

`generate_kernels.py` writes one `.cu` per configuration. The corpus uses
`hstu_fwd_hdim128_e4m3_sm90.cu` (`run_hstu_fwd_<90, float_e4m3_t, 128, false×6>`: no rab, no mask),
as `corpus/bugs/src/h2_fbgemm_hstu_5637_fwd_fp8.cu`.
- Tile: `{128, 128, 12 warps}`, `kStages` 2.
- Non-causal, so the `else` branch of `load_fp8` and `Delay_V_release = false` in `mma_fp8`.
- The site lines below are those of this branch. The causal branch (:765/:803/:843) is not
  instantiated.

## Sites (entries whose name contains `compute_attn_ws_fp8`)

```
M:626  auto do_transpose_V = [&](int stage) {
M:631      smem_transpose_V(sV_divide(..stage), sVt_divide(..stage));   // M:72 ldmatrix sV, M:84 stmatrix sVt
  after: M:636 cutlass::arch::fence_view_async_shared();
M:636    NamedBarrier::sync(NumThreadsPerWarpGroup, ProducerWG);           // after: M:637
M:639  };
...  (non-causal branch of load_fp8)
M:861  TMA V (first block)          M:873 V wait  M:874 do_transpose_V  M:875 vt commit  M:876 V release
M:904  TMA V (extra iteration)      M:912 V wait  M:913 do_transpose_V  M:914 vt commit  M:915 V release
M:943  TMA V (main loop)            M:951 V wait  M:952 vt acquire  M:953 transpose  M:954 commit  M:955 release
...  (mma_fp8, MMA warp groups)
M:1548 vt wait  M:1549 PV wgmma;  M:1684 / M:1686;  M:1817 / M:1821    (PV: B = sVt; A = P in registers)
```

All M lines ≥ 636 move by +1 in the after.

| Site | Source | Release | Sink |
|---|---|---|---|
| `transpose_raw` | `stmatrix` M:84 | `bar.sync` M:636-638 or the vt commit `mbarrier.arrive` (875/914/954) | PV `wgmma` 1549/1686/1821 |
| `transpose_war` | `ldmatrix` M:72 | `bar.sync` M:636-638 or the V release `mbarrier.arrive` (876/915/955) | TMA V: the `copy(...)` statements 861-866, 904-909, 943-948 |

The TMA sink matcher takes each `copy(` statement's whole line span, because the inlined frame of a
multi-line call may carry any of its lines. The real build has not been compiled (held out), so the
exact `.loc` is unknown.

## Other shared-memory accesses and hand-offs

- **Producer:**
  - TMA K (M:718, :887, :926), Rab (`Has_rab` = false: not instantiated), Q (M:852, `barrier_Q`).
  - The `QueryEmpty` `bar.sync` (M:736) with the MMA warp groups' `bar.arrive` (M:1052 in
    `mma_init`, :1830).
  - The `barrier_O` wait (M:871).
- **MMA warp groups:**
  - QK wgmma (SS: sQ, sK) at M:1457/1640/1771.
  - `barrier_O.arrive` (M:1466) after the last warp's `tma_store_wait`.
  - The K/vt releases.
  - The warp-scheduler named barriers (dynamic ids; not modelled, as in A5).
- **Epilogue `store_fp8`** (E = `epilogue_fwd_sm90_tma.hpp`):
  - `ValueEmpty` `bar.sync` (E:176), then the register → `sO` copy (E:177). `sO` is in a union with
    `smem_v_out` = `sVt`.
  - `fence_view_async_shared()` (E:178), the `EpilogueBarrier` `bar.sync` (E:187).
  - `write_tiled` (`utils.h:400`): `ld.shared` of sO and generic `st.global` (no TMA store).
- **Background in both versions (model):**
  - Relaxed 7 findings: the epilogue's `ld.shared` sO (utils.h:400) → the next tile's TMA loads,
    through `barrier_O` and the `[mbar]` hub. These are r→async-w and may-alias: sO aliases sVt,
    not sV/sK/sQ, so they are false positives.
  - Strict 2: handoffs of the same reads at `barrier_O.arrive` (M:1466) and the K release (M:1472).
  - Issuer: the rest.
  - The PR does not touch any of these.

## The fix and its readings

The fence sits in every producer thread after its own `ldmatrix`/`stmatrix` and before the
`bar.sync`, i.e. on the **writer** side, before the hand-off (for WAR the "writer" is the reader).
- **Relaxed:** the fence is on every route from the transpose to the PV wgmma and to the TMA
  reloads → clean.
- **Strict:** the writers fence before their release → clean (both sites).
- **Issuer:**
  - The PV wgmma issuers do not fence after `consumer_wait(pipeline_vt)`.
  - The TMA issuer (the elected producer thread) fences only before its `bar.sync`, not after
    `producer_acquire`.
  - Both sites stay U.
- `fix_satisfies = {after: (relaxed, strict)}`, as the plan's prediction.

## Predicted cells (from the models; my reasoning agrees: 16/16)

| Site | Version | R | S | I | D |
|---|---|---|---|---|---|
| transpose_raw | before | U | U (handoff at the `bar.sync` M:636) | U | U |
| transpose_raw | after | c | c | U | U |
| transpose_war | before | U | U (handoff at M:636) | U | U |
| transpose_war | after | c | c | U | U |

**Method:** ordinal (the patch adds only a fence).

**Changed set:** every model change outside the site cells is listed in `changed`:
- Relaxed, disappears: the transpose → TMA K (718/887/926) and Q (852) loads, and `stmatrix` → QK
  wgmma (1457/1640/1771). These are may-alias pairs (different buffers), now behind the fence.
- Issuer, disappears: findings at the K/Q TMA loads whose source set includes the transpose. The
  elected thread's own fence now precedes them. The epilogue sources keep their findings at these
  targets.

## Model

`tests/bugmodels/h2_fbgemm_hstu_5637.{before,after}.ptx` (sm_90a; 439/450 lines, above the 150-line
guide, like the other CUTLASS-family models). One entry,
`hstu_flash_compute_attn_ws_fp8_hdim128_e4m3`:
- The producer warp group: first block, the one extra iteration, the main loop, inside a persistent
  tile loop.
- Two MMA warp groups: first block, extra iteration, main loop, epilogue.
- Generated by `/tmp/claude-1000/s/807847002317/scratchpad/agentD/h2/gen/gen.py` from one template.
  The after is the template with the fence and the +1 shift.
- Deviations:
  - A plain `mbarrier.arrive` for `consumer_release`. The real one is a cluster arrive (`mapa`), but
    the cluster size here is 1.
  - FP8 wgmma `m64n8k32` with one instruction per unrolled group.
  - No warp-scheduler barriers.
  - Named-barrier ids follow CUTLASS's reserved offset (user id + 8). ProducerWG is 15.

## Build (written, not run: held out)

- `fetch()`:
  - `fbgemm_gpu/experimental/hstu/src/hstu_hopper/` from codeload at `3c4ae35`.
  - `include/` of the cutlass pin as `external/cutlass/include`. The pin has no
    `tools/util/include`, and HSTU does not need it.
  - The stub.
  - Fetch works (2026-12-06), and the patch dry-run applies.
- `build()` flags, from `hstu/CMakeLists.txt` and the fbgemm_gpu CMake modules:
  - `-arch=sm_90a -ptx -O3 -std=c++20 -lineinfo --use_fast_math --expt-relaxed-constexpr -DNDEBUG`.
  - TORCH_CUDA_OPTIONS without `__CUDA_NO_HALF_CONVERSIONS__`.
  - `-I<hstu_hopper> -Iexternal/cutlass/include`, from the stage, `-o hstu.sm_90a.ptx`.
- To run after the freeze, solo, under the 6G cap (9G solo retry).

## Risks

- **Instantiation choice:** the non-causal kernel. The causal and local kernels use other branches
  (:765/:803/:843 transposes, `Delay_V_release` for causal hdim 128) that this record's line sets do
  not cover.
- **`.loc` of multi-line calls:** the `copy(...)` statements and the two-line `flash::gemm` calls
  (1549-1550, …) are matched on their whole line spans. If nvcc attributes an instruction to some
  other line, the sink will not match and `gate` will say so.
- **Unbuilt:** the build may fail on the fork's CUTLASS with CUDA 13.5 (`-std=c++20`). That would
  surface at build time after the freeze, not now.
- **Upstream failure:** none reported. The PR (Luca Wehrstedt, 2026-04-15, "Add missing async proxy
  fence", D100956644) gives no failure. The line landed upstream with #4998 (`43791a0`, 2026-07-25).
