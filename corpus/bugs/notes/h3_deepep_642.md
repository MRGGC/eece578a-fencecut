# H3 `h3_deepep_642`: DeepEP #642, LL combine receive WAR between generic reads and the TMA reload (held-out)

**Links.**
- PR deepseek-ai/DeepEP#642: squash-merged as `d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb`
  (2026-05-26); parent `723716fc11ee44cbd87035fe9c3a360feca33528`.
- The PR has two commits:
  - `1185547` (2026-05-24): fence before `tma_load_1d`;
  - `0cf14f2`: "Move fence before mbarrier_arrive".
- Issue #621 ("DeepEP LL Combine Race on NVL72"), closed by a maintainer with "Fixed in #642".
- File `csrc/kernels/legacy/internode_ll.cu`, plus `csrc/kernels/legacy/utils.cuh`, which gains
  `fence_view_async_shared()` at `:385-393`.

**The bug.**
- In the receive phase of `combine<kUseLogFMT, kHidden, 11, 4>` (`LOW_LATENCY_COMBINE_RECV`):
  1. the reduction ("decode") warps read the staged token `tma_ld_buffers[stage]` with generic
     `ld.shared` (`decode_and_accumulate`);
  2. one elected lane then arrives on `empty_barriers[stage]` (`:1118`);
  3. the TMA-load warp waits on that barrier (`:1045`), and its elected lane refills the same stage
     with `cp.async.bulk.shared::cluster.global...mbarrier::complete_tx` (`tma_load_1d`, `:1063`).
- No proxy fence orders the generic reads before the async-proxy write. This is a WAR across proxies:
  the TMA can overwrite data that is still being read.
- The merged fix puts `fence.proxy.async.shared::cta` in every reading lane before the arrive.
- The first commit put it in the issuing lane, after the wait and before the load.

## Site (user file `kernels/legacy/internode_ll.cu`)

Lines in each version:

| Role | before (723716f) | after (d4f41e4, merged) | after_first (1185547 as a patch) |
|---|---|---|---|
| source: `decode_and_accumulate` `ld.shared` of `ld_buffer` (inlined at `:1098`) | `:689, :692, :693, :695` (LogFMT), `:707` (BF16) | same | same |
| fence | none | `:1116`, every reduction lane (the blank line is replaced: no shift) | `:1063`, TMA-load warp, elected lane |
| release: `mbarrier_arrive(empty_barriers[stage])`, elected lane | `:1118` | `:1118` | `:1119` |
| acquire: `mbarrier_wait<true>(empty_barriers[stage])`, the whole TMA-load warp | `:1045` | `:1045` | `:1045` |
| sink: `tma_load_1d(tma_ld_buffers[stage], ...)`, elected lane (the call spans 2 lines) | `:1063-1064` | `:1063-1064` | `:1064-1065` |

- The source matcher is version-independent. The first commit inserts one line at `:1063`, so lines
  `>= 1063` move by +1.
- `utils.cuh` lines `> 384` move by +9 in both after versions.
- The sink's innermost frame is `utils.cuh:393` (`:402` after). The `.cu` line is an `inlined_at`
  frame, and the matchers use it.
- Entry: `combine`. The 16 instantiations are `combine<true/false, 8 hidden sizes, 11, 4>`, and all of
  them contain the substring.

## Other shared-memory accesses and hand-offs in the kernel

**Send phase (`:772-940`; one warp per expert slot, 3-stage TMA pipeline in `smem_buffer`).**
- Barrier setup: lanes < 3 run `mbarrier.init` on full (`:820`) and `fence_barrier_init` (`:821`),
  then `__syncwarp` (`:823`).
- Per token:
  - the elected lane TMA-loads stage 0 (`tma_load_and_arrive`, a lambda at `:826-829`, called at
    `:857`), then `__syncwarp` (`:858`);
  - each iteration: the elected lane runs `tma_store_wait<1>` (`:867`) and TMA-loads the next stage
    (`:869`); `__syncwarp` (`:871`); wait full (`:875`);
  - `logfmt_encode` (`:879`, LogFMT only):
    - `ld.shared` of the stage (`:580`);
    - the leader lane's `st.shared` of amax/amin into `meta_buffers` (`:599`), then `__syncwarp` (`:600`);
    - lanes that cast: in-place `st.shared` (`:625-630`), **fence** (`:632`), `__syncwarp` (`:633`);
  - the elected lane runs `tma_store_1d` of the stage (`:885`, BF16 `:891`), then `__syncwarp` (`:893`);
  - after the loop: the elected lane's meta `tma_store_1d` (`:900`), `tma_store_wait<0>` (`:904`),
    `__syncwarp` (`:905`);
  - IBGDA put (`:911`: atomics, `st.release`, `memory_fence_cta`, `__threadfence`).
- After the tokens:
  - named barrier `bar.sync group+1` (`:917`);
  - flag lane: `ld.acquire` and `st.release.sys` (`:918-930`);
  - `mbarrier.inval` (`:936`), `__syncwarp` (`:939`).
- Then `cg::this_grid().sync()` (`:976`).

**Receive phase.**
- Setup:
  - groups of 28 decode warps plus 1 TMA-load warp (kHidden 7168);
  - the TMA-load warp's lanes < 3 run `mbarrier.init` on full (count 1) and on empty (count
    `num_decode_warps`) (`:1026/:1027`);
  - named barrier (`:1029`).
- **TMA-load warp**, per (token, topk):
  - wait empty (`:1045`);
  - LogFMT only: `logfmt_check_amaxmin` (`:1049`): `st.shared` of `log_amax`/`log_amin`/`cast_info`
    (`:660`, `:661`, `:668`), then `__syncwarp` (`:669`);
  - elected lane: `ld.shared` of `cast_info` (`:1059`, LogFMT only), TMA load (`:1063`),
    `arrive.expect_tx` on full (`:1065`);
  - `__syncwarp` (`:1067`).
- **Reduction warps**, per (token, topk):
  - wait full (`:1090`);
  - `ld.shared` of `cast_info` (`:1092`), and of `log_amax`/`log_amin` (`:1102/:1103`);
  - decode reads (the site);
  - elected lane: arrive on empty (`:1118`).
- **Reduction warps**, per token:
  - `tma_store_wait<0>` (`:1121`);
  - `st.shared` of `tma_st_buffers` (`:1126`), then **fence** (`:1128`, correct);
  - elected `tma_store_1d` (`:1130`), then `__syncwarp` (`:1134`).

**Not part of the site, but worth knowing.**
- **The receive-side metadata.** The `log_amax`/`log_amin`/`cast_info` buffers are written by the
  TMA-load warp with generic stores, and are never touched by TMA. Their hand-off to the reduction
  warps is all generic (store, `__syncwarp`, `arrive.expect_tx`, then the wait full on the
  reduction side). The real TMA-written data is `tma_ld_buffers`.
- **Possible send-phase gap (LogFMT).**
  - The leader lane's `meta_buffers` store (`:599`) is followed by a proxy fence only when its lane
    group casts (`:632` is inside `if (enable_cast)`).
  - The meta TMA store (`:900`) reads `meta_buffers` after `__syncwarp`s, in the elected lane.
  - A lane group that does not cast leaves its amax/amin write unfenced before the async read.
  - The checker flags it (Relaxed `w->async-r po :599 -> :900`, plus the Strict warp handoff at
    `:600`). It is not part of this site or of the PR; reported for the coordinator.
- **Cross-phase reuse.** Both phases use `smem_buffer` from offset 0. The send phase's generic reads
  (`:580`) and LogFMT stores of `tma_buffers` precede the receive phase's TMA loads into overlapping
  bytes, with only the grid sync (`:976`) between them. That is no proxy fence when the same launch
  runs both phases (`phases = SEND|RECV`). The model shows these as kernel-level findings on the
  receive load. The first commit's fence covers them for the issuing lane; the merged fix does not.

## The fix and its readings

| Version | Fence | Relaxed (M★) | Strict (MT) | Issuer (MI) |
|---|---|---|---|---|
| after (merged) | `:1116`, every reader lane, before the elected arrive | **c**: every route from a read to the load passes the fence | **c**: fence between each read and its release `:1118` | **U**: the issuing lane has no fence between `out(wait empty :1045)` and the load |
| after_first | `:1063`, issuing lane, between the wait and the load | **c** | **U**: reads to arrive `:1118` with no fence | **c**: the fence is after the acquire, before the issue |

`fix_satisfies`:
- after: Relaxed, Strict;
- after_first: Relaxed, Issuer.

The PR moved the fence from the MI placement to the MT placement. The issue reporter's own second
fix (`fence.proxy.async` before `tma_load_1d`) is also MI.

## Predicted cells (from the PTX models)

| Version | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before | **U** | **U**: handoff of `:1092/:1098/:1102/:1103` reads to arrive `:1118` | **U**: via the wait `:1045` (and every other acquire) | U |
| after | c | c | **U** | U |
| after_first | c | **U** | c | U |

- The advisor's prediction (before all U; merged R c / S c / I U; first commit R c / S U / I c) is
  confirmed by the models.
- `expected_class` = `tier1`: Relaxed U before, c after.

**Kernel-level (model output, CTA scope, `--reading all`).**

| Version | Relaxed | Strict | Issuer |
|---|---|---|---|
| before | 15 | 6 | 104 |
| after | 14 | 5 | 104 |
| after_first | 12 | 4 | 60 |

All three versions stay flagged under every reading:
- send-phase `po` findings (`:580`/`:599` against the send loads and stores);
- the LogFMT producer accesses;
- the hub artifacts described below.

## Expected changed set (`BUG.changed`, from the models)

**before → after (merged).** Four changes; the rest (111 keys) is background.
- Relaxed disappears: the receive load, decode sources (the site).
- Strict disappears: the arrive `:1118`, decode sources (the site handoff).
- Relaxed disappears/appears on the **send-phase** TMA loads (`:827`, called at `:857`/`:869`):
  - before, the decode reads reached them through `arrive(empty) -> mbar wildcard hub -> wait(full)
    :875`, a hub artifact: the send phase runs earlier in the launch;
  - after, that finding keeps only the producer's `:1059` in its source set, so a key with sources
    shows a disappear plus an appear (source-set churn, not a new route).

**before → after_first.** A large drop (the background is 68 keys), all on the receive load or on
the producer's `:1059`:
- Relaxed disappears: the site, plus the producer's own `:1059`/`:580` reads and the
  `:660/:661/:668`/`:599`/`:625-630` stores (program order or `__syncwarp`, to the load).
- Issuer disappears: about 40 issuer findings on the receive load, one per acquire `via` (the wait
  `:1045`, the warp syncs, the named barriers `:917`/`:1029`, the grid sync, `ld.acquire`s), plus the
  same-thread findings.
- Strict disappears: the producer's `:1059` handoff to its own `arrive.expect_tx :1065`, and the
  same-thread `:1059` to the load.
- The same send-load churn as in the merged version, with the roles swapped: `:1059` drops out, and
  the decode-only source set appears.

**For scorers.** Keyed on `(reading, kind, target, sources)`, every listed change is visible; keyed
without sources, the churn pairs cancel. The `Change` records match the before-version line numbers
for "disappears" and the after's for "appears". `:827` and `:1059` do not move in either version.

## Risks

- **LogFMT vs BF16.**
  - The model is the LogFMT instantiation (a superset of shared accesses).
  - The BF16 instantiations have the same site (decode read `:707`), the same cells, and none of the
    producer's LogFMT accesses. Their kernel-level change set is smaller: there is no `:1059` churn.
  - The issue's repro almost certainly used BF16: `low_latency_combine(use_logfmt=False)` is the
    default, and the repro does not set it.
- **Send-phase hub artifacts.** The receive reads reaching the send loads is the known one-hub-per-kind
  imprecision (D4: no checker change). The real kernel has the same hubs, so the same churn is expected.
- **Real PTX shape.**
  - nvcc will inline `decode_and_accumulate` with unrolled reads. There are more `ld.shared` copies
    (`:689-695` inside `#pragma unroll` loops), all matched by line.
  - The scoped asm wait loops (`LAB_WAIT`/`DONE`) are duplicated per inlining; ptxas and the parser
    accept this (tested).
  - The `tma_load_and_arrive` lambda gets two inlined copies; `:827` matches both.
- **`-rdc=true` and NVSHMEM.** The PTX is relocatable, with extern NVSHMEM device symbols. The
  checker only parses it, but `build_bugs.py gate` runs `ptxas -arch=… -o /dev/null` without `-c`.
  This will likely fail on unresolved externs: the gate needs `ptxas -c` for rdc builds (coordinator
  decision).
- **Header versions.** NVSHMEM 3.6.5 (cu13 wheel, the last before the PR) and rdma-core v63.0. A
  mismatch would only break compilation, not move lines in `internode_ll.cu`.
  - I resolved the include closure by reading the headers.
  - The only unresolved include is `cutlass/*.h`, which sits under `#ifdef CUTLASS_ENABLED`, which is
    not defined.
- **sm_100a.** DeepEP's `setup.py` defaults to `TORCH_CUDA_ARCH_LIST=9.0` and accepts others, which
  forces `DISABLE_AGGRESSIVE_PTX_INSTRS=1` (already in the flags). The GB200 failure is on sm_100, so
  both archs are listed.

## Upstream failure (issue #621; HTML read 2026-12-06)

Established:
- **Reporter's setup.** The reporter (2026-05-06) ran low-latency dispatch and combine on one GB200
  NVL72 node with 4 GPUs (`torchrun --nproc-per-node=4`):
  - `topk=2`; only rank 0 has tokens; every token goes to experts 0 and 1, with weight 1;
  - T=256: 1024/1024 rows correct; T=1024: 229/1024 correct ("a race condition of some sort at batch
    size larger than 256").
- **Second repro.** A second repro closer to production (`topk=8`, T=1024, H=7168, E=256) gave 74/1024
  correct rows, with on average 2.8 bad rows and 164 bad columns.
- **The reporter's fixes.** Two fixes:
  1. replace the TMA load of `rdma_recv_x` with `__ldg` copies;
  2. add `fence.proxy.async` before `tma_load_1d` (issuer-side).

  Both made the first test pass ("Both fixes make this test pass").
- **Closure.** A maintainer closed the issue on 2026-05-26: "Fixed in #642, Thanks!".

Not established:
- that the merged (reader-side) fence fixes either repro: nobody reports a rerun;
- that the second repro passes with any fix;
- the combine precision: probably BF16, the default;
- any failure on H100/H800 (sm_90).

## Build recipe (held-out: written, not run)

**`fetch()`.** Three sources go into the version's tree:
- the DeepEP subset `csrc/kernels/legacy`, `deep_ep/include` (codeload tarball);
- `nvshmem/include` from the PyPI wheel `nvidia_nvshmem_cu13-3.6.5`. It is downloaded with curl and
  its sha256 checked (`4001aabc…8c70`); only `nvidia/nvshmem/include/` is extracted. It is cached in
  `third_party/bugs/h3_deepep_642/nvshmem`;
- `rdma-core/include`: rdma-core v63.0's public headers in the `make install` layout (`infiniband/`,
  `rdma/`).

The first-commit patch `h3_deepep_642_first_commit.patch` applies through `stage()` (checked: the
fence lands at `:1063`, `tma_load_1d` at `:1064`, the arrive at `:1119`).

**`build()`.** The cwd is the stage. The print of the command was checked:

    nvcc -ptx -arch=<arch> -O3 --extended-lambda --diag-suppress=128,2417 -rdc=true \
         -DDISABLE_AGGRESSIVE_PTX_INSTRS -std=c++17 --expt-relaxed-constexpr \
         -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
         -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -lineinfo \
         -Ideep_ep/include -Invshmem/include -Irdma-core/include \
         -o h3.<arch>.ptx csrc/kernels/legacy/internode_ll.cu

Expect a large compile (the 16 combine and 16+ dispatch instantiations). Run it through `heavy()`
(6G cap), solo.

## Models

`tests/bugmodels/h3_deepep_642.{before,after,after_first}.ptx`: one entry, `combine<true, 7168, 11, 4>`
(mangled), assembled with `ptxas -arch=sm_90a`.

What the model contains:
- the send phase, simplified to one token loop and one iteration loop;
- the IBGDA put as an atomic, `st.global`, `membar.gl` and `st.release`;
- the grid sync as `bar.sync 0`, a release atomic and an acquire spin, then `bar.sync 0`;
- the receive phase's warp roles as branches on warp-uniform predicates.

How the after versions were derived:
- they come from the before version by a script (fence insert plus line shifts);
- inlined `.loc` chains carry the real `inlined_at` lines.

## Time

About 3.5 h: source reading, header closure, models, records and this note.
