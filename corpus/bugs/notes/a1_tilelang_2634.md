# A1 `a1_tilelang_2634`: TileLang #2634, sparse wgmma without a proxy fence (development, compiler bug)

**Links.** Issue tile-ai/tilelang#2634; fix PR tile-ai/tilelang#3139, merged as
`c9192939ceefc0cdf9f72e9ee6284b843c7f855b` (2026-09-03). Releases (`git ls-remote --tags`):
`v0.1.14` = `7e3bbf3703e769479757eb7ecec2f2626f3cd0a8` (bug), `v0.1.15` =
`a35f8ddf45eba16c21211ec8822d56ce5363036f` (first with the fix). The PyPI wheels ship the pass
source: `tilelang/src/cuda/transform/inject_fence_proxy.cc` of 0.1.15 has `ptx_wgmma_sp_ss` /
`ptx_wgmma_sp_rs` in `IsAsyncIntrinsic`, 0.1.14's does not.

**The bug.**
- TileLang's `InjectFenceProxy` inserts `fence.proxy.async` before an async-proxy intrinsic when the
  proxy state before it may be generic. Its list of async intrinsics lacked the sparse wgmma
  (`ptx_wgmma_sp_ss`, `_rs`) and `ptx_tcgen05_mma_blockscaled_ss`.
- So `T.gemm_sp` after generic shared stores into its operand tile gets no fence, while the dense
  `T.gemm` in the same position does (`issue2634_dense`).
- PR #3139 adds the three opcodes (3 lines). The user kernel does not change.
- No wrong output on hardware is reported in the issue (`upstream_failure` empty): it is an
  ISA-conformance report (the reproducer, `corpus/src/tilelang_issue2634.py`).

## Build

- User kernel: `corpus/src/tilelang_issue2634.py:sparse` (M=N=K=256, 128x128x64 tiles, 2 stages,
  `B_s += 3` between the copies and the GEMM). `fetch()` copies it into the stage.
- `build()`: `third_party/venvs/tilelang-<X>/bin/python corpus/tilelang_gen.py --bug
  tilelang_issue2634.py sparse --arch sm_90a --cu issue2634_sparse.sm_90a.cu` from
  `build/bugs/stage/a1_tilelang_2634/` (lowering only), then the same nvcc flags as the corpus
  (`-ptx -std=c++20 -lineinfo --use_fast_math`, CUTLASS and `tl_templates` from that venv).
- Built 2026-12-06 (development bug): `corpus/out/bugs/a1_tilelang_2634/{before,after}.sm_90a.ptx`.
  The before is identical to `corpus/out/tilelang/issue2634_sparse.sm_90a.ptx` except the `.file`
  path strings. Gates pass; the pair is strip-equal (ordinal method).

## Site (`b_s_store_to_wgmma_sp`), user file = the generated `.cu`

The PTX's `.loc` chains end in the generated `issue2634_sparse.sm_90a.cu` (no Python lines), so its
lines are the site lines. Checked by grep in both builds.

| Role | Code | before (0.1.14) | after (0.1.15) |
|---|---|---|---|
| source | `*(uint4*)(B_s + …) = __1;` = `st.shared.v4.u32` (8 unrolled copies) | 85 | 85 |
| release | `tl::__sync_thread_partial(3, 128)` = `bar.sync 3, 128` | 76 (next `i_2` copy), 92 | 76, 92 |
| fence | `tl::fence_proxy_async()` | none | 108 (after `warpgroup_arrive`) |
| sink | `tl::wgmma_sp_ss<…>` = `wgmma.mma_async.sp…m64n128k32` (4 per iteration) | 112 | 113 |

Matchers: source `st.shared` + line 85 of `issue2634_sparse.sm_90a.cu` (excludes the E_s store at
:72); sink `wgmma.mma_async.sp`; release `bar.sync` / `barrier.sync` (any). Entry `main_kernel`.

## Other shared-memory accesses and hand-offs in the kernel

- **Layout:** dynamic buffer: `B_s` at +0 (2 stages x 16 KB), `A_s` at +32768 (2 x 8 KB), `E_s` at
  +49152 (2 x 1 KB); 8 mbarriers in a static array (full A 0-1, full B 2-3, init 1; empty A 4-5,
  empty B 6-7, init 128).
- **Prologue:** elected thread inits the mbarriers, `fence.mbarrier_init`, `bar.sync 0`. No generic
  data access.
- **Producer warpgroup (tid < 128):** per k, wait empty A → elected lane of warp 0: `expect_tx`, TMA
  load A_s; wait empty B → `expect_tx`, 2 TMA loads of B_s. No generic access, no fence in either
  version (its proxy state is None: TileLang inserts nothing there).
- **Consumer warpgroup (tid ≥ 128), per k_1:**
  - `bar.sync 3,128` (:71); **`st.shared.v2` E_s** (:72, the metadata copy global → shared through
    registers: a generic write);
  - wait full B (:73); 8 × [`bar.sync 3,128` (:76); **`ld.shared.v4` B_s** (:79); **`st.shared.v4`
    B_s** (:85)];
  - wait full A (:87); `bar.sync 3,128` (:92); **`ld.shared.u16/u8` E_s** into `E_local` (:102);
  - `wgmma.fence` (:107), [0.1.15: fence :108], 4 × `wgmma.mma_async.sp` on the A_s / B_s
    descriptors (metadata from registers), commit, wait 0;
  - **arrive empty A (:119), arrive empty B (:120)** → the producer's waits → TMA reloads of A_s /
    B_s: WAR / WAW hand-offs for the consumer's generic B_s and E_s accesses.
- The address analysis gives the B_s and E_s addresses unknown offsets in the dynamic buffer
  (`may-alias` / `one-location-only` tags in the model), so the E_s accesses also count as sources
  against the wgmma and the TMA loads. They sit in the same threads and before the same barriers
  as the B_s accesses, so they change no site cell.

## The fix and its readings

- 0.1.15 classes `wgmma_sp_ss` as async. Entering the unrolled wgmma loop the state may be generic
  (the B_s stores), and the loop body is pure async, so the pass hoists **one** fence to the loop
  preheader: after `warpgroup_arrive`, before the first wgmma (`.cu` line 108). This is the
  placement the dense `T.gemm` already gets in 0.1.14.
- Every consumer thread is a writer *and* an issuer (wgmma is warpgroup-collective). The fence is in
  the writer, but after its hand-off (`bar.sync 3,128` at :92), i.e. **issuer-side**: it satisfies
  **Relaxed** (M★) and **Issuer** (MI), not **Strict** (MT).
- `fix_satisfies = {after: (relaxed, issuer)}`.

## Prediction (from the PTX models)

Models: `tests/bugmodels/a1_tilelang_2634.{before,after}.ptx` (the .cu's structure and lines: 2
stages, producer unrolled for both stages, consumer loop with 2 of the 8 `B_s` copies, 2 wgmma.sp;
the after = the before + the fence at :108, later lines shifted by 1). Both assemble with
`ptxas -arch=sm_90a`. fixdiff on the models: method `ordinal`, 8/8 cells.

| site cells | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before (0.1.14) | U (pair, layer po: the same thread stores, then issues) | U (handoff at `bar.sync` :76 / :92) | U (issuer via the `bar.sync` and mbarrier waits; same-thread) | U |
| after (0.1.15) | c | **U** (the writer's fence is after its hand-off) | c | U |

So the task's "all U → all c" is right for Relaxed and Issuer, and Strict stays U: the compiler's
at-use fence is the M★/MI placement (as in A6's before).

**Expected changed set** (before → after, outside the site cells):
- Relaxed, disappear: the WAR `ld.shared` B_s / E_s → TMA reload (`cp.async.bulk.tensor`), and the
  WAW `st.shared` B_s / E_s → TMA reload, through the empty-barrier arrive. 0.1.15's fence is between
  those accesses and the arrives, so the after is **Relaxed-clean** as a kernel.
- Strict, disappears: handoff `ld.shared` E_s (:102) → `mbarrier.arrive` (:119) (now fenced).
- Issuer, disappear: the site's issuer / same-thread findings at the wgmma (in the site).
- Background (both): Strict handoffs of the B_s `ld`/`st` and the E_s store at the `bar.sync`s
  (3 in the model); Issuer findings at the producer's TMA loads (the producer's wait on the empty
  barrier has no fence after it: 10 in the model).

## Risks

- The real kernel has 8 `B_s` copies and 4 wgmmas per iteration, and the producer unrolled 4 times:
  more findings, the same cells (the extra copies are the same shape).
- The real `bar.sync 3,128` is `bar.sync %r197, %r198` with register operands (the model has the
  same form), so the checker must resolve the id to 3 in both; if it did not, the wgmma's hand-off
  would be unresolved in both versions equally.
- The release matcher is any `bar.sync`: `bar.sync 0` (:45) cannot be reached from the B_s store, so
  this does not widen the Strict cell.
