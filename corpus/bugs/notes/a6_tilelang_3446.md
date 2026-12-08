# A6 `a6_tilelang_3446`: TileLang #3446, FlashAttention epilogue (development)

**Links.** Issue tile-ai/tilelang#3446 (open); fix PR tile-ai/tilelang#3462 (open, 6 commits,
`corpus/bugs/patches/a6_tilelang_3462_pr.mbox`); commit 1 `4d467bb`, head `ce8e4bd`.
TileLang 0.1.16 = tag `v0.1.16` = `640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1` (`git ls-remote`).

**The bug.**
- TileLang's `InjectFenceProxy` (0.1.16) places `fence.proxy.async` inside the elected thread's
  TMA-store branch, after the shared barrier that follows the threads' `stmatrix` writes.
- Under M★ (Relaxed) and MI (Issuer) that is correct: the issuing thread fences after its acquire.
  Under MT (Strict) each writer must fence before its own hand-off: the writers never fence.
- #3446 asks for the documented pattern. It reports no wrong output from this placement (0 stale in
  56–79 M CTA runs); its 10.7 % stale figure is a separate no-fence `stmatrix` litmus.
- This is the plan's **MT-only** row (goal 2).

## Site (`epilogue_O`), user file = the generated `.cu`

The real "user source" is TileLang's output for `examples/flash_attention/example_mha_fwd_bhsd.py`
(default config, `corpus/tilelang_gen.py` variant `fa_fwd`), staged as `fa_fwd.<arch>.cu`.

| Role | Code | sm_90a before / final / first | sm_100a before / final / first |
|---|---|---|---|
| source | `tl::ptx_stmatrix_m8n8_x4(O_shared …)` (4 per thread; `ldsm.h:89`) | 233 / 233 / 233 | 220 / 220 / 220 |
| release | `tl::__sync_thread_partial(3, 128)` = `bar.sync 3, 128` (`common.h:1159`) | 235 / 236 / 235 | 222 / 223 / 222 |
| fence | `tl::fence_proxy_async()` | 237 (in branch) / 235 / 236 | 224 / 222 / 223 |
| sink | `tl::tma_store(Output, O_shared, 8192)` = `cp.async.bulk.global.shared::cta.bulk_group` (`copy_sm90.h:419`) | 238 / 238 / 238 | 225 / 225 / 225 |

Matchers: source `stmatrix` + those lines; sink `cp.async.bulk.global.shared` + those lines; release
`bar.sync` + the second barrier's line. One `Loc` per arch file in each matcher (the paths differ,
so the two arch lines never cross-match). Entry `main_kernel`.

## Other shared-memory accesses and hand-offs in the kernel

- **Layout:** `O_shared` and `Q_shared` are both at offset 0; `K_shared` 8192, `V_shared` 16384;
  5 mbarriers.
- **Prologue:** `mbarrier.init` (elected), `fence_barrier_init`, `__syncthreads`; one thread TMA-loads
  Q (`mbarrier[4]`), `__syncthreads`. No generic data access.
- **Producer warp (tid < 32):** 4 iterations of wait `mbarrier[2]` → TMA K (`mbarrier[0]`), wait
  `mbarrier[3]` → TMA V (`mbarrier[1]`). No generic access.
- **Consumers, sm_90a:** wait Q / K → `wgmma_ss` (Q, K) → arrive `mbarrier[2]`; wait V → `wgmma_rs`
  (V) → arrive `mbarrier[3]`. All operands are async-proxy reads of TMA data; the `AllReduce<…, 4, 1,
  128>` reductions are warp shuffles (threads = 4 < 32, no `red_buf`). **No generic shared access
  except the epilogue `stmatrix`.** So the sm_90a verdicts are exactly the site's.
- **Consumers, sm_100a:** the GEMMs lower to `ldmatrix` (Q `:100`, K `:103`, V `.trans` `:198`) +
  `mma.sync`. The K and V reads → arrive `mbarrier[2]`/`[3]` → producer wait → TMA reload of the same
  buffer: WAR findings in every reading (`checker-triage.md` A23/A25, candidates; A24/A26
  one-location). These are **background**: same in before and after; they never target the TMA store
  (a read source conflicts only with async writes).
- **First epilogue barrier** (`:230`/`:217`, `bar.sync 3,128` before the `stmatrix`): orders the
  `wgmma` reads of `Q_shared` (async) before the generic `O_shared` writes: async → generic, not a
  checker class.
- No loop encloses the epilogue, so the `stmatrix` writes reach no TMA load or `wgmma`.

## The fix and its readings

- **after_final** (PR head, commits 2–6): `fence_proxy_async()` before the shared barrier in every
  consumer thread, none in the leader branch (the PR's `test_tma_store_fence_is_hoisted_before_shared_barrier`:
  `shared[0]=…; fence; tvm_storage_sync("shared"); if shuffle_elect: tma_store`). TileLang's
  `__sync_thread_partial(3,128)` is a `tvm_storage_sync("shared", …)`, which `IsSharedStorageSync` matches
  (it checks only `args[0]`). Satisfies **Relaxed, Strict**; not Issuer (the issuer has no fence
  after its acquire).
- **after_first** (commit 1 `4d467bb`): the fence hoisted out of the leader branch, still after the
  barrier, run by every consumer thread (`test_tma_store_fence_is_hoisted_out_of_leader_branch`).
  Satisfies **Relaxed, Issuer**; not Strict — the placement the reviewer objected to.
- Both are hand-made patches of the generated `.cu` (`a6_tilelang_3446_after_{final,first}.patch`),
  not TileLang builds of the PR: no venv with the PR exists. The edit is the one the PR's tests
  show for this statement shape (barrier, then a leader branch with only the TMA store and its
  arrive/wait).

## Predicted cells (from the model; agree with the reasoning)

| Version | Relaxed | Strict | Issuer | Defensive | Why |
|---|---|---|---|---|---|
| before | c | **U** | c | U | Strict: handoff `stmatrix` → `bar.sync 3` (`:235`); the issuer's fence is after its acquire |
| after_final | c | c | **U** | U | Issuer: `issuer(bar.sync :236 → TMA store)`, no fence after the acquire |
| after_first | c | **U** | c | U | as before: the fence is still after the hand-off |

- **Changed set** (all inside the site cells): after_final: the Strict handoff disappears and one
  Issuer `issuer` finding appears; after_first: none. `changed = ()`.
- **Fix acceptance:** after_final {relaxed, strict}; after_first {relaxed, issuer}.

## Model

`tests/bugmodels/a6_tilelang_3446.{before,after_final,after_first}.ptx` (sm_90a): prologue, the
producer K/V ring, the consumer QK/PV `wgmma` with their mbarriers, and the epilogue; one `stmatrix`
and one `wgmma` per GEMM stand for four. Checker output: before 1 Strict finding (handoff at `:235`);
after_final 1 Issuer finding (target `:238`, via `:236`); after_first 1 Strict finding.

## Build

`fetch()` copies `corpus/out/tilelang/fa_fwd.{sm_90a,sm_100a}.cu`; `build()` runs TileLang's JIT
nvcc flags (`tilelang_gen.nvcc_command`) from the stage, includes relative to it. Built 2026-12-06
(about 1 s per file); `gate`: both archs ok, method **ordinal** for both afters, site lines found.

## Risks

- The afters are emulations; if the merged PR differs (e.g. keeps a fence in the branch when the
  branch has a generic effect — commit 4's case), this kernel's branch has none, so the emulation holds.
- sm_100a background (A23–A26) is large; it does not touch the site.
