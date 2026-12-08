# B4 `b4_tilelang_1850`: TileLang #1850, cp.async classed as async proxy (held-out, compiler bug, probe-checked)

**Links.** PR tile-ai/tilelang#1850, commit `a60d619b3d4b7aee13f4f28427727ec5d0bec4dd`. Releases
(`git ls-remote --tags`): `v0.1.8` = `41b25527cd672434f88eeea7e056d8d7c0d4faa4` (bug), `v0.1.9` =
`441c3b06acb23b09d68639532d3a21f427370ced` (first with the fix). Venvs
`third_party/venvs/tilelang-0.1.8` (needs `apache-tvm-ffi==0.1.8.post2`) and `tilelang-0.1.9`
(needs `apache-tvm-ffi==0.1.10`), CPU torch.

**The bug.**
- `InjectFenceProxy` decides where `fence.proxy.async` goes by classifying each statement as a
  generic-proxy or async-proxy event. Up to 0.1.8 its async list held `ptx_cp_async` (and
  `tma_load`).
- Non-bulk `cp.async` is a generic-proxy write: the thread performs it, and it lands at
  `cp.async.wait_group`. Classing it as async means a cp.async → wgmma hand-off looks like
  async → async, so no fence is needed.
- PR #1850 removed `ptx_cp_async` and `tma_load` from the list. 0.1.9 also ships the state-based
  rewrite of the pass.
- The PR reports no wrong output (`upstream_failure` empty).

## Finding a kernel that shows it (probes, compile + grep only)

The user kernel is upstream `examples/gemm/example_gemm.py:matmul(1024, 1024, 1024, 128, 128, 32)`,
identical at v0.1.8 and v0.1.9. It was lowered with `corpus/tilelang_gen.py --bug` in both venvs,
and each generated `.cu` was grepped for `fence_proxy_async`.

| Settings | 0.1.8 | 0.1.9 | Verdict |
|---|---|---|---|
| default (TMA + warp-specialized) | TMA, fences before TMA loads | TMA | no cp.async |
| `tl.disable_tma_lower` | cp.async | still TMA | not comparable |
| + `tl.disable_warp_specialized` (gemm v2, the default) | cp.async; **3 fences**, one after `warpgroup_arrive` before each wgmma (loop and both epilogue gemms) | cp.async; 1 fence (loop only) | no bug in 0.1.8 (0.1.8 fences more) |
| same + sm_100a | cp.async + `mma_sync` (no wgmma) | same | no async consumer |
| + `TILELANG_USE_GEMM_V1=1` (T.gemm → `tl::gemm_ss` template) | cp.async; **1 fence, between `cp_async_commit` and `cp_async_wait`** | identical to the row above (0.1.9 has no gemm v1) | **chosen** |

- With gemm v2, 0.1.8 lowers T.gemm to `initialize_wgmma_descriptor` and `warpgroup_arrive`. The
  pass apparently counts these as generic, so a fence lands before every wgmma anyway. This is
  inferred from where the fence sits; the pass source was not traced line by line.
- With gemm v1, the wgmma is hidden inside the `tl::gemm_ss` template call. The only fence 0.1.8
  emits is placed after the cp.async *issue* and before its completion (`cp_async_wait`), so it
  orders nothing.
- `build --probe` (sm_90a) confirms this on the PTX:
  - **before:** `cp.async.commit_group` (49), `fence.proxy.async` (50), `cp.async.wait_group 2`
    (51), `bar.sync` (52), `wgmma.fence` + 4 × `wgmma.mma_async.m64n128k16` (53). The epilogue has
    `wait_group 1` / `bar.sync` / wgmma (55–57) and `wait_all` / `bar.sync` / wgmma (58–60), with no
    fence.
  - **after:** `commit` (50), `wait_group 2` (51), `bar.sync` (52), `wgmma.fence` (59),
    `fence.proxy.async` (60), 4 × wgmma (65). The epilogue has `wait_group 2` / `bar.sync` / wgmma
    (73/74/86) and `wait_all` / `bar.sync` / wgmma (93/94/106), with no fence.
  - Entry `gemm_kernel` in both.
- So the bug only shows on a non-default path (gemm v1). Both the pass configs and the env var are
  in `build()`.

## Site (`cpasync_to_wgmma_mainloop`), user file = the staged generated `gemm.sm_90a.cu`

The generated CUDA is the only user-level frame, and its lines differ between versions.

| Role | Code | before line | after line |
|---|---|---|---|
| source | `tl::cp_async_wait<2>()`: `cp.async.wait_group 2`, where the loop's cp.async writes land (the checker's cp.async source) | 51 | 51 |
| release | `__syncthreads()`: `bar.sync 0` | 52 | 52 |
| fence | 0.1.8: before the wait (no effect); 0.1.9: after `warpgroup_arrive` | 50 | 60 |
| sink | the main loop's gemm: `wgmma.mma_async` | 53 | 65 |

The lines before the site: the `__syncthreads()` at the top of the iteration (40/41), then the
cp.async issue for stage k+2 (43, 47 / 44, 48) and `cp_async_commit` (49/50). The lines after: the
descriptor setup and the wgmma loop (`ki`), then `warpgroup_commit_batch` / `wait<0>`.

Matchers:
- source `cp.async.wait_group` at line 51;
- sink `wgmma.mma_async` at line 53 / 65;
- release `bar.sync` / `barrier.sync`;
- `entry=None` (single kernel `gemm_kernel`).

## Other shared-memory accesses and hand-offs in the kernel

- **Prologue:** cp.async of stages 0 and 1 (A at `(k%3)·8 KB`, B at `24 KB + (k%3)·8 KB`), each
  followed by a commit. There is no generic st/ld.shared anywhere: `C_local` stays in registers and
  goes to global (`*(uint1*)(C + …)`).
- **Epilogue:** two more hand-offs with the same shape as the site:
  - stage 30: `wait_group 1` (0.1.8) / `wait_group 2` (0.1.9), `bar.sync`, gemm;
  - stage 31: `cp.async.wait_all`, `bar.sync`, gemm.
- **Neither version fences the epilogue.** 0.1.9's pass ends the loop in the async state and does
  not see the epilogue waits as new generic events. Under the checker's cp.async semantics (the
  write lands at the wait, P4-CA), the epilogue findings are real in **both** versions, so 0.1.9
  is not a complete fix for this kernel.
- WAR (the wgmma reads stage k, then the cp.async of iteration k+1 overwrites stage (k+3)%3 = k):
  - the wgmma is waited (`wgmma.wait_group 0`) before the next `bar.sync`;
  - cp.async is not an async-proxy write in the checker's model, so this is not a site.

## The fix and its readings

- 0.1.9's fence runs in every thread (all 128 threads form the warpgroup that issues the wgmma).
  It sits after the `bar.sync` that hands the stage over and before the wgmma.
- This is an issuer-side fence. It satisfies **Relaxed** (M★: wait → bar → fence → wgmma) and
  **Issuer** (MI: a fence after the acquire, before the issue).
- It does not satisfy **Strict**: MT wants each writer to fence before the release, and nothing
  sits between the wait and the `bar.sync`.
- `fix_satisfies = {after: (relaxed, issuer)}`, the same outcome as A1's compiler fence.

## Prediction (from the PTX models)

Models `tests/bugmodels/b4_tilelang_1850.{before,after}.ptx` (sm_90a, 140/143 lines):
- one cp.async per operand per stage;
- one `wgmma.mma_async.m64n8k16` per gemm (the real PTX has 4 × m64n128k16);
- opcode order and `.loc` lines as in the probe;
- the after is not the before plus a fence, so fixdiff uses the `predicate` method.

fixdiff on the models gives 8/8 cells.

| site cells | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before (0.1.8) | U (pair, layer po: wait 51 → wgmma 53) | U (handoff at `bar.sync` 52) | U (same-thread, and issuer via `bar.sync` 52) | U |
| after (0.1.9) | **c** | U (the same handoff; the fence is after it) | **c** | U |

**Changed set (`BUG.changed`).** The in-site disappearances are:
- the Relaxed pair at 53;
- the Issuer findings at 53.

Every out-of-site item is the epilogue, and it is a **line-shift artifact**:
- the predicate method keys instructions by (generated `.cu`, line), and the epilogue gemms move
  from 57/60 to 86/106 (their barriers from 56/59 to 74/94);
- so each epilogue finding of the before "disappears", and the same unfenced finding at its new
  line "appears" (Relaxed, Strict, Issuer);
- these are encoded as six `Change`s with a note, so that none is left unpredicted.

**Background:** 1 Strict head, the hand-off at the loop's `bar.sync` 52, which is the same in both
versions. The after's epilogue Relaxed findings include one through the `bar 0` hub (loop wait 51 →
loop `bar.sync` → hub → epilogue `bar.sync` 74 → wgmma 86) that skips the loop's fence. The
epilogue is unfenced anyway, so this does not change any item.

## Risks

- **Non-default path.** The bug only shows with gemm v1 (`TILELANG_USE_GEMM_V1=1`), TMA lowering
  off and warp specialization off. With TileLang's defaults, 0.1.8 already fences, or does not use
  cp.async.
- **0.1.9's fence placement** after `warpgroup_arrive` (`wgmma.fence`) follows 0.1.9's own rule. A
  checker that wants the fence before `wgmma.fence` would differ; fencecut does not.
- **Epilogue unfenced in both versions.** This makes "detection" of the after likely in the real
  PTX, outside the site. It is a possible residual bug in 0.1.9, a candidate observation for the
  report, not a corpus claim.
- **Line keys.** The real PTX's `.loc` lines match the probe's. The 4-wgmma unrolling and the
  descriptor arithmetic add instructions but no new shared accesses.
- **Fence before the wait.** If the checker ever treats a fence between cp.async issue and
  completion as ordering the cp.async write, the before's loop site would turn c in Relaxed and
  Issuer, and the bug would vanish. The P4-CA decision says it does not.

Time: about 1 h (two venvs and their tvm-ffi pins, the 0.1.8/0.1.9 pass diff, 9 probe
configurations, models, record, note).
