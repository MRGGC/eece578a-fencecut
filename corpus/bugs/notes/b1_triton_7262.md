# B1 `b1_triton_7262`: Triton #7262, the WAR proxy-fence pass (held-out, compiler bug, probe-checked)

**Links.** PR triton-lang/triton#7262, merged as `d4432f6b89ef554007a53ef90f2499d90792d7e7`
(2025-06-22; parent `bf5913de55dbf42ac7e4399bede3a582827077c5`): "[BACKEND] Add a new pass to insert
fence.proxy.async for write after read hazard". Releases (`git ls-remote --tags`): `v3.4.0` =
`c817b9b63d40ead1ed023b7663f5ea14f676f4bc` (no pass), `v3.5.0` =
`c3c476f357f1e9768ea4e45aa5c17528449ab9ef` (first with it). Venvs `third_party/venvs/triton-3.4.0`,
`triton-3.5.0` (PyPI wheels, no torch).

**The bug.**
- Before the PR, Triton's only proxy-fence pass (`FenceInsertion.cpp`) handled generic *writes*
  before a wgmma / MMAv5 read. A generic *read* of a shared buffer (`local_load`, reduction or
  layout-conversion scratch) followed by a TMA load that overwrites it got a CTA barrier from Membar
  but no `fence.proxy.async`: the forum post's WAR shape (read a TMA tile, `__syncthreads()`, TMA-load
  the next tile into it).
- `ProxFenceInsertion.cpp` (a `MembarOrFenceAnalysis` run after shared-memory allocation, in
  `make_llir`) tracks generic reads/writes per allocated interval since the last fence; before an
  async-proxy write (`AsyncTMACopyGlobalToLocalOp`, `AsyncTMAGatherOp`) whose destination intersects
  one, it inserts `fence_async_shared` right before the TMA op. mbarrier ops (init, wait, arrive,
  inval) and async ops are filtered out; `gpu.barrier` does **not** clear the pending set.
- No wrong output is reported in the PR (`upstream_failure` empty).

## Finding a kernel that triggers the pass (probes, compile + grep only)

`corpus/triton_bugs_gen.py` compiled each candidate with both venvs (sm_90a, sm_100a); a grep listed
the instruction each `fence.proxy.async` precedes.

| Candidate | 3.4.0 | 3.5.0 | Verdict |
|---|---|---|---|
| tutorial 09 `matmul_kernel_tma_persistent` (each tag's own file) | 4 / 6 fences, all before TMA stores | identical | no trigger |
| tutorial 09 `matmul_kernel_tma` | 1 fence (TMA store) | identical | no trigger |
| tutorial 06 `_attn_fwd` (fp16, non-WS) | 1 fence (TMA store) | **+1 fence before the first K TMA load** | triggers, but see below |
| ours: w8a16 matmul (int8 B upcast in registers) | 2 / 3 | identical | no trigger (loop not pipelined that way) |
| ours: `persistent_rmsnorm_tma` (`corpus/src/triton_issue7262.py`) | **0 fences** | **1 fence, before the TMA load's `bar.sync`** (sm_90a and sm_100a) | **chosen** |

The attention trigger (read from the MLIR dump around the pass, not from the PTX): the Q load's
one-shot mbarrier lives at offset 32768 and is invalidated; the K ring buffer is then allocated at
32768. The pending generic access is `ttng.barrier_expect` on that mbarrier (not in the pass's
filter list), and the K TMA load writes over it. fencecut classifies mbarrier operations as syncs,
never as data accesses, so that fence has **no source in the checker's model**: the tutorial would
measure nothing at its site. Worth one line in the report (a real trigger outside the model).

The chosen kernel is ours, written for the shape the PR names: a persistent loop over 64-row tiles;
`x = x_desc.load(...)` (TMA), every thread reads x, the row sum of squares crosses warps through a
reduction scratch buffer that the allocator puts at offset 0, **aliasing x**; then the next tile's
TMA load into x. `build --probe` (both archs) confirms: 3.4.0 has no fence, 3.5.0 has exactly one.

## Site (`x_reads_to_tma_reload`), user file = the staged `triton_issue7262_kernels.py`

`triton_bugs_gen.py` copies the `@triton.jit` function into `triton_issue7262_kernels.py` in the
stage directory (same path for both versions); its lines are the same in both versions.

| Role | Code | Line (both) |
|---|---|---|
| source | `x_desc.load(...)` → `local_load` of x: `ld.shared` (or `ldmatrix`) | 14 |
| source | `tl.sum(x * x, axis=1)`: reduction scratch `st.shared` / `ld.shared` at offset 0 (inlined `standard.py`, outer frame 15) | 15 |
| release | `bar.sync 0` (Membar; Triton's barrier after `mbarrier.init`) | 14, 15 |
| fence | 3.5.0: `fence.proxy.async.shared::cta` after the `expect_tx`, before the `bar.sync` before the TMA | 14 |
| sink | the next iteration's TMA load of x, `cp.async.bulk.tensor…shared::cluster.global.mbarrier` | 14 |

Matchers: source `ld.shared` / `ldmatrix` / `st.shared` at lines 14, 15 of
`triton_issue7262_kernels.py`; sink `cp.async.bulk.tensor` at line 14; release `bar.sync` /
`barrier.sync` (any). Entry `persistent_rmsnorm_tma`.

## Other shared-memory accesses and hand-offs in the kernel

From the source and the TTGIR (allocation offsets; no prologue scratch: the `w` layout conversion has
no shared allocation):
- per iteration, x (64x128 fp16) at offset 0 and its mbarrier at 16384 are allocated **inside** the
  loop: thread 0 `mbarrier.init`, `bar.sync`, thread 0 `expect_tx`, [3.5.0 fence], `bar.sync`,
  elected lanes of warps 0-1 issue the TMA (two 64-column boxes), `bar.sync`, all threads
  `try_wait`, `bar.sync`, thread 0 `mbarrier.inval`;
- the reduction: `bar.sync` (Membar: scratch writes after the x reads), `st.shared` partials,
  `bar.sync`, `ld.shared` + `st.shared`, `bar.sync`, `ld.shared`;
- the output `y` goes to global with `st.global` (no TMA store, so no other async op).
- So every generic shared access in the kernel is a site source; there is no other async sink.

## The fix and its readings

- The fence is unpredicated, so **every thread** runs it, then `bar.sync`, then the elected lanes
  issue the TMA: "fence first, syncthreads second", the forum's rule. Semantically it satisfies
  **Relaxed** (M★) and **Strict** (MT: each reader fences before the barrier that hands the buffer
  to the issuer), not **Issuer** (the issuer's fence is before its acquire, H§4.3).
- `fix_satisfies = {after: (relaxed, strict)}`.

## Prediction (from the PTX models)

Models `tests/bugmodels/b1_triton_7262.{before,after}.ptx` (sm_90a; the after = the before + the
fence). fixdiff on the models: method `ordinal`, 8/8 cells as recorded.

| site cells | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before (3.4.0) | U (pair, layer po) | U (handoff at the reduction's `bar.sync`) | U (issuer via every acquire; same-thread) | U |
| after (3.5.0) | **U** (pair, layer sync, tag `alt-route-fenced`) | **U** | U | U |

**Disagreement with the semantics above (the model's cells are kept):** the checker does not accept
this fix in any reading.
- *Relaxed U is a `bar 0` hub false positive.* All `bar.sync 0` instances share one hub, so the
  route read → reduction `bar.sync` (iteration i) → hub → the `bar.sync` before the TMA (iteration
  i+1) → TMA skips the fence that every thread runs before that last barrier. The finding carries
  `alt-route-fenced`. Same imprecision as the torchao after (plan Part 6).
- *Strict U is the MT-sufficient rule's first-release choice.* Strict stops each read's search at
  its first qualifying release: the reduction's `bar.sync` (for the x reads) or the `bar.sync`
  after `mbarrier.init` (for the scratch reads). Both reach the TMA in G and neither has a fence
  before it. The fenced hand-off through the later `bar.sync` exists, but Strict does not look for it.
- *Issuer U is real under MI* (no fence after the issuer's acquire).
- So B1 predicts **detection** in every reading and **fix acceptance fails** in Relaxed and Strict
  for checker reasons (each with a written cause). It adds one site to the `bar 0` hub's cost.

**Expected changed set:** only in-site Issuer findings disappear (those via the mbarrier wait, the
reduction barriers and the barrier after `mbarrier.init`, and the same-thread one); the issuer
finding via the `bar.sync` just before the TMA stays. No `Change` entries outside the site. Background
(both): Relaxed pairs (r->async-w, w->async-w), Strict handoffs at the reduction barriers.

## Risks

- The real PTX has 64 `ld.shared` of x and 64 scratch stores per thread (the model keeps 2 and 1);
  3.4.0 and 3.5.0 differ in codegen (3.5.0 is ~350 PTX lines shorter), so the pair is probably not
  strip-equal: the predicate method applies.
- If Triton places the x reads after the reduction's first barrier, or the Membar barriers differ
  from the model, the Strict hand-off moves, but it stays before the fence (still U).
- The chosen kernel is ours, not upstream code. The only upstream kernel probed that triggers the
  pass (tutorial 06) does so through mbarrier memory reuse, outside the checker's model.
- sm_100a is built too (same shape); the model is sm_90a only.

Time: about 1 h (venvs, PR reading, 7 probe candidates, MLIR dump, models, note).
