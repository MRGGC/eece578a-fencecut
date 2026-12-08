# B6 `b6_triton_6405`: Triton #6405, no fence before MMAv5 (held-out, compiler bug, probe-checked)

**Links.** PR triton-lang/triton#6405, commit `8a1a77ac3b1cd8a9f17e62f04560410858620cf7`
(2025-04-04, parent `183112a0e13fdda3ebfa5094e166c523b3fb23f3`): "Adding missing shared fence
before mmav5 mma".

Releases (`git ls-remote --tags`):
- `v3.3.1` = `d654e0f2d91f07496454e0fcbec2a9b97df37d47` (bug);
- `v3.4.0` = `c817b9b63d40ead1ed023b7663f5ea14f676f4bc` (first release with the fix; the probe
  confirms 3.3.1 has no fence).

Venvs `third_party/venvs/triton-3.3.1` (new) and `triton-3.4.0` (PyPI wheels, no torch).

**The bug.**
- `FenceInsertion.cpp` walks the dot ops and inserts `fence_async_shared` before one whose `a` or
  `b` operand depends on a shared-memory value written by generic code (a `local_alloc` of a
  register tensor).
- Up to 3.3.x the walk skipped everything but `WarpGroupDotOp` (wgmma).
- So on Blackwell a `tc_gen5_mma` (tcgen05.mma) fed by `local_alloc` got no fence: generic
  `st.shared` → `bar.sync` → async-proxy read.
- The PR adds `MMAv5OpInterface` to the walk and drops the `DISABLE_MMA_V3` early exit. Its lit
  test is exactly this shape (two `local_alloc` → `tc_gen5_mma`).
- No wrong output is reported (`upstream_failure` empty).

## Kernel (probes, compile + grep only)

The user kernel is the **upstream** tutorial `python/tutorials/03-matrix-multiplication.py` at
v3.3.1, `matmul_kernel`, compiled for sm_100a with:
- its first CUDA autotune config (128×256×64, `GROUP_SIZE_M` 8, 8 warps, `num_stages` 3);
- unit inner strides as constants and no activation.

The kernels file staged by `triton_bugs_gen.py` is byte-identical for the v3.3.1 and v3.4.0
tutorials. Probe results (opcode greps, also via `build --probe`):

| Candidate | 3.3.1 | 3.4.0 |
|---|---|---|
| tutorial 03 `matmul_kernel` (**chosen**) | 0 fences, 4 `tcgen05.mma` | **2 fences** (peeled iteration + loop), 8 `tcgen05.mma` |
| ours: single-tile `tl.dot` of two `tl.load`s | 0 | 1 |
| ours: K loop of the same, `num_stages` 1 / 3 | 0 / 0 | 1 / 2 |

Opcode order:
- **3.3.1 (not pipelined on Blackwell):** per k step, every thread does `ld.global` and
  `st.shared` for A (62) and B (63), then `bar.sync`, `mbarrier.init`, `bar.sync`, the elected
  thread's 4 × `tcgen05.mma` and `tcgen05.commit`, then all threads `mbarrier.try_wait`,
  `bar.sync`, `mbarrier.inval`.
- **3.4.0 (pipelined, A/B double-buffered, shared 98320 B):** the mbarriers are initialized before
  the loop. Each step runs `try_wait` (previous MMA), `ld.global` A, `bar.sync`, `st.shared` A,
  `ld.global` / `st.shared` B, **`fence.proxy.async.shared::cta`**, `bar.sync`, then the elected
  thread's MMA and commit.

## Site (`ab_stores_to_tcgen05_mma`), user file = the staged `03_matrix_multiplication_kernels.py`

| Role | Code | Line (both) |
|---|---|---|
| source | `a = tl.load(...)` / `b = tl.load(...)` → `local_alloc` for `tl.dot`: `st.shared` | 62, 63 |
| release | `bar.sync 0` before the MMA (Membar) | 65 |
| fence | 3.4.0: after the stores, before that `bar.sync` | 65 |
| sink | `accumulator = tl.dot(a, b, accumulator)`: `tcgen05.mma.cta_group::1.kind::f16` | 65 |

Context lines in the kernels file:
- before: 59 (`for k in range(...)`) and the comment lines 60–61;
- after: 67–68 (pointer advance), then the epilogue (73 cast, 81 `tl.store`).

Matchers:
- source `st.shared` at lines 62, 63;
- sink `tcgen05.mma` at line 65;
- release `bar.sync` / `barrier.sync`;
- entry `matmul_kernel`.

## Other shared-memory accesses and hand-offs in the kernel

- **Prologue:** warp 0's `tcgen05.alloc` writes the TMEM address to a shared slot, then `bar.sync`,
  every thread's `ld.shared` of it, `bar.sync`.
  - fencecut classes the slot write as a generic source (`tmem_alloc`), and the address analysis
    cannot separate it from the MMA's descriptor operands.
  - This gives a **background** finding in both versions: Relaxed pair, Strict hand-off at the
    `bar.sync` after the alloc, and Issuer.
- **Accumulator init:** `tcgen05.st` (zero) + `wait::st` + `bar.sync`. Tensor memory only, not a
  shared access.
- **mbarriers:** `mbarrier.init` / `try_wait` / `inval` and `tcgen05.commit` (arrive). These are
  syncs in the checker's model.
- **WAR:** the MMA reads A/B (async), then the next step's `st.shared` overwrites them. This is
  ordered by the commit → mbarrier wait (→ `bar.sync`). It is async → generic, so not a site.
- **Epilogue:** `tcgen05.ld`, then the layout conversion for the store through shared at offset 0
  (`st.shared` / `bar.sync` / `ld.shared`, line 81), `st.global`, `tcgen05.dealloc`.
  - No async op follows, but the `bar 0` hub lets the epilogue `st.shared` reach the MMA (the
    epilogue barrier → hub → the MMA's barrier).
  - That is a **background** false positive in both versions (Relaxed sync-layer pair, Strict at
    the epilogue barrier, Issuer).
- Triton emits **no `tcgen05.fence::after_thread_sync`** in either version, so the checker notes
  `TC1-unmarked` (1 / 2).

## The fix and its readings

- 3.4.0's fence is unpredicated, so every thread runs it after its own stores and before the
  `bar.sync` that hands the tiles to the elected issuer. This is the writer-side "fence, then
  barrier" order.
- It satisfies **Relaxed** (M★) and **Strict** (MT: each writer fences before the release).
- It does not satisfy **Issuer**: MI wants a fence after the issuer's acquire.
- `fix_satisfies = {after: (relaxed, strict)}`.

## Prediction (from the PTX models)

Models `tests/bugmodels/b6_triton_6405.{before,after}.ptx` (sm_100a, 124 / 150 lines):
- one `st.shared` per operand and one `tcgen05.mma` per step;
- shared offsets come from the allocation sizes, not from the PTX;
- in the after, the barrier and phase each step waits on are assumed: the opcodes do not show them.

fixdiff: `predicate` method (3.4.0 pipelines the loop), 8/8 cells.

| site cells | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before (3.3.1) | U (pair, layer po) | U (handoff at the `bar.sync` before the MMA) | U (same-thread; issuer via every barrier) | U |
| after (3.4.0) | **c** | **c** | U (issuer via the `bar.sync` before the MMA) | U |

**Changed set:**
- all four items are in-site disappearances: the Relaxed pair, the Strict hand-off, and two Issuer
  heads (same-thread, and issuer via the earlier barriers);
- `BUG.changed = ()`.

**Background:**
- Strict 2 (the `tcgen05.alloc` slot hand-off and the epilogue store hand-off);
- Issuer 1;
- the alloc-slot and epilogue Relaxed pairs (sources at lines 7 and 81) share the MMA's head with
  the site pair. The site sources leave that head, so it is not background, while those two
  sources stay in both versions and are not changed items.

The after's verdict stays "unfenced" in all readings because of these background findings. The
site cells are as above.

## Risks

- **3.4.0 also restructures the loop** (pipelining, double buffering). The real PTX differs by more
  than the fence, but the site's lines and opcodes are stable (probe).
- **Volume of the real code.** The real code has 32 + 64 `st.shared` per thread per step and
  predicated (masked) `ld.global`s. They are all sources with the same lines.
- **Strict c relies on no `bar.sync` sitting between the stores and the fence.**
  - In 3.4.0, the `bar.sync` at line 62 comes before the A stores (after the A loads), so it is not
    a release for them.
  - If the real PTX put a barrier between the B stores and the fence, Strict would become U.
- **The tutorial is the stock example.** Any Blackwell user of the tutorial on 3.3.x ran this
  kernel. The bug is easy to explain.

Time: about 35 min (venv, PR patch and lit test, 3 probe kernels, models, record, note).
