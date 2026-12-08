# Report draft: FlashInfer general MSA NVFP4 decode family (C4), generic `st.shared` → `tcgen05.mma` with no proxy fence

*Draft, 2026-12-06. Revised 2026-12-07 after review and the J2-J3 results. Nothing has been posted; the author posts by hand.*

## Internal header (for the author; do not post)

**Target.** `flashinfer-ai/flashinfer`, file `csrc/msa_decode_nvfp4_specialized.cu`, namespace `general` (`kernel_msa_decode_nvfp4_kv_paged`), at main `5013c18`. That file is byte-identical to #6138's fix `84eb132`, and v0.7.6.post1 has the same code.

**Verdict: a calibrated null on 2 B200 UUIDs.** Source: `results/candidates-score-flashinfer.md`, from the frozen scorer.

| arm | shape | result |
|---|---|---|
| general `none` | g64, g128, t128, b32, b16, t64 | 0 disagreements in 319,988 calls each (smoke 0 too) |
| general `patched` (measured patch) | the same | 0 |
| bound | per call, per shape | 9.4e-6 (95 %) |
| positive control: #6138's pre-fix pinned kernel (`f77a20b`) | b128 | 389/69,988 (0.56 %; upstream 0.63 %) |
| | b64 | 36/69,988 (0.051 %; upstream 0.1 %) |
| | b33 | 0 |
| #6138's fixed kernel | all | 0 |

- Disagreements were whole CTA output blocks.
- Jobs: J2 `26a34789…-u1` on `GPU-02f12063…`; J3 `1196dcac…-u1` on `GPU-51646b77…`. Driver 595.112.07.
- Harness loop time, which is not a benchmark (J2, smoke-sized): the 4-fence patch costs +1.4 to +2.3 % per call on the general family (g128 67.35 → 68.93 µs; t128 36.81 → 37.60 µs). #6138's fence costs the pinned family +5-6 % in the same loop.

**What exactly was measured (review item 5).** Every shape went through the **C++ host entry**, not FlashInfer's Python planner.
- **g64 / g128:** tp-1 heads (64 q / 4 kv) with `max_blocks = 64`. That takes them off the pinned envelope into general split 1, the same instantiation `<1,true,false,true>` that a tp-2 call at batch 128 uses.
- **t128 / t64:** tp-2 heads (32/2) at `max_blocks = 128`. t128 is split 1; t64 is split 2, clustered.
- **b32 / b16:** tp-1 at split 2 and 4, clustered (#6138's general rows).
- Harness code: `stress/p11/flashinfer/` (README, `harness.cu`, `run.py`).

**Text choice.** Text B (the informational note) is the one to keep.
- Text A, the PR description written for the "confirmed" case, does not apply under a null and was deleted.
- The untested torch reproducer was also removed: it produced none of the data.
- If you prefer a PR over an issue, text B's patch paragraph can become the PR body.

**Patches**
- `results/candidate-patches/flashinfer_general.measured.diff` (sha256 `e9650c36…`): what J2-J3 ran. It adds four `fence_proxy_async_smem()` before the four operand hand-offs.
- `results/candidate-patches/flashinfer_general.diff` (sha256 `99439c74…`): **proposed**. It is the measured patch plus one line after the `:1131` barrier, `asm volatile("tcgen05.fence::after_thread_sync;");`, in the pinned family's order (`:1877-1879`). **The measured build did not include this line.**
  - **Form.** It runs unconditionally in every thread, as in the pinned family.
  - **Why not the `if (warp == 0)` braces form.** A first try, `if (it + 1 < nbatch) { __syncthreads(); if (warp == 0) …; }`, added branches and changed the opcode multiset in all 24 general functions. The unconditional form does not.
- **Checks of the proposed patch, against the measured patched build** (same CUDA 13.5 container, the same flags as `stress/p11/flashinfer/build.sh`, `docker --memory=6g` via `heavy.sh`; `build/stress/p11/r2/fi_patched3/`):
  - **SASS** (`build/stress/p11/r2/sass_cmp_ops.py`):
    - pinned: 6 of 6 functions have an identical opcode stream;
    - general: 21 of 24 have the same opcode multiset, only reordered; the other 3 gain only 8 alignment `NOP`s at the function end.
    - So `tcgen05.fence::after_thread_sync` itself emits no instruction.
    - Each general function still has exactly 4 `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` pairs, as does each pinned function.
  - **PTX:** +1 `tcgen05.fence::after_thread_sync` per general entry (96 → 120 in total); proxy fences unchanged (96 general, 24 pinned).
  - **`fencecut check --reading all`** (PTX sha256 `7d83f62c…`): finding counts are identical to the measured patch in all 30 entries, so there is no new finding.
    - TC1 status is unchanged: 16 MMA sinks per general entry are tagged `TC1-unmarked` before and after.
    - That tag is a path-insensitivity artifact. The existing markers at `:939`, `:976` and `:1090` sit under warp tests (`if (warp == 0)`, `warp < 8`, `warp < 4`), and the checker does not match those with the MMA's own `warp == 0 && elect_sync()` guard. The pinned family's markers are unconditional, and it shows 0.
- **Site 2 (`:997`) is redundant under the model's rule** (review item 6). Checked: a build without it (`build/stress/p11/r2/fi_nosite2/`) gives identical Relaxed findings in all 24 entries.
  - Every thread runs the site-3 fence after its V stores and before bar 2, and bar 2 is V's route to the PV MMA.
  - Strict gains one finding per entry: the V stores at the `:997` barrier.
  - Site 2 stays in the patch because it was measured, and the text says it may be dropped.
- **Checker on the measured patch** (from the first draft): no finding with an operand-store source (`:746`, `:747`, `:931`, `:1059`) remains in any of the 24 general entries, under Relaxed or Strict.
  - The remaining findings are non-operand scalars (`sPT`, `sTokenBase`, `sPageOff`, `sNpages`), post-loop epilogue writes reached only through the checker's merged `bar 0` node, and the `tcgen05.alloc` slot.
  - Script: `build/stress/p11/r2/fi_cmp.py`.

**The SASS counting command** in the text pairs `MEMBAR.ALL.CTA` with the `FENCE.VIEW.ASYNC.S` right after it (review item 4). On main it prints 0 for all 24 general functions and 4 for all 6 pinned ones.

**Derived, not quoted.** The thresholds "split 1 from batch 65 at tp 2, from 129 at tp 4" are my derivation from the split rule (`:1263-1272`). The tp-2/tp-4 "SERVING path" phrase is verbatim from the test file at `5013c18` (`tests/msa_ops/test_msa_nvfp4_decode_sm100.py:27-31`); it was checked in review.

**Confidence**
- **High**, given TC1, that by the text nothing orders the general family's operand stores before the MMA reads.
- **High** that the SASS has no proxy fence there.
- **High** that the general family showed no disagreement in our harness, where #6138's pinned bug did.
- The new `after_thread_sync` observation is by the text only, and nothing measured depends on it.

**Open questions for the author**
- Post at all? The maintainers decided once already. The note's value is the calibrated null, the next-K `after_thread_sync` gap, and a ready patch if they want the families aligned.
- Mention the harness cost numbers (loop time, not a benchmark)?

**Word count.** Text B is about 520 words counting the title, both quotes and the table (about 400 of prose; the 350 target was not quite met), plus the code block.

---

## Text B: informational note (bug-report form)

**Title:** `[MSA NVFP4 decode] general family: operand stores reach tcgen05.mma without fence.proxy.async; measured clean, patch available (follow-up to #6138)`

**Before submitting.** [x] I searched existing issues. #6138 and #6125 cover the pinned family.

**Environment.** 2 × B200 (driver 595.112.07). `csrc/msa_decode_nvfp4_specialized.cu` at `5013c18` was built with CUDA 13.5 and the JIT's flags and called through its C++ host entry, not through `flashinfer.collect_env`'s environment.

### Bug description

#6138's reviewer note says:

> The MSA **general** family has the same generic-store → `tcgen05.mma` pattern without a proxy fence, but it measured 0/3,000 on both GPUs, so it is left alone here.

We measured it too and **saw no failure**. This note adds the measurement, one route detail and a patch, in case you want the families aligned.

**Route (main).**
- Q (`:931`) and K (`:917`, `:1111`) reach QK `mma_f8` (`:951`); V (`:965`) and P (`:1059`) reach PV (`:1095`).
- In between there are only barriers and `tcgen05.fence::after_thread_sync`. §9.7.18.6.5: "Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the async proxy."
- As in #6138, we assume `after_thread_sync` gives the MMA its issue ordering. §8.9.1.1 gives that ordering to `cp.async`, `cp.async.bulk` and `cp.reduce.async.bulk`, excepts `wgmma.mma_async`, and does not mention `tcgen05.mma`.

**The next-K hand-off also lacks `after_thread_sync`.** After the first iteration, the next-K stores (`:1111`) reach the QK MMA through `__syncthreads()` (`:1131`) and the back edge. The family's `after_thread_sync` at `:1127` comes before that barrier, and none follows it. The pinned family uses `fence_proxy_async_smem(); __syncthreads(); tcgen05.fence::after_thread_sync;` (`:1877-1879`).

**SASS (CUDA 13.5, sm_100a).** On main, all 24 general functions have 0 `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` pairs, and all 6 pinned functions have 4:

```
cuobjdump -sass <cubin of this TU> | awk '/Function :/ {f=$3} /MEMBAR.ALL.CTA/ {m=1; next}
  /FENCE.VIEW.ASYNC.S/ && m {p[f]++} /UTCQMMA/ {q[f]++} /\/\*[0-9a-f]+\*\// {m=0}
  END {for (k in q) print p[k]+0, q[k], k}' | sort -k3
```

**Measurement.** A standalone harness calls the TU's host entry repeatedly with your test's input construction, and compares each call's output blocks with a reference call. Pooled over two B200 GPUs:

| | calls per shape | disagreements |
|---|---|---|
| general, as shipped: split 1 (tp-1 heads, `max_blocks` 64, b64/b128; tp-2 heads, b128), split 2 (b32; tp-2 b64), split 4 (b16) | 319,988 | **0** (≤ 9.4e-6 per call, 95 %) |
| general + the 4 fences below | 319,988 | 0 |
| pinned before #6138 (`f77a20b`), b64 / b128 | 69,988 | 36 / 389 (whole CTA blocks) |
| pinned at main | 69,988 | 0 |

#6138's table has no general split-1 row; here it is 0 too.

**Patch (attached).** It calls `fence_proxy_async_smem()` before the four operand hand-offs (bar 1, `:997`, bar 2, `:1131`) and adds `tcgen05.fence::after_thread_sync` after `:1131`.
- The measured build had the fences but **not** that last line, which emits no SASS instruction.
- The fences cost +1.4 to +2.3 % per call in our harness loop, against +5-6 % for #6138's fence on the pinned family.
- The `:997` fence looks redundant, since every thread fences again before bar 2, so it could be dropped.

We found this with fencecut, a research PTX checker for missing `fence.proxy.async`. This note was drafted with AI assistance and checked by the author against the source, the PTX and the SASS.
