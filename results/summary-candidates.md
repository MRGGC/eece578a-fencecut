# Bug-candidates study summary: verifying the bug candidates (2026-12-06 – 07)

The bug-candidates study asked which of fencecut's bug candidates are real bugs worth reporting. It took each candidate through an evidence ladder: still upstream? → real in today's code (source route, PTX, SASS window)? → can the instruction shape go stale on this GPU (twin or cited litmus rows)? → does the real kernel fail against a patched arm, next to a known-failing control? → fix and report. The standard: a well-structured code-level argument is enough for a report; hardware strengthens it but does not gate it. The verdict and GPU-job tables are below; the job scores are in `results/candidates-score-*.md`.

**Nothing has been posted.** The drafts in `results/candidate-reports/` are for the author, who decides and posts by hand.

## Verdicts

| id | candidate | verdict | hardware | draft |
|---|---|---|---|---|
| C1 | CUTLASS ex77 `correction_empty`: stage-0 zeros (`mainloop:1208`) → `producer_commit` (`:1224`) → epilogue TMA store, no `fence_view_async_shared()` (stage 1 and `correction()` have one) | **spec-level**, under TN1 | no new job; bug-hunt stress test: 0 of 1.3e8 hand-offs on B200 | `cutlass_ex77.md` |
| C1b | same function: stage 1 written (`:1227`) before its `producer_acquire` (`:1229`) while the previous tile's stage-1 TMA store may still read it (persistent scheduler) | **ordering bug by the PTX text**; needs no memory-model assumption (it writes a stage it has not acquired) | bug-hunt stress test, retrospective: 0 of 7,113,600 windows (not pre-registered) | `cutlass_ex77.md` (same issue) |
| C3 | ThunderKittens rotary: `ldmatrix` still pending at the lane-0 `arrive(inputs_finished)` → producer TMA reload of the slot | **spec-level**, under TN1 | see J1 below: the shape goes stale only with an immediate reload under in-CTA stress; with rotary's timing, clean | `tk_rotary.md` |
| C4 | FlashInfer general MSA decode family: operand `st.shared` → `bar.sync`/`__syncthreads` → `tcgen05.mma`, no proxy fence | **spec-level**, under TC1; **calibrated null on 2 B200s** | see J2–J3 below | `flashinfer_general.md` (informational note, text B) |
| C2 | TileLang 0.1.16 FA sm_100a | **withdrawn**: already reported (#3529 open, PR #3537 open) | #3529's reproducer used as the H100 existence control | – |
| C5 | TileLang GEMM epilogue left unfenced by #1850 | **withdrawn**: already reported (#4639, PR #5283); the `wait_group` side note is 0.1.9 only | – | – |
| C6 | DeepEP LL `meta_buffers` | **withdrawn**: file deleted on main | – | – |

Patches (`results/candidate-patches/`): `cutlass_ex77.diff` (FMHA only; the identical MLA forward lines are named in the report, not patched: `cutlass_ex77.with-mla-unbuilt.diff`), `tk_rotary.diff` (the `rotary_fenced` arm tested in the bug-hunt stress test), `flashinfer_general.diff` (proposed: the 4 measured proxy fences plus a `tcgen05.fence::after_thread_sync` after `:1131`) and `flashinfer_general.measured.diff` (the build the GPU jobs ran).

## GPU jobs (frozen bug-candidates pre-registration `results/p11-prereg.md`, scorer `eval/p11_score.py`; one deviation, Dev-1)

| job | GPU (UUID) | result | cost |
|---|---|---|---|
| J1 attempt 1 | H100 (`GPU-8fdea78e…`) | smoke failed: our as-rotary twin faulted (a producer synchronization bug in our harness, fixed as Dev-1) | $0.033 |
| J2 | B200 (`GPU-02f12063…`) | valid; positive control reproduced; general family 0 at all 6 shapes | $0.247 |
| J3 | B200 (`GPU-51646b77…`) | valid; positive control reproduced; general family 0 at all 6 shapes | $0.817 |
| J1 attempt 2 | H100 (`GPU-8fdea78e…`) | valid; G1 not met | $0.150 |
| J4–J6 | – | gated off by the frozen rules (no general disagreement; G1 not met) | – |
| **total** | | | **$1.25 of this study's $6 cap** (ledger $14.92 of $30) |

**J1 (H100, `results/candidates-score-hopper-war.md`).**
- **Existence control:** TileLang #3529's own kernel was wrong in 4,662/4,662 launches as generated, 0/4,662 with a fence before the arrive, 0/4,662 precise. Our setup sees this WAR mechanism in a real kernel.
- **Anchor:** CPSC 521's litmus `war/none` under W was weak in 60/60 launches; `pf_r` 0/60.
- **Twin of rotary's shape** (`LDSM.x4` pending at a lane-0 arrive → TMA reload; NLD 4 and 8):
  - tight timing: **stale in 1,135/1,135 launches under in-CTA stress** (all bad registers classed stale; `fenced` 0/1,135); 0/2,641 quiet;
  - rotary's timing: 0/14,689 quiet, 0/14,481 under the same stress (95 % bound ~2.1e-4 per launch). By static count its producer is up to ~64 stall cycles slower than rotary's (Dev-1), so it is slightly less aggressive than rotary.
- **Co-residency:** a traffic CTA never overlapped a rotary CTA (0 in every pilot configuration), so condition X could not be applied, and G1 was not met: no rotary job. The in-CTA stress changes rotary's SASS and cannot be applied to it.

**J2 + J3 (B200 × 2, `results/candidates-score-flashinfer.md`).**
- **Positive control:** #6138's pre-fix pinned kernel disagreed in 389/69,988 calls at b128 (0.56 %; upstream 0.63 %) and 36/69,988 at b64 (0.051 %; upstream 0.1 %), 0 at b33; the fixed kernel 0 everywhere. Disagreements were whole CTA output blocks.
- **Candidate:** the general family (`none`) had **0 disagreements in 319,988 calls per shape** at g64, g128 (split 1, tp-1 heads, `max_blocks` 64), t128 (split 1, the tp 2 serving head counts 32/2), b32, b16, t64 (clustered); `patched` 0. Bound 9.4e-6 per call per shape, about 100× tighter than upstream's 3,000-call rows.
- **Cost of the fix (harness loop time, not a benchmark):** +1.4 to +2.3 % per call on the general family; #6138's fence costs the pinned family +5–6 % in the same loop.

## What the study found beyond the original candidates

- The CUTLASS MLA forward mainloop has the same `correction_empty` code (`sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp:1178-1239`, identical to FMHA `:1184-1245`).
- In the FlashInfer general family, the next QK MMA after `:1131`'s `__syncthreads` has no `tcgen05.fence::after_thread_sync` after the barrier (`:1127`'s comes before it; `:939` is outside the loop); the pinned family orders fence → barrier → `after_thread_sync` (`:1877-1879`).
- FlashInfer's own test file calls the general family "the tp 2 (32/2) and tp 4 (16/1) SERVING path", so the unfenced hand-off runs on every decode step at those ranks.

## Limits

- No candidate failed on hardware; "spec-level" verdicts rest on the PTX ISA text and the model assumptions TN1 (tensor TMA ordered like bulk copies) and TC1 (`tcgen05.mma` likewise), stated in each report.
- The FlashInfer oracle compares repeated identical calls; a stale read equal to the previous identical call's bytes would be invisible.
- The C1b hardware null is retrospective; the MLA hunk and the added FlashInfer `after_thread_sync` were not built into a GPU run.
- The H100 results come from one UUID.

## Tool follow-ups (not done in this study)

- **C1b is invisible to fencecut:** `--async-generic` ignores N in `cp.async.bulk.wait_group N` (`asyncgen.py:_first_waits`). Model the N most recent bulk groups as still reading.
- The rotary `stmatrix` false positive (disjoint buffers) still makes the rotary verdict read "unfenced" after the patch.
