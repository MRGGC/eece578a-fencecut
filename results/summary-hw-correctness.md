# Hardware litmus and production-kernel studies: what the hardware runs show (2026-12-05)

Hand-written summary of two studies: are fencecut's fences enough on hardware (the hardware litmus study), and
does its output change anything else in production kernels (the production-kernel study)? The tables are in the
generated reports `results/litmus-hw.md` and `results/production-hw.md`. The rules and every deviation are in the
pre-registrations `results/p6a-prereg.md` and `results/p6-prereg.md`. The wording was checked by a review.

GPU spend: 7 jobs, $2.73.

| Hardware | litmus | production kernels |
|---|---|---|
| H100 | 2 physical GPUs | 2 physical GPUs |
| B200 | 1 GPU (provisional) | 1 GPU (provisional) |

## Litmus tests: are fencecut's fences enough?

- **New store-shape placements are clean.**
  - On two H100s, every fencecut litmus placement on a store shape that is new in SASS (22 arms: relaxed,
    strict, strict-unweighted, defensive) gave 0 stale launches in 32 each (95 % upper bound 0.11 per launch).
  - In the same cells, the unfenced kernel was stale in every launch. So was each placement's twin that keeps
    only the MEMBAR half of the fences.
  - B200 shows the same for mpa and tcgen05 (`tca`, 20 new arms, 0/32 each), on one GPU.
- **Predicated fence.** A predicated proxy fence (`@p fence.proxy.async`, compiled to a branch) closes the race
  when it executes (0/24 per GPU model) and not when it is skipped (24/24). Tested on the mpa family.
- **Inherited and untested outputs.**
  - Outputs identical in SASS to a CPSC 521-confirmed hand placement inherit that evidence, at its original
    depth.
  - Load-shape cells (corw, war) are consistent but timing-explained.
  - Many changed outputs are untested (sm_90a 84 of 202, sm_100a 131 of 202): families with no race window on
    hardware.
- **Pair twins and M★.** Every placebo pair twin behaved as the build's relaxed reading predicts (31 of 31).
  This is no counterexample to M★, and it is not a proof.

## Production kernels: does fencecut's output change anything else?

- **Every variant passes.** Every fencecut variant of the production kernels passed:
  - our CUTLASS-based GEMM driver: bit-exact with the original and with an exact reference, every timed
    iteration, 3 shapes × 3 seeds;
  - the TileLang kernels: bit-exact;
  - CUTLASS examples 49, 52, 55, 71, 77 and 88: by their own verification.

  The CUTLASS examples and TileLang kernels have no sensitivity arm. They show that nothing else changed. They
  do not show the fences are needed.
- **The fences are necessary in our GEMM driver.**
  - With every proxy fence removed, the driver writes wrong D whenever a persistent CTA runs more than one tile:
    - H100: 18/18 runs on one GPU, then 18/18 on a second GPU, including a partial-tile shape;
    - B200: 11/12.
  - At 128 tiles (one tile per CTA) it was correct in 15 of 15 runs. The tile-count hypothesis was pre-registered
    and is supported for all three H100 kernels.
  - The wrong values are finite (D is reset to NaN before each run): the TMA store wrote old shared-memory
    contents, in contiguous runs. That is the signature of the async proxy reading shared memory before the
    epilogue's writes reached it.
- **fencecut's repairs of the broken kernel are correct.** In the same job, fencecut's relaxed, strict and
  defensive repairs of the fence-stripped kernel were bit-exact in 9/9 runs each.
  - For two configs the relaxed repair is exactly the relaxed re-placement `or`. It puts one fence at the
    issuing thread after `bar.sync`, the M★ pattern, and it was exact on H100 (two GPUs) and B200 (`oa`, one
    GPU).
  - So for this kernel, on one H100: the unfenced kernel fails, and fencecut's repair of it is correct.
- **Which half of the fence matters depends on the kernel.**
  - Pingpong: keeping only the MEMBAR half (`fence.acq_rel.cta`) still fails in 3/3 runs, so the
    `FENCE.VIEW.ASYNC` half matters.
  - Cooperative: MEMBAR alone was clean in 0 of 18 runs where the stripped kernel failed. After `or` moves the
    fence to the issuer, MEMBAR alone fails rarely (2 of 15 iterations at 2048³).

  So the proxy half is needed in one kernel, and the generic half happens to suffice in the other's original
  placement, on this hardware.

## What we cannot say

- Nothing about speed. Times are recorded, not claimed; the timing study (`results/summary-timing.md`) does timing.
- M★ is not proven: there is no counterexample in any run.
- B200 is not replicated (one GPU).
- Triton was not run on hardware (deferred); the predicated litmus pair stands in for its `@p` fences.
- A clean arm at 16–32 launches shows that it differs from the unfenced kernel. It does not bound a rare
  residual race.
