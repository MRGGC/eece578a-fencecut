# P6 pre-registration: fencecut's output of production kernels on H100 and B200

*Frozen 2026-12-05, before any P6 GPU job. Drafted by the CUTLASS agent; the TileLang part, the
coordinator's decisions and the bundle hashes were added at freeze. After this point only "Deviations"
may change. Plan: `personal/p6-plan.md`, Part 2.*

Bundle hashes (frozen; each `part.json` holds the sha256 of every file of its part, checked on the
worker before anything runs):

| bundle | file | sha256 |
|---|---|---|
| p6_h100 | cutlass_h100/part.json | `7023576bb3bfe8c926b3e2c055db0b3937edb7ff2c4c4554f02e9c93da22ab4a` |
| p6_h100 | tilelang_h100/part.json | `72c72283a117d928699db9a8bdc237ea07e433a78004751d109db7708ce20a5b` |
| p6_h100 | parts.json | `5a2a43c91ce31aa9354c864bf40e1e182b457986809cab25b3dbd7ba7e03e284` |
| p6_b200 | cutlass_b200/part.json | `8753ca52d14bc30ad17a71b0a6666149e707a82a9748cb733511ae91f231beae` |
| p6_b200 | tilelang_b200/part.json | `d7f6824debe4718c3d90b9b6bf2ef5661aee9b50fc5665d668f0565831e81e0a` |
| p6_b200 | parts.json | `e4462a38de64b70e1bb8a8784efa3c3ef8c70c0b3f169703c7c2ea0d7e37e99d` |
| both | run_all.py | `035500eec415d3dd43b0c4fdac31dcc8e55d4859162ebd41b50bc67b8d691ce7` |

## Question

Does fencecut's rewritten PTX of production kernels change anything except the fences? P6 does not
test whether the fences are *enough*. P6a does that, on litmus tests where the race shows.

## What runs

Each kernel is one host program, built once in the CUDA 13.5 container (`hw/ptxswap/kit.py`).
Each variant swaps only the arch-specific PTX and replays nvcc's steps from `ptxas` on. The host code
is the same in every variant.

Every shipped binary, the original included, is packaged the same way: the host fatbinary holds the
cubin uncompressed and leaves out the arch-specific PTX image (`core.ship_steps`). The shipped
original (`base`) is the kept PTX replayed this way; its cubin equals nvcc's original cubin byte for
byte (a build gate). This lets xz share bytes between variants, so the job bundle stays small. The
driver loads the `sm_90a`/`sm_100a` cubin in every case; the generic `compute_90`/`compute_100` PTX
stays in the fatbin, unused on these GPUs.

| GPU | Kernel | Variants (distinct PTX only) | Runs |
|---|---|---|---|
| H100 | GEMM coop_c1, pingpong_c1, coop_c2 (`corpus/src/cutlass_gemm.cu`) | original ×2, every distinct changed output of repair rr/rs/rd/rs-unw and optimize or/os/od/unw/at-use, stripped | 3 shapes × 3 seeds |
| H100 | CUTLASS ex49, ex52 (#3721), ex55 | the repairs that change the PTX (ex49: defensive only) | ≥ 2 sizes; ex52 and ex55 in all 3 modes |
| B200 | GEMM sm100_1sm_c1, sm100_2sm_c2 | as for the H100 GEMMs | 3 shapes × 3 seeds |
| B200 | CUTLASS ex71, ex77 | the repairs that change the PTX | ≥ 2 sizes; ex77: every reachable mask, varlen, persistent |

Distinct variants built (equal outputs are deduplicated; `a=b` means the same PTX):

| Kernel | Variants |
|---|---|
| coop_c1 | rd(=od), or, oa, stripped |
| pingpong_c1 | rd(=od), or, oa, stripped |
| coop_c2 | rd(=od), stripped (relaxed and strict change nothing) |
| ex49 | rd (relaxed and strict change nothing) |
| ex52 | rr, rs(=rd=rsu) |
| ex55 | rr, rs(=rsu), rd |
| sm100_1sm_c1 | rr(=or=ou), rs(=rsu=os), rd(=od), oa, stripped |
| sm100_2sm_c2 | rs(=rsu=os), rd(=od), stripped |
| ex71 | rr, rs(=rsu), rd |
| ex77 | rr(=rs=rsu), rd |

The exact variant list per kernel is in `build/jobs/p6_parts/cutlass_<gpu>/plan.json`, and its
provenance (fencecut pairs, SASS fence counts, A/A) in `provenance.json` next to it.

**GEMM shapes** (M×N×K, tile 128×128×64): 2048³ (full tiles); 1000×1992×1048 (partial tiles in M,
N and K); 4096×4096×64 (one k-tile: epilogue-heavy). Seeds 1, 2, 3. Five timed iterations per run.

**Order** per (GEMM, shape, seed): original, original, then each variant. Examples: original, then
each variant, per size.

## Build gates (checked before packaging; the packager refuses a kernel that fails one)

1. The device PTX of the five GEMM configs is byte-identical to the corpus PTX after the host-only
   change to `cutlass_gemm.cu` (`hw/ptxswap/gemm_ptx_gate.py`).
2. The container's kept PTX equals the corpus PTX except for debug info: `.file` paths, and for the
   examples also `.loc` line numbers inside host libstdc++ headers. The corpus PTX swapped into the
   same build gives the same SASS as the original, instruction for instruction.
3. A/A: the identity swap, replayed exactly as nvcc ran, reproduces the original binary byte for
   byte; `base` has the original's cubin byte for byte; every shipped binary embeds its cubin.
4. Per variant, fencecut's placement (added sites, kept, removed, cost, fences) equals its row in
   `results/place.jsonl` (strict-unweighted: `results/place-strict-unweighted.jsonl`).
5. Per changed kernel function, the SASS `FENCE.VIEW.ASYNC` count before and after equals the
   P4 record, every fence address P4 recorded is a fence here, and every other function keeps its
   fences. Repair variants also pass `fencecut/sasspos.py` (each added fence a MEMBAR+FENCE pair in
   its gap, waited on by its hand-off). P4 gates sasspos on every suite but CUTLASS, where it is
   report-only; a sasspos problem passes here only if P4 recorded the identical problem for the same
   entry and pair. One case: ex55 `rd`, one MixedInput entry ("memory/sync order differs beyond
   fence pairs": ptxas schedules one `LDS.U16` differently), identical to P4's record.
6. sha256 of every binary is recorded at build time and checked on the worker before anything runs.

## Pass bar (per variant case)

- **GEMM:** the run exits 0; D equals the exact reference bit for bit after the first GEMM and after
  every timed iteration (D is reset to NaN before each); and D's hash equals the original's for the
  same shape and seed.
- **Examples:** the run exits 0 and prints its own verification line the expected number of times
  (ex49 7× ": Passed", ex71 10×, ex52 "Passed validation", ex55 "Disposition: Passed", ex77 12× "[OK]"),
  with no failure line. The original must pass the same run, or the case is a harness problem, not a
  variant failure.
- **No hang:** each run has a timeout (GEMM 40 s, examples 90–120 s). A timeout fails the case.
- **GPU UUID** recorded (`nvidia-smi`, else `cuDeviceGetUuid`).

A kernel × GPU **passes** when every variant case passes, determinism holds and the self-test holds.

## Determinism and self-test

- The two original runs per (GEMM, shape, seed) must give the same D hash. If they do not, that
  kernel falls back to "equal to the exact reference" alone (the inputs are in {−1, 0, 1}, so the
  reference is exact), and the report says so.
- Self-test: seeds 1 and 2 must give different D hashes for every (GEMM, shape). Otherwise the
  bitwise comparison is vacuous, and the GEMM result is reported as uninformative.

## Stripped arm (sensitivity probe)

`stripped` comments out every `fence.proxy.async.shared::cta` in the GEMM PTX (the 4 or 8 epilogue
fences; the `FENCE.VIEW.ASYNC.S` that ptxas emits for `fence.mbarrier_init` stays).

- **A mismatch** in any stripped run means the race is observable in production code: "the
  unfenced kernel fails, and every fencecut variant passes" — fails before, passes after.
- **No mismatch** means P6 has zero sensitivity to a missing proxy fence in these kernels. The report
  says so plainly: P6 then shows that fencecut's output changes nothing else, not that its fences are
  needed. That question stays with P6a.

A stripped mismatch is a finding, not a harness failure. It does not fail the part.

## TileLang part (`hw/tilelang/`)

Kernels compiled by TileLang, each run at its corpus shape (the shape is compiled in) through
libcuda/ctypes: H100 `fa_fwd.sm_90a` (original, rs) and #2634 `issue2634_dense` (original, rs, rd);
B200 `fa_fwd`, `fa_fwd_perf` and `fa_fwd_causal` at sm_100a (original, rr, rs, rd, deduplicated
per `manifest.json`). Several seeds; per seed, rounds of original, original, then the variants in a
rotated order; the output is prefilled with 0xFF (NaN) before every launch.

- **Pass:** every variant output equals the seed's first original output bit for bit, the first
  output of each variant matches the stdlib reference rows, and the inputs read back unchanged.
- **Determinism:** the two originals of a round agree bit for bit (else that kernel falls back to the
  reference rows, and the report says so).
- **Self-test:** goldens of different seeds differ.

## Coordinator decisions on the build deviations (2026-12-05, before any P6 job)

1. **Debug-info differences accepted.** For the examples, the container's kept PTX differs from the
   corpus PTX in `.loc` line numbers inside `/usr/include` headers (gcc 13 in the container vs gcc 16
   on the host). That alone is accepted, because gate 2's corpus swap gives SASS identical
   instruction for instruction in every function of every kernel.
2. **ex55 `rd` sasspos accepted as report-only,** because it is identical to P4's recorded problem
   (gate 5).
3. **Shipped packaging accepted:** `base` is compared with each variant, both packaged the same way,
   and `base`'s cubin equals nvcc's original byte for byte (gate 3).

## What is recorded but not claimed

- ms per GEMM (event-timed) and wall seconds per run. Clocks are not locked and runs are few. No speed
  claim (P9 does timing).
- B200 results come from one physical GPU: labelled provisional.

## Not covered

- ex77: the varlen kernels with no mask are instantiated but cannot be reached from the example's
  command line (`--varlen` with `--mask=no` selects the residual mask). 28 of its 32 forward kernels run.
- ex88 (Hopper FMHA) is not in these bundles (its build needs a 12 GB cap, run solo). If it is built,
  it runs as a separate H100 job under the same gates and pass bar: fwd `--verify --d=32,64,128,256 --mask=no,residual,causal --iterations=1` (24× " [OK]  ") and
  bwd `--bwd --verify --d=32,64,128 --mask=no,residual,causal --iterations=1` (15×), from the one
  non-FP8 binary `88_hopper_fmha`.
- Triton is deferred (decision 2).

## Deviations

- **H1 (harness, as the prereg already handles it; 2026-12-05, after the B200 job).** Two ex77 run specs, `b3 h2
  q=k=1000` and the same with `--persistent`, fail in the *original*: 8 `[OK]`, 8 `[FAIL]`. The D=128 no-mask
  kernels fail the LSE reference check (max diff 0.0189 and 0.0180), because the no-mask path needs a sequence
  length that is a multiple of the 128-wide tile, and 1000 is not. By the pass bar these are harness cases, not
  variant failures.
  - The variants `rr` and `rd` print the same OK/FAIL lines and the same LSE differences, to 7 digits.
  - Every ex77 kernel still verifies in the other 6 run specs. The D=128 no-mask kernels pass at q=k=256.
  - The worker's `ok` is False only because of these harness cases. `eval/p6_report.py` reports them apart.

- **E1 (ex88 added; 2026-12-05, before its job).** ex88 was built solo under a 12 GB cap (peak 10.8 GB). Gates:
  - PTX identity: debug info only;
  - A/A, corpus swap, placements and SASS: all pass (`build/hw/ex88/verify.json`).

  It runs as its own H100 job (bundle `build/jobs/p6_h100_ex88`, which holds only an ex88 part) with variants `or`,
  `rr`, `rs` (= `rsu`) and `rd`, and the run specs already listed under "Not covered". Same pass bar.
  - Hashes: `cutlass_h100/part.json` `cf0cd3b57eae519c1b1a70066835f5b4e9ef470c79fd2b883261bd39305ddfe0`;
    `parts.json` `46debbe44adcc056cd761c1d229824676b5e097d299f595dbe64695e3f41179f`.
  - The frozen `p6_h100` bundle and its parts were moved aside while this one was built, then restored. Their
    hashes are unchanged.
- **H2 (harness, the same as H1; 2026-12-05, after the ex88 job).** The ex88 run specs at `b2 h4 q=k=1000` fail
  in the original: forward 16 OK and 8 FAIL (LSE max diff 0.0183), backward 10 OK and 5 FAIL (dQ/dK/dV). The
  no-mask entries need sequence lengths that are tile multiples. These are harness cases.
  - All four variants print the same OK/FAIL lines and the same differences.
  - At the default size every variant passes ex88's own verification: forward 24/24, backward 15/15.
- **E2 (the follow-up, pre-registered 2026-12-05 before its job; suggested by the Fable 5.2 review).**
  - **Setup:**
    - one H100 job, bundle `build/jobs/p6_h100_followup` (`cutlass_h100_followup/part.json` sha256
      `82274a8e0eb32ed84e989aa26daaff8b595709ad78fe064d87e64fc731dc8bc6`; `parts.json`
      `392b9c38d0385f81b32b23adffd49c95307c2ed375f0d2bec9f3a03b66788187`);
    - built by `scripts/p6_followup.py` into `build/hw_followup/`; the frozen parts are untouched.
  - **Shapes:** 1024×2048×1024 (full tiles, 128 tiles), 2000×3992×1048 (partial tiles, 512 tiles) and 2048³
    (256 tiles, a positive control). Seeds 1–3, 5 timed iterations, 2 originals per (shape, seed).
  - **Arms:**
    - `stripped`: no proxy fence;
    - `acqrel` and `or_acqrel`: every `fence.proxy.async.shared::cta` of the original or of `or` becomes
      `fence.acq_rel.cta`; in SASS, MEMBAR.ALL.CTA without FENCE.VIEW.ASYNC.S;
    - `or`;
    - `srr`, `srs`, `srd`: fencecut's relaxed, strict and defensive repairs *of the stripped kernel*. For coop_c1
      and pingpong_c1, `srr` = `or` in PTX, so `or` stands for it.

    SASS order gate: each probe differs from its parent only in the fence pairs.
  - **Predictions and rules:**
    1. **Tiles per CTA (T).** Predicted: `stripped` wrong in 0 of 3 runs per kernel at 1024×2048×1024 (128 tiles
       ≤ 132 SMs), and wrong in at least 2 of 3 runs per kernel at 2000×3992×1048 and at 2048³.
       - *Supported* if both hold for all three kernels.
       - *Refuted* if `stripped` is wrong in any run at 1024×2048×1024, or in no run at 2000×3992×1048.
       - Otherwise *mixed*.
    2. **Which half of the fence matters (V).** From the litmus placebo result, `acqrel` and `or_acqrel` are
       expected wrong wherever `stripped` is wrong.
       - If they are bit-exact in every run where `stripped` is wrong in the same job: "in this kernel the MEMBAR
         half suffices at these shapes". That is a finding, reported as such.
       - Mixed outcomes are reported per kernel and shape.
    3. **Repairs of the broken kernel (R).** `or`, `srr`, `srs` and `srd` must meet the usual pass bar in every run
       (D bit-identical to the original and the exact reference, every iteration).
       - Any wrong run is a failure, with one TRIAGE rerun (fresh seeds 4–6, same arms).
       - If they all pass and `stripped` is wrong in the same job, the statement "fencecut's repair of the unfenced
         kernel is correct where the unfenced kernel fails" holds literally, on one GPU.
    4. Determinism and the self-test as in the main pass bar.
  - **Recorded, not tested:** the wrong-element samples and the wrong-tile counts (new host fields). Nothing is
    claimed about where in the tile the wrong elements fall until the samples are read.
