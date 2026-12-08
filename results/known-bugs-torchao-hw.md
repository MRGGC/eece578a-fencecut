# Known-bugs study, hardware test: the real torchao #4278 kernel on H100

*2026-12-06. Rules: the known-bugs pre-registration `results/p8-prereg.md`, section "GPU test", frozen before any held-out build, with deviations D1–D3 and the GPU addendum, all written before the first job (prereg sha256 after the addendum: `c4aef9f1…86e1`). Harness: `stress/torchao_rearrange/`. Raw results: `results/raw/runpod/<job id>/result.json` and `captures.jsonl`.*

## Question

torchao's pre-fix kernels (`mx_block_rearrange_2d_M_groups.cu` at `00ef369`) scatter scale bytes into shared memory with generic stores in every thread, then `__syncthreads()`, then a `fence.proxy.async.shared::cta` in every thread, then thread 0 issues TMA bulk stores (shared → global). M★ (Relaxed) and MI (Issuer) accept this placement; MT (Strict) says each writer must fence **before** the hand-off. The merged fix (`de873d1`) swaps the fence and the barrier. Does the shipped placement ever send stale shared memory on an H100?

This is our sm_90a build of torchao's source. Upstream builds the file for sm_100 only, so this is not torchao's shipped binary.

## What ran

| | |
|---|---|
| Kernels | primary: pipelined `mx_blocked_layout_2d_M_groups_kernel<64,4>`, grid (2, 68), 512 threads, 4 chunks per CTA, double-buffered, TMA loads and stores; secondary: simple `mx_blocked_layout_2d_simple_kernel<32>`, grid (2, 260), 256 threads, one chunk per CTA |
| Shapes | pipelined 32768 × 128 scale bytes (K = 4096); simple 32768 × 44 (K = 1408); 4 equal groups |
| Arms | **stripped** (only the site fence removed: pipelined `:322` ×2, simple `:789`); **before** (as compiled); **after** (fence moved before the barrier; fence ordinals equal to our real after build); **control** (after, with one scatter store skipped: 512 stale tiles per launch) |
| Build | `ptxas -arch=sm_90a -O3 -lineinfo` (CUDA 13.5); bundle digest `069b02ca…b25b`; the four cubins' sha256s match the manifest in both jobs |
| SASS check | passed (D1's condition): fence pairs `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` between the last scatter `STS` and the first `UBLKCP`: stripped `BAR`; before `BAR, MEMBAR, FENCE`; after `MEMBAR, FENCE, BAR`. Simple arms identical as text apart from the fence pair; pipelined arms differ by a 1–2 instruction ptxas reschedule (D1) |
| Per launch | fresh seeded random input; output prefilled with 0xA5; every output byte compared with a pure-Python reference; arms interleaved in a seeded shuffle; round 0 discarded |
| N | 1,000 counted launches per arm per kernel per job |

## Jobs

| job | GPU UUID | driver | elapsed | cost |
|---|---|---|---|---|
| `330c7230…-u1` (seed 4278) | `GPU-8f3acb1d-1d94-299c-2e58-aac85c3990d1` | 595.112.07 | 170 s | $0.305 |
| `dd0112e8…-u2` (seed 4279) | `GPU-5508204a-882d-2f3e-b825-024f36edff78` | 595.112.07 | 174 s | $0.312 |

Both H100 80GB HBM3 (132 SMs), submitted concurrently; **two different GPU UUIDs, so the pair is a replication**. Total $0.62 (ledger $9.24 of $30). SM clock 345 MHz idle at the start of each job, 1980 MHz at the end.

## Void checks (none triggered)

- SASS check: passed.
- No hang, no CUDA error, no timeout; no kernel stopped short of N.
- Reference vs after arm on the discarded first launch: equal, both kernels, both jobs.
- **Control caught in 1,000 of 1,000 launches**, both kernels, both jobs, with exactly 512 wrong tiles in every launch. Signatures of the first 50 classified control launches:
  - pipelined: 25,600 of 25,600 tiles (i), all fully raw (both jobs);
  - simple: (i) 23,039 and 23,550 of 25,600 tiles (90 % and 92 %); the rest (iii). The stale contents come from older launches or the other kernel, which D2's simple (i) rule does not index; so a simple-kernel "no window" is weaker than a pipelined one.

## Results

Wrong launches of 1,000 (any signature), per job:

| kernel | arm | job 1 | job 2 | tiles compared per job |
|---|---|---|---|---|
| pipelined | stripped | 0 | 0 | 8,192,000 |
| pipelined | before | 0 | 0 | 8,192,000 |
| pipelined | after | 0 | 0 | 8,192,000 |
| pipelined | control | 1,000 | 1,000 | 8,192,000 |
| simple | stripped | 0 | 0 | 2,816,000 |
| simple | before | 0 | 0 | 2,816,000 |
| simple | after | 0 | 0 | 2,816,000 |
| simple | control | 1,000 | 1,000 | 2,816,000 |

Median kernel time: pipelined about 16 µs, simple about 13 µs, equal across arms.

## Outcome under the frozen rules

- **No window found** in either kernel: the stripped arm was never wrong (a window needs (i) in ≥ 3 launches in each of 2 jobs). By the rule fixed before the job, **before and after are uninformative**.
- Before and after: 0 of 1,000 in each job and kernel (≤ 3/1,000 at 95 %; 0 of 2,000 pooled over the two GPUs, ≤ 1.5/1,000).
- **Prediction:** pipelined, a window exists: **not confirmed**. Simple, no window: as predicted.

## What this does and does not say

- **Can say:** in 2,000 launches per arm per kernel on two H100s, torchao's rearrangement kernels never sent stale shared memory through the TMA store, even with the site fence removed (only a `bar.sync` between the generic scatter and thread 0's `cp.async.bulk` store). The control shows the harness catches a stale tile in every launch.
- **Cannot say:** that the shipped (barrier, then fence) placement is safe, or that MT's race is unreal for this shape. The stripped arm sets no lower bound on the window: none was observed at this configuration (short 13–16 µs kernels, 136 and 520 CTAs, no co-resident bystander load; the harness has none). Nothing here distinguishes M★/MI from MT.
- **For the report:** the proposal's "fails before the fix" cannot be shown for torchao. Even the kernel with no site fence did not fail here, so the torchao fix is a model-compliance fix with no observed hardware failure, consistent with the forum's account (a sweep, no wrong output reported).
- Compared with the production-kernel study: its stripped CUTLASS GEMM (every proxy fence removed) gave wrong output whenever a persistent CTA ran more than one tile (`results/production-hw.md`). That is a different kernel and hand-off, with every fence removed rather than one. This negative result is specific to a generic store → `bar.sync` → TMA bulk store hand-off at this configuration.
