# Stress test: CUTLASS ex77 FMHA `correction_empty` (2026-12-03)

Candidate: `results/bughunt.md`, "CUTLASS ex77 FMHA: `correction_empty`". Stage 0 of the empty-KV
epilogue buffer is zeroed with generic stores and handed to the epilogue's TMA store through an
mbarrier arrive with no `fence.proxy.async.shared::cta` in between. Weak outcome: the O rows
0-127 of a Q tile of a zero-KV sequence hold stale shared-memory bytes instead of zeros.

Phase 1: harness + one B200 smoke job. The main runs (B and C) follow below.

## Files

| Path | What |
|---|---|
| `stress/ex77_empty/ex77_empty.cu` | stub of `77_blackwell_fmha.cu`: one forward config + the stress loop |
| `stress/ex77_empty/ex77_runner_upstream.inc` | verbatim lines 102-397 and 403-900 of the example (Options, FwdRunner, verify), generated |
| `stress/ex77_empty/overlay_fenced/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp` | upstream + one `fence_view_async_shared()` before the stage-0 commit (upstream `:1224`), generated |
| `stress/ex77_empty/make_inc.sh` | regenerates the two files above from `third_party/` (asserts the guarded lines) |
| `stress/ex77_empty/build.sh` | container build under `scripts/heavy.sh` + `docker --memory=6g --memory-swap=6g` |
| `stress/ex77_empty/sass_check.py` | finds the two `correction_empty` hand-offs in the SASS and checks the fence |
| `stress/ex77_empty/run.py` | worker-side driver: interleaved arms, sensitivity control, `out/summary.json` |
| `build/stress/ex77_empty/<arm>/` | binaries, `build.json` (time, memory peak), `cmd.txt`, `build.log` |
| `build/stress/ex77_empty/bundle/` | the shipped bundle (stripped binaries + `run.py`); sha256 in `bundle.sha256` |

## Configuration (one kernel per binary)

- fp16 Q/K/V, fp16 O, fp32 accumulate, head dim 128, tile 256x128, varlen with `ResidualMask`
  (what the example uses for `--varlen --mask=no`), MHA (`h_k = h`).
- Arms: `none` / `fenced` x individual / persistent tile scheduler (4 binaries).
  - Individual: `SharedStorage` is a union, so `smem_o` aliases `smem_q`; the stale bytes come
    from an earlier CTA on the same SM (its Q or its O).
  - Persistent: `smem_o` is separate; the stale bytes are the same CTA's previous tile's O.
- Build: `nvidia/cuda:13.5.0-devel-ubuntu24.04`, `nvcc -arch=sm_100a -O3 -std=c++17 -lineinfo
  --threads 1 --expt-relaxed-constexpr -DNDEBUG --use_fast_math` (the example's CMake flags),
  static cudart. Dynamic deps in `mrggc/tma-litmus-worker:v1`: libstdc++, libm, libgcc_s, libc;
  all resolve (`ldd`, 0 "not found"); libcuda is loaded at run time.

| Binary | Compile s | Container memory.peak |
|---|---|---|
| none | 46.6 | 4.37 GB |
| fenced | 45.0 | 4.37 GB |
| none_persistent | 49.3 | 4.34 GB |
| fenced_persistent | 42.2 | 4.36 GB |

## SASS (FMHA kernel, `nvdisasm -g` of the shipped stripped binaries; `sass_check.py --expect`)

| Binary | stage-0 hand-off: 64 zero `ST.E` (generic st to smem) -> `SYNCS.ARRIVE.TRANS64.A1T0 [+0x..b0]` | fence between last zero store and arrive | stage 1 |
|---|---|---|---|
| none | `bac0..cee0` -> `d900` | **none** (LDG `d630`, STG `d820` in between: the LSE store) | fences `ebc0`, `ef30` before arrive `ef50` |
| fenced | `bac0..cee0` -> `d9d0` | `FENCE.VIEW.ASYNC.S` at `d8c0` | fences `ec20`, `ef90` |
| none_persistent | `c1a0..d550` -> `dff0` | **none** (LDG `dd40`, STG `df50`) | fences `f120`, `f5a0` |
| fenced_persistent | `c1d0..d530` -> `e0d0` | `dfe0` | fences `f190`, `f610` |

- Epilogue (none): `SYNCS.PHASECHK.TRANS64.TRYWAIT [+0x280b0]` at `12a90`, then `UTMASTG.5D` at
  `13320` with no `FENCE.VIEW.ASYNC.S` in between.
- `none` vs `fenced` opcode sequences differ only in `0xbce0-0xe0b0` (the `correction_empty`
  block, 49 positions: the fence plus local rescheduling) and one position at `0x185c0`.
- Window note: with `ptr_LSE` set (the example's default), the stage-0 arrive waits behind a
  global load (`cumulative_length[b]`) and the dependent `-inf` LSE store, which is a few hundred
  cycles for the zero stores to drain. `--lse=0` (ptr_LSE = nullptr, a supported input: the code
  tests for it) removes both, so the arrive follows the zero stores closely: the tighter window.

## Detection

Per launch: memset O and LSE to byte 0x55, launch, then on the device check every row (and head)
of every zero-KV sequence:
- `stale`: some 32-bit word is neither 0 nor the sentinel (the weak outcome);
- `unwritten`: all sentinel (the TMA store did not write: a different failure);
- `mixed`: only zero and sentinel words, both present;
- LSE must be `-inf` (generic global store, not part of the race; a sanity check).
Rows are binned by stage (row % 256 < 128 = stage 0, unfenced; else stage 1, fenced upstream: an
internal control). Also per launch: an order-independent 64-bit hash of all of O and LSE (the
nondeterminism flag), the CUDA status, and the kernel time (events). The example's own `verify()`
runs after the first counted launch and the last one (whole batch, its reference kernel and thresholds).
Sensitivity control (`--inject=1`): after each launch, 16 bytes of a non-empty row's output are
copied over a random 16-byte chunk of a random stage-0 row of an empty sequence; the check must
flag that exact (sequence, head, tile, stage).

Batch (`run.py`): `pairs` x (one sequence of `ne_q` x `ne_k`, then one of `e_q` x 0), so in grid
order the empty CTAs are spread through the launch behind non-empty ones.

## Smoke job (B200), 2026-12-04 05:24 UTC

- Job `d1c7fed4-ed2c-4f72-92c6-8de7053f0bce-u2`, `GPU-687c5627-1bca-e7b5-3d82-2252e3c92fc2`
  (NVIDIA B200, driver 595.112.07, SM clock 1965/1965 MHz), COMPLETED, exit 0, no timeout.
  Delay 75.2 s (queue + cold start), exec 33.5 s; ledger cost **$0.385** (worst case $0.525).
- Raw: `results/raw/runpod/d1c7fed4-ed2c-4f72-92c6-8de7053f0bce-u2/` (`summary.json`, one JSON per run).
- Command: `python3 run.py --arms none,fenced,none_persistent,fenced_persistent --rounds 2
  --launches 200 --budget-s 55 --run-s 15 --inject-arm fenced --inject-launches 32`
  (batch: 32 x (1024 x 1024, then 256 x 0), h = 16, `--lse=1`; grid 4 x 16 x 64 individual,
  148 persistent; 512 empty-KV CTAs/tiles = 512 stage-0 hand-offs per launch).

| Arm | Counted launches | Stage-0 hand-offs | Stale rows (st0, st1) | Unwritten / mixed / LSE bad | Kernel ms/launch | verify | Output hashes |
|---|---|---|---|---|---|---|---|
| none | 400 | 204,800 | 0, 0 | 0 / 0 / 0 | 0.333 | 4/4 pass | 1 (`2db7e208...`) |
| fenced | 400 | 204,800 | 0, 0 | 0 / 0 / 0 | 0.333 | 4/4 pass | 1 (same) |
| none_persistent | 400 | 204,800 | 0, 0 | 0 / 0 / 0 | 20.41 | 4/4 pass | 1 (same) |
| fenced_persistent | 400 | 204,800 | 0, 0 | 0 / 0 / 0 | 20.49 | 4/4 pass | 1 (same) |

- Gates: every arm has one output hash and the same one (`none == fenced` bitwise, and the
  individual and persistent kernels agree); the example's verify passes in every run; warm-up
  launches clean; sensitivity control (`fenced`, `--inject=1`) flagged **33 / 33** injected
  16-byte chunks at the exact (sequence, head, tile, stage).
- Reading: smoke only. 0 weak in 2.0e5 stage-0 hand-offs per `none` arm, in the example's default
  (`ptr_LSE` set, wider window) configuration, on one GPU.
- Observation: the persistent kernel takes **20.4 ms** per launch against 0.33 ms for the individual
  one on the same batch with identical output. Not investigated (no profiler on serverless); it
  makes a persistent hand-off ~30x dearer.
- Harness throughput (individual, from the inject run): ~0.65 ms per checked launch (memset,
  kernel, check, hash, sync), plus ~1.5 s per run for setup and two `verify()` calls.

## Main-run plan (as proposed in phase 1; B and C run, A conditional)

Same bundle (sha256 in `build/stress/ex77_empty/bundle.sha256`), arms interleaved in rounds
(order rotated per round), first launch of every run discarded, inject control on `none` and
`fenced` at the end of each job. Per job: `--timeout 400`, `run.py --budget-s 320 --run-s 30`.

| Job | Condition | Why | Rounds x (individual launches, persistent launches) per arm | Stage-0 hand-offs per arm |
|---|---|---|---|---|
| A | `--lse 1 --e-q 256` | the example's own configuration | 12 x (5000, 300) | individual 30.7M, persistent 1.84M |
| B | `--lse 0 --e-q 256` | `ptr_LSE = nullptr` removes the LDG + STG between the zero stores and the arrive: tightest window the upstream code allows | 12 x (5000, 300) | 30.7M, 1.84M |
| C | `--lse 0 --e-q 1024` | 4 empty tiles per empty sequence (2048 hand-offs per launch); in the persistent kernel every CTA then alternates non-empty / empty tiles, so every persistent hand-off has the CTA's previous O tile (non-zero) as its stale bytes, and the load/MMA warps are already loading the next tile into the same SM | 12 x (5000, 300) | 123M, 7.4M |

- Time per round (from the smoke rates): individual ~4.8 s per run (5000 x 0.65 ms + 1.5 s setup and
  verify), persistent ~7.7 s (300 x 20.7 ms + 1.5 s): ~25 s per round, ~300 s of runs per job.
- Cost per job: expected (320 s + ~75 s delay + 5 s idle) x $0.0033861 ~ **$1.35**; the client's
  worst case (400 + 65) x 0.0033861 = **$1.57** (no `--yes` needed); with a 120 s cold start it
  is still $1.78 < $2. **A + B + C: ~$4.1 expected, <= $5.4 worst.**
- A fourth job (replicate of the job with the most weak rows, or of B if all null) only if the
  first three land on one GPU UUID or a positive needs its second job: +$1.35.
- Amplifiers considered and not proposed: a co-running traffic kernel (cannot share an SM with
  an FMHA CTA: 164-230 KB smem and 512 threads per CTA, so it only fills gaps between CTAs, and
  it would perturb the batch order); changing the kernel (extra stores) is not upstream
  behaviour and would need an `amp_fenced` twin with identical racing SASS.

### Pre-registration

- **Positive (for an arm pair):** stage-0 `stale` rows in >= 3 launches in >= 2 jobs in a `none`
  arm, the matched `fenced` arm clean, stage-1 rows clean in both, every bad row classified
  `stale` (0 `unwritten`, 0 `mixed`, 0 LSE bad), inject control 100 %.
- **Invalid harness:** any bad row in a `fenced` arm, any `unwritten`/`mixed`/LSE-bad row, a
  `verify()` failure, > 1 output hash in a `fenced` arm, inject < 100 %, a non-zero exit or a
  timeout. `none` with > 1 output hash is expected only together with stale rows.
- **Null report:** "0 of M stage-0 hand-offs, <= 3/M per hand-off (95 %)" per arm and condition,
  with the GPU UUIDs. At the proposed sizes: individual <= 1e-7 (A, B) and <= 2.4e-8 (C);
  persistent <= 1.6e-6 (A, B) and <= 4e-7 (C).

### What a null would and would not show

- Would: on B200 (the UUIDs seen, driver 595.112.07, CUDA 13.5 ptxas), with this schedule,
  the unfenced stage-0 hand-off was not observed to expose stale shared memory to the TMA store,
  at the bound above, including the tightest window upstream allows (`ptr_LSE = nullptr`).
- Would not:
  - that the code is correct. The PTX memory model still does not order the generic zero stores
    before the async-proxy read; a null says the hardware (here, now) drains them in time.
  - anything for other code generation. ptxas could schedule the arrive closer to the stores,
    and fp8, d = 64, causal, GQA and the MLA/gen variants of ex77 were not built.
  - anything for other GPUs (sm_103/GB300, other B200 steppings or drivers) or under foreign
    co-traffic.
  - full detectability in the individual kernel: an empty CTA that follows another empty CTA on
    the same SM finds zeros as its "stale" bytes, so a weak outcome there is invisible. Job C's
    persistent arm has no such blind spot (each empty tile follows a non-empty one on its CTA).

## Main runs B and C (B200), 2026-12-04 05:30-05:36 UTC

- B and C were run, submitted at the same time as two client invocations.
  A (`--lse 1`) was to run only if B or C showed a stage-0 stale row. Neither did, so **A was not run**.
- Bundle: the phase-1 binaries (sha256 unchanged, see `bundle.sha256`; the summaries repeat them).
  `run.py` (sha256 `4d5eaf13...`) gained `--launches-persistent` and a comma list for
  `--inject-arm`, and now runs the inject runs first so that a long round cannot crowd them out.
  Checked locally with stub binaries before submitting.
- Command: `python3 run.py --arms none,fenced,none_persistent,fenced_persistent --rounds 12
  --launches 5000 --launches-persistent 300 --budget-s 320 --run-s 30 --lse 0 --e-q {256|1024}
  --inject-arm none,fenced`.

| Job | Id | GPU UUID | Delay + exec | Cost | Rounds done |
|---|---|---|---|---|---|
| B (`--lse 0 --e-q 256`) | `6df27cd9-8237-4add-b550-0605d18fe381-u1` | `GPU-edea2da8-c1d0-33fe-c501-faaa98084ce6` | 8.8 + 301.8 s | $1.068 | 12 of 12 |
| C (`--lse 0 --e-q 1024`) | `a7313c4b-6a17-4ab4-ad42-7f24eba995cf-u1` | `GPU-06880d2e-fb5d-e335-851b-817be967186e` | 29.7 + 329.6 s | $1.234 | 9 of 12 (budget) |

Both: NVIDIA B200, driver 595.112.07, exit 0, no timeout, no run with a non-zero exit or stderr.
Raw: `results/raw/runpod/<job id>/summary.json` plus one JSON per run.

| Job | Arm | Counted launches | Stage-0 hand-offs | Stale rows (st0, st1) | Unwritten / mixed / LSE bad | Kernel ms/launch | verify | Output hashes |
|---|---|---|---|---|---|---|---|---|
| B | none | 60,000 | 30,720,000 | **0**, 0 | 0 / 0 / 0 | 0.332-0.334 | 24/24 pass | 1 (`330f22d3...`) |
| B | fenced | 60,000 | 30,720,000 | 0, 0 | 0 / 0 / 0 | 0.333-0.335 | 24/24 pass | 1 (same) |
| B | none_persistent | 3,600 | 1,843,200 | **0**, 0 | 0 / 0 / 0 | 21.41-21.83 | 24/24 pass | 1 (same) |
| B | fenced_persistent | 3,600 | 1,843,200 | 0, 0 | 0 / 0 / 0 | 21.42-21.76 | 24/24 pass | 1 (same) |
| C | none | 45,000 | 92,160,000 | **0**, 0 | 0 / 0 / 0 | 0.356-0.357 | 18/18 pass | 1 (`bdf2f872...`) |
| C | fenced | 45,000 | 92,160,000 | 0, 0 | 0 / 0 / 0 | 0.357 | 18/18 pass | 1 (same) |
| C | none_persistent | 2,700 | 5,529,600 | **0**, 0 | 0 / 0 / 0 | 24.5-41.0 | 18/18 pass | 1 (same) |
| C | fenced_persistent | 2,700 | 5,529,600 | 0, 0 | 0 / 0 / 0 | 38.3-41.4 | 18/18 pass | 1 (same) |

- Gates, both jobs:
  - every arm has one output hash, and all four arms of a job share it;
  - `verify()` passed in every run;
  - warm-up launches are clean;
  - the inject control caught **33 / 33** on `none` and 33 / 33 on `fenced`, in each job;
  - no `unwritten`, `mixed` or LSE-bad row anywhere.
  - Both jobs are **valid** under the pre-registered rules.
- Hand-offs are the stage-0 regions of empty-KV tiles (512 per launch in B, 2048 in C).
  - Each is one unfenced generic-store -> mbarrier -> TMA-store hand-off.
  - In C's persistent arm each one has the CTA's previous non-empty O tile as its stale bytes.

### Outcome (pre-registered wording)

**Null.** At the tightest upstream window (`ptr_LSE = nullptr`), on two B200s
(`GPU-edea2da8...`, `GPU-06880d2e...`), driver 595.112.07, CUDA 13.5 ptxas:

| Arm | B | C | B + C |
|---|---|---|---|
| none (individual) | 0 of 30,720,000, <= 9.8e-8 per hand-off (95 %) | 0 of 92,160,000, <= 3.3e-8 | **0 of 122,880,000, <= 2.4e-8 per hand-off (95 %)** |
| none_persistent | 0 of 1,843,200, <= 1.6e-6 | 0 of 5,529,600, <= 5.4e-7 | **0 of 7,372,800, <= 4.1e-7 per hand-off (95 %)** |

The matched `fenced` arms are also 0 (same M). Stage 1, which is fenced upstream, is 0 everywhere.
The limits of this null are listed above under "What a null would and would not show". In short:
the code still has no proxy fence the PTX model requires, and this is B200 only, one driver, one
ptxas and one configuration. The weakest coverage is the individual kernel's possible blind spot;
C's persistent arm has no such blind spot.

Cost of this test: smoke $0.385 + B $1.068 + C $1.234 = **$2.687** (ledger).
