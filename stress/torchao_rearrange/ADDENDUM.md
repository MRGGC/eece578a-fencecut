# GPU addendum to the known-bugs pre-registration (`results/p8-prereg.md`), Part 7 (draft, 2026-12-06)

Text for the dated GPU addendum. It fixes only what Part 7 leaves to the addendum: the bundle
sha256s, N, and the launch configuration (with the exact command, runtime and cost). It changes no
rule of Part 7.

## Bundle

`build/stress/torchao_rearrange/bundle/`, assembled by `stress/torchao_rearrange/bundle.py`, which
refuses unless `sass_check.py` passes on the shipped cubins. sha256 per file (the list is also in
`build/stress/torchao_rearrange/bundle.sha256`):

```
787905b52596e613127ccc549bbc7b3fc4136c72abea8fc156e0cc595ca8043a  cubin/after.cubin
ea725ea9712bf388062c6b45c5f28ff892096950b394206bab4366da7165b5f0  cubin/before.cubin
bd0b46089d490333ab53aaefbb78b671587bf166a2edd5a5be8f38f80c0d9615  cubin/control.cubin
2d1083182184889fc1a3d9fe2cb7c689a3c90740dff20c13c2abbd275b0fe1f9  cubin/stripped.cubin
1ef7681f761dd492049c3028c305b34d44e68683ebeff5513dc20fdf6e9fe11b  cudrv.py
6d1d29c5e47114e62f9189bff0b71ff7f8f0f9b0673d23a53ce231fa445a9bc2  manifest.json
4a558e9f01f0ee21b11a2e1ab79dbb3a315f90c31ebe0925e48c2f3369a6c0ef  runner.py
49e978e9adc290c5062a5aadd9d44e8ecbc936a84ad4a150815f5c8ffed5e0f6  sass_check.json
# sha256 of the lines above: 069b02ca327d86d1d5f83382b1a1921231595806a95d99adedd7af76feafb25b
```

Arms (`build.py`, from `corpus/out/bugs/h1_torchao_4278/before.sm_90a.ptx`, sha256
`553faf289875daefd5ab7da2d4e0ec18537a7f6ab073217c2f138e64d321e658`, cut to the two kernels under test; edits by `fencecut.edit.Editor`):
- **stripped:** the site fence commented out (pipelined: both inlined copies of `:322`; simple: `:789`).
  The `:291` fence and the mbarrier-init fence stay.
- **before:** as compiled.
- **after:** the site fence moved to just before the site barrier (`bar.sync` of `:319` / `:788`).
  Checked against our real after build (`after.sm_90a.ptx`, `de873d1`): per kernel, the PTX opcode
  streams without fences and branches are identical (pipelined 571 ops, simple 467) and the fence
  ordinals are equal (pipelined [244, 326, 350, 450, 480], simple [289]).
- **control (injected stale):** the after arm, plus: the scatter store of SF tile 0 of every chunk is
  skipped. That store is the `i = 0` store of the threads with `col_idx == 0`; it is replaced by the
  same store guarded by `tid % THREADS_PER_ROW != 0` (4 in the pipelined kernel, 2 in the simple
  one). Pipelined: tile 0's 512 buffer bytes keep the chunk's raw TMA-loaded rows 0-7, which the TMA
  store sends (signature (i), deterministic). Simple: they keep what an earlier CTA left in the buffer.
  "Every chunk" = every 128-row chunk of every column chunk: SF columns 0 and 16 (pipelined) and
  0 and 8 (simple) of every SF row, i.e. 512 of 8,192 and 512 of 2,816 written tiles per launch.
- Assembled with `ptxas -arch=sm_90a -O3 -lineinfo` (CUDA 13.5, V13.5.37). SASS check
  (`cuobjdump -sass`): **passed** (`build/stress/torchao_rearrange/sass_check.json`).
  ptxas lowers the fence to the pair `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`. Between the last scatter
  `STS` and the first TMA store (`UBLKCP`) of each site copy: stripped `BAR`; before `BAR, MEMBAR,
  FENCE`; after and control `MEMBAR, FENCE, BAR` (pipelined: both copies; simple: one).
  - simple kernel: stripped, before and after are **identical as text** apart from the fence pair
    (branch targets compared by ordinal).
  - pipelined kernel: **not identical as text**. Removing or moving the fence pair lets ptxas
    reschedule a few instructions (stripped vs before: 22 diff lines, e.g. a predicate register
    P3/P2 -> P0, a `BSSY` and an `ISETP` swapped, three `IMAD.U32`/`ULEA` moved; after vs before:
    a `BSSY` and the site `BAR.SYNC` swapped). The opcode multisets are equal, and the
    memory/sync instruction sequences (every shared/global access, barrier, mbarrier, TMA op) are
    equal apart from the fence pairs.
  - control vs after: same memory/sync sequence and the same number of `STS`; the control has one
    extra `S2R SR_TID.X` for the guard (pipelined: two more predicated `STS`, plus register
    reallocation; simple: the guard is folded into the store's existing predicate, `ISETP.GE.OR`).
  - **Gate** (`sass_check.py`, per kernel; `bundle.py` refuses unless both pass). Pipelined: (a)
    fence-pair counts stripped = before - 2, after = control = before (FENCE 4/6/6/6, MEMBAR alike);
    (b) opcode multisets without the fence pairs equal (stripped = before = after); (c) the
    memory/sync instruction sequence equal apart from the fence pairs; (d) between the last scatter
    `STS` and the first `UBLKCP` of each site copy: `BAR` (stripped); `BAR, MEMBAR, FENCE` (before);
    `MEMBAR, FENCE, BAR` (after, control); plus the control check above. Simple: the same, plus
    text equality of stripped, before and after apart from the fence pair.
  - Instructions per site copy, fence pair excluded, strictly between (last `STS`, first `UBLKCP`)
    / (site `BAR.SYNC`, first `UBLKCP`):

    | arm | pipelined copy 1 | pipelined copy 2 | simple |
    |---|---|---|---|
    | stripped | 37 / 34 | 43 / 39 | 51 / 50 |
    | before | 37 / 35 | 43 / 41 | 51 / 50 |
    | after | 37 / 32 | 43 / 38 | 51 / 50 |
    | control | 37 / 32 | 43 / 38 | 51 / 50 |

## N and order

- **N = 1,000** counted launches per arm per kernel per job, plus one discarded launch per arm
  (round 0). Each round launches the four arms once, in an order drawn by `random.Random("<seed>:<kernel>")`;
  every launch gets fresh input bytes from its own recorded 64-bit seed.
- The pipelined kernel runs first (all its rounds), then the simple kernel.
- **Fail fast:** after round 0 of each kernel, if the after arm's output differs from the reference
  or the control's output is not wrong, that kernel's void is recorded, `result.json` written and the
  runner exits (code 6) before any counted round (a broken tensor map or parameter set then costs one
  short job, about $0.10).
- **Control classification:** in **both** kernels, the control's wrong tiles are classified by
  signature only in its first 50 wrong launches (`--control-classify 50`); every control launch is
  still counted as caught or not, and its wrong-tile count is recorded (`wrong_tiles_per_launch`).
  The pipelined control is expected to have exactly **512 wrong tiles per launch, all (i)** and fully
  raw (tile 0 of every chunk and column chunk). The simple control's tiles hold whatever an earlier
  CTA left; only "caught" is expected of them.
- **Readings** (per arm and kernel, `result.json` -> `kernels.<k>.arms.<arm>`): a launch is **"wrong
  with (i)"** if at least one of its tiles has signature (i) (`wrong_launches_by_sig.i`,
  `reading.wrong_with_i_launches`); an arm is **"clean"** if it has 0 wrong launches of any signature
  (`reading.clean`). (i) tiles are also counted as fully raw/stale (`i_tiles_full`: every word stale)
  vs partly (`i_tiles_partial`: some words still correct). Every non-control wrong tile is listed as
  [round, tile, chunk in superblock, signature, wrong words of 128] (first 2,000 per arm).
- **Voids** are per kernel (`result.json` -> `void.<kernel>`): control caught in < 100 % of its
  launches; the reference disagrees with the after arm on its discarded first launch. A hang (a launch
  unfinished after 10 s), a CUDA error (`void.job`) or a job timeout (no complete result) voids both
  kernels. The SASS check is gated before the job.
- `--budget 420` s: the pipelined kernel stops starting rounds after 0.7 x 420 s from the job start,
  the simple kernel after 420 s. If a kernel stops short of N, `short_of_n` is recorded (it is
  reported; it is not a void condition of Part 7).

## Launch configuration (torchao's host wrappers at `00ef369`)

| | pipelined | simple |
|---|---|---|
| kernel | `mx_blocked_layout_2d_M_groups_kernel<64, 4>` | `mx_blocked_layout_2d_simple_kernel<32>` |
| scales (rows x cols, uint8) | 32768 x 128 (K = 4096) | 32768 x 44 (K = 1408) |
| group end offsets (int32) | 8192, 16384, 24576, 32768 | 8192, 16384, 24576, 32768 |
| chunk width / chunks per CTA | 64 (`cols >= 64`) / 4 | 32 (`cols >= 32`) / 1 |
| grid | (2, 32768/512 + 4) = (2, 68) | (2, 32768/128 + 4) = (2, 260) |
| block | 512 | 256 |
| dynamic smem | 0 (static only) | 0 (static only) |
| ptxas (all four arms) | 30 registers, 16,672 B static smem, 8 B stack | 29 registers, 4,364 B static smem |
| output | 33280 x 128 B = 4,259,840 B | 33280 x 44 B = 1,464,320 B |
| `output_stride_per_row_of_sf_tiles` | 512 x 32 = 16384 | 512 x 11 = 5632 |
| tensor map | `cuTensorMapEncodeTiled`: UINT8, rank 2, dims {128, 32768}, stride {128} B, box {64, 128}, element strides {1, 1}, interleave NONE, swizzle NONE, L2 promotion NONE, OOB fill NONE; passed by value (`__grid_constant__`) | none |

The pipelined kernel's `input_scale_stride_dim0` and `padded_rows` are unused by the kernel; the
runner passes 128 and 33280. Group sizes are equal multiples of 512 rows, so every superblock has 4
chunks and every output byte the kernel writes is data (no padding rows). The output is prefilled
with 0xA5 before every launch (torchao zero-fills it); the input copy and the prefill complete
(`cuCtxSynchronize`) before each launch. A launch not finished after 10 s is a hang (void).

## Command

```
python3 runpod/client.py spent
python3 runpod/client.py health --gpu h100
python3 runpod/client.py run --gpu h100 --bundle build/stress/torchao_rearrange/bundle --timeout 480 \
    --note "P8 Part 7 H1 torchao GPU test, job 1" -- python3 runner.py --n 1000 --budget 420 --seed 4278 --out out
python3 runpod/client.py run --gpu h100 --bundle build/stress/torchao_rearrange/bundle --timeout 480 \
    --note "P8 Part 7 H1 torchao GPU test, job 2 (replication)" -- python3 runner.py --n 1000 --budget 420 --seed 4279 --out out
```

The two jobs are submitted **concurrently**: first `python3 runpod/client.py health --gpu h100` must
show room for 2 workers; then the two `client.py run` commands above are started together (two
processes), so that the jobs run on two workers. Job 2 must report a different GPU UUID from job 1
(`result.json` -> `device.uuid`); serverless cannot pin it, so the UUIDs are checked after the fact
(Part 7: same UUID = "not replicated").

## Runtime and cost

- Host cost measured locally (`dryrun.py`, laptop CPU): fresh input + reference + compare = 19 ms per
  pipelined launch, 4 ms per simple launch. With the copies (about 8.5 MB and 3 MB per launch) and a
  worker CPU assumed 1.5x slower: about 37 ms and 9 ms per launch, so 4 x 1001 x 37 ms = 150 s
  (pipelined) + 4 x 1001 x 9 ms = 36 s (simple) + about 15 s setup and control classification:
  **about 200 s** of the 420 s budget.
- H100 serverless at $0.0016361/s (`runpod/endpoints.json`): expected about (200 + 5 idle + cold
  start) s = **$0.35-0.45 per job**; worst case (480 + 60 cold start + 5 idle) s = **$0.89 per job**,
  **$1.78 for both** (Part 7 cap: $2).
