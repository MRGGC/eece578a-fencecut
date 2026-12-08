# H1 `h1_torchao_4278`: torchao #4278, misplaced proxy fence in the mx block-rearrange kernels (held-out)

**Links.** PR pytorch/ao#4278 (merged), squash commit `de873d151eb66d3b2e5793cadc090acd73918e5a`
(2026-04-15, first in v0.18.0), parent `00ef3690694ad6b9580b9cc00a0904379e7a8754`. The PR's only
commit is `3eba9fa`. File `torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu`
(+ its include `ptx.cuh`, unchanged by the PR).

**The bug.**
- In both kernels every thread scatters its 16 bytes into shared memory (`st.shared`), then
  `__syncthreads()`, *then* every thread runs `fence.proxy.async.shared::cta`, then thread 0 issues
  1D TMA stores (`cp.async.bulk.global.shared::cta.bulk_group`, 512 B per SF tile).
- The fence is after the hand-off. M★ (Relaxed) and MI (Issuer) accept it: the issuing thread fences
  after its acquire. MT (Strict) does not: each writer must fence before its own hand-off.
- The fix swaps the two lines (fence, then `__syncthreads()`): writer-side, MT. The PR message
  argues exactly MT ("a causality link between _all_ the fences performed by _all_ threads, and the
  issuing ... by thread 0"), citing the programming guide's TMA example. No failure is reported.

## Sites (user file `mx_kernels/mx_block_rearrange_2d_M_groups.cu`)

The diff is two hunks: `:319-322` (pipelined; net one line removed) and `:788-789` (simple). Every
line from 323 on moves up by one in the after.

**Site `simple`** (entry `mx_blocked_layout_2d_simple_kernel`, 4 instantiations CW = 16/32/64/128):

| Role | Code | before | after |
|---|---|---|---|
| source | `*reinterpret_cast<uint32_t*>(&smem_chunk_buffer[..]) = data;` (4 per thread, guarded, unrolled) | 783 | 782 |
| release | `__syncthreads();` | 788 | 788 |
| fence | `ptx::fence_proxy_async_shared_cta();` (`ptx.cuh:169`) | 789 (after the barrier) | 787 (before it) |
| sink | `ptx::cp_async_bulk_tensor_1d_shared_to_global(..)` (`ptx.cuh:116`), `if (is_master_thread)`, loop over tiles | 806–810 | 805–809 |

**Site `pipelined`** (entry `mx_blocked_layout_2d_M_groups_kernel`, 16 instantiations CW × CPT ∈
{16,32,64,128} × {1,4,8,16}); all inside the `process_chunk` lambda (inlined at `:381` and `:387`):

| Role | Code | before | after |
|---|---|---|---|
| source | scatter into `smem_buffers[buf_idx][..] = data;` (4 per thread, `if (col_valid)`) | 314–316 | 314–316 |
| release | `__syncthreads();` | 319 | 321 |
| fence | `ptx::fence_proxy_async_shared_cta();` | 322 | 320 |
| sink | `ptx::cp_async_bulk_tensor_1d_shared_to_global(..)`, `if (rows_remaining_in_group > 0 && is_master_thread)` | 352–356 | 351–355 |

Matchers: source `st.shared` + those lines; sink `cp.async.bulk.global.shared::cta` + the call's
line range (the innermost frame is `ptx.cuh:116`; the `.cu` line is the inlined_at frame); release
`bar.sync`/`barrier.sync` + the barrier's line.

## Other shared-memory accesses and hand-offs

Both kernels start with `find_group_and_local_offset_for_superblock` (`:76-119`, inlined at `:675`
simple / `:190` pipelined):
- thread 0 loops over groups and writes `smem_group_data[g]` (`:95`) and `[num_groups + g]`
  (`:97`): generic `st.shared`;
- `__syncthreads()` `:100`;
- all threads read the cumsum back (`:106`, `:110`), then the CTA may `return` (`:686` simple,
  `:201` pipelined; CTA-uniform, padding CTAs of the grid's upper bound).

Then thread 0 writes `s_input_group_start_row/end_row/s_output_group_start_row` (`:695-697`
simple / `:210-212` pipelined), `__syncthreads()` (`:700` / `:215`), all threads read them
(`:701-703` / `:216-218`).

These **bookkeeping stores** are writes to shared memory followed by an unfenced `__syncthreads()`;
the checker cannot tell they never reach the TMA store's bytes (different `__shared__` arrays; the
address analysis tags them `one-location-only` but does not drop them). They decide the kernel-level
verdicts:
- Strict: `handoff(:95/:97 -> bar :100)` and `handoff(:695-697 -> bar :700)` in **both** versions
  (background).
- Relaxed after the fix: the fence moves before the last barrier, so the route
  `st :95 -> in(bar :100) -> [bar 0 hub] -> out(bar :788) -> TMA store` is unfenced. Relaxed
  **newly reports the kernel**: a false positive of the single `bar 0` hub (plan D4, Part 6 cost
  list). Before, every route out of the hub to the store passes the fence `:789`.

Simple kernel, rest: global loads only (`:723-750`, no TMA load); the final
`cp_async_bulk_wait_group()` (`:816`) is executed by every thread (only thread 0 has a bulk group).

Pipelined kernel, rest (CPT > 1 shape; CPT = 1 has one chunk, so no reload and no `:255` barrier):
- `initialize_barriers<2, NUM_THREADS>` (`:232`, `ptx.cuh:176-190`): thread 0 `mbarrier.init` ×2,
  `fence.proxy.async.shared::cta`, then `__syncthreads()` (`ptx.cuh:189`).
- `load_chunk(chunk, buf)` (`:251-276`): for `chunk >= 2`, `cp.async.bulk.wait_group.read 0`
  (`:254`; thread 0's stores finished reading) then `__syncthreads()` **`:255`**; thread 0 issues
  the 2D TMA load (`cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes`,
  `ptx.cuh:83` via `copy_2d_to_shared` `:267`) and `mbarrier.arrive.expect_tx`; every other thread
  `mbarrier.arrive` (a release on `mbar[buf]`).
- `process_chunk`: `mbarrier_wait_parity` (`:287`), fence `:291` (async → generic, not a checker
  class), **generic read of the TMA-loaded tile** `ld.shared.v4` (`:301`), `__syncthreads()`
  **`:304`**, scatter `:314`, barrier `:319`, fence `:322`, stores `:352`, commit `:358`.
- The loop issues the load of chunk k+1 into the buffer of chunk k−1. So the read `:301` and the
  scatter `:314` are WAR/WAW against the **next TMA load** into the same buffer, through barriers
  `:304`/`:319` and `:255`. With every `__syncthreads()` joined by one hub, the read `:301`
  reaches the next TMA load unfenced (`in(bar :304) -> hub -> out(bar :255)`) under every reading,
  in both versions. That is why the kernel is flagged under all readings before and after; the
  site cells are unaffected (a read never conflicts with a TMA store, which reads).
- `cp_async_bulk_wait_group()` `:390`, then `destroy_barriers` (thread 0 `mbarrier.inval`).

## The fix and its readings

`after` = merged `de873d1`: fence then `__syncthreads()` in every thread. Satisfies **Relaxed** and
**Strict** at both sites. It does **not** satisfy Issuer: thread 0 has no fence between its acquire
(the barrier) and its TMA store. The before placement satisfies Relaxed and Issuer, not Strict.
`fix_satisfies = {after: (relaxed, strict)}`.

## Predicted cells (from the PTX models; identical for both sites)

| Version | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| before | c | **U**: handoff(st → bar) with no fence before it | c: the fence is between the acquire and the issue | U |
| after | c | c | **U**: issuer(bar → TMA store), no fence after the acquire | U |

The advisor's prediction for the simple kernel (before c/U/c/U, after c/c/U/U) is confirmed by the
model; the pipelined site has the same cells. `expected_class` = `strict-only`.

**Kernel-level (model output).**

| Kernel / version | Relaxed | Strict | Issuer |
|---|---|---|---|
| simple before | clean (0) | 3 handoffs: `:95/:97→:100`, `:695-697→:700`, `:783→:788` (site) | clean |
| simple after | **1** (bookkeeping → store, hub FP) | 2 (bookkeeping only) | 1 (site) |
| pipelined before | 4 (all on the TMA load: po routes of thread 0 + hub routes from `:301`, `:314`) | 6 | 10 (all on the TMA load) |
| pipelined after | 4 (`:314` → load gone; bookkeeping → store new) | 5 | 13 |

**Expected changed set** (`BUG.changed`, before → after):
- simple: Relaxed **appears** (store `:805`, sources bookkeeping `:95/:97/:694-696`); Issuer
  appears (the site); Strict disappears (the site).
- pipelined: Relaxed **appears** (store `:351`, sources bookkeeping `:95/:97/:210-212`); Relaxed
  **disappears** (next TMA load `:267`, source scatter `:314`: the before's hub route
  `in(bar :319) -> hub -> out(bar :255)` skipped the fence `:322`); Strict disappears (the site);
  Issuer appears: the site, plus two findings on the next TMA load via the new unfenced acquire
  `bar :321` (r→async-w and w→async-w). Those two have the same source sets as background findings
  via the other acquires; a scorer keyed on (reading, kind, target, sources) without `via` will not
  see them as new.

## Risks

- **Frames.** The store's `.cu` line is an `inlined_at` frame (innermost `ptx.cuh:116`); the call
  spans `:806-810` (`:805-809` after) and the matcher takes the whole range. Inside the pipelined
  lambdas the real PTX has one more frame (`:381`/`:387`), which the matchers do not need.
- **`process_chunk` is inlined twice** in the real pipelined kernel (two copies of the site per
  instantiation); the model has one copy reached from both places. Cells are per site (any copy).
- **CPT = 1 instantiations** have no reload: their kernel-level Relaxed findings come only from the
  hub (`in(bar :304) -> hub -> out(init bar)`), as in the model; the site cells are the same.
- **Compiler reordering:** the fence and stores are `asm volatile(... : "memory")`, the barrier is
  `bar.sync`; their relative order is fixed. A store loop unrolled by nvcc gives more store copies,
  all matched.
- **Host code:** `cudaGetDriverEntryPoint` is deprecated in CUDA 13 (warning only; `-ptx` still
  parses the host code).
- **Upstream builds only sm_100** (`setup.py`: the mxfp8 extension needs `build_for_sm100a`, flags
  `-O3 -std=c++20 -DNDEBUG`, `-gencode compute_100/sm_100`, `compute_120` PTX). Every opcode used
  exists on sm_90 (`mbarrier.*`, `cp.async.bulk[.tensor.2d]`, `cp.async.bulk.wait_group[.read]`,
  `fence.proxy.async.shared::cta`), so both archs are built; the sm_90a build is not what torchao
  ships.

## Build recipe (held-out: written, not run)

`fetch()`: the `.cu` and `ptx.cuh` at each sha (raw.githubusercontent.com). `build()`, cwd = stage:

    nvcc -ptx -arch=<arch> -O3 -std=c++20 -DNDEBUG -DUSE_CUDA -lineinfo \
         -Itorchao/csrc/cuda/mx_kernels -o h1.<arch>.ptx \
         torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu

No stub: the file includes only `<cuda.h>`, `<cuda_runtime.h>`, `<cudaTypedefs.h>` and `ptx.cuh`,
and its launchers instantiate all 20 kernels.

## GPU harness facts (plan Part 7, the simple kernel)

**Signature** (before `:644-653`):

    template <int CHUNK_WIDTH>
    __global__ void mx_blocked_layout_2d_simple_kernel(
        const uint8_t* __restrict__ input_scales, const int scale_rows, const int scale_cols,
        const int32_t* __restrict__ input_group_end_offsets, uint8_t* __restrict__ output_scales,
        const int output_stride_per_row_of_sf_tiles, const int num_groups);

**Launch** (`launch_mx_block_rearrange_2d_simple_cuda`, before `:820-876`):
- `grid = (ceil(scale_cols / CW), ceil(scale_rows / 128) + num_groups)` (an upper bound: CTAs past
  the last group's chunks return at `:686`, after the first barrier);
- `block = 128 * CW / 16` threads: CW 16 → 128, 32 → 256, 64 → 512, 128 → 1024;
- dynamic shared memory 0; static `smem_group_data[64]` int (256 B) + `smem_chunk_buffer[128 * CW]`
  (align 128) + 3 ints;
- `output_stride_per_row_of_sf_tiles = 512 * ceil(scale_cols / 4)`.

**Host path** (parent commit):
- Python `torchao.prototype.moe_training.kernels.mxfp8.quant.mx_block_rearrange_2d_M_groups_cuda(
  scales, input_offsets, chunks_per_tb=4)` (`quant.py:1058`) → `torch.ops.torchao.
  mx_block_rearrange_2d_M_groups` → C++ `mxfp8::mx_block_rearrange_2d_M_groups`
  (`mxfp8_extension.cpp:176`). Called in training by `mxfp8_grouped_mm.py:572`.
- The C++ wrapper: `scales` 2D contiguous uint8 / e8m0; offsets int32 1D, **group end offsets**
  (cumulative), `num_groups <= 32`; `CW = 64 if cols >= 64 else 32 if cols >= 32 else 16`;
  output `zeros(rows + 128 * num_groups, ceil(cols / 4) * 4)` uint8.
- **Kernel choice:** the pipelined TMA kernel iff `cols >= 16 && cols % 16 == 0`, else the
  **simple kernel**. torchao's test shapes that hit it: `scale_cols = K / 32 = 44` (K = 1408):
  `(m, K, groups) = (128, 1408, 2)`, `(256, 1408, 2)`, `(32768, 1408, 4)` → CW = 32, 256 threads,
  grid `(2, m / 128 + groups)`. Test: `test/prototype/moe_training/test_kernels.py:289`.

**What it computes** (pure-Python reference = `torch_to_blocked_2d_M_groups`, `quant.py:31`, built
on `torchao.prototype.mx_formats.utils.to_blocked`):
- Group g has input rows `[start_g, end_g)` (`start_0 = 0`, `end_g = offsets[g]`); its output rows
  start at `out_g = sum_{i<g} ceil(size_i / 128) * 128`.
- The output buffer is a flat byte array of 512-byte SF tiles. For chunk c (128 rows) of group g and
  4-column tile j, the tile index is `(out_g / 128 + c) * ceil(cols / 4) + j`; input element (row
  `start_g + 128 c + r`, column `4 j + k`) goes to byte `(r % 32) * 16 + (r / 32) * 4 + k` of that
  tile. Rows past `end_g` in the last chunk are zero (`row_data` stays 0); the rest of the output
  stays as the wrapper's zeros.
- Equivalently `to_blocked`: `padded.view(nrb, 128, ncb, 4).permute(0, 2, 1, 3).reshape(-1, 4, 32,
  4).transpose(1, 2).reshape(-1, 32, 16)`, per group, written at row `out_g`. (The reference's
  output has `scale_cols` columns, the kernel's `ceil(cols / 4) * 4`: equal when `cols % 4 == 0`.)
- Data-dependent: every output byte that the TMA store writes comes from one thread's scatter;
  a stale TMA read shows up as old shared-memory contents in an output tile (sentinel prefill of
  shared memory is not possible from the host; the harness can prefill the *output* and rely on
  successive CTAs on one SM reusing the buffer, or add a bystander).

**Tensor map:** none for the simple kernel. Its stores are `cp.async.bulk.global.shared::cta.
bulk_group [dst], [src], 512` with plain addresses (`dst = output + 512 * tile`, 16-byte aligned).
Only the pipelined kernel needs a `CUtensorMap` (`create_tensor_map`, uint8 2D, box
`min(CW, cols) x 128`, `__grid_constant__`).

## Time

About 2.5 h (source reading 45 min, models and checker runs 1 h, record and note 45 min).
