# C4 static record: FlashInfer general MSA decode (sm_100a), 2026-12-06

The kernel is `csrc/msa_decode_nvfp4_specialized.cu`. Line numbers refer to main's file unless marked otherwise.

## 1. Source identity

| version | commit | file sha256 | arm |
|---|---|---|---|
| before | `f77a20b` (#6138's parent) | `8e5920f3…` | pos |
| main | `5013c18` (fetched 2026-12-06); same file as the fix `84eb132` | `d8d6822b…` | pos_fixed, none |
| patched | main + `results/candidate-patches/flashinfer_general.diff` (patch `e9650c36…`) | `6f438071…` | patched |

- Main's file is byte-identical to `third_party/bugs/b2_flashinfer_6138/after/`. The fetched copy is cached at `build/stress/p11/flashinfer/upstream/main_5013c18/`, and `prep_src.py` checks the sha256 again on every run.
- The upstream re-check, `results/candidates-upstream.md`, independently confirms that main is unchanged and that the general family has no proxy fence.
- `fence_proxy_async_smem()` is defined only in `namespace pinned` (:1488), after the general kernel. It is called only in the pinned kernel (:1877, :1899, :2012, :2066).

## 2. fencecut check (the known-bugs study's PTX of `after/` == main)

Command:

```
heavy.sh capped.sh -m 6G fencecut check corpus/out/bugs/b2_flashinfer_6138/after.sm_100a.ptx --reading all --findings 4
```

- PTX sha256: `e154699e…`.
- Output: `build/stress/p11/flashinfer/static/check_after.{txt,jsonl}`.

| family | entries | fences | verdict (relaxed / strict / issuer / defensive) |
|---|---|---|---|
| general `<kSplit∈{1,2,4,8}, kFastSQ1, kOddTail, kFullPageTile>` | 24 | **0** | U / U / U / U |
| pinned | 6 | 4 each (#6138) | U / U / U / U (the known-bugs study's known residuals: the bar-0 hub false positive and the Issuer leg; see `corpus/bugs/notes/b2_flashinfer_6138.md`) |

- General `<1,1,0,1>`, the instantiation the g64 and g128 shapes run, has these counts:
  - relaxed: 848 pairs (`w->async-r`: po 832, sync 16) → 48 findings;
  - strict: 19 findings;
  - issuer: 320 findings;
  - 102 sources, 16 MMA sinks.
- A typical finding has source :746 (`store_batch`) < :1111 (the next-K prefetch) and target `tcgen05.mma.cta_group::1.kind::f8f6f4` :387 < :951 (QK).

## 3. Hand-off route by hand (general kernel, 512 threads, warp 0's elected lane issues every MMA)

| operand | generic writer (all threads) | hand-off barrier | MMA (async-proxy read through the smem descriptor) | proxy fence |
|---|---|---|---|---|
| Q | `st.shared` of Q at :931 | warp 0 `bar.sync 1, 512` :936; others `bar.arrive 1` :938 | QK `mma_f8` :951 / :957 | **none** |
| K (first) | `store_batch(sK,…)` :917 (→ :746/747) | same bar 1 :936/938 | QK :951 / :957 | **none** |
| V | `store_batch(sV,…)` :965 | `__syncthreads()` :997 (and later bar 2) | PV `mma_f8` :1095 / :1101 | **none** |
| P (bf16→fp8 probabilities) | `st.shared` at :1059 | `bar.sync 2` :1068 / `bar.arrive 2` :1070 | PV :1095 / :1101 | **none** |
| K (next batch) | `store_batch(sK,…)` :1111 | `__syncthreads()` :1131 | the next iteration's QK :951 | **none** |

- `tcgen05.fence::after_thread_sync` at :939 / :976 / :1090 / :1127 orders only tcgen05 operations after the thread sync. It is not a generic→async proxy fence.
- So Q, K, V and P all reach `mma_f8` (→ `tcgen05.mma`, :388) with no `fence.proxy.async`. This is the same MT pattern #6138 fixed in the pinned kernel.

## 4. SASS window (`stress/p11/flashinfer/sass_check.py` → `build/stress/p11/flashinfer/sass_check.json`)

The check runs on the cubins `build.sh` extracted. The build uses CUDA 13.5, `-gencode arch=compute_100a,code=sm_100a`, and the known-bugs study's flags.

- **none (main):** checked in each instantiation the harness runs, `<1,1,0,1>`, `<2,1,0,1>` and `<4,1,0,1>`.
  - The only `FENCE.VIEW.ASYNC.S` is ptxas's mbarrier-init fence (innermost line :340, executed once before any operand store).
  - There are 0 `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S` pairs and 16 `UTCQMMA` (line :387).
  - Every hand-off barrier has operand `STS` before it and no proxy fence between, for example in `<1,1,0,1>`:

    | addr | barrier | operand STS before it |
    |---|---|---|
    | 0x22a0 | bar 1 | 5 STS from :746/747/931 |
    | 0x37f0 | `__syncthreads` | 4 STS of V |
    | 0x4140 | bar 2 | 2 STS of P from :1059 |
    | 0x5400 | `__syncthreads` | 4 STS of the next K |

  - (`FENCE.VIEW.ASYNC.T` is the `tcgen05.wait::st` TMEM fence, not a shared-memory proxy fence.)
- **patched vs main:**
  - the 6 pinned functions are stream- and control-identical;
  - each of the 24 general functions gains exactly 4 `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S` pairs;
  - sassclean class: the 3 harness instantiations are `local` (the same instruction multiset once the pairs are removed; only order changed; same register count). Of the other 21, 20 are `local` and `<4,0,0,0>` is `rename`.
- **pos / pos_fixed:** the pinned `<1,4,true,false>` has 0 proxy pairs in `before` and #6138's 4 pairs in `main`.

## 5. Routing (real host entry, `selects_pinned_path` :254-258, split :1263-1275)

- **Pinned path:** taken when the geometry is pinned (64 qo / 4 kv heads, hd 128, page 128, topk 16, max_blocks 128, seqlen_q 1) and `pinned_split_for(batch) == 1`, that is batch ≥ 33.
  - The binding cross-checks the caller's `pinned_path` against its own predicate (:2459-2475). The harness passes the expected family, so a routing mismatch aborts.
- **General split:** `tiles = total_q × kv_heads` maps to a split of 8 / 4 / 2 / 1 at ≤ 32 / ≤ 64 / ≤ 128 / larger. The split is halved while it exceeds topk or heads_per_kv, or does not divide them.
  - `odd_tail = fast && num_pages < 32·total_q`.
  - `full_page = (page_size == 128)`.

| shape | batch | max_blocks | kernel | grid | cluster |
|---|---|---|---|---|---|
| b33 / b64 / b128 | 33 / 64 / 128 | 128 | pinned `<1,4,true,false>` | (132 / 256 / 512, 1) | none |
| b32 | 32 | 128 | general `<2,1,0,1>` | (8, 32) | 2 |
| b16 | 16 | 128 | general `<4,1,0,1>` | (16, 16) | 4 |
| g64 / g128 | 64 / 128 | **64** | general `<1,1,0,1>` | (4, 64) / (4, 128) | none |

- The harness asserts each row on the recorded launch: 20 vs 26 kernel parameters, `cluster_x == split`, and the kernel name.
- The laptop dry run reproduced every row through the real binding.
- **The off-envelope choice for general split 1.** Upstream never measured the general family at split 1; their `general` rows are clustered.
  - `max_blocks = 64` takes the shape off the pinned envelope, which needs 128.
  - 64 equals `ceil(8192/128)`, so every request's pages still fit, and it is a width upstream's own tests use.
  - Everything else matches the pinned rows: topk 16, seq 8192, the same per-CTA work. g64 and g128 are therefore the general-family counterparts of b64 and b128.
- Clustered split 2/4 has a second, documented source of non-determinism (:232-246; upstream GB300 split-2 3.4-19.7%). Hence the b32/b16 none-vs-patched comparison is on equal footing, and split 1 (g64/g128) is the clean arm.

## 6. Upstream test inputs (`tests/msa_ops/test_msa_nvfp4_decode_sm100.py` at 5013c18 / 84eb132)

`test_out_is_bit_identical…` calls `_build_inputs` and then the entry twice. Its inputs:

- **Sequence and pages:**
  - seq 8192 per request, `num_pages = Σ ceil(seq/128)` (b64 → 4096), `MAX_BLOCKS 128`;
  - page_table = a `randperm` of the pages assigned contiguously per request, `-1` past the end.
- **K and V:**
  - K = `unit_rms(randn fp32)` → bf16 → NVFP4 with global scale 0.75;
  - V = `randn` → bf16 → NVFP4 with gs 0.85;
  - sf = `e4m3((1/gs)·amax16/6)`;
  - code = `bucketize(|y|, [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]) | sign<<3`, low nibble = even element;
  - V scales (4,4)-swizzled: `(t,s) → ((t/4)·4 + s/2, (s%2)·4 + t%4)`.
- **q and selections:**
  - q = `unit_rms(randn).bf16`;
  - q2k `(kv, B, topk)` = sorted `randperm(bound=64)[:16]`;
  - causal, seqlen_q 1, `softmax_scale = 128^-0.5`.
- **Seeds:** row index + 40 (b32 → 40, b64 → 42).
- **Page layout (kv = 4):** K data at 0, K scale at 32768, V data at 36864, V scale at 69632; page 73728 B.
- **Tolerances:** the 3000-call probe in #6138 is not in the test, which only compares two calls. The peer check `_assert_peer` requires cosine ≥ 0.99 and rel_fro ≤ 0.06, and the harness's golden uses the same tolerances.

The harness reproduces this construction on the device with its own RNG (splitmix streams), not torch's. The values differ; the distributions and layout are the same.

## 7. The patch and PR #9761

- **The diff** (`results/candidate-patches/flashinfer_general.diff`, 4 sites, #6138's style):
  - it hoists `fence_proxy_async_smem()` (`fence.proxy.async.shared::cta`) from `namespace pinned` to `namespace msa_decode_nvfp4`, ahead of `namespace general`;
  - it calls the fence in every thread before each operand hand-off barrier: bar 1 (Q + first K), the `__syncthreads` :997 (V), bar 2 (P), and the `__syncthreads` :1131 (next K).
  - The last call is unconditional, placed before `if (it + 1 < nbatch) __syncthreads();`. On the final iteration it is one extra fence.
  - Wrapping it inside the `if` made ptxas re-predicate the barrier (sassclean `unclean`); the unconditional form is `local`.
- **PR #9761** (merged, cached at `upstream/pr9761.diff`). It introduces, under `__CUDACC_VER >= 13.4`, `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` (else `fence_proxy_async()` / `fence.proxy.async.shared::cta`).
  - It applies only to sm120 **consumer releases**: generic *reads* of a stage before a TMA refill, the WAR direction.
  - The `::read` restricted release does not order generic **writes** that the async proxy later reads (RAW), which is C4's direction.
  - So the patch keeps the maintainers' RAW idiom from this same file, #6138's `fence_proxy_async_smem()`. Fence semantics: `fence.proxy.async.shared::cta` in every writing thread before each hand-off barrier.
