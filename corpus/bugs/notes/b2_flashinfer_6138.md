# B2 `b2_flashinfer_6138`: FlashInfer #6138, pinned NVFP4 MSA decode (held-out)

**Links**
- PR: https://github.com/flashinfer-ai/flashinfer/pull/6138
- Merged as `84eb132c81cddec73cf1d5343bd2a1424bc08af8`. Parent (before): `f77a20b2afb9664b5d2be3b452ee460fa61e2f64`, from the commit page's `"parents"`.
- File: `csrc/msa_decode_nvfp4_specialized.cu`, kernel `flashinfer::msa_decode_nvfp4::pinned::kernel_msa_decode_nvfp4_kv_paged_pinned<kSplit, kChunk, kFastSQ1, kTailAware>`.
- Six instantiations are launched: `<8,2,true>`, `<4,4,true,true>`, `<4,4,true>`, `<2,2,true,true>`, `<2,4,true>` and `<1,4,true>`.

**The bug.**
- Every thread (512 threads, 16 warps) dequantizes NVFP4 K and V pages into 128B-swizzled shared tiles with generic `st.shared.v4` (`store_tile`). Softmax writes P with `st.shared`.
- Then a `__syncthreads()` and `tcgen05.fence::after_thread_sync`. Warp 0's elected lane then issues `tcgen05.mma.cta_group::1.kind::f8f6f4`, whose smem descriptors read those tiles through the async proxy.
- There is no `fence.proxy.async` anywhere in the kernel.
- The fix adds `fence_proxy_async_smem()` (`fence.proxy.async.shared::cta`) in every thread, before the four `__syncthreads()` that hand fresh tiles to the issuer. This is a writer-side (MT) placement.
- Upstream saw wrong output: run-to-run non-determinism in the b64 pinned split-1 row, 51/3000 calls on GR100 and 3/3000 on B200 (b128: 96 and 19). The count was 0/3000 after the fix.

## Sites (user file `csrc/msa_decode_nvfp4_specialized.cu`)

The lines are the kernel's call sites. The helpers' own lines (`store_tile` 1661/1662 → 1666/1667, `mma_f8` 1445) are shared by every call, so no matcher uses them.

| site | source (generic write, every thread) | release (`__syncthreads`) | sink (`mma_f8` call → `tcgen05.mma`) |
|---|---|---|---|
| `qk_first` | `store_tile(sT + i*kTileBytes, …, rk[i])` 1867 → 1872 | 1872 → 1878 (fence at 1877) | 1880–1881 → 1886–1887 |
| `qk_second` | `store_tile(sT + (kHalf+i)*kTileBytes, …, rk[i])` 1889 → 1895 | 1893 → 1900 (fence 1899) | 1901–1903 → 1908–1910 |
| `pv_first` | P: `*(uint32_t*)(sP + pgi*2048 + swz(...)) = …` 2001 → 2008 | 2005 → 2013 (fence 2012) | 2036–2037 → 2044–2045 |
| `pv_second` | `store_tile(sT + (kHalf+i)*kTileBytes, …, rv[i])` 2047 → 2055 | 2058 → 2067 (fence 2066) | 2067–2068 → 2076–2077 |

Matchers:
- sources: `st.` (an `st.shared.v4` is expected; `st.` also covers a generic `st` through the smem pointer);
- sinks: `tcgen05.mma`;
- releases: `bar.sync` / `barrier.sync`;
- entry: `kernel_msa_decode_nvfp4_kv_paged_pinned`. This excludes the general family `kernel_msa_decode_nvfp4_kv_paged<…>`, whose mangled name lacks `_pinned`.

Between each release and its MMA:
- `tcgen05.fence::after_thread_sync`, then `if (warp == 0 && elect_sync())`;
- for `pv_first` when `c != 0`, a second `__syncthreads` (2025 → 2033, the TMEM rescale);
- for `pv_second` when `kSplit != 1`, an `mbarrier_wait(mbarA)` before the barrier.

## Every other shared-memory access and hand-off in the kernel

The MMAs take shared addresses only through descriptors, so the checker cannot separate tiles. Every generic shared write in the kernel conflicts with every MMA. Line numbers are before → after.

| access | line | hand-off | notes |
|---|---|---|---|
| `mbarrier.init` ×2 + `fence.mbarrier_init` (warp 0, elected) | 1735 → 1740 | — | not a source |
| `tcgen05.alloc` writes `tmem_slot` (warp 1) | 1741 → 1746 | bar 1783 → 1788 | `tmem_alloc` source |
| `sSelected[lane]` (warp 0, lanes < 16), `sPT[i]` | 1763, 1767 → 1768, 1772 | bar 1783 → 1788 | bookkeeping |
| **Q staging** `*(uint32_t*)(sQ + swz(row,col))` (all threads) | 1781 → 1786 | bar 1783 → 1788 | MMA operand (QK B operand). **Not fenced by the fix at its own hand-off**; covered under M★ only by the later fence 1877 in every thread |
| `sBlk`, `sPageOff`, `sNpages` (warp 0) | 1813/1814/1816 → 1818/1819/1821 | bar 1818 → 1823 | bookkeeping |
| `sO[...] = 0` when `npages == 0`; `sPageOff[tid]` clamp | 1839, 1844 → 1844, 1849 | bar 1845 → 1850 | `sO` aliases `sS` |
| V first half `store_tile(sT + i*kTileBytes, …, rv[i])` after `mbarrier_wait(mbarA)` | 1914 → 1921 | bar 1935 → 1942 | PV1's B operand. **Unfenced at its own hand-off before and after**; the fix's fence 2012, before the next barrier, covers it under M★ |
| `sS` ← `tcgen05.ld` scores | 1932 → 1939 | bar 1935 → 1942 | not an MMA operand |
| `sAlpha[shead]` (lane 0, `c != 0`) | 2003 → 2010 | bar 2005 → 2013 | covered by the `pv_first` fence |
| epilogue `sO` ← TMEM, `sSum` / `sStat`; then `sInv` | 2096/2100/2102, 2118 → 2105/2109/2111, 2127 | bar 2104 → 2113, bar 2119 → 2128 | after the last MMA |
| split > 1 only: `sRemoteO` (`mapa`), `cluster.sync()`, `ld.shared::cluster` of the peers' `sStat` / `sO`, `sScale`, `sInv` | 2128–2174 → 2137–2183 | `barrier.cluster` | remote **reads** after the last MMA. The MMAs only read, so there is no conflict; no cluster-scope site |

WAR hand-offs (MMA reads a tile, then threads overwrite it) go through `tcgen05.commit` → `mbarrier_wait`, the async → generic direction. They are not in the model's scope.

## Fix placement and readings

The fence is in every writer thread before the barrier: the writer-side (MT) placement.
- **Relaxed (M★):** satisfied. Every path from each site's writes to the MMA now passes a fence.
- **Strict (MT):** satisfied at the four sites. The writer fences before its hand-off.
- **Issuer (MI):** not satisfied. The issuer has no fence between `out(__syncthreads)` and the MMA.

`fix_satisfies = {after: (relaxed, strict)}`.

## Predicted cells (from the model; the same at all four sites)

| version | relaxed | strict | issuer | defensive |
|---|---|---|---|---|
| before | U | U | U | U |
| after | c | c | U | U |

The model `tests/bugmodels/b2_flashinfer_6138.{before,after}.ptx` gives exactly these, 32/32 cells with `fixdiff.score`, and the reasoning agrees:
- before: a writer → `bar.sync 0` → elected MMA route has no fence, so all three readings flag it;
- after: the fence sits before `in(bar)`, so Relaxed and Strict are clean. The issuer leg `out(bar)` → `after_thread_sync` → MMA has no fence, so Issuer stays U.

## Expected changed set (model, ordinal method: the files are strip-equal)

- **Site items (in_site):**
  - each MMA's Relaxed finding disappears;
  - the four Strict hand-offs at 1872/1893/2005/2058 disappear;
  - the Issuer findings via the earlier acquires (bars 1783, 1818, 1845, 1935, …) disappear. Before the fix, the backward reach from each MMA crossed whole iterations with no fence; after it, only the acquire right before each MMA remains. Fewer issuer findings, but Issuer is still U at every site.
- **Predicted extra** (`Change relaxed appears after`, target = the four MMAs, source = the Q store 1786):
  - at each MMA, a Relaxed finding with the remaining sources: Q 1786, the `tmem_slot` alloc, bookkeeping, V first half 1921, `sS` 1939, the epilogue stores;
  - this is not a new pair. The before's finding minus the fixed sources gets a new finding key;
  - the witness goes through the one `bar 0` hub (tag `alt-route-fenced`): a known false positive (plan D4). In the real kernel each of these paths crosses a fence in the writer (1877/2012) or ends after the last MMA (the epilogue).
- **Background (model):**
  - Strict 6: hand-offs at bars 1788 (alloc; Q and bookkeeping), 1823, 1850, 1942 (V first half, `sS`), 2113 (epilogue);
  - Issuer 5.

  These are MT residuals the fix leaves. The two that matter are the Q staging and V first half. Strict will keep flagging them after the fix because the checker's Strict stops at the first qualifying release (bars 1788 and 1942). The writer's later fence before a later barrier does not count.

## Risks

- **Real PTX shape:**
  - The model stands for split 1 with one MMA per unrolled group of 8, and the real PTX has 6 instantiations. The cluster variants add `mbarrier_wait(mbarA)` before the PV2 barrier, a PV1 commit, and a cluster epilogue (remote reads after the last MMA). None of these changes the site cells.
  - `kTailAware` adds predicates and no barriers.
- **Matcher risks:**
  - `store_tile` is `__forceinline__`. The kernel line must appear as an outer frame of the `st.shared.v4`, which it does for `-lineinfo` inlined frames.
  - If nvcc emits the stores as generic `st.v4` (address space not inferred), the `st.` prefix still matches.
  - If nvcc attributes the inlined `mma_f8` call to a line other than the call's first line or two, the sink matcher misses. 1880–1881 etc. cover the call's lines.
- **Build:**
  - `tvm_ffi_utils.h` is shimmed (`corpus/src/bugs/b2_flashinfer_6138/tvm_ffi_utils.h`). It is host-only, and a toy TU that uses every shimmed name compiles with `nvcc -ptx -arch=sm_100a`.
  - The real TU was not compiled (held-out). If it uses something the real header pulled in transitively (`flashinfer/layout.cuh`, dlpack), the build fails and the shim needs one more declaration.
  - `-arch=sm_100a` matches the file's support (10.0 / 10.3). `kind::f8f6f4` needs the `a` suffix.
- **Imprecision visible in the after:** the bar-0 hub Relaxed extras above, at every MMA. They are predicted.
- **Cluster scope:** nothing is cluster-scope. All MMAs are `cta_group::1`, and the only `mapa` / `ld.shared::cluster` are remote reads in the split > 1 epilogue, after the last MMA.

## Not in the site (listed for the population)

The general family, `kernel_msa_decode_nvfp4_kv_paged<…>` (line 753), has the same generic-store → `tcgen05.mma` pattern without a fence. The fix leaves it alone (0/3000 upstream). Its findings will be present in both versions: background, outside the entry filter.

Time: about 1 h 40 min (source reading, model, record, shim, note).
