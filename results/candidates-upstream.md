# Bug candidates: upstream re-check (read-only)

**Date of the check:** 2026-12-06, 23:44 to 23:50 UTC (times per request in
`build/stress/p11/static/upstream/fetch.log`).

**Method.**
- Unauthenticated `curl` to `api.github.com` and `raw.githubusercontent.com` only. No GitHub action of any kind.
- 40 API requests (13 of them searches) and 14 raw-file fetches, under the 60/h limit. Searches were spaced 4 s apart.
- Every response is cached in `build/stress/p11/static/upstream/` under the name given in each row. Main's files were
  compared byte for byte (`diff -q`) with the pinned local copies in `third_party/`.
- Two raw fetches returned 404. They are kept as `*.404` (DeepEP, see below).

## Summary table

| target | main head (date, UTC) | latest release | cited lines on main | issues / PRs | status |
|---|---|---|---|---|---|
| CUTLASS ex77 (C1, C1b) | `fec108a` (2026-12-03 09:11) | v4.9.0 (2026-12-02) = our pin `0383f97` | **unchanged**: mainloop, epilogue, fwd kernel and tile scheduler are byte-identical to v4.9.0 | none about `correction_empty` or the epilogue stages | **new**, unreported |
| ThunderKittens rotary (C3) | `67845f5` (2026-09-12) = our pin | no releases, no tags | **unchanged**: `rotary.cu`, `lcsf.cuh`, `group.cuh` identical | none | **new**, unreported |
| FlashInfer general MSA decode (C4) | `5013c18` (2026-12-06 15:36) | v0.7.6.post1 (2026-12-04) | **unchanged**: `csrc/msa_decode_nvfp4_specialized.cu` identical to our `after/` (#6138 fix). The general kernel still has no proxy fence | #6138 / #6125 (pinned kernel, closed); nothing on the general kernel | known, untracked |
| TileLang FA sm_100a (C2) | `18424c0` (2026-12-05 00:19) | v0.1.16 (2026-11-27) | #3537's pass change is not on main | #3529 open; PR #3537 open, not merged | already reported |
| TileLang GEMM drain (C5 proxy part) | same | same | #5283's pass change is not on main | #4639 open; PR #5283 open, not merged | already reported |
| DeepEP LL send `meta_buffers` (C6) | `091d508` (2026-11-27, "DeepEP V2.6 (#841)") | v1.2.1 (2025-09-16), the only tag | **file deleted on main**; present in v1.2.1 as `csrc/kernels/internode_ll.cu` | none | withdrawn (deleted) |

## CUTLASS (`NVIDIA/cutlass`)

- **Main:** `fec108a57c92430cf2802ca970302ba12fe01e5d`, 2026-12-03T09:11:19Z (`cutlass_main.json`).
- **Latest release:** v4.9.0, published 2026-12-02T02:57:39Z (`cutlass_release.json`). Our pin is `0383f97` = v4.9.0
  (`scripts/fetch_third_party.sh:15`).
- **Files on main are identical to v4.9.0** (`cutlass_main_*.hpp` vs `third_party/cutlass/examples/77_blackwell_fmha/`):
  - `collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp`. C1 is `:1208`, `:1224`; C1b is `:1227-1229`.
  - `collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp` (`:199-227`).
  - `kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp` (`:474-516`, `:596-619`).
  - `kernel/fmha_tile_scheduler.hpp` (the persistent scheduler, `:88-160`).
- **Last commits to the mainloop file** (`cutlass_commits_mainloop.json`): `87a5dc6` and `cbac6f3` (#3653), both
  2026-11-06, before v4.9.0. The epilogue file was last changed in `0d2b201` (v4.3.5, 2026-01-08).
- **Searches** (`repo:NVIDIA/cutlass`, issues and PRs, `cutlass_search_{1..6}.json`):

| query | hits | relevant? |
|---|---|---|
| `sm100_fmha_fwd_mainloop` | 0 | |
| `correction_empty` | 0 | |
| `fmha pipeline_epi` | 0 | |
| `producer_acquire fmha` | 4: #3722, #3723, #3801 (SM90 GEMM `elect_one_sync` leader), #3654 | no |
| `fence_view_async_shared fmha` | 0 | |
| `77_blackwell_fmha race` | 4: #3764 / #3763 (MLA split-KV reduction), #3653, #3654 | no |

- **Precedent worth knowing for the report.** Two ex77 PRs of the same kind were merged on 2026-11-06:
  - #3653: wait for TMEM statistics stores;
  - #3654: order each load-warp lane's `producer_acquire` before its TMA (`cutlass_pr_3654.json`).

  #3654's description opens "Found by an ongoing project that formally verifies GPU kernels by checking their PTX
  against the PTX memory model" and calls itself "a proposed fix for a suspected bug, not a confirmed one". Neither PR
  touches `correction_empty` or the epilogue.

## ThunderKittens (`HazyResearch/ThunderKittens`)

- **Main:** `67845f5fa48d05343dbbc1ba1403f11061f08d2d`, 2026-09-12T19:29:52Z, "Merge pull request #210" (`tk_main.json`).
  This is our pin (`scripts/fetch_third_party.sh:41`), and nothing has been committed since.
- **Releases:** none (`releases/latest` 404, `tags` empty).
- **Files on main are identical to our copy:** `kernels/rotary/rotary.cu` (C3 is `:80-81`, the producer `:47-51`),
  `prototype/lcsf/lcsf.cuh` (`:171-177`), `include/ops/group/group.cuh` (`:60-61`).
- **Searches** (`tk_search_{1..4}.json`):
  - `rotary`: 3 hits, all unrelated (#205 TVM-FFI bindings, open; #195; #203 SM120 port);
  - `fence.proxy.async`: 0;
  - `inputs_finished`: 0;
  - `lcsf race`: 1 hit, unrelated (#203).

## FlashInfer (`flashinfer-ai/flashinfer`)

- **Main:** `5013c1838edb77ab845811e76de91d5b63fe9d37`, 2026-12-06T15:36:20Z (`fi_main.json`).
- **Latest release:** v0.7.6.post1, 2026-12-04T01:34:05Z (`fi_release.json`).
- **`csrc/msa_decode_nvfp4_specialized.cu` on main is identical** to `third_party/bugs/b2_flashinfer_6138/after/`. Its
  last commit is `84eb132` (#6138, 2026-10-13; `fi_commits_msa.json`).
- **The general family is still unfenced on main:**
  - `kernel_msa_decode_nvfp4_kv_paged` starts at `:753`, and its `mma_f8` calls are at `:951`, `:957`, `:1095`, `:1101`;
  - `fence_proxy_async_smem()` is defined only at `:1488`, after the general kernel;
  - it is called only at `:1877`, `:1899`, `:2012`, `:2066`, all inside `kernel_msa_decode_nvfp4_kv_paged_pinned` (`:1675`).

  The detailed route and SASS are in `stress/p11/flashinfer/STATIC.md`.
- **Searches** (`fi_search_{1..3}.json`):
  - `msa_decode_nvfp4`: 0 hits;
  - `msa decode fence proxy`: 22 hits. The related ones are #6138 (the pinned fix), #6125 (the closed bug), #6113 (closed)
    and **#9761** (open, "[SM120] Use the read-only release proxy fence for attention / GDN / MSA / DSA stage release").
    #9761 changes `flashinfer/msa_ops/cute_dsl/proxy_score_sm12x.py` and an sm120 attention mainloop, **not** this file
    (`fi_pull_9761_files.json`). It is worth a look before drafting the FlashInfer note, since it shows the maintainers'
    current fence idiom;
  - `msa nondeterministic`: 4 hits, none about the general kernel.

## TileLang (`tile-ai/tilelang`)

- **Main:** `18424c0fd78486c6a7902289ed78ffd524b4a6a8`, 2026-12-05T00:19:43Z (`tl_main.json`).
- **Latest release:** v0.1.16, 2026-11-27T09:25:35Z (`tl_release.json`).

| item | state | created / updated | notes |
|---|---|---|---|
| issue #3529 (C2's class) | **open**, 0 comments | 2026-10-15 / 2026-10-15 | WS pipeline with fast math, generic consumer reads, refilled by TMA; wrong output on H200 every launch |
| PR #3537 (fix for #3529) | **open, not merged**; `mergeable_state` clean; 2 bot comments | 2026-10-16 / 2026-10-29 | head `d044264`; files: `src/cuda/transform/producer_consumer_ws.cc` (+192 −6), `src/tl_templates/cuda/barrier.h` (+3 −1), `testing/python/issue/test_tilelang_issue_3529.py` (new) |
| issue #4639 (C5's proxy part) | **open**, 1 comment (a volunteer, 2026-12-04) | 2026-12-02 / 2026-12-04 | SM90 grouped GEMM: drain `wgmma` with no fence after `cp.async.wait_all` + `bar.sync` |
| PR #5283 (fix for #4639) | **open, not merged**, 1 comment | 2026-12-04 / 2026-12-04 | files: `src/cuda/transform/inject_fence_proxy.cc` (+8), its test (+143 −3) |

- **Neither fix is on main:**
  - main's `producer_consumer_ws.cc` has no `HasGenericProxyAccess` (#3537's classifier);
  - main's `inject_fence_proxy.cc` does not mention `ptx_wait_group` (#5283's change).

  Both files are cached as `tl_main_*.cc`.
- C2's coverage by #3537 is discussed in `results/candidates-static.md` (C2).

## DeepEP (`deepseek-ai/DeepEP`)

- **Main:** `091d508330867de3e77c00c2c1afda14bb6e1219`, 2026-11-27T09:01:24Z, "DeepEP V2.6 (#841)" (`dp_main.json`).
- **Latest release and only tag:** v1.2.1, 2025-09-16T01:48:40Z (`dp_release.json`, `dp_tags.json`).
- **Deleted on main:**
  - `csrc/kernels/legacy` → 404 (`dp_main_legacy_contents.json`);
  - `csrc/kernels/internode_ll.cu` → 404 (`dp_main_kernels_internode_ll.cu.404`);
  - main's `csrc/kernels/` holds only `CMakeLists.txt`, `bucket`, `comm`, `driver`, `engram`, `ep`, `pp`
    (`dp_main_csrc_kernels.json`).
- **v1.2.1 still has the pattern.** At v1.2.1 the file is `csrc/kernels/internode_ll.cu`, not `legacy/`
  (`dp_v121_kernels_internode_ll.cu`; the `legacy/` path 404s at v1.2.1, `dp_v121_internode_ll.cu.404`):
  - leader-lane store `*shared_amaxmin = __nv_bfloat162(amax, amin);` `:437`, then `__syncwarp()` `:438`;
  - the only proxy fence, `tma_store_fence()` `:469`, is inside `if (enable_cast)` `:446`;
  - the meta TMA store `tma_store_1d(meta_buffers, cpy_dst_int4_ptr, kNumMetaBytes)` `:724`, issued by the elected lane.

  This is the same shape as the known-bugs study's `after` file (`csrc/kernels/legacy/internode_ll.cu:599`, `:629`, `:900`;
  `results/known-bugs-precision.md:343`).
- **Searches:** none run (the code is gone from main; C6 ends at rung 1).

## Links

- CUTLASS: <https://github.com/NVIDIA/cutlass/tree/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/77_blackwell_fmha>, <https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0>, <https://github.com/NVIDIA/cutlass/pull/3653>, <https://github.com/NVIDIA/cutlass/pull/3654>
- ThunderKittens: <https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/rotary>
- FlashInfer: <https://github.com/flashinfer-ai/flashinfer/blob/5013c1838edb77ab845811e76de91d5b63fe9d37/csrc/msa_decode_nvfp4_specialized.cu>, <https://github.com/flashinfer-ai/flashinfer/pull/6138>, <https://github.com/flashinfer-ai/flashinfer/pull/9761>
- TileLang: <https://github.com/tile-ai/tilelang/issues/3529>, <https://github.com/tile-ai/tilelang/pull/3537>, <https://github.com/tile-ai/tilelang/issues/4639>, <https://github.com/tile-ai/tilelang/pull/5283>
- DeepEP: <https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/kernels/internode_ll.cu>, <https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219/csrc/kernels>
