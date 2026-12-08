# CUTLASS ex77 FMHA `correction_empty`: report draft (C1 + C1b)

*2026-12-06. **Draft, not posted.** The author decides
whether to post and posts by hand. Part (a) is for the author; part (b) is the text to paste.*

---

## (a) Internal header (not for posting)

### Verdicts

| id | verdict | in one line |
|---|---|---|
| C1 | **spec-level** | Stage 0 is zeroed with generic stores (`mainloop:1208`) and published by `producer_commit` (`:1224`) with no `fence_view_async_shared()`. The epilogue's TMA store then reads it (`epilogue:203`). Stage 1 already has the fence. No failure seen in 1.3e8 stage-0 hand-offs on two B200s. |
| C1b | **ordering bug by the PTX text** (spec-level: no failure observed) | Stage 1 is written (`:1227`) before its `producer_acquire` (`:1229`). Under the persistent scheduler, the previous tile's stage-1 TMA store (`epilogue:211`) may still be reading the buffer (§9.7.10.28.1: undefined behaviour). No fence can fix it. 0 corruptions in 7,113,600 windows (a retrospective count, not pre-registered). |

### What I verified, and how

- **Upstream is unchanged.** Main is still `fec108a` (API, fetched 2026-12-07 00:11 UTC).
  - I fetched these at `fec108a` from raw.githubusercontent.com: the fwd mainloop, epilogue, kernel and tile scheduler, `77_blackwell_fmha.cu`, and the MLA-fwd mainloop.
  - All six are byte-identical (`cmp`) to the v4.9.0 pin `third_party/cutlass` (`0383f97`).
  - Every file:line in part (b) was re-read from that source.
- **I re-derived C1b from the source.** No flaw found.
  - **What unblocks the stage-0 acquire (`mainloop:1184`).** Only the empty barrier of stage 0 completing its phase.
    - That barrier needs 32 arrivals: `consumer_arv_count = NumWarpsEpilogue * 32` (`kernel:387`).
    - The arrivals come from `consumer_release` = `empty_barrier.arrive` (`include/cutlass/pipeline/sm90_pipeline.hpp:1254-1257`), issued at `epilogue:217`.
    - `epilogue:217` follows only `tma_store_wait<1>()` (`:215`), which is `cp.async.bulk.wait_group.read 1` (`include/cute/arch/copy_sm90_tma.hpp:1246-1259`). That wait leaves the newest group (the stage-1 store) pending.
  - **The stage-1 release (`epilogue:227`) follows `tma_store_wait<0>()` (`:220`).** The stage-1 acquire is the only thing that waits for it.
  - **Nothing else orders the stage-1 writes:**
    - the correction loop has no other synchronization (`kernel:480-516`; empty tiles `continue` at `:501`);
    - the persistent scheduler is static (`fmha_tile_scheduler.hpp:152-156`);
    - the only named barrier (`epilogue:222-225`, `kernel:566-569`) exists only for MLA with `OrderLoadEpilogue`, and it spans the load and epilogue warps only;
    - `__syncthreads()` runs once, at setup (`kernel:401`).
  - **The individual scheduler is not affected.** `operator++` sets `valid_ = false` (`fmha_tile_scheduler.hpp:80-83`), so each CTA runs one tile and its stage-1 acquire passes at once (producer start state, `kernel:428`).
  - **The persistent scheduler needs more tiles than CTAs.** The grid is `min(num_blocks, sm_count)` (`:131-133`).
  - **A hit is visible only if tile T is non-empty.** After an empty tile T, the stage-1 TMA store reads zeros, and the same zeros are written over them.
- **I replayed the B200 stress test's schedules myself** (`sched:142-150`; job args from `results/raw/runpod/<job>/summary.json`).
  - Job C: 1,976 C1b windows per launch (72 CTAs start with an empty tile). Job B: 494 (18 CTAs).
  - This matches `candidates-static.md`: 2,700 × 1,976 + 3,600 × 494 = **7,113,600**.
- **SASS re-read** (`build/stress/p11/static/ex77/ex77_empty.sm_100a.nvdisasm`, persistent `none`, `show.py`).
  - Every address quoted in part (b) checks.
  - 32 `UTMASTG.5D` follow each epilogue `TRYWAIT`.
  - The `SYNCS.EXCH` init at `0d50-0d80` gives the full barriers at `0x380b0`/`0x380b8` and the empty barriers at `0x380c0`/`0x380c8`.
  - The patched SASS (`c1/out/patched.nvdisasm`) has a fence at `f450` before the arrive at `f4d0`, and the stage-1 `TRYWAIT` at `f6a0` before the 64 stage-1 stores.
- **PTX of the full example** (`corpus/out/cutlass/cutlass_ex77.sm_100a.ptx`, CUDA 13.5, read with grep only):
  - `.loc 23 1208` at line 98787;
  - the `mbarrier.arrive.shared::cta.b64` inlined at `1224` at 99238;
  - the first `fence.proxy.async.shared::cta` (from `1228`) at 99321.
- **Precedent read** (`#3653`, `#3654`, both merged 2026-11-06, both by the same PTX-model verification project).
  - Both were PRs, labelled "a proposed fix for a suspected bug, not a confirmed one".
  - Both used a time-runs-down table.
  - Both said "we could not make it fail on B200" and were signed "Co-written by Claude".
  - #3653 patched the fwd, gen and MLA-fwd mainloops together.
  - The draft follows that format.

### Checker run, on the single-config harness

- The patched-build PTX did not exist (the static checks, `results/candidates-static.md`, built only the binary and SASS).
- The 26 MB full-example PTX was not run: 11.2 GB was available, below the 14 GB rule.
- Instead I emitted PTX for the stress test's persistent harness (`stress/ex77_empty/`). That is one kernel instantiation, the example's `tma ws 256x128 acc fp32 persistent` fp16 varlen config, built with the example's flags.
  - Arms: unpatched, and patched with the static checks' overlay `build/stress/p11/static/c1/b/` (byte-identical to the fwd hunk below).
  - Command: `nvcc -ptx`, CUDA 13.5 container, `heavy.sh` + docker `--memory=6g --memory-swap=6g`; 17 s and 18 s, peak 4.18 / 4.23 GB, rc 0.
  - Output: `build/stress/p11/reports/ex77/ex77_empty_persistent.{none,patched}.ptx`
    - none: sha256 `74bacd8e…`;
    - patched: `19ce6663…`.
- Checker command: `heavy.sh capped.sh -m 6G .venv/bin/fencecut check <ptx> --reading all --async-generic --json …`. Outputs `check.{none,patched}.{txt,jsonl}` in the same directory.

| FMHA entry | Relaxed | Strict | Issuer |
|---|---|---|---|
| unpatched | 328 findings: **164 with source `mainloop:1208`** (32 → TMA store `epilogue:203`, 32 → `:211`, 64 → next-tile `tcgen05.mma`, 36 → TMA loads), all `hardware-window?`; 164 tmem_alloc (`kernel:543`, `model-only`) | 2: **the stage-0 hand-off at `mainloop:1224`** + 1 tmem_alloc | 5,088 |
| patched | **164: only the tmem_alloc pairs** | **1: only the tmem_alloc one** | 5,088 (identical keys) |

- **The stage-0 site disappears under Relaxed and Strict, and nothing new appears.**
  - The only other difference is a tag: `alt-route-fenced` is added to the tmem_alloc model-only pairs. Their counts do not change.
  - The 64 + 36 next-tile MMA / TMA-load pairs are the triaged false positives (`checker-triage.md` A1/A3/A4). They also vanish, because they shared the same unfenced source.
- **Issuer is unchanged, as expected.** CUTLASS's idiom puts the fence in the writing threads (Strict side), not in the TMA-issuing lane.
- **Fence classes.** The new stage-0 fence is `needed`. After the patch the two stage-1 fences (`:1228`, `:1244`) are both `shadowed` (each covers the other). The diff keeps both, to stay minimal.

**fencecut cannot see C1b, and here is why.**
- The default checker models generic → async only.
- `--async-generic` (off by default; the M★⁺ warning class) *does* list these writes. But it gives the same 64 warnings in **both** builds, all attributed to `wait_group.read 1` (PTX 15849).
- The reason is in `fencecut/asyncgen.py:_first_waits`: it takes the first bulk wait on each path and ignores N. So it treats `wait_group.read 1` as covering the stage-1 store, which that wait leaves pending.
- It also does not match mbarrier stages or phases. So it cannot tell "written before the acquire" from "after".
- **C1b was found by hand** while re-checking the C1 route. *Tool note:* `_first_waits` should count `commit_group`s and skip waits whose N leaves the op's group pending. That would turn the stage-1 stores into "no completion wait on the path" in the unpatched build. I did not change the tool.

### New in this pass (not in the earlier evidence)

1. **MLA-fwd has the same function.** It is `sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp`:
   - acquire `:1178`, stage-0 zeros `:1202`, commit `:1218`, stage-1 zeros `:1221`, fence `:1222`, acquire `:1223`, fence/commit `:1238-1239`;
   - it is identical on main and is used by `77_blackwell_mla_fwd.cu:414` through the same kernel (`kernel:493`).

   After review the posted diff is **FMHA-only** (`results/candidate-patches/cutlass_ex77.diff`, sha `c6d14fce…`); the issue names the MLA twin in one sentence (`MLA :1178-1239` is byte-identical to `FMHA :1184-1245`, checked with `diff`). The two-file version is kept as `results/candidate-patches/cutlass_ex77.with-mla-unbuilt.diff`, not built or checked. Caveat: the MLA persistent fp16 config uses `OrderLoadEpilogue` and puts O inside the mainloop storage (`kernel:178-182`, `:274-279`, `77_blackwell_mla_fwd.cu:410-411`). I did not analyse whether that adds hazards.
2. **Upstream's own ctest options already run `correction_empty`** (individual scheduler):
   - `TEST_VARLEN_07` (`--varlen-k=256:0:1280:512`) and `TEST_VARLEN_13` (`257:0:766`), `CMakeLists.txt:56`, `:62`;
   - the MLA-fwd equivalents at `:82`, `:88`.

   We did not run them.
3. **A command that opens C1b windows in the shipped example.** I replayed the scheduler for it: 4 sequences, `h=16`, on 148 SMs give 56 windows per launch. A small `--sm-count` can align so that every CTA sees only empty or only non-empty sequences: 8 and 16 both give 0 windows. So the draft does not suggest it.

### Confidence

- **C1: high that the fence is missing.** The PTX text says so, and so does CUTLASS's own idiom in the same function. The one assumption is TN1. **Low that it fails on today's B200:** 0 in 1.3e8, and a small-kernel probe of this hand-off shape (`mpx`, H100 only) was weak only under stress.
- **C1b: high that the order is wrong by the text.** §9.7.10.28.1 covers all async copies, and `commit_group`/`wait_group` name `.tensor` explicitly, so C1b does not lean on TN1. **Low that it fails in practice.** Before writing stage 1, the correction warpgroup must see the stage-0 release and write 32 KiB of stage-0 zeros. The stage-1 TMA store was issued before that release. This is a timing argument, not a measurement.
- **Weak spots a maintainer may raise.**
  - "No failure, so the hardware drains the stores before the arrive." Our answer: the text, the asymmetry with stage 1, and the cost (nothing on the hot path; `correction_empty` runs only for zero-length KV).
  - After the fix, C1b's ordering is the usual CUTLASS one: `wait_group.read` in the epilogue warp, then an mbarrier release to another warpgroup. Under the strict model this relies on M★⁺ (H§4.5 row 4, property P7), as every CUTLASS TMA-store epilogue does. I left this out of the issue on purpose: it is not specific to this code.

### Evidence quality: anything wrong or weak

- `results/bughunt.md:172-174` cites `sm90_pipeline.hpp:1179-1181` (`producer_commit`) and `:1205-1211` (`consumer_wait`). In the v4.9.0 file those lines are the PipelineState wrappers. The bodies are at `:1211-1213` (`full_barrier.arrive`) and `:1237-1250` (`consumer_wait`). The substance is right; only the line numbers are stale. The draft uses the correct ones.
- `bughunt.md:177` says "the named barrier at `:223` comes after the stores". It is also compiled out here (`OrderLoadEpilogue = false_type`), which is the stronger statement. The draft says both.
- The production-kernel study's class evidence (stripped CUTLASS GEMM: B200 11/12 on **one** GPU, H100 18/18 on each of two) is a different kernel and hand-off: a `bar.sync` epilogue with multiple tiles per CTA. The draft calls it supporting evidence from our own unpublished tests, not evidence about ex77.
- No patched ex77 run on a GPU, and upstream ctest was not run with the patch. The B200 stress test's `fenced` arm (C1 fence only) passed `verify()` in every run; the C1b swap has only been compiled.

### Review (2026-12-06): "ready after must-fix"; all must-fix and should-fix items applied

- **Must-fix.**
  - The class-evidence sentence now states its conditions: litmus kernels under tuned or stressed conditions; the `mpx` probe was H100-only and stale only under stress; the production-kernel study's GEMM had every proxy fence removed, with persistent CTAs running more than one tile.
  - The MLA hunk is out of the posted diff.
- **Should-fix.**
  - TN1 has moved into "The rule", as a §8.9.1.1 issue-ordering assumption scoped to finding 1.
  - A new paragraph leads by saying that finding 2 needs no memory-model assumption.
  - `consumer_wait` is now cited as `:1173-1175` → `:1246-1251`.
  - The wording now reads "identical in v4.9.0".
  - The epilogue half of the SASS block and the Programming Guide quote are cut.
  - A note says the `nvcc -ptx` reproduction needs about 10 GB.
  - Header lines are fixed (`kernel:387`; `sm90_pipeline.hpp:1254-1257`).
- **The review's patch check (citable).**
  - The swap adds no wait for the epilogue warp, and it cannot deadlock: tile T's `E:227` never depends on tile T+1.
  - It gives the same order as `correction()` (acquire `M:1142`, then write `M:1144`).

### Open questions for the author

1. **Issue or PR?** The two precedents were PRs. A PR would carry the diff plus "upstream ctest passes on B200", which would need one short B200 job (not run, no spend). Draft (b) works as an issue body as written, or as a PR body with a Testing section added.
2. ~~The MLA hunk~~: resolved in review. The issue posts the FMHA-only diff and names the MLA twin lines.
3. **The hardware class paragraph.** It cites unpublished CPSC 521 / production-kernel study results. Keep it, or cut it to the ex77 null alone?
4. **The AI-assistance line.** Edit freely.

### Evidence files (repo-relative to `fencecut/`)

- Static trace and retrospective null: `results/candidates-static.md` (C1, C1b). Upstream check: `results/candidates-upstream.md`. Patch built in the static checks: `results/candidate-patches/cutlass_ex77.diff` (FMHA fwd only, the posted diff; sha `c6d14fce…`). Two-file variant: `cutlass_ex77.with-mla-unbuilt.diff`.
- B200 stress null: `results/stress-ex77-empty.md`. Raw: `results/raw/runpod/{6df27cd9…,a7313c4b…}/summary.json`.
- Candidate entry: `results/bughunt.md` (ex77 row, `:60`, `:159-197`). Production-kernel class evidence: `results/summary-hw-correctness.md`.
- SASS:
  - `build/stress/p11/static/ex77/ex77_empty.sm_100a.nvdisasm` (unpatched persistent) and `show.py`;
  - `build/stress/p11/static/c1/out/patched.nvdisasm`.
- Checker run (this pass): `build/stress/p11/reports/ex77/` (PTX, `*.ptx.status`, `check.*.txt`, `check.*.jsonl`).
- Spec text: `../../CPSC_521/project/tma-litmus/docs/spec-excerpts.md` (§8.6 `:28-38`, §8.9.5 `:92-112`, §9.7.10.28.1 `:130-131`, §9.7.10.28.2 `:143-148`, §9.7.10.28.6.2 `:188-205`, §9.7.15.4 `:211-264`, PG §4.13.2.1 `:406-418`).
- Model handoff: the CPSC 521 memory-model handoff, not in this repository (H§1 items 1 and 8, H§2 TN1 and "How to cite it", H§3, H§4.5).

---

## (b) Issue text (ready to paste)

**Form fields.**
- Title: `[BUG] examples/77 FMHA fwd: correction_empty() publishes smem stage 0 to the TMA store without fence_view_async_shared(), and writes stage 1 before acquiring it`
- "Which component has the problem?": **CUTLASS C++**. The form offers only "CuTe DSL" and "CUTLASS C++". The title names examples/77 FMHA.
- "Bug Report": everything below the line.

---

**Describe the bug**

This is a suspected bug, found by reading the code against the PTX memory model; we saw no wrong result on B200. Both findings are in `correction_empty()` (`examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp`), which runs when a KV sequence length is 0.

1. **Missing proxy fence (stage 0).** Stage 0 of the epilogue buffer is zeroed with generic stores and published by `producer_commit` with no `fence_view_async_shared()`, then read by the epilogue's TMA store (async proxy). Stage 1 in the same function, and both stages in `correction()`, have the fence.
2. **Write before acquire (stage 1).** Stage 1 is written *before* its `producer_acquire`. Under the persistent scheduler the previous tile's TMA store may still be reading it. No fence can fix this; `correction()` acquires first.

Finding 2 is the easier one to check and needs no memory-model assumption: the producer writes a stage it has not acquired, unlike `correction()`, which acquires at `M:1142` and then writes at `M:1144`.

Lines are for `main` `fec108a`; these files are identical in v4.9.0. `M` = the mainloop file; `E`, `K`, `S` = `collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp`, `kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp`, `kernel/fmha_tile_scheduler.hpp`.

```cpp
// M:1184-1245, correction_empty() (correction warpgroup, 128 threads)
pipeline_epi.producer_acquire(pipeline_epi_producer_state);   // :1184  stage 0
...
copy(tiled_copy, tOrO, tOgO(_,_,_,_0{}));                     // :1208  zero stage 0 (generic st)
if (epilogue.params.ptr_LSE != nullptr) { ... }               // :1211  optional LSE store (global)
pipeline_epi.producer_commit(pipeline_epi_producer_state);    // :1224  <- no fence before this
++pipeline_epi_producer_state;
copy(tiled_copy, tOrO, tOgO(_,_,_,_1{}));                     // :1227  zero stage 1 ...
cutlass::arch::fence_view_async_shared();                     // :1228
pipeline_epi.producer_acquire(pipeline_epi_producer_state);   // :1229  ... before acquiring it
...
cutlass::arch::fence_view_async_shared();                     // :1244
pipeline_epi.producer_commit(pipeline_epi_producer_state);    // :1245
```

**The rule** (PTX ISA 9.5)

- §8.6 Proxies: "A proxy fence is required to synchronize memory operations across different proxies."
- §9.7.10.28.2 Async Proxy: "Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the async proxy."
- §8.9.5: synchronization (here an mbarrier arrive and wait) orders two accesses to one address only if both are generic, or both use the same proxy in the same CTA. A generic store and an async-proxy read are neither.
- Finding 2, §9.7.10.28.1: "Once an asynchronous copy operation is initiated, modifying the source memory location […] before the asynchronous operation completes, exhibits undefined behavior." By §9.7.10.28.6.2, `wait_group.read 1` (`tma_store_wait<1>()`) leaves the newest group pending.

- One assumption, for finding 1 only: §8.9.1.1 orders `cp.async.bulk` after the issuing thread's earlier instructions; we assume the same of `cp.async.bulk.tensor` (stage 1's existing fence assumes it too).

The example follows these rules everywhere else: stage 1 here fences before its commit (`M:1228`, `M:1244`), `correction_epilogue()` fences after writing either stage (`M:883`), and `correction()` acquires stage 1 before writing it (`M:1142` → `M:1144`).

**Route 1 (stage 0, any tile scheduler).** Time runs downwards.

| # | correction warpgroup | epilogue warp |
|---|---|---|
| 1 | acquire stage 0 (`M:1184`) | |
| 2 | generic stores of zeros to stage 0 (`M:1208`) | |
| 3 | `producer_commit` = `mbarrier.arrive` (`M:1224`); no fence | |
| 4 | | `consumer_wait` (`E:199`) returns |
| 5 | | TMA store reads stage 0 (`E:203`) |

Nothing else orders row 2 before row 5:
- `producer_commit` is a plain `mbarrier.arrive` (`include/cutlass/pipeline/sm90_pipeline.hpp:1211-1213`), a generic-proxy release, and `consumer_wait` only waits (`:1173-1175` → `:1246-1251`).
- The epilogue has no fence between `E:199` and `E:203`.
- The named barrier at `E:222-225` comes after the stores and is compiled out here (`OrderLoadEpilogue` defaults to false, `E:46`).

**Route 2 (stage 1, persistent scheduler).** One CTA runs tile T, then tile T+1 with KV length 0.

| # | correction warpgroup | epilogue warp |
|---|---|---|
| 1 | tile T: commit stage 1 (`M:1166` or `M:1245`) | |
| 2 | | wait stage 1 (`E:207`); TMA store **reads stage 1** (`E:211`); commit group (`E:213`) |
| 3 | | `tma_store_wait<1>()` (`E:215`): the stage-0 store is done reading; the stage-1 store may not be |
| 4 | | release stage 0 (`E:217`) |
| 5 | tile T+1: acquire stage 0 (`M:1184`) returns; it waited only for row 4 | |
| 6 | zero stage 0, commit (`M:1208`, `M:1224`) | |
| 7 | **zero stage 1 (`M:1227`)** | the stage-1 store may still be reading |
| 8 | acquire stage 1 (`M:1229`): too late | |
| 9 | | `tma_store_wait<0>()` (`E:220`), release stage 1 (`E:227`) |

Nothing else orders row 7 after row 9:
- The correction loop moves to the next tile with no other synchronization (`K:480-516`; empty tiles `continue` at `K:501`).
- `PersistentTileScheduler` just adds `gridDim.x` (`S:152-156`).
- `__syncthreads()` runs only at setup (`K:401`).
- The only named barrier (`E:222-225`, `K:566-569`) is MLA-only and spans the load and epilogue warps.

With the individual scheduler each CTA runs one tile (`S:80-83`), so finding 2 needs `--persistent` and more tiles than CTAs (`S:131-133`).

**Steps/Code to reproduce bug**

*Statically.* From the CUTLASS root (the compile needs about 10 GB of host memory):

```bash
nvcc -ptx -arch=sm_100a -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr -DNDEBUG \
  -Iinclude -Itools/util/include -Iexamples/common -Iexamples/77_blackwell_fmha \
  examples/77_blackwell_fmha/77_blackwell_fmha.cu -o ex77.ptx
```

In the PTX (CUDA 13.5), the stage-0 `st.b32 [...], 0` stores (`.loc ... 1208`) are followed by the `mbarrier.arrive.shared::cta.b64` inlined at `1224`. The first `fence.proxy.async.shared::cta` (inlined at `1228`) comes after the arrive.

SASS (`-cubin`, `nvdisasm -g`) of the fp16, d=128, varlen, persistent instantiation (`tma ws 256x128 acc fp32 persistent`), compiled alone with the example's flags; addresses differ in the full example:

```
// correction warpgroup, correction_empty()
09bb0  SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x380c0], R3   // M:1184 acquire stage 0 (empty barrier 0)
0c1a0..0d550  64 x ST.E [Rn.64], RZ                            // M:1208 stage-0 zeros
0dbd0  @!P5 BRA ...                                            // M:1211 LSE store skipped if ptr_LSE == nullptr
0dff0  SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x380b0], RZ        // M:1224 commit stage 0: no FENCE.VIEW.ASYNC.S since 0c1a0
0e160..0f0c0  64 x ST.E [Rn.64], RZ                            // M:1227 stage-1 zeros
0f110  MEMBAR.ALL.CTA
0f120  FENCE.VIEW.ASYNC.S                                      // M:1228
0f150  SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR40+0x380c8], R3   // M:1229 acquire stage 1 (empty barrier 1), after the stores
0f5a0  FENCE.VIEW.ASYNC.S                                      // M:1244
0f5c0  SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR40+0x380b8], RZ        // M:1245 commit stage 1
```

*At run time.* Any varlen batch with a zero-length KV reaches `correction_empty()`; the ctest options `TEST_VARLEN_07` and `TEST_VARLEN_13` include one. Finding 2 needs an empty tile after a non-empty one on the same persistent CTA; on a 148-SM B200 this gives 56 such pairs per launch:

```bash
77_blackwell_fmha_fp16 --persistent --verify --varlen --h=16 --d=128 \
  --varlen-q=1024:1024:1024:1024 --varlen-k=1024:0:1024:0
```

A hit in finding 1 would leave non-zero bytes in an empty sequence's O rows; one in finding 2 would zero part of the previous tile's rows 128–255, which `--verify` would catch.

**What we observed on hardware**

No failure. On two B200s (driver 595.112.07, CUDA 13.5) we ran this kernel (fp16, d=128, varlen, `ptr_LSE = nullptr`, the tightest window) with a device-side check that caught every injected stale row:
- finding 1: 0 stale rows in 1.3e8 stage-0 hand-offs (both schedulers);
- finding 2: counted afterwards from the persistent runs, which hashed all of O: 0 corruptions in 7.1e6 empty-after-non-empty tile pairs (not planned in advance).

The hardware not failing does not make the code correct by the text, and another compiler schedule or GPU may differ. In our own unpublished tests, the general shape (generic stores → barrier → TMA store, no proxy fence) read stale data in litmus kernels under tuned or stressed conditions; a small probe of this exact mbarrier hand-off (H100 only) went stale only under stress. A CUTLASS-based GEMM with every proxy fence removed, and persistent CTAs running more than one tile, wrote stale shared-memory contents (B200, 11 of 12 runs).

**Expected behavior**

The zeros are ordered before the TMA store that reads them, and stage 1 is not overwritten while a TMA store may still read it. The fix below does both, in the code's own idiom, and touches only `correction_empty()` (zero-length KV only). The diff covers the FMHA forward mainloop only.

```diff
--- a/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp
+++ b/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp
@@ -1221,12 +1221,13 @@
       }
     }
 
+    cutlass::arch::fence_view_async_shared();
     pipeline_epi.producer_commit(pipeline_epi_producer_state);
     ++pipeline_epi_producer_state;
 
+    pipeline_epi.producer_acquire(pipeline_epi_producer_state);
     copy(tiled_copy, tOrO, tOgO(_,_,_,_1{}));
     cutlass::arch::fence_view_async_shared();
-    pipeline_epi.producer_acquire(pipeline_epi_producer_state);
 
     if (epilogue.params.ptr_LSE != nullptr) {
       int row_idx = thread_idx + get<0>(TileShape{}) * get<0>(blk_coord) + get<0>(TileShapeQK{});
```

We checked that the patch compiles for sm_100a, that the SASS now has `FENCE.VIEW.ASYNC.S` before the stage-0 commit and the stage-1 `TRYWAIT` before the stage-1 stores, and that our PTX checker no longer reports the stage-0 hand-off. The MLA forward mainloop has an identical `correction_empty()` (`collective/sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp`, `:1178-1239` = FMHA `:1184-1245`; stage-0 zeros `:1202`, commit `:1218`, stage-1 zeros, fence and acquire `:1221-1223`), so the same two changes apply there; we did not build or analyse it. The upstream tests were not run with the patch; a build with only the stage-0 fence passed `verify()` in every hardware run above.

**Environment details**

- Environment location: static analysis on Linux, in Docker (`nvidia/cuda:13.5.0-devel-ubuntu24.04`).
- Hardware runs: B200 on a cloud provider (Runpod serverless), driver 595.112.07.
- CUTLASS `main` `fec108a` / v4.9.0.

**Additional context**

The stage-0 hand-off was flagged by fencecut, a research PTX checker for missing `fence.proxy.async` that we are building; the stage-1 ordering was found by hand while checking that route. Drafted with AI assistance (Claude) and checked line by line by the author. Related in kind: #3653, #3654.
