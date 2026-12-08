# Bug candidates: static checks (rungs 1–2) for C1, C1b, C2, C3, C5, C6

*2026-12-06. Laptop only. No GPU job. The upstream state behind every "unchanged on main" claim is in
`results/candidates-upstream.md`, checked 2026-12-06 23:44–23:50 UTC.*

**Sources.**
- CUTLASS line numbers are v4.9.0 `0383f97`, byte-identical to main `fec108a`, under
  `third_party/cutlass/examples/77_blackwell_fmha/`.
  - `mainloop` = `collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp`
  - `epilogue` = `collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp`
  - `kernel` = `kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp`
  - `sched` = `kernel/fmha_tile_scheduler.hpp`
- ThunderKittens lines are `67845f5` (= main).
- Spec quotes are from `tma-litmus/docs/spec-excerpts.md` (PTX ISA 9.5, frozen 2026-11-24).

**Outputs.**

| file | contents |
|---|---|
| `build/stress/p11/static/rotary_window.json` | C3 numbers (script: `rotary_window.py` next to it) |
| `results/candidate-patches/cutlass_ex77.diff` | C1 + C1b patch |
| `build/stress/p11/static/c1/out/` | the patched persistent ex77 build and its SASS |
| `build/stress/p11/static/c5/` | the TileLang 0.1.14/0.1.15/0.1.16 lowerings and the 0.1.16 PTX |
| `build/stress/p11/static/upstream/` | the cached upstream responses |

## Verdicts at a glance

| id | rung-2 verdict | consequence |
|---|---|---|
| C1 | **window present**: 64 generic zero stores, then the stage-0 commit with no fence; unchanged on main | none |
| C1b | **ordering bug by the text, confirmed in source and SASS.** The stage-1 zero stores come before the stage-1 `producer_acquire`, and under the persistent scheduler nothing else orders them after the previous tile's stage-1 TMA store read | small: the retrospective null is **0 of 7,113,600** windows (B + C), not "5.5M each after a non-empty tile" |
| C2 | already reported (#3529, PR #3537). #3537's classifier covers this FA lowering (an `ldmatrix`/`mma.sync` GEMM counts as generic) | none; the causal/perf SASS item is moot |
| C3 | **window present**: 4/4 (`<64>`) and 6/8 (`<128>`) `LDSM` pending at the lane-0 arrive, with 6–8 instructions from the last one. The producer path to the first `UTMALDG` is 95–96 instructions | for the `hopper_war` twin: the numbers are in the JSON. The rotary stress report's ":55 / :287" register arithmetic is wrong; co-residency needs ≤ 8 registers per thread |
| C5 | **race only on 0.1.9.** 0.1.9's epilogue `wait_group 2` leaves k-tile 30's group uncovered when `wgmma` reads it. 0.1.14, 0.1.15 and 0.1.16 emit `wait_group 1`, which is correct | drop the side note: no new issue |
| C6 | deleted on main; the v1.2.1 lines are recorded | none |

---

## C1. CUTLASS ex77 `correction_empty`, stage 0 has no proxy fence

**Route** (unchanged on main):
1. `correction_empty` runs for a KV length of 0 (`kernel:492-501`).
2. `producer_acquire` of the epilogue pipeline (`mainloop:1184`).
3. Stage 0 is zeroed with generic stores: `copy(tiled_copy, tOrO, tOgO(_,_,_,_0{}))` (`mainloop:1208`).
4. If `ptr_LSE` is set: the LSE is stored (`mainloop:1211-1222`).
5. `pipeline_epi.producer_commit` (`mainloop:1224`). **No `fence_view_async_shared()` between `:1208` and `:1224`.**
6. The epilogue warp: `consumer_wait` (`epilogue:199`), then the TMA store of stage 0 (`epilogue:203`).

The other three hand-offs to the same TMA store are fenced:
- stage 1 of `correction_empty` (`mainloop:1228`, `:1244`);
- both stages of `correction()`, via `correction_epilogue` (`mainloop:883`).

`PipelineE` is `PipelineAsync<2>` (`mainloop:168`), so `_0`/`_1` line up with the pipeline stages.

**Window** (the bug hunt's stress builds, re-run today with `stress/ex77_empty/sass_check.py --expect`, all four PASS):

| binary | stage-0 zero stores (`ST.E ..., RZ`) | arrive | fence between |
|---|---|---|---|
| `none` | 64, `bac0..cee0` | `SYNCS.ARRIVE.TRANS64.A1T0 [UR22+0x280b0]` at `d900` | none |
| `none_persistent` | 64, `c1a0..d550` | `[UR40+0x380b0]` at `dff0` | none |
| `fenced` / `fenced_persistent` | the same | `d9d0` / `e0d0` | `FENCE.VIEW.ASYNC.S` at `d8c0` / `dfe0` |

- The LSE `LDG`/`STG` between the stores and the arrive (`dd40`/`df50` in `none_persistent`) sit behind
  `@!P5 BRA` (`dbd0`, `mainloop:1211`). With `ptr_LSE = nullptr` they are skipped, and the arrive follows the
  stores closely (`results/stress-ex77-empty.md`, "Window note").
- **The patched build has the fence** (C1 + C1b; built today, below): `FENCE.VIEW.ASYNC.S` at `f450`, before the
  stage-0 arrive at `f4d0` (`sass_check.py --expect fenced`: PASS).

**Rung-2 verdict.**
- Spec-level. The generic stores are ordered before the epilogue's async-proxy read only by an mbarrier
  release/acquire. That orders same-proxy accesses only.
  - PTX ISA §9.7.10.28.2 and §8.6 (`spec-excerpts.md:28`, `:143`).
  - Programming Guide §4.13.2.1: "each thread first orders the writes ... in the async proxy via
    `fence_proxy_async`" (`spec-excerpts.md:416`).
- It relies on TN1 (tensor-TMA reads ordered like bulk copies).
- Rung 3 cites CPSC 521's rows: tensor-TMA stores go stale with a barrier only, on H100 and B200 (H§1 item 8). It
  also cites the production-kernel study's stripped CUTLASS GEMM (B200 stale 11/12, `results/summary-hw-correctness.md`).
- The bug hunt's B200 stress null stands: 0 of 1.3e8 hand-offs (`results/stress-ex77-empty.md`, "Outcome").

**Open questions:** none for rung 2.

## C1b. `correction_empty` writes stage 1 before acquiring it

**Route** (unchanged on main):

`correction_empty` (correction warpgroup, 128 threads, `kernel:67`, `kernel:493`):
- `:1184` `producer_acquire` (waits until stage 0 is free)
- `:1208` zero stage 0
- `:1224` `producer_commit` (stage 0 full)
- **`:1227` zero stage 1: `copy(tiled_copy, tOrO, tOgO(_,_,_,_1{}))`**
- `:1228` `fence_view_async_shared()`
- **`:1229` `producer_acquire` (waits until stage 1 is free)**: too late
- `:1244` fence, then `:1245` `producer_commit` (stage 1 full)

Normal path, `correction()` (for contrast):
- `:1096` acquire, `:1107` write stage 0, `:1129` commit;
- **`:1142` acquire, then `:1144` write stage 1**, `:1166` commit.

Epilogue `store()` (one warp, `kernel:70`, `kernel:612`):
- `:199` wait stage 0 full, `:203` TMA store stage 0, `:205` commit group;
- `:207` wait stage 1 full, `:211` TMA store stage 1, `:213` commit group;
- `:215` `tma_store_wait<1>()`: the stage-0 store has read smem; **the stage-1 store may still be reading**;
- `:217` `consumer_release` of stage 0;
- `:220` `tma_store_wait<0>()`: the stage-1 store has read smem;
- `:227` `consumer_release` of stage 1.

**The race.** Take the persistent scheduler. One CTA runs tile T (any tile), then tile T+1 with KV length 0.
1. The correction warpgroup's acquire at `:1184` (tile T+1) waits for exactly one event: the stage-0 release of
   tile T (`epilogue:217`). That comes after `tma_store_wait<1>` only.
2. The warpgroup then zeroes stage 0 (`:1208`), commits it (`:1224`) and **zeroes stage 1 (`:1227`)**.
3. Meanwhile the stage-1 TMA store of tile T (`epilogue:211`) is ordered only before `epilogue:220/227`. Nothing
   makes the `:1227` stores wait for it.

**What else could order it: nothing.**
- **The tile loop:** the correction loop goes straight from one tile to the next with no other barrier
  (`kernel:480-516`). Empty tiles call `correction_empty` and `continue` (`kernel:492-501`).
- **The scheduler:** `PersistentTileScheduler` is static, `block_idx += gridDim.x` (`sched:153-156`). There is no
  scheduler pipeline or barrier.
- **Named barriers:** the only one is `EpilogueBarrier`, between the load warp and the epilogue warp. It is used only
  when `OrderLoadEpilogue` is true (`epilogue:222-225`; `kernel:566-569`, MLA only). ex77's fwd mainloop does not
  set it (default `false_type`, `mainloop:63`; `77_blackwell_fmha.cu:436-441`).
- **`__syncthreads`:** only once, at setup (`kernel:401`).
- **Grep:** `mainloop`, `epilogue` and `kernel` contain no other `NamedBarrier`, `bar.sync` or cluster sync.
- **Individual scheduler:** one tile per CTA. The first stage-1 acquire passes at once (producer start state), so
  C1b needs the persistent scheduler (`--persistent`, `77_blackwell_fmha.cu:266`, `:948-950`).

**Spec rule.**
- PTX ISA §9.7.10.28.1: "modifying the source memory location ... before the asynchronous operation completes,
  exhibits undefined behavior" (`spec-excerpts.md:131`).
- §9.7.10.28.6.2: only `cp.async.bulk.wait_group.read` (here `tma_store_wait<0>`, `epilogue:220`) establishes that
  the source reads are done (`spec-excerpts.md:193-201`).
- H§4.5 puts "modifying the source with no wait" in the undefined-behaviour row.
- No proxy fence can fix this. The `:1228` fence already sits there and does not help. It is an ordering fix: acquire
  before writing.

**SASS** (the shipped `none_persistent` binary, `nvdisasm -g`).

Barriers: `0x380b0`/`0x380b8` are the full barriers of stages 0/1, and `0x380c0`/`0x380c8` the empty barriers
(`SYNCS.EXCH` init at `0d50-0d80`).
- stage-0 acquire: `TRYWAIT [UR40+0x380c0]` at `9bb0`;
- stage-0 zeros `c1a0..d550`; stage-0 commit `dff0`;
- **stage-1 zeros: 64 `ST.E` at `e160..f0c0`, then `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` (`f110`, `f120`), then
  the stage-1 acquire `SYNCS.PHASECHK.TRANS64.TRYWAIT [UR40+0x380c8]` at `f150`**;
- stage-1 commit `f5c0`.

The epilogue warp:
- `TRYWAIT` on full0 at `14240`, then 32 `UTMASTG.5D`;
- `TRYWAIT` on full1 at `14e80`, then 32 `UTMASTG.5D`;
- `DEPBAR.LE SB0, 0x1` at `15dc0`, then the stage-0 release arrive at `15e00`;
- `DEPBAR.LE SB0, 0x0` at `15e10`, then the stage-1 release arrive at `15e40`.

Reproduce with `build/stress/p11/static/ex77/show.py build/stress/p11/static/ex77/ex77_empty.sm_100a.nvdisasm <lo> <hi>`.

**Patched SASS** (`build/stress/p11/static/c1/out/`, the same persistent harness with the patched header):
`TRYWAIT [UR40+0x380c8]` at `f6a0`, **before** the 64 stage-1 zero stores (`f770..fd60`). The stage-0 fence is at
`f450`. See "Patch" below.

**After the patch.** The stage-1 writes are ordered after the epilogue's `tma_store_wait<0>` by the mbarrier
release/acquire. This is the idiom every CUTLASS epilogue uses (and `correction()` already relies on it at `:1142`).
Under the strict M★ this direction is "not ordered" without a fence after the wait; it is ordered under M★⁺ (H§4.5,
row 4).

**Rung-2 verdict.**
- An ordering bug by the PTX text, present in source and SASS on v4.9.0 and main.
- It needs the persistent scheduler and a zero-KV tile that is not the CTA's first tile.
- No failure observed (below).

**Retrospective coverage of the bug hunt's ex77 stress test** (verified from `results/raw/runpod/<job>/summary.json`, recomputed by replaying
`sched:142-150` for each job's batch):
- **The hash covers C1b.** Job C's persistent arm hashed all of O in every counted launch:
  - `hash_words` over `o_words` (`stress/ex77_empty/ex77_empty.cu:301`);
  - the hash field is defined at `:81`.

  A C1b hit zeroes part of the previous tile's stage-1 output, rows 128–255 of a **non-empty** sequence. The
  stale-row checker never looks there (it checks only empty sequences), but the hash changes.
- **Job C** (`a7313c4b`): `none_persistent` ran 2,700 counted launches with one distinct hash (`bdf2f872…`). That is
  the same hash as the individual kernel, which has no C1b window, and `verify()` passed 18/18.
  - 2,048 empty tiles per launch = 5,529,600 stage-0 hand-offs, as the report says.
  - But **not every one follows a non-empty tile on its CTA.** With 148 CTAs and 4 m-blocks, consecutive tiles of a CTA
    differ by 37 batch indices, so empty and non-empty tiles alternate. 72 CTAs, however, *start* with an empty tile.
  - So **1,976 C1b windows per launch, 5,335,200 in the job.**
- **Job B** (`6df27cd9`, `--e-q 256`): 3,600 launches, one hash (`330f22d3…`), 494 windows per launch =
  **1,778,400**.
- **Total: 0 corruptions in 7,113,600 C1b windows**, ≤ 4.2e-7 per window (95 %), on two B200s.
  - Not pre-registered for C1b.
  - The windows ran under `--lse 0`, so there was no `LDG` between the stage-0 zeros and the stage-1 zeros. That is
    the tightest version upstream allows.
- **Did the run exercise the window? Yes, in the sense that matters:** the persistent scheduler, a non-empty tile
  then an empty one on the same CTA, and a check that would see the corruption.
  - Whether the window ever opened in time is unknown. The correction warpgroup must first see the stage-0 release,
    then write 32 KiB of stage-0 zeros (64 `ST.E` per thread), then start on stage 1. The stage-1 TMA store (32
    `UTMASTG` boxes) was issued before the stage-0 release.
  - This is a timing argument, not a measurement.

**Patch** (`results/candidate-patches/cutlass_ex77.diff`). The diff is against v4.9.0, and main's file is identical. It is
one hunk in the mainloop:
- add `cutlass::arch::fence_view_async_shared();` before the stage-0 `producer_commit` (C1);
- move `pipeline_epi.producer_acquire(...)` from after the stage-1 copy to before it (C1b).

What I checked:
- It applies cleanly to the v4.9.0 tree (`git apply --check`, read-only).
- **Compiled:** the stress test's persistent harness (`stress/ex77_empty/`) was built with the patched header as an include overlay (CUDA 13.5
  container, `heavy.sh` + docker `--memory=6g --memory-swap=6g`; 37 s, `memory.peak` 4.35 GB, rc 0, empty build log;
  `build/stress/p11/static/c1/out/build.status`).
- SASS: stage-0 fence present; stage-1 acquire before the stage-1 stores.
- Not run on a GPU, and `verify()` was not run.

**Open questions.**
- Do we want a rung-4 C1b run? That would be a persistent `none` vs `patched` with a check of the non-empty rows.
  Even a short one is already covered by the 7.1M-window null above. My reading is no: report C1b as a text-level
  ordering bug, together with C1.
- The fencecut checker models only the generic→async direction. C1b is async-read→generic-write and was found by
  hand. The report should say so.

## C2. TileLang 0.1.16 FlashAttention sm_100a (K and V)

**Route** (`corpus/out/tilelang/fa_fwd.sm_100a.cu`, TileLang 0.1.16, automatic warp specialization). For K:
1. The consumer warpgroup reads `K_shared` with `ptx_ldmatrix_x4` (`:103`) into `mma_sync` (`:106-107`).
2. It arrives: `mbarrier[2].arrive()` (`:111`), with no fence.
3. The producer waits on `mbarrier[2]` (`:63`).
4. It refills `K_shared` with TMA (`:66`).

V is the same through `mbarrier[3]` (`:198`, `:206` → `:68`, `:71`). The SASS window is in `results/bughunt.md`
"TileLang 0.1.16 FlashAttention": ≥ 6 K `LDSM` pending at arrive @19b0.

**#3529's class.** Consumer generic reads → mbarrier arrive → TMA refill.
- `InjectFenceProxy` fences only generic writes that are followed by async operations in the same thread. PR #3537's
  description says so ("InjectFenceProxy does not cover this case", `upstream/tl_pull_3537.json`).
- It never fences reads before a back-pressure arrive.

**Does PR #3537 cover this lowering? Yes, by its classifier** (`upstream/tl_pull_3537_files.json`, patch to
`src/cuda/transform/producer_consumer_ws.cc`).
- In `ProducerConsumerWSRewriter`, the patch emits `fence_proxy_async` before a consumer back-pressure arrive if
  `HasGenericProxyAccess` finds a generic access to that barrier group's stage buffers.
- Only two operands count as async: the A/B operands of a `T.gemm` whose instruction key is `cuda.wgmma` or
  `cuda.tcgen05`, and the source of a TMA store. Everything else counts as generic.
- This FA's GEMMs lower to `ldmatrix` + `mma_sync`. That is neither wgmma nor tcgen05, so the K and V stages count
  as generic, and the arrives at `:111` and `:206` get a fence.
- The PR's own test "a WS GEMM with wgmma disabled (`ldmatrix` / `mma.sync`, generic reads) is fenced" is this shape,
  on sm_90.

Caveats:
- Not verified by building the PR (no compiler build).
- I did not check what `GetGemmInstructionKey` returns for this config on sm_100a. The generated `mma_sync` is the
  evidence.
- #3537 is open and not on main (`results/candidates-upstream.md`).

**Rung-2 verdict.** Already reported: #3529 (open) and PR #3537 (open, covers it). **Withdrawn** as a new report.
The earlier open item (the SASS of `fa_fwd_causal`/`fa_fwd_perf`) is moot.

**Open question.** None. The default, no comment, stands.

## C3. ThunderKittens rotary: the window numbers

**Route** (`67845f5` = main):
1. `consumer::compute` loads the tile with `warp::load(x, args.input.x[warpid()])`, which is `LDSM` (`rotary.cu:80`).
2. Lane 0 runs `arrive(args.inputs_finished)` (`:81`) with no fence.
3. The barrier needs 8 consumer-warp arrivals (`lcsf.cuh:122`).
4. The producer polls `test_wait(inputs_finished[ring])` (`lcsf.cuh:171`), with `__nanosleep(10)` per loop (`:177`).
5. The producer warp `iter%4` (`rotary.cu:42`) runs `expect_bytes` (`:47`) and 8 `load_async` into the same slot
   (`:48-49`).

**Numbers** (`build/stress/p11/static/rotary_window.json`; the rotary stress test's `none` arm in `build/stress/tk_rotary/rotary_stress.sass`,
CUDA 13.5 `-O3 --use_fast_math`, sm_90a; `decode_ctrl` stall/scoreboard fields):

| | `rotary_template<64>` | `rotary_template<128>` |
|---|---|---|
| consumer arrive (`@!P1 SYNCS.ARRIVE.TRANS64.A1T0`, lane 0) | `0x13a0` | `0x1e70` |
| `LDSM.16.M88.4` pending at the arrive / total | **4 / 4** (`1280`, `12e0`, `1310`, `1340`; SB1–4) | **6 / 8** (`1c80`, `1cc0`, `1d40`, `1d70`, `1da0`, `1df0`); `1ac0` and `1be0` are waited at `1ca0`/`1dd0` |
| pending `LDSM` with no scoreboard | none | none |
| last pending `LDSM` → arrive: instructions / summed stall cycles | **6 / 16** | **8 / 9** |
| first pending `LDSM` → arrive | 18 / 34 | 31 / 37 |
| fence or `MEMBAR` in the window | none | none |
| producer: `PHASECHK` (`lcsf.cuh:171`) → first `UTMALDG.5D` (`tma.cuh:684` ← `rotary.cu:49`) | `0x6390` → `0x6980`: **95 instructions, 337 stall cycles** | `0x7a70` → `0x8070`: **96, 311** |
| producer path contents | the issuing-warp test (`rotary.cu:42`), an integer division for `iter/depth` (`I2F.RP`, `MUFU.RCP`, `F2I`; `rotary.cu:43`), `expect_bytes` `SYNCS.ARRIVE.TRANS64` (`0x66a0` / `0x7d50`), the TMA-loop setup, `ELECT` + 5 `R2UR`. No local-memory access, no fence. Opcode counts in the JSON | same shape |
| one failed poll adds | 35 instructions, 116 stall cycles: `NANOSLEEP 0xa`, an `LDL` with a scoreboard wait, the `outputs_arrived` test (`lcsf.cuh:164`), and back to the `PHASECHK` | 33 / 112 |

Notes:
- Stall cycles are the control-bit stall fields. They are a lower bound on issue time; scoreboard waits, `MUFU`/`LDC`
  latency and warp switching are extra.
- The producer is released only by the **last** of the 8 consumer warps. Its loads go to `x[0]..x[7]` in order, and
  warp *i* reads `x[i]`. So the tightest pairing is when the last warp to arrive is warp 0, whose tile is loaded first.
- These are the `as-rotary` gate numbers for the `hopper_war` twin (`stress/p11/hopper_war/`):
  - pending `LDSM` = 4 and 6–8;
  - last-`LDSM`-to-arrive ≤ 6 instructions / 16 cycles (`<64>`) or ≤ 8 / 9 (`<128>`);
  - producer path ≈ 95 instructions / ≥ 311 stall cycles, plus the poll.

**Register check of the rotary stress report** (`results/stress-tk-rotary.md`; `cuobjdump -res-usage build/stress/tk_rotary/rotary_stress.sm_90a.cubin`):
- **Rotary:** every `lcsf` rotary kernel (none, fenced, pf_p) is `REG:168` with 384 threads (12 warps).
  - Per CTA that is 64,512 registers.
  - At launch each warp holds 168 × 32 = 5,376, so 3 warps per sub-partition hold 16,128 of 16,384.
  - After `setmaxnreg` (producer 24, `group.cuh:60`; consumer 480/2 = 240, `group.cuh:61`), a sub-partition holds
    2 consumer warps and 1 producer warp: 2 × 7,680 + 768 = 16,128 again.
  - **256 registers are left per sub-partition, in both phases.**
- **The cotraffic kernel is `REG:16`**, so a warp needs 512 registers.
- **The report is not consistent.**
  - `stress-tk-rotary.md:53` says 16 registers, but `:55-56` counts the cotraffic block as 32 × 32 = 1,024 ("the
    per-warp allocation unit") and concludes it "can sit on the same SM".
  - `:287` repeats "Registers were not the limit (168·384 + 32·32 = 65,536)", and so does
    `stress/tk_rotary/rotary_stress.cu:27`.
  - These are SM-wide totals with the wrong per-warp size. The per-sub-partition account at `:370-373` is the right
    one: 256 left, and a 16-register warp (512) fits nowhere.
  - So :55/:287's claim that registers were not the limit is wrong. The 0/20 overlap (`:362`) is consistent with
    registers *and* the 112 B shared-memory excess, not with shared memory alone.
- **Minimum for a co-resident kernel:** **≤ 8 registers per thread** (one 256-register allocation unit per warp), at
  most **1 warp per sub-partition**. This assumes warps are placed by warp id mod 4 and an sm_90 allocation unit of
  256 per warp; neither was measured.
  - 8 is reachable: the stress test's `stamp` kernel in the same binary is `REG:8`.
  - `__maxnreg__` cannot force it (`stress/tilelang_fa/helpers.cu:42`: 24 is ptxas's lower bound).
  - The shared-memory excess (`stress-tk-rotary.md:287-293`) must also be removed.

**Rung-2 verdict.**
- Window present in the shipped SASS: pending `LDSM` at a fence-less lane-0 arrive, then a ~95-instruction producer
  path before the slot is refilled.
- Spec-level, relying on TN1 for the tensor-TMA write.
- Rung 3 belongs to the `hopper_war` twin.

**Open questions.**
- The warp-to-sub-partition placement is assumed, not measured. The `hopper_war` co-residency pilot decides X.
- The arrive is lane 0 only (`@!P1`). The other lanes' `LDSM` are in flight too, but `LDSM` is a warp-collective
  instruction with one scoreboard, so this does not change the count.

## C5. TileLang GEMM epilogue (#1850 follow-up): the `cp.async.wait_group` side note

**Proxy part.** Already reported as #4639 / PR #5283, both open and not on main (`results/candidates-upstream.md`).
Withdrawn. The 0.1.16 lowering below still has no `fence.proxy.async` before either epilogue `wgmma` (PTX `:1166` →
`:1452`; `:1765` → `:2055`), which is the #4639 shape.

**Counting on 0.1.9** (`build/bugs/stage/b4_tilelang_1850/gemm.sm_90a.cu`; PTX
`corpus/out/bugs/b4_tilelang_1850/after.sm_90a.ptx`).

Setup:
- K = 1024 and block_K = 32 give 32 k-tiles. There are 3 stages: A at `s·4096` halves and B at `12288 + s·4096`
  halves of `buf_dyn_shmem`.
- Prologue: group G0 = k-tile 0 → stage 0 (`:24-30`); G1 = k-tile 1 → stage 1 (`:33-39`).
- Loop `k = 0..29` (`:40`): commit G(k+2) = k-tile k+2 → stage (k+2)%3 (`:44-50`).
  - Then `cp_async_wait<2>` (`:51`). There are k+3 groups, so G0..Gk are complete.
  - `wgmma` reads stage k%3 = k-tile k (`:56-57`). **Correct.**
- After the loop, 32 groups are committed (G0..G31). No commit follows.

The two epilogue reads:

| epilogue | wait | guaranteed complete | `wgmma` reads | k-tile in that stage | covered? |
|---|---|---|---|---|---|
| 1 | `cp_async_wait<2>` `:73` (PTX `:1194` `cp.async.wait_group 2`) | G0..G29 | A `[0]`, B `[12288]` = stage 0 (`:78-79`) | **30** (30 % 3 = 0, G30, committed at k = 28) | **no** |
| 2 | `cp_async_wait<0>` `:93` (PTX `:1798` `wait_all`) | all | A `[4096]`, B `[16384]` = stage 1 (`:98-99`) | 31 | yes |

- Epilogue 1 waits for all but 2 groups: G30 and G31 may still be in flight.
- So the first epilogue `wgmma` can read k-tile 30's stage before this thread's `cp.async` writes into it are
  complete. The `__syncthreads` (`:74`) does not help, because each thread's own group is incomplete.
- That is a completion race. It is not a proxy issue: the PTX ISA's `cp.async.wait_group` rule makes the data
  readable only once its group is complete.
- 0.1.8 had `cp.async.wait_group 1` here (`before.sm_90a.ptx:1209`), which is correct.

**Counting on 0.1.16** (generated today; the same `matmul` source as 0.1.9, i.e. the v0.1.8 example function).
- Lowered by `corpus/tilelang_gen.py --bug` in `third_party/venvs/tilelang-0.1.16`.
- Flags: `tl.disable_tma_lower` and `tl.disable_warp_specialized`, without `TILELANG_USE_GEMM_V1`. Neither that nor
  any other flag was needed to get the cp.async pipeline.
- Run under `heavy.sh` + `capped.sh -m 6G`. PTX by the generator's nvcc command (CUDA 13.5).
- Output: `build/stress/p11/static/c5/stage/gemm.sm_90a.{cu,ptx}`.

The count:
- Same pipeline: prologue commits `:40`, `:49`; loop `k < 30` (`:50`) with commit `:60` and `cp_async_wait<2>`
  `:61`. Stage k%3 is selected by `increase_descriptor_offset` (`:67`, `:69`). A_shared and B_shared are now separate.
- **Epilogue 1:** `cp_async_wait<1>` (`:85`; PTX `:1166` `cp.async.wait_group 1`). G0..G30 are complete. `wgmma`
  reads stage 0 = k-tile 30. **Covered.**
- **Epilogue 2:** `cp_async_wait<0>` (`:105`; PTX `:1765` `wait_all`). `wgmma` reads stage 1 (`+8192` B, `:110-111`)
  = k-tile 31. **Covered.**
- **0.1.14 and 0.1.15** (same recipe, lowering only; `c5/stage_0.1.14`, `c5/stage_0.1.15`) also emit
  `cp_async_wait<1>` at `:85`.
- The v0.1.16 upstream `example_gemm.py` is rewritten in the new `T.const`/`T.empty` style
  (`c5/src_v0.1.16/example_gemm.py`), which `tilelang_gen --bug` cannot call. So I lowered the old-style function with
  0.1.16; its tile program is the same.

**Verdict: "only on 0.1.9".**
- The miscount is real in 0.1.9 (counted from source and PTX, not run). It is fixed by 0.1.14, 0.1.15 and 0.1.16.
  0.1.10–0.1.13 were not checked.
- No new issue. Drop the side note.

**Open question.** None. If the report ever mentions 0.1.9, call it "a pipeline wait miscount in 0.1.9 under
non-default flags, fixed by 0.1.14", not a finding.

## C6. DeepEP LL send-phase `meta_buffers`

- **On main:** deleted. Main `091d508` (V2.6) has no `csrc/kernels/legacy/` and no `csrc/kernels/internode_ll.cu`
  (`results/candidates-upstream.md`, DeepEP).
- **In v1.2.1** (the latest and only release), the file is `csrc/kernels/internode_ll.cu`:
  1. the leader lane stores `*shared_amaxmin = __nv_bfloat162(amax, amin)` (`:437`), then `__syncwarp()` (`:438`);
  2. the only proxy fence, `tma_store_fence()` (`:469`), is inside `if (enable_cast)` (`:446`);
  3. the elected lane TMA-stores `meta_buffers` (`:724`).

  If the leader's later divisions do not cast, no proxy fence separates the generic store from the async read. This
  is the same shape the known-bugs study flagged in the #642 file (`results/known-bugs-precision.md:343`; `legacy/internode_ll.cu:599`, `:629`,
  `:900`).
- **Rung-2 verdict:** withdrawn (deleted on main). Recorded only. The only shipped copy is a 2025-09 release, which
  predates the `legacy/` move.

## How the checks were run

- **Heavy jobs**, each with `free -m` ≥ 12.7 GB available first, all through `scripts/heavy.sh`:
  - one ex77 container build (6 GB docker cap);
  - three TileLang lowerings and one `nvcc -ptx`, each under `capped.sh -m 6G`.
- **Light jobs:** `cuobjdump`/`nvdisasm` on the 1–4 MB stress-test binaries ran under `capped.sh -m 2G` or directly.
- **No GPU job. No GitHub write.** One read-only `git apply --check` ran in `third_party/cutlass`. It modifies
  nothing; it was not repeated.
- `third_party/` and the CPSC 521 tree are untouched.
