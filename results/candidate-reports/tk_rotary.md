# Report draft: ThunderKittens rotary (C3), cross-proxy WAR on the lcsf input ring

*Draft, 2026-12-06. Revised 2026-12-07 after review and J1. Nothing has been posted. The author decides and posts by hand.*

## Internal header (for the author; do not post)

**Target.** `HazyResearch/ThunderKittens`, a GitHub issue. The repo has no issue template, so the text is free form and short. Expect a slow response or none: no commits since 2026-09-12.

**Verdict.** Spec-level: the fence is missing by the PTX ISA text, under assumption TN1. No failure has been observed.

**Evidence used**

| What | Where |
|---|---|
| route, window numbers, upstream check | `results/candidates-static.md` §C3; `build/stress/p11/static/rotary_window.json`; `results/candidates-upstream.md` (main = `67845f5`, files unchanged) |
| first hand check and the bug hunt's hardware null | `results/bughunt.md` "ThunderKittens rotary"; `results/stress-tk-rotary.md` |
| spec quotes | `CPSC_521/project/tma-litmus/docs/spec-excerpts.md` §1, §2, §4, §6 |
| model and litmus results | CPSC 521 handoff H§1 items 1-3, H§3 (TN1), H§8.1-8.2; `results/bughunt.md` Method §4 |
| class evidence | TileLang #3529 (read 2026-12-06 via the public API: open, 0 comments) |
| J1 hardware (H100) | `results/candidates-score-hopper-war.md`; job `12276793-f2d7-4b80-a9d7-a31346a7ea52-u2`, `GPU-8fdea78e…`; Dev-1 in `results/p11-prereg.md` (the twin's producer path is 373-375 stall cycles vs rotary's 311-337) |
| patch | `results/candidate-patches/tk_rotary.diff` (sha256 `befb0fab…`) |
| checker runs | `build/stress/p11/r2/tk/check_*.{txt,jsonl}` |

**Checked for this draft**
- The source lines, re-read on the pinned tree (= main): `rotary.cu:47-51, 80-82`; `lcsf.cuh:116, 122, 151-177`; `sync.cuh:67-74` (`arrive` = `mbarrier.arrive.release.cta`); `tile/tma.cuh:674-690` (`load_async`, no fence) and `:113` (`store_async`, fenced).
- **The SASS window, from a fresh build of the unmodified upstream file.** The `nvcc … -cubin` command in the text, capped, gives `build/stress/p11/r2/tk/rotary_upstream.sass`; `grep -B36` shows all four `LDSM` (cuobjdump prints two lines per instruction). The producer has no fence between its `inputs_finished` wait (`0x6390`) and the first `UTMALDG` (`0x6980`); its only `FENCE.VIEW.ASYNC.S` are in the store step (`0x50e0`-`0x5e40`) and the setup (`0x0190`). It reproduces the static checks' window exactly: four `LDSM` at `0x1280/12e0/1310/1340`, the arrive at `0x13a0`, and the first reads of all four destination register quads at `0x13b0` or later. I checked that no LDSM destination register is read between the first `LDSM` and the arrive. The standalone harness instantiates only `<64>`; the `<128>` numbers (6/8 at `@1e70`) come from the static checks' control-bit decode of the rotary stress build.
- **The patch, built to PTX** with the corpus flags (stub `build/stress/p11/r2/tk/tk_rotary_patched.cu`, a patched copy outside `third_party/`). Against `corpus/out/bughunt/tk_rotary.sm_90a.ptx`, the only instruction change per instantiation is the added `fence.proxy.async.shared::cta; bar.warp.sync -1;`. The rest of the diff is debug-string bytes.
- **`fencecut check --reading all`, unpatched vs patched** (PTX sha256 `de7921d0…` vs `3488ecf6…`):

  | per instantiation (`<64>` and `<128>` alike) | Relaxed | Strict |
  |---|---|---|
  | unpatched: `ldmatrix` `:80` → TMA load (`r->async-w`) | 21 findings | 2 |
  | patched: the same class | **0** | **0** |
  | both: `stmatrix` `:104` → TMA load (`w->async-w`) | 21 | 1 |

  - The remaining `w->async-w` row is the known false positive: the output and input buffers are separate allocations (`bughunt.md`). So the verdict line still reads "unfenced".
  - The Issuer reading still flags the `ldmatrix` route. That is expected: it counts only fences in the TMA-issuing thread.

**Confidence**
- **High** that, by the PTX text, nothing orders the reads before the reload that the arrive releases (given TN1).
  - The release/acquire pair cannot order across proxies.
  - One fenced path does exist: read → `outputs_arrived` (`:106`) → the producer's store-step fence. But it reaches only reloads issued after that store step, not this one.
- **High** that the window exists in the shipped SASS.
- **Low / unknown** that it fails in practice: 0 weak in 765 quiet H100 launches.

**Weakest points a maintainer may raise**
1. "It never failed." True: we say so.
2. "The Programming Guide's own TMA pipeline example does the same thing." True (PG §4.13.2.1.1). The text addresses it in one sentence; cut that sentence if you prefer not to point at NVIDIA's example.
3. The mbarrier text says prior accesses "are performed" when the wait returns. The text answers this in three ways: §8.6 and §8.9.5; the program-order scope of §9.7.15.16.19, since only lane 0 arrives; and #3529.
4. "The producer does fence." It does, in `store_async`, but before the wait that brings these reads in. The text says so.

**Open questions for the author**
- The Programming Guide example is now a "known objection" line with the differences stated. Cut it if you prefer not to point at NVIDIA's example.
- The mamba2 sentence was dropped, to keep the text short.
- The text does not mention the separate sin/cos indexing issue. It says that we did not run the repo's rotary test, without giving the reason.

**Word count.** About 1,080 words of report text (above the ~900 target, after the review's additions), plus code blocks. The hardware section is about 150 words.

---

## Ready-to-paste text

**Title:** `kernels/rotary`: input slot released to the TMA producer without `fence.proxy.async` (cross-proxy WAR on the lcsf input ring)

### Summary

Each consumer warp in `kernels/rotary/rotary.cu` reads its input tile from shared memory with `ldmatrix`, then arrives on `inputs_finished`. The producer waits on that barrier and TMA-loads the next tile into the same slot. No `fence.proxy.async` lies between the generic-proxy reads and the async-proxy write, so by the PTX memory model the refill may land before the reads complete. **We have not seen a wrong output** (details below). This report rests on the PTX ISA text and the compiled code, at main `67845f5` (unchanged since 2026-09-12).

### The rule

- PTX ISA 9.5 §8.6: "A proxy fence is required to synchronize memory operations across different proxies."
- §9.7.10.28.2 (Async Proxy): "Accessing the same memory location across multiple proxies needs a cross-proxy fence. For the async proxy, fence.proxy.async should be used to synchronize memory between generic proxy and the async proxy."
- CUDA Programming Guide §3.2.2.3.1, for an async thread in the async proxy (TMA): "Prior and subsequent normal loads and stores to the same address are not guaranteed to maintain their ordering. A proxy fence is required to synchronize them across the different proxies to ensure proper memory ordering."
- §8.9.5: proxy-preserved base causality order relates two accesses to one address only if both are generic, both use the same proxy in one CTA, or they are aliases with an alias fence on the path. A generic `ldmatrix` read and a TMA write match none of these, so an mbarrier release/acquire chain alone does not order them.
- One assumption: §8.9.1.1 orders `cp.async.bulk` after the issuing thread's earlier instructions; we assume the same of `cp.async.bulk.tensor`.

### The route (main `67845f5`)

1. `rotary.cu:80`: `warp::load(x, args.input.x[warpid()])` issues `ldmatrix` reads of input slot r.
2. `rotary.cu:81`: `if(laneid() == 0) arrive(args.inputs_finished);`, which is `mbarrier.arrive.release.cta` (`include/ops/thread/util/sync.cuh:67-74`). There is no fence before it.
3. Once all 8 consumer warps have arrived (`prototype/lcsf/lcsf.cuh:122`), the producer's wait on `inputs_finished[input_ring]` succeeds (`:151`, `:158`, or the `test_wait` poll at `:171`). It calls `producer::load` on the same slot (`:153`, `:160`, `:173`).
4. `rotary.cu:47-49`: `warp::tma::load_async(args.input.x[i], …)` is `cp.async.bulk.tensor.5d…` (`include/ops/thread/memory/tile/tma.cuh:684`), an async-proxy write into the slot just read.

### Why nothing else orders it

- **The ring.** The 3 stages delay the refill but do not order it.
- **The mbarrier.** §9.7.15.16.19 covers accesses "requested prior, in program order, to mbarrier.arrive".
  - Only lane 0 arrives, so lanes 1-31's share of the `ldmatrix` is outside that sentence.
  - Even for lane 0, we read it, with §8.6 and §8.9.5, as a guarantee within the generic proxy. #3529 below shows that the hardware need not extend it to a TMA write.
- **The rest.** `__syncwarp()` (`:82`) comes after the arrive, and `__nanosleep(10)` (`lcsf.cuh:177`) is only a delay.
- **The producer's fences.** `tma::load_async` has no fence (`tile/tma.cuh:674-690`). `tma::store_async` fences (`tile/tma.cuh:113`), but the store step runs before the `inputs_finished` wait (`lcsf.cuh:164-171`). That fence precedes the wait that brings these reads in, so it is not on their path.

### Compiled code (CUDA 13.5, sm_90a)

```
cd ThunderKittens
nvcc -arch=sm_90a -cubin -O3 -std=c++20 --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr \
     -DNDEBUG -DKITTENS_HOPPER -include chrono -Iinclude -Iprototype kernels/rotary/rotary.cu -o rotary.cubin
cuobjdump -sass rotary.cubin | grep -B36 -m1 'SYNCS.ARRIVE.TRANS64.A1T0'
```

```
/*1280*/   LDSM.16.M88.4 R24, [R24] ;
/*12e0*/   LDSM.16.M88.4 R16, [R19] ;
/*1310*/   LDSM.16.M88.4 R12, [R13] ;
/*1340*/   LDSM.16.M88.4 R20, [R21] ;
/*1350*/   MOV R63, R62 ;            ... address arithmetic only ...
/*13a0*/   @!P1 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R63+URZ], RZ ;    // arrive(inputs_finished)
/*13b0*/   IMAD.U32 R72, R24, 0x10000, RZ ;                       // first read of an LDSM result
```

- ptxas scheduled the arrive above the bf16→fp32 conversions. In `<64>`, none of the four `LDSM` results has been read when lane 0 arrives, and the control bits show no wait on their scoreboards.
- This command builds the standalone harness, which instantiates only `<64>`. In a build that also instantiates `<128>` (the torch binding's other head size), 6 of its 8 `LDSM` are pending at the arrive.
- No fence lies between the `LDSM`s and the arrive. None lies in the roughly 95 instructions from the producer's wait (`0x6390`) to its first `UTMALDG` (`0x6980`) either; its fences (`0x50e0`-`0x5e40`) belong to the store step.

### Related evidence

- **TileLang #3529 (open)**, the same mechanism in another code base: `ld.shared` of a stage still pending at `mbarrier.arrive`, then the producer's TMA refill. On H200, 20/20 launches were wrong with fast math and 20/20 clean with `fence.proxy.async.shared::cta` before the arrive. It shows the mechanism, not that rotary fails (`LDS`, other timing).
- **Our litmus tests** of `ld.shared` → arrive → TMA reload, with no fence, read refilled data in every launch under shared-memory stress (H100, B200), and in no quiet launch.
- **A known objection:** the Programming Guide's multi-stage example (§4.13.2.1.1) also refills a stage after `__syncthreads()` with no proxy fence. It uses a non-tensor bulk copy and a full `bar.sync`, not a lane-0 arrive. Its own §3.2.2.3.1, quoted above, contradicts it, and in our litmus runs the pattern read refilled data under stress.

### Proposed fix

```diff
--- a/kernels/rotary/rotary.cu
+++ b/kernels/rotary/rotary.cu
@@ -78,6 +78,10 @@
             rt_fl<16, headdim> x;
             rt_fl<16, headdim/2> x1, x2, temp1, temp2;
             warp::load(x, args.input.x[warpid()]);
+            // The producer refills this slot with TMA (async proxy) once every consumer warp has
+            // arrived. Order this warp's generic-proxy ldmatrix reads before that write.
+            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
+            __syncwarp();
             if(laneid() == 0) arrive(args.inputs_finished);
             __syncwarp();
             for(int i = 0; i < headdim/32; i++) {
```

- Every lane fences its own share of the warp-collective `ldmatrix`. The added `__syncwarp()` then orders all 32 lanes before lane 0's arrive, so the release covers every lane's reads, which today's code does not guarantee (see above). This is the inline-asm form `tma.cuh` already uses.
- A producer-side fence, after its wait and before `load_async`, would also do. We prefer the consumer side, where the fence follows the loads it orders.
- **Checks:**
  - The PTX of each instantiation changes only by `fence.proxy.async.shared::cta; bar.warp.sync`.
  - A research PTX checker (below) no longer finds the `ldmatrix` → TMA-load route.
  - On H100, the same change gave output bit-identical to the unmodified kernel in every launch, with the same median time per launch within 0.001 ms.
  - We did not run the repo's own rotary test.

### Hardware results (H100)

- **#3529's kernel on our H100:** wrong in 4,662/4,662 launches as generated; 0/4,662 with a fence before the arrive, and 0/4,662 with precise math.
- **A twin with rotary's SASS shape** (`LDSM.x4` pending at a lane-0 arrive, then a TMA reload of the slot):
  - with the reload issued at once, stale in 1,135/1,135 launches under in-CTA shared-memory stress, 0/1,135 fenced, and 0/2,641 quiet;
  - with rotary's producer timing (slightly slower, by static count), 0/14,689 quiet and 0/14,481 stressed (≤ 2.1e-4 per launch, 95 %), while a known-weak litmus WAR was stale in 60/60 in the same job.
- **Rotary itself:** 0 stale in 765 quiet launches on 2 GPUs. The stress changes its code, and no co-running kernel ever overlapped it.

So this instruction shape goes stale on H100 when the reload follows at once under in-CTA stress. With rotary's own timing, we saw no stale read.

### How this was found

We found this with fencecut, a research PTX checker for missing `fence.proxy.async`. This report was drafted with AI assistance and checked by the author against the source, the PTX and the SASS.
