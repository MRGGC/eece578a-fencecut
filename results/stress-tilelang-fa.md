# Stress test: TileLang 0.1.16 FlashAttention forward, sm_100a (cross-proxy WAR on K_shared / V_shared)

2026-12-03: harness, 2 smoke jobs, 1 main job. The candidate is in `results/bughunt.md`. On B200, the
consumer's last `LDSM`s of `K_shared` (`V_shared`) are not waited for before its `mbarrier[2]`
(`[3]`) arrive. The producer then TMA-reloads the same single buffer with tile k+1.

**Outcome (pre-registered wording): null.** Main job 1 (B200 GPU-a650711e, seed 1) recorded **0 weak launches in every arm**.
- Pooled over the 9 `none` arms: 0 of 912,082,488 armed hand-offs, so at most 3.3e-9 per hand-off (95%).
- Per condition, `none` gives 0 of about 3.04e8 each in quiet, smem and gmem: at most 9.9e-9 per hand-off (95%).
- Every per-arm bound is in the results table.

The harness was valid throughout:
- gates, reference and sensitivity (32/32 x 4) pass;
- no `fenced` mismatch, sentinel tile, timeout or hang;
- overlap is proven in 1,012 of 1,012 bystander segments.

Job 2 (the replication) was not run: by rule it runs only if job 1 shows a weak outcome.

## Files

| Path | What |
|---|---|
| `stress/tilelang_fa/gen.py` | lowers the example's `flashattn` (TileLang 0.1.16 venv). Shape `s` is asserted identical to `corpus/out/tilelang/fa_fwd.sm_100a.cu` |
| `stress/tilelang_fa/build.py` | container `nvidia/cuda:13.5.0-devel-ubuntu24.04`: `.cu` -> PTX with the corpus command. Then the host inserts `fence.proxy.async.shared::cta;` before the 2 consumer `mbarrier.arrive.shared::cta.b64` (`fencecut.edit.Editor`; the PTX diff is exactly those 2 lines). Then ptxas, `cuobjdump`, `nvdisasm` |
| `stress/tilelang_fa/helpers.cu` | `stress` (bystander), `gate`, `stamp` |
| `stress/tilelang_fa/sass_check.py` (+ a copy of `sasslib.py`) | scoreboard walk from the consumer's full-barrier wait to each arrive |
| `stress/tilelang_fa/runner.py`, `cudrv.py` | stdlib + ctypes worker harness |
| `stress/tilelang_fa/bundle.py` | assembles `build/stress/tilelang_fa/bundle/`. Refuses unless the cubin sha256 values match `manifest.json` and the SASS check passes on those exact cubins |

## Kernels

- **Shape `s`** is the corpus config: B=1, H=1, Sq=Skv=256, d=64. Grid 4x1x1, so 4 CTAs.
  - The producer loop is `k<4`, so K and V tiles 0-2 are reloaded: **3 K + 3 V racy hand-offs per CTA, 24 per launch** (checked: `fa_fwd.sm_100a.cu:62-72`).
  - K and V are shared by every CTA. The grid scales only through Q rows.
- **Shape `l`** is the same template with H=16, Sq=2368 and Skv=4096. Grid 37x16 = 592 CTAs, 4 waves of 148.
  - That gives 63 K + 63 V hand-offs per CTA: **74,592 per launch**.
  - The `.cu` diff against `s` is only the loop bounds and the `blockIdx.y` index terms.
- Both shapes compile to 240 registers, 4 barriers and 1 KB static shared memory, with 24,576 B dynamic. TileLang's launch is block 256 with that dynamic size.
- **Variants:**
  - `none`: the generated kernel.
  - `fenced`: the PTX of `none` plus the 2 fences.
  - In the SASS, the two differ only by `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` before each arrive (772 vs 776 instructions for `s`). The arrives move later, and every other instruction text is unchanged.
- The `s.none` PTX code is identical to the corpus PTX, apart from debug sections and file-name-mangled symbols.

## SASS evidence (`build/stress/tilelang_fa/sass_check.json`)

The control bits were decoded with `decode_ctrl`. An LDSM counts as waited when a later wait mask (or `DEPBAR`) clears its write scoreboard before the arrive.

| cubin | K arrive | K `LDSM` at the arrive (16 total) | V arrive | V `LDSM` at the arrive (16 total) |
|---|---|---|---|---|
| s.none | `@19b0`, wait mask {} | **5 pending** (sb 1-5: `@18a0 @18f0 @1940 @1970 @19a0`), 3 with no scoreboard, 8 waited | `@27d0`, wait mask {} | **8 pending** (`@2690`..`@27c0`) |
| l.none | `@3bd0` | 5 pending, 3 no-sb, 8 waited | `@49f0` | 8 pending |
| s.fenced | `@1ac0`, waits on the FENCE's scoreboard | 0 pending: `MEMBAR.ALL.CTA @19b0` (rd sb2) -> `FENCE.VIEW.ASYNC.S @19c0` (waits sb2, wr sb2) -> arrive (waits sb2) | `@28c0` | the same chain, `@27f0`/`@2800`/arrive waits sb1 |
| l.fenced | `@3ce0` | the same chain | `@4ae0` | the same chain |

- The last K `LDSM.16.M88.4 R60, [R41+0x3800]` @19a0 sets sb1, and the arrive @19b0 directly after it waits on nothing. This matches bughunt.md.
- The buffer is told by the `LDSM` immediate: `K_shared` is at +0x2000 and `V_shared` at +0x4000. The line table attributes 2 of the 4 Q loads to `:103`.

## Detection design (runner)

- **Inputs.** fp16, N(0,1)-scale: the high byte is quantile-mapped, the low byte uniform, |x| < 2.9, measured std 1.01.
- **Three input sets.**
  - `general`: every K and V tile differs from the next tile at every 16-B position. Asserted: 0 equal positions.
  - `vconst`: every V tile equals tile 0, so a mismatch can only be K.
  - `kconst`: the same for K, so a mismatch can only be V.
- **Reference** = the `fenced` output (quiet).
- **Gates** (quiet, per shape x input set):
  - after 1 warm-up launch, `fenced` has 1 distinct hash over 10 launches;
  - `none` equals `fenced` bitwise over 10 launches;
  - no sentinel tile is left.
- **Every launch:**
  - Output is prefilled with 0xFF;
  - the stream status is polled with a watchdog;
  - the output is compared bitwise with the golden output and its hash is counted.
  - Differing tiles are classified by (b, h, q-block), sentinel vs value, the number of differing halves and the maximum |diff|. Up to 200 are captured as base64.
- **Arms** = (shape, input, variant, condition). They are interleaved in a seeded shuffle, and the first launch of each arm is discarded.
- **Pure-Python reference** of 3 random rows per shape x input: tolerance |out - ref| <= 1e-3 + 4e-3|ref| per element.
- **Sensitivity control** (the `fenced` cubin): one 16-B row of K (then V) tile k is replaced by tile k+1's data, at 32 random (head, k, row, chunk) each.
- **Bystander conditions** `smem` / `gmem`:
  - a co-running kernel on a second stream;
  - one CTA per SM, forced by a shared-memory request larger than half the SM;
  - each warp hammers its own 512-B region with 4-way bank-conflicted `ld/st.volatile.shared.v4` (lane stride 128 B, as Context W), or streams `st.global.v4` to a private buffer (as T4).
  - A gate kernel holds the FA stream until every bystander CTA has checked in.
  - **Overlap is proven per segment:** 148 distinct SMs, and every bystander CTA's [start, end] `%globaltimer` covers the stamps that bracket the FA batch. None may end on its own timeout, because the stop flag is written on the FA stream after the batch.
  - A probe before the rounds runs 1 FA launch next to a 2-s bystander.
- **FA's preferred shared-memory carveout** is a launch attribute; the SASS is unchanged.
  - The quiet arms, gates, reference and sensitivity use the driver default (-1), as TileLang's own launch does.
  - It is set to 100% only around the bystander segments and the probe, where co-residency needs it.
  - This is recorded per arm (`fa_carveout`) and in `fa_carveout_policy` in result.json. Smoke job 2 used 100% in every arm.

**Why there is no in-CTA amplifier (`amp`):**
- `__launch_bounds__(256,1)` / `.maxntid 256`.
- The two `__syncthreads()` (`:53`, `:58`).
- `tl_shuffle_elect<256>` for the Q load: with 384 threads it would elect a second issuer against `mbarrier[4].init(1)`.
- 240 x 256 = 61,440 registers. Extra warps would force a lower register cap and so change the consumer's SASS.

Adding warps would therefore change the kernel's synchronization and register allocation, and the racing instructions would not stay SASS-identical. The co-running bystander is the replacement: the cubin is unchanged, but it is much weaker than Context W (at most 4-5 warps per SM against 28).

## Smoke jobs (B200, endpoint `b200`)

| job | GPU | cost | result |
|---|---|---|---|
| `b608c91f-0781-4629-918c-ca1f593447f9-u2` | GPU-687c5627, driver 595.112.07 | $0.396 (exec 111 s, killed at `--timeout 110`) | gates, reference and sensitivity all passed by t = 3.9 s. The first bystander segment then blocked FA: FA could not co-reside, so it waited for the bystander's 78-s self-timeout, and no round was written |
| `1862f81a-41bb-4f7e-8927-71bfeda6db6a-u2` | GPU-edea2da8, driver 595.112.07 (CUDA 13.2), 148 SMs, 1965 MHz | $0.163 (exec 39 s) | `status ok`. Both co-residency probes failed, so the bystander conditions were dropped. Quiet: 145 rounds |

Smoke job 2, `results/raw/runpod/1862f81a-41bb-4f7e-8927-71bfeda6db6a-u2/result.json`:
- **Gates:** pass for all 6 shape x input sets. `fenced` and `none` each have 1 distinct hash over 10 launches, and `none == fenced`.
- **Reference:** worst |err|/tolerance is 0.063 (`s`) and 0.049 (`l`). The output rms is about 0.1 (`s`) and 0.027 (`l`).
- **Sensitivity:** detected 32/32 for each of `s.K`, `s.V`, `l.K`, `l.V`. The fewest output halves changed by one 16-B substitution were 14,308 / 1,825 / 97,445 / 16,011. The buffer was restored to golden after each.
- **FA time per launch** (CUDA events): `s` 0.0104 ms. `l`: `none` 0.222 ms, `fenced` 0.216 ms (the fenced build is 2.7% faster).
- **Quiet rounds:** 579 counted launches per arm (after the discard), **0 weak, 0 sentinel, and 1 distinct hash (= golden) in every one of the 12 arms**. Armed hand-offs per arm:
  - `l.general`: 4.32e7;
  - `l.vconst` / `l.kconst`: 2.16e7 each;
  - `s.general`: 13,896;
  - `s.vconst` / `s.kconst`: 6,948 each.
- **Probes** (FA `l` next to a 5-warp bystander, carveout 100):
  - with dynamic shared memory 204,800 (one per SM), FA took 2000.2 ms: it waited for the bystander's 2-s timeout, and all 148 bystander CTAs timed out;
  - with dynamic shared memory 2,560, the same: 2000.1 ms.
  - **So shared memory is not the limit.**
  - **Unverified hypothesis** (no GPU money was spent confirming it): the register file is split into 4 sub-partitions of 16,384. FA's 2 warps per sub-partition (15,360) would then leave room for only 1 bystander warp each, and a 5th warp could not fit. In total, FA's 61,440 plus 5 x 768 = 65,280 does fit 65,536.
  - **Fix:** the default is now 4 bystander warps, with a probe ladder (4, one per SM) -> (4, small shared memory) -> (2, one per SM). In the main job, the first rung co-resided.
- **Two other runner changes since smoke 2:**
  - the hash is computed only when the output differs from golden;
  - a `--round-plan` sets inputs and launches per shape.

## Pre-registration (written before any main run)

- **Arms:**
  - `l` x {general, vconst, kconst} x {none, fenced} x {quiet, smem, gmem};
  - `s` x {general} x {none, fenced} x {quiet, smem, gmem}.
  - Interleaved; the first launch per arm is discarded.
- **Predictions:**
  - `fenced`: 0 weak in every arm.
  - `none`, quiet: 0 weak, as in the litmus (quiet launches were clean, and smoke 2 had 0 in 8.6e7 armed hand-offs across the `none` arms).
  - `none`, smem/gmem: most likely 0. The B200 window is narrow, the bystander is much weaker than the in-CTA Context W, and `LDSM` + `UTMALDG` were never shown weak. A positive is possible but not expected.
- **Positive:** weak in >= 3 launches in >= 2 jobs, with the matched `fenced` arm clean. The weak elements must be attributable to the next tile:
  - for vconst, only K could be stale; for kconst, only V;
  - for general, offline recomputation of a captured tile with tile k+1 fragments must explain the values.
- **Invalid harness:**
  - a gate failure, or any `fenced` mismatch;
  - a sentinel tile;
  - a timeout or hang;
  - a bystander segment without proven overlap (that segment's launches are excluded and reported).
- **Null:** reported as "0 of M, at most 3/M per hand-off (95%)" per arm, with M = armed hand-offs. Armed hand-offs per launch:
  - `l.general`: 74,592;
  - `l.vconst` / `l.kconst`: 37,296;
  - `s.general`: 24.

## Main run: job 1 (seed 1)

**Job:** `db7d06a2-5e9a-44e0-9b61-bfb452d4d234-u2`.
- GPU: B200 **GPU-a650711e-f5ee-3e4e-a58c-0f6cd48097df**, driver 595.112.07 (CUDA 13.2), SM clock 1965/1965 MHz.
- Time: exec 246.8 s, delay 8.8 s.
- Cost: **$0.883** (worst case $1.24).
- Raw data: `results/raw/runpod/db7d06a2-5e9a-44e0-9b61-bfb452d4d234-u2/result.json`; `captures.jsonl` is empty.

```
python3 runpod/client.py run --gpu b200 --bundle build/stress/tilelang_fa/bundle --timeout 300 \
  --note "S1 main FA 1 (seed 1)" -- python3 runner.py --out out --budget 240 --seed 1 \
  --round-plan "s=general:200;l=general,vconst,kconst:4"
```

The cubin sha256 values (in result.json) are the bundle's and the SASS-checked ones.

**Setup:** done in 5.5 s.
- Gates pass on all 6 shape x input sets, with default carveout:
  - `fenced` has 1 hash over 10 launches, and `none == fenced`;
  - FA `l`: `none` 0.213-0.215 ms, `fenced` 0.210-0.211 ms.
- The reference passes on all 6.
- Sensitivity is 32/32 for each of s.K, s.V, l.K and l.V.

**Probe:** 4 bystander warps, 204,800 B dynamic shared memory (one per SM), carveout 100.
- FA ran next to the bystander in 0.291 ms.
- 148 distinct SMs, no bystander timeout, and the batch is covered.

**Rounds:** 506 rounds in 240 s, giving 1,012 bystander segments (506 smem + 506 gmem).
- Every segment has proven overlap: 0 gate timeouts, 0 bystander timeouts, 148 distinct SMs, and every bystander CTA interval covers the FA batch.
- The bystander was active: at least 1.04e6 rounds per warp per segment.
- It also slowed FA: `l` `none` took 0.289 ms (smem) and 0.262 ms (gmem), against 0.213 ms quiet. So the traffic reached FA's SMs.

| arm (shape / input / variant / cond) | FA carveout | launches | armed hand-offs M | weak | invalid (sentinel) | distinct hashes | FA ms/launch (median) | overlap proven (segments) | 95% bound per hand-off |
|---|---|---|---|---|---|---|---|---|---|
| s / general / none / quiet | default | 100,999 | 2,423,976 | 0 | 0 | 1 | 0.0132 | n/a | 1.2e-06 |
| s / general / none / smem | 100 | 101,199 | 2,428,776 | 0 | 0 | 1 | 0.014 | 506/506 | 1.2e-06 |
| s / general / none / gmem | 100 | 101,199 | 2,428,776 | 0 | 0 | 1 | 0.0139 | 506/506 | 1.2e-06 |
| s / general / fenced / quiet | default | 100,999 | 2,423,976 | 0 | 0 | 1 | 0.0134 | n/a | 1.2e-06 |
| s / general / fenced / smem | 100 | 101,199 | 2,428,776 | 0 | 0 | 1 | 0.0147 | 506/506 | 1.2e-06 |
| s / general / fenced / gmem | 100 | 101,199 | 2,428,776 | 0 | 0 | 1 | 0.014 | 506/506 | 1.2e-06 |
| l / general / none / quiet | default | 2,019 | 150,601,248 | 0 | 0 | 1 | 0.2128 | n/a | 2.0e-08 |
| l / general / none / smem | 100 | 2,023 | 150,899,616 | 0 | 0 | 1 | 0.2888 | 506/506 | 2.0e-08 |
| l / general / none / gmem | 100 | 2,023 | 150,899,616 | 0 | 0 | 1 | 0.2623 | 506/506 | 2.0e-08 |
| l / general / fenced / quiet | default | 2,019 | 150,601,248 | 0 | 0 | 1 | 0.209 | n/a | 2.0e-08 |
| l / general / fenced / smem | 100 | 2,023 | 150,899,616 | 0 | 0 | 1 | 0.3108 | 506/506 | 2.0e-08 |
| l / general / fenced / gmem | 100 | 2,023 | 150,899,616 | 0 | 0 | 1 | 0.2737 | 506/506 | 2.0e-08 |
| l / vconst / none / quiet | default | 2,019 | 75,300,624 | 0 | 0 | 1 | 0.2128 | n/a | 4.0e-08 |
| l / vconst / none / smem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2888 | 506/506 | 4.0e-08 |
| l / vconst / none / gmem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2623 | 506/506 | 4.0e-08 |
| l / vconst / fenced / quiet | default | 2,019 | 75,300,624 | 0 | 0 | 1 | 0.209 | n/a | 4.0e-08 |
| l / vconst / fenced / smem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.3109 | 506/506 | 4.0e-08 |
| l / vconst / fenced / gmem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2735 | 506/506 | 4.0e-08 |
| l / kconst / none / quiet | default | 2,019 | 75,300,624 | 0 | 0 | 1 | 0.213 | n/a | 4.0e-08 |
| l / kconst / none / smem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2888 | 506/506 | 4.0e-08 |
| l / kconst / none / gmem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2623 | 506/506 | 4.0e-08 |
| l / kconst / fenced / quiet | default | 2,019 | 75,300,624 | 0 | 0 | 1 | 0.2089 | n/a | 4.0e-08 |
| l / kconst / fenced / smem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.3108 | 506/506 | 4.0e-08 |
| l / kconst / fenced / gmem | 100 | 2,023 | 75,449,808 | 0 | 0 | 1 | 0.2736 | 506/506 | 4.0e-08 |

- **Totals, `none`:** 912,082,488 armed hand-offs, all 0 weak:
  - quiet 303,626,472;
  - smem 304,228,008;
  - gmem 304,228,008.
- **Totals, `fenced`:** the same counts, 0 weak (control clean).
- **Outcome in the pre-registered wording.** Null in every arm: "0 of M, at most 3/M per hand-off (95%)".
  - The per-arm bounds are 1.2e-6 (`s`), 2.0e-8 (`l.general`) and 4.0e-8 (`l.vconst` / `l.kconst`).
  - Pooled over the `none` arms: 0 of 9.12e8, at most 3.3e-9.
  - The positive criterion (weak in >= 3 launches in >= 2 jobs) cannot be met, and job 2 was not run.

**What this null shows:** on one B200 (driver 595.112.07), the race was not observed, either quiet or under a co-running bystander on every SM. The bystander used 4 warps of 4-way bank-conflicted shared-memory traffic, or 4 warps of global stores. The detector was deterministic and sensitive:
- 1 distinct hash per arm;
- 32/32 single 16-B substitutions detected;
- the race window was confirmed in the SASS: 5 K / 8 V `LDSM`s pending at each arrive.

**What it does not show:**
- **That the kernel is correct.** The memory model permits the outcome, and the SASS window is real. The bystander (4 warps per SM, in another CTA) is much weaker than the in-CTA stress (3-15 or 28 warps per SM) that made the litmus `war/none` weak on B200. An in-CTA amplifier is not possible without changing the kernel (see above).
- Anything about H100: the sm_90a kernel lowers to a different, MT-only pattern.
- Anything about other TileLang configs (`num_stages > 1`, causal, d = 128) or other drivers.
- Anything about other B200 units: one UUID for the main data, plus 2 smoke UUIDs for quiet only.

**Observation, not a fence-cost result (n = 1 job, CUDA-event median):**
- Quiet: `fenced` `l` is 1.8% faster than `none` (0.209 vs 0.213 ms), and smoke 2 showed 2.7% with carveout 100.
- Under the bystander, `fenced` is slower: 0.311 vs 0.289 ms (smem) and 0.274 vs 0.262 ms (gmem).

## Open questions

1. The 5-warp co-residency failure is put down to per-sub-partition register allocation. This is unverified, and by decision no GPU money will be spent on it.
2. A stronger amplifier would need a modified kernel: more warps, a lower register cap and changed barrier counts. By the rule that the racing instructions must stay SASS-identical, that is not this kernel. It belongs in the litmus families, for example an `LDSM` + `UTMALDG` variant of `war`.
