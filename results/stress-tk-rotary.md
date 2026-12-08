# Stress test: ThunderKittens rotary input-ring WAR

2026-12-03. Candidate from `results/bughunt.md` ("ThunderKittens rotary", `67845f5`):
- The consumer runs `warp::load` (LDSM) on input slot r, then lane 0 arrives on `inputs_finished[r]`
  with no `fence.proxy.async`.
- The producer waits on that semaphore and TMA-loads iteration it+3 (`load_iter`+3; iterations are
  batch×head at fixed rows, `rotary.cu:30`, `:42-45`) into the same slot.

Status (2026-12-03): **null result on H100 in the quiet condition. The in-SM cotraffic condition
was not achieved.**
- Main jobs `92f6b30e…` and `2adc8f62…` ran on 2 GPU UUIDs, with arms `none`, `fenced` and `pf_p`,
  both oracles, and upstream's launch configuration.
- 0 weak launches in every arm. Every gate item passed in both jobs.
- See "Main jobs" for the outcome in the pre-registered wording.
- Cotraffic serialised with rotary in step 0, in step 0b (less dynamic shared memory) and in step 0c
  (carveout set to MaxShared). Two hypotheses were tested and failed.
- No cotraffic main job was run. See "Step 0c".
- Total rotary spend: $0.634.

## Files

| Path | What |
|---|---|
| `stress/tk_rotary/rotary_stress.cu` | Host harness and the `fenced` and `pf_p` arms (copied functions, changes marked). `rotary.cu` is included unchanged, with its harness `main` renamed |
| `stress/tk_rotary/lcsf_amp.cuh` | `amp` copy of `prototype/lcsf/lcsf.cuh`. **Disqualified, see the SASS section** |
| `stress/tk_rotary/build.sh` | Container build (`nvidia/cuda:13.5.0-devel-ubuntu24.04`, via `heavy.sh`, `--memory=6g`), SASS dump, `ldd` in the worker image, sha256, SASS checks |
| `stress/tk_rotary/sass_check.py` | (1) LDSM → `SYNCS.ARRIVE` scoreboard windows, from `sasslib.decode_ctrl` wait masks. (2) Identity of the consumer and producer windows against `none`, control bits included |
| `stress/tk_rotary/coord_units_test.cu` | sm_89 test of TK coordinate units (side finding). Not part of the stress binary |
| `build/stress/tk_rotary/bundle/rotary_stress` | The binary to ship. **sha256 `41a88e171d57a5901729e779484c5f1e160f67466c332bd003cd13dc755bfc38`** |
| `build/stress/tk_rotary/{rotary_stress.sass, sass_check.txt, build.log, ldd.txt, sha256.txt}` | Evidence for that binary |

Build flags:
- `kernels/common.mk` (ARCH=SM90), as in `corpus/build.py` `bughunt_targets()`:
  `-std=c++20 -O3 --use_fast_math -lineinfo --expt-extended-lambda --expt-relaxed-constexpr -DNDEBUG -DKITTENS_HOPPER`;
- `-gencode=arch=compute_90a,code=sm_90a`, because `-arch=sm_90a` emitted `compute_90` PTX that
  ptxas rejected (`setmaxnreg`);
- static cudart and `-lcuda`.

`ldd` in `mrggc/tma-litmus-worker:v1`: everything resolves except `libcuda.so.1`, which is injected at
run time. Both smoke jobs loaded and ran the binary.

## Arms

| Arm | Kernel |
|---|---|
| `none` | upstream `lcsf::kernel<rotary_template<D>>` |
| `fenced` (reference) | `rotary_fenced<D>`: every lane runs `fence.proxy.async.shared::cta`, then `__syncwarp()`, then lane 0 arrives |
| `pf_p` | `rotary_pfp<D>`: the issuing lane runs `fence.proxy.async.shared::cta` after the producer's wait, before `expect_bytes` and the TMA loads |
| `amp`, `amp_fenced` | built, but **not valid**: their consumer windows are not identical to `none` (below) |

Condition `--cotraffic-us U` (the replacement amplifier):
- Before every rotary launch, of every arm, the harness starts a global-store kernel on a second
  stream: one 32-thread block per SM, 16 registers, storing 16 B per lane per round to a private
  64 KiB window for U µs.
- Rotary uses 168 × 384 = 64,512 registers per CTA; a cotraffic block adds 32 × 32 = 1,024 (the
  per-warp allocation unit). That is exactly 65,536, so the block can sit on the same SM as a rotary
  CTA and its stores come from inside the SM, as in the litmus Context T4.
- Overlap is proven per launch:
  - the host waits on a mapped "started" flag;
  - globaltimer stamps run on the rotary stream just before and after the kernel;
  - every cotraffic block records its start, end and `%smid`.
  - A launch counts as overlapped if the earliest cotraffic start ≤ the pre-stamp and the latest
    end ≥ the post-stamp. If rotary CTAs could not co-reside, they would wait for cotraffic to end
    and the launch would fail this test.
- Nothing in the kernel changes, so the SASS is that of `none`.

## SASS of the shipped binary (`41a88e17…`; device SASS identical in `dfe4808c…`, used by step 0b and the main jobs)

`sass_check.txt`.

| Kernel | Input arrive | LDSM not waited at the arrive | Fence in the window | Producer poll-loop load (PHASECHK .. UTMALDG) |
|---|---|---|---|---|
| `none<64>` | @13a0 | **4/4** | none | @6390..@6980, no fence |
| `none<128>` | @1e70 | **6/8** | none | @7a70..@8070, no fence |
| `fenced<64>` | @1740 | 0/4 | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` | identical to `none` |
| `fenced<128>` | @24e0 | 1/8 (an LDSM with no scoreboard, before the MEMBAR) | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` | identical to `none` |
| `pf_p<64>` / `pf_p<128>` | @13a0 / @1e70 | 4/4 / 6/8 | none | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` in the window (@6430..@6a70 / @7b10..@8160) |
| `amp<64>` / `amp<128>` | @13b0 / @1df0 | 4/4 / 7/8 | none | different from `none` |

Identity check against `none`:
- The rule: text with branch and `BSSY` targets normalized, and control bits, must match.
- `pf_p` consumer window: **IDENTICAL** (19 and 60 instructions).
- `fenced` producer window: **IDENTICAL**.
- `amp` consumer windows: **DIFFERENT**:
  - D=64: 19 vs 21 instructions; the first difference is a register (`IADD3 R63` vs `R65`);
  - D=128: 60 vs 51 instructions, with 7/8 loads pending instead of 6/8.
- So under the identity rule `amp` is out. The amplifier is cotraffic instead.

Other checks:
- `none` matches `bughunt.md` exactly: @13a0 with 4/4, and @1e70 with 6/8.
- ptxas reports spills, for example 8 B stores / 12 B loads in `none<128>`. They are the same in
  `none` and `fenced`.

Why the amplifier cannot be a separate stress warpgroup:
- **Trap 1:** in `lcsf.cuh`, `warpid() >= NUM_CONSUMER_WARPS` sends every extra warp down the
  producer path.
- **Trap 2:** `everyone::sync(15)` counts all threads.
- Avoiding both requires a patched kernel. The register pool rules that out:
  128·24 + 128·24 + 256·240 = 67,584 > 65,536 at a 512-thread launch, so the consumers'
  `USETMAXREG.TRY_ALLOC` would spin forever.

## Detection (`rotary_stress.cu`)

**Primary oracle `identity`:**
- cos = 1, sin = 0, and x is a non-zero integer with |v| ≤ 256 (exact in bf16).
- The kernel is then an exact identity (`rotary.cu:91-97`): `out == x` bitwise, with no tolerance,
  whatever FMA contraction the build used.
- The harness checks on the host that the oracle is exact.
- Each bad element is classified as:
  - stale-at-+3 (`s3`: equals x of iteration it+3, same rows, which is the reload);
  - `s6`;
  - `p3` (the output slot's previous occupant, a store-side race);
  - `unwritten`;
  - `other`.

**Secondary oracle `rope`:**
- Real RoPE tables, a float CPU reference within |ref|/64 + 1/256, and bitwise comparison against
  `fenced`.
- It models the kernel's sin/cos rows as built (side finding below), and checks that model against
  the golden output.

Every launch:
- O is prefilled with the sentinel 0xFFFF.
- The CUDA status is checked, with a watchdog: a launch still running after `--launch-timeout-s`
  writes `<out>.hang.json` and the process exits 5.
- An on-device per-tile comparison counts bits that differ from the `fenced` golden (launch 0),
  elements off the oracle, and unwritten elements.
- An order-independent 64-bit hash of the output is recorded. The report gives the distinct hashes
  per arm, which must be 1 for `fenced`.
- One warm-up launch per arm is not counted. The arms run round-robin in one process.

Before the stress loop:
- Distinctness at +3 and +6 (every pair differs).
- The fraction of elements where a stale-at-+3 value would be invisible to the oracle (sampled).
- **Sensitivity control:**
  - Launch `fenced`, then replace one random 16-byte row chunk of tile t with tile it+3's oracle data.
  - The comparison must flag exactly tile t, and the host must classify it as s3 (+ own) with no
    `other`. This is repeated `--sensitivity` times (default 32).
  - The process exits 4 if any substitution is missed, or if the golden check fails.

The JSON holds:
- GPU name and UUID, driver, runtime; the configuration and hand-offs per launch;
- golden, sensitivity, distinctness, cotraffic overlap and SMs;
- per arm: launches, weak launches (bitwise / oracle), tiles, ms (mean/p10/p50/p90/max), distinct
  hashes, classes, per-launch differing tiles, and the first 64 differing tiles (b, h, rows, CTA,
  iteration, warp).
- The job command also writes `sha256sum` of the binary.

The `rope` oracle models the kernel's sin/cos rows as built: see "Side finding (not a fence issue)".

## Smoke jobs (H100, both timed out)

| Job | GPU UUID | Binary | Result | Cost |
|---|---|---|---|---|
| `57d3f4f6-6d4a-425e-b6e4-8d0d3c8cdaf1-u1` | GPU-64a04dd0-a4fe-928f-5da3-a6c14c2c8153 | `033228eb…` | the RoPE golden failed: 67,094,548 of 69,206,016 elements out of tolerance, 0 unwritten (the sin/cos rows above). Killed at 90 s inside the D=64 run | $0.167 |
| `4b79b8cf-d4d1-4e9d-a0c6-b39627be3ede-u1` | GPU-1fa99820-b659-b141-4b42-dc04b0aaca11 | `fc60f51c…` | the golden passed (0 out of tolerance, 0 unwritten; model0 fails 0 of 4.3 M). **Then no output for about 85 s; killed at 90 s.** That run had arms `none,fenced,amp,amp_fenced`, amp `shared`, 16 rounds, no cycle bound, and no watchdog | $0.170 |

Driver 595.112.07, setup 0.4 s for D=64 (69 M elements). The `fenced` kernel ran correctly in both
jobs.

**Most likely cause of the hang (unconfirmed):**
- In `amp`, every producer warp tracks the semaphore phases itself, with parity `test_wait`, and only
  warp `i % 4` issues iteration `i`.
- A warp kept in a stress burst while one slot completes two phases (one TMA round trip, because the
  consumers arrive right after their LDSM) sees the wrong parity. It waits forever, and its
  iterations are never issued.
- `amp` is dropped anyway, so step 0 below also confirms that `none`, `fenced` and `pf_p` finish
  (watchdog on).

## Pre-registration and plan (written before any stress data)

Sizing:
- 132 CTAs (N=4224, B=16: one per H100 SM, occupancy 1).
- Armed hand-offs per launch = CTAs × (iterations − 3):
  - D=64, H=64: 132·253 = 33,396, so 1e6 takes ≥ 30 launches;
  - D=128, H=32: 132·125 = 16,500, so ≥ 61 launches.
  - The per-warp-tile count is 8× that. Only the last-arriving warp can really race.
- Per-launch cost, estimated: 1-3 ms (memset, kernel, a 1-2 GB compare, the counter copy), or about
  4 ms with 2 ms of cotraffic. Each arm reaches 10³-10⁴ launches in 20 s.

**Smoke gate (step 0), one H100 job with `--timeout 90` (worst case $0.25)**, each group its own
process under `timeout 25`:
1. `--d 64 --h 16 --variants none,fenced,pf_p --launches 20` (identity);
2. `--d 128 --h 16 --variants none,fenced --cotraffic-us 2000 --launches 20`;
3. `--d 64 --h 16 --oracle rope --variants none,fenced --launches 20`.

Gate:
- `none == fenced` bitwise over ≥ 10 quiet launches;
- `fenced` has 1 distinct hash;
- sensitivity 32/32 detected and classified;
- cotraffic overlapped in every launch, on ≥ 128 SMs;
- no watchdog.

**Main jobs** (H100, `--timeout 120`, worst case (120+65)·$0.0016361 = **$0.30** each):

| Group | Arms | Condition | Budget | Launches per arm |
|---|---|---|---|---|
| Q64 | none, fenced, pf_p | quiet, identity, D=64, H=64 | 20 s | ≥ 30 (expect 10³) |
| Q128 | none, fenced, pf_p | quiet, identity, D=128, H=32 | 20 s | ≥ 61 |
| C128 | none, fenced, pf_p | cotraffic 2000 µs, identity, D=128, H=32 | 25 s | ≥ 61 |
| R128 | none, fenced | quiet, rope, D=128, H=32 | 10 s | ≥ 20 |

- Every launch count is a minimum of 20 interleaved launches, with the first discarded.
- Run 2 jobs on 2 different H100 UUIDs: **$0.60 worst case**.
- Optional third job: a cotraffic ladder at 500, 2000 and 8000 µs ($0.30).
- Rotary total: $0.34 spent + $0.25 + $0.60 (+ $0.30) = **≤ $1.49 worst case**.

Readings:
- **Positive:** weak (bitwise and oracle) in ≥ 3 launches in ≥ 2 jobs. In addition:
  - the matched control (`fenced`) is clean, with 1 hash;
  - every weak element is classified s3/s6 (stale), with 0 `other` and 0 unwritten;
  - `pf_p` is reported alongside. It is expected clean, as `pf_p` was in the litmus.
- **Invalid harness:** a control mismatch (`fenced` ≠ golden, or > 1 hash), a sentinel, any `other`,
  a failed sensitivity control, a watchdog timeout, or cotraffic not overlapped.
- **Null:** reported per arm and condition as "0 of M launches, ≤ 3/M per launch (95%); ≤ 3/(M·n)
  per armed hand-off", where n is the hand-offs per launch above. The per-hand-off bound assumes independence, which does not hold within a
  launch, so the per-launch bound is the primary one.

What a null would and would not show:
- It would show that on H100 (driver 595, ptxas 13.5 schedule, this shape) the unwaited-LDSM window
  before the TMA reload is not observable, quiet or under in-SM global-store traffic.
- It would not show the kernel correct: the PTX model leaves the read unordered with the async
  write, and the SASS window exists.
- It would not cover other GPUs. B200 needs an sm_100a build and its own SASS check.
- It would not cover in-SM shared-memory stress. The `amp` route is closed by the identity rule and
  the register pool.
- For comparison, the litmus `war/none` was weak in every launch under W and T4 and clean when quiet,
  but with `LDS.128` and a lone producer lane polling continuously. Here the reader is LDSM and the
  reload is a tensor TMA of 8 tiles issued after `__nanosleep(10)` polling.

## Step 0: gate job (H100, 2026-12-03)

Setup:
- Job `a04e0be1-f005-433a-a85c-1de5a56cd68b-u2`, GPU `GPU-1fa99820-b659-b141-4b42-dc04b0aaca11`,
  driver 13020 (595.112.07), runtime 13050.
- Binary sha256 `41a88e171d57a5901729e779484c5f1e160f67466c332bd003cd13dc755bfc38`, as shipped and
  as recorded by the job.
- Cost $0.029 (delay 1.5 s, execution 11.2 s). All three processes exited 0, with no watchdog.
- Raw output: `results/raw/runpod/a04e0be1-f005-433a-a85c-1de5a56cd68b-u2/s0_{q64,c128,r64}.json`.
- Every group used B=16, H=16 and N=4224, so 132 CTAs, 64 iterations, 8,052 armed slot reloads per
  launch (64,416 warp tiles).
- Each group had 20 counted launches per arm, interleaved, after 1 discarded warm-up.

Per group, the same for every arm:

| Group | Arms | Golden | Sensitivity |
|---|---|---|---|
| Q64 (identity, D=64, quiet) | none, fenced, pf_p | ok: 0 off the oracle, 0 unwritten | 32/32 detected, 32/32 stale-at-+3 |
| C128 (identity, D=128, cotraffic 2,000 µs) | none, fenced | ok | 32/32, 32/32 |
| R64 (rope, D=64, quiet) | none, fenced | ok (as-built sin/cos model: 0 fails; intended model: 4,103,262 of 4,325,376) | 32/32, 32/32 |

Per arm:

| Group | Arm | Launches | Armed hand-offs | Weak (bit / oracle) | Classes s3/s6/p3/other | Unwritten | Hashes (= golden) | ms per launch, p50 [p10, p90] | Cotraffic overlap |
|---|---|---|---|---|---|---|---|---|---|
| Q64 | none | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | 0.1075 [0.1044, 0.1098] | n/a |
| Q64 | fenced | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | 0.1075 [0.1046, 0.1085] | n/a |
| Q64 | pf_p | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | 0.1074 [0.1048, 0.1089] | n/a |
| C128 | none | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | **2.1881** [2.1866, 2.1891] | **0/20** |
| C128 | fenced | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | **2.1877** [2.1863, 2.1889] | **0/20** |
| R64 | none | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | 0.1055 [0.1043, 0.1071] | n/a |
| R64 | fenced | 20 | 161,040 | 0 / 0 | 0/0/0/0 | 0 | 1 (yes) | 0.1046 [0.1033, 0.1074] | n/a |

- In the quiet groups the JSON field `cotraffic_overlapped` reads 20. That is because `launch()`
  returns true when cotraffic is off; it means "not applicable".
- In C128, cotraffic blocks ran on all 132 SMs (`cotraffic_sms_min` = 132).

Gate:

| Item | Result |
|---|---|
| `none == fenced` bitwise over ≥ 10 quiet launches | **pass**: 20 + 20 launches (Q64, R64), 0 differing tiles, same hash as the golden |
| `fenced` has 1 hash | **pass**: 1 in every group |
| Sensitivity 32/32 | **pass**: in all three groups |
| No watchdog | **pass** |
| Cotraffic overlapped in every launch, on ≥ 128 SMs | **FAIL**: 0/20 launches overlapped, although the blocks ran on 132 SMs |

**Outcome in the pre-registered wording:**
- Gate failed. Per the decision rule, the main jobs (Q64, Q128, C128, R128) were not submitted.
- Nothing is claimed about the window from these 160 gate launches.
- For the record only, not as a result: they were 0 weak of 20 launches per arm in each group. As a
  bound that is ≤ 3/20 per launch (95%).

**Why cotraffic did not overlap (likely; not verified on the GPU):**
- Rotary took 2.19 ms per launch under cotraffic, against 0.2 ms expected for D=128. So rotary ran
  after the 2 ms cotraffic blocks, not beside them.
- Registers were not the limit (168·384 + 32·32 = 65,536). Shared memory is, with 228 KiB = 233,472 B
  per SM:
  - rotary: 230,400 B dynamic (`MAX_SHARED_MEMORY - 2048`, as upstream) + 1,136 B static + 1 KiB
    reserved per CTA = 232,560 B;
  - a cotraffic block: its own 1 KiB reserved;
  - total 233,584 B > 233,472 B, which is 112 B over.
- Possible fixes ((a) was chosen for the cotraffic group; see "Step 0b"):
  - (a) Launch rotary with less dynamic shared memory, for example `MAX_SHARED_MEMORY - 4096`. The
    kernel uses about 193 KiB, and its code does not read the launch size, so the SASS does not
    change. But this departs from upstream's launch configuration.
  - (b) Shrink the grid to free SMs, for example N=2112 → 66 CTAs, and run cotraffic on the other SMs.
    That gives only L2/HBM traffic, not in-SM traffic.
  - (c) Drop the cotraffic condition and run quiet only.

Spend on rotary: $0.167 + $0.170 + $0.029 = **$0.366**, of the $1.25 rotary cap.

## Step 0b: cotraffic with less dynamic shared memory (H100)

**Departure from upstream (cotraffic group only):**
- The cotraffic group launches rotary with `--smem-slack 4096`, that is dynamic shared memory
  `MAX_SHARED_MEMORY - 4096` = 228,352 B. Upstream (`dispatch_fused_rotary`, `harness.impl`) uses
  `- 2048` = 230,400 B.
- Why: the 112 B over-subscription computed in step 0.
- The kernel needs about 193 KiB and its code does not read the launch size.
- The SASS is that of the quiet groups, because it is the same binary.
- That binary (sha256 `dfe4808c3f9f17dae495a86dee365af1301b4873a9401859d4192b0ef6da2c90`) adds only
  host code: the `--smem-slack` option, and `cotraffic_overlapped: null` when cotraffic is off.
- Every device function's SASS (all rotary kernels, `cotraffic`, `stamp`, `compare_tiles`) is
  byte-identical to the step-0 binary `41a88e17…`, checked function by function on `cuobjdump -sass`.

The run:
- Job `41a8fd6a-96b7-433b-85ca-afa7d353c330-u2`, GPU `GPU-425a2592-bb98-24be-4741-c50fd7ab0155`.
- Cost $0.022. Exit 0, no watchdog.
- D=128, H=16, identity oracle, cotraffic 2,000 µs, 20 launches per arm.

| Arm | Launches | Weak bit / oracle | Hashes (= golden) | ms p50 [p10, p90] | Cotraffic overlap |
|---|---|---|---|---|---|
| none | 20 | 0 / 0 | 1 (yes) | **2.1893** [2.1873, 2.1909] | **0/20** (blocks on 132 SMs) |
| fenced | 20 | 0 / 0 | 1 (yes) | **2.1889** [2.1868, 2.1897] | **0/20** |

Gate:
- golden ok; sensitivity 32/32; `none == fenced`; 1 hash; no watchdog;
- **overlap 0/20, and rotary is still serialised behind the 2 ms of cotraffic. FAIL.**

So the 112 B shared-memory sum was not the only obstacle. The next suspect (untested):
- The L1/shared carveout. `cotraffic` uses no shared memory, so the driver may configure its SMs
  with a small shared carveout.
- An SM changes carveout only when idle, so rotary, which needs the maximum carveout, waits until
  the cotraffic blocks have drained.
- Possible fix: `cudaFuncSetAttribute(cotraffic, cudaFuncAttributePreferredSharedMemoryCarveout,
  cudaSharedmemCarveoutMaxShared)`. Not run: the decision rule was quiet groups only.

**The cotraffic condition was not achieved. C128 was dropped from the main jobs.**

## Step 0c: cotraffic with the shared-memory carveout set to MaxShared (H100)

Setup:
- Binary sha256 `c199dd744ceb99c8b7abf5201034b2fce4965e58a51f58cb83916984d6803502`.
  - It adds host code only: when cotraffic is on, it sets
    `cudaFuncAttributePreferredSharedMemoryCarveout = cudaSharedmemCarveoutMaxShared` on `cotraffic`;
    with `--rotary-carveout-max 1`, it also sets this on the rotary arms.
  - All 13 device functions have SASS byte-identical to `dfe4808c…`.
- Job `664dc0e8-0a9b-462f-9c17-af76a33a93bb-u2`, `GPU-8f3acb1d-1d94-299c-2e58-aac85c3990d1`.
- Cost $0.026. Both processes exited 0, with no watchdog.
- D=128, H=16, identity oracle, cotraffic 2,000 µs, `--smem-slack 4096` (228,352 B), 20 launches per arm.

| Run | Carveout: cotraffic / rotary (per arm, same for `none` and `fenced`) | Arm | Weak bit / oracle | Hashes (= golden) | ms p50 | Overlap |
|---|---|---|---|---|---|---|
| gate (`s0c_c128`) | max_shared / max_shared | none | 0 / 0 | 1 (yes) | 2.1877 | **0/20** |
| gate | max_shared / max_shared | fenced | 0 / 0 | 1 (yes) | 2.1876 | **0/20** |
| diagnostic (`s0c_c128_cotonly`, sensitivity 4) | max_shared / default | none | 0 / 0 | 1 (yes) | 2.1883 | 0/20 |
| diagnostic | max_shared / default | fenced | 0 / 0 | 1 (yes) | 2.1886 | 0/20 |

- Cotraffic blocks ran on all 132 SMs.
- Passed: golden; sensitivity 32/32 (4/4 in the diagnostic); `none == fenced`.
- **FAIL: overlap 0/20, and rotary is still serialised (2.19 ms against 2 ms of cotraffic).**
- As decided, the cotraffic attempt stopped here: no cotraffic main job, no further spend.

**The cotraffic condition was not achieved.** Two hypotheses were tested and did not fix it:
1. Shared memory over-subscribed by 112 B (step 0b, slack 4096).
2. The L1/shared carveout (step 0c, MaxShared on both kernels).

A third hypothesis, untested and not pursued:
- The register file is split across the 4 SM sub-partitions, 16,384 registers each.
- Rotary's 12 warps × 5,376 registers fill 16,128 of each partition, leaving 256 per partition.
- A cotraffic warp at 16 registers needs 512, so it fits in no partition.
- A cotraffic kernel at ≤ 8 registers per thread (256 per warp) might co-reside.

## Main jobs (quiet groups only; H100; upstream launch configuration)

The two jobs were submitted together:

| Job | GPU UUID | Cost | Delay + execution |
|---|---|---|---|
| `92f6b30e-9e3f-46ff-8564-f30f77dbdf9c-u2` | GPU-425a2592-bb98-24be-4741-c50fd7ab0155 | $0.108 | 9.0 + 51.9 s |
| `2adc8f62-3a95-4e3b-8cfd-34761b5354aa-u1` | GPU-8f3acb1d-1d94-299c-2e58-aac85c3990d1 | $0.112 | 10.2 + 53.5 s |

- Both ran binary `dfe4808c…` (sha256 recorded by the job) with dynamic shared memory 230,400 B (upstream).
- All 3 processes in each job exited 0, with no watchdog.
- Raw output: `results/raw/runpod/<job>/{q64,q128,r128}.json`.

Gate items, per group and job, all **pass**:
- golden 0 off the oracle and 0 unwritten;
- sensitivity 32/32 detected and 32/32 classified stale-at-+3;
- tiles distinct at +3 and +6 (0 identical pairs);
- `fenced`: 1 distinct hash, equal to the golden;
- every warm-up clean.
- R128 golden: the as-built sin/cos model fails 0 and the intended model fails 16,385,854 of
  17,301,504 sampled elements (side finding).

Per arm. Armed hand-offs = launches × slot reloads per launch: 33,396 for Q64 (D=64, H=64), 16,500 for
Q128 and R128 (D=128, H=32).

| Group | Arm | Job 1 launches | Job 2 launches | Armed hand-offs (total) | Weak launches, bit / oracle | Weak elements s3 / s6 / p3 / other | Invalid (unwritten / other) | Hashes per job (= golden) | ms p50 job 1 / job 2 |
|---|---|---|---|---|---|---|---|---|---|
| Q64 | none | 93 | 88 | 6,044,676 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3993 / 0.3986 |
| Q64 | fenced | 93 | 88 | 6,044,676 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3988 / 0.3994 |
| Q64 | pf_p | 93 | 88 | 6,044,676 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3985 / 0.3988 |
| Q128 | none | 189 | 154 | 5,659,500 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3922 / 0.3934 |
| Q128 | fenced | 189 | 154 | 5,659,500 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3924 / 0.3934 |
| Q128 | pf_p | 189 | 154 | 5,659,500 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3922 / 0.3933 |
| R128 (rope) | none | 125 | 116 | 3,976,500 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3920 / 0.3929 |
| R128 (rope) | fenced | 125 | 116 | 3,976,500 | 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 | 1 / 1 (yes) | 0.3919 / 0.3930 |

- Every launch count is after the discarded warm-up, with arms interleaved.
- Cotraffic overlap: n/a (off) in every group. The JSON field is `null`.
- p10-p90 of ms per launch is within ±0.01 ms of the p50 in every row.
- Launch counts are lower than the 10³ estimate, because of host time per launch (counter copy and
  scan over 135k-270k tiles). Every arm still met its pre-registered minimum: ≥ 30 (Q64), ≥ 61 (Q128),
  ≥ 20 (R128) per job, and ≥ 1e6 armed hand-offs per arm.

**Outcome (pre-registered wording):**
- **Null, in the quiet condition, on 2 H100 UUIDs.** The harness is valid: no control mismatch,
  sentinel, `other`, failed sensitivity control or timeout.
- `none`:
  - Q64: **0 of 181 launches, ≤ 3/181 = 0.0166 per launch (95%)**; ≤ 3/6,044,676 = 5.0e-7 per armed
    hand-off.
  - Q128: **0 of 343, ≤ 0.0088 per launch**; ≤ 5.3e-7 per hand-off.
  - R128: **0 of 241, ≤ 0.0125 per launch**; ≤ 7.6e-7 per hand-off.
  - Both identity groups pooled: 0 of 524 launches, ≤ 0.0058 per launch.
- `pf_p` and `fenced` are equally clean, which is expected.
- The per-hand-off bounds assume independence within a launch, which does not hold. The per-launch
  bounds are primary.
- Not a positive. The criteria "weak in ≥ 3 launches in ≥ 2 jobs" and "matched control clean" were
  pre-registered, and the first is not met.

What this null does and does not show (as pre-registered):
- **Does:** on H100 (driver 595.112.07, ptxas 13.5 schedule, upstream launch, 132 CTAs, D=64 and
  128), the window between the unwaited LDSM (4/4 and 6/8 pending at the arrive) and the TMA reload
  of the same slot was never observed in quiet conditions. That matches the litmus `war/none`, which
  was clean in every quiet launch.
- **Does not:**
  - show the kernel correct: the read is unordered with the async write under the PTX model, and
    the SASS window exists;
  - test stress conditions, where the litmus shape was weak in every launch: cotraffic was not
    achieved (steps 0, 0b, 0c) and `amp` is invalid;
  - cover B200 or other ptxas schedules.

## Side finding (not a fence issue): upstream rotary uses the wrong sin/cos rows

Not reported upstream.

The bug:
- `consumer::setup` (`kernels/rotary/rotary.cu:73-75`) builds the sin/cos coordinate as
  `kittens::coord idx = { blockIdx.x*NUM_CONSUMER_WARPS + warpid(), 0 };` and calls
  `warp::load(args.state.sin, args.globals.sin, idx)`.
- That is a `coord<ducks::default_type>`. The register-tile load deduces `COORD` from the argument
  (the `coord<rt<…>>` default applies only when nothing is deduced), and the concept accepts default
  types (`include/types/global/util.cuh:176`).
- `unit_coord` then returns the coordinate unchanged (the `else` branch), so the row stays in
  **element** units.
- Result: warp w of CTA bx reads sin/cos rows `rb .. rb+15` with rb = bx·8 + w, instead of rows
  `16·rb .. 16·rb+15`. Every 16-row block except the first is rotated with the wrong positions.

Evidence:
- **Coordinate semantics:** the code path above (`include/ops/group/memory/tile/global_to_register.cuh:14-19`,
  `:100-101`; `include/types/global/util.cuh:120-155`, `:176`).
- **Local test** (`stress/tk_rotary/coord_units_test.cu`, built for sm_89 with `-DKITTENS_SM80`; the
  register-load header is architecture-independent): `warp::load(rt_fl<16,32>, gl, kittens::coord{5,0})`
  on a table whose row r holds r returned rows `5 6 7 … 20`.
- **H100** (job `4b79b8cf…`, GPU-1fa99820, and again in step 0 `a04e0be1…`): the `fenced` output with
  real RoPE tables, checked on 4,325,376 sampled elements:
  - the as-built model (sin/cos row = row/16 + row%16) fails **0**;
  - the intended model (row) fails **4,103,262**, which is 94.9%.
  - The remaining 5% match by coincidence: low-frequency columns, where the two rows give nearly
    the same sin and cos.

One-line fix, at `rotary.cu:73`:
- use a tile-unit coordinate, `kittens::coord<rt_fl<16, headdim/2>> idx = { blockIdx.x*NUM_CONSUMER_WARPS + warpid(), 0 };`;
- or keep the default coord and multiply the row by 16, `{ (blockIdx.x*NUM_CONSUMER_WARPS + warpid())*16, 0 }`.

## `amp`: kept, invalid, not run

- `lcsf_amp.cuh` and the `amp` / `amp_fenced` instantiations stay in the binary.
- They are excluded from every arm list: their consumer windows are not SASS-identical to `none`
  (see the SASS section).
- They ran only in phase-1 smoke job `4b79b8cf…`, which hung (see "Smoke jobs").

## Spend (rotary)

| Item | Cost |
|---|---|
| Phase 1 | $0.167 + $0.170 |
| Step 0 | $0.029 |
| Step 0b | $0.022 |
| Step 0c | $0.026 |
| Main jobs | $0.108 + $0.112 |
| **Total** | **$0.634**, against the $1.25 cap |
