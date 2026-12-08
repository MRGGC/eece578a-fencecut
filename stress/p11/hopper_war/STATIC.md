# Bug candidate C3 (hopper_war): static results before J1

Date: 2026-12-06. Toolchain: CUDA 13.5 (nvcc V13.5.37), sm_90a.
- `build/` means `build/stress/p11/hopper_war/`.
- Every gate below is recomputed by a script and stored in a JSON record. `pack.py` refuses to build the bundle unless both records pass on the exact binaries it ships:
  - `sass3529.py` writes `build/i3529/sass_check.json`;
  - `sass_twin.py` writes `build/twin/sass_check.json`.

## 1. TileLang #3529 build gate: PASS

**Source.**
- The issue's `exp_sum` (N, C, BK = 16384, 32, 64) is copied verbatim into `issue3529_kernel.py`.
- `gen3529.py` lowers it with TileLang 0.1.15 (the version the issue reproduces on) for sm_90a, in two modes: fast math and precise.
- `build3529.py` compiles it with TileLang's own nvcc flags in two steps, CUDA → PTX → cubin. For the `fenced` arm it adds one `fence.proxy.async.shared::cta` to the PTX, before the consumer's only plain `mbarrier.arrive`. That arrive is `mbarrier[(kk%3)+3].arrive()`, at `.cu` line 75.
- Launch: grid (1, 64), block 256, 37,888 B dynamic shared memory, 240 registers.

**The consumer release.** It is `SYNCS.ARRIVE.TRANS64.A1T0`, the only one in the kernel. The table lists the shared loads issued since the consumer's `BAR.SYNC` and which are still pending at the arrive. "Pending" uses the in-order rule in `sasswin.py`: a load without a scoreboard counts as covered once a later load's scoreboard has been waited on.

| cubin | arrive | loads pending / total | pending stage loads (X_s, R_s) | stage loads first used after the arrive | MUFU.EX2 before / after the arrive | fence |
|---|---|---|---|---|---|---|
| `none` (fast, as generated) | @0x0c70 | 11 / 48 | 11 (X_s 9, R_s 2) | 11 | 7 / 9 | none |
| `fenced` | @0x0d90 | (1 / 48, closed) | covered by the fence | – | 8 / 8 | MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S after the last load |
| `direct.fast` (TileLang's one-step nvcc) | @0x0c70 | 11 / 48 | 11 | 11 | 7 / 9 | none |
| `precise` | @0x2230 | 1 / 48 (M_s only) | **0** | 0 | 15 / 1 | none |

In `none`, the last pending load is 1 instruction (16 B, 1 stall cycle) before the arrive.

**Gates:**
- **G1 PASS.** Stage loads are pending at the release, and their FFMA/MUFU.EX2 uses come after it. This is the issue's mechanism, present in our own build.
- **G2 PASS.** In `fenced`, the fence is after the last load.
- **G3 PASS.** `fenced` has exactly `none`'s instructions plus MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S. The comparison is of instruction multisets, 686 against 688 instructions.
  - The order is not identical: the fence is a scheduling barrier, so ptxas moves the arrive below some FMUL/MUFU.EX2 (13 moved blocks).
  - This is reported, not gated.
- **G4 PASS.** The two-step build gives SASS identical to TileLang's direct build.
- **Matches the issue.** `precise` has no pending stage load, so it is expected clean.

## 2. The `war_ldsm` twin against rotary

Rotary's numbers come from the static checks' `build/stress/p11/static/rotary_window.json` (`results/candidates-static.md`), measured on the shipped SASS of the bug hunt's rotary stress test (`results/stress-tk-rotary.md`).

**Consumer release.** The arrive is the lane-0 `SYNCS.ARRIVE.TRANS64.A1T0`. The pending counts and distances below are the same for the `tight` and `rotary` timings.

| | LDSM pending at the arrive | last pending LDSM → arrive (instr / stall cycles) | fenced arm: fence → arrive |
|---|---|---|---|
| rotary_template<64> | 4 / 4 | 6 / 16 | – |
| twin NLD=4, `none` | **4 / 4**, all used after the arrive | **1 / 1** | closed; 7 instr / 12 cycles from the last LDSM |
| rotary_template<128> | 6 / 8 | 8 / 9 | – |
| twin NLD=8, `none` | **8 / 8**, all used after the arrive | **1 / 1** | closed; 4 / 10 |

Every twin window is at least as wide as rotary's. More LDSM are pending, and the gap from the last one to the release is shorter.

**Gates (all PASS, for both timings and both NLD):**
- **T1:** all NLD LDSM are pending, all are used after the arrive, and there is no fence.
- **T2:** the distance is ≤ rotary's, in both instructions and stall cycles.
- **T3:** the `fenced` arm is closed.
- **T4:** `fenced` = `none` + the fence pair, as opcode multisets.
  - The texts differ in a few index-math registers that ptxas allocates differently around the fence. This is reported.
  - The exact-text check (`sasswin.fence_only_multiset`) is false for the twin. It is true for #3529.
- **T5:** the producer path is the same in both arms.

**How the windows were kept faithful:**
- Without the `sh.zero` volatile read after the arrive, ptxas hoisted the first compare above the release and waited on one LDSM there. NLD=4 was then 3/4 pending, not 4/4.
- The read makes every compare depend on a value loaded after the arrive.

**Producer path.** This is the test_wait PHASECHK on `empty` to the first UTMALDG:

| | instructions | stall cycles (static lower bound) |
|---|---|---|
| rotary<64> / <128> | 95 / 96 | 337 / 311 |
| twin `rotary` timing, NLD 4 / 8 | 90 / 90 | 375 / 373 |
| twin `tight` timing (TRYWAIT → UTMALDG) | 69 | 237 |

- The as-rotary twin's producer is already at least as slow as rotary's by stall cycles, so `prod_delay` = 0. The clock64 pad stays in the kernel but is not used.
- Fixed 2026-12-07 after J1's first H100 smoke (CUresult 719, unspecified launch failure, on the first rotary-timing launch). The first version let producer warp pw walk only iterations i ≡ pw (mod 4). A parity `test_wait` cannot tell phase k−2 from phase k, so a warp could pass a wait two phases early. It then refilled an unreleased slot and put its expect_tx and arrivals into the wrong phase of `full`. Now every producer warp polls every iteration and warp i % 4 issues, as lcsf.cuh:164-177 does. Only the producer changed: the consumer windows above are unchanged.
- The structure is the same as rotary's:
  - a poll loop of `test_wait(outputs)`, `test_wait(empty)` and `nanosleep(10)`;
  - `expect_tx`, then 8 tensor loads, then `arrive(full, 3)`;
  - `full` counts 4 and `empty` counts 8.

**Registers and shared memory.**
- Twin kernels: 56 registers, 1 KiB static shared memory.
- Dynamic shared memory:
  - `tight`: 2 stages × 1 warp × tile (+ 3.5 KiB of stress, + 1 KiB alignment), 4 CTAs per SM.
  - `rotary`: 3 × 8 tiles (53,760 B at NLD=4 and 102,912 B at NLD=8, under W), 1 CTA per SM.

## 3. Co-residency (condition X): arithmetic, and the verdict "might fit", so the pilot is in J1

**Registers.**
- Rotary uses 168 registers × 384 threads = 64,512 of the SM's 65,536.
- Per SM sub-partition (16,384 registers each), 3 warps × 32 × 168 = 16,128 are used, leaving **256 = one warp at ≤ 8 registers per thread**.
- This holds whether warps go to sub-partitions by warp id mod 4 or not. That placement is assumed, not measured, and the pilot tests it.
- ptxas floors `-maxrregcount` at 24 on sm_90a. Natural usage can still be lower, so the traffic kernel is written to need ≤ 8:
  - `traffic_s` (`traffic.cuh`) uses **8 registers** (ptxas `-v`, and `cuobjdump -res-usage` in both the pilot binary and `traffic.cubin`; gate X1).
  - Each lane does a `ld/st.volatile.shared.u32` at a 32-B lane stride (8-way bank conflicts), a `%globaltimer_lo` loop for `dur_ns`, and a per-CTA start flag in mapped host memory.
  - Any end stamp costs registers. Probes gave 12–18 registers for stamped global or shared variants (`build/coresid/probe4.cu`), and the rotary stress test's 16-register cotraffic never overlapped.
  - The pilot therefore proves overlap without device end stamps (below).

**Shared memory.**
- An SM has 233,472 B, and the driver reserves 1 KiB per CTA.
- Rotary uses `MAX_SHARED_MEMORY` (227 KiB) − slack, plus 1,136 B static, plus 1 KiB reserved.
- Upstream's slack of 2,048 leaves 912 B. That is less than even a no-shared-memory CTA's 1 KiB reservation (112 B short), and 1,136 B short for `traffic_s`, which needs 1 KiB static + 1 KiB reserved.
- The rotary stress test's slack of 4,096 leaves 2,960 B, so `traffic_s` fits with 912 B to spare.
- Rotary's SASS does not depend on the slack: the pilot's rotary<64>/<128> SASS is identical to the rotary stress test's shipped binary (sassclean stream + control; gate X2).

**Verdict: might fit.**
- Registers fit exactly at one 8-register warp per sub-partition, and shared memory fits at slack 4,096.
- The rotary stress test's three serialised attempts (steps 0, 0b, 0c) used a 16-register kernel, which cannot fit.

**The pilot (`pilot_rotary.cu`, component `pilot`).**
- Order of a launch:
  1. Launch the traffic kernel first: one CTA per SM, 4 warps (or 1), 2 ms.
  2. Wait until every traffic CTA has set its start flag.
  3. Launch rotary on a second stream.
- A launch counts as overlapped when all of these hold:
  1. every traffic CTA started before rotary was launched;
  2. the traffic stream is still busy when rotary's stream has finished;
  3. rotary's event time is < 1 ms, half the traffic's duration. A serialised rotary waits for the traffic to end, as the rotary stress test saw: 2.19 ms against 2 ms of traffic.
- Rotary's 132 CTAs are one per SM and all resident at once. Overlapped therefore means every rotary CTA ran beside a traffic CTA.
- Configurations:
  - `quiet64`, the reference time;
  - `s64_w4_k4096`, the X feasibility verdict;
  - `s64_w1_k4096`, which separates the placement assumption from the register total;
  - `s128_w4_k4096`;
  - `s64_w4_k2048`, upstream slack: a negative control that should not overlap.
- **The twin under X** (`twin_rotary_X`) runs only if `s64_w4_k4096` overlapped in every launch. It applies the same traffic kernel to the as-rotary twin and checks the same three conditions, plus distinct SM ids per twin CTA.

## 4. Litmus anchor

- `war.cubin` and `util.cubin` (sm_90a) are rebuilt read-only from tma-litmus in the pinned container `nvidia/cuda:13.5.0-devel-ubuntu24.04`.
- Both are byte-identical to tma-litmus's frozen build (sha256 `1b234006…`, `6cf6c9cf…`), and `war`'s entry in tma-litmus `build/sass_check.json` passes (gate A1).
- The runner is tma-litmus's own, copied unchanged.
- Configuration:
  - gate_B's war parameters (context W: 1 writer warp, 128 vecs, 2 stages, period 6, 7 stress warps of mode 1 at a 128 B stride, 4 CTAs per SM, jitter 8, 1024 iterations);
  - arms `none` and `pf_r`;
  - phase `calibration`, seed 521.
