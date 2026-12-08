# P11 pre-registration: GPU jobs J1–J4 (C3 twin and controls on H100; C4 on B200)

*Written 2026-12-06 before any P11 GPU job. Draft 1 was reviewed by Fable 5.2 (high effort); this draft 2 applies its 7 must-fix and 6 should-fix items (list in the progress log). Frozen when its sha256 and the scorer's are logged in `personal/p11-plan.md` (progress log, "prereg frozen"). After the freeze, any change goes in the Deviations section at the end, with the date and the reason, and the new sha256 is logged.*

The plan is `personal/p11-plan.md` (Parts 2–3, decisions D1–D7, U5). The static evidence is in `results/p11-static.md`, `stress/p11/flashinfer/STATIC.md` and `stress/p11/hopper_war/STATIC.md`.

**What these jobs can and cannot change (U5).** The reports are code-level arguments and are drafted without these jobs. A GPU result adds a section to a report; it does not decide whether a report exists. C1/C1b (CUTLASS ex77) have no job here.

## 1. Questions

| job | question | candidate |
|---|---|---|
| J1 (H100) | Q1. Does our H100 setup see the WAR class at all? (#3529's real kernel; the CPSC 521 litmus `war/none` under W) | C3 (existence and anchor) |
| | Q2. Does a twin with rotary's SASS shape (`LDSM.x4` pending at a lane-0 `mbarrier.arrive`, then a TMA reload of the slot) go stale, with tight timing and with rotary's timing, quiet and under W? | C3 (rung 3) |
| | Q3. Can a traffic CTA share an SM with a TK rotary CTA (condition X)? If so, does the as-rotary twin go stale under X? | C3 (G1) |
| J2 (B200) | Q4. Does #6138's pre-fix pinned kernel disagree run-to-run in our harness (positive control)? Pilot of every arm | C4 |
| J3 (B200) | Q5. Does FlashInfer main's general family (no proxy fence) disagree run-to-run, including at the tp 2 serving geometry, and does the 4-site patch remove it? | C4 (rung 4) |
| J4 (B200) | Q5 on a second GPU UUID, needed only for a positive | C4 |

## 2. What is shipped (hashes)

| bundle | `bundle.sha256` listing | `manifest.json` | `run.py` |
|---|---|---|---|
| `build/stress/p11/hopper_war/bundle/` (50 files) | `70a4633c8a9e320baf1e04ba625b6df27505f85600a31c3dabd55329970e9e22` | `066e7c649ac9263bdc86008fe18e4e60f2ac6e84bbc49fc14263b8dad2496e3e` | `9c66438229d85a07888ebdfcb7991ab9b9d356079ce36eda449bb1b183eb3957` |
| `build/stress/p11/flashinfer/bundle/` (6 files; re-packed 2026-12-06 with the tp 2 shapes) | `41d15c62cf9e7781d25711c4166879a6290845e2d87bc361d54f746ba96c5748` | `548e14966709a765d1a709316c20f7363c0ecd67d9015d6979353927a255d24d` | `56c2480081d9fdbe1c6e2b4facb14a0bd21e570748f97b1e0b02da37a1162ab9` |

- Patch `results/p11-patches/flashinfer_general.diff`: `e9650c365274adc245dd82f2259a85067bd74b1cdd4b6a84b71d3eb6584c2bc1`.
- Both `run.py` refuse to run on any hash mismatch (exit 2; tested on the laptop).
- Both packers refused to build unless their SASS gates passed on the shipped binaries (`sass_check.json` in each bundle). The FlashInfer re-pack changed only `manifest.json` (two shapes added); the binaries and `run.py` are byte-identical.
- The scorer is `eval/p11_score.py`; its sha256 is logged at the freeze. Results are scored only by it.

## 3. Arms, shapes, oracles

### J1 (H100), `stress/p11/hopper_war/README.md`

| component | arms | condition | oracle and controls |
|---|---|---|---|
| `i3529` | `none` (TileLang 0.1.15 codegen, fast math), `fenced` (+ fence before the arrive), `precise` | quiet | NaN prefill; stdlib exp-sum reference (abs 1e-3 + rel 1e-3); golden (a fenced launch, 0 wrong); injected one-element change caught exactly |
| `twin_{tight,rotary}_{quiet,W}` | `none`, `fenced` (all lanes fence, `__syncwarp`, lane-0 arrive) | quiet; W (7 stress warps, CPSC 521 mode 1) | each consumer register checked against the expected tile pattern; bad registers classed `stale` (the reload's pattern) or `other`; injected stale chunk caught k/k with exactly the predicted registers; golden (fenced, 0 bad); a timeout in every spin loop; NLD 4 and 8 |
| `litmus_W` | CPSC 521 `war` `none`, `pf_r` (frozen cubins, byte-identical to the frozen build) | W | the litmus runner's own oracle |
| `pilot` | `quiet64` (rotary alone: the reference kernel time), `s64_w4_k4096`, `s64_w1_k4096`, `s128_w4_k4096`, and the negative control `s64_w4_k2048` (upstream's slack, which cannot co-reside: `hopper_war/STATIC.md:100`) | X | launch-order flags, stream overlap, event time. Device end stamps were not used (they pushed the traffic kernel above 8 registers). Traffic SM ids are not recorded |
| `twin_rotary_X` | `none`, `fenced` | X | as the twin; runs only if `run.py`'s `x_feasible_d64` is true |

SASS gates passed before packing (`stress/p11/hopper_war/STATIC.md`):
- #3529 `none`: 11 of 48 `LDS` still pending at the consumer's `SYNCS.ARRIVE`; `fenced` closes the window.
- Twin `none`: 4/4 and 8/8 `LDSM` pending; the last pending `LDSM` is 1 instruction before the arrive (rotary: 6 and 8). `fenced` differs only by the fence pair.
- As-rotary producer path: 86–87 instructions, 352–356 stall cycles (rotary: 95–96, 311–337); `prod_delay` = 0.

**Condition X means rotary at slack 4096**, which our pilot build uses so that a traffic CTA fits beside it. Upstream rotary launches with slack 2048, where no traffic CTA can co-reside. An X result is about the rotary kernel at a launch configuration upstream does not use; the report must say so.

### J2–J4 (B200), `stress/p11/flashinfer/README.md`

| arm | binary | shapes | family (asserted on every launch) |
|---|---|---|---|
| `pos` | #6138's parent `f77a20b` | b33, b64, b128 | pinned<1,4> |
| `pos_fixed` | main `5013c18` (= `84eb132` for this file) | b33, b64, b128 | pinned<1,4> |
| `none` | main | b32, b16, g64, g128, t64, t128 | general |
| `patched` | main + `flashinfer_general.diff` | the same | general |

| shape | batch | q / KV heads | max_blocks | general split (cluster) | class |
|---|---|---|---|---|---|
| b32, b16 | 32, 16 | 64 / 4 | 128 | 2, 4 (clustered) | clustered (upstream's measured rows) |
| g64, g128 | 64, 128 | 64 / 4 | **64** | 1 (unclustered) | clean |
| **t128** | 128 | **32 / 2** | 128 | 1 (unclustered) | clean: **the tp 2 serving geometry** (upstream's test file calls the general family "the tp 2 (32/2) and tp 4 (16/1) SERVING path") |
| **t64** | 64 | **32 / 2** | 128 | 2 (cluster 2) | clustered, tp 2 |

- Common: seq 8192, head_dim 128, page 128, topk 16, causal, seqlen_q 1. Routing was checked by the laptop dry run through the real binding: t128 → general, cluster 1, grid [2, 128]; t64 → general, cluster 2, grid [4, 64].
- Clustered shapes carry a second, documented non-determinism source (`msa_decode_nvfp4_specialized.cu:232-246`), so a positive there is "cause not attributed". Clean shapes are the comparison.
- **Disagreement:** a call whose whole-output hash is not the modal hash among that job's calls of the same (phase, arm, shape) (pooled over the job's processes for that cell). The output is prefilled with the sentinel `0xFFFF` before every call; a device hash per 4 KiB block (one CTA's output) locates the differing blocks. Injected control calls are kept out of the histogram.
- **Controls:** injected one-bit flips, each caught in exactly its block; golden check of the reference against an fp32 host reference (cosine ≥ 0.99, rel_fro ≤ 0.06, sampled blocks); 3 reference calls of which two agree; across arms, modal(`none`) == modal(`patched`) and modal(`pos`) == modal(`pos_fixed`) bitwise, with equal inputs.
- **Blind spot (stated in any report that uses a null).** The oracle compares repeated identical calls. A stale read that returns the bytes the previous identical call left in the same slot gives the same output and is invisible. This is our inference from the design, not tested.

### Safety (D4) and its one deviation

- Each component is a subprocess with a wall cap; results are written incrementally; a smoke phase (≤ 20 s) comes first; every spin loop in **our** code has a timeout.
- **Deviation from D4:** the upstream FlashInfer kernel's mbarrier spin loops have no timeout, and the kernel is not modified. A hang there is cut only by the per-process wall cap; the component is recorded as `timeout` and its flushed calls are kept.

## 4. Jobs, commands, costs

**D1:** no job is submitted if P11 spend so far + the job's hard ceiling > $6. The client checks only the $30 ledger cap, so **I check D1 by hand before each submission** and log the arithmetic. P11 spend so far: $0 (ledger $13.6774 of $30).

**Hard ceiling** per job = (timeout + 120 s execution allowance + 60 s cold start + 5 s idle) × rate (`runpod/client.py:104,139`).

| job | command (from `fencecut/`) | expected | hard ceiling | runs if |
|---|---|---|---|---|
| J1 | `python3 runpod/client.py run --gpu h100 --bundle build/stress/p11/hopper_war/bundle --timeout 240 --note "P11 J1 hopper_war" -- python3 run.py --out out` | ≈ $0.27 | $0.70 | the freeze |
| J2 | `python3 runpod/client.py run --gpu b200 --bundle build/stress/p11/flashinfer/bundle --timeout 155 --note "P11 J2 flashinfer pilot" -- python3 run.py --out out --profile pilot --seed 2` | ≈ $0.37 | $1.15 | the freeze |
| J3 | `… --timeout 400 --note "P11 J3 flashinfer main" -- python3 run.py --out out --profile main --seed 3` | ≈ $0.9 | $1.98 | the scorer's gate J3, run on J2's result: J2 valid and the positive control reproduced in J2 (§5.3) |
| J4 | as J3 with `--seed 4`, note "P11 J4" | ≈ $0.9 | $1.98 | the scorer's gate J4, run on J2 then J3 (in that order; the gate reads the last file): J3 valid, and some general shape has `none` ≥ 1 disagreement pooled (main or smoke) while `patched` has 0 there. It must land on a UUID other than J3's; if not, one more try only if D1 permits |
| J5–J6 | rotary on 2 H100 UUIDs (`stress/tk_rotary/`, `patched` = `rotary_fenced`) | ≈ $0.2–0.4 each | to be quoted | **G1 met in J1** (§5.2). Not built; a deviation entry and a quote come first |

- One job at a time; each collected within 30 minutes; the UUID recorded in the progress log.
- Hard ceilings of J1–J4 sum to $5.81, under $6. If J4 runs, J5–J6 cannot also run under D1 without a decision by the user.
- **J4 changed from the plan (U5):** a null needs no second UUID (D3), so J4 runs only when a positive is possible. A null on one UUID is reported as such.
- **Sizing:** the main profile's targets (general 3×10^5, pinned 5×10^4 calls per shape per arm) are scaled down by `run.py` to fit its 300 s budget, using the smoke phase's measured µs per call. With 6 general shapes, N per shape may end below 3×10^5; the scorer uses whatever N was run.
- The manifest's `recommended_timeout_s.main` says 380; this table's 400 governs.
- **Smoke fragility (noted, not changed):** a smoke process has a wall floor of 3 s from process start; an unusually slow CUDA start fails the smoke phase, and the job then stops at about $0.2.

## 5. Rules (implemented in `eval/p11_score.py`; the docstring there and this section must agree)

### 5.1 Job validity

**FlashInfer jobs** count only if all of these hold, else the job is reported and excluded:
- not a dry run; exactly one GPU UUID; status is not `refused`, `smoke_failed` or `running` (a job cut before its last write); the smoke phase passed;
- every smoke gate is a record of trues (a gate recorded as a process status, e.g. `timeout`, is a failure);
- every component ended `ok` or `timeout`. A `timeout` component is tolerated: its flushed calls count and it is listed. Any other status (`error`, bad JSON) invalidates the job;
- in every cell with ≥ 1 injected control: every injected control caught, and (injected − exact) ≤ the cell's disagreements (a real disagreement can land in a control call and make it inexact). A cell with no injected control (e.g. its process hung first) is excluded and listed, not counted;
- no golden failure; every cross-arm check has `modal_equal` and `inputs_equal` (`ref_out_fnv_equal` is reported only: three reference calls can all differ in `pos`).

**The H100 job** counts only if: not a dry run; one GPU UUID; the bundle check passed; the smoke phase passed. A component counts only if its status is `ok`; others are reported.

### 5.2 J1 (one H100 UUID: rung 3 and controls only, never rung 4)

- **#3529 reproduced:** controls pass, `none` ≥ 1 bad launch, `fenced` ran with 0 bad. Reported as k/n per arm, `precise` alongside. Not reproduced → the line "our H100 setup sees the class" is dropped from the C3 report; the twin results are still reported.
- **Litmus anchor reproduced:** `none` ≥ 1 weak launch; `pf_r` ran (≥ 1 valid launch) with 0 weak.
- **Twin cell** (per timing × condition × NLD), unit = the launch (H§8.6):
  - **stale (rule met):** controls pass; `none` ≥ 3 bad launches, all bad registers classed `stale` (`other` = 0), no timeouts or invalid launches in either arm; `fenced` 0 bad at ≥ 0.9 × `none`'s launches; one-sided Fisher p < 0.01 on bad launches. At equal launches that needs about 7 vs 0 (3 vs 0 gives p = 0.125). Under X, also every launch of both arms overlapped the traffic kernel.
  - **null:** `none` 0 bad; the 95 % bound per launch. The bound per hand-off (launches × hand-offs per launch) is printed as secondary only, because hand-offs within a launch are not independent. Under W it is "anchored" only if the litmus anchor reproduced in the same job.
  - **anomaly / controls failed / mixed:** reported, no claim.
- **X proven for NLD 4 (or 8):** pilot config `s64_w4_k4096` (or `s128_w4_k4096`) overlapped in all of its n > 0 launches, **and** the negative control `s64_w4_k2048` ran with 0 overlapped.
- **G1 (gate for J5–J6):** a `twin_rotary` cell is "stale (rule met)" **under quiet**, or **under X with X proven for that NLD**. A stale result under W alone does not meet G1: W changes rotary's SASS (in-CTA stress warps), so it cannot be applied to the real kernel.
- **Report wording from J1:** a W-only stale result is reported as "this instruction shape goes stale under in-CTA stress on H100 (one GPU)", never as a rotary failure.

### 5.3 J2–J4 (B200; per GPU UUID, pooling the main phase of every valid job on that UUID; smoke reported apart but used by the null rule)

- **Positive control reproduced (per job):** at b64 or b128, main phase, `pos` vs `pos_fixed` one-sided Fisher p < 0.01 (at equal N about 7 vs 0). Upstream's pre-fix rates (3/3,000 at b64, 19/3,000 at b128, 0/3,000 at b33) are printed beside ours with our 95 % Clopper–Pearson interval. b33 is a dose point, reported only. `pos_fixed` ≥ 1 disagreement is flagged "pos_fixed not clean" (report only; it weakens the calibration line in the report).
- **Per general shape:**
  - **positive (rule met):** `none` ≥ 3 main-phase disagreements on **each** of ≥ 2 UUIDs; `patched` 0 (main and smoke) at ≥ 0.9 × `none`'s pooled calls; one-sided Fisher p < 0.01 on the pooled table (about 7 vs 0 at equal N). Clean shape → "positive"; clustered shape → "non-deterministic, cause not attributed".
  - **null:** `none` 0 in the main phase **and** the smoke phase → the 95 % bound per call, `1 − 0.05^(1/N)`. **Calibrated** only if the positive control reproduced in **every** valid job pooled for that shape; otherwise **uncalibrated**, and the report says so. The number of UUIDs is stated (a one-UUID null says so).
  - **mixed:** anything else; reported, no claim. **Patched not clean:** `patched` ≥ 1 disagreement (main or smoke) is flagged.
- **"Confirmed"** (D3) needs, after a positive, a **delay-only arm** (the 4 sites get a delay of similar latency and no fence) on a further job. That arm is not built; it would be a deviation entry with its own quote. Without it, the report says "disagreements in `none`, none in `patched`" and gives the counts.
- **Inconclusive:** the positive control does not reproduce in J2 → no J3/J4; the report says the harness could not calibrate.

## 6. Predictions (written before the runs)

| item | prediction | reason |
|---|---|---|
| #3529 on H100 | reproduced, most launches bad | fails every launch on H200 upstream; 11 of 48 `LDS` pending at the arrive |
| litmus anchor (W) | reproduced, weak in most or every launch | CPSC 521 P4: every `none` control, WAR-A included, weak in every launch on both GPUs (`tma-litmus/results/2026-11-27-p4-confirm.md:40`) |
| twin tight, W | stale; no rate predicted | same mechanism as the litmus row, but `LDSM.x4` and a tensor TMA reload instead of `LDS.128` and a bulk load |
| twin tight / rotary, quiet | null | every quiet row in CPSC 521 and P3 was null |
| twin rotary, W | null or rare | the producer path is ~350 stall cycles longer than tight |
| pilot | negative control 0 overlapped; 50/50 that `s64_w4_k4096` overlaps on every launch | registers fit (8 per thread), shared memory fits only at slack 4096; warp placement is assumed |
| G1 | **not met** (no J5–J6) | as planned |
| `pos` b64 / b128 in J2 (≈ 2×10^4 calls each, fewer if scaled) | reproduces; about 0.1 % and 0.6 % of calls | same kernel and shapes as #6138 |
| general shapes (incl. t128, t64) | **null** in J2+J3 | a guess, not a mechanism-based rate: upstream measured 0/3,000 at b32/b16 |
| `patched`, `pos_fixed`, #3529 `precise` and `fenced` | null | the window is closed in SASS |

## 7. What would change the reports

- C3: a G1 result adds a rotary job (J5–J6); otherwise the C3 report carries J1's twin and #3529 lines only.
- C4: a positive turns the FlashInfer draft into the PR form (text A); a calibrated null keeps the informational-note form (text B) with the new numbers, including the tp 2 serving shapes; inconclusive keeps text B without hardware numbers.

## Deviations

**Dev-1 (2026-12-07, before any J1 main-phase data): the H100 twin's as-rotary producer was fixed and the bundle re-packed.**
- **What happened.** J1 attempt 1 (job `c13ae741-6cb4-45f2-80c4-3906c25eabb3-u2`, H100 `GPU-8fdea78e…`, ~$0.03) stopped in the smoke phase, by design: `twin_rotary_W` faulted on its first control launch (CUDA 719, unspecified launch failure). The other smoke components passed. No main-phase data exist; smoke launches are never scored.
- **Cause (by code reading; the laptop has no TMA).** In `producer_rotary`, producer warp `pw` walked only iterations `i ≡ pw (mod 4)`. With 3 stages a warp met each slot only every 12 iterations, and a parity `test_wait` cannot tell phase k−2 from phase k, so a warp could pass its wait two phases early, refill an unreleased slot and put its `expect_tx` and arrivals into the wrong phase of `full[s]`. TK's own loop (`lcsf.cuh:164-177`) has every producer warp poll every iteration, with warp `i % 4` issuing. The tight path (one producer lane waiting in order) was unaffected.
- **Fix.** `war_ldsm.cu` `producer_rotary` now follows TK's loop (every warp polls `empty[i % S]` each iteration with the `outputs` poll and `__nanosleep(10)`; warp `i % 4` issues `expect_tx` + loads and `arrive(full, 3)`). `run.py`'s smoke order now runs `twin_rotary_quiet` first (cap 6 s). Checked by me: the parity `((i/S) & 1) ^ 1` waits for the release of iteration i − S, and a lagging warp cannot be lapped two phases (consumers cannot release a later use of the slot before that warp issues its own iteration).
- **Gates (`sass_twin.py`, all pass).** The consumer windows are unchanged (4/4 and 8/8 `LDSM` pending, the last 1 instruction / 1 stall cycle before the arrive; `fenced` closed). The as-rotary producer path grew from 86–87 instructions / 352–356 stall cycles to 90 / 373–375 (rotary: 95–96 / 311–337), so `prod_delay` stays 0. **Consequence for interpretation:** by static count the twin's reload is issued up to ~64 stall cycles later than rotary's, so the as-rotary twin is slightly *less* aggressive than rotary; a null from it leans slightly toward "no staleness" and the report says so.
- **New hashes (hopper_war bundle, 50 files):** listing `a6cfa52dd6880c63302ea767ff65c8b6528be2ebfdb5718113292bb5e3929a0f`, `manifest.json` `93c21f4685d136a648c88a8828a1e66a40228081759676b3972aeb35f3db14b2`, `run.py` `97209fdf8033b6546f154613c1e3a91b2fbfd5c284a025dd550fc09aa7bb640d`; `war_ldsm.cubin` `988c9975…` (56 registers). Rules, arms, conditions and the scorer are unchanged.
- **Cost.** J1 is resubmitted with the same command and hard ceiling ($0.70); D1 is re-checked with the attempt-1 spend included.
