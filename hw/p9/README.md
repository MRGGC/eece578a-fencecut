# hw/p9: P9 timing harness (interfaces, frozen 2026-12-06, wave 0)

The plan is `personal/p9-plan.md` (untracked). This file freezes the formats that the four wave-1
pieces share. Change a format only by editing this file and saying so in the plan's progress log.

| Piece | Owner | Files |
|---|---|---|
| GEMM multi-cubin timer | agent A | `hw/p9/gemm_time.cu`, `hw/p9/build_gemm.py`, `hw/p9/gemm_spec.py` |
| Round loop, Python wrappers, env logger, job runner, bundles | agent B | `hw/p9/rounds.py`, `time_triton.py`, `time_tilelang.py`, `time_fig2.py`, `envlog.py`, `run_job.py`, `bundle.py` |
| Variant builder and manifest | agent C | `scripts/p9_variants.py`, `fencecut/sassclean.py`, `build/p9/`, `results/p9-variants.json` |
| Analysis and plots | agent D | `eval/p9_timing.py`, `eval/p9_plots.py`, `results/p9-timing.{md,json}`, `results/p9-plots/` |

Tests go in `tests/test_p9_<piece>.py`.

## 1. The measurement (all harnesses do exactly this)

For one **case** (kernel × shape × data seed), with variants V (one of them the baseline `shipped`):
1. **Load** every variant's cubin as its own module (`aa` loads the shipped cubin a second time, as a
   separate module). Allocate inputs and outputs once; every variant uses the same buffers.
2. **Check before**: each variant is launched once on a reset output and its output checked
   (`expect`: `exact` = bit-exact to the reference/original; `any` = recorded only). Write a
   `check` record (phase `before`).
3. **Warm-up**: launch the variants round-robin, one batch each, until `warmup_s` has passed (not
   recorded, except one `warmup` summary record).
4. **Rounds** r = 0, 1, …: the order of V is a seeded shuffle (seed = `order_seed`, case name and r; the
   generator is the harness's own, the order is recorded through `pos`). First a **primer** batch of
   the round's first variant (recorded, `primer: true`, `pos: -1`), then one batch of each variant
   (`pos` 0, 1, …). Round 0 is recorded and dropped by the analysis.
5. **Batch** = L launches of one variant back to back on one stream, between two CUDA events recorded
   on that stream; `ms` = `cuEventElapsedTime` of the pair (the whole batch, not divided by L).
   `enqueue_ms` = host wall time spent issuing the L launches (from before the first launch call to
   after the last one, before the event synchronize). No output reset or check inside a batch.
6. Stop after a **whole round** once `rounds` counted rounds (r ≥ 1) are done, or once
   `time_budget_s` has passed since the case started (recorded in the `case` record).
7. **Check after**: one more launch of each variant on a reset output, checked (phase `after`).

No `nvidia-smi` call and no file write that could stall the GPU happens inside the rounds: records
are buffered and written at the end of the case (or every few rounds, between rounds).

## 2. Job config: `job.json` (written by `hw/p9/bundle.py`, read by `hw/p9/run_job.py`)

```json
{
  "schema": "p9-job/1",
  "job": "p9-pilot-h100",
  "gpu": "h100",
  "order_seed": 9000,
  "defaults": {"rounds": 200, "warmup_s": 1.0, "time_budget_s": 60, "case_timeout_s": 120},
  "cases": [
    {
      "case": "coop_c1/4096x4096x64/s1",
      "harness": "gemm",
      "kernel": "coop_c1",
      "arch": "sm_90a",
      "shape": [4096, 4096, 64],
      "data_seed": 1,
      "L": 64,
      "rounds": 200,
      "baseline": "shipped",
      "harness_args": {"binary": "bin/gemm_time_coop_c1", "entry": "_ZN7cutlass13device_kernel..."},
      "variants": [
        {"name": "shipped", "cubin": "cubins/coop_c1/shipped.cubin", "expect": "exact"},
        {"name": "aa",      "cubin": "cubins/coop_c1/shipped.cubin", "expect": "exact"},
        {"name": "native",  "builtin": true,                          "expect": "exact"},
        {"name": "stripped","cubin": "cubins/coop_c1/stripped.cubin", "expect": "any"}
      ]
    }
  ]
}
```

- `shape` is harness-specific: gemm `[M, N, K]`; triton the shape tuple of the P7 Triton manifest
  for that kernel; tilelang `[]` (compiled shape); fig2 `[n_iterations, k_rare]`.
- `harness_args` is harness-specific (agent B defines triton/tilelang/fig2; agent A defines gemm,
  at least `binary` and `entry`). Every path in a job is relative to the bundle root.
- `native` (gemm only) is the binary's own embedded kernel launched through `gemm.run()`.
- `run_job.py` runs each case in its own child process (the parent never touches CUDA), with
  `case_timeout_s` as a watchdog, and writes everything under `out/`.

## 3. Output files of a job (under `out/`)

`out/records.jsonl`, one JSON object per line, `rec` says which kind:

```json
{"rec": "batch", "job": "p9-pilot-h100", "case": "coop_c1/4096x4096x64/s1", "harness": "gemm",
 "kernel": "coop_c1", "arch": "sm_90a", "shape": [4096, 4096, 64], "data_seed": 1,
 "variant": "aa", "round": 3, "pos": 5, "primer": false, "L": 64,
 "ms": 1.2345678, "enqueue_ms": 0.21, "gpu_uuid": "GPU-…", "t_s": 12.345}
{"rec": "check", "job": "…", "case": "…", "variant": "stripped", "phase": "before",
 "expect": "any", "ok": false, "detail": {"d_hash": "…", "mismatches": 1234}, "gpu_uuid": "GPU-…"}
{"rec": "warmup", "job": "…", "case": "…", "seconds": 1.02, "batches": 57, "gpu_uuid": "GPU-…"}
{"rec": "case", "job": "…", "case": "…", "harness": "gemm", "kernel": "coop_c1", "arch": "sm_90a",
 "shape": [4096, 4096, 64], "data_seed": 1, "L": 64, "rounds_done": 200, "stopped_by": "rounds",
 "elapsed_s": 31.2, "launch": {"grid": [132, 1, 1], "block": [384, 1, 1], "cluster": [1, 1, 1],
 "smem": 232448}, "variants": ["shipped", "aa", …], "ok": true, "error": null, "gpu_uuid": "GPU-…"}
```

- `ms`: float, full precision. `t_s`: seconds since the case started.
- `ok` in a `check` record is the comparison's result; whether a failure matters is decided by
  `expect` in the analysis (`any` never fails a case).
- A harness that crashes still leaves a `case` record (`ok: false`, `error`) written by `run_job.py`.

`window` records (written by `run_job.py`, the parent, for every case, all harnesses; added
2026-12-06 after wave 1): `{"rec": "window", "job": …, "case": …, "start_utc": ISO-8601, "end_utc": ISO-8601}`,
used to average `smi.csv` over a case. GEMM `check` details also carry `ref_hash` and `wrong_tiles`.

`out/env.json` (written by `envlog.py` at the start and end of the job): GPU name, UUID, `sm_count`,
driver, max SM and memory clocks, `nvidia-smi --query-compute-apps` and memory used (start and end),
start/end UTC, the job name. Keys: `gpu_uuid`, `name`, `sm_count`, `max_sm_clock_mhz`,
`max_mem_clock_mhz`, `driver` (fixed after wave 1). `out/smi.csv`: the background sampler
(`nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv -lms 500`),
started before the first case and stopped after the last. `out/run_job.json`: per case its exit
code, seconds and the tail of its stderr.

## 4. GEMM timer (agent A)

`bin/gemm_time_<config>` (configs: `coop_c1`, `coop_c2`, `pingpong_c1`, `sm100_1sm_c1`,
`sm100_2sm_c2`; the same `-D` flags as `hw/ptxswap`). It is called by `run_job.py` as
`gemm_time_<config> --spec SPEC_FILE --records OUT_JSONL` where SPEC_FILE is plain text, one
`key value…` per line (written by `hw/p9/gemm_spec.py`, `write_spec(case: dict, job: dict, path)`):

```
job p9-pilot-h100
case coop_c1/4096x4096x64/s1
m 4096
n 4096
k 64
data_seed 1
L 64
rounds 200
warmup_s 1.0
time_budget_s 60
order_seed 9000
baseline shipped
entry _ZN7cutlass13device_kernel...
variant shipped exact cubins/coop_c1/shipped.cubin
variant aa exact cubins/coop_c1/shipped.cubin
variant native exact -
variant stripped any cubins/coop_c1/stripped.cubin
```

It appends `batch`, `check`, `warmup` and `case` records (section 3) to OUT_JSONL. Paths in the
spec are relative to the timer's cwd: `run_job.py` runs it from the bundle root. Exit codes: 0 ok,
2 an `exact` check failed (records valid), 1 error. Entry names: `build/p9/bin/build.json`,
`configs.<config>.gate.entry`. It never edits
`corpus/src/cutlass_gemm.cu`; it must assert that each cubin entry's parameter size equals
`sizeof(Params)`.

## 5. Variant manifest: `results/p9-variants.json` (agent C)

```json
{
  "schema": "p9-variants/1",
  "kernels": [
    {
      "kernel": "coop_c1", "harness": "gemm", "arch": "sm_90a", "gpu": "h100",
      "corpus_file": "cutlass/gemm_sm90_coop_c1.sm_90a", "entry": "_ZN7cutlass…",
      "unit": "tile",
      "toolchain": {"ptxas_argv": ["…"], "source": "nvcc replay of build/hw/coop_c1/original"},
      "launch_ref": null,
      "shapes": ["4096x4096x64", "8192x4096x64", "8192x8192x64", "2048x2048x2048", "1024x2048x1024"],
      "variants": [
        {
          "name": "or", "role": "placement", "operation": "optimize", "mode": "relaxed",
          "train": null, "aliases": [],
          "ptx": "build/p9/coop_c1/or.ptx", "ptx_sha256": "…",
          "cubin": "build/p9/coop_c1/or.cubin", "cubin_sha256": "…", "sass_sha256": "…",
          "expect": "exact",
          "fence_pairs": 4, "regs": 168, "sass_insns": 12345,
          "clean_sass": {"stream": true, "control": true, "diff": 0},
          "gates": {"ptxas": true, "placecheck": true, "sasspos": true, "fence_pairs_expected": null},
          "dose": null, "cold": null,
          "models": {"4096x4096x64": {"count": 11.0, "rounds": 4.0, "rounds_producer1": 4.0,
                                      "static": 110, "count_source": "p7-measured"}}
        }
      ]
    }
  ]
}
```

- `role`: `placement` (a correct placement, including `shipped`), `anchor` (`stripped`), `control`
  (`aa`, `cold1`, `cold2`, `cold4`; `native` is added by the bundle, not here), `dose`.
- Variant names: `shipped`; P6 codes `or os od ou osu oa oah rr rs rd ru rsu ra rah`; `por`/`pos`
  (P7 profiled relaxed/strict, union-trained); `stripped`; `cold1|2|4`; dose `da1 da2 da4`
  (arm a, d = 1, 2, 4), `db1 db8 db16 db32`, `dc1 dc8`. Variants with identical SASS are merged into
  one entry whose `aliases` lists the other names; `shipped` always keeps its name.
- `unit`: `tile` (GEMMs, Triton matmuls), `cta` (attention, TileLang), `cta-iteration` (Figure 2).
- `models[shape]`: `count` = fence warp-executions per unit (P7 measured profile at that shape, or
  P7's closed form: `count_source` says which; `null` if neither); `rounds` = fence rounds per unit
  (Σ over fence sites in consumer warps of count ÷ warps running the site; producer-warp sites 0);
  `rounds_producer1` = the same with producer-warp sites counted; `static` = static units.
- `launch_ref` (triton, tilelang, fig2): where the launch metadata lives, e.g.
  `{"part": "build/jobs/p7_parts/triton_h100_r2", "kernel": "<manifest key>"}`; agent B's wrappers
  read it.
- Every cubin is built with the kernel's producer ptxas command (the GEMMs: nvcc's replay ptxas step
  on the **kept** PTX, as `hw/ptxswap`/`hw/p7` did; Triton: Triton's saved ptxas argv; TileLang:
  `toolchain.nvcc_ptxas_step`), through `scripts/heavy.sh scripts/capped.sh`.

## 6. Analysis (agent D)

`eval/p9_timing.py RAW_DIR… [--manifest results/p9-variants.json] [--prereg-config FILE]`
reads every `results/raw/runpod/<job>/out/` given, and writes `results/p9-timing.{md,json}` and the
CSVs of `results/p9-plots/`. Every threshold is a parameter whose default is the plan's value
(99 % intervals, δ floor 0.3 %, tie band 1.25×, ≥ 2 of 3 H100 UUIDs); the frozen values come from the
prereg config. Definitions it implements:
- per round r and pair (i, j): ratio t_i,r ÷ t_j,r (batch `ms`; primer batches and round 0 dropped);
- per (UUID, case, pair): median over rounds and its binomial order-statistic interval (as
  CPSC 521's `scripts/p6_cost.py` `median_interval`, at 99 %);
- dev(c) for a control c = the farthest point of its ratio-to-shipped interval from 1;
  δ(job, case) = max(0.003, dev(aa), dev(cold1), dev(cold2), dev(cold4)); `native` is checked
  against δ and flagged, not used for δ;
- resolved = the pair's interval lies outside [1 − δ, 1 + δ]; the replication rule of the plan's D5.
