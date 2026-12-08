#!/usr/bin/env python3
"""P9: synthetic job directories with a known truth, for testing eval/p9_timing.py and eval/p9_plots.py.

    .venv/bin/python eval/p9_synth.py OUT_DIR [--rounds 120] [--seed 1]

Writes, under OUT_DIR:
  jobs/<job>/out/records.jsonl, env.json, smi.csv   (the hw/p9/README.md §3 formats)
  p9-variants.json                                    (a small manifest in the README §5 format)
  prereg-config.json                                  (eval/p9_timing.py config matching these kernels)
  truth.json                                          (the true per-(job, case, variant) time ratios and costs)

What is planted (each one is checked in tests/test_p9_analysis.py):
- 4 H100 jobs on 3 UUIDs (job h4 lands on h1's UUID again: a duplicated UUID), 2 B200 jobs on 2 UUIDs;
- per-variant true ratios to shipped. coop_c1's come from an additive cost model, per SM and tile:
  ALPHA cycles per fence round + BETA cycles per fence warp-execution, so the dose slopes and the
  placements' Δt are known exactly;
- multiplicative per-round drift (shared by every batch of a round: it cancels in ratios), lognormal
  per-batch noise, a slow primer batch and a slow round 0 (both must be dropped);
- a layout offset on one cold-padding control (pingpong_c1 cold2 at K = 64: +0.7 %), which must raise δ;
- B200's event timer quantization: every B200 batch `ms` is rounded to a 2 µs step;
- a failed exact check (pingpong_c1 `ou`, job h2, phase after) and `stripped` failing its `any` check;
- an unclean-SASS variant (coop_c1 `osu`, class unclean) that looks 2 % faster, and a `local` one
  (coop_c1 `por`: stream false but class local, so it stays in the scoring);
- an opposite-sign UUID (pingpong_c1 `oa` at K = 64 is 1 % faster on h1/h2 and 1 % slower on h3);
- a variant resolved only on the duplicated UUID (coop_c1 `por` at 8192x4096x64: 0.6 % faster on the
  h1 UUID only), which must not replicate;
- a host-bound case (the Triton `attn_fwd` case: enqueue_ms ≈ 0.95 × ms).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import random
import sys

ALPHA = 30.0     # true cycles per fence round, per SM and tile (coop_c1)
BETA = 2.0       # true cycles per fence warp-execution, per SM and tile (coop_c1)
CLOCK_GHZ = {"H100": 1.98, "B200": 1.965}
SM_COUNT = {"H100": 132, "B200": 148}
GPU_NAME = {"H100": "NVIDIA H100 80GB HBM3", "B200": "NVIDIA B200"}
NOISE = 0.002    # lognormal sigma of one batch
B200_STEP_MS = 0.002

JOBS = [  # job, GPU model, UUID
    ("p9-synth-h1", "H100", "GPU-11111111-0000-0000-0000-000000000001"),
    ("p9-synth-h2", "H100", "GPU-22222222-0000-0000-0000-000000000002"),
    ("p9-synth-h3", "H100", "GPU-33333333-0000-0000-0000-000000000003"),
    ("p9-synth-h4", "H100", "GPU-11111111-0000-0000-0000-000000000001"),   # duplicated UUID of h1
    ("p9-synth-b1", "B200", "GPU-44444444-0000-0000-0000-000000000004"),
    ("p9-synth-b2", "B200", "GPU-55555555-0000-0000-0000-000000000005"),
]
DUP_UUID = JOBS[0][2]
OPPOSITE_UUID = JOBS[2][2]

K64 = ["4096x4096x64", "8192x4096x64"]
DOSE = {"da1": ("a", 1), "da2": ("a", 2), "da4": ("a", 4), "db1": ("b", 1), "db8": ("b", 8),
        "db16": ("b", 16), "db32": ("b", 32), "dc1": ("c", 1), "dc8": ("c", 8)}
SUBTILES = 4     # epilogue subtiles per tile (arm a: 8 warps × d fences per subtile)


def coop_models() -> dict[str, tuple[float, float, int]]:
    """variant -> (count, rounds, static) per tile at the K = 64 shapes (the large-K shape reuses them)."""
    m = {"shipped": (32, 4, 110), "or": (11, 4, 40), "por": (9, 3, 36), "oa": (18, 2, 60), "rd": (40, 5, 130),
         "osu": (11, 4, 40), "stripped": (0, 0, 0), "cold1": (32, 4, 111), "cold2": (32, 4, 112),
         "cold4": (32, 4, 114)}
    for name, (arm, d) in DOSE.items():
        dc = {"a": 8 * d * SUBTILES, "b": d * SUBTILES, "c": d * SUBTILES}[arm]
        m[name] = (32 + dc, 4 + d * SUBTILES, 110 + d)
    return m


PING_MODELS = {"shipped": (32, 4, 100), "or": (11, 4, 38), "oa": (18, 2, 55), "rd": (40, 5, 120),
               "ou": (12, 4, 39), "stripped": (0, 0, 0), "cold1": (32, 4, 101), "cold2": (32, 4, 102),
               "cold4": (32, 4, 104)}


def tiles(shape: str) -> int:
    m, n, _ = (int(x) for x in shape.split("x"))
    return math.ceil(m / 128) * math.ceil(n / 128)


def kernel_specs() -> list[dict]:
    """The synthetic kernels: manifest metadata, cases and the true ratio function."""
    cm = coop_models()
    coop_variants = ["shipped", "or", "por", "oa", "rd", "osu", "stripped", "cold1", "cold2", "cold4", *DOSE]
    return [
        {"kernel": "coop_c1", "harness": "gemm", "arch": "sm_90a", "gpu": "H100",
         "shapes": {"4096x4096x64": 19.0, "8192x4096x64": 36.0, "2048x2048x2048": 35.0},   # µs per launch
         "variants": coop_variants, "models": cm, "dose_shapes": K64},
        {"kernel": "pingpong_c1", "harness": "gemm", "arch": "sm_90a", "gpu": "H100",
         "shapes": {"4096x4096x64": 18.0, "2048x2048x2048": 34.0},
         "variants": list(PING_MODELS), "models": PING_MODELS},
        {"kernel": "attn_fwd", "harness": "triton", "arch": "sm_90a", "gpu": "H100",
         "shapes": {"3x5x384": 19.5}, "variants": ["shipped", "or", "stripped", "cold1"],
         "models": {"shipped": (6, 1, 12), "or": (3, 1, 6), "stripped": (0, 0, 0), "cold1": (6, 1, 13)}},
        {"kernel": "sm100_1sm_c1", "harness": "gemm", "arch": "sm_100a", "gpu": "B200",
         "shapes": {"4096x4096x64": 14.0, "2048x2048x2048": 22.0},
         "variants": ["shipped", "or", "stripped", "cold1", "cold2", "cold4"],
         "models": {"shipped": (23, 4, 90), "or": (27, 4, 95), "stripped": (0, 0, 0), "cold1": (23, 4, 91),
                    "cold2": (23, 4, 92), "cold4": (23, 4, 94)}},
        {"kernel": "attn_fwd_sm100", "harness": "triton", "arch": "sm_100a", "gpu": "B200",
         "shapes": {"2x16x2048": 60.0}, "variants": ["shipped", "rr", "stripped", "cold1"],
         "models": {"shipped": (4, 1, 8), "rr": (12, 3, 20), "stripped": (0, 0, 0), "cold1": (4, 1, 9)}},
    ]


VARIANT_META = {  # name -> (role, operation, mode, train)
    "shipped": ("placement", None, None, None), "or": ("placement", "optimize", "relaxed", None),
    "por": ("placement", "optimize", "relaxed", "union"), "oa": ("placement", "optimize", "at-use", None),
    "rd": ("placement", "repair", "defensive", None), "osu": ("placement", "optimize", "strict-unweighted", None),
    "ou": ("placement", "optimize", "unweighted", None), "rr": ("placement", "repair", "relaxed", None),
    "stripped": ("anchor", None, None, None),
    "cold1": ("control", None, None, None), "cold2": ("control", None, None, None),
    "cold4": ("control", None, None, None),
}


def true_ratio(spec: dict, shape: str, variant: str, model: str, uuid: str) -> float:
    """The planted truth: time of `variant` ÷ time of shipped, on this UUID."""
    k = spec["kernel"]
    if variant in ("shipped", "aa"):
        return 1.0
    if variant == "native":
        return 1.0005
    if k == "coop_c1":
        cm = spec["models"]
        c0, r0, _ = cm["shipped"]
        c, r, _ = cm[variant]
        units = tiles(shape)
        d_cycles = (ALPHA * (r - r0) + BETA * (c - c0)) * units / SM_COUNT[model]
        rho = 1 + d_cycles / CLOCK_GHZ[model] / (spec["shapes"][shape] * 1e3)
        if variant == "osu":
            rho *= 0.98                                  # ptxas changed other code: looks faster
        if variant == "por" and shape == "8192x4096x64":
            rho = 0.994 if uuid == DUP_UUID else 1.0     # resolved only on the duplicated UUID
        return rho
    if k == "pingpong_c1":
        k64 = shape == "4096x4096x64"
        if variant == "oa":
            return (1.01 if uuid == OPPOSITE_UUID else 0.99) if k64 else 1.0
        return {"or": 0.995 if k64 else 1.0, "rd": 1.008 if k64 else 1.0, "ou": 0.996,
                "stripped": 0.95 if k64 else 0.999, "cold2": 1.007 if k64 else 1.0}.get(variant, 1.0)
    if k == "attn_fwd":
        return {"or": 0.99, "stripped": 0.97}.get(variant, 1.0)
    if k == "sm100_1sm_c1":
        k64 = shape == "4096x4096x64"
        return {"or": 1.012 if k64 else 1.0, "stripped": 0.96 if k64 else 0.999}.get(variant, 1.0)
    if k == "attn_fwd_sm100":
        return {"rr": 1.02, "stripped": 0.99}.get(variant, 1.0)
    return 1.0


def batch_L(us: float) -> int:
    return max(1, math.ceil(1000.0 / us))   # a batch lasts >= 1 ms


def iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def write_job(root: pathlib.Path, job: str, model: str, uuid: str, rounds: int, seed: int,
              truth: dict) -> None:
    rng = random.Random(f"{seed}/{job}")
    out = root / "jobs" / job / "out"
    out.mkdir(parents=True, exist_ok=True)
    recs: list[dict] = []
    t_job = 0.0
    start = dt.datetime(2026, 12, 7, 10, 0, 0) + dt.timedelta(minutes=17 * len(truth))
    for spec in kernel_specs():
        if spec["gpu"] != model:
            continue
        for shape, us in spec["shapes"].items():
            case = f"{spec['kernel']}/{shape}/s1"
            shape_list = [int(x) for x in shape.split("x")]
            L = batch_L(us)
            variants = ["shipped", "aa"] + (["native"] if spec["harness"] == "gemm" else [])
            variants += [v for v in spec["variants"] if v != "shipped"
                         and (v not in DOSE or shape in spec.get("dose_shapes", []))]
            rho = {v: true_ratio(spec, shape, v, model, uuid) for v in variants}
            truth.setdefault(job, {})[case] = {"uuid": uuid, "model": model, "L": L, "us": us, "ratios": rho}
            base = dict(job=job, case=case, harness=spec["harness"], kernel=spec["kernel"], arch=spec["arch"],
                        shape=shape_list, data_seed=1)
            host_bound = spec["kernel"] == "attn_fwd"
            for phase in ("before",):
                recs += check_records(base, variants, phase, job, spec, shape, uuid)
            recs.append({"rec": "warmup", "job": job, "case": case, "seconds": 1.0, "batches": 3 * len(variants),
                         "gpu_uuid": uuid})
            t_case = 1.0
            drift = 0.0
            for r in range(rounds + 1):
                drift = 0.9 * drift + rng.gauss(0, 0.004)
                g = math.exp(0.02 * math.sin(2 * math.pi * r / 37) + drift)
                order = variants[:]
                random.Random(f"{seed}/{case}/{r}").shuffle(order)
                for pos, v in [(-1, order[0])] + list(enumerate(order)):
                    ms = L * us * 1e-3 * rho[v] * g * math.exp(rng.gauss(0, NOISE))
                    if pos == -1:
                        ms *= 1.08                    # primer: cold caches, must be dropped
                    if r == 0:
                        ms *= 1.05 * math.exp(rng.gauss(0, 0.01))   # round 0: warm-up, must be dropped
                    if model == "B200":
                        ms = round(ms / B200_STEP_MS) * B200_STEP_MS
                    enq = ms * (rng.uniform(0.93, 0.97) if host_bound else rng.uniform(0.15, 0.25))
                    t_case += ms * 1e-3 + 2e-5
                    recs.append({"rec": "batch", **base, "variant": v, "round": r, "pos": pos,
                                 "primer": pos == -1, "L": L, "ms": ms, "enqueue_ms": enq, "gpu_uuid": uuid,
                                 "t_s": round(t_case, 6)})
            recs += check_records(base, variants, "after", job, spec, shape, uuid)
            recs.append({"rec": "case", **base, "L": L, "rounds_done": rounds, "stopped_by": "rounds",
                         "elapsed_s": round(t_case, 3),
                         "launch": {"grid": [SM_COUNT[model], 1, 1], "block": [384, 1, 1], "cluster": [1, 1, 1],
                                    "smem": 232448},
                         "variants": variants, "ok": True, "error": None, "gpu_uuid": uuid})
            t_job += t_case + 0.5
    with (out / "records.jsonl").open("w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    end = start + dt.timedelta(seconds=t_job + 2)
    gpu = {"name": GPU_NAME[model], "uuid": uuid, "sm_count": SM_COUNT[model], "driver": "580.00",
           "clocks_max_sm_mhz": round(CLOCK_GHZ[model] * 1000), "clocks_max_mem_mhz": 2619}
    env = {"job": job,
           "start": {"utc": iso(start), "gpus": [gpu], "compute_apps": [], "memory_used_mib": 1},
           "end": {"utc": iso(end), "gpus": [gpu], "compute_apps": [], "memory_used_mib": 1}}
    (out / "env.json").write_text(json.dumps(env, indent=1) + "\n")
    lines = ["timestamp, clocks.current.sm [MHz], clocks.current.memory [MHz], temperature.gpu, power.draw [W], "
             "clocks_throttle_reasons.active"]
    n = int((t_job + 2) / 0.5)
    for i in range(n):
        t = start + dt.timedelta(seconds=0.5 * i)
        clk = round(CLOCK_GHZ[model] * 1000 - abs(rng.gauss(0, 40)))
        thr = "0x0000000000000000" if i % 25 else "0x0000000000000004"
        lines.append(f"{t.strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]}, {clk} MHz, 2619 MHz, {55 + i % 7}, "
                     f"{rng.uniform(300, 650):.2f} W, {thr}")
    (out / "smi.csv").write_text("\n".join(lines) + "\n")
    (out / "run_job.json").write_text(json.dumps({"job": job, "cases": {}}) + "\n")


def check_records(base: dict, variants: list[str], phase: str, job: str, spec: dict, shape: str,
                  uuid: str) -> list[dict]:
    recs = []
    multi_tile = tiles(shape) > SM_COUNT[spec["gpu"]] if spec["harness"] == "gemm" else True
    for v in variants:
        expect = "any" if v == "stripped" else "exact"
        ok = True
        if v == "stripped" and multi_tile:
            ok = False
        if v == "ou" and job == "p9-synth-h2" and phase == "after":
            ok = False                                    # D8: a failed exact check
        recs.append({"rec": "check", "job": job, "case": base["case"], "variant": v, "phase": phase,
                     "expect": expect, "ok": ok, "detail": {"d_hash": "0" * 16, "mismatches": 0 if ok else 1234},
                     "gpu_uuid": uuid})
    return recs


def manifest() -> dict:
    kernels = []
    for spec in kernel_specs():
        variants = []
        for v in spec["variants"]:
            role, op, mode, train = VARIANT_META.get(v, ("dose", None, None, None))
            c, r, s = spec["models"][v]
            models = {shape: {"count": float(c), "rounds": float(r), "rounds_producer1": float(r) + 1,
                              "static": s, "count_source": "synthetic"} for shape in spec["shapes"]}
            arm, d = DOSE.get(v, (None, None))
            variants.append({
                "name": v, "role": role, "operation": op, "mode": mode, "train": train, "aliases": [],
                "ptx": f"build/p9/{spec['kernel']}/{v}.ptx", "ptx_sha256": "0" * 64,
                "cubin": f"build/p9/{spec['kernel']}/{v}.cubin", "cubin_sha256": "0" * 64, "sass_sha256": "0" * 64,
                "expect": "any" if v == "stripped" else "exact", "fence_pairs": None, "regs": 168, "sass_insns": 12345,
                "clean_sass": {"stream": v not in ("osu", "por"), "control": v != "osu", "diff": 0 if v != "osu" else 17,
                               "class": {"osu": "unclean", "por": "local"}.get(v, "clean")},
                "gates": {"ptxas": True, "placecheck": True, "sasspos": True, "fence_pairs_expected": None},
                "dose": None if arm is None else {"arm": arm, "d": d},
                "cold": int(v[4:]) if v.startswith("cold") else None,
                "models": models})
        kernels.append({"kernel": spec["kernel"], "harness": spec["harness"], "arch": spec["arch"],
                        "gpu": spec["gpu"].lower(), "corpus_file": f"synthetic/{spec['kernel']}", "entry": "synthetic",
                        "unit": "tile", "toolchain": {"ptxas_argv": [], "source": "synthetic"}, "launch_ref": None,
                        "shapes": list(spec["shapes"]), "variants": variants})
    return {"schema": "p9-variants/1", "kernels": kernels}


def config() -> dict:
    """The analysis config for these synthetic kernels (the template's keys, synthetic shapes)."""
    tmpl = pathlib.Path(__file__).resolve().parents[1] / "results" / "p9-prereg-config.json"
    cfg = json.loads(tmpl.read_text()) if tmpl.exists() else {}
    cfg["geomean_shape"] = {"value": {"coop_c1": "4096x4096x64", "pingpong_c1": "4096x4096x64",
                                      "attn_fwd": "3x5x384", "sm100_1sm_c1": "4096x4096x64",
                                      "attn_fwd_sm100": "2x16x2048"}, "comment": "synthetic"}
    cfg["k64_shapes"] = {"value": {"coop_c1": K64, "pingpong_c1": ["4096x4096x64"]}, "comment": "synthetic"}
    cfg["units_per_launch"] = {"value": {"attn_fwd": {"3x5x384": 15}, "attn_fwd_sm100": {"2x16x2048": 512}},
                               "comment": "synthetic"}
    rv = (cfg.get("r_verdict") or {}).get("value") or {}
    cfg["r_verdict"] = {"value": {**rv, "descriptive_shapes": {"coop_c1": ["2048x2048x2048"],
                                                               "pingpong_c1": ["2048x2048x2048"]}},
                        "comment": "synthetic shapes"}
    return cfg


def generate(root: pathlib.Path, rounds: int = 120, seed: int = 1) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    truth: dict = {}
    for job, model, uuid in JOBS:
        write_job(root, job, model, uuid, rounds, seed, truth)
    (root / "p9-variants.json").write_text(json.dumps(manifest(), indent=1) + "\n")
    (root / "prereg-config.json").write_text(json.dumps(config(), indent=1) + "\n")
    meta = {"alpha_cycles": ALPHA, "beta_cycles": BETA, "clock_ghz": CLOCK_GHZ, "sm_count": SM_COUNT,
            "dup_uuid": DUP_UUID, "opposite_uuid": OPPOSITE_UUID, "jobs": truth}
    (root / "truth.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    generate(a.out, a.rounds, a.seed)
    print(f"wrote {len(JOBS)} synthetic jobs, manifest, config and truth under {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
