#!/usr/bin/env python3
"""P6: report fencecut's production-kernel runs (results/p6-prereg.md) as results/p6-production-hw.{md,json}.

Input: the job directories the P6 jobs return (results/raw/runpod/<job>/), each holding run_all.json, env.json,
<part>.json for the CUTLASS part (hw/ptxswap/worker.py) and tilelang.json (hw/tilelang/run.py).

    .venv/bin/python eval/p6_report.py results/raw/runpod/<job> ... [--md results/production-hw.md]
                                                                   [--json results/production-hw.json]

Times (ms per GEMM, wall seconds) are recorded, never claimed (clocks not locked; P9 does timing).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict

F = pathlib.Path(__file__).resolve().parents[1]


def short(uuid: str | None) -> str:
    return (uuid or "?").removeprefix("GPU-")[:8]


def job_cost(job_dir: pathlib.Path) -> float | None:
    rec = job_dir.with_suffix(".json")
    if not rec.exists():
        return None
    return json.loads(rec.read_text()).get("cost_usd")


def load_job(job_dir: pathlib.Path) -> dict:
    job = {"job": job_dir.name, "cost_usd": job_cost(job_dir), "parts": {}}
    env = job_dir / "env.json"
    job["env"] = json.loads(env.read_text()) if env.exists() else {}
    for f in sorted(job_dir.glob("*.json")):
        if f.name in ("env.json", "run_all.json"):
            continue
        d = json.loads(f.read_text())
        job["parts"][f.stem] = d
    ra = job_dir / "run_all.json"
    job["run_all"] = json.loads(ra.read_text()) if ra.exists() else {}
    return job


def cutlass_section(name: str, d: dict) -> tuple[list[str], dict]:
    L, out = [], {"ok": d.get("ok"), "uuid": d.get("gpu_uuid"), "summary": d.get("summary")}
    L += [f"#### {name}: ok = **{d.get('ok')}**, GPU {short(d.get('gpu_uuid'))}", "",
          f"Summary: `{json.dumps(d.get('summary'))}`", ""]
    # variant cases
    agg = defaultdict(lambda: {"pass": 0, "n": 0, "bitwise": 0, "ms": [], "oms": [], "harness": 0})
    for c in d.get("cases", []):
        key = (c["kernel"], c["variant"], "gemm" if "shape" in c else c.get("run", ""))
        a = agg[key]
        if c.get("original_pass") is False:      # prereg: the original fails this run -> a harness case
            a["harness"] += 1
            continue
        a["n"] += 1
        a["pass"] += bool(c["pass"])
        a["bitwise"] += bool(c.get("bitwise_equal_original", c["pass"]))
        if c.get("ms_per_gemm"):
            a["ms"].append(c["ms_per_gemm"])
            a["oms"] += [x for x in c.get("original_ms_per_gemm", []) if x]
    L += ["| kernel | variant | run | cases passed | harness (original fails the run) | notes | "
          "ms p50 variant / original (recorded, not claimed) |", "|---|---|---|---|---|---|---|"]
    rows = []
    for (k, v, run), a in sorted(agg.items()):
        ms = (f"{statistics.median(a['ms']):.4g} / {statistics.median(a['oms']):.4g}" if a["ms"] and a["oms"] else "—")
        note = "D bit-identical to the original and to the exact reference, every timed iteration" if run == "gemm" \
            else "example's own verification"
        L.append(f"| {k} | {v} | {run} | {a['pass']}/{a['n']} | {a['harness'] or ''} | {note} | {ms} |")
        rows.append({"kernel": k, "variant": v, "run": run, "passed": a["pass"], "cases": a["n"],
                     "harness": a["harness"]})
    out["variants"] = rows
    checks = d.get("checks", {})
    det, st = checks.get("determinism", []), checks.get("self_test", [])
    L += ["", f"Determinism (two originals agree): {sum(x['ok'] for x in det)}/{len(det)}. "
          f"Self-test (seeds 1 and 2 differ): {sum(x['ok'] for x in st)}/{len(st)}. "
          f"Harness problems: {len(checks.get('harness', [])) + len(d.get('example_harness', []))}. "
          f"Skipped for budget: {d.get('skipped_budget')}.", ""]
    # stripped probe
    probes = d.get("probe", [])
    if probes:
        L += ["Probes (`stripped`: every `fence.proxy.async.shared::cta` commented out; `acqrel` / `or_acqrel`: each "
              "of them, in the original or in `or`, replaced by `fence.acq_rel.cta`, i.e. MEMBAR without FENCE.VIEW). "
              "A wrong probe is a finding, not a failure:", "",
              "| kernel | probe | shape (M, N, K, iters) | output tiles | runs wrong | timed iterations wrong | "
              "wrong elements per run (median) | wrong tiles per wrong run (median) |", "|---|---|---|---|---|---|---|---|"]
        g = defaultdict(list)
        for p in probes:
            g[(p["kernel"], p["variant"], tuple(p["shape"]))].append(p)
        sens = []
        for (k, v, shape), ps in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2][0] * kv[0][2][1])):
            wrong = [p for p in ps if not p["pass"]]
            iters = [x for p in ps for x in (p.get("iter_mismatches") or [])]
            mism = [p.get("mismatches") or 0 for p in ps]
            tiles = next((p["tiles"] for p in ps if p.get("tiles")), None) or -(-shape[0] // 128) * -(-shape[1] // 128)
            wt = [p["wrong_tiles"] for p in wrong if p.get("wrong_tiles") is not None]
            L.append(f"| {k} | {v} | {list(shape)} | {tiles} | {len(wrong)}/{len(ps)} | "
                     f"{sum(1 for x in iters if x)}/{len(iters)} | {statistics.median(mism):.0f} | "
                     f"{statistics.median(wt) if wt else '—'} |")
            sens.append({"kernel": k, "probe": v, "shape": list(shape), "tiles": tiles, "runs_wrong": len(wrong),
                         "runs": len(ps), "iterations_wrong": sum(1 for x in iters if x), "iterations": len(iters),
                         "wrong_tiles": wt})
        out["stripped"] = sens
        L += ["", "The wrong counts vary between iterations of one process: a timing race, not a miscompile. The "
              "shape with no wrong run has at most as many 128×128 tiles as the GPU has SMs (132 on H100, 148 on B200), "
              "so each persistent CTA runs one tile: that null is confounded with tiles per CTA and is not evidence "
              "that partial tiles are safe. Stripping removes both halves of each fence (MEMBAR.ALL.CTA and "
              "FENCE.VIEW.ASYNC.S), so it cannot say which half matters.", ""]
    return L, out


def tilelang_section(d: dict) -> tuple[list[str], dict]:
    L = [f"#### tilelang: ok = **{d.get('ok')}**, GPU {short(d.get('gpu_uuid'))}", "",
         "| kernel | variants (distinct outputs over seeds) | bitwise equal original | reference rows | inputs intact | "
         "originals deterministic | seeds differ | no NaN sentinel left |",
         "|---|---|---|---|---|---|---|---|"]
    out = {"ok": d.get("ok"), "uuid": d.get("gpu_uuid"), "kernels": {}}
    for n, k in sorted(d.get("kernels", {}).items()):
        dv = k.get("distinct_outputs") or {}
        L.append(f"| {n} | {', '.join(f'{v} ({c})' for v, c in dv.items())} | {k.get('all_bitwise_equal')} | "
                 f"{k.get('reference_ok')} | {k.get('inputs_intact')} | {k.get('original_deterministic')} | "
                 f"{k.get('self_test_seeds_differ')} | {k.get('no_sentinel_left')} |")
        out["kernels"][n] = {x: k.get(x) for x in ("ok", "all_bitwise_equal", "reference_ok", "inputs_intact",
                                                   "original_deterministic", "self_test_seeds_differ")}
    if d.get("errors") or d.get("fatal"):
        L += ["", f"Errors: {d.get('errors')}; fatal: {d.get('fatal')}"]
    return L + [""], out


def summary(jobs: list[dict]) -> list[str]:
    """One line per job: variant cases passed (harness cases apart), determinism, self-test, stripped arm."""
    L = ["## Summary", "",
         "| job | GPU | variant cases passed | harness cases | determinism | self-test | stripped arm: runs wrong |",
         "|---|---|---|---|---|---|---|"]
    for j in jobs:
        ok = n = harness = det_ok = det_n = st_ok = st_n = pw = pn = 0
        gpu = "?"
        for name, d in j["parts"].items():
            gpu = short(d.get("gpu_uuid")) if d.get("gpu_uuid") else gpu
            for c in d.get("cases", []):
                if c.get("original_pass") is False:
                    harness += 1
                    continue
                n += 1
                if "launches" in c:     # TileLang: one (kernel, variant, seed) case, every launch against the golden
                    ok += c["bitwise_equal"] == c["launches"] and not c["mismatches"] and not c["errors"]
                else:
                    ok += bool(c["pass"])
            ch = d.get("checks", {})
            det_ok += sum(x["ok"] for x in ch.get("determinism", []))
            det_n += len(ch.get("determinism", []))
            st_ok += sum(x["ok"] for x in ch.get("self_test", []))
            st_n += len(ch.get("self_test", []))
            pw += sum(not p["pass"] for p in d.get("probe", []))
            pn += len(d.get("probe", []))
        L.append(f"| {j['job'][:8]} | {gpu} | {ok}/{n} | {harness} | {det_ok}/{det_n} | {st_ok}/{st_n} | {pw}/{pn} |")
    return L + ["", "A case: one GEMM (kernel, variant, shape, seed) run, compared bit for bit with the original and the exact "
                 "reference; one TileLang (kernel, variant, seed) set of launches, bit for bit with the original; or one "
                 "CUTLASS example run, which passes by the example's own verification (a tolerance check, not bitwise). "
                 "Harness cases: runs the original itself fails (prereg); not variant failures. Each job ran on one "
                 "physical GPU, so nothing here is replicated across GPUs. Only our GEMM driver has a sensitivity "
                 "arm; the examples and TileLang show that nothing else changed, not that the fences are needed.", ""]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="+", type=pathlib.Path)
    ap.add_argument("--md", type=pathlib.Path, default=F / "results/production-hw.md")
    ap.add_argument("--json", type=pathlib.Path, default=F / "results/production-hw.json")
    args = ap.parse_args()
    jobs = [load_job(j) for j in args.jobs]
    L = ["# Production kernels: fencecut's output on hardware (generated by eval/p6_report.py)", "",
         "Rules: `results/p6-prereg.md`. Each variant is the same host program with only the arch-specific device PTX "
         "swapped (`hw/ptxswap/`, A/A byte-identical), or a TileLang cubin run through libcuda (`hw/tilelang/`). "
         "Times are recorded, not claimed.", ""]
    rep = {"jobs": []}
    L += summary(jobs)
    for j in jobs:
        dev = j["env"].get("nvidia_smi_L", "?")
        L += [f"## Job {j['job']}", "", f"Device: {dev}. Cost: ${j['cost_usd'] or 0:.4f}.", ""]
        jr = {"job": j["job"], "device": dev, "cost_usd": j["cost_usd"], "parts": {}}
        for name, d in j["parts"].items():
            if name.startswith("cutlass") or name.startswith("ex"):
                sec, o = cutlass_section(name, d)
            elif name == "tilelang":
                sec, o = tilelang_section(d)
            else:
                continue
            L += sec
            jr["parts"][name] = o
        rep["jobs"].append(jr)
    args.md.write_text("\n".join(L) + "\n")
    args.json.write_text(json.dumps(rep, indent=1) + "\n")
    print(f"{len(jobs)} job(s); wrote {args.md.relative_to(F)}, {args.json.relative_to(F)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
