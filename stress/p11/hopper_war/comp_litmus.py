#!/usr/bin/env python3
"""J1 component: the known-weak anchor, CPSC 521's `war` litmus (tma-litmus) under context W, arms `none` and
`pf_r` (the reader-side proxy fence), through tma-litmus's own runner (copied unchanged into litmus/runner/,
with its build/registry.json and manifest.json and the war/util cubins, byte-identical to its frozen build).
Stdlib only.

    python3 comp_litmus.py --dir litmus --budget-s 20 --out out/litmus.json [--smoke]

The parameters are gate_B's war entry (tma-litmus configs/frozen/gate_B.json) with arms reduced to none/pf_r,
phase "calibration" (seed < 1000: these are not frozen-gate launches), and a smaller round count and time
budget. On H100 under W, tma-litmus measured war/none weak in 6/6 launches and pf_r in 0/6.
The runner writes litmus_out/results.jsonl.gz (one gzip member per record); this script summarises its
launch records per arm: launches, valid, weak (weak_vecs > 0), weak vectors, kernel time.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import subprocess
import sys
import time

GATE_B_WAR = {"family": "war", "context": "W", "max_anomaly_records": 0, "per_cta": "none", "iter_hist": True,
              "writer_warps": 1, "vecs": 128, "stages": 2, "period": 6, "src_stride": 128, "stress_mode": 1,
              "stress_warps": 7, "stress_arg": 128, "ctas_per_sm": 4, "jitter": 8, "iters": 1024, "scan_ctas": 8}
ARMS = [{"row": "none"}, {"row": "pf_r"}]


def write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def records(path: pathlib.Path):
    if not path.exists():
        return []
    out = []
    with gzip.open(path, "rt") as f:  # concatenated gzip members read as one stream
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def summarise(recs: list) -> dict:
    arms, errors, entry = {}, [], None
    for r in recs:
        k = r.get("kind")
        if k == "launch":
            a = arms.setdefault(r["arm"], {"launches": 0, "valid": 0, "weak_launches": 0, "weak_vecs": 0,
                                           "timeouts": 0, "kernel_ms": [], "gpu_uuid": set(), "cubin_sha256": set()})
            a["launches"] += 1
            a["valid"] += bool(r.get("valid"))
            a["weak_launches"] += bool(r.get("valid")) and r.get("weak_vecs", 0) > 0
            a["weak_vecs"] += r.get("weak_vecs", 0)
            a["timeouts"] += r.get("timeouts", 0) or 0
            a["kernel_ms"].append(r.get("kernel_ms"))
            a["gpu_uuid"].add(r.get("gpu_uuid"))
            a["cubin_sha256"].add(r.get("cubin_sha256"))
        elif k == "error":
            errors.append({x: r.get(x) for x in ("error", "exit_code", "timed_out", "stderr_tail") if x in r})
        elif k == "entry":
            entry = {"arch": r.get("arch"), "device": r.get("device")}
    for a in arms.values():
        ms = sorted(x for x in a.pop("kernel_ms") if x is not None)
        a["kernel_ms_p50"] = ms[len(ms) // 2] if ms else None
        a["gpu_uuid"] = sorted(x for x in a["gpu_uuid"] if x)
        a["cubin_sha256"] = sorted(x for x in a["cubin_sha256"] if x)
    return {"arms": arms, "errors": errors, "entry": entry}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="the bundle's litmus/ directory (runner/, build/)")
    ap.add_argument("--budget-s", type=float, default=20)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--seed", type=int, default=521)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    d = pathlib.Path(a.dir).resolve()
    t0 = time.monotonic()
    phase = "smoke" if a.smoke else "main"
    lout = out.parent / f"litmus_{phase}"
    params = dict(GATE_B_WAR, arms=ARMS, phase="calibration", seed=a.seed,
                  rounds=1 if a.smoke else a.rounds, time_budget_s=2 if a.smoke else a.budget_s)
    entry_timeout = (6 if a.smoke else a.budget_s + 12)
    config = {"runs": [{"experiment": "litmus", "cubins": ["util", "war"], "timeout_s": entry_timeout,
                        "params": params}]}
    cfg = out.parent / f"litmus_{phase}_config.json"
    cfg.write_text(json.dumps(config, indent=1))
    res = {"component": "litmus_anchor", "phase": phase, "status": "running", "config": config,
           "source": "tma-litmus configs/frozen/gate_B.json war entry, arms none/pf_r, phase calibration"}
    write_json(out, res)
    p = subprocess.run([sys.executable, "-m", "runner.run", "--config", str(cfg), "--out", str(lout),
                        "--build-root", "build"], cwd=d, capture_output=True, text=True, timeout=entry_timeout + 3)
    res["runner_exit"] = p.returncode
    res["runner_stdout"] = p.stdout[-2000:]
    res["runner_stderr_tail"] = p.stderr[-2000:]
    res.update(summarise(records(lout / "results.jsonl.gz")))
    arms = res["arms"]
    arch = (res["entry"] or {}).get("arch")
    if arch != "sm_90a" or any("no cubin arch" in (e.get("error") or "") for e in res["errors"]):
        res["status"] = "skipped"  # not an H100 (e.g. the laptop dry run: sm_89, no sm_89 cubin shipped)
        res["reason"] = f"device arch {arch}; the bundle ships sm_90a cubins only"
    elif p.returncode == 0 and arms:
        res["status"] = "ok"
    else:
        res["status"] = "error"
    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    write_json(out, res)
    return 0 if res["status"] in ("ok", "skipped") else 4


if __name__ == "__main__":
    sys.exit(main())
