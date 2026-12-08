#!/usr/bin/env python3
"""Worker-side hardware smoke test of fencecut's rewritten CUTLASS Hopper GEMM (stdlib only).

The bundle dir (this file's dir) holds three builds of one host program (corpus/src/cutlass_gemm.cu,
-DGEMM_SM90 -DCLUSTER_M=1) whose sm_90a device code differs only in the proxy fences:
  gemm_original   the PTX as nvcc produces it
  gemm_relaxed    fencecut optimize --mode relaxed (4 shipped epilogue fences moved)
  gemm_defensive  fencecut optimize --mode defensive (4 kept + 7 added)
Each binary runs the GEMM on {-1,0,1} inputs, compares D bit for bit with a naive reference kernel
and prints one JSON line (exit 0 ok, 2 mismatches, 1 error). Variants run interleaved, per shape
and repetition; one failure is recorded and the run goes on.

    python3 cutlass/run.py --out out          # from the bundle's parent dir -> out/cutlass.json

ms_per_gemm is reported as measured (clocks not locked, few runs): not a speedup claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
VARIANTS = ["original", "relaxed", "defensive"]
SHAPES = [(4096, 4096, 2048), (1024, 1024, 4096), (4000, 3968, 2048)]   # the last one has partial tiles


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sh(cmd: list[str], timeout: float = 30) -> dict:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"rc": r.returncode, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()[-500:]}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def gpu() -> dict:
    out = {"nvidia_smi_L": sh(["nvidia-smi", "-L"])}
    q = sh(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm,temperature.gpu",
            "--format=csv,noheader"])
    out["query"] = q
    try:
        name, uuid, driver, clk, maxclk, temp = [x.strip() for x in q["stdout"].splitlines()[0].split(",")]
        out.update(name=name, uuid=uuid, driver=driver, clocks_sm=clk, clocks_max_sm=maxclk, temp_c=temp)
    except Exception:  # noqa: BLE001  (no nvidia-smi on the worker: skip)
        pass
    out["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    return out


def text(x) -> str:
    return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")


def run_one(binary: pathlib.Path, shape: tuple[int, int, int], iters: int, timeout: float) -> dict:
    cmd = [str(binary), *map(str, shape), str(iters)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, stdout, stderr = "timeout", text(e.stdout), text(e.stderr)
    except Exception as e:  # noqa: BLE001
        rc, stdout, stderr = "exception", "", repr(e)
    wall = time.time() - t0
    js = None
    for line in reversed(stdout.splitlines()):
        if line.startswith("{"):
            try:
                js = json.loads(line)
                break
            except ValueError:
                pass
    ok = rc == 0 and isinstance(js, dict) and js.get("ok") is True and js.get("mismatches") == 0
    return {"cmd": cmd[1:], "rc": rc, "ok": ok, "json": js, "wall_s": round(wall, 2),
            "stdout_tail": stdout.strip()[-400:] if js is None or not ok else "", "stderr_tail": stderr.strip()[-800:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out", help="output dir (relative to the cwd); writes <out>/cutlass.json")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20, help="timed GEMM launches per run")
    ap.add_argument("--timeout", type=float, default=180, help="seconds per run")
    ap.add_argument("--budget-s", type=float, default=900, help="no new run starts after this many seconds")
    ap.add_argument("--shapes", default=";".join(",".join(map(str, s)) for s in SHAPES))
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v for v in args.variants.split(",") if v]
    shapes = [tuple(int(x) for x in s.split(",")) for s in args.shapes.split(";") if s]
    manifest = {}
    try:
        manifest = json.loads((HERE / "manifest.json").read_text())
    except Exception:  # noqa: BLE001
        pass

    t_start = time.time()
    res: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": platform.node(),
                 "gpu": gpu(), "args": vars(args), "binaries": {}, "runs": []}
    print(json.dumps({"gpu": res["gpu"].get("nvidia_smi_L")}), flush=True)
    for v in variants:
        b = HERE / f"gemm_{v}"
        info = {"exists": b.exists()}
        if b.exists():
            try:
                b.chmod(b.stat().st_mode | 0o111)
            except OSError as e:
                info["chmod_error"] = repr(e)
            info["sha256"] = sha256(b)
            want = manifest.get("variants", {}).get(v, {}).get("binary_sha256")
            info["sha256_matches_manifest"] = (want == info["sha256"]) if want else None
        res["binaries"][v] = info

    skipped = 0
    for shape in shapes:
        for rep in range(args.reps):
            for v in variants:   # interleaved: original, relaxed, defensive, original, ...
                if time.time() - t_start > args.budget_s:
                    skipped += 1
                    continue
                if not res["binaries"][v]["exists"]:
                    r = {"cmd": list(shape), "rc": "missing", "ok": False, "json": None}
                else:
                    r = run_one(HERE / f"gemm_{v}", shape, args.iters, args.timeout)
                r.update(variant=v, shape=list(shape), rep=rep)
                res["runs"].append(r)
                print(json.dumps({k: r[k] for k in ("variant", "shape", "rep", "rc", "ok", "json", "wall_s")}), flush=True)

    summary: dict = {"runs": len(res["runs"]), "skipped_budget": skipped,
                     "all_ok": bool(res["runs"]) and skipped == 0 and all(r["ok"] for r in res["runs"]),
                     "failures": [{k: r.get(k) for k in ("variant", "shape", "rep", "rc", "json", "stderr_tail")}
                                  for r in res["runs"] if not r["ok"]],
                     "per_variant": {}}
    for v in variants:
        rs = [r for r in res["runs"] if r["variant"] == v]
        pv = {"runs": len(rs), "ok": sum(r["ok"] for r in rs),
              "mismatches_total": sum((r["json"] or {}).get("mismatches", 0) or 0 for r in rs), "ms_per_gemm": {}}
        for shape in shapes:
            ms = [r["json"]["ms_per_gemm"] for r in rs if r["shape"] == list(shape) and r["ok"]]
            if ms:
                m, n, k = shape
                med = statistics.median(ms)
                pv["ms_per_gemm"]["x".join(map(str, shape))] = {
                    "median": med, "min": min(ms), "all": ms, "tflops_median": round(2 * m * n * k / med / 1e9, 1)}
        summary["per_variant"][v] = pv
    summary["note"] = "ms_per_gemm as measured; clocks not locked, few runs: not a speedup claim"
    res["summary"] = summary
    res["elapsed_s"] = round(time.time() - t_start, 1)
    (out_dir / "cutlass.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"all_ok": summary["all_ok"], "runs": summary["runs"], "failures": len(summary["failures"]),
                      "elapsed_s": res["elapsed_s"], "out": str(out_dir / "cutlass.json")}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001  (never leave the worker without a record)
        print(json.dumps({"fatal": repr(e)}), flush=True)
        sys.exit(1)
