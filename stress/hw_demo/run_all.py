#!/usr/bin/env python3
"""H100 smoke run of the demo's fencecut outputs (stdlib only; runs on the Runpod worker).

From the bundle directory (build/jobs/hw_demo/ = this file, tilelang/, cutlass/):

    python3 run_all.py --out out

Runs tilelang/run.py (TileLang #2634: original, relaxed, strict cubins) and cutlass/run.py (the
CUTLASS SM90 cooperative GEMM: original, relaxed, defensive binaries), each in its own subprocess
with a timeout, so a fault in one part never stops the other. Writes out/env.json (GPU, driver)
and out/run_all.json (each part's exit code, seconds and stderr tail); the parts write
out/tilelang.json and out/cutlass.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
PARTS = [("tilelang", ["tilelang/run.py"], 120), ("cutlass", ["cutlass/run.py"], 420)]


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001 - the worker may lack nvidia-smi
        return f"unavailable: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {"nvidia_smi_L": sh(["nvidia-smi", "-L"]),
           "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu",
                             "--format=csv"]),
           "python": sys.version}
    (out / "env.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env, indent=1), flush=True)
    results = {}
    for name, script, timeout in PARTS:
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, *script, "--out", str(out)], cwd=HERE, capture_output=True,
                               text=True, timeout=timeout)
            rc, so, se = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc, so, se = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), \
                (e.stderr or b"").decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        results[name] = {"exit": rc, "seconds": round(time.time() - t0, 2),
                         "stdout_tail": so[-3000:], "stderr_tail": se[-3000:]}
        print(f"== {name}: exit {rc}, {results[name]['seconds']} s", flush=True)
        print(so[-3000:], flush=True)
        if se.strip():
            print("stderr:", se[-1500:], flush=True)
        (out / "run_all.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
