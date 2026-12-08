#!/usr/bin/env python3
"""P6 job entry point on the Runpod worker (stdlib only; copied by hw/assemble_bundle.py).

    python3 run_all.py --out out

Runs every part listed in parts.json (one subdirectory each) as `python3 run.py --out <abs out>` with
cwd = the part's directory and the part's own timeout, so a fault or hang in one part never stops the
others. Before a part runs, the sha256 of each of its files is checked against its part.json; a part
that fails the check is not run. Writes out/env.json (nvidia-smi, GPU UUID) first and
out/run_all.json (per part: exit code, seconds, sha256 check, stdout/stderr tails) after each part.
Each part writes out/<name>.json itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001  (the worker may lack nvidia-smi)
        return f"unavailable: {e!r}"


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tail(x) -> str:
    x = x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
    return x[-3000:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = {"nvidia_smi_L": sh(["nvidia-smi", "-L"]),
           "nvidia_smi": sh(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm,"
                             "temperature.gpu", "--format=csv"]),
           "gpu_uuid": sh(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]),
           "python": sys.version}
    (out / "env.json").write_text(json.dumps(env, indent=1) + "\n")
    print(json.dumps(env, indent=1), flush=True)
    bundle = json.loads((HERE / "parts.json").read_text())
    results: dict = {"bundle": bundle.get("bundle"), "parts": {}}
    t_all = time.time()
    for name in bundle["parts"]:
        d = HERE / name
        part = json.loads((d / "part.json").read_text())
        bad = [rel for rel, h in part["files"].items() if not (d / rel).is_file() or sha256(d / rel) != h]
        r: dict = {"sha256_ok": not bad, "sha256_bad": bad, "timeout_s": part["timeout_s"]}
        if bad:
            r["exit"] = "not run: sha256 mismatch"
        else:
            t0 = time.time()
            try:
                p = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True,
                                   text=True, timeout=part["timeout_s"])
                r.update(exit=p.returncode, stdout_tail=tail(p.stdout), stderr_tail=tail(p.stderr))
            except subprocess.TimeoutExpired as e:
                r.update(exit="timeout", stdout_tail=tail(e.stdout), stderr_tail=tail(e.stderr))
            r["seconds"] = round(time.time() - t0, 1)
            r["wrote_result"] = (out / f"{part['name']}.json").exists()
        results["parts"][name] = r
        results["elapsed_s"] = round(time.time() - t_all, 1)
        print(f"== {name}: exit {r['exit']}, {r.get('seconds')} s, sha256 ok {r['sha256_ok']}", flush=True)
        (out / "run_all.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
