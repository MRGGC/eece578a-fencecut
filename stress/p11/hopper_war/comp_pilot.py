#!/usr/bin/env python3
"""J1 component: the co-residency pilot (condition X feasibility). Runs pilot/pilot_rotary (TK rotary, SASS
identical to P3's, plus the 8-register traffic_s kernel) over a few configurations, each a subprocess with a
wall cap, and summarises per configuration how many rotary launches overlapped traffic on every SM. Stdlib only.

    python3 comp_pilot.py --bin pilot/pilot_rotary --out out/pilot.json [--smoke]

Configurations (dynamic smem of rotary = MAX_SHARED_MEMORY - slack; traffic: one CTA per SM, `warps` warps):
  quiet64        D=64, no traffic: rotary's quiet kernel time (the reference for the overlap time test)
  s64_w4_k4096   D=64, 4 traffic warps (one per sub-partition if warps are placed by warp id mod 4), slack 4096
  s64_w1_k4096   D=64, 1 traffic warp, slack 4096 (if w4 fails and w1 passes: the per-sub-partition placement
                 assumption is what fails, not the register total)
  s128_w4_k4096  D=128 (rotary_template<128>), as s64_w4_k4096
  s64_w4_k2048   D=64, upstream's slack 2048: 912 B are left per SM before the traffic CTA's 1 KiB static + 1 KiB
                 reserved, so overlap is NOT expected (a negative control for the overlap test)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import time

CONFIGS = [
    ("quiet64", dict(d=64, traffic="none", warps=4, slack=4096), 5),
    ("s64_w4_k4096", dict(d=64, traffic="s", warps=4, slack=4096), 8),
    ("s64_w1_k4096", dict(d=64, traffic="s", warps=1, slack=4096), 5),
    ("s128_w4_k4096", dict(d=128, traffic="s", warps=4, slack=4096), 5),
    ("s64_w4_k2048", dict(d=64, traffic="s", warps=4, slack=2048), 3),
]
DUR_US = 2000
CAP_S = 7  # per configuration (main); 3.5 s in the smoke (2 configurations under run.py's 8 s cap)


def write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--smoke", action="store_true", help="first two configurations, 1 launch each")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    binary = pathlib.Path(a.bin).resolve()
    t0 = time.monotonic()
    res = {"component": "pilot", "phase": "smoke" if a.smoke else "main", "status": "running", "dur_us": DUR_US,
           "configs": {}}
    write_json(out, res)
    configs = CONFIGS[:2] if a.smoke else CONFIGS
    for name, kw, n in configs:
        n = 1 if a.smoke else n
        f = out.parent / f"pilot_{res['phase']}_{name}.json"
        cmd = [str(binary), "--d", str(kw["d"]), "--traffic", kw["traffic"], "--warps", str(kw["warps"]),
               "--slack", str(kw["slack"]), "--dur-us", str(DUR_US), "--launches", str(n), "--timeout-s", "5",
               "--out", str(f)]
        rec = {"cmd": cmd[1:]}
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3.5 if a.smoke else CAP_S)
            rec["exit"] = p.returncode
            rec["stderr_tail"] = p.stderr[-1500:]
        except subprocess.TimeoutExpired:
            rec["exit"] = "timeout"
        try:
            rec["result"] = json.loads(f.read_text())
        except (OSError, ValueError) as e:
            rec["result"] = None
            rec["read_error"] = repr(e)
        hang = pathlib.Path(str(f) + ".hang.json")
        if hang.exists():
            rec["hang"] = hang.read_text()
        r = rec["result"] or {}
        rec["overlapped"] = r.get("overlapped")
        rec["n"] = r.get("n")
        rec["rotary_ms"] = [x.get("rotary_ms") for x in r.get("launches", [])]
        res["configs"][name] = rec
        write_json(out, res)
    ok = all(c.get("exit") == 0 for c in res["configs"].values())
    s = res["configs"].get("s64_w4_k4096", {})
    res["verdict"] = {"x_feasible_d64": bool(s.get("overlapped")) and s.get("overlapped") == s.get("n")}
    res.update(status="ok" if ok else "error", elapsed_s=round(time.monotonic() - t0, 2))
    write_json(out, res)
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
