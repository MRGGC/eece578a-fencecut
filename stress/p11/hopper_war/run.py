#!/usr/bin/env python3
"""J1 (P11 C3, H100): entry point of the hopper_war bundle. Stdlib only.

    python3 run.py --out out [--dry]

1. Checks bundle.sha256 (every file of the bundle except itself and out/; exit 2 on any mismatch, missing or
   extra file).
2. Records the GPU (nvidia-smi name, UUID, driver, clocks) and starts out/result.json, which is rewritten
   atomically after every component.
3. Smoke phase (<= SMOKE_S): every component once with --smoke (one round of every arm, controls included).
   The main phase starts only if no smoke component hung, failed or failed its controls. A smoke component
   starts only if its whole cap fits before the deadline; one left out is recorded as `deadline` and does
   not block (its main run still has its wall cap).
4. Main phase, each component a subprocess with a wall cap (subprocess.run timeout): #3529, the twin in 4
   (timing x condition) cells, the litmus anchor, the co-residency pilot, and the twin under condition X only if
   the pilot showed rotary + traffic overlap on every SM. Caps shrink to the time left before MAIN_DEADLINE_S.
--dry (laptop, no sm_90a): the sha check, GPU record, #3529 inputs/reference/control logic, the twin's
geometry/params/tensor-map rules/inject plans, the litmus runner's plumbing (it stops at "no cubin arch"
or a missing sm_89 cubin) and a no-CUDA invocation of the pilot binary; nothing is launched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SMOKE_S = 20.0
MAIN_DEADLINE_S = 232.0  # the job's --timeout is 240 s
PY = [sys.executable, "-B"]
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
T0 = time.monotonic()


def now() -> float:
    return round(time.monotonic() - T0, 2)


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_bundle() -> tuple[bool, dict]:
    listed = {}
    for line in (HERE / "bundle.sha256").read_text().splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            listed[name.strip()] = h
    present = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file()
               and p.relative_to(HERE).parts[0] != "out" and "__pycache__" not in p.parts
               and p.name != "bundle.sha256"}
    bad = sorted(n for n, h in listed.items() if n in present and sha256(HERE / n) != h)
    missing = sorted(set(listed) - present)
    extra = sorted(present - set(listed))
    ok = not bad and not missing and not extra
    return ok, {"ok": ok, "files": len(listed), "mismatch": bad, "missing": missing, "extra": extra}


def gpu_info() -> dict:
    q = "name,uuid,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,temperature.gpu,power.draw"
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=15)
        rows = [dict(zip(q.split(","), (x.strip() for x in line.split(",")))) for line in p.stdout.splitlines()
                if line.strip()]
        return {"nvidia_smi": rows, "query_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": repr(e)}


class Job:
    def __init__(self, out: pathlib.Path, dry: bool):
        self.out, self.dry = out, dry
        self.result = {"job": "p11_j1_hopper_war", "phase": "smoke", "status": "running", "dry": dry,
                       "bundle_sha256": sha256(HERE / "bundle.sha256"), "manifest_sha256": sha256(HERE / "manifest.json"),
                       "components": {}}
        self.manifest = json.loads((HERE / "manifest.json").read_text())

    def save(self) -> None:
        self.result["elapsed_s"] = now()
        tmp = self.out / "result.json.tmp"
        tmp.write_text(json.dumps(self.result, indent=1))
        os.replace(tmp, self.out / "result.json")

    def run(self, name: str, cmd: list[str], cap: float, phase: str, cwd: pathlib.Path = HERE) -> dict:
        """One component: a subprocess with a wall cap; its own JSON (--out) is merged into result.json."""
        cf = self.out / f"{phase}_{name}.json"
        rec = {"phase": phase, "cap_s": round(cap, 1), "cmd": cmd[1:] if cmd[0] == sys.executable else cmd,
               "started_s": now()}
        t = time.monotonic()
        # own session, so a timeout kills the component's whole process group (the litmus runner and the pilot
        # binary are grandchildren)
        proc = subprocess.Popen(cmd + ["--out", str(cf)], cwd=cwd, env=ENV, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            _, err = proc.communicate(timeout=cap)
            rec["exit"] = proc.returncode
            st = None
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            _, err = proc.communicate()
            rec["exit"] = None
            st = "timeout"
        rec["stderr_tail"] = (err or "")[-3000:]
        rec["elapsed_s"] = round(time.monotonic() - t, 2)
        try:
            rec["data"] = json.loads(cf.read_text())
        except (OSError, ValueError) as e:
            rec["data"] = None
            rec["read_error"] = repr(e)
        inner = (rec["data"] or {}).get("status")
        if st is None:
            if rec["exit"] == 5 or inner == "hang":
                st = "timeout"
            elif inner in ("ok", "skipped", "dry"):
                st = inner if rec["exit"] == 0 else "error"
            elif inner == "control_failed":
                st = "control_failed"
            else:
                st = "error"
        rec["status"] = st
        self.result["components"][f"{phase}:{name}"] = rec
        self.save()
        return rec


def components(dry: bool) -> dict:
    """name -> (argv without --out, main cap s, smoke?)"""
    tw = [*PY, "comp_twin.py", "--cubin", "twin/war_ldsm.cubin"]
    d = ["--dry"] if dry else []
    return {
        "i3529": ([*PY, "comp_3529.py", "--cubins", "i3529", "--budget-s", "8", *d], 18),
        "twin_tight_quiet": ([*tw, "--timing", "tight", "--cond", "quiet", "--budget-s", "15", *d], 24),
        "twin_tight_W": ([*tw, "--timing", "tight", "--cond", "W", "--budget-s", "15", *d], 24),
        "twin_rotary_quiet": ([*tw, "--timing", "rotary", "--cond", "quiet", "--budget-s", "15", *d], 24),
        "twin_rotary_W": ([*tw, "--timing", "rotary", "--cond", "W", "--budget-s", "15", *d], 24),
        "litmus_W": ([*PY, "comp_litmus.py", "--dir", "litmus", "--budget-s", "15"], 38),
        "pilot": ([*PY, "comp_pilot.py", "--bin", "pilot/pilot_rotary"], 40),
        "twin_rotary_X": ([*tw, "--timing", "rotary", "--cond", "X", "--traffic-cubin", "twin/traffic.cubin",
                           "--budget-s", "8", *d], 18),
    }


# Smoke order (J1 smoke 1, H100: the whole smoke took 5.5 s): the new kernels first, rotary timing quiet
# before W (localises a rotary-path failure), the long-proven tma-litmus runner last. A smoke component starts only
# if its whole cap fits before SMOKE_S (never a shrunk cap, so a smoke timeout always means a real hang);
# one that does not fit is recorded as `deadline` and does not block the main phase.
SMOKE = ("i3529", "twin_rotary_quiet", "twin_rotary_W", "twin_tight_W", "pilot", "litmus_W")
SMOKE_CAPS = {"i3529": 6, "twin_rotary_quiet": 6, "twin_rotary_W": 6, "twin_tight_W": 6, "pilot": 8, "litmus_W": 10}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ok, chk = check_bundle()
    if not ok:
        (out / "result.json").write_text(json.dumps({"status": "bundle_mismatch", "bundle_check": chk}, indent=1))
        print(json.dumps(chk), file=sys.stderr)
        return 2
    job = Job(out, a.dry)
    job.result["bundle_check"] = chk
    job.result["gpu"] = gpu_info()
    job.save()
    comps = components(a.dry)
    if a.dry:
        for name in ("i3529", "twin_tight_W", "twin_rotary_W", "twin_rotary_X", "litmus_W"):
            cmd, cap = comps[name]
            if name == "litmus_W":
                cmd = cmd + ["--smoke"]
            job.run(name, cmd, cap, "dry", cwd=HERE)
        p = subprocess.run([str(HERE / "pilot" / "pilot_rotary"), "--no-such-option", "x"], capture_output=True,
                           text=True, timeout=10)
        job.result["components"]["dry:pilot"] = {"status": "dry", "exit": p.returncode, "stderr": p.stderr[-300:],
                                                 "note": "binary loads and parses arguments (exit 1 = unknown option)"}
        job.result.update(phase="dry", status="dry")
        job.save()
        return 0
    # smoke
    smoke_ok = True
    for name in SMOKE:
        left = SMOKE_S - now()
        if left < SMOKE_CAPS[name]:
            job.result["components"][f"smoke:{name}"] = {"phase": "smoke", "status": "deadline"}
            continue
        cmd, _ = comps[name]
        r = job.run(name, cmd + ["--smoke"], SMOKE_CAPS[name], "smoke")
        smoke_ok &= r["status"] in ("ok", "skipped")
    job.result["smoke_ok"] = smoke_ok
    if not smoke_ok:
        job.result.update(status="smoke_failed")
        job.save()
        return 3
    # main
    job.result["phase"] = "main"
    order = ["i3529", "twin_tight_quiet", "twin_tight_W", "twin_rotary_quiet", "twin_rotary_W", "litmus_W", "pilot"]
    for name in order:
        cmd, cap = comps[name]
        left = MAIN_DEADLINE_S - now()
        if left < 8:
            job.result["components"][f"main:{name}"] = {"phase": "main", "status": "deadline"}
            continue
        job.run(name, cmd, min(cap, left), "main")
    pilot = job.result["components"].get("main:pilot", {}).get("data") or {}
    feasible = (pilot.get("verdict") or {}).get("x_feasible_d64", False)
    job.result["x_feasible"] = feasible
    if feasible and MAIN_DEADLINE_S - now() >= 12:
        cmd, cap = comps["twin_rotary_X"]
        job.run("twin_rotary_X", cmd, min(cap, MAIN_DEADLINE_S - now()), "main")
    else:
        job.result["components"]["main:twin_rotary_X"] = {"phase": "main", "status": "skipped",
                                                           "reason": "pilot showed no overlap" if not feasible
                                                           else "deadline"}
    sts = [c.get("status") for k, c in job.result["components"].items() if k.startswith("main:")]
    job.result["status"] = "ok" if all(s in ("ok", "skipped") for s in sts) else "partial"
    job.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
