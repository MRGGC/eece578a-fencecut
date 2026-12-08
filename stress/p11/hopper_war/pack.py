#!/usr/bin/env python3
"""Pack J1's bundle (build/stress/p11/hopper_war/bundle/) from the built and gated artefacts. Stdlib only.

    python3 stress/p11/hopper_war/pack.py

Refuses (exit 1, no bundle written) unless:
  - i3529/sass_check.json (sass3529.py) passes and its none/fenced/precise cubin hashes are the shipped files';
  - twin/sass_check.json (sass_twin.py) passes (twin T1-T5 x 4, traffic X1, pilot X2, litmus A1) and its
    hashes of war_ldsm.cubin, traffic.cubin, pilot_rotary and the litmus war/util cubins are the shipped files'.
Writes manifest.json (sha256 of every shipped binary, arms and roles, shapes, seeds, wall-clock caps,
cost estimate), sass_check.json (both records), bundle.sha256 (every file except itself), and prints the
client command and the cost estimate.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
B = ROOT / "build" / "stress" / "p11" / "hopper_war"
OUT = B / "bundle"
L = (ROOT / ".." / ".." / ".." / "CPSC_521" / "project" / "tma-litmus").resolve()
USD_PER_S = 0.0016361  # runpod/endpoints.json h100
COLD_START_S = 26
TIMEOUT_S = 240
CLIENT_SLACK_S = 65  # runpod/client.py worst case: timeout + 60 s cold start + 5 s idle
SCRIPTS = ["run.py", "cudrv.py", "comp_3529.py", "comp_twin.py", "comp_litmus.py", "comp_pilot.py"]


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def refuse(msg: str) -> int:
    print(f"pack: REFUSED: {msg}", file=sys.stderr)
    return 1


def main() -> int:
    i_chk = json.loads((B / "i3529" / "sass_check.json").read_text())
    t_chk = json.loads((B / "twin" / "sass_check.json").read_text())
    if not i_chk.get("pass"):
        return refuse("i3529 SASS gate did not pass")
    if not t_chk.get("pass"):
        return refuse(f"twin/traffic/pilot/litmus SASS gates did not pass: {t_chk.get('gates')}")
    files = {  # bundle path -> source
        **{f"i3529/{arm}.cubin": B / "i3529" / "cubin" / f"{arm}.cubin" for arm in ("none", "fenced", "precise")},
        "twin/war_ldsm.cubin": B / "twin" / "war_ldsm.cubin",
        "twin/traffic.cubin": B / "twin" / "traffic.cubin",
        "pilot/pilot_rotary": B / "pilot" / "pilot_rotary",
        "litmus/build/sm_90a/war.cubin": B / "litmus" / "build" / "sm_90a" / "war.cubin",
        "litmus/build/sm_90a/util.cubin": B / "litmus" / "build" / "sm_90a" / "util.cubin",
        "litmus/build/registry.json": L / "build" / "registry.json",
        "litmus/build/manifest.json": L / "build" / "manifest.json",
    }
    for arm in ("none", "fenced", "precise"):
        if sha(files[f"i3529/{arm}.cubin"]) != i_chk["cubins"][arm]:
            return refuse(f"i3529/{arm}.cubin differs from the gated cubin")
    for name, h in t_chk["cubins"].items():
        if sha(files[name if name in files else f"{name}"]) != h:
            return refuse(f"{name} differs from the gated binary")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for s in SCRIPTS:
        shutil.copy2(HERE / s, OUT / s)
    for dst, src in files.items():
        (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, OUT / dst)
    for p in sorted((L / "runner").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix == ".py":
            d = OUT / "litmus" / "runner" / p.relative_to(L / "runner")
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, d)
    (OUT / "litmus" / "SOURCE.txt").write_text(
        "runner/ (*.py) and build/{registry,manifest}.json: copied unchanged from the CPSC 521 tma-litmus tree\n"
        f"({L}); build/sm_90a/{{war,util}}.cubin rebuilt by stress/p11/hopper_war/build_twin.sh and byte-identical\n"
        "to tma-litmus/build/sm_90a (sass_check.json litmus.A1).\n")
    (OUT / "sass_check.json").write_text(json.dumps({"i3529": i_chk, "twin": t_chk,
                                                     "pass": i_chk["pass"] and t_chk["pass"]}, indent=1))
    twin_prod = {k: v["producer_vs_rotary"] for k, v in t_chk["twin"].items()}
    expected_s = 20 + 10 + 4 * 17 + 22 + 10 + 10
    manifest = {
        "job": "p11_j1_hopper_war", "gpu": "h100", "plan": "personal/p11-plan.md Part 2 (C3) and Part 1f",
        "command": "python3 run.py --out out", "timeout_s": TIMEOUT_S,
        "binaries": {name: sha(OUT / name) for name in files if not name.endswith(".json")},
        "components": {
            "i3529": {"role": "existence control (TileLang #3529 reproducer, 0.1.15 codegen)",
                      "arms": {"none": "as generated, fast math (WAR window: SASS G1)",
                               "fenced": "fence.proxy.async.shared::cta before the consumer release (pos_fixed)",
                               "precise": "no fast math (issue: clean)"},
                      "shape": {"N": 16384, "C": 32, "grid": [1, 64, 1], "block": 256, "dyn_smem": 37888},
                      "seed": 0, "budget_s": 8, "cap_s": 18,
                      "controls": ["golden fenced launch: 0 wrong", "inject: one X element -> exactly 1 wrong output"]},
            "twin": {"role": "war_ldsm, rotary's input-ring hand-off shape (LDSM.x4, lane-0 arrive, TMA reload)",
                     "arms": {"none": "test", "fenced": "every lane fence.proxy.async + __syncwarp before the arrive"},
                     "cells": {"twin_tight_quiet": 24, "twin_tight_W": 24, "twin_rotary_quiet": 24,
                               "twin_rotary_W": 24, "twin_rotary_X": 18},
                     "budget_s": {"main": 15, "X": 8}, "seed": 1, "nld": [4, 8],
                     "geometry": {"tight": "cw 1, S 2, 4 CTAs/SM, 1024 iters, period 6",
                                  "rotary": "cw 8, 4 producer warps, S 3, 1 CTA/SM, 64 iters, every tile unique"},
                     "W": "7 stress warps, CPSC 521 stress mode 1, lane stride 128 B",
                     "X": "traffic_s on a 2nd stream (8 regs, 4 warps/CTA, 1 CTA/SM), only if the pilot overlaps",
                     "prod_delay": 0, "producer_vs_rotary": twin_prod,
                     "controls": ["inject (quiet geometry, fenced arm): one 16-B chunk of a source tile set to the "
                                  "reload's pattern -> exactly the predicted bad registers, all classed stale",
                                  "golden fenced launch: 0 bad"]},
            "litmus_W": {"role": "known-weak anchor: tma-litmus war under context W (gate_B parameters)",
                         "arms": {"none": "known weak on H100 (6/6)", "pf_r": "reader proxy fence (0/6)"},
                         "phase": "calibration", "seed": 521, "budget_s": 15, "cap_s": 38},
            "pilot": {"role": "co-residency feasibility of an 8-register traffic kernel beside TK rotary",
                      "configs": ["quiet64", "s64_w4_k4096", "s64_w1_k4096", "s128_w4_k4096", "s64_w4_k2048"],
                      "cap_s": 40},
        },
        "smoke": {"budget_s": 20, "caps_s": {"i3529": 6, "twin_rotary_quiet": 6, "twin_rotary_W": 6,
                                                "twin_tight_W": 6, "pilot": 8, "litmus_W": 10},
                  "rule": "a component starts only if its whole cap fits before 20 s; else `deadline`, non-blocking"},
        "main_deadline_s": 232,
        "cost": {"usd_per_s": USD_PER_S, "cold_start_s": COLD_START_S, "expected_exec_s": expected_s,
                 "expected_usd": round((expected_s + COLD_START_S) * USD_PER_S, 3),
                 "max_exec_usd": round((TIMEOUT_S + COLD_START_S) * USD_PER_S, 3),
                 "client_worst_case_usd": round((TIMEOUT_S + CLIENT_SLACK_S) * USD_PER_S, 3)},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    lines = [f"{sha(p)}  {p.relative_to(OUT).as_posix()}" for p in sorted(OUT.rglob("*"))
             if p.is_file() and p.name != "bundle.sha256"]
    (OUT / "bundle.sha256").write_text("\n".join(lines) + "\n")
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"pack: bundle {OUT} ({len(lines)} files, {total / 1e6:.2f} MB); bundle.sha256 {sha(OUT / 'bundle.sha256')}")
    print(f"pack: cost expected ${manifest['cost']['expected_usd']} (~{expected_s} s + {COLD_START_S} s cold start), "
          f"max ${manifest['cost']['max_exec_usd']}, client worst case ${manifest['cost']['client_worst_case_usd']}")
    print(f"submit (coordinator): python3 runpod/client.py run --gpu h100 --bundle {OUT.relative_to(ROOT)} "
          f"--timeout {TIMEOUT_S} -- python3 run.py --out out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
