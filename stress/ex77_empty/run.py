#!/usr/bin/env python3
"""Worker-side driver for the ex77 correction_empty stress test (stdlib only).

Runs the ex77_empty binaries of the bundle (bin/<arm>/ex77_empty) in interleaved rounds on one
varlen batch with zero-length KV sequences, and writes out/<arm>.r<k>.json per run plus
out/summary.json (per-arm totals, binary sha256, GPU uuid/driver, smoke gates).

    python3 run.py --arms none,fenced,none_persistent,fenced_persistent --rounds 4 --launches 200 \
        --launches-persistent 30 --budget-s 60 --inject-arm none,fenced [--pairs 32 --h 16 --ne-q 1024 --ne-k 1024 --e-q 256] [--lse 1]

Batch: --pairs times (one non-empty sequence of ne-q x ne-k, then one empty sequence of e-q x 0),
so in grid order (blockIdx.z = sequence) the empty CTAs follow non-empty ones throughout the launch.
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
OUT = HERE / "out"


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gpu() -> dict:
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        name, uuid, driver, clk, maxclk = [x.strip() for x in line.splitlines()[0].split(",")]
        return {"name": name, "uuid": uuid, "driver": driver, "clocks_sm": clk, "clocks_max_sm": maxclk}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def add(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, list):
            out[k] = [x + y for x, y in zip(out.get(k, [0] * len(v)), v)]
        elif isinstance(v, (int, float)):
            out[k] = out.get(k, 0) + v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="none,fenced")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--launches", type=int, default=100, help="counted launches per arm per round")
    ap.add_argument("--launches-persistent", type=int, default=0,
                    help="counted launches per round for *_persistent arms (default: --launches)")
    ap.add_argument("--warmup", type=int, default=1, help="launches per run reported apart (first launch discarded)")
    ap.add_argument("--budget-s", type=float, default=60, help="no new run starts after this many seconds")
    ap.add_argument("--run-s", type=float, default=30, help="per-run wall-clock cap passed to the binary")
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--h", type=int, default=16)
    ap.add_argument("--ne-q", type=int, default=1024)
    ap.add_argument("--ne-k", type=int, default=1024)
    ap.add_argument("--e-q", type=int, default=256)
    ap.add_argument("--lse", type=int, default=1)
    ap.add_argument("--inject-arm", default="",
                    help="comma list of arms run first with --inject=1 (sensitivity control)")
    ap.add_argument("--inject-launches", type=int, default=32)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    arms = [a for a in args.arms.split(",") if a]
    vq = ":".join(f"{args.ne_q}:{args.e_q}" for _ in range(args.pairs))
    vk = ":".join(f"{args.ne_k}:0" for _ in range(args.pairs))
    common = ["--varlen", "--d=128", f"--h={args.h}", f"--varlen-q={vq}", f"--varlen-k={vk}",
              f"--lse={args.lse}", f"--warmup={args.warmup}", f"--seconds={args.run_s}"]
    inject_arms = [a for a in args.inject_arm.split(",") if a]
    binaries = {a: HERE / "bin" / a / "ex77_empty" for a in arms + inject_arms}
    summary = {"gpu": gpu(), "args": vars(args), "binary_sha256": {a: sha256(p) for a, p in binaries.items()},
               "runs": [], "arms": {}}
    t0 = time.time()

    def run(arm: str, tag: str, extra: list[str]) -> dict | None:
        cmd = [str(binaries[arm])] + common + extra + [f"--json={OUT / (tag + '.json')}"]
        if arm.endswith("_persistent"):
            cmd.append("--persistent")
        start = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        rec = {"arm": arm, "tag": tag, "rc": p.returncode, "s": round(time.time() - start, 2)}
        if p.returncode != 0:
            rec["stderr"] = p.stderr[-2000:]
            rec["stdout"] = p.stdout[-1000:]
        if p.stderr.strip():
            rec["stderr_tail"] = p.stderr[-600:]
        summary["runs"].append(rec)
        print(json.dumps(rec), flush=True)
        f = OUT / (tag + ".json")
        return json.loads(f.read_text()) if p.returncode == 0 and f.exists() else None

    # sensitivity control first, so a long run cannot crowd it out
    for arm in inject_arms:
        res = run(arm, f"inject.{arm}", ["--inject=1", f"--launches={args.inject_launches}"])
        summary.setdefault("inject", {})[arm] = res["inject"] if res is not None else None

    for r in range(args.rounds):
        order = arms[r % len(arms):] + arms[:r % len(arms)]   # rotate so no arm always runs first
        for arm in order:
            if time.time() - t0 > args.budget_s:
                break
            n = args.launches_persistent if arm.endswith("_persistent") and args.launches_persistent else args.launches
            res = run(arm, f"{arm}.r{r}", [f"--launches={n}"])
            if res is None:
                continue
            s = summary["arms"].setdefault(arm, {"runs": 0, "main": {}, "warmup": {}, "hashes": {},
                                                 "ms_per_launch": [], "verify": []})
            s["runs"] += 1
            s["max_distinct_hashes_in_a_run"] = max(s.get("max_distinct_hashes_in_a_run", 0), res["distinct_hashes"])
            s["main"] = add(s["main"], res["main"])
            s["warmup"] = add(s["warmup"], res["warmup_result"])
            for h, n in res["top_hashes"]:
                s["hashes"][h] = s["hashes"].get(h, 0) + n
            s["ms_per_launch"].append(res["ms_per_launch"]["mean"])
            s["verify"].append([res["verify_first"], res["verify_last"]])
            for k in ("empty_ctas_per_launch", "empty_stage0_regions_per_launch", "grid", "smem_bytes", "sm_count"):
                s[k] = res[k]
            s["stage0_handoffs"] = s["main"]["launches"] * res["empty_stage0_regions_per_launch"]
        if time.time() - t0 > args.budget_s:
            break

    # gates
    gates = {}
    for arm, s in summary["arms"].items():
        gates[f"{arm}: verify all pass"] = all(v == 1 for pair in s["verify"] for v in pair)
        gates[f"{arm}: distinct output hashes"] = max(len(s["hashes"]), s["max_distinct_hashes_in_a_run"])
    for base in ("", "_persistent"):
        n, f = summary["arms"].get("none" + base), summary["arms"].get("fenced" + base)
        if n and f:
            top = lambda s: max(s["hashes"].items(), key=lambda kv: kv[1])[0]
            gates[f"none{base} == fenced{base} (modal output hash)"] = top(n) == top(f)
    for arm, inj in summary.get("inject", {}).items():
        gates[f"inject {arm} detected / injected"] = f"{inj['detected']} / {inj['injected']}" if inj else "FAILED TO RUN"
    summary["gates"] = gates
    summary["elapsed_s"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"gates": gates, "arms": {a: {"main": s["main"], "stage0_handoffs": s["stage0_handoffs"],
                                                   "ms": s["ms_per_launch"]} for a, s in summary["arms"].items()}},
                     indent=1))


if __name__ == "__main__":
    sys.exit(main())
