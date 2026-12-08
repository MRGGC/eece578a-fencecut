#!/usr/bin/env python3
"""Worker-side driver of the P11 C4 (FlashInfer NVFP4 MSA decode) stress job. Stdlib only.

    python3 run.py --out out [--profile pilot|main] [--budget-s S] [--seed N] [--dry] [--no-verify]
                   [--rounds R] [--calls-pinned N] [--calls-general N] [--arms a,b] [--shapes x,y]

1. Checks bundle.sha256 (every file of the bundle but itself); exit 2 on any mismatch.
2. Smoke phase (<= 20 s): one process per arm, every shape of that arm, a few hundred calls each,
   one injected control per shape. Gates: status ok, routing (family, split) as the manifest says,
   golden check passed, every injected control caught, the 3 reference calls agree.
3. Main phase (only if the smoke passed): seeded rounds; each round runs every (arm, shape) once,
   shapes in a seeded order and the two arms of a pair (pos/pos_fixed, none/patched) back to back
   in a seeded order. Each component is one subprocess with a wall cap; the exe also stops itself
   at its --wall-s. No component starts once --budget-s of main phase has passed. The per-shape call
   targets are scaled down to fit the budget, using the smoke phase's measured time per call.
out/result.json is rewritten atomically after every component; out/c/<k>.json are the raw
per-process records (the exe's own incremental JSON).

--dry: the laptop mode. The exes are run with --dry (launch recorded, not issued; a stand-in output
with rare simulated flips), so everything but the kernel itself is exercised.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
SMOKE_S = 20.0


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_bundle() -> tuple[bool, str, list[str]]:
    lst = HERE / "bundle.sha256"
    if not lst.exists():
        return False, "", ["bundle.sha256 missing"]
    bad = []
    listed = set()
    for line in lst.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        listed.add(name)
        p = HERE / name
        if not p.is_file() or sha256(p) != digest:
            bad.append(name)
    for p in HERE.rglob("*"):
        rel = str(p.relative_to(HERE))
        if p.is_file() and rel != "bundle.sha256" and not rel.startswith(("out/", "out")) \
                and "__pycache__" not in p.parts and rel not in listed:
            bad.append("unlisted: " + rel)
    return not bad, sha256(lst), bad


def gpu() -> dict:
    try:
        line = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm,"
                               "temperature.gpu,power.draw", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
        f = [x.strip() for x in line.splitlines()[0].split(",")]
        return {"name": f[0], "uuid": f[1], "driver": f[2], "clocks_sm": f[3], "clocks_max_sm": f[4],
                "temperature": f[5], "power": f[6]}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


class Job:
    def __init__(self, args, manifest: dict):
        self.args = args
        self.m = manifest
        self.out = pathlib.Path(args.out).resolve()
        (self.out / "c").mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.k = 0
        self.res = {"tool": "p11-flashinfer run.py", "dry": args.dry, "status": "running", "phase": "smoke",
                    "args": vars(args), "gpu": gpu(), "bundle_sha256": "", "manifest_sha256": "",
                    "components": [], "summary": {}, "gates": {}, "cross": {}, "elapsed_s": 0.0}

    # ---- bookkeeping
    def write(self):
        self.res["elapsed_s"] = round(time.time() - self.t0, 2)
        self.res["summary"] = self.summarize()
        tmp = self.out / "result.json.tmp"
        tmp.write_text(json.dumps(self.res, indent=1))
        os.replace(tmp, self.out / "result.json")

    def binary(self, arm: str) -> pathlib.Path:
        return HERE / self.m["binaries"][self.m["arms"][arm]["binary"]]["path"]

    def component(self, phase: str, arm: str, shapes: list[tuple[str, int, int]], wall_s: float,
                  inject: int, maxcap: int) -> dict:
        """One subprocess: arm's binary on the given (shape, calls, cseed) list."""
        self.k += 1
        jpath = self.out / "c" / f"{self.k:03d}.{phase}.{arm}.json"
        cmd = [str(self.binary(arm)), "--arm", arm, "--json", str(jpath), "--wall-s", f"{wall_s:.1f}",
               "--inject", str(inject), "--maxcap", str(maxcap), "--chunk", str(self.args.chunk)]
        if self.args.dry:
            cmd += ["--dry", "--dry-flip-ppm", str(self.args.dry_flip_ppm)]
        for name, calls, cseed in shapes:
            s = self.m["shapes"][name]
            cmd += ["--shape", ",".join(f"{k}={v}" for k, v in (
                ("name", name), ("batch", s["batch"]), ("seq", s["seq"]), ("topk", s["topk"]),
                ("max_blocks", s["max_blocks"]), ("qo_heads", s["qo_heads"]), ("kv_heads", s["kv_heads"]),
                ("family", s["family"]), ("split", s["split"]), ("calls", calls), ("seed", s["seed"]),
                ("cseed", cseed)))]
        start = time.time()
        rec = {"k": self.k, "phase": phase, "arm": arm, "shapes": [x[0] for x in shapes],
               "calls": [x[1] for x in shapes], "wall_s": round(wall_s, 1), "json": str(jpath.relative_to(self.out))}
        timeout = wall_s + self.m["limits"]["grace_s"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            rec["rc"] = p.returncode
            rec["status"] = "ok" if p.returncode == 0 else "error"
            if p.stderr.strip():
                rec["stderr_tail"] = p.stderr[-1500:]
        except subprocess.TimeoutExpired as e:
            rec["rc"] = None
            rec["status"] = "timeout"
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            rec["stderr_tail"] = err[-1500:]
        rec["elapsed_s"] = round(time.time() - start, 2)
        data = None
        if jpath.exists():
            try:
                data = json.loads(jpath.read_text())
            except json.JSONDecodeError:
                rec["status"] = rec["status"] + "+bad_json"
        rec["shape_status"] = {s["shape"]["name"]: s["status"] for s in (data or {}).get("shapes", [])}
        if data and data.get("device"):
            rec["device_uuid"] = data["device"].get("uuid")
        self.res["components"].append(rec)
        self.data.append((phase, arm, data))
        self.write()
        print(json.dumps({k: rec[k] for k in ("k", "phase", "arm", "shapes", "status", "elapsed_s", "shape_status")}),
              flush=True)
        return {"rec": rec, "data": data}

    # ---- aggregation
    def summarize(self) -> dict:
        agg: dict = {}
        for phase, arm, data in self.data:
            if not data:
                continue
            for s in data.get("shapes", []):
                name = s["shape"]["name"]
                a = agg.setdefault(phase, {}).setdefault(arm, {}).setdefault(name, {
                    "processes": 0, "calls": 0, "status": {}, "hashes": {}, "diff_calls_vs_reference": 0,
                    "sentinel_calls": 0, "control_injected": 0, "control_caught": 0, "control_exact": 0,
                    "routing_ok": True, "routing": None, "golden_pass": True, "golden_cosine_min": 1.0,
                    "golden_rel_fro_max": 0.0, "ref_two_agree": True, "ref_hashes": [], "ref_out_fnv": [],
                    "inputs": [], "diff_blocks": {}, "first_diffs": [], "captures": [],
                    "us_per_call": [], "entry_event_us_median": [], "setup_s": []})
                a["processes"] += 1
                a["calls"] += s["calls_done"]
                a["status"][s["status"]] = a["status"].get(s["status"], 0) + 1
                for h, n in s["hashes"].items():
                    a["hashes"][h] = a["hashes"].get(h, 0) + n
                a["diff_calls_vs_reference"] += s["diff_calls_vs_reference"]
                a["sentinel_calls"] += s["sentinel_calls"]
                c = s["control"]
                a["control_injected"] += c["injected"]
                a["control_caught"] += c["caught"]
                a["control_exact"] += c["exact"]
                a["routing_ok"] &= bool(s["routing"]["ok"])
                a["routing"] = s["routing"]
                if s["calls_done"] >= 3:
                    a["golden_pass"] &= bool(s["golden"]["pass"])
                    a["golden_cosine_min"] = min(a["golden_cosine_min"], s["golden"]["cosine"])
                    a["golden_rel_fro_max"] = max(a["golden_rel_fro_max"], s["golden"]["rel_fro"])
                    a["ref_two_agree"] &= bool(s["reference"]["two_agree"])
                    a["ref_hashes"].append(s["reference"]["hash"])
                    a["ref_out_fnv"].append(s["reference"]["out_fnv"])
                a["inputs"].append(s["inputs"]["pool_digest"] + "/" + s["inputs"]["q_digest"] + "/" +
                                   s["inputs"]["index_fnv"])
                for b, n in s["diff_blocks"].items():
                    a["diff_blocks"][b] = a["diff_blocks"].get(b, 0) + n
                a["first_diffs"].extend(dict(d, process_json=f"{phase}:{arm}") for d in s["first_diffs"]
                                        if len(a["first_diffs"]) < 50)
                a["captures"].extend(cp for cp in s["captures"] if len(a["captures"]) < 40)
                t = s["timing"]
                if t["us_per_call"]:
                    a["us_per_call"].append(round(t["us_per_call"], 2))
                if t["entry_event_us"]["n"]:
                    a["entry_event_us_median"].append(round(t["entry_event_us"]["median"], 2))
                a["setup_s"].append(round(t["setup_s"], 3))
        for phase in agg.values():
            for arm in phase.values():
                for a in arm.values():
                    hs = sorted(a["hashes"].items(), key=lambda kv: -kv[1])
                    a["modal_hash"] = hs[0][0] if hs else ""
                    a["modal_count"] = hs[0][1] if hs else 0
                    a["distinct_hashes"] = len(hs)
                    a["nonmodal_calls"] = sum(n for _, n in hs[1:])
                    a["hashes"] = dict(hs[:32])
                    a["ref_hashes"] = sorted(set(a["ref_hashes"]))
                    a["ref_out_fnv"] = sorted(set(a["ref_out_fnv"]))
                    a["inputs"] = sorted(set(a["inputs"]))
        return agg

    def cross(self) -> dict:
        """Cross-arm checks on the main (else smoke) phase: modal outputs and inputs per shape."""
        agg = self.res["summary"]
        out = {}
        for phase in ("main", "smoke"):
            if phase not in agg:
                continue
            for a, b in self.m["pairs"]:
                for name, s in self.m["shapes"].items():
                    if a in s["arms"] and b in s["arms"] and name in agg[phase].get(a, {}) \
                            and name in agg[phase].get(b, {}):
                        x, y = agg[phase][a][name], agg[phase][b][name]
                        out[f"{phase}:{name}:{a}~{b}"] = {
                            "modal_equal": x["modal_hash"] == y["modal_hash"] and x["modal_hash"] != "",
                            "ref_out_fnv_equal": x["ref_out_fnv"] == y["ref_out_fnv"],
                            "inputs_equal": x["inputs"] == y["inputs"] and len(x["inputs"]) == 1,
                        }
            break
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    ap.add_argument("--profile", default="pilot", help="pilot or main (manifest.json profiles)")
    ap.add_argument("--budget-s", type=float, help="main-phase time box (default: the profile's)")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--calls-pinned", type=int, help="target calls per pinned shape per arm (default: profile)")
    ap.add_argument("--calls-general", type=int, help="target calls per general shape per arm (default: profile)")
    ap.add_argument("--arms", default="", help="comma list (default: all)")
    ap.add_argument("--shapes", default="", help="comma list (default: all)")
    ap.add_argument("--seed", type=int, default=1, help="order of rounds and control positions")
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--dry", action="store_true", help="laptop dry run: no kernel launches")
    ap.add_argument("--dry-flip-ppm", type=int, default=2000, help="--dry only: simulated disagreement rate")
    ap.add_argument("--no-verify", action="store_true", help="skip bundle.sha256 (only with --dry)")
    args = ap.parse_args()

    manifest_path = HERE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    job = Job(args, manifest)
    job.data = []
    if args.no_verify and not args.dry:
        print("--no-verify is only allowed with --dry", file=sys.stderr)
        return 2
    if not args.no_verify:
        ok, bsha, bad = verify_bundle()
        job.res["bundle_sha256"] = bsha
        if not ok:
            job.res["status"] = "refused"
            job.res["bundle_mismatch"] = bad
            job.write()
            print("bundle.sha256 mismatch:", bad, file=sys.stderr)
            return 2
    job.res["manifest_sha256"] = sha256(manifest_path)
    prof = manifest["profiles"][args.profile]
    budget = args.budget_s if args.budget_s is not None else prof["budget_s"]
    rounds = args.rounds or prof["rounds"]
    target = {"pinned": args.calls_pinned or prof["calls"]["pinned"],
              "general": args.calls_general or prof["calls"]["general"]}
    arms = [a for a in (args.arms.split(",") if args.arms else manifest["arms"]) if a]
    shapes = [s for s in (args.shapes.split(",") if args.shapes else manifest["shapes"]) if s]
    job.res.update({"profile": args.profile, "budget_s": budget, "rounds": rounds, "target_calls": dict(target),
                    "arms": arms, "shapes": shapes})
    rnd = random.Random(args.seed)
    lim = manifest["limits"]

    def cseed() -> int:
        return rnd.randrange(1, 2 ** 62)

    # ---- smoke
    t_smoke = time.time()
    smoke_ok = True
    for arm in arms:
        mine = [s for s in shapes if arm in manifest["shapes"][s]["arms"]]
        if not mine:
            continue
        left = SMOKE_S - (time.time() - t_smoke)
        wall = max(3.0, min(lim["smoke_component_s"], left))
        r = job.component("smoke", arm, [(s, manifest["profiles"]["smoke"]["calls"], cseed()) for s in mine],
                          wall, inject=1, maxcap=4)
        d = r["data"]
        for s in (d or {}).get("shapes", []):
            exp = manifest["shapes"][s["shape"]["name"]]
            gate = {"status": s["status"] == "ok", "routing": s["routing"]["ok"] and
                    s["routing"]["family"] == exp["family"] and s["routing"]["cluster_x"] == exp["split"],
                    "golden": s["golden"]["pass"], "reference_agree": s["reference"]["two_agree"],
                    "control": s["control"]["injected"] >= 1 and s["control"]["caught"] == s["control"]["injected"],
                    "sentinel": s["reference"]["sentinel_halfwords"] == 0}
            job.res["gates"][f"smoke:{arm}:{s['shape']['name']}"] = gate
            smoke_ok &= all(gate.values())
        if not d or r["rec"]["status"] != "ok" or len((d or {}).get("shapes", [])) != len(mine):
            smoke_ok = False
            job.res["gates"][f"smoke:{arm}:process"] = r["rec"]["status"]
    job.res["smoke_s"] = round(time.time() - t_smoke, 2)
    job.res["smoke_ok"] = smoke_ok
    job.write()
    if not smoke_ok:
        job.res["status"] = "smoke_failed"
        job.res["cross"] = job.cross()
        job.write()
        print("smoke phase failed; no main phase", file=sys.stderr)
        return 1

    # ---- sizing from the smoke timings
    smoke = job.res["summary"].get("smoke", {})
    plan = []  # (arm, shape, calls_total, est_us_per_call, est_setup_s)
    for name in shapes:
        s = manifest["shapes"][name]
        for arm in arms:
            if arm not in s["arms"]:
                continue
            m = smoke.get(arm, {}).get(name, {})
            us = max(m.get("us_per_call") or [manifest["us_per_call_guess"][name]])
            setup = max(m.get("setup_s") or [1.0]) + lim["process_overhead_s"]
            plan.append([arm, name, target[s["family"]], us, setup])
    need = sum(c * us * 1e-6 + rounds * setup for _, _, c, us, setup in plan)
    usable = budget * lim["budget_fill"]
    overhead = sum(rounds * setup for *_, setup in plan)
    scale = 1.0
    if need > usable:
        scale = max(0.0, (usable - overhead) / max(1e-9, need - overhead))
    for p in plan:
        p[2] = max(lim["min_calls_per_process"] * rounds, int(p[2] * scale))
    job.res["sizing"] = {"need_s": round(need, 1), "usable_s": round(usable, 1), "scale": round(scale, 4),
                         "plan": [{"arm": a, "shape": n, "calls": c, "us_per_call": round(u, 2),
                                   "setup_s": round(st, 2)} for a, n, c, u, st in plan]}
    job.res["phase"] = "main"
    job.write()

    # ---- main: seeded rounds, pairs back to back
    t_main = time.time()
    by_shape: dict[str, list] = {}
    for p in plan:
        by_shape.setdefault(p[1], []).append(p)
    stopped = False
    for r in range(rounds):
        order = list(by_shape)
        rnd.shuffle(order)
        for name in order:
            group = list(by_shape[name])
            rnd.shuffle(group)
            for arm, _, calls, us, setup in group:
                left = budget - (time.time() - t_main)
                if left <= 0:
                    stopped = True
                    break
                n = max(lim["min_calls_per_process"], calls // rounds)
                est = n * us * 1e-6 + setup
                wall = min(est * lim["wall_factor"] + lim["wall_extra_s"], left + lim["wall_extra_s"])
                job.component("main", arm, [(name, n, cseed())], wall, inject=lim["inject_per_process"],
                              maxcap=lim["captures_per_process"])
            if stopped:
                break
        if stopped:
            break
    job.res["main_s"] = round(time.time() - t_main, 2)
    job.res["budget_exhausted"] = stopped
    job.res["cross"] = job.cross()
    bad = [c for c in job.res["components"] if c["status"] != "ok"]
    job.res["status"] = "ok" if not bad else "ok_with_component_errors"
    job.write()
    print(json.dumps({"status": job.res["status"], "elapsed_s": job.res["elapsed_s"], "cross": job.res["cross"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
