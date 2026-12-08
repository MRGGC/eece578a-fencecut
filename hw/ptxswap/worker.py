#!/usr/bin/env python3
"""P6 worker for one CUTLASS part (stdlib only; copied as run.py into build/jobs/p6_parts/cutlass_<gpu>/).

    python3 run.py --out OUT            # cwd = this part's dir; writes OUT/<name>.json

The part dir holds plan.json (what to run) and bins.tar.xz (every binary; its sha256s are in
plan.json and are checked after unpacking). Each binary is one host program built from a CUTLASS
source whose device code differs between variants only where fencecut (or the stripped probe) edited
the PTX (hw/ptxswap/kit.py: the A/A swap reproduces the original binary byte for byte).

GEMMs (corpus/src/cutlass_gemm.cu): per config, shape and seed, the order is
original, original, then each variant (interleaved). A run prints one JSON line: `ok` (every
compared D equals the exact reference, bit for bit), `d_hash` (FNV-1a of D's bits), per-iteration
mismatches. A case passes when the variant's run is ok and its d_hash equals the original's.
Determinism: the two original runs must give the same d_hash. Self-test: seeds 1 and 2 must give
different d_hash (else the bitwise comparison would be vacuous). `stripped` is the sensitivity probe:
its mismatches are findings, recorded in `probe`, not failures (plan.json's per-GEMM "probes" lists
the probe arms; the P6 follow-up adds acqrel and or_acqrel). When the GEMM's JSON line says where D
is wrong (tiles, wrong_tiles, check_wrong_tiles, wrong_samples), the case keeps those fields.

Examples (CUTLASS ex49/52/55/71/77): every run must exit 0 and print its own verification line
(e.g. "Disposition: Passed") the expected number of times, with no failure line.

P7 profile mode (plan.json "profiles", "profile_shapes", "profile_seed", "gpu"): see run_profiles. The
part ships profjson.py and maps/<name_arch>/MAP.json next to run.py; profile JSONs are written to
OUT/p7-profiles/... and listed in OUT/<name>.json "profiles"; their cases join "cases".

Exit status: 0 even when a case fails (the result is in OUT/<name>.json); 1 only on a harness error.
Times are recorded, not claimed (clocks are not locked).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import time

HERE = pathlib.Path(__file__).resolve().parent
T0 = time.time()


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text(x) -> str:
    return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")


def gpu_uuid() -> dict:
    out: dict = {}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.max.sm",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        name, uuid, driver, clk, maxclk = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        out.update(name=name, uuid=uuid, driver=driver, clocks_sm=clk, clocks_max_sm=maxclk, via="nvidia-smi")
    except Exception as e:  # noqa: BLE001  (no nvidia-smi: the driver API)
        out["nvidia_smi_error"] = repr(e)
        try:
            cu = ctypes.CDLL("libcuda.so.1")
            assert cu.cuInit(0) == 0
            dev = ctypes.c_int()
            assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
            buf = (ctypes.c_ubyte * 16)()
            fn = getattr(cu, "cuDeviceGetUuid_v2", None) or cu.cuDeviceGetUuid
            assert fn(buf, dev) == 0
            b = bytes(buf).hex()
            out["uuid"] = f"GPU-{b[:8]}-{b[8:12]}-{b[12:16]}-{b[16:20]}-{b[20:]}"
            out["via"] = "cuDeviceGetUuid"
        except Exception as e2:  # noqa: BLE001
            out["driver_error"] = repr(e2)
    return out


def run(cmd: list[str], timeout: float, env: dict | None = None) -> dict:
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=None if env is None else {**os.environ, **env})
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", text(e.stdout), text(e.stderr)
    except Exception as e:  # noqa: BLE001
        rc, so, se = "exception", "", repr(e)
    return {"rc": rc, "stdout": so, "stderr": se, "wall_s": round(time.time() - t, 2)}


def last_json(stdout: str):
    for line in reversed(stdout.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return None


class Budget:
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.skipped = 0

    def ok(self) -> bool:
        if time.time() - T0 > self.seconds:
            self.skipped += 1
            return False
        return True


# ---------------------------------------------------------------------------------- GEMMs

# fields of the GEMM's JSON line that say where D is wrong (absent from older builds): copied into the case
WRONG_KEYS = ("tile_m", "tile_n", "tiles", "wrong_tiles", "check_wrong_tiles", "wrong_samples")

def gemm_run(binary: pathlib.Path, shape: list[int], seed: int, timeout: float, env: dict | None = None) -> dict:
    m, n, k, iters = shape
    r = run([str(binary), str(m), str(n), str(k), str(iters), str(seed), "1"], timeout, env)
    js = last_json(r["stdout"])
    r["json"] = js
    r["ok"] = r["rc"] == 0 and isinstance(js, dict) and js.get("ok") is True and js.get("mismatches") == 0 \
        and js.get("iter_mismatches_total") == 0 and js.get("iter_hash_differs") == 0
    if r["ok"]:
        r["stdout"] = ""
    r["stdout"], r["stderr"] = r["stdout"][-600:], r["stderr"][-600:]
    return r


def run_gemms(plan: dict, bins: pathlib.Path, budget: Budget, log) -> tuple[list, list, dict]:
    cases, probes, checks = [], [], {"determinism": [], "self_test": [], "harness": []}
    shapes, seeds, timeout = plan["gemm_shapes"], plan["seeds"], plan.get("gemm_timeout_s", 40)
    for g in plan["gemms"]:
        cfg = g["config"]
        hashes: dict = {}
        for shape in shapes:
            for seed in seeds:
                order = ["original", "original"] + g["variants"]
                runs = []
                for i, v in enumerate(order):
                    if not budget.ok():
                        continue
                    r = gemm_run(bins / f"{cfg}__{v}", shape, seed, timeout)
                    r.update(variant=v, rep=i if v == "original" else 0)
                    runs.append(r)
                    js = r["json"] or {}
                    log({"gemm": cfg, "shape": shape, "seed": seed, "variant": v, "rc": r["rc"], "ok": r["ok"],
                         "d_hash": js.get("d_hash"), "ms": js.get("ms_per_gemm"), "wall_s": r["wall_s"],
                         **({"wrong_tiles": js["wrong_tiles"]} if js.get("wrong_tiles") else {})})
                orig = [r for r in runs if r["variant"] == "original"]
                if len(orig) < 2 or not all(r["ok"] for r in orig):
                    checks["harness"].append({"gemm": cfg, "shape": shape, "seed": seed,
                                              "why": "an original run failed or was skipped",
                                              "runs": [{k: r[k] for k in ("rc", "json", "stderr")} for r in orig]})
                    ref = None
                else:
                    ref = orig[0]["json"]["d_hash"]
                    same = orig[1]["json"]["d_hash"] == ref
                    checks["determinism"].append({"gemm": cfg, "shape": shape, "seed": seed, "ok": same,
                                                  "d_hash": [r["json"]["d_hash"] for r in orig]})
                    hashes[(tuple(shape), seed)] = ref
                for r in runs:
                    if r["variant"] == "original":
                        continue
                    js = r["json"] or {}
                    c = {"kernel": cfg, "variant": r["variant"], "shape": shape, "seed": seed, "rc": r["rc"],
                         "exact_ok": r["ok"], "d_hash": js.get("d_hash"), "original_d_hash": ref,
                         "bitwise_equal_original": ref is not None and js.get("d_hash") == ref,
                         "mismatches": js.get("mismatches"), "iter_mismatches": js.get("iter_mismatches"),
                         "ms_per_gemm": js.get("ms_per_gemm"), "wall_s": r["wall_s"],
                         "original_ms_per_gemm": [o["json"].get("ms_per_gemm") for o in orig if o["json"]]}
                    for key in WRONG_KEYS:     # where D is wrong (cutlass_gemm.cu builds that record it)
                        if key in js:
                            c[key] = js[key]
                    c["pass"] = c["exact_ok"] and c["bitwise_equal_original"]
                    if not c["pass"]:
                        c["stdout_tail"], c["stderr_tail"] = r["stdout"], r["stderr"]
                    (probes if r["variant"] in g.get("probes", []) else cases).append(c)
            # self-test: seeds 1 and 2 must give different outputs
            h1, h2 = hashes.get((tuple(shape), 1)), hashes.get((tuple(shape), 2))
            if h1 is not None and h2 is not None:
                checks["self_test"].append({"gemm": cfg, "shape": shape, "seed1": h1, "seed2": h2, "ok": h1 != h2})
    return cases, probes, checks


# ---------------------------------------------------------------------------------- P7 profiles

def run_profiles(plan: dict, bins: pathlib.Path, out: pathlib.Path, gpu: dict, budget: Budget, log) -> tuple[list, list]:
    """P7 profile mode (personal/p7-plan.md, Part 3). Per profile item (an instrumented binary built
    with -DFENCECUT_PROF, its MAP.json shipped under maps/) and shape: the uninstrumented `compare_with`
    binary (the same -DFENCECUT_PROF build without counters) runs first, then the instrumented one,
    both as `BIN M N K iters seed 1` with FENCECUT_PROF_OUT set. The driver zeroes the counter array
    before and reads it after every launch and writes the first launch's counts, the varying slots
    and its own exact check; here the record is completed (map_sha256, file, arch, gpu, gpu_uuid),
    validated against the map and written to out/p7-profiles/<suite>/<name_arch>/<gpu>.<shape>.json.
    A case passes when both runs are exact, their d_hash are equal (bitwise), the uninstrumented run's
    counters are all zero, and the record is well formed."""
    import profjson
    cases, written = [], []
    shapes, seed, timeout = plan["profile_shapes"], plan.get("profile_seed", 1), plan.get("gemm_timeout_s", 40)
    tmp = out / "prof_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for p in plan["profiles"]:
        cfg, v = p["config"], p["variant"]
        m = profjson.load_map(HERE / p["map"])
        for shape in shapes:
            if not budget.ok():
                continue
            sname = "x".join(str(x) for x in shape[:3])
            runs = {}
            for role, var in (("reference", p.get("compare_with", "original")), ("profile", v)):
                pout = tmp / f"{cfg}__{var}.{sname}.json"
                pout.unlink(missing_ok=True)
                r = gemm_run(bins / f"{cfg}__{var}", shape, seed, timeout, env={"FENCECUT_PROF_OUT": str(pout)})
                js = r["json"] or {}
                try:
                    r["prof"] = json.loads(pout.read_text()) if pout.exists() else None
                except ValueError as e:
                    r["prof"], r["prof_error"] = None, repr(e)
                runs[role] = r
                log({"profile": cfg, "variant": var, "shape": shape, "seed": seed, "rc": r["rc"], "ok": r["ok"],
                     "d_hash": js.get("d_hash"), "prof_launches": js.get("prof_launches"), "wall_s": r["wall_s"]})
            ref, prf = runs["reference"], runs["profile"]
            c = {"kind": "profile", "kernel": cfg, "variant": v, "shape": shape, "seed": seed, "rc": prf["rc"],
                 "exact_ok": prf["ok"], "reference_exact_ok": ref["ok"],
                 "d_hash": (prf["json"] or {}).get("d_hash"), "original_d_hash": (ref["json"] or {}).get("d_hash"),
                 "wall_s": prf["wall_s"]}
            c["bitwise_equal_original"] = ref["ok"] and c["d_hash"] is not None and c["d_hash"] == c["original_d_hash"]
            c["reference_counts_zero"] = bool(ref["prof"]) and not any(ref["prof"].get("counts") or [1])
            problems = []
            rec = prf["prof"]
            if rec is None:
                problems.append(f"the instrumented run wrote no profile ({prf.get('prof_error', 'no file')})")
            else:
                rec["check"].update(bitwise_equal_original=c["bitwise_equal_original"],
                                    original_d_hash=c["original_d_hash"],
                                    original_counts_zero=c["reference_counts_zero"])
                rec["check"]["ok"] = bool(rec["check"].get("ok")) and c["bitwise_equal_original"] and prf["ok"]
                rec = profjson.complete(rec, map_sha256=p["map_sha256"], file=p["file"], arch=p["arch"],
                                        gpu=gpu.get("name"), gpu_uuid=gpu.get("uuid"),
                                        harness={"runner": "hw/ptxswap/worker.py", "part": plan["name"], "config": cfg,
                                                 "variant": v, "binary_sha256": plan["binaries"].get(f"bin/{cfg}__{v}")})
                problems += profjson.validate(rec, capacity=m["capacity"], counters=m["counters"])
                if m["sha256"] != p["map_sha256"]:
                    problems.append("the shipped MAP.json does not match the plan's map_sha256")
                if rec["shape"]["name"] != sname:
                    problems.append(f"shape name {rec['shape']['name']} != {sname}")
                rel = profjson.rel_path(p.get("suite", "cutlass"), p["name_arch"], plan["gpu"], sname)
                profjson.write(out, rel, rec)
                written.append(rel)
                c.update(profile=rel, launches=rec["launches"], varying=rec["varying"], tiles=rec["tiles"],
                         check_ok=rec["check"]["ok"])
            c["problems"] = problems
            c["pass"] = (prf["ok"] and ref["ok"] and c["bitwise_equal_original"] and c["reference_counts_zero"]
                         and not problems and rec is not None and rec["check"]["ok"])
            if not c["pass"]:
                c["stdout_tail"], c["stderr_tail"] = prf["stdout"], prf["stderr"]
                c["reference_stdout_tail"] = ref["stdout"]
            cases.append(c)
    return cases, written


# ---------------------------------------------------------------------------------- examples

def run_examples(plan: dict, bins: pathlib.Path, budget: Budget, log) -> tuple[list, list]:
    cases, harness = [], []
    for ex in plan.get("examples", []):
        name = ex["kernel"]
        for spec in ex["runs"]:
            results = {}
            for v in ["original"] + ex["variants"]:
                if not budget.ok():
                    continue
                r = run([str(bins / f"{name}__{v}"), *spec["args"]], spec.get("timeout_s", 90))
                out = r["stdout"]
                good = len(re.findall(spec["ok_regex"], out, flags=re.M))
                bad = len(re.findall(spec["bad_regex"], out + r["stderr"], flags=re.M)) if spec.get("bad_regex") else 0
                passed = r["rc"] == 0 and bad == 0 and good == spec["ok_count"]
                results[v] = {"variant": v, "rc": r["rc"], "verified_lines": good, "failure_lines": bad,
                              "pass": passed, "wall_s": r["wall_s"]}
                if not passed:
                    results[v].update(stdout_tail=out[-1500:], stderr_tail=r["stderr"][-800:])
                log({"example": name, "run": spec["label"], "variant": v, "rc": r["rc"], "pass": passed,
                     "verified_lines": good, "wall_s": r["wall_s"]})
            o = results.get("original")
            if o is None or not o["pass"]:
                harness.append({"example": name, "run": spec["label"], "why": "the original did not pass",
                                "original": o})
            for v in ex["variants"]:
                if v in results:
                    cases.append({"kernel": name, "run": spec["label"], "args": spec["args"],
                                  "original_pass": bool(o and o["pass"]), **results[v]})
    return cases, harness


# ---------------------------------------------------------------------------------- main

def check_plan(plan: dict, root: pathlib.Path) -> list[str]:
    """Problems with plan.json against the unpacked binaries under root: every binary a GEMM, an
    example or a profile names is listed (with a sha256) and present; every profile's map is shipped
    with the plan's sha256 and has room for its counters."""
    bad = []
    for rel, h in plan["binaries"].items():
        p = root / rel
        if not p.is_file():
            bad.append(f"{rel}: missing")
        elif sha256(p) != h:
            bad.append(f"{rel}: sha256 differs")
    need = [f"bin/{g['config']}__{v}" for g in plan.get("gemms", []) for v in ["original"] + g["variants"]]
    need += [f"bin/{e['kernel']}__{v}" for e in plan.get("examples", []) for v in ["original"] + e["variants"]]
    for p in plan.get("profiles", []):
        need += [f"bin/{p['config']}__{p['variant']}", f"bin/{p['config']}__{p.get('compare_with', 'original')}"]
        mp = HERE / p["map"]
        if not mp.is_file():
            bad.append(f"{p['map']}: missing")
            continue
        raw = mp.read_bytes()
        if hashlib.sha256(raw).hexdigest() != p["map_sha256"]:
            bad.append(f"{p['map']}: sha256 differs from the plan")
        try:
            m = json.loads(raw)
            if max((c["i"] for c in m["counters"]), default=-1) >= m["capacity"]:
                bad.append(f"{p['map']}: more counters than slots")
            if m["file"] != p["file"]:
                bad.append(f"{p['map']}: file {m['file']} != plan {p['file']}")
        except (ValueError, KeyError, TypeError) as e:
            bad.append(f"{p['map']}: unreadable ({e!r})")
    if plan.get("profiles") and not plan.get("profile_shapes"):
        bad.append("profiles without profile_shapes")
    bad += [f"{n}: not in binaries" for n in dict.fromkeys(need) if n not in plan["binaries"]]
    return bad


def dry_run(plan: dict, out: pathlib.Path) -> int:
    """--dry: unpack bins.tar.xz into a temporary dir and check the plan (check_plan); write
    OUT/<name>.dry.json. Exit 0 when the part is consistent."""
    import tempfile
    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(HERE / plan["archive"], "r:xz") as tf:
            tf.extractall(tmp, filter="data")
        bad = check_plan(plan, pathlib.Path(tmp))
    runs = sum(len(plan.get("gemm_shapes", [])) * len(plan.get("seeds", [])) * (2 + len(g["variants"]))
               for g in plan.get("gemms", []))
    runs += 2 * len(plan.get("profiles", [])) * len(plan.get("profile_shapes", []))
    res = {"name": plan["name"], "dry": True, "ok": not bad, "problems": bad, "binaries": len(plan["binaries"]),
           "profiles": len(plan.get("profiles", [])), "gemm_runs": runs, "seconds": round(time.time() - t, 2)}
    (out / f"{plan['name']}.dry.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true",
                    help="self-test anywhere: unpack to a temporary dir, check every sha256 and the plan; run nothing")
    args = ap.parse_args()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((HERE / "plan.json").read_text())
    name = plan["name"]
    if args.dry:
        return dry_run(plan, out)
    res: dict = {"name": name, "ok": False, "cases": [], "gpu_uuid": None, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    stream = open(out / f"{name}.log.jsonl", "w")

    def log(row: dict) -> None:
        row["t"] = round(time.time() - T0, 1)
        stream.write(json.dumps(row) + "\n")
        stream.flush()
        print(json.dumps(row), flush=True)

    try:
        g = gpu_uuid()
        res["gpu"], res["gpu_uuid"] = g, g.get("uuid")
        bins = HERE / "bin"
        if not bins.exists():
            with tarfile.open(HERE / plan["archive"], "r:xz") as tf:
                tf.extractall(HERE, filter="data")
        bad = []
        for rel, h in plan["binaries"].items():
            p = HERE / rel
            if not p.is_file() or sha256(p) != h:
                bad.append(rel)
            else:
                p.chmod(p.stat().st_mode | 0o111)
        res["sha256_ok"] = not bad
        if not bad and plan.get("profiles"):      # P7: maps and plan consistency too
            bad = check_plan(plan, HERE)
        if bad:
            res["error"] = f"sha256 mismatch or missing: {bad}"
            (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
            return 1
        budget = Budget(plan["budget_s"])
        prof_cases, prof_written = [], []
        if plan.get("profiles"):          # P7: profiles first (they are the point of a P7 part)
            sys.path.insert(0, str(HERE))
            prof_cases, prof_written = run_profiles(plan, bins, out, g, budget, log)
            res["profiles"] = prof_written
        cases, probes, checks = run_gemms(plan, bins, budget, log) if plan.get("gemms") else ([], [], {
            "determinism": [], "self_test": [], "harness": []})
        ex_cases, ex_harness = run_examples(plan, bins, budget, log)
        res["cases"] = prof_cases + cases + ex_cases
        res["probe"] = probes
        res["checks"] = checks
        res["example_harness"] = ex_harness
        res["skipped_budget"] = budget.skipped
        fails = [c for c in res["cases"] if not c["pass"]]
        det = [d for d in checks["determinism"] if not d["ok"]]
        selftest = [s for s in checks["self_test"] if not s["ok"]]
        res["summary"] = {
            "cases": len(res["cases"]), "failed": len(fails), "determinism_failed": len(det),
            "self_test_failed": len(selftest), "self_test_checked": len(checks["self_test"]),
            "harness_problems": len(checks["harness"]) + len(ex_harness), "skipped_budget": budget.skipped,
            "probe_runs": len(probes), "probe_mismatching": sum(not p["pass"] for p in probes),
            "profiles": len(prof_written), "profile_cases_failed": sum(not c["pass"] for c in prof_cases),
            "elapsed_s": round(time.time() - T0, 1)}
        res["ok"] = (not fails and not det and not selftest and not checks["harness"] and not ex_harness
                     and budget.skipped == 0 and bool(res["cases"]))
        res["note"] = ("ms recorded, not claimed (clocks not locked). probe = the stripped arm: a mismatch "
                       "there is a finding, not a failure.")
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({"fatal": repr(e)}), flush=True)
        return 1
    finally:
        stream.close()
    (out / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"name": name, "ok": res["ok"], **res["summary"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
