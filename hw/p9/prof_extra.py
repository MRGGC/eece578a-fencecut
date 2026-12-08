#!/usr/bin/env python3
"""P9 profiling-copy bundle (personal/p9-plan.md D9): P7's GEMM profiling copies at the shapes P7
never profiled. Light (copies, xz; no compile): it reuses the -DFENCECUT_PROF builds of
build/hw_p7prof/ (verified by `hw.p7.gemm verify`, p7_verify.json ok) and P7's own part builder,
worker and assembler, imported, unchanged. Never submits.

    .venv/bin/python -m hw.p9.prof_extra bundle     # -> build/jobs/p9/p9-prof-h100/ (+ .manifest.json, .build.json)
    .venv/bin/python -m hw.p9.prof_extra dry        # the assembled bundle's parts in --dry mode

Points (README section 5 `models` with count null or closed-form only):
    coop_c1      8192x8192x64                 (closed forms for shipped/or/por only; rd, oa null)
    pingpong_c1  8192x4096x64, 8192x8192x64   (all null)

Per point, exactly as P7 round 1 / the follow-up: the uninstrumented original (the same
-DFENCECUT_PROF build without counters) first, then the profiling copy `prof`, each
`BIN M N K 2 1 1` (2 iterations: 3 launches read, the varying slots; seed 1); a case passes when
both are exact, d_hash equal and the original's counters all zero (hw/ptxswap/worker.py
run_profiles). One part per kernel (the worker runs every profile at every shape of its part):
    gemm_p9prof_coop_h100  coop_c1     at 8192x8192x64
    gemm_p9prof_pp_h100    pingpong_c1 at 8192x4096x64, 8192x8192x64
run.py = hw/p7/fu_gemm_run.py with plan "profile_root": "p9-prof", so profiles are written to
OUT/p9-prof/cutlass/<stem>/h100.<shape>.json (<stem> = gemm_sm90_<k>.sm_90a, no label), in P7's
format, and can never be mistaken for P7's. The MAP.json used is shipped under maps/<stem>/ and is
byte-identical to results/p7-profiles/cutlass/<stem>/MAP.json (the map verified with the build).

Gates (refuses otherwise): the part builder's own (p7_verify ok, binaries unchanged since verify,
map = the verified map, worker --dry); here, in addition: the binaries are round 1's
(build/jobs/p7r1_h100/gemm_prof_h100/plan.json), worker.py is hw/ptxswap/worker.py byte for byte,
run.py is hw/p7/fu_gemm_run.py, the plan's shapes/root/name_arch are the ones above, and the job
timeout is <= 240 s.

The part dirs are built in a temporary directory (P7's builder writes PARTS/<name>); the bundle
holds byte-identical copies of them (assemble_bundle checks every sha256).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

F = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F))

PROFILE_ROOT = "p9-prof"
BUNDLE = "p9/p9-prof-h100"               # build/jobs/<BUNDLE>
BUNDLE_DIR = F / "build/jobs" / BUNDLE
MAX_JOB_TIMEOUT_S = 240
POINTS = {"coop_c1": ["8192x8192x64"], "pingpong_c1": ["8192x4096x64", "8192x8192x64"]}
PART_NAMES = {"coop_c1": "gemm_p9prof_coop_h100", "pingpong_c1": "gemm_p9prof_pp_h100"}
R1_PLAN = F / "build/jobs/p7r1_h100/gemm_prof_h100/plan.json"
NOTE = "P9 D9: P7 GEMM profiling copies at unprofiled shapes (coop_c1 8192x8192x64; pingpong_c1 8192x4096x64, 8192x8192x64)"


def log(msg: str) -> None:
    print(f"[p9.prof_extra] {msg}", file=sys.stderr, flush=True)


def rel(p) -> str:
    return str(pathlib.Path(p).resolve().relative_to(F))


def namespace(cfg: str) -> argparse.Namespace:
    """P7's build_gemm arguments: the round-1 profiling copy only, at the P9 shapes, profiles to p9-prof."""
    from hw.p7 import build as b7
    return argparse.Namespace(
        gpu="h100", name=PART_NAMES[cfg], configs=[cfg], at_fences=None, bitexact=None, seeds=[1, 2, 3],
        timeout=None, with_prof=True, prof_label=None, shapes=POINTS[cfg], profile_root=PROFILE_ROOT,
        inst_root=b7.INST_ROOT, map_root=b7.MAP_ROOT)


def check_part(d: pathlib.Path, cfg: str) -> dict:
    """The extra gates of the module docstring on one built part."""
    from hw.p7 import build as b7
    from hw.p7 import gemm as g7
    from hw.ptxswap import core
    from hw.ptxswap.kernels import Kernel
    plan = json.loads((d / "plan.json").read_text())
    k = Kernel(cfg, g7.TAG)
    stem = g7.stem(k)
    ver = json.loads((k.build / "p7_verify.json").read_text())
    r1 = json.loads(R1_PLAN.read_text())["binaries"]
    problems = []
    if plan.get("profile_root") != PROFILE_ROOT:
        problems.append(f"profile_root {plan.get('profile_root')!r}")
    if plan["profile_shapes"] != b7.gemm_shapes(POINTS[cfg]):
        problems.append(f"profile_shapes {plan['profile_shapes']}")
    if plan["gemms"] or plan["examples"]:
        problems.append("the part runs more than profiles")
    if [(p["config"], p["variant"], p["name_arch"], p["compare_with"]) for p in plan["profiles"]] != \
            [(cfg, "prof", stem, "original")]:
        problems.append(f"profiles {plan['profiles']}")
    for p in plan["profiles"]:
        mp = b7.map_root_map(b7.MAP_ROOT, stem)
        if not (p["map_sha256"] == core.sha256(mp) == core.sha256(d / p["map"])
                == ver["variants"]["prof"]["map"]["sha256"]):
            problems.append(f"map {p['map']} is not the verified {rel(mp)}")
    if set(plan["binaries"]) != {f"bin/{cfg}__original", f"bin/{cfg}__prof"}:
        problems.append(f"binaries {sorted(plan['binaries'])}")
    for arc, h in plan["binaries"].items():
        if r1.get(arc) != h:
            problems.append(f"{arc} is not round 1's binary")
    if core.sha256(d / "worker.py") != core.sha256(F / "hw/ptxswap/worker.py"):
        problems.append("worker.py differs from hw/ptxswap/worker.py")
    if core.sha256(d / "run.py") != core.sha256(F / "hw/p7/fu_gemm_run.py"):
        problems.append("run.py differs from hw/p7/fu_gemm_run.py")
    if core.sha256(d / "profjson.py") != core.sha256(F / "hw/p7/profjson.py"):
        problems.append("profjson.py differs from hw/p7/profjson.py")
    if problems:
        raise SystemExit(f"refused: {d.name}: " + "; ".join(problems))
    log(f"{d.name}: plan ok ({cfg} at {', '.join(POINTS[cfg])}; binaries = round 1's; map {stem} verified)")
    return {"config": cfg, "stem": stem, "shapes": POINTS[cfg], "binaries": plan["binaries"],
            "map": f"results/p7-profiles/cutlass/{stem}/MAP.json",
            "map_sha256": plan["profiles"][0]["map_sha256"],
            "profiles_expected": [f"{PROFILE_ROOT}/cutlass/{stem}/h100.{s}.json" for s in POINTS[cfg]]}


def strip_pycache(d: pathlib.Path) -> None:
    for pc in list(d.rglob("__pycache__")):
        shutil.rmtree(pc)


def cmd_bundle(_args) -> int:
    from hw import assemble_bundle as ab
    from hw.p7 import build as b7
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    out: dict = {"bundle": rel(BUNDLE_DIR) if BUNDLE_DIR.exists() else f"build/jobs/{BUNDLE}",
                 "profile_root": PROFILE_ROOT, "parts": {}}
    with tempfile.TemporaryDirectory(prefix="p9prof_parts_") as tmp:
        parts_dir = pathlib.Path(tmp)
        saved = b7.PARTS
        b7.PARTS = parts_dir
        try:
            for cfg in POINTS:
                rep = b7.build_gemm(namespace(cfg))
                d = parts_dir / PART_NAMES[cfg]
                strip_pycache(d)
                out["parts"][PART_NAMES[cfg]] = {"build": {k: v for k, v in rep.items() if k != "part"},
                                                 **check_part(d, cfg)}
        finally:
            b7.PARTS = saved
        ab.PARTS = parts_dir
        rc = ab.main(["--gpu", "h100", "--name", BUNDLE, "--parts", *PART_NAMES.values(), "--note", NOTE])
        if rc:
            raise SystemExit("refused: assemble_bundle failed")
    strip_pycache(BUNDLE_DIR)
    man = json.loads((F / f"build/jobs/{BUNDLE}.manifest.json").read_text())
    if man["job_timeout_s"] > MAX_JOB_TIMEOUT_S:
        raise SystemExit(f"refused: job timeout {man['job_timeout_s']} s > {MAX_JOB_TIMEOUT_S} s")
    out.update(job_timeout_s=man["job_timeout_s"], worst_case_usd=man["worst_case_usd"],
               tar_gz_bytes=man["tar_gz_bytes"], manifest=f"build/jobs/{BUNDLE}.manifest.json",
               command=(f"python3 runpod/client.py run --gpu h100 --bundle build/jobs/{BUNDLE} "
                        f"--timeout {man['job_timeout_s']} --max-wait 900 --note '{NOTE}' "
                        f"-- python3 run_all.py --out out"))
    out["dry"] = dry()
    (F / f"build/jobs/{BUNDLE}.build.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("job_timeout_s", "worst_case_usd", "tar_gz_bytes", "dry")}, indent=1))
    print(f"client command (coordinator, from {F}):\n  {out['command']}")
    return 0


def dry() -> dict:
    """Each part of the ASSEMBLED bundle in P7's --dry mode (run.py --out TMP --dry: unpack the
    binaries, check every sha256, the plan and the maps), with the bundle's file manifest re-checked."""
    from hw import assemble_bundle as ab
    man = json.loads((F / f"build/jobs/{BUNDLE}.manifest.json").read_text())
    bad = [f for f, h in man["files"].items() if ab.sha256(BUNDLE_DIR / f) != h]
    res: dict = {"bundle_sha256_ok": not bad, "parts": {}}
    for name in PART_NAMES.values():
        with tempfile.TemporaryDirectory(prefix="p9prof_dry_") as tmp:
            r = subprocess.run([sys.executable, "run.py", "--out", tmp, "--dry"], cwd=BUNDLE_DIR / name,
                               capture_output=True, text=True, timeout=300,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            outs = {p.name: json.loads(p.read_text()) for p in pathlib.Path(tmp).glob("*.json")}
        res["parts"][name] = {"rc": r.returncode, **{k: v for o in outs.values() for k, v in o.items()}}
    strip_pycache(BUNDLE_DIR)
    res["ok"] = res["bundle_sha256_ok"] and all(p["rc"] == 0 and p.get("ok") for p in res["parts"].values())
    if not res["ok"]:
        raise SystemExit(f"refused: dry run failed: {json.dumps(res, indent=1)}")
    return res


def cmd_dry(_args) -> int:
    print(json.dumps(dry(), indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("bundle", "dry"))
    args = ap.parse_args(argv)
    return {"bundle": cmd_bundle, "dry": cmd_dry}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
