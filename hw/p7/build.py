#!/usr/bin/env python3
"""Build the P7 job parts (personal/p7-plan.md, Parts 3 and 6) and bundle them (light: ptxas on small
files under scripts/capped.sh, copies, xz; the GEMM binaries come from hw/p7/gemm.py). No submission.

Round 1 (profiles), per GPU (h100 | b200):

    .venv/bin/python -m hw.p7.build fig2 GPU        # build/jobs/p7_parts/fig2_<gpu>/
    .venv/bin/python -m hw.p7.build tilelang GPU    # build/jobs/p7_parts/tilelang_prof_<gpu>/
    .venv/bin/python -m hw.p7.build gemm GPU        # build/jobs/p7_parts/gemm_prof_<gpu>/
    .venv/bin/python -m hw.p7.build round1 GPU      # the three above
    .venv/bin/python -m hw.p7.build check PART_DIR  # the part's worker in --dry mode (files, plan, maps)
    .venv/bin/python -m hw.p7.build bundle GPU [--name p7r1_<gpu>] [--parts ...]
                                                    # hw/assemble_bundle.py over build/jobs/p7_parts/*_<gpu>
                                                    # (Agent D's Triton parts are collected too)

Inputs (defaults: the frozen paths of the plan's "Interfaces"; --inst-root / --map-root override them
for development): build/p7/inst/<suite>/<name>.<arch>.ptx and results/p7-profiles/<suite>/<name>.<arch>/MAP.json
from Agent A's instrumenter; our GEMMs from hw/p7/gemm.py (build/hw_p7prof/<kernel>/p7_verify.json ok).

Gates (the builder refuses a part otherwise): every instrumented PTX assembles with the producer's
ptxas flags; its MAP.json was made from the corpus PTX we ship as the original (MAP sha256) or, for a
GEMM, from the -DFENCECUT_PROF build's kept PTX; the map's counters fit its capacity; no function of the
instrumented cubin has fewer FENCE.VIEW.ASYNC than the original (provenance records the counts); part.json lists the sha256 of every
file; each part's worker passes its --dry self-test.

Each part: part.json {"name", "gpu", "timeout_s", "files"}, run.py (the worker: runner/fig2.py,
hw/tilelang/run.py or hw/ptxswap/worker.py), profjson.py, maps/..., plan.json or manifest.json. The
workers write OUT/p7-profiles/<suite>/<name>.<arch>/<gpu>.<shape>.json with gpu (device name),
gpu_uuid and map_sha256 (the sha256 of the shipped MAP.json bytes) filled in.

Round 2 (Part 6), per GPU, a part per kind with a new --name:
    fig2 GPU --name fig2_r2_<gpu> --variant NAME=PTX ... [--at-fences NAME=PTX:MAP ...] [--shapes NAME ...]
        placed outputs, run bit-exact (the exact checker) at the shapes; at-fences instrumented
        placements write profiles (measured fence counts) at the shapes; no round-1 profile
    tilelang GPU --name tilelang_r2_<gpu> --variant KERNEL:NAME=PTX ...
        the P6 protocol (original x2 + variants, seeds, bitwise), no profile
    gemm GPU --name gemm_r2_<gpu> --configs coop_c1 [--bitexact coop_c1:NAME ...] [--at-fences coop_c1:NAME=MAP ...]
             [--seeds 1 2 3] [--timeout S]
        variants swapped into the p7prof build by `hw.p7.gemm swap coop_c1 --only-extra --extra
        NAME=PTX[:MAP]` (placed outputs with the declaration; their at-fences copies) and verified;
        --bitexact: the P6 protocol (per shape and seed: original, original, then the variants;
        exact check and d_hash = original's) at the round-1 shapes; --at-fences: profiles (the
        uninstrumented original first: d_hash equal, counts zero) at the same shapes. --timeout
        lowers the part's timeout to fit a bundle (at least 2x expected + 30 s)

Follow-up (results/p7-prereg.md, Deviation 5), the same GEMM builds at new shapes:
    gemm GPU --name gemm_fu_<gpu> --configs coop_c1 --with-prof --prof-label prof
             --at-fences coop_c1:NAME=MAP ... --shapes 8192x4096x64 8192x8192x256 --profile-root p7-fu
        --with-prof: the round-1 profiling copy too (its name_arch gets ".<prof-label>" with
        --prof-label); --shapes: the profile shapes (MxNxK, 2 launches each); --profile-root: the
        profiles go to OUT/<root>/... (run.py = hw/p7/fu_gemm_run.py, which sets profjson.ROOT and runs
        the unchanged worker shipped as worker.py)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

F = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F))
sys.path.insert(0, str(F / "runner"))
sys.path.insert(0, str(F / "hw" / "tilelang"))

from fencecut import toolchain  # noqa: E402
from hw.ptxswap import core  # noqa: E402

PARTS = F / "build/jobs/p7_parts"
WORK = F / "build/p7/parts_work"
INST_ROOT = F / "build/p7/inst"
MAP_ROOT = F / "results/p7-profiles"
GPUS = {"h100": {"arch": "sm_90a", "cc": [9, 0]}, "b200": {"arch": "sm_100a", "cc": [10, 0]}}
TILELANG = {"h100": ["fa_fwd.sm_90a", "issue2634_dense.sm_90a"],
            "b200": ["fa_fwd.sm_100a", "fa_fwd_perf.sm_100a", "fa_fwd_causal.sm_100a"]}
GEMMS = {"h100": ["coop_c1", "coop_c2", "pingpong_c1"], "b200": ["sm100_1sm_c1", "sm100_2sm_c2"]}
# M N K iterations (plan Part 3): 256 tiles; 1024 tiles, small K; 512 tiles, partial; 128 tiles, one per CTA
GEMM_SHAPES = [[2048, 2048, 2048, 2], [4096, 4096, 64, 2], [2000, 3992, 1048, 2], [1024, 2048, 1024, 2]]
# seconds per GEMM run (process, context, reference, 3 launches), from the P6 logs: ~0.9 s H100, ~1.4 s B200
GEMM_RUN_S = {"h100": 1.0, "b200": 1.5}
PROFJSON = F / "hw/p7/profjson.py"
CAPPED_TOOL = "3G"


def log(msg: str) -> None:
    print(f"[p7.build] {msg}", file=sys.stderr, flush=True)


def rel(p: pathlib.Path) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(F)) if p.is_relative_to(F) else str(p)


def refuse(msg: str) -> None:
    raise SystemExit(f"refused: {msg}")


def corpus_meta(suite: str) -> dict:
    return json.loads((F / "corpus/out" / suite / "meta.json").read_text())["files"]


def ptxas_argv(suite: str, file: str) -> list[str]:
    """The producer's ptxas command (nvcc's ptxas step for the corpus command)."""
    return toolchain.nvcc_ptxas_step(corpus_meta(suite)[file]["cmd"])


def assemble(ptx: pathlib.Path, suite: str, file: str, arch: str, name: str) -> tuple[pathlib.Path, dict]:
    """ptx -> cubin with the producer's flags under a memory cap; (cubin, {registers, spills})."""
    res = toolchain.assemble(ptx.read_text(), arch, WORK / "asm" / suite / file, argv=ptxas_argv(suite, file),
                             cap=CAPPED_TOOL, name=name)
    if not res.ok:
        refuse(f"ptxas failed on {rel(ptx)}:\n{res.stderr[-1500:]}")
    return res.cubin, {"registers": res.registers, "spills": res.spills, "ptxas_s": res.seconds,
                       "warnings": [l for l in res.stderr.splitlines() if "arning" in l][:5]}


def fva_counts(cubin: pathlib.Path) -> dict[str, int]:
    return {f: sum("FENCE.VIEW.ASYNC" in s for s in sass) for f, sass in toolchain.sass_functions(cubin, cap=CAPPED_TOOL).items()}


def fewer_fences(base: dict[str, int], inst: dict[str, int]) -> bool:
    """A function of the instrumented cubin has fewer FENCE.VIEW.ASYNC than the original's (counters
    add no PTX fence; ptxas may duplicate a block holding one, so more is allowed and recorded)."""
    return any(inst.get(f, 0) < n for f, n in base.items())


def load_map(path: pathlib.Path) -> dict:
    if not path.exists():
        refuse(f"no MAP.json {rel(path)} (Agent A's instrumenter writes it)")
    raw = json.loads(path.read_bytes())
    n = max((c["i"] for c in raw["counters"]), default=-1) + 1
    if n > raw["capacity"]:
        refuse(f"{rel(path)}: {n} counters > capacity {raw['capacity']}")
    return {"raw": raw, "sha256": core.sha256(path), "counters": n, "capacity": raw["capacity"], "file": raw["file"],
            "symbol": raw.get("symbol", "__fencecut_prof")}


def instrumented(suite: str, name_arch: str, inst_root: pathlib.Path, map_root: pathlib.Path,
                 source_sha256: str | None) -> tuple[pathlib.Path, pathlib.Path, dict]:
    """(instrumented PTX, MAP.json, map info), with the gate: the map was made from `source_sha256`."""
    ptx = inst_root / suite / f"{name_arch}.ptx"
    mp = map_root / suite / name_arch / "MAP.json"
    if not ptx.exists():
        refuse(f"no instrumented PTX {rel(ptx)} (Agent A's instrumenter writes it)")
    m = load_map(mp)
    if source_sha256 is not None and m["raw"].get("sha256") != source_sha256:
        refuse(f"{rel(mp)} was made from another PTX (sha256 {str(m['raw'].get('sha256'))[:12]} != {source_sha256[:12]})")
    if m["symbol"] not in ptx.read_text():
        refuse(f"{rel(ptx)} does not use {m['symbol']}")
    return ptx, mp, m


def write_part(d: pathlib.Path, name: str, gpu: str, timeout_s: int, files: dict[str, pathlib.Path | bytes]) -> dict:
    """Write the part dir: every file of `files` ({relpath: source path or bytes}) and part.json."""
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for r, src in files.items():
        (d / r).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(src, (bytes, bytearray)):
            (d / r).write_bytes(src)
        else:
            shutil.copy2(src, d / r)
    part = {"name": name, "gpu": gpu, "timeout_s": timeout_s, "files": core.manifest(d, sorted(files))}
    (d / "part.json").write_text(json.dumps(part, indent=1) + "\n")
    return part


def dry_check(d: pathlib.Path) -> dict:
    """Run the part's worker with --dry in a temporary out dir (the self-test: files, plan, maps)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "run.py", "--out", tmp, "--dry"], cwd=d, capture_output=True, text=True,
                           timeout=300, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        outs = {p.name: json.loads(p.read_text()) for p in pathlib.Path(tmp).glob("*.json")}
    ok = r.returncode == 0 and all(o.get("ok", True) is not False for o in outs.values()) and bool(outs)
    if not ok:
        refuse(f"{rel(d)}: the --dry self-test failed (rc {r.returncode}):\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return {"rc": r.returncode, "results": list(outs)}


def size(d: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def report(d: pathlib.Path, part: dict, expected_s: float, extra: dict) -> dict:
    out = {"part": rel(d), "name": part["name"], "gpu": part["gpu"], "timeout_s": part["timeout_s"],
           "bytes": size(d), "files": len(part["files"]), "expected_runtime_s": round(expected_s, 1), **extra}
    (d.parent / f"{d.name}.build.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


def timeout_for(expected_s: float) -> int:
    """3x the expected runtime plus 30 s, at least 60 s, rounded up to 10 s."""
    t = max(60, int(3 * expected_s + 30))
    return -(-t // 10) * 10


# ---------------------------------------------------------------------------------- round-2 names

R2_INDEX = F / "build/p7/r2/index.json"


def placed_sha(ptx: str) -> str | None:
    """The placed output a PTX stands for: itself when it is under build/p7/outputs/, else the
    placed_sha256 that build/p7/r2/index.json (hw/p7/round2.py) records for it."""
    if ptx.startswith("build/p7/outputs/"):
        return core.sha256(F / ptx)
    if R2_INDEX.exists():
        for rows in json.loads(R2_INDEX.read_text()).values():
            for r in rows.values():
                if r.get("ptx") == ptx:
                    return r.get("placed_sha256")
    return None


def contents_of(provenance: dict) -> dict:
    """name -> {ptx, ptx_sha256, placed_sha256} for every variant and profile of a part."""
    return {n: {"ptx": p["ptx"], "ptx_sha256": p["ptx_sha256"], "placed_sha256": placed_sha(p["ptx"])}
            for n, p in provenance.items() if "ptx" in p}


# ---------------------------------------------------------------------------------- Figure 2

def shapes_by_name(names: list[str] | None) -> list[dict]:
    import fig2
    shapes = fig2.p7_shapes()
    if not names:
        return shapes
    known = {s["name"]: s for s in shapes}
    out = []
    for n in names:
        if n not in known:
            refuse(f"unknown Figure 2 shape {n}; known: {', '.join(known)}")
        out.append(known[n])
    return out


def build_fig2(args) -> dict:
    import fig2
    gpu, arch = args.gpu, GPUS[args.gpu]["arch"]
    name = args.name or f"fig2_{gpu}"
    shapes = shapes_by_name(args.shapes)
    files: dict = {"run.py": F / "runner/fig2.py", "runner/cuda.py": F / "runner/cuda.py", "runner/__init__.py": b"",
                   "profjson.py": PROFJSON}
    plan: dict = {"name": name, "gpu": gpu, "arch": arch, "launches": args.launches, "profiles": [], "variants": []}
    provenance: dict = {}
    origs = {}
    for placement in fig2.PLACEMENTS:     # the four compile-time placements: plain cubins
        file = f"fig2_{placement}.{arch}.ptx"
        cubin, info = assemble(F / "corpus/out/synthetic" / file, "synthetic", file, arch, f"{placement}")
        origs[placement] = cubin
        provenance[f"fig2_{placement}"] = {"ptx": f"corpus/out/synthetic/{file}",
                                           "ptx_sha256": core.sha256(F / "corpus/out/synthetic" / file), **info}
    profile_items = []
    if not args.no_profile:
        file = f"fig2_none.{arch}.ptx"
        ptx, mp, m = instrumented("synthetic", f"fig2_none.{arch}", args.inst_root, args.map_root,
                                  core.sha256(F / "corpus/out/synthetic" / file))
        profile_items.append(("fig2_none." + arch, ptx, mp, m, "none"))
    for item in args.at_fences or []:     # round 2: NAME=PTX:MAP (an at-fences instrumented placement)
        n, _, rest = item.partition("=")
        p, _, mpath = rest.partition(":")
        if not (n and p and mpath):
            refuse(f"bad --at-fences {item!r} (NAME=PTX:MAP)")
        m = load_map(pathlib.Path(mpath))
        profile_items.append((n, pathlib.Path(p), pathlib.Path(mpath), m, "none"))
    for label, ptx, mp, m, parent in profile_items:
        cubin, info = assemble(ptx, "synthetic", f"fig2_{parent}.{arch}.ptx", arch, f"prof_{label}")
        fa, fb = fva_counts(origs[parent]), fva_counts(cubin)
        if label.startswith("fig2_none.") and fewer_fences(fa, fb):
            refuse(f"{label}: the instrumented cubin lost a fence: {fb} vs {fa}")
        files[f"cubin/{label}.prof.cubin"] = cubin
        files[f"maps/{label}/MAP.json"] = mp
        plan["profiles"].append({"label": label, "suite": "synthetic", "name_arch": label,
                                 "cubin": f"cubin/{label}.prof.cubin", "map": f"maps/{label}/MAP.json",
                                 "map_sha256": m["sha256"], "file": m["file"], "symbol": m["symbol"],
                                 "shapes": shapes})
        provenance[label] = {"ptx": rel(ptx), "ptx_sha256": core.sha256(ptx), "map": rel(mp), "map_sha256": m["sha256"],
                             "counters": m["counters"], "capacity": m["capacity"], "fence_view_async": fb, **info}
    for placement in ([] if args.variant else fig2.PLACEMENTS):    # round 1: the four placements, controls
        files[f"cubin/fig2_{placement}.{arch}.cubin"] = origs[placement]
        plan["variants"].append({"label": f"fig2_{placement}", "cubin": f"cubin/fig2_{placement}.{arch}.cubin",
                                 "expect_exact": placement != "none", "launches": 1, "shapes": shapes})
    for item in args.variant or []:       # round 2: NAME=PTX (a placed output), bit-exact
        n, _, p = item.partition("=")
        if not (n and p):
            refuse(f"bad --variant {item!r} (NAME=PTX)")
        cubin, info = assemble(pathlib.Path(p), "synthetic", f"fig2_none.{arch}.ptx", arch, f"var_{n}")
        files[f"cubin/{n}.cubin"] = cubin
        plan["variants"].append({"label": n, "cubin": f"cubin/{n}.cubin", "expect_exact": True,
                                 "launches": args.variant_launches, "shapes": shapes})
        provenance[n] = {"ptx": rel(pathlib.Path(p)), "ptx_sha256": core.sha256(pathlib.Path(p)),
                         "fence_view_async": fva_counts(cubin), **info}
    if not plan["profiles"] and not plan["variants"]:
        refuse("nothing to run")
    shipped = {v["label"] for v in plan["variants"]} | {x["label"] for x in plan["profiles"]}
    plan["contents"] = {n: r for n, r in contents_of(provenance).items() if n in shipped}
    plan["budget_s"] = 0      # set below
    files["plan.json"] = b""
    files["provenance.json"] = json.dumps(provenance, indent=1).encode()
    # runtime: per shape one expectation (~1 s) + every launch (~0.05 s incl. 32 MB copy back) + module loads
    launches = sum(len(p["shapes"]) * args.launches for p in plan["profiles"]) + \
        sum(len(v["shapes"]) * v["launches"] for v in plan["variants"])
    n_shapes = len({s["name"] for g in plan["profiles"] + plan["variants"] for s in g["shapes"]})
    expected_s = 3 + 1.2 * n_shapes + 0.1 * launches
    timeout = timeout_for(expected_s)
    plan["budget_s"] = timeout - 15
    files["plan.json"] = json.dumps(plan, indent=1).encode()
    d = PARTS / name
    part = write_part(d, name, gpu, timeout, files)
    dry = dry_check(d)
    return report(d, part, expected_s, {"profiles": [p["label"] for p in plan["profiles"]],
                                        "variants": [v["label"] for v in plan["variants"]],
                                        "shapes": [s["name"] for s in shapes], "launches": launches, "dry": dry})


# ---------------------------------------------------------------------------------- TileLang

def build_tilelang(args) -> dict:
    import run as tlrun
    gpu, arch = args.gpu, GPUS[args.gpu]["arch"]
    name = args.name or f"tilelang_prof_{gpu}"
    p6 = json.loads((F / "build/p6/tilelang/cubins.json").read_text())
    kernels = args.kernels or TILELANG[gpu]
    files: dict = {"run.py": F / "hw/tilelang/run.py", "cudrv.py": F / "hw/tilelang/cudrv.py", "profjson.py": PROFJSON}
    manifest: dict = {"name": name, "gpu": gpu, "cc": GPUS[gpu]["cc"], "seeds": args.seeds, "rounds": args.rounds,
                      "note": "P7 TileLang part: profiles of instrumented kernels (behaviour gate: the P6 protocol)"
                      if not args.variant else "P7 round 2: TileLang variants, bitwise against the original",
                      "kernels": {}}
    variants_by_kernel: dict = {}
    for item in args.variant or []:      # KERNEL:NAME=PTX
        kn, _, rest = item.partition(":")
        v, _, p = rest.partition("=")
        if kn not in tlrun.SPECS or not v or not p:
            refuse(f"bad --variant {item!r} (KERNEL:NAME=PTX, KERNEL in {sorted(tlrun.SPECS)})")
        variants_by_kernel.setdefault(kn, {})[v] = pathlib.Path(p)
    if args.variant:
        kernels = list(variants_by_kernel)
    expected_s = 3.0
    for kn in kernels:
        if kn not in TILELANG[gpu]:
            refuse(f"{kn} is not a {gpu} TileLang kernel ({TILELANG[gpu]})")
        spec = tlrun.SPECS[kn]
        file = f"{kn}.ptx"
        src = F / "corpus/out/tilelang" / file
        orig = p6[kn]["original"]
        ocubin = F / orig["cubin"]
        if core.sha256(ocubin) != orig["cubin_sha256"] or core.sha256(src) != orig["ptx_sha256"]:
            refuse(f"{kn}: the P6 original cubin or the corpus PTX changed since P6")
        entry = {"gpu": gpu, "cc": GPUS[gpu]["cc"], "source_ptx": rel(src), "source_ptx_sha256": core.sha256(src),
                 "variants": {"original": {"cubin": f"cubin/{kn}.original.cubin", "cubin_sha256": orig["cubin_sha256"],
                                           "registers": orig["registers"], "fences_added": 0, "modes": ["original"]}},
                 "alias": {"original": "original"}}
        files[f"cubin/{kn}.original.cubin"] = ocubin
        base_fva = fva_counts(ocubin)
        if not args.variant:
            ptx, mp, m = instrumented("tilelang", kn, args.inst_root, args.map_root, core.sha256(src))
            cubin, info = assemble(ptx, "tilelang", file, arch, "prof")
            fva = fva_counts(cubin)
            if fewer_fences(base_fva, fva):
                refuse(f"{kn}: the instrumented cubin lost a fence: {fva} vs {base_fva}")
            files[f"cubin/{kn}.prof.cubin"] = cubin
            files[f"maps/{kn}/MAP.json"] = mp
            entry["variants"]["prof"] = {"cubin": f"cubin/{kn}.prof.cubin", "cubin_sha256": core.sha256(cubin),
                                         "registers": info["registers"].get("main_kernel"),
                                         "spills": info["spills"].get("main_kernel"), "modes": ["profile"],
                                         "instrumented_ptx": rel(ptx), "instrumented_ptx_sha256": core.sha256(ptx),
                                         "fence_view_async": fva.get("main_kernel"),
                                         "profile": {"map": f"maps/{kn}/MAP.json", "map_sha256": m["sha256"],
                                                     "file": m["file"], "arch": arch, "suite": "tilelang",
                                                     "name_arch": kn, "symbol": m["symbol"],
                                                     "counters": m["counters"], "capacity": m["capacity"]}}
            entry["alias"]["prof"] = "prof"
        for v, p in variants_by_kernel.get(kn, {}).items():
            cubin, info = assemble(p, "tilelang", file, arch, f"var_{v}")
            files[f"cubin/{kn}.{v}.cubin"] = cubin
            entry["variants"][v] = {"cubin": f"cubin/{kn}.{v}.cubin", "cubin_sha256": core.sha256(cubin),
                                    "registers": info["registers"].get("main_kernel"), "modes": [v],
                                    "ptx": rel(p), "ptx_sha256": core.sha256(p),
                                    "fence_view_async": fva_counts(cubin).get("main_kernel")}
            entry["alias"][v] = v
        manifest["kernels"][kn] = entry
        # runtime: inputs + reference rows per seed, (rounds x (2 + variants)) launches of < 10 ms
        big = spec.get("kind") == "attention" and spec["seq"] >= 4096
        per_seed = (2.5 if big else 0.6) + args.rounds * (len(entry["variants"]) + 1) * 0.02
        expected_s += 1.0 + args.seeds * per_seed
    timeout = timeout_for(expected_s)
    manifest["budget_s"] = timeout - 15
    files["manifest.json"] = json.dumps(manifest, indent=1).encode()
    d = PARTS / name
    part = write_part(d, name, gpu, timeout, files)
    dry = dry_check(d)
    return report(d, part, expected_s, {"kernels": {k: sorted(e["variants"]) for k, e in manifest["kernels"].items()},
                                        "seeds": args.seeds, "rounds": args.rounds, "dry": dry})


# ---------------------------------------------------------------------------------- GEMM

def build_gemm(args) -> dict:
    from hw.p7 import gemm as g7
    from hw.ptxswap import part as p6part
    from hw.ptxswap.kernels import Kernel
    gpu, arch = args.gpu, GPUS[args.gpu]["arch"]
    name = args.name or f"gemm_prof_{gpu}"
    configs = args.configs or GEMMS[gpu]
    files: dict[str, pathlib.Path] = {}
    profile_shapes = gemm_shapes(getattr(args, "shapes", None)) or GEMM_SHAPES
    plan: dict = {"name": name, "gpu": gpu, "archive": "bins.tar.xz", "gemm_timeout_s": 40,
                  "profile_shapes": profile_shapes, "profile_seed": 1, "profiles": [], "gemms": [], "examples": [],
                  "binaries": {}}
    profile_root = getattr(args, "profile_root", None)
    if profile_root:
        plan["profile_root"] = profile_root
    maps: dict[str, pathlib.Path] = {}
    prov: dict = {}
    at_fences: dict = {}
    for item in args.at_fences or []:     # CONFIG:NAME=MAP (round 2)
        c, _, rest = item.partition(":")
        v, _, mpath = rest.partition("=")
        if not (c and v and mpath):
            refuse(f"bad --at-fences {item!r} (CONFIG:NAME=MAP)")
        at_fences.setdefault(c, {})[v] = pathlib.Path(mpath)
    bitexact: dict = {}
    for item in args.bitexact or []:      # CONFIG:NAME (round 2)
        c, _, v = item.partition(":")
        if not (c and v):
            refuse(f"bad --bitexact {item!r} (CONFIG:NAME)")
        bitexact.setdefault(c, []).append(v)
    contents: dict = {}
    if args.bitexact:
        plan.update(gemm_shapes=GEMM_SHAPES, seeds=args.seeds)
    for cfg in configs:
        if cfg not in GEMMS[gpu]:
            refuse(f"{cfg} is not a {gpu} GEMM ({GEMMS[gpu]})")
        k = Kernel(cfg, g7.TAG)
        vpath = k.build / "p7_verify.json"
        if not vpath.exists():
            refuse(f"{cfg}: no {rel(vpath)} (run `python -m hw.p7.gemm all {cfg}`)")
        ver = json.loads(vpath.read_text())
        if not ver.get("ok"):
            refuse(f"{cfg}: p7 verify failed: {[x for x, ok in ver['gates'].items() if not ok]}")
        stem = g7.stem(k)
        round2 = bool(args.at_fences or args.bitexact)
        with_prof = not round2 or getattr(args, "with_prof", False)
        items = {"prof": map_root_map(args.map_root, stem)} if with_prof else {}
        items.update(at_fences.get(cfg, {}))
        exact = bitexact.get(cfg, [])
        for v in ["base"] + list(items) + [x for x in exact if x not in items]:
            if v not in ver["variants"]:
                refuse(f"{cfg}: variant {v} was not built and verified")
            arc = f"bin/{cfg}__{'original' if v == 'base' else v}"
            if core.sha256(k.binary(v)) != ver["variants"][v]["binary_sha256"]:
                refuse(f"{arc} changed since verify")
            files[arc] = k.binary(v)
            plan["binaries"][arc] = ver["variants"][v]["binary_sha256"]
        for v, mp in items.items():
            m = load_map(mp)
            vm = ver["variants"][v].get("map")
            if vm is None or vm["sha256"] != m["sha256"]:
                refuse(f"{cfg}: the map {rel(mp)} is not the one verified with the build")
            prof_label = getattr(args, "prof_label", None)
            label = (f"{stem}.{prof_label}" if prof_label else stem) if v == "prof" else f"{stem}.{v}"
            maps[f"maps/{label}/MAP.json"] = mp
            plan["profiles"].append({"config": cfg, "variant": v, "compare_with": "original",
                                     "map": f"maps/{label}/MAP.json", "map_sha256": m["sha256"], "file": m["file"],
                                     "arch": arch, "suite": "cutlass", "name_arch": label})
        if exact:
            plan["gemms"].append({"config": cfg, "variants": exact, "probes": []})
        vj = {x["name"]: x for x in json.loads((k.p6 / "variants.json").read_text())["variants"]}
        for v in list(items) + exact:
            ve = ver["variants"][v]
            contents[f"{cfg}.{v}"] = {"ptx": vj[v]["ptx"], "ptx_sha256": ve["ptx_sha256"], "kind": vj[v].get("kind"),
                                      "placed_sha256": ve.get("placed_sha256"), "binary_sha256": ve["binary_sha256"],
                                      **({"map": vj[v]["map"], "map_sha256": ve["map"]["sha256"]}
                                         if vj[v].get("kind") == "at_fences" else {}),
                                      **({"instrumented_from": ve.get("instrumented_from")}
                                         if ve.get("instrumented_from") else {})}
        prov[cfg] = {"corpus_file": k.corpus_file, "cmd": (k.dir("original") / "cmd.txt").read_text().strip(),
                     "gates": ver["gates"], "ptx_prof_gate": ver["ptx_prof_gate"],
                     "variants": ver["variants"], "base_fence_count": ver["base_fence_count"]}
    runs = 2 * len(plan["profiles"]) * len(profile_shapes)
    runs += sum(len(GEMM_SHAPES) * len(args.seeds) * (2 + len(g["variants"])) for g in plan["gemms"])
    expected_s = 2 + 2 * len(plan["profiles"]) * sum(gemm_run_s(gpu, s) for s in profile_shapes)
    expected_s += sum(len(args.seeds) * (2 + len(g["variants"])) * sum(gemm_run_s(gpu, s) for s in GEMM_SHAPES)
                      for g in plan["gemms"])
    timeout = timeout_for(expected_s)
    if args.timeout:
        if args.timeout < 2 * expected_s + 30:
            refuse(f"--timeout {args.timeout} is below 2x expected ({expected_s:.0f} s) + 30 s")
        timeout = args.timeout
    if contents:
        plan["contents"] = contents
    plan["budget_s"] = timeout - 20
    d = PARTS / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    tar = p6part.xz_tar(files)
    runner = ({"run.py": F / "hw/p7/fu_gemm_run.py", "worker.py": F / "hw/ptxswap/worker.py"} if profile_root
              else {"run.py": F / "hw/ptxswap/worker.py"})
    out_files: dict = {**runner, "profjson.py": PROFJSON, "bins.tar.xz": tar,
                       "plan.json": json.dumps(plan, indent=1).encode(),
                       "provenance.json": json.dumps(prov, indent=1).encode(), **maps}
    part = write_part(d, name, gpu, timeout, out_files)
    dry = dry_check(d)
    return report(d, part, expected_s, {"configs": configs, "profiles": [(p["config"], p["variant"]) for p in plan["profiles"]],
                                        "gemms": plan["gemms"], "seeds": plan.get("seeds"),
                                        "shapes": profile_shapes if not plan["gemms"] else GEMM_SHAPES,
                                        "profile_root": profile_root, "runs": runs,
                                        "raw_binary_bytes": sum(p.stat().st_size for p in files.values()), "dry": dry})


def gemm_shapes(names: list[str] | None, iterations: int = 2) -> list[list[int]] | None:
    """["8192x4096x64", ...] -> [[8192, 4096, 64, iterations], ...] (None for no names)."""
    if not names:
        return None
    out = []
    for n in names:
        parts = n.split("x")
        if len(parts) != 3 or not all(p.isdigit() and int(p) > 0 for p in parts):
            refuse(f"bad GEMM shape {n!r} (MxNxK)")
        out.append([int(p) for p in parts] + [iterations])
    return out


def gemm_run_s(gpu: str, shape: list[int]) -> float:
    """Seconds per GEMM run at a shape: GEMM_RUN_S (round 2: 0.65-0.84 s up to 16M outputs on H100)
    plus host copies, compares and hashes of D (about 30 ns per output element, x2 for safety)."""
    return GEMM_RUN_S[gpu] + shape[0] * shape[1] * 3e-8


def map_root_map(map_root: pathlib.Path, stem: str) -> pathlib.Path:
    return map_root / "cutlass" / stem / "MAP.json"


# ---------------------------------------------------------------------------------- bundle, check

def cmd_bundle(args) -> int:
    from hw import assemble_bundle as ab
    ab.PARTS = PARTS
    argv = ["--gpu", args.gpu, "--name", args.name or f"p7r1_{args.gpu}",
            "--note", args.note or f"P7 round 1 profiles ({args.gpu})"]
    if args.parts:
        argv += ["--parts", *args.parts]
    if args.skip:
        argv += ["--skip", *args.skip]
    return ab.main(argv)


def cmd_check(args) -> int:
    print(json.dumps(dry_check(pathlib.Path(args.part).resolve())))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("gpu", choices=sorted(GPUS))
    common.add_argument("--name", help="part name (round 2: give a new one)")
    common.add_argument("--inst-root", type=pathlib.Path, default=INST_ROOT)
    common.add_argument("--map-root", type=pathlib.Path, default=MAP_ROOT)
    p = sub.add_parser("fig2", parents=[common])
    p.add_argument("--launches", type=int, default=2, help="launches per profile shape (>= 2: varying slots)")
    p.add_argument("--shapes", nargs="+", help="shape names (default: every P7 shape)")
    p.add_argument("--variant", nargs="*", help="round 2: NAME=PTX placed outputs (bit-exact)")
    p.add_argument("--variant-launches", type=int, default=3)
    p.add_argument("--at-fences", nargs="*", help="round 2: NAME=PTX:MAP at-fences instrumented placements")
    p.add_argument("--no-profile", action="store_true", help="round 2: leave out the round-1 profile of fig2_none")
    p.set_defaults(run=build_fig2)
    p = sub.add_parser("tilelang", parents=[common])
    p.add_argument("--kernels", nargs="+")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--variant", nargs="*", help="round 2: KERNEL:NAME=PTX (no profile)")
    p.set_defaults(run=build_tilelang)
    p = sub.add_parser("gemm", parents=[common])
    p.add_argument("--configs", nargs="+")
    p.add_argument("--at-fences", nargs="*", help="round 2: CONFIG:NAME=MAP (swapped in by hw.p7.gemm swap --extra)")
    p.add_argument("--bitexact", nargs="*", help="round 2: CONFIG:NAME placed variants, P6 protocol")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3], help="--bitexact seeds (1 and 2: self-test)")
    p.add_argument("--timeout", type=int, help="part timeout (>= 2x expected + 30 s)")
    p.add_argument("--with-prof", action="store_true", help="follow-up: the round-1 profiling copy with --at-fences")
    p.add_argument("--prof-label", help="follow-up: the profiling copy's name_arch is <stem>.<label>")
    p.add_argument("--shapes", nargs="+", help="follow-up: profile shapes MxNxK (default: the round-1 shapes)")
    p.add_argument("--profile-root", help="follow-up: profiles go to OUT/<root>/ (e.g. p7-fu)")
    p.set_defaults(run=build_gemm)
    p = sub.add_parser("round1", parents=[common])
    p.set_defaults(run=None)
    p = sub.add_parser("bundle")
    p.add_argument("gpu", choices=sorted(GPUS))
    p.add_argument("--name")
    p.add_argument("--note")
    p.add_argument("--parts", nargs="+")
    p.add_argument("--skip", nargs="*", default=[])
    p.set_defaults(run=None)
    p = sub.add_parser("check")
    p.add_argument("part")
    p.set_defaults(run=None)
    args = ap.parse_args(argv)
    if args.cmd == "bundle":
        return cmd_bundle(args)
    if args.cmd == "check":
        return cmd_check(args)
    args.inst_root, args.map_root = args.inst_root.resolve(), args.map_root.resolve()
    if args.cmd == "round1":
        t = time.time()
        rows = []
        for fn, extra in ((build_fig2, {"launches": 2, "shapes": None, "variant": None, "variant_launches": 3,
                                        "at_fences": None, "no_profile": False}),
                          (build_tilelang, {"kernels": None, "seeds": 2, "rounds": 2, "variant": None}),
                          (build_gemm, {"configs": None, "at_fences": None, "bitexact": None, "seeds": [1, 2, 3], "timeout": None,
                                        "with_prof": False, "prof_label": None, "shapes": None, "profile_root": None})):
            rows.append(fn(argparse.Namespace(**vars(args), **extra)))
        print(json.dumps({"gpu": args.gpu, "parts": [r["name"] for r in rows],
                          "timeouts_s": sum(r["timeout_s"] for r in rows),
                          "expected_runtime_s": round(sum(r["expected_runtime_s"] for r in rows), 1),
                          "bytes": sum(r["bytes"] for r in rows), "build_s": round(time.time() - t, 1)}, indent=1))
        return 0
    args.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
