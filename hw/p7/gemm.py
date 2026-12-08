#!/usr/bin/env python3
"""P7 profiling builds of our CUTLASS GEMM driver (personal/p7-plan.md, Part 3): build, instrument,
swap, verify. Run from the repo root (F); every container run goes through the PTX-swap kit, which
holds a scripts/heavy.sh slot and caps the container (--memory=6g --memory-swap=6g). Run ONE AT A TIME.

    .venv/bin/python -m hw.p7.gemm build KERNEL ...
        `kit original KERNEL --tag p7prof --define FENCECUT_PROF` (nvcc --keep in the CUDA 13.5
        container) -> build/hw_p7prof/KERNEL/original/, then the PTX gate: the kept PTX equals the
        corpus PTX except the one counter-array declaration (+ .file / host-header debug lines, as P6)
        -> build/hw_p7prof/KERNEL/ptx_prof_gate.json
    .venv/bin/python -m hw.p7.gemm instrument KERNEL ... [--inst-root D --map-root D]
        Agent A's instrumenter on the kept PTX, reusing the driver's array:
        `scripts/p7_instrument.py --input KEPT --key cutlass/<stem> --reuse` (capped 6G, one heavy slot)
        -> build/p7/inst/cutlass/<stem>.ptx, results/p7-profiles/cutlass/<stem>/MAP.json, a row in
        results/p7-instrument.json; <stem> = the corpus file stem, e.g. gemm_sm90_coop_c1.sm_90a.
    .venv/bin/python -m hw.p7.gemm swap KERNEL ... [--inst-root D] [--extra NAME=PTX[:MAP] ...] [--only-extra]
        build/p6_p7prof/KERNEL/variants.json (prof = the instrumented PTX, plus --extra variants, round 2:
        NAME=PTX a placed output with the array declaration (hw/p7/round2.py decl; kind "placed"),
        NAME=PTX:MAP its at-fences instrumented copy (round2.py atf; kind "at_fences")) and
        `kit swap KERNEL --tag p7prof aa base prof [extra...]` (--only-extra: the extras alone; aa, base
        and prof stay as built and verified)
    .venv/bin/python -m hw.p7.gemm verify KERNEL ... [--map-root D]
        the gates -> build/hw_p7prof/KERNEL/p7_verify.json (exit 1 on a failed gate):
          builds ok; A/A (the identity swap reproduces the original binary and cubin byte for byte);
          base's cubin = the original's; every shipped binary embeds its cubin; each variant's kept PTX
          is the PTX it was given; the PTX gate; the map was made from this kept PTX (MAP sha256 = the
          kept PTX's), reuses __fencecut_prof with 4096 slots; per function, the instrumented cubin has
          no fewer FENCE.VIEW.ASYNC than base (counters add no PTX fence; ptxas may duplicate one, recorded).
          Round 2: a placed variant's PTX differs from the placed output only by the declaration line
          (core.prof_decl_identity); an at-fences variant's map was made from a shipped placed variant's
          PTX (MAP sha256), reuses the array, and its cubin loses no fence against that placed variant's
    .venv/bin/python -m hw.p7.gemm all KERNEL ...       build, instrument, swap, verify, one kernel at a time

`free -m` must show >= 8 GB available (the kit waits for it).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

from hw.ptxswap import core, kit
from hw.ptxswap.kernels import F, KERNELS, Kernel

TAG = "p7prof"
DEFINE = "FENCECUT_PROF"
GEMMS = ["coop_c1", "coop_c2", "pingpong_c1", "sm100_1sm_c1", "sm100_2sm_c2"]
INST_ROOT = F / "build/p7/inst"
MAP_ROOT = F / "results/p7-profiles"
SYMBOL = "__fencecut_prof"
CAPACITY = 4096
HEAVY = F / "scripts/heavy.sh"
CAPPED = F / "scripts/capped.sh"


def log(msg: str) -> None:
    print(f"[p7.gemm] {msg}", file=sys.stderr, flush=True)


def stem(k: Kernel) -> str:
    """gemm_sm90_coop_c1.sm_90a (the corpus file without .ptx)."""
    return k.corpus_file[:-len(".ptx")]


def inst_ptx(k: Kernel, inst_root: pathlib.Path = INST_ROOT) -> pathlib.Path:
    return inst_root / "cutlass" / f"{stem(k)}.ptx"


def map_json(k: Kernel, map_root: pathlib.Path = MAP_ROOT) -> pathlib.Path:
    return map_root / "cutlass" / stem(k) / "MAP.json"


def kernel(name: str) -> Kernel:
    if name not in GEMMS:
        sys.exit(f"{name}: not one of our GEMM configs {GEMMS}")
    return Kernel(name, TAG)


# ---------------------------------------------------------------------------------- build

def cmd_build(args) -> int:
    rc = 0
    for name in args.kernels:
        k = kernel(name)
        r = kit.main(["original", name, "--tag", TAG, "--define", DEFINE])
        if r != 0:
            log(f"{name}: the container build failed (rc {r})")
            rc = 1
            continue
        rc |= ptx_gate(k)
    return rc


def ptx_gate(k: Kernel) -> int:
    kept = k.kept_ptx()
    res = core.prof_decl_identity(kept.read_text(), k.corpus_ptx.read_text())
    res.update(kept=str(kept.relative_to(F)), corpus=str(k.corpus_ptx.relative_to(F)),
               kept_sha256=core.sha256(kept), corpus_sha256=core.sha256(k.corpus_ptx))
    (k.build / "ptx_prof_gate.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"{k.name}: PTX gate {'ok' if res['accepted'] else 'FAILED'} (declaration at line {res['decl_line']}, "
        f"identical {res['identical']}, only .file lines {res.get('only_file_lines')}, "
        f"debug info only {res.get('only_debug_info')})")
    return 0 if res["accepted"] else 1


# ---------------------------------------------------------------------------------- instrument

def instrument_cmd(k: Kernel, inst_root: pathlib.Path, map_root: pathlib.Path) -> list[str]:
    """Agent A's scripts/p7_instrument.py on the kept PTX: the producer's ptxas flags of the corpus key,
    the driver's __fencecut_prof array reused (4096 slots). Writes <root>/build/p7/inst/cutlass/<stem>.ptx
    and <root>/results/p7-profiles/cutlass/<stem>/MAP.json (root = F unless both roots are moved)."""
    out_root = F
    if (inst_root, map_root) != (INST_ROOT, MAP_ROOT):
        out_root = inst_root.parent.parent
        if map_root != out_root / "results/p7-profiles" or inst_root != out_root / "build/p7/inst":
            raise SystemExit("--inst-root/--map-root must be <R>/build/p7/inst and <R>/results/p7-profiles")
    return [str(HEAVY), str(CAPPED), "-m", "6G", str(F / ".venv/bin/python"), str(F / "scripts/p7_instrument.py"),
            "--input", str(k.kept_ptx()), "--key", f"cutlass/{stem(k)}", "--reuse", "--symbol", SYMBOL,
            "--out-root", str(out_root)]


def cmd_instrument(args) -> int:
    rc = 0
    for name in args.kernels:
        k = kernel(name)
        cmd = instrument_cmd(k, args.inst_root, args.map_root)
        inst_ptx(k, args.inst_root).parent.mkdir(parents=True, exist_ok=True)
        map_json(k, args.map_root).parent.mkdir(parents=True, exist_ok=True)
        kit.wait_mem(8000)
        log(" ".join(cmd[3:]))
        r = subprocess.run(cmd, env={**os.environ, "HEAVY_LOCK_DIR": os.environ.get("HEAVY_LOCK_DIR", "")})
        rc |= r.returncode != 0
    return rc


# ---------------------------------------------------------------------------------- swap

def parse_extra(items: list[str]) -> dict[str, tuple[pathlib.Path, pathlib.Path | None]]:
    """NAME=PTX (a placed output with the declaration) or NAME=PTX:MAP (its at-fences copy)."""
    out = {}
    for x in items or []:
        name, _, rest = x.partition("=")
        path, _, mp = rest.partition(":")
        if not name or not path or not name.replace("_", "").isalnum() or name in ("aa", "base", "corpus", "prof"):
            raise SystemExit(f"bad --extra {x!r} (NAME=PTX[:MAP], NAME alphanumeric, not aa/base/corpus/prof)")
        out[name] = (pathlib.Path(path).resolve(), pathlib.Path(mp).resolve() if mp else None)
    return out


def relf(p: pathlib.Path) -> str:
    return str(p.relative_to(F)) if p.is_relative_to(F) else str(p)


def cmd_swap(args) -> int:
    rc = 0
    extra = parse_extra(args.extra)
    for name in args.kernels:
        k = kernel(name)
        ptx = inst_ptx(k, args.inst_root)
        if not ptx.exists():
            sys.exit(f"{name}: no instrumented PTX {ptx} (run `instrument` first)")
        variants = [{"name": "prof", "ptx": str(ptx.relative_to(F)) if ptx.is_relative_to(F) else str(ptx),
                     "kind": "instrumented", "map": str(map_json(k, args.map_root))}]
        variants += [{"name": v, "ptx": relf(p), "kind": "at_fences" if mp else "placed",
                      **({"map": relf(mp)} if mp else {})} for v, (p, mp) in extra.items()]
        k.p6.mkdir(parents=True, exist_ok=True)
        (k.p6 / "variants.json").write_text(json.dumps({"tag": TAG, "variants": variants}, indent=1) + "\n")
        rc |= kit.main(["swap", name, "--tag", TAG, *([] if args.only_extra else ["aa", "base", "prof"]), *extra])
    return rc


# ---------------------------------------------------------------------------------- verify

def fence_counts(cubin: pathlib.Path) -> dict[str, int]:
    return {f: s["fence_count"] for f, s in kit.sass_of(cubin).items()}


def verify(k: Kernel, map_root: pathlib.Path) -> dict:
    vj = json.loads((k.p6 / "variants.json").read_text())
    shipped = ["base"] + [v["name"] for v in vj["variants"]]
    gates: dict[str, bool] = {}
    out: dict = {"kernel": k.name, "arch": k.arch, "tag": TAG, "define": DEFINE, "build": {}, "variants": {}}
    for v in ["original", "aa"] + shipped:
        b = json.loads((k.dir(v) / "build.json").read_text()) if (k.dir(v) / "build.json").exists() else {}
        out["build"][v] = b
        gates[f"build_{v}"] = b.get("rc") == 0 and k.binary(v).exists()
    if not all(gates.values()):
        out.update(gates=gates, ok=False)
        return out
    cmd = (k.dir("original") / "cmd.txt").read_text()
    gates["built_with_define"] = f"-D{DEFINE} " in cmd
    gate = json.loads((k.build / "ptx_prof_gate.json").read_text())
    out["ptx_prof_gate"] = {x: gate.get(x) for x in ("decl_lines", "decl_line", "identical", "only_file_lines",
                                                     "only_debug_info", "loc_lines_differing", "accepted")}
    gates["ptx_prof_gate"] = bool(gate.get("accepted")) and gate.get("kept_sha256") == core.sha256(k.kept_ptx())
    gates["aa_binary"] = core.sha256(k.binary("aa")) == core.sha256(k.binary("original"))
    gates["aa_cubin"] = core.sha256(k.cubin("aa")) == core.sha256(k.cubin("original"))
    gates["base_cubin_equals_original"] = core.sha256(k.cubin("base")) == core.sha256(k.cubin("original"))
    base_fences = fence_counts(k.cubin("base"))
    for v in shipped:
        e = {"binary_sha256": core.sha256(k.binary(v)), "cubin_sha256": core.sha256(k.cubin(v)),
             "ptx_sha256": core.sha256(k.keep(v) / k.ptx_name),
             "binary_embeds_cubin": k.cubin(v).read_bytes() in k.binary(v).read_bytes()}
        gates[f"embeds_cubin_{v}"] = e["binary_embeds_cubin"]
        if v != "base":
            meta = next(x for x in vj["variants"] if x["name"] == v)
            given = pathlib.Path(meta["ptx"]) if pathlib.Path(meta["ptx"]).is_absolute() else F / meta["ptx"]
            gates[f"ptx_is_given_{v}"] = e["ptx_sha256"] == core.sha256(given)
            fc = fence_counts(k.cubin(v))
            e["fence_count"] = {f: n for f, n in fc.items() if n}
            if meta.get("kind") == "instrumented":
                # counters add no PTX fence (the instrumenter's diff gate); ptxas may still duplicate a
                # block that holds one (pingpong_c1: 11 -> 12 in SASS), so the gate is that no function
                # loses a fence; a difference is recorded
                gates[f"no_fence_lost_{v}"] = all(fc.get(f, 0) >= n for f, n in base_fences.items())
                e["sass_fences_differ_from_base"] = {f: [base_fences.get(f, 0), n] for f, n in fc.items()
                                                     if n != base_fences.get(f, 0)}
                mpath = pathlib.Path(meta.get("map") or map_json(k, map_root))
                m = json.loads(mpath.read_text())
                e["map"] = {"path": str(mpath), "sha256": core.sha256(mpath), "counters": len(m["counters"]),
                            "capacity": m.get("capacity"), "declared": m.get("declared"), "symbol": m.get("symbol")}
                gates[f"map_of_kept_ptx_{v}"] = m.get("sha256") == core.sha256(k.kept_ptx())
                gates[f"map_reuses_array_{v}"] = (m.get("symbol") == SYMBOL and m.get("declared") == "reused"
                                                  and m.get("capacity") == CAPACITY
                                                  and max((c["i"] for c in m["counters"]), default=-1) < CAPACITY)
            elif meta.get("kind") == "placed":     # round 2: the declaration line is the only change
                r2 = round2_row(given)
                e["placed_sha256"] = r2.get("placed_sha256")
                placed = F / r2["placed"] if r2.get("placed") else None
                g = core.prof_decl_identity(given.read_text(), placed.read_text()) if placed and placed.exists() else {}
                gates[f"decl_only_{v}"] = bool(g.get("accepted") and g.get("identical")) and \
                    core.sha256(placed) == r2.get("placed_sha256")
            elif meta.get("kind") == "at_fences":  # round 2: counters before the fences of a shipped placed variant
                r2 = round2_row(given)
                e["placed_sha256"] = r2.get("placed_sha256")
                mpath = F / meta["map"]
                m = json.loads(mpath.read_text())
                e["map"] = {"path": meta["map"], "sha256": core.sha256(mpath), "counters": len(m["counters"]),
                            "capacity": m.get("capacity"), "declared": m.get("declared"), "symbol": m.get("symbol"),
                            "mode": m.get("mode")}
                src = next((x["name"] for x in vj["variants"] if x.get("kind") == "placed"
                            and core.sha256(F / x["ptx"]) == m.get("sha256")), None)
                e["instrumented_from"] = src
                gates[f"map_of_placed_variant_{v}"] = src is not None and m.get("mode") == "at_fences"
                gates[f"map_reuses_array_{v}"] = (m.get("symbol") == SYMBOL and m.get("declared") == "reused"
                                                  and m.get("capacity") == CAPACITY
                                                  and max((c["i"] for c in m["counters"]), default=-1) < CAPACITY)
                if src is not None:
                    sf = fence_counts(k.cubin(src))
                    gates[f"no_fence_lost_{v}"] = all(fc.get(f, 0) >= n for f, n in sf.items())
                    e["sass_fences_differ_from_placed"] = {f: [sf.get(f, 0), n] for f, n in fc.items()
                                                           if n != sf.get(f, 0)}
        out["variants"][v] = e
    out["base_fence_count"] = {f: n for f, n in base_fences.items() if n}
    out["gates"] = gates
    out["ok"] = all(gates.values())
    return out


def round2_row(ptx: pathlib.Path) -> dict:
    """The build/p7/r2/index.json row (hw/p7/round2.py) whose PTX is `ptx`, else {}."""
    idx = F / "build/p7/r2/index.json"
    if not idx.exists():
        return {}
    for rows in json.loads(idx.read_text()).values():
        for r in rows.values():
            if F / r.get("ptx", "") == ptx and r.get("sha256") == core.sha256(ptx):
                return r
    return {}


def cmd_verify(args) -> int:
    rc = 0
    for name in args.kernels:
        k = kernel(name)
        res = verify(k, args.map_root)
        (k.build / "p7_verify.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({"kernel": name, "ok": res["ok"], "failed": [g for g, ok in res["gates"].items() if not ok]}))
        rc |= not res["ok"]
    return rc


def cmd_all(args) -> int:
    rc = 0
    for name in args.kernels:     # one kernel at a time, start to end
        one = argparse.Namespace(**{**vars(args), "kernels": [name]})
        for step in (cmd_build, cmd_instrument, cmd_swap, cmd_verify):
            r = step(one)
            if r:
                log(f"{name}: {step.__name__} failed")
                rc = 1
                break
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("instrument", cmd_instrument), ("swap", cmd_swap),
                     ("verify", cmd_verify), ("all", cmd_all)):
        p = sub.add_parser(name)
        p.add_argument("kernels", nargs="+", choices=GEMMS)
        p.add_argument("--inst-root", type=pathlib.Path, default=INST_ROOT)
        p.add_argument("--map-root", type=pathlib.Path, default=MAP_ROOT)
        p.add_argument("--extra", nargs="*", default=[], help="swap: NAME=PTX[:MAP] round-2 variants")
        p.add_argument("--only-extra", action="store_true", help="swap: the extras alone")
        p.set_defaults(run=fn)
    args = ap.parse_args(argv)
    args.inst_root, args.map_root = args.inst_root.resolve(), args.map_root.resolve()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
