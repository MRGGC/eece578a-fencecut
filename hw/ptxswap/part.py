#!/usr/bin/env python3
"""Package the verified PTX-swap builds of one GPU into a P6 job part (light: copies + xz).

    .venv/bin/python -m hw.ptxswap.part h100     # -> build/jobs/p6_parts/cutlass_h100/
    .venv/bin/python -m hw.ptxswap.part b200     # -> build/jobs/p6_parts/cutlass_b200/
    .venv/bin/python -m hw.ptxswap.part h100 --skip ex55   # leave a kernel out (say why in the report)
    .venv/bin/python -m hw.ptxswap.part h100 --tag followup --gemms coop_c1 pingpong_c1 coop_c2 \
        --examples --shapes 1024x2048x1024 2000x3992x1048 2048x2048x2048 \
        --probes stripped acqrel or_acqrel --timeout-s 270 --budget-s 245
                                   # -> build/jobs/p6_parts/cutlass_h100_followup/ (the P6 follow-up)

Options (defaults: the P6 part as before): --tag T packages the build set build/hw_T/ (default name
cutlass_<gpu>_T, and every kernel must have a passing build/hw_T/<kernel>/order_gate.json from
scripts/p6_followup.py gate); --name the part name; --gemms / --examples the kernels (an empty
--examples: none); --shapes MxNxK[xITERS] (5 iterations by default); --seeds; --variants the shipped
variants (default: every verified one); --probes the arms whose mismatches are findings, not failures
(default stripped); --timeout-s / --budget-s the part timeout and the worker's budget guard. The frozen
P6 parts are never overwritten by a tagged or renamed part.

A kernel is packaged only if build/hw/<kernel>/verify.json says ok (A/A, SASS counts and addresses,
sasspos, embedded cubins): the script refuses otherwise. The part follows the contract of
hw/assemble_bundle.py:
  part.json    {"name", "gpu", "timeout_s", "files": {relpath: sha256}}
  run.py       hw/ptxswap/worker.py (stdlib), run as `python3 run.py --out OUT` (cwd = the part dir)
  plan.json    what run.py runs, and the sha256 of every binary
  bins.tar.xz  bin/<kernel>__<variant> for every binary (xz with a 128 MiB window: the variants of a
               kernel share almost every byte, so they cost little more than one binary)
  provenance.json  per kernel: the variant pairs, verify gates, build commands (not used by run.py)
"""
from __future__ import annotations

import argparse
import io
import json
import lzma
import pathlib
import shutil
import sys
import tarfile

from . import core
from .kernels import F, Kernel

PARTS = F / "build/jobs/p6_parts"

# GEMM shapes: M N K iterations. Every iteration's D is checked (the worker passes check_every=1).
#   full tiles; partial tiles in M, N and K (128x128x64 tiles); epilogue-heavy small K (one k-tile)
GEMM_SHAPES = [[2048, 2048, 2048, 5], [1000, 1992, 1048, 5], [4096, 4096, 64, 5]]
SEEDS = [1, 2, 3]

ITER = ["--iterations=1"]


def ex_runs(name: str) -> list[dict]:
    """The example's own command lines and its verification line (regex, count per run)."""
    if name == "ex49":     # 7 GEMM runners, each prints "<description>: Passed"
        spec = {"ok_regex": r": Passed$", "ok_count": 7, "bad_regex": r": Failed$|Reference check failed"}
        return [spec | {"label": "2048^3", "args": []},
                spec | {"label": "1000x1992x520 l=2", "args": ["--m=1000", "--n=1992", "--k=520", "--l=2"]}]
    if name == "ex71":     # 10 GEMM runners
        spec = {"ok_regex": r": Passed$", "ok_count": 10, "bad_regex": r": Failed$|Reference check failed"}
        return [spec | {"label": "2048^3", "args": []},
                spec | {"label": "1024x1536x512", "args": ["--m=1024", "--n=1536", "--k=512"]}]
    if name == "ex52":     # one mode per run: m, n, k use different kernels (2 entries each)
        spec = {"ok_regex": r"^Passed validation", "ok_count": 1, "bad_regex": r"Failed validation"}
        out = []
        for mode in "mnk":
            out.append(spec | {"label": f"mode {mode}, 2048^3 idx 1024", "args": [f"--mode={mode}", *ITER]})
            out.append(spec | {"label": f"mode {mode}, 1000x1992x1048 idx 504",
                               "args": [f"--mode={mode}", "--m=1000", "--n=1992", "--k=1048",
                                        "--index_size=504", *ITER]})
        return out
    if name == "ex55":     # one mode per run: 0 convert, 1 scale, 2 scale+zero (one entry each)
        spec = {"ok_regex": r"Disposition: Passed", "ok_count": 1, "bad_regex": r"Disposition: Failed"}
        out = []
        for mode in "012":
            out.append(spec | {"label": f"mode {mode}, 5120x4096x4096 g128",
                               "args": [f"--mode={mode}", "--iterations=0"]})
            out.append(spec | {"label": f"mode {mode}, 1024x2048x1024 g128",
                               "args": [f"--mode={mode}", "--m=1024", "--n=2048", "--k=1024", "--g=128",
                                        "--iterations=0"]})
        return out
    if name == "ex77":     # 12 FMHA runs per call (d x mask x causal type), each "[OK]" when verified
        spec = {"ok_regex": r"^ \[OK\]  ", "ok_count": 12, "bad_regex": r"\[FAIL\]|\[--\]|Reference check failed",
                "timeout_s": 120}
        base = ["--verify", "--d=64,128", "--mask=no,residual,causal", "--causal-type=qbegin,qend",
                "--iterations=1", "--warmup_iterations=0"]
        out = []
        for size, extra in (("b64 h1 q=k=256", []), ("b3 h2 q=k=1000", ["--b=3", "--h=2", "--q=1000", "--k=1000"])):
            for varlen in (False, True):
                for pers in (False, True):
                    flags = (["--varlen"] if varlen else []) + (["--persistent"] if pers else [])
                    out.append(spec | {"label": f"{size}{' varlen' if varlen else ''}{' persistent' if pers else ''}",
                                       "args": base + extra + flags})
        return out
    if name == "ex88":     # staged: fwd (24 runners: d 32/64/128/256 x 3 masks) and bwd (15) in one binary
        spec = {"ok_regex": r"^ \[OK\]  ", "bad_regex": r"\[FAIL\]|\[--\]", "timeout_s": 120}
        base = ["--verify", "--mask=no,residual,causal", "--iterations=1"]
        out = []
        for size, extra in (("default b/h/q/k", []), ("b2 h4 q=k=1000", ["--b=2", "--h=4", "--q=1000", "--k=1000"])):
            out.append(spec | {"label": f"fwd {size}", "ok_count": 24, "args": base + ["--d=32,64,128,256"] + extra})
            out.append(spec | {"label": f"bwd {size}", "ok_count": 15, "args": ["--bwd"] + base + ["--d=32,64,128"] + extra})
        return out
    raise KeyError(name)


GPU = {
    "h100": {"gemms": ["coop_c1", "pingpong_c1", "coop_c2"], "examples": ["ex49", "ex52", "ex55"],
             "timeout_s": 355, "budget_s": 335},
    "b200": {"gemms": ["sm100_1sm_c1", "sm100_2sm_c2"], "examples": ["ex71", "ex77"],
             "timeout_s": 355, "budget_s": 335},
}


def xz_tar(files: dict[str, pathlib.Path]) -> bytes:
    """Deterministic tar.xz of {arcname: path} (sorted, fixed owner and mtime)."""
    buf = io.BytesIO()
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 128 << 20}]
    with lzma.open(buf, "w", format=lzma.FORMAT_XZ, filters=filters) as z:
        with tarfile.open(fileobj=z, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for arc in sorted(files):
                info = tar.gettarinfo(str(files[arc]), arc)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mtime = 0
                info.mode = 0o755
                with open(files[arc], "rb") as fh:
                    tar.addfile(info, fh)
    return buf.getvalue()


# parts packaged for the P6 jobs that ran: a tagged or renamed part never writes over them
FROZEN = ("cutlass_h100", "cutlass_b200", "tilelang_h100", "tilelang_b200")


def parse_shape(text: str) -> list[int]:
    """'MxNxK' or 'MxNxKxITERS' -> [M, N, K, ITERS] (5 iterations by default)."""
    parts = [int(x) for x in text.lower().split("x")]
    if len(parts) == 3:
        parts.append(5)
    if len(parts) != 4 or min(parts) < 1:
        raise argparse.ArgumentTypeError(f"bad shape {text!r} (MxNxK or MxNxKxITERS)")
    return parts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpu", choices=sorted(GPU))
    ap.add_argument("--skip", nargs="*", default=[], help="kernels to leave out")
    ap.add_argument("--with", dest="extra", nargs="*", default=[], help="staged examples to add (ex88)")
    ap.add_argument("--tag", help="build set build/hw_<tag>/ (hw/ptxswap/kernels.py); default name cutlass_<gpu>_<tag>")
    ap.add_argument("--name", help="part name (default cutlass_<gpu>)")
    ap.add_argument("--gemms", nargs="*", help="GEMM kernels (default: the GPU's)")
    ap.add_argument("--examples", nargs="*", help="examples (default: the GPU's; empty: none)")
    ap.add_argument("--shapes", nargs="+", type=parse_shape, help="GEMM shapes MxNxK[xITERS]")
    ap.add_argument("--seeds", nargs="+", type=int, help=f"GEMM seeds (default {SEEDS}; 1 and 2 for the self-test)")
    ap.add_argument("--variants", nargs="+", help="ship only these variants (default: every verified one)")
    ap.add_argument("--probes", nargs="+", default=["stripped"], help="probe arms (findings, not failures)")
    ap.add_argument("--timeout-s", type=int, help="part timeout (default: the GPU's)")
    ap.add_argument("--budget-s", type=int, help="the worker's budget guard (default: the GPU's)")
    args = ap.parse_args(argv)
    cfg = dict(GPU[args.gpu])
    if args.gemms is not None:
        cfg["gemms"] = args.gemms
    if args.examples is not None:
        cfg["examples"] = args.examples
    cfg["examples"] = cfg["examples"] + [x for x in args.extra if x not in cfg["examples"]]
    for key in ("timeout_s", "budget_s"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if cfg["budget_s"] >= cfg["timeout_s"]:
        sys.exit(f"refused: budget {cfg['budget_s']} s must be below the part timeout {cfg['timeout_s']} s")
    shapes = args.shapes or GEMM_SHAPES
    seeds = args.seeds or SEEDS
    name = args.name or (f"cutlass_{args.gpu}_{args.tag}" if args.tag else f"cutlass_{args.gpu}")
    if (args.tag or args.name) and name in FROZEN:
        sys.exit(f"refused: {name} is a frozen P6 part; give a new --name")
    out = PARTS / name
    files: dict[str, pathlib.Path] = {}
    plan: dict = {"name": name, "gpu": args.gpu, "budget_s": cfg["budget_s"], "archive": "bins.tar.xz",
                  "gemm_shapes": shapes, "seeds": seeds, "gemm_timeout_s": 40,
                  "gemms": [], "examples": [], "binaries": {}}
    if args.tag:
        plan["tag"] = args.tag
    prov: dict = {}
    for kname in cfg["gemms"] + cfg["examples"]:
        if kname in args.skip:
            continue
        k = Kernel(kname, args.tag)
        vpath = k.build / "verify.json"
        if not vpath.exists():
            sys.exit(f"refused: {kname} has no verify.json (run `kit verify {kname}`)")
        ver = json.loads(vpath.read_text())
        if not ver.get("ok"):
            sys.exit(f"refused: {kname} verify failed: {[g for g, ok in ver['gates'].items() if not ok]}")
        variants = [v for v in ver["variants"] if v != "base"]
        if args.variants is not None:
            missing = [v for v in args.variants if v not in variants]
            variants = [v for v in variants if v in args.variants]
            if not variants:
                sys.exit(f"refused: {kname} has none of the variants {args.variants}")
        else:
            missing = []
        order_gate = None
        if args.tag:     # the tagged follow-up: the SASS order gate of its probe arms must pass
            gpath = k.build / "order_gate.json"
            if not gpath.exists():
                sys.exit(f"refused: {kname} has no order_gate.json (run scripts/p6_followup.py gate {kname})")
            og = json.loads(gpath.read_text())
            if not og.get("ok"):
                sys.exit(f"refused: {kname} order gate failed")
            order_gate = {a: x.get("ok", False) if x.get("shipped", True) else "not shipped"
                          for a, x in og["arms"].items()}
        for v in ["base"] + variants:     # base = the kept PTX, shipped as the original
            arc = f"bin/{kname}__{'original' if v == 'base' else v}"
            files[arc] = k.binary(v)
            want = ver["variants"][v]["binary_sha256"]
            if core.sha256(k.binary(v)) != want:
                sys.exit(f"refused: {arc} changed since verify")
            plan["binaries"][arc] = want
        if k.kind == "gemm":
            plan["gemms"].append({"config": kname, "variants": variants,
                                  "probes": [v for v in variants if v in args.probes]})
        else:
            plan["examples"].append({"kernel": kname, "variants": variants, "runs": ex_runs(kname)})
        prov[kname] = {"arch": k.arch, "corpus_file": k.corpus_file, "source": k.source,
                       "cmd": (k.dir("original") / "cmd.txt").read_text().strip(),
                       "gates": ver["gates"], "aa": ver["checks"]["aa"],
                       "ptx_identity": {x: ver["checks"]["ptx_identity"][x]
                                        for x in ("identical", "changed_lines", "only_file_lines")},
                       "variants": {v: {"pairs": ver["variants"][v].get("pairs"),
                                        "binary_sha256": ver["variants"][v]["binary_sha256"],
                                        "cubin_sha256": ver["variants"][v]["cubin_sha256"],
                                        "fence_count": ver["variants"][v]["fence_count"]}
                                    for v in ["base"] + variants},
                       "note": "the shipped original is `base`: nvcc's original cubin, packaged like the variants"}
        if args.tag:
            prov[kname].update(tag=args.tag, order_gate=order_gate, variants_not_built=missing,
                               variant_meta={x["name"]: {y: x.get(y) for y in ("parent", "operation_kind",
                                                                              "equals_modulo_comments")}
                                             for x in json.loads((k.p6 / "variants.json").read_text())["variants"]})
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "bins.tar.xz").write_bytes(xz_tar(files))
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    shutil.copy2(pathlib.Path(__file__).with_name("worker.py"), out / "run.py")
    part = {"name": name, "gpu": args.gpu, "timeout_s": cfg["timeout_s"],
            "files": core.manifest(out, ["run.py", "plan.json", "bins.tar.xz", "provenance.json"])}
    (out / "part.json").write_text(json.dumps(part, indent=1) + "\n")
    raw = sum(p.stat().st_size for p in files.values())
    size = sum((out / f).stat().st_size for f in part["files"])
    print(json.dumps({"part": str(out.relative_to(F)), "binaries": len(files), "raw_bytes": raw,
                      "part_bytes": size, "kernels": list(prov),
                      "variants": {g["config"]: g["variants"] for g in plan["gemms"]} |
                                  {e["kernel"]: e["variants"] for e in plan["examples"]}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
