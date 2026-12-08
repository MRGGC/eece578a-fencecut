#!/usr/bin/env python3
"""P7 round 2 inputs for Figure 2 and our CUTLASS GEMMs (personal/p7-plan.md, Part 6). Light except the
ptxas gates (capped) and the GEMM swaps (hw/p7/gemm.py: containers through heavy.sh, one at a time).

    .venv/bin/python -m hw.p7.round2 atf KEY SHA16 [--name N]
        "measured = predicted": `fencecut.profile.instrument(..., at_fences=True)` on the placed output
        build/p7/outputs/<KEY>/<SHA16>.ptx (a GEMM output first gets the driver's array declaration,
        see `decl`, and reuses it), gated as Agent A's tool gates (re-parse, statement diff: counters
        only, ptxas with the producer's flags of the corpus KEY) -> build/p7/r2/atf/<KEY>/<name>.ptx and
        .../<name>.MAP.json (the exact bytes profile.map_bytes gives); prints every fence statement line
    .venv/bin/python -m hw.p7.round2 decl KEY SHA16 [--name N]
        a GEMM placed output (made from the corpus PTX) with the counter-array declaration of the
        -DFENCECUT_PROF build inserted at the line where the kept PTX has it -> build/p7/r2/decl/<KEY>/<name>.ptx;
        gate: core.prof_decl_identity(new, placed) identical (one line added, nothing else)

Round-2 names and contents are recorded in build/p7/r2/index.json ({KEY: {name: {"sha256", "ptx", ...}}}).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

F = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(F))

from fencecut import profile, toolchain  # noqa: E402
from hw.ptxswap import core  # noqa: E402

OUT = F / "build/p7/r2"
OUTPUTS = F / "build/p7/outputs"
CANDIDATES = F / "build/p7/r2-candidates.json"
GEMM_OF = {"cutlass/gemm_sm90_coop_c1.sm_90a": "coop_c1", "cutlass/gemm_sm90_coop_c2.sm_90a": "coop_c2",
           "cutlass/gemm_sm90_pingpong_c1.sm_90a": "pingpong_c1", "cutlass/gemm_sm100_1sm_c1.sm_100a": "sm100_1sm_c1",
           "cutlass/gemm_sm100_2sm_c2.sm_100a": "sm100_2sm_c2"}


def rel(p: pathlib.Path) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(F)) if p.is_relative_to(F) else str(p)


def candidate(key: str, sha16: str) -> dict:
    cands = json.loads(CANDIDATES.read_text())[key]
    hits = [c for c in cands if c["sha256"].startswith(sha16)]
    if len(hits) != 1:
        raise SystemExit(f"{key}: {len(hits)} candidates start with {sha16}")
    c = hits[0]
    p = F / c["ptx"]
    if core.sha256(p) != c["sha256"]:
        raise SystemExit(f"{c['ptx']}: sha256 differs from r2-candidates.json")
    return c


def corpus_file(key: str):
    for cf in toolchain.corpus_files():
        if cf.key == key:
            return cf
    raise SystemExit(f"{key}: not a corpus file")


def record(key: str, name: str, row: dict) -> None:
    idx_path = OUT / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    idx.setdefault(key, {})[name] = row
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")


def decl_text(placed: str, kept: str) -> str:
    """`placed` with the kept PTX's counter-array declaration line inserted at the same line index."""
    kl = kept.split("\n")
    at = [i for i, line in enumerate(kl) if core.PROF_DECL.match(line)]
    if len(at) != 1:
        raise SystemExit("the kept PTX must declare the counter array exactly once")
    pl = placed.split("\n")
    i = at[0]
    if kl[:i] != pl[:i] and [x for x in kl[:i] if not core.FILE_LINE.match(x)] != \
            [x for x in pl[:i] if not core.FILE_LINE.match(x)]:
        raise SystemExit("the placed output's header differs from the kept PTX before the declaration")
    new = "\n".join(pl[:i] + [kl[i]] + pl[i:])
    g = core.prof_decl_identity(new, placed)
    if not (g["accepted"] and g["identical"]):
        raise SystemExit(f"declaration gate failed: {g}")
    return new


def cmd_decl(args) -> int:
    from hw.ptxswap.kernels import Kernel
    from hw.p7 import gemm as g7
    c = candidate(args.key, args.sha16)
    k = Kernel(GEMM_OF[args.key], g7.TAG)
    placed = (F / c["ptx"]).read_text()
    new = decl_text(placed, k.kept_ptx().read_text())
    name = args.name or c["sha256"][:12]
    out = OUT / "decl" / args.key / f"{name}.ptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new)
    row = {"kind": "placed+decl", "placed_sha256": c["sha256"], "placed": c["ptx"], "labels": c["labels"],
           "ptx": rel(out), "sha256": core.sha256(out), "decl_line": core.prof_decl_identity(new, placed)["decl_line"]}
    record(args.key, name, row)
    print(json.dumps(row | {"labels": c["labels"][:3]}))
    return 0


def at_fences(key: str, src: pathlib.Path, name: str, reuse: bool, file_field: str,
              out_dir: pathlib.Path | None = None) -> dict:
    """The at-fences build of `src` -> <out_dir>/atf/<key>/<name>.ptx and .MAP.json (out_dir: OUT,
    build/p7/r2, unless given; the follow-up uses build/p7/fu), gated; its row (not recorded)."""
    cf = corpus_file(key)
    original = src.read_text()
    new, cmap = profile.instrument(original, symbol=profile.SYMBOL, reuse=reuse, at_fences=True, file=file_field)
    argv = toolchain.ptxas_command(cf)
    report = profile.gate(original, new, cf.arch, argv, cmap=cmap, ptxas=True, cap="6G")
    if not report["ok"]:
        raise SystemExit(f"{key} {name}: at-fences gate failed: "
                         f"{ {g: v for g, v in report.items() if isinstance(v, dict) and not v.get('ok', True)} }")
    d = (out_dir or OUT) / "atf" / key
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.ptx").write_text(new)
    data = profile.map_bytes(cmap)
    (d / f"{name}.MAP.json").write_bytes(data)
    lines = src.read_text().split("\n")
    fences = [{"i": c["i"], "entry": c["entry"][:40], "line": c["line"], "predicated": c.get("predicated"),
               "op": c.get("op"), "text": lines[c["line"] - 1].strip() if 0 < c["line"] <= len(lines) else None}
              for c in cmap["counters"]]
    return {"kind": "at_fences", "input": rel(src), "input_sha256": core.sha256(src), "ptx": rel(d / f"{name}.ptx"),
            "sha256": core.sha256(d / f"{name}.ptx"), "map": rel(d / f"{name}.MAP.json"),
            "map_sha256": hashlib.sha256(data).hexdigest(), "counters": len(cmap["counters"]),
            "capacity": cmap["capacity"], "declared": cmap["declared"], "argv": argv,
            "gates": {g: v["ok"] for g, v in report.items() if isinstance(v, dict)},
            "registers": report["ptxas"]["registers"], "spills": report["ptxas"]["spills"], "fences": fences}


def cmd_atf(args) -> int:
    c = candidate(args.key, args.sha16)
    name = args.name or f"atf_{c['sha256'][:12]}"
    if args.key in GEMM_OF:      # the driver's array: the placed output with the declaration, reused
        idx = json.loads((OUT / "index.json").read_text()).get(args.key, {})
        src = next((F / r["ptx"] for r in idx.values() if r.get("kind") == "placed+decl"
                    and r["placed_sha256"] == c["sha256"]), None)
        if src is None:
            raise SystemExit(f"run `decl {args.key} {args.sha16}` first")
        row = at_fences(args.key, src, name, True, rel(src))
    else:
        row = at_fences(args.key, F / c["ptx"], name, False, c["ptx"])
    row.update(placed_sha256=c["sha256"], labels=c["labels"])
    record(args.key, name, row)
    print(json.dumps({k: row[k] for k in ("ptx", "map", "map_sha256", "counters", "gates")}))
    for f in row["fences"]:
        print(f"  counter {f['i']}: line {f['line']}: {f['text']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, fn in (("atf", cmd_atf), ("decl", cmd_decl)):
        p = sub.add_parser(n)
        p.add_argument("key")
        p.add_argument("sha16")
        p.add_argument("--name")
        p.set_defaults(run=fn)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
