#!/usr/bin/env python3
"""P7 Part 1: the profiling copies (fencecut/profile.py) of every P7 kernel, with their gates.

    scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p7_instrument.py         # all
    ... p7_instrument.py triton/attn_fwd.sm_90a synthetic/fig2_none.sm_100a                    # some
    ... p7_instrument.py --input KEPT.ptx --key cutlass/gemm_sm90_coop_c1.sm_90a --reuse       # GEMM

Per kernel <suite>/<name>.<arch>:
    input   corpus/out/<suite>/<name>.<arch>.ptx (or --input, e.g. the GEMM driver's kept PTX built
            with -DFENCECUT_PROF, whose __fencecut_prof array is reused with --reuse)
    output  build/p7/inst/<suite>/<name>.<arch>.ptx
    map     results/p7-profiles/<suite>/<name>.<arch>/MAP.json
Gates (profile.gate; nothing is written for a kernel that fails one): re-parse, statement diff
(only counters and trampolines inserted), ptxas with the producer's argv of the corpus file <key>
(toolchain.ptxas_command), registers and spills against the uninstrumented input.

The summary goes to results/p7-instrument.json (merged by key, rewritten after each kernel). Run
it under heavy.sh + capped.sh: it calls ptxas twice per kernel, one at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut import profile  # noqa: E402
from fencecut.toolchain import corpus_files, ptxas_command  # noqa: E402

P7_KERNELS = [
    "synthetic/fig2_none.sm_90a", "synthetic/fig2_none.sm_100a",
    "tilelang/fa_fwd.sm_90a", "tilelang/fa_fwd.sm_100a", "tilelang/fa_fwd_perf.sm_100a",
    "tilelang/fa_fwd_causal.sm_100a", "tilelang/issue2634_dense.sm_90a",
    "triton/matmul_persistent.sm_90a", "triton/matmul_persistent.sm_100a",
    "triton/matmul_persistent_subtile.sm_90a", "triton/matmul_persistent_subtile.sm_100a",
    "triton/attn_fwd.sm_90a", "triton/attn_fwd.sm_100a",
    "triton/attn_fwd_causal.sm_90a", "triton/attn_fwd_causal.sm_100a",
    "triton/matmul_persistent_ws.sm_100a", "triton/attn_fwd_ws.sm_100a",
]
SUMMARY = ROOT / "results" / "p7-instrument.json"


def paths(key: str, out_root: pathlib.Path = ROOT) -> tuple[pathlib.Path, pathlib.Path]:
    suite, rest = key.split("/", 1)
    return (out_root / "build/p7/inst" / suite / f"{rest}.ptx",
            out_root / "results/p7-profiles" / suite / rest / "MAP.json")


def corpus_file(key: str):
    for cf in corpus_files():
        if cf.key == key:
            return cf
    raise SystemExit(f"{key}: not a corpus file")


def rel(p: pathlib.Path) -> str:
    p = pathlib.Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def run_one(key: str, input_path: pathlib.Path | None, reuse: bool, symbol: str, ptxas: bool,
            cap: str, out_root: pathlib.Path = ROOT) -> dict:
    cf = corpus_file(key)
    src = input_path or cf.path
    original = pathlib.Path(src).read_text()
    out_ptx, out_map = paths(key, out_root)
    t0 = time.perf_counter()
    new_text, cmap = profile.instrument(original, symbol=symbol, reuse=reuse, file=rel(src))
    t_inst = time.perf_counter() - t0
    argv = ptxas_command(cf) if ptxas else None
    report = profile.gate(original, new_text, cf.arch, argv, cmap=cmap, ptxas=ptxas, cap=cap)
    kinds = {k: 0 for k in ("block", "run", "edge")}
    fence_counters, no_slot = 0, {}
    for name, info in cmap["entries"].items():
        for k, n in info["keys"].items():
            kinds[k] += n
        fence_counters += info["fence_counters"]
        if info["fences_without_slot"]:
            no_slot[name] = info["fences_without_slot"]
    row = {"key": key, "input": rel(src), "input_sha256": cmap["sha256"], "reuse": reuse,
           "symbol": symbol, "declared": cmap["declared"], "capacity": cmap["capacity"],
           "entries": len(cmap["entries"]), "counters": len(cmap["counters"]), "keys": kinds,
           "guarded": sum(1 for c in cmap["counters"] if c["guarded"]),
           "sites": {s: sum(1 for c in cmap["counters"] if c["site"] == s)
                     for s in ("Before", "After", "Split", "FallInto")},
           "fence_counters": fence_counters, "fences_without_slot": no_slot,
           "instrument_s": round(t_inst, 2), "ok": report["ok"],
           "gates": {k: v["ok"] for k, v in report.items() if isinstance(v, dict)},
           "diff": report.get("diff")}
    if "ptxas" in report:
        px = report["ptxas"]
        row["argv"] = argv
        row["registers"] = px["registers"]
        row["spills"] = px["spills"]
        row["ptxas_s"] = px["seconds"]
        if not px["ok"]:
            row["ptxas_stderr"] = px.get("stderr") or px.get("orig_stderr")
    if report["ok"]:
        out_ptx.parent.mkdir(parents=True, exist_ok=True)
        out_ptx.write_text(new_text)
        out_map.parent.mkdir(parents=True, exist_ok=True)
        data = profile.map_bytes(cmap)
        out_map.write_bytes(data)
        row.update(output=rel(out_ptx), map=rel(out_map), map_sha256=hashlib.sha256(data).hexdigest())
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="*", help="<suite>/<name>.<arch> (default: every P7 kernel)")
    ap.add_argument("--input", help="instrument this PTX instead of the corpus file (one --key)")
    ap.add_argument("--key", help="with --input: the corpus key (paths, producer ptxas argv)")
    ap.add_argument("--reuse", action="store_true", help="reuse the module's own counter array")
    ap.add_argument("--symbol", default=profile.SYMBOL)
    ap.add_argument("--no-ptxas", action="store_true", help="skip the ptxas gate")
    ap.add_argument("--cap", default="6G", help="ptxas memory cap (capped.sh -m)")
    ap.add_argument("--summary", default=str(SUMMARY))
    ap.add_argument("--out-root", default=str(ROOT),
                    help="write build/p7/inst/... and results/p7-profiles/... under this directory")
    args = ap.parse_args(argv)
    if args.input:
        if not args.key or args.keys:
            ap.error("--input needs --key and no positional keys")
        jobs = [(args.key, pathlib.Path(args.input))]
    else:
        jobs = [(k, None) for k in (args.keys or P7_KERNELS)]
    summary_path = pathlib.Path(args.summary)
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    bad = 0
    for key, inp in jobs:
        try:
            row = run_one(key, inp, args.reuse, args.symbol, not args.no_ptxas, args.cap,
                          pathlib.Path(args.out_root))
        except profile.InstrumentError as err:
            row = {"key": key, "ok": False, "error": str(err)}
        bad += not row["ok"]
        summary[key] = row
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(dict(sorted(summary.items())), indent=1) + "\n")
        regs = {f[:40]: v for f, v in row.get("registers", {}).items()}
        print(f"{key}: ok={row['ok']} counters={row.get('counters')} keys={row.get('keys')} "
              f"fence_ctr={row.get('fence_counters')} regs={regs} ptxas_s={row.get('ptxas_s')}"
              + (f" ERROR {row.get('error') or row.get('diff', {}).get('problems')}" if not row["ok"] else ""),
              flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
