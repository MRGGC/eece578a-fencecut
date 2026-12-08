#!/usr/bin/env python3
"""P6 Step 1: fencecut's variant PTX of one production kernel, checked against results/place.jsonl.

    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh scripts/capped.sh -m 6G \
        .venv/bin/python scripts/p6_variants.py coop_c1
    ... p6_variants.py ex88 --input corpus            # ex88 is staged from the corpus PTX
    ... p6_variants.py ex52 --pairs repair:relaxed,repair:strict
    ... p6_variants.py --list                         # the kernels and their default pairs

Input: by default the PTX that `nvcc --keep` kept in the container build of the kernel
(build/hw/<kernel>/original/keep/<stem>.compute_XXa.ptx, from `python -m hw.ptxswap.kit original`).
It must equal the corpus PTX (corpus/out/cutlass/<file>) except for `.file` lines (the CUDA install
path), so that the placement numbers of results/place.jsonl carry over; otherwise the script stops
(exit 3) before placing anything.

For each (operation, mode) pair: fencecut.place.place_module on the pair's entries (default: every
entry; ex88 restricts optimize to the forward kernels and repairs to the backward ones), then
  * placecheck.diff (the statement diff) and, with --rerun, placecheck.rerun (the checker on the output);
  * per entry, (added sites, kept, removed, cost, fences, guarded) against the row of
    results/place.jsonl for the same corpus file, entry, operation and mode (strict-unweighted:
    results/place-strict-unweighted.jsonl, the coordinator's run of the new mode).
Identical outputs are written once (deduplicated across pairs); an output equal to the input is not a
variant. GEMM kernels also get `stripped`: every fence.proxy.async.shared::cta commented out
(fencecut.edit.Editor.comment_out), the sensitivity probe.

Outputs in build/p6/<kernel>/:
  <mode>.<op>.ptx   the first pair of each distinct changed output
  stripped.ptx      GEMMs only
  log.json          input identity, per pair and entry the placement and its place.jsonl agreement
  variants.json     the distinct variants (name, ptx, pairs, expected SASS per function) read by
                    hw/ptxswap/kit.py swap/verify
Exit status: 0 ok, 1 a place.jsonl or diff/rerun mismatch, 3 the input PTX differs beyond `.file`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time

F = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F))

from fencecut import graph, placecheck  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.edit import Editor  # noqa: E402
from fencecut.place import place_module  # noqa: E402
from fencecut.ptx import parse  # noqa: E402
from hw.ptxswap import core  # noqa: E402
from hw.ptxswap.kernels import KERNELS, Kernel  # noqa: E402

PLACE = F / "results/place.jsonl"
PLACE_SU = F / "results/place-strict-unweighted.jsonl"
CODE = {("repair", "relaxed"): "rr", ("repair", "strict"): "rs", ("repair", "defensive"): "rd",
        ("repair", "strict-unweighted"): "rsu", ("repair", "unweighted"): "ru", ("repair", "at-use"): "ra",
        ("repair", "at-use+hoist"): "rah",
        ("optimize", "relaxed"): "or", ("optimize", "strict"): "os", ("optimize", "defensive"): "od",
        ("optimize", "strict-unweighted"): "osu", ("optimize", "unweighted"): "ou",
        ("optimize", "at-use"): "oa", ("optimize", "at-use+hoist"): "oah"}
REPAIRS = ["repair:relaxed", "repair:strict", "repair:defensive", "repair:strict-unweighted"]
GEMM_PAIRS = REPAIRS + ["optimize:relaxed", "optimize:strict", "optimize:defensive", "optimize:unweighted",
                        "optimize:at-use"]
# ex88: optimize relaxed on the 21 forward kernels (Study A's headline), the repairs on the backward ones
EX88_FWD, EX88_BWD = r"FmhaMainloop", r"FmhaBwdMainloop"
DEFAULT_PAIRS = {
    "ex88": ["optimize:relaxed@" + EX88_FWD] + [p + "@" + EX88_BWD for p in REPAIRS],
}
FENCE = "fence.proxy.async.shared::cta"


def default_pairs(name: str) -> list[str]:
    if name in DEFAULT_PAIRS:
        return DEFAULT_PAIRS[name]
    return GEMM_PAIRS if KERNELS[name][2] == "gemm" else REPAIRS


def parse_pair(text: str) -> tuple[str, str, str | None]:
    """'op:mode[@entry-regex]' -> (op, mode, regex)."""
    head, _, rx = text.partition("@")
    op, _, mode = head.partition(":")
    if (op, mode) not in CODE:
        raise SystemExit(f"unknown pair {text!r}")
    return op, mode, rx or None


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_rows(corpus_file: str) -> dict:
    """(entry, operation, mode) -> place row, for one corpus file (last row wins)."""
    key = f"corpus/out/cutlass/{corpus_file}"
    rows = {}
    for path in (PLACE, PLACE_SU):
        if not path.exists():
            continue
        with open(path) as fh:
            for line in fh:
                if key not in line:
                    continue
                r = json.loads(line)
                if r.get("file") == key and r.get("entry"):
                    rows[(r["entry"], r["operation"], r["mode"])] = r
    return rows


FIELDS = ("added", "kept", "removed", "cost", "fences", "guarded")


def compare_row(res_row: dict, row: dict | None) -> dict:
    if row is None:
        return {"match": None, "why": "no place.jsonl row"}
    bad = {f: {"here": res_row[f], "place_jsonl": row.get(f)} for f in FIELDS if res_row[f] != row.get(f)}
    return {"match": not bad, "mismatch": bad}


def stripped(text: str) -> tuple[str, dict[str, int]]:
    """Every fence.proxy.async.shared::cta statement commented out; per function, how many."""
    mod = parse(text)
    ed = Editor(mod)
    per: dict[str, int] = {}
    for f in mod.functions:
        for s in f.stmts:
            if s.kind == "instr" and s.op == FENCE:
                ed.comment_out(s, "stripped for the P6 sensitivity probe")
                per[f.name] = per.get(f.name, 0) + 1
    return ed.text(), per


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", nargs="?")
    ap.add_argument("--input", default="kept", help="'kept' (the container's kept PTX, default), "
                                                    "'corpus', or a PTX path")
    ap.add_argument("--pairs", help="comma-separated op:mode[@entry-regex] (default: per kernel)")
    ap.add_argument("--rerun", action="store_true", help="also run the checker on each output "
                                                         "(placecheck.rerun; default on for GEMMs)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.kernel:
        for name in KERNELS:
            print(f"{name:14s} {', '.join(default_pairs(name))}")
        return 0
    k = Kernel(args.kernel)
    gemm = k.kind == "gemm"
    rerun = args.rerun or gemm
    out_dir = k.p6
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- input and its identity with the corpus PTX
    if args.input == "kept":
        src = k.kept_ptx()
    elif args.input == "corpus":
        src = k.corpus_ptx
    else:
        src = pathlib.Path(args.input).resolve()
    text = src.read_text()
    ident = core.ptx_identity(text, k.corpus_ptx.read_text())
    log: dict = {"kernel": k.name, "corpus_file": k.corpus_file, "arch": k.arch,
                 "input": str(src), "input_sha256": sha(text), "input_vs_corpus":
                 {x: ident[x] for x in ("identical", "changed_lines", "only_file_lines", "only_debug_info",
                                        "loc_lines_differing", "non_file_diff")},
                 "pairs": {}, "variants": []}
    if not core.ptx_accepted(ident):
        log["error"] = "the input PTX differs from the corpus PTX beyond .file / host-header .loc lines: stopped"
        (out_dir / "log.json").write_text(json.dumps(log, indent=1) + "\n")
        print(json.dumps(log["input_vs_corpus"], indent=1), file=sys.stderr)
        return 3
    print(f"[p6_variants] {k.name}: input {src.name}, vs corpus: identical={ident['identical']}, "
          f"{ident['changed_lines']} changed lines (only .file: {ident['only_file_lines']}; only debug info: "
          f"{ident['only_debug_info']}, {ident['loc_lines_differing']} host-header .loc lines)", flush=True)

    t0 = time.perf_counter()
    mod = parse(text)
    symbols = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1]))) for f in mod.entries()]
    log["entries"] = len(graphs)
    log["graphs_s"] = round(time.perf_counter() - t0, 1)
    rows = load_rows(k.corpus_file)
    before: dict = {}

    pairs = [parse_pair(p) for p in (args.pairs.split(",") if args.pairs else default_pairs(k.name))]
    outputs: dict[str, dict] = {}     # output sha -> the variant record
    ok = True
    for op, mode, rx in pairs:
        code = CODE[(op, mode)]
        sel = [fg for fg in graphs if rx is None or re.search(rx, fg.func.name)]
        names = [fg.func.name for fg in sel]
        t1 = time.perf_counter()
        opts = {"keep_unqualified": True} if op == "optimize" else {}
        new, results = place_module(mod, sel, mode, op, **opts)
        place_s = time.perf_counter() - t1
        diff_ok = placecheck.diff(text, new, results)
        rerun_ok = None
        if rerun and new != text:
            if op not in before:
                before[op] = placecheck.reports(mod, [fg.func.name for fg in graphs], op)
            mine = [b for b in before[op] if b[0].func.name in names]
            placecheck.rerun(text, new, results, mode, op, before=mine)
            rerun_ok = all(r.checks["rerun"]["ok"] for r in results)
        entries = {}
        changed = []
        for res in results:
            rr = res.row()
            entry_changed = bool(res.added or res.removed or res.split)
            row = rows.get((res.entry, op, mode))
            cmp = compare_row(rr, row)
            if row is not None and "identity" in row.get("checks", {}):
                cmp["place_jsonl_identical"] = row["checks"]["identity"]["identical"]
                if cmp["place_jsonl_identical"] == entry_changed:   # changed here, identical there (or v.v.)
                    cmp["match"] = False
                    cmp.setdefault("mismatch", {})["changed"] = {"here": entry_changed}
            if entry_changed:
                changed.append(res.entry)
            e = {f: rr[f] for f in FIELDS} | {"changed": entry_changed, "lower_bound": rr["lower_bound"],
                                                "exact": rr["exact"], "place_jsonl": cmp,
                                                "diff_ok": res.checks.get("diff", {}).get("ok")}
            if "rerun" in res.checks:
                e["rerun"] = res.checks["rerun"]
            if row is not None and entry_changed:
                s = row.get("checks", {}).get("sass", {})
                e["expected_sass"] = {"fence_view_async": s.get("fence_view_async"),
                                      "fence_addrs": [c["fence"] for c in s.get("chains", []) if "fence" in c]}
            entries[res.entry] = e
        # strict-unweighted rows: compared when results/place-strict-unweighted.jsonl has them
        checked = [e["place_jsonl"]["match"] for e in entries.values()]
        mismatches = sum(m is False for m in checked)
        missing = sum(m is None for m in checked)
        pair_ok = mismatches == 0 and diff_ok and rerun_ok is not False and (missing == 0)
        if mode == "strict-unweighted" and missing == len(checked):
            pair_ok = mismatches == 0 and diff_ok and rerun_ok is not False
        ok &= pair_ok
        h = sha(new)
        rec = {"op": op, "mode": mode, "entry_regex": rx, "entries": len(sel), "changed_entries": len(changed),
               "output_sha256": h, "identical_to_input": new == text, "place_s": round(place_s, 1),
               "diff_ok": diff_ok, "rerun_ok": rerun_ok, "place_jsonl_mismatches": mismatches,
               "place_jsonl_missing": missing, "ok": pair_ok,
               "cost": sum(e["cost"] for e in entries.values() if e["changed"]),
               "added": sum(len(e["added"]) for e in entries.values()),
               "removed": sum(len(e["removed"]) for e in entries.values()),
               "per_entry": entries}
        if new != text:
            if h in outputs:
                rec["same_as"] = outputs[h]["name"]
                outputs[h]["pairs"].append(code)
            else:
                path = out_dir / f"{mode}.{op}.ptx"
                path.write_text(new)
                rec["file"] = str(path.relative_to(F))
                outputs[h] = {"name": code, "ptx": str(path.relative_to(F)), "sha256": h, "pairs": [code],
                              "operation_kind": op,
                              "inserted": {n: len(e["added"]) for n, e in entries.items() if e["changed"]},
                              "expected_sass": {n: e["expected_sass"] for n, e in entries.items()
                                                if "expected_sass" in e},
                              "changed_entries": changed}
        log["pairs"][code] = rec
        print(f"[p6_variants] {k.name} {code:4s} {op} {mode}: {len(changed)}/{len(sel)} entries changed, "
              f"+{rec['added']} -{rec['removed']}, place.jsonl mismatches {mismatches} (missing {missing}), "
              f"diff {diff_ok}, rerun {rerun_ok}, {'same as ' + rec['same_as'] if 'same_as' in rec else ''}"
              f"{'unchanged' if new == text else ''} ({place_s:.1f} s)", flush=True)

    if gemm:
        st, per = stripped(text)
        path = out_dir / "stripped.ptx"
        path.write_text(st)
        outputs[sha(st)] = {"name": "stripped", "ptx": str(path.relative_to(F)), "sha256": sha(st),
                            "pairs": ["stripped"], "operation_kind": "stripped", "inserted": {},
                            "commented": per,
                            "expected_sass": {n: {"fence_view_async": None, "fence_addrs": [], "stripped": c}
                                              for n, c in per.items()},
                            "changed_entries": sorted(per)}
        print(f"[p6_variants] {k.name} stripped: {sum(per.values())} fences commented out in {len(per)} "
              f"function(s)", flush=True)
    log["variants"] = list(outputs.values())
    log["ok"] = ok
    log["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    (out_dir / "variants.json").write_text(json.dumps(
        {"kernel": k.name, "input": str(src), "input_sha256": sha(text), "ok": ok,
         "variants": [{x: v[x] for x in v} for v in outputs.values()]}, indent=1) + "\n")
    print(f"[p6_variants] {k.name}: {len(outputs)} distinct variants "
          f"({', '.join(v['name'] + ('=' + '/'.join(v['pairs'][1:]) if len(v['pairs']) > 1 else '') for v in outputs.values())}); "
          f"ok {ok}; {log['seconds']} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
