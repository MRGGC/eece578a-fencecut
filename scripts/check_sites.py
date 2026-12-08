#!/usr/bin/env python3
"""The P2 step-8 gate: every fence site is realizable. Put a fence at every cuttable site of every
kernel entry at once, then check that the result assembles and that the fences block what they should.

    scripts/capped.sh .venv/bin/python scripts/check_sites.py              # every corpus/out/*/*.ptx
    scripts/capped.sh .venv/bin/python scripts/check_sites.py FILE.ptx ...  # some files (merged into the JSON)
    ... check_sites.py --no-pairs FILE.ptx                                  # skip the pair checks (faster)

Streams one file at a time; results go to results/sites-check.json (rewritten after each file).

Per file: ptxas -arch=<the file's .target> on the edited text (hard), and the edited text parses.
Per entry:
  sites         cuttable edges, distinct sites by kind, fences added (shared trampolines count once)
  pairs         unfenced pairs before; the residue (pairs joined by a path with no cuttable edge,
                sites.residue); unfenced pairs of the rebuilt graph after. Hard: after == residue,
                matched by instruction ordinal (every instruction that is not a bra or a proxy fence
                keeps its ordinal through the edit).
  cost          build + sites time, recheck time; ptxas time per file; peak RSS after each file
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.classify import module_symbols  # noqa: E402
from fencecut.edit import Editor, target_label  # noqa: E402
from fencecut.graph import build_graph, unfenced_pairs  # noqa: E402
from fencecut.ptx import parse, parse_file  # noqa: E402
from fencecut.sites import FENCE, Split, all_sites, place, residue  # noqa: E402

OUT = ROOT / "results" / "sites-check.json"
PAIRS_KEPT = 20


def arch_of(mod) -> str:
    """'sm_90a' from '.target sm_90a' (or 'sm_90a, debug')."""
    return (mod.target or "").split(",")[0].strip()


def ordinals(instrs) -> list[int | None]:
    """Instruction index -> its ordinal among the instructions the edit cannot add (None for a bra
    or a proxy fence)."""
    out, n = [], 0
    for s in instrs:
        if s.base == "bra" or s.op.startswith("fence.proxy"):
            out.append(None)
        else:
            out.append(n)
            n += 1
    return out


def by_ordinal(pairs, instrs) -> set[tuple]:
    ords = ordinals(instrs)
    return {(ords[a], ords[b]) for a, b in pairs}


def fence_entries(mod, symbols, ed: Editor, with_pairs: bool) -> dict:
    """Add a fence at every site of every entry to `ed`; per-entry stats and the expected residue."""
    entries = {}
    for func in mod.entries():
        r = {"ok": False}
        try:
            t0 = time.perf_counter()
            fg = build_graph(mod, func, (set(symbols[0]), set(symbols[1])))
            sites = all_sites(fg)
            place(ed, fg, sites.values(), FENCE)
            r["sites_s"] = round(time.perf_counter() - t0, 3)
            r["cuttable"] = len(sites)
            distinct = set(sites.values())
            r["sites"] = dict(Counter(type(s).__name__ for s in distinct))
            r["trampolines"] = len({target_label(func, func.stmts[s.branch], s.label) for s in distinct
                                    if isinstance(s, Split)})
            if with_pairs:
                r["pairs_before"] = len(unfenced_pairs(fg))
                r["_residue"] = by_ordinal(residue(fg), fg.classified.instrs)
                r["residue"] = len(r["_residue"])
            r["ok"] = True
        except Exception as err:
            r["exception"] = f"{type(err).__name__}: {err}"
            r["traceback"] = traceback.format_exc(limit=6)
        entries[func.name] = r
    return entries


def recheck(text: str, entries: dict, with_pairs: bool) -> None:
    """Rebuild every entry's graph from the edited text and compare its pairs with the residue."""
    mod = parse(text)
    symbols = module_symbols(mod)
    for func in mod.entries():
        r = entries[func.name]
        if not r["ok"]:
            continue
        t0 = time.perf_counter()
        fg = build_graph(mod, func, symbols)
        r["fences_after"] = len(fg.fences)
        if with_pairs:
            after = by_ordinal(unfenced_pairs(fg), fg.classified.instrs)
            expected = r.pop("_residue")
            r["pairs_after"] = len(after)
            r["unexpected"] = sorted(after - expected)[:PAIRS_KEPT]
            r["missing"] = sorted(expected - after)[:PAIRS_KEPT]
            r["ok"] = after == expected
        r["recheck_s"] = round(time.perf_counter() - t0, 3)


def assemble(text: str, arch: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="fencecut-sites-") as tmp:
        src = pathlib.Path(tmp) / "k.ptx"
        src.write_text(text)
        t0 = time.perf_counter()
        res = subprocess.run(["ptxas", f"-arch={arch}", "-o", str(src.with_suffix(".cubin")), str(src)],
                             capture_output=True, text=True)
        return {"ok": res.returncode == 0, "ptxas_s": round(time.perf_counter() - t0, 3),
                "stderr": res.stderr[-2000:]}


def check_file(path: pathlib.Path, with_pairs: bool = True) -> dict:
    mod = parse_file(path)
    ed = Editor(mod)
    entries = fence_entries(mod, module_symbols(mod), ed, with_pairs)
    r = {"arch": arch_of(mod), "entries": entries}
    try:
        text = ed.text()
        r["fences_added"] = text.count(FENCE) - mod.text.count(FENCE)
        r["ptxas"] = assemble(text, r["arch"])
        recheck(text, entries, with_pairs)
    except Exception as err:
        r["exception"] = f"{type(err).__name__}: {err}"
        r["traceback"] = traceback.format_exc(limit=6)
    for e in entries.values():
        e.pop("_residue", None)
    del mod, ed
    gc.collect()
    r["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    r["ok"] = ("exception" not in r and r["ptxas"]["ok"] and all(e["ok"] for e in entries.values()))
    return r


# ---- driver

def corpus_files(args: list[str]) -> list[pathlib.Path]:
    if args:
        return [pathlib.Path(a).resolve() for a in args]
    return sorted((ROOT / "corpus" / "out").glob("*/*.ptx"))


def file_row(name: str, r: dict) -> str:
    entries = r["entries"].values()
    cut = sum(e.get("cuttable", 0) for e in entries)
    before = sum(e.get("pairs_before", 0) for e in entries)
    after = sum(e.get("pairs_after", 0) for e in entries)
    resid = sum(e.get("residue", 0) for e in entries)
    t = sum(e.get("sites_s", 0) + e.get("recheck_s", 0) for e in entries)
    ptxas = r.get("ptxas", {}).get("ptxas_s", 0)
    return (f"{name[-58:]:58s} {len(r['entries']):4d} {'ok' if r['ok'] else 'FAIL':>5s} {cut:7d}"
            f" {r.get('fences_added', 0):7d} {before:7d} {resid:6d} {after:6d} {t:8.2f} {ptxas:7.2f}"
            f" {r['peak_rss_mb']:7.0f}")


def summarize(results: dict) -> dict:
    entries = [e for r in results.values() for e in r["entries"].values()]
    return {
        "files": len(results),
        "entries": len(entries),
        "failed_files": sorted(n for n, r in results.items() if not r["ok"]),
        "ptxas_failures": sum(not r.get("ptxas", {}).get("ok", False) for r in results.values()),
        "cuttable": sum(e.get("cuttable", 0) for e in entries),
        "fences_added": sum(r.get("fences_added", 0) for r in results.values()),
        "residue": sum(e.get("residue", 0) for e in entries),
        "peak_rss_mb": max((r["peak_rss_mb"] for r in results.values()), default=0),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="PTX files (default: corpus/out/*/*.ptx)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT, help=f"JSON output (default {OUT.relative_to(ROOT)})")
    parser.add_argument("--no-pairs", action="store_true", help="skip the pair checks")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    files = corpus_files(args.files)
    results = json.loads(out.read_text())["files"] if args.files and out.exists() else {}
    print(f"{'file':58s} {'ents':>4s} {'hard':>5s} {'cut':>7s} {'fences':>7s} {'before':>7s}"
          f" {'resid':>6s} {'after':>6s} {'time_s':>8s} {'ptxas':>7s} {'rss_mb':>7s}", flush=True)
    for path in files:
        try:
            name = str(path.relative_to(ROOT))
        except ValueError:
            name = str(path)
        try:
            r = check_file(path, not args.no_pairs)
        except Exception as err:                   # the parse itself failed
            r = {"entries": {}, "ok": False, "peak_rss_mb": 0, "exception": f"{type(err).__name__}: {err}"}
        results[name] = r
        print(file_row(name, r) + (f"  {r['exception']}" if "exception" in r else ""), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"files": results, "summary": summarize(results)}, indent=1))
    s = summarize(results)
    print(f"{s['files']} files, {s['entries']} entries: {len(s['failed_files'])} failed files, "
          f"{s['ptxas_failures']} ptxas failures, {s['cuttable']} cuttable edges, {s['fences_added']} fences "
          f"added, residue {s['residue']}; peak RSS {s['peak_rss_mb']:.0f} MB -> {out}")
    ok = not s["failed_files"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
