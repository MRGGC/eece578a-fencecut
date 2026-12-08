#!/usr/bin/env python3
"""The P2 corpus gate: build the fence graph of every kernel entry and check it.

    scripts/capped.sh .venv/bin/python scripts/check_graph.py              # every corpus/out/*/*.ptx
    scripts/capped.sh .venv/bin/python scripts/check_graph.py FILE.ptx ...  # some files (merged into the JSON)
    ... check_graph.py --out /tmp/x.json FILE.ptx                             # elsewhere

Streams: one file is parsed, checked and dropped before the next. Results go to
results/graph-stats.json (rewritten after each file, so a crash keeps what was done).

Per entry:
  hard checks (exit status 1 if any fails)
    partition     every instruction is in exactly one basic block, and block_of agrees
    unresolved    zero branch targets or jump-table labels that do not resolve
    exception     building the graph or computing the pairs raised
  reported, not hard
    counts        the graph's side tables against corpus/inventory.py's textual counts (mapping below)
    waits         every mbarrier.try_wait/test_wait that is not in a spin block (with its line)
    mma           MMA sinks per marker tag (W1-marked, W1-unmarked, TC1-...)
    unverified    the kernel-level 'unverified' notes; other notes counted by kind
    graph         node and edge counts by kind; unfenced_pairs (space cta) and the first few pairs
    cost          build time and pairs time per entry; peak RSS after each file; fingerprint(fg)

Count mapping (inventory column <- what the graph counts; one per instruction):
  tma_ld    <- sinks of kind tma_load. Both: cp.async.bulk[.tensor] from global into shared
               (multicast included). Neither counts bulk_s2s, cp.reduce.async.bulk or prefetch.
  tma_st    <- sinks of kind tma_store (cp.async.bulk[.tensor] from shared to global).
  cp_async  <- events with Event.cpasync (non-bulk cp.async.ca/cg issues). The graph's cp.async
               sources sit at the completions (waits, mbarrier arrives), not at the issues, so the
               issue count comes from the classifier; each issue must also be an in(k) node.
  wgmma     <- sinks of kind wgmma.
  tc05      <- sinks of kind tcgen05_mma or tcgen05_cp.
  fence     <- every entry of fg.fences, two-way and one-way: the inventory counts every opcode
               starting with fence.proxy.async, which includes fence.proxy.async::generic.*.
  smem_st   <- sources of kind plain, not generic, that write (rw 'w' or 'rw'): st/atom/red with a
               .shared space, stmatrix. The inventory puts atom/red under smem_st only.
  smem_ld   <- sources of kind plain, not generic, that only read (rw 'r'): ld.shared, ldmatrix.
  cluster   not compared (the inventory counts spellings; the graph tags remote-capable edges by
            mapa provenance, multicast, cta_group::2 and barrier.cluster).
Known differences that show up as mismatches, on purpose: st.async / red.async (inventory smem_st,
classifier unmodelled); a cp.async.bulk spelled with an unusual space order.
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import resource
import sys
import time
import traceback
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.inventory import COLUMNS, kind  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.graph import build_graph, fingerprint, unfenced_pairs  # noqa: E402
from fencecut.ptx import parse_file  # noqa: E402
from fencecut.sync import mma_markers  # noqa: E402

OUT = ROOT / "results" / "graph-stats.json"
COMPARED = ["tma_ld", "tma_st", "cp_async", "wgmma", "tc05", "fence", "smem_st", "smem_ld"]
WAITS = ("mbarrier.try_wait", "mbarrier.test_wait")
PAIRS_KEPT = 20


# ---- the checks, each on plain objects so they can be tested without the corpus

def partition_problems(cfg) -> list[str]:
    """Instructions in no block or in several, and block_of entries that disagree."""
    n = len(cfg.instrs)
    cover = [0] * n
    problems = []
    for blk in cfg.blocks:
        for i in range(blk.first, blk.last + 1):
            if not 0 <= i < n:
                problems.append(f"block {blk.id} covers index {i} outside 0..{n - 1}")
                continue
            cover[i] += 1
            if i < len(cfg.block_of) and cfg.block_of[i] != blk.id:
                problems.append(f"instr {i}: block_of {cfg.block_of[i]}, but inside block {blk.id}")
    if len(cfg.block_of) != n:
        problems.append(f"block_of has {len(cfg.block_of)} entries for {n} instructions")
    for i, c in enumerate(cover):
        if c != 1:
            problems.append(f"instr {i} (line {cfg.instrs[i].line}) is in {c} blocks")
    return problems


def inventory_counts(func) -> dict[str, int]:
    """corpus/inventory.py's textual counts for one function."""
    row = dict.fromkeys(COLUMNS, 0)
    for s in func.instrs():
        for k in kind(s.op):
            row[k] += 1
    return row


def graph_counts(fg) -> dict[str, int]:
    """The same columns, counted from the fence graph (see the mapping in the module docstring)."""
    sinks = Counter(s.kind for s in fg.sinks)
    plain = {s.instr: s.rw for s in fg.sources if s.kind == "plain" and not s.generic}
    return {
        "tma_ld": sinks["tma_load"],
        "tma_st": sinks["tma_store"],
        "cp_async": sum(e.cpasync for e in fg.classified.events),
        "wgmma": sinks["wgmma"],
        "tc05": sinks["tcgen05_mma"] + sinks["tcgen05_cp"],
        "fence": len({f.instr for f in fg.fences}),
        "smem_st": sum("w" in rw for rw in plain.values()),
        "smem_ld": sum(rw == "r" for rw in plain.values()),
    }


def count_mismatches(inventory: dict, ours: dict) -> dict[str, list[int]]:
    """column -> [inventory, graph] wherever they differ."""
    return {c: [inventory[c], ours[c]] for c in COMPARED if inventory[c] != ours[c]}


def cpasync_issues_missing(fg) -> list[int]:
    """Lines of cp.async issues that have no in(k) node."""
    return [s.line for k, (s, e) in enumerate(zip(fg.classified.instrs, fg.classified.events))
            if e.cpasync and ("in", k) not in fg.g]


def waits_outside_spin(cfg, instrs) -> list[list]:
    """[line, opcode] of every try_wait/test_wait whose block is not a spin block."""
    return [[s.line, s.op] for i, s in enumerate(instrs)
            if s.op.startswith(WAITS) and not cfg.blocks[cfg.block_of[i]].spin]


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)   # Linux: KiB


# ---- one entry, one file

def w1_marked_without_group(fg) -> list[int]:
    """Lines of W1-marked wgmma sinks whose marker is in another block, so no mma_group region
    protects them from a new fence (review S4, 2026-12-03). Expected: none in the corpus."""
    lines = [s.line for s in fg.classified.instrs]
    return [lines[k] for k, info in mma_markers(fg.cfg, fg.classified).items()
            if info.tag == "W1-marked" and not info.forbidden]


def check_entry(mod, func, symbols) -> dict:
    r = {"ok": False}
    inventory = inventory_counts(func)
    try:
        t0 = time.perf_counter()
        fg = build_graph(mod, func, (set(symbols[0]), set(symbols[1])))
        r["build_s"] = round(time.perf_counter() - t0, 3)
        lines = [s.line for s in fg.classified.instrs]
        r["instructions"] = len(lines)
        r["blocks"] = len(fg.cfg.blocks)
        r["partition"] = partition_problems(fg.cfg)[:20]
        r["unresolved"] = [[lines[i], label] for i, label in fg.cfg.unresolved]
        ours = graph_counts(fg)
        r["counts"] = {"inventory": {c: inventory[c] for c in COMPARED}, "graph": ours}
        r["mismatches"] = count_mismatches(inventory, ours)
        r["cpasync_issue_not_node"] = cpasync_issues_missing(fg)
        r["waits_outside_spin"] = waits_outside_spin(fg.cfg, fg.classified.instrs)
        r["mma"] = dict(Counter(s.marker for s in fg.sinks if s.marker))
        r["w1_marked_no_group"] = w1_marked_without_group(fg)
        r["unverified"] = [[n.detail, None if n.instr is None else lines[n.instr]] for n in fg.unverified]
        r["notes"] = dict(Counter(n.kind for n in fg.notes if n.kind != "unverified"))
        r["nodes"] = dict(Counter(n[0] if isinstance(n, tuple) else str(n) for n in fg.g))
        r["edges"] = dict(Counter(d.get("kind", "?") for *_, d in fg.g.edges(data=True)))
        r["n_nodes"], r["n_edges"] = fg.g.number_of_nodes(), fg.g.number_of_edges()
        r["sources"], r["sinks"], r["fences"] = len(fg.sources), len(fg.sinks), len(fg.fences)
        t0 = time.perf_counter()
        pairs = unfenced_pairs(fg, "cta")
        r["pairs_s"] = round(time.perf_counter() - t0, 3)
        r["unfenced_pairs"] = len(pairs)
        r["pairs"] = [[lines[a], lines[b]] for a, b in sorted(pairs)[:PAIRS_KEPT]]
        r["fingerprint"] = fingerprint(fg)
        r["ok"] = not r["partition"] and not r["unresolved"]
    except Exception as err:                       # recorded as a hard failure; go on with the next
        r["exception"] = f"{type(err).__name__}: {err}"
        r["traceback"] = traceback.format_exc(limit=6)
    return r


def check_file(path: pathlib.Path) -> dict:
    mod = parse_file(path)
    symbols = module_symbols(mod)
    entries = {f.name: check_entry(mod, f, symbols) for f in mod.entries()}
    del mod
    gc.collect()
    return {"entries": entries, "peak_rss_mb": peak_rss_mb()}


# ---- driver

def corpus_files(args: list[str]) -> list[pathlib.Path]:
    if args:
        return [pathlib.Path(a).resolve() for a in args]
    return sorted((ROOT / "corpus" / "out").glob("*/*.ptx"))


def file_row(name: str, r: dict) -> tuple[str, bool]:
    entries = r["entries"].values()
    ok = all(e["ok"] for e in entries)
    mism = sum(bool(e.get("mismatches")) for e in entries)
    pairs = sum(e.get("unfenced_pairs", 0) for e in entries)
    build = sum(e.get("build_s", 0) + e.get("pairs_s", 0) for e in entries)
    unver = sum(len(e.get("unverified", [])) for e in entries)
    waits = sum(len(e.get("waits_outside_spin", [])) for e in entries)
    line = (f"{name[-58:]:58s} {len(r['entries']):4d} {'ok' if ok else 'FAIL':>5s} {mism:5d} {unver:5d}"
            f" {waits:5d} {pairs:7d} {build:8.2f} {r['peak_rss_mb']:8.0f}")
    return line, ok


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="PTX files (default: corpus/out/*/*.ptx)")
    parser.add_argument("--out", type=pathlib.Path, default=OUT, help=f"JSON output (default {OUT.relative_to(ROOT)})")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    files = corpus_files(args.files)
    merged = args.files and out.exists()
    results = json.loads(out.read_text())["files"] if merged else {}
    print(f"{'file':58s} {'ents':>4s} {'hard':>5s} {'mism':>5s} {'unver':>5s} {'waits':>5s}"
          f" {'unfenced':>7s} {'time_s':>8s} {'rss_mb':>8s}", flush=True)
    all_ok = True
    for path in files:
        try:
            name = str(path.relative_to(ROOT))
        except ValueError:
            name = str(path)
        try:
            r = check_file(path)
        except Exception as err:                   # the parse itself failed
            r = {"entries": {}, "peak_rss_mb": peak_rss_mb(), "exception": f"{type(err).__name__}: {err}"}
        results[name] = r
        line, ok = file_row(name, r)
        ok = ok and "exception" not in r
        all_ok &= ok
        print(line + ("" if "exception" not in r else f"  {r['exception']}"), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"files": results, "summary": summarize(results)}, indent=1))
    s = summarize(results)
    print(f"{s['files']} files, {s['entries']} entries: {s['hard_failures']} hard failures, "
          f"{s['entries_with_mismatches']} entries with count mismatches, {s['unverified']} unverified notes, "
          f"{s['waits_outside_spin']} waits outside spin loops, {s['unfenced_pairs']} unfenced pairs; "
          f"peak RSS {s['peak_rss_mb']:.0f} MB -> {out}")
    print("PASS" if all_ok else "FAIL (hard checks)")
    return 0 if all_ok else 1


def summarize(results: dict) -> dict:
    entries = [e for r in results.values() for e in r["entries"].values()]
    mma = Counter()
    for e in entries:
        mma.update(e.get("mma", {}))
    return {
        "files": len(results),
        "entries": len(entries),
        "hard_failures": sum(not e["ok"] for e in entries) + sum("exception" in r for r in results.values()),
        "entries_with_mismatches": sum(bool(e.get("mismatches")) for e in entries),
        "unverified": sum(len(e.get("unverified", [])) for e in entries),
        "waits_outside_spin": sum(len(e.get("waits_outside_spin", [])) for e in entries),
        "mma": dict(mma),
        "w1_marked_no_group": sum(len(e.get("w1_marked_no_group", [])) for e in entries),
        "unfenced_pairs": sum(e.get("unfenced_pairs", 0) for e in entries),
        "peak_rss_mb": max((r["peak_rss_mb"] for r in results.values()), default=0),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
