"""Command line: fencecut classify | cfg | graph | check | repair | optimize.

    fencecut classify FILE [--entry NAME] [--json]     counts of sources, sinks, fences and syncs
    fencecut cfg FILE --entry NAME                     basic blocks, loops, spin loops, critical edges
    fencecut graph FILE [--entry NAME] [--stats] [--dot OUT.dot] [--png OUT.png] [--full]
    fencecut check FILE [--entry NAME] [--reading R] [--json OUT] [--no-address] [--findings K]
                                                       the checker: verdicts, findings, fences
    fencecut repair FILE -o OUT [--mode M] [--verify] [--ptxas] [--sass] [--table JSON]
                                                       add the cheapest fences (keeps every fence)
    fencecut optimize FILE -o OUT [--mode M] [...] [--split-unqualified]
                                                       delete owned fences and re-place them
                                                       (evaluation: what the relaxed rule is worth)
    fencecut repair|optimize FILE -o OUT --mode relaxed|strict --profile P.json [--profile P2.json]
                         [--map MAP.json] [--score-profile S.json ...]
                                                       profiled weights: the cut minimizes the
                                                       measured fence executions, then static units
    fencecut instrument FILE -o OUT.ptx --map MAP.json [...]
                                                       the profiling copy (fencecut/profile.py)

`--entry` takes the exact name or a unique substring of it. With several matches the candidates
are listed and the command fails.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter

from .classify import classify_function, module_symbols
from .ptx import parse_file
from .reach import LEVELS


class CliError(Exception):
    pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fencecut", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classify", help="per-entry counts of sources, sinks, fences, syncs")
    p.add_argument("file")
    p.add_argument("--entry", help="entry name or unique substring (default: every entry)")
    p.add_argument("--json", action="store_true", help="print the counts as JSON")
    p.set_defaults(run=cmd_classify)

    p = sub.add_parser("cfg", help="basic blocks of one entry")
    p.add_argument("file")
    p.add_argument("--entry", help="entry name or unique substring (needed if the file has several)")
    p.set_defaults(run=cmd_cfg)

    p = sub.add_parser("graph", help="build the fence graph")
    p.add_argument("file")
    p.add_argument("--entry", help="entry name or unique substring (default: every entry)")
    p.add_argument("--stats", action="store_true", help="node/edge counts, side tables, unfenced pairs")
    p.add_argument("--dot", help="write the DOT view of one entry to this file")
    p.add_argument("--png", help="also render it with graphviz `dot -Tpng` to this file")
    p.add_argument("--full", action="store_true", help="draw every node (no contraction)")
    p.add_argument("--no-witness", action="store_true", help="do not highlight the unfenced witness paths")
    p.set_defaults(run=cmd_graph)

    p = sub.add_parser("check", help="check the proxy fences (verdicts, findings, fence classes)")
    p.add_argument("file")
    p.add_argument("--entry", help="entry name or unique substring (default: every entry)")
    p.add_argument("--reading", default="all", choices=("relaxed", "strict", "issuer", "defensive", "all"),
                   help="which reading(s) to run (default all; defensive = strict + issuer)")
    p.add_argument("--json", help="also write the reports as JSON lines to this file")
    p.add_argument("--no-address", action="store_true",
                   help="skip the address analysis (no may-alias / one-location-only tags; faster)")
    p.add_argument("--no-explain", action="store_true", help="skip fence classes and triage hints")
    p.add_argument("--findings", type=int, default=8, help="findings printed per reading (default 8)")
    p.add_argument("--async-generic", action="store_true",
                   help="also run the async->generic check (warnings: writes that only a rule "
                        "stronger than the path rule orders after an async read)")
    p.set_defaults(run=cmd_check)

    from .place import MODES
    for name, help_ in (
            ("repair", "keep every fence; add the cheapest fences closing the open routes"),
            ("optimize", "delete the fences fencecut owns, then re-place them all (used in the evaluation)")):
        p = sub.add_parser(name, help=help_)
        p.add_argument("file")
        p.add_argument("-o", "--output", required=True, help="the output PTX")
        p.add_argument("--entry", help="entry name or unique substring (default: every entry)")
        p.add_argument("--mode", choices=MODES, default="relaxed",
                       help="reading / placement (default relaxed: the path-rule minimum cut; at-use: a "
                            "fence before each flagged sink, the checker's repair)")
        p.add_argument("--verify", action="store_true",
                       help="statement diff and checker rerun on the output")
        p.add_argument("--ptxas", action="store_true",
                       help="with --verify: assemble input and output with ptxas -arch=<.target>")
        p.add_argument("--sass", action="store_true",
                       help="with --ptxas: the SASS position check of the inserted fences")
        p.add_argument("--table", help="append one JSON row per entry to this file")
        p.add_argument("--ntid", type=int, help="CTA size for the weights when .reqntid/.maxntid is absent")
        p.add_argument("--no-predicated", action="store_true",
                       help="never place a predicated '@p fence' (ablation)")
        p.add_argument("--no-milp", action="store_true",
                       help="do not certify a multi-commodity cut with the exact MILP (when cost > LB)")
        p.add_argument("--profile", action="append", default=[], metavar="P.json",
                       help="weight the cut by this profile (repeat: trained on the union of "
                            "the shapes); modes relaxed and strict only; implies --no-milp")
        p.add_argument("--score-profile", action="append", default=[], metavar="P.json",
                       help="also report the dynamic fence count under this profile (any mode; "
                            "the placement is unchanged)")
        p.add_argument("--map", metavar="MAP.json",
                       help="the profiles' MAP.json (default: MAP.json next to the first profile)")
        if name == "optimize":
            p.add_argument("--split-unqualified", action="store_true",
                           help="split unqualified fence.proxy.async into .shared::cta (owned) + "
                                ".global (F4; off by default: ptxas then drops its MEMBAR.ALL.GPU)")
        p.set_defaults(run=cmd_place, operation=name)

    _add_instrument(sub)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except CliError as err:
        print(f"fencecut: {err}", file=sys.stderr)
        return 2
    except NotImplementedError as err:
        print(f"fencecut: not implemented yet ({err})", file=sys.stderr)
        return 3


def _add_instrument(sub) -> None:
    """`fencecut instrument` (P7, fencecut/profile.py), if that module loads; else a stub that
    says why. Its command function is imported only when it runs."""
    try:
        from .profile import add_instrument_parser
    except Exception as err:                       # noqa: BLE001 (another agent's module)
        reason = repr(err)
        p = sub.add_parser("instrument", help="profiling copy (unavailable)")
        p.add_argument("rest", nargs=argparse.REMAINDER)

        def unavailable(args) -> int:
            raise CliError(f"instrument is unavailable: fencecut.profile does not load ({reason})")
        p.set_defaults(run=unavailable)
        return
    p = add_instrument_parser(sub) or sub.choices.get("instrument")
    if p is not None and p.get_default("run") is None:
        def run(args) -> int:
            from .profile import cmd_instrument
            return cmd_instrument(args)
        p.set_defaults(run=run)


def select_entries(mod, name: str | None, single: bool = False) -> list:
    """The entries named by `name` (exact, else substring). With `single`, exactly one is needed."""
    entries = mod.entries()
    if name is not None:
        exact = [f for f in entries if f.name == name]
        entries = exact or [f for f in entries if name in f.name]
        if not entries:
            raise CliError(f"no entry matches {name!r}")
    if len(entries) > 1 and (single or name is not None and not exact):
        listing = "\n".join(f"  {f.name}" for f in entries[:40])
        if len(entries) > 40:
            listing += f"\n  ... {len(entries) - 40} more"
        raise CliError(f"{len(entries)} entries match{f' {name!r}' if name else ''}; pick one with --entry:\n{listing}")
    if not entries:
        raise CliError("the file has no .entry")
    return entries


# ---- classify

def classify_counts(c) -> dict:
    """Counts over one Classified function, from the documented Event fields."""
    sources, sinks, fences, syncs = Counter(), Counter(), Counter(), Counter()
    cpasync, markers, unmodelled = Counter(), Counter(), Counter()
    for s, e in zip(c.instrs, c.events):
        if e.is_source:
            sources["total"] += 1
            sources["w" if e.src_w else "r"] += 1
            sources["generic"] += e.generic
            sources["maybe"] += e.maybe
            sources["cluster"] += e.src_cluster
            sources[f"kind:{e.src_kind or 'plain'}"] += 1
        if e.is_sink:
            sinks[e.sink_kind or "?"] += 1
            sinks[f"{e.sink_kind or '?'}:cluster"] += e.sink_cluster
        if e.fence:
            fences[_covers(e.fence)] += 1
        if e.fence_uni:
            fences[f"one-way {e.fence_uni}"] += 1
        if (e.fence or e.fence_uni) and s.pred:
            fences["predicated"] += 1
        if e.rel or e.acq:
            kind = e.sync or "?"
            syncs[kind] += 1
            syncs[f"{kind}:rel"] += e.rel
            syncs[f"{kind}:acq"] += e.acq
            syncs[f"{kind}:cluster"] += e.sync_cluster
            syncs[f"{kind}:relaxed"] += e.sync_relaxed
        cpasync["issue"] += e.cpasync
        cpasync["wait"] += e.cpasync_wait
        cpasync["mbarrier_arrive"] += e.cpasync_mbar
        cpasync["bulk_wait"] += e.bulk_wait
        cpasync["bulk_wait_restrict"] += e.bulk_wait_restrict
        if e.issue_marker:
            markers[e.issue_marker] += 1
        markers["wgmma.commit_group"] += e.mma_commit
        if e.unmodelled:
            unmodelled[e.unmodelled] += 1
    clean = lambda counter: {k: v for k, v in sorted(counter.items()) if v}
    return {"instructions": len(c.instrs), "events": sum(e.is_event for e in c.events),
            "sources": clean(sources), "sinks": clean(sinks), "fences": clean(fences),
            "syncs": clean(syncs), "cp_async": clean(cpasync), "markers": clean(markers),
            "unmodelled": clean(unmodelled)}


def _covers(fence) -> str:
    return "+".join(c for c in ("cta", "cluster", "global") if c in fence)


def cmd_classify(args) -> int:
    mod = parse_file(args.file)
    symbols = module_symbols(mod)
    table = {}
    for f in select_entries(mod, args.entry):
        table[f.name] = classify_counts(classify_function(mod, f, _copy(symbols)))
    if args.json:
        print(json.dumps(table, indent=1))
        return 0
    for name, row in table.items():
        print(f"{name}: {row['instructions']} instructions, {row['events']} events")
        for section in ("sources", "sinks", "fences", "syncs", "cp_async", "markers", "unmodelled"):
            print(f"  {section + ':':12s}{_format_counts(section, row[section])}")
    return 0


def _format_counts(section: str, counts: dict) -> str:
    if not counts:
        return "-"
    if section == "sinks":
        return ", ".join(f"{k} {v}" + (f" (cluster {counts[k + ':cluster']})" if counts.get(k + ":cluster") else "")
                         for k, v in counts.items() if ":" not in k)
    if section == "syncs":
        parts = []
        for k, v in counts.items():
            if ":" not in k:
                extra = ", ".join(f"{q} {counts[f'{k}:{q}']}" for q in ("rel", "acq", "cluster", "relaxed")
                                  if counts.get(f"{k}:{q}"))
                parts.append(f"{k} {v} ({extra})")
        return ", ".join(parts)
    if section == "unmodelled":
        return "; ".join(f"{k} x{v}" for k, v in counts.items())
    return ", ".join(f"{k} {v}" for k, v in counts.items())


def _copy(symbols):
    """module_symbols' sets are extended per function by the classifier: give each its own copy."""
    return set(symbols[0]), set(symbols[1])


# ---- cfg

def cmd_cfg(args) -> int:
    from .cfg import EXIT, build_cfg
    mod = parse_file(args.file)
    f = select_entries(mod, args.entry, single=True)[0]
    c = classify_function(mod, f, module_symbols(mod))
    cfg = build_cfg(f, c.instrs, c.events)
    name = lambda b: "EXIT" if b == EXIT else f"B{b}"
    print(f"{f.name}: {len(cfg.instrs)} instructions, {len(cfg.blocks)} blocks")
    for blk in cfg.blocks:
        first, last = cfg.instrs[blk.first].line, cfg.instrs[blk.last].line
        flags = (f" depth {blk.depth}" if blk.depth else "") + (" spin" if blk.spin else "")
        succ = ", ".join(f"{name(s.dst)}({s.via}{' ' + s.label if s.label else ''})" for s in blk.succ)
        print(f"  B{blk.id:<4d} lines {first}-{last}{flags}  -> {succ or '-'}")
    critical = cfg.critical_edges()
    print(f"critical edges: {len(critical)}")
    for b, s in critical:
        at = f" (line {cfg.instrs[s.branch].line})" if s.branch is not None else ""
        print(f"  B{b} -> {name(s.dst)} via {s.via}{at}")
    if cfg.unresolved:
        print(f"UNRESOLVED: " + ", ".join(f"{lab} (line {cfg.instrs[i].line})" for i, lab in cfg.unresolved))
    return 0


# ---- graph

def cmd_graph(args) -> int:
    from . import graph
    mod = parse_file(args.file)
    entries = select_entries(mod, args.entry, single=bool(args.dot or args.png))
    symbols = module_symbols(mod)
    for f in entries:
        fg = graph.build_graph(mod, f, _copy(symbols))
        pairs = _try(graph.unfenced_pairs, fg)
        if args.stats:
            print_stats(fg, pairs, _try(graph.fingerprint, fg))
        elif not (args.dot or args.png):
            print(summary_line(fg, pairs))
        if args.dot or args.png:
            write_dot(fg, pairs, args)
    return 0


def _try(fn, *args):
    """fn(*args), or None while that part of graph.py is still a stub."""
    try:
        return fn(*args)
    except NotImplementedError:
        return None


def node_counts(g) -> tuple[Counter, Counter]:
    nodes = Counter(n[0] if isinstance(n, tuple) else str(n) for n in g)
    edges = Counter(d.get("kind", "?") for _, _, d in g.edges(data=True))
    return nodes, edges


def summary_line(fg, pairs) -> str:
    g = fg.g
    unfenced = "?" if pairs is None else len(pairs)
    return (f"{fg.func.name}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges, "
            f"{len(fg.sources)} sources, {len(fg.sinks)} sinks, {len(fg.fences)} fences, "
            f"{len(fg.unverified)} unverified, {unfenced} unfenced pairs")


def print_stats(fg, pairs, fp=None, witnesses: int = 5) -> None:
    g = fg.g
    nodes, edges = node_counts(g)
    cuttable = sum(1 for *_, d in g.edges(data=True) if d.get("cuttable") and not d.get("forbidden"))
    forbidden = Counter(d["forbidden"] for *_, d in g.edges(data=True) if d.get("forbidden"))
    print(f"{fg.func.name}")
    print(f"  nodes     {g.number_of_nodes()}: " + ", ".join(f"{k} {v}" for k, v in sorted(nodes.items())))
    print(f"  edges     {g.number_of_edges()}: " + ", ".join(f"{k} {v}" for k, v in sorted(edges.items())))
    print(f"            cuttable {cuttable}" + "".join(f", forbidden {k} {v}" for k, v in sorted(forbidden.items())))
    src = Counter(f"{s.kind}/{s.rw}" + ("/generic" if s.generic else "") + ("/maybe" if s.maybe else "")
                  + ("/cluster" if s.cluster else "") for s in fg.sources)
    snk = Counter(s.kind + (f"/{s.marker}" if s.marker else "") + ("/cluster" if s.cluster else "")
                  for s in fg.sinks)
    fen = Counter((_covers(f.covers) or f"one-way {f.uni}") + (" predicated" if f.predicated else "")
                  for f in fg.fences)
    hubs = sorted((n for n in g if isinstance(n, tuple) and n[0] == "hub"), key=str)
    print(f"  sources   {len(fg.sources)}: " + _join(src))
    print(f"  sinks     {len(fg.sinks)}: " + _join(snk))
    print(f"  fences    {len(fg.fences)}: " + _join(fen))
    print(f"  syncs     releases {len(fg.releases)}, acquires {len(fg.acquires)}")
    print(f"  hubs      {len(hubs)}: " + ", ".join(
        f"{' '.join(map(str, h[1:]))} (in {g.in_degree(h)}, out {g.out_degree(h)})" for h in hubs))
    print(f"  notes     {len(fg.notes)}: " + _join(Counter(n.kind for n in fg.notes)))
    for n in fg.unverified:
        print(f"    unverified: {n.detail}" + (f" (line {line_of(fg, n.instr)})" if n.instr is not None else ""))
    if pairs is None:
        print("  unfenced  ? (graph.unfenced_pairs not implemented)")
    else:
        print(f"  unfenced  {len(pairs)} pairs (cta)")
        for (a, b), path in sorted(pairs.items())[:witnesses]:
            print(f"    {line_of(fg, a)} -> {line_of(fg, b)}: {witness_text(fg, path)}")
        if len(pairs) > witnesses:
            print(f"    ... {len(pairs) - witnesses} more")
    if fp is not None:
        print(f"  fingerprint {fp}")


def _join(counter: Counter) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "-"


def line_of(fg, k: int) -> int:
    return fg.classified.instrs[k].line


def witness_text(fg, path) -> str:
    """A witness path as PTX lines and hubs: '248 -> 292 -> [bar 0] -> 292 -> 212'."""
    out = []
    for n in path:
        kind = n[0] if isinstance(n, tuple) else n
        if kind in ("in", "out"):
            item = str(line_of(fg, n[1]))
        elif kind == "hub":
            item = "[" + " ".join(map(str, n[1:])) + "]"
        elif kind == "ca_mbar":
            item = f"[cp.async@{line_of(fg, n[1])}]"
        else:
            continue
        if not out or out[-1] != item:
            out.append(item)
    return " -> ".join(out)


# ---- check

READING_SETS = {"relaxed": ("relaxed",), "strict": ("strict",), "issuer": ("issuer",),
                "defensive": ("strict", "issuer"), "all": ("relaxed", "strict", "issuer")}


def line_info(mod, func):
    """srcloc.LineInfo for one function, or None if it cannot be built."""
    try:
        from .srcloc import LineInfo
        return LineInfo(mod, func)
    except NotImplementedError:
        return None


def finding_json(fg, f, lines=None, tiers=None) -> dict:
    """One check.Finding as plain JSON, with PTX lines, opcodes and source locations."""
    instr = fg.classified.instrs
    where = (lambda k: lines.where(k)) if lines is not None else (lambda k: "")
    return {
        "reading": f.reading, "kind": f.kind, "cls": f.cls, "layer": f.layer, "scope": f.scope,
        "target": {"line": instr[f.target].line, "op": instr[f.target].op, "where": where(f.target)},
        "via": None if f.via is None else {"line": instr[f.via].line, "op": instr[f.via].op,
                                           "where": where(f.via)},
        "sources": [{"line": instr[k].line, "op": instr[k].op, "where": where(k),
                     **({"tier": tiers.get(k)} if tiers is not None else {})} for k in f.sources],
        "tags": sorted(f.tags), "triage": f.triage, "witness": witness_text(fg, f.witness),
        **({"frames": {"source": frame_list(lines, f.sources[0]) if f.sources else [],
                       "target": frame_list(lines, f.target)}} if lines is not None else {}),
    }


def frame_list(lines, k: int) -> list[str]:
    """Every source frame of instruction k, innermost first, as 'path:line' (paths relative to the
    module's common source root when possible)."""
    root = getattr(lines, "_root", "")
    cut = lambda path: path[len(root) + 1:] if root and path.startswith(root + os.sep) else path
    return [f"{cut(path)}:{line}" for path, line in lines.frames(k)]


def report_json(fg, report, lines=None) -> dict:
    """One check.Report as compact JSON (one line of results/checker.jsonl).

    Findings refer to instructions by PTX line. Each distinct source list is stored once in
    `source_sets` (findings give its index): Issuer findings repeat the same sources for every
    (acquire, sink). `instrs` maps every referenced line to its opcode, innermost source line and
    tier; `frames` (the whole inlining chain) only for targets, vias and each finding's first source.
    The full form of one finding is cli.finding_json."""
    tiers = report.tiers() if "relaxed" in report.verdict else {}
    instr = fg.classified.instrs
    where = (lambda k: lines.where(k)) if lines is not None else (lambda k: "")
    sets: dict[tuple, int] = {}
    table: dict[int, dict] = {}

    def ref(k: int, frames: bool = False) -> int:
        s = instr[k]
        row = table.setdefault(s.line, {"op": s.op, "where": where(k),
                                        **({"tier": tiers[k]} if k in tiers else {})})
        if frames and lines is not None and "frames" not in row:
            row["frames"] = frame_list(lines, k)
        return s.line

    findings = []
    for f in report.findings:
        key = tuple(f.sources)
        if key not in sets:
            sets[key] = len(sets)
            for i, k in enumerate(f.sources):
                ref(k, frames=i == 0)
        else:
            ref(f.sources[0], frames=True)
        findings.append({
            "reading": f.reading, "kind": f.kind, "cls": f.cls, "layer": f.layer, "scope": f.scope,
            "target": ref(f.target, frames=True),
            "via": None if f.via is None else ref(f.via, frames=True),
            "sources": sets[key], "n_sources": len(f.sources), "first_source": instr[f.sources[0]].line,
            "tags": sorted(f.tags), "triage": f.triage,
            "witness": short_witness(witness_text(fg, f.witness)),
        })
    return {
        "file": report.file, "entry": report.entry, "arch": report.arch, "verdict": report.verdict,
        "findings": findings,
        "source_sets": [[instr[k].line for k in key] for key in sets],
        "instrs": {str(line): row for line, row in sorted(table.items())},
        "fences": [{"line": instr[fi.instr].line, "class": fi.cls, "reason": fi.reason}
                   for fi in report.fences],
        "notes": [{"kind": n.kind, "detail": n.detail,
                   "line": None if n.instr is None else instr[n.instr].line} for n in report.notes],
        "residue": report.residue, "counts": {str(k): v for k, v in report.counts.items()},
        **({} if report.async_generic is None else {"async_generic": {
            "findings": [{"op": ref(f.op, frames=True), "wait": ref(f.wait),
                          "writes": [ref(k) for k in f.writes], "may_alias": len(f.may_alias),
                          "first_write": ref(f.writes[0], frames=True),
                          "witness": short_witness(witness_text(fg, f.witness))}
                         for f in report.async_generic.findings],
            "no_wait": [ref(k) for k in report.async_generic.no_wait]}}),
    }


def short_witness(text: str, keep: int = 4) -> str:
    """A witness 'a -> b -> ...' cut to its first and last `keep` steps when it is long."""
    steps = text.split(" -> ")
    if len(steps) <= 2 * keep + 1:
        return text
    return " -> ".join(steps[:keep] + [f"... ({len(steps) - 2 * keep} steps)"] + steps[-keep:])


def frames_text(lines, k: int, depth: int = 4) -> str:
    """'innermost path:line < caller file:line < ...' for instruction k (outer frames by file name)."""
    frames = lines.frames(k)
    if not frames:
        return ""
    outer = [f"{os.path.basename(path)}:{line}" for path, line in frames[1:depth]]
    more = " < ..." if len(frames) > depth else ""
    return " < ".join([lines.where(k)] + outer) + more


def print_report(fg, report, lines=None, shown: int = 8) -> None:
    instr = fg.classified.instrs
    where = (lambda k: lines.where(k)) if lines is not None else (lambda k: "")
    print(report.entry)
    print("  verdict   " + ", ".join(f"{r} {v}" for r, v in report.verdict.items()))
    tiers = report.tiers() if "relaxed" in report.verdict else {}
    for reading in ("relaxed", "strict", "issuer"):
        found = [f for f in report.findings if f.reading == reading]
        if reading not in report.verdict:
            continue
        pairs = Counter((f.cls, f.layer) for f in found for _ in f.sources)
        summary = ", ".join(f"{c} {l} {n}" for (c, l), n in sorted(pairs.items())) or "-"
        print(f"  {reading:9s} {len(found)} findings ({summary})")
        order = sorted(found, key=lambda f: ("alt-route-fenced" in f.tags, f.scope != "cta",
                                             LEVELS.index(f.layer), f.cls, instr[f.target].line))
        for f in order[:shown]:
            tier = min((tiers.get(k, 9) for k in f.sources), default=9)
            label = f"tier {tier}" if tier < 9 else f.kind
            srcs = ", ".join(str(instr[k].line) for k in f.sources[:6]) + (" ..." if len(f.sources) > 6 else "")
            via = f" via {instr[f.via].line}" if f.via is not None else ""
            print(f"    [{label}] {f.kind} {f.cls} layer {f.layer}{' scope ' + f.scope if f.scope != 'cta' else ''}: "
                  f"{instr[f.target].op} @{instr[f.target].line}{via} <- {len(f.sources)} source(s) {srcs}")
            if f.tags or f.triage:
                print(f"        tags {', '.join(sorted(f.tags)) or '-'}" + (f"; triage {f.triage}" if f.triage else ""))
            print(f"        witness {short_witness(witness_text(fg, f.witness))}")
            if lines is not None:
                src = frames_text(lines, f.sources[0]) if f.sources else ""
                print(f"        source  {src or '?'}")
                print(f"        target  {frames_text(lines, f.target) or '?'}")
        if len(order) > shown:
            print(f"    ... {len(order) - shown} more")
    if report.fences:
        classes = Counter(fi.cls for fi in report.fences)
        print("  fences    " + ", ".join(f"{k} {v}" for k, v in sorted(classes.items())))
        for fi in report.fences:
            if fi.cls in ("unexplained", "shadowed"):
                print(f"    {fi.cls} @{instr[fi.instr].line}" + (f" ({fi.reason})" if fi.reason else "")
                      + (f"  {where(fi.instr)}" if lines is not None else ""))
    kinds = Counter(n.kind for n in report.notes)
    if kinds:
        print("  notes     " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    if report.residue:
        print(f"  residue   {report.residue} pairs no fence site can separate")


def cmd_check(args) -> int:
    from . import graph
    from .check import check
    mod = parse_file(args.file)
    symbols = module_symbols(mod)
    out = open(args.json, "w") if args.json else None
    try:
        for f in select_entries(mod, args.entry):
            fg = graph.build_graph(mod, f, _copy(symbols))
            report = check(fg, READING_SETS[args.reading], address=not args.no_address,
                           explain=not args.no_explain, file=args.file,
                           async_generic=args.async_generic)
            lines = line_info(mod, f)
            print_report(fg, report, lines, args.findings)
            if report.async_generic is not None:
                print_async_generic(fg, report.async_generic, lines, args.findings)
            if out is not None:
                out.write(json.dumps(report_json(fg, report, lines)) + "\n")
    finally:
        if out is not None:
            out.close()
    return 0


def print_async_generic(fg, res, lines, limit: int) -> None:
    """The async->generic warnings of one entry (a class of its own: relies on M*+)."""
    print(f"  async->generic (relies on M*+, off by default): {len(res.findings)} warning(s), "
          f"{len(res.no_wait)} async read(s) with no completion wait")
    def at(k):
        return f"{line_of(fg, k)}" + (f" ({frames_text(lines, k, 2)})" if lines is not None else "")

    for f in res.findings[:limit]:
        print(f"    {fg.classified.instrs[f.op].op} {at(f.op)} -> wait {at(f.wait)} -> "
              f"{len(f.writes)} generic write(s) by other threads, {len(f.may_alias)} may-alias; "
              f"first {at(f.writes[0])}")
        print(f"      witness {witness_text(fg, f.witness)}")


def site_text(fg, site, lines) -> str:
    """'before 1234 (file.cu:56)' for a repair site."""
    from .sites import After, Before, FallInto, Split
    stmts = fg.func.stmts
    if isinstance(site, Split):
        where = f"on the jump {stmts[site.branch].line} -> {site.label}"
    elif isinstance(site, FallInto):
        where = f"on the fallthrough after {stmts[site.branch].line}"
    else:
        where = f"{'before' if isinstance(site, Before) else 'after'} {stmts[site.stmt].line}"
    if site.guard:
        where += f" (@{'!' if site.guard[1] else ''}{site.guard[0]})"
    return where


def cmd_place(args) -> int:
    """fencecut repair / optimize (P4)."""
    import tempfile
    from pathlib import Path

    from . import graph, placecheck
    from .place import PROFILED_MODES, PlaceError, place_module
    mod = parse_file(args.file)
    symbols = module_symbols(mod)
    funcs = select_entries(mod, args.entry)
    graphs = [graph.build_graph(mod, f, _copy(symbols)) for f in funcs]
    options = {"ntid": args.ntid, "no_predicated": args.no_predicated, "milp": not args.no_milp}
    if args.operation == "optimize":
        options["keep_unqualified"] = not args.split_unqualified
        if args.mode == "relaxed":
            print("note: optimize --mode relaxed measures what M* is worth; it is not a fix")
    train, scored = load_cli_profiles(args, mod)
    if train:
        if args.mode not in PROFILED_MODES:
            raise CliError(f"--profile takes --mode {' or '.join(PROFILED_MODES)}, not {args.mode} "
                           f"(use --score-profile to only report dynamic counts)")
        from .dyncost import training
        options["milp"] = False
        options["profile"] = training(train, [fg.func.name for fg in graphs])
        options["train_shapes"] = [p.shape for p in train]
    try:
        text, results = place_module(mod, graphs, args.mode, args.operation, **options)
    except PlaceError as err:
        raise CliError(str(err)) from None
    if scored:
        from .dyncost import score
        try:
            score(graphs, results, scored)
        except KeyError as err:
            raise CliError(f"scoring: {err}") from None
    with open(args.output, "w") as fh:
        fh.write(text)
    for fg, res in zip(graphs, results):
        lines = line_info(mod, fg.func)
        what = f"{len(res.added)} added"
        if args.operation == "optimize":
            what += f", {len(res.kept)} kept, {len(res.removed)} removed, {len(res.pinned)} pinned"
        bound = "" if res.lower_bound is None else (
            f", lower bound {res.lower_bound}{' (exact)' if res.exact else ''}")
        print(f"== {res.entry}: {what}; cost {res.cost} static units{bound}"
              f"{f', shipped {res.shipped}' if args.operation == 'optimize' else ''}; {res.candidate}")
        if res.profile_id is not None:
            gap = "" if res.profiled_exact else f", gap {res.profiled_cost - res.profiled_lb}"
            print(f"  profiled ({', '.join(res.train_shapes)}; {res.profile_id}): cost "
                  f"{res.profiled_cost}, lower bound {res.profiled_lb}"
                  f"{' (exact)' if res.profiled_exact else gap}"
                  f"{f', shipped {res.profiled_shipped}' if res.profiled_shipped is not None else ''}"
                  f"{f', {len(res.cold_fences)} cold fence(s)' if res.cold_fences else ''}")
        for shape, d in (res.dyn_cost or {}).items():
            tag = "" if d["in_sample"] is None else (" in-sample" if d["in_sample"] else " out-of-sample")
            print(f"  dyn {shape}{tag}: {d['total']:.4g} fence executions per tile ({d['raw']} in "
                  f"{d['tiles']} tiles: added {d['added']}, kept {d['kept']}, pinned {d['pinned']})")
        for site in res.added:
            print(f"  fence {site_text(fg, site, lines)}")
        for k in res.removed:
            print(f"  removed fence {line_of(fg, k)}")
        for k, why in sorted(res.pinned.items()):
            print(f"  pinned fence {line_of(fg, k)}: {why}")
        if res.residue:
            print(f"  RESIDUE (no fence site): {len(res.residue)} pair(s), e.g. "
                  f"{line_of(fg, res.residue[0][0])} -> {line_of(fg, res.residue[0][1])}")
        if res.unfixable:
            print(f"  unfixable under Strict: {', '.join(str(line_of(fg, k)) for k in res.unfixable[:5])}")
        for note in res.notes:
            print(f"  note: {note}")
    print(f"wrote {args.output}: {sum(len(r.added) for r in results)} fence(s) added")
    ok = True
    for res in results:
        if any("new problem(s)" in n for n in res.notes):
            print(f"WARNING {res.entry}: optimize left a new problem it could not pin (see notes)")
            ok = False
    if args.sass:
        args.ptxas = True                      # the SASS check needs the cubins
    if args.sass or args.ptxas:
        args.verify = True
    if args.verify:
        original = mod.text
        target = (mod.target or "").split(",")[0].strip()
        with tempfile.TemporaryDirectory(prefix="fencecut-") as tmp:
            ok = placecheck.verify(original, text, results, args.mode, args.operation,
                                   arch=target if args.ptxas else None,
                                   out_dir=Path(tmp) if args.ptxas else None, sass=args.sass)
        for res in results:
            c = res.checks
            parts = [f"diff {'ok' if c['diff']['ok'] else 'FAIL'}",
                     f"rerun {'ok' if c['rerun']['ok'] else 'FAIL'} "
                     f"(left {c['rerun']['left']}, relaxed {c['rerun']['left_relaxed']}"
                     f"{', worse ' + ','.join(c['rerun']['worse']) if c['rerun']['worse'] else ''})"]
            if not c["forbidden"]["ok"]:
                parts.append(f"FENCE IN A FORBIDDEN REGION ({c['forbidden']['after']} vs {c['forbidden']['before']})")
            if "asyncgen" in c:
                parts.append(f"async->generic {'ok' if c['asyncgen']['ok'] else 'NEW WARNINGS'}")
            if "cluster" in c and not c["cluster"]["ok"]:
                parts.append(f"NEW CLUSTER-SCOPE PAIRS {c['cluster']['new']}")
            if "ptxas" in c:
                parts.append(f"ptxas {'ok' if c['ptxas']['ok'] else 'FAIL'} regs {c['ptxas']['registers']}")
            if "sass" in c:
                parts.append(f"sass {'ok' if c['sass']['ok'] else 'CHECK'}")
            print(f"verify {res.entry}: " + "; ".join(parts))
        if results and results[0].checks["diff"]["problems"]:
            for problem in results[0].checks["diff"]["problems"][:5]:
                print(f"  diff: {problem}")
        for res in results:
            d = res.checks["diff"]
            if not d.get("counts_ok", True):
                print(f"  diff {res.entry}: counts {({k: d.get(k, 0) for k in d['expected']})} "
                      f"but the placer reports {d['expected']}")
    if args.table:
        with open(args.table, "a") as fh:
            for res in results:
                fh.write(json.dumps({"file": args.file, **res.row()}) + "\n")
    return 0 if ok else 1


def load_cli_profiles(args, mod) -> tuple[list, list]:
    """(training profiles, profiles to score) of --profile / --score-profile / --map, checked
    against the input PTX. Every training profile is also scored."""
    from pathlib import Path

    from .dyncost import check_map
    from .profkeys import CounterMap, Profile
    paths = list(getattr(args, "profile", None) or [])
    extra = list(getattr(args, "score_profile", None) or [])
    if not paths and not extra:
        return [], []
    first = Path((paths or extra)[0])
    map_path = Path(args.map) if getattr(args, "map", None) else first.parent / "MAP.json"
    try:
        cmap = CounterMap.load(map_path)
        problems = check_map(cmap, mod.text)
        if problems:
            raise CliError(f"{map_path}: {'; '.join(problems)}")
        train = [Profile.load(p, cmap) for p in paths]
        seen = {str(Path(p).resolve()) for p in paths}
        scored = train + [Profile.load(p, cmap) for p in extra if str(Path(p).resolve()) not in seen]
    except (OSError, ValueError, KeyError) as err:
        raise CliError(f"profile: {err}") from None
    return train, scored


def write_dot(fg, pairs, args) -> None:
    from .dot import to_dot
    highlight = None if args.no_witness or not pairs else list(pairs.values())
    text = to_dot(fg, contract=not args.full, highlight=highlight)
    dot_path = args.dot or (args.png.rsplit(".", 1)[0] + ".dot")
    with open(dot_path, "w") as fh:
        fh.write(text)
    print(f"wrote {dot_path}")
    if args.png:
        if shutil.which("dot") is None:
            raise CliError("graphviz `dot` is not installed")
        subprocess.run(["dot", "-Tpng", dot_path, "-o", args.png], check=True)
        print(f"wrote {args.png}")


if __name__ == "__main__":
    sys.exit(main())
