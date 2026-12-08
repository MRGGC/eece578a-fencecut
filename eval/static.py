#!/usr/bin/env python3
"""The P4 static table (`personal/p4-plan.md` D8): results/place.jsonl -> results/place-table.md.

    .venv/bin/python eval/static.py                       # results/place.jsonl, its summary
    .venv/bin/python eval/static.py --rows R.jsonl --out T.md [--all-kernels]
    .venv/bin/python eval/static.py --no-count-study      # place-table.md only

The default invocation (the saved P4 rows, results/place.jsonl) also runs the P5 count study,
eval/count_study.py, which writes results/count-study.md and results/count-study.json (with
results/checker.jsonl for its address filter), so one command writes every static table. It is
skipped with --no-count-study, and with a --rows other than results/place.jsonl (run
eval/count_study.py --rows ... for those).

Sections: totals per suite x operation x mode; one line per file x entry with the cost of every
mode side by side (relaxed vs strict vs defensive vs at-use reads across); the gates of
scripts/check_place.py; run time and peak memory. Costs are in **static units** (10^loop depth x
warps that run the fence, plan D3): a ranking proxy, not executions and not cycles (that needs
P7's profile). The summary (results/place-summary.json, written by check_place.py) is read if it
exists, else recomputed from the rows (and <rows stem>-files.jsonl for time and memory).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODES = ("relaxed", "strict", "defensive", "unweighted", "at-use", "at-use+hoist")
OPERATIONS = ("repair", "optimize")
ROLES = ("accessor", "issuer", "same-thread", "other")
SUITE_ORDER = ("litmus", "synthetic", "tilelang", "triton", "bughunt", "cutlass")


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def milp_ran(row) -> bool:
    """The placer's exact MILP ran on this row (a 'milp <status>: ...' note, place._certify)."""
    return any(n.startswith("milp ") for n in row.get("notes") or ())


def _order(seq, order):
    return sorted(seq, key=lambda x: (order.index(x) if x in order else len(order), x))


def _n(x) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.2f}"
    return f"{x:,}" if isinstance(x, int) and abs(x) >= 10000 else str(x)


def _table(head: list[str], body: list[list], align: str | None = None) -> list[str]:
    align = align or ("l" * 2 + "r" * (len(head) - 2))
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(_n(c) if not isinstance(c, str) else c for c in row) + " |" for row in body]
    return out


def dedupe(rows: list[dict]) -> list[dict]:
    last = {}
    for r in rows:
        last[(r.get("file"), r.get("entry"), r.get("operation"), r.get("mode"))] = r
    return list(last.values())


def totals(rows: list[dict]) -> list[str]:
    acc = defaultdict(lambda: defaultdict(float))
    files = defaultdict(set)
    skipped = defaultdict(set)
    for r in rows:
        k = (r.get("suite"), r.get("operation"), r.get("mode"))
        if r.get("skipped") is not None or r.get("error"):
            skipped[k].add(r.get("file"))
            continue
        a = acc[k]
        files[k].add(r["file"])
        a["entries"] += 1
        a["with_fence"] += bool(r.get("added"))
        for f in ("added", "kept", "removed", "pinned", "residue", "unfixable"):
            a[f] += len(r.get(f) or ())
        for f in ("guarded", "cost", "shipped", "cluster_skipped", "time_s"):
            a[f] += r.get(f) or 0
        for role in ROLES:
            a[role] += (r.get("by_role") or {}).get(role, 0)
        if r.get("exact") is not None:
            ran = milp_ran(r)
            a["bound"] += 1
            a["exact"] += bool(r["exact"])
            a["exact_milp"] += bool(r["exact"]) and ran
            a["milp_better"] += (r.get("candidate") or "").startswith("milp<")
    head = ["suite", "operation", "mode", "files", "entries", "with a new fence", "added", "kept",
            "removed", "pinned", "guarded (@p)", "cost (static units)", "shipped (static units)",
            "accessor (static units)", "issuer (static units)", "same-thread (static units)",
            "other (static units)", "exact (of them by MILP)", "MILP better cut", "residue pairs", "unfixable", "cluster-skipped",
            "place time (s)", "skipped files"]
    body = []
    keys = set(acc) | set(skipped)
    for suite in _order({k[0] for k in keys}, SUITE_ORDER):
        for op in _order({k[1] for k in keys if k[0] == suite}, OPERATIONS):
            for mode in _order({k[2] for k in keys if k[:2] == (suite, op)}, MODES):
                a = acc.get((suite, op, mode), defaultdict(float))
                ex = (f"{int(a['exact'])}/{int(a['bound'])} ({int(a['exact_milp'])})"
                      if a["bound"] else "—")
                body.append([suite, op, mode, len(files[(suite, op, mode)])] +
                            [int(a[f]) for f in ("entries", "with_fence", "added", "kept", "removed",
                                                 "pinned", "guarded", "cost")] +
                            [int(a["shipped"]) if op == "optimize" else "—"] +
                            [int(a[r]) for r in ROLES] +
                            [ex, int(a["milp_better"]) if a["bound"] else "—", int(a["residue"]), int(a["unfixable"]), int(a["cluster_skipped"]),
                             round(a["time_s"], 2), len(skipped[(suite, op, mode)])])
    return _table(head, body, "lll" + "r" * (len(head) - 3))


def per_kernel(rows: list[dict], all_kernels: bool) -> list[str]:
    by = defaultdict(dict)              # (operation, suite, file, entry) -> mode -> row
    for r in rows:
        if r.get("skipped") is not None or r.get("error"):
            continue
        by[(r["operation"], r["suite"], r["file"], r["entry"])][r["mode"]] = r
    out = []
    for op in _order({k[0] for k in by}, OPERATIONS):
        keys = sorted((k for k in by if k[0] == op),
                      key=lambda k: (SUITE_ORDER.index(k[1]) if k[1] in SUITE_ORDER else 99, k[2], k[3]))
        shown, hidden = [], 0
        for k in keys:
            m = by[k]
            nonzero = any((r.get("cost") or 0) or (r.get("shipped") or 0) or r.get("residue")
                          for r in m.values())
            if not nonzero and not all_kernels:
                hidden += 1
                continue
            shown.append(k)
        out.append(f"### {op}")
        out.append("")
        out.append("Cost of the placed fences per mode, in static units (`unweighted`: its placement "
                   "costed in static units). LB = the relaxed lower bound; `not exact` lists the cut "
                   "modes whose cost may be above their bound; `MILP-certified` the modes proven "
                   "optimal by the placer's exact MILP rather than by the flow bound."
                   + (" Shipped = the static units of the input's owned fences." if op == "optimize" else ""))
        out.append("")
        head = ["file", "entry"] + [f"{m} (static units)" for m in MODES] + \
               ["relaxed LB", "relaxed fences"] + (["shipped (static units)"] if op == "optimize" else []) + \
               ["not exact", "MILP-certified", "residue pairs", "unfixable (strict)"]
        body = []
        for k in shown:
            m = by[k]
            rel = m.get("relaxed", {})
            name = k[2].rsplit("/", 1)[-1].removesuffix(".ptx")
            ship = next((r.get("shipped") for r in m.values() if r.get("shipped") is not None), None)
            body.append([f"{k[1]}/{name}", f"`{k[3]}`"] + [m[x]["cost"] if x in m else "—" for x in MODES] +
                        [rel.get("lower_bound"), rel.get("fences")] + ([ship] if op == "optimize" else []) +
                        [", ".join(x for x in MODES if m.get(x, {}).get("exact") is False) or "",
                         ", ".join(x for x in MODES if x in m and m[x].get("exact") and milp_ran(m[x])) or "",
                         max((len(r.get("residue") or ()) for r in m.values()), default=0),
                         len(m.get("strict", {}).get("unfixable") or ())])
        out += _table(head, body)
        if hidden:
            out.append("")
            out.append(f"{hidden} entr{'y' if hidden == 1 else 'ies'} with cost 0 in every mode"
                       f"{', nothing shipped' if op == 'optimize' else ''} and no residue not listed "
                       f"(`--all-kernels` lists them).")
        out.append("")
    return out


def gates(summary: dict, examples: int) -> list[str]:
    g = summary.get("gates", {})
    head = ["gate", "status", "checked", "violations", "skipped"]
    body = []
    for name, v in g.items():
        info = name.endswith("_info") or name == "sass_report_only"
        if not v.get("checked") and not v.get("skipped") and name != "exception":
            continue
        status = "info" if info else ("ok" if v.get("ok") else "**FAIL**")
        body.append([f"`{name}`", status, v.get("checked", 0), v.get("violations", 0), v.get("skipped", 0)])
    out = _table(head, body, "llrrr")
    out.append("")
    out.append(f"Overall: **{'ok' if summary.get('ok') else 'FAIL'}**.")
    for name, v in g.items():
        if v.get("violations") and v.get("examples"):
            out.append("")
            out.append(f"Violations of `{name}` ({v['violations']}, first {min(examples, len(v['examples']))}):")
            out.append("")
            for ex in v["examples"][:examples]:
                where = f"{ex.get('file', '').rsplit('/', 1)[-1]} `{ex.get('entry')}` {ex.get('operation')}/{ex.get('mode', '-')}"
                rest = {k: x for k, x in ex.items() if k not in ("file", "entry", "operation", "mode")}
                out.append(f"- {where}: {json.dumps(rest)[:400]}")
    share = summary.get("exact_share") or {}
    if share:
        out.append("")
        out.append("Share of `exact` rows (cost proven optimal: equal to the flow bound, or certified by the placer's MILP), reported, not gated:")
        out.append("")
        out += _table(["operation/mode", "exact", "of", "share", "exact by flow bound", "certified by MILP",
                       "MILP better cut", "MILP unproven"],
                      [[k, v["exact"], v["of"], "—" if v["share"] is None else f"{100 * v['share']:.1f}%",
                        v.get("by_flow", "—"), v.get("by_milp", "—"), v.get("milp_better", "—"),
                        v.get("milp_unproven", "—")]
                       for k, v in share.items()], "lrrrrrrr")
    if summary.get("skipped"):
        out.append("")
        out.append(f"Refused by the placer (PlaceError), {len(summary['skipped'])} file x operation x mode:")
        out.append("")
        seen = set()
        for s in summary["skipped"]:
            if (s["file"], s["reason"]) not in seen:
                seen.add((s["file"], s["reason"]))
                out.append(f"- {s['file']}: {s['reason']}")
    return out


def run_info(summary: dict) -> list[str]:
    run = summary.get("run", {})
    out = [f"- files: {run.get('files', 0)}; rows: {summary.get('rows', 0)}",
           f"- wall time over all files: {run.get('seconds', 0)} s "
           f"(this run: {summary.get('this_run', {}).get('seconds', '—')} s)",
           f"- peak RSS of the gate process (largest per-file peak): {run.get('peak_rss_mb', 0)} MB; "
           f"of its children (ptxas): {run.get('peak_rss_children_mb', 0)} MB",
           f"- ptxas runs: {run.get('ptxas_runs', 0)}"]
    this = summary.get("this_run")
    if this:
        out.append(f"- options: suites {this.get('suites') or 'all'}, ptxas {this.get('ptxas')}, "
                   f"sass {this.get('sass')}")
    slow = run.get("slowest") or []
    if slow:
        out.append("")
        out += _table(["file", "entries", "time (s)", "peak RSS (MB)", "ptxas runs"],
                      [[s["key"], s.get("entries"), s.get("seconds"), s.get("peak_rss_mb"), s.get("ptxas_runs")]
                       for s in slow], "lrrrr")
    return out


def render(rows: list[dict], summary: dict, all_kernels: bool = False, examples: int = 20) -> str:
    rows = dedupe(rows)
    out = ["# Static table: fences per kernel x mode", "",
           "Generated by `eval/static.py` from `results/place.jsonl` (`scripts/check_place.py`). "
           "Every cost is in **static units** (10^loop depth x warps that run the fence): a ranking "
           "proxy, not executions and not cycles.", "",
           "## Totals per suite x operation x mode", ""]
    out += totals(rows)
    out += ["", "## Per kernel", ""]
    out += per_kernel(rows, all_kernels)
    out += ["## Gates", ""]
    out += gates(summary, examples)
    out += ["", "## Run time and memory", ""]
    out += run_info(summary)
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=pathlib.Path, default=RESULTS / "place.jsonl")
    p.add_argument("--summary", type=pathlib.Path, default=None,
                   help="default: <rows stem>-summary.json next to --rows")
    p.add_argument("--out", type=pathlib.Path, default=None, help="default: <rows stem>-table.md")
    p.add_argument("--all-kernels", action="store_true", help="also list entries with cost 0 everywhere")
    p.add_argument("--examples", type=int, default=20, help="violations listed per gate")
    p.add_argument("--no-count-study", action="store_true",
                   help="do not also write results/count-study.{md,json} (eval/count_study.py)")
    args = p.parse_args(argv)
    rows = load_rows(args.rows)
    spath = args.summary or args.rows.with_name(args.rows.stem + "-summary.json")
    if spath.exists():
        summary = json.loads(spath.read_text())
    else:
        sys.path.insert(0, str(ROOT / "scripts"))
        sys.path.insert(0, str(ROOT))
        from check_place import summarize
        fpath = args.rows.with_name(args.rows.stem + "-files.jsonl")
        summary = summarize(rows, load_rows(fpath) if fpath.exists() else [])
    out = args.out or args.rows.with_name(args.rows.stem + "-table.md")
    out.write_text(render(rows, summary, args.all_kernels, args.examples))
    print(f"wrote {out}")
    del rows
    if not args.no_count_study and args.rows.resolve() == (RESULTS / "place.jsonl").resolve():
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import count_study                      # streams the rows itself
        return count_study.main(["--rows", str(args.rows), "--summary", str(spath)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
