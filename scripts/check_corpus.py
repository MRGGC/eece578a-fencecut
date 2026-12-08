#!/usr/bin/env python3
"""The P3 corpus run: the checker on every kernel entry (`personal/p3-plan.md` step 5).

    scripts/capped.sh .venv/bin/python scripts/check_corpus.py               # every corpus/out/*/*.ptx
    scripts/capped.sh .venv/bin/python scripts/check_corpus.py FILE.ptx ...  # some files
    ... check_corpus.py --no-address                                         # skip the address analysis

Streams: one file is parsed, checked and dropped before the next; CUTLASS ex77 and ex88 go last.
Outputs (rewritten after each file, so a crash keeps what was done):
  results/checker.jsonl            one line per entry: cli.report_json (verdicts, findings with PTX
                                   and source lines, fence classes, notes, residue, counts)
  results/checker-signatures.json  findings grouped across entries by check.signature: counts,
                                   entries, the automatic triage hint and one example per group;
                                   the input of results/checker-triage.md
  results/checker-summary.json     totals, verdicts per reading, gate results, time and peak RSS

Gate (exit status 1 if any fails):
  exception   building the graph or checking it raised
  pairs       per entry, the number of relaxed (source, sink) pairs equals P2's
              results/graph-stats.json `unfenced_pairs` (same graph, same full view)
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
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.check import READINGS, check, signature  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.cli import finding_json, line_info, report_json  # noqa: E402
from fencecut.graph import build_graph  # noqa: E402
from fencecut.ptx import parse_file  # noqa: E402

RESULTS = ROOT / "results"
HEAVY_LAST = ("cutlass_ex88", "cutlass_ex77")


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)   # Linux: KiB


def corpus_files(args: list[str]) -> list[pathlib.Path]:
    files = [pathlib.Path(a).resolve() for a in args] if args else sorted((ROOT / "corpus" / "out").glob("*/*.ptx"))
    heavy = lambda p: next((i + 1 for i, h in enumerate(HEAVY_LAST) if p.name.startswith(h)), 0)
    return sorted(files, key=lambda p: (heavy(p), str(p)))


def rel(p: pathlib.Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def expected_pairs() -> dict[tuple[str, str], int]:
    stats = json.loads((RESULTS / "graph-stats.json").read_text())
    return {(f, e): r["unfenced_pairs"] for f, fr in stats["files"].items()
            for e, r in fr.get("entries", {}).items() if r.get("unfenced_pairs") is not None}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="PTX files (default: corpus/out/*/*.ptx)")
    parser.add_argument("--no-address", action="store_true", help="skip the address analysis")
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS / "checker.jsonl")
    args = parser.parse_args(argv)

    want = expected_pairs()
    sig_path = args.out.with_name("checker-signatures.json")
    sum_path = args.out.with_name("checker-summary.json")
    groups: dict[str, dict] = {}
    verdicts = {r: Counter() for r in (*READINGS, "defensive")}
    failures, per_file = [], {}
    t_all = time.time()
    with open(args.out, "w") as out:
        for path in corpus_files(args.files):
            name = rel(path)
            t0 = time.time()
            entries = 0
            try:
                mod = parse_file(path)
                symbols = module_symbols(mod)
                for f in mod.entries():
                    entries += 1
                    try:
                        fg = build_graph(mod, f, (set(symbols[0]), set(symbols[1])))
                        report = check(fg, READINGS, address=not args.no_address, explain=True, file=name)
                        lines = line_info(mod, f)
                        row = report_json(fg, report, lines)
                        row["time_s"] = round(time.time() - t0, 3)
                        out.write(json.dumps(row) + "\n")
                        for r, v in report.verdict.items():
                            verdicts[r][v] += 1
                        pairs = sum(len(x.sources) for x in report.findings if x.reading == "relaxed")
                        if (name, f.name) in want and want[(name, f.name)] != pairs:
                            failures.append(f"{name} {f.name}: {pairs} relaxed pairs, P2 had {want[(name, f.name)]}")
                        for x in report.findings:
                            key = repr(signature(fg, x, lines))
                            g = groups.setdefault(key, {"reading": x.reading, "kind": x.kind, "cls": x.cls,
                                                        "layer": x.layer, "scope": x.scope, "tags": sorted(x.tags),
                                                        "triage_hint": x.triage, "findings": 0, "pairs": 0,
                                                        "entries": [], "example": None})
                            g["findings"] += 1
                            g["pairs"] += len(x.sources)
                            if len(g["entries"]) < 8 and [name, f.name] not in g["entries"]:
                                g["entries"].append([name, f.name])
                            if g["example"] is None:
                                g["example"] = {"file": name, "entry": f.name, **finding_json(fg, x, lines)}
                        del fg, report
                    except Exception as err:  # noqa: BLE001 (the gate reports every failure)
                        failures.append(f"{name} {f.name}: {type(err).__name__}: {err}")
                        traceback.print_exc()
                    out.flush()
                del mod
            except Exception as err:  # noqa: BLE001
                failures.append(f"{name}: {type(err).__name__}: {err}")
                traceback.print_exc()
            gc.collect()
            per_file[name] = {"entries": entries, "time_s": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb()}
            print(f"{name:60s} {entries:4d} entries {per_file[name]['time_s']:7.1f} s  peak {peak_rss_mb():6.0f} MB",
                  flush=True)
            ordered = sorted(groups.values(), key=lambda g: (-g["pairs"], g["reading"]))
            sig_path.write_text(json.dumps(ordered, indent=1))
            summary = {"files": per_file, "verdicts": {r: dict(c) for r, c in verdicts.items()},
                       "signatures": len(groups), "failures": failures,
                       "time_s": round(time.time() - t_all, 1), "peak_rss_mb": peak_rss_mb()}
            sum_path.write_text(json.dumps(summary, indent=1))
    print(f"{sum(v['entries'] for v in per_file.values())} entries, {len(groups)} signatures, "
          f"{len(failures)} failures, {time.time() - t_all:.0f} s, peak {peak_rss_mb():.0f} MB")
    for r, c in verdicts.items():
        print(f"  {r:9s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for line in failures[:20]:
        print(f"  FAIL {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
