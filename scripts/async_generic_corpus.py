#!/usr/bin/env python3
"""The async -> generic check (P3 step 9) on every corpus entry: warnings that rely on M★⁺.

    scripts/heavy.sh scripts/capped.sh .venv/bin/python scripts/async_generic_corpus.py [FILE.ptx ...]

Streams the corpus like scripts/check_corpus.py (ex77 and ex88 last). Writes
results/async-generic.json: per entry the warnings (async op, wait, writes as PTX lines with the
innermost source line, may-alias count, witness) and the async reads with no completion wait; and
totals per suite, plus warnings grouped by (op source line, write source line) across entries.
"""
from __future__ import annotations

import gc
import json
import pathlib
import resource
import sys
import time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.asyncgen import async_generic  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.cli import line_info, short_witness, witness_text  # noqa: E402
from fencecut.graph import build_graph  # noqa: E402
from fencecut.ptx import parse_file  # noqa: E402
from fencecut.reach import Views  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from check_corpus import corpus_files, rel  # noqa: E402

OUT = ROOT / "results" / "async-generic.json"


def main(argv: list[str]) -> int:
    t0 = time.time()
    entries, groups = [], defaultdict(lambda: {"entries": 0, "writes": 0, "may_alias": 0, "example": None})
    totals = defaultdict(Counter)
    for path in corpus_files(argv):
        suite = path.parent.name
        mod = parse_file(str(path))
        sym = module_symbols(mod)
        for f in mod.entries():
            fg = build_graph(mod, f, (set(sym[0]), set(sym[1])))
            res = async_generic(fg, Views(fg.g))
            lines = line_info(mod, f)
            instr = fg.classified.instrs
            where = (lambda k: lines.where(k)) if lines is not None else (lambda k: "")
            totals[suite]["entries"] += 1
            totals[suite]["entries_flagged"] += bool(res.findings)
            totals[suite]["warnings"] += len(res.findings)
            totals[suite]["writes"] += sum(len(x.writes) for x in res.findings)
            totals[suite]["may_alias_writes"] += sum(len(x.may_alias) for x in res.findings)
            totals[suite]["async_reads_without_wait"] += len(res.no_wait)
            ws = []
            for x in res.findings:
                ws.append({"op": instr[x.op].line, "op_where": where(x.op), "wait": instr[x.wait].line,
                           "writes": [instr[k].line for k in x.writes], "may_alias": len(x.may_alias),
                           "first_write_where": where(x.writes[0]),
                           "witness": short_witness(witness_text(fg, x.witness))})
                for k in x.writes:
                    g = groups[(suite, where(x.op), where(k))]
                    g["writes"] += 1
                    g["may_alias"] += k in x.may_alias
                    if g["example"] is None:
                        g["example"] = f"{rel(path)}:{f.name} {instr[x.op].line}->{instr[x.wait].line}->{instr[k].line}"
                g = groups[(suite, where(x.op), where(x.writes[0]))]
                g["entries"] += 1
            entries.append({"file": rel(path), "entry": f.name, "warnings": ws,
                            "no_wait": [{"line": instr[k].line, "where": where(k)} for k in res.no_wait]})
            del fg, res
        del mod
        gc.collect()
        print(f"{rel(path)}: done ({time.time() - t0:.0f} s)", file=sys.stderr)
    out = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "rule": "fencecut/asyncgen.py (H§4.5, P8): a shared-memory-reading async op, its issuer's "
                "bulk wait, then a synchronization, then generic writes with no proxy fence on the route",
        "totals": {s: dict(c) for s, c in sorted(totals.items())},
        "groups": sorted(({"suite": s, "op_where": a, "write_where": b, **v} for (s, a, b), v in groups.items()),
                         key=lambda g: (-g["writes"], g["suite"], g["op_where"], g["write_where"])),
        "entries": entries,
        "time_s": round(time.time() - t0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["totals"], indent=1))
    print(f"{len(out['groups'])} groups; wrote {rel(OUT)} in {out['time_s']} s, peak {out['peak_rss_mb']} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
