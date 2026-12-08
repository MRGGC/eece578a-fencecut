"""P8: the site cells of one bug, one entry at a time (for a kernel too large for eval/bugcorpus.py).

    scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/p8_cells_streaming.py BUG_ID OUT_STEM [ARCH]

eval/bugcorpus.py keeps every checked entry of both versions in memory (findings, frames,
witnesses) so that it can compute the changed set; for B3 (TensorRT-LLM #17621: 285k lines, 9
instantiations matching the site filter, 17 entries in all) that passed a 9G cap. This script
computes **only the cells** with the frozen functions, entry by entry: it parses each version
once, and for each entry builds the same EntryFindings as fixdiff._load, runs the same checker
(fixdiff._run_checker), applies fixdiff.finding_hits_site to every finding (the frozen cell
rule), keeps the per-entry hit flags and the first witness, and drops the entry. Cells are U when
any instantiation hits the site, as fixdiff.cells_of computes them; 'U (source-only)' is labelled
the same way. Recall, differential recall, detection and fix acceptance use score_checked's
formulas. The changed set and background are NOT computed (reported as such): the row has
`changed: []` and a note, and the merge marks its extras as not computed.

Output: OUT_STEM.json in eval/bugcorpus.py's format (one row per arch), for eval/p8_merge.py.
"""
from __future__ import annotations

import datetime
import gc
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.build_bugs import OUT, load_bugs  # noqa: E402
from corpus.bugs._schema import READINGS as ALL_READINGS  # noqa: E402
from fencecut import fixdiff  # noqa: E402

READINGS = fixdiff.READINGS          # relaxed, strict, issuer (defensive derived)


def entry_hits(bug, version: str, path: pathlib.Path) -> dict:
    """{(site, reading): [n hit entries, n entries, witness or '', source_only]} for one file."""
    from fencecut.classify import module_symbols
    from fencecut.ownership import ordinals
    from fencecut.ptx import parse_file
    from fencecut.srcloc import LineInfo
    want = fixdiff.entry_filter(fixdiff.bug_entries(bug))
    mod = parse_file(str(path))
    symbols = module_symbols(mod)
    acc = {(s.name, r): [0, 0, "", False] for s in bug.sites for r in READINGS}
    for func in mod.entries():
        if not want(func.name):
            continue
        instrs = func.instrs()
        li = LineInfo(mod, func)
        ef = fixdiff.EntryFindings(func.name, [s.op for s in instrs], [s.line for s in instrs],
                                   [li.frames(k) for k in range(len(instrs))], ordinals(instrs))
        fixdiff._run_checker(mod, func, symbols, ef, str(path))
        for site in bug.sites:
            if site.entry is not None and site.entry not in ef.name:
                continue
            for reading in READINGS:
                a = acc[(site.name, reading)]
                a[1] += 1
                hits = [i for i, f in enumerate(ef.findings)
                        if f.reading == reading and fixdiff.finding_hits_site(site, version, ef, f)]
                if not hits:
                    continue
                a[0] += 1
                full = [i for i in hits if ef.findings[i].kind != "unfixable"]
                if not a[2] or (a[3] and full):
                    i = (full or hits)[0]
                    a[2] = fixdiff._witness_text(ef, i)
                    a[3] = not full
        del ef
        gc.collect()
        print(f"  {path.name} {func.name[-50:]}: done", file=sys.stderr, flush=True)
    return acc


def row_for(bug, arch: str) -> dict:
    names = [v.name for v in bug.versions]
    files = {n: OUT / bug.id / f"{n}.{arch}.ptx" for n in names}
    before, afters = names[0], names[1:]
    method = {a: ("ordinal" if fixdiff.strip_equal(files[before], files[a]) else "predicate") for a in afters}
    observed, cells, site_notes, instances = {}, [], {}, {}
    for v in names:
        acc = entry_hits(bug, v, files[v])
        for site in bug.sites:
            c = {r: ("U" if acc[(site.name, r)][0] else "c") for r in READINGS}
            c["defensive"] = "U" if "U" in (c["strict"], c["issuer"]) else "c"
            observed[(site.name, v)] = c
            instances[f"{site.name}/{v}"] = {r: (acc[(site.name, r)][0], acc[(site.name, r)][1]) for r in READINGS}
            notes = [] if site.release.get(v) is not None else [fixdiff.NO_RELEASE]
            if any(acc[(site.name, r)][3] for r in READINGS):
                notes.append(fixdiff.SOURCE_ONLY)
            if notes:
                site_notes[f"{site.name}/{v}"] = notes
            want = bug.predicted.get(site.name, {}).get(v, {})
            for r in ALL_READINGS:
                cells.append({"site": site.name, "version": v, "reading": r, "observed": c[r],
                              "predicted": want.get(r),
                              "witness": acc[(site.name, r)][2] if r in READINGS else ""})
    matching, total, disagreements = 0, 0, []
    for site, per_version in bug.predicted.items():
        for v, want in per_version.items():
            for r, w in want.items():
                if r == "defensive" or (site, v) not in observed:
                    continue
                total += 1
                if observed[(site, v)][r] == w:
                    matching += 1
                else:
                    disagreements.append({"site": site, "version": v, "reading": r,
                                          "predicted": w, "observed": observed[(site, v)][r]})
    detection = {}
    for r in ALL_READINGS:
        sites_u = [s for s, pv in bug.predicted.items() if pv.get(before, {}).get(r) == "U"]
        detection[r] = None if not sites_u else all(observed[(s, before)][r] == "U" for s in sites_u)
    fix_acceptance = {a: {r: all(observed[(s.name, a)][r] == "c" for s in bug.sites)
                          for r in bug.fix_satisfies.get(a, ())} for a in afters if a in bug.fix_satisfies}
    recall = {r: (all(observed[(s.name, before)][r] == "U" for s in bug.sites) if r in bug.violates else None)
              for r in ALL_READINGS}
    primary = bug.versions[1].name if len(bug.versions) > 1 else None
    both = set(bug.violates) & set(bug.fix_satisfies.get(primary, ())) if primary in afters else set()
    differential = {r: (recall[r] and all(observed[(s.name, primary)][r] == "c" for s in bug.sites)
                        if r in both else None) for r in ALL_READINGS}
    from eval.bugcorpus import bug_fix_group, _rel
    return {
        "bug": bug.id, "arch": arch, "source": "built", "tier": bug.tier, "split": bug.split,
        "kind": bug.kind, "fix_group": bug_fix_group(bug),
        "files": {v: _rel(p) for v, p in files.items()}, "method": method, "cells": cells,
        "site_notes": site_notes, "instances": instances, "agreement": [matching, total],
        "disagreements": disagreements, "changed": [], "background": {}, "background_by_version": {},
        "detection": detection, "recall": recall, "differential": differential,
        "fix_acceptance": fix_acceptance,
        "notes": ["cells only (eval/p8_cells_streaming.py, entry by entry): the changed set and "
                  "background were not computed, because eval/bugcorpus.py exceeded the 9G memory cap "
                  "on this kernel; its extras are not counted"],
        "verdicts": {},
    }


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    bid, out = argv[0], pathlib.Path(argv[1])
    bug = load_bugs([bid])[bid].BUG
    archs = [argv[2]] if len(argv) == 3 else list(bug.archs)
    if any(a not in bug.archs for a in archs):
        sys.exit(f"{bid}: archs {bug.archs}")
    rows = [row_for(bug, arch) for arch in archs]
    doc = {"generated": datetime.datetime.now().isoformat(timespec="seconds"),
           "inputs": "built PTX, cells only (eval/p8_cells_streaming.py)", "bugs": rows, "not_evaluated": []}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for r in rows:
        print(r["arch"], "agreement", r["agreement"], "disagreements", r["disagreements"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
