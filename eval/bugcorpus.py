#!/usr/bin/env python3
"""P8: score the bug corpus by fix-differential (`personal/p8-plan.md` Parts 4 and 5) as
results/p8-recall.{md,json}.

    .venv/bin/python eval/bugcorpus.py [--models | --models-only] [--repair] [--ids ID ...]
                                       [--out results/p8-recall]

Inputs: every record corpus/bugs/<id>.py (corpus/build_bugs.load_bugs). A bug is scored per arch
on its built PTX, corpus/out/bugs/<id>/<version>.<arch>.ptx (every version needed); with
--models, a bug that is not built is scored on its hand-written models,
tests/bugmodels/<id>.<version>.ptx (arch from the model's .target); --models-only never reads
built PTX (use it before results/p8-prereg.md is frozen: plan D2). Built PTX of a held-out bug is
refused until the prereg is frozen. Scoring is fencecut/fixdiff.py (cells, changed set,
background, detection, fix acceptance).

--repair (Part 5): for every scored bug, fencecut `repair --mode relaxed|strict|defensive` on the
before and, when a fix moved a fence (an ordinal-method after whose fence positions differ from
the before's), `optimize --mode strict`. Each output is written to build/bugs/repair/<id>/, gated
by placecheck.verify (statement diff and checker rerun; no ptxas) and checked again: fences in the
output, their static cost (weights.instr_static, the same weights for every row) and the readings
in which it is clean at the site. The maintainers' versions get the same columns.

Outputs:
  <out>.json   {"generated", "inputs", "bugs": [one row per bug x arch], "not_evaluated": [...],
               "summary": {...}}
  <out>.md     summary tables (held-out vs dev, merged vs synthetic), the not-evaluated list and
               one section per bug.

Laptop memory (CLAUDE.md): on the real PTX (FA3, CUTLASS ex52) run it as a heavy job:
    free -m && scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/bugcorpus.py ...
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import sys
from dataclasses import asdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut import fixdiff  # noqa: E402

BUILT = ROOT / "corpus" / "out" / "bugs"
MODELS = ROOT / "tests" / "bugmodels"
WORK = ROOT / "build" / "bugs" / "repair"
READINGS = fixdiff.ALL_READINGS
REPAIR_MODES = ("relaxed", "strict", "defensive")
SPLITS = ("held-out", "dev")
FIXES = ("merged", "synthetic")


# ------------------------------------------------------------------------------------- inputs

def _target(path: pathlib.Path) -> str:
    m = re.search(r"^\s*\.target\s+([\w]+)", path.read_text(), re.M)
    return m.group(1) if m else "?"


def inputs(bug, built: pathlib.Path, models: pathlib.Path, use_models: bool, models_only: bool,
           frozen: bool) -> tuple[list[tuple[str, str, dict]], str]:
    """[(arch, source, {version: path})] for one bug, and why it is not evaluated ('' if it is).
    source is 'built' or 'model'."""
    names = [v.name for v in bug.versions]
    runs = []
    if not models_only:
        for arch in bug.archs:
            files = {n: built / bug.id / f"{n}.{arch}.ptx" for n in names}
            if all(p.exists() for p in files.values()):
                runs.append((arch, "built", files))
        if runs and bug.split == "held-out" and not frozen:
            return [], "built PTX of a held-out bug, but results/p8-prereg.md is not frozen (plan D2)"
    if not runs and use_models:
        files = {n: models / f"{bug.id}.{n}.ptx" for n in names}
        if all(p.exists() for p in files.values()):
            runs.append((_target(files[names[0]]), "model", files))
    if runs:
        return runs, ""
    return [], f"no PTX ({'built or model' if use_models else 'built'}) for every version"


def fix_group(status: str) -> str:
    return "merged" if status == "merged" else "synthetic"


def bug_fix_group(bug) -> str:
    """'merged' if some after of the bug is a merged fix, else 'synthetic'."""
    return "merged" if any(v.fix_status == "merged" for v in bug.versions[1:]) else "synthetic"


# ------------------------------------------------------------------------------------- scoring

def score_row(bug, arch: str, source: str, files: dict) -> tuple[dict, dict]:
    """One bug x arch: the JSON row and the checked files (reused by --repair)."""
    entries = fixdiff.bug_entries(bug)
    checked = {v: fixdiff.check_file(p, entries) for v, p in files.items()}
    s = fixdiff.score_checked(bug, checked, files)
    cells = []
    for r in s.sites:
        want = bug.predicted.get(r.site, {}).get(r.version, {})
        for reading in READINGS:
            cells.append({"site": r.site, "version": r.version, "reading": reading,
                          "observed": r.cells[reading], "predicted": want.get(reading),
                          "witness": r.witness.get(reading, "")})
    row = {
        "bug": bug.id, "arch": arch, "source": source, "tier": bug.tier, "split": bug.split,
        "kind": bug.kind, "fix_group": bug_fix_group(bug),
        "files": {v: _rel(p) for v, p in files.items()},
        "method": s.method, "cells": cells,
        "site_notes": {f"{r.site}/{r.version}": r.notes for r in s.sites if r.notes},
        "instances": {f"{r.site}/{r.version}": r.instances for r in s.sites},
        "agreement": list(s.agreement["cells"]), "disagreements": s.agreement["disagreements"],
        "changed": [asdict(c) for c in s.changed],
        "background": s.background, "background_by_version": s.background_by_version,
        "detection": s.detection, "recall": s.recall, "differential": s.differential,
        "fix_acceptance": s.fix_acceptance, "notes": s.notes,
        "verdicts": {v: {e: ef.verdict for e, ef in ff.entries.items()} for v, ff in checked.items()},
    }
    return row, checked


def _rel(p: pathlib.Path) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ------------------------------------------------------------------------------------- repair

def fence_positions(ef) -> set:
    """Where the fences of an entry sit, in edit-invariant terms: the ordinal of the next
    instruction that is not a fence or a bra (len for the end)."""
    out, n = set(), len([o for o in ef.ordinals if o is not None])
    for k, op in enumerate(ef.ops):
        if op.startswith("fence.proxy.async"):
            nxt = next((o for o in ef.ordinals[k + 1:] if o is not None), n)
            out.add(nxt)
    return out


def moved_fence(checked: dict, method: dict) -> bool:
    """Some ordinal-method after drops a fence position of the before (the fix moved or deleted a
    fence): the case where `optimize --mode strict` is the fair comparison (plan Part 5)."""
    before = next(iter(checked.values()))
    for after, how in method.items():
        if how != "ordinal":
            continue
        for name, ef in before.entries.items():
            if fence_positions(ef) - fence_positions(checked[after].entries[name]):
                return True
    return False


def clean_at_site(bug, version: str, ff) -> dict[str, bool]:
    """Reading -> every site of the bug is 'c' in this file (matched with `version`'s matchers)."""
    results = fixdiff.cells_of(bug, {version: ff})
    return {r: all(x.cells[r] == "c" for x in results) for r in READINGS}


def fence_summary(ff) -> dict:
    """Two-way CTA proxy fences of the checked entries and their static cost."""
    fences = [c for ef in ff.entries.values() for _, c in ef.fences]
    known = [c for c in fences if c is not None]
    return {"fences": len(fences), "static_cost": sum(known),
            **({"cost_unknown": len(fences) - len(known)} if len(known) < len(fences) else {})}


def place_run(bug, before: pathlib.Path, mode: str, operation: str, out: pathlib.Path) -> dict:
    """One fencecut repair / optimize of the before, through place.place_module as the CLI runs it."""
    from fencecut import graph, placecheck
    from fencecut.classify import module_symbols
    from fencecut.place import PlaceError, place_module
    from fencecut.ptx import parse_file
    label = mode if operation == "repair" else f"{operation}-{mode}"
    mod = parse_file(str(before))
    symbols = module_symbols(mod)
    want = fixdiff.entry_filter(fixdiff.bug_entries(bug))
    graphs = [graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1])))
              for f in mod.entries() if want(f.name)]
    options = {"keep_unqualified": True} if operation == "optimize" else {}
    try:
        text, results = place_module(mod, graphs, mode, operation, **options)
    except PlaceError as err:
        return {"mode": label, "error": str(err)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    verified = placecheck.verify(mod.text, text, results, mode, operation)
    ff = fixdiff.check_file(out, fixdiff.bug_entries(bug))
    return {
        "mode": label, "output": _rel(out),
        "added": sum(len(r.added) for r in results),
        "removed": sum(len(r.removed) for r in results),
        "placer_cost": sum(r.cost for r in results),
        "exact": all(r.exact is not False for r in results),
        **fence_summary(ff),
        "clean_at_site": clean_at_site(bug, bug.versions[0].name, ff),
        "verify": verified,
    }


def repair_row(bug, arch: str, source: str, files: dict, checked: dict, method: dict,
               work: pathlib.Path) -> dict:
    """Part 5 for one bug x arch: fencecut's repairs of the before and the maintainers' versions.
    Outputs: <work>/<id>/<arch>[.model].<run>.ptx."""
    before = files[bug.versions[0].name]
    moved = moved_fence(checked, method)
    stem = work / bug.id / (arch + (".model" if source == "model" else ""))
    runs = [place_run(bug, before, mode, "repair", stem.with_name(f"{stem.name}.repair-{mode}.ptx"))
            for mode in REPAIR_MODES]
    if moved:
        runs.append(place_run(bug, before, "strict", "optimize", stem.with_name(f"{stem.name}.optimize-strict.ptx")))
    maintainers = {v: {**fence_summary(ff), "clean_at_site": clean_at_site(bug, v, ff)}
                   for v, ff in checked.items()}
    return {"moved_fence": moved, "runs": runs, "maintainers": maintainers}


# ------------------------------------------------------------------------------------- driver

def evaluate(bugs: dict, *, built: pathlib.Path = BUILT, models: pathlib.Path = MODELS,
             use_models: bool = False, models_only: bool = False, repair: bool = False,
             work: pathlib.Path = WORK, frozen: bool | None = None) -> dict:
    """{'rows': [one per bug x arch], 'not_evaluated': [...]} for the records `bugs` (id -> Bug)."""
    if frozen is None:
        from corpus.build_bugs import prereg_frozen
        frozen = prereg_frozen()
    rows, skipped = [], []
    for bid, bug in bugs.items():
        if bug.status in ("not-built", "not-attempted"):
            skipped.append({"bug": bid, "split": bug.split, "status": bug.status,
                            "reason": bug.status_note or bug.status})
            continue
        runs, why = inputs(bug, built, models, use_models or models_only, models_only, frozen)
        if why:
            skipped.append({"bug": bid, "split": bug.split, "status": bug.status, "reason": why})
            continue
        for arch, source, files in runs:
            row, checked = score_row(bug, arch, source, files)
            if repair:
                row["repair"] = repair_row(bug, arch, source, files, checked, row["method"], work)
            rows.append(row)
    return {"rows": rows, "not_evaluated": skipped}


# ------------------------------------------------------------------------------------- summary

def _per_bug(rows: list[dict]) -> dict:
    """bug -> its rows (one per arch)."""
    out: dict = {}
    for r in rows:
        out.setdefault(r["bug"], []).append(r)
    return out


def _over_archs(rows: list[dict], key: str, reading: str):
    """A bug's value over its archs: None if no arch has one, else True only if every arch's is."""
    vals = [r[key].get(reading) for r in rows if r[key].get(reading) is not None]
    return None if not vals else all(vals)


def out_of_model(bug) -> bool:
    return any(s.expected_class == "out-of-model" for s in bug.sites)


PROVENANCE = ("upstream", "probe-checked", "own-kernel")


def group_of(bug, fix: str) -> str:
    """The reporting group: out-of-model bugs alone; held-out bugs by provenance (an upstream kernel
    never compiled before the freeze, a probe-checked compiler bug, our own kernel); then the fix."""
    if out_of_model(bug):
        return f"{bug.split}, out-of-model"
    if bug.split == "held-out":
        return f"held-out, {bug.provenance}, {fix}"
    return f"dev, {fix}"


def _tally(table: dict, group: str, reading: str, value) -> None:
    if value is None:
        return
    cell = table.setdefault(group, {r: [0, 0] for r in READINGS})[reading]
    cell[1] += 1
    cell[0] += bool(value)


def summary(rows: list[dict], bugs: dict) -> dict:
    """Per reporting group (group_of): differential recall, recall, site recall, detection, fix
    acceptance and agreement. Counts are bugs (sites for site recall); a bug counts only if every
    arch scored agrees. Recall's denominator is the ground truth (Bug.violates), detection's the
    prediction. Call it on rows of one source (built PTX or models), never mixed."""
    per_bug = _per_bug(rows)
    diff, rec, site_rec, det, acc, agr = {}, {}, {}, {}, {}, {}
    population: dict = {}
    for bug in bugs.values():
        pop = population.setdefault(group_of(bug, bug_fix_group(bug)), [0, 0])
        pop[1] += 1
        pop[0] += bug.id in per_bug
    for bid, rs in per_bug.items():
        bug = bugs[bid]
        group = group_of(bug, bug_fix_group(bug))
        for reading in READINGS:
            _tally(diff, group, reading, _over_archs(rs, "differential", reading))
            _tally(rec, group, reading, _over_archs(rs, "recall", reading))
            _tally(det, group, reading, _over_archs(rs, "detection", reading))
            if reading in bug.violates:
                before = bug.versions[0].name
                for site in bug.sites:
                    flagged = all(c["observed"] == "U" for r in rs for c in r["cells"]
                                  if c["site"] == site.name and c["version"] == before and c["reading"] == reading)
                    _tally(site_rec, group, reading, flagged)
        a = agr.setdefault(group, {"bugs": 0, "matching": 0, "cells": 0, "unpredicted": 0,
                                   "unpredicted_in_site": 0, "wide_only": 0})
        a["bugs"] += 1
        for r in rs:
            a["matching"] += r["agreement"][0]
            a["cells"] += r["agreement"][1]
            a["unpredicted"] += sum(1 for c in r["changed"] if not c["in_site"] and not c["predicted"])
            a["unpredicted_in_site"] += sum(1 for c in r["changed"] if c["in_site"] and not c["predicted"])
            a["wide_only"] += sum(1 for c in r["changed"] if not c["in_site"] and c.get("predicted_wide_only"))
        statuses = {v.name: v.fix_status for v in bug.versions}
        for after in {a for r in rs for a in r["fix_acceptance"]}:
            g = group_of(bug, fix_group(statuses[after]))
            for reading in bug.fix_satisfies.get(after, ()):
                vals = [r["fix_acceptance"][after][reading] for r in rs if after in r["fix_acceptance"]]
                _tally(acc, g, reading, all(vals))
    return {"population": population, "differential": diff, "recall": rec, "site_recall": site_rec,
            "detection": det, "fix_acceptance": acc, "agreement": agr}


# ------------------------------------------------------------------------------------- markdown

def _groups(table: dict) -> list[str]:
    order = [f"held-out, {p}, {f}" for p in PROVENANCE for f in FIXES] + ["held-out, out-of-model"]
    order += [f"dev, {f}" for f in FIXES] + ["dev, out-of-model"]
    return [g for g in order if g in table]


def _frac(pair) -> str:
    return f"{pair[0]}/{pair[1]}" if pair[1] else "-"


def _table(summ: dict, key: str) -> list[str]:
    out = ["| group | relaxed | strict | issuer | defensive |", "|---|---|---|---|---|"]
    for g in _groups(summ[key]):
        out.append(f"| {g} | " + " | ".join(_frac(summ[key][g][r]) for r in READINGS) + " |")
    return out + [""]


def md_summary(summ: dict, title: str = "Summary") -> list[str]:
    out = [f"## {title}", "",
           "Counts are bugs (sites for site recall); a bug counts only when every arch scored agrees. "
           "Groups: held-out bugs by provenance (upstream: an upstream kernel never compiled before "
           "the freeze; probe-checked: a compiler bug whose pass was shown to fire by compile + grep; "
           "own-kernel: the user kernel is ours), dev bugs apart, out-of-model (cluster) bugs in their "
           "own row; then the fix (merged upstream, or synthetic: open PR, first commit, hand patch).", "",
           "### Population: bugs evaluated / bugs in the group", "",
           "A bug not evaluated counts as missing against its group's population: read each table "
           "below against this one.", "", "| group | evaluated / population |", "|---|---|"]
    for g in _groups(summ.get("population", {})):
        out.append(f"| {g} | {_frac(summ['population'][g])} |")
    out += ["",
           "### Differential recall: flagged before and clean after the primary fix", "",
           "Per reading in violates and the primary fix's fix_satisfies: the before is U and the "
           "primary after (versions[1]) is c at every site. A checker that flags everything fails it.", ""]
    out += _table(summ, "differential")
    out += ["### Recall: the before is flagged at the site, over the bugs it is a bug in", "",
            "Flagged / bugs whose before violates that reading (Bug.violates, decided from the memory "
            "model). A missing fence violates all four; a fence placed after the hand-off violates "
            "strict and defensive only.", ""]
    out += _table(summ, "recall")
    out += ["### Site recall: the same, per site", ""]
    out += _table(summ, "site_recall")
    out += ["### Detection: the before is flagged at the site, where predicted", "",
            "Detected / bugs whose before is predicted U in that reading.", ""]
    out += _table(summ, "detection")
    out += ["### Fix acceptance: the after is clean at the site", "",
            "Accepted / (after, reading) pairs in the record's fix_satisfies; groups by the after's "
            "own status.", ""]
    out += _table(summ, "fix_acceptance")
    out += ["### Prediction agreement", "",
            "Cells of relaxed, strict and issuer (defensive is derived, not counted).", "",
            "| group | bugs | cells matching | unpredicted extras | extras predicted only by wide Changes "
            "| unpredicted site changes |", "|---|---|---|---|---|---|"]
    for g in _groups(summ["agreement"]):
        a = summ["agreement"][g]
        out.append(f"| {g} | {a['bugs']} | {_frac((a['matching'], a['cells']))} | {a['unpredicted']} "
                   f"| {a.get('wide_only', 0)} | {a['unpredicted_in_site']} |")
    out += ["", "Unpredicted extras: changed findings outside every site and matched by no Change of "
            "the record. Wide Changes have no source or no target lines. Site changes are accounted "
            "for by the cells.", ""]
    return out


def _cell(c: dict) -> str:
    if c["predicted"] is None or c["predicted"] == c["observed"]:
        return c["observed"]
    return f"**{c['observed']}** (pred {c['predicted']})"


def md_bug(row: dict, bug) -> list[str]:
    out = [f"#### {row['arch']} ({row['source']})", ""]
    out.append("Method: " + (", ".join(f"{a} {m}" for a, m in row["method"].items()) or "-")
               + f". Agreement {_frac(row['agreement'])} cells.")
    out += ["", "| site | version | relaxed | strict | issuer | defensive |", "|---|---|---|---|---|---|"]
    by_cell: dict = {}
    for c in row["cells"]:
        by_cell.setdefault((c["site"], c["version"]), {})[c["reading"]] = c
    for (site, version), cs in by_cell.items():
        out.append(f"| {site} | {version} | " + " | ".join(_cell(cs[r]) for r in READINGS) + " |")
    out.append("")
    for key, notes in row["site_notes"].items():
        out += [f"- {key}: {n}" for n in notes]
    for key, inst in row.get("instances", {}).items():
        if any(n > 1 for _, n in inst.values()):
            out.append(f"- {key}: instantiations flagged " + ", ".join(
                f"{r} {k}/{n}" for r, (k, n) in inst.items()))
    for d in row["disagreements"]:
        out.append(f"- disagreement: {d['site']} / {d['version']} / {d['reading']}: predicted "
                   f"{d['predicted']}, observed {d['observed']}")
    out += md_changed(row["changed"])
    bg = ", ".join(f"{r} {n}" for r, n in row["background"].items())
    out += ["", f"Background (findings in before and after): {bg or '-'}."]
    out += [f"- note: {n}" for n in row["notes"]]
    if "repair" in row:
        out += md_repair(row["repair"])
    out.append("")
    return out


def md_changed(changed: list[dict]) -> list[str]:
    """The changed set: extras and Change-predicted items one per row; the site's own items that
    no Change names only counted (the cells account for them; the JSON lists them all)."""
    if not changed:
        return ["", "Changed set: none."]
    shown = [c for c in changed if not c["in_site"] or c["predicted"]]
    counted: dict = {}
    for c in changed:
        if c["in_site"] and not c["predicted"]:
            key = f"{c['reading']} {c['kind']} {c['direction']}"
            counted[key] = counted.get(key, 0) + 1
    out = ["", f"Changed set: {len(changed)} item(s)."]
    if shown:
        out += ["", "| after | reading | | kind | target | sources | site | predicted |",
                "|---|---|---|---|---|---|---|---|"]
        for c in shown:
            srcs = ", ".join(c["sources"][:3]) + (f" (+{len(c['sources']) - 3})" if len(c["sources"]) > 3 else "")
            out.append(f"| {c['version']} | {c['reading']} | {c['direction']} | {c['kind']} | `{c['target']}` "
                       f"| {srcs} | {'yes' if c['in_site'] else 'extra'} | {'yes' if c['predicted'] else 'no'} |")
    if counted:
        out += ["", "Site items named by no Change: " + ", ".join(f"{k} {n}" for k, n in counted.items()) + "."]
    return out


def md_repair(rep: dict) -> list[str]:
    out = ["", "Repair vs the maintainers" + (" (the fix moved a fence: optimize --mode strict added)"
                                              if rep["moved_fence"] else "") + ":", "",
           "| version / run | added | fences | static cost | clean at site | verify |", "|---|---|---|---|---|---|"]

    def clean(d):
        return ", ".join(r for r in READINGS if d.get(r)) or "none"

    for v, m in rep["maintainers"].items():
        out.append(f"| {v} (shipped) | - | {m['fences']} | {m['static_cost']} | {clean(m['clean_at_site'])} | - |")
    for r in rep["runs"]:
        if "error" in r:
            out.append(f"| fencecut {r['mode']} | error: {r['error']} | | | | |")
            continue
        added = f"{r['added']}" + (f" (-{r['removed']})" if r["removed"] else "")
        out.append(f"| fencecut {r['mode']} | {added} | {r['fences']} | {r['static_cost']} "
                   f"| {clean(r['clean_at_site'])} | {'ok' if r['verify'] else 'FAIL'} |")
    return out


def markdown(result: dict, bugs: dict, summ: dict, inputs_note: str) -> str:
    out = ["# P8 recall: fix-differential scoring", "",
           f"Generated {result['generated']} by `eval/bugcorpus.py` ({inputs_note}). Cells: U = flagged "
           "at the site, c = clean there; a mismatch with the frozen prediction is shown as "
           "**observed** (pred X). Methods: ordinal (the files differ only by fences: exact "
           "changed set) or predicate (site and Change matchers).", ""]
    out += md_summary(summ, "Summary (built PTX)")
    if result.get("summary_models"):
        out += md_summary(result["summary_models"], "Models only (predictions, not results)")
    out += ["## Not evaluated", ""]
    out += [f"- {s['bug']} ({s['split']}, {s['status']}): {s['reason']}" for s in result["not_evaluated"]] or ["- none"]
    out += ["", "## Bugs", ""]
    for bid, rs in _per_bug(result["bugs"]).items():
        bug = bugs[bid]
        out += [f"### {bid}", "", f"{bug.title}. Tier {bug.tier}, {bug.split}, {bug.kind}, "
                f"{bug_fix_group(bug)} fix; shape: {bug.shape}.", ""]
        for r in rs:
            out += md_bug(r, bug)
    return "\n".join(out) + "\n"


def write_reports(result: dict, bugs: dict, out: pathlib.Path, inputs_note: str = "") -> dict:
    """Write <out>.json and <out>.md; return the JSON document."""
    doc = {"generated": datetime.datetime.now().isoformat(timespec="seconds"), "inputs": inputs_note,
           "bugs": result["rows"], "not_evaluated": result["not_evaluated"]}
    built = [r for r in result["rows"] if r["source"] == "built"]
    models = [r for r in result["rows"] if r["source"] != "built"]
    summ = summary(built, bugs)
    doc["summary"] = summ
    doc["summary_models"] = summary(models, bugs) if models else {}
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    out.with_suffix(".md").write_text(markdown(doc, bugs, summ, inputs_note))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", action="store_true", help="score bugs that are not built on tests/bugmodels/")
    ap.add_argument("--models-only", action="store_true", help="never read built PTX (before the freeze)")
    ap.add_argument("--repair", action="store_true", help="Part 5: fencecut repair/optimize vs the maintainers")
    ap.add_argument("--ids", nargs="*", help="only these bug ids")
    ap.add_argument("--out", default=str(ROOT / "results" / "p8-recall"), help="output stem (.json, .md)")
    ap.add_argument("--built", default=str(BUILT), help=argparse.SUPPRESS)
    ap.add_argument("--models-dir", default=str(MODELS), help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    from corpus.build_bugs import load_bugs
    bugs = {bid: mod.BUG for bid, mod in load_bugs(args.ids or None).items()}
    result = evaluate(bugs, built=pathlib.Path(args.built), models=pathlib.Path(args.models_dir),
                      use_models=args.models, models_only=args.models_only, repair=args.repair)
    note = "models only" if args.models_only else ("built PTX, models as fallback" if args.models else "built PTX")
    out = pathlib.Path(args.out)
    if out.suffix in (".md", ".json"):
        out = out.with_suffix("")
    write_reports(result, bugs, out, note)
    print(f"{len(result['rows'])} bug x arch row(s), {len(result['not_evaluated'])} not evaluated -> "
          f"{out.with_suffix('.md')}, {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
