#!/usr/bin/env python3
"""The litmus oracle (P3 step 3, `personal/p3-plan.md`): the checker's verdicts on the tma-litmus
kernels against the model columns of the CPSC 521 predictions.

    scripts/capped.sh -m 3G .venv/bin/python scripts/litmus_oracle.py
    ... litmus_oracle.py --arch sm_90a --rows 'mpa/*,war/uni' --no-p7

Tables
    predictions  tma-litmus docs/predictions.json, the G->A rows (64)
    p7           tests/data/p7_predictions.json (P7 amendments of docs/test-catalog.md): G->A rows
                 are compared like the predictions; 'cluster' rows (cld) are checked for cluster
                 scope only; other directions (the gen_rd rows, G->G) are skipped and listed.

Per row and per arch whose PTX holds the entry `tl_<family>__<variant>` (corpus/out/litmus):
  - the test pair is selected on the INPUT side, by the litmus source tag of each instruction
    (srcloc.LineInfo.tag): sources tagged SOURCE_TAGS (plus CA_SOURCE_TAGS in the mpa_ca*
    families, where the source instruction is the cp.async wait or cp.async.mbarrier.arrive) and
    sinks tagged SINK_TAGS;
  - check.check(fg, readings=('relaxed', 'strict', 'issuer'), sources=, sinks=, address=False,
    explain=False) gives one verdict per reading plus 'defensive';
  - model A <=> checker verdict in {'unfenced', 'race'}. Columns: relaxed vs MC-blk (MC when the
    row has no MC-blk column), strict vs MT, issuer vs MI, defensive vs (MT = A or MI = A).

Gate (exit status 1): a miss not in the allowlist; an allowlisted miss that now agrees; a row with 0
tagged sinks, or 0 tagged sources and no cpasync-unobserved note on a tagged instruction; a cluster
row with a CTA-scope relaxed finding or an 'unfenced' relaxed verdict; an exception.

Outputs: results/litmus-oracle.json and results/litmus-oracle.md (--out to change the stem).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import pathlib
import re
import sys
import time
import traceback
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fencecut import check as checker  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.graph import build_graph, unfenced_pairs  # noqa: E402
from fencecut.ptx import parse_file  # noqa: E402
from fencecut.srcloc import LineInfo  # noqa: E402

import tl_paths  # noqa: E402

tl_paths.remap_sources()       # tma-litmus tags from $TMA_LITMUS when the PTX's source paths are missing

LITMUS = ROOT / "corpus" / "out" / "litmus"
PREDICTIONS = tl_paths.TL / "docs" / "predictions.json"
P7 = ROOT / "tests" / "data" / "p7_predictions.json"
OUT = ROOT / "results" / "litmus-oracle"
ARCHS = ("sm_90a", "sm_100a")

SOURCE_TAGS = frozenset({"X", "burst", "Xb", "Xc", "Xr", "Xs"})
CA_SOURCE_TAGS = frozenset({"ca_wait", "arrive", "young"})     # mpa_ca* families only
SINK_TAGS = frozenset({"issue", "mma"})

READINGS = ("relaxed", "strict", "issuer", "defensive")
CHECK_READINGS = ("relaxed", "strict", "issuer")
MODEL_COLUMN = {"relaxed": ("MC-blk", "MC"), "strict": ("MT",), "issuer": ("MI",)}
ALLOWS = ("unfenced", "race")          # checker verdicts that mean "the weak outcome is allowed"

# Expected misses: (table, row, reading) -> why. Any arch.
ALLOWLIST: dict[tuple[str, str, str], str] = {
    **{("predictions", "war/uni", r): "one-way ::read release/acquire pair not credited in v1; "
       "conservative" for r in READINGS},
    ("predictions", "mpa_relay/pf_l", "relaxed"):
        "every-path vs some-path: the writer -> bar 2 -> issuer route bypasses the relay's fence; "
        "alt-route-fenced",
}


# ---------------------------------------------------------------------------------- inputs
ENTRY_RE = re.compile(r"^[ \t]*(?:\.(?:visible|weak|extern)\s+)*\.entry\s+([A-Za-z_$][\w$]*)", re.M)


def entry_map(litmus_dir: pathlib.Path, arch: str) -> dict[str, pathlib.Path]:
    """Entry name -> PTX file, from the `.entry` names of every <litmus_dir>/*.<arch>.ptx."""
    out: dict[str, pathlib.Path] = {}
    for path in sorted(litmus_dir.glob(f"*.{arch}.ptx")):
        for m in ENTRY_RE.finditer(path.read_text()):
            out.setdefault(m.group(1), path)
    return out


def entry_name(row: str) -> str:
    """'mpa_relay/pf_l' -> 'tl_mpa_relay__pf_l'."""
    family, variant = row.split("/", 1)
    return f"tl_{family}__{variant}"


def family_of(row: str) -> str:
    return row.split("/", 1)[0]


def source_tags(family: str) -> frozenset:
    return SOURCE_TAGS | CA_SOURCE_TAGS if family.startswith("mpa_ca") else SOURCE_TAGS


def select(fg, lines, family: str):
    """The tagged test pair: (sources, sinks) of fg whose instruction carries a test tag."""
    st = source_tags(family)
    sources = [s for s in fg.sources if lines.tag(s.instr) in st]
    sinks = [t for t in fg.sinks if lines.tag(t.instr) in SINK_TAGS]
    return sources, sinks


def load_table(path: pathlib.Path) -> dict[str, dict]:
    return json.loads(path.read_text())["rows"]


def row_kind(row: dict) -> str:
    """'compare' (a G->A row), 'cluster' (out of model: scope check) or 'skip' (other directions)."""
    if row.get("dir") != "G->A":
        return "skip"
    return "cluster" if row.get("class") == "cluster" else "compare"


def model_value(row: dict, reading: str) -> tuple[str | None, str | None]:
    """(model verdict 'A'|'F', column used), or (None, None) if the row has no such column."""
    if reading == "defensive":
        mt, mi = row.get("MT"), row.get("MI")
        if mt is None or mi is None:
            return None, None
        return ("A" if "A" in (mt, mi) else "F"), "MT|MI"
    for col in MODEL_COLUMN[reading]:
        if row.get(col) in ("A", "F"):
            return row[col], col
    return None, None


def checker_value(verdict: str) -> str:
    """'A' if the checker allows the weak outcome ('unfenced' or 'race'), else 'F'."""
    return "A" if verdict in ALLOWS else "F"


def select_rows(table: dict[str, dict], patterns: list[str] | None) -> dict[str, dict]:
    if not patterns:
        return dict(table)
    return {k: v for k, v in table.items() if any(fnmatch.fnmatchcase(k, p) for p in patterns)}


# ---------------------------------------------------------------------------------- one row
def body_keys(fg) -> tuple[str, str]:
    """Two hashes of the entry's body, to count rows that the checker cannot tell apart:
    'text': every statement except `.loc`, with the entry name and label/info numbers normalised;
    'events': the opcodes of the graph's event instructions, in order (delay/spin loops vanish)."""
    func = fg.func
    parts = []
    for s in func.stmts:
        if s.kind == "directive" and s.text.startswith(".loc"):
            continue
        t = s.text.replace(func.name, "<entry>")
        t = re.sub(r"\$L__(BB|info_string)\d+", r"$L__\1", t)
        parts.append(re.sub(r"\s+", " ", t))
    text = hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16]
    ev = [s.op for k, s in enumerate(fg.classified.instrs) if ("in", k) in fg.g]
    events = hashlib.sha1("|".join(ev).encode()).hexdigest()[:16]
    return text, events


def run_row(table: str, name: str, row: dict, arch: str, mod, func, symbols=None,
            check_fn=None, ptx_file: str = "") -> list[dict]:
    """Build the graph of one entry, select the tagged pair, run the checker; one result per
    reading (dicts, see the module docstring)."""
    check_fn = check_fn or checker.check
    family = family_of(name)
    kind = row_kind(row)
    t0 = time.perf_counter()
    fg = build_graph(mod, func, symbols)
    lines = LineInfo(mod, func)
    sources, sinks = select(fg, lines, family)
    st = source_tags(family)
    race_notes = [n for n in fg.notes if n.kind == "cpasync-unobserved"
                  and n.instr is not None and lines.tag(n.instr) in st]
    src_ids, snk_ids = {s.instr for s in sources}, {t.instr for t in sinks}
    pairs = unfenced_pairs(fg)
    tagged = sum(1 for (s, t) in pairs if s in src_ids and t in snk_ids)
    noise = len(pairs) - tagged
    text_key, event_key = body_keys(fg)
    report = check_fn(fg, readings=CHECK_READINGS, sources=sources, sinks=sinks, address=False,
                      explain=False, file=ptx_file)
    # The alt-route column (D6, a hint): does every CTA-scope relaxed finding of the test pair have
    # a covering fence on some route? Only with the real checker (fake checkers in the tests skip it).
    alt_route = None
    if check_fn is checker.check:
        from fencecut import explain
        rel = [f for f in report.findings if f.reading == "relaxed" and f.scope == "cta"]
        if rel:
            explain.annotate(fg, rel)
            alt_route = all("alt-route-fenced" in f.tags for f in rel)
    elapsed = time.perf_counter() - t0
    common = {
        "table": table, "row": name, "family": family, "arch": arch, "kind": kind,
        "entry": func.name, "file": ptx_file,
        "tagged_sources": len(sources), "tagged_sinks": len(sinks),
        "tagged_race_notes": len(race_notes),
        "tagged_unfenced_pairs": tagged, "untagged_unfenced_pairs": noise,
        "cluster_sources": sum(1 for s in sources if s.cluster),
        "body_text": text_key, "body_events": event_key, "time_s": round(elapsed, 3),
        "catalog_line": row.get("catalog_line"),
    }
    out = []
    for reading in READINGS:
        verdict = report.verdict.get(reading)
        res = dict(common, reading=reading, checker_verdict=verdict,
                   checker=checker_value(verdict) if verdict is not None else None)
        model, col = model_value(row, reading)
        res.update(model=model, column=col)
        if reading != "defensive":
            fs = [f for f in report.findings if f.reading == reading]
            res["findings"] = len(fs)
            res["finding_scopes"] = dict(Counter(f.scope for f in fs))
        if reading == "relaxed":
            res["alt_route_fenced"] = alt_route
        if kind == "compare":
            res["agree"] = None if model is None or res["checker"] is None else model == res["checker"]
        else:
            res["agree"] = None
        if kind == "cluster" and reading == "relaxed":
            res["cluster_ok"] = (verdict != "unfenced"
                                 and res["finding_scopes"].get("cta", 0) == 0)
        out.append(res)
    return out


# ---------------------------------------------------------------------------------- gate
def gate(results: list[dict], allowlist: dict[tuple[str, str, str], str] = ALLOWLIST) -> list[str]:
    """Failures of the gate (empty = pass); see the module docstring."""
    fails: list[str] = []
    seen_rows = set()
    for r in results:
        where = f"{r['table']} {r['row']} {r['arch']}"
        if "error" in r:
            if (r["table"], r["row"], r["arch"]) not in seen_rows:
                fails.append(f"{where}: exception {r['error']}")
                seen_rows.add((r["table"], r["row"], r["arch"]))
            continue
        if r["reading"] == "relaxed" and r["kind"] != "skip":
            if r["tagged_sinks"] == 0:
                fails.append(f"{where}: 0 tagged sinks")
            if r["tagged_sources"] == 0 and r.get("tagged_race_notes", 0) == 0:
                fails.append(f"{where}: 0 tagged sources (and no tagged cpasync-unobserved note)")
            if r["kind"] == "cluster" and not r.get("cluster_ok", False):
                fails.append(f"{where}: cluster row with a CTA-scope relaxed finding "
                             f"(verdict {r['checker_verdict']}, scopes {r.get('finding_scopes')})")
        if r["kind"] != "compare" or r["agree"] is None:
            continue
        key = (r["table"], r["row"], r["reading"])
        if key in allowlist:
            if r["agree"]:
                fails.append(f"{where} {r['reading']}: allowlisted miss now agrees "
                             f"(model {r['model']}, checker {r['checker_verdict']}); "
                             "update the allowlist")
        elif not r["agree"]:
            fails.append(f"{where} {r['reading']}: miss (model {r['model']} [{r['column']}], "
                         f"checker {r['checker_verdict']})")
    return fails


# ---------------------------------------------------------------------------------- report
def confusion(results: list[dict], table: str, arch: str, reading: str) -> dict[str, int]:
    """Counts 'AA', 'AF', 'FA', 'FF' (model, checker) over the compared rows."""
    c = Counter()
    for r in results:
        if (r["table"], r["arch"], r["reading"], r["kind"]) == (table, arch, reading, "compare") \
                and r.get("agree") is not None:
            c[r["model"] + r["checker"]] += 1
    return {k: c.get(k, 0) for k in ("AA", "AF", "FA", "FF")}


def duplicate_bodies(results: list[dict], table: str, arch: str, key: str) -> tuple[int, list]:
    """Rows of (table, arch) that share a body hash with another row of the same family: their
    count beyond the first of each group, and the groups."""
    groups = defaultdict(list)
    for r in results:
        if (r["table"], r["arch"], r["reading"]) == (table, arch, "relaxed") and "error" not in r \
                and r["kind"] == "compare":
            groups[(r["family"], r[key])].append(r["row"])
    multi = [sorted(v) for v in groups.values() if len(v) > 1]
    return sum(len(v) - 1 for v in multi), sorted(multi)


def reading_notes(results: list[dict], table: str, arch: str) -> list[str]:
    """How to read one confusion table: agreement over distinct event sequences, recall on the
    forbidden rows, the cells where the model allows and the checker says clean (unsound), and
    the score of a checker that always says `unfenced` (the trivial baseline)."""
    out = []
    for reading in READINGS:
        c = confusion(results, table, arch, reading)
        n = sum(c.values())
        if not n:
            continue
        seen = {}
        for r in results:
            if (r["table"], r["arch"], r["reading"], r["kind"]) == (table, arch, reading, "compare") \
                    and r.get("agree") is not None:
                seen.setdefault((r["family"], r.get("body_events"), r["model"]), r["agree"])
        forb = c["FF"] + c["FA"]
        out.append(f"- {reading}: {sum(seen.values())}/{len(seen)} on distinct event sequences; "
                   f"forbidden rows {c['FF']}/{forb}; unsound cells (model A, checker clean) "
                   f"{c['AF']}; always-`unfenced` baseline {c['AA'] + c['AF']}/{n}.")
    return out


def arch_identical(results: list[dict], table: str, archs: list[str]) -> tuple[int, int]:
    """(cells with the same checker verdict on every arch, cells present on every arch)."""
    cells = defaultdict(dict)
    for r in results:
        if r["table"] == table and r["kind"] == "compare" and r.get("checker") is not None:
            cells[(r["row"], r["reading"])][r["arch"]] = r["checker"]
    both = [v for v in cells.values() if all(a in v for a in archs)]
    return sum(len(set(v.values())) == 1 for v in both), len(both)


READING_GUIDE = (
    "**How to read these numbers.** This is a regression suite, not a held-out test: the readings "
    "were designed with these rows in view (the Strict `unfixable` rule of p3-plan D1 fixed "
    "`mbar_cut_pf_i`). Agreement is for the tagged test pair only; whole-kernel verdicts without the "
    "tag filter agree less often. Delay and spin variants have the same event sequence as `none`, "
    "so the distinct-sequence count is the fair one. Most rows are allowed (A), so a checker that "
    "always says `unfenced` already scores high: the informative numbers are the forbidden rows and "
    "the unsound cells (model A, checker clean), listed under each table. Defensive is Strict ∪ "
    "Issuer, not an independent test. Cluster-scope rows are excluded (`clean` means clean at CTA "
    "scope).")


def markdown(results: list[dict], fails: list[str], skipped: list[str], missing: list[str],
             archs: list[str], tables: list[str]) -> str:
    out = ["# Litmus oracle", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/litmus_oracle.py`. "
           "Model A <=> checker `unfenced` or `race`. Test pair selected on the input side by "
           f"source tags {sorted(SOURCE_TAGS)} (+ {sorted(CA_SOURCE_TAGS)} in mpa_ca*) and sink "
           f"tags {sorted(SINK_TAGS)}.", "",
           f"**Gate: {'PASS' if not fails else 'FAIL'}** ({len(fails)} failure(s))", "",
           READING_GUIDE, ""]
    for table in tables:
        same, n = arch_identical(results, table, archs)
        if len(archs) > 1 and n:
            out.append(f"- {table}: {same}/{n} row × reading cells give the same verdict on "
                       f"{' and '.join(archs)}, so the second arch is a consistency check, not "
                       "independent evidence.")
    out.append("")
    for f in fails:
        out.append(f"- {f}")
    if fails:
        out.append("")
    for table in tables:
        for arch in archs:
            rs = [r for r in results if r["table"] == table and r["arch"] == arch]
            if not rs:
                continue
            nrows = len({r["row"] for r in rs if r["kind"] == "compare"})
            out += [f"## {table}, {arch} ({nrows} compared rows)", ""]
            out.append("| reading vs column | agree | model A, chk A | model A, chk F "
                       "| model F, chk A | model F, chk F |")
            out.append("|---|---|---|---|---|---|")
            for reading in READINGS:
                c = confusion(results, table, arch, reading)
                n = sum(c.values())
                col = {"relaxed": "MC-blk (MC)", "strict": "MT", "issuer": "MI",
                       "defensive": "MT∨MI"}[reading]
                out.append(f"| {reading} vs {col} | {c['AA'] + c['FF']}/{n} | {c['AA']} | "
                           f"{c['AF']} | {c['FA']} | {c['FF']} |")
            out.append("")
            out += reading_notes(results, table, arch)
            out.append("")
            for key, what in (("body_text", "identical PTX text (modulo names, `.loc`)"),
                              ("body_events", "identical event sequence (delay/spin loops vanish)")):
                n, groups = duplicate_bodies(results, table, arch, key)
                out.append(f"- Rows sharing an {what} with another row of the same family: "
                           f"{n} beyond the first of {len(groups)} group(s)"
                           + (": " + "; ".join(", ".join(g) for g in groups) if groups else "."))
            mc = sorted({r["row"] for r in rs if r["reading"] == "relaxed" and r["column"] == "MC"})
            if mc:
                out.append(f"- Relaxed compared with MC (the row has no MC-blk column): "
                           f"{', '.join(mc)}.")
            out.append("")
            out.append("| row | src | snk | noise | relaxed | strict | issuer | defensive | note |")
            out.append("|---|---|---|---|---|---|---|---|---|")
            by_row = defaultdict(dict)
            for r in rs:
                by_row[r["row"]][r.get("reading", "")] = r
            for row in sorted(by_row):
                rr = by_row[row]
                any_r = next(iter(rr.values()))
                if "error" in any_r:
                    out.append(f"| {row} | | | | | | | | error: {any_r['error']} |")
                    continue
                cells, notes, why = [], [], defaultdict(list)
                for reading in READINGS:
                    r = rr.get(reading)
                    if r is None:
                        cells.append("")
                        continue
                    cell = f"{r['model'] or '–'}/{r['checker_verdict']}"
                    if r["agree"] is False:
                        allowed = (table, row, reading) in ALLOWLIST
                        cell = f"**{cell}** {'(allowlisted)' if allowed else 'MISS'}"
                        if allowed:
                            why[ALLOWLIST[(table, row, reading)]].append(reading)
                    cells.append(cell)
                notes += [f"{', '.join(rds)}: {w}" for w, rds in why.items()]
                if any_r["kind"] == "cluster":
                    notes.append("cluster row: " + ("cluster scope ok" if rr["relaxed"].get("cluster_ok")
                                                    else "CTA-scope finding"))
                if any_r["tagged_race_notes"]:
                    notes.append(f"{any_r['tagged_race_notes']} tagged cpasync-unobserved note(s)")
                out.append(f"| {row} | {any_r['tagged_sources']} | {any_r['tagged_sinks']} | "
                           f"{any_r['untagged_unfenced_pairs']} | " + " | ".join(cells)
                           + f" | {'; '.join(dict.fromkeys(notes))} |")
            out.append("")
    out += ["## Allowlisted misses", ""]
    for (table, row, reading), reason in ALLOWLIST.items():
        out.append(f"- `{table}` `{row}` × {reading}: {reason}")
    out.append("")
    alt = sorted({(r["table"], r["row"], r["arch"]) for r in results
                  if r.get("reading") == "relaxed" and r.get("alt_route_fenced")})
    out += ["## Fenced on some route (`alt-route-fenced`, D6: a hint, never a pass)", "",
            "Relaxed rows whose every CTA-scope finding has a covering fence on some route:", ""]
    out += [f"- `{t}` `{r}` {a}" for t, r, a in alt] or ["- none"]
    out.append("")
    if skipped:
        out += ["## Skipped rows (not G->A)", "", ", ".join(skipped), ""]
    if missing:
        out += ["## Rows with no entry in any selected arch", "", ", ".join(missing), ""]
    out.append("Cells: model/checker verdict. `src`/`snk`: tagged sources and sinks; `noise`: "
               "unfenced pairs (graph.unfenced_pairs) whose source or sink is untagged. Cluster rows "
               "(cld) are not compared: their cells are informational, and the gate checks that "
               "no relaxed finding has CTA scope.")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------- main
def run(tables: dict[str, dict[str, dict]], archs: list[str], litmus_dir: pathlib.Path,
        check_fn=None, log=print):
    """Run every row of every table on every arch where its entry exists. Returns (results,
    skipped rows, rows with no entry)."""
    results: list[dict] = []
    skipped, missing = [], []
    plan: dict[str, dict[pathlib.Path, list]] = {a: defaultdict(list) for a in archs}
    emaps = {a: entry_map(litmus_dir, a) for a in archs}
    for table, rows in tables.items():
        for name, row in rows.items():
            if row_kind(row) == "skip":
                skipped.append(f"{table}:{name} ({row.get('dir')})")
                continue
            found = False
            for a in archs:
                path = emaps[a].get(entry_name(name))
                if path is not None:
                    plan[a][path].append((table, name, row))
                    found = True
            if not found:
                missing.append(f"{table}:{name}")
    for a in archs:
        for path, todo in plan[a].items():
            mod = parse_file(path)            # each file parsed once per arch
            symbols = module_symbols(mod)
            for table, name, row in todo:
                func = mod.function(entry_name(name))
                try:
                    results += run_row(table, name, row, a, mod, func, symbols, check_fn,
                                       str(path.relative_to(ROOT)) if path.is_relative_to(ROOT)
                                       else str(path))
                except NotImplementedError:
                    raise
                except Exception as e:      # noqa: BLE001 - recorded, fails the gate
                    log(f"  {table} {name} {a}: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    results.append({"table": table, "row": name, "family": family_of(name),
                                    "arch": a, "kind": row_kind(row), "reading": None,
                                    "error": f"{type(e).__name__}: {e}"})
            del mod, symbols
    return results, skipped, missing


def summary(results: list[dict], fails: list[str], archs, tables) -> str:
    lines = []
    for table in tables:
        for arch in archs:
            parts = []
            for reading in READINGS:
                c = confusion(results, table, arch, reading)
                n = sum(c.values())
                if n:
                    parts.append(f"{reading} {c['AA'] + c['FF']}/{n}")
            ncl = [r for r in results if (r["table"], r["arch"], r.get("reading")) ==
                   (table, arch, "relaxed") and r["kind"] == "cluster"]
            if ncl:
                parts.append(f"cluster scope ok {sum(bool(r.get('cluster_ok')) for r in ncl)}"
                             f"/{len(ncl)}")
            if parts:
                lines.append(f"{table:12s} {arch:8s} " + ", ".join(parts))
    lines.append(f"gate: {'PASS' if not fails else 'FAIL'}")
    lines += [f"  - {f}" for f in fails[:20]]
    if len(fails) > 20:
        lines.append(f"  ... {len(fails) - 20} more")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", choices=ARCHS, action="append",
                    help="arch to run (repeatable; default both)")
    ap.add_argument("--rows", help="comma-separated row names or globs, e.g. 'mpa/*,war/uni'")
    ap.add_argument("--no-p7", action="store_true", help="skip the P7 table")
    ap.add_argument("--predictions", type=pathlib.Path, default=PREDICTIONS)
    ap.add_argument("--p7", type=pathlib.Path, default=P7)
    ap.add_argument("--litmus", type=pathlib.Path, default=LITMUS)
    ap.add_argument("--out", type=pathlib.Path, default=OUT,
                    help="output stem (.json and .md are appended)")
    args = ap.parse_args(argv)
    archs = args.arch or list(ARCHS)
    patterns = [p.strip() for p in args.rows.split(",")] if args.rows else None

    tables = {"predictions": select_rows(load_table(args.predictions), patterns)}
    if not args.no_p7:
        tables["p7"] = select_rows(load_table(args.p7), patterns)
    t0 = time.perf_counter()
    try:
        results, skipped, missing = run(tables, archs, args.litmus)
    except NotImplementedError as e:
        print(f"check.check is not implemented yet ({e!r}); nothing written.", file=sys.stderr)
        return 2
    fails = gate(results)
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "archs": archs,
           "tables": {t: str(p) for t, p in (("predictions", args.predictions), ("p7", args.p7))
                      if t in tables},
           "rows_filter": patterns, "gate": {"ok": not fails, "failures": fails},
           "allowlist": [{"table": t, "row": r, "reading": g, "why": w}
                         for (t, r, g), w in ALLOWLIST.items()],
           "skipped": skipped, "missing": missing, "time_s": round(time.perf_counter() - t0, 1),
           "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    args.out.with_suffix(".md").write_text(
        markdown(results, fails, skipped, missing, archs, list(tables)))
    print(summary(results, fails, archs, list(tables)))
    if missing:
        print(f"rows with no entry: {', '.join(missing)}")
    print(f"skipped (not G->A): {len(skipped)}; wrote {args.out}.json/.md "
          f"in {doc['time_s']} s")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
