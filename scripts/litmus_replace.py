#!/usr/bin/env python3
"""Litmus re-placement (P4 step C2, the static half of P6a; `personal/p4-plan.md`).

    free -m && scripts/heavy.sh scripts/capped.sh -m 3G .venv/bin/python scripts/litmus_replace.py
    ... litmus_replace.py --arch sm_90a --family mpa,war --no-ptxas

Tests and variants come from the tma-litmus registry (build/registry.json): a family is a test;
its `baseline` row is the unfenced variant and its `fenced` rows whose items hold a shared-memory
proxy fence are the hand placements (slot items: `ProxyAsyncSharedCta`, `ProxyAsync`,
`ProxyAsyncSharedCluster`, one-way `Uni*`). The reading each hand placement is meant to satisfy
comes from the model columns of the predictions (tma-litmus docs/predictions.json, then the P7 table
tests/data/p7_predictions.json; a `_lat` family uses its base family's rows): relaxed when MC-blk
(else MC) is F, strict when MT is F, defensive when MT and MI are both F.

Per litmus file and arch, for each mode in relaxed / strict / defensive / strict-unweighted (strict
commodities with unit costs; its hand rows are those meant for strict):
  optimize   every hand variant of the file re-placed in one module (baselines untouched, so the
             cubin keeps its own stale control);
  repair     every baseline variant repaired in one module (hand variants untouched).
Each output gets the statement diff, the checker rerun (placecheck.rerun: the mode's reading clean
up to residue and Strict's unfixable rows; relaxed clean for every mode), async->generic (optimize),
the tagged-pair verdicts (the litmus oracle's test pair, scripts/litmus_oracle.py), ptxas with the
producer's flags and the SASS position check against the input build. The input build is also
compared with the tma-litmus build (A/A: identical SASS per function).

Costs are compared twice:
  whole   the placement fencecut ships (every source and sink of the entry) against the hand
          variant's owned fences (EntryResult.shipped). The hand variants fence the test pair
          only, so they may leave untagged ("noise") routes open; then the whole-entry costs are
          not comparable.
  pair    the same operation on a copy of the graph restricted to the tagged test pair (sources
          and sinks as in litmus_oracle.select): the hand fences on the test routes (shipped)
          against fencecut's cut for the same commodities. This is the row classification.

Outputs: results/litmus-replace.{json,md}; results/litmus-replace/<mode>.<op>/<arch>/<stem>.{ptx,cubin}.gz
and results/litmus-replace/input/<arch>/<stem>.cubin.gz; results/litmus-replace/manifest.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile
import time
import traceback
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fencecut import check as checker  # noqa: E402
from fencecut import graph, place, placecheck, toolchain, weights  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.ownership import ordinals  # noqa: E402
from fencecut.ptx import parse, parse_file  # noqa: E402
from fencecut.sites import After, Before, FallInto, Split  # noqa: E402
from fencecut.srcloc import LineInfo  # noqa: E402

import litmus_oracle as oracle  # noqa: E402

LITMUS = ROOT / "corpus" / "out" / "litmus"
TL = oracle.tl_paths.TL                               # $TMA_LITMUS, else the sibling checkout
REGISTRY = TL / "build" / "registry.json"
TL_BUILD = TL / "build"
OUT = ROOT / "results" / "litmus-replace"
REPORT = ROOT / "results" / "litmus-replace"         # .json / .md
ARCHS = ("sm_90a", "sm_100a")
MODES = ("relaxed", "strict", "defensive", "strict-unweighted")
# the reading a mode is checked against when matching hand rows (meant_for): strict-unweighted
# cuts the strict commodities with unit costs (place.base_mode), so it is classified like strict
READING_OF_MODE = {"strict-unweighted": "strict"}


def reading_of(mode: str) -> str:
    return READING_OF_MODE.get(mode, mode)
OPS = ("optimize", "repair")

SHARED_FENCES = ("ProxyAsyncSharedCta", "ProxyAsync", "ProxyAsyncSharedCluster")
COMPARABLE_FENCES = ("ProxyAsyncSharedCta",)
# The hardware cubins keep unqualified fences whole (no F4 split): the split changes SASS at GPU scope
# (coordinator decision 2026-12-04). One documented F4-split output is made separately (F4_DOC).
KEEP_UNQUALIFIED = True
F4_DOC = ("cowr", "tl_cowr__pf_all", "relaxed")       # (file stem, entry, mode)
# ntid: the litmus kernels have no .reqntid, and their block size is not a per-family constant
# (tma-litmus runner/layouts/*.block(s) depends on the config knobs writer_warps / stress_warps), so
# the placer's 32-warp fallback for an 'all' guard is kept.
# Families that are not a CTA-scope G->A test of shared memory: the cluster family (out of
# fencecut's model, F8) and the global-memory family (its test pair is in global memory).
NOT_COMPARABLE_FAMILY = {
    "cld": "cluster-scope test (fencecut's model is CTA scope, F8)",
    "gla": "global-memory test pair (fencecut models shared memory only)",
}
# Families left out: async->generic tests, negative fixtures, sm_89 emulations.
SKIP_FAMILY_PREFIX = ("neg_",)
SKIP_FAMILY = {"mpc": "async->generic test", "mpc_lat": "async->generic test",
               "srcr": "async->generic test", "mpg": "async->generic test"}


# ---------------------------------------------------------------------------------- tests
@dataclasses.dataclass
class Variant:
    family: str
    row: str                 # registry row id
    entry: str               # kernel name
    row_class: str           # 'baseline' or 'fenced'
    items: dict              # slot -> item
    model: dict              # reading -> 'A'|'F'|None ('relaxed', 'strict', 'issuer')
    model_src: str           # 'predictions:<row>' / 'p7:<row>' / ''

    @property
    def hand(self) -> bool:
        return self.row_class == "fenced"

    def meant_for(self) -> list[str]:
        m = self.model
        out = []
        if m.get("relaxed") == "F":
            out.append("relaxed")
        if m.get("strict") == "F":
            out.append("strict")
        if m.get("strict") == "F" and m.get("issuer") == "F":
            out.append("defensive")
        return out

    def not_comparable(self) -> str:
        if self.family in NOT_COMPARABLE_FAMILY:
            return NOT_COMPARABLE_FAMILY[self.family]
        kinds = set(self.items.values())
        if any(k.startswith("Uni") for k in kinds):
            return "one-way fences (pinned; the checker credits no one-way pair in v1)"
        if "ProxyAsyncSharedCluster" in kinds:
            return ".shared::cluster fence (pinned)"
        if "ProxyAsync" in kinds:
            return ("unqualified fence, kept whole (keep_unqualified for the hardware cubins; the F4 split "
                    "is documented separately)")
        return ""


def model_of(family: str, row: str, tables: dict) -> tuple[dict, str]:
    base = family[:-4] if family.endswith("_lat") else family
    for tname in ("predictions", "p7"):
        r = tables.get(tname, {}).get(f"{base}/{row}")
        if r is not None and r.get("dir") == "G->A":
            out = {}
            for reading in ("relaxed", "strict", "issuer"):
                out[reading] = oracle.model_value(r, reading)[0]
            return out, f"{tname}:{base}/{row}"
    return {"relaxed": None, "strict": None, "issuer": None}, ""


def load_tests(tables: dict) -> tuple[dict[str, list[Variant]], list[str]]:
    """family -> its variants (baseline first), and the families skipped with why."""
    reg = json.loads(REGISTRY.read_text())
    tests, skipped = {}, []
    for fam in reg["families"]:
        name = fam["name"]
        if not set(fam.get("archs", ())) & set(ARCHS):
            continue
        if name.startswith(SKIP_FAMILY_PREFIX):
            skipped.append(f"{name} (negative fixture)")
            continue
        if name in SKIP_FAMILY:
            skipped.append(f"{name} ({SKIP_FAMILY[name]})")
            continue
        base = [r for r in fam["rows"] if r.get("row_class") == "baseline"]
        hand = [r for r in fam["rows"] if r.get("row_class") == "fenced"
                and any(str(v) in SHARED_FENCES or str(v).startswith("Uni")
                        for v in (r.get("items") or {}).values())]
        if not base or not hand:
            skipped.append(f"{name} (no baseline + shared-memory hand fence pair)")
            continue
        out = []
        for r in base + hand:
            model, src = model_of(name, r["id"], tables)
            out.append(Variant(name, r["id"], r["kernel"], r["row_class"], dict(r.get("items") or {}),
                               model, src))
        tests[name] = out
    return tests, skipped


# ---------------------------------------------------------------------------------- helpers
def symbols_copy(sym):
    return set(sym[0]), set(sym[1])


class Where:
    """Statement / instruction descriptions of one entry."""

    def __init__(self, mod, fg):
        self.fg = fg
        self.instrs = fg.classified.instrs
        self.k_of_stmt = {s.idx: k for k, s in enumerate(self.instrs)}
        self.lines = LineInfo(mod, fg.func)
        self.ords = ordinals(self.instrs)

    def instr(self, k: int) -> str:
        s = self.instrs[k]
        tag = self.lines.tag(k)
        return f"L{s.line} `{s.op}`" + (f" [{tag}]" if tag else "")

    def gap_key(self, k: int, after: bool) -> int:
        """The number of edit-invariant instructions before a gap (before or after instr k)."""
        n = 0
        for j in range(0, k + (1 if after else 0)):
            if self.ords[j] is not None:
                n += 1
        return n

    def site(self, site) -> tuple[str, int | None]:
        stmts = self.fg.func.stmts
        g = f"@{'!' if site.guard[1] else ''}{site.guard[0]} " if getattr(site, "guard", None) else ""
        if isinstance(site, (Before, After)):
            k = self.k_of_stmt.get(site.stmt)
            after = isinstance(site, After)
            word = "after" if after else "before"
            if k is None:
                return f"{g}{word} L{stmts[site.stmt].line}", None
            return f"{g}{word} {self.instr(k)}", self.gap_key(k, after)
        if isinstance(site, Split):
            return f"{g}on the jump L{stmts[site.branch].line} -> {site.label} (trampoline)", None
        if isinstance(site, FallInto):
            return f"{g}on the fallthrough after L{stmts[site.branch].line}", None
        return repr(site), None

    def fence_gap(self, k: int) -> int:
        return self.gap_key(k, after=False)


def select_pair(fg, mod, family: str):
    lines = LineInfo(mod, fg.func)
    return oracle.select(fg, lines, family)


def pair_report(fg, mod, family):
    src, snk = select_pair(fg, mod, family)
    rep = checker.check(fg, readings=("relaxed", "strict", "issuer"), sources=src, sinks=snk,
                        address=False, explain=False)
    return rep, len(src), len(snk)


def restricted(fg, mod, family):
    src, snk = select_pair(fg, mod, family)
    return dataclasses.replace(fg, sources=list(src), sinks=list(snk))


def gz_write(path: pathlib.Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(str(path), "wb", mtime=0) as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def rel(p: pathlib.Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ---------------------------------------------------------------------------------- one entry
def fence_status(res, k: int) -> str:
    if res is None or res.operation != "optimize":
        return ""
    if k in res.pinned:
        return f"pinned: {res.pinned[k]}"
    if k in res.kept:
        return "kept" + (" (split: cta half kept)" if k in res.split else "")
    if k in res.removed:
        return ("moved" if res.added else "removed") + (" (split)" if k in res.split else "")
    return "untouched"


def fence_rows(w: Where, res, pres, *, weight_fg) -> list[dict]:
    """The input entry's proxy fences with fencecut's verdict on each: `status` for the whole-entry
    optimize, `status_pair` for the pair-restricted one."""
    out = []
    for f in weight_fg.fences:
        k = f.instr
        tag = w.lines.tag(k) or ""
        try:
            cost = weights.instr_static(weight_fg, k)
        except ValueError:
            cost = None
        out.append({"instr": k, "where": w.instr(k), "line": w.instrs[k].line, "tag": tag,
                    "slot": tag.startswith("slot:"), "covers": sorted(f.covers), "uni": f.uni,
                    "predicated": f.predicated, "static": cost, "status": fence_status(res, k),
                    "status_pair": fence_status(pres, k), "gap": w.fence_gap(k)})
    return out


def result_dict(res, w: Where) -> dict:
    added = [w.site(s) for s in res.added]
    return {
        "added": [a for a, _ in added], "added_gaps": [g for _, g in added],
        "kept": [w.instr(k) for k in res.kept], "removed": [w.instr(k) for k in res.removed],
        "pinned": {w.instr(k): why for k, why in sorted(res.pinned.items())},
        "split": [w.instr(k) for k in res.split],
        "cost": res.cost, "shipped": res.shipped, "fences": res.fences, "guarded": res.guarded,
        "lower_bound": res.lower_bound, "exact": res.exact, "candidate": res.candidate,
        "residue": len(res.residue), "unfixable": [w.instr(k) for k in res.unfixable],
        "by_role": res.by_role, "ntid": res.ntid, "notes": res.notes,
    }


def classify_opt(pair: dict) -> str:
    """Classification of an optimize row on the tagged pair: hand fences on the test routes
    (shipped) against fencecut's cut."""
    if not pair["removed"] and not pair["added"]:
        return "same placement"
    if pair["cost"] == pair["shipped"]:
        return "equivalent"
    return "cheaper" if pair["cost"] < pair["shipped"] else "more expensive"


# ---------------------------------------------------------------------------------- one file
def run_file(path: pathlib.Path, arch: str, stem: str, variants: list[Variant], cf, args, log):
    """Every (mode, op) of one litmus file; returns (rows, outputs)."""
    mod = parse_file(path)
    sym = module_symbols(mod)
    present = {f.name for f in mod.entries()}
    variants = [v for v in variants if v.entry in present]
    by_entry = {v.entry: v for v in variants}
    rows, outputs = [], []
    original = mod.text

    # input facts per entry (graph, fences, tagged-pair verdict before)
    before = {}
    for v in variants:
        fg = graph.build_graph(mod, mod.function(v.entry), symbols_copy(sym))
        w = Where(mod, fg)
        rep, ns, nt = pair_report(fg, mod, v.family)
        whole = checker.check(fg, address=False, explain=False)
        before[v.entry] = {"pair_verdict": rep.verdict, "pair_sources": ns, "pair_sinks": nt,
                           "whole_verdict": whole.verdict,
                           "pair_open": {m: len(placecheck.open_findings(rep, placecheck.READINGS_OF[m]))
                                         for m in MODES},
                           "whole_open": {m: len(placecheck.open_findings(whole, placecheck.READINGS_OF[m]))
                                          for m in MODES}}

    # input build (A/A against the tma-litmus build), once per file
    in_cubin = None
    argv = None
    aa = None
    in_regs = {}
    if not args.no_ptxas:
        argv = toolchain.ptxas_command(cf)
        with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
            a = toolchain.assemble(original, arch, pathlib.Path(tmp), argv=argv, cap="3G", name=stem)
            in_regs = dict(a.registers)
            if a.ok:
                in_cubin = OUT / "input" / arch / f"{stem}.cubin"
                in_cubin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(a.cubin, in_cubin)
                tl_cubin = TL_BUILD / arch / f"{stem}.cubin"
                if tl_cubin.exists():
                    mine = toolchain.sass_functions(in_cubin)
                    theirs = toolchain.sass_functions(tl_cubin)
                    diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
                    aa = {"functions": len(mine), "identical": len(mine) - len(diff), "differ": diff[:20],
                          "tl_cubin": rel(tl_cubin)}
                else:
                    aa = {"error": f"no {tl_cubin}"}
            else:
                aa = {"error": "input does not assemble: " + a.stderr[-500:]}
        log(f"  input build {stem}.{arch}: {aa}")

    for mode in MODES:
        for op in OPS:
            todo = [v for v in variants if (v.hand if op == "optimize" else not v.hand)]
            if not todo:
                continue
            t0 = time.perf_counter()
            graphs = [graph.build_graph(mod, mod.function(v.entry), symbols_copy(sym)) for v in todo]
            text, results = place.place_module(mod, graphs, mode, op, keep_unqualified=KEEP_UNQUALIFIED)
            diff_ok = placecheck.diff(original, text, results)
            placecheck.rerun(original, text, results, mode, op)
            new_mod = parse(text)
            new_sym = module_symbols(new_mod)
            out_rec = {"stem": stem, "arch": arch, "mode": mode, "operation": op,
                       "entries": [v.entry for v in todo], "changed": text != original}
            # tagged-pair verdicts after
            after_pair = {}
            for v in todo:
                fgn = graph.build_graph(new_mod, new_mod.function(v.entry), symbols_copy(new_sym))
                rep, _, _ = pair_report(fgn, new_mod, v.family)
                after_pair[v.entry] = {"verdict": rep.verdict,
                                       "open": len(placecheck.open_findings(rep, placecheck.READINGS_OF[mode]))}
            # ptxas + SASS position
            asm = {}
            if not args.no_ptxas and text == original and in_cubin is not None:
                # nothing to place: the output is the input build
                asm = {"ok": True, "unchanged": True,
                       "cubin": rel(OUT / "input" / arch / f"{stem}.cubin.gz"),
                       "cubin_sha256": hashlib.sha256(in_cubin.read_bytes()).hexdigest(),
                       "registers": {v.entry: in_regs.get(v.entry) for v in todo}}
            if not args.no_ptxas and text != original:
                odir = OUT / f"{mode}.{op}" / arch
                odir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
                    b = toolchain.assemble(text, arch, pathlib.Path(tmp), argv=argv, cap="3G", name=stem)
                    asm = {"ok": b.ok, "seconds": b.seconds, "stderr": b.stderr[-1500:] if not b.ok else ""}
                    if b.ok:
                        data = b.cubin.read_bytes()
                        asm["cubin"] = rel(odir / f"{stem}.cubin.gz")
                        asm["cubin_sha256"] = gz_write(odir / f"{stem}.cubin.gz", data)
                        asm["registers"] = {v.entry: b.registers.get(v.entry) for v in todo}
                        if in_cubin is not None:
                            from fencecut import sasspos
                            ins = {r.entry: len(r.added) for r in results}
                            rem = {r.entry: len(r.removed) for r in results}
                            # a pure insertion (repair, or optimize that removed nothing) also
                            # gets the position check: each new pair between its PTX anchors
                            anc = (sasspos.anchors(original, text, [r.entry for r in results])
                                   if not any(r.removed or r.split for r in results) else None)
                            sp = sasspos.check(in_cubin, b.cubin, inserted=ins, removed=rem,
                                               anchors=anc)
                            asm["sass"] = {"ok": sp.ok, "problems": sp.problems[:40],
                                           "anchored": anc is not None,
                                           "per_function": {r.entry: {k: sp.per_function.get(r.entry, {}).get(k)
                                                                      for k in ("inserted", "removed")}
                                                            for r in results},
                                           "chains": {r.entry: [c.get("status") for c in
                                                                sp.per_function.get(r.entry, {}).get("chains", [])]
                                                      for r in results}}
                ptx_path = odir / f"{stem}.ptx.gz"
                out_rec["ptx"] = rel(ptx_path)
                out_rec["ptx_sha256"] = gz_write(ptx_path, text.encode())
            out_rec["ptxas"] = asm
            out_rec["diff_ok"] = diff_ok
            outputs.append(out_rec)

            for v, fg, res in zip(todo, graphs, results):
                w = Where(mod, fg)
                fgw = graph.build_graph(mod, mod.function(v.entry), symbols_copy(sym))
                # the pair-restricted placement on a fresh graph
                fgp = restricted(graph.build_graph(mod, mod.function(v.entry), symbols_copy(sym)),
                                 mod, v.family)
                pres, _ = place.place_entry(fgp, mode, op, keep_unqualified=KEEP_UNQUALIFIED)
                fences = fence_rows(w, res, pres, weight_fg=fgw)
                wp = Where(mod, fgp)
                pair = result_dict(pres, wp)
                whole = result_dict(res, w)
                c = res.checks
                row = {
                    "arch": arch, "file": stem, "family": v.family, "row": v.row, "entry": v.entry,
                    "variant": "hand" if v.hand else "baseline", "items": v.items, "model": v.model,
                    "model_src": v.model_src, "meant_for": v.meant_for(), "mode": mode, "operation": op,
                    "not_comparable": v.not_comparable(),
                    "fences_in": fences,
                    "whole": whole, "pair": pair,
                    "checks": {"diff": c["diff"]["ok"], "rerun": c["rerun"],
                               "asyncgen": c.get("asyncgen"),
                               "ptxas": asm.get("ok") if asm else None,
                               "sass": (asm.get("sass") or {}).get("per_function", {}).get(v.entry),
                               "sass_chains": (asm.get("sass") or {}).get("chains", {}).get(v.entry),
                               "registers": [in_regs.get(v.entry), (asm.get("registers") or {}).get(v.entry)]},
                    "before": before[v.entry], "after_pair": after_pair[v.entry],
                    "output": out_rec.get("ptx"), "cubin": asm.get("cubin"),
                }
                row["clean"] = bool(c["diff"]["ok"] and c["rerun"]["ok"]
                                    and (c.get("asyncgen") or {"ok": True})["ok"]
                                    and (not asm or asm.get("ok")))
                row["clean_pair"] = after_pair[v.entry]["open"] == 0
                rows.append(row)
            log(f"  {stem}.{arch} {mode:9s} {op:8s} {len(todo)} entries, "
                f"{sum(len(r.added) for r in results)} added, "
                f"{sum(len(r.removed) for r in results)} removed, rerun "
                f"{sum(r.checks['rerun']['ok'] for r in results)}/{len(results)} ok, diff "
                f"{'ok' if diff_ok else 'FAIL'}"
                + (", unchanged" if asm.get("unchanged") else
                   f", ptxas {'ok' if asm.get('ok') else 'FAIL'}" if asm else "")
                + (f", sass {'ok' if asm.get('sass', {}).get('ok') else 'CHECK'}" if asm.get('sass') else "")
                + f" ({time.perf_counter() - t0:.1f} s)")
    f4 = None
    if stem == F4_DOC[0] and F4_DOC[1] in present and in_cubin is not None:
        f4 = f4_doc(mod, sym, original, arch, stem, argv, in_cubin, args, log)
    if in_cubin is not None:
        data = in_cubin.read_bytes()
        gz_write(in_cubin.with_suffix(".cubin.gz"), data)
        in_cubin.unlink()
    return rows, outputs, aa, f4


def f4_doc(mod, sym, original, arch, stem, argv, in_cubin, args, log) -> dict:
    """The documented F4-split row (not for P6a): optimize of F4_DOC's entry with the split on, its
    ptxas build and the SASS position check (report only)."""
    from fencecut import sasspos
    entry, mode = F4_DOC[1], F4_DOC[2]
    fg = graph.build_graph(mod, mod.function(entry), symbols_copy(sym))
    text, results = place.place_module(mod, [fg], mode, "optimize", keep_unqualified=False)
    diff_ok = placecheck.diff(original, text, results)
    placecheck.rerun(original, text, results, mode, "optimize")
    res = results[0]
    w = Where(mod, fg)
    out = {"arch": arch, "file": stem, "entry": entry, "mode": mode, "operation": "optimize",
           "keep_unqualified": False, "whole": result_dict(res, w), "diff_ok": diff_ok,
           "rerun": res.checks["rerun"], "asyncgen": res.checks.get("asyncgen"), "gate": "report only"}
    odir = OUT / "f4-split" / arch
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        b = toolchain.assemble(text, arch, pathlib.Path(tmp), argv=argv, cap="3G", name=stem)
        out["ptxas"] = b.ok
        if b.ok:
            out["cubin"] = rel(odir / f"{stem}.cubin.gz")
            out["cubin_sha256"] = gz_write(odir / f"{stem}.cubin.gz", b.cubin.read_bytes())
            sp = sasspos.check(in_cubin, b.cubin, inserted={entry: len(res.added)},
                               removed={entry: len(res.removed)})
            out["sass"] = {"ok": sp.ok, "problems": sp.problems[:10]}
    out["ptx"] = rel(odir / f"{stem}.ptx.gz")
    out["ptx_sha256"] = gz_write(odir / f"{stem}.ptx.gz", text.encode())
    log(f"  F4-split doc row {stem}.{arch} {entry} {mode}: split {out['whole']['split']}, "
        f"sass {'ok' if (out.get('sass') or {}).get('ok') else 'differs (report only)'}")
    return out


# ---------------------------------------------------------------------------------- analysis
def classify_rows(rows: list[dict]) -> None:
    """Give every row its classification ('class', 'why') and the hand reference of its mode."""
    # hand cost on the test pair per (arch, family, row): pair.shipped of its optimize rows
    hand_pair = {}
    hand_whole = {}
    for r in rows:
        if r["variant"] == "hand" and r["operation"] == "optimize":
            hand_pair[(r["arch"], r["family"], r["row"])] = r["pair"]["shipped"]
            hand_whole[(r["arch"], r["family"], r["row"])] = r["whole"]["shipped"]
    refs = {}
    for r in rows:
        if r["variant"] != "hand" or r["operation"] != "optimize" or r["not_comparable"]:
            continue
        if reading_of(r["mode"]) not in r["meant_for"]:
            continue
        key = (r["arch"], r["family"], r["mode"])
        cand = (r["pair"]["shipped"], len([f for f in r["fences_in"] if f["slot"]]), r["row"])
        if key not in refs or cand < refs[key]:
            refs[key] = cand
    for r in rows:
        key = (r["arch"], r["family"], r["mode"])
        ref = refs.get(key)
        r["reference"] = ref[2] if ref else None
        r["reference_pair_cost"] = ref[0] if ref else None
        r["reference_whole_cost"] = hand_whole.get((r["arch"], r["family"], ref[2])) if ref else None
        if r["not_comparable"]:
            r["class"], r["why"] = "not comparable", r["not_comparable"]
            continue
        if r["operation"] == "optimize":
            if reading_of(r["mode"]) not in r["meant_for"]:
                r["class"] = "hand not meant for this reading"
                r["why"] = (f"the model makes this row forbidden for {', '.join(r['meant_for']) or 'no reading'}; "
                            f"fencecut adds what {r['mode']} still needs")
                continue
            r["class"] = classify_opt(r["pair"])
            r["why"] = ""
        else:
            if ref is None:
                r["class"], r["why"] = "no hand reference", f"no hand variant is meant for {r['mode']}"
                continue
            fc, hc = r["pair"]["cost"], ref[0]
            if fc < hc:
                r["class"] = "cheaper"
            elif fc > hc:
                r["class"] = "more expensive"
            else:
                ref_row = next(x for x in rows if (x["arch"], x["family"], x["row"], x["mode"], x["operation"])
                               == (r["arch"], r["family"], ref[2], r["mode"], "optimize"))
                hand_gaps = sorted(f["gap"] for f in ref_row["fences_in"] if f["slot"])
                mine = sorted(g for g in r["pair"]["added_gaps"] if g is not None)
                r["class"] = "same placement" if mine == hand_gaps and None not in r["pair"]["added_gaps"] \
                    else "equivalent"
            r["why"] = f"against hand row `{ref[2]}`"


def summary_rows(rows: list[dict], arch: str) -> list[dict]:
    out = []
    fams = sorted({r["family"] for r in rows if r["arch"] == arch})
    for fam in fams:
        for mode in MODES:
            rs = [r for r in rows if (r["arch"], r["family"], r["mode"]) == (arch, fam, mode)]
            if not rs:
                continue
            rep = next((r for r in rs if r["operation"] == "repair"), None)
            ref = rs[0]["reference"]
            opt_ref = next((r for r in rs if r["operation"] == "optimize" and r["row"] == ref), None)
            out.append({
                "family": fam, "mode": mode,
                "clean": all(r["clean"] for r in rs), "outputs": len(rs),
                "clean_pair": all(r["clean_pair"] for r in rs),
                "reference": ref,
                "class_opt": opt_ref["class"] if opt_ref else (rs[0]["class"] if rs[0]["not_comparable"] else "—"),
                "class_rep": rep["class"] if rep else "—",
                "hand_pair": rs[0]["reference_pair_cost"], "opt_pair": opt_ref["pair"]["cost"] if opt_ref else None,
                "rep_pair": rep["pair"]["cost"] if rep else None,
                "hand_whole": rs[0]["reference_whole_cost"],
                "opt_whole": opt_ref["whole"]["cost"] if opt_ref else None,
                "rep_whole": rep["whole"]["cost"] if rep else None,
            })
    return out


# ---------------------------------------------------------------------------------- markdown
def fmt(x):
    return "—" if x is None else str(x)


def markdown(doc: dict) -> str:
    rows, outputs = doc["rows"], doc["outputs"]
    L = ["# Litmus re-placement (the static half of the hardware litmus study)", "",
         f"Generated {doc['generated']} by `scripts/litmus_replace.py` ({doc['time_s']} s). "
         f"Archs: {', '.join(doc['archs'])}. Modes: {', '.join(MODES)}. No GPU was used.", ""]
    L += ["## How to read this", "",
          "- A **test** is a tma-litmus family. Its `baseline` row is the unfenced variant. Its `fenced` "
          "rows with a shared-memory proxy fence are the **hand placements** (`build/registry.json`).",
          "- The reading a hand placement is **meant for** comes from the model columns "
          "(`docs/predictions.json`, then `tests/data/p7_predictions.json`): relaxed if MC-blk (else MC) "
          "is F, strict if MT is F, defensive if MT and MI are both F. `strict-unweighted` (strict "
          "commodities, every static cost 1) is matched against the hand rows meant for strict.",
          "- **optimize** re-places the hand variants. **repair** fixes the baseline. One output module "
          "per (file, arch, mode, operation): optimize leaves the baselines untouched and repair leaves "
          "the hand rows untouched, so each cubin keeps its own controls.",
          "- **clean** = statement diff ok, checker rerun ok (the mode's reading has no open CTA-scope "
          "finding except residue and Strict's unfixable rows, and relaxed has none), async→generic "
          "after ⊆ before (optimize), and ptxas ok.",
          "- **Costs** are static units (10^loop-depth × warps; a ranking proxy, not cycles). The litmus "
          "kernels have no `.reqntid`, so a guard that covers the whole CTA counts 32 warps. No `ntid` "
          "is passed: the runner's block size is not fixed per family (`runner/layouts/*.block` depends on "
          "the config's `writer_warps` and `stress_warps`).",
          "- Unqualified hand fences are kept whole (`keep_unqualified=True`) in every output here; the "
          "F4 split is shown in its own section.",
          "- **pair** = the same operation on the graph restricted to the litmus test pair (the oracle's "
          "tagged sources and sinks). The hand fences only target that pair, so the classification uses "
          "pair costs: fencecut's cut against the hand fences on the test routes. **whole** = what "
          "fencecut ships for the whole entry; the hand variants may leave untagged routes open there.",
          "- Classes: *same placement* (fencecut keeps the hand fences, adds none); *equivalent* (other "
          "site, same cost); *cheaper*; *more expensive*; *not comparable* (cluster or global test, "
          "one-way or `.shared::cluster` hand fences); *hand not meant for this reading* (an optimize "
          "row whose hand fence targets another reading: fencecut adds what is missing).", ""]

    # headline
    h = doc["headline"]
    L += ["## Headline", ""]
    for k, v in h.items():
        L.append(f"- {k}: {v}")
    L.append("")

    for arch in doc["archs"]:
        srows = summary_rows(rows, arch)
        if not srows:
            continue
        L += [f"## Summary, {arch}", "",
              "Per test and mode. *opt* = optimize of the reference hand variant (the cheapest one "
              "meant for this reading); *rep* = repair of the baseline. Costs: pair (whole).", "",
              "| test | mode | clean | pair clean | ref hand | opt class | rep class | hand | fencecut opt | fencecut rep |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in srows:
            L.append(f"| {s['family']} | {s['mode']} | {'yes' if s['clean'] else '**no**'} "
                     f"({s['outputs']}) | {'yes' if s['clean_pair'] else 'no'} | {fmt(s['reference'])} | "
                     f"{s['class_opt']} | {s['class_rep']} | {fmt(s['hand_pair'])} ({fmt(s['hand_whole'])}) | "
                     f"{fmt(s['opt_pair'])} ({fmt(s['opt_whole'])}) | {fmt(s['rep_pair'])} ({fmt(s['rep_whole'])}) |")
        L.append("")

    L += doc.get("notable_md", [])

    # per-row detail: the first arch, plus the families that only the other arch has (tca)
    for arch in doc["archs"][:1]:
        fams = {r["family"] for r in rows if r["arch"] == arch}
        rs = [r for r in rows if r["arch"] == arch] + [r for r in rows if r["arch"] != arch
                                                         and r["family"] not in fams]
        if not rs:
            continue
        L += [f"## Every row ({arch}; families only built for another arch from that arch)", "",
              "| test | row | op | mode | meant for | class | clean | pair cost / hand | whole cost / shipped | fencecut fences (pair) | hand fences |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            hand = "; ".join(f"{f['where']}" + (f": pair {f['status_pair']}, whole {f['status']}"
                                                 if r["operation"] == "optimize" else "")
                             for f in r["fences_in"] if f["slot"]) or "—"
            p = r["pair"]
            sites = "; ".join(p["added"]) or "—"
            if p["kept"]:
                sites = ("kept " + "; ".join(p["kept"]) + ("; " + sites if p["added"] else ""))
            L.append(f"| {r['family']} | {r['row']} | {r['operation']} | {r['mode']} | "
                     f"{', '.join(r['meant_for']) or '—'} | {r['class']} | {'yes' if r['clean'] else '**no**'} | "
                     f"{p['cost']} / {p['shipped'] if r['operation'] == 'optimize' else fmt(r['reference_pair_cost'])} | "
                     f"{r['whole']['cost']} / {r['whole']['shipped']} | {sites} | {hand} |")
        L.append("")

    L += ["## Pinned fences", "",
          "Fences that optimize keeps whatever the cut, with the reason (whole-entry runs, one line per "
          "fence and reason; modes agree).", "",
          "| arch | entry | fence | reason |", "|---|---|---|---|"]
    seen = set()
    for r in rows:
        if r["operation"] != "optimize":
            continue
        for where, why in r["whole"]["pinned"].items():
            key = (r["arch"], r["entry"], where, why)
            if key in seen:
                continue
            seen.add(key)
            L.append(f"| {r['arch']} | {r['entry']} | {where} | {why} |")
    L.append("")

    if doc.get("f4_split"):
        L += ["## The F4 split, documented only (not in the hardware set)", "",
              "The hardware cubins keep unqualified fences whole (`keep_unqualified=True`), so `cowr/pf_all` is "
              "*not comparable* above. This row shows what the F4 split would ship. The SASS position "
              "check is report only here.", "",
              "| arch | entry | mode | split | diff | rerun | ptxas | SASS position (report only) |",
              "|---|---|---|---|---|---|---|---|"]
        for f in doc["f4_split"]:
            sp = f.get("sass") or {}
            L.append(f"| {f['arch']} | {f['entry']} | {f['mode']} | {'; '.join(f['whole']['split'])} | "
                     f"{'ok' if f['diff_ok'] else 'FAIL'} | {'ok' if f['rerun']['ok'] else 'FAIL'} | "
                     f"{'ok' if f.get('ptxas') else 'FAIL'} | {'ok' if sp.get('ok') else '; '.join(sp.get('problems', []))} |")
        L.append("")
    L += doc.get("p6a_md", [])
    L += ["## Input builds (A/A)", "",
          "The corpus PTX assembled with the producer's ptxas flags, against the tma-litmus build "
          "(`cuobjdump -sass`, per function).", "", "| file | arch | functions | identical SASS | differ |",
          "|---|---|---|---|---|"]
    for key, aa in sorted(doc["aa"].items()):
        stem, arch = key.split("|")
        if aa and "functions" in aa:
            L.append(f"| {stem} | {arch} | {aa['functions']} | {aa['identical']} | {', '.join(aa['differ']) or '—'} |")
        else:
            L.append(f"| {stem} | {arch} | | | {aa} |")
    L.append("")
    if doc["skipped"]:
        L += ["## Families left out", "", ", ".join(doc["skipped"]), ""]
    return "\n".join(L) + "\n"


P6A_MD = [
    "## How the hardware litmus study uses these", "",
    "**How the CPSC 521 runner takes kernels.** `runner/run.py` loads `build/<arch>/<stem>.cubin` with "
    "`cuModuleLoadData` and looks each arm's kernel up by name: a config entry lists `cubins` "
    "(`[\"util\", \"<stem>\"]`) and `arms` (`{\"row\": \"pf_w\"}`), and the row's `kernel` "
    "(`tl_<family>__<row>`) comes from `build/registry.json` (`--build-root` moves the whole tree). "
    "It does not read PTX. `runpod/client.py` bundles `build/<arch>/*.cubin`, or with `--frozen` the "
    "archived cubins of `configs/frozen/cubins` (checked against `MANIFEST.json`). Before a submit it "
    "runs a SASS gate: every litmus cubin needs a passing entry, keyed by its SHA-256, in "
    "`build/sass_check.json` (made by `scripts/sass_check.py`). `--force` is allowed only for "
    "util/smoke/selftest configs.", "",
    "**What is here.** One cubin per (file, arch, mode, operation), gzipped: "
    "`results/litmus-replace/<mode>.<operation>/<arch>/<stem>.cubin.gz`, with its PTX next to it. "
    "Entry names are unchanged, so a cubin drops in as `build/<arch>/<stem>.cubin` and the existing "
    "configs run it. An `optimize` cubin holds fencecut's re-placement of every hand row and the "
    "original baseline (the stale control). A `repair` cubin holds the repaired baseline and the "
    "original hand rows (the hand-fenced reference). `manifest.json` maps each cubin to its tests, "
    "rows, mode and operation, with the SHA-256 of the uncompressed file. "
    "`results/litmus-replace/input/<arch>/<stem>.cubin.gz` is the unmodified build; its SASS equals "
    "the tma-litmus build for every function (A/A table below), so the swap changes only the fences.", "",
    "**Steps for the hardware runs** (not done by this script, which uses no GPU):",
    "1. Make a bundle: a copy of the tma-litmus `runner/`, its `build/registry.json`, `build/<arch>/util.cubin`, "
    "and the chosen cubin unzipped to `build/<arch>/<stem>.cubin`.",
    "2. Take the frozen stress config of the family (`configs/frozen/confirm_*` or `gate_*`) and keep its "
    "context and knobs. Replace the arms with `none` and the re-placed rows (optimize cubin), or the "
    "repaired `none` and the hand rows (repair cubin). Give fresh seeds (the frozen seed registry refuses reuse).",
    "3. The SASS gate. `scripts/sass_check.py` checks each fenced row's "
    "fence in its slot (`expect_dep`). A fencecut fence that moved to another slot (see the notable rows) "
    "will fail that rule although it is correct. Two options:",
    "   - (a) the 578A client with a bundle: `fencecut/runpod/client.py run --bundle ... -- python3 -m "
    "runner.run --config cfg.json --build-root build`. It has no SASS gate; the fence positions are "
    "checked with `fencecut.sasspos` instead (done here: the SASS position column);",
    "   - (b) a fencecut exemption in the CPSC 521 `sass_check.py` (rows re-placed by fencecut checked by "
    "position, not by slot), then the CPSC 521 client as usual.",
    "   The `cowr` cubins here keep `pf_all`'s unqualified fence whole; the F4-split cubin under "
    "`f4-split/` is documentation only and is not listed in the manifest's hardware set.",
    "4. Required result: stale outcomes on the baseline arm, 0/N on every fencecut arm, "
    "with Clopper–Pearson intervals. Record the GPU UUID per job.", "",
]


# ---------------------------------------------------------------------------------- main
def headline(rows: list[dict], outputs: list[dict]) -> dict:
    h = {}
    for arch in sorted({r["arch"] for r in rows}):
        rs = [r for r in rows if r["arch"] == arch]
        tm = defaultdict(list)
        for r in rs:
            tm[(r["family"], r["mode"])].append(r)
        clean = sum(all(x["clean"] for x in v) for v in tm.values())
        cls = defaultdict(int)
        for r in rs:
            cls[(r["operation"], r["class"])] += 1
        h[f"{arch}: tests × modes clean"] = f"{clean}/{len(tm)} ({len(rs)} rows, {sum(r['clean'] for r in rs)} clean)"
        # the optimize safety loop (D4.4/D4.6) keeps such a fence: it is in `kept`, and a note
        # "optimize safety: N re-solve(s); kept {...}" names it (also after strict is adopted)
        d46 = [r for r in rs if any("optimize safety" in n for n in r["whole"].get("notes", ()))]
        h[f"{arch}: optimize rows where the safety loop kept a fence (whole entry)"] = (
            f"{len(d46)}: " + ", ".join(sorted({f"{r['family']}/{r['row']} {r['mode']}" for r in d46})) if d46 else "0")
        h[f"{arch}: rows whose test pair is clean after"] = f"{sum(r['clean_pair'] for r in rs)}/{len(rs)}"
        h[f"{arch}: optimize classes"] = ", ".join(f"{c} {n}" for (o, c), n in sorted(cls.items()) if o == "optimize")
        h[f"{arch}: repair classes"] = ", ".join(f"{c} {n}" for (o, c), n in sorted(cls.items()) if o == "repair")
    oks = [o for o in outputs if o.get("ptxas") and not o["ptxas"].get("unchanged")]
    h["outputs"] = (f"{len(outputs)} modules, {sum(o['changed'] for o in outputs)} changed "
                    f"(an unchanged one is the input build), "
                    f"ptxas ok {sum(bool(o['ptxas'].get('ok')) for o in oks)}/{len(oks)}, "
                    f"SASS position ok {sum(bool((o['ptxas'].get('sass') or {}).get('ok')) for o in oks)}/{len(oks)}, "
                    f"statement diff ok {sum(o['diff_ok'] for o in outputs)}/{len(outputs)}")
    return h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", choices=ARCHS, action="append")
    ap.add_argument("--family", help="comma-separated families (default: all tests)")
    ap.add_argument("--no-ptxas", action="store_true", help="skip ptxas and the SASS checks")
    ap.add_argument("--out", type=pathlib.Path, default=REPORT, help="report stem (.json/.md)")
    ap.add_argument("--scratch", default=None, help="temp dir for ptxas")
    ap.add_argument("--report-only", action="store_true",
                    help="rewrite the .md from the .json (after editing results/litmus-replace/notable.md)")
    args = ap.parse_args(argv)
    if args.report_only:
        doc = json.loads(args.out.with_suffix(".json").read_text())
        notable = OUT / "notable.md"
        doc["notable_md"] = notable.read_text().splitlines() + [""] if notable.exists() else []
        doc["p6a_md"] = P6A_MD
        args.out.with_suffix(".md").write_text(markdown(doc))
        print(f"wrote {rel(args.out)}.md")
        return 0
    archs = args.arch or list(ARCHS)
    tables = {"predictions": oracle.load_table(oracle.PREDICTIONS), "p7": oracle.load_table(oracle.P7)}
    tests, skipped = load_tests(tables)
    if args.family:
        want = {x.strip() for x in args.family.split(",")}
        tests = {k: v for k, v in tests.items() if k in want}
    cfs = {(c.name, c.arch): c for c in toolchain.corpus_files(suites=["litmus"])}
    # family -> file stem, from where its entries live
    t0 = time.perf_counter()
    rows, outputs, aa, errors, f4_rows = [], [], {}, [], []
    for arch in archs:
        emap = oracle.entry_map(LITMUS, arch)
        per_file: dict[pathlib.Path, list[Variant]] = defaultdict(list)
        for fam, vs in tests.items():
            for v in vs:
                p = emap.get(v.entry)
                if p is not None:
                    per_file[p].append(v)
        for path in sorted(per_file):
            stem = path.name.split(".")[0]
            print(f"{stem}.{arch}: {len(per_file[path])} entries", flush=True)
            try:
                r, o, a, f4 = run_file(path, arch, stem, per_file[path], cfs.get((stem, arch)), args, print)
                if f4:
                    f4_rows.append(f4)
                rows += r
                outputs += o
                aa[f"{stem}|{arch}"] = a
            except Exception as e:     # noqa: BLE001 - recorded and reported
                traceback.print_exc()
                errors.append(f"{stem}.{arch}: {type(e).__name__}: {e}")
    classify_rows(rows)
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "archs": archs,
           "time_s": round(time.perf_counter() - t0, 1), "skipped": skipped, "errors": errors,
           "aa": aa, "headline": headline(rows, outputs), "outputs": outputs, "rows": rows,
           "f4_split": f4_rows, "keep_unqualified": KEEP_UNQUALIFIED,
           "ntid": "32-warp fallback (no .reqntid; the runner's block size depends on config knobs)"}
    notable = OUT / "notable.md"
    doc["notable_md"] = notable.read_text().splitlines() + [""] if notable.exists() else []
    doc["p6a_md"] = P6A_MD
    manifest = {"generated": doc["generated"], "how": "gunzip a cubin and drop it in as "
                "tma-litmus build/<arch>/<stem>.cubin; entry names are unchanged",
                "cubins": [{"cubin": o["ptxas"].get("cubin"), "sha256": o["ptxas"].get("cubin_sha256"),
                            "ptx": o.get("ptx"), "ptx_sha256": o.get("ptx_sha256"),
                            "file": o["stem"], "arch": o["arch"], "mode": o["mode"],
                            "operation": o["operation"],
                            "rows": [{"entry": r["entry"], "family": r["family"], "row": r["row"],
                                      "variant": r["variant"], "class": r["class"], "clean": r["clean"],
                                      "fences": r["whole"]["added"] + [f"kept {k}" for k in r["whole"]["kept"]]}
                                     for r in rows if (r["file"], r["arch"], r["mode"], r["operation"])
                                     == (o["stem"], o["arch"], o["mode"], o["operation"])],
                            "untouched_entries": "every other entry of the file (baselines in an "
                            "optimize cubin, hand rows in a repair cubin) is the original"}
                           for o in outputs if o.get("ptxas", {}).get("ok")],
                "inputs": [rel(p) for p in sorted((OUT / "input").rglob("*.cubin.gz"))],
                "keep_unqualified": KEEP_UNQUALIFIED,
                "documented_only": [{"cubin": f.get("cubin"), "sha256": f.get("cubin_sha256"),
                                     "ptx": f.get("ptx"), "arch": f["arch"], "entry": f["entry"],
                                     "mode": f["mode"], "operation": "optimize",
                                     "why": "F4 split (keep_unqualified=False): not for the hardware runs; SASS "
                                            "changes at GPU scope, see results/litmus-replace.md"}
                                    for f in f4_rows]}
    if not args.no_ptxas:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(
        {k: v for k, v in doc.items() if not k.endswith("_md")}, indent=1, ensure_ascii=False) + "\n")
    args.out.with_suffix(".md").write_text(markdown(doc))
    for k, v in doc["headline"].items():
        print(f"{k}: {v}")
    if errors:
        print("ERRORS:\n  " + "\n  ".join(errors))
    print(f"wrote {rel(args.out)}.json/.md in {doc['time_s']} s")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
