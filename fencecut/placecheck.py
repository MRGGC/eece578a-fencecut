"""Output checks for the placer (P4, `personal/p4-plan.md` D7), on one placed module.

    diff       verify.statement_diff: only fences, trampolines, retargeted branches, commented-out
               owned fences and F4 splits changed (linear; replaces repair.strip_added's difflib)
    rerun      the checker on the output: 0 CTA-scope findings in the mode's reading(s), apart from
               the residue ('no-site') and Strict's unfixable / self-release hand-offs; 0 such
               Relaxed findings for every mode (every mode is M★-correct); for `repair`, no
               reading's verdict worse than the input's
    forbidden  no more fences in an mma group or a spin loop than the input has
    asyncgen   optimize only: async->generic warnings after ⊆ before (ownership.new_async_generic)
    cluster    optimize only: no new cluster-scope pair (cluster scope is out of model, F8)
    ptxas      toolchain.assemble on input and output: ok, registers, spills (optional)
    sass       sasspos.check on the two cubins (optional; needs ptxas)
Each check writes a dict into EntryResult.checks[name] (module-level checks go to every entry).
"""
from __future__ import annotations

from pathlib import Path

from . import graph
from .check import check
from .classify import module_symbols
from .ptx import parse

READINGS_OF = {
    "relaxed": ("relaxed",), "unweighted": ("relaxed",), "at-use": ("relaxed",),
    "at-use+hoist": ("relaxed",), "strict": ("strict",), "defensive": ("strict", "issuer"),
    "strict-unweighted": ("strict",),
}
WORST = {"clean": 0, "race": 1, "unfenced": 2, "unverified": 3}


def _graphs(mod, names):
    symbols = module_symbols(mod)
    by_name = {f.name: f for f in mod.entries()}
    return [graph.build_graph(mod, by_name[n], (set(symbols[0]), set(symbols[1]))) for n in names]


def _candidate(f, readings) -> bool:
    return (f.scope == "cta" and f.reading in readings and "no-site" not in f.tags
            and f.kind != "unfixable")


def _open_sources(f, residue=(), key=None) -> list:
    """The sources of finding f still open: not a release handing off to itself, and not the
    placer's residue — (source, target) in `residue`, or for an issuer finding only its own leg
    (acquire, sink): a residue pair (source, sink) of another commodity must not excuse an issuer
    leg that can take a fence (re-review 2026-12-04, defect C). Both in `key`'s numbering (key maps
    an instruction index, e.g. to its edit-invariant ordinal)."""
    k = key or (lambda i: i)
    t = k(f.target)
    out = []
    for s in f.sources:
        if f.kind == "handoff" and s == f.target:
            continue
        if f.kind == "issuer" and f.via is not None:
            if (k(f.via), t) in residue:
                continue
        elif (k(s), t) in residue:
            continue
        out.append(s)
    return out


def open_findings(report, readings, residue=(), key=None) -> list:
    """CTA-scope findings of `readings` that a placement must close: not residue ('no-site' or in
    the placer's `residue`), not Strict's 'unfixable', and with a source other than the release
    itself (a merged finding stays open if any other source is open; advisor review 5b)."""
    return [f for f in report.findings if _candidate(f, readings) and _open_sources(f, residue, key)]


def open_pairs(report, readings, residue=(), key=None) -> set:
    """(reading, source, target) of every open pair of open_findings, in `key`'s numbering."""
    k = key or (lambda i: i)
    return {(f.reading, k(s), k(f.target)) for f in report.findings if _candidate(f, readings)
            for s in _open_sources(f, residue, key)}


def _spin_blocks(fg) -> int:
    """Spin-loop blocks: a fence put inside a spin loop makes it an ordinary loop, so the output
    has fewer (the `forbidden` edge test below cannot see that; re-review 2026-12-04, defect D)."""
    return len(fg.cfg.spin_blocks())


def _forbidden_fences(fg) -> int:
    """Fences sitting where no fence may go: an mma group or a spin loop (a `forbidden` edge next to
    the fence's in or out node)."""
    from .graph import n_in, n_out
    g, n = fg.g, 0
    for f in fg.fences:
        i, o = n_in(f.instr), n_out(f.instr)
        if i in g and (any(g[u][i].get("forbidden") for u in g.predecessors(i))
                       or any(g[o][v].get("forbidden") for v in g.successors(o))):
            n += 1
    return n


def reports(module, names, operation: str) -> list:
    """[(graph, checker report)] of the entries `names` of `module` (PTX text or a parsed Module),
    exactly as `rerun` computes them for one side. Pass the input's to `rerun(before=...)` to check
    the input once for several outputs (scripts/check_place.py), or an output's as `after`."""
    mod = parse(module) if isinstance(module, str) else module
    return [(fg, check(fg, address=False, explain=False, async_generic=(operation == "optimize")))
            for fg in _graphs(mod, names)]


def rerun(original: str, new: str, results, mode: str, operation: str, *, before=None,
          after=None) -> None:
    """The checker on input and output (plan D7.3 and D7.5); fills results[i].checks. `before` /
    `after`, when given, are `reports(original|new, [r.entry for r in results], operation)`,
    already computed (same order as `results`); otherwise they are computed here."""
    names = [r.entry for r in results]
    if before is None:
        before = reports(original, names, operation)
    if after is None:
        after = reports(new, names, operation)
    want = READINGS_OF[mode]
    from .ownership import ordinals
    for res, (fo, rb), (fn, ra) in zip(results, before, after):
        ob, oa = ordinals(fo.classified.instrs), ordinals(fn.classified.instrs)
        residue = {(ob[a], ob[b]) for a, b in res.residue}       # input numbering -> ordinals
        left = open_findings(ra, want, residue, oa.__getitem__)
        left_relaxed = open_findings(ra, ("relaxed",), residue, oa.__getitem__)
        worse = sorted(r for r in ra.verdict
                       if WORST[ra.verdict[r]] > WORST[rb.verdict.get(r, "clean")])
        ok = not left and not left_relaxed and (operation != "repair" or not worse)
        res.checks["rerun"] = {
            "ok": ok, "left": len(left), "left_relaxed": len(left_relaxed),
            "verdict_before": rb.verdict, "verdict_after": ra.verdict, "worse": worse,
        }
        nb, na = _forbidden_fences(fo), _forbidden_fences(fn)
        sb, sa = _spin_blocks(fo), _spin_blocks(fn)
        res.checks["forbidden"] = {"ok": na <= nb and sa >= sb, "before": nb, "after": na,
                                   "spin_blocks": [sb, sa]}
        if operation == "optimize":
            # nothing excused: optimize must not open a pair of the mode's readings or Relaxed
            # that the input has closed (residue is open in the input too)
            both = tuple(sorted(set(want) | {"relaxed"}))
            opened = open_pairs(ra, both, (), oa.__getitem__) - open_pairs(rb, both, (), ob.__getitem__)
            res.checks["rerun"]["opened"] = len(opened)
            res.checks["rerun"]["ok"] = res.checks["rerun"]["ok"] and not opened
            # cluster scope is out of model (F8): optimize must not open any cluster pair
            def cluster(rep, o):
                return {(f.reading, o[s], o[f.target]) for f in rep.findings if f.scope != "cta"
                        for s in f.sources}
            new_cluster = cluster(ra, oa) - cluster(rb, ob)
            res.checks["cluster"] = {"ok": not new_cluster, "new": len(new_cluster)}
            from .ownership import new_async_generic
            new = new_async_generic(fo, rb.async_generic, fn, ra.async_generic)
            res.checks["asyncgen"] = {"ok": not new, "new": len(new),
                                      "before": len(rb.async_generic.findings),
                                      "after": len(ra.async_generic.findings)}


def diff(original: str, new: str, results) -> bool:
    """The statement diff (verify.statement_diff), per entry: its own counts, which must equal what
    the placer reports (inserted = added; split = split; commented = removed minus split, since a
    split whose cta half goes is written as `.global` alone, not as a comment)."""
    from .verify import statement_diff
    d = statement_diff(original, new)
    ok = d.ok
    for res in results:
        mine = d.per_function.get(res.entry, {})
        want = {"inserted": len(res.added), "split": len(res.split),
                "commented": len(set(res.removed) - set(res.split))}
        got = {k: mine.get(k, 0) for k in want}
        res.checks["diff"] = {
            "ok": d.ok and got == want, "problems": d.problems[:20], **mine,
            "counts_ok": got == want, "expected": want,
            "module": {"inserted": d.inserted, "commented": d.commented, "split": d.split,
                       "trampolines": d.trampolines, "retargeted": d.retargeted}}
        ok = ok and got == want
    return ok


def assemble(original: str, new: str, results, arch: str, out_dir: Path, argv=None,
             sass: bool = False, cap: str = "3G") -> bool:
    """ptxas on input and output (registers, spills per entry), and optionally the SASS position
    check. Returns True if the output assembles."""
    from . import toolchain
    out_dir.mkdir(parents=True, exist_ok=True)
    a = toolchain.assemble(original, arch, out_dir, argv=argv, cap=cap, name="input")
    b = toolchain.assemble(new, arch, out_dir, argv=argv, cap=cap, name="output")
    for res in results:
        res.checks["ptxas"] = {
            "ok": b.ok, "input_ok": a.ok, "stderr": b.stderr[-2000:] if not b.ok else "",
            "registers": [a.registers.get(res.entry), b.registers.get(res.entry)],
            "spills": [a.spills.get(res.entry), b.spills.get(res.entry)],
            "seconds": round(b.seconds, 2),
        }
    if sass and a.ok and b.ok and a.cubin and b.cubin:
        from . import sasspos
        repair = results[0].operation == "repair"    # optimize: report only, no counts (see
        inserted = {r.entry: len(r.added) for r in results} if repair else None   # check_place)
        removed = {r.entry: len(r.removed) for r in results} if repair else None
        # repair: the position of every inserted fence (anchors); an entry left out of `an` is
        # only counted
        an, an_error = None, None
        if repair:
            try:
                an = sasspos.anchors(original, new, names={r.entry for r in results})
            except Exception as err:                      # noqa: BLE001
                an_error = repr(err)
        sp = sasspos.check(a.cubin, b.cubin, inserted=inserted, removed=removed, anchors=an)
        for res in results:
            mine = [p for p in sp.problems if p.startswith(f"{res.entry}:")]
            pf = dict(sp.per_function.get(res.entry) or {})
            pf.pop("problems", None)
            # keep the row small: the fences not plainly placed, the reorderings
            pf.pop("new_pairs", None)
            if "anchors" in pf:
                pf["anchors"] = [x for x in pf["anchors"] if x["status"] != "placed"][:20]
            pf["reordered"] = pf.get("reordered", [])[:5]
            res.checks["sass"] = {"ok": not mine and res.entry in sp.per_function, "gated": repair,
                                  "module_ok": sp.ok, "anchored": an is not None and res.entry in an,
                                  "anchors_error": an_error, **pf, "problems": mine[:20]}
    return b.ok


def verify(original: str, new: str, results, mode: str, operation: str, *, arch: str | None = None,
           out_dir: Path | None = None, argv=None, sass: bool = False) -> bool:
    """Every check of the module docstring that applies; True if all pass. ptxas runs only when
    `arch` and `out_dir` are given."""
    ok = diff(original, new, results)
    rerun(original, new, results, mode, operation)
    ok = ok and all(r.checks["rerun"]["ok"] and r.checks["forbidden"]["ok"] for r in results)
    if operation == "optimize":
        ok = ok and all(r.checks["asyncgen"]["ok"] and r.checks["cluster"]["ok"] for r in results)
    if arch and out_dir is not None:
        ok = assemble(original, new, results, arch, out_dir, argv, sass) and ok
    return ok
