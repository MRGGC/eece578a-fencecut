#!/usr/bin/env python3
"""The P4 corpus gate (`personal/p4-plan.md` step C2): every entry x operation x mode, placed and
checked.

    free -m && scripts/heavy.sh scripts/capped.sh .venv/bin/python scripts/check_place.py
    ... check_place.py --suites litmus synthetic --ptxas --sass
    ... check_place.py --files 'synthetic/fig2_*' --modes relaxed at-use --operations repair
    ... check_place.py --resume            # skip (file, operation, mode) already in --out
    ... check_place.py --files 'synthetic/fig2_none.sm_90a' --profiles results/p7-profiles
                                           # P7: also profiled relaxed/strict rows, dyn_cost on all

For each corpus file (toolchain.corpus_files, ex88 and ex77 last) the module is parsed once and its
graphs built once; every (operation, mode) runs place.place_module on them, then the output checks
of plan D7 (placecheck): the statement diff, the checker rerun (the input is checked once per
operation; each distinct output once, and in it only the entries whose text changed: an unchanged
entry builds the same graph) and, for optimize, async->generic after <= before. With
--ptxas the input and each distinct output text are assembled once, with the producer's flags (a
clean repair output equals the input and needs no run); --sass adds the SASS position check.

Outputs (streamed: appended and flushed after each (file, operation, mode)):
  results/place.jsonl          one row per entry x operation x mode: {"file", "suite", "arch",
                               "key", **EntryResult.row(), "place_s", "check_s", "ptxas_s"};
                               checks in row["checks"]: diff, rerun, asyncgen, ptxas, sass and
                               'identity' (clean input in the mode's reading, entry byte-identical,
                               file byte-identical). A file the placer refuses gets one row per
                               (operation, mode) with "skipped": reason; a crash one with "error".
                               "fingerprint" is graph.fingerprint before attach_threads (plan D8).
  results/place-files.jsonl    one row per file run: entries, wall time, peak RSS of this process
                               during the file (VmHWM, reset per file) and of its children so far
                               (ptxas), ptxas runs
  results/place-summary.json   counts per suite x operation x mode, the gates, run time and memory
                               (rebuilt from the whole --out file, so --resume runs add up)

Gates (plan "P4 is done when"; exit status 1 if any fails). Each lists every violation.
  exception           place_module or a check raised (a PlaceError is a skip, not a failure)
  repair_identical    repair: an entry clean in the mode's reading(s) (and in relaxed: every mode
                      is M*-correct) gets no fence and stays byte-identical; an entry with no
                      added fence is byte-identical; a file where no entry added one is identical
  diff, rerun         every output (placecheck.diff / placecheck.rerun)
  asyncgen            every optimize output: async->generic warnings after <= before
  ptxas               every output assembles (when --ptxas; gated where the input assembles;
                      'ptxas_input' fails if an input does not)
  sass                per entry, no sasspos.check problem of its function, on litmus, synthetic,
                      tilelang, triton, bughunt (--sass;
                      cutlass is reported in 'sass_report_only', not gated)
  relaxed_le_at_use   repair: cost(relaxed) <= cost(at-use), unless at-use left a target
                      unrepaired (its placement is then not a relaxed candidate; counted as
                      'skipped')
  optimize_le_shipped optimize, relaxed/strict/defensive, input clean (no placecheck.open_findings)
                      in the mode's reading(s) and in relaxed, so the shipped placement is a valid
                      candidate: cost <= shipped. Open inputs are counted as 'skipped' (cost >
                      shipped is legitimate there); every optimize row with cost > shipped that is
                      not gated is listed in 'optimize_gt_shipped_info'
  lb_le_cost          relaxed/strict/defensive: lower_bound <= cost (static units)
  lb_le_fences        unweighted: lower_bound (fence-count units) <= fences (added + kept); its
                      cost is in static units and is not compared with its bound
  lb_relaxed_le_strict  per operation: LB(relaxed) <= cost(strict) when the strict row has no
                      unfixable source
P7 profiled rows (--profiles DIR: a file whose DIR/<suite>/<name>.<arch>/ holds MAP.json and
profile JSONs gets, for relaxed and strict, a second row placed with profiled weights trained on the
union of its shapes, or on --train SHAPE...; every row of such a file, any mode, gets dyn_cost under
every shape). A profiled row has profile_id set, lower_bound/exact None, and is keyed apart from the
static row of the same (file, entry, operation, mode); it goes through every output gate above; the
static-unit cost gates (optimize_le_shipped, relaxed_le_at_use, lb_*) read static rows only, and
have profiled counterparts. U(row, T) = sum over the training shapes s of dyn_cost[s].raw x
(L / tiles_s), L the lcm of their tiles: the profiled objective's units, measured on every output
fence (profkeys.union_weights).
  profiled_lb_le_cost   profiled_lb <= profiled_cost
  profiled_le_static    in-sample: U(profiled row, T) <= U(static row of the same mode and
                        operation, T), exact integers (with one training shape: raw counts)
  profiled_le_shipped   optimize, clean input: profiled_cost <= profiled_shipped
  profiled_relaxed_le_at_use  repair: U(profiled relaxed, T) <= U(at-use, T), unless at-use left a
                        target unrepaired
Reported, not gated: the share of `exact` rows per operation x mode, split into exact by the flow
bound alone and certified by the placer's MILP (a 'milp <status>' note), and how often the MILP
found a strictly better cut ('milp<' candidate) or ran out of time unproven.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import pathlib
import resource
import sys
import tempfile
import time
import traceback
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut import dyncost, graph, placecheck, toolchain  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.place import MODES, OPERATIONS, PROFILED_MODES, PlaceError, place_module  # noqa: E402
from fencecut.ptx import parse  # noqa: E402

RESULTS = ROOT / "results"
SUITES = ("litmus", "synthetic", "tilelang", "triton", "bughunt", "cutlass")
SASS_GATED = ("litmus", "synthetic", "tilelang", "triton", "bughunt")
CUT_STATIC = ("relaxed", "strict", "defensive")      # cut modes whose objective is static units
GATES = ("exception", "repair_identical", "diff", "rerun", "forbidden", "asyncgen", "cluster", "ptxas",
         "ptxas_input", "sass",
         "relaxed_le_at_use", "optimize_le_shipped", "lb_le_cost", "lb_le_fences",
         "lb_relaxed_le_strict",
         "profiled_lb_le_cost", "profiled_le_static", "profiled_le_shipped",
         "profiled_relaxed_le_at_use")
INFO = ("sass_report_only", "optimize_gt_shipped_info")


# ---------------------------------------------------------------------------------- memory

def reset_peak() -> None:
    """Reset this process's VmHWM (Linux: writing 5 to clear_refs), so the next peak_mb() is the
    peak of one file. Harmless where unsupported."""
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass


def peak_mb() -> float:
    """VmHWM of this process (since the last reset_peak), else ru_maxrss (since start)."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def maxrss_mb(who) -> float:
    return round(resource.getrusage(who).ru_maxrss / 1024, 1)      # Linux: KiB


# ---------------------------------------------------------------------------------- helpers

def rel(p: pathlib.Path) -> str:
    try:
        return str(pathlib.Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def entry_text(module, func) -> str:
    """The entry's statements as they appear in its module's text (what place.body_key hashes)."""
    stmts = func.stmts
    return module.text[stmts[0].start:stmts[-1].end] if stmts else ""


def output_reports(out: str, names, operation: str, before: list) -> tuple[list, list[bool]]:
    """placecheck.reports of the output, computed only for the entries whose text changed; an
    unchanged entry builds the same graph (fences add no module symbol), so the input's (graph,
    report) is reused. Returns (reports, identical per entry)."""
    mod = parse(out)
    funcs = {f.name: f for f in mod.entries()}
    same = [n in funcs and entry_text(fo.module, fo.func) == entry_text(mod, funcs[n])
            for n, (fo, _) in zip(names, before)]
    changed = [n for n, ok in zip(names, same) if not ok]
    fresh = dict(zip(changed, placecheck.reports(mod, changed, operation))) if changed else {}
    return [fresh.get(n, b) for n, b in zip(names, before)], same


def matches(cf, globs) -> bool:
    if not globs:
        return True
    names = (cf.key, cf.path.name, rel(cf.path), f"{cf.suite}/{cf.path.name}")
    return any(fnmatch.fnmatch(n, g) for g in globs for n in names)


def load_rows(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:            # a torn last line after a crash
                continue
    return rows


def milp_ran(row) -> bool:
    """The placer ran its exact MILP on this row (place._certify notes 'milp <status>: ...')."""
    return any(n.startswith("milp ") for n in row.get("notes") or ())


def files_path(out: pathlib.Path) -> pathlib.Path:
    return out.with_name(out.stem + "-files.jsonl")


# ---------------------------------------------------------------------------------- P7 profiles

def profile_dir(root, cf) -> pathlib.Path | None:
    """<root>/<suite>/<name>.<arch>/ if it holds a MAP.json and at least one profile."""
    if root is None:
        return None
    d = pathlib.Path(root) / cf.suite / cf.path.name.removesuffix(".ptx")
    if (d / "MAP.json").exists() and profile_paths(d):
        return d
    return None


def profile_paths(d: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in d.glob("*.json") if p.name != "MAP.json")


def file_profiles(root, cf, text: str, train=None) -> tuple[list, list]:
    """(training profiles, every profile) of a corpus file, checked against its text. `train`:
    shape names to train on (default every shape)."""
    d = profile_dir(root, cf)
    if d is None:
        return [], []
    every = dyncost.load_profiles(profile_paths(d), d / "MAP.json")
    problems = dyncost.check_map(every[0].cmap, text)
    if problems:
        raise ValueError(f"{d}: {'; '.join(problems)}")
    chosen = [p for p in every if not train or p.shape in train]
    return chosen, every


def union_dyn(row: dict, shapes) -> int | None:
    """U(row, T): sum over shapes s of dyn_cost[s].raw x lcm/tiles_s (None if a shape is missing)."""
    import math
    dc = row.get("dyn_cost") or {}
    if not shapes or any(s not in dc for s in shapes):
        return None
    lcm = 1
    for s in shapes:
        lcm = lcm * dc[s]["tiles"] // math.gcd(lcm, dc[s]["tiles"])
    return sum(dc[s]["raw"] * (lcm // dc[s]["tiles"]) for s in shapes)


# ---------------------------------------------------------------------------------- one file

class Runner:
    def __init__(self, args):
        self.args = args
        self.profiles_root = getattr(args, "profiles", None)
        self.train = getattr(args, "train", None)
        self.options = {"ntid": args.ntid, "no_predicated": args.no_predicated}
        if args.no_milp:                      # passed only when set, the default is place's own
            self.options["milp"] = False
        if args.milp_time is not None:
            self.options["milp_time"] = args.milp_time

    def run_file(self, cf, todo, emit) -> dict:
        """Place and check every (operation, mode) in `todo` for one file; emit(row) per row.
        Returns the file's stats row."""
        args = self.args
        reset_peak()
        t_file = time.perf_counter()
        stats = {"file": rel(cf.path), "key": cf.key, "suite": cf.suite, "arch": cf.arch,
                 "entries": 0, "runs": len(todo), "ptxas_runs": 0, "ptxas_s": 0.0}
        base = {"file": rel(cf.path), "suite": cf.suite, "arch": cf.arch, "key": cf.key}
        try:
            text = cf.path.read_text()
            mod = parse(text)
            symbols = module_symbols(mod)
            graphs = [graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1])))
                      for f in mod.entries()]
        except Exception as err:                          # noqa: BLE001
            tb = traceback.format_exc(limit=8)
            for op, mode in todo:
                emit({**base, "operation": op, "mode": mode, "entry": None,
                      "error": f"build: {err!r}", "traceback": tb})
            stats.update(seconds=round(time.perf_counter() - t_file, 2), error=f"build: {err!r}",
                         peak_rss_mb=peak_mb(), peak_rss_children_mb=maxrss_mb(resource.RUSAGE_CHILDREN))
            return stats
        fingerprints = {fg.func.name: graph.fingerprint(fg) for fg in graphs}
        names = [fg.func.name for fg in graphs]
        train, every, weights = [], [], None
        if self.profiles_root is not None:
            try:
                train, every = file_profiles(self.profiles_root, cf, text, self.train)
            except Exception as err:                      # noqa: BLE001
                stats["profile_error"] = repr(err)
                for item in todo:
                    if len(item) > 2 and item[2]:
                        emit({**base, "operation": item[0], "mode": item[1], "entry": None,
                              "error": f"profile: {err!r}", "traceback": traceback.format_exc(limit=8)})
                todo = [item for item in todo if not (len(item) > 2 and item[2])]
            if train:
                weights = dyncost.training(train, names)
                stats["profiles"] = [p.shape for p in every]
                stats["train_shapes"] = [p.shape for p in train]
        stats["entries"] = len(graphs)
        before: dict[str, list] = {}           # operation -> placecheck.reports of the input
        after: dict[tuple, list] = {}          # (output sha, operation) -> its reports: latest only
        asm: dict[str, object] = {}            # output sha (or 'input') -> toolchain.AsmResult
        sass: dict[tuple, object] = {}
        argv, argv_error = None, None
        tmp = tempfile.TemporaryDirectory(prefix="check_place-", dir=args.work)
        work = pathlib.Path(tmp.name)
        try:
            for item in todo:
                op, mode = item[0], item[1]
                profiled = len(item) > 2 and bool(item[2])
                if profiled and (weights is None or mode not in PROFILED_MODES):
                    continue
                opts = dict(self.options)
                if op == "optimize":
                    opts["keep_unqualified"] = not args.split_unqualified
                if profiled:
                    opts.update(milp=False, profile=weights, train_shapes=[p.shape for p in train])
                tag = {"profiled": True} if profiled else {}
                t0 = time.perf_counter()
                try:
                    out, results = place_module(mod, graphs, mode, op, **opts)
                except PlaceError as err:
                    emit({**base, "operation": op, "mode": mode, "entry": None, "skipped": str(err), **tag})
                    stats["skipped"] = str(err)
                    continue
                except Exception as err:                  # noqa: BLE001
                    emit({**base, "operation": op, "mode": mode, "entry": None, **tag,
                          "error": f"place: {err!r}", "traceback": traceback.format_exc(limit=12)})
                    continue
                place_s = time.perf_counter() - t0
                if every:
                    try:
                        dyncost.score(graphs, results, every)
                    except Exception as err:              # noqa: BLE001
                        for res in results:
                            res.checks["error"] = {"where": "dyn_cost", "error": repr(err),
                                                   "traceback": traceback.format_exc(limit=8)}
                t1 = time.perf_counter()
                try:
                    self.check(text, out, results, mode, op, names, before, after, mod)
                except Exception as err:                  # noqa: BLE001
                    tb = traceback.format_exc(limit=12)
                    for res in results:
                        res.checks["error"] = {"where": "check", "error": repr(err), "traceback": tb}
                check_s = time.perf_counter() - t1
                ptxas_s = 0.0
                if args.ptxas:
                    t2 = time.perf_counter()
                    if argv is None and argv_error is None:
                        try:
                            argv = toolchain.ptxas_command(cf)
                        except Exception as err:          # noqa: BLE001
                            argv_error = repr(err)
                    if argv_error is not None:
                        for res in results:
                            res.checks["ptxas"] = {"ok": False, "input_ok": False, "error": argv_error}
                    else:
                        n0 = len(asm)
                        self.assemble(cf, text, out, results, argv, work, asm, sass)
                        stats["ptxas_runs"] += len(asm) - n0
                    ptxas_s = time.perf_counter() - t2
                    stats["ptxas_s"] = round(stats["ptxas_s"] + ptxas_s, 2)
                for res in results:
                    res.fingerprint = fingerprints.get(res.entry, res.fingerprint)
                    emit({**base, **res.row(), "place_s": round(place_s, 4),
                          "check_s": round(check_s, 4), "ptxas_s": round(ptxas_s, 3)})
        finally:
            tmp.cleanup()
        stats.update(seconds=round(time.perf_counter() - t_file, 2), peak_rss_mb=peak_mb(),
                     peak_rss_children_mb=maxrss_mb(resource.RUSAGE_CHILDREN))
        return stats

    def check(self, text, out, results, mode, op, names, before, after, mod=None) -> None:
        """placecheck.diff and placecheck.rerun (input reports shared per operation, from the
        module already parsed; output reports for the latest distinct text only: each holds its
        whole parsed output, which on ex77 is one 26 MB parse per mode), and the byte-identity
        facts of gate repair_identical."""
        if [r.entry for r in results] != names:
            raise RuntimeError("place_module results are not in the order of the graphs")
        placecheck.diff(text, out, results)
        if op not in before:
            before[op] = placecheck.reports(mod if mod is not None else text, names, op)
        if out == text:
            rep_after, same = before[op], [True] * len(names)
        else:
            key = (sha(out), op)
            if key not in after:
                after.clear()                  # memory: keep one output's reports (see above)
                after[key] = output_reports(out, names, op, before[op])
            rep_after, same = after[key]
        placecheck.rerun(text, out, results, mode, op, before=before[op], after=rep_after)
        want = tuple(sorted(set(placecheck.READINGS_OF[mode]) | {"relaxed"}))
        file_same = out == text
        for res, (_fo, rb), identical in zip(results, before[op], same):
            open_in = placecheck.open_findings(rb, want)
            res.checks["identity"] = {
                "clean_input": not open_in, "open_input": len(open_in), "readings": list(want),
                "identical": identical, "file_identical": file_same,
            }

    def assemble(self, cf, text, out, results, argv, work, asm, sass) -> None:
        """ptxas on the input (once per file) and on this output (once per distinct text), and the
        SASS position check; fills checks['ptxas'] (as placecheck.assemble) and checks['sass']."""
        if "input" not in asm:
            asm["input"] = toolchain.assemble(text, cf.arch, work, argv=argv, cap=self.args.ptxas_cap,
                                              name="input")
        a = asm["input"]
        h = "input" if out == text else sha(out)
        if h not in asm:
            asm[h] = toolchain.assemble(out, cf.arch, work, argv=argv, cap=self.args.ptxas_cap,
                                        name=f"out-{h[:16]}")
        b = asm[h]
        for res in results:
            res.checks["ptxas"] = {
                "ok": b.ok, "input_ok": a.ok, "stderr": b.stderr[-2000:] if not b.ok else "",
                "registers": [a.registers.get(res.entry), b.registers.get(res.entry)],
                "spills": [a.spills.get(res.entry), b.spills.get(res.entry)],
                "seconds": round(b.seconds, 2), "reused": h == "input" or None,
            }
        if not (self.args.sass and a.ok and b.ok and a.cubin and b.cubin):
            return
        from fencecut import sasspos
        # repair: gated, every inserted fence in its gap (anchors), exact removed count (0);
        # optimize moves fences, so ptxas may reorder the other
        # memory ops and a removed + an added fence may share a SASS gap: report only, no counts
        repair = results[0].operation == "repair"
        inserted = {r.entry: len(r.added) for r in results} if repair else None
        removed = {r.entry: len(r.removed) for r in results} if repair else None
        key = (h, repair, tuple(sorted((inserted or {}).items())), tuple(sorted((removed or {}).items())))
        an_key = ("anchors", h)
        if repair and an_key not in sass:
            # repair: the position of every inserted fence (sasspos.anchors); an entry left out
            # is only counted
            try:
                sass[an_key] = sasspos.anchors(text, out)
            except Exception as err:                      # noqa: BLE001
                sass[an_key] = err
        an = sass.get(an_key) if repair else None
        an_error = repr(an) if isinstance(an, Exception) else None
        an = None if isinstance(an, Exception) else an
        if key not in sass:
            try:
                sass[key] = sasspos.check(a.cubin, b.cubin, inserted=inserted, removed=removed, anchors=an)
            except Exception as err:                      # noqa: BLE001
                sass[key] = err
        sp = sass[key]
        gated = cf.suite in SASS_GATED and repair
        for res in results:
            if isinstance(sp, Exception):
                res.checks["sass"] = {"ok": False, "gated": gated, "error": repr(sp)}
                continue
            pf = dict(sp.per_function.get(res.entry) or {})
            pf.pop("problems", None)
            # keep the row small: the fences not plainly placed, the reorderings
            pf.pop("new_pairs", None)
            if "anchors" in pf:
                pf["anchors"] = [x for x in pf["anchors"] if x["status"] != "placed"][:20]
            pf["reordered"] = pf.get("reordered", [])[:5]
            mine = [p for p in sp.problems if p.startswith(f"{res.entry}:")]
            # per entry: sasspos.check's own `ok` is for the whole module (placecheck.assemble
            # copies it to every entry); module_ok keeps it
            res.checks["sass"] = {"ok": not mine and res.entry in sp.per_function, "module_ok": sp.ok,
                                  "gated": gated, "anchored": an is not None and res.entry in an,
                                  "anchors_error": an_error, **pf, "problems": mine[:20]}


# ---------------------------------------------------------------------------------- summary

def _gate():
    return {"ok": True, "checked": 0, "violations": 0, "skipped": 0, "examples": []}


def _hit(gates, name, ok, detail, limit):
    g = gates[name]
    g["checked"] += 1
    if not ok:
        g["violations"] += 1
        if name not in INFO:
            g["ok"] = False
        if len(g["examples"]) < limit:
            g["examples"].append(detail)


def _where(r) -> dict:
    out = {"file": r.get("file"), "entry": r.get("entry"), "operation": r.get("operation"),
           "mode": r.get("mode")}
    if r.get("profile_id") is not None or r.get("profiled"):
        out["profile_id"] = r.get("profile_id")
    return out


def _profiled_row(r) -> bool:
    return r.get("profile_id") is not None or bool(r.get("profiled"))


def summarize(rows: list[dict], file_rows: list[dict], limit: int = 200) -> dict:
    """Counts per suite x operation x mode, the gates and the run's time and memory, from rows."""
    # the last row wins for a repeated (file, entry, operation, mode) (a --resume after a crash)
    last = {}
    for r in rows:
        last[(r.get("file"), r.get("entry"), r.get("operation"), r.get("mode"),
              r.get("profile_id"), bool(r.get("profiled")))] = r
    rows = list(last.values())
    gates = {name: _gate() for name in GATES + INFO}
    counts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    exact = defaultdict(lambda: defaultdict(int))
    skipped = []
    by_entry = defaultdict(dict)          # (file, entry, operation) -> mode -> row (static rows)
    profiled_rows = []                    # P7 rows with a profile

    for r in rows:
        where = _where(r)
        if r.get("error"):
            _hit(gates, "exception", False, {**where, "error": r["error"]}, limit)
            continue
        prof = _profiled_row(r)
        label = f"{r['mode']}@profile" if prof else r["mode"]
        if r.get("skipped") is not None:
            skipped.append({**where, "reason": r["skipped"]})
            counts[r["suite"]][r["operation"]][label]["skipped_files"] += 1
            continue
        _hit(gates, "exception", "error" not in r.get("checks", {}),
             {**where, "error": r.get("checks", {}).get("error", {}).get("error")}, limit)
        op, mode, c = r["operation"], r["mode"], r.get("checks", {})
        n = counts[r["suite"]][op][label]
        n["entries"] += 1
        for k in ("cost", "shipped", "fences", "guarded", "cluster_skipped"):
            n[k] += r.get(k) or 0
        for k in ("added", "kept", "removed", "pinned", "split", "residue", "unfixable"):
            n[k] += len(r.get(k) or ())
        n["entries_with_fence"] += bool(r.get("added"))
        for role, v in (r.get("by_role") or {}).items():
            n[f"role_{role}"] += v
        n["time_s"] = round(n["time_s"] + (r.get("time_s") or 0), 4)
        is_exact = r.get("profiled_exact") if prof else r.get("exact")
        if is_exact is not None:
            ran = milp_ran(r)
            n["with_bound"] += 1
            n["exact"] += bool(is_exact)
            n["exact_flow"] += bool(is_exact) and not ran
            n["exact_milp"] += bool(is_exact) and ran
            n["milp_run"] += ran
            n["milp_better"] += (r.get("candidate") or "").startswith("milp<")
            e = exact[(op, label)]
            e["exact"] += bool(is_exact)
            e["of"] += 1
            e["by_flow"] += bool(is_exact) and not ran
            e["by_milp"] += bool(is_exact) and ran
            e["milp_better"] += (r.get("candidate") or "").startswith("milp<")
            e["milp_unproven"] += ran and not is_exact
        if prof:
            profiled_rows.append(r)
        else:
            by_entry[(r["file"], r["entry"], op)][mode] = r

        # (a) repair: clean entries untouched, byte-identical
        ident = c.get("identity")
        if op == "repair" and ident is not None:
            bad = []
            if ident["clean_input"] and r.get("added"):
                bad.append(f"clean input but {len(r['added'])} fence(s) added")
            if not r.get("added") and not ident["identical"]:
                bad.append("no fence added but the entry text changed")
            if r.get("removed") or r.get("split"):
                bad.append("repair removed or split a fence")
            _hit(gates, "repair_identical", not bad,
                 {**where, "problems": bad, "open_input": ident["open_input"]}, limit)
        # (b) output checks
        if "diff" in c:
            _hit(gates, "diff", c["diff"]["ok"], {**where, "problems": c["diff"].get("problems", [])[:5],
                                                  "counts_ok": c["diff"].get("counts_ok"),
                                                  "expected": c["diff"].get("expected")}, limit)
        if "rerun" in c:
            rr = c["rerun"]
            _hit(gates, "rerun", rr["ok"], {**where, "left": rr["left"], "left_relaxed": rr["left_relaxed"], "opened": rr.get("opened"),
                                            "worse": rr["worse"], "verdict_before": rr["verdict_before"],
                                            "verdict_after": rr["verdict_after"]}, limit)
        if "forbidden" in c:
            fb = c["forbidden"]
            _hit(gates, "forbidden", fb["ok"], {**where, "before": fb["before"], "after": fb["after"]}, limit)
        if op == "optimize" and "cluster" in c:
            _hit(gates, "cluster", c["cluster"]["ok"], {**where, "new": c["cluster"]["new"]}, limit)
        if op == "optimize" and "asyncgen" in c:
            ag = c["asyncgen"]
            _hit(gates, "asyncgen", ag["ok"], {**where, "new": ag["new"], "before": ag["before"],
                                               "after": ag["after"]}, limit)
        if "ptxas" in c:
            p = c["ptxas"]
            _hit(gates, "ptxas_input", p.get("input_ok", False),
                 {**where, "error": p.get("error") or "input does not assemble"}, limit)
            if p.get("input_ok"):
                _hit(gates, "ptxas", p["ok"], {**where, "stderr": (p.get("stderr") or "")[-500:]}, limit)
        if "sass" in c:
            s = c["sass"]
            name = "sass" if s.get("gated", r["suite"] in SASS_GATED) else "sass_report_only"
            _hit(gates, name, s["ok"], {**where, "problems": s.get("problems", [])[:5],
                                        "error": s.get("error")}, limit)
        # (c) bounds
        lb = r.get("lower_bound")
        if lb is not None and mode in CUT_STATIC:
            _hit(gates, "lb_le_cost", lb <= r["cost"], {**where, "lower_bound": lb, "cost": r["cost"]}, limit)
        if lb is not None and mode in ("unweighted", "strict-unweighted"):
            _hit(gates, "lb_le_fences", lb <= r["fences"],
                 {**where, "lower_bound": lb, "fences": r["fences"], "cost": r["cost"]}, limit)
        if prof:
            plb, pc = r.get("profiled_lb"), r.get("profiled_cost")
            if plb is not None and pc is not None:
                _hit(gates, "profiled_lb_le_cost", plb <= pc,
                     {**where, "profiled_lb": plb, "profiled_cost": pc}, limit)
            if op == "optimize" and r.get("profiled_shipped") is not None and pc is not None:
                if ident is not None and ident["clean_input"]:
                    _hit(gates, "profiled_le_shipped", pc <= r["profiled_shipped"],
                         {**where, "profiled_cost": pc, "profiled_shipped": r["profiled_shipped"]}, limit)
                else:
                    gates["profiled_le_shipped"]["skipped"] += 1
            continue
        if op == "optimize":
            gated = mode in CUT_STATIC and ident is not None and ident["clean_input"]
            if mode in CUT_STATIC and not gated:
                gates["optimize_le_shipped"]["skipped"] += 1     # open input: cost > shipped is legitimate
            detail = {**where, "cost": r["cost"], "shipped": r["shipped"],
                      "clean_input": None if ident is None else ident["clean_input"]}
            _hit(gates, "optimize_le_shipped" if gated else "optimize_gt_shipped_info",
                 r["cost"] <= r["shipped"], detail, limit)

    for (file, entry, op), m in sorted(by_entry.items()):
        where = {"file": file, "entry": entry, "operation": op}
        if op == "repair" and "relaxed" in m and "at-use" in m:
            au = m["at-use"]
            if not any(n.startswith("unrepaired sink") for n in au.get("notes", ())):
                _hit(gates, "relaxed_le_at_use", m["relaxed"]["cost"] <= au["cost"],
                     {**where, "relaxed": m["relaxed"]["cost"], "at_use": au["cost"]}, limit)
            else:
                gates["relaxed_le_at_use"]["skipped"] += 1           # at-use left a target unrepaired
        if "relaxed" in m and "strict" in m and m["relaxed"].get("lower_bound") is not None \
                and not m["strict"].get("unfixable"):
            _hit(gates, "lb_relaxed_le_strict", m["relaxed"]["lower_bound"] <= m["strict"]["cost"],
                 {**where, "lb_relaxed": m["relaxed"]["lower_bound"], "strict": m["strict"]["cost"]}, limit)

    # P7: profiled rows against the static rows of the same (file, entry, operation)
    for r in profiled_rows:
        where = _where(r)
        m = by_entry.get((r["file"], r["entry"], r["operation"]), {})
        train = [s for s in (r.get("train_shapes") or ())]
        mine = union_dyn(r, train)
        twin = m.get(r["mode"])
        if twin is not None and mine is not None and union_dyn(twin, train) is not None:
            other = union_dyn(twin, train)
            _hit(gates, "profiled_le_static", mine <= other,
                 {**where, "train_shapes": train, "profiled": mine, "static": other}, limit)
        else:
            gates["profiled_le_static"]["skipped"] += 1
        au = m.get("at-use")
        if r["operation"] == "repair" and r["mode"] == "relaxed" and au is not None:
            if any(n.startswith("unrepaired sink") for n in au.get("notes", ())) \
                    or union_dyn(au, train) is None or mine is None:
                gates["profiled_relaxed_le_at_use"]["skipped"] += 1
            else:
                _hit(gates, "profiled_relaxed_le_at_use", mine <= union_dyn(au, train),
                     {**where, "train_shapes": train, "profiled": mine,
                      "at_use": union_dyn(au, train)}, limit)

    # run time and memory, per file key: time adds up over resumed runs, memory is the maximum
    per_file: dict[str, dict] = {}
    for f in file_rows:
        p = per_file.setdefault(f["key"], {"suite": f.get("suite"), "entries": f.get("entries", 0),
                                           "seconds": 0.0, "peak_rss_mb": 0.0, "ptxas_runs": 0})
        p["seconds"] = round(p["seconds"] + f.get("seconds", 0), 2)
        p["peak_rss_mb"] = max(p["peak_rss_mb"], f.get("peak_rss_mb") or 0)
        p["ptxas_runs"] += f.get("ptxas_runs", 0)
        p["entries"] = max(p["entries"], f.get("entries", 0))
    run = {
        "files": len(per_file),
        "seconds": round(sum(p["seconds"] for p in per_file.values()), 1),
        "peak_rss_mb": max((p["peak_rss_mb"] for p in per_file.values()), default=0.0),
        "peak_rss_children_mb": max((f.get("peak_rss_children_mb") or 0 for f in file_rows), default=0.0),
        "ptxas_runs": sum(p["ptxas_runs"] for p in per_file.values()),
        "slowest": sorted(({"key": k, **v} for k, v in per_file.items()),
                          key=lambda x: -x["seconds"])[:10],
    }
    return {
        "rows": len(rows),
        "counts": {s: {o: {m: dict(v) for m, v in om.items()} for o, om in so.items()}
                   for s, so in sorted(counts.items())},
        "exact_share": {f"{op}/{mode}": {"exact": e["exact"], "of": e["of"],
                                         "share": round(e["exact"] / e["of"], 4) if e["of"] else None,
                                         "by_flow": e["by_flow"], "by_milp": e["by_milp"],
                                         "milp_better": e["milp_better"],
                                         "milp_unproven": e["milp_unproven"]}
                        for (op, mode), e in sorted(exact.items())},
        "gates": gates,
        "ok": all(gates[g]["ok"] for g in GATES),
        "skipped": skipped,
        "run": run,
        "files": per_file,
    }


def print_summary(summary: dict) -> None:
    print(f"rows {summary['rows']}, files {summary['run']['files']}, "
          f"{summary['run']['seconds']} s, peak RSS {summary['run']['peak_rss_mb']} MB "
          f"(children {summary['run']['peak_rss_children_mb']} MB), ptxas runs {summary['run']['ptxas_runs']}")
    for name in GATES + INFO:
        g = summary["gates"][name]
        if not g["checked"] and name != "exception":
            continue
        tag = ("ok" if g["ok"] else "FAIL") if name in GATES else "info"
        skip = f", skipped {g['skipped']}" if g.get("skipped") else ""
        print(f"  {name:22s} {tag:4s}  checked {g['checked']}, violations {g['violations']}{skip}")
        for ex in g["examples"][:5]:
            print(f"      {json.dumps(ex)[:300]}")
    for key, v in summary["exact_share"].items():
        print(f"  exact {key:24s} {v['exact']}/{v['of']} (flow bound {v['by_flow']}, MILP {v['by_milp']}; "
              f"MILP found a better cut {v['milp_better']}, MILP unproven {v['milp_unproven']})")
    if summary["skipped"]:
        print(f"  skipped (PlaceError): {len(summary['skipped'])} file x operation x mode, e.g. "
              f"{summary['skipped'][0]['file']}: {summary['skipped'][0]['reason']}")
    print(f"gates: {'ok' if summary['ok'] else 'FAIL'}")


# ---------------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suites", nargs="+", default=None, help=f"default: all ({', '.join(SUITES)})")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--operations", nargs="+", default=list(OPERATIONS), choices=OPERATIONS)
    parser.add_argument("--files", nargs="+", default=None, metavar="GLOB",
                        help="only files whose key (suite/name.arch), name or path matches")
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("corpus/out"))
    parser.add_argument("--ptxas", action="store_true", help="assemble input and outputs (one at a time)")
    parser.add_argument("--sass", action="store_true", help="SASS position check (implies --ptxas)")
    parser.add_argument("--ptxas-cap", default="3G", help="memory cap of each ptxas run")
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS / "place.jsonl")
    parser.add_argument("--summary", type=pathlib.Path, default=None,
                        help="default: <out dir>/<out stem>-summary.json")
    parser.add_argument("--work", default=None, help="directory for ptxas files (default: $TMPDIR)")
    parser.add_argument("--resume", action="store_true", help="skip (file, operation, mode) in --out")
    parser.add_argument("--limit", type=int, default=None, help="at most N files")
    parser.add_argument("--ntid", type=int, default=None)
    parser.add_argument("--no-predicated", action="store_true")
    parser.add_argument("--split-unqualified", action="store_true",
                        help="optimize: F4 split of unqualified fences (off by default)")
    parser.add_argument("--no-milp", action="store_true", help="place_module(milp=False): flow bound only")
    parser.add_argument("--milp-time", type=float, default=None, help="place_module(milp_time=...) seconds")
    parser.add_argument("--examples", type=int, default=200, help="violations listed per gate")
    parser.add_argument("--profiles", type=pathlib.Path, default=None, metavar="DIR",
                        help="P7: profile root (results/p7-profiles): profiled relaxed/strict rows and "
                             "dyn_cost for files with DIR/<suite>/<name>.<arch>/MAP.json")
    parser.add_argument("--train", nargs="+", default=None, metavar="SHAPE",
                        help="P7: train the profiled rows on these shapes only (default: every shape)")
    args = parser.parse_args(argv)
    if args.sass:
        args.ptxas = True
    args.out = args.out.resolve()
    summary_path = args.summary or args.out.with_name(args.out.stem + "-summary.json")
    fpath = files_path(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        args.out.write_text("")
        fpath.write_text("")

    done = set()
    if args.resume:
        done = {(r.get("file"), r.get("operation"), r.get("mode"), _profiled_row(r))
                for r in load_rows(args.out)}
    files = [cf for cf in toolchain.corpus_files(args.root, args.suites, heavy_last=True)
             if matches(cf, args.files)]
    if args.limit is not None:
        files = files[:args.limit]
    pairs = [(op, mode) for op in args.operations for mode in args.modes]
    ppairs = [(op, mode, True) for op in args.operations for mode in args.modes
              if mode in PROFILED_MODES]
    runner = Runner(args)
    t_run = time.perf_counter()
    with open(args.out, "a") as out, open(fpath, "a") as fout:
        def emit(row):
            out.write(json.dumps(row) + "\n")
            out.flush()

        for i, cf in enumerate(files, 1):
            todo = [(op, mode) for op, mode in pairs if (rel(cf.path), op, mode, False) not in done]
            if profile_dir(args.profiles, cf) is not None:
                todo += [x for x in ppairs if (rel(cf.path), x[0], x[1], True) not in done]
            if not todo:
                continue
            stats = runner.run_file(cf, todo, emit)
            fout.write(json.dumps(stats) + "\n")
            fout.flush()
            print(f"[{i}/{len(files)}] {cf.key}: {stats['entries']} entries, {len(todo)} runs, "
                  f"{stats.get('seconds')} s, peak {stats.get('peak_rss_mb')} MB"
                  f"{', ptxas ' + str(stats['ptxas_runs']) if args.ptxas else ''}"
                  f"{', SKIPPED: ' + stats['skipped'] if stats.get('skipped') else ''}", flush=True)
    summary = summarize(load_rows(args.out), load_rows(fpath), args.examples)
    summary["this_run"] = {"seconds": round(time.perf_counter() - t_run, 1), "files": len(files),
                           "suites": args.suites, "modes": args.modes, "operations": args.operations,
                           "ptxas": args.ptxas, "sass": args.sass,
                           "peak_rss_mb": maxrss_mb(resource.RUSAGE_SELF),
                           "peak_rss_children_mb": maxrss_mb(resource.RUSAGE_CHILDREN)}
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print_summary(summary)
    print(f"wrote {rel(args.out)}, {rel(fpath)}, {rel(summary_path)}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
