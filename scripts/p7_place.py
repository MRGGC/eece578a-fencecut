#!/usr/bin/env python3
"""P7 wave 3 (`personal/p7-plan.md` Part 5): static and profiled placements of every profiled kernel,
each scored under every shape's profile, through the P4 output checks -> results/profiled-place.jsonl.

    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh scripts/capped.sh -m 6G \\
        .venv/bin/python scripts/p7_place.py [--files GLOB ...] [--ptxas] [--sass]

Kernels: every <profiles>/<suite>/<name>.<arch>/ holding a MAP.json and at least one profile whose
corpus file exists (the plan's core set: Figure 2, our 5 CUTLASS GEMMs, TileLang FA x4 + #2634
dense, Triton x10), filtered by --files (globs on 'suite/name.arch'). ex77/ex88 are never profiled.

Per kernel (one module parse, its graphs built once):
  operation   'repair' if the static relaxed repair adds a fence to some entry (the population
              'findings', count_study Study B), else 'optimize' (Study A: clean kernels with owned
              fences; also 'clean, pinned only' and 'clean, no fence', where it is a no-op that
              still prices the pinned fences). Every row also has its entry's `population`.
  static rows relaxed, strict, at-use, at-use+hoist of that operation (MILP as place's default),
              and one 'shipped' row per entry (the input's fences: dyn_cost only, operation 'shipped').
  profiled    relaxed and strict, trained on: the union of all shapes ('union', the headline,
              decision 6), each single shape ('single:<s>', in-sample) and, with 2 or more shapes,
              all but one ('loo:<s>', leave-one-shape-out). Identical training sets run once (one
              row, every label in `train`).
  every row   dyn_cost under every shape (dyncost.score; `in_sample` per shape for profiled rows),
              and the P4 output checks (check_place.Runner.check: diff, rerun, identity; --ptxas,
              --sass as in check_place).
Rows: {"file", "suite", "arch", "key", "train": [labels] | None, "population", **EntryResult.row(),
"place_s"}. The gates (check_place.summarize, its P7 gates included) go to
results/profiled-place-summary.json; exit status 1 if one fails.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import check_place as cp  # noqa: E402
from fencecut import dyncost, graph, toolchain  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.place import PlaceError, place_module  # noqa: E402
from fencecut.ptx import parse  # noqa: E402

RESULTS = ROOT / "results"
STATIC_MODES = ("relaxed", "strict", "at-use", "at-use+hoist")
PROFILED_MODES = ("relaxed", "strict")
NEVER = ("cutlass/cutlass_ex77*", "cutlass/cutlass_ex88*")


def kernels(profiles_root: pathlib.Path, corpus_root: pathlib.Path, globs=None) -> list:
    """corpus files (toolchain.corpus_files entries) that have a profile directory."""
    out = []
    for cf in toolchain.corpus_files(corpus_root, None, heavy_last=True):
        key = f"{cf.suite}/{cf.path.name.removesuffix('.ptx')}"
        if any(fnmatch.fnmatch(key, g) for g in NEVER):
            continue
        if globs and not cp.matches(cf, globs):
            continue
        if cp.profile_dir(profiles_root, cf) is not None:
            out.append(cf)
    return out


def trainings(shapes: list[str]) -> list[tuple[tuple[str, ...], list[str]]]:
    """[(training shapes, labels)]: union, single:<s>, loo:<s> (>= 2 shapes; with 2, loo:<a> is
    single:<b>), identical sets merged into one entry with every label."""
    sets: dict[tuple, list[str]] = {}

    def add(t, label):
        sets.setdefault(tuple(sorted(t)), []).append(label)
    add(shapes, "union")
    for s in shapes:
        add([s], f"single:{s}")
    if len(shapes) >= 2:
        for s in shapes:
            add([x for x in shapes if x != s], f"loo:{s}")
    return list(sets.items())


def populations(results_repair, results_opt) -> dict[str, str]:
    """entry -> count_study population, from the static relaxed repair and optimize rows."""
    out = {}
    opt = {r.entry: r for r in results_opt or ()}
    for r in results_repair:
        o = opt.get(r.entry)
        if r.added:
            out[r.entry] = "findings"
        elif r.residue:
            out[r.entry] = "residue-only"
        elif o is not None and o.shipped:
            out[r.entry] = "clean+owned"
        elif o is not None and o.pinned:
            out[r.entry] = "clean, pinned only"
        else:
            out[r.entry] = "clean, no fence"
    return out


def run_kernel(cf, args, runner, emit) -> dict:
    t_file = time.perf_counter()
    base = {"file": cp.rel(cf.path), "suite": cf.suite, "arch": cf.arch, "key": cf.key}
    stats = {**base, "rows": 0}
    text = cf.path.read_text()
    mod = parse(text)
    symbols = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1]))) for f in mod.entries()]
    names = [fg.func.name for fg in graphs]
    fingerprints = {fg.func.name: graph.fingerprint(fg) for fg in graphs}
    _, every = cp.file_profiles(args.profiles, cf, text)
    shapes = [p.shape for p in every]
    by_shape = {p.shape: p for p in every}
    stats["shapes"] = shapes
    opts = {"ntid": args.ntid}

    def place(mode, op, **extra):
        o = dict(opts, **extra)
        if op == "optimize":
            o["keep_unqualified"] = True
        return place_module(mod, graphs, mode, op, **o)

    # population and operation
    try:
        _, rep = place("relaxed", "repair")
        _, opt = place("relaxed", "optimize")
    except PlaceError as err:
        emit({**base, "entry": None, "skipped": str(err)})
        return {**stats, "skipped": str(err)}
    pops = populations(rep, opt)
    op = "repair" if any(p == "findings" for p in pops.values()) else "optimize"
    stats.update(operation=op, populations=pops)

    before: dict = {}
    after: dict = {}
    asm: dict = {}
    sass: dict = {}
    argv = toolchain.ptxas_command(cf) if args.ptxas else None

    def save(out, mode, labels):
        """--save: each distinct output PTX once (by sha256), indexed by (mode, training)."""
        if not args.save or out is None:
            return None
        import hashlib
        data = out.encode() if isinstance(out, str) else out
        sha = hashlib.sha256(data).hexdigest()
        d = args.save / cf.suite / cf.path.name.removesuffix(".ptx")
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{sha[:16]}.ptx"
        if not f.exists():
            f.write_bytes(data)
        idx = d / "index.jsonl"
        with open(idx, "a") as fh:
            fh.write(json.dumps({"operation": op, "mode": mode, "train": labels, "sha256": sha,
                                 "ptx": cp.rel(f)}) + "\n")
        return cp.rel(f)

    def finish(results, out, mode, labels, t0):
        place_s = time.perf_counter() - t0
        saved = save(out, mode, labels)
        dyncost.score(graphs, results, every)
        try:
            runner.check(text, out, results, mode, op, names, before, after, mod)
            if args.ptxas:
                runner.assemble(cf, text, out, results, argv, pathlib.Path(args.work), asm, sass)
        except Exception as err:                          # noqa: BLE001
            for res in results:
                res.checks["error"] = {"where": "check", "error": repr(err),
                                       "traceback": traceback.format_exc(limit=8)}
        for res in results:
            res.fingerprint = fingerprints.get(res.entry, res.fingerprint)
            emit({**base, "train": labels, "population": pops.get(res.entry), **res.row(),
                  "place_s": round(place_s, 4), **({"saved": saved} if saved else {})})
            stats["rows"] += 1

    for fg in graphs:                                  # the shipped placement
        emit({**base, "entry": fg.func.name, "operation": "shipped", "mode": "shipped", "train": None,
              "population": pops.get(fg.func.name), "fences": len(fg.fences),
              "dyn_cost": dyncost.shipped_dyn(fg, every)})
        stats["rows"] += 1
    for mode in STATIC_MODES:
        t0 = time.perf_counter()
        try:
            out, results = place(mode, op)
        except Exception as err:                          # noqa: BLE001
            emit({**base, "entry": None, "operation": op, "mode": mode, "error": repr(err),
                  "traceback": traceback.format_exc(limit=8)})
            continue
        finish(results, out, mode, None, t0)
    for train, labels in trainings(shapes):
        profs = [by_shape[s] for s in train]
        weights = dyncost.training(profs, names)
        for mode in PROFILED_MODES:
            t0 = time.perf_counter()
            try:
                out, results = place(mode, op, milp=False, profile=weights, train_shapes=list(train))
            except Exception as err:                      # noqa: BLE001
                emit({**base, "entry": None, "operation": op, "mode": mode, "profiled": True,
                      "train": labels, "error": repr(err), "traceback": traceback.format_exc(limit=8)})
                continue
            finish(results, out, mode, labels, t0)
    stats["seconds"] = round(time.perf_counter() - t_file, 2)
    stats["peak_rss_mb"] = cp.peak_mb()
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=pathlib.Path, default=RESULTS / "p7-profiles")
    parser.add_argument("--root", type=pathlib.Path, default=ROOT / "corpus/out")
    parser.add_argument("--files", nargs="+", default=None, metavar="GLOB")
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS / "profiled-place.jsonl")
    parser.add_argument("--ptxas", action="store_true")
    parser.add_argument("--sass", action="store_true")
    parser.add_argument("--ptxas-cap", default="3G")
    parser.add_argument("--work", default=None, help="directory for ptxas files (default: a temp dir)")
    parser.add_argument("--ntid", type=int, default=None)
    parser.add_argument("--examples", type=int, default=100)
    parser.add_argument("--save", type=pathlib.Path, default=None,
                        help="write each distinct output PTX to DIR/<suite>/<name>.<arch>/<sha16>.ptx "
                             "with an index.jsonl (for round 2)")
    args = parser.parse_args(argv)
    if args.save is not None:
        for idx in args.save.glob("*/*/index.jsonl"):
            idx.unlink()
    if args.sass:
        args.ptxas = True
    import tempfile
    tmp = None
    if args.work is None:
        tmp = tempfile.TemporaryDirectory(prefix="p7_place-")
        args.work = tmp.name
    runner = cp.Runner(SimpleNamespace(ntid=args.ntid, no_predicated=False, no_milp=False, milp_time=None,
                                       ptxas_cap=args.ptxas_cap, sass=args.sass, profiles=None, train=None))
    files = kernels(args.profiles, args.root, args.files)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = []
    with open(args.out, "w") as fh:
        def emit(row):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        for i, cf in enumerate(files, 1):
            cp.reset_peak()
            try:
                s = run_kernel(cf, args, runner, emit)
            except Exception as err:                      # noqa: BLE001
                s = {"key": cf.key, "error": repr(err)}
                emit({"file": cp.rel(cf.path), "suite": cf.suite, "arch": cf.arch, "key": cf.key,
                      "entry": None, "error": repr(err), "traceback": traceback.format_exc(limit=8)})
            stats.append(s)
            print(f"[{i}/{len(files)}] {cf.key}: {s.get('operation')} {s.get('rows')} rows, shapes "
                  f"{s.get('shapes')}, {s.get('seconds')} s{', ERROR ' + s['error'] if 'error' in s else ''}",
                  flush=True)
    if tmp is not None:
        tmp.cleanup()
    rows = [r for r in cp.load_rows(args.out) if r.get("operation") != "shipped"]
    summary = cp.summarize(rows, [], args.examples)
    summary["kernels"] = stats
    path = args.out.with_name(args.out.stem + "-summary.json")
    path.write_text(json.dumps(summary, indent=1) + "\n")
    cp.print_summary(summary)
    print(f"wrote {cp.rel(args.out)}, {cp.rel(path)}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
