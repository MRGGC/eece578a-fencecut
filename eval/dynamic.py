#!/usr/bin/env python3
"""The P7 dynamic-count tables (`personal/p7-plan.md` Part 5): results/profiled-place.jsonl (written by
scripts/p7_place.py) + results/p7-profiles/ -> results/profiled-dynamic.md, results/profiled-dynamic.json and
the plots (PNG if matplotlib is installed in .venv, else the plot data as CSV).

    .venv/bin/python eval/dynamic.py
    .venv/bin/python eval/dynamic.py --rows R.jsonl --profiles DIR --out-md M.md --out-json J.json --plots DIR

Reads saved rows only (no placer run). Units: dynamic fence executions per output tile (a counter
counts warp-executions; `tiles` per profile, plan "Interfaces"); for Figure 2 a tile is one
CTA-iteration. A kernel file's entries are summed (raw counts), then divided by the shape's tiles.

Sections:
  1. counter sanity per kernel x shape: launches, determinism (`varying` slots, listed not failed),
     the behaviour gate (check.ok), and Figure 2's closed forms (TMA-load and store blocks N per CTA,
     rare-store blocks 4k per CTA, the join after the thread-0 branch 4N..5N: recorded);
  2. the main table, per kernel x shape: shipped / at-use / at-use+hoist / static relaxed / static
     strict / profiled relaxed and strict (union-trained; in-sample = trained on this shape alone;
     out-of-sample = leave-this-shape-out), the pinned fences' share, the accessor/issuer split;
  3. does the profile change the cut: union-trained placement = static placement or not, the
     regret of static weights dyn(static)/dyn(profiled) per shape, cold fences;
  4. Spearman rank correlation of the static weight w(e) (MAP static_w) against the measured count
     per kernel x shape (ties: average ranks);
  5. the out-of-sample matrix: trained on (each single shape, the union, each leave-one-out) x
     tested on each shape;
  6. closed-form fits of dynamic cost (eval/p7_counters.py): for kernels whose profiled cut differs
     from the static one, per mode, static and profiled cost fitted exactly (per tile a + b*C/T or
     a + b*kt for persistent matmuls, per CTA a + b*N_CTX/64 for attention, per CTA a + b*k + c*N
     for Figure 2) and their break-even point. Also, under section 1, the varying-slot gate: no
     output fence of any row sits on a varying slot of a profile it is scored under; a cost that
     does is marked '(varies)' in section 2;
  7. plots: the Figure 2 crossover (per CTA-iteration vs the rare fraction k/N, one line per
     placement) and Plot A (per tile, log scale, per kernel and placement; mean over shapes).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
RESULTS = ROOT / "results"

PLACEMENTS = ("shipped", "at-use", "at-use+hoist", "static relaxed", "static strict",
              "profiled relaxed", "profiled strict", "profiled relaxed in", "profiled strict in",
              "profiled relaxed out", "profiled strict out")


# ---------------------------------------------------------------------------------- reading

def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        r.pop("checks", None)
        rows.append(r)
    return rows


def placement_of(r: dict) -> list[tuple[str, str | None]]:
    """[(placement column, shape restriction)] of a row: static rows map to one column; profiled
    rows to 'profiled <mode>' (union), '... in' for 'single:<s>' (only shape s) and '... out' for
    'loo:<s>' (only shape s)."""
    if r.get("operation") == "shipped":
        return [("shipped", None)]
    mode = r.get("mode")
    if r.get("profile_id") is None:
        name = {"relaxed": "static relaxed", "strict": "static strict"}.get(mode, mode)
        return [(name, None)] if name in PLACEMENTS else []
    out = []
    for label in r.get("train") or ["union"]:
        if label == "union":
            out.append((f"profiled {mode}", None))
        elif label.startswith("single:"):
            out.append((f"profiled {mode} in", label.split(":", 1)[1]))
        elif label.startswith("loo:"):
            out.append((f"profiled {mode} out", label.split(":", 1)[1]))
    return out


def kernel_of(r: dict) -> str:
    return r.get("key") or r.get("file")


def collect(rows: list[dict]) -> dict:
    """kernel -> placement -> shape -> {"raw", "tiles", "pinned", "added", "kept", "by_role",
    "entries", "rows"} (entries summed)."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.get("error") or r.get("skipped") is not None or not r.get("dyn_cost"):
            continue
        for col, only in placement_of(r):
            for shape, d in r["dyn_cost"].items():
                if only is not None and shape != only:
                    continue
                cell = out[kernel_of(r)][col].setdefault(shape, {
                    "raw": 0, "tiles": d["tiles"], "added": 0, "kept": 0, "pinned": 0,
                    "by_role": defaultdict(int), "entries": 0, "rows": []})
                for k in ("raw", "added", "kept", "pinned"):
                    cell[k] += d.get(k, 0)
                for role, v in (d.get("by_role") or {}).items():
                    cell["by_role"][role] += v
                cell["entries"] += 1
                cell["rows"].append(r)
    return out


def per_tile(cell) -> float | None:
    return None if cell is None else cell["raw"] / cell["tiles"]


# ---------------------------------------------------------------------------------- profiles

def profile_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(d for d in root.glob("*/*") if (d / "MAP.json").exists())


def counter_sanity(root: pathlib.Path, corpus: pathlib.Path) -> dict:
    """kernel -> shape -> sanity facts (section 1)."""
    from fencecut.profkeys import CounterMap, Profile
    out = {}
    for d in profile_dirs(root):
        key = f"{d.parent.name}/{d.name}"
        try:
            cmap = CounterMap.load(d / "MAP.json")
        except Exception as err:                          # noqa: BLE001
            out[key] = {"error": repr(err)}
            continue
        per = {}
        for p in sorted(d.glob("*.json")):
            if p.name == "MAP.json":
                continue
            try:
                prof = Profile.load(p, cmap)
            except Exception as err:                      # noqa: BLE001
                per[p.name] = {"error": repr(err)}
                continue
            raw = prof.raw
            facts = {"gpu": raw.get("gpu"), "tiles": prof.tiles, "launches": raw.get("launches"),
                     "varying": list(raw.get("varying") or ()), "check_ok": bool((raw.get("check") or {}).get("ok")),
                     "args": (raw.get("shape") or {}).get("args") or {}}
            if d.name.startswith("fig2_"):
                facts["closed_forms"] = fig2_closed_forms(corpus / d.parent.name / f"{d.name}.ptx", prof)
            per[prof.shape] = facts
        out[key] = per
    return out


def _arg(args: dict, *names):
    for n in names:
        if n in args:
            return args[n]
    return None


def fig2_closed_forms(ptx: pathlib.Path, prof) -> dict:
    """Figure 2's pre-registered closed forms, summed over the blocks of each class (sm_100a's
    unrolled copies included): tma_load and tma_store blocks run N per CTA (thread 0), the loop's
    st.shared blocks 4k per CTA (each warp runs one per rare iteration, sm_90a's code), and the
    join after the store branch is recorded as count / (N x CTAs) (4..5: how ptxas reconverges)."""
    args = (prof.raw.get("shape") or {}).get("args") or {}
    n, k, ctas = _arg(args, "iterations", "N"), _arg(args, "rare", "k"), _arg(args, "ctas", "grid")
    if None in (n, k, ctas) or not ptx.exists():
        return {"status": "n/a (shape args or PTX missing)"}
    from fencecut.classify import module_symbols
    from fencecut.graph import build_graph
    from fencecut.ptx import parse_file
    mod = parse_file(ptx)
    syms = module_symbols(mod)
    out = {}
    for func in mod.entries():
        fg = build_graph(mod, func, syms)
        counts = prof.entry_counts(func.name)
        blocks = fg.cfg.blocks
        instrs = fg.cfg.instrs

        def has(b, text):
            return any(text in instrs[i].text for i in range(blocks[b].first, blocks[b].last + 1))
        loop = [b.id for b in blocks if b.depth >= 1 and not b.spin]
        classes = {"tma_load": [b for b in loop if has(b, "cp.async.bulk.shared::cluster.global")],
                   "tma_store": [b for b in loop if has(b, "cp.async.bulk.global.shared::cta")],
                   "rare_store": [b for b in loop if has(b, "st.shared")]}
        joins = sorted({s.dst for b in classes["tma_store"] for s in blocks[b].succ if s.dst >= 0})
        want = {"tma_load": n * ctas, "tma_store": n * ctas, "rare_store": 4 * k * ctas}
        for name, bs in classes.items():
            got = sum(counts.get(("block", b), 0) for b in bs)
            out[name] = {"blocks": bs, "measured": got, "expected": want[name],
                         "ok": got == want[name]}
        jn = sum(counts.get(("block", b), 0) for b in joins)
        out["join_after_store"] = {"blocks": joins, "measured": jn,
                                   "per_iteration_cta": jn / (n * ctas) if n else None}
    return out


def spearman(xs, ys) -> float | None:
    """Spearman's rho with average ranks for ties (None if fewer than 3 points or a constant)."""
    if len(xs) < 3:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx == 0 or sy == 0:
        return None
    return sxy / (sx * sy)


def weight_correlation(root: pathlib.Path) -> dict:
    """kernel -> shape -> {"rho", "counters"}: static_w of every counter vs its count (section 4)."""
    from fencecut.profkeys import CounterMap, Profile
    out = {}
    for d in profile_dirs(root):
        cmap = CounterMap.load(d / "MAP.json")
        per = {}
        for p in sorted(d.glob("*.json")):
            if p.name == "MAP.json":
                continue
            try:
                prof = Profile.load(p, cmap)
            except Exception:                             # noqa: BLE001
                continue
            counts = prof.raw["counts"]
            # only entries that ran in this profile: our GEMM driver's reference_gemm is never
            # launched between a zero and a read, so its counters read 0 by construction
            ran = {e for e in {c["entry"] for c in cmap.raw["counters"]}
                   if any(counts[c["i"]] for c in cmap.raw["counters"]
                          if c["entry"] == e and c["i"] < len(counts))}
            pts = [(c.get("static_w"), counts[c["i"]]) for c in cmap.raw["counters"]
                   if c.get("static_w") is not None and c["i"] < len(counts) and c["entry"] in ran]
            per[prof.shape] = {"rho": spearman([a for a, _ in pts], [b for _, b in pts]),
                               "counters": len(pts)}
        out[f"{d.parent.name}/{d.name}"] = per
    return out


# ---------------------------------------------------------------------------------- analysis

def same_placement(a: list[dict], b: list[dict]) -> bool:
    key = lambda rs: sorted((r["entry"], tuple(r.get("added") or ()), tuple(r.get("kept") or ()))  # noqa: E731
                            for r in rs)
    return key(a) == key(b)


def analyse(rows: list[dict], sanity: dict, corr: dict, varies: set | None = None) -> dict:
    """`varies`: (id(row), shape) of every dyn_cost that uses a varying slot (p7_counters gate); a
    main-table cell built from such a row gets '<col> varies' = True."""
    varies = varies or set()
    data = collect(rows)
    main = {}
    change = {}
    oos = {}
    for kernel, cols in sorted(data.items()):
        shapes = sorted({s for c in cols.values() for s in c})
        main[kernel] = {}
        for s in shapes:
            line = {}
            for col in PLACEMENTS:
                cell = cols.get(col, {}).get(s)
                line[col] = per_tile(cell)
                if cell is not None and any((id(r), s) in varies for r in cell["rows"]):
                    line[f"{col} varies"] = True
            sr = cols.get("static relaxed", {}).get(s)
            pr = cols.get("profiled relaxed", {}).get(s)
            line["pinned"] = None if sr is None else sr["pinned"] / sr["tiles"]
            for col, cell in (("static relaxed", sr), ("profiled relaxed", pr)):
                if cell is not None:
                    line[f"{col} accessor"] = cell["by_role"].get("accessor", 0) / cell["tiles"]
                    line[f"{col} issuer"] = cell["by_role"].get("issuer", 0) / cell["tiles"]
            main[kernel][s] = line
        change[kernel] = {}
        for mode in ("relaxed", "strict"):
            st, pf = cols.get(f"static {mode}", {}), cols.get(f"profiled {mode}", {})
            if not pf:
                continue
            any_shape = next(iter(pf))
            st_rows = st.get(any_shape, {}).get("rows", [])
            pf_rows = pf[any_shape]["rows"]
            regret = {}
            for s in shapes:
                a, b = st.get(s), pf.get(s)
                if a is not None and b is not None:
                    regret[s] = (a["raw"] / b["raw"]) if b["raw"] else (None if a["raw"] else 1.0)
            change[kernel][mode] = {
                "same_as_static": same_placement(st_rows, pf_rows) if st_rows else None,
                "regret": regret,
                "cold_fences": sum(len(r.get("cold_fences") or ()) for r in pf_rows),
                "profiled_exact": all(r.get("profiled_exact") for r in pf_rows),
            }
        # out-of-sample matrix: training label -> test shape -> per tile
        mat = defaultdict(dict)
        for r in rows:
            if kernel_of(r) != kernel or r.get("profile_id") is None or not r.get("dyn_cost"):
                continue
            for label in r.get("train") or ["union"]:
                for s, d in r["dyn_cost"].items():
                    cell = mat[f"{r['mode']} {label}"].setdefault(s, [0, d["tiles"]])
                    cell[0] += d["raw"]
        oos[kernel] = {lab: {s: v[0] / v[1] for s, v in sorted(m.items())} for lab, m in sorted(mat.items())}
    return {"sanity": sanity, "main": main, "change": change, "spearman": corr, "out_of_sample": oos}


# ---------------------------------------------------------------------------------- output

def _f(x) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def _table(head, lines) -> str:
    out = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for ln in lines:
        out += "| " + " | ".join(_f(x) for x in ln) + " |\n"
    return out


def markdown(res: dict) -> str:
    o = ["# Dynamic fence counts under the measured profiles\n",
         "*Generated by `eval/dynamic.py` from `results/profiled-place.jsonl` and `results/p7-profiles/`. "
         "Units: dynamic fence executions (warp-executions of every proxy fence of the output) per "
         "output tile; Figure 2: per CTA-iteration. Counts, not time (P9).*\n"]
    o.append("\n## 1. Counter sanity\n\n")
    lines = []
    for k, per in sorted(res["sanity"].items()):
        for s, f in sorted(per.items()):
            if "error" in f:
                lines.append([k, s, "ERROR " + f["error"], "", "", "", ""])
                continue
            cf = f.get("closed_forms")
            cfs = "—"
            if isinstance(cf, dict) and "status" not in cf:
                cfs = ", ".join(f"{n} {'ok' if v.get('ok') else 'DIFF'}" for n, v in cf.items() if "ok" in v)
                j = cf.get("join_after_store", {}).get("per_iteration_cta")
                cfs += f"; join {j:.3g}/iter" if j is not None else ""
            lines.append([k, s, f["gpu"], f["launches"], len(f["varying"]), "ok" if f["check_ok"] else "FAIL", cfs])
    o.append(_table(["kernel", "shape", "GPU", "launches", "varying slots", "behaviour", "closed forms"], lines))
    g = res.get("varying_gate")
    if g is not None:
        o.append(f"\nVarying-slot gate (`eval/p7_counters.py`): {'no' if g['ok'] else len(g['hits'])} "
                 f"output fence{'' if g['ok'] else 's'} of the {g['rows_checked']} rows of `profiled-place.jsonl` "
                 "(shipped, at-use, added, kept and pinned fences) "
                 f"{'sits' if g['ok'] else 'sit'} on a slot listed as varying in a profile the row is scored "
                 f"under; each row's dyn_cost recomputed from its fences matches the stored one "
                 f"({len(g['dyn_cost_mismatch'])} mismatches). Costs that use a varying slot are marked "
                 "'(varies)' in section 2.\n")
    o.append("\n## 2. Dynamic fences per tile\n\n")
    cols = list(PLACEMENTS) + ["pinned"]
    lines = [[k, s] + [(f"{_f(line.get(c))} (varies)" if line.get(f"{c} varies") else line.get(c)) for c in cols]
             for k, per in res["main"].items() for s, line in per.items()]
    o.append(_table(["kernel", "shape"] + cols, lines))
    if any(v for per in res["main"].values() for line in per.values() for c, v in line.items()
           if c.endswith(" varies")):
        o.append("\n(varies): the cost uses a slot that differed between launches (rule 2, deviation 2); "
                 "the first launch's value is shown.\n")
    o.append("\nAccessor / issuer side (static relaxed vs profiled relaxed):\n\n")
    lines = [[k, s, line.get("static relaxed accessor"), line.get("static relaxed issuer"),
              line.get("profiled relaxed accessor"), line.get("profiled relaxed issuer")]
             for k, per in res["main"].items() for s, line in per.items()]
    o.append(_table(["kernel", "shape", "static acc.", "static iss.", "profiled acc.", "profiled iss."], lines))
    o.append("\n## 3. Does the profile change the cut?\n\n")
    lines = []
    for k, modes in res["change"].items():
        for m, c in modes.items():
            reg = ", ".join(f"{s} {_f(v)}" for s, v in c["regret"].items())
            lines.append([k, m, c["same_as_static"], reg, c["cold_fences"], c["profiled_exact"]])
    o.append(_table(["kernel", "mode", "profiled = static", "regret dyn(static)/dyn(profiled)",
                     "cold fences", "profiled exact"], lines))
    o.append("\n## 4. Static weight vs measured count (Spearman)\n\n")
    lines = [[k, s, v["rho"], v["counters"]] for k, per in res["spearman"].items() for s, v in per.items()]
    o.append(_table(["kernel", "shape", "rho", "counters"], lines))
    o.append("\n## 5. Out-of-sample matrix (per tile; rows: mode and training, columns: test shape)\n\n")
    for k, mat in res["out_of_sample"].items():
        shapes = sorted({s for m in mat.values() for s in m})
        o.append(f"\n**{k}**\n\n")
        o.append(_table(["trained on"] + shapes, [[lab] + [m.get(s) for s in shapes] for lab, m in mat.items()]))
    if res.get("fits") is not None:
        import p7_counters
        o.append("\n## 6. Closed-form fits of dynamic cost\n\n")
        o.append(p7_counters.fits_markdown(res["fits"]))
    return "".join(x if x.endswith("\n") else x + "\n" for x in o)


def fig2_series(res: dict, sanity: dict) -> list[dict]:
    """Crossover points: kernel, shape, rare fraction, placement, per CTA-iteration."""
    out = []
    for k, per in res["main"].items():
        if "fig2" not in k:
            continue
        for s, line in per.items():
            args = (sanity.get(k, {}).get(s) or {}).get("args") or {}
            n, rare = _arg(args, "iterations", "N"), _arg(args, "rare", "k")
            frac = rare / n if n and rare is not None else None
            for col in ("at-use", "static relaxed", "static strict", "profiled relaxed in",
                        "profiled strict in", "profiled relaxed", "profiled strict"):
                if line.get(col) is not None:
                    out.append({"kernel": k, "shape": s, "rare_fraction": frac, "placement": col,
                                "per_tile": line[col]})
    return out


def plot_a_series(res: dict) -> list[dict]:
    out = []
    for k, per in res["main"].items():
        for col in PLACEMENTS:
            vals = [line[col] for line in per.values() if line.get(col) is not None]
            if vals:
                out.append({"kernel": k, "placement": col, "mean_per_tile": sum(vals) / len(vals),
                            "shapes": len(vals)})
    return out


def write_plots(res: dict, sanity: dict, out_dir: pathlib.Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    series = {"profiled-fig2-crossover": fig2_series(res, sanity), "profiled-plot-a": plot_a_series(res)}
    for name, rows in series.items():
        path = out_dir / f"{name}.csv"
        with open(path, "w", newline="") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        written.append(str(path))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return written
    pts = [p for p in series["profiled-fig2-crossover"] if p["rare_fraction"] is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (kern, col) in sorted({(p["kernel"], p["placement"]) for p in pts}):
            xs = sorted((p["rare_fraction"], p["per_tile"]) for p in pts
                        if p["kernel"] == kern and p["placement"] == col)
            ax.plot([x for x, _ in xs], [y for _, y in xs], marker="o", label=f"{kern.split('/')[-1]} {col}")
        ax.set_xlabel("rare fraction k / N")
        ax.set_ylabel("fence executions per CTA-iteration")
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out_dir / "profiled-fig2-crossover.png", dpi=150)
        written.append(str(out_dir / "profiled-fig2-crossover.png"))
    rows = series["profiled-plot-a"]
    if rows:
        kernels = sorted({r["kernel"] for r in rows})
        cols = [c for c in PLACEMENTS if any(r["placement"] == c for r in rows)]
        fig, ax = plt.subplots(figsize=(max(6, len(kernels) * 0.8), 4))
        width = 0.8 / max(1, len(cols))
        for j, col in enumerate(cols):
            vals = {r["kernel"]: r["mean_per_tile"] for r in rows if r["placement"] == col}
            ax.bar([i + j * width for i in range(len(kernels))],
                   [max(vals.get(k, 0), 1e-6) for k in kernels], width, label=col)
        ax.set_yscale("log")
        ax.set_xticks([i + 0.4 for i in range(len(kernels))])
        ax.set_xticklabels([k.split("/")[-1] for k in kernels], rotation=60, ha="right", fontsize=6)
        ax.set_ylabel("fence executions per tile")
        ax.legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(out_dir / "profiled-plot-a.png", dpi=150)
        written.append(str(out_dir / "profiled-plot-a.png"))
    return written


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=pathlib.Path, default=RESULTS / "profiled-place.jsonl")
    ap.add_argument("--profiles", type=pathlib.Path, default=RESULTS / "p7-profiles")
    ap.add_argument("--corpus", type=pathlib.Path, default=ROOT / "corpus/out")
    ap.add_argument("--out-md", type=pathlib.Path, default=RESULTS / "profiled-dynamic.md")
    ap.add_argument("--out-json", type=pathlib.Path, default=RESULTS / "profiled-dynamic.json")
    ap.add_argument("--plots", type=pathlib.Path, default=RESULTS / "profiled-plots")
    args = ap.parse_args(argv)
    rows = load_rows(args.rows)
    sanity = counter_sanity(args.profiles, args.corpus)
    corr = weight_correlation(args.profiles)
    import p7_counters
    kernels = p7_counters.load_kernels(args.profiles, args.corpus)
    gate = p7_counters.varying_gate(rows, kernels)
    varies = {(id(rows[h["row"]]), h["shape"]) for h in gate["hits"]}
    res = analyse(rows, sanity, corr, varies)
    res["varying_gate"] = {k: gate[k] for k in ("ok", "rows_checked", "hits", "dyn_cost_mismatch")}
    res["fits"] = p7_counters.dynamic_fits(rows, kernels)
    res["plots"] = write_plots(res, sanity, args.plots)
    args.out_json.write_text(json.dumps(_jsonable(res), indent=1) + "\n")
    args.out_md.write_text(markdown(res))
    print(f"wrote {args.out_md}, {args.out_json}, plots: {', '.join(res['plots'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
