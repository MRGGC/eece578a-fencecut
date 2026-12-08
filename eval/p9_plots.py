#!/usr/bin/env python3
"""P9 plots A, B, C (personal/p9-plan.md Part 2 #5) as PNG, from CSVs.

    .venv/bin/python eval/p9_plots.py [--csv-dir results/p9-plots] [--out results/p9-plots]
        [--p7-plot-a results/p7-plots/p7-plot-a.csv]

- Plot A (`p9-plot-a.png`, data `p9-plot-a.csv`): P7's dynamic fence executions per tile (log scale), per
  kernel and placement, from results/p7-plots/p7-plot-a.csv. Counts, not time.
- Plot B (`p9-plot-b.png`, from `p9-plot-b.csv` written by eval/p9_timing.py): speedup over shipped
  (shipped's time ÷ the placement's) per kernel and placement, one panel per GPU model, one point per UUID
  with its 99 % interval. Optimize outputs are filled circles, repair outputs open squares.
- Plot C (`p9-plot-c.png`, from `p9-plot-c.csv`): coop_c1 at one K = 64 shape: Δt per tile against fence
  warp-executions per tile (left) and against fence rounds per tile (right). Placements are labelled
  points; dose arms a/b/c are lines with distinct markers and line styles. Each point is the median over
  UUIDs of the per-UUID medians; bars span the lowest to the highest per-UUID interval bound.
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLOT_A_PLACEMENTS = ["shipped", "static relaxed", "static strict", "profiled relaxed", "profiled strict", "at-use"]
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "*", "<", ">", "h"]
ARM_STYLE = {"a": ("-", "^", "arm a: all 8 consumer warps, before the barrier"),
             "b": ("--", "s", "arm b: issuing thread, after the barrier"),
             "c": (":", "D", "arm c: one consumer warp, before the barrier")}
ZERO_FLOOR = 0.1


def read_csv(path: pathlib.Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def f(x: str | None) -> float | None:
    return None if x in (None, "", "None") else float(x)


def plot_a(src: pathlib.Path, out_dir: pathlib.Path, placements: list[str] = PLOT_A_PLACEMENTS) -> list[pathlib.Path]:
    rows = [r for r in read_csv(src) if r["placement"] in placements]
    if not rows:
        return []
    out_csv = out_dir / "p9-plot-a.csv"
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    kernels = list(dict.fromkeys(r["kernel"] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(kernels) + 1.6))
    for pi, pl in enumerate(placements):
        pts = [(kernels.index(r["kernel"]), float(r["mean_per_tile"])) for r in rows if r["placement"] == pl]
        if not pts:
            continue
        ys = [k + (pi - (len(placements) - 1) / 2) * 0.1 for k, _ in pts]
        xs = [max(v, ZERO_FLOOR) for _, v in pts]
        ax.scatter(xs, ys, marker=MARKERS[pi], s=28, label=pl, facecolors="none" if pi % 2 else None,
                   edgecolors=f"C{pi}", color=f"C{pi}", linewidths=1.1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(kernels)))
    ax.set_yticklabels(kernels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"dynamic fence executions per tile (warp-executions; log scale; 0 drawn at {ZERO_FLOOR})")
    ax.set_title("Plot A: P7 dynamic proxy-fence executions per tile (counts, not time)", fontsize=9)
    ax.grid(axis="x", which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.6 / (0.32 * len(kernels) + 1.6) - 0.02),
              ncol=3, frameon=False)
    fig.tight_layout()
    png = out_dir / "p9-plot-a.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return [out_csv, png]


def plot_b(src: pathlib.Path, out_dir: pathlib.Path) -> list[pathlib.Path]:
    rows = read_csv(src)
    if not rows:
        return []
    models = sorted({r["gpu_model"] for r in rows})
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 3.6 * len(models)), squeeze=False)
    for ax, gm in zip(axes[:, 0], models):
        rs = [r for r in rows if r["gpu_model"] == gm]
        groups = list(dict.fromkeys((r["kernel"], r["variant"]) for r in rs))
        uuids = sorted({r["uuid"] for r in rs})
        labels = []
        for gi, (k, v) in enumerate(groups):
            grp = [r for r in rs if r["kernel"] == k and r["variant"] == v]
            op = grp[0]["operation"]
            seen = collections.Counter()
            for r in grp:
                ui = uuids.index(r["uuid"]) + 0.5 * seen[r["uuid"]]
                seen[r["uuid"]] += 1
                x = gi + (ui - (len(uuids) - 1) / 2) * 0.12
                y, lo, hi = float(r["speedup"]), float(r["speedup_lo"]), float(r["speedup_hi"])
                repair = op == "repair"
                ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="s" if repair else "o", ms=4.5, capsize=2,
                            color="C1" if repair else "C0", mfc="white" if repair else None, lw=1)
            cls = {"clean": "instruction stream equal"}.get(grp[0].get("sass_class"), grp[0].get("sass_class") or "")
            marg = "; marginal" if str(grp[0].get("marginal")) == "True" else ""
            host = grp[0].get("host") or ""
            claim = "" if host == "host-bound" else {"-": f"\n[D5: faster; {cls}{marg}]", "+": f"\n[D5: slower; {cls}{marg}]"}.get(
                grp[0]["claim"], "")
            labels.append(f"{k}\n{v} ({grp[0]['shape']}){claim}")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, fontsize=6.5, rotation=35, ha="right")
        ax.set_ylabel("speedup over baseline (shipped)\n(baseline time ÷ variant time)")
        ax.set_title(f"Plot B, {gm}: one point per UUID with its 99 % interval; filled circles = optimize, "
                     "open squares = repair; [D5: …] = replicated sign", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    png = out_dir / "p9-plot-b.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return [png]


def pool(rows: list[dict]) -> dict[str, dict]:
    """variant -> pooled point: median over UUIDs (jobs) of the per-job medians, min lo, max hi."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    out = {}
    for v, rs in by.items():
        out[v] = {"variant": v, "kind": rs[0]["kind"], "arm": rs[0]["arm"],
                  "count": f(rs[0]["count_per_unit"]), "rounds": f(rs[0]["rounds_per_unit"]),
                  "dt": statistics.median(float(r["dt"]) for r in rs), "lo": min(float(r["dt_lo"]) for r in rs),
                  "hi": max(float(r["dt_hi"]) for r in rs), "unit": rs[0]["unit"], "n": len(rs)}
    return out


def plot_c(src: pathlib.Path, out_dir: pathlib.Path) -> list[pathlib.Path]:
    rows = read_csv(src)
    if not rows:
        return []
    pts = pool(rows)
    unit = next(iter(pts.values()))["unit"]
    base = next((p for p in pts.values() if p["kind"] == "placement" and p["dt"] == 0 and p["lo"] == p["hi"]), None)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, xkey, xlabel in ((axes[0], "count", "fence warp-executions per tile"),
                             (axes[1], "rounds", "fence rounds per tile (per consumer warp)")):
        for arm, (ls, mk, label) in ARM_STYLE.items():
            arm_pts = sorted((p for p in pts.values() if p["kind"] == "dose" and p["arm"] == arm),
                             key=lambda p: p[xkey] or 0)
            if base:
                arm_pts = [base] + arm_pts
            arm_pts = [p for p in arm_pts if p[xkey] is not None]
            if len(arm_pts) < 2:
                continue
            xs = [p[xkey] for p in arm_pts]
            ys = [p["dt"] for p in arm_pts]
            ax.errorbar(xs, ys, yerr=[[p["dt"] - p["lo"] for p in arm_pts], [p["hi"] - p["dt"] for p in arm_pts]],
                        ls=ls, marker=mk, ms=5, capsize=2, color="0.35", mfc="white", lw=1.2, label=label)
        for p in pts.values():
            if p["kind"] == "dose" or p[xkey] is None:
                continue
            anchor = p["kind"] == "anchor"
            ax.errorbar([p[xkey]], [p["dt"]], yerr=[[p["dt"] - p["lo"]], [p["hi"] - p["dt"]]], fmt="X" if anchor else "o",
                        ms=7, capsize=2, color="C3" if anchor else "C0", zorder=5)
            ax.annotate(p["variant"], (p[xkey], p["dt"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel(xlabel + " (symlog)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"Δt vs baseline ({unit}; per-launch time ÷ tiles)")
    axes[0].legend(fontsize=7, loc="upper left")
    k = rows[0]
    fig.suptitle(f"Plot C: {k['kernel']} {k['shape']} on {k['gpu_model']}: time against fences per tile "
                 f"(● placements, ✕ stripped anchor; medians over UUIDs, bars = per-UUID interval range)", fontsize=9)
    fig.tight_layout()
    png = out_dir / "p9-plot-c.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return [png]


def draw_all(csv_dir: pathlib.Path, out_dir: pathlib.Path,
             p7_plot_a: pathlib.Path = ROOT / "results" / "p7-plots" / "p7-plot-a.csv") -> list[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return (plot_a(p7_plot_a, out_dir) + plot_b(csv_dir / "p9-plot-b.csv", out_dir)
            + plot_c(csv_dir / "p9-plot-c.csv", out_dir))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv-dir", type=pathlib.Path, default=ROOT / "results" / "p9-plots")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="default: --csv-dir")
    ap.add_argument("--p7-plot-a", type=pathlib.Path, default=ROOT / "results" / "p7-plots" / "p7-plot-a.csv")
    a = ap.parse_args(argv)
    for p in draw_all(a.csv_dir, a.out or a.csv_dir, a.p7_plot_a):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
