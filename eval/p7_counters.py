#!/usr/bin/env python3
"""P7 counter checks that the pre-registration promised (`results/p7-prereg.md`, rules 2 and 3), plus
closed-form fits of dynamic cost. Offline: reads results/p7-profiles/, results/profiled-place.jsonl and the
corpus PTX; no GPU, no placer run.

    .venv/bin/python eval/p7_counters.py
    .venv/bin/python eval/p7_counters.py --profiles DIR --rows R.jsonl --corpus DIR --out-md M --out-json J

Sections (results/p7-counters.{md,json}):
  1. Rule 3 for the CUTLASS GEMMs.
     a. As written: on the full-tile shapes, every key outside the K loop has the same count per tile,
        and every K-loop key has the same count per tile and k-tile (count / (T x K/64)). The K loop
        is taken from the CFG (cfg.Loop): a non-spin loop nested in a non-spin loop (the tile loop).
        sm100: totals only, which is what a profile holds anyway.
     b. Structural models, fitted exactly over the rationals per key (T = output tiles, C = CTAs =
        entry-block count / warps per CTA, kt = ceil(K/64) k-tiles per tile, S = pipeline stages
        from the mainloop's template argument, W = min(T, 2C) consumer warp groups with work
        (pingpong only: its two consumer warp groups take alternate tiles)):
          outside the K loop    a*T + b*C (+ c*W)            then + d*T*[kt < S] (a K guard)
          K loop                a*T*kt + b*T + c*C           then a*T*min(kt, S) + b*T*(kt - S)+
        The first model that fits all shapes exactly is reported, with its rank and the residual
        degrees of freedom (shapes - rank). If none does, the fit on the full-tile shapes alone
        is tried (the partial-tile shape's residual is then reported).
  2. TileLang and Triton: "every key on the path from kernel entry to the first sink is nonzero":
     the blocks that dominate the block of the first async sink in program order (TMA, wgmma,
     tcgen05 issue) must have a nonzero block counter in every profile.
  3. Varying slots: every slot a profile lists as varying, with its key, MAP line, and class
     (mbarrier try_wait/retry, a loop exit or back edge, other), and the flow balance of the
     varying edge's source block. Then the gate: no output fence of any row of profiled-place.jsonl
     (shipped, at-use, kept and pinned fences included) sits on a varying slot of a profile it is
     scored under (dyncost.output_fences, profkeys.key_of_site / key_of_instr, as
     eval/p7_measured.py does). Every row's dyn_cost is recomputed on the way and must equal the
     stored one.
  4. Closed-form fits of dynamic cost (eval/dynamic.py section 6 prints them): for every kernel
     where the union-trained profiled cut differs from the static cut, per mode, the static and the
     profiled placement are each fitted exactly:
          persistent matmul     per tile = a + b * C/T          (raw = a*T + b*C)
          attention             per CTA  = a + b * N_CTX/64     (raw = a*C + b*C*N_CTX/64)
          Figure 2              per CTA-iteration = a + b * k/N (raw = a*N*ctas + b*k*ctas)
     and the break-even point where the two lines cross.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import pathlib
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"

# SMs of the profiling GPUs (H100 SXM, B200): a persistent GEMM launches min(tiles, SMs) CTAs
SMS = {"sm_90a": 132, "sm_100a": 148}
ASYNC_SINKS = ("tma_load", "tma_store", "tma_reduce", "bulk_s2s", "wgmma", "tcgen05_mma", "tcgen05_cp")
K_TILE = 64


# ---------------------------------------------------------------------------------- loading

@dataclass
class Kernel:
    """One profiled kernel file: the corpus module, a fence graph per entry, the map, the profiles."""
    key: str
    mod: object
    graphs: dict                      # entry -> FenceGraph
    cmap: object                      # profkeys.CounterMap
    profiles: list                    # profkeys.Profile, sorted by file name
    slots: dict = field(default_factory=dict)      # slot -> MAP counter dict

    @property
    def suite(self) -> str:
        return self.key.split("/")[0]

    def main_entry(self) -> str:
        """The entry that ran: the one with the most counted warp-executions (our GEMM driver's
        reference_gemm is never launched between a zero and a read)."""
        best, n = None, -1
        for e in self.graphs:
            tot = sum(sum(p.entry_counts(e).values()) for p in self.profiles)
            if tot > n:
                best, n = e, tot
        return best


def load_kernel(d: pathlib.Path, corpus: pathlib.Path) -> Kernel:
    from fencecut import graph
    from fencecut.classify import module_symbols
    from fencecut.profkeys import CounterMap, Profile
    from fencecut.ptx import parse
    key = f"{d.parent.name}/{d.name}"
    mod = parse((corpus / f"{key}.ptx").read_text())
    syms = module_symbols(mod)
    graphs = {f.name: graph.build_graph(mod, f, (set(syms[0]), set(syms[1]))) for f in mod.entries()}
    cmap = CounterMap.load(d / "MAP.json")
    profs = [Profile.load(p, cmap) for p in sorted(d.glob("*.json")) if p.name != "MAP.json"]
    return Kernel(key, mod, graphs, cmap, profs, {c["i"]: c for c in cmap.raw["counters"]})


def load_kernels(root: pathlib.Path, corpus: pathlib.Path) -> dict:
    out = {}
    for d in sorted(x for x in root.glob("*/*") if (x / "MAP.json").exists()):
        key = f"{d.parent.name}/{d.name}"
        if not (corpus / f"{key}.ptx").exists():
            continue
        out[key] = load_kernel(d, corpus)
    return out


# ---------------------------------------------------------------------------------- exact algebra

def lstsq(X: list[list], y: list) -> tuple[list[Fraction], int, list[Fraction]]:
    """Least squares over the rationals: (coefficients, rank of X, residuals y - X b). The normal
    equations are solved by Gauss-Jordan; a column that is not a pivot gets coefficient 0. An exact
    fit has every residual 0."""
    n = len(X)
    m = len(X[0]) if X else 0
    A = [[sum(Fraction(X[r][i]) * X[r][j] for r in range(n)) for j in range(m)]
         + [sum(Fraction(X[r][i]) * y[r] for r in range(n))] for i in range(m)]
    piv, r = [], 0
    for c in range(m):
        p = next((i for i in range(r, m) if A[i][c] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        inv = 1 / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
    coef = [Fraction(0)] * m
    for i, c in enumerate(piv):
        coef[c] = A[i][m]
    res = [Fraction(y[i]) - sum(Fraction(X[i][j]) * coef[j] for j in range(m)) for i in range(n)]
    return coef, len(piv), res


def frac_str(x) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


# ---------------------------------------------------------------------------------- CTAs, loops, classes

def warps_per_cta(fg) -> int | None:
    from fencecut.guards import ntid_of
    nt = ntid_of(fg.module, fg.func)
    return None if nt is None else -(-nt // 32)


def ctas_of(fg, counts: dict) -> dict:
    """C = the entry block's counter / warps per CTA (.reqntid/.maxntid): at kernel entry every
    warp of every CTA runs block 0 as one group, so it counts warps x CTAs."""
    w = warps_per_cta(fg)
    b0 = counts.get(("block", 0))
    if w is None or b0 is None:
        return {"C": None, "warps": w, "entry_count": b0, "exact": False}
    return {"C": b0 // w, "warps": w, "entry_count": b0, "exact": b0 % w == 0}


def kloop_blocks(cfg) -> set[int]:
    """Blocks of a K loop: a non-spin loop nested in a non-spin loop (the tile loop)."""
    out = set()
    for L in cfg.loops:
        if L.spin or L.parent is None or cfg.loops[L.parent].spin:
            continue
        out |= set(L.blocks)
    return out


def kloops(cfg) -> list:
    return [L for L in cfg.loops if not L.spin and L.parent is not None and not cfg.loops[L.parent].spin]


def edge_dst(cfg, b: int, i: int) -> int:
    return cfg.blocks[b].succ[i].dst


def in_kloop(cfg, key: tuple) -> bool:
    """A block or run key inside a K loop, or an edge key whose both ends are in one K loop."""
    if key[0] in ("block", "run"):
        return any(key[1] in L.blocks for L in kloops(cfg))
    b, dst = key[1], edge_dst(cfg, key[1], key[2])
    return any(b in L.blocks and dst in L.blocks for L in kloops(cfg))


def _spin(cfg, b: int) -> bool:
    return b >= 0 and cfg.blocks[b].spin


def _leads_to_spin(cfg, b: int) -> bool:
    """b is a spin block, or a successor is."""
    return _spin(cfg, b) or any(_spin(cfg, s.dst) for s in cfg.blocks[b].succ)


def _spin_exits(cfg, h: int) -> set[int]:
    """Blocks outside the spin loop of spin block h that the loop exits to."""
    L = next((L for L in cfg.loops if L.spin and h in L.blocks), None)
    if L is None:
        return set()
    return {s.dst for b in L.blocks for s in cfg.blocks[b].succ if s.dst not in L.blocks}


def retry_block(cfg, b: int) -> bool:
    """b enters a spin loop and is skipped by a predecessor's branch to where that loop exits: the
    retry path of CUTLASS's two-step wait (try_wait probe; only when not ready, the blocking loop)."""
    if b < 0 or cfg.blocks[b].spin:
        return False
    exits = set()
    for s in cfg.blocks[b].succ:
        if _spin(cfg, s.dst):
            exits |= _spin_exits(cfg, s.dst)
    if not exits:
        return False
    return any(any(t.dst in exits for t in cfg.blocks[p].succ) for p in cfg.blocks[b].pred)


def classify_key(cfg, key: tuple) -> dict:
    """What a counter key is:
      'mbarrier try_wait/retry'   an edge out of a spin block, a retry block (retry_block: entered
                                  only when the probe found the barrier not ready), or either edge
                                  of the probe's branch (a block with a spin or retry successor)
      '<tile-loop|K-loop> <exit|back> edge'   an edge leaving a non-spin loop or returning to its
                                  head ('tile-loop' for a top-level loop, 'K-loop' for a nested one)
      'other'"""
    b = key[1]
    if key[0] == "edge":
        dst = edge_dst(cfg, b, key[2])
        if _spin(cfg, b) or any(_spin(cfg, s.dst) or retry_block(cfg, s.dst) for s in cfg.blocks[b].succ):
            return {"class": "mbarrier try_wait/retry"}
        for L in sorted((L for L in cfg.loops if not L.spin and b in L.blocks), key=lambda L: -L.depth):
            kind = "tile-loop" if L.parent is None else "K-loop"
            if dst not in L.blocks:
                return {"class": f"{kind} exit edge", "loop": L.id}
            if dst in L.entries:
                return {"class": f"{kind} back edge", "loop": L.id}
        return {"class": "other"}
    if retry_block(cfg, b):
        return {"class": "mbarrier try_wait/retry"}
    return {"class": "other"}


def out_flow(cfg, counts: dict, b: int) -> int | None:
    """Sum of the counts of block b's outgoing edges, each read from its edge counter, or from the
    destination's block counter when b is its only predecessor; None if one is unknown."""
    total = 0
    for i, s in enumerate(cfg.blocks[b].succ):
        k = ("edge", b, i)
        if k in counts:
            total += counts[k]
        elif s.dst >= 0 and cfg.blocks[s.dst].pred == [b] and ("block", s.dst) in counts:
            total += counts[("block", s.dst)]
        else:
            return None
    return total


# ---------------------------------------------------------------------------------- 1. rule 3 (GEMMs)

def gemm_shape(prof) -> dict:
    a = (prof.raw.get("shape") or {}).get("args") or {}
    m, n, k = a.get("m"), a.get("n"), a.get("k")
    if None in (m, n, k):
        m, n, k = (int(x) for x in prof.shape.split("x"))
    # every tile of the five GEMMs (M and N <= 256) divides 256: a shape is full-tile when M and N
    # are multiples of 256 and K of the 64-wide k-tile (2000x3992x1048 is the partial one)
    return {"m": m, "n": n, "k": k, "kt": -(-k // K_TILE), "full": m % 256 == 0 and n % 256 == 0
            and k % K_TILE == 0}


def stages_of(fg) -> int | None:
    """Pipeline stages: the mainloop policy's first template argument (MainloopSm90TmaGmma...<6,...>,
    MainloopSm100TmaUmma...<8,...>), from the mangled entry name."""
    m = re.search(r"Mainloop\w*?ILi(\d+)E", fg.func.name)
    return int(m.group(1)) if m else None


def requested_terms(region: str, v: dict) -> list[tuple[str, int]]:
    """The models the task names: a*T + b*C outside the K loop, a*T*kt + b*T + c*C inside."""
    T, C, kt = v["T"], v["C"], v["kt"]
    if region == "outside":
        return [("T", T), ("C", C)]
    return [("T*kt", T * kt), ("T", T), ("C", C)]


def dictionary(region: str, v: dict) -> list[tuple[str, int]]:
    """Candidate terms with a structural reason (module docstring, 1b). Outside the K loop: per tile
    (T), per CTA (C), per busy consumer warp group (W, pingpong), the K guard G = [kt < S] (a branch
    on the k-tile count against the stage count: skip the mainloop, or the pipeline index does not
    wrap) and the raster order R = [N > M] (the persistent tile scheduler's heuristic picks the
    raster direction from the problem shape), each per tile or per CTA. In the K loop: per-tile trip
    counts kt, (kt-1)+ (first k-tile peeled), (kt-2)+ (its back edge), min(kt, S) (pipeline fill),
    (kt-S)+ and (kt-S-1)+ (steady state and its back edge), plus T and C."""
    T, C, kt, S, W, R = v["T"], v["C"], v["kt"], v["S"], v.get("W"), v["R"]
    G = int(kt < S) if S is not None else 0
    if region == "outside":
        out = [("T", T), ("C", C)] + ([("W", W)] if W is not None else [])
        return out + [("T*G", T * G), ("C*G", C * G), ("T*R", T * R), ("C*R", C * R)]
    out = [("T*kt", T * kt), ("T*(kt-1)+", T * max(kt - 1, 0)), ("T*(kt-2)+", T * max(kt - 2, 0))]
    if S is not None:
        out += [("T*min(kt,S)", T * min(kt, S)), ("T*(kt-S)+", T * max(kt - S, 0)),
                ("T*(kt-S-1)+", T * max(kt - S - 1, 0))]
    return out + [("T", T), ("C", C)]


def fit_terms(terms_of, shapes: list[dict], ys: list[int], pick=None) -> dict:
    """Exact rational fit of ys on the terms terms_of(v) (optionally only the indices in `pick`)."""
    allterms = [terms_of(v) for v in shapes]
    idx = list(range(len(allterms[0]))) if pick is None else list(pick)
    X = [[row[j][1] for j in idx] for row in allterms]
    names = [allterms[0][j][0] for j in idx]
    coef, rank, res = lstsq(X, ys)
    den = shapes[0].get("cluster", 1)
    lone = [names[j] for j in range(len(names))
            if sum(1 for row in X if row[j]) == 1 and coef[j] != 0]
    return {"terms": names, "coef": [frac_str(c) for c in coef],
            "integer": all((c * den).denominator == 1 for c in coef), "rank": rank,
            "dof": len(shapes) - rank, "exact": all(r == 0 for r in res),
            "residuals": [frac_str(r) for r in res], "lone_terms": lone}


def smallest_fit(region: str, shapes: list[dict], ys: list[int], max_terms: int = 3) -> dict | None:
    """The smallest subset of dictionary(region) that fits exactly with integer coefficients and
    leaves at least one residual degree of freedom (ties: dictionary order). All-zero keys: the
    empty model. 'Integer' means a multiple of 1/cluster: in a 2-CTA cluster (cta_group::2) one
    CTA of the pair issues for both, so a key can run once per pair (T/2, C/2)."""
    from itertools import combinations
    if all(y == 0 for y in ys):
        return {"terms": [], "coef": [], "integer": True, "rank": 0, "dof": len(shapes), "exact": True,
                "residuals": ["0"] * len(ys), "lone_terms": [],
                "size": 0}
    n = len(dictionary(region, shapes[0]))
    for size in range(1, max_terms + 1):
        for pick in combinations(range(n), size):
            f = fit_terms(lambda v: dictionary(region, v), shapes, ys, pick)
            if f["exact"] and f["integer"] and f["rank"] == size and f["dof"] >= 1 and all(
                    c != "0" for c in f["coef"]):
                return {**f, "size": size}
    return None


def model_text(fit: dict) -> str:
    parts = [f"{c}·{t}" for c, t in zip(fit["coef"], fit["terms"]) if c != "0"]
    return (" + ".join(parts) if parts else "0").replace("+ -", "− ")


def gemm_vars(kern: Kernel, entry: str) -> list[dict]:
    fg = kern.graphs[entry]
    pingpong = "Pingpong" in entry
    S = stages_of(fg)
    shapes = []
    for p in kern.profiles:
        counts = p.entry_counts(entry)
        c = ctas_of(fg, counts)
        g = gemm_shape(p)
        v = {"shape": p.shape, "T": p.tiles, "C": c["C"], "kt": g["kt"], "S": S, "full": g["full"],
             "cluster": int(((p.raw.get("shape") or {}).get("args") or {}).get("cluster_m") or 1),
             "R": int(g["n"] > g["m"]), "G": int(S is not None and g["kt"] < S),
             "entry_count": c["entry_count"], "warps": c["warps"], "C_exact": c["exact"],
             "varying": set(p.raw.get("varying") or ())}
        if pingpong:
            v["W"] = min(v["T"], 2 * v["C"])
        sms = SMS.get(p.raw.get("arch"))
        v["SMs"] = sms
        v["C_is_min_T_SMs"] = None if sms is None else v["C"] == min(v["T"], sms)
        shapes.append(v)
    return shapes


def rule3_gemm(kern: Kernel) -> dict:
    entry = kern.main_entry()
    fg = kern.graphs[entry]
    cfg = fg.cfg
    shapes = gemm_vars(kern, entry)
    slot_of = kern.cmap.by_entry.get(entry, {})
    counts = [p.entry_counts(entry) for p in kern.profiles]
    full = [i for i, v in enumerate(shapes) if v["full"]]
    keys = []
    for key in sorted(slot_of, key=lambda k: (k[1], k[0], k[2:])):
        slot = slot_of[key]
        ys = [c[key] for c in counts]
        region = "kloop" if in_kloop(cfg, key) else "outside"
        cls = classify_key(cfg, key)["class"]
        varying = [shapes[i]["shape"] for i in range(len(shapes)) if slot in shapes[i]["varying"]]
        # (a) as written
        if region == "outside":
            per = [Fraction(ys[i], shapes[i]["T"]) for i in full]
        else:
            per = [Fraction(ys[i], shapes[i]["T"] * shapes[i]["kt"]) for i in full]
        as_written = len(set(per)) <= 1
        # (b) the requested model, then the smallest structural model, then full-tile shapes only
        req = fit_terms(lambda v: requested_terms(region, v), shapes, ys)
        small = smallest_fit(region, shapes, ys)
        full_only = None
        if small is None and len(full) < len(shapes):
            f = smallest_fit(region, [shapes[i] for i in full], [ys[i] for i in full])
            if f is not None:
                coef = [Fraction(c) for c in f["coef"]]
                rest = {}
                for i in range(len(shapes)):
                    if i in full:
                        continue
                    d = dict(dictionary(region, shapes[i]))
                    rest[shapes[i]["shape"]] = frac_str(ys[i] - sum(c * d[t] for c, t in zip(coef, f["terms"])))
                full_only = {**f, "partial_residual": rest}
        line = kern.slots[slot].get("line")
        blk = cfg.blocks[key[1]]
        keys.append({"slot": slot, "key": list(key), "line": line,
                     "corpus_line": cfg.instrs[blk.first].line, "region": region, "class": cls,
                     "counts": ys, "varying": varying, "as_written_ok": as_written,
                     "per_unit": [frac_str(x) for x in per], "requested": req,
                     "requested_ok": req["exact"], "fit": small, "fit_full_only": full_only})
    nonvar = [k for k in keys if not k["varying"]]
    fails = [k for k in nonvar if not k["as_written_ok"]]
    return {
        "entry": entry, "pingpong": "W" in shapes[0], "stages": shapes[0]["S"],
        "shapes": [{k: (sorted(v) if isinstance(v, set) else v) for k, v in s.items()} for s in shapes],
        "kloops": [{"id": L.id, "blocks": sorted(L.blocks), "parent": L.parent} for L in kloops(cfg)],
        "keys": keys,
        "as_written": {"ok": not fails, "keys": len(keys), "varying_keys": len(keys) - len(nonvar),
                       "fail": len(fails), "fail_outside": sum(k["region"] == "outside" for k in fails),
                       "fail_kloop": sum(k["region"] == "kloop" for k in fails),
                       "fail_varying": sum(1 for k in keys if k["varying"] and not k["as_written_ok"]),
                       "failing": [k["slot"] for k in fails],
                       "causes": as_written_causes(fails, shapes)},
        "structural": _structural_summary(keys),
    }


def as_written_causes(fails: list[dict], shapes: list[dict]) -> dict:
    """Why each failing key fails, from its smallest structural fit: a per-CTA term (C or W), a K
    guard (G), the raster order (R), a K-loop trip count that is not kt, or no structural fit."""
    out: dict = {}
    for k in fails:
        f = k["fit"] or k["fit_full_only"]
        if f is None:
            why = ["mbarrier retry path, no fit" if k["class"] == "mbarrier try_wait/retry"
                   else "no structural fit"]
        else:
            t = f["terms"]
            why = []
            if any(x in ("C", "W") or x.startswith("C*") for x in t):
                why.append("per-CTA term")
            if any(x.endswith("*G") for x in t):
                why.append("K guard")
            if any(x.endswith("*R") for x in t):
                why.append("raster order")
            if k["region"] == "kloop" and any(x not in ("T*kt", "C") for x in t):
                why.append("K-loop trip count not kt")
            if k["fit"] is None:
                why.append("partial-tile shape differs")
            if not why:
                why.append("other")
        for w in why:
            out[w] = out.get(w, 0) + 1
    return out


CAUSES = ["per-CTA term", "K guard", "raster order", "K-loop trip count not kt",
          "partial-tile shape differs", "mbarrier retry path, no fit", "no structural fit", "other"]


def _structural_summary(keys: list[dict]) -> dict:
    """Counts over a kernel's keys: requested model exact; smallest structural fit by size, by
    residual dof and by the terms it needs; full-tile-only fits; keys with no fit."""
    out = {"keys": len(keys), "requested_exact": 0, "requested_integer": 0, "fit": 0, "by_size": {},
           "by_dof": {}, "needs": {}, "lone": [], "full_only": [], "unfit_varying": [], "unfit_retry": [], "unfit": [],
           "fit_varying": [], "nonvarying": sum(1 for k in keys if not k["varying"])}
    for k in keys:
        r = k["requested"]
        if r["exact"]:
            out["requested_exact"] += 1
            out["requested_integer"] += r["integer"]
        f = k["fit"]
        if k["varying"]:
            out["fit_varying" if f is not None else "unfit_varying"].append(k["slot"])
            continue
        if f is not None:
            out["fit"] += 1
            out["by_size"][str(f["size"])] = out["by_size"].get(str(f["size"]), 0) + 1
            out["by_dof"][str(f["dof"])] = out["by_dof"].get(str(f["dof"]), 0) + 1
            for t in f["terms"]:
                out["needs"][t] = out["needs"].get(t, 0) + 1
            if f["lone_terms"]:
                out["lone"].append(k["slot"])
        elif k["fit_full_only"] is not None:
            out["full_only"].append(k["slot"])
        elif k["class"] == "mbarrier try_wait/retry":
            out["unfit_retry"].append(k["slot"])
        else:
            out["unfit"].append(k["slot"])
    return out


# ---------------------------------------------------------------------------------- 2. path to the first sink

def first_sinks(cfg, sinks) -> dict[int, object]:
    """Block -> its first async sink, for every block holding one that a path from the entry
    reaches without passing another such block (the sinks a CTA can meet first)."""
    first: dict[int, object] = {}
    for s in sinks:
        b = cfg.block_of[s.instr]
        if b not in first or s.instr < first[b].instr:
            first[b] = s
    seen, stack, out = set(), [0], {}
    while stack:
        b = stack.pop()
        if b in seen:
            continue
        seen.add(b)
        if b in first:
            out[b] = first[b]
            continue
        stack += [x.dst for x in cfg.blocks[b].succ if x.dst >= 0]
    return out


def dominator_chain(cfg, b: int) -> list[int]:
    idom = cfg.idom()
    chain = [b]
    while chain[-1] != 0:
        chain.append(idom[chain[-1]])
    return chain[::-1]


def first_sink_path(kern: Kernel) -> dict:
    """Per entry with an async sink (TMA, wgmma, tcgen05 issue): the first sinks (first_sinks), and
    for each the blocks that dominate its block. Rule: in every profile at least one first sink
    ran (its block counter, else its guarded run's, is nonzero), and for every first sink that ran,
    every dominating block with a block counter is nonzero. (Every path to the sink passes those
    blocks, so a zero there with the sink run is a counter fault.) A first sink that never ran
    (Triton's K = 0 epilogue store, say) is listed, not failed. Also reported: the program-order
    first sink."""
    out = {}
    for entry, fg in kern.graphs.items():
        sinks = [s for s in fg.sinks if s.kind in ASYNC_SINKS]
        if not sinks:
            continue
        cfg = fg.cfg
        slot_of = kern.cmap.by_entry.get(entry, {})
        po = min(sinks, key=lambda s: s.instr)
        heads = first_sinks(cfg, sinks)
        per_sink = {}
        for sb, s0 in sorted(heads.items()):
            chain = dominator_chain(cfg, sb)
            run_key = next((k for k in slot_of if k[0] == "run" and k[1] == sb and k[2] <= s0.instr
                            and k[2] == max((r[2] for r in slot_of if r[0] == "run" and r[1] == sb
                                             and r[2] <= s0.instr), default=None)), None)
            per_sink[sb] = {"instr": s0.instr, "kind": s0.kind, "block": sb, "line": cfg.instrs[s0.instr].line,
                            "dominators": chain,
                            "checked": [["block", b] for b in chain if ("block", b) in slot_of],
                            "unchecked": [b for b in chain if ("block", b) not in slot_of],
                            "ran_key": ["block", sb] if ("block", sb) in slot_of else
                            (list(run_key) if run_key else None)}
        per = {}
        for p in kern.profiles:
            c = p.entry_counts(entry)
            ran, zero, never = [], [], []
            for sb, v in per_sink.items():
                rk = v["ran_key"]
                n = None if rk is None else c[tuple(rk)]
                if n == 0:
                    never.append(sb)
                    continue
                ran.append(sb)
                zero += [k for k in v["checked"] if c[tuple(k)] == 0]
            per[p.shape] = {"ran": ran, "never_ran": never, "zero": zero,
                            "ok": bool(ran) and not zero}
        out[entry] = {"program_order_first": {"instr": po.instr, "kind": po.kind,
                                              "block": cfg.block_of[po.instr], "line": cfg.instrs[po.instr].line},
                      "first_sinks": per_sink, "profiles": per,
                      "ok": all(v["ok"] for v in per.values())}
    return out


# ---------------------------------------------------------------------------------- 3. varying slots and the gate

def varying_table(kern: Kernel) -> list[dict]:
    rows = []
    for p in kern.profiles:
        for slot in p.raw.get("varying") or ():
            c = kern.slots[slot]
            entry, key = c["entry"], tuple(c["key"])
            fg = kern.graphs[entry]
            cfg = fg.cfg
            counts = p.entry_counts(entry)
            info = classify_key(cfg, key)
            row = {"kernel": kern.key, "shape": p.shape, "slot": slot, "entry": entry, "key": list(key),
                   "line": c.get("line"), "corpus_line": cfg.instrs[cfg.blocks[key[1]].first].line,
                   "count": counts[key], **info}
            if key[0] == "edge":
                b = key[1]
                bc = counts.get(("block", b))
                flow = out_flow(cfg, counts, b)
                ctas = ctas_of(kern.graphs[entry], counts)["C"]
                row["balance"] = {"block": b, "block_count": bc, "out_flow": flow,
                                  "deficit": None if (bc is None or flow is None) else bc - flow,
                                  "C": ctas, "T": p.tiles}
            rows.append(row)
    return rows


_SITE_RE = re.compile(r"^(Before|After|Split|FallInto)\(")


def parse_site(text: str):
    """A sites.Site from its repr in profiled-place.jsonl ("Before(guard=None, stmt=1933)", ...), through
    ast (literals only)."""
    from fencecut import sites
    node = ast.parse(text, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or \
            node.func.id not in ("Before", "After", "Split", "FallInto") or node.args:
        raise ValueError(f"not a site: {text!r}")
    kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    if kw.get("guard") is not None:
        kw["guard"] = tuple(kw["guard"])
    return getattr(sites, node.func.id)(**kw)


def row_result(row: dict):
    """The EntryResult fields dyncost.output_fences reads, from a row (None for shipped)."""
    if row.get("operation") == "shipped":
        return None
    return SimpleNamespace(operation=row["operation"], added=[parse_site(s) for s in row.get("added") or ()],
                           kept=list(row.get("kept") or ()), removed=list(row.get("removed") or ()),
                           split=list(row.get("split") or ()))


def row_fence_keys(fg, row: dict) -> list[tuple[str, object, tuple]]:
    """(part, fence, counter key) of every proxy fence of a row's output."""
    from fencecut import dyncost
    from fencecut.profkeys import key_of_instr, key_of_site
    fences = dyncost.output_fences(fg, row_result(row))
    out = []
    for part in dyncost.PARTS:
        for x in fences[part]:
            out.append((part, x, key_of_site(fg, x) if part == "added" else key_of_instr(fg, x)))
    return out


def varying_gate(rows: list[dict], kernels: dict) -> dict:
    """No output fence of any row sits on a varying slot of a profile it is scored under; every
    row's dyn_cost recomputed from its fences equals the stored one."""
    from fencecut.dyncost import shape_names
    hits, mismatch, checked, skipped = [], [], 0, []
    for i, r in enumerate(rows):
        if r.get("error") or not r.get("dyn_cost") or not r.get("entry"):
            continue
        kern = kernels.get(r.get("key"))
        if kern is None or r["entry"] not in kern.graphs:
            skipped.append(i)
            continue
        fg = kern.graphs[r["entry"]]
        fk = row_fence_keys(fg, r)
        slot_of = kern.cmap.by_entry.get(r["entry"], {})
        checked += 1
        names = dict(zip(shape_names(kern.profiles), kern.profiles))
        for shape, d in r["dyn_cost"].items():
            prof = names.get(shape)
            if prof is None:
                skipped.append(i)
                continue
            counts = prof.entry_counts(r["entry"])
            raw = sum(counts[k] for _, _, k in fk)
            if raw != d["raw"]:
                mismatch.append({"row": i, "key": r["key"], "shape": shape, "stored": d["raw"], "recomputed": raw})
            var = set(prof.raw.get("varying") or ())
            for part, x, k in fk:
                if slot_of.get(k) in var:
                    hits.append({"row": i, "kernel": r["key"], "entry": r["entry"], "operation": r["operation"],
                                 "mode": r["mode"], "train": r.get("train"), "shape": shape, "part": part,
                                 "fence": repr(x), "key": list(k), "slot": slot_of[k]})
    return {"rows_checked": checked, "hits": hits, "ok": not hits, "dyn_cost_mismatch": mismatch,
            "skipped_rows": sorted(set(skipped))}


TIMING_CLASSES = ("mbarrier try_wait/retry", "tile-loop exit edge")


def class_gate(rows: list[dict], kernels: dict) -> dict:
    """The varying lists are a lower bound (a slot can repeat in 2-4 launches and vary later), so
    gate by class too: no output fence of any row of the five GEMMs sits on a barrier-wait probe/
    retry key or a tile-loop exit edge, listed as varying or not. Also lists the nonzero keys of
    those classes that no profile lists as varying."""
    hits, n, per_kernel, unlisted = [], 0, {}, []
    for key, kern in kernels.items():
        if kern.suite != "cutlass":
            continue
        entry = kern.main_entry()
        cfg = kern.graphs[entry].cfg
        listed = set().union(*(set(p.raw.get("varying") or ()) for p in kern.profiles))
        for k, slot in sorted(kern.cmap.by_entry.get(entry, {}).items(), key=lambda x: x[1]):
            if classify_key(cfg, k)["class"] in TIMING_CLASSES and slot not in listed and any(
                    p.entry_counts(entry)[k] for p in kern.profiles):
                unlisted.append({"kernel": key, "slot": slot, "key": list(k),
                                 "class": classify_key(cfg, k)["class"]})
    for i, r in enumerate(rows):
        kern = kernels.get(r.get("key"))
        if kern is None or kern.suite != "cutlass" or r.get("error") or not r.get("dyn_cost") \
                or r.get("entry") not in kern.graphs:
            continue
        fg = kern.graphs[r["entry"]]
        slot_of = kern.cmap.by_entry.get(r["entry"], {})
        for part, x, k in row_fence_keys(fg, r):
            n += 1
            per_kernel[r["key"]] = per_kernel.get(r["key"], 0) + 1
            c = classify_key(fg.cfg, k)["class"]
            if c in TIMING_CLASSES:
                hits.append({"row": i, "kernel": r["key"], "operation": r["operation"], "mode": r["mode"],
                             "train": r.get("train"), "part": part, "key": list(k),
                             "slot": slot_of.get(k), "class": c})
    return {"fences_checked": n, "per_kernel": per_kernel, "hits": hits, "ok": not hits,
            "unlisted_timing_keys": unlisted}


def out_of_sample(rule3: dict, kernels: dict, fu_root: pathlib.Path) -> dict:
    """The structural models fitted on round 1, evaluated at the follow-up's profiling-copy shapes
    (results/p7-fu/cutlass/<name>.prof, same MAP): an out-of-sample test of the rule-3 models."""
    from fencecut.profkeys import Profile
    out = {}
    for key, r3 in rule3.items():
        kern = kernels[key]
        d = fu_root / key.split("/")[0] / (key.split("/")[1] + ".prof")
        if not (d / "MAP.json").exists():
            continue
        import hashlib
        if hashlib.sha256((d / "MAP.json").read_bytes()).hexdigest() != kern.cmap.sha256:
            continue   # not the same map: the models' keys would not line up
        profs = [Profile.load(q, kern.cmap) for q in sorted(d.glob("*.json")) if q.name != "MAP.json"]
        fu = Kernel(key, kern.mod, kern.graphs, kern.cmap, profs, kern.slots)
        entry = r3["entry"]
        shapes = gemm_vars(fu, entry)
        res = []
        for v, prof in zip(shapes, profs):
            counts = prof.entry_counts(entry)
            exact, miss = 0, []
            for k in r3["keys"]:
                if k["varying"] or not k["fit"]:
                    continue
                key_t = tuple(k["key"])
                terms = dict(dictionary(k["region"], v))
                pred = sum(Fraction(c) * terms[tm] for c, tm in zip(k["fit"]["coef"], k["fit"]["terms"]))
                got = counts[key_t]
                if pred == got:
                    exact += 1
                else:
                    miss.append({"slot": k["slot"], "key": k["key"], "model": model_text(k["fit"]),
                                 "predicted": frac_str(pred), "measured": got,
                                 "varying_here": k["slot"] in v["varying"]})
            res.append({"shape": v["shape"], "T": v["T"], "C": v["C"], "kt": v["kt"], "exact": exact,
                        "of": exact + len(miss), "misses": miss})
        out[key] = res
    return out


def varies_cells(gate: dict, rows: list[dict]) -> set[tuple[int, str]]:
    """(row index, shape) of every dyn_cost that uses a varying slot."""
    return {(h["row"], h["shape"]) for h in gate["hits"]}


# ---------------------------------------------------------------------------------- 4. closed-form fits

def family(kernel: str) -> str:
    if "fig2" in kernel:
        return "fig2"
    if "attn" in kernel:
        return "attention"
    return "persistent"


# per family: the unit of cost, and the candidate forms (name, regressor, the raw-count columns of
# one shape's variables). Persistent matmuls: per output tile, regressor C/T (the per-CTA share) or
# kt = ceil(K/64) (a fence in the K loop); attention: per CTA (one CTA per output tile, no
# persistence: C = T), regressor N_CTX/64 (KV blocks per CTA); Figure 2: per CTA, a + b*k + c*N.
FORMS = {
    "persistent": ("per tile", [
        ("a + b·C/T", "C/T", lambda v: [("a", v["T"]), ("b", v["C"])]),
        ("a + b·kt", "kt", lambda v: [("a", v["T"]), ("b", v["T"] * v["kt"])])]),
    "attention": ("per CTA", [
        ("a + b·N_CTX/64", "N_CTX/64", lambda v: [("a", v["C"]), ("b", v["C"] * v["n"])])]),
    "fig2": ("per CTA", [
        ("a + b·k + c·N", "k", lambda v: [("a", v["C"]), ("b", v["C"] * v["k"]), ("c", v["C"] * v["N"])])]),
}


def shape_vars(kern: Kernel) -> dict:
    """shape -> the variables the forms read: T, C (entry block / warps), kt, n = N_CTX/64, k, N."""
    entry = kern.main_entry()
    fg = kern.graphs[entry]
    out = {}
    for p in kern.profiles:
        a = (p.raw.get("shape") or {}).get("args") or {}
        c = ctas_of(fg, p.entry_counts(entry))["C"]
        K = a.get("K", a.get("k"))
        out[p.shape] = {"T": p.tiles, "C": a.get("ctas", c), "C_entry": c,
                        "kt": None if K is None else -(-int(K) // K_TILE),
                        "n": None if a.get("N_CTX") is None else Fraction(int(a["N_CTX"]), 64),
                        "k": a.get("rare", a.get("k")), "N": a.get("iterations")}
    return out


def fit_form(fam: str, form: int, pts: list[tuple[str, dict, int]]) -> dict:
    """Exact fit of one form over (shape, variables, raw count) points."""
    unit, forms = FORMS[fam]
    name, reg, cols = forms[form]
    X = [[x for _, x in cols(v)] for _, v, _ in pts]
    terms = [t for t, _ in cols(pts[0][1])]
    coef, rank, res = lstsq(X, [raw for *_, raw in pts])
    per = {s: frac_str(Fraction(raw, v["C"] if unit == "per CTA" else v["T"])) for s, v, raw in pts}
    return {"form": name, "regressor": reg, "unit": unit, "coef": dict(zip(terms, map(frac_str, coef))),
            "rank": rank, "dof": len(pts) - rank, "exact": all(r == 0 for r in res),
            "residuals": {s: frac_str(r) for (s, _, _), r in zip(pts, res)}, "per_unit": per,
            "distinct_regressor": len({_regval(fam, reg, v) for _, v, _ in pts})}


def _regval(fam: str, reg: str, v: dict):
    return {"C/T": lambda: Fraction(v["C"], v["T"]), "kt": lambda: v["kt"],
            "N_CTX/64": lambda: v["n"], "k": lambda: v["k"]}[reg]()


def best_form(fam: str, pts) -> dict:
    """The first exact form (forms in order), else the first form with its residuals."""
    fits = [fit_form(fam, i, pts) for i in range(len(FORMS[fam][1]))]
    return next((f for f in fits if f["exact"]), fits[0])


def break_even(st: dict, pf: dict, fam: str, sv: dict) -> dict:
    """Where the static and the profiled forms cross, in the regressor they share (a constant form
    shares any regressor). Natural units: tiles per CTA (T/C), K = 64*kt, N_CTX, or k at N = 64."""
    if fam == "fig2":
        N = 64
        cs = {t: Fraction(x) for t, x in st["coef"].items()}
        cp = {t: Fraction(x) for t, x in pf["coef"].items()}
        a_s, b_s = cs["a"] + cs["c"] * N, cs["b"]
        a_p, b_p = cp["a"] + cp["c"] * N, cp["b"]
        reg = "k (at N = 64)"
    else:
        def ab(f):
            c = {t: Fraction(x) for t, x in f["coef"].items()}
            return c["a"], c["b"], f["regressor"]
        a_s, b_s, r_s = ab(st)
        a_p, b_p, r_p = ab(pf)
        if b_s and b_p and r_s != r_p:
            return {"x": None, "text": f"different regressors ({r_s} vs {r_p}): no single break-even"}
        reg = r_s if b_s else r_p
    if b_s == b_p:
        return {"x": None, "regressor": reg,
                "text": "parallel: " + ("profiled always cheaper" if a_p < a_s else
                                        "static always cheaper" if a_s < a_p else "identical")}
    x = (a_p - a_s) / (b_s - b_p)
    below = "profiled" if a_p + b_p * (x - 1) < a_s + b_s * (x - 1) else "static"
    above = "static" if below == "profiled" else "profiled"
    vals = sorted({_regval(fam, reg.split(" ")[0], v) for v in sv.values()} - {None})
    out = {"x": frac_str(x), "regressor": reg, "cheaper_below": below, "cheaper_above": above,
           "in_range": bool(vals) and vals[0] <= x <= vals[-1],
           "range": [frac_str(vals[0]), frac_str(vals[-1])] if vals else None}
    if reg == "C/T":
        if x <= 0:
            out["text"] = f"cross at C/T = {frac_str(x)} ≤ 0: {above} cheaper at every shape"
        else:
            out["natural"] = f"T/C = {frac_str(1 / x)}"
            out["text"] = (f"cross at C/T = {frac_str(x)}, i.e. T/C = {frac_str(1 / x)} tiles per CTA "
                           f"({float(1 / x):.4g}): {below} cheaper with more tiles per CTA, {above} with fewer")
    elif reg == "kt":
        out["natural"] = f"K = {frac_str(64 * x)}"
        out["text"] = (f"cross at kt = {frac_str(x)} (K = {frac_str(64 * x)}): {below} cheaper below, "
                       f"{above} above")
    elif reg == "N_CTX/64":
        out["natural"] = f"N_CTX = {frac_str(64 * x)}"
        out["text"] = (f"cross at N_CTX = {frac_str(64 * x)}" + (" (not a real shape)" if x <= 0 else "")
                       + f": {above} cheaper for every N_CTX > {max(0, float(64 * x)):.4g}")
    else:
        out["natural"] = f"k = {frac_str(x)} of N = 64"
        out["text"] = f"cross at k = {frac_str(x)} (N = 64): {below} cheaper below, {above} above"
    return out


def dynamic_fits(rows: list[dict], kernels: dict) -> dict:
    """kernel -> mode -> {"static", "profiled", "break_even"} for kernels whose union-trained profiled
    cut differs from the static cut in some mode (both modes are fitted). Raw counts are summed
    over a kernel's entries, as eval/dynamic.py does."""
    sys.path.insert(0, str(ROOT / "eval"))
    import dynamic as dyn
    data = dyn.collect(rows)
    out = {}
    for kernel, cols in sorted(data.items()):
        kern = kernels.get(kernel)
        if kern is None:
            continue
        same = {}
        for mode in ("relaxed", "strict"):
            st, pf = cols.get(f"static {mode}", {}), cols.get(f"profiled {mode}", {})
            if st and pf:
                s0 = next(iter(pf))
                if st.get(s0):
                    same[mode] = dyn.same_placement(st[s0]["rows"], pf[s0]["rows"])
        if all(same.values()):
            continue
        fam = family(kernel)
        sv = shape_vars(kern)
        res = {"family": fam, "unit": FORMS[fam][0],
               "shapes": {s: {k: (frac_str(x) if isinstance(x, Fraction) else x) for k, x in v.items()}
                          for s, v in sorted(sv.items())}}
        for mode in same:
            st, pf = cols[f"static {mode}"], cols[f"profiled {mode}"]
            m = {"same_as_static": same[mode]}
            pts = {}
            for name, col in (("static", st), ("profiled", pf)):
                pts[name] = [(s, sv[s], cell["raw"]) for s, cell in sorted(col.items()) if s in sv]
            # a form both placements fit exactly, else each its own
            common = next((i for i in range(len(FORMS[fam][1]))
                           if all(fit_form(fam, i, pts[n])["exact"] for n in pts)), None)
            for name, col in (("static", st), ("profiled", pf)):
                m[name] = fit_form(fam, common, pts[name]) if common is not None else best_form(fam, pts[name])
                m[name]["outputs"] = sorted({(r.get("saved") or "").rsplit("/", 1)[-1][:12]
                                             for c in col.values() for r in c["rows"] if r.get("saved")})
            if not m["same_as_static"]:
                m["break_even"] = break_even(m["static"], m["profiled"], fam, sv)
            res[mode] = m
        out[kernel] = res
    return out


def fits_markdown(fits: dict) -> str:
    """The closed-form fits as markdown (eval/dynamic.py section 6)."""
    o = ["Per kernel whose union-trained profiled cut differs from the static cut (section 3), "
         "both modes; exact rational fits of the raw counts (summed over entries). Persistent "
         "matmuls: per output tile, a + b·C/T (C = CTAs from the entry block, T = tiles), or "
         "a + b·kt (kt = ceil(K/64)) when C/T does not fit; attention: per CTA, a + b·N_CTX/64; "
         "Figure 2: per CTA, a + b·k + c·N. dof = shapes − rank. Break-even: where the static "
         "and profiled lines cross.\n\n"]
    lines = []
    for k, r in fits.items():
        for mode in ("relaxed", "strict"):
            m = r.get(mode)
            if m is None:
                continue
            for name in ("static", "profiled"):
                f = m[name]
                coef = ", ".join(f"{t} = {x}" for t, x in f["coef"].items())
                res = "exact" if f["exact"] else "residuals " + ", ".join(f"{s} {x}" for s, x in f["residuals"].items())
                lines.append([k, mode, "same" if m["same_as_static"] else "differs", name,
                              " ".join(f["outputs"]), f"{f['form']} {f['unit']}", coef, res,
                              f"{f['dof']} ({f['distinct_regressor']} distinct {f['regressor']})",
                              ", ".join(f"{s} {x}" for s, x in f["per_unit"].items())])
    o.append(_table(["kernel", "mode", "cut", "placement", "output", "form", "coefficients", "fit",
                     "dof", "measured per unit"], lines))
    o.append("\nBreak-even:\n\n")
    lines = []
    for k, r in fits.items():
        for mode in ("relaxed", "strict"):
            m = r.get(mode)
            if m is None or "break_even" not in m:
                continue
            be = m["break_even"]
            lines.append([k, mode, be.get("x"), be.get("regressor"), be.get("range") and "–".join(be["range"]),
                          be.get("in_range"), be["text"]])
    o.append(_table(["kernel", "mode", "crossing", "regressor", "profiled range", "inside the range",
                     "reading"], lines))
    return "".join(o)


# ---------------------------------------------------------------------------------- report

def analyse(profiles: pathlib.Path, rows_path: pathlib.Path, corpus: pathlib.Path) -> dict:
    sys.path.insert(0, str(ROOT / "eval"))
    import dynamic as dyn
    kernels = load_kernels(profiles, corpus)
    rows = dyn.load_rows(rows_path)
    out = {"rule3": {}, "first_sink": {}, "varying": [], "gate": None, "fits": None}
    for key, kern in kernels.items():
        if kern.suite == "cutlass":
            out["rule3"][key] = rule3_gemm(kern)
        if kern.suite in ("tilelang", "triton"):
            out["first_sink"][key] = first_sink_path(kern)
        out["varying"] += varying_table(kern)
    out["gate"] = varying_gate(rows, kernels)
    out["class_gate"] = class_gate(rows, kernels)
    out["out_of_sample"] = out_of_sample(out["rule3"], kernels, ROOT / "results/p7-fu")
    out["fits"] = dynamic_fits(rows, kernels)
    return out


def verdict_text(r: dict) -> str:
    """One paragraph per GEMM: the as-written verdict, how C was read, the K-loop keys' forms."""
    a, st = r["as_written"], r["structural"]
    sh = r["shapes"]
    cs = ", ".join(f"{s['entry_count']}/{s['warps']} = {s['C']}" for s in sh)
    cok = all(s["C_is_min_T_SMs"] for s in sh)
    groups: dict = {}
    for k in r["keys"]:
        if k["region"] != "kloop" or k["varying"] or not k["fit"] or not k["fit"]["terms"]:
            continue
        g = model_text(k["fit"])
        groups[g] = groups.get(g, 0) + 1
    kl = "; ".join(f"{g} ({n} key{'s' if n > 1 else ''})" for g, n in sorted(groups.items(), key=lambda x: -x[1]))
    causes = ", ".join(f"{c} {n}" for c, n in a["causes"].items())
    return (f"{'passes' if a['ok'] else 'FAILS'} as written: {a['fail']} of {a['keys'] - a['varying_keys']} "
            f"non-varying keys differ ({causes}). C = entry-block count / warps per CTA = {cs} "
            f"({'= min(T, ' + str(sh[0]['SMs']) + ' SMs) at every shape' if cok else 'NOT min(T, SMs)'}). "
            f"Nonzero K-loop keys fit: {kl or 'none'}. Structural fits: {st['fit']} of {st['nonvarying']} "
            f"non-varying keys"
            + (f"; no fit: {len(st['unfit_retry'])} retry-path keys {st['unfit_retry']}" if st["unfit_retry"] else "")
            + (f"; {len(st['unfit'])} other keys {st['unfit']}" if st["unfit"] else "") + ".")


def _short(e: str) -> str:
    return e if len(e) <= 24 else e[:21] + "..."


def _table(head, lines) -> str:
    o = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for ln in lines:
        o += "| " + " | ".join("—" if x is None else str(x) for x in ln) + " |\n"
    return o


def markdown(res: dict) -> str:
    o = ["# Profiled weights: counter checks (rule 3, first-sink path, varying slots)\n\n",
         "*Generated by `eval/p7_counters.py` from `results/p7-profiles/`, `results/profiled-place.jsonl` "
         "and the corpus PTX. Offline; exact integers and fractions. T = output tiles, C = CTAs "
         "(entry-block count / warps per CTA), kt = ceil(K/64), S = pipeline stages.*\n\n"]
    o.append("## 1. Rule 3 for the CUTLASS GEMMs\n\n")
    o.append("### 1a. As written (full-tile shapes; per tile outside the K loop, per tile and k-tile "
             "inside; varying slots counted apart)\n\n")
    lines = []
    for k, r in res["rule3"].items():
        a = r["as_written"]
        Cs = ", ".join(f"{s['shape']}: T {s['T']} C {s['C']}" for s in r["shapes"])
        lines.append([k, "pass" if a["ok"] else "FAIL", a["keys"], a["fail"], a["fail_outside"],
                      a["fail_kloop"], f"{a['varying_keys']} ({a['fail_varying']} differ)", Cs])
    o.append(_table(["kernel", "verdict", "keys", "fail", "outside K loop", "K loop", "varying keys",
                     "shapes (C from the entry block)"], lines))
    o.append("\nCauses of the failing (non-varying) keys, from each key's smallest structural fit "
             "(1b; a key can have several):\n\n")
    o.append(_table(["kernel"] + CAUSES, [[k] + [r["as_written"]["causes"].get(c, 0) for c in CAUSES]
                                          for k, r in res["rule3"].items()]))
    o.append("\nPer kernel:\n\n")
    for k, r in res["rule3"].items():
        o.append(f"- **{k}**: " + verdict_text(r) + "\n")
    o.append("\n### 1b. Structural models, exact fits per key\n\n")
    o.append("*Requested* model: a·T + b·C outside the K loop, a·T·kt + b·T + c·C in it (exact over the "
             "rationals; 4 shapes, so 2 and 1 residual dof). *Smallest structural fit*: the fewest terms "
             "from the dictionary (outside: T, C, W, T·G, C·G, T·R, C·R; K loop: T·kt, T·(kt−1)⁺, "
             "T·(kt−2)⁺, T·min(kt,S), T·(kt−S)⁺, T·(kt−S−1)⁺, T, C) that fit all shapes exactly with "
             "integer coefficients and leave ≥ 1 residual dof. G = [kt < S] is nonzero only at K = 64, "
             "so a G term fits that shape by itself; R = [N > M] separates {1024×2048, 2000×3992} from "
             "the square shapes. The search picks among many subsets, so a 1-term fit's 3 dof are "
             "worth less than 3 independent checks.\n\n")
    lines = []
    for k, r in res["rule3"].items():
        s = r["structural"]
        lines.append([k, s["keys"], f"{s['requested_exact']} ({s['requested_integer']} integer)",
                      f"{s['fit']} / {s['nonvarying']}",
                      ", ".join(f"{n}: {c}" for n, c in sorted(s["by_size"].items())),
                      ", ".join(f"{n}: {c}" for n, c in sorted(s["by_dof"].items())),
                      ", ".join(f"{t} {c}" for t, c in sorted(s["needs"].items(), key=lambda x: -x[1])),
                      len(s["lone"]), " ".join(map(str, s["full_only"])) or "—",
                      " ".join(map(str, s["unfit_retry"])) or "—", " ".join(map(str, s["unfit"])) or "—",
                      f"{len(s['fit_varying'])} fit, {len(s['unfit_varying'])} not: "
                      + " ".join(map(str, s["fit_varying"] + s["unfit_varying"]))])
    o.append(_table(["kernel", "keys", "requested model exact (all keys)",
                     "smallest fit exact / non-varying keys", "by number of terms",
                     "by residual dof", "terms used (keys)", "uses a one-shape term",
                     "fit on full-tile shapes only (slots)", "no fit, retry path (slots)",
                     "no fit, other (slots)", "varying keys (first launch)"], lines))
    for k, r in res["rule3"].items():
        o.append(f"\n**{k}** (entry block / {r['shapes'][0]['warps']} warps = C; stages S = {r['stages']}; "
                 "K loops: " + "; ".join(f"loop {L['id']} blocks {L['blocks'][0]}–{L['blocks'][-1]}"
                                         for L in r["kloops"]) + ")\n\n")
        lines = []
        for x in r["keys"]:
            f = x["fit"]
            if f is not None:
                how = f"{model_text(f)} (dof {f['dof']}" + \
                      (f"; {', '.join(f['lone_terms'])} on one shape" if f["lone_terms"] else "") + ")"
            elif x["fit_full_only"]:
                g = x["fit_full_only"]
                how = (f"full-tile shapes only: {model_text(g)} (dof {g['dof']}); partial-shape residual "
                       + ", ".join(f"{s} {v}" for s, v in g["partial_residual"].items()))
            else:
                how = "none"
            req = x["requested"]
            lines.append([x["slot"], tuple(x["key"]), x["line"], x["region"], x["class"],
                          ", ".join(map(str, x["counts"])), ", ".join(x["varying"]),
                          "ok" if x["as_written_ok"] else "fail",
                          model_text(req) if req["exact"] else "no", how])
        o.append(_table(["slot", "key", "MAP line", "region", "class",
                         "counts (" + ", ".join(s["shape"] for s in r["shapes"]) + ")", "varying at",
                         "as written", "requested model", "smallest structural fit"], lines))
    o.append("\n## 2. TileLang and Triton: blocks dominating the first sink are nonzero\n\n")
    o.append("First sinks: the blocks holding a TMA/wgmma/tcgen05 issue that a path from the entry "
             "reaches without passing another one. Rule: in every profile some first sink ran, and "
             "every block counter on the dominator chain of each first sink that ran is nonzero "
             "(a zero there would be a counter fault: every path to the sink passes those blocks).\n\n")
    lines = []
    for k, per in res["first_sink"].items():
        for e, v in per.items():
            fs = v["first_sinks"]
            kinds = {}
            for x in fs.values():
                kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
            desc = f"{len(fs)} ({', '.join(f'{n} {c}' for n, c in kinds.items())}); first at block " \
                   f"{min(fs)} line {fs[min(fs)]['line']}"
            nchk = sum(len(x["checked"]) for x in fs.values())
            for s, p in v["profiles"].items():
                lines.append([k, _short(e), s, desc, nchk, " ".join(map(str, p["ran"])) if len(p["ran"]) <= 6
                              else f"{len(p['ran'])} of {len(fs)}",
                              " ".join(map(str, p["never_ran"])) or "",
                              "ok" if p["ok"] else ("ZERO " + ", ".join(map(str, p["zero"])) if p["zero"]
                                                    else "no first sink ran")])
    o.append(_table(["kernel", "entry", "shape", "first sinks (kinds)", "dominator counters checked (summed over first sinks)",
                     "ran (blocks)", "never ran (blocks)", "verdict"], lines))
    po = [(k, e, v["program_order_first"]) for k, per in res["first_sink"].items() for e, v in per.items()
          if v["program_order_first"]["block"] not in {x["block"] for x in v["first_sinks"].values()
                                                       if x["block"] in set().union(*[set(p["ran"]) for p in v["profiles"].values()])}]
    if po:
        o.append("\nThe first sink in program order never ran (or is not a first sink) in: "
                 + "; ".join(f"{k} ({p['kind']} block {p['block']}, line {p['line']})" for k, _, p in po)
                 + ". Taken literally (program order), the rule would fail there.\n")
    o.append("\n## 3. Varying slots\n\n")
    lines = []
    for v in res["varying"]:
        bal = v.get("balance") or {}
        bs = "" if not bal or bal["block_count"] is None or bal["out_flow"] is None else (
            f"block {bal['block']}: {bal['block_count']} = out {bal['out_flow']}" if not bal["deficit"] else
            f"block {bal['block']}: {bal['block_count']} > out {bal['out_flow']} (deficit {bal['deficit']}; "
            f"T {bal['T']}, C {bal['C']})")
        lines.append([v["kernel"], v["shape"], v["slot"], tuple(v["key"]), v["line"], v["corpus_line"],
                      v["class"], v["count"], bs])
    o.append(_table(["kernel", "shape", "slot", "key", "MAP line", "corpus line", "class",
                     "count (launch 1)", "balance of the source block"], lines))
    ex = [v for v in res["varying"] if v["class"] == "tile-loop exit edge" and (v.get("balance") or {}).get("deficit")]
    if ex:
        o.append("\nTile-loop exit edges (the producer warp's tile loop):\n\n")
        for v in ex:
            b = v["balance"]
            back = b["out_flow"] - v["count"]
            T, C = b["T"], b["C"]
            o.append(f"- {v['kernel']} slot {v['slot']} {tuple(v['key'])} at {v['shape']}: block {b['block']} "
                     f"counts {b['block_count']} (2T = {2 * T}); its back edge {back} (2(T − C) = {2 * (T - C)}); "
                     f"the exit {v['count']}, between C = {C} and 2C = {2 * C}; so {b['block_count']} − "
                     f"({back} + {v['count']}) = {b['deficit']} = 2C − exit.\n")
        o.append("\nReading: the producer warp runs its tile loop as two lane groups: the elected lane, "
                 "which issues the TMA loads, and the other 31 lanes, which branch around the issue path "
                 "(on coop_c1, edge 34→44 and block 35 each count T). The groups do not reconverge inside "
                 "the loop, so the blocks after the issue path (44–54 on coop_c1) count 2 per tile and the "
                 "back edge 2 per further tile; they reconverge after it (block 55 counts C). The exit "
                 "edge's counter adds one per group that reaches it: 2C when the two groups leave the loop "
                 "separately (every launch at the other shapes), fewer when the hardware has merged them "
                 "by then. The deficit is the number of CTAs whose two groups were counted once. Merging "
                 "depends on timing, so the slot varies. It happens here only at K = 64; a plausible "
                 "reason is that the elected lane's per-tile work is then one k-tile, so the groups stay "
                 "close. The counts fit this exactly; the SASS was not inspected.\n")
    g = res["gate"]
    o.append(f"\n**Gate** (no output fence on a varying slot): {'PASS' if g['ok'] else 'FAIL'}; "
             f"{g['rows_checked']} rows checked, {len(g['hits'])} fence(s) on a varying slot, "
             f"{len(g['dyn_cost_mismatch'])} recomputed dyn_cost mismatches, "
             f"{len(g['skipped_rows'])} rows skipped.\n")
    if g["hits"]:
        o.append("\n" + _table(["kernel", "operation", "mode", "train", "shape", "part", "slot", "key"],
                               [[h["kernel"], h["operation"], h["mode"], h["train"], h["shape"], h["part"],
                                 h["slot"], tuple(h["key"])] for h in g["hits"]]))
    cg = res.get("class_gate")
    if cg is not None:
        o.append(f"\n**Gate by class** (the varying lists are a lower bound): no output fence of a GEMM row "
                 f"on a barrier-wait probe/retry key or a tile-loop exit edge, listed or not: "
                 f"{'PASS' if cg['ok'] else 'FAIL'}; {cg['fences_checked']} output fences checked "
                 f"({', '.join(f'{k.split(chr(47))[1]} {v}' for k, v in sorted(cg['per_kernel'].items()))}), "
                 f"{len(cg['hits'])} on such a key.\n\n"
                 f"Nonzero keys of those classes that no round-1 profile lists as varying "
                 f"({len(cg['unlisted_timing_keys'])}):\n\n")
        o.append(_table(["kernel", "slot", "key", "class"],
                        [[u["kernel"], u["slot"], tuple(u["key"]), u["class"]] for u in cg["unlisted_timing_keys"]]))
    oos = res.get("out_of_sample") or {}
    if oos:
        o.append("\n**Out of sample** (the round-1 structural models at the follow-up's profiling-copy shapes, "
                 "`results/p7-fu/`):\n\n")
        lines = []
        for k, rs in oos.items():
            for r in rs:
                lines.append([k, r["shape"], r["T"], r["C"], r["kt"], f"{r['exact']} / {r['of']}",
                              "; ".join(f"slot {m['slot']} {m['model']}: predicted {m['predicted']}, measured "
                                        f"{m['measured']}{' (varies here)' if m['varying_here'] else ''}"
                                        for m in r["misses"]) or "—"])
        o.append(_table(["kernel", "shape", "T", "C", "kt", "keys exact", "misses"], lines))
    if res.get("fits") is not None:
        o.append("\n## 4. Closed-form fits of dynamic cost (also `results/profiled-dynamic.md` section 6)\n\n")
        o.append(fits_markdown(res["fits"]))
    return "".join(o)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Fraction):
        return frac_str(x)
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=pathlib.Path, default=RESULTS / "profiled-place.jsonl")
    ap.add_argument("--profiles", type=pathlib.Path, default=RESULTS / "p7-profiles")
    ap.add_argument("--corpus", type=pathlib.Path, default=ROOT / "corpus/out")
    ap.add_argument("--out-md", type=pathlib.Path, default=RESULTS / "profiled-counters.md")
    ap.add_argument("--out-json", type=pathlib.Path, default=RESULTS / "profiled-counters.json")
    args = ap.parse_args(argv)
    res = analyse(args.profiles, args.rows, args.corpus)
    args.out_json.write_text(json.dumps(_jsonable(res), indent=1) + "\n")
    args.out_md.write_text(markdown(res))
    print(f"wrote {args.out_md}, {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
