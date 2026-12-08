#!/usr/bin/env python3
"""The P5 count study (`personal/p5-plan.md` step 2): results/place.jsonl (+ results/checker.jsonl)
-> results/count-study.md and results/count-study.json.

    .venv/bin/python eval/count_study.py               # the saved P4 rows; also run by eval/static.py
    .venv/bin/python eval/count_study.py --rows R.jsonl --checker C.jsonl --out-md M.md --out-json J.json

It reads saved rows only (no placer run). On real code (suites cutlass, triton, tilelang, bughunt):
- populations: findings / residue-only / clean+owned / clean, pinned only / clean, no fence;
- Study A (clean kernels with owned fences): "what would each rule have placed?" -- the `optimize`
  rows of each mode against the input's shipped fences;
- Study B (kernels with a Relaxed finding): "what does each rule's repair cost?" -- the `repair`
  rows of each mode against the at-use repair (one fence before each async op an unfenced access
  reaches);
- per-family tables (one family = one producer + collective, so a file with many entries does not
  outvote the others), an address-filtered at-use target count from the checker's
  `one-location-only` tags, the bug-hunt subset, the strict-vs-shipped check, the source line of
  the CUTLASS Study A fences (from the PTX `.loc` lines), run time, and the constructed suites.
The JSON also carries a consistency block: per suite x operation x mode totals over all rows,
compared with results/place-summary.json `counts`.

Costs are static units (10^loop depth x warps that run the fence): a ranking proxy, not time.
place.jsonl is streamed (the bulky `checks` field is dropped); checker.jsonl is streamed after it.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from static import MODES, ROLES, _n, _table, dedupe  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REAL = ("cutlass", "triton", "tilelang", "bughunt")
CONSTRUCTED = ("litmus", "synthetic")

POPULATIONS = ("findings", "residue-only", "clean+owned", "clean, pinned only", "clean, no fence")

# file stem (the PTX name without .sm_XXa.ptx) -> family: one producer + collective, not one file.
FAMILIES = (
    ("cutlass", "gemm_sm90_coop_*", "CUTLASS Hopper TMA-store GEMM (ours)"),
    ("cutlass", "gemm_sm90_pingpong_*", "CUTLASS Hopper TMA-store GEMM (ours)"),
    ("cutlass", "gemm_sm100_*", "CUTLASS Blackwell GEMM (ours)"),
    ("cutlass", "cutlass_ex49", "CUTLASS Hopper collective-builder GEMMs (ex49)"),
    ("cutlass", "cutlass_ex52", "CUTLASS cp.async mainloop (ex52, #3721)"),
    ("cutlass", "cutlass_ex55", "CUTLASS mixed-input rs mainloop (ex55)"),
    ("cutlass", "cutlass_ex71", "CUTLASS Blackwell collective-builder GEMMs (ex71)"),
    ("cutlass", "cutlass_ex77", "CUTLASS Blackwell FMHA (ex77)"),
    ("cutlass", "cutlass_ex88", "CUTLASS Hopper FMHA (ex88)"),
    ("triton", "matmul_persistent*", "Triton persistent matmul"),
    ("triton", "attn_fwd*", "Triton fused attention"),
    ("tilelang", "fa_fwd*", "TileLang FlashAttention"),
    ("tilelang", "issue2634_*", "TileLang #2634 reproducer"),
    ("bughunt", "tk_rotary", "ThunderKittens"),
    ("bughunt", "tk_mamba2", "ThunderKittens"),
    ("bughunt", "deepgemm_*", "DeepGEMM"),
    ("bughunt", "fa3_*", "FlashAttention-3"),
)

# entries holding a candidate or known issue (results/checker-triage.md Table A rows marked candidate
# or known-issue, and results/bughunt.md's new candidates); none shown on hardware:
# (label, triage, suite, stem glob, arch or None)
BUGHUNT = (
    ("CUTLASS ex52 zero-fill -> wgmma (#3721)", "known-issue, A9", "cutlass", "cutlass_ex52", None),
    ("TileLang #2634 sparse reproducer", "known-issue, A28/A29", "tilelang", "issue2634_sparse", None),
    ("CUTLASS ex77 correction_empty -> TMA store", "candidate, A2", "cutlass", "cutlass_ex77", None),
    ("TileLang FA sm_100a ldmatrix -> TMA reload", "candidate, A23/A25", "tilelang", "fa_fwd*", "sm_100a"),
    ("ThunderKittens rotary ldmatrix -> TMA reload", "candidate, bughunt.md", "bughunt", "tk_rotary", None),
)

CAVEATS = [
    "**Static units are a ranking proxy, not time.** A fence costs 10^(loop depth) x (warps that run "
    "it). Time needs a profile (the profiled study) and GPU runs (the timing study).",
    "**\"Never dearer\" holds by construction:** the shipped placement and the at-use placement are "
    "candidates the solver starts from, and the placer gate checks it. Only the *strictly cheaper* counts "
    "are results.",
    "**M★ is unrefuted, not proven.** `relaxed` relies on it; `optimize --mode relaxed` is a "
    "measurement and is never shipped. `strict` is the mode to ship.",
    "**The one-location graph inflates at-use in places:** shared memory is one location, so a fence "
    "can be needed only because two disjoint buffers are joined (coop_c1's epilogue, Triton "
    "`attn_fwd`). The address-filtered target count below estimates this for Study B (it counts "
    "targets, not fences).",
    "**Triton's Study A win uses `@p` (predicated) fences**, which no hardware test has covered.",
]


# ---------------------------------------------------------------------------------------- reading

def stream_rows(path: pathlib.Path):
    """Yield the rows of a JSONL file one at a time, without the bulky `checks` field."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            r.pop("checks", None)
            yield r


def stem_of(file: str) -> str:
    """`corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx` -> `gemm_sm90_coop_c1`."""
    name = file.rsplit("/", 1)[-1].removesuffix(".ptx")
    base, _, arch = name.rpartition(".")
    return base if base and arch.startswith("sm_") else name


def family_of(suite: str, file: str) -> str | None:
    stem = stem_of(file)
    for s, pat, fam in FAMILIES:
        if s == suite and fnmatch.fnmatchcase(stem, pat):
            return fam
    return None


def usable(r: dict) -> bool:
    return r.get("skipped") is None and not r.get("error")


def dedupe_fingerprint(rows: list[dict]) -> tuple[list[dict], dict]:
    """Keep one entry per (file, fingerprint): the first entry name in sorted order. Returns the kept
    rows and the number of entries dropped per suite."""
    rows = dedupe(rows)
    fp = {}
    for r in rows:
        fp.setdefault((r.get("file"), r.get("entry")), r.get("fingerprint"))
    seen, drop = set(), set()
    for (file, entry) in sorted(fp, key=lambda k: (k[0] or "", k[1] or "")):
        f = fp[(file, entry)]
        if f is None:
            continue
        if (file, f) in seen:
            drop.add((file, entry))
        seen.add((file, f))
    suite = {(r.get("file"), r.get("entry")): r.get("suite") for r in rows}
    dropped = defaultdict(int)
    for k in drop:
        dropped[suite[k]] += 1
    return [r for r in rows if (r.get("file"), r.get("entry")) not in drop], dict(dropped)


def group_entries(rows: list[dict]) -> dict:
    """(file, entry) -> {suite, arch, file, entry, stem, family, repair: {mode: row}, optimize: {...}}."""
    out = {}
    for r in rows:
        if not usable(r):
            continue
        k = (r["file"], r["entry"])
        e = out.get(k)
        if e is None:
            e = out[k] = {"suite": r["suite"], "arch": r.get("arch"), "file": r["file"],
                          "entry": r["entry"], "stem": stem_of(r["file"]),
                          "family": family_of(r["suite"], r["file"]), "repair": {}, "optimize": {}}
        e[r["operation"]][r["mode"]] = r
    return out


# ------------------------------------------------------------------------------------ populations

def population(e: dict) -> str:
    rr = e["repair"].get("relaxed") or {}
    ro = e["optimize"].get("relaxed") or {}
    if rr.get("added"):
        return "findings"
    if rr.get("residue"):
        return "residue-only"
    if (ro.get("shipped") or 0) > 0:
        return "clean+owned"
    if ro.get("pinned"):
        return "clean, pinned only"
    return "clean, no fence"


def compare(cost, base) -> str:
    return "cheaper" if cost < base else ("equal" if cost == base else "dearer")


# ------------------------------------------------------------------------------------------ studies

def baseline_a(e: dict) -> dict:
    """Study A: the input's owned (shipped) fences, from the optimize/relaxed row."""
    ro = e["optimize"]["relaxed"]
    return {"cost": ro.get("shipped") or 0,
            "fences": len(ro.get("kept") or ()) + len(ro.get("removed") or ())}


def baseline_b(e: dict) -> dict:
    """Study B: the at-use repair."""
    ra = e["repair"]["at-use"]
    return {"cost": ra.get("cost") or 0, "fences": ra.get("fences") or 0}


def study_stats(entries: list[dict], op: str, baseline) -> dict:
    """Per mode: counts against the baseline, totals, roles, exact share."""
    out = {}
    for mode in MODES:
        s = {"entries": 0, "families": set(), "cheaper": 0, "equal": 0, "dearer": 0, "cost": 0,
             "baseline_cost": 0, "fences": 0, "baseline_fences": 0, "fences_equal_baseline": 0,
             "guarded": 0, "exact": 0, "with_bound": 0, **{r: 0 for r in ROLES}}
        for e in entries:
            r = e[op].get(mode)
            if r is None:
                continue
            b = baseline(e)
            s["entries"] += 1
            s["families"].add(e["family"])
            s[compare(r.get("cost") or 0, b["cost"])] += 1
            s["cost"] += r.get("cost") or 0
            s["baseline_cost"] += b["cost"]
            s["fences"] += r.get("fences") or 0
            s["baseline_fences"] += b["fences"]
            s["fences_equal_baseline"] += (r.get("fences") or 0) == b["fences"]
            s["guarded"] += r.get("guarded") or 0
            for role in ROLES:
                s[role] += (r.get("by_role") or {}).get(role, 0)
            if r.get("exact") is not None:
                s["with_bound"] += 1
                s["exact"] += bool(r["exact"])
        s["families"] = len(s["families"])
        out[mode] = s
    return out


def per_family(entries: list[dict], op: str, baseline) -> dict:
    fams = defaultdict(list)
    for e in entries:
        fams[e["family"]].append(e)
    out = {}
    for fam, es in sorted(fams.items(), key=lambda kv: (REAL.index(kv[1][0]["suite"]), kv[0])):
        d = {"suite": es[0]["suite"], "files": sorted({e["stem"] + "." + (e["arch"] or "") for e in es}),
             "entries": len(es), "baseline_cost": sum(baseline(e)["cost"] for e in es),
             "baseline_fences": sum(baseline(e)["fences"] for e in es), "modes": {}}
        for mode in MODES:
            rows = [(e[op].get(mode), baseline(e)) for e in es if e[op].get(mode) is not None]
            m = {"cost": sum(r.get("cost") or 0 for r, _ in rows),
                 "fences": sum(r.get("fences") or 0 for r, _ in rows),
                 "guarded": sum(r.get("guarded") or 0 for r, _ in rows),
                 "cheaper": 0, "equal": 0, "dearer": 0}
            for r, b in rows:
                m[compare(r.get("cost") or 0, b["cost"])] += 1
            d["modes"][mode] = m
        out[fam] = d
    return out


def ced(entries: list[dict], op: str, mode: str, baseline) -> dict:
    c = {"entries": 0, "cheaper": 0, "equal": 0, "dearer": 0}
    for e in entries:
        r = e[op].get(mode)
        if r is not None:
            c["entries"] += 1
            c[compare(r.get("cost") or 0, baseline(e)["cost"])] += 1
    return c


def strict_vs_shipped(clean_owned: list[dict]) -> dict:
    eq = [e for e in clean_owned if e["optimize"]["strict"]["cost"] == baseline_a(e)["cost"]]
    return {
        "entries": len(clean_owned),
        "strict_equal_shipped": len(eq),
        "of_them_candidate_extra_shipped": sum((e["optimize"]["strict"].get("candidate") or "")
                                               .startswith("extra:shipped") for e in eq),
        "of_them_cost_equals_lower_bound": sum(e["optimize"]["strict"].get("lower_bound") ==
                                               e["optimize"]["strict"]["cost"] for e in eq),
        "of_them_exact": sum(bool(e["optimize"]["strict"].get("exact")) for e in eq),
        "strict_dearer": [f"{e['stem']}.{e['arch']} {e['entry'][:60]}" for e in clean_owned
                          if e["optimize"]["strict"]["cost"] > baseline_a(e)["cost"]],
        "unweighted_equal_shipped": sum(e["optimize"]["unweighted"]["cost"] == baseline_a(e)["cost"]
                                        for e in clean_owned),
    }


def bughunt_subset(findings: list[dict]) -> list[dict]:
    out = []
    for label, triage, suite, pat, arch in BUGHUNT:
        es = [e for e in findings if e["suite"] == suite and fnmatch.fnmatchcase(e["stem"], pat)
              and (arch is None or e["arch"] == arch)]
        d = {"finding": label, "triage": triage, "entries": len(es),
             "files": sorted({e["stem"] + "." + e["arch"] for e in es}),
             "at-use": {"cost": sum(baseline_b(e)["cost"] for e in es),
                        "fences": sum(baseline_b(e)["fences"] for e in es)}}
        for mode in ("relaxed", "strict"):
            d[mode] = {"cost": sum(e["repair"][mode].get("cost") or 0 for e in es),
                       "fences": sum(e["repair"][mode].get("fences") or 0 for e in es)}
        d["relaxed_vs_at-use"] = ced(es, "repair", "relaxed", baseline_b)
        d["keys"] = [[e["file"], e["entry"]] for e in es]
        out.append(d)
    return out


# ---------------------------------------------------------------------------------- address filter

def address_targets(findings: list[dict]) -> dict:
    """From one checker row's findings: distinct relaxed targets, and those with at least one pair
    not tagged `one-location-only` (the address analysis could not prove that pair disjoint)."""
    targets, kept, olo_pairs, pairs = set(), set(), 0, 0
    for f in findings or ():
        if f.get("reading") != "relaxed":
            continue
        pairs += 1
        t = f.get("target")
        targets.add(t)
        if "one-location-only" in (f.get("tags") or ()):
            olo_pairs += 1
        else:
            kept.add(t)
    return {"targets": len(targets), "address_filtered": len(kept), "findings": pairs,
            "one_location_only_findings": olo_pairs}


def address_filter(checker: pathlib.Path, want: set) -> tuple[dict, dict]:
    """Stream checker.jsonl; per (file, entry) in `want`, the target counts. Also the relaxed
    `one-location-only` finding counts per suite over every row (the tag's spread)."""
    per, by_suite = {}, defaultdict(lambda: {"findings": 0, "one_location_only": 0})
    if not checker.exists():
        return per, {}
    with open(checker) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            a = address_targets(r.get("findings"))
            suite = r.get("file", "").split("/")[2] if r.get("file", "").count("/") >= 3 else "?"
            by_suite[suite]["findings"] += a["findings"]
            by_suite[suite]["one_location_only"] += a["one_location_only_findings"]
            k = (r.get("file"), r.get("entry"))
            if k in want:
                per[k] = a
    return per, {k: dict(v) for k, v in sorted(by_suite.items())}


# ------------------------------------------------------------------------------ fence source lines

EPILOGUE_SITE = ("sm90_epilogue_tma_warpspecialized.hpp", 736)   # fence_view_async_shared() in tma_store_fn


def _loc(line: str):
    """`.loc F L C[, function_name X][, inlined_at G M K]` -> ((F, L), (G, M) or None)."""
    t = line.replace(",", " ").split()
    here = (int(t[1]), int(t[2]))
    if "inlined_at" in t:
        i = t.index("inlined_at")
        return here, (int(t[i + 1]), int(t[i + 2]))
    return here, None


def fence_sources(ptx: pathlib.Path) -> dict:
    """Stream one PTX file: entry -> [(site, call)] for each `fence.proxy.async` in it. `site` is the
    file:line the fence's `.loc` is inlined at (the call of the fence helper, or the fence's own
    line when not inlined); `call` is the call site of that line, from the nearest preceding `.loc`
    of it in the same entry (None if none). Sites are `basename:line`."""
    files, raw, entry, last, cur = {}, defaultdict(list), None, {}, None
    with open(ptx) as f:
        for line in f:
            s = line.lstrip()
            if s.startswith((".loc\t", ".loc ")):
                here, at = _loc(s)
                cur = (here, at)
                last[here] = at
            elif s.startswith((".file\t", ".file ")):
                t = s.split(None, 2)
                files[int(t[1])] = t[2].split('"')[1].rsplit("/", 1)[-1]
            elif ".entry" in s and (s.startswith(".entry") or s.startswith(".visible") or
                                    s.startswith(".weak")):
                entry = s.split(".entry", 1)[1].strip().split("(")[0].strip()
                last, cur = {}, None
            elif "fence.proxy.async" in s and not s.startswith("//"):
                if cur is None:
                    raw[entry].append((None, None))
                    continue
                here, at = cur
                site = at or here
                raw[entry].append((site, last.get(site)))
    name = lambda fl: None if fl is None else f"{files.get(fl[0], fl[0])}:{fl[1]}"  # noqa: E731
    return {e: [(name(a), name(b)) for a, b in v] for e, v in raw.items()}


def one_idiom(A: list[dict], ent: dict, ptx_root: pathlib.Path) -> dict:
    """Study A's CUTLASS wins (relaxed cheaper than shipped): where their shipped fences come from,
    by the PTX `.loc` lines; plus every proxy fence of those files by site and population."""
    wins = [e for e in A if e["suite"] == "cutlass" and
            compare(e["optimize"]["relaxed"].get("cost") or 0, baseline_a(e)["cost"]) == "cheaper"]
    site = "{}:{}".format(*EPILOGUE_SITE)
    out = {"site": site, "families": {}, "files": {}, "missing_ptx": []}
    pop_of = {(e["file"], e["entry"]): population(e) for e in ent.values()}
    for file in sorted({e["file"] for e in wins}):
        path = ptx_root / file
        if not path.exists():
            out["missing_ptx"].append(file)
            continue
        src = fence_sources(path)
        allf = defaultdict(int)
        for entry, fs in src.items():
            pop = pop_of.get((file, entry), "not placed")
            for s, _ in fs:
                allf[f"{s} | {pop}"] += 1
        out["files"][file] = {"fences": sum(allf.values()),
                              "at_site": sum(v for k, v in allf.items() if k.startswith(site + " |")),
                              "by_site_and_population": dict(sorted(allf.items()))}
        for e in (e for e in wins if e["file"] == file):
            d = out["families"].setdefault(e["family"], {
                "wins": 0, "entries": sum(x["family"] == e["family"] for x in A), "shipped_fences": 0,
                "ptx_fences": 0, "at_site": 0, "calls": defaultdict(int), "other_sites": defaultdict(int)})
            d["wins"] += 1
            d["shipped_fences"] += baseline_a(e)["fences"]
            for s, call in src.get(e["entry"], ()):
                d["ptx_fences"] += 1
                if s == site:
                    d["at_site"] += 1
                    d["calls"][call or "?"] += 1
                else:
                    d["other_sites"][s or "?"] += 1
    for d in out["families"].values():
        d["calls"], d["other_sites"] = dict(sorted(d["calls"].items())), dict(d["other_sites"])
    return out


def triton_wins(A: list[dict]) -> list[dict]:
    """Study A's Triton entries where relaxed is cheaper than shipped, against shipped and at-use."""
    out = []
    for e in A:
        r, b, u = e["optimize"]["relaxed"], baseline_a(e), e["optimize"].get("at-use") or {}
        if e["suite"] == "triton" and compare(r.get("cost") or 0, b["cost"]) == "cheaper":
            out.append({"entry": f"{e['stem']}.{e['arch']}", "shipped_cost": b["cost"],
                        "shipped_fences": b["fences"], "relaxed_cost": r.get("cost") or 0,
                        "relaxed_fences": r.get("fences") or 0, "relaxed_guarded": r.get("guarded") or 0,
                        "at-use_cost": u.get("cost"), "at-use_fences": u.get("fences")})
    return out


def fence_gap(by_mode: dict, by_family: dict) -> dict:
    """Study B: the fences each min-cut mode needs against at-use, and ex77's three cuts."""
    cut = ("unweighted", "strict", "relaxed")
    ex77 = next((d for f, d in by_family.items() if d["files"] and
                 all(x.startswith("cutlass_ex77.") for x in d["files"])), None)
    return {"fences": {m: by_mode[m]["fences"] for m in cut + ("at-use",)},
            "units": {m: by_mode[m]["cost"] for m in cut + ("at-use",)},
            "cheapest_units": min(cut, key=lambda m: by_mode[m]["cost"]),
            "ex77": None if ex77 is None else {
                "fences": {m: ex77["modes"][m]["fences"] for m in cut},
                "units": {m: ex77["modes"][m]["cost"] for m in cut},
                "equal": len({(ex77["modes"][m]["fences"], ex77["modes"][m]["cost"]) for m in cut}) == 1}}


# -------------------------------------------------------------------------------- run time, totals

def run_time(time_s: list[float], files_path: pathlib.Path, summary: dict, slowest: dict | None = None) -> dict:
    out = {"rows": len(time_s), "time_s_median": round(statistics.median(time_s), 4) if time_s else None,
           "time_s_max": round(max(time_s), 4) if time_s else None,
           "time_s_max_row": {k: slowest.get(k) for k in ("key", "entry", "operation", "mode")}
           if slowest else None}
    slow = None
    if files_path.exists():
        for r in stream_rows(files_path):
            if slow is None or (r.get("seconds") or 0) > (slow.get("seconds") or 0):
                slow = r
    if slow:
        out["slowest_file"] = {"key": slow.get("key"), "entries": slow.get("entries"),
                               "seconds": slow.get("seconds"), "peak_rss_mb": slow.get("peak_rss_mb"),
                               "ptxas_s": slow.get("ptxas_s"),
                               "ptxas_share": round(slow["ptxas_s"] / slow["seconds"], 3)
                               if slow.get("seconds") and slow.get("ptxas_s") is not None else None}
    run = summary.get("run") or {}
    out["gate"] = {"files": run.get("files"), "rows": summary.get("rows"), "seconds": run.get("seconds"),
                   "peak_rss_mb": run.get("peak_rss_mb"), "ptxas_runs": run.get("ptxas_runs")}
    return out


CONSISTENCY_KEYS = ("entries", "cost", "shipped", "fences", "guarded", "entries_with_fence")


def add_total(acc: dict, r: dict) -> None:
    t = acc[r["suite"]][r["operation"]][r["mode"]]
    t["entries"] += 1
    for k in ("cost", "shipped", "fences", "guarded"):
        t[k] += r.get(k) or 0
    t["entries_with_fence"] += bool(r.get("added"))


def consistency(acc: dict, summary: dict) -> dict:
    counts = summary.get("counts") or {}
    mism, n = [], 0
    for suite in sorted(set(acc) | set(counts)):
        for op in sorted(set(acc.get(suite, {})) | set(counts.get(suite, {}))):
            for mode in sorted(set(acc.get(suite, {}).get(op, {})) | set(counts.get(suite, {}).get(op, {}))):
                mine = acc.get(suite, {}).get(op, {}).get(mode, {})
                theirs = counts.get(suite, {}).get(op, {}).get(mode, {})
                for k in CONSISTENCY_KEYS:
                    n += 1
                    if mine.get(k, 0) != theirs.get(k, 0):
                        mism.append({"suite": suite, "operation": op, "mode": mode, "field": k,
                                     "rows": mine.get(k, 0), "summary": theirs.get(k, 0)})
    return {"totals": {s: {o: {m: dict(v) for m, v in om.items()} for o, om in so.items()}
                       for s, so in acc.items()},
            "summary_found": bool(counts), "compared": n, "equal": bool(counts) and not mism,
            "mismatches": mism}


# ------------------------------------------------------------------------------------------ compute

def compute(rows_path: pathlib.Path, checker_path: pathlib.Path, files_path: pathlib.Path,
            summary_path: pathlib.Path, ptx_root: pathlib.Path = ROOT) -> dict:
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    time_s, slowest = [], None
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int))))
    raw = list(stream_rows(rows_path))
    for r in dedupe(raw):                 # all rows (one per file x entry x operation x mode)
        if usable(r):
            add_total(acc, r)
            time_s.append(r.get("time_s") or 0)
            if slowest is None or (r.get("time_s") or 0) > (slowest.get("time_s") or 0):
                slowest = r
    rows, dropped = dedupe_fingerprint(raw)
    del raw
    ent = group_entries(rows)
    del rows

    real = [e for e in ent.values() if e["suite"] in REAL]
    pops = defaultdict(list)
    for e in sorted(real, key=lambda e: (e["file"], e["entry"])):
        pops[population(e)].append(e)
    pop_table = {p: {"entries": len(pops[p]), "files": len({e["file"] for e in pops[p]}),
                     "families": len({e["family"] for e in pops[p]}),
                     "cluster_skipped_entries": sum(bool(e["repair"]["relaxed"].get("cluster_skipped"))
                                                    for e in pops[p]),
                     "cluster_skipped": sum(e["repair"]["relaxed"].get("cluster_skipped") or 0
                                            for e in pops[p]),
                     "by_suite": {s: sum(e["suite"] == s for e in pops[p]) for s in REAL}}
                 for p in POPULATIONS}

    A, B = pops["clean+owned"], pops["findings"]
    B77 = [e for e in B if e["stem"] != "cutlass_ex77"]
    per_addr, olo_by_suite = address_filter(checker_path, {(e["file"], e["entry"]) for e in B})
    addr_fam = defaultdict(lambda: {"entries": 0, "at-use_fences": 0, "relaxed_fences": 0,
                                    "checker_targets": 0, "address_filtered_targets": 0,
                                    "missing_checker_rows": 0})
    for e in B:
        d = addr_fam[e["family"]]
        d["entries"] += 1
        d["at-use_fences"] += baseline_b(e)["fences"]
        d["relaxed_fences"] += e["repair"]["relaxed"].get("fences") or 0
        a = per_addr.get((e["file"], e["entry"]))
        if a is None:
            d["missing_checker_rows"] += 1
            continue
        d["checker_targets"] += a["targets"]
        d["address_filtered_targets"] += a["address_filtered"]
    addr_order = sorted(addr_fam, key=lambda f: (REAL.index(next(e["suite"] for e in B if e["family"] == f)), f))

    constructed = {}
    for e in ent.values():
        if e["suite"] not in CONSTRUCTED:
            continue
        for op in ("repair", "optimize"):
            c = constructed.setdefault(e["suite"], {}).setdefault(op, {
                "entries": 0, "with_new_fence": 0, "shipped": 0,
                "modes": {m: {"cost": 0, "fences": 0} for m in MODES}})
            if not e[op]:
                continue
            c["entries"] += 1
            c["with_new_fence"] += bool((e[op].get("relaxed") or {}).get("added"))
            c["shipped"] += (e[op].get("relaxed") or {}).get("shipped") or 0
            for m in MODES:
                r = e[op].get(m)
                if r is not None:
                    c["modes"][m]["cost"] += r.get("cost") or 0
                    c["modes"][m]["fences"] += r.get("fences") or 0

    bmode, bfam = study_stats(B, "repair", baseline_b), per_family(B, "repair", baseline_b)
    return {
        "inputs": {"rows": str(rows_path.relative_to(ROOT) if rows_path.is_relative_to(ROOT) else rows_path),
                   "checker": str(checker_path.relative_to(ROOT) if checker_path.is_relative_to(ROOT) else checker_path)},
        "real_entries": len(real),
        "real_files": len({e["file"] for e in real}),
        "dedupe_dropped_entries": dropped,
        "unmapped_files": sorted({e["file"] for e in real if e["family"] is None}),
        "populations": pop_table,
        "study_a": {"population": "clean+owned", "operation": "optimize", "baseline": "shipped",
                    "by_mode": study_stats(A, "optimize", baseline_a),
                    "by_family": per_family(A, "optimize", baseline_a),
                    "strict_vs_shipped": strict_vs_shipped(A),
                    "one_idiom": one_idiom(A, ent, ptx_root),
                    "triton_wins": triton_wins(A)},
        "study_b": {"population": "findings", "operation": "repair", "baseline": "at-use",
                    "by_mode": bmode,
                    "by_family": bfam,
                    "fence_gap": fence_gap(bmode, bfam),
                    "without_ex77": {m: ced(B77, "repair", m, baseline_b) for m in MODES},
                    "address_filter": {"by_family": {f: addr_fam[f] for f in addr_order},
                                       "total": {k: sum(addr_fam[f][k] for f in addr_fam)
                                                 for k in ("entries", "at-use_fences", "relaxed_fences",
                                                           "checker_targets", "address_filtered_targets",
                                                           "missing_checker_rows")},
                                       "one_location_only_by_suite": olo_by_suite},
                    "bughunt_subset": bughunt_subset(B)},
        "run_time": run_time(time_s, files_path, summary, slowest),
        "constructed": constructed,
        "consistency": consistency(acc, summary),
    }


# ------------------------------------------------------------------------------------------- render

def _ced(d: dict) -> str:
    return f"{d['cheaper']} / {d['equal']} / {d['dearer']}"


def _pct(a, b) -> str:
    return "—" if not b else f"{a}/{b} ({100 * a / b:.0f}%)"


def _mode_table(by_mode: dict, base_name: str) -> list[str]:
    head = ["mode", "entries", "families", f"cheaper / equal / dearer vs {base_name}",
            "static units", f"{base_name} static units", "fences", f"{base_name} fences",
            f"fence count = {base_name}", "@p fences", "accessor units", "issuer-side units", "exact"]
    body = []
    for m in MODES:
        s = by_mode[m]
        body.append([f"`{m}`", s["entries"], s["families"], _ced(s), s["cost"], s["baseline_cost"],
                     s["fences"], s["baseline_fences"], s["fences_equal_baseline"], s["guarded"],
                     s["accessor"], s["issuer"], _pct(s["exact"], s["with_bound"])])
    return _table(head, body, "l" + "r" * (len(head) - 1))


def _family_table(by_family: dict, base_name: str, modes: tuple, fences_first: bool) -> list[str]:
    fence_cols = [f"{base_name} fences"] + [f"{m} fences" for m in modes]
    unit_cols = [f"{base_name} units"] + [f"{m} units" for m in modes]
    head = ["family", "entries"] + (fence_cols + unit_cols if fences_first else unit_cols + fence_cols) + \
           ["relaxed cheaper / equal / dearer", "relaxed @p fences"]
    body = []
    for fam, d in by_family.items():
        f = [d["baseline_fences"]] + [d["modes"][m]["fences"] for m in modes]
        u = [d["baseline_cost"]] + [d["modes"][m]["cost"] for m in modes]
        body.append([fam, d["entries"]] + (f + u if fences_first else u + f) +
                    [_ced(d["modes"]["relaxed"]), d["modes"]["relaxed"]["guarded"]])
    return _table(head, body, "l" + "r" * (len(head) - 1))


def _fence_gap(g: dict) -> str:
    f, u = g["fences"], g["units"]
    cut = ("unweighted", "strict", "relaxed")
    lo, hi = min(f[m] for m in cut), max(f[m] for m in cut)
    cheap = g["cheapest_units"]
    s = (f"**The fence gap is not an M★ effect:** a min-cut repair needs {_n(lo)}–{_n(hi)} fences "
         "(" + ", ".join(f"{m} {_n(f[m])}" for m in cut) + f"; {cheap} is the cheapest in static units) "
         f"where at-use needs {_n(f['at-use'])}. Static units: "
         + ", ".join(f"{m} {_n(u[m])}" for m in sorted(cut, key=lambda m: u[m]))
         + f", at-use {_n(u['at-use'])}.")
    x = g.get("ex77")
    if x:
        if x["equal"]:
            s += (f" On ex77, relaxed = strict = unweighted ({_n(x['fences']['relaxed'])} fences, "
                  f"{_n(x['units']['relaxed'])} units).")
        else:
            s += " On ex77: " + ", ".join(f"{m} {_n(x['fences'][m])} fences / {_n(x['units'][m])} units"
                                          for m in cut) + "."
    return s


def _targets_not_fences(af: dict) -> str:
    """Targets are not fences: the family with the most targets per at-use fence as the example."""
    fams = [(f, d) for f, d in af["by_family"].items() if d["at-use_fences"]]
    s = "**This counts targets, not fences.** One fence can cover several async ops in a row"
    if fams:
        f, d = max(fams, key=lambda fd: (fd[1]["checker_targets"] / fd[1]["at-use_fences"], fd[0]))
        s += (f": {f} has {_n(d['checker_targets'])} targets and {_n(d['at-use_fences'])} at-use "
              f"fences ({_n(d['relaxed_fences'])} relaxed)")
    return s + ". So compare the address-filtered column with the targets column."


def _olo_sentence(by_suite: dict) -> str:
    cu, bh = by_suite.get("cutlass"), by_suite.get("bughunt")
    s = ""
    if cu is not None:
        if cu["one_location_only"] == 0:
            s += ("CUTLASS's epilogue-side addresses (`stmatrix` writes, TMA-store sources) are exact; "
                  "only the mainloop side (the `wgmma` descriptors, and TMA-load offsets whose stage "
                  "index is carried round the loop) is ⊤ to the address analysis "
                  "(`results/worked/coop_c1-fence4.md`). **So no CUTLASS pair is proven "
                  f"`one-location-only`** (0 of {_n(cu['findings'])} relaxed CUTLASS findings), and the "
                  "address filter cannot help there.")
        else:
            s += (f"{_n(cu['one_location_only'])} of {_n(cu['findings'])} relaxed CUTLASS findings are "
                  "tagged `one-location-only`.")
    if bh is not None:
        s += (f" The bug-hunt kernels have {_n(bh['one_location_only'])} of {_n(bh['findings'])} so "
              "tagged.")
    return s.strip()


def _one_idiom(A: dict) -> list[str]:
    oi, tw = A.get("one_idiom") or {}, A.get("triton_wins") or []
    fams = oi.get("families") or {}
    o = []
    if fams:
        site = oi["site"]
        short = site.rsplit(":", 1)
        n = sum(d["ptx_fences"] for d in fams.values())
        k = sum(d["at_site"] for d in fams.values())
        calls = defaultdict(int)
        for d in fams.values():
            for c, v in d["calls"].items():
                calls[c] += v
        call_s = ", ".join(f"{v} inlined at `:{c.rsplit(':', 1)[-1]}`" if c.startswith(short[0]) else
                           f"{v} inlined at `{c}`" for c, v in sorted(calls.items()))
        s = ("**One idiom.** The CUTLASS wins ("
             + "; ".join(f"{f}: {d['wins']} of {d['entries']} entries" for f, d in fams.items())
             + ") come from the same collective: the Hopper TMA-store epilogue's "
             f"`fence_view_async_shared()` at `{site}`. By the PTX `.loc` lines, **{k} of the {n} "
             "proxy fences** in these entries carry that line"
             + (f" ({call_s}, by the nearest `.loc` of line {short[1]})" if call_s else "") + ".")
        mism = [f for f, d in fams.items() if d["ptx_fences"] != d["shipped_fences"]]
        if mism:
            s += " The PTX fence count differs from the shipped count in " + ", ".join(mism) + "."
        study = {"clean+owned": "Study A", "findings": "Study B"}
        pop = lambda kk: study.get(kk.split(" | ")[1], kk.split(" | ")[1])  # noqa: E731
        allsite = []
        for file, d in oi.get("files", {}).items():
            name = file.rsplit("/", 1)[-1]
            if d["at_site"] == d["fences"]:
                allsite.append(f"`{name}` ({d['fences']})")
                continue
            here = {kk: v for kk, v in d["by_site_and_population"].items() if kk.startswith(site + " |")}
            rest = {kk: v for kk, v in d["by_site_and_population"].items() if kk not in here}
            s += (f" In the whole of `{name}`, {d['at_site']} of {d['fences']} proxy fences carry it ("
                  + ", ".join(f"{v} in {pop(kk)} entries" for kk, v in here.items()) + "); the other "
                  f"{d['fences'] - d['at_site']} are "
                  + ", ".join(f"`{kk.split(' | ')[0]}` ({v}, {pop(kk)})" for kk, v in rest.items()) + ".")
        if allsite:
            s += " Every proxy fence of " + " and ".join(allsite) + " carries it."
        o.append(s)
    if oi.get("missing_ptx"):
        o.append("(PTX not found for the source-line check: " + ", ".join(oi["missing_ptx"]) + ".)")
    for t in tw:
        eq = t["at-use_cost"] == t["relaxed_cost"]
        o.append(f"The Triton win (`{t['entry']}`, {t['shipped_cost']} -> {t['relaxed_cost']} units) needs "
                 f"`@p` fences ({t['relaxed_guarded']} of its {t['relaxed_fences']}), raises the fence "
                 f"count ({t['shipped_fences']} -> {t['relaxed_fences']}), and "
                 + (f"equals at-use ({t['at-use_cost']} units, {t['at-use_fences']} fences)."
                    if eq else f"differs from at-use ({t['at-use_cost']} units)."))
    return [" ".join(o)] if o else []


def render(res: dict) -> str:
    P = res["populations"]
    A, B = res["study_a"], res["study_b"]
    ar, br = A["by_mode"]["relaxed"], B["by_mode"]["relaxed"]
    sv = A["strict_vs_shipped"]
    o = ["# Count study: what each fence rule places, on real code", "",
         "Generated by `eval/count_study.py` (also run by `eval/static.py`) from "
         f"`{res['inputs']['rows']}` and `{res['inputs']['checker']}`. No placer run: saved rows only.", "",
         "## Read this first", ""]
    o += [f"- {c}" for c in CAVEATS]
    o += ["", "## What the two studies ask", "",
          f"Real code is the suites cutlass, triton, tilelang and bughunt: **{res['real_entries']} entries** "
          f"in {res['real_files']} files. Each entry is put in one population by the `relaxed` rows:",
          "",
          "- **Study A, clean kernels with fences fencecut owns:** *what would each rule have placed?* "
          "The baseline is the kernel's own (shipped) fences; the rows are `optimize` in each mode.",
          "- **Study B, kernels with a Relaxed finding:** *what does each rule's repair cost?* "
          "(Findings include same-thread program-order pairs, e.g. TileLang #2634, not only "
          "hand-offs.) The baseline is "
          "the at-use repair (one fence right before each async op that an unfenced access reaches, on "
          "the same one-location graph); the rows are `repair` in each mode.",
          "",
          "A **family** is one producer + collective (for example all 58 ex88 entries are one family), "
          "so that a file with many entries does not outvote the others. Entries are deduplicated by "
          "(file, fingerprint); on real code this removes "
          f"{sum(v for k, v in res['dedupe_dropped_entries'].items() if k in REAL)} entries.", "",
          "## Populations", ""]
    o += _table(["population", "entries", "files", "families", "cutlass", "triton", "tilelang", "bughunt",
                 "entries with cluster-skipped pairs", "cluster-skipped pairs"],
                [[p, P[p]["entries"], P[p]["files"], P[p]["families"]] +
                 [P[p]["by_suite"][s] for s in REAL] +
                 [P[p]["cluster_skipped_entries"], P[p]["cluster_skipped"]] for p in POPULATIONS],
                "l" + "r" * 9)
    o += ["", "*findings*: the entry has a Relaxed finding, so `repair --mode relaxed` adds a fence. "
          "*residue-only*: it adds none but leaves "
          "residue. *clean+owned*: clean, and the input has fences fencecut may move (`shipped` > 0). "
          "*clean, pinned only*: clean, and every fence is pinned (mostly cluster scope). "
          "*clean, no fence*: clean and fence-free.", ""]

    o += ["## Study A: clean kernels (baseline: shipped)", "",
          f"**`relaxed` is strictly cheaper than the shipped fences on {ar['cheaper']} of {ar['entries']}** "
          f"entries ({ar['families']} families), equal on {ar['equal']}, dearer on {ar['dearer']}. "
          f"Total {_n(ar['baseline_cost'])} -> {_n(ar['cost'])} static units. "
          f"By fence count Study A is a tie (fences equal shipped on {ar['fences_equal_baseline']} of "
          f"{ar['entries']}); the win is in the warps that run them.", ""]
    o += _mode_table(A["by_mode"], "shipped")
    o += ["", "*exact*: the placed cost is proven optimal (equal to the flow bound, or certified by the "
          "MILP), of the rows with a bound. *accessor units*: the static units of the fences before "
          "the hand-off, on the accessing threads' side. *issuer-side units*: the static units of the "
          "fences after the hand-off, on the way to the async op, **whatever warps run them** (coop_c1's "
          "fence after its last epilogue barrier runs in all 8 consumer warps and counts here; "
          "`results/worked/coop_c1-fence4.md`). Units in neither column are same-thread or relay "
          "fences.", "",
          "**Strict vs shipped.** "
          f"`strict` equals shipped on {sv['strict_equal_shipped']} of {sv['entries']}; on "
          f"{sv['of_them_cost_equals_lower_bound']} of these the cost equals the lower bound, so "
          "**the shipped placement is proven strict-optimal (cost = lower bound)** "
          f"({sv['of_them_candidate_extra_shipped']} of them won with the shipped candidate itself, "
          "`extra:shipped`). "
          f"`strict` is dearer than shipped on {len(sv['strict_dearer'])}"
          + (": " + "; ".join(f"`{x}`" for x in sv["strict_dearer"]) if sv["strict_dearer"] else "")
          + ". **Ablation:** `unweighted` (unit weights) equals shipped on "
          f"{sv['unweighted_equal_shipped']} of {sv['entries']}, so the warp weights alone move the fences.",
          "", "### Study A per family", ""]
    o += _family_table(A["by_family"], "shipped", ("relaxed", "strict", "at-use", "unweighted"), False)
    o += ["", "Study A's at-use column is **not** a finding: the one-location graph inflates it "
          "(coop_c1, Triton `matmul_persistent.sm_90a`).", ""]
    o += _one_idiom(A) + [""]

    w = B["without_ex77"]["relaxed"]
    o += ["## Study B: kernels with a Relaxed finding (baseline: at-use)", "",
          f"**`relaxed` is strictly cheaper than at-use on {br['cheaper']} of {br['entries']}** entries "
          f"({br['families']} families), equal on {br['equal']}, dearer on {br['dearer']}; "
          f"**without ex77: {w['cheaper']} / {w['equal']} / {w['dearer']} of {w['entries']}**. "
          f"Fences: at-use {_n(br['baseline_fences'])} -> relaxed {_n(br['fences'])}. "
          f"Static units: at-use {_n(br['baseline_cost'])} -> relaxed {_n(br['cost'])}.", "",
          _fence_gap(B["fence_gap"]), "",
          "### Study B per family (fence counts first)", ""]
    o += _family_table(B["by_family"], "at-use", ("relaxed", "strict", "unweighted", "at-use+hoist"), True)
    o += ["", "### Study B per mode", ""]
    o += _mode_table(B["by_mode"], "at-use")
    o += ["", "Without ex77 (cheaper / equal / dearer vs at-use): " +
          "; ".join(f"`{m}` {_ced(v)} of {v['entries']}" for m, v in B["without_ex77"].items()) + ".", ""]

    af = B["address_filter"]
    o += ["### Address-filtered at-use targets", "",
          "At-use places a fence before each async op (target: a checker sink) that an unfenced access "
          "reaches. The checker tags a pair `one-location-only` when its address analysis proves the "
          "two regions disjoint, so the pair exists only because shared memory is one location. The "
          "*address-filtered targets* are the targets with at least one pair **not** so tagged: an "
          "estimate of how many targets an address-aware at-use would still have to fence. "
          + _targets_not_fences(af) + " " + _olo_sentence(af["one_location_only_by_suite"]), ""]
    body = [[f, d["entries"], d["at-use_fences"], d["checker_targets"], d["address_filtered_targets"],
             d["relaxed_fences"]] for f, d in af["by_family"].items()]
    t = af["total"]
    body.append(["**total**", t["entries"], t["at-use_fences"], t["checker_targets"],
                 t["address_filtered_targets"], t["relaxed_fences"]])
    o += _table(["family", "entries", "at-use fences", "targets (checker sinks)", "address-filtered targets",
                 "relaxed fences"], body, "lrrrrr")
    o += ["", "*targets* are the distinct async ops with a relaxed finding. They differ from the "
          "at-use fence count where one fence can cover several async ops in a row (fewer fences) or a "
          "guard or split needs more. Compare the address-filtered targets with the targets column, "
          "not with the fence columns: the filter removes targets only in "
          + (", ".join(f for f, d in af["by_family"].items()
                       if d["address_filtered_targets"] < d["checker_targets"]) or "no family") + "."]
    if t["missing_checker_rows"]:
        o += ["", f"**{t['missing_checker_rows']} Study B entries have no checker row.**"]
    o += ["", "Relaxed findings tagged `one-location-only`, per suite (all checker rows): " +
          "; ".join(f"{s} {v['one_location_only']} of {v['findings']}"
                    for s, v in af["one_location_only_by_suite"].items()) + ".", ""]

    o += ["### Bug-hunt subset", "",
          "The Study B entries that hold a candidate or known issue (`results/checker-triage.md` "
          "Table A rows marked `candidate` or `known-issue`, and `results/bughunt.md`); none has been "
          "shown on hardware (the stress tests were nulls; #3721 and FA3 #3009 are text-level). The "
          "repair fixes every finding of the entry, not only the triaged one. The "
          "FlashAttention-3 `cp.async` findings (PR #3009, open, text level) are a known issue too but are "
          "not in this subset; they are in the FlashAttention-3 row of the family table.", ""]
    body = [[d["finding"], d["triage"], d["entries"], d["at-use"]["fences"], d["relaxed"]["fences"],
             d["strict"]["fences"], d["at-use"]["cost"], d["relaxed"]["cost"], d["strict"]["cost"],
             _ced(d["relaxed_vs_at-use"])] for d in B["bughunt_subset"]]
    tot = {k: sum(d[k] for d in B["bughunt_subset"]) for k in ("entries",)}
    sumf = lambda m, k: sum(d[m][k] for d in B["bughunt_subset"])  # noqa: E731
    c = {k: sum(d["relaxed_vs_at-use"][k] for d in B["bughunt_subset"]) for k in ("cheaper", "equal", "dearer")}
    body.append(["**total**", "", tot["entries"], sumf("at-use", "fences"), sumf("relaxed", "fences"),
                 sumf("strict", "fences"), sumf("at-use", "cost"), sumf("relaxed", "cost"),
                 sumf("strict", "cost"), _ced(c)])
    o += _table(["finding", "triage", "entries", "at-use fences", "relaxed fences", "strict fences",
                 "at-use units", "relaxed units", "strict units", "relaxed cheaper / equal / dearer"],
                body, "ll" + "r" * 8)
    o += [""]

    rt = res["run_time"]
    sf, g = rt.get("slowest_file") or {}, rt["gate"]
    o += ["## Run time", "",
          f"- Per entry, operation and mode (`time_s`: the placer itself, without the checks, ptxas or "
          f"SASS; {rt['rows']} rows): median {rt['time_s_median']} s, max {rt['time_s_max']} s"
          + (f" (`{mx['key']}`, {mx['operation']} `{mx['mode']}`)." if (mx := rt.get("time_s_max_row")) else "."),
          (f"- Slowest file: `{sf.get('key')}` ({sf.get('entries')} entries x 12 runs), {sf.get('seconds')} s, "
           f"peak RSS {sf.get('peak_rss_mb')} MB, {100 * (sf.get('ptxas_share') or 0):.0f}% of it in ptxas."
           if sf else "- Slowest file: no per-file rows."),
          f"- The whole placer gate (place, verify, ptxas, SASS on every row): {g.get('seconds')} s over "
          f"{g.get('files')} files and {g.get('rows')} rows; peak RSS {g.get('peak_rss_mb')} MB.", ""]

    o += ["## Constructed suites (litmus, synthetic)", "",
          "Small kernels built to test the model, not real code; see `results/litmus-replace.md` for "
          "fencecut against the hand placements. Static units per mode (`shipped` = the input's owned "
          "fences, `optimize` only).", ""]
    body = []
    for s in CONSTRUCTED:
        for op in ("repair", "optimize"):
            c = res["constructed"].get(s, {}).get(op)
            if not c:
                continue
            body.append([s, op, c["entries"], c["with_new_fence"],
                         c["shipped"] if op == "optimize" else "—"] +
                        [c["modes"][m]["cost"] for m in MODES] +
                        [c["modes"]["relaxed"]["fences"], c["modes"]["at-use"]["fences"]])
    o += _table(["suite", "operation", "entries", "relaxed adds a fence", "shipped"] +
                [f"{m} units" for m in MODES] + ["relaxed fences", "at-use fences"], body,
                "ll" + "r" * 11)
    dd = {k: v for k, v in res["dedupe_dropped_entries"].items() if k in CONSTRUCTED}
    if dd:
        o += ["", "Deduplicated by (file, fingerprint): " +
              ", ".join(f"{k} {v} entries dropped" for k, v in sorted(dd.items())) + "."]
    o += [""]

    cs = res["consistency"]
    o += ["## Consistency", "",
          (f"Totals over all rows per suite x operation x mode ({cs['compared']} numbers: "
           + ", ".join(CONSISTENCY_KEYS) + ") "
           + ("**equal** `results/place-summary.json` `counts`." if cs["equal"] else
              f"**differ** from `results/place-summary.json` in {len(cs['mismatches'])} places (see the JSON)."
              if cs["summary_found"] else "could not be compared: no summary file."))]
    if res["unmapped_files"]:
        o += ["", "**Files with no family:** " + ", ".join(res["unmapped_files"])]
    return "\n".join(o) + "\n"


def write(res: dict, md: pathlib.Path, js: pathlib.Path) -> None:
    md.write_text(render(res))
    js.write_text(json.dumps(res, indent=1) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=pathlib.Path, default=RESULTS / "place.jsonl")
    p.add_argument("--checker", type=pathlib.Path, default=RESULTS / "checker.jsonl")
    p.add_argument("--files", type=pathlib.Path, default=None, help="default: <rows stem>-files.jsonl")
    p.add_argument("--summary", type=pathlib.Path, default=None, help="default: <rows stem>-summary.json")
    p.add_argument("--out-md", type=pathlib.Path, default=RESULTS / "count-study.md")
    p.add_argument("--out-json", type=pathlib.Path, default=RESULTS / "count-study.json")
    a = p.parse_args(argv)
    res = compute(a.rows, a.checker, a.files or a.rows.with_name(a.rows.stem + "-files.jsonl"),
                  a.summary or a.rows.with_name(a.rows.stem + "-summary.json"))
    write(res, a.out_md, a.out_json)
    print(f"wrote {a.out_md} and {a.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
