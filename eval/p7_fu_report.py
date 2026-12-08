#!/usr/bin/env python3
"""P7 follow-up report (`results/p7-prereg.md`, Deviation 5): large-tile shapes and Triton at-fences
-> results/p7-fu.{md,json}.

    .venv/bin/python eval/p7_fu_report.py results/raw/runpod/<h100 job>.json results/raw/runpod/<b200 job>.json

Reads the raw Runpod job files (status.output.files, as eval/p7_r2_report.py) of the bundles
build/jobs/p7fu_{h100,b200} (hw/p7/followup.py). Every file the workers wrote under p7-fu/ is copied
to results/p7-fu/<suite>/<name>.<arch>.<build>/ next to its MAP.json (never under results/p7-profiles/
or results/p7-atf/). Then:

1. Deviation 5's prediction table. For coop_c1 at 8192x4096x64 and 8192x8192x256 (H100) and
   matmul_persistent_ws at 8192x8192x512 (B200): the two saved outputs of each kernel are re-placed
   (deterministic; the round-1 training of their label; the sha256 must match), and their proxy
   fences are scored with dyncost under the NEW profiling-copy profile at the new shape (as
   eval/p7_measured.predicted does with the round-1 profiles). C (CTAs) = the kernel entry's
   ("block", 0) counter / warps per CTA (the entry's .reqntid/.maxntid); T = the profile's tiles.
   The closed forms (static a T + b C, profiled a' T + b' C) are re-evaluated with the measured C
   and must equal the scored counts; the pre-registered numbers (C = 132 / 148) are shown too.
2. At-fences builds at the new shapes: the total and the multiset of per-fence counts against the
   scoring of 1 (the profiling-copy prediction at that shape).
3. Triton at-fences at the round-1 shapes: eval/p7_measured.compare (prediction = the round-1
   profiles), per build.
4. Every gate: the workers' sha256 checks and exits, the GEMM cases (exact reference, d_hash =
   original's, uninstrumented counters zero), the Triton originals (reference, determinism, seeds
   differ, echo), every instrumented shape (reference, sentinel, bitwise equal to the original,
   at least 2 launches), and the varying slots (rule 2: listed, not failed; a varying slot under a
   scored fence marks that number "varies").
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
import sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

RESULTS = ROOT / "results" / "p7-fu"
FORBIDDEN = (ROOT / "results" / "p7-profiles", ROOT / "results" / "p7-atf")
CANDIDATES = ROOT / "results" / "profiled-candidates.json"
PREFIX = "p7-fu"

# Deviation 5: per kernel, the two saved outputs (role -> (sha prefix, label)), the closed forms
# per output tile, raw = a T + b C (a, b exact), the new shapes and the pre-registered numbers.
KERNELS = {
    "cutlass/gemm_sm90_coop_c1.sm_90a": {
        "gpu": "h100", "C": 132,
        "outputs": {"static": ("371a16e7687f", "optimize/relaxed"),
                    "profiled": ("10f57049c092", "optimize/relaxed@union")},
        "atf": {"static": "atf_rr_static", "profiled": "atf_rr_prof"},
        "forms": {"static": (11, 0), "profiled": (12, -8)},
        "prereg": {"8192x4096x64": {"T": 2048, "static": 22528, "profiled": 23520},
                   "8192x8192x256": {"T": 4096, "static": 45056, "profiled": 48096}},
    },
    "triton/matmul_persistent_ws.sm_100a": {
        "gpu": "b200", "C": 148,
        "outputs": {"static": ("d6353dc917d6", "repair/relaxed"),
                    "profiled": ("d5d35dfd492e", "repair/relaxed@union")},
        "atf": {"static": "atf_d6353dc917d6", "profiled": "atf_d5d35dfd492e"},
        "forms": {"static": (16, 36), "profiled": (21, 4)},
        "prereg": {"8192x8192x512": {"T": 2048, "static": 38096, "profiled": 43600}},
    },
}
# Triton at-fences at the round-1 shapes (prediction: the round-1 profiles): (key, build, sha prefix, label)
TRITON_ROUND1 = [
    ("triton/matmul_persistent_subtile.sm_90a", "atf_d3a19a626f01", "d3a19a626f01", "optimize/relaxed", "h100"),
    ("triton/matmul_persistent_ws.sm_100a", "atf_d5d35dfd492e", "d5d35dfd492e", "repair/relaxed@union", "b200"),
    ("triton/attn_fwd_ws.sm_100a", "atf_5523c51dc6ec", "5523c51dc6ec", "repair/relaxed@union", "b200"),
    ("triton/matmul_persistent_ws.sm_100a", "atf_d6353dc917d6", "d6353dc917d6", "repair/relaxed", "b200"),
]
ROUND1_SHAPES = {"matmul": ["2048x2048x2048", "4096x4096x512", "1000x1992x1048"],
                 "attention": ["1x8x1024", "2x16x2048", "3x5x384"]}
PARTS = {"h100": ["gemm_fu_h100", "triton_fu_h100"], "b200": ["triton_fu_b200"]}


# ---------------------------------------------------------------------------------- raw job files

def files_of(raw_path: pathlib.Path) -> tuple[str, dict, dict]:
    raw = json.loads(pathlib.Path(raw_path).read_text())
    out = raw["status"]["output"]
    return raw["submission"]["gpu"], {k: v["text"] for k, v in out["files"].items()}, raw


def dest_of(name: str, results: pathlib.Path = RESULTS) -> pathlib.Path | None:
    """Where a worker file p7-fu/<suite>/<name_arch>/<file> goes (None: not a follow-up profile).
    Refuses anything that would land outside `results` or under results/p7-profiles|p7-atf."""
    parts = pathlib.PurePosixPath(name).parts
    if not parts or parts[0] != PREFIX:
        return None
    if len(parts) != 4 or any(p in ("", ".", "..") for p in parts) or not parts[3].endswith(".json"):
        raise ValueError(f"unexpected follow-up file {name!r}")
    q = (results / parts[1] / parts[2] / parts[3]).resolve()
    if not q.is_relative_to(results.resolve()) or any(q.is_relative_to(f.resolve()) for f in FORBIDDEN):
        raise ValueError(f"refused: {name} would be written to {q}")
    if parts[3] == "MAP.json":
        raise ValueError(f"refused: a worker file named MAP.json ({name})")
    return q


def unpack(files: dict, results: pathlib.Path = RESULTS) -> list[str]:
    written = []
    for name, text in sorted(files.items()):
        q = dest_of(name, results)
        if q is None:
            continue
        if not (q.parent / "MAP.json").is_file():
            raise ValueError(f"{name}: no MAP.json in {q.parent} (hw/p7/followup.py maps)")
        q.write_text(text)
        written.append(str(q.relative_to(ROOT)) if q.is_relative_to(ROOT) else str(q))
    return written


# ---------------------------------------------------------------------------------- C and closed forms

def warps_per_cta(ptx: str, entry: str) -> int:
    """32-thread warps of `entry` from its .reqntid / .maxntid directive (product of the dims)."""
    m = re.search(r"\.entry\s+" + re.escape(entry) + r"\s*\(", ptx)
    if not m:
        raise ValueError(f"no .entry {entry}")
    body = ptx[m.end():]
    end = body.find("{")
    d = re.search(r"\.(reqntid|maxntid)\s+([\d\s,]+)", body[:end] if end >= 0 else body)
    if not d:
        raise ValueError(f"{entry}: no .reqntid/.maxntid")
    n = 1
    for x in d.group(2).replace(",", " ").split():
        n *= int(x)
    if n % 32:
        raise ValueError(f"{entry}: {n} threads is not a whole number of warps")
    return n // 32


def ctas(profile_raw: dict, cmap_raw: dict, entry: str, warps: int) -> dict:
    """C from the entry block's counter: count / warps (every warp runs block 0 once)."""
    slots = [c["i"] for c in cmap_raw["counters"] if c["entry"] == entry and list(c["key"]) == ["block", 0]]
    if len(slots) != 1:
        raise ValueError(f"{entry}: {len(slots)} counters on block 0")
    n = int(profile_raw["counts"][slots[0]])
    return {"slot": slots[0], "count": n, "warps": warps, "C": n // warps, "exact": n % warps == 0,
            "varying": slots[0] in profile_raw.get("varying", [])}


def closed_form(form: tuple[int, int], T: int, C: int) -> int:
    a, b = form
    return a * T + b * C


# ---------------------------------------------------------------------------------- placement and scoring

def candidate(key: str, prefix: str) -> dict:
    hits = [c for c in json.loads(CANDIDATES.read_text())[key] if c["sha256"].startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"{key}: {len(hits)} candidates start with {prefix}")
    return hits[0]


_PLACED: dict = {}


def placed(key: str, label: str, sha: str):
    """(graphs, {entry: EntryResult}) of the output `sha` (re-placed as eval/p7_measured.predicted
    does: the round-1 profiles of the label's training shapes; the output's sha256 must match)."""
    if (key, label, sha) in _PLACED:
        return _PLACED[(key, label, sha)]
    import p7_measured
    from fencecut import dyncost, graph
    from fencecut.classify import module_symbols
    from fencecut.place import place_module
    from fencecut.ptx import parse
    suite, name = key.split("/")
    mod = parse((ROOT / "corpus/out" / f"{key}.ptx").read_text())
    syms = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(syms[0]), set(syms[1]))) for f in mod.entries()]
    names = [fg.func.name for fg in graphs]
    d = p7_measured.PROFILES / suite / name
    every = dyncost.load_profiles(sorted(p for p in d.glob("*.json") if p.name != "MAP.json"), d / "MAP.json")
    op, mode, train = p7_measured.parse_label(label)
    opts = {"keep_unqualified": True} if op == "optimize" else {}
    if train:
        ts = p7_measured.training_shapes(train, [p.shape for p in every])
        weights = dyncost.training([p for p in every if p.shape in ts], names)
        out, results = place_module(mod, graphs, mode, op, milp=False, profile=weights, train_shapes=ts, **opts)
    else:
        out, results = place_module(mod, graphs, mode, op, **opts)
    got = hashlib.sha256(out.encode() if isinstance(out, str) else out).hexdigest()
    if got != sha:
        raise ValueError(f"{key} {label}: re-placed output {got[:12]} != {sha[:12]}")
    _PLACED[(key, label, sha)] = (graphs, {r.entry: r for r in results})
    return _PLACED[(key, label, sha)]


def score(graphs, by_entry: dict, prof) -> dict:
    """Per-fence counts of the output's proxy fences under one profkeys.Profile (as
    p7_measured.predicted): {"total", "per_fence" (sorted), "by_entry", "varying_fences", "tiles"}."""
    from fencecut import dyncost
    from fencecut.profkeys import key_of_instr, key_of_site
    per, by_entry_n, varying = [], {}, 0
    for fg in graphs:
        res = by_entry.get(fg.func.name)
        if res is None:
            continue
        fences = dyncost.output_fences(fg, res)
        counts = prof.entry_counts(fg.func.name)
        vary = varying_keys(prof, fg.func.name)
        n = 0
        for part in dyncost.PARTS:
            for x in fences[part]:
                k = key_of_site(fg, x) if part == "added" else key_of_instr(fg, x)
                per.append(int(counts[k]))
                n += int(counts[k])
                if k in vary:
                    varying += 1
        if n or fences["added"] or fences["kept"] or fences["pinned"]:
            by_entry_n[fg.func.name] = n
    return {"total": sum(per), "per_fence": sorted(per), "by_entry": by_entry_n, "varying_fences": varying,
            "tiles": prof.tiles}


def varying_keys(prof, entry: str) -> set:
    """Keys of `entry` whose slot is listed as varying in the profile."""
    vary = set(prof.raw.get("varying") or [])
    return {k for k, i in prof.cmap.by_entry.get(entry, {}).items() if i in vary}


def fence_entry(graphs, by_entry: dict) -> str:
    """The one entry whose output has proxy fences (the kernel; coop_c1's reference_gemm has none)."""
    from fencecut import dyncost
    have = [fg.func.name for fg in graphs if fg.func.name in by_entry
            and any(dyncost.output_fences(fg, by_entry[fg.func.name])[p] for p in dyncost.PARTS)]
    if len(have) != 1:
        raise ValueError(f"{len(have)} entries with proxy fences: {have}")
    return have[0]


def measured(map_path: pathlib.Path, profile_path: pathlib.Path) -> dict:
    """At-fences counts of one profile: total, sorted per-fence counts, check, varying."""
    m = json.loads(pathlib.Path(map_path).read_text())
    sha = hashlib.sha256(pathlib.Path(map_path).read_bytes()).hexdigest()
    raw = json.loads(pathlib.Path(profile_path).read_text())
    if raw.get("map_sha256") != sha:
        raise ValueError(f"{profile_path}: taken with another map")
    slots = [c["i"] for c in m["counters"]]
    per = [int(raw["counts"][i]) for i in slots]
    return {"total": sum(per), "per_fence": sorted(per), "check_ok": bool(raw.get("check", {}).get("ok")),
            "varying": [i for i in raw.get("varying", []) if i in slots], "shape": raw["shape"]["name"]}


def multiset_diff(meas: list[int], pred: list[int]) -> tuple[dict, dict]:
    a, b = collections.Counter(meas), collections.Counter(pred)
    return dict(a - b), dict(b - a)


# ---------------------------------------------------------------------------------- sections

def prediction_table(results: pathlib.Path = RESULTS, kernels: dict = KERNELS) -> list[dict]:
    """Sections 1 and 2: one row per (kernel, new shape) with a profiling-copy profile."""
    from fencecut import dyncost
    rows = []
    for key, spec in kernels.items():
        suite, name = key.split("/")
        pdir = results / suite / f"{name}.prof"
        ptx = (ROOT / "corpus/out" / f"{key}.ptx").read_text()
        for shape, pre in spec["prereg"].items():
            ppath = pdir / f"{spec['gpu']}.{shape}.json"
            row = {"key": key, "gpu": spec["gpu"], "shape": shape, "profile": rel(ppath), "ok": False}
            rows.append(row)
            if not ppath.is_file():
                row["why"] = "no profiling-copy profile at this shape (missing or REJECTED)"
                continue
            prof = dyncost.load_profiles([ppath], pdir / "MAP.json")[0]
            row["profile_check_ok"] = bool(prof.raw.get("check", {}).get("ok"))
            row["varying_slots"] = list(prof.raw.get("varying") or [])
            T = prof.tiles
            row["T"] = T
            row["T_prereg"] = pre["T"]
            outs = {}
            entry = None
            for role, (prefix, label) in spec["outputs"].items():
                c = candidate(key, prefix)
                graphs, by_entry = placed(key, label, c["sha256"])
                entry = entry or fence_entry(graphs, by_entry)
                outs[role] = {"sha256": c["sha256"], "label": label, **score(graphs, by_entry, prof)}
            cc = ctas(prof.raw, prof.cmap.raw, entry, warps_per_cta(ptx, entry))
            C = cc["C"]
            row.update(entry=entry[:60], C=C, C_prereg=spec["C"], C_count=cc, C_differs=C != spec["C"])
            ok = cc["exact"] and not cc["varying"] and row["profile_check_ok"] and T == pre["T"]
            for role, o in outs.items():
                form = spec["forms"][role]
                o["closed_form"] = closed_form(form, T, C)
                o["closed_form_per_tile"] = str(Fraction(o["closed_form"], T))
                o["prereg"] = pre[role]
                o["per_tile"] = round(o["total"] / T, 3)
                o["scored_equals_closed_form"] = o["total"] == o["closed_form"]
                o["scored_equals_prereg"] = o["total"] == pre[role]
                ok = ok and o["scored_equals_closed_form"] and not o["varying_fences"]
                # section 2: the at-fences build of this output at this shape
                adir = results / suite / f"{name}.{spec['atf'][role]}"
                apath = adir / f"{spec['gpu']}.{shape}.json"
                if apath.is_file():
                    mv = measured(adir / "MAP.json", apath)
                    only_m, only_p = multiset_diff(mv["per_fence"], o["per_fence"])
                    o["at_fences"] = {"build": spec["atf"][role], "profile": rel(apath), "total": mv["total"],
                                      "fences": len(mv["per_fence"]), "predicted_fences": len(o["per_fence"]),
                                      "check_ok": mv["check_ok"], "varying": mv["varying"],
                                      "total_equal": mv["total"] == o["total"],
                                      "multiset_equal": mv["per_fence"] == o["per_fence"],
                                      "only_measured": only_m, "only_predicted": only_p}
                    o["at_fences"]["ok"] = (o["at_fences"]["multiset_equal"] and mv["check_ok"])
                else:
                    o["at_fences"] = {"build": spec["atf"][role], "ok": False,
                                      "why": "no at-fences profile at this shape (missing or REJECTED)"}
                ok = ok and o["at_fences"]["ok"]
            row["outputs"] = outs
            row["cheaper"] = min(outs, key=lambda r: outs[r]["total"]) if outs["static"]["total"] != outs["profiled"]["total"] else "tie"
            row["ok"] = ok
    return rows


def triton_round1(results: pathlib.Path = RESULTS, cases=TRITON_ROUND1, gpus=None) -> list[dict]:
    """Section 3: eval/p7_measured.compare on each Triton at-fences build at the round-1 shapes."""
    import p7_measured
    out = []
    for key, build, prefix, label, gpu in cases:
        if gpus is not None and gpu not in gpus:
            continue
        suite, name = key.split("/")
        fam = "attention" if "attn" in name else "matmul"
        d = results / suite / f"{name}.{build}"
        profs = [d / f"{gpu}.{s}.json" for s in ROUND1_SHAPES[fam]]
        c = candidate(key, prefix)
        row = {"key": key, "build": build, "gpu": gpu, "label": label, "sha256": c["sha256"],
               "pre_registered": prefix != "d6353dc917d6"}
        missing = [rel(p) for p in profs if not p.is_file()]
        if missing:
            row.update(ok=False, why=f"missing profiles: {missing}", shapes={})
        else:
            r = p7_measured.compare({"key": key, "label": label, "sha256": c["sha256"], "map": str(d / "MAP.json"),
                                     "profiles": [str(p) for p in profs]})
            row.update(ok=r["ok"], shapes=r["shapes"])
        out.append(row)
    return out


def gemm_gates(part: dict) -> dict:
    rows = []
    for c in part.get("cases", []):
        rows.append({"variant": c.get("variant"), "shape": "x".join(str(x) for x in c["shape"][:3]),
                     "pass": bool(c.get("pass")), "exact_ok": c.get("exact_ok"),
                     "reference_exact_ok": c.get("reference_exact_ok"),
                     "bitwise_equal_original": c.get("bitwise_equal_original"),
                     "reference_counts_zero": c.get("reference_counts_zero"),
                     "varying": c.get("varying"), "launches": c.get("launches"), "problems": c.get("problems")})
    return {"ok": bool(part.get("ok")) and bool(rows) and all(r["pass"] for r in rows),
            "sha256_ok": part.get("sha256_ok"), "cases": rows, "summary": part.get("summary"),
            "error": part.get("error")}


def triton_gates(part: dict) -> dict:
    kernels = {}
    for k, rec in part.get("kernels", {}).items():
        origs = rec.get("originals", {})
        inst = {}
        for lab, x in (rec.get("instrumented") or {}).items():
            inst[lab] = {"ok": x.get("ok"), "name_arch": x.get("name_arch"), "kind": x.get("kind"),
                         "shapes": {s: {kk: v.get(kk) for kk in ("ok", "launches", "varying", "bitwise_vs_original",
                                                                 "total", "file")}
                                    for s, v in x.get("shapes", {}).items()}}
        kernels[k] = {"ok": rec.get("ok"), "echo": (rec.get("echo") or {}).get("ok"),
                      "originals": origs.get("ok"),
                      "originals_shapes": {s: {"ok": v.get("ok"), "seeds_differ": v.get("seeds_differ"),
                                               "deterministic": all(c.get("deterministic") for c in v.get("seeds", {}).values()),
                                               "ref_ok": all(c.get("ref_ok") for c in v.get("seeds", {}).values())}
                                           for s, v in origs.get("shapes", {}).items()},
                      "instrumented": inst, "error": rec.get("error") or rec.get("fatal") or rec.get("skipped")}
    return {"ok": bool(part.get("ok")), "files_ok": part.get("files_ok"), "kernels": kernels,
            "harness_error": part.get("harness_error"), "fatal": part.get("fatal")}


def rel(p) -> str:
    p = pathlib.Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------------- main

def build_report(paths: list[pathlib.Path], results: pathlib.Path = RESULTS) -> dict:
    report = {"jobs": {}, "gates": {}, "written": [], "prediction": [], "triton_round1": []}
    gpus = []
    for path in paths:
        gpu, files, raw = files_of(path)
        gpus.append(gpu)
        env = json.loads(files.get("env.json", "{}"))
        ra = json.loads(files.get("run_all.json", "{}"))
        report["jobs"][gpu] = {"job": raw["submission"].get("job_id"), "seconds": raw["status"]["output"].get("duration_s"),
                               "gpu_uuid": env.get("gpu_uuid"), "gpu": env.get("nvidia_smi_L"),
                               "parts": {n: {"exit": v.get("exit"), "seconds": v.get("seconds"),
                                             "sha256_ok": v.get("sha256_ok"), "wrote_result": v.get("wrote_result")}
                                         for n, v in ra.get("parts", {}).items()}}
        report["written"] += unpack(files, results)
        g = report["gates"].setdefault(gpu, {})
        for pname in PARTS[gpu]:
            text = files.get(f"{pname}.json")
            if text is None:
                g[pname] = {"ok": False, "why": "no result file"}
                continue
            part = json.loads(text)
            g[pname] = gemm_gates(part) if pname.startswith("gemm") else triton_gates(part)
        g["run_all_ok"] = bool(ra.get("parts")) and all(v.get("exit") == 0 and v.get("sha256_ok") and v.get("wrote_result")
                                                        for v in ra["parts"].values())
    kernels = {k: v for k, v in KERNELS.items() if v["gpu"] in gpus}
    report["prediction"] = prediction_table(results, kernels)
    report["triton_round1"] = triton_round1(results, gpus=set(gpus))
    gates_ok = all(v["ok"] if isinstance(v, dict) else v for g in report["gates"].values() for v in g.values())
    report["ok"] = {"gates": gates_ok,
                    "prediction": bool(report["prediction"]) and all(r["ok"] for r in report["prediction"]),
                    "triton_round1": bool(report["triton_round1"]) and all(r["ok"] for r in report["triton_round1"])}
    return report


def markdown(report: dict) -> str:
    md = ["# Profiled placements on hardware, follow-up: large-tile shapes and Triton at-fences",
          "",
          "*Generated by `eval/p7_fu_report.py` from the raw Runpod job files. Rules: `results/p7-prereg.md`, "
          "Deviation 5. B200 provisional (one GPU). Counts are warp-executions in one launch.*",
          "",
          f"**Gates pass: {report['ok']['gates']}. Prediction checks pass: {report['ok']['prediction']}. "
          f"Triton at-fences at round-1 shapes = round-1 prediction: {report['ok']['triton_round1']}.**",
          "", "Jobs: " + ", ".join(f"{g} `{j['job']}` ({j['seconds']} s, {j['gpu_uuid']})" for g, j in report["jobs"].items()),
          "", "## 1. Deviation 5's predictions, scored under the new profiling-copy profile", "",
          "C = the kernel entry's block-0 counter / warps per CTA; T = output tiles. Closed form = re-evaluated "
          "with the measured C. Pre-registered = the numbers written with C = 132 (H100) / 148 (B200).", "",
          "| kernel | shape | T | C (pre-reg) | placement | scored | per tile | closed form | pre-registered | scored = form | cheaper |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["prediction"]:
        if "outputs" not in r:
            md.append(f"| {r['key']} | {r['shape']} | | | | {r.get('why')} | | | | | |")
            continue
        for role, o in r["outputs"].items():
            md.append(f"| {r['key'].split('/')[1]} | {r['shape']} | {r['T']} | {r['C']} ({r['C_prereg']}) | {role} "
                      f"{o['sha256'][:12]} | {o['total']:,}{' (varies)' if o['varying_fences'] else ''} | {o['per_tile']} | "
                      f"{o['closed_form']:,} ({o['closed_form_per_tile']}) | {o['prereg']:,} | "
                      f"{o['scored_equals_closed_form']} | {r['cheaper']} |")
    md += ["", "## 2. At-fences builds at the new shapes against the profiling-copy prediction", "",
           "| kernel | shape | build | measured total | predicted total | fences | per-fence multiset equal | output check | ok |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in report["prediction"]:
        for role, o in r.get("outputs", {}).items():
            a = o["at_fences"]
            if "total" not in a:
                md.append(f"| {r['key'].split('/')[1]} | {r['shape']} | {a['build']} | {a.get('why')} | {o['total']:,} | | | | False |")
                continue
            md.append(f"| {r['key'].split('/')[1]} | {r['shape']} | {a['build']} ({role}) | {a['total']:,} | {o['total']:,} | "
                      f"{a['fences']}/{a['predicted_fences']} | {a['multiset_equal']}"
                      + ("" if a["multiset_equal"] else f" (only measured {a['only_measured']}, only predicted {a['only_predicted']})")
                      + f" | {a['check_ok']} | {a['ok']} |")
    md += ["", "## 3. Triton at-fences at the round-1 shapes (prediction: the round-1 profiles, `eval/p7_measured.compare`)", "",
           "| GPU | kernel | build | label | pre-registered | shape | measured | predicted | fences | ok |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["triton_round1"]:
        if not r["shapes"]:
            md.append(f"| {r['gpu']} | {r['key']} | {r['build']} | {r['label']} | {r['pre_registered']} | | {r.get('why')} | | | False |")
        for s, v in r["shapes"].items():
            md.append(f"| {r['gpu']} | {r['key'].split('/')[1]} | {r['build']} | {r['label']} | {r['pre_registered']} | {s} | "
                      f"{v.get('measured_total')} | {v.get('predicted_total')} | {v.get('fences')}/{v.get('predicted_fences')} | {v['ok']} |")
    md += ["", "## 4. Gates", ""]
    for gpu, g in report["gates"].items():
        j = report["jobs"].get(gpu, {})
        md.append(f"- **{gpu}**: run_all (every part exit 0, sha256 ok, result written): {g.get('run_all_ok')}; "
                  + ", ".join(f"{n} {v['exit']} in {v['seconds']} s" for n, v in j.get("parts", {}).items()))
        for pname, v in g.items():
            if pname == "run_all_ok":
                continue
            if pname.startswith("gemm"):
                md.append(f"  - {pname}: ok {v['ok']}; " + "; ".join(
                    f"{c['variant']} {c['shape']}: pass {c['pass']} (exact {c['exact_ok']}, d_hash = original "
                    f"{c['bitwise_equal_original']}, original counters zero {c['reference_counts_zero']}, "
                    f"varying slots {c['varying']})" for c in v.get("cases", [])))
            else:
                for k, kv in v.get("kernels", {}).items():
                    md.append(f"  - {pname} {k}: ok {kv['ok']}; echo {kv['echo']}; originals {kv['originals']} "
                              + str({s: x['ok'] for s, x in kv['originals_shapes'].items()}))
                    for lab, x in kv["instrumented"].items():
                        md.append(f"    - {lab} ({x['kind']}): ok {x['ok']}; " + "; ".join(
                            f"{s}: ok {y['ok']}, launches {y['launches']}, bitwise = original {y['bitwise_vs_original']}, "
                            f"varying {y['varying']}" for s, y in x["shapes"].items()))
    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    paths = [pathlib.Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        raise SystemExit(__doc__)
    report = build_report(paths)
    (ROOT / "results/profiled-hw-followup.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    md = markdown(report)
    (ROOT / "results/profiled-hw-followup.md").write_text(md)
    print(md)
    return 0 if all(report["ok"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
