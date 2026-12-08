#!/usr/bin/env python3
"""P8 Part 6: precision of the checker on the current real-code corpus (`personal/p8-plan.md`).

    .venv/bin/python eval/precision.py --check          # coverage gate (exit 1 on a gap or an orphan)
    .venv/bin/python eval/precision.py --md             # writes results/known-bugs-precision.md
    .venv/bin/python eval/precision.py --port           # re-runs P3's grouping, checks every P3 row
    .venv/bin/python eval/precision.py --block after-builds --ptx corpus/out/bugs/*/after.*.ptx
                                                        # (wave 3) the merged after-builds' block

Inputs: `results/known-bugs-checker.jsonl` (`scripts/check_corpus.py` on the real-code suites cutlass,
triton, tilelang and bughunt; not litmus or synthetic) and the hand triage `results/known-bugs-triage.json`.

Scope (plan D5). CTA-scope findings of Relaxed (tier 1: every relaxed finding) and the Strict-only
findings (tier 2: a strict finding restricted to its tier-2 sources, i.e. the strict sources that
are in no relaxed CTA finding of the entry; a strict finding with none is dropped). Issuer is not
triaged (about 700 real-code groups). Cluster-scope findings are out of model (F8): counted, never
grouped.

Site group key (one record of the triage file; stable across reruns of the same version, since it
holds no layer, no hint tags, no signature index and no PTX line):
    codebase     cutlass | triton | tilelang | thunderkittens | deepgemm | fa3, from the file path
                 (`bug:<id>` for corpus/out/bugs/<id>/..., the after-builds block)
    reading      relaxed (tier 1) | strict (tier 2)
    kind         the finding's kind: pair (relaxed); handoff / same-thread / unfixable (strict)
    cls          w->async-r | r->async-w | w->async-w
    src_family   op family (SOURCE_FAMILY) of the group's first source
    src_frame    first user frame (`first_user_frame`) of the first source
    tgt_family   op family of the target: a sink family, or a release family for Strict hand-offs
    tgt_frame    first user frame of the target
    one_location_only   the finding has the `one-location-only` tag
"First source" is the smallest PTX line among the finding's (tier-filtered) sources: the jsonl keeps
the whole inlining chain for exactly that source. The alternative, the sorted set of every source's
frame, gave 179 Relaxed groups instead of 163 on the 2026-12-06 corpus (175 groups in all with the 12 Strict-only ones), splitting findings that the hand
triage reads together; the record lists every source's innermost line (`source_sites`) instead.
A group's category is the most serious verdict over all its pairs (candidate > known-issue >
model-only > false positive): one real pair makes the report real.

Op families (`SOURCE_FAMILY`, `sink_family`):
    sources  st, stmatrix, generic st -> st;  ld, ldmatrix -> ld;  atom, red -> atom;
             cp.async (non-bulk) and cp.async.mbarrier.arrive (a cpasync_mbar source) -> cp.async;
             tcgen05.alloc -> tmem_alloc
    sinks    cp.async.bulk.tensor into shared -> tma_load; out of shared -> tma_store;
             other cp.async.bulk / cp.reduce.async.bulk -> bulk; wgmma.mma_async -> wgmma;
             tcgen05.mma / tcgen05.cp -> tcgen05; clusterlaunchcontrol.try_cancel -> clc
    releases bar.sync / barrier.sync / bar.red -> bar.sync; bar.arrive / barrier.arrive -> bar.arrive;
             bar.warp.sync -> bar.warp; mbarrier.arrive* -> mbarrier.arrive;
             cp.async.mbarrier.arrive -> cp.async.mbarrier.arrive; tcgen05.commit -> tcgen05.commit;
             anything else -> its first two opcode parts

First user frame (`first_user_frame`): walk the instruction's `.loc` chain from the innermost frame
outward and take the first frame that is not library code (`is_library`):
    - absolute paths (the toolkit, /usr/ and /opt/);
    - CuTe and CUTLASS headers anywhere (`include/cute/`, `include/cutlass/`), except that for the
      cutlass code base, whose kernels are the library's own collectives and kernels, a header under
      a `collective/` or `kernel/` directory is user code (the collective or kernel header line);
    - TileLang `tl_templates/`; ThunderKittens `include/` and `prototype/` (kittens and lcsf);
    - DeepGEMM `deep_gemm/include/deep_gemm/` except `impls/`;
    - FA3's wrappers `hopper/utils.h`, `hopper/named_barrier.hpp`, `hopper/sm90_pipeline_no_cluster.hpp`.
If every frame is library code, the outermost frame; '' if the instruction has no `.loc`. Paths are
canonical (`canon_path`): relative to `third_party/` (CUTLASS-example modules, whose root is the
CUTLASS tree, get `cutlass/`), TileLang venv template paths cut to `tl_templates/...` (plan D6).
Caveat (P3 method note 1): frames past a shared helper can be stale (ex71's epilogue reads show
`sm100_epilogue_tma_warpspecialized.hpp:771`, the TMA-store `copy` line); the key is still
deterministic, and the record's evidence cites the real line.

Categories (`CATEGORIES`): candidate, known-issue, model-only (with `model_only_reason`),
fp-disjoint, fp-infeasible, fenced-on-route, unresolved-sync (also "undecided: ..."),
one-location (a one-location-only group: the address analysis proves the regions disjoint, so the
pair exists only under the one-location abstraction), out-of-model. False positives carry a `cause`.

After-builds block (wave 3, plan Part 6 / decision U3; `--block after-builds`): the merged afters of the bug
corpus, labelled "fix-commit versions, not current releases". The checker output goes to
`results/known-bugs-checker-after.jsonl`; `site_marks` (fencecut.fixdiff.finding_hits_site with each bug's own record,
version from the file name) writes `results/known-bugs-checker-after-sites.json`, and the marked findings (the bug sites,
scored by eval/bugcorpus.py) are left out of the block's groups (`site_groups(..., marks, "drop")`). Records live
in `results/known-bugs-triage-after.json` (built by scripts/p8_build_triage_after.py), so the main gate is untouched; the
block may hold `untriaged` records (time box, never guessed) and the extra cause `warp-hub` (AFTER_CAUSES).
`--md` appends the block's section to known-bugs-precision.md after the main block.

Precision (per code base, in site groups; pairs shown alongside):
    text-level = (candidate + known-issue + model-only) / (those + FP)
    bug-level  = (candidate + known-issue) / (same denominator)
    FP = fp-disjoint + fp-infeasible + fenced-on-route + unresolved-sync + one-location;
    out-of-model is shown apart and is in neither number.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
JSONL = RESULTS / "known-bugs-checker.jsonl"
TRIAGE = RESULTS / "known-bugs-triage.json"
MD = RESULTS / "known-bugs-precision.md"
P3_MD = RESULTS / "checker-triage.md"
AFTER_JSONL = RESULTS / "known-bugs-checker-after.jsonl"
AFTER_SITES = RESULTS / "known-bugs-checker-after-sites.json"   # site_marks: the bug-site findings
TRIAGE_AFTER = RESULTS / "known-bugs-triage-after.json"         # the after-builds block's records

REAL_SUITES = ("cutlass", "triton", "tilelang", "bughunt")
CODEBASES = ("cutlass", "triton", "tilelang", "thunderkittens", "deepgemm", "fa3")
BLOCKS = ("current", "after-builds")

CATEGORIES = ("candidate", "known-issue", "model-only", "fp-disjoint", "fp-infeasible",
              "fenced-on-route", "unresolved-sync", "one-location", "out-of-model")
REAL_CATEGORIES = ("candidate", "known-issue", "model-only")
BUG_CATEGORIES = ("candidate", "known-issue")
FP_CATEGORIES = ("fp-disjoint", "fp-infeasible", "fenced-on-route", "unresolved-sync", "one-location")
MODEL_ONLY_REASONS = ("reg-consumed", "issuer-side-fence", "cpasync-completed", "other")
CAUSES = ("bar0-hub", "mbar-hub", "named-barrier-wildcard", "one-location", "branch-correlation", "other")
AFTER_CAUSES = CAUSES + ("warp-hub",)   # after-builds block only (B3: the one bar.warp.sync hub)
HW_WINDOW = ("yes", "no", "unknown")
SEVERITY = {c: i for i, c in enumerate(("candidate", "known-issue", "model-only"))}

KEY_FIELDS = ("codebase", "reading", "kind", "cls", "src_family", "src_frame", "tgt_family",
              "tgt_frame", "one_location_only")


# ------------------------------------------------------------------------------- paths and frames

def codebase(file: str) -> str | None:
    """The code base of a checked PTX file (corpus-relative path), None for litmus/synthetic."""
    parts = pathlib.PurePosixPath(file).parts
    i = next((k for k in range(len(parts) - 1) if parts[k:k + 2] == ("corpus", "out")), None)
    if i is None or i + 2 >= len(parts):
        return None
    suite, name = parts[i + 2], parts[-1]
    if suite in ("cutlass", "triton", "tilelang"):
        return suite
    if suite == "bughunt":
        for prefix, cb in (("tk_", "thunderkittens"), ("deepgemm", "deepgemm"), ("fa3", "fa3")):
            if name.startswith(prefix):
                return cb
        return "bughunt"
    if suite == "bugs" and i + 3 < len(parts) - 1:
        return f"bug:{parts[i + 3]}"
    return None


def canon_path(path: str) -> str:
    """A path that does not depend on the module's common source root (srcloc.where/frame_list
    print paths relative to it, and the root differs between modules)."""
    p = os.path.normpath(path)
    if p.startswith("/"):
        return p
    if p.startswith("third_party/"):
        p = p[len("third_party/"):]
    m = re.search(r"(?:^|/)(tl_templates/.*)$", p)
    if m:
        return m.group(1)
    if p.startswith(("include/", "examples/", "tools/")):     # a module rooted at the CUTLASS tree
        return "cutlass/" + p
    return p


def canon_frame(frame: str) -> str:
    path, _, line = frame.rpartition(":")
    return f"{canon_path(path)}:{line}" if path else frame


FA3_WRAPPERS = ("flash-attention/hopper/utils.h", "flash-attention/hopper/named_barrier.hpp",
                "flash-attention/hopper/sm90_pipeline_no_cluster.hpp")


def is_library(path: str, cb: str) -> bool:
    """Library (or toolkit) code, by canonical path; see the module docstring."""
    if path.startswith("/"):
        return True
    if "include/cute/" in path or path.startswith("cute/"):
        return True
    if "include/cutlass/" in path:
        return not (cb == "cutlass" and re.search(r"/(collective|kernel)/", path))
    if path.startswith("tl_templates/") or "/tl_templates/" in path:
        return True
    if path.startswith(("thunderkittens/include/", "thunderkittens/prototype/")):
        return True
    if "deep_gemm/include/deep_gemm/" in path:
        return "/impls/" not in path
    return path.startswith(FA3_WRAPPERS)


def first_user_frame(frames: list[str], cb: str) -> str:
    """The first frame, innermost outward, that is not library code; the outermost if all are;
    '' for none. Frames are 'path:line' strings (cli.frame_list), innermost first."""
    fr = [canon_frame(f) for f in frames if f]
    for f in fr:
        if not is_library(f.rpartition(":")[0], cb):
            return f
    return fr[-1] if fr else ""


# ------------------------------------------------------------------------------------ op families

def source_family(op: str) -> str:
    if op.startswith("cp.async"):                    # non-bulk cp.async, or its mbarrier arrive
        return "cp.async"
    if op.startswith("tcgen05.alloc"):
        return "tmem_alloc"
    base = op.split(".")[0]
    return {"stmatrix": "st", "ldmatrix": "ld", "red": "atom"}.get(base, base)


def _bulk_dir(op: str) -> tuple[bool, bool]:
    spaces = [p for p in op.split(".") if p == "global" or p.startswith("shared")]
    dst, src = (spaces + [None, None])[:2]
    return bool(dst and dst.startswith("shared")), bool(src and src.startswith("shared"))


def is_sink_op(op: str) -> bool:
    return (op.startswith(("cp.async.bulk", "cp.reduce.async.bulk", "wgmma.mma_async", "tcgen05.mma",
                           "tcgen05.cp", "clusterlaunchcontrol.try_cancel"))
            and not any(p in op.split(".") for p in ("prefetch", "commit_group"))
            and not any(p.startswith("wait_group") for p in op.split(".")))


def sink_family(op: str) -> str:
    """Family of a target: a sink family for an async op, else the release family."""
    if not is_sink_op(op):
        return release_family(op)
    if op.startswith("cp.async.bulk.tensor"):
        w, r = _bulk_dir(op)
        return "tma_load" if w and not r else ("tma_store" if r and not w else "bulk")
    if op.startswith(("cp.async.bulk", "cp.reduce.async.bulk")):
        return "bulk"
    if op.startswith("wgmma"):
        return "wgmma"
    if op.startswith("tcgen05"):
        return "tcgen05"
    return "clc"


def release_family(op: str) -> str:
    parts = op.split(".")
    if parts[0] in ("bar", "barrier"):
        rest = [p for p in parts[1:] if p not in ("cta", "aligned")]
        if rest[:1] == ["warp"]:
            return "bar.warp"
        if rest[:1] == ["arrive"]:
            return "bar.arrive"
        return "bar.sync"
    if op.startswith("cp.async.mbarrier.arrive"):
        return "cp.async.mbarrier.arrive"
    if op.startswith("mbarrier.arrive"):
        return "mbarrier.arrive"
    if op.startswith("tcgen05.commit"):
        return "tcgen05.commit"
    return ".".join(parts[:2])


# --------------------------------------------------------------------------------- units and keys

def iter_entries(path: pathlib.Path = JSONL):
    """The real-code jsonl lines (cli.report_json rows) with their code base."""
    with open(path) as fh:
        for line in fh:
            row = json.loads(line)
            cb = codebase(row["file"])
            if cb is not None:
                yield cb, row


def iter_units(path: pathlib.Path = JSONL, scope: str | None = "cta", marks: dict | None = None):
    """One unit per triaged finding: every relaxed finding (tier 1) and every strict finding
    restricted to its tier-2 sources (dropped if none). scope=None keeps cluster findings too.
    `marks` (after-builds block, `site_marks`): file -> entry -> finding index -> site names; a
    marked unit carries them in "sites" (a bug-site finding, scored by the recall scorer)."""
    for cb, row in iter_entries(path):
        ins, sets = row["instrs"], row["source_sets"]
        em = (marks or {}).get(row["file"], {}).get(row["entry"], {})
        for i, f in enumerate(row["findings"]):
            if f["reading"] not in ("relaxed", "strict") or (scope and f["scope"] != scope):
                continue
            srcs = sets[f["sources"]]
            if f["reading"] == "strict":
                srcs = [s for s in srcs if ins[str(s)].get("tier") == 2]
                if not srcs:
                    continue
            yield {"codebase": cb, "file": row["file"], "entry": row["entry"], "f": f,
                   "srcs": srcs, "ins": ins, "sites": em.get(str(i), [])}


def unit_key(u: dict) -> tuple:
    f, ins, cb = u["f"], u["ins"], u["codebase"]
    t, s = ins[str(f["target"])], ins[str(u["srcs"][0])]
    return (cb, f["reading"], f["kind"], f["cls"],
            source_family(s["op"]), first_user_frame(s.get("frames") or [s["where"]], cb),
            sink_family(t["op"]), first_user_frame(t.get("frames") or [t["where"]], cb),
            "one-location-only" in f["tags"])


def key_dict(key: tuple) -> dict:
    return dict(zip(KEY_FIELDS, key))


def key_of_record(rec: dict) -> tuple:
    return tuple(rec["key"][k] for k in KEY_FIELDS)


def key_str(key: tuple) -> str:
    d = key_dict(key)
    return (f"{d['codebase']}|{d['reading']}|{d['kind']}|{d['cls']}|{d['src_family']}@{d['src_frame']}"
            f"|{d['tgt_family']}@{d['tgt_frame']}" + ("|one-location-only" if d["one_location_only"] else ""))


def short_name(file: str) -> str:
    return pathlib.PurePosixPath(file).name.removesuffix(".ptx")


def site_groups(path: pathlib.Path = JSONL, marks: dict | None = None,
                sites: str = "keep") -> dict[tuple, dict]:
    """key -> stats of the site group: files, entries, findings, pairs, layers, tags, hints, the
    innermost lines of every source, and one example finding. With `marks`, sites="drop" leaves
    out the bug-site units (the background only) and sites="only" keeps only them."""
    groups: dict[tuple, dict] = {}
    for u in iter_units(path, marks=marks):
        if (sites == "drop" and u["sites"]) or (sites == "only" and not u["sites"]):
            continue
        k = unit_key(u)
        g = groups.setdefault(k, {"files": set(), "entries": set(), "findings": 0, "pairs": 0,
                                  "layers": Counter(), "tags": set(), "hints": Counter(),
                                  "source_sites": set(), "examples": [], "bug_sites": set()})
        f, ins = u["f"], u["ins"]
        g["bug_sites"].update(u["sites"])
        g["files"].add(short_name(u["file"]))
        g["entries"].add((u["file"], u["entry"]))
        g["findings"] += 1
        g["pairs"] += len(u["srcs"])
        g["layers"][f["layer"]] += 1
        g["tags"].update(f["tags"])
        g["hints"][f["triage"]] += 1
        g["source_sites"].update(canon_frame(ins[str(s)]["where"]) for s in u["srcs"])
        if len(g["examples"]) < 2 and short_name(u["file"]) not in {e["file"] for e in g["examples"]}:
            g["examples"].append({"file": short_name(u["file"]), "entry": u["entry"][:80],
                                  "target": f["target"], "first_source": u["srcs"][0],
                                  "layer": f["layer"], "witness": f["witness"]})
    return groups


def cluster_counts(path: pathlib.Path = JSONL, marks: dict | None = None) -> dict[str, Counter]:
    """Cluster-scope (out-of-model) relaxed/strict findings per code base: findings and pairs
    (with `marks`, the bug-site findings are left out)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for u in iter_units(path, scope=None, marks=marks):
        if u["f"]["scope"] == "cluster" and not u["sites"]:
            out[u["codebase"]]["findings"] += 1
            out[u["codebase"]]["pairs"] += len(u["srcs"])
    return out


# ------------------------------------------------------------------------------- P3 reproduction

P3_LIB = ("cute/", "cutlass/arch/", "tl_templates/")


def _p3_library(path: str) -> bool:
    return path.startswith("/") or any(("/" + x) in "/" + path for x in P3_LIB)


def p3_site(frames: list[str]) -> str:
    """P3's site: the first frame of the inlining chain outside cute/, cutlass/arch/, tl_templates/
    and the CUDA headers (checker-triage.md, Grouping); innermost if all are."""
    fr = [canon_frame(f) for f in frames if f]
    return next((f for f in fr if not _p3_library(f.rpartition(":")[0])), fr[0] if fr else "")


def p3_ops(op: str, finding_kind: str, source: bool) -> str:
    """P3's op names ('st', 'ldmatrix', 'cp.async.mbar', 'tma_load', 'tcgen05.mma', 'bar.sync', ...)."""
    if source:
        if op.startswith("cp.async.mbarrier.arrive"):
            return "cp.async.mbar"
        if op.startswith("cp.async"):
            return "cp.async"
        return "tmem_alloc" if op.startswith("tcgen05.alloc") else op.split(".")[0]
    if finding_kind != "handoff" and is_sink_op(op):
        fam = sink_family(op)
        return {"tcgen05": "tcgen05.mma" if op.startswith("tcgen05.mma") else "tcgen05.cp",
                "clc": "clusterlaunchcontrol", "bulk": "bulk"}.get(fam, fam)
    return ".".join(op.split(".")[:2])


def p3_rows(path: pathlib.Path = JSONL) -> dict[tuple, list]:
    """Re-implementation of P3's grouping (checker-triage.md, "Grouping"): findings -> signatures
    (reading, kind, cls, layer, tags, scope, source ops, target op, innermost target .loc, innermost
    source .locs) -> rows (PTX files of the signature, reading, cls, layer, scope, source ops, source
    site, target op, target site, one-location-only). Sites are those of the signature's first
    finding (P3 read them from the signature's example), with the first source as the source site.
    Code bases cutlass/triton/tilelang only (bughunt was triaged in bughunt*.md)."""
    sigs: dict[tuple, list] = defaultdict(list)
    for u in iter_units(path, scope=None):
        if u["codebase"] not in ("cutlass", "triton", "tilelang"):
            continue
        f, ins = u["f"], u["ins"]
        t = ins[str(f["target"])]
        sk = (f["reading"], f["kind"], f["cls"], f["layer"], tuple(f["tags"]), f["scope"],
              tuple(sorted({p3_ops(ins[str(s)]["op"], f["kind"], True) for s in u["srcs"]})),
              p3_ops(t["op"], f["kind"], False), canon_frame(t["where"]),
              tuple(sorted({canon_frame(ins[str(s)]["where"]) for s in u["srcs"]})))
        sigs[sk].append(u)
    rows: dict[tuple, list] = defaultdict(list)
    for sk, us in sigs.items():
        u0 = us[0]
        t, s = u0["ins"][str(u0["f"]["target"])], u0["ins"][str(u0["srcs"][0])]
        rk = (frozenset(short_name(u["file"]) for u in us), sk[0], sk[2], sk[3], sk[5], sk[6],
              p3_site(s.get("frames") or [s["where"]]), sk[7], p3_site(t.get("frames") or [t["where"]]),
              "one-location-only" in sk[4])
        rows[rk].extend(us)
    return rows


def p3_md_rows(path: pathlib.Path = P3_MD) -> list[dict]:
    """Table A and Table B of checker-triage.md, one dict per row."""
    out = []
    for line in path.read_text().splitlines():
        if not re.match(r"^\| [AB]\d+[a-z]? \|", line):
            continue
        c = [x.strip() for x in line.strip().strip("|").split(" | ")]
        kern, part = c[1], None
        m = re.search(r"\((persistent|individual) entries\)", kern)
        if m:
            part, kern = m.group(1), kern[:m.start()].strip()
        cl = c[2].split()
        src_ops, tgt_op = c[3].split(" → ")
        out.append({"row": c[0], "table": c[0][0], "files": frozenset(k.strip() for k in kern.split(",")),
                    "part": part, "cls": cl[0], "layer": cl[1],
                    "scope": "cluster" if "cluster" in cl[2:] else "cta",
                    "src_ops": tuple(sorted(src_ops.split("+"))), "tgt_op": tgt_op,
                    "pairs": int(c[5]), "findings": int(c[6]), "entries": int(c[7]), "tags": c[8],
                    "hint": c[9], "hand": c[10].strip("*"), "evidence": c[11], "reason": c[12]})
    return out


def p3_aliases(path: pathlib.Path = P3_MD) -> dict[str, str]:
    text = path.read_text()
    m = re.search(r"\*\*Path aliases\.\*\*(.*?)`PTX a", text, re.S)
    out, prev = {}, ""
    for alias, p in re.findall(r"`(\w+)` `([^`]+)`", m.group(1) if m else ""):
        if p.startswith("…/"):
            p = os.path.dirname(os.path.dirname(prev)) + "/" + p[2:]
        out[alias] = p
        prev = p
    return out


def mentions(text: str, site: str, aliases: dict[str, str]) -> bool:
    """Whether a P3 evidence cell cites `site` (by basename, by alias, or as a bare `:line`)."""
    path, _, line = site.rpartition(":")
    forms = {f"{os.path.basename(path)}:{line}"} | {f"{a}:{line}" for a, p in aliases.items()
                                                    if path.endswith(p)}
    return any(x in text for x in forms) or f"`:{line}`" in text or f"`:{line}/" in text


def ex77_part(entry: str) -> str | None:
    return "persistent" if "Persistent" in entry else ("individual" if "Individual" in entry else None)


def row_counts(units: list) -> tuple[int, int, int]:
    """(pairs, findings, entries) as P3 counted them."""
    return (sum(len(u["srcs"]) for u in units), len(units), len({(u["file"], u["entry"]) for u in units}))


def port_p3(path: pathlib.Path = JSONL, md_path: pathlib.Path = P3_MD) -> dict:
    """Match every P3 row to the rows recomputed from `path`. A row reproduces when exactly one
    recomputed row has its files, reading, cls, layer, scope, ops, one-location flag and its
    pairs/findings/entries (ex77 rows: the entries of their scheduler kind); ties are broken by the
    target (then source) site cited in the row's evidence. Returns {row id: {"md": row, "units":
    [...] or None, "why": ...}} plus the recomputed rows no P3 row claims (key "_unclaimed")."""
    rows, md, aliases = p3_rows(path), p3_md_rows(md_path), p3_aliases(md_path)
    out, claimed = {}, defaultdict(list)
    for m in md:
        reading = "relaxed" if m["table"] == "A" else "strict"
        onelo = m["row"].endswith("o") or "one-location-only" in m["tags"]
        want = (m["pairs"], m["findings"], m["entries"])
        hits = []
        for k, us in rows.items():
            if (k[0], k[1], k[2], k[3], k[4], k[5], k[7], k[9]) != (
                    m["files"], reading, m["cls"], m["layer"], m["scope"], m["src_ops"], m["tgt_op"], onelo):
                continue
            sub = [u for u in us if ex77_part(u["entry"]) == m["part"]] if m["part"] else us
            if row_counts(sub) == want:
                hits.append((k, sub))
        for pos in (8, 6):                                     # tie-break: target site, source site
            if len(hits) > 1:
                cited = [h for h in hits if mentions(m["evidence"], h[0][pos], aliases)]
                hits = cited or hits
        if len(hits) == 1:
            out[m["row"]] = {"md": m, "units": hits[0][1], "row_key": hits[0][0], "why": "reproduced"}
            claimed[hits[0][0]].append(m["row"])
        else:
            out[m["row"]] = {"md": m, "units": None, "row_key": None,
                             "why": f"{len(hits)} recomputed rows match"}
    out["_unclaimed"] = [k for k in rows if k not in claimed]
    out["_shared"] = {k: v for k, v in claimed.items() if len(v) > 1
                      and not all(out[r]["md"]["part"] for r in v)}
    return out


# ------------------------------------------------------------------------------------- the gate

def load_triage(path: pathlib.Path = TRIAGE) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def validate_record(rec: dict) -> list[str]:
    """Field-level problems of one record."""
    errs, ks = [], rec.get("key_str", "?")
    if set(rec.get("key", {})) != set(KEY_FIELDS):
        return [f"{ks}: key fields {sorted(rec.get('key', {}))}"]
    if rec.get("block", "current") not in BLOCKS:
        errs.append(f"{ks}: block {rec.get('block')}")
    cat = rec.get("category")
    if cat == "untriaged" and rec.get("block") == "after-builds":
        pass                    # the after-builds block may leave groups untriaged (time box), never guessed
    elif cat not in CATEGORIES:
        errs.append(f"{ks}: category {cat!r}")
    if cat == "model-only" and rec.get("model_only_reason") not in MODEL_ONLY_REASONS:
        errs.append(f"{ks}: model_only_reason {rec.get('model_only_reason')!r}")
    causes = AFTER_CAUSES if rec.get("block") == "after-builds" else CAUSES
    if cat in FP_CATEGORIES and rec.get("cause") not in causes:
        errs.append(f"{ks}: cause {rec.get('cause')!r}")
    if rec.get("hw_window", "unknown") not in HW_WINDOW:
        errs.append(f"{ks}: hw_window {rec.get('hw_window')!r}")
    for f in ("reason", "source", "checked_by"):
        if not rec.get(f):
            errs.append(f"{ks}: no {f}")
    if rec["key"]["one_location_only"] and cat not in FP_CATEGORIES:
        errs.append(f"{ks}: one-location-only group must be a false positive, not {cat}")
    return errs


def coverage(groups: dict, records: list[dict], block: str = "current") -> dict:
    """Missing groups, orphan records, duplicate records and record problems for one block."""
    recs = [r for r in records if r.get("block", "current") == block]
    by_key: dict[tuple, list] = defaultdict(list)
    for r in recs:
        by_key[key_of_record(r)].append(r)
    return {"missing": [k for k in groups if k not in by_key],
            "orphans": [k for k in by_key if k not in groups],
            "duplicates": [k for k, v in by_key.items() if len(v) > 1],
            "invalid": [e for r in recs for e in validate_record(r)],
            "stale_counts": [k for k, v in by_key.items() if k in groups and len(v) == 1
                             and (v[0].get("pairs"), v[0].get("findings"))
                             != (groups[k]["pairs"], groups[k]["findings"])]}


def run_check(jsonl: pathlib.Path, triage: pathlib.Path, block: str = "current",
              marks: dict | None = None) -> int:
    groups = site_groups(jsonl, marks, "drop") if block == "after-builds" else site_groups(jsonl)
    cov = coverage(groups, load_triage(triage), block)
    bad = cov["missing"] or cov["orphans"] or cov["duplicates"] or cov["invalid"]
    print(f"[{block}] {len(groups)} site groups in {jsonl.name}; "
          f"missing {len(cov['missing'])}, orphans {len(cov['orphans'])}, "
          f"duplicates {len(cov['duplicates'])}, invalid {len(cov['invalid'])}, "
          f"stale counts {len(cov['stale_counts'])} (warning)")
    for name in ("missing", "orphans", "duplicates", "stale_counts"):
        for k in cov[name][:20]:
            print(f"  {name}: {key_str(k)}")
    for e in cov["invalid"][:20]:
        print(f"  invalid: {e}")
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


# ------------------------------------------------------------------------------------ precision

def precision(counts: Counter) -> dict:
    """The two precision numbers from category counts (site groups or pairs)."""
    real = sum(counts[c] for c in REAL_CATEGORIES)
    bug = sum(counts[c] for c in BUG_CATEGORIES)
    fp = sum(counts[c] for c in FP_CATEGORIES)
    den = real + fp
    return {"real": real, "bug": bug, "fp": fp, "denominator": den,
            "out_of_model": counts["out-of-model"],
            "text_level": real / den if den else None, "bug_level": bug / den if den else None}


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.0f} %"


def write_md(jsonl: pathlib.Path = JSONL, triage: pathlib.Path = TRIAGE, out: pathlib.Path = MD) -> None:
    groups = site_groups(jsonl)
    records = load_triage(triage)
    cur = {key_of_record(r): r for r in records if r.get("block", "current") == "current"}
    cov = coverage(groups, records)
    clusters = cluster_counts(jsonl)
    by_cb: dict[str, list] = defaultdict(list)
    for k, g in groups.items():
        by_cb[k[0]].append((k, g, cur.get(k)))
    L = ["# Checker precision on the current corpus",
         "",
         "*Generated by `.venv/bin/python eval/precision.py --md` from `results/known-bugs-checker.jsonl` and the "
         "hand triage `results/known-bugs-triage.json`. Do not edit by hand.*",
         "",
         "**Scope.** Real code only (CUTLASS v4.9.0, Triton 3.9.0, TileLang 0.1.16 plus the 0.1.14 #2634 "
         "reproducer, ThunderKittens, DeepGEMM, FA3); every CTA-scope Relaxed finding (tier 1) and every "
         "Strict-only source (tier 2). **Issuer (MI) findings are not triaged** (plan D5: about 700 "
         "real-code groups); cluster-scope findings are out of model and only counted. A site group is "
         "(code base, reading, kind, class, source op family and first user frame, target op family and "
         "first user frame, one-location-only); its category is the most serious verdict over its pairs. "
         "The key rules are in `eval/precision.py`'s docstring.",
         "",
         f"**Coverage gate:** {len(groups)} site groups, {len(cur)} records; missing {len(cov['missing'])}, "
         f"orphans {len(cov['orphans'])}, invalid {len(cov['invalid'])} "
         f"({'PASS' if not (cov['missing'] or cov['orphans'] or cov['invalid'] or cov['duplicates']) else 'FAIL'}).",
         ""]
    # --- precision table
    L += ["## Precision per code base", "",
          "Text-level = (candidate + known-issue + model-only) / (those + false positives); bug-level = "
          "(candidate + known-issue) / the same denominator. False positives = fp-disjoint + fp-infeasible "
          "+ fenced-on-route + unresolved-sync + one-location. Out-of-model is apart. Counted in site "
          "groups; the pair-weighted numbers follow in brackets (pairs are dominated by a few large "
          "groups, e.g. ex77's 90,112-pair `correction_empty` group).", "",
          "| Code base | Groups | Real (c+k+m) | Bugs (c+k) | FP | Out-of-model | **Text-level** | **Bug-level** | Text-level [pairs] | Bug-level [pairs] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    tot_g, tot_p = Counter(), Counter()
    for cb in [c for c in CODEBASES if c in by_cb] + sorted(set(by_cb) - set(CODEBASES)):
        cg, cp = Counter(), Counter()
        for k, g, r in by_cb[cb]:
            cat = r["category"] if r else "unresolved-sync"
            cg[cat] += 1
            cp[cat] += g["pairs"]
        tot_g.update(cg)
        tot_p.update(cp)
        pg, pp = precision(cg), precision(cp)
        L.append(f"| {cb} | {len(by_cb[cb])} | {pg['real']} | {pg['bug']} | {pg['fp']} | {pg['out_of_model']} | "
                 f"**{_pct(pg['text_level'])}** | **{_pct(pg['bug_level'])}** | {_pct(pp['text_level'])} | "
                 f"{_pct(pp['bug_level'])} |")
    pg, pp = precision(tot_g), precision(tot_p)
    L.append(f"| **all** | {sum(len(v) for v in by_cb.values())} | {pg['real']} | {pg['bug']} | {pg['fp']} | "
             f"{pg['out_of_model']} | **{_pct(pg['text_level'])}** ({pg['real']}/{pg['denominator']}) | "
             f"**{_pct(pg['bug_level'])}** ({pg['bug']}/{pg['denominator']}) | {_pct(pp['text_level'])} | "
             f"{_pct(pp['bug_level'])} |")
    L.append("")
    # --- by category
    L += ["## Site groups (and pairs) by category", "",
          "| Code base | " + " | ".join(CATEGORIES) + " |", "|---|" + "---|" * len(CATEGORIES)]
    for cb in sorted(by_cb, key=lambda c: (c not in CODEBASES, CODEBASES.index(c) if c in CODEBASES else 0, c)):
        cg, cp = Counter(), Counter()
        for k, g, r in by_cb[cb]:
            cat = r["category"] if r else "unresolved-sync"
            cg[cat] += 1
            cp[cat] += g["pairs"]
        L.append(f"| {cb} | " + " | ".join(f"{cg[c]} ({cp[c]})" if cg[c] else "-" for c in CATEGORIES) + " |")
    L.append("")
    L += ["By reading (tier 1 = relaxed, tier 2 = strict-only):", "",
          "| Reading | Groups | " + " | ".join(CATEGORIES) + " |", "|---|---|" + "---|" * len(CATEGORIES)]
    for reading in ("relaxed", "strict"):
        cg = Counter((cur[k]["category"] if k in cur else "unresolved-sync") for k in groups if k[1] == reading)
        L.append(f"| {reading} | {sum(cg.values())} | " + " | ".join(str(cg[c]) if cg[c] else "-" for c in CATEGORIES) + " |")
    L.append("")
    mo = Counter(cur[k].get("model_only_reason") for k in groups if k in cur and cur[k]["category"] == "model-only")
    L.append("Model-only by reason: " + ", ".join(f"{r} {mo[r]}" for r in MODEL_ONLY_REASONS if mo[r]) + ".")
    L.append("")
    if clusters:
        L.append("**Out of model, not grouped (cluster scope):** " + "; ".join(
            f"{cb} {c['findings']} findings / {c['pairs']} pairs" for cb, c in sorted(clusters.items())) + ".")
        L.append("")
    # --- hardware window
    L += ["## Hardware-window subset", "",
          "The bug-level groups (candidate, known-issue) and whether the window exists in the shipped SASS. "
          "`yes` = the SASS has the race window (no proxy fence, and the generic accesses can still be in flight "
          "at the hand-off); `no` = the SASS closes it (a ptxas fence, or every access completed before the "
          "release); `unknown` = SASS not checked. A `yes` is not a failure: the stress and litmus results are "
          "in the evidence column, and none has seen stale data.", "",
          "| Group | Category | hw_window | Evidence |", "|---|---|---|---|"]
    for k in sorted(groups, key=key_str):
        r = cur.get(k)
        if r and r["category"] in BUG_CATEGORIES:
            L.append(f"| `{key_str(k)}` | {r['category']} | {r.get('hw_window', 'unknown')} | "
                     f"{r.get('hw_note', '')} |")
    hw = Counter(cur[k].get("hw_window", "unknown") for k in groups if k in cur and cur[k]["category"] in BUG_CATEGORIES)
    L += ["", "Bug-level groups by hardware window: " + ", ".join(f"{h} {hw[h]}" for h in HW_WINDOW) + ".", ""]
    # --- cost of imprecisions
    L += ["## Cost of each known imprecision (false-positive site groups by cause)", "",
          "| Cause | Groups | Pairs | Code bases | Example |", "|---|---|---|---|---|"]
    L_note = ("A group that is false for different reasons in different entries (field `split`) counts under its "
              "main cause; `(+n split)` counts the groups where the cause covers only some entries.")
    by_cause: dict[str, list] = defaultdict(list)
    for k, g in groups.items():
        r = cur.get(k)
        if r and r["category"] in FP_CATEGORIES:
            by_cause[r["cause"]].append((k, g, r))
    for k, g in groups.items():  # a group split by entries counts toward its parts' causes too
        r = cur.get(k)
        for part in (r or {}).get("split", []):
            if part.get("cause") and part["cause"] != r.get("cause") and part["category"] in FP_CATEGORIES:
                by_cause["_split_" + part["cause"]].append((k, g, r))
    for c in CAUSES:
        items = by_cause.get(c, [])
        extra = by_cause.get("_split_" + c, [])
        if not items:
            L.append(f"| {c} | 0" + (f" (+{len(extra)} split)" if extra else "") + " | 0 | - | "
                     + (f"`{key_str(extra[0][0])}` (part of the entries) |" if extra else "- |"))
            continue
        ex = max(items, key=lambda x: x[1]["pairs"])
        L.append(f"| {c} | {len(items)} | {sum(x[1]['pairs'] for x in items)} | "
                 f"{', '.join(sorted({x[0][0] for x in items}))} | `{key_str(ex[0])}` |")
    L += ["", L_note]
    other = Counter(x[2].get("cause_detail", "?") for x in by_cause.get("other", []))
    if other:
        L += ["", "The `other` false positives by detail: " + "; ".join(f"{d} {n}" for d, n in other.most_common()) + "."]
    L.append("")
    # --- reading
    L += ["## Reading the numbers", ""] + reading_text(groups, cur, tot_g) + [""]
    # --- group list
    L += ["## All site groups", "",
          "| Code base | Rd | Class | Source | Target | 1-loc | Files | Pairs | Findings | Category | Cause / reason | Source of verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(groups, key=lambda k: (k[0], k[1], k[7], k[5], k[3])):
        g, r = groups[k], cur.get(k, {})
        d = key_dict(k)
        cat = r.get("category", "**MISSING**")
        sub = r.get("model_only_reason") if cat == "model-only" else r.get("cause", "")
        L.append(f"| {d['codebase']} | {d['reading'][:3]} | {d['cls']} | {d['src_family']} `{_sh(d['src_frame'])}` | "
                 f"{d['tgt_family']} `{_sh(d['tgt_frame'])}` | {'o' if d['one_location_only'] else ''} | "
                 f"{len(g['files'])} | {g['pairs']} | {g['findings']} | {cat} | {sub or ''} | {r.get('source', '')} |")
    L.append("")
    if AFTER_JSONL.exists() and TRIAGE_AFTER.exists():
        L += after_md(AFTER_JSONL, TRIAGE_AFTER, load_marks(AFTER_SITES))
    out.write_text("\n".join(L) + "\n")


def after_md(jsonl: pathlib.Path, triage: pathlib.Path, marks: dict) -> list[str]:
    """The after-builds block's section of known-bugs-precision.md (wave 3, plan Part 6 / decision U3)."""
    groups = site_groups(jsonl, marks, "drop")
    site_only = site_groups(jsonl, marks, "only")
    records = load_triage(triage)
    cur = {key_of_record(r): r for r in records if r.get("block") == "after-builds"}
    cov = coverage(groups, records, "after-builds")
    clusters = cluster_counts(jsonl, marks)
    files = sorted({row["file"] for _, row in iter_entries(jsonl)})
    by_cb: dict[str, list] = defaultdict(list)
    for k, g in groups.items():
        by_cb[k[0]].append((k, g, cur.get(k)))
    untri = sum(1 for k in groups if cur.get(k, {}).get("category") in (None, "untriaged"))
    L = ["# After-builds block: fix-commit versions, not current releases", "",
         "*Generated by `.venv/bin/python eval/precision.py --md` from `results/known-bugs-checker-after.jsonl`, "
         "`results/known-bugs-checker-after-sites.json` and `results/known-bugs-triage-after.json` (built by "
         "`scripts/p8_build_triage_after.py`, which holds the hand verdicts). Plan Part 6, decision U3.*", "",
         "**What this is.** The background findings of the merged after-builds of the bug corpus: each file "
         "is a bug's fix commit (or the compiler release with the fix), so these are **fix-commit versions, "
         "not current releases**. Same scope and rules as the main block (CTA-scope Relaxed tier 1 and "
         "Strict-only tier 2; Issuer not triaged; cluster scope counted only). Not included: open-PR or "
         "first-commit afters (A4, A5, A6, H3 after_first).", "",
         f"**Files ({len(files)}):** " + ", ".join(f"`{f.removeprefix('corpus/out/bugs/')}`" for f in files) + ".", "",
         "**Bug sites excluded.** A finding that `fencecut.fixdiff.finding_hits_site` places in a site of the "
         "bug's own record (`corpus/bugs/<id>.py`, the after version) is scored by the recall scorer "
         f"(`eval/bugcorpus.py`, known-bugs-recall), not here: {len(site_only)} site group(s) "
         f"({sum(g['findings'] for g in site_only.values())} findings) are left out"
         + (": " + "; ".join(f"`{key_str(k)}` (sites {', '.join(sorted(g['bug_sites']))})"
                             for k, g in sorted(site_only.items(), key=lambda kv: key_str(kv[0]))) if site_only else "")
         + ". Predicted `Change` findings outside the site cells (e.g. H1's and B2's bar 0 hub extras) stay "
         "in the block.", "",
         f"**Coverage gate (after-builds):** {len(groups)} background site groups, {len(cur)} records; missing "
         f"{len(cov['missing'])}, orphans {len(cov['orphans'])}, invalid {len(cov['invalid'])}; "
         f"untriaged {untri}.", ""]
    L += ["## After-builds: precision per bug", "",
          "Same definitions as the main block. `untriaged` groups (time box) are in neither number.", "",
          "| Bug | Groups | Real (c+k+m) | Bugs (c+k) | FP | Untriaged | **Text-level** | **Bug-level** |",
          "|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for cb in sorted(by_cb):
        cg = Counter((r or {}).get("category", "untriaged") for _, _, r in by_cb[cb])
        tot.update(cg)
        p = precision(cg)
        L.append(f"| {cb[4:]} | {len(by_cb[cb])} | {p['real']} | {p['bug']} | {p['fp']} | {cg['untriaged']} | "
                 f"**{_pct(p['text_level'])}** | **{_pct(p['bug_level'])}** |")
    p = precision(tot)
    L.append(f"| **all** | {len(groups)} | {p['real']} | {p['bug']} | {p['fp']} | {tot['untriaged']} | "
             f"**{_pct(p['text_level'])}** ({p['real']}/{p['denominator']}) | "
             f"**{_pct(p['bug_level'])}** ({p['bug']}/{p['denominator']}) |")
    L.append("")
    cats = CATEGORIES + ("untriaged",)
    L += ["## After-builds: site groups (and pairs) by category", "",
          "| Bug | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for cb in sorted(by_cb):
        cg, cp = Counter(), Counter()
        for k, g, r in by_cb[cb]:
            c = (r or {}).get("category", "untriaged")
            cg[c] += 1
            cp[c] += g["pairs"]
        L.append(f"| {cb[4:]} | " + " | ".join(f"{cg[c]} ({cp[c]})" if cg[c] else "-" for c in cats) + " |")
    L.append("")
    mo = Counter(cur[k].get("model_only_reason") for k in groups if k in cur and cur[k]["category"] == "model-only")
    if mo:
        L += ["Model-only by reason: " + ", ".join(f"{r} {mo[r]}" for r in MODEL_ONLY_REASONS if mo[r]) + ".", ""]
    if clusters:
        L += ["**Out of model, not grouped (cluster scope):** " + "; ".join(
            f"{cb[4:]} {c['findings']} findings / {c['pairs']} pairs" for cb, c in sorted(clusters.items())) + ".", ""]
    L += ["## After-builds: cost of each known imprecision (false-positive site groups by cause)", "",
          "| Cause | Groups | Pairs | Bugs | Example |", "|---|---|---|---|---|"]
    by_cause: dict[str, list] = defaultdict(list)
    for k, g in groups.items():
        r = cur.get(k)
        if r and r["category"] in FP_CATEGORIES:
            by_cause[r["cause"]].append((k, g, r))
    for c in AFTER_CAUSES:
        items = by_cause.get(c, [])
        if not items:
            L.append(f"| {c} | 0 | 0 | - | - |")
            continue
        ex = max(items, key=lambda x: x[1]["pairs"])
        L.append(f"| {c} | {len(items)} | {sum(x[1]['pairs'] for x in items)} | "
                 f"{', '.join(sorted({x[0][0][4:] for x in items}))} | `{key_str(ex[0])}` |")
    other = Counter(x[2].get("cause_detail", "?") for x in by_cause.get("other", []))
    if other:
        L += ["", "The `other` false positives by detail: " + "; ".join(f"{d} {n}" for d, n in other.most_common()) + "."]
    L.append("")
    bugl = [k for k in groups if k in cur and cur[k]["category"] in BUG_CATEGORIES]
    if bugl:
        L += ["## After-builds: bug-level groups", "",
              "| Group | Category | hw_window | Reason | Evidence |", "|---|---|---|---|---|"]
        for k in sorted(bugl, key=key_str):
            r = cur[k]
            L.append(f"| `{key_str(k)}` | {r['category']} | {r.get('hw_window', 'unknown')} | {r['reason']} | "
                     + ", ".join(f"`{e}`" for e in r.get("evidence", [])[:4]) + " |")
        L.append("")
    fp_causes = Counter(cur[k].get("cause") for k in groups if k in cur and cur[k]["category"] in FP_CATEGORIES)
    hubs = sum(fp_causes[c] for c in ("bar0-hub", "mbar-hub", "warp-hub"))
    L += ["## After-builds: reading", "",
          f"- {p['denominator']} triaged background groups: {p['real']} real at the text level "
          f"({_pct(p['text_level'])}), {p['bug']} at the bug level ({_pct(p['bug_level'])}); {p['fp']} false "
          f"positives, of which {hubs} come from a barrier hub (bar 0 / named barrier {fp_causes['bar0-hub']}, "
          f"[mbar] {fp_causes['mbar-hub']}, warp {fp_causes['warp-hub']}) and {fp_causes['one-location']} are "
          "one-location-only.",
          "- The bug-level groups are residuals the fixes left in the same kernels or files (listed above), "
          "text-level only: none has a hardware result.",
          "- A fix that adds a fence makes the hub false positives visible: the extra Relaxed findings of the "
          "H1 and B2 afters (predicted `Change`s) are all hub routes that skip the new fence.", ""]
    L += ["## After-builds: all background site groups", "",
          "| Bug | Rd | Class | Source | Target | 1-loc | Files | Pairs | Findings | Category | Cause / reason |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(groups, key=lambda k: (k[0], k[1], k[7], k[5], k[3])):
        g, r = groups[k], cur.get(k, {})
        d = key_dict(k)
        cat = r.get("category", "**MISSING**")
        sub = r.get("model_only_reason") if cat == "model-only" else r.get("cause", "")
        L.append(f"| {d['codebase'][4:]} | {d['reading'][:3]} | {d['cls']} | {d['src_family']} `{_sh(d['src_frame'])}` | "
                 f"{d['tgt_family']} `{_sh(d['tgt_frame'])}` | {'o' if d['one_location_only'] else ''} | "
                 f"{len(g['files'])} | {g['pairs']} | {g['findings']} | {cat} | {sub or ''} |")
    L.append("")
    return L


def _sh(frame: str) -> str:
    path, _, line = frame.rpartition(":")
    return f"{os.path.basename(path)}:{line}" if path else frame


def reading_text(groups: dict, cur: dict, tot: Counter) -> list[str]:
    p = precision(tot)
    fp_causes = Counter(cur[k].get("cause") for k in groups if k in cur and cur[k]["category"] in FP_CATEGORIES)
    top = ", ".join(f"{c} ({n})" for c, n in fp_causes.most_common(3))
    return [
        f"- Of {p['denominator']} triaged site groups (out-of-model apart), {p['real']} are real at the text "
        f"level ({_pct(p['text_level'])}): the PTX lacks an ordering the model asks for. Only {p['bug']} "
        f"({_pct(p['bug_level'])}) are bugs or bug candidates; the others ({p['real'] - p['bug']}) are "
        "ordered in practice by something the model does not credit (consumed registers, an issuer-side "
        "fence that M★ accepts and MT does not, cp.async completion, the tcgen05.alloc protocol).",
        f"- {p['fp']} groups are false positives. The largest causes are {top}. `other` is mostly the address "
        "analysis: buffers that are separate struct members or fixed offsets, which it cannot prove "
        "disjoint (see the detail list above).",
        "- None of the bug-level groups has shown a hardware failure: every candidate that was stress-tested "
        "gave a valid null, and the known issues are text-level (their litmus twins were never stale).",
        "- The counting unit is the site group, not the pair or the kernel: one CUTLASS header line can "
        "stand for 32 instantiations, and one TileLang kernel appears once per generated file.",
    ]


# --------------------------------------------------------------------------- after-builds block

def _bug_and_version(file: str) -> tuple[str, str] | None:
    """('h1_torchao_4278', 'after') for corpus/out/bugs/h1_torchao_4278/after.sm_90a.ptx."""
    cb = codebase(file)
    if not cb or not cb.startswith("bug:"):
        return None
    return cb[4:], pathlib.PurePosixPath(file).name.split(".")[0]


def site_marks(jsonl: pathlib.Path = AFTER_JSONL) -> dict:
    """file -> entry -> str(finding index) -> [site names]: the findings of the jsonl that
    fencecut.fixdiff places in a site of the bug's own record (`finding_hits_site`, the recall
    scorer's cell rule, with the version named by the file). Every reading and scope is marked.
    Parses each PTX once (fixdiff.scan_file: no checker), so it runs under heavy.sh like the check."""
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT))
    from corpus.build_bugs import load_bugs                    # noqa: E402
    from fencecut import fixdiff                               # noqa: E402
    rows: dict[str, list] = defaultdict(list)
    for _, row in iter_entries(jsonl):
        rows[row["file"]].append(row)
    out: dict = {}
    for file, rs in sorted(rows.items()):
        bv = _bug_and_version(file)
        if bv is None:
            continue
        bug = load_bugs([bv[0]])[bv[0]].BUG
        sites = [s for s in bug.sites if bv[1] in s.source]
        if not sites:
            continue
        ff = fixdiff.scan_file(ROOT / file, fixdiff.bug_entries(bug))
        for row in rs:
            ef = ff.entries.get(row["entry"])
            if ef is None:
                continue
            k_of = {line: k for k, line in enumerate(ef.lines)}
            for i, f in enumerate(row["findings"]):
                fake = SimpleNamespace(scope=f["scope"], reading=f["reading"], kind=f["kind"],
                                       target=k_of[f["target"]],
                                       sources=[k_of[s] for s in row["source_sets"][f["sources"]]])
                hit = [s.name for s in sites if fixdiff.finding_hits_site(s, bv[1], ef, fake)]
                if hit:
                    out.setdefault(file, {}).setdefault(row["entry"], {})[str(i)] = hit
    return out


def load_marks(path: pathlib.Path = AFTER_SITES) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def after_builds(ptx: list[str], jsonl: pathlib.Path = AFTER_JSONL, triage: pathlib.Path = TRIAGE_AFTER,
                 run: bool = True) -> int:
    """Wave 3: the background findings of the merged after-builds, triaged in their own block
    (records with "block": "after-builds", labelled "fix-commit versions, not current releases").
    With run=True the checker is run on `ptx` first (scripts/check_corpus.py, which the caller must
    start through scripts/heavy.sh); then the groups are listed and checked against the block."""
    if run:
        if not ptx:
            print("no PTX files given")
            return 2
        sys.path.insert(0, str(ROOT / "scripts"))
        import check_corpus                                    # noqa: E402 (scripts/ is not a package)
        import shutil
        import tempfile
        # check_corpus writes fixed-name siblings (checker-signatures.json, checker-summary.json) next
        # to --out; run it in a temp dir so the P3 files in results/ are never overwritten.
        with tempfile.TemporaryDirectory(prefix="p8-after-") as tmp:
            tmp_out = pathlib.Path(tmp) / "checker.jsonl"
            rc = check_corpus.main([*ptx, "--out", str(tmp_out)])
            stem = jsonl.stem                                  # known-bugs-checker-after
            shutil.copy(tmp_out, jsonl)
            for sib in ("signatures", "summary"):
                src = tmp_out.with_name(f"checker-{sib}.json")
                if src.exists():
                    shutil.copy(src, jsonl.with_name(f"{stem}-{sib}.json"))
        if rc:
            print(f"check_corpus exit {rc} (gate failures are listed above); grouping anyway")
    sites_path = jsonl.with_name(jsonl.stem + "-sites.json")
    if run or not sites_path.exists():
        marks = site_marks(jsonl)
        sites_path.write_text(json.dumps(marks, indent=1, sort_keys=True) + "\n")
    marks = load_marks(sites_path)
    site_only = site_groups(jsonl, marks, "only")
    groups = site_groups(jsonl, marks, "drop")
    per_bug = Counter(k[0] for k in groups)
    print(f"[after-builds] bug-site groups (scored in known-bugs-recall, not here): {len(site_only)}; "
          f"background groups per bug: " + ", ".join(f"{b[4:]} {n}" for b, n in sorted(per_bug.items())))
    records = load_triage(triage)
    cov = coverage(groups, records, "after-builds")
    todo = [{"key": key_dict(k), "key_str": key_str(k), "block": "after-builds",
             "files": len(g["files"]), "entries": len(g["entries"]), "pairs": g["pairs"],
             "findings": g["findings"], "file_list": sorted(g["files"]),
             "source_sites": sorted(g["source_sites"]), "examples": g["examples"],
             "category": None, "reason": "", "source": "new, P8 after-builds", "checked_by": ""}
            for k, g in sorted(groups.items(), key=lambda kv: key_str(kv[0])) if k in cov["missing"]]
    todo_path = jsonl.with_name("known-bugs-triage-after-todo.json")
    todo_path.write_text(json.dumps(todo, indent=1))
    print(f"[after-builds] {len(groups)} groups, {len(todo)} without a record -> {todo_path.name}")
    return run_check(jsonl, triage, "after-builds", marks)


# ------------------------------------------------------------------------------------------ main

def print_port(path: pathlib.Path) -> int:
    res = port_p3(path)
    ok = [r for r in res if not r.startswith("_") and res[r]["units"] is not None]
    bad = [r for r in res if not r.startswith("_") and res[r]["units"] is None]
    print(f"P3 rows reproduced: {len(ok)} / {len(ok) + len(bad)}")
    for r in bad:
        print(f"  NOT reproduced: {r} ({res[r]['why']})")
    print(f"recomputed rows claimed by no P3 row: {len(res['_unclaimed'])}; claimed twice: {len(res['_shared'])}")
    for r in ok:
        units = [u for u in res[r]["units"] if u["f"]["scope"] == "cta"]
        keys = Counter(key_str(unit_key(u)) for u in units)
        print(f"  {r:5s} {res[r]['md']['hand']:16s} -> {len(keys)} group(s)"
              + ("" if units else " (cluster scope: no group)"))
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="coverage gate")
    ap.add_argument("--md", action="store_true", help=f"write {MD.relative_to(ROOT)}")
    ap.add_argument("--port", action="store_true", help="re-run P3's grouping and check every P3 row")
    ap.add_argument("--block", choices=["after-builds"], help="the after-builds block (wave 3)")
    ap.add_argument("--ptx", nargs="*", default=[], help="PTX files of the after-builds block")
    ap.add_argument("--no-run", action="store_true", help="--block: reuse the after-builds jsonl")
    ap.add_argument("--jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--triage", type=pathlib.Path, default=TRIAGE)
    args = ap.parse_args(argv)
    if args.block:
        return after_builds(args.ptx, args.jsonl or AFTER_JSONL,
                            TRIAGE_AFTER if args.triage == TRIAGE else args.triage, run=not args.no_run)
    jsonl = args.jsonl or JSONL
    rc = 0
    if args.port:
        rc |= print_port(jsonl)
    if args.check:
        rc |= run_check(jsonl, args.triage)
    if args.md:
        write_md(jsonl, args.triage)
        print(f"wrote {MD.relative_to(ROOT)}")
    if not (args.port or args.check or args.md):
        ap.print_help()
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
