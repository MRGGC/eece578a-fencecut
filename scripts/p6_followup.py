#!/usr/bin/env python3
"""P6 follow-up (the tile-count hypothesis): the variant PTX of a GEMM and the SASS order gate.

The P6 stripped arm was wrong at 2048^3 and 4096x4096x64 but never at 1000x1992x1048, which has 128
output tiles (at most one per H100 SM, so no epilogue overlaps the TMA loads of a next tile). This
follow-up reruns the H100 GEMMs at full-tile and partial-tile shapes with more arms. Build set
`followup` (hw/ptxswap/kernels.py: build/hw_followup/, build/p6_followup/); the frozen P6 builds are
read, never written.

    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh scripts/capped.sh -m 6G \\
        .venv/bin/python scripts/p6_followup.py variants coop_c1
    .venv/bin/python -m hw.ptxswap.kit swap coop_c1 --tag followup      # then verify --tag followup
    ... scripts/p6_followup.py gate coop_c1                             # the SASS order gate

`variants KERNEL` reads the kept PTX of build/hw_followup/KERNEL/original (it must be accepted
against the corpus PTX, as in p6_variants.py) and writes build/p6_followup/KERNEL/:
  stripped    every fence.proxy.async.shared::cta commented out (p6_variants.stripped)
  acqrel      every fence.proxy.async.shared::cta replaced by fence.acq_rel.cta: MEMBAR.ALL.CTA
              without FENCE.VIEW.ASYNC.S, the production analogue of the litmus placebo twin
  or          fencecut optimize --mode relaxed (as p6_variants.py)
  or_acqrel   the acqrel substitution applied to `or`
  srr/srs/srd `fencecut repair --mode relaxed|strict|defensive --verify` run on stripped.ptx
Each stripped repair is compared, modulo comments, with fencecut's optimize outputs or, os and od of
the original (and with the original). Only distinct PTX (modulo comments) is a variant: a variant
equal to the original or to an earlier one is recorded as `same_as` and not shipped. variants.json
(read by kit swap/verify --tag followup) gives each variant its parent and its expected SASS fence
counts per function: [the original's, what the frozen P6 `stripped` left (build/hw/KERNEL/verify.json;
the fences not from fence.proxy.async.shared::cta) + one per live fence.proxy.async.shared::cta].

`gate KERNEL` (after kit swap and verify) compares the SASS of stripped, acqrel and or_acqrel with
their parent's (base, base, or), per function, on memory/sync tokens (sasspos.tokens, with
p6a_build.fence_tokens' MEMBAR+drain-NOP placebo): the hard operations stay in the same order with the
same soft operations between them, and the only differences are the fence pairs
  stripped:  exactly the expected MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S pairs are gone
  acqrel:    exactly the expected pairs became MEMBAR.ALL.CTA (+ drain NOP, or alone)
-> build/hw_followup/KERNEL/order_gate.json; exit 1 if a function fails.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
import re
import subprocess
import sys
import time

F = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F))
sys.path.insert(0, str(F / "scripts"))

from fencecut import graph, placecheck, sasspos  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.edit import Editor  # noqa: E402
from fencecut.place import place_module  # noqa: E402
from fencecut.ptx import parse  # noqa: E402
from hw.ptxswap import core  # noqa: E402
from hw.ptxswap.kernels import Kernel  # noqa: E402
import p6_variants  # noqa: E402  (scripts/)

TAG = "followup"
FENCE = "fence.proxy.async.shared::cta"
ACQREL = "fence.acq_rel.cta"
GEMMS = ("coop_c1", "pingpong_c1", "coop_c2")
REPAIR_MODES = {"srr": "relaxed", "srs": "strict", "srd": "defensive"}
OPTIMIZE_MODES = {"or": "relaxed", "os": "strict", "od": "defensive"}
# shipping order (an arm equal, modulo comments, to the original or to an earlier arm is not shipped)
ORDER = ("stripped", "acqrel", "or", "or_acqrel", "srr", "srs", "srd")
# the frozen P6 variant files of each optimize/repair output (build/p6/<kernel>/)
FROZEN_FILES = {"or": "relaxed.optimize.ptx", "rd": "defensive.repair.ptx", "stripped": "stripped.ptx"}
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
LINE_COMMENT = re.compile(r"//[^\n]*")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------------- PTX edits

def acqrel(text: str) -> tuple[str, dict[str, int]]:
    """Every fence.proxy.async.shared::cta statement replaced by fence.acq_rel.cta (its guard kept);
    per function, how many. Line numbers do not move."""
    mod = parse(text)
    ed = Editor(mod)
    per: dict[str, int] = {}
    for f in mod.functions:
        for s in f.stmts:
            if s.kind == "instr" and s.op == FENCE:
                guard = f"@{'!' if s.pred_neg else ''}{s.pred} " if s.pred else ""
                ed.replace(s, [f"{guard}{ACQREL};"])
                per[f.name] = per.get(f.name, 0) + 1
    return ed.text(), per


def fence_count(text: str) -> dict[str, int]:
    """Per function, the live fence.proxy.async.shared::cta statements."""
    out: dict[str, int] = {}
    for f in parse(text).functions:
        n = sum(1 for s in f.stmts if s.kind == "instr" and s.op == FENCE)
        if n:
            out[f.name] = n
    return out


def normalize(text: str) -> str:
    """PTX modulo comments: block and line comments dropped, trailing blanks and empty lines dropped."""
    text = LINE_COMMENT.sub("", BLOCK_COMMENT.sub("", text))
    return "\n".join(l.rstrip() for l in text.splitlines() if l.strip())


def same_modulo_comments(a: str, b: str) -> bool:
    return normalize(a) == normalize(b)


# ---------------------------------------------------------------------------------- variants

def run_repair(src: pathlib.Path, out: pathlib.Path, mode: str) -> dict:
    """`fencecut repair --mode MODE --verify` on src (the CLI, in this process's memory cap)."""
    table = out.with_suffix(".rows.jsonl")
    table.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "fencecut.cli", "repair", str(src), "-o", str(out), "--mode", mode, "--verify",
           "--table", str(table)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=F, capture_output=True, text=True)
    rows = [json.loads(l) for l in table.read_text().splitlines()] if table.exists() else []
    verify = [l for l in r.stdout.splitlines() if l.startswith("verify ")]
    return {"cmd": ["fencecut", *cmd[3:]], "rc": r.returncode, "seconds": round(time.perf_counter() - t0, 1),
            "verify_lines": [l[:300] for l in verify],
            "verify_ok": r.returncode == 0 and bool(verify) and all("FAIL" not in l for l in verify),
            "added": {row["entry"]: len(row["added"]) for row in rows if row.get("added")},
            "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}


def frozen_counts(name: str) -> dict[str, dict[str, int]]:
    """{frozen variant: {function: SASS FENCE.VIEW.ASYNC count}} from the frozen P6 verify.json."""
    ver = json.loads((Kernel(name).build / "verify.json").read_text())
    if not ver.get("ok"):
        raise SystemExit(f"the frozen verify of {name} is not ok")
    return {v: e["fence_count"] for v, e in ver["variants"].items()}


def expected_sass(fns: list[str], base: dict[str, int], out: dict[str, int] | None) -> dict:
    """kit verify's per-function expectation: [base count, variant count] (None: not checked)."""
    return {fn: {"fence_view_async": None if out is None else [base.get(fn, 0), out.get(fn, 0)],
                 "fence_addrs": []} for fn in fns}


def predicted_counts(stripped_sass: dict[str, int], ptx: str) -> dict[str, int]:
    """SASS FENCE.VIEW.ASYNC per function predicted for a variant: what `stripped` leaves (the fences
    that do not come from fence.proxy.async.shared::cta, e.g. fence.mbarrier_init) plus one per live
    fence.proxy.async.shared::cta of the variant's PTX. Checked by kit verify (sass_counts_<variant>)."""
    live = fence_count(ptx)
    return {fn: stripped_sass.get(fn, 0) + live.get(fn, 0) for fn in set(stripped_sass) | set(live)}


def cmd_variants(args) -> int:
    k = Kernel(args.kernel, TAG)
    frozen = Kernel(args.kernel)
    out_dir = k.p6
    out_dir.mkdir(parents=True, exist_ok=True)
    src = k.kept_ptx()
    text = src.read_text()
    ident = core.ptx_identity(text, k.corpus_ptx.read_text())
    log: dict = {"kernel": k.name, "tag": TAG, "input": str(src.relative_to(F)), "input_sha256": sha(text),
                 "input_vs_corpus": {x: ident[x] for x in ("identical", "changed_lines", "only_file_lines",
                                                            "only_debug_info", "loc_lines_differing")},
                 "input_equals_frozen_input": text == frozen.kept_ptx().read_text()}
    if not core.ptx_accepted(ident):
        log["error"] = "the input PTX differs from the corpus PTX beyond .file / host-header .loc lines"
        (out_dir / "log.json").write_text(json.dumps(log, indent=1) + "\n")
        return 3
    t0 = time.perf_counter()
    mod = parse(text)
    symbols = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1]))) for f in mod.entries()]

    texts: dict[str, str] = {"original": text}
    notes: dict[str, dict] = {}
    # fencecut's optimize outputs of the original: `or` is an arm, os and od are the comparisons
    for code, mode in OPTIMIZE_MODES.items():
        new, results = place_module(mod, graphs, mode, "optimize", keep_unqualified=True)
        texts[code] = new
        notes[code] = {"identical_to_original": new == text, "diff_ok": placecheck.diff(text, new, results),
                       "added": sum(len(r.added) for r in results), "removed": sum(len(r.removed) for r in results)}
    st, commented = p6_variants.stripped(text)
    texts["stripped"] = st
    texts["acqrel"], replaced = acqrel(text)
    texts["or_acqrel"], replaced_or = acqrel(texts["or"])
    notes["stripped"] = {"commented": commented}
    notes["acqrel"] = {"replaced": replaced}
    notes["or_acqrel"] = {"replaced": replaced_or}
    (out_dir / "stripped.ptx").write_text(st)
    for code, mode in REPAIR_MODES.items():
        path = out_dir / f"stripped.{mode}.repair.ptx"
        rep = run_repair(out_dir / "stripped.ptx", path, mode)
        notes[code] = rep
        texts[code] = path.read_text() if path.exists() else None
        if texts[code] is None or not rep["verify_ok"]:
            log["error"] = f"{code}: fencecut repair failed or did not verify"

    # identity with the frozen P6 files (same input, same fencecut: expected byte for byte)
    log["equals_frozen_p6_file"] = {}
    for code, fname in FROZEN_FILES.items():
        fp = frozen.p6 / fname
        mine = texts["od" if code == "rd" else code]
        log["equals_frozen_p6_file"][code] = {"file": str(fp.relative_to(F)), "exists": fp.exists(),
                                              "byte_equal": fp.exists() and fp.read_text() == mine}
    # each stripped repair against the original and fencecut's optimize outputs, modulo comments
    log["repair_vs_optimize"] = {
        code: {other: same_modulo_comments(texts[code], texts[other]) for other in ("original", "or", "os", "od")}
        for code in REPAIR_MODES if texts[code] is not None}

    fz = frozen_counts(k.name)
    base_counts = fz["base"]
    stripped_counts = fz["stripped"]
    # the frozen stripped counts describe this stripped PTX only if it is the same PTX
    stripped_known = log["equals_frozen_p6_file"]["stripped"]["byte_equal"]
    variants, shipped_norm = [], {"original": normalize(text)}
    log["arms"] = {}
    for code in ORDER:
        t = texts.get(code)
        if t is None:
            log["arms"][code] = {"shipped": False, "why": "no output"}
            continue
        norm = normalize(t)
        dup = next((n for n, x in shipped_norm.items() if x == norm), None)
        arm = {"sha256": sha(t), "ptx_fences": fence_count(t), **notes.get(code, {})}
        if dup is not None:
            arm.update(shipped=False, same_as=dup)
            log["arms"][code] = arm
            continue
        path = out_dir / (f"{code}.ptx" if code in ("acqrel", "or_acqrel", "or") else
                          ("stripped.ptx" if code == "stripped" else f"stripped.{REPAIR_MODES[code]}.repair.ptx"))
        if code in ("acqrel", "or_acqrel", "or"):
            path.write_text(t)
        shipped_norm[code] = norm
        arm.update(shipped=True, ptx=str(path.relative_to(F)))
        log["arms"][code] = arm
        rec = {"name": code, "ptx": str(path.relative_to(F)), "sha256": sha(t), "pairs": [code]}
        if code == "stripped":
            fns = sorted(commented)
            known = predicted_counts(stripped_counts, t) if stripped_known else None
            rec.update(operation_kind="stripped", parent="base", inserted={}, commented=commented,
                       expected_sass=expected_sass(fns, base_counts, known), changed_entries=fns)
        elif code in ("acqrel", "or_acqrel"):
            per = replaced if code == "acqrel" else replaced_or
            fns = sorted(per)
            # fence.acq_rel.cta has no FENCE.VIEW.ASYNC.S: what is left is what `stripped` leaves
            known = predicted_counts(stripped_counts, t) if stripped_known else None
            rec.update(operation_kind="acqrel", parent="base" if code == "acqrel" else "or", inserted={},
                       replaced=per, expected_sass=expected_sass(fns, base_counts, known), changed_entries=fns)
        elif code == "or":
            fns = sorted(set(fence_count(t)) | set(fence_count(text)))
            known = predicted_counts(stripped_counts, t) if stripped_known else None
            rec.update(operation_kind="optimize", parent="base", inserted={},
                       expected_sass=expected_sass(fns, base_counts, known), changed_entries=fns)
        else:
            added = notes[code]["added"]
            fns = sorted(added)
            # (equals_modulo_comments: the optimize output of the original this repair reproduces, if any)
            same = next((v for v in ("or", "od") if log["repair_vs_optimize"][code][v]), None)
            known = predicted_counts(stripped_counts, t) if stripped_known else None
            rec.update(operation_kind="repair", parent="stripped", inserted=added,
                       expected_sass=expected_sass(fns, base_counts, known), changed_entries=fns,
                       equals_modulo_comments=same)
        variants.append(rec)

    log["ok"] = "error" not in log
    log["seconds"] = round(time.perf_counter() - t0, 1)
    (out_dir / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    (out_dir / "variants.json").write_text(json.dumps(
        {"kernel": k.name, "tag": TAG, "input": str(src), "input_sha256": sha(text), "ok": log["ok"],
         "variants": variants}, indent=1) + "\n")
    print(json.dumps({"kernel": k.name, "ok": log["ok"], "shipped": [v["name"] for v in variants],
                      "not_shipped": {c: a.get("same_as", a.get("why")) for c, a in log["arms"].items()
                                      if not a["shipped"]},
                      "repair_vs_optimize": log["repair_vs_optimize"],
                      "equals_frozen_p6_file": {c: x["byte_equal"] for c, x in log["equals_frozen_p6_file"].items()},
                      "seconds": log["seconds"]}, indent=1))
    return 0 if log["ok"] else 1


# ---------------------------------------------------------------------------------- SASS order gate

def labels_of(insns: list) -> list[str]:
    """memseq labels, MEMBAR+FENCE.VIEW as PAIR and MEMBAR+drain NOP as PLACEBO (p6a_build.fence_tokens)."""
    import p6a_build
    rows = [[i.text, i.ctrl.stall, i.ctrl.wr, i.ctrl.rd, i.ctrl.wait] for i in insns]
    return p6a_build.fence_tokens(rows)


def shape(labels: list[str]) -> tuple[list[str], list[tuple]]:
    """p6a_build.shape with every non-soft token (fences included) kept as itself: (hard ops in order,
    per gap the sorted soft ops; gap g sits before hard op g)."""
    import p6a_build
    hard, soft = p6a_build.shape(labels, fence_like=())
    return list(hard), list(soft)


def _delete(hard: list[str], soft: list[tuple], drop: tuple[int, ...]) -> tuple[list[str], list[tuple]]:
    """The shape with the hard ops at `drop` deleted (the soft gaps on both sides of each merge)."""
    h, s = [], [list(soft[0])]
    for i, lab in enumerate(hard):
        if i in drop:
            s[-1].extend(soft[i + 1])
        else:
            h.append(lab)
            s.append(list(soft[i + 1]))
    return h, [tuple(sorted(x)) for x in s]


def removal_gate(parent: list[str], child: list[str], removed: int) -> dict:
    """`child` is `parent` with exactly `removed` MEMBAR+FENCE.VIEW pairs deleted and nothing else:
    some choice of `removed` of the parent's pairs, deleted, gives the child's shape exactly."""
    ph, ps = shape(parent)
    ch, cs = shape(child)
    pairs = [i for i, lab in enumerate(ph) if lab == sasspos.PAIR]
    out = {"parent_pairs": len(pairs), "child_pairs": ch.count(sasspos.PAIR),
           "child_placebos": ch.count("PLACEBO") + ch.count(sasspos.MEMBAR) - ph.count(sasspos.MEMBAR),
           "expected_removed": removed, "hard_ops": [len(ph), len(ch)]}
    match = None
    if len(ph) - len(ch) == removed and 0 <= removed <= len(pairs):
        for drop in itertools.combinations(pairs, removed):
            h, s = _delete(ph, ps, drop)
            if h == ch and s == cs:
                match = drop
                break
    out["removed_positions"] = None if match is None else [pairs.index(i) for i in match]
    if match is None:   # for the report: does the order of the hard ops (fences aside) agree at all?
        out["order_equal_without_pairs"] = ([x for x in ph if x != sasspos.PAIR] ==
                                            [x for x in ch if x != sasspos.PAIR])
    out["ok"] = match is not None
    return out


def neutral_gate(parent: list[str], child: list[str], replaced: int) -> dict:
    """`child` keeps `parent`'s hard ops in order and its soft ops per gap; exactly `replaced` of the
    parent's MEMBAR+FENCE.VIEW pairs are MEMBAR.ALL.CTA in the child (with a drain NOP, PLACEBO, or
    alone), and nothing else changes."""
    ph, ps = shape(parent)
    ch, cs = shape(child)
    out = {"parent_pairs": ph.count(sasspos.PAIR), "child_pairs": ch.count(sasspos.PAIR),
           "expected_replaced": replaced, "hard_ops": [len(ph), len(ch)], "soft_equal": ps == cs}
    if len(ph) != len(ch):
        out.update(ok=False, order_equal=False, why="different numbers of hard ops")
        return out
    pair_idx = [i for i, lab in enumerate(ph) if lab == sasspos.PAIR]
    neutral, kinds, other = [], {}, []
    for i, (a, b) in enumerate(zip(ph, ch)):
        if a == b:
            continue
        if a == sasspos.PAIR and b in ("PLACEBO", sasspos.MEMBAR):
            neutral.append(pair_idx.index(i))
            kinds[b] = kinds.get(b, 0) + 1
        else:
            other.append([i, a, b])
    out.update(order_equal=not other, neutralized=neutral, neutral_forms=kinds, other_changes=other[:10],
               ok=not other and ps == cs and len(neutral) == replaced)
    return out


def cmd_gate(args) -> int:
    from fencecut import toolchain
    import p6a_build
    k = Kernel(args.kernel, TAG)
    vj = json.loads((k.p6 / "variants.json").read_text())
    meta = {v["name"]: v for v in vj["variants"]}
    sass: dict[str, dict] = {}

    def get(v: str) -> dict:
        if v not in sass:
            sass[v] = toolchain.nvdisasm_functions(k.cubin(v), cap="6G")
        return sass[v]

    out: dict = {"kernel": k.name, "tag": TAG, "arms": {}}
    ok = True
    for v in ("stripped", "acqrel", "or_acqrel"):
        if v not in meta:
            out["arms"][v] = {"shipped": False}
            continue
        m = meta[v]
        parent = m["parent"]
        if parent != "base" and parent not in meta:
            out["arms"][v] = {"ok": False, "why": f"parent {parent} is not shipped"}
            ok = False
            continue
        a, b = get(parent), get(v)
        per = m.get("commented") if v == "stripped" else m.get("replaced")
        funcs = {}
        for fn in sorted(set(a) | set(b)):
            if fn not in a or fn not in b:
                funcs[fn] = {"ok": False, "why": "function missing on one side"}
                continue
            la, lb = labels_of(a[fn]), labels_of(b[fn])
            n = (per or {}).get(fn, 0)
            g = removal_gate(la, lb, n) if v == "stripped" else neutral_gate(la, lb, n)
            if v != "stripped":     # p6a_build's litmus twin gate as is (drain-NOP form only), for the record
                rows = lambda ins: [[i.text, i.ctrl.stall, i.ctrl.wr, i.ctrl.rd, i.ctrl.wait] for i in ins]  # noqa: E731
                t = p6a_build.twin_gate(rows(a[fn]), rows(b[fn]), n)
                g["p6a_twin_gate"] = {x: t[x] for x in ("ok", "order_equal", "soft_equal", "neutralized")}
            g["insns"] = [len(a[fn]), len(b[fn])]
            funcs[fn] = g
        arm_ok = all(f["ok"] for f in funcs.values())
        ok &= arm_ok
        out["arms"][v] = {"parent": parent, "ok": arm_ok, "ptx_fences_changed": per,
                          "functions": {fn[:60] + ("..." if len(fn) > 60 else ""): g for fn, g in funcs.items()}}
        changed = {fn: g for fn, g in funcs.items() if (per or {}).get(fn)}
        print(f"[order gate] {k.name} {v} vs {parent}: ok {arm_ok}; " + "; ".join(
            f"{p6a_short(fn)}: " + json.dumps({x: g.get(x) for x in ("ok", "parent_pairs", "child_pairs",
                                                                   "removed_positions", "neutralized",
                                                                   "neutral_forms", "soft_equal",
                                                                   "order_equal", "other_changes")
                                              if x in g}) for fn, g in changed.items()), flush=True)
    out["ok"] = ok
    (k.build / "order_gate.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 1


def p6a_short(fn: str, n: int = 40) -> str:
    return fn if len(fn) <= n else fn[:n] + "..."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("variants", cmd_variants), ("gate", cmd_gate)):
        p = sub.add_parser(name)
        p.add_argument("kernel", choices=GEMMS)
        p.set_defaults(run=fn)
    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
