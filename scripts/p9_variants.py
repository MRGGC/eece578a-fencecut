#!/usr/bin/env python3
"""P9 variant builder: every variant cubin of the timed kernels and the manifest
results/p9-variants.json (personal/p9-plan.md Part 2 row #4; schema: hw/p9/README.md section 5).

    free -m && scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p9_variants.py --group 1
    ... p9_variants.py --kernel coop_c1 [--kernel pingpong_c1]     # some kernels only
    ... p9_variants.py --group all                                 # groups 1-5, one after the other
    ... p9_variants.py --list                                      # the kernels of each group
    ... p9_variants.py --refresh       # light: rewrite baseline / accepted gates of the manifest, and the
                                       # GEMMs' models at P9-profiled shapes (results/p9-profiles); no build

Run it under ONE heavy.sh slot (it runs fencecut on CUTLASS PTX); every ptxas / cuobjdump /
nvdisasm call inside goes through scripts/capped.sh, one at a time. The manifest is rewritten after
each kernel (the kernels already in it and not rebuilt stay as they are).

Groups: 1 coop_c1 (+ dose series), pingpong_c1; 2 coop_c2, sm100_1sm_c1, sm100_2sm_c2; 3 the Triton
kernels (shipped = the corpus PTX with Triton's ptxas argv, gated byte for byte against Triton's
cubin; P7's static and union-trained outputs, build/p7/outputs/triton/<k>/index.jsonl, plus on sm_90a
the static optimize outputs of the round-2 part); 4 TileLang (P6 repair variants,
build/p6/tilelang/variants.json, nvcc's ptxas step); 5 Figure 2 sm_90a (baseline `none`, P7's
placements, the Guide placement). For groups 3-5 the cold block is probed (cold_candidates /
probe_cold_block): the first candidate whose 1- and 4-fence paddings leave the SASS clean.

Per kernel:
  1. the variant PTX: `shipped` (what the producer compiled: for our GEMMs nvcc's KEPT PTX of the
     P6 container build, build/hw/<k>/original/keep/), the P6 / P7 placements (P7 outputs were placed
     on the corpus PTX; they are moved onto the kept PTX line by line, `transfer`), `stripped`, the
     cold-padding controls cold1/2/4 and (coop_c1) the dose series da*/db*/dc*;
  2. each is assembled with the producer's ptxas argv (GEMMs: the ptxas step of nvcc's dryrun of the
     original build) -> build/p9/<k>/<name>.{ptx,cubin,sass} (.sass = cuobjdump -sass);
  3. gates (recorded, never dropped): ptxas ok; the statement diff against shipped is fences only
     (plus trampolines; for dc* after taking out its guard lines; `placecheck`); the SASS position
     check (`sasspos`, gated for repair outputs and for the dose / cold insertions, as P4/P6 gated it,
     reported only for optimize outputs); for dose and cold variants the SASS proxy-fence pair count
     = shipped's + the expected number (`fence_pairs_expected`); for shipped, its SASS = the SASS
     embedded in the P6 `original` binary (`original_sass`);
  4. clean SASS against shipped (fencecut/sassclean.py: `stream`, `control`, `diff`, and `class`
     clean | local | unclean with its `detail`: local = only the order changed, apart from the edit's
     own branch / reconvergence instructions, with the same registers and spills);
  5. dedupe by SASS (sassclean.digest): placements and the anchor with identical SASS are one entry,
     the others' names in `aliases` (shipped keeps its name). Dose and cold variants are never
     merged: identical SASS there is a failed gate, kept and reported;
  6. models per P9 shape: `count` (fence warp-executions per unit) from P7's measured profiles,
     scoring every fence statement of the variant at the counter key of its position in the input
     (`Scorer`); a shape without a P7 profile uses P9's own profiling-copy profile when there is
     one (D9, hw/p9/prof_extra.py: results/p9-profiles/<suite>/<stem>/{MAP.json, <gpu>.<shape>.json},
     P7's MAP byte for byte; count_source `p9-measured`; --refresh rescores the stored sites, no
     rebuild), else per-key closed forms a + b*C/T fitted exactly on the P7-profiled shapes, only
     for the kernels and keys that P7 validated out of sample (results/p7-dynamic.md section 6,
     results/p7-fu.md section 1), else null; `rounds` = sum over
     consumer-warp fence sites of count / warps running the site per unit (guards.py thread sets;
     producer sites 0, `rounds_producer1` counts them too); `static` = sum of the fences' static
     units (weights.instr_static on the variant's own graph).
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import hashlib
import json
import math
import pathlib
import re
import shlex
import subprocess
import sys
import time
from fractions import Fraction

F = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(F))

from fencecut import graph, guards, profkeys, sassclean, toolchain, weights  # noqa: E402
from fencecut.classify import module_symbols  # noqa: E402
from fencecut.edit import Editor  # noqa: E402
from fencecut.ptx import parse  # noqa: E402

OUT = F / "build/p9"
MANIFEST = F / "results/p9-variants.json"
CAPPED = F / "scripts/capped.sh"
FENCE = "fence.proxy.async.shared::cta"
FENCE_LINE = FENCE + ";"
SCHEMA = "p9-variants/1"
CODE = {("repair", "relaxed"): "rr", ("repair", "strict"): "rs", ("repair", "defensive"): "rd",
        ("repair", "strict-unweighted"): "rsu", ("repair", "unweighted"): "ru", ("repair", "at-use"): "ra",
        ("repair", "at-use+hoist"): "rah",
        ("optimize", "relaxed"): "or", ("optimize", "strict"): "os", ("optimize", "defensive"): "od",
        ("optimize", "strict-unweighted"): "osu", ("optimize", "unweighted"): "ou",
        ("optimize", "at-use"): "oa", ("optimize", "at-use+hoist"): "oah"}
MODE_OF = {v: k for k, v in CODE.items()}
SMS = {"h100": 132, "b200": 148}
GEMM_TILE = (128, 128)                 # output tile of our CUTLASS GEMM configs (gemm_cfg)
H100_GEMM_SHAPES = ["4096x4096x64", "8192x4096x64", "8192x8192x64", "2048x2048x2048", "1024x2048x1024"]
B200_GEMM_SHAPES = ["1024x2048x1024", "2000x3992x1048", "2048x2048x2048", "4096x4096x64", "8192x8192x64"]
# P7's validated closed forms (results/p7-dynamic.md section 6, tested out of sample in results/p7-fu.md
# section 1): the variants whose fence keys may be evaluated at an unprofiled shape
# hand-checked findings recorded on variants (kernel, names): note
MANUAL_NOTES = {
    ("coop_c2", ("cold1", "cold2", "cold4")): (
        "sasspos gate false, checked by hand (build/p9/coop_c2/cold1.sass): the new pair(s) sit at 0xd30, right "
        "after `@!P0 BRA 0xde0`, the SASS of the PTX skip `@%p27 bra $L__BB1_20` around the cold block, i.e. in "
        "the cold block; the anchor check wants UCGABAR as the previous sync token, but ptxas puts its own "
        "BAR.SYNC 0x0 (0xb80) after UCGABAR_WAIT, so it reports the pair as misplaced. A limit of the anchor "
        "check, not a misplaced fence"),
}
# coordinator decisions on failed gates (kernel, names): text, written to the variant's gates["accepted"]
ACCEPTED = {
    ("coop_c2", ("cold1", "cold2", "cold4")): (
        "coordinator 2026-12-06: hand-checked position; anchor mismatch from ptxas's own BAR.SYNC after UCGABAR_WAIT"),
}


def finalize_entry(entry: dict) -> dict:
    """Fields derived after the build: the kernel's `baseline` (its first variant: shipped, Figure 2 none)
    and the accepted gate failures (ACCEPTED). Also applied by --refresh to an existing manifest."""
    entry["baseline"] = entry["variants"][0]["name"]
    for v in entry["variants"]:
        for (k, names), text in ACCEPTED.items():
            if k == entry["kernel"] and v["name"] in names:
                v["gates"]["accepted"] = text
    return entry


VALIDATED = {"coop_c1": ("shipped", "or", "por")}
DOSE_A, DOSE_B, DOSE_C = (1, 2, 4), (1, 8, 16, 32), (1, 8)


def log(msg: str) -> None:
    print(f"[p9_variants] {msg}", file=sys.stderr, flush=True)


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(F)) if p.is_relative_to(F) else str(p)


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def capped(cmd: list[str], cap: str = "6G") -> subprocess.CompletedProcess:
    return subprocess.run([str(CAPPED), "-m", cap, *cmd], capture_output=True, text=True)


def cuobjdump_sass(path) -> str:
    res = capped(["cuobjdump", "-sass", str(path)], "3G")
    if res.returncode != 0:
        raise RuntimeError(f"cuobjdump -sass {path}: {res.stderr[-800:]}")
    return res.stdout


# ================================================================================ PTX edits

def transfer(corpus: str, kept: str, placed: str) -> str:
    """A placement made on the corpus PTX, moved onto the kept PTX: corpus and kept have the same
    lines but a few (.file paths, host-header .loc); lines the placement kept are taken from the
    kept PTX, inserted / changed lines from the placed output. A changed line that differs between
    corpus and kept is an error."""
    cl, kl, pl = corpus.split("\n"), kept.split("\n"), placed.split("\n")
    if len(cl) != len(kl):
        raise ValueError("corpus and kept PTX differ in line count")
    out = []
    sm = difflib.SequenceMatcher(a=cl, b=pl, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out += kl[i1:i2]
            continue
        if any(cl[i] != kl[i] for i in range(i1, i2)):
            raise ValueError(f"the placement changes corpus line {i1 + 1}, which differs in the kept PTX")
        out += pl[j1:j2]
    return "\n".join(out)


def strip_fences(text: str) -> str:
    """Every proxy fence commented out (as P6's stripped variant)."""
    mod = parse(text)
    ed = Editor(mod)
    for f in mod.functions:
        for s in f.stmts:
            if s.kind == "instr" and s.op == FENCE:
                ed.comment_out(s, "stripped for the P6 sensitivity probe")
    return ed.text()


@dataclasses.dataclass
class EpilogueSite:
    """One subtile of a CUTLASS sm90 TMA epilogue: the shipped fence, the barrier after it, the
    issuer branch (`@%p bra L` that skips the TMA store for non-issuing threads) and the first TMA
    store of the issue block."""
    fence: object
    barrier: object
    branch: object
    store: object


def epilogue_sites(mod, entry: str) -> list[EpilogueSite]:
    f = mod.function(entry)
    ins = f.instrs()
    sites = []
    for n, s in enumerate(ins):
        if s.op != FENCE:
            continue
        nxt = ins[n + 1:n + 4]
        if len(nxt) < 2 or not nxt[0].op.startswith("bar.sync") or nxt[1].base != "bra" or nxt[1].pred is None:
            continue
        store = next((x for x in ins[n + 2:] if x.op.startswith("cp.async.bulk.tensor")
                      and ".global.shared::cta" in x.op), None)
        if store is None:
            continue
        sites.append(EpilogueSite(s, nxt[0], nxt[1], store))
    return sites


def dose_text(text: str, entry: str, arm: str, d: int) -> tuple[str, str, dict]:
    """(variant text, the same without the dc guard lines, info). Arm a: d padding fences right
    after each shipped epilogue fence (all consumer warps, before the barrier); b: d fences right
    before the first TMA store of each issue block (the issuing thread, after the barrier: the
    position `or` uses); c: as a, but behind `@%p bra` on the kernel's own issuer predicate, so one
    consumer warp (the issuing warp) runs them."""
    mod = parse(text)
    sites = epilogue_sites(mod, entry)
    ed, bare = Editor(mod), Editor(mod)
    lines, guard = [], []
    for n, site in enumerate(sites):
        fences = [FENCE_LINE] * d
        if arm == "a":
            for e in (ed, bare):
                e.insert_after(site.fence, "\n\t".join(fences))
            lines.append(site.fence.line)
        elif arm == "b":
            for e in (ed, bare):
                e.insert_before(site.store, "\n\t".join(fences))
            lines.append(site.store.line)
        elif arm == "c":
            br = site.branch
            pred = ("@!" if br.pred_neg else "@") + br.pred
            label = f"$p9dc_{n + 1}"
            if label in text:
                raise ValueError(f"{label} already in the PTX")
            g = [f"{pred} bra {label};", *fences, f"{label}:"]
            guard.append({"predicate": pred, "branch_line": br.line, "label": label})
            ed.insert_after(site.fence, "\n\t".join(g))
            bare.insert_after(site.fence, "\n\t".join(fences))
            lines.append(site.fence.line)
        else:
            raise ValueError(arm)
    info = {"arm": arm, "d": d, "sites": len(sites), "site_lines": lines, "added_fences": d * len(sites)}
    if guard:
        info["guard"] = guard
    return ed.text(), bare.text(), info


def cold_text(text: str, entry: str, block_first_line: int, n: int) -> str:
    """n fences right before the first instruction of the block starting at that PTX line."""
    mod = parse(text)
    f = mod.function(entry)
    s = next(x for x in f.instrs() if x.line == block_first_line)
    ed = Editor(mod)
    ed.insert_before(s, "\n\t".join([FENCE_LINE] * n))
    return ed.text()


# ================================================================================ scoring

def line_map(a: str, b: str) -> dict[int, int]:
    """b line -> a line (1-based) for lines a diff keeps, and for same-length replaced blocks
    (retargeted branches). Trailing blanks are ignored (an insertion after a statement moves the
    line's trailing blank to the inserted text)."""
    al, bl = [x.rstrip() for x in a.split("\n")], [x.rstrip() for x in b.split("\n")]
    out = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=al, b=bl, autojunk=False).get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for d in range(i2 - i1):
                out[j1 + d + 1] = i1 + d + 1
    return out


def by_line(instrs) -> dict[tuple[int, int], int]:
    """(line, ordinal on the line) -> instruction index."""
    out, seen = {}, {}
    for k, s in enumerate(instrs):
        o = seen.get(s.line, 0)
        seen[s.line] = o + 1
        out[(s.line, o)] = k
    return out


def warps_of(an, k: int, nwarps: int) -> frozenset:
    """Warps that run instruction k: its block's thread set and its own predicate (guards.py)."""
    threads = an.sets.get(an.cfg.block_of[k], (None, []))[0]
    if k in an.at and an.at[k][0] is not None:
        threads = an._and(threads or guards.Threads(an.full), an.at[k][0])
    if threads is None:
        return frozenset(range(nwarps))
    ws = frozenset(t // 32 for t in range(an.n) if threads.mask >> t & 1)
    return ws or frozenset(range(nwarps))


def block_warps(an, b: int, nwarps: int) -> frozenset:
    threads = an.sets.get(b, (None, []))[0]
    if threads is None:
        return frozenset(range(nwarps))
    return frozenset(t // 32 for t in range(an.n) if threads.mask >> t & 1) or frozenset(range(nwarps))


@dataclasses.dataclass
class Site:
    line: int                 # PTX line in the variant
    key: tuple | None         # counter key in the input graph
    scale: Fraction           # fraction of the key's warp-executions that run the fence
    warps: frozenset          # warps that run it (variant graph)
    origin: str               # 'input' | 'inserted' | 'trampoline' | 'fall-edge' | 'guarded'
    static: int               # static units (10**depth x warps)
    note: str = ""


class Graphs:
    """Parsed module, entry graph and guard analysis of one PTX text."""
    def __init__(self, text: str, entry: str):
        self.text = text
        self.mod = parse(text)
        sym = module_symbols(self.mod)
        self.func = self.mod.function(entry)
        self.fg = graph.build_graph(self.mod, self.func, (set(sym[0]), set(sym[1])))
        self.ntid = guards.ntid_of(self.mod, self.func)
        self.an = guards.analyse(self.fg.cfg, self.fg.classified, self.ntid)
        self.nwarps = math.ceil((self.ntid or 1024) / 32)
        self.instrs = self.fg.cfg.instrs
        self.lines = by_line(self.instrs)
        self.k_of_idx = {s.idx: k for k, s in enumerate(self.instrs)}


def fence_sites(base: Graphs, text: str, entry: str) -> tuple[list[Site], Graphs]:
    """Every proxy fence of `entry` in `text`, located in the input (base) graph's counter keys."""
    v = Graphs(text, entry)
    lmap = line_map(base.text, text)
    # variant instr k -> input instr k (same statement)
    v_line_ord = {k: lo for lo, k in v.lines.items()}

    def to_input(kv: int) -> int | None:
        line, o = v_line_ord[kv]
        li = lmap.get(line)
        if li is None:
            return None
        ki = base.lines.get((li, o))
        if ki is None or base.instrs[ki].op != v.instrs[kv].op:
            return None
        return ki

    stmts = v.func.stmts
    cfg_in = base.fg.cfg
    sites = []
    for kv, s in enumerate(v.instrs):
        if s.op != FENCE:
            continue
        ws = warps_of(v.an, kv, v.nwarps)
        static = weights.instr_static(v.fg, kv)
        ki = to_input(kv)
        if ki is not None:
            sites.append(Site(s.line, profkeys.key_of_instr(base.fg, ki), Fraction(1), ws, "input", static))
            continue
        # walk back to the nearest statement that is in the input
        i = s.idx - 1
        crossed_label, tramp, guard_branch = False, None, None
        k_prev = None
        while i >= 0:
            x = stmts[i]
            if x.kind == "label":
                if x.label.startswith("$fencecut_"):
                    tramp = x.label
                    break
                crossed_label = True
            elif x.kind == "instr":
                kx = v.k_of_idx[x.idx]
                kin = to_input(kx)
                if kin is not None:
                    k_prev = kin
                    break
                if x.base == "bra" and x.pred is not None:
                    guard_branch = x
            i -= 1
        j = s.idx + 1
        k_next, label_after = None, False
        while j < len(stmts):
            x = stmts[j]
            if x.kind == "label":
                label_after = True
            elif x.kind == "instr" and x.op != FENCE:
                kx = v.k_of_idx[x.idx]
                kin = to_input(kx)
                if kin is not None:
                    k_next = kin
                    break
            j += 1
        key, scale, origin, note = None, Fraction(1), "inserted", ""
        try:
            if tramp is not None:
                origin = "trampoline"
                key = trampoline_key(base, v, stmts, tramp, to_input)
            elif guard_branch is not None and k_prev is not None:
                origin = "guarded"
                b = cfg_in.block_of[k_prev]
                key = ("block", b)
                w_in = block_warps(base.an, b, base.nwarps)
                scale = Fraction(len(ws & w_in), len(w_in))
                note = f"behind {guard_branch.text}: {len(ws & w_in)} of the block's {len(w_in)} warps"
            elif k_prev is not None and not crossed_label and cfg_in.instrs[k_prev].base == "bra" \
                    and cfg_in.instrs[k_prev].pred is not None and label_after:
                origin = "fall-edge"
                b = cfg_in.block_of[k_prev]
                i_fall = next(n for n, sc in enumerate(cfg_in.blocks[b].succ) if sc.via == "fall")
                key = ("edge", b, i_fall)
            elif k_prev is None or crossed_label or cfg_in.instrs[k_prev].base in ("bra", "ret", "exit", "brx"):
                if k_next is None:
                    raise ValueError("no input instruction after the fence")
                key = profkeys.key_of_instr(base.fg, k_next) if s.pred else ("block", cfg_in.block_of[k_next])
            else:
                if s.pred and k_next is not None and cfg_in.block_of[k_next] == cfg_in.block_of[k_prev]:
                    key = profkeys.key_of_instr(base.fg, k_next)
                else:
                    key = ("block", cfg_in.block_of[k_prev])
        except (ValueError, StopIteration, KeyError) as err:
            note = f"no key: {err!r}"
        sites.append(Site(s.line, key, scale, ws, origin, static, note))
    return sites, v


def trampoline_key(base: Graphs, v: Graphs, stmts, label: str, to_input) -> tuple:
    """("edge", b, i) of the CFG edge a Split trampoline `label` sits on: the branch retargeted to
    it, mapped to the input, and the trampoline's own jump to the original target."""
    at = next(s.idx for s in stmts if s.kind == "label" and s.label == label)
    target = None
    for x in stmts[at + 1:]:
        if x.kind == "instr" and x.base == "bra" and x.op != FENCE:
            target = x.operands[-1].strip()
            break
    branches = [x for x in v.instrs if x.base == "bra" and x.operands and x.operands[-1].strip() == label]
    if not branches or target is None:
        raise ValueError(f"trampoline {label}: no branch or no target")
    kin = to_input(v.k_of_idx[branches[0].idx])
    if kin is None:
        raise ValueError(f"trampoline {label}: its branch is not in the input")
    cfg = base.fg.cfg
    b = cfg.block_of[kin]
    for i, sc in enumerate(cfg.blocks[b].succ):
        if sc.branch == kin and sc.label == target:
            return profkeys._canonical_edge(base.fg, b, i)
    raise ValueError(f"trampoline {label}: no CFG edge {b} -> {target}")


# ================================================================================ profiles / models

@dataclasses.dataclass
class ShapeData:
    shape: str
    counts: dict | None          # key -> warp-executions in one launch (measured)
    units: int | None            # tiles (or CTAs) of one launch
    source: str | None           # 'p7-measured' | 'p7-closed-form' | None
    profile: str | None = None
    x: Fraction | None = None    # C/T (closed forms)


def load_profiles(stem: str, suite: str, gpu: str, entry: str) -> tuple[dict, dict]:
    """{shape: (counts, tiles, path, C/T)} of every measured profile (P7 round 1 and the follow-up's
    profiling copy, same MAP), and the counter map."""
    base = F / "results/p7-profiles" / suite / stem
    cmap = profkeys.CounterMap.load(base / "MAP.json")
    paths = sorted(base.glob(f"{gpu}.*.json"))
    fu = F / "results/p7-fu" / suite / f"{stem}.prof"
    if fu.is_dir() and (fu / "MAP.json").is_file() and sha_file(fu / "MAP.json") == cmap.sha256:
        paths += sorted(fu.glob(f"{gpu}.*.json"))
    out = {}
    for p in paths:
        prof = profkeys.Profile.load(p, cmap)
        counts = prof.entry_counts(entry)
        out[prof.shape] = (counts, prof.tiles, rel(p))
    return out, cmap


P9_PROFILES = F / "results/p9-profiles"


def load_p9_profiles(stem: str, suite: str, gpu: str, entry: str, cmap) -> dict:
    """{shape: (counts, tiles, path)} of P9's own profiling-copy runs (D9: P7's -DFENCECUT_PROF
    builds at the shapes P7 never profiled, hw/p9/prof_extra.py), read exactly as P7's:
    P9_PROFILES/<suite>/<stem>/{MAP.json, <gpu>.<shape>.json}. The MAP must be P7's, byte for byte
    (sha256 = `cmap`'s), every profile must have been taken with it and its own check must be ok."""
    d = P9_PROFILES / suite / stem
    paths = sorted(d.glob(f"{gpu}.*.json")) if d.is_dir() else []
    if not paths:
        return {}
    if not (d / "MAP.json").is_file() or sha_file(d / "MAP.json") != cmap.sha256:
        raise SystemExit(f"{rel(d)}: MAP.json missing or not P7's map ({cmap.sha256[:12]})")
    out = {}
    for p in paths:
        prof = profkeys.Profile.load(p, cmap)
        if not prof.raw.get("check", {}).get("ok"):
            raise SystemExit(f"{rel(p)}: the profile's own check is not ok")
        out[prof.shape] = (prof.entry_counts(entry), prof.tiles, rel(p))
    return out


def gemm_shapes_data(shapes: list[str], p7: dict, p9: dict, tile: tuple, sms: int) -> list["ShapeData"]:
    """ShapeData per shape: P7's measured profile, else P9's (`p9-measured`, D9), else the closed-form
    point x = C/T (models() uses it only for validated keys; else null). P7 wins where both exist."""
    out = []
    for shape in shapes:
        if shape in p7:
            counts, tiles, path = p7[shape]
            out.append(ShapeData(shape, counts, tiles, "p7-measured", path))
        elif shape in p9:
            counts, tiles, path = p9[shape]
            if tiles != gemm_tiles(shape, tile):
                raise SystemExit(f"{path}: {tiles} tiles, the {tile} tiling of {shape} has {gemm_tiles(shape, tile)}")
            out.append(ShapeData(shape, counts, tiles, "p9-measured", path))
        else:
            t = gemm_tiles(shape, tile)
            out.append(ShapeData(shape, None, t, None, None, Fraction(min(sms, t), t)))
    return out


def ctas_of(counts: dict, nwarps: int) -> int:
    """CTAs of a launch: the entry block's counter / warps per CTA (as results/p7-fu.md)."""
    return counts[("block", 0)] // nwarps


def gemm_tiles(shape: str, tile: tuple[int, int]) -> int:
    m, n, _ = (int(x) for x in shape.split("x"))
    return math.ceil(m / tile[0]) * math.ceil(n / tile[1])


def key_forms(profiles: dict, nwarps: int) -> dict:
    """key -> (a, b) with per-tile count = a + b*C/T exactly at every profiled shape, or None."""
    pts = []
    for shape, (counts, tiles, _) in profiles.items():
        x = Fraction(ctas_of(counts, nwarps), tiles)
        pts.append((x, tiles, counts))
    keys = set().union(*(c.keys() for _, _, c in pts)) if pts else set()
    forms = {}
    for key in keys:
        ys = [(x, Fraction(c.get(key, 0), t)) for x, t, c in pts]
        xs = sorted({x for x, _ in ys})
        if len(xs) < 2:
            forms[key] = None
            continue
        (x0, y0) = next((x, y) for x, y in ys if x == xs[0])
        (x1, y1) = next((x, y) for x, y in ys if x == xs[-1])
        b = (y1 - y0) / (x1 - x0)
        a = y0 - b * x0
        forms[key] = (a, b) if all(a + b * x == y for x, y in ys) else None
    return forms


def models(sites: list[Site], shapes: list[ShapeData], forms: dict | None, allowed_keys: set | None,
           producer: frozenset, share: Fraction) -> dict:
    """models[shape] of README section 5."""
    static = sum(s.static for s in sites)
    out = {}
    for sd in shapes:
        per_site = []
        source = sd.source
        if sd.counts is not None:
            for s in sites:
                c = None if s.key is None or s.key not in sd.counts else Fraction(sd.counts[s.key], sd.units) * s.scale
                per_site.append(c)
        elif sd.x is not None and forms is not None and allowed_keys is not None and \
                all(s.key in allowed_keys and forms.get(s.key) is not None for s in sites):
            for s in sites:
                a, b = forms[s.key]
                per_site.append((a + b * sd.x) * s.scale)
            source = "p7-closed-form"
        else:
            per_site = [None] * len(sites)
            source = None
        if not sites:
            source = sd.source if sd.counts is not None else "no-fence"
        if any(c is None for c in per_site):
            out[sd.shape] = {"count": None, "rounds": None, "rounds_producer1": None, "static": static,
                             "count_source": None}
            continue
        count = sum(per_site, Fraction(0))
        rounds = rounds_p = Fraction(0)
        for s, c in zip(sites, per_site):
            is_producer = bool(s.warps) and s.warps <= producer
            w = Fraction(len(s.warps)) * (1 if is_producer else share)
            r = c / w if w else Fraction(0)
            rounds_p += r
            if not is_producer:
                rounds += r
        row = {"count": round(float(count), 6), "rounds": round(float(rounds), 6),
               "rounds_producer1": round(float(rounds_p), 6), "static": static, "count_source": source}
        if sd.profile:
            row["profile"] = sd.profile
        out[sd.shape] = row
    return out


# ================================================================================ kernels

@dataclasses.dataclass
class Spec:
    name: str
    role: str                      # placement | anchor | control | dose
    text: str
    operation: str | None = None
    mode: str | None = None
    train: list | None = None
    aliases: list = dataclasses.field(default_factory=list)
    expect: str = "exact"
    source: str = ""
    diff_text: str | None = None   # the text the statement diff checks (dc: without the guard)
    diff_expect: dict | None = None   # {"inserted": n, "commented": n} for the entry, if known
    sasspos: str = "report"        # 'gate' (anchored, counted), 'report', 'skip'
    extra_pairs: int | None = None    # dose / cold: expected SASS pairs beyond shipped's
    dose: dict | None = None
    cold: dict | None = None
    notes: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class KernelCfg:
    kernel: str
    harness: str
    arch: str
    gpu: str
    corpus_file: str              # 'cutlass/gemm_sm90_coop_c1.sm_90a'
    entry: str
    unit: str
    shipped_text: str
    ptxas_argv: list
    toolchain_source: str
    launch_ref: dict | None
    shapes: list
    suite: str
    stem: str
    original_sass: pathlib.Path | None = None    # binary / cubin whose SASS shipped must equal
    producer_warps: frozenset = frozenset()
    consumer_share: Fraction = Fraction(1)       # consumer warps per unit / consumer warps in the CTA
    tile: tuple | None = None
    notes: list = dataclasses.field(default_factory=list)
    aa_cubin: pathlib.Path | None = None          # the producer's own cubin: shipped must equal it byte for byte


def gemm_cfg(name: str) -> KernelCfg:
    from hw.ptxswap import core
    from hw.ptxswap.kernels import Kernel
    k = Kernel(name)
    dry = core.dryrun_lines((k.dir("original") / "dryrun.txt").read_text())
    ptxas = next(line for line in dry if line.startswith(f"ptxas -arch={k.arch} "))
    words = shlex.split(ptxas)
    o = words.index("-o")
    del words[o:o + 2]
    argv = [w for w in words if not w.endswith(".ptx")]
    text = k.kept_ptx().read_text()
    mod = parse(text)
    entry = next(f.name for f in mod.entries() if "device_kernel" in f.name)
    stem = k.corpus_file[:-len(".ptx")]
    hopper = k.arch == "sm_90a"
    cfg = KernelCfg(
        kernel=name, harness="gemm", arch=k.arch, gpu=k.gpu, corpus_file=f"cutlass/{stem}", entry=entry,
        unit="tile", shipped_text=text, ptxas_argv=argv,
        toolchain_source=f"nvcc replay of {rel(k.dir('original'))} (the ptxas step of its dryrun.txt) "
                         f"on the kept PTX {rel(k.kept_ptx())}",
        launch_ref=None, shapes=H100_GEMM_SHAPES if hopper else B200_GEMM_SHAPES, suite="cutlass", stem=stem,
        original_sass=k.binary("original"), tile=GEMM_TILE)
    if hopper:
        cfg.producer_warps = frozenset(range(4))           # warp group 0: the TMA producer
        cfg.consumer_share = Fraction(1, 2) if "pingpong" in name else Fraction(1)
        cfg.notes.append("producer warps 0-3 (warp group 0); consumer warp groups 1-2"
                         + (" take turns on tiles (ping-pong): 4 consumer warps per tile" if "pingpong" in name
                            else ": all 8 consumer warps work on every tile"))
    else:
        cfg.producer_warps = frozenset(range(4))           # MMA, scheduler, mainloop load, epilogue load
        cfg.notes.append("producer warps 0-3 (MMA, tile scheduler, mainloop TMA load, epilogue load); "
                         "consumer = epilogue warps 4-7; a site whose guard reaches both counts as consumer")
    return cfg


def p6_specs(cfg: KernelCfg, base_text: str) -> tuple[list[Spec], list[str]]:
    """The P6 variants of build/p6/<kernel>/ (variants.json, log.json): placements and stripped;
    plus the P6 pairs whose output equals the input (aliases of shipped)."""
    d = F / "build/p6" / cfg.kernel
    vj = json.loads((d / "variants.json").read_text())
    lj = json.loads((d / "log.json").read_text())
    if vj["input_sha256"] != sha_text(base_text):
        raise SystemExit(f"{cfg.kernel}: build/p6 was placed on another input (sha256 {vj['input_sha256'][:12]})")
    same = [c for c, r in lj["pairs"].items() if r["identical_to_input"]]
    specs = []
    for v in vj["variants"]:
        text = (F / v["ptx"]).read_text()
        if v["name"] == "stripped":
            specs.append(Spec("stripped", "anchor", text, expect="any", source=v["ptx"], sasspos="skip",
                              diff_expect=None))
            continue
        op, mode = MODE_OF[v["name"]]
        pr = lj["pairs"][v["name"]]
        added = len(pr["per_entry"].get(cfg.entry, {}).get("added", []))
        removed = len(pr["per_entry"].get(cfg.entry, {}).get("removed", []))
        specs.append(Spec(v["name"], "placement", text, op, mode, None, aliases=list(v["pairs"][1:]),
                          source=v["ptx"], diff_expect={"inserted": added, "commented": removed},
                          sasspos="gate" if op == "repair" else "report"))
    return specs, same


def p7_specs(cfg: KernelCfg, base_text: str, corpus_text: str, which: list[tuple[str, str, str]]) -> list[Spec]:
    """P7 outputs of build/p7/outputs/<corpus_file>/index.jsonl: `which` = [(name, operation, mode)]
    of the union-trained profiled placements to include (moved onto the kept PTX)."""
    idx = F / "build/p7/outputs" / cfg.corpus_file / "index.jsonl"
    rows = [json.loads(line) for line in idx.read_text().splitlines() if line.strip()]
    specs = []
    for name, op, mode in which:
        row = next((r for r in rows if r["operation"] == op and r["mode"] == mode and r["train"] == ["union"]), None)
        if row is None:
            continue
        placed = (F / row["ptx"]).read_text()
        if sha_text(placed) != row["sha256"]:
            raise SystemExit(f"{row['ptx']}: sha256 differs from index.jsonl")
        text = transfer(corpus_text, base_text, placed)
        specs.append(Spec(name, "placement", text, op, mode, ["union"], source=f"{row['ptx']} (P7 {row['sha256'][:12]}, "
                          "placed on the corpus PTX, moved onto the kept PTX)",
                          sasspos="gate" if op == "repair" else "report"))
    return specs


def cold_candidates(base: Graphs, profiles: dict) -> list[dict]:
    """Depth-0 blocks of the entry (PTX order) whose P7 count is 0 at every profiled shape (paths
    that never run here), then the depth-0 blocks every warp runs once per CTA (count = the entry
    block's at every shape)."""
    cfg = base.fg.cfg
    zero, once = [], []
    for b in cfg.blocks:
        key = ("block", b.id)
        if b.depth != 0 or not profiles:
            continue
        cnt = {shape: c.get(key) for shape, (c, _, _) in profiles.items()}
        if any(v is None for v in cnt.values()):
            continue
        first = cfg.instrs[b.first]
        row = {"block": b.id, "ptx_line": first.line, "p7_counts": cnt, "first_instr": first.text[:80],
               "instrs": b.last - b.first + 1, "guard": guards_text(base.an.blocks.get(b.id))}
        if all(v == 0 for v in cnt.values()):
            zero.append(dict(row, why="depth-0 block with P7 count 0 at every profiled shape (never runs)"))
        elif all(cnt[shape] == c[("block", 0)] for shape, (c, _, _) in profiles.items()):
            once.append(dict(row, why="no usable never-running block: a depth-0 block every warp runs once per CTA "
                                      "(count = the entry block's at every shape)"))
    if not zero and not once:
        raise SystemExit("no never-running and no once-per-CTA depth-0 block")
    return zero + once


def choose_cold_block(base: Graphs, profiles: dict) -> dict:
    """The first cold candidate (GEMMs: checked clean afterwards, see the manifest)."""
    r = dict(cold_candidates(base, profiles)[0])
    r["why"] = "first " + r["why"]
    return r


def probe_cold_block(cfg: "KernelCfg", base: Graphs, profiles: dict, limit: int = 8) -> dict:
    """The first cold candidate whose padding leaves the SASS clean, for 1 and for 4 fences (stream
    equal to the baseline's once pairs are removed, 1 / 4 more pairs); else the first whose two
    paddings are at worst `local`; else the first candidate. A fence in a block ptxas would
    otherwise if-convert (Triton's softmax guards) changes the code around it, so such a block is
    skipped. Tries `limit` candidates (two ptxas runs each, in build/p9/<k>/coldprobe/, removed after)."""
    import shutil
    cands = cold_candidates(base, profiles)
    d = OUT / cfg.kernel / "coldprobe"
    res = toolchain.assemble(cfg.shipped_text, cfg.arch, d, argv=cfg.ptxas_argv, cap="6G", name="base")
    if not res.ok:
        raise SystemExit(f"{cfg.kernel}: ptxas failed on the baseline")
    sraw = sassclean.parse_raw(cuobjdump_sass(res.cubin))
    sregs = (res.registers.get(cfg.entry), res.spills.get(cfg.entry))
    base_pairs = sassclean.fence_pairs(sraw, cfg.entry)
    tried, clean, local = [], None, None
    for row in cands[:limit]:
        t = {"block": row["block"], "ptx_line": row["ptx_line"]}
        classes = []
        for n in (1, 4):
            r = toolchain.assemble(cold_text(cfg.shipped_text, cfg.entry, row["ptx_line"], n), cfg.arch, d,
                                   argv=cfg.ptxas_argv, cap="6G", name=f"probe{n}")
            if not r.ok:
                classes.append("ptxas-failed")
                continue
            raw = sassclean.parse_raw(cuobjdump_sass(r.cubin))
            c = sassclean.classify(sassclean.compare(sraw, raw), sraw, raw,
                                   regs=(sregs[0], r.registers.get(cfg.entry)),
                                   spills=(sregs[1], r.spills.get(cfg.entry)))
            ok_pairs = sassclean.fence_pairs(raw, cfg.entry) == base_pairs + n
            classes.append(c["class"] if ok_pairs else "pairs-differ")
            t[f"cold{n}"] = {"class": c["class"], "diff": c["diff"], "pairs_ok": ok_pairs}
        tried.append(t)
        if all(x == "clean" for x in classes):
            clean = dict(row)
            break
        if local is None and all(x in ("clean", "local") for x in classes):
            local = dict(row)
    shutil.rmtree(d, ignore_errors=True)
    chosen = clean or local or dict(cands[0])
    how = ("cold1 and cold4 SASS clean" if clean else "cold1 and cold4 SASS at worst local (no clean candidate)"
           if local else "no candidate padded cleanly or locally")
    chosen["why"] = chosen["why"] + f"; picked: {how}, after {len(tried)} candidate(s) probed"
    chosen["candidates_tried"] = tried
    return chosen


def guards_text(g) -> str | None:
    if g is None:
        return None
    return f"{g.threads}" + (f" ({g.warps} warps)" if g.warps else "")


# ================================================================================ build one kernel

def build_kernel(cfg: KernelCfg, specs: list[Spec], shapes_data: list[ShapeData], forms, allowed: set | None,
                 base: Graphs) -> dict:
    from fencecut import sasspos
    from fencecut.verify import statement_diff
    out_dir = OUT / cfg.kernel
    out_dir.mkdir(parents=True, exist_ok=True)
    built = []
    shipped_raw = None
    shipped_cubin = None
    shipped_regs = (None, None)
    for sp in specs:
        t0 = time.perf_counter()
        res = toolchain.assemble(sp.text, cfg.arch, out_dir, argv=cfg.ptxas_argv, cap="6G", name=sp.name)
        rec = {"spec": sp, "ptxas": res.ok, "regs": res.registers.get(cfg.entry),
               "spills": res.spills.get(cfg.entry), "gates": {"ptxas": res.ok}}
        ptx = out_dir / f"{sp.name}.ptx"
        rec["ptx"] = ptx
        if not res.ok:
            rec["error"] = res.stderr[-1500:]
            log(f"{cfg.kernel} {sp.name}: ptxas FAILED: {res.stderr[-300:]}")
            built.append(rec)
            continue
        sass_text = cuobjdump_sass(res.cubin)
        (out_dir / f"{sp.name}.sass").write_text(sass_text)
        raw = sassclean.parse_raw(sass_text)
        rec.update(cubin=res.cubin, raw=raw, digest=sassclean.digest(raw),
                   pairs=sassclean.fence_pairs(raw, cfg.entry), insns=len(raw.get(cfg.entry, [])))
        if sp is specs[0]:                  # the baseline: shipped (Figure 2: none)
            shipped_raw, shipped_cubin = raw, res.cubin
            shipped_regs = (rec["regs"], rec["spills"])
            if cfg.aa_cubin is not None:
                rec["gates"]["aa_byte_identical"] = sha_file(res.cubin) == sha_file(cfg.aa_cubin)
                rec["aa_cubin"] = rel(cfg.aa_cubin)
            if cfg.original_sass is not None:
                orig = sassclean.parse_raw(cuobjdump_sass(cfg.original_sass))
                same = all(n in orig and [(x.text, x.lo, x.hi) for x in orig[n]] ==
                           [(x.text, x.lo, x.hi) for x in raw[n]] for n in raw)
                rec["gates"]["original_sass"] = same
                rec["original_sass_of"] = rel(cfg.original_sass)
        # statement diff against shipped
        if sp is not specs[0]:
            dt = sp.diff_text if sp.diff_text is not None else sp.text
            if sp.name == "stripped":       # P6's comment reason; the diff knows fencecut's own
                dt = dt.replace("/* stripped for the P6 sensitivity probe: ", "/* removed by fencecut: ")
            d = statement_diff(cfg.shipped_text, dt)
            mine = d.per_function.get(cfg.entry, {})
            ok = d.ok
            if sp.diff_expect is not None:
                ok = ok and all(mine.get(k, 0) == v for k, v in sp.diff_expect.items())
            rec["gates"]["placecheck"] = ok
            rec["diff"] = {"ok": d.ok, "problems": d.problems[:5], **{k: mine.get(k, 0) for k in
                           ("inserted", "commented", "split", "trampolines", "retargeted")},
                           "expected": sp.diff_expect}
            if sp.diff_text is not None and sp.dose and sp.dose.get("guard"):
                rec["diff"]["guard_lines"] = guard_only_diff(sp.diff_text, sp.text)
                rec["gates"]["placecheck"] = ok and rec["diff"]["guard_lines"]["ok"]
        # SASS position
        if sp is not specs[0] and sp.sasspos != "skip" and shipped_cubin is not None:
            try:
                inserted = removed = an = None
                if sp.sasspos == "gate":
                    n_ins = (sp.diff_expect or {}).get("inserted")
                    if n_ins is None:
                        n_ins = rec.get("diff", {}).get("inserted", 0)
                    inserted = {cfg.entry: n_ins}
                    removed = {cfg.entry: (sp.diff_expect or {}).get("commented", 0)}
                    an = sasspos.anchors(cfg.shipped_text, sp.diff_text or sp.text, names={cfg.entry})
                sp_res = sasspos.check(shipped_cubin, res.cubin, inserted=inserted, removed=removed, anchors=an)
                pf = sp_res.per_function.get(cfg.entry, {})
                rec["sasspos"] = {"ok": sp_res.ok, "gated": sp.sasspos == "gate", "problems": sp_res.problems[:4],
                                  **{k: pf.get(k) for k in ("inserted", "removed", "placed", "merged", "missing")}}
                ok = sp_res.ok
                if sp.role in ("control", "dose") and not ok:
                    # a padding fence orders no hand-off: the scoreboard-wait rule of a placed fence
                    # (the next async op waits on the FENCE's scoreboard) does not apply to it
                    real = [p for p in sp_res.problems if "does not wait on the fence's scoreboard" not in p]
                    rec["sasspos"]["ignored_for_padding"] = len(sp_res.problems) - len(real)
                    ok = not real
                rec["gates"]["sasspos"] = ok if sp.sasspos == "gate" else None
            except Exception as err:            # noqa: BLE001
                rec["sasspos"] = {"ok": False, "error": repr(err)[:300]}
                rec["gates"]["sasspos"] = False if sp.sasspos == "gate" else None
        else:
            rec["gates"]["sasspos"] = None
        # dose / cold pair count
        if sp.extra_pairs is not None and shipped_raw is not None:
            want = sassclean.fence_pairs(shipped_raw, cfg.entry) + sp.extra_pairs
            rec["gates"]["fence_pairs_expected"] = rec["pairs"] == want
            rec["pairs_expected"] = want
            rec["predicated_pairs"] = {
                "shipped": sum(bool(shipped_raw[cfg.entry][m].pred) for m, _ in
                               sassclean.pair_indices(shipped_raw[cfg.entry])),
                "got": sum(bool(raw[cfg.entry][m].pred) for m, _ in sassclean.pair_indices(raw[cfg.entry]))}
        else:
            rec["gates"]["fence_pairs_expected"] = None
        # clean SASS
        if shipped_raw is not None:
            c = sassclean.compare(shipped_raw, raw)
            dd = rec.get("diff", {})
            moves = bool(dd.get("split") or dd.get("trampolines") or dd.get("retargeted")
                         or (sp.dose or {}).get("guard"))
            sassclean.classify(c, shipped_raw, raw, regs=(shipped_regs[0], rec["regs"]),
                               spills=(shipped_regs[1], rec["spills"]), edit_changes_branches=moves)
            rec["clean_sass"] = {"stream": c["stream"], "control": c["control"], "diff": c["diff"],
                                 "class": c["class"], "detail": c["detail"], "control_diff": c["control_diff"]}
        # models
        sites, _ = fence_sites(base, sp.text, cfg.entry)
        rec["sites"] = sites
        rec["models"] = models(sites, shapes_data, forms, allowed, cfg.producer_warps, cfg.consumer_share)
        rec["seconds"] = round(time.perf_counter() - t0, 1)
        g = rec["gates"]
        log(f"{cfg.kernel} {sp.name}: pairs {rec['pairs']}, regs {rec['regs']}, clean {rec.get('clean_sass')}, "
            f"gates {g}, count@{shapes_data[0].shape} {rec['models'][shapes_data[0].shape]['count']} "
            f"rounds {rec['models'][shapes_data[0].shape]['rounds']} static {rec['models'][shapes_data[0].shape]['static']}"
            f" ({rec['seconds']} s)")
        built.append(rec)
    return assemble_entry(cfg, built)


GUARD_LINE = re.compile(r"(@!?%\w+ bra \$p9dc_\d+;|\$p9dc_\d+:)")


def guard_only_diff(bare: str, guarded: str) -> dict:
    """The dc variant against its unguarded twin: with its guard lines (`@%p bra $p9dc_N;`,
    `$p9dc_N:`) taken out it must be the twin, line for line (trailing blanks aside: the shipped
    fence's trailing blank moves to the last inserted line)."""
    lines = guarded.split("\n")
    guard = [line for line in lines if GUARD_LINE.fullmatch(line.strip())]
    rest = [line.rstrip() for line in lines if not GUARD_LINE.fullmatch(line.strip())]
    return {"ok": rest == [line.rstrip() for line in bare.split("\n")], "guard_lines": len(guard)}


def assemble_entry(cfg: KernelCfg, built: list[dict]) -> dict:
    """Dedupe and write the manifest entry of one kernel."""
    by_digest: dict[str, dict] = {}
    variants = []
    for rec in built:
        sp = rec["spec"]
        entry = {"name": sp.name, "role": sp.role, "operation": sp.operation, "mode": sp.mode, "train": sp.train,
                 "aliases": list(sp.aliases), "ptx": rel(rec["ptx"]), "ptx_sha256": sha_file(rec["ptx"]),
                 "cubin": rel(rec["cubin"]) if rec.get("cubin") else None,
                 "cubin_sha256": sha_file(rec["cubin"]) if rec.get("cubin") else None,
                 "sass_sha256": rec.get("digest"), "expect": sp.expect,
                 "fence_pairs": rec.get("pairs"), "regs": rec.get("regs"), "sass_insns": rec.get("insns"),
                 "clean_sass": rec.get("clean_sass"), "gates": rec["gates"],
                 "dose": sp.dose, "cold": sp.cold, "models": rec.get("models"),
                 "source": sp.source}
        for k in ("dose", "cold"):
            info = getattr(sp, k)
            if info is not None:
                entry[k] = dict(info, fence_pairs={"expected": rec.get("pairs_expected"), "got": rec.get("pairs")},
                                predicated_pairs=rec.get("predicated_pairs"))
        if "diff" in rec:
            entry["diff"] = rec["diff"]
        if "sasspos" in rec:
            entry["sasspos"] = rec["sasspos"]
        if "error" in rec:
            entry["error"] = rec["error"]
        for k in ("original_sass_of", "aa_cubin"):
            if k in rec:
                entry[k] = rec[k]
        entry["sites"] = [{"line": s.line, "key": list(s.key) if s.key else None, "scale": str(s.scale),
                           "warps": sorted(s.warps), "origin": s.origin, "static": s.static,
                           **({"note": s.note} if s.note else {})} for s in rec.get("sites", [])]
        extra = [n for (k, names), n in MANUAL_NOTES.items() if k == cfg.kernel and sp.name in names]
        if sp.notes or extra:
            entry["notes"] = list(sp.notes) + extra
        dg = rec.get("digest")
        if dg is not None and sp.role in ("placement", "anchor") and dg in by_digest:
            keep = by_digest[dg]
            keep["aliases"] += [sp.name] + list(sp.aliases)
            keep.setdefault("alias_sources", {})[sp.name] = sp.source
            continue
        if dg is not None and sp.role in ("placement", "anchor"):
            by_digest[dg] = entry
        if dg is not None and sp.role in ("control", "dose"):
            same = next((v["name"] for v in variants if v["sass_sha256"] == dg), None)
            if same is not None:
                entry["same_sass_as"] = same
        variants.append(entry)
    return {"kernel": cfg.kernel, "harness": cfg.harness, "arch": cfg.arch, "gpu": cfg.gpu,
            "corpus_file": cfg.corpus_file, "entry": cfg.entry, "unit": cfg.unit,
            "toolchain": {"ptxas_argv": cfg.ptxas_argv, "source": cfg.toolchain_source},
            "launch_ref": cfg.launch_ref, "shapes": cfg.shapes, "variants": variants,
            "model_params": {"producer_warps": sorted(cfg.producer_warps),
                             "consumer_share": str(cfg.consumer_share)},
            "notes": cfg.notes}


# ================================================================================ group 1-2: our GEMMs

def gemm_kernel(name: str, dose: bool) -> dict:
    from hw.ptxswap.kernels import Kernel
    cfg = gemm_cfg(name)
    k = Kernel(name)
    base = Graphs(cfg.shipped_text, cfg.entry)
    profiles, cmap = load_profiles(cfg.stem, cfg.suite, cfg.gpu, cfg.entry)
    if cmap.raw["entries"][cfg.entry]["fingerprint"] != graph.fingerprint(base.fg):
        raise SystemExit(f"{name}: the profile MAP's graph fingerprint differs from the kept PTX's")
    forms = key_forms(profiles, base.nwarps)
    p9 = load_p9_profiles(cfg.stem, cfg.suite, cfg.gpu, cfg.entry, cmap)
    shapes_data = gemm_shapes_data(cfg.shapes, profiles, p9, cfg.tile, SMS[cfg.gpu])
    specs = [Spec("shipped", "placement", cfg.shipped_text, source=rel(k.kept_ptx()), sasspos="skip")]
    p6, same = p6_specs(cfg, cfg.shipped_text)
    specs[0].aliases = same
    corpus = k.corpus_ptx.read_text()
    p7 = p7_specs(cfg, cfg.shipped_text, corpus, [("por", "optimize", "relaxed"), ("pos", "optimize", "strict")])
    if not p7:
        cfg.notes.append("P7 ran `repair` on this kernel; its union-trained profiled outputs equal its static ones "
                         "(build/p7/outputs/.../index.jsonl), so no profiled variant is added")
    placements = [s for s in p6 if s.role == "placement"] + p7
    specs += placements + [s for s in p6 if s.role == "anchor"]
    # cold padding
    cold = choose_cold_block(base, profiles)
    for n in (1, 2, 4):
        t = cold_text(cfg.shipped_text, cfg.entry, cold["ptx_line"], n)
        specs.append(Spec(f"cold{n}", "control", t, source=f"shipped + {n} fence(s) at PTX line {cold['ptx_line']}",
                          diff_expect={"inserted": n, "commented": 0}, sasspos="gate", extra_pairs=n,
                          cold=dict(cold, n=n)))
    if dose:
        for arm, ds in (("a", DOSE_A), ("b", DOSE_B), ("c", DOSE_C)):
            for d in ds:
                t, bare, info = dose_text(cfg.shipped_text, cfg.entry, arm, d)
                sp = Spec(f"d{arm}{d}", "dose", t, source=f"shipped + dose arm {arm}, d = {d}",
                          diff_text=bare if arm == "c" else None,
                          diff_expect={"inserted": info["added_fences"], "commented": 0}, sasspos="gate",
                          extra_pairs=info["added_fences"], dose=info)
                if arm == "c":
                    info["perturbation"] = ("guard branch `@%p bra` on the kernel's own issuer predicate (the "
                                            "warp that issues the TMA store) around the padding fences: one "
                                            "more branch and label per subtile in every consumer warp")
                specs.append(sp)
    allowed = None
    if name in VALIDATED:
        allowed = set()
        for sp in specs:
            if sp.name in VALIDATED[name] or set(sp.aliases) & set(VALIDATED[name]):
                sites, _ = fence_sites(base, sp.text, cfg.entry)
                allowed |= {s.key for s in sites}
        allowed.add(("block", cold["block"]))       # a never-running path: 0 at every profiled shape
        cfg.notes.append(f"unprofiled shapes: per-key closed forms a + b*C/T (C = {SMS[cfg.gpu]} CTAs) for the keys of "
                         f"{', '.join(VALIDATED[name])} (validated out of sample, results/p7-fu.md), and the cold block (count 0 at every profiled shape)")
    else:
        cfg.notes.append("unprofiled shapes: count null (no validated closed form; D9: profiling-copy run in the job)")
    entry = build_kernel(cfg, specs, shapes_data, forms, allowed, base)
    entry["profiles"] = {s: p for s, (_, _, p) in profiles.items()}
    note_p9(entry, p9, profiles)
    prod = set(cfg.producer_warps)
    for site in entry["variants"][0]["sites"]:
        w = set(site["warps"])
        if w & prod and w - prod:
            sd = next((x for x in shapes_data if x.counts is not None), None)
            key = tuple(site["key"]) if site["key"] else None
            per = (float(Fraction(sd.counts.get(key, 0), sd.units) * Fraction(site["scale"]))
                   if sd is not None and key is not None else None)
            entry["notes"].append(
                f"shipped fence at PTX line {site['line']}: guards.py gives warps {sorted(w)} (producer and consumer), "
                f"so it counts as a consumer site run by {len(w)} warps (rounds += count / {len(w)}); P7 measured "
                f"{per} executions per tile at {sd.shape if sd else '-'}, so fewer warps run it: the guard "
                f"over-approximates and `rounds` under-counts this site (one warp would give {per} rounds)")
    return entry


# ================================================================================ groups 3-5: Triton, TileLang, Figure 2

NAME_ORDER = ["rr", "rs", "rd", "rsu", "ra", "rah", "or", "os", "od", "osu", "oa", "oah", "por", "pos"]
TRITON_PART = {"h100": "build/jobs/p7_parts/triton_h100_r2", "b200": "build/jobs/p7_parts/triton_b200_r2"}
TILELANG_PART = {"h100": "build/jobs/p6_parts/tilelang_h100", "b200": "build/jobs/p6_parts/tilelang_b200"}
FIG2_SHAPES = ["it64_rare0", "it64_rare4", "it64_rare64"]


def corpus_cf(suite: str, key: str):
    for cf in toolchain.corpus_files(suites=[suite]):
        if cf.key == f"{suite}/{key}":
            return cf
    raise SystemExit(f"{suite}/{key}: not in corpus/out/{suite}/meta.json")


def code_of(op: str, mode: str, train) -> str:
    if train == ["union"]:
        return {"relaxed": "por", "strict": "pos"}[mode]
    return CODE[(op, mode)]


def grouped_specs(rows: list[dict], base_sha: str, what: str) -> tuple[list[Spec], list[str]]:
    """rows = [{"op", "mode", "train", "ptx", "sha256", "source"}]: one placement Spec per distinct
    PTX (named by NAME_ORDER, the other codes as aliases), and the codes whose PTX is the input
    (aliases of the baseline)."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["sha256"], []).append(r)
    same, specs = [], []
    for sha, rs in by.items():
        codes = sorted({code_of(r["op"], r["mode"], r["train"]) for r in rs}, key=NAME_ORDER.index)
        if sha == base_sha:
            same += codes
            continue
        first = next(r for r in rs if code_of(r["op"], r["mode"], r["train"]) == codes[0])
        text = (F / first["ptx"]).read_text()
        if sha_text(text) != sha:
            raise SystemExit(f"{first['ptx']}: sha256 differs from {what}")
        op = first["op"]
        specs.append(Spec(codes[0], "placement", text, op, first["mode"], first["train"], aliases=codes[1:],
                          source=f"{first['ptx']} ({first['source']})", sasspos="gate" if op == "repair" else "report"))
    specs.sort(key=lambda sp: NAME_ORDER.index(sp.name))
    return specs, same


def p7_index_rows(suite: str, key: str) -> list[dict]:
    """P7's static and union-trained outputs of build/p7/outputs/<suite>/<key>/index.jsonl."""
    idx = F / "build/p7/outputs" / suite / key / "index.jsonl"
    rows = []
    for line in idx.read_text().splitlines():
        r = json.loads(line) if line.strip() else None
        if r and r["train"] in (None, ["union"]):
            rows.append({"op": r["operation"], "mode": r["mode"], "train": r["train"], "ptx": r["ptx"],
                         "sha256": r["sha256"], "source": "P7 " + ("union-trained profiled" if r["train"] else "static")
                         + f" {r['operation']} --mode {r['mode']}"})
    return rows


def generic_kernel(*, kernel: str, suite: str, key: str, harness: str, gpu: str, unit: str, launch_ref: dict,
                   specs_fn, shapes: list | None = None, baseline: str = "shipped", aa_cubin=None,
                   original_sass=None, producer=frozenset(), notes=()) -> dict:
    cf = corpus_cf(suite, key)
    text = cf.path.read_text()
    argv = toolchain.ptxas_command(cf)
    mod = parse(text)
    entries = [f.name for f in mod.entries()]
    if len(entries) != 1:
        raise SystemExit(f"{key}: {len(entries)} entries")
    entry = entries[0]
    base = Graphs(text, entry)
    profiles, cmap = load_profiles(key, suite, gpu, entry)
    # the counter keys are CFG blocks / edges of this very PTX: the MAP's sha256 must be the corpus PTX's
    # (its graph fingerprint also hashes the fence graph's mode-dependent attributes, so it is not compared)
    if cmap.raw.get("sha256") != sha_text(text):
        raise SystemExit(f"{key}: the profile MAP was made from another PTX")
    shapes = shapes or list(profiles)
    missing = [s for s in shapes if s not in profiles]
    if missing:
        raise SystemExit(f"{key}: no P7 profile at {missing} (have {sorted(profiles)})")
    cfg = KernelCfg(kernel=kernel, harness=harness, arch=cf.arch, gpu=gpu, corpus_file=f"{suite}/{key}", entry=entry,
                    unit=unit, shipped_text=text, ptxas_argv=argv,
                    toolchain_source=("Triton's saved ptxas argv (corpus/out/triton/meta.json)" if "ptxas" in cf.meta
                                      else "toolchain.nvcc_ptxas_step of the corpus nvcc command") + f" on {rel(cf.path)}",
                    launch_ref=launch_ref, shapes=shapes, suite=suite, stem=key, original_sass=original_sass,
                    producer_warps=frozenset(producer), aa_cubin=aa_cubin, notes=list(notes))
    shapes_data = [ShapeData(s, profiles[s][0], profiles[s][1], "p7-measured", profiles[s][2]) for s in shapes]
    first = Spec(baseline, "placement" if baseline == "shipped" else "anchor", text, source=rel(cf.path),
                 sasspos="skip", expect="exact" if baseline == "shipped" else "any")
    placements, same = specs_fn(cfg, text)
    first.aliases = same
    specs = [first] + placements
    cold = probe_cold_block(cfg, base, {s: profiles[s] for s in shapes})
    for n in (1, 2, 4):
        t = cold_text(text, entry, cold["ptx_line"], n)
        specs.append(Spec(f"cold{n}", "control", t, source=f"{baseline} + {n} fence(s) at PTX line {cold['ptx_line']}",
                          diff_expect={"inserted": n, "commented": 0}, sasspos="gate", extra_pairs=n,
                          expect=first.expect, cold=dict(cold, n=n)))
    cfg.notes.append("every shape has a P7 measured profile (count_source p7-measured)")
    if not cfg.producer_warps:
        cfg.notes.append("no producer warps declared: rounds_producer1 = rounds")
    built = build_kernel(cfg, specs, shapes_data, None, None, base)
    built["profiles"] = {s: profiles[s][2] for s in shapes}
    return built


def triton_kernel(key: str) -> dict:
    gpu = "h100" if key.endswith("sm_90a") else "b200"
    part = TRITON_PART[gpu]
    pm = json.loads((F / part / "manifest.json").read_text())["kernels"][key]
    cf = corpus_cf("triton", key)

    def specs_fn(cfg, text):
        rows = p7_index_rows("triton", key)
        notes = []
        if gpu == "h100":       # the static optimize outputs P7 round 2 also shipped (build/p7/triton/variants/)
            for name, v in pm["variants"].items():
                if not name.startswith("xopt"):
                    continue
                src = v.get("source_ptx") or v.get("ptx")
                for m in v["modes"]:
                    mm = re.match(r"static (optimize|repair):(\S+)", m)
                    if mm:
                        rows.append({"op": mm.group(1), "mode": mm.group(2), "train": None, "ptx": src,
                                     "sha256": sha_file(F / src), "source": f"P7 round 2 part {part} {name}"})
        specs, same = grouped_specs(rows, sha_text(text), "build/p7/outputs index.jsonl")
        return specs, same

    unit = "cta" if key.startswith("attn") else "tile"
    return generic_kernel(kernel=key, suite="triton", key=key, harness="triton", gpu=gpu, unit=unit,
                          launch_ref={"part": part, "kernel": key}, specs_fn=specs_fn,
                          shapes=[s["name"] for s in pm["shapes"]], aa_cubin=F / cf.meta["cubin"],
                          original_sass=F / cf.meta["cubin"],
                          notes=[f"shipped = the corpus PTX assembled with Triton's ptxas argv; aa_byte_identical "
                                 f"gates it against Triton's saved cubin {cf.meta['cubin']}",
                                 "P7 units: tiles = " + ("CTAs (Z*H*N_CTX/BLOCK_M)" if unit == "cta"
                                                         else "output tiles") + " of one launch"])


def tilelang_kernel(key: str) -> dict:
    gpu = "h100" if key.endswith("sm_90a") else "b200"
    vj = json.loads((F / "build/p6/tilelang/variants.json").read_text())[key]

    def specs_fn(cfg, text):
        if vj["source_sha256"] != sha_text(text):
            raise SystemExit(f"{key}: build/p6/tilelang was placed on another input")
        rows = []
        for code, m in vj["modes"].items():
            if m.get("rc") != 0:
                continue
            op, mode = MODE_OF[code]
            rows.append({"op": op, "mode": mode, "train": None, "ptx": m["ptx"], "sha256": m["ptx_sha256"],
                         "source": f"P6 repair --mode {mode}"})
        return grouped_specs(rows, sha_text(text), "build/p6/tilelang/variants.json")

    orig = F / "build/p6/tilelang/asm" / key / "original.cubin"
    return generic_kernel(kernel=key, suite="tilelang", key=key, harness="tilelang", gpu=gpu, unit="cta",
                          launch_ref={"part": TILELANG_PART[gpu], "kernel": key}, specs_fn=specs_fn,
                          original_sass=orig if orig.is_file() else None,
                          notes=["shipped = the corpus PTX assembled with nvcc's ptxas step (as P6 built "
                                 "build/p6/tilelang/asm/<k>/original.cubin; original_sass gates against it)"])


def fig2_kernel() -> dict:
    key = "fig2_none.sm_90a"

    def specs_fn(cfg, text):
        specs, same = grouped_specs(p7_index_rows("synthetic", key), sha_text(text),
                                    "build/p7/outputs/synthetic index.jsonl")
        # the Guide placement (corpus/src/fig2.cu -DPLACEMENT_GUIDE): its fences put into the none PTX
        guide = corpus_cf("synthetic", "fig2_guide.sm_90a").path.read_text()
        a, b = text.split("\n"), guide.split("\n")
        out = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
            out += a[i1:i2]
            if tag in ("insert", "replace"):
                out += [line for line in b[j1:j2] if line.strip() == FENCE_LINE]
        gt = "\n".join(out)
        if gt.count(FENCE_LINE) != guide.count(FENCE_LINE):
            raise SystemExit("fig2 guide: fences not transferred")
        specs.append(Spec("guide", "placement", gt, None, None, None, source=(
            "corpus/out/synthetic/fig2_guide.sm_90a.ptx: its fence statements inserted into the none PTX at "
            "the same lines (the guide compile's .loc / inline-asm comment / debug-string lines left out)"),
            sasspos="report"))
        return specs, same

    return generic_kernel(kernel="fig2.sm_90a", suite="synthetic", key=key, harness="fig2", gpu="h100",
                          unit="cta-iteration", launch_ref={"part": "build/jobs/p7_parts/fig2_r2_h100", "kernel": "fig2"},
                          specs_fn=specs_fn, shapes=FIG2_SHAPES, baseline="none",
                          notes=["baseline `none` = corpus fig2_none (no proxy fence; its output is expected "
                                 "wrong, expect any): every other variant is compared with it",
                                 "shape it<n>_rare<k>: n iterations, k rare ones (P7's pattern seed 578)"])

# ================================================================================ P9 profiles (D9), --refresh

P9_NOTE = "shapes {shapes}: P9 profiling-copy profiles (count_source p9-measured; hw/p9/prof_extra.py, D9)"


def note_p9(entry: dict, p9: dict, p7: dict) -> None:
    """The P9-profiled shapes in entry["profiles"] and one note (idempotent)."""
    used = {s: p for s, (_, _, p) in p9.items() if s not in p7 and s in entry["shapes"]}
    if not used:
        return
    entry.setdefault("profiles", {}).update(used)
    notes = [n for n in entry.get("notes", []) if not n.startswith("shapes ") or "p9-measured" not in n]
    if all(s in p7 or s in p9 for s in entry["shapes"]):      # no shape is left unprofiled
        notes = [n for n in notes if not n.startswith("unprofiled shapes:")]
    entry["notes"] = notes + [P9_NOTE.format(shapes=", ".join(sorted(used)))]


def sites_of(v: dict) -> list[Site]:
    """A manifest variant's fence sites, as fence_sites() found them at build time."""
    return [Site(s["line"], profkeys.key_from_json(s["key"]) if s["key"] else None, Fraction(s["scale"]),
                 frozenset(s["warps"]), s["origin"], s["static"], s.get("note", "")) for s in v["sites"]]


MODEL_KEYS = ("count", "rounds", "rounds_producer1", "static", "count_source")


def refresh_models(entry: dict, p7: dict, p9: dict, tile: tuple, sms: int) -> list[dict]:
    """Recompute models[shape] of every variant of a GEMM entry from its stored sites (no PTX, no
    cubin) at every shape with a measured profile; P9-profiled shapes become `p9-measured`. Shapes
    without any profile keep their stored model (closed forms depend on P7's profiles only, which
    did not change). Gate: at every P7-profiled shape the recomputed model equals the stored one
    (else the stored sites are not the ones the build scored: refused). Returns the changes."""
    p9 = {s: x for s, x in p9.items() if s in entry["shapes"]}
    sds = [sd for sd in gemm_shapes_data(entry["shapes"], p7, p9, tile, sms) if sd.counts is not None]
    prod = frozenset(entry["model_params"]["producer_warps"])
    share = Fraction(entry["model_params"]["consumer_share"])
    changes = []
    for v in entry["variants"]:
        new = models(sites_of(v), sds, None, None, prod, share)
        for shape, row in new.items():
            old = v["models"].get(shape) or {}
            if shape in p7:
                if any(old.get(k) != row.get(k) for k in MODEL_KEYS):
                    raise SystemExit(f"{entry['kernel']} {v['name']} {shape}: recomputed {row} != stored {old}")
                continue
            if any(old.get(k) != row.get(k) for k in MODEL_KEYS) or old.get("profile") != row.get("profile"):
                changes.append({"kernel": entry["kernel"], "variant": v["name"], "shape": shape,
                                "old": {k: old.get(k) for k in ("count", "rounds", "count_source")},
                                "new": {k: row.get(k) for k in ("count", "rounds", "count_source")}})
            v["models"][shape] = row
    note_p9(entry, p9, p7)
    return changes


def refresh_entry(entry: dict) -> list[dict]:
    """--refresh for one manifest entry: the GEMMs with P9 profiles get their models recomputed."""
    suite, stem = entry["corpus_file"].split("/", 1)
    if not (P9_PROFILES / suite / stem).is_dir():
        return []
    if entry["harness"] != "gemm":
        raise SystemExit(f"{entry['kernel']}: P9 profiles are read for the GEMMs only")
    p7, cmap = load_profiles(stem, suite, entry["gpu"], entry["entry"])
    p9 = load_p9_profiles(stem, suite, entry["gpu"], entry["entry"], cmap)
    if not p9:
        return []
    return refresh_models(entry, p7, p9, GEMM_TILE, SMS[entry["gpu"]])


def refresh_all() -> list[dict]:
    if not MANIFEST.exists():
        return []
    data = json.loads(MANIFEST.read_text())
    changed, changes = [], []
    for e in data["kernels"]:
        c = refresh_entry(e)
        if c or (P9_PROFILES / e["corpus_file"]).is_dir():
            changed.append(e)
        changes += c
    for c in changes:
        log(f"refresh: {c['kernel']} {c['variant']} {c['shape']}: {c['old']} -> {c['new']}")
    log(f"refresh: {len(changes)} model(s) changed in {len(changed)} kernel(s)")
    return changed


REFRESHED_FIELDS = ("profiles", "notes")


def write_refreshed(refreshed: list[dict]) -> None:
    """Write --refresh's results into the manifest as it is NOW (re-read just before writing, so a
    concurrent rewrite of other fields, e.g. clean_sass by scripts/p9_reclass.py, is kept): per
    refreshed kernel only each variant's `models` and the entry's `profiles` / `notes` are replaced."""
    data = json.loads(MANIFEST.read_text())
    by = {k["kernel"]: k for k in data["kernels"]}
    out = []
    for r in refreshed:
        cur = by[r["kernel"]]
        vr = {v["name"]: v for v in r["variants"]}
        if [v["name"] for v in cur["variants"]] != list(vr):
            raise SystemExit(f"{r['kernel']}: the manifest's variants changed during the refresh; run it again")
        for v in cur["variants"]:
            v["models"] = vr[v["name"]]["models"]
        for f in REFRESHED_FIELDS:
            if f in r:
                cur[f] = r[f]
        out.append(cur)
    write_manifest(out)


# ================================================================================ manifest

def write_manifest(entries: list[dict]) -> None:
    data = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"schema": SCHEMA, "kernels": []}
    by = {k["kernel"]: finalize_entry(k) for k in data["kernels"]}
    for e in entries:
        by[e["kernel"]] = finalize_entry(e)
    order = [k for g in GROUPS.values() for k in g]
    data["kernels"] = sorted(by.values(), key=lambda e: order.index(e["kernel"]) if e["kernel"] in order else 999)
    data["schema"] = SCHEMA
    data["generated_by"] = "scripts/p9_variants.py"
    MANIFEST.write_text(json.dumps(data, indent=1) + "\n")
    log(f"wrote {rel(MANIFEST)} ({len(data['kernels'])} kernels)")


TRITON = ["attn_fwd.sm_90a", "attn_fwd_causal.sm_90a", "matmul_persistent.sm_90a", "matmul_persistent_subtile.sm_90a",
          "attn_fwd.sm_100a", "attn_fwd_causal.sm_100a", "attn_fwd_ws.sm_100a", "matmul_persistent.sm_100a",
          "matmul_persistent_subtile.sm_100a", "matmul_persistent_ws.sm_100a"]
TILELANG = ["fa_fwd.sm_90a", "issue2634_dense.sm_90a", "fa_fwd.sm_100a", "fa_fwd_perf.sm_100a",
            "fa_fwd_causal.sm_100a"]
GROUPS = {
    "1": ["coop_c1", "pingpong_c1"],
    "2": ["coop_c2", "sm100_1sm_c1", "sm100_2sm_c2"],
    "3": TRITON,
    "4": TILELANG,
    "5": ["fig2.sm_90a"],
}
BUILDERS = {
    "coop_c1": lambda: gemm_kernel("coop_c1", dose=True),
    "pingpong_c1": lambda: gemm_kernel("pingpong_c1", dose=False),
    "coop_c2": lambda: gemm_kernel("coop_c2", dose=False),
    "sm100_1sm_c1": lambda: gemm_kernel("sm100_1sm_c1", dose=False),
    "sm100_2sm_c2": lambda: gemm_kernel("sm100_2sm_c2", dose=False),
    **{k: (lambda k=k: triton_kernel(k)) for k in TRITON},
    **{k: (lambda k=k: tilelang_kernel(k)) for k in TILELANG},
    "fig2.sm_90a": fig2_kernel,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--kernel", action="append", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--refresh", action="store_true",
                    help="rewrite the manifest's derived fields (baseline, accepted gates) and the GEMMs' "
                         "models at P9-profiled shapes (results/p9-profiles); builds nothing")
    args = ap.parse_args(argv)
    if args.list:
        for g, ks in GROUPS.items():
            print(g, " ".join(ks))
        return 0
    if args.refresh:
        write_refreshed(refresh_all())
        return 0
    names = list(args.kernel)
    for g in args.group:
        names += [k for gg, ks in GROUPS.items() if g in (gg, "all") for k in ks]
    if not names:
        ap.error("give --group or --kernel")
    for name in names:
        t0 = time.perf_counter()
        entry = BUILDERS[name]()
        write_manifest([entry])
        log(f"{name}: done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
