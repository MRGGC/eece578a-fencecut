#!/usr/bin/env python3
"""P6a: build the litmus job bundles that run fencecut's outputs on H100 and B200 (personal/p6-plan.md,
Part 1, steps 1-2). Local only: no GPU job is submitted here.

    free -m && HEAVY_LOCK_DIR=... scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p6a_build.py
    ... p6a_build.py --dedupe-only          # step (a) only: build/p6a/dedupe.{json,md}

Steps:
  (a) dedupe   every fencecut output function of results/litmus-replace/manifest.json against every hand
               row of its family, by PTX statements (labels normalized, comments and .loc dropped), then
               by SASS (cuobjdump, with control bits). An output whose SASS equals a CPSC 521 hand row is
               "inherited": it runs at weight 1 and cites the CPSC 521 result that confirmed the row. Outputs
               of one family with the same SASS share one arm.
  (b) merge    per (arch, stem): the input build's PTX plus renamed copies of the needed functions
               (`tl_<fam>__<row>__fc_<m><o>`; m = r/s/d/u for relaxed/strict/defensive/strict-unweighted,
               o = r/o for repair/optimize), their placebo twins (`__plc_all`: every fence of the placement
               becomes fence.acq_rel.cta; `__plc_pair`: only the fences on the litmus test pair) and the
               predicated fence (`tl_mpa__none__fc_rr__pred`: the relaxed repair's fence under
               `@p`, p = (Params.delay != 0)). One ptxas run with the producer's flags. Merge gate: each
               renamed fencecut function has the SASS of its source cubin; twins and the predicated copy
               differ from their arm only at the fence; every original function keeps its input-build SASS;
               registers and shared memory equal. Any failure refuses the bundle.
  (c) registry the tma-litmus build/registry.json with alias rows (a copy of the source row, new id and kernel,
               plus a `fencecut` note).
  (d) configs  from the frozen / P7 templates: phase calibration, fresh seeds 710-749, arms with weights sized
               from measured launch rates.
  (e) bundles  build/jobs/p6a_h100 and build/jobs/p6a_b200: runner/ (copied whole), build/registry.json,
               build/<arch>/{util,<stems>}.cubin, configs/, p6a_job.py (gate config first, then the main config)
               and manifest.json (sha256 of every file, checked on the worker).
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fencecut import sasslib, sasspos, toolchain  # noqa: E402

TL = pathlib.Path(os.environ.get("TMA_LITMUS") or ROOT.parent.parent.parent / "CPSC_521" / "project" / "tma-litmus")
TL_REGISTRY = TL / "build" / "registry.json"
TL_BUILD = TL / "build"
LITMUS = ROOT / "corpus" / "out" / "litmus"
LR = ROOT / "results" / "litmus-replace"
LR_JSON = ROOT / "results" / "litmus-replace.json"
OUT = ROOT / "build" / "p6a"
JOBS = ROOT / "build" / "jobs"
CAPPED = ROOT / "scripts" / "capped.sh"

MODE_TAG = {"relaxed": "r", "strict": "s", "defensive": "d", "strict-unweighted": "u"}
OP_TAG = {"repair": "r", "optimize": "o"}
# arm priority when several outputs share one SASS body: repairs first, relaxed first
TAG_ORDER = ["rr", "sr", "ur", "dr", "ro", "so", "uo", "do"]
MODES = tuple(MODE_TAG)
GPU_ARCH = {"h100": "sm_90a", "b200": "sm_100a"}

# The families that run, per GPU, and their contexts (plan Part 1, step 2). mpa_ca*, cld and gla have no
# window and are skipped; srcr/mpc/mpg are async->generic tests (not placed by fencecut).
RUN_FAMILIES = {
    "sm_90a": ("corw", "war", "cowr", "mpa", "mpa_relay", "mpa_t", "mpx", "wga"),
    "sm_100a": ("tca", "mpa"),
}
STORE_SHAPES = ("mpa", "mpa_relay", "mpa_t", "mpx", "wga", "tca", "cowr")   # RAW: acq_rel does not hide
LOAD_SHAPES = ("corw", "war")                                               # WAR: any drain hides
# The CPSC 521 result that confirmed a family's hand rows (cited for inherited outputs).
CONFIRMED_BY = {
    "mpa": "tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md)",
    "mpa_relay": "tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D)",
    "cowr": "tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm A)",
    "corw": "tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm B2)",
    "war": "tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm B2)",
    "mpx": "tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration)",
    "mpa_t": "tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration)",
    "wga": "tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration)",
    "tca": "tma-litmus results/2026-11-30-p7-tca.md (P7 probe v2, calibration; timing-explained)",
}

FENCE_RE = re.compile(r"^(\s*)(@!?%\w+\s+)?fence\.proxy\.async\.shared::cta\s*;\s*$")
ENTRY_RE = re.compile(r"^(?:\.visible\s+|\.weak\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)\s*\(?")
LABEL_RE = re.compile(r"\$L__BB\d+_\d+")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/")
DELAY_OFFSET = 48          # tl::Params.delay: the 7th u64 (tma-litmus runner/params.py)
ACQREL = "fence.acq_rel.cta;"


# ---------------------------------------------------------------------------------- PTX text
def functions(text: str) -> dict[str, tuple[int, int]]:
    """{function name: (first line index, index of its closing '}' line)} of a PTX module. Functions start
    with a `.visible .entry name(` (or `.func`) line at column 0 and end at the first '}' at column 0."""
    lines = text.split("\n")
    out, i = {}, 0
    while i < len(lines):
        m = ENTRY_RE.match(lines[i])
        if m and lines[i].startswith("."):
            j = i + 1
            while j < len(lines) and lines[j].rstrip() != "}":
                j += 1
            if j == len(lines):
                raise ValueError(f"function {m.group(1)} has no closing brace")
            out[m.group(1)] = (i, j)
            i = j
        i += 1
    return out


def function_text(text: str, name: str, spans: dict | None = None) -> str:
    spans = spans or functions(text)
    a, b = spans[name]
    return "\n".join(text.split("\n")[a:b + 1])


def normalize_ptx(fn: str, name: str) -> list[str]:
    """The function's statements for comparison: comments (fencecut's `/* removed by fencecut */`
    included), `.loc`/`.file`/`.reg` directives and blank lines dropped, the name and parameter names
    replaced, labels renumbered in order of first use, whitespace collapsed."""
    out, labels = [], {}
    for raw in fn.split("\n"):
        s = BLOCK_COMMENT_RE.sub("", raw)
        s = s.split("//", 1)[0].strip()
        if not s or s.startswith((".loc", ".file", ".reg", ".pragma")):
            continue
        if ENTRY_RE.match(s) and s.startswith("."):
            s = ".entry ("
        s = s.replace(name + "_param_", "P_param_")
        s = LABEL_RE.sub(lambda m: labels.setdefault(m.group(0), f"$L{len(labels)}"), s)
        out.append(re.sub(r"\s+", " ", s))
    return out


def ptx_key(fn: str, name: str) -> str:
    return hashlib.sha256("\n".join(normalize_ptx(fn, name)).encode()).hexdigest()


def rename(fn: str, old: str, new: str) -> str:
    """The function under a new name: the `.entry` line and its parameter names."""
    lines = fn.split("\n")
    m = ENTRY_RE.match(lines[0])
    if not m or m.group(1) != old:
        raise ValueError(f"not the function {old}: {lines[0][:80]}")
    lines[0] = re.sub(rf"\b{re.escape(old)}\b", new, lines[0], count=1)
    body = "\n".join(lines)
    return re.sub(rf"\b{re.escape(old)}_param_(\d+)", rf"{new}_param_\1", body)


def param_name(fn: str) -> str:
    """The name of the single by-value tl::Params parameter."""
    m = re.search(r"\.param\s+\.align\s+\d+\s+\.b8\s+([\w$]+)\[128\]", fn)
    if not m:
        raise ValueError("no 128-byte .param (tl::Params) in the function")
    return m.group(1)


def insert_functions(module: str, fns: list[str]) -> str:
    """The module with `fns` appended after its last function (before the trailing .file / .section
    directives)."""
    spans = functions(module)
    end = max(b for _, b in spans.values())
    lines = module.split("\n")
    add = []
    for fn in fns:
        add += ["", fn]
    return "\n".join(lines[:end + 1] + add + lines[end + 1:])


def header_and_tail(module: str) -> tuple[str, str]:
    """The module's text before its first function, and its `.file` directives: enough, with one
    function, for fencecut's parser and LineInfo (a mini module for the checker)."""
    lines = module.split("\n")
    first = min(a for a, _ in functions(module).values())
    head = lines[:first]
    while head and head[-1].strip().startswith("// .globl"):
        head.pop()
    files = [l for l in lines if l.strip().startswith(".file")]
    return "\n".join(head), "\n".join(files)


# ---------------------------------------------------------------------------------- fences in an output
def diff_map(a: list[str], b: list[str]) -> tuple[dict[int, int], list[int]]:
    """(a index -> b index for equal lines, b indices inserted) between an input and an output function."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    amap, inserted = {}, []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                amap[i1 + k] = j1 + k
        elif tag in ("insert", "replace"):
            inserted += range(j1, j2)
    return amap, inserted


def placement_fences(fn_in: str, fn_out: str, kept_rel: list[int]) -> dict:
    """Line indices (in fn_out) of the fences of fencecut's placement: the fences it inserted, and the
    input fences it kept (kept_rel: their line indices in fn_in, from the report's `kept`)."""
    a, b = fn_in.split("\n"), fn_out.split("\n")
    amap, inserted = diff_map(a, b)
    added = [j for j in inserted if FENCE_RE.match(b[j])]
    kept = []
    for i in kept_rel:
        j = amap.get(i)
        if j is None or not FENCE_RE.match(b[j]):
            raise ValueError(f"kept fence at input line +{i} not found in the output")
        kept.append(j)
    return {"added": added, "kept": kept, "all": sorted(added + kept)}


def with_acqrel(fn: str, idxs: list[int]) -> str:
    """The function with the fences at line indices `idxs` replaced by fence.acq_rel.cta."""
    lines = fn.split("\n")
    for j in idxs:
        m = FENCE_RE.match(lines[j])
        if not m or m.group(2):
            raise ValueError(f"line {j} is not an unpredicated proxy fence: {lines[j]!r}")
        lines[j] = m.group(1) + ACQREL
    return "\n".join(lines)


def predicated(fn: str, idxs: list[int], tag: str = "fcp") -> str:
    """The function with the fences at `idxs` predicated on (Params.delay != 0): each becomes
    `ld.param.u64 %rd_<tag>, [<param>+48]; setp.ne.u64 %p_<tag>, %rd_<tag>, 0; @%p_<tag> fence...`,
    with the two registers declared after the function's opening brace."""
    lines = fn.split("\n")
    pname = param_name(fn)
    rd, p = f"%rd_{tag}", f"%p_{tag}"
    for j in sorted(idxs, reverse=True):
        m = FENCE_RE.match(lines[j])
        if not m or m.group(2):
            raise ValueError(f"line {j} is not an unpredicated proxy fence: {lines[j]!r}")
        ind = m.group(1)
        lines[j:j + 1] = [f"{ind}ld.param.u64 {rd}, [{pname}+{DELAY_OFFSET}];",
                          f"{ind}setp.ne.u64 {p}, {rd}, 0;",
                          f"{ind}@{p} fence.proxy.async.shared::cta;"]
    brace = lines.index("{")
    lines[brace + 1:brace + 1] = [f"\t.reg .pred {p};", f"\t.reg .b64 {rd};"]
    return "\n".join(lines)


def delay_flow(fn: str) -> dict:
    """Where Params.delay (u64 at byte 48) goes in one function. The litmus harness copies it to a shared
    knob word (roles.cuh publish_knobs, slot base+40) and the slot macros read that word back with
    ld.volatile.shared (item_args); only Delay/Spin items use the value. So the body ignores the delay when
    the parameter registers flow only through cvt/mov into st.shared, and every volatile load of that shared
    word has a dead result. `ignores` is that verdict; the rest says why."""
    pname = param_name(fn)
    lines = [l.strip() for l in fn.split("\n")]
    width = {"b64": 8, "u64": 8, "s64": 8, "b32": 4, "u32": 4, "s32": 4}
    taint = set()
    for vec, ty, dst, off in re.findall(rf"ld\.param\.(v[24]\.)?(\w+)\s+(\{{[^}}]*\}}|%\w+),\s*\[{re.escape(pname)}"
                                         rf"(?:\+(\d+))?\]", fn):
        off, n = int(off or 0), int(vec[1]) if vec else 1
        for k, name in enumerate([d.strip() for d in dst.strip("{}").split(",")][:n]):
            lo = off + k * width.get(ty, 8)
            if lo <= DELAY_OFFSET < lo + width.get(ty, 8):
                taint.add(name)
    param_regs = sorted(taint)
    defs, syms = {}, {}
    for l in lines:
        m = re.match(r"add\.[su]32\s+(%\w+),\s*(%\w+),\s*(\d+);", l)
        if m:
            defs[m.group(1)] = (m.group(2), int(m.group(3)))
        m = re.match(r"mov\.[bu]32\s+(%\w+),\s*([A-Za-z_$][\w$]*);", l)
        if m:
            syms[m.group(1)] = m.group(2)     # the shared array's symbol (one base register per use site)
    def slot(addr: str):
        m = re.fullmatch(r"(%\w+)(?:\+(\d+))?", addr.strip())
        if not m:
            return None
        base, k = m.group(1), int(m.group(2) or 0)
        if base in defs:
            base, k = defs[base][0], defs[base][1] + k
        return (syms.get(base, base), k)
    slots, other = set(), []
    changed = True
    while changed:
        changed = False
        for l in lines:
            if l.startswith(("//", ".", "ld.param")) or not l:
                continue
            srcs = [r for r in taint if re.search(rf"{re.escape(r)}\b", l)]
            if not srcs:
                continue
            m = re.match(r"(?:cvt\.\w+\.\w+|mov\.\w+)\s+(%\w+),\s*(%\w+);", l)
            if m and m.group(2) in taint:
                if m.group(1) not in taint:
                    taint.add(m.group(1))
                    changed = True
                continue
            m = re.match(r"st\.shared\.\w+\s+\[([^\]]+)\],\s*(%\w+);", l)
            if m and m.group(2) in taint and not any(re.search(rf"{re.escape(r)}\b", m.group(1)) for r in taint):
                slots.add(slot(m.group(1)))
                continue
            if l not in other:
                other.append(l)
    loads = []
    for l in lines:
        m = re.match(r"ld\.volatile\.shared\.\w+\s+(%\w+),\s*\[([^\]]+)\];", l)
        if m and slot(m.group(2)) in slots:
            uses = len(re.findall(rf"{re.escape(m.group(1))}\b", fn)) - 1
            loads.append({"reg": m.group(1), "uses": uses})
    ignores = not other and all(x["uses"] == 0 for x in loads)
    return {"ignores": ignores, "param_regs": param_regs, "published_slots": sorted(str(s) for s in slots),
            "volatile_loads": len(loads), "live_loads": sum(1 for x in loads if x["uses"]), "other_uses": other[:5]}


def delay_unused(fn: str) -> bool:
    return delay_flow(fn)["ignores"]


# ---------------------------------------------------------------------------------- SASS
def run_capped(cmd: list[str], cap: str = "3G") -> str:
    res = subprocess.run([str(CAPPED), "-m", cap, *cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({res.returncode}): {res.stderr[-800:]}")
    return res.stdout


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gunzip_to(src: pathlib.Path, dst: pathlib.Path) -> pathlib.Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(gzip.decompress(src.read_bytes()))
    return dst


class SassCache:
    """Per-function SASS ([text, stall, wr, rd, wait] per instruction) and resource usage of cubins,
    cached on disk by the cubin's sha256."""

    def __init__(self, root: pathlib.Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.mem: dict[str, dict] = {}

    def sass(self, cubin: pathlib.Path) -> dict[str, list]:
        key = sha256(cubin.read_bytes())
        if key in self.mem:
            return self.mem[key]
        path = self.root / f"{key}.sass.json"
        if path.exists():
            out = json.loads(path.read_text())
        else:
            funcs = sasslib.parse_sass(run_capped(["cuobjdump", "-sass", str(cubin)]))
            out = {f: [[i.text, i.ctrl.stall, i.ctrl.wr, i.ctrl.rd, i.ctrl.wait] for i in ins]
                   for f, ins in funcs.items()}
            path.write_text(json.dumps(out))
        self.mem[key] = out
        return out

    def res(self, cubin: pathlib.Path) -> dict[str, dict]:
        key = sha256(cubin.read_bytes())
        path = self.root / f"{key}.res.json"
        if path.exists():
            return json.loads(path.read_text())
        out = parse_res_usage(run_capped(["cuobjdump", "-res-usage", str(cubin)]))
        path.write_text(json.dumps(out))
        return out


RES_FUNC_RE = re.compile(r"Function (\S+):")
RES_KV_RE = re.compile(r"(REG|STACK|SHARED|LOCAL|TEXTURE|SURFACE|SAMPLER):(\d+)")


def parse_res_usage(text: str) -> dict[str, dict]:
    out, cur = {}, None
    for line in text.splitlines():
        m = RES_FUNC_RE.search(line)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if cur is not None:
            for k, v in RES_KV_RE.findall(line):
                out[cur][k] = int(v)
    return out


def norm_sass(insns: list, name: str | None = None) -> list:
    """SASS for comparison: the instruction text with the function's own name masked, with control bits."""
    out = []
    for text, *ctrl in insns:
        if name:
            text = text.replace(name, "<fn>")
        out.append((text, *ctrl))
    return out


def sass_key(insns: list, name: str | None = None) -> str:
    return sha256(json.dumps(norm_sass(insns, name)).encode())


def sass_ops(insns: list) -> list[str]:
    return [i[0] for i in insns]


# ---------------------------------------------------------------------------------- inputs
def registry() -> dict:
    return json.loads(TL_REGISTRY.read_text())


def family_rows(reg: dict) -> dict[str, dict]:
    return {f["name"]: f for f in reg["families"]}


def stem_of(fam: dict) -> str:
    return fam["source"].split("/")[-1].removesuffix(".cu")


@dataclasses.dataclass
class Output:
    """One fencecut output function: (arch, stem, mode, operation, entry)."""
    arch: str
    stem: str
    mode: str
    op: str
    family: str
    row: str
    entry: str
    variant: str               # 'baseline' (repair) or 'hand' (optimize)
    rclass: str                # litmus-replace class
    ptx: pathlib.Path
    cubin: pathlib.Path        # gzipped
    cubin_sha: str
    kept_lines: list[int]      # absolute input line numbers of the kept slot (hand) fences (whole entry)
    whole_added: list[str]
    pair_added: list[str]
    pair_kept: list[str]
    removed: list[str] = dataclasses.field(default_factory=list)
    kept_other: list[str] = dataclasses.field(default_factory=list)   # kept harness fences (not touched)

    @property
    def tag(self) -> str:
        return MODE_TAG[self.mode] + OP_TAG[self.op]

    @property
    def alias_row(self) -> str:
        return f"{self.row}__fc_{self.tag}"

    @property
    def alias_kernel(self) -> str:
        return f"tl_{self.family}__{self.alias_row}"


LINE_RE = re.compile(r"^L(\d+) ")


def load_outputs() -> list[Output]:
    man = json.loads((LR / "manifest.json").read_text())
    rows = json.loads(LR_JSON.read_text())["rows"]
    by = {(r["arch"], r["file"], r["mode"], r["operation"], r["entry"]): r for r in rows}
    outs = []
    for c in man["cubins"]:
        for r in c["rows"]:
            full = by[(c["arch"], c["file"], c["mode"], c["operation"], r["entry"])]
            # only the hand (slot) fences that optimize kept belong to the placement; the harness's
            # own fences (mbarrier init, prologue) are left alone by the twins
            kept = [f["line"] for f in full["fences_in"] if f["slot"] and f["status"].startswith("kept")]
            other = [f["where"] for f in full["fences_in"] if not f["slot"] and f["status"].startswith("kept")]
            outs.append(Output(c["arch"], c["file"], c["mode"], c["operation"], r["family"], r["row"], r["entry"],
                               r["variant"], r["class"],
                               ROOT / c["ptx"] if c.get("ptx") else input_ptx(c["file"], c["arch"]),
                               ROOT / c["cubin"], c["sha256"], kept,
                               full["whole"]["added"], full["pair"]["added"], full["pair"]["kept"],
                               full["whole"]["removed"], other))
    return outs


class Texts:
    """Cached module texts and function spans."""

    def __init__(self):
        self.mem: dict[pathlib.Path, tuple[str, dict]] = {}

    def module(self, path: pathlib.Path) -> tuple[str, dict]:
        if path not in self.mem:
            text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
            self.mem[path] = (text, functions(text))
        return self.mem[path]

    def fn(self, path: pathlib.Path, name: str) -> str:
        text, spans = self.module(path)
        return function_text(text, name, spans)

    def start(self, path: pathlib.Path, name: str) -> int:
        return self.module(path)[1][name][0]


def input_ptx(stem: str, arch: str) -> pathlib.Path:
    return LITMUS / f"{stem}.{arch}.ptx"


def input_cubin(stem: str, arch: str, scratch: pathlib.Path) -> pathlib.Path:
    return gunzip_to(LR / "input" / arch / f"{stem}.cubin.gz", scratch / "input" / arch / f"{stem}.cubin")


def output_cubin(o: Output, scratch: pathlib.Path) -> pathlib.Path:
    return gunzip_to(o.cubin, scratch / f"{o.mode}.{o.op}" / o.arch / f"{o.stem}.cubin")


# ---------------------------------------------------------------------------------- (a) dedupe
def dedupe(outs: list[Output], reg: dict, texts: Texts, sc: SassCache, scratch: pathlib.Path) -> dict:
    """Every output function against the rows of its family (PTX, then SASS)."""
    fams = family_rows(reg)
    recs = []
    for o in outs:
        fam = fams[o.family]
        src = input_ptx(o.stem, o.arch)
        fn_out = texts.fn(o.ptx, o.entry)
        fn_in = texts.fn(src, o.entry)
        k_out = ptx_key(fn_out, o.entry)
        changed = k_out != ptx_key(fn_in, o.entry)
        sass_out = sc.sass(output_cubin(o, scratch))[o.entry]
        sass_in_all = sc.sass(input_cubin(o.stem, o.arch, scratch))
        s_out = sass_key(sass_out, o.entry)
        ptx_eq, sass_eq = [], []
        present = set(texts.module(src)[1])
        for row in fam["rows"]:
            if row["kernel"] not in present or row["row_class"] == "baseline":
                continue
            if ptx_key(texts.fn(src, row["kernel"]), row["kernel"]) == k_out:
                ptx_eq.append(row["id"])
            if row["kernel"] in sass_in_all and sass_key(sass_in_all[row["kernel"]], row["kernel"]) == s_out:
                sass_eq.append(row["id"])
        none_kernel = next(r["kernel"] for r in fam["rows"] if r["row_class"] == "baseline")
        same_as_none = s_out == sass_key(sass_in_all[none_kernel], none_kernel)
        fenced = [r for r in sass_eq if next(x for x in fam["rows"] if x["id"] == r)["row_class"] == "fenced"]
        if not changed:
            kind = "unchanged"
        elif same_as_none:
            kind = "equals none"
        elif fenced:
            kind = "inherited"
        else:
            kind = "new"
        recs.append({"arch": o.arch, "stem": o.stem, "family": o.family, "row": o.row, "entry": o.entry,
                     "mode": o.mode, "operation": o.op, "tag": o.tag, "class": o.rclass, "changed": changed,
                     "ptx_equal": ptx_eq, "sass_equal": sass_eq, "inherited_from": fenced, "kind": kind,
                     "ptx_key": k_out[:16], "sass_key": s_out[:16], "sass_len": len(sass_out),
                     "fence_view": sum(1 for i in sass_out if "FENCE.VIEW.ASYNC.S" in i[0]),
                     "cites": CONFIRMED_BY.get(o.family) if fenced else None})
    return {"outputs": recs, "summary": dedupe_summary(recs)}


def dedupe_summary(recs: list[dict]) -> list[dict]:
    out = []
    for arch in sorted({r["arch"] for r in recs}):
        for op in ("repair", "optimize"):
            for mode in MODES:
                rs = [r for r in recs if (r["arch"], r["operation"], r["mode"]) == (arch, op, mode)]
                if not rs:
                    continue
                ch = [r for r in rs if r["changed"]]
                out.append({"arch": arch, "operation": op, "mode": mode, "outputs": len(rs), "changed": len(ch),
                            "ptx_equal_hand": sum(1 for r in ch if r["ptx_equal"]),
                            "sass_equal_hand": sum(1 for r in ch if r["inherited_from"]),
                            "ptx_and_sass": sum(1 for r in ch if r["ptx_equal"] and r["inherited_from"]),
                            "sass_only": sum(1 for r in ch if r["inherited_from"] and not r["ptx_equal"]),
                            "ptx_only": sum(1 for r in ch if r["ptx_equal"] and not r["inherited_from"]),
                            "new": sum(1 for r in ch if r["kind"] == "new")})
    return out


def dedupe_md(d: dict) -> list[str]:
    L = ["## Inherited and new outputs (step 1: dedupe)", "",
         "Each fencecut output function against every row of its family in the input build: by PTX statements "
         "(labels renumbered; comments, `.loc` and `.reg` dropped) and by SASS (`cuobjdump -sass`, text and "
         "control bits, the function's own name masked). SASS identity is decisive. *changed*: the output "
         "differs from its input function. *inherited*: its SASS equals a CPSC 521 hand row (`fenced`).", "",
         "| arch | op | mode | outputs | changed | = hand (PTX) | = hand (SASS) | both | SASS only | PTX only | new |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in d["summary"]:
        L.append(f"| {s['arch']} | {s['operation']} | {s['mode']} | {s['outputs']} | {s['changed']} | "
                 f"{s['ptx_equal_hand']} | {s['sass_equal_hand']} | {s['ptx_and_sass']} | {s['sass_only']} | "
                 f"{s['ptx_only']} | {s['new']} |")
    L += ["", "Changed outputs of the families that run (one line per output):", "",
          "| arch | family | row | op | mode | kind | = hand (SASS) | = hand (PTX) | FENCE.VIEW.ASYNC.S | evidence |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in d["outputs"]:
        if not r["changed"] or r["family"] not in RUN_FAMILIES.get(r["arch"], ()):
            continue
        L.append(f"| {r['arch']} | {r['family']} | {r['row']} | {r['operation']} | {r['mode']} | {r['kind']} | "
                 f"{', '.join(r['sass_equal']) or '—'} | {', '.join(r['ptx_equal']) or '—'} | {r['fence_view']} | "
                 f"{r['cites'] or '—'} |")
    return L + [""]


# ---------------------------------------------------------------------------------- pair fences (checker)
def mini_module(header: str, tail: str, fn: str) -> str:
    return f"{header}\n{fn}\n\n{tail}\n"


def pair_open(header: str, tail: str, fn: str, entry: str, family: str, readings) -> tuple[int, int, int]:
    """Open findings of `readings` on the litmus test pair (the oracle's tagged sources and sinks) in one
    function, with the numbers of tagged sources and sinks."""
    import litmus_replace as lr
    from fencecut import graph, placecheck
    from fencecut.classify import module_symbols
    from fencecut.ptx import parse
    mod = parse(mini_module(header, tail, fn))
    sym = module_symbols(mod)
    fg = graph.build_graph(mod, mod.function(entry), (set(sym[0]), set(sym[1])))
    rep, ns, nt = lr.pair_report(fg, mod, family)
    return len(placecheck.open_findings(rep, readings)), ns, nt


def readings_for(mode: str) -> tuple[str, ...]:
    from fencecut import placecheck
    return tuple(dict.fromkeys(placecheck.READINGS_OF[mode] + ("relaxed",)))


def pair_fences(header: str, tail: str, fn: str, entry: str, family: str, mode: str, fences: list[int]) -> dict:
    """The placement fences on the test pair: those whose replacement by fence.acq_rel.cta alone opens
    the pair (under the mode's readings and relaxed). Also the checker's view of the output and of the
    all-acq_rel twin."""
    rd = readings_for(mode)
    base, ns, nt = pair_open(header, tail, fn, entry, family, rd)
    every, _, _ = pair_open(header, tail, with_acqrel(fn, fences), entry, family, rd)
    single = {j: pair_open(header, tail, with_acqrel(fn, [j]), entry, family, rd)[0] for j in fences}
    return {"readings": list(rd), "sources": ns, "sinks": nt, "open_output": base, "open_all_acqrel": every,
            "open_single": {str(j): n for j, n in single.items()},
            "pair": [j for j in fences if single[j] > 0]}


# ---------------------------------------------------------------------------------- arms
@dataclasses.dataclass
class Fn:
    """A function to add to a merged module."""
    arch: str
    stem: str
    family: str
    name: str                   # new kernel name
    row: str                    # new registry row id
    source_row: str             # the registry row whose fields the alias copies
    text: str
    kind: str                   # 'fencecut' | 'twin_all' | 'twin_pair' | 'pred'
    src_cubin: pathlib.Path | None = None   # fencecut: the per-mode cubin it comes from
    src_entry: str | None = None
    parent: str | None = None   # twins / pred: the fencecut function they derive from
    replaced: int = 0           # twins: fences replaced; pred: fences predicated
    note: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Arm:
    row: str
    label: str
    weight: int
    kind: str                   # none | hand | placebo | new | inherited | twin_all | twin_pair | pT | pF | spin | control
    knobs: dict = dataclasses.field(default_factory=dict)
    note: str = ""
    new_of: str = ""            # twins: the new arm they belong to

    def spec(self) -> dict:
        out = {"row": self.row}
        if self.label != self.row:
            out["label"] = self.label
        out.update(self.knobs)
        if self.weight != 1:
            out["weight"] = self.weight
        return out


def group_outputs(outs: list[Output], ded: dict, arch: str, family: str) -> list[dict]:
    """The distinct changed outputs of one family on one arch (one per SASS body), each with every
    (mode, operation, row) that produced it; the representative is the first in TAG_ORDER."""
    rec = {(r["arch"], r["stem"], r["mode"], r["operation"], r["entry"]): r for r in ded["outputs"]}
    groups: dict[str, dict] = {}
    for o in outs:
        if o.arch != arch or o.family != family:
            continue
        r = rec[(o.arch, o.stem, o.mode, o.op, o.entry)]
        if not r["changed"] or r["kind"] == "equals none":
            continue
        g = groups.setdefault(r["sass_key"], {"members": [], "kind": r["kind"], "inherited_from": r["inherited_from"],
                                              "cites": r["cites"]})
        g["members"].append(o)
    out = []
    for g in groups.values():
        g["members"].sort(key=lambda o: (TAG_ORDER.index(o.tag), o.row != "none", o.row))
        g["rep"] = g["members"][0]
        out.append(g)
    out.sort(key=lambda g: (TAG_ORDER.index(g["rep"].tag), g["rep"].row))
    return out


def build_functions(outs: list[Output], ded: dict, texts: Texts, arch: str, family: str, log=print) -> dict:
    """The functions one family adds on one arch: an alias of each distinct changed output, its placebo
    twins (store shapes, new arms only) and, for mpa, the predicated copy of the relaxed repair."""
    groups = group_outputs(outs, ded, arch, family)
    fns, info = [], []
    for g in groups:
        o = g["rep"]
        src = input_ptx(o.stem, o.arch)
        fn_in, fn_out = texts.fn(src, o.entry), texts.fn(o.ptx, o.entry)
        start = texts.start(src, o.entry)
        pf = placement_fences(fn_in, fn_out, [l - 1 - start for l in o.kept_lines])
        alias = rename(fn_out, o.entry, o.alias_kernel)
        members = [f"{m.row}:{m.mode}.{m.op}" for m in g["members"]]
        f = Fn(arch, o.stem, family, o.alias_kernel, o.alias_row, o.row, alias, "fencecut",
               src_cubin=o.cubin, src_entry=o.entry,
               note={"kind": g["kind"], "inherited_from": g["inherited_from"], "cites": g["cites"],
                     "members": members, "placement": {k: len(v) for k, v in pf.items()},
                     "whole_added": o.whole_added, "removed": o.removed, "kept_harness": o.kept_other})
        fns.append(f)
        rec = {"name": f.name, "row": f.row, "kind": g["kind"], "members": members,
               "inherited_from": g["inherited_from"], "cites": g["cites"], "placement_fences": len(pf["all"]),
               "twins": []}
        head, tail = header_and_tail(texts.module(src)[0])
        if pf["all"]:
            pr = pair_fences(head, tail, fn_out, o.entry, family, o.mode, pf["all"])
            rec["pair"] = pr
            f.note["pair"] = {"fences": len(pr["pair"]), "open_all_acqrel": pr["open_all_acqrel"]}
        if pf["all"] and rec["pair"]["open_output"] != 0:
            raise RuntimeError(f"{f.name}: the checker finds the test pair open in fencecut's output: {rec['pair']}")
        if g["kind"] == "new" and family in STORE_SHAPES and pf["all"] and rec["pair"]["open_all_acqrel"] == 0:
            # the placement's fences are all off the test pair (e.g. an unqualified hand fence that optimize
            # kept whole closes it): a twin would not test the pair
            rec["twin_note"] = "no twin: the placement's fences are off the test pair"
        elif g["kind"] == "new" and family in STORE_SHAPES and pf["all"]:
            t_all = Fn(arch, o.stem, family, f.name + "__plc_all", f.row + "__plc_all", o.row,
                       rename(with_acqrel(alias, pf["all"]), f.name, f.name + "__plc_all"), "twin_all", parent=f.name, replaced=len(pf["all"]),
                       note={"replaced": len(pf["all"]), "of": len(pf["all"])})
            fns.append(t_all)
            rec["twins"].append(t_all.name)
            pair = rec["pair"]["pair"]
            if pair and set(pair) != set(pf["all"]):
                t_pair = Fn(arch, o.stem, family, f.name + "__plc_pair", f.row + "__plc_pair", o.row,
                            rename(with_acqrel(alias, pair), f.name, f.name + "__plc_pair"), "twin_pair", parent=f.name, replaced=len(pair),
                            note={"replaced": len(pair), "of": len(pf["all"])})
                fns.append(t_pair)
                rec["twins"].append(t_pair.name)
            elif not pair:
                rec["twin_pair_note"] = "no single placement fence closes the pair (redundant fences)"
        if family == "mpa" and o.tag == "rr" and o.row == "none":
            none_fn = texts.fn(src, o.entry)
            flow = delay_flow(none_fn)
            if not flow["ignores"]:
                raise RuntimeError(f"{o.entry} uses Params.delay ({flow}): the predicated pair needs a body that ignores it")
            if len(pf["added"]) != 1 or pf["kept"]:
                raise RuntimeError(f"{f.name}: the predicated copy expects one added fence, got {pf}")
            p = Fn(arch, o.stem, family, f.name + "__pred", f.row + "__pred", o.row,
                   rename(predicated(alias, pf["added"]), f.name, f.name + "__pred"), "pred", parent=f.name, replaced=1,
                   note={"predicate": "Params.delay != 0 (u64 at byte 48)", "none_delay_flow": flow,
                         "pred_delay_flow": delay_flow(alias)})
            fns.append(p)
            rec["pred"] = p.name
            rec["none_delay_flow"] = flow
        info.append(rec)
        log(f"  {arch} {family}: {f.name} [{g['kind']}] {', '.join(members)}; fences {len(pf['all'])}"
            + (f", pair {len(rec['pair']['pair'])}" if "pair" in rec else "") + (f"; twins {rec['twins']}" if rec["twins"] else "")
            + (f"; pred {rec['pred']}" if "pred" in rec else ""))
    return {"functions": fns, "groups": info}


# ---------------------------------------------------------------------------------- configs
# Template (config file under tma-litmus configs/, run index) per (arch, family, context).
TEMPLATES = {
    ("sm_90a", "corw", "C"): ("frozen/confirm_B2.json", 0),
    ("sm_90a", "war", "W"): ("frozen/confirm_B2.json", 2),
    ("sm_90a", "cowr", "C8J32"): ("frozen/confirm_A.json", 0),
    ("sm_90a", "mpa", "L"): ("frozen/e2_L.json", 0),
    ("sm_90a", "mpa", "S"): ("frozen/e2_S.json", 0),
    ("sm_90a", "mpa_relay", "L"): ("frozen/confirm_D.json", 1),
    ("sm_90a", "mpa_t", "L"): ("p7_mpa_t_probe2.json", 1),
    ("sm_90a", "mpa_t", "S"): ("p7_mpa_t_probe2.json", 2),
    ("sm_90a", "mpx", "L"): ("p4_mpx_cal_a.json", 0),      # arms; the L setting of p4_mpx_cal_b (below)
    ("sm_90a", "wga", "L"): ("p7_wga_probe2.json", 1),
    ("sm_90a", "wga", "S"): ("p7_wga_probe2.json", 2),
    ("sm_100a", "tca", "L"): ("p7_tca_probe2.json", 2),
    ("sm_100a", "tca", "S"): ("p7_tca_probe2.json", 3),
    ("sm_100a", "mpa", "L"): ("frozen/e2_L.json", 0),
    ("sm_100a", "mpa", "S"): ("frozen/e2_S.json", 0),
}
# mpx's stressed context L (results/2026-11-27-p4-mpx-probe.md: none 90421/114688 weak rows, pf_l 0), as a
# litmus entry: the tune setting of p4_mpx_cal_b.json index 4 with the observe keys of the mpa templates.
MPX_L = {"context": "L", "writer_warps": 3, "vecs": 256, "ctas_per_sm": 2, "stress_mode": 1, "stress_warps": 2,
         "stress_arg": 128, "src_stride": 128, "iters": 512, "jitter": 16, "iter_hist": True, "scan_ctas": 32,
         "latency_hist": [0, 32, 48, 64, 76, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 208, 220, 232, 244,
                          256, 268, 280, 292, 304, 316, 384, 512, 1024, 2048]}
# Launches per second measured in tma-litmus results/raw (launch records' utc over a whole entry, same
# template knobs and observe keys): H100 mpa L 181644_e5896c62 (6.28), S 181701_567c8da4 (6.15); mpa_relay L
# 181507_a9bc1357 (23.2); mpa_t L/S 211648_294c43de (3.59/3.54); wga L/S 212239_6fec5d80 (17.0/15.5);
# corw C and war W 181500_d1893b7c (194/34.6); cowr C8J32 181410_d4d300ab (66.3); mpx L from the tune job
# 1011d352 (152 launches in 26 s, 5.8; taken as 4). B200 mpa L/S 184924_b4486296 / 185026_5f1fb988 (10.1/9.95);
# tca L/S 214922_d61b0f8f (20.9/16.2). Planned with SAFETY x these rates.
RATES = {
    ("sm_90a", "corw", "C"): 190.0, ("sm_90a", "war", "W"): 34.0, ("sm_90a", "cowr", "C8J32"): 66.0,
    ("sm_90a", "mpa", "L"): 6.3, ("sm_90a", "mpa", "S"): 6.15, ("sm_90a", "mpa_relay", "L"): 23.0,
    ("sm_90a", "mpa_t", "L"): 3.6, ("sm_90a", "mpa_t", "S"): 3.5, ("sm_90a", "mpx", "L"): 4.0,
    ("sm_90a", "wga", "L"): 17.0, ("sm_90a", "wga", "S"): 15.5,
    ("sm_100a", "tca", "L"): 20.9, ("sm_100a", "tca", "S"): 16.2,
    ("sm_100a", "mpa", "L"): 10.1, ("sm_100a", "mpa", "S"): 9.95,
}
SAFETY = 0.75              # plan with 75 % of the measured rate
ENTRY_OVERHEAD_S = 4       # child start, cuInit, module load, parameter probe (measured 1-2 s)
RUNS = {
    "h100": [("corw", "C"), ("war", "W"), ("cowr", "C8J32"), ("mpa", "L"), ("mpa", "S"), ("mpa_relay", "L"),
             ("mpa_t", "L"), ("mpa_t", "S"), ("mpx", "L"), ("wga", "L"), ("wga", "S")],
    "b200": [("tca", "L"), ("tca", "S"), ("mpa", "L"), ("mpa", "S")],
}
JOB_BUDGET_S = {"h100": 430, "b200": 300}    # sum of planned run times (gate included), worst case
CLIENT_TIMEOUT_S = 480
SEEDS = {"h100": (710, 730), "b200": (750,)}  # per job: gate = seed, runs = seed + 1.. (calibration < 1000)
HAND_REF = {"corw": "pf_cta", "war": "pf_r", "cowr": "pf_cta", "mpa": "pf_i", "mpa_relay": "pf_l", "mpa_t": "pf_i",
            "mpx": "pf_l", "wga": "pf_i", "tca": "pf_i"}
PLACEBOS = {"corw": ["acqrel_cta"], "war": ["acqrel_r", "acqrel_p"], "cowr": ["acqrel_cta"], "mpa": ["acqrel_i", "acqrel_w"],
            "mpa_relay": ["acqrel_l"], "mpa_t": ["acqrel_i"], "mpx": ["acqrel_l"], "wga": ["acqrel_i"], "tca": ["acqrel_i"]}
SPIN = {"mpa": ("spin_i", (0, 4, 8)), "mpa_relay": ("spin_l", (0, 4, 8)), "mpa_t": ("spin_i", (0, 8, 16)),
        "mpx": ("spin_l", (0, 4, 8)), "wga": ("spin_i", (0, 12, 32)), "tca": ("spin_i", (0, 4, 16))}
W_NONE, W_NEW_STORE, W_NEW_LOAD, W_TWIN, W_PRED, W_INHERITED = 3, 4, 2, 3, 3, 1
TARGETS = (32, 28, 24, 20, 16)   # valid launches per new arm per job, tried in this order for slow runs
MAX_ANOMALY_RECORDS = 4
OBSERVE_KEEP = ("iter_hist", "latency_hist", "scan_ctas")
SETTING_KEYS_DROP = ("arms", "rows", "seed", "phase", "rounds", "time_budget_s", "max_anomaly_records", "per_cta",
                     "settings", "shuffle_settings")


def template(arch: str, family: str, context: str) -> tuple[dict, list[dict], str]:
    """(params without arms, the template's arms, where it came from)."""
    name, i = TEMPLATES[(arch, family, context)]
    run = json.loads((TL / "configs" / name).read_text())["runs"][i]
    params = {k: v for k, v in run["params"].items() if k not in SETTING_KEYS_DROP}
    if family == "mpx":
        params = {"family": "mpx", **MPX_L}
    params["family"] = family
    return params, run["params"].get("arms") or [], f"tma-litmus configs/{name} run {i}"


def control_rows(fam: dict, tmpl_arms: list[dict]) -> list[str]:
    """The template's control rows (row_class control), in template order."""
    by = {r["id"]: r for r in fam["rows"]}
    return [a["row"] for a in tmpl_arms if by.get(a["row"], {}).get("row_class") == "control"]


def plan_arms(arch: str, family: str, context: str, fam: dict, tmpl_arms: list[dict], built: dict) -> list[Arm]:
    arms = [Arm("none", "none", W_NONE, "none")]
    ref = HAND_REF[family]
    arms.append(Arm(ref, ref, 1, "hand", note="hand reference"))
    for p in PLACEBOS[family]:
        arms.append(Arm(p, p, 1, "placebo", note="existing placebo"))
    w_new = W_NEW_STORE if family in STORE_SHAPES else W_NEW_LOAD
    fns = {f.name: f for f in built["functions"]}
    for g in built["groups"]:
        f = fns[g["name"]]
        if g["kind"] == "inherited":
            arms.append(Arm(f.row, f.row, W_INHERITED, "inherited", note=f"= {', '.join(g['inherited_from'])}"))
        else:
            arms.append(Arm(f.row, f.row, w_new, "new", note=", ".join(g["members"])))
        for t in g["twins"]:
            tf = fns[t]
            arms.append(Arm(tf.row, tf.row, W_TWIN, tf.kind, note=f"{tf.replaced} of {tf.note['of']} fences", new_of=f.row))
        if "pred" in g:
            pf = fns[g["pred"]]
            arms.append(Arm(pf.row, "pT", W_PRED, "pT", {"delay": 1}, note="predicate true", new_of=f.row))
            arms.append(Arm(pf.row, "pF", W_PRED, "pF", {"delay": 0}, note="predicate false", new_of=f.row))
    if family in SPIN:
        row, ks = SPIN[family]
        for k in ks:
            arms.append(Arm(row, f"{row}@{k}", 1, "spin", {"delay": k}, note="delay reference"))
    for c in control_rows(fam, tmpl_arms):
        arms.append(Arm(c, c, 1, "control"))
    labels = [a.label for a in arms]
    assert len(labels) == len(set(labels)), labels
    return arms


@dataclasses.dataclass
class Run:
    gpu: str
    arch: str
    family: str
    context: str
    params: dict
    arms: list[Arm]
    source: str
    rate: float
    rounds: int = 0
    target: int = 0

    @property
    def weight(self) -> int:
        return sum(a.weight for a in self.arms)

    @property
    def round_s(self) -> float:
        return self.weight / (self.rate * SAFETY)

    @property
    def planned_s(self) -> float:
        return self.rounds * self.round_s

    def new_weight(self) -> int:
        return min((a.weight for a in self.arms if a.kind == "new"), default=0)


def size_runs(runs: list[Run], budget_s: float, gate_s: float, log=print) -> None:
    """Rounds per run: each run's new arms reach the highest target in TARGETS (valid launches per job, round
    0 excluded) that keeps the job within `budget_s`; fast runs (under 15 s) always get the first target. If the
    smallest targets still do not fit, inherited arms are dropped (slowest run first), then load-shape arms."""
    def need(r: Run, t: int) -> int:
        w = r.new_weight() or W_NEW_STORE
        return max(4, math.ceil(t / w)) + 1

    def total() -> float:
        return gate_s + sum(r.planned_s + r.round_s + ENTRY_OVERHEAD_S for r in runs)

    for r in runs:
        r.target, r.rounds = TARGETS[0], need(r, TARGETS[0])
        if family_fast(r):
            r.rounds = max(r.rounds, 31)       # cheap: give every arm >= 30 valid launches
    level = {id(r): 0 for r in runs}
    while total() > budget_s:
        slow = [r for r in runs if level[id(r)] < len(TARGETS) - 1 and not family_fast(r)]
        if not slow:
            break
        r = max(slow, key=lambda r: r.planned_s)
        level[id(r)] += 1
        r.target, r.rounds = TARGETS[level[id(r)]], need(r, TARGETS[level[id(r)]])
    for kind in ("inherited",):
        for r in sorted(runs, key=lambda r: -r.planned_s):
            if total() <= budget_s:
                break
            r.arms = [a for a in r.arms if a.kind != kind]
            log(f"  dropped {kind} arms of {r.family} {r.context}")
    if total() > budget_s:
        for r in [r for r in runs if r.family in LOAD_SHAPES]:
            r.arms = [a for a in r.arms if a.kind != "new"]
            log(f"  dropped the load-shape arms of {r.family} {r.context}")
            if total() <= budget_s:
                break
    if total() > budget_s:
        raise RuntimeError(f"the runs do not fit in {budget_s} s even at the floor: {total():.0f} s")


def family_fast(r: Run) -> bool:
    return 31 * r.round_s < 15


def expected_launches(r: Run, a: Arm) -> int:
    return (r.rounds - 1) * a.weight


def run_entry(r: Run, seed: int) -> dict:
    budget = math.ceil(r.planned_s) + 2
    params = dict(r.params)
    params.update({"phase": "calibration", "seed": seed, "rounds": r.rounds, "time_budget_s": budget,
                   "max_anomaly_records": MAX_ANOMALY_RECORDS, "per_cta": "none",
                   "arms": [a.spec() for a in r.arms]})
    return {"experiment": "litmus", "cubins": ["util", stem_of_family(r.family)],
            "timeout_s": math.ceil(budget + 2 * r.round_s + 20), "params": params}


def stem_of_family(family: str) -> str:
    return {"mpa_relay": "mpa"}.get(family, family)


def gate_entry(gpu: str, runs: list[Run], seed: int) -> dict:
    """A short mpa run: `none` (weight 3), every mpa function this bundle adds (weight 1, pT/pF included)
    and the wrong-stage control; 3 rounds (round 0 is warmup). p6a_job.py requires `none` weak in >= 4 of
    its 6 valid launches, no invalid launch and no error record."""
    r = next(r for r in runs if (r.family, r.context) == ("mpa", "L"))
    arms = [Arm("none", "none", 3, "none")] + [dataclasses.replace(a, weight=1) for a in r.arms
                                                 if a.kind in ("new", "inherited", "twin_all", "twin_pair", "pT", "pF")]
    arms.append(Arm("ctl_wrong_stage", "ctl_wrong_stage", 1, "control"))
    params = dict(r.params)
    w = sum(a.weight for a in arms)
    budget = math.ceil(3 * w / (r.rate * SAFETY)) + 2
    params.update({"phase": "calibration", "seed": seed, "rounds": 3, "time_budget_s": budget,
                   "max_anomaly_records": MAX_ANOMALY_RECORDS, "per_cta": "none", "arms": [a.spec() for a in arms],
                   "context": "L@gate"})
    return {"experiment": "litmus", "cubins": ["util", "mpa"], "timeout_s": budget + 40, "params": params}


GATE_RULE = {"family": "mpa", "row": "none", "min_weak": 4, "of_valid": 6, "bucket": 0, "classes": ["older"]}


# ---------------------------------------------------------------------------------- (b) merge and gate
BRANCH_OPS = ("BRA", "BSSY", "BREAK", "BSYNC", "CALL", "JMP", "JMX", "BRX", "RET", "WARPSYNC")
HEX_RE = re.compile(r"0x[0-9a-f]+")


def strip_fence_sass(insns: list, drop=("FENCE.VIEW.ASYNC.S", "NOP")) -> list[str]:
    """Instruction texts without the fence's own instructions, with branch targets masked: what must agree
    between an arm and its twin (fence.acq_rel.cta keeps the MEMBAR and adds a NOP drain)."""
    out = []
    for text, *_ in insns:
        toks = text.split()
        op = toks[1] if toks and toks[0].startswith("@") and len(toks) > 1 else (toks[0] if toks else "")
        if any(op.startswith(d) for d in drop):
            continue
        if op.startswith(BRANCH_OPS):
            text = HEX_RE.sub("0x?", text)
        out.append(text)
    return out


def count_op(insns: list, op: str) -> int:
    return sum(1 for i in insns if op in i[0])


def fence_context(insns: list, op: str = "FENCE.VIEW.ASYNC.S", before: int = 3, after: int = 1) -> list[list[str]]:
    """The SASS around each `op`: a few instructions before and after (for the report)."""
    out = []
    for k, i in enumerate(insns):
        if op in i[0]:
            out.append([x[0] for x in insns[max(0, k - before):k + after + 1]])
    return out


def merge_stem(arch: str, stem: str, fns: list[Fn], texts: Texts, sc: SassCache, scratch: pathlib.Path,
               log=print) -> dict:
    """The merged module of one (arch, stem), assembled with the producer's flags, and its gate."""
    src = input_ptx(stem, arch)
    module = texts.module(src)[0]
    merged = insert_functions(module, [f.text for f in fns])
    cf = next(c for c in toolchain.corpus_files(suites=["litmus"]) if (c.name, c.arch) == (stem, arch))
    argv = toolchain.ptxas_command(cf)
    odir = OUT / "merged" / arch
    odir.mkdir(parents=True, exist_ok=True)
    (odir / f"{stem}.ptx").write_text(merged)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        res = toolchain.assemble(merged, arch, pathlib.Path(tmp), argv=argv, cap="4G", name=stem)
        if not res.ok:
            raise RuntimeError(f"ptxas failed on the merged {stem}.{arch}: {res.stderr[-1500:]}")
        cubin = odir / f"{stem}.cubin"
        shutil.copyfile(res.cubin, cubin)
    problems, checks = [], []
    got = sc.sass(cubin)
    got_res = sc.res(cubin)
    inp_cubin = input_cubin(stem, arch, scratch)
    inp = sc.sass(inp_cubin)
    inp_res = sc.res(inp_cubin)
    # originals unchanged
    for name, insns in inp.items():
        if name not in got:
            problems.append(f"original {name} missing")
        elif norm_sass(got[name]) != norm_sass(insns):
            problems.append(f"original {name}: SASS differs from the input build")
        elif got_res.get(name) != inp_res.get(name):
            problems.append(f"original {name}: resources {got_res.get(name)} != {inp_res.get(name)}")
    # the originals must also equal the cubin tma-litmus measured them with (its build/<arch>/<stem>.cubin)
    tl_cubin = TL_BUILD / arch / f"{stem}.cubin"
    tl_same = None
    if tl_cubin.exists():
        tl, tl_res = sc.sass(tl_cubin), sc.res(tl_cubin)
        tl_same = all(n in got and norm_sass(got[n]) == norm_sass(tl[n]) and got_res.get(n) == tl_res.get(n) for n in tl)
        if not tl_same:
            problems.append(f"originals differ from tma-litmus build/{arch}/{stem}.cubin")
    for f in fns:
        if f.name not in got:
            problems.append(f"{f.name} missing from the merged cubin")
            continue
        c = {"name": f.name, "kind": f.kind, "regs": got_res[f.name].get("REG"), "shared": got_res[f.name].get("SHARED"),
             "fence_view": count_op(got[f.name], "FENCE.VIEW.ASYNC.S"), "membar": count_op(got[f.name], "MEMBAR.ALL.CTA")}
        if f.kind == "fencecut":
            src_cubin = output_cubin_path(f, scratch)
            ref = sc.sass(src_cubin)[f.src_entry]
            ref_res = sc.res(src_cubin)[f.src_entry]
            c["sass_equal_source"] = norm_sass(got[f.name], f.name) == norm_sass(ref, f.src_entry)
            c["res_equal_source"] = got_res[f.name] == ref_res
            if not c["sass_equal_source"]:
                problems.append(f"{f.name}: SASS differs from {f.src_entry} in {src_cubin.name}")
            if not c["res_equal_source"]:
                problems.append(f"{f.name}: resources {got_res[f.name]} != {ref_res}")
        else:
            parent = got[f.parent]
            c["parent"] = f.parent
            c["regs_parent"] = got_res[f.parent].get("REG")
            c["regs_equal_parent"] = got_res[f.name].get("REG") == got_res[f.parent].get("REG")
            c["shared_equal_parent"] = got_res[f.name].get("SHARED") == got_res[f.parent].get("SHARED")
            if f.kind in ("twin_all", "twin_pair"):
                g = twin_gate(parent, got[f.name], f.replaced)
                c["gate"] = g
                if not g["ok"]:
                    problems.append(f"{f.name}: twin gate failed against {f.parent}: {g}")
            else:   # pred
                g = pred_gate(parent, got[f.name])
                c["gate"] = g
                c["guard"] = guard_form(got[f.name])
                c["parent_guard"] = guard_form(parent)
                if not g["ok"]:
                    problems.append(f"{f.name}: memory/sync order differs from {f.parent}: {g}")
                if c["guard"]["form"] != "branch around" or c["parent_guard"]["guarded"]:
                    problems.append(f"{f.name}: guard {c['guard']['form']} (expected one branch-around pair)")
            if not (c["shared_equal_parent"]):
                problems.append(f"{f.name}: shared memory differs from {f.parent}")
        checks.append(c)
    data = cubin.read_bytes()
    out = {"arch": arch, "stem": stem, "cubin": rel(cubin), "sha256": sha256(data), "bytes": len(data),
           "ptx": rel(odir / f"{stem}.ptx"), "ptxas": argv, "ptxas_s": res.seconds, "functions_added": len(fns),
           "originals": len(inp), "originals_equal_tma_litmus_build": tl_same, "problems": problems, "checks": checks, "ok": not problems}
    log(f"  merged {stem}.{arch}: {len(fns)} added, {len(inp)} originals, "
        f"{'gate ok' if not problems else 'GATE FAIL: ' + '; '.join(problems[:5])}")
    return out


def guard_form(insns: list) -> dict:
    """How each MEMBAR + FENCE.VIEW pair is guarded in SASS. 'branch around': a conditional branch right
    before the MEMBAR jumps over the pair (ptxas's lowering of `@p fence.proxy.async`; sm_90a `@!P0 BRA`,
    sm_100a `BRA.U !UP0`, the form Triton's matmul_persistent_subtile gets); '@P': the pair itself is
    predicated; 'none': unguarded."""
    forms = []
    for k in range(1, len(insns)):
        if "FENCE.VIEW.ASYNC.S" not in insns[k][0] or not insns[k - 1][0].startswith("MEMBAR"):
            continue
        prev = insns[k - 2][0] if k >= 2 else ""
        toks = prev.split()
        if insns[k][0].startswith("@") or insns[k - 1][0].startswith("@"):
            form = "@P"
        elif toks and ((toks[0].startswith("@") and len(toks) > 1 and toks[1].startswith("BRA"))
                       or (toks[0].startswith("BRA") and "P" in prev.split(",")[0])):
            form = "branch around"
        else:
            form = "none"
        forms.append({"form": form, "sass": [x[0] for x in insns[max(0, k - 3):k + 2]]})
    guarded = [f for f in forms if f["form"] != "none"]
    return {"form": guarded[0]["form"] if len(guarded) == 1 else ("none" if not guarded else "several"),
            "guarded": guarded, "pairs": len(forms)}


def to_insns(rows: list) -> list:
    return [sasslib.make_insn(16 * k, t, 0) if False else
            sasslib.Insn(addr=16 * k, text=t, op=_op(t), ctrl=sasslib.Ctrl(st, wr, rd, wait))
            for k, (t, st, wr, rd, wait) in enumerate(rows)]


def _op(text: str) -> str:
    toks = text.split()
    return toks[1] if toks and toks[0].startswith("@") and len(toks) > 1 else (toks[0] if toks else "")


PLACEBO = "PLACEBO"     # fence.acq_rel.cta: MEMBAR.ALL.CTA + a NOP that waits on everything (DRAIN)


def fence_tokens(rows: list) -> list[str]:
    """memseq labels with MEMBAR+FENCE.VIEW collapsed to PAIR and MEMBAR+DRAIN to PLACEBO."""
    toks = sasspos.tokens(to_insns(rows))
    out, k = [], 0
    while k < len(toks):
        lab = toks[k][0]
        if lab == sasspos.MEMBAR and k + 1 < len(toks) and toks[k + 1][0] == sasslib.DRAIN:
            out.append(PLACEBO)
            k += 2
            continue
        out.append(lab)
        k += 1
    return out


def shape(labels: list[str], fence_like=(sasspos.PAIR, PLACEBO)) -> tuple:
    """(hard ops in order, with every fence-like token as 'F'; per gap between hard ops the soft-op
    multiset): what ptxas must keep when only the fence changes."""
    hard, soft = [], [[]]
    for lab in labels:
        if lab in fence_like:
            hard.append("F")
            soft.append([])
        elif sasspos.is_soft(lab):
            soft[-1].append(lab)
        else:
            hard.append(lab)
            soft.append([])
    return tuple(hard), tuple(tuple(sorted(x)) for x in soft)


def twin_gate(arm_rows: list, twin_rows: list, replaced: int) -> dict:
    """The acq_rel twin keeps the arm's memory/sync order (hard ops in order, soft ops per gap), and
    exactly `replaced` of the arm's MEMBAR+FENCE.VIEW pairs are MEMBAR+drain NOP in the twin; nothing
    else changes kind. Returns the positions (index among the arm's pairs) that were neutralized."""
    a, b = fence_tokens(arm_rows), fence_tokens(twin_rows)
    sa, sb = shape(a), shape(b)
    fa = [x for x in a if x in (sasspos.PAIR, PLACEBO)]
    fb = [x for x in b if x in (sasspos.PAIR, PLACEBO)]
    neutral = [k for k, (x, y) in enumerate(zip(fa, fb)) if x == sasspos.PAIR and y == PLACEBO]
    other = [k for k, (x, y) in enumerate(zip(fa, fb)) if x != y and k not in neutral]
    ok = sa == sb and len(fa) == len(fb) and len(neutral) == replaced and not other
    return {"ok": ok, "order_equal": sa[0] == sb[0], "soft_equal": sa[1] == sb[1], "arm_pairs": fa.count(sasspos.PAIR),
            "neutralized": neutral, "other_changes": other,
            "insns": [len(arm_rows), len(twin_rows)]}


def pred_gate(parent_rows: list, pred_rows: list) -> dict:
    """The predicated copy keeps the parent's memory/sync order with every pair in place."""
    a, b = fence_tokens(parent_rows), fence_tokens(pred_rows)
    sa, sb = shape(a, fence_like=()), shape(b, fence_like=())
    return {"ok": sa == sb, "order_equal": sa[0] == sb[0], "soft_equal": sa[1] == sb[1],
            "insns": [len(parent_rows), len(pred_rows)]}


def output_cubin_path(f: Fn, scratch: pathlib.Path) -> pathlib.Path:
    rel_ = f.src_cubin.relative_to(LR)
    return gunzip_to(f.src_cubin, scratch / rel_.with_suffix(""))


def rel(p: pathlib.Path) -> str:
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ---------------------------------------------------------------------------------- (c) registry
def aliased_registry(reg: dict, fns: list[Fn]) -> dict:
    out = json.loads(json.dumps(reg))
    fams = family_rows(out)
    for f in fns:
        fam = fams[f.family]
        srcrow = next(r for r in fam["rows"] if r["id"] == f.source_row)
        if any(r["id"] == f.row for r in fam["rows"]):
            raise RuntimeError(f"registry already has {f.family}/{f.row}")
        row = json.loads(json.dumps(srcrow))
        row.update({"id": f.row, "kernel": f.name,
                    "fencecut": {"kind": f.kind, "copied_from": f.source_row, "parent": f.parent,
                                 **{k: v for k, v in f.note.items() if k in ("kind", "members", "inherited_from",
                                                                              "replaced", "of", "predicate")}}})
        fam["rows"].append(row)
    return out


# ---------------------------------------------------------------------------------- (e) bundles
JOB_PY = r'''#!/usr/bin/env python3
"""P6a job wrapper (stdlib only; written by fencecut scripts/p6a_build.py). Run from the bundle root:

    python3 p6a_job.py --config configs/<main>.json --gate configs/<gate>.json --out out

1. Checks the sha256 of every bundle file against manifest.json; stops (exit 2) on a mismatch.
2. Runs the gate config (a short mpa run) with the tma-litmus runner into out/gate/. Stops (exit 3) unless
   `none` is weak (the layout's at-risk bucket and weak class) in >= MIN_WEAK of its first OF_VALID valid
   non-warmup launches, no launch is invalid and no error record was written.
3. Runs the main config into out/main/ and writes out/p6a_job.json (timings, exit codes, gate verdict).
"""
import argparse, gzip, hashlib, json, os, pathlib, signal, subprocess, sys, time

RULE = __RULE__


def records(path):
    if not path.exists():
        return []
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verify(root):
    man = json.loads((root / "manifest.json").read_text())
    bad = []
    for rel, digest in sorted(man["files"].items()):
        p = root / rel
        if not p.exists():
            bad.append("missing " + rel)
        elif hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append("sha256 " + rel)
    return bad, len(man["files"])


def gate_verdict(out):
    recs = records(out / "results.jsonl.gz")
    errors = [r for r in recs if r.get("kind") == "error"]
    launches = [r for r in recs if r.get("kind") == "launch" and not r.get("warmup")]
    invalid = [r for r in launches if not r.get("valid", True)]
    none = [r for r in launches if r["row"] == RULE["row"] and r.get("valid", True)][:RULE["of_valid"]]
    def weak(r):
        bucket = r.get("counts", {}).get(str(RULE["bucket"]), {})
        return sum(bucket.get(c, 0) for c in RULE["classes"]) > 0
    n_weak = sum(1 for r in none if weak(r))
    ok = not errors and not invalid and len(none) >= RULE["of_valid"] and n_weak >= RULE["min_weak"]
    return {"ok": ok, "errors": len(errors), "launches": len(launches), "invalid": len(invalid),
            "none_valid": len(none), "none_weak": n_weak, "rule": RULE}


def run(config, out, timeout):
    t0 = time.time()
    cmd = [sys.executable, "-m", "runner.run", "--config", config, "--out", str(out), "--build-root", "build"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        so, se = p.communicate(timeout=max(5, timeout))
        code = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)      # the runner and its per-entry child
        so, se = p.communicate()
        code = "timeout"
    return {"config": config, "exit": code, "seconds": round(time.time() - t0, 1), "stdout": so[-2000:],
            "stderr": se[-3000:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--deadline", type=float, default=470, help="seconds from start the whole job may take")
    args = ap.parse_args()
    t0 = time.time()
    root = pathlib.Path(".").resolve()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "config": args.config, "gate": args.gate}

    def finish(code):
        summary["seconds"] = round(time.time() - t0, 1)
        summary["exit"] = code
        (out / "p6a_job.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k not in ("gate_run", "main_run")}))
        return code

    bad, n = verify(root)
    summary["manifest"] = {"files": n, "problems": bad}
    if bad:
        return finish(2)
    summary["gate_run"] = run(args.gate, out / "gate", args.deadline - (time.time() - t0) - 5)
    summary["gate_verdict"] = gate_verdict(out / "gate")
    if not summary["gate_verdict"]["ok"]:
        return finish(3)
    summary["main_run"] = run(args.config, out / "main", args.deadline - (time.time() - t0) - 5)
    return finish(0 if summary["main_run"]["exit"] == 0 else 4)


if __name__ == "__main__":
    sys.exit(main())
'''

GPU_RATE_USD = {"h100": 0.0016361, "b200": 0.0033861}
COLD_START_S, IDLE_S = 60, 5            # as runpod/client.py worst_case_usd


def write_bundle(gpu: str, merged: list[dict], reg: dict, configs: dict[str, dict], log=print) -> dict:
    arch = GPU_ARCH[gpu]
    b = JOBS / f"p6a_{gpu}"
    if b.exists():
        shutil.rmtree(b)
    (b / "build" / arch).mkdir(parents=True)
    (b / "configs").mkdir()
    for p in sorted((TL / "runner").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        dst = b / "runner" / p.relative_to(TL / "runner")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    shutil.copyfile(TL_BUILD / arch / "util.cubin", b / "build" / arch / "util.cubin")
    for m in merged:
        shutil.copyfile(ROOT / m["cubin"], b / "build" / arch / f"{m['stem']}.cubin")
    (b / "build" / "registry.json").write_text(json.dumps(reg, indent=1) + "\n")
    (b / "build" / "manifest.json").write_text(json.dumps(
        {"p6a": True, "built_by": "fencecut scripts/p6a_build.py", "arch": arch,
         "cubins": {f"{m['stem']}.cubin": m["sha256"] for m in merged},
         "util.cubin": sha256((TL_BUILD / arch / "util.cubin").read_bytes())}, indent=1) + "\n")
    for name, cfg in configs.items():
        (b / "configs" / name).write_text(json.dumps(cfg, indent=1) + "\n")
    (b / "p6a_job.py").write_text(JOB_PY.replace("__RULE__", json.dumps(GATE_RULE)))
    files = {str(p.relative_to(b)): sha256(p.read_bytes()) for p in sorted(b.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts}
    (b / "manifest.json").write_text(json.dumps({"files": files}, indent=1) + "\n")
    sys.path.insert(0, str(ROOT / "runpod"))
    import client as rp_client    # noqa: E402 - the 578A client's packer, for the real bundle size
    size = len(rp_client.pack(b))
    log(f"  bundle {rel(b)}: {len(files) + 1} files, packed {size / 1e6:.2f} MB")
    return {"dir": rel(b), "files": len(files) + 1, "packed_bytes": size}


# ---------------------------------------------------------------------------------- local plumbing
PLUMB_PY = r'''
import json, sys, pathlib
sys.path.insert(0, ".")
from runner.experiments import litmus as L
from runner import layouts
reg = json.loads(pathlib.Path("build/registry.json").read_text())
fams = {f["name"]: f for f in reg["families"]}
out = []
for cfg in sys.argv[1:]:
    c = json.loads(pathlib.Path(cfg).read_text())
    for i, e in enumerate(c["runs"]):
        p = e["params"]
        fam = fams[p["family"]]
        arms = L.arms_from(p.get("arms"), [r["id"] for r in fam["rows"]])
        s = L.settings_from(p, L.arm_rows(arms))
        s.validate()
        lay = layouts.get(fam.get("layout") or L.DEFAULT_LAYOUT)
        lay.validate(s)
        for a in arms:
            lay.validate(a.apply(s))
        by = {r["id"]: r for r in fam["rows"]}
        missing = [a.row for a in arms if a.row not in by]
        kernels = sorted({by[a.row]["kernel"] for a in arms if a.row in by})
        obs = L.rowscan.Observe.from_params(p)
        out.append({"config": cfg, "entry": i, "family": p["family"], "arms": len(arms), "missing": missing,
                    "kernels": kernels, "stem": fam["source"].split("/")[-1].removesuffix(".cu"),
                    "block": lay.block(s), "dyn_smem": lay.dyn_smem(s), "observe": obs.active})
print(json.dumps(out))
'''


def plumbing(bundle: pathlib.Path, configs: list[str], kernels_in: dict[str, set[str]]) -> dict:
    """Config validation and registry lookup with the bundle's own runner (no CUDA): every arm's row exists,
    its kernel is in the bundle's cubin, the settings and every arm's knobs pass the layout's validate."""
    res = subprocess.run([sys.executable, "-I", "-B", "-c", PLUMB_PY, *configs], cwd=bundle, capture_output=True, text=True)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr[-2000:]}
    entries = json.loads(res.stdout)
    problems = []
    for e in entries:
        if e["missing"]:
            problems.append(f"{e['config']}#{e['entry']}: rows {e['missing']} not in the registry")
        absent = [k for k in e["kernels"] if k not in kernels_in.get(e["stem"], set())]
        if absent:
            problems.append(f"{e['config']}#{e['entry']}: kernels {absent} not in {e['stem']}.cubin")
    return {"ok": not problems, "entries": entries, "problems": problems}


def local_runner(bundle: pathlib.Path, config: str, scratch: pathlib.Path) -> dict:
    """B's runner on the local GPU (sm_89, no TMA): expected to stop at the arch lookup or module load."""
    out = scratch / f"local_{bundle.name}"
    if out.exists():
        shutil.rmtree(out)
    res = subprocess.run([str(CAPPED), "-m", "2G", sys.executable, "-B", "-m", "runner.run", "--config", config,
                          "--out", str(out), "--build-root", "build"], cwd=bundle, capture_output=True, text=True,
                         timeout=300)
    recs = []
    path = out / "results.jsonl.gz"
    if path.exists():
        with gzip.open(path, "rt") as fh:
            recs = [json.loads(l) for l in fh if l.strip()]
    errs = [r.get("error") for r in recs if r.get("kind") == "error"]
    entries = [r for r in recs if r.get("kind") == "entry"]
    return {"exit": res.returncode, "stdout": res.stdout[-600:], "stderr": res.stderr[-600:],
            "arch": entries[0].get("arch") if entries else None,
            "device": entries[0].get("device", {}).get("name") if entries else None,
            "errors": sorted({str(e)[:200] for e in errs})[:4], "records": len(recs)}


# ---------------------------------------------------------------------------------- main
def arm_table(runs: list[Run]) -> list[str]:
    L = ["| run | arm | kind | weight | expected valid launches / job | of | note |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        for a in r.arms:
            L.append(f"| {r.family} {r.context} | `{a.label}` | {a.kind} | {a.weight} | {expected_launches(r, a)} | "
                     f"{a.new_of or '—'} | {a.note} |")
    return L


def run_table(runs: list[Run]) -> list[str]:
    L = ["| run | template | rate (launches/s, measured) | weight / round | rounds | target / new arm | planned s |",
         "|---|---|---|---|---|---|---|"]
    for r in runs:
        L.append(f"| {r.family} {r.context} | {r.source} | {r.rate} | {r.weight} | {r.rounds} | {r.target} | "
                 f"{r.planned_s:.0f} |")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dedupe-only", action="store_true")
    ap.add_argument("--gpu", choices=list(GPU_ARCH), action="append", help="default: both")
    ap.add_argument("--no-local", action="store_true", help="skip running the tma-litmus runner on the local GPU")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    scratch = OUT / "scratch"
    scratch.mkdir(exist_ok=True)
    reg = registry()
    fams = family_rows(reg)
    outs = load_outputs()
    texts, sc = Texts(), SassCache(OUT / "cache")
    print(f"{len(outs)} output functions in {LR / 'manifest.json'}")
    ded = dedupe(outs, reg, texts, sc, scratch)
    (OUT / "dedupe.json").write_text(json.dumps(ded, indent=1) + "\n")
    (OUT / "dedupe.md").write_text("\n".join(dedupe_md(ded)))
    for s in ded["summary"]:
        print(f"  {s['arch']} {s['operation']:8s} {s['mode']:17s} changed {s['changed']:2d}: = hand by PTX "
              f"{s['ptx_equal_hand']:2d}, by SASS {s['sass_equal_hand']:2d}, new {s['new']}")
    if args.dedupe_only:
        return 0
    plan = {"generated": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "gpus": {}}
    md = ["# P6a bundles (generated by scripts/p6a_build.py)", ""]
    ok = True
    for gpu in args.gpu or list(GPU_ARCH):
        arch = GPU_ARCH[gpu]
        print(f"== {gpu} ({arch})")
        built = {fam: build_functions(outs, ded, texts, arch, fam) for fam in RUN_FAMILIES[arch]}
        runs = []
        for fam, ctx in RUNS[gpu]:
            params, tarms, source = template(arch, fam, ctx)
            runs.append(Run(gpu, arch, fam, ctx, params, plan_arms(arch, fam, ctx, fams[fam], tarms, built[fam]),
                            source, RATES[(arch, fam, ctx)]))
        gate_s = 3 * (3 + sum(1 for a in next(r for r in runs if (r.family, r.context) == ("mpa", "L")).arms
                              if a.kind in ("new", "inherited", "twin_all", "twin_pair", "pT", "pF")) + 1) \
            / (RATES[(arch, "mpa", "L")] * SAFETY) + ENTRY_OVERHEAD_S + 2
        size_runs(runs, JOB_BUDGET_S[gpu] - gate_s, 0)
        order = {"h100": ["mpa L", "mpa S", "mpa_relay L", "cowr C8J32", "wga L", "wga S", "mpa_t L", "mpa_t S",
                          "mpx L", "corw C", "war W"],
                 "b200": ["mpa L", "tca L", "tca S", "mpa S"]}[gpu]
        runs.sort(key=lambda r: order.index(f"{r.family} {r.context}"))
        # merge per stem
        fns = [f for fam in RUN_FAMILIES[arch] for f in built[fam]["functions"]]
        stems = sorted({f.stem for f in fns})
        merged = [merge_stem(arch, st, [f for f in fns if f.stem == st], texts, sc, scratch) for st in stems]
        if not all(m["ok"] for m in merged):
            ok = False
            print(f"MERGE GATE FAILED for {gpu}: refusing to bundle")
            plan["gpus"][gpu] = {"merge": merged, "refused": True}
            continue
        reg_b = aliased_registry(reg, fns)
        configs, jobs = {}, []
        for seed in SEEDS[gpu]:
            main_name, gate_name = f"p6a_{gpu}_s{seed}.json", f"p6a_{gpu}_gate_s{seed}.json"
            configs[gate_name] = {"_note": f"P6a gate ({gpu}, fencecut scripts/p6a_build.py): short mpa L run; "
                                           f"p6a_job.py stops unless none is weak", "runs": [gate_entry(gpu, runs, seed)]}
            configs[main_name] = {"_note": f"P6a main ({gpu}, fencecut scripts/p6a_build.py), seeds {seed + 1}..",
                                  "runs": [run_entry(r, seed + 1 + i) for i, r in enumerate(runs)]}
            jobs.append((main_name, gate_name, seed))
        bundle = write_bundle(gpu, merged, reg_b, configs)
        bdir = ROOT / bundle["dir"]
        kernels_in = {m["stem"]: set(sc.sass(ROOT / m["cubin"])) for m in merged}
        kernels_in["util"] = set(sc.sass(bdir / "build" / arch / "util.cubin"))
        pl = plumbing(bdir, [f"configs/{n}" for n in configs], kernels_in)
        print(f"  plumbing (config validation, registry lookup, kernels present): "
              f"{'ok' if pl['ok'] else 'FAIL ' + str(pl.get('problems') or pl.get('error'))}")
        ok &= pl["ok"]
        local = None if args.no_local else local_runner(bdir, f"configs/{jobs[0][1]}", scratch)
        if local:
            print(f"  local runner on {local['device']} (arch {local['arch']}): exit {local['exit']}, errors {local['errors']}")
        timeout = CLIENT_TIMEOUT_S if gpu == "h100" else JOB_BUDGET_S[gpu] + 60
        total_s = sum(e["timeout_s"] for e in configs[jobs[0][0]]["runs"]) + configs[jobs[0][1]]["runs"][0]["timeout_s"]
        planned = gate_s + sum(r.planned_s + r.round_s + ENTRY_OVERHEAD_S for r in runs)
        worst = (timeout + COLD_START_S + IDLE_S) * GPU_RATE_USD[gpu]
        cmds = [f"python3 runpod/client.py run --gpu {gpu} --bundle {bundle['dir']} --timeout {timeout} "
                f"--note \"P6a {gpu} seed {seed}\" -- python3 p6a_job.py --config configs/{m} --gate configs/{g} "
                f"--out out --deadline {timeout - 10}" for m, g, seed in jobs]
        launches = sum((r.rounds) * r.weight for r in runs)
        print(f"  runs: planned {planned:.0f} s (worst case of entry timeouts {total_s} s), {launches} launches; "
              f"client timeout {timeout} s, worst case ${worst:.2f} per job")
        print("\n".join(run_table(runs)))
        print("\n".join(arm_table(runs)))
        for c in cmds:
            print("  " + c)
        plan["gpus"][gpu] = {
            "arch": arch, "bundle": bundle, "merge": merged, "plumbing": pl, "local_runner": local,
            "groups": {fam: built[fam]["groups"] for fam in built},
            "runs": [{"family": r.family, "context": r.context, "template": r.source, "rate": r.rate,
                      "rounds": r.rounds, "target": r.target, "weight": r.weight, "planned_s": round(r.planned_s, 1),
                      "arms": [{**dataclasses.asdict(a), "expected": expected_launches(r, a)} for a in r.arms]}
                     for r in runs],
            "jobs": [{"config": m, "gate": g, "seed": s, "command": c} for (m, g, s), c in zip(jobs, cmds)],
            "planned_s": round(planned, 1), "entry_timeouts_s": total_s, "client_timeout_s": timeout,
            "worst_case_usd": round(worst, 3), "launches": launches,
        }
        md += [f"## {gpu} ({arch})", "", f"Bundle `{bundle['dir']}` ({bundle['packed_bytes'] / 1e6:.2f} MB packed). "
               f"Planned {planned:.0f} s; client timeout {timeout} s; worst case ${worst:.2f} per job.", ""]
        md += ["Commands:", ""] + [f"    {c}" for c in cmds] + [""]
        md += ["Merge gate:", "", "| stem | functions added | originals | gate |", "|---|---|---|---|"]
        md += [f"| {m['stem']} | {m['functions_added']} | {m['originals']} | {'ok' if m['ok'] else 'FAIL'} |" for m in merged]
        md += [""] + run_table(runs) + [""] + arm_table(runs) + [""]
    (OUT / "plan.json").write_text(json.dumps(plan, indent=1, default=str) + "\n")
    (OUT / "plan.md").write_text("\n".join(md + dedupe_md(ded)) + "\n")
    print(f"wrote {rel(OUT / 'plan.json')}, {rel(OUT / 'plan.md')}, {rel(OUT / 'dedupe.json')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
