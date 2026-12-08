#!/usr/bin/env python3
"""Build the four arms of the torchao #4278 GPU test (prereg Part 7) from our sm_90a before PTX.

    free -m   # check before a heavy job
    python3 stress/torchao_rearrange/build.py        # runs ptxas/nvdisasm through heavy.sh + capped.sh

Input: corpus/out/bugs/h1_torchao_4278/before.sm_90a.ptx (nvcc 13.5 -ptx of torchao 00ef369, the
corpus build) and after.sm_90a.ptx (de873d1), only read.

1. slim: the before module cut down to the two kernels under test (the other 18 entries removed;
   every entry is self-contained: its static __shared__ arrays are declared inside it); the two
   entries are byte-identical to the corpus PTX:
     pipelined  mx_blocked_layout_2d_M_groups_kernel<64, 4>  (cols = 128 -> CW 64, chunks_per_tb 4)
     simple     mx_blocked_layout_2d_simple_kernel<32>       (cols = 44 -> CW 32)
2. arms, by fencecut.edit.Editor on the slim PTX (only the two entries change):
     stripped  the site fence(s) commented out: pipelined both inlined copies of :322, simple :789.
               The :291 fence and the mbarrier-init fence (ptx.cuh:189 via :232) stay.
     before    unchanged.
     after     the site fence moved to just before the site barrier (bar.sync of :319 / :788),
               i.e. the merged fix's order (fence, then __syncthreads()).
     control   the after arm plus the injected-stale edit: the scatter store of SF tile 0 of each
               chunk is skipped. That store is the i = 0 store of the threads with col_idx == 0
               (tid % THREADS_PER_ROW == 0: 4 in the pipelined kernel, 2 in the simple one); it is
               replaced by the same store guarded by `tid % THREADS_PER_ROW != 0`. In the pipelined
               kernel tile 0's 512 buffer bytes then keep the chunk's raw TMA-loaded rows 0-7 and
               the TMA store sends them (signature (i), deterministic); in the simple kernel they
               keep what an earlier CTA left in that buffer.
3. ptxas -arch=sm_90a -O3 -lineinfo each arm -> cubin; cuobjdump -sass and nvdisasm -c -gi -hex.
4. after-vs-real-after: per kernel, the instruction streams (opcodes, without fences and bra) of our
   after arm and of the real after build (after.sm_90a.ptx) are compared, then the fence ordinals.
Outputs under build/stress/torchao_rearrange/: ptx/, cubin/, sass/, build.log, manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fencecut import ptx as ptxparse  # noqa: E402
from fencecut.edit import Editor  # noqa: E402

BUILD = ROOT / "build" / "stress" / "torchao_rearrange"
CORPUS = ROOT / "corpus" / "out" / "bugs" / "h1_torchao_4278"
BEFORE = CORPUS / "before.sm_90a.ptx"
AFTER = CORPUS / "after.sm_90a.ptx"
ARMS = ("stripped", "before", "after", "control")
FENCE = "fence.proxy.async.shared::cta"
KERNELS = {
    "pipelined": {"name": "_Z36mx_blocked_layout_2d_M_groups_kernelILi64ELi4EEvPKhiiiiPKiPhii14CUtensorMap_st",
                  "fence_line": 322, "bar_line": 319, "copies": 2, "scatter_line": 315, "threads_per_row": 4,
                  "after_fence_line": 320, "after_bar_line": 321},
    "simple": {"name": "_ZN5mxfp834mx_blocked_layout_2d_simple_kernelILi32EEEvPKhiiPKiPhii",
               "fence_line": 789, "bar_line": 788, "copies": 1, "scatter_line": 783, "threads_per_row": 2,
               "after_fence_line": 787, "after_bar_line": 788},
}
LOC1_RE = re.compile(r"^\.loc\s+1\s+(\d+)\s")
HEAVY = [str(ROOT / "scripts" / "heavy.sh"), str(ROOT / "scripts" / "capped.sh"), "-m", "6G"]


def rel(p: pathlib.Path) -> str:
    return str(p.relative_to(ROOT))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cu_line(func: ptxparse.Function, stmt: ptxparse.Stmt) -> int:
    """Line of the nearest preceding `.loc 1 N` (file 1 = the .cu) in the function."""
    for s in reversed(func.stmts[:stmt.idx]):
        if s.kind == "directive":
            m = LOC1_RE.match(s.text.strip())
            if m:
                return int(m.group(1))
    return -1


def slim(text: str) -> str:
    """Drop every entry except the two kernels under test."""
    module = ptxparse.parse(text)
    keep = {k["name"] for k in KERNELS.values()}
    assert keep <= {f.name for f in module.entries()}, "kernel missing from the PTX"
    cuts = []
    for f in module.functions:
        if f.name in keep:
            continue
        head = text.rfind(".visible .entry " + f.name, 0, f.body_start)
        assert head >= 0 and f.kind == "entry", f.name
        cuts.append((head, f.body_end))
    out, pos = [], 0
    for a, b in sorted(cuts):
        out += [text[pos:a]]
        pos = b
    out.append(text[pos:])
    new = "".join(out)
    m2 = ptxparse.parse(new)
    for name in keep:   # the kept entries are byte-identical
        f_old, f_new = module.function(name), m2.function(name)
        assert text[f_old.body_start:f_old.body_end] == new[f_new.body_start:f_new.body_end], name
    return new


def site(func: ptxparse.Function, k: dict) -> list[dict]:
    """Per inlined copy: the site fence, the site barrier before it and the i = 0 scatter store."""
    instrs = func.instrs()
    fences = [s for s in instrs if s.op == FENCE and cu_line(func, s) == k["fence_line"]]
    assert len(fences) == k["copies"], (k["name"], fences)
    copies = []
    for fence in fences:
        j = instrs.index(fence)
        bar = instrs[j - 1]
        assert bar.op == "bar.sync" and cu_line(func, bar) == k["bar_line"], (bar, cu_line(func, bar))
        # the scatter stores of this copy: the last `copies`-local run of st.shared.u32 at the scatter line
        stores = [s for s in instrs[:j] if s.op == "st.shared.u32" and cu_line(func, s) == k["scatter_line"]]
        stores = stores[-4:]
        assert len(stores) == 4 and all(s.pred is None for s in stores), stores
        if k["copies"] == 2:   # pipelined: i = 0 stores row_data.x = the first register of the ld.shared.v4
            ld = [s for s in instrs[:j] if s.op == "ld.shared.v4.u32"][-1]
            first = ld.operands[0].strip("{} ").split(",")[0].strip()
            store0 = [s for s in stores if s.operands[1] == first]
        else:                  # simple: i = 0 is the store at the base address (no +512 * i offset)
            store0 = [s for s in stores if "+" not in s.operands[0]]
        assert len(store0) == 1, (stores, store0)
        copies.append({"fence": fence, "bar": bar, "store0": store0[0], "stores": stores})
    return copies


def guarded_store(store: ptxparse.Stmt, threads_per_row: int) -> list[str]:
    body = store.text.strip()
    return ["{",
            ".reg .pred %p_ctl;",
            ".reg .b32 %r_ctl;",
            "mov.u32 %r_ctl, %tid.x;",
            f"and.b32 %r_ctl, %r_ctl, {threads_per_row - 1};",
            "setp.ne.u32 %p_ctl, %r_ctl, 0;",
            f"@%p_ctl {body};",
            "}"]


def make_arms(base: str) -> tuple[dict[str, str], dict]:
    module = ptxparse.parse(base)
    sites = {kn: site(module.function(k["name"]), k) for kn, k in KERNELS.items()}
    arms = {"before": base}
    ed = Editor(module)
    for c in (c for cs in sites.values() for c in cs):
        ed.comment_out(c["fence"], "stripped site fence")
    arms["stripped"] = ed.text()
    ed = Editor(module)
    for c in (c for cs in sites.values() for c in cs):
        ed.comment_out(c["fence"], "site fence moved before the barrier")
        ed.insert_before(c["bar"], FENCE + ";")
    arms["after"] = ed.text()
    ed = Editor(module)
    for kn, cs in sites.items():
        for c in cs:
            ed.comment_out(c["fence"], "site fence moved before the barrier")
            ed.insert_before(c["bar"], FENCE + ";")
            ed.replace(c["store0"], guarded_store(c["store0"], KERNELS[kn]["threads_per_row"]))
    arms["control"] = ed.text()
    info = {kn: [{"fence_ptx_line": c["fence"].line, "bar_ptx_line": c["bar"].line,
                  "store0_ptx_line": c["store0"].line, "store0": c["store0"].text.strip()} for c in cs]
            for kn, cs in sites.items()}
    return arms, info


def stream(func: ptxparse.Function) -> tuple[list[str], list[int]]:
    """Opcodes without fences and branches, and each fence's ordinal in that stream."""
    ops, ordinals = [], []
    for s in func.instrs():
        if s.op == FENCE:
            ordinals.append(len(ops))
        elif s.op.split(".")[0] != "bra":
            ops.append(s.op)
    return ops, ordinals


def ordinal_check(ours: str, real: str) -> dict:
    m1, m2 = ptxparse.parse(ours), ptxparse.parse(real)
    out = {}
    for kn, k in KERNELS.items():
        a_ops, a_ord = stream(m1.function(k["name"]))
        b_ops, b_ord = stream(m2.function(k["name"]))
        same = a_ops == b_ops
        first_diff = None
        if not same:
            first_diff = next((i for i, (x, y) in enumerate(zip(a_ops, b_ops)) if x != y), min(len(a_ops), len(b_ops)))
        out[kn] = {"streams_equal": same, "n_ops": [len(a_ops), len(b_ops)], "first_diff": first_diff,
                   "fence_ordinals_ours": a_ord, "fence_ordinals_real_after": b_ord,
                   "fence_ordinals_equal": same and a_ord == b_ord,
                   "ops_around_fences_ours": [a_ops[max(0, o - 2):o + 2] for o in a_ord],
                   "ops_around_fences_real": [b_ops[max(0, o - 2):o + 2] for o in b_ord]}
    return out


def run(cmd: list[str], log: list[str], stdout=None) -> None:
    res = subprocess.run(cmd, text=True, stdout=stdout or subprocess.PIPE, stderr=subprocess.PIPE)
    log.append(f"$ {shlex.join(cmd)}\n{(res.stdout or '') if stdout is None else ''}{res.stderr}")
    if res.returncode != 0:
        print(log[-1][-4000:])
        raise SystemExit(f"failed ({res.returncode}): {shlex.join(cmd)}")


def main() -> int:
    for d in ("ptx", "cubin", "sass"):
        (BUILD / d).mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    base = slim(BEFORE.read_text())
    arms, info = make_arms(base)
    for arm, text in arms.items():
        (BUILD / "ptx" / f"{arm}.ptx").write_text(text)
    ordinals = ordinal_check(arms["after"], AFTER.read_text())
    for kn, o in ordinals.items():
        print(f"after vs real after, {kn}: streams equal {o['streams_equal']} {o['n_ops']}, fence ordinals "
              f"ours {o['fence_ordinals_ours']} real {o['fence_ordinals_real_after']} -> equal {o['fence_ordinals_equal']}")
    commands = {}
    for arm in ARMS:
        ptx, cubin = BUILD / "ptx" / f"{arm}.ptx", BUILD / "cubin" / f"{arm}.cubin"
        cmd = ["ptxas", "-arch=sm_90a", "-O3", "-lineinfo", "-v", "-o", rel(cubin), rel(ptx)]
        commands[f"{arm}.cubin"] = cmd
        run([*HEAVY, *cmd], log)
        with (BUILD / "sass" / f"{arm}.sass").open("w") as fh:
            run(["cuobjdump", "-sass", rel(cubin)], log, stdout=fh)
        with (BUILD / "sass" / f"{arm}.nvdisasm").open("w") as fh:
            run(["nvdisasm", "-c", "-gi", "-hex", rel(cubin)], log, stdout=fh)
    ver = subprocess.run(["ptxas", "--version"], text=True, capture_output=True).stdout.strip().splitlines()[-1]
    (BUILD / "build.log").write_text("\n".join(log))
    manifest = {"ptxas": ver, "commands": commands, "kernels": {kn: k["name"] for kn, k in KERNELS.items()},
                "sites": info, "after_vs_real_after": ordinals,
                "inputs": {rel(BEFORE): sha(BEFORE), rel(AFTER): sha(AFTER)}, "files": {}}
    for p in sorted([*(BUILD / "ptx").glob("*.ptx"), *(BUILD / "cubin").glob("*.cubin")]):
        manifest["files"][rel(p)] = sha(p)
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", rel(BUILD / "manifest.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
