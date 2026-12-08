#!/usr/bin/env python3
"""Build TileLang #3529's kernel (none / fenced / precise) for sm_90a with the local CUDA 13.5 toolkit.

    free -m      # available >= 8000 MB
    python3 stress/p11/hopper_war/build3529.py      # each nvcc call goes through heavy.sh + capped.sh -m 6G

Input: build/stress/p11/hopper_war/i3529/src/{fast.cu,gen.json} from gen3529.py.
  1. ptx/fast.none.ptx: nvcc -ptx with TileLang 0.1.15's own flags (gen.json; libgen.py with --shared
     replaced by -ptx), --use_fast_math included (the issue's failing mode).
  2. ptx/fast.fenced.ptx: the same PTX with `fence.proxy.async.shared::cta;` inserted right before the
     consumer's only plain `mbarrier.arrive.shared::cta.b64` (mbarrier[(kk_1 % 3) + 3].arrive(), .cu line
     75). Every consumer thread executes it (the arrive is unconditional, count 128). The two PTX files
     differ by that one line, so the cubins differ only by ptxas's treatment of the fence.
  3. cubin/<arm>.cubin = ptxas (nvcc -cubin) of each PTX; also cubin/direct.fast.cubin (nvcc -cubin
     straight from the .cu, TileLang's one-step command) to show it equals the two-step none build;
     and cubin/precise.cubin (no --use_fast_math: the issue's clean mode, a negative check of the gate).
  4. sass/<arm>.sass (cuobjdump -sass) and sass/<arm>.nvdisasm (nvdisasm -c -gi -hex).
Writes i3529/manifest.json (commands, sha256).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from fencecut import ptx as ptxparse  # noqa: E402
from fencecut.edit import Editor  # noqa: E402

B = ROOT / "build" / "stress" / "p11" / "hopper_war" / "i3529"
HEAVY = [str(ROOT / "scripts" / "heavy.sh"), str(ROOT / "scripts" / "capped.sh"), "-m", "6G"]
FENCE = "fence.proxy.async.shared::cta;"
ARRIVE = "mbarrier.arrive.shared::cta.b64"
ARRIVE_CU_LINE = 75


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd: list[str], heavy: bool = True, out: pathlib.Path | None = None) -> str:
    res = subprocess.run((HEAVY if heavy else []) + cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{res.stderr[-3000:]}")
    if out is not None:
        out.write_text(res.stdout)
    return res.stdout + res.stderr


def fence_ptx(src: pathlib.Path, dst: pathlib.Path) -> int:
    text = src.read_text()
    module = ptxparse.parse(text)
    (func,) = module.entries()
    arrives = [s for s in func.instrs() if s.op == ARRIVE]
    assert len(arrives) == 1, arrives
    lines = text.splitlines()
    locs = [l for l in reversed(lines[:arrives[0].line - 1]) if "inlined_at 1 " in l or l.strip().startswith(".loc\t1 ")]
    assert locs and f"inlined_at 1 {ARRIVE_CU_LINE} " in locs[0], locs[:1]
    ed = Editor(module)
    ed.insert_before(arrives[0], FENCE)
    out = ed.text()
    dst.write_text(out)
    diff = [l for l in difflib.unified_diff(text.splitlines(), out.splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    assert len(diff) == 1 and diff[0][1:].strip() == FENCE, diff
    return arrives[0].line


def main() -> int:
    gen = json.loads((B / "src" / "gen.json").read_text())
    for d in ("ptx", "cubin", "sass"):
        (B / d).mkdir(parents=True, exist_ok=True)
    fast_flags = gen["modes"]["fast"]["nvcc_flags"]
    precise_flags = gen["modes"]["precise"]["nvcc_flags"]
    cu = B / "src" / "fast.cu"
    assert cu.read_text() == (B / "src" / "precise.cu").read_text(), "fast/precise kernel sources differ"
    cmds: dict[str, list[str]] = {}
    log: list[str] = []

    cmds["ptx/fast.none.ptx"] = ["nvcc", "-ptx", *fast_flags, "-o", str(B / "ptx" / "fast.none.ptx"), str(cu)]
    log.append(run(cmds["ptx/fast.none.ptx"]))
    line = fence_ptx(B / "ptx" / "fast.none.ptx", B / "ptx" / "fast.fenced.ptx")
    print(f"fenced PTX: fence inserted before the consumer arrive at PTX line {line} (.cu line {ARRIVE_CU_LINE})")

    jobs = {"none": B / "ptx" / "fast.none.ptx", "fenced": B / "ptx" / "fast.fenced.ptx"}
    for arm, src in jobs.items():
        cmds[f"cubin/{arm}.cubin"] = ["nvcc", "-cubin", "-lineinfo", "-gencode", "arch=compute_90a,code=sm_90a",
                                      "-Xptxas", "-v", "-o", str(B / "cubin" / f"{arm}.cubin"), str(src)]
    cmds["cubin/direct.fast.cubin"] = ["nvcc", "-cubin", *fast_flags, "-Xptxas", "-v", "-o",
                                       str(B / "cubin" / "direct.fast.cubin"), str(cu)]
    cmds["cubin/precise.cubin"] = ["nvcc", "-cubin", *precise_flags, "-Xptxas", "-v", "-o",
                                   str(B / "cubin" / "precise.cubin"), str(cu)]
    for name, cmd in cmds.items():
        if name.startswith("cubin/"):
            log.append(run(cmd))
    for arm in ("none", "fenced", "direct.fast", "precise"):
        cubin = B / "cubin" / f"{arm}.cubin"
        run(["cuobjdump", "-sass", str(cubin)], heavy=False, out=B / "sass" / f"{arm}.sass")
        run(["nvdisasm", "-c", "-gi", "-hex", str(cubin)], heavy=False, out=B / "sass" / f"{arm}.nvdisasm")
    log.append(run(["nvcc", "--version"], heavy=False))
    (B / "build.log").write_text("\n".join(log))
    manifest = {"tilelang": gen["tilelang"], "commands": cmds, "fence_ptx_line": line, "files": {}}
    for p in sorted([cu, *(B / "ptx").glob("*.ptx"), *(B / "cubin").glob("*.cubin")]):
        manifest["files"][str(p.relative_to(ROOT))] = sha(p)
    (B / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("\n".join(l for l in "\n".join(log).splitlines() if "registers" in l or "release" in l))
    return 0


if __name__ == "__main__":
    sys.exit(main())
