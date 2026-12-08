#!/usr/bin/env python3
"""Build the stress-test cubins in the pinned CUDA 13.5 container, then dump their SASS.

    free -m   # "available" must be >= 8000 MB
    scripts/heavy.sh python3 stress/tilelang_fa/build.py

Three stages; each container stage is one `docker run --memory=6g --memory-swap=6g`, sequential
(-j1):
  1. container: <shape>.none.cu -> ptx/<shape>.none.ptx with the corpus PTX command
     (corpus/out/tilelang/meta.json: TileLang 0.1.16's JIT flags, -std=c++20 -w -Xcudafe
     --diag_suppress=177 -lineinfo -arch=sm_100a --use_fast_math -I cutlass -I tilelang/src).
  2. host: ptx/<shape>.fenced.ptx = the same PTX with `fence.proxy.async.shared::cta;` inserted
     (fencecut.edit.Editor) right before each of the consumer's two plain
     `mbarrier.arrive.shared::cta.b64` (the K arrive, source line 111, and the V arrive, 206).
     The two PTX files differ only by those two lines, so the cubins differ only by ptxas's
     treatment of the fence (no separate front-end build that could contract FMAs differently).
  3. container: ptxas (via nvcc -cubin, -gencode arch=compute_100a,code=sm_100a, -lineinfo) of
     every PTX, helpers.cu, cuobjdump -sass and nvdisasm -c -gi -hex of every cubin.
Outputs under build/stress/tilelang_fa/: ptx/, cubin/, sass/, build.log, manifest.json (sha256 of
each source, PTX and cubin, and the commands).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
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

BUILD = ROOT / "build" / "stress" / "tilelang_fa"
SRC = BUILD / "src"
IMAGE = "nvidia/cuda:13.5.0-devel-ubuntu24.04"
TL = "third_party/venvs/tilelang-0.1.16/lib/python3.12/site-packages/tilelang"
SHAPES = ("s", "l")
PTX_FLAGS = ["-ptx", "-std=c++20", "-w", "-Xcudafe", "--diag_suppress=177", "-lineinfo", "-arch=sm_100a",
             "--use_fast_math", f"-I{TL}/3rdparty/cutlass/include", f"-I{TL}/src"]
ARCH = ["-gencode", "arch=compute_100a,code=sm_100a"]
CUBIN_FLAGS = ["-cubin", "-lineinfo", *ARCH, "-Xptxas", "-v"]
HELPER_FLAGS = ["-cubin", "-O3", "-std=c++17", "-lineinfo", *ARCH, "-Xptxas", "-v"]
FENCE = "fence.proxy.async.shared::cta;"
CONSUMER_ARRIVE = "mbarrier.arrive.shared::cta.b64"
ARRIVE_LINES = (111, 206)   # mbarrier[2].arrive() (K) and mbarrier[3].arrive() (V) in <shape>.none.cu


def rel(p: pathlib.Path) -> str:
    return str(p.relative_to(ROOT))


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def container(script: list[str], log: list[str]) -> None:
    cmd = ["docker", "run", "--rm", "--memory=6g", "--memory-swap=6g", "--userns=host", "--entrypoint=",
           "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{ROOT}:/w", "-w", "/w", IMAGE, "bash", "-c",
           "\n".join(["set -e", *script])]
    res = subprocess.run(cmd, text=True, capture_output=True)
    log.append(res.stdout + res.stderr)
    if res.returncode != 0:
        print(res.stdout[-4000:], res.stderr[-4000:])
        raise SystemExit(f"container stage failed ({res.returncode})")


def fence_ptx(src: pathlib.Path, dst: pathlib.Path) -> list[int]:
    """Insert the fence before the consumer's K and V arrives; returns their PTX line numbers."""
    text = src.read_text()
    module = ptxparse.parse(text)
    (func,) = module.entries()
    arrives = [s for s in func.instrs() if s.op == CONSUMER_ARRIVE]
    assert len(arrives) == 2, arrives
    lines = text.splitlines()
    for stmt, want in zip(arrives, ARRIVE_LINES):   # the .loc right above names the source line
        loc = next(l for l in reversed(lines[:stmt.line - 1]) if l.strip().startswith(".loc"))
        above = [l for l in reversed(lines[:stmt.line - 1]) if l.strip().startswith(".loc\t1 ")
                 or l.strip().startswith(".loc 1 ") or "inlined_at 1 " in l]
        assert above and (f"1 {want} " in above[0]), (stmt, loc, above[:1])
    ed = Editor(module)
    for stmt in arrives:
        ed.insert_before(stmt, FENCE)
    out = ed.text()
    dst.write_text(out)
    diff = [l for l in difflib.unified_diff(text.splitlines(), out.splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    assert len(diff) == 2 and all(l.startswith("+") and l[1:].strip() == FENCE for l in diff), diff
    return [s.line for s in arrives]


def main() -> int:
    for d in ("ptx", "cubin", "sass"):
        (BUILD / d).mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    commands: dict[str, list[str]] = {}

    # 1. PTX of the generated kernels
    script = []
    for shape in SHAPES:
        cu, ptx = SRC / f"{shape}.none.cu", BUILD / "ptx" / f"{shape}.none.ptx"
        cmd = ["nvcc", *PTX_FLAGS, "-o", rel(ptx), rel(cu)]
        commands[f"{shape}.none.ptx"] = cmd
        script += [f"echo '== ptx {shape}'", shlex.join(cmd)]
    container(script, log)

    # 2. the fenced control, by PTX edit
    arrive_lines = {}
    for shape in SHAPES:
        arrive_lines[shape] = fence_ptx(BUILD / "ptx" / f"{shape}.none.ptx", BUILD / "ptx" / f"{shape}.fenced.ptx")
        print(f"{shape}.fenced.ptx: fence before the PTX arrives at lines {arrive_lines[shape]}")

    # 3. cubins and SASS
    jobs = [(f"{shape}.{v}", BUILD / "ptx" / f"{shape}.{v}.ptx", CUBIN_FLAGS) for shape in SHAPES
            for v in ("none", "fenced")]
    jobs.append(("helpers", HERE / "helpers.cu", HELPER_FLAGS))
    script = []
    for name, src, flags in jobs:
        cubin = BUILD / "cubin" / f"{name}.cubin"
        cmd = ["nvcc", *flags, "-o", rel(cubin), rel(src)]
        commands[f"{name}.cubin"] = cmd
        script += [f"echo '== {name}'", shlex.join(cmd) + " 2>&1",
                   f"cuobjdump -sass {shlex.quote(rel(cubin))} > {shlex.quote(rel(BUILD / 'sass' / (name + '.sass')))}",
                   f"nvdisasm -c -gi -hex {shlex.quote(rel(cubin))} > "
                   f"{shlex.quote(rel(BUILD / 'sass' / (name + '.nvdisasm')))}"]
    script.append("nvcc --version | tail -2")
    container(script, log)
    (BUILD / "build.log").write_text("\n".join(log))
    print(re.sub(r"ptxas info    : (Function properties|Compile time).*\n(.*stack frame.*\n)?", "", log[-1])[-3000:])

    manifest = {"image": IMAGE, "commands": commands, "fence_ptx_lines": arrive_lines, "files": {}}
    for p in sorted([*SRC.glob("*.none.cu"), HERE / "helpers.cu", *(BUILD / "ptx").glob("*.ptx"),
                     *(BUILD / "cubin").glob("*.cubin")]):
        manifest["files"][rel(p)] = sha(p)
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
