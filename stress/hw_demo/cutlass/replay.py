#!/usr/bin/env python3
"""Prepare a PTX-swap replay for stress/hw_demo/cutlass/build.sh (host side, stdlib only).

    replay.py --from build/hw_demo/cutlass/original --to build/hw_demo/cutlass/<v> --ptx <variant.ptx>

Copies original's nvcc --keep intermediates into <to>/keep (minus every file the replay regenerates),
puts <variant.ptx> in place of cutlass_gemm.compute_90a.ptx, and writes <to>/replay.sh: the
environment lines of <to>/dryrun.txt (nvcc -dryrun of the same build with --keep-dir <to>/keep) plus
every step from `ptxas -arch=sm_90a` onward (ptxas -> fatbinary -> host compile -> nvlink ->
fatbinary -> link stub -> link). The host side (cicc/cudafe output) is original's, unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil

PTX = "cutlass_gemm.compute_90a.ptx"
REGENERATED = re.compile(r"(\.cubin|\.fatbin|\.fatbin\.c|\.o)$|_dlink\.")
UNUSED = re.compile(r"\.(ii|gpu)$")   # cicc/cudafe inputs: read only by the steps before ptxas


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, type=pathlib.Path)
    ap.add_argument("--to", required=True, type=pathlib.Path)
    ap.add_argument("--ptx", required=True, type=pathlib.Path)
    a = ap.parse_args()
    src, dst = a.src.resolve() / "keep", a.to.resolve() / "keep"
    ptx = a.ptx.resolve()
    ptx_bytes = ptx.read_bytes()   # read first: --ptx may live in src
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    copied = []
    for f in sorted(src.iterdir()):
        if REGENERATED.search(f.name) or UNUSED.search(f.name):
            continue
        data = f.read_bytes()
        if f.name.endswith((".c", ".cpp", ".gpu")):
            # #line directives name the keep dir; point them at this one (no effect on code)
            data = data.replace(str(src).encode(), str(dst).encode())
        (dst / f.name).write_bytes(data)
        copied.append(f.name)
    (dst / PTX).write_bytes(ptx_bytes)

    lines = [l[3:].rstrip("\n") for l in (a.to / "dryrun.txt").read_text().splitlines() if l.startswith("#$ ")]
    env = [l for l in lines if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", l)]
    start = next(i for i, l in enumerate(lines) if l.startswith("ptxas -arch=sm_90a"))
    steps = [l for l in lines[start:] if l not in env]
    if f'"{dst}/{PTX}"' not in steps[0]:
        raise SystemExit(f"ptxas step does not read {dst}/{PTX}: {steps[0][:200]}")
    # nvcc expands its variables in the step lines; only the search paths matter to the replay
    exports = [f"export {l}" for l in env if l.startswith(("PATH=", "LD_LIBRARY_PATH="))]
    script = ["set -e", *exports, "set -x", *steps, ""]
    (a.to / "replay.sh").write_text("\n".join(script))
    (a.to / "swap.json").write_text(json.dumps({
        "ptx_in": str(ptx), "ptx_sha256": sha256(dst / PTX), "copied_from": str(src), "copied": copied,
        "steps": [s.split()[0] for s in steps]}, indent=1) + "\n")
    print(f"[replay.py] {a.to}: {len(copied)} intermediates, {len(steps)} steps, ptx {ptx.name}")


if __name__ == "__main__":
    main()
