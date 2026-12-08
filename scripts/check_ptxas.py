#!/usr/bin/env python3
"""Check that re-assembling corpus PTX ourselves is faithful, and that fence edits assemble.

For each corpus file (corpus/out/<suite>/<name>.<arch>.ptx):
  same SASS   the producer's cubin and our re-assembly of the PTX, after an empty fencecut edit,
              contain identical SASS instructions. For nvcc suites the producer's cubin is rebuilt
              with nvcc -cubin, and ours runs the ptxas step that `nvcc -dryrun` prints. If the
              rebuild passes the memory cap (CUTLASS ex88: cicc > 9 GB), the reference is that
              ptxas step on the stored PTX, which is cicc's output ("reference": "ptxas step").
              For Triton both are Triton's: the cubin it saved and the ptxas command it used
  no fences   with every fence.proxy.async commented out, the PTX still assembles and its SASS
              has fewer FENCE.VIEW.ASYNC instructions

    python3 scripts/check_ptxas.py                     # every corpus file
    python3 scripts/check_ptxas.py litmus/war cutlass/cutlass_ex49

Every nvcc/ptxas call runs under scripts/capped.sh, one at a time, with a memory cap of
$CHECK_MEM (default 6G). Results go to results/check_ptxas.json (merged with earlier runs).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fencecut.edit import Editor  # noqa: E402
from fencecut.ptx import parse_file  # noqa: E402

CAPPED = [str(ROOT / "scripts" / "capped.sh"), "-m", os.environ.get("CHECK_MEM", "6G")]
SASS_LINE = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;")


def run(cmd: list[str]) -> None:
    res = subprocess.run(CAPPED + cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} ... failed:\n{res.stderr[-1500:]}")


def sass(cubin: pathlib.Path) -> list[str]:
    out = subprocess.run(["cuobjdump", "-sass", str(cubin)], capture_output=True, text=True, check=True)
    return SASS_LINE.findall(out.stdout)


def assemble(ptxas: list[str], ptx_text: str, workdir: pathlib.Path, name: str) -> list[str]:
    ptx, cubin = workdir / f"{name}.ptx", workdir / f"{name}.cubin"
    ptx.write_text(ptx_text)
    run([*ptxas, "-o", str(cubin), str(ptx)])
    return sass(cubin)


def as_cubin_command(cmd: list[str], cubin: pathlib.Path) -> list[str]:
    """The corpus nvcc command with -cubin instead of -ptx."""
    cmd = list(cmd)
    cmd[cmd.index("-ptx")] = "-cubin"
    cmd[cmd.index("-o") + 1] = str(cubin)
    return cmd


def nvcc_ptxas_step(cmd: list[str]) -> list[str]:
    """The ptxas command nvcc runs after cicc, without its input and output files."""
    out = subprocess.run(as_cubin_command(cmd, pathlib.Path("x.cubin")) + ["-dryrun"],
                         capture_output=True, text=True).stderr
    line = next(l for l in out.splitlines() if l.startswith("#$ ptxas "))
    words = shlex.split(line[3:])
    out_at = words.index("-o")
    del words[out_at:out_at + 2]
    return [w for w in words if not w.endswith(".ptx")]


def check(ptx_path: pathlib.Path, meta: dict) -> dict:
    arch = ptx_path.name.split(".")[-2]
    module = parse_file(ptx_path)
    fences = [s for f in module.functions for s in f.instrs() if s.op.startswith("fence.proxy.async")]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        reference = "producer cubin"
        if "cmd" in meta:
            ptxas = nvcc_ptxas_step(meta["cmd"])
            try:
                run(as_cubin_command(meta["cmd"], tmp / "nvcc.cubin"))
                theirs = sass(tmp / "nvcc.cubin")
            except RuntimeError:
                reference = "ptxas step"
                theirs = assemble(ptxas, module.text, tmp, "nvcc")
        else:
            ptxas = meta["ptxas"]
            theirs = sass(ROOT / meta["cubin"])
        ours = assemble(ptxas, Editor(module).text(), tmp, "ours")
        no_fences = Editor(module)
        for s in fences:
            no_fences.comment_out(s)
        stripped = assemble(ptxas, no_fences.text(), tmp, "nofence")
    count = lambda sass_lines: sum("FENCE.VIEW.ASYNC" in s for s in sass_lines)
    return {
        "file": str(ptx_path.relative_to(ROOT)),
        "same_sass": ours == theirs,
        "reference": reference,
        "sass_instructions": len(ours),
        "ptx_fences": len(fences),
        "sass_view_fences": count(ours),
        "sass_view_fences_without_ptx_fences": count(stripped),
        "no_fences_ok": not fences or count(stripped) < count(ours),
    }


def main() -> int:
    wanted = sys.argv[1:]
    results = []
    for meta_path in sorted((ROOT / "corpus" / "out").glob("*/meta.json")):
        suite = meta_path.parent.name
        files = json.loads(meta_path.read_text())["files"]
        for name, meta in sorted(files.items()):
            stem = f"{suite}/{name.rsplit('.', 2)[0]}"
            if wanted and stem not in wanted and suite not in wanted:
                continue
            try:
                r = check(meta_path.parent / name, meta)
            except RuntimeError as err:
                r = {"file": f"corpus/out/{suite}/{name}", "error": str(err)}
            results.append(r)
            print(json.dumps(r), flush=True)
    out = ROOT / "results" / "check_ptxas.json"
    merged = {r["file"]: r for r in (json.loads(out.read_text()) if out.exists() else [])}
    merged.update({r["file"]: r for r in results})
    out.write_text(json.dumps(sorted(merged.values(), key=lambda r: r["file"]), indent=1))
    ok = all(r.get("same_sass") and r.get("no_fences_ok") for r in results)
    print(f"{len(results)} files checked, {'all OK' if ok else 'PROBLEMS'} -> {out.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
