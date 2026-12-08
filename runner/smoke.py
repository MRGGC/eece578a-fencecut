#!/usr/bin/env python3
"""Smoke job: run tests/data/branchy.cu (as a cubin, plus a branch-split copy) on the worker's GPU.

    python3 runner/smoke.py make build/jobs/smoke    # on the laptop: compile and write the bundle
    python3 smoke.py                                 # on the worker, inside the bundle

The bundle holds this script, runner/cuda.py, the cubins and the expected output computed on
the laptop GPU. The worker writes out/smoke.json saying whether every cubin matched.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

INPUTS = list(range(-8, 4088))
LIMIT = 500


def make(dest: pathlib.Path) -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from fencecut.edit import Editor
    from fencecut.ptx import parse_file
    from runner.cuda import Cuda

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "runner").mkdir(exist_ok=True)
    shutil.copy(__file__, dest / "smoke.py")
    shutil.copy(root / "runner" / "cuda.py", dest / "runner" / "cuda.py")
    (dest / "runner" / "__init__.py").write_text("")

    cubins = []
    for arch in ("sm_90a", "sm_100a"):
        ptx = dest / f"branchy.{arch}.ptx"
        subprocess.run(["nvcc", "-ptx", "-O3", f"-arch={arch}", "-o", str(ptx),
                        str(root / "tests" / "data" / "branchy.cu")], check=True)
        module = parse_file(ptx)
        editor = Editor(module)
        for s in module.functions[0].instrs():
            if s.base == "bra" and s.pred is not None:
                editor.split_edge(s, s.operands[-1], ["fence.proxy.async.shared::cta;"])
        (dest / f"branchy_split.{arch}.ptx").write_text(editor.text())
        for name in (f"branchy.{arch}", f"branchy_split.{arch}"):
            subprocess.run(["ptxas", f"-arch={arch}", "-o", str(dest / f"{name}.cubin"),
                            str(dest / f"{name}.ptx")], check=True)
            (dest / f"{name}.ptx").unlink()
            cubins.append(f"{name}.cubin")

    expected = Cuda().run_int_kernel(_local_ptx(root), "branchy", INPUTS, [LIMIT], block=128)
    (dest / "expected.json").write_text(json.dumps({"cubins": cubins, "output": expected}))
    print(f"bundle written to {dest}: {', '.join(cubins)}")


def _local_ptx(root: pathlib.Path) -> bytes:
    """The same kernel compiled for the laptop GPU, to compute the expected output."""
    out = subprocess.run(["nvcc", "-ptx", "-O3", "-arch=native", "-o", "-",
                          str(root / "tests" / "data" / "branchy.cu")],
                         check=True, capture_output=True)
    return out.stdout


def run() -> None:
    from runner.cuda import Cuda

    expected = json.loads(pathlib.Path("expected.json").read_text())
    gpu = Cuda()
    major, minor = gpu.compute_capability()
    report = {"gpu": gpu.name(), "cc": f"{major}.{minor}", "results": {}}
    for cubin in expected["cubins"]:
        if cubin.split(".")[1] != f"sm_{major}{minor}a":
            continue
        try:
            output = gpu.run_int_kernel(pathlib.Path(cubin).read_bytes(), "branchy", INPUTS,
                                        [LIMIT], block=128)
            report["results"][cubin] = "match" if output == expected["output"] else "MISMATCH"
        except Exception as err:   # report every cubin, even if one fails to load
            report["results"][cubin] = f"error: {err}"
    report["ok"] = bool(report["results"]) and all(v == "match" for v in report["results"].values())
    pathlib.Path("out").mkdir(exist_ok=True)
    pathlib.Path("out/smoke.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        make(pathlib.Path(sys.argv[2]))
    else:
        run()
