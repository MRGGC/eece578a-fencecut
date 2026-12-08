#!/usr/bin/env python3
"""Lower TileLang #3529's reproducer (issue3529_kernel.exp_sum) for sm_90a with TileLang's own codegen.

Runs in a TileLang venv (0.1.15 preferred: the issue reproduced on 0.1.15 and 0.1.14), under the cap:

    scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.15/bin/python \
        stress/p11/hopper_war/gen3529.py

Writes, under build/stress/p11/hopper_war/i3529/src/:
  fast.cu        the kernel source with {"tl.enable_fast_math": True} (the issue's failing mode)
  precise.cu     the same without fast math (the issue's clean mode; a negative check of the SASS gate)
  <mode>.host.txt  TileLang's host module (tensor-map encode arguments, grid, block, shared memory)
  gen.json       TileLang version, pass configs, and TileLang's own nvcc flags (jit/adapter/libgen.py)
No GPU is needed: tilelang.lower only generates code.
"""
from __future__ import annotations

import json
import pathlib
import sys

import tilelang
from tilelang import tvm
from tilelang.env import CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "build" / "stress" / "p11" / "hopper_war" / "i3529" / "src"
ARCH = "sm_90a"
MODES = {"fast": {"tl.enable_fast_math": True}, "precise": {}}

sys.path.insert(0, str(HERE))
import issue3529_kernel  # noqa: E402


def libgen_flags(fast: bool) -> list[str]:
    """TileLang 0.1.15's nvcc flags (jit/adapter/libgen.py) for a cubin instead of --shared."""
    flags = ["-std=c++20", "-w", "-Xcudafe", "--diag_suppress=177", "-lineinfo",
             "-gencode", "arch=compute_90a,code=sm_90a"]
    if fast:
        flags.append("--use_fast_math")
    return flags + [f"-I{CUTLASS_INCLUDE_DIR}", f"-I{TILELANG_TEMPLATE_PATH}"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"tilelang": tilelang.__version__, "arch": ARCH, "kernel": str(HERE / "issue3529_kernel.py"),
            "modes": {}}
    for mode, cfg in MODES.items():
        target = tvm.target.Target({"kind": "cuda", "arch": ARCH})
        with tvm.transform.PassContext(config=cfg), target:
            artifact = tilelang.lower(issue3529_kernel.exp_sum, target=target)
        (OUT / f"{mode}.cu").write_text(artifact.kernel_source)
        try:
            host = artifact.host_mod.script()
        except Exception as e:  # only read for the launch arguments
            host = f"<host_mod.script() failed: {e}>\n{artifact.host_mod}"
        (OUT / f"{mode}.host.txt").write_text(host)
        meta["modes"][mode] = {"pass_config": cfg, "nvcc_flags": libgen_flags(bool(cfg))}
        print(f"{mode}: {len(artifact.kernel_source.splitlines())} lines of CUDA")
    (OUT / "gen.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
