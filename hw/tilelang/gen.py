#!/usr/bin/env python3
"""Lower the TileLang 0.1.16 FlashAttention kernels of the P6 run again and save their host code.

Runs in the 0.1.16 venv, through heavy.sh and the memory cap:

    scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.16/bin/python hw/tilelang/gen.py [names]

For each kernel it calls the corpus copy of `flashattn` (corpus/out/tilelang/src/<variant>.py,
written by corpus/tilelang_gen.py) with the corpus config (meta.json), lowers it as the corpus
generator does, asserts that the kernel source equals the corpus .cu, and writes TileLang's host
module (tensor-map encode arguments, grid, block, dynamic shared memory) to
build/p6/tilelang/src/<kernel>.host.txt. corpus/out is never written.
The #2634 dense kernel (TileLang 0.1.14) already has its host dump: build/hw_demo/tilelang/src/.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import tilelang
from tilelang import tvm

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus" / "out" / "tilelang"
OUT = ROOT / "build" / "p6" / "tilelang" / "src"
KERNELS = ("fa_fwd.sm_90a", "fa_fwd.sm_100a", "fa_fwd_perf.sm_100a", "fa_fwd_causal.sm_100a")


def config(meta: dict) -> dict:
    """meta.json stores the config as strings."""
    out = {}
    for k, v in meta["config"].items():
        out[k] = {"True": True, "False": False}.get(v, v)
        if isinstance(out[k], str):
            out[k] = int(v)
    return out


def main() -> int:
    assert tilelang.__version__ == "0.1.16", tilelang.__version__
    names = sys.argv[1:] or list(KERNELS)
    meta = json.loads((CORPUS / "meta.json").read_text())["files"]
    OUT.mkdir(parents=True, exist_ok=True)
    for kernel in names:
        variant, arch = kernel.split(".")
        m = meta[f"{kernel}.ptx"]
        spec = importlib.util.spec_from_file_location(variant, CORPUS / "src" / f"{variant}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = config(m)
        func = module.flashattn(**cfg)
        target = tvm.target.Target({"kind": "cuda", "arch": arch})
        with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}), target:
            artifact = tilelang.lower(func, target=target)
        same = artifact.kernel_source == (CORPUS / f"{kernel}.cu").read_text()
        print(f"{kernel}: config {cfg}; kernel source identical to corpus: {same}")
        if not same:
            (OUT / f"{kernel}.MISMATCH.cu").write_text(artifact.kernel_source)
            return 1
        try:
            host = artifact.host_mod.script()
        except Exception as e:  # the text is only read for the launch arguments
            host = f"<host_mod.script() failed: {e}>\n{artifact.host_mod}"
        (OUT / f"{kernel}.host.txt").write_text(host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
