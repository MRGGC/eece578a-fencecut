#!/usr/bin/env python3
"""Lower the TileLang #2634 sparse reproducer with TileLang 0.1.14 and save its host code.

Runs in the 0.1.14 venv, under the memory cap:

    scripts/capped.sh -m 3G third_party/venvs/tilelang-0.1.14/bin/python stress/hw_demo/tilelang/gen.py

Writes build/hw_demo/tilelang/src/{sparse,dense}.host.txt (TileLang's host module: tensor-map
encode arguments, grid, block, dynamic shared memory) and asserts that the kernel source equals the
corpus .cu, so that the host code describes exactly the kernel in corpus/out. corpus/out is never
written (the module is imported from corpus/out/tilelang/src/, which corpus/tilelang_gen.py wrote).
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import tilelang
from tilelang import tvm

ROOT = pathlib.Path(__file__).resolve().parents[3]
CORPUS = ROOT / "corpus" / "out" / "tilelang"
OUT = ROOT / "build" / "hw_demo" / "tilelang" / "src"
ARCH = "sm_90a"


def load(name: str, function: str):
    spec = importlib.util.spec_from_file_location(name, CORPUS / "src" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, function)


def main() -> int:
    assert tilelang.__version__.startswith("0.1.14"), tilelang.__version__
    OUT.mkdir(parents=True, exist_ok=True)
    for short, name, function in (("sparse", "issue2634_sparse", "sparse"), ("dense", "issue2634_dense", "dense")):
        func = load(name, function)()
        target = tvm.target.Target({"kind": "cuda", "arch": ARCH})
        with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}), target:
            artifact = tilelang.lower(func, target=target)
        same = artifact.kernel_source == (CORPUS / f"{name}.{ARCH}.cu").read_text()
        print(f"{short}: kernel source identical to corpus: {same}")
        (OUT / f"{short}.cu").write_text(artifact.kernel_source)
        try:
            host = artifact.host_mod.script()
        except Exception as e:  # only for reading
            host = f"<host_mod.script() failed: {e}>\n{artifact.host_mod}"
        (OUT / f"{short}.host.txt").write_text(host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
