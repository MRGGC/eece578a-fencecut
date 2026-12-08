#!/usr/bin/env python3
"""Compile one Triton kernel to PTX with *this venv's* Triton, no GPU (P8 compiler bugs,
`personal/p8-plan.md`; called by corpus/bugs/<id>.py build() through corpus/build_bugs.heavy).

    third_party/venvs/triton-3.5.0/bin/python corpus/triton_bugs_gen.py SOURCE KERNEL \\
        --arch sm_90a --signature JSON --constants JSON [--options JSON] --ptx OUT.ptx

SOURCE is a Python file with @triton.jit functions (a tutorial of the bug's Triton tag, or a kernel
of ours). Its @triton.jit functions are copied, undecorated except for a plain @triton.jit, into
<stem>_kernels.py in the current directory (the bug's stage directory: the same path for every
Triton version, so the PTX's `.loc` paths are equal), as corpus/triton_gen.py does for the P0
corpus. KERNEL is compiled ahead of time with
triton.compile(ASTSource(fn, signature, constants), target=GPUTarget('cuda', 90|100, 32), options)
and the PTX written to OUT. The last stdout line is JSON: Triton's version, the entry name, the
shared-memory size and the warps. Triton's cache goes to ./.triton-cache (inside the stage).
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import pathlib
import sys

ARCHS = {"sm_90a": 90, "sm_100a": 100}


def extract_kernels(source: pathlib.Path) -> str:
    """A module holding only the @triton.jit functions of `source`, each with a plain @triton.jit."""
    text = source.read_text()
    kernels = []
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and any("triton.jit" in ast.unparse(d) for d in node.decorator_list):
            first = min(d.lineno for d in node.decorator_list)
            lines = text.splitlines()[first - 1:node.end_lineno]
            kernels.append("@triton.jit\n" + "\n".join(lines[node.lineno - first:]))
    header = f"# @triton.jit functions copied from {source.name} by corpus/triton_bugs_gen.py\n"
    return header + "import triton\nimport triton.language as tl\n\n\n" + "\n\n\n".join(kernels) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("kernel")
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--signature", required=True, help="JSON: argument -> Triton type ('*fp16', 'i32', 'tensordesc<…>')")
    ap.add_argument("--constants", default="{}", help="JSON: constexpr argument -> value")
    ap.add_argument("--options", default="{}", help="JSON: num_warps, num_stages, …")
    ap.add_argument("--ptx", required=True)
    a = ap.parse_args(argv)

    os.environ.setdefault("TRITON_CACHE_DIR", str(pathlib.Path(".triton-cache").resolve()))
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    source = pathlib.Path(a.source)
    path = pathlib.Path(source.stem.replace("-", "_") + "_kernels.py")
    path.write_text(extract_kernels(source))
    spec = importlib.util.spec_from_file_location(path.stem, path.resolve())
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)

    constants = json.loads(a.constants)
    signature = json.loads(a.signature) | {k: "constexpr" for k in constants}
    compiled = triton.compile(ASTSource(getattr(module, a.kernel), signature, constants),
                              target=GPUTarget("cuda", ARCHS[a.arch], 32), options=json.loads(a.options))
    pathlib.Path(a.ptx).write_text(compiled.asm["ptx"])
    md = compiled.metadata
    print(json.dumps({"triton": triton.__version__, "entry": md.name, "shared": md.shared,
                      "num_warps": md.num_warps, "kernels_file": str(path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
