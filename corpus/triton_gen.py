#!/usr/bin/env python3
"""Compile Triton tutorial kernels to PTX for sm_90a and sm_100a (no GPU needed).

    python3 corpus/triton_gen.py            # every variant, cached
    python3 corpus/triton_gen.py --list

The tutorials (third_party/triton-tutorials, Triton v3.9.0) import torch at module level, so
their @triton.jit functions are copied out verbatim, without the autotune decorators, into
corpus/out/triton/src/. Each variant fixes one autotune config, the way the tutorial's launcher
would pick it, and compiles it ahead of time with triton.compile. The PTX goes to
corpus/out/triton/<variant>.<arch>.ptx and corpus/out/triton/meta.json records the signature,
constants, options and Triton's metadata (shared memory, warps, cluster, scratch sizes). Triton's
own cubin is kept next to the PTX, with the ptxas command that made it, for scripts/check_ptxas.py.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import pathlib
import sys
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "third_party" / "triton-tutorials"
OUT = ROOT / "corpus" / "out" / "triton"
ARCHS = {"sm_90a": 90, "sm_100a": 100}
NUM_SMS = {"sm_90a": 132, "sm_100a": 148}
# Triton 3.9 warns that its fp-fusion default will change; pin today's default.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


@dataclass
class Variant:
    name: str
    tutorial: str
    kernel: str
    signature: dict[str, str]
    constants: dict[str, object]
    options: dict[str, object]
    archs: list[str]
    note: str = ""
    per_arch: dict[str, dict[str, object]] = field(default_factory=dict)  # extra constants per arch


def matmul(name: str, subtile: bool, warp_specialize: bool, archs: list[str]) -> Variant:
    """matmul_kernel_tma_persistent with BM=128, BN=256, BK=64, 3 stages, 8 warps."""
    bm, bn, bk = 128, 256, 64
    c_block = f"[{bm}, {bn // 2}]" if subtile else f"[{bm}, {bn}]"
    return Variant(
        name, "09-persistent-matmul.py", "matmul_kernel_tma_persistent",
        signature={"a_desc": f"tensordesc<fp16[{bm}, {bk}]>", "b_desc": f"tensordesc<fp16[{bn}, {bk}]>",
                   "c_desc": f"tensordesc<fp16{c_block}>", "M": "i32", "N": "i32", "K": "i32"},
        constants={"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 8,
                   "FP8_OUTPUT": False, "EPILOGUE_SUBTILE": subtile, "WARP_SPECIALIZE": warp_specialize},
        options={"num_warps": 8, "num_stages": 3},
        archs=archs,
        note="persistent TMA matmul: TMA loads -> wgmma/tcgen05 -> registers -> smem -> TMA store",
        per_arch={arch: {"NUM_SMS": NUM_SMS[arch]} for arch in archs},
    )


def attention(name: str, causal: bool, warp_specialize: bool, archs: list[str]) -> Variant:
    """_attn_fwd with host tensor descriptors, HEAD_DIM=128, BLOCK_M=128, BLOCK_N=64."""
    head, bm, bn = 128, 128, 64
    return Variant(
        name, "06-fused-attention.py", "_attn_fwd",
        signature={"sm_scale": "fp32", "M": "*fp32", "Z": "i32", "H": "i32",
                   "desc_q": f"tensordesc<fp16[{bm}, {head}]>", "desc_k": f"tensordesc<fp16[{bn}, {head}]>",
                   "desc_v": f"tensordesc<fp16[{bn}, {head}]>", "desc_o": f"tensordesc<fp16[{bm}, {head}]>",
                   "N_CTX": "i32"},
        constants={"HEAD_DIM": head, "BLOCK_M": bm, "BLOCK_N": bn, "FP8_OUTPUT": False,
                   "STAGE": 3 if causal else 1, "warp_specialize": warp_specialize},
        options={"num_warps": 4, "num_stages": 2} | ({"maxnreg": 168} if warp_specialize else {}),
        archs=archs,
        note="fused attention forward: TMA loads of K/V, two dots per step, TMA store of O",
        per_arch={arch: {"IS_HOPPER": arch == "sm_90a"} for arch in archs},
    )


VARIANTS = [
    matmul("matmul_persistent", subtile=False, warp_specialize=False, archs=["sm_90a", "sm_100a"]),
    matmul("matmul_persistent_subtile", subtile=True, warp_specialize=False, archs=["sm_90a", "sm_100a"]),
    matmul("matmul_persistent_ws", subtile=True, warp_specialize=True, archs=["sm_100a"]),
    attention("attn_fwd", causal=False, warp_specialize=False, archs=["sm_90a", "sm_100a"]),
    attention("attn_fwd_causal", causal=True, warp_specialize=False, archs=["sm_90a", "sm_100a"]),
    attention("attn_fwd_ws", causal=False, warp_specialize=True, archs=["sm_100a"]),
]


def extract_kernels(tutorial: pathlib.Path) -> str:
    """Source of a module holding only the tutorial's @triton.jit functions, undecorated
    except for a plain @triton.jit."""
    source = tutorial.read_text()
    kernels = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and any("triton.jit" in ast.unparse(d) for d in node.decorator_list):
            first = min(d.lineno for d in node.decorator_list)
            lines = source.splitlines()[first - 1:node.end_lineno]
            body_start = node.lineno - first           # skip the decorators
            kernels.append("@triton.jit\n" + "\n".join(lines[body_start:]))
    header = f"# @triton.jit functions copied from {tutorial.name} (Triton v3.9.0) by corpus/triton_gen.py\n"
    return header + "import triton\nimport triton.language as tl\n\n\n" + "\n\n\n".join(kernels) + "\n"


def load_kernels(tutorial: str):
    source = extract_kernels(TUTORIALS / tutorial)
    path = OUT / "src" / (tutorial.removesuffix(".py").replace("-", "_") + "_kernels.py")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, source


def triton_ptxas(arch: str) -> list[str]:
    """The ptxas command Triton 3.9 uses for sm_90a/sm_100a (make_cubin in
    triton/backends/nvidia/compiler.py), without its input and output files."""
    from triton.backends.nvidia.compiler import get_ptxas
    return [get_ptxas(ARCHS[arch]).path, "-lineinfo", "-v", "--regAllocOptLevel=2", f"--gpu-name={arch}"]


def compile_variant(v: Variant, arch: str, module, force: bool) -> dict:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    constants = v.constants | v.per_arch.get(arch, {})
    signature = v.signature | {k: "constexpr" for k in constants}
    ptx_path = OUT / f"{v.name}.{arch}.ptx"
    record = {"tutorial": v.tutorial, "kernel": v.kernel, "signature": signature,
              "constants": constants, "options": v.options, "triton": triton.__version__}
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()
                         + (TUTORIALS / v.tutorial).read_bytes()).hexdigest()[:16]
    stamp = ptx_path.with_suffix(".ptx.key")
    meta_path = ptx_path.with_suffix(".json")
    if not force and stamp.exists() and stamp.read_text() == key and meta_path.exists():
        return json.loads(meta_path.read_text()) | {"status": "cached"}

    kernel = getattr(module, v.kernel)
    compiled = triton.compile(ASTSource(kernel, signature, constants),
                              target=GPUTarget("cuda", ARCHS[arch], 32), options=v.options)
    ptx_path.write_text(compiled.asm["ptx"])
    ptx_path.with_suffix(".cubin").write_bytes(compiled.asm["cubin"])
    metadata = {k: val for k, val in compiled.metadata._asdict().items()
                if isinstance(val, (int, float, str, bool, list, tuple, type(None)))}
    record |= {"entry": compiled.metadata.name, "note": v.note, "metadata": metadata,
               "lines": compiled.asm["ptx"].count("\n"),
               "cubin": str(ptx_path.with_suffix(".cubin").relative_to(ROOT)),
               "ptxas": triton_ptxas(arch)}
    meta_path.write_text(json.dumps(record, indent=1, default=str))
    stamp.write_text(key)
    return record | {"status": "built"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variants", nargs="*", help="variant names (default: all)")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.list:
        for v in VARIANTS:
            print(f"{v.name:28s} {' '.join(v.archs):16s} {v.kernel}")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    modules = {}
    files, failed = {}, 0
    for v in VARIANTS:
        if args.variants and v.name not in args.variants:
            continue
        if v.tutorial not in modules:
            modules[v.tutorial] = load_kernels(v.tutorial)[0]
        for arch in v.archs:
            try:
                r = compile_variant(v, arch, modules[v.tutorial], args.force)
            except Exception as err:      # report and keep going with the other variants
                print(f"FAILED  {v.name}.{arch}: {type(err).__name__}: {str(err)[:1500]}", file=sys.stderr)
                failed += 1
                continue
            m = r["metadata"]
            print(f"{r['status']:7s} {v.name}.{arch}  ({r['lines']} lines, {m.get('num_warps')} warps,"
                  f" {m.get('shared')} B shared, cluster {m.get('cluster_dims')})")
            files[f"{v.name}.{arch}.ptx"] = {k: r[k] for k in r if k != "status"}

    meta_path = OUT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"files": {}}
    meta["files"].update(files)
    meta["source"] = "triton-lang/triton v3.9.0 python/tutorials (third_party/triton-tutorials/SOURCE)"
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True, default=str))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
