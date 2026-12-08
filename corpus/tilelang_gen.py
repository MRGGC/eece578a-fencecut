#!/usr/bin/env python3
"""Compile TileLang examples to PTX for sm_90a / sm_100a (no GPU needed).

Each TileLang version runs in its own venv (TileLang pulls in torch; the CPU build is enough):

    uv venv -p 3.12 third_party/venvs/tilelang-0.1.16
    uv pip install --python third_party/venvs/tilelang-0.1.16/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python third_party/venvs/tilelang-0.1.16/bin/python tilelang==0.1.16
    scripts/capped.sh third_party/venvs/tilelang-0.1.16/bin/python corpus/tilelang_gen.py

and builds only the variants of its own version (the same for 0.1.14).

A variant's kernel function is copied from its source file (an upstream example under
third_party/tilelang-examples/<version>/, or corpus/src/) without its @autotune/@tilelang.jit
decorators, called with a fixed config to get the TIR function, and lowered with tilelang.lower. The generated CUDA is kept as corpus/out/tilelang/<variant>.<arch>.cu and
compiled to PTX with the flags TileLang's own JIT uses (jit/adapter/libgen.py), with -ptx in place
of --shared. meta.json records the version, the config and the command.

Bug mode (P8 compiler bugs, `personal/p8-plan.md`; called by corpus/bugs/<id>.py build()):

    <venv>/bin/python corpus/tilelang_gen.py --bug SOURCE FUNCTION --arch sm_90a --cu OUT.cu \
        [--config JSON] [--imports TEXT] [--pass-config JSON]

lowers FUNCTION of SOURCE (any file: the bug's staged user kernel) with *this venv's* TileLang,
writes the CUDA to OUT.cu (the copied function goes next to it, OUT.cu's stem + '.src.py') and
prints one JSON line {"tilelang": version, "nvcc": [...]} with the nvcc command for that file. The
caller runs nvcc (in a heavy.sh slot). The output names are the caller's, so two TileLang versions
never collide, and the corpus outputs above are unchanged.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
from dataclasses import dataclass

import tilelang
from tilelang import tvm
from tilelang.env import CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "third_party" / "tilelang-examples"
OUT = ROOT / "corpus" / "out" / "tilelang"
CAPPED = [str(ROOT / "scripts" / "capped.sh"), "-m", "6G"]


@dataclass
class Variant:
    name: str
    version: str               # TileLang version that must build it
    source: pathlib.Path       # the file that defines `function`
    function: str              # the function that returns the TIR kernel
    config: dict               # its arguments
    archs: list[str]
    note: str
    imports: str = ""          # extra imports the copied function needs


def flash_attention(name: str, causal: bool, small: bool, note: str) -> Variant:
    if small:   # the example's default config: the one CPSC 521 studied (H§9, TileLang #3446)
        size = dict(batch=1, heads=1, seq_q=256, seq_kv=256, dim=64, block_M=64, block_N=64,
                    num_stages=1, threads=128)
    else:       # the example's regression-perf config
        size = dict(batch=1, heads=32, seq_q=4096, seq_kv=4096, dim=128, block_M=128, block_N=128,
                    num_stages=2, threads=256)
    return Variant(name, "0.1.16", EXAMPLES / "0.1.16" / "example_mha_fwd_bhsd.py", "flashattn",
                   size | {"is_causal": causal}, ["sm_90a", "sm_100a"], note)


VARIANTS = [
    flash_attention("fa_fwd", causal=False, small=True, note="FlashAttention forward, default config (H§9)"),
    flash_attention("fa_fwd_perf", causal=False, small=False, note="FlashAttention forward, perf config"),
    flash_attention("fa_fwd_causal", causal=True, small=False, note="FlashAttention forward, perf config, causal"),
    Variant("issue2634_sparse", "0.1.14", ROOT / "corpus" / "src" / "tilelang_issue2634.py", "sparse",
            {}, ["sm_90a"], "TileLang #2634 reproducer: B_s written by threads, then wgmma.sp, no fence (0.1.14)",
            imports="from tilelang.cuda.intrinsics.sparse_layout import get_e_factor\n"),
    Variant("issue2634_dense", "0.1.14", ROOT / "corpus" / "src" / "tilelang_issue2634.py", "dense",
            {}, ["sm_90a"], "TileLang #2634 control: the same kernel with dense T.gemm gets the fence (0.1.14)"),
]


def load(v: Variant, path: pathlib.Path | None = None):
    """Import the variant's function without its decorators. TileLang re-reads the function's
    source, so the copy is written to a real file first (default OUT/src/<name>.py)."""
    source = v.source.read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == v.function)
    body = source.splitlines()[fn.lineno - 1:fn.end_lineno]
    path = path or OUT / "src" / f"{v.name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    origin = v.source.relative_to(ROOT) if v.source.is_relative_to(ROOT) else v.source.name
    path.write_text(f"# {v.function} from {origin} without its decorators\n"
                    "import tilelang\nimport tilelang.language as T\n" + v.imports + "\n\n" + "\n".join(body) + "\n")
    spec = importlib.util.spec_from_file_location(v.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, v.function)


def lower(kernel_function, config: dict, arch: str, extra_pass_config: dict | None = None) -> str:
    """CUDA source TileLang generates for this config."""
    func = kernel_function(**config)
    target = tvm.target.Target({"kind": "cuda", "arch": arch})
    pass_config = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}   # as in the examples' @tilelang.jit
    pass_config.update(extra_pass_config or {})
    with tvm.transform.PassContext(config=pass_config), target:
        return tilelang.lower(func, target=target).kernel_source


def nvcc_command(arch: str, cu: pathlib.Path, ptx: pathlib.Path) -> list[str]:
    return ["nvcc", "-ptx", "-std=c++20", "-w", "-Xcudafe", "--diag_suppress=177", "-lineinfo",
            f"-arch={arch}", "--use_fast_math", f"-I{CUTLASS_INCLUDE_DIR}", f"-I{TILELANG_TEMPLATE_PATH}",
            "-o", str(ptx), str(cu)]


def build(v: Variant, kernel_function, arch: str) -> dict | None:
    cu, ptx = OUT / f"{v.name}.{arch}.cu", OUT / f"{v.name}.{arch}.ptx"
    config = v.config
    cu.write_text(lower(kernel_function, config, arch))
    cmd = nvcc_command(arch, cu, ptx)
    key = hashlib.sha256(json.dumps(cmd).encode() + cu.read_bytes()).hexdigest()[:16]
    stamp = ptx.with_suffix(".ptx.key")
    if ptx.exists() and stamp.exists() and stamp.read_text() == key:
        status = "cached"
    else:
        result = subprocess.run(CAPPED + cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"FAILED  {v.name}.{arch}\n{result.stderr[-2000:]}", file=sys.stderr)
            return None
        stamp.write_text(key)
        status = "built"
    lines = ptx.read_text().count("\n")
    print(f"{status:7s} {v.name}.{arch}  ({lines} lines)")
    return {"source": str(cu.relative_to(ROOT)), "cmd": cmd, "note": v.note, "tilelang": v.version,
            "from": f"{v.source.relative_to(ROOT)}:{v.function}", "config": {k: str(val) for k, val in config.items()},
            "lines": lines, "entries": ["main_kernel"]}


def bug_main(argv: list[str]) -> int:
    """--bug mode (module docstring)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bug", nargs=2, metavar=("SOURCE", "FUNCTION"), required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--cu", required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--imports", default="")
    ap.add_argument("--pass-config", default="{}", help="extra PassContext entries (JSON, string keys)")
    a = ap.parse_args(argv)
    source, function = pathlib.Path(a.bug[0]).resolve(), a.bug[1]
    cu = pathlib.Path(a.cu).resolve()
    v = Variant(cu.stem, tilelang.__version__, source, function, json.loads(a.config), [a.arch], "bug",
                imports=a.imports.replace("\\n", "\n"))
    kernel_function = load(v, cu.with_name(cu.stem.split(".")[0] + ".src.py"))
    cu.write_text(lower(kernel_function, v.config, a.arch, json.loads(a.pass_config)))
    ptx = cu.with_suffix(".ptx")
    print(json.dumps({"tilelang": tilelang.__version__, "nvcc": nvcc_command(a.arch, cu, ptx)}))
    return 0


def main() -> int:
    if "--bug" in sys.argv[1:]:
        return bug_main(sys.argv[1:])
    mine = [v for v in VARIANTS if v.version == tilelang.__version__]
    if not mine:
        print(f"no variants for TileLang {tilelang.__version__}", file=sys.stderr)
        return 1
    meta_path = OUT / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"files": {}}
    failed = 0
    for v in mine:
        kernel_function = load(v)
        for arch in v.archs:
            record = build(v, kernel_function, arch)
            if record is None:
                failed += 1
            else:
                meta["files"][f"{v.name}.{arch}.ptx"] = record
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
