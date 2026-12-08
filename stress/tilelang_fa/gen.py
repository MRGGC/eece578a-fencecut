#!/usr/bin/env python3
"""Generate the TileLang 0.1.16 FlashAttention forward kernels for the stress test (sm_100a).

Runs in the TileLang venv, under the memory cap:

    scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.16/bin/python \
        stress/tilelang_fa/gen.py

For each shape it lowers the example's `flashattn` (copied without its decorators, exactly as
corpus/tilelang_gen.py does) and writes, under build/stress/tilelang_fa/src/:
  <shape>.none.cu    the kernel as TileLang generates it (the fenced control is made from its PTX
                     by build.py, so that the two cubins differ only by the fence);
  <shape>.host.txt   TileLang's host code (tensor-map encode arguments, grid, shared memory);
  shapes.json        the shapes' configs.
Shape `s` is the corpus config (corpus/out/tilelang/fa_fwd.sm_100a.cu), and the script asserts
that its text is identical to the corpus file. Shape `l` only changes batch/heads/seq lengths.
corpus/out is never written.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import sys

import tilelang
from tilelang import tvm

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "third_party" / "tilelang-examples" / "0.1.16" / "example_mha_fwd_bhsd.py"
CORPUS = ROOT / "corpus" / "out" / "tilelang" / "fa_fwd.sm_100a.cu"
OUT = ROOT / "build" / "stress" / "tilelang_fa" / "src"
ARCH = "sm_100a"

BASE = dict(dim=64, block_M=64, block_N=64, num_stages=1, threads=128, is_causal=False)
SHAPES = {
    "s": dict(batch=1, heads=1, seq_q=256, seq_kv=256) | BASE,      # the corpus kernel
    "l": dict(batch=1, heads=16, seq_q=2368, seq_kv=4096) | BASE,   # 37 q-blocks x 16 heads = 592 CTAs = 4 waves of 148
}



def load_flashattn():
    source = EXAMPLE.read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "flashattn")
    body = source.splitlines()[fn.lineno - 1:fn.end_lineno]
    path = OUT / "flashattn_nodeco.py"
    path.write_text("# flashattn from third_party/tilelang-examples/0.1.16/example_mha_fwd_bhsd.py without its "
                    "decorators\nimport tilelang\nimport tilelang.language as T\n\n\n" + "\n".join(body) + "\n")
    spec = importlib.util.spec_from_file_location("flashattn_nodeco", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.flashattn


def lower(flashattn, config: dict):
    func = flashattn(**config)
    target = tvm.target.Target({"kind": "cuda", "arch": ARCH})
    with tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}), target:
        return tilelang.lower(func, target=target)


def host_source(artifact) -> str:
    try:
        return artifact.host_mod.script()
    except Exception as e:  # the text is only for reading the encode arguments
        return f"<host_mod.script() failed: {e}>\n{artifact.host_mod}"



def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    assert tilelang.__version__ == "0.1.16", tilelang.__version__
    flashattn = load_flashattn()
    for name, config in SHAPES.items():
        artifact = lower(flashattn, config)
        src = artifact.kernel_source
        if name == "s":
            assert src == CORPUS.read_text(), "shape s differs from the corpus kernel"
            print("shape s: identical to", CORPUS.relative_to(ROOT))
        (OUT / f"{name}.none.cu").write_text(src)
        (OUT / f"{name}.host.txt").write_text(host_source(artifact))
        print(f"shape {name}: {config}")
    (OUT / "shapes.json").write_text(json.dumps({"tilelang": tilelang.__version__, "arch": ARCH, "shapes": SHAPES},
                                                indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
