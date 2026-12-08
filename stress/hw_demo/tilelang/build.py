#!/usr/bin/env python3
"""Assemble the TileLang #2634 hardware-demo cubins and the Runpod bundle.

    free -m    # check first
    scripts/capped.sh -m 3G .venv/bin/fencecut repair corpus/out/tilelang/issue2634_sparse.sm_90a.ptx \
        -o build/hw_demo/tilelang/issue2634_sparse.strict.ptx --mode strict --verify --ptxas --sass
    .venv/bin/python stress/hw_demo/tilelang/build.py

Variants (all `main_kernel`, sm_90a), each assembled from PTX with the ptxas step nvcc runs for
the corpus command (fencecut.toolchain.nvcc_ptxas_step; every tool call is memory-capped):
  original  corpus/out/tilelang/issue2634_sparse.sm_90a.ptx       (TileLang 0.1.14, no fence)
  relaxed   results/place-demo/issue2634_sparse.relaxed.ptx        (fencecut --mode relaxed, 1 fence)
  strict    build/hw_demo/tilelang/issue2634_sparse.strict.ptx     (fencecut --mode strict, 10 fences)
  dense     corpus/out/tilelang/issue2634_dense.sm_90a.ptx         (reference build only; not launched)
Records sha256s and the SASS FENCE.VIEW.ASYNC count of every cubin, checks the counts against the
P4 record (results/place.jsonl, checks.sass.fence_view_async), and writes the bundle
build/jobs/hw_demo/tilelang/ = run.py, cudrv.py, cubin/*.cubin, manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from fencecut import toolchain  # noqa: E402

BUILD = ROOT / "build" / "hw_demo" / "tilelang"
BUNDLE = ROOT / "build" / "jobs" / "hw_demo" / "tilelang"
META = json.loads((ROOT / "corpus" / "out" / "tilelang" / "meta.json").read_text())["files"]
SPARSE = "corpus/out/tilelang/issue2634_sparse.sm_90a.ptx"
DENSE = "corpus/out/tilelang/issue2634_dense.sm_90a.ptx"
VARIANTS = {   # name: (ptx, meta key, P4 record (file, mode) whose fence_view_async[index] applies, index)
    "original": (SPARSE, "issue2634_sparse.sm_90a.ptx", (SPARSE, "relaxed"), 0),
    "relaxed": ("results/place-demo/issue2634_sparse.relaxed.ptx", "issue2634_sparse.sm_90a.ptx", (SPARSE, "relaxed"), 1),
    "strict": ("build/hw_demo/tilelang/issue2634_sparse.strict.ptx", "issue2634_sparse.sm_90a.ptx", (SPARSE, "strict"), 1),
    "dense": (DENSE, "issue2634_dense.sm_90a.ptx", (DENSE, "relaxed"), 0),
}
LAUNCHED = ("original", "relaxed", "strict")


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def p4_counts() -> dict:
    out = {}
    for line in (ROOT / "results" / "place.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("operation") == "repair" and "2634" in r.get("file", ""):
            out[(r["file"], r["mode"])] = r["checks"]["sass"]["fence_view_async"]
    return out


def main() -> int:
    p4 = p4_counts()
    cubin_dir = BUILD / "cubin"
    cubin_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    ok = True
    for name, (ptx, meta_key, p4_key, idx) in VARIANTS.items():
        ptx_path = ROOT / ptx
        argv = toolchain.nvcc_ptxas_step(META[meta_key]["cmd"])
        res = toolchain.assemble(ptx_path.read_text(), "sm_90a", BUILD / "asm", argv=argv, name=name)
        if not res.ok:
            print(f"{name}: ptxas failed\n{res.stderr[-2000:]}")
            return 1
        cubin = cubin_dir / f"{name}.cubin"
        shutil.copy2(res.cubin, cubin)
        sass = toolchain.sass_functions(cubin)["main_kernel"]
        fences = sum("FENCE.VIEW.ASYNC" in s for s in sass)
        expect = p4.get(p4_key, [None, None])[idx]
        match = expect is None or expect == fences
        ok &= match
        (BUILD / "sass").mkdir(exist_ok=True)
        (BUILD / "sass" / f"{name}.sass").write_text("\n".join(sass) + "\n")
        records[name] = {"ptx": ptx, "ptx_sha256": sha(ptx_path), "cubin": f"cubin/{name}.cubin",
                         "cubin_sha256": sha(cubin), "cubin_bytes": cubin.stat().st_size,
                         "ptxas": argv, "registers": res.registers.get("main_kernel"),
                         "spills": res.spills.get("main_kernel"), "sass_insns": len(sass),
                         "fence_view_async": fences, "p4_fence_view_async": expect, "p4_match": match,
                         "launched": name in LAUNCHED}
        print(f"{name:9s} FENCE.VIEW.ASYNC={fences} (P4 {expect}) regs={records[name]['registers']} "
              f"sha256={records[name]['cubin_sha256'][:16]}")
    if not ok:
        print("FENCE.VIEW.ASYNC counts differ from P4")
        return 1
    sys.path[:0] = [str(HERE), str(ROOT / "stress" / "tilelang_fa")]   # run.py imports cudrv
    import run as runmod  # the launch configuration lives in run.py; record it in the manifest
    manifest = {"kernel": "main_kernel", "source": "corpus/src/tilelang_issue2634.py:sparse (TileLang 0.1.14)",
                "host_code": "build/hw_demo/tilelang/src/sparse.host.txt", "arch": "sm_90a",
                "launch": runmod.LAUNCH, "tensor_maps": runmod.tensor_map_args_doc(), "variants": records}
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=1))
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "cubin").mkdir(parents=True)
    for name in LAUNCHED:
        shutil.copy2(cubin_dir / f"{name}.cubin", BUNDLE / "cubin" / f"{name}.cubin")
    shutil.copy2(cubin_dir / "dense.cubin", BUNDLE / "cubin" / "dense.cubin")
    shutil.copy2(HERE / "run.py", BUNDLE / "run.py")
    shutil.copy2(ROOT / "stress" / "tilelang_fa" / "cudrv.py", BUNDLE / "cudrv.py")
    shutil.copy2(BUILD / "manifest.json", BUNDLE / "manifest.json")
    size = sum(p.stat().st_size for p in BUNDLE.rglob("*") if p.is_file())
    print(f"bundle {BUNDLE.relative_to(ROOT)}: {size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
