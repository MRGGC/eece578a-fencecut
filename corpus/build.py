#!/usr/bin/env python3
"""Generate the PTX corpus that fencecut analyses (no GPU needed).

    python3 corpus/build.py                 # every nvcc target, cached
    python3 corpus/build.py litmus cutlass_ex49
    python3 corpus/build.py --list
    python3 corpus/build.py --force ...     # rebuild even if cached

Each target compiles CUDA C++ sources to PTX with nvcc and writes
corpus/out/<suite>/<name>.<arch>.ptx plus corpus/out/<suite>/meta.json, which records the
source, the source commit, the exact command and the nvcc version for every file.
Triton and TileLang kernels have their own generators (corpus/triton_gen.py, corpus/tilelang_gen.py);
corpus/inventory.py counts the proxy-relevant instructions of every generated file.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "corpus" / "out"
THIRD = ROOT / "third_party"
CUTLASS = THIRD / "cutlass"
GEMM_SOURCE = ROOT / "corpus" / "src" / "cutlass_gemm.cu"
BUGHUNT_SRC = ROOT / "corpus" / "src" / "bughunt"
TK = THIRD / "thunderkittens"
DEEPGEMM = THIRD / "deepgemm"
FA3 = THIRD / "flash-attention"
CUTLASS_FA3 = THIRD / "cutlass-fa3"
LITMUS = pathlib.Path(os.environ.get(
    "TMA_LITMUS") or ROOT.parent.parent.parent / "CPSC_521" / "project" / "tma-litmus").resolve()

NVCC = os.environ.get("NVCC", "nvcc")
BASE_FLAGS = ["-ptx", "-O3", "-std=c++17", "-lineinfo"]
CUTLASS_FLAGS = ["--expt-relaxed-constexpr", "-DNDEBUG",
                 f"-I{CUTLASS / 'include'}", f"-I{CUTLASS / 'tools' / 'util' / 'include'}",
                 f"-I{CUTLASS / 'examples' / 'common'}"]
# Laptop memory (22 GB, shared): a cicc for a large CUTLASS/FMHA unit can exceed 10 GB and an
# uncapped one crashed the machine on 2026-12-03. Compiles run one at a time by default, each in
# its own memory-capped cgroup scope, so an overrun kills only that compile.
JOBS = int(os.environ.get("CORPUS_JOBS", "1"))
MEM_CAP = os.environ.get("CORPUS_MEM", "6G")


def capped(cmd: list[str]) -> list[str]:
    """Run `cmd` in a user cgroup scope with a hard memory cap and no swap (see scripts/capped.sh)."""
    if shutil.which("systemd-run") and os.environ.get("CORPUS_NO_CAP") != "1":
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEM_CAP}",
                "-p", "MemorySwapMax=0", "--", *cmd]
    return cmd


@dataclass
class Target:
    name: str
    suite: str
    source: pathlib.Path
    archs: list[str]
    flags: list[str] = field(default_factory=list)
    note: str = ""


def git_rev(path: pathlib.Path) -> str | None:
    res = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() or None


def litmus_targets() -> list[Target]:
    targets = []
    for src in sorted((LITMUS / "kernels").glob("*.cu")):
        head = src.read_text().splitlines()[:3]
        m = next((re.search(r"//\s*tl-archs:\s*(.+)", line) for line in head if "tl-archs" in line), None)
        archs = [a for a in (m.group(1).split() if m else []) if a in ("sm_90a", "sm_100a")]
        if archs:
            targets.append(Target(src.stem, "litmus", src, archs, [f"-I{LITMUS / 'include'}"],
                                  "tma-litmus kernel; entries tl_<family>__<variant> map to predictions rows"))
    return targets


def cutlass_targets() -> list[Target]:
    def example(name: str, path: str, arch: str, note: str) -> Target:
        source = CUTLASS / "examples" / path
        return Target(name, "cutlass", source, [arch], CUTLASS_FLAGS + [f"-I{source.parent}"], note)

    def gemm(name: str, arch: str, defines: list[str], note: str) -> Target:
        return Target(name, "cutlass", GEMM_SOURCE, [arch], CUTLASS_FLAGS + defines, note)

    return [
        example("cutlass_ex49", "49_hopper_gemm_with_collective_builder/49_collective_builder.cu", "sm_90a",
                "Hopper GEMMs, cluster 2x1; 3 of 7 GEMM entries have the TMA-store epilogue"),
        example("cutlass_ex71", "71_blackwell_gemm_with_collective_builder/71_blackwell_gemm_with_collective_builder.cu",
                "sm_100a", "Blackwell tcgen05 GEMMs, cluster 2x2, 2-SM mode, CLC; 5 of 8 GEMM entries have the TMA-store epilogue"),
        example("cutlass_ex52", "52_hopper_gather_scatter_fusion/52_hopper_gather_scatter_fusion.cu", "sm_90a",
                "KernelCpAsyncWarpSpecialized mainloop: cp.async -> cpasync_barrier_arrive -> wgmma (#3721 shape)"),
        example("cutlass_ex55", "55_hopper_mixed_dtype_gemm/55_hopper_mixed_dtype_gemm.cu", "sm_90a",
                "mixed-input GEMM: the rs mainloop (smem -> registers -> wgmma, then the stage is released to TMA)"),
        example("cutlass_ex88", "88_hopper_fmha/88_hopper_fmha.cu", "sm_90a", "Hopper FMHA (CUTLASS example)"),
        example("cutlass_ex77", "77_blackwell_fmha/77_blackwell_fmha.cu", "sm_100a", "Blackwell FMHA (CUTLASS example)"),
        gemm("gemm_sm90_coop_c1", "sm_90a", ["-DGEMM_SM90", "-DCLUSTER_M=1"],
             "corpus/src/cutlass_gemm.cu: Cooperative, TMA-store epilogue, cluster 1x1"),
        gemm("gemm_sm90_coop_c2", "sm_90a", ["-DGEMM_SM90", "-DCLUSTER_M=2"],
             "corpus/src/cutlass_gemm.cu: Cooperative, TMA-store epilogue, cluster 2x1 (multicast)"),
        gemm("gemm_sm90_pingpong_c1", "sm_90a", ["-DGEMM_SM90", "-DSCHEDULE_PINGPONG", "-DCLUSTER_M=1"],
             "corpus/src/cutlass_gemm.cu: Pingpong, TMA-store epilogue, cluster 1x1"),
        gemm("gemm_sm100_1sm_c1", "sm_100a", ["-DGEMM_SM100", "-DCLUSTER_M=1"],
             "corpus/src/cutlass_gemm.cu: tcgen05 1-SM, TMA-store epilogue, cluster 1x1"),
        gemm("gemm_sm100_2sm_c2", "sm_100a", ["-DGEMM_SM100", "-DCLUSTER_M=2"],
             "corpus/src/cutlass_gemm.cu: tcgen05 2-SM, TMA-store epilogue, cluster 2x1"),
    ]


def synthetic_targets() -> list[Target]:
    source = ROOT / "corpus" / "src" / "fig2.cu"
    return [Target(f"fig2_{placement}", "synthetic", source, ["sm_90a", "sm_100a"],
                   [f"-DPLACEMENT_{placement.upper()}"], f"proposal Figure 2 (synthetic), fences: {placement}")
            for placement in ("none", "guide", "issuer", "mincut")]


def bughunt_targets() -> list[Target]:
    """Popular kernels checked for missing proxy fences (fencecut-plan §C P3, p3-plan step 7).

    Sources are pinned GitHub tarballs (scripts/fetch_third_party.sh); each stub in
    corpus/src/bughunt/ includes the upstream file and instantiates only the kernel(s) under test.
    """
    # kernels/common.mk with ARCH=SM90, without its host, link and verbosity flags
    # (KITTENS_HOPPER is ThunderKittens' alias for KITTENS_SM90, include/kittens.cuh:12).
    tk_flags = ["-std=c++20", "--use_fast_math", "--expt-extended-lambda", "--expt-relaxed-constexpr",
                "-DNDEBUG", "-DKITTENS_HOPPER", f"-I{TK / 'include'}", f"-I{TK / 'prototype'}"]
    tk = "HazyResearch/ThunderKittens@67845f5fa48d"
    return [
        Target("tk_rotary", "bughunt", BUGHUNT_SRC / "tk_rotary.cu", ["sm_90a"], tk_flags,
               f"{tk} kernels/rotary/rotary.cu + prototype/lcsf/lcsf.cuh: lcsf::kernel<rotary_template<64|128>>; "
               "ldmatrix -> arrive(inputs_finished) -> TMA reload, no fence"),
        Target("tk_mamba2", "bughunt", BUGHUNT_SRC / "tk_mamba2.cu", ["sm_90a"], tk_flags,
               f"{tk} kernels/mamba2/mamba2.cu: lcsf::kernel<mamba2_fwd_template>, the fenced sibling of tk_rotary"),
        # DeepJIT's default nvcc flags (deep_jit backend/cuda/options.hpp at DeepGEMM's pin 6e4bba8),
        # with DeepGEMM's diag suppressions (csrc/runtime/jit.hpp); third_party/cutlass, not its pin.
        Target("deepgemm_sm90_fp8_1d2d", "bughunt", BUGHUNT_SRC / "deepgemm_sm90_fp8_1d2d.cu", ["sm_90a"],
               ["-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda",
                "--diag-suppress=39,161,174,177,186,940",
                f"-I{DEEPGEMM / 'deep_gemm' / 'include'}", f"-I{CUTLASS / 'include'}"],
               "deepseek-ai/DeepGEMM@09e7d8e7edfb deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh: "
               "sm90_fp8_gemm_1d2d_impl, 128x128x128, 5 stages, N=4096 K=7168, bf16 out; __fmul2_rn shim"),
    ] + fa3_targets()


def fa3_targets() -> list[Target]:
    """FlashAttention-3 forward (bug-hunt item 2): one run_flash_fwd instantiation per target.

    hopper/setup.py nvcc_flags plus torch's CUDAExtension defaults (the __CUDA_NO_HALF* defines,
    --expt-relaxed-constexpr), against the cutlass FA3 pins (third_party/cutlass-fa3, 7127592).
    """
    flags = ["--use_fast_math", "--expt-relaxed-constexpr", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
             "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG",
             "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
             "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
             f"-I{FA3 / 'hopper'}", f"-I{CUTLASS_FA3 / 'include'}"]
    fa3 = "Dao-AILab/flash-attention@a135446e42dc (cutlass 7127592)"
    src = BUGHUNT_SRC / "fa3_fwd_sm90.cu"
    return [
        Target("fa3_fwd_sm90_packgqa_varlen", "bughunt", src, ["sm_90a"], flags,
               f"{fa3} hopper/: run_flash_fwd<90,128,128,1,half,half,noncausal,Varlen,PackGQA>; "
               "Q by cp.async -> cpasync_barrier_arrive(barrier_Q) -> wait -> wgmma, no fence"),
        Target("fa3_fwd_sm90_pagedkv_varlen", "bughunt", src, ["sm_90a"], flags + ["-DFA3_PAGEDKV_NONTMA"],
               f"{fa3} hopper/: run_flash_fwd<...,Varlen,PagedKVNonTMA,PackGQA>; "
               "K/V by cp.async -> producer_commit(cpasync_barrier_arrive) -> consumer_wait -> wgmma"),
    ]


def bughunt_commits() -> dict[str, str | None]:
    """Commits of the bug-hunt sources, read from files (SOURCE written by fetch_third_party.sh)."""
    def source_sha(path: pathlib.Path) -> str | None:
        m = re.search(r"\b[0-9a-f]{40}\b", path.read_text()) if path.exists() else None
        return m.group(0) if m else None
    head = CUTLASS / ".git" / "HEAD"
    return {"thunderkittens": source_sha(TK / "SOURCE"), "deepgemm": source_sha(DEEPGEMM / "SOURCE"),
            "cutlass": head.read_text().strip() if head.exists() else None,
            "flash-attention": source_sha(FA3 / "SOURCE"), "cutlass-fa3": source_sha(CUTLASS_FA3 / "SOURCE")}


def all_targets() -> dict[str, Target]:
    return {t.name: t for t in litmus_targets() + cutlass_targets() + synthetic_targets() + bughunt_targets()}


def nvcc_version() -> str:
    out = subprocess.run([NVCC, "--version"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1] if out else "?"


def build(t: Target, arch: str, force: bool) -> dict:
    out_dir = OUT / t.suite
    out_dir.mkdir(parents=True, exist_ok=True)
    ptx = out_dir / f"{t.name}.{arch}.ptx"
    base = [f for f in BASE_FLAGS if not (f.startswith("-std=") and any(g.startswith("-std=") for g in t.flags))]
    cmd = [NVCC, f"-arch={arch}", *base, *t.flags, "-o", str(ptx), str(t.source)]
    key = hashlib.sha256(json.dumps(cmd).encode() + t.source.read_bytes()).hexdigest()[:16]
    stamp = ptx.with_suffix(".ptx.key")
    if not force and ptx.exists() and stamp.exists() and stamp.read_text() == key:
        status = "cached"
    else:
        res = subprocess.run(capped(cmd), capture_output=True, text=True)
        if res.returncode != 0:
            why = res.stderr[-3000:] or f"exit {res.returncode} (killed by the {MEM_CAP} memory cap?)"
            return {"name": t.name, "arch": arch, "ok": False, "cmd": cmd, "stderr": why}
        stamp.write_text(key)
        status = "built"
    text = ptx.read_text()
    return {
        "name": t.name, "arch": arch, "ok": True, "status": status, "ptx": str(ptx.relative_to(ROOT)),
        "source": str(t.source), "cmd": cmd, "lines": text.count("\n"),
        "entries": re.findall(r"^(?:\.(?:visible|weak)\s+)*\.entry\s+(\S+?)\(", text, flags=re.M),
        "note": t.note,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="target names or suite names (default: all)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    targets = all_targets()
    if args.list:
        for t in targets.values():
            print(f"{t.suite:8s} {t.name:24s} {' '.join(t.archs):16s} {t.note}")
        return 0
    chosen = [t for t in targets.values()
              if not args.targets or t.name in args.targets or t.suite in args.targets]
    unknown = set(args.targets) - {t.name for t in targets.values()} - {t.suite for t in targets.values()}
    if unknown:
        print(f"unknown targets: {sorted(unknown)}", file=sys.stderr)
        return 2

    jobs = [(t, a) for t in chosen for a in t.archs]
    results = []
    with cf.ThreadPoolExecutor(max_workers=JOBS) as pool:
        for r in pool.map(lambda ja: build(ja[0], ja[1], args.force), jobs):
            results.append(r)
            mark = r.get("status", "FAILED") if r["ok"] else "FAILED"
            print(f"{mark:7s} {r['name']}.{r['arch']}" + (f"  ({r['lines']} lines, {len(r['entries'])} entries)" if r["ok"] else ""))
            if not r["ok"]:
                print(r["stderr"], file=sys.stderr)

    version = nvcc_version()
    for suite in sorted({t.suite for t in chosen}):
        meta_path = OUT / suite / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"files": {}}
        meta["nvcc"] = version
        meta["commits"] = (bughunt_commits() if suite == "bughunt"
                           else {"cutlass": git_rev(CUTLASS), "tma-litmus": git_rev(LITMUS)})
        for r in results:
            if r["ok"] and (OUT / suite) in (ROOT / r["ptx"]).parents:
                meta["files"][pathlib.Path(r["ptx"]).name] = {k: r[k] for k in ("source", "cmd", "lines", "entries", "note")}
        meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True))
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
