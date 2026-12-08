"""B3: TensorRT-LLM #17621, the fused MoE all-to-all receiver writes the unpacked token to shared
memory with generic stores and lane 0 copies it to global memory with cp.async.bulk (S2G), with no
proxy fence (held-out).

cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu, SingleChannelCommunicator::doReceive inlined into
moeAllToAllKernel<FIELD_COUNT, LOW_PRECISION>: per warp, TMA load of a FIFO entry (G2S), LL128
protoUnpack (generic st.shared of the payload words the flags replaced), unpackAllFields (memmove
in shared memory: ld.shared, __syncwarp, st.shared, __syncwarp), then s2gAllFields: lane 0
cp.async.bulk.global.shared::cta reads the unpacked fields. The merged fix (e532383) adds
tensorrt_llm::common::fence_view_async_shared() (fence.proxy.async.shared::cta) in every lane,
then a __syncwarp, before the S2G loop: writer-side, but after the memmove's own __syncwarps.
Note: corpus/bugs/notes/b3_trtllm_17621.md. Model: tests/bugmodels/b3_trtllm_17621.<version>.ptx.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version  # noqa: F401

REPO = "NVIDIA/TensorRT-LLM"
BEFORE_SHA = "2562a0a3d8f4729847552fbc6d1b7a35189228a9"    # parent of the merge (commit page)
AFTER_SHA = "e5323835d8ae4748f85c2eea65f2241d73e9fec7"     # squash-merge of PR #17621
FILE = "cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu"
ENTRY = "moeAllToAllKernel"
VERSIONS = ("before", "after")

# The .cu and its include closure inside the repo (computed 2026-12-06 from both shas: identical
# headers, 24 files); everything else it includes is the CUDA toolkit. No shim is needed.
FILES = (
    FILE,
    "cpp/tensorrt_llm/kernels/cudaAsyncOps.cuh",
    "cpp/tensorrt_llm/kernels/fusedMoeCommKernels.h",
    "cpp/tensorrt_llm/kernels/ll128Proto.cuh",
    "cpp/tensorrt_llm/kernels/moeCommKernelsCommon.h",
    "cpp/tensorrt_llm/kernels/quantization.cuh",
    "cpp/tensorrt_llm/kernels/quantization.h",
    "cpp/tensorrt_llm/common/cudaBf16Fallbacks.cuh",
    "cpp/tensorrt_llm/common/cudaDriverWrapper.h",
    "cpp/tensorrt_llm/common/cudaTypeUtils.cuh",
    "cpp/tensorrt_llm/common/envUtils.h",
    "cpp/tensorrt_llm/common/quantTypeUtils.cuh",
    "cpp/tensorrt_llm/common/reduceKernelUtils.cuh",
    "cpp/include/tensorrt_llm/common/assert.h",
    "cpp/include/tensorrt_llm/common/config.h",
    "cpp/include/tensorrt_llm/common/cudaBf16Wrapper.h",
    "cpp/include/tensorrt_llm/common/cudaFp8Utils.h",
    "cpp/include/tensorrt_llm/common/cudaUtils.h",
    "cpp/include/tensorrt_llm/common/logger.h",
    "cpp/include/tensorrt_llm/common/quantization.h",
    "cpp/include/tensorrt_llm/common/stringUtils.h",
    "cpp/include/tensorrt_llm/common/tllmException.h",
)


def _m(ops, lines):
    return {v: Matcher(ops=ops, locs=(Loc(FILE, lines[v]),)) for v in VERSIONS}


# Kernel-file lines. 553: unpackAllFields' memmoveFieldOnSharedMemory<false> call (an outer frame of
# every unpack ld/st.shared and of memmoveSharedMemory's __syncwarps 486/491, which pack shares);
# 555: unpackAllFields' __syncwarp; 924/929: doReceive's FusedMoeProto::protoUnpack call (outer frame
# of ll128Proto.cuh's st.shared and __syncwarp); 687 (before only): the __syncwarp after
# s2gBasicFields; 693 (after only): the fix's __syncwarp after the fence; 692/697: s2gAllFields'
# startFieldS2G call (outer frame of cp_async_bulk_s2g).
SOURCE = {"before": (553, 924), "after": (553, 929)}
RELEASE = {"before": (553, 555, 687, 924), "after": (553, 555, 693, 929)}
SINK = {"before": (692,), "after": (697,)}
G2S = ("cp.async.bulk.shared::cta.global", "cp.async.bulk.shared::cluster.global")

BUG = Bug(
    id="b3_trtllm_17621",
    title="TensorRT-LLM #17621: fused MoE all-to-all receiver, generic unpack writes in shared memory "
          "-> __syncwarp -> lane 0 cp.async.bulk S2G with no proxy fence",
    tier="B",
    split="held-out",
    kind="kernel",
    lang="CUDA C++",
    links=(
        "https://github.com/NVIDIA/TensorRT-LLM/pull/17621",
        f"https://github.com/NVIDIA/TensorRT-LLM/commit/{AFTER_SHA}",
        f"https://github.com/NVIDIA/TensorRT-LLM/blob/{BEFORE_SHA}/{FILE}#L680-L695",
        "https://github.com/NVIDIA/TensorRT-LLM/pull/20221",
    ),
    shape="RAW st.shared (all lanes: LL128 unpack + field memmove) -> __syncwarp -> lane 0 "
          "cp.async.bulk.global.shared::cta (missing fence; fix fences after the memmove's own __syncwarps)",
    archs=("sm_90a", "sm_100a"),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=BEFORE_SHA,
                note="parent of the squash-merge e532383 (from the commit page)"),
        Version("after", "upstream", "merged", repo=REPO, sha=AFTER_SHA,
                note="fence_view_async_shared() + __syncwarp() in every lane at the top of s2gAllFields "
                     "(the __syncwarp inside `if (HAS_BASIC_FIELDS)` moves after the fence)"),
    ),
    sites=(
        Site(
            name="unpack_s2g",
            source=_m(("st.",), SOURCE),
            sink=_m(("cp.async.bulk.global.shared",), SINK),
            release=_m(("bar.warp.sync",), RELEASE),
            entry=ENTRY,
            expected_class="tier1",
            note="doReceive: protoUnpack + unpackAllFields st.shared (every lane) -> __syncwarp(s) -> "
                 "s2gAllFields: [after: fence; __syncwarp] -> lane 0 cp.async.bulk S2G of each field",
        ),
    ),
    predicted={
        "unpack_s2g": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
        },
    },
    changed=(
        Change("relaxed", "disappears", "after", target=Matcher(ops=G2S, locs=(Loc(FILE, (823, 911)),)),
               source=Matcher(ops=("ld.shared",), locs=(Loc(FILE, (669, 673)),)),
               note="WAR: s2gBasicFields' ld.shared of the slots/scales -> the next token's TMA load (G2S) "
                    "into the same buffer; the new fence follows those reads"),
        Change("strict", "disappears", "after", target=Matcher(ops=("bar.warp.sync",), locs=(Loc(FILE, (687,)),)),
               source=Matcher(ops=("ld.shared",), locs=(Loc(FILE, (669, 673)),)),
               note="the reads' hand-off __syncwarp (687) is gone; their new hand-off (693) is fenced"),
        Change("issuer", "disappears", "after", target=Matcher(ops=G2S, locs=(Loc(FILE, (911,)),)),
               note="issuer findings at the receiver's TMA load via acquires before the new fence: the "
                    "backward reach from the load now stops at the fence"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    status="noted",
    status_note="note and model done 2026-12-06 (about 1 h 15 min); build() written, not run (held-out)",
    upstream_failure="",
    note="sibling fix, same shape, not in the corpus: TensorRT-LLM #20221 (e440723f9f2d, Helix all-to-all)",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The .cu and its in-repo include closure (raw files; the repo tarball is far too large)."""
    from corpus.build_bugs import fetch_file
    for path in FILES:
        fetch_file(version.repo, version.sha, path, dest)


def command(arch: str) -> list[str]:
    """nvcc as TensorRT-LLM's CMake compiles the kernels library (include roots cpp/include and cpp,
    C++17, --expt-relaxed-constexpr, ENABLE_BF16/FP8/FP4), stage-relative, the same for both versions."""
    return ["nvcc", "-ptx", "-std=c++17", "-O3", "-DNDEBUG", "-DENABLE_BF16", "-DENABLE_FP8", "-DENABLE_FP4",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda", "-lineinfo", "-w", f"-arch={arch}", "-Icpp/include", "-Icpp",
            "-o", "fusedMoeCommKernels.ptx", FILE]


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    from corpus.build_bugs import heavy
    cmd = command(arch)
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / "fusedMoeCommKernels.ptx", out)
    return cmd
