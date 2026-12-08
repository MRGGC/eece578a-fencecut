"""H2: FBGEMM PR #5637, HSTU FP8 forward: the producer's V transpose has no proxy fence (held-out).

fbgemm_gpu/experimental/hstu/src/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp (M),
CollectiveMainloopFwd::load_fp8, lambda do_transpose_V (M:626-639): the producer warp group reads a V
stage with ldmatrix (SmemTransposeFp8_64x64, M:72), writes the transposed tile sVt with stmatrix
(M:84), then NamedBarrier::sync(ProducerWG) (M:636); the caller commits pipeline_vt (PipelineAsync,
mbarrier.arrive) and releases pipeline_v. Two sites, both closed by the PR's one line
(fence_view_async_shared() before the NamedBarrier::sync):
  transpose_raw  stmatrix sVt -> pipeline_vt commit -> MMA WGs wait -> PV wgmma reads sVt (RAW);
  transpose_war  ldmatrix sV -> pipeline_v consumer_release -> producer_acquire -> TMA reload of
                 the V stage (WAR).
Built from the generated instantiation hstu_fwd_hdim128_e4m3_sm90.cu (FP8, no rab, no mask: the
non-causal branch, kStages 2, Delay_V_release false), here corpus/bugs/src/h2_fbgemm_hstu_5637_fwd_fp8.cu.
Held-out: never compiled before the prereg freeze; build() is written but not run.
Note: corpus/bugs/notes/h2_fbgemm_hstu_5637.md. Model: tests/bugmodels/h2_fbgemm_hstu_5637.<version>.ptx.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
STUB = ROOT / "corpus" / "bugs" / "src" / "h2_fbgemm_hstu_5637_fwd_fp8.cu"
REPO = "pytorch/FBGEMM"
SHA = "3c4ae35dab80e99a3d24d0a91e58fca7da15d1db"            # clang-format commit, 2025-10-26: the PR's base file
SHA_UPSTREAM_FIX = "43791a0ade113a0ad5530c2a4948870dd0f7e417"   # "Add several features for HSTU (#4998)"
HSTU = "fbgemm_gpu/experimental/hstu/src/hstu_hopper"
# external/cutlass submodule pin at SHA (git ls-tree), from .gitmodules' jwfromm/cutlass (branch FBGEMM)
CUTLASS_REPO = "jwfromm/cutlass"
CUTLASS_SHA = "2f83c10b861c1215c029709bd1d1f9214f997adf"

M = "hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
VERSIONS = ("before", "after")


def _sh(lines, after):
    """The PR adds one line at M:636: every M line >= 636 moves by 1."""
    return tuple(n + 1 if (after and n >= 636) else n for n in lines)


def _rng(*spans):
    return tuple(n for a, b in spans for n in range(a, b + 1))


# PV wgmma (flash::gemm tiled_mma1, B = sVt) in mma_fp8, non-causal: first block, extra iteration, main loop
# (each flash::gemm call spans two lines; either may carry the inlined frame)
PV = {v: _sh(_rng((1549, 1550), (1686, 1687), (1821, 1822)), v == "after") for v in VERSIONS}
# TMA loads in load_fp8's non-causal branch (each copy(...) call spans several lines)
V_TMA = {v: _sh(_rng((861, 866), (904, 909), (943, 948)), v == "after") for v in VERSIONS}
K_TMA = {v: _sh(_rng((718, 722), (887, 892), (926, 931)), v == "after") for v in VERSIONS}
Q_TMA = {v: _sh(_rng((852, 859)), v == "after") for v in VERSIONS}
# releases: the ProducerWG NamedBarrier::sync (M:636-638), pipeline_vt.producer_commit, pipeline_v.consumer_release
SYNC = {v: _sh((636, 637, 638), v == "after") for v in VERSIONS}
VT_COMMIT = {v: _sh((875, 914, 954), v == "after") for v in VERSIONS}
V_RELEASE = {v: _sh((876, 915, 955), v == "after") for v in VERSIONS}
REL_OPS = ("bar.sync", "barrier.sync", "mbarrier.arrive")

QK = {v: _sh(_rng((1457, 1458), (1640, 1641), (1771, 1772)), v == "after") for v in VERSIONS}   # QK wgmma (tiled_mma0, SS: sQ, sK)
TRANSPOSE = Matcher(ops=("ldmatrix", "stmatrix"), locs=(Loc(M, (72, 84)),))
STSM = Matcher(ops=("stmatrix",), locs=(Loc(M, (84,)),))      # SmemTransposeFp8_64x64: copy(tiled_copy_stsm)
LDSM = Matcher(ops=("ldmatrix",), locs=(Loc(M, (72,)),))      # SmemTransposeFp8_64x64: copy(tiled_copy_ldsm)

BUG = Bug(
    id="h2_fbgemm_hstu_5637",
    title="FBGEMM #5637: HSTU FP8 forward V transpose (ldmatrix/stmatrix) with no fence before wgmma / TMA reload",
    tier="A",
    split="held-out",
    kind="kernel",
    lang="CUTLASS C++",
    links=(
        "https://github.com/pytorch/FBGEMM/pull/5637",
        f"https://github.com/pytorch/FBGEMM/commit/{SHA_UPSTREAM_FIX}",
    ),
    shape="RAW stmatrix sVt -> NamedBarrier::sync + PipelineAsync commit -> wait -> PV wgmma; "
          "WAR ldmatrix sV -> consumer_release -> producer_acquire -> TMA reload; no fence",
    archs=("sm_90a",),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=SHA,
                note=f"fbgemm_gpu/experimental/hstu/src/hstu_hopper/ only, staged with {CUTLASS_REPO} "
                     f"{CUTLASS_SHA} (the external/cutlass submodule pin at this commit; include/ only, "
                     "staged as external/cutlass/include), plus the stub "
                     "corpus/bugs/src/h2_fbgemm_hstu_5637_fwd_fp8.cu (generate_kernels.py's "
                     "hstu_fwd_hdim128_e4m3_sm90.cu)"),
        Version("after", "patch", "merged", base="before", patch="h2_fbgemm_hstu_5637.patch",
                note=f"synthetic: PR #5637's one line (fence_view_async_shared() at M:636, before the ProducerWG "
                     f"NamedBarrier::sync) applied to 3c4ae35. The PR itself is unmerged, but the same line is "
                     f"upstream inside {SHA_UPSTREAM_FIX} (#4998), which also restructures the pipeline; "
                     "the after is our patch of 3c4ae35, not that commit"),
    ),
    sites=(
        Site(
            name="transpose_raw",
            source={v: STSM for v in VERSIONS},
            sink={v: Matcher(ops=("wgmma.mma_async",), locs=(Loc(M, PV[v]),)) for v in VERSIONS},
            release={v: Matcher(ops=REL_OPS, locs=(Loc(M, SYNC[v] + VT_COMMIT[v]),)) for v in VERSIONS},
            entry="compute_attn_ws_fp8",
            expected_class="tier1",
            note="do_transpose_V (M:874/913/953): stmatrix of sVt (M:84) -> ProducerWG bar.sync (M:636) -> "
                 "pipeline_vt.producer_commit (M:875/914/954) -> MMA WGs consumer_wait(pipeline_vt) "
                 "(M:1548/1684/1817) -> PV wgmma reads sVt (M:1549/1686/1821)",
        ),
        Site(
            name="transpose_war",
            source={v: LDSM for v in VERSIONS},
            sink={v: Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(M, V_TMA[v]),)) for v in VERSIONS},
            release={v: Matcher(ops=REL_OPS, locs=(Loc(M, SYNC[v] + V_RELEASE[v]),)) for v in VERSIONS},
            entry="compute_attn_ws_fp8",
            expected_class="tier1",
            note="do_transpose_V: ldmatrix of the sV stage (M:72) -> ProducerWG bar.sync (M:636) -> "
                 "pipeline_v.consumer_release (M:876/915/955) -> the elected producer thread's "
                 "producer_acquire (M:903/942) -> TMA load of V into the same stage (M:904/943)",
        ),
    ),
    predicted={
        "transpose_raw": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
        "transpose_war": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
    },
    changed=(
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(M, K_TMA["before"] + Q_TMA["before"]),)),
               source=TRANSPOSE,
               note="transpose ldmatrix/stmatrix -> the TMA loads of K and Q (may-alias: the transpose touches "
                    "sV/sVt, these write sK/sQ): the producer's new fence lies before them in program order"),
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("wgmma.mma_async",), locs=(Loc(M, QK["before"]),)),
               source=TRANSPOSE,
               note="stmatrix sVt -> the QK wgmma (reads sQ/sK; may-alias): blocked by the same fence"),
        Change("issuer", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(M, K_TMA["before"] + Q_TMA["before"]),)),
               source=TRANSPOSE,
               note="issuer findings at the K/Q TMA loads whose source set includes the transpose: the "
                    "elected producer thread now fences (M:636) between its own transpose and these loads; "
                    "the epilogue sources (E:177, utils.h:400) keep their findings at the same targets"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    status="noted",
    status_note="held-out: not compiled before the prereg freeze (D2); fetch() and build() written, not run. "
                "Expected cost: one HSTU FP8 instantiation per version, solo under the 6G cap (9G retry solo)",
    upstream_failure="none known: the PR (Luca Wehrstedt, 2026-04-15, 'Add missing async proxy fence') reports no "
                     "failure; the line landed upstream in #4998 (2026-07-25)",
    note="",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """hstu_hopper/ at SHA, the cutlass pin's include/ as external/cutlass/include, the stub (the pin has
    no tools/util/include, which HSTU does not use)."""
    from corpus.build_bugs import fetch_subset
    fetch_subset(version.repo, version.sha, [HSTU], dest)
    fetch_subset(CUTLASS_REPO, CUTLASS_SHA, ["include"], dest / "external" / "cutlass")
    (dest / "external" / "cutlass" / "SOURCE").write_text(
        f"github.com/{CUTLASS_REPO} {CUTLASS_SHA} (include/ only)\n")
    shutil.copy2(STUB, dest / STUB.name)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """FBGEMM's HSTU flags (hstu/CMakeLists.txt: -gencode sm_90a, --use_fast_math; fbgemm_gpu: C++20,
    TORCH_CUDA_OPTIONS without __CUDA_NO_HALF_CONVERSIONS__; include dirs hstu_hopper + the cutlass
    pin), -O3 -lineinfo -DNDEBUG, from the stage, fixed output name."""
    from corpus.build_bugs import heavy
    cmd = ["nvcc", f"-arch={arch}", "-ptx", "-O3", "-std=c++20", "-lineinfo", "--use_fast_math",
           "--expt-relaxed-constexpr", "-DNDEBUG",
           "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
           f"-I{HSTU}", "-Iexternal/cutlass/include",
           "-o", f"hstu.{arch}.ptx", STUB.name]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / f"hstu.{arch}.ptx", out)
    return cmd
