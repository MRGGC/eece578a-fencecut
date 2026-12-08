"""A5: FlashAttention-3 PR #3009, PackGQA / PagedKV Q loaded by cp.async with no proxy fence
(development bug).

hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp (M), CollectiveMainloopFwdSm90::load: with PackGQA, Q is
loaded by the producer warp group with cp.async (PackGQAManager::load_Q, :840), published with
cpasync_barrier_arrive(barrier_Q) + barrier_Q.arrive() (:842/:843); the MMA warp groups wait on
barrier_Q (:1124) and the QK wgmma (:1169, :1207) reads sQ. No fence.proxy.async. Open PR #3009
adds cute::cp_async_wait<0>() (cp.async.wait_all) + fence_view_async_shared() before the arrive
(and the same for Qv). The fix adds a wait as well as a fence, so before and after are not
strip-equal: the scorer uses the site predicate.

One build holds both cp.async variants (corpus/bugs/src/a5_fa3_3009_fwd_sm90.cu): PackGQA + Varlen
and PagedKVNonTMA + PackGQA + Varlen. The Q site exists in both kernels (entry filter
'FlashAttnFwdSm90'); the paged kernel's K/V cp.async (M:757-758, :771-772), which the PR leaves
unchanged ("Not changed"), is background in both versions, not a site.
Note: corpus/bugs/notes/a5_fa3_3009.md.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCAL_FA = ROOT / "third_party" / "flash-attention"
LOCAL_CUTLASS = ROOT / "third_party" / "cutlass-fa3"
STUB = ROOT / "corpus" / "bugs" / "src" / "a5_fa3_3009_fwd_sm90.cu"
FA_SHA = "a135446e42dc6af8c8e9047d55ec7632dc09dfe9"
CUTLASS_SHA = "7127592069c2fe01b041e174ba4345ef9b279671"    # csrc/cutlass submodule pin at FA_SHA

M = "hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
VERSIONS = ("before", "after")
QK = {"before": (1169, 1207), "after": (1177, 1215)}         # flash::gemm tiled_mma_qk (IntraWGOverlap)
PV = {"before": (1212, 1270), "after": (1220, 1278)}         # flash::gemm tiled_mma_pv (rs: reads sV only)
KV_TMA = {"before": (815, 878, 881, 892), "after": (815, 886, 889, 900)}   # load_K / load_V call sites

# the Q copies (:840) and their completion point: cp.async.mbarrier.arrive (:842) before; the
# cp.async.wait_all (:844) after (the arrive at :847 then tracks no copy: sync.cpasync_pending)
Q_SRC = {"before": Matcher(ops=("cp.async",), locs=(Loc(M, (840, 842)),)),
         "after": Matcher(ops=("cp.async",), locs=(Loc(M, (840, 844, 847)),))}

BUG = Bug(
    id="a5_fa3_3009",
    title="FlashAttention-3 PR #3009: PackGQA/PagedKV Q by cp.async -> barrier_Q -> QK wgmma, no fence",
    tier="A",
    split="dev",
    kind="kernel",
    lang="CUTLASS C++",
    links=(
        "https://github.com/Dao-AILab/flash-attention/pull/3009",
        "https://github.com/NVIDIA/cutlass/issues/3721",
    ),
    shape="RAW cp.async Q -> cpasync_barrier_arrive + arrive(barrier_Q) -> wait -> QK wgmma, no fence",
    archs=("sm_90a",),
    versions=(
        Version("before", "upstream", "bug", repo="Dao-AILab/flash-attention", sha=FA_SHA,
                note=f"hopper/ only, staged with NVIDIA/cutlass {CUTLASS_SHA} (the csrc/cutlass submodule "
                     "pin at this commit; include/ only, staged as csrc/cutlass/include). fetch() copies both "
                     "from third_party/flash-attention and third_party/cutlass-fa3 when their SOURCE files "
                     "name these shas, else codeload; plus the stub corpus/bugs/src/a5_fa3_3009_fwd_sm90.cu"),
        Version("after", "patch", "open-pr", base="before", patch="a5_fa3_3009.patch",
                note="synthetic: PR #3009 (open, unmerged) applied to a135446 (hunks at offset 7): "
                     "cute::cp_async_wait<0>() + cutlass::arch::fence_view_async_shared() after load_Q (M:844-845) "
                     "and after the Qv load (HasQv, not instantiated)"),
    ),
    sites=(
        Site(
            name="q_cpasync",
            source=Q_SRC,
            sink={v: Matcher(ops=("wgmma.mma_async",), locs=(Loc(M, QK[v]),)) for v in VERSIONS},
            release={"before": Matcher(ops=("cp.async.mbarrier.arrive", "mbarrier.arrive"), locs=(Loc(M, (842, 843)),)),
                     "after": Matcher(ops=("cp.async.mbarrier.arrive", "mbarrier.arrive"), locs=(Loc(M, (847, 848)),))},
            entry="FlashAttnFwdSm90",
            expected_class="tier1",
            note="PackGQAManager::load_Q cp.async.cg zfill (pack_gqa.h:118 via M:840) -> cp.async.mbarrier.arrive "
                 "+ mbarrier.arrive on barrier_Q (M:842/843) -> MMA warp groups barrier_Q.wait (M:1124) -> "
                 "pipeline_k wait -> QK wgmma (M:1169, :1207). Before: a cpasync_mbar source (Strict "
                 "'unfixable'); after: a cpasync_wait source at the wait_all, fenced at :845",
        ),
    ),
    predicted={
        "q_cpasync": {
            # Strict before is 'U': the Q source is a cpasync_mbar source with an 'unfixable'
            # finding. It names one representative sink (readings._best; in the model the first TMA
            # K load, M:815, through the [mbar] hub), and the cell rule matches 'unfixable' findings
            # on their sources alone (coordinator, 2026-12-06, before the freeze; agent D had 'c'
            # under the wave-0 rule). See the note.
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
    },
    changed=(
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(M, KV_TMA["before"]),)),
               source=Q_SRC["before"],
               note="Q copies -> TMA K/V loads (w->async-w, may-alias; fp-disjoint in P3, bughunt-fa3 row C): "
                    "the producer's new fence after the wait_all blocks them"),
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("wgmma.mma_async",), locs=(Loc(M, PV["before"]),)),
               source=Q_SRC["before"],
               note="Q copies -> PV wgmma (reads sV; disjoint in reality): blocked by the same fence"),
        Change("strict", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor", "wgmma.mma_async"),
                              locs=(Loc(M, KV_TMA["before"] + QK["before"] + PV["before"]),)),
               source=Q_SRC["before"],
               note="the Q cpasync_mbar source's one 'unfixable' finding (at the first TMA K load, M:815, in "
                    "the model); the after's cpasync_wait source is fenced in program order"),
        Change("issuer", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor", "wgmma.mma_async"),
                              locs=(Loc(M, KV_TMA["before"] + PV["before"]),)),
               source=Q_SRC["before"],
               note="issuer findings at the TMA K/V loads and PV wgmma whose sources include the Q copies: "
                    "they remain after the fix, with the wait_all (M:844) as the Q source (next entry); the "
                    "predicate method sees a source change as disappear + appear"),
        Change("issuer", "appears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor", "wgmma.mma_async"),
                              locs=(Loc(M, KV_TMA["after"] + PV["after"]),)),
               source=Q_SRC["after"],
               note="the same issuer findings, Q source now the cp.async.wait_all"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    status="built",
    upstream_failure="none: the PR says 'found by reading FA3's PTX against the ISA; we have not seen wrong "
                     "output'; the CPSC 521 mpa_ca probe (TMA-store reader) never showed a stale tile after a "
                     "completed wait",
    note="development bug: P3 manual differential (results/bughunt-fa3.md): the unfixed PackGQA kernel keeps "
         "54 Relaxed cp.async findings, the PR's fix has none",
)


def _sha_of(source_file: pathlib.Path) -> str:
    return source_file.read_text().split()[1] if source_file.exists() else ""


def fetch(version: Version, dest: pathlib.Path) -> None:
    """hopper/ at FA_SHA, cutlass include/ at CUTLASS_SHA as csrc/cutlass/include, and the stub."""
    from corpus.build_bugs import fetch_subset
    if _sha_of(LOCAL_FA / "SOURCE") == version.sha:
        shutil.copytree(LOCAL_FA / "hopper", dest / "hopper", symlinks=True)
    else:
        fetch_subset(version.repo, version.sha, ["hopper"], dest)
    if _sha_of(LOCAL_CUTLASS / "SOURCE") == CUTLASS_SHA:
        shutil.copytree(LOCAL_CUTLASS / "include", dest / "csrc" / "cutlass" / "include", symlinks=True)
    else:
        fetch_subset("NVIDIA/cutlass", CUTLASS_SHA, ["include"], dest / "csrc" / "cutlass")
    (dest / "csrc" / "cutlass" / "SOURCE").write_text(f"github.com/NVIDIA/cutlass {CUTLASS_SHA} (include/ only)\n")
    shutil.copy2(STUB, dest / STUB.name)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """corpus/build.py's fa3_targets flags (hopper/setup.py + torch CUDAExtension defaults) on the
    two-kernel stub, from the stage, relative paths, fixed output name."""
    from corpus.build_bugs import heavy
    cmd = ["nvcc", f"-arch={arch}", "-ptx", "-O3", "-std=c++17", "-lineinfo",
           "--use_fast_math", "--expt-relaxed-constexpr", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
           "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG",
           "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
           "-D__CUDA_NO_BFLOAT16_CONVERSIONS__", "-D__CUDA_NO_HALF2_OPERATORS__",
           "-Ihopper", "-Icsrc/cutlass/include", "-o", f"fa3.{arch}.ptx", STUB.name]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / f"fa3.{arch}.ptx", out)
    return cmd
