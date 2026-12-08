"""A4: CUTLASS #3721, the SM90 cp.async + GMMA mainloop has no proxy fence (development bug).

The KernelCpAsyncWarpSpecialized mainloop (include/cutlass/gemm/collective/
sm90_mma_multistage_gmma_ss_warpspecialized.hpp) fills shared memory with non-bulk cp.async, and
with clear() zero-fill stores for the residue K tile, publishes each stage with
producer_commit(cpasync_barrier_arrive), and the consumer's wgmma reads it after consumer_wait with
no fence.proxy.async. Open PR #3724 adds fence_view_async_shared() after each consumer_wait (the
ss and the rs collective; example 52 instantiates only ss). Built from example 52 (the corpus's
cutlass_ex52 target). Note: corpus/bugs/notes/a4_cutlass_3721.md.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

from corpus.bugs._schema import Bug, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOCAL_CUTLASS = ROOT / "third_party" / "cutlass"          # a v4.9.0 checkout (corpus/build.py)
SHA = "0383f97e16189dd5872503395e2f9be7dcf26c3f"           # v4.9.0
SUBSET = ["include", "tools/util/include", "examples/common", "examples/52_hopper_gather_scatter_fusion"]
EX52 = "examples/52_hopper_gather_scatter_fusion"

C52 = "cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp"
VERSIONS = ("before", "after")
# cute::gemm (wgmma.mma_async): the first k tile and the mainloop; :443/:447 (the K_PIPE_MMAS > 1
# prologue loop) is empty in ex52 (K_PIPE_MMAS = 1) but kept for other instantiations.
WGMMA = {"before": Matcher(ops=("wgmma.mma_async",), locs=(Loc(C52, (421, 443, 467)),)),
         "after": Matcher(ops=("wgmma.mma_async",), locs=(Loc(C52, (423, 447, 473)),))}
# producer_commit(smem_pipe_write, cpasync_barrier_arrive): cp.async.mbarrier.arrive + mbarrier.arrive
COMMIT = Matcher(ops=("cp.async.mbarrier.arrive", "mbarrier.arrive"), locs=(Loc(C52, (291, 310)),))

BUG = Bug(
    id="a4_cutlass_3721",
    title="CUTLASS #3721: SM90 cp.async + GMMA mainloop, no fence between cp.async/clear() writes and wgmma",
    tier="A",
    split="dev",
    kind="kernel",
    lang="CUTLASS C++",
    links=(
        "https://github.com/NVIDIA/cutlass/issues/3721",
        "https://github.com/NVIDIA/cutlass/pull/3724",
    ),
    shape="RAW cp.async (mbarrier completion) and clear() st -> producer_commit(cpasync_barrier_arrive) "
          "-> consumer_wait -> wgmma, no fence",
    archs=("sm_90a",),
    versions=(
        Version("before", "upstream", "bug", repo="NVIDIA/cutlass", sha=SHA,
                note="v4.9.0; the collective is unchanged since v4.4.0 (issue text). fetch() copies "
                     "include/, tools/util/include/, examples/common/ and examples/52/ from the "
                     "third_party/cutlass checkout when it is at this sha, else from codeload"),
        Version("after", "patch", "open-pr", base="before", patch="a4_cutlass_3721_pr3724.patch",
                note="synthetic: PR #3724 head a118ce62e84ddc49ce24cbc5a35f2857b2b71ecc (one commit, open) "
                     "applied to v4.9.0: fence_view_async_shared() after each consumer_wait in the ss "
                     "collective (:413, :440, :466) and the rs collective (not instantiated by ex52)"),
    ),
    sites=(
        Site(
            name="cpasync_wgmma",
            source={v: Matcher(ops=("cp.async.mbarrier.arrive",), locs=(Loc(C52, (291, 310)),)) for v in VERSIONS},
            sink=WGMMA,
            release={v: COMMIT for v in VERSIONS},
            entry="MainloopSm90CpAsyncGmmaWarpSpecialized",
            expected_class="tier1",
            note="cp.async copies (:271/:281/:305/:306) completing through cp.async.mbarrier.arrive "
                 "(:291/:310; the checker's cpasync_mbar source sits on that instruction) -> consumer "
                 "try_wait/wait (:410/:411, :459/:460) -> wgmma (:421, :467). Strict reports it "
                 "'unfixable' whatever the fences (target = the wgmma)",
        ),
        Site(
            name="zfill_wgmma",
            source={v: Matcher(ops=("st.",), locs=(Loc(C52, (274, 284)),)) for v in VERSIONS},
            sink=WGMMA,
            release={v: COMMIT for v in VERSIONS},
            entry="MainloopSm90CpAsyncGmmaWarpSpecialized",
            expected_class="tier1",
            note="clear(tAsA/tBsB) residue-K zero fill (generic st.u16 via cute/algorithm/fill.hpp:73, "
                 ":274/:284) -> producer_commit :291 (Strict handoff target: the cp.async.mbarrier.arrive) "
                 "-> consumer wait -> wgmma",
        ),
    ),
    predicted={
        "cpasync_wgmma": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
        },
        "zfill_wgmma": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
        },
    },
    changed=(),
    fix_satisfies={"after": ("relaxed", "issuer")},
    status="built",
    upstream_failure="none: the issue says it was not run on hardware; the CPSC 521 probes (mpa_ca, and "
                     "mbar_ref_st through this cp.async.mbarrier.arrive hand-off) never showed a stale read",
    note="development bug: P3 flagged 6 of ex52's 15 entries (checker-triage.md A9 zero-fill, known-issue; "
         "A10 cp.async, model-only)",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The CUTLASS subset ex52 needs, at the version's sha."""
    head = subprocess.run(["git", "-C", str(LOCAL_CUTLASS), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head == version.sha:
        for p in SUBSET:
            shutil.copytree(LOCAL_CUTLASS / p, dest / p, symlinks=True)
    else:
        from corpus.build_bugs import fetch_subset
        fetch_subset(version.repo, version.sha, SUBSET, dest)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """corpus/build.py's cutlass_ex52 command (BASE_FLAGS + CUTLASS_FLAGS + -I<example dir>), with
    stage-relative paths and a fixed output name."""
    from corpus.build_bugs import heavy
    cmd = ["nvcc", f"-arch={arch}", "-ptx", "-O3", "-std=c++17", "-lineinfo",
           "--expt-relaxed-constexpr", "-DNDEBUG", "-Iinclude", "-Itools/util/include", "-Iexamples/common",
           f"-I{EX52}", "-o", f"ex52.{arch}.ptx", f"{EX52}/52_hopper_gather_scatter_fusion.cu"]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / f"ex52.{arch}.ptx", out)
    return cmd
