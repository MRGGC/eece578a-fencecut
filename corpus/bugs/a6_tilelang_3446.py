"""A6: TileLang #3446, the FlashAttention epilogue's issuer-only proxy fence (development bug).

TileLang 0.1.16's InjectFenceProxy puts `fence.proxy.async` in the elected thread, after the shared
barrier that follows the `stmatrix` writes of O_shared, then that thread issues the TMA store.
Correct under M* (Relaxed) and MI (Issuer), not under MT (Strict). Open PR #3462 moves the fence:
commit 1 (4d467bb) hoists it out of the leader branch (still after the barrier); commits 2-6 put
it before the barrier in every thread. Both afters are synthetic patches of the generated .cu.
Note: corpus/bugs/notes/a6_tilelang_3446.md. Model: tests/bugmodels/a6_tilelang_3446.<version>.ptx.
"""
from __future__ import annotations

import os
import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[2]
GENERATED = ROOT / "corpus" / "out" / "tilelang"           # tilelang_gen.py's 0.1.16 output
VENV_TL = ROOT / "third_party" / "venvs" / "tilelang-0.1.16" / "lib" / "python3.12" / "site-packages" / "tilelang"
TL_SHA = "640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1"     # tag v0.1.16 (git ls-remote, lightweight tag)

# User lines of the generated .cu, per arch (the same code; sm_100a lowers the GEMMs to mma.sync).
STMATRIX = (Loc("fa_fwd.sm_90a.cu", (233,)), Loc("fa_fwd.sm_100a.cu", (220,)))
TMA_STORE = (Loc("fa_fwd.sm_90a.cu", (238,)), Loc("fa_fwd.sm_100a.cu", (225,)))
BARRIER = {   # the second tl::__sync_thread_partial(3, 128) (bar.sync 3, 128), the writers' hand-off
    "before": (Loc("fa_fwd.sm_90a.cu", (235,)), Loc("fa_fwd.sm_100a.cu", (222,))),
    "after_final": (Loc("fa_fwd.sm_90a.cu", (236,)), Loc("fa_fwd.sm_100a.cu", (223,))),
    "after_first": (Loc("fa_fwd.sm_90a.cu", (235,)), Loc("fa_fwd.sm_100a.cu", (222,))),
}
VERSIONS = ("before", "after_final", "after_first")

BUG = Bug(
    id="a6_tilelang_3446",
    title="TileLang #3446: FlashAttention epilogue fence in the elected thread after the barrier (MT-only)",
    tier="A",
    split="dev",
    kind="kernel",
    lang="TileLang",
    links=(
        "https://github.com/tile-ai/tilelang/issues/3446",
        "https://github.com/tile-ai/tilelang/pull/3462",
        "https://github.com/tile-ai/tilelang/commit/4d467bb85161cd1d1047d4748715ec05a99a6014",
        "https://github.com/tile-ai/tilelang/commit/ce8e4bdf51bef782b037f7cdf388f5d56b8523ea",
    ),
    shape="RAW stmatrix -> bar.sync 3,128 -> [elected] fence -> TMA store (misplaced: issuer-side fence)",
    archs=("sm_90a", "sm_100a"),
    versions=(
        Version("before", "upstream", "bug", repo="tile-ai/tilelang", sha=TL_SHA,
                compiler="tilelang==0.1.16",
                note="the CUDA TileLang 0.1.16 generates for examples/flash_attention/example_mha_fwd_bhsd.py "
                     "(default config, corpus/tilelang_gen.py variant fa_fwd): corpus/out/tilelang/"
                     "fa_fwd.{sm_90a,sm_100a}.cu, copied by fetch(); the sha is the v0.1.16 tag (provenance only, "
                     "nothing is downloaded)"),
        Version("after_final", "patch", "open-pr", base="before", patch="a6_tilelang_3446_after_final.patch",
                note="synthetic: PR #3462 head (commits 2-6, 52e3418..ce8e4bd) emulated on the generated .cu: "
                     "tl::fence_proxy_async() before the shared barrier, in every consumer thread, none in the "
                     "leader branch (the PR's test_tma_store_fence_is_hoisted_before_shared_barrier)"),
        Version("after_first", "patch", "first-commit", base="before", patch="a6_tilelang_3446_after_first.patch",
                note="synthetic: PR #3462 commit 1 (4d467bb) emulated on the generated .cu: the fence hoisted "
                     "out of the leader branch, after the barrier, in every consumer thread "
                     "(test_tma_store_fence_is_hoisted_out_of_leader_branch)"),
    ),
    sites=(
        Site(
            name="epilogue_O",
            source={v: Matcher(ops=("stmatrix",), locs=STMATRIX) for v in VERSIONS},
            sink={v: Matcher(ops=("cp.async.bulk.global.shared",), locs=TMA_STORE) for v in VERSIONS},
            release={v: Matcher(ops=("bar.sync",), locs=BARRIER[v]) for v in VERSIONS},
            entry="main_kernel",
            expected_class="strict-only",
            note="stmatrix O_shared (every consumer thread) -> bar.sync 3,128 -> elected thread: "
                 "fence (before only) -> cp.async.bulk.global.shared::cta (TMA store of O)",
        ),
    ),
    predicted={
        "epilogue_O": {
            "before": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
            "after_final": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
            "after_first": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
        },
    },
    changed=(),
    fix_satisfies={"after_final": ("relaxed", "strict"), "after_first": ("relaxed", "issuer")},
    violates=("strict", "defensive"),    # the elected thread fences after the barrier: M*- and MI-correct
    status="built",
    status_note="",
    upstream_failure="none from this placement: #3446 reports 0 stale in 56-79 million CTA runs of the "
                     "issuer-side placement; its 10.7% stale figure is a separate no-fence stmatrix litmus test "
                     "(CPSC 521 handoff, TileLang row)",
    note="development bug: P3 measured fa_fwd.sm_90a as Relaxed clean, Strict 1 finding, Issuer clean "
         "(results/bughunt.md, checker-triage.md B1)",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The generated .cu of both archs (TileLang 0.1.16 output, already in the corpus)."""
    for arch in BUG.archs:
        src = GENERATED / f"fa_fwd.{arch}.cu"
        if not src.exists():
            raise RuntimeError(f"{src} missing: run corpus/tilelang_gen.py in the tilelang-0.1.16 venv")
        shutil.copy2(src, dest / src.name)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """nvcc as TileLang's JIT (corpus/tilelang_gen.py nvcc_command), from the stage, include paths
    relative to it, output to a fixed stage-relative name (so every version runs the same command)."""
    from corpus.build_bugs import heavy
    rel = lambda p: os.path.relpath(p, stage)  # noqa: E731
    ptx = f"fa_fwd.{arch}.ptx"
    cmd = ["nvcc", "-ptx", "-std=c++20", "-w", "-Xcudafe", "--diag_suppress=177", "-lineinfo",
           f"-arch={arch}", "--use_fast_math", f"-I{rel(VENV_TL / '3rdparty' / 'cutlass' / 'include')}",
           f"-I{rel(VENV_TL / 'src')}", "-o", ptx, f"fa_fwd.{arch}.cu"]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / ptx, out)
    return cmd
