"""B4: TileLang PR #1850, cp.async classed as an async-proxy operation by InjectFenceProxy, so the
generic cp.async writes that feed a wgmma got no effective fence. A compiler bug: the user kernel
(upstream examples/gemm/example_gemm.py at v0.1.8, unchanged in v0.1.9) is the same before and
after; TileLang 0.1.8 has the bug, 0.1.9 is the first release with the fix. To get cp.async the
build disables TMA lowering and warp specialization (pass configs), and sets TILELANG_USE_GEMM_V1=1,
the only setting under which 0.1.8 shows the bug (0.1.9 has no gemm v1 and ignores it). Note:
corpus/bugs/notes/b4_tilelang_1850.md.
"""
from __future__ import annotations

import json
import os
import pathlib

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
GEN = ROOT / "corpus" / "tilelang_gen.py"
REPO = "tile-ai/tilelang"
V018 = "41b25527cd672434f88eeea7e056d8d7c0d4faa4"     # v0.1.8
EXAMPLE = "examples/gemm/example_gemm.py"
CU = "gemm.sm_90a.cu"                                  # the generated CUDA, in the stage directory
CONFIG = {"M": 1024, "N": 1024, "K": 1024, "block_M": 128, "block_N": 128, "block_K": 32}
PASS_CONFIG = {"tl.disable_tma_lower": True, "tl.disable_warp_specialized": True}
ENV = {"TILELANG_USE_GEMM_V1": "1"}

# Lines of the generated .cu (they differ: 0.1.8 lowers T.gemm to the tl::gemm_ss template, 0.1.9
# to TileLang's wgmma intrinsics). The main loop's cp.async.wait_group and its gemm.
WAIT = {"before": (51,), "after": (51,)}
GEMM = {"before": (53,), "after": (65,)}
# The two epilogue gemms (stages 30 and 31) and the __syncthreads before them.
EPI_GEMM = {"before": (57, 60), "after": (86, 106)}
EPI_BAR = {"before": (56, 59), "after": (74, 94)}

# Outside the site, every changed item is the epilogue: the generated .cu differs between the
# versions, so the predicate method's user-frame keys (.cu file, line) of the epilogue's findings
# differ too, and each epilogue finding of the before "disappears" while the same finding of the
# after, at its new lines, "appears". Neither version fences the epilogue (note, "Changed set").
_EPI = "line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move"
CHANGED = tuple(
    Change(reading, direction, "after",
           target=Matcher(ops=ops, locs=(Loc(CU, lines[v]),)), note=_EPI)
    for reading, ops, lines in (("relaxed", ("wgmma.mma_async",), EPI_GEMM),
                                ("strict", ("bar.sync", "barrier.sync"), EPI_BAR),
                                ("issuer", ("wgmma.mma_async",), EPI_GEMM))
    for direction, v in (("disappears", "before"), ("appears", "after"))
)

SITE = Site(
    name="cpasync_to_wgmma_mainloop",
    source={v: Matcher(ops=("cp.async.wait_group",), locs=(Loc(CU, WAIT[v]),)) for v in WAIT},
    sink={v: Matcher(ops=("wgmma.mma_async",), locs=(Loc(CU, GEMM[v]),)) for v in GEMM},
    release={v: Matcher(ops=("bar.sync", "barrier.sync")) for v in WAIT},
    entry=None,
    expected_class="tier1",
    note="RAW: every thread's cp.async into the A/B ring, completed at its cp.async.wait_group 2 "
         "(the checker's source is the wait), bar.sync (__syncthreads), then the warpgroup's wgmma "
         "on that stage, in the main loop",
)

BUG = Bug(
    id="b4_tilelang_1850",
    title="TileLang #1850: cp.async treated as async proxy, no effective fence before wgmma",
    tier="B",
    split="held-out",
    kind="compiler",
    lang="TileLang",
    links=("https://github.com/tile-ai/tilelang/pull/1850",
           "https://github.com/tile-ai/tilelang/commit/a60d619b3d4b7aee13f4f28427727ec5d0bec4dd"),
    shape="RAW cp.async (completed at cp.async.wait_group) -> wgmma.mma_async, pipelined GEMM without TMA",
    archs=("sm_90a",),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=V018, compiler="tilelang==0.1.8",
                note="v0.1.8 tag; user kernel examples/gemm/example_gemm.py:matmul at that tag"),
        Version("after", "compiler", "merged", base="before", compiler="tilelang==0.1.9",
                note="v0.1.9 (441c3b06acb23b09d68639532d3a21f427370ced), first release with PR #1850; "
                     "it also contains the state-based rewrite of InjectFenceProxy"),
    ),
    sites=(SITE,),
    predicted={SITE.name: {
        "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
        "after": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
    }},
    changed=CHANGED,
    fix_satisfies={"after": ("relaxed", "issuer")},
    provenance="probe-checked",
    status="noted",
    upstream_failure="",
    note="Probe-checked: 0.1.8's only fence sits between cp.async.commit_group and "
         "cp.async.wait_group (before the copies complete) and the epilogue has none; 0.1.9 puts one "
         "after the bar.sync before the main loop's wgmma, none in the epilogue. With the default "
         "gemm v2 lowering 0.1.8 already fences every wgmma (see the note).",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The upstream example at v0.1.8 (one file, raw.githubusercontent.com)."""
    from corpus.build_bugs import fetch_file
    fetch_file(version.repo, version.sha, EXAMPLE, dest)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Lower `matmul` with the version's TileLang (its own venv) to stage/<CU>, then nvcc -ptx."""
    from corpus.build_bugs import heavy
    tl = version.compiler.split("==")[1]
    python = ROOT / "third_party" / "venvs" / f"tilelang-{tl}" / "bin" / "python"
    gen = [str(python), str(GEN), "--bug", EXAMPLE, "matmul", "--arch", arch, "--cu", CU,
           "--config", json.dumps(CONFIG), "--pass-config", json.dumps(PASS_CONFIG)]
    res = heavy(gen, cwd=stage, env=os.environ | ENV)
    nvcc = json.loads(res.stdout.strip().splitlines()[-1])["nvcc"]
    nvcc = nvcc[:-3] + ["-o", str(out), CU]
    heavy(nvcc, cwd=stage)
    return [*(f"{k}={v}" for k, v in ENV.items()), *gen, "&&", *nvcc]
