"""A1: TileLang #2634, sparse wgmma (`T.gemm_sp`) with no proxy fence after generic stores to its
operand tile. A compiler bug: the user kernel (corpus/src/tilelang_issue2634.py:sparse) is the same
before and after; TileLang 0.1.14 has the bug, 0.1.15 the fix (PR #3139, c9192939, which adds
ptx_wgmma_sp_ss / ptx_wgmma_sp_rs / ptx_tcgen05_mma_blockscaled_ss to IsAsyncIntrinsic in
src/cuda/transform/inject_fence_proxy.cc). Note: corpus/bugs/notes/a1_tilelang_2634.md.
"""
from __future__ import annotations

import json
import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "corpus" / "src" / "tilelang_issue2634.py"
GEN = ROOT / "corpus" / "tilelang_gen.py"
CU = "issue2634_sparse.sm_90a.cu"          # the generated CUDA, in the stage directory
IMPORTS = "from tilelang.cuda.intrinsics.sparse_layout import get_e_factor"

# The generated .cu's lines (the same in 0.1.14 and 0.1.15 up to line 107; 0.1.15 adds the fence
# after warpgroup_arrive at line 108, so the wgmma moves from 112 to 113).
B_STORE = {"before": (85,), "after": (85,)}
WGMMA = {"before": (112,), "after": (113,)}

SITE = Site(
    name="b_s_store_to_wgmma_sp",
    source={v: Matcher(ops=("st.shared",), locs=(Loc(CU, B_STORE[v]),)) for v in ("before", "after")},
    sink={v: Matcher(ops=("wgmma.mma_async.sp",)) for v in ("before", "after")},
    release={v: Matcher(ops=("bar.sync", "barrier.sync")) for v in ("before", "after")},
    entry="main_kernel",
    expected_class="tier1",
    note="RAW: every consumer thread's st.shared into B_s (the `B_s += 3` loop), bar.sync 3,128, "
         "then the warpgroup's wgmma.mma_async.sp reads B_s through its descriptor",
)

BUG = Bug(
    id="a1_tilelang_2634",
    title="TileLang #2634: no fence.proxy.async before sparse wgmma (T.gemm_sp) after generic stores",
    tier="A",
    split="dev",
    kind="compiler",
    lang="TileLang",
    links=("https://github.com/tile-ai/tilelang/issues/2634",
           "https://github.com/tile-ai/tilelang/pull/3139",
           "https://github.com/tile-ai/tilelang/commit/c9192939ceefc0cdf9f72e9ee6284b843c7f855b"),
    shape="RAW st.shared -> wgmma.mma_async.sp (missing fence; compiler pass misses the opcode)",
    archs=("sm_90a",),
    versions=(
        Version("before", "upstream", "bug", repo="tile-ai/tilelang",
                sha="7e3bbf3703e769479757eb7ecec2f2626f3cd0a8", compiler="tilelang==0.1.14",
                note="v0.1.14 tag; user kernel corpus/src/tilelang_issue2634.py:sparse"),
        Version("after", "compiler", "merged", base="before", compiler="tilelang==0.1.15",
                note="v0.1.15 (a35f8ddf45eba16c21211ec8822d56ce5363036f), first release with PR #3139"),
    ),
    sites=(SITE,),
    predicted={SITE.name: {
        "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
        "after": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
    }},
    changed=(
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",)),
               source=Matcher(ops=("ld.shared",)),
               note="WAR: the consumer's generic reads of B_s / E_s, then the producer's TMA reload "
                    "after the empty-barrier hand-off; 0.1.15's fence sits between the reads and "
                    "the arrive"),
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",)),
               source=Matcher(ops=("st.shared",)),
               note="WAW: the consumer's st.shared to B_s (and E_s, which the address analysis "
                    "cannot separate from the TMA tiles), then the TMA reload; fenced in 0.1.15"),
        Change("strict", "disappears", "after",
               target=Matcher(ops=("mbarrier.arrive",)),
               source=Matcher(ops=("ld.shared",)),
               note="the consumer's ld.shared of E_s (E_local, after the last bar.sync) handed off "
                    "by the empty-barrier arrive: 0.1.15's fence now sits between them"),
    ),
    fix_satisfies={"after": ("relaxed", "issuer")},
    status="built",
    upstream_failure="",
    note="The fence 0.1.15 inserts is issuer-side: after the bar.sync 3,128 hand-off, right before "
         "the wgmma (every consumer thread is both a writer and an issuer). So Strict (MT) still "
         "flags the site after the fix.",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The user kernel is ours (corpus/src): the same file for every version."""
    shutil.copy2(SRC, dest / SRC.name)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Lower `sparse` with the version's TileLang (its own venv) to stage/<CU>, then nvcc -ptx."""
    from corpus.build_bugs import heavy
    tl = version.compiler.split("==")[1]
    python = ROOT / "third_party" / "venvs" / f"tilelang-{tl}" / "bin" / "python"
    gen = [str(python), str(GEN), "--bug", SRC.name, "sparse", "--arch", arch, "--cu", CU,
           "--imports", IMPORTS]
    res = heavy(gen, cwd=stage)
    nvcc = json.loads(res.stdout.strip().splitlines()[-1])["nvcc"]
    nvcc = nvcc[:-3] + ["-o", str(out), CU]          # stage-relative input, the driver's output
    heavy(nvcc, cwd=stage)
    return [*gen, "&&", *nvcc]
