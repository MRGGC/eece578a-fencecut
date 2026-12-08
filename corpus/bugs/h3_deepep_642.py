"""H3: DeepEP PR #642, the low-latency combine receive's WAR proxy fence (held-out).

`csrc/kernels/legacy/internode_ll.cu`, kernel `combine<kUseLogFMT, kHidden, 11, 4>`, receive phase
(`LOW_LATENCY_COMBINE_RECV`). The reduction (decode) warps read `tma_ld_buffers[stage]` with generic
loads (`decode_and_accumulate`), then one lane arrives on `empty_barriers[stage]`; the TMA-load warp
waits on that barrier and refills the same stage with `cp.async.bulk.shared::cluster.global`
(`tma_load_1d`). Nothing orders the generic reads before the async-proxy write: WAR.

Versions:
  before       723716f, no fence;
  after        d4f41e4 (merged squash): `fence_view_async_shared()` in every reading lane before the
               arrive (reader-side = writer-side in the MT sense): Relaxed and Strict, not Issuer;
  after_first  the PR's first commit 1185547 as a patch of before: the fence in the TMA-load warp's
               elected lane between the mbarrier wait and the TMA load (issuer-side): Relaxed and
               Issuer, not Strict.

Build: the file includes NVSHMEM (`nvshmem.h`, the IBGDA device headers, which include rdma-core's
`infiniband/mlx5dv.h`); fetch() adds the headers of the `nvidia-nvshmem-cu13` wheel (download only) and
rdma-core's public headers to the source tree, then `nvcc -ptx -rdc=true` with DeepEP's flags. Note: corpus/bugs/notes/h3_deepep_642.md. Model: tests/bugmodels/h3_deepep_642.<version>.ptx.
"""
from __future__ import annotations

import hashlib
import pathlib
import shutil
import subprocess
import tempfile
import zipfile

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

REPO = "deepseek-ai/DeepEP"
SHA_BEFORE = "723716fc11ee44cbd87035fe9c3a360feca33528"     # parent of the merge
SHA_AFTER = "d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb"      # PR #642 squash-merged 2026-05-26
CU = "csrc/kernels/legacy/internode_ll.cu"
FETCH_PATHS = ["csrc/kernels/legacy", "deep_ep/include"]   # the .cu, its local headers, deep_ep/common
VERSIONS = ("before", "after", "after_first")

# NVSHMEM headers: the last nvidia-nvshmem-cu13 wheel before the PR (3.6.5, 2026-03-24; DeepEP
# needs >= 3.3.9). Only nvidia/nvshmem/include/ is kept.
NVSHMEM_WHEEL = ("https://files.pythonhosted.org/packages/5d/7b/2ab033584a3339552472ac8d79543c503a0e06dd0d082448b06697e7f716/"
                 "nvidia_nvshmem_cu13-3.6.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
NVSHMEM_SHA256 = "4001aabc72ead32ecc3c9add3c6781befcb71adcbe286d7f5956042e68668c70"
NVSHMEM_PREFIX = "nvidia/nvshmem/include/"

# NVSHMEM's IBGDA headers (and DeepEP's ibgda_device.cuh) include <infiniband/mlx5dv.h> from rdma-core,
# which the wheel does not ship. rdma-core v63.0 (2026-05-06, the last release before the PR): its
# public headers, laid out as `make install` does (infiniband/ and rdma/).
RDMA_REPO = "linux-rdma/rdma-core"
RDMA_SHA = "9589cf6f99cae820036920b325d43e56f092e554"       # tag v63.0
RDMA_HEADERS = {   # tarball path -> installed path under rdma-core/include
    "providers/mlx5/mlx5dv.h": "infiniband/mlx5dv.h",
    "providers/mlx5/mlx5_api.h": "infiniband/mlx5_api.h",
    "libibverbs/verbs.h": "infiniband/verbs.h",
    "libibverbs/verbs_api.h": "infiniband/verbs_api.h",
    "libibverbs/tm_types.h": "infiniband/tm_types.h",
    "kernel-headers/rdma/ib_user_ioctl_verbs.h": "infiniband/ib_user_ioctl_verbs.h",
    "kernel-headers/rdma/mlx5_user_ioctl_verbs.h": "infiniband/mlx5_user_ioctl_verbs.h",
    "kernel-headers/rdma": "rdma",                          # every kernel ABI header
}

PATH = "kernels/legacy/internode_ll.cu"                     # the .loc path suffix
UTILS = "kernels/legacy/utils.cuh"

# Lines per version. The merged fix replaces the blank line 1116 (no shift in the .cu); the first
# commit inserts one line at 1063, so lines >= 1063 move down by one in after_first. Inside
# decode_and_accumulate (:673-712) nothing moves.
DECODE_READS = (689, 692, 693, 695, 707)                     # ld_buffer[..] in decode_and_accumulate
LINES = {
    "tma_load": {"before": (1063, 1064), "after": (1063, 1064), "after_first": (1064, 1065)},
    "arrive": {"before": (1118,), "after": (1118,), "after_first": (1119,)},
    # the producer's own shared accesses before its TMA load (LogFMT instantiations only):
    # logfmt_check_amaxmin's st.shared (:660/:661/:668, inlined at :1049) and the cast_info read :1059
    "producer_st": {v: (660, 661, 668) for v in VERSIONS},
    "producer_ld": {"before": (1059,), "after": (1059,), "after_first": (1059,)},
    # the send phase's LogFMT stores into the send TMA buffer and the meta buffer (logfmt_encode)
    "send_st": {v: (599, 625, 626, 627, 628, 629, 630) for v in VERSIONS},
}

LD = ("ld.shared",)
ST = ("st.shared",)
TMA_LOAD = ("cp.async.bulk.shared::cluster.global",)
ARRIVE = ("mbarrier.arrive.shared",)                        # not .expect_tx: excluded by the line


def at(path: str, lines) -> tuple[Loc, ...]:
    return (Loc(path, tuple(lines)),)


def per_version(ops, key: str) -> dict[str, Matcher]:
    return {v: Matcher(ops=ops, locs=at(PATH, LINES[key][v])) for v in VERSIONS}


def one(ops, key: str, v: str) -> Matcher:
    return Matcher(ops=ops, locs=at(PATH, LINES[key][v]))


DECODE = Matcher(ops=LD, locs=at(PATH, DECODE_READS))
# the send phase's TMA loads (the tma_load_and_arrive lambda :826-829, called at :857 and :869)
SEND_LOAD = Matcher(ops=TMA_LOAD, locs=at(PATH, (827,)))
PRODUCER_LD = Matcher(ops=LD, locs=at(PATH, (1059,)))       # unshifted: before-version matchers
PRODUCER_AND_SEND_ST = Matcher(ops=ST, locs=at(PATH, LINES["producer_st"]["before"] + LINES["send_st"]["before"]))

BUG = Bug(
    id="h3_deepep_642",
    title="DeepEP #642: LL combine receive, generic reads of the TMA buffer before its TMA reload (WAR)",
    tier="A",
    split="held-out",
    kind="kernel",
    lang="CUDA C++",
    links=(
        "https://github.com/deepseek-ai/DeepEP/pull/642",
        "https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb",
        "https://github.com/deepseek-ai/DeepEP/commit/1185547946bd549d804f8329442785c1976a93c8",
        "https://github.com/deepseek-ai/DeepEP/issues/621",
    ),
    shape="WAR ld.shared (decode warps) -> mbarrier.arrive(empty) -> [TMA-load warp] mbarrier wait -> "
          "cp.async.bulk.shared::cluster.global (missing fence)",
    archs=("sm_90a", "sm_100a"),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=SHA_BEFORE,
                note="parent of the merge: no fence between the decode reads and the TMA reload"),
        Version("after", "upstream", "merged", repo=REPO, sha=SHA_AFTER,
                note="PR #642 squash-merged: fence_view_async_shared() (:1116) in every reduction lane "
                     "before mbarrier_arrive(empty_barriers[stage]) (:1118)"),
        Version("after_first", "patch", "first-commit", base="before", patch="h3_deepep_642_first_commit.patch",
                note="synthetic: the PR's first commit 1185547 (2026-05-24): fence_view_async_shared() (:1063) "
                     "in the TMA-load warp's elected lane, after mbarrier_wait(empty) and before tma_load_1d; "
                     "replaced by the second commit 0cf14f2 ('Move fence before mbarrier_arrive')"),
    ),
    sites=(
        Site(
            name="combine_recv_war",
            source={v: DECODE for v in VERSIONS},
            sink=per_version(TMA_LOAD, "tma_load"),
            release=per_version(ARRIVE, "arrive"),
            entry="combine",
            expected_class="tier1",
            note="decode_and_accumulate's ld.shared of tma_ld_buffers[stage] (reduction warps, inlined at "
                 ":1098/:1108) -> elected lane mbarrier.arrive(empty_barriers[stage]) :1118 -> TMA-load warp: "
                 "mbarrier wait(empty) :1045 -> elected lane cp.async.bulk.shared::cluster.global into the same "
                 "stage :1063",
        ),
    ),
    predicted={
        "combine_recv_war": {
            "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
            "after_first": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
        },
    },
    changed=(
        # ---- merged (after): the fence covers every read of the reduction warps
        Change("relaxed", "disappears", "after", target=one(TMA_LOAD, "tma_load", "before"), source=DECODE,
               note="the site (also the Relaxed cells)"),
        Change("strict", "disappears", "after", target=one(ARRIVE, "arrive", "before"), source=DECODE,
               note="the site's handoff (decode reads, cast_info :1092 and log_amax/amin :1102/:1103 -> arrive :1118)"),
        Change("relaxed", "disappears", "after", target=SEND_LOAD, source=DECODE,
               note="hub artifact: the receive-phase reads reached the send phase's TMA loads (which run earlier) "
                    "through arrive(empty) -> mbar wildcard hub -> wait(full) :875; now fenced before the arrive"),
        Change("relaxed", "appears", "after", target=SEND_LOAD, source=PRODUCER_LD,
               note="source-set churn, not a new route: the same send-load finding keeps only the producer's "
                    "cast_info read :1059 once the decode reads drop out of its merged source set"),
        # ---- first commit (after_first): one fence just before the receive TMA load, in the issuing lane
        Change("relaxed", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"), source=DECODE,
               note="the site (also the Relaxed cells)"),
        Change("issuer", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"), source=DECODE,
               note="the site: every issuer finding on the receive load (via the empty wait :1045, the warp syncs, "
                    "the named barrier :1029, the grid sync :976, ...) disappears"),
        Change("relaxed", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"), source=PRODUCER_LD,
               note="the producer's own cast_info read :1059 (and the send phase's ld.shared :580) before its TMA load, "
                    "program order in one lane; LogFMT instantiations only; disjoint buffers (may-alias tag)"),
        Change("relaxed", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"),
               source=PRODUCER_AND_SEND_ST,
               note="logfmt_check_amaxmin's st.shared :660/:661/:668 (other producer lanes, through __syncwarp :669) "
                    "and the send phase's LogFMT stores :599/:625-630 (program order); LogFMT only; disjoint buffers"),
        Change("issuer", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"),
               source=PRODUCER_AND_SEND_ST,
               note="the issuer and same-thread findings of the same stores"),
        Change("issuer", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"), source=PRODUCER_LD,
               note="same-thread (the cast_info read :1059 -> TMA load)"),
        Change("strict", "disappears", "after_first", target=Matcher(ops=("mbarrier.arrive.expect_tx",),
                                                                    locs=at(PATH, (1065,))),
               source=PRODUCER_LD,
               note="handoff of the producer's read :1059 to its own arrive.expect_tx :1065: the fence now sits between"),
        Change("strict", "disappears", "after_first", target=one(TMA_LOAD, "tma_load", "before"), source=PRODUCER_LD,
               note="same-thread (:1059 -> TMA load)"),
        Change("relaxed", "disappears", "after_first", target=SEND_LOAD, source=PRODUCER_LD,
               note="source-set churn on the send-load hub artifact: :1059 is now fenced before every release"),
        Change("relaxed", "appears", "after_first", target=SEND_LOAD, source=DECODE,
               note="the same send-load hub artifact with only the decode reads left in its source set"),
    ),
    fix_satisfies={"after": ("relaxed", "strict"), "after_first": ("relaxed", "issuer")},
    status="noted",
    status_note="note and models done 2026-12-06 (agent C1, about 3.5 h); build() written, not run (held-out)",
    upstream_failure="issue #621 (2026-05-06, closed 2026-05-26 by a maintainer: 'Fixed in #642'): one GB200 NVL72 "
                     "node, 4 GPUs, LL combine, topk=2, only rank 0 has tokens: T=256 correct 1024/1024, T=1024 "
                     "correct 229/1024; a topk=8, H=7168 repro gave 74/1024 correct rows. The reporter's two fixes "
                     "(replace the TMA load of rdma_recv_x by __ldg copies, or `fence.proxy.async` before tma_load_1d, "
                     "i.e. issuer-side like the first commit) both made the first test pass. Not established: that "
                     "the merged reader-side fence fixes it (no one reports a rerun), the combine precision "
                     "(LogFMT or BF16), or any failure on H100/H800",
    note="the 16 combine instantiations (LogFMT x 8 hidden sizes) share one entry substring; the model is the "
         "LogFMT one. The merged fix leaves Relaxed kernel-level findings on the receive load from the producer's "
         "own LogFMT accesses (disjoint buffers, may-alias), so only the BF16 instantiations can become Relaxed-clean",
)


def _nvshmem_include() -> pathlib.Path:
    """The NVSHMEM include tree, cached once in third_party/bugs/h3_deepep_642/nvshmem/include
    (wheel downloaded, sha256-checked, only its include/ members extracted, wheel deleted)."""
    from corpus.build_bugs import THIRD, UA
    cache = THIRD / BUG.id / "nvshmem"
    inc = cache / "include"
    if (cache / "WHEEL_SHA256").exists() and (cache / "WHEEL_SHA256").read_text().strip() == NVSHMEM_SHA256:
        return inc
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        whl = pathlib.Path(tmp) / "nvshmem.whl"
        res = subprocess.run(["curl", "-sfL", "-A", UA, "-o", str(whl), NVSHMEM_WHEEL])
        if res.returncode != 0:
            raise RuntimeError("NVSHMEM wheel download failed")
        h = hashlib.sha256()
        with open(whl, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != NVSHMEM_SHA256:
            raise RuntimeError(f"NVSHMEM wheel sha256 {h.hexdigest()} != {NVSHMEM_SHA256}")
        if inc.exists():
            shutil.rmtree(inc)
        with zipfile.ZipFile(whl) as zf:
            for name in zf.namelist():
                if not name.startswith(NVSHMEM_PREFIX) or name.endswith("/"):
                    continue
                rel = pathlib.PurePosixPath(name[len(NVSHMEM_PREFIX):])
                if rel.is_absolute() or ".." in rel.parts:
                    raise RuntimeError(f"unsafe member {name}")
                out = inc / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    (cache / "WHEEL_SHA256").write_text(NVSHMEM_SHA256 + "\n")
    (cache / "SOURCE").write_text(f"{NVSHMEM_WHEEL}\nsha256 {NVSHMEM_SHA256}\n")
    return inc


def _rdma_include() -> pathlib.Path:
    """rdma-core's public headers, cached once in third_party/bugs/h3_deepep_642/rdma-core/include."""
    from corpus.build_bugs import THIRD, fetch_subset
    cache = THIRD / BUG.id / "rdma-core"
    inc = cache / "include"
    if (cache / "SOURCE").exists() and RDMA_SHA in (cache / "SOURCE").read_text():
        return inc
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tree = pathlib.Path(tmp)
        fetch_subset(RDMA_REPO, RDMA_SHA, list(RDMA_HEADERS), tree)
        if inc.exists():
            shutil.rmtree(inc)
        for src, dst in RDMA_HEADERS.items():
            (inc / dst).parent.mkdir(parents=True, exist_ok=True)
            if (tree / src).is_dir():
                shutil.copytree(tree / src, inc / dst, dirs_exist_ok=True)
            else:
                shutil.copy2(tree / src, inc / dst)
    (cache / "SOURCE").write_text(f"github.com/{RDMA_REPO} {RDMA_SHA} (v63.0)\n")
    return inc


def fetch(version: Version, dest: pathlib.Path) -> None:
    """DeepEP's legacy kernels and deep_ep/include at the sha (codeload tarball subset), plus the
    NVSHMEM and rdma-core headers copied to dest/nvshmem/include and dest/rdma-core/include (the same
    stage-relative paths in every version)."""
    from corpus.build_bugs import fetch_subset
    fetch_subset(version.repo, version.sha, FETCH_PATHS, dest)
    shutil.copytree(_nvshmem_include(), dest / "nvshmem" / "include")
    shutil.copytree(_rdma_include(), dest / "rdma-core" / "include")


NVCC_FLAGS = [
    # DeepEP setup.py (parent commit): nvcc_flags + the CUDA 12 branch + the default
    # DISABLE_AGGRESSIVE_PTX_INSTRS; torch's CUDAExtension adds -std=c++17, --expt-relaxed-constexpr
    # and the __CUDA_NO_HALF* defines (which compiled.cuh undefines again)
    "-O3", "--extended-lambda", "--diag-suppress=128,2417", "-rdc=true", "-DDISABLE_AGGRESSIVE_PTX_INSTRS",
    "-std=c++17", "--expt-relaxed-constexpr",
    "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__", "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
]


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """nvcc -ptx -rdc=true of internode_ll.cu (16 combine instantiations, plus dispatch and the
    small kernels), from the stage, includes stage-relative, to a fixed stage-relative name."""
    from corpus.build_bugs import heavy
    ptx = f"h3.{arch}.ptx"
    cmd = ["nvcc", "-ptx", f"-arch={arch}", *NVCC_FLAGS, "-lineinfo",
           "-Ideep_ep/include", "-Invshmem/include", "-Irdma-core/include", "-o", ptx, CU]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / ptx, out)
    return cmd
