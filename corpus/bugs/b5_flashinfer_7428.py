"""B5: FlashInfer #7428, Cake StepFun MoE, the SFB scale-factor loader fills shared memory with
non-bulk cp.async and hands it to the pair's leader CTA, whose tcgen05.cp.cta_group::2 copies it to
tensor memory, with no proxy fence (held-out, out of model: cluster scope).

flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/
cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu, kernel_cake_stepfun_moe_c16c727913eac39c7f25
(extern "C", __cluster_dims__(4,1,1), 640 threads, CTA pairs with cta_group::2). Role load_sfb
(warps 12-15 of every CTA): per K tile, 4 x cp.async.ca.shared::cta.global of 4 bytes into
smem_sfb[stage], commit_group; from the second tile on, cp.async.wait_group 1 then
mbarrier.arrive.release.cta.shared::cluster on (sfb_full[prev] & 0xFEFFFFFF), the barrier of the
pair's even (leader) CTA; after the K loop, wait_group 0 and the same arrive. Role copy_sfab_mma
(warp 18, leader CTA only): waits sfb_full (256 arrivals = both CTAs' loaders),
tcgen05.fence::after_thread_sync, then @elected tcgen05.cp.cta_group::2.32x128b.warpx4 of SFB, which
reads the SFB tile of both CTAs of the pair. The merged fix (6bd679e) adds fence.proxy.async.
shared::cta after each wait_group (writer side, in every loader thread, before the remote arrive).
Note: corpus/bugs/notes/b5_flashinfer_7428.md. Model: tests/bugmodels/b5_flashinfer_7428.<version>.ptx.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version  # noqa: F401

REPO = "flashinfer-ai/flashinfer"
BEFORE_SHA = "05e425835b0abc8ee57852ee1815e67e937f0ccc"    # parent of the merge (commit page)
AFTER_SHA = "6bd679e419be65e18c552edf3c7ab00a613f06d1"     # squash-merge of PR #7428
PKG = "flashinfer/experimental/cake_stepfun_moe"
DIR = f"{PKG}/csrc/cake_stepfun_moe"
FILE = f"{DIR}/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu"
COMMON = f"{DIR}/cake_stepfun_moe_device_common.cuh"
HELPERS_DIR = f"{PKG}/csrc/cake_device_helpers"
ENTRY = "kernel_cake_stepfun_moe_c16c727913eac39c7f25"
VERSIONS = ("before", "after")

# The device-side include closure: the kernel .cu, the shared preamble and its 29 helper headers
# (csrc/cake_device_helpers, reached through csrc, the package's include dir in build.json); the rest
# is the CUDA toolkit. The tvm-ffi binding (.._binding.cu) is host code and is not compiled here.
HELPERS = (
    "cake_approx_exp2_04487d25211b6cf4", "cake_approx_rcp_8010e011dc029034",
    "cake_max_noftz_a41d70352450a2c9", "cake_elect_sync_1ee8cd91025d8932",
    "cake_mbarrier_init_15e581aef85ee586", "cake_mbarrier_wait_c93bf7e39b218733",
    "cake_tcgen05_mma_mxf4nvf4_bs_cta2_cd149db4d7853655", "cake_elect_commit_cg2_multicast_18e7b4ad8e69c467",
    "cake_mbarrier_arrive_71ef360c3ac78eb7", "cake_mbarrier_arrive_expect_tx_54ce59d489f69526",
    "cake_tma_store_4d_fe168f8f1026468a", "cake_tcgen05_mma_f16_03fde8c1cbf058c8",
    "cake_incr_smem_desc_lo_4429b045244f74bc", "cake_elect_commit_8131fdc67daf4d23",
    "cake_elect_commit2_a7bb30f940121974", "cake_tma_4d_gmem2smem_5a3b7d28a4d0b342",
    "cake_make_warp_uniform_26e432f3ff129648", "cake_mbarrier_wait_cluster_hint_bdb29a0e36dedbee",
    "cake_mma_ss_step_cg2_1d025b1d3d5cdb77", "cake_tcgen05_mma_mxf4nvf4_bs_82eb5079722601c2",
    "cake_tma_3d_gmem2smem_7df1e07811f83fc6", "cake_tcgen05_mma_mxf8_bs_elect_d8b2d8543ae3e577",
    "cake_mma_ss_step_30cecb6a38393057", "cake_tma_gather4_gmem2smem_33a27464a4fa7c33",
    "cake_tma_gather4_gmem2smem_mc_cta2_b39cbf08703a66bf", "cake_elect_commit_cg2_local_c035d647dc508c30",
    "cake_tcgen05_mma_mxf8_bs_cta2_elect_58d7cf4bc245ed80", "cake_mbarrier_try_wait_ff90a180b11cb94a",
    "cake_mbarrier_wait_token_ab979b5719cba616",
)
FILES = (FILE, COMMON) + tuple(f"{HELPERS_DIR}/{h}.cuh" for h in HELPERS)


def _m(ops, lines):
    return {v: Matcher(ops=ops, locs=(Loc(FILE, lines[v]),)) for v in VERSIONS}


def _r(*spans):
    """Every line of the given inclusive statement spans (multi-line asm statements)."""
    return tuple(n for a, b in spans for n in range(a, b + 1))


# Kernel-file lines. The fix inserts one line after 700 and one after 709 (before numbering).
# source: the completion points of the SFB cp.async (cpasync_wait sources): cp.async.wait_group 1
#   (700/700) and cp.async.wait_group 0 (709/710);
# release: the masked remote mbarrier.arrive on sfb_full after each (701-703 / 702-704 and
#   710-712 / 712-714);
# sink: the four SFB tcgen05.cp.cta_group::2 statements of copy_sfab_mma (1094-1098, 1105-1109,
#   1116-1120, 1127-1131; +2 in the after).
SOURCE = {"before": (700, 709), "after": (700, 710)}
RELEASE = {"before": _r((701, 703), (710, 712)), "after": _r((702, 704), (712, 714))}
SINK = {"before": _r((1094, 1098), (1105, 1109), (1116, 1120), (1127, 1131)),
        "after": _r((1096, 1100), (1107, 1111), (1118, 1122), (1129, 1133))}
# Non-site targets that the same sources reach in the before (lines are before lines: 'disappears'
# changes are matched in the before): the SFA tcgen05.cp statements (1072-1076, 1083-1087), the eight
# tcgen05_mma_mxf8_bs_cta2_elect calls (1139-1161, outer frame of the helper's tcgen05.mma) and the
# epilogue's tma_store_4d call (448, outer frame of the helper's cp.async.bulk.tensor store).
SFA_CP = _r((1072, 1076), (1083, 1087))
MMA = _r((1139, 1161))
EPI_STORE = (448,)
CP_WAIT = Matcher(ops=("cp.async.wait_group",), locs=(Loc(FILE, SOURCE["before"]),))

BUG = Bug(
    id="b5_flashinfer_7428",
    title="FlashInfer #7428: Cake StepFun MoE, SFB loader cp.async -> wait_group -> remote mbarrier.arrive "
          "-> leader CTA tcgen05.cp.cta_group::2 with no proxy fence",
    tier="B",
    split="held-out",
    kind="kernel",
    lang="CUDA C++",
    links=(
        "https://github.com/flashinfer-ai/flashinfer/pull/7428",
        f"https://github.com/flashinfer-ai/flashinfer/commit/{AFTER_SHA}",
        f"https://github.com/flashinfer-ai/flashinfer/blob/{BEFORE_SHA}/{FILE}#L660-L715",
    ),
    shape="RAW cp.async.ca (non-bulk, generic proxy) -> cp.async.wait_group -> mbarrier.arrive.release "
          "(remote, to the pair's leader CTA) -> try_wait -> tcgen05.cp.cta_group::2 (reads both CTAs' "
          "shared memory); the fix fences after each wait_group",
    archs=("sm_100a",),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=BEFORE_SHA,
                note="parent of the squash-merge 6bd679e (from the commit page)"),
        Version("after", "upstream", "merged", repo=REPO, sha=AFTER_SHA,
                note="fence.proxy.async.shared::cta after cp.async.wait_group 1 and after "
                     "cp.async.wait_group 0, before the remote arrive on sfb_full"),
    ),
    sites=(
        Site(
            name="sfb_cp",
            source=_m(("cp.async.wait_group",), SOURCE),
            sink=_m(("tcgen05.cp",), SINK),
            release=_m(("mbarrier.arrive",), RELEASE),
            entry=ENTRY,
            expected_class="out-of-model",
            note="load_sfb (every CTA): cp.async.ca x4 -> commit -> wait_group 1|0 -> [after: fence] -> "
                 "mbarrier.arrive.release.cta.shared::cluster [sfb_full & 0xFEFFFFFF] (the leader CTA's) -> "
                 "copy_sfab_mma (leader only): try_wait sfb_full -> tcgen05.fence::after_thread_sync -> "
                 "tcgen05.cp.cta_group::2 of SFB (reads the pair's two CTAs)",
        ),
    ),
    predicted={
        "sfb_cp": {
            "before": {"relaxed": "U", "strict": "c", "issuer": "U", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
    },
    changed=(
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("tcgen05.cp",), locs=(Loc(FILE, SFA_CP),)), source=CP_WAIT,
               note="cluster scope: the same SFB completions reach the SFA tcgen05.cp (address-insensitive "
                    "pairing; SFA itself is TMA-loaded); the fence cuts them"),
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("tcgen05.mma",), locs=(Loc(FILE, MMA),)), source=CP_WAIT,
               note="cluster scope: SFB completions -> the block-scaled tcgen05.mma.cta_group::2 (it reads "
                    "A/B shared memory, not SFB); the fence cuts them"),
        Change("relaxed", "disappears", "after",
               target=Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(FILE, EPI_STORE),)), source=CP_WAIT,
               note="CTA scope: SFB completions -> sfb_full -> MMA warp -> tcgen05.commit mma_full -> "
                    "epilogue -> bar 7 -> TMA store of epi_staging (a real chain, different memory: "
                    "may-alias only); the fence cuts it"),
        Change("strict", "disappears", "after",
               target=Matcher(ops=("mbarrier.arrive",), locs=(Loc(FILE, RELEASE["before"]),)), source=CP_WAIT,
               note="CTA scope: the Strict hand-off of each SFB completion at its sfb_full arrive (a "
                    "hand-off finding's scope follows its source, which is local); fenced in the after"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    status="noted",
    status_note="note and model done 2026-12-06; build() written, not run (held-out)",
    upstream_failure="",
    note="out of model: the hand-off is cross-CTA (remote arrive to the leader CTA's mbarrier) and the "
         "sink is cta_group::2, so the checker gives cluster scope, never a CTA verdict",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The kernel .cu, the shared device preamble and its helper headers (raw files)."""
    from corpus.build_bugs import fetch_file
    for path in FILES:
        fetch_file(version.repo, version.sha, path, dest)


def command(arch: str) -> list[str]:
    """nvcc with the package's build.json flags (C++17, -O3, -DNDEBUG, --expt-relaxed-constexpr,
    include dir csrc), PTX only, stage-relative, the same for both versions."""
    return ["nvcc", "-ptx", "-std=c++17", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr", "-lineinfo", "-w",
            f"-arch={arch}", f"-I{PKG}/csrc", f"-I{DIR}",
            "-o", "cake_stepfun_moe_kernel.ptx", FILE]


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    from corpus.build_bugs import heavy
    cmd = command(arch)
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / "cake_stepfun_moe_kernel.ptx", out)
    return cmd
