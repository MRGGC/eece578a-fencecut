"""H1: torchao PR #4278, a misplaced proxy fence in both mx block-rearrange kernels (held-out).

`torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu`: every thread scatters its row
into shared memory (`st.shared`), then `__syncthreads()`, *then* every thread runs
`fence.proxy.async.shared::cta`, then thread 0 issues 1D TMA stores (`cp.async.bulk.global.
shared::cta.bulk_group`) of the 512-byte SF tiles. The fence is after the hand-off: correct under
M* (Relaxed) and MI (Issuer), not under MT (Strict). The fix (merged de873d1) swaps the two lines in
both kernels: fence, then `__syncthreads()`, which satisfies Relaxed and Strict, not Issuer.

Two kernels, two sites: the pipelined `mx_blocked_layout_2d_M_groups_kernel<CW, CPT>` (16
instantiations; TMA loads in, TMA stores out) and `mx_blocked_layout_2d_simple_kernel<CW>` (4
instantiations; plain global loads, TMA stores out). Every template is instantiated by the file's
own launchers, and the file includes only CUDA headers and `ptx.cuh`: it is compiled directly.

Note: corpus/bugs/notes/h1_torchao_4278.md. Model: tests/bugmodels/h1_torchao_4278.<version>.ptx.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version

REPO = "pytorch/ao"
SHA_BEFORE = "00ef3690694ad6b9580b9cc00a0904379e7a8754"     # parent of the merge
SHA_AFTER = "de873d151eb66d3b2e5793cadc090acd73918e5a"      # PR #4278 merged (first in v0.18.0)
DIR = "torchao/csrc/cuda/mx_kernels"
CU = f"{DIR}/mx_block_rearrange_2d_M_groups.cu"
FILES = (CU, f"{DIR}/ptx.cuh")
PATH = "mx_kernels/mx_block_rearrange_2d_M_groups.cu"       # the .loc path suffix
VERSIONS = ("before", "after")


def at(*lines: int) -> tuple[Loc, ...]:
    return (Loc(PATH, tuple(lines)),)


ST = ("st.shared",)
BAR = ("bar.sync", "barrier.sync")                          # __syncthreads()
TMA_STORE = ("cp.async.bulk.global.shared::cta",)           # ptx.cuh:116, cp_async_bulk_tensor_1d_shared_to_global
TMA_LOAD = ("cp.async.bulk.tensor.2d.shared::cluster.global",)   # ptx.cuh:83, via copy_2d_to_shared

# Lines per version. The PR's first hunk (pipelined kernel) removes one line, so every line of the
# .cu from 323 on moves up by one in the after; lines <= 318 (find_group, load_chunk, the scatter
# at :314-316) are unchanged.
LINES = {
    # simple kernel (:645-817 before)
    "s_store": {"before": (783,), "after": (782,)},                  # *reinterpret_cast<uint32_t*>(&smem_chunk_buffer[..]) = data
    "s_bar": {"before": (788,), "after": (788,)},                    # the __syncthreads() before the TMA store
    "s_tma": {"before": tuple(range(806, 811)), "after": tuple(range(805, 810))},   # ptx::cp_async_bulk_tensor_1d_shared_to_global( .. );
    "s_books": {"before": (95, 97, 695, 696, 697), "after": (95, 97, 694, 695, 696)},  # thread 0 bookkeeping st.shared
    # pipelined kernel (:160-394 before)
    "p_store": {"before": (314, 315, 316), "after": (314, 315, 316)},   # the scatter into smem_buffers[buf_idx]
    "p_bar": {"before": (319,), "after": (321,)},
    "p_tma": {"before": tuple(range(352, 357)), "after": tuple(range(351, 356))},
    "p_books": {"before": (95, 97, 210, 211, 212, 213), "after": (95, 97, 210, 211, 212, 213)},
    "p_load": {"before": tuple(range(267, 276)), "after": tuple(range(267, 276))},  # copy_2d_to_shared( .. ) in load_chunk
}


def m(ops, key: str) -> dict[str, Matcher]:
    return {v: Matcher(ops=ops, locs=at(*LINES[key][v])) for v in VERSIONS}


def one(ops, key: str, v: str) -> Matcher:
    return Matcher(ops=ops, locs=at(*LINES[key][v]))


BUG = Bug(
    id="h1_torchao_4278",
    title="torchao #4278: proxy fence after __syncthreads() before thread 0's TMA stores (mx block rearrange)",
    tier="A",
    split="held-out",
    kind="kernel",
    lang="CUDA C++",
    links=(
        "https://github.com/pytorch/ao/pull/4278",
        "https://github.com/pytorch/ao/commit/de873d151eb66d3b2e5793cadc090acd73918e5a",
        "https://github.com/pytorch/ao/blob/00ef3690694ad6b9580b9cc00a0904379e7a8754/"
        "torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu#L319-L356",
    ),
    shape="RAW st.shared (all threads) -> __syncthreads() -> fence (all threads) -> thread 0 TMA store "
          "(misplaced: the fence is after the hand-off)",
    archs=("sm_90a", "sm_100a"),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=SHA_BEFORE,
                note="parent of the merge; __syncthreads() :319 then fence :322 (pipelined), "
                     "__syncthreads() :788 then fence :789 (simple)"),
        Version("after", "upstream", "merged", repo=REPO, sha=SHA_AFTER,
                note="PR #4278 squash-merged: fence :320 then __syncthreads() :321 (pipelined), "
                     "fence :787 then __syncthreads() :788 (simple)"),
    ),
    sites=(
        Site(
            name="simple",
            source=m(ST, "s_store"),
            sink=m(TMA_STORE, "s_tma"),
            release=m(BAR, "s_bar"),
            entry="mx_blocked_layout_2d_simple_kernel",
            expected_class="strict-only",
            note="st.shared smem_chunk_buffer (every thread, 4 per thread) -> __syncthreads() -> "
                 "[before: fence, every thread] -> thread 0: cp.async.bulk.global.shared::cta per SF tile",
        ),
        Site(
            name="pipelined",
            source=m(ST, "p_store"),
            sink=m(TMA_STORE, "p_tma"),
            release=m(BAR, "p_bar"),
            entry="mx_blocked_layout_2d_M_groups_kernel",
            expected_class="strict-only",
            note="process_chunk (inlined at :381 and :387): st.shared smem_buffers[buf] (every thread) -> "
                 "__syncthreads() -> [before: fence, every thread] -> thread 0: cp.async.bulk.global.shared::cta "
                 "per SF tile. The kernel is flagged under every reading in both versions (the TMA-loaded tile "
                 "is read, then reloaded through the bar 0 hub); the site cells are not",
        ),
    ),
    predicted={
        "simple": {
            "before": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
        "pipelined": {
            "before": {"relaxed": "c", "strict": "U", "issuer": "c", "defensive": "U"},
            "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
        },
    },
    changed=(
        # simple kernel
        Change("relaxed", "appears", "after", target=one(TMA_STORE, "s_tma", "after"),
               source=one(ST, "s_books", "after"),
               note="false positive of the bar 0 hub: thread 0's bookkeeping stores (:95/:97 via find_group, "
                    ":694-696) reach the TMA store through in(bar :100 or :699) -> hub -> out(bar :788) once the "
                    "fence moved before :788; tagged one-location-only (different __shared__ arrays)"),
        Change("issuer", "appears", "after", target=one(TMA_STORE, "s_tma", "after"),
               source=one(ST, "s_store", "after"),
               note="the site's own Issuer finding (also the after Issuer cell): thread 0 has no fence between "
                    "the acquire bar :788 and its TMA store"),
        Change("strict", "disappears", "after", target=one(BAR, "s_bar", "before"),
               source=one(ST, "s_store", "before"),
               note="the site's own Strict handoff (st :783 -> bar :788), fixed (also the Strict cells)"),
        # pipelined kernel
        Change("relaxed", "appears", "after", target=one(TMA_STORE, "p_tma", "after"),
               source=one(ST, "p_books", "after"),
               note="bar 0 hub false positive, as in the simple kernel: bookkeeping stores (:95/:97 via find_group "
                    "inlined at :190, :210-212) -> hub -> out(bar :321) -> TMA store"),
        Change("relaxed", "disappears", "after", target=one(TMA_LOAD, "p_load", "before"),
               source=one(ST, "p_store", "before"),
               note="before: the scatter st :314 -> in(bar :319) -> hub -> out(bar :255 in load_chunk) -> next TMA "
                    "load into the same buffer (w->async-w), a hub route that skips the fence :322; after, the "
                    "fence :320 precedes every barrier on the store's paths"),
        Change("strict", "disappears", "after", target=one(BAR, "p_bar", "before"),
               source=one(ST, "p_store", "before"),
               note="the site's own Strict handoff (st :314 -> bar :319), fixed (also the Strict cells)"),
        Change("issuer", "appears", "after", target=one(TMA_STORE, "p_tma", "after"),
               source=one(ST, "p_store", "after"),
               note="the site's own Issuer finding (also the after Issuer cell): via the acquire bar :321"),
        Change("issuer", "appears", "after", target=one(TMA_LOAD, "p_load", "after"),
               source=one(ST, "p_store", "after"),
               note="two Issuer findings (r->async-w and w->async-w) on the next TMA load via the new unfenced "
                    "acquire bar :321 (before, out(bar :319) was followed by the fence :322). Their source sets "
                    "equal those of the background findings via the other acquires (bar :100, :215, :255 and "
                    "initialize_barriers' bar), so a scorer that keys findings without `via` sees no change"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    violates=("strict", "defensive"),    # misplaced fence after the hand-off: an M*- and MI-correct placement
    status="noted",
    status_note="note and models done 2026-12-06 (agent C1, about 2.5 h); build() written, not run (held-out)",
    upstream_failure="none reported: the PR says 'a race condition was present' from reading the code (citing the "
                     "CUDA programming guide's TMA example); no wrong output, issue or test failure is linked. "
                     "The forum post (dev-discuss #3355) lists this fix as part of a later sweep",
    note="upstream builds this file only for sm_100 (setup.py: mxfp8 extension, -gencode compute_100/sm_100 and "
         "compute_120 PTX, -O3 -std=c++20 -DNDEBUG); every opcode used (mbarrier.*, cp.async.bulk(.tensor.2d), "
         "cp.async.bulk.wait_group(.read), fence.proxy.async.shared::cta) exists on sm_90, so both kernels are "
         "built for sm_90a and sm_100a",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The kernel file and its one local include (raw.githubusercontent.com, two small files)."""
    from corpus.build_bugs import fetch_file
    for path in FILES:
        fetch_file(version.repo, version.sha, path, dest)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """nvcc -ptx of the .cu as is (torchao's nvcc flags for the mxfp8 extension, minus -gencode),
    from the stage, to a fixed stage-relative name, so both versions run the same command."""
    from corpus.build_bugs import heavy
    ptx = f"h1.{arch}.ptx"
    cmd = ["nvcc", "-ptx", f"-arch={arch}", "-O3", "-std=c++20", "-DNDEBUG", "-DUSE_CUDA", "-lineinfo",
           f"-I{DIR}", "-o", ptx, CU]
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / ptx, out)
    return cmd
