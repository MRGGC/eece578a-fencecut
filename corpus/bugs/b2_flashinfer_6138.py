"""B2: FlashInfer #6138, the pinned NVFP4 MSA decode writes MMA operands to shared memory with
generic stores and hands them to tcgen05.mma through __syncthreads() with no proxy fence (held-out).

kernel_msa_decode_nvfp4_kv_paged_pinned (csrc/msa_decode_nvfp4_specialized.cu): every thread
st.shared's the dequantized K tile halves, the softmax P tile and the V tile halves; a
__syncthreads(); warp 0's elected lane issues tcgen05.mma (kind::f8f6f4) on them. The merged fix
(84eb132, PR #6138) adds fence.proxy.async.shared::cta in every thread before the four barriers that
hand fresh tiles to the issuer (QK first/second half, PV first/second half): writer-side (MT).
Upstream measured wrong (non-deterministic) output before the fix: 51/3000 calls on GR100, 3/3000 on
B200 (b64, pinned split-1), 0 after.
Note: corpus/bugs/notes/b2_flashinfer_6138.md. Model: tests/bugmodels/b2_flashinfer_6138.<version>.ptx.
"""
from __future__ import annotations

import pathlib
import shutil

from corpus.bugs._schema import Bug, Change, Loc, Matcher, Site, Version  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO = "flashinfer-ai/flashinfer"
BEFORE_SHA = "f77a20b2afb9664b5d2be3b452ee460fa61e2f64"    # parent of the merge
AFTER_SHA = "84eb132c81cddec73cf1d5343bd2a1424bc08af8"     # squash-merge of PR #6138
FILE = "csrc/msa_decode_nvfp4_specialized.cu"
STUB = ROOT / "corpus" / "src" / "bugs" / "b2_flashinfer_6138"   # tvm_ffi_utils.h shim
ENTRY = "kernel_msa_decode_nvfp4_kv_paged_pinned"
VERSIONS = ("before", "after")


def _m(ops, lines):
    return {v: Matcher(ops=ops, locs=(Loc(FILE, lines[v]),)) for v in VERSIONS}


STORE = ("st.",)                        # st.shared.v4 (or a generic st through the smem pointer)
MMA = ("tcgen05.mma",)
BAR = ("bar.sync", "barrier.sync")      # __syncthreads()

# Kernel lines (the call sites inside the pinned kernel; the helpers' own lines, store_tile
# 1661/1662 -> 1666/1667 and mma_f8 1445, are shared by every call and never used).
SITES = {
    #             source (writer)            release (__syncthreads)   sink (mma_f8 call)
    "qk_first": ({"before": (1867,), "after": (1872,)}, {"before": (1872,), "after": (1878,)},
                 {"before": (1880, 1881), "after": (1886, 1887)}),
    "qk_second": ({"before": (1889,), "after": (1895,)}, {"before": (1893,), "after": (1900,)},
                  {"before": (1901, 1902, 1903), "after": (1908, 1909, 1910)}),
    "pv_first": ({"before": (2001,), "after": (2008,)}, {"before": (2005,), "after": (2013,)},
                 {"before": (2036, 2037), "after": (2044, 2045)}),
    "pv_second": ({"before": (2047,), "after": (2055,)}, {"before": (2058,), "after": (2067,)},
                  {"before": (2067, 2068), "after": (2076, 2077)}),
}
SITE_NOTES = {
    "qk_first": "store_tile(K first half) -> __syncthreads -> elected: tcgen05.mma S=K.Q^T (tiles 0..kHalf)",
    "qk_second": "store_tile(K second half) -> __syncthreads -> elected: tcgen05.mma (tiles kHalf..kChunk)",
    "pv_first": "softmax st.shared of P (sP) -> __syncthreads [-> rescale __syncthreads when c != 0] -> "
                "elected: tcgen05.mma O+=P.V (first half)",
    "pv_second": "store_tile(V second half) [-> mbarrier_wait when split != 1] -> __syncthreads -> "
                 "elected: tcgen05.mma O+=P.V (second half)",
}

BEFORE = {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"}
AFTER = {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"}

BUG = Bug(
    id="b2_flashinfer_6138",
    title="FlashInfer #6138: pinned NVFP4 MSA decode, generic st.shared of K/P/V -> __syncthreads -> "
          "tcgen05.mma with no proxy fence",
    tier="B",
    split="held-out",
    kind="kernel",
    lang="CUDA C++",
    links=(
        "https://github.com/flashinfer-ai/flashinfer/pull/6138",
        f"https://github.com/flashinfer-ai/flashinfer/commit/{AFTER_SHA}",
        f"https://github.com/flashinfer-ai/flashinfer/blob/{BEFORE_SHA}/{FILE}#L1867-L1880",
    ),
    shape="RAW st.shared (all threads) -> __syncthreads -> elected tcgen05.mma, x4 (missing fence)",
    archs=("sm_100a",),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=BEFORE_SHA,
                note="parent of the squash-merge 84eb132 (from the commit page)"),
        Version("after", "upstream", "merged", repo=REPO, sha=AFTER_SHA,
                note="fence_proxy_async_smem() (fence.proxy.async.shared::cta) in every thread before "
                     "the four __syncthreads that hand K/P/V tiles to the MMA issuer"),
    ),
    sites=tuple(
        Site(
            name=name,
            source=_m(STORE, src),
            sink=_m(MMA, snk),
            release=_m(BAR, rel),
            entry=ENTRY,
            expected_class="tier1",
            note=SITE_NOTES[name],
        )
        for name, (src, rel, snk) in SITES.items()
    ),
    predicted={name: {"before": dict(BEFORE), "after": dict(AFTER)} for name in SITES},
    changed=(
        Change("relaxed", "appears", "after",
               target=Matcher(ops=MMA, locs=(Loc(FILE, sum((s[2]["after"] for s in SITES.values()), ())),)),
               source=Matcher(ops=STORE, locs=(Loc(FILE, (1786,)),)),
               note="not a new pair: the before's Relaxed finding at each of the four MMAs minus the "
                    "fixed K/P/V sources. The rest (Q staging 1786, the TMEM slot written by "
                    "tcgen05.alloc, the bookkeeping stores, V first half, sS, the epilogue) still reach "
                    "the MMAs through the one bar 0 hub (tag alt-route-fenced): a new finding key, the "
                    "same false positive as before"),
    ),
    fix_satisfies={"after": ("relaxed", "strict")},
    status="noted",
    status_note="note and model done 2026-12-06 (about 1 h 40 min); build() written, not run (held-out)",
    upstream_failure="wrong output (run-to-run non-determinism) before the fix: b64 pinned split-1 51/3000 "
                     "calls on GR100 and 3/3000 on B200, b128 96/3000 and 19/3000; 0/3000 after (PR #6138)",
    note="the general family (kernel_msa_decode_nvfp4_kv_paged) has the same unfenced pattern and is not "
         "changed by the fix (0/3000 measured upstream); its entries are outside the site (entry filter)",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The one translation unit; its only non-CUDA include, tvm_ffi_utils.h, is shimmed in build()."""
    from corpus.build_bugs import fetch_file
    fetch_file(version.repo, version.sha, FILE, dest)


def command(arch: str) -> list[str]:
    """The nvcc command, stage-relative (the same for both versions). FlashInfer's JIT adds
    --expt-relaxed-constexpr (flashinfer/jit/cpp_ext.py). tvm_ffi_utils.h comes from the shim: the
    .cu's own directory has no copy, so "tvm_ffi_utils.h" resolves through -Ishim."""
    return ["nvcc", "-ptx", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "-DNDEBUG", "-lineinfo",
            "-w", f"-arch={arch}", "-Ishim", "-o", "msa_decode_nvfp4_specialized.ptx", FILE]


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Copy the tvm_ffi_utils.h shim into stage/shim/, compile the .cu to PTX under heavy()."""
    from corpus.build_bugs import heavy
    shim = stage / "shim"
    shim.mkdir(exist_ok=True)
    shutil.copy2(STUB / "tvm_ffi_utils.h", shim / "tvm_ffi_utils.h")
    cmd = command(arch)
    heavy(cmd, cwd=stage)
    shutil.copy2(stage / "msa_decode_nvfp4_specialized.ptx", out)
    return cmd

