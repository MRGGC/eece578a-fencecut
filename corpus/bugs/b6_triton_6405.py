"""B6: Triton PR #6405, "Adding missing shared fence before mmav5 mma": FenceInsertion only handled
WarpGroupDotOp (wgmma), so on Blackwell a tcgen05.mma whose operands were written to shared memory
by generic stores (local_alloc / local_store of register tensors) got no fence.proxy.async. A
compiler bug: the user kernel (upstream tutorial 03-matrix-multiplication.py at v3.3.1, the
pointer-based matmul) is the same before and after; Triton 3.3.1 has the bug, 3.4.0 is the first
release with the fix. Note: corpus/bugs/notes/b6_triton_6405.md.
"""
from __future__ import annotations

import json
import pathlib

from corpus.bugs._schema import Bug, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
GEN = ROOT / "corpus" / "triton_bugs_gen.py"
REPO = "triton-lang/triton"
V331 = "d654e0f2d91f07496454e0fcbec2a9b97df37d47"      # v3.3.1
TUTORIAL = "python/tutorials/03-matrix-multiplication.py"
KFILE = "03_matrix_multiplication_kernels.py"          # the copy triton_bugs_gen.py compiles (stage dir)
VERSIONS = ("before", "after")

# Lines of KFILE (the same for both versions: the user source does not change).
LOAD_A, LOAD_B, DOT = 62, 63, 65

# The tutorial's first autotune config for CUDA; unit inner strides are specialised as constants.
SIGNATURE = {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32",
             "stride_am": "i32", "stride_ak": "constexpr", "stride_bk": "i32", "stride_bn": "constexpr",
             "stride_cm": "i32", "stride_cn": "constexpr"}
CONSTANTS = {"stride_ak": 1, "stride_bn": 1, "stride_cn": 1, "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256,
             "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "ACTIVATION": ""}
OPTIONS = {"num_warps": 8, "num_stages": 3}

SITE = Site(
    name="ab_stores_to_tcgen05_mma",
    source={v: Matcher(ops=("st.shared",), locs=(Loc(KFILE, (LOAD_A, LOAD_B)),)) for v in VERSIONS},
    sink={v: Matcher(ops=("tcgen05.mma",), locs=(Loc(KFILE, (DOT,)),)) for v in VERSIONS},
    release={v: Matcher(ops=("bar.sync", "barrier.sync")) for v in VERSIONS},
    entry="matmul_kernel",
    expected_class="tier1",
    note="RAW: every thread's st.shared of its part of the A and B tiles (tl.load into registers, "
         "then local_alloc for tl.dot), bar.sync, then one elected thread's tcgen05.mma",
)

BUG = Bug(
    id="b6_triton_6405",
    title="Triton #6405: no fence.proxy.async between generic stores of MMA operands and tcgen05.mma",
    tier="B",
    split="held-out",
    kind="compiler",
    lang="Triton",
    links=("https://github.com/triton-lang/triton/pull/6405",
           "https://github.com/triton-lang/triton/commit/8a1a77ac3b1cd8a9f17e62f04560410858620cf7"),
    shape="RAW st.shared (operands from registers) -> bar.sync -> elected tcgen05.mma, matmul loop",
    archs=("sm_100a",),
    versions=(
        Version("before", "upstream", "bug", repo=REPO, sha=V331, compiler="triton==3.3.1",
                note="v3.3.1 tag; user kernel python/tutorials/03-matrix-multiplication.py:matmul_kernel"),
        Version("after", "compiler", "merged", base="before", compiler="triton==3.4.0",
                note="v3.4.0 (c817b9b63d40ead1ed023b7663f5ea14f676f4bc), first release with PR #6405 "
                     "(merged 2025-04-05, parent 183112a0e13fdda3ebfa5094e166c523b3fb23f3); 3.4.0 "
                     "also pipelines the loop (double-buffered A/B)"),
    ),
    sites=(SITE,),
    predicted={SITE.name: {
        "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
        "after": {"relaxed": "c", "strict": "c", "issuer": "U", "defensive": "U"},
    }},
    changed=(),
    fix_satisfies={"after": ("relaxed", "strict")},
    provenance="probe-checked",
    status="noted",
    upstream_failure="",
    note="Probe-checked: `build --probe` + grep shows no fence.proxy.async in 3.3.1 and two in 3.4.0 "
         "(the peeled first iteration and the loop), each after the A/B st.shared and before the "
         "bar.sync that precedes the tcgen05.mma.",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The upstream tutorial at v3.3.1 (one file, raw.githubusercontent.com)."""
    from corpus.build_bugs import fetch_file
    fetch_file(version.repo, version.sha, TUTORIAL, dest)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Compile matmul_kernel with the version's Triton (its own venv), no GPU."""
    from corpus.build_bugs import heavy
    tv = version.compiler.split("==")[1]
    python = ROOT / "third_party" / "venvs" / f"triton-{tv}" / "bin" / "python"
    cmd = [str(python), str(GEN), TUTORIAL, "matmul_kernel", "--arch", arch,
           "--signature", json.dumps(SIGNATURE), "--constants", json.dumps(CONSTANTS),
           "--options", json.dumps(OPTIONS), "--ptx", str(out)]
    res = heavy(cmd, cwd=stage)
    info = json.loads(res.stdout.strip().splitlines()[-1])
    if info["kernels_file"] != KFILE:
        raise RuntimeError(f"unexpected kernels file {info['kernels_file']}")
    return cmd
