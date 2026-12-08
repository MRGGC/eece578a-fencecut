"""B1: Triton PR #7262, a new ProxyFenceInsertion pass for write-after-read across proxies (a
generic read of a shared buffer, then a TMA load that overwrites it). A compiler bug: the user
kernel (corpus/src/triton_issue7262.py:persistent_rmsnorm_tma, ours, of the forum's persistent
TMA shape) is the same before and after; Triton 3.4.0 has no such pass, 3.5.0 is the first release
with it. Note: corpus/bugs/notes/b1_triton_7262.md.
"""
from __future__ import annotations

import json
import pathlib
import shutil

from corpus.bugs._schema import Bug, Loc, Matcher, Site, Version

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "corpus" / "src" / "triton_issue7262.py"
GEN = ROOT / "corpus" / "triton_bugs_gen.py"
KFILE = "triton_issue7262_kernels.py"     # the copy triton_bugs_gen.py compiles, in the stage directory
VERSIONS = ("before", "after")

# Lines of KFILE (the same for both versions: the user source does not change).
LOAD, SUM = 14, 15                         # x = x_desc.load(...); rstd = ... tl.sum(x * x, axis=1) ...

SIGNATURE = {"x_desc": "tensordesc<fp16[64, 128]>", "w_ptr": "*fp16", "y_ptr": "*fp16", "M": "i32", "eps": "fp32"}
CONSTANTS = {"BLOCK_M": 64, "N": 128}
NUM_SMS = {"sm_90a": 132, "sm_100a": 148}
OPTIONS = {"num_warps": 4, "num_stages": 1}

SITE = Site(
    name="x_reads_to_tma_reload",
    source={v: Matcher(ops=("ld.shared", "ldmatrix", "st.shared"), locs=(Loc(KFILE, (LOAD, SUM)),))
            for v in VERSIONS},
    sink={v: Matcher(ops=("cp.async.bulk.tensor",), locs=(Loc(KFILE, (LOAD,)),)) for v in VERSIONS},
    release={v: Matcher(ops=("bar.sync", "barrier.sync")) for v in VERSIONS},
    entry="persistent_rmsnorm_tma",
    expected_class="tier1",
    note="WAR/WAW: every thread's generic reads of the TMA tile x (local_load) and the row-sum scratch "
         "(st/ld.shared at offset 0, aliasing x), then the next iteration's TMA load into x, issued "
         "by elected lanes after bar.sync",
)

BUG = Bug(
    id="b1_triton_7262",
    title="Triton #7262: no fence.proxy.async between generic reads of a buffer and a TMA load over it",
    tier="B",
    split="held-out",
    kind="compiler",
    lang="Triton",
    links=("https://github.com/triton-lang/triton/pull/7262",
           "https://github.com/triton-lang/triton/commit/d4432f6b89ef554007a53ef90f2499d90792d7e7"),
    shape="WAR ld.shared (local_load + reduction scratch) -> TMA load into the same buffer, persistent loop",
    archs=("sm_90a", "sm_100a"),
    versions=(
        Version("before", "upstream", "bug", repo="triton-lang/triton",
                sha="c817b9b63d40ead1ed023b7663f5ea14f676f4bc", compiler="triton==3.4.0",
                note="v3.4.0 tag; user kernel corpus/src/triton_issue7262.py:persistent_rmsnorm_tma"),
        Version("after", "compiler", "merged", base="before", compiler="triton==3.5.0",
                note="v3.5.0 (c3c476f357f1e9768ea4e45aa5c17528449ab9ef), first release with PR #7262"),
    ),
    sites=(SITE,),
    predicted={SITE.name: {
        "before": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
        # the fence 3.5.0 adds is writer-side (every thread, before the bar.sync that precedes the
        # TMA), but the checker still flags all three readings on the model: Relaxed through the
        # single `bar 0` hub (alt-route-fenced), Strict because each read's first hand-off is an
        # earlier bar.sync (the reduction's, or the one after mbarrier.init), Issuer because the
        # issuer's fence is before its acquire (note, "Prediction")
        "after": {"relaxed": "U", "strict": "U", "issuer": "U", "defensive": "U"},
    }},
    changed=(),
    fix_satisfies={"after": ("relaxed", "strict")},
    provenance="own-kernel",          # corpus/src/triton_issue7262.py; probe-checked too
    status="noted",
    upstream_failure="",
    note="Probe-checked (plan Part 1): `build --probe` + grep shows no fence.proxy.async in 3.4.0 and "
         "one, right before the TMA load's bar.sync, in 3.5.0, on sm_90a and sm_100a.",
)


def fetch(version: Version, dest: pathlib.Path) -> None:
    """The user kernel is ours (corpus/src): the same file for every version."""
    shutil.copy2(SRC, dest / SRC.name)


def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Compile persistent_rmsnorm_tma with the version's Triton (its own venv), no GPU."""
    from corpus.build_bugs import heavy
    tv = version.compiler.split("==")[1]
    python = ROOT / "third_party" / "venvs" / f"triton-{tv}" / "bin" / "python"
    cmd = [str(python), str(GEN), SRC.name, "persistent_rmsnorm_tma", "--arch", arch,
           "--signature", json.dumps(SIGNATURE),
           "--constants", json.dumps(CONSTANTS | {"NUM_SMS": NUM_SMS[arch]}),
           "--options", json.dumps(OPTIONS), "--ptx", str(out)]
    res = heavy(cmd, cwd=stage)
    info = json.loads(res.stdout.strip().splitlines()[-1])
    if info["kernels_file"] != KFILE:
        raise RuntimeError(f"unexpected kernels file {info['kernels_file']}")
    return cmd
