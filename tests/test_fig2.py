"""Figure 2 of the proposal (corpus/src/fig2.cu): the unfenced (source class -> sink class) pairs
of the four fence placements, on sm_90a and sm_100a (`personal/p2-plan.md`, "Expected Figure-2
results").

Instructions are identified by role, not by line, so the same test covers both architectures
(sm_100a unrolls the loop four times; the roles are the same):
    Q        the cp.async.wait_all after the prologue copies (rule 3: the source of the non-bulk
             cp.async writes sits at its completion wait)
    K        the st.shared stores of the rare branch
    load     cp.async.bulk.shared::cluster.global... (the TMA load of the next K tile; writes K)
    store_q, store_k
             the cp.async.bulk.global.shared::cta... stores, which come in (Q, K) pairs in program
             order (checked against their source operands: _ZZ4fig2E1q, then _ZZ4fig2E1k)
"""
import pathlib

import pytest

from fencecut.graph import build_graph, unfenced_pairs
from fencecut.ptx import parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "corpus/out/synthetic"

ALL = {(s, k) for s in ("Q", "K") for k in ("load", "store_q", "store_k")}

EXPECTED = {
    "none": ALL,
    "guide": set(),      # fences after the prologue wait and before every join barrier
    "mincut": set(),     # fences after the prologue wait and at the end of the rare branch
    # Issuer (at-use for the stores only): thread 0's fence sits after the join barrier and before
    # the two stores, so the stores are clean. Both pairs into the TMA load remain:
    #  - Q -> load: same thread, iteration 0, no fence between the prologue wait and the first
    #    load (a one-location-only pair: Q and K are different buffers).
    #  - K -> load: an every-path artifact (H§4.1). The K stores reach the next iteration's load
    #    through bar.sync (join) -> the writer's own program order, which skips the issuer
    #    branch (@%p6 bra) -> bar.sync (end of iteration) -> back edge -> load. In a real
    #    execution thread 0 also runs its fence between the two barriers, so a synchronization
    #    path writer -> join -> thread 0's fence -> end barrier -> thread 0's load exists and
    #    M★'s P4 ("some fenced path") orders the pair; the graph's every-path formulation, which
    #    must also cut the fence-free route, still reports it. P3 tags it `alt-route-fenced`.
    "issuer": {("Q", "load"), ("K", "load")},
}

ARCHS = ("sm_90a", "sm_100a")


def load(variant, arch):
    path = SYNTHETIC / f"fig2_{variant}.{arch}.ptx"
    if not path.exists():
        pytest.skip(f"{path.name} missing: run corpus/build.py synthetic")
    mod = parse_file(path)
    func = mod.function("fig2")
    return build_graph(mod, func)


def roles(fg):
    """Instruction index -> role, for every source and sink instruction of Figure 2. Anything
    else is named by its opcode, so an unexpected source or sink makes the comparison fail."""
    instrs = fg.classified.instrs
    role = {}
    stores = [k for k, s in enumerate(instrs) if s.op.startswith("cp.async.bulk.global.shared::cta")]
    assert stores and len(stores) % 2 == 0
    for i, k in enumerate(stores):
        role[k] = "store_q" if i % 2 == 0 else "store_k"
    for k, s in enumerate(instrs):
        if s.op.startswith("cp.async.wait_all"):
            role[k] = "Q"
        elif s.op.startswith("st.shared"):
            role[k] = "K"
        elif s.op.startswith("cp.async.bulk.shared::cluster.global"):
            role[k] = "load"
    return lambda k: role.get(k, instrs[k].op)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_unfenced_pairs(variant, arch):
    fg = load(variant, arch)
    name = roles(fg)
    got = {(name(s), name(k)) for s, k in unfenced_pairs(fg)}
    assert got == EXPECTED[variant]


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("variant", sorted(EXPECTED))
def test_sources_sinks_and_notes(variant, arch):
    fg = load(variant, arch)
    name = roles(fg)
    instrs = fg.classified.instrs
    assert {name(s.instr) for s in fg.sources} == {"Q", "K"}
    assert {name(s.instr) for s in fg.sinks} == {"load", "store_q", "store_k"}
    (q,) = [s for s in fg.sources if name(s.instr) == "Q"]
    assert q.kind == "cpasync_wait" and q.rw == "w"
    # the cp.async issues are not sources (rule 3), and every copy is observed by the wait
    assert not [s for s in fg.sources if instrs[s.instr].op.startswith("cp.async.ca")]
    assert not [n for n in fg.notes if n.kind == "cpasync-unobserved"]
    assert fg.unverified == []
    n_fences = sum(1 for s in instrs if s.op.startswith("fence.proxy.async"))
    assert len([f for f in fg.fences if f.covers]) == n_fences


@pytest.mark.parametrize("arch", ARCHS)
def test_issuer_k_to_load_witness_skips_the_fence(arch):
    """The every-path artifact: the witness for K -> load avoids thread 0's fence."""
    fg = load("issuer", arch)
    name = roles(fg)
    instrs = fg.classified.instrs
    fences = {k for k, s in enumerate(instrs) if s.op.startswith("fence.proxy.async")}
    found = [path for (s, k), path in unfenced_pairs(fg).items() if (name(s), name(k)) == ("K", "load")]
    assert found
    for path in found:
        assert not any(isinstance(n, tuple) and n[0] in ("in", "out") and n[1] in fences for n in path)
