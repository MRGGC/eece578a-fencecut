"""Edge capacities for the placer (P4, `personal/p4-plan.md` D3): static cost 10^depth x warps,
edit kind, the lexicographic capacity and its exact decoding.

Snippets reuse tests/test_repair.py's kernel() helper; each one is assembled by ptxas (sm_90a and
sm_100a: none of them holds a wgmma).
"""
import pathlib
import random

import pytest

from fencecut import weights
from fencecut.graph import attach_threads
from fencecut.ptx import parse, parse_file
from fencecut.sites import FallInto, Split, site_of
from fencecut.weights import Weights, capacities, instr_static
from test_repair import FENCE, ST, TMA_STORE, graphs_of, kernel, ptxas

ROOT = pathlib.Path(__file__).resolve().parents[1]

ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;", "@!%p3 bra WAIT;"]
LOOP_TAIL = ["add.u32 %r5, %r5, 1;", "setp.lt.u32 %p4, %r5, 4;", "@%p4 bra ISSUE;", "ret;"]


def with_ntid(text, n=128):
    return text.replace(")\n{", f")\n.reqntid {n}\n{{", 1)


# 4-warp writers `st; arrive` at depth 0; thread 0 `try_wait; TMA store` in a loop (plan's
# "weights" row): the writer's gap costs 4, the issuer's 10.
HANDOFF = ["@%p1 bra ISSUE;", ST, ARRIVE, "ret;", "ISSUE:", "add.u32 %r6, %r6, 1;", *WAIT, TMA_STORE,
           *LOOP_TAIL]

SNIPPETS = {
    "handoff": with_ntid(kernel(HANDOFF)),
    "handoff_no_ntid": kernel(HANDOFF),
    "predicated": with_ntid(kernel([ST, "bar.sync 0;", "@%p1 " + TMA_STORE, "ret;"])),
    # block 0 ends in '@%p1 bra L1' and falls into L2, which L1 also jumps to: a critical
    # fallthrough (FallInto) and a critical jump (Split)
    "fall_into": with_ntid(kernel(["@%p1 bra L1;", "L2:", TMA_STORE, "ret;", "L1:", ST,
                                   "@%p2 bra L2;", "ret;"])),
    "fences": with_ntid(kernel([ST, FENCE, "@%p1 " + FENCE, "@%p1 bra ISSUE;", "ret;", "ISSUE:",
                                "add.u32 %r6, %r6, 1;", FENCE, TMA_STORE, *LOOP_TAIL])),
}


def fg_of(name):
    return graphs_of(parse(SNIPPETS[name]))[0]


def stmt(fg, line):
    """The index of the statement written `line`."""
    (i,) = [s.idx for s in fg.func.stmts if s.kind == "instr" and s.text.strip() + ";" == line]
    return i


def edge_before(fg, k):
    """The gap or arm edge into in(k)."""
    (u,) = [u for u, _, d in fg.g.in_edges(("in", k), data=True) if d["kind"] in ("gap", "arm")]
    return (u, ("in", k))


@pytest.mark.parametrize("name", sorted(SNIPPETS))
@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a"])
def test_snippets_assemble(name, arch, tmp_path):
    ptxas(SNIPPETS[name].replace("sm_90a", arch), arch=arch, tmp=tmp_path)


def test_static_cost_is_depth_times_warps():
    fg = fg_of("handoff")
    w = capacities(fg)
    assert (w.ntid, w.warps_all) == (128, 4)
    arrive = fg.releases[0]
    sink = fg.sinks[0].instr
    assert w.static[edge_before(fg, arrive)] == 4            # 10^0 x 4 warps (all of a 128-CTA)
    assert w.static[edge_before(fg, sink)] == 10             # 10^1 x 1 warp (thread 0, in the loop)
    for e, s in w.static.items():
        d = fg.g[e[0]][e[1]]
        assert s == 10 ** d["depth"] * (d["threads"].warps or 4)


def test_32_warp_fallback_and_override():
    fg = fg_of("handoff_no_ntid")
    w = capacities(fg)
    assert (w.ntid, w.warps_all) == (None, 32)
    assert w.static[edge_before(fg, fg.releases[0])] == 32
    w = capacities(fg, ntid=256)
    assert (w.ntid, w.warps_all) == (256, 8)
    assert w.static[edge_before(fg, fg.releases[0])] == 8
    assert w.static[edge_before(fg, fg.sinks[0].instr)] == 10   # a known single thread stays 1


def test_edit_kinds():
    fg = fg_of("fall_into")
    w = capacities(fg)
    kinds = {type(site_of(fg, *e)): w.kind[e] for e in w.kind}
    assert kinds[Split] == 4 and kinds[FallInto] == 3
    assert w.kind[edge_before(fg, fg.sinks[0].instr)] == 1
    fg = fg_of("predicated")
    w = capacities(fg)
    guarded = [e for e in w.kind if site_of(fg, *e).guard is not None]
    assert guarded and all(w.kind[e] == 2 for e in guarded)
    assert all(w.kind[e] == 1 for e in w.kind if e not in guarded)


def test_bounds_and_capacity_formula():
    for name in SNIPPETS:
        fg = fg_of(name)
        w = capacities(fg)
        cuttable = [(u, v) for u, v, d in fg.g.edges(data=True) if d["cuttable"]]
        assert set(w.cap) == set(cuttable)
        assert w.b1 == 1 + len(cuttable) and w.b2 == 1 + sum(w.kind.values())
        for e, c in w.cap.items():
            assert c == w.static[e] * w.b1 * w.b2 + w.b2 + w.kind[e] > 0


def test_no_predicated_kept_and_uncuttable():
    fg = fg_of("predicated")
    full = capacities(fg)
    w = capacities(fg, no_predicated=True)
    assert set(w.cap) == {e for e in full.cap if site_of(fg, *e).guard is None} != set(full.cap)
    some = sorted(full.cap, key=repr)[:2]
    w = capacities(fg, kept=frozenset(some[:1]), uncuttable=frozenset(some[1:]))
    assert w.kind[some[0]] == 0 and some[1] not in w.cap
    assert w.cap[some[0]] == w.static[some[0]] * w.b1 * w.b2 + w.b2


def test_unweighted():
    fg = fg_of("handoff")
    w = capacities(fg, unweighted=True)
    assert set(w.static.values()) == {1}
    assert instr_static(fg, fg.sinks[0].instr, unweighted=True) == 1


def test_attach_threads_only_when_needed(monkeypatch):
    calls = []

    def counting(fg):
        calls.append(fg)
        return attach_threads(fg)

    monkeypatch.setattr(weights, "attach_threads", counting)
    fg = fg_of("handoff")
    capacities(fg, unweighted=True)
    assert calls == []
    capacities(fg)
    capacities(fg, ntid=64)
    assert len(calls) == 1


def _round_trip(w: Weights, rng, tries=300):
    edges = sorted(w.cap, key=repr)
    cuts = [frozenset(), frozenset(edges)]
    cuts += [frozenset(rng.sample(edges, rng.randint(0, len(edges)))) for _ in range(tries)]
    seen = []
    for cut in cuts:
        total = sum(w.cap[e] for e in cut)
        key = (w.static_of(cut), len(cut), sum(w.kind[e] for e in cut))
        assert w.decode(total) == key
        seen.append((total, key))
    for (t1, k1), (t2, k2) in zip(seen, seen[1:]):       # the order is lexicographic
        assert (t1 < t2) == (k1 < k2) and (t1 == t2) == (k1 == k2)


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_decode_round_trips_on_snippets(name):
    rng = random.Random(name)
    fg = fg_of(name)
    for opts in ({}, {"unweighted": True}, {"ntid": 32}):
        _round_trip(capacities(fg, **opts), rng)


@pytest.mark.parametrize("rel", ["corpus/out/synthetic/fig2_none.sm_90a.ptx",
                                 "corpus/out/tilelang/issue2634_sparse.sm_90a.ptx"])
def test_decode_round_trips_on_corpus(rel):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built")
    rng = random.Random(rel)
    for fg in graphs_of(parse_file(str(path))):
        w = capacities(fg)
        if w.cap:
            _round_trip(w, rng, tries=100)


def test_decode_rejects_negative():
    with pytest.raises(ValueError):
        Weights({}, {}, {}, 1, 1, 32, None).decode(-1)


def test_instr_static_of_existing_fences():
    fg = fg_of("fences")
    fences = [f.instr for f in fg.fences]
    plain, guarded, in_loop = fences
    assert instr_static(fg, plain) == 4                 # depth 0, all 4 warps
    assert instr_static(fg, guarded) == 1               # '@%p1 fence': thread 0 only
    assert instr_static(fg, in_loop) == 10              # thread 0, loop depth 1
    assert instr_static(fg, plain, ntid=1024) == 32
    assert instr_static(fg, plain, unweighted=True) == 1


def test_instr_static_needs_an_event():
    fg = fg_of("fences")
    k = next(k for k, e in enumerate(fg.classified.events) if not e.is_event)
    with pytest.raises(ValueError):
        instr_static(fg, k)
