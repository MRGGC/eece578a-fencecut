"""mincut.py (P4 Wave A, agent M1; `personal/p4-plan.md` D2): role split, sink-side max flow,
multi-commodity candidates, prune pass, lower bound and the exact flag. Hand-made graphs only."""
import itertools
import os
import random
import subprocess
import sys
import time

import networkx as nx
import pytest

from fencecut import mincut
from fencecut.mincut import Commodity, Cut, separated, solve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def succ(*edges):
    """reach.Succ from (u, v) pairs; every node is a key."""
    out = {}
    for u, v in edges:
        out.setdefault(u, []).append((v, 0))
        out.setdefault(v, [])
    return out


def C(name, starts, ends, view="H"):
    return Commodity(name, view, frozenset(starts), frozenset(ends))


def check(views, comms, cap, cut, fixed=frozenset()):
    """Every returned cut: cuttable edges only, cost adds up, feasible modulo residue, LB <= cost."""
    assert cut.edges <= set(cap)
    assert cut.cost == sum(cap[e] for e in cut.edges)
    assert cut.lower_bound <= cut.cost
    assert cut.forced <= cut.edges
    assert separated(views, comms, cut.edges, fixed, cut.residue)


# ---- single commodity ------------------------------------------------------------------------

def test_networkx_returns_the_sink_side_cut():
    """Pin networkx 3.7: minimum_cut's second set is the nodes that reach t in the residual."""
    g = nx.DiGraph()
    for u, v in [("s", "a"), ("a", "b"), ("b", "t")]:
        g.add_edge(u, v, capacity=1)
    value, (_, sink_side) = nx.minimum_cut(g, "s", "t")
    assert value == 1 and sink_side == {"t"}
    value, (_, sink_side) = nx.minimum_cut(g, "s", "t", flow_func=mincut.FLOW_FUNC)
    assert value == 1 and sink_side == {"t"}


def test_equal_chain_cuts_the_last_edge():
    edges = [("s", "a"), ("a", "b"), ("b", "c"), ("c", "t")]
    views, cap = {"H": succ(*edges)}, {e: 1 for e in edges}
    comms = [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("c", "t")}
    assert (cut.cost, cut.lower_bound, cut.exact, cut.candidate) == (1, 1, True, "single")
    assert cut.per_commodity == {"c": 1} and cut.residue == {} and cut.forced == frozenset()
    check(views, comms, cap, cut)


def test_diamond_unequal_weights():
    cap = {("s", "a"): 5, ("s", "b"): 1, ("a", "t"): 1, ("b", "t"): 5}
    views, comms = {"H": succ(*cap)}, [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("s", "b"), ("a", "t")} and cut.cost == 2 and cut.exact
    check(views, comms, cap, cut)


def test_loop_cheap_cut_outside_the_loop():
    """A loop h <-> b of cost 10 per edge; the two cheap edges before it tie, the later one wins."""
    cap = {("s", "pre"): 1, ("pre", "h"): 1, ("h", "b"): 10, ("b", "h"): 10, ("b", "t"): 10}
    views, comms = {"H": succ(*cap)}, [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("pre", "h")} and cut.cost == 1 and cut.exact
    check(views, comms, cap, cut)


def test_parallel_edges_into_the_contracted_source():
    """Two cuttable edges from S' into the same node become one network edge; both are cut."""
    edges = [("s", "x"), ("s", "y"), ("x", "m"), ("y", "m"), ("m", "t")]
    cap = {("x", "m"): 1, ("y", "m"): 1, ("m", "t"): 5}
    views, comms = {"H": succ(*edges)}, [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("x", "m"), ("y", "m")} and cut.cost == 2
    check(views, comms, cap, cut)


def test_residue_is_reported_and_the_other_route_still_cut():
    """s1 -> g -> t is all uncuttable (a store inside an MMA group); s2 reaches g by a cuttable
    route, which must still be cut. No NetworkXUnbounded."""
    edges = [("s1", "g"), ("g", "t"), ("s2", "x"), ("x", "g")]
    cap = {("s2", "x"): 3, ("x", "g"): 2}
    views, comms = {"H": succ(*edges)}, [C("c", ["s1", "s2"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("x", "g")} and cut.cost == 2 and cut.exact
    assert cut.residue == {"c": frozenset({("s1", "t")})}
    check(views, comms, cap, cut)
    assert not separated(views, comms, cut.edges)          # the residue pair is still open
    assert separated(views, comms, cut.edges, residue=cut.residue)


def test_plan_residue_shape():
    """st; bar.sync; wgmma.fence; st; ...; wgmma (plan's hand-derived table): the inner store is
    residue, the outer one gets a fence before wgmma.fence."""
    po = [("o_st", "i_bar"), ("i_bar", "o_bar"), ("o_bar", "i_wf"), ("i_wf", "o_wf"),
          ("o_wf", "i_st2"), ("i_st2", "o_st2"), ("o_st2", "i_mma")]
    cap = {("o_st", "i_bar"): 1, ("i_bar", "o_bar"): 1, ("o_bar", "i_wf"): 1}
    views = {"H": succ(*po)}
    comms = [C("relaxed.A", ["o_st", "o_st2"], ["i_mma"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("o_bar", "i_wf")}
    assert cut.residue == {"relaxed.A": frozenset({("o_st2", "i_mma")})}
    check(views, comms, cap, cut)


def test_forced_edge():
    """s -> a uncuttable, a -> b cuttable, b -> t uncuttable: (a, b) goes from S' into T'."""
    edges = [("s", "a"), ("a", "b"), ("b", "t"), ("s", "c"), ("c", "t")]
    cap = {("a", "b"): 7, ("s", "c"): 1, ("c", "t"): 2}
    views, comms = {"H": succ(*edges)}, [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("a", "b"), ("s", "c")} and cut.cost == 8
    assert cut.forced == {("a", "b")} and cut.exact
    check(views, comms, cap, cut)


def test_residue_loop_needs_no_fence():
    """A start inside an MMA group in a loop: the loop route back to the same sink joins only the
    residue pair, so the role-split cut (a loop fence) is pruned away, and the bound is 0."""
    edges = [("s", "t"), ("t", "y"), ("y", "z"), ("z", "t")]
    cap = {("t", "y"): 5, ("y", "z"): 5}
    views, comms = {"H": succ(*edges)}, [C("c", ["s"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == frozenset() and cut.cost == 0
    assert cut.lower_bound == 0 and cut.exact
    assert cut.residue == {"c": frozenset({("s", "t")})}
    check(views, comms, cap, cut)


def test_start_that_is_an_end_is_residue():
    edges = [("a", "b"), ("b", "t")]
    cap = {("a", "b"): 1, ("b", "t"): 1}
    views, comms = {"H": succ(*edges)}, [C("c", ["a", "t"], ["t"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("b", "t")}
    assert cut.residue == {"c": frozenset({("t", "t")})}
    check(views, comms, cap, cut)


def test_no_unbounded_flow_when_roles_overlap():
    """Every node in S' and T' at once (an uncuttable cycle through start and end) plus cuttable
    side routes: networkx must never see an infinite source -> sink path."""
    edges = [("s", "a"), ("a", "t"), ("t", "s"), ("s", "x"), ("x", "y"), ("y", "t"),
             ("s2", "x"), ("y", "t2")]
    cap = {("s", "x"): 1, ("x", "y"): 2, ("y", "t"): 3, ("s2", "x"): 4, ("y", "t2"): 5}
    views = {"H": succ(*edges)}
    comms = [C("c", ["s", "s2"], ["t", "t2"])]
    cut = solve(views, comms, cap)
    check(views, comms, cap, cut)
    assert ("s", "t") in cut.residue["c"] and ("s2", "t") not in cut.residue["c"]


def test_fixed_edges_respected():
    edges = [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]
    cap = {e: 1 for e in edges}
    views, comms = {"H": succ(*edges)}, [C("c", ["s"], ["t"])]
    fixed = frozenset({("a", "t")})
    cut = solve(views, comms, cap, fixed=fixed)
    assert cut.edges == {("b", "t")} and cut.cost == 1
    check(views, comms, cap, cut, fixed)
    # everything already fenced: nothing to cut
    cut = solve(views, comms, cap, fixed=frozenset({("a", "t"), ("b", "t")}))
    assert (cut.edges, cut.cost, cut.candidate, cut.exact) == (frozenset(), 0, "none", True)


def test_empty_commodities():
    cut = solve({"H": {}}, [], {})
    assert cut == Cut(edges=frozenset(), cost=0, candidate="none", exact=True, lower_bound=0)
    views = {"H": succ(("s", "t"))}
    cut = solve(views, [C("c", [], ["t"]), C("d", ["s"], [])], {("s", "t"): 1})
    assert (cut.edges, cut.cost, cut.candidate, cut.lower_bound) == (frozenset(), 0, "none", 0)
    assert cut.per_commodity == {"c": 0, "d": 0}


def test_bad_inputs():
    views = {"H": succ(("s", "t"))}
    with pytest.raises(ValueError):
        solve(views, [C("c", ["s"], ["t"])], {("s", "t"): 0})        # capacity 0
    with pytest.raises(ValueError):
        solve(views, [C("c", ["s"], ["t"], view="Q")], {("s", "t"): 1})
    with pytest.raises(ValueError):
        solve(views, [C("c", ["s"], ["t"]), C("c", ["s"], ["t"])], {("s", "t"): 1})


# ---- several commodities ---------------------------------------------------------------------

def shared_bottleneck():
    """sA, sB -(2)-> m -(3)-> n -> tA, tB: each alone cuts its own entry (2), together 4; the
    shared edge (m, n) costs 3."""
    edges = [("sA", "m"), ("sB", "m"), ("m", "n"), ("n", "tA"), ("n", "tB")]
    cap = {("sA", "m"): 2, ("sB", "m"): 2, ("m", "n"): 3}
    comms = [C("A", ["sA"], ["tA"]), C("B", ["sB"], ["tB"])]
    return {"H": succ(*edges)}, comms, cap


def test_merged_cut_wins():
    views, comms, cap = shared_bottleneck()
    cut = solve(views, comms, cap, merge=[("A", "B")])
    assert cut.edges == {("m", "n")} and cut.cost == 3
    assert cut.candidate == "merged:A,B"
    assert cut.lower_bound == 2 and not cut.exact       # networks share (m, n), 3 > LB
    assert cut.per_commodity == {"A": 2, "B": 2}
    check(views, comms, cap, cut)
    # without the merge group, the sequential orders give 4
    cut = solve(views, comms, cap)
    assert cut.cost == 4 and cut.candidate.startswith("seq:")
    check(views, comms, cap, cut)


def test_merge_needs_one_view():
    views, comms, cap = shared_bottleneck()
    views = {"H": views["H"], "P": views["H"]}
    comms = [comms[0], Commodity("B", "P", comms[1].starts, comms[1].ends)]
    cut = solve(views, comms, cap, merge=[("A", "B")])
    assert cut.cost == 4 and not cut.candidate.startswith("merged")


def test_read_class_sequential_wins_merged_overfences():
    """W writes, R only reads. A: W -> {wg, tma}; B: W, R -> {tma}. R reaches the read-only wgmma
    cheaply and must not be separated from it: the merged cut (W, R -> wg, tma) costs 11, the
    sequential one 2."""
    cap = {("W", "j"): 1, ("R", "j"): 10, ("j", "wg"): 10, ("j", "k"): 10, ("k", "tma"): 1}
    views = {"H": succ(*cap)}
    comms = [C("relaxed.A", ["W"], ["wg", "tma"]), C("relaxed.B", ["W", "R"], ["tma"])]
    cut = solve(views, comms, cap, merge=[("relaxed.A", "relaxed.B")])
    assert cut.edges == {("W", "j"), ("k", "tma")} and cut.cost == 2
    assert cut.candidate.startswith("seq:")
    assert cut.lower_bound == 1 and not cut.exact
    check(views, comms, cap, cut)
    # R still reaches the wgmma: no fence on the read-only route
    assert not separated(views, [C("r", ["R"], ["wg"])], cut.edges)


def test_disjoint_commodities_are_exact_by_the_sum():
    edges = [("a", "b"), ("b", "c"), ("x", "y"), ("y", "z")]
    cap = {("a", "b"): 1, ("b", "c"): 2, ("x", "y"): 3, ("y", "z"): 4}
    views = {"H": succ(*edges)}
    comms = [C("A", ["a"], ["c"]), C("B", ["x"], ["z"])]
    cut = solve(views, comms, cap)
    assert cut.edges == {("a", "b"), ("x", "y")} and cut.cost == 4
    assert cut.lower_bound == 3 and cut.exact
    check(views, comms, cap, cut)


def test_extra_candidate_wins():
    views, comms, cap = shared_bottleneck()
    cut = solve(views, comms, cap, extra={"at-use": frozenset({("m", "n")})})
    assert cut.candidate == "extra:at-use" and cut.edges == {("m", "n")} and cut.cost == 3
    check(views, comms, cap, cut)


def test_extra_that_does_not_separate_is_ignored():
    views, comms, cap = shared_bottleneck()
    cut = solve(views, comms, cap, extra={"bad": frozenset({("sA", "m")}),
                                          "uncuttable": frozenset({("n", "tA"), ("n", "tB")})})
    assert cut.cost == 4 and cut.candidate.startswith("seq:")
    check(views, comms, cap, cut)


def test_extra_is_pruned():
    """A shipped placement with a redundant fence: the prune pass drops it."""
    views, comms, cap = shared_bottleneck()
    cut = solve(views, comms, cap, extra={"shipped": frozenset({("m", "n"), ("sA", "m")})})
    assert cut.candidate == "extra:shipped" and cut.edges == {("m", "n")}


def test_multi_view_shared_edge_key():
    """A on P (program order), B on H (P plus a sync edge s2 -> a): one cut of (a, t) serves both."""
    po = [("s", "a"), ("a", "t")]
    cap = {("s", "a"): 5, ("a", "t"): 1}
    views = {"P": succ(*po), "H": succ(*po, ("s2", "a"))}
    comms = [C("strict.A", ["s"], ["t"], view="P"), C("relaxed.A", ["s2"], ["t"], view="H")]
    cut = solve(views, comms, cap)
    assert cut.edges == {("a", "t")} and cut.cost == 1 and cut.exact
    check(views, comms, cap, cut)
    # s2 does not exist in P: the commodity on P with start s2 is empty
    cut = solve(views, [C("x", ["s2"], ["t"], view="P")], cap)
    assert cut.candidate == "none"


def test_four_commodities_two_merge_groups():
    """Defensive shape: four commodities, two merge groups, each group a shared bottleneck.
    Sequential: 2 per commodity = 8; one group merged: 3 + 2 + 2 = 7; both merged: 6."""
    edges, cap = [], {}
    for g, (x, y) in enumerate((("strict.A", "strict.B"), ("issuer.A", "issuer.B"))):
        m, n = f"m{g}", f"n{g}"
        for name in (x, y):
            edges += [(f"s.{name}", m), (n, f"t.{name}")]
            cap[(f"s.{name}", m)] = 2
        edges.append((m, n))
        cap[(m, n)] = 3
    views = {"P": succ(*edges)}
    names = ["strict.A", "strict.B", "issuer.A", "issuer.B"]
    comms = [C(k, [f"s.{k}"], [f"t.{k}"], "P") for k in names]
    merge = [("strict.A", "strict.B"), ("issuer.A", "issuer.B")]
    cut = solve(views, comms, cap, merge=merge)
    check(views, comms, cap, cut)
    assert cut.edges == {("m0", "n0"), ("m1", "n1")} and cut.cost == 6
    assert cut.candidate == "merged:strict.A,strict.B;issuer.A,issuer.B"
    assert cut.lower_bound == 2 and not cut.exact
    # one merge group: that group merged, the other two sequential
    cut = solve(views, comms, cap, merge=merge[:1])
    assert cut.cost == 7 and cut.candidate.startswith("merged:strict.A,strict.B+seq:")


# ---- determinism, brute force, speed -----------------------------------------------------------

def random_instance(rng, n_nodes=8, n_edges=14, max_cut=12, p_uncut=0.25, n_comm=1):
    nodes = [("n", i) for i in range(n_nodes)]
    edges = set()
    while len(edges) < n_edges:
        u, v = rng.sample(nodes, 2)
        edges.add((u, v))
    edges = sorted(edges)
    cap = {}
    for e in edges:
        if len(cap) < max_cut and rng.random() >= p_uncut:
            cap[e] = rng.randint(1, 5)
    comms = []
    for k in range(n_comm):
        comms.append(C(f"c{k}", rng.sample(nodes, 2), rng.sample(nodes, 2)))
    return {"H": succ(*edges)}, comms, cap


def brute(views, comms, cap, residue):
    best = None
    keys = sorted(cap)
    for r in range(len(keys) + 1):
        for sub in itertools.combinations(keys, r):
            c = sum(cap[e] for e in sub)
            if best is not None and c >= best:
                continue
            if separated(views, comms, frozenset(sub), residue=residue):
                best = c
    return best


def uncuttable_pairs(views, c, cap):
    """Independent residue: (s, t) joined by uncuttable edges only, or s == t."""
    adj = {u: [v for v, _ in vs if (u, v) not in cap] for u, vs in views[c.view].items()}
    out = set()
    for s in c.starts:
        seen, todo = {s}, [s]
        while todo:
            for v in adj.get(todo.pop(), ()):
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        out |= {(s, t) for t in seen & c.ends}
    return frozenset(out)


@pytest.mark.parametrize("seed", range(60))
def test_brute_force_single(seed):
    rng = random.Random(seed)
    views, comms, cap = random_instance(rng, p_uncut=0.0 if seed % 2 else 0.3)
    cut = solve(views, comms, cap)
    check(views, comms, cap, cut)
    assert cut.residue.get("c0", frozenset()) == uncuttable_pairs(views, comms[0], cap)
    opt = brute(views, comms, cap, cut.residue)
    assert cut.lower_bound <= opt <= cut.cost
    if not cut.residue:
        assert cut.cost == opt and cut.exact
    if cut.exact:
        assert cut.cost == opt


@pytest.mark.parametrize("seed", range(40))
def test_brute_force_several(seed):
    rng = random.Random(1000 + seed)
    views, comms, cap = random_instance(rng, n_nodes=9, n_edges=16, n_comm=2 + seed % 3)
    merge = [tuple(c.name for c in comms[:2])]
    cut = solve(views, comms, cap, merge=merge)
    check(views, comms, cap, cut)
    opt = brute(views, comms, cap, cut.residue)
    assert cut.lower_bound <= opt <= cut.cost
    if cut.exact:
        assert cut.cost == opt


def test_deterministic_in_process():
    rng = random.Random(7)
    views, comms, cap = random_instance(rng, n_nodes=12, n_edges=30, n_comm=3)
    a = solve(views, comms, cap, merge=[("c0", "c1")])
    b = solve(views, comms, cap, merge=[("c0", "c1")])
    assert a == b


SCRIPT = """
import random, sys
sys.path[:0] = [{root!r}, {root!r} + "/tests"]
from test_mincut import random_instance
from fencecut.mincut import solve
out = []
for seed in range(10):
    views, comms, cap = random_instance(random.Random(seed), n_nodes=12, n_edges=30, n_comm=3)
    cut = solve(views, comms, cap, merge=[("c0", "c1")])
    out.append((sorted(map(repr, cut.edges)), cut.cost, cut.candidate, cut.lower_bound, cut.exact))
print(out)
"""


def test_deterministic_across_hash_seeds():
    """Nodes are tuples with strings, so set order changes with PYTHONHASHSEED; the result must not."""
    outs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-c", SCRIPT.format(root=ROOT)], env=env, cwd=ROOT,
                           capture_output=True, text=True, check=True)
        outs.append(p.stdout)
    assert outs[0] == outs[1]


def big_instance(seed=0, n=1500):
    """A ~3,000-edge, CFG-like graph: a chain with forward branches and loop back edges, half the
    edges cuttable, sync-like uncuttable shortcuts; four commodities of the defensive shape."""
    rng = random.Random(seed)
    nodes = [("in", i) for i in range(n)]
    edges = set()
    for i in range(n - 1):
        edges.add((nodes[i], nodes[i + 1]))
    while len(edges) < 2 * n + 100:
        i = rng.randrange(n - 1)
        j = min(n - 1, i + rng.randint(2, 40)) if rng.random() < 0.8 else max(0, i - rng.randint(1, 30))
        if i != j:
            edges.add((nodes[i], nodes[j]))
    edges = sorted(edges)
    cap = {e: rng.choice((1, 10, 100, 40)) for e in edges if rng.random() < 0.5}
    pick = lambda k: rng.sample(nodes, k)
    comms = [C("strict.A", pick(30), pick(10)), C("strict.B", pick(30), pick(10)),
             C("issuer.A", pick(20), pick(10)), C("issuer.B", pick(20), pick(10))]
    return {"H": succ(*edges)}, comms, cap


def test_speed_on_entry_sized_graph():
    views, comms, cap = big_instance()
    assert sum(len(v) for v in views["H"].values()) >= 3000 and len(cap) >= 1400
    t0 = time.perf_counter()
    cut = solve(views, comms, cap, merge=[("strict.A", "strict.B"), ("issuer.A", "issuer.B")],
                extra={"at-use": frozenset(cap)})
    dt = time.perf_counter() - t0
    check(views, comms, cap, cut)
    assert dt < 5, f"solve took {dt:.2f} s"     # about 1.2 s on the laptop
