"""milp.py (P4, agent M5; `personal/p4-plan.md` D2 step 4, D9): the exact multi-commodity cut.
Hand-made graphs, a brute-force sweep, and three real entries whose mincut answer is not `exact`."""
import itertools
import pathlib
import random

import networkx as nx
import pytest

from fencecut import graph, milp, mincut
from fencecut.classify import module_symbols
from fencecut.mincut import Commodity, separated, solve
from fencecut.ptx import parse_file
from fencecut.weights import Weights

ROOT = pathlib.Path(__file__).resolve().parents[1]


def succ(*edges):
    """reach.Succ from (u, v) pairs; every node is a key."""
    out = {}
    for u, v in edges:
        out.setdefault(u, []).append((v, 0))
        out.setdefault(v, [])
    return out


def C(name, starts, ends, view="H"):
    return Commodity(name, view, frozenset(starts), frozenset(ends))


def W(static, kind=None):
    """Weights as weights.capacities builds them, from static (and kind, default 1) per edge."""
    kind = kind or {e: 1 for e in static}
    b1, b2 = 1 + len(static), 1 + sum(kind.values())
    cap = {e: static[e] * b1 * b2 + b2 + kind[e] for e in static}
    return Weights(dict(static), dict(kind), cap, b1, b2, 1, None)


def key(w, edges):
    return (w.static_of(edges), len(edges), sum(w.kind[e] for e in edges))


def check(views, comms, w, ex, fixed=frozenset(), residue=None):
    """Every result: cuttable edges only, numbers recomputed, feasible modulo residue."""
    assert ex.edges <= set(w.cap) and not (ex.edges & fixed)
    assert (ex.static, ex.count, ex.kappa) == key(w, ex.edges)
    assert separated(views, comms, ex.edges, fixed, residue)
    if ex.optimal:
        assert ex.status == "optimal" and ex.lower == ex.static


def uncuttable_pairs(views, comms, cap, fixed=frozenset()):
    """Independent residue: commodity -> (s, t) joined by uncuttable edges only, or s == t."""
    out = {}
    for c in comms:
        adj = {u: [v for v, _ in vs if (u, v) not in cap and (u, v) not in fixed]
               for u, vs in views[c.view].items()}
        pairs = set()
        for s in c.starts:
            seen, todo = {s}, [s]
            while todo:
                for v in adj.get(todo.pop(), ()):
                    if v not in seen:
                        seen.add(v)
                        todo.append(v)
            pairs |= {(s, t) for t in seen & c.ends}
        if pairs:
            out[c.name] = frozenset(pairs)
    return out


def brute(views, comms, w, residue, fixed=frozenset()):
    """The lexicographically least (static, count, kind) separating subset of cuttable edges."""
    keys = sorted(e for e in w.cap if e not in fixed)
    best = None
    for r in range(len(keys) + 1):
        for sub in itertools.combinations(keys, r):
            k = key(w, sub)
            if best is not None and k >= best[0]:
                continue
            if separated(views, comms, frozenset(sub), fixed, residue):
                best = (k, frozenset(sub))
    return best


# ---- hand-made ---------------------------------------------------------------------------------

def test_single_commodity_equals_max_flow():
    static = {("s", "a"): 5, ("s", "b"): 1, ("a", "t"): 1, ("b", "t"): 5, ("a", "b"): 2,
              ("b", "a"): 3}
    views, comms, w = {"H": succ(*static)}, [C("c", ["s"], ["t"])], W(static)
    g = nx.DiGraph()
    for (u, v), c in static.items():
        g.add_edge(u, v, capacity=c)
    value, _ = nx.minimum_cut(g, "s", "t")
    ex = milp.solve_exact(views, comms, w)
    check(views, comms, w, ex)
    assert ex.optimal and ex.static == value == 4      # s->b, a->b, a->t
    cut = solve(views, comms, w.cap)
    assert (ex.static, ex.count, ex.kappa) == w.decode(cut.cost)


def test_two_commodities_beats_every_candidate():
    """Found by a seeded search over 4,000 random 6-node instances and shrunk: the sequential
    orders and the merged cut all cost 6 after the prune pass; the optimum is 5 = {3->2, 5->0}."""
    static = {(0, 4): 2, (1, 3): 3, (2, 0): 1, (2, 1): 2, (3, 2): 4, (4, 1): 1, (5, 0): 1}
    views, w = {"H": succ(*static)}, W(static)
    comms = [C("c0", [3, 5], [1, 4]), C("c1", [0, 1], [2, 5])]
    cut = solve(views, comms, w.cap, merge=[("c0", "c1")])
    assert w.decode(cut.cost)[0] == 6 and w.decode(cut.lower_bound)[0] == 4 and not cut.exact
    ex = milp.solve_exact(views, comms, w, incumbent=cut.edges)
    check(views, comms, w, ex)
    assert ex.optimal and ex.static == 5 and ex.edges == {(3, 2), (5, 0)}
    assert brute(views, comms, w, {})[0] == (ex.static, ex.count, ex.kappa)
    assert milp.solve_exact(views, comms, w).edges == ex.edges     # same without the incumbent


def test_merged_bottleneck_and_read_class():
    """mincut's own multi-commodity examples: the MILP agrees with the winning candidate."""
    static = {("sA", "m"): 2, ("sB", "m"): 2, ("m", "n"): 3}
    views = {"H": succ(*static, ("n", "tA"), ("n", "tB"))}
    comms = [C("A", ["sA"], ["tA"]), C("B", ["sB"], ["tB"])]
    ex = milp.solve_exact(views, comms, W(static))
    assert ex.edges == {("m", "n")} and ex.static == 3 and ex.optimal
    static = {("W", "j"): 1, ("R", "j"): 10, ("j", "wg"): 10, ("j", "k"): 10, ("k", "tma"): 1}
    views = {"H": succ(*static)}
    comms = [C("relaxed.A", ["W"], ["wg", "tma"]), C("relaxed.B", ["W", "R"], ["tma"])]
    ex = milp.solve_exact(views, comms, W(static))
    assert ex.edges == {("W", "j"), ("k", "tma")} and ex.static == 2 and ex.optimal


def test_lexicographic_count_then_kind():
    """Equal static: fewer fences wins; then equal count: the lower edit kind wins."""
    static = {("s", "m"): 2, ("m", "x"): 1, ("m", "y"): 1}
    views = {"H": succ(*static, ("x", "t"), ("y", "t"))}
    comms = [C("c", ["s"], ["t"])]
    ex = milp.solve_exact(views, comms, W(static))
    assert ex.edges == {("s", "m")} and (ex.static, ex.count) == (2, 1)
    only = milp.solve_exact(views, comms, W(static), stages=("static",))
    assert only.static == 2 and only.optimal
    static = {("s", "m"): 1, ("m", "t"): 1}
    views = {"H": succ(*static)}
    ex = milp.solve_exact(views, comms, W(static, {("s", "m"): 0, ("m", "t"): 3}))
    assert ex.edges == {("s", "m")} and ex.kappa == 0
    ex = milp.solve_exact(views, comms, W(static, {("s", "m"): 4, ("m", "t"): 2}))
    assert ex.edges == {("m", "t")} and ex.kappa == 2


def test_residue():
    """s1 -> g -> t uncuttable (residue); s2's cuttable route must still be cut. A start inside a
    loop whose only route back joins its own residue pair needs no fence."""
    edges = [("s1", "g"), ("g", "t"), ("s2", "x"), ("x", "g")]
    static = {("s2", "x"): 3, ("x", "g"): 2}
    views, comms, w = {"H": succ(*edges)}, [C("c", ["s1", "s2"], ["t"])], W(static)
    ex = milp.solve_exact(views, comms, w)
    res = {"c": frozenset({("s1", "t")})}
    check(views, comms, w, ex, residue=res)
    assert ex.edges == {("x", "g")} and ex.static == 2
    edges = [("s", "t"), ("t", "y"), ("y", "z"), ("z", "t")]
    static = {("t", "y"): 5, ("y", "z"): 5}
    views, comms, w = {"H": succ(*edges)}, [C("c", ["s"], ["t"])], W(static)
    ex = milp.solve_exact(views, comms, w)
    assert ex.edges == frozenset() and ex.static == 0 and ex.optimal
    # residue for one start only: s reaches t1 uncuttably, but t2 only through a cuttable edge
    edges = [("s", "t1"), ("t1", "t2"), ("s", "a"), ("a", "t2")]
    static = {("t1", "t2"): 4, ("s", "a"): 1, ("a", "t2"): 7}
    views, comms, w = {"H": succ(*edges)}, [C("c", ["s"], ["t1", "t2"])], W(static)
    ex = milp.solve_exact(views, comms, w)
    check(views, comms, w, ex, residue={"c": frozenset({("s", "t1")})})
    assert ex.edges == {("t1", "t2"), ("s", "a")} and ex.static == 5


def test_forced_edge():
    edges = [("s", "a"), ("a", "b"), ("b", "t"), ("s", "c"), ("c", "t")]
    static = {("a", "b"): 7, ("s", "c"): 1, ("c", "t"): 2}
    views, comms, w = {"H": succ(*edges)}, [C("c", ["s"], ["t"])], W(static)
    ex = milp.solve_exact(views, comms, w)
    assert ex.edges == {("a", "b"), ("s", "c")} and ex.static == 8 and ex.info["forced"] == 1


def test_fixed_edges():
    edges = [("s", "a"), ("a", "t"), ("s", "b"), ("b", "t")]
    static = {e: 1 for e in edges}
    views, comms, w = {"H": succ(*edges)}, [C("c", ["s"], ["t"])], W(static)
    fixed = frozenset({("a", "t")})
    ex = milp.solve_exact(views, comms, w, fixed=fixed)
    check(views, comms, w, ex, fixed)
    assert ex.edges == {("b", "t")} and ex.static == 1
    ex = milp.solve_exact(views, comms, w, fixed=frozenset({("a", "t"), ("b", "t")}))
    assert (ex.edges, ex.static, ex.optimal, ex.lower) == (frozenset(), 0, True, 0)


def test_multi_view_shared_edge():
    po = [("s", "a"), ("a", "t")]
    static = {("s", "a"): 5, ("a", "t"): 1}
    views = {"P": succ(*po), "H": succ(*po, ("s2", "a"))}
    comms = [C("strict.A", ["s"], ["t"], view="P"), C("relaxed.A", ["s2"], ["t"], view="H")]
    ex = milp.solve_exact(views, comms, W(static))
    assert ex.edges == {("a", "t")} and ex.static == 1


def test_no_commodity_and_bad_inputs():
    ex = milp.solve_exact({"H": {}}, [], W({}))
    assert (ex.edges, ex.static, ex.optimal, ex.status) == (frozenset(), 0, True, "optimal")
    views = {"H": succ(("s", "t"))}
    with pytest.raises(ValueError):
        milp.solve_exact(views, [C("c", ["s"], ["t"])], W({("s", "t"): 1}), stages=("cost",))
    with pytest.raises(ValueError):
        milp.solve_exact(views, [C("c", ["s"], ["t"])], W({("s", "t"): 1}), stages=("kind",))
    with pytest.raises(ValueError):
        milp.solve_exact(views, [C("c", ["s"], ["t"], view="Q")], W({("s", "t"): 1}))


def test_no_time_returns_the_incumbent():
    static = {(0, 4): 2, (1, 3): 3, (2, 0): 1, (2, 1): 2, (3, 2): 4, (4, 1): 1, (5, 0): 1}
    views, w = {"H": succ(*static)}, W(static)
    comms = [C("c0", [3, 5], [1, 4]), C("c1", [0, 1], [2, 5])]
    inc = frozenset({(3, 2), (0, 4)})
    ex = milp.solve_exact(views, comms, w, time_limit=0, incumbent=inc)
    assert ex.edges == inc and not ex.optimal and ex.status == "time_limit" and ex.lower is None
    ex = milp.solve_exact(views, comms, w, time_limit=0)          # no incumbent: a pruned cut
    check(views, comms, w, ex)
    assert not ex.optimal
    # an incumbent that does not separate is ignored
    ex = milp.solve_exact(views, comms, w, incumbent={(5, 0)})
    assert ex.static == 5 and ex.optimal and "incumbent" in ex.info


# ---- brute-force sweep -------------------------------------------------------------------------

def random_instance(rng):
    n_nodes = rng.randint(4, 8)
    nodes = list(range(n_nodes))
    edges = set()
    for _ in range(rng.randint(n_nodes, 2 * n_nodes + 2)):
        u, v = rng.sample(nodes, 2)
        edges.add((u, v))
    edges = sorted(edges)
    static, kind = {}, {}
    for e in edges:
        if len(static) < 10 and rng.random() >= 0.2:
            static[e] = rng.choice((1, 1, 2, 3, 10, 20))
            kind[e] = rng.randint(0, 3)
    views = {"H": succ(*edges)}
    # P: drop a few edges (the sync edges of H) for a two-view instance
    p_edges = [e for e in edges if e in static or rng.random() < 0.6]
    views["P"] = succ(*p_edges)
    comms = []
    for k in range(rng.randint(1, 4)):
        comms.append(C(f"c{k}", rng.sample(nodes, rng.randint(1, 3)),
                       rng.sample(nodes, rng.randint(1, 3)), rng.choice("HP")))
    fixed = frozenset(e for e in static if rng.random() < 0.1)
    return views, comms, W(static, kind), fixed


@pytest.mark.parametrize("chunk", range(6))
def test_brute_force_sweep(chunk):
    """300 seeded instances (50 per chunk): MILP key == brute-force optimum; mincut's bound and
    cost bracket the MILP (also in the lexicographic capacity units)."""
    for seed in range(50 * chunk, 50 * chunk + 50):
        rng = random.Random(seed)
        views, comms, w, fixed = random_instance(rng)
        residue = uncuttable_pairs(views, comms, w.cap, fixed)
        ex = milp.solve_exact(views, comms, w, fixed=fixed, time_limit=5)
        check(views, comms, w, ex, fixed, residue)
        assert ex.optimal, seed
        opt, _ = brute(views, comms, w, residue, fixed)
        assert (ex.static, ex.count, ex.kappa) == opt, seed
        cut = solve(views, comms, w.cap, fixed=fixed,
                    merge=[tuple(c.name for c in comms if c.view == "H")])
        assert cut.residue == residue, seed
        lb, cost = w.decode(cut.lower_bound)[0], w.decode(cut.cost)[0]
        assert lb <= ex.static <= cost, seed
        total = sum(w.cap[e] for e in ex.edges)
        assert cut.lower_bound <= total <= cut.cost, seed
        if cut.exact:
            assert total == cut.cost, seed
        inc = milp.solve_exact(views, comms, w, fixed=fixed, incumbent=cut.edges, time_limit=5)
        assert (inc.static, inc.count, inc.kappa) == opt, seed


def test_entry_sized_graph():
    """test_mincut's 3,000-edge defensive-shaped graph: the MILP proves an optimum below
    mincut's best candidate, within the LB, in a few seconds."""
    from test_mincut import big_instance
    views, comms, cap = big_instance(0)
    w = W(dict(cap))
    cut = solve(views, comms, w.cap, merge=[("strict.A", "strict.B"), ("issuer.A", "issuer.B")])
    ex = milp.solve_exact(views, comms, w, time_limit=30, incumbent=cut.edges)
    check(views, comms, w, ex, residue=cut.residue)
    assert ex.optimal
    assert w.decode(cut.lower_bound)[0] <= ex.static <= w.decode(cut.cost)[0]
    assert ex.seconds < 15


# ---- real entries ------------------------------------------------------------------------------

def entry_graph(rel):
    mod = parse_file(ROOT / rel)
    sym = module_symbols(mod)
    graphs = [graph.build_graph(mod, f, (set(sym[0]), set(sym[1]))) for f in mod.entries()]
    return max(graphs, key=lambda fg: fg.g.number_of_edges())     # the kernel, not a reference


REAL = [
    # path, mode, operation, mincut static, mincut LB, MILP optimum
    ("corpus/out/synthetic/fig2_none.sm_90a.ptx", "strict", "repair", 44, 44, 44),
    ("corpus/out/synthetic/fig2_none.sm_90a.ptx", "defensive", "repair", 64, 44, 64),
    ("corpus/out/tilelang/issue2634_sparse.sm_90a.ptx", "strict", "repair", 400, 400, 400),
    ("corpus/out/tilelang/issue2634_sparse.sm_90a.ptx", "defensive", "repair", 432, 400, 432),
    ("corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx", "strict", "optimize", 320, 320, 320),
    ("corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx", "defensive", "optimize", 1340, 1020, 1340),
]


@pytest.mark.parametrize("rel,mode,operation,cost,lb,opt", REAL)
def test_real_entry(rel, mode, operation, cost, lb, opt):
    if not (ROOT / rel).exists():
        pytest.skip(f"{rel} not built")
    pr = milp.problem_of(entry_graph(rel), mode, operation)
    r = milp.certify(pr, time_limit=20)
    assert (r["mincut"], r["lb"]) == (cost, lb)
    assert r["proven"] and r["milp"] == opt and r["milp_lower"] == opt
    assert r["mincut_optimal"] == (cost == opt)
    # independently of mincut's incumbent
    ex = milp.solve_exact(pr.views, pr.stage1, pr.weights, time_limit=20)
    assert ex.optimal and ex.static == opt
    if pr.stage2:
        assert r["stage2"]["proven"]
