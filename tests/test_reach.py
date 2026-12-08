"""reach.py (P3 step 0, `personal/p3-plan.md` D1, D3): adjacency views, plain and bottleneck BFS.

The last test is the step-0 gate: one layered_reach pass gives, for every (source, sink) pair, the
same weakest layer as four separate searches over graph.view (program order, + strong sync,
+ relaxed, + warp), on Figure 2 and two litmus files.
"""
import glob
import os

import networkx as nx
import pytest

from fencecut import graph, reach
from fencecut.classify import module_symbols
from fencecut.ptx import parse_file
from fencecut.reach import PO, RELAXED, SYNC, WARP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def edge(g, u, v, kind="gap", **attrs):
    g.add_edge(u, v, kind=kind, cuttable=kind == "gap", forbidden=None, guard=None, **attrs)


def sync(g, u, v, hub=("bar", 0), relaxed=False, cluster=False, kind="sync_rel"):
    edge(g, u, v, kind, hub=hub, relaxed=relaxed, cluster=cluster)


def toy():
    """s -> f(fence) -> r --sync--> hub --sync--> a -> t, plus a warp-hub bypass s -> w -> t."""
    g = nx.DiGraph()
    edge(g, "s", ("in", 1))
    edge(g, ("in", 1), ("out", 1), "instr", fence=frozenset({"cta"}))
    edge(g, ("out", 1), "r")
    sync(g, "r", "hub")
    sync(g, "hub", "a", kind="sync_acq")
    edge(g, "a", "t")
    sync(g, "s", "whub", hub=("warp",))
    sync(g, "whub", "t", hub=("warp",), kind="sync_acq")
    return g


def test_edge_levels():
    g = nx.DiGraph()
    edge(g, 1, 2)
    sync(g, 2, 3)
    sync(g, 3, 4, relaxed=True)
    sync(g, 4, 5, hub=("warp",))
    sync(g, 5, 6, hub=("warp",), relaxed=True)
    sync(g, 6, 7, cluster=True)
    levels = [reach.edge_level(g[u][v]) for u, v in g.edges]
    assert levels == [PO, SYNC, RELAXED, WARP, WARP, SYNC]   # remote-capable is a tag, not a level


def test_views():
    g = toy()
    h, gg, p = (reach.adjacency(g, v) for v in ("H", "G", "P"))
    assert ("out", 1) not in [v for v, _ in h[("in", 1)]]          # the fence blocks in H
    assert ("out", 1) in [v for v, _ in gg[("in", 1)]]             # passable in G
    assert not p["r"] and not p["s"][1:] and p["s"] == [(("in", 1), PO)]   # P drops every sync edge
    with pytest.raises(ValueError):
        reach.adjacency(g, "Q")


def test_reach_stop_skip_and_reverse():
    g = toy()
    gg = reach.adjacency(g, "G")
    assert "t" in reach.reach(gg, ["s"])
    assert "t" not in reach.reach(gg, ["s"], stop={"r", "whub"})
    assert "t" in reach.reach(gg, ["r"], stop={"r"})                # a start is always expanded
    assert "t" not in reach.reach(gg, ["s"], skip={("hub", "a"), ("whub", "t")})
    back = reach.reach(reach.reverse(gg), ["t"])
    assert {"s", "r", "a", "hub", "whub"} <= back


def test_layered_reach_prefers_the_strong_route():
    g = toy()
    level, parent = reach.layered_reach(reach.adjacency(g, "G"), ["s"])
    assert level["t"] == SYNC                                       # via the fence, bar hub
    assert reach.path(parent, "t") == ["s", ("in", 1), ("out", 1), "r", "hub", "a", "t"]
    level, parent = reach.layered_reach(reach.adjacency(g, "H"), ["s"])
    assert level["t"] == WARP                                       # the fence blocks: only the warp hub
    assert reach.path(parent, "t") == ["s", "whub", "t"]


def test_layered_reach_improves_a_queued_node():
    g = nx.DiGraph()
    sync(g, "s", "x", hub=("warp",))        # x first seen at WARP ...
    edge(g, "s", "y")
    edge(g, "y", "x")                       # ... then at PO, later in the same bucket
    edge(g, "x", "t")
    level, parent = reach.layered_reach(reach.adjacency(g, "G"), ["s"])
    assert level["x"] == PO and level["t"] == PO
    assert reach.path(parent, "t") == ["s", "y", "x", "t"]


def test_parents_and_stop():
    g = toy()
    parent = reach.parents(reach.adjacency(g, "G"), ["s"], stop={"hub"})
    assert "hub" in parent and "a" not in parent
    assert reach.path(parent, "hub")[0] == "s"


def test_views_cache():
    v = reach.Views(toy())
    assert v.succ("H") is v.succ("H") and v.pred("G") is v.pred("G")


# ---- step-0 gate: one bottleneck pass == four view passes

FILES = ["corpus/out/synthetic/fig2_*.sm_90a.ptx", "corpus/out/litmus/war.sm_90a.ptx",
         "corpus/out/litmus/mpa.sm_90a.ptx"]


def layered_by_views(fg, src_node):
    """Weakest layer per node, from four graph.view searches (the P2 way)."""
    out = {}
    for level in reversed(range(len(reach.LEVELS))):
        h = graph.view(fg, sync=level > PO, keep_sync=lambda d, L=level: reach.edge_level(d) <= L)
        for node in graph._bfs(h, src_node):
            out[node] = level
    return out


@pytest.mark.parametrize("pattern", FILES)
def test_layered_reach_equals_view_passes(pattern):
    paths = sorted(glob.glob(os.path.join(ROOT, pattern)))
    assert paths
    checked = 0
    for p in paths:
        mod = parse_file(p)
        symbols = module_symbols(mod)
        for f in mod.entries()[:40]:
            fg = graph.build_graph(mod, f, (set(symbols[0]), set(symbols[1])))
            h = reach.adjacency(fg.g, "H")
            for src in fg.sources:
                level, parent = reach.layered_reach(h, [src.node])
                want = layered_by_views(fg, src.node)
                for sk in fg.sinks:
                    assert level.get(sk.node) == want.get(sk.node), (f.name, src.instr, sk.instr)
                    if sk.node in level:
                        walk = reach.path(parent, sk.node)
                        assert walk[0] == src.node and walk[-1] == sk.node
                        worst = max((reach.edge_level(fg.g[u][v]) for u, v in zip(walk, walk[1:])),
                                    default=PO)
                        assert worst == level[sk.node]
                        checked += 1
    assert checked > 0
