"""Minimum-cost cuts for several commodities on one fence graph (P4, `personal/p4-plan.md` D2).

Interface frozen 2026-12-04 (P4 step 0). This module knows nothing about PTX: it sees adjacency
lists (reach.Succ: node -> [(succ, level)]), named views, commodities and integer capacities.

    A commodity is (name, view, starts, ends): after the cut, no start may reach an end in its view.
    An edge (u, v) is cuttable iff it is a key of `capacity` (a positive int); every other edge is
    uncuttable. One edge key means the same program point in every view (P is H without sync
    edges, so their program-order edges are shared): cutting it cuts it in every view.

solve() (to be implemented by agent M1):
  1. Remove the `fixed` edges (already fenced) from every view.
  2. Per commodity: prune to nodes reachable from a start and reaching an end.
  3. Role split (residue): S' = nodes a start reaches over uncuttable edges only; T' = nodes that
     reach an end over uncuttable edges only. Edges leaving S' start at the super-source, edges
     entering T' end at the super-sink. An uncuttable edge from S' into T' is residue: dropped,
     and its (start, end) pairs reported in Cut.residue. A cuttable one is forced into the cut.
  4. One commodity: one max flow (networkx), the sink-side minimum cut (the latest one). Exact.
     (With several commodities, equal-cost candidates are ranked by edge count, then sorted
     repr: "latest position" holds exactly only for one commodity.)
  5. Several: candidates = each commodity in turn with the earlier cut edges fixed, in every order;
     each group in `merge` solved as one commodity (union of starts and ends; same view only);
     every edge set in `extra` that separates all commodities. Each candidate goes through a prune
     pass (drop an edge, most expensive first, while every commodity stays separated). The
     cheapest wins. lower_bound = the largest single-commodity min cut; if the commodities' pruned
     networks share no cuttable edge, the sum of their cuts is exact. exact = (cost == lower_bound)
     or that disjointness.
  6. Never return a cut that leaves a non-residue start -> end path open (assert it).
Weakly connected components may be solved separately (an optimisation, same result).
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import permutations

import networkx as nx
from networkx.algorithms.flow import boykov_kolmogorov

Edge = tuple[Hashable, Hashable]


@dataclass(frozen=True)
class Commodity:
    name: str                     # e.g. 'relaxed.A', 'strict.B', 'issuer.A', 'strict.extra'
    view: str                     # key into solve()'s `views`, e.g. 'H' or 'P'
    starts: frozenset             # graph nodes
    ends: frozenset               # graph nodes


@dataclass
class Cut:
    edges: frozenset              # the chosen cuttable edges (u, v); forced edges included
    cost: int                     # sum of capacity over `edges`
    lower_bound: int              # max over commodities of its own minimum cut (0 if none)
    exact: bool                   # cost is provably minimal (see the module docstring)
    candidate: str                # 'none' (nothing to cut) | 'single' | 'seq:<names>' | 'merged:<names>'
                                  # | 'extra:<key>'
    residue: dict[str, frozenset] = field(default_factory=dict)   # commodity -> {(start, end)}
    forced: frozenset = frozenset()                               # cuttable edges from S' into T'
    per_commodity: dict[str, int] = field(default_factory=dict)  # commodity -> its own min cut


# ---------------------------------------------------------------------------------------------
# Implementation notes (agent M1, 2026-12-04).
#
# Residue is a set of (start, end) pairs: exactly the pairs joined by a path of uncuttable edges
# (with `fixed` removed), plus (s, s) for a node that is both a start and an end. The pairs that a
# role-split residue edge joins are these pairs, so they are computed per start directly.
#
# Role split. With S' and T' as in step 3, each network edge comes from one graph edge (u, v):
#   u in T' only (not S')  -> dropped: every route through u is already cut before u;
#   v in S' only (not T')  -> dropped: every route through v is cut after v;
#   tail = SOURCE if u in S' else u; head = SINK if v in T' else v (a node in both plays the
#   source for its out-edges and the sink for its in-edges);
#   SOURCE -> SINK: cuttable = forced, uncuttable = residue (dropped).
# An uncuttable edge out of S' ends in S', and one into T' starts in T', so every network edge
# touching SOURCE or SINK is cuttable (finite): no infinite SOURCE -> SINK path exists.
# Cutting the network separates every non-residue pair: on any open start -> end path that has a
# cuttable edge, take k = the last S' node at or before the last cuttable edge and m = the first
# T' node after k; the segment k..m is a network path (or a forced edge).
#
# Bounds. The role-split network can demand more than the pairs need (a start inside an MMA group
# in a loop: the loop route back to the same sink joins only a residue pair). So with residue, a
# commodity's role-split min cut is a feasible cut but not a lower bound; its bound is instead the
# larger of the min cuts of (starts with no residue pair -> all ends) and (all starts -> ends with
# no residue pair), both residue-free sub-demands. Every candidate goes through the prune pass
# (pair semantics), the single-commodity one included; without residue that pass is a no-op.
# exact = cost == lower_bound, or the commodities' networks share no cuttable edge and cost ==
# the sum of their bounds. With no residue this is the docstring's rule.
# ---------------------------------------------------------------------------------------------

MAX_FLOWS = 60          # soft budget: stop adding candidate orders once this many flows ran
FLOW_FUNC = boykov_kolmogorov   # same (unique) sink-side cut as preflow_push, about 2x faster here


class _Terminal:
    """A super-source or super-sink: a fresh object, equal only to itself."""
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"<{self.name}>"


def _key(x) -> str:
    return repr(x)


def _sorted(xs) -> list:
    return sorted(xs, key=_key)


def _strip(succ: Mapping, removed: frozenset) -> dict:
    """Plain adjacency node -> [succ] with the `removed` edges dropped; every node is a key."""
    out: dict = {}
    for u, vs in succ.items():
        lst = out.setdefault(u, [])
        for v, *_ in vs:
            if (u, v) not in removed:
                lst.append(v)
            out.setdefault(v, [])
    return out


def _bfs(adj: Mapping, starts, skip: frozenset | set = frozenset()) -> set:
    seen = set(starts)
    todo = list(seen)
    while todo:
        u = todo.pop()
        for v in adj.get(u, ()):
            if v not in seen and (u, v) not in skip:
                seen.add(v)
                todo.append(v)
    return seen


def _extend(adj: Mapping, seen: set, start, skip) -> None:
    """Grow `seen` (closed under `adj` minus `skip`) by everything `start` reaches."""
    if start in seen:
        return
    seen.add(start)
    todo = [start]
    while todo:
        x = todo.pop()
        for y in adj.get(x, ()):
            if y not in seen and (x, y) not in skip:
                seen.add(y)
                todo.append(y)


class _Prep:
    """One commodity on its pruned subgraph (step 2) with its role split (step 3)."""

    def __init__(self, name: str, view: str, adj: Mapping, starts, ends, capacity: Mapping):
        self.name, self.view = name, view
        radj: dict = {}
        for u, vs in adj.items():
            for v in vs:
                radj.setdefault(v, []).append(u)
        fwd = _bfs(adj, starts)         # a start that is also an end is kept, even off the graph
        bwd = _bfs(radj, ends)
        nodes = fwd & bwd
        self.starts = frozenset(s for s in starts if s in nodes)
        self.ends = frozenset(t for t in ends if t in nodes)
        self.active = bool(self.starts) and bool(self.ends)
        # edges of the pruned subgraph, in a deterministic order
        self.edges: list = [(u, v) for u in _sorted(nodes) for v in adj.get(u, ()) if v in nodes]
        self.adj: dict = {}
        self.radj: dict = {}
        for u, v in self.edges:
            self.adj.setdefault(u, []).append(v)
            self.radj.setdefault(v, []).append(u)
        self.cuttable = frozenset(e for e in self.edges if e in capacity)
        uadj: dict = {}
        uradj: dict = {}
        for u, v in self.edges:
            if (u, v) not in capacity:
                uadj.setdefault(u, []).append(v)
                uradj.setdefault(v, []).append(u)
        self.S = _bfs(uadj, self.starts)
        self.T = _bfs(uradj, self.ends)
        # residue pairs: start -> ends it reaches over uncuttable edges only
        self.allowed: dict = {}
        for s in self.starts:
            if s in self.T:
                r = _bfs(uadj, [s]) & self.ends
                if r:
                    self.allowed[s] = frozenset(r)
        self.residue = frozenset((s, t) for s, ts in self.allowed.items() for t in ts)
        self.free_starts = [s for s in _sorted(self.starts) if s not in self.allowed]
        self.res_starts = [s for s in _sorted(self.starts) if s in self.allowed]
        self.forced = frozenset(e for e in self.cuttable if e[0] in self.S and e[1] in self.T)

    def separated(self, removed) -> bool:
        """Pair semantics: with `removed` cut, no start reaches an end outside its residue."""
        if not self.active:
            return True
        if self.free_starts:
            if _bfs(self.adj, self.free_starts, removed) & self.ends:
                return False
        for s in self.res_starts:
            if not (_bfs(self.adj, [s], removed) & self.ends) <= self.allowed[s]:
                return False
        return True

    def frontier(self, removed) -> list:
        """With `removed` cut (and assumed separated): pairs (forward set, backward set) such that
        uncutting an edge (u, v) reopens a forbidden pair iff u in fwd and v in bwd for one pair."""
        if not self.active:
            return []
        out = []
        if self.free_starts:
            out.append((_bfs(self.adj, self.free_starts, removed),
                        _bfs(self.radj, self.ends, _Rev(removed))))
        for s in self.res_starts:
            forbidden = self.ends - self.allowed[s]
            if forbidden:
                out.append((_bfs(self.adj, [s], removed), _bfs(self.radj, forbidden, _Rev(removed))))
        return out


class _Rev:
    """`(v, u) in _Rev(edges)` iff (u, v) in edges: a skip set for searches on reversed edges."""
    __slots__ = ("edges",)

    def __init__(self, edges):
        self.edges = edges

    def __contains__(self, e) -> bool:
        return (e[1], e[0]) in self.edges


class _Solver:
    def __init__(self, views: Mapping, commodities: Sequence[Commodity], capacity: Mapping,
                 fixed: frozenset):
        names = [c.name for c in commodities]
        if len(set(names)) != len(names):
            raise ValueError(f"commodity names must be unique: {names}")
        for e, c in capacity.items():
            if not (isinstance(c, int) and c > 0):
                raise ValueError(f"capacity of {e!r} must be a positive int, got {c!r}")
        self.capacity = capacity
        self.fixed = frozenset(fixed)
        self._adj: dict = {}
        self._views = views
        self.flows = 0
        self._memo: dict = {}
        self.preps = {c.name: self.prep(c) for c in commodities}

    def adj(self, view: str) -> dict:
        if view not in self._adj:
            if view not in self._views:
                raise ValueError(f"unknown view {view!r}; have {sorted(self._views)}")
            self._adj[view] = _strip(self._views[view], self.fixed)
        return self._adj[view]

    def prep(self, c: Commodity) -> _Prep:
        return self.make(c.name, c.view, c.starts, c.ends)

    def make(self, name: str, view: str, starts, ends) -> _Prep:
        p = _Prep(name, view, self.adj(view), starts, ends, self.capacity)
        p.uid = self._uid = getattr(self, "_uid", 0) + 1
        return p

    def cost(self, edges) -> int:
        return sum(self.capacity[e] for e in edges)

    # -- one max flow -----------------------------------------------------------------------
    def cut(self, p: _Prep, removed: frozenset = frozenset()) -> frozenset:
        """The sink-side minimum role-split cut of one commodity, with the cuttable edges in
        `removed` already cut (memoised on the part of `removed` that touches the commodity)."""
        if not p.active:
            return frozenset()
        removed = removed & p.cuttable
        key = (p.uid, removed)
        if key in self._memo:
            return self._memo[key][1]
        src, snk = _Terminal("source"), _Terminal("sink")
        cap: dict = {}             # network edge -> summed capacity (None = infinite)
        members: dict = {}         # network edge -> graph edges
        forced = []
        S, T, capacity = p.S, p.T, self.capacity
        for u, v in p.edges:
            if (u, v) in removed:
                continue
            if u in T and u not in S:
                continue
            if v in S and v not in T:
                continue
            a = src if u in S else u
            b = snk if v in T else v
            c = capacity.get((u, v))
            if a is src and b is snk:
                if c is not None:
                    forced.append((u, v))
                continue                        # uncuttable: residue
            if c is None:
                assert a is not src and b is not snk, "infinite edge at a terminal"
                cap[(a, b)] = None
            elif (a, b) not in cap:
                cap[(a, b)] = c
            elif cap[(a, b)] is not None:
                cap[(a, b)] += c
            members.setdefault((a, b), []).append((u, v))
        chosen = set(forced)
        # keep only network edges on a source -> sink path (earlier cuts strand some)
        nfwd: dict = {}
        nbwd: dict = {}
        for a, b in cap:
            nfwd.setdefault(a, []).append(b)
            nbwd.setdefault(b, []).append(a)
        live = _bfs(nfwd, [src]) & _bfs(nbwd, [snk])
        cap = {(a, b): c for (a, b), c in cap.items() if a in live and b in live}
        if snk in live:
            g = nx.DiGraph()
            g.add_node(src)
            g.add_node(snk)
            for (a, b), c in cap.items():
                if c is None:
                    g.add_edge(a, b)
                else:
                    g.add_edge(a, b, capacity=c)
            self.flows += 1
            value, (_, sink_side) = nx.minimum_cut(g, src, snk, capacity="capacity",
                                                  flow_func=FLOW_FUNC)
            total = 0
            for (a, b), c in cap.items():
                if a not in sink_side and b in sink_side:
                    assert c is not None, f"min cut crosses an uncuttable edge {(a, b)!r}"
                    total += c
                    chosen.update(members[(a, b)])
            assert total == value, f"cut capacity {total} != flow value {value}"
        out = frozenset(chosen)
        self._memo[key] = (self.cost(out), out)
        return out

    def seq(self, preps: Sequence[_Prep], base: frozenset = frozenset()) -> frozenset:
        cur = base
        for p in preps:
            cur = cur | self.cut(p, cur)
        return cur

    # -- feasibility and pruning ------------------------------------------------------------
    def separated(self, preps: Sequence[_Prep], edges) -> bool:
        return all(p.separated(edges) for p in preps)

    def prune(self, preps: Sequence[_Prep], edges: frozenset) -> frozenset:
        """Drop edges, most expensive first, while every commodity stays separated (pair
        semantics). Dropping (u, v) reopens a commodity iff u is in one of its forward sets and v
        in the matching backward set (`_Prep.frontier`), so a drop is tested in O(1)."""
        cur = set(edges)
        state = {p.uid: p.frontier(frozenset(cur)) for p in preps}
        for e in sorted(edges, key=lambda e: (-self.capacity[e], _key(e))):
            u, v = e
            hit = [p for p in preps if e in p.cuttable]
            if any(u in f and v in b for p in hit for f, b in state[p.uid]):
                continue
            cur.discard(e)
            for p in hit:                     # the sets only grow: extend them through (u, v)
                for f, b in state[p.uid]:
                    if u in f:
                        _extend(p.adj, f, v, cur)
                    if v in b:
                        _extend(p.radj, b, u, _Rev(cur))
        return frozenset(cur)

    # -- bounds -----------------------------------------------------------------------------
    def bound(self, p: _Prep) -> int:
        """A lower bound on the commodity's pair-semantics optimum (see the notes above)."""
        if not p.active:
            return 0
        if not p.residue:
            return self.cost(self.cut(p))
        best = 0
        free_ends = p.ends - {t for _, t in p.residue}
        for starts, ends in ((frozenset(p.free_starts), p.ends), (p.starts, free_ends)):
            if starts and ends:
                q = self.make(p.name, p.view, starts, ends)
                assert not q.residue
                best = max(best, self.cost(self.cut(q)))
        return best


def solve(views: Mapping[str, Mapping], commodities: Sequence[Commodity],
          capacity: Mapping[Edge, int], *, fixed: frozenset = frozenset(),
          merge: Sequence[tuple[str, ...]] = (),
          extra: Mapping[str, frozenset] | None = None) -> Cut:
    """The cheapest found set of cuttable edges separating every commodity (module docstring).
    `views`: view name -> adjacency (reach.Succ). `capacity`: cuttable edge -> positive int.
    `fixed`: edges already fenced (blocking, not part of the result, cost 0). `merge`: groups of
    commodity names that may be solved as one. `extra`: named candidate edge sets (at-use, the
    shipped placement), used only if they separate every commodity."""
    sv = _Solver(views, commodities, capacity, fixed)
    preps = [sv.preps[c.name] for c in commodities]
    active = [p for p in preps if p.active]
    residue = {p.name: p.residue for p in preps if p.residue}
    if not active:
        return Cut(edges=frozenset(), cost=0, lower_bound=0, exact=True, candidate="none",
                   residue=residue, per_commodity={c.name: 0 for c in commodities})

    own = {p.name: sv.cut(p) for p in active}
    per_commodity = {c.name: sv.cost(own.get(c.name, ())) for c in commodities}
    bounds = {p.name: sv.bound(p) for p in active}
    lower_bound = max(bounds.values())

    cands: list[tuple[str, frozenset]] = []
    if len(active) == 1:
        cands.append(("single", own[active[0].name]))
    else:
        for order in permutations(active):
            if sv.flows > MAX_FLOWS and cands:
                break
            cands.append(("seq:" + ",".join(p.name for p in order), sv.seq(order)))
        groups = []
        by_name = {p.name: p for p in active}
        for group in merge:
            members = [by_name[n] for n in dict.fromkeys(group) if n in by_name]
            if len(members) < 2 or len({p.view for p in members}) != 1:
                continue
            m = sv.make("+".join(p.name for p in members), members[0].view,
                        frozenset().union(*(p.starts for p in members)),
                        frozenset().union(*(p.ends for p in members)))
            groups.append((members, m))
        for members, m in groups:
            label = "merged:" + ",".join(p.name for p in members)
            rest = [p for p in active if p not in members]
            base = sv.cut(m)
            if not rest:
                cands.append((label, base))
            for order in permutations(rest):
                cands.append((label + "+seq:" + ",".join(p.name for p in order),
                              sv.seq(order, base)))
                if sv.flows > MAX_FLOWS:
                    break
        if len(groups) >= 2:
            # every group merged at once (the groups in each order), then the rest
            used = {p.name for members, _ in groups for p in members}
            if len(used) == sum(len(members) for members, _ in groups):   # no shared member
                rest = [p for p in active if p.name not in used]
                for gorder in permutations(groups):
                    label = "merged:" + ";".join(",".join(p.name for p in members)
                                                 for members, _ in gorder)
                    base = sv.seq([m for _, m in gorder])
                    for order in permutations(rest) if rest else [()]:
                        cands.append((label + ("+seq:" + ",".join(p.name for p in order)
                                               if order else ""), sv.seq(order, base)))
                    if sv.flows > MAX_FLOWS:
                        break
    for key in sorted(extra or {}):
        edges = frozenset(e for e in extra[key] if e in capacity and e not in sv.fixed)
        if sv.separated(active, edges):
            cands.append(("extra:" + key, edges))

    best = None
    pruned: dict = {}
    for i, (label, edges) in enumerate(cands):
        assert sv.separated(active, edges), f"candidate {label} does not separate"
        if edges not in pruned:
            pruned[edges] = sv.prune(active, edges)
        e = pruned[edges]
        rank = (sv.cost(e), len(e), sorted(map(_key, e)), i)
        if best is None or rank < best[0]:
            best = (rank, label, e)
    (cost, *_), label, edges = best

    sep = all(p.separated(edges) for p in active)
    assert sep and separated(views, commodities, edges, sv.fixed, residue), \
        "the chosen cut leaves a non-residue start -> end path open"

    shared = set()
    disjoint_nets = True
    for p in active:
        if shared & p.cuttable:
            disjoint_nets = False
            break
        shared |= p.cuttable
    exact = cost == lower_bound or (disjoint_nets and cost == sum(bounds.values()))
    forced = frozenset().union(*(p.forced for p in active)) & edges
    return Cut(edges=edges, cost=cost, lower_bound=lower_bound, exact=exact, candidate=label,
               residue=residue, forced=forced, per_commodity=per_commodity)


def separated(views: Mapping[str, Mapping], commodities: Sequence[Commodity], cut: frozenset,
              fixed: frozenset = frozenset(), residue: Mapping[str, frozenset] | None = None) -> bool:
    """True if, with `cut` and `fixed` removed from every view, no start of any commodity reaches
    one of its ends, apart from the (start, end) pairs listed in `residue`."""
    removed = frozenset(cut) | frozenset(fixed)
    residue = residue or {}
    adjs: dict = {}
    for c in commodities:
        if c.view not in adjs:
            adjs[c.view] = _strip(views[c.view], removed)
        adj = adjs[c.view]
        allowed: dict = {}
        for s, t in residue.get(c.name, ()):
            allowed.setdefault(s, set()).add(t)
        free = [s for s in c.starts if s not in allowed]
        if free and _bfs(adj, free) & c.ends:
            return False
        for s, ok in allowed.items():
            if s in c.starts and not (_bfs(adj, [s]) & c.ends) <= ok:
                return False
    return True
