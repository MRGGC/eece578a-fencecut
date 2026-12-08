"""Fast reachability over a fence graph (P3, `personal/p3-plan.md` D1 and D3).

networkx `subgraph_view` filters are the slow part of a search, so P3 builds plain adjacency lists
once per entry and per view, and searches those.

Views (D1):
    "H"  every edge; an instr edge carrying a two-way proxy fence that covers `space` is removed
         (the fence blocks). The Relaxed verdict and the fence classes use H.
    "G"  every edge, fences passable: "could data flow here at all?"
    "P"  H without the sync_rel / sync_acq edges: program order only (Strict and Issuer legs).

Edge levels (D3): a sync edge's weakness, used to rank a pair by the weakest layer that finds it.
    PO       0  any non-sync edge (program order, instr, arm, skip, cfg)
    SYNC     1  a sync edge of a strong (release/acquire) operation
    RELAXED  2  a sync edge flagged `relaxed` (.relaxed, complete_tx, cp.async.mbarrier.arrive)
    WARP     3  a sync edge of the warp hub (bar.warp.sync)
Remote-capable (`cluster`) sync edges are not a level: CUTLASS's ordinary empty-barrier hand-off is
a mapa arrive. They are a tag read off the witness (`via-remote-capable`).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable

import networkx as nx

PO, SYNC, RELAXED, WARP = range(4)
LEVELS = ("po", "sync", "relaxed", "warp")
VIEWS = ("H", "G", "P")
SYNC_KINDS = ("sync_rel", "sync_acq")

Succ = dict[Hashable, list[tuple[Hashable, int]]]


def edge_level(d: dict) -> int:
    """The level (PO, SYNC, RELAXED, WARP) of one edge, from its attribute dict."""
    if d["kind"] not in SYNC_KINDS:
        return PO
    if d["hub"][0] == "warp":
        return WARP
    if d["relaxed"]:
        return RELAXED
    return SYNC


def blocks(d: dict, space: str = "cta") -> bool:
    """Does this edge carry a two-way proxy fence that covers `space` (so H removes it)?"""
    return d["kind"] == "instr" and bool(d.get("fence")) and space in d["fence"]


def adjacency(g: nx.DiGraph, view: str = "H", space: str = "cta",
              keep: Callable[[Hashable, Hashable, dict], bool] | None = None) -> Succ:
    """succ[u] = [(v, level), ...] for every node of `g` (nodes without successors map to []).
    `keep(u, v, d)`, if given, drops further edges (for example a fence's own edge or a source's
    instr edge)."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")
    succ: Succ = {u: [] for u in g}
    for u, v, d in g.edges(data=True):
        if view in ("H", "P") and blocks(d, space):
            continue
        if view == "P" and d["kind"] in SYNC_KINDS:
            continue
        if keep is not None and not keep(u, v, d):
            continue
        succ[u].append((v, edge_level(d)))
    return succ


def reverse(succ: Succ) -> Succ:
    """The same edges, reversed (for backward searches)."""
    pred: Succ = {u: [] for u in succ}
    for u, out in succ.items():
        for v, level in out:
            pred.setdefault(v, []).append((u, level))
    return pred


def reach(succ: Succ, starts: Iterable[Hashable], stop: set | frozenset | None = None,
          skip: set | frozenset | None = None) -> set:
    """Every node reachable from the start nodes (included). A node in `stop` is reached but not
    expanded (a start is always expanded); an edge (u, v) in `skip` is not taken. Pass a list of
    starts: a single node is a tuple and would be iterated."""
    seen, first = set(), set()
    todo = deque()
    for s in starts:
        if s not in seen:
            seen.add(s)
            first.add(s)
            todo.append(s)
    while todo:
        u = todo.popleft()
        if stop is not None and u in stop and u not in first:
            continue
        for v, _ in succ.get(u, ()):
            if v not in seen and not (skip is not None and (u, v) in skip):
                seen.add(v)
                todo.append(v)
    return seen


def parents(succ: Succ, starts: Iterable[Hashable], stop: set | frozenset | None = None) -> dict:
    """BFS parent map from a list of start nodes (each start -> None): every key is reachable, and
    `path` gives a shortest witness. Nodes in `stop` are reached but not expanded (a start is always
    expanded). Pass a list: a single node is a tuple and would be iterated."""
    parent = {}
    todo = deque()
    for s in starts:
        if s not in parent:
            parent[s] = None
            todo.append(s)
    while todo:
        u = todo.popleft()
        if stop is not None and u in stop and parent[u] is not None:
            continue
        for v, _ in succ.get(u, ()):
            if v not in parent:
                parent[v] = u
                todo.append(v)
    return parent


def layered_reach(succ: Succ, starts: Iterable[Hashable],
                  stop: set | frozenset | None = None) -> tuple[dict, dict]:
    """Bottleneck BFS (D3) from a list of start nodes: (level, parent). level[v] is the smallest,
    over all paths from a start to v, of the largest edge level on the path; parent[v] gives a
    witness path within that level (and, among those, a shortest one). Starts have level PO and
    parent None. Nodes in `stop` are reached but not expanded (a start is always expanded).
    Pass a list: a single node is a tuple and would be iterated."""
    level, parent = {}, {}
    buckets = [deque() for _ in LEVELS]
    for s in starts:
        if s not in level:
            level[s], parent[s] = PO, None
            buckets[PO].append(s)
    done = set()
    for current in range(len(LEVELS)):
        todo = buckets[current]
        while todo:
            u = todo.popleft()
            if level[u] != current or u in done:     # improved after it was queued, or seen
                continue
            done.add(u)
            if stop is not None and u in stop and parent[u] is not None:
                continue
            for v, el in succ.get(u, ()):
                lv = max(current, el)
                if lv < level.get(v, len(LEVELS)):
                    level[v] = lv
                    parent[v] = u
                    buckets[lv].append(v)
    return level, parent


def path(parent: dict, node: Hashable) -> list:
    """The witness path start -> node from a parent map."""
    out = []
    while node is not None:
        out.append(node)
        node = parent[node]
    return out[::-1]


class Views:
    """The three adjacencies of one fence graph (and their reverses), built on first use and
    shared by check.py, readings.py and explain.py."""

    def __init__(self, g: nx.DiGraph, space: str = "cta"):
        self.g, self.space = g, space
        self._succ: dict[str, Succ] = {}
        self._pred: dict[str, Succ] = {}

    def succ(self, view: str) -> Succ:
        if view not in self._succ:
            self._succ[view] = adjacency(self.g, view, self.space)
        return self._succ[view]

    def pred(self, view: str) -> Succ:
        if view not in self._pred:
            self._pred[view] = reverse(self.succ(view))
        return self._pred[view]
