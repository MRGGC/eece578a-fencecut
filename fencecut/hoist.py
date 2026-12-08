"""At-use, hoisted out of source-free loops: the `at-use+hoist` mode (P4, `personal/p4-plan.md` D5).

The at-use walk (repair.walk) puts each target's fence on the cuttable edges nearest to the sink.
When the sink sits in a loop that no conflicting write (or read) happens in, that fence runs on
every iteration although one fence before the loop would do. For each target this module retries
the walk with every edge inside a loop L made uncuttable, so the walk passes through L and stops at
the nearest cuttable edges outside it: L's entry edge if it is critical, else the end of the block
before the loop (only critical CFG edges are cuttable).

L is taken among the loops of cfg.loops that contain the target's block, outermost first, and must
hold (in its blocks)
  - no available source of the target's class: a non-cluster source that conflicts with the target
    (a write source; for a target that writes shared memory, any source), and
  - no acquire whose sync_acq hub is available (reached in H from such a source): a fenced route
    could otherwise enter the loop through the hub, below any fence placed before the loop.
If the walk in L reports a reason (some route cannot be cut outside L), the next qualifying loop
inward is tried; if none works, the target keeps its plain at-use edges.

Every result is still an at-use walk (only with fewer cuttable edges), so it is M★-correct by the
same argument as at-use (H§4.4): a walk with no reason cuts every H route from an available node to
the sink, and fences of other targets only block more.
"""
from __future__ import annotations

from .graph import FenceGraph
from .reach import Views
from .repair import at_use_targets, classes, walk


def edge_blocks(fg: FenceGraph) -> dict[tuple, tuple[int, int]]:
    """Cuttable edge -> (block it leaves, block it enters). A gap or arm edge lies in one block;
    a cuttable cfg edge is ("edge", b, i) -> ("bin", c)."""
    out = {}
    blocks = fg.cfg.blocks
    for u, v, d in fg.g.edges(data=True):
        if not d["cuttable"]:
            continue
        if d["kind"] in ("gap", "arm"):
            out[u, v] = (d["block"], d["block"])
        elif d["kind"] == "cfg":
            b = u[1] if isinstance(u, tuple) and u[0] == "edge" else d["block"]
            if isinstance(v, tuple) and v[0] == "bin":
                c = v[1]
            elif isinstance(u, tuple) and u[0] == "edge":
                c = blocks[u[1]].succ[u[2]].dst
            else:
                continue
            out[u, v] = (b, c)
    return out


class _Loops:
    """The loops of one entry, with their inside edges and the blocks of sources and acquires."""

    def __init__(self, fg: FenceGraph, cl):
        self.fg, self.cl = fg, cl
        self.loops = fg.cfg.loops
        self.eblocks = edge_blocks(fg)
        self._inside: dict[int, frozenset] = {}
        block_of = fg.cfg.block_of
        srcs = [s for s in fg.sources if not s.cluster]
        self.src_blocks = {"w": {block_of[s.instr] for s in srcs},
                           "r": {block_of[s.instr] for s in srcs if "w" in s.rw}}
        self.acq_hubs: list[tuple[int, list]] = []          # (block, [hub nodes])
        for a in fg.acquires:
            hubs = [h for h, _, d in fg.g.in_edges(("out", a), data=True) if d["kind"] == "sync_acq"]
            if hubs:
                self.acq_hubs.append((block_of[a], hubs))

    def around(self, block: int) -> list:
        """The loops containing `block`, outermost first."""
        return sorted((L for L in self.loops if block in L.blocks), key=lambda L: (L.depth, L.id))

    def inside(self, L) -> frozenset:
        """The cuttable edges with both ends in L."""
        if L.id not in self._inside:
            self._inside[L.id] = frozenset(e for e, (b, c) in self.eblocks.items()
                                           if b in L.blocks and c in L.blocks)
        return self._inside[L.id]

    def qualifies(self, L, cls: str) -> bool:
        """No available source of the class and no acquire fed by an available hub in L."""
        if self.src_blocks[cls] & L.blocks:
            return False
        avail = self.cl.avail(cls)
        return not any(b in L.blocks and any(h in avail for h in hubs) for b, hubs in self.acq_hubs)


def hoist_targets(fg: FenceGraph, views: Views | None = None, *, uncuttable=frozenset()
                  ) -> dict[int, tuple[list[tuple], str | None, int | None]]:
    """Target instr -> (its edges, None or the reason, the id of the loop it was hoisted out of
    or None for the plain at-use edges)."""
    views = views or Views(fg.g)
    cl = classes(fg, views)
    pred = views.pred("H")
    plain = at_use_targets(fg, views, uncuttable=uncuttable, cl=cl)
    loops = _Loops(fg, cl)
    out = {}
    for t, cls in cl.targets.items():
        out[t] = (*plain[t], None)
        for L in loops.around(fg.cfg.block_of[t]):
            if not loops.qualifies(L, cls):
                continue
            edges, why = walk(fg, pred, t, cl.avail(cls), cl.starts(cls),
                              uncuttable | loops.inside(L))
            if edges and not why:
                out[t] = (edges, None, L.id)
                break
    return out


def hoist_cut(fg: FenceGraph, views: Views | None = None, *,
              uncuttable=frozenset()) -> tuple[frozenset, dict[int, str]]:
    """The at-use+hoist placement: the cuttable edges for every CTA-scope Relaxed target, and
    target instr -> reason for the targets it does not fully repair (same shape as
    repair.at_use_cut)."""
    per = hoist_targets(fg, views, uncuttable=uncuttable)
    return (frozenset(e for edges, _, _ in per.values() for e in edges),
            {t: why for t, (_, why, _) in per.items() if why})
