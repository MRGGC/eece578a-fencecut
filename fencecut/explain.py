"""Explanations attached to a check.Report (P3, `personal/p3-plan.md` D5, D6, D7).

Interface frozen 2026-12-03 (P3 step 0). Graphs (reach.py): H = fences block, G = fences passable.

Fence classes (D5), for each two-way proxy fence F (fg.fences):
    not-cta      F does not cover 'cta' (.global, or .shared::cluster only)
    one-way      a one-way half (F.uni): not credited in v1
    needed       with A = backward reach from in(F) and D = forward reach from out(F), some
                 conflicting (s, t) with s.node in A and t.node in D is joined in H with F's own
                 instr edge passable (the other fences still block): F carries a real pair
                 (= the owned set of §B4)
    shadowed     joined only in G: other fences already cover every route through F
    unexplained  not even in G: F is on no source -> sink path
  Reason, by a scan of F's block: 'mbarrier.init neighbour', 'after bulk_wait', 'no source before'.

alt-route-fenced (D6), a hint and never a pass: for (s, t), some fence F covering 'cta' has
    s.node ~> in(F) in G without the instr edges of s and t, and out(F) ~> t.node in G without the
    instr edge of s. First-instance semantics: the plain s ~> F ~> t test is vacuous in loops.

reg-consumed (D7): a forward may-analysis over the CFG of pending shared-memory loads. A load is
    generated at the source instruction and killed by any use or redefinition of one of its
    destination registers (classify.destinations). A read source is 'reg-consumed' at a release or
    sink when it is not pending there on any path. PTX-level only (ptxas may reorder): a hint.

Triage hint (D7), first match wins:
    1 'cluster'           finding.scope == 'cluster'
    2 'unresolved-sync'   layer 'relaxed' or 'warp', or a wildcard hub ('?' key or an unknown
                          call) on the witness. Not when every source is a cpasync_mbar source and
                          the only relaxed edge is its own completion edge (added 2026-12-03)
    3 'one-location'      'one-location-only' in tags
    4 'model-only'        a tmem_alloc source; a cpasync_* source after an observed completion;
                          or every read source 'reg-consumed'
    5 'hardware-window?'  everything else (always confirmed by hand)

Implementation notes (P3 step 4, 2026-12-03):
  - Fence classes: four BFS per two-way 'cta' fence at most (H backward and forward; G only when
    H does not join). F's own edge is absent from H, which is right: a simple path through F
    reaches in(F) once, so its prefix and suffix avoid F's edge. The reason is given only for
    'shadowed' and 'unexplained' fences, first match in the order above:
        'mbarrier.init neighbour'  an mbarrier.init within 3 instructions before or after F, in
                                   program-text order (so across a block boundary too);
        'after bulk_wait'          a cp.async.bulk.wait_group* earlier in F's block with no source
                                   instruction in between (or, if F's block holds neither, the
                                   instruction just before the block);
        'no source before'         no source node reaches in(F) in G.
    Note: in a loop a fence that sits just before an acquire is still 'needed' when a source of
    the previous iteration reaches it (D5 is the plain s ~> F ~> t test, not first-instance).
  - alt-route: a fence F that covers the space (two-way, predicated ones included: a route
    through in(F) -> out(F) runs F). Leg 1 is a forward BFS tree from s.node in G without s's
    instr edge (one per source; t's instr edge only matters when the tree path to in(F) uses it,
    and then one BFS without both edges is run, per (s, t)). Leg 2 is a backward BFS tree from
    t.node in G (one per target; s's instr edge matters only when the tree path from out(F) uses
    it, and then one backward BFS without it, per (t, s)). Fences are tried in fg.fences order; the
    first that passes is returned. Control-flow alternatives: with `@p` an if/else where only one
    arm fences, every s -> t route through the fenced arm passes F, so the definition fires (the
    rule cannot tell executions apart, D6: "control-flow alternatives are different executions";
    that is why it is a display hint only).
  - reg-consumed: block-level gen/kill dataflow (OUT = (IN - KILL_b) | GEN_b), then a scan inside
    each block. The registers an instruction touches are every register token of its operands plus
    its guard predicate: a use or a redefinition both kill, and a predicated use counts. A vector
    load `{%r1, %r2}` is consumed at the first use of ANY of its destination registers (a load is
    complete when its registers are consumed; PTX gives no per-element completion, and the first
    use makes the core wait on the whole load in practice). A read source with no destination
    register is never killed (pending everywhere: no tag). At a load, kill comes before gen, so a
    load whose own address uses an older load's register consumes it. The state reported for a
    release or sink k is taken after k's own operand uses: a release or issue that reads the loaded
    register (an arrive on an mbarrier address loaded from shared memory) cannot run before the load
    completes, so the load is not pending at it. A load whose registers are never used (a dead
    load) stays pending everywhere after it.
  - annotate: a finding is 'reg-consumed' when every source is a plain read source and none is
    pending at any of its hand-offs. The hand-offs of a source are the releases at which a
    program-order (P) search from s.node stops first, plus the finding's target if that search
    reaches it before any release; for a 'handoff' finding, its target release. This contains the
    first release on the witness (the witness prefix before its first release is in P) and also
    covers the other merged sources, which have no witness of their own. A source with no hand-off
    found is not consumed.
"""
from __future__ import annotations

from collections import deque

from .check import FenceInfo, Finding, conflict_class
from .classify import TOKEN, destinations
from .graph import FenceGraph, Sink, Source, n_in, n_out
from .reach import LEVELS, Views, edge_level, reach

MBAR_INIT_WINDOW = 3
MODEL_ONLY_KINDS = frozenset({"tmem_alloc", "cpasync_wait", "cpasync_mbar"})


# ---------------------------------------------------------------------------------- fence classes

def fence_classes(fg: FenceGraph, views: Views | None = None) -> list[FenceInfo]:
    """One FenceInfo per fg.fences entry, in order (see the module docstring)."""
    views = views if views is not None else Views(fg.g)
    space = views.space
    out: list[FenceInfo] = []
    for f in fg.fences:
        if f.uni:
            out.append(FenceInfo(f.instr, "one-way"))
            continue
        if space not in f.covers:
            out.append(FenceInfo(f.instr, "not-cta"))
            continue
        start_in, start_out = [n_in(f.instr)], [n_out(f.instr)]
        if _joins(fg, reach(views.pred("H"), start_in), reach(views.succ("H"), start_out)):
            out.append(FenceInfo(f.instr, "needed"))
            continue
        before = reach(views.pred("G"), start_in)
        cls = "shadowed" if _joins(fg, before, reach(views.succ("G"), start_out)) else "unexplained"
        out.append(FenceInfo(f.instr, cls, _reason(fg, f.instr, before)))
    return out


def _joins(fg: FenceGraph, before: set, after: set) -> bool:
    """Some conflicting (s, t) with s.node in `before` and t.node in `after`?"""
    srcs = [s for s in fg.sources if s.node in before]
    if not srcs:
        return False
    sinks = [t for t in fg.sinks if t.node in after]
    return any(conflict_class(s, t) for s in srcs for t in sinks)


def _reason(fg: FenceGraph, k: int, before_g: set) -> str:
    why = pin_reason(fg, k)
    if why:
        return why
    if not any(s.node in before_g for s in fg.sources):
        return "no source before"
    return ""


def pin_reason(fg: FenceGraph, k: int) -> str:
    """The syntactic reason, if any, that fence instruction k serves something besides the
    generic->async routes of the graph (P4 D4: such a fence is pinned, never deleted):
        'mbarrier.init neighbour'  an mbarrier.init within MBAR_INIT_WINDOW instructions;
        'after bulk_wait'          a cp.async.bulk.wait_group* earlier in its block with no source
                                   in between (or just before the block): async->generic, H§4.5.
    '' when neither holds. Runs for every fence (fence_classes uses it for the reason text)."""
    instrs = fg.classified.instrs
    lo, hi = max(0, k - MBAR_INIT_WINDOW), min(len(instrs) - 1, k + MBAR_INIT_WINDOW)
    if any(instrs[j].op.startswith("mbarrier.init") for j in range(lo, hi + 1) if j != k):
        return "mbarrier.init neighbour"
    source_instrs = {s.instr for s in fg.sources}
    block = fg.cfg.blocks[fg.cfg.block_of[k]]
    j = k - 1
    while j >= block.first:
        if instrs[j].op.startswith("cp.async.bulk.wait_group"):
            return "after bulk_wait"
        if j in source_instrs:
            break
        j -= 1
    else:                       # neither in F's block: the instruction just before the block
        if j >= 0 and instrs[j].op.startswith("cp.async.bulk.wait_group"):
            return "after bulk_wait"
    return ""


def first_instance_fences(fg: FenceGraph, views: Views | None = None,
                          sources: list[Source] | None = None,
                          sinks: list[Sink] | None = None) -> dict[int, tuple[int, int]]:
    """Fence instruction -> one witness (source instr, sink instr): the two-way fences covering
    the space that lie on a route from a conflicting source to a sink by the first-instance test
    of alt-route (leg 1: s.node ~> in(F) in G without the instr edges of s and t; leg 2: out(F) ~>
    t.node in G without s's instr edge). Unlike the plain s ~> F ~> t test of fence_classes, this
    is not vacuous in loops. `sources`/`sinks` restrict the pairs (P4 passes the CTA-scope ones).
    For P4's ownership (`personal/p4-plan.md` D4)."""
    views = views if views is not None else Views(fg.g)
    sources = fg.sources if sources is None else sources
    sinks = fg.sinks if sinks is None else sinks
    alt = _AltRoute(fg, views)
    out: dict[int, tuple[int, int]] = {}
    for k in alt.fences:
        for s in sources:
            if n_in(k) not in alt.fwd(s):
                continue
            hit = None
            for t in sinks:
                if (conflict_class(s, t) and n_out(k) in alt.bwd(t)
                        and alt.leg1(s, t, k) and alt.leg2(s, t, k)):
                    hit = (s.instr, t.instr)
                    break
            if hit is not None:
                out[k] = hit
                break
    return out


# ---------------------------------------------------------------------------------- alt-route

def _instr_edge(src_or_sink) -> tuple:
    return (n_in(src_or_sink.instr), n_out(src_or_sink.instr))


def _tree(adj, start, skip: tuple | None = None) -> dict:
    """BFS parent map from one start node; the edge `skip` (u, v) in adjacency direction is not
    taken."""
    parent = {start: None}
    todo = deque([start])
    while todo:
        u = todo.popleft()
        for v, _ in adj.get(u, ()):
            if v not in parent and (u, v) != skip:
                parent[v] = u
                todo.append(v)
    return parent


class _AltRoute:
    """alt_route_fenced with its searches cached (one per source, one per target, and the
    fallbacks per pair only when a tree path uses the excluded edge)."""

    def __init__(self, fg: FenceGraph, views: Views):
        self.fg = fg
        self.succ, self.pred = views.succ("G"), views.pred("G")
        self.fences = [f.instr for f in fg.fences if not f.uni and views.space in f.covers]
        self._fwd: dict = {}        # s.node -> parent map (forward, without s's instr edge)
        self._bwd: dict = {}        # t.node -> parent map (backward)
        self._fwd2: dict = {}       # (s.node, t.instr) -> reach set without both instr edges
        self._bwd2: dict = {}       # (t.node, s.node) -> backward reach set without s's instr edge

    def fwd(self, s: Source) -> dict:
        p = self._fwd.get(s.node)
        if p is None:
            p = self._fwd[s.node] = _tree(self.succ, s.node, _instr_edge(s))
        return p

    def bwd(self, t: Sink) -> dict:
        p = self._bwd.get(t.node)
        if p is None:
            p = self._bwd[t.node] = _tree(self.pred, t.node)
        return p

    def leg1(self, s: Source, t: Sink, k: int) -> bool:
        """s.node ~> in(F) in G without the instr edges of s and t."""
        parent, node = self.fwd(s), n_in(k)
        if node not in parent:
            return False
        e_t = _instr_edge(t)
        x = node
        while parent[x] is not None:
            if (parent[x], x) == e_t:
                break
            x = parent[x]
        else:
            return True
        key = (s.node, t.instr)
        seen = self._fwd2.get(key)
        if seen is None:
            seen = self._fwd2[key] = reach(self.succ, [s.node], skip={_instr_edge(s), e_t})
        return node in seen

    def leg2(self, s: Source, t: Sink, k: int) -> bool:
        """out(F) ~> t.node in G without s's instr edge."""
        parent, node = self.bwd(t), n_out(k)
        if node not in parent:
            return False
        e_s = _instr_edge(s)
        x = node
        while parent[x] is not None:
            if (x, parent[x]) == e_s:
                break
            x = parent[x]
        else:
            return True
        key = (t.node, s.node)
        seen = self._bwd2.get(key)
        if seen is None:
            seen = self._bwd2[key] = reach(self.pred, [t.node], skip={(e_s[1], e_s[0])})
        return node in seen

    def fence(self, s: Source, t: Sink) -> int | None:
        if not self.fences:
            return None
        fwd = self.fwd(s)
        cands = [k for k in self.fences if n_in(k) in fwd]
        if not cands:
            return None
        bwd = self.bwd(t)
        for k in cands:
            if n_out(k) in bwd and self.leg1(s, t, k) and self.leg2(s, t, k):
                return k
        return None


def alt_route_fenced(fg: FenceGraph, src: Source, sink: Sink, views: Views | None = None) -> int | None:
    """The instruction of a fence that fences some route from src to sink (first-instance
    semantics, see the module docstring), or None."""
    return _AltRoute(fg, views if views is not None else Views(fg.g)).fence(src, sink)


# ---------------------------------------------------------------------------------- reg-consumed

def _registers(fg: FenceGraph, k: int) -> set[str]:
    """Register keys instruction k reads or writes: its operands and its guard predicate."""
    s = fg.classified.instrs[k]
    prov = fg.classified.prov
    names = [t for op in s.operands for t in TOKEN.findall(op)]
    if s.pred is not None:
        names.append(s.pred)
    return {key for n in names if (key := prov.key(n, s.scope)) is not None}


def reg_consumed(fg: FenceGraph) -> dict[int, frozenset[int]]:
    """Release or sink instruction k -> the read-source instructions that may still be pending
    (loaded registers not yet used) right before k. A read source absent from the set of the
    hand-off it reaches is 'reg-consumed' there."""
    c, cfg = fg.classified, fg.cfg
    dests: dict[int, frozenset] = {}
    for s in fg.sources:
        if s.rw == "r" and s.kind == "plain":
            dests[s.instr] = frozenset(destinations(c.instrs[s.instr], c.prov))
    by_reg: dict[str, set[int]] = {}
    for k, regs in dests.items():
        for r in regs:
            by_reg.setdefault(r, set()).add(k)
    want = set(fg.releases) | {t.instr for t in fg.sinks}

    kill: dict[int, frozenset] = {}         # instr -> read sources it consumes (or redefines)
    if by_reg:
        for k in range(len(c.instrs)):
            ks = set()
            for r in _registers(fg, k) & by_reg.keys():
                ks |= by_reg[r]
            if ks:
                kill[k] = frozenset(ks)

    def step(state: set, k: int) -> None:
        state -= kill.get(k, frozenset())
        if k in dests:
            state.add(k)

    n = len(cfg.blocks)
    kill_b, gen_b = [], []
    for b in cfg.blocks:
        kb, gb = set(), set()
        for k in range(b.first, b.last + 1):
            kb |= kill.get(k, frozenset())
            step(gb, k)
        kill_b.append(frozenset(kb))
        gen_b.append(frozenset(gb))

    entry = [frozenset() for _ in range(n)]
    exit_ = [frozenset() for _ in range(n)]
    todo, queued = deque(range(n)), set(range(n))
    while todo:
        b = todo.popleft()
        queued.discard(b)
        new = (entry[b] - kill_b[b]) | gen_b[b]
        if new == exit_[b] and b != 0:
            continue
        exit_[b] = new
        for s in cfg.blocks[b].succ:
            if s.dst < 0:
                continue
            merged = entry[s.dst] | new
            if merged != entry[s.dst]:
                entry[s.dst] = merged
                if s.dst not in queued:
                    queued.add(s.dst)
                    todo.append(s.dst)

    out: dict[int, frozenset[int]] = {}
    for b in cfg.blocks:
        if not any(b.first <= k <= b.last for k in want):
            continue
        state = set(entry[b.id])
        for k in range(b.first, b.last + 1):
            state -= kill.get(k, frozenset())       # k's own operands count (see the notes)
            if k in want:
                out[k] = frozenset(state)
            if k in dests:
                state.add(k)
    return out


# ---------------------------------------------------------------------------------- triage

def _sources_of(fg: FenceGraph, f: Finding) -> list[Source]:
    ks = set(f.sources)
    return [s for s in fg.sources if s.instr in ks]


def _wildcard(fg: FenceGraph, witness: list) -> bool:
    """A wildcard hub ('?' in its key) or a sync edge out of an unknown call on the witness."""
    events = fg.classified.events
    for i, node in enumerate(witness):
        if not isinstance(node, tuple) or not node:
            continue
        if node[0] == "hub" and "?" in node[1:]:
            return True
        if (node[0] == "out" and i + 1 < len(witness) and isinstance(witness[i + 1], tuple)
                and witness[i + 1][:1] == ("hub",) and events[node[1]].sync == "call"):
            return True
    return False


RELAXED_LEVEL = LEVELS.index("relaxed")


def _route_level(fg: FenceGraph, witness: list) -> int:
    """The weakest edge level on the witness, leaving out the edge from a ('ca_mbar', k) node: the
    mbarrier form of cp.async signals its completion through a relaxed-level edge by construction
    (no release semantics), which says nothing about how the program synchronizes afterwards."""
    level = 0
    for u, v in zip(witness, witness[1:]):
        if isinstance(u, tuple) and u and u[0] == "ca_mbar":
            continue
        if fg.g.has_edge(u, v):
            level = max(level, edge_level(fg.g[u][v]))
    return level


def triage_hint(fg: FenceGraph, f: Finding) -> str:
    """The automatic triage category of one finding (see the module docstring)."""
    if f.scope == "cluster":
        return "cluster"
    kinds = {s.kind for s in _sources_of(fg, f)}
    weak = f.layer in ("relaxed", "warp")
    if weak and kinds == {"cpasync_mbar"} and _route_level(fg, f.witness) < RELAXED_LEVEL:
        weak = False            # only the cp.async completion edge itself is relaxed
    if weak or _wildcard(fg, f.witness):
        return "unresolved-sync"
    if "one-location-only" in f.tags:
        return "one-location"
    if (kinds and kinds <= MODEL_ONLY_KINDS) or "reg-consumed" in f.tags:
        return "model-only"
    return "hardware-window?"


# ---------------------------------------------------------------------------------- annotate

def annotate(fg: FenceGraph, findings: list[Finding], views: Views | None = None,
             max_pairs: int = 4000) -> None:
    """Add the 'alt-route-fenced' and 'reg-consumed' tags (in place: f.tags = f.tags | {...}) and set
    f.triage = triage_hint(fg, f) for every finding. A finding gets 'alt-route-fenced' only if every
    one of its (source, target) pairs is alt-route-fenced (relaxed 'pair' findings only), and
    'reg-consumed' only if every read source is not pending at its hand-off (the first release on
    the witness, else the target). If the entry has more than max_pairs relaxed pairs, alt-route
    is skipped (a hint, and ex77 entries have ~4.5k pairs) and a Note('alt-route-skipped', ...) is
    NOT added to fg; instead return quietly. The tags are added before triage_hint runs.

    (Skipping alt-route does not skip reg-consumed or the triage hints. The hand-offs of each
    source are defined in the module docstring, 'Implementation notes'.)"""
    views = views if views is not None else Views(fg.g)
    by_instr: dict[int, list[Source]] = {}
    for s in fg.sources:
        by_instr.setdefault(s.instr, []).append(s)
    sink_at = {t.instr: t for t in fg.sinks}

    # alt-route-fenced
    relaxed = [f for f in findings if f.reading == "relaxed" and f.kind == "pair"]
    if relaxed and sum(len(f.sources) for f in relaxed) <= max_pairs:
        alt = _AltRoute(fg, views)
        if alt.fences:
            for f in sorted(relaxed, key=lambda f: f.target):
                t = sink_at.get(f.target)
                if t is None:
                    continue
                pairs = [(s, t) for k in f.sources for s in by_instr.get(k, ())
                         if conflict_class(s, t)]
                if pairs and all(alt.fence(s, t) is not None for s, t in pairs):
                    f.tags = f.tags | {"alt-route-fenced"}

    # reg-consumed
    pending = None
    releases = frozenset(fg.releases)
    stop = frozenset(n_in(r) for r in releases)
    handoffs: dict = {}         # s.node -> (releases reached first, sink instrs reached)

    def first_handoffs(s: Source):
        h = handoffs.get(s.node)
        if h is None:
            seen = reach(views.succ("P"), [s.node], stop=stop)
            h = handoffs[s.node] = (
                frozenset(r for r in releases if n_in(r) in seen),
                frozenset(k for k, t in sink_at.items() if t.node in seen))
        return h

    for f in findings:
        srcs = [s for k in f.sources for s in by_instr.get(k, ())]
        if not srcs or any(s.rw != "r" or s.kind != "plain" for s in srcs):
            continue
        if pending is None:
            pending = reg_consumed(fg)
        consumed = True
        for s in srcs:
            if f.kind == "handoff":
                hs = {f.target}
            else:
                rel, reached = first_handoffs(s)
                hs = set(rel) | ({f.target} if f.target in reached else set())
            if not hs or any(s.instr in pending.get(h, frozenset()) for h in hs):
                consumed = False
                break
        if consumed:
            f.tags = f.tags | {"reg-consumed"}

    for f in findings:
        f.triage = triage_hint(fg, f)
