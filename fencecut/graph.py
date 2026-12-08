"""The fence graph of one kernel: control flow plus synchronization, with sources, sinks and fences.

Interface frozen 2026-12-03 (P2 step 0b, `personal/p2-plan.md`, "The graph" and "Modelling rules").
P3 (checker) and P4 (placer) read only what is documented here.

Nodes (plain tuples, so they print and sort):
    ("in", k), ("out", k)   event instruction k (index into FenceGraph.classified.instrs)
    ("bin", b), ("bout", b) start and end of basic block b
    ("edge", b, i)          middle of the i-th outgoing CFG edge of block b, for critical edges only
    ("hub", kind, *key)     a synchronization hub, e.g. ("hub", "bar", 0), ("hub", "mbar"); with
                            split_mbar=True one per proven mbarrier object, ("hub", "mbar", "k_full", 0),
                            and ("hub", "mbar", "?") for the rest
    ("ca_mbar", k)          source node of the cp.async completions signalled by the
                            cp.async.mbarrier.arrive at instruction k (feeds the mbar hub)
    ("rin", k), ("rout", k) start and end of a guarded run whose first / last event is k (step 9)
    "ENTRY", "EXIT"

Edges: every edge has `kind` and `cuttable`; the other attributes depend on the kind.
    kind       from -> to                               cuttable   attributes
    "gap"      bin/out(k) -> in(k')/bout (a run of       yes*      block, depth, prev_stmt, next_stmt
               non-event instructions, compressed)                (stmt indices into func.stmts; None
                                                                    at a block boundary)
    "cfg"      ENTRY->bin(0), bout(b)->bin(c) or ->EXIT, only      via ('fall','bra','brx','ret','entry'),
               or bout(b)->edge->bin(c) if critical      critical  branch_stmt, label, block, depth
    "instr"    in(k) -> out(k)                           no        fence (frozenset covers) on a two-way
                                                                    proxy fence, fence_uni on a one-way
                                                                    one, predicated (bool)
    "sync_rel" out(k) or ca_mbar -> hub                  no        hub, cluster, relaxed
    "sync_acq" hub -> out(k)                             no        hub, cluster, relaxed
    "arm"      rin(k1) -> in(k1), out(ki) -> in(ki+1),   yes*      as gap, plus guard=(pred, neg): the
               out(kn) -> rout(kn): inside a guarded run              fence there is '@pred fence'.
                                                                    out(kn) -> rout has next_stmt=None
                                                                    and means 'right after prev_stmt'
                                                                    (guard None if kn writes pred)
    "skip"     rin(k1) -> rout(kn): the run not taken    no        guard
  * `forbidden` ('spin' or 'mma_group') makes a gap, arm or cfg edge infinite even though it is a
    program-order edge: such an edge has cuttable=False and keeps the reason in `forbidden`.
    Every edge has `kind`, `cuttable`, `forbidden` (None if not forbidden) and `guard` (None
    outside guarded runs).

Guarded runs (step 9): a maximal run of consecutive events of one block with the same predicate
and polarity, where nothing between the first and the last event writes the predicate (unpredicated
non-events may sit inside). Its events sit on the arm; the skip edge carries the paths on which the
predicate is false. So a predicated fence blocks only the arm, which is sound, and `@p fence; @p
sink` is credited while `@p fence; sink` is not.

A two-way proxy fence blocks a path for state space `space` ('cta' for shared memory) when `space`
is in its covers (a predicated one blocks its arm only). One-way fences are not credited in v1.
"""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

import networkx as nx

from .cfg import CFG, EXIT, build_cfg
from .classify import Classified, classify_function, destinations, module_symbols, writes_register
from .ptx import Function, Module
from .sync import cpasync_completions, cpasync_pending, hub_keys, mma_markers


def n_in(k: int) -> tuple: return ("in", k)
def n_out(k: int) -> tuple: return ("out", k)
def n_bin(b: int) -> tuple: return ("bin", b)
def n_bout(b: int) -> tuple: return ("bout", b)
def n_hub(*key) -> tuple: return ("hub", *key)
def n_rin(k: int) -> tuple: return ("rin", k)
def n_rout(k: int) -> tuple: return ("rout", k)


@dataclass
class Source:
    node: object          # out(k), or ("ca_mbar", k)
    instr: int            # instruction reported: the access, the cp.async wait, or the cp.async.mbarrier.arrive
    rw: str               # 'r', 'w' or 'rw'
    kind: str             # 'plain', 'cpasync_wait', 'cpasync_mbar' or 'tmem_alloc'
    generic: bool = False
    maybe: bool = False
    cluster: bool = False


@dataclass
class Sink:
    node: object          # in(k)
    instr: int
    rw: str               # what the async op does to shared memory: 'r', 'w' or 'rw'
    kind: str             # Event.sink_kind
    cluster: bool = False
    marker: str = ""      # MMA sinks: 'W1-marked', 'W1-unmarked', 'TC1-marked', 'TC1-unmarked'


@dataclass
class Fence:
    instr: int
    covers: frozenset     # two-way: subset of {'cta','cluster','global'}; empty for one-way fences
    uni: str = ""         # one-way kind: 'rel', 'rel_read' or 'acq'
    predicated: bool = False


@dataclass
class Note:
    kind: str             # 'unverified' (kernel-level), or a tag: 'cpasync-unobserved', 'W1-unmarked',
                          # 'TC1-unmarked', 'relaxed-handoff', 'one-way-fence', 'warp-sync'
    detail: str
    instr: int | None = None


@dataclass
class FenceGraph:
    module: Module
    func: Function
    classified: Classified
    cfg: CFG
    g: nx.DiGraph
    sources: list[Source] = field(default_factory=list)
    sinks: list[Sink] = field(default_factory=list)
    fences: list[Fence] = field(default_factory=list)
    releases: list[int] = field(default_factory=list)   # instruction indices
    acquires: list[int] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    addresses: object = None      # address.Addresses (split_mbar=True), for P3's buffer tags

    @property
    def unverified(self) -> list[Note]:
        return [n for n in self.notes if n.kind == "unverified"]


def build_graph(mod: Module, func: Function, symbols=None, split_mbar: bool = False) -> FenceGraph:
    """Build the fence graph of `func`. `symbols` is classify.module_symbols(mod), to share it
    between the functions of one module.

    split_mbar=True gives one mbar hub per proven mbarrier object (address.py) and sets
    fg.addresses. Off by default: on the corpus it removes no unfenced pair (real hand-offs use the
    matching barrier, and cross-barrier paths are also joined by program order), costs 4.6x the
    build (13.9 s -> 63.8 s for all 866 entries), and rests on address.py's provenance assumption
    (2026-12-03)."""
    if symbols is None:
        symbols = module_symbols(mod)
    c = classify_function(mod, func, (set(symbols[0]), set(symbols[1])))
    cfg = build_cfg(func, c.instrs, c.events)
    fg = FenceGraph(mod, func, c, cfg, nx.DiGraph())
    cpasync = cpasync_completions(cfg, c)
    mma = mma_markers(cfg, c)
    ends = _hub_ends(fg, split_mbar)
    _add_program_order(fg, mma)
    _add_events(fg, mma)
    _add_sync(fg, ends)
    _add_cpasync(fg, cpasync, ends)
    _add_notes(fg, cpasync, mma)
    return fg


def _edge(g: nx.DiGraph, u, v, kind: str, cuttable: bool, forbidden: str | None = None,
          guard: tuple | None = None, **attrs):
    g.add_edge(u, v, kind=kind, cuttable=cuttable and forbidden is None, forbidden=forbidden,
               guard=guard, **attrs)


def _add_program_order(fg: FenceGraph, mma: dict) -> None:
    """Blocks as chains of event nodes joined by gap edges, then the CFG edges between blocks."""
    g, cfg, c = fg.g, fg.cfg, fg.classified
    groups = sorted({r for info in mma.values() for r in info.forbidden})

    def forbidden(block, prev_k, next_k) -> str | None:
        if block.spin:
            return "spin"
        if prev_k is not None and next_k is not None and any(
                lo <= prev_k and next_k <= hi for lo, hi in groups):
            return "mma_group"
        return None

    def stmt(k):
        return None if k is None or k > cfg.blocks[cfg.block_of[k]].last else c.instrs[k].idx

    for b in cfg.blocks:
        events = [k for k in range(b.first, b.last + 1) if c.events[k].is_event]
        prev, prev_k = n_bin(b.id), None
        for run, guard in _runs(c, b, events):
            k1, kn = run[0], run[-1]
            after = events[events.index(kn) + 1] if kn != events[-1] else None
            at = dict(block=b.id, depth=b.depth)
            if guard is None:                    # an unpredicated event
                _edge(g, prev, n_in(k1), "gap", True, forbidden(b, prev_k, k1), **at,
                      prev_stmt=stmt(prev_k), next_stmt=stmt(k1))
                prev, prev_k = n_out(k1), k1
                continue
            _edge(g, prev, n_rin(k1), "gap", True, forbidden(b, prev_k, k1), **at,
                  prev_stmt=stmt(prev_k), next_stmt=stmt(k1))
            arm = dict(at, guard=guard)
            _edge(g, n_rin(k1), n_in(k1), "arm", True, forbidden(b, prev_k, k1), **arm,
                  prev_stmt=stmt(prev_k), next_stmt=stmt(k1))
            for x, y in zip(run, run[1:]):
                _edge(g, n_out(x), n_in(y), "arm", True, forbidden(b, x, y), **arm,
                      prev_stmt=stmt(x), next_stmt=stmt(y))
            last_guard = None if _writes(c, kn, guard) else guard
            _edge(g, n_out(kn), n_rout(kn), "arm", True, forbidden(b, kn, after), **dict(at, guard=last_guard),
                  prev_stmt=stmt(kn), next_stmt=None)
            _edge(g, n_rin(k1), n_rout(kn), "skip", False, **arm, prev_stmt=None, next_stmt=None)
            prev, prev_k = n_rout(kn), kn
        _edge(g, prev, n_bout(b.id), "gap", True, forbidden(b, prev_k, None), block=b.id,
              depth=b.depth, prev_stmt=stmt(prev_k), next_stmt=None)

    _edge(g, "ENTRY", n_bin(0), "cfg", False, via="entry", branch_stmt=None, label=None, block=None, depth=0)
    spin_loop = _spin_loops(cfg)
    for b in cfg.blocks:
        for i, s in enumerate(b.succ):
            branch = None if s.branch is None else c.instrs[s.branch].idx
            if s.dst == EXIT:
                _edge(g, n_bout(b.id), "EXIT", "cfg", False, via=s.via, branch_stmt=branch,
                      label=s.label, block=b.id, depth=b.depth)
                continue
            dst = cfg.blocks[s.dst]
            attrs = dict(via=s.via, branch_stmt=branch, label=s.label, block=b.id,
                         depth=min(b.depth, dst.depth))
            if cfg.is_critical(b.id, s):
                mid = ("edge", b.id, i)
                _edge(g, n_bout(b.id), mid, "cfg", False, **attrs)
                inside = spin_loop.get(b.id) is not None and spin_loop.get(b.id) == spin_loop.get(s.dst)
                _edge(g, mid, n_bin(s.dst), "cfg", True, "spin" if inside else None, **attrs)
            else:
                _edge(g, n_bout(b.id), n_bin(s.dst), "cfg", False, **attrs)


def _runs(c: Classified, b, events: list[int]) -> list[tuple[list[int], tuple | None]]:
    """Split a block's events into guarded runs [(events, (pred, neg))] and single unpredicated
    events [([k], None)], in order (see the module docstring)."""
    out: list[tuple[list[int], tuple | None]] = []
    key = None                                  # (register key, neg) of the open run
    for k in events:
        s = c.instrs[k]
        this = None if s.pred is None else (c.prov.key(s.pred, s.scope) or f"{s.pred}@{s.scope}", s.pred_neg)
        prev = out[-1][0][-1] if out else None
        if (this is not None and this == key
                and not any(_writes_key(c, j, this[0]) for j in range(prev, k))):
            out[-1][0].append(k)
            continue
        out.append(([k], None if this is None else (s.pred, s.pred_neg)))
        key = this
    return out


def _writes_key(c: Classified, k: int, key: str) -> bool:
    s = c.instrs[k]
    return bool(s.operands) and writes_register(s) and key in destinations(s, c.prov)


def _writes(c: Classified, k: int, guard: tuple) -> bool:
    """Does instruction k write the predicate register named in `guard` (pred, neg)?"""
    s = c.instrs[k]
    return _writes_key(c, k, c.prov.key(guard[0], s.scope) or f"{guard[0]}@{s.scope}")


def _spin_loops(cfg) -> dict[int, int]:
    """Spin block id -> id of its spin loop (an SCC of the spin blocks), so that the edge between
    two consecutive spin loops stays cuttable (review 2026-12-03)."""
    g = nx.DiGraph()
    g.add_nodes_from(cfg.spin_blocks())
    g.add_edges_from((b, s.dst) for b, s in cfg.edges() if s.dst in g and b in g)
    return {b: i for i, scc in enumerate(nx.strongly_connected_components(g)) for b in scc}


def _add_events(fg: FenceGraph, mma: dict) -> None:
    """in(k) -> out(k) for every event, plus the source, sink and fence tables."""
    g, c = fg.g, fg.classified
    for k, (s, e) in enumerate(zip(c.instrs, c.events)):
        if not e.is_event:
            continue
        attrs = {}
        if e.fence or e.fence_uni:
            fg.fences.append(Fence(k, e.fence, e.fence_uni, predicated=s.pred is not None))
            attrs = dict(fence=e.fence, fence_uni=e.fence_uni, predicated=s.pred is not None)
        _edge(g, n_in(k), n_out(k), "instr", False, **attrs)
        if e.is_source:
            rw = ("r" if e.src_r else "") + ("w" if e.src_w else "")
            fg.sources.append(Source(n_out(k), k, rw, e.src_kind or "plain", e.generic, e.maybe,
                                     e.src_cluster))
        if e.is_sink:
            rw = ("r" if e.sink_r else "") + ("w" if e.sink_w else "")
            marker = mma[k].tag if k in mma else ""
            fg.sinks.append(Sink(n_in(k), k, rw, e.sink_kind, e.sink_cluster, marker))


def _hub_ends(fg: FenceGraph, split_mbar: bool):
    """k -> sync.hub_keys(...) for instruction k, with the mbar hub split by address if asked."""
    c = fg.classified
    bar_ids = {i for i in c.bar_ids if i is not None}
    mbar, mbar_ids = {}, None
    if split_mbar:
        from . import address
        fg.addresses = address.analyze(c, fg.module)
        mbar = {k: address.mbar_keys(c, k, fg.module) for k, e in enumerate(c.events)
                if e.sync == "mbar" and (e.rel or e.acq)}
        mbar_ids = set().union(*(ks for ks in mbar.values() if ks is not None))
    return lambda k: hub_keys(c.events[k], c.bar_ids[k], bar_ids, mbar.get(k), mbar_ids)


def _add_sync(fg: FenceGraph, ends) -> None:
    """out(release) -> hub -> out(acquire)."""
    g, c = fg.g, fg.classified
    for k, e in enumerate(c.events):
        releases, acquires = ends(k)
        for end in releases:
            _edge(g, n_out(k), n_hub(*end.hub), "sync_rel", False, hub=end.hub,
                  cluster=end.cluster, relaxed=end.relaxed)
        for end in acquires:
            _edge(g, n_hub(*end.hub), n_out(k), "sync_acq", False, hub=end.hub,
                  cluster=end.cluster, relaxed=end.relaxed)
        if releases:
            fg.releases.append(k)
        if acquires:
            fg.acquires.append(k)


def _add_cpasync(fg: FenceGraph, info, ends) -> None:
    """Non-bulk cp.async sources at their completion points (P4-CA, rule 3). The mbarrier form
    feeds the hub(s) of its own mbarrier, so it reaches only waits on a may-equal address. A
    `cp.async.mbarrier.arrive` that no copy reaches without a completing wait in between
    (`sync.cpasync_pending`) tracks nothing and gets no source: its copies already landed at that
    wait, which is their `cpasync_wait` source (FlashAttention-3 PR #3009's form)."""
    g = fg.g
    for k in info.waits:
        fg.sources.append(Source(n_out(k), k, "w", "cpasync_wait"))
    for k in info.mbar_arrives:
        if not cpasync_pending(fg.cfg, fg.classified, k):
            continue                       # every copy completed at an earlier wait: nothing tracked
        node = ("ca_mbar", k)
        g.add_node(node)
        for end in ends(k)[0]:
            _edge(g, node, n_hub(*end.hub), "sync_rel", False, hub=end.hub, cluster=end.cluster,
                  relaxed=end.relaxed)
        fg.sources.append(Source(node, k, "w", "cpasync_mbar"))


def _add_notes(fg: FenceGraph, cpasync, mma: dict) -> None:
    c, notes = fg.classified, fg.notes
    for k, label in fg.cfg.unresolved:
        notes.append(Note("unverified", f"unresolved branch target {label}", k))
    if not c.prov.converged:
        notes.append(Note("unverified", "pointer provenance did not reach a fixed point"))
    for k, e in enumerate(c.events):
        if e.unmodelled:
            notes.append(Note("unverified", f"unmodelled: {e.unmodelled}", k))
        if e.sync == "warp":
            notes.append(Note("warp-sync", "bar.warp.sync joins the warp hub", k))
        if e.sync_relaxed and not e.not_release_by_text and not _fence_headed(c, fg.cfg, k):
            notes.append(Note("relaxed-handoff", f"{c.instrs[k].op} with no fence-headed pattern", k))
    for f in fg.fences:
        if f.uni:
            notes.append(Note("one-way-fence", f"one-way fence ({f.uni}) is not credited in v1", f.instr))
    for k in cpasync.unobserved:
        notes.append(Note("cpasync-unobserved", "cp.async reaches a release or sink before any wait", k))
    for src in fg.sources:                     # signalled on an mbarrier that nobody waits on (S3)
        if src.kind == "cpasync_mbar" and not any(
                fg.g.out_degree(hub) for hub in fg.g.successors(src.node)):
            notes.append(Note("cpasync-unobserved", "cp.async.mbarrier.arrive with no mbarrier wait", src.instr))
    for k, info in sorted(mma.items()):
        if info.tag.endswith("unmarked"):
            notes.append(Note(info.tag, "no issue marker on some path to the MMA", k))


def _fence_headed(c: Classified, cfg: CFG, k: int) -> bool:
    """A relaxed release preceded, or a relaxed acquire followed, by a memory fence of the same kind
    in its basic block (the fence-headed patterns of PTX §8.8)."""
    e, block = c.events[k], cfg.blocks[cfg.block_of[k]]
    if e.rel:
        span = range(k - 1, block.first - 1, -1)
        return any(c.events[j].sync == "mem" and c.events[j].rel and c.instrs[j].base in ("fence", "membar")
                   for j in span)
    span = range(k + 1, block.last + 1)
    return any(c.events[j].sync == "mem" and c.events[j].acq and c.instrs[j].base in ("fence", "membar")
               for j in span)


def _blocks(d: dict, space: str) -> bool:
    """Does this instr edge carry a fence that blocks `space`? A predicated fence sits on the arm
    of its guarded run, so blocking it there is sound (the skip edge stays)."""
    return bool(d.get("fence")) and space in d["fence"]


def view(fg: FenceGraph, space: str = "cta", sync: bool = True, cluster: bool = True,
         keep_sync=None) -> nx.DiGraph:
    """The graph with every fence edge that blocks `space` removed.

    The other switches select *layers* of synchronization, for tagging (P3), never for a verdict:
      sync=False      drop every sync edge: program-order paths only. This is NOT Strict mode:
                      Strict also makes every release point that reaches a sink a sink of its
                      own (personal/p2-plan.md, §B1), and treats out(acquire) of the mbar hub as
                      the location of `cpasync_mbar` sources (review S2, 2026-12-03).
      cluster=False   drop the remote-capable sync edges. They may also be CTA-local (a .gpu
                      release/acquire, a mapa arrive in a 1x1 cluster), so a pair found only with
                      them is still a finding, tagged 'via-remote-capable'; only a source or sink
                      that is itself remote is out of model (review S1).
      keep_sync       a predicate on a sync edge's attribute dict (hub, cluster, relaxed), for
                      finer layers such as 'no relaxed edges' or 'no warp hub'."""
    def keep(u, v) -> bool:
        d = fg.g[u][v]
        if d["kind"] == "instr":
            return not _blocks(d, space)
        if d["kind"] in ("sync_rel", "sync_acq"):
            return (sync and (cluster or not d["cluster"])
                    and (keep_sync is None or keep_sync(d)))
        return True
    return nx.subgraph_view(fg.g, filter_edge=keep)


def unfenced_pairs(fg: FenceGraph, space: str = "cta", sync: bool = True,
                   cluster: bool = True) -> dict[tuple[int, int], list]:
    """Every conflicting (source instr, sink instr) pair joined by a path in view(...), with one
    shortest witness path (a node list). Conflict: a source that writes conflicts with every sink;
    a source that only reads conflicts only with sinks that write shared memory."""
    h = view(fg, space, sync, cluster)
    sinks_at: dict[object, list[Sink]] = {}
    for sk in fg.sinks:
        sinks_at.setdefault(sk.node, []).append(sk)
    pairs: dict[tuple[int, int], list] = {}
    for src in fg.sources:
        parent = _bfs(h, src.node)
        for node, sks in sinks_at.items():
            if node not in parent:
                continue
            for sk in sks:
                if "w" not in src.rw and "w" not in sk.rw:
                    continue
                key = (src.instr, sk.instr)
                path = _path(parent, node)
                if key not in pairs or len(path) < len(pairs[key]):
                    pairs[key] = path
    return pairs


def _bfs(h: nx.DiGraph, start) -> dict:
    parent = {start: None}
    todo = deque([start])
    while todo:
        u = todo.popleft()
        for v in h.successors(u):
            if v not in parent:
                parent[v] = u
                todo.append(v)
    return parent


def _path(parent: dict, node) -> list:
    path = []
    while node is not None:
        path.append(node)
        node = parent[node]
    return path[::-1]


def attach_threads(fg: FenceGraph):
    """Set `threads` (a guards.Guard: which threads run it, and how many warps) on every gap, arm
    and cfg edge, for P4's static weights (P2 step 11). Not done in build_graph: it costs about
    four times the build. Returns the guards.Analysis."""
    from . import guards
    ga = guards.analyse(fg.cfg, fg.classified, guards.ntid_of(fg.module, fg.func))
    succ_of = {(b.id, i): s for b in fg.cfg.blocks for i, s in enumerate(b.succ)}
    for u, v, d in fg.g.edges(data=True):
        if d["kind"] == "gap":
            d["threads"] = ga.blocks[d["block"]]
        elif d["kind"] in ("arm", "skip"):
            k = v[1] if v[0] == "in" else u[1]          # an event of the run
            d["threads"] = ga.instr(k)
        elif d["kind"] == "cfg" and u[0] == "edge":
            d["threads"] = ga.edge(u[1], succ_of[(u[1], u[2])])
        elif d["kind"] == "cfg" and d.get("block") is not None:
            d["threads"] = ga.blocks[d["block"]]
    return ga


def fingerprint(fg: FenceGraph) -> str:
    """A stable hash of the nodes, edges with attributes, and side tables (for regression)."""
    h = hashlib.sha1()
    for u, v, d in sorted((repr(u), repr(v), repr(sorted((k, repr(x)) for k, x in d.items())))
                          for u, v, d in fg.g.edges(data=True)):
        h.update(f"{u}>{v}{d}\n".encode())
    for table in (fg.sources, fg.sinks, fg.fences, fg.notes):
        for item in sorted(map(repr, table)):
            h.update(item.encode())
    return h.hexdigest()
