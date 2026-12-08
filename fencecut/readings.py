"""The Strict (MT) and Issuer (MI) readings (P3, `personal/p3-plan.md` D1).

Interface frozen 2026-12-03 (P3 step 0). Both return check.Finding lists with reading 'strict' or
'issuer'. Graphs (reach.py): H = fences block, G = fences passable, P = H without sync edges.

Strict (MT-sufficient):
  1. Qualifying releases Q: every release r (fg.releases) with a sync_rel hub that reaches a sink
     conflicting with the source in G. (Use G, not H: in war/pf_p the reader's arrive must qualify
     although the producer has a fence.) Keep Q per conflict: for a read source only releases that
     reach a sink that writes shared memory count.
  2. For each ordinary source s (kind 'plain', 'tmem_alloc' or 'cpasync_wait'): BFS in P from
     s.node, not expanding past in(r) for r in Q. Findings:
        handoff(s, r)      in(r) reached: no fence between the access and that hand-off;
        same-thread(s, t)  a conflicting sink t reached in P.
  3. A 'cpasync_mbar' source is 'unfixable' when its hub reaches a conflicting sink in G, whatever
     fences exist: adapted MT needs a fence in the copying thread after its own completion
     observation, and the mbarrier form has none (review 2026-12-03; S2 was wrong for it).
  Layer of a handoff finding: the weakest level at which r reaches a conflicting sink in G.

Issuer (MI):
  1. Acquires that matter A: out(a) for each acquire a (fg.acquires) whose sync_acq hub some
     conflicting source reaches in G (per conflict, as for Strict).
  2. Per sink t: R_t = backward reach in P from in(t). Findings:
        issuer(a, t)       out(a) in R_t and in A: no fence between that acquire and the issue
                           (Finding.via = a, Finding.target = t, sources = the conflicting sources
                           that reach a in G);
        same-thread(s, t)  s.node in R_t.
  A fence just before an acquire is not on the leg (H§4.3): the leg starts at out(a).
  Layer of an issuer finding: the weakest level at which a conflicting source reaches a in G.

Verdicts use the same rules as check.py ('unverified' / 'unfenced' / 'race' / 'clean').

Implementation (P3 step 2, 2026-12-03):
  - Searches: one backward layered_reach in G from the conflicting sinks per conflict kind (plus
    one from the remote sinks when there are any: a release that reaches only remote sinks gives a
    'cluster'-scope finding), one backward layered_reach in G per distinct acquire hub, then a BFS
    in P per ordinary source (Strict) and per sink (Issuer).
  - Layers: handoff = min over r's hubs of max(level out(r) -> hub, level hub ~> sink); issuer =
    min over a's hubs of max(level source ~> hub, level hub -> out(a)); unfixable as handoff from
    the ca_mbar node; same-thread 'po'.
  - cls of a handoff / unfixable finding: conflict_class with the sink at the end of the
    weakest-layer route (the release may reach several sinks).
  - 'unfixable': target = that sink; witness = the G route ca_mbar -> hub -> ... -> sink.
  - An ordinary source that is itself a qualifying release (st.release / atom.release on shared
    memory) is a handoff to itself: no fence can go between the access and its hand-off.
  - Issuer same-thread: the backward reach from in(t) does not stop at out(a), so a program-order
    path through a matching acquire gives both issuer(a, t) and same-thread(s, t).
  - Witnesses: handoff = the P path s -> in(r); issuer = the G path s -> hub, then out(a) -> in(t)
    in P; same-thread = the P path.
  - Tags: source (generic, maybe, its kind unless 'plain', cluster-source), sink (marker,
    cluster-sink), 'via-remote-capable' when the hand-off edge (out(r) -> hub, or hub -> out(a))
    is remote-capable.
"""
from __future__ import annotations

from .check import Finding, conflict_class
from .graph import FenceGraph, Sink, Source, n_in, n_out
from .reach import LEVELS, Views, edge_level, layered_reach, parents, path, reach

ORDINARY = ("plain", "tmem_alloc", "cpasync_wait")
CONFLICTS = ("w", "r")      # conflict kinds: write sources (every sink), read-only sources


def _kind(src: Source) -> str:
    return "w" if "w" in src.rw else "r"


def _sinks_of(kind: str, sinks: list[Sink]) -> list[Sink]:
    """The sinks a source of conflict kind `kind` conflicts with."""
    return list(sinks) if kind == "w" else [t for t in sinks if "w" in t.rw]


def _source_tags(src: Source) -> set:
    tags = set()
    if src.generic:
        tags.add("generic")
    if src.maybe:
        tags.add("maybe")
    if src.kind != "plain":
        tags.add(src.kind)
    if src.cluster:
        tags.add("cluster-source")
    return tags


def _sink_tags(t: Sink) -> set:
    tags = set()
    if t.marker:
        tags.add(t.marker)
    if t.cluster:
        tags.add("cluster-sink")
    return tags


def _scope(tags: set) -> str:
    return "cluster" if tags & {"cluster-source", "cluster-sink"} else "cta"


class _Merger:
    """Findings keyed by (kind, target, via, cls, layer, tags, scope); sources merged, one witness
    for the smallest source instruction (computed lazily by `witness()`)."""

    def __init__(self, reading: str):
        self.reading = reading
        self.groups: dict[tuple, dict] = {}

    def add(self, kind: str, target: int, cls: str, level: int, tags: set, src: Source,
            witness, via: int | None = None):
        tags = frozenset(tags)
        key = (kind, target, via, cls, level, tags, _scope(tags))
        g = self.groups.setdefault(key, {"sources": set(), "first": None, "witness": None})
        g["sources"].add(src.instr)
        if g["first"] is None or src.instr < g["first"]:
            g["first"], g["witness"] = src.instr, witness

    def findings(self) -> list[Finding]:
        out = []
        for (kind, target, via, cls, level, tags, scope), g in self.groups.items():
            w = g["witness"]
            out.append(Finding(self.reading, kind, target, cls, LEVELS[level], sorted(g["sources"]),
                               tags, list(w() if callable(w) else w), via, scope))
        out.sort(key=lambda f: (f.kind, f.target, f.via if f.via is not None else -1, f.cls,
                                LEVELS.index(f.layer), f.sources, sorted(f.tags)))
        return out


def _to_sinks(views: Views, sinks: list[Sink]) -> dict[str, list[tuple[dict, dict, bool]]]:
    """Per conflict kind: backward layered searches in G from the conflicting sinks, as a list of
    (level, parent, cluster_only): one from the CTA sinks, and one from the remote (cluster) sinks
    when there are any. level[n] = the weakest level at which n reaches such a sink in G;
    path(parent, n) runs sink -> ... -> n."""
    pred = views.pred("G")
    out = {}
    for kind in CONFLICTS:
        ts = _sinks_of(kind, sinks)
        searches = []
        for cluster in (False, True):
            nodes = [t.node for t in ts if t.cluster == cluster]
            if nodes:
                level, parent = layered_reach(pred, nodes)
                searches.append((level, parent, cluster))
        out[kind] = searches
    return out


def _best(fg: FenceGraph, node, searches, sinks_at: dict) -> tuple | None:
    """For a node with sync_rel edges (out(r) or a ca_mbar node): the best way its hand-off reaches
    a conflicting sink in G, as (level, hub, edge_cluster, cluster_only, witness_sink, parent), or
    None. A CTA-scope route is preferred over a cluster-only one; then the weakest level, which is
    max(edge level out(r) -> hub, level hub -> sink), minimized over the hubs."""
    best = None
    for _, hub, d in fg.g.out_edges(node, data=True):
        if d["kind"] != "sync_rel":
            continue
        el = edge_level(d)
        for level, parent, cluster_only in searches:
            if hub not in level:
                continue
            key = (cluster_only, max(el, level[hub]))
            if best is None or key < best[0]:
                best = (key, hub, d["cluster"], parent)
    if best is None:
        return None
    (cluster_only, lv), hub, edge_cluster, parent = best
    sink_node = path(parent, hub)[0]
    return lv, hub, edge_cluster, cluster_only, sinks_at[sink_node], parent


def _qualifying(fg: FenceGraph, to_sinks: dict, sinks_at: dict) -> dict[str, dict[int, tuple]]:
    """Qualifying releases per conflict kind: r -> (level, hub, edge cluster, cluster only, sink,
    parent), see _best."""
    qual: dict[str, dict[int, tuple]] = {}
    for kind in CONFLICTS:
        qual[kind] = {}
        if not to_sinks[kind]:
            continue
        for r in fg.releases:
            hit = _best(fg, n_out(r), to_sinks[kind], sinks_at)
            if hit is not None:
                qual[kind][r] = hit
    return qual


def qualifying_releases(fg: FenceGraph, sinks: list[Sink] | None = None,
                        views: Views | None = None, cta_only: bool = True) -> dict[str, set[int]]:
    """Strict's qualifying releases Q per conflict kind ('w': releases whose hand-off reaches a
    conflicting sink of a write source, i.e. any sink; 'r': one that writes shared memory), in G.
    With cta_only, a release counts only through a CTA-scope (non-cluster) sink, as the placer
    needs (P4 D1); without it, also through remote sinks, as strict_findings does.
    For P4 (`personal/p4-plan.md` D1); the same searches as strict_findings."""
    sinks = fg.sinks if sinks is None else sinks
    views = views or Views(fg.g)
    if cta_only:
        sinks = [t for t in sinks if not t.cluster]
    if not sinks:
        return {kind: set() for kind in CONFLICTS}
    qual = _qualifying(fg, _to_sinks(views, sinks), {t.node: t for t in sinks})
    return {kind: {r for r, hit in q.items() if not hit[3]} for kind, q in qual.items()}


def qualifying_acquires(fg: FenceGraph, sources: list[Source] | None = None,
                        views: Views | None = None, cta_only: bool = True) -> dict[str, set[int]]:
    """Issuer's acquires that matter A per conflict kind: 'w' = acquires whose sync_acq hub some
    write source reaches in G, 'r' = some read-only source does. With cta_only, cluster sources
    are left out. For P4 D1; the same hub search as issuer_findings."""
    sources = fg.sources if sources is None else sources
    views = views or Views(fg.g)
    if cta_only:
        sources = [s for s in sources if not s.cluster]
    out: dict[str, set[int]] = {kind: set() for kind in CONFLICTS}
    if not sources:
        return out
    pred_g = views.pred("G")
    kind_at: dict = {}
    for s in sources:
        kind_at.setdefault(s.node, set()).add(_kind(s))
    seen_hub: dict = {}
    for a in fg.acquires:
        for hub, _, d in fg.g.in_edges(n_out(a), data=True):
            if d["kind"] != "sync_acq":
                continue
            kinds = seen_hub.get(hub)
            if kinds is None:
                back = reach(pred_g, [hub])
                kinds = seen_hub[hub] = {k for n in back if n in kind_at for k in kind_at[n]}
            for k in kinds:
                out[k].add(a)
    return out


def strict_findings(fg: FenceGraph, sources: list[Source] | None = None,
                    sinks: list[Sink] | None = None, views: Views | None = None) -> list[Finding]:
    """Strict findings ('handoff', 'same-thread', 'unfixable'); see the module docstring.
    `sources`/`sinks` restrict the inputs; None means all of fg's."""
    sources = fg.sources if sources is None else sources
    sinks = fg.sinks if sinks is None else sinks
    views = views or Views(fg.g)
    merged = _Merger("strict")
    if not sources or not sinks:
        return []
    sinks_at = {t.node: t for t in sinks}
    to_sinks = _to_sinks(views, sinks)

    # 1. qualifying releases per conflict kind: r -> (level, hub, edge cluster, cluster only, sink)
    qual = _qualifying(fg, to_sinks, sinks_at)
    stops = {kind: frozenset(n_in(r) for r in q) for kind, q in qual.items()}

    succ_p = views.succ("P")
    for src in sources:
        kind = _kind(src)
        conflicting = _sinks_of(kind, sinks)
        if not conflicting:
            continue
        stags = _source_tags(src)
        if src.kind == "cpasync_mbar":
            # 3. no fence can follow the copying thread's own completion observation
            hit = _best(fg, src.node, to_sinks[kind], sinks_at)
            if hit is None:
                continue
            lv, hub, edge_cluster, cluster_only, t, parent = hit
            tags = stags | _sink_tags(t) | ({"via-remote-capable"} if edge_cluster else set())
            merged.add("unfixable", t.instr, conflict_class(src, t), lv, tags, src,
                       lambda node=src.node, hub=hub, parent=parent: [node] + path(parent, hub)[::-1])
            continue
        if src.kind not in ORDINARY:
            continue
        q = qual[kind]
        if src.instr in q:          # the access is itself the release: no fence can go between
            lv, hub, edge_cluster, cluster_only, t, _ = q[src.instr]
            tags = stags | ({"via-remote-capable"} if edge_cluster else set())
            if cluster_only:
                tags.add("cluster-sink")
            merged.add("handoff", src.instr, conflict_class(src, t), lv, tags, src, [src.node])
        # 2. program order from the access, up to the qualifying releases
        parent = parents(succ_p, [src.node], stops[kind])
        for r, (lv, hub, edge_cluster, cluster_only, t, _) in q.items():
            if r == src.instr or n_in(r) not in parent:
                continue
            tags = stags | ({"via-remote-capable"} if edge_cluster else set())
            if cluster_only:
                tags.add("cluster-sink")
            merged.add("handoff", r, conflict_class(src, t), lv, tags, src,
                       lambda p=parent, r=r: path(p, n_in(r)))
        for t in conflicting:
            if t.node in parent:
                merged.add("same-thread", t.instr, conflict_class(src, t), 0,
                           stags | _sink_tags(t), src, lambda p=parent, t=t: path(p, t.node))
    return merged.findings()


def issuer_findings(fg: FenceGraph, sources: list[Source] | None = None,
                    sinks: list[Sink] | None = None, views: Views | None = None) -> list[Finding]:
    """Issuer findings ('issuer', 'same-thread'); see the module docstring."""
    sources = fg.sources if sources is None else sources
    sinks = fg.sinks if sinks is None else sinks
    views = views or Views(fg.g)
    merged = _Merger("issuer")
    if not sources or not sinks:
        return []

    # 1. acquires that matter: per distinct acquire hub, the sources that reach it in G
    acq_hubs: dict[int, list[tuple]] = {}           # acquire -> [(hub, edge level, edge cluster)]
    for a in fg.acquires:
        for hub, _, d in fg.g.in_edges(n_out(a), data=True):
            if d["kind"] == "sync_acq":
                acq_hubs.setdefault(a, []).append((hub, edge_level(d), d["cluster"]))
    pred_g = views.pred("G")
    src_nodes = {s.node for s in sources}
    at_hub: dict = {}                               # hub -> (level, parent) of a backward search
    for hub in {h for hs in acq_hubs.values() for h, _, _ in hs}:
        level, parent = layered_reach(pred_g, [hub])
        if src_nodes.intersection(level):
            at_hub[hub] = (level, parent)

    # per acquire, its sources (those reaching one of its hubs in G), grouped by what decides a
    # finding's key apart from the sink: (rw, level, source tags with the hand-off edge's tag)
    per_acq: dict[int, dict[tuple, list]] = {}
    for a, hubs in acq_hubs.items():
        groups: dict[tuple, list] = {}
        for src in sources:
            best = None
            for hub, el, edge_cluster in hubs:
                if hub in at_hub and src.node in at_hub[hub][0]:
                    key = (max(el, at_hub[hub][0][src.node]), edge_cluster, hub)
                    if best is None or key[:2] < best[:2]:
                        best = key
            if best is None:
                continue
            lv, edge_cluster, hub = best
            tags = _source_tags(src) | ({"via-remote-capable"} if edge_cluster else set())
            groups.setdefault((src.rw, lv, frozenset(tags)), []).append((src, hub))
        if groups:
            per_acq[a] = groups

    pred_p = views.pred("P")
    for t in sinks:
        if not any(conflict_class(s, t) for s in sources):
            continue
        ttags = _sink_tags(t)
        back = parents(pred_p, [t.node])            # path(back, n) runs t.node -> ... -> n
        # 2. issuer(a, t): out(a) reaches t in program order, and some conflicting source reaches
        #    a's hub in G. The leg starts at out(a): a fence before the acquire is not on it.
        for a, groups in per_acq.items():
            if n_out(a) not in back:
                continue
            for (rw, lv, stags), members in groups.items():
                cls = conflict_class(members[0][0], t)
                if cls is None:
                    continue

                def witness(src, hub, a=a, back=back):
                    g_leg = path(at_hub[hub][1], src.node)[::-1]     # src -> ... -> hub
                    return g_leg + path(back, n_out(a))[::-1]        # out(a) -> ... -> t
                for src, hub in members:
                    merged.add("issuer", t.instr, cls, lv, stags | ttags, src,
                               lambda src=src, hub=hub, w=witness: w(src, hub), via=a)
        for src in sources:
            if src.kind in ORDINARY and src.node in back and (cls := conflict_class(src, t)):
                merged.add("same-thread", t.instr, cls, 0, _source_tags(src) | ttags, src,
                           lambda s=src, back=back: path(back, s.node)[::-1])
    return merged.findings()
