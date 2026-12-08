"""The checker (P3): findings per reading, and one report per kernel entry.

Interface frozen 2026-12-03 (P3 step 0, `personal/p3-plan.md`, D1, D2, D8). check.py owns the data
model, the Relaxed reading and the report; readings.py owns Strict and Issuer; explain.py owns the
fence classes, `alt-route-fenced`, `reg-consumed` and the triage hints; srcloc.py the source lines.
Change a name or field here only through the plan.

Graphs (reach.py): H = fences block, G = fences passable, P = H without sync edges.

Readings
    relaxed   M★ (headline): a conflicting (s, t) with s ~> t in H. Verdict per entry:
              'unverified' if fg has an unverified note; else 'unfenced' if any CTA-scope finding;
              else 'race' if a cpasync-unobserved note exists; else 'clean'.
    strict    MT-sufficient (readings.strict_findings): each accessor fences before its hand-off.
    issuer    MI (readings.issuer_findings): the issuer fences after its acquire.
    defensive strict ∪ issuer (no findings of its own; `defensive_verdict`).

Conflict (`conflict_class`): a source that writes conflicts with every sink; a source that only
reads conflicts only with sinks that write shared memory.
    'w->async-r'  a generic write, then an async op that reads it (stale read: TMA store, wgmma,
                  tcgen05.mma, tcgen05.cp, bulk s2s/reduce reading the source)
    'r->async-w'  a generic read, then an async op that writes it (read, then reload: TMA load, CLC)
    'w->async-w'  a generic write, then an async write of the same memory (a TMA load over a store)
A write source against a read-write sink is 'w->async-r'.

Tiers (bug hunt), CTA-scope findings only (cluster scope is out of model, F8): tier 1 = a source
in some relaxed finding (missing under every reading); tier 2 = a source in some strict finding and
in no relaxed finding.

Scope: a finding whose source or sink is itself remote (Source.cluster / Sink.cluster) has scope
'cluster' (out of model, F8); everything else is 'cta', including pairs joined only through
remote-capable sync edges (tag 'via-remote-capable', review S1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import reach
from .graph import FenceGraph, Note, Sink, Source
from .reach import Views

READINGS = ("relaxed", "strict", "issuer")
VERDICTS = ("clean", "unfenced", "race", "unverified")
CLASSES = ("w->async-r", "r->async-w", "w->async-w")
KINDS = ("pair", "handoff", "issuer", "same-thread", "unfixable")
FENCE_CLASSES = ("needed", "shadowed", "unexplained", "not-cta", "one-way")

# Finding tags (D2). Source/sink tags come from the graph's tables; pair tags from the search.
SOURCE_TAGS = ("generic", "maybe", "tmem_alloc", "cpasync_wait", "cpasync_mbar")
PRECISION_TAGS = ("may-alias", "one-location-only")      # from address.pair_tag ('aliasing' -> 'may-alias')
OTHER_TAGS = ("W1-marked", "W1-unmarked", "TC1-marked", "TC1-unmarked", "via-remote-capable",
              "alt-route-fenced", "reg-consumed", "cluster-source", "cluster-sink", "no-site",
              "one-way-fence")


@dataclass
class Finding:
    """One target (a sink, or a release for 'handoff') with the sources that reach it unfenced.

    Sources of one target are merged into one finding when they share (cls, layer, tags); so one
    target can have several findings. Pairs themselves are not stored (ex77 has 201k)."""
    reading: str            # 'relaxed' | 'strict' | 'issuer'
    kind: str               # 'pair' (relaxed) | 'handoff' (strict: src -> in(release))
                            # | 'issuer' (issuer: out(acquire) -> sink) | 'same-thread' (strict/issuer:
                            # src -> sink in P) | 'unfixable' (strict: a cpasync_mbar source)
    target: int             # instruction index (fg.classified.instrs): the sink; the release for 'handoff'
    cls: str                # one of CLASSES
    layer: str              # reach.LEVELS name. relaxed: the weakest layer joining the pair in H;
                            # handoff: the weakest layer at which the release reaches a conflicting
                            # sink in G; issuer: the weakest layer at which a conflicting source reaches
                            # the acquire in G; same-thread: 'po'
    sources: list[int]      # Source.instr of every source merged here, sorted
    tags: frozenset = frozenset()
    witness: list = field(default_factory=list)   # node path for the first source, in its layer
    via: int | None = None  # 'issuer': the acquire instruction; otherwise None
    scope: str = "cta"      # 'cta' | 'cluster'
    triage: str = ""        # explain.triage_hint(...) (D7); the hand verdict lives in the triage file


@dataclass
class FenceInfo:
    """One existing fence (D5)."""
    instr: int
    cls: str                # one of FENCE_CLASSES
    reason: str = ""        # 'mbarrier.init neighbour' | 'after bulk_wait' | 'no source before' | ''


@dataclass
class Report:
    """The checker's result for one .entry."""
    file: str
    entry: str
    arch: str               # the module's .target, e.g. 'sm_90a'
    verdict: dict[str, str]                       # reading (and 'defensive') -> one of VERDICTS
    findings: list[Finding] = field(default_factory=list)
    fences: list[FenceInfo] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)   # fg.notes, unchanged
    residue: int = 0                              # len(sites.residue(fg))
    counts: dict = field(default_factory=dict)    # pairs per (reading, cls, layer), sources, sinks, time_s
    async_generic: object = None                  # asyncgen.AsyncGenResult when check(async_generic=True)

    def tiers(self) -> dict[int, int]:
        """Source instruction -> tier (1 or 2), see the module docstring."""
        cta = [f for f in self.findings if f.scope == "cta"]
        tier1 = {s for f in cta if f.reading == "relaxed" for s in f.sources}
        tier2 = {s for f in cta if f.reading == "strict" for s in f.sources} - tier1
        return {**{s: 1 for s in tier1}, **{s: 2 for s in tier2}}


def conflict_class(src: Source, sink: Sink) -> str | None:
    """The conflict class of (src, sink), or None if they do not conflict."""
    if "w" in src.rw:
        return "w->async-r" if "r" in sink.rw else "w->async-w"
    if "w" in sink.rw:
        return "r->async-w"
    return None


def verdict_of(fg: FenceGraph, findings: list[Finding]) -> str:
    """The verdict of one reading: 'unverified' if fg has an unverified note; else 'unfenced' if
    any finding has scope 'cta'; else 'race' if fg has a cpasync-unobserved note; else 'clean'."""
    if fg.unverified:
        return "unverified"
    if any(f.scope == "cta" for f in findings):
        return "unfenced"
    if any(n.kind == "cpasync-unobserved" for n in fg.notes):
        return "race"
    return "clean"


def relaxed_findings(fg: FenceGraph, sources: list[Source] | None = None,
                     sinks: list[Sink] | None = None, views: Views | None = None,
                     address: bool = True) -> list[Finding]:
    """The Relaxed (M★) findings: every conflicting (s, t) with s ~> t in H, merged per target
    (see Finding). `sources`/`sinks` restrict the inputs (the oracle passes the tagged test pair);
    None means all of fg's. Layers and witnesses come from reach.layered_reach over H. With
    address=False, no precision tag is computed (address.analyze costs 4.6x the build)."""
    return _relaxed(fg, sources, sinks, views, address).findings


# ---- Relaxed: implementation

# Reuse one reach set for every source whose node leads, by a straight line of single program-order
# successors through non-sink nodes, to the same node (D4 speed-up). Off only in tests that show
# it gives the same results.
_SHARE_REACH = True

_F_CLUSTER, _F_UNI = 1, 2           # witness flags: a remote-capable sync edge, a one-way fence
_FLAG_TAGS = {f: frozenset(t for bit, t in ((_F_CLUSTER, "via-remote-capable"), (_F_UNI, "one-way-fence"))
                           if f & bit) for f in range(4)}


@dataclass
class _Relaxed:
    findings: list[Finding]
    residue: set                    # (source instr, sink instr) pairs no cuttable edge separates
    pairs: int                      # conflicting (source, sink) pairs found
    by_class: dict                  # cls -> layer -> pairs


def _edge_flags(g) -> dict:
    """(u, v) -> witness flags, for the edges that set any."""
    out = {}
    for u, v, d in g.edges(data=True):
        f = 0
        if d["kind"] in reach.SYNC_KINDS and d.get("cluster"):
            f |= _F_CLUSTER
        if d["kind"] == "instr" and d.get("fence_uni"):
            f |= _F_UNI
        if f:
            out[u, v] = f
    return out


def _source_tags(src: Source) -> frozenset:
    tags = {src.kind} if src.kind in SOURCE_TAGS else set()
    if src.generic:
        tags.add("generic")
    if src.maybe:
        tags.add("maybe")
    if src.cluster:
        tags.add("cluster-source")
    return frozenset(tags)


def _sink_tags(sink: Sink) -> frozenset:
    tags = {sink.marker} if sink.marker else set()
    if sink.cluster:
        tags.add("cluster-sink")
    return frozenset(tags)


class _Precision:
    """address.pair_tag with the regions of each source and sink computed once, mapped to the
    displayed tag ('aliasing' -> 'may-alias': not proven disjoint)."""

    def __init__(self, fg: FenceGraph):
        self.fg, self.src, self.sink = fg, {}, {}

    def tag(self, src: Source, sink: Sink) -> str:
        from . import address
        a = self.src.get(id(src))
        if a is None:
            a = self.src[id(src)] = address.source_regions(self.fg, src)
        b = self.sink.get(id(sink))
        if b is None:
            b = self.sink[id(sink)] = address.sink_regions(self.fg, sink)
        if not a or not b or any(address.may_alias(x.addr, y.addr, x.size, y.size) for x in a for y in b):
            return "may-alias"
        return "one-location-only"


def residue_pairs(fg: FenceGraph, views: Views | None = None, sources: list[Source] | None = None,
                  sinks: list[Sink] | None = None, uncuttable=frozenset()) -> set[tuple[int, int]]:
    """Conflicting (source instr, sink instr) pairs joined in H by a path with no cuttable edge:
    no fence site separates them. Equals sites.residue(fg) for the default inputs, on adjacency
    lists instead of a networkx view. `uncuttable` (the placer's own: unmarked-MMA spans,
    --no-predicated arms) counts as not cuttable too."""
    sources = fg.sources if sources is None else sources
    sinks = fg.sinks if sinks is None else sinks
    space = views.space if views is not None else "cta"
    succ = reach.adjacency(fg.g, "H", space,
                           keep=lambda u, v, d: not d["cuttable"] or (u, v) in uncuttable)
    sinks_at: dict = {}
    for sk in sinks:
        sinks_at.setdefault(sk.node, []).append(sk)
    out = set()
    for src in sources:
        seen = reach.reach(succ, [src.node])
        for node, sks in sinks_at.items():
            if node in seen:
                out.update((src.instr, sk.instr) for sk in sks if conflict_class(src, sk))
    return out


def _relaxed(fg: FenceGraph, sources, sinks, views, address: bool) -> _Relaxed:
    sources = fg.sources if sources is None else sources
    sinks = fg.sinks if sinks is None else sinks
    views = views if views is not None else Views(fg.g)
    succ = views.succ("H")
    residue = residue_pairs(fg, views, sources, sinks)

    sinks_at: dict = {}
    for j, sk in enumerate(sinks):
        sinks_at.setdefault(sk.node, []).append(j)
    sink_tags = [_sink_tags(sk) for sk in sinks]
    flags_of = _edge_flags(fg.g)
    prec = _Precision(fg) if address else None

    # straight-line program order: node -> its only successor, when the search from node
    # is the search from that successor (one PO edge, into a node that is no sink)
    nxt, rep_of = {}, {}

    def rep(node):
        trail, on_trail, cur = [], {node}, node
        while cur not in rep_of:
            out = succ.get(cur, ())
            if (len(out) == 1 and out[0][1] == reach.PO and out[0][0] not in sinks_at
                    and out[0][0] not in on_trail):
                nxt[cur] = out[0][0]
                trail.append(cur)
                on_trail.add(out[0][0])
                cur = out[0][0]
            else:
                rep_of[cur] = cur
        for t in trail:
            rep_of[t] = rep_of[cur]
        return rep_of[cur]

    pflag: dict = {}

    def prefix_flags(node, r):
        trail = []
        while node != r and node not in pflag:
            trail.append(node)
            node = nxt[node]
        f = pflag.get(node, 0)
        for t in reversed(trail):
            f |= flags_of.get((t, nxt[t]), 0)
            pflag[t] = f
        return f

    def prefix_nodes(node, r):
        out = []
        while node != r:
            out.append(node)
            node = nxt[node]
        return out

    groups: dict = {}
    for i in sorted(range(len(sources)), key=lambda i: (sources[i].instr, i)):
        node = sources[i].node
        groups.setdefault(rep(node) if _SHARE_REACH else node, []).append(i)

    found: dict = {}            # key -> Finding
    first: dict = {}            # key -> the smallest source instr merged so far (owns the witness)
    by_class: dict = {}
    n_pairs = 0
    for r, members in groups.items():
        level, parent = reach.layered_reach(succ, [r])
        hits = [(node, level[node]) for node in sinks_at if node in level]
        if not hits:
            continue
        tflag = {r: 0}

        def tree_flags(node):
            trail = []
            while node not in tflag:
                trail.append(node)
                node = parent[node]
            f = tflag[node]
            for t in reversed(trail):
                f |= flags_of.get((parent[t], t), 0)
                tflag[t] = f
            return f

        for i in members:
            src = sources[i]
            stags = _source_tags(src)
            pf = prefix_flags(src.node, r) if src.node != r else 0
            for node, lv in hits:
                fl = pf | tree_flags(node)
                for j in sinks_at[node]:
                    sk = sinks[j]
                    cls = conflict_class(src, sk)
                    if cls is None:
                        continue
                    n_pairs += 1
                    layer = reach.LEVELS[lv]
                    per = by_class.setdefault(cls, {})
                    per[layer] = per.get(layer, 0) + 1
                    tags = stags | sink_tags[j] | _FLAG_TAGS[fl]
                    if (src.instr, sk.instr) in residue:
                        tags = tags | {"no-site"}
                    if prec is not None:
                        tags = tags | {prec.tag(src, sk)}
                    scope = "cluster" if src.cluster or sk.cluster else "cta"
                    key = (j, cls, lv, tags, scope)
                    f = found.get(key)
                    if f is None or src.instr < first[key]:
                        witness = prefix_nodes(src.node, r) + reach.path(parent, node)
                        if f is None:
                            f = found[key] = Finding("relaxed", "pair", sk.instr, cls, layer, [],
                                                     tags, witness, scope=scope)
                        f.witness = witness
                        first[key] = src.instr
                    f.sources.append(src.instr)

    findings = list(found.values())
    for f in findings:
        f.sources = sorted(set(f.sources))
    findings.sort(key=lambda f: (f.target, CLASSES.index(f.cls), reach.LEVELS.index(f.layer),
                                 sorted(f.tags), f.sources))
    return _Relaxed(findings, residue, n_pairs, by_class)


def defensive_verdict(verdict: dict[str, str]) -> str:
    """Combine the strict and issuer verdicts: the worse of the two in VERDICTS order
    ('unverified' > 'unfenced' > 'race' > 'clean')."""
    worst = {"clean": 0, "race": 1, "unfenced": 2, "unverified": 3}
    return max((verdict["strict"], verdict["issuer"]), key=worst.__getitem__)


def check(fg: FenceGraph, readings: tuple[str, ...] = READINGS, sources: list[Source] | None = None,
          sinks: list[Sink] | None = None, address: bool = True, explain: bool = True,
          file: str = "", async_generic: bool = False) -> Report:
    """Run the readings on one fence graph and assemble its Report: verdicts (plus 'defensive'
    when both strict and issuer ran), findings, fence classes and triage hints (explain=True),
    notes, residue and counts. One reach.Views is shared by every reading.

    Relaxed always runs (the residue, the counts and the tiers rest on it); `readings` adds Strict
    and Issuer. `residue` counts the residue pairs among the (filtered) inputs: len(sites.residue(fg))
    when sources and sinks are None. counts: 'pairs' {reading: n} and 'by_class' {reading: {cls:
    {layer: n}}} (relaxed pairs), 'findings' {reading: n}, 'sources', 'sinks' (inputs), 'time_s'."""
    unknown = set(readings) - set(READINGS)
    if unknown:
        raise ValueError(f"unknown readings {sorted(unknown)}; expected some of {READINGS}")
    t0 = time.perf_counter()
    views = Views(fg.g)
    rel = _relaxed(fg, sources, sinks, views, address)
    by_reading = {"relaxed": rel.findings}
    if "strict" in readings or "issuer" in readings:
        from . import readings as _readings
        if "strict" in readings:
            by_reading["strict"] = _readings.strict_findings(fg, sources, sinks, views)
        if "issuer" in readings:
            by_reading["issuer"] = _readings.issuer_findings(fg, sources, sinks, views)
    verdict = {r: verdict_of(fg, fs) for r, fs in by_reading.items()}
    if "strict" in verdict and "issuer" in verdict:
        verdict["defensive"] = defensive_verdict(verdict)
    findings = [f for r in READINGS for f in by_reading.get(r, ())]
    fences: list[FenceInfo] = []
    if explain:
        from . import explain as _explain
        fences = _explain.fence_classes(fg, views)
        _explain.annotate(fg, findings, views)      # alt-route-fenced, reg-consumed, then triage hints
    target = (fg.module.target or "").split(",")[0].strip()
    counts = {
        "pairs": {"relaxed": rel.pairs},
        "by_class": {"relaxed": rel.by_class},
        "findings": {r: len(fs) for r, fs in by_reading.items()},
        "sources": len(fg.sources if sources is None else sources),
        "sinks": len(fg.sinks if sinks is None else sinks),
    }
    report = Report(file, fg.func.name, target, verdict, findings, fences, list(fg.notes),
                    len(rel.residue), counts)
    if async_generic:                               # P3 step 9: a warning class, no verdict change
        from .asyncgen import async_generic as _async_generic
        report.async_generic = _async_generic(fg, views, address)
        counts["async_generic"] = len(report.async_generic.findings)
    counts["time_s"] = round(time.perf_counter() - t0, 4)
    return report


def signature(fg: FenceGraph, f: Finding, lines=None) -> tuple:
    """A key that is equal for the same finding in different entries or files (D4): reading, kind,
    cls, layer, tags, scope, the op families of the sources and of the target, and, when `lines`
    (a srcloc.LineInfo) is given, the innermost .loc (path, line) of the target and of each source.
    No entry name and no PTX line numbers.

    Op family: a source is (kind, rw, base opcode), e.g. ('plain', 'w', 'st'); a target that is a
    sink is its sink kind ('tma_load', 'wgmma', ...), any other target (a release) the first two
    opcode parts ('bar.sync', 'mbarrier.arrive'); the acquire of an 'issuer' finding likewise."""
    instrs = fg.classified.instrs
    by_instr: dict[int, Source] = {}
    for s in fg.sources:
        by_instr.setdefault(s.instr, s)
    sink_kind = {sk.instr: sk.kind for sk in fg.sinks}

    def op2(k: int) -> str:
        return ".".join(instrs[k].op.split(".")[:2])

    def src_family(k: int) -> tuple:
        s = by_instr.get(k)
        return (s.kind, s.rw, instrs[k].base) if s is not None else ("?", "", op2(k))

    target = (sink_kind[f.target] if f.kind != "handoff" and f.target in sink_kind
              else op2(f.target))
    key = (f.reading, f.kind, f.cls, f.layer, tuple(sorted(f.tags)), f.scope,
           tuple(sorted(set(map(src_family, f.sources)))), target,
           None if f.via is None else op2(f.via))
    if lines is None:
        return key

    def where(k: int):
        frames = lines.frames(k)
        return tuple(frames[0]) if frames else None

    src_locs = tuple(sorted({where(k) for k in f.sources}, key=repr))
    via_loc = None if f.via is None else where(f.via)
    return key + (where(f.target), src_locs, via_loc)
