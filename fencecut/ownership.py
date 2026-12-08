"""Fence ownership for `optimize` (P4, `personal/p4-plan.md` D4; main plan §B4, F4).

`optimize` deletes the fences fencecut *owns* and re-places them at minimum cost; every other proxy
fence is *pinned* (kept, with a reason). Ownership is decided per fence F of fg.fences, first
failing rule wins:

  kind      'one-way' (F.uni); '.global' (covers {global}); '.shared::cluster' (covers {cta,
            cluster}); 'unqualified (kept whole)' (covers {cta, cluster, global}, not split).
            A two-way '.shared::cta' fence (covers {cta}) goes on to the rules below; so does an
            unqualified fence that is split (F4), for its '.shared::cta' half.
  2         'unverified entry'  fg has an 'unverified' note (every fence of the entry is pinned)
  3         explain.pin_reason(fg, F) ('mbarrier.init neighbour', 'after bulk_wait')
  4         'no CTA-scope route'  F is not on a CTA-scope route by the first-instance test
            (explain.first_instance_fences with the sources and sinks that are not .cluster). The
            plain s ~> F ~> t test of explain.fence_classes is vacuous in loops; first-instance
            also owns both of two fences in series (one shadows the other, both must go).
  5         'cluster-scope route'  F is on a first-instance route from a cluster source to any
            sink, or from any source to a cluster sink
  6         'no cuttable neighbour'  in(F) has no cuttable in-edge (inside an mma group or a spin
            loop): F could not even be put back where it is.

Split (F4): an unqualified fence is split into '.shared::cta' + '.global' iff not
keep_unqualified, not module_cluster_access(mod), the entry has no cluster source or sink, and
the entry is not unverified (the split is itself a rewrite; decided 2026-12-04). A split fence's
'.global' half is always pinned; its instruction is listed in `split`, and in `owned` (its cta
half is owned) or `pinned` (with the reason its cta half failed).

Edges are (u, v) tuples of fg.g. `shipped` holds the in-edge of in(F) of each owned fence (the
shipped placement as a mincut candidate); `kept_edges` the cuttable edges into in(F) or out of
out(F) whose `guard` equals F's own guard (None, or (pred, neg) for '@p fence'): a fence there is
the shipped one, kept (kappa = 0, plan D3). An edge between two owned fences belongs to both;
`edge_owner` gives it to the fence whose in-edge it is.

module_cluster_access: a `mapa`, or a generic-proxy instruction (ld, st, atom, red, mbarrier, cvta)
whose opcode names '.shared::cluster', in any function of the module. Async-proxy spellings
(cp.async.bulk* / TMA destinations, tcgen05.commit's mbarrier operand) do not count: an own-CTA
address is a valid '.shared::cluster' address, and a remote async op is already a cluster sink of
its entry. The fence itself (fence.proxy.async.shared::cluster) does not count either.

new_async_generic: async -> generic warnings (asyncgen.AsyncGenResult) present after an edit but not
before, matched by original instruction identity: (op, wait, write) by ordinal among the
instructions an edit cannot add or remove (every instruction but `bra` and `fence.proxy.*`, as in
scripts/check_sites.py: inserted fences, commented-out fences, F4 splits and trampoline `bra`s do
not shift identity).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from . import explain
from .graph import Fence, FenceGraph, n_in, n_out
from .reach import Views, parents, path

CTA = frozenset({"cta"})
CLUSTER = frozenset({"cta", "cluster"})
GLOBAL = frozenset({"global"})
UNQUALIFIED = frozenset({"cta", "cluster", "global"})

# Pin reasons (short, stable strings; pin_reason's own texts are passed through unchanged).
ONE_WAY = "one-way"
DOT_GLOBAL = ".global"
DOT_CLUSTER = ".shared::cluster"
KEPT_WHOLE = "unqualified (kept whole)"
UNVERIFIED = "unverified entry"
NO_CTA_ROUTE = "no CTA-scope route"
CLUSTER_ROUTE = "cluster-scope route"
NO_CUT = "no cuttable neighbour"

GENERIC_BASES = frozenset({"ld", "st", "atom", "red", "mbarrier", "cvta"})


@dataclass
class Ownership:
    owned: list[int] = field(default_factory=list)      # fence instrs that optimize deletes and
                                                        # re-places (a split fence: its cta half)
    pinned: dict[int, str] = field(default_factory=dict)  # fence instr -> reason; every proxy fence
                                                          # is in exactly one of owned / pinned
    split: list[int] = field(default_factory=list)      # unqualified fences rewritten as
                                                        # '.shared::cta' + '.global' (F4)
    shipped: frozenset = frozenset()       # the cuttable in-edge of in(F), one per owned fence
    kept_edges: frozenset = frozenset()    # cuttable edges next to an owned fence, same guard
    edge_owner: dict = field(default_factory=dict)      # kept edge -> owned fence instr


def _guard(fg: FenceGraph, k: int):
    s = fg.classified.instrs[k]
    return None if s.pred is None else (s.pred, s.pred_neg)


def _cuttable_in_edges(fg: FenceGraph, k: int) -> list:
    g = fg.g
    node = n_in(k)
    return sorted(((u, node) for u in g.predecessors(node) if g[u][node]["cuttable"]), key=repr)


def ownership(fg: FenceGraph, views: Views | None = None, *, keep_unqualified: bool = False,
              module_cluster_access: bool = False, pins: dict | None = None) -> Ownership:
    """Owned and pinned fences of one entry, the F4 split, and the edges optimize needs (see the
    module docstring). `module_cluster_access` is module_cluster_access(fg.module), passed in so a
    caller computes it once per module. `pins` (fence instr -> reason) pins further fences, after
    the unverified rule (place.py uses it for D4.6: a fence on a new async->generic route)."""
    views = views if views is not None else Views(fg.g)
    cta_sources = [s for s in fg.sources if not s.cluster]
    cta_sinks = [t for t in fg.sinks if not t.cluster]
    cluster_sources = [s for s in fg.sources if s.cluster]
    cluster_sinks = [t for t in fg.sinks if t.cluster]
    unverified = bool(fg.unverified)
    split_ok = not (keep_unqualified or module_cluster_access or cluster_sources or cluster_sinks
                    or unverified)

    result = Ownership()
    candidates: list[int] = []                 # fences whose cta half goes on to rules 2-6
    for f in fg.fences:
        k = f.instr
        if f.uni:
            result.pinned[k] = ONE_WAY
        elif f.covers == GLOBAL:
            result.pinned[k] = DOT_GLOBAL
        elif f.covers == CLUSTER:
            result.pinned[k] = DOT_CLUSTER
        elif f.covers == UNQUALIFIED:
            if split_ok:
                result.split.append(k)
                candidates.append(k)
            else:
                result.pinned[k] = KEPT_WHOLE
        elif f.covers == CTA:
            candidates.append(k)
        else:                                  # not produced by classify.py today
            result.pinned[k] = "covers " + ",".join(sorted(f.covers))

    lazy: dict[str, set] = {}

    def routes(name: str) -> set:
        if name not in lazy:
            if name == "cta":
                found = explain.first_instance_fences(fg, views, cta_sources, cta_sinks)
            else:
                found = {}
                if cluster_sources:
                    found |= explain.first_instance_fences(fg, views, cluster_sources, fg.sinks)
                if cluster_sinks:
                    found |= explain.first_instance_fences(fg, views, fg.sources, cluster_sinks)
            lazy[name] = set(found)
        return lazy[name]

    for k in candidates:
        why = ""
        if unverified:
            why = UNVERIFIED
        if not why and pins and k in pins:
            why = pins[k]
        if not why:
            why = explain.pin_reason(fg, k)
        if not why and k not in routes("cta"):
            why = NO_CTA_ROUTE
        if not why and k in routes("cluster"):
            why = CLUSTER_ROUTE
        if not why and not _cuttable_in_edges(fg, k):
            why = NO_CUT
        if why:
            result.pinned[k] = why
        else:
            result.owned.append(k)

    shipped, kept, owner_in, owner_out = set(), set(), {}, {}
    g = fg.g
    for k in result.owned:
        ins = _cuttable_in_edges(fg, k)
        shipped.add(ins[0])
        guard = _guard(fg, k)
        for e in ins:
            if g.edges[e]["guard"] == guard:
                kept.add(e)
                owner_in[e] = k
        o = n_out(k)
        for v in sorted(g.successors(o), key=repr):
            d = g[o][v]
            if d["cuttable"] and d["guard"] == guard:
                kept.add((o, v))
                owner_out.setdefault((o, v), k)
    result.shipped = frozenset(shipped)
    result.kept_edges = frozenset(kept)
    result.edge_owner = {e: owner_in.get(e, owner_out.get(e)) for e in kept}
    return result


def passable(fg: FenceGraph, owned) -> FenceGraph:
    """A copy of fg in which the owned fences no longer block: on their instr edges `fence` is
    cleared (a split unqualified fence keeps {'global'}, its '.global' half, which blocks no
    shared-memory view) and `fence_uni` is ''. The copy's `fences` list drops the owned fences (a
    split one stays as Fence(k, {'global'})), so explain's fence classes and alt-route hints do not
    credit them. Everything else (module, func, classified, cfg, sources, sinks, notes, ...) is
    shared with fg; fg and its graph are untouched."""
    owned = set(owned)
    g = fg.g.copy()                          # new edge attribute dicts; fg.g is not modified
    by_instr = {f.instr: f for f in fg.fences}
    fences: list[Fence] = []
    for f in fg.fences:
        if f.instr not in owned:
            fences.append(f)
            continue
        rest = f.covers & GLOBAL if f.covers == UNQUALIFIED else frozenset()
        d = g.edges[n_in(f.instr), n_out(f.instr)]
        d["fence"], d["fence_uni"] = rest, ""
        if rest:
            fences.append(Fence(f.instr, rest, "", f.predicated))
    missing = owned - by_instr.keys()
    if missing:
        raise ValueError(f"not fences of {fg.func.name}: {sorted(missing)}")
    return dataclasses.replace(fg, g=g, fences=fences)


def module_cluster_access(mod) -> bool:
    """Any `mapa`, or any generic-proxy access spelled '.shared::cluster', in the module (F4's
    condition; see the module docstring)."""
    for func in mod.functions:
        for s in func.instrs():
            if s.base == "mapa":
                return True
            if s.base in GENERIC_BASES and "shared::cluster" in s.op.split("."):
                return True
    return False


# ---------------------------------------------------------------------------------- async->generic

def ordinals(instrs) -> list[int | None]:
    """Instruction index -> its ordinal among the instructions an edit cannot add or remove (None
    for a `bra` or a `fence.proxy.*`). Same rule as scripts/check_sites.py."""
    out, n = [], 0
    for s in instrs:
        if s.base == "bra" or s.op.startswith("fence.proxy"):
            out.append(None)
        else:
            out.append(n)
            n += 1
    return out


def _result_of(r):
    """An asyncgen.AsyncGenResult, or a check.Report holding one."""
    return getattr(r, "async_generic", None) if hasattr(r, "verdict") else r


def _witness(fg: FenceGraph, wait: int, write: int) -> list:
    succ = Views(fg.g).succ("H")
    a = parents(succ, [n_out(wait)])
    hubs = sorted((n for n in a if isinstance(n, tuple) and n[0] == "hub"), key=repr)
    second = path(parents(succ, hubs), n_in(write))
    return path(a, second[0]) + second[1:]


def new_async_generic(before_fg: FenceGraph, before_result, after_fg: FenceGraph,
                      after_result) -> list:
    """The async -> generic warnings of `after` that `before` does not have (D4.6, D7.5): a list of
    asyncgen.AsyncGenFinding in after's instruction numbering, each holding only its new writes
    (and their may_alias subset; the witness leads to the first new write). [] when after ⊆
    before. Results are asyncgen.AsyncGenResult (or check.Report with async_generic set)."""
    before_result, after_result = _result_of(before_result), _result_of(after_result)
    ob = ordinals(before_fg.classified.instrs)
    oa = ordinals(after_fg.classified.instrs)
    old = {(ob[f.op], ob[f.wait], ob[w]) for f in before_result.findings for w in f.writes}
    out = []
    for f in after_result.findings:
        new = [w for w in f.writes if (oa[f.op], oa[f.wait], oa[w]) not in old]
        if not new:
            continue
        witness = f.witness if f.writes and new[0] == f.writes[0] else _witness(after_fg, f.wait, new[0])
        out.append(dataclasses.replace(f, writes=new, may_alias=[w for w in f.may_alias if w in new],
                                       witness=witness))
    return out
