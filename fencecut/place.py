"""The placer (P4, `personal/p4-plan.md`): fences on a minimum-cost cut of the fence graph.

Interface frozen 2026-12-04 (P4 step 0). Change a name or field here only through the plan.

Operations (main plan §B2, F9)
    repair     keep every existing fence; add the cheapest fences that close the routes still
               open. An entry already clean in the mode's reading is left byte-identical.
    optimize   delete the fences fencecut owns (ownership.py, plan D4), then re-place them all.
               `optimize --mode relaxed` is "what M★ is worth", never a fix.

Modes (plan D1). W = write sources, R = read-only sources, T_all = every sink, T_w = sinks that
write shared memory; CTA-scope sources and sinks only (cluster scope is out of model, F8).
    relaxed       view H: A = W -> T_all; B = W ∪ R -> T_w
    strict        view P: A = ordinary W -> in(Q_w) ∪ T_all; B = ordinary W ∪ R -> in(Q_r) ∪ T_w;
                  then, with those fences fixed, view H: cpasync_mbar and self-release sources as
                  in relaxed (so the output stays M★-clean). Q = readings.qualifying_releases.
    defensive     view P: strict's A, B and issuer's A = out(A_w) ∪ ordinary W -> T_all,
                  B = out(A_r) ∪ ordinary W ∪ R -> T_w, solved together (never merged across
                  readings). A = readings.qualifying_acquires.
    unweighted    relaxed with every static cost 1
    strict-unweighted  strict with every static cost 1 (the proposal's 75 % goal: an unweighted
                  Strict-mode minimum cut; P6, personal/p6-plan.md)
    at-use        the at-use placement (repair.py), not a cut problem
    at-use+hoist  at-use, hoisted out of source-free loops (hoist.py)
Capacities: weights.py (plan D3). Solver: mincut.solve (plan D2). Sites and edits: sites.py,
edit.Editor (plan D6).

Profiled placement (P7, `personal/p7-plan.md` Part 2, decisions 4, 5, 7). `profile` (counter key ->
P, profkeys.union_weights of the training shapes, for this entry) makes the objective the
lexicographic (P, static, fence count, edit kind) of weights.capacities; only modes relaxed and
strict take one (PlaceError otherwise), and the MILP never runs (decision 5). A profiled row keeps
`cost`, `shipped` and `by_role` in static units; `lower_bound` and `exact` are None (they are in
static units in every other row); its objective is in the new fields:
    profiled_cost    sum of P over the cut edges, plus P of the safety-kept fences (P units)
    profiled_lb      the flow lower bound, decoded to P units (weights.decode(...)[0])
    profiled_exact   the same definition as `exact` of a static row without the MILP: per stage,
                     cost == bound in the full lexicographic capacity (mincut.Cut.exact). For strict,
                     whose cut has two stages (strict legs on P, then the M* stage-2 legs on H with
                     stage 1 fixed): exact iff stage 1 is exact AND stage 2 is exact and adds no edge;
                     then the placement's key equals stage 1's lower bound, which is also a lower
                     bound of the joint (stage 1 + stage 2) problem, so the placement is optimal for
                     the whole Strict problem. False means "not proven" (the gap is profiled_cost -
                     profiled_lb), never "suboptimal". After safety-loop pins, as for static rows:
                     profiled_cost == the round-0 profiled_lb (+ fixed pins).
    profiled_shipped P of the owned fences of the input (optimize)
    cold_fences      the output's placer-owned fences (added sites, kept fences) whose P is 0: they
                     never ran in training
    profile_id       profile_hash(profile) (the training weights); train_shapes their shape names
dyn_cost ({shape: ...}, dyncost.py) is filled by the caller (dyncost.score), for any row.
"""
from __future__ import annotations

import dataclasses
import re
import time
from dataclasses import dataclass, field

from .graph import FenceGraph, n_in, n_out
from .mincut import Commodity, Cut  # noqa: F401  (re-exported: the frozen P4 types)
from .reach import Views, reach, reverse
from .sites import Before, Site, guarded, site_of

MODES = ("relaxed", "strict", "defensive", "unweighted", "at-use", "at-use+hoist",
         "strict-unweighted")
UNIT_COST = ("unweighted", "strict-unweighted")     # modes whose objective is the fence count
PROFILED_MODES = ("relaxed", "strict")              # modes that take a profile (P7 decision 7)
_BASE_MODE = {"unweighted": "relaxed", "strict-unweighted": "strict"}
OPERATIONS = ("repair", "optimize")
ROLES = ("accessor", "issuer", "same-thread", "other")


class PlaceError(Exception):
    """A module the placer refuses (PTX ISA < 8.0, a target below sm_90, an unknown mode)."""


def base_mode(mode: str) -> str:
    """The reading whose commodities a mode cuts: `unweighted` -> relaxed, `strict-unweighted` ->
    strict; every other mode is its own."""
    return _BASE_MODE.get(mode, mode)


@dataclass
class EntryResult:
    """The placement of one .entry for one (operation, mode). Instruction numbers index
    fg.classified.instrs of the *input* graph; sites are fg.func.stmts positions of the input."""
    entry: str
    operation: str                                   # one of OPERATIONS
    mode: str                                        # one of MODES
    added: list[Site] = field(default_factory=list)  # new fences, deduplicated, in output order
    kept: list[int] = field(default_factory=list)    # optimize: owned fences left where they are
    removed: list[int] = field(default_factory=list)  # optimize: owned fences commented out
    pinned: dict[int, str] = field(default_factory=dict)  # optimize: fence instr -> pin reason
    split: list[int] = field(default_factory=list)   # optimize: unqualified fences split (F4)
    cost: int = 0                   # static units (10^depth x warps) of the added + kept fences
    shipped: int = 0                # optimize: static units of the owned fences of the input
    fences: int = 0                 # added + kept (the placed fence count)
    guarded: int = 0                # how many added fences are '@p fence'
    lower_bound: int | None = None  # in the objective's units: static, fence count for UNIT_COST modes; None for at-use modes
    exact: bool | None = None       # None for at-use modes
    candidate: str = ""             # mincut.Cut.candidate, or 'at-use' / 'at-use+hoist'
    residue: list[tuple[int, int]] = field(default_factory=list)   # pairs no fence site separates: (source, sink); strict also (source, release); issuer (acquire, sink)
    unfixable: list[int] = field(default_factory=list)  # strict/defensive: cpasync_mbar and
                                                        # self-release source instrs (Strict reading)
    cluster_skipped: int = 0        # cluster-scope sources + sinks left out (F8)
    by_role: dict[str, int] = field(default_factory=dict)  # static units per ROLES entry (plan D8)
    ntid: int | None = None         # the CTA size used for warps('all'); None: the 32-warp fallback
    fingerprint: str = ""           # graph.fingerprint of the input entry
    time_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)       # verify.py: 'ptxas', 'diff', 'rerun', 'sass',
                                                     # 'asyncgen' -> result dicts
    # P7 (module docstring); None in a row without a profile, and then left out of row()
    profile_id: str | None = None   # profile_hash of the training weights
    train_shapes: list | None = None  # shape names of the training profiles
    profiled_cost: int | None = None  # P units: cut edges + safety-kept fences
    profiled_lb: int | None = None
    profiled_exact: bool | None = None
    profiled_shipped: int | None = None  # optimize: P of the input's owned fences
    cold_fences: list | None = None   # output fences (placer-owned) with P = 0
    dyn_cost: dict | None = None      # dyncost.score: {shape: breakdown}; any row

    def row(self) -> dict:
        """One JSON-ready row for results/place.jsonl (sites as their repr text). The P7 fields
        are left out while None, so a row without a profile is unchanged."""
        out = {}
        for k, v in self.__dict__.items():
            if k in P7_FIELDS and v is None:
                continue
            if k == "added":
                out[k] = [repr(x) for x in v]
            elif k == "pinned":
                out[k] = {str(i): r for i, r in v.items()}
            elif k == "residue":
                out[k] = [list(x) for x in v]
            else:
                out[k] = v
        return out


P7_FIELDS = ("profile_id", "train_shapes", "profiled_cost", "profiled_lb", "profiled_exact",
             "profiled_shipped", "cold_fences", "dyn_cost")


def profile_hash(profile: dict) -> str:
    """A short stable id of training weights (counter key -> P)."""
    import hashlib
    import json
    items = sorted([list(k), int(v)] for k, v in profile.items())
    return hashlib.sha1(json.dumps(items, separators=(",", ":")).encode()).hexdigest()[:16]


def _profiled(res) -> bool:
    return res.profile_id is not None


def _objective(res, mode: str) -> int:
    """The objective of a result: P units (profiled), the fence count (UNIT_COST), else static."""
    if _profiled(res):
        return res.profiled_cost
    return res.fences if mode in UNIT_COST else res.cost


def _bound(res):
    return res.profiled_lb if _profiled(res) else res.lower_bound


def _set_bound(res, lb, exact) -> None:
    if _profiled(res):
        res.profiled_lb, res.profiled_exact = lb, exact
    else:
        res.lower_bound, res.exact = lb, exact


# ---------------------------------------------------------------------------------- legality

def check_legal(mod) -> None:
    """PlaceError unless the module may hold fence.proxy.async.shared::cta: PTX ISA 8.0 or later
    and a target of sm_90 or later (main plan §B6)."""
    version = (mod.version or "").strip()
    try:
        major, minor = (int(x) for x in version.split(".")[:2])
    except ValueError:
        raise PlaceError(f"unreadable .version {mod.version!r}") from None
    if (major, minor) < (8, 0):
        raise PlaceError(f".version {version} is below 8.0: fence.proxy.async needs PTX ISA 8.0")
    m = re.match(r"\s*sm_(\d+)", mod.target or "")
    if not m or int(m.group(1)) < 90:
        raise PlaceError(f".target {mod.target!r} is below sm_90")


# ---------------------------------------------------------------------------------- commodities

ORDINARY = ("plain", "tmem_alloc", "cpasync_wait")


def _nodes(items) -> frozenset:
    return frozenset(x.node for x in items)


def _is_w(x) -> bool:
    return "w" in x.rw


def commodities(fg: FenceGraph, views: Views, mode: str,
                marker_ends: dict | None = None) -> tuple[list, list, list, dict]:
    """The cut problem of one mode (plan D1), CTA scope only: (stage-1 commodities, merge groups,
    stage-2 commodities solved with stage 1's cut fixed, info). info: 'unfixable' (Strict reading:
    cpasync_mbar and self-release source instrs), 'starts'/'ends' (node -> instrs it stands for).
    `marker_ends` ({in(wgmma.fence): MMA instrs}, from unmarked_mma_spans) are extra sink nodes
    standing for their MMAs, in the MMA's conflict class."""
    mode = base_mode(mode)
    srcs = [s for s in fg.sources if not s.cluster]
    sinks = [t for t in fg.sinks if not t.cluster]
    t_all, t_w = _nodes(sinks), _nodes(t for t in sinks if _is_w(t))
    w_src = [s for s in srcs if _is_w(s)]
    info = {"unfixable": [], "starts": {}, "ends": {}}
    for s in srcs:
        info["starts"].setdefault(s.node, set()).add(s.instr)
    for t in sinks:
        info["ends"].setdefault(t.node, set()).add(t.instr)
    if marker_ends:
        writes = {t.instr for t in sinks if _is_w(t)}
        t_all = t_all | frozenset(marker_ends)
        t_w = t_w | frozenset(n for n, ks in marker_ends.items() if ks & writes)
        for n, ks in marker_ends.items():
            info["ends"].setdefault(n, set()).update(ks)

    def pair(prefix, view, starts_w, starts_all, ends_w_extra=frozenset(), ends_r_extra=frozenset()):
        out = []
        if starts_w and (t_all or ends_w_extra):
            out.append(Commodity(f"{prefix}.A", view, frozenset(starts_w), t_all | ends_w_extra))
        if len(starts_all) > len(starts_w) and (t_w or ends_r_extra):
            # B adds something only when some start is a read-only one (A covers W -> T_w)
            out.append(Commodity(f"{prefix}.B", view, frozenset(starts_all), t_w | ends_r_extra))
        return out

    if mode == "relaxed":
        stage1 = pair("relaxed", "H", _nodes(w_src), _nodes(srcs))
        return stage1, [tuple(c.name for c in stage1)] if len(stage1) > 1 else [], [], info

    from . import readings
    ordinary = [s for s in srcs if s.kind in ORDINARY]
    ord_w = [s for s in ordinary if _is_w(s)]
    q = readings.qualifying_releases(fg, views=views, cta_only=True)
    q_w, q_r = frozenset(n_in(r) for r in q["w"]), frozenset(n_in(r) for r in q["r"])
    for kind, rs in q.items():
        for r in rs:
            info["ends"].setdefault(n_in(r), set()).add(r)
    stage1 = pair("strict", "P", _nodes(ord_w), _nodes(ordinary), q_w, q_r)
    merge = [tuple(c.name for c in stage1)] if len(stage1) > 1 else []
    self_rel = [s for s in ordinary if s.instr in (q["w"] if _is_w(s) else q["r"])]
    mbar = [s for s in srcs if s.kind == "cpasync_mbar"]
    info["unfixable"] = sorted({s.instr for s in self_rel + mbar})
    # stage 2: the full M* pair over every CTA source on H, with stage 1's fences fixed. It costs
    # nothing when the strict => M* argument holds, and covers what it does not: cpasync_mbar and
    # self-release sources, and an ordinary source whose strict hand-off is residue (advisor
    # review 2026-12-04, finding 2). So every cut mode is M*-correct by construction.
    stage2 = [Commodity(c.name.replace("relaxed", "mstar"), "H", c.starts, c.ends)
              for c in pair("relaxed", "H", _nodes(w_src), _nodes(srcs))]
    if mode == "strict":
        return stage1, merge, stage2, info
    if mode == "defensive":
        a = readings.qualifying_acquires(fg, srcs, views, cta_only=True)
        a_w = frozenset(n_out(x) for x in a["w"])
        a_all = a_w | frozenset(n_out(x) for x in a["r"])
        for x in a["w"] | a["r"]:
            info["starts"].setdefault(n_out(x), set()).add(x)
        issuer = pair("issuer", "P", a_w | _nodes(ord_w), a_all | _nodes(ordinary))
        if issuer and len(issuer) > 1:
            merge = merge + [tuple(c.name for c in issuer)]
        return stage1 + issuer, merge, stage2, info
    raise PlaceError(f"no commodities for mode {mode!r}")


def unmarked_mma_spans(fg: FenceGraph) -> tuple[frozenset, int, dict]:
    """Plan D6 for *W1-unmarked* MMA sinks (sync.mma_markers marks every MMA with a marker earlier
    in its own block, so an unmarked one has a wgmma.fence on some paths only; P2 forbids the group
    span only for marked sinks). Under W1 the issue point on a path through a marker is the marker,
    so a fence between it and the MMA does not order what came before the marker. Returns:
      edges   the cuttable program-order edges of the event-free corridor out(marker) -> in(MMA)
              (no fence there; it stops at any event: the unbounded span made fixable pairs of
              sources inside it residue, advisor review 2026-12-04, finding 4);
      n       the number of such sinks a marker reaches passing no other wgmma op;
      ends    {in(marker): {MMA instrs}} for those markers: extra commodity ends, so whatever
              reaches the marker is cut before it (re-review 2026-12-04, defect A: with an event in
              the span the corridor is empty, and the cut went between the marker and the MMA).
    tcgen05 is left alone, as in P2."""
    from .repair import PO_KINDS
    targets = [t for t in fg.sinks if t.marker == "W1-unmarked"]
    instrs = fg.cfg.instrs
    markers = [k for k, x in enumerate(instrs) if x.op.startswith("wgmma.fence")]
    if not targets or not markers:
        return frozenset(), 0, {}
    events = fg.classified.events
    wg = {k for k, x in enumerate(instrs)
          if x.op.startswith(("wgmma.mma_async", "wgmma.commit_group", "wgmma.fence"))}
    stops = wg | {k for k in range(len(instrs)) if events[k].is_event}
    succ, pred = {}, {}
    for u, v, d in fg.g.edges(data=True):
        if d["kind"] in PO_KINDS:
            succ.setdefault(u, []).append(v)
            pred.setdefault(v, []).append(u)

    def spread(adj, seeds, stop_kind, stop):
        seen, stack = set(seeds), list(seeds)
        while stack:
            for m in adj.get(stack.pop(), ()):
                if m not in seen:
                    seen.add(m)
                    if not (m[0] == stop_kind and m[1] in stop):
                        stack.append(m)
        return seen

    ends: dict = {}
    hit = set()
    for m in markers:
        if n_out(m) not in fg.g or n_in(m) not in fg.g:
            continue
        span = spread(succ, [n_out(m)], "in", wg)
        for t in targets:
            if t.node in span:
                ends.setdefault(n_in(m), set()).add(t.instr)
                hit.add(t.instr)
    if not hit:
        return frozenset(), 0, {}
    fwd = spread(succ, [n_out(m) for m in markers if n_out(m) in fg.g], "in", stops)
    near = [t.node for t in targets if t.node in fwd]
    edges = frozenset()
    if near:
        bwd = spread(pred, near, "out", stops)
        edges = frozenset((u, v) for u, v, d in fg.g.edges(data=True)
                          if d["cuttable"] and d["kind"] in PO_KINDS and u in fwd and v in bwd)
    return edges, len(hit), ends


def _marker_walks(fg: FenceGraph, views: Views, marker_ends: dict, uncuttable) -> tuple[frozenset, dict]:
    """The at-use walk from in(marker) for every marker of `marker_ends` (D6, defect A): its
    edges, and MMA instr -> reason for a marker the walk cannot fully separate."""
    if not marker_ends:
        return frozenset(), {}
    from . import repair
    cl = repair.classes(fg, views)
    writes = {t.instr for t in fg.sinks if _is_w(t)}
    pred = views.pred("H")
    edges, why = set(), {}
    for node, ks in sorted(marker_ends.items(), key=repr):
        cls = "w" if ks & writes else "r"
        if node not in cl.avail(cls):
            continue
        found, reason = repair.walk(fg, pred, node[1], cl.avail(cls), cl.starts(cls), uncuttable)
        edges.update(found)
        if reason:
            why[min(ks)] = f"(before marker {node[1]}) {reason}"
    return frozenset(edges), why


# ---------------------------------------------------------------------------------- roles (D8)

def roles(fg: FenceGraph, views: Views, edges) -> dict:
    """Edge -> one of ROLES (plan D8): 'accessor' on a strict leg (an ordinary source to the first
    in(r), r in Q, in P), 'issuer' on an issuer leg (out(a), a in A, to a sink, in P),
    'same-thread' on a P route source -> sink, else 'other' (a relay)."""
    from . import readings
    succ_p, pred_p = views.succ("P"), views.pred("P")
    srcs = [s for s in fg.sources if not s.cluster and s.kind in ORDINARY]
    sinks = [t.node for t in fg.sinks if not t.cluster]
    q = readings.qualifying_releases(fg, views=views, cta_only=True)
    q_in = [n_in(r) for r in q["w"] | q["r"]]
    a = readings.qualifying_acquires(fg, [s for s in fg.sources if not s.cluster], views, cta_only=True)
    from_src = reach(succ_p, [s.node for s in srcs], stop=frozenset(q_in))
    to_q = reach(pred_p, q_in)
    from_acq = reach(succ_p, [n_out(x) for x in a["w"] | a["r"]])
    to_sink = reach(pred_p, sinks)
    from_src_all = reach(succ_p, [s.node for s in srcs])
    out = {}
    for u, v in edges:
        if u in from_src and v in to_q:
            out[(u, v)] = "accessor"
        elif u in from_acq and v in to_sink:
            out[(u, v)] = "issuer"
        elif u in from_src_all and v in to_sink:
            out[(u, v)] = "same-thread"
        else:
            out[(u, v)] = "other"
    return out


# ---------------------------------------------------------------------------------- one entry

def place_entry(fg: FenceGraph, mode: str = "relaxed", operation: str = "repair", *,
                ntid: int | None = None, no_predicated: bool = False,
                keep_unqualified: bool = True, module_cluster_access: bool | None = None,
                milp: bool = True, milp_time: float = 10.0, pins: dict | None = None,
                profile: dict | None = None, train_shapes=None,
                _round: int = 0, _lb0: int | None = None, _before=None,
                _t0: float | None = None) -> tuple[EntryResult, list]:
    """Place the fences of one entry. Returns its EntryResult and the edits for the module's
    Editor: a list of ('insert', Site) | ('comment_out', fence instr) | ('split', fence instr,
    keep_cta: bool). `pins` (fence instr -> reason) pins further fences in optimize. `profile`
    (counter key -> P; modes relaxed and strict only) makes it a profiled placement (module
    docstring; milp is then off), `train_shapes` names its shapes for the row.

    optimize safety loop (D4.4, D4.6; advisor review 2026-12-04): an owned fence whose sites the
    placer may not use is pinned first ('site not placeable'); after each cut the output graph is
    emulated (`after_graph`) and checked: a new async->generic warning, or a CTA pair of the
    mode's readings or Relaxed open there and not in the input, pins removed fences on its route
    (`_pick_pins`: one per problem, chosen on the routes still open in the emulated output) and the
    entry is placed again, until none is left. Pinned-and-kept fences count in cost, shipped and
    by_role; `lower_bound` stays the round-0 bound (valid: the final placement is feasible for
    round 0), so `exact` is cost == that bound. `time_s` covers every round."""
    from . import graph, weights
    from .mincut import solve
    if mode not in MODES:
        raise PlaceError(f"unknown mode {mode!r}; expected one of {MODES}")
    if operation not in OPERATIONS:
        raise PlaceError(f"unknown operation {operation!r}; expected one of {OPERATIONS}")
    if profile is not None:
        if mode not in PROFILED_MODES:
            raise PlaceError(f"mode {mode!r} takes no profile (profiled modes: {PROFILED_MODES})")
        milp = False                         # P7 decision 5: flow-bound certificate only
    options = dict(ntid=ntid, no_predicated=no_predicated, keep_unqualified=keep_unqualified,
                   module_cluster_access=module_cluster_access, milp=milp, milp_time=milp_time,
                   profile=profile, train_shapes=train_shapes)
    t0 = time.perf_counter() if _t0 is None else _t0
    res = EntryResult(fg.func.name, operation, mode, fingerprint=graph.fingerprint(fg))
    if profile is not None:
        res.profile_id = profile_hash(profile)
        res.train_shapes = list(train_shapes or [])
    res.cluster_skipped = sum(1 for s in fg.sources if s.cluster) + sum(1 for t in fg.sinks if t.cluster)

    own, work = None, fg
    if operation == "optimize":
        from . import ownership
        if module_cluster_access is None:
            module_cluster_access = ownership.module_cluster_access(fg.module)
        own = ownership.ownership(fg, Views(fg.g), keep_unqualified=keep_unqualified,
                                  module_cluster_access=module_cluster_access, pins=pins)
        work = ownership.passable(fg, own.owned)
        res.pinned = dict(own.pinned)
        res.split = list(own.split)
    views = Views(work.g)

    uncut, n_unmarked, marker_ends = unmarked_mma_spans(work)
    if n_unmarked:
        res.notes.append(f"{n_unmarked} unmarked MMA sink(s): fenced before their wgmma.fence, "
                         f"never between it and the MMA (D6)")
    w = weights.capacities(work, unweighted=mode in UNIT_COST, ntid=ntid,
                           no_predicated=no_predicated,
                           kept=own.kept_edges if own else frozenset(), uncuttable=uncut,
                           profile=profile)
    res.ntid = w.ntid
    # cost, shipped and by_role are always in static units; UNIT_COST only changes the objective
    # (a profiled w keeps the static units in w.static)
    ws = w if mode not in UNIT_COST else weights.capacities(
        work, unweighted=False, ntid=ntid, no_predicated=no_predicated,
        kept=own.kept_edges if own else frozenset(), uncuttable=uncut)
    if w.ntid is None:
        res.notes.append(f"ntid unknown: warps('all') = {w.warps_all}")
    walk_over = uncut | frozenset(e for e in _cuttable(work) if e not in w.cap)
    if own is not None:
        # D4.4: an owned fence none of whose own sites the placer may use (an unmarked-MMA span,
        # --no-predicated) could not be put back: its route would turn into residue. Pin it.
        placeable = {o for e, o in own.edge_owner.items() if e in w.cap}
        stuck = [k for k in own.owned if k not in placeable]
        if stuck:
            more = dict(pins or {})
            more.update({k: UNPLACEABLE_PIN for k in stuck})
            return place_entry(fg, mode, operation, **options, pins=more, _round=_round,
                               _lb0=_lb0, _before=_before, _t0=t0)

    if mode in ("at-use", "at-use+hoist"):
        from . import repair
        edges, unrepaired = repair.at_use_cut(work, views, uncuttable=walk_over)
        res.candidate = "at-use"
        if mode == "at-use+hoist":
            from .hoist import hoist_cut
            h_edges, h_unrep = hoist_cut(work, views, uncuttable=walk_over)
            if (w.static_of(h_edges), len(h_edges)) < (w.static_of(edges), len(edges)):
                edges, unrepaired, res.candidate = h_edges, h_unrep, "hoist"
        m_edges, m_unrep = _marker_walks(work, views, marker_ends, walk_over)
        edges = frozenset(edges) | m_edges
        unrepaired = {**m_unrep, **unrepaired}
        res.notes += [f"unrepaired sink {k}: {why}" for k, why in sorted(unrepaired.items())]
        from .check import residue_pairs
        res.residue = sorted(residue_pairs(work, views, [s for s in work.sources if not s.cluster],
                                           [t for t in work.sinks if not t.cluster],
                                           uncuttable=walk_over))
    else:
        stage1, merge, stage2, info = commodities(work, views, mode, marker_ends)
        res.unfixable = info["unfixable"]
        succ = {"H": views.succ("H"), "P": views.succ("P")}
        extra = {}
        if base_mode(mode) == "relaxed":
            from . import repair
            au, _ = repair.at_use_cut(work, views, uncuttable=walk_over)
            au = frozenset(au) | _marker_walks(work, views, marker_ends, walk_over)[0]
            extra["at-use"] = frozenset(e for e in au if e in w.cap)  # solve() drops it unless it
                                                                       # separates every non-residue pair
        if own is not None and own.shipped:
            extra["shipped"] = frozenset(e for e in own.shipped if e in w.cap)
        cut = solve(succ, stage1, w.cap, merge=merge, extra=extra)
        edges, lb, exact, cand = set(cut.edges), w.decode(cut.lower_bound)[0], cut.exact, cut.candidate
        if not exact and milp:
            edges, cand, exact, lb = _certify(succ, stage1, w, edges, cand, lb, milp_time, res)
        residue = dict(cut.residue)
        if stage2:
            cut2 = solve(succ, stage2, w.cap, fixed=frozenset(edges))
            edges |= cut2.edges
            lb = max(lb, w.decode(cut2.lower_bound)[0])
            exact = exact and cut2.exact and not cut2.edges
            cand += f"+{cut2.candidate}"
            residue.update(cut2.residue)
            if not exact and milp:          # the two stages jointly are the Strict problem
                edges, cand, exact, lb = _certify(succ, stage1 + stage2, w, edges, cand, lb,
                                                  milp_time, res)
        edges = frozenset(edges)
        _set_bound(res, lb, exact)
        res.candidate = cand
        pairs = set()
        for _, ps in residue.items():
            for a, b in ps:
                for i in info["starts"].get(a, ()):
                    for j in info["ends"].get(b, ()):
                        pairs.add((i, j))
        res.residue = sorted(pairs)

    # kept owned fences (optimize), new sites, removed fences
    kept = set()
    added: list[Site] = []
    for e in sorted(edges, key=repr):
        if own is not None and e in own.edge_owner:
            kept.add(own.edge_owner[e])
            continue
        site = site_of(work, *e)
        if site not in added:
            added.append(site)
    res.added = sorted(added, key=_site_key)
    res.guarded = sum(1 for x in res.added if x.guard)
    res.cost = ws.static_of(edges)
    res.fences = len(res.added) + len(kept)
    if profile is not None:
        from .profkeys import key_of_site
        res.profiled_cost = w.profiled_of(edges)
        res.cold_fences = [repr(x) for x in res.added if profile[key_of_site(fg, x)] == 0]
        res.cold_fences += [f"kept {k}" for k in sorted(kept)
                            if weights.instr_profiled(fg, k, profile) == 0]
    edits: list = [("insert", x) for x in res.added]
    if own is not None:
        res.kept = sorted(kept)
        res.removed = sorted(k for k in own.owned if k not in kept)
        res.shipped = sum(weights.instr_static(fg, k, ntid=ntid) for k in own.owned)
        if profile is not None:
            res.profiled_shipped = sum(weights.instr_profiled(fg, k, profile) for k in own.owned)
        split = set(own.split)
        edits += [("comment_out", k) for k in res.removed if k not in split]
        edits += [("split", k, k not in res.removed) for k in sorted(split)]
    role = roles(work, views, edges)
    res.by_role = {r: 0 for r in ROLES}
    for e in edges:
        res.by_role[role[e]] += ws.static[e]
    if own is not None and res.removed:
        _before = _before or before_state(fg, mode)
        problems, afg = new_problems(fg, mode, res.removed,
                                     [e for e in edges if e not in own.edge_owner], _before)
        if problems:
            picks = _pick_pins(fg, afg, res.removed, problems, ntid, profile)
            if picks:
                more = dict(pins or {})
                more.update({k: ASYNCGEN_PIN if kind == "asyncgen" else ROUTE_PIN
                             for k, kind in picks.items()})
                out = place_entry(fg, mode, operation, **options, pins=more, _round=_round + 1,
                                  _lb0=_bound(res) if _round == 0 else _lb0, _before=_before,
                                  _t0=t0)
                if _round == 0 and base_mode(mode) == "relaxed":
                    out = _strict_if_cheaper(fg, mode, operation, options, out, t0)
                return out
            res.notes.append(f"{len(problems)} new problem(s) with no removed fence on their route: "
                             f"{problems[:3]}")
    forced = sorted(k for k, why in res.pinned.items() if why in (ASYNCGEN_PIN, ROUTE_PIN))
    if forced:
        # shipped fences the safety loop had to keep: kept, in cost, shipped and by_role (the
        # role of the fence's in-edge on a graph where it passes, as for a placed fence)
        from .ownership import _cuttable_in_edges, passable
        reasons = {k: res.pinned.pop(k) for k in forced}
        res.notes.append(f"optimize safety: {_round} re-solve(s); kept {reasons}")
        pw = passable(work, forced)
        ins = {k: _cuttable_in_edges(pw, k)[:1] for k in forced}
        prole = roles(pw, Views(pw.g), [e for es in ins.values() for e in es])
        fixed = 0
        for k in forced:
            x = weights.instr_static(fg, k, ntid=ntid)
            res.cost += x
            res.shipped += x
            if profile is not None:
                xp = weights.instr_profiled(fg, k, profile)
                res.profiled_cost += xp
                res.profiled_shipped += xp
                if xp == 0:
                    res.cold_fences.append(f"kept {k}")
                fixed += xp
            else:
                fixed += 1 if mode in UNIT_COST else x
            res.by_role[prole.get(ins[k][0], "other") if ins[k] else "other"] += x
        res.kept = sorted(set(res.kept) | set(forced))
        res.fences = len(res.added) + len(res.kept)
        if not _round and _bound(res) is not None:
            # pins given from outside: a fixed cost of this problem
            _set_bound(res, _bound(res) + fixed, res.profiled_exact if profile is not None else res.exact)
    if _bound(res) is not None and (forced or _round):
        lb = _lb0 if _round else _bound(res)   # the round-0 bound; pins are a heuristic, not a bound
        _set_bound(res, lb, _objective(res, mode) == lb)
    res.time_s = round(time.perf_counter() - t0, 4)
    return res, edits


# ---------------------------------------------------------------------------------- safety loop

ASYNCGEN_PIN = "async->generic route"
ROUTE_PIN = "route opened by its removal"
UNPLACEABLE_PIN = "site not placeable"


def after_graph(fg: FenceGraph, removed, added_edges) -> FenceGraph:
    """The optimized entry as a graph: a copy of fg where the `removed` fences pass and every added
    edge carries a synthetic two-way `cta` fence (an instr edge fin -> fout, so H stops there while
    program order still passes). Instruction numbering is fg's, so findings compare directly."""
    from .ownership import passable
    out = passable(fg, removed)
    g = out.g                                          # passable's own copy
    for u, v in added_edges:
        d = dict(g.edges[u, v])
        g.remove_edge(u, v)
        a, b = ("fin", u, v), ("fout", u, v)
        g.add_edge(u, a, **d)
        g.add_edge(b, v, **d)
        g.add_edge(a, b, **{**d, "kind": "instr", "cuttable": False, "fence": frozenset({"cta"}),
                            "fence_uni": ""})
    return out


def before_state(fg: FenceGraph, mode: str):
    """The input's async->generic warnings and open CTA pairs, for new_problems."""
    from .asyncgen import async_generic
    from .check import check
    from .placecheck import READINGS_OF, open_pairs
    readings = tuple(sorted(set(READINGS_OF[mode]) | {"relaxed"}))
    ag = async_generic(fg, address=False)
    rep = check(fg, readings=readings, address=False, explain=False)
    return readings, {(f.wait, w) for f in ag.findings for w in f.writes}, open_pairs(rep, readings)


def new_problems(fg: FenceGraph, mode: str, removed, added_edges, before) -> tuple[list, FenceGraph]:
    """What the optimized entry has and the input does not (D4.4, D4.6): ('asyncgen', wait, write)
    warnings, and (reading, source, target) open CTA pairs of the mode's readings and Relaxed,
    nothing excused (a residue pair is open in the input too: a fence with no usable site is
    pinned first). Same analyses as the checker rerun (`address=False`). Also returns the
    emulated output graph."""
    from .asyncgen import async_generic
    from .check import check
    from .placecheck import open_pairs
    readings, ag0, open0 = before
    afg = after_graph(fg, removed, added_edges)
    ag = async_generic(afg, address=False)
    out = [("asyncgen", wait, w) for wait, w in sorted({(f.wait, w) for f in ag.findings
                                                        for w in f.writes} - ag0)]
    rep = check(afg, readings=readings, address=False, explain=False)
    out += sorted(open_pairs(rep, readings) - open0)
    return out, afg


def new_async_generic_routes(fg: FenceGraph, removed, added_edges) -> list[tuple[int, int, int]]:
    """(op, wait, write) async->generic warnings of the optimized entry that the input does not
    have (kept for callers and tests; new_problems is what place_entry uses)."""
    from .asyncgen import async_generic
    before = async_generic(fg, address=False)
    after = async_generic(after_graph(fg, removed, added_edges), address=False)
    old = {(f.op, f.wait, w) for f in before.findings for w in f.writes}
    return sorted({(f.op, f.wait, w) for f in after.findings for w in f.writes} - old)


def _has_problem(r) -> bool:
    return any("new problem(s)" in n for n in r.notes)


def _strict_if_cheaper(fg: FenceGraph, mode: str, operation: str, options: dict, placed, t0: float):
    """Pins are greedy, so a pinned relaxed placement can cost more than the strict one, which is
    M*-correct by construction (stage 2) and has passed its own safety loop. Take the strict
    placement when it is cheaper in the mode's objective, or when the pinned one still has a
    problem and strict has none (advisor review, finding 3). Its notes replace the relaxed run's;
    residue, unfixable and the (relaxed, round-0) lower bound stay."""
    res, edits = placed
    if (res.profiled_exact if _profiled(res) else res.exact) and not _has_problem(res):
        return placed
    alt, alt_edits = place_entry(fg, "strict", operation, **options)
    if _profiled(res):
        def key(r):
            return (r.profiled_cost, r.cost, r.fences)
    elif mode in UNIT_COST:
        def key(r):
            return (r.fences, r.cost)
    else:
        def key(r):
            return (r.cost, r.fences)
    if _has_problem(alt) or (not _has_problem(res) and key(alt) >= key(res)):
        res.time_s = round(time.perf_counter() - t0, 4)       # the strict run counts too
        return placed
    better = dataclasses.replace(
        res, added=alt.added, kept=alt.kept, removed=alt.removed, pinned=alt.pinned,
        cost=alt.cost, fences=alt.fences, guarded=alt.guarded, by_role=alt.by_role,
        profiled_cost=alt.profiled_cost, profiled_shipped=alt.profiled_shipped,
        cold_fences=alt.cold_fences,
        candidate=f"strict cut ({alt.candidate})",
        notes=[f"strict run: {n}" for n in alt.notes]
        + [f"the strict placement ({_objective(alt, mode)}) beats the pinned one "
           f"({_objective(res, mode)})"])
    if _bound(better) is not None:
        _set_bound(better, _bound(better), _objective(better, mode) == _bound(better))
    better.time_s = round(time.perf_counter() - t0, 4)
    return better, alt_edits


def _pick_pins(fg: FenceGraph, afg: FenceGraph, removed, problems, ntid,
               profile: dict | None = None) -> dict[int, str]:
    """The fences to pin this round: for each problem, the removed fences on its route, looked for
    in view H of the emulated output `afg` (where the route is open), else in its view G, else in
    view G of the input; then, for each problem no pick of this round covers yet, the fence on the
    most problems' routes, then the cheapest (profiled: lowest P, then static), then the first.
    Returns {fence: kind of the problem
    that chose it}. (Re-review 2026-12-04, defect B: view G of the input alone, one pin a round,
    pinned almost every removed fence.)"""
    from collections import Counter
    from .reach import adjacency
    from .weights import instr_profiled, instr_static
    views = [(afg.g, "H"), (afg.g, "G"), (fg.g, "G")]
    adj: list = [None] * len(views)
    nodes: dict = {}
    for s in fg.sources:
        nodes.setdefault(s.instr, set()).add(s.node)
    found = []
    for kind, a, b in problems:
        starts = [n_out(a)] if kind == "asyncgen" else sorted(nodes.get(a, {n_in(a)}), key=repr)
        for i, (g, view) in enumerate(views):
            if adj[i] is None:
                succ = adjacency(g, view)
                adj[i] = (succ, reverse(succ))
            succ, pred = adj[i]
            fwd = reach(succ, starts)
            bwd = reach(pred, [n_in(b)])
            on = [k for k in removed if n_in(k) in fwd and n_out(k) in bwd]
            if on:
                found.append((kind, on))
                break
    count = Counter(k for _, on in found for k in on)

    def cheap(k):
        p = instr_profiled(fg, k, profile) if profile is not None else 0
        return (-count[k], p, instr_static(fg, k, ntid=ntid), k)

    picks: dict[int, str] = {}
    for kind, on in found:
        if not any(k in picks for k in on):
            picks[min(on, key=cheap)] = kind
    return picks


def _certify(succ, comms, w, edges, cand, lb, milp_time, res):
    """D9: the exact MILP over `comms` with `edges` (the heuristic cut) as incumbent. Adopts the
    MILP's cut only when it is strictly better in (static, count, kind), so on a tie the sink-side
    cut stays. Returns (edges, candidate, exact, lower bound in objective units)."""
    from .milp import solve_exact
    ex = solve_exact(succ, comms, w, incumbent=frozenset(edges), time_limit=milp_time)
    mine = w.decode(sum(w.cap[e] for e in edges))
    if (ex.static, ex.count, ex.kappa) < mine:
        edges, cand = set(ex.edges), f"milp<{cand}"
    exact = False
    if ex.optimal:
        exact, lb = True, ex.static
    elif ex.lower is not None:
        lb = max(lb, ex.lower)
    res.notes.append(f"milp {ex.status}: {ex.static} vs heuristic {mine[0]} ({ex.seconds:.3f} s)")
    return set(edges), cand, exact, lb


def _cuttable(fg: FenceGraph):
    return [(u, v) for u, v, d in fg.g.edges(data=True) if d["cuttable"]]


def _site_key(site: Site) -> tuple:
    return (getattr(site, "stmt", None) or getattr(site, "branch", 0), type(site).__name__,
            repr(site))


# ---------------------------------------------------------------------------------- the module

def body_key(fg: FenceGraph, ntid: int | None = None, profile: dict | None = None) -> str:
    """Hash of the entry's text with its own name blanked (parameters are named after it), plus
    the CTA size: two entries with the same key get the same placement (plan D8 de-duplication;
    the graph fingerprint alone does not cover what attach_threads reads). With a profile, also
    its hash: the same body with other counts is another placement (P7)."""
    import hashlib
    from .weights import cta_size
    stmts = fg.func.stmts
    text = fg.module.text[stmts[0].start:stmts[-1].end] if stmts else ""
    name = re.escape(fg.func.name)               # as a whole identifier, or a parameter prefix
    text = re.sub(rf"(?<![A-Za-z0-9_$]){name}(?=_param_|[^A-Za-z0-9_$]|$)", "\0", text)
    h = hashlib.sha1(text.encode())
    h.update(repr((cta_size(fg, ntid), cta_size(fg, None))).encode())
    if profile is not None:
        h.update(f"profile:{profile_hash(profile)}".encode())
    return h.hexdigest()


SPLIT_CTA = "fence.proxy.async.shared::cta;"
SPLIT_GLOBAL = "fence.proxy.async.global;"


def place_module(mod, graphs: list[FenceGraph], mode: str = "relaxed", operation: str = "repair",
                 **options) -> tuple[str, list[EntryResult]]:
    """Place every graph's entry (graphs built from `mod` by graph.build_graph), apply all edits
    in one Editor, and return the new module text and one EntryResult per graph. `options`:
    ntid, no_predicated, keep_unqualified (see place_entry); `profile` ({entry name: {counter key:
    P}}, P7: every graph's entry must be in it) and `train_shapes`. Raises PlaceError for a module
    whose .version is below 8.0 or whose .target is below sm_90, or a profile without the entry."""
    from .edit import Editor
    from .sites import place
    check_legal(mod)
    profiles = options.pop("profile", None)
    if operation == "optimize" and "module_cluster_access" not in options:
        from .ownership import module_cluster_access
        options["module_cluster_access"] = module_cluster_access(mod)
    ed = Editor(mod)
    results = []
    seen: dict[str, tuple[EntryResult, list]] = {}
    for fg in graphs:
        prof = None
        if profiles is not None:
            if fg.func.name not in profiles:
                raise PlaceError(f"no profile for entry {fg.func.name}")
            prof = profiles[fg.func.name]
        key = body_key(fg, options.get("ntid"), prof)
        if key in seen:                       # an identical entry (ex77): same sites, same edits
            first, edits = seen[key]
            res = dataclasses.replace(first, entry=fg.func.name, checks={}, time_s=0.0,
                                      notes=first.notes + [f"same body as {first.entry}: placement reused"])
        else:
            res, edits = place_entry(fg, mode, operation, **options, profile=prof)
            seen[key] = (res, edits)
        place(ed, fg, [e[1] for e in edits if e[0] == "insert"])
        for e in edits:
            if e[0] == "comment_out":
                ed.comment_out(fg.cfg.instrs[e[1]])
            elif e[0] == "split":
                stmt = fg.cfg.instrs[e[1]]
                lines = ([SPLIT_CTA] if e[2] else []) + [SPLIT_GLOBAL]
                g = (stmt.pred, stmt.pred_neg) if stmt.pred else None
                ed.replace(stmt, [guarded(x, g) for x in lines])
        results.append(res)
    return ed.text(), results
