"""An exact certificate for the placer's multi-commodity cut (P4, `personal/p4-plan.md` D2 step 4
"Later: an exact MILP", D9). Agent M5, 2026-12-04.

mincut.solve is exact for one commodity; with several (relaxed A+B, strict A+B, defensive's four)
it returns its best candidate and a lower bound, and is `exact` only when they meet. solve_exact()
finds the true optimum with scipy.optimize.milp (HiGHS) for the entries where they do not.

Problem (the same as mincut.solve's, pair semantics). Remove `fixed` from every view. For every
commodity c and start s, s must not reach an end of c in c's view, except the residue pairs (s, t)
that a path of uncuttable edges joins (mincut._Prep.allowed). Cuttable = a key of weights.cap.

Grouping (exact). Uncuttable reachability does not depend on the commodity, so the demand of a
start s in view V is one set F(s) = (union of the ends of the commodities on V that have s as a
start) minus its residue ends. Starts with equal (V, F) are grouped: "no start of the group reaches
F" is the conjunction of their demands. A group has no residue by construction (every end that a
start reaches over uncuttable edges was taken out of F), so mincut's role split (S' = what the
group's starts reach over uncuttable edges, T' = what reaches F over uncuttable edges) gives
disjoint S' and T'. Each group is built with mincut's own _Prep (pruning to nodes on a start ->
end path, S', T'). One group = one "commodity" of the MILP below. (Using mincut's role-split
networks per commodity directly would not be exact with residue: that network can demand more than
the pairs need, see mincut's implementation notes.)

Formulation. One binary x_e per cuttable edge that lies on some group's network (keys of
weights.cap not in `fixed`; an edge on no network stays 0). Per group i, a continuous potential
p_i(v) in [0, 1] per interior node; p_i = 0 on S' (SOURCE) and 1 on T' (SINK) are substituted as
constants. One constraint per *graph* edge (u, v) of the pruned group network, with a = the image of
u and b = the image of v (SOURCE, SINK or the node itself):
    cuttable:    p_i(b) <= p_i(a) + x_(u,v)
    uncuttable:  p_i(b) <= p_i(a)
Edges out of SINK, into SOURCE, or with a == b are always satisfied and dropped; a cuttable
SOURCE -> SINK edge is forced (x = 1, its lower bound). mincut bundles parallel graph edges into one
network edge with the summed capacity; here every member keeps its own x, which is the same thing
(cutting the bundle = cutting every member) without needing a shared variable.

Why binary x with continuous p is exact. Fix x in {0,1}^E. If some SOURCE -> SINK path of a group
uses only edges with x = 0 (or uncuttable ones), the constraints along it give
1 = p(SINK) <= ... <= p(SOURCE) = 0: infeasible. If no such path exists, p(v) = 0 for the nodes
SOURCE reaches over x = 0 / uncuttable edges and 1 elsewhere satisfies every constraint (an edge
u -> v with x = 0 from a reached u has v reached; from an unreached u, p(u) = 1 >= p(v); an edge
with x = 1 has p(v) <= 1 <= p(u) + 1). So the x for which some p is feasible are exactly the cuts
that separate every group, i.e. every non-residue (start, end) pair, and the MILP's optimum over x
is the optimum cut. The potentials never need to be integral.

Objective: lexicographic (static, fence count, edit kind), one stage at a time, because HiGHS
works in floats and w*B1*B2 + ... (weights.py) would lose digits:
    stage 'static':  min sum static(e) x_e
    stage 'count':   add sum static x <= opt1 (+0.5, integers), min sum x_e
    stage 'kind':    add sum x <= opt2 (+0.5) too, min sum kind(e) x_e
Every reported number is recomputed in integers from the rounded x (x > 0.5), and the cut is checked
with mincut.separated (RuntimeError if it leaves a non-residue pair open). A later stage whose
rounded answer is not at least as good (lexicographically) as the earlier one is discarded.

Ties. The MILP returns *an* optimal cut. It does not reproduce mincut's sink-side (latest-position)
tie-break among cuts of equal (static, count, kind); compare costs, not edge sets.

`incumbent` (a cut from mincut). scipy's milp takes no starting solution, so the incumbent is used
as an upper bound: stage 1 gets sum static x <= static(incumbent) (valid when it separates, which
is checked), and if HiGHS stops on the time limit with nothing better the incumbent is returned.

`stages` is a non-empty prefix of STAGES. `time_limit` is the budget for all stages together (each stage gets what is left). HiGHS runs with
mip_rel_gap = 0: the costs are integers, so a stage is proven when HiGHS says optimal or when
ceil(dual bound) reaches the rounded objective.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import mincut
from .mincut import Commodity, _key, _sorted

STAGES = ("static", "count", "kind")
_STATUS = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded", 4: "other"}


@dataclass
class ExactResult:
    edges: frozenset          # the optimal cut (cuttable edges, keys of weights.cap)
    static: int               # sum of weights.static over edges (recomputed in integers)
    count: int                # len(edges)
    kappa: int                # sum of weights.kind over edges
    optimal: bool             # HiGHS proved optimality at every stage run
    status: str               # 'optimal' | 'time_limit' | 'infeasible' | ... (the last stage run)
    lower: int | None         # best proven lower bound on the static cost (stage 1), integer (ceil)
    seconds: float
    info: dict = field(default_factory=dict)   # sizes and per-stage status (diagnostics only)


# ---------------------------------------------------------------------------------- the groups

def _groups(sv: mincut._Solver, commodities: Sequence[Commodity]):
    """(groups, residue): one residue-free mincut._Prep per (view, forbidden end set), see the
    module docstring; residue = commodity name -> its residue pairs (as mincut.solve reports)."""
    forb: dict = {}
    residue = {}
    for c in commodities:
        p = sv.preps[c.name]
        if p.residue:
            residue[p.name] = p.residue
        if not p.active:
            continue
        for s in p.starts:
            f = p.ends - p.allowed.get(s, frozenset())
            if f:
                forb.setdefault((p.view, s), set()).update(f)
    by: dict = {}
    for (view, s), f in forb.items():
        by.setdefault((view, frozenset(f)), set()).add(s)
    groups = []
    for i, ((view, f), starts) in enumerate(sorted(by.items(), key=lambda kv: _key(
            (kv[0][0], _sorted(kv[0][1]), _sorted(kv[1]))))):
        q = sv.make(f"g{i}", view, frozenset(starts), f)
        assert not q.residue, "a group has residue (internal error)"
        if q.active:
            groups.append(q)
    return groups, residue


# ---------------------------------------------------------------------------------- the model

_SOURCE, _SINK = mincut._Terminal("source"), mincut._Terminal("sink")


class _Model:
    """The constraint matrix of the formulation: x variables first, then each group's potentials."""

    def __init__(self, groups, capacity: Mapping):
        from scipy.sparse import coo_matrix
        edges = set()
        for q in groups:
            edges |= q.cuttable
        self.edges = _sorted(edges)
        xi = {e: i for i, e in enumerate(self.edges)}
        n = len(self.edges)
        rows, cols, vals, ub = [], [], [], []
        forced = set()
        SRC, SNK = _SOURCE, _SINK
        r = 0
        for q in groups:
            S, T = q.S, q.T
            pi: dict = {}

            def img(v):
                if v in S:
                    return SRC
                if v in T:
                    return SNK
                if v not in pi:
                    nonlocal n
                    pi[v] = n
                    n += 1
                return v

            for u, v in q.edges:
                a, b = img(u), img(v)
                if a is SNK or b is SRC or a == b:
                    continue
                cut = (u, v) in capacity
                if a is SRC and b is SNK:
                    assert cut, "uncuttable SOURCE -> SINK edge in a residue-free group"
                    forced.add((u, v))
                    continue
                if a is SRC:
                    assert cut, "uncuttable edge out of S' that does not end in S'"
                    coef, rhs = [(pi[b], 1.0)], 0.0
                elif b is SNK:
                    assert cut, "uncuttable edge into T' that does not start in T'"
                    coef, rhs = [(pi[a], -1.0)], -1.0
                else:
                    coef, rhs = [(pi[b], 1.0), (pi[a], -1.0)], 0.0
                if cut:
                    coef.append((xi[(u, v)], -1.0))
                for j, c in coef:
                    rows.append(r)
                    cols.append(j)
                    vals.append(c)
                ub.append(rhs)
                r += 1
        self.n_x, self.n = len(self.edges), n
        self.rows = r
        self.A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
        self.ub = np.array(ub, dtype=float)
        self.forced = frozenset(forced)
        self.lb = np.zeros(n)
        for e in forced:
            self.lb[xi[e]] = 1.0
        self.integrality = np.zeros(n)
        self.integrality[:self.n_x] = 1

    def vec(self, per_edge: Mapping) -> np.ndarray:
        out = np.zeros(self.n)
        for i, e in enumerate(self.edges):
            out[i] = per_edge[e]
        return out


def _run(model: _Model, c, extra_rows, time_limit: float):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix, vstack
    A, ub = model.A, model.ub
    if extra_rows:
        A = vstack([A] + [csr_matrix(row.reshape(1, -1)) for row, _ in extra_rows]).tocsr()
        ub = np.concatenate([ub, [b for _, b in extra_rows]])
    cons = [LinearConstraint(A, -np.inf, ub)] if A.shape[0] else []
    return milp(c, integrality=model.integrality, bounds=Bounds(model.lb, np.ones(model.n)),
                constraints=cons,
                options={"time_limit": max(0.05, time_limit), "mip_rel_gap": 0.0,
                         "presolve": True, "disp": False})


def solve_exact(views: Mapping[str, Mapping], commodities: Sequence[Commodity], weights, *,
                fixed: frozenset = frozenset(), time_limit: float = 10.0,
                stages: Sequence[str] = STAGES, incumbent=None) -> ExactResult:
    """The minimum (static, count, kind) set of cuttable edges separating every commodity (module
    docstring). `views`, `commodities`, `fixed` as for mincut.solve; `weights` a weights.Weights
    (cuttable = keys of weights.cap). Raises RuntimeError if the cut found does not separate."""
    t0 = time.perf_counter()
    stages = tuple(stages)
    if not stages or stages != STAGES[:len(stages)]:
        raise ValueError(f"stages must be a non-empty prefix of {STAGES}, got {stages!r}")
    fixed = frozenset(fixed)
    cap = weights.cap
    sv = mincut._Solver(views, commodities, cap, fixed)
    groups, residue = _groups(sv, commodities)
    active = [p for p in sv.preps.values() if p.active]

    def key(edges):
        return (weights.static_of(edges), len(edges), sum(weights.kind[e] for e in edges))

    def done(edges, optimal, status, lower, info):
        edges = frozenset(edges)
        if not mincut.separated(views, commodities, edges, fixed, residue):
            raise RuntimeError("the MILP cut leaves a non-residue start -> end path open")
        st, n, k = key(edges)
        return ExactResult(edges, st, n, k, optimal, status, lower,
                           round(time.perf_counter() - t0, 4), info)

    if not groups:
        return done(frozenset(), True, "optimal", 0, {"groups": 0})

    model = _Model(groups, cap)
    info = {"groups": len(groups), "x": model.n_x, "potentials": model.n - model.n_x,
            "rows": model.rows, "forced": len(model.forced), "stages": {}}
    inc = None
    if incumbent is not None:
        inc = frozenset(e for e in incumbent if e in cap and e not in fixed)
        if not all(p.separated(inc) for p in active):
            inc = None
            info["incumbent"] = "rejected: does not separate"

    objective = {"static": model.vec(weights.static),
                 "count": model.vec({e: 1 for e in model.edges}),
                 "kind": model.vec(weights.kind)}
    rows: list = []
    if inc is not None:
        rows.append((objective["static"], weights.static_of(inc) + 0.5))
    best = None             # (key, edges)
    lower = None
    optimal = True
    status = "optimal"
    for stage in stages:
        left = time_limit - (time.perf_counter() - t0)
        if left <= 0:
            optimal, status = False, "time_limit"
            break
        res = _run(model, objective[stage], rows, left)
        status = _STATUS.get(res.status, "other")
        bound = getattr(res, "mip_dual_bound", None)
        lb = math.ceil(bound - 1e-6) if bound is not None and math.isfinite(bound) else None
        if res.x is None:
            info["stages"][stage] = {"status": status, "bound": lb}
            if status in ("infeasible", "unbounded"):
                raise RuntimeError(f"MILP stage {stage}: {status} ({res.message})")
            if stage == "static":
                lower = lb
            optimal = False
            break
        edges = frozenset(e for e, v in zip(model.edges, res.x[:model.n_x]) if v > 0.5)
        value = key(edges)[STAGES.index(stage)]
        proven = res.status == 0 or (lb is not None and lb >= value)
        info["stages"][stage] = {"status": status, "value": value, "bound": lb,
                                 "nodes": getattr(res, "mip_node_count", None)}
        if not all(p.separated(edges) for p in active):
            raise RuntimeError(f"MILP stage {stage}: the rounded cut does not separate")
        if stage == "static":
            lower = value if proven else lb
            info["static_proven"] = proven
        i = STAGES.index(stage) + 1
        if best is not None and key(edges)[:i] > best[0][:i]:
            info["stages"][stage]["discarded"] = True      # float slack made it worse: keep best
            proven = False
        else:
            best = (key(edges), edges)
        if not proven:
            optimal = False
            break
        rows.append((objective[stage], value + 0.5))
    if best is None:
        if inc is not None:
            best = (key(inc), inc)
        else:                                  # no solution in time: every network edge separates
            every = frozenset(model.edges)
            best = (None, sv.prune(active, every))
        optimal = False
    elif not optimal and inc is not None and key(inc) < best[0]:
        best = (key(inc), inc)             # stopped early: the incumbent is still the better cut
    return done(best[1], optimal, status, lower, info)


# ---------------------------------------------------------------------------------- entries

@dataclass
class Problem:
    """The cut problem place.place_entry builds for one (mode, operation) of one entry."""
    work: object                  # the FenceGraph solved on (optimize: ownership.passable)
    views: dict                   # {'H': succ, 'P': succ}
    stage1: list                  # commodities solved together
    merge: list                   # merge groups for mincut.solve
    stage2: list                  # strict: commodities solved with stage 1's cut fixed
    weights: object               # weights.Weights (the objective)
    extra: dict                   # extra candidates for mincut.solve
    info: dict                    # place.commodities' info


def problem_of(fg, mode: str = "relaxed", operation: str = "repair", *, ntid: int | None = None,
               no_predicated: bool = False, keep_unqualified: bool = True,
               module_cluster_access: bool | None = None) -> Problem:
    """Mirror of place.place_entry's set-up (keep in step with it): ownership for optimize,
    unmarked MMA spans, capacities, commodities, extra candidates. Cut modes only. Not mirrored:
    the optimize safety loop (its 'site not placeable' and route pins), so for optimize this is
    the round-0 problem only (used by tests/test_milp.py)."""
    from . import weights as W
    from .place import MODES, UNIT_COST, _cuttable, base_mode, commodities, unmarked_mma_spans
    from .reach import Views
    if mode not in MODES or mode in ("at-use", "at-use+hoist"):
        raise ValueError(f"{mode!r} is not a cut mode")
    own, work = None, fg
    if operation == "optimize":
        from . import ownership
        if module_cluster_access is None:
            module_cluster_access = ownership.module_cluster_access(fg.module)
        own = ownership.ownership(fg, Views(fg.g), keep_unqualified=keep_unqualified,
                                  module_cluster_access=module_cluster_access)
        work = ownership.passable(fg, own.owned)
    elif operation != "repair":
        raise ValueError(f"unknown operation {operation!r}")
    views = Views(work.g)
    uncut, _, marker_ends = unmarked_mma_spans(work)
    w = W.capacities(work, unweighted=mode in UNIT_COST, ntid=ntid,
                     no_predicated=no_predicated,
                     kept=own.kept_edges if own else frozenset(), uncuttable=uncut)
    walk_over = uncut | frozenset(e for e in _cuttable(work) if e not in w.cap)
    stage1, merge, stage2, info = commodities(work, views, mode, marker_ends)
    succ = {"H": views.succ("H"), "P": views.succ("P")}
    extra = {}
    if base_mode(mode) == "relaxed":
        from . import repair
        from .place import _marker_walks
        au, _ = repair.at_use_cut(work, views, uncuttable=walk_over)
        au = frozenset(au) | _marker_walks(work, views, marker_ends, walk_over)[0]
        extra["at-use"] = frozenset(e for e in au if e in w.cap)
    if own is not None and own.shipped:
        extra["shipped"] = frozenset(e for e in own.shipped if e in w.cap)
    return Problem(work, succ, stage1, merge, stage2, w, extra, info)


def certify(problem: Problem, *, time_limit: float = 10.0) -> dict:
    """mincut.solve (as place_entry calls it) against solve_exact on stage 1, then stage 2 (strict)
    with each method's own stage-1 cut fixed. Numbers in static units."""
    w = problem.weights
    cut = mincut.solve(problem.views, problem.stage1, w.cap, merge=problem.merge,
                       extra=problem.extra)
    ex = solve_exact(problem.views, problem.stage1, w, time_limit=time_limit,
                     incumbent=cut.edges)
    out = {"mincut": w.decode(cut.cost)[0], "lb": w.decode(cut.lower_bound)[0],
           "mincut_exact": cut.exact, "candidate": cut.candidate,
           "milp": ex.static, "milp_lower": ex.lower, "proven": ex.optimal, "status": ex.status,
           "seconds": ex.seconds, "mincut_key": w.decode(cut.cost),
           "milp_key": (ex.static, ex.count, ex.kappa), "size": ex.info}
    out["mincut_optimal"] = (ex.optimal and out["mincut"] == ex.static)
    if problem.stage2:
        c2 = mincut.solve(problem.views, problem.stage2, w.cap, fixed=frozenset(cut.edges))
        e2 = solve_exact(problem.views, problem.stage2, w, fixed=ex.edges,
                         time_limit=time_limit)
        out["stage2"] = {"mincut": w.decode(c2.cost)[0], "milp": e2.static, "proven": e2.optimal}
    return out
