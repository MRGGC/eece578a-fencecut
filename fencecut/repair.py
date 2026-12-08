"""At-use repair of tier-1 findings (P3 step 8, `personal/p3-plan.md`).

For each target of a CTA-scope Relaxed finding (a sink that an unfenced conflicting source reaches),
put `fence.proxy.async.shared::cta` on the cuttable program-order edges nearest to the sink: walk
backwards from in(sink) in H through program-order edges that cannot take a fence (an mma group,
a spin loop, a non-critical CFG edge into a join), and stop at the first cuttable edge on every
route. The walk is availability-filtered: it follows only nodes that a source of one of the target's
findings reaches in H, so no fence goes on a route that carries nothing to fence. Since P4 (D5) the
availability is computed once per conflict class (`classes`, `walk`, `at_use_cut`), with the same
sites and unrepaired targets as the per-target walk (`at_use_sites`, kept as the reference; the
regression test in tests/test_repair.py compares them on the corpus).

The at-use fence runs in the issuing thread after everything that reaches the sink, so it is
M★-correct (H§4.4). It is the baseline the min cut (P4) is measured against, and it never deletes
or moves an existing fence (F9: `repair`). A wgmma sink gets its fence before the group's
`wgmma.fence` (the walk passes over the mma-group edges), never inside the group. A predicated sink
in a guarded run gets a predicated fence (the arm edge's guard).

A target is `unrepaired` when some route reaches in(sink) without a cuttable edge on the walk: it
meets a synchronization edge (the sink sits right after an acquire with no site between), a source
whose own edge to the sink cannot take a fence, or the entry. The fences found for the other
routes are still placed. Usually those pairs are in the residue of sites.residue(fg), but not
always: a walk stopped at a synchronization edge inside a forbidden region can leave a pair that
an accessor-side fence would close (advisor review 2026-12-04; needs a bar.sync between two MMAs
of one marked group). The min-cut modes close such pairs; at-use is a baseline.

Cluster-scope findings are out of model and are not repaired (they are reported as skipped).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .check import Finding, Report, check
from .edit import Editor
from .graph import FenceGraph
from .reach import Views, reach
from .sites import Site, place, site_of

PO_KINDS = frozenset({"gap", "arm", "cfg", "instr", "skip"})


@dataclass
class Repair:
    """The at-use repair of one .entry."""
    entry: str
    sites: list[Site] = field(default_factory=list)          # deduplicated, in discovery order
    by_target: dict[int, list[Site]] = field(default_factory=dict)
    unrepaired: dict[int, str] = field(default_factory=dict)  # target -> why
    skipped: list[Finding] = field(default_factory=list)      # cluster scope


def tier1_targets(report: Report) -> dict[int, list[Finding]]:
    """Target instruction -> the CTA-scope Relaxed findings at it."""
    out: dict[int, list[Finding]] = defaultdict(list)
    for f in report.findings:
        if f.reading == "relaxed" and f.scope == "cta":
            out[f.target].append(f)
    return dict(out)


def source_nodes(fg: FenceGraph) -> dict[int, list]:
    """Source.instr -> its graph nodes (a cp.async mbarrier source is ("ca_mbar", k))."""
    out: dict[int, list] = defaultdict(list)
    for s in fg.sources:
        out[s.instr].append(s.node)
    return out


def at_use_sites(fg: FenceGraph, views: Views, target: int, starts) -> tuple[list[Site], str | None]:
    """The fence sites nearest to in(target) on every H route from `starts` (source nodes), and
    None, or the reason some route cannot be cut on this walk."""
    succ, pred = views.succ("H"), views.pred("H")
    avail = reach(succ, starts)
    start_set = set(starts)
    sink = ("in", target)
    found: list[Site] = []
    seen, stack, why = {sink}, [sink], None
    while stack:
        n = stack.pop()
        for p, _ in pred.get(n, ()):
            if p not in avail:
                continue
            d = fg.g[p][n]
            if d["cuttable"]:
                site = site_of(fg, p, n)
                if site not in found:
                    found.append(site)
            elif d["kind"] not in PO_KINDS:
                why = why or f"a {d['kind']} edge from {p} reaches the sink with no site after it"
            elif p in start_set:
                why = why or f"source {p} reaches the sink through a {d.get('forbidden') or d['kind']} edge"
            elif p not in seen:
                seen.add(p)
                stack.append(p)
    return found, why


# ---- the fast at-use walk (P4 D5)
#
# Availability is computed once per conflict class instead of once per target: avail_W = reach in H
# from the non-cluster write sources, avail_all = from every non-cluster source. A target that writes
# shared memory conflicts with every source and walks inside avail_all; a read-only one only with
# write sources, inside avail_W. The targets are the non-cluster sinks reached in H by a conflicting
# non-cluster source: exactly the targets of the CTA-scope Relaxed findings (check.py).
#
# Same result as the per-target walk (`at_use_sites` with the target's finding sources). Every node
# the walk examines reaches the target in H (it is a predecessor of a node the walk already holds).
# If a class source reaches it, that source reaches the target, so it is one of the target's finding
# sources and the node is in the per-target availability too; the converse holds since the finding
# sources are class sources. Likewise a class source node the walk meets is a finding source's node.
# So both walks examine the same nodes in the same order, and find the same edges and reason.


@dataclass
class Classes:
    """Availability per conflict class of one entry (see above)."""
    avail_w: set                 # reach in H from the non-cluster write sources
    avail_all: set               # reach in H from every non-cluster source
    starts_w: frozenset          # their source nodes
    starts_all: frozenset
    targets: dict                # target instr -> 'w' (walks in avail_all) or 'r' (in avail_W)

    def avail(self, cls: str) -> set:
        return self.avail_all if cls == "w" else self.avail_w

    def starts(self, cls: str) -> frozenset:
        return self.starts_all if cls == "w" else self.starts_w


def classes(fg: FenceGraph, views: Views) -> Classes:
    """The availability sets and the CTA-scope Relaxed targets of one entry, without check()."""
    succ = views.succ("H")
    srcs = [s for s in fg.sources if not s.cluster]
    starts_w = frozenset(s.node for s in srcs if "w" in s.rw)
    starts_all = frozenset(s.node for s in srcs)
    avail_w = reach(succ, sorted(starts_w, key=repr))
    avail_all = reach(succ, sorted(starts_all, key=repr))
    targets = {}
    for sk in fg.sinks:
        if sk.cluster:
            continue
        cls = "w" if "w" in sk.rw else "r"
        if sk.node in (avail_all if cls == "w" else avail_w):
            targets[sk.instr] = cls
    return Classes(avail_w, avail_all, starts_w, starts_all, dict(sorted(targets.items())))


def walk(fg: FenceGraph, pred, target: int, avail, start_set,
         uncuttable=frozenset()) -> tuple[list[tuple], str | None]:
    """The at-use walk backwards from in(target) in H (`pred`), inside `avail`: the cuttable edges
    nearest to the sink on every route (in discovery order), and None or the reason some route
    cannot be cut. Edges in `uncuttable` are walked over like forbidden ones. A start reached with
    no cuttable edge after it is residue: the reason is recorded and the walk goes on past it, so
    the routes of earlier sources through it still get their fence."""
    sink = ("in", target)
    found: list[tuple] = []
    seen_edge: set = set()
    seen, stack, why = {sink}, [sink], None
    while stack:
        n = stack.pop()
        for p, _ in pred.get(n, ()):
            if p not in avail:
                continue
            d = fg.g[p][n]
            if d["cuttable"] and (p, n) not in uncuttable:
                if (p, n) not in seen_edge:
                    seen_edge.add((p, n))
                    found.append((p, n))
            elif d["kind"] not in PO_KINDS:
                why = why or f"a {d['kind']} edge from {p} reaches the sink with no site after it"
            elif p in start_set:
                reason = d.get("forbidden") or ("uncuttable" if d["cuttable"] else d["kind"])
                why = why or f"source {p} reaches the sink through a {reason} edge"
                if p not in seen:              # residue; earlier sources' routes through p still
                    seen.add(p)                # need their fence (P4 test 'residue', 2026-12-04)
                    stack.append(p)
            elif p not in seen:
                seen.add(p)
                stack.append(p)
    return found, why


def at_use_targets(fg: FenceGraph, views: Views | None = None, *, uncuttable=frozenset(),
                   cl: Classes | None = None) -> dict[int, tuple[list[tuple], str | None]]:
    """Target instr -> (its at-use edges, None or the reason it is not fully repaired), for every
    CTA-scope Relaxed target, in target order. A target with no edge and no reason gets
    'no cuttable edge found'."""
    views = views or Views(fg.g)
    cl = cl or classes(fg, views)
    pred = views.pred("H")
    out = {}
    for t, cls in cl.targets.items():
        edges, why = walk(fg, pred, t, cl.avail(cls), cl.starts(cls), uncuttable)
        out[t] = (edges, why or (None if edges else "no cuttable edge found"))
    return out


def at_use_cut(fg: FenceGraph, views: Views | None = None, *,
               uncuttable=frozenset()) -> tuple[frozenset, dict[int, str]]:
    """The cuttable edges of the at-use placement for every CTA-scope Relaxed target, and target
    instr -> reason for the targets it does not fully repair. No check() run (see above)."""
    per = at_use_targets(fg, views, uncuttable=uncuttable)
    return (frozenset(e for edges, _ in per.values() for e in edges),
            {t: why for t, (_, why) in per.items() if why})


def repair_entry(fg: FenceGraph, report: Report, views: Views | None = None) -> Repair:
    """The at-use sites for every tier-1 target of one entry (see the module docstring). The
    targets and walks come from the fast path (`at_use_targets`); `report` gives the skipped
    cluster-scope findings."""
    views = views or Views(fg.g)
    rep = Repair(fg.func.name, skipped=[f for f in report.findings
                                       if f.reading == "relaxed" and f.scope != "cta"])
    for target, (edges, why) in at_use_targets(fg, views).items():
        found: list[Site] = []
        for u, v in edges:
            site = site_of(fg, u, v)
            if site not in found:
                found.append(site)
        rep.by_target[target] = found
        for site in found:
            if site not in rep.sites:
                rep.sites.append(site)
        if why:
            rep.unrepaired[target] = why
    return rep


def repair_module(mod, graphs: list[FenceGraph], address: bool = False) -> tuple[str, list[Repair]]:
    """Check every graph (Relaxed only), place the at-use fences of all entries in one edit of
    `mod`, and return the new module text and the per-entry repairs. `graphs` must be built from
    `mod` (graph.build_graph(mod, f, ...))."""
    ed = Editor(mod)
    repairs = []
    for fg in graphs:
        views = Views(fg.g)
        report = check(fg, readings=("relaxed",), address=address, explain=False)
        rep = repair_entry(fg, report, views)
        place(ed, fg, rep.sites)
        repairs.append(rep)
    return ed.text(), repairs


def strip_added(original: str, repaired: str, line: str = "fence.proxy.async.shared::cta;") -> bool:
    """True if `repaired` is `original` plus lines that only hold the fence (optionally predicated)
    and trampoline blocks added by Editor.split_edges (a fresh label, the fence, a bra)."""
    import difflib
    a, b = original.splitlines(), repaired.splitlines()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1 and all(
                _retargeted(x, y) for x, y in zip(a[i1:i2], b[j1:j2])):
            continue                     # a branch moved to a trampoline label (Split sites)
        if tag != "insert":
            return False
        for text in b[j1:j2]:
            t = text.strip()
            if t.endswith(line) or t.endswith(":") or t.startswith("bra"):
                continue
            return False
    return True


def _retargeted(old: str, new: str) -> bool:
    """`new` is the branch `old` with one label operand renamed."""
    if not any(w in old for w in ("bra", "brx")):
        return False
    x, y = old.replace(",", " ").split(), new.replace(",", " ").split()
    return len(x) == len(y) and sum(u != v for u, v in zip(x, y)) == 1
