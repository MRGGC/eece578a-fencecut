"""The async → generic check (P3 step 9; H§4.5, P8; off by default, F2).

The other direction of the proxy rule: an async-proxy operation reads shared memory (a TMA store,
reduce or shared→shared bulk copy), its issuer observes the read side's completion with
`cp.async.bulk.wait_group[.read]`, and then **another thread**, after a synchronization, overwrites
the source with a generic write. Under M★ that write is not ordered after the async read without a
`fence.proxy.async.shared::cta` on the route (P8: CUTLASS's epilogue reuses its staging buffer this
way); it is ordered under M★⁺, and the hardware has not shown a window (H§4.5: clean,
timing-explained). So a finding here is a warning of its own class, "relies on M★⁺", and never
changes a verdict. The issuer's own reuse after its wait is ordered (P7) and is not reported.

Rule, per async op t that reads shared memory and per completion wait w on a program-order path
from t (the first wait on each path; `.sync_restrict::proxy::async` waits do not count, they order
async accesses only):
  - A = the nodes reachable from out(w) in H (two-way `.shared::cta` fences block, as in the
    Relaxed reading: a fence anywhere on the route counts);
  - B = the nodes reachable in H from the synchronization hubs in A (so every route into B crosses
    a release → hub → acquire edge: a thread other than the issuer can be there);
  - report each generic write source s (a plain store, or a cp.async that lands at its wait) whose
    in(s) is in B, with a witness out(w) ⇝ hub ⇝ in(s) and the address tag of (s, t).
An op with no completion wait on any program-order path is listed in `no_wait` (reusing its source
then is undefined behaviour, §9.7.10.28.1; the kernel's exit is not a wait).

Not covered in v1: wgmma and tcgen05.mma operand reads (their completion is wgmma.wait_group or a
tcgen05.commit mbarrier, not a bulk wait), the global destination of a TMA store read by other
threads (H§4.5's case with hardware teeth: global memory, F3), and thread-class pruning of the
routes (an issuer-only write after a barrier the issuer also joins is reported).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .graph import FenceGraph, Sink, Source
from .reach import SYNC_KINDS, Views, adjacency, parents, path, reach

READ_KINDS = frozenset({"tma_store", "tma_reduce", "bulk_s2s"})
WRITE_KINDS = frozenset({"plain", "cpasync_wait"})
TAG = "relies-on-M*+"


@dataclass
class AsyncGenFinding:
    op: int                       # the async op reading shared memory (instruction index)
    wait: int                     # its completion wait (bulk_wait)
    writes: list[int]             # generic writes reached through a synchronization, unfenced
    tags: frozenset = frozenset({TAG})
    may_alias: list[int] = field(default_factory=list)   # the writes not proven disjoint from op
    witness: list = field(default_factory=list)          # out(wait) ⇝ hub ⇝ in(first write)


@dataclass
class AsyncGenResult:
    findings: list[AsyncGenFinding] = field(default_factory=list)
    no_wait: list[int] = field(default_factory=list)


def _first_waits(fg: FenceGraph, po: dict, op: int) -> list[int]:
    """The bulk waits on program-order paths from out(op), the first on each path."""
    instrs = fg.classified.events
    waits = {n for n in po if isinstance(n, tuple) and n[0] == "in" and instrs[n[1]].bulk_wait}
    seen = reach(po, [("out", op)], stop=waits)
    return sorted(n[1] for n in seen & waits)


def async_generic(fg: FenceGraph, views: Views | None = None, address: bool = True) -> AsyncGenResult:
    """The async → generic warnings of one kernel (see the module docstring)."""
    views = views or Views(fg.g)
    succ = views.succ("H")
    po = adjacency(fg.g, "G", keep=lambda u, v, d: d["kind"] not in SYNC_KINDS)  # program order, fences pass
    ops: list[Sink] = [t for t in fg.sinks if "r" in t.rw and t.kind in READ_KINDS]
    writes: list[Source] = [s for s in fg.sources if "w" in s.rw and s.kind in WRITE_KINDS]
    precision = None
    if address and ops and writes:
        from .check import _Precision
        precision = _Precision(fg)
    result = AsyncGenResult()
    for t in ops:
        waits = _first_waits(fg, po, t.instr)
        if not waits:
            result.no_wait.append(t.instr)
            continue
        for w in waits:
            a = reach(succ, [("out", w)])
            hubs = sorted((n for n in a if isinstance(n, tuple) and n[0] == "hub"), key=repr)
            if not hubs:
                continue
            b_par = parents(succ, hubs)
            hit = sorted({s.instr for s in writes if ("in", s.instr) in b_par})
            if not hit:
                continue
            f = AsyncGenFinding(t.instr, w, hit)
            if precision is not None:
                by_instr = {s.instr: s for s in writes}
                f.may_alias = [k for k in hit if precision.tag(by_instr[k], t) == "may-alias"]
            else:
                f.may_alias = list(hit)
            second = path(b_par, ("in", hit[0]))
            first = path(parents(succ, [("out", w)]), second[0])
            f.witness = first + second[1:]
            result.findings.append(f)
    return result
