"""Edge capacities for the placer's min cut (P4, `personal/p4-plan.md` D3).

Static cost of a fence on a cuttable edge e:

    w(e) = 10^depth(e) x warps(e)        (`unweighted`: w(e) = 1)

depth is the edge's `depth` attribute (loop nesting, cfg.py); warps is the number of warps that run
the edge, from the `threads` Guard that graph.attach_threads puts on every gap, arm and cfg edge. A
Guard with warps None ('all', or a subset of unknown size) counts ceil(ntid/32) warps, ntid being
the override, else the kernel's .reqntid/.maxntid (guards.ntid_of); with neither, 32 warps (the
1024-thread maximum, Weights.ntid is then None). This is a ranking proxy in "static units", not
cycles (H§7).

Edit kind kappa(e) of the fence's site (sites.site_of): 1 a plain Before/After, 2 a guarded
('@p fence') one, 3 FallInto, 4 Split (a trampoline block). An edge in `kept` (optimize: the gap
right next to an owned fence that stays) gets 0, so re-choosing it reads as "kept", not as
"removed + added".

Lexicographic capacity, exact in integers:

    cap(e) = w(e)*B1*B2 + B2 + kappa(e),  B1 = 1 + #cuttable edges,  B2 = 1 + sum(kappa)

Decoding is exact. A cut C is a set of distinct cuttable edges, so n = |C| <= B1 - 1, and its kappa
sum K <= sum(kappa) = B2 - 1. Its capacity is S*B1*B2 + (n*B2 + K) with S = sum of w over C and
0 <= n*B2 + K <= (B1 - 1)*B2 + B2 - 1 = B1*B2 - 1 < B1*B2. So S = total // (B1*B2), and from the
remainder r, n = r // B2 and K = r % B2 (K < B2). The same bounds make the order lexicographic: a
cut with a smaller S has a smaller capacity whatever its n and K, then a smaller n wins, then a
smaller K. Every capacity is >= B2 >= 1, so no edge is dropped by networkx (capacity 0).

Profiled capacity (P7, `personal/p7-plan.md` decision 4). With `profile` (counter key -> P, the
union weights of profkeys.union_weights for this entry), the key is (P, static, count, kind):

    cap(e) = (P(e)*BS + w(e))*B1*B2 + B2 + kappa(e),  BS = 1 + sum(w),  P(e) = profile[key_of_edge(e)]

A cut's static sum S <= sum(w) = BS - 1, so total // (B1*B2) = P_sum*BS + S decodes as
divmod(., BS), exactly as above; decode() then returns (P, static, count, kappa), P first, so
decode(...)[0] is still "the objective". Every cap is >= B2 >= 1, so an edge with P = 0 (never run
in training) or a kept edge (kappa 0) is still a positive capacity. A cuttable edge whose key is
not in the profile is an error (the profile was taken with another map, or the map misses a
counter). Python ints: exact for any P (1e12 and beyond).
"""
from __future__ import annotations

from dataclasses import dataclass

from .graph import FenceGraph, attach_threads
from .sites import FallInto, Split, site_of

WARP = 32
FALLBACK_WARPS = 32           # 1024 threads: the CTA size when nothing says otherwise


@dataclass
class Weights:
    static: dict      # cuttable edge (u, v) -> w(e) = 10**depth(e) * warps(e)   (unweighted: 1)
    kind: dict        # edge -> kappa: 1 plain Before/After, 2 guarded (@p) site, 3 FallInto, 4 Split; 0 for `kept` edges
    cap: dict         # edge -> w*B1*B2 + B2 + kappa   (the mincut capacity; every value > 0)
    b1: int           # 1 + number of cuttable edges
    b2: int           # 1 + sum(kind.values())
    warps_all: int    # warps for a Guard with warps None ('all' or unknown subset): ceil(ntid/32), else 32
    ntid: int | None  # the CTA size used (the override, else guards.ntid_of, else None)
    profile: dict | None = None   # profiled: edge -> P(e) (profkeys.union_weights units); else None
    bs: int = 1                   # profiled: 1 + sum(static.values()); 1 (unused) otherwise

    def decode(self, total: int) -> tuple:
        """(static sum, edge count, kappa sum) of a cut whose capacity sum is `total`; profiled:
        (P sum, static sum, edge count, kappa sum)."""
        if total < 0:
            raise ValueError(f"negative cut capacity {total}")
        static, rest = divmod(total, self.b1 * self.b2)
        count, kappa = divmod(rest, self.b2)
        if self.profile is not None:
            p, static = divmod(static, self.bs)
            return p, static, count, kappa
        return static, count, kappa

    def profiled_of(self, edges) -> int:
        """Sum of P over `edges` (profiled weights only)."""
        if self.profile is None:
            raise ValueError("not profiled weights")
        return sum(self.profile[e] for e in edges)

    def static_of(self, edges) -> int:
        """Sum of w over `edges` (each must be a cuttable edge of these weights)."""
        return sum(self.static[e] for e in edges)


def cta_size(fg: FenceGraph, ntid: int | None = None) -> int | None:
    """The CTA size used for the warps of an 'all' guard: the override, else the kernel's own."""
    if ntid is not None:
        return ntid
    from .guards import ntid_of
    return ntid_of(fg.module, fg.func)


def warps_for_all(ntid: int | None) -> int:
    return -(-ntid // WARP) if ntid else FALLBACK_WARPS


def _warps(guard, warps_all: int) -> int:
    w = getattr(guard, "warps", None)
    return warps_all if w is None else w


def edit_kind(site) -> int:
    """kappa of a site: 4 Split, 3 FallInto, 2 guarded, 1 plain."""
    if isinstance(site, Split):
        return 4
    if isinstance(site, FallInto):
        return 3
    return 2 if site.guard is not None else 1


def cuttable(fg: FenceGraph, *, no_predicated: bool = False,
             uncuttable=frozenset()) -> list[tuple]:
    """The cuttable edges of the placer: `cuttable` in the graph, not in `uncuttable`, and (with
    no_predicated) not an edge whose site is a guarded '@p fence'."""
    out = []
    for u, v, d in fg.g.edges(data=True):
        if not d["cuttable"] or (u, v) in uncuttable:
            continue
        if no_predicated and site_of(fg, u, v).guard is not None:
            continue
        out.append((u, v))
    return out


def capacities(fg: FenceGraph, *, unweighted: bool = False, ntid: int | None = None,
               no_predicated: bool = False, kept=frozenset(),
               uncuttable=frozenset(), profile: dict | None = None) -> Weights:
    """The capacities of every cuttable edge (module docstring). Calls graph.attach_threads once
    if a cuttable edge has no `threads` yet (and the weights are not unweighted). `profile`
    (counter key -> P, profkeys.union_weights) makes them profiled: (P, static, count, kind)."""
    edges = cuttable(fg, no_predicated=no_predicated, uncuttable=uncuttable)
    n = cta_size(fg, ntid)
    warps_all = warps_for_all(n)
    g = fg.g
    if not unweighted and any("threads" not in g[u][v] for u, v in edges):
        attach_threads(fg)
    static, kind = {}, {}
    for u, v in edges:
        d = g[u][v]
        static[u, v] = 1 if unweighted else 10 ** d["depth"] * _warps(d.get("threads"), warps_all)
        kind[u, v] = 0 if (u, v) in kept else edit_kind(site_of(fg, u, v))
    b1 = 1 + len(edges)
    b2 = 1 + sum(kind.values())
    if profile is None:
        cap = {e: static[e] * b1 * b2 + b2 + kind[e] for e in edges}
        return Weights(static, kind, cap, b1, b2, warps_all, n)
    from .profkeys import key_of_edge
    prof = {}
    for u, v in edges:
        key = key_of_edge(fg, u, v)
        if key not in profile:
            raise KeyError(f"{fg.func.name}: no profile count for counter key {key} (edge {u} -> {v})")
        p = profile[key]
        if not isinstance(p, int) or isinstance(p, bool) or p < 0:
            raise ValueError(f"{fg.func.name}: profile count of {key} must be an int >= 0, got {p!r}")
        prof[u, v] = p
    bs = 1 + sum(static.values())
    cap = {e: (prof[e] * bs + static[e]) * b1 * b2 + b2 + kind[e] for e in edges}
    return Weights(static, kind, cap, b1, b2, warps_all, n, prof, bs)


def instr_profiled(fg: FenceGraph, k: int, profile: dict) -> int:
    """P of instruction k itself (an existing fence, profiled): its counter key's weight
    (profkeys.key_of_instr: its guarded run, else its block)."""
    from .profkeys import key_of_instr
    key = key_of_instr(fg, k)
    if key not in profile:
        raise KeyError(f"{fg.func.name}: no profile count for counter key {key} (fence instr {k})")
    return profile[key]


def instr_static(fg: FenceGraph, k: int, *, ntid: int | None = None,
                 unweighted: bool = False) -> int:
    """w of instruction k itself (the cost of an existing fence): 10**(its block's depth) x the
    warps of its guard (its block's guard and its own predicate), read off the gap or arm edge
    into in(k), which attach_threads gives exactly that guard."""
    if unweighted:
        return 1
    depth = fg.cfg.blocks[fg.cfg.block_of[k]].depth
    warps_all = warps_for_all(cta_size(fg, ntid))
    node = ("in", k)
    edges = [d for _, _, d in fg.g.in_edges(node, data=True) if d["kind"] in ("gap", "arm")]
    if not edges:
        raise ValueError(f"instruction {k} is not an event of the graph (no edge into in({k}))")
    if "threads" not in edges[0]:
        attach_threads(fg)
    return 10 ** depth * _warps(edges[0].get("threads"), warps_all)
