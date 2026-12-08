"""Counter keys and profiles for P7 (profiled weights; `personal/p7-plan.md`). Interface frozen
2026-12-05 (wave 0): the instrumenter (profile.py), the placer (weights.py, place.py), the scorer
(dyncost.py) and the harnesses read only what is documented here.

Why keys. A profiling build has one counter per *key*, not per cuttable edge. Every fence site of a
kernel runs exactly as often (in warp-executions) as one key:

    ("block", b)        an unguarded site inside block b (a gap edge, or the last arm edge of a run
                        whose last event rewrites the predicate: its site is an unguarded After)
    ("run", b, k1)      a guarded ('@p fence') site of the guarded run of block b whose first event is
                        instruction k1 (index into cfg.instrs); the run's predicate does not change
                        inside the run, and neither does the active mask (one block)
    ("edge", b, i)      a Split or FallInto site: the i-th outgoing CFG edge of block b (critical).
                        Several succ entries of one brx with the same label share one site; they map
                        to the lowest such i

Use key_of_edge for a cuttable edge of the fence graph, key_of_site for a sites.Site, key_of_instr for
an existing fence instruction (the counter of the point right before it). All three agree:
key_of_site(fg, site_of(fg, u, v)) == key_of_edge(fg, u, v) for every cuttable edge.

Count unit. A counter counts warp-executions: each time a group of lanes of one warp reaches it, the
lowest active lane adds 1 (a guarded counter: the lowest active lane whose guard holds, if any). That
is how many times a fence there would be issued (MEMBAR + FENCE.VIEW per warp-execution).

MAP.json (written by `fencecut instrument`, profile.py):
    {"version": 1, "file": <corpus-relative ptx path>, "sha256": <input ptx sha256>,
     "symbol": "__fencecut_prof", "declared": "added" | "reused", "capacity": <slots>,
     "counters": [{"i": 0, "entry": <function name>, "key": ["block", 3] | ["run", 3, 41] |
                   ["edge", 3, 1], "stmt": <stmt index the counter sits before/after>,
                   "line": <1-based PTX line of that stmt>, "static_w": <10**depth x warps>}, ...],
     "entries": {<function name>: {"fingerprint": <graph.fingerprint>, "counters": <n>}}}

Profile JSON (written by a harness, one per instrumented file x shape x GPU):
    {"version": 1, "map_sha256": <sha256 of the MAP.json bytes>, "file": <as in MAP>,
     "arch": "sm_90a", "gpu": <name>, "gpu_uuid": <uuid>, "shape": {"name": "2048x2048x2048",
     "args": {...}}, "tiles": <output tiles of one launch>, "launches": <launches read>,
     "counts": [<slot 0>, <slot 1>, ...],     # the first launch (zeroed before, read after)
     "varying": [<slot>, ...],                # slots that differed between launches (listed, not failed)
     "check": {"ok": true, ...}}              # the kernel's own output check for those launches
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .graph import FenceGraph

SYMBOL = "__fencecut_prof"
KINDS = ("block", "run", "edge")


# ---------------------------------------------------------------- keys

def _cache(fg: FenceGraph) -> dict:
    c = getattr(fg, "_profkeys", None)
    if c is None:
        c = {}
        fg._profkeys = c
    return c


def runs_of(fg: FenceGraph) -> dict[int, tuple[int, int]]:
    """Event instruction k inside a guarded run -> (block, k1), from the graph's skip edges
    rin(k1) -> rout(kn)."""
    c = _cache(fg)
    if "runs" not in c:
        out = {}
        for u, v, d in fg.g.edges(data=True):
            if d["kind"] != "skip":
                continue
            k1, kn = u[1], v[1]
            b = fg.cfg.block_of[k1]
            for k in range(k1, kn + 1):
                out[k] = (b, k1)
        c["runs"] = out
    return c["runs"]


def _canonical_edge(fg: FenceGraph, b: int, i: int) -> tuple:
    """("edge", b, j) with j the lowest succ index of block b with the same (branch, label, via)."""
    succ = fg.cfg.blocks[b].succ
    s = succ[i]
    for j, t in enumerate(succ):
        if (t.branch, t.label, t.via) == (s.branch, s.label, s.via):
            return ("edge", b, j)
    return ("edge", b, i)


def key_of_edge(fg: FenceGraph, u, v) -> tuple:
    """The counter key of the cuttable edge u -> v."""
    d = fg.g[u][v]
    kind = d["kind"]
    if kind == "gap":
        return ("block", d["block"])
    if kind == "arm":
        if d.get("guard") is None:
            return ("block", d["block"])
        k = u[1] if u[0] in ("rin", "out") else v[1]
        b, k1 = runs_of(fg)[k]
        return ("run", b, k1)
    if kind == "cfg" and u[0] == "edge":
        return _canonical_edge(fg, u[1], u[2])
    raise ValueError(f"no counter key for {kind} edge {u} -> {v}")


def _instr_of_stmt(fg: FenceGraph, stmt: int) -> int:
    c = _cache(fg)
    if "stmt2instr" not in c:
        c["stmt2instr"] = {s.idx: k for k, s in enumerate(fg.cfg.instrs)}
    return c["stmt2instr"][stmt]


def key_of_site(fg: FenceGraph, site) -> tuple:
    """The counter key of a sites.Site of this graph."""
    from .sites import After, Before, FallInto, Split
    if isinstance(site, (Before, After)):
        k = _instr_of_stmt(fg, site.stmt)
        b = fg.cfg.block_of[k]
        if site.guard is None:
            return ("block", b)
        rb, k1 = runs_of(fg)[k]
        return ("run", rb, k1)
    if isinstance(site, Split):
        k = _instr_of_stmt(fg, site.branch)
        b = fg.cfg.block_of[k]
        for i, s in enumerate(fg.cfg.blocks[b].succ):
            if s.branch == k and s.label == site.label and s.via in ("bra", "brx"):
                return _canonical_edge(fg, b, i)
        raise ValueError(f"no CFG edge for {site}")
    if isinstance(site, FallInto):
        k = _instr_of_stmt(fg, site.branch)
        b = fg.cfg.block_of[k]
        for i, s in enumerate(fg.cfg.blocks[b].succ):
            if s.via == "fall":
                return ("edge", b, i)
        raise ValueError(f"no fallthrough edge for {site}")
    raise TypeError(f"not a site: {site!r}")


def key_of_instr(fg: FenceGraph, k: int) -> tuple:
    """The counter key of the point right before instruction k (an existing fence): its guarded
    run if it is a predicated event inside one, else its block."""
    if k in runs_of(fg):
        b, k1 = runs_of(fg)[k]
        return ("run", b, k1)
    return ("block", fg.cfg.block_of[k])


def key_json(key: tuple) -> list:
    return list(key)


def key_from_json(x) -> tuple:
    key = tuple(x)
    if not key or key[0] not in KINDS:
        raise ValueError(f"bad counter key {x!r}")
    return key


# ---------------------------------------------------------------- maps and profiles

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class CounterMap:
    """A loaded MAP.json."""
    raw: dict
    sha256: str
    by_entry: dict = field(default_factory=dict)      # entry -> {key: slot}

    @classmethod
    def load(cls, path) -> "CounterMap":
        data = Path(path).read_bytes()
        raw = json.loads(data)
        m = cls(raw, sha256_bytes(data))
        for c in raw["counters"]:
            m.by_entry.setdefault(c["entry"], {})[key_from_json(c["key"])] = c["i"]
        return m


@dataclass
class Profile:
    """One profile JSON (one instrumented file, one shape, one GPU), with its map."""
    raw: dict
    cmap: CounterMap

    @classmethod
    def load(cls, path, cmap: CounterMap | None = None, map_path=None) -> "Profile":
        raw = json.loads(Path(path).read_text())
        if cmap is None:
            cmap = CounterMap.load(map_path)
        if raw["map_sha256"] != cmap.sha256:
            raise ValueError(f"{path}: profile was taken with another MAP.json "
                             f"({raw['map_sha256'][:12]} != {cmap.sha256[:12]})")
        return cls(raw, cmap)

    @property
    def shape(self) -> str:
        return self.raw["shape"]["name"]

    @property
    def tiles(self) -> int:
        return int(self.raw["tiles"])

    def entry_counts(self, entry: str) -> dict[tuple, int]:
        """key -> count (warp-executions in one launch) for one kernel entry."""
        counts = self.raw["counts"]
        return {key: int(counts[i]) for key, i in self.cmap.by_entry.get(entry, {}).items()}


def union_weights(profiles: list[Profile], entry: str) -> dict[tuple, int]:
    """P(key) = sum over the profiles of count x (L / tiles), with L the lcm of their tile counts:
    every shape weighted per output tile, exact in integers (decision 6: train on the union)."""
    if not profiles:
        return {}
    lcm = 1
    for p in profiles:
        lcm = lcm * p.tiles // math.gcd(lcm, p.tiles)
    out: dict[tuple, int] = {}
    for p in profiles:
        scale = lcm // p.tiles
        for key, n in p.entry_counts(entry).items():
            out[key] = out.get(key, 0) + n * scale
    return out


def per_tile(profile: Profile, entry: str) -> dict[tuple, float]:
    """key -> warp-executions per output tile (reporting only, never a weight)."""
    t = profile.tiles
    return {k: n / t for k, n in profile.entry_counts(entry).items()}
