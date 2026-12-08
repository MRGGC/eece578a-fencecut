"""Dynamic fence cost of a placement under a profile (P7, `personal/p7-plan.md` Part 2 and "Terms").

The dynamic cost of a placement is the sum, over EVERY proxy fence of its output, of the counter of
the fence's site (profkeys): added fences through profkeys.key_of_site, fences of the input that stay
(kept, pinned) through profkeys.key_of_instr. A counter counts warp-executions in one launch, so this
is how many times the output's proxy fences would be issued in that launch; divided by the profile's
`tiles` it is "executions per tile". No GPU run is needed to score a placement: only the profile of
the instrumented input.

Which input fences stay in the output of an EntryResult `res` of graph `fg`:
    repair     every fence of the input (fg.fences): 'kept' if fencecut would own it
               (ownership.ownership, as optimize decides), else 'pinned'
    optimize   res.kept ('kept': owned fences left in place, safety-loop pins included), every fence
               neither kept nor removed ('pinned': ownership pins), and a removed fence that was F4
               split ('pinned': its '.global' half stays). A kept split fence counts once.
    shipped    (shipped_dyn) every fence of the input, split the same way as repair.
Every proxy fence counts, whatever it covers (.shared::cta, unqualified, .global, one-way): it is
issued. The sm100 GEMMs, for example, ship no owned fence but 8 pinned ones.

Breakdown of one shape (raw ints are warp-executions in one launch):
    {"tiles": T, "raw": R, "total": R / T, "added": a, "kept": k, "pinned": p,
     "by_role": {"accessor": .., "issuer": .., "same-thread": .., "other": ..},   # raw, every fence
     "gpu": ..., "in_sample": shape in res.train_shapes (None for a row without training)}
by_role uses place.roles (plan D8): an added fence takes the role of the cuttable edges with its
site (the first of ROLES order among them), a kept or pinned fence the role of its cuttable in-edge
on a copy of the graph where it passes (as place_entry does for safety-kept fences).

    dyn_cost(fg, counts, sites=..., instrs=...) -> int
    output_fences(fg, res) -> {"added": [Site], "kept": [instr], "pinned": [instr]}
    breakdown(fg, counts, fences, roles=None) -> dict (without tiles/total)
    placement_dyn(fg, res, profiles, roles=True) -> {shape: breakdown}
    shipped_dyn(fg, profiles, roles=True) -> {shape: breakdown}
    score(graphs, results, profiles) -> None (fills res.dyn_cost)
    load_profiles(paths, map_path=None) -> [Profile]; training(profiles, entries) -> {entry: P}
"""
from __future__ import annotations

import json

from pathlib import Path

from .graph import FenceGraph, n_in
from .profkeys import CounterMap, Profile, key_of_instr, key_of_site, union_weights

ROLES = ("accessor", "issuer", "same-thread", "other")
PARTS = ("added", "kept", "pinned")


# ---------------------------------------------------------------------------------- counting

def _count(fg: FenceGraph, counts: dict, key: tuple, what) -> int:
    if key not in counts:
        raise KeyError(f"{fg.func.name}: no counter for key {key} ({what})")
    return int(counts[key])


def dyn_cost(fg: FenceGraph, counts: dict, *, sites=(), instrs=()) -> int:
    """Sum of the counts (key -> warp-executions) of the fences at `sites` (sites.Site of fg) and
    of the existing fence instructions `instrs` (indices into fg.cfg.instrs). A missing key is a
    KeyError."""
    total = 0
    for s in sites:
        total += _count(fg, counts, key_of_site(fg, s), s)
    for k in instrs:
        total += _count(fg, counts, key_of_instr(fg, k), f"fence instr {k}")
    return total


def _ownership(fg: FenceGraph):
    own = getattr(fg, "_dyncost_own", None)
    if own is None:
        from . import ownership
        from .reach import Views
        own = ownership.ownership(fg, Views(fg.g), keep_unqualified=True,
                                  module_cluster_access=ownership.module_cluster_access(fg.module))
        fg._dyncost_own = own
    return own


def output_fences(fg: FenceGraph, res=None) -> dict:
    """The proxy fences of the output of `res` (module docstring), or of the input when res is
    None (shipped)."""
    every = [f.instr for f in fg.fences]
    if res is None or res.operation == "repair":
        owned = set(_ownership(fg).owned)
        return {"added": list(res.added) if res is not None else [],
                "kept": [k for k in every if k in owned],
                "pinned": [k for k in every if k not in owned]}
    kept = set(res.kept)
    removed = set(res.removed)
    pinned = [k for k in every if (k not in kept and k not in removed)
              or (k in removed and k in set(res.split))]
    return {"added": list(res.added), "kept": [k for k in every if k in kept], "pinned": pinned}


# ---------------------------------------------------------------------------------- roles

def _role_graph(fg: FenceGraph, res):
    """The graph the placer read roles on: fg for repair, fg with the owned fences passing for
    optimize (owned = kept + removed)."""
    if res is None or res.operation == "repair":
        return fg
    from .ownership import passable
    instrs = {f.instr for f in fg.fences}
    return passable(fg, sorted((set(res.kept) | set(res.removed)) & instrs))


def fence_roles(fg: FenceGraph, res, fences: dict) -> dict:
    """('site', Site) | ('instr', k) -> one of ROLES, for every fence of `fences`."""
    from .ownership import _cuttable_in_edges, passable
    from .place import roles
    from .reach import Views
    from .sites import site_of
    work = _role_graph(fg, res)
    out = {}
    want = set(fences["added"])
    if want:
        by_site: dict = {}
        for u, v, d in work.g.edges(data=True):
            if d["cuttable"]:
                s = site_of(work, u, v)
                if s in want:
                    by_site.setdefault(s, []).append((u, v))
        role = roles(work, Views(work.g), [e for es in by_site.values() for e in es])
        for s in fences["added"]:
            got = {role[e] for e in by_site.get(s, ())}
            out[("site", s)] = next((r for r in ROLES if r in got), "other")
    stay = list(fences["kept"]) + list(fences["pinned"])
    if stay:
        blocking = {f.instr for f in work.fences}
        pw = passable(work, sorted(set(stay) & blocking))
        ins = {k: (_cuttable_in_edges(pw, k)[:1] if n_in(k) in pw.g else []) for k in stay}
        prole = roles(pw, Views(pw.g), [e for es in ins.values() for e in es])
        for k in stay:
            out[("instr", k)] = prole.get(ins[k][0], "other") if ins[k] else "other"
    return out


# ---------------------------------------------------------------------------------- breakdowns

def breakdown(fg: FenceGraph, counts: dict, fences: dict, roles: dict | None = None) -> dict:
    """Raw warp-executions of `fences` (output_fences) under `counts`: total, per part and (with
    `roles`, from fence_roles) per role."""
    out = {"raw": 0, **{p: 0 for p in PARTS}}
    by_role = {r: 0 for r in ROLES}
    for part in PARTS:
        for x in fences[part]:
            if part == "added":
                n = _count(fg, counts, key_of_site(fg, x), x)
                rk = ("site", x)
            else:
                n = _count(fg, counts, key_of_instr(fg, x), f"fence instr {x}")
                rk = ("instr", x)
            out[part] += n
            out["raw"] += n
            if roles is not None:
                by_role[roles.get(rk, "other")] += n
    if roles is not None:
        out["by_role"] = by_role
    return out


def shape_names(profiles) -> list[str]:
    """One label per profile: its shape name, '<shape>@<gpu>' where two share a shape name."""
    names = [p.shape for p in profiles]
    return [f"{p.shape}@{p.raw.get('gpu')}" if names.count(p.shape) > 1 else p.shape
            for p in profiles]


def _per_shape(fg: FenceGraph, fences: dict, profiles, roles, train) -> dict:
    out = {}
    for name, prof in zip(shape_names(profiles), profiles):
        b = breakdown(fg, prof.entry_counts(fg.func.name), fences, roles)
        b["tiles"] = prof.tiles
        b["total"] = b["raw"] / prof.tiles
        b["gpu"] = prof.raw.get("gpu")
        b["in_sample"] = None if train is None else prof.shape in train
        out[name] = b
    return out


def placement_dyn(fg: FenceGraph, res, profiles, roles: bool = True) -> dict:
    """{shape: breakdown} of the output of EntryResult `res` (any mode or operation) under each
    profile (profkeys.Profile, one per shape)."""
    fences = output_fences(fg, res)
    rl = fence_roles(fg, res, fences) if roles else None
    return _per_shape(fg, fences, profiles, rl, getattr(res, "train_shapes", None))


def shipped_dyn(fg: FenceGraph, profiles, roles: bool = True) -> dict:
    """{shape: breakdown} of the input's own fences (the shipped placement)."""
    fences = output_fences(fg, None)
    rl = fence_roles(fg, None, fences) if roles else None
    return _per_shape(fg, fences, profiles, rl, None)


def score(graphs, results, profiles, roles: bool = True) -> None:
    """Fill res.dyn_cost for each (graph, result) pair (same order, as place_module returns)."""
    for fg, res in zip(graphs, results):
        if res.entry != fg.func.name:
            raise ValueError(f"result {res.entry} does not belong to graph {fg.func.name}")
        res.dyn_cost = placement_dyn(fg, res, profiles, roles=roles)


# ---------------------------------------------------------------------------------- loading

def load_profiles(paths, map_path=None) -> list[Profile]:
    """Profiles of one instrumented file, all with the same MAP.json (default: MAP.json in the
    first profile's directory)."""
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    cmap = CounterMap.load(Path(map_path) if map_path else paths[0].parent / "MAP.json")
    return [Profile.load(p, cmap) for p in paths]


def training(profiles, entries) -> dict:
    """{entry: union_weights(profiles, entry)} (the placer's `profile` for place_module)."""
    return {e: union_weights(list(profiles), e) for e in entries}


def check_map(cmap: CounterMap, text: bytes | str) -> list[str]:
    """Problems matching a map to the PTX it should describe (the sha256 of its text; profile.py
    writes sha256(module text)). Empty when they match. (The map's per-entry fingerprints are taken
    after attach_threads, so they are not compared here.)"""
    from .profkeys import sha256_bytes
    data = text.encode() if isinstance(text, str) else text
    want = cmap.raw.get("sha256")
    if want and want != sha256_bytes(data):
        if _same_but_declaration(cmap, data):
            return []
        return [f"MAP.json sha256 {want[:12]} != the PTX's {sha256_bytes(data)[:12]}"]
    return []


def _ptx_without(data: bytes, symbol: str) -> list[bytes]:
    """The PTX's lines without `.file` lines and without the declaration of `symbol`."""
    import re
    decl = re.compile(rb"\s*(\.visible\s+)?\.global\s.*\b" + re.escape(symbol.encode()) + rb"\[")
    return [ln for ln in data.splitlines()
            if not ln.lstrip().startswith(b".file") and not decl.match(ln)]


def kept_patch(base: bytes, kept: bytes) -> dict:
    """The lines of `kept` that differ from `base`, as replace operations on base's lines (with line
    ends), so that apply_kept_patch(base, patch) == kept. Saved under results/p7-kept/<sha>.json."""
    import difflib
    from .profkeys import sha256_bytes
    a, b = base.splitlines(keepends=True), kept.splitlines(keepends=True)
    ops = [[i1, i2, [x.decode() for x in b[j1:j2]]]
           for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if tag != "equal"]
    return {"sha256": sha256_bytes(kept), "base_sha256": sha256_bytes(base), "ops": ops}


def apply_kept_patch(base: bytes, patch: dict) -> bytes:
    a = base.splitlines(keepends=True)
    out, at = [], 0
    for i1, i2, lines in patch["ops"]:
        out += a[at:i1] + [x.encode() for x in lines]
        at = i2
    return b"".join(out + a[at:])


def _same_but_declaration(cmap: CounterMap, data: bytes) -> bool:
    """A 'reused' map (our GEMM driver, `-DFENCECUT_PROF`) is taken from nvcc's kept PTX, which is
    the corpus PTX plus the counter array's declaration and `.file` lines that name the build's CUDA
    path. Function bodies, so every counter key, are the same. True when the map's own input (its
    "file", repo-relative, with the map's sha256) equals `data` up to exactly those lines."""
    from .profkeys import sha256_bytes
    raw = cmap.raw
    if raw.get("declared") != "reused" or not raw.get("file"):
        return False
    root = Path(__file__).resolve().parents[1]
    kept = root / raw["file"]
    if kept.is_file():
        kept_data = kept.read_bytes()
    else:   # build/ is not kept: rebuild the kept PTX from `data` and its saved patch
        patch = root / "results" / "p7-kept" / f"{raw.get('sha256')}.json"
        if not patch.is_file():
            return False
        kept_data = apply_kept_patch(data, json.loads(patch.read_text()))
    if sha256_bytes(kept_data) != raw.get("sha256"):
        return False
    symbol = raw.get("symbol") or "__fencecut_prof"
    return _ptx_without(kept_data, symbol) == _ptx_without(data, symbol)
