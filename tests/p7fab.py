"""Fabricated P7 maps and profiles for tests (not a test module): the profkeys schemas, any graph,
counts from any deterministic rule.

    make_map(dirpath, text, graphs) -> CounterMap         MAP.json: one counter per key the placer
                                                          and the scorer can ask for
    make_profile(dirpath, graphs, counts, shape=, tiles=, text=) -> Path
                                                          <gpu>.<shape>.json (writes MAP.json first
                                                          if the directory has none)
    fig2_counts(N, k, ctas) -> rule                       closed-form warp-executions of
                                                          corpus/out/synthetic/fig2_none.sm_90a.ptx
"""
from __future__ import annotations

import json
import pathlib

from fencecut.place import unmarked_mma_spans
from fencecut.profkeys import CounterMap, key_json, key_of_edge, key_of_instr, sha256_bytes
from fencecut.weights import cuttable


def map_keys(graphs) -> list[tuple[str, tuple]]:
    """(entry, key) for every key of the placer's cuttable edges and of the existing fences."""
    out = []
    for fg in graphs:
        uncut, _, _ = unmarked_mma_spans(fg)
        keys = {key_of_edge(fg, u, v) for u, v in cuttable(fg, uncuttable=uncut)}
        keys |= {key_of_instr(fg, f.instr) for f in fg.fences}
        out += [(fg.func.name, k) for k in sorted(keys)]
    return out


def make_map(dirpath, text: str, graphs, file: str = "x.ptx") -> CounterMap:
    dirpath = pathlib.Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    keys = map_keys(graphs)
    raw = {"version": 1, "mode": "keys", "file": file, "sha256": sha256_bytes(text.encode()),
           "symbol": "__fencecut_prof", "declared": "added", "capacity": len(keys),
           "counters": [{"i": i, "entry": e, "key": key_json(k), "stmt": 0, "line": 0, "static_w": 0}
                        for i, (e, k) in enumerate(keys)],
           "entries": {fg.func.name: {"fingerprint": "", "counters": sum(1 for e, _ in keys
                                                                         if e == fg.func.name)}
                       for fg in graphs}}
    (dirpath / "MAP.json").write_text(json.dumps(raw))
    return CounterMap.load(dirpath / "MAP.json")


def _rule(counts):
    if callable(counts):
        return counts
    if all(isinstance(k, tuple) and k and isinstance(k[0], str) and k[0] in ("block", "run", "edge")
           for k in counts):
        return lambda entry, key: counts[key]
    return lambda entry, key: counts[(entry, key)]


def make_profile(dirpath, graphs, counts, *, shape: str = "s", tiles: int = 1, gpu: str = "H100",
                 text: str | None = None, args: dict | None = None, varying=(),
                 check_ok: bool = True) -> pathlib.Path:
    """A profile JSON for `graphs` (a FenceGraph or a list): counts is rule(entry, key) -> int, or
    {key: int} (one entry), or {(entry, key): int}. MAP.json is written first if missing (then
    `text`, the PTX, is needed for its sha256)."""
    dirpath = pathlib.Path(dirpath)
    graphs = graphs if isinstance(graphs, (list, tuple)) else [graphs]
    if not (dirpath / "MAP.json").exists():
        make_map(dirpath, text if text is not None else graphs[0].module.text, graphs)
    cmap = CounterMap.load(dirpath / "MAP.json")
    rule = _rule(counts)
    slots = [0] * len(cmap.raw["counters"])
    for c in cmap.raw["counters"]:
        slots[c["i"]] = int(rule(c["entry"], tuple(c["key"])))
    path = dirpath / f"{gpu}.{shape}.json"
    path.write_text(json.dumps({
        "version": 1, "map_sha256": cmap.sha256, "file": cmap.raw["file"], "arch": "sm_90a",
        "gpu": gpu, "gpu_uuid": "GPU-fab", "shape": {"name": shape, "args": args or {}},
        "tiles": tiles, "launches": 2, "counts": slots, "varying": list(varying),
        "check": {"ok": check_ok}}))
    return path


# ---------------------------------------------------------------------------------- Figure 2

# corpus/out/synthetic/fig2_none.sm_90a.ptx, per CTA (128 threads = 4 warps). Prologue: each thread
# issues 2 cp.async (block 3 loops twice per warp; blocks 5, 6 never run); thread 0 alone runs
# block 8 (mbarrier.init) and, per iteration, block 12 (TMA load) and block 24 (the stores); the
# join after a thread-0 branch is taken as reconverged (4 per pass, not 5). Loop of N iterations:
# blocks 11, 13, 15, 23, 25 run in all 4 warps; a rare iteration (rare[it] != 0, k of N) runs blocks
# 16 (r22 = 1 for every thread), 17 (its one st.shared), then 20 (BB0_18) -> BB0_21; blocks 18,
# 19, 21, 22 (the unrolled store loop) never run. The spin-loop block 14 has no counter.
FIG2_FIRST_LINES = {3: 75, 8: 159, 12: 200, 16: 239, 17: 245, 20: 268, 22: 279, 23: 292, 24: 297}


def fig2_counts(N: int, k: int, ctas: int):
    block = {0: 4, 1: 4, 2: 4, 3: 8, 4: 4, 5: 0, 6: 0, 7: 4, 8: 1, 9: 4, 10: 4, 11: 4 * N, 12: N,
             13: 4 * N, 15: 4 * N, 16: 4 * k, 17: 4 * k, 18: 0, 19: 0, 20: 4 * k, 21: 0, 22: 0,
             23: 4 * N, 24: N, 25: 4 * N, 26: 4}
    edge = {(0, 0): 0, (1, 0): 0, (3, 0): 4, (3, 1): 4, (4, 0): 4, (6, 0): 0, (6, 1): 0, (7, 0): 4,
            (9, 0): 0, (11, 0): 4 * N, (15, 0): 4 * (N - k), (16, 0): 0, (17, 0): 4 * k,
            (18, 0): 0, (20, 0): 4 * k, (22, 0): 0, (22, 1): 0, (23, 0): 4 * N,
            (25, 0): 4 * (N - 1), (25, 1): 4}

    def rule(entry, key):
        if key[0] == "block":
            return ctas * block[key[1]]
        if key[0] == "edge":
            return ctas * edge[(key[1], key[2])]
        raise KeyError(key)
    return rule
