"""P7 counter keys (fencecut/profkeys.py): every cuttable edge's key equals its site's key, on real
corpus files (Figure 2, CUTLASS GEMMs, Triton with guarded runs, TileLang), plus the union weights."""
import json
import pathlib

import pytest

from fencecut.classify import module_symbols
from fencecut.graph import build_graph
from fencecut.ownership import ownership, passable
from fencecut.place import Views, unmarked_mma_spans
from fencecut.profkeys import (CounterMap, Profile, key_from_json, key_json, key_of_edge,
                               key_of_instr, key_of_site, runs_of, sha256_bytes, union_weights)
from fencecut.ptx import parse_file
from fencecut.sites import site_of
from fencecut.weights import cuttable

ROOT = pathlib.Path(__file__).resolve().parents[1]
FILES = [
    "synthetic/fig2_none.sm_90a",
    "synthetic/fig2_none.sm_100a",
    "cutlass/gemm_sm90_coop_c1.sm_90a",
    "cutlass/gemm_sm100_1sm_c1.sm_100a",
    "triton/matmul_persistent_subtile.sm_90a",
    "triton/attn_fwd_ws.sm_100a",
    "tilelang/fa_fwd.sm_100a",
]


def graphs(name):
    mod = parse_file(ROOT / "corpus/out" / f"{name}.ptx")
    syms = module_symbols(mod)
    for func in mod.entries():
        yield build_graph(mod, func, syms)


@pytest.mark.parametrize("name", FILES)
def test_edge_and_site_keys_agree(name):
    kinds = set()
    for fg in graphs(name):
        uncut, _, _ = unmarked_mma_spans(fg)
        for u, v in cuttable(fg, uncuttable=uncut):
            k = key_of_edge(fg, u, v)
            assert k == key_of_site(fg, site_of(fg, u, v)), (u, v)
            kinds.add(k[0])
            if k[0] == "run":
                assert fg.g[u][v]["guard"] is not None
    assert "block" in kinds


def test_guarded_runs_present_in_triton():
    """Triton subtile has guarded runs; each run key's k1 is the run's first event."""
    runs = 0
    for fg in graphs("triton/matmul_persistent_subtile.sm_90a"):
        r = runs_of(fg)
        runs += len({v for v in r.values()})
        for k, (b, k1) in r.items():
            assert k1 <= k and fg.cfg.block_of[k1] == b == fg.cfg.block_of[k]
    assert runs > 0


def test_fence_instr_keys_and_passable_copy():
    """Existing fences map to a key that some cuttable edge also has (so they get a counter), and
    the optimize copy (ownership.passable) gives the same keys."""
    for fg in graphs("cutlass/gemm_sm90_coop_c1.sm_90a"):
        if not fg.fences:
            continue
        uncut, _, _ = unmarked_mma_spans(fg)
        edge_keys = {key_of_edge(fg, u, v) for u, v in cuttable(fg, uncuttable=uncut)}
        for f in fg.fences:
            assert key_of_instr(fg, f.instr) in edge_keys
        own = ownership(fg, Views(fg.g))
        work = passable(fg, own.owned)
        for u, v in cuttable(work):
            if fg.g.has_edge(u, v) and fg.g[u][v]["cuttable"]:
                assert key_of_edge(work, u, v) == key_of_edge(fg, u, v)


def test_key_json_round_trip():
    for k in [("block", 3), ("run", 3, 41), ("edge", 3, 1)]:
        assert key_from_json(json.loads(json.dumps(key_json(k)))) == k
    with pytest.raises(ValueError):
        key_from_json(["loop", 1])


def test_union_weights_lcm(tmp_path):
    cmap = {"version": 1, "file": "x.ptx", "sha256": "0", "symbol": "__fencecut_prof",
            "declared": "added", "capacity": 2,
            "counters": [{"i": 0, "entry": "k", "key": ["block", 0], "stmt": 1, "line": 1, "static_w": 4},
                         {"i": 1, "entry": "k", "key": ["edge", 2, 1], "stmt": 5, "line": 9, "static_w": 40}],
            "entries": {"k": {"fingerprint": "f", "counters": 2}}}
    mp = tmp_path / "MAP.json"
    mp.write_text(json.dumps(cmap))
    m = CounterMap.load(mp)
    assert m.sha256 == sha256_bytes(mp.read_bytes())

    def prof(name, tiles, counts):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"version": 1, "map_sha256": m.sha256, "file": "x.ptx", "arch": "sm_90a",
                                 "gpu": "g", "gpu_uuid": "u", "shape": {"name": name, "args": {}},
                                 "tiles": tiles, "launches": 2, "counts": counts, "varying": [],
                                 "check": {"ok": True}}))
        return Profile.load(p, m)

    a, b = prof("a", 4, [8, 0]), prof("b", 6, [12, 3])
    # lcm 12: a x3, b x2
    assert union_weights([a, b], "k") == {("block", 0): 8 * 3 + 12 * 2, ("edge", 2, 1): 0 + 3 * 2}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(dict(json.loads((tmp_path / "a.json").read_text()), map_sha256="ff")))
    with pytest.raises(ValueError):
        Profile.load(bad, m)
