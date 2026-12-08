"""P7 profiled weights (weights.capacities(profile=), place.py, dyncost.py, the CLI), on hand-made
maps and profiles (tests/p7fab.py): lexicographic decoding with huge P, a Figure 2-like snippet where
the profile moves the cut into the rare branch, the profile hash in body_key, P = 0 edges, strict's
two stages, the modes that refuse a profile, and the corpus Figure 2 against the plan's predicted
table (`personal/p7-plan.md`, "Worked example")."""
import json
import pathlib
import random

import pytest

from fencecut import dyncost, place, weights
from fencecut.cli import main
from fencecut.place import PlaceError, body_key, place_entry, place_module
from fencecut.profkeys import Profile, key_of_edge, key_of_site, union_weights
from fencecut.ptx import parse, parse_file
from fencecut.sites import After, Before
from p7fab import FIG2_FIRST_LINES, fig2_counts, make_map, make_profile
from test_repair import ST, TMA_STORE, graphs_of, kernel

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
FIG2_GUIDE = ROOT / "corpus/out/synthetic/fig2_guide.sm_90a.ptx"
needs_fig2 = pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")

# A Figure 2-like loop (128 threads, N = 64 iterations): every warp writes shared memory in a rare
# branch, thread 0 bulk-stores it after the join barrier. Blocks: 1 loop head (flag test), 2 the rare
# write, 3 the join (bar.sync; thread-0 branch), 4 thread 0's store, 5 the loop latch.
RARE_LOOP = ["LOOP:", "ld.global.u32 %r6, [%rd1];", "setp.eq.u32 %p2, %r6, 0;", "@%p2 bra JOIN;", ST,
             "JOIN:", "bar.sync 0;", "@!%p1 bra NEXT;", TMA_STORE, "cp.async.bulk.commit_group;",
             "cp.async.bulk.wait_group.read 0;", "NEXT:", "bar.sync 0;", "add.u32 %r5, %r5, 1;",
             "setp.lt.u32 %p4, %r5, 64;", "@%p4 bra LOOP;", "ret;"]
N = 64


def rare_text():
    return kernel(RARE_LOOP).replace(")\n{", ")\n.reqntid 128\n{", 1)


def rare_counts(k):
    """Warp-executions of one CTA (4 warps) with k rare iterations of N."""
    block = {0: 4, 1: 4 * N, 2: 4 * k, 3: 4 * N, 4: N, 5: 4 * N, 6: 4}
    edge = {(1, 0): 4 * (N - k), (3, 0): 4 * N, (5, 0): 4 * (N - 1)}
    return lambda entry, key: block[key[1]] if key[0] == "block" else edge[(key[1], key[2])]


def profile_of(tmp_path, text, counts, shape="s", tiles=N):
    mod = parse(text)
    path = make_profile(tmp_path, graphs_of(mod), counts, shape=shape, tiles=tiles, text=text)
    return Profile.load(path, map_path=tmp_path / "MAP.json")


def placed(text, mode, prof=None, operation="repair", score=()):
    mod = parse(text)
    graphs = graphs_of(mod)
    opts = {}
    if prof is not None:
        opts = {"profile": dyncost.training(prof, [g.func.name for g in graphs]),
                "train_shapes": [p.shape for p in prof]}
    out, results = place_module(mod, graphs, mode, operation, **opts)
    if score:
        dyncost.score(graphs, results, list(score))
    return out, results, graphs


# ---------------------------------------------------------------------------------- weights

def test_profiled_decode_round_trips_with_huge_p():
    fg = graphs_of(parse(rare_text()))[0]
    rnd = random.Random(7)
    keys = {key_of_edge(fg, *e) for e in weights.cuttable(fg)}
    prof = {k: rnd.choice([0, 1, 10**12, 3 * 10**12 + 17, rnd.randrange(10**15)]) for k in keys}
    w = weights.capacities(fg, profile=prof)
    assert w.profile is not None and w.bs == 1 + sum(w.static.values())
    edges = sorted(w.cap, key=repr)
    for _ in range(200):
        cut = rnd.sample(edges, rnd.randint(0, len(edges)))
        total = sum(w.cap[e] for e in cut)
        assert w.decode(total) == (sum(w.profile[e] for e in cut), w.static_of(cut), len(cut),
                                   sum(w.kind[e] for e in cut))
        assert w.profiled_of(cut) == sum(prof[key_of_edge(fg, *e)] for e in cut)
    # lexicographic: one more unit of P outweighs every static unit, count and kind together
    one = max(w.cap.values()) * len(edges)
    assert w.decode(one)[0] >= 1


def test_no_profile_is_unchanged():
    fg = graphs_of(parse(rare_text()))[0]
    w = weights.capacities(fg)
    assert w.profile is None
    for e, c in w.cap.items():
        assert c == w.static[e] * w.b1 * w.b2 + w.b2 + w.kind[e]
    assert len(w.decode(sum(w.cap.values()))) == 3


def test_p_zero_and_kept_edges_stay_positive():
    fg = graphs_of(parse(rare_text()))[0]
    edges = weights.cuttable(fg)
    keys = {key_of_edge(fg, *e) for e in edges}
    w = weights.capacities(fg, profile={k: 0 for k in keys}, kept=frozenset(edges[:2]))
    assert all(c >= w.b2 >= 1 for c in w.cap.values())
    assert all(w.kind[e] == 0 for e in edges[:2])
    assert w.decode(sum(w.cap[e] for e in edges[:1]))[0] == 0


def test_missing_key_is_an_error():
    fg = graphs_of(parse(rare_text()))[0]
    keys = sorted({key_of_edge(fg, *e) for e in weights.cuttable(fg)})
    with pytest.raises(KeyError, match="no profile count"):
        weights.capacities(fg, profile={k: 1 for k in keys[1:]})
    with pytest.raises(ValueError):
        weights.capacities(fg, profile={k: -1 for k in keys})


# ---------------------------------------------------------------------------------- the flip

def _site_block(fg, site):
    return key_of_site(fg, site)


@pytest.mark.parametrize("mode", ["relaxed", "strict"])
def test_profile_moves_the_cut_into_the_rare_branch(tmp_path, mode):
    text = rare_text()
    _, (static,), graphs = placed(text, mode)
    fg = graphs[0]
    # static: relaxed in thread 0 before the store (10), strict before the join barrier (40)
    want = {"relaxed": ("block", 4), "strict": ("block", 3)}[mode]
    assert [_site_block(fg, s) for s in static.added] == [want]
    k = 2
    prof = profile_of(tmp_path, text, rare_counts(k), shape="k2")
    _, (res,), graphs = placed(text, mode, [prof], score=[prof])
    fg = graphs[0]
    assert [_site_block(fg, s) for s in res.added] == [("block", 2)]      # the rare write's block
    assert isinstance(res.added[0], After)
    assert res.profiled_cost == 4 * k and res.profiled_lb == 4 * k and res.profiled_exact
    assert res.lower_bound is None and res.exact is None
    assert res.cost == 40 and res.train_shapes == ["k2"] and res.cold_fences == []
    assert res.dyn_cost["k2"]["raw"] == 4 * k and res.dyn_cost["k2"]["in_sample"]
    assert res.dyn_cost["k2"]["total"] == 4 * k / N
    # the static placement under the same profile costs more
    _, (st,), g2 = placed(text, mode, score=[prof])
    assert st.dyn_cost["k2"]["raw"] == {"relaxed": N, "strict": 4 * N}[mode] > 4 * k
    assert st.dyn_cost["k2"]["in_sample"] is None
    # never run in training: the rare branch is free (P = 0), so it is cold
    prof0 = profile_of(tmp_path / "z", text, rare_counts(0), shape="k0")
    _, (cold,), _ = placed(text, mode, [prof0])
    assert cold.profiled_cost == 0 and len(cold.cold_fences) == 1
    # many rare iterations: back to the static placement
    profn = profile_of(tmp_path / "n", text, rare_counts(N), shape="kN")
    _, (back,), g3 = placed(text, mode, [profn])
    assert [_site_block(g3[0], s) for s in back.added] == [want]


def test_strict_two_stages_with_a_profile(tmp_path):
    """Strict on a kernel with a cpasync_mbar-free strict leg: stage 2 adds nothing, so
    profiled_exact holds and profiled_lb is stage 1's bound."""
    text = rare_text()
    prof = profile_of(tmp_path, text, rare_counts(3), shape="k3")
    mod = parse(text)
    fg = graphs_of(mod)[0]
    res, _ = place_entry(fg, "strict", "repair", profile=union_weights([prof], fg.func.name))
    assert res.candidate.count("+") == 1          # '<stage 1>+<stage 2>'
    assert res.profiled_exact and res.profiled_lb == res.profiled_cost == 12
    assert not any(n.startswith("milp") for n in res.notes)          # no MILP on profiled rows


def test_union_training_weights_shapes_per_tile(tmp_path):
    """k = 2 on 64 tiles and k = 64 on 128 tiles (twice the CTAs): union P = count x lcm/tiles."""
    text = rare_text()
    a = profile_of(tmp_path, text, rare_counts(2), shape="k2", tiles=64)
    rule = rare_counts(N)
    b_path = make_profile(tmp_path, graphs_of(parse(text)), lambda e, k: 2 * rule(e, k),
                          shape="kN", tiles=128)
    b = Profile.load(b_path, map_path=tmp_path / "MAP.json")
    w = union_weights([a, b], "k")
    assert w[("block", 2)] == 8 * 2 + 2 * 4 * N * 1
    _, (res,), graphs = placed(text, "relaxed", [a, b], score=[a, b])
    # union: rare block 8*2 + 512 = 528 vs thread-0 block 64*2 + 128 = 256: thread 0 again
    assert [_site_block(graphs[0], s) for s in res.added] == [("block", 4)]
    assert res.train_shapes == ["k2", "kN"]
    assert {s: d["in_sample"] for s, d in res.dyn_cost.items()} == {"k2": True, "kN": True}


# ---------------------------------------------------------------------------------- refusals, body_key

@pytest.mark.parametrize("mode", ["defensive", "at-use", "at-use+hoist", "unweighted", "strict-unweighted"])
def test_only_relaxed_and_strict_take_a_profile(tmp_path, mode):
    text = rare_text()
    prof = profile_of(tmp_path, text, rare_counts(2))
    with pytest.raises(PlaceError, match="takes no profile"):
        placed(text, mode, [prof])
    _, (res,), _ = placed(text, mode, score=[prof])        # scoring works for any mode
    assert res.dyn_cost["s"]["raw"] > 0 and res.profile_id is None


def test_body_key_hashes_the_profile(tmp_path):
    text = rare_text()
    # two entries with the same body: k and k2 (parameter names are per function)
    two = text + text.split(".address_size 64\n", 1)[1].replace("entry k(", "entry k2(")
    mod = parse(two)
    graphs = graphs_of(mod)
    assert [g.func.name for g in graphs] == ["k", "k2"]
    assert body_key(graphs[0]) == body_key(graphs[1])
    pa = {key_of_edge(graphs[0], *e): 1 for e in weights.cuttable(graphs[0])}
    pb = dict(pa)
    assert body_key(graphs[0], None, pa) == body_key(graphs[1], None, pb) != body_key(graphs[0])
    rule_a, rule_b = rare_counts(2), rare_counts(N)
    prof = {"k": {key: rule_a("k", key) for key in pa}, "k2": {key: rule_b("k2", key) for key in pa}}
    assert body_key(graphs[0], None, prof["k"]) != body_key(graphs[1], None, prof["k2"])
    _, results = place_module(mod, graphs, "relaxed", "repair", profile=prof)
    assert [key_of_site(graphs[0], s) for s in results[0].added] == [("block", 2)]
    assert [key_of_site(graphs[1], s) for s in results[1].added] == [("block", 4)]
    assert not any("placement reused" in n for n in results[1].notes)
    same = {"k": prof["k"], "k2": prof["k"]}
    _, results = place_module(parse(two), graphs_of(parse(two)), "relaxed", "repair", profile=same)
    assert any("placement reused" in n for n in results[1].notes)
    with pytest.raises(PlaceError, match="no profile for entry"):
        place_module(parse(two), graphs_of(parse(two)), "relaxed", "repair", profile={"k": prof["k"]})


def test_row_has_profiled_fields_only_when_profiled(tmp_path):
    text = rare_text()
    _, (static,), _ = placed(text, "relaxed")
    assert not set(place.P7_FIELDS) & set(static.row())
    prof = profile_of(tmp_path, text, rare_counts(2))
    _, (res,), _ = placed(text, "relaxed", [prof], score=[prof])
    row = json.loads(json.dumps(res.row()))
    assert set(place.P7_FIELDS) - {"profiled_shipped"} <= set(row)     # shipped: optimize only
    assert row["profile_id"] == place.profile_hash(union_weights([prof], "k"))


# ---------------------------------------------------------------------------------- dyncost

def test_dyn_cost_counts_sites_and_instrs(tmp_path):
    text = rare_text()
    fg = graphs_of(parse(text))[0]
    rule = rare_counts(5)
    counts = {key_of_edge(fg, *e): rule("k", key_of_edge(fg, *e)) for e in weights.cuttable(fg)}
    store = next(s.idx for s in fg.func.stmts if s.kind == "instr" and "bulk_group [%rd2]" in s.text)
    assert dyncost.dyn_cost(fg, counts, sites=[Before(store)]) == N
    with pytest.raises(KeyError):
        dyncost.dyn_cost(fg, {}, sites=[Before(store)])


@needs_fig2
def test_shipped_and_optimize_split_kept_and_pinned(tmp_path):
    """fig2_guide ships the Programming Guide's fences (every thread, after the prologue and before
    each join barrier): shipped = 4 + 4N per CTA; optimize keeps or moves them; every output fence
    counts."""
    text = FIG2_GUIDE.read_text()
    mod = parse(text)
    graphs = graphs_of(mod)

    def guide_rule(entry, key):                  # every warp, N times per loop level (fabricated)
        return 4 * N if graphs[0].cfg.blocks[key[1]].depth >= 1 else 4
    path = make_profile(tmp_path, graphs, guide_rule, shape="all", tiles=N, text=text)
    prof = Profile.load(path, map_path=tmp_path / "MAP.json")
    fg = graphs[0]
    ship = dyncost.shipped_dyn(fg, [prof])["all"]
    fences = dyncost.output_fences(fg, None)
    assert len(fences["kept"]) + len(fences["pinned"]) == len(fg.fences) >= 2
    assert ship["raw"] == sum(4 * N if fg.cfg.blocks[fg.cfg.block_of[f.instr]].depth else 4
                              for f in fg.fences)
    assert sum(ship["by_role"].values()) == ship["raw"]
    _, (res,), _ = placed(text, "strict", [prof], operation="optimize", score=[prof])
    d = res.dyn_cost["all"]
    assert d["raw"] == d["added"] + d["kept"] + d["pinned"]
    assert res.profiled_shipped is not None
    assert res.profiled_cost <= res.profiled_shipped          # the shipped placement is a candidate


# ---------------------------------------------------------------------------------- corpus Figure 2

def fig2_profile(tmp_path, k, ctas=64, name=None):
    text = FIG2.read_text()
    mod = parse(text)
    graphs = graphs_of(mod)
    fg = graphs[0]
    for b, line in FIG2_FIRST_LINES.items():          # the block numbering fig2_counts assumes
        assert fg.cfg.instrs[fg.cfg.blocks[b].first].line == line, (b, line)
    path = make_profile(tmp_path, graphs, fig2_counts(N, k, ctas), shape=name or f"k{k}",
                        tiles=ctas * N, text=text)
    return Profile.load(path, map_path=tmp_path / "MAP.json")


def per_cta(res, shape, ctas=64):
    return res.dyn_cost[shape]["raw"] / ctas


# plan "Worked example": warp-executions per CTA, N = 64, k rare
PREDICTED = {0: (4, 128, 4, 260), 4: (20, 128, 20, 260), 16: (68, 128, 68, 260),
             30: (124, 128, 124, 260), 31: (128, 128, 128, 260), 63: (128, 128, 256, 260),
             64: (128, 128, 260, 260)}


@needs_fig2
@pytest.mark.parametrize("k", sorted(PREDICTED))
def test_figure2_reproduces_the_predicted_table(tmp_path, k):
    prof = fig2_profile(tmp_path, k)
    text = FIG2.read_text()
    got = []
    for mode in ("relaxed", "strict"):
        _, (pr,), _ = placed(text, mode, [prof], score=[prof])
        _, (st,), _ = placed(text, mode, score=[prof])
        got += [per_cta(pr, prof.shape), per_cta(st, prof.shape)]
        assert pr.profiled_exact and pr.profiled_lb <= pr.profiled_cost
        assert pr.dyn_cost[prof.shape]["raw"] <= st.dyn_cost[prof.shape]["raw"]
        if mode == "relaxed" and k >= 31 or mode == "strict" and k == 64:
            assert pr.added == st.added                       # the tie goes to the static placement
    assert tuple(got) == PREDICTED[k]
    _, (au,), _ = placed(text, "at-use", score=[prof])
    assert per_cta(au, prof.shape) == 192


@needs_fig2
def test_figure2_trap_out_of_sample(tmp_path):
    """Trained on k = 4, run at k = 64: 260 per CTA against the static cut's 128 (the plan's trap);
    the union of k = 4 and k = 64 is back to 128."""
    p4, p64 = fig2_profile(tmp_path, 4), fig2_profile(tmp_path, 64)
    text = FIG2.read_text()
    _, (res,), _ = placed(text, "relaxed", [p4], score=[p4, p64])
    assert per_cta(res, "k4") == 20 and per_cta(res, "k64") == 260
    assert res.dyn_cost["k64"]["in_sample"] is False
    _, (uni,), _ = placed(text, "relaxed", [p4, p64], score=[p4, p64])
    assert per_cta(uni, "k4") == 128 and per_cta(uni, "k64") == 128


# ---------------------------------------------------------------------------------- CLI

@needs_fig2
def test_cli_profile_round_trip(tmp_path, capsys):
    p4 = fig2_profile(tmp_path / "prof", 4)
    p64 = fig2_profile(tmp_path / "prof", 64)
    prof_dir = tmp_path / "prof"
    out, table = tmp_path / "o.ptx", tmp_path / "t.jsonl"
    rc = main(["repair", str(FIG2), "-o", str(out), "--mode", "relaxed",
               "--profile", str(prof_dir / "H100.k4.json"),
               "--score-profile", str(prof_dir / "H100.k64.json"), "--verify", "--table", str(table)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "profiled (k4;" in text and "(exact)" in text
    assert "dyn k4 in-sample: 0.3125 fence executions per tile" in text
    assert "dyn k64 out-of-sample: 4.062" in text
    assert "diff ok; rerun ok" in text
    (row,) = [json.loads(line) for line in table.read_text().splitlines()]
    assert row["profiled_cost"] == 20 * 64 and row["profiled_exact"] and row["lower_bound"] is None
    assert row["dyn_cost"]["k64"]["raw"] == 260 * 64 and row["train_shapes"] == ["k4"]
    assert p4.shape == "k4" and p64.shape == "k64"
    # --score-profile with any mode; --profile only with relaxed and strict
    assert main(["repair", str(FIG2), "-o", str(out), "--mode", "at-use",
                 "--score-profile", str(prof_dir / "H100.k4.json")]) == 0
    assert "dyn k4: 3 fence executions per tile" in capsys.readouterr().out
    assert main(["repair", str(FIG2), "-o", str(out), "--mode", "defensive",
                 "--profile", str(prof_dir / "H100.k4.json")]) == 2
    assert "--profile takes --mode relaxed or strict" in capsys.readouterr().err
    # a map made for another PTX is refused
    other = tmp_path / "other"
    make_map(other, "not the ptx", [])
    (other / "p.json").write_text((prof_dir / "H100.k4.json").read_text())
    assert main(["repair", str(FIG2), "-o", str(out), "--profile", str(prof_dir / "H100.k4.json"),
                 "--map", str(other / "MAP.json")]) == 2


def test_cli_instrument_is_wired(capsys):
    with pytest.raises(SystemExit) as err:
        main(["instrument", "--help"])
    assert err.value.code == 0
    assert "instrument" in capsys.readouterr().out


# ---------------------------------------------------------------------------------- safety loop

DATA = ROOT / "tests/data/place/safety"
MPX = ROOT / "corpus/out/litmus/mpx.sm_90a.ptx"


def _mixed_rule(entry, key):
    """Deterministic, uneven counts (some 0) for any graph."""
    h = sum((i + 1) * (x if isinstance(x, int) else len(x)) for i, x in enumerate(key))
    return (h * 7919) % 13 * 10


@pytest.mark.parametrize("name,mode", [("fuzz4_seed5", "relaxed"), ("fuzz4_seed87", "relaxed"),
                                       ("fuzz4_seed87", "strict")])
def test_profiled_optimize_through_the_safety_loop(tmp_path, name, mode):
    """Inputs whose optimize needs safety pins (tests/test_place_safety.py): the profiled placement
    passes the same output checks, and its P accounting holds after the pins."""
    from fencecut import placecheck
    path = DATA / f"{name}.ptx"
    if not path.exists():
        pytest.skip("fuzz input missing")
    text = path.read_text()
    prof = profile_of(tmp_path, text, _mixed_rule)
    out, (res,), graphs = placed(text, mode, [prof], operation="optimize", score=[prof])
    assert placecheck.verify(text, out, [res], mode, "optimize"), \
        {k: v for k, v in res.checks.items() if isinstance(v, dict) and not v.get("ok", True)}
    assert res.profiled_lb <= res.profiled_cost
    if any(n.startswith("optimize safety") or "beats the pinned" in n for n in res.notes):
        assert res.profiled_exact == (res.profiled_cost == res.profiled_lb)
    assert res.fences == len(res.added) + len(res.kept)
    d = res.dyn_cost["s"]
    assert d["raw"] == d["added"] + d["kept"] + d["pinned"] == sum(d["by_role"].values())
    assert res.profiled_shipped is not None


@pytest.mark.skipif(not MPX.exists(), reason="corpus not built")
def test_profiled_strict_optimize_keeps_the_async_generic_fence(tmp_path):
    from fencecut import graph, placecheck
    from fencecut.classify import module_symbols
    mod = parse_file(str(MPX))
    sym = module_symbols(mod)
    (f,) = [f for f in mod.entries() if f.name == "tl_mpx__pf_i"]
    fg = graph.build_graph(mod, f, (set(sym[0]), set(sym[1])))
    path = make_profile(tmp_path, [fg], _mixed_rule, text=mod.text)
    prof = Profile.load(path, map_path=tmp_path / "MAP.json")
    w = {fg.func.name: union_weights([prof], fg.func.name)}
    text, (res,) = place_module(mod, [fg], "strict", "optimize", profile=w)
    (note,) = [n for n in res.notes if n.startswith("optimize safety")]
    assert place.ASYNCGEN_PIN in note
    assert res.profiled_lb <= res.profiled_cost
    assert res.profiled_exact == (res.profiled_cost == res.profiled_lb)
    placecheck.rerun(mod.text, text, [res], "strict", "optimize")
    assert res.checks["asyncgen"]["ok"] and res.checks["rerun"]["ok"]


def test_check_map_reused_gemm_map_matches_corpus_ptx():
    """A reused (-DFENCECUT_PROF) GEMM map was taken from nvcc's kept PTX: the corpus PTX plus the
    array declaration and .file lines with another CUDA path. check_map accepts exactly that, and
    refuses any other difference."""
    import pathlib
    from fencecut.dyncost import check_map
    from fencecut.profkeys import CounterMap
    root = pathlib.Path(__file__).resolve().parents[1]
    m = root / "results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/MAP.json"
    if not m.exists():
        import pytest
        pytest.skip("no GEMM map")
    cmap = CounterMap.load(m)
    kept = root / cmap.raw["file"]
    if not kept.exists():
        import pytest
        pytest.skip("kept PTX not built here")
    corpus = (root / "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx").read_text()
    assert cmap.raw["declared"] == "reused"
    assert check_map(cmap, corpus) == []
    assert check_map(cmap, kept.read_text()) == []
    changed = corpus.replace("mbarrier.try_wait", "mbarrier.test_wait", 1)
    assert check_map(cmap, changed)


def test_check_map_reused_gemm_map_without_build_uses_saved_patch():
    """With build/ gone, check_map rebuilds the kept PTX from results/p7-kept/<sha>.json; the corpus
    PTX is accepted, a changed instruction is refused, and a wrong patch is refused."""
    import copy
    import pathlib
    from fencecut.dyncost import apply_kept_patch, check_map, kept_patch
    from fencecut.profkeys import CounterMap
    root = pathlib.Path(__file__).resolve().parents[1]
    m = root / "results/p7-profiles/cutlass/gemm_sm90_coop_c1.sm_90a/MAP.json"
    if not m.exists():
        import pytest
        pytest.skip("no GEMM map")
    cmap = CounterMap.load(m)
    if not (root / "results/p7-kept" / f"{cmap.raw['sha256']}.json").exists():
        import pytest
        pytest.skip("no saved patch")
    gone = copy.copy(cmap)
    gone.raw = dict(cmap.raw, file="build/does-not-exist/kept.ptx")
    corpus = (root / "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx").read_text()
    assert check_map(gone, corpus) == []
    assert check_map(gone, corpus.replace("mbarrier.try_wait", "mbarrier.test_wait", 1))
    base, kept = b"a\n.file 1 \"x\"\nb\n", b"a\n.file 1 \"y\"\n.global .u64 p[4];\nb\n"
    assert apply_kept_patch(base, kept_patch(base, kept)) == kept
