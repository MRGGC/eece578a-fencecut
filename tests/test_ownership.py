"""Fence ownership for `optimize` (P4, `personal/p4-plan.md` D4; fencecut/ownership.py): owned and
pinned fences, the F4 split of unqualified fences, the passable graph, and the async -> generic
subset rule.

Snippets reuse tests/test_repair.py's kernel helper and constants; each one must assemble with
ptxas -arch=sm_90a (test_snippets_assemble).
"""
import pytest
from test_repair import FENCE, LD, ST, TMA_LOAD, TMA_STORE, WGMMA, graphs_of, kernel, ptxas

from fencecut import explain
from fencecut.asyncgen import async_generic
from fencecut.check import check
from fencecut.edit import Editor
from fencecut.graph import build_graph, n_in, n_out
from fencecut.ownership import (CLUSTER_ROUTE, DOT_CLUSTER, DOT_GLOBAL, KEPT_WHOLE, NO_CTA_ROUTE,
                                NO_CUT, ONE_WAY, UNVERIFIED, module_cluster_access,
                                new_async_generic, ordinals, ownership, passable)
from fencecut.ptx import parse

UNQUAL = "fence.proxy.async;"
CLUSTER_FENCE = "fence.proxy.async.shared::cluster;"
GLOBAL_FENCE = "fence.proxy.async.global;"
ONE_WAY_FENCE = "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"
COMMIT = "cp.async.bulk.commit_group;"
WAIT_READ = "cp.async.bulk.wait_group.read 0;"
INIT = "mbarrier.init.shared::cta.b64 [%r3], 1;"
MAPA = "mapa.shared::cluster.u32 %r9, %r2, 0;"
ST_REMOTE = "st.shared::cluster.u32 [%r9], %r1;"
EXT_FUNC = ".func ext_fn()\n{\n\tret;\n}\n"


def with_prelude(text, prelude):
    return text.replace(".address_size 64\n", ".address_size 64\n" + prelude, 1)


def epilogue(after_wait=()):
    """CUTLASS epilogue shape (tests/test_asyncgen.py): all threads write, barrier, the issuer
    stores and waits, barrier, all threads overwrite the staging buffer."""
    return [ST, FENCE, "bar.sync 0;", "@!%p1 bra SKIP;", TMA_STORE, COMMIT, WAIT_READ, *after_wait,
            "SKIP:", "bar.sync 0;", ST, "ret;"]


SNIPPETS = {
    # the 'optimize' row of the plan's hand-derived table
    "optimize": kernel([INIT, FENCE, "bar.sync 0;", ST, FENCE, FENCE, "bar.sync 0;",
                        "@!%p1 bra DONE;", TMA_STORE, "DONE:", "ret;"]),
    "series": kernel([ST, FENCE, FENCE, "bar.sync 0;", TMA_STORE, "ret;"]),
    "after_bulk_wait": kernel(epilogue(after_wait=(FENCE,))),
    "no_issuer_fence": kernel(epilogue()),
    "unqual_after_bulk_wait": kernel(epilogue(after_wait=(UNQUAL,))),
    "kinds": kernel([ST, CLUSTER_FENCE, GLOBAL_FENCE, ONE_WAY_FENCE, "bar.sync 0;", TMA_STORE, "ret;"]),
    "unqualified": kernel([ST, UNQUAL, "bar.sync 0;", TMA_STORE, "ret;"]),
    "unqualified_mapa": kernel([MAPA, ST, UNQUAL, "bar.sync 0;", TMA_STORE, "ret;"]),
    # the fence follows the TMA store in the loop: s ~> F ~> t holds around the back edge (the
    # plain test of fence_classes), but every such route passes t first: no first instance
    "loop_after_sink": kernel(["LOOP:", ST, TMA_STORE, FENCE, "add.u32 %r5, %r5, 1;",
                               "setp.lt.u32 %p3, %r5, 4;", "@%p3 bra LOOP;", "ret;"]),
    "unverified": with_prelude(kernel([ST, FENCE, UNQUAL, "call.uni ext_fn;", "bar.sync 0;",
                                       TMA_STORE, "ret;"]), EXT_FUNC),
    "cluster_route": kernel([MAPA, ST, ST_REMOTE, FENCE, "bar.sync 0;", TMA_STORE, "ret;"]),
    "in_mma_group": kernel([ST, "bar.sync 0;", "wgmma.fence.sync.aligned;", FENCE,
                            "add.s32 %r8, %r2, 0;", "mov.b64 %rd3, {%r8, %r4};",
                            "mov.b64 %rd4, {%r8, %r4};", WGMMA, "wgmma.commit_group.sync.aligned;",
                            "wgmma.wait_group.sync.aligned 0;", "ret;"]),
    "predicated": kernel([ST, "bar.sync 0;", "@%p1 " + FENCE, "@%p1 " + TMA_STORE, "ret;"]),
    "war": kernel([LD, "bar.sync 0;", TMA_LOAD, "ret;"]),
}


def build(name, text=None):
    (fg,) = graphs_of(parse(text if text is not None else SNIPPETS[name]))
    return fg


def fence_at(fg, op, nth=0):
    """Instruction index of the nth instruction whose text is `op` (without the ';')."""
    want = op.rstrip(";")
    return [k for k, s in enumerate(fg.classified.instrs) if s.text.strip() == want][nth]


def owned_of(name, **kw):
    fg = build(name)
    return fg, ownership(fg, module_cluster_access=module_cluster_access(fg.module), **kw)


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippets_assemble(name, tmp_path):
    ptxas(SNIPPETS[name], tmp=tmp_path)


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_every_fence_is_owned_or_pinned_once(name):
    fg, o = owned_of(name)
    assert sorted(o.owned + list(o.pinned)) == sorted(f.instr for f in fg.fences)
    assert not set(o.owned) & set(o.pinned)
    assert set(o.split) <= {f.instr for f in fg.fences if f.covers == {"cta", "cluster", "global"}}
    assert len(o.shipped) == len(o.owned)
    assert {v for _, v in o.shipped} == {n_in(k) for k in o.owned}
    for e in o.kept_edges:
        assert fg.g.edges[e]["cuttable"]
        assert o.edge_owner[e] in o.owned
    assert o.shipped <= o.kept_edges           # the shipped edge has the fence's own guard
    assert set(o.edge_owner) == set(o.kept_edges)


# ---- owned

def test_two_fences_in_series_are_both_owned():
    fg, o = owned_of("series")
    f1, f2 = fence_at(fg, FENCE, 0), fence_at(fg, FENCE, 1)
    assert sorted(o.owned) == [f1, f2] and o.pinned == {}
    assert len(o.shipped) == 2
    st = next(s.instr for s in fg.sources)
    assert o.shipped == {(n_out(st), n_in(f1)), (n_out(f1), n_in(f2))}
    bar = fence_at(fg, "bar.sync 0;")
    assert o.kept_edges == {(n_out(st), n_in(f1)), (n_out(f1), n_in(f2)), (n_out(f2), n_in(bar))}
    assert o.edge_owner[(n_out(f1), n_in(f2))] == f2       # the in-edge's fence owns a shared edge
    assert o.edge_owner[(n_out(f2), n_in(bar))] == f2
    # the plain test calls one of them shadowed; first-instance owns both
    classes = {fi.instr: fi.cls for fi in explain.fence_classes(fg)}
    assert classes[f1] == classes[f2] == "shadowed"


def test_optimize_row_owns_the_series_and_pins_the_init_fence():
    fg, o = owned_of("optimize")
    init_fence, f1, f2 = (fence_at(fg, FENCE, i) for i in range(3))
    assert o.pinned == {init_fence: "mbarrier.init neighbour"}
    assert sorted(o.owned) == [f1, f2]


def test_predicated_fence_keeps_its_arm_edges():
    fg, o = owned_of("predicated")
    (k,) = o.owned
    ((u, v),) = o.shipped
    assert u == ("rin", k) and v == n_in(k) and fg.g.edges[u, v]["kind"] == "arm"
    for e in o.kept_edges:
        assert fg.g.edges[e]["guard"] == ("%p1", False)
    assert (n_out(k), n_in(fg.sinks[0].instr)) in o.kept_edges
    bar = fence_at(fg, "bar.sync 0;")
    assert all(e[0] != n_out(bar) for e in o.kept_edges)   # the unguarded gap before the run


# ---- pinned

def test_fence_after_bulk_wait_is_pinned():
    fg, o = owned_of("after_bulk_wait")
    writer_fence, issuer_fence = fence_at(fg, FENCE, 0), fence_at(fg, FENCE, 1)
    assert o.pinned == {issuer_fence: "after bulk_wait"}
    assert o.owned == [writer_fence]


def test_cluster_global_and_one_way_fences_are_pinned():
    fg, o = owned_of("kinds")
    assert o.owned == []
    assert o.pinned == {fence_at(fg, CLUSTER_FENCE): DOT_CLUSTER,
                        fence_at(fg, GLOBAL_FENCE): DOT_GLOBAL,
                        fence_at(fg, ONE_WAY_FENCE): ONE_WAY}


def test_loop_fence_after_the_sink_serves_no_pair():
    fg, o = owned_of("loop_after_sink")
    k = fence_at(fg, FENCE)
    assert {fi.instr: fi.cls for fi in explain.fence_classes(fg)}[k] == "needed"   # plain test
    assert o.pinned == {k: NO_CTA_ROUTE} and o.owned == []


def test_unverified_entry_pins_everything():
    fg, o = owned_of("unverified")
    assert fg.unverified
    assert o.owned == []
    assert o.pinned == {fence_at(fg, FENCE): UNVERIFIED, fence_at(fg, UNQUAL): KEPT_WHOLE}
    assert o.split == []                    # no F4 split in an unverified entry (decided 2026-12-04)


def test_cluster_scope_route_pins_a_cta_fence():
    fg, o = owned_of("cluster_route")
    assert any(s.cluster for s in fg.sources)
    assert o.pinned == {fence_at(fg, FENCE): CLUSTER_ROUTE} and o.owned == []


def test_fence_inside_an_mma_group_has_no_cuttable_neighbour():
    fg, o = owned_of("in_mma_group")
    k = fence_at(fg, FENCE)
    assert k in explain.first_instance_fences(fg)
    assert o.pinned == {k: NO_CUT} and o.owned == []


# ---- F4: unqualified fences

def test_unqualified_fence_is_split_and_owned():
    fg, o = owned_of("unqualified")
    k = fence_at(fg, UNQUAL)
    assert o.split == [k] and o.owned == [k] and o.pinned == {}


def test_unqualified_fence_kept_whole_on_request():
    fg, o = owned_of("unqualified", keep_unqualified=True)
    k = fence_at(fg, UNQUAL)
    assert o.split == [] and o.owned == [] and o.pinned == {k: KEPT_WHOLE}


def test_unqualified_fence_kept_whole_with_a_mapa_in_the_module():
    fg, o = owned_of("unqualified_mapa")
    assert not any(s.cluster for s in fg.sources) and not any(t.cluster for t in fg.sinks)
    assert module_cluster_access(fg.module)
    assert o.split == [] and o.pinned == {fence_at(fg, UNQUAL): KEPT_WHOLE}


def test_split_fence_whose_cta_half_is_pinned():
    fg, o = owned_of("unqual_after_bulk_wait")
    k = fence_at(fg, UNQUAL)
    assert o.split == [k] and o.pinned[k] == "after bulk_wait" and k not in o.owned


def test_module_cluster_access():
    assert module_cluster_access(parse(SNIPPETS["unqualified_mapa"]))
    assert module_cluster_access(parse(SNIPPETS["cluster_route"]))
    assert not module_cluster_access(parse(SNIPPETS["war"]))     # TMA load spelled .shared::cluster
    assert not module_cluster_access(parse(SNIPPETS["kinds"]))   # a .shared::cluster fence
    assert not module_cluster_access(parse(SNIPPETS["unqualified"]))


# ---- passable

def test_passable_reopens_what_the_owned_fences_blocked():
    fg, o = owned_of("series")
    st, tma = fg.sources[0].instr, fg.sinks[0].instr
    before = [f for f in check(fg, readings=("relaxed",)).findings if f.scope == "cta"]
    assert before == []
    edges_before = {e: dict(d) for e in [(n_in(k), n_out(k)) for k in o.owned]
                    for d in [fg.g.edges[e]]}
    fences_before = list(fg.fences)

    pfg = passable(fg, o.owned)
    after = [f for f in check(pfg, readings=("relaxed",)).findings if f.scope == "cta"]
    assert [(f.sources, f.target) for f in after] == [([st], tma)]
    assert pfg.fences == []
    for e in edges_before:
        assert not pfg.g.edges[e]["fence"] and pfg.g.edges[e]["fence_uni"] == ""
    # fg untouched; the rest shared
    assert {e: dict(fg.g.edges[e]) for e in edges_before} == edges_before
    assert fg.fences == fences_before
    assert pfg.sources is fg.sources and pfg.classified is fg.classified and pfg.cfg is fg.cfg
    assert check(fg, readings=("relaxed",)).verdict["relaxed"] == "clean"


def test_passable_only_some_fences():
    fg, o = owned_of("series")
    f1, f2 = sorted(o.owned)
    pfg = passable(fg, [f1])                 # f2 still blocks
    assert [f for f in check(pfg, readings=("relaxed",)).findings if f.scope == "cta"] == []
    assert [f.instr for f in pfg.fences] == [f2]


def test_passable_split_fence_keeps_its_global_half():
    fg, o = owned_of("unqualified")
    (k,) = o.owned
    pfg = passable(fg, o.owned)
    assert pfg.g.edges[n_in(k), n_out(k)]["fence"] == {"global"}
    assert [(f.instr, f.covers) for f in pfg.fences] == [(k, {"global"})]
    assert [f for f in check(pfg, readings=("relaxed",)).findings if f.scope == "cta"]


def test_passable_rejects_a_non_fence():
    fg = build("series")
    with pytest.raises(ValueError):
        passable(fg, [fg.sources[0].instr])


# ---- async -> generic subset rule

def asyncgen_of(text):
    fg = build(None, text)
    return fg, async_generic(fg)


def edited(text, op, nth, how):
    mod = parse(text)
    stmts = [s for s in mod.functions[0].instrs() if s.text.strip() == op.rstrip(";")]
    ed = Editor(mod)
    if how == "comment_out":
        ed.comment_out(stmts[nth])
    else:
        ed.insert_before(stmts[nth], FENCE)
    return ed.text()


def test_ordinals_skip_fences_and_branches():
    fg = build("after_bulk_wait")
    ords = ordinals(fg.classified.instrs)
    for k, s in enumerate(fg.classified.instrs):
        assert (ords[k] is None) == (s.base == "bra" or s.op.startswith("fence.proxy"))


def test_new_async_generic_empty_when_a_fence_was_only_inserted(tmp_path):
    before_text = SNIPPETS["no_issuer_fence"]
    bfg, bres = asyncgen_of(before_text)
    assert len(bres.findings) == 1                                  # the warning is there before
    for op, nth in ((TMA_STORE, 0), (ST, 0), ("bar.sync 0;", 1)):   # fences shift every index
        after_text = edited(before_text, op, nth, "insert")
        ptxas(after_text, tmp=tmp_path)
        afg, ares = asyncgen_of(after_text)
        assert len(afg.classified.instrs) == len(bfg.classified.instrs) + 1
        assert new_async_generic(bfg, bres, afg, ares) == []
    # a fence inserted after the wait removes the warning: still nothing new
    after_text = edited(before_text, "bar.sync 0;", 1, "insert")
    afg, ares = asyncgen_of(after_text)
    assert new_async_generic(bfg, bres, afg, ares) == []


def test_new_async_generic_reports_a_deleted_issuer_fence(tmp_path):
    before_text = SNIPPETS["after_bulk_wait"]
    bfg, bres = asyncgen_of(before_text)
    assert bres.findings == []
    after_text = edited(before_text, FENCE, 1, "comment_out")      # the fence after the wait
    assert "/* removed by fencecut: fence.proxy.async.shared::cta; */" in after_text
    ptxas(after_text, tmp=tmp_path)
    afg, ares = asyncgen_of(after_text)
    new = new_async_generic(bfg, bres, afg, ares)
    assert len(new) == 1
    (f,) = new
    last_st = [k for k, s in enumerate(afg.classified.instrs) if s.text.strip() == ST.rstrip(";")][-1]
    assert f.op == fence_at(afg, TMA_STORE) and f.wait == fence_at(afg, WAIT_READ)
    assert f.writes == [last_st]
    assert f.witness[0] == n_out(f.wait) and f.witness[-1] == n_in(last_st)
    # a check.Report with async_generic set works too
    rb = check(bfg, readings=("relaxed",), async_generic=True)
    ra = check(afg, readings=("relaxed",), async_generic=True)
    assert [x.writes for x in new_async_generic(bfg, rb, afg, ra)] == [[last_st]]


def test_new_async_generic_keeps_only_the_new_writes():
    """A warning present before with one write gains a second write after: only that one is new."""
    two_writers = [ST, FENCE, "bar.sync 0;", "@!%p1 bra SKIP;", TMA_STORE, COMMIT, WAIT_READ,
                   "SKIP:", "bar.sync 0;", ST, "bar.sync 0;", FENCE, "st.shared.u32 [%r2+4], %r1;",
                   "ret;"]
    before_text = kernel(two_writers)
    bfg, bres = asyncgen_of(before_text)
    (bf,) = bres.findings
    assert len(bf.writes) == 1
    after_text = edited(before_text, FENCE, 1, "comment_out")
    afg, ares = asyncgen_of(after_text)
    (af,) = ares.findings
    assert len(af.writes) == 2
    (f,) = new_async_generic(bfg, bres, afg, ares)
    second = [k for k, s in enumerate(afg.classified.instrs) if s.text.strip().startswith("st.shared.u32 [%r2+4]")]
    assert f.writes == second
    assert f.witness[-1] == n_in(second[0])


# ---- the litmus and synthetic corpus (skips if not built)

def test_corpus_litmus_and_synthetic_partition():
    import glob
    import pathlib
    from fencecut.classify import module_symbols
    from fencecut.ptx import parse_file
    root = pathlib.Path(__file__).resolve().parents[1]
    paths = sorted(glob.glob(str(root / "corpus/out/litmus/*.sm_90a.ptx"))
                   + glob.glob(str(root / "corpus/out/synthetic/*.ptx")))
    if not paths:
        pytest.skip("corpus/out not built")
    owned = 0
    for p in paths:
        mod = parse_file(p)
        sym = module_symbols(mod)
        mca = module_cluster_access(mod)
        for func in mod.entries():
            fg = build_graph(mod, func, (set(sym[0]), set(sym[1])))
            o = ownership(fg, module_cluster_access=mca)
            assert sorted(o.owned + list(o.pinned)) == sorted(f.instr for f in fg.fences), (p, func.name)
            assert len(o.shipped) == len(o.owned)
            owned += len(o.owned)
    assert owned > 0
