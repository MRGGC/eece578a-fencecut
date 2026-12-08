"""The checker core (P3 step 1, `personal/p3-plan.md` D1-D4): Relaxed findings, layers, tags,
the report and the signature.

Snippet kernels in the style of tests/test_graph.py (the helper is copied, not imported); every
kernel is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble). The
readings and explain modules are written by other agents, so check() runs here with
readings=("relaxed",) and explain=False.

Gates (step 1): the pair set of the relaxed findings equals graph.unfenced_pairs on a sample of
litmus files and Figure 2 (the full litmus/synthetic sweep is a scratch run), and the Figure-2 table
of `personal/p2-plan.md` holds through check(), with its precision tags.
"""
import glob
import os
import pathlib
import shutil
import subprocess

import networkx as nx
import pytest

from fencecut import address, check, graph, reach, sites
from fencecut.check import Finding, Report
from fencecut.classify import module_symbols
from fencecut.graph import build_graph, n_in, n_out, unfenced_pairs
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]

# ---- kernels (copied from tests/test_graph.py)

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
\t.reg .b16 %rs<4>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 8 .b64 bar;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tmov.u32 %r5, 0;
\tsetp.eq.u32 %p1, %r1, 0;
\tsetp.ne.u32 %p2, %r1, 1;
"""

SNIPPETS: dict[str, str] = {}


def kernel(lines, target="sm_90a", prelude=""):
    """A complete .entry: HEAD, then `lines` (labels end with ':'; empty lines are dropped)."""
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version 9.5\n.target {target}\n.address_size 64\n{prelude}\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f"{{\n{HEAD}{body}}}\n")


def snippet(name, lines, target="sm_90a", prelude=""):
    SNIPPETS[name] = kernel(lines, target, prelude)
    return SNIPPETS[name]


def build(name):
    mod = parse(SNIPPETS[name])
    return build_graph(mod, mod.functions[0])


def at(fg, op, nth=0):
    """Index (into fg.classified.instrs) of the nth instruction whose opcode starts with `op`."""
    return [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith(op)][nth]


def pair_set(findings):
    return {(s, f.target) for f in findings for s in f.sources}


def relaxed(fg, **kw):
    kw.setdefault("address", False)
    return check.relaxed_findings(fg, **kw)


def run(fg, **kw):
    return check.check(fg, readings=("relaxed",), explain=False, **kw)


ST = "st.shared.u32 [%r2], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
TMA_LOAD_MC = ("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
               "[%r2], [%rd1], %r4, [%r3], %rs1;")
CP_ASYNC = "cp.async.ca.shared.global [%r2], [%rd1], 4;"
FENCE = "fence.proxy.async.shared::cta;"
ONE_WAY = "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
TC_MMA = "tcgen05.mma.cta_group::1.kind::f16 [%r7], %rd3, %rd4, %r8, %p2;"
TC_ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 32;"

OP_ST, OP_LD = "st.shared", "ld.shared"
OP_STORE = "cp.async.bulk.global.shared::cta"
OP_LOAD = "cp.async.bulk.shared::cluster.global"


def handoff(release, acquire, writer=(ST,), issuer=(TMA_STORE,), pre=()):
    """Writer and issuer on disjoint branches, joined only by `release` -> hub -> `acquire`."""
    return [*pre, "@%p1 bra ISSUE;", *writer, *release, "ret;",
            "ISSUE:", *acquire, *issuer, "ret;"]


MBAR_WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;", "@!%p3 bra WAIT;"]
MAPA_ARRIVE = ["{", ".reg .b32 remAddr32;", "mapa.shared::cluster.u32 remAddr32, %r3, %r7;",
               "mbarrier.arrive.shared::cluster.b64 _, [remAddr32];", "}"]

# one snippet per conflict class (D1)
snippet("cls_w_r", [ST, TMA_STORE, "ret;"])
snippet("cls_r_w", [LD, "bar.sync 0;", TMA_LOAD, "ret;"])
snippet("cls_w_w", [ST, TMA_LOAD, "ret;"])
snippet("cls_r_r", [LD, TMA_STORE, "ret;"])                   # no conflict
# layers
snippet("layer_sync", handoff(["bar.sync 0;"], ["bar.sync 0;"]))
snippet("layer_relaxed", handoff(["mbarrier.arrive.relaxed.cta.shared::cta.b64 %rd5, [%r3];"], MBAR_WAIT))
snippet("layer_warp", handoff(["bar.warp.sync -1;"], ["bar.warp.sync -1;"]))
snippet("mapa_arrive", handoff(MAPA_ARRIVE, MBAR_WAIT, pre=["mov.u32 %r7, 0;"]))
# a multicast TMA load: the sink itself is remote (scope 'cluster', out of model)
snippet("multicast_sink", ["mov.u16 %rs1, 3;", ST, TMA_LOAD_MC, "ret;"])
# tcgen05.alloc writes its slot: a generic write source (P2 finding 6)
snippet("tmem_alloc", [TC_ALLOC, "bar.sync 0;", "mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;",
                       "mov.u32 %r7, 0;", "mov.u32 %r8, 0;", TC_MMA, "ret;"], target="sm_100a")
# cp.async with no completion wait before the barrier: no source at all, only the note
snippet("cpasync_unobserved", [CP_ASYNC, "bar.sync 0;", TMA_STORE, "ret;"])
# merging: three stores into one TMA store, then a second sink
snippet("three_stores", [ST, "st.shared.u32 [%r2+4], %r1;", "st.shared.u32 [%r2+8], %r1;",
                         TMA_STORE, "bar.sync 0;", TMA_LOAD, "ret;"])
# the same with an extra non-event instruction (shifts every PTX line, not the signature)
snippet("three_stores_shifted", ["add.u32 %r9, %r1, 7;", ST, "st.shared.u32 [%r2+4], %r1;",
                                 "st.shared.u32 [%r2+8], %r1;", TMA_STORE, "bar.sync 0;", TMA_LOAD, "ret;"])
# a one-way fence on the path: not credited (v1), tagged
snippet("one_way", [ST, ONE_WAY, TMA_STORE, "ret;"])
# a store inside the wgmma group: joined only through mma_group edges, no fence site (review S4)
snippet("no_site", ["mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;", "wgmma.fence.sync.aligned;", ST,
                    WGMMA, "wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;", "ret;"])
# a loop, a branch, a barrier and two sinks: for the residue and the sharing checks
snippet("mixed", ["LOOP:", TMA_STORE, "@%p1 bra SKIP;", ST, LD, "st.shared.u32 [%r2+4], %r1;",
                  "SKIP:", "bar.sync 0;", TMA_LOAD, "add.u32 %r5, %r5, 1;", "setp.lt.u32 %p3, %r5, 4;",
                  "@%p3 bra LOOP;", "ret;"])


# ---- conflict classes

@pytest.mark.parametrize("name,src_op,sink_op,cls", [
    ("cls_w_r", OP_ST, OP_STORE, "w->async-r"),
    ("cls_r_w", OP_LD, OP_LOAD, "r->async-w"),
    ("cls_w_w", OP_ST, OP_LOAD, "w->async-w"),
])
def test_one_finding_per_conflict_class(name, src_op, sink_op, cls):
    fg = build(name)
    (f,) = relaxed(fg)
    assert (f.reading, f.kind, f.cls, f.scope) == ("relaxed", "pair", cls, "cta")
    assert f.target == at(fg, sink_op) and f.sources == [at(fg, src_op)]
    assert f.via is None and f.triage == ""


def test_read_against_reading_sink_is_no_finding():
    fg = build("cls_r_r")
    assert fg.sources and relaxed(fg) == []
    assert run(fg).verdict == {"relaxed": "clean"}


# ---- layers, witnesses, remote-capable

@pytest.mark.parametrize("name,layer", [("cls_w_r", "po"), ("layer_sync", "sync"),
                                        ("layer_relaxed", "relaxed"), ("layer_warp", "warp"),
                                        ("mapa_arrive", "sync")])
def test_layer_and_witness(name, layer):
    fg = build(name)
    (f,) = relaxed(fg)
    assert f.layer == layer
    w = f.witness
    assert w[0] == n_out(f.sources[0]) and w[-1] == n_in(f.target)
    assert nx.is_path(graph.view(fg), w)
    worst = max((reach.edge_level(fg.g[u][v]) for u, v in zip(w, w[1:])), default=reach.PO)
    assert reach.LEVELS[worst] == layer


def test_pair_through_the_warp_hub_only():
    fg = build("layer_warp")
    (f,) = relaxed(fg)
    assert ("hub", "warp") in f.witness
    assert any(n.kind == "warp-sync" for n in fg.notes)


def test_mapa_arrive_is_a_cta_finding_tagged_remote_capable():
    """CUTLASS's empty-barrier hand-off (P2 finding 4): layer 'sync', not ranked last (review S1)."""
    fg = build("mapa_arrive")
    (f,) = relaxed(fg)
    assert "via-remote-capable" in f.tags and f.scope == "cta"
    assert not {"cluster-source", "cluster-sink"} & f.tags
    assert run(fg).verdict["relaxed"] == "unfenced"
    # the plain bar.sync hand-off has no such tag
    (g,) = relaxed(build("layer_sync"))
    assert "via-remote-capable" not in g.tags


def test_multicast_sink_is_cluster_scope():
    fg = build("multicast_sink")
    (f,) = relaxed(fg)
    assert f.target == at(fg, OP_LOAD) and f.cls == "w->async-w"
    assert "cluster-sink" in f.tags and f.scope == "cluster"
    rep = run(fg)
    assert rep.verdict["relaxed"] != "unfenced"       # cluster scope alone is out of model (F8)
    assert rep.verdict["relaxed"] == "clean"


# ---- source and sink tags

def test_tmem_alloc_source():
    fg = build("tmem_alloc")
    (f,) = relaxed(fg)
    assert f.sources == [at(fg, "tcgen05.alloc")] and f.target == at(fg, "tcgen05.mma")
    assert "tmem_alloc" in f.tags and f.cls == "w->async-r"
    (sk,) = fg.sinks
    assert sk.marker in f.tags                       # the MMA marker tag (TC1-...)


def test_one_way_fence_on_the_witness_is_tagged():
    fg = build("one_way")
    (f,) = relaxed(fg)
    assert "one-way-fence" in f.tags
    assert "one-way-fence" not in relaxed(build("cls_w_r"))[0].tags


def test_cpasync_unobserved_with_zero_pairs_is_a_race():
    fg = build("cpasync_unobserved")
    rep = run(fg)
    assert rep.findings == [] and rep.counts["pairs"]["relaxed"] == 0
    assert any(n.kind == "cpasync-unobserved" for n in rep.notes)
    assert rep.verdict == {"relaxed": "race"}


def test_no_site_pair_inside_the_wgmma_group():
    fg = build("no_site")
    (f,) = relaxed(fg)
    assert f.target == at(fg, "wgmma.mma_async") and "no-site" in f.tags
    assert "W1-marked" in f.tags
    assert run(fg).residue == 1
    assert "no-site" not in relaxed(build("cls_w_r"))[0].tags


# ---- merging and filtering

def test_three_identical_sources_merge_into_one_finding():
    fg = build("three_stores")
    store, load = at(fg, OP_STORE), at(fg, OP_LOAD)
    stores = [at(fg, OP_ST, i) for i in range(3)]
    fs = relaxed(fg)
    assert [f.target for f in fs] == [store, load]
    for f in fs:
        assert f.sources == stores
        assert f.witness[0] == n_out(stores[0])      # the witness is the first source's
        assert nx.is_path(graph.view(fg), f.witness)


def test_tags_split_findings_of_one_target():
    """Sources of one sink with different tags are separate findings (a tag is part of the key)."""
    fg = build("mixed")
    load = at(fg, OP_LOAD)
    into_load = [f for f in relaxed(fg) if f.target == load]
    keys = [(f.cls, f.layer, f.tags) for f in into_load]
    assert len(keys) == len(set(keys))
    assert {f.cls for f in into_load} == {"w->async-w", "r->async-w"}


def test_sources_filter_restricts_the_inputs():
    fg = build("three_stores")
    middle = [s for s in fg.sources if s.instr == at(fg, OP_ST, 1)]
    fs = relaxed(fg, sources=middle)
    assert pair_set(fs) == {(middle[0].instr, at(fg, OP_STORE)), (middle[0].instr, at(fg, OP_LOAD))}
    assert all(f.witness[0] == middle[0].node for f in fs)
    rep = run(fg, sources=middle)
    assert rep.counts["sources"] == 1 and rep.counts["pairs"]["relaxed"] == 2


def test_sinks_filter_restricts_the_inputs():
    fg = build("three_stores")
    load = [s for s in fg.sinks if s.instr == at(fg, OP_LOAD)]
    fs = relaxed(fg, sinks=load)
    assert {f.target for f in fs} == {load[0].instr} and len(fs) == 1
    assert run(fg, sinks=load).counts["sinks"] == 1


@pytest.mark.parametrize("name", ["three_stores", "mixed", "layer_sync", "mapa_arrive", "no_site"])
def test_shared_reach_sets_give_identical_findings(name, monkeypatch):
    fg = build(name)
    on = relaxed(fg, address=True)
    monkeypatch.setattr(check, "_SHARE_REACH", False)
    off = relaxed(fg, address=True)
    assert on == off


def test_sharing_saves_searches(monkeypatch):
    """The three stores lead by straight-line program order to the TMA store: one search."""
    calls = []
    real = reach.layered_reach
    monkeypatch.setattr(reach, "layered_reach", lambda *a, **kw: calls.append(a[1]) or real(*a, **kw))
    fg = build("three_stores")
    relaxed(fg)
    assert len(calls) == 1
    monkeypatch.setattr(check, "_SHARE_REACH", False)
    relaxed(fg)
    assert len(calls) == 1 + 3


# ---- precision tags

def test_precision_tag_matches_pair_tag():
    fg = build("mixed")
    srcs = {s.instr: s for s in fg.sources}
    snks = {s.instr: s for s in fg.sinks}
    fs = relaxed(fg, address=True)
    assert fs
    for f in fs:
        for s in f.sources:
            want = address.pair_tag(fg, srcs[s], snks[f.target])
            assert ("may-alias" if want == "aliasing" else want) in f.tags
            assert len(f.tags & set(check.PRECISION_TAGS)) == 1
    assert not any(set(check.PRECISION_TAGS) & f.tags for f in relaxed(fg, address=False))


# ---- residue

RESIDUE_FILES = sorted(glob.glob(str(ROOT / "corpus/out/synthetic/fig2_*.ptx")))


@pytest.mark.parametrize("name", ["no_site", "mixed", "three_stores", "layer_sync", "tmem_alloc"])
def test_residue_equals_sites_residue_on_snippets(name):
    fg = build(name)
    assert check.residue_pairs(fg) == sites.residue(fg)


@pytest.mark.parametrize("path", RESIDUE_FILES, ids=os.path.basename)
def test_residue_equals_sites_residue_on_figure2(path):
    mod = parse_file(path)
    fg = build_graph(mod, mod.function("fig2"))
    assert check.residue_pairs(fg) == sites.residue(fg)
    assert run(fg).residue == len(sites.residue(fg))


# ---- report, tiers, signature

def test_report_fields():
    fg = build("three_stores")
    rep = run(fg, file="snip.ptx")
    assert (rep.file, rep.entry, rep.arch) == ("snip.ptx", "k", "sm_90a")
    assert rep.verdict == {"relaxed": "unfenced"}
    assert rep.findings == relaxed(fg, address=True)
    assert rep.fences == [] and rep.notes == fg.notes
    c = rep.counts
    assert c["pairs"] == {"relaxed": 6} and c["findings"] == {"relaxed": 2}
    assert c["by_class"] == {"relaxed": {"w->async-r": {"po": 3}, "w->async-w": {"po": 3}}}
    assert (c["sources"], c["sinks"]) == (3, 2) and c["time_s"] >= 0
    assert rep.tiers() == {s: 1 for s in rep.findings[0].sources}


def test_check_rejects_unknown_reading():
    with pytest.raises(ValueError):
        check.check(build("cls_w_r"), readings=("relaxed", "bogus"), explain=False)


def test_tiers():
    rel = Finding("relaxed", "pair", 9, "w->async-r", "po", [1, 2])
    strict = Finding("strict", "handoff", 7, "w->async-r", "sync", [2, 3])
    issuer = Finding("issuer", "issuer", 9, "w->async-r", "sync", [4], via=8)
    remote = Finding("relaxed", "pair", 9, "w->async-r", "po", [5], scope="cluster")
    rep = Report("f", "k", "sm_90a", {}, [rel, strict, issuer, remote])
    assert rep.tiers() == {1: 1, 2: 1, 3: 2}         # cluster scope (source 5) has no tier


class FakeLines:
    """A stand-in for srcloc.LineInfo: instruction k -> one frame per instruction, by opcode."""
    def __init__(self, fg):
        self.ops = [s.op for s in fg.classified.instrs]

    def frames(self, k):
        return (("kernel.cu", 100 + len(self.ops[k])),)


def test_signature_ignores_ptx_lines_and_entries():
    a, b = build("three_stores"), build("three_stores_shifted")
    fa, fb = relaxed(a, address=True), relaxed(b, address=True)
    assert [f.target for f in fa] != [f.target for f in fb]          # different instruction indices
    sa = [check.signature(a, f) for f in fa]
    assert sa == [check.signature(b, f) for f in fb]
    assert len(set(sa)) == 2
    reading, kind, cls, layer, tags, scope, srcs, target, via = sa[0]
    assert (reading, kind, cls, layer, scope, via) == ("relaxed", "pair", "w->async-r", "po", "cta", None)
    assert srcs == (("plain", "w", "st"),) and tags == tuple(sorted(fa[0].tags))
    la, lb = FakeLines(a), FakeLines(b)
    assert [check.signature(a, f, la) for f in fa] == [check.signature(b, f, lb) for f in fb]
    assert check.signature(a, fa[0], la)[len(sa[0]):][0] == la.frames(fa[0].target)[0]


def test_signature_target_is_the_sink_kind():
    fg = build("three_stores")
    kinds = {sk.instr: sk.kind for sk in fg.sinks}
    for f in relaxed(fg):
        assert check.signature(fg, f)[7] == kinds[f.target]


# ---- gate 1: the pair set equals graph.unfenced_pairs (sample; the full sweep is a scratch run)

GATE_FILES = RESIDUE_FILES + [str(ROOT / "corpus/out/litmus/war.sm_90a.ptx"),
                              str(ROOT / "corpus/out/litmus/mpa_ca_mbar.sm_100a.ptx")]


@pytest.mark.parametrize("path", GATE_FILES, ids=os.path.basename)
def test_pairs_equal_unfenced_pairs(path):
    if not os.path.exists(path):
        pytest.skip(f"{path} missing: run corpus/build.py")
    mod = parse_file(path)
    symbols = module_symbols(mod)
    entries = 0
    for func in mod.entries():
        fg = build_graph(mod, func, (set(symbols[0]), set(symbols[1])))
        fs = relaxed(fg)
        assert pair_set(fs) == set(unfenced_pairs(fg)), func.name
        for f in fs:
            assert f.witness[0] == next(s.node for s in fg.sources if s.instr == f.sources[0])
            assert f.witness[-1] == n_in(f.target)
        entries += 1
    assert entries > 0


# ---- gate 2: the Figure-2 table of personal/p2-plan.md, through check()

ALL = {(s, k) for s in ("Q", "K") for k in ("load", "store_q", "store_k")}
FIG2 = {"none": ALL, "guide": set(), "mincut": set(), "issuer": {("Q", "load"), ("K", "load")}}
# precision tags of p2-plan.md ("aliasing" is displayed as may-alias)
MAY_ALIAS = {("Q", "store_q"), ("K", "store_k"), ("K", "load")}
ARCHS = ("sm_90a", "sm_100a")


def fig2(variant, arch):
    path = ROOT / f"corpus/out/synthetic/fig2_{variant}.{arch}.ptx"
    if not path.exists():
        pytest.skip(f"{path.name} missing: run corpus/build.py synthetic")
    mod = parse_file(path)
    return build_graph(mod, mod.function("fig2"))


def roles(fg):
    """Instruction index -> role (as in tests/test_fig2.py)."""
    instrs = fg.classified.instrs
    role = {}
    stores = [k for k, s in enumerate(instrs) if s.op.startswith("cp.async.bulk.global.shared::cta")]
    assert stores and len(stores) % 2 == 0
    for i, k in enumerate(stores):
        role[k] = "store_q" if i % 2 == 0 else "store_k"
    for k, s in enumerate(instrs):
        if s.op.startswith("cp.async.wait_all"):
            role[k] = "Q"
        elif s.op.startswith("st.shared"):
            role[k] = "K"
        elif s.op.startswith("cp.async.bulk.shared::cluster.global"):
            role[k] = "load"
    return lambda k: role.get(k, instrs[k].op)


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("variant", sorted(FIG2))
def test_figure2_through_check(variant, arch):
    fg = fig2(variant, arch)
    name = roles(fg)
    rep = run(fg, file=f"fig2_{variant}.{arch}.ptx")
    assert rep.arch == arch and rep.entry == "fig2"
    assert rep.verdict == {"relaxed": "unfenced" if FIG2[variant] else "clean"}
    got: dict = {}
    for f in rep.findings:
        assert f.scope == "cta" and f.kind == "pair"
        for s in f.sources:
            got.setdefault((name(s), name(f.target)), set()).add(f.tags & set(check.PRECISION_TAGS))
    assert set(got) == FIG2[variant]
    # the table is per role: a role pair is may-alias when some instruction pair is. Per
    # instruction, K -> load splits on sm_90a: the stores at [%r23+4096] and [%r23+8192] are
    # proven disjoint from the 4096-byte K tile the load writes (address.pair_tag)
    for pair, tags in got.items():
        if pair in MAY_ALIAS:
            assert frozenset({"may-alias"}) in tags, (pair, tags)
        else:
            assert tags == {frozenset({"one-location-only"})}, (pair, tags)
    srcs = {s.instr: s for s in fg.sources}
    snks = {s.instr: s for s in fg.sinks}
    for f in rep.findings:
        for s in f.sources:
            want = address.pair_tag(fg, srcs[s], snks[f.target])
            assert ("may-alias" if want == "aliasing" else want) in f.tags
    # the Q source is the cp.async wait (rule 3); every pair is a stale read or a reload over a write
    for f in rep.findings:
        q = [s for s in f.sources if name(s) == "Q"]
        assert not q or "cpasync_wait" in f.tags
        assert f.cls in ("w->async-r", "w->async-w")
    assert rep.counts["pairs"]["relaxed"] == len(unfenced_pairs(fg))


# ---- every kernel above assembles

needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not found")


@needs_ptxas
@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippets_assemble(name, tmp_path):
    text = SNIPPETS[name]
    arch = "sm_100a" if ".target sm_100a" in text else "sm_90a"
    src = tmp_path / "k.ptx"
    src.write_text(text)
    res = subprocess.run(["ptxas", f"-arch={arch}", "-c", "-o", str(tmp_path / "k.o"), str(src)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
