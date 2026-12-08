"""Graph builder (P2 step 4): hand-written kernels with the unfenced pairs the modelling rules
imply (`personal/p2-plan.md`, "Modelling rules" 1-8; the memory model is the CPSC 521 handoff,
cited H§n).

Written before the implementation, from the rules only, as an independent check. Every kernel
here is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble).
"""
import shutil
import subprocess

import networkx as nx
import pytest

from fencecut.graph import (build_graph, fingerprint, n_in, n_out, unfenced_pairs, view)
from fencecut.ptx import parse

# ---- kernels

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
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
    hits = [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith(op)]
    return hits[nth]


def pairs(fg, **kw):
    return set(unfenced_pairs(fg, **kw))


ST = "st.shared.u32 [%r2], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
ATOM = "atom.shared.add.u32 %r6, [%r2], 1;"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
FENCE = "fence.proxy.async.shared::cta;"
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
TC_MMA = "tcgen05.mma.cta_group::1.kind::f16 [%r7], %rd3, %rd4, %r8, %p2;"

OP_ST, OP_LD, OP_ATOM = "st.shared", "ld.shared", "atom.shared"
OP_STORE = "cp.async.bulk.global.shared::cta"
OP_LOAD = "cp.async.bulk.shared::cluster.global"
OP_WGMMA, OP_TC_MMA = "wgmma.mma_async", "tcgen05.mma"


# ---- 1. same thread: st.shared -> TMA store, with each kind of fence between them

# fence text -> is the pair still unfenced for shared memory?
SAME_THREAD = {
    "none": ("", True),
    "shared_cta": ("fence.proxy.async.shared::cta;", False),
    "shared_cluster": ("fence.proxy.async.shared::cluster;", False),   # covers cta and cluster
    "unqualified": ("fence.proxy.async;", False),                      # all state spaces (H§3)
    "global": ("fence.proxy.async.global;", True),                     # wrong state space (H§4.6)
    "acq_rel": ("fence.acq_rel.cta;", True),                           # memory fence, not proxy (H§3)
    "sc": ("fence.sc.cta;", True),
    "membar": ("membar.cta;", True),
    "wgmma_fence": ("wgmma.fence.sync.aligned;", True),                # not a proxy fence (H§3)
    # one-way proxy fences are not credited in v1 (graph.py docstring); alone, without the
    # acquire half and a cluster-scope synchronization, P5 does not order it either (H§2)
    "one_way_release": ("fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;", True),
    "predicated": ("@%p1 fence.proxy.async.shared::cta;", True),       # rule 6: does not block
}
for _name, (_fence, _) in SAME_THREAD.items():
    snippet(f"same_thread[{_name}]", [ST, _fence, TMA_STORE, "ret;"])


@pytest.mark.parametrize("name", sorted(SAME_THREAD))
def test_same_thread_store_then_tma_store(name):
    fg = build(f"same_thread[{name}]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    expected = {(st, store)} if SAME_THREAD[name][1] else set()
    assert pairs(fg) == expected


def test_sources_attach_at_out_and_sinks_at_in():
    """Rule 1: a source is out(k), a sink is in(k)."""
    fg = build("same_thread[none]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    (src,) = [s for s in fg.sources if s.instr == st]
    (snk,) = [s for s in fg.sinks if s.instr == store]
    assert src.node == n_out(st) and src.rw == "w" and src.kind == "plain" and not src.generic
    assert snk.node == n_in(store) and snk.rw == "r"


def test_witness_path_runs_from_source_to_sink():
    fg = build("same_thread[none]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    path = unfenced_pairs(fg)[(st, store)]
    assert path[0] == n_out(st) and path[-1] == n_in(store)
    assert nx.is_path(view(fg), path)


def test_predicated_fence_is_listed_as_predicated():
    fg = build("same_thread[predicated]")
    (f,) = fg.fences
    assert f.instr == at(fg, "fence.proxy.async") and f.predicated and f.covers == frozenset({"cta"})


# ---- 2. a writer branch and an issuer branch

def placements(fw="", fi_pre="", fi_post=""):
    """Writers (tid != 0) store; the issuer (tid == 0) does not. One bar.sync 0 at the join,
    then the issuer issues the TMA store."""
    return ["@%p1 bra ISSUER;",
            ST, fw,
            "bra.uni JOIN;",
            "ISSUER:", fi_pre,
            "JOIN:",
            "bar.sync 0;",
            "@!%p1 bra DONE;",
            fi_post,
            TMA_STORE,
            "DONE:",
            "ret;"]


def two_barriers(fw="", fi_pre="", fi_post=""):
    """The same hand-off with the writer and the issuer on disjoint paths: each executes its own
    bar.sync 0, so the writer reaches the issuer only through the barrier hub."""
    return ["@%p1 bra ISSUER;",
            ST, fw,
            "bar.sync 0;",
            "bra.uni DONE;",
            "ISSUER:", fi_pre,
            "bar.sync 0;",
            fi_post,
            TMA_STORE,
            "DONE:",
            "ret;"]


PLACEMENTS = {"none": {}, "writer": {"fw": FENCE}, "issuer_before_barrier": {"fi_pre": FENCE},
              "issuer_after_barrier": {"fi_post": FENCE}}
for _p, _kw in PLACEMENTS.items():
    snippet(f"join[{_p}]", placements(**_kw))
    snippet(f"two_barriers[{_p}]", two_barriers(**_kw))

# placement -> unfenced with synchronization edges (Relaxed / M★, every-path formulation)
RELAXED = {"none": True,
           "writer": False,                  # on every path out of the store
           "issuer_before_barrier": True,    # H§4.3: before the acquire, so on no path (rule 4)
           "issuer_after_barrier": False}    # on every path into the TMA store


@pytest.mark.parametrize("shape", ["join", "two_barriers"])
@pytest.mark.parametrize("placement", sorted(PLACEMENTS))
def test_writer_and_issuer_branches(shape, placement):
    fg = build(f"{shape}[{placement}]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    assert pairs(fg) == ({(st, store)} if RELAXED[placement] else set())


def test_two_barriers_hand_off_goes_through_the_bar_hub():
    fg = build("two_barriers[none]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    assert ("hub", "bar", 0) in unfenced_pairs(fg)[(st, store)]


@pytest.mark.parametrize("placement", sorted(PLACEMENTS))
def test_program_order_view_two_barriers(placement):
    """sync=False keeps only program-order paths (a tagging layer, not Strict mode; see view()). Here the writer reaches the issuer only through
    the bar hub, so no source->sink path is left, whatever the fences: the pair is absent."""
    fg = build(f"two_barriers[{placement}]")
    assert pairs(fg, sync=False) == set()


# With one bar.sync at the join, writer -> bar.sync -> issuer branch is a CFG path, i.e. program
# order in the merged CFG (rule: CFG edges are program order; sync=False drops only sync_* edges).
# So the strict view still sees the pair, and the issuer fence after the barrier still covers it.
# NOTE (reported as a plan issue): this means `sync=False` alone does not model MT (H§4.2) for
# SIMT code whose roles share the CFG; P3's Strict mode needs more than dropping sync edges.
PROGRAM_ORDER_JOIN = {"none": True, "writer": False, "issuer_before_barrier": True,
               "issuer_after_barrier": False}


@pytest.mark.parametrize("placement", sorted(PLACEMENTS))
def test_program_order_view_join(placement):
    fg = build(f"join[{placement}]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    assert pairs(fg, sync=False) == ({(st, store)} if PROGRAM_ORDER_JOIN[placement] else set())


# ---- 3. reads vs writes (rule 1; H§3 "which source kinds matter for which sink")

snippet("read_then_tma_store", [LD, "bar.sync 0;", TMA_STORE, "ret;"])
snippet("read_then_tma_load", [LD, "bar.sync 0;", TMA_LOAD, "ret;"])
snippet("write_then_tma_load", [ST, "bar.sync 0;", TMA_LOAD, "ret;"])
snippet("atom_then_tma_store", [ATOM, TMA_STORE, "ret;"])
snippet("generic_store_then_tma_store",
        ["mov.u64 %rd3, buf;", "cvta.shared.u64 %rd4, %rd3;", "st.u32 [%rd4], %r1;", TMA_STORE, "ret;"])


def test_read_against_reading_sink_is_no_conflict():
    fg = build("read_then_tma_store")
    (src,) = fg.sources
    assert src.rw == "r"
    assert pairs(fg) == set()


def test_read_against_tma_load_conflicts():
    fg = build("read_then_tma_load")
    assert pairs(fg) == {(at(fg, OP_LD), at(fg, OP_LOAD))}
    (snk,) = fg.sinks
    assert snk.rw == "w"


def test_write_against_tma_load_conflicts():
    fg = build("write_then_tma_load")
    assert pairs(fg) == {(at(fg, OP_ST), at(fg, OP_LOAD))}


def test_atom_is_a_source():
    fg = build("atom_then_tma_store")
    (src,) = fg.sources
    assert src.rw == "rw"
    assert pairs(fg) == {(at(fg, OP_ATOM), at(fg, OP_STORE))}


def test_generic_store_to_shared_is_a_source():
    fg = build("generic_store_then_tma_store")
    k = at(fg, "st.u32")
    (src,) = fg.sources
    assert src.instr == k and src.generic and not src.maybe
    assert pairs(fg) == {(k, at(fg, OP_STORE))}


# ---- 4. loops and ordering

def loop(fence_at_end="", fence_at_head=""):
    return ["LOOP:", fence_at_head,
            TMA_STORE,
            ST, fence_at_end,
            "add.u32 %r5, %r5, 1;",
            "setp.lt.u32 %p3, %r5, 4;",
            "@%p3 bra LOOP;",
            "ret;"]


snippet("loop[none]", loop())
snippet("loop[end]", loop(fence_at_end=FENCE))
snippet("loop[head]", loop(fence_at_head=FENCE))
snippet("source_after_last_sink", [TMA_STORE, ST, "ret;"])


def test_source_reaches_sink_in_next_iteration():
    fg = build("loop[none]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    assert pairs(fg) == {(st, store)}


@pytest.mark.parametrize("where", ["end", "head"])
def test_fence_in_loop_blocks_back_edge(where):
    assert pairs(build(f"loop[{where}]")) == set()


def test_loop_gap_edges_have_depth():
    fg = build("loop[none]")
    depths = {d["depth"] for u, v, d in fg.g.edges(data=True)
              if d["kind"] == "gap" and v == n_in(at(fg, OP_STORE))}
    assert depths == {1}


def test_source_after_last_sink_has_no_path():
    assert pairs(build("source_after_last_sink")) == set()


# ---- 5. unverified: an unknown call (rule 8)

snippet("unknown_call", [ST, "call.uni ext_fn;", TMA_STORE, "ret;"], prelude=".extern .func ext_fn();")


def test_unknown_call_makes_the_kernel_unverified():
    fg = build("unknown_call")
    assert any(n.kind == "unverified" for n in fg.notes)
    assert fg.unverified
    # a call is not a fence: the pair stays unfenced
    assert (at(fg, OP_ST), at(fg, OP_STORE)) in pairs(fg)


# ---- 6. tcgen05.alloc is a generic write (plan finding 6), sm_100a

def alloc(fence=""):
    return ["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 32;", fence,
            "bar.sync 0;",
            "ld.shared.u32 %r7, [%r2];",        # reads the slot: a read, the MMA only reads
            "mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;", "mov.u32 %r8, 0;",
            TC_MMA,
            "ret;"]


snippet("tmem_alloc[none]", alloc(), target="sm_100a")
snippet("tmem_alloc[fence]", alloc(FENCE), target="sm_100a")


def test_tmem_alloc_is_a_write_source():
    fg = build("tmem_alloc[none]")
    a = at(fg, "tcgen05.alloc")
    (src,) = [s for s in fg.sources if s.instr == a]
    assert src.kind == "tmem_alloc" and src.rw == "w" and src.node == n_out(a)
    # the ld.shared of the slot is a read and the MMA only reads: no pair for it
    assert pairs(fg) == {(a, at(fg, OP_TC_MMA))}


def test_tmem_alloc_fenced():
    assert pairs(build("tmem_alloc[fence]")) == set()


# ---- 7. MMA sinks (rule 2): the sink is in(MMA), the marker is a tag

def wgmma_group(fence_after_marker="", fence_before_marker="", marker=True):
    """TileLang #2634 dense shape (issue2634_dense.sm_90a.ptx 1413-1430):
    wgmma.fence; fence.proxy.async.shared::cta; descriptor arithmetic; wgmma.mma_async."""
    return [ST,
            "bar.sync 0;",
            fence_before_marker,
            "wgmma.fence.sync.aligned;" if marker else "",
            fence_after_marker,
            "add.s32 %r8, %r2, 0;",
            "mov.b64 %rd3, {%r8, %r4};",
            "mov.b64 %rd4, {%r8, %r4};",
            WGMMA,
            "wgmma.commit_group.sync.aligned;",
            "wgmma.wait_group.sync.aligned 0;",
            "ret;"]


snippet("wgmma[dense]", wgmma_group(fence_after_marker=FENCE))
snippet("wgmma[fence_before_marker]", wgmma_group(fence_before_marker=FENCE))
snippet("wgmma[no_fence]", wgmma_group())
snippet("wgmma[unmarked]", wgmma_group(marker=False))
snippet("tcgen05[unmarked]", ["bar.sync 0;", ST, "bar.sync 0;", "mov.u32 %r7, 0;", "mov.u64 %rd3, 0;",
                              "mov.u64 %rd4, 0;", "mov.u32 %r8, 0;", TC_MMA, "ret;"], target="sm_100a")


def test_tilelang_dense_shape_is_not_flagged():
    """A fence between the marker and the MMA blocks (finding 2): the dense kernel is clean."""
    fg = build("wgmma[dense]")
    mma = at(fg, OP_WGMMA)
    (snk,) = [s for s in fg.sinks if s.instr == mma]
    assert snk.node == n_in(mma) and snk.marker == "W1-marked" and snk.kind == "wgmma"
    assert pairs(fg) == set()


def test_fence_before_the_marker_blocks():
    assert pairs(build("wgmma[fence_before_marker]")) == set()


def test_marked_wgmma_without_fence_is_flagged():
    fg = build("wgmma[no_fence]")
    assert pairs(fg) == {(at(fg, OP_ST), at(fg, OP_WGMMA))}


@pytest.mark.parametrize("name,op,tag", [("wgmma[unmarked]", OP_WGMMA, "W1-unmarked"),
                                         ("tcgen05[unmarked]", OP_TC_MMA, "TC1-unmarked")])
def test_unmarked_mma_is_a_tagged_sink(name, op, tag):
    """Finding 3: a missing marker is a tag, not 'unverified'; the MMA is still a sink."""
    fg = build(name)
    mma = at(fg, op)
    (snk,) = [s for s in fg.sinks if s.instr == mma]
    assert snk.marker == tag and snk.node == n_in(mma)
    assert pairs(fg) == {(at(fg, OP_ST), mma)}
    assert not fg.unverified


# ---- 8. view() and the edge attributes

snippet("fence_zoo", [ST,
                      "fence.proxy.async.shared::cta;",
                      "fence.proxy.async.global;",
                      "fence.proxy.async;",
                      "@%p1 fence.proxy.async.shared::cta;",
                      "fence.acq_rel.cta;",
                      "fence.proxy.async.shared::cluster;",
                      TMA_STORE, "ret;"])

COVERS = {0: {"cta"}, 1: {"global"}, 2: {"cta", "cluster", "global"}, 3: {"cta"},
          4: {"cta", "cluster"}}   # nth "fence.proxy.async" -> what it covers; 3 is predicated


# the predicated fence (3) blocks its guarded-run arm (step 9); the skip edge keeps the pair alive
@pytest.mark.parametrize("space,blocking", [("cta", [0, 2, 3, 4]), ("global", [1, 2]),
                                            ("cluster", [2, 4])])
def test_view_removes_exactly_the_blocking_fence_edges(space, blocking):
    fg = build("fence_zoo")
    fences = [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith("fence.proxy.async")]
    removed = {(n_in(fences[i]), n_out(fences[i])) for i in blocking}
    assert set(view(fg, space).edges()) == set(fg.g.edges()) - removed


def test_fence_edges_carry_what_they_cover():
    fg = build("fence_zoo")
    fences = [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith("fence.proxy.async")]
    for i, covers in COVERS.items():
        d = fg.g.edges[n_in(fences[i]), n_out(fences[i])]
        assert d["kind"] == "instr" and not d["cuttable"]
        assert d["fence"] == frozenset(covers)
        assert bool(d.get("predicated")) == (i == 3)
    # fence.acq_rel is not a proxy fence: no `fence` attribute that covers anything
    acq_rel = at(fg, "fence.acq_rel")
    assert not fg.g.edges[n_in(acq_rel), n_out(acq_rel)].get("fence")
    assert set(fences) <= {f.instr for f in fg.fences}


def test_view_sync_false_drops_exactly_the_sync_edges():
    fg = build("two_barriers[none]")
    sync = {(u, v) for u, v, d in fg.g.edges(data=True) if d["kind"] in ("sync_rel", "sync_acq")}
    assert sync
    assert set(view(fg, sync=False).edges()) == set(fg.g.edges()) - sync


# A kernel with a critical edge, a non-spin loop, a spin loop, a barrier and a wgmma group.
snippet("kitchen_sink", ["@%p1 bra SKIP;",                       # critical: SKIP has 2 preds
                         ST,
                         "SKIP:",
                         "bar.sync 0;",
                         "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];",
                         "WAIT:",
                         "mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], %r5;",
                         "@!%p3 bra WAIT;",
                         "LOOP:",
                         TMA_STORE,
                         ST,
                         "add.u32 %r5, %r5, 1;",
                         "setp.lt.u32 %p4, %r5, 4;",
                         "@%p4 bra LOOP;",
                         "mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;",
                         "wgmma.fence.sync.aligned;",
                         FENCE,
                         "add.s32 %r8, %r2, 0;",
                         WGMMA,
                         "add.s32 %r8, %r8, 1;",
                         "wgmma.commit_group.sync.aligned;",
                         "add.s32 %r8, %r8, 1;",
                         "wgmma.wait_group.sync.aligned 0;",
                         "ret;"])

KINDS = {"gap", "cfg", "instr", "sync_rel", "sync_acq", "arm", "skip"}


def test_every_edge_has_kind_cuttable_and_guard():
    fg = build("kitchen_sink")
    for u, v, d in fg.g.edges(data=True):
        assert d["kind"] in KINDS, (u, v, d)
        assert isinstance(d["cuttable"], bool), (u, v, d)
        assert "guard" in d and d["guard"] is None, (u, v, d)    # None until step 9
        if d["kind"] == "gap":
            assert d["cuttable"] == (not d.get("forbidden")), (u, v, d)
            assert {"block", "depth", "prev_stmt", "next_stmt"} <= d.keys(), (u, v, d)
        if d["kind"] in ("instr", "sync_rel", "sync_acq"):
            assert not d["cuttable"], (u, v, d)
        if d["kind"] in ("sync_rel", "sync_acq"):
            assert {"hub", "cluster", "relaxed"} <= d.keys(), (u, v, d)
        if d.get("forbidden"):
            assert d["forbidden"] in ("spin", "mma_group") and not d["cuttable"], (u, v, d)


def test_cfg_edges_cuttable_only_when_critical():
    fg = build("kitchen_sink")
    cfg_edges = [(u, v, d) for u, v, d in fg.g.edges(data=True) if d["kind"] == "cfg"]
    assert ("ENTRY", ("bin", 0)) in {(u, v) for u, v, _ in cfg_edges}
    for u, v, d in cfg_edges:
        on_critical = u[0] == "edge" if isinstance(u, tuple) else False
        on_critical |= v[0] == "edge" if isinstance(v, tuple) else False
        if not on_critical:
            assert not d["cuttable"], (u, v, d)
    # @%p1 bra SKIP is critical (two successors into a block with two predecessors)
    assert any(d["cuttable"] for u, v, d in cfg_edges
               if any(isinstance(x, tuple) and x[0] == "edge" for x in (u, v)))


def _blocks(fg, node):
    if isinstance(node, tuple) and node[0] in ("bin", "bout"):
        return {node[1]}
    if isinstance(node, tuple) and node[0] == "edge":
        b, i = node[1], node[2]
        return {b, fg.cfg.blocks[b].succ[i].dst}
    return {None}


def test_spin_loop_edges_are_forbidden():
    fg = build("kitchen_sink")
    spin = {b.id for b in fg.cfg.blocks if b.spin}
    wait = at(fg, "mbarrier.try_wait")
    assert fg.cfg.block_of[wait] in spin
    inside = [(u, v, d) for u, v, d in fg.g.edges(data=True)
              if (d["kind"] == "gap" and d["block"] in spin)
              or (d["kind"] == "cfg" and _blocks(fg, u) | _blocks(fg, v) <= spin)]
    assert inside
    for u, v, d in inside:
        assert not d["cuttable"], (u, v, d)
        if d["kind"] == "gap":
            assert d.get("forbidden") == "spin", (u, v, d)
    # a critical edge is two segments, bout -> edge -> bin; the plan's contract puts the cut site
    # on edge -> bin, so that segment carries the tag and bout -> edge is never cuttable
    back = [(u, v, d) for u, v, d in inside if d["kind"] == "cfg"]
    assert any(d.get("forbidden") == "spin" for u, v, d in back if u[0] == "edge")
    assert all(not d["cuttable"] for u, v, d in fg.g.edges(data=True) if v[0] == "edge")
    # the non-spin loop (it has a store and a sink) is cuttable
    store = at(fg, OP_STORE)
    assert fg.cfg.block_of[store] not in spin
    assert all(d["cuttable"] for u, v, d in fg.g.in_edges(n_in(store), data=True) if d["kind"] == "gap")


def test_mma_group_gap_is_forbidden():
    """Rule 2: no new fence between the marker and wgmma.commit_group; the existing fence there
    keeps its (uncuttable) instr edge and still blocks."""
    fg = build("kitchen_sink")
    marker, commit = at(fg, "wgmma.fence"), at(fg, "wgmma.commit_group")
    gaps = {(u, v): d for u, v, d in fg.g.edges(data=True) if d["kind"] == "gap"}
    inside = {e: d for e, d in gaps.items() if e[0][0] == "out" and marker <= e[0][1] < commit}
    assert len(inside) >= 3      # marker -> fence -> mma -> commit
    for e, d in inside.items():
        assert d.get("forbidden") == "mma_group" and not d["cuttable"], (e, d)
    before = [d for (u, v), d in gaps.items() if v == n_in(marker)]
    after = [d for (u, v), d in gaps.items() if u == n_out(commit)]
    assert before and after
    assert all(d.get("forbidden") != "mma_group" for d in before + after)


def test_fingerprint_is_stable_and_sees_a_fence():
    a, b = build("same_thread[none]"), build("same_thread[none]")
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(build("same_thread[shared_cta]"))


# ---- every kernel above assembles

needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not found")


# ---- review fixes (Fable 5.2 review of the P2 slice, 2026-12-03)

# S1: a .gpu release/acquire is remote-capable but also CTA-local: the pair is found in the full
# graph, and cluster=False is only a layer (the pair is then tagged 'via-remote-capable').
snippet("mem_gpu_handoff", [ST, "st.release.gpu.shared.u32 [%r3], 1;",
                            "ld.acquire.gpu.shared.u32 %r6, [%r3];", TMA_STORE, "ret;"])


def test_wide_scope_hand_off_is_a_finding_in_the_full_graph():
    fg = build("mem_gpu_handoff")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    assert (st, store) in pairs(fg)
    rel = at(fg, "st.release")
    assert fg.g.edges[n_out(rel), ("hub", "mem")]["cluster"] is True


# S3: a cp.async signalled on an mbarrier that nobody waits on gets a note, not silence.
snippet("cpasync_mbar_no_wait", ["cp.async.ca.shared.global [%r2], [%rd1], 4;",
                                 "cp.async.mbarrier.arrive.shared.b64 [%r3];",
                                 "bar.sync 0;", TMA_STORE, "ret;"])


def test_cpasync_mbar_without_wait_is_noted():
    fg = build("cpasync_mbar_no_wait")
    arrive = at(fg, "cp.async.mbarrier.arrive")
    assert any(n.kind == "cpasync-unobserved" and n.instr == arrive for n in fg.notes)


# Two consecutive spin loops: the critical edge between them is cuttable (not inside either loop).
snippet("two_spins", ["mbarrier.arrive.shared.b64 %rd5, [%r3];",
                      "WAIT_A:",
                      "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;",
                      "@!%p3 bra WAIT_A;",
                      "WAIT_B:",
                      "mbarrier.try_wait.parity.shared.b64 %p4, [%r3], 1;",
                      "@!%p4 bra WAIT_B;",
                      ST, TMA_STORE, "ret;"])


def test_edge_between_two_spin_loops_is_cuttable():
    fg = build("two_spins")
    spin = set(fg.cfg.spin_blocks())
    a, b = sorted(spin)
    between = [d for u, v, d in fg.g.edges(data=True)
               if u[0] == "edge" and u[1] == a and v == ("bin", b)]
    assert between and all(d["cuttable"] and d["forbidden"] is None for d in between)
    back = [d for u, v, d in fg.g.edges(data=True) if u[0] == "edge" and v[0] == "bin"
            and u[1] in spin and v[1] == u[1]]
    assert back and all(d["forbidden"] == "spin" for d in back)


# S6: a barrier id register rewritten by bar.red is not a constant; both barriers join every hub.
snippet("bar_red_rewrites_id", ["mov.u32 %r9, 2;", "setp.eq.u32 %p3, %r9, 2;",
                                ST, "bar.red.popc.u32 %r9, 1, %p3;", "bar.sync %r9;",
                                TMA_STORE, "ret;"])


def test_register_written_by_bar_red_does_not_fold():
    fg = build("bar_red_rewrites_id")
    sync = at(fg, "bar.sync")
    assert fg.classified.bar_ids[sync] is None
    assert fg.g.has_edge(("hub", "bar", "?"), n_out(sync))


# ---- guarded runs (P2 step 9): a predicated fence covers the events of its own run only

GUARDED = {
    "same_pred":     (["@%p1 fence.proxy.async.shared::cta;", "@%p1 " + TMA_STORE], False),
    "sink_unpred":   (["@%p1 fence.proxy.async.shared::cta;", TMA_STORE], True),
    "other_pol":     (["@%p1 fence.proxy.async.shared::cta;", "@!%p1 " + TMA_STORE], True),
    "redefined":     (["@%p1 fence.proxy.async.shared::cta;", "setp.ne.u32 %p1, %r1, 3;",
                       "@%p1 " + TMA_STORE], True),
    "nonevent_kept": (["@%p1 fence.proxy.async.shared::cta;", "add.u32 %r6, %r1, 1;",
                       "@%p1 " + TMA_STORE], False),
    "unpred_event":  (["@%p1 fence.proxy.async.shared::cta;", "bar.sync 1;", "@%p1 " + TMA_STORE], True),
}
for _name, (_lines, _) in GUARDED.items():
    snippet(f"guarded[{_name}]", [ST] + _lines + ["ret;"])


@pytest.mark.parametrize("name", sorted(GUARDED))
def test_guarded_run_credits_a_predicated_fence_only_on_its_arm(name):
    fg = build(f"guarded[{name}]")
    st, store = at(fg, OP_ST), at(fg, "cp.async.bulk.global")
    assert ((st, store) in pairs(fg)) == GUARDED[name][1]


def test_guarded_run_shape():
    fg = build("guarded[same_pred]")
    fence, store = at(fg, "fence.proxy.async"), at(fg, "cp.async.bulk.global")
    skip = fg.g.edges[("rin", fence), ("rout", store)]
    assert skip["kind"] == "skip" and not skip["cuttable"] and skip["guard"] == ("%p1", False)
    arms = [(u, v, d) for u, v, d in fg.g.edges(data=True) if d["kind"] == "arm"]
    assert {(u, v) for u, v, _ in arms} == {(("rin", fence), n_in(fence)), (n_out(fence), n_in(store)),
                                           (n_out(store), ("rout", store))}
    assert all(d["cuttable"] and d["guard"] == ("%p1", False) for *_, d in arms)


# Triton's warp-specialized MMA issue: four predicated MMAs and a predicated commit form one run
snippet("guarded_triton", ["mov.u32 %r7, 0;", "mov.u32 %r8, 0;", "mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;",
                           ST, "@%p1 fence.proxy.async.shared::cta;"]
        + ["@%p1 " + TC_MMA] * 4
        + ["@%p1 tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r3];", "ret;"],
        target="sm_100a")


def test_guarded_run_covers_triton_mma_group():
    fg = build("guarded_triton")
    runs = [d for *_, d in fg.g.edges(data=True) if d["kind"] == "skip"]
    assert len(runs) == 1
    assert pairs(fg) == set()


# ---- mbar hubs split by address (P2 step 10): one hub per proven mbarrier object

MBAR2 = "\t.shared .align 8 .b64 bar2;\n"


def writer_and_issuer(arrive_addr_lines):
    """Writer branch: store, arrive on [%r9]. Issuer branch: wait on `bar`, TMA store. Only the
    mbarrier hand-off joins them."""
    return arrive_addr_lines + ["@%p1 bra ISSUE;", ST, "mbarrier.arrive.shared.b64 %rd5, [%r9];", "ret;",
                                "ISSUE:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;",
                                "@!%p3 bra ISSUE;", TMA_STORE, "ret;"]


snippet("mbar_two_objects", writer_and_issuer(["mov.u32 %r9, bar2;"]), prelude=MBAR2)
snippet("mbar_same_object", writer_and_issuer(["mov.u32 %r9, bar;"]))
snippet("mbar_unknown_object", writer_and_issuer(["ld.param.u32 %r9, [k_n];", "add.u32 %r9, %r9, %r3;"]))


def build_split(name):
    mod = parse(SNIPPETS[name])
    return build_graph(mod, mod.functions[0], split_mbar=True)


def test_arrive_on_another_mbarrier_does_not_hand_off():
    fg = build_split("mbar_two_objects")
    hubs = {n for n in fg.g if n[:2] == ("hub", "mbar")}
    assert hubs == {("hub", "mbar", "bar", 0), ("hub", "mbar", "bar2", 0)}
    assert pairs(fg) == set()
    same = build_split("mbar_same_object")
    assert pairs(same) == {(at(same, OP_ST), at(same, OP_STORE))}
    mod = parse(SNIPPETS["mbar_two_objects"])
    one = build_graph(mod, mod.functions[0])
    assert pairs(one) == {(at(one, OP_ST), at(one, OP_STORE))}


def test_unbounded_mbarrier_address_joins_every_mbar_hub():
    fg = build_split("mbar_unknown_object")
    arrive = at(fg, "mbarrier.arrive")
    assert {v for v in fg.g.successors(n_out(arrive)) if v[0] == "hub"} == {
        ("hub", "mbar", "bar", 0), ("hub", "mbar", "?")}
    assert pairs(fg) == {(at(fg, OP_ST), at(fg, OP_STORE))}
    assert fg.addresses is not None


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

