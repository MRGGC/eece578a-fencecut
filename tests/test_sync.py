"""Synchronization model (P2 step 3): hub keys, hub wiring in the graph, non-bulk cp.async
completions and MMA markers (`personal/p2-plan.md`, modelling rules 2-5; H§n is the CPSC 521
handoff).

Written before the implementation, from the rules only, as an independent check. Every kernel
here is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble).
"""
import shutil
import subprocess

import pytest

from fencecut.cfg import build_cfg
from fencecut.classify import Event, classify_function, module_symbols
from fencecut.graph import build_graph, n_hub, n_out, unfenced_pairs
from fencecut.ptx import parse
from fencecut.sync import SyncEnd, cpasync_completions, hub_keys, mma_markers

# ---- hub_keys on hand-made events (rule 4)


def hubs(ends):
    return {e.hub for e in ends}


def test_no_sync_no_ends():
    assert hub_keys(Event(src_w=True), None, {0}) == ([], [])


def test_bar_sync_releases_and_acquires_its_own_id():
    rel, acq = hub_keys(Event(rel=True, acq=True, sync="bar", bar_id="1"), 1, {1, 2})
    assert rel == [SyncEnd(("bar", 1), False, False)]
    assert acq == [SyncEnd(("bar", 1), False, False)]


def test_different_constant_ids_are_different_hubs():
    e = Event(rel=True, acq=True, sync="bar", bar_id="1")
    assert hubs(hub_keys(e, 1, {1, 2})[0]) != hubs(hub_keys(e, 2, {1, 2})[0])


def test_unknown_bar_id_joins_every_bar_hub():
    rel, acq = hub_keys(Event(rel=True, acq=True, sync="bar", bar_id="%r9"), None, {0, 1, 2})
    # every constant-id hub; an extra hub shared by unknown ids (needed when there are no
    # constant ids) only adds paths, which is safe (H§4.4)
    assert {("bar", 0), ("bar", 1), ("bar", 2)} <= hubs(rel)
    assert hubs(rel) == hubs(acq) and all(h[0] == "bar" for h in hubs(rel))


def test_bar_arrive_only_releases():
    rel, acq = hub_keys(Event(rel=True, sync="bar", bar_id="3"), 3, {3})
    assert hubs(rel) == {("bar", 3)} and acq == []


def test_mbarrier_arrive_and_wait():
    rel, acq = hub_keys(Event(rel=True, sync="mbar"), None, set())
    assert rel == [SyncEnd(("mbar",), False, False)] and acq == []
    rel, acq = hub_keys(Event(acq=True, sync="mbar"), None, set())
    assert rel == [] and acq == [SyncEnd(("mbar",), False, False)]


def test_release_store_and_acquire_load_use_the_mem_hub():
    assert hubs(hub_keys(Event(rel=True, sync="mem"), None, set())[0]) == {("mem",)}
    assert hubs(hub_keys(Event(acq=True, sync="mem"), None, set())[1]) == {("mem",)}
    rel, acq = hub_keys(Event(rel=True, acq=True, sync="mem"), None, set())   # fence.acq_rel, membar
    assert hubs(rel) == hubs(acq) == {("mem",)}


def test_cluster_barrier():
    rel, acq = hub_keys(Event(rel=True, sync="cbar", sync_cluster=True), None, set())
    assert rel == [SyncEnd(("cbar",), True, False)] and acq == []
    rel, acq = hub_keys(Event(acq=True, sync="cbar", sync_cluster=True), None, set())
    assert rel == [] and hubs(acq) == {("cbar",)}


def test_warp_sync():
    rel, acq = hub_keys(Event(rel=True, acq=True, sync="warp"), None, set())
    assert hubs(rel) == hubs(acq) == {("warp",)}


def test_remote_arrive_is_cluster_tagged():
    rel, _ = hub_keys(Event(rel=True, sync="mbar", sync_cluster=True), None, set())
    assert rel == [SyncEnd(("mbar",), True, False)]


@pytest.mark.parametrize("event", [
    Event(rel=True, sync="mbar", sync_relaxed=True),                   # mbarrier.arrive.relaxed
    Event(rel=True, sync="mbar", cpasync_mbar=True, not_release_by_text=True),   # SyncEnd docstring
])
def test_weak_releases_are_kept_and_flagged_relaxed(event):
    """Rule 4 / H§4.4: kept as edges (safe for the cut), flagged relaxed."""
    rel, _ = hub_keys(event, None, set())
    assert hubs(rel) == {("mbar",)} and all(e.relaxed for e in rel)


def test_unknown_call_joins_every_hub_both_ways():
    rel, acq = hub_keys(Event(rel=True, acq=True, sync="call", unmodelled="call f"), None, {0, 1})
    want = {("bar", 0), ("bar", 1), ("mbar",), ("mem",), ("cbar",), ("warp",)}
    assert want <= hubs(rel) and want <= hubs(acq)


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


def snippet(name, lines, target="sm_90a"):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    SNIPPETS[name] = (f".version 9.5\n.target {target}\n.address_size 64\n\n"
                      f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n"
                      f"\t.param .u32 k_n\n)\n{{\n{HEAD}{body}}}\n")
    return SNIPPETS[name]


def build(name):
    mod = parse(SNIPPETS[name])
    return build_graph(mod, mod.functions[0])


def analyse(name):
    """Classified + CFG, for the step-3 functions that take (cfg, classified)."""
    mod = parse(SNIPPETS[name])
    func = mod.functions[0]
    c = classify_function(mod, func, module_symbols(mod))
    return c, build_cfg(func, c.instrs, c.events)


def at(instrs, op, nth=0):
    return [k for k, s in enumerate(instrs) if s.op.startswith(op)][nth]


def mbar_hub(fg):
    """The one mbar hub of a snippet: ("hub", "mbar", "bar", 0) once the hub is split by address."""
    (hub,) = {n for n in fg.g if isinstance(n, tuple) and n[:2] == ("hub", "mbar")}
    return hub


def fg_at(fg, op, nth=0):
    return at(fg.classified.instrs, op, nth)


def pairs(fg, **kw):
    return set(unfenced_pairs(fg, **kw))


ST = "st.shared.u32 [%r2], %r1;"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
FENCE = "fence.proxy.async.shared::cta;"
CP_ASYNC = "cp.async.ca.shared.global [%r2], [%rd1], 16;"
OP_ST, OP_STORE = "st.shared", "cp.async.bulk.global.shared::cta"


def wait_loop(label="WAIT", pred="%p3"):
    return [f"{label}:", f"mbarrier.try_wait.parity.shared::cta.b64 {pred}, [%r3], %r5;",
            f"@!{pred} bra {label};"]


def hand_off(release, acquire, writer_fence="", issuer_fence=""):
    """Writer (tid != 0) stores then releases; the issuer (tid == 0) acquires then issues a TMA
    store. The two roles share no program-order path, so any pair goes through a hub."""
    return (["@%p1 bra ISSUER;", ST, writer_fence] + release +
            ["bra.uni DONE;", "ISSUER:"] + acquire + [issuer_fence, TMA_STORE, "DONE:", "ret;"])


# ---- bar hubs through build_graph

snippet("bar[same]", hand_off(["bar.sync 1, 64;"], ["bar.sync 1, 64;"]))
snippet("bar[different]", hand_off(["bar.sync 1, 64;"], ["bar.sync 2, 64;"]))
snippet("bar[folded_constant]", hand_off(["bar.sync 1, 64;"], ["mov.u32 %r9, 2;", "bar.sync %r9, 64;"]))
snippet("bar[unknown_issuer]", hand_off(["bar.sync 1, 64;"], ["and.b32 %r9, %r1, 1;", "bar.sync %r9, 64;"]))
snippet("bar[unknown_writer]", hand_off(["and.b32 %r9, %r1, 1;", "bar.sync %r9, 64;"], ["bar.sync 2, 64;"]))
snippet("bar[arrive_then_sync]", hand_off(["bar.arrive 1, 64;"], ["bar.sync 1, 64;"]))
snippet("bar[sync_then_arrive]", hand_off(["bar.sync 1, 64;"], ["bar.arrive 1, 64;"]))

BAR = {"same": True, "different": False, "folded_constant": False, "unknown_issuer": True,
       "unknown_writer": True, "arrive_then_sync": True,
       "sync_then_arrive": False}     # bar.arrive does not acquire: nothing flows into the issuer


@pytest.mark.parametrize("case", sorted(BAR))
def test_bar_hub_wiring(case):
    fg = build(f"bar[{case}]")
    st, store = fg_at(fg, OP_ST), fg_at(fg, OP_STORE)
    assert pairs(fg) == ({(st, store)} if BAR[case] else set())


def test_equal_ids_share_one_hub_node():
    fg = build("bar[same]")
    w, i = fg_at(fg, "bar.sync", 0), fg_at(fg, "bar.sync", 1)
    hub = n_hub("bar", 1)
    for k in (w, i):
        assert fg.g.edges[n_out(k), hub]["kind"] == "sync_rel"
        assert fg.g.edges[hub, n_out(k)]["kind"] == "sync_acq"


def test_different_ids_are_different_hub_nodes():
    fg = build("bar[different]")
    w, i = fg_at(fg, "bar.sync", 0), fg_at(fg, "bar.sync", 1)
    assert fg.g.has_edge(n_out(w), n_hub("bar", 1)) and fg.g.has_edge(n_out(i), n_hub("bar", 2))
    assert not fg.g.has_edge(n_out(w), n_hub("bar", 2))
    assert not fg.g.has_edge(n_hub("bar", 1), n_out(i))


def test_unknown_id_joins_every_bar_hub():
    fg = build("bar[unknown_issuer]")
    i = fg_at(fg, "bar.sync", 1)
    assert fg.g.has_edge(n_hub("bar", 1), n_out(i))


def test_bar_arrive_has_no_acquire_edge():
    fg = build("bar[arrive_then_sync]")
    a = fg_at(fg, "bar.arrive")
    assert fg.g.edges[n_out(a), n_hub("bar", 1)]["kind"] == "sync_rel"
    assert not fg.g.has_edge(n_hub("bar", 1), n_out(a))
    assert a in fg.releases and a not in fg.acquires


# ---- mbar, mem and cbar hubs

ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
RELAXED_ARRIVE = "mbarrier.arrive.relaxed.cluster.shared::cta.b64 _, [%r3];"

snippet("mbar[none]", hand_off([ARRIVE], wait_loop()))
snippet("mbar[issuer_after_wait]", hand_off([ARRIVE], wait_loop(), issuer_fence=FENCE))
snippet("mbar[issuer_before_wait]", hand_off([ARRIVE], [FENCE] + wait_loop()))
snippet("mbar[relaxed]", hand_off([RELAXED_ARRIVE], wait_loop()))
snippet("mem[flag]", hand_off(["st.release.gpu.global.u32 [%rd2], %r1;"],
                              ["ld.acquire.gpu.global.u32 %r6, [%rd2];"]))
snippet("cbar[none]", hand_off(["barrier.cluster.arrive;"], ["barrier.cluster.wait;"]))

MBAR = {"none": True, "issuer_after_wait": False,
        "issuer_before_wait": True}      # H§4.3: a fence before the acquire is on no path (rule 4)


@pytest.mark.parametrize("case", sorted(MBAR))
def test_mbarrier_arrive_to_try_wait(case):
    fg = build(f"mbar[{case}]")
    assert pairs(fg) == ({(fg_at(fg, OP_ST), fg_at(fg, OP_STORE))} if MBAR[case] else set())


def test_mbarrier_hand_off_goes_through_the_mbar_hub():
    fg = build("mbar[none]")
    path = unfenced_pairs(fg)[(fg_at(fg, OP_ST), fg_at(fg, OP_STORE))]
    assert mbar_hub(fg) in path
    assert fg.g.edges[n_out(fg_at(fg, "mbarrier.arrive")), mbar_hub(fg)]["relaxed"] is False


def test_relaxed_arrive_is_kept_as_a_relaxed_edge():
    fg = build("mbar[relaxed]")
    a = fg_at(fg, "mbarrier.arrive")
    d = fg.g.edges[n_out(a), mbar_hub(fg)]
    assert d["kind"] == "sync_rel" and d["relaxed"] is True
    assert pairs(fg) == {(fg_at(fg, OP_ST), fg_at(fg, OP_STORE))}


def test_release_store_to_acquire_load():
    fg = build("mem[flag]")
    path = unfenced_pairs(fg)[(fg_at(fg, OP_ST), fg_at(fg, OP_STORE))]
    assert n_hub("mem") in path
    assert pairs(fg, sync=False) == set()


def test_cluster_barrier_arrive_to_wait():
    fg = build("cbar[none]")
    arrive, wait = fg_at(fg, "barrier.cluster.arrive"), fg_at(fg, "barrier.cluster.wait")
    d = fg.g.edges[n_out(arrive), n_hub("cbar")]
    assert d["kind"] == "sync_rel" and d["cluster"] is True
    assert fg.g.edges[n_hub("cbar"), n_out(wait)]["kind"] == "sync_acq"
    assert pairs(fg) == {(fg_at(fg, OP_ST), fg_at(fg, OP_STORE))}
    # rule 5 (as corrected by the 2026-12-03 review): the pair is a finding; it needs a
    # remote-capable edge, so P3 tags it 'via-remote-capable' (the cluster=False layer misses it)
    assert pairs(fg, cluster=False) == set()


# a mapa remote arrive (gemm_sm100_1sm_c1.sm_100a.ptx:2301-2303) vs an own-address
# tcgen05.commit...shared::cluster (:3488): finding 4, cluster tags from mapa provenance
snippet("cluster_tags", ["mov.u32 %r7, 0;",
                         "{",
                         ".reg .b32 remAddr32;",
                         "mapa.shared::cluster.u32  remAddr32, %r3, %r7;",
                         "mbarrier.arrive.shared::cluster.b64  _, [remAddr32];",
                         "}",
                         "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r3];",
                         "ret;"], target="sm_100a")


def test_mapa_arrive_is_cluster_and_own_address_commit_is_not():
    fg = build("cluster_tags")
    remote, commit = fg_at(fg, "mbarrier.arrive"), fg_at(fg, "tcgen05.commit")
    assert fg.g.edges[n_out(remote), mbar_hub(fg)]["cluster"] is True
    assert fg.g.edges[n_out(commit), mbar_hub(fg)]["cluster"] is False
    assert fg.g.edges[n_out(commit), mbar_hub(fg)]["kind"] == "sync_rel"


# ---- non-bulk cp.async (rule 3, P4-CA)

def wait_form(wait="cp.async.wait_all;", before_wait="", after_wait=""):
    return [CP_ASYNC, "cp.async.commit_group;", before_wait, wait, after_wait,
            "bar.sync 0;", TMA_STORE, "ret;"]


snippet("ca_wait[none]", wait_form())
snippet("ca_wait[before_wait]", wait_form(before_wait=FENCE))
snippet("ca_wait[after_wait]", wait_form(after_wait=FENCE))
snippet("ca_wait[wait_group]", wait_form(wait="cp.async.wait_group 0;"))


@pytest.mark.parametrize("case", ["none", "wait_group"])
def test_cpasync_source_is_at_the_wait(case):
    fg = build(f"ca_wait[{case}]")
    issue, wait = fg_at(fg, "cp.async.ca"), fg_at(fg, "cp.async.wait")
    (src,) = fg.sources
    assert src.kind == "cpasync_wait" and src.instr == wait and src.node == n_out(wait)
    assert src.rw == "w"
    assert issue not in {s.instr for s in fg.sources}       # the issue is never the source
    assert pairs(fg) == {(wait, fg_at(fg, OP_STORE))}


def test_fence_between_cpasync_and_wait_does_not_cover():
    """P4-CA: the fence must follow the completion wait."""
    fg = build("ca_wait[before_wait]")
    assert pairs(fg) == {(fg_at(fg, "cp.async.wait"), fg_at(fg, OP_STORE))}


def test_fence_after_wait_covers():
    assert pairs(build("ca_wait[after_wait]")) == set()


def test_cpasync_completions_wait_form():
    c, cfg = analyse("ca_wait[none]")
    info = cpasync_completions(cfg, c)
    assert info.waits == [at(c.instrs, "cp.async.wait")]
    assert info.mbar_arrives == [] and info.unobserved == []


def mbar_form(producer_fence="", consumer_fence=""):
    """Producer (tid != 0): cp.async, then cp.async.mbarrier.arrive.noinc. Consumer (tid == 0):
    try_wait loop, then a TMA store of the copied buffer (the CUTLASS #3721 / mpa_ca_mbar shape)."""
    return (["@%p1 bra CONSUMER;", CP_ASYNC, producer_fence,
             "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%r3];",
             "bra.uni DONE;", "CONSUMER:"] + wait_loop() +
            [consumer_fence, TMA_STORE, "DONE:", "ret;"])


snippet("ca_mbar[none]", mbar_form())
snippet("ca_mbar[producer]", mbar_form(producer_fence=FENCE))
snippet("ca_mbar[consumer]", mbar_form(consumer_fence=FENCE))


def test_cpasync_mbarrier_source_feeds_the_mbar_hub():
    fg = build("ca_mbar[none]")
    arrive = fg_at(fg, "cp.async.mbarrier.arrive")
    (src,) = fg.sources
    assert src.kind == "cpasync_mbar" and src.instr == arrive and src.node == ("ca_mbar", arrive)
    assert fg.g.edges[("ca_mbar", arrive), mbar_hub(fg)]["kind"] == "sync_rel"
    path = unfenced_pairs(fg)[(arrive, fg_at(fg, OP_STORE))]
    assert path[0] == ("ca_mbar", arrive) and mbar_hub(fg) in path
    assert pairs(fg) == {(arrive, fg_at(fg, OP_STORE))}


def test_producer_fence_before_the_arrive_does_not_cover():
    """The copies land after the producer's fence; only a fence after the consumer's wait counts."""
    fg = build("ca_mbar[producer]")
    assert pairs(fg) == {(fg_at(fg, "cp.async.mbarrier.arrive"), fg_at(fg, OP_STORE))}


def test_consumer_fence_after_the_wait_covers():
    assert pairs(build("ca_mbar[consumer]")) == set()


def test_cpasync_completions_mbarrier_form():
    c, cfg = analyse("ca_mbar[none]")
    info = cpasync_completions(cfg, c)
    assert info.mbar_arrives == [at(c.instrs, "cp.async.mbarrier.arrive")]
    assert info.waits == [] and info.unobserved == []


snippet("ca_unobserved", [CP_ASYNC, "cp.async.commit_group;", "bar.sync 0;", TMA_STORE, "ret;"])


def test_cpasync_with_no_wait_is_unobserved():
    """Rule 3: a race, not a fence problem. With no completion point there is no source."""
    c, cfg = analyse("ca_unobserved")
    info = cpasync_completions(cfg, c)
    assert info.unobserved == [at(c.instrs, "cp.async.ca")] and info.waits == []
    fg = build("ca_unobserved")
    notes = [n for n in fg.notes if n.kind == "cpasync-unobserved"]
    assert notes and all(n.instr in (None, fg_at(fg, "cp.async.ca")) for n in notes)
    assert pairs(fg) == set()


def test_observed_cpasync_has_no_unobserved_note():
    for name in ("ca_wait[none]", "ca_mbar[none]"):
        assert not [n for n in build(name).notes if n.kind == "cpasync-unobserved"], name


# ---- MMA markers (rule 2)

WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
TC_MMA = "tcgen05.mma.cta_group::1.kind::f16 [%r7], %rd3, %rd4, %r8, %p2;"
DESCS = ["mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;", "mov.u32 %r7, 0;", "mov.u32 %r8, 0;"]

snippet("mma[wgmma_dense]", DESCS + ["wgmma.fence.sync.aligned;", FENCE, "add.s32 %r8, %r2, 0;",
                                     WGMMA, WGMMA, "wgmma.commit_group.sync.aligned;",
                                     "wgmma.wait_group.sync.aligned 0;", "ret;"])
snippet("mma[wgmma_some_path]", DESCS + ["@%p1 bra SKIP;", "wgmma.fence.sync.aligned;", "SKIP:",
                                         WGMMA, "wgmma.commit_group.sync.aligned;",
                                         "wgmma.wait_group.sync.aligned 0;", "ret;"])
snippet("mma[tcgen05_unmarked]", DESCS + ["bar.sync 0;", TC_MMA, "ret;"], target="sm_100a")
snippet("mma[tcgen05_marked]", DESCS + ["bar.sync 0;", "tcgen05.fence::after_thread_sync;", TC_MMA,
                                        "ret;"], target="sm_100a")


def test_marked_wgmma_group():
    c, cfg = analyse("mma[wgmma_dense]")
    info = mma_markers(cfg, c)
    marker, commit = at(c.instrs, "wgmma.fence"), at(c.instrs, "wgmma.commit_group")
    mmas = [at(c.instrs, "wgmma.mma_async", 0), at(c.instrs, "wgmma.mma_async", 1)]
    assert set(info) == set(mmas)
    for m in mmas:
        assert info[m].mma == m and info[m].tag == "W1-marked"
        assert info[m].markers == [marker]
        assert info[m].forbidden == [(marker, commit)]


def test_wgmma_marked_on_only_some_paths_is_unmarked():
    c, cfg = analyse("mma[wgmma_some_path]")
    (info,) = mma_markers(cfg, c).values()
    assert info.tag == "W1-unmarked" and info.forbidden == []


def test_unmarked_tcgen05_mma():
    c, cfg = analyse("mma[tcgen05_unmarked]")
    (info,) = mma_markers(cfg, c).values()
    assert info.mma == at(c.instrs, "tcgen05.mma")
    assert info.tag == "TC1-unmarked" and info.markers == [] and info.forbidden == []


def test_marked_tcgen05_mma():
    c, cfg = analyse("mma[tcgen05_marked]")
    (info,) = mma_markers(cfg, c).values()
    assert info.tag == "TC1-marked" and info.markers == [at(c.instrs, "tcgen05.fence::after")]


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
