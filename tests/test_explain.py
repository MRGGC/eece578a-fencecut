"""Fence classes, alt-route-fenced, reg-consumed and triage hints (P3 step 4, `personal/p3-plan.md`
D5, D6, D7; the memory model is the CPSC 521 handoff, cited H§n).

Every kernel here is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble).
The real-PTX gates (Figure 2, litmus) skip when corpus/out is missing.
"""
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

from fencecut import check, explain
from fencecut.check import Finding
from fencecut.graph import build_graph, n_in, n_out, unfenced_pairs
from fencecut.ptx import parse, parse_file
from fencecut.reach import Views, reach

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "corpus/out/synthetic"
LITMUS = ROOT / "corpus/out/litmus"

# ---- kernels (the helper of tests/test_graph.py)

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


def build(name):
    mod = parse(SNIPPETS[name])
    return build_graph(mod, mod.functions[0])


def at(fg, op, nth=0):
    """Index (into fg.classified.instrs) of the nth instruction whose opcode starts with `op`."""
    return [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith(op)][nth]


def classes(fg):
    """[(fence instr, class, reason)] in fg.fences order."""
    return [(i.instr, i.cls, i.reason) for i in explain.fence_classes(fg)]


def source(fg, k):
    return next(s for s in fg.sources if s.instr == k)


def sink(fg, k):
    return next(t for t in fg.sinks if t.instr == k)


ST = "st.shared.u32 [%r2], %r1;"
ST2 = "st.shared.u32 [%r2+4], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
FENCE = "fence.proxy.async.shared::cta;"
FENCE_GLOBAL = "fence.proxy.async.global;"
ONE_WAY = "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;"
ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], %r5;", "@!%p3 bra WAIT;"]
LOOP_TAIL = ["add.u32 %r5, %r5, 1;", "setp.lt.u32 %p4, %r5, 4;"]

OP_ST, OP_LD, FENCE_OP = "st.shared", "ld.shared", "fence.proxy"
OP_STORE = "cp.async.bulk.global.shared::cta"
OP_LOAD = "cp.async.bulk.shared::cluster.global"


# ---- D5: fence classes

def two_barriers(fi_pre="", fi_post=""):
    """Writer and issuer on disjoint paths, each with its own bar.sync 0 (joined only by the hub)."""
    return ["@%p1 bra ISSUER;", ST, "bar.sync 0;", "bra.uni DONE;",
            "ISSUER:", fi_pre, "bar.sync 0;", fi_post, TMA_STORE,
            "DONE:", "ret;"]


snippet("fence_after_acquire", two_barriers(fi_post=FENCE))
snippet("fence_before_acquire", two_barriers(fi_pre=FENCE))


def test_fence_after_the_acquire_is_needed():
    fg = build("fence_after_acquire")
    assert classes(fg) == [(at(fg, FENCE_OP), "needed", "")]


def test_fence_before_the_acquire_is_unexplained():
    """The issuer's fence sits before its bar.sync, and the writer runs on the other branch: no
    source reaches in(F) even in G (H§4.3: a fence before the acquire is not on the leg), so the
    fence is on no source -> sink path: 'unexplained', not 'shadowed'."""
    fg = build("fence_before_acquire")
    assert classes(fg) == [(at(fg, FENCE_OP), "unexplained", "no source before")]
    assert set(unfenced_pairs(fg)) == {(at(fg, OP_ST), at(fg, OP_STORE))}


# In a loop with the roles inside it (one thread may take either branch in the next iteration),
# the previous iteration's store reaches the issuer's fence: D5 is the plain s ~> F ~> t test, so
# the same placement is 'needed' there (the docstring's note).
snippet("fence_before_acquire_loop", ["LOOP:", "@%p1 bra ISSUER;", ST, "bar.sync 0;", "bra.uni NEXT;",
                                      "ISSUER:", FENCE, "bar.sync 0;", TMA_STORE,
                                      "NEXT:", *LOOP_TAIL, "@%p4 bra LOOP;", "ret;"])


def test_fence_before_the_acquire_in_a_shared_loop_is_needed():
    fg = build("fence_before_acquire_loop")
    assert classes(fg) == [(at(fg, FENCE_OP), "needed", "")]


# P4-CA: a non-bulk cp.async source sits at its completion wait, so a fence between the copy and
# its wait fences nothing.
CP_ASYNC = ["cp.async.ca.shared.global [%r2], [%rd1], 4;", "cp.async.commit_group;"]
snippet("cpasync_fence_before_wait", [*CP_ASYNC, FENCE, "cp.async.wait_all;", TMA_STORE, "ret;"])
snippet("cpasync_fence_after_wait", [*CP_ASYNC, "cp.async.wait_all;", FENCE, TMA_STORE, "ret;"])


def test_cpasync_fence_before_its_wait_is_not_needed():
    fg = build("cpasync_fence_before_wait")
    wait, store = at(fg, "cp.async.wait_all"), at(fg, OP_STORE)
    assert classes(fg) == [(at(fg, FENCE_OP), "unexplained", "no source before")]
    assert set(unfenced_pairs(fg)) == {(wait, store)}


def test_cpasync_fence_after_its_wait_is_needed():
    fg = build("cpasync_fence_after_wait")
    assert classes(fg) == [(at(fg, FENCE_OP), "needed", "")]
    assert unfenced_pairs(fg) == {}


# Two fences on one route: each alone is redundant given the other, so BOTH are 'shadowed' (the
# definition is per fence, with every other fence blocking). With a store between them the
# second fence carries that store: earlier 'shadowed', later 'needed'.
snippet("two_fences_one_route", [ST, FENCE, FENCE, TMA_STORE, "ret;"])
snippet("two_fences_staggered", [ST, FENCE, ST2, FENCE, TMA_STORE, "ret;"])


def test_two_fences_on_one_route_are_both_shadowed():
    fg = build("two_fences_one_route")
    f1, f2 = at(fg, FENCE_OP), at(fg, FENCE_OP, 1)
    assert classes(fg) == [(f1, "shadowed", ""), (f2, "shadowed", "")]


def test_staggered_fences_earlier_shadowed_later_needed():
    fg = build("two_fences_staggered")
    f1, f2 = at(fg, FENCE_OP), at(fg, FENCE_OP, 1)
    assert classes(fg) == [(f1, "shadowed", ""), (f2, "needed", "")]


# The setup idiom: thread 0 initialises the mbarrier and fences, before any shared-memory write.
snippet("fence_after_mbarrier_init", ["@!%p1 bra SETUP_DONE;", "mbarrier.init.shared::cta.b64 [%r3], 1;",
                                      FENCE, "SETUP_DONE:", "bar.sync 0;",
                                      "@!%p1 bra DONE;", TMA_LOAD, *WAIT, LD, "DONE:", "ret;"])


def test_fence_after_mbarrier_init_is_unexplained():
    fg = build("fence_after_mbarrier_init")
    assert classes(fg) == [(at(fg, FENCE_OP), "unexplained", "mbarrier.init neighbour")]


snippet("fence_after_bulk_wait", [ST, TMA_STORE, "cp.async.bulk.commit_group;",
                                  "cp.async.bulk.wait_group.read 0;", FENCE, "ret;"])


def test_fence_after_bulk_wait_reason():
    """A post-wait_group.read epilogue fence with no sink after it: unexplained, 'after bulk_wait'
    (the store before it is a source, but the wait sits between them)."""
    fg = build("fence_after_bulk_wait")
    assert classes(fg) == [(at(fg, FENCE_OP), "unexplained", "after bulk_wait")]


snippet("global_fence", [ST, FENCE_GLOBAL, TMA_STORE, "ret;"])
snippet("one_way_fence", [ST, ONE_WAY, TMA_STORE, "ret;"])


def test_global_fence_is_not_cta():
    fg = build("global_fence")
    assert classes(fg) == [(at(fg, FENCE_OP), "not-cta", "")]


def test_one_way_fence_is_one_way():
    fg = build("one_way_fence")
    assert classes(fg) == [(at(fg, FENCE_OP), "one-way", "")]


def test_fence_classes_shares_views():
    fg = build("two_fences_staggered")
    views = Views(fg.g)
    assert explain.fence_classes(fg, views) == explain.fence_classes(fg)


# ---- D6: alt-route-fenced

# mpa_relay/pf_l: writers, relay and issuer all join bar.sync 2; the relay fences, then a second
# barrier (bar.sync 3) joins relay and issuer. The route writer -> bar 2 -> issuer skips the
# relay's fence (every-path finding), the route writer -> bar 2 -> relay -> fence -> bar 3 ->
# issuer is fenced.
snippet("relay", ["@%p1 bra ISSUER;", "@!%p2 bra RELAY;",
                  ST, "bar.sync 2;", "bra.uni DONE;",
                  "RELAY:", "bar.sync 2;", FENCE, "bar.sync 3;", "bra.uni DONE;",
                  "ISSUER:", "bar.sync 2;", "bar.sync 3;", TMA_STORE,
                  "DONE:", "ret;"])

# mpa/pf_ib: the issuer fences before its barrier, every role in its own loop. The plain
# s ~> F ~> t test fires (the store of iteration i reaches the fence of iteration i+1, then the
# issue), but the first instance of the issue comes before that fence: not alt-route-fenced.
snippet("pf_ib_loop", ["@%p1 bra ISSUER;",
                       "WLOOP:", ST, "bar.sync 0;", *LOOP_TAIL, "@%p4 bra WLOOP;", "bra.uni DONE;",
                       "ISSUER:", "ILOOP:", FENCE, "bar.sync 0;", TMA_STORE, *LOOP_TAIL, "@%p4 bra ILOOP;",
                       "DONE:", "ret;"])

# A control-flow alternative: the writer fences on one arm of an if/else only. Every s -> t route
# through the fenced arm passes the fence, so the first-instance rule fires; the two arms are
# different executions (D6), which is why the tag is a display hint and never a pass.
snippet("if_else_one_arm", [ST, "@%p2 bra SKIPF;", FENCE, "SKIPF:", TMA_STORE, "ret;"])


# The writer fences at the top of its loop, before the store: the fence of iteration i+1 follows
# the store of iteration i, but every route from it to the issue passes the next store instance
# (s's instr edge), so the first instance of the store is not fenced: not alt-route-fenced.
snippet("fence_before_source_loop", ["@%p1 bra ISSUER;",
                                     "WLOOP:", FENCE, ST, "bar.sync 0;", *LOOP_TAIL, "@%p4 bra WLOOP;",
                                     "bra.uni DONE;",
                                     "ISSUER:", "bar.sync 0;", TMA_STORE, "DONE:", "ret;"])


def pair(fg):
    (s, t), = unfenced_pairs(fg)
    return source(fg, s), sink(fg, t)


def test_relay_is_alt_route_fenced():
    fg = build("relay")
    s, t = pair(fg)
    assert explain.alt_route_fenced(fg, s, t) == at(fg, FENCE_OP)


def test_pf_ib_is_not_alt_route_fenced():
    fg = build("pf_ib_loop")
    s, t = pair(fg)
    k = at(fg, FENCE_OP)
    g = Views(fg.g)
    # the plain test is vacuous in this loop ...
    assert n_in(k) in reach(g.succ("G"), [s.node]) and t.node in reach(g.succ("G"), [n_out(k)])
    # ... the first-instance rule is not
    assert explain.alt_route_fenced(fg, s, t) is None


def test_fence_before_the_source_in_its_loop_is_not_alt_route_fenced():
    fg = build("fence_before_source_loop")
    s, t = pair(fg)
    assert explain.alt_route_fenced(fg, s, t) is None


def test_control_flow_alternative_is_alt_route_fenced():
    fg = build("if_else_one_arm")
    s, t = pair(fg)
    assert explain.alt_route_fenced(fg, s, t) == at(fg, FENCE_OP)


def test_no_fence_no_alt_route():
    fg = build("fence_before_acquire")      # the fence is on no route from the writer
    s, t = pair(fg)
    assert explain.alt_route_fenced(fg, s, t) is None


def relaxed_findings(fg):
    return check.relaxed_findings(fg, address=False)


def test_annotate_tags_alt_route_and_respects_max_pairs():
    fg = build("relay")
    fs = relaxed_findings(fg)
    explain.annotate(fg, fs)
    assert all("alt-route-fenced" in f.tags for f in fs) and fs
    fs = relaxed_findings(fg)
    notes = list(fg.notes)
    explain.annotate(fg, fs, max_pairs=0)
    assert not any("alt-route-fenced" in f.tags for f in fs)
    assert fg.notes == notes and all(f.triage for f in fs)


def test_annotate_does_not_tag_pf_ib():
    fg = build("pf_ib_loop")
    fs = relaxed_findings(fg)
    explain.annotate(fg, fs)
    assert fs and not any("alt-route-fenced" in f.tags for f in fs)


# ---- D7: reg-consumed

def handoff_reader(reader):
    """A reader branch hands off through an mbarrier arrive to the issuer of a TMA load that
    overwrites buf (r->async-w)."""
    return ["@%p1 bra ISSUER;", *reader, "bra.uni DONE;",
            "ISSUER:", *WAIT, TMA_LOAD, "DONE:", "ret;"]


ADD = "add.u32 %r7, %r6, 1;"
LD_V2 = "ld.shared.v2.u32 {%r6, %r7}, [%r2];"
snippet("reg_consumed", handoff_reader([LD, ADD, ARRIVE]))
snippet("reg_pending", handoff_reader([LD, ARRIVE, ADD]))
snippet("reg_predicated_use", handoff_reader([LD, "@%p2 " + ADD, ARRIVE]))
snippet("reg_redefined", handoff_reader([LD, "mov.u32 %r6, 7;", ARRIVE]))
snippet("reg_vector_one_used", handoff_reader([LD_V2, "add.u32 %r8, %r7, 1;", ARRIVE]))
snippet("reg_vector_unused", handoff_reader([LD_V2, ARRIVE, "add.u32 %r8, %r7, 1;"]))
snippet("reg_arrive_uses_it", handoff_reader(["ld.shared.u32 %r3, [%r2];", ARRIVE]))
# the load at the bottom of a loop is pending at the next iteration's arrive (back edge)
snippet("reg_loop", handoff_reader(["RLOOP:", ARRIVE, ADD, LD, *LOOP_TAIL, "@%p4 bra RLOOP;"]))

REG_CASES = {"reg_consumed": True, "reg_pending": False, "reg_predicated_use": True,
             "reg_redefined": True, "reg_vector_one_used": True, "reg_vector_unused": False,
             "reg_arrive_uses_it": True, "reg_loop": False}


@pytest.mark.parametrize("name", sorted(REG_CASES))
def test_reg_consumed_at_the_arrive(name):
    fg = build(name)
    ld, arrive, load = at(fg, OP_LD), at(fg, "mbarrier.arrive"), at(fg, OP_LOAD)
    pending = explain.reg_consumed(fg)
    assert set(pending) == set(fg.releases) | {load}
    assert (ld not in pending[arrive]) == REG_CASES[name]
    fs = relaxed_findings(fg)
    assert [f.sources for f in fs] == [[ld]]
    explain.annotate(fg, fs)
    (f,) = fs
    assert ("reg-consumed" in f.tags) == REG_CASES[name]
    assert f.triage == ("model-only" if REG_CASES[name] else "hardware-window?")


def test_write_findings_are_never_reg_consumed():
    fg = build("fence_before_acquire")
    fs = relaxed_findings(fg)
    explain.annotate(fg, fs)
    assert fs and not any("reg-consumed" in f.tags for f in fs)


# ---- D7: triage hints

def hand(**kw):
    base = dict(reading="relaxed", kind="pair", target=0, cls="w->async-r", layer="sync", sources=[])
    return Finding(**{**base, **kw})


def test_triage_order():
    fg = build("fence_before_acquire")
    st = at(fg, OP_ST)
    every = frozenset({"one-location-only", "reg-consumed"})
    assert explain.triage_hint(fg, hand(scope="cluster", layer="warp", tags=every, sources=[st])) == "cluster"
    assert explain.triage_hint(fg, hand(layer="relaxed", tags=every, sources=[st])) == "unresolved-sync"
    assert explain.triage_hint(fg, hand(layer="warp", sources=[st])) == "unresolved-sync"
    assert explain.triage_hint(fg, hand(tags=every, sources=[st])) == "one-location"
    assert explain.triage_hint(fg, hand(tags=frozenset({"reg-consumed"}), sources=[st])) == "model-only"
    assert explain.triage_hint(fg, hand(sources=[st])) == "hardware-window?"


snippet("unknown_call", ["@%p1 bra ISSUER;", ST, "call.uni ext_fn;", "bra.uni DONE;",
                         "ISSUER:", "bar.sync 0;", TMA_STORE, "DONE:", "ret;"],
        prelude=".extern .func ext_fn();")
snippet("tmem_alloc", ["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 32;",
                       TMA_STORE, "ret;"], target="sm_100a")


def test_triage_wildcard_hub_and_unknown_call():
    fg = build("fence_before_acquire")
    st = at(fg, OP_ST)
    wild = [n_out(st), ("hub", "bar", "?"), n_out(st)]
    assert explain.triage_hint(fg, hand(sources=[st], witness=wild)) == "unresolved-sync"
    fg = build("unknown_call")
    (f,) = relaxed_findings(fg)
    assert any(n[0] == "out" and fg.classified.events[n[1]].sync == "call" for n in f.witness
               if isinstance(n, tuple))
    assert explain.triage_hint(fg, f) == "unresolved-sync"


def test_triage_model_only_for_cpasync_sources():
    fg = build("cpasync_fence_before_wait")
    (f,) = relaxed_findings(fg)
    assert explain.triage_hint(fg, f) == "model-only"
    fg = build("tmem_alloc")
    fs = relaxed_findings(fg)
    assert fs and all(explain.triage_hint(fg, f) == "model-only" for f in fs)


# ---- real PTX gates

ARCHS = ("sm_90a", "sm_100a")


def load(path, entry):
    if not path.exists():
        pytest.skip(f"{path.name} missing: run corpus/build.py")
    mod = parse_file(path)
    return mod, build_graph(mod, mod.function(entry))


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("variant", ("guide", "mincut", "issuer"))
def test_figure2_fences_are_needed(variant, arch):
    _, fg = load(SYNTHETIC / f"fig2_{variant}.{arch}.ptx", "fig2")
    fc = explain.fence_classes(fg)
    assert fc and {i.cls for i in fc} == {"needed"}


@pytest.mark.parametrize("arch", ARCHS)
def test_figure2_issuer_every_pair_is_alt_route_fenced(arch):
    _, fg = load(SYNTHETIC / f"fig2_issuer.{arch}.ptx", "fig2")
    fs = relaxed_findings(fg)
    explain.annotate(fg, fs)
    assert fs and all("alt-route-fenced" in f.tags for f in fs)


# (file, arch) -> fence class counts over every entry (scratch sweep 2026-12-03; see the report)
LITMUS_COUNTS = {
    ("wga", "sm_90a"): {"needed": 11, "shadowed": 11},
    ("tca", "sm_100a"): {"needed": 11, "shadowed": 11},
    ("srcr", "sm_90a"): {"needed": 12, "shadowed": 1},
    ("p7_zoo", "sm_90a"): {"needed": 23, "not-cta": 2, "unexplained": 1},
    ("p7_zoo", "sm_100a"): {"needed": 21, "not-cta": 2, "unexplained": 1},
}


@pytest.mark.parametrize("name,arch", sorted(LITMUS_COUNTS))
def test_litmus_fence_class_counts(name, arch):
    path = LITMUS / f"{name}.{arch}.ptx"
    if not path.exists():
        pytest.skip(f"{path.name} missing")
    mod = parse_file(path)
    counts: dict = {}
    for func in mod.functions:
        if func.kind != "entry":
            continue
        for i in explain.fence_classes(build_graph(mod, func)):
            counts[i.cls] = counts.get(i.cls, 0) + 1
    assert counts == LITMUS_COUNTS[(name, arch)]


def litmus_pair(arch, row):
    """The tagged test pairs of a litmus row (as scripts/litmus_oracle.py selects them)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import litmus_oracle as lo
    from fencecut.srcloc import LineInfo
    entry = lo.entry_name(row)
    path = lo.entry_map(LITMUS, arch).get(entry)
    if path is None:
        pytest.skip(f"{entry} missing for {arch}")
    mod = parse_file(path)
    func = mod.function(entry)
    fg = build_graph(mod, func)
    srcs, sinks = lo.select(fg, LineInfo(mod, func), lo.family_of(row))
    by_s, by_t = {s.instr: s for s in srcs}, {t.instr: t for t in sinks}
    return fg, [(by_s[s], by_t[t]) for s, t in unfenced_pairs(fg) if s in by_s and t in by_t]


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("row,fires", [("mpa_relay/pf_l", True), ("mpa/pf_ib", False),
                                       ("mpa/none", False), ("cowr/post_pf", False)])
def test_litmus_alt_route(row, fires, arch):
    fg, pairs = litmus_pair(arch, row)
    assert pairs
    views = Views(fg.g)
    hits = [explain.alt_route_fenced(fg, s, t, views) for s, t in pairs]
    assert all(h is not None for h in hits) if fires else all(h is None for h in hits)


def test_war_none_test_loads_pending_at_the_arrive():
    mod, fg = load(LITMUS / "war.sm_90a.ptx", "tl_war__none")
    from fencecut.srcloc import LineInfo
    lines = LineInfo(mod, mod.function("tl_war__none"))
    instrs = fg.classified.instrs
    pending = explain.reg_consumed(fg)
    tagged = [s.instr for s in fg.sources if s.rw == "r" and lines.tag(s.instr) in ("burst", "X")]
    arrive = next(k for k in fg.releases if lines.tag(k) == "arrive:r")
    assert len(tagged) == 4 and set(tagged) <= pending[arrive]
    assert 230 < instrs[tagged[0]].line < instrs[tagged[-1]].line < instrs[arrive].line < 270


def test_annotate_cost_on_the_largest_litmus_entry():
    """annotate costs about as much as the relaxed search itself (the plan's budget)."""
    mod, fg = load(LITMUS / "mpa.sm_100a.ptx", "tl_mpa_relay__pf_l")
    views = Views(fg.g)
    t0 = time.perf_counter()
    fs = check.relaxed_findings(fg, views=views, address=False)
    t1 = time.perf_counter()
    explain.annotate(fg, fs, views)
    t2 = time.perf_counter()
    assert t2 - t1 < 3 * (t1 - t0) + 0.2


# ---- every snippet assembles

needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not on PATH")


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


def test_cpasync_mbar_relaxed_edge_is_not_unresolved_sync():
    """The mbarrier form of cp.async signals its completion through a relaxed-level edge by
    construction: with an otherwise strong route its findings are model-only, not unresolved-sync
    (the CUTLASS #3721 shape, ex52)."""
    from fencecut import reach as _reach
    import networkx as nx
    from types import SimpleNamespace
    g = nx.DiGraph()
    g.add_edge(("ca_mbar", 1), ("hub", "mbar", 0), kind="sync_rel", hub=("mbar", 0), relaxed=True, cluster=False)
    g.add_edge(("hub", "mbar", 0), ("out", 5), kind="sync_acq", hub=("mbar", 0), relaxed=False, cluster=False)
    g.add_edge(("out", 5), ("in", 6), kind="gap")
    assert _reach.edge_level(g[("ca_mbar", 1)][("hub", "mbar", 0)]) == _reach.RELAXED
    fg = SimpleNamespace(g=g, sources=[SimpleNamespace(node=("ca_mbar", 1), instr=1, kind="cpasync_mbar")])
    witness = [("ca_mbar", 1), ("hub", "mbar", 0), ("out", 5), ("in", 6)]
    assert explain._route_level(fg, witness) == _reach.SYNC
    g[("hub", "mbar", 0)][("out", 5)]["relaxed"] = True          # a relaxed acquire: really relaxed
    assert explain._route_level(fg, witness) == _reach.RELAXED
