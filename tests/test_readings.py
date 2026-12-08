"""The Strict (MT) and Issuer (MI) readings (P3 step 2, `personal/p3-plan.md` D1; the memory model
is the CPSC 521 handoff, cited H§n: MT = the accessing thread fences before its hand-off (H§4.2),
MI = the issuing thread fences after its acquire and before the issue (H§4.1); H§4.3 lists the
placements that do not count).

Every kernel here is registered in SNIPPETS and must assemble with ptxas (test_snippets_assemble).
"""
import pathlib
import shutil
import subprocess

import pytest

from fencecut.graph import build_graph, n_in, n_out, unfenced_pairs
from fencecut.ptx import parse, parse_file
from fencecut.reach import Views
from fencecut.readings import issuer_findings, strict_findings

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "corpus/out/synthetic"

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


def run(fg):
    views = Views(fg.g)
    return strict_findings(fg, views=views), issuer_findings(fg, views=views)


def summary(findings):
    """{(kind, target, via, sources)} of a reading's findings."""
    return {(f.kind, f.target, f.via, tuple(f.sources)) for f in findings}


ST = "st.shared.u32 [%r2], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
FENCE = "fence.proxy.async.shared::cta;"
ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], %r5;", "@!%p3 bra WAIT;"]
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")

OP_ST, OP_LD = "st.shared", "ld.shared"
OP_STORE = "cp.async.bulk.global.shared::cta"
OP_LOAD = "cp.async.bulk.shared::cluster.global"


# ---- 1-3. a writer branch and an issuer branch, one hand-off through bar.sync 0

def join(fw="", fi_pre="", fi_post=""):
    """One bar.sync 0 shared by both branches (the writer reaches the issue in program order
    through it, as in SIMT code)."""
    return ["@%p1 bra ISSUER;", ST, fw, "bra.uni JOIN;",
            "ISSUER:", fi_pre,
            "JOIN:", "bar.sync 0;", "@!%p1 bra DONE;", fi_post, TMA_STORE,
            "DONE:", "ret;"]


def two_barriers(fw="", fi_pre="", fi_post=""):
    """Writer and issuer on disjoint paths, each with its own bar.sync 0 (joined only by the hub)."""
    return ["@%p1 bra ISSUER;", ST, fw, "bar.sync 0;", "bra.uni DONE;",
            "ISSUER:", fi_pre, "bar.sync 0;", fi_post, TMA_STORE,
            "DONE:", "ret;"]


PLACEMENTS = {"none": {}, "writer": {"fw": FENCE}, "issuer_before_barrier": {"fi_pre": FENCE},
              "issuer_after_barrier": {"fi_post": FENCE}}
SHAPES = {"join": join, "two_barriers": two_barriers}
for _s, _f in SHAPES.items():
    for _p, _kw in PLACEMENTS.items():
        snippet(f"{_s}[{_p}]", _f(**_kw))

# placement -> (Strict flags, Issuer flags)
EXPECTED = {"none": (True, True),
            "writer": (False, True),                   # case 1: MT holds, MI does not
            "issuer_after_barrier": (True, False),     # case 2: MI holds, MT does not
            "issuer_before_barrier": (True, True)}     # case 3: before the acquire: neither (H§4.3)


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("placement", sorted(PLACEMENTS))
def test_writer_and_issuer_placements(shape, placement):
    fg = build(f"{shape}[{placement}]")
    st, store, bar = at(fg, OP_ST), at(fg, OP_STORE), at(fg, "bar.sync")
    issuer_bar = at(fg, "bar.sync", -1)
    strict, issuer = run(fg)
    want_strict, want_issuer = EXPECTED[placement]
    # Strict: the writer's own hand-off is its (first) bar.sync, the qualifying release
    assert summary(strict) == ({("handoff", bar, None, (st,))} if want_strict else set())
    # Issuer: the issuer's acquire is the bar.sync before the store; in `join` it is the same
    # instruction, and the writer also reaches the store in program order through it
    want = set()
    if want_issuer:
        want.add(("issuer", store, issuer_bar, (st,)))
        if shape == "join" and placement != "writer":
            want.add(("same-thread", store, None, (st,)))
    assert summary(issuer) == want


def test_handoff_finding_fields():
    fg = build("two_barriers[issuer_after_barrier]")
    st, bar = at(fg, OP_ST), at(fg, "bar.sync")
    (f,) = strict_findings(fg)
    assert (f.reading, f.kind, f.target, f.cls, f.layer, f.scope) == (
        "strict", "handoff", bar, "w->async-r", "sync", "cta")
    assert f.via is None and f.tags == frozenset()
    assert f.witness[0] == n_out(st) and f.witness[-1] == n_in(bar)


def test_issuer_finding_fields():
    fg = build("two_barriers[writer]")
    st, store, bar = at(fg, OP_ST), at(fg, OP_STORE), at(fg, "bar.sync", -1)
    (f,) = issuer_findings(fg)
    assert (f.reading, f.kind, f.target, f.via, f.cls, f.layer, f.scope) == (
        "issuer", "issuer", store, bar, "w->async-r", "sync", "cta")
    # the witness runs source -> hub in G (through the writer's fence), then out(a) -> sink in P
    assert f.witness[0] == n_out(st) and ("hub", "bar", 0) in f.witness
    assert f.witness[-2:] == [n_out(bar), n_in(store)]


# ---- 4. one thread: st.shared; [fence;] cp.async.bulk

snippet("same_thread[fence]", [ST, FENCE, TMA_STORE, "ret;"])
snippet("same_thread[none]", [ST, TMA_STORE, "ret;"])


def test_same_thread_fenced_is_clean():
    fg = build("same_thread[fence]")
    strict, issuer = run(fg)
    assert strict == [] and issuer == [] and unfenced_pairs(fg) == {}


def test_same_thread_unfenced_flags_both():
    fg = build("same_thread[none]")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    strict, issuer = run(fg)
    assert summary(strict) == summary(issuer) == {("same-thread", store, None, (st,))}
    assert all(f.layer == "po" and f.cls == "w->async-r" for f in strict + issuer)


# ---- 5. a loop: the store at the top, fenced before the barrier; the issue after it

snippet("loop_fenced_writer", ["LOOP:", ST, FENCE, "bar.sync 0;", "@!%p1 bra NEXT;", TMA_STORE,
                               "cp.async.bulk.commit_group;", "cp.async.bulk.wait_group.read 0;",
                               "NEXT:", "bar.sync 0;",
                               "add.u32 %r5, %r5, 1;", "setp.lt.u32 %p3, %r5, 4;", "@%p3 bra LOOP;",
                               "ret;"])


def test_loop_with_fenced_writer_is_strict_clean():
    """Every bar.sync qualifies in a loop (each reaches the next iteration's issue), but the store is
    fenced before its next release on every path: no degeneration through the back edge."""
    fg = build("loop_fenced_writer")
    strict, issuer = run(fg)
    assert strict == []
    first_bar = at(fg, "bar.sync")
    assert {f.via for f in issuer if f.kind == "issuer"} == {first_bar}


# ---- 6. the cp.async mbarrier form (non-bulk copies signalled on an mbarrier)

def cpasync_mbar(fence=""):
    return ["@%p1 bra ISSUER;",
            "cp.async.ca.shared.global [%r2], [%rd1], 4;",
            "cp.async.mbarrier.arrive.shared::cta.b64 [%r3];",
            "ret;",
            "ISSUER:", *WAIT, fence, TMA_STORE, "ret;"]


snippet("cpasync_mbar[fence]", cpasync_mbar(FENCE))
snippet("cpasync_mbar[none]", cpasync_mbar())


@pytest.mark.parametrize("fence", ["fence", "none"])
def test_cpasync_mbar_is_unfixable_under_strict(fence):
    fg = build(f"cpasync_mbar[{fence}]")
    arrive, store = at(fg, "cp.async.mbarrier.arrive"), at(fg, OP_STORE)
    strict, issuer = run(fg)
    (f,) = strict
    assert (f.kind, f.target, f.sources, f.cls) == ("unfixable", store, [arrive], "w->async-r")
    assert "cpasync_mbar" in f.tags and f.scope == "cta"
    assert f.witness[0] == ("ca_mbar", arrive) and f.witness[-1] == n_in(store)
    wait = at(fg, "mbarrier.try_wait")
    assert summary(issuer) == (set() if fence == "fence" else {("issuer", store, wait, (arrive,))})


snippet("cpasync_mbar_wgmma", ["@%p1 bra ISSUER;",
                               "cp.async.ca.shared.global [%r2], [%rd1], 4;",
                               "cp.async.mbarrier.arrive.shared::cta.b64 [%r3];",
                               "ret;",
                               "ISSUER:", *WAIT, FENCE,
                               "mov.u64 %rd3, 0;", "mov.u64 %rd4, 0;",
                               "wgmma.fence.sync.aligned;", WGMMA,
                               "wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;",
                               "ret;"])


def test_cpasync_mbar_into_wgmma():
    fg = build("cpasync_mbar_wgmma")
    arrive, mma = at(fg, "cp.async.mbarrier.arrive"), at(fg, "wgmma.mma_async")
    strict, issuer = run(fg)
    assert summary(strict) == {("unfixable", mma, None, (arrive,))}
    assert "W1-marked" in strict[0].tags
    assert issuer == []


# ---- 7. the WAR shape of litmus war/pf_p: the reader hands off through the empty mbarrier

snippet("war_pf_p", ["@%p1 bra PRODUCER;", LD, ARRIVE, "ret;",
                     "PRODUCER:", *WAIT, FENCE, TMA_LOAD, "ret;"])
snippet("war_pf_r", ["@%p1 bra PRODUCER;", LD, FENCE, ARRIVE, "ret;",
                     "PRODUCER:", *WAIT, TMA_LOAD, "ret;"])


def test_war_pf_p_reader_arrive_qualifies_through_g():
    """The producer's fence blocks H, but the arrive's hub still reaches the TMA load in G, so the
    reader's arrive is a qualifying release and the unfenced read before it is a Strict finding."""
    fg = build("war_pf_p")
    ld, arrive, load = at(fg, OP_LD), at(fg, "mbarrier.arrive"), at(fg, OP_LOAD)
    assert unfenced_pairs(fg) == {}
    strict, issuer = run(fg)
    assert summary(strict) == {("handoff", arrive, None, (ld,))}
    assert strict[0].cls == "r->async-w"
    assert issuer == []


def test_war_pf_r_is_the_reverse():
    fg = build("war_pf_r")
    ld, wait, load = at(fg, OP_LD), at(fg, "mbarrier.try_wait"), at(fg, OP_LOAD)
    strict, issuer = run(fg)
    assert strict == []
    assert summary(issuer) == {("issuer", load, wait, (ld,))}
    assert issuer[0].cls == "r->async-w"


# ---- an access that is itself the release (st.release on shared memory): no fence can go between

snippet("release_store", ["@%p1 bra ISSUER;", "st.release.cta.shared.u32 [%r2], 1;", "ret;",
                          "ISSUER:", "WAIT:", "ld.acquire.cta.shared.u32 %r6, [%r2];",
                          "setp.eq.u32 %p3, %r6, 0;", "@%p3 bra WAIT;", FENCE, TMA_STORE, "ret;"])


def test_access_that_is_its_own_release_is_a_handoff():
    fg = build("release_store")
    rel = at(fg, "st.release")
    assert rel in fg.releases and rel in {s.instr for s in fg.sources}
    strict, issuer = run(fg)
    assert summary(strict) == {("handoff", rel, None, (rel,))}
    assert issuer == []


# ---- conflicts: a read does not conflict with an async read

snippet("read_then_store", ["@%p1 bra ISSUER;", LD, "bar.sync 0;", "bra.uni DONE;",
                            "ISSUER:", "bar.sync 0;", TMA_STORE, "DONE:", "ret;"])


def test_read_source_against_reading_sink_is_no_finding():
    fg = build("read_then_store")
    assert run(fg) == ([], [])


# ---- restricting the inputs

def test_sources_and_sinks_restrict_inputs():
    fg = build("two_barriers[none]")
    strict, issuer = run(fg)
    assert strict and issuer
    assert strict_findings(fg, sinks=[]) == [] and issuer_findings(fg, sinks=[]) == []
    assert strict_findings(fg, sources=[]) == [] and issuer_findings(fg, sources=[]) == []


# ---- Figure 2 (corpus/src/fig2.cu), both archs

ARCHS = ("sm_90a", "sm_100a")


def load(variant, arch):
    p = SYNTHETIC / f"fig2_{variant}.{arch}.ptx"
    if not p.exists():
        pytest.skip(f"{p.name} missing: run corpus/build.py synthetic")
    mod = parse_file(p)
    return build_graph(mod, mod.function("fig2"))


@pytest.mark.parametrize("arch", ARCHS)
def test_fig2_guide_is_strict_clean(arch):
    fg = load("guide", arch)
    assert strict_findings(fg) == []


@pytest.mark.parametrize("arch", ARCHS)
def test_fig2_issuer_is_issuer_clean_for_the_stores(arch):
    fg = load("issuer", arch)
    stores = {k for k, s in enumerate(fg.classified.instrs)
              if s.op.startswith("cp.async.bulk.global.shared::cta")}
    assert stores
    findings = issuer_findings(fg)
    assert not [f for f in findings if f.target in stores]
    # the TMA load (no issuer fence before it) is still flagged
    assert findings


@pytest.mark.parametrize("arch", ARCHS)
def test_fig2_none_flags_both(arch):
    fg = load("none", arch)
    strict, issuer = run(fg)
    assert strict and issuer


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
