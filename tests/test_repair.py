"""At-use repair of tier-1 findings (P3 step 8, `personal/p3-plan.md`): fence before each flagged
sink, predicated on the sink's arm, before a wgmma group's `wgmma.fence`, never inside the group.

Snippet kernels in the style of tests/test_check.py (the helper is copied, not imported). Every
check re-runs the checker on the repaired text, compares the diff (fences and trampolines only)
and assembles the result with ptxas when it is installed.
"""
import glob
import pathlib
import shutil
import subprocess

import pytest

from fencecut import graph
from fencecut.check import check
from fencecut.classify import module_symbols
from fencecut.ptx import parse, parse_file
from fencecut.repair import repair_module, strip_added
from fencecut.sites import Before

ROOT = pathlib.Path(__file__).resolve().parents[1]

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


def kernel(lines, target="sm_90a"):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version 9.5\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f"{{\n{HEAD}{body}}}\n")


ST = "st.shared.u32 [%r2], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
FENCE = "fence.proxy.async.shared::cta;"
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
MBAR_WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;", "@!%p3 bra WAIT;"]


def handoff(release, acquire, writer=(ST,), issuer=(TMA_STORE,)):
    return ["@%p1 bra ISSUE;", *writer, *release, "ret;", "ISSUE:", *acquire, *issuer, "ret;"]


def wgmma_group(store_inside=False):
    return [ST, "bar.sync 0;", "wgmma.fence.sync.aligned;", ST if store_inside else "",
            "add.s32 %r8, %r2, 0;", "mov.b64 %rd3, {%r8, %r4};", "mov.b64 %rd4, {%r8, %r4};",
            WGMMA, "wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;", "ret;"]


SNIPPETS = {
    "same_thread": kernel([ST, TMA_STORE, "ret;"]),
    "war": kernel([LD, "bar.sync 0;", TMA_LOAD, "ret;"]),
    "bar_handoff": kernel(handoff(["bar.sync 0;"], ["bar.sync 0;"])),
    "mbar_handoff": kernel(handoff(["mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"], MBAR_WAIT)),
    "predicated_sink": kernel([ST, "bar.sync 0;", "@%p1 " + TMA_STORE, "ret;"]),
    "two_sinks": kernel([ST, TMA_STORE, "bar.sync 0;", TMA_LOAD, "ret;"]),
    "wgmma": kernel(wgmma_group()),
    "wgmma_inside": kernel(wgmma_group(store_inside=True)),
    "loop": kernel(["LOOP:", TMA_STORE, "@%p1 bra SKIP;", ST, LD, "st.shared.u32 [%r2+4], %r1;",
                    "SKIP:", "bar.sync 0;", TMA_LOAD, "add.u32 %r5, %r5, 1;", "setp.lt.u32 %p3, %r5, 4;",
                    "@%p3 bra LOOP;", "ret;"]),
    "already_fenced": kernel([ST, FENCE, "bar.sync 0;", TMA_STORE, "ret;"]),
}


def graphs_of(mod):
    sym = module_symbols(mod)
    return [graph.build_graph(mod, f, (set(sym[0]), set(sym[1]))) for f in mod.entries()]


def repaired(text):
    mod = parse(text)
    return repair_module(mod, graphs_of(mod))


def left(text):
    """CTA-scope relaxed findings of every entry of `text`."""
    mod = parse(text)
    return [f for fg in graphs_of(mod)
            for f in check(fg, readings=("relaxed",), address=False, explain=False).findings
            if f.scope == "cta"]


def ptxas(text, arch="sm_90a", tmp=None):
    if shutil.which("ptxas") is None:
        pytest.skip("ptxas not installed")
    path = tmp / "k.ptx"
    path.write_text(text)
    r = subprocess.run(["ptxas", f"-arch={arch}", str(path), "-o", str(tmp / "k.cubin")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def fence_lines(text):
    return [i for i, l in enumerate(text.splitlines()) if l.strip().endswith(FENCE)]


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippets_assemble_before_and_after(name, tmp_path):
    ptxas(SNIPPETS[name], tmp=tmp_path)
    ptxas(repaired(SNIPPETS[name])[0], tmp=tmp_path)


@pytest.mark.parametrize("name", ["same_thread", "war", "bar_handoff", "mbar_handoff",
                                  "predicated_sink", "two_sinks", "wgmma", "loop"])
def test_repair_leaves_no_finding(name):
    assert left(SNIPPETS[name])                       # flagged before
    text, reps = repaired(SNIPPETS[name])
    assert not reps[0].unrepaired
    assert left(text) == []
    assert strip_added(SNIPPETS[name], text)


def test_fence_goes_right_before_the_sink():
    text, reps = repaired(SNIPPETS["bar_handoff"])
    lines = text.splitlines()
    (i,) = fence_lines(text)
    assert lines[i + 1].strip() == TMA_STORE           # in the issuer's branch, after its acquire
    assert lines[i - 1].strip() == "bar.sync 0;"
    assert all(isinstance(s, Before) for s in reps[0].sites)


def test_war_fence_before_the_reload():
    text, _ = repaired(SNIPPETS["war"])
    lines = text.splitlines()
    (i,) = fence_lines(text)
    assert lines[i + 1].strip() == TMA_LOAD


def test_predicated_sink_gets_a_predicated_fence():
    text, reps = repaired(SNIPPETS["predicated_sink"])
    (i,) = fence_lines(text)
    assert text.splitlines()[i].strip() == "@%p1 " + FENCE
    assert reps[0].sites[0].guard == ("%p1", False)


def test_wgmma_fence_before_the_group_not_inside():
    text, _ = repaired(SNIPPETS["wgmma"])
    lines = [l.strip() for l in text.splitlines()]
    (i,) = fence_lines(text)
    assert lines[i + 1] == "wgmma.fence.sync.aligned;"
    assert lines.index("wgmma.fence.sync.aligned;") < lines.index(WGMMA)
    assert not any(FENCE in l for l in lines[lines.index("wgmma.fence.sync.aligned;"):lines.index(WGMMA)])


def test_store_inside_the_group_is_unrepaired():
    text, reps = repaired(SNIPPETS["wgmma_inside"])
    (k, why), = reps[0].unrepaired.items()
    assert "mma_group" in why
    assert left(text)                                   # the in-group store stays (residue)


def test_two_sinks_one_fence_each():
    text, reps = repaired(SNIPPETS["two_sinks"])
    assert len(reps[0].by_target) == 2 and len(reps[0].sites) == 2
    assert len(fence_lines(text)) == 2


def test_clean_kernel_is_unchanged():
    text, reps = repaired(SNIPPETS["already_fenced"])
    assert text == SNIPPETS["already_fenced"] and reps[0].sites == []


def test_strip_added_rejects_other_changes():
    a = SNIPPETS["same_thread"]
    assert strip_added(a, a)
    assert not strip_added(a, a.replace(ST, ""))                       # a deletion
    assert not strip_added(a, a.replace("ret;", "add.u32 %r9, %r1, 1;\n\tret;"))   # a new non-fence
    assert strip_added(a, a.replace(TMA_STORE, FENCE + "\n\t" + TMA_STORE))


SAMPLE = ["corpus/out/litmus/mpa.sm_90a.ptx", "corpus/out/litmus/war.sm_90a.ptx",
          "corpus/out/synthetic/fig2_none.sm_90a.ptx", "corpus/out/synthetic/fig2_none.sm_100a.ptx",
          "corpus/out/tilelang/issue2634_sparse.sm_90a.ptx", "corpus/out/tilelang/fa_fwd.sm_100a.ptx"]


@pytest.mark.parametrize("rel", SAMPLE)
def test_corpus_sample_repairs_clean(rel, tmp_path):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built")
    original = path.read_text()
    mod = parse_file(str(path))
    text, reps = repair_module(mod, graphs_of(mod))
    assert sum(len(r.sites) for r in reps) > 0
    assert not any(r.unrepaired for r in reps)
    assert left(text) == []
    assert strip_added(original, text)
    ptxas(text, arch="sm_100a" if ".sm_100a." in rel else "sm_90a", tmp=tmp_path)


# ---- P4 D5: the fast at-use path (one availability per conflict class, no check()) gives the
# same result as the per-target walk it replaced. A private copy of the old walk follows.

def _old_at_use_sites(fg, views, target, starts):
    from fencecut.reach import reach
    from fencecut.repair import PO_KINDS
    from fencecut.sites import site_of
    succ, pred = views.succ("H"), views.pred("H")
    avail = reach(succ, starts)
    start_set = set(starts)
    sink = ("in", target)
    found, seen, stack, why = [], {sink}, [sink], None
    while stack:
        n = stack.pop()
        for p, _ in pred.get(n, ()):
            if p not in avail:
                continue
            d = fg.g[p][n]
            if d["cuttable"]:
                site = site_of(fg, p, n)
                if site not in found:
                    found.append(site)
            elif d["kind"] not in PO_KINDS:
                why = why or f"a {d['kind']} edge from {p} reaches the sink with no site after it"
            elif p in start_set:
                why = why or f"source {p} reaches the sink through a {d.get('forbidden') or d['kind']} edge"
            elif p not in seen:
                seen.add(p)
                stack.append(p)
    return found, why


def _old_repair_entry(fg, report, views):
    from fencecut.repair import source_nodes, tier1_targets
    nodes = source_nodes(fg)
    by_target, unrepaired = {}, {}
    for target, findings in sorted(tier1_targets(report).items()):
        starts = sorted({n for f in findings for s in f.sources for n in nodes.get(s, ())}, key=repr)
        found, why = _old_at_use_sites(fg, views, target, starts)
        by_target[target] = found
        if why or not found:
            unrepaired[target] = why or "no cuttable edge found"
    return by_target, unrepaired


REGRESSION = sorted(str(p.relative_to(ROOT)) for d in ("litmus", "synthetic", "tilelang", "triton", "bughunt")
                    for p in (ROOT / "corpus/out" / d).glob("*.ptx"))


@pytest.mark.skipif(not REGRESSION, reason="corpus not built")
@pytest.mark.parametrize("rel", REGRESSION)
def test_fast_at_use_equals_the_old_walk(rel):
    from fencecut.reach import Views
    from fencecut.repair import at_use_cut, repair_entry
    from fencecut.sites import site_of
    mod = parse_file(str(ROOT / rel))
    for fg in graphs_of(mod):
        views = Views(fg.g)
        report = check(fg, readings=("relaxed",), address=False, explain=False)
        old_by_target, old_unrepaired = _old_repair_entry(fg, report, views)
        rep = repair_entry(fg, report, views)
        assert rep.by_target == old_by_target           # same targets, sites in the same order
        assert rep.unrepaired == old_unrepaired         # same keys and reasons
        edges, unrepaired = at_use_cut(fg, views)
        assert {site_of(fg, u, v) for u, v in edges} == {s for ss in old_by_target.values() for s in ss}
        assert unrepaired == old_unrepaired
