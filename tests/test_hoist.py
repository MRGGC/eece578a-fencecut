"""At-use, hoisted out of source-free loops (P4, `personal/p4-plan.md` D5, mode `at-use+hoist`).

Snippets reuse tests/test_repair.py's kernel() helper and instruction constants; each one is
assembled by ptxas (sm_90a and sm_100a: none holds a wgmma), before and after the fences go in, and
every placement is re-checked: no CTA-scope Relaxed finding may be left except residue ('no-site').
"""
import pathlib

import pytest

from fencecut.check import check
from fencecut.hoist import _Loops, edge_blocks, hoist_cut, hoist_targets
from fencecut.ptx import parse, parse_file
from fencecut.reach import Views
from fencecut.repair import at_use_cut, classes
from fencecut.edit import Editor
from fencecut.sites import After, Before, apply, place, site_of
from test_repair import LD, ST, TMA_LOAD, TMA_STORE, graphs_of, kernel, ptxas

ROOT = pathlib.Path(__file__).resolve().parents[1]

ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;", "@!%p3 bra WAIT;"]


def loop(body, label="LOOP", counter="%r5", pred="%p4"):
    return [f"{label}:", *body, f"add.u32 {counter}, {counter}, 1;",
            f"setp.lt.u32 {pred}, {counter}, 4;", f"@{pred} bra {label};"]


SNIPPETS = {
    # a store, then a loop of TMA stores: the fence leaves the loop
    "hoisted": kernel([ST, *loop([TMA_STORE]), "ret;"]),
    # a read in the loop does not conflict with a TMA store (both read shared memory)
    "read_in_loop": kernel([ST, *loop([LD, TMA_STORE]), "ret;"]),
    # ... but it does with a TMA load (r->async-w): refused
    "read_before_load": kernel([ST, *loop([LD, TMA_LOAD]), "ret;"]),
    # a write source in the loop: refused
    "source_in_loop": kernel([*loop([ST, TMA_STORE]), "ret;"]),
    # thread 0 waits on an mbarrier the writers arrive on, inside its loop: refused (plan "weights")
    "acquire_in_loop": kernel(["@%p1 bra ISSUE;", ST, ARRIVE, "ret;",
                               *loop(["add.u32 %r6, %r6, 1;", *WAIT, TMA_STORE], label="ISSUE"),
                               "ret;"]),
    # nested: the outer loop holds the store, the inner one does not -> out of the inner loop only
    "nested_source_outside_inner": kernel([*loop([ST, *loop([TMA_STORE], "INNER", "%r6", "%p5")],
                                                 "OUTER"), "ret;"]),
    # nested, no source in either loop -> out of the outermost
    "nested_clean": kernel([ST, *loop(["add.u32 %r7, %r7, 1;",
                                       *loop([TMA_STORE], "INNER", "%r6", "%p5")], "OUTER"), "ret;"]),
}


def fg_of(name):
    return graphs_of(parse(SNIPPETS[name]))[0]


def stmt(fg, line):
    (i,) = [s.idx for s in fg.func.stmts if s.kind == "instr" and s.text.strip() + ";" == line]
    return i


def sites(fg, edges):
    return {site_of(fg, u, v) for u, v in edges}


def left(text):
    mod = parse(text)
    return [f for fg in graphs_of(mod)
            for f in check(fg, readings=("relaxed",), address=False, explain=False).findings
            if f.scope == "cta" and "no-site" not in f.tags]


def placed(name):
    fg = fg_of(name)
    edges, unrepaired = hoist_cut(fg)
    return fg, edges, unrepaired, apply(fg, sites(fg, edges))


@pytest.mark.parametrize("name", sorted(SNIPPETS))
@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a"])
def test_snippets_assemble_and_come_out_clean(name, arch, tmp_path):
    src = SNIPPETS[name].replace("sm_90a", arch)
    ptxas(src, arch=arch, tmp=tmp_path)
    assert left(src)                                       # flagged before
    mod = parse(src)
    fg = graphs_of(mod)[0]
    edges, unrepaired = hoist_cut(fg)
    assert edges and not unrepaired
    text = apply(fg, sites(fg, edges))
    assert left(text) == []
    ptxas(text, arch=arch, tmp=tmp_path)


def test_fence_before_the_loop():
    fg, edges, _, text = placed("hoisted")
    assert sites(fg, edges) == {After(stmt(fg, ST))}
    assert sites(fg, at_use_cut(fg)[0]) == {Before(stmt(fg, TMA_STORE))}
    lines = [l.strip() for l in text.splitlines()]
    i = lines.index(ST)
    assert lines[i + 1].endswith("fence.proxy.async.shared::cta;") and lines[i + 2] == "LOOP:"
    ((_, _, L),) = hoist_targets(fg).values()
    assert L is not None and fg.cfg.loops[L].depth == 1


def test_read_source_does_not_block_a_read_sink():
    fg, edges, _, _ = placed("read_in_loop")
    assert sites(fg, edges) == {After(stmt(fg, ST))}


@pytest.mark.parametrize("name", ["read_before_load", "source_in_loop", "acquire_in_loop"])
def test_refused_falls_back_to_at_use(name):
    fg = fg_of(name)
    per = hoist_targets(fg)
    assert all(L is None for _, _, L in per.values())
    assert hoist_cut(fg) == at_use_cut(fg)


def test_acquire_in_the_loop_disqualifies_it():
    fg = fg_of("acquire_in_loop")
    views = Views(fg.g)
    cl = classes(fg, views)
    loops = _Loops(fg, cl)
    (t, cls), = cl.targets.items()
    around = loops.around(fg.cfg.block_of[t])
    assert around and not any(loops.qualifies(L, cls) for L in around)
    assert sites(fg, hoist_cut(fg)[0]) == {Before(stmt(fg, TMA_STORE))}


def test_nested_hoists_out_of_the_inner_loop_only():
    fg, edges, _, _ = placed("nested_source_outside_inner")
    assert sites(fg, edges) == {After(stmt(fg, ST))}       # still inside OUTER, outside INNER
    ((_, _, L),) = hoist_targets(fg).values()
    assert fg.cfg.loops[L].depth == 2


def test_nested_clean_hoists_out_of_the_outermost_loop():
    fg, edges, _, _ = placed("nested_clean")
    assert sites(fg, edges) == {After(stmt(fg, ST))}
    ((_, _, L),) = hoist_targets(fg).values()
    assert fg.cfg.loops[L].depth == 1
    assert all(fg.g[u][v]["depth"] == 0 for u, v in edges)


def test_failed_walk_tries_the_next_loop_inward():
    """With the edge after the store made uncuttable, the walk out of OUTER meets the source over
    an uncuttable edge; INNER still works: the fence goes at the top of OUTER's body."""
    fg = fg_of("nested_clean")
    after_st = next((u, v) for u, v, d in fg.g.edges(data=True)
                    if d["cuttable"] and site_of(fg, u, v) == After(stmt(fg, ST)))
    per = hoist_targets(fg, uncuttable=frozenset({after_st}))
    ((edges, why, L),) = per.values()
    assert why is None and fg.cfg.loops[L].depth == 2
    assert sites(fg, edges) == {After(stmt(fg, "add.u32 %r7, %r7, 1;"))}
    assert all(fg.g[u][v]["depth"] == 1 for u, v in edges)
    assert after_st not in edges


def test_every_loop_failing_falls_back_to_at_use():
    fg = fg_of("hoisted")
    after_st = next((u, v) for u, v, d in fg.g.edges(data=True)
                    if d["cuttable"] and site_of(fg, u, v) == After(stmt(fg, ST)))
    unc = frozenset({after_st})
    ((edges, why, L),) = hoist_targets(fg, uncuttable=unc).values()
    assert L is None and why is None
    assert sites(fg, edges) == {Before(stmt(fg, TMA_STORE))}
    assert hoist_cut(fg, uncuttable=unc) == at_use_cut(fg, uncuttable=unc)


def test_edge_blocks_cover_every_cuttable_edge():
    for name in SNIPPETS:
        fg = fg_of(name)
        eb = edge_blocks(fg)
        assert set(eb) == {(u, v) for u, v, d in fg.g.edges(data=True) if d["cuttable"]}
        n = len(fg.cfg.blocks)
        assert all(0 <= b < n and 0 <= c < n for b, c in eb.values())


SAMPLE = ["corpus/out/synthetic/fig2_none.sm_90a.ptx", "corpus/out/synthetic/fig2_none.sm_100a.ptx",
          "corpus/out/tilelang/issue2634_sparse.sm_90a.ptx", "corpus/out/bughunt/tk_rotary.sm_90a.ptx"]


@pytest.mark.parametrize("rel", SAMPLE)
def test_corpus_sample_hoists_clean(rel, tmp_path):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not built")
    mod = parse_file(str(path))
    ed = Editor(mod)
    hoisted = 0
    for fg in graphs_of(mod):
        per = hoist_targets(fg)
        hoisted += sum(L is not None for _, _, L in per.values())
        place(ed, fg, list(dict.fromkeys(site_of(fg, u, v) for es, _, _ in per.values() for u, v in es)))
    text = ed.text()
    assert left(text) == []
    if "tk_rotary" in rel:
        assert hoisted > 0                  # ThunderKittens rotary: fences leave the loop
    ptxas(text, arch="sm_100a" if ".sm_100a." in rel else "sm_90a", tmp=tmp_path)
