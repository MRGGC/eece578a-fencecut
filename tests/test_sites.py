"""Fence sites (P2 step 8): each cuttable edge of the fence graph becomes a PTX edit, and the edits
assemble. Every snippet here is also fenced at every site at once and checked end to end with
scripts/check_sites.py's check_file (ptxas, then the rebuilt graph's pairs against the residue).
"""
import importlib.util
import pathlib
import re
import shutil
from collections import Counter

import pytest

from fencecut.graph import build_graph, n_bin, n_bout, n_in, n_out, unfenced_pairs
from fencecut.ptx import parse, parse_file
from fencecut.sites import (FENCE, After, Before, FallInto, Split, all_sites, apply, residue,
                            site_of)

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_sites", ROOT / "scripts/check_sites.py")
check_sites = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_sites)

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
\t.shared .align 128 .b8 buf[256];
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r4, 256;
\tmov.u32 %r5, 0;
\tsetp.eq.u32 %p1, %r1, 0;
\tsetp.ne.u32 %p2, %r1, 1;
"""

ST = "st.shared.u32 [%r2], %r1;"
ADD = "add.u32 %r6, %r1, 1;"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
OP_ST, OP_STORE, OP_FENCE = "st.shared", "cp.async.bulk.global", "fence.proxy.async.shared::cta"

SNIPPETS: dict[str, tuple[list[str], tuple[str, ...]]] = {}   # name -> (lines, archs)


def kernel(lines, target="sm_90a"):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version 9.5\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f"{{\n{HEAD}{body}}}\n")


def snippet(name, lines, archs=("sm_90a", "sm_100a")):
    SNIPPETS[name] = (lines, archs)


def build(name, target="sm_90a"):
    mod = parse(kernel(SNIPPETS[name][0], target))
    return build_graph(mod, mod.functions[0])


def rebuild(text):
    mod = parse(text)
    return build_graph(mod, mod.functions[0])


def at(fg, op, nth=0):
    """Index (into fg.classified.instrs) of the nth instruction whose opcode starts with `op`."""
    return [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith(op)][nth]


def stmt(fg, op, nth=0):
    """Statement index (into fg.func.stmts) of the same instruction."""
    return fg.classified.instrs[at(fg, op, nth)].idx


def ops(text):
    """Opcodes and labels of the (only) function, in order."""
    return [s.text if s.kind == "label" else s.op for s in parse(text).functions[0].stmts
            if s.kind in ("instr", "label")]


def tail(text, n):
    return ops(text)[-n:]


def cfg_edge(fg, branch_op, via, nth=0):
    """The cuttable segment (edge -> bin) of the critical CFG edge leaving the block of the nth
    instruction starting with `branch_op`, by `via`."""
    b = fg.cfg.block_of[at(fg, branch_op, nth)]
    for u, v, d in fg.g.edges(data=True):
        if d["kind"] == "cfg" and d["cuttable"] and d["block"] == b and d["via"] == via:
            return u, v
    raise AssertionError(f"no cuttable {via} edge out of block {b}")


# ---- 1. gap edges: the latest point in the gap

snippet("gap", [ST, ADD, TMA_STORE, "ret;"])


def test_gap_with_next_event_goes_just_before_it():
    fg = build("gap")
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    site = site_of(fg, n_out(st), n_in(store))
    assert site == Before(stmt(fg, OP_STORE))
    out = apply(fg, [site])
    assert tail(out, 5) == [OP_ST + ".u32", "add.u32", OP_FENCE, "cp.async.bulk.global.shared::cta.bulk_group", "ret"]
    assert unfenced_pairs(rebuild(out)) == {}


def test_site_of_rejects_a_non_cuttable_edge():
    fg = build("gap")
    store = at(fg, OP_STORE)
    with pytest.raises(ValueError):
        site_of(fg, n_in(store), n_out(store))


snippet("block_end", [ST, ADD, "@%p1 bra L1;", TMA_STORE, "L1:", "ret;"])


def test_gap_at_block_end_goes_before_the_terminator():
    fg = build("block_end")
    st = at(fg, OP_ST)
    b = fg.cfg.block_of[st]
    site = site_of(fg, n_out(st), n_bout(b))
    assert site == Before(stmt(fg, "bra"))
    out = apply(fg, [site])
    assert ops(out)[-6:-2] == ["add.u32", OP_FENCE, "bra", "cp.async.bulk.global.shared::cta.bulk_group"]
    # the fence is on both successor paths
    assert unfenced_pairs(rebuild(out)) == {}


def test_gap_at_block_end_without_terminator_goes_after_the_last_instruction():
    fg = build("block_end")
    store = at(fg, OP_STORE)
    b = fg.cfg.block_of[store]
    assert site_of(fg, n_out(store), n_bout(b)) == After(stmt(fg, OP_STORE))
    out = apply(fg, [After(stmt(fg, OP_STORE))])
    assert tail(out, 4) == ["cp.async.bulk.global.shared::cta.bulk_group", OP_FENCE, "L1:", "ret"]


def test_event_free_block_ending_in_ret():
    fg = build("block_end")
    b = fg.cfg.block_of[at(fg, "ret")]
    assert site_of(fg, n_bin(b), n_bout(b)) == Before(stmt(fg, "ret"))


snippet("empty_blocks", [ST, "@%p1 bra L1;", ADD, "bra.uni L2;", "L1:", ADD, "L2:", TMA_STORE, "ret;"])


def test_event_free_blocks():
    """bin -> bout: before an unconditional bra, or after the last instruction when it falls."""
    fg = build("empty_blocks")
    jump, fall = fg.cfg.block_of[at(fg, "add", 0)], fg.cfg.block_of[at(fg, "add", 1)]
    assert site_of(fg, n_bin(jump), n_bout(jump)) == Before(stmt(fg, "bra.uni"))
    assert site_of(fg, n_bin(fall), n_bout(fall)) == After(stmt(fg, "add", 1))


snippet("scope_inside", [ST, "{", ".reg .b32 t;", "mov.u32 t, 1;", TMA_STORE, "}", "ret;"])
snippet("scope_outside", ["{", ".reg .b32 t;", "mov.u32 t, 1;", ST, "}", TMA_STORE, "ret;"])


@pytest.mark.parametrize("name", ["scope_inside", "scope_outside"])
def test_gap_across_an_inline_asm_scope(name):
    """The fence goes just before the next event, inside or outside the { } scope, as that event."""
    fg = build(name)
    st, store = at(fg, OP_ST), at(fg, OP_STORE)
    site = site_of(fg, n_out(st), n_in(store))
    assert site == Before(stmt(fg, OP_STORE))
    out = apply(fg, [site])
    fence = next(s for s in parse(out).functions[0].stmts if s.op == OP_FENCE)
    assert fence.scope == fg.func.stmts[site.stmt].scope
    assert unfenced_pairs(rebuild(out)) == {}


# ---- 2. critical CFG edges

snippet("fall", [ST, "@%p1 bra L2;", ADD, "@%p2 bra L3;", "L2:", TMA_STORE, "L3:", "ret;"])


def test_critical_branch_edge_is_split():
    fg = build("fall")
    u, v = cfg_edge(fg, "bra", "bra", 0)
    site = site_of(fg, u, v)
    assert site == Split(stmt(fg, "bra", 0), "L2")
    out = apply(fg, [site])
    assert "@%p1 bra $fencecut_1;" in out
    assert tail(out, 8)[:5] == ["bra.uni", "$fencecut_1:", OP_FENCE, "bra.uni", "L2:"]
    # only the jump is fenced: the fallthrough route b0 -> b1 -> L2 still reaches the store
    fg2 = rebuild(out)
    assert set(unfenced_pairs(fg2)) == {(at(fg2, OP_ST), at(fg2, OP_STORE))}


def test_critical_fallthrough_goes_after_the_conditional_branch():
    """b1 ends in '@%p2 bra L3' and falls into L2, which b0 also jumps to: the fence goes after
    the branch, before L2, so only the fallthrough runs it."""
    fg = build("fall")
    u, v = cfg_edge(fg, "bra", "fall", 1)
    site = site_of(fg, u, v)
    assert site == FallInto(stmt(fg, "bra", 1))
    out = apply(fg, [site])
    assert ops(out)[-6:-3] == ["bra", OP_FENCE, "L2:"]
    fg2 = rebuild(out)
    # the jump b0 -> L2 skips the fence, so the pair remains; with the split as well it is gone
    path = unfenced_pairs(fg2)[(at(fg2, OP_ST), at(fg2, OP_STORE))]
    assert ("in", at(fg2, OP_FENCE)) not in path
    both = apply(fg, [site, site_of(fg, *cfg_edge(fg, "bra", "bra", 0))])
    assert unfenced_pairs(rebuild(both)) == {}


snippet("shared", [ST, "@%p1 bra L1;", ADD, "@%p2 bra L1;", ADD, "L1:", TMA_STORE, "ret;"])


def test_critical_edges_into_one_label_share_a_trampoline():
    fg = build("shared")
    splits = [site_of(fg, *cfg_edge(fg, "bra", "bra", i)) for i in (0, 1)]
    assert splits == [Split(stmt(fg, "bra", 0), "L1"), Split(stmt(fg, "bra", 1), "L1")]
    out = apply(fg, splits)
    assert out.count("$fencecut_1:") == 1 and "$fencecut_2" not in out
    assert out.count("bra $fencecut_1;") == 2
    assert out.count(FENCE) == 1


snippet("brx", [ST, "ts: .branchtargets L0, L1, L2;", "brx.idx %r5, ts;",
                "L0:", ADD, "L1:", ADD, "L2:", TMA_STORE, "ret;"])


def test_jump_table_edges_split_in_one_table():
    """Two critical jump-table edges: both labels are renamed in the same .branchtargets."""
    fg = build("brx")
    sites = {s for s in all_sites(fg).values() if isinstance(s, Split)}
    brx = stmt(fg, "brx")
    assert sites == {Split(brx, "L1"), Split(brx, "L2")}
    out = apply(fg, sites)
    assert ".branchtargets L0, $fencecut_1, $fencecut_2;" in out \
        or ".branchtargets L0, $fencecut_2, $fencecut_1;" in out


# ---- 3. guards, deduplication, every site at once

def test_guarded_sites_are_predicated_fences():
    fg = build("fall")
    sites = [Before(stmt(fg, OP_STORE), guard=("%p1", False)),
             Split(stmt(fg, "bra", 0), "L2", guard=("%p2", True))]
    out = apply(fg, sites)
    assert f"@%p1 {FENCE}" in out and f"@!%p2 {FENCE}" in out
    assert all(f.predicated for f in rebuild(out).fences)


def test_sites_are_deduplicated():
    fg = build("gap")
    site = Before(stmt(fg, OP_STORE))
    assert apply(fg, [site, site]).count(FENCE) == 1


snippet("wgmma_group", [ST, "bar.sync 0;", "wgmma.fence.sync.aligned;", ST,
                        "mov.b64 %rd3, {%r2, %r4};", "mov.b64 %rd4, {%r2, %r4};",
                        "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
                        "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;",
                        "wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;", "ret;"],
        archs=("sm_90a",))


def test_residue_is_what_no_site_can_separate():
    """A store between wgmma.fence and the MMA: every path is forbidden (mma_group), so the pair
    stays after a fence at every site; the store before the marker is fenced."""
    fg = build("wgmma_group")
    st0, st1, mma = at(fg, OP_ST, 0), at(fg, OP_ST, 1), at(fg, "wgmma.mma_async")
    assert set(unfenced_pairs(fg)) == {(st0, mma), (st1, mma)}
    assert residue(fg) == {(st1, mma)}
    fg2 = rebuild(apply(fg, all_sites(fg).values()))
    assert set(unfenced_pairs(fg2)) == {(at(fg2, OP_ST, 1), at(fg2, "wgmma.mma_async"))}


# a guarded run (step 9), then a rewrite of its predicate before the block ends
snippet("guarded_run", [ST, "@%p1 " + TMA_STORE, "@%p1 " + TMA_STORE,
                        "setp.ne.u32 %p1, %r1, 7;", ADD, "ret;"])


def test_arm_sites_are_guarded_and_end_right_after_the_run():
    fg = build("guarded_run")
    s0, s1 = at(fg, OP_STORE, 0), at(fg, OP_STORE, 1)
    arms = {(u, v): site_of(fg, u, v) for u, v, d in fg.g.edges(data=True) if d["kind"] == "arm"}
    assert arms[(n_out(s1), ("rout", s1))] == After(stmt(fg, OP_STORE, 1), guard=("%p1", False))
    assert arms[(n_out(s0), n_in(s1))] == Before(stmt(fg, OP_STORE, 1), guard=("%p1", False))
    # fences on the arm edges alone are credited after a rebuild (predicated, inside the run)
    out = apply(fg, [arms[(("rin", s0), n_in(s0))]])
    assert f"@%p1 {FENCE}" in out
    assert set(unfenced_pairs(rebuild(out))) == set()


def test_every_snippet_site_kind_is_covered():
    kinds = {type(s) for name in SNIPPETS for s in all_sites(build(name)).values()}
    assert kinds == {Before, After, Split, FallInto}


needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not found")

CASES = [(name, arch) for name, (_, archs) in sorted(SNIPPETS.items()) for arch in archs]


@needs_ptxas
@pytest.mark.parametrize("name,arch", CASES)
def test_fence_at_every_site_assembles_and_blocks(name, arch, tmp_path):
    """check_sites on the snippet: assembles, and the pairs left are exactly the residue."""
    path = tmp_path / f"{name}.ptx"
    path.write_text(kernel(SNIPPETS[name][0], arch))
    r = check_sites.check_file(path)
    assert r["ptxas"]["ok"], r["ptxas"]["stderr"]
    (e,) = r["entries"].values()
    assert r["ok"], e
    assert e["pairs_after"] == e["residue"] == (1 if name == "wgmma_group" else 0)
    assert r["fences_added"] >= 1


# ---- 4. corpus files (skipped if not built)

CORPUS = ["synthetic/fig2_none.sm_90a.ptx", "synthetic/fig2_none.sm_100a.ptx",
          "litmus/war.sm_90a.ptx", "triton/matmul_persistent_ws.sm_100a.ptx"]


def corpus(rel):
    path = ROOT / "corpus/out" / rel
    if not path.exists():
        pytest.skip(f"{rel} missing: run corpus/build.py")
    return path


@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a"])
def test_fig2_none_splits_share_trampolines(arch):
    """One trampoline per target label; on sm_90a the two critical edges into the join barrier's
    $L__BB0_21 (from lines 236 and 270) share one."""
    mod = parse_file(corpus(f"synthetic/fig2_none.{arch}.ptx"))
    fg = build_graph(mod, mod.function("fig2"))
    splits = [s for s in all_sites(fg).values() if isinstance(s, Split)]
    by_label = Counter(s.label for s in splits)
    if arch == "sm_90a":
        assert by_label["$L__BB0_21"] == 2
    out = apply(fg, splits)
    assert len(re.findall(r"^\s*\$fencecut_\d+:", out, re.M)) == len(by_label) < len(splits)
    assert out.count(FENCE) == len(by_label)


@needs_ptxas
@pytest.mark.parametrize("rel", CORPUS)
def test_corpus_file_fenced_everywhere(rel):
    r = check_sites.check_file(corpus(rel))
    assert r["ptxas"]["ok"], r["ptxas"]["stderr"]
    assert r["ok"], {n: e for n, e in r["entries"].items() if not e["ok"]}
    if rel.startswith("synthetic/"):
        assert all(e["pairs_after"] == 0 and e["pairs_before"] > 0 for e in r["entries"].values())
