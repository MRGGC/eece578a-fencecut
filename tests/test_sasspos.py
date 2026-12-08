"""SASS position check (plan D7.4): inserted fences land as MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S pairs
in the hand-off's scoreboard chain, and nothing else in the memory/sync order moves."""
import pathlib
import shutil

import pytest

from fencecut import sasslib, sasspos
from fencecut.edit import Editor
from fencecut.ptx import parse_file
from fencecut.toolchain import assemble, corpus_files, nvdisasm_functions, ptxas_command

ROOT = pathlib.Path(__file__).resolve().parents[1]
FENCE = "fence.proxy.async.shared::cta;"
needs_cuda = pytest.mark.skipif(any(shutil.which(t) is None for t in ("ptxas", "nvdisasm", "nvcc",
                                                                       "systemd-run")),
                                reason="CUDA tools or systemd-run not found")


# ---- on real SASS: one fence inserted before a TMA load of the litmus kernel war

@pytest.fixture(scope="module")
def war_builds(tmp_path_factory):
    cf = next(f for f in corpus_files(suites=["litmus"]) if f.name == "war" and f.arch == "sm_90a")
    argv = ptxas_command(cf)
    mod = parse_file(cf.path)
    f = mod.function("tl_war__none")
    out = tmp_path_factory.mktemp("sasspos")

    inserted = Editor(mod)
    inserted.insert_before(next(s for s in f.instrs() if s.op.startswith("cp.async.bulk.shared::cta.global")),
                           FENCE)
    removed = Editor(mod)
    removed.comment_out(next(s for s in f.instrs() if s.op == "fence.proxy.async.shared::cta"))
    builds = {}
    for name, text in (("in", mod.text), ("noop", Editor(mod).text()), ("inserted", inserted.text()),
                       ("removed", removed.text())):
        r = assemble(text, cf.arch, out, argv=argv, name=name)
        assert r.ok, r.stderr
        builds[name] = r.cubin
        builds[f"{name}_text"] = text
    return builds


@needs_cuda
def test_noop_edit_has_no_difference(war_builds):
    r = sasspos.check(war_builds["in"], war_builds["noop"], inserted={}, removed={})
    assert r.ok, r.problems
    assert r.per_function and all(v["inserted"] == v["removed"] == 0 and v["same_order"]
                                  for v in r.per_function.values())


@needs_cuda
def test_one_inserted_pair_in_the_chain(war_builds):
    r = sasspos.check(war_builds["in"], war_builds["inserted"], inserted={"tl_war__none": 1}, removed={})
    assert r.ok, r.problems
    v = r.per_function["tl_war__none"]
    assert (v["inserted"], v["removed"], v["same_order"]) == (1, 0, True)
    assert v["pairs_out"] == v["pairs_in"] + 1
    (c,) = v["chains"]
    assert c["status"] == "waits" and c["fence_waits_membar"]
    assert c["handoff_op"].startswith("UBLKCP")
    assert int(c["membar"], 16) < int(c["fence"], 16) <= int(c["waiter"], 16) <= int(c["handoff"], 16)
    others = {k: v for k, v in r.per_function.items() if k != "tl_war__none"}
    assert all(v["inserted"] == v["removed"] == 0 for v in others.values())


@needs_cuda
def test_one_removed_pair(war_builds):
    r = sasspos.check(war_builds["in"], war_builds["removed"], removed={"tl_war__none": 1})
    assert r.ok, r.problems
    v = r.per_function["tl_war__none"]
    assert (v["inserted"], v["removed"]) == (0, 1) and not v["chains"]


@needs_cuda
def test_expected_count_mismatch_is_a_problem(war_builds):
    r = sasspos.check(war_builds["in"], war_builds["inserted"], inserted={"tl_war__none": 2})
    assert not r.ok and any("expected 2" in p for p in r.problems)


@needs_cuda
def test_anchored_pair_in_place(war_builds):
    """The fence inserted before the bulk copy: its anchors (the last anchor above it in its
    block, the bulk copy after it) are the SASS neighbours of the new pair."""
    an = sasspos.anchors(war_builds["in_text"], war_builds["inserted_text"])
    (f,) = an["tl_war__none"].fences
    assert f.next.cls == "UBLKCP" and not f.dead and not f.trampoline
    assert all(not v.fences for k, v in an.items() if k != "tl_war__none")
    r = sasspos.check(war_builds["in"], war_builds["inserted"], removed={}, anchors=an)
    assert r.ok, r.problems
    v = r.per_function["tl_war__none"]
    assert (v["placed"], v["missing"], v["unanchored"], v["stray"]) == (1, 0, 0, [])
    (p,) = v["new_pairs"]
    assert (p["prev"], p["next"]) == (f.prev and f.prev.cls, "UBLKCP")
    assert v["sass_insns"][1] > v["sass_insns"][0] and v["fence_view_async"][1] == v["fence_view_async"][0] + 1


@needs_cuda
def test_anchored_pair_hoisted_on_real_sass(war_builds):
    """The real output SASS with the new pair moved above the anchor before it: same count,
    wrong place, so the anchored check fails (the count check does not; here the scoreboard chain
    happens to fail too, since the moved FENCE's next hand-off does not wait on it)."""
    an = sasspos.anchors(war_builds["in_text"], war_builds["inserted_text"])
    before = nvdisasm_functions(war_builds["in"])["tl_war__none"]
    after = nvdisasm_functions(war_builds["inserted"])["tl_war__none"]
    ok = sasspos.compare({"k": before}, {"k": after}, removed={}, anchors={"k": an["tl_war__none"]})
    assert ok.ok, ok.problems
    (new,) = ok.per_function["k"]["new_pairs"]
    k = next(i for i, x in enumerate(after) if hex(x.addr) == new["addr"])
    pair = after[k:k + 2]
    assert [x.op for x in pair] == [sasspos.MEMBAR, sasspos.FENCE]
    prev = sasspos._sass_prev(after, k)
    assert prev is not None
    rest = [x for x in after if x not in pair]
    hoisted = rest[:prev] + pair + rest[prev:]
    counted = sasspos.compare({"k": before}, {"k": hoisted}, inserted={"k": 1}, removed={})
    assert not any("pairs" in p or "order differs" in p for p in counted.problems), counted.problems
    r = sasspos.compare({"k": before}, {"k": hoisted}, removed={}, anchors={"k": an["tl_war__none"]})
    assert not r.ok and any("not in place" in p for p in r.problems), r.problems
    assert r.per_function["k"]["missing"] == 1


# ---- on hand-made instruction lists

def insn(addr: int, text: str, wr: int = 7, rd: int = 7, wait: list[int] = ()) -> sasslib.Insn:
    ctrl = (wr << 5) | (rd << 8) | (sum(1 << b for b in wait) << 11)
    return sasslib.make_insn(addr, text, ctrl << sasslib.CTRL_SHIFT)


def program(*rows) -> list[sasslib.Insn]:
    return [insn(0x10 * k, *row) if isinstance(row, tuple) else insn(0x10 * k, row) for k, row in enumerate(rows)]


BEFORE = program("STS [R1], R2", ("FENCE.VIEW.ASYNC.S",), "SYNCS.EXCH.64 URZ, [UR4], UR6",
                 "IADD3 R3, R3, 0x1, RZ", "ELECT P0, URZ, PT", "UBLKCP.S.G [UR8], [UR4], UR7", "EXIT")


def test_ptxas_init_fence_is_not_a_pair():
    r = sasspos.compare({"k": BEFORE}, {"k": BEFORE})
    assert r.ok and r.per_function["k"]["pairs_in"] == 0


@pytest.mark.parametrize("waiter, status", [("ELECT", "waits"), ("UBLKCP", "waits"), (None, "not-waited")])
def test_chain_status(waiter, status):
    after = program("STS [R1], R2", ("FENCE.VIEW.ASYNC.S",), "SYNCS.EXCH.64 URZ, [UR4], UR6",
                    ("MEMBAR.ALL.CTA", 7, 1), ("FENCE.VIEW.ASYNC.S", 2, 7, [1]),
                    ("IADD3 R3, R3, 0x1, RZ",),
                    ("ELECT P0, URZ, PT", 7, 7, [2] if waiter == "ELECT" else []),
                    ("UBLKCP.S.G [UR8], [UR4], UR7", 7, 7, [2] if waiter == "UBLKCP" else []), "EXIT")
    r = sasspos.compare({"k": BEFORE}, {"k": after}, inserted={"k": 1})
    (c,) = r.per_function["k"]["chains"]
    assert c["status"] == status and c["fence_sb"] == 2 and c["fence_waits_membar"]
    assert c["handoff_op"] == "UBLKCP.S.G"
    assert r.ok == (status == "waits"), r.problems


def test_chain_follows_unconditional_branch_and_no_scoreboard():
    """The walk jumps over the BAR.SYNC that the unconditional BRA skips."""
    tail = ["BRA `(.L_x_1)", "BAR.SYNC 0x0", "IADD3 R3, R3, 0x1, RZ", "ELECT P0, URZ, PT",
            "UBLKCP.S.G [UR8], [UR4], UR7", "EXIT"]
    before = program("STS [R1], R2", *tail)
    after = program("STS [R1], R2", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", *tail)
    before[1].target, after[3].target = before[3].addr, after[5].addr
    r = sasspos.compare({"k": before}, {"k": after})
    (c,) = r.per_function["k"]["chains"]
    assert c["status"] == "no-scoreboard" and c["handoff_op"] == "UBLKCP.S.G"
    assert r.ok


def test_reordered_memory_op_is_a_problem():
    after = program("STS [R1], R2", ("FENCE.VIEW.ASYNC.S",), "SYNCS.EXCH.64 URZ, [UR4], UR6",
                    "IADD3 R3, R3, 0x1, RZ", "ELECT P0, URZ, PT", "UBLKCP.S.G [UR8], [UR4], UR7",
                    "STS [R1], R5", "EXIT")
    swapped = [BEFORE[1], BEFORE[2], BEFORE[0]] + BEFORE[3:]
    for out in (after, swapped):
        r = sasspos.compare({"k": BEFORE}, {"k": out})
        assert not r.ok and "order differs" in r.problems[0]


def test_missing_function_is_a_problem():
    r = sasspos.compare({"k": BEFORE, "j": BEFORE}, {"k": BEFORE})
    assert not r.ok and r.problems == ["j: only in the input SASS"]


# ---- position (anchors): hand-made instruction lists and anchors

STS, BAR, LDS = "STS.128 [R2], R4", "BAR.SYNC.DEFER_BLOCKING 0x0", "LDS R5, [R2]"
M, F = "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S"


def fence(line=10, prev="STS", nxt="BAR", gap=None, **kw) -> sasspos.FenceAnchors:
    a = lambda cls, ln: None if cls is None else sasspos.Anchor(cls, ln, cls.lower())
    return sasspos.FenceAnchors(line, "fence.proxy.async.shared::cta", prev=a(prev, line - 1),
                                next=a(nxt, line + 1), gap=gap or (line - 1, line + 1), **kw)


def run(before, after, *fences, removed=None):
    return sasspos.compare({"k": program(*before)}, {"k": program(*after)}, removed=removed or {},
                           anchors={"k": sasspos.FunctionAnchors(list(fences))})


def test_e18_hoisted_fence_fails_only_with_anchors():
    """The advisor's e18: count plus chain passes a fence hoisted above the store it orders."""
    hoisted = (M, F, STS, BAR)
    assert sasspos.compare({"k": program(STS, BAR)}, {"k": program(*hoisted)}, inserted={"k": 1},
                           removed={}).ok
    r = run((STS, BAR), hoisted, fence())
    assert not r.ok
    assert any("not in place" in p for p in r.problems) and any("gap of no inserted fence" in p for p in r.problems)
    v = r.per_function["k"]
    assert (v["missing"], v["placed"], len(v["stray"])) == (1, 0, 1)
    assert (v["new_pairs"][0]["prev"], v["new_pairs"][0]["nexts"]) == (sasspos.START, ["STS"])


def test_e18_fence_in_place_passes():
    r = run((STS, BAR), (STS, M, F, BAR), fence())
    assert r.ok, r.problems
    v = r.per_function["k"]
    assert (v["placed"], v["missing"], v["inserted"], v["stray"]) == (1, 0, 1, [])
    assert v["anchors"][0]["prev"]["class"] == "STS" and v["anchors"][0]["status"] == "placed"


def test_fence_sunk_below_the_barrier_fails():
    r = run((STS, BAR, "UBLKCP.S.G [UR8], [UR4], UR7"), (STS, BAR, M, F, "UBLKCP.S.G [UR8], [UR4], UR7"),
            fence())
    assert not r.ok and r.per_function["k"]["missing"] == 1


def test_two_fences_in_one_gap_may_become_one_pair():
    one_gap = (fence(10), fence(11, gap=(9, 11)))
    r = run((STS, BAR), (STS, M, F, BAR), *one_gap)
    assert r.ok, r.problems
    assert sorted(a["status"] for a in r.per_function["k"]["anchors"]) == ["merged", "placed"]
    r = run((STS, BAR), (STS, M, F, M, F, BAR), *one_gap)
    assert r.ok and r.per_function["k"]["placed"] == 2
    # two gaps with the same anchor classes need two pairs
    two_gaps = (fence(10, gap=(9, 11)), fence(20, gap=(19, 21)))
    r = run((STS, BAR, STS, BAR), (STS, M, F, BAR, STS, BAR), *two_gaps)
    assert not r.ok and r.per_function["k"]["missing"] == 1
    assert run((STS, BAR, STS, BAR), (STS, M, F, BAR, STS, M, F, BAR), *two_gaps).ok


def test_more_pairs_than_fences_is_a_problem():
    r = run((STS, BAR), (STS, M, F, M, F, BAR), fence())
    assert not r.ok and len(r.per_function["k"]["stray"]) == 1


def test_fence_sharing_a_gap_with_an_input_fence():
    """ptxas may keep the input's pair for both; a hoisted fence still shows as a stray pair."""
    before = (STS, M, F, BAR)
    r = run(before, before, fence(existing=True))
    assert r.ok and r.per_function["k"]["anchors"][0]["status"] == "merged"
    r = run(before, (M, F, STS, M, F, BAR), fence(existing=True))
    assert not r.ok and r.per_function["k"]["stray"]


def test_unanchored_fence_is_counted_not_failed():
    r = run((STS, BAR), (STS, M, F, BAR), fence(prev=None, nxt=None))
    assert r.ok, r.problems
    assert (r.per_function["k"]["unanchored"], r.per_function["k"]["missing"]) == (0 + 1, 0)
    r = run((STS, BAR), (STS, BAR), fence(prev=None, nxt=None))      # dropped: no pair at all
    assert not r.ok and r.per_function["k"]["missing"] == 1


def test_one_sided_anchor():
    assert run((STS, BAR), (STS, M, F, BAR), fence(prev=None)).ok
    assert not run((STS, BAR), (STS, BAR, M, F), fence(prev=None)).ok


def test_dead_fence_may_vanish():
    r = run((STS, BAR), (STS, BAR), fence(dead=True))
    assert r.ok and r.per_function["k"]["dead"] == 1


def test_soft_reorder_is_reported_not_failed():
    """matmul_persistent_subtile defensive: an LDTM rescheduled past STS.128s between the same
    synchronization ops."""
    ldtm = "LDTM.x64 R4, tmem[UR4+0x80]"
    r = sasspos.compare({"k": program(ldtm, STS, STS, M, F, BAR)}, {"k": program(STS, ldtm, STS, M, F, BAR)},
                        inserted={}, removed={})
    assert r.ok, r.problems
    v = r.per_function["k"]
    assert not v["same_order"] and len(v["reordered"]) == 1 and "LDTM" in v["reordered"][0]["output"]


def test_soft_op_crossing_a_pair_is_a_problem():
    r = sasspos.compare({"k": program(STS, M, F, LDS, BAR)}, {"k": program(STS, LDS, M, F, BAR)},
                        inserted={}, removed={})
    assert not r.ok and r.per_function["k"]["removed"] == 1 and r.per_function["k"]["inserted"] == 1


def test_fence_must_wait_on_membar():
    after = program(STS, ("MEMBAR.ALL.CTA", 7, 1), ("FENCE.VIEW.ASYNC.S", 2, 7, []), (BAR, 7, 7, [2]))
    r = sasspos.compare({"k": program(STS, BAR)}, {"k": after}, inserted={"k": 1}, removed={})
    assert not r.ok and any("MEMBAR's scoreboard" in p for p in r.problems)


# ---- anchors() on PTX text

PTX_IN = """.version 8.0
.target sm_90a
.address_size 64

.visible .entry k(.param .u64 k_p)
{
\t.reg .pred %p<4>;
\t.reg .b32 %r<8>;
\t.reg .b64 %rd<4>;
\t.shared .align 16 .b8 smem[1024];
\tld.param.u64 %rd1, [k_p];
\tmov.u32 %r1, smem;
\tmov.pred %p3, 0;
\tsetp.eq.u32 %p1, %r2, 0;
\tst.shared.u32 [%r1], %r2;
\tbar.sync 0;
\t@%p1 bra L1;
\tst.shared.u32 [%r1+4], %r2;
L1:
\tcp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;
\t@%p3 cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;
\tret;
}
"""


def test_anchors_from_ptx():
    """Before (in-block), FallInto (across the conditional branch), Split trampoline (no anchor above;
    the target block's first anchor after) and a dead guard."""
    out = (PTX_IN
           .replace("\tbar.sync 0;", "\tfence.proxy.async.shared::cta;\n\tbar.sync 0;")
           .replace("\t@%p1 bra L1;\n", "\t@%p1 bra $fencecut_1;\n\tfence.proxy.async.shared::cta;\n")
           .replace("L1:\n", "\tbra.uni L1;\n$fencecut_1:\n\tfence.proxy.async.shared::cta;\n\tbra.uni L1;\nL1:\n")
           .replace("\t@%p3 cp.async", "\t@%p3 fence.proxy.async.shared::cta;\n\t@%p3 cp.async"))
    (fa,) = sasspos.anchors(PTX_IN, out).values()
    got = [(f.prev and f.prev.cls, f.next and f.next.cls, f.trampoline, f.dead) for f in fa.fences]
    assert got == [("STS", "BAR", False, False), ("BAR", "STS", False, False),
                   (None, "UBLKCP", True, False), ("UBLKCP", None, False, True)]
    assert len({f.gap for f in fa.fences}) == 4
    assert sasspos.anchors(PTX_IN, PTX_IN.replace("st.shared.u32 [%r1+4]", "st.shared.u32 [%r1+8]")) == {}


def test_ptx_and_sass_classes():
    from fencecut.ptx import parse
    body = ["bar.sync 0", "barrier.cluster.arrive", "mbarrier.init.shared::cta.b64 [%r1], 1",
            "mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], %r2",
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r1], 16",
            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r3}], [%r4]",
            "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r2, %r3}], [%r1]",
            "cp.async.bulk.commit_group", "wgmma.fence.sync.aligned", "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r1]",
            "ld.shared.v4.b32 {%r1, %r2, %r3, %r4}, [%r5]", "st.shared::cluster.u32 [%r1], %r2",
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r1, %r2, %r3, %r4}, [%r5]", "ld.global.u32 %r1, [%rd1]",
            "bar.warp.sync -1"]
    mod = parse(".version 8.0\n.target sm_90a\n.visible .entry k()\n{\n" + "".join(f"\t{b};\n" for b in body) + "}\n")
    assert [sasspos.ptx_class(s) for s in mod.functions[0].instrs()] == [
        "BAR", "UCGABAR_ARV", "SYNCS.EXCH", "SYNCS.PHASECHK", "SYNCS.ARRIVE", "UTMALDG", "UTMASTG", None,
        "WARPGROUP.ARRIVE", "UTCBAR", "LDS", None, "LDSM", None, None]
    sass = ["BAR.SYNC.DEFER_BLOCKING 0x0", "SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [UR4], RZ", "UTMALDG.2D [UR8], [UR4]",
            "HGMMA.64x128x16.F32 R24, gdesc[UR4], R24", "UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR8], tmem[UR9], idesc[UR10], UPT",
            "STS.128 [R1], R4", "LDSM.16.M88.4 R4, [R1]", "LDTM.x64 R4, tmem[UR4]", "STSM.16.M88.4 [R1], R4"]
    assert [sasspos.sass_class(x) for x in program(*sass)] == [
        "BAR", "SYNCS.ARRIVE", "UTMALDG", "GMMA", "UTCMMA", "STS", "LDSM", None, "STSM"]


# ---- corpus gate regressions (2026-12-04): conditional uniform branches, cp.async.mbarrier.arrive,
#      anchors reached only on some paths

def test_uniform_predicate_branch_is_conditional():
    """`BRA.U UP0, L` jumps only where UP0 holds (gla.sm_100a: the walk from the pair took the jump
    into a loop and never reached the BAR)."""
    g = lambda t: sasspos._guarded(program(t)[0])
    assert g("BRA.U UP0, `(.L_x_1)") and g("@P0 BRA `(.L_x_1)") and g("@!P2 EXIT")
    assert not g("BRA `(.L_x_1)") and not g("@PT BRA `(.L_x_1)") and not g("EXIT")
    after = program(STS, M, F, "BRA.U UP0, `(.L_x_0)", BAR, "EXIT")
    after[3].target = after[0].addr
    before = program(STS, "BRA.U UP0, `(.L_x_0)", BAR, "EXIT")
    before[1].target = before[0].addr
    r = sasspos.compare({"k": before}, {"k": after}, removed={},
                        anchors={"k": sasspos.FunctionAnchors([fence()])})
    assert r.ok, r.problems
    assert r.per_function["k"]["new_pairs"][0]["nexts"] == ["BAR", "STS"]


def test_cp_async_mbarrier_arrive_starts_with_syncs_arrive():
    """mpa_ca_mbar: cp.async.mbarrier.arrive lowers to SYNCS.ARRIVE.TRANS64.RED.A0T1 (the pending
    count), then ARRIVES.LDGSTSBAR."""
    arrive = ("SYNCS.ARRIVE.TRANS64.RED.A0T1 RZ, [UR30], RZ", "ARRIVES.LDGSTSBAR.64.TRANSCNT [UR30]")
    f = fence(nxt="ARRIVES")
    assert run((STS,) + arrive, (STS, M, F) + arrive, f).ok
    assert not run((STS,) + arrive, (M, F, STS) + arrive, f).ok


PTX_BRANCH = PTX_IN.replace("\tbar.sync 0;\n", "\tbar.sync 0;\n\tfence.proxy.async.shared::cta;\n")


def test_anchors_on_every_path_after_the_fence():
    """A fence before a conditional branch: the first anchor is the STS on the fall-through path,
    the bulk copy on the taken one; a pair whose context has either fits."""
    (fa,) = sasspos.anchors(PTX_IN, PTX_BRANCH).values()
    (f,) = fa.fences
    assert (f.prev.cls, f.next.cls, f.nexts()) == ("BAR", "STS", frozenset({"STS", "UBLKCP"}))
    blk = "UBLKCP.S.G [UR8], [UR4], UR7"
    before = program(STS, BAR, "@P0 BRA `(.L_x_1)", STS, blk, "EXIT")
    after = program(STS, BAR, M, F, "@P0 BRA `(.L_x_1)", STS, blk, "EXIT")
    before[2].target, after[4].target = before[4].addr, after[6].addr
    assert sasspos.compare({"k": before}, {"k": after}, removed={}, anchors={"k": fa}).ok
    hoisted = program(STS, M, F, BAR, "@P0 BRA `(.L_x_1)", STS, blk, "EXIT")
    hoisted[4].target = hoisted[6].addr
    assert not sasspos.compare({"k": before}, {"k": hoisted}, removed={}, anchors={"k": fa}).ok


def test_constant_true_guard_is_a_jump():
    """`@!%p3 bra` with %p3 constant false always jumps (attn_fwd_causal's skipWait)."""
    ptx = PTX_IN.replace("\t@%p1 bra L1;\n\tst.shared.u32 [%r1+4], %r2;\n",
                         "\t@!%p3 bra L1;\n\tst.shared.u32 [%r1+4], %r2;\n")
    out = ptx.replace("\tbar.sync 0;\n", "\tbar.sync 0;\n\tfence.proxy.async.shared::cta;\n")
    (fa,) = sasspos.anchors(ptx, out).values()
    assert fa.fences[0].nexts() == frozenset({"UBLKCP"})
