"""The statement diff (plan D7.2): every edit Editor makes for fencecut passes, anything else fails."""
import pathlib

import pytest

from fencecut.edit import Editor
from fencecut.ptx import parse
from fencecut.verify import statement_diff

ROOT = pathlib.Path(__file__).resolve().parents[1]
WAR = ROOT / "corpus" / "out" / "litmus" / "war.sm_90a.ptx"
FENCE = "fence.proxy.async.shared::cta;"


@pytest.fixture(scope="module")
def war() -> str:
    return WAR.read_text()


def entry(mod, name="tl_war__none"):
    return mod.function(name)


def first(func, pred):
    return next(s for s in func.instrs() if pred(s))


def edited(text, edit) -> str:
    mod = parse(text)
    ed = Editor(mod)
    edit(mod, ed)
    return ed.text()


def kernel(body: str, target: str = "sm_90a") -> str:
    return (f".version 9.5\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n{{\n{body}}}\n")


def accepted(original, new, **counts):
    r = statement_diff(original, new)
    assert r.ok, r.problems
    for k, v in counts.items():
        assert getattr(r, k) == v, (k, r)
    return r


def rejected(original, new, *words):
    r = statement_diff(original, new)
    assert not r.ok
    text = "\n".join(r.problems)
    for w in words:
        assert w in text, text
    return r


# ---- accepted

def test_identity(war):
    accepted(war, war, inserted=0, commented=0, split=0, trampolines=0, retargeted=0)


def test_insert_fences(war):
    def edit(mod, ed):
        f = entry(mod)
        tma = first(f, lambda s: s.op.startswith("cp.async.bulk.shared::cta.global"))
        ed.insert_before(tma, FENCE)
        ed.insert_after(tma, "@!%p1 " + FENCE)
        ed.insert_after(f.instrs()[0], "@%p2 " + FENCE)
    accepted(war, edited(war, edit), inserted=3)


def test_comment_out_fence(war):
    def edit(mod, ed):
        ed.comment_out(first(entry(mod), lambda s: s.op == "fence.proxy.async.shared::cta"))
    new = edited(war, edit)
    assert "/* removed by fencecut: fence.proxy.async.shared::cta; */" in new
    accepted(war, new, commented=1, inserted=0)


def test_comment_out_and_insert_next_to_it(war):
    """A new fence inserted just after the statement before a removed one lands before the comment."""
    def edit(mod, ed):
        f = entry(mod)
        fence = first(f, lambda s: s.op == "fence.proxy.async.shared::cta")
        ed.comment_out(fence)
        ed.insert_after(f.stmts[fence.idx - 1], FENCE)
    accepted(war, edited(war, edit), commented=1, inserted=1)


def split_branch(war, falls_through: bool):
    mod = parse(war)
    f = entry(mod)
    for b in f.instrs():
        if b.base != "bra" or b.pred is None:
            continue
        label = f.stmts[f.resolve_label(b.operands[0], b.scope)]
        if Editor._can_fall_into(f, label) == falls_through:
            ed = Editor(mod)
            fresh = ed.split_edge(b, b.operands[0], [FENCE])
            return ed.text(), fresh
    pytest.skip("no such branch")


@pytest.mark.parametrize("falls_through", [True, False])
def test_split_edge(war, falls_through):
    new, fresh = split_branch(war, falls_through)
    assert (new.count("bra.uni") - war.count("bra.uni")) == (2 if falls_through else 1)
    accepted(war, new, inserted=1, trampolines=1, retargeted=1)


def test_split_edges_shared_trampoline(war):
    def edit(mod, ed):
        f = entry(mod)
        by_target = {}
        for b in f.instrs():
            if b.base == "bra":
                by_target.setdefault(f.resolve_label(b.operands[0], b.scope), []).append(b)
        branches = next(bs for bs in by_target.values() if len(bs) >= 2)
        ed.split_edges(branches, branches[0].operands[0], [FENCE, "@%p1 " + FENCE])
        return len(branches)
    mod = parse(war)
    ed = Editor(mod)
    n = edit(mod, ed)
    accepted(war, ed.text(), inserted=2, trampolines=1, retargeted=n)


JUMP_TABLE = """\
	.reg .b32 %r<4>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [k_in];
	ld.param.u64 %rd2, [k_out];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	ld.global.u32 %r2, [%rd3];
ts: .branchtargets L0, L1, L2;
	brx.idx %r2, ts;
L0:
	mov.u32 %r3, 10;
	bra.uni END;
L1:
	mov.u32 %r3, 11;
	fence.proxy.async;
L2:
	mov.u32 %r3, 12;
END:
	st.global.u32 [%rd4], %r3;
	ret;
"""


def test_jump_table_and_f4_split():
    src = kernel(JUMP_TABLE)

    def edit(mod, ed):
        f = mod.functions[0]
        brx = first(f, lambda s: s.base == "brx")
        ed.split_edge(brx, "L1", [FENCE])
        ed.split_edge(brx, "L2", [FENCE])     # L2 can be fallen into: a jump-over bra too
        ed.replace(first(f, lambda s: s.op == "fence.proxy.async"),
                   [FENCE, "fence.proxy.async.global;"])
    new = edited(src, edit)
    assert ".branchtargets L0, $fencecut_1, $fencecut_2;" in new
    accepted(src, new, inserted=2, trampolines=2, retargeted=2, split=1)


# ---- rejected

def test_changed_operand(war):
    new = war.replace("cp.async.bulk.wait_group.read 1;", "cp.async.bulk.wait_group.read 2;", 1)
    assert new != war
    rejected(war, new, "tl_war__none", "wait_group.read 1")


def test_deleted_statement(war):
    mod = parse(war)
    s = first(entry(mod), lambda s: s.op.startswith("st.shared"))
    rejected(war, war[:s.start] + war[s.end:], "tl_war__none", "deleted", s.text)


def test_deleted_fence_without_comment(war):
    mod = parse(war)
    s = first(entry(mod), lambda s: s.op == "fence.proxy.async.shared::cta")
    rejected(war, war[:s.start] + war[s.end:], "deleted")


def test_moved_statement(war):
    mod = parse(war)
    f = entry(mod)
    instrs = f.instrs()
    k = next(k for k, s in enumerate(instrs) if s.op.startswith("st.shared"))
    x, y = instrs[k], instrs[k + 1]
    assert x.text != y.text
    new = war[:x.start] + war[y.start:y.end] + war[x.end:y.start] + war[x.start:x.end] + war[y.end:]
    rejected(war, new, "tl_war__none")


def test_inserted_non_fence(war):
    for line in ("membar.cta;", "fence.proxy.async.global;", "fence.proxy.async;", "bra.uni $L__BB0_1;"):
        def edit(mod, ed):
            ed.insert_before(first(entry(mod), lambda s: s.op.startswith("cp.async.bulk")), line)
        rejected(war, edited(war, edit), "inserted", line.rstrip(";"))


def test_comment_hiding_a_non_fence(war):
    def edit(mod, ed):
        ed.comment_out(first(entry(mod), lambda s: s.op.startswith("st.shared")))
    rejected(war, edited(war, edit), "removed by fencecut")


def test_comment_hiding_more_than_the_fence(war):
    mod = parse(war)
    f = entry(mod)
    fence = first(f, lambda s: s.op == "fence.proxy.async.shared::cta")
    nxt = f.stmts[fence.idx + 1]
    new = (war[:fence.start] + "/* removed by fencecut: " + war[fence.start:nxt.end] + " */"
           + war[nxt.end:])
    rejected(war, new)


def test_retarget_to_another_label(war):
    """A branch pointed at a fresh label whose block jumps somewhere else."""
    new, fresh = split_branch(war, falls_through=False)
    # the trampoline now jumps to a different label than the branch's original one
    tramp_end = new.index(f"{fresh}:")
    head, tail = new[:tramp_end], new[tramp_end:]
    bra = tail.index("bra.uni ")
    end = tail.index(";", bra)
    new = head + tail[:bra] + "bra.uni $L__BB0_1" + tail[end:]
    rejected(war, new)


def test_jump_over_skipping_code(war):
    """An inserted bra.uni + trampoline before a statement that is not the bra's target."""
    mod = parse(war)
    f = entry(mod)
    label = next(s for s in f.stmts if s.kind == "label")
    s = first(f, lambda s: s.op.startswith("st.shared"))
    block = f"bra.uni {label.label};\n$fencecut_9:\n{FENCE}\nbra.uni {label.label};\n"
    rejected(war, war[:s.start] + block + war[s.start:])


def test_outside_text_changed(war):
    rejected(war, war.replace(".address_size 64", ".address_size 64\n.global .b32 g;", 1), "outside")


# ---- advisor review of D7.2 (2026-12-04): regressions

FENCES = """\
	.reg .b32 %r<4>;
	.reg .pred %p<3>;
	mov.u32 %r1, 0;
	setp.ne.u32 %p1, %r1, 0;
	st.shared.u32 [%r1], %r1;
	fence.proxy.async.shared::cta;
	fence.proxy.async.shared::cta;
	bar.sync 0;
	@%p1 fence.proxy.async.shared::cta;
	fence.proxy.async.global;
	fence.proxy.async.shared::cluster;
	@%p1 fence.proxy.async;
	fence.proxy.async::generic.release.sync_restrict::shared::cluster.cluster;
	ret;
"""


def fence_stmts(mod, op="fence.proxy.async.shared::cta"):
    return [s for s in mod.functions[0].instrs() if s.op == op]


@pytest.mark.parametrize("which", [0, 1])
def test_one_of_two_identical_fences_removed(which):
    """Item 1: `F; F` with one of them commented out (the first is kept when pinned, e.g.)."""
    src = kernel(FENCES)
    new = edited(src, lambda mod, ed: ed.comment_out(fence_stmts(mod)[which]))
    accepted(src, new, commented=1, inserted=0)


def test_two_identical_fences_removed_and_copy_inserted():
    """Item 1, the other alignment: `F; F` -> `F; /* F */; /* F */` (a fence put before both)."""
    src = kernel(FENCES)

    def edit(mod, ed):
        a, b = fence_stmts(mod)[:2]
        ed.insert_before(a, FENCE)
        ed.comment_out(a)
        ed.comment_out(b)
    accepted(src, edited(src, edit), commented=2, inserted=1)


def test_two_identical_fences_one_removed_one_added_after():
    src = kernel(FENCES)

    def edit(mod, ed):
        a, b = fence_stmts(mod)[:2]
        ed.comment_out(a)
        ed.insert_after(b, "@!%p1 " + FENCE)
    accepted(src, edited(src, edit), commented=1, inserted=1)


def test_two_identical_fences_both_deleted_is_rejected():
    src = kernel(FENCES)
    mod = parse(src)
    a, b = fence_stmts(mod)[:2]
    rejected(src, src[:a.start] + f"/* removed by fencecut: {FENCE} */" + src[b.end:], "deleted")


def test_place_optimize_kept_fence_then_identical_removed_fence():
    """Item 1 end to end (advisor e17): the first fence is pinned (mbarrier.init neighbour), the
    second is owned and removed."""
    import test_place as T
    src = T.kernel([T.ST, T.INIT, T.PAD[0], T.PAD[1], T.FENCE, T.FENCE, T.BAR, "@!%p1 bra END;",
                    T.TMA_STORE, "END:", "ret;"])
    out, res = T.placed(src, "relaxed", "optimize")
    assert res.removed and res.pinned
    r = accepted(src, out, commented=len(res.removed), inserted=len(res.added))
    assert r.per_function[res.entry]["commented"] == len(res.removed)


@pytest.mark.parametrize("pred", ["", "@%p1 "])
def test_f4_split_global_only(pred):
    """Item 2: an unqualified fence replaced by `.global` alone (its cta half not re-chosen),
    with the original predicate or none."""
    src = kernel(FENCES.replace("@%p1 fence.proxy.async;", f"{pred}fence.proxy.async;"))
    for guard in sorted({pred, ""}):
        new = edited(src, lambda mod, ed: ed.replace(fence_stmts(mod, "fence.proxy.async")[0],
                                                     [guard + "fence.proxy.async.global;"]))
        accepted(src, new, split=1, inserted=0, commented=0)


def test_f4_split_global_only_wrong_predicate_or_cta_only_is_rejected():
    src = kernel(FENCES)
    for line in ("@!%p1 fence.proxy.async.global;", "@%p2 fence.proxy.async.global;",
                 "@%p1 " + FENCE, "@%p1 fence.proxy.async.shared::cluster;"):
        new = edited(src, lambda mod, ed: ed.replace(fence_stmts(mod, "fence.proxy.async")[0], [line]))
        rejected(src, new, "fence.proxy.async")


def test_place_optimize_split_without_cta_half():
    """Item 2 end to end (advisor e4, E5): the split fence's cta half is not re-chosen."""
    import test_place as T
    src = T.kernel(["@%p1 bra ISSUE;", T.ST, "fence.proxy.async;", T.ARRIVE, "ret;",
                    "ISSUE:", "add.u32 %r10, %r10, 1;", *T.wait("WAIT"), T.TMA_STORE, "ret;"])
    out, res = T.placed(src, "relaxed", "optimize", keep_unqualified=False)
    assert res.split and set(res.split) <= set(res.removed)
    assert "fence.proxy.async.global;" in out and "fence.proxy.async;" not in out
    accepted(src, out, split=len(res.split), commented=0, inserted=len(res.added))


def test_original_already_holds_removal_comment(war):
    """Item 3: fencecut run on its own output. The comment already in the input is not a
    statement: it matches itself and is not counted again."""
    def first_edit(mod, ed):
        ed.comment_out(first(entry(mod, "tl_war__pf_r"), lambda s: s.op == "fence.proxy.async.shared::cta"))
    once = edited(war, first_edit)

    def second_edit(mod, ed):
        f = entry(mod, "tl_war__pf_r")
        fence = first(f, lambda s: s.op == "fence.proxy.async.shared::cta")   # the other one
        ed.comment_out(fence)
        ed.insert_after(f.stmts[fence.idx - 1], FENCE)
    twice = edited(once, second_edit)
    assert twice.count("/* removed by fencecut:") == 2
    r = accepted(once, twice, commented=1, inserted=1)
    assert r.per_function["tl_war__pf_r"] == dict(inserted=1, commented=1, split=0, trampolines=0,
                                                  retargeted=0)
    accepted(once, once, commented=0, inserted=0)
    # a comment already in the input may be dropped (comments are not statements)
    mod = parse(once)
    k = once.index("/* removed by fencecut:")
    accepted(once, once[:k] + once[once.index("*/", k) + 2:], commented=0)


def test_original_removal_comment_next_to_identical_fence():
    """Item 3: `/* removed: F */ F` in the input, F commented out now."""
    src = edited(kernel(FENCES), lambda mod, ed: ed.comment_out(fence_stmts(mod)[0]))
    new = edited(src, lambda mod, ed: ed.comment_out(fence_stmts(mod)[0]))
    assert new.count(f"/* removed by fencecut: {FENCE} */") == 2
    accepted(src, new, commented=1, inserted=0)


def test_place_optimize_on_own_output():
    """Item 3 end to end (advisor e16): optimize on fencecut's own optimize / repair output."""
    import test_place as T
    src = T.kernel([T.ST, T.BAR, "cp.async.bulk.wait_group 0;", T.FENCE, T.FENCE, T.TMA_STORE, "ret;"])
    out, res = T.placed(src, "relaxed", "optimize")
    accepted(src, out)
    for name in ("unmarked", "hoist"):
        out1, _ = T.placed(T.SNIPPETS[name], "at-use", "repair")
        out2, res2 = T.placed(out1, "relaxed", "optimize")
        accepted(out1, out2, commented=len(set(res2.removed) - set(res2.split)))
        out3, _ = T.placed(out2, "relaxed", "optimize")
        accepted(out2, out3)


@pytest.mark.parametrize("op", ["fence.proxy.async.global", "fence.proxy.async.shared::cluster",
                                "fence.proxy.async"])
def test_comment_out_other_fences_is_rejected(op):
    """Item 4: only `.shared::cta` fences may be commented out."""
    src = kernel(FENCES)
    new = edited(src, lambda mod, ed: ed.comment_out(fence_stmts(mod, op)[0]))
    rejected(src, new, "removed by fencecut", op)


def test_comment_out_one_way_fence_is_rejected(war):
    def edit(mod, ed):
        ed.comment_out(first(entry(mod, "tl_war__uni"), lambda s: s.op.startswith("fence.proxy.async::")))
    rejected(war, edited(war, edit), "tl_war__uni", "removed by fencecut", "fence.proxy.async::generic")


def test_comment_out_predicated_cta_fence():
    src = kernel(FENCES)
    new = edited(src, lambda mod, ed: ed.comment_out(
        next(s for s in fence_stmts(mod) if s.pred == "%p1")))
    assert "/* removed by fencecut: @%p1 fence.proxy.async.shared::cta; */" in new
    accepted(src, new, commented=1)


def test_per_function_counts(war):
    """Item 5: per-function counts, summing to the totals."""
    def edit(mod, ed):
        ed.comment_out(first(entry(mod, "tl_war__pf_r"), lambda s: s.op == "fence.proxy.async.shared::cta"))
        f = entry(mod, "tl_war__pf_p")
        ed.insert_before(first(f, lambda s: s.op.startswith("cp.async.bulk")), FENCE)
        ed.insert_after(f.instrs()[0], FENCE)
        b = next(b for b in entry(mod).instrs() if b.base == "bra" and b.pred is not None)
        ed.split_edge(b, b.operands[0], [FENCE])
    r = accepted(war, edited(war, edit), inserted=3, commented=1, trampolines=1, retargeted=1)
    zero = dict(inserted=0, commented=0, split=0, trampolines=0, retargeted=0)
    assert set(r.per_function) == {f.name for f in parse(war).functions}
    assert r.per_function["tl_war__pf_r"] == {**zero, "commented": 1}
    assert r.per_function["tl_war__pf_p"] == {**zero, "inserted": 2}
    assert r.per_function["tl_war__none"] == {**zero, "inserted": 1, "trampolines": 1, "retargeted": 1}
    assert all(c == zero for n, c in r.per_function.items()
               if n not in ("tl_war__pf_r", "tl_war__pf_p", "tl_war__none"))
    for k in ("inserted", "commented", "split", "trampolines", "retargeted"):
        assert sum(c[k] for c in r.per_function.values()) == getattr(r, k)


def test_per_function_counts_match_entry_results():
    """Item 5 end to end: the per-function counts against place_module's EntryResults."""
    import test_place as T
    out, res = T.placed(T.SNIPPETS["optimize"], "relaxed", "optimize")
    r = accepted(T.SNIPPETS["optimize"], out)
    c = r.per_function[res.entry]
    assert c["commented"] == len(set(res.removed) - set(res.split)) and c["commented"] > 0
    assert c["inserted"] == len(res.added) and c["split"] == len(res.split)


SPLIT_RUN = FENCES.replace("\t@%p1 fence.proxy.async;\n", "\tfence.proxy.async;\n\tfence.proxy.async.shared::cta;\n")


@pytest.mark.parametrize("lines,counts", [
    (["fence.proxy.async.global;"], dict(split=1, inserted=0)),              # global-only, F kept
    ([FENCE, "fence.proxy.async.global;"], dict(split=1, inserted=0)),       # F4 pair, F kept
    (["fence.proxy.async.global;", FENCE], dict(split=1, inserted=0)),       # pair, other order
])
def test_f4_split_next_to_a_kept_fence(lines, counts):
    """Item 2, fuzz2 seed 13: `U; F` -> `G; F` is the `.global`-only split with F kept, not an F4
    pair (G, F) that leaves F deleted."""
    src = kernel(SPLIT_RUN)
    new = edited(src, lambda mod, ed: ed.replace(fence_stmts(mod, "fence.proxy.async")[0], lines))
    accepted(src, new, commented=0, **counts)


def test_f4_split_global_only_and_next_fence_removed():
    src = kernel(SPLIT_RUN)

    def edit(mod, ed):
        u = fence_stmts(mod, "fence.proxy.async")[0]
        ed.replace(u, ["fence.proxy.async.global;"])
        ed.comment_out(mod.functions[0].stmts[u.idx + 1])
    accepted(kernel(SPLIT_RUN), edited(src, edit), split=1, commented=1, inserted=0)
