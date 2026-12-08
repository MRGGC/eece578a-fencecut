"""P9 variant builder (scripts/p9_variants.py) and the clean-SASS diff (fencecut/sassclean.py).

Hand-made SASS pairs for sassclean; the PTX edits of the dose / cold variants and the fence-site
scorer on a small kernel; the manifest's schema on results/p9-variants.json when it exists."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

from fencecut import sassclean

ROOT = pathlib.Path(__file__).resolve().parents[1]
CTRL = 0x000fe20000000000           # a control field in the second word (bits 41..61)


def sass(funcs: dict[str, list]) -> str:
    """cuobjdump -sass text: each instruction (text, ctrl) or text (ctrl CTRL) at 0x10 steps."""
    out = ["\tcode for sm_90a"]
    for name, insns in funcs.items():
        out.append(f"\t\tFunction : {name}")
        for k, x in enumerate(insns):
            text, hi = (x, CTRL) if isinstance(x, str) else x
            out.append(f"        /*{k * 16:04x}*/                   {text} ;   /* 0x{k:016x} */")
            out.append(f"                                                       /* 0x{hi:016x} */")
    return "\n".join(out) + "\n"


BASE = ["MOV R1, c[0x0][0x28]", "@P0 BRA 0x50", "STS [R2], R3", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S",
        "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100", "UTMASTG.2D [UR4], [UR6]", "EXIT", "BRA 0x70"]


def parse(funcs):
    return sassclean.parse_raw(sass(funcs))


def test_parse_drops_padding_and_reads_words():
    f = parse({"k": BASE + ["NOP"]})["k"]
    assert [x.text for x in f][-1] == "EXIT"            # BRA-to-self and NOP padding dropped
    assert f[1].pred == "@P0" and f[1].op == "BRA" and f[0].control == CTRL >> 41


def test_identical_is_clean():
    r = sassclean.compare(parse({"k": BASE}), parse({"k": BASE}))
    assert r["stream"] and r["control"] and r["diff"] == 0 and r["pairs"] == [1, 1]


def test_removed_pair_with_shifted_branch_is_clean():
    # the pair removed: every later address moves by 0x20, the branch target with it
    other = ["MOV R1, c[0x0][0x28]", "@P0 BRA 0x30", "STS [R2], R3", "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100",
             "UTMASTG.2D [UR4], [UR6]", "EXIT"]
    r = sassclean.compare(parse({"k": BASE}), parse({"k": other}))
    assert r["stream"] and r["control"] and r["diff"] == 0 and r["pairs"] == [1, 0]


def test_added_pairs_and_target_on_a_pair():
    # two more pairs, one of them the branch target: the target moves to the next kept instruction
    other = ["MOV R1, c[0x0][0x28]", "@P0 BRA 0x30", "STS [R2], R3", "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S",
             "MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100", "MEMBAR.ALL.CTA",
             "FENCE.VIEW.ASYNC.S", "UTMASTG.2D [UR4], [UR6]", "EXIT"]
    base_t = sassclean.clean(parse({"k": BASE})["k"])[0]
    other_t = sassclean.clean(parse({"k": other})["k"])[0]
    assert base_t[1] == "@P0 BRA @3" and other_t[1] == "@P0 BRA @3"
    r = sassclean.compare(parse({"k": BASE}), parse({"k": other}))
    assert r["stream"] and r["pairs"] == [1, 3]


def test_branch_to_another_instruction_is_not_clean():
    other = list(BASE)
    other[1] = "@P0 BRA 0x60"                       # jumps past the barrier now
    r = sassclean.compare(parse({"k": BASE}), parse({"k": other}))
    assert not r["stream"] and r["diff"] == 1 and not r["control"]


def test_changed_operand_register_and_moved_instruction():
    other = list(BASE)
    other[2] = "STS [R4], R3"
    r = sassclean.compare(parse({"k": BASE}), parse({"k": other}))
    assert not r["stream"] and r["diff"] == 1
    moved = [BASE[0], BASE[2], BASE[1]] + BASE[3:]  # two instructions swapped
    r = sassclean.compare(parse({"k": BASE}), parse({"k": moved}))
    assert not r["stream"] and r["diff"] >= 1


def test_control_field_difference_only():
    other = list(BASE)
    other[5] = (BASE[5], CTRL | (0x3f << (41 + 11)))     # waits on every scoreboard
    r = sassclean.compare(parse({"k": BASE}), parse({"k": other}))
    assert r["stream"] and not r["control"] and r["control_diff"] == 1 and r["diff"] == 0


def test_lone_fence_view_is_not_a_pair():
    # ptxas's own FENCE.VIEW.ASYNC.S before an mbarrier init has no MEMBAR: it stays in the stream
    base = ["FENCE.VIEW.ASYNC.S", "SYNCS.EXCH.64 URZ, [UR4], UR6", "EXIT"]
    other = ["SYNCS.EXCH.64 URZ, [UR4], UR6", "EXIT"]
    assert sassclean.fence_pairs(parse({"k": base})) == 0
    r = sassclean.compare(parse({"k": base}), parse({"k": other}))
    assert not r["stream"] and r["diff"] == 1


def test_pair_needs_same_predicate_and_allows_alu_between():
    f = parse({"k": ["@P1 MEMBAR.ALL.CTA", "IADD3 R1, R1, 0x1, RZ", "@P1 FENCE.VIEW.ASYNC.S",
                     "MEMBAR.ALL.CTA", "@P2 FENCE.VIEW.ASYNC.S", "EXIT"]})["k"]
    assert sassclean.pair_indices(f) == [(0, 2)]


def test_function_only_on_one_side():
    r = sassclean.compare(parse({"k": BASE, "ref": ["EXIT"]}), parse({"k": BASE}))
    assert not r["stream"] and r["only_in_one"] == ["ref"]


def test_digest_ignores_header_but_not_code():
    a = sass({"k": BASE})
    b = "\t.target\tsm_90a\n" + a
    assert sassclean.digest(sassclean.parse_raw(a)) == sassclean.digest(sassclean.parse_raw(b))
    other = list(BASE)
    other[5] = (BASE[5], CTRL ^ (1 << 60))
    assert sassclean.digest(sassclean.parse_raw(a)) != sassclean.digest(parse({"k": other}))


def test_warpsync_collective_target_and_inserted_branch_counts_once():
    base = ["@P0 BRA 0x30", "WARPSYNC.COLLECTIVE R4, 0x40", "STS [R2], R3", "EXIT", "BAR.SYNC 0x0"]
    # one instruction inserted at the top: every later address moves by 0x10
    other = ["NOP.X", "@P0 BRA 0x40", "WARPSYNC.COLLECTIVE R4, 0x50", "STS [R2], R3", "EXIT", "BAR.SYNC 0x0"]
    r = sassclean.compare(parse({"k": base}), parse({"k": other}))
    assert not r["stream"] and r["diff"] == 1                      # only the inserted NOP.X


# ---- the builder on a toy kernel (no CUDA tools needed)

def load_builder():
    spec = importlib.util.spec_from_file_location("p9_variants", ROOT / "scripts/p9_variants.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p9_variants"] = mod            # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


TOY = """.version 8.5
.target sm_90a
.address_size 64

.extern .shared .align 128 .b8 smem[];

.visible .entry k(
\t.param .u64 p0
)
.reqntid 128, 1, 1
{
\t.reg .pred \t%p<4>;
\t.reg .b32 \t%r<16>;
\t.reg .b64 \t%rd<4>;

\tld.param.u64 \t%rd1, [p0];
\tmov.u32 \t%r1, %tid.x;
\tmov.u32 \t%r2, smem;
\tsetp.gt.u32 \t%p1, %r1, 31;
$L__BB0_1:
\tst.shared.u32 \t[%r2], %r1;
\t{
\tfence.proxy.async.shared::cta; 
}
\tbar.sync \t1, 128;
\t@%p1 bra \t$L__BB0_3;
\tadd.s32 \t%r3, %r2, 0;
\tcp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r1, %r1}], [%r3];
\tcp.async.bulk.commit_group;
$L__BB0_3:
\tbar.sync \t1, 128;
\tadd.s32 \t%r4, %r4, 1;
\tsetp.lt.u32 \t%p2, %r4, 8;
\t@%p2 bra \t$L__BB0_1;
\tret;
}
"""


@pytest.fixture(scope="module")
def pv():
    return load_builder()


def fences(text):
    return text.count("fence.proxy.async.shared::cta;")


@pytest.mark.parametrize("arm,d", [("a", 1), ("a", 4), ("b", 8), ("c", 2)])
def test_dose_edits_and_their_sites(pv, arm, d):
    base = pv.Graphs(TOY, "k")
    text, bare, info = pv.dose_text(TOY, "k", arm, d)
    assert fences(text) == 1 + d and info["added_fences"] == d and info["sites"] == 1
    sites, _ = pv.fence_sites(base, text, "k")
    assert len(sites) == 1 + d
    added = [s for s in sites if s.origin != "input"]
    assert len(added) == d and sum(s.origin == "input" for s in sites) == 1
    if arm == "a":       # after the shipped fence: its block, all 4 warps
        assert all(s.key == ("block", 1) and s.warps == frozenset(range(4)) and s.scale == 1 for s in added)
        assert bare == text
    elif arm == "b":     # before the TMA store: the issue block, warp 0 only
        assert all(s.key == ("block", 2) and s.warps == frozenset({0}) for s in added)
        assert text.index("fence.proxy.async.shared::cta;\n\tcp.async.bulk.tensor") > 0
    else:                # behind the issuer predicate: the shipped fence's block, 1 of its 4 warps
        assert all(s.origin == "guarded" and s.key == ("block", 1) and s.scale == pv.Fraction(1, 4)
                   and s.warps == frozenset({0}) for s in added)
        assert info["guard"][0]["predicate"] == "@%p1"
        g = pv.guard_only_diff(bare, text)
        assert g["ok"] and g["guard_lines"] == 2
        assert not pv.guard_only_diff(bare, text.replace("add.s32 \t%r3", "add.s32 \t%r5"))["ok"]


def test_models_count_rounds_static(pv):
    base = pv.Graphs(TOY, "k")
    text, _, _ = pv.dose_text(TOY, "k", "b", 2)
    sites, _ = pv.fence_sites(base, text, "k")
    # one launch, 10 units: block 1 runs 4 warps x 8 iterations x 10 units, block 2 one warp x 8 x 10
    counts = {("block", 1): 320, ("block", 2): 80}
    sd = [pv.ShapeData("s", counts, 10, "p7-measured")]
    m = pv.models(sites, sd, None, None, frozenset(), pv.Fraction(1))["s"]
    assert m["count"] == 32 + 2 * 8 and m["rounds"] == 8 + 2 * 8 and m["static"] == 40 + 2 * 10
    # warp 0 declared a producer warp: its sites leave `rounds`, stay in `rounds_producer1`
    m = pv.models(sites, sd, None, None, frozenset({0}), pv.Fraction(1))["s"]
    assert m["rounds"] == 8 and m["rounds_producer1"] == 24
    # half the consumer warps per unit (ping-pong): the 4-warp site counts 2 warps per unit
    m = pv.models(sites, sd, None, None, frozenset(), pv.Fraction(1, 2))["s"]
    assert m["rounds"] == 16 + 2 * 16
    # no profile, no closed form: null; no fence at all: 0
    assert pv.models(sites, [pv.ShapeData("t", None, 5, None)], None, None, frozenset(), 1)["t"]["count"] is None
    z = pv.models([], [pv.ShapeData("t", None, 5, None)], None, None, frozenset(), 1)["t"]
    assert z["count"] == 0 and z["count_source"] == "no-fence"


def test_closed_forms_only_for_allowed_keys(pv):
    nw = 4
    prof = {"a": ({("block", 0): 40 * nw, ("block", 1): 11 * 100, ("block", 2): 12 * 100 - 8 * 40}, 100, "p"),
            "b": ({("block", 0): 40 * nw, ("block", 1): 11 * 400, ("block", 2): 12 * 400 - 8 * 40}, 400, "p")}
    forms = pv.key_forms(prof, nw)
    assert forms[("block", 1)] == (11, 0) and forms[("block", 2)] == (12, -8)
    site = pv.Site(1, ("block", 2), pv.Fraction(1), frozenset({0}), "input", 10)
    sd = [pv.ShapeData("n", None, 4096, None, None, pv.Fraction(132, 4096))]
    m = pv.models([site], sd, forms, {("block", 2)}, frozenset(), 1)["n"]
    assert m["count_source"] == "p7-closed-form" and abs(m["count"] - (12 - 8 * 132 / 4096)) < 1e-6
    assert pv.models([site], sd, forms, {("block", 1)}, frozenset(), 1)["n"]["count"] is None


def test_transfer_keeps_kept_lines(pv):
    corpus = "a\n.file 1 \"/opt/cuda/x.h\"\nb\nfence;\nc"
    kept = "a\n.file 1 \"/usr/local/cuda/x.h\"\nb\nfence;\nc"
    placed = "a\n.file 1 \"/opt/cuda/x.h\"\nb\n/* removed */\nnew;\nc"
    assert pv.transfer(corpus, kept, placed) == "a\n.file 1 \"/usr/local/cuda/x.h\"\nb\n/* removed */\nnew;\nc"
    with pytest.raises(ValueError):
        pv.transfer(corpus, kept, "a\n.file 1 \"/elsewhere\"\nb\nfence;\nc")


def test_cold_text_inserts_at_block_start(pv):
    text = pv.cold_text(TOY, "k", 21, 2)                     # the block at $L__BB0_1
    assert fences(text) == 3 and "$L__BB0_1:\n\tfence.proxy.async.shared::cta;\n\tfence" in text


# ---- the manifest (when built)

MANIFEST = ROOT / "results/p9-variants.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="results/p9-variants.json not built")
def test_manifest_schema():
    data = json.loads(MANIFEST.read_text())
    assert data["schema"] == "p9-variants/1"
    names_ok = {"shipped", "or", "os", "od", "ou", "osu", "oa", "oah", "rr", "rs", "rd", "ru", "rsu", "ra", "rah",
                "por", "pos", "stripped", "cold1", "cold2", "cold4", "none", "da1", "da2", "da4", "db1", "db8",
                "db16", "db32", "dc1", "dc8", "guide"}
    for k in data["kernels"]:
        for key in ("kernel", "harness", "arch", "gpu", "corpus_file", "entry", "unit", "toolchain", "launch_ref",
                    "shapes", "variants", "baseline"):
            assert key in k, (k["kernel"], key)
        assert k["unit"] in ("tile", "cta", "cta-iteration")
        names = [v["name"] for v in k["variants"]]
        assert len(names) == len(set(names))
        assert names[0] in ("shipped", "none") and k["baseline"] == names[0]
        assert k["baseline"] == ("none" if k["harness"] == "fig2" else "shipped")
        for v in k["variants"]:
            if any(x is False for x in v["gates"].values() if not isinstance(x, str)):
                assert v["role"] in ("control", "dose") or "accepted" in v["gates"], (k["kernel"], v["name"])
        seen = set()
        for v in k["variants"]:
            assert v["role"] in ("placement", "anchor", "control", "dose")
            assert set(v["gates"]) >= {"ptxas", "sasspos", "fence_pairs_expected"}
            assert set(v["clean_sass"]) >= {"stream", "control", "diff", "class", "detail"}
            assert v["clean_sass"]["class"] in ("clean", "local", "rename", "unclean")
            for n in [v["name"], *v["aliases"]]:
                assert n in names_ok and n not in seen, (k["kernel"], n)
                seen.add(n)
            for p in ("ptx", "cubin"):
                assert (ROOT / v[p]).is_file()
            assert set(v["models"]) == set(k["shapes"])
            for m in v["models"].values():
                assert {"count", "rounds", "rounds_producer1", "static", "count_source"} <= set(m)
            if v["role"] in ("dose", "control") and v["name"].startswith(("d", "cold")):
                assert v["gates"]["fence_pairs_expected"] is not None


# ---- clean / local / unclean

def classify(base, other, **kw):
    b, o = parse({"k": base}), parse({"k": other})
    return sassclean.classify(sassclean.compare(b, o), b, o, **kw)


def test_class_clean():
    r = classify(BASE, BASE, regs=(168, 168))
    assert r["class"] == "clean" and r["stream"]


def test_class_local_reorder_and_trampoline():
    # STS moved past MOV (order only), plus a trampoline jump and a guard's BSSY/BSYNC
    other = ["STS [R2], R3", "MOV R1, c[0x0][0x28]", "BSSY B0, 0x40", "@P0 BRA 0x60", "BSYNC B0",
             "BRA 0x60", "BAR.SYNC.DEFER_BLOCKING 0x1, 0x100", "UTMASTG.2D [UR4], [UR6]", "EXIT"]
    r = classify(BASE, other, regs=(168, 168), spills=((0, 0), (0, 0)))
    assert not r["stream"] and r["class"] == "local"
    assert any("BSSY" in x for x in r["detail"]["edit_instructions"]) and not r["detail"]["missing"]


def test_class_unclean_changed_instruction_or_registers():
    other = list(BASE)
    other[2] = "STS [R2+0x10], R3"                           # another address: not a rename
    r = classify(BASE, other, regs=(168, 168))
    assert r["class"] == "unclean" and r["detail"]["missing"] == ["1x STS [R2], R3"]
    assert r["detail"]["extra"] == ["1x STS [R2+0x10], R3"]
    other[2] = "STS [R4], R3"                                 # only a register name: rename
    assert classify(BASE, other, regs=(168, 168))["class"] == "rename"
    moved = [BASE[0], BASE[2], BASE[1]] + BASE[3:]            # order only, but more registers
    assert classify(BASE, moved, regs=(168, 170))["class"] == "unclean"
    assert classify(BASE, moved, regs=(168, 168))["class"] == "local"
    # a missing non-edit instruction (ptxas dropped a WARPGROUP.ARRIVE) is unclean
    dropped = BASE[:5] + ["WARPGROUP.ARRIVE"] + BASE[5:]
    assert classify(dropped, BASE, regs=(1, 1))["class"] == "unclean"


def test_return_address_mov_is_an_address():
    # MOV R2, <return address> shifts with an inserted pair: still clean; an equal constant stays clean
    base = ["MOV R2, 0x30", "MOV R5, 0x10", "CALL.REL.NOINC 0x50", "STS [R2], R3", "EXIT", "RET.REL.NODEC R2 0x0"]
    other = ["MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S", "MOV R2, 0x50", "MOV R5, 0x10", "CALL.REL.NOINC 0x70",
             "STS [R2], R3", "EXIT", "RET.REL.NODEC R2 0x0"]
    r = classify(base, other)
    assert r["stream"] and r["class"] == "clean"
    wrong = list(other)
    wrong[2] = "MOV R2, 0x60"           # points at another instruction
    assert not sassclean.compare(parse({"k": base}), parse({"k": wrong}))["stream"]


def test_class_reuse_flag_and_inverted_branch():
    moved = [BASE[0], BASE[2], BASE[1]] + BASE[3:]
    reuse = [x.replace("R2, R3", "R2.reuse, R3") for x in moved]
    assert classify(BASE, reuse, regs=(1, 1))["class"] == "local"
    inv = [x.replace("@P0 BRA", "@!P0 BRA") for x in moved] + ["BRA 0x0"]
    assert classify(BASE, inv, regs=(1, 1))["class"] == "unclean"
    r = classify(BASE, inv, regs=(1, 1), edit_changes_branches=True)
    assert r["class"] == "local" and r["detail"]["edit_replaced"]


def test_class_never_executed_dummy_is_the_edits():
    other = BASE[:3] + ["@!PT LDS RZ, [RZ]"] + BASE[3:]
    r = classify(BASE, other, regs=(1, 1))
    assert r["class"] == "local" and r["detail"]["edit_instructions"] == ["1x @!PT LDS RZ, [RZ]"]


def test_class_rename():
    # a consistent rename (R2 -> R6, P0 -> P1, UR4 -> UR8): rename
    base = ["MOV R2, c[0x0][0x28]", "ISETP.NE.AND P0, PT, R2, RZ, PT", "@P0 STS [R2], R3", "UIADD3 UR4, UR5, 0x1, URZ",
            "EXIT"]
    ren = ["MOV R6, c[0x0][0x28]", "ISETP.NE.AND P1, PT, R6, RZ, PT", "@P1 STS [R6], R3", "UIADD3 UR8, UR5, 0x1, URZ",
           "EXIT"]
    r = classify(base, ren, regs=(10, 10), spills=((0, 0), (0, 0)))
    assert r["class"] == "rename" and r["detail"]["renamed_only"] == 4
    assert classify(base, ren, regs=(10, 12))["class"] == "unclean"          # more registers
    # a rename that also drops a predicate: unclean
    drop = list(ren)
    drop[2] = "STS [R6], R3"
    assert classify(base, drop, regs=(10, 10))["class"] == "unclean"
    # a different opcode: unclean
    other = list(ren)
    other[3] = "UIMAD UR8, UR5, 0x1, URZ"
    assert classify(base, other, regs=(10, 10))["class"] == "unclean"
    # RZ / PT are not renamed
    assert sassclean.canonical_names("@!PT LDS RZ, [UR12+R3]") == "@!PT LDS RZ, [UR#+R#]"


def test_class_rename_of_a_branch_predicate():
    base = ["ISETP.NE.AND P2, PT, R2, RZ, PT", "@!P2 BRA 0x30", "STS [R2], R3", "EXIT"]
    other = ["ISETP.NE.AND P0, PT, R2, RZ, PT", "@!P0 BRA 0x30", "STS [R2], R3", "EXIT"]
    assert classify(base, other, regs=(8, 8))["class"] == "rename"


def test_class_rename_size_cap():
    n = sassclean.RENAME_MAX
    base = [f"IADD3 R{i}, R{i}, 0x1, RZ" for i in range(n + 1)] + ["EXIT"]
    ren = [f"IADD3 R{i + 100}, R{i + 100}, 0x1, RZ" for i in range(n + 1)] + ["EXIT"]
    r = classify(base[:n] + base[-1:], ren[:n] + ren[-1:], regs=(1, 1))
    assert r["class"] == "rename" and r["detail"]["renamed_only"] == n
    r = classify(base, ren, regs=(1, 1))
    assert r["class"] == "unclean" and r["detail"]["renamed_only"] == n + 1
