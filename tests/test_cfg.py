import pathlib
import shutil
import subprocess

import pytest

from fencecut.cfg import EXIT, Succ, build_cfg
from fencecut.classify import classify_function, module_symbols
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGS = "\t.reg .pred %p<4>;\n\t.reg .b32 %r<8>;\n"
WAIT = "mbarrier.try_wait.parity.shared::cta.b64"


def kernel(body: str) -> str:
    return (".version 9.5\n.target sm_90a\n.address_size 64\n"
            ".shared .align 8 .b64 mbar;\n.shared .align 16 .b8 buf[64];\n\n"
            f".visible .entry k(\n\t.param .u32 k_n\n)\n{{\n{REGS}{body}}}\n")


def cfg_of(body: str):
    module = parse(kernel(body))
    c = classify_function(module, module.functions[0], module_symbols(module))
    return build_cfg(module.functions[0], c.instrs, c.events)


def at(cfg, text: str) -> int:
    """Block id of the one instruction whose text contains `text`."""
    [i] = [i for i, s in enumerate(cfg.instrs) if text in s.text]
    return cfg.block_of[i]


def spans(cfg) -> list[tuple[int, int]]:
    return [(b.first, b.last) for b in cfg.blocks]


def dsts(cfg, b: int) -> list[tuple[int, str]]:
    return [(s.dst, s.via) for s in cfg.blocks[b].succ]


STRAIGHT = """\
	ld.param.u32 %r1, [k_n];
	add.u32 %r2, %r1, 1;
	ret;
"""


def test_straight_line():
    cfg = cfg_of(STRAIGHT)
    assert spans(cfg) == [(0, 2)]
    assert cfg.blocks[0].succ == [Succ(EXIT, "ret", 2, None)]
    assert cfg.blocks[0].depth == 0 and not cfg.critical_edges() and not cfg.unresolved


DIAMOND = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra ELSE;
	mov.u32 %r2, 1;
	bra.uni JOIN;
ELSE:
	mov.u32 %r2, 2;
JOIN:
	add.u32 %r3, %r2, 1;
	ret;
"""

IF_THEN = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra JOIN;
	mov.u32 %r2, 1;
JOIN:
	ret;
"""


def test_diamond_has_no_critical_edge():
    cfg = cfg_of(DIAMOND)
    assert spans(cfg) == [(0, 2), (3, 4), (5, 5), (6, 7)]
    assert dsts(cfg, 0) == [(2, "bra"), (1, "fall")]
    assert cfg.blocks[0].succ[0] == Succ(2, "bra", 2, "ELSE")
    assert dsts(cfg, 1) == [(3, "bra")] and dsts(cfg, 2) == [(3, "fall")]
    assert cfg.blocks[3].pred == [1, 2]
    assert not cfg.critical_edges()


def test_if_then_edge_is_critical():
    cfg = cfg_of(IF_THEN)
    assert dsts(cfg, 0) == [(2, "bra"), (1, "fall")]
    assert cfg.critical_edges() == [(0, Succ(2, "bra", 2, "JOIN"))]


NESTED = """\
	mov.u32 %r1, 0;
OUTER:
	mov.u32 %r2, 0;
INNER:
	add.u32 %r2, %r2, 1;
	setp.lt.u32 %p1, %r2, 4;
	@%p1 bra INNER;
	add.u32 %r1, %r1, 1;
	setp.lt.u32 %p2, %r1, 4;
	@%p2 bra OUTER;
	ret;
"""


def test_nested_loops():
    cfg = cfg_of(NESTED)
    assert [b.depth for b in cfg.blocks] == [0, 1, 2, 1, 0]
    assert not any(b.spin for b in cfg.blocks)


PRED_RET = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 ret;
	mov.u32 %r2, 1;
	@!%p1 bra.uni L;
	mov.u32 %r2, 2;
L:
	exit;
"""


def test_predicated_ret_and_bra_uni():
    cfg = cfg_of(PRED_RET)
    assert spans(cfg) == [(0, 2), (3, 4), (5, 5), (6, 6)]
    assert dsts(cfg, 0) == [(EXIT, "ret"), (1, "fall")]
    assert dsts(cfg, 1) == [(3, "bra"), (2, "fall")]          # '@!p bra.uni' is conditional
    assert dsts(cfg, 3) == [(EXIT, "ret")]


TO_FALLTHROUGH = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra L;
L:
	ret;
"""


def test_branch_to_its_own_fallthrough_gives_two_edges():
    cfg = cfg_of(TO_FALLTHROUGH)
    assert dsts(cfg, 0) == [(1, "bra"), (1, "fall")]
    assert cfg.blocks[1].pred == [0, 0]
    assert len(cfg.critical_edges()) == 2


ASM_WAIT = """\
	{
	.reg .pred P1;
	LAB_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 P1, [%r1], 0;
	@P1 bra DONE;
	bra LAB_WAIT;
	DONE:
	}
"""

TWO_ASM_SCOPES = ("\tmov.u32 %r1, mbar;\n" + ASM_WAIT + "\tst.shared.u32 [buf], %r1;\n"
                  + ASM_WAIT + "\tret;\n")


def test_inline_asm_scopes_with_the_same_labels():
    cfg = cfg_of(TWO_ASM_SCOPES)
    assert spans(cfg) == [(0, 0), (1, 2), (3, 3), (4, 4), (5, 6), (7, 7), (8, 8)]
    assert dsts(cfg, 1) == [(3, "bra"), (2, "fall")] and dsts(cfg, 2) == [(1, "bra")]
    assert dsts(cfg, 4) == [(6, "bra"), (5, "fall")] and dsts(cfg, 5) == [(4, "bra")]
    assert [b.spin for b in cfg.blocks] == [False, True, True, False, True, True, False]
    assert [b.depth for b in cfg.blocks] == [0, 1, 1, 0, 1, 1, 0]


JUMP_TABLE = """\
TABLE:
	.branchtargets
		L0,
		L1,
		L0;
	ld.param.u32 %r1, [k_n];
	brx.idx %r1, TABLE;
L0:
	mov.u32 %r2, 1;
	bra.uni END;
L1:
	mov.u32 %r2, 2;
END:
	ret;
"""


def test_jump_table_at_the_top_of_the_body():
    cfg = cfg_of(JUMP_TABLE)
    assert spans(cfg) == [(0, 1), (2, 3), (4, 4), (5, 5)]
    assert cfg.blocks[0].succ == [Succ(1, "brx", 1, "L0"), Succ(2, "brx", 1, "L1")]
    assert cfg.blocks[3].pred == [1, 2] and not cfg.unresolved


FIG2_SPIN = f"""\
	mov.u32 %r1, mbar;
	{{
	.reg .pred done;
WAIT_K:
	{WAIT} done, [%r1], 0;
	@!done bra WAIT_K;
	}}
	ret;
"""

TRITON_SPIN = f"""\
	mov.u32 %r1, mbar;
	{{
	.reg .pred complete;
	waitLoop:
	{WAIT} complete, [%r1], 0;
	@!complete bra.uni waitLoop;
	}}
	ret;
"""

SELP_SPIN = f"""\
	mov.u32 %r1, mbar;
BACK:
	{WAIT} %p1, [%r1], 0;
	selp.u32 %r3, 1, 0, %p1;
	setp.eq.u32 %p2, %r3, 0;
	@%p2 bra BACK;
	ret;
"""


@pytest.mark.parametrize("body", [FIG2_SPIN, TRITON_SPIN, SELP_SPIN], ids=["fig2", "triton", "selp"])
def test_spin_idioms(body):
    cfg = cfg_of(body)
    wait = at(cfg, "try_wait")
    assert [b.spin for b in cfg.blocks] == [b.id == wait for b in cfg.blocks]
    assert cfg.blocks[wait].depth == 1 and wait in cfg.blocks[wait].pred


def test_no_spin_without_events():
    module = parse(kernel(FIG2_SPIN))
    cfg = build_cfg(module.functions[0])
    assert not any(b.spin for b in cfg.blocks) and cfg.blocks[at(cfg, "try_wait")].depth == 1


STORE_IN_LOOP = f"""\
	mov.u32 %r1, mbar;
WAIT:
	{WAIT} %p1, [%r1], 0;
	st.shared.u32 [buf], %r1;
	@!%p1 bra WAIT;
	ret;
"""

SPIN_IN_BIG_LOOP = f"""\
	mov.u32 %r1, mbar;
	mov.u32 %r4, 0;
OUTER:
	st.shared.u32 [buf], %r4;
WAIT:
	{WAIT} %p1, [%r1], 0;
	@!%p1 bra WAIT;
	add.u32 %r4, %r4, 1;
	setp.lt.u32 %p2, %r4, 4;
	@%p2 bra OUTER;
	ret;
"""


def test_loop_with_a_store_is_not_spin():
    cfg = cfg_of(STORE_IN_LOOP)
    assert not any(b.spin for b in cfg.blocks) and cfg.blocks[at(cfg, "try_wait")].depth == 1


def test_spin_loop_inside_a_big_loop():
    cfg = cfg_of(SPIN_IN_BIG_LOOP)
    assert [b.depth for b in cfg.blocks] == [0, 1, 2, 1, 0]
    assert [b.spin for b in cfg.blocks] == [False, False, True, False, False]


SPIN_HEADS_BIG_LOOP = f"""\
	mov.u32 %r1, mbar;
	mov.u32 %r4, 0;
ISSUE:
WAIT:
	{WAIT} %p1, [%r1], 0;
	@!%p1 bra WAIT;
	st.shared.u32 [buf], %r4;
	add.u32 %r4, %r4, 1;
	setp.lt.u32 %p2, %r4, 4;
	@%p2 bra ISSUE;
	ret;
"""


def test_spin_block_that_heads_a_big_loop():
    """The try_wait block is both the outer loop's header and a self-loop: the self-loop must not
    be dropped with the outer back edge (found by the P4 hoist agent, fixed 2026-12-04)."""
    cfg = cfg_of(SPIN_HEADS_BIG_LOOP)
    wait = at(cfg, "try_wait")
    assert cfg.blocks[wait].depth == 2 and cfg.blocks[wait].spin
    assert [b.depth for b in cfg.blocks] == [0, 2, 1, 0]
    inner = [l for l in cfg.loops if l.blocks == {wait}]
    assert len(inner) == 1 and inner[0].spin and inner[0].depth == 2
    assert cfg.loops[inner[0].parent].blocks == {wait, wait + 1}


IRREDUCIBLE = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra LB;
LA:
	add.u32 %r1, %r1, 1;
LB:
	add.u32 %r1, %r1, 2;
	setp.lt.u32 %p2, %r1, 100;
	@%p2 bra LA;
	ret;
"""


def test_irreducible_loop():
    cfg = cfg_of(IRREDUCIBLE)
    assert dsts(cfg, 0) == [(2, "bra"), (1, "fall")]           # two entries into the cycle {1, 2}
    assert [b.depth for b in cfg.blocks] == [0, 1, 1, 0]


DEAD_CODE = """\
	bra.uni END;
	mov.u32 %r1, 1;
END:
	ret;
"""


def test_dead_code_after_bra_uni():
    cfg = cfg_of(DEAD_CODE)
    assert spans(cfg) == [(0, 0), (1, 1), (2, 2)]
    assert dsts(cfg, 0) == [(2, "bra")] and cfg.blocks[1].pred == []
    assert cfg.blocks[2].pred == [0, 1] and cfg.reachable() == {0, 2}


LABEL_AT_END = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra END;
	mov.u32 %r2, 1;
END:
"""


def test_label_with_no_instruction_after_it_is_exit():
    cfg = cfg_of(LABEL_AT_END)
    assert cfg.blocks[0].succ == [Succ(EXIT, "bra", 2, "END"), Succ(1, "fall", None, None)]
    assert dsts(cfg, 1) == [(EXIT, "fall")]


UNRESOLVED = """\
	{
	INNER:
	mov.u32 %r1, 1;
	}
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra INNER;
	bra.uni NOWHERE;
"""


def test_unresolved_labels_are_listed():
    cfg = cfg_of(UNRESOLVED)                                    # INNER is not visible outside its scope
    assert cfg.unresolved == [(3, "INNER"), (4, "NOWHERE")]
    assert dsts(cfg, 0) == [(1, "fall")] and cfg.blocks[1].succ == []


VALID = [STRAIGHT, DIAMOND, IF_THEN, NESTED, PRED_RET, TO_FALLTHROUGH, TWO_ASM_SCOPES, JUMP_TABLE,
         FIG2_SPIN, TRITON_SPIN, SELP_SPIN, STORE_IN_LOOP, SPIN_IN_BIG_LOOP, IRREDUCIBLE, DEAD_CODE,
         LABEL_AT_END]


@pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not found")
@pytest.mark.parametrize("n", range(len(VALID)))
def test_snippets_assemble(n, tmp_path):
    src = tmp_path / "k.ptx"
    src.write_text(kernel(VALID[n]))
    res = subprocess.run(["ptxas", "-arch=sm_90a", "-o", str(tmp_path / "k.cubin"), str(src)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]


# ---- corpus files

def check_corpus(path, name: str):
    """Build the CFG of entry `name` and check the invariants of the corpus gate."""
    module = parse_file(path)
    func = module.function(name)
    c = classify_function(module, func)
    cfg = build_cfg(func, c.instrs, c.events)
    owners = [0] * len(cfg.instrs)
    for b in cfg.blocks:
        for i in range(b.first, b.last + 1):
            owners[i] += 1
            assert cfg.block_of[i] == b.id
    assert owners == [1] * len(cfg.instrs)
    assert not cfg.unresolved
    for b, s in cfg.edges():
        assert s.dst == EXIT or b in cfg.blocks[s.dst].pred
    loose = [s.line for i, s in enumerate(cfg.instrs)
             if "try_wait" in s.op and not cfg.blocks[cfg.block_of[i]].spin]
    return cfg, loose


FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
WS = ROOT / "corpus/out/triton/matmul_persistent_ws.sm_100a.ptx"


@pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")
def test_figure2_cfg():
    cfg, loose = check_corpus(FIG2, "fig2")
    assert not loose                                            # every try_wait spins
    assert any(b.spin for b in cfg.blocks) and max(b.depth for b in cfg.blocks) >= 2


@pytest.mark.skipif(not WS.exists(), reason="run corpus/build.py triton first")
def test_triton_jump_table_cfg():
    module = parse_file(WS)
    cfg, loose = check_corpus(WS, module.entries()[0].name)
    assert not loose
    brx = next(i for i, s in enumerate(cfg.instrs) if s.base == "brx")
    succ = cfg.blocks[cfg.block_of[brx]].succ
    assert [s.via for s in succ] == ["brx"] * 4 and len({s.dst for s in succ}) == 4


# ---- dominators (P2 step 11)

def test_dominators_of_a_diamond():
    cfg = cfg_of(DIAMOND)
    assert cfg.idom() == {1: 0, 2: 0, 3: 0}
    assert cfg.dominates(0, 3) and cfg.dominates(3, 3)
    assert not cfg.dominates(1, 3) and not cfg.dominates(3, 0)
    assert cfg.ipdom() == {0: 3, 1: 3, 2: 3, 3: EXIT}
    assert cfg.post_dominates(3, 0) and cfg.post_dominates(EXIT, 1)
    assert not cfg.post_dominates(1, 0)
    assert cfg.idom() is cfg.idom() and cfg.ipdom() is cfg.ipdom()      # cached


def test_dominators_of_nested_loops():
    cfg = cfg_of(NESTED)
    assert cfg.idom() == {1: 0, 2: 1, 3: 2, 4: 3}
    assert cfg.dominates(1, 3) and not cfg.dominates(3, 2)
    assert cfg.ipdom() == {0: 1, 1: 2, 2: 3, 3: 4, 4: EXIT}


DEAD_AND_ENDLESS = """\
	ld.param.u32 %r1, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	@%p1 bra SPIN;
	ret;
	mov.u32 %r2, 1;
	ret;
SPIN:
	bra.uni SPIN;
"""


def test_dominators_skip_dead_and_endless_blocks():
    cfg = cfg_of(DEAD_AND_ENDLESS)
    assert dsts(cfg, 0) == [(3, "bra"), (1, "fall")] and not cfg.blocks[2].pred
    assert cfg.idom() == {1: 0, 3: 0}                 # block 2 is dead
    assert not cfg.dominates(0, 2) and not cfg.dominates(2, 2)
    assert 3 not in cfg.ipdom() and cfg.ipdom()[0] == 1   # block 3 never reaches EXIT
    assert cfg.ipdom()[2] == EXIT and not cfg.post_dominates(EXIT, 3)
