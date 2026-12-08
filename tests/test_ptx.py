import glob
import pathlib

import pytest

from fencecut.edit import Editor
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]

SNIPPET = """\
.version 9.5
.target sm_90a
.address_size 64

.extern .func __assertfail(.param .b64 p0);
.extern .shared .align 16 .b8 smem[];

.visible .entry k(
	.param .u64 k_param_0,
	.param .u32 k_param_1
)
.maxntid 128, 1, 1
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<9>;
	.loc	1 3 0
	mov.u32 	%r1, %tid.x; mov.u32 %r2, 0;   // two statements; one line
	setp.eq.s32 	%p1, %r1, 0;
	@!%p1 bra 	$L__BB0_2;
	// begin inline asm
	{
	.reg .pred P1;
	LAB_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 P1, [%r2], %r1;
	@P1 bra DONE;
	bra LAB_WAIT;
	DONE:
	}
	// end inline asm
	{
	.reg .pred P1;
	LAB_WAIT:
	ld.shared.v2.u32 	{%r3, %r4}, [%r2+8];   /* comment with ; inside */
	@!P1 bra LAB_WAIT;
	}
$L__BB0_2:
	st.shared.u32 	[%r2], %r1;
	ret;
}
"""


def test_statements_kinds_and_lines():
    m = parse(SNIPPET)
    assert m.version == "9.5" and m.target == "sm_90a"
    assert [f.name for f in m.functions] == ["k"]       # the .extern declaration is not a function
    f = m.functions[0]
    assert f.params == ["k_param_0", "k_param_1"]
    instrs = f.instrs()
    assert [s.op for s in instrs[:2]] == ["mov.u32", "mov.u32"]
    assert instrs[0].line == instrs[1].line              # two statements on one line
    loc = next(s for s in f.stmts if s.text.startswith(".loc"))
    assert loc.kind == "directive" and loc.text == ".loc\t1 3 0"


def test_guards_and_operands():
    f = parse(SNIPPET).functions[0]
    bra = next(s for s in f.instrs() if s.op == "bra" and s.pred == "%p1")
    assert bra.pred_neg and bra.operands == ["$L__BB0_2"]
    ld = next(s for s in f.instrs() if s.base == "ld")
    assert ld.op == "ld.shared.v2.u32"
    assert ld.operands == ["{%r3, %r4}", "[%r2+8]"]


def test_labels_resolve_per_scope():
    f = parse(SNIPPET).functions[0]
    loops = [s for s in f.instrs() if s.op == "bra" and s.operands == ["LAB_WAIT"]]
    targets = {f.resolve_label("LAB_WAIT", s.scope) for s in loops}
    assert len(targets) == 2                             # same name, two different scopes
    for s in loops:
        assert f.stmts[f.resolve_label("LAB_WAIT", s.scope)].scope == s.scope
    assert f.resolve_label("LAB_WAIT", 0) is None        # not visible outside its block


def test_unedited_text_is_unchanged():
    m = parse(SNIPPET)
    assert Editor(m).text() == SNIPPET


CORPUS = sorted(glob.glob(str(ROOT / "corpus/out/*/*.ptx")))


@pytest.mark.skipif(not CORPUS, reason="run corpus/build.py first")
def test_corpus_round_trip_and_branch_targets():
    for path in CORPUS:
        m = parse_file(path)
        assert Editor(m).text() == m.text, path
        for f in m.functions:
            for s in f.instrs():
                if s.base == "bra":
                    assert f.resolve_label(s.operands[-1], s.scope) is not None, (path, s)
