"""Source lines from `.loc` / `.file` (P3 step 3, `fencecut/srcloc.py`): a hand-written snippet with
nested `inlined_at` frames, and the tags of real tma-litmus PTX."""
import pathlib

import pytest

from fencecut.ptx import parse, parse_file
from fencecut.srcloc import LineInfo, file_table

ROOT = pathlib.Path(__file__).resolve().parents[1]
LITMUS = ROOT / "corpus" / "out" / "litmus"

# Line numbers of the source file written by the `src` fixture (one tag per line).
SOURCE = """\
line 1
st.shared  // @X
line 3
cp.async.bulk  // @issue
helper()  // @slot:w
line 6
caller()
"""


def snippet(src_path: str) -> str:
    return f"""\
.version 8.5
.target sm_90a
.address_size 64

.visible .entry k()
{{
\t.reg .b32 %r<8>;
\tmov.u32 %r1, 0;
\t.loc\t1 7 3
\tmov.u32 %r2, 1;
\t.loc\t1 5 5, function_name $L__info_string1, inlined_at 1 7 3
\t.loc\t1 2 3, function_name $L__info_string2, inlined_at 1 5 5
\tst.shared.u32 [%r1], %r2;
\tadd.s32 %r3, %r2, 1;
\t.loc\t1 5 5, function_name $L__info_string1, inlined_at 1 7 3
\t.loc\t1 0 3
\tmov.u32 %r4, 2;
\t.loc\t2 9 1, function_name $L__info_string3, inlined_at 1 4 3
\tmov.u32 %r5, 3;
$L__BB0_1:
\t.loc\t1 6 1
\tret;
}}
\t.file\t1 "{src_path}"
\t.file\t2 "/opt/cuda/include/missing.h", 1700000000, 1234
"""


@pytest.fixture()
def src(tmp_path):
    p = tmp_path / "kern" / "k.cuh"
    p.parent.mkdir()
    p.write_text(SOURCE)
    return p


def test_file_table(src):
    assert file_table(snippet(str(src))) == {1: str(src), 2: "/opt/cuda/include/missing.h"}


def test_frames_nested_inlined_at(src):
    mod = parse(snippet(str(src)))
    li = LineInfo(mod, mod.function("k"))
    s = str(src)
    # 0: mov before any .loc
    assert li.frames(0) == ()
    assert li.where(0) == "" and li.tag(0) is None
    # 1: '.loc 1 7 3', a frame with no inlined_at
    assert li.frames(1) == ((s, 7),)
    # 2: two nested .loc lines: innermost first, through the chain 2 <- 5 <- 7
    assert li.frames(2) == ((s, 2), (s, 5), (s, 7))
    # 3: no new .loc, keeps the previous frames
    assert li.frames(3) == li.frames(2)
    # 4: '.loc 1 0 3' (line 0) gives no frame
    assert li.frames(4) == ()
    # 5: inlined at a call site (1 4 3) that had no .loc of its own: one outer frame, no chain
    assert li.frames(5) == (("/opt/cuda/include/missing.h", 9), (s, 4))
    # 6: after a label, a fresh top-level .loc
    assert li.frames(6) == ((s, 6),)


def test_tags_innermost_tagged_frame_wins(src):
    mod = parse(snippet(str(src)))
    li = LineInfo(mod, mod.function("k"))
    assert li.tag(1) is None                     # line 7, untagged
    assert li.tag(2) == "X"                      # line 2 '@X' beats line 5 '@slot:w'
    assert li.tag(3) == "X"
    assert li.tag(4) is None
    assert li.tag(5) == "issue"                  # the header is missing: the next frame (line 4)
    assert li.tag(6) is None
    assert li.tags() == [None, None, "X", "X", None, "issue", None]


def test_where_relative_to_source_root(src):
    mod = parse(snippet(str(src)))
    li = LineInfo(mod, mod.function("k"))
    # the root ignores /opt/ (toolkit) paths; one source file -> its own directory
    assert li.where(2) == "k.cuh:2"
    assert li.where(5) == "/opt/cuda/include/missing.h:9"


def test_missing_source_file_gives_no_tag(tmp_path):
    mod = parse(snippet(str(tmp_path / "nowhere.cuh")))
    li = LineInfo(mod, mod.function("k"))
    assert li.frames(2)[0] == (str(tmp_path / "nowhere.cuh"), 2)
    assert all(t is None for t in li.tags())


# ---- real tma-litmus PTX (corpus/out/litmus, compiled with -lineinfo)

def _needs(name):
    p = LITMUS / name
    if not p.exists():
        pytest.skip(f"{p} not built")
    return p


@pytest.fixture(scope="module")
def mpa():
    return parse_file(_needs("mpa.sm_90a.ptx"))


def test_litmus_mpa_pf_w_tags(mpa):
    f = mpa.function("tl_mpa__pf_w")
    li = LineInfo(mpa, f)
    by_line = {s.line: k for k, s in enumerate(f.instrs())}
    xi, issue = by_line[1697], by_line[1713]
    assert f.instrs()[xi].op == "st.shared.u32"
    assert li.tag(xi) == "Xi"
    assert li.where(xi) == "kernels/mpa.cuh:84"
    assert [ln for _, ln in li.frames(xi)][:3] == [84, 159, 226]
    assert f.instrs()[issue].op.startswith("cp.async.bulk.global.shared::cta")
    assert li.tag(issue) == "issue"
    assert li.where(issue) == "include/tl/ptx.cuh:174"
    tags = li.tags()
    assert tags.count("issue") == 1
    assert "X" in tags and "burst" in tags


def test_litmus_war_knob_reads_untagged():
    path = _needs("war.sm_90a.ptx")
    mod = parse_file(path)
    seen = 0
    cache = {}

    def source_line(p, ln):
        if p not in cache:
            q = pathlib.Path(p)
            cache[p] = q.read_text().splitlines() if q.exists() else []
        return cache[p][ln - 1] if 1 <= ln <= len(cache[p]) else ""

    for f in mod.entries():
        if not f.name.startswith("tl_war__"):
            continue
        li = LineInfo(mod, f)
        for k, s in enumerate(f.instrs()):
            if not s.op.startswith("ld.volatile.shared"):
                continue
            # a knob read: some frame's source line reads `sh.iters`
            if any("sh.iters" in source_line(p, ln) for p, ln in li.frames(k)):
                seen += 1
                assert li.tag(k) is None, (f.name, s.line, li.frames(k))
    assert seen >= 2
