"""The async -> generic check (P3 step 9; H§4.5, P8): a TMA store's source overwritten by other
threads after the issuer's wait_group.read and a barrier, with no fence: a warning that relies on
M★⁺, off by default. Snippets in the style of tests/test_check.py (helper copied)."""
import shutil
import subprocess

import pytest

from fencecut import graph
from fencecut.asyncgen import TAG, async_generic
from fencecut.check import check
from fencecut.classify import module_symbols
from fencecut.ptx import parse

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 128 .b8 other[256];
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, other;
\tmov.u32 %r4, 256;
\tsetp.eq.u32 %p1, %r1, 0;
"""


def kernel(lines):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (".version 9.5\n.target sm_90a\n.address_size 64\n\n"
            ".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out\n)\n"
            f"{{\n{HEAD}{body}}}\n")


ST = "st.shared.u32 [%r2], %r1;"
ST_OTHER = "st.shared.u32 [%r3], %r1;"
FENCE = "fence.proxy.async.shared::cta;"
STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
COMMIT = "cp.async.bulk.commit_group;"
WAIT_READ = "cp.async.bulk.wait_group.read 0;"
WAIT_RESTRICT = "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"


def epilogue(after_wait=(), writer=(ST,), wait=WAIT_READ):
    """CUTLASS epilogue shape: all threads write, barrier, the issuer stores and waits, barrier,
    all threads overwrite the staging buffer."""
    return [ST, FENCE, "bar.sync 0;", "@!%p1 bra SKIP;", STORE, COMMIT, wait, *after_wait,
            "SKIP:", "bar.sync 0;", *writer, "ret;"]


SNIPPETS = {
    "reuse": kernel(epilogue()),
    "reuse_fenced_issuer": kernel(epilogue(after_wait=(FENCE,))),
    "reuse_fenced_writer": kernel(epilogue(writer=(FENCE, ST))),
    "reuse_other_buffer": kernel(epilogue(writer=(ST_OTHER,))),
    "same_thread": kernel([ST, FENCE, STORE, COMMIT, WAIT_READ, ST, "ret;"]),
    "no_wait": kernel([ST, FENCE, "bar.sync 0;", "@!%p1 bra SKIP;", STORE, COMMIT,
                       "SKIP:", "bar.sync 0;", ST, "ret;"]),
    "restrict_wait": kernel(epilogue(wait=WAIT_RESTRICT)),
}


def build(name):
    mod = parse(SNIPPETS[name])
    sym = module_symbols(mod)
    return graph.build_graph(mod, mod.functions[0], (set(sym[0]), set(sym[1])))


def op_line(fg, prefix, nth=-1):
    return [k for k, s in enumerate(fg.classified.instrs) if s.op.startswith(prefix)][nth]


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippets_assemble(name, tmp_path):
    if shutil.which("ptxas") is None:
        pytest.skip("ptxas not installed")
    (tmp_path / "k.ptx").write_text(SNIPPETS[name])
    r = subprocess.run(["ptxas", "-arch=sm_90a", str(tmp_path / "k.ptx"), "-o", str(tmp_path / "k.cubin")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_reuse_after_wait_and_barrier_is_flagged():
    fg = build("reuse")
    res = async_generic(fg)
    (f,) = res.findings
    assert f.op == op_line(fg, "cp.async.bulk.global") and f.wait == op_line(fg, "cp.async.bulk.wait_group")
    assert f.writes == [op_line(fg, "st.shared")] and f.may_alias == f.writes
    assert TAG in f.tags
    assert f.witness[0] == ("out", f.wait) and f.witness[-1] == ("in", f.writes[0])
    assert any(isinstance(n, tuple) and n[0] == "hub" for n in f.witness)


def test_fence_after_the_wait_clears_it():
    assert async_generic(build("reuse_fenced_issuer")).findings == []


def test_fence_in_the_writer_clears_it():
    # the same path rule as the Relaxed reading: a fence anywhere on the route counts
    assert async_generic(build("reuse_fenced_writer")).findings == []


def test_disjoint_buffer_is_flagged_but_not_may_alias():
    (f,) = async_generic(build("reuse_other_buffer")).findings
    assert f.may_alias == []
    assert async_generic(build("reuse_other_buffer"), address=False).findings[0].may_alias == f.writes


def test_issuer_reuse_is_ordered():
    assert async_generic(build("same_thread")).findings == []


def test_no_wait_is_listed():
    fg = build("no_wait")
    res = async_generic(fg)
    assert res.findings == [] and res.no_wait == [op_line(fg, "cp.async.bulk.global")]


def test_restrict_wait_is_not_a_completion_for_generic_writes():
    fg = build("restrict_wait")
    res = async_generic(fg)
    assert res.findings == [] and res.no_wait == [op_line(fg, "cp.async.bulk.global")]


def test_off_by_default_and_no_verdict_change():
    fg = build("reuse")
    off = check(fg, readings=("relaxed",), explain=False)
    on = check(fg, readings=("relaxed",), explain=False, async_generic=True)
    assert off.async_generic is None and len(on.async_generic.findings) == 1
    assert off.verdict == on.verdict and on.counts["async_generic"] == 1
