"""cp.async.mbarrier.arrive after a completing wait tracks no copy (sync.cpasync_pending): the
copies already landed at the wait, their own completion point (P4-CA). This is FlashAttention-3
PR #3009's fix (cp_async_wait<0>, fence, arrive), which the checker must tell from the unfixed form."""
import shutil
import subprocess

import pytest

from fencecut import graph
from fencecut.check import check
from fencecut.classify import module_symbols
from fencecut.ptx import parse

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 8 .b64 bar;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tsetp.eq.u32 %p1, %r1, 0;
"""


def kernel(lines):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (".version 9.5\n.target sm_90a\n.address_size 64\n\n"
            ".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out\n)\n"
            f"{{\n{HEAD}{body}}}\n")


CP = "cp.async.cg.shared.global [%r2], [%rd1], 16;"
ARRIVE = ["cp.async.mbarrier.arrive.shared.b64 [%r3];", "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"]
FENCE = "fence.proxy.async.shared::cta;"
WAIT = ["WAIT:", "mbarrier.try_wait.parity.shared.b64 %p3, [%r3], 0;", "@!%p3 bra WAIT;"]
STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"


def handoff(before_arrive):
    return ["@%p1 bra ISSUE;", CP, *before_arrive, *ARRIVE, "ret;", "ISSUE:", *WAIT, STORE, "ret;"]


SNIPPETS = {
    "unfixed": kernel(handoff([])),
    "pr3009": kernel(handoff(["cp.async.wait_all;", FENCE])),
    "wait_group0": kernel(handoff(["cp.async.wait_group 0;", FENCE])),
    "wait_no_fence": kernel(handoff(["cp.async.wait_all;"])),
    "wait_group1": kernel(handoff(["cp.async.wait_group 1;", FENCE])),
    # each copy completes at the next iteration's wait, before that iteration's arrive
    "loop_completed": kernel(["@%p1 bra ISSUE;", "LOOP:", "cp.async.wait_all;", FENCE, *ARRIVE, CP,
                              "add.u32 %r5, %r5, 1;", "setp.lt.u32 %p2, %r5, 4;", "@%p2 bra LOOP;",
                              "cp.async.wait_all;", "ret;", "ISSUE:", *WAIT, STORE, "ret;"]),
    # the copy is issued after the wait and before the arrive of the same iteration
    "loop_pending": kernel(["@%p1 bra ISSUE;", "LOOP:", "cp.async.wait_all;", FENCE, CP, *ARRIVE,
                            "add.u32 %r5, %r5, 1;", "setp.lt.u32 %p2, %r5, 4;", "@%p2 bra LOOP;", "ret;",
                            "ISSUE:", *WAIT, STORE, "ret;"]),
}


def run(name):
    mod = parse(SNIPPETS[name])
    sym = module_symbols(mod)
    fg = graph.build_graph(mod, mod.functions[0], (set(sym[0]), set(sym[1])))
    rep = check(fg, readings=("relaxed", "strict"), address=False, explain=False)
    kinds = {s.instr: s.kind for s in fg.sources}
    return {s.kind for s in fg.sources}, {(f.reading, kinds[s]) for f in rep.findings for s in f.sources}


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_assemble(name, tmp_path):
    if shutil.which("ptxas") is None:
        pytest.skip("ptxas not installed")
    (tmp_path / "k.ptx").write_text(SNIPPETS[name])
    r = subprocess.run(["ptxas", "-arch=sm_90a", str(tmp_path / "k.ptx"), "-o", str(tmp_path / "k.cubin")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_unfixed_is_flagged():
    kinds, flagged = run("unfixed")
    assert "cpasync_mbar" in kinds
    assert ("relaxed", "cpasync_mbar") in flagged and ("strict", "cpasync_mbar") in flagged


@pytest.mark.parametrize("name", ["pr3009", "wait_group0"])
def test_completing_wait_then_fence_is_clean(name):
    kinds, flagged = run(name)
    assert kinds == {"cpasync_wait"} and flagged == set()


def test_completing_wait_without_fence_is_still_flagged():
    kinds, flagged = run("wait_no_fence")
    assert kinds == {"cpasync_wait"} and ("relaxed", "cpasync_wait") in flagged


def test_wait_group_1_leaves_copies_pending():
    kinds, _ = run("wait_group1")
    assert "cpasync_mbar" in kinds


def test_loop_copy_completed_by_the_next_wait():
    kinds, flagged = run("loop_completed")
    assert "cpasync_mbar" not in kinds and ("relaxed", "cpasync_mbar") not in flagged


def test_loop_copy_before_its_arrive_is_pending():
    kinds, flagged = run("loop_pending")
    assert "cpasync_mbar" in kinds and ("relaxed", "cpasync_mbar") in flagged
