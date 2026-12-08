import pathlib
import shutil
import subprocess

import pytest

from fencecut.edit import Editor
from fencecut.ptx import parse, parse_file
from runner import cuda

ROOT = pathlib.Path(__file__).resolve().parents[1]
FENCE = "fence.proxy.async.shared::cta;"


def kernel(body: str, target: str = "sm_90a") -> str:
    return (f".version 9.5\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n{{\n{body}}}\n")


def ops(text: str) -> list[str]:
    return [s.text if s.kind == "label" else s.op for s in parse(text).functions[0].stmts
            if s.kind in ("instr", "label")]


def test_insert_before_and_after():
    m = parse(kernel("\t.reg .b32 %r<3>;\n\tmov.u32 %r1, 1; mov.u32 %r2, 2;\n\tret;\n"))
    first_mov, _, ret = m.functions[0].instrs()
    ed = Editor(m)
    ed.insert_after(first_mov, FENCE)
    ed.insert_before(ret, FENCE)
    out = ed.text()
    assert ops(out) == ["mov.u32", "fence.proxy.async.shared::cta", "mov.u32",
                        "fence.proxy.async.shared::cta", "ret"]
    assert "\tfence.proxy.async.shared::cta;\n\tret;" in out


def test_comment_out_keeps_line_numbers():
    src = kernel("\t.reg .b32 %r<3>;\n\tmov.u32 %r1, 1;\n\tret;\n")
    m = parse(src)
    ed = Editor(m)
    ed.comment_out(m.functions[0].instrs()[0])
    out = ed.text()
    assert ops(out) == ["ret"]
    assert out.count("\n") == src.count("\n")


def test_split_edge_after_fallthrough_code():
    body = ("\t.reg .pred %p<2>;\n\t.reg .b32 %r<3>;\n\tsetp.eq.u32 %p1, %r1, 0;\n"
            "\t@%p1 bra L1;\n\tmov.u32 %r2, 5;\nL1:\n\tret;\n")
    m = parse(kernel(body))
    branch = next(s for s in m.functions[0].instrs() if s.base == "bra")
    ed = Editor(m)
    label = ed.split_edge(branch, "L1", [FENCE])
    out = ed.text()
    assert f"@%p1 bra {label};" in out
    # the code above L1 falls through, so it must jump over the new block
    assert ops(out)[-7:] == ["mov.u32", "bra.uni", f"{label}:", "fence.proxy.async.shared::cta",
                             "bra.uni", "L1:", "ret"]


def test_split_edge_after_unconditional_branch():
    body = ("\t.reg .pred %p<2>;\n\tsetp.eq.u32 %p1, 1, 0;\n\t@%p1 bra L1;\n\tbra.uni L2;\n"
            "L1:\n\tmembar.cta;\nL2:\n\tret;\n")
    m = parse(kernel(body))
    branch = next(s for s in m.functions[0].instrs() if s.pred)
    ed = Editor(m)
    label = ed.split_edge(branch, "L1", [FENCE])
    # nothing falls into L1, so no extra jump is added before the new block
    assert ops(ed.text())[2:8] == ["bra.uni", f"{label}:", "fence.proxy.async.shared::cta",
                                   "bra.uni", "L1:", "membar.cta"]


def test_split_edges_share_one_trampoline():
    body = ("\t.reg .pred %p<3>;\n\t.reg .b32 %r<3>;\n\tsetp.eq.u32 %p1, %r1, 0;\n\tsetp.eq.u32 %p2, %r1, 1;\n"
            "\t@%p1 bra L1;\n\tmov.u32 %r2, 5;\n\t@%p2 bra L1;\n\tmov.u32 %r2, 6;\nL1:\n\tret;\n")
    m = parse(kernel(body))
    b1, b2 = [s for s in m.functions[0].instrs() if s.base == "bra"]
    ed = Editor(m)
    label = ed.split_edges([b1, b2], "L1", [FENCE])
    out = ed.text()
    assert out.count(f"bra {label};") == 2 and out.count(f"{label}:") == 1
    assert ops(out)[-7:] == ["mov.u32", "bra.uni", f"{label}:", "fence.proxy.async.shared::cta",
                             "bra.uni", "L1:", "ret"]


def test_split_edges_rejects_different_targets():
    body = ("\t.reg .pred %p<2>;\n\tsetp.eq.u32 %p1, 1, 0;\n\t@%p1 bra L1;\n\t@%p1 bra L2;\n"
            "L1:\n\tmembar.cta;\nL2:\n\tret;\n")
    m = parse(kernel(body))
    b1, b2 = [s for s in m.functions[0].instrs() if s.base == "bra"]
    with pytest.raises(ValueError):
        Editor(m).split_edges([b1, b2], "L1", [FENCE])


JUMP_TABLE = """\
	.reg .b32 %r<4>;
	.reg .b64 %rd<6>;
	ld.param.u64 %rd1, [k_in];
	ld.param.u64 %rd2, [k_out];
	cvta.to.global.u64 %rd3, %rd1;
	cvta.to.global.u64 %rd4, %rd2;
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd5, %r1, 4;
	add.s64 %rd3, %rd3, %rd5;
	add.s64 %rd4, %rd4, %rd5;
	ld.global.u32 %r2, [%rd3];
ts: .branchtargets L0, L1, L2;
	brx.idx %r2, ts;
L0:
	mov.u32 %r3, 10;
	bra.uni END;
L1:
	mov.u32 %r3, 11;
	bra.uni END;
L2:
	mov.u32 %r3, 12;
END:
	st.global.u32 [%rd4], %r3;
	ret;
"""


def split_jump_table(target: str) -> str:
    m = parse(kernel(JUMP_TABLE, target))
    brx = next(s for s in m.functions[0].instrs() if s.base == "brx")
    ed = Editor(m)
    label = ed.split_edge(brx, "L1", ["membar.cta;"])
    out = ed.text()
    assert f".branchtargets L0, {label}, L2;" in out
    return out


def split_jump_table_twice(target: str) -> str:
    """Split two edges of one jump table: both renames land in the same .branchtargets."""
    m = parse(kernel(JUMP_TABLE, target))
    brx = next(s for s in m.functions[0].instrs() if s.base == "brx")
    ed = Editor(m)
    l1 = ed.split_edge(brx, "L1", ["membar.cta;"])
    l2 = ed.split_edge(brx, "L2", ["membar.cta;"])
    out = ed.text()
    assert f".branchtargets L0, {l1}, {l2};" in out
    return out


def test_split_one_label_twice_is_an_error():
    m = parse(kernel(JUMP_TABLE))
    brx = next(s for s in m.functions[0].instrs() if s.base == "brx")
    ed = Editor(m)
    ed.split_edge(brx, "L1", ["membar.cta;"])
    with pytest.raises(ValueError):
        ed.split_edge(brx, "L1", ["membar.cta;"])


needs_ptxas = pytest.mark.skipif(shutil.which("ptxas") is None, reason="ptxas not found")


def assembles(ptx: str, arch: str, tmp_path) -> bool:
    src = tmp_path / "k.ptx"
    src.write_text(ptx)
    res = subprocess.run(["ptxas", f"-arch={arch}", "-o", str(tmp_path / "k.cubin"), str(src)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    return True


@needs_ptxas
def test_split_jump_table_assembles(tmp_path):
    assert assembles(split_jump_table("sm_90a"), "sm_90a", tmp_path)


@needs_ptxas
def test_split_jump_table_twice_assembles(tmp_path):
    assert assembles(split_jump_table_twice("sm_90a"), "sm_90a", tmp_path)


LITMUS = {"war.sm_90a.ptx": "sm_90a", "wga.sm_90a.ptx": "sm_90a", "tca.sm_100a.ptx": "sm_100a"}


@needs_ptxas
@pytest.mark.parametrize("name", sorted(LITMUS))
def test_heavily_edited_litmus_kernels_assemble(name, tmp_path):
    """Add a fence after every shared store, remove every proxy fence, and split every
    conditional branch with a fence: the result must still assemble."""
    path = ROOT / "corpus/out/litmus" / name
    if not path.exists():
        pytest.skip("run corpus/build.py litmus first")
    m = parse_file(path)
    ed = Editor(m)
    for f in m.functions:
        for s in f.instrs():
            if s.base == "st" and "shared" in s.op or s.base == "stmatrix":
                ed.insert_after(s, FENCE)
            elif s.op.startswith("fence.proxy.async"):
                ed.comment_out(s)
            elif s.base == "bra" and s.pred is not None:
                ed.split_edge(s, s.operands[-1], [FENCE])
    out = ed.text()
    assert out.count("$fencecut_") > 0
    assert assembles(out, LITMUS[name], tmp_path)


gpu = pytest.mark.skipif(not cuda.available() or shutil.which("nvcc") is None,
                         reason="needs a local CUDA GPU and nvcc")


@gpu
def test_split_branches_keep_results_on_gpu(tmp_path):
    """Split every conditional branch of a loop-heavy kernel; outputs must not change."""
    arch = "sm_89"
    ptx_path = tmp_path / "branchy.ptx"
    subprocess.run(["nvcc", "-ptx", "-O3", f"-arch={arch}", "-o", str(ptx_path),
                    str(ROOT / "tests/data/branchy.cu")], check=True)
    m = parse_file(ptx_path)
    ed = Editor(m)
    branches = [s for s in m.functions[0].instrs() if s.base == "bra" and s.pred is not None]
    assert len(branches) >= 4
    for s in branches:
        ed.split_edge(s, s.operands[-1], ["membar.cta;"])
    gpu = cuda.Cuda()
    inputs = list(range(-8, 4088))
    before = gpu.run_int_kernel(m.text.encode(), "branchy", inputs, [500], block=128)
    after = gpu.run_int_kernel(ed.text().encode(), "branchy", inputs, [500], block=128)
    assert before == after
    assert len(set(before)) > 50      # the kernel really took many different paths


@gpu
def test_split_jump_table_on_gpu():
    gpu = cuda.Cuda()
    inputs = [0, 1, 2] * 32
    before = gpu.run_int_kernel(kernel(JUMP_TABLE, "sm_89").encode(), "k", inputs, [0], block=96)
    after = gpu.run_int_kernel(split_jump_table("sm_89").encode(), "k", inputs, [0], block=96)
    assert before == after == [10, 11, 12] * 32


@gpu
def test_split_jump_table_twice_on_gpu():
    gpu = cuda.Cuda()
    inputs = [0, 1, 2] * 32
    after = gpu.run_int_kernel(split_jump_table_twice("sm_89").encode(), "k", inputs, [0], block=96)
    assert after == [10, 11, 12] * 32
