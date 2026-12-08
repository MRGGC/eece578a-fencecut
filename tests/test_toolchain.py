"""ptxas / cuobjdump wrappers and the corpus iterator (fencecut.toolchain)."""
import shutil

import pytest

from fencecut.toolchain import (CorpusFile, assemble, corpus_files, parse_verbose, ptxas_command,
                                sass_functions)

needs_cuda = pytest.mark.skipif(any(shutil.which(t) is None for t in ("ptxas", "cuobjdump", "nvcc",
                                                                       "systemd-run")),
                                reason="CUDA tools or systemd-run not found")

KERNEL = """\
.version 8.0
.target sm_90a
.address_size 64

.visible .entry k(.param .u64 k_out)
{
	.reg .b32 %r<3>;
	.reg .b64 %rd<3>;
	ld.param.u64 %rd1, [k_out];
	cvta.to.global.u64 %rd2, %rd1;
	mov.u32 %r1, %tid.x;
	st.global.u32 [%rd2], %r1;
	ret;
}
"""


def test_corpus_files_order_and_filter():
    files = corpus_files()
    assert files, "no corpus"
    assert all(isinstance(f, CorpusFile) and f.path.is_absolute() and f.path.exists() for f in files)
    names = [f.path.name for f in files]
    heavy = [n for n in names if n.startswith(("cutlass_ex88", "cutlass_ex77"))]
    if heavy:
        assert names[-len(heavy):] == heavy
        assert heavy[0].startswith("cutlass_ex88")
    light = [f for f in files if not f.path.name.startswith(("cutlass_ex88", "cutlass_ex77"))]
    assert [str(f.path) for f in light] == sorted(str(f.path) for f in light)
    litmus = corpus_files(suites=["litmus"])
    assert litmus and {f.suite for f in litmus} == {"litmus"}
    war = next(f for f in litmus if f.name == "war" and f.arch == "sm_90a")
    assert war.key == "litmus/war.sm_90a" and "cmd" in war.meta
    unsorted = corpus_files(heavy_last=False)
    assert [str(f.path) for f in unsorted] == sorted(str(f.path) for f in unsorted)


@needs_cuda
def test_ptxas_command_nvcc_and_triton():
    war = next(f for f in corpus_files(suites=["litmus"]) if f.name == "war" and f.arch == "sm_90a")
    argv = ptxas_command(war)
    assert argv[0] == "ptxas" and "-arch=sm_90a" in argv
    assert "-o" not in argv and not any(w.endswith((".ptx", ".cubin")) for w in argv)
    assert ptxas_command(war) == argv        # cached
    triton = corpus_files(suites=["triton"])
    if triton:
        assert ptxas_command(triton[0]) == triton[0].meta["ptxas"]


def test_parse_verbose():
    text = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'k1' for 'sm_90a'
ptxas info    : Function properties for k1
    0 bytes stack frame, 8 bytes spill stores, 4 bytes spill loads
ptxas info    : Used 40 registers, used 2 barriers
ptxas info    : Compiling entry function 'k2' for 'sm_90a'
ptxas info    : Function properties for k2
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 168 registers, used 1 barriers, 16 bytes smem
"""
    regs, spills = parse_verbose(text)
    assert regs == {"k1": 40, "k2": 168}
    assert spills == {"k1": (8, 4), "k2": (0, 0)}


@needs_cuda
def test_assemble_and_sass(tmp_path):
    r = assemble(KERNEL, "sm_90a", tmp_path, cap="1G")
    assert r.ok and r.returncode == 0 and r.cubin is not None and r.cubin.exists(), r.stderr
    assert r.registers.get("k", 0) > 0 and r.spills["k"] == (0, 0)
    assert r.seconds > 0
    sass = sass_functions(r.cubin)
    assert list(sass) == ["k"]
    assert any(t.startswith("STG") for t in sass["k"]) and sass["k"][-1].startswith("EXIT")


@needs_cuda
def test_assemble_failure(tmp_path):
    r = assemble(KERNEL.replace("mov.u32 %r1, %tid.x;", "mov.u32 %r1, %nonsense;"), "sm_90a", tmp_path,
                 argv=["ptxas", "-arch=sm_90a"], name="bad")
    assert not r.ok and r.cubin is None and r.returncode != 0
    assert "nonsense" in r.stderr
