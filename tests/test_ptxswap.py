"""hw/ptxswap/core.py: the pure-Python parts of the PTX-swap kit (dryrun parsing, replay script,
intermediates, PTX identity, SASS fence sites, manifests)."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
from dataclasses import dataclass

import pytest

from hw.ptxswap import core

ROOT = pathlib.Path(__file__).resolve().parents[1]
D = "/w/build/hw/k/original"
DRYRUN = f"""#$ _NVVM_BRANCH_=nvvm
#$ CUDA_ROOT=/usr/local/cuda
#$ LD_LIBRARY_PATH=/usr/local/cuda/bin/../lib:/usr/local/cuda/lib64
#$ PATH=/usr/local/cuda/bin/../nvvm/bin:/usr/local/cuda/bin:/usr/bin
#$ INCLUDES="-I/usr/local/cuda/bin/../targets/x86_64-linux/include"
#$ gcc -std=c++17 -E -x c++ "/w/src/x.cu" -o "{D}/keep/x.cpp1.ii"
#$ "$CICC_PATH/cicc" --c++17 "{D}/keep/x.compute_90.cpp1.ii" -o "{D}/keep/x.compute_90.ptx"
#$ ptxas -arch=compute_90 -m64  --generate-line-info "{D}/keep/x.compute_90.ptx"
#$ "$CICC_PATH/cicc" --c++17 "{D}/keep/x.compute_90a.cpp1.ii" -o "{D}/keep/x.compute_90a.ptx"
#$ ptxas -arch=sm_90a -m64  --generate-line-info "{D}/keep/x.compute_90a.ptx"  -o "{D}/keep/x.compute_90a.sm_90a.cubin"
#$ fatbinary --create="{D}/keep/x.fatbin" -64 --ident="/w/src/x.cu" "--image3=kind=ptx,sm=90,file={D}/keep/x.compute_90.ptx" "--image3=kind=elf,sm=90a,file={D}/keep/x.compute_90a.sm_90a.cubin" "--image3=kind=ptx,sm=90a,file={D}/keep/x.compute_90a.ptx" --embedded-fatbin="{D}/keep/x.fatbin.c"
#$ gcc -c -x c++ "{D}/keep/x.compute_90a.cudafe1.cpp" -o "{D}/keep/x.o"
#$ nvlink -m64 --arch=sm_90a "{D}/keep/x.o" -o "{D}/keep/k_dlink.sm_90a.cubin"
#$ fatbinary --create="{D}/keep/k_dlink.fatbin" -64 -link "--image3=kind=elf,sm=90a,file={D}/keep/k_dlink.sm_90a.cubin"
#$ g++ -m64 -o "{D}/k" "{D}/keep/k_dlink.o" "{D}/keep/x.o" -lcudart_static
noise that is not a step
"""


def test_flags_from_corpus_cmd():
    cmd = ["nvcc", "-arch=sm_100a", "-ptx", "-O3", "-std=c++17", "-DGEMM_SM100", "-o", "/o/x.ptx", "/s/g.cu"]
    flags, src, arch = core.flags_from_corpus_cmd(cmd)
    assert flags == ["-arch=sm_100a", "-O3", "-std=c++17", "-DGEMM_SM100"]
    assert (src, arch) == ("/s/g.cu", "sm_100a")
    with pytest.raises(ValueError):
        core.flags_from_corpus_cmd(["nvcc", "-arch=sm_89", "-ptx", "-o", "o", "x.cu"])
    with pytest.raises(ValueError):
        core.flags_from_corpus_cmd(["clang", "x.cu"])


def test_names():
    assert core.compute_of("sm_100a") == "compute_100a"
    assert core.kept_ptx_name("/a/77_blackwell_fmha.cu", "sm_100a") == "77_blackwell_fmha.compute_100a.ptx"
    assert core.kept_cubin_name("/a/cutlass_gemm.cu", "sm_90a") == "cutlass_gemm.compute_90a.sm_90a.cubin"
    cmd = core.build_cmd(["-arch=sm_90a", "-O3"], "/s/g.cu", "/b/g", "/b/keep")
    assert cmd == ["nvcc", "-arch=sm_90a", "-O3", "-cudart", "static", "-o", "/b/g", "--keep", "--keep-dir",
                   "/b/keep", "/s/g.cu"]
    assert "--keep" not in core.build_cmd([], "/s/g.cu", "/b/g", None)


def test_dryrun_and_replay_steps():
    lines = core.dryrun_lines(DRYRUN)
    assert len(lines) == 15 and not any("noise" in l for l in lines)
    exports, steps = core.replay_steps(lines, "sm_90a", f"{D}/keep", "x.compute_90a.ptx")
    assert exports == ["export LD_LIBRARY_PATH=/usr/local/cuda/bin/../lib:/usr/local/cuda/lib64",
                       "export PATH=/usr/local/cuda/bin/../nvvm/bin:/usr/local/cuda/bin:/usr/bin"]
    assert core.step_names(steps) == ["ptxas", "fatbinary", "gcc", "nvlink", "fatbinary", "g++"]
    assert steps[0].startswith("ptxas -arch=sm_90a ")      # not the compute_90 ptxas run before cicc 90a
    script = core.replay_script(exports, steps)
    assert script.splitlines()[0] == "set -e" and "set -x" in script and script.endswith("\n")
    assert "cicc" not in script and "cpp1.ii" not in script


def test_replay_steps_refuses():
    lines = core.dryrun_lines(DRYRUN)
    with pytest.raises(ValueError, match="no 'ptxas -arch=sm_100a'"):
        core.replay_steps(lines, "sm_100a", f"{D}/keep", "x.compute_100a.ptx")
    with pytest.raises(ValueError, match="does not read"):
        core.replay_steps(lines, "sm_90a", "/elsewhere/keep", "x.compute_90a.ptx")


def test_retarget():
    lines = core.dryrun_lines(DRYRUN)
    mine = core.retarget(lines, D, "/w/build/hw/k/rd")
    assert not any(D + "/" in l for l in mine)
    assert any('-o "/w/build/hw/k/rd/k"' in l for l in mine)
    exports, steps = core.replay_steps(mine, "sm_90a", "/w/build/hw/k/rd/keep", "x.compute_90a.ptx")
    assert '"/w/build/hw/k/rd/keep/x.compute_90a.ptx"' in steps[0]
    assert core.retarget(lines, D, D) == lines
    # a sibling directory whose name starts like the original is not touched
    assert core.retarget([f"{D}2/x"], D, "/n") == [f"{D}2/x"]


def test_copy_intermediates(tmp_path: pathlib.Path):
    src, dst = tmp_path / "original/keep", tmp_path / "rd/keep"
    src.mkdir(parents=True)
    for name, data in {"x.compute_90a.ptx": b"old ptx", "x.compute_90a.sm_90a.cubin": b"elf",
                       "x.fatbin": b"f", "x.fatbin.c": b"f", "x.o": b"o", "k_dlink.reg.c": b"r",
                       "x.cpp1.ii": b"ii", "x.compute_90a.cudafe1.gpu": b"g", "x.module_id": b"id",
                       "x.compute_90a.cudafe1.cpp": f'#line 1 "{src}/x.cudafe1.stub.c"'.encode(),
                       "x.compute_90a.cudafe1.stub.c": b"stub"}.items():
        (src / name).write_bytes(data)
    copied = core.copy_intermediates(src, dst, "x.compute_90a.ptx", b"new ptx")
    assert copied == ["x.compute_90a.cudafe1.cpp", "x.compute_90a.cudafe1.stub.c", "x.module_id"]
    assert (dst / "x.compute_90a.ptx").read_bytes() == b"new ptx"
    assert (dst / "x.compute_90a.cudafe1.cpp").read_text() == f'#line 1 "{dst}/x.cudafe1.stub.c"'
    assert not (dst / "x.o").exists() and not (dst / "x.cpp1.ii").exists()


def test_ptx_identity():
    a = '.version 9.0\n\t.file\t1 "/usr/local/cuda/include/x.h"\nmov.u32 %r1, 1;\n'
    b = '.version 9.0\n\t.file\t1 "/opt/cuda/include/x.h"\nmov.u32 %r1, 1;\n'
    r = core.ptx_identity(a, b)
    assert r["only_file_lines"] and not r["identical"] and r["changed_lines"] == 2
    assert core.ptx_identity(a, a)["identical"]
    c = b.replace("%r1, 1", "%r1, 2")
    r = core.ptx_identity(a, c)
    assert not r["only_file_lines"] and r["non_file_diff"]
    r = core.ptx_identity(a, b + "ret;\n")      # an added line is not a .file difference
    assert not r["only_file_lines"]


@dataclass
class _Insn:
    addr: int
    text: str


def test_fence_sites():
    funcs = {"k": [_Insn(0x10, "MEMBAR.ALL.CTA"), _Insn(0x20, "FENCE.VIEW.ASYNC.S"), _Insn(0x30, "EXIT")],
             "ref": [_Insn(0, "EXIT")]}
    s = core.fence_sites(funcs)
    assert s["k"] == {"fence_view_async": ["0x20"], "fence_count": 1, "insns": 3}
    assert s["ref"]["fence_count"] == 0


def test_manifest(tmp_path: pathlib.Path):
    (tmp_path / "a").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/b").write_bytes(b"y")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__/c.pyc").write_bytes(b"z")
    m = core.manifest(tmp_path)
    assert sorted(m) == ["a", "sub/b"]
    assert m["a"] == core.sha256_bytes(b"x")
    assert core.check_manifest(tmp_path, m) == []
    (tmp_path / "a").write_bytes(b"changed")
    assert core.check_manifest(tmp_path, m | {"gone": "0"}) == ["a: sha256 differs", "gone: missing"]


# ---------------------------------------------------------------------------------- worker (fake binaries)

FAKE_GEMM = r'''#!/usr/bin/env python3
import json, sys
m, n, k, iters, seed, check = map(int, sys.argv[1:7])
variant = "VARIANT"
h = "%016x" % (m * 1000003 + n * 7919 + k * 31 + seed)
bad = 5 if variant == "stripped" and seed == 2 else 0
print(json.dumps({"ok": bad == 0, "mismatches": bad, "d_hash": h if not bad else "f" * 16, "ref_hash": h,
                  "checked_iterations": iters, "iter_mismatches_total": 0, "iter_hash_differs": 0,
                  "iter_mismatches": [0] * iters, "ms_per_gemm": 0.1}))
sys.exit(0 if bad == 0 else 2)
'''

FAKE_EX = r'''#!/usr/bin/env python3
import sys
print("Disposition: Passed" if "VARIANT" != "broken" else "Disposition: Failed")
sys.exit(0)
'''


def _fake_part(tmp_path: pathlib.Path) -> pathlib.Path:
    from hw.ptxswap import part as partmod
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for v in ("original", "rd", "stripped"):
        p = src / f"g__{v}"
        p.write_text(FAKE_GEMM.replace("VARIANT", v))
        files[f"bin/g__{v}"] = p
    for v in ("original", "rr", "broken"):
        p = src / f"e__{v}"
        p.write_text(FAKE_EX.replace("VARIANT", v))
        files[f"bin/e__{v}"] = p
    d = tmp_path / "part"
    d.mkdir()
    (d / "bins.tar.xz").write_bytes(partmod.xz_tar(files))
    plan = {"name": "fake", "budget_s": 60, "archive": "bins.tar.xz",
            "gemm_shapes": [[64, 64, 64, 2], [72, 64, 64, 2]], "seeds": [1, 2, 3],
            "gemms": [{"config": "g", "variants": ["rd", "stripped"], "probes": ["stripped"]}],
            "examples": [{"kernel": "e", "variants": ["rr", "broken"],
                          "runs": [{"label": "one", "args": [], "ok_regex": r"Disposition: Passed", "ok_count": 1,
                                    "bad_regex": r"Disposition: Failed"}]}],
            "binaries": {arc: core.sha256(p) for arc, p in files.items()}}
    (d / "plan.json").write_text(json.dumps(plan))
    shutil.copy2(ROOT / "hw/ptxswap/worker.py", d / "run.py")
    return d


def test_worker_with_fake_binaries(tmp_path: pathlib.Path):
    d = _fake_part(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "fake.json").read_text())
    s = res["summary"]
    # gemm: 2 shapes x 3 seeds x rd; examples: rr and broken (1 run each)
    assert s["cases"] == 6 + 2
    assert s["failed"] == 1                                    # the broken example only
    assert [c["variant"] for c in res["cases"] if not c["pass"]] == ["broken"]
    assert s["determinism_failed"] == 0 and s["self_test_failed"] == 0 and s["self_test_checked"] == 2
    assert s["probe_runs"] == 6 and s["probe_mismatching"] == 2   # stripped mismatches at seed 2 only
    assert res["ok"] is False and res["sha256_ok"] is True
    assert (out / "fake.log.jsonl").exists()


def test_worker_refuses_a_changed_binary(tmp_path: pathlib.Path):
    d = _fake_part(tmp_path)
    plan = json.loads((d / "plan.json").read_text())
    plan["binaries"]["bin/g__rd"] = "0" * 64
    (d / "plan.json").write_text(json.dumps(plan))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 1
    res = json.loads((out / "fake.json").read_text())
    assert res["sha256_ok"] is False and "bin/g__rd" in res["error"]


def test_ship_steps():
    lines = core.dryrun_lines(DRYRUN)
    _, steps = core.replay_steps(lines, "sm_90a", f"{D}/keep", "x.compute_90a.ptx")
    ship = core.ship_steps(steps, "sm_90a", "x.fatbin")
    changed = [(a, b) for a, b in zip(steps, ship) if a != b]
    assert len(changed) == 1 and len(ship) == len(steps)
    a, b = changed[0]
    assert "kind=ptx,sm=90a" in a and "kind=ptx,sm=90a" not in b      # the variant's PTX image is gone
    assert "kind=elf,sm=90a" in b and "kind=ptx,sm=90," in b            # the cubin and generic PTX stay
    assert " -64 --compress-mode=none " in b
    assert all("compress-mode" not in s for s in ship if "k_dlink.fatbin" in s)
    with pytest.raises(ValueError, match="one fatbinary step"):
        core.ship_steps(steps, "sm_90a", "other.fatbin")
    with pytest.raises(ValueError, match="sm_100a PTX image"):
        core.ship_steps(steps, "sm_100a", "x.fatbin")
