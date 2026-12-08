"""P7 harnesses (Agent C): the profile-JSON writer, the Figure 2 rare-pattern generator and part
worker, the TileLang profile path, the GEMM driver's #ifdef FENCECUT_PROF gate and the GEMM worker's
profile mode.

The laptop GPU (sm_89) cannot run sm_90a / sm_100a code: the counter read-back is tested on a JIT-ed
sm_80 PTX toy kernel (skipped without a GPU), and the workers with fake kernels and fake binaries."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hw" / "p7"))
sys.path.insert(0, str(ROOT / "runner"))

import fig2  # noqa: E402
import profjson  # noqa: E402

from hw.ptxswap import core  # noqa: E402


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tlrun = _load("p7_tilelang_run", ROOT / "hw" / "tilelang" / "run.py")
SHA = "a" * 64


# ---------------------------------------------------------------- profile JSON

def _rec(**kw):
    args = dict(map_sha256=SHA, file="corpus/out/x.ptx", arch="sm_90a", gpu="NVIDIA H100", gpu_uuid="GPU-1",
                shape_name="it64_rare4", shape_args={"iterations": 64}, tiles=4096,
                launches=[[4, 5, 0, 0], [4, 6, 0, 0], [4, 5, 0, 0]], check={"ok": True})
    args.update(kw)
    return profjson.record(**args)


def test_record_counts_and_varying():
    r = _rec()
    assert r["counts"] == [4, 5, 0, 0] and r["launches"] == 3 and r["varying"] == [1]
    assert list(r)[:12] == list(profjson.REQUIRED)
    assert profjson.validate(r, capacity=4, counters=2) == []


def test_varying_slots():
    assert profjson.varying_slots([[1, 2]]) == []
    assert profjson.varying_slots([[1, 2], [1, 2], [0, 2]]) == [0]
    with pytest.raises(ValueError):
        profjson.varying_slots([[1, 2], [1]])
    with pytest.raises(ValueError):
        _rec(launches=[])


def test_validate_catches_problems():
    assert "slots past the 1 counters are not zero" in profjson.validate(_rec(), counters=1)
    assert any("slots, the map has" in p for p in profjson.validate(_rec(), capacity=8))
    assert any("map_sha256" in p for p in profjson.validate(_rec(map_sha256="xyz")))
    assert any(p.startswith("tiles") for p in profjson.validate(_rec(tiles=0)))
    assert any(p.startswith("shape") for p in profjson.validate(_rec(shape_name="a b")))
    bad = _rec()
    del bad["check"]["ok"]
    assert "check has no 'ok'" in profjson.validate(bad)
    assert profjson.validate({"version": 1}) and "missing counts" in profjson.validate({"version": 1})


def test_complete_a_driver_record():
    partial = {"version": 1, "shape": {"name": "64x64x64", "args": {"m": 64}}, "tiles": 1, "launches": 3,
               "counts": [16, 32, 0, 0], "varying": [3], "check": {"ok": True}}
    r = profjson.complete(partial, map_sha256=SHA, file="f.ptx", arch="sm_100a", gpu="B200", gpu_uuid="GPU-2",
                          harness={"x": 1})
    assert list(r)[:12] == list(profjson.REQUIRED) and r["harness"] == {"x": 1}
    assert profjson.validate(r, capacity=4, counters=4) == []


def test_rel_path_and_write(tmp_path):
    rel = profjson.rel_path("synthetic", "fig2_none.sm_90a", "h100", "it64_rare4")
    assert rel == "p7-profiles/synthetic/fig2_none.sm_90a/h100.it64_rare4.json"
    with pytest.raises(ValueError):
        profjson.rel_path("s", "n", "h100", "bad/name")
    p = profjson.write(tmp_path, rel, _rec())
    assert json.loads(pathlib.Path(p).read_text())["counts"] == [4, 5, 0, 0]


def _map(path: pathlib.Path, n: int = 2, capacity: int = 4, file: str = "corpus/out/x.ptx") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps({"version": 1, "file": file, "sha256": SHA, "symbol": "__fencecut_prof",
                        "declared": "added", "capacity": capacity,
                        "counters": [{"i": i, "entry": "k", "key": ["block", i]} for i in range(n)],
                        "entries": {"k": {"counters": n}}}, indent=1) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_load_map_and_profkeys_agree(tmp_path):
    from fencecut import profkeys
    sha = _map(tmp_path / "MAP.json", n=3, capacity=5)
    m = profjson.load_map(tmp_path / "MAP.json")
    assert m["sha256"] == sha == profkeys.CounterMap.load(tmp_path / "MAP.json").sha256
    assert (m["counters"], m["capacity"]) == (3, 5)
    # a record written with this map loads through profkeys.Profile
    r = _rec(map_sha256=sha, launches=[[7, 8, 9, 0, 0]])
    (tmp_path / "p.json").write_text(json.dumps(r))
    prof = profkeys.Profile.load(tmp_path / "p.json", map_path=tmp_path / "MAP.json")
    assert prof.entry_counts("k") == {("block", 0): 7, ("block", 1): 8, ("block", 2): 9} and prof.tiles == 4096


# ---------------------------------------------------------------- Figure 2

def test_rare_pattern_exact_and_deterministic():
    for n, k in [(64, 0), (64, 1), (64, 4), (64, 31), (64, 64), (63, 32), (5, 2)]:
        f = fig2.rare_pattern(n, k)
        assert len(f) == n and sum(f) == k and set(f) <= {0, 1}
        assert f == fig2.rare_pattern(n, k)
    assert fig2.rare_pattern(64, 16) != fig2.rare_pattern(64, 16, seed=fig2.PATTERN_SEED + 1)
    with pytest.raises(ValueError):
        fig2.rare_pattern(4, 5)


def test_rare_pattern_covers_every_unrolled_copy():
    # today's pattern puts every rare iteration in one copy (it % 4 == 1): not covering
    assert not fig2._covers(fig2.RARE, fig2.UNROLL)
    for s in fig2.p7_shapes():
        flags = fig2.flags_of(s)
        n, k = s["iterations"], s["rare"]
        main = n - n % 4
        for r in range(4):
            cls = [flags[i] for i in range(r, main, 4)]
            if k >= 4:
                assert any(cls), (s["name"], r)
            if n - k >= 4:
                assert not all(cls), (s["name"], r)
        if n % 4:      # the remainder copy (sm_100a) sees a rare and a common iteration
            assert any(flags[main:]) and not all(flags[main:])


def test_p7_shapes():
    shapes = fig2.p7_shapes()
    assert [(s["iterations"], s["rare"]) for s in shapes] == \
        [(64, k) for k in (0, 4, 16, 24, 32, 48, 64)] + [(63, 32)]
    assert [s["name"] for s in shapes][:2] == ["it64_rare0", "it64_rare4"]
    assert all(len(s["rare_iterations"]) == s["rare"] and s["pattern_seed"] == fig2.PATTERN_SEED for s in shapes)
    with pytest.raises(ValueError):
        fig2.flags_of({"iterations": 4, "rare": 2, "rare_iterations": [1]})


def test_expectation_and_sentinel():
    assert fig2.check_sentinel()
    sentinel = int.from_bytes(bytes([fig2.SENTINEL]) * 4, "little", signed=True)
    q, k = fig2.inputs(3)
    rare = [0, 1, 0]
    want = fig2.expected(q, k, rare)
    words = fig2.Q_WORDS + fig2.K_WORDS
    assert len(want) == fig2.CTAS * 3 * words and sentinel not in set(want)
    it1 = want[words:2 * words]                       # CTA 0, iteration 1 (rare)
    assert list(it1[:fig2.Q_WORDS]) == list(q[:fig2.Q_WORDS])
    kt = it1[fig2.Q_WORDS:]
    assert all(kt[i] == -1 for i in range(0, fig2.K_WORDS, 8)) and kt[1] == k[fig2.K_WORDS + 1]
    assert -1 not in set(want[2 * words + fig2.Q_WORDS:3 * words])   # iteration 2 is common
    got = type(want)("i", want)
    got[5] = 0
    assert fig2.wrong_words(got, want) == 1 and fig2.wrong_words(want, want) == 0


def test_old_mode_defaults_unchanged():
    assert fig2.ITERATIONS == 64 and sum(fig2.RARE) == 4 and fig2.PLACEMENTS == ["none", "guide", "issuer", "mincut"]


def _fig2_part(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "part"
    (d / "runner").mkdir(parents=True)
    shutil.copy2(ROOT / "runner/fig2.py", d / "run.py")
    shutil.copy2(ROOT / "runner/cuda.py", d / "runner/cuda.py")
    (d / "runner/__init__.py").write_text("")
    shutil.copy2(ROOT / "hw/p7/profjson.py", d / "profjson.py")
    (d / "cubin").mkdir()
    (d / "cubin/p.cubin").write_bytes(b"\x7fELF not a real cubin")
    sha = _map(d / "maps/fig2_none.sm_90a/MAP.json")
    shapes = fig2.p7_shapes()[:2]
    plan = {"name": "fig2_test", "gpu": "h100", "arch": "sm_90a", "launches": 2, "budget_s": 60,
            "profiles": [{"label": "fig2_none.sm_90a", "suite": "synthetic", "name_arch": "fig2_none.sm_90a",
                          "cubin": "cubin/p.cubin", "map": "maps/fig2_none.sm_90a/MAP.json", "map_sha256": sha,
                          "file": "corpus/out/x.ptx", "shapes": shapes}],
            "variants": [{"label": "fig2_none", "cubin": "cubin/p.cubin", "expect_exact": False, "launches": 1,
                          "shapes": shapes}]}
    (d / "plan.json").write_text(json.dumps(plan))
    files = {str(p.relative_to(d)): core.sha256(p) for p in d.rglob("*") if p.is_file()}
    (d / "part.json").write_text(json.dumps({"name": "fig2_test", "gpu": "h100", "timeout_s": 90, "files": files}))
    return d


def test_fig2_part_dry_and_refusals(tmp_path):
    d = _fig2_part(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=d, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "fig2_test.json").read_text())
    assert res["ok"] and res["files_ok"] and res["dry_expectation"]["words"] == 64 * 64 * 2048
    # a map that is not the planned one is refused before anything runs
    (d / "maps/fig2_none.sm_90a/MAP.json").write_text("{}")
    assert fig2.verify_files(d)
    r = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=d, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 1 and "refused" in json.loads((out / "fig2_test.json").read_text())["error"]


# ---------------------------------------------------------------- counters on the laptop GPU

TOY_PTX = r"""
.version 8.0
.target sm_80
.address_size 64
.visible .global .align 8 .u64 __fencecut_prof[4];
.visible .entry toy(.param .u32 n)
{
    .reg .b32 %r<4>;
    .reg .b64 %a, %v;
    .reg .pred %p;
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    setp.ne.u32 %p, %r3, 0;
    @%p bra DONE;
    mov.u64 %a, __fencecut_prof;
    red.global.add.u64 [%a], 1;
    cvt.u64.u32 %v, %r1;
    red.global.add.u64 [%a+8], %v;
DONE:
    ret;
}
"""


def _gpu():
    from runner.cuda import Cuda, available
    if not available():
        pytest.skip("no CUDA device")
    return Cuda()


def test_counter_readback_on_laptop_gpu():
    """fig2.counter_array and cudrv.module_global find a PTX-only .global array; zeroed before and
    read after each launch, the counts are per launch (lane 0 of each of 4 warps adds 1 and n)."""
    import ctypes
    gpu = _gpu()
    mod = gpu.load(TOY_PTX.encode())
    try:
        ptr, size = fig2.counter_array(gpu, mod)
        assert size == 32
        kern = gpu.kernel(mod, "toy")
        launches = []
        for n in (1, 1, 2):
            gpu.check(gpu.lib.cuMemsetD8_v2(ptr, ctypes.c_ubyte(0), ctypes.c_size_t(size)))
            gpu.launch(kern, 2, 64, [ctypes.c_uint(n)])
            buf = (ctypes.c_uint64 * 4)()
            gpu.from_device(buf, ptr)
            launches.append(list(buf))
        assert launches == [[4, 4, 0, 0], [4, 4, 0, 0], [4, 8, 0, 0]]
        assert profjson.varying_slots(launches) == [1]
        cudrv = _load("p7_cudrv", ROOT / "hw/tilelang/cudrv.py")
        dev = cudrv.Device(0)
        m2 = dev.load_module(TOY_PTX.encode() + b"\0")
        p2, s2 = dev.module_global(m2, "__fencecut_prof")
        assert s2 == 32 and p2 != 0
        dev.unload_module(m2)
        info = fig2.device_info(gpu)
        assert info["uuid"].startswith("GPU-") and len(info["uuid"]) == 40
    finally:
        gpu.unload(mod)


# ---------------------------------------------------------------- TileLang profile path (fake kernel)

def _small_dense() -> dict:
    return {"kind": "gemm_plus3", "M": 4, "N": 8, "K": 8, "grid": (2, 3, 1), "block": 128, "smem": 0,
            "tensors": {"A": ("f16", 32, "int:-2:2"), "B": ("f16", 64, "int:-3:3"), "C": ("f32", 32, "out")},
            "output": "C", "seeds": 2, "rounds": 2, "ref_rows": 3}


def _dense_out(spec, inputs) -> bytes:
    A = np.frombuffer(inputs["A"], dtype=np.float16).astype(np.float64).reshape(spec["M"], spec["K"])
    B = np.frombuffer(inputs["B"], dtype=np.float16).astype(np.float64).reshape(spec["K"], spec["N"])
    return (A @ (B + 3)).astype(np.float32).tobytes()


class FakeProfKernel:
    """run.Kernel stand-in with a profile variant: its counts are [6, n % 2, 0, 0] for launch n."""

    def __init__(self, spec, prof: dict, bad=False):
        self.name, self.spec, self.out_dtype = "fake", spec, "f32"
        self.entry = {"variants": {"original": {"modes": ["original"]}, "prof": {"modes": ["profile"], "profile": prof}}}
        self.n, self.inputs, self.bad, self.counts = 0, None, bad, {}

    def upload(self, inputs):
        self.inputs = inputs

    def launch(self, variant, timeout_s):
        self.n += 1
        out = _dense_out(self.spec, self.inputs)
        if variant == "prof":
            self.counts[variant] = [6, self.n % 2, 0, 0]
            if self.bad:
                out = b"\0" * len(out)
        return out, 0.01

    def take_counts(self, variant):
        return self.counts.pop(variant, None)

    def intact(self, inputs):
        return inputs == self.inputs


@pytest.mark.parametrize("bad", [False, True])
def test_tilelang_profile_from_fake_launches(tmp_path, bad):
    sha = _map(tmp_path / "MAP.json", n=2, capacity=4, file="corpus/out/tilelang/k.ptx")
    prof = {"map": str(tmp_path / "MAP.json"), "map_sha256": sha, "file": "corpus/out/tilelang/k.ptx",
            "arch": "sm_90a", "suite": "tilelang", "name_arch": "k.sm_90a"}
    spec = _small_dense()
    k = FakeProfKernel(spec, prof, bad)
    res = tlrun.run_kernel(k, argparse.Namespace(seeds=0, rounds=0, timeout=1.0), deadline=float("inf"))
    counts = res.pop("counts")
    assert [x["seed"] for x in counts["prof"]] == [tlrun.SEED_BASE] * 2 + [tlrun.SEED_BASE + 1] * 2
    out = tmp_path / "out"
    items = tlrun.write_profiles(k, res, counts, {"name": "Fake H100", "uuid": "GPU-x"}, {"gpu": "h100"}, str(out))
    (item,) = items
    assert item["problems"] == [] and item["ok"] is (not bad)
    r = json.loads((out / item["path"]).read_text())
    assert item["path"] == "p7-profiles/tilelang/k.sm_90a/h100.4x8x8.json"
    assert r["tiles"] == 6 and r["launches"] == 4 and r["varying"] == [1] and r["map_sha256"] == sha
    assert r["check"]["ok"] is (not bad) and r["gpu"] == "Fake H100" and r["shape"]["args"]["grid"] == [2, 3, 1]


def test_tilelang_shape_names():
    assert tlrun.shape_of(tlrun.SPECS["fa_fwd.sm_90a"])[0] == "b1h1s256d64"
    assert tlrun.shape_of(tlrun.SPECS["fa_fwd_causal.sm_100a"])[0] == "b1h32s4096d128_causal"
    assert tlrun.shape_of(tlrun.SPECS["issue2634_dense.sm_90a"])[0] == "256x256x256"
    assert tlrun.ctas(tlrun.SPECS["fa_fwd_perf.sm_100a"]) == 32 * 32


# ---------------------------------------------------------------- the GEMM driver's #ifdef FENCECUT_PROF

DECL = ".global .align 8 .b8 __fencecut_prof[32768];"


def test_prof_decl_identity():
    corpus = ".version 9.0\n.target sm_90a\n\n\t// .globl\tk\n.visible .entry k()\n{\n\tret;\n}\n"
    lines = corpus.split("\n")
    kept = "\n".join(lines[:4] + [DECL] + lines[4:])
    r = core.prof_decl_identity(kept, corpus)
    assert r["accepted"] and r["identical"] and r["decl_line"] == 5
    assert not core.prof_decl_identity(corpus, corpus)["accepted"]                         # no declaration
    assert not core.prof_decl_identity(kept.replace(DECL, DECL + "\n" + DECL), corpus)["accepted"]   # two
    assert not core.prof_decl_identity(kept.replace("ret;", "exit;"), corpus)["accepted"]  # code differs
    assert not core.prof_decl_identity(kept.replace("32768", "16384"), corpus)["accepted"]  # another size
    other_file = kept.replace(".target", '.file 1 "/usr/local/cuda/x.h"\n.target')
    assert not core.prof_decl_identity(other_file, corpus)["accepted"]  # an added line is not a .file swap
    a = kept.replace(".target", '.file 1 "/usr/local/cuda/x.h"\n.target')
    b = corpus.replace(".target", '.file 1 "/opt/cuda/x.h"\n.target')
    r = core.prof_decl_identity(a, b)
    assert r["accepted"] and r["only_file_lines"] and not r["identical"]


def test_source_block_after_the_device_code():
    """The #ifdef block sits after reference_gemm (no device .loc line moves) and declares 4096 u64."""
    src = (ROOT / "corpus/src/cutlass_gemm.cu").read_text()
    ref_end = src.index("d[col * m + row] = ElementD(sum);")
    first = src.index("#ifdef FENCECUT_PROF")
    assert first > ref_end
    assert "__device__ unsigned long long __fencecut_prof[4096];" in src
    assert src.count("#ifdef FENCECUT_PROF") == 7 and src.count("prof.zero()") == 2 and src.count("prof.read()") == 2


def test_gate_cmd():
    gate = _load("p7_gemm_gate", ROOT / "hw/ptxswap/gemm_ptx_gate.py")
    cmd = ["nvcc", "-arch=sm_90a", "-ptx", "-DX", "-o", "/a.ptx", "/src.cu"]
    assert gate.gate_cmd(cmd, pathlib.Path("/b.ptx"), True) == ["nvcc", "-arch=sm_90a", "-ptx", "-DX", "-o", "/b.ptx",
                                                                 "-DFENCECUT_PROF", "/src.cu"]
    assert gate.gate_cmd(cmd, pathlib.Path("/b.ptx"), False)[-1] == "/src.cu"


@pytest.mark.parametrize("name", ["gemm_sm90_coop_c1.sm_90a.ptx", "gemm_sm90_coop_c2.sm_90a.ptx",
                                  "gemm_sm90_pingpong_c1.sm_90a.ptx", "gemm_sm100_1sm_c1.sm_100a.ptx",
                                  "gemm_sm100_2sm_c2.sm_100a.ptx"])
def test_prof_builds_against_corpus(name):
    """The recorded -DFENCECUT_PROF builds (hw/ptxswap/gemm_ptx_gate.py --prof, local toolchain: one
    declaration line only) and the container's kept PTX (only that line and .file lines)."""
    corpus = ROOT / "corpus/out/cutlass" / name
    local = ROOT / "build/p7/ptx_gate_prof" / name
    if not local.exists():
        pytest.skip("gemm_ptx_gate.py --prof not run")
    r = core.prof_decl_identity(local.read_text(), corpus.read_text())
    assert r["accepted"] and r["identical"]
    from hw.ptxswap.kernels import KERNELS, Kernel
    kname = next(k for k, v in KERNELS.items() if v[0] == name)
    kept = Kernel(kname, "p7prof").kept_ptx()
    if kept.exists():
        r = core.prof_decl_identity(kept.read_text(), corpus.read_text())
        assert r["accepted"] and r["decl_lines"] == 1


def test_kit_define():
    from hw.ptxswap import kit
    from hw.ptxswap.kernels import Kernel
    k = Kernel("coop_c1", "p7prof")
    cmd = kit.original_cmd(k, ["FENCECUT_PROF"])
    assert "-DFENCECUT_PROF" in cmd and cmd[-1].endswith("cutlass_gemm.cu")
    assert "-DFENCECUT_PROF" not in kit.original_cmd(k)


# ---------------------------------------------------------------- the GEMM worker's profile mode (fake binaries)

FAKE_PROF_GEMM = r'''#!/usr/bin/env python3
import json, os, sys
m, n, k, iters, seed, check = map(int, sys.argv[1:7])
variant = "VARIANT"
h = "%016x" % (m * 1000003 + n * 7919 + k * 31 + seed)
if variant == "prof" and m == 72:
    h = "f" * 16          # the instrumented run differs from the original at this shape
tiles = -(-m // 128) * -(-n // 128)
path = os.environ.get("FENCECUT_PROF_OUT")
if path:
    counts = [0] * 8
    if variant == "prof":
        counts[:3] = [tiles, 2 * tiles, 1]
    json.dump({"version": 1, "shape": {"name": f"{m}x{n}x{k}", "args": {"m": m}}, "tiles": tiles,
               "launches": iters + 1, "counts": counts, "varying": [2] if variant == "prof" else [],
               "check": {"ok": True, "d_hash": h}}, open(path, "w"))
print(json.dumps({"ok": True, "mismatches": 0, "d_hash": h, "ref_hash": h, "checked_iterations": iters,
                  "iter_mismatches_total": 0, "iter_hash_differs": 0, "iter_mismatches": [0] * iters,
                  "ms_per_gemm": 0.1, "prof_launches": iters + 1, "prof_written": bool(path)}))
'''


def _gemm_part(tmp_path: pathlib.Path) -> pathlib.Path:
    from hw.ptxswap import part as partmod
    src = tmp_path / "src"
    src.mkdir()
    files = {}
    for v in ("original", "prof"):
        p = src / f"g__{v}"
        p.write_text(FAKE_PROF_GEMM.replace("VARIANT", v))
        files[f"bin/g__{v}"] = p
    d = tmp_path / "part"
    d.mkdir()
    (d / "bins.tar.xz").write_bytes(partmod.xz_tar(files))
    sha = _map(d / "maps/gemm_x.sm_90a/MAP.json", n=3, capacity=8, file="build/hw_p7prof/g/keep/x.ptx")
    plan = {"name": "gemm_test", "gpu": "h100", "budget_s": 60, "archive": "bins.tar.xz",
            "profile_shapes": [[64, 64, 64, 2], [72, 64, 64, 2]], "profile_seed": 1,
            "profiles": [{"config": "g", "variant": "prof", "compare_with": "original",
                          "map": "maps/gemm_x.sm_90a/MAP.json", "map_sha256": sha,
                          "file": "build/hw_p7prof/g/keep/x.ptx", "arch": "sm_90a", "suite": "cutlass",
                          "name_arch": "gemm_x.sm_90a"}],
            "gemms": [], "examples": [], "binaries": {arc: core.sha256(p) for arc, p in files.items()}}
    (d / "plan.json").write_text(json.dumps(plan))
    shutil.copy2(ROOT / "hw/ptxswap/worker.py", d / "run.py")
    shutil.copy2(ROOT / "hw/p7/profjson.py", d / "profjson.py")
    return d


def test_gemm_worker_profile_mode(tmp_path):
    d = _gemm_part(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "gemm_test.json").read_text())
    assert res["summary"]["profiles"] == 2 and res["summary"]["profile_cases_failed"] == 1
    good, bad = res["cases"]
    assert good["pass"] and good["bitwise_equal_original"] and good["reference_counts_zero"] and good["varying"] == [2]
    assert not bad["pass"] and not bad["bitwise_equal_original"]
    rec = json.loads((out / "p7-profiles/cutlass/gemm_x.sm_90a/h100.64x64x64.json").read_text())
    assert rec["counts"][:3] == [1, 2, 1] and rec["tiles"] == 1 and rec["launches"] == 3
    assert rec["map_sha256"] == json.loads((d / "plan.json").read_text())["profiles"][0]["map_sha256"]
    assert rec["check"]["ok"] and rec["check"]["bitwise_equal_original"] and rec["arch"] == "sm_90a"
    assert rec["harness"]["config"] == "g" and rec["gpu_uuid"] == res["gpu_uuid"]
    rec2 = json.loads((out / "p7-profiles/cutlass/gemm_x.sm_90a/h100.72x64x64.json").read_text())
    assert rec2["check"]["ok"] is False
    assert res["ok"] is False


def test_gemm_worker_dry_and_bad_map(tmp_path):
    d = _gemm_part(tmp_path)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=d, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    dry = json.loads((out / "gemm_test.dry.json").read_text())
    assert dry["ok"] and dry["gemm_runs"] == 4 and not (d / "bin").exists()
    (d / "maps/gemm_x.sm_90a/MAP.json").write_text("{}")
    r = subprocess.run([sys.executable, "run.py", "--out", str(out), "--dry"], cwd=d, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 1
    assert any("sha256 differs" in p for p in json.loads((out / "gemm_test.dry.json").read_text())["problems"])


# ---------------------------------------------------------------- built parts (if present)

PARTS = ROOT / "build/jobs/p7_parts"


@pytest.mark.parametrize("name", ["fig2_h100", "fig2_b200", "tilelang_prof_h100", "tilelang_prof_b200",
                                  "gemm_prof_h100", "gemm_prof_b200"])
def test_built_round1_parts(name):
    d = PARTS / name
    if not (d / "part.json").exists():
        pytest.skip("part not built (python -m hw.p7.build round1 GPU)")
    part = json.loads((d / "part.json").read_text())
    assert part["name"] == name and part["timeout_s"] <= 120
    assert core.check_manifest(d, part["files"]) == []
    assert {"run.py", "profjson.py"} <= set(part["files"])
    maps = [f for f in part["files"] if f.startswith("maps/") and f.endswith("MAP.json")]
    assert maps
    for f in maps:     # every shipped map is the instrumenter's, byte for byte
        mine = json.loads((d / f).read_bytes())
        suite = "cutlass" if name.startswith("gemm") else "synthetic" if name.startswith("fig2") else "tilelang"
        stem = f.split("/")[1]
        orig = ROOT / "results/p7-profiles" / suite / stem / "MAP.json"
        assert (d / f).read_bytes() == orig.read_bytes(), f
        assert mine["capacity"] >= len(mine["counters"])


# ---------------------------------------------------------------- round 2

def test_gemm_worker_bitexact_and_profiles(tmp_path):
    """Round 2: one plan with at-fences profiles and the P6 bit-exact protocol (original x2 + variant)."""
    d = _gemm_part(tmp_path)
    plan = json.loads((d / "plan.json").read_text())
    plan.update(profile_shapes=[[64, 64, 64, 2]], gemm_shapes=[[64, 64, 64, 2], [72, 64, 64, 2]], seeds=[1, 2, 3],
                gemms=[{"config": "g", "variants": ["prof"], "probes": []}])
    (d / "plan.json").write_text(json.dumps(plan))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "run.py", "--out", str(out)], cwd=d, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "gemm_test.json").read_text())
    s = res["summary"]
    assert s["profiles"] == 1 and s["profile_cases_failed"] == 0
    exact = [c for c in res["cases"] if c.get("kind") != "profile"]
    assert len(exact) == 6 and s["failed"] == 3           # the 72-row shape differs (3 seeds)
    assert all(c["pass"] for c in exact if c["shape"][0] == 64)
    assert all(not c["bitwise_equal_original"] for c in exact if c["shape"][0] == 72)
    assert len(res["checks"]["determinism"]) == 6 and all(x["ok"] for x in res["checks"]["determinism"])
    assert all(x["ok"] for x in res["checks"]["self_test"]) and len(res["checks"]["self_test"]) == 2


def test_round2_decl_text():
    from hw.p7 import round2
    decl = ".global .align 8 .b8 __fencecut_prof[32768];"
    kept = "\n".join(["//", ".version 8.8", ".target sm_90a", ".address_size 64", decl, "", ".visible .entry k()",
                      "{", "ret;", "}", ""])
    placed = kept.replace(decl + "\n", "").replace("ret;", "fence.proxy.async.shared::cta;\nret;")
    new = round2.decl_text(placed, kept)
    assert new.split("\n")[4] == decl and new.replace(decl + "\n", "", 1) == placed
    with pytest.raises(SystemExit):
        round2.decl_text(placed.replace(".target sm_90a", ".target sm_100a"), kept)


def _bundle_timeouts(gpu: str) -> int:
    names = [f"fig2_r2_{gpu}", f"gemm_r2_{gpu}", f"triton_{gpu}_r2"]
    return sum(json.loads((PARTS / n / "part.json").read_text())["timeout_s"] for n in names
               if (PARTS / n / "part.json").exists())


@pytest.mark.parametrize("name", ["fig2_r2_h100", "fig2_r2_b200", "gemm_r2_h100", "gemm_r2_b200"])
def test_built_round2_parts(name):
    d = PARTS / name
    if not (d / "part.json").exists():
        pytest.skip("part not built (see hw/p7/round2.py and hw/p7/build.py)")
    part = json.loads((d / "part.json").read_text())
    assert part["name"] == name
    assert core.check_manifest(d, part["files"]) == []
    plan = json.loads((d / "plan.json").read_text())
    cands = json.loads((ROOT / "build/p7/r2-candidates.json").read_text())
    known = {c["sha256"] for rows in cands.values() for c in rows}
    assert plan["contents"] and all(r["placed_sha256"] in known for r in plan["contents"].values())
    idx = json.loads((ROOT / "build/p7/r2/index.json").read_text())
    atf = {r["map_sha256"]: r for rows in idx.values() for r in rows.values() if r.get("kind") == "at_fences"}
    for f in part["files"]:
        if f.startswith("maps/"):     # every shipped map is round2.py's at-fences map, byte for byte
            m = json.loads((d / f).read_bytes())
            row = atf[part["files"][f]]
            assert (ROOT / row["map"]).read_bytes() == (d / f).read_bytes()
            assert m["mode"] == "at_fences" and all("key" not in c for c in m["counters"])
    assert _bundle_timeouts(part["gpu"]) <= 450
