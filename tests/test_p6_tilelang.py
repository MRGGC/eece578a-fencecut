"""P6 TileLang part (hw/tilelang/): the pure-Python pieces of run.py and build.py.

The laptop cannot run sm_90a / sm_100a cubins, so the launch itself is replaced by a fake kernel
object in the run_kernel tests."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import pathlib
import random
import struct

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HW = ROOT / "hw" / "tilelang"


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


run = _load("p6_tilelang_run", HW / "run.py")
build = _load("p6_tilelang_build", HW / "build.py")


# ---------------------------------------------------------------- files and manifests

def _part(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "cubin").mkdir()
    (tmp_path / "cubin" / "k.original.cubin").write_bytes(b"\x7fELF fake")
    (tmp_path / "run.py").write_text("print('hi')\n")
    files = {str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in tmp_path.rglob("*") if p.is_file()}
    (tmp_path / "part.json").write_text(json.dumps({"name": "tilelang", "gpu": "h100", "timeout_s": 90, "files": files}))
    return tmp_path


def test_verify_files_ok(tmp_path):
    assert run.verify_files(str(_part(tmp_path))) == []


def test_verify_files_changed_and_missing(tmp_path):
    part = _part(tmp_path)
    (part / "run.py").write_text("print('changed')\n")
    (part / "cubin" / "k.original.cubin").unlink()
    bad = run.verify_files(str(part))
    assert any(b.startswith("run.py: sha256") for b in bad)
    assert "cubin/k.original.cubin: missing" in bad


def test_verify_files_no_part_json(tmp_path):
    assert run.verify_files(str(tmp_path))[0].startswith("part.json:")


@pytest.mark.parametrize("gpu", ["h100", "b200"])
def test_built_parts(gpu):
    part = ROOT / "build" / "jobs" / "p6_parts" / f"tilelang_{gpu}"
    if not (part / "part.json").exists():
        pytest.skip("part not built (hw/tilelang/build.py parts)")
    assert run.verify_files(str(part)) == []
    meta = json.loads((part / "part.json").read_text())
    assert meta["name"] == "tilelang" and meta["gpu"] == gpu and meta["timeout_s"] <= 90
    assert {"run.py", "cudrv.py", "manifest.json"} <= set(meta["files"])
    man = json.loads((part / "manifest.json").read_text())
    assert man["cc"] == build.GPU_CC[gpu]
    for name, k in man["kernels"].items():
        assert name in run.SPECS and k["gpu"] == gpu
        assert "original" in k["variants"] and len(k["variants"]) >= 2
        assert k["variants"]["original"]["fences_added"] == 0
        for v, rec in k["variants"].items():
            assert rec["cubin"] in meta["files"]
            assert meta["files"][rec["cubin"]] == rec["cubin_sha256"]
        # every mode maps to a launched variant
        assert set(k["alias"].values()) == set(k["variants"])


# ---------------------------------------------------------------- specs and host dumps

def test_specs_consistent():
    for name, s in run.SPECS.items():
        assert s["output"] in s["tensors"] and s["tensors"][s["output"]][2] == "out"
        for p in s["params"]:
            assert p in s["tmaps"] or p in s["tensors"], (name, p)
        for tm, (t, dims, strides, box, swz) in s["tmaps"].items():
            dtype, n, _ = s["tensors"][t]
            assert dtype == "f16" and n == int(np.prod(dims)), (name, tm)
            # dense row-major strides: stride[i] = stride[i-1] * dims[i]
            want = [dims[0] * 2]
            for d in dims[1:-1]:
                want.append(want[-1] * d)
            assert list(strides) == want, (name, tm)
            assert box[0] * 2 <= 128 and swz == run.SWIZZLE_128B   # one 128-B swizzle row per box row


def test_parse_host_two_dim_grid():
    text = ('T.call_packed("__tvm_tensormap_create_tiled", A_desc, 6, 2, A, 256, 256, 2, 512, 64, 128, 1, 1, 0, 3, 2, 0)\n'
            'T.call_packed("main_kernel", A_desc, C, 2, 2, 256, 1, 1, 65536)\n')
    h = build.parse_host(text)
    assert h["params"] == ["A_desc", "C"] and h["grid"] == [2, 2, 1] and h["block"] == [256, 1, 1]
    assert h["dynamic_smem"] == 65536
    assert h["tmaps"]["A_desc"] == {"dtype": 6, "tensor": "A", "dims": [256, 256], "elem_bytes": 2, "strides": [512],
                                    "box": [64, 128], "elem_strides": [1, 1], "interleave": 0, "swizzle": 3, "l2": 2,
                                    "oob": 0}


@pytest.mark.parametrize("kernel", list(build.KERNELS))
def test_specs_match_host_dumps(kernel):
    path = build.KERNELS[kernel][1]
    if not path.exists():
        pytest.skip(f"no host dump {path}")
    assert build.spec_vs_host(run.SPECS[kernel], build.parse_host(path.read_text())) == []


def test_spec_vs_host_catches_param_order():
    s = run.SPECS["fa_fwd.sm_100a"]
    host = {"params": ["Q_desc", "Output", "K_desc", "V_desc"], "grid": list(s["grid"]), "block": [s["block"], 1, 1],
            "dynamic_smem": s["smem"], "tmaps": {}}
    bad = build.spec_vs_host(s, host)
    assert any(b.startswith("params") for b in bad) and any(b.startswith("tensor maps") for b in bad)


def test_compare_rows():
    row = {"added": ["a"], "cost": 4, "fences": 1, "fence_view_async": [2, 3]}
    assert build.compare_rows(row, dict(row))["match"] is True
    assert build.compare_rows(row, dict(row, cost=5))["diffs"] == {"cost": [4, 5]}
    assert build.compare_rows(row, None)["match"] is None


# ---------------------------------------------------------------- argument packing

def test_pack_params_order_and_types():
    s = run.SPECS["fa_fwd.sm_100a"]
    tmaps = {t: run.cudrv.aligned(run.cudrv.TensorMap, 128) for t in s["tmaps"]}
    ptrs = {t: 0x1000 * (i + 1) for i, t in enumerate(s["tensors"])}
    vals = run.pack_params(s, ptrs, tmaps)
    assert [v is tmaps.get(p) for v, p in zip(vals, s["params"])] == [True, False, True, True]
    assert isinstance(vals[1], ctypes.c_uint64) and vals[1].value == ptrs["Output"]
    assert [ctypes.sizeof(v) for v in vals] == [128, 8, 128, 128]
    assert all(ctypes.addressof(t) % 64 == 0 for t in tmaps.values())
    params = run.cudrv.Params(*vals)
    assert len(params.array) == 4 and params.array[1] == ctypes.addressof(vals[1])


def test_pack_params_dense_and_unknown():
    s = run.SPECS["issue2634_dense.sm_90a"]
    tmaps = {t: run.cudrv.aligned(run.cudrv.TensorMap, 128) for t in s["tmaps"]}
    vals = run.pack_params(s, {"A": 1, "B": 2, "C": 3}, tmaps)
    assert vals[0] is tmaps["A_desc"] and vals[1] is tmaps["B_desc"] and vals[2].value == 3
    with pytest.raises(KeyError):
        run.pack_params(dict(s, params=["A_desc", "X"]), {"A": 1}, tmaps)


def test_launch_order():
    v = ["original", "rr", "rs", "rd"]
    assert run.launch_order(v, 0) == ["original", "original", "rr", "rs", "rd"]
    assert run.launch_order(v, 1) == ["original", "original", "rs", "rd", "rr"]
    assert run.launch_order(v, 3) == run.launch_order(v, 0)
    assert run.launch_order(["original"], 5) == ["original", "original"]


# ---------------------------------------------------------------- inputs and reference

def test_inputs_seeded():
    s = run.SPECS["fa_fwd.sm_90a"]
    a, b, c = run.make_inputs(s, 1), run.make_inputs(s, 1), run.make_inputs(s, 2)
    assert a == b and a["Q"] != c["Q"]
    assert {k: len(x) for k, x in a.items()} == {"Q": 32768, "K": 32768, "V": 32768}
    q = np.frombuffer(a["Q"], dtype=np.float16)
    assert np.isfinite(q).all() and 0.5 < q.std() < 1.5
    d = run.make_inputs(run.SPECS["issue2634_dense.sm_90a"], 3)
    A = np.frombuffer(d["A"], dtype=np.float16)
    assert A.min() >= -2 and A.max() <= 2 and len(set(A.tolist())) == 5


def _small_attention(causal: bool) -> dict:
    return {"kind": "attention", "batch": 1, "heads": 2, "seq": 16, "dim": 8, "causal": causal,
            "tensors": {t: ("f16", 2 * 16 * 8, "normal") for t in "QKV"} | {"Output": ("f16", 2 * 16 * 8, "out")},
            "output": "Output", "ref_rows": 6}


def _np_attention(spec, inputs):
    sh = (spec["batch"], spec["heads"], spec["seq"], spec["dim"])
    q, k, v = (np.frombuffer(inputs[t], dtype=np.float16).astype(np.float64).reshape(sh) for t in "QKV")
    s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(spec["dim"])
    if spec["causal"]:
        s = np.where(np.tril(np.ones((spec["seq"], spec["seq"]), bool)), s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    return (p / p.sum(-1, keepdims=True)) @ v


@pytest.mark.parametrize("causal", [False, True])
def test_attention_reference_vs_numpy(causal):
    spec = _small_attention(causal)
    inputs = run.make_inputs(spec, 7)
    want = _np_attention(spec, inputs).reshape(-1)
    for r in run.reference_rows(spec, inputs, 7):
        np.testing.assert_allclose(r["values"], want[r["offset"]:r["offset"] + spec["dim"]], rtol=1e-6, atol=1e-6)
    out = want.astype(np.float16).tobytes()
    rows = run.reference_rows(spec, inputs, 7)
    assert run.ref_error(spec, out, rows) < 1.0        # fp16 rounding is within the tolerance
    bad = bytearray(out)
    off = rows[0]["offset"] * 2
    bad[off:off + 2] = struct.pack("<e", float(want[rows[0]["offset"]]) + 0.5)
    assert run.ref_error(spec, bytes(bad), rows) > 1.0
    bad[off:off + 2] = b"\xff\xff"
    assert run.ref_error(spec, bytes(bad), rows) == float("inf")


def _small_dense() -> dict:
    return {"kind": "gemm_plus3", "M": 4, "N": 8, "K": 8,
            "tensors": {"A": ("f16", 32, "int:-2:2"), "B": ("f16", 64, "int:-3:3"), "C": ("f32", 32, "out")},
            "output": "C", "seeds": 3, "rounds": 3, "ref_rows": 3}


def _dense_out(spec, inputs) -> bytes:
    A = np.frombuffer(inputs["A"], dtype=np.float16).astype(np.float64).reshape(spec["M"], spec["K"])
    B = np.frombuffer(inputs["B"], dtype=np.float16).astype(np.float64).reshape(spec["K"], spec["N"])
    return (A @ (B + 3)).astype(np.float32).tobytes()


def test_gemm_reference_exact():
    spec = _small_dense()
    inputs = run.make_inputs(spec, 11)
    out = _dense_out(spec, inputs)
    rows = run.reference_rows(spec, inputs, 11)
    assert run.ref_error(spec, out, rows) == 0.0
    # the full-size dense kernel's reference rows too
    big = run.SPECS["issue2634_dense.sm_90a"]
    bi = run.make_inputs(big, 1)
    full = np.frombuffer(_dense_out(big, bi), dtype=np.float32)
    for r in run.reference_rows(dict(big, ref_rows=2), bi, 1):
        assert r["values"] == full[r["offset"]:r["offset"] + big["N"]].tolist()


def test_sentinel_and_diff():
    assert run.sentinel_elements(b"\xff" * 8, "f16") == 4
    assert run.sentinel_elements(b"\xff" * 8, "f32") == 2
    assert run.sentinel_elements(struct.pack("<4e", 1, 2, 3, 4), "f16") == 0
    assert run.sentinel_elements(struct.pack("<2e", 1, 2) + b"\xff\xff", "f16") == 1
    g = struct.pack("<1000e", *range(1000))
    o = bytearray(g)
    o[2 * 700:2 * 701] = struct.pack("<e", -1)
    d = run.diff_summary(bytes(o), g, "f16")
    assert d["differing_chunks"] == 1 and d["differing_elements_in_first_chunks"] == 1
    assert d["examples"] == [{"element": 700, "got": -1.0, "golden": 700.0}]


# ---------------------------------------------------------------- case bookkeeping (fake launches)

class FakeKernel:
    """A stand-in for run.Kernel: computes the exact dense output on the host. `bad` maps a
    variant to a function (output, launch index) -> output, to inject mismatches."""

    def __init__(self, spec, variants, bad=None, constant=False):
        self.name, self.spec, self.out_dtype = "fake", spec, spec["tensors"][spec["output"]][0]
        self.entry = {"variants": {v: {"modes": [v]} for v in variants}}
        self.bad, self.constant, self.n, self.inputs = bad or {}, constant, 0, None

    def upload(self, inputs):
        self.inputs = inputs

    def launch(self, variant, timeout_s):
        self.n += 1
        out = _dense_out(self.spec, run.make_inputs(self.spec, 1) if self.constant else self.inputs)
        if variant in self.bad:
            out = self.bad[variant](out, self.n)
        return out, 0.01

    def intact(self, inputs):
        return inputs == self.inputs


def _args():
    return argparse.Namespace(seeds=0, rounds=0, timeout=1.0)


def test_run_kernel_all_equal():
    spec = _small_dense()
    k = FakeKernel(spec, ["original", "rs", "rd"])
    res = run.run_kernel(k, _args(), deadline=float("inf"))
    assert res["ok"] and res["all_bitwise_equal"] and res["self_test_seeds_differ"] and res["inputs_intact"]
    assert res["distinct_outputs"] == {"original": 3, "rs": 3, "rd": 3}
    cases = res["cases"]
    assert len(cases) == 3 * 3
    orig = [c for c in cases if c["variant"] == "original"]
    assert all(c["launches"] == 2 * 3 and c["bitwise_equal"] == 6 for c in orig)
    assert all(c["launches"] == 3 and c["mismatches"] == 0 and c["distinct_outputs"] == 1
               and c["ref_max_err_over_tol"] == 0.0 for c in cases if c["variant"] != "original")
    assert [c["seed"] for c in orig] == [run.SEED_BASE, run.SEED_BASE + 1, run.SEED_BASE + 2]


def test_run_kernel_mismatch_recorded():
    spec = _small_dense()

    def flip(out, n):   # every second launch of rs: one element changed
        if n % 2:
            return out
        b = bytearray(out)
        b[0] ^= 1
        return bytes(b)

    res = run.run_kernel(FakeKernel(spec, ["original", "rs"], bad={"rs": flip}), _args(), deadline=float("inf"))
    assert not res["ok"] and not res["all_bitwise_equal"]
    rs = [c for c in res["cases"] if c["variant"] == "rs"]
    assert sum(c["mismatches"] for c in rs) > 0 and all(c["launches"] == 3 for c in rs)
    assert any(c["examples"] and c["examples"][0]["examples"][0]["element"] == 0 for c in rs)
    assert all(c["mismatches"] == 0 for c in res["cases"] if c["variant"] == "original")


def test_run_kernel_self_test_and_determinism():
    spec = _small_dense()
    res = run.run_kernel(FakeKernel(spec, ["original", "rs"], constant=True), _args(), deadline=float("inf"))
    assert res["all_bitwise_equal"] and not res["self_test_seeds_differ"] and not res["ok"]

    def noisy(out, n):
        return out if n % 2 else out[:-1] + bytes([out[-1] ^ 1])

    res = run.run_kernel(FakeKernel(spec, ["original", "rs"], bad={"original": noisy}), _args(), deadline=float("inf"))
    assert not res["original_deterministic"] and not res["ok"]


def test_run_kernel_sentinel_and_deadline():
    spec = _small_dense()
    res = run.run_kernel(FakeKernel(spec, ["original", "rs"], bad={"original": lambda o, n: b"\xff" * len(o),
                                                                    "rs": lambda o, n: b"\xff" * len(o)}),
                         _args(), deadline=float("inf"))
    assert not res["no_sentinel_left"] and not res["reference_ok"] and not res["ok"]
    res = run.run_kernel(FakeKernel(spec, ["original", "rs"]), _args(), deadline=0.0)
    assert res["truncated"] and not res["ok"]


def test_tally_cases_order_and_errors():
    t = run.Tally("k", ["original", "rr"], {"rr": ["rr", "rsu"]})
    t.record("rr", 2, "h1", True, 1.0)
    t.record("original", 2, "h1", True, 2.0)
    t.record("original", 1, "h0", True, 3.0)
    t.error("rr", 1, "boom")
    cases = t.cases()
    assert [(c["variant"], c["seed"]) for c in cases] == [("original", 1), ("original", 2), ("rr", 1), ("rr", 2)]
    assert cases[2]["errors"] == ["boom"] and cases[2]["launches"] == 1 and cases[2]["ms"] is None
    assert cases[3]["modes"] == ["rr", "rsu"]
    assert not t.all_equal()
    assert t.distinct_per_variant() == {"original": 2, "rr": 1}
