"""P7 Triton launcher (hw/triton/): parameter layouts, packing, tensor maps, references, profiles,
the A/A gate, and run.py end to end on a fake device.

The laptop GPU (sm_89) cannot load sm_90a / sm_100a cubins or encode tensor maps; the echo kernel
(PTX for sm_80, JIT-compiled) runs on it when a GPU is present, and run.py's GPU path is driven by a
fake device that implements the driver calls run.py makes (including the echo kernel's PTX)."""
from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import re
import shutil
import struct
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HW = ROOT / "hw" / "triton"
CORPUS = ROOT / "corpus" / "out" / "triton"
sys.path.insert(0, str(HW))
import trlayout as L  # noqa: E402
import trref as R  # noqa: E402
import trspec as S  # noqa: E402

KERNELS = sorted(p.stem for p in CORPUS.glob("*.ptx"))


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def meta(k: str) -> dict:
    return json.loads((CORPUS / f"{k}.json").read_text())


def slots_of(k: str):
    m = meta(k)
    name, params = L.parse_entry((CORPUS / f"{k}.ptx").read_text())
    return name, params, L.check_layout(params, m["signature"], m["metadata"]["tensordesc_meta"])


# ---------------------------------------------------------------- layouts

def test_ten_kernels():
    assert len(KERNELS) == 10
    assert sum(k.endswith("sm_90a") for k in KERNELS) == 4 and sum(k.endswith("sm_100a") for k in KERNELS) == 6


@pytest.mark.parametrize("k", KERNELS)
def test_layout_three_ways(k):
    """PTX .entry == Triton's signature expansion == the cubin's own parameter table."""
    m = meta(k)
    name, params, slots = slots_of(k)
    assert name == m["entry"]
    fam = S.family(m)
    assert len(slots) == (20 if fam == "matmul" else 27)
    tm = [s for s in slots if s.kind == "tmap"]
    assert len(tm) == len(m["metadata"]["tensordesc_meta"]) and all(s.size == 128 and s.align == 64 for s in tm)
    for s in tm:   # each map is followed by 2 x i32 shape and 2 x i64 strides
        i = slots.index(s)
        assert [x.kind for x in slots[i + 1:i + 5]] == ["u32", "u32", "u64", "u64"]
    assert [s.role for s in slots[-2:]] == ["global_scratch", "profile_scratch"]
    assert all(s.kind == "ptr" for s in slots[-2:])
    table = L.kparams((CORPUS / f"{k}.cubin").read_bytes(), name)
    assert L.check_kparams(slots, table) == []
    assert [p.size for p in table["params"]] == [s.size for s in slots]
    assert L.reqntid((CORPUS / f"{k}.ptx").read_text()) == 32 * m["metadata"]["num_warps"]


def test_layout_matmul_roles():
    _, _, slots = slots_of("matmul_persistent.sm_90a")
    assert [s.role for s in slots] == [
        "a_desc.tmap", "a_desc.shape0", "a_desc.shape1", "a_desc.stride0", "a_desc.stride1",
        "b_desc.tmap", "b_desc.shape0", "b_desc.shape1", "b_desc.stride0", "b_desc.stride1",
        "c_desc.tmap", "c_desc.shape0", "c_desc.shape1", "c_desc.stride0", "c_desc.stride1",
        "M", "N", "K", "global_scratch", "profile_scratch"]
    _, _, slots = slots_of("attn_fwd.sm_100a")
    assert [s.role for s in slots[:5]] == ["sm_scale", "M", "Z", "H", "desc_q.tmap"]
    assert (slots[0].kind, slots[1].kind) == ("f32", "ptr") and slots[-3].role == "N_CTX"


def test_layout_mismatch_detected():
    m = meta("matmul_persistent.sm_90a")
    ptx = (CORPUS / "matmul_persistent.sm_90a.ptx").read_text()
    _, params = L.parse_entry(ptx)
    sig = dict(m["signature"])
    with pytest.raises(ValueError, match="expands to"):   # an argument less
        L.check_layout(params, {k: v for k, v in sig.items() if k != "K"}, m["metadata"]["tensordesc_meta"])
    with pytest.raises(ValueError, match="mismatch"):     # a wrong type
        L.check_layout(params, sig | {"M": "i64"}, m["metadata"]["tensordesc_meta"])
    bad = ptx.replace(".param .u32 matmul_kernel_tma_persistent_param_15", ".param .u64 matmul_kernel_tma_persistent_param_15")
    with pytest.raises(ValueError, match="param 15"):
        L.check_layout(L.parse_entry(bad)[1], sig, m["metadata"]["tensordesc_meta"])
    with pytest.raises(ValueError, match="tensordesc metadata"):
        L.check_layout(params, sig, None)
    # a cubin table that disagrees
    name, _, slots = slots_of("matmul_persistent.sm_90a")
    table = L.kparams((CORPUS / "matmul_persistent.sm_90a.cubin").read_bytes(), name)
    t2 = dict(table, params=table["params"][:-1])
    assert any("parameters" in x for x in L.check_kparams(slots, t2))
    k0 = table["params"][15]
    t3 = dict(table, params=table["params"][:15] + [L.KParam(15, k0.offset, 8, 0)] + table["params"][16:])
    assert any("size 8 != 4" in x for x in L.check_kparams(slots, t3))


def test_kparams_matches_cuobjdump():
    """The ELF parser against cuobjdump -elf (when the CUDA toolkit is on PATH)."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("no cuobjdump")
    import subprocess
    cubin = CORPUS / "attn_fwd.sm_90a.cubin"
    text = subprocess.run(["cuobjdump", "-elf", str(cubin)], capture_output=True, text=True, check=True).stdout
    theirs = {int(o, 16): (int(off, 16), int(sz, 16)) for o, off, sz in
              re.findall(r"Ordinal\s*:\s*(0x[0-9a-f]+)\s+Offset\s*:\s*(0x[0-9a-f]+)\s+Size\s*:\s*(0x[0-9a-f]+)", text)}
    mine = {k.ordinal: (k.offset, k.size) for k in L.kparams(cubin.read_bytes(), "_attn_fwd")["params"]}
    assert mine == theirs and len(mine) == 27


# ---------------------------------------------------------------- packing

def _fake_tmap(tag: str):
    tm = L.TensorMap()
    ctypes.memmove(ctypes.addressof(tm), hashlib.sha256(tag.encode()).digest() * 4, 128)
    return tm


def test_pack_and_image_bytes():
    k = "attn_fwd.sm_90a"
    name, _, slots = slots_of(k)
    table = L.kparams((CORPUS / f"{k}.cubin").read_bytes(), name)
    p = S.plan(meta(k), {"Z": 2, "H": 3, "N_CTX": 256})
    ptrs = {t: 0x7F0000000000 + 0x10000000 * i for i, t in enumerate(p["tensors"])}
    tmaps = {d: _fake_tmap(d) for d in p["descs"]}
    objs = L.pack(slots, S.values(p, ptrs, tmaps))
    assert [ctypes.sizeof(o) for o in objs] == [s.size for s in slots]
    img = L.image(objs, table)
    off = {s.role: kp.offset for s, kp in zip(slots, table["params"])}
    assert struct.unpack_from("<f", img, off["sm_scale"])[0] == S.sm_scale(128)
    assert struct.unpack_from("<Q", img, off["M"])[0] == ptrs["Mlse"]
    assert struct.unpack_from("<II", img, off["Z"]) == (2, 3)
    assert struct.unpack_from("<I", img, off["N_CTX"])[0] == 256
    assert img[off["desc_k.tmap"]:off["desc_k.tmap"] + 128] == hashlib.sha256(b"desc_k").digest() * 4
    y = 2 * 3 * 256
    assert struct.unpack_from("<II", img, off["desc_v.shape0"]) == (y, 128)
    assert struct.unpack_from("<QQ", img, off["desc_v.stride0"]) == (128, 1)
    assert struct.unpack_from("<QQ", img, off["global_scratch"]) == (0, 0)
    with pytest.raises(KeyError):
        L.pack(slots, {})
    with pytest.raises(OverflowError):
        L.pack(slots, S.values(p, ptrs, tmaps) | {"Z": 1 << 33})


def test_echo_ptx_text():
    k = "matmul_persistent.sm_100a"
    name, params, slots = slots_of(k)
    table = L.kparams((CORPUS / f"{k}.cubin").read_bytes(), name)
    text = L.echo_ptx(params, table)
    assert f".entry {L.ECHO_ENTRY}(" in text and ".target sm_80" in text
    hdr = L.parse_entry(text, L.ECHO_ENTRY)[1]
    assert [(p.type, p.size, p.align, p.ptr) for p in hdr] == [(p.type, p.size, p.align, p.ptr) for p in params]
    words = sum(p.size // 4 for p in params)
    assert text.count("st.global.b32") == words
    stores = sorted(int(x) for x in re.findall(r"st\.global\.b32 \[%rd1\+(\d+)\]", text))
    want = sorted(kp.offset + c for kp in table["params"] for c in range(0, kp.size, 4))
    assert stores == want


def _gpu():
    try:
        import trdrv
        d = trdrv.Device(0)
        return trdrv, d
    except Exception:
        return None, None


@pytest.mark.parametrize("k", ["attn_fwd_causal.sm_100a", "matmul_persistent_subtile.sm_90a"])
def test_echo_on_local_gpu(k):
    """The packed parameters arrive byte for byte in a kernel with the same parameter list."""
    trdrv, dev = _gpu()
    if dev is None:
        pytest.skip("no CUDA driver / GPU")
    name, params, slots = slots_of(k)
    table = L.kparams((CORPUS / f"{k}.cubin").read_bytes(), name)
    fam = S.family(meta(k))
    p = S.plan(meta(k), S.SHAPES[fam][-1]["args"])
    end = max(x.offset + x.size for x in table["params"])
    buf = dev.alloc(end)
    dev.memset8(buf, 0, end)
    vals = S.values(p, {t: 0x10000 * (i + 1) for i, t in enumerate(p["tensors"])},
                    {d: _fake_tmap(d) for d in p["descs"]}) | {"profile_scratch": buf, "global_scratch": 0xABCDEF}
    objs = L.pack(slots, vals)
    fn = dev.function(dev.load_ptx(L.echo_ptx(params, table)), L.ECHO_ENTRY)
    st = dev.stream()
    pa = trdrv.Params(*objs)
    dev.launch(fn, (1, 1, 1), 1, pa.array, 0, st)
    dev.wait(st, 10, "echo")
    assert dev.d2h(buf, end) == L.masked_image(slots, table, L.image(objs, table))
    dev.free(buf)


# ---------------------------------------------------------------- tensor maps, grids, tiles

def _fill_tma_reference(shape, strides, block, elem_size, swizzle, elem_type):
    """An independent transcription of driver.c fillTMADescriptorTiled's argument computation."""
    rank = len(block)
    block_i, shape_i, strides_ll = [0] * 5, [0] * 5, [0] * 5
    for i in range(rank):
        block_i[rank - i - 1] = block[i]
        shape_i[rank - i - 1] = shape[i]
    for i in range(rank - 1):
        strides_ll[rank - i - 2] = elem_size * strides[i]
    dev2host = {i: i for i in range(16)} | {8: 10, 9: 8, 10: 9}
    return {"dtype": dev2host[elem_type], "rank": rank, "dims": shape_i[:rank], "strides": strides_ll[:rank - 1],
            "box": block_i[:rank], "element_strides": [1] * rank, "interleave": 0, "swizzle": swizzle,
            "l2_promotion": 2, "fill": 0}


@pytest.mark.parametrize("k", KERNELS)
def test_encode_args_match_triton(k):
    m = meta(k)
    for shape in S.SHAPES[S.family(m)]:
        p = S.plan(m, shape["args"])
        for dn, d in p["descs"].items():
            t = d["meta"]
            want = _fill_tma_reference(d["shape"], d["strides"], t["block_size"], t["elem_size"], t["swizzle"],
                                       t["elem_type"])
            assert d["encode"] == want
            assert all(b <= 256 for b in d["encode"]["box"]) and d["encode"]["box"][0] * 2 <= 128  # 128B swizzle


def test_encode_args_values():
    p = S.plan(meta("matmul_persistent.sm_90a"), {"M": 1000, "N": 1992, "K": 1048})
    a, b, c = (p["descs"][x]["encode"] for x in ("a_desc", "b_desc", "c_desc"))
    assert (a["dims"], a["strides"], a["box"]) == ([1048, 1000], [2096], [64, 128])
    assert (b["dims"], b["strides"], b["box"]) == ([1048, 1992], [2096], [64, 256])
    assert (c["dims"], c["strides"], c["box"]) == ([1992, 1000], [3984], [64, 128])   # box from metadata, not [256, 128]
    assert a["dtype"] == 6 and a["swizzle"] == 3
    with pytest.raises(ValueError, match="multiple of 16"):
        S.plan(meta("matmul_persistent.sm_90a"), {"M": 64, "N": 64, "K": 60})
    with pytest.raises(ValueError, match="multiple of BLOCK_M"):
        S.plan(meta("attn_fwd.sm_90a"), {"Z": 1, "H": 1, "N_CTX": 200})


def test_grids_and_tiles():
    for arch, sms in (("sm_90a", 132), ("sm_100a", 148)):
        m = meta(f"matmul_persistent.{arch}")
        assert S.plan(m, {"M": 2048, "N": 2048, "K": 2048})["grid"] == [128, 1, 1]
        p = S.plan(m, {"M": 4096, "N": 4096, "K": 512})
        assert p["tiles"] == 512 and p["grid"] == [sms, 1, 1]
        p = S.plan(m, {"M": 1000, "N": 1992, "K": 1048})
        assert p["tiles"] == 8 * 8 and p["grid"] == [64, 1, 1]
        assert p["block"] == 256 and p["smem"] == m["metadata"]["shared"]
        a = S.plan(meta(f"attn_fwd_causal.{arch}"), {"Z": 2, "H": 16, "N_CTX": 2048})
        assert a["grid"] == [16, 32, 1] and a["tiles"] == 512 and a["causal"] and a["block"] == 128
    assert S.plan(meta("attn_fwd_ws.sm_100a"), {"Z": 3, "H": 5, "N_CTX": 384})["block"] == 384
    assert S.plan(meta("matmul_persistent_ws.sm_100a"), {"M": 64, "N": 64, "K": 64})["grid"] == [1, 1, 1]


# ---------------------------------------------------------------- inputs and references

def test_inputs_seeded():
    p = S.plan(meta("matmul_persistent.sm_90a"), {"M": 128, "N": 256, "K": 64})
    a, b = R.make_inputs(p, 1), R.make_inputs(p, 1)
    assert a == b and R.make_inputs(p, 2) != a
    vals = np.frombuffer(a["A"], dtype=np.float16)
    assert set(np.unique(vals).tolist()) == {-2.0, -1.0, 0.0, 1.0, 2.0}
    q = S.plan(meta("attn_fwd.sm_90a"), {"Z": 1, "H": 1, "N_CTX": 128})
    x = np.frombuffer(R.make_inputs(q, 3)["Q"], dtype=np.float16).astype(np.float64)
    assert np.isfinite(x).all() and np.abs(x).max() < 3 and 0.7 < x.std() < 1.3


def test_matmul_reference_exact():
    p = S.plan(meta("matmul_persistent.sm_90a"), {"M": 136, "N": 264, "K": 72})
    inp = R.make_inputs(p, 5)
    A = np.frombuffer(inp["A"], dtype=np.float16).reshape(136, 72).astype(np.int64)
    B = np.frombuffer(inp["B"], dtype=np.float16).reshape(264, 72).astype(np.int64)
    C = (A @ B.T)
    ref = R.matmul_reference(p, inp, 5, n=40)
    assert len(ref) == 40 and [r["where"] for r in ref[:4]] == [[0, 0], [135, 263], [0, 263], [135, 0]]
    for r in ref:
        assert r["value"] == C[r["where"][0], r["where"][1]]
    out = C.astype(np.float16).tobytes()                 # the kernel's output, exactly
    assert R.ref_check(p, {"C": out}, ref)["ok"]
    bad = bytearray(out)
    off = ref[1]["offset"] * 2
    bad[off:off + 2] = struct.pack("<e", float(ref[1]["value"]) + 1)
    r = R.ref_check(p, {"C": bytes(bad)}, ref)
    assert not r["ok"] and r["bad"] == 1


@pytest.mark.parametrize("causal", [False, True])
def test_attention_reference(causal):
    k = "attn_fwd_causal.sm_90a" if causal else "attn_fwd.sm_90a"
    Z, H, n, d = 2, 3, 128, 128
    p = S.plan(meta(k), {"Z": Z, "H": H, "N_CTX": n})
    inp = R.make_inputs(p, 9)
    q, kk, v = (np.frombuffer(inp[t], dtype=np.float16).astype(np.float64).reshape(Z * H, n, d) for t in "QKV")
    s = np.einsum("hqd,hkd->hqk", q, kk) * p["scalars"]["sm_scale"]
    if causal:
        s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
    mx = s.max(-1, keepdims=True)
    w = np.exp(s - mx)
    o = (w @ v) / w.sum(-1, keepdims=True)
    lse2 = (mx[..., 0] + np.log(w.sum(-1))) / math.log(2)          # base-2 log-sum-exp of s
    ref = R.attention_reference(p, inp, 9)
    assert len(ref) == 6
    for r in ref:
        z, h, row = r["where"]
        np.testing.assert_allclose(r["values"], o[z * H + h, row], rtol=1e-6, atol=1e-9)
        assert abs(r["m"] - lse2[z * H + h, row]) < 1e-5 * (1 + abs(r["m"]))
    O = o.astype(np.float16).tobytes()
    M = lse2.astype(np.float32).tobytes()
    assert R.ref_check(p, {"O": O, "Mlse": M}, ref)["ok"]
    bad = bytearray(O)
    bad[2 * ref[0]["offset"]:2 * ref[0]["offset"] + 2] = struct.pack("<e", 9.0)
    assert not R.ref_check(p, {"O": bytes(bad), "Mlse": M}, ref)["ok"]
    nan = bytearray(M)
    nan[4 * ref[2]["m_offset"]:4 * ref[2]["m_offset"] + 4] = b"\xff" * 4
    r = R.ref_check(p, {"O": O, "Mlse": bytes(nan)}, ref)
    assert not r["ok"] and r["err_over_tol"] == "inf"


def test_sentinel():
    assert R.sentinel_elements(b"\x00\x3c" * 8, "f16") == 0
    assert R.sentinel_elements(b"\x00\x3c" * 3 + b"\xff\xff" * 2, "f16") == 2
    assert R.sentinel_elements(b"\xff" * 4 + b"\x00" * 4, "f32") == 1


# ---------------------------------------------------------------- profile JSON

def _map(tmp, cap=4, file="corpus/out/triton/x.sm_90a.ptx"):
    m = {"version": 1, "file": file, "sha256": "0" * 64, "symbol": "__fencecut_prof", "declared": "added",
         "capacity": cap, "counters": [{"i": i, "entry": "e", "key": ["block", i], "stmt": i, "line": i + 1,
                                        "static_w": 1} for i in range(cap)],
         "entries": {"e": {"fingerprint": "f", "counters": cap}}}
    path = tmp / "MAP.json"
    path.write_text(json.dumps(m, indent=1))
    return path


def test_profile_json_schema(tmp_path):
    run = _load("p7_triton_run_a", HW / "run.py")
    from fencecut import profkeys
    mp = _map(tmp_path)
    info = {"name": "NVIDIA H100 80GB HBM3", "uuid": "GPU-1234"}
    shape = {"name": "2048x2048x2048", "args": {"M": 2048, "N": 2048, "K": 2048}}
    launches = [{"seed": 1, "counts": [5, 0, 7, 9], "ok": True, "bitwise_vs_original": True},
                {"seed": 1, "counts": [5, 0, 7, 9], "ok": True, "bitwise_vs_original": True},
                {"seed": 2, "counts": [5, 0, 8, 9], "ok": True, "bitwise_vs_original": True}]
    fname, prof = run.profile_json(mp.read_bytes(), "x.sm_90a", "h100", info, shape, 128, launches)
    assert fname == "h100.2048x2048x2048.json"
    assert prof["map_sha256"] == hashlib.sha256(mp.read_bytes()).hexdigest()
    assert prof["counts"] == [5, 0, 7, 9] and prof["varying"] == [2] and prof["launches"] == 3
    assert prof["check"]["ok"] and prof["arch"] == "sm_90a" and prof["gpu_uuid"] == "GPU-1234" and prof["tiles"] == 128
    assert set(prof) >= {"version", "map_sha256", "file", "arch", "gpu", "gpu_uuid", "shape", "tiles", "launches",
                         "counts", "varying", "check"}
    pf = tmp_path / fname
    pf.write_text(json.dumps(prof))
    p = profkeys.Profile.load(pf, map_path=mp)
    assert p.entry_counts("e") == {("block", 0): 5, ("block", 1): 0, ("block", 2): 7, ("block", 3): 9}
    assert p.tiles == 128 and p.shape == "2048x2048x2048"
    # behaviour gate: a failed output check rejects the profile
    launches[1]["ok"] = False
    fname, prof = run.profile_json(mp.read_bytes(), "x.sm_90a", "h100", info, shape, 128, launches)
    assert fname.endswith(".REJECTED.json") and not prof["check"]["ok"]
    with pytest.raises(ValueError, match="capacity"):
        run.profile_json(mp.read_bytes(), "x.sm_90a", "h100", info, shape, 128, [{"counts": [1, 2], "ok": True}])
    one = run.profile_json(mp.read_bytes(), "x.sm_90a", "h100", info, shape, 128, launches[:1])[1]
    assert not one["check"]["ok"]                                   # fewer than 2 launches read


def test_launch_order():
    run = _load("p7_triton_run_b", HW / "run.py")
    assert run.launch_order(["original", "a", "b"], 0) == ["original", "original", "a", "b"]
    assert run.launch_order(["original", "a", "b"], 1) == ["original", "original", "b", "a"]
    assert run.launch_order(["original"], 3) == ["original", "original"]


# ---------------------------------------------------------------- A/A gate (ptxas, capped)

def test_aa_gate_byte_identical():
    """Triton's saved ptxas argv on the corpus PTX reproduces Triton's cubin byte for byte."""
    build = _load("p7_triton_build", HW / "build.py")
    argv = build.argv_of("matmul_persistent_subtile.sm_90a")
    if not pathlib.Path(argv[0]).exists():
        pytest.skip("Triton's bundled ptxas is not installed")
    rec = build.aa_one("matmul_persistent_subtile.sm_90a")
    assert rec["byte_identical"] and rec["ok"]


# ---------------------------------------------------------------- run.py end to end on a fake device

class FakeDev:
    """The driver calls run.py makes, on host memory. Kernels: the matmul (C = A B^T from the
    tensor maps' addresses), with variant 'bad' corrupting one element and the profile build adding
    counts to its counter array; the echo kernel is interpreted from its PTX."""
    MM_SLOTS = {"a": 0, "b": 5, "c": 10, "M": 15, "N": 16, "K": 17}

    def __init__(self, *_):
        self.mem, self.next = {}, 1 << 32
        self.launches = []
        self.profile_sha = self.bad_sha = "none"
        self.causal_shas = set()

    # memory
    def _find(self, addr):
        for base, buf in self.mem.items():
            if base <= addr < base + len(buf):
                return base, buf
        raise KeyError(hex(addr))

    def alloc(self, n):
        a = self.next
        self.mem[a] = bytearray(n)
        self.next += (n + 0xFFFF) // 0x10000 * 0x10000 + 0x10000
        return a

    def free(self, a):
        del self.mem[a]

    def write(self, addr, data):
        base, buf = self._find(addr)
        buf[addr - base:addr - base + len(data)] = data

    def read(self, addr, n):
        base, buf = self._find(addr)
        return bytes(buf[addr - base:addr - base + n])

    def memset8(self, p, byte, n, stream=None):
        self.write(p, bytes([byte]) * n)

    def h2d(self, p, data):
        self.write(p, data)

    def d2h(self, p, n, stream=None):
        return self.read(p, n)

    # device
    def info(self):
        return {"name": "Fake H100", "uuid": "GPU-fake", "cc": [9, 0]}

    def attr(self, a):
        return 0

    def load_module(self, blob):
        mod = {"kind": "cubin", "blob": blob, "globals": {}}
        if hashlib.sha256(blob).hexdigest() == self.profile_sha:
            mod["globals"]["__fencecut_prof"] = (self.alloc(8 * 6), 8 * 6)
        return mod

    def load_ptx(self, ptx):
        return {"kind": "ptx", "ptx": ptx}

    def unload_module(self, m):
        pass

    def module_global(self, mod, name):
        return mod["globals"][name]

    def function(self, mod, name):
        if mod["kind"] == "ptx":
            return {"kind": "echo", "ptx": mod["ptx"]}
        t = L.kparams(mod["blob"], name)
        return {"kind": "kernel", "sha": hashlib.sha256(mod["blob"]).hexdigest(), "sizes": [p.size for p in t["params"]],
                "mod": mod}

    def set_max_dynamic_smem(self, f, n):
        self.smem = n

    def func_attr(self, f, a):
        return 0

    def occupancy(self, f, b, s):
        return 1

    def stream(self):
        return object()

    def event(self):
        return object()

    def record(self, e, s):
        pass

    def elapsed_ms(self, a, b):
        return 0.01

    def wait(self, s, t, what):
        pass

    @staticmethod
    def _param(params, i, size):
        return ctypes.string_at(params[i], size)

    def launch(self, f, grid, block, params, smem, stream):
        self.launches.append((f["kind"], f.get("sha")))
        if f["kind"] == "echo":
            self._echo(f["ptx"], params)
            return
        sizes = f["sizes"]
        P = lambda i: self._param(params, i, sizes[i])
        if len(sizes) == 27:
            self._attention(f, P)
            return
        s = self.MM_SLOTS
        M, N, K = (struct.unpack("<I", P(s[x]))[0] for x in "MNK")
        a, b, c = (struct.unpack_from("<Q", P(s[x]))[0] for x in "abc")      # the fake tensor maps hold the address
        A = np.frombuffer(self.read(a, 2 * M * K), dtype=np.float16).reshape(M, K).astype(np.float32)
        B = np.frombuffer(self.read(b, 2 * N * K), dtype=np.float16).reshape(N, K).astype(np.float32)
        C = (A @ B.T).astype(np.float16)
        if f["sha"] == self.bad_sha:
            C[M - 1, N - 1] += 1
        self.write(c, C.tobytes())
        if "__fencecut_prof" in f["mod"]["globals"]:
            ptr, n = f["mod"]["globals"]["__fencecut_prof"]
            old = struct.unpack(f"<{n // 8}Q", self.read(ptr, n))
            tiles = -(-M // 128) * -(-N // 256)
            self.write(ptr, struct.pack(f"<{n // 8}Q", *[o + tiles * (i + 1) for i, o in enumerate(old)]))

    def _attention(self, f, P):
        """_attn_fwd: O = softmax(Q K^T sm_scale) V (keys 0..row when the cubin is a causal one),
        M = the base-2 log-sum-exp; float64, rounded like the kernel's outputs."""
        scale = struct.unpack("<f", P(0))[0]
        mptr = struct.unpack("<Q", P(1))[0]
        Z, H = struct.unpack("<I", P(2))[0], struct.unpack("<I", P(3))[0]
        n = struct.unpack("<I", P(24))[0]
        q, k, v, o = (struct.unpack_from("<Q", P(i))[0] for i in (4, 9, 14, 19))
        d = 128
        t = lambda a: np.frombuffer(self.read(a, 2 * Z * H * n * d), dtype=np.float16).astype(np.float64).reshape(Z * H, n, d)
        Q, K, V = t(q), t(k), t(v)
        s = np.einsum("hqd,hkd->hqk", Q, K) * scale
        if f["sha"] in self.causal_shas:
            s = np.where(np.tril(np.ones((n, n), bool)), s, -np.inf)
        mx = s.max(-1, keepdims=True)
        w = np.exp(s - mx)
        self.write(o, ((w @ V) / w.sum(-1, keepdims=True)).astype(np.float16).tobytes())
        self.write(mptr, ((mx[..., 0] + np.log(w.sum(-1))) / math.log(2)).astype(np.float32).tobytes())

    def _echo(self, ptx, params):
        names = {p.name: i for i, p in enumerate(L.parse_entry(ptx, L.ECHO_ENTRY)[1])}
        sizes = {i: p.size for i, p in enumerate(L.parse_entry(ptx, L.ECHO_ENTRY)[1])}
        out = struct.unpack("<Q", self._param(params, len(names) - 1, 8))[0]
        regs = {}
        for line in ptx.splitlines():
            line = line.strip()
            if m := re.match(r"ld\.param\.b32 %r1, \[(\w+)\+(\d+)\];", line):
                i = names[m.group(1)]
                regs["r1"] = self._param(params, i, sizes[i])[int(m.group(2)):int(m.group(2)) + 4]
            elif m := re.match(r"ld\.param\.b64 %rd2, \[(\w+)\];", line):
                v = self._param(params, names[m.group(1)], 8)
                regs["r1"], regs["r2"] = v[:4], v[4:]
            elif m := re.match(r"st\.global\.b32 \[%rd1\+(\d+)\], %(r1|r2);", line):
                self.write(out + int(m.group(1)), regs[m.group(2)])


def _fake_part(tmp: pathlib.Path) -> pathlib.Path:
    """A tiny round-1+2 part: the sm_90a matmul at two small shapes, with an original, a copy of it
    ('same'), a corrupting variant ('bad') and a profiling build (corpus cubins stand in: the fake
    device keys behaviour on their sha256)."""
    part = tmp / "part"
    (part / "cubin").mkdir(parents=True)
    (part / "maps").mkdir()
    for f in ("run.py", "trdrv.py", "trlayout.py", "trspec.py", "trref.py"):
        shutil.copy2(HW / f, part / f)
    k = "matmul_persistent.sm_90a"
    m = meta(k)
    src = CORPUS / f"{k}.cubin"
    blob = src.read_bytes()
    # distinct bytes per variant, same parameter table: append to the ELF (ignored by the parser)
    for v in ("original", "same", "bad", "profile"):
        (part / "cubin" / f"{v}.cubin").write_bytes(blob + (b"" if v == "original" else v.encode()))
    (part / "maps" / "MAP.json").write_text(json.dumps({"version": 1, "file": f"corpus/out/triton/{k}.ptx",
                                                        "sha256": "x", "symbol": "__fencecut_prof",
                                                        "capacity": 6,
                                                        "counters": [{"i": i, "entry": m["entry"], "key": ["block", i]}
                                                                     for i in range(6)]}))
    ptx = (CORPUS / f"{k}.ptx").read_text()
    var = lambda v, modes: {"cubin": f"cubin/{v}.cubin", "sha256": hashlib.sha256((part / "cubin" / f"{v}.cubin").read_bytes()).hexdigest(),
                            "modes": modes}
    man = {"part": "triton_fake", "gpu": "h100", "cc": [9, 0], "round": 2, "note": "test", "rounds": 2,
           "seeds": {"check": [1, 2], "profile": [1, 1, 2], "bitexact": [1, 2, 3]}, "budget_s": 120,
           "kernels": {k: {"meta": {"kernel": m["kernel"], "signature": m["signature"], "constants": m["constants"],
                                    "metadata": m["metadata"]},
                           "entry": m["entry"], "entry_header": L.entry_header(ptx), "reqntid": L.reqntid(ptx),
                           "shapes": [{"name": "128x256x64", "args": {"M": 128, "N": 256, "K": 64}},
                                      {"name": "200x264x72", "args": {"M": 200, "N": 264, "K": 72}}],
                           "variants": {"original": var("original", []), "same": var("same", ["repair:relaxed"]),
                                        "bad": var("bad", ["optimize:relaxed"])},
                           "profile": {"cubin": "cubin/profile.cubin", "map": "maps/MAP.json"}}}}
    (part / "manifest.json").write_text(json.dumps(man))
    files = {str(p.relative_to(part)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(part.rglob("*"))
             if p.is_file()}
    (part / "part.json").write_text(json.dumps({"name": "triton_fake", "gpu": "h100", "timeout_s": 60, "files": files}))
    return part


def test_run_end_to_end_fake_device(tmp_path, monkeypatch):
    part = _fake_part(tmp_path)
    run = _load("p7_triton_run_fake", part / "run.py")
    fake = FakeDev()
    sha = lambda v: hashlib.sha256((part / "cubin" / f"{v}.cubin").read_bytes()).hexdigest()
    fake.profile_sha, fake.bad_sha = sha("profile"), sha("bad")
    monkeypatch.setattr(run.trdrv, "Device", lambda *_: fake)

    def encode(addr, a):
        tm = run.trdrv.aligned(run.trdrv.TensorMap, 64)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.trdrv, "encode_tiled", encode)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(out)])
    assert run.main() == 0
    res = json.loads((out / "triton_fake.json").read_text())
    k = res["kernels"]["matmul_persistent.sm_90a"]
    assert k["echo"]["ok"], k["echo"]
    assert k["originals"]["ok"]
    for s in k["originals"]["shapes"].values():
        assert s["seeds_differ"] and all(c["ref_ok"] and c["deterministic"] for c in s["seeds"].values())
    # profiles: one per shape, counts = tiles x (i + 1), deterministic, loadable with profkeys
    from fencecut import profkeys
    assert k["profile"]["ok"]
    for shape, tiles in (("128x256x64", 1), ("200x264x72", 4)):
        pf = out / "p7_profiles" / "triton" / "matmul_persistent.sm_90a" / f"h100.{shape}.json"
        prof = json.loads(pf.read_text())
        assert prof["counts"] == [tiles * (i + 1) for i in range(6)] and prof["varying"] == []
        assert prof["tiles"] == tiles and prof["launches"] == 3 and prof["check"]["bitwise_vs_original"]
        assert prof["map_sha256"] == hashlib.sha256((part / "maps" / "MAP.json").read_bytes()).hexdigest()
        assert prof["gpu"] == "Fake H100" and prof["gpu_uuid"] == "GPU-fake"
        profkeys.Profile.load(pf, map_path=part / "maps" / "MAP.json")
    # bit-exact: 'same' equal everywhere, 'bad' caught at every seed and shape, by both checks
    be = k["bitexact"]
    assert not be["ok"]
    cases = res["cases"]
    assert {c["variant"] for c in cases} == {"original", "same", "bad"}
    assert len(cases) == 3 * 3 * 2
    for c in cases:
        if c["variant"] == "bad":
            assert c["mismatches"] == c["launches"] == 2 and not c["ref"]["ok"]
        else:
            assert c["mismatches"] == 0 and c["ref"]["ok"] and c["launches"] == (4 if c["variant"] == "original" else 2)
    for s in be["shapes"].values():
        assert s["self_test_seeds_differ"] and s["original_deterministic"] and s["inputs_intact"]
        assert all(s["golden_matches_check_phase"].values()) and len(s["golden_matches_check_phase"]) == 2
    assert not res["ok"]


def test_run_skips_kernel_whose_original_fails(tmp_path, monkeypatch):
    part = _fake_part(tmp_path)
    run = _load("p7_triton_run_fake2", part / "run.py")
    fake = FakeDev()
    fake.profile_sha = "none"
    fake.bad_sha = hashlib.sha256((part / "cubin" / "original.cubin").read_bytes()).hexdigest()   # the original is wrong
    monkeypatch.setattr(run.trdrv, "Device", lambda *_: fake)

    def encode(addr, a):
        tm = run.trdrv.aligned(run.trdrv.TensorMap, 64)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.trdrv, "encode_tiled", encode)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(out)])
    assert run.main() == 0
    k = json.loads((out / "triton_fake.json").read_text())["kernels"]["matmul_persistent.sm_90a"]
    assert not k["originals"]["ok"] and "original failed" in k["skipped"]
    assert "profile" not in k and "bitexact" not in k
    assert all(kind == "echo" or sha == fake.bad_sha for kind, sha in fake.launches)


def test_run_refuses_tampered_files(tmp_path, monkeypatch):
    part = _fake_part(tmp_path)
    (part / "cubin" / "bad.cubin").write_bytes(b"tampered")
    run = _load("p7_triton_run_fake3", part / "run.py")
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(tmp_path / "out")])
    assert run.main() == 2
    res = json.loads((tmp_path / "out" / "triton_fake.json").read_text())
    assert "file check failed" in res["harness_error"]


def test_dry_mode_without_gpu(tmp_path, monkeypatch):
    part = _fake_part(tmp_path)
    run = _load("p7_triton_run_fake4", part / "run.py")

    def nodev(*_):
        raise run.trdrv.CudaError("no driver")
    monkeypatch.setattr(run.trdrv, "Device", nodev)
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(tmp_path / "out"), "--dry"])
    assert run.main() == 0
    res = json.loads((tmp_path / "out" / "triton_fake.json").read_text())
    d = res["kernels"]["matmul_persistent.sm_90a"]["dry"]
    assert set(d) == {"128x256x64", "200x264x72"} and all(x["params_packed"] == 20 for x in d.values())


def test_estimate_model():
    build = _load("p7_triton_build_b", HW / "build.py")
    man = {"seeds": build.SEEDS, "rounds": build.ROUNDS, "kernels": {}}
    m = meta("attn_fwd.sm_90a")
    man["kernels"]["attn_fwd.sm_90a"] = {"meta": m, "shapes": S.SHAPES["attention"], "variants": {"original": {}, "rr": {}},
                                         "profile": {"x": 1}}
    est = build.estimate(man)
    assert 3 < est["total_s"] < 120


# ---------------------------------------------------------------- round-1 regression: causal reference

def test_causal_and_plain_references_differ():
    """Same inputs and seed: the causal reference is not the non-causal one, and causal row 0 is V[0]."""
    args = {"Z": 1, "H": 2, "N_CTX": 128}
    pc, pn = S.plan(meta("attn_fwd_causal.sm_90a"), args), S.plan(meta("attn_fwd.sm_90a"), args)
    assert pc["causal"] and not pn["causal"]
    inp = R.make_inputs(pc, 7000)
    assert inp == R.make_inputs(pn, 7000)
    rc, rn = R.attention_reference(pc, inp, 7000), R.attention_reference(pn, inp, 7000)
    assert [r["where"] for r in rc] == [r["where"] for r in rn]
    for a, b in zip(rc, rn):
        if a["where"][2] < 127:          # the last row sees every key either way
            assert max(abs(x - y) for x, y in zip(a["values"], b["values"])) > 1e-2
        if a["where"][2] == 0:
            z, h, _ = a["where"]
            v0 = struct.unpack_from("<128e", inp["V"], (z * 2 + h) * 128 * 128 * 2)
            assert a["values"] == pytest.approx(list(v0), abs=1e-12)


def test_reference_cache_is_per_kernel():
    """The round-1 bug: a reference cached for attn_fwd at shape 1x8x1024 was reused for
    attn_fwd_causal at the same shape name. The cache key must separate them."""
    run = _load("p7_triton_run_c", HW / "run.py")
    from types import SimpleNamespace as NS
    args = {"Z": 1, "H": 1, "N_CTX": 128}
    cache = run.Inputs()
    sh_n = NS(name="1x1x128", plan=S.plan(meta("attn_fwd.sm_90a"), args), k=NS(name="attn_fwd.sm_90a"))
    sh_c = NS(name="1x1x128", plan=S.plan(meta("attn_fwd_causal.sm_90a"), args), k=NS(name="attn_fwd_causal.sm_90a"))
    _, rn, _ = cache.get(sh_n, 7000)
    _, rc, _ = cache.get(sh_c, 7000)
    assert rn is not rc and rn != rc and len(cache.refs) == 2
    assert cache.get(sh_c, 7000)[1] is rc
    assert run.ref_key("a", sh_n.plan, 1) != run.ref_key("a", sh_c.plan, 1)    # same kernel name, other semantics


def _fake_attn_part(tmp: pathlib.Path) -> pathlib.Path:
    """attn_fwd and attn_fwd_causal (sm_90a) in one part, with the same shape names and seeds, as in
    round 1."""
    part = tmp / "apart"
    (part / "cubin").mkdir(parents=True)
    for f in ("run.py", "trdrv.py", "trlayout.py", "trspec.py", "trref.py"):
        shutil.copy2(HW / f, part / f)
    man = {"part": "triton_fake", "gpu": "h100", "cc": [9, 0], "round": 1, "note": "test", "rounds": 2,
           "seeds": {"check": [7000, 7001], "profile": [7000, 7000, 7001], "bitexact": [7000, 7001, 7002]},
           "budget_s": 120, "kernels": {}}
    for k in ("attn_fwd.sm_90a", "attn_fwd_causal.sm_90a"):
        m = meta(k)
        ptx = (CORPUS / f"{k}.ptx").read_text()
        shutil.copy2(CORPUS / f"{k}.cubin", part / "cubin" / f"{k}.cubin")
        man["kernels"][k] = {"meta": {"kernel": m["kernel"], "signature": m["signature"], "constants": m["constants"],
                                      "metadata": m["metadata"]},
                             "entry": m["entry"], "entry_header": L.entry_header(ptx), "reqntid": L.reqntid(ptx),
                             "shapes": [{"name": "1x2x128", "args": {"Z": 1, "H": 2, "N_CTX": 128}},
                                        {"name": "2x1x256", "args": {"Z": 2, "H": 1, "N_CTX": 256}}],
                             "variants": {"original": {"cubin": f"cubin/{k}.cubin", "modes": [],
                                                       "sha256": hashlib.sha256((CORPUS / f"{k}.cubin").read_bytes()).hexdigest()}},
                             "profile": None}
    (part / "manifest.json").write_text(json.dumps(man))
    files = {str(p.relative_to(part)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(part.rglob("*"))
             if p.is_file()}
    (part / "part.json").write_text(json.dumps({"name": "triton_fake", "gpu": "h100", "timeout_s": 60, "files": files}))
    return part


def test_run_causal_after_plain_attention(tmp_path, monkeypatch):
    """End to end: both attention originals pass their own checks when they share shape names."""
    part = _fake_attn_part(tmp_path)
    run = _load("p7_triton_run_attn", part / "run.py")
    fake = FakeDev()
    fake.causal_shas = {hashlib.sha256((CORPUS / "attn_fwd_causal.sm_90a.cubin").read_bytes()).hexdigest()}
    monkeypatch.setattr(run.trdrv, "Device", lambda *_: fake)

    def encode(addr, a):
        tm = run.trdrv.aligned(run.trdrv.TensorMap, 64)
        ctypes.memmove(ctypes.addressof(tm), struct.pack("<Q", addr) + bytes(120), 128)
        return tm
    monkeypatch.setattr(run.trdrv, "encode_tiled", encode)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run.py", "--out", str(out)])
    assert run.main() == 0
    res = json.loads((out / "triton_fake.json").read_text())
    for k in ("attn_fwd.sm_90a", "attn_fwd_causal.sm_90a"):
        rec = res["kernels"][k]
        assert rec["echo"]["ok"] and rec["originals"]["ok"], (k, rec.get("originals"))
        for s in rec["originals"]["shapes"].values():
            assert all(c["ref_ok"] and c["sentinel_elements"] == 0 for c in s["seeds"].values())
    assert res["ok"]
