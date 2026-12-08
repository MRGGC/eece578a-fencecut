"""Seeded inputs and sampled pure-Python references for the Triton kernels (stdlib only; shipped).

Inputs (no numpy on the worker, so tensors are built from random bytes with a translation table):
  * "int": fp16 small integers in [-2, 2] (high byte from a table, low byte 0). A matmul of them
    accumulates exactly in fp32 (|partial sums| <= 4K < 2^24) and the fp16 output is the exact
    integer rounded to nearest-even, so the reference is bit-exact;
  * "normal": fp16 of N(0, 1) scale (|x| < 2.9; a uniform high byte through an inverse-normal
    table, a uniform low byte), as hw/tilelang/run.py.
References:
  * matmul: C[m, n] = sum_k A[m, k] B[n, k] at sampled points (random, plus the corners of the
    partial edge tiles), compared bit for bit after fp16 rounding;
  * attention: rows of O = softmax(Q K^T sm_scale) V (causal: keys 0..row) and the log-sum-exp
    M[row] = m + log2(l) in the kernel's base-2 units (scores x sm_scale x 1.44269504), in
    float64; O within 1e-3 + 4e-3 |ref| per element (fp16 P and O, as hw/tilelang), M within
    1e-3 + 1e-4 |ref|.
"""
from __future__ import annotations

import math
import operator
import random
import struct
from statistics import NormalDist

SENTINEL_BYTE = 0xFF
LOG2E = 1.44269504

# fp16 high bytes of -2..2 (low byte 0)
_INT_HI = {-2: 0xC0, -1: 0xBC, 0: 0x00, 1: 0x3C, 2: 0x40}
INT_TABLE = bytes(_INT_HI[(b % 5) - 2] for b in range(256))
INT_OF_HI = {hi: v for v, hi in _INT_HI.items()}


def _hi_table() -> bytes:
    nd = NormalDist()
    return bytes(struct.pack("<e", nd.inv_cdf((b + 0.5) / 256))[1] for b in range(256))


NORMAL_HI = _hi_table()


def gen_tensor(kind: str, dtype: str, n: int, rnd: random.Random) -> bytes:
    if dtype != "f16":
        raise ValueError(f"inputs are fp16, not {dtype}")
    buf = bytearray(2 * n)
    if kind == "int":
        buf[1::2] = rnd.randbytes(n).translate(INT_TABLE)
    elif kind == "normal":
        buf[0::2] = rnd.randbytes(n)
        buf[1::2] = rnd.randbytes(n).translate(NORMAL_HI)
    else:
        raise ValueError(kind)
    return bytes(buf)


def make_inputs(p: dict, seed: int) -> dict:
    """{tensor: bytes} for the plan's input tensors, seeded, in plan order."""
    rnd = random.Random(seed)
    return {t: gen_tensor(kind, dtype, n, rnd) for t, (dtype, n, kind) in p["tensors"].items() if kind != "out"}


def _ints(buf: bytes, start: int, count: int) -> list[int]:
    """count fp16 small integers from element `start` of an "int" tensor."""
    hi = buf[2 * start + 1:2 * (start + count):2]
    return [INT_OF_HI[h] for h in hi]


def f16_bits(x: float) -> bytes:
    return struct.pack("<e", x)


# ---------------------------------------------------------------- matmul

def matmul_points(M: int, N: int, rnd: random.Random, n: int) -> list[tuple[int, int]]:
    pts = [(0, 0), (M - 1, N - 1), (0, N - 1), (M - 1, 0)]
    pts += [(rnd.randrange(M), rnd.randrange(N)) for _ in range(max(0, n - len(pts)))]
    return pts


def matmul_reference(p: dict, inputs: dict, seed: int, n: int = 48) -> list[dict]:
    a = p["args"]
    M, N, K = a["M"], a["N"], a["K"]
    rnd = random.Random(seed + 1)
    out, rows, cols = [], {}, {}
    for m, c in matmul_points(M, N, rnd, n):
        if m not in rows:
            rows[m] = _ints(inputs["A"], m * K, K)
        if c not in cols:
            cols[c] = _ints(inputs["B"], c * K, K)
        v = sum(map(operator.mul, rows[m], cols[c]))
        out.append({"where": [m, c], "tensor": "C", "offset": m * N + c, "value": v, "bits": f16_bits(float(v)).hex()})
    return out


# ---------------------------------------------------------------- attention

def attention_reference(p: dict, inputs: dict, seed: int, heads: int = 2, rows_per_head: int = 3) -> list[dict]:
    a = p["args"]
    Z, H, n, d = a["Z"], a["H"], a["N_CTX"], p["head_dim"]
    causal = p["causal"]
    scale = p["scalars"]["sm_scale"] * LOG2E
    rnd = random.Random(seed + 1)
    out = []
    for _ in range(heads):
        z, h = rnd.randrange(Z), rnd.randrange(H)
        base = (z * H + h) * n                          # first row of this head in the 2-D view
        kv = struct.unpack_from(f"<{n * d}e", inputs["K"], base * d * 2)
        vv = struct.unpack_from(f"<{n * d}e", inputs["V"], base * d * 2)
        rows = sorted({0, n - 1, rnd.randrange(n)})[:rows_per_head]
        for r in rows:
            q = struct.unpack_from(f"<{d}e", inputs["Q"], (base + r) * d * 2)
            nkv = r + 1 if causal else n
            s = [sum(map(operator.mul, q, kv[j * d:(j + 1) * d])) * scale for j in range(nkv)]
            mx = max(s)
            pj = [2.0 ** (x - mx) for x in s]
            l = sum(pj)
            acc = [0.0] * d
            for j, w in enumerate(pj):
                if w > 1e-30:
                    acc = list(map(operator.add, acc, map(operator.mul, [w] * d, vv[j * d:(j + 1) * d])))
            out.append({"where": [z, h, r], "tensor": "O", "offset": (base + r) * d, "values": [x / l for x in acc],
                        "m_tensor": "Mlse", "m_offset": base + r, "m": mx + math.log2(l)})
    return out


def reference(p: dict, inputs: dict, seed: int) -> list[dict]:
    if p["family"] == "matmul":
        return matmul_reference(p, inputs, seed)
    return attention_reference(p, inputs, seed)


def ref_check(p: dict, outs: dict, ref: list[dict]) -> dict:
    """{"ok", "err_over_tol" (max |got - ref| / tol; inf for NaN; exact checks use tol 1e-6),
    "checked", "bad", "examples"} for the outputs `outs` (tensor -> bytes)."""
    worst, bad, checked, ex = 0.0, 0, 0, []
    for r in ref:
        if p["family"] == "matmul":
            got_bits = outs["C"][2 * r["offset"]:2 * r["offset"] + 2]
            checked += 1
            if got_bits.hex() != r["bits"]:
                bad += 1
                got = struct.unpack("<e", got_bits)[0]
                err = float("inf") if got != got else abs(got - r["value"]) / 1e-6
                worst = max(worst, err)
                if len(ex) < 4:
                    ex.append({"where": r["where"], "got": got, "want": r["value"]})
            continue
        d = len(r["values"])
        got = struct.unpack_from(f"<{d}e", outs["O"], 2 * r["offset"])
        for g, want in zip(got, r["values"]):
            checked += 1
            e = float("inf") if g != g else abs(g - want) / (1e-3 + 4e-3 * abs(want))
            if e > 1.0:
                bad += 1
                if len(ex) < 4:
                    ex.append({"where": r["where"], "got": g, "want": want})
            worst = max(worst, e)
        gm = struct.unpack_from("<f", outs["Mlse"], 4 * r["m_offset"])[0]
        checked += 1
        e = float("inf") if gm != gm else abs(gm - r["m"]) / (1e-3 + 1e-4 * abs(r["m"]))
        if e > 1.0:
            bad += 1
            if len(ex) < 4:
                ex.append({"where": r["where"] + ["M"], "got": gm, "want": r["m"]})
        worst = max(worst, e)
    return {"ok": bad == 0 and checked > 0, "err_over_tol": round(worst, 4) if worst != float("inf") else "inf",
            "checked": checked, "bad": bad, "examples": ex}


def sentinel_elements(out: bytes, dtype: str) -> int:
    """Elements still holding the 0xFF prefill (a finite fp16/fp32 value is never all-ones)."""
    size = 2 if dtype == "f16" else 4
    if out.find(bytes([SENTINEL_BYTE]) * 2) < 0:
        return 0
    ones = (1 << (8 * size)) - 1
    return sum(1 for x in memoryview(out).cast("H" if size == 2 else "I") if x == ones)
