"""Launch plans of the corpus Triton kernels (stdlib only; shipped to the GPU worker).

A plan says, for one kernel (its corpus metadata: corpus/out/triton/<name>.<arch>.json) at one
runtime shape: the device tensors, the tensor descriptors and the cuTensorMapEncodeTiled arguments
Triton 3.9 would use for them, the scalar arguments, the grid, block, dynamic shared memory and the
number of output tiles (the profile normalization, personal/p7-plan.md "Interfaces").

Sources (Triton v3.9.0):
  * tensor maps: triton/backends/nvidia/driver.py make_tensordesc_arg + driver.c
    fillTMADescriptorTiled: dims = the descriptor shape reversed; global strides = elem_size x the
    descriptor strides of dims 0..rank-2, reversed (bytes); box = the *metadata* block_size reversed
    (Triton splits a [128, 256] block into 64-element-wide boxes for the 128-byte swizzle, so the
    signature's block shape is not the box); element strides 1; interleave none; swizzle from the
    metadata; L2 promotion 128B; OOB fill none (padding "zero"); data type
    TMA_DTYPE_DEVICE_TO_HOST[elem_type];
  * the descriptor arguments after the map: its shape (i32 each) and strides (i64 each, elements);
  * grid: 09-persistent-matmul.py matmul_tma_persistent: (min(NUM_SMS, cdiv(M, BM) cdiv(N, BN)),);
    NUM_SMS is a constexpr of the cubin (132 for sm_90a, 148 for sm_100a, corpus/triton_gen.py), so
    the grid uses that value, not the device's SM count (a persistent CTA strides by NUM_SMS);
    06-fused-attention.py forward: (cdiv(N_CTX, BLOCK_M), Z H, 1);
  * block: 32 num_warps; dynamic shared memory: metadata `shared` (no static shared memory in the
    PTX); no cluster, PDL or cooperative launch (num_ctas 1, launch_pdl and
    launch_cooperative_grid false in all 10 metadata files);
  * tensors as the tutorials build them: matmul a [M, K], b [N, K] (b is transposed), c [M, N], all
    fp16 row-major; attention q, k, v, o [Z, H, N_CTX, HEAD_DIM] fp16 described as 2-D
    [Z H N_CTX, HEAD_DIM] tensors, and M [Z, H, N_CTX] fp32; sm_scale = 1 / sqrt(HEAD_DIM)
    (the tutorial's test uses 0.5; any value works, this one keeps the logits N(0, 1) for N(0, 1)
    inputs).
"""
from __future__ import annotations

import math
import struct

# TMA dtype enum: device -> host (triton/backends/nvidia/driver.py TMA_DTYPE_DEVICE_TO_HOST)
TMA_DTYPE_DEVICE_TO_HOST = {i: i for i in range(16)}
TMA_DTYPE_DEVICE_TO_HOST.update({8: 10, 9: 8, 10: 9})
L2_PROMOTION_128B = 2       # CU_TENSOR_MAP_L2_PROMOTION_L2_128B
INTERLEAVE_NONE = 0
FILL_NONE = 0               # CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE (padding "zero")
ELEM = {"f16": 2, "f32": 4}

SHAPES = {
    # M x N x K: one tile per CTA (128 tiles <= NUM_SMS); about 4 tiles per CTA with a short K loop;
    # partial tiles in M, N and K (1000 = 7x128 + 104, 1992 = 7x256 + 200, 1048 = 16x64 + 24)
    "matmul": [{"name": "2048x2048x2048", "args": {"M": 2048, "N": 2048, "K": 2048}},
               {"name": "4096x4096x512", "args": {"M": 4096, "N": 4096, "K": 512}},
               {"name": "1000x1992x1048", "args": {"M": 1000, "N": 1992, "K": 1048}}],
    # Z x H x N_CTX (N_CTX a multiple of BLOCK_M = 128: a partial query block would read the next
    # head's rows, the tutorial never does that)
    "attention": [{"name": "1x8x1024", "args": {"Z": 1, "H": 8, "N_CTX": 1024}},
                  {"name": "2x16x2048", "args": {"Z": 2, "H": 16, "N_CTX": 2048}},
                  {"name": "3x5x384", "args": {"Z": 3, "H": 5, "N_CTX": 384}}],
}


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def family(kmeta: dict) -> str:
    k = kmeta["kernel"]
    if k == "matmul_kernel_tma_persistent":
        return "matmul"
    if k == "_attn_fwd":
        return "attention"
    raise ValueError(f"no launch plan for Triton kernel {k}")


def encode_args(desc: dict) -> dict:
    """cuTensorMapEncodeTiled arguments for a host TensorDescriptor, as fillTMADescriptorTiled
    computes them. desc: {"shape": [...], "strides": [...] (elements), "meta": tensordesc_meta}."""
    meta, shape, strides = desc["meta"], list(desc["shape"]), list(desc["strides"])
    if meta.get("is_im2col") or meta.get("fp4_padded"):
        raise ValueError("im2col / fp4-padded descriptors are not supported")
    if strides[-1] != 1:
        raise ValueError(f"the last stride must be 1 (Triton asserts it), got {strides}")
    rank = len(shape)
    block = list(meta["block_size"])
    if len(block) != rank:
        raise ValueError(f"block rank {len(block)} != tensor rank {rank}")
    es = meta["elem_size"]
    gstrides = [0] * (rank - 1)
    for i in range(rank - 1):
        gstrides[rank - i - 2] = es * strides[i]
    for s in gstrides:
        if s % 16:
            raise ValueError(f"global stride {s} B is not a multiple of 16 (TMA requirement)")
    return {"dtype": TMA_DTYPE_DEVICE_TO_HOST[meta["elem_type"]], "rank": rank, "dims": shape[::-1],
            "strides": gstrides, "box": block[::-1], "element_strides": [1] * rank,
            "interleave": INTERLEAVE_NONE, "swizzle": meta["swizzle"], "l2_promotion": L2_PROMOTION_128B,
            "fill": FILL_NONE}


def _descs(kmeta: dict) -> list[str]:
    return [n for n, t in kmeta["signature"].items() if t.startswith("tensordesc")]


def plan(kmeta: dict, args: dict) -> dict:
    """The launch plan of a kernel (corpus metadata `kmeta`) at runtime shape `args`."""
    fam = family(kmeta)
    md, c = kmeta["metadata"], kmeta["constants"]
    tmeta = dict(zip(_descs(kmeta), md["tensordesc_meta"]))
    p = {"family": fam, "block": 32 * md["num_warps"], "smem": md["shared"], "args": dict(args)}
    if fam == "matmul":
        M, N, K = args["M"], args["N"], args["K"]
        bm, bn = c["BLOCK_SIZE_M"], c["BLOCK_SIZE_N"]
        if c.get("FP8_OUTPUT"):
            raise ValueError("FP8 matmul not supported")
        tiles = cdiv(M, bm) * cdiv(N, bn)
        p |= {"tensors": {"A": ("f16", M * K, "int"), "B": ("f16", N * K, "int"), "C": ("f16", M * N, "out")},
              "outputs": ["C"],
              "descs": {"a_desc": {"tensor": "A", "shape": [M, K], "strides": [K, 1], "meta": tmeta["a_desc"]},
                        "b_desc": {"tensor": "B", "shape": [N, K], "strides": [K, 1], "meta": tmeta["b_desc"]},
                        "c_desc": {"tensor": "C", "shape": [M, N], "strides": [N, 1], "meta": tmeta["c_desc"]}},
              "scalars": {"M": M, "N": N, "K": K}, "pointers": {},
              "grid": [min(c["NUM_SMS"], tiles), 1, 1], "tiles": tiles}
    else:
        Z, H, n = args["Z"], args["H"], args["N_CTX"]
        d, bm, bn = c["HEAD_DIM"], c["BLOCK_M"], c["BLOCK_N"]
        if c.get("FP8_OUTPUT"):
            raise ValueError("FP8 attention not supported")
        if n % bm or n % bn:
            raise ValueError(f"N_CTX {n} must be a multiple of BLOCK_M {bm} and BLOCK_N {bn}")
        y = Z * H * n
        two_d = lambda t: {"tensor": t, "shape": [y, d], "strides": [d, 1]}
        p |= {"tensors": {"Q": ("f16", y * d, "normal"), "K": ("f16", y * d, "normal"),
                          "V": ("f16", y * d, "normal"), "O": ("f16", y * d, "out"), "Mlse": ("f32", y, "out")},
              "outputs": ["O", "Mlse"],
              "descs": {"desc_q": two_d("Q") | {"meta": tmeta["desc_q"]}, "desc_k": two_d("K") | {"meta": tmeta["desc_k"]},
                        "desc_v": two_d("V") | {"meta": tmeta["desc_v"]}, "desc_o": two_d("O") | {"meta": tmeta["desc_o"]}},
              "scalars": {"sm_scale": sm_scale(d), "Z": Z, "H": H, "N_CTX": n}, "pointers": {"M": "Mlse"},
              "grid": [cdiv(n, bm), Z * H, 1], "tiles": cdiv(n, bm) * Z * H,
              "causal": c["STAGE"] == 3, "head_dim": d}
    for name, dsc in p["descs"].items():
        dsc["encode"] = encode_args(dsc)
    return p


def sm_scale(head_dim: int) -> float:
    """1/sqrt(HEAD_DIM) rounded to fp32 (the kernel parameter is .f32)."""
    return struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(head_dim)))[0]


def values(p: dict, ptrs: dict, tmaps: dict) -> dict:
    """role -> value for trlayout.pack: tensor maps, descriptor shapes/strides, scalars, pointers."""
    out = {}
    for name, d in p["descs"].items():
        out[f"{name}.tmap"] = tmaps[name]
        for i, s in enumerate(d["shape"]):
            out[f"{name}.shape{i}"] = s
        for i, s in enumerate(d["strides"]):
            out[f"{name}.stride{i}"] = s
    out.update(p["scalars"])
    for role, tensor in p["pointers"].items():
        out[role] = ptrs[tensor]
    return out


def nbytes(p: dict, tensor: str) -> int:
    dtype, n, _ = p["tensors"][tensor]
    return ELEM[dtype] * n
