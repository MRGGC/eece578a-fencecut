#!/usr/bin/env python3
"""GPU test of torchao #4278 (prereg Part 7): runs on the Runpod worker with the stdlib and libcuda only.

    python3 runner.py [--kernels pipelined,simple] [--n 1000] [--budget 420] [--seed 4278] [--out out]

Arms (cubin/<arm>.cubin, each holding both kernels): stripped, before, after, control (see build.py).
Kernels and shapes (torchao's host wrappers, before 00ef369):
  pipelined  mx_blocked_layout_2d_M_groups_kernel<64, 4>: scales 32768 x 128 (K = 4096), 4 groups of
             8192 rows; grid (2, 32768 / 512 + 4) = (2, 68), block 512, no dynamic smem; a 2D uint8
             CUtensorMap over the input (dims {128, 32768}, stride 128, box {64, 128}, no swizzle,
             no interleave, no L2 promotion, no OOB fill), passed by value (__grid_constant__).
  simple     mx_blocked_layout_2d_simple_kernel<32>: scales 32768 x 44 (K = 1408), 4 groups of 8192;
             grid (2, 256 + 4) = (2, 260), block 256, no dynamic smem.
Output: (rows + 128 * groups) x ceil(cols / 4) * 4 bytes, prefilled with the sentinel 0xA5 before
every launch (torchao zero-fills it; the sentinel shows unwritten tiles).

Per kernel: round 0 launches every arm once (discarded, but compared). Fail fast: if the after arm's
round-0 output differs from the reference, or the control's round-0 output is not wrong, the kernel's
void is recorded, result.json written and the runner exits (code 6) before any counted round.
Rounds 1..N launch the four arms in a seeded shuffled order. Every
launch gets fresh seeded random input bytes (its seed is recorded). Every output byte is compared
with a pure-Python reference of the rearrangement (to_blocked per group, as torchao's
torch_to_blocked_2d_M_groups). Each wrong 512-byte SF tile is classified (prereg signatures):
  pipelined (i) RAW-stale: every wrong 4-byte word equals this chunk's raw TMA-loaded input at the
                same buffer offset; (ii) WAW: every wrong word equals what chunk k-2 left in the buffer
                (its blocked tile at the same offset); (iii) other (mixed, sentinel = unwritten, else);
  simple    (i) every wrong word is an input word of another chunk of this launch or of the previous
                launch; (iii) other.
Writes out/result.json (rewritten as it goes) and out/captures.jsonl (wrong tiles, base64, capped).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import platform
import random
import statistics
import subprocess
import sys
import time
from array import array

HERE = pathlib.Path(__file__).resolve().parent
ARMS = ("stripped", "before", "after", "control")
SENTINEL = 0xA5
SENT_WORD = 0xA5A5A5A5
TILE = 512
SHAPES = {
    "pipelined": {"rows": 32768, "cols": 128, "offsets": (8192, 16384, 24576, 32768), "cw": 64, "cpt": 4,
                  "symbol": "_Z36mx_blocked_layout_2d_M_groups_kernelILi64ELi4EEvPKhiiiiPKiPhii14CUtensorMap_st"},
    "simple": {"rows": 32768, "cols": 44, "offsets": (8192, 16384, 24576, 32768), "cw": 32, "cpt": 1,
               "symbol": "_ZN5mxfp834mx_blocked_layout_2d_simple_kernelILi32EEEvPKhiiPKiPhii"},
}
assert array("I").itemsize == 4 and sys.byteorder == "little"


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------- reference

class Layout:
    """Index bookkeeping of one shape, and the fast reference (strided slice copies over 4-byte words).

    Output tile (R, J) = linear tile R * W + J holds chunk R's (out row tile) SF column J: word
    p * 4 + q of the tile = input row (row0 + 32 q + p), word J (bytes 4J..4J+3) of the row."""

    def __init__(self, rows: int, cols: int, offsets, cw: int, cpt: int, **_):
        assert cols % 4 == 0, "the word-level reference needs cols % 4 == 0"
        self.rows, self.cols, self.offsets, self.cw, self.cpt = rows, cols, tuple(offsets), cw, cpt
        self.W = cols // 4                       # input words per row = SF tiles per output row
        self.groups = len(offsets)
        self.out_rows = rows + 128 * self.groups
        self.out_bytes = self.out_rows * self.W * 4
        self.n_tiles = self.out_bytes // TILE
        self.box_w = min(cw, cols)               # TMA box width (pipelined)
        self.tiles_per_chunk = cw // 4
        chunks, start, out_row = [], 0, 0
        for g, end in enumerate(self.offsets):
            size = end - start
            for c in range(cdiv(size, 128)):
                chunks.append({"g": g, "c": c, "R": out_row // 128 + c, "row0": start + 128 * c,
                               "valid": min(128, size - 128 * c)})
            out_row += cdiv(size, 128) * 128
            start = end
        assert start == rows
        self.chunks = chunks
        self.by_R = {ch["R"]: ch for ch in chunks}
        self.written_tiles = len(chunks) * self.W
        # template: sentinel everywhere, zeros in every tile the kernel writes
        tmpl = array("I", [SENT_WORD]) * (self.out_bytes // 4)
        zeros = array("I", [0]) * (self.W * 128)
        for ch in chunks:
            a = ch["R"] * self.W * 128
            tmpl[a:a + self.W * 128] = zeros
        self.template = tmpl
        # slice plan over runs of full chunks that advance by one tile row and 128 input rows
        runs, partial = [], []
        for ch in chunks:
            if ch["valid"] == 128 and runs and runs[-1][0] + runs[-1][2] == ch["R"] \
                    and runs[-1][1] + 128 * runs[-1][2] == ch["row0"]:
                runs[-1][2] += 1
            elif ch["valid"] == 128:
                runs.append([ch["R"], ch["row0"], 1])
            else:
                partial.append(ch)
        S, W = 128 * self.W, self.W
        ops = []
        for R0, row0, n in runs:
            for q in range(4):
                for p in range(32):
                    for J in range(W):
                        o = (R0 * W + J) * 128 + p * 4 + q
                        i = (row0 + 32 * q + p) * W + J
                        ops.append((o, o + S * (n - 1) + 1, i, i + S * (n - 1) + 1, S))
        for ch in partial:   # rows past the group end stay zero
            for r in range(ch["valid"]):
                q, p = divmod(r, 32)
                for J in range(W):
                    o = (ch["R"] * W + J) * 128 + p * 4 + q
                    i = (ch["row0"] + r) * W + J
                    ops.append((o, o + 1, i, i + 1, 1))
        self.ops = ops

    def expected(self, inp: array) -> array:
        out = array("I", self.template)
        for o0, o1, i0, i1, s in self.ops:
            out[o0:o1:s] = inp[i0:i1:s]
        return out

    def tile_info(self, T: int) -> dict:
        R, J = divmod(T, self.W)
        ch = self.by_R.get(R)
        d = {"tile": T, "R": R, "J": J}
        if ch is not None:
            d.update({"group": ch["g"], "chunk_in_group": ch["c"], "superblock": ch["c"] // self.cpt,
                      "chunk": ch["c"] % self.cpt, "col_chunk": J // self.tiles_per_chunk,
                      "tile_in_chunk": J % self.tiles_per_chunk})
        return d

    def raw_tile(self, inp_bytes: bytes, T: int) -> bytes:
        """Pipelined: the 512 bytes the TMA load left at this tile's buffer offsets (row-major box)."""
        R, J = divmod(T, self.W)
        ch = self.by_R[R]
        cc, t = divmod(J, self.tiles_per_chunk)
        out = bytearray()
        for o in range(t * TILE, (t + 1) * TILE, self.box_w):
            row = ch["row0"] + o // self.box_w
            if row < self.rows:
                a = row * self.cols + cc * self.cw
                seg = inp_bytes[a:a + self.box_w]
                out += seg + bytes(self.box_w - len(seg))
            else:
                out += bytes(self.box_w)        # TMA zero-fills rows past the tensor
        return bytes(out)


def to_blocked_reference(rows: int, cols: int, offsets, inp: bytes, sentinel: int = SENTINEL) -> bytes:
    """Literal per-byte reference: torch_to_blocked_2d_M_groups = per group, pad to 128 rows (and
    cols to 4), to_blocked = view(nrb,128,ncb,4).permute(0,2,1,3).reshape(-1,4,32,4).transpose(1,2)
    .reshape(-1,32,16), written at output row out_g. Bytes the kernel never writes hold the sentinel.
    Slow; used by the dry run to check Layout.expected."""
    ncb = cdiv(cols, 4)
    out = bytearray([sentinel]) * ((rows + 128 * len(offsets)) * ncb * 4)
    start, out_g = 0, 0
    for end in offsets:
        size = end - start
        nrb = cdiv(size, 128)
        base = out_g * ncb * 4
        for a in range(nrb):
            for b in range(ncb):
                for r in range(128):
                    q, p = divmod(r, 32)
                    for k in range(4):
                        row, col = start + 128 * a + r, 4 * b + k
                        v = inp[row * cols + col] if (128 * a + r < size and col < cols) else 0
                        out[base + (a * ncb + b) * 512 + p * 16 + q * 4 + k] = v
        out_g += nrb * 128
        start = end
    return bytes(out)


# ---------------------------------------------------------------- comparison and signatures

def wrong_tiles(out: bytes, exp: bytes, block_tiles: int = 128) -> list[int]:
    bad = []
    step = block_tiles * TILE
    for a in range(0, len(exp), step):
        if out[a:a + step] != exp[a:a + step]:
            for t in range(a // TILE, min(len(exp), a + step) // TILE):
                if out[t * TILE:(t + 1) * TILE] != exp[t * TILE:(t + 1) * TILE]:
                    bad.append(t)
    return bad


def words(b: bytes) -> array:
    a = array("I")
    a.frombytes(b)
    return a


def classify_pipelined(lay: Layout, T: int, out_tile: bytes, exp: array, inp_bytes: bytes) -> dict:
    info = lay.tile_info(T)
    o = words(out_tile)
    e = exp[T * 128:(T + 1) * 128]
    if "chunk" not in info:
        return {**info, "sig": "iii", "why": "write outside every chunk", "words": {},
                "wrong_words": sum(1 for m in range(128) if o[m] != e[m]), "full": False}
    raw = words(lay.raw_tile(inp_bytes, T))
    k = info["chunk"]
    prev = exp[(T - 2 * lay.W) * 128:(T - 2 * lay.W + 1) * 128] if k >= 2 else None   # chunk k-2, same J
    counts = {"raw": 0, "k-2": 0, "sentinel": 0, "other": 0}
    for m in range(128):
        if o[m] == e[m]:
            continue
        if o[m] == raw[m]:
            counts["raw"] += 1
        elif prev is not None and o[m] == prev[m]:
            counts["k-2"] += 1
        elif o[m] == SENT_WORD:
            counts["sentinel"] += 1
        else:
            counts["other"] += 1
    n = sum(counts.values())
    if counts["raw"] == n:
        sig, why = "i", "every wrong word = this chunk's raw input at the same buffer offset"
    elif counts["k-2"] == n:
        sig, why = "ii", "every wrong word = chunk k-2's blocked tile at the same offset"
    elif counts["sentinel"] == n and all(x == SENT_WORD for x in o):
        sig, why = "iii", "unwritten (all sentinel)"
    else:
        sig, why = "iii", "mixed or other"
    full = sig == "i" and o == raw          # fully raw: the whole tile is the raw TMA-loaded bytes
    return {**info, "sig": sig, "why": why, "words": counts, "wrong_words": n, "full": full}


class WordIndex:
    """value -> input word index of one launch (built lazily, only when a launch has a wrong tile)."""

    def __init__(self, inp: array):
        self.inp = inp
        self._d = None

    def get(self, v: int):
        if self._d is None:
            self._d = {}
            for i, x in enumerate(self.inp):
                self._d.setdefault(x, i)
        return self._d.get(v)


def classify_simple(lay: Layout, T: int, out_tile: bytes, exp: array, cur: WordIndex, prev: WordIndex | None) -> dict:
    info = lay.tile_info(T)
    o = words(out_tile)
    e = exp[T * 128:(T + 1) * 128]
    if "chunk" not in info:
        return {**info, "sig": "iii", "why": "write outside every chunk", "words": {},
                "wrong_words": sum(1 for m in range(128) if o[m] != e[m]), "full": False}
    ch = lay.by_R[info["R"]]
    counts = {"this-launch other chunk": 0, "this-launch same chunk": 0, "previous launch": 0, "sentinel": 0,
              "other": 0}
    for m in range(128):
        if o[m] == e[m]:
            continue
        i = cur.get(o[m])
        if i is not None:
            row = i // lay.W
            same = ch["row0"] <= row < ch["row0"] + 128
            counts["this-launch same chunk" if same else "this-launch other chunk"] += 1
        elif prev is not None and prev.get(o[m]) is not None:
            counts["previous launch"] += 1
        elif o[m] == SENT_WORD:
            counts["sentinel"] += 1
        else:
            counts["other"] += 1
    n = sum(counts.values())
    if counts["this-launch other chunk"] + counts["previous launch"] == n:
        sig, why = "i", "every wrong word = an input word of another chunk of this or the previous launch"
    elif counts["sentinel"] == n and all(x == SENT_WORD for x in o):
        sig, why = "iii", "unwritten (all sentinel)"
    else:
        sig, why = "iii", "mixed or other"
    full = sig == "i" and n == 128          # fully stale: every word of the tile is stale
    return {**info, "sig": sig, "why": why, "words": counts, "wrong_words": n, "full": full}


# ---------------------------------------------------------------- GPU side

def gpu_clocks() -> dict:
    q = "uuid,name,driver_version,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,temperature.gpu,power.draw,pstate"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
        return {"query": q, "rows": r.stdout.strip().splitlines(), "rc": r.returncode}
    except Exception as e:   # nvidia-smi may be missing in the worker image
        return {"error": repr(e)}


class Kernel:
    def __init__(self, dev, cudrv, name: str, modules: dict, out_dir: pathlib.Path):
        import ctypes
        self.ct = ctypes
        self.dev, self.cudrv, self.name = dev, cudrv, name
        sh = SHAPES[name]
        self.lay = Layout(**sh)
        lay = self.lay
        self.in_bytes = lay.rows * lay.cols
        self.d_in = dev.alloc(self.in_bytes)
        self.d_out = dev.alloc(lay.out_bytes)
        offs = array("i", sh["offsets"]).tobytes()
        self.d_offs = dev.alloc(len(offs))
        dev.h2d(self.d_offs, offs)
        self.funcs = {arm: dev.function(m, sh["symbol"]) for arm, m in modules.items()}
        groups = len(sh["offsets"])
        out_stride = TILE * cdiv(lay.cols, 4)
        c_int, c_u64 = ctypes.c_int, ctypes.c_uint64
        if name == "pipelined":
            self.block = 128 * sh["cw"] // 16
            self.grid = (cdiv(lay.cols, sh["cw"]), cdiv(lay.rows, 128 * sh["cpt"]) + groups)
            self.tmap = cudrv.encode_tiled(cudrv.TENSOR_MAP_UINT8, self.d_in, (lay.cols, lay.rows), (lay.cols,),
                                           (min(sh["cw"], lay.cols), 128), cudrv.SWIZZLE_NONE,
                                           cudrv.L2_PROMOTION_NONE)
            # (input, input_scale_stride_dim0, scale_rows, scale_cols, padded_rows, offsets, output,
            #  output_stride_per_row_of_sf_tiles, num_groups, tensor map); padded_rows and the stride are
            #  unused by the kernel; we pass the output row count and cols.
            self.params = cudrv.Params(c_u64(self.d_in), c_int(lay.cols), c_int(lay.rows), c_int(lay.cols),
                                       c_int(lay.out_rows), c_u64(self.d_offs), c_u64(self.d_out),
                                       c_int(out_stride), c_int(groups), self.tmap)
            self.tmap_desc = {"dtype": "UINT8", "rank": 2, "dims": [lay.cols, lay.rows], "strides_bytes": [lay.cols],
                              "box": [min(sh["cw"], lay.cols), 128], "elem_strides": [1, 1], "interleave": "NONE",
                              "swizzle": "NONE", "l2_promotion": "NONE", "oob_fill": "NONE"}
        else:
            self.block = 128 * sh["cw"] // 16
            self.grid = (cdiv(lay.cols, sh["cw"]), cdiv(lay.rows, 128) + groups)
            self.params = cudrv.Params(c_u64(self.d_in), c_int(lay.rows), c_int(lay.cols), c_u64(self.d_offs),
                                       c_u64(self.d_out), c_int(out_stride), c_int(groups))
            self.tmap_desc = None
        self.stream = dev.stream()
        self.ev0, self.ev1 = dev.event(), dev.event()
        self.config = {"symbol": sh["symbol"], "grid": list(self.grid), "block": self.block, "dyn_smem": 0,
                       "rows": lay.rows, "cols": lay.cols, "offsets": list(sh["offsets"]), "chunk_width": sh["cw"],
                       "chunks_per_tb": sh["cpt"], "output_bytes": lay.out_bytes,
                       "output_stride_per_row_of_sf_tiles": out_stride, "tensor_map": self.tmap_desc,
                       "static_smem": {arm: dev.func_attr(f, cudrv.FUNC_ATTR_SHARED_SIZE_BYTES)
                                       for arm, f in self.funcs.items()},
                       "regs": {arm: dev.func_attr(f, cudrv.FUNC_ATTR_NUM_REGS) for arm, f in self.funcs.items()},
                       "occupancy_ctas_per_sm": {arm: dev.occupancy(f, self.block, 0) for arm, f in self.funcs.items()},
                       "written_tiles_per_launch": lay.written_tiles}

    def launch(self, arm: str, inp: bytes, timeout_s: float) -> tuple[bytes, float]:
        dev = self.dev
        dev.h2d(self.d_in, inp)
        dev.memset8(self.d_out, SENTINEL, self.lay.out_bytes)
        dev.synchronize()          # the copy and the prefill are complete before the launch
        dev.record(self.ev0, self.stream)
        dev.launch(self.funcs[arm], self.grid, self.block, self.params.array, 0, self.stream)
        dev.record(self.ev1, self.stream)
        dev.wait(self.stream, timeout_s, f"{self.name}/{arm}")
        ms = dev.elapsed_ms(self.ev0, self.ev1)
        return dev.d2h(self.d_out, self.lay.out_bytes), ms


def new_arm_stats() -> dict:
    return {"launches": 0, "wrong_launches": 0, "wrong_launches_by_sig": {"i": 0, "ii": 0, "iii": 0},
            "tiles_total": 0, "wrong_tiles_by_sig": {"i": 0, "ii": 0, "iii": 0}, "chunk_of_wrong_tiles": {},
            "wrong_launch_ids": [], "classified_launches": 0, "ms": [], "discarded": None,
            "i_tiles_full": 0, "i_tiles_partial": 0, "wrong_tiles_per_launch": {},
            # wrong_tiles: [round, tile, chunk in superblock, signature, wrong 4-byte words of 128]
            "wrong_tiles": [], "captured": 0}


def check_launch(kernel: str, lay: Layout, out: bytes, inp: bytes, prev_idx, classify: bool):
    """-> (equal, [tile dicts], exp array, cur WordIndex or None)."""
    inp_w = words(inp)
    exp = lay.expected(inp_w)
    expb = exp.tobytes()
    if out == expb:
        return True, [], None
    bad = wrong_tiles(out, expb)
    tiles = []
    if classify:
        cur = WordIndex(inp_w) if kernel == "simple" else None
        for T in bad:
            ot = out[T * TILE:(T + 1) * TILE]
            if kernel == "pipelined":
                d = classify_pipelined(lay, T, ot, exp, inp)
            else:
                d = classify_simple(lay, T, ot, exp, cur, prev_idx)
            tiles.append(d)
    else:
        tiles = [{"tile": T, "sig": None} for T in bad]
    return False, tiles, inp_w


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--kernels", default="pipelined,simple")
    ap.add_argument("--n", type=int, default=1000, help="launches per arm per kernel (after the discarded round)")
    ap.add_argument("--budget", type=float, default=420.0, help="seconds for all launches (job timeout 480 s)")
    ap.add_argument("--share", default="pipelined=0.7,simple=0.3", help="budget share per kernel (cumulative deadlines)")
    ap.add_argument("--seed", type=int, default=4278)
    ap.add_argument("--launch-timeout", type=float, default=10.0)
    ap.add_argument("--control-classify", type=int, default=50, help="control launches whose tiles are classified")
    ap.add_argument("--max-captures", type=int, default=100, help="wrong tiles saved with their bytes, per kernel and arm (control: 10)")
    ap.add_argument("--bundle", default=str(HERE), help="directory holding manifest.json and cubin/ (default: this one)")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    import cudrv
    bundle = pathlib.Path(args.bundle)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    result = {"status": "running", "args": vars(args), "python": platform.python_version(), "host": platform.node(),
              "manifest_sha256": {}, "kernels": {},
              "void_rules": "void conditions apply per kernel (result.void[kernel]): control not caught in 100 % of its "
                            "launches; the reference disagrees with the after arm on its discarded first launch. A hang, "
                            "a CUDA error (result.void.job) or a job timeout (no complete result) voids both kernels. "
                            "The SASS check is gated by bundle.py before the job.",
              "readings": "per arm and kernel: a launch is 'wrong with (i)' if at least one of its tiles has signature "
                          "(i) (wrong_launches_by_sig.i = reading.wrong_with_i_launches); an arm is 'clean' if it has 0 "
                          "wrong launches of any signature (reading.clean). i_tiles_full / i_tiles_partial: (i) tiles "
                          "whose every word is stale / with some correct words. Control tiles are classified only in "
                          "its first --control-classify (50) wrong launches, in both kernels; its other wrong tiles are "
                          "counted in unclassified_wrong_tiles and wrong_tiles_per_launch."}
    manifest = json.loads((bundle / "manifest.json").read_text())
    import hashlib
    for arm in ARMS:
        result["manifest_sha256"][arm] = hashlib.sha256((bundle / "cubin" / f"{arm}.cubin").read_bytes()).hexdigest()
        want = manifest["files"].get(f"build/stress/torchao_rearrange/cubin/{arm}.cubin")
        if want != result["manifest_sha256"][arm]:
            result["status"] = f"void: cubin {arm} does not match the manifest"
            write(out, result)
            return 3
    result["clocks_start"] = gpu_clocks()
    captures = (out / "captures.jsonl").open("w")
    try:
        dev = cudrv.Device(0)
        result["device"] = dev.info()
        modules = {arm: dev.load_module((bundle / "cubin" / f"{arm}.cubin").read_bytes()) for arm in ARMS}
        shares = {k: float(v) for k, v in (x.split("=") for x in args.share.split(","))}
        kernels = [k for k in args.kernels.split(",") if k]
        cum = 0.0
        for kname in kernels:
            k_start = time.time()
            cum += shares.get(kname, 1.0 / len(kernels))
            deadline = t_start + args.budget * min(cum, 1.0)   # unused time of a kernel rolls over
            kern = Kernel(dev, cudrv, kname, modules, out)
            lay = kern.lay
            stats = {arm: new_arm_stats() for arm in ARMS}
            kres = {"config": kern.config, "arms": stats, "rounds_done": 0, "void": [], "first_launch": {}}
            result["kernels"][kname] = kres
            rnd = random.Random(f"{args.seed}:{kname}")
            prev_idx = None
            for rnd_i in range(args.n + 1):
                if rnd_i > 0 and time.time() > deadline:
                    kres["stopped_by_budget"] = True
                    break
                order = rnd.sample(ARMS, len(ARMS))
                for arm in order:
                    lseed = rnd.getrandbits(64)
                    inp = random.Random(lseed).randbytes(kern.in_bytes)
                    data, ms = kern.launch(arm, inp, args.launch_timeout)
                    a = stats[arm]
                    classify = arm != "control" or a["classified_launches"] < args.control_classify
                    equal, tiles, inp_w = check_launch(kname, lay, data, inp, prev_idx, classify and rnd_i > 0)
                    prev_idx = WordIndex(inp_w if inp_w is not None else words(inp)) if kname == "simple" else None
                    if rnd_i == 0:
                        a["discarded"] = {"seed": lseed, "equal_to_reference": equal, "wrong_tiles": len(tiles), "ms": ms}
                        continue
                    key = str(len(tiles))
                    a["wrong_tiles_per_launch"][key] = a["wrong_tiles_per_launch"].get(key, 0) + 1
                    a["launches"] += 1
                    a["tiles_total"] += lay.written_tiles
                    a["ms"].append(ms)
                    if equal:
                        continue
                    a["wrong_launches"] += 1
                    if len(a["wrong_launch_ids"]) < 100:
                        a["wrong_launch_ids"].append([rnd_i, lseed])
                    if tiles and tiles[0].get("sig") is not None:
                        a["classified_launches"] += 1
                        sigs = set()
                        for d in tiles:
                            a["wrong_tiles_by_sig"][d["sig"]] += 1
                            if d["sig"] == "i":
                                a["i_tiles_full" if d.get("full") else "i_tiles_partial"] += 1
                            sigs.add(d["sig"])
                            key = f"{d['sig']}:chunk{d.get('chunk')}"
                            a["chunk_of_wrong_tiles"][key] = a["chunk_of_wrong_tiles"].get(key, 0) + 1
                            if arm != "control" and len(a["wrong_tiles"]) < 2000:
                                a["wrong_tiles"].append([rnd_i, d["tile"], d.get("chunk"), d["sig"], d.get("wrong_words")])
                            cap = args.max_captures if arm != "control" else 10
                            if a["captured"] < cap:
                                T = d["tile"]
                                captures.write(json.dumps({"kernel": kname, "arm": arm, "round": rnd_i, "seed": lseed, **d,
                                                           "data_b64": base64.b64encode(data[T * TILE:(T + 1) * TILE]).decode()}) + "\n")
                                a["captured"] += 1
                        for s in sigs:
                            a["wrong_launches_by_sig"][s] += 1
                    else:
                        a.setdefault("unclassified_wrong_tiles", 0)
                        a["unclassified_wrong_tiles"] += len(tiles)
                kres["rounds_done"] = rnd_i
                if rnd_i == 0:
                    # fail fast: a broken tensor map, parameter set or reference shows here, after 4 launches
                    reasons = []
                    if not stats["after"]["discarded"]["equal_to_reference"]:
                        reasons.append("the reference disagrees with the after arm on its discarded first launch")
                    if stats["control"]["discarded"]["equal_to_reference"]:
                        reasons.append("the control arm was not caught on its discarded first launch")
                    if reasons:
                        kres["void"] += reasons
                        kres["failed_fast_after_round_0"] = True
                        result["void"] = {k: kr["void"] for k, kr in result["kernels"].items()}
                        result["status"] = f"void ({kname}, failed fast after round 0): " + "; ".join(reasons)
                        result["elapsed_s"] = round(time.time() - t_start, 2)
                        write(out, result)
                        captures.close()
                        print(json.dumps({"status": result["status"], "elapsed_s": result["elapsed_s"]}))
                        return 6
                if rnd_i % 50 == 0:
                    result["elapsed_s"] = round(time.time() - t_start, 2)
                    write(out, result)
            # void checks (prereg): control caught in 100 % of its launches; the reference agrees with
            # the after arm on its discarded first launch
            c = stats["control"]
            if c["launches"] == 0 or c["wrong_launches"] < c["launches"]:
                kres["void"].append(f"control caught in {c['wrong_launches']} of {c['launches']} launches")
            if not stats["after"]["discarded"]["equal_to_reference"]:
                kres["void"].append("the reference disagrees with the after arm on its discarded first launch")
            for arm, a in stats.items():
                a["reading"] = {"launches": a["launches"], "wrong_with_i_launches": a["wrong_launches_by_sig"]["i"],
                                "clean": a["launches"] > 0 and a["wrong_launches"] == 0}
                ms = a.pop("ms")
                a["ms_median"] = round(statistics.median(ms), 4) if ms else None
                a["ms_max"] = round(max(ms), 4) if ms else None
            if stats["after"]["launches"] < args.n:
                kres["short_of_n"] = f"budget: {stats['after']['launches']} launches of the after arm, fewer than N = {args.n}"
            kres["elapsed_s"] = round(time.time() - k_start, 2)
            write(out, result)
        result["void"] = {k: kr["void"] for k, kr in result["kernels"].items()}
        voids = [f"{k}: {v}" for k, kr in result["kernels"].items() for v in kr["void"]]
        result["status"] = "ok" if not voids else "void: " + "; ".join(voids)
    except cudrv.Hang as e:
        result["void"] = {"job": [f"hang: {e}"]}
        result["status"] = f"void: hang: {e}"
        result["elapsed_s"] = round(time.time() - t_start, 2)
        write(out, result)
        captures.close()
        os._exit(4)
    except cudrv.CudaError as e:
        result["void"] = {"job": [f"cuda error: {e}"]}
        result["status"] = f"void: cuda error: {e}"
        result["elapsed_s"] = round(time.time() - t_start, 2)
        write(out, result)
        captures.close()
        return 5
    result["clocks_end"] = gpu_clocks()
    result["elapsed_s"] = round(time.time() - t_start, 2)
    write(out, result)
    captures.close()
    print(json.dumps({"status": result["status"], "elapsed_s": result["elapsed_s"],
                      "per_kernel": {k: {arm: [a["launches"], a["wrong_launches"], a["wrong_launches_by_sig"]]
                                         for arm, a in kr["arms"].items()} for k, kr in result["kernels"].items()}},
                     indent=1))
    return 0


def write(out: pathlib.Path, result: dict) -> None:
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(out / "result.json")


if __name__ == "__main__":
    sys.exit(main())
