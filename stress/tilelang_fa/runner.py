#!/usr/bin/env python3
"""Hardware stress test of the TileLang 0.1.16 FlashAttention forward kernel (sm_100a) for a
cross-proxy WAR race: the consumer's last LDSMs of K_shared (V_shared) may still be pending when its
mbarrier arrive lets the producer TMA-reload the tile with tile k+1 (results/bughunt.md).

Runs on the Runpod worker (stdlib + libcuda only), from the bundle directory:

    python3 runner.py --out out [--shapes s,l] [--inputs general,vconst,kconst]
                      [--conds quiet,smem,gmem] [--launches 4] [--gate 10] [--sens 32] [--budget 60]

Variants (cubins): `none` = the kernel as TileLang generates it; `fenced` = the same PTX with
`fence.proxy.async.shared::cta` before the consumer's K and V arrives (the reference).
Shapes: `s` = the corpus config (4 CTAs, KV 256 = 4 tiles); `l` = the same template with 16 heads,
37 q-blocks (592 CTAs = 4 waves of 148) and KV 4096 = 64 tiles.
Input sets (fp16, N(0,1)-scale): `general` (Q, K, V random; every K and V tile differs from the next
one at every 16-B position), `vconst` (V tile k = V tile 0, so a mismatch can only come from K),
`kconst` (K tile k = K tile 0, so a mismatch can only come from V).
Conditions: `quiet`; `smem` / `gmem` = a co-running bystander kernel on a second stream, one CTA
per SM (forced by its shared-memory request), 4 warps (FA leaves 4,096 registers; a probe ladder
checks co-residency and falls back to 2 warps or to no smem request), hammering
a private shared region with 4-way bank-conflicted LDS/STS.128 (smem) or streaming STG.128 to a
private buffer (gmem). Overlap is proven per segment (every SM hosts one bystander CTA whose
[start, end] %globaltimer interval covers the FA batch, and none ended on its timeout).

Steps: (1) gates, quiet: `fenced` deterministic and `none == fenced` bitwise over --gate launches
per shape x input set; (2) a pure-Python reference of a few output rows; (3) sensitivity: with the
fenced cubin, one 16-B row of K (then V) tile k replaced by tile k+1's data must change the output,
--sens random substitutions each; (4) the stress rounds: arms (shape, input, variant, condition)
interleaved in a seeded shuffle, Output prefilled with a sentinel before every launch, the stream
status checked after every launch, every output hashed and compared bitwise with the golden
(`fenced`, quiet) output; the first launch of each arm is discarded. Writes out/result.json and
out/captures.jsonl (differing tiles, base64).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import math
import os
import pathlib
import random
import statistics
import struct
import sys
import time
from ctypes import c_uint32, c_uint64
from statistics import NormalDist

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cudrv  # noqa: E402

SHAPES = {   # must match build/stress/tilelang_fa/src/shapes.json (TileLang's lowering)
    "s": dict(batch=1, heads=1, seq_q=256, seq_kv=256),
    "l": dict(batch=1, heads=16, seq_q=2368, seq_kv=4096),
}
DIM, BLOCK, THREADS, DYN_SMEM = 64, 64, 256, 24576
TILE_BYTES = BLOCK * DIM * 2
SCALE_LOG2 = (1.0 / DIM) ** 0.5 * 1.44269504
SENTINEL = 0xFF
VARIANTS = ("none", "fenced")
STRESS_MODES = {"smem": 1, "gmem": 2}
CARVEOUT_DEFAULT = -1   # CU_SHAREDMEM_CARVEOUT_DEFAULT


# ------------------------------------------------------------------ inputs

def _hi_table() -> bytes:
    """High byte of fp16(Phi^-1((b + 0.5) / 256)): with a uniform random high byte and a uniform low
    byte, values are N(0,1)-scale (|x| < 2.9)."""
    nd = NormalDist()
    return bytes(struct.pack("<e", nd.inv_cdf((b + 0.5) / 256))[1] for b in range(256))


HI = _hi_table()


def normal_fp16(rnd: random.Random, n: int) -> bytearray:
    buf = bytearray(2 * n)
    buf[0::2] = rnd.randbytes(n)
    buf[1::2] = rnd.randbytes(n).translate(HI)
    return buf


def tile_const(buf: bytearray, heads: int, tiles: int) -> bytearray:
    """Every KV tile of each head replaced by that head's tile 0."""
    out = bytearray()
    per_head = tiles * TILE_BYTES
    for h in range(heads):
        out += bytes(buf[h * per_head:h * per_head + TILE_BYTES]) * tiles
    return out


def next_tile_equal_chunks(buf: bytes, heads: int, tiles: int) -> int:
    """16-byte positions where KV tile k equals tile k+1 (must be 0 for a sensitive input)."""
    n = 0
    per_head = tiles * TILE_BYTES
    for h in range(heads):
        for k in range(tiles - 1):
            a = h * per_head + k * TILE_BYTES
            t0, t1 = buf[a:a + TILE_BYTES], buf[a + TILE_BYTES:a + 2 * TILE_BYTES]
            if t0 == t1:
                n += TILE_BYTES // 16
                continue
            n += sum(1 for c in range(0, TILE_BYTES, 16) if t0[c:c + 16] == t1[c:c + 16])
    return n


# ------------------------------------------------------------------ reference

def reference_row(q: bytes, k: bytes, v: bytes, seq_kv: int) -> list[float]:
    """softmax(q K^T * scale) V for one query row, in float64 (exp2 form, as the kernel)."""
    qv = struct.unpack(f"<{DIM}e", q)
    kv = struct.unpack(f"<{seq_kv * DIM}e", k)
    vv = struct.unpack(f"<{seq_kv * DIM}e", v)
    s = [sum(a * b for a, b in zip(qv, kv[j * DIM:(j + 1) * DIM])) * SCALE_LOG2 for j in range(seq_kv)]
    m = max(s)
    p = [2.0 ** (x - m) for x in s]
    z = sum(p)
    return [sum(p[j] * vv[j * DIM + d] for j in range(seq_kv)) / z for d in range(DIM)]


# ------------------------------------------------------------------ the harness

class Harness:
    def __init__(self, args, dev: cudrv.Device, info: dict):
        self.args, self.dev, self.info = args, dev, info
        self.rnd = random.Random(args.seed)
        self.stream = dev.stream()
        self.side = dev.stream()
        self.ev0, self.ev1 = dev.event(), dev.event()
        self.cubins, self.funcs = {}, {}
        for shape in args.shapes:
            for v in VARIANTS:
                name = f"{shape}.{v}"
                data = (HERE / "cubin" / f"{name}.cubin").read_bytes()
                self.cubins[name] = hashlib.sha256(data).hexdigest()
                self.funcs[name] = dev.function(dev.load_module(data), "main_kernel")
        data = (HERE / "cubin" / "helpers.cubin").read_bytes()
        self.cubins["helpers"] = hashlib.sha256(data).hexdigest()
        mod = dev.load_module(data)
        self.k_stress, self.k_gate, self.k_stamp = (dev.function(mod, n) for n in ("stress", "gate", "stamp"))
        # Preferred shared-memory carveout: a launch attribute (SASS unchanged). FA keeps the driver default
        # (as TileLang's own launch) in the quiet arms, gates, reference and sensitivity; it is set to
        # args.carveout only around the bystander segments and the probe, where co-residency needs it.
        if args.carveout >= 0:
            dev.set_func_attr(self.k_stress, cudrv.FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT, args.carveout)
        self.fa_carveout = CARVEOUT_DEFAULT
        self.fa_regs = dev.func_attr(self.funcs[f"{args.shapes[0]}.none"], cudrv.FUNC_ATTR_NUM_REGS)
        self.fa_static = dev.func_attr(self.funcs[f"{args.shapes[0]}.none"], cudrv.FUNC_ATTR_SHARED_SIZE_BYTES)
        self.shapes = {s: self.setup_shape(s) for s in args.shapes}
        self.setup_stress()

    # -------------------------------------------------------------- per shape
    def setup_shape(self, name: str) -> dict:
        cfg = dict(SHAPES[name])
        b, h, sq, skv = cfg["batch"], cfg["heads"], cfg["seq_q"], cfg["seq_kv"]
        tiles, qblocks = skv // BLOCK, sq // BLOCK
        n_q, n_kv = b * h * sq * DIM, b * h * skv * DIM
        t0 = time.time()
        host = {"Q": normal_fp16(self.rnd, n_q), "K": normal_fp16(self.rnd, n_kv), "V": normal_fp16(self.rnd, n_kv)}
        host["Kc"] = tile_const(host["K"], b * h, tiles)
        host["Vc"] = tile_const(host["V"], b * h, tiles)
        checks = {"K_equal_16B_next_tile": next_tile_equal_chunks(host["K"], b * h, tiles),
                  "V_equal_16B_next_tile": next_tile_equal_chunks(host["V"], b * h, tiles),
                  "Kc_tiles_all_equal": next_tile_equal_chunks(host["Kc"], b * h, tiles) == b * h * (tiles - 1) * TILE_BYTES // 16,
                  "Vc_tiles_all_equal": next_tile_equal_chunks(host["Vc"], b * h, tiles) == b * h * (tiles - 1) * TILE_BYTES // 16}
        assert checks["K_equal_16B_next_tile"] == 0 and checks["V_equal_16B_next_tile"] == 0, checks
        assert checks["Kc_tiles_all_equal"] and checks["Vc_tiles_all_equal"], checks
        dev = {k: self.dev.alloc(len(v)) for k, v in host.items()}
        for k, v in host.items():
            self.dev.h2d(dev[k], v)
        out_bytes = n_q * 2
        out = self.dev.alloc(out_bytes)

        def tmap(ptr: int, seq: int):
            return cudrv.encode_tiled(cudrv.TENSOR_MAP_FLOAT16, ptr, (DIM, seq, h, b),
                                      (DIM * 2, seq * DIM * 2, h * seq * DIM * 2), (DIM, BLOCK, 1, 1),
                                      cudrv.SWIZZLE_128B, cudrv.L2_PROMOTION_256B)

        maps = {"Q": tmap(dev["Q"], sq)}
        for k in ("K", "Kc", "V", "Vc"):
            maps[k] = tmap(dev[k], skv)
        out_ptr = c_uint64(out)
        inputs = {"general": ("K", "V"), "vconst": ("K", "Vc"), "kconst": ("Kc", "V")}
        params = {i: cudrv.Params(maps[kk], out_ptr, maps["Q"], maps[vv]) for i, (kk, vv) in inputs.items()}
        ctas = qblocks * h * b
        return {"cfg": cfg, "tiles": tiles, "qblocks": qblocks, "ctas": ctas, "grid": (qblocks, h, b), "host": host,
                "dev": dev, "out": out, "out_bytes": out_bytes, "ntiles": out_bytes // TILE_BYTES, "params": params,
                "inputs": inputs, "golden": {}, "golden_hash": {}, "checks": checks,
                "setup_s": round(time.time() - t0, 2)}

    # -------------------------------------------------------------- one FA launch
    def launch(self, shape: str, variant: str, inp: str, timeout_s: float) -> tuple[bytes, float]:
        sh = self.shapes[shape]
        dev = self.dev
        dev.memset8(sh["out"], SENTINEL, sh["out_bytes"], self.stream)
        dev.record(self.ev0, self.stream)
        dev.launch(self.funcs[f"{shape}.{variant}"], sh["grid"], THREADS, sh["params"][inp].array, DYN_SMEM, self.stream)
        dev.record(self.ev1, self.stream)
        dev.wait(self.stream, timeout_s, f"FA {shape}.{variant}.{inp}")   # raises on a fault or a hang
        ms = dev.elapsed_ms(self.ev0, self.ev1)
        return dev.d2h(sh["out"], sh["out_bytes"], self.stream), ms

    def tile_diff(self, shape: str, out: bytes, golden: bytes) -> list[dict]:
        sh = self.shapes[shape]
        h, qb = sh["cfg"]["heads"], sh["qblocks"]
        rows = []
        for t in range(sh["ntiles"]):
            a, b_ = out[t * TILE_BYTES:(t + 1) * TILE_BYTES], golden[t * TILE_BYTES:(t + 1) * TILE_BYTES]
            if a == b_:
                continue
            if a == bytes([SENTINEL]) * TILE_BYTES:
                rows.append({"tile": t, "bhq": [t // (h * qb), (t // qb) % h, t % qb], "sentinel": True})
                continue
            x = struct.unpack(f"<{TILE_BYTES // 2}e", a)
            y = struct.unpack(f"<{TILE_BYTES // 2}e", b_)
            diffs = [(i, xi, yi) for i, (xi, yi) in enumerate(zip(x, y)) if xi != yi and not (xi != xi and yi != yi)]
            rows.append({"tile": t, "bhq": [t // (h * qb), (t // qb) % h, t % qb], "sentinel": False,
                         "halfs_differ": len(diffs), "rows_differ": len({i // DIM for i, _, _ in diffs}),
                         "max_abs_diff": max((abs(xi - yi) for _, xi, yi in diffs if xi == xi and yi == yi), default=None),
                         "nan": sum(1 for _, xi, _ in diffs if xi != xi)})
        return rows

    # -------------------------------------------------------------- bystander
    def setup_stress(self) -> None:
        info, dev, a = self.info, self.dev, self.args
        cap, reserved = info["smem_per_sm"], info["reserved_smem_per_block"]
        fa_need = DYN_SMEM + self.fa_static + reserved
        st_static = dev.func_attr(self.k_stress, cudrv.FUNC_ATTR_SHARED_SIZE_BYTES)
        # As much as still leaves room for one FA CTA, and more than half the SM, so at most one per SM.
        x = (cap - fa_need - reserved - st_static - 1024) // 1024 * 1024
        ok = 2 * (x + reserved + st_static) > cap and x + reserved + st_static + fa_need <= cap
        self.stress_one_per_sm = True
        if a.stress_smem >= 0:   # the fallback: no shared-memory limit; one CTA per SM is then only checked
            # (each bystander warp needs its own 512-B region)
            x, ok, self.stress_one_per_sm = max(a.stress_smem, 512 * a.stress_warps), True, False
        self.stress_threads = 32 * a.stress_warps
        self.stress_smem = x
        st_regs = dev.func_attr(self.k_stress, cudrv.FUNC_ATTR_NUM_REGS)
        regs_needed = self.fa_regs * THREADS + max(st_regs, 24) * self.stress_threads
        self.stress_cfg = {"dyn_smem": x, "threads": self.stress_threads, "regs_per_thread": st_regs,
                           "fa_regs_per_thread": self.fa_regs, "fa_static_smem": self.fa_static,
                           "regs_fa_plus_stress": regs_needed, "regs_per_sm": info["regs_per_sm"],
                           "smem_ok": ok, "stride_bytes": a.stress_stride}
        if not ok:
            raise SystemExit(f"cannot size the bystander: {self.stress_cfg}")
        dev.set_max_dynamic_smem(self.k_stress, x)
        occ = dev.occupancy(self.k_stress, self.stress_threads, x)
        self.stress_cfg["occupancy_alone"] = occ
        if occ != 1 and self.stress_one_per_sm:
            raise SystemExit(f"bystander occupancy {occ} != 1: {self.stress_cfg}")
        n = info["sm_count"]
        self.sb = {"stop": dev.alloc(4), "checkin": dev.alloc(4), "timeouts": dev.alloc(4), "gate": dev.alloc(4),
                   "smid": dev.alloc(4 * n), "times": dev.alloc(16 * n), "rounds": dev.alloc(8 * n * a.stress_warps),
                   "gbuf": dev.alloc(16 * n * self.stress_threads), "stamps": dev.alloc(16)}

    def set_fa_carveout(self, value: int) -> None:
        if value != self.fa_carveout:
            for f in self.funcs.values():
                self.dev.set_func_attr(f, cudrv.FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT, value)
            self.fa_carveout = value

    def stress_start(self, cond: str, timeout_s: float) -> None:
        dev, sb, n = self.dev, self.sb, self.info["sm_count"]
        # Reset on the bystander's own stream and drain it: a legacy-stream memset is not ordered with
        # the non-blocking streams and could land after the CTAs have checked in.
        dev.wait(self.stream, 60.0, "FA stream before the bystander")
        self.set_fa_carveout(self.args.carveout if self.args.carveout >= 0 else CARVEOUT_DEFAULT)
        for k in ("stop", "checkin", "timeouts", "gate"):
            dev.memset32(sb[k], 0, 1, self.side)
        dev.wait(self.side, 10.0, "bystander reset")
        self._sp = cudrv.Params(c_uint32(STRESS_MODES[cond]), c_uint32(self.args.stress_stride), c_uint64(sb["stop"]),
                                c_uint64(sb["checkin"]), c_uint64(sb["gbuf"]), c_uint64(int(timeout_s * 1e9)),
                                c_uint64(sb["rounds"]), c_uint64(sb["smid"]), c_uint64(sb["times"]),
                                c_uint64(sb["timeouts"]))
        dev.launch(self.k_stress, (n,), self.stress_threads, self._sp.array, self.stress_smem, self.side)
        self._gp = cudrv.Params(c_uint64(sb["checkin"]), c_uint32(n), c_uint64(int(10e9)), c_uint64(sb["gate"]))
        dev.launch(self.k_gate, (1,), 32, self._gp.array, 0, self.stream)
        self.stamp(0)

    def probe(self, shape: str, timeout_s: float = 2.0) -> dict:
        """Can one FA launch run while every SM hosts a bystander CTA? The bystander stops on its own
        after timeout_s; if FA could not co-reside it waited for that, and the probe fails."""
        self.stress_start("smem", timeout_s)
        _, ms = self.launch(shape, "none", "general", timeout_s + 30)
        ev = self.stress_stop(timeout_s + 30)
        ev["fa_ms"] = round(ms, 4)
        ev["stress_cfg"] = dict(self.stress_cfg)
        return ev

    def stamp(self, i: int) -> None:
        self._stp = cudrv.Params(c_uint64(self.sb["stamps"] + 8 * i))
        self.dev.launch(self.k_stamp, (1,), 32, self._stp.array, 0, self.stream)

    def stress_stop(self, timeout_s: float) -> dict:
        dev, sb, n = self.dev, self.sb, self.info["sm_count"]
        self.stamp(1)
        dev.memset32(sb["stop"], 1, 1, self.stream)
        dev.wait(self.stream, timeout_s, "stop")
        dev.wait(self.side, timeout_s, "bystander")
        self.set_fa_carveout(CARVEOUT_DEFAULT)
        u32 = lambda p, k: struct.unpack(f"<{k}I", dev.d2h(p, 4 * k))
        u64 = lambda p, k: struct.unpack(f"<{k}Q", dev.d2h(p, 8 * k))
        smids = u32(sb["smid"], n)
        times = u64(sb["times"], 2 * n)
        stamps = u64(sb["stamps"], 2)
        rounds = u64(sb["rounds"], n * self.args.stress_warps)
        starts, ends = times[0::2], times[1::2]
        ev = {"gate_timeouts": u32(sb["gate"], 1)[0], "stress_timeouts": u32(sb["timeouts"], 1)[0],
              "distinct_sms": len(set(smids)), "sm_count": n,
              "covers_batch": all(s <= stamps[0] for s in starts) and all(e >= stamps[1] for e in ends),
              "batch_ns": stamps[1] - stamps[0], "stress_rounds_min": min(rounds),
              "stress_rounds_median": int(statistics.median(rounds))}
        ev["overlap_proven"] = (ev["gate_timeouts"] == 0 and ev["stress_timeouts"] == 0 and ev["distinct_sms"] == n
                                and ev["covers_batch"])
        return ev


def write(out: pathlib.Path, result: dict) -> None:
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out / "result.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--shapes", default="s,l")
    ap.add_argument("--inputs", default="general,vconst,kconst")
    ap.add_argument("--conds", default="quiet,smem,gmem")
    ap.add_argument("--launches", type=int, default=4, help="launches per arm per round (first of each arm discarded)")
    ap.add_argument("--rounds", type=int, default=1000000)
    ap.add_argument("--gate", type=int, default=10)
    ap.add_argument("--sens", type=int, default=32)
    ap.add_argument("--ref-rows", type=int, default=3)
    ap.add_argument("--budget", type=float, default=60.0, help="seconds for the stress rounds")
    ap.add_argument("--stress-warps", type=int, default=4)
    ap.add_argument("--round-plan", default="", help='per shape: "s=general:200;l=general,vconst,kconst:4"')
    ap.add_argument("--stress-stride", type=int, default=128)
    ap.add_argument("--stress-smem", type=int, default=-1, help="bystander dynamic smem; -1 = one CTA per SM")
    ap.add_argument("--carveout", type=int, default=100, help="preferred smem carveout (%%) of FA in the bystander segments and the probe "
                    "(quiet arms keep the default); -1 = default everywhere")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-captures", type=int, default=200)
    args = ap.parse_args()
    args.shapes = args.shapes.split(",")
    args.inputs = args.inputs.split(",")
    args.conds = args.conds.split(",")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    dev = cudrv.Device(0)
    info = dev.info()
    result: dict = {"args": vars(args), "device": info, "status": "running"}
    write(out, result)
    if info["cc"] != [10, 0]:
        result["status"] = f"wrong GPU: cc {info['cc']}"
        write(out, result)
        return 2
    hz = Harness(args, dev, info)
    result["cubin_sha256"] = hz.cubins
    result["bystander"] = hz.stress_cfg
    result["fa_carveout_policy"] = {"quiet arms, gates, reference, sensitivity": "driver default (-1), as TileLang",
                                    "stress arms and probe": args.carveout}
    result["shapes"] = {s: {"cfg": sh["cfg"], "grid": sh["grid"], "ctas": sh["ctas"], "kv_tiles": sh["tiles"],
                            "input_checks": sh["checks"], "setup_s": sh["setup_s"],
                            "handoffs_per_launch": {"K": sh["ctas"] * (sh["tiles"] - 1), "V": sh["ctas"] * (sh["tiles"] - 1)}}
                        for s, sh in hz.shapes.items()}
    captures = (out / "captures.jsonl").open("w")
    n_captures = 0

    def capture(meta: dict, shape: str, data: bytes, tiles: list[dict]) -> None:
        nonlocal n_captures
        for t in tiles:
            if n_captures >= args.max_captures:
                return
            n_captures += 1
            blob = data[t["tile"] * TILE_BYTES:(t["tile"] + 1) * TILE_BYTES]
            captures.write(json.dumps({**meta, **t, "data_b64": base64.b64encode(blob).decode()}) + "\n")

    try:
        # ---------------------------------------------------------- (1) gates
        gates = {}
        for shape, sh in hz.shapes.items():
            per = 2.0 + 0.2 * sh["ctas"] / 148 * sh["tiles"] / 4
            for inp in args.inputs:
                hz.launch(shape, "fenced", inp, per * 20)       # warm-up, discarded
                outs = {v: [hz.launch(shape, v, inp, per * 20) for _ in range(args.gate)] for v in VARIANTS}
                golden = outs["fenced"][0][0]
                sh["golden"][inp] = golden
                hashes = {v: sorted({hashlib.blake2b(o, digest_size=16).hexdigest() for o, _ in outs[v]}) for v in VARIANTS}
                sh["golden_hash"][inp] = hashlib.blake2b(golden, digest_size=16).hexdigest()
                sentinel_left = any(golden[t:t + TILE_BYTES] == bytes([SENTINEL]) * TILE_BYTES
                                    for t in range(0, len(golden), TILE_BYTES))
                g = {"fenced_distinct_hashes": len(hashes["fenced"]), "none_distinct_hashes": len(hashes["none"]),
                     "none_equals_fenced": hashes["none"] == hashes["fenced"] and len(hashes["fenced"]) == 1,
                     "golden_has_sentinel_tile": sentinel_left,
                     "ms": {v: round(statistics.median(ms for _, ms in outs[v]), 4) for v in VARIANTS}}
                g["pass"] = g["fenced_distinct_hashes"] == 1 and g["none_equals_fenced"] and not sentinel_left
                if not g["pass"]:
                    for v in VARIANTS:
                        for i, (o, _) in enumerate(outs[v]):
                            if o != golden:
                                capture({"phase": "gate", "shape": shape, "input": inp, "variant": v, "launch": i},
                                        shape, o, hz.tile_diff(shape, o, golden))
                gates[f"{shape}.{inp}"] = g
        result["gates"] = gates
        write(out, result)

        # ---------------------------------------------------------- (2) reference rows
        refs = {}
        rr = random.Random(args.seed + 1)
        for shape, sh in hz.shapes.items():
            cfg = sh["cfg"]
            h, sq, skv = cfg["heads"], cfg["seq_q"], cfg["seq_kv"]
            for inp in args.inputs:
                kk, vv = sh["inputs"][inp]
                worst = 0.0
                rows = []
                for _ in range(args.ref_rows):
                    head, qi = rr.randrange(h), rr.randrange(sq)
                    qoff = (head * sq + qi) * DIM * 2
                    koff, n = head * skv * DIM * 2, skv * DIM * 2
                    ref = reference_row(bytes(sh["host"]["Q"][qoff:qoff + DIM * 2]), bytes(sh["host"][kk][koff:koff + n]),
                                        bytes(sh["host"][vv][koff:koff + n]), skv)
                    got = struct.unpack(f"<{DIM}e", sh["golden"][inp][qoff:qoff + DIM * 2])
                    err = max(abs(g_ - r) / (1e-3 + 4e-3 * abs(r)) for g_, r in zip(got, ref))
                    worst = max(worst, err)
                    rows.append({"head": head, "q": qi, "max_err_over_tol": round(err, 4),
                                 "ref_rms": round(math.sqrt(sum(r * r for r in ref) / DIM), 5)})
                refs[f"{shape}.{inp}"] = {"rows": rows, "pass": worst <= 1.0,
                                          "tolerance": "|out - ref| <= 1e-3 + 4e-3 |ref| per element"}
        result["reference"] = refs
        write(out, result)

        # ---------------------------------------------------------- (3) sensitivity
        sens = {}
        sr = random.Random(args.seed + 2)
        for shape, sh in hz.shapes.items():
            cfg, tiles = sh["cfg"], sh["tiles"]
            per = 2.0 + 0.2 * sh["ctas"] / 148 * tiles / 4
            for which in ("K", "V"):
                detected, rows = 0, []
                for _ in range(args.sens):
                    head, k, r, c = sr.randrange(cfg["heads"] * cfg["batch"]), sr.randrange(tiles - 1), sr.randrange(BLOCK), sr.randrange(8)
                    base = head * tiles * TILE_BYTES + k * TILE_BYTES + r * DIM * 2 + c * 16
                    orig = bytes(sh["host"][which][base:base + 16])
                    nxt = bytes(sh["host"][which][base + TILE_BYTES:base + TILE_BYTES + 16])
                    dev.h2d(sh["dev"][which] + base, nxt)
                    o, _ = hz.launch(shape, "fenced", "general", per * 20)
                    dev.h2d(sh["dev"][which] + base, orig)
                    diff = hz.tile_diff(shape, o, sh["golden"]["general"]) if o != sh["golden"]["general"] else []
                    hit = bool(diff)
                    detected += hit
                    rows.append({"head": head, "tile": k, "row": r, "chunk": c, "detected": hit,
                                 "tiles_differ": len(diff), "halfs_differ": sum(d.get("halfs_differ", 0) for d in diff)})
                o, _ = hz.launch(shape, "fenced", "general", per * 20)
                sens[f"{shape}.{which}"] = {"detected": detected, "of": args.sens, "restored_ok": o == sh["golden"]["general"],
                                            "min_halfs_differ": min((x["halfs_differ"] for x in rows if x["detected"]), default=0),
                                            "rows": rows}
        result["sensitivity"] = sens
        result["setup_s"] = round(time.time() - t_start, 2)
        write(out, result)
        if not all(g["pass"] for g in gates.values()) or not all(r["pass"] for r in refs.values()):
            result["status"] = "gate failed"
            write(out, result)
            return 3

        # ---------------------------------------------------------- (3b) co-residency probe
        stress_conds = [c for c in args.conds if c != "quiet"]
        if stress_conds:
            # FA holds 240 x 256 registers; if the register file is split per SM sub-partition (4 x 16,384),
            # a 5th bystander warp does not fit beside FA's 2 warps per sub-partition (smoke job 2: 5 warps
            # never co-resided). Ladder: (warps, one CTA per SM by smem), (warps, small smem), (2, one per SM).
            probes = []
            big = args.shapes[-1]
            ladder = [(args.stress_warps, -1), (args.stress_warps, 0), (2, -1)]
            for i_, (w_, smem_) in enumerate(ladder):
                if i_ > 0:
                    args.stress_warps, args.stress_smem = w_, smem_
                    hz.setup_stress()
                ev = hz.probe(big)
                ev["warps"] = w_
                probes.append(ev)
                if ev["overlap_proven"]:
                    break
            result["probes"] = probes
            if not ev["overlap_proven"]:
                args.conds = [c for c in args.conds if c == "quiet"]
                result["stress_dropped"] = "no co-residency: the bystander conditions were not run"
            result["bystander"] = hz.stress_cfg
            write(out, result)

        # ---------------------------------------------------------- (4) stress rounds
        plan = {sh_: (args.inputs, args.launches) for sh_ in args.shapes}
        for item in filter(None, args.round_plan.split(";")):   # e.g. "s=general:200;l=general,vconst,kconst:4"
            sh_, rest = item.split("=")
            ins, n = rest.split(":")
            plan[sh_] = (ins.split(","), int(n))
        result["round_plan"] = {k: {"inputs": v[0], "launches_per_arm_per_round": v[1]} for k, v in plan.items()}
        arms = {}
        for shape in args.shapes:
            for inp in plan[shape][0]:
                for v in VARIANTS:
                    for cond in args.conds:
                        arms[f"{shape}|{inp}|{v}|{cond}"] = {"launches": 0, "discarded": 0, "weak_launches": 0,
                                                            "sentinel_launches": 0, "hashes": {}, "tiles": {}, "ms": [],
                                                            "launch_ids_weak": []}
        segments = []
        order = random.Random(args.seed + 3)
        t_rounds = time.time()
        rnd_i = 0
        while rnd_i < args.rounds and time.time() - t_rounds < args.budget:
            conds = list(args.conds)
            order.shuffle(conds)
            for cond in conds:
                keys = [(s, i, v) for s in args.shapes for i in plan[s][0] for v in VARIANTS]
                order.shuffle(keys)
                est = sum(hz_ms(hz, arms, s, i, v, cond) * plan[s][1] for s, i, v in keys) / 1000
                stress = cond != "quiet"
                timeout_s = 30.0 + 20 * est
                if stress:
                    hz.stress_start(cond, timeout_s)
                for s, i, v in keys:
                    a = arms[f"{s}|{i}|{v}|{cond}"]
                    golden = hz.shapes[s]["golden"][i]
                    per = 5.0 + 0.5 * hz.shapes[s]["ctas"] / 148 * hz.shapes[s]["tiles"] / 4
                    for _ in range(plan[s][1]):
                        o, ms = hz.launch(s, v, i, (timeout_s + per) if stress else per * 10)
                        idx = a["launches"] + a["discarded"]
                        if idx == 0:
                            a["discarded"] += 1
                            continue
                        a["launches"] += 1
                        a["ms"].append(ms)
                        same = o == golden
                        hsh = hz.shapes[s]["golden_hash"][i] if same else hashlib.blake2b(o, digest_size=16).hexdigest()
                        a["hashes"][hsh] = a["hashes"].get(hsh, 0) + 1
                        if not same:
                            diff = hz.tile_diff(s, o, golden)
                            if any(d["sentinel"] for d in diff):
                                a["sentinel_launches"] += 1
                            if any(not d["sentinel"] for d in diff):
                                a["weak_launches"] += 1
                                a["launch_ids_weak"].append(idx)
                            for d in diff:
                                key = "/".join(map(str, d["bhq"]))
                                a["tiles"][key] = a["tiles"].get(key, 0) + 1
                            capture({"phase": "stress", "round": rnd_i, "shape": s, "input": i, "variant": v,
                                     "cond": cond, "launch": idx}, s, o, diff)
                if stress:
                    ev = hz.stress_stop(timeout_s)
                    ev.update({"round": rnd_i, "cond": cond})
                    segments.append(ev)
                result["arms"] = summarize(arms, hz)
                result["segments"] = segments
                result["elapsed_s"] = round(time.time() - t_start, 2)
                write(out, result)
                if time.time() - t_rounds > args.budget:
                    break
            rnd_i += 1
            result["rounds_done"] = rnd_i
            result["arms"] = summarize(arms, hz)
            result["segments"] = segments
            result["elapsed_s"] = round(time.time() - t_start, 2)
            write(out, result)
        invalid = [s for s in segments if not s["overlap_proven"]]
        result["status"] = "ok" if not invalid else f"{len(invalid)} stress segment(s) without proven overlap"
    except cudrv.Hang as e:
        result["status"] = f"hang: {e}"
        write(out, result)
        captures.close()
        os._exit(4)
    except cudrv.CudaError as e:
        result["status"] = f"cuda error: {e}"
        write(out, result)
        captures.close()
        return 5
    result["elapsed_s"] = round(time.time() - t_start, 2)
    write(out, result)
    captures.close()
    print(json.dumps({"status": result["status"], "elapsed_s": result["elapsed_s"],
                      "gates": {k: g["pass"] for k, g in result.get("gates", {}).items()},
                      "weak": {k: a["weak_launches"] for k, a in result.get("arms", {}).items()}}, indent=1))
    return 0


def hz_ms(hz: Harness, arms: dict, s: str, i: str, v: str, cond: str) -> float:
    ms = arms[f"{s}|{i}|{v}|{cond}"]["ms"] or arms.get(f"{s}|{i}|{v}|quiet", {}).get("ms") or []
    return statistics.median(ms) if ms else 5.0


def summarize(arms: dict, hz: Harness) -> dict:
    out = {}
    for key, a in arms.items():
        s, i, v, cond = key.split("|")
        sh = hz.shapes[s]
        per = sh["ctas"] * (sh["tiles"] - 1)
        armed = {"general": 2 * per, "vconst": per, "kconst": per}[i]   # observable K and/or V hand-offs
        out[key] = {"launches": a["launches"], "discarded": a["discarded"], "weak_launches": a["weak_launches"],
                    "sentinel_launches": a["sentinel_launches"], "distinct_hashes": len(a["hashes"]),
                    "golden_hash_count": a["hashes"].get(sh["golden_hash"][i], 0),
                    "differing_tiles": dict(sorted(a["tiles"].items(), key=lambda kv: -kv[1])[:50]),
                    "weak_launch_ids": a["launch_ids_weak"][:50],
                    "ms_median": round(statistics.median(a["ms"]), 4) if a["ms"] else None,
                    "armed_handoffs_per_launch": armed, "armed_handoffs": armed * a["launches"],
                    "fa_carveout": "default" if cond == "quiet" else hz.args.carveout}
    return out


if __name__ == "__main__":
    sys.exit(main())
