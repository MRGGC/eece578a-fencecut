#!/usr/bin/env python3
"""P6, TileLang part: fencecut's repair variants of TileLang kernels against the original, bitwise.

Stdlib only plus libcuda through ctypes (cudrv.py next to this file). Run from anywhere:

    python3 run.py --out OUT          # on the GPU worker: writes OUT/tilelang.json
    python3 run.py --out OUT --dry    # anywhere: everything but the launch (file check, inputs,
                                      # reference, argument packing, tensor-map encode and module
                                      # load are tried and their errors recorded)

Files: part.json (sha256 of every file, checked first), manifest.json (the kernels of this GPU and
their variants: cubin, fences added, SASS FENCE.VIEW.ASYNC count), cubin/<kernel>.<variant>.cubin.

Protocol, per kernel. The shape is compiled into a TileLang kernel, so each kernel runs at its
corpus shape only, over several seeds of random inputs. Per seed: upload the inputs, compute a
stdlib reference for a few output rows, then `rounds` rounds of launches; round r launches
original, original, then the other variants in an order rotated by r. Before every launch the
output is prefilled with 0xFF bytes (NaN in fp16 and fp32). Every output is compared bitwise with
the seed's first original output (the golden), and the first output of each variant in a seed is
checked against the reference rows. After the seed the inputs are read back (integrity). A
self-test checks that the goldens of different seeds differ, so the bitwise compare is not vacuous.

Exit status: 0 when the run finished, whatever the outputs (see "ok" in tilelang.json); 2 on a
harness error (a file hash, the driver, the GPU model, a module load or a tensor-map encode).

P7 (personal/p7-plan.md, Part 3; parts built by hw/p7/build.py). manifest.json may name the part
("name": the result is OUT/<name>.json), and set "seeds", "rounds" and "budget_s". A variant whose
record has a "profile" ({"map", "map_sha256", "file", "arch", "suite", "name_arch", "symbol"}) is an
instrumented cubin: its module is kept, the counter array (cuModuleGetGlobal_v2) is zeroed before
and read after each of its launches, and one profile JSON (fencecut/profkeys.py schema; profjson.py
next to this file) is written to OUT/p7-profiles/<suite>/<name_arch>/<gpu>.<shape>.json, with
tiles = the CTAs of the grid and the P6 protocol (bitwise vs the original, reference rows) as its
behaviour gate. Round 2 ships placed variants as plain variants (the P6 protocol, unchanged).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import statistics
import struct
import sys
import time
import traceback
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cudrv  # noqa: E402

SENTINEL_BYTE = 0xFF
SWIZZLE_128B = 3
L2_256B = 2
FLOAT16 = 6
ELEM = {"f16": 2, "f32": 4}


def _fa(batch, heads, seq, dim, box, grid, block, smem, causal, seeds, rounds, ref_rows):
    n = batch * heads * seq * dim
    strides = (dim * 2, seq * dim * 2, heads * seq * dim * 2)
    tm = lambda t: (t, (dim, seq, heads, batch), strides, box, SWIZZLE_128B)
    return {"kind": "attention", "batch": batch, "heads": heads, "seq": seq, "dim": dim, "causal": causal,
            "tensors": {"Q": ("f16", n, "normal"), "K": ("f16", n, "normal"), "V": ("f16", n, "normal"),
                        "Output": ("f16", n, "out")},
            "tmaps": {"Q_desc": tm("Q"), "K_desc": tm("K"), "V_desc": tm("V")},
            "params": ["K_desc", "Output", "Q_desc", "V_desc"], "output": "Output",
            "grid": grid, "block": block, "smem": smem, "seeds": seeds, "rounds": rounds, "ref_rows": ref_rows}


# Launch specs, from TileLang's host code (build.py checks them against the host dumps).
# tmaps: name -> (tensor, global dims innermost first, byte strides of dims 1.., box, swizzle);
# all FLOAT16, element strides 1, no interleave, L2 256B, no OOB fill.
SPECS = {
    "fa_fwd.sm_100a": _fa(1, 1, 256, 64, (64, 64, 1, 1), (4, 1, 1), 256, 24576, False, 4, 8, 8),
    "fa_fwd.sm_90a": _fa(1, 1, 256, 64, (64, 64, 1, 1), (4, 1, 1), 256, 24576, False, 4, 8, 8),
    "fa_fwd_perf.sm_100a": _fa(1, 32, 4096, 128, (64, 128, 1, 1), (32, 32, 1), 384, 163840, False, 3, 3, 2),
    "fa_fwd_causal.sm_100a": _fa(1, 32, 4096, 128, (64, 128, 1, 1), (32, 32, 1), 384, 163840, True, 3, 3, 2),
    "issue2634_dense.sm_90a": {
        "kind": "gemm_plus3", "M": 256, "N": 256, "K": 256,
        "tensors": {"A": ("f16", 256 * 256, "int:-2:2"), "B": ("f16", 256 * 256, "int:-3:3"),
                    "C": ("f32", 256 * 256, "out")},
        "tmaps": {"A_desc": ("A", (256, 256), (512,), (64, 128), SWIZZLE_128B),
                  "B_desc": ("B", (256, 256), (512,), (64, 64), SWIZZLE_128B)},
        "params": ["A_desc", "B_desc", "C"], "output": "C",
        "grid": (2, 2, 1), "block": 256, "smem": 65536, "seeds": 4, "rounds": 8, "ref_rows": 16},
}
SEED_BASE = 6000


# ------------------------------------------------------------------ files

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(base: str) -> list[str]:
    """Problems with the part's files against part.json (empty = all present and intact)."""
    try:
        with open(os.path.join(base, "part.json")) as f:
            part = json.load(f)
    except (OSError, ValueError) as e:
        return [f"part.json: {e}"]
    bad = []
    for relpath, want in sorted(part.get("files", {}).items()):
        path = os.path.join(base, relpath)
        if not os.path.isfile(path):
            bad.append(f"{relpath}: missing")
            continue
        got = sha256_file(path)
        if got != want:
            bad.append(f"{relpath}: sha256 {got} != {want}")
    if not part.get("files"):
        bad.append("part.json lists no files")
    return bad


# ------------------------------------------------------------------ inputs

def _hi_table() -> bytes:
    """High byte of fp16(Phi^-1((b + 0.5) / 256)): with a uniform random high byte and a uniform
    low byte, values are N(0,1)-scale (|x| < 2.9). From stress/tilelang_fa/runner.py."""
    nd = NormalDist()
    return bytes(struct.pack("<e", nd.inv_cdf((b + 0.5) / 256))[1] for b in range(256))


HI = _hi_table()


def gen_tensor(kind: str, dtype: str, n: int, rnd: random.Random) -> bytes:
    if kind == "normal":
        assert dtype == "f16"
        buf = bytearray(2 * n)
        buf[0::2] = rnd.randbytes(n)
        buf[1::2] = rnd.randbytes(n).translate(HI)
        return bytes(buf)
    if kind.startswith("int:"):
        lo, hi = (int(x) for x in kind.split(":")[1:])
        vals = [rnd.randint(lo, hi) for _ in range(n)]
        return struct.pack(f"<{n}{'e' if dtype == 'f16' else 'f'}", *vals)
    raise ValueError(kind)


def make_inputs(spec: dict, seed: int) -> dict:
    """{tensor: bytes} for the input tensors (seeded; tensors in spec order)."""
    rnd = random.Random(seed)
    return {name: gen_tensor(kind, dtype, n, rnd) for name, (dtype, n, kind) in spec["tensors"].items() if kind != "out"}


def output_bytes(spec: dict) -> int:
    dtype, n, _ = spec["tensors"][spec["output"]]
    return ELEM[dtype] * n


# ------------------------------------------------------------------ reference rows

def _attention_row(spec, inputs, b, h, q):
    dim, seq = spec["dim"], spec["seq"]
    base = ((b * spec["heads"] + h) * seq)
    qv = struct.unpack_from(f"<{dim}e", inputs["Q"], (base + q) * dim * 2)
    n_kv = q + 1 if spec["causal"] else seq
    kv = struct.unpack_from(f"<{n_kv * dim}e", inputs["K"], base * dim * 2)
    vv = struct.unpack_from(f"<{n_kv * dim}e", inputs["V"], base * dim * 2)
    scale = (1.0 / dim) ** 0.5 * 1.44269504
    s = [sum(a * c for a, c in zip(qv, kv[j * dim:(j + 1) * dim])) * scale for j in range(n_kv)]
    m = max(s)
    p = [2.0 ** (x - m) for x in s]
    z = sum(p)
    return [sum(p[j] * vv[j * dim + d] for j in range(n_kv)) / z for d in range(dim)]


def _gemm_row(spec, inputs, m, b):
    """Row m of C = A (B + 3), exactly (small integers); b = B unpacked."""
    K, N = spec["K"], spec["N"]
    a = struct.unpack_from(f"<{K}e", inputs["A"], m * K * 2)
    acc = [0.0] * N
    for k in range(K):
        if a[k]:
            row = b[k * N:(k + 1) * N]
            acc = [x + a[k] * (y + 3) for x, y in zip(acc, row)]
    return acc


def reference_rows(spec: dict, inputs: dict, seed: int) -> list[dict]:
    """A few output rows computed on the host: [{"offset": element offset, "values": [...]}]."""
    rnd = random.Random(seed + 1)
    rows = []
    b = struct.unpack(f"<{spec['K'] * spec['N']}e", inputs["B"]) if spec["kind"] == "gemm_plus3" else None
    for _ in range(spec["ref_rows"]):
        if spec["kind"] == "attention":
            b, h, q = rnd.randrange(spec["batch"]), rnd.randrange(spec["heads"]), rnd.randrange(spec["seq"])
            vals = _attention_row(spec, inputs, b, h, q)
            rows.append({"where": [b, h, q], "offset": ((b * spec["heads"] + h) * spec["seq"] + q) * spec["dim"],
                         "values": vals})
        else:
            m = rnd.randrange(spec["M"])
            rows.append({"where": [m], "offset": m * spec["N"], "values": _gemm_row(spec, inputs, m, b)})
    return rows


def ref_error(spec: dict, out: bytes, rows: list[dict]) -> float:
    """Max over the reference rows of |out - ref| / tol; attention: tol = 1e-3 + 4e-3 |ref| per
    element (fp16 output, as stress/tilelang_fa); gemm_plus3: the result is exact (small integers),
    tol = 1e-6, so any difference gives a large value. NaN in the output gives inf."""
    dtype = spec["tensors"][spec["output"]][0]
    fmt, size = ("e", 2) if dtype == "f16" else ("f", 4)
    worst = 0.0
    for r in rows:
        n = len(r["values"])
        got = struct.unpack_from(f"<{n}{fmt}", out, r["offset"] * size)
        for g, ref in zip(got, r["values"]):
            if g != g:
                return float("inf")
            tol = 1e-3 + 4e-3 * abs(ref) if spec["kind"] == "attention" else 1e-6
            worst = max(worst, abs(g - ref) / tol)
    return worst


# ------------------------------------------------------------------ launch plumbing

def pack_params(spec: dict, ptrs: dict, tmaps: dict) -> list:
    """The kernel's parameters in order, as ctypes objects: a CUtensorMap (128 B, by value) for
    each *_desc parameter, a c_uint64 device pointer for each tensor."""
    vals = []
    for p in spec["params"]:
        if p in spec["tmaps"]:
            vals.append(tmaps[p])
        elif p in spec["tensors"]:
            vals.append(ctypes.c_uint64(ptrs[p]))
        else:
            raise KeyError(f"parameter {p} is neither a tensor map nor a tensor")
    return vals


def launch_order(variants: list[str], r: int) -> list[str]:
    """Round r: the original twice, then the other variants rotated by r."""
    others = [v for v in variants if v != "original"]
    k = r % len(others) if others else 0
    return ["original", "original"] + others[k:] + others[:k]


def sentinel_elements(out: bytes, dtype: str) -> int:
    """Output elements still holding the prefill (all bytes 0xFF). Fast path: a finite fp16/fp32
    value never has a 0xFF high byte, so without two 0xFF bytes in a row there is none."""
    size = ELEM[dtype]
    if out.find(bytes([SENTINEL_BYTE]) * 2) < 0:
        return 0
    ones = (1 << (8 * size)) - 1
    return sum(1 for x in memoryview(out).cast("H" if size == 2 else "I") if x == ones)


def diff_summary(out: bytes, golden: bytes, dtype: str, chunk: int = 4096, limit: int = 8) -> dict:
    """Where a launch's output differs from the golden: differing elements (counted in the first
    `limit` differing chunks of `chunk` bytes), differing chunks in all, first examples."""
    size = ELEM[dtype]
    fmt = "e" if dtype == "f16" else "f"
    chunks, elems, examples = 0, 0, []
    for c in range(0, len(out), chunk):
        a, b = out[c:c + chunk], golden[c:c + chunk]
        if a == b:
            continue
        chunks += 1
        if chunks > limit:
            continue
        for i in range(0, len(a), size):
            if a[i:i + size] != b[i:i + size]:
                elems += 1
                if len(examples) < limit:
                    examples.append({"element": (c + i) // size, "got": struct.unpack(f"<{fmt}", a[i:i + size])[0],
                                     "golden": struct.unpack(f"<{fmt}", b[i:i + size])[0]})
    return {"differing_chunks": chunks, "differing_elements_in_first_chunks": elems, "examples": examples}


class Tally:
    """Per (variant, seed) bookkeeping of one kernel."""

    def __init__(self, kernel: str, variants: list[str], modes: dict):
        self.kernel, self.variants, self.modes = kernel, variants, modes
        self.c = {}

    def cell(self, variant: str, seed: int) -> dict:
        key = (variant, seed)
        if key not in self.c:
            self.c[key] = {"launches": 0, "bitwise_equal": 0, "mismatches": 0, "hashes": {}, "ms": [],
                           "ref_max_err_over_tol": None, "sentinel_elements": 0, "errors": [], "examples": []}
        return self.c[key]

    def record(self, variant: str, seed: int, digest: str, equal: bool, ms: float, detail: dict | None = None) -> None:
        c = self.cell(variant, seed)
        c["launches"] += 1
        c["bitwise_equal"] += bool(equal)
        c["mismatches"] += (not equal)
        c["hashes"][digest] = c["hashes"].get(digest, 0) + 1
        c["ms"].append(ms)
        if detail is not None and len(c["examples"]) < 3:
            c["examples"].append(detail)

    def error(self, variant: str, seed: int, msg: str) -> None:
        c = self.cell(variant, seed)
        c["launches"] += 1
        c["errors"].append(msg)

    def cases(self) -> list[dict]:
        out = []
        for (v, seed), c in sorted(self.c.items(), key=lambda kv: (self.variants.index(kv[0][0]), kv[0][1])):
            ms = c["ms"]
            out.append({"kernel": self.kernel, "variant": v, "modes": self.modes.get(v, []), "seed": seed,
                        "launches": c["launches"], "bitwise_equal": c["bitwise_equal"], "mismatches": c["mismatches"],
                        "errors": c["errors"][:5], "distinct_outputs": len(c["hashes"]),
                        "ref_max_err_over_tol": c["ref_max_err_over_tol"], "sentinel_elements": c["sentinel_elements"],
                        "ms": ({"median": round(statistics.median(ms), 5), "min": round(min(ms), 5),
                                "max": round(max(ms), 5)} if ms else None),
                        "examples": c["examples"]})
        return out

    def distinct_per_variant(self) -> dict:
        """Distinct outputs per variant over all seeds (equals the number of seeds when every
        launch of a seed gives one output)."""
        out = {}
        for (v, _), c in self.c.items():
            out.setdefault(v, set()).update(c["hashes"])
        return {v: len(s) for v, s in out.items()}

    def all_equal(self) -> bool:
        return bool(self.c) and all(c["mismatches"] == 0 and not c["errors"] and c["launches"] > 0
                                    for c in self.c.values())


# ------------------------------------------------------------------ one kernel

class Kernel:
    """Device buffers, tensor maps and loaded variants of one kernel."""

    def __init__(self, dev, name: str, spec: dict, entry: dict, dry: bool):
        self.dev, self.name, self.spec, self.entry = dev, name, spec, entry
        self.ptrs = {t: dev.alloc(ELEM[dt] * n) for t, (dt, n, _) in spec["tensors"].items()}
        self.out_dtype = spec["tensors"][spec["output"]][0]
        self.out_bytes = output_bytes(spec)
        self.tmaps, self.encode_error = {}, None
        try:   # the driver refuses tensor maps on pre-Hopper GPUs
            for tm, (t, dims, strides, box, swz) in spec["tmaps"].items():
                self.tmaps[tm] = cudrv.encode_tiled(FLOAT16, self.ptrs[t], dims, strides, box, swz, L2_256B)
        except cudrv.CudaError as e:
            self.encode_error = str(e)
            if dry:   # placeholders, so that the argument packing is still exercised
                self.tmaps = {tm: cudrv.aligned(cudrv.TensorMap, 128) for tm in spec["tmaps"]}
        self.params = cudrv.Params(*pack_params(spec, self.ptrs, self.tmaps)) if self.tmaps else None
        self.funcs, self.load_errors, self.func_info = {}, {}, {}
        self.modules, self.counters, self.last_counts = {}, {}, {}   # P7: counter arrays of profile variants
        for v, rec in entry["variants"].items():
            try:
                with open(os.path.join(HERE, rec["cubin"]), "rb") as f:
                    blob = f.read()
                mod = dev.load_module(blob)
                self.modules[v] = mod     # kept: the counter array is looked up in the module
                f_ = dev.function(mod, "main_kernel")
                dev.set_max_dynamic_smem(f_, spec["smem"])
                if rec.get("profile"):
                    self.counters[v] = dev.module_global(mod, rec["profile"].get("symbol", "__fencecut_prof"))
                self.funcs[v] = f_
                self.func_info[v] = {"registers": dev.func_attr(f_, cudrv.FUNC_ATTR_NUM_REGS),
                                     "static_smem": dev.func_attr(f_, cudrv.FUNC_ATTR_SHARED_SIZE_BYTES),
                                     "occupancy": dev.occupancy(f_, spec["block"], spec["smem"])}
            except cudrv.CudaError as e:
                self.load_errors[v] = (f"{rec['cubin']}: {e} (the cubin is for cc {entry['cc']}; the device is "
                                       f"cc {dev.attr(cudrv.ATTR_CC_MAJOR)}.{dev.attr(cudrv.ATTR_CC_MINOR)})")
        self.stream = dev.stream()
        self.ev0, self.ev1 = dev.event(), dev.event()

    def upload(self, inputs: dict) -> None:
        for t, data in inputs.items():
            self.dev.h2d(self.ptrs[t], data)

    def launch(self, variant: str, timeout_s: float):
        dev, s = self.dev, self.spec
        out = self.ptrs[s["output"]]
        dev.memset8(out, SENTINEL_BYTE, self.out_bytes, self.stream)
        cnt = self.counters.get(variant)
        if cnt is not None:      # P7: zero the counters before the launch
            dev.memset8(cnt[0], 0, cnt[1], self.stream)
        dev.record(self.ev0, self.stream)
        dev.launch(self.funcs[variant], s["grid"], s["block"], self.params.array, s["smem"], self.stream)
        dev.record(self.ev1, self.stream)
        dev.wait(self.stream, timeout_s, f"{self.name}.{variant}")
        ms = dev.elapsed_ms(self.ev0, self.ev1)
        if cnt is not None:      # and read them after it
            raw = dev.d2h(cnt[0], cnt[1], self.stream)
            self.last_counts[variant] = list(struct.unpack(f"<{cnt[1] // 8}Q", raw))
        return dev.d2h(out, self.out_bytes, self.stream), ms

    def take_counts(self, variant: str):
        """The counters read after the last launch of `variant` (None if it has no counter array)."""
        return self.last_counts.pop(variant, None)

    def intact(self, inputs: dict) -> bool:
        return all(self.dev.d2h(self.ptrs[t], len(d)) == d for t, d in inputs.items())


class Fatal(Exception):
    pass


FAULTS = (700, 701, 702, 713, 714, 715, 716, 717, 718, 719, 720)


def run_kernel(k: Kernel, args, deadline: float) -> dict:
    spec, name = k.spec, k.name
    variants = list(k.entry["variants"])
    modes = {v: rec.get("modes", []) for v, rec in k.entry["variants"].items()}
    tally = Tally(name, variants, modes)
    k.tally = tally   # the caller reports the cases even after a fatal error
    seeds = [SEED_BASE + i for i in range(args.seeds or spec["seeds"])]
    rounds = args.rounds or spec["rounds"]
    res = {"seeds": seeds, "rounds_per_seed": rounds, "variants": variants, "golden_sha256": {}, "intact": {},
           "reference": {}, "original_deterministic": True, "truncated": False, "fatal": None}
    counts: dict = {}     # P7: variant -> [{"seed", "round", "counts", "bitwise_equal"}] in launch order
    res["counts"] = counts
    take = getattr(k, "take_counts", None)
    timeout = args.timeout
    for seed in seeds:
        if time.time() > deadline:
            res["truncated"] = True
            break
        t0 = time.time()
        inputs = make_inputs(spec, seed)
        rows = reference_rows(spec, inputs, seed)
        res["reference"][str(seed)] = {"rows": [r["where"] for r in rows], "seconds": round(time.time() - t0, 2)}
        k.upload(inputs)
        golden, checked = None, set()
        for r in range(rounds):
            if time.time() > deadline:
                res["truncated"] = True
                break
            for v in launch_order(variants, r):
                try:
                    out, ms = k.launch(v, timeout)
                except cudrv.Hang as e:
                    tally.error(v, seed, f"HANG: {e}")
                    raise Fatal(f"{name}.{v} seed {seed}: hang")
                except cudrv.CudaError as e:
                    tally.error(v, seed, str(e))
                    if e.code in FAULTS:
                        raise Fatal(f"{name}.{v} seed {seed}: {e}")
                    continue
                if golden is None:
                    if v != "original":   # both original launches of round 0 failed
                        tally.error(v, seed, "no golden output (the original's launches failed)")
                        continue
                    golden = out
                    res["golden_sha256"][str(seed)] = hashlib.sha256(out).hexdigest()
                    tally.cell(v, seed)["sentinel_elements"] = sentinel_elements(out, k.out_dtype)
                equal = out == golden
                digest = res["golden_sha256"][str(seed)] if equal else hashlib.sha256(out).hexdigest()
                detail = None if equal else {"round": r, **diff_summary(out, golden, k.out_dtype)}
                if not equal and v == "original":
                    res["original_deterministic"] = False
                tally.record(v, seed, digest, equal, ms, detail)
                c = take(v) if take is not None else None
                if c is not None:
                    counts.setdefault(v, []).append({"seed": seed, "round": r, "counts": c, "bitwise_equal": equal})
                if v not in checked:
                    checked.add(v)
                    tally.cell(v, seed)["ref_max_err_over_tol"] = round(ref_error(spec, out, rows), 4)
        res["intact"][str(seed)] = k.intact(inputs)
    goldens = list(res["golden_sha256"].values())
    res["self_test_seeds_differ"] = len(goldens) >= 2 and len(set(goldens)) == len(goldens)
    res["distinct_outputs"] = tally.distinct_per_variant()
    res["cases"] = tally.cases()
    ref_ok = all(c["ref_max_err_over_tol"] is not None and c["ref_max_err_over_tol"] <= 1.0 for c in res["cases"])
    res["reference_ok"] = ref_ok
    res["no_sentinel_left"] = all(c["sentinel_elements"] == 0 for c in res["cases"])
    res["all_bitwise_equal"] = tally.all_equal()
    res["inputs_intact"] = bool(res["intact"]) and all(res["intact"].values())
    res["ok"] = bool(res["all_bitwise_equal"] and res["self_test_seeds_differ"] and ref_ok and res["inputs_intact"]
                     and res["no_sentinel_left"] and not res["truncated"]
                     and len(res["golden_sha256"]) == len(seeds))
    return res


# ------------------------------------------------------------------ P7 profiles

def part_name() -> str:
    """The result name: manifest.json's "name" (P7 parts), else "tilelang" (the P6 parts)."""
    try:
        with open(os.path.join(HERE, "manifest.json")) as f:
            return str(json.load(f).get("name") or "tilelang")
    except (OSError, ValueError):
        return "tilelang"


def shape_of(spec: dict) -> tuple[str, dict]:
    """(name, args) of the one shape compiled into a kernel; args also hold the launch."""
    launch = {"grid": list(spec["grid"]), "block": spec["block"], "smem": spec["smem"]}
    if spec["kind"] == "attention":
        name = f"b{spec['batch']}h{spec['heads']}s{spec['seq']}d{spec['dim']}" + ("_causal" if spec["causal"] else "")
        return name, {k: spec[k] for k in ("batch", "heads", "seq", "dim", "causal")} | launch
    return f"{spec['M']}x{spec['N']}x{spec['K']}", {k: spec[k] for k in ("M", "N", "K")} | launch


def ctas(spec: dict) -> int:
    n = 1
    for g in spec["grid"]:
        n *= g
    return n


def dry_profile_problems(manifest: dict, names: list[str]) -> list[str]:
    """Problems with the profile variants' maps: present, with the manifest's sha256, counters within
    capacity (--dry self-test; the real run checks the same before writing a profile)."""
    bad = []
    for n in names:
        for v, rec in manifest["kernels"][n]["variants"].items():
            prof = rec.get("profile")
            if not prof:
                continue
            path = os.path.join(HERE, prof["map"])
            if not os.path.isfile(path):
                bad.append(f"{n}.{v}: {prof['map']} missing")
                continue
            with open(path, "rb") as f:
                data = f.read()
            if hashlib.sha256(data).hexdigest() != prof["map_sha256"]:
                bad.append(f"{n}.{v}: {prof['map']} sha256 differs from the manifest")
            try:
                m = json.loads(data)
                if max((c["i"] for c in m["counters"]), default=-1) >= m["capacity"]:
                    bad.append(f"{n}.{v}: more counters than slots")
                if m["file"] != prof["file"]:
                    bad.append(f"{n}.{v}: map file {m['file']} != manifest {prof['file']}")
            except (ValueError, KeyError, TypeError) as e:
                bad.append(f"{n}.{v}: {prof['map']} unreadable ({e!r})")
    return bad


def write_profiles(k, res: dict, counts: dict, info: dict, manifest: dict, out_dir: str) -> list[dict]:
    """One profile JSON per profile variant of kernel k (P7). Its launches are every launch of that
    variant over the seeds and rounds (each zeroed before, read after); counts = the first, varying
    = the slots that differed. The behaviour gate (check.ok) is the P6 protocol's: every launch
    bitwise equal to the seed's original output, the reference rows within tolerance, no sentinel
    left, the original deterministic, the inputs intact, not truncated."""
    import profjson
    out = []
    name, args = shape_of(k.spec)
    for v, rec in k.entry["variants"].items():
        prof = rec.get("profile")
        if not prof:
            continue
        launches = counts.get(v, [])
        cases = [c for c in res.get("cases", []) if c["variant"] == v]
        item = {"variant": v, "launches": len(launches), "ok": False}
        if not launches:
            item["error"] = "no launch of the profile variant was read"
            out.append(item)
            continue
        errs = [c["ref_max_err_over_tol"] for c in cases if c["ref_max_err_over_tol"] is not None]
        check = {"ok": bool(cases) and all(c["mismatches"] == 0 and not c["errors"] for c in cases)
                 and all(x["bitwise_equal"] for x in launches) and bool(errs) and max(errs) <= 1.0
                 and all(c["sentinel_elements"] == 0 for c in cases) and res.get("original_deterministic", False)
                 and res.get("inputs_intact", False) and not res.get("truncated", True),
                 "kind": "bitwise equal to the original's output (per seed) + reference rows",
                 "bitwise_equal_launches": sum(x["bitwise_equal"] for x in launches),
                 "ref_max_err_over_tol": max(errs) if errs else None,
                 "seeds": sorted({x["seed"] for x in launches}),
                 "original_deterministic": res.get("original_deterministic"),
                 "inputs_intact": res.get("inputs_intact"), "truncated": res.get("truncated")}
        r = profjson.record(map_sha256=prof["map_sha256"], file=prof["file"], arch=prof["arch"], gpu=info["name"],
                            gpu_uuid=info["uuid"], shape_name=name, shape_args=args, tiles=ctas(k.spec),
                            launches=[x["counts"] for x in launches], check=check,
                            harness={"runner": "hw/tilelang/run.py", "kernel": k.name, "variant": v,
                                     "launch_order": [[x["seed"], x["round"]] for x in launches]})
        m = profjson.load_map(os.path.join(HERE, prof["map"]))
        problems = profjson.validate(r, capacity=m["capacity"], counters=m["counters"])
        if m["sha256"] != prof["map_sha256"]:
            problems.append("the shipped MAP.json does not match the manifest's map_sha256")
        rel = profjson.rel_path(prof.get("suite", "tilelang"), prof["name_arch"], manifest["gpu"], name)
        profjson.write(out_dir, rel, r)
        item.update(path=rel, varying=r["varying"], problems=problems, check_ok=check["ok"],
                    ok=check["ok"] and not problems)
        out.append(item)
    return out


# ------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--dry", action="store_true", help="everything but the launches")
    ap.add_argument("--kernels", default="", help="comma-separated subset of manifest.json's kernels")
    ap.add_argument("--seeds", type=int, default=0, help="seeds per kernel (0 = the spec's)")
    ap.add_argument("--rounds", type=int, default=0, help="rounds per seed (0 = the spec's)")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per launch before declaring a hang")
    ap.add_argument("--budget", type=float, default=0.0,
                    help="seconds for the whole run; later seeds are skipped (0 = manifest.json's budget_s, else 75)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pname = part_name()
    out_path = os.path.join(args.out, f"{pname}.json")
    t_start = time.time()
    result = {"part": pname, "dry": args.dry, "ok": False, "cases": [], "gpu_uuid": None, "errors": [],
              "kernels": {}}

    def write():
        result["wall_s"] = round(time.time() - t_start, 2)
        with open(out_path + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(out_path + ".tmp", out_path)

    def harness_error(msg: str) -> int:
        result["errors"].append(msg)
        result["harness_error"] = msg
        write()
        print(json.dumps({"ok": False, "harness_error": msg}))
        return 2

    bad = verify_files(HERE)
    result["files_ok"] = not bad
    if bad:
        return harness_error(f"file check failed: {bad[:5]}")
    with open(os.path.join(HERE, "manifest.json")) as f:
        manifest = json.load(f)
    deadline = t_start + (args.budget or manifest.get("budget_s") or 75.0)
    args.seeds = args.seeds or manifest.get("seeds", 0)     # P7 parts set seeds and rounds in the manifest
    args.rounds = args.rounds or manifest.get("rounds", 0)
    names = [n for n in manifest["kernels"] if not args.kernels or n in args.kernels.split(",")]
    result["gpu"] = manifest.get("gpu")
    try:
        dev = cudrv.Device(0)
        info = dev.info()
    except Exception as e:
        return harness_error(f"driver: {type(e).__name__}: {e}")
    result["device"] = info
    result["gpu_uuid"] = info["uuid"]
    if info["cc"] != manifest["cc"] and not args.dry:
        return harness_error(f"wrong GPU: {info['name']} cc {info['cc']}, the part needs cc {manifest['cc']}")
    write()

    kernels = {}
    for name in names:
        try:
            kernels[name] = Kernel(dev, name, SPECS[name], manifest["kernels"][name], args.dry)
        except cudrv.CudaError as e:
            return harness_error(f"{name}: setup: {e}")
        k = kernels[name]
        result["kernels"][name] = {"tensor_map_encode": "ok" if k.encode_error is None else f"failed: {k.encode_error}",
                                   "module_load_errors": k.load_errors, "func_info": k.func_info,
                                   "params": [f"{p}: {'CUtensorMap 128 B' if p in SPECS[name]['tmaps'] else 'u64 pointer'}"
                                              for p in SPECS[name]["params"]],
                                   "variants": {v: {kk: r.get(kk) for kk in ("modes", "fences_added", "cost",
                                                                              "fence_view_async")}
                                                for v, r in manifest["kernels"][name]["variants"].items()}}

    if args.dry:
        for name in names:   # inputs and reference of the first seed, timed
            t0 = time.time()
            spec = SPECS[name]
            inputs = make_inputs(spec, SEED_BASE)
            rows = reference_rows(spec, inputs, SEED_BASE)
            result["kernels"][name]["dry"] = {"input_bytes": {t: len(d) for t, d in inputs.items()},
                                              "reference_rows": len(rows), "seconds": round(time.time() - t0, 2),
                                              "params_packed": kernels[name].params is not None}
        result["summary"] = {"runs": "dry", "device": info["name"], "cc": info["cc"],
                             "loaded": {n: sorted(k.funcs) for n, k in kernels.items()},
                             "load_errors": {n: k.load_errors for n, k in kernels.items() if k.load_errors},
                             "encode_errors": {n: k.encode_error for n, k in kernels.items() if k.encode_error}}
        problems = dry_profile_problems(manifest, names)   # P7: the shipped maps match the manifest
        result["summary"]["profile_problems"] = problems
        result["ok"] = not problems and result["files_ok"]   # the self-test: files and maps (no launch)
        write()
        print(json.dumps(result["summary"], indent=1))
        return 0

    for name, k in kernels.items():
        if k.encode_error:
            return harness_error(f"{name}: cuTensorMapEncodeTiled failed: {k.encode_error}")
        if k.load_errors:
            return harness_error(f"{name}: module load failed: {k.load_errors}")

    fatal = None
    for name, k in kernels.items():
        t0 = time.time()
        try:
            res = run_kernel(k, args, deadline)
        except Fatal as e:
            fatal = str(e)
            result["kernels"][name]["fatal"] = fatal
            if getattr(k, "tally", None) is not None:
                result["cases"] += k.tally.cases()
            result["ok"] = False
            result["fatal"] = fatal
            write()
            print(json.dumps({"ok": False, "fatal": fatal}))
            sys.stdout.flush()
            os._exit(0)   # a hung or faulted context cannot be used again; the record is written
        res["seconds"] = round(time.time() - t0, 2)
        counts = res.pop("counts", {})
        if counts or any(r.get("profile") for r in k.entry["variants"].values()):
            res["profiles"] = write_profiles(k, res, counts, info, manifest, args.out)
            result.setdefault("profiles", []).extend(p["path"] for p in res["profiles"] if p.get("path"))
        result["cases"] += res.pop("cases")
        result["kernels"][name].update(res)
        write()
    result["ok"] = bool(kernels) and all(result["kernels"][n].get("ok") for n in kernels)
    if any(result["kernels"][n].get("profiles") is not None for n in kernels):
        result["profiles_ok"] = all(p["ok"] for n in kernels for p in result["kernels"][n].get("profiles") or [])
        result["ok"] = result["ok"] and result["profiles_ok"]
    result["summary"] = {n: {kk: result["kernels"][n].get(kk) for kk in
                             ("ok", "all_bitwise_equal", "self_test_seeds_differ", "reference_ok", "inputs_intact",
                              "original_deterministic", "no_sentinel_left", "truncated", "distinct_outputs", "seconds")}
                         for n in kernels}
    write()
    print(json.dumps({"ok": result["ok"], "gpu_uuid": result["gpu_uuid"], "summary": result["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:   # last resort: never die without a record
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv[:-1] else "out"
        try:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, f"{part_name()}.json"), "w") as f:
                json.dump({"part": "tilelang", "ok": False, "cases": [], "gpu_uuid": None,
                           "harness_error": "run.py crashed", "traceback": tb}, f, indent=1)
        except OSError:
            pass
        sys.exit(2)
