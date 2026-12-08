#!/usr/bin/env python3
"""Hardware smoke test of fencecut on the TileLang #2634 sparse-GEMM reproducer (H100, sm_90a).

Stdlib only plus libcuda through ctypes (cudrv.py next to this file). From the bundle's parent:

    python3 tilelang/run.py --out out            # on the GPU worker
    python3 tilelang/run.py --dry --out out      # anywhere with libcuda: everything but the launch

The kernel (corpus/src/tilelang_issue2634.py:sparse, TileLang 0.1.14, M=N=K=256, tiles 128x128x64,
fp16 in, fp32 out) computes, per CTA, C = A @ (B + 3): A is 2:4 sparse (A_sp (256,128) fp16 values
+ E (256,32) uint8 metadata, one 4-bit group index pair per 4 K columns), and every B tile is
incremented by 3 in shared memory with generic stores right before `wgmma.mma_async.sp` reads it
(the async proxy) -- the original PTX has no fence.proxy.async there (TileLang #2634).

Inputs are small integers, so every product and sum is exact in fp32 and the result does not
depend on summation order: the expected C is known exactly. E is 0x44 everywhere (every group of 4
keeps columns 0 and 1), which is valid 2:4 metadata in any metadata layout, so the reference does
not depend on how the kernel distributes E across threads:
    C[m][n] = sum_g A_sp[m][2g] * (B[4g][n] + 3) + A_sp[m][2g+1] * (B[4g+1][n] + 3).
A launch whose wgmma reads a stale (un-incremented) B tile gives C - 3 * (sum of the affected A).

Launch (TileLang's host code, build/hw_demo/tilelang/src/sparse.host.txt):
    main_kernel(A_sp_desc, B_desc, C, E)  grid (2,2,1)  block (256,1,1)  dynamic smem 51200
    A_sp_desc: tiled, FLOAT16, rank 2, dims (128,256), byte stride 256, box (32,128), elem strides 1,
               no interleave, SWIZZLE_64B, L2 256B, no OOB fill
    B_desc:    tiled, FLOAT16, rank 2, dims (256,256), byte stride 512, box (64,64), elem strides 1,
               no interleave, SWIZZLE_128B, L2 256B, no OOB fill

Variants original / relaxed / strict are launched interleaved (rotating order), each `--iters`
times; C is prefilled with a NaN sentinel before every launch. Every output is compared bitwise
with the first `relaxed` output and by value with the exact reference. Writes <out>/tilelang.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cudrv  # noqa: E402

M = N = K = 256
E_FACTOR = 8                       # get_e_factor(float16, uint8): 8 fp16 columns per metadata byte
E_BYTE = 0x44                      # each nibble: idx0=0, idx1=1
SENTINEL = 0x7FC0DEAD              # a quiet NaN that no exact integer result can equal
VARIANTS = ("original", "relaxed", "strict")
KERNEL = "main_kernel"
LAUNCH = {"grid": [2, 2, 1], "block": [256, 1, 1], "dynamic_smem": 51200,
          "params": ["A_sp_desc: CUtensorMap (128 B, __grid_constant__)", "B_desc: CUtensorMap (128 B, __grid_constant__)",
                     "C: float* (256x256 fp32)", "E: uchar* (256x32 uint8)"]}
SWIZZLE_64B = 2
SWIZZLE_128B = 3
L2_256B = 2
FLOAT16 = 6
# (global dims innermost first, byte strides of dims 1.., box dims, swizzle): TileLang's
# __tvm_tensormap_create_tiled(desc, 6, 2, ptr, dims.., strides(with elem size first).., box.., 1, 1, 0, swz, 2, 0)
TMAPS = {"A_sp_desc": ("A_sp", (128, 256), (256,), (32, 128), SWIZZLE_64B),
         "B_desc": ("B", (256, 256), (512,), (64, 64), SWIZZLE_128B)}


def tensor_map_args_doc() -> dict:
    return {name: {"tensor": t, "dtype": "FLOAT16 (6)", "rank": 2, "global_dim": list(d), "global_strides_bytes": list(s),
                   "box_dim": list(b), "element_strides": [1, 1], "interleave": "NONE (0)",
                   "swizzle": {2: "SWIZZLE_64B (2)", 3: "SWIZZLE_128B (3)"}[sw], "l2_promotion": "L2_256B (2)",
                   "oob_fill": "NONE (0)"} for name, (t, d, s, b, sw) in TMAPS.items()}


# ---- inputs and reference

def make_inputs(seed: int = 2634):
    rng = random.Random(seed)
    a_sp = [[rng.randint(-2, 2) for _ in range(K // 2)] for _ in range(M)]
    b = [[rng.randint(-3, 3) for _ in range(N)] for _ in range(K)]
    return a_sp, b


def reference(a_sp, b, plus: int):
    """Exact C (python ints) for the uniform 0x44 metadata: dense column 4g+j (j<2) = A_sp column 2g+j."""
    rows_b = [[v + plus for v in b[k]] for k in range(K)]
    c = []
    for m in range(M):
        acc = [0] * N
        for g in range(K // 4):
            for j in (0, 1):
                a = a_sp[m][2 * g + j]
                if a:
                    row = rows_b[4 * g + j]
                    acc = [x + a * y for x, y in zip(acc, row)]
        c.append(acc)
    return c


def pack_f16(rows) -> bytes:
    flat = [v for r in rows for v in r]
    return struct.pack(f"<{len(flat)}e", *flat)


def pack_f32(rows) -> bytes:
    flat = [v for r in rows for v in r]
    return struct.pack(f"<{len(flat)}f", *flat)


# ---- comparison

def compare(out: bytes, ref_bytes: bytes, ref, stale, limit: int = 8) -> dict:
    """Value comparison with the exact reference (+0 == -0). Mismatch examples carry the
    no-increment value so a stale-B read is recognisable (diff a multiple of 3)."""
    if out == ref_bytes:
        return {"mismatches": 0, "sentinel": 0, "examples": [], "rows": []}
    vals = struct.unpack(f"<{M * N}f", out)
    words = struct.unpack(f"<{M * N}I", out)
    bad, sentinel, examples, rows = 0, 0, [], set()
    for i, v in enumerate(vals):
        m, n = divmod(i, N)
        if words[i] == SENTINEL:
            sentinel += 1
        if v != ref[m][n]:
            bad += 1
            rows.add(m)
            if len(examples) < limit:
                examples.append({"m": m, "n": n, "got": v, "expected": ref[m][n], "no_plus3": stale[m][n],
                                 "diff_over_3": (v - ref[m][n]) / 3.0 if v == v else None})
    return {"mismatches": bad, "sentinel": sentinel, "examples": examples, "rows": sorted(rows)[:32]}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


# ---- driver work

class Bench:
    def __init__(self, dev, cubins: dict, a_bytes, b_bytes, e_bytes):
        self.dev = dev
        self.ptr = {"A_sp": dev.alloc(len(a_bytes)), "B": dev.alloc(len(b_bytes)), "E": dev.alloc(len(e_bytes)),
                    "C": dev.alloc(M * N * 4)}
        dev.h2d(self.ptr["A_sp"], a_bytes)
        dev.h2d(self.ptr["B"], b_bytes)
        dev.h2d(self.ptr["E"], e_bytes)
        self.tmaps, self.encode_error, self.params = {}, None, None
        try:   # the driver refuses tensor maps on pre-Hopper GPUs (CUresult 801)
            for name, (t, dims, strides, box, swz) in TMAPS.items():
                self.tmaps[name] = cudrv.encode_tiled(FLOAT16, self.ptr[t], dims, strides, box, swz, L2_256B)
        except cudrv.CudaError as e:
            self.encode_error = str(e)
        self.c_arg = ctypes.c_uint64(self.ptr["C"])
        self.e_arg = ctypes.c_uint64(self.ptr["E"])
        if self.encode_error is None:
            self.params = cudrv.Params(self.tmaps["A_sp_desc"], self.tmaps["B_desc"], self.c_arg, self.e_arg)
        self.stream = dev.stream()
        self.ev0, self.ev1 = dev.event(), dev.event()
        self.funcs, self.load_errors, self.func_info = {}, {}, {}
        for name, blob in cubins.items():
            try:
                mod = dev.load_module(blob)
                f = dev.function(mod, KERNEL)
                dev.set_max_dynamic_smem(f, LAUNCH["dynamic_smem"])
                self.funcs[name] = f
                self.func_info[name] = {"registers": dev.func_attr(f, cudrv.FUNC_ATTR_NUM_REGS),
                                        "static_smem": dev.func_attr(f, cudrv.FUNC_ATTR_SHARED_SIZE_BYTES),
                                        "occupancy": dev.occupancy(f, LAUNCH["block"][0], LAUNCH["dynamic_smem"])}
            except cudrv.CudaError as e:
                self.load_errors[name] = str(e)

    def launch(self, name: str, timeout_s: float):
        dev = self.dev
        dev.memset32(self.ptr["C"], SENTINEL, M * N, self.stream)
        dev.record(self.ev0, self.stream)
        dev.launch(self.funcs[name], LAUNCH["grid"], LAUNCH["block"][0], self.params.array, LAUNCH["dynamic_smem"],
                   self.stream)
        dev.record(self.ev1, self.stream)
        dev.wait(self.stream, timeout_s, f"{name} launch")
        ms = dev.elapsed_ms(self.ev0, self.ev1)
        return dev.d2h(self.ptr["C"], M * N * 4, self.stream), ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--iters", type=int, default=200, help="launches per variant")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per launch before declaring a hang")
    ap.add_argument("--dry", action="store_true", help="no launch: inputs, reference, tensor maps, module load")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "tilelang.json")
    t_start = time.time()
    result = {"test": "tilelang issue2634 sparse GEMM, fencecut variants", "dry": args.dry, "iters": args.iters,
              "launch": LAUNCH, "tensor_maps": tensor_map_args_doc(), "errors": []}

    def write():
        result["wall_s"] = round(time.time() - t_start, 2)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1)

    # inputs and exact reference (independent of the GPU)
    a_sp, b = make_inputs()
    ref, stale = reference(a_sp, b, 3), reference(a_sp, b, 0)
    ref_bytes = pack_f32(ref)
    a_bytes, b_bytes, e_bytes = pack_f16(a_sp), pack_f16(b), bytes([E_BYTE]) * (M * (K // E_FACTOR))
    sensitive = sum(ref[m][n] != stale[m][n] for m in range(M) for n in range(N))
    result["inputs"] = {"seed": 2634, "A_sp": "randint(-2,2) fp16 (256,128)", "B": "randint(-3,3) fp16 (256,256)",
                        "E": f"0x{E_BYTE:02x} everywhere (256,32)", "sha256": {"A_sp": sha(a_bytes), "B": sha(b_bytes),
                                                                               "E": sha(e_bytes)},
                        "reference_sha256": sha(ref_bytes), "reference_max_abs": max(abs(v) for r in ref for v in r),
                        "elements_where_plus3_matters": sensitive}
    manifest_path = os.path.join(HERE, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {"variants": {}}

    cubins = {}
    for v in VARIANTS:
        path = os.path.join(HERE, "cubin", f"{v}.cubin")
        try:
            blob = open(path, "rb").read()
        except OSError as e:
            result["errors"].append(f"{v}: {e}")
            continue
        want = manifest["variants"].get(v, {}).get("cubin_sha256")
        got = hashlib.sha256(blob).hexdigest()
        if want and want != got:
            result["errors"].append(f"{v}: cubin sha256 {got} != manifest {want}")
        cubins[v] = blob
    result["cubins"] = {v: {"sha256": hashlib.sha256(bl).hexdigest(),
                            "fence_view_async": manifest["variants"].get(v, {}).get("fence_view_async")}
                        for v, bl in cubins.items()}

    try:
        dev = cudrv.Device(0)
        result["device"] = dev.info()
        bench = Bench(dev, cubins, a_bytes, b_bytes, e_bytes)
    except Exception as e:  # no driver, no device, encode failure: report, do not crash
        result["errors"].append(f"setup: {type(e).__name__}: {e}")
        result["summary"] = {"runs": "no", "reason": "setup failed"}
        write()
        print(json.dumps(result["summary"]))
        return 1
    result["tensor_map_encode"] = "ok" if bench.encode_error is None else f"failed: {bench.encode_error}"
    result["module_load_errors"] = bench.load_errors
    result["func_info"] = bench.func_info
    cc = result["device"]["cc"]
    if bench.encode_error is not None and not args.dry:
        result["errors"].append(f"setup: {bench.encode_error}")
        result["summary"] = {"runs": "no", "reason": "cuTensorMapEncodeTiled failed", "device_cc": cc}
        write()
        print(json.dumps(result["summary"]))
        return 1

    if args.dry:
        result["summary"] = {"runs": "dry", "device_cc": cc, "tensor_map_encode": result["tensor_map_encode"],
                             "loaded": sorted(bench.funcs),
                             "load_errors": bench.load_errors,
                             "note": "dry run: inputs, reference, tensor-map encode and module load only"}
        write()
        print(json.dumps(result["summary"], indent=1))
        return 0

    per = {v: {"launches": 0, "ok": 0, "errors": [], "hashes": {}, "ms": [], "vs_first_relaxed_differs": 0,
               "reference_bad_launches": 0, "reference_bad_elements": 0, "sentinel_left": 0, "examples": []}
           for v in VARIANTS}
    first_relaxed = None
    fatal = None
    order = [v for v in VARIANTS if v in bench.funcs]
    for v in VARIANTS:
        if v not in bench.funcs:
            per[v]["errors"].append(bench.load_errors.get(v, "not loaded"))
    pending = []   # outputs seen before the first relaxed output (compared once it exists)
    for it in range(args.iters):
        if fatal:
            break
        rot = order[it % len(order):] + order[:it % len(order)] if order else []
        for v in rot:
            p = per[v]
            p["launches"] += 1
            try:
                out, ms = bench.launch(v, args.timeout)
            except cudrv.Hang as e:
                p["errors"].append(f"iter {it}: HANG {e}")
                fatal = f"{v}: hang at iter {it}"
                break
            except cudrv.CudaError as e:
                p["errors"].append(f"iter {it}: {e}")
                # launch-config errors leave the context usable; a kernel fault (sticky) does not
                if e.code in (700, 701, 702, 713, 714, 715, 716, 717, 718, 719, 720):
                    fatal = f"{v}: {e}"
                    break
                continue
            except Exception as e:
                p["errors"].append(f"iter {it}: {type(e).__name__}: {e}")
                continue
            p["ok"] += 1
            p["ms"].append(ms)
            h = sha(out)
            p["hashes"][h] = p["hashes"].get(h, 0) + 1
            if v == "relaxed" and first_relaxed is None:
                first_relaxed = out
                for pv, pout in pending:
                    if pout != first_relaxed:
                        per[pv]["vs_first_relaxed_differs"] += 1
                pending = []
            elif first_relaxed is None:
                if len(pending) < 8:
                    pending.append((v, out))
            elif out != first_relaxed:
                p["vs_first_relaxed_differs"] += 1
            c = compare(out, ref_bytes, ref, stale)
            if c["mismatches"]:
                p["reference_bad_launches"] += 1
                p["reference_bad_elements"] += c["mismatches"]
                p["sentinel_left"] += c["sentinel"]
                if len(p["examples"]) < 4:
                    p["examples"].append({"iter": it, **c})
    # the kernel only reads its inputs: check they are intact
    try:
        intact = {"A_sp": dev.d2h(bench.ptr["A_sp"], len(a_bytes)) == a_bytes,
                  "B": dev.d2h(bench.ptr["B"], len(b_bytes)) == b_bytes,
                  "E": dev.d2h(bench.ptr["E"], len(e_bytes)) == e_bytes}
    except Exception as e:
        intact = {"error": str(e)}
    result["inputs_intact"] = intact

    for v, p in per.items():
        ms = p.pop("ms")
        p["kernel_ms"] = ({"median": round(statistics.median(ms), 5), "min": round(min(ms), 5), "max": round(max(ms), 5)}
                          if ms else None)
        p["distinct_outputs"] = len(p["hashes"])
        p["errors"] = p["errors"][:10]
    result["variants"] = per
    ran = [v for v in VARIANTS if per[v]["ok"] > 0]
    ref_bad = [v for v in VARIANTS if per[v]["reference_bad_launches"]]
    diff = [v for v in VARIANTS if per[v]["vs_first_relaxed_differs"]]
    errs = [v for v in VARIANTS if per[v]["errors"]]
    result["summary"] = {
        "runs": "yes" if len(ran) == len(VARIANTS) and not errs else ("partial" if ran else "no"),
        "device": result["device"]["name"], "cc": cc,
        "launches_ok": {v: f"{per[v]['ok']}/{per[v]['launches']}" for v in VARIANTS},
        "bitwise_equal_across_variants": bool(first_relaxed is not None and not diff and len(ran) == len(VARIANTS)),
        "differs_from_first_relaxed": {v: per[v]["vs_first_relaxed_differs"] for v in diff},
        "reference_ok": bool(ran and not ref_bad and len(ran) == len(VARIANTS)),
        "fenced_reference_ok": bool(all(per[v]["ok"] for v in ("relaxed", "strict"))
                                    and not any(per[v]["reference_bad_launches"] for v in ("relaxed", "strict"))),
        "fenced_bitwise_equal": bool(first_relaxed is not None and per["strict"]["ok"]
                                     and not any(per[v]["vs_first_relaxed_differs"] for v in ("relaxed", "strict"))),
        "reference_mismatch_variants": {v: f"{per[v]['reference_bad_launches']} launches, "
                                           f"{per[v]['reference_bad_elements']} elements" for v in ref_bad},
        "distinct_outputs": {v: per[v]["distinct_outputs"] for v in VARIANTS},
        "kernel_ms_median": {v: (per[v]["kernel_ms"] or {}).get("median") for v in VARIANTS},
        "inputs_intact": intact,
        "fatal": fatal,
        "note": ("a mismatch in `original` (unfenced) is the #2634 race made visible, not a harness bug; "
                 "a mismatch in `relaxed`/`strict` would be a fencecut or harness problem"),
    }
    write()
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # last resort: never die without a record
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv[:-1] else "out"
        try:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "tilelang.json"), "w") as f:
                json.dump({"summary": {"runs": "no", "reason": "run.py crashed"}, "traceback": tb}, f, indent=1)
        except OSError:
            pass
        sys.exit(2)
