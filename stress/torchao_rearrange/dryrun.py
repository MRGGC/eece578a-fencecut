#!/usr/bin/env python3
"""Local dry run of everything in the torchao #4278 harness that needs no Hopper GPU.

    python3 stress/torchao_rearrange/dryrun.py [--encode]

1. the fast reference (Layout.expected) equals the literal to_blocked reference on small shapes,
   including partial groups (rows past a group end) and both kernels' column counts;
2. the signature classifier on synthetic wrong tiles: a raw-stale tile (whole, and half the words)
   is (i), a k-2 tile is (ii), garbage and an unwritten tile are (iii); simple: words of another
   chunk or of the previous launch are (i), words of the same chunk are (iii);
3. the per-launch host cost at the prereg shapes (fresh input, reference, compare), to choose N;
4. --encode: cuTensorMapEncodeTiled with the pipelined kernel's arguments on the local GPU (host-side
   driver call only; no sm_90a cubin is loaded).
Writes build/stress/torchao_rearrange/dryrun.json.
"""
from __future__ import annotations

import json
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import runner  # noqa: E402
from runner import TILE, Layout, classify_pipelined, classify_simple, to_blocked_reference, words  # noqa: E402


def check_reference() -> list[dict]:
    cases = [
        dict(rows=512, cols=128, offsets=(256, 512), cw=64, cpt=4),
        dict(rows=300, cols=16, offsets=(100, 228, 300), cw=16, cpt=4),
        dict(rows=640, cols=44, offsets=(128, 200, 640), cw=32, cpt=1),
        dict(rows=384, cols=44, offsets=(128, 256, 384), cw=32, cpt=1),
        dict(rows=1100, cols=32, offsets=(1, 513, 1100), cw=32, cpt=4),
    ]
    out = []
    for i, sh in enumerate(cases):
        lay = Layout(**sh)
        inp = random.Random(i).randbytes(sh["rows"] * sh["cols"])
        fast = lay.expected(words(inp)).tobytes()
        slow = to_blocked_reference(sh["rows"], sh["cols"], sh["offsets"], inp)
        ok = fast == slow
        out.append({**sh, "equal": ok, "ops": len(lay.ops)})
        assert ok, sh
    return out


def check_classifier() -> dict:
    res = {}
    sh = dict(rows=1024, cols=128, offsets=(512, 1024), cw=64, cpt=4)
    lay = Layout(**sh)
    inp = random.Random(7).randbytes(sh["rows"] * sh["cols"])
    exp = lay.expected(words(inp))
    expb = exp.tobytes()
    W = lay.W
    # chunk k = 2 of superblock 0 of group 0 is out tile row 2; SF column 5 (col chunk 0, tile 5)
    T = 2 * W + 5
    raw = lay.raw_tile(inp, T)
    assert raw[:64] == inp[(256 + 40) * 128:(256 + 40) * 128 + 64]   # buffer rows 40.. = chunk rows 5*8..
    good = expb[T * TILE:(T + 1) * TILE]
    half = bytes(b for w in range(128) for b in (raw if w % 2 else good)[4 * w:4 * w + 4])
    prev = expb[(T - 2 * W) * TILE:(T - 2 * W + 1) * TILE]
    garbage = random.Random(9).randbytes(TILE)
    cases = {"stale": (raw, "i"), "half stale": (half, "i"), "WAW k-2": (prev, "ii"), "garbage": (garbage, "iii"),
             "unwritten": (bytes([runner.SENTINEL]) * TILE, "iii")}
    for name, (tile, want) in cases.items():
        d = classify_pipelined(lay, T, tile, exp, inp)
        res[f"pipelined {name}"] = {"sig": d["sig"], "want": want, "words": d["words"], "chunk": d["chunk"]}
        assert d["sig"] == want, (name, d)
    # chunk 0 of the second col chunk: raw tile is still (i)
    T0 = 0 * W + 16 + 3
    d = classify_pipelined(lay, T0, lay.raw_tile(inp, T0), exp, inp)
    assert d["sig"] == "i" and d["chunk"] == 0 and d["col_chunk"] == 1, d
    res["pipelined stale chunk 0 col chunk 1"] = {"sig": d["sig"]}
    # simple
    sh = dict(rows=1024, cols=44, offsets=(512, 1024), cw=32, cpt=1)
    lay = Layout(**sh)
    prev_inp = random.Random(10).randbytes(sh["rows"] * sh["cols"])
    inp = random.Random(11).randbytes(sh["rows"] * sh["cols"])
    exp = lay.expected(words(inp))
    expb = exp.tobytes()
    W = lay.W
    T = 3 * W + 2
    other_chunk = expb[(5 * W + 2) * TILE:(5 * W + 3) * TILE]
    prev_launch = lay.expected(words(prev_inp)).tobytes()[T * TILE:(T + 1) * TILE]
    same_chunk = expb[(3 * W + 4) * TILE:(3 * W + 5) * TILE]
    cur, prv = runner.WordIndex(words(inp)), runner.WordIndex(words(prev_inp))
    for name, tile, want in (("other chunk", other_chunk, "i"), ("previous launch", prev_launch, "i"),
                             ("same chunk", same_chunk, "iii"), ("garbage", random.Random(3).randbytes(TILE), "iii")):
        d = classify_simple(lay, T, tile, exp, cur, prv)
        res[f"simple {name}"] = {"sig": d["sig"], "want": want, "words": d["words"]}
        assert d["sig"] == want, (name, d)
    # wrong_tiles finds exactly the edited tiles
    out = bytearray(expb)
    out[T * TILE:(T + 1) * TILE] = other_chunk
    out[0:4] = b"\0\0\0\1" if out[0:4] != b"\0\0\0\1" else b"\0\0\0\2"
    assert runner.wrong_tiles(bytes(out), expb) == [0, T]
    res["wrong_tiles"] = "ok"
    return res


def host_cost(n: int = 10) -> dict:
    res = {}
    for name, sh in runner.SHAPES.items():
        lay = Layout(**sh)
        t0 = time.perf_counter()
        for i in range(n):
            inp = random.Random(i).randbytes(lay.rows * lay.cols)
            exp = lay.expected(words(inp)).tobytes()
            out = bytes(exp)       # stands in for the d2h copy
            assert out == exp
        per = (time.perf_counter() - t0) / n
        # one control-like launch: one wrong tile per chunk, classified
        inp = random.Random(99).randbytes(lay.rows * lay.cols)
        exp_a = lay.expected(words(inp))
        out = bytearray(exp_a.tobytes())
        for ch in lay.chunks:
            for cc in range(lay.W // lay.tiles_per_chunk + (1 if lay.W % lay.tiles_per_chunk else 0)):
                T = ch["R"] * lay.W + cc * lay.tiles_per_chunk
                if name == "pipelined":
                    out[T * TILE:(T + 1) * TILE] = lay.raw_tile(inp, T)
                else:
                    out[T * TILE:(T + 1) * TILE] = bytes(TILE)
        t1 = time.perf_counter()
        eq, tiles, _ = runner.check_launch(name, lay, bytes(out), inp, None, True)
        t_ctl = time.perf_counter() - t1
        sigs = {}
        for d in tiles:
            sigs[d["sig"]] = sigs.get(d["sig"], 0) + 1
        res[name] = {"ops": len(lay.ops), "host_s_per_clean_launch": round(per, 4),
                     "control_like_check_s": round(t_ctl, 3), "control_like_tiles": len(tiles), "sigs": sigs,
                     "written_tiles": lay.written_tiles, "out_bytes": lay.out_bytes}
    return res


def encode_test() -> dict:
    import cudrv
    dev = cudrv.Device(0)
    sh = runner.SHAPES["pipelined"]
    p = dev.alloc(sh["rows"] * sh["cols"])
    try:
        tm = cudrv.encode_tiled(cudrv.TENSOR_MAP_UINT8, p, (sh["cols"], sh["rows"]), (sh["cols"],),
                                (min(sh["cw"], sh["cols"]), 128), cudrv.SWIZZLE_NONE, cudrv.L2_PROMOTION_NONE)
    except cudrv.CudaError as e:   # sm_89 (RTX 4050): CUresult 801, tensor maps need sm_90
        return {"device": dev.info()["name"], "encoded": False, "error": str(e)}
    return {"device": dev.info()["name"], "encoded": True, "first_words": [hex(x) for x in tm.opaque[:2]]}


def simulate(n: int = 40, mode: str = "normal") -> dict:
    """runner.main end to end against a simulated GPU (a fake cudrv that computes the reference and
    corrupts tiles per arm: control = tile 0 of every chunk left raw (pipelined) or zero (simple);
    stripped = one raw-stale tile in every 10th launch; before/after clean). Checks the loop, the
    void checks and result.json, not the kernels."""
    import ctypes
    import hashlib
    import tempfile
    import types
    import cudrv as real

    fake = types.ModuleType("cudrv")
    for name in ("Params", "CudaError", "Hang", "TENSOR_MAP_UINT8", "SWIZZLE_NONE", "L2_PROMOTION_NONE",
                 "FUNC_ATTR_SHARED_SIZE_BYTES", "FUNC_ATTR_NUM_REGS"):
        setattr(fake, name, getattr(real, name))
    fake.encode_tiled = lambda *a: real.aligned(real.TensorMap, 128)
    count = {"n": 0}

    class Dev:
        def __init__(self, ordinal=0):
            self.mem, self.next = {}, 1

        def info(self):
            return {"name": "simulated", "uuid": "GPU-sim"}

        def alloc(self, n):
            self.next += 1
            self.mem[self.next] = bytearray(n)
            return self.next

        def h2d(self, ptr, data):
            self.mem[ptr][:len(data)] = data

        def memset8(self, ptr, byte, n, stream=None):
            self.mem[ptr][:n] = bytes([byte]) * n

        def d2h(self, ptr, n, stream=None):
            return bytes(self.mem[ptr][:n])

        def synchronize(self):
            pass

        def load_module(self, blob):
            return blob.decode()

        def function(self, module, name):
            return (module, name)

        def func_attr(self, f, a):
            return 0

        def occupancy(self, f, block, smem):
            return 1

        def stream(self):
            return None

        def event(self):
            return None

        def record(self, ev, stream):
            pass

        def elapsed_ms(self, a, b):
            return 0.01

        def wait(self, stream, timeout_s, what):
            pass

        def launch(self, func, grid, block, params, smem, stream):
            arm, sym = func
            kname = next(k for k, s in runner.SHAPES.items() if s["symbol"] == sym)
            lay = Layout(**runner.SHAPES[kname])
            vals = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_uint64))[0] for i in range(len(params))]
            d_in, d_out = (vals[0], vals[6]) if kname == "pipelined" else (vals[0], vals[4])
            inp = bytes(self.mem[d_in][:lay.rows * lay.cols])
            out = bytearray(lay.expected(words(inp)).tobytes())
            count["n"] += 1
            bad = []
            if arm == "control" and mode != "control_uncaught":
                bad = [ch["R"] * lay.W + cc * lay.tiles_per_chunk for ch in lay.chunks
                       for cc in range(-(-lay.W // lay.tiles_per_chunk))]
            elif arm == "after" and mode == "after_wrong":
                bad = [lay.chunks[1]["R"] * lay.W + 2]
            elif arm == "stripped" and count["n"] % 10 == 0:
                bad = [lay.chunks[3]["R"] * lay.W + 1]
            for T in bad:
                out[T * TILE:(T + 1) * TILE] = lay.raw_tile(inp, T) if kname == "pipelined" else bytes(TILE)
            self.mem[d_out][:len(out)] = out

    fake.Device = Dev
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "cubin").mkdir()
        files = {}
        for arm in runner.ARMS:
            (tmp / "cubin" / f"{arm}.cubin").write_bytes(arm.encode())
            files[f"build/stress/torchao_rearrange/cubin/{arm}.cubin"] = hashlib.sha256(arm.encode()).hexdigest()
        (tmp / "manifest.json").write_text(json.dumps({"files": files}))
        saved = sys.modules.get("cudrv")
        sys.modules["cudrv"] = fake
        try:
            t0 = time.time()
            rc = runner.main(["--out", str(tmp / "out"), "--n", str(n), "--bundle", str(tmp), "--budget", "300"])
            el = time.time() - t0
        finally:
            sys.modules["cudrv"] = saved
        res = json.loads((tmp / "out" / "result.json").read_text())
        caps = (tmp / "out" / "captures.jsonl").read_text().splitlines()
    if mode != "normal":   # fail fast: void after round 0 of the first kernel, nothing counted
        k0 = res["kernels"]["pipelined"]
        summary = {"rc": rc, "status": res["status"], "elapsed_s": round(el, 2), "rounds_done": k0["rounds_done"],
                   "kernels_started": list(res["kernels"]), "void": res["void"],
                   "launches_counted": {arm: a["launches"] for arm, a in k0["arms"].items()}}
        assert rc == 6 and res["status"].startswith("void") and k0["rounds_done"] == 0, summary
        assert k0.get("failed_fast_after_round_0") and list(res["kernels"]) == ["pipelined"], summary
        assert all(v == 0 for v in summary["launches_counted"].values()), summary
        return summary
    summary = {"rc": rc, "status": res["status"], "elapsed_s": round(el, 2), "captures": len(caps),
               "arms": {k: {arm: {x: a[x] for x in ("launches", "wrong_launches", "wrong_launches_by_sig",
                                                     "wrong_tiles_by_sig", "i_tiles_full", "i_tiles_partial",
                                                     "wrong_tiles_per_launch", "reading", "chunk_of_wrong_tiles")}
                             for arm, a in kr["arms"].items()} for k, kr in res["kernels"].items()},
               "first_launch_after_equal": {k: kr["arms"]["after"]["discarded"]["equal_to_reference"]
                                            for k, kr in res["kernels"].items()},
               "void": {k: kr["void"] for k, kr in res["kernels"].items()}}
    assert rc == 0 and res["status"] == "ok", summary
    for k in res["kernels"]:
        a = res["kernels"][k]["arms"]
        assert a["control"]["wrong_launches"] == a["control"]["launches"] == n
        assert a["before"]["wrong_launches"] == a["after"]["wrong_launches"] == 0
        assert a["stripped"]["wrong_launches"] > 0
    assert summary["arms"]["pipelined"]["stripped"]["wrong_tiles_by_sig"]["i"] > 0
    pc = summary["arms"]["pipelined"]["control"]
    assert pc["wrong_tiles_per_launch"] == {"512": n} and pc["i_tiles_full"] == 512 * min(n, 50), pc
    st = res["kernels"]["pipelined"]["arms"]["stripped"]["wrong_tiles"]
    assert st and all(len(e) == 5 and e[4] > 0 for e in st), st[:3]
    assert res["void"] == {"pipelined": [], "simple": []}, res["void"]
    return summary


def main() -> int:
    report = {"reference": check_reference()}
    print("reference: fast == literal to_blocked on", len(report["reference"]), "shapes")
    report["classifier"] = check_classifier()
    print("classifier:", json.dumps(report["classifier"]))
    report["host_cost"] = host_cost()
    print("host cost:", json.dumps(report["host_cost"], indent=1))
    report["simulate"] = simulate()
    print("simulated runner:", json.dumps(report["simulate"]))
    for mode in ("after_wrong", "control_uncaught"):
        report[f"simulate_{mode}"] = simulate(40, mode)
        print(f"simulated fail fast ({mode}):", json.dumps(report[f"simulate_{mode}"]))
    if "--encode" in sys.argv:
        report["encode"] = encode_test()
        print("encode:", report["encode"])
    out = ROOT / "build" / "stress" / "torchao_rearrange" / "dryrun.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
