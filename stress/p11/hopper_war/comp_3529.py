#!/usr/bin/env python3
"""J1 component: TileLang #3529's reproducer (exp_sum, 0.1.15 codegen) as an existence control. Stdlib + cudrv.

    python3 comp_3529.py --cubins i3529 --budget-s 10 --out out/i3529.json [--smoke] [--seed 0]

Arms (cubins built by build3529.py, gated by sass3529.py):
  none     fast math as generated: LDS of the X/R stage pending at the consumer's release (the WAR window);
  fenced   the same PTX with fence.proxy.async.shared::cta before that release (all consumer threads);
  precise  no fast math: the issue reports it clean (0 stage loads pending in our SASS).
Inputs follow the issue's script (torch replaced by the stdlib, the seed is ours): X ~ N(0, 1) * 20 (float32),
R ~ U(0.5, 1.5) rounded to bf16 (round to nearest even), arg = X * R / 11.313708498984761 in double,
M = column max of arg cast to float32, reference P[b, c] = sum over the 256 rows of CTA b of exp(arg - M[c]) in
double. An output is wrong when |P - ref| > 1e-3 + 1e-3 |ref| (the issue's rule; NaN counts as wrong).
Each launch: P prefilled with NaN, launch (grid (1, 64), block 256, 37888 B dynamic shared memory, as
TileLang's host code), polled wait with a wall timeout, read back, compare.
Controls (before the loop): `golden` = one fenced launch, 0 wrong expected; `inject` = one element of X in
device memory changed so that its exp term moves by ~1 (reference unchanged), one fenced launch, exactly
the output (CTA, column) of that element must be wrong; X restored.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import struct
import sys
import time
from array import array
from ctypes import c_uint64

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cudrv as cu  # noqa: E402

N, C, ROWS = 16384, 32, 256
CTAS = N // ROWS
SCALE = 11.313708498984761
GRID, BLOCK, SMEM = (1, CTAS, 1), 256, 37888
NAN32 = 0x7FC00000
ARMS = ("none", "fenced", "precise")
LAUNCH_WALL_S = 5.0


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_bits(x: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def bf16_val(h: int) -> float:
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def make_inputs(seed: int):
    rng = random.Random(seed)
    x = array("f", (rng.gauss(0.0, 1.0) * 20.0 for _ in range(N * C)))  # array('f') rounds to float32
    rbits = array("H", (bf16_bits(rng.random() + 0.5) for _ in range(N * C)))
    rv = [bf16_val(h) for h in rbits]
    arg = [x[i] * rv[i] / SCALE for i in range(N * C)]
    m = array("f", (max(arg[r * C + c] for r in range(N)) for c in range(C)))
    md = [float(v) for v in m]
    ref = [0.0] * (CTAS * C)
    for b in range(CTAS):
        for c in range(C):
            ref[b * C + c] = math.fsum(math.exp(arg[(b * ROWS + j) * C + c] - md[c]) for j in range(ROWS))
    return x, rbits, rv, arg, m, md, ref


def compare(p: array, ref: list) -> dict:
    wrong, max_err, cells = 0, 0.0, []
    for k, (v, r) in enumerate(zip(p, ref)):
        err = abs(v - r)
        if not err <= 1e-3 + 1e-3 * abs(r):  # NaN is wrong
            wrong += 1
            if len(cells) < 8:
                cells.append({"cta": k // C, "col": k % C, "got": v if v == v else "nan", "ref": r})
        if err == err:
            max_err = max(max_err, err)
    nan = sum(1 for v in p if v != v)
    return {"wrong": wrong, "nan": nan, "max_abs_err": max_err, "sample": cells}


def write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubins", required=True, help="directory with none/fenced/precise.cubin")
    ap.add_argument("--budget-s", type=float, default=10)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="build inputs and reference, check the controls' logic; no GPU")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    res = {"component": "i3529", "phase": "smoke" if a.smoke else "main", "status": "running", "seed": a.seed,
           "shape": {"N": N, "C": C, "ctas": CTAS, "grid": GRID, "block": BLOCK, "dyn_smem": SMEM},
           "tolerance": "abs 1e-3 + rel 1e-3"}
    write_json(out, res)
    x, rbits, rv, arg, m, md, ref = make_inputs(a.seed)
    res["inputs_s"] = round(time.monotonic() - t0, 2)
    # the inject control: an element whose exp term is tiny; set X so that its arg equals M[c] (term -> 1)
    rng = random.Random(a.seed + 1)
    while True:
        e = rng.randrange(N * C)
        if arg[e] - md[e % C] < -8:
            break
    c_inj, b_inj = e % C, (e // C) // ROWS
    x_inj = f32(md[c_inj] * SCALE / rv[e])
    term_new = math.exp(f32(x_inj) * rv[e] / SCALE - md[c_inj])
    res["inject_plan"] = {"element": e, "cta": b_inj, "col": c_inj, "x_old": x[e], "x_new": x_inj,
                          "term_old": math.exp(arg[e] - md[c_inj]), "term_new": term_new}
    if a.dry:
        p = array("f", ref)
        ok_clean = compare(p, ref)["wrong"] == 0
        p[b_inj * C + c_inj] = f32(ref[b_inj * C + c_inj] + term_new - math.exp(arg[e] - md[c_inj]))
        r = compare(p, ref)
        res.update(status="dry", dry={"clean_ok": ok_clean, "inject_wrong": r["wrong"], "inject_cells": r["sample"]},
                   elapsed_s=round(time.monotonic() - t0, 2))
        write_json(out, res)
        return 0 if ok_clean and r["wrong"] == 1 else 4
    dev = cu.Device(0)
    info = dev.info()
    res["gpu"] = info
    if tuple(info["cc"]) != (9, 0):
        res.update(status="skipped", reason=f"needs sm_90a, device cc {info['cc']}")
        write_json(out, res)
        return 0
    cub = pathlib.Path(a.cubins)
    funcs = {}
    for arm in ARMS:
        mod = dev.load_module((cub / f"{arm}.cubin").read_bytes())
        f = dev.function(mod, "exp_sum_kernel")
        dev.set_max_dynamic_smem(f, SMEM)
        funcs[arm] = f
    res["regs"] = {arm: dev.func_attr(f, cu.FUNC_ATTR_NUM_REGS) for arm, f in funcs.items()}
    dX, dR, dM, dP = dev.alloc(N * C * 4), dev.alloc(N * C * 2), dev.alloc(C * 4), dev.alloc(CTAS * C * 4)
    dev.h2d(dX, x.tobytes())
    dev.h2d(dR, rbits.tobytes())
    dev.h2d(dM, m.tobytes())
    dev.sync()
    s = dev.stream()
    args = cu.Params(c_uint64(dM), c_uint64(dP), c_uint64(dR), c_uint64(dX))  # exp_sum_kernel(M, P, R, X)

    def launch(arm: str) -> dict:
        dev.memset32(dP, NAN32, CTAS * C, s)
        dev.launch(funcs[arm], GRID, BLOCK, args.array, SMEM, s)
        dev.wait(s, LAUNCH_WALL_S, f"i3529/{arm}")
        p = array("f")
        p.frombytes(dev.d2h(dP, CTAS * C * 4))
        return compare(p, ref)

    try:
        gold = launch("fenced")
        dev.h2d(dX + 4 * e, struct.pack("<f", x_inj))
        dev.sync()
        inj = launch("fenced")
        dev.h2d(dX + 4 * e, struct.pack("<f", x[e]))
        dev.sync()
        inj_ok = inj["wrong"] == 1 and inj["sample"][0]["cta"] == b_inj and inj["sample"][0]["col"] == c_inj
        res["controls"] = {"golden": gold, "golden_ok": gold["wrong"] == 0, "inject": inj, "inject_caught": inj_ok,
                           "ok": gold["wrong"] == 0 and inj_ok}
        stats = {arm: {"launches": 0, "bad_launches": 0, "wrong_outputs": 0, "nan_outputs": 0, "max_abs_err": 0.0,
                       "wrong_per_launch": [], "sample": None} for arm in ARMS}
        res["arms"] = stats
        rounds = 0
        while True:
            order = list(ARMS) if rounds % 2 == 0 else list(ARMS)[::-1]
            for arm in order:
                r = launch(arm)
                st = stats[arm]
                st["launches"] += 1
                st["wrong_outputs"] += r["wrong"]
                st["nan_outputs"] += r["nan"]
                st["max_abs_err"] = max(st["max_abs_err"], r["max_abs_err"])
                if len(st["wrong_per_launch"]) < 200:
                    st["wrong_per_launch"].append(r["wrong"])
                if r["wrong"]:
                    st["bad_launches"] += 1
                    st["sample"] = st["sample"] or r["sample"]
            rounds += 1
            res["rounds"] = rounds
            res["elapsed_s"] = round(time.monotonic() - t0, 2)
            if rounds % 20 == 0 or a.smoke:
                write_json(out, res)
            if a.smoke or time.monotonic() - t0 > a.budget_s:
                break
    except cu.Hang as h:
        res.update(status="hang", error=str(h), elapsed_s=round(time.monotonic() - t0, 2))
        write_json(out, res)
        os._exit(5)
    ok = res["controls"]["ok"]
    res.update(status="ok" if ok else "control_failed", elapsed_s=round(time.monotonic() - t0, 2))
    write_json(out, res)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
