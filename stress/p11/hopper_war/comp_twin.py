#!/usr/bin/env python3
"""J1 component: the war_ldsm twin (war_ldsm.cu) on one condition, arms interleaved. Stdlib + cudrv.

    python3 comp_twin.py --cubin cubin/war_ldsm.cubin --timing tight|rotary --nld 4,8 --arms none,fenced \
        --cond quiet|W|X [--traffic-cubin cubin/traffic.cubin] --budget-s 20 --out out/twin_tight_W.json \
        [--smoke] [--prod-delay C] [--seed S]

Geometry (fixed per timing; README "Twin"):
  tight   cw = 1 consumer warp, 1 producer lane, S = 2 stages, 4 CTAs per SM, 1024 iterations,
          source period 6 (L2-hot, as CPSC 521's war under W); prod_delay 0.
  rotary  cw = 8 consumer warps, 4 producer warps, S = 3 stages, 1 CTA per SM, 64 iterations, every source
          tile unique (period = iterations: HBM, as rotary); prod_delay from --prod-delay (manifest).
Conditions: quiet (no stress warps); W (7 stress warps, CPSC 521 stress mode 1, lane stride 128 B: the frozen
gate_B / confirm_B2 war values); X (no stress warps; the 8-register shared-traffic kernel of traffic.cu runs
on a second stream, one 4-warp CTA per SM, and overlap is checked per launch).

Per launch: counters reset, launch, a polled wait with a wall timeout (a hang ends the process with exit 5 after
writing what it has), counters read. A launch is `bad` when any register differed from its iteration's
pattern; bad registers are classed `stale` (= the reload's pattern, iteration i + S) or `other`. Valid only when
every consumer warp finished (done_warps) and no wait timed out.
Controls, before the loop (each NLD): `inject` k times: one 16-byte chunk of a source tile in global memory is
overwritten with the pattern of the tile that reloads its slot, one launch of the `fenced` arm (quiet), and the
counters must show exactly the predicted number of bad registers, all classed stale; the chunk is restored.
Then one clean `fenced` launch (golden: 0 bad).
The output JSON is rewritten atomically after every round.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import struct
import sys
import time
from ctypes import c_uint, c_uint64

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cudrv as cu  # noqa: E402

COUNTERS = ("bad_regs", "stale_regs", "other_regs", "bad_tiles", "timeouts", "anomalies", "done_warps", "_")
MAX_ANOM, ANOM_WORDS = 32, 8
GEOMETRY = {
    "tight": dict(cw=1, pw=1, stages=2, ctas_per_sm=4, iters=1024, period=6),
    "rotary": dict(cw=8, pw=4, stages=3, ctas_per_sm=1, iters=64, period=64),
}
W = dict(sw=7, stress_mode=1, stress_arg=128)
TIMEOUT_NS = 200_000_000
LAUNCH_WALL_S = 5.0
X_DUR_US = 3000
X_WARPS = 4


def bf16_int(v: int) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0] >> 16


def pattern(g: int, r: int, c: int) -> int:
    return bf16_int(1 + ((g * 37 + 5 * r + 3 * c) & 127))


class Params:
    """twin::Params as the C struct: 3 pointers (24 B), 8 x u32 (32 B), u64 timeout_ns at offset 56; 64 B."""
    FMT = "<3Q8IQ"

    @staticmethod
    def pack(counters, anomalies, stamps, iters, stages, period, cw, sw, mode, arg, delay, timeout_ns) -> bytes:
        return struct.pack(Params.FMT, counters, anomalies, stamps, iters, stages, period, cw, sw, mode, arg, delay,
                           timeout_ns)


def write_json(path: pathlib.Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


assert struct.calcsize(Params.FMT) == 64


class Twin:
    def __init__(self, dev: cu.Device, module, timing: str, nld: int, cond: str, prod_delay: int, sms: int):
        self.dev, self.timing, self.nld, self.cond = dev, timing, nld, cond
        g = dict(GEOMETRY[timing])
        g.update(sw=0, stress_mode=0, stress_arg=0)
        if cond == "W":
            g.update(W)
        self.g = g
        self.d = 16 * nld
        self.tile_bytes = 16 * self.d * 2
        self.ctas = sms * g["ctas_per_sm"]
        self.block = 32 * (g["cw"] + g["pw"] + g["sw"])
        self.dyn = g["stages"] * g["cw"] * self.tile_bytes + g["sw"] * 512 + 1024
        self.prod_delay = prod_delay if timing == "rotary" else 0
        self.tiles = self.ctas * g["period"] * g["cw"]
        self.x = dev.alloc(self.tiles * self.tile_bytes)
        self.stream = dev.stream()
        self.funcs, self.occupancy, self.regs = {}, {}, {}
        if module is not None:  # None: --dry (no sm_90a device): geometry, buffers and the tensor map only
            self.funcs = {arm: dev.function(module, f"war_ldsm_{timing}_{arm}_{nld}") for arm in ("none", "fenced")}
            for arm, f in self.funcs.items():
                dev.set_max_dynamic_smem(f, self.dyn)
                self.occupancy[arm] = dev.occupancy(f, self.block, self.dyn)
                self.regs[arm] = dev.func_attr(f, cu.FUNC_ATTR_NUM_REGS)
            fill = dev.function(module, "war_ldsm_fill")
            args = cu.Params(c_uint64(self.x), c_uint(self.tiles), c_uint(self.d))
            dev.launch(fill, (1024,), 256, args.array, 0, self.stream)
            dev.wait(self.stream, 30.0, "fill")
        tm = ([64, self.tiles * 16, self.d // 64], [self.d * 2, 128], [64, 16, self.d // 64])
        self.tmap_errors = cu.check_tiled(2, self.x, *tm, cu.SWIZZLE_128B)
        if module is None:  # --dry: the driver encodes only with an sm_90+ device present
            self.tmap = cu.TensorMap()
        else:
            self.tmap = cu.encode_tiled(cu.TENSOR_MAP_BFLOAT16, self.x, *tm, cu.SWIZZLE_128B, cu.L2_PROMOTION_NONE)
        self.counters = dev.alloc(32)
        self.anom = dev.alloc(MAX_ANOM * ANOM_WORDS * 4)
        self.stamps = dev.alloc(self.ctas * 32)
        self.e0, self.e1 = dev.event(), dev.event()
        self.handoffs = self.ctas * g["cw"] * (g["iters"] - g["stages"])

    def src_tile(self, cta: int, i: int, w: int) -> int:
        g = self.g
        return (cta * g["period"] + i % g["period"]) * g["cw"] + w

    def launch(self, arm: str, traffic=None) -> dict:
        dev, g = self.dev, self.g
        dev.memset8(self.counters, 0, 32, self.stream)
        dev.memset8(self.stamps, 0, self.ctas * 32, self.stream)
        p = Params.pack(self.counters, self.anom, self.stamps, g["iters"], g["stages"], g["period"], g["cw"], g["sw"],
                        g["stress_mode"], g["stress_arg"], self.prod_delay, TIMEOUT_NS)
        pbuf = (c_uint * (len(p) // 4)).from_buffer_copy(p)
        args = cu.Params(self.tmap, pbuf)
        xinfo = traffic.start() if traffic else None
        dev.record(self.e0, self.stream)
        dev.launch(self.funcs[arm], (self.ctas,), self.block, args.array, self.dyn, self.stream)
        dev.record(self.e1, self.stream)
        dev.wait(self.stream, LAUNCH_WALL_S, f"{self.timing}/{arm}/{self.nld}")
        if traffic:
            xinfo.update(traffic.after())
        ms = dev.elapsed_ms(self.e0, self.e1)
        c = struct.unpack("<8I", dev.d2h(self.counters, 32))
        rec = dict(zip(COUNTERS[:7], c[:7]))
        rec["ms"] = round(ms, 4)
        rec["valid"] = rec["timeouts"] == 0 and rec["done_warps"] == self.ctas * g["cw"]
        if rec["anomalies"]:
            raw = struct.unpack(f"<{MAX_ANOM * ANOM_WORDS}I", dev.d2h(self.anom, MAX_ANOM * ANOM_WORDS * 4))
            n = min(rec["anomalies"], 8)
            rec["anomaly_samples"] = [dict(zip(("cta", "iter", "warp", "lane", "reg", "got", "want", "next"),
                                               raw[k * ANOM_WORDS:(k + 1) * ANOM_WORDS])) for k in range(n)]
        if traffic:
            st = struct.unpack(f"<{self.ctas * 4}Q", dev.d2h(self.stamps, self.ctas * 32))
            sms = {st[4 * k + 2] for k in range(self.ctas)}
            xinfo["twin_distinct_sms"] = len(sms)
            xinfo["overlapped"] = (xinfo["all_started"] and xinfo["traffic_busy_after"] and
                                   ms < 0.5 * X_DUR_US / 1000 and len(sms) == self.ctas)
            rec["x"] = xinfo
            rec["valid"] = rec["valid"] and xinfo["overlapped"]
        return rec

    def inject(self, rng: random.Random, dry: bool = False) -> dict:
        """Overwrite one 16-byte chunk (8 bf16) of a source tile with the reload's pattern, run fenced, restore."""
        g = self.g
        cta, w = rng.randrange(self.ctas), rng.randrange(g["cw"])
        j = rng.randrange(min(g["period"], g["iters"] - g["stages"]))  # a period slot whose reload exists
        r, chunk = rng.randrange(16), rng.randrange(self.d // 8)
        gsrc = self.src_tile(cta, j, w)
        hits = [i for i in range(g["iters"]) if i % g["period"] == j]
        nexts = {self.src_tile(cta, i + g["stages"], w) for i in hits}
        # the reload tile must be the same for every iteration that reads this source tile, else skip
        if len(nexts) != 1:
            return {"skipped": True}
        gn = nexts.pop()
        cols = range(chunk * 8, chunk * 8 + 8)
        off = (gsrc * 16 + r) * self.d * 2 + chunk * 16
        want = 4 * len(hits)  # 8 bf16 = 4 registers (one per lane of a quad) per iteration that reads the tile
        plan = dict(cta=cta, warp=w, period_slot=j, row=r, chunk=chunk, src_tile=gsrc, reload_tile=gn,
                    predicted_bad_regs=want)
        if dry:
            return plan | {"dry": True}
        old = self.dev.d2h(self.x + off, 16)
        new = struct.pack("<8H", *[pattern(gn, r, c) for c in cols])
        self.dev.h2d(self.x + off, new)
        self.dev.sync()
        rec = self.launch("fenced")
        self.dev.h2d(self.x + off, old)
        self.dev.sync()
        rec.update(plan, caught=rec["bad_regs"] == want and rec["stale_regs"] == want and rec["other_regs"] == 0)
        return rec


class Traffic:
    """Condition X: traffic_s of traffic.cubin on a second stream, one X_WARPS-warp CTA per SM."""

    def __init__(self, dev: cu.Device, cubin: bytes, sms: int):
        self.dev, self.sms = dev, sms
        self.mod = dev.load_module(cubin)
        self.f = dev.function(self.mod, "traffic_s")
        self.regs = dev.func_attr(self.f, cu.FUNC_ATTR_NUM_REGS)
        dev.set_func_attr(self.f, cu.FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT, 100)
        self.h, self.d = dev.host_mapped(sms)
        self.s = dev.stream()

    def start(self) -> dict:
        import ctypes
        ctypes.memset(self.h, 0, self.sms)
        args = cu.Params(c_uint(X_DUR_US * 1000), c_uint64(self.d))
        self.dev.launch(self.f, (self.sms,), 32 * X_WARPS, args.array, 0, self.s)
        flags = (ctypes.c_ubyte * self.sms).from_address(self.h)
        t0 = time.monotonic()
        while sum(1 for b in flags if b) < self.sms:
            if time.monotonic() - t0 > LAUNCH_WALL_S:
                raise cu.Hang("traffic start")
        return {"all_started": True}

    def after(self) -> dict:
        busy = cu.fn("cuStreamQuery")(self.s) == cu.NOT_READY
        self.dev.wait(self.s, LAUNCH_WALL_S, "traffic")
        return {"traffic_busy_after": busy}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--traffic-cubin")
    ap.add_argument("--timing", choices=GEOMETRY, required=True)
    ap.add_argument("--nld", default="4,8")
    ap.add_argument("--arms", default="none,fenced")
    ap.add_argument("--cond", choices=("quiet", "W", "X"), required=True)
    ap.add_argument("--budget-s", type=float, default=20)
    ap.add_argument("--max-launches", type=int, default=100000, help="per arm and NLD")
    ap.add_argument("--inject", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="one round, controls included")
    ap.add_argument("--prod-delay", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="no sm_90a device: geometry, buffers, tensor maps, params")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    res = {"component": "twin", "timing": a.timing, "cond": a.cond, "phase": "smoke" if a.smoke else "main",
           "status": "running", "seed": a.seed, "geometry": GEOMETRY[a.timing], "stress": W if a.cond == "W" else None}
    write_json(out, res)
    if a.cond == "X" and a.timing != "rotary":
        ap.error("condition X needs --timing rotary (one twin CTA per SM, checked against the traffic CTAs)")
    dev = cu.Device(0)
    info = dev.info()
    res["gpu"] = info
    if tuple(info["cc"]) != (9, 0) and not a.dry:
        res.update(status="skipped", reason=f"needs sm_90a, device cc {info['cc']}")
        write_json(out, res)
        return 0
    sms = info["sm_count"] if not a.dry else 132  # --dry: H100 SXM's geometry
    module = None if a.dry else dev.load_module(pathlib.Path(a.cubin).read_bytes())
    traffic = None
    if a.cond == "X" and not a.dry:
        traffic = Traffic(dev, pathlib.Path(a.traffic_cubin).read_bytes(), sms)
        res["traffic"] = {"regs": traffic.regs, "warps": X_WARPS, "dur_us": X_DUR_US}
    rng = random.Random(a.seed)
    arms = a.arms.split(",")
    twins = {}
    res["nld"] = {}
    try:
        for nld in map(int, a.nld.split(",")):
            t = Twin(dev, module, a.timing, nld, a.cond, a.prod_delay, sms)
            twins[nld] = t
            e = res["nld"][str(nld)] = {
                "d": t.d, "ctas": t.ctas, "block": t.block, "dyn_smem": t.dyn, "regs": t.regs,
                "occupancy": t.occupancy, "geometry": t.g, "prod_delay": t.prod_delay,
                "handoffs_per_launch": t.handoffs, "controls": {"inject": [], "golden": None},
                "arms": {arm: {"launches": 0, "bad_launches": 0, "invalid_launches": 0, "bad_regs": 0, "stale_regs": 0,
                               "other_regs": 0, "bad_tiles": 0, "timeouts": 0, "ms": [], "bad_detail": [],
                               "x_overlapped": 0} for arm in arms}}
            if a.dry:
                p = Params.pack(t.counters, t.anom, t.stamps, t.g["iters"], t.g["stages"], t.g["period"], t.g["cw"],
                                t.g["sw"], t.g["stress_mode"], t.g["stress_arg"], t.prod_delay, TIMEOUT_NS)
                e["dry"] = {"params_bytes": len(p), "tensor_map_rule_errors": t.tmap_errors,
                            "inject_plans": [t.inject(rng, dry=True) for _ in range(2)]}
                continue
            if min(t.occupancy.values()) < t.g["ctas_per_sm"]:
                e["error"] = f"occupancy {t.occupancy} < {t.g['ctas_per_sm']} CTAs per SM"
                res["status"] = "error"
                write_json(out, res)
                return 3
            for _ in range(a.inject if not a.smoke else min(a.inject, 2)):
                e["controls"]["inject"].append(t.inject(rng))
            gold = t.launch("fenced")
            e["controls"]["golden"] = {k: gold[k] for k in ("bad_regs", "timeouts", "done_warps", "valid", "ms")}
            e["controls"]["inject_caught"] = sum(1 for r in e["controls"]["inject"] if r.get("caught"))
            e["controls"]["inject_n"] = sum(1 for r in e["controls"]["inject"] if not r.get("skipped"))
            e["controls"]["ok"] = (e["controls"]["inject_caught"] == e["controls"]["inject_n"] > 0
                                   and gold["bad_regs"] == 0 and gold["valid"])
            for arm in arms:  # one discarded warm-up per arm
                t.launch(arm, traffic)
            write_json(out, res)
    except cu.Hang as h:
        res.update(status="hang", error=f"controls: {h}")
        write_json(out, res)
        os._exit(5)
    if a.dry:
        res.update(status="dry", elapsed_s=round(time.monotonic() - t_start, 2))
        write_json(out, res)
        return 0
    rounds, last_write = 0, time.monotonic()
    try:
        while True:
            for nld, t in twins.items():
                order = arms[:] if rounds % 2 == 0 else arms[::-1]
                for arm in order:
                    s = res["nld"][str(nld)]["arms"][arm]
                    if s["launches"] >= a.max_launches:
                        continue
                    rec = t.launch(arm, traffic)
                    s["launches"] += 1
                    s["ms"].append(rec["ms"])
                    for k in ("bad_regs", "stale_regs", "other_regs", "bad_tiles", "timeouts"):
                        s[k] += rec[k]
                    s["invalid_launches"] += not rec["valid"]
                    if traffic:
                        s["x_overlapped"] += bool(rec["x"]["overlapped"])
                    if rec["bad_regs"]:
                        s["bad_launches"] += 1
                        if len(s["bad_detail"]) < 16:
                            s["bad_detail"].append({k: rec[k] for k in rec if k != "ms"} | {"round": rounds})
            rounds += 1
            res["rounds"] = rounds
            res["elapsed_s"] = round(time.monotonic() - t_start, 2)
            if time.monotonic() - last_write > 1.0:  # incremental, at most once a second
                write_json(out, res)
                last_write = time.monotonic()
            if a.smoke or time.monotonic() - t_start > a.budget_s:
                break
    except cu.Hang as h:
        res.update(status="hang", error=str(h))
        write_json(out, res)
        os._exit(5)
    for e in res["nld"].values():  # summarise launch times
        for s in e["arms"].values():
            ms = sorted(s.pop("ms"))
            s["ms_p50"] = ms[len(ms) // 2] if ms else None
            s["ms_max"] = ms[-1] if ms else None
            s["handoffs"] = s["launches"] * e["handoffs_per_launch"]
    ok = all(e["controls"]["ok"] for e in res["nld"].values())
    res.update(status="ok" if ok else "control_failed", elapsed_s=round(time.monotonic() - t_start, 2))
    write_json(out, res)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
