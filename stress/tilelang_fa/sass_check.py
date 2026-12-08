#!/usr/bin/env python3
"""SASS check of the shipped FA cubins: is the cross-proxy WAR window present in `none`, and is the
fence in place in `fenced`?

    python3 stress/tilelang_fa/sass_check.py [--build build/stress/tilelang_fa]

Reads sass/<shape>.<variant>.nvdisasm (nvdisasm -c -gi -hex of the exact cubins in cubin/, whose
sha256 is recorded alongside). For each consumer arrive (SYNCS.ARRIVE.TRANS64.A1T0 from source line
111 = K, 206 = V) it walks the straight-line code from the consumer's preceding full-barrier wait
(SYNCS.PHASECHK...TRYWAIT from line 95 = K, 192 = V) to the arrive and tracks the scoreboards:
  - an LDSM that sets write scoreboard b is "waited" once a later instruction's wait mask has bit b
    (or a DEPBAR.LE SBb, n leaves fewer than its rank outstanding);
  - an LDSM with no write scoreboard (wr = 7) is reported as "no-sb";
  - the rest are "pending" at the arrive: the arrive can issue before they read shared memory,
    unless a MEMBAR.ALL.CTA -> FENCE.VIEW.ASYNC.S (waits on the MEMBAR's scoreboard) -> arrive
    (waits on the FENCE's scoreboard) chain sits between the last LDSM and the arrive ("fenced").
Control bits are decoded with sasslib.decode_ctrl (layout of CuAssembler/maxas for sm_70..sm_90,
assumed for sm_100). It also lists the instructions between the last LDSM and the arrive (with
their control bits) and diffs the none/fenced instruction streams. Writes sass_check.json.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sasslib  # noqa: E402

ROOT = HERE.parents[1]
ARRIVE = "SYNCS.ARRIVE.TRANS64.A1T0"
TRYWAIT = "SYNCS.PHASECHK.TRANS64.TRYWAIT"
SITES = {"K": (95, 111), "V": (192, 206)}   # (consumer full-barrier wait line, arrive line)
SRC_LINES = {100: "Q", 103: "K", 198: "V"}   # ldmatrix source lines -> buffer


def cu_line(insn) -> int | None:
    lines = [f.line for f in insn.frames if f.path.endswith(".cu")]
    return lines[-1] if lines else None


def buffer_of(insn) -> str:
    """Q_shared is at +0 of the dynamic buffer, K_shared at +0x2000, V_shared at +0x4000 (.cu:26-28); the
    LDSM immediate gives the buffer (the line table attributes some Q loads to the K line)."""
    m = re.search(r"\[R\d+(?:\+(0x[0-9a-f]+))?\]", insn.text)
    off = int(m.group(1), 16) if m and m.group(1) else 0
    return "V" if off >= 0x4000 else "K" if off >= 0x2000 else "Q (no immediate)"


def depbar(insn):
    m = re.match(r"DEPBAR\.LE SB(\d), (0x[0-9a-f]+|\d+)", insn.text)
    return (int(m.group(1)), int(m.group(2), 0)) if m else None


def last_ldsm_i(ldsm: dict, arrive_i: int) -> int:
    return max(ldsm) if ldsm else arrive_i


def window(insns, wait_line: int, arrive_line: int) -> dict:
    arrive_i = next(i for i, x in enumerate(insns) if x.op.startswith(ARRIVE) and cu_line(x) == arrive_line)
    start_i = max(i for i, x in enumerate(insns[:arrive_i]) if x.op.startswith(TRYWAIT) and cu_line(x) == wait_line)
    outstanding: dict[int, list[int]] = {b: [] for b in range(sasslib.SCOREBOARDS)}
    ldsm: dict[int, dict] = {}
    for i in range(start_i + 1, arrive_i + 1):
        x = insns[i]
        for b in x.ctrl.waits():                       # the wait mask is applied before issue
            for j in outstanding[b]:
                ldsm[j]["waited_at"] = hex(x.addr)
            outstanding[b] = []
        d = depbar(x)
        if d:
            b, n = d
            keep = outstanding[b][len(outstanding[b]) - n:] if n else []
            for j in outstanding[b]:
                if j not in keep:
                    ldsm[j]["waited_at"] = hex(x.addr)
            outstanding[b] = keep
        if i == arrive_i:
            break
        if x.op.startswith("LDSM"):
            ldsm[i] = {"addr": hex(x.addr), "text": x.text, "buffer": buffer_of(x),
                       "line_table": SRC_LINES.get(cu_line(x), f"line {cu_line(x)}"),
                       "wr_sb": x.ctrl.wr, "waited_at": None}
            if x.ctrl.wr != 7:
                outstanding[x.ctrl.wr].append(i)
    arrive = insns[arrive_i]
    last_ldsm = last_ldsm_i(ldsm, arrive_i)
    between = [{"addr": hex(x.addr), "text": x.text, "stall": x.ctrl.stall, "wr": x.ctrl.wr, "rd": x.ctrl.rd,
                "wait": x.ctrl.waits()} for x in insns[last_ldsm:arrive_i + 1]]
    # The fenced control: MEMBAR.ALL.CTA (drains the thread's prior memory operations by its semantics,
    # not by a scoreboard), then FENCE.VIEW.ASYNC.S waiting on the MEMBAR's scoreboard, then the arrive
    # waiting on the FENCE's scoreboard. If that chain is present, every LDSM is ordered before the arrive.
    chain = None
    tail = insns[last_ldsm_i(ldsm, arrive_i):arrive_i + 1]
    membar = next((x for x in tail if x.op == "MEMBAR.ALL.CTA"), None)
    fence = next((x for x in tail if x.op == "FENCE.VIEW.ASYNC.S"), None)
    if membar and fence:
        m_sb = membar.ctrl.rd if membar.ctrl.rd != 7 else membar.ctrl.wr
        f_sb = fence.ctrl.wr if fence.ctrl.wr != 7 else fence.ctrl.rd
        chain = {"membar": hex(membar.addr), "fence": hex(fence.addr), "fence_waits_membar": m_sb in fence.ctrl.waits(),
                 "arrive_waits_fence": f_sb in arrive.ctrl.waits()}
    rows = list(ldsm.values())
    for r in rows:
        r["state"] = "waited" if r["waited_at"] else ("no-sb" if r["wr_sb"] == 7 else "pending")
        if r["state"] != "waited" and chain and chain["fence_waits_membar"] and chain["arrive_waits_fence"]:
            r["state"] = "fenced"
    count = lambda buf, st: sum(1 for r in rows if r["buffer"] == buf and r["state"] == st)
    return {"arrive": {"addr": hex(arrive.addr), "text": arrive.text, "wait": arrive.ctrl.waits()},
            "window_from": hex(insns[start_i].addr), "ldsm": rows,
            "fence_chain": chain, "summary": {buf: {st: count(buf, st) for st in ("pending", "no-sb", "waited", "fenced")}
                        for buf in sorted({r["buffer"] for r in rows})},
            "last_ldsm_to_arrive": between}


def stream(insns) -> list[str]:
    return [x.text for x in insns]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=str(ROOT / "build" / "stress" / "tilelang_fa"))
    args = ap.parse_args()
    build = pathlib.Path(args.build)
    report: dict = {"cubins": {}, "windows": {}, "none_vs_fenced": {}}
    parsed = {}
    for nd in sorted((build / "sass").glob("[sl].*.nvdisasm")):
        name = nd.name[: -len(".nvdisasm")]
        cubin = build / "cubin" / f"{name}.cubin"
        report["cubins"][name] = hashlib.sha256(cubin.read_bytes()).hexdigest()
        insns = sasslib.parse_nvdisasm(nd.read_text())["main_kernel"]
        parsed[name] = insns
        report["windows"][name] = {site: window(insns, *lines) for site, lines in SITES.items()}
    for shape in sorted({n.split(".")[0] for n in parsed}):
        a, b = stream(parsed[f"{shape}.none"]), stream(parsed[f"{shape}.fenced"])
        diff = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        added = sorted({l[1:] for l in diff if l[0] == "+"} - {l[1:] for l in diff if l[0] == "-"})
        removed = sorted({l[1:] for l in diff if l[0] == "-"} - {l[1:] for l in diff if l[0] == "+"})
        report["none_vs_fenced"][shape] = {"insns": [len(a), len(b)], "diff_lines": len(diff),
                                           "only_in_fenced": added, "only_in_none": removed,
                                           "same_multiset_apart_from_fence": sorted(a) == sorted(
                                               x for x in b if x not in ("MEMBAR.ALL.CTA", "FENCE.VIEW.ASYNC.S"))
                                           or None}
    out = build / "sass_check.json"
    out.write_text(json.dumps(report, indent=1))
    for name, sites in report["windows"].items():
        for site, w in sites.items():
            print(f"{name:9s} {site}: arrive {w['arrive']['addr']} (wait {w['arrive']['wait']}), "
                  f"LDSM by buffer {w['summary']}, fence chain {w['fence_chain']}")
            for r in w["ldsm"]:
                if r["state"] != "waited":
                    print(f"    {r['state']:7s} {r['addr']} {r['text']}  [{r['buffer']}, sb {r['wr_sb']}]")
            for x in w["last_ldsm_to_arrive"]:
                print(f"      {x['addr']} {x['text']:55s} stall={x['stall']} wr={x['wr']} rd={x['rd']} wait={x['wait']}")
    for shape, d in report["none_vs_fenced"].items():
        print(f"{shape}: none vs fenced: {d['insns']} insns, {d['diff_lines']} diff lines, only in fenced "
              f"{d['only_in_fenced']}, only in none {d['only_in_none']}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
