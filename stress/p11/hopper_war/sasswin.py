"""Scoreboard windows at a consumer release (P11 hopper_war; stdlib + fencecut.sasslib).

A shared load (LDS*, LDSM*) is **pending** at a `SYNCS.ARRIVE` when its write scoreboard is not
waited on by any instruction after it, up to and including the arrive (the wait masks of
`sasslib.decode_ctrl`; scoreboards are counters, so a wait on SBk covers every earlier load on
SBk). A load with no write scoreboard (wr = 7) that is not covered is pending too. This is the
rule of stress/tk_rotary/sass_check.py, generalised to LDS (`pending`).

`pending_inorder` (the number quoted, the conservative one): shared loads are taken to return in issue
order (ptxas relies on that when it gives a load no scoreboard), so a load is also covered when a
LATER load's scoreboard is waited before the arrive. `fence_after_last_load`: MEMBAR.ALL.CTA then
FENCE.VIEW.ASYNC.S between the last load and the arrive (what ptxas makes of
fence.proxy.async.shared::cta): the window is closed whatever the scoreboards say.

Distances from the last pending load to the arrive are given three ways: instructions, bytes,
and the sum of the stall counts in the control bits of the instructions from the load up to the
arrive (a static lower bound on issue cycles; it ignores scoreboard and barrier waits).
"""
from __future__ import annotations

import difflib
import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from fencecut import sasslib  # noqa: E402

REG = re.compile(r"\bR(\d+)\b")
LOAD_OPS = ("LDS", "LDSM")


def is_load(ins) -> bool:
    return ins.op.split(".")[0] in LOAD_OPS and not ins.text.startswith(sasslib.NEVER_EXECUTED)


def dest_reg(ins) -> int | None:
    body = ins.text.split(ins.op, 1)[1]
    m = REG.search(body.split(",")[0])
    return int(m.group(1)) if m else None


def width(ins) -> int:
    """Destination registers written: LDS.64/128, LDSM .x2/.x4 (`LDSM.16.M88.2/4`)."""
    op = ins.op
    if op.startswith("LDSM"):
        return 4 if op.endswith(".4") else 2 if op.endswith(".2") else 1
    return 4 if ".128" in op else 2 if ".64" in op else 1


def reads(ins, reg: int) -> bool:
    body = ins.text.split(ins.op, 1)[1] if ins.op in ins.text else ins.text
    ops = body.split(",")
    src = ",".join(ops[1:]) + (ops[0] if "[" in ops[0] else "")
    pred_src = ins.text.split(ins.op, 1)[0]
    return str(reg) in REG.findall(src) or str(reg) in REG.findall(pred_src)


def first_use(insns, j: int, regs: list[int]):
    """First instruction after j that reads any of regs (text scan, straight line)."""
    for m in range(j + 1, len(insns)):
        if any(reads(insns[m], r) for r in regs):
            return insns[m]
    return None


def window(insns, k: int, start: int | None = None, stop_ops=("SYNCS.PHASECHK", "BAR.SYNC", "BAR.ARV")):
    """Loads between the previous stop op (or `start`) and the arrive at index k."""
    if start is None:
        start = k
        while start > 0 and not insns[start - 1].op.startswith(stop_ops):
            start -= 1
    rows = []
    for j in range(start, k):
        ins = insns[j]
        if not is_load(ins):
            continue
        wr = ins.ctrl.wr
        waited = wr != 7 and any(wr in insns[m].ctrl.waits() for m in range(j + 1, k + 1))
        base = dest_reg(ins)
        regs = [base + i for i in range(width(ins))] if base is not None and base != 255 else []
        use = first_use(insns, j, regs) if regs else None
        rows.append({"idx": j, "addr": ins.addr, "text": ins.text, "wr": None if wr == 7 else wr,
                     "pending": not waited,
                     "first_use": None if use is None else {"addr": use.addr, "op": use.op,
                                                            "after_arrive": use.addr > insns[k].addr}})
    # In-order reading: shared loads return in issue order (ptxas relies on it when it gives a load no
    # scoreboard), so a load is also covered once any LATER load's scoreboard is waited before the arrive.
    last_waited = max((i for i, r in enumerate(rows) if not r["pending"] and r["wr"] is not None), default=-1)
    for i, r in enumerate(rows):
        r["pending_inorder"] = r["pending"] and i > last_waited
    fences = [insns[j].op for j in range(start, k) if insns[j].op.startswith(("FENCE", "MEMBAR"))]
    last_load = rows[-1]["idx"] if rows else start
    tail_ops = [insns[j].op for j in range(last_load + 1, k)]
    fence_chain = "MEMBAR.ALL.CTA" in tail_ops and "FENCE.VIEW.ASYNC.S" in tail_ops[tail_ops.index("MEMBAR.ALL.CTA"):]
    pend = [r for r in rows if r["pending_inorder"]] or [r for r in rows if r["pending"]]
    out = {"arrive": {"addr": insns[k].addr, "text": insns[k].text, "waits": insns[k].ctrl.waits()},
           "window_start": insns[start].addr, "loads": rows, "pending": sum(r["pending"] for r in rows), "total": len(rows),
           "pending_inorder": sum(r["pending_inorder"] for r in rows), "fences": fences,
           "fence_after_last_load": fence_chain}
    if pend:
        last = pend[-1]["idx"]
        out["last_pending_to_arrive"] = {"instructions": k - last, "bytes": insns[k].addr - insns[last].addr,
                                         "stall_cycles": sum(insns[m].ctrl.stall for m in range(last, k))}
    return out


def fmt(w: dict) -> str:
    lines = []
    for r in w["loads"]:
        u = r["first_use"]
        use = "never" if u is None else f"{u['op']}@{u['addr']:05x}{' (after arrive)' if u['after_arrive'] else ''}"
        state = "PENDING" if r["pending_inorder"] else "pending(no-sb, covered in order)" if r["pending"] else "waited "
        lines.append(f"   {r['addr']:05x} {r['text']:<44} wr=SB{r['wr'] if r['wr'] is not None else '-'} "
                     f"{state}  first use {use}")
    a = w["arrive"]
    lines.append(f"   {a['addr']:05x} {a['text']}   (wait mask {a['waits']})")
    d = w.get("last_pending_to_arrive")
    lines.append(f"   -> {w['pending_inorder']}/{w['total']} loads pending at the arrive ({w['pending']} by scoreboards "
                 f"alone); fences in window: {w['fences'] or 'none'}"
                 f"{' (MEMBAR+FENCE after the last load: closed)' if w['fence_after_last_load'] else ''}" + (f"; last pending -> arrive: {d['instructions']} instr, "
                                               f"{d['bytes']} B, {d['stall_cycles']} stall cycles" if d else ""))
    return "\n".join(lines)


def norm(ins) -> tuple:
    """Text (branch targets normalised) and control bits, for identity checks."""
    text = ins.text
    if ins.op.startswith(("BRA", "BSSY", "CALL", "JMP", "BREAK", "BSYNC")):
        text = re.sub(r"0x[0-9a-f]+", "ADDR", text)
    return (text, ins.ctrl)


def fence_only_multiset(a, b) -> dict:
    """b's instructions == a's plus one MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S, as multisets of text with branch
    targets masked (the fence shifts every later address). The ORDER is reported by sassclean (stream)."""
    def key(i):
        return re.sub(r"0x[0-9a-f]+", "ADDR", i.text) if i.op.startswith(("BRA", "BSSY", "CALL", "JMP", "BREAK")) else i.text
    ca, cb = Counter(map(key, a)), Counter(map(key, b))
    extra, missing = cb - ca, ca - cb
    return {"ok": dict(extra) == {"MEMBAR.ALL.CTA": 1, "FENCE.VIEW.ASYNC.S": 1} and not missing,
            "extra_in_fenced": dict(extra), "missing_in_fenced": dict(missing), "len": [len(a), len(b)],
            "moved": order_moves(a, b)}


def order_moves(a, b) -> list[str]:
    """The non-equal blocks of the text alignment, branch targets masked (what the fence reordered)."""
    def key(i):
        return re.sub(r"0x[0-9a-f]+", "ADDR", i.text) if i.op.startswith(("BRA", "BSSY", "CALL", "JMP", "BREAK")) else i.text
    sm = difflib.SequenceMatcher(a=[key(i) for i in a], b=[key(i) for i in b], autojunk=False)
    return [f"{t} none[{a[i1].addr:05x}..] {[key(x) for x in a[i1:i2]]} -> fenced {[key(x) for x in b[j1:j2]]}"
            for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
