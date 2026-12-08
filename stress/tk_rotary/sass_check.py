#!/usr/bin/env python3
"""SASS checks of the SHIPPED rotary stress binary (S2), from `cuobjdump -sass` with control bits.

1. Window: for every SYNCS.ARRIVE with LDSM before it (back to the previous SYNCS/BAR), each LDSM's write
   scoreboard and whether any instruction after it, up to and including the arrive, waits on that
   scoreboard (tma-litmus scripts/sasslib.py decode_ctrl). A load not waited on can still be in flight
   when the arrive issues. FENCE/MEMBAR between the first LDSM and the arrive are listed.
2. Identity: the advisor's validity rule for `amp`. The consumer window (first LDSM .. arrive) and the
   producer's poll-loop window (test_wait SYNCS.PHASECHK .. first UTMALDG) must be identical to `none`,
   instruction text (branch targets normalized) and control bits included. Also reported for `pf_p`.

    python3 stress/tk_rotary/sass_check.py build/stress/tk_rotary/rotary_stress.sass
"""
from __future__ import annotations

import pathlib
import re
import sys

LITMUS = pathlib.Path(__file__).resolve().parents[5] / "CPSC_521/project/tma-litmus/scripts"
sys.path.insert(0, str(LITMUS))
import sasslib  # noqa: E402


def variant(func: str) -> str:
    d = re.search(r"ILi(\d+)E", func).group(1)
    kind = "fenced" if "rotary_fenced" in func else "pf_p" if "rotary_pfp" in func else "none"
    if "lcsf_amp" in func:
        kind = "amp" if kind == "none" else "amp_" + kind
    return f"{kind}<{d}>"


def consumer_window(insns):
    """(ldsm indices, arrive index) of the input hand-off: the arrive with LDSM before it."""
    for k, ins in enumerate(insns):
        if not ins.op.startswith("SYNCS.ARRIVE"):
            continue
        start = k
        while start > 0 and not insns[start - 1].op.startswith(("SYNCS", "BAR")):
            start -= 1
        ldsm = [j for j in range(start, k) if insns[j].op.startswith("LDSM")]
        if ldsm:
            yield ldsm, k


def producer_window(insns):
    """(phasechk index, first UTMALDG index) of the poll loop's load: a non-blocking PHASECHK whose next
    UTMALDG comes before the next PHASECHK."""
    for k, ins in enumerate(insns):
        if ins.op != "SYNCS.PHASECHK.TRANS64":
            continue
        for j in range(k + 1, len(insns)):
            if insns[j].op.startswith("SYNCS.PHASECHK"):
                break
            if "UTMALDG" in insns[j].text:
                return k, j
    return None


def norm(ins) -> tuple:
    text = re.sub(r"0x[0-9a-f]+", "ADDR", ins.text) if ins.op.startswith(("BRA", "BSSY", "CALL", "JMP", "BREAK")) else ins.text
    return (text, ins.ctrl)


def main() -> None:
    funcs = {f: i for f, i in sasslib.parse_sass(pathlib.Path(sys.argv[1]).read_text()).items() if "kernel" in f}
    by_name = {variant(f): i for f, i in funcs.items()}
    for func, insns in funcs.items():
        print(f"== {variant(func)}  {func}")
        for ldsm, k in consumer_window(insns):
            fences = [insns[j] for j in range(ldsm[0], k) if insns[j].op.startswith(("FENCE", "MEMBAR"))]
            pending = 0
            for j in ldsm:
                wr = insns[j].ctrl.wr
                waited = wr != 7 and any(wr in insns[m].ctrl.waits() for m in range(j + 1, k + 1))
                pending += not waited
                print(f"   {insns[j].addr:05x} {insns[j].text:<48} wr=SB{wr if wr != 7 else '-'}"
                      f" {'waited' if waited else 'PENDING at arrive'}")
            for fe in fences:
                print(f"   {fe.addr:05x} {fe.text}")
            print(f"   {insns[k].addr:05x} {insns[k].text}   (wait mask {insns[k].ctrl.waits()})")
            print(f"   -> arrive @{insns[k].addr:x}: {pending}/{len(ldsm)} LDSM pending, "
                  f"fences in window: {[f.op for f in fences] or 'none'}")
        pw = producer_window(insns)
        if pw:
            a, b = pw
            fences = [insns[j].op for j in range(a, b) if insns[j].op.startswith(("FENCE", "MEMBAR"))]
            print(f"   producer poll-loop load: PHASECHK @{insns[a].addr:x} .. UTMALDG @{insns[b].addr:x}"
                  f" ({b - a + 1} instructions), fences: {fences or 'none'}")
    print("== identity with none (text with branch targets normalized, control bits included)")
    for d in ("64", "128"):
        ref = by_name.get(f"none<{d}>")
        for other in ("amp", "pf_p", "fenced"):
            ins = by_name.get(f"{other}<{d}>")
            if ref is None or ins is None:
                continue
            (rl, rk), (ol, ok) = next(consumer_window(ref)), next(consumer_window(ins))
            rc = [norm(x) for x in ref[rl[0]:rk + 1]]
            oc = [norm(x) for x in ins[ol[0]:ok + 1]]
            ra, rb = producer_window(ref)
            oa, ob = producer_window(ins)
            rp = [norm(x) for x in ref[ra:rb + 1]]
            op = [norm(x) for x in ins[oa:ob + 1]]
            def first_diff(x, y):
                for i, (p, q) in enumerate(zip(x, y)):
                    if p != q:
                        return f"first difference at +{i}: {p[0]!r} vs {q[0]!r}"
                return "" if len(x) == len(y) else f"lengths {len(x)} vs {len(y)}"
            print(f"   {other}<{d}> consumer window: {'IDENTICAL' if rc == oc else 'DIFFERENT'}"
                  f" ({len(rc)} vs {len(oc)} instr) {first_diff(rc, oc)}")
            print(f"   {other}<{d}> producer window: {'IDENTICAL' if rp == op else 'DIFFERENT'}"
                  f" ({len(rp)} vs {len(op)} instr) {first_diff(rp, op)}")


if __name__ == "__main__":
    main()
