#!/usr/bin/env python3
"""SASS check of the correction_empty hand-offs in an ex77_empty binary.

    python3 stress/ex77_empty/sass_check.py build/stress/ex77_empty/none/ex77_empty [--expect none|fenced]

Extracts the sm_100a cubin (cuobjdump -xelf), disassembles the FMHA kernel with line info
(nvdisasm -g), and for every SYNCS.ARRIVE lists what lies between it and the previous SYNCS
arrive in straight-line order (waits do not end a window: stage 1's zero stores come before its
producer_acquire): zero stores (ST/STS of RZ, the clear(tOrO) copies), other
stores, FENCE.VIEW.ASYNC.S, LDG/STG. correction_empty's two commits are the arrives preceded by
a run of >= 32 zero stores. In `none` the first has no fence between its last zero store and the
arrive; in `fenced` it has one. Branches are not followed, so read the listing (--show) before
quoting a result.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

INSN = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
FUNC = re.compile(r"^\s*\.text\.(\S+):")
ZERO_STORE = re.compile(r"^(?:@!?U?P\w+\s+)?(ST\.E\S*|STS\S*)\s+(?:desc\[[^\]]*\])?\[[^\]]*\],\s*RZ$")


def disasm(binary: pathlib.Path) -> list[tuple[str, str]]:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["cuobjdump", "-xelf", "all", str(binary.resolve())], cwd=d, check=True,
                       capture_output=True)
        cubins = sorted(pathlib.Path(d).glob("*.cubin"))
        out = []
        for cubin in cubins:
            text = subprocess.run(["nvdisasm", "-g", "-c", str(cubin)], check=True, capture_output=True,
                                  text=True).stdout
            func = None
            for line in text.splitlines():
                m = FUNC.match(line)
                if m:
                    func = m.group(1)
                    continue
                m = INSN.search(line)
                if m and func and "Sm100FmhaFwdKernel" in func:
                    out.append((m.group(1), m.group(2)))
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary", type=pathlib.Path)
    ap.add_argument("--expect", choices=["none", "fenced"])
    ap.add_argument("--show", action="store_true", help="print the full window of each hand-off")
    args = ap.parse_args()
    insns = disasm(args.binary)
    if not insns:
        sys.exit("no Sm100FmhaFwdKernel function found")
    handoffs = []
    prev_sync = 0
    for i, (_, op) in enumerate(insns):
        if "SYNCS" not in op:
            continue
        if "SYNCS.ARRIVE" in op:
            window = insns[prev_sync + 1:i]
            zeros = [k for k, (_, o) in enumerate(window) if ZERO_STORE.match(o)]
            if len(zeros) >= 32:
                after_last = window[zeros[-1] + 1:]
                handoffs.append({
                    "arrive_at": insns[i][0], "arrive": op, "zero_stores": len(zeros),
                    "first_zero_store_at": window[zeros[0]][0], "last_zero_store_at": window[zeros[-1]][0],
                    "fences_after_last_zero_store": [a for a, o in after_last if "FENCE.VIEW.ASYNC.S" in o],
                    "global_ops_after_last_zero_store": [f"{a} {o.split()[0] if not o.startswith('@') else o.split()[1]}" for a, o in after_last if re.search(r"\b(LDG|STG)\.", o)],
                    "window": window,
                })
            prev_sync = i
    print(f"{args.binary}: {len(insns)} instructions in the FMHA kernel; {len(handoffs)} arrives after >= 32 zero stores")
    for n, h in enumerate(handoffs):
        print(f"  hand-off {n}: {h['zero_stores']} zero stores {h['first_zero_store_at']}..{h['last_zero_store_at']}"
              f" -> {h['arrive']} at {h['arrive_at']}; FENCE.VIEW.ASYNC.S after the last zero store: "
              f"{h['fences_after_last_zero_store'] or 'none'}; global ops in between: {h['global_ops_after_last_zero_store'] or 'none'}")
        if args.show:
            for a, o in h["window"][h["window"].index(next(w for w in h["window"] if w[0] == h["last_zero_store_at"])):]:
                print(f"      /*{a}*/ {o}")
    if args.expect:
        if len(handoffs) != 2:
            sys.exit(f"FAIL: expected 2 correction_empty hand-offs, found {len(handoffs)}")
        stage0, stage1 = handoffs
        ok1 = bool(stage1["fences_after_last_zero_store"])
        ok0 = bool(stage0["fences_after_last_zero_store"]) == (args.expect == "fenced")
        print(f"stage 1 fenced: {ok1}; stage 0 {'fenced' if stage0['fences_after_last_zero_store'] else 'unfenced'}"
              f" as expected for {args.expect}: {ok0}")
        if not (ok0 and ok1):
            sys.exit("FAIL")
        print("PASS")


if __name__ == "__main__":
    main()
