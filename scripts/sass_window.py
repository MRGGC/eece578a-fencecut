#!/usr/bin/env python3
"""SASS check of a read -> release hand-off (bug hunt, P3 step 7).

fencecut's `reg-consumed` hint works on PTX: a shared load whose registers are used before the
release cannot still be in flight there. ptxas reorders in both directions (DeepGEMM: the uses
moved above the arrive; ThunderKittens rotary: the arrive moved above the uses), so a read
finding is only settled on the SASS. This script assembles one PTX file, finds the
`SYNCS.ARRIVE` instructions that come from a given source line, and for each lists the shared
loads (LDS, LDSM) in a window before it with the first use of their destination registers.

    scripts/capped.sh -m 3G .venv/bin/python scripts/sass_window.py PTX --arch sm_90a \
        --func rotary_templateILi64 --at rotary.cu:81 [--window 0x400]

A load is `pending` at the arrive when its base (first) destination register is not read by
any instruction between the load and the arrive: in-order issue then lets the arrive issue
while the load may still be outstanding. Only the base register is judged, because register
tuples (a 64/128-bit operand Rn covers Rn+1..) hide uses of the others from a textual scan;
the other registers are listed for information. Branches are not followed (straight-line scan
of the listing), so a use on another path counts; read the listing around the arrive before
quoting a result.

Known approximation: the hardware criterion is the scoreboard wait mask in the control bits,
not a textual use, and ptxas issues some LDSM with no scoreboard (covered by a wait on a later
load). Re-check any window you quote with `tma-litmus/scripts/sasslib.py` (`decode_ctrl`).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

LINE = re.compile(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
FILE = re.compile(r'//## File "([^"]+)", line (\d+)')
REG = re.compile(r"\bR(\d+)\b")
LOAD = re.compile(r"^(?:@!?U?P\d+\s+)?(LDSM\S*|LDS\S*)\s+R(\d+)\s*,")


def disassemble(ptx: pathlib.Path, arch: str, workdir: pathlib.Path) -> list[str]:
    cubin = workdir / (ptx.stem + ".cubin")
    subprocess.run(["ptxas", f"-arch={arch}", str(ptx), "-o", str(cubin)], check=True)
    out = subprocess.run(["nvdisasm", "--print-line-info-inline", str(cubin)], check=True,
                         capture_output=True, text=True).stdout
    return out.splitlines()


def functions(listing: list[str], func: str):
    """(offset, text, source frames) per instruction of the functions whose name contains func."""
    on, frames, out = False, [], []
    for line in listing:
        if line.startswith(".text."):
            on = func in line
            frames = []
            continue
        if not on:
            continue
        m = FILE.search(line)
        if m:
            frames.append(f"{pathlib.Path(m.group(1)).name}:{m.group(2)}")
            for inl in re.finditer(r'inlined at "([^"]+)", line (\d+)', line):
                frames.append(f"{pathlib.Path(inl.group(1)).name}:{inl.group(2)}")
            continue
        m = LINE.match(line)
        if m:
            out.append((int(m.group(1), 16), m.group(2), tuple(frames)))
            frames = []
    return out


def width(op: str) -> int:
    return 4 if ".4" in op else 2 if ".2" in op else 1 if op.startswith("LDSM") else 1


def first_uses(instrs, i: int, regs: set[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for off, text, _ in instrs[i + 1:]:
        parts = text.split(None, 1)
        if parts and parts[0].startswith("@"):
            parts = parts[1].split(None, 1) if len(parts) > 1 else []
        if len(parts) < 2:
            continue
        ops = parts[1].split(",")
        used = set(REG.findall(",".join(ops[1:]))) | (set(REG.findall(ops[0])) if "[" in ops[0] else set())
        for r in regs & used:
            found.setdefault(r, off)
        if len(found) == len(regs):
            break
    return found


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ptx", type=pathlib.Path)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--func", default="", help="substring of the kernel's mangled name")
    ap.add_argument("--at", required=True, help="source file:line of the release (any inlining level)")
    ap.add_argument("--window", default="0x400", help="bytes of SASS before the arrive to scan")
    args = ap.parse_args(argv)
    window = int(args.window, 16)
    with tempfile.TemporaryDirectory() as tmp:
        instrs = functions(disassemble(args.ptx, args.arch, pathlib.Path(tmp)), args.func)
    arrives = [k for k, (_, text, frames) in enumerate(instrs)
               if "SYNCS.ARRIVE" in text and args.at in frames]
    if not arrives:
        print(f"no SYNCS.ARRIVE from {args.at} in functions matching {args.func!r}")
        return 1
    for k in arrives:
        a_off, a_text, _ = instrs[k]
        print(f"arrive @{a_off:04x}  {a_text}")
        pending = total = 0
        for i in range(k):
            off, text, frames = instrs[i]
            m = LOAD.match(text)
            if not m or not a_off - window <= off < a_off:
                continue
            base = int(m.group(2))
            regs = {str(base + j) for j in range(width(m.group(1)))}
            uses = first_uses(instrs, i, regs)
            base_after = uses.get(str(base), 1 << 40) > a_off
            total += 1
            pending += base_after
            others = ", ".join(f"R{r}@{uses[r]:04x}" if r in uses else f"R{r}@-" for r in sorted(regs, key=int))
            where = next((f for f in frames if not f.startswith(("util", "sm_", "cuda_"))), frames[0] if frames else "")
            print(f"  {off:04x} {text[:40]:40s} base R{base} first used "
                  f"{'@%04x' % uses[str(base)] if str(base) in uses else 'never'}"
                  f" -> {'PENDING' if base_after else 'consumed'}  [{others}] {where}")
        print(f"  {pending}/{total} loads in the window have their base register unused at the arrive")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
