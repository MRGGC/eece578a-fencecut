#!/usr/bin/env python3
"""SASS check of the four torchao #4278 arms (prereg Part 7: "checked with cuobjdump -sass before the job").

    python3 stress/torchao_rearrange/sass_check.py

Reads build/stress/torchao_rearrange/sass/<arm>.sass (cuobjdump -sass of cubin/<arm>.cubin) and, per
kernel (pipelined = mx_blocked_layout_2d_M_groups_kernel<64,4>, simple = mx_blocked_layout_2d_simple_kernel<32>):
`fence.proxy.async.shared::cta` is lowered by ptxas 13.5 for sm_90a to the pair MEMBAR.ALL.CTA;
FENCE.VIEW.ASYNC.S (both count as "the fence" below).
  1. fences: FENCE.VIEW.ASYNC.S and MEMBAR.ALL.CTA counts per arm (stripped = before - copies,
     after = control = before);
  2. fence arms, with the fence pairs removed: (b) the opcode multisets of stripped, before and
     after are equal; (c) their memory/sync instruction sequences (sasslib.memseq labels) are equal;
     for the simple kernel also (e) the full instruction streams (branch targets renamed to ordinals,
     so a removed instruction does not shift them) are equal as text. For the pipelined kernel the
     text equality is reported, not gated (ptxas reschedules a few instructions around a removed or
     moved fence);
  3. sites: for each TMA-store group (the first UBLKCP after a run of shared stores), the memory/sync
     instructions between the last STS before it and the store: stripped [BAR], before [BAR, FENCE],
     after and control [FENCE, BAR], FENCE = MEMBAR.ALL.CTA immediately followed by FENCE.VIEW.ASYNC.S.
     Also recorded per site copy and arm: the number of instructions, fence pair excluded, strictly
     between the last STS and the first UBLKCP, and strictly between the site BAR.SYNC and the first
     UBLKCP;
  4. control vs after: the same memory/sync sequence (labels; predication ignored), the same number of
     STS, and the control reads %tid.x (an extra S2R SR_TID.X) for the guard of the skipped store;
     the instruction diff is reported.
Gate per kernel ("pass"): (a) fence-pair counts, (b), (c), (d) = item 3, the control check (item 4),
and for the simple kernel (e). Writes build/stress/torchao_rearrange/sass_check.json.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import pathlib
import re
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sasslib  # noqa: E402

ROOT = HERE.parents[1]
BUILD = ROOT / "build" / "stress" / "torchao_rearrange"
ARMS = ("stripped", "before", "after", "control")
KERNELS = {"pipelined": ("_Z36mx_blocked_layout_2d_M_groups_kernelILi64ELi4EEvPKhiiiiPKiPhii14CUtensorMap_st", 2),
           "simple": ("_ZN5mxfp834mx_blocked_layout_2d_simple_kernelILi32EEEvPKhiiPKiPhii", 1)}
FENCE = "FENCE.VIEW.ASYNC.S"
MEMBAR = "MEMBAR.ALL.CTA"
FENCE_OPS = (FENCE, MEMBAR)
BRANCH_OPS = ("BRA", "BSSY", "CALL", "JMP", "BRX", "JMX", "RET")
HEX = re.compile(r"0x[0-9a-f]+")
GUARD_OK = ("S2R", "LOP3", "ISETP", "IMAD", "MOV", "IADD3", "LEA", "SHF", "PLOP3", "SEL", "CS2R", "S2UR", "R2UR",
            "ULOP3", "UISETP", "UIADD3", "UMOV", "NOP")


def strict_stream(insns) -> list[str]:
    kept = [x for x in insns if x.op not in FENCE_OPS]
    index, j = {}, 0
    for x in insns:                       # a removed fence's address maps to the next kept instruction
        index[x.addr] = j
        if x.op not in FENCE_OPS:
            j += 1
    out = []
    for x in kept:
        t = x.text
        if x.op.split(".")[0] in BRANCH_OPS:
            t = HEX.sub(lambda m: f"L{index[int(m.group(0), 16)]}" if int(m.group(0), 16) in index else m.group(0), t)
        out.append(t)
    return out


def site_windows(insns) -> list[list[str]]:
    seq = [m for m in sasslib.memseq(insns)]
    wins, last_sts, prev_was_store = [], None, False
    for i, m in enumerate(seq):
        if m.lab.startswith("STS"):
            last_sts = i
            prev_was_store = False
        elif m.lab.startswith("UBLKCP"):
            if not prev_was_store and last_sts is not None:
                wins.append([seq[j].lab.split()[0] for j in range(last_sts + 1, i)])
            prev_was_store = True
    return wins


def site_counts(insns) -> list[dict]:
    """Per site copy (first UBLKCP after a run of STS): non-fence instructions strictly between the last
    STS and the UBLKCP, and strictly between the last BAR.SYNC before the UBLKCP and the UBLKCP."""
    out, last_sts, prev_was_store = [], None, False
    for i, x in enumerate(insns):
        if x.op.startswith("STS"):
            last_sts, prev_was_store = i, False
        elif x.op.startswith("UBLKCP"):
            if not prev_was_store and last_sts is not None:
                bar = max(j for j in range(last_sts, i) if insns[j].op.startswith("BAR.SYNC"))
                n = lambda a, b: sum(1 for y in insns[a + 1:b] if y.op not in FENCE_OPS)
                out.append({"ublkcp": hex(x.addr), "sts_to_ublkcp": n(last_sts, i), "bar_to_ublkcp": n(bar, i)})
            prev_was_store = True
    return out


def simplify(win: list[str]) -> list[str]:
    out = []
    for w in win:
        if w == FENCE and out and out[-1] == MEMBAR:
            out[-1] = "FENCE"
        else:
            out.append("BAR" if w.startswith("BAR.SYNC") else w)
    return out


EXPECT = {"stripped": ["BAR"], "before": ["BAR", "FENCE"], "after": ["FENCE", "BAR"], "control": ["FENCE", "BAR"]}


def main() -> int:
    report = {"cubins": {}, "kernels": {}, "pass": True}
    funcs = {}
    for arm in ARMS:
        report["cubins"][arm] = hashlib.sha256((BUILD / "cubin" / f"{arm}.cubin").read_bytes()).hexdigest()
        funcs[arm] = sasslib.parse_sass((BUILD / "sass" / f"{arm}.sass").read_text())
    for kn, (sym, copies) in KERNELS.items():
        k = {"symbol": sym, "copies": copies, "checks": {}}
        ins = {arm: funcs[arm][sym] for arm in ARMS}
        fences = {arm: sum(1 for x in ins[arm] if x.op == FENCE) for arm in ARMS}
        membars = {arm: sum(1 for x in ins[arm] if x.op == MEMBAR) for arm in ARMS}
        k["insns"] = {arm: len(ins[arm]) for arm in ARMS}
        k["fences"] = fences
        k["membars"] = membars
        k["checks"]["fence_counts"] = all(c["stripped"] == c["before"] - copies and c["after"] == c["before"] == c["control"]
                                          for c in (fences, membars))
        streams = {arm: strict_stream(ins[arm]) for arm in ARMS}
        k["checks"]["strict_stripped_eq_before"] = streams["stripped"] == streams["before"]
        k["checks"]["strict_after_eq_before"] = streams["after"] == streams["before"]
        opc = {arm: Counter(x.split()[1] if x.startswith("@") else x.split()[0] for x in streams[arm]) for arm in ARMS}
        k["checks"]["opcode_multiset_stripped_eq_before"] = opc["stripped"] == opc["before"]
        k["checks"]["opcode_multiset_after_eq_before"] = opc["after"] == opc["before"]
        for a, b in (("stripped", "before"), ("after", "before"), ("control", "after")):
            d = [l for l in difflib.unified_diff(streams[b], streams[a], lineterm="", n=0)
                 if l[:1] in "+-" and l[:3] not in ("+++", "---")]
            k[f"diff_{a}_vs_{b}"] = d[:60]
        wins = {arm: [simplify(w) for w in site_windows(ins[arm])] for arm in ARMS}
        k["site_windows"] = wins
        k["checks"]["site_windows"] = all(len(wins[arm]) >= copies and
                                          all(w == EXPECT[arm] for w in wins[arm]) for arm in ARMS)
        # control vs after
        sts = {arm: [x for x in ins[arm] if x.op.startswith("STS")] for arm in ("after", "control")}
        pred = {arm: sum(1 for x in sts[arm] if x.text.startswith("@")) for arm in sts}
        mem = {arm: [m.lab.split()[0] for m in sasslib.memseq(ins[arm])] for arm in ("after", "control")}
        extra = Counter(x.split()[0] if not x.startswith("@") else x.split()[1] for x in streams["control"]) \
            - Counter(x.split()[0] if not x.startswith("@") else x.split()[1] for x in streams["after"])
        missing = Counter(x.split()[0] if not x.startswith("@") else x.split()[1] for x in streams["after"]) \
            - Counter(x.split()[0] if not x.startswith("@") else x.split()[1] for x in streams["control"])
        k["control_vs_after"] = {"sts": [len(sts["after"]), len(sts["control"])], "predicated_sts": [pred["after"], pred["control"]],
                                 "extra_ops_in_control": dict(extra), "ops_missing_in_control": dict(missing)}
        tid = {arm: sum(1 for x in ins[arm] if x.op == "S2R" and "SR_TID.X" in x.text) for arm in ("after", "control")}
        k["control_vs_after"]["s2r_tid"] = [tid["after"], tid["control"]]
        k["checks"]["control_only_guard"] = (len(sts["after"]) == len(sts["control"])
                                             and mem["after"] == mem["control"]
                                             and tid["control"] > tid["after"])
        # the fence arms must be the same code apart from the site fence: strict equality, or (if ptxas
        # rescheduled) the same memory/sync sequence apart from fences
        memf = {arm: [m.lab.split()[0] for m in sasslib.memseq(ins[arm]) if m.insn.op not in FENCE_OPS] for arm in ARMS}
        k["checks"]["memseq_fence_arms_equal"] = memf["stripped"] == memf["before"] == memf["after"]
        k["site_instruction_counts"] = {arm: site_counts(ins[arm]) for arm in ARMS}
        gate = ["fence_counts", "opcode_multiset_stripped_eq_before", "opcode_multiset_after_eq_before",
                "memseq_fence_arms_equal", "site_windows", "control_only_guard"]
        if kn == "simple":
            gate += ["strict_stripped_eq_before", "strict_after_eq_before"]
        k["gate"] = gate
        k["pass"] = all(k["checks"][c] for c in gate)
        report["pass"] = report["pass"] and k["pass"]
        report["kernels"][kn] = k
        print(f"{kn}: fences {fences}, insns {k['insns']}, checks {k['checks']}")
        print(f"   site windows {wins}")
        print(f"   control vs after {k['control_vs_after']}")
        print(f"   site instruction counts (STS->UBLKCP, BAR->UBLKCP) " + str({arm: [(c['sts_to_ublkcp'], c['bar_to_ublkcp'])
                                                                              for c in cs] for arm, cs in k['site_instruction_counts'].items()}))
        print(f"   gate {gate}: {'pass' if k['pass'] else 'FAIL'}")
    out = BUILD / "sass_check.json"
    out.write_text(json.dumps(report, indent=1))
    print("SASS check", "PASSED" if report["pass"] else "FAILED", "; wrote", out.relative_to(ROOT))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
